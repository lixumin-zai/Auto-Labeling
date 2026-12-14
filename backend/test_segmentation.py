"""SGLang wire contracts and autonomous tool selection, without remote inference."""
import base64
import copy
import io
import json
import os
import unittest
from unittest.mock import AsyncMock, patch

import httpx
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from harness import (
    AutoLabelHarness, GroundedQuery, GroundedTarget, HarnessConfig, ImageInput,
    _AgentState, _build_agent_tools, _render_overlay_preview, ingest_image,
)
from main import app
from refdet import RefDetAgent, TokenUsage
from segmentation import (
    ImageSegmentationHttpAdapter, SglangSam2HttpAdapter,
    resolve_segmentation_urls, segmentation_api_key,
)


def image_input():
    buffer = io.BytesIO()
    Image.new("RGB", (100, 60), "white").save(buffer, format="PNG")
    return ImageInput(name="test.png", width=100, height=60,
                      data_url="data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode())


def mask(label="sofa"):
    return {
        "label": label, "bbox": [10, 10, 90, 50], "mask_area": 3000,
        "polygons": [{"exterior": [[5, 5], [95, 5], [95, 55], [5, 55], [5, 5]],
                      "holes": [[[20, 20], [30, 20], [30, 30], [20, 30], [20, 20]]]}],
    }


def data(**kwargs):
    return {"width": 100, "height": 60, "coordinate_system": "pixel_xy", "bbox_format": "xyxy", **kwargs}


def response(payload, status=200, headers=None):
    return httpx.Response(status, json=payload, headers=headers,
                          request=httpx.Request("POST", "http://segment/segment/image"))


def success(payload):
    return response({"code": 0, "msg": "success", "data": payload})


class SegmentationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"SGLANG_URL": "", "SGLANG_API_KEY": "", "SGLANG_TIMEOUT": "300",
                                          "SAM_SERVICE_URL": "", "SAM_API_KEY": "", "SEGMENT_IMAGE_URL": ""})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.image = image_input()

    def client(self, *responses):
        service = AsyncMock()
        service.post.side_effect = responses
        factory = patch("segmentation.httpx.AsyncClient")
        factory.start().return_value.__aenter__.return_value = service
        self.addCleanup(factory.stop)
        return service

    def test_configuration_derives_endpoints_and_preserves_legacy(self):
        with patch.dict(os.environ, {"SGLANG_URL": "http://segment:45678/", "SGLANG_API_KEY": "sg-test", "SAM_API_KEY": "legacy"}):
            self.assertEqual(resolve_segmentation_urls(), ("http://segment:45678/segment/sam2", "http://segment:45678/segment/image"))
            self.assertEqual(segmentation_api_key("http://segment/segment/sam2"), "sg-test")
            self.assertEqual(segmentation_api_key("http://legacy/predict"), "legacy")
            self.assertEqual(resolve_segmentation_urls("http://legacy/predict")[0], "http://legacy/predict")
        self.assertEqual(resolve_segmentation_urls("http://segment/segment/sam2")[1], "http://segment/segment/image")
        self.assertEqual(resolve_segmentation_urls(segment_image_url="http://segment/segment/image")[0], "http://segment/segment/sam2")

    async def test_sam2_json_contract_and_holes_outside_prompt_box(self):
        service = self.client(success(data(**mask(), score=0.97)))
        result = await SglangSam2HttpAdapter("http://segment/segment/sam2", "test-key").segment(self.image, box=(10, 10, 90, 50))
        kwargs = service.post.call_args.kwargs
        self.assertEqual(kwargs["json"], {"image_base64": self.image.data_url.split(",")[1], "bbox": [10, 10, 90, 50]})
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer test-key")
        self.assertTrue(kwargs["headers"]["X-Request-Id"])
        self.assertEqual(result.polygons[0][0], (5, 5))  # Prediction outside bbox is preserved.
        self.assertEqual(result.polygon_holes[0][0][0], (20, 20))
        self.assertEqual(result.score, 0.97)

    async def test_text_contract_multiple_instances_and_no_invented_score(self):
        service = self.client(success(data(instances=[mask(), mask("chair")])))
        results = await ImageSegmentationHttpAdapter("http://segment/segment/image").segment(self.image, text=" sofa ")
        payload = service.post.call_args.kwargs["json"]
        self.assertEqual(payload["text"], "sofa")
        self.assertFalse(payload["include_masks"])
        self.assertNotIn("bbox", payload)
        self.assertNotIn("url", payload)
        self.assertEqual([r.label for r in results], ["sofa", "chair"])
        self.assertTrue(all(r.score is None for r in results))

    async def test_empty_targets_and_empty_masks_are_successful_responses(self):
        empty = {**mask(), "mask_area": 0, "polygons": []}
        self.client(success(data(instances=[])), success(data(instances=[empty])))
        adapter = ImageSegmentationHttpAdapter("http://segment/segment/image")
        self.assertEqual(await adapter.segment(self.image, text="missing"), [])
        results = await adapter.segment(self.image, text="sofa")
        self.assertEqual(results[0].mask_area, 0)
        self.assertEqual(results[0].polygons, [])

    async def test_busy_retries_are_bounded_and_keep_request_id(self):
        busy = response({"code": 503, "msg": "busy", "data": None}, 503, {"Retry-After": "1"})
        service = self.client(busy, busy, success(data(instances=[])))
        with patch("segmentation.asyncio.sleep", new_callable=AsyncMock) as sleep:
            await ImageSegmentationHttpAdapter("http://segment/segment/image").segment(self.image, text="sofa")
        self.assertEqual(service.post.call_count, 3)
        self.assertEqual(sleep.await_count, 2)
        self.assertEqual(len({c.kwargs["headers"]["X-Request-Id"] for c in service.post.call_args_list}), 1)

    async def test_errors_are_not_converted_into_no_target(self):
        failures = [
            response({"code": 502, "msg": "invalid model output", "data": None}, 502, {"X-Request-Id": "req-test"}),
            response({"code": 401, "msg": "unauthorized", "data": None}, 401),
            response({"code": 503, "msg": "not ready", "data": None}, 503),
            response({"code": 500, "msg": "inference failed", "data": None}),
            success(data(instances=None)),
            success({**data(instances=[]), "width": 99}),
        ]
        service = self.client(*failures)
        adapter = ImageSegmentationHttpAdapter("http://segment/segment/image")
        for _ in failures:
            with self.assertRaises(ValueError):
                await adapter.segment(self.image, text="sofa")
        self.assertEqual(service.post.call_count, len(failures))

    async def test_busy_exhaustion_returns_failure(self):
        busy = response({"code": 503, "msg": "busy", "data": None}, 503, {"Retry-After": "0"})
        service = self.client(busy, busy, busy)
        with self.assertRaisesRegex(ValueError, "busy"):
            await ImageSegmentationHttpAdapter("http://segment/segment/image").segment(self.image, text="sofa")
        self.assertEqual(service.post.call_count, 3)

    async def test_malformed_masks_are_rejected(self):
        bad_masks = []
        for mutate in (
            lambda m: m.update(bbox=[0, 0, 101, 60]),
            lambda m: m.update(score=float("nan")),
            lambda m: m["polygons"][0]["holes"][0][0].__setitem__(0, -1),
            lambda m: m.update(mask_area=0),
        ):
            m = copy.deepcopy(mask())
            m["score"] = 0.9
            mutate(m)
            bad_masks.append(data(**m))
        # httpx's JSON encoder refuses NaN, so test that one with a literal body.
        replies = [httpx.Response(200, content=json.dumps({"code": 0, "data": m}).encode()) for m in bad_masks]
        self.client(*replies)
        for _ in replies:
            with self.assertRaises(ValueError):
                await SglangSam2HttpAdapter("http://segment/segment/sam2").segment(self.image, box=(10, 10, 90, 50))

    async def test_sam2_rejects_points_and_invalid_boxes_without_http(self):
        service = self.client()
        adapter = SglangSam2HttpAdapter("http://segment/segment/sam2")
        for kwargs in ({"points": [{"x": 1, "y": 1, "label": 1}]}, {"box": (-1, 0, 10, 10)}, {"box": (10, 10, 0, 0)}):
            with self.assertRaises(ValueError):
                await adapter.segment(self.image, **kwargs)
        service.post.assert_not_called()

    async def test_agent_selects_both_tools_and_exports_holes(self):
        def call(name, **args):
            return {"id": name, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}

        turns = [
            [call("save_description", domain="室内", summary="沙发和椅子"),
             call("plan_queries", queries=[{"query_id": "q1", "query_type": "basic_category", "query": "沙发"},
                                            {"query_id": "q2", "query_type": "part", "query": "椅背"}]),
             call("run_segment_image", text="sofa"),
             call("run_sam2", bbox={"xmin": 100, "ymin": 200, "xmax": 900, "ymax": 800})],
            [call("upsert_annotation", query_id="q1", targets=[{"geometry_ref": "seg_1"}, {"geometry_ref": "seg_2"}]),
             call("upsert_annotation", query_id="q2", targets=[{"geometry_ref": "sam_3"}]),
             call("render_and_verify", visual_inspect=True), call("finish", summary="已核查")],
            [call("finish", summary="已收到预览并确认边界")],
        ]
        self.client(success(data(instances=[mask(), mask("chair")])), success(data(**mask(), score=.9)))
        vlm = RefDetAgent(base_url="http://llm/v1", api_key="", model="test")
        events = []
        with patch.dict(os.environ, {"SGLANG_URL": "http://segment", "REFDET_BASE_URL": "http://llm/v1"}):
            harness = AutoLabelHarness.from_env()
        harness.vlm = vlm
        with patch.object(vlm, "achat_tools", new_callable=AsyncMock) as chat:
            chat.side_effect = [({"role": "assistant", "tool_calls": t}, TokenUsage()) for t in turns]
            result = await harness.arun(self.image.data_url, width=100, height=60,
                                       config=HarnessConfig(max_turns=3), on_event=lambda e: events.append(e))
            schemas = {t["function"]["name"]: t["function"] for t in chat.call_args_list[0].args[1]}
            self.assertIn("run_segment_image", schemas)
            self.assertNotIn("points", schemas["run_sam2"]["parameters"]["properties"])
            messages = chat.call_args_list[-1].args[0]
            observation = next(json.loads(m["content"]) for m in messages if m.get("tool_call_id") == "run_segment_image")
            self.assertEqual(len(observation["instances"]), 2)
            self.assertNotIn("mask_png_base64", json.dumps(observation))
        self.assertEqual(result.stop_reason, "finished")
        self.assertFalse(result.agent_turns[1].tool_calls[-1].ok)
        self.assertTrue(result.verification.vlm_verified)
        self.assertTrue(result.agent_turns[0].tool_calls[-1].has_visual_feedback)
        self.assertTrue(result.verification.passed)
        self.assertEqual(result.tool_stats["segment_image"], 2)
        self.assertEqual(result.tool_stats["sam2_box"], 1)
        self.assertEqual(result.grounded_queries[1].targets[0].bbox, (5, 5, 95, 55))
        self.assertTrue(any(s["operation"] == "subtract" for e in result.elements for s in e["shapes"]))
        self.assertTrue(any(e.get("name") == "run_segment_image" and e["type"] == "tool_end" and e["ok"] for e in events))
        self.assertIsNotNone(result.preview_image)
        # Both tools were available, but neither is forced by a fixed pipeline.
        disabled = _build_agent_tools(sam2_available=False, segment_image_available=False, enable_code_exec=False, enable_crop_zoom=False)
        self.assertNotIn("run_segment_image", [t["function"]["name"] for t in disabled])

    async def test_empty_mask_is_not_stored_as_geometry(self):
        adapter = ImageSegmentationHttpAdapter("http://segment/segment/image")
        self.client(success(data(instances=[{**mask(), "mask_area": 0, "polygons": []}])))
        harness = AutoLabelHarness(RefDetAgent(base_url="http://llm", api_key="", model="test"))
        state = _AgentState(self.image, ["basic_category"])
        result, _ = await harness._dispatch_tool("run_segment_image", {"text": "sofa"}, state, None, HarnessConfig(), adapter)
        self.assertTrue(result["ok"])
        self.assertNotIn("geometry_ref", result["instances"][0])
        self.assertEqual(state.geometry_store, {})

    async def test_exif_orientation_is_normalized_for_all_tools(self):
        buffer = io.BytesIO()
        raw = Image.new("RGB", (80, 40))
        exif = raw.getexif()
        exif[274] = 6
        raw.save(buffer, format="JPEG", exif=exif)
        url = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()
        image = await ingest_image(url)
        self.assertEqual((image.width, image.height), (40, 80))
        self.assertEqual(Image.open(io.BytesIO(image.decode_bytes())).getexif().get(274, 1), 1)

    def test_nested_island_and_hole_survive_preview_and_export(self):
        buffer = io.BytesIO()
        Image.new("RGB", (200, 200), "white").save(buffer, format="PNG")
        image = ImageInput(name="nested.png", width=200, height=200,
                           data_url="data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode())
        target = GroundedTarget(geometry="region", polygons=[
            [(80, 80), (120, 80), (120, 120), (80, 120)],
            [(10, 10), (190, 10), (190, 190), (10, 190)],
        ], polygon_holes=[[], [[(60, 60), (140, 60), (140, 140), (60, 140)]]])
        query = GroundedQuery(query_id="q1", query_type="basic_category", category="基础类别", query="环和岛", targets=[target])
        preview = _render_overlay_preview(image, [query])
        rendered = Image.open(io.BytesIO(base64.b64decode(preview.split(",")[1])))
        self.assertTrue(all(v > 250 for v in rendered.getpixel((70, 100))))
        self.assertLess(min(rendered.getpixel((100, 100))), 245)
        harness = AutoLabelHarness(RefDetAgent(base_url="http://llm", api_key="", model="test"))
        elements, _ = harness._to_studio_payload([query], 0)
        exported = Image.new("L", (200, 200))
        draw = ImageDraw.Draw(exported)
        for shape in elements[0]["shapes"]:
            draw.polygon([(p["x"], p["y"]) for p in shape["points"]], fill=0 if shape["operation"] == "subtract" else 255)
        self.assertEqual(exported.getpixel((70, 100)), 0)
        self.assertEqual(exported.getpixel((100, 100)), 255)
        self.assertEqual(exported.getpixel((30, 100)), 255)

    async def test_interactive_sam2_gateway_uses_same_protocol(self):
        service = self.client(success(data(**mask(), score=.9)))
        with patch.dict(os.environ, {"SGLANG_URL": "http://segment", "SGLANG_API_KEY": "test"}):
            with TestClient(app) as client:
                payload = {"image": self.image.data_url, "image_width": 100, "image_height": 60,
                           "points": [], "box": [10, 10, 90, 50]}
                result = client.post("/api/inference/sam", json=payload)
                self.assertEqual(result.status_code, 200, result.text)
                self.assertTrue(result.json()["polygon_holes"][0])
                payload["points"] = [{"x": 20, "y": 20, "label": 1}]
                self.assertEqual(client.post("/api/inference/sam", json=payload).status_code, 422)
                self.assertTrue(client.get("/api/health").json()["segment_image_configured"])
        self.assertEqual(service.post.call_count, 1)


if __name__ == "__main__":
    unittest.main()
