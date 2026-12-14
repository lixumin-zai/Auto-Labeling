import base64
import io
import json
import unittest
from unittest.mock import AsyncMock, Mock

from PIL import Image, ImageDraw

from harness import AutoLabelHarness, HarnessConfig, ImageInput, _AgentState, _build_agent_tools, render_element_mask_bytes
from refdet import TokenUsage


class LocalVisionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        source = Image.new("RGB", (200, 100), (235, 235, 235))
        draw = ImageDraw.Draw(source)
        draw.rectangle((40, 20, 89, 69), fill=(215, 215, 215))
        draw.rectangle((50, 30, 59, 39), fill=(235, 235, 235))
        draw.rectangle((110, 20, 119, 29), fill=(215, 215, 215))
        draw.point((130, 60), fill=(215, 215, 215))
        buffer = io.BytesIO()
        source.save(buffer, format="PNG")
        image = ImageInput(name="weak.png", width=200, height=100,
                           data_url="data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode())
        self.state = _AgentState(image, ["part", "no_target"])
        self.runtime = AutoLabelHarness(Mock())
        self.config = HarnessConfig(enable_code_exec=False, enable_crop_zoom=False)
        self.box = {"xmin": 100, "ymin": 100, "xmax": 800, "ymax": 800}
        self.seed = {"x": 225, "y": 250}

    async def call(self, name, **args):
        return await self.runtime._dispatch_tool(name, args, self.state, None, self.config)

    async def test_seed_isolation_holes_and_exact_pixel_roundtrip(self):
        for mode in ("dark", "color"):
            result, preview = await self.call("extract_region", mode=mode, bbox=self.box, seed=self.seed, tolerance=5)
            self.assertTrue(result["ok"], result)
            self.assertTrue(preview[1].startswith("data:image/jpeg;base64,"))
            self.assertEqual(result["bbox_px"], (40, 20, 90, 70))
            self.assertEqual(result["mask_area"], 2400)
            self.assertEqual(result["hole_count"], 1)
            self.assertFalse(result["touches_edge"])
            original = result["geometry_ref"]
            dilated, _ = await self.call("refine_mask", geometry_ref=original, mode="dilate")
            self.assertEqual(dilated["before_area"], 2400)
            self.assertEqual(dilated["mask_area"], 52 ** 2 - 8 ** 2)
            restored, _ = await self.call("refine_mask", geometry_ref=dilated["geometry_ref"], mode="erode")
            self.assertEqual(restored["bbox_px"], result["bbox_px"])
            self.assertEqual(restored["mask_area"], result["mask_area"])
            self.assertEqual(self.state.geometry_store[original]["bbox"], result["bbox_px"])
        self.assertFalse(self.state.grounded)

    async def test_threshold_and_noise_removal(self):
        result, _ = await self.call("extract_region", mode="dark", bbox=self.box)
        self.assertEqual(result["threshold"], 215)
        self.assertEqual(result["mask_area"], 2501)
        clean, _ = await self.call("refine_mask", geometry_ref=result["geometry_ref"], mode="open")
        self.assertEqual(clean["mask_area"], 2500)
        self.assertEqual(clean["polygon_count"], 2)
        inverted, _ = await self.call("extract_region", mode="light", bbox=self.box)
        self.assertEqual(inverted["mask_area"], 140 * 70 - 2501)
        self.assertTrue(inverted["touches_edge"])

    async def test_inspection_and_invalid_inputs_leave_no_geometry(self):
        for mode in ("original", "contrast", "sharpen", "edges", "binary"):
            result, preview = await self.call("inspect_region", mode=mode, bbox=self.box, grid_step=50)
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["roi_norm"], [100, 100, 800, 800])
            self.assertTrue(preview)
        for arguments in ({"mode": "color"}, {"mode": "light", "seed": self.seed},
                          {"mode": "dark", "threshold": -1}, {"mode": "dark", "seed": {"x": 1, "y": 2}}):
            result, preview = await self.call("extract_region", bbox=self.box, **arguments)
            self.assertFalse(result["ok"])
            self.assertIsNone(preview)
        self.config.enable_image_tools = False
        result, _ = await self.call("extract_region", mode="dark", bbox=self.box)
        self.assertFalse(result["ok"])
        self.assertFalse(self.state.geometry_store)
        tools = _build_agent_tools(sam2_available=False, enable_crop_zoom=False, enable_code_exec=False,
                                   enable_image_tools=False)
        self.assertFalse({"inspect_region", "extract_region", "refine_mask"} & {tool["function"]["name"] for tool in tools})

    async def test_latest_overlay_reaches_model_even_after_eight_previews(self):
        def call(name, **args):
            return {"id": name, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}

        turns = [
            [call("save_description", summary="浅灰色部件"),
             call("plan_queries", queries=[{"query_id": "q1", "query_type": "part", "query": "左侧方框"}]),
             call("extract_region", mode="dark", seed=self.seed, bbox=self.box)],
            [call("upsert_annotation", query_id="q1", targets=[{"geometry_ref": "mask_1"}]),
             *[call("inspect_region", mode="original", bbox=self.box) for _ in range(8)],
             call("render_and_verify"), call("finish", summary="提前结束")],
            [call("finish", summary="已核查预览图")],
        ]
        self.runtime.vlm.model = "test"
        for limit in (2, 3):
            self.runtime.vlm.achat_tools = AsyncMock(side_effect=[
                ({"role": "assistant", "tool_calls": tools}, TokenUsage()) for tools in turns])
            self.config.max_turns = limit
            result = await self.runtime.arun(self.state.image.data_url, config=self.config)
            self.assertEqual(result.verification.vlm_verified, limit == 3)
            self.assertEqual(result.stop_reason, "finished" if limit == 3 else "max_turns")
        messages = self.runtime.vlm.achat_tools.call_args.args[0]
        observed = [message for message in messages if message["role"] == "user"][-1]["content"]
        previews = [part["image_url"]["url"] for part in observed if part["type"] == "image_url"]
        self.assertEqual(len(previews), 8)
        self.assertEqual(previews[0], result.preview_image)
        exported = Image.open(io.BytesIO(render_element_mask_bytes(result.elements[0], 200, 100)))
        self.assertEqual(exported.getbbox(), (40, 20, 90, 70))
        self.assertEqual(exported.histogram()[255], 2400)
        self.assertEqual(exported.getpixel((55, 35)), 0)

    async def test_invalid_write_is_atomic_and_revisions_require_review(self):
        await self.call("save_description", summary="浅灰色部件")
        query = {"query_id": "q1", "query_type": "part", "query": "左侧方框"}
        await self.call("plan_queries", queries=[query])
        result, _ = await self.call("extract_region", mode="dark", bbox=self.box, seed=self.seed)
        target = {"geometry_ref": result["geometry_ref"]}
        committed, _ = await self.call("upsert_annotation", query_id="q1", targets=[target])
        self.assertTrue(committed["ok"])
        await self.call("render_and_verify")
        self.assertIsNotNone(self.state.last_preview)
        self.assertFalse(self.state.visual_inspected)
        self.state.visual_inspected = True
        failed, _ = await self.call("upsert_annotation", query_id="q1", targets=[target, {"geometry_ref": "missing"}])
        self.assertFalse(failed["ok"])
        self.assertTrue(self.state.visual_inspected)
        self.assertEqual(self.state.repair_count, 0)
        await self.call("upsert_annotation", query_id="q1", targets=[target])
        self.assertIsNone(self.state.last_preview)
        self.assertFalse(self.state.visual_inspected)
        self.assertFalse((await self.call("finish"))[0]["ok"])
        await self.call("plan_queries", queries=[{**query, "query": "右侧方框"}])
        self.assertNotIn("q1", self.state.grounded)
