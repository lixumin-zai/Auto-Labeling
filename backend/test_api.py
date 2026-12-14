"""Contract tests: python -m unittest discover -s backend -v."""
import base64
import io
import json
import os
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

import httpx
from PIL import Image
from fastapi.testclient import TestClient
from harness import (
    AutoLabelHarness,
    HarnessConfig,
    ImageInput,
    _AgentState,
    _build_agent_tools,
    execute_geometry_code,
    execute_vision_python,
)
from main import app
from refdet import (
    QUERY_TYPE_SPECS,
    PricingConfig,
    build_system_prompt,
    compute_token_usage,
    parse_refdet_response,
    resolve_pricing_for_model,
)


def project():
    shape = {"kind": "polygon", "operation": "add", "points": [{"x": 1, "y": 1}, {"x": 8, "y": 1}, {"x": 8, "y": 8}]}
    return {"version": 1, "name": "Test dataset", "images": [{"id": "im1", "name": "image.jpg", "src": "/images/living-room.jpg", "width": 10, "height": 10, "status": "annotating", "elements": [{"id": "e1", "name": "chair", "color": "#15b69a", "visible": True, "shapes": [shape]}, {"id": "e2", "name": "sofa", "color": "#e9ad47", "visible": True, "shapes": [shape]}], "expressions": [{"id": "r1", "text": "seating furniture", "category": "功能语义", "elementIds": ["e1", "e2"]}, {"id": "r2", "text": "the chair", "category": "基础类别", "elementIds": ["e1"]}]}]}


class APITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.env = patch.dict(
            os.environ,
            {
                "GROUNDING_DATABASE": self.temp.name + "/test.sqlite3",
                "SAM_SERVICE_URL": "",
                "SAM_API_KEY": "",
                "SGLANG_URL": "",
                "SGLANG_API_KEY": "",
                "SEGMENT_IMAGE_URL": "",
                "REFDET_BASE_URL": "",
                "REFDET_API_KEY": "",
                "REFDET_MODEL": "",
            },
        )
        self.env.start()
        self.client = TestClient(app)
        self.prompt = {"image": "data:image/png;base64,dGVzdA==", "image_width": 10, "image_height": 10, "points": [{"x": 5, "y": 5, "label": 1}]}

    def tearDown(self):
        self.client.close()
        self.env.stop()
        self.temp.cleanup()

    def test_empty_storage_and_health(self):
        self.assertEqual(self.client.get('/api/project').status_code, 404)
        self.assertFalse(self.client.get('/api/health').json()['sam_configured'])

    def test_task_projects_are_isolated_from_each_other_and_legacy(self):
        legacy = project()
        self.client.put("/api/project", json=legacy)
        grounding = {**project(), "task": "grounding", "name": "Objects"}
        questions = {**project(), "task": "question-det", "name": "Exam"}
        questions["images"][0].update(elements=[], expressions=[])
        for payload in (grounding, questions):
            path = f"/api/projects/{payload['task']}"
            self.assertEqual(self.client.get(path).status_code, 404)
            self.assertEqual(self.client.put(path, json=payload).status_code, 200)
        self.assertEqual(self.client.put("/api/projects/question-det", json=grounding).status_code, 422)
        self.assertEqual(self.client.put("/api/projects/question-det", json={**grounding, "task": "question-det"}).status_code, 422)
        self.assertEqual(self.client.put("/api/projects/grounding", json=questions).status_code, 422)
        self.assertEqual(self.client.get("/api/projects/other").status_code, 422)
        self.assertEqual(self.client.get("/api/projects/grounding").json()["name"], "Objects")
        self.assertEqual(self.client.get("/api/projects/question-det").json()["name"], "Exam")
        self.assertEqual(self.client.get("/api/project").json()["name"], legacy["name"])

    def test_project_round_trip_preserves_many_to_many(self):
        payload = project()
        self.assertEqual(self.client.put('/api/project', json=payload).status_code, 200)
        stored = self.client.get('/api/project').json()
        self.assertEqual(stored['images'][0]['expressions'], payload['images'][0]['expressions'])
        payload['name'] = 'Updated'
        self.client.put('/api/project', json=payload)
        self.assertEqual(self.client.get('/api/project').json()['name'], 'Updated')

    def test_rejects_dangling_relationships(self):
        payload = project()
        payload['images'][0]['expressions'][0]['elementIds'].append('missing')
        self.assertEqual(self.client.put('/api/project', json=payload).status_code, 422)

    def test_retains_unlinked_expression_during_editing(self):
        payload = project()
        payload['images'][0]['expressions'][0]['elementIds'] = []
        self.assertEqual(self.client.put('/api/project', json=payload).status_code, 200)

    def test_sam_requires_configuration_and_valid_prompt(self):
        self.assertEqual(self.client.post('/api/inference/sam', json=self.prompt).status_code, 503)
        self.prompt['points'][0]['x'] = 15
        self.assertEqual(self.client.post('/api/inference/sam', json=self.prompt).status_code, 422)

    def test_sam_forwards_prompts_and_returns_editable_polygons(self):
        polygons = [[[1, 1], [8, 1], [8, 8]]]
        response = httpx.Response(200, json={"polygons": polygons, "score": .97}, request=httpx.Request('POST', 'http://sam/predict'))
        service = AsyncMock()
        service.post.return_value = response
        with patch('main.httpx.AsyncClient') as factory:
            factory.return_value.__aenter__.return_value = service
            result = self.client.post('/api/inference/sam', json={**self.prompt, 'service_url': 'http://sam/predict'})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()['polygons'], polygons)
        self.assertNotIn('service_url', service.post.call_args.kwargs['json'])
        self.assertEqual(service.post.call_args.kwargs['json']['points'], self.prompt['points'])

    def test_sam_rejects_invalid_upstream_output(self):
        response = httpx.Response(200, json={"polygons": [[[1, 1]]]}, request=httpx.Request('POST', 'http://sam/predict'))
        service = AsyncMock()
        service.post.return_value = response
        with patch('main.httpx.AsyncClient') as factory:
            factory.return_value.__aenter__.return_value = service
            result = self.client.post('/api/inference/sam', json={**self.prompt, 'service_url': 'http://sam/predict'})
        self.assertEqual(result.status_code, 502)

    def test_sam_validates_box_order(self):
        payload = {**self.prompt, 'points': [], 'box': [8, 8, 2, 2]}
        self.assertEqual(self.client.post('/api/inference/sam', json=payload).status_code, 422)

    def test_query_schema_exposes_nine_active_query_forms(self):
        res = self.client.get('/api/query-schema')
        self.assertEqual(res.status_code, 200)
        qtypes = res.json()['query_types']
        labels = [item['label'] for item in qtypes]
        self.assertEqual(
            labels,
            ['点', '线', '文本', '基础类别', '文本指代', '状态', '空间与方位', '序数', '部件级指代', '无目标 / 拒识'],
        )
        text_spec = next(item for item in qtypes if item['key'] == 'text')
        self.assertEqual(text_spec['group'], 'text')
        self.assertEqual(text_spec['geometry'], 'region')
        self.assertNotIn('外观属性', labels)
        self.assertNotIn('功能与常识推理', labels)

    def test_project_supports_point_line_and_no_target_queries(self):
        payload = project()
        payload['images'][0]['elements'].extend([
            {
                'id': 'pt1',
                'name': '点A',
                'color': '#0ea5e9',
                'visible': True,
                'shapes': [{'kind': 'point', 'operation': 'add', 'points': [{'x': 4, 'y': 5}]}],
            },
            {
                'id': 'ln1',
                'name': '线段AB',
                'color': '#6366f1',
                'visible': True,
                'shapes': [{'kind': 'line', 'operation': 'add', 'lineKind': 'segment', 'points': [{'x': 1, 'y': 2}, {'x': 7, 'y': 8}]}],
            },
        ])
        payload['images'][0]['expressions'].extend([
            {'id': 'r-pt', 'text': '点A', 'category': '点', 'elementIds': ['pt1']},
            {'id': 'r-ln', 'text': '线段AB', 'category': '线', 'elementIds': ['ln1']},
            {'id': 'r-neg', 'text': '绿色的酒精灯', 'category': '无目标 / 拒识', 'elementIds': []},
        ])
        self.assertEqual(self.client.put('/api/project', json=payload).status_code, 200)
        stored = self.client.get('/api/project').json()
        kinds = {el['id']: el['shapes'][0]['kind'] for el in stored['images'][0]['elements']}
        self.assertEqual(kinds['pt1'], 'point')
        self.assertEqual(kinds['ln1'], 'line')

    def test_refdet_parser_and_endpoint_convert_all_query_forms(self):
        sample_json = {
            "items": [
                {"query_type": "point", "query": "点A", "targets": [{"label": "点A", "point": [500, 250]}]},
                {
                    "query_type": "line",
                    "query": "光线传播路径",
                    "targets": [{"label": "光线路径", "line_kind": "path", "points": [[100, 100], [500, 400], [800, 900]]}],
                },
                {"query_type": "text", "query": '文本"A"', "targets": [{"label": '文本"A"', "bbox": [120, 120, 170, 160]}]},
                {
                    "query_type": "basic_category",
                    "query": "酒精灯",
                    "targets": [
                        {"label": "酒精灯 1", "bbox": [200, 100, 600, 300]},
                        {"label": "酒精灯 2", "bbox": [200, 500, 600, 700]},
                    ],
                },
                {"query_type": "part", "query": "酒精灯的灯芯", "targets": [{"label": "灯芯", "bbox": [200, 180, 260, 220]}]},
                {"query_type": "no_target", "query": "显微镜", "targets": [{"label": "ignored", "bbox": [0, 0, 100, 100]}]},
                {"query_type": "外观属性", "query": "白色的纱布", "targets": [{"label": "纱布", "bbox": [10, 10, 50, 50]}]},
            ]
        }
        parsed = parse_refdet_response(f"```json\n{json.dumps(sample_json, ensure_ascii=False)}\n```")
        self.assertEqual([i.query_type for i in parsed.items], ['point', 'line', 'text', 'basic_category', 'part', 'no_target'])
        self.assertEqual(parsed.items[-1].targets, [])
        self.assertIn('严禁包含物体的其余部分', build_system_prompt())
        self.assertEqual(len(QUERY_TYPE_SPECS), 10)

        # Unconfigured endpoint returns 503
        req_body = {
            "image": "data:image/png;base64,dGVzdA==",
            "image_width": 1000,
            "image_height": 800,
        }
        self.assertEqual(self.client.post('/api/inference/refdet', json=req_body).status_code, 503)

        # Configured endpoint parses and converts coordinates to image pixels
        upstream = httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps(sample_json, ensure_ascii=False)}}]},
            request=httpx.Request('POST', 'http://vlm/v1/chat/completions'),
        )
        service = AsyncMock()
        service.post.return_value = upstream
        with patch('refdet.httpx.AsyncClient') as factory:
            factory.return_value.__aenter__.return_value = service
            res = self.client.post(
                '/api/inference/refdet',
                json={**req_body, 'base_url': 'http://vlm/v1', 'api_key': 'sk-test', 'model': 'test-vlm'},
            )
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(len(body['elements']), 6)
        self.assertEqual(len(body['expressions']), 6)
        pt_el = next(el for el in body['elements'] if el['shapes'][0]['kind'] == 'point')
        self.assertEqual(pt_el['shapes'][0]['points'], [{'x': 250.0, 'y': 400.0}])
        neg_expr = next(ex for ex in body['expressions'] if ex['category'] == '无目标 / 拒识')
        self.assertEqual(neg_expr['elementIds'], [])

    def test_six_stage_harness_with_sam2_and_verification(self):
        def make_tc(tc_id: str, name: str, args: dict):
            return {
                "id": tc_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
            }

        sample_usage = {
            "prompt_tokens": 1000,
            "completion_tokens": 200,
            "total_tokens": 1200,
            "prompt_tokens_details": {"cached_tokens": 400},
        }

        # Turn 1: save_description + plan_queries (including deprecated 外观属性 which must be rejected)
        turn1 = {
            "role": "assistant",
            "content": "先保存图像描述并规划 5 条覆盖多形式的 Query",
            "tool_calls": [
                make_tc(
                    "tc1",
                    "save_description",
                    {
                        "domain": "物理实验",
                        "summary": "桌面左侧放置一台点燃的酒精灯，右侧为圆形烧杯与标号U。",
                        "key_objects": ["酒精灯", "酒精灯的灯芯", "圆形烧杯"],
                        "text_labels": ["A", "U"],
                        "spatial_relations": ["酒精灯位于烧杯左侧"],
                    },
                ),
                make_tc(
                    "tc2",
                    "plan_queries",
                    {
                        "queries": [
                            {"query_id": "q1", "query_type": "point", "query": "点A"},
                            {"query_id": "q2", "query_type": "part", "query": "酒精灯的灯芯"},
                            {"query_id": "q3", "query_type": "basic_category", "query": "圆形烧杯"},
                            {"query_id": "q4", "query_type": "text_ref", "query": "小车A"},
                            {"query_id": "q5", "query_type": "no_target", "query": "显微镜"},
                            {"query_id": "q6", "query_type": "外观属性", "query": "白色的纱布"},
                        ]
                    },
                ),
            ],
        }
        # Turn 2: call SAM2 for part q2, deliberately trigger a python sandbox error for q3, commit q1/q4/q5
        turn2 = {
            "role": "assistant",
            "content": "按目标特性选择不同工具执行标注",
            "tool_calls": [
                make_tc(
                    "tc3",
                    "run_sam2",
                    {"label": "灯芯", "bbox": {"xmin": 150, "ymin": 200, "xmax": 260, "ymax": 350}},
                ),
                make_tc(
                    "tc4",
                    "run_python",
                    {"label": "圆形烧杯", "code": "import os\nresult = {}"},
                ),
                make_tc(
                    "tc5",
                    "upsert_annotation",
                    {"query_id": "q1", "targets": [{"label": "点A", "point": {"x": 200, "y": 500}}]},
                ),
                make_tc(
                    "tc6",
                    "upsert_annotation",
                    {
                        "query_id": "q4",
                        "targets": [
                            {"label": "小车A", "bbox": {"xmin": 750, "ymin": 100, "xmax": 810, "ymax": 170}}
                        ],
                    },
                ),
                make_tc("tc7", "upsert_annotation", {"query_id": "q5", "targets": []}),
            ],
        }
        # Turn 3: Agent sees tc4 error, fixes python code without import, commits q2(sam_1) & q3(geom_2), calls render_and_verify
        turn3 = {
            "role": "assistant",
            "content": "修复几何代码并提交 SAM2 与椭圆轮廓结果，然后运行校验",
            "tool_calls": [
                make_tc(
                    "tc8",
                    "run_python",
                    {
                        "label": "圆形烧杯",
                        "bbox": {"xmin": 500, "ymin": 300, "xmax": 700, "ymax": 550},
                        "code": "x1, y1, x2, y2 = bbox\nresult = {'polygon': ellipse_polygon((x1+x2)/2, (y1+y2)/2, (x2-x1)/2, (y2-y1)/2, 16)}",
                    },
                ),
                make_tc(
                    "tc9",
                    "upsert_annotation",
                    {"query_id": "q2", "targets": [{"label": "灯芯", "geometry_ref": "sam_1"}]},
                ),
            ],
        }
        turn4 = {
            "role": "assistant",
            "content": "提交修复后的 q3 椭圆并完成校验",
            "tool_calls": [
                make_tc(
                    "tc10",
                    "upsert_annotation",
                    {"query_id": "q3", "targets": [{"label": "圆形烧杯", "geometry_ref": "geom_2"}]},
                ),
                make_tc("tc11", "render_and_verify", {"visual_inspect": True}),
            ],
        }
        turn5 = {
            "role": "assistant",
            "content": "已查看叠加图，目标位置正确",
            "tool_calls": [
                make_tc("tc12", "finish", {"summary": "全部 5 条 Query 已标注并通过校验"}),
            ],
        }

        vlm_responses = [
            httpx.Response(
                200,
                json={"choices": [{"message": msg}], "usage": sample_usage},
                request=httpx.Request("POST", "http://vlm/v1/chat/completions"),
            )
            for msg in (turn1, turn2, turn3, turn4, turn5)
        ]
        sam2_poly = [[[155.0, 165.0], [250.0, 165.0], [255.0, 275.0], [152.0, 278.0]]]
        sam2_resp = httpx.Response(
            200,
            json={"polygons": sam2_poly, "score": 0.96},
            request=httpx.Request("POST", "http://sam2/predict"),
        )

        buffer = io.BytesIO()
        Image.new("RGB", (1000, 800), "white").save(buffer, format="PNG")
        vlm_queue = list(vlm_responses)
        sam2_calls = 0

        async def route_post(url, **kwargs):
            nonlocal sam2_calls
            if "sam2" in str(url):
                sam2_calls += 1
                return sam2_resp
            return vlm_queue.pop(0)

        shared_client = AsyncMock()
        shared_client.post.side_effect = route_post

        with patch("httpx.AsyncClient") as client_factory:
            client_factory.return_value.__aenter__.return_value = shared_client
            res = self.client.post(
                "/api/harness/auto-label",
                json={
                    "image": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode(),
                    "image_width": 1000,
                    "image_height": 800,
                    "image_name": "lab.png",
                    "base_url": "http://vlm/v1",
                    "api_key": "sk-test",
                    "model": "test-vlm",
                    "sam2_url": "http://sam2/predict",
                    "enable_sam2": True,
                    "enable_code_exec": True,
                    "max_turns": 8,
                    "max_cost_cny": 1.0,
                },
            )

        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["mode"], "agent_loop")
        self.assertEqual(body["stop_reason"], "finished")
        self.assertEqual(len(body["agent_turns"]), 5)
        self.assertTrue(body["verification"]["vlm_verified"])
        # Turn 2 run_python error was returned to agent (ok=False) and repaired in Turn 3 (ok=True)
        t2_py = next(c for c in body["agent_turns"][1]["tool_calls"] if c["name"] == "run_python")
        t3_py = next(c for c in body["agent_turns"][2]["tool_calls"] if c["name"] == "run_python")
        self.assertFalse(t2_py["ok"])
        self.assertTrue(t3_py["ok"])
        # Only the 1 sam2 target called SAM2 (not text_ref or code_exec!)
        self.assertEqual(sam2_calls, 1)
        self.assertIn("【图像描述】lab.png", body["description_text"])
        self.assertEqual(len(body["planned_queries"]), 5)
        self.assertTrue(body["verification"]["passed"])
        self.assertEqual(body["tool_stats"]["sam2_box"], 1)
        self.assertEqual(body["tool_stats"]["code_exec"], 1)
        self.assertEqual(body["tool_stats"]["bbox_direct"], 1)
        self.assertEqual(body["tool_stats"]["vlm_point"], 1)
        self.assertEqual(body["cost"]["total_calls"], 5)
        self.assertAlmostEqual(body["cost"]["total_cost"], 0.0408, places=5)

    def test_cost_calculation_and_geometry_sandbox_security(self):
        pricing = PricingConfig(input_per_m=4.8, output_per_m=24.0, cache_hit_per_m=1.2)
        usage = compute_token_usage(
            {
                "prompt_tokens": 1_000_000,
                "completion_tokens": 100_000,
                "prompt_tokens_details": {"cached_tokens": 500_000},
            },
            pricing,
        )
        # 500k uncached * 4.8/1M = 2.4; 500k cached * 1.2/1M = 0.6; 100k out * 24/1M = 2.4 => 5.4
        self.assertAlmostEqual(usage.input_cost, 2.4, places=5)
        self.assertAlmostEqual(usage.cache_hit_cost, 0.6, places=5)
        self.assertAlmostEqual(usage.output_cost, 2.4, places=5)
        self.assertAlmostEqual(usage.total_cost, 5.4, places=5)

        # Safe geometry code works
        out = execute_geometry_code(
            "p = line_intersection((0,0), (100,100), (0,100), (100,0))\nresult = {'point': p}",
            width=200,
            height=200,
        )
        self.assertEqual(out["point"], (50.0, 50.0))

        # Unsafe imports / dunders are rejected
        with self.assertRaises(ValueError):
            execute_geometry_code("import os\nresult = {'point': (1,1)}", width=100, height=100)
        with self.assertRaises(ValueError):
            execute_geometry_code("x = ().__class__\nresult = {'point': (1,1)}", width=100, height=100)

    def test_project_persists_image_description_and_cost(self):
        payload = project()
        payload["images"][0]["description"] = "【图像描述】image.jpg（室内场景）\n测试描述文本"
        self.assertEqual(self.client.put("/api/project", json=payload).status_code, 200)
        stored = self.client.get("/api/project").json()
        self.assertEqual(stored["images"][0]["description"], payload["images"][0]["description"])

    def test_harness_stream_emits_live_events_and_final_result(self):
        def make_tc(tc_id: str, name: str, args: dict):
            return {
                "id": tc_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
            }

        usage = {
            "prompt_tokens": 500,
            "completion_tokens": 100,
            "total_tokens": 600,
            "prompt_tokens_details": {"cached_tokens": 200},
        }
        turn1 = {
            "role": "assistant",
            "content": "保存场景描述并规划 2 条 Query",
            "tool_calls": [
                make_tc(
                    "s1",
                    "save_description",
                    {"domain": "几何图形", "summary": "画面包含一个点A和一块矩形区域。"},
                ),
                make_tc(
                    "s2",
                    "plan_queries",
                    {
                        "queries": [
                            {"query_id": "q1", "query_type": "point", "query": "点A"},
                            {"query_id": "q2", "query_type": "basic_category", "query": "蓝色矩形"},
                        ]
                    },
                ),
            ],
        }
        turn2 = {
            "role": "assistant",
            "content": "标注全部 Query 并自检结束",
            "tool_calls": [
                make_tc(
                    "s3",
                    "upsert_annotation",
                    {"query_id": "q1", "targets": [{"label": "点A", "point": {"x": 200, "y": 300}}]},
                ),
                make_tc(
                    "s4",
                    "upsert_annotation",
                    {
                        "query_id": "q2",
                        "targets": [
                            {"label": "蓝色矩形", "bbox": {"xmin": 400, "ymin": 400, "xmax": 700, "ymax": 700}}
                        ],
                    },
                ),
                make_tc("s5", "render_and_verify", {"visual_inspect": False}),
                make_tc("s6", "finish", {"summary": "完成标注"}),
            ],
        }

        def make_sse_lines(msg: dict, usage_obj: dict) -> list[str]:
            lines: list[str] = []
            if msg.get("reasoning_content"):
                lines.append(
                    "data: " + json.dumps({"choices": [{"delta": {"reasoning_content": msg["reasoning_content"]}}]}, ensure_ascii=False)
                )
            text = msg.get("content") or ""
            if text:
                mid = max(1, len(text) // 2)
                for piece in (text[:mid], text[mid:]):
                    if piece:
                        lines.append("data: " + json.dumps({"choices": [{"delta": {"content": piece}}]}, ensure_ascii=False))
            for idx, tc in enumerate(msg.get("tool_calls") or []):
                args_str = tc["function"]["arguments"]
                split_at = max(1, len(args_str) // 2)
                lines.append(
                    "data: "
                    + json.dumps(
                        {
                            "choices": [
                                {
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": idx,
                                                "id": tc["id"],
                                                "type": "function",
                                                "provider_specific_fields": {"thought_signature": f"sig_{idx}"},
                                                "function": {"name": tc["function"]["name"], "arguments": args_str[:split_at]},
                                            }
                                        ]
                                    }
                                }
                            ]
                        },
                        ensure_ascii=False,
                    )
                )
                if args_str[split_at:]:
                    lines.append(
                        "data: "
                        + json.dumps(
                            {
                                "choices": [
                                    {
                                        "delta": {
                                            "tool_calls": [
                                                {"index": idx, "function": {"arguments": args_str[split_at:]}}
                                            ]
                                        }
                                    }
                                ]
                            },
                            ensure_ascii=False,
                        )
                    )
            lines.append("data: " + json.dumps({"choices": [], "usage": usage_obj}, ensure_ascii=False))
            lines.append("data: [DONE]")
            return lines

        turn1["reasoning_content"] = "先观察画面中的点A与矩形区域。"

        class FakeStreamResponse:
            def __init__(self, sse_lines: list[str]):
                self.status_code = 200
                self.is_success = True
                self.headers = {"content-type": "text/event-stream; charset=utf-8"}
                self._lines = sse_lines

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

            async def aiter_lines(self):
                for ln in self._lines:
                    yield ln

        stream_queue = [FakeStreamResponse(make_sse_lines(msg, usage)) for msg in (turn1, turn2)]
        shared_client = AsyncMock()
        shared_client.stream = lambda *args, **kwargs: stream_queue.pop(0)

        with patch("httpx.AsyncClient") as client_factory:
            client_factory.return_value.__aenter__.return_value = shared_client
            res = self.client.post(
                "/api/harness/auto-label/stream",
                json={
                    "image": "data:image/png;base64,dGVzdA==",
                    "image_width": 1000,
                    "image_height": 800,
                    "image_name": "stream.png",
                    "base_url": "http://vlm/v1",
                    "api_key": "sk-test",
                    "model": "test-vlm",
                    "enable_sam2": False,
                    "enable_visual_inspect": False,
                    "max_turns": 6,
                    "max_cost_cny": 1.0,
                },
            )

        self.assertEqual(res.status_code, 200)
        self.assertIn("application/x-ndjson", res.headers.get("content-type", ""))
        events = [json.loads(line) for line in res.text.splitlines() if line.strip()]
        types = [e["type"] for e in events]
        self.assertEqual(types[0], "start")
        self.assertEqual(types[-1], "result")
        self.assertIn("turn_start", types)
        self.assertIn("assistant_delta", types)
        self.assertIn("assistant_response", types)
        self.assertIn("tool_start", types)
        self.assertIn("tool_end", types)
        self.assertIn("turn_end", types)

        # Verify streamed reasoning, content, and tool_args deltas arrived before assistant_response
        deltas = [e for e in events if e["type"] == "assistant_delta"]
        channels = {e["channel"] for e in deltas}
        self.assertEqual(channels, {"reasoning", "content", "tool_args"})
        t1_content = "".join(e["delta"] for e in deltas if e["turn"] == 1 and e["channel"] == "content")
        self.assertEqual(t1_content, turn1["content"])
        self.assertLess(types.index("assistant_delta"), types.index("assistant_response"))

        # Verify save_description & plan_queries live payloads
        desc_evt = next(e for e in events if e["type"] == "tool_end" and e["name"] == "save_description")
        self.assertIn("【图像描述】stream.png", desc_evt["description_text"])
        plan_evt = next(e for e in events if e["type"] == "tool_end" and e["name"] == "plan_queries")
        self.assertEqual(len(plan_evt["planned_queries"]), 2)
        upsert_evt = next(e for e in events if e["type"] == "tool_end" and e["name"] == "upsert_annotation")
        self.assertEqual(upsert_evt["query_id"], "q1")
        self.assertFalse(upsert_evt["is_repair"])

        final_result = events[-1]["result"]
        self.assertEqual(final_result["stop_reason"], "finished")
        self.assertEqual(len(final_result["elements"]), 2)
        self.assertEqual(len(final_result["expressions"]), 2)
        self.assertEqual(final_result["cost"]["total_calls"], 2)

    def test_models_endpoint_and_gemini_cny_conversion(self):
        with patch.dict(os.environ, {"USD_TO_CNY_RATE": "6.7", "REFDET_MODEL": "doubao-seed-2-1-pro-260915"}):
            res = self.client.get("/api/models")
            self.assertEqual(res.status_code, 200)
            data = res.json()
            self.assertEqual(data["currency"], "CNY")
            self.assertAlmostEqual(data["usd_to_cny_rate"], 6.7, places=4)
            ids = [m["id"] for m in data["models"]]
            self.assertIn("doubao-seed-2-1-pro-260915", ids)
            self.assertIn("gemini-4-hydrogen", ids)

            gemini = next(m for m in data["models"] if m["id"] == "gemini-4-hydrogen")
            self.assertEqual(gemini["context_window"], "1M")
            self.assertEqual(gemini["max_output"], "64K")
            self.assertEqual(gemini["native_currency"], "USD")
            self.assertEqual(gemini["pricing"]["currency"], "CNY")
            self.assertAlmostEqual(gemini["pricing"]["input_per_m"], 1.05 * 6.7, places=5)
            self.assertAlmostEqual(gemini["pricing"]["output_per_m"], 5.25 * 6.7, places=5)
            self.assertAlmostEqual(gemini["pricing"]["cache_hit_per_m"], 0.053 * 6.7, places=5)

            resolved = resolve_pricing_for_model("gemini-4-hydrogen")
            self.assertEqual(resolved.currency, "CNY")
            self.assertAlmostEqual(resolved.input_per_m, 7.035, places=5)
            self.assertAlmostEqual(resolved.output_per_m, 35.175, places=5)
            self.assertAlmostEqual(resolved.cache_hit_per_m, 0.3551, places=5)

        # Verify configurable USD_TO_CNY_RATE takes effect dynamically
        with patch.dict(os.environ, {"USD_TO_CNY_RATE": "7.0"}):
            resolved_7 = resolve_pricing_for_model("gemini-4-hydrogen")
            self.assertAlmostEqual(resolved_7.input_per_m, 7.35, places=5)
            self.assertAlmostEqual(resolved_7.output_per_m, 36.75, places=5)
            self.assertAlmostEqual(resolved_7.cache_hit_per_m, 0.371, places=5)

    def test_agent_tool_schemas_are_vertex_gemini_compatible(self):
        forbidden = {"exclusiveMinimum", "exclusiveMaximum", "additionalProperties", "$schema", "default"}

        def walk(node):
            if isinstance(node, dict):
                for k, v in node.items():
                    self.assertNotIn(k, forbidden)
                    if k == "enum" and isinstance(v, list):
                        self.assertTrue(all(isinstance(item, str) for item in v))
                    walk(v)
            elif isinstance(node, list):
                for item in node:
                    walk(item)

        for pts in (True, False):
            tools = _build_agent_tools(
                sam2_available=True,
                segment_image_available=True,
                enable_code_exec=True,
                enable_crop_zoom=True,
                sam2_supports_points=pts,
            )
            walk(tools)

    def test_vision_python_workbench_and_reuse_query_many_to_many(self):
        import asyncio
        from PIL import Image, ImageDraw

        # Create a synthetic image with a dark square in the center
        im = Image.new("RGB", (200, 100), (240, 240, 240))
        ImageDraw.Draw(im).rectangle((60, 20, 140, 80), fill=(20, 30, 40))

        # 1) Pure visual inspection + grid crop + print (no result required)
        inspect_out = execute_vision_python(
            "import math\ncrop = crop_norm(200, 100, 800, 900, scale=2.0, grid=True)\n"
            "show_image(crop, '网格放大图')\nprint('size', crop.size, round(math.pi, 2))",
            width=200,
            height=100,
            pil_image=im,
        )
        self.assertIn("size", inspect_out["stdout"])
        self.assertIn("3.14", inspect_out["stdout"])
        self.assertEqual(len(inspect_out["visuals"]), 1)
        self.assertTrue(inspect_out["visuals"][0][1].startswith("data:image/jpeg;base64,"))

        # 2) Pixel thresholding + mask_to_polygons + batch geometries
        seg_out = execute_vision_python(
            "gray = image.convert('L')\n"
            "mask = gray.point(lambda p: 255 if p < 100 else 0)\n"
            "polys = mask_to_polygons(mask, min_area=50, simplify_eps=1.5)\n"
            "result = {'geometries': {'sq': {'polygons': polys}, 'pt': {'point': to_px(500, 500)}}}",
            width=200,
            height=100,
            pil_image=im,
        )
        self.assertIn("sq", seg_out["geometries"])
        self.assertIn("pt", seg_out["geometries"])
        self.assertEqual(seg_out["geometries"]["pt"]["point"], (100.0, 50.0))
        self.assertGreaterEqual(len(seg_out["geometries"]["sq"]["polygons"]), 1)

        # 3) Disallowed imports remain blocked, single _ discard works, and out-of-bounds 0-1000 confusion is rejected clearly
        with self.assertRaises(ValueError):
            execute_vision_python("from pathlib import Path\nprint(Path('.'))", width=200, height=100, pil_image=im)
        underscore_ok = execute_vision_python("total = sum(1 for _ in range(3))\nprint('ok', total)", width=200, height=100, pil_image=im)
        self.assertIn("ok 3", underscore_ok["stdout"])
        with self.assertRaises(ValueError) as ctx_oob:
            execute_vision_python("result = {'polygon': bbox_poly(100, 400, 300, 700)}", width=200, height=100, pil_image=im)
        self.assertIn("to_px", str(ctx_oob.exception))

        # 4) also_query_ids & reuse_query_id share ONE Studio Element across multiple Query forms + text_ref check
        async def check_reuse():
            buf = __import__("io").BytesIO()
            im.save(buf, format="PNG")
            import base64
            data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
            img_in = ImageInput(image_id="im_reuse", name="sq.png", data_url=data_url, width=200, height=100)
            state = _AgentState(img_in, ["basic_category", "spatial", "ordinal", "text_ref"])
            harness = AutoLabelHarness(vlm=None)  # type: ignore[arg-type]
            cfg = HarnessConfig(max_queries=24)
            await harness._dispatch_tool(
                "plan_queries",
                {
                    "queries": [
                        {"query_id": "q1", "query_type": "basic_category", "query": "小车"},
                        {"query_id": "q2", "query_type": "spatial", "query": "画面正中央的小车"},
                        {"query_id": "q3", "query_type": "ordinal", "query": "从左数第一辆小车"},
                        {"query_id": "q4", "query_type": "text_ref", "query": "小车A"},
                    ]
                },
                state,
                None,
                cfg,
            )
            # Bind q1 + q2 + q4 in a SINGLE call via also_query_ids, then bind q3 via reuse_query_id
            r1, _ = await harness._dispatch_tool(
                "upsert_annotation",
                {
                    "query_id": "q1",
                    "also_query_ids": ["q2", "q4"],
                    "targets": [{"label": "小车A", "bbox": {"xmin": 300, "ymin": 200, "xmax": 700, "ymax": 800}}],
                },
                state,
                None,
                cfg,
            )
            r3, _ = await harness._dispatch_tool(
                "upsert_annotation",
                {"query_id": "q3", "reuse_query_id": "q1", "target_index": 0},
                state,
                None,
                cfg,
            )
            self.assertTrue(r1["ok"])
            self.assertEqual(r1["bound_query_ids"], ["q1", "q2", "q4"])
            self.assertTrue(r3["ok"])
            elements, expressions = harness._to_studio_payload(state.grounded_list(), 0)
            # All 4 distinct expressions point to ONE shared element!
            self.assertEqual(len(elements), 1)
            self.assertEqual(len(expressions), 4)
            for ex in expressions:
                self.assertEqual(ex["elementIds"], [elements[0]["id"]])
            _, report_ok = harness._verify_deterministic(state, cfg, apply_drop=False)
            self.assertFalse(any(i.code == "LOW_EXPRESSIONS_PER_ELEMENT" for i in report_ok.issues))
            self.assertFalse(any(i.code == "TEXT_REF_MISUSED_FOR_LITERAL_TEXT" for i in report_ok.issues))

            # Verify literal-text misuse under text_ref triggers warning
            await harness._dispatch_tool(
                "plan_queries",
                {"queries": [{"query_id": "q5", "query_type": "text_ref", "query": '文本"A"'}]},
                state,
                None,
                cfg,
            )
            await harness._dispatch_tool(
                "upsert_annotation",
                {"query_id": "q5", "reuse_query_id": "q1"},
                state,
                None,
                cfg,
            )
            _, report_warn = harness._verify_deterministic(state, cfg, apply_drop=False)
            self.assertTrue(any(i.code == "TEXT_REF_MISUSED_FOR_LITERAL_TEXT" for i in report_warn.issues))

        asyncio.run(check_reuse())

    def test_fine_grained_nested_recall_diagnostics_and_high_contour_mask(self) -> None:
        import asyncio
        from PIL import Image, ImageDraw
        from harness import AutoLabelHarness, HarnessConfig, ImageInput, _AgentState, _vision_mask_to_polygons

        # 1) mask_to_polygons supports >12 small fine-grained contours (e.g. 15 binding posts)
        mask = Image.new("L", (400, 300), 0)
        draw = ImageDraw.Draw(mask)
        for idx in range(15):
            cx = 30 + (idx % 5) * 75
            cy = 40 + (idx // 5) * 90
            draw.rectangle([cx - 8, cy - 8, cx + 8, cy + 8], fill=255)
        polys = _vision_mask_to_polygons(mask, 400, 300, min_area=16.0, simplify_eps=1.0)
        self.assertEqual(len(polys), 15)

        # 2) save_description fine_grained_parts + LOW_FINE_GRAINED_COVERAGE triggers when macro-only and clears when nested parts are added
        async def check_fine_grained():
            img = Image.new("RGB", (400, 300), (255, 255, 255))
            buf = __import__("io").BytesIO()
            img.save(buf, format="PNG")
            import base64
            data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
            img_in = ImageInput(image_id="im_fg", name="circuit.png", data_url=data_url, width=400, height=300)
            state = _AgentState(img_in, ["basic_category", "text_ref", "spatial", "ordinal", "part"])
            harness = AutoLabelHarness(vlm=None)  # type: ignore[arg-type]
            cfg = HarnessConfig(max_queries=36)

            await harness._dispatch_tool(
                "save_description",
                {
                    "domain": "物理电路图",
                    "summary": "两台器材示意图",
                    "key_objects": ["电流表", "开关S1"],
                    "fine_grained_parts": ["电流表-接线柱", "电流表0.6接线柱", "电流表3接线柱"],
                },
                state,
                None,
                cfg,
            )
            self.assertIn("内部细粒度部件：电流表-接线柱", state.description.to_plain_text("circuit.png"))

            # Macro-only 8 queries (2 macro elements x 4 expressions each) -> should warn LOW_FINE_GRAINED_COVERAGE
            await harness._dispatch_tool(
                "plan_queries",
                {
                    "queries": [
                        {"query_id": "q1", "query_type": "basic_category", "query": "电流表"},
                        {"query_id": "q2", "query_type": "spatial", "query": "左侧的电流表"},
                        {"query_id": "q3", "query_type": "ordinal", "query": "从左数第一个器件"},
                        {"query_id": "q4", "query_type": "text_ref", "query": "表盘标有A的电流表"},
                        {"query_id": "q5", "query_type": "basic_category", "query": "刀开关"},
                        {"query_id": "q6", "query_type": "spatial", "query": "右侧的刀开关"},
                        {"query_id": "q7", "query_type": "ordinal", "query": "从左数第二个器件"},
                        {"query_id": "q8", "query_type": "text_ref", "query": "开关S1"},
                    ]
                },
                state,
                None,
                cfg,
            )
            await harness._dispatch_tool(
                "upsert_annotation",
                {
                    "query_id": "q1",
                    "also_query_ids": ["q2", "q3", "q4"],
                    "targets": [{"label": "电流表", "bbox": {"xmin": 50, "ymin": 200, "xmax": 400, "ymax": 850}}],
                },
                state,
                None,
                cfg,
            )
            await harness._dispatch_tool(
                "upsert_annotation",
                {
                    "query_id": "q5",
                    "also_query_ids": ["q6", "q7", "q8"],
                    "targets": [{"label": "开关S1", "bbox": {"xmin": 550, "ymin": 200, "xmax": 900, "ymax": 850}}],
                },
                state,
                None,
                cfg,
            )
            _, report_macro = harness._verify_deterministic(state, cfg, apply_drop=False)
            self.assertTrue(any(i.code == "LOW_FINE_GRAINED_COVERAGE" for i in report_macro.issues))

            # Add nested internal binding posts (inside ammeter) with collective + multi-expression queries
            await harness._dispatch_tool(
                "plan_queries",
                {
                    "queries": [
                        {"query_id": "q9", "query_type": "basic_category", "query": "电流表的接线柱"},
                        {"query_id": "q10", "query_type": "part", "query": "电流表的负接线柱"},
                        {"query_id": "q11", "query_type": "text_ref", "query": "电流表的0.6接线柱"},
                        {"query_id": "q12", "query_type": "ordinal", "query": "电流表从左数第二个接线柱"},
                        {"query_id": "q13", "query_type": "part", "query": "电流表的中间接线柱"},
                    ]
                },
                state,
                None,
                cfg,
            )
            post1 = {"label": "负接线柱", "bbox": {"xmin": 90, "ymin": 680, "xmax": 140, "ymax": 760}}
            post2 = {"label": "0.6接线柱", "bbox": {"xmin": 200, "ymin": 680, "xmax": 250, "ymax": 760}}
            post3 = {"label": "3接线柱", "bbox": {"xmin": 310, "ymin": 680, "xmax": 360, "ymax": 760}}
            await harness._dispatch_tool("upsert_annotation", {"query_id": "q9", "targets": [post1, post2, post3]}, state, None, cfg)
            await harness._dispatch_tool("upsert_annotation", {"query_id": "q10", "reuse_query_id": "q9", "target_index": 0}, state, None, cfg)
            await harness._dispatch_tool(
                "upsert_annotation",
                {"query_id": "q11", "also_query_ids": ["q12", "q13"], "reuse_query_id": "q9", "target_index": 1},
                state,
                None,
                cfg,
            )
            _, report_nested = harness._verify_deterministic(state, cfg, apply_drop=False)
            codes_nested = {i.code for i in report_nested.issues}
            self.assertNotIn("LOW_FINE_GRAINED_COVERAGE", codes_nested)
            self.assertNotIn("LOW_EXPRESSIONS_PER_ELEMENT", codes_nested)

        asyncio.run(check_fine_grained())

    def test_external_services_fastapi_endpoints(self) -> None:
        from PIL import Image
        import base64, io

        im = Image.new("RGB", (200, 100), (245, 245, 245))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        # 1) GET /api/services/status never leaks secret keys
        with patch.dict(
            os.environ,
            {
                "SGLANG_URL": "http://10.195.0.3:45678",
                "SGLANG_API_KEY": "super-secret-seg-key",
                "REFDET_BASE_URL": "http://vlm.local/v1",
                "REFDET_API_KEY": "super-secret-llm-key",
                "DOUBAO_GROUNDING_MODEL": "doubao-seed-2-1-pro-260915",
            },
            clear=False,
        ):
            status_res = self.client.get("/api/services/status")
            self.assertEqual(status_res.status_code, 200)
            body = status_res.json()["services"]
            raw_dump = json.dumps(body, ensure_ascii=False)
            self.assertTrue(body["segment_image"]["configured"])
            self.assertEqual(body["segment_image"]["endpoint"], "http://10.195.0.3:45678/segment/image")
            self.assertTrue(body["sam"]["configured"])
            self.assertEqual(body["sam"]["endpoint"], "http://10.195.0.3:45678/segment/sam2")
            self.assertTrue(body["doubao_grounding"]["configured"])
            self.assertEqual(body["doubao_grounding"]["model"], "doubao-seed-2-1-pro-260915")
            self.assertNotIn("super-secret-seg-key", raw_dump)
            self.assertNotIn("super-secret-llm-key", raw_dump)

        # 2) POST /api/services/segment-image forwards to external /segment/image & returns preview
        seg_payload = {
            "code": 0,
            "msg": "ok",
            "data": {
                "width": 200,
                "height": 100,
                "coordinate_system": "pixel_xy",
                "bbox_format": "xyxy",
                "instances": [
                    {
                        "label": "电流表",
                        "bbox": [20, 10, 120, 80],
                        "mask_area": 7000,
                        "polygons": [{"exterior": [[20, 10], [120, 10], [120, 80], [20, 80]], "holes": []}],
                    }
                ],
            },
        }
        seg_resp = httpx.Response(200, json=seg_payload, request=httpx.Request("POST", "http://10.195.0.3:45678/segment/image"))
        seg_client = AsyncMock()
        seg_client.post.return_value = seg_resp
        with patch.dict(os.environ, {"SGLANG_URL": "http://10.195.0.3:45678"}, clear=False), patch("services.base.httpx.AsyncClient") as fac:
            fac.return_value.__aenter__.return_value = seg_client
            r_seg = self.client.post(
                "/api/services/segment-image",
                json={"image": data_url, "text": "电流表", "include_preview": True},
            )
        self.assertEqual(r_seg.status_code, 200, r_seg.text)
        seg_body = r_seg.json()
        self.assertEqual(seg_body["width"], 200)
        self.assertEqual(len(seg_body["instances"]), 1)
        self.assertEqual(seg_body["instances"][0]["bbox_norm"], {"xmin": 100, "ymin": 100, "xmax": 600, "ymax": 800})
        self.assertTrue(str(seg_body["preview_image"]).startswith("data:image/jpeg;base64,"))

        # 3) POST /api/services/doubao-grounding: multi-object `label:caption:[x1,y1,x2,y2]` + text format + NONE
        doubao_text = (
            "小车:左边的小车:[100,200,400,800]\n"
            "小车:右边的小车:[600,200,900,800]\n"
            "接线柱:电流表中间的0.6接线柱:[160,740,190,780]"
        )
        doubao_resp = httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": doubao_text}}],
                "usage": {"prompt_tokens": 900, "completion_tokens": 120, "total_tokens": 1020},
            },
            request=httpx.Request("POST", "http://vlm.local/v1/chat/completions"),
        )
        vlm_client = AsyncMock()
        vlm_client.post.return_value = doubao_resp
        with patch.dict(
            os.environ,
            {"REFDET_BASE_URL": "http://vlm.local/v1", "REFDET_API_KEY": "sk-test", "DOUBAO_GROUNDING_MODEL": "doubao-seed-2-1-pro-260915"},
            clear=False,
        ), patch("services.doubao_grounding.httpx.AsyncClient") as vlm_fac:
            vlm_fac.return_value.__aenter__.return_value = vlm_client
            r_db = self.client.post(
                "/api/services/doubao-grounding",
                json={
                    "image": data_url,
                    "queries": ["所有的小车", "电流表的0.6接线柱"],
                    "include_preview": True,
                },
            )
            r_db_txt = self.client.post(
                "/api/services/doubao-grounding",
                json={
                    "image": data_url,
                    "prompt": "所有的小车和0.6接线柱",
                    "response_format": "text",
                },
            )
        self.assertEqual(r_db.status_code, 200, r_db.text)
        db_body = r_db.json()
        self.assertEqual(db_body["model"], "doubao-seed-2-1-pro-260915")
        self.assertEqual(len(db_body["detections"]), 3)
        self.assertEqual(db_body["lines"][0], "小车:左边的小车:[100,200,400,800]")
        self.assertEqual(db_body["detections"][0]["bbox_px"], [20.0, 20.0, 80.0, 80.0])
        self.assertEqual(len(db_body["elements"]), 3)
        self.assertGreater(db_body["cost"]["total_cost"], 0)
        self.assertTrue(str(db_body["preview_image"]).startswith("data:image/jpeg;base64,"))
        self.assertEqual(r_db_txt.status_code, 200)
        self.assertEqual(r_db_txt.text, doubao_text)

        # 4) NONE when no matching object exists
        none_resp = httpx.Response(
            200,
            json={"choices": [{"message": {"content": "NONE"}}], "usage": {"prompt_tokens": 500, "completion_tokens": 4, "total_tokens": 504}},
            request=httpx.Request("POST", "http://vlm.local/v1/chat/completions"),
        )
        vlm_client_none = AsyncMock()
        vlm_client_none.post.return_value = none_resp
        with patch.dict(
            os.environ,
            {"REFDET_BASE_URL": "http://vlm.local/v1", "REFDET_API_KEY": "sk-test"},
            clear=False,
        ), patch("services.doubao_grounding.httpx.AsyncClient") as vlm_fac:
            vlm_fac.return_value.__aenter__.return_value = vlm_client_none
            r_none = self.client.post(
                "/api/services/doubao-grounding",
                json={"image": data_url, "prompt": "显微镜"},
            )
        self.assertEqual(r_none.status_code, 200)
        self.assertEqual(r_none.json()["raw_text"], "NONE")
        self.assertEqual(r_none.json()["detections"], [])


if __name__ == '__main__':
    unittest.main()
