"""Contract tests: python -m unittest discover -s backend -v."""
import json
import os
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

import httpx
from fastapi.testclient import TestClient
from main import app
from refdet import QUERY_TYPE_SPECS, build_system_prompt, parse_refdet_response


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
        labels = [item['label'] for item in res.json()['query_types']]
        self.assertEqual(
            labels,
            ['点', '线', '基础类别', '文本指代', '状态', '空间与方位', '序数', '部件级指代', '无目标 / 拒识'],
        )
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
        self.assertEqual([i.query_type for i in parsed.items], ['point', 'line', 'basic_category', 'part', 'no_target'])
        self.assertEqual(parsed.items[-1].targets, [])
        self.assertIn('严禁包含物体的其余部分', build_system_prompt())
        self.assertEqual(len(QUERY_TYPE_SPECS), 9)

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
        self.assertEqual(len(body['elements']), 5)
        self.assertEqual(len(body['expressions']), 5)
        pt_el = next(el for el in body['elements'] if el['shapes'][0]['kind'] == 'point')
        self.assertEqual(pt_el['shapes'][0]['points'], [{'x': 250.0, 'y': 400.0}])
        neg_expr = next(ex for ex in body['expressions'] if ex['category'] == '无目标 / 拒识')
        self.assertEqual(neg_expr['elementIds'], [])


if __name__ == '__main__':
    unittest.main()
