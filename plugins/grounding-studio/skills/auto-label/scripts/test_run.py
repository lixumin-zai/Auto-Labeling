"""Real local tool integration; copied backend, synthetic images, no model calls."""
from __future__ import annotations

import base64
import copy
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest
import zlib

RUNNER = Path(__file__).with_name("run.py").resolve()
REPOSITORY = RUNNER.parents[5]
BACKEND_PYTHON = REPOSITORY / "backend" / ".venv" / "bin" / "python"


def write_image(path: Path, width: int = 200, height: int = 100) -> None:
    """Generate a PNG without dependencies in the test launcher."""
    def chunk(name: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))
    rows = (b"\x00" + bytes((235, 240, 245)) * width) * height
    path.write_bytes(b"\x89PNG\r\n\x1a\n"
                     + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


class AgentToolIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not BACKEND_PYTHON.is_file():
            raise unittest.SkipTest("Install backend venv dependencies for real tool integration tests")
        probe = subprocess.run([str(BACKEND_PYTHON), "-c", "import httpx, pydantic, PIL, fastapi"],
                               capture_output=True, text=True, timeout=15)
        if probe.returncode:
            raise unittest.SkipTest("Install backend/requirements.txt for real tool integration tests")

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory(prefix="grounding-agent-tools-")
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.project = self.base / "project with spaces"
        self.backend = self.project / "backend"
        self.backend.mkdir(parents=True)
        # Copy only implementation sources, never .env, credentials or sample assets.
        for name in ("harness.py", "refdet.py", "segmentation.py", "question_det.py", "main.py"):
            shutil.copyfile(REPOSITORY / "backend" / name, self.backend / name)
        shutil.copytree(
            REPOSITORY / "backend" / "services",
            self.backend / "services",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        shutil.copytree(
            REPOSITORY / "backend" / "core",
            self.backend / "core",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        self.caller = self.base / "caller"
        self.caller.mkdir()
        self.image = self.caller / "drawing $(literal).png"
        write_image(self.image)
        self.output = self.caller / "annotation output"
        self.forbidden = self.base / "forbidden-call.txt"
        self.guard = self.base / "guard"
        self.guard.mkdir()
        self.env = {key: value for key, value in os.environ.items()
                    if not key.startswith(("REFDET_", "SAM_", "SGLANG_", "SEGMENT_IMAGE_", "GROUNDING_"))}
        self.env.update({"PYTHONPATH": str(self.guard), "PYTHONDONTWRITEBYTECODE": "1",
                         "GROUNDING_TEST_FORBIDDEN_CALLS": str(self.forbidden)})
        tripwire = (
            "\ndef _forbidden_model_call(*args, **kwargs):\n"
            "    from pathlib import Path\n"
            "    Path(os.environ['GROUNDING_TEST_FORBIDDEN_CALLS']).write_text('model')\n"
            "    raise RuntimeError('External model orchestration forbidden by integration test')\n"
        )
        with (self.backend / "refdet.py").open("a", encoding="utf-8") as target:
            target.write(tripwire + "RefDetAgent.__init__ = _forbidden_model_call\n")
        with (self.backend / "harness.py").open("a", encoding="utf-8") as target:
            target.write(tripwire + "AutoLabelHarness.from_env = classmethod(_forbidden_model_call)\n"
                         + "AutoLabelHarness.arun = _forbidden_model_call\n")
        with (self.backend / "services" / "segment_image.py").open("a", encoding="utf-8") as target:
            target.write(
                "\nimport os as _os\n"
                "if _os.environ.get('GROUNDING_TEST_SEGMENT_FAIL') == '1':\n"
                "    async def _failed_segmentation(*args, **kwargs):\n"
                "        raise RuntimeError('Synthetic segmentation service failure')\n"
                "    ImageSegmentationHttpAdapter.segment = _failed_segmentation\n"
                "elif _os.environ.get('GROUNDING_TEST_SEGMENT_MOCK'):\n"
                "    async def _mock_segmentation(self, image, *, text, mask_threshold=0.5, polygon_epsilon=1.0, max_new_tokens=512):\n"
                "        import json as _json\n"
                "        from pathlib import Path as _Path\n"
                "        log_path = _Path(_os.environ['GROUNDING_TEST_SEGMENT_MOCK'])\n"
                "        records = _json.loads(log_path.read_text()) if log_path.exists() else []\n"
                "        records.append({'endpoint': self.endpoint, 'api_key': self.api_key, 'timeout': self.timeout, 'text': text})\n"
                "        log_path.write_text(_json.dumps(records, ensure_ascii=False))\n"
                "        return [SegmentationMask(label=text, bbox=(20.0, 10.0, 120.0, 80.0), "
                "polygons=[[(20.0, 10.0), (120.0, 10.0), (120.0, 80.0), (20.0, 80.0)]], polygon_holes=[[]], mask_area=7000)]\n"
                "    ImageSegmentationHttpAdapter.segment = _mock_segmentation\n")
        (self.guard / "sitecustomize.py").write_text(
            "import os, socket\nfrom pathlib import Path\n"
            "def refuse_network(*args, **kwargs):\n"
            "    Path(os.environ['GROUNDING_TEST_FORBIDDEN_CALLS']).write_text('network')\n"
            "    raise RuntimeError('Network forbidden by integration test')\n"
            "socket.socket.connect = refuse_network\n"
            "socket.socket.connect_ex = refuse_network\n"
            "socket.create_connection = refuse_network\n"
            "if os.environ.get('GROUNDING_TEST_UPLOAD_LOG') or os.environ.get('GROUNDING_TEST_SERVICE_MOCK'):\n"
            "    import httpx, json\n"
            "    capture = Path(os.environ.get('GROUNDING_TEST_UPLOAD_LOG') or os.environ['GROUNDING_TEST_SERVICE_MOCK'])\n"
            "    class LocalMockHttpClient:\n"
            "        def __init__(self, *args, **kwargs): pass\n"
            "        async def __aenter__(self): return self\n"
            "        async def __aexit__(self, *args): return False\n"
            "        def record(self, method, url, payload=None):\n"
            "            records = json.loads(capture.read_text()) if capture.exists() else []\n"
            "            records.append({'method': method, 'url': str(url), 'payload': payload})\n"
            "            capture.write_text(json.dumps(records, ensure_ascii=False))\n"
            "        async def get(self, url, **kwargs):\n"
            "            self.record('GET', url)\n"
            "            remote = Path(os.environ['GROUNDING_TEST_REMOTE_PROJECT'])\n"
            "            return httpx.Response(200, json=json.loads(remote.read_text()), request=httpx.Request('GET', url))\n"
            "        async def put(self, url, json=None, **kwargs):\n"
            "            self.record('PUT', url, json)\n"
            "            return httpx.Response(200, json={'saved': True, 'images': len(json['images'])}, request=httpx.Request('PUT', url))\n"
            "        async def post(self, url, json=None, **kwargs):\n"
            "            self.record('POST', url, json)\n"
            "            mock_resp = Path(os.environ['GROUNDING_TEST_SERVICE_RESPONSE'])\n"
            "            return httpx.Response(200, json=json_loads_path(mock_resp), request=httpx.Request('POST', url))\n"
            "    def json_loads_path(p):\n"
            "        import json as _j\n"
            "        return _j.loads(p.read_text(encoding='utf-8'))\n"
            "    httpx.AsyncClient = LocalMockHttpClient\n", encoding="utf-8")

    def tearDown(self) -> None:
        self.assertFalse(self.forbidden.exists(), "A model or network tripwire was invoked")

    def invoke(self, *arguments: str, expected: int = 0, runner: Path = RUNNER,
               extra_env: dict[str, str] | None = None) -> dict:
        process = subprocess.run(
            [str(BACKEND_PYTHON), str(runner), *map(str, arguments),
             "--project-root", str(self.project), "--python", str(BACKEND_PYTHON)],
            cwd=self.caller, env={**self.env, **(extra_env or {})},
            capture_output=True, text=True, timeout=30)
        self.assertEqual(process.returncode, expected, process.stdout + process.stderr)
        self.assertNotIn("data:image/", process.stdout, "Raw image payloads must stay in local files")
        output = process.stdout.strip() or process.stderr.strip()
        try:
            return json.loads(output)
        except json.JSONDecodeError:
            self.fail("Tool bridge must return a JSON report: " + output)

    def initialize(self, types: str = "point,line,part,no_target", **kwargs) -> dict:
        return self.invoke("init", self.image.name, "--output-dir", self.output.name,
                           "--query-types", types, **kwargs)

    def tool(self, name: str, arguments: dict | None = None, expected: int = 0,
             via_file: bool = False, **kwargs) -> dict:
        if via_file:
            path = self.caller / "tool arguments.json"
            path.write_text(json.dumps(arguments or {}, ensure_ascii=False), encoding="utf-8")
            parameters = ["--args-file", str(path)]
        else:
            parameters = ["--args", json.dumps(arguments or {}, ensure_ascii=False)]
        return self.invoke("tool", str(self.output), "--name", name, *parameters,
                           expected=expected, **kwargs)

    def plan(self, *types: str) -> None:
        self.tool("save_description", {"domain": "科学图示", "summary": "用于测试点、线和局部区域的合成图像。"})
        self.tool("plan_queries", {"queries": [
            {"query_id": "q_" + kind, "query_type": kind, "query": "目标 " + kind}
            for kind in types]}, via_file=True)

    def point(self, x: int = 250, y: int = 300) -> dict:
        return self.tool("upsert_annotation", {
            "query_id": "q_point", "targets": [{"label": "标注点", "point": {"x": x, "y": y}}]})

    def acknowledge_preview(self) -> dict:
        rendered = self.tool("render_and_verify", {"visual_inspect": True})
        self.assertTrue(Path(rendered["visual_path"]).is_file())
        return self.tool("confirm_visual_review", {
            "preview_revision": rendered["preview_revision"],
            "summary": "已结合原图与Query检查点线位置、部件范围以及拒识目标。"})

    def state(self) -> dict:
        return json.loads((self.output / "session.json").read_text(encoding="utf-8"))

    def test_current_agent_generates_importable_project_without_refdet_or_network(self) -> None:
        checked = self.invoke("check")
        self.assertNotIn("REFDET_API_KEY", json.dumps(checked))
        self.initialize()
        self.plan("point", "line", "part", "no_target")
        self.point()
        self.tool("upsert_annotation", {"query_id": "q_line", "targets": [
            {"label": "线段", "line_kind": "segment", "points": [
                {"x": 100, "y": 200}, {"x": 900, "y": 800}]}]})
        geometry = self.tool("run_python", {
            "bbox": {"xmin": 100, "ymin": 100, "xmax": 300, "ymax": 300},
            "code": "result = {'polygon': bbox_poly(bbox[0], bbox[1], bbox[2], bbox[3])}"})
        self.tool("upsert_annotation", {"query_id": "q_part", "targets": [
            {"label": "局部部件", "geometry_ref": geometry["result"]["geometry_ref"]}]})
        self.tool("upsert_annotation", {"query_id": "q_no_target", "targets": []})
        self.acknowledge_preview()
        self.tool("finish", {"summary": "当前Agent已完成标注及视觉检查。"})
        self.invoke("review", str(self.output))
        self.invoke("export", str(self.output))
        project_path = self.output / "project.json"
        project = json.loads(project_path.read_text(encoding="utf-8"))
        self.assertEqual(project["version"], 1)
        image = project["images"][0]
        self.assertEqual((image["width"], image["height"]), (200, 100))
        self.assertEqual(image["status"], "annotating")
        self.assertIn("科学图示", image["description"])
        shapes = {element["name"]: element["shapes"][0] for element in image["elements"]}
        self.assertEqual(shapes["标注点"]["points"], [{"x": 50.0, "y": 30.0}])
        self.assertEqual(shapes["线段"]["points"], [{"x": 20.0, "y": 20.0}, {"x": 180.0, "y": 80.0}])
        self.assertEqual(shapes["局部部件"]["points"], [
            {"x": 20.0, "y": 10.0}, {"x": 60.0, "y": 10.0},
            {"x": 60.0, "y": 30.0}, {"x": 20.0, "y": 30.0}])
        negative = next(expression for expression in image["expressions"]
                        if expression["category"] == "无目标 / 拒识")
        self.assertEqual(negative["elementIds"], [])
        self.assertTrue(image["src"].startswith("data:image/png;base64,"))
        validation = subprocess.run(
            [str(BACKEND_PYTHON), "-c",
             "import json,sys; from main import Project; Project.model_validate(json.load(open(sys.argv[1])))",
             str(project_path)], cwd=self.backend, env=self.env,
            capture_output=True, text=True, timeout=20)
        self.assertEqual(validation.returncode, 0, validation.stdout + validation.stderr)

    def test_finish_requires_latest_preview_and_explicit_current_agent_acknowledgment(self) -> None:
        self.initialize("point")
        self.plan("point")
        self.point()
        self.tool("finish", expected=2)
        rendered = self.tool("render_and_verify", {"visual_inspect": True})
        self.tool("finish", expected=2)
        self.tool("confirm_visual_review", {"preview_revision": rendered["preview_revision"] + 1,
                                            "summary": "错误的版本"}, expected=2)
        self.tool("confirm_visual_review", {"preview_revision": rendered["preview_revision"],
                                            "summary": ""}, expected=2)
        self.tool("confirm_visual_review", {"preview_revision": rendered["preview_revision"],
                                            "summary": "已检查当前叠加图。"})
        self.point(300, 400)
        self.tool("finish", expected=2)
        self.acknowledge_preview()
        self.tool("finish")

    def test_no_target_must_be_explicitly_written_and_remain_empty(self) -> None:
        self.initialize("point,no_target")
        self.plan("point", "no_target")
        self.point()
        self.tool("upsert_annotation", {"query_id": "q_no_target"}, expected=2)
        self.assertNotIn("q_no_target", self.state()["state"]["grounded"])
        pending = self.tool("render_and_verify", {"visual_inspect": True}, expected=2)
        self.assertIsNone(pending["preview_revision"])
        self.assertEqual(pending["result"]["issues"][0]["query_id"], "q_no_target")
        self.tool("finish", expected=2)
        self.tool("upsert_annotation", {"query_id": "q_no_target", "targets": [
            {"point": {"x": 100, "y": 100}}]}, expected=2)
        self.tool("upsert_annotation", {"query_id": "q_no_target", "targets": []})
        self.tool("finish", expected=2)
        self.acknowledge_preview()
        self.tool("finish")

    def test_local_mask_candidates_survive_tool_calls(self) -> None:
        self.initialize("part")
        self.plan("part")
        box = {"xmin": 200, "ymin": 100, "xmax": 600, "ymax": 900}
        observed = self.tool("inspect_region", {"mode": "contrast", "bbox": box, "grid_step": 100})
        self.assertTrue(Path(observed["visual_path"]).is_file())
        extracted = self.tool("extract_region", {"mode": "color", "bbox": box, "seed": {"x": 400, "y": 500}})
        self.assertTrue(extracted["result"]["touches_edge"])
        refined = self.tool("refine_mask", {"mode": "erode", "geometry_ref": extracted["result"]["geometry_ref"]})
        self.assertEqual(refined["result"]["bbox_px"], [41, 11, 119, 89])
        self.assertFalse(self.state()["state"]["grounded"])
        self.tool("upsert_annotation", {"query_id": "q_part", "targets": [{"geometry_ref": refined["result"]["geometry_ref"]}]})
        self.acknowledge_preview()
        self.tool("finish")

    def test_invalid_coordinates_and_query_types_do_not_persist_annotations(self) -> None:
        self.initialize("point,part")
        self.plan("point", "part")
        before = self.state()["content_revision"]
        invalid = [
            {"query_id": "q_point", "targets": [{"point": {"x": -1, "y": 100}}]},
            {"query_id": "q_point", "targets": [{"point": {"x": 1001, "y": 100}}]},
            {"query_id": "q_point", "targets": [{"point": {"x": float("nan"), "y": 100}}]},
            {"query_id": "q_part", "targets": [{"bbox": {"xmin": 500, "ymin": 100, "xmax": 200, "ymax": 300}}]}]
        for arguments in invalid:
            with self.subTest(arguments=arguments):
                self.tool("upsert_annotation", arguments, expected=2)
                self.assertEqual(self.state()["content_revision"], before)
        for kind in ("appearance", "line"):
            self.tool("plan_queries", {"queries": [
                {"query_id": "q_invalid", "query_type": kind, "query": "非法或未启用类别"}]}, expected=2)
        previous_plan = self.state()["state"]["planned"]
        self.tool("plan_queries", {"queries": [
            {"query_id": "q1", "query_type": "point", "query": "一个点"},
            {"query_id": " q1", "query_type": "point", "query": "不能在去空格后覆盖同一ID"},
        ]}, expected=2)
        self.assertEqual(self.state()["state"]["planned"], previous_plan)
        # The backend accepts valid subsets; the bridge must roll back the whole
        # action when a second target is rejected, preserving the previous result.
        self.point()
        previous = self.state()
        self.tool("upsert_annotation", {"query_id": "q_point", "targets": [
            {"label": "应回滚的新目标", "point": {"x": 500, "y": 500}},
            {"label": {"invalid": "object"}, "point": {"x": 300, "y": 300}},
        ]}, expected=2)
        current = self.state()
        self.assertEqual(current["content_revision"], previous["content_revision"])
        self.assertEqual(current["state"]["grounded"], previous["state"]["grounded"])

    def test_segmentation_error_is_not_an_empty_instance_or_negative_annotation(self) -> None:
        self.initialize("part")
        self.plan("part")
        response = self.invoke(
            "tool", str(self.output), "--name", "run_segment_image", "--args", '{"text":"局部部件"}',
            "--segment-image-url", "http://synthetic.invalid/segment/image", expected=2,
            extra_env={"GROUNDING_TEST_SEGMENT_FAIL": "1"})
        self.assertFalse(response["ok"])
        self.assertNotIn("instances", response.get("result", {}))
        self.assertFalse(self.state()["state"]["grounded"])
        self.tool("finish", expected=2)

    def test_partial_export_requires_explicit_opt_in(self) -> None:
        self.initialize("point")
        self.plan("point")
        self.point()
        self.invoke("review", str(self.output), expected=2)
        self.invoke("export", str(self.output), expected=2)
        self.assertFalse((self.output / "project.json").exists())
        refused_export = self.caller / "refused done export"
        refused_merge = self.caller / "refused done merge"
        self.invoke("export", str(self.output), "--output-dir", str(refused_export),
                    "--allow-partial", "--status", "done", expected=2)
        self.invoke("merge", str(self.output), "--output-dir", str(refused_merge),
                    "--allow-partial", "--status", "done", expected=2)
        upload_log = self.caller / "refused-upload.json"
        self.invoke("upload", str(self.output), "--allow-partial", "--status", "done", expected=2,
                    extra_env={"GROUNDING_TEST_UPLOAD_LOG": str(upload_log)})
        self.assertFalse(refused_export.exists())
        self.assertFalse(refused_merge.exists())
        self.assertFalse(upload_log.exists(), "Partial sessions must be rejected before any HTTP request")
        initial = self.invoke("export", str(self.output), "--allow-partial")
        self.assertTrue((self.output / "project.json").is_file())
        self.assertFalse(initial["preview_exported"])
        self.tool("render_and_verify", {"visual_inspect": True})
        rendered = self.invoke("export", str(self.output), "--allow-partial")
        self.assertTrue(rendered["preview_exported"])
        self.assertTrue((self.output / "preview.jpg").is_file())
        self.point(500, 600)
        self.assertIsNone(self.state()["latest_preview"])
        updated = self.invoke("export", str(self.output), "--allow-partial")
        self.assertFalse(updated["preview_exported"])
        self.assertFalse((self.output / "preview.jpg").exists(), "An old overlay must not accompany new geometry")
        project = json.loads((self.output / "project.json").read_text(encoding="utf-8"))
        self.assertEqual(project["images"][0]["elements"][0]["shapes"][0]["points"],
                         [{"x": 100.0, "y": 60.0}])

    def test_cached_plugin_preserves_project_and_caller_relative_paths(self) -> None:
        cached = self.base / "plugin cache" / "skills" / "auto-label" / "scripts" / "run.py"
        cached.parent.mkdir(parents=True)
        shutil.copyfile(RUNNER, cached)
        initialized = self.initialize("point", runner=cached)
        self.assertTrue((self.output / "session.json").is_file())
        self.assertFalse((self.project / self.output.name).exists())
        self.assertTrue(Path(initialized["source_image"]).is_file())
        self.invoke("init", self.image.name, "--output-dir", self.output.name, expected=2, runner=cached)

    def test_merge_checks_each_session_before_combining_projects(self) -> None:
        first = self.output
        self.initialize("point")
        self.plan("point")
        self.point()
        self.acknowledge_preview()
        self.tool("finish")
        self.output = self.caller / "second output"
        second = self.output
        self.initialize("point")
        self.plan("point")
        self.point(500, 600)
        merged = self.caller / "merged output"
        self.invoke("merge", str(first), str(second), "--output-dir", str(merged), expected=2)
        self.assertFalse((merged / "project.json").exists())
        self.acknowledge_preview()
        self.tool("finish")
        self.invoke("merge", str(first), str(second), "--output-dir", str(merged),
                    "--project-name", "组合标注项目")
        project = json.loads((merged / "project.json").read_text(encoding="utf-8"))
        self.assertEqual(project["name"], "组合标注项目")
        self.assertEqual(len(project["images"]), 2)
        self.assertEqual(len({image["id"] for image in project["images"]}), 2)
        self.assertEqual([image["elements"][0]["shapes"][0]["points"][0]
                          for image in project["images"]],
                         [{"x": 50.0, "y": 30.0}, {"x": 100.0, "y": 60.0}])

    def test_old_external_model_commands_and_trace_proofs_are_rejected(self) -> None:
        for args in (("single", self.image.name), ("batch", self.image.name),
                     ("init", self.image.name, "--model", "external-model"),
                     ("init", self.image.name, "--max-queries", "0"),
                     ("init", self.image.name, "--max-queries", "81"),
                     ("init", self.image.name, "--query-types", "appearance")):
            process = subprocess.run([str(BACKEND_PYTHON), str(RUNNER), *args], cwd=self.caller,
                                     env=self.env, capture_output=True, text=True, timeout=15)
            self.assertEqual(process.returncode, 2, process.stdout + process.stderr)
        old_trace = self.caller / "old-trace.json"
        old_trace.write_text(json.dumps({"stop_reason": "finished", "verification": {
            "passed": True, "vlm_verified": True}, "agent_turns": []}), encoding="utf-8")
        self.invoke("review", str(old_trace), expected=2)

    def test_plugin_vision_python_many_to_many_and_platform_dataset_export(self) -> None:
        import zipfile

        # Default max_queries should be 36
        self.initialize("basic_category,spatial,ordinal,text_ref,no_target")
        self.assertEqual(self.state()["config"]["max_queries"], 36)
        self.tool("save_description", {
            "domain": "合成测试",
            "summary": "用于验证自主 Python 视觉代码、一物多表（also_query_ids + reuse_query_id）、text_ref 语义与平台终稿 ZIP 导出。",
            "key_objects": ["方块"],
            "fine_grained_parts": ["方块中心标记"],
        })
        self.tool("plan_queries", {"queries": [
            {"query_id": "q1", "query_type": "basic_category", "query": "方块"},
            {"query_id": "q2", "query_type": "spatial", "query": "画面中部的方块"},
            {"query_id": "q3", "query_type": "ordinal", "query": "从左数第一个方块"},
            {"query_id": "q4", "query_type": "text_ref", "query": "标号为A的方块"},
            {"query_id": "q5", "query_type": "no_target", "query": "不存在的圆球"},
        ]}, via_file=True)

        # Agent writes custom Python to inspect with coordinate grid (no result required)
        inspect_res = self.tool("run_python", {
            "code": "grid = crop_norm(100, 100, 900, 900, scale=1.5, grid=True)\nshow_image(grid, '自定义网格放大')\nshow_image(draw_grid(image, step=200), '全图坐标尺')\nprint('w,h=', width, height)"
        }, via_file=True)
        self.assertTrue(inspect_res["ok"])
        self.assertIn("w,h= 200 100", inspect_res["result"]["stdout"])
        self.assertTrue(Path(inspect_res["visual_path"]).is_file())
        self.assertEqual([item["caption"] for item in inspect_res["visual_paths"]],
                         ["自定义网格放大", "全图坐标尺"])
        for visual in inspect_res["visual_paths"]:
            self.assertTrue(Path(visual["path"]).is_file())
        self.assertEqual(len({visual["path"] for visual in inspect_res["visual_paths"]}), 2)

        # Agent writes Python batch geometry, then binds q1 + q2 + q4 in one shot via also_query_ids
        # and reuses q1 for q3 via reuse_query_id (all 4 positive expressions share 1 Element!)
        geom_res = self.tool("run_python", {
            "code": "result = {'geometries': {'sq': {'polygon': bbox_poly(40, 20, 160, 80)}, 'probe': {'point': to_px(500, 500)}}}"
        }, via_file=True)
        self.assertEqual(set(geom_res["result"]["geometry_refs"]), {"sq", "probe"})
        ref = geom_res["result"]["geometry_refs"]["sq"]
        probe_ref = geom_res["result"]["geometry_refs"]["probe"]
        persisted = self.tool("run_python", {"code":
            f"print(geometries[{probe_ref!r}]['point'][0], geometries[{probe_ref!r}]['point'][1])\nprint(len(geometries[{ref!r}]['polygons']))\nprint('data:image/png;base64,AA==')"})
        self.assertIn("100.0 50.0", persisted["result"]["stdout"])
        self.assertIn("1", persisted["result"]["stdout"])
        self.assertIn("[image data omitted]", persisted["result"]["stdout"])
        bound = self.tool("upsert_annotation", {
            "query_id": "q1",
            "also_query_ids": ["q2", "q1", "q4", "q2"],
            "targets": [{"label": "方块A", "geometry_ref": ref}],
        })
        self.assertEqual(bound["result"]["bound_query_ids"], ["q1", "q2", "q4"])
        self.tool("upsert_annotation", {"query_id": "q3", "targets": [{"reuse_query_id": "q1"}]})
        self.tool("upsert_annotation", {"query_id": "q5", "targets": []})

        rendered = self.tool("render_and_verify", {"visual_inspect": True})
        self.assertTrue(Path(rendered["visual_path"]).is_file())
        warning_codes = {item["code"] for item in rendered["result"]["issues"]}
        self.assertNotIn("LOW_EXPRESSIONS_PER_ELEMENT", warning_codes)
        self.assertNotIn("TEXT_REF_MISUSED_FOR_LITERAL_TEXT", warning_codes)
        self.tool("confirm_visual_review", {
            "preview_revision": rendered["preview_revision"],
            "summary": "已结合原图核查一物多表与 text_ref 物理目标范围。",
        })
        self.tool("finish", {"summary": "完成一物多表与视觉核查"})
        exported = self.invoke("export", str(self.output), "--status", "done")
        self.assertTrue(exported["ok"])

        # Verify all platform-uploadable final artifacts exist and match Grounding Studio schema
        project = json.loads(Path(exported["project_json"]).read_text(encoding="utf-8"))
        im = project["images"][0]
        self.assertEqual(im["status"], "done")
        self.assertEqual(len(im["elements"]), 1)
        self.assertEqual(len(im["expressions"]), 5)
        linked = [ex for ex in im["expressions"] if ex["elementIds"]]
        self.assertEqual(len(linked), 4)
        self.assertTrue(all(ex["elementIds"] == [im["elements"][0]["id"]] for ex in linked))

        annotations = json.loads(Path(exported["annotations_json"]).read_text(encoding="utf-8"))
        self.assertEqual(annotations["task"], "referring_segmentation")
        mask_rel = annotations["images"][0]["elements"][0]["mask"]
        mask_file = self.output / mask_rel
        self.assertTrue(mask_file.is_file())
        self.assertTrue(mask_file.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

        zip_path = Path(exported["dataset_zip"])
        self.assertTrue(zip_path.is_file())
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = set(zf.namelist())
            self.assertIn("project.json", names)
            self.assertIn("annotations.json", names)
            self.assertIn("README.txt", names)
            self.assertIn("descriptions.txt", names)
            self.assertIn(mask_rel, names)

        # A session directory is authoritative even when it contains an exported
        # project marked done; upload defaults to the reviewable annotating state.
        upload_log = self.caller / "session-upload.json"
        self.invoke("upload", str(self.output), "--api-url", "http://synthetic.invalid/api",
                    extra_env={"GROUNDING_TEST_UPLOAD_LOG": str(upload_log)})
        uploads = json.loads(upload_log.read_text(encoding="utf-8"))
        self.assertEqual([item["method"] for item in uploads], ["PUT"])
        self.assertEqual(uploads[0]["payload"]["images"][0]["status"], "annotating")

    def test_fanout_overwrite_is_atomic_and_invalid_aliases_preserve_visual_ack(self) -> None:
        self.initialize("basic_category,spatial,ordinal,point,no_target")
        self.plan("basic_category", "spatial", "ordinal", "point", "no_target")
        self.tool("plan_queries", {"queries": [
            {"query_id": "q_negative2", "query_type": "no_target", "query": "不存在的另一个目标"}]})
        region = {"label": "核心部件", "bbox": {"xmin": 100, "ymin": 100, "xmax": 400, "ymax": 400}}
        aliases = ["q_spatial", "q_ordinal"]
        self.tool("upsert_annotation", {"query_id": "q_basic_category", "also_query_ids": aliases,
                                         "targets": [region]})
        self.point()
        negative = self.tool("upsert_annotation", {"query_id": "q_no_target", "targets": [],
                            "also_query_ids": ["q_negative2", "q_no_target", "q_negative2"]})
        self.assertEqual(negative["result"]["bound_query_ids"], ["q_no_target", "q_negative2"])
        self.assertEqual(self.state()["state"]["grounded"]["q_negative2"], [])
        self.acknowledge_preview()
        before = self.state()
        for invalid in (["missing"], ["q_point"], ["q_no_target"], [3], [""],
                        [" q_spatial"], ["q_spatial", "q_ordinal "], "q_spatial", None):
            with self.subTest(also_query_ids=invalid):
                self.tool("upsert_annotation", {"query_id": "q_basic_category", "also_query_ids": invalid,
                                                 "targets": [region]}, expected=2)
                current = self.state()
                for key in ("content_revision", "visual_ack", "latest_preview", "preview_revision", "state"):
                    self.assertEqual(current[key], before[key])
        self.tool("upsert_annotation", {"query_id": "q_basic_category", "also_query_ids": aliases,
            "targets": [region, {"label": {"invalid": "not a string"},
                                  "bbox": {"xmin": 500, "ymin": 500, "xmax": 600, "ymax": 600}}]}, expected=2)
        self.assertEqual(self.state()["state"], before["state"])
        self.assertEqual(self.state()["visual_ack"], before["visual_ack"])
        updated = {"label": "已修正部件", "bbox": {"xmin": 200, "ymin": 200, "xmax": 500, "ymax": 500}}
        bound = self.tool("upsert_annotation", {"query_id": "q_basic_category",
            "also_query_ids": ["q_spatial", "q_basic_category", "q_ordinal", "q_spatial"], "targets": [updated]})
        self.assertEqual(bound["result"]["bound_query_ids"], ["q_basic_category", "q_spatial", "q_ordinal"])
        current = self.state()
        self.assertEqual(current["content_revision"], before["content_revision"] + 1)
        self.assertEqual(current["state"]["repair_count"], before["state"]["repair_count"] + 1)
        self.assertIsNone(current["visual_ack"])
        self.assertIsNone(current["latest_preview"])
        for query_id in ["q_basic_category", *aliases]:
            target = current["state"]["grounded"][query_id][0]
            self.assertEqual(target["label"], "已修正部件")
            self.assertEqual(target["bbox"], [40.0, 20.0, 100.0, 50.0])

    def test_entity_text_ref_and_literal_text_use_separate_geometry_and_misuse_is_a_warning(self) -> None:
        self.initialize("text,basic_category,text_ref,spatial")
        self.tool("save_description", {"summary": "用于核对独立文本类别与实体文本指代分离的合成数据。"})
        self.tool("plan_queries", {"queries": [
            {"query_id": "q_car", "query_type": "text_ref", "query": "小车A"},
            {"query_id": "q_letter", "query_type": "text", "query": '文本"A"'},
            {"query_id": "q_misuse", "query_type": "text_ref", "query": '文本"B"'},
            {"query_id": "q_basic_text", "query_type": "basic_category", "query": '文本"C"'}]})
        for query_id, box in (
            ("q_car", {"xmin": 100, "ymin": 100, "xmax": 700, "ymax": 700}),
            ("q_letter", {"xmin": 300, "ymin": 200, "xmax": 350, "ymax": 300}),
            ("q_misuse", {"xmin": 800, "ymin": 200, "xmax": 850, "ymax": 300}),
            ("q_basic_text", {"xmin": 860, "ymin": 200, "xmax": 910, "ymax": 300}),
        ):
            self.tool("upsert_annotation", {"query_id": query_id, "targets": [{"bbox": box}]})
        rendered = self.tool("render_and_verify")
        issues = rendered["result"]["issues"]
        misuse = [issue for issue in issues if issue["code"] == "TEXT_REF_MISUSED_FOR_LITERAL_TEXT"]
        self.assertEqual([issue["query_id"] for issue in misuse], ["q_misuse"])
        self.assertEqual(misuse[0]["severity"], "warning")
        in_basic = [issue for issue in issues if issue["code"] == "TEXT_IN_BASIC_CATEGORY"]
        self.assertEqual([issue["query_id"] for issue in in_basic], ["q_basic_text"])
        self.assertTrue(rendered["result"]["passed"])
        self.tool("confirm_visual_review", {"preview_revision": rendered["preview_revision"],
            "summary": "测试仅核对非阻断诊断；真实任务应将文字区域统一归入独立文本类别。"})
        self.tool("finish")
        reviewed = self.invoke("review", str(self.output))
        self.assertEqual(reviewed["richness"]["text_query_count"], 1)
        exported = self.invoke("export", str(self.output))
        image = json.loads(Path(exported["project_json"]).read_text(encoding="utf-8"))["images"][0]
        expressions = {item["text"]: item for item in image["expressions"]}
        self.assertEqual(expressions['文本"A"']["category"], "文本")
        self.assertNotEqual(expressions["小车A"]["elementIds"], expressions['文本"A"']["elementIds"])
        self.assertEqual(len(image["elements"]), 4)

    def test_plugin_text_segmentation_reads_local_dotenv_returns_preview_and_forbids_sam(self) -> None:
        (self.project / ".env").write_text(
            "SGLANG_URL=http://synthetic.invalid:45678\n"
            "SGLANG_API_KEY=secret-seg-token\n"
            "SGLANG_TIMEOUT=120\n"
            "REFDET_API_KEY=secret-llm-token\n",
            encoding="utf-8",
        )
        checked = self.invoke("check")
        dumped = json.dumps(checked, ensure_ascii=False)
        self.assertTrue(checked["ready"])
        self.assertFalse(checked["sam2_enabled"])
        self.assertTrue(checked["segmentation_dotenv_checked"])
        self.assertTrue(checked["text_segmentation_configured"])
        self.assertEqual(checked["text_segmentation_endpoint"], "http://synthetic.invalid:45678/segment/image")
        self.assertTrue(checked["text_segmentation_api_key_set"])
        self.assertEqual(checked["text_segmentation_timeout"], 120.0)
        self.assertNotIn("secret-seg-token", dumped)
        self.assertNotIn("secret-llm-token", dumped)
        self.assertNotIn("REFDET_API_KEY", dumped)

        # SAM2 tool & --sam2-url flag are intentionally absent from the plugin
        self.initialize("basic_category,text")
        for bad_args in (
            ("tool", str(self.output), "--name", "run_sam2", "--args", '{"bbox":{"xmin":10,"ymin":10,"xmax":50,"ymax":50}}'),
            ("tool", str(self.output), "--name", "run_segment_image", "--sam2-url", "http://synthetic.invalid/segment/sam2", "--args", '{"text":"x"}'),
        ):
            proc = subprocess.run([str(BACKEND_PYTHON), str(RUNNER), *bad_args, "--project-root", str(self.project), "--python", str(BACKEND_PYTHON)],
                                  cwd=self.caller, env=self.env, capture_output=True, text=True, timeout=15)
            self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)

        self.tool("save_description", {"domain": "合成测试", "summary": "验证读取本地 .env 文本分割并按预览质量保留或修改。"})
        self.tool("plan_queries", {"queries": [
            {"query_id": "q1", "query_type": "basic_category", "query": "电流表"},
            {"query_id": "q2", "query_type": "text", "query": '文本"A"'},
        ]})
        seg_log = self.caller / "seg-log.json"
        seg_res = self.tool("run_segment_image", {"text": "电流表"}, extra_env={"GROUNDING_TEST_SEGMENT_MOCK": str(seg_log)})
        self.assertTrue(seg_res["ok"])
        self.assertTrue(seg_res["result"]["has_visual_preview"])
        self.assertTrue(Path(seg_res["visual_path"]).is_file())
        self.assertIn("seg-", Path(seg_res["visual_path"]).name)
        calls = json.loads(seg_log.read_text(encoding="utf-8"))
        self.assertEqual(calls[0]["endpoint"], "http://synthetic.invalid:45678/segment/image")
        self.assertEqual(calls[0]["api_key"], "secret-seg-token")
        self.assertEqual(calls[0]["timeout"], 120.0)
        ref = seg_res["result"]["instances"][0]["geometry_ref"]
        # Good result -> keep geometry_ref directly; text query -> box text directly
        self.tool("upsert_annotation", {"query_id": "q1", "targets": [{"label": "电流表", "geometry_ref": ref}]})
        self.tool("upsert_annotation", {"query_id": "q2", "targets": [{"label": '文本"A"', "bbox": {"xmin": 600, "ymin": 200, "xmax": 700, "ymax": 400}}]})
        self.acknowledge_preview()
        self.tool("finish")
        exported = self.invoke("export", str(self.output), "--status", "done")
        project = json.loads(Path(exported["project_json"]).read_text(encoding="utf-8"))
        self.assertEqual([ex["category"] for ex in project["images"][0]["expressions"]], ["基础类别", "文本"])

    def test_plugin_doubao_grounding_calls_fastapi_service_registers_refs_and_preview(self) -> None:
        self.initialize("basic_category,text")
        self.tool("save_description", {"domain": "合成测试", "summary": "验证通过主 FastAPI 调用豆包多物体 label:caption:[x1,y1,x2,y2] 一次性 Grounding 服务。"})
        self.tool("plan_queries", {"queries": [
            {"query_id": "q1", "query_type": "basic_category", "query": "电流表"},
            {"query_id": "q2", "query_type": "text", "query": '文本"A"'},
        ]})
        preview_b64 = "data:image/png;base64," + base64.b64encode(self.image.read_bytes()).decode("ascii")
        mock_response = {
            "model": "doubao-seed-2-1-pro-260915",
            "width": 200,
            "height": 100,
            "prompt": "电流表、文本\"A\"",
            "raw_text": "电流表:左下角的电流表:[100,100,500,800]\n文本:字母A:[600,200,700,400]",
            "lines": [
                "电流表:左下角的电流表:[100,100,500,800]",
                "文本:字母A:[600,200,700,400]",
            ],
            "detections": [
                {"index": 0, "label": "电流表", "caption": "左下角的电流表", "bbox_norm": [100, 100, 500, 800], "bbox_px": [20.0, 10.0, 100.0, 80.0], "line": "电流表:左下角的电流表:[100,100,500,800]"},
                {"index": 1, "label": "文本", "caption": "字母A", "bbox_norm": [600, 200, 700, 400], "bbox_px": [120.0, 20.0, 140.0, 40.0], "line": "文本:字母A:[600,200,700,400]"},
            ],
            "elements": [],
            "cost": {"currency": "CNY", "total_cost": 0.012, "total_tokens": 1200},
            "preview_image": preview_b64,
        }
        resp_file = self.caller / "doubao-resp.json"
        resp_file.write_text(json.dumps(mock_response, ensure_ascii=False), encoding="utf-8")
        call_log = self.caller / "doubao-log.json"
        out = self.invoke(
            "tool", str(self.output), "--name", "run_doubao_grounding",
            "--api-url", "http://synthetic.invalid:8174/api",
            "--args", json.dumps({"queries": ["电流表", '文本"A"']}, ensure_ascii=False),
            extra_env={"GROUNDING_TEST_SERVICE_MOCK": str(call_log), "GROUNDING_TEST_SERVICE_RESPONSE": str(resp_file)},
        )
        self.assertTrue(out["ok"])
        self.assertTrue(out["result"]["has_visual_preview"])
        self.assertIn("电流表:左下角的电流表:[100,100,500,800]", out["result"]["raw_text"])
        self.assertTrue(Path(out["visual_path"]).is_file())
        self.assertIn("doubao-", Path(out["visual_path"]).name)
        calls = json.loads(call_log.read_text(encoding="utf-8"))
        self.assertEqual(calls[0]["url"], "http://synthetic.invalid:8174/api/services/doubao-grounding")
        self.assertTrue(calls[0]["payload"]["include_preview"])
        refs = [det["geometry_ref"] for det in out["result"]["detections"]]
        self.assertEqual(len(refs), 2)
        self.tool("upsert_annotation", {"query_id": "q1", "targets": [{"label": "电流表", "geometry_ref": refs[0]}]})
        self.tool("upsert_annotation", {"query_id": "q2", "targets": [{"label": '文本"A"', "geometry_ref": refs[1]}]})
        self.acknowledge_preview()
        self.tool("finish")
        exported = self.invoke("export", str(self.output), "--status", "done")
        self.assertTrue(exported["ok"])

    def test_richness_warning_counts_shared_geometry_and_respects_scope(self) -> None:
        self.initialize("basic_category,spatial,ordinal")
        self.plan("basic_category")
        target = {"bbox": {"xmin": 100, "ymin": 100, "xmax": 400, "ymax": 400}}
        self.tool("upsert_annotation", {"query_id": "q_basic_category", "targets": [target]})
        initial = self.tool("render_and_verify")
        codes = {issue["code"] for issue in initial["result"]["issues"]}
        self.assertIn("LOW_EXPRESSIONS_PER_ELEMENT", codes)
        self.assertNotIn("LOW_EXPRESSION_DIVERSITY", codes)
        self.tool("plan_queries", {"queries": [
            {"query_id": "q_spatial", "query_type": "spatial", "query": "参照物左侧的核心物体"},
            {"query_id": "q_ordinal", "query_type": "ordinal", "query": "从左数第一个核心物体"}]})
        self.tool("upsert_annotation", {"query_id": "q_basic_category", "targets": [target],
                                        "also_query_ids": ["q_spatial", "q_ordinal"]})
        combined = self.tool("render_and_verify")
        self.assertNotIn("LOW_EXPRESSIONS_PER_ELEMENT", {issue["code"] for issue in combined["result"]["issues"]})
        report = self.invoke("review", str(self.output), expected=2)
        self.assertEqual(report["richness"]["element_count"], 1)
        self.assertEqual(report["richness"]["positive_expression_count"], 3)
        self.assertEqual(report["richness"]["shared_element_count"], 1)
        self.assertEqual(report["richness"]["expressions_per_element"], 3.0)
        self.assertEqual(report["richness"]["nested_child_count"], 0)
        self.assertEqual(report["richness"]["part_query_count"], 0)
        self.output = self.caller / "restricted richness"
        self.invoke("init", self.image.name, "--output-dir", self.output.name,
                    "--query-types", "basic_category,spatial,ordinal", "--max-queries", "11")
        self.plan("basic_category")
        self.tool("upsert_annotation", {"query_id": "q_basic_category", "targets": [target]})
        restricted = self.tool("render_and_verify")
        self.assertNotIn("LOW_EXPRESSIONS_PER_ELEMENT", {issue["code"] for issue in restricted["result"]["issues"]})

    def test_python_pixel_coordinates_refuse_normalized_values_before_registering_geometry(self) -> None:
        self.initialize("point")
        self.plan("point")
        before = self.state()["state"]
        for code in ("result = {'point': (500, 500)}", "result = {'geometries': {'valid': {'point': (40, 30)}, 'invalid': {'point': (500, 500)}}}"):
            failed = self.tool("run_python", {"code": code}, expected=2)
            self.assertIn("to_px", failed["result"]["error"])
            self.assertEqual(self.state()["state"]["geometry_store"], before["geometry_store"])
            self.assertEqual(self.state()["state"]["geom_counter"], before["geom_counter"])
        result = self.tool("run_python", {"code": "result = {'point': to_px(500, 500)}"})
        self.tool("upsert_annotation", {"query_id": "q_point", "targets": [
            {"geometry_ref": result["result"]["geometry_ref"]}]})
        self.assertEqual(self.state()["state"]["grounded"]["q_point"][0]["point"], [100.0, 50.0])

    def test_legacy_backend_missing_fanout_schema_is_rejected_and_silent_ignore_rolls_back(self) -> None:
        self.initialize("basic_category,spatial,ordinal")
        self.plan("basic_category", "spatial", "ordinal")
        original = self.state()
        # A backend that advertises the feature but ignores it must not report
        # success or persist only the primary Query's partial write.
        with (self.backend / "harness.py").open("a", encoding="utf-8") as target:
            target.write(
                "\n_original_dispatch_for_test = AutoLabelHarness._dispatch_tool\n"
                "async def _ignore_fanout_for_test(self, name, args, *rest, **kwargs):\n"
                "    if name == 'upsert_annotation':\n"
                "        args = dict(args)\n"
                "        args.pop('also_query_ids', None)\n"
                "    return await _original_dispatch_for_test(self, name, args, *rest, **kwargs)\n"
                "AutoLabelHarness._dispatch_tool = _ignore_fanout_for_test\n")
        arguments = {"query_id": "q_basic_category", "also_query_ids": ["q_spatial", "q_ordinal"],
                     "targets": [{"bbox": {"xmin": 100, "ymin": 100, "xmax": 400, "ymax": 400}}]}
        self.tool("upsert_annotation", arguments, expected=2)
        self.assertEqual(self.state()["state"], original["state"])
        self.assertEqual(self.state()["content_revision"], original["content_revision"])
        # Older checkouts have the vision/export helpers but not the new schema.
        with (self.backend / "harness.py").open("a", encoding="utf-8") as target:
            target.write(
                "\n_original_schema_for_test = _build_agent_tools\n"
                "def _legacy_schema_for_test(*args, **kwargs):\n"
                "    definitions = _original_schema_for_test(*args, **kwargs)\n"
                "    for item in definitions:\n"
                "        fn = item['function']\n"
                "        if fn['name'] == 'upsert_annotation':\n"
                "            fn['parameters']['properties'].pop('also_query_ids', None)\n"
                "    return definitions\n"
                "_build_agent_tools = _legacy_schema_for_test\n")
        checked = self.invoke("check", expected=2)
        self.assertFalse(checked["ready"])
        self.assertFalse(checked["backend_compatible"])
        self.assertIn("also_query_ids", json.dumps(checked))
        self.tool("upsert_annotation", arguments, expected=2)
        self.assertEqual(self.state()["state"], original["state"])

    def test_python_explicit_holes_survive_dataset_zip_as_binary_original_resolution_mask(self) -> None:
        self.initialize("part")
        self.plan("part")
        geometry = self.tool("run_python", {"code":
            "result = {'polygons': [bbox_poly(40, 20, 160, 80)], 'holes': [[bbox_poly(80, 40, 120, 60)]]}"})
        self.tool("upsert_annotation", {"query_id": "q_part", "targets": [
            {"label": "带孔部件", "geometry_ref": geometry["result"]["geometry_ref"]}]})
        self.acknowledge_preview()
        self.tool("finish")
        exported = self.invoke("export", str(self.output), "--status", "done")
        verify_mask = (
            "import io,json,sys,zipfile\nfrom PIL import Image\n"
            "with zipfile.ZipFile(sys.argv[1]) as archive:\n"
            "    ann = json.loads(archive.read('annotations.json'))\n"
            "    rel = ann['images'][0]['elements'][0]['mask']\n"
            "    mask = Image.open(io.BytesIO(archive.read(rel))).convert('L')\n"
            "    print(json.dumps({'size': list(mask.size), 'values': sorted(set(mask.getdata())), "
            "'hole': mask.getpixel((100,50)), 'outer': mask.getpixel((50,30)), "
            "'background': mask.getpixel((10,10))}))\n"
        )
        checked = subprocess.run([str(BACKEND_PYTHON), "-c", verify_mask, exported["dataset_zip"]],
                                 cwd=self.caller, env=self.env, capture_output=True, text=True, timeout=20)
        self.assertEqual(checked.returncode, 0, checked.stdout + checked.stderr)
        self.assertEqual(json.loads(checked.stdout), {
            "size": [200, 100], "values": [0, 255], "hole": 0, "outer": 255, "background": 0})

    def test_upload_mock_merges_remote_ids_preserves_status_and_applies_explicit_override(self) -> None:
        def image_record(image_id: str, name: str, status: str, x: int) -> dict:
            return {
                "id": image_id, "name": name, "src": "data:image/png;base64," + base64.b64encode(self.image.read_bytes()).decode(),
                "width": 200, "height": 100, "status": status, "description": "合成图片的显式点标注。",
                "elements": [{"id": image_id + "-element", "name": "一个点", "color": "#10b981", "visible": True,
                              "shapes": [{"kind": "point", "operation": "add", "points": [{"x": x, "y": 30}]}]}],
                "expressions": [{"id": image_id + "-query", "text": "标注点", "category": "点",
                                 "elementIds": [image_id + "-element"]}],
            }
        remote = {"version": 1, "name": "远端项目", "images": [
            image_record("remote-only", "仅远端.png", "annotating", 10),
            image_record("shared", "原始版本.png", "annotating", 20)]}
        incoming = {"version": 1, "name": "传入项目", "images": [
            image_record("shared", "替换版本.png", "annotating", 50),
            image_record("new", "新增版本.png", "pending", 80)]}
        source = self.caller / "exported dataset"
        source.mkdir()
        source_json = source / "project.json"
        source_json.write_text(json.dumps(incoming, ensure_ascii=False), encoding="utf-8")
        remote_json = self.caller / "remote.json"
        remote_json.write_text(json.dumps(remote, ensure_ascii=False), encoding="utf-8")
        upload_log = self.caller / "upload.json"
        mock_env = {"GROUNDING_TEST_UPLOAD_LOG": str(upload_log), "GROUNDING_TEST_REMOTE_PROJECT": str(remote_json)}

        self.invoke("upload", str(source), "--api-url", "http://synthetic.invalid", "--merge-remote", extra_env=mock_env)
        requests = json.loads(upload_log.read_text(encoding="utf-8"))
        self.assertEqual([item["method"] for item in requests], ["GET", "PUT"])
        self.assertTrue(all(item["url"] == "http://synthetic.invalid/api/projects/grounding" for item in requests))
        payload = requests[-1]["payload"]
        self.assertEqual(payload["task"], "grounding")
        self.assertEqual(payload["name"], remote["name"])
        expected_images = [remote["images"][0], *incoming["images"]]
        self.assertEqual([image["id"] for image in payload["images"]], [image["id"] for image in expected_images])
        for actual, expected_image in zip(payload["images"], expected_images):
            for field in ("name", "src", "width", "height", "status", "description", "expressions"):
                self.assertEqual(actual[field], expected_image[field])
            self.assertEqual(actual["elements"][0]["shapes"][0]["points"],
                             expected_image["elements"][0]["shapes"][0]["points"])
        self.assertEqual(json.loads(source_json.read_text(encoding="utf-8")), incoming)

        upload_log.unlink()
        self.invoke("upload", str(source_json), "--api-url", "http://synthetic.invalid/api",
                    "--status", "done", extra_env=mock_env)
        requests = json.loads(upload_log.read_text(encoding="utf-8"))
        self.assertEqual([item["method"] for item in requests], ["PUT"])
        self.assertEqual(requests[0]["url"], "http://synthetic.invalid/api/projects/grounding")
        expected = copy.deepcopy(incoming)
        for image in expected["images"]:
            image["status"] = "done"
        uploaded = requests[0]["payload"]
        self.assertEqual(uploaded["name"], expected["name"])
        self.assertEqual([image["status"] for image in uploaded["images"]], ["done", "done"])
        self.assertEqual([image["id"] for image in uploaded["images"]], [image["id"] for image in expected["images"]])
        for actual, expected_image in zip(uploaded["images"], expected["images"]):
            self.assertEqual(actual["expressions"], expected_image["expressions"])
            self.assertEqual(actual["elements"][0]["shapes"][0]["points"],
                             expected_image["elements"][0]["shapes"][0]["points"])

    def test_existing_v02_session_preserves_its_query_limit(self) -> None:
        self.initialize("point")
        session = self.state()
        session["plugin_version"] = "0.2.0"
        session["config"]["max_queries"] = 10
        (self.output / "session.json").write_text(json.dumps(session), encoding="utf-8")
        self.invoke("review", str(self.output), expected=2)
        self.assertEqual(self.state()["config"]["max_queries"], 10)
        self.tool("plan_queries", {"queries": [
            {"query_id": f"q{index}", "query_type": "point", "query": f"标注点{index}"}
            for index in range(11)]}, expected=2)
        self.assertFalse(self.state()["state"]["planned"])
        self.plan("point")
        self.assertEqual(self.state()["config"]["max_queries"], 10)


if __name__ == "__main__":
    unittest.main()
