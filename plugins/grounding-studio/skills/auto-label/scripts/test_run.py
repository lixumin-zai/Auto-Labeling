"""Real local tool integration; copied backend, synthetic images, no model calls."""
from __future__ import annotations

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
        for name in ("harness.py", "refdet.py", "segmentation.py", "main.py"):
            shutil.copyfile(REPOSITORY / "backend" / name, self.backend / name)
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
        with (self.backend / "segmentation.py").open("a", encoding="utf-8") as target:
            target.write(
                "\nif os.environ.get('GROUNDING_TEST_SEGMENT_FAIL') == '1':\n"
                "    async def _failed_segmentation(*args, **kwargs):\n"
                "        raise RuntimeError('Synthetic segmentation service failure')\n"
                "    ImageSegmentationHttpAdapter.segment = _failed_segmentation\n")
        (self.guard / "sitecustomize.py").write_text(
            "import os, socket\nfrom pathlib import Path\n"
            "def refuse_network(*args, **kwargs):\n"
            "    Path(os.environ['GROUNDING_TEST_FORBIDDEN_CALLS']).write_text('network')\n"
            "    raise RuntimeError('Network forbidden by integration test')\n"
            "socket.socket.connect = refuse_network\n"
            "socket.socket.connect_ex = refuse_network\n"
            "socket.create_connection = refuse_network\n", encoding="utf-8")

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
        self.acknowledge_preview()
        self.tool("finish", expected=2)
        self.tool("upsert_annotation", {"query_id": "q_no_target", "targets": [
            {"point": {"x": 100, "y": 100}}]}, expected=2)
        self.tool("upsert_annotation", {"query_id": "q_no_target", "targets": []})
        self.tool("finish", expected=2)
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
                     ("init", self.image.name, "--max-queries", "61"),
                     ("init", self.image.name, "--query-types", "appearance")):
            process = subprocess.run([str(BACKEND_PYTHON), str(RUNNER), *args], cwd=self.caller,
                                     env=self.env, capture_output=True, text=True, timeout=15)
            self.assertEqual(process.returncode, 2, process.stdout + process.stderr)
        old_trace = self.caller / "old-trace.json"
        old_trace.write_text(json.dumps({"stop_reason": "finished", "verification": {
            "passed": True, "vlm_verified": True}, "agent_turns": []}), encoding="utf-8")
        self.invoke("review", str(old_trace), expected=2)


if __name__ == "__main__":
    unittest.main()
