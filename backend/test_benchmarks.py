"""Benchmark integration: scoped file access, exact artifacts and repeatable imports."""
import base64
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from benchmarks import import_benchmark, router
from core.storage import get_workspace, list_eval_reports, save_workspace


class BenchmarkIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.env = patch.dict("os.environ", {"FEISHU_BENCHMARK_DIR": str(self.root),
            "GROUNDING_DATABASE": str(self.root / "studio.sqlite3"), "GROUNDING_ASSETS_DIR": str(self.root / "assets")})
        self.env.start()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(self.env.stop)
        raw = io.BytesIO()
        Image.new("RGB", (12, 10), "white").save(raw, "PNG")
        image = {"id": "image1", "name": "01.png", "src": "data:image/png;base64," + base64.b64encode(raw.getvalue()).decode(),
                 "width": 12, "height": 10, "status": "annotating", "elements": [], "expressions": []}
        rows = []
        for model in ["codex", "doubao", "gemini"]:
            project = {"version": 1, "task": "grounding", "name": model, "images": [image]}
            report = {"eval_id": "original", "task": "grounding", "eval_mode": "reference_free",
                      "target_info": {"name": model}, "overall": {"score": 91, "grade": "A", "gate_decision": "PASS"},
                      "fix_plan": {"eval_id": "original"}}
            payloads = {f"{model}/01/project.json": project, f"{model}/export/project.json": project,
                        f"{model}/01/trace.json": {"agent_turns": [], "cost": None},
                        f"{model}/01/session.json": {"events": []},
                        f"evaluations/{model}/01/eval_session.json": {},
                        f"evaluations/{model}/01/report/eval_report.json": report}
            for path, payload in payloads.items(): self.write(path, payload)
            rows.append({"model": model, "index": 1, "subject": "物理", "stop_reason": "max_turns" if model == "doubao" else "finished", "project": f"{model}/01/project.json",
                "trace": f"{model}/01/trace.json", "preview": f"{model}/01/preview.jpg", "annotations": f"{model}/01/annotations.json",
                "evidence": f"review_books/{model}_01.jpg", "report": f"evaluations/{model}/01/report/eval_report.md",
                "eval_session": f"evaluations/{model}/01/eval_session.json", "config": {"private": "omit"}, "usage_and_pricing": {}})
        self.write("reports/comparison.json", {"results": rows, "summary": [{"model": m, "label": m} for m in ["codex", "doubao", "gemini"]]})
        (self.root / "inputs").mkdir()
        (self.root / "inputs/01.png").write_bytes(raw.getvalue())
        app = FastAPI()
        app.include_router(router)
        self.client = TestClient(app)

    def write(self, path, payload):
        file = self.root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(payload))

    def test_read_only_result_and_scoped_artifact_access(self):
        source = self.root / "codex/01/project.json"
        original = source.read_bytes()
        catalog = self.client.get("/api/benchmarks/feishu").json()
        self.assertNotIn("config", catalog["results"][0])
        result = self.client.get("/api/benchmarks/feishu/results/codex/1")
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["report"]["overall"]["score"], 91)
        self.assertEqual(source.read_bytes(), original)
        self.assertEqual(self.client.get("/api/benchmarks/feishu/files/inputs/01.png").status_code, 200)
        self.write("private.json", {"secret": "hidden"})
        self.assertEqual(self.client.get("/api/benchmarks/feishu/files/private.json").status_code, 404)
        self.assertEqual(self.client.get("/api/benchmarks/feishu/files/%2e%2e%2fprivate.json").status_code, 404)
        self.assertEqual(self.client.get("/api/benchmarks/feishu/results/codex/999").status_code, 404)
        self.assertEqual(self.client.get("/api/benchmarks/feishu/results/unknown/1").status_code, 422)

    def test_repeat_import_preserves_edited_workspace_and_report_scores(self):
        receipt = import_benchmark()
        self.assertEqual(receipt["workspace_count"], 3)
        self.assertEqual(receipt["report_count"], 3)
        workspace = get_workspace("ws_feishu_codex")
        self.assertEqual(workspace["summary"]["done_count"], 1)
        self.assertEqual(get_workspace("ws_feishu_doubao")["summary"]["done_count"], 0)
        self.assertEqual(get_workspace("ws_feishu_gemini")["summary"]["done_count"], 1)
        project = workspace["project"]
        self.assertTrue(project["images"][0]["src"].startswith("/api/assets/"))
        project["name"] = "用户编辑的项目"
        saved = save_workspace(task="grounding", project_dict=project, workspace_id=workspace["id"])
        import_benchmark()
        current = get_workspace(workspace["id"])
        self.assertEqual(current["name"], "用户编辑的项目")
        self.assertEqual(current["version"], saved["version"])
        reports = list_eval_reports()
        self.assertEqual(len(reports), 3)
        self.assertTrue(all(r.score == 91 for r in reports))
        row = self.client.get("/api/benchmarks/feishu").json()["results"][0]
        self.assertEqual(row["eval_id"], "feishu_codex_01")
