"""End-to-end tests for the $auto-eval Codex Plugin CLI (blind audit, evidence guardrails, export, compare, batch)."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[5]
SCRIPT = Path(__file__).resolve().parent / "run.py"


def _run_cli(*args: str) -> tuple[int, dict]:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--project-root", str(REPO_ROOT), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    raw = proc.stdout.strip() or proc.stderr.strip()
    return proc.returncode, json.loads(raw)


class AutoEvalPluginCLITests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_check_command(self):
        code, data = _run_cli("check")
        self.assertEqual(code, 0)
        self.assertTrue(data["ok"])
        self.assertEqual(data["skill"], "auto-eval")
        self.assertFalse(data["external_llm_required"])
        self.assertEqual(data["taxonomy_counts"], {"grounding": 32, "question-det": 32})

    def test_full_blind_audit_workflow_and_guardrails_on_real_sample(self):
        sample_dir = REPO_ROOT / "test/1/out/row-0129-qdet"
        if not sample_dir.is_dir():
            self.skipTest("Sample row-0129-qdet not present")

        eval_dir = self.tmp / "eval_qdet"
        # 1. Init
        code, init_data = _run_cli("init", str(sample_dir), "--output-dir", str(eval_dir), "--profile", "fast")
        self.assertEqual(code, 0, init_data)
        self.assertEqual(init_data["task"], "question-det")
        self.assertTrue(init_data["blind_mode"])
        self.assertGreater(len(init_data["initial_evidence"]), 0)
        ev0_id = init_data["initial_evidence"][0]["evidence_id"]

        # 2. get_eval_brief must NOT leak original annotator's visual_review_conclusion
        code, brief = _run_cli("tool", str(eval_dir), "--name", "get_eval_brief", "--args", "{}")
        self.assertEqual(code, 0)
        brief_json = json.dumps(brief, ensure_ascii=False)
        self.assertNotIn("visual_review_conclusion", brief_json)
        self.assertTrue(brief["result"]["blind_mode"])

        # 3. Guardrail: verdict without evidence_ids must fail with exit code 2
        code, bad_v = _run_cli(
            "tool", str(eval_dir), "--name", "record_item_verdict",
            "--args", json.dumps({"item_id": "residual::page_0", "scope_level": "page", "status": "pass", "evidence_ids": []}),
        )
        self.assertEqual(code, 2)
        self.assertFalse(bad_v["ok"])

        # 4. Generate spotlight + relation audit + microscope zoom
        code, spot = _run_cli("tool", str(eval_dir), "--name", "render_item_spotlight", "--args", json.dumps({"max_per_sheet": 4}))
        self.assertEqual(code, 0, spot)
        spot_ev = spot["result"]["evidence_id"]
        self.assertTrue(Path(spot["result"]["visual_path"]).is_file())

        code, rel = _run_cli("tool", str(eval_dir), "--name", "render_relation_audit", "--args", json.dumps({"page_index": 0}))
        self.assertEqual(code, 0, rel)
        self.assertTrue(Path(rel["result"]["visual_path"]).is_file())

        code, zoom = _run_cli("tool", str(eval_dir), "--name", "inspect_eval_crop", "--args", json.dumps({"target_id": "p0_q01", "enhance": "contrast"}))
        self.assertEqual(code, 0, zoom)
        self.assertTrue(Path(zoom["result"]["visual_path"]).is_file())

        # 5. Record verdicts for all unaudited P0 items
        p0_items = brief["result"]["unaudited_p0"]
        verdicts_payload = [
            {
                "item_id": item["item_id"],
                "scope_level": item["scope_level"],
                "status": "pass",
                "evidence_ids": [ev0_id, spot_ev],
                "scores": {"D1_recall_exclusion_purity": 4.8, "D2_polygon_tightness_conflict": 4.6},
                "note": "已对照残余排查图与局部放大图核查，无漏题无严重切字。",
            }
            for item in p0_items
        ]
        code, rec = _run_cli("tool", str(eval_dir), "--name", "record_item_verdict", "--args", json.dumps({"verdicts": verdicts_payload}))
        self.assertEqual(code, 0, rec)

        # 6. Guardrail: export before finish fails without --allow-partial
        code, exp_block = _run_cli("export", str(eval_dir))
        self.assertEqual(code, 2)
        self.assertFalse(exp_block["ok"])

        # 7. compute_eval_summary -> confirm_eval_review -> finish -> review -> export
        code, comp = _run_cli("tool", str(eval_dir), "--name", "compute_eval_summary", "--args", "{}")
        self.assertEqual(code, 0, comp)
        self.assertIn("self_audit_calibration", comp["result"])
        eval_rev = comp["result"]["eval_revision"]

        code, conf = _run_cli(
            "tool", str(eval_dir), "--name", "confirm_eval_review",
            "--args", json.dumps({
                "eval_revision": eval_rev,
                "executive_summary": "已完成 row-0129-qdet 独立盲审评估：所有 P0 高危项已通过取证图逐一核验，无漏题与严重重叠，可交付。",
            }),
        )
        self.assertEqual(code, 0, conf)

        code, fin = _run_cli("tool", str(eval_dir), "--name", "finish", "--args", "{}")
        self.assertEqual(code, 0, fin)

        code, rev = _run_cli("review", str(eval_dir))
        self.assertEqual(code, 0, rev)
        self.assertTrue(rev["complete"])

        code, exp = _run_cli("export", str(eval_dir))
        self.assertEqual(code, 0, exp)
        for key in ("eval_report_json", "eval_report_md", "eval_dashboard_html", "fix_plan_json"):
            self.assertTrue(Path(exp["outputs"][key]).is_file())

        # 8. Compare & batch-summary using two exported reports
        diff_dir = self.tmp / "diff_out"
        code, cmp_res = _run_cli("compare", str(eval_dir), str(eval_dir), "--output-dir", str(diff_dir))
        self.assertEqual(code, 0, cmp_res)
        self.assertEqual(cmp_res["diff"]["verdict"], "NEUTRAL")

        batch_dir = self.tmp / "batch_out"
        code, bat_res = _run_cli("batch-summary", str(eval_dir), str(eval_dir), "--output-dir", str(batch_dir))
        self.assertEqual(code, 0, bat_res)
        self.assertEqual(bat_res["batch_summary"]["unit_count"], 2)


if __name__ == "__main__":
    unittest.main()
