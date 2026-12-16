"""Comprehensive tests for Auto-Evaluation Engine, Mutation Adversarial Suite, Multi-Level Metrics & API."""
from __future__ import annotations

import base64
import copy
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

import main
import question_det as qdet
from eval_engine import (
    aggregate_batch_reports,
    compare_eval_reports,
    evaluate_grounding_against_gt,
    evaluate_qdet_against_gt,
    export_ab_diff,
    export_batch_summary,
    export_eval_bundle,
    load_eval_target,
    run_deterministic_evaluation,
)
from eval_engine import visuals as eval_visuals
from eval_engine.schemas import ItemVerdict, MissedFinding


def _make_textured_image_data_url(w: int = 400, h: int = 300) -> str:
    im = Image.new("RGB", (w, h), (245, 245, 242))
    draw = ImageDraw.Draw(im)
    # Draw high-contrast objects + text-like strokes
    draw.rectangle((40, 60, 170, 220), fill=(45, 95, 160), outline=(10, 20, 40), width=3)
    draw.ellipse((230, 80, 350, 200), fill=(190, 75, 50), outline=(30, 15, 10), width=3)
    # Nested small part inside left box
    draw.rectangle((65, 165, 105, 200), fill=(240, 210, 60), outline=(20, 20, 20), width=2)
    # Text label box near top
    draw.rectangle((48, 22, 118, 48), fill=(255, 255, 255))
    for x in range(54, 112, 8):
        draw.line([(x, 26), (x + 3, 44)], fill=(15, 15, 15), width=2)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _sample_clean_grounding_project() -> dict:
    data_url = _make_textured_image_data_url(400, 300)
    return {
        "version": 1,
        "task": "grounding",
        "name": "测试电路与物体精标项目",
        "images": [
            {
                "id": "img_01",
                "name": "sample.jpg",
                "file_name": "sample.jpg",
                "width": 400,
                "height": 300,
                "status": "done",
                "dataUrl": data_url,
                "description": "画面左侧有一个蓝色矩形仪表（含左下角黄色接线柱部件），上方有文字标号，右侧有一个红色圆形物体。",
                "elements": [
                    {
                        "id": "el_left",
                        "name": "左侧蓝色仪表",
                        "color": "#0f766e",
                        "shapes": [
                            {
                                "kind": "polygon",
                                "operation": "add",
                                "points": [{"x": 40, "y": 60}, {"x": 170, "y": 60}, {"x": 170, "y": 220}, {"x": 40, "y": 220}],
                            }
                        ],
                    },
                    {
                        "id": "el_right",
                        "name": "右侧红色圆形",
                        "color": "#dc2626",
                        "shapes": [
                            {
                                "kind": "polygon",
                                "operation": "add",
                                "points": [
                                    {"x": 290, "y": 80},
                                    {"x": 335, "y": 98},
                                    {"x": 350, "y": 140},
                                    {"x": 335, "y": 182},
                                    {"x": 290, "y": 200},
                                    {"x": 245, "y": 182},
                                    {"x": 230, "y": 140},
                                    {"x": 245, "y": 98},
                                ],
                            }
                        ],
                    },
                    {
                        "id": "el_part",
                        "name": "仪表左下接线柱",
                        "color": "#d97706",
                        "shapes": [
                            {
                                "kind": "polygon",
                                "operation": "add",
                                "points": [{"x": 65, "y": 165}, {"x": 105, "y": 165}, {"x": 105, "y": 200}, {"x": 65, "y": 200}],
                            }
                        ],
                    },
                    {
                        "id": "el_text",
                        "name": "标号文字",
                        "color": "#2563eb",
                        "shapes": [
                            {
                                "kind": "polygon",
                                "operation": "add",
                                "points": [{"x": 50, "y": 24}, {"x": 116, "y": 24}, {"x": 116, "y": 46}, {"x": 50, "y": 46}],
                            }
                        ],
                    },
                    {
                        "id": "el_pt",
                        "name": "圆心点",
                        "color": "#7c3aed",
                        "shapes": [{"kind": "point", "operation": "add", "point": {"x": 290, "y": 140}}],
                    },
                    {
                        "id": "el_line",
                        "name": "顶边线段",
                        "color": "#16a34a",
                        "shapes": [
                            {
                                "kind": "line",
                                "operation": "add",
                                "lineKind": "segment",
                                "points": [{"x": 40, "y": 60}, {"x": 170, "y": 60}],
                            }
                        ],
                    },
                ],
                "expressions": [
                    {"id": "q1", "query_id": "q1", "category": "基础类别", "text": "蓝色仪表", "elementIds": ["el_left"]},
                    {"id": "q2", "query_id": "q2", "category": "空间与方位", "text": "左边的物体", "elementIds": ["el_left"]},
                    {"id": "q3", "query_id": "q3", "category": "空间与方位", "text": "右边的物体", "elementIds": ["el_right"]},
                    {"id": "q4", "query_id": "q4", "category": "文本指代", "text": "标号下方的蓝色仪表", "elementIds": ["el_left"]},
                    {"id": "q5", "query_id": "q5", "category": "部件级指代", "text": "蓝色仪表的接线柱", "elementIds": ["el_part"]},
                    {"id": "q6", "query_id": "q6", "category": "文本", "text": "文本\"A\"", "elementIds": ["el_text"]},
                    {"id": "q7", "query_id": "q7", "category": "点", "text": "红色圆形中心点", "elementIds": ["el_pt"]},
                    {"id": "q8", "query_id": "q8", "category": "线", "text": "蓝色仪表顶部边缘线段", "elementIds": ["el_line"]},
                    {"id": "q9", "query_id": "q9", "category": "无目标 / 拒识", "text": "绿色电压表", "elementIds": []},
                ],
            }
        ],
    }


class GroundingMutationAndHierarchyTests(unittest.TestCase):
    def test_fractional_export_masks_match_and_corruption_is_detected(self):
        from harness import render_element_mask_bytes

        project = _sample_clean_grounding_project()
        shapes = [
            {"kind": "polygon", "operation": "add", "points": [
                {"x": 61.7, "y": 73.6}, {"x": 66.7, "y": 73.6},
                {"x": 66.7, "y": 79.6}, {"x": 61.7, "y": 79.6}]},
            {"kind": "polygon", "operation": "subtract", "points": [
                {"x": 63.7, "y": 75.6}, {"x": 64.7, "y": 75.6},
                {"x": 64.7, "y": 77.6}, {"x": 63.7, "y": 77.6}]},
        ]
        project["images"][0]["elements"][0]["shapes"] = shapes
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            project["images"][0]["elements"][0]["mask"] = "fractional.png"
            mask = folder / "fractional.png"
            mask.write_bytes(render_element_mask_bytes({"shapes": shapes}, 400, 300))
            path = folder / "project.json"
            path.write_text(json.dumps(project))
            clean = run_deterministic_evaluation(path, task="grounding")
            el = next(e for e in clean.hierarchical_metrics.elements if e.element_id == "el_left")
            self.assertEqual(el.mask_sync_iou, 1.0)
            # An entirely blank replacement must still fail the artifact check.
            Image.new("L", (400, 300), 0).save(mask)
            corrupt = run_deterministic_evaluation(path, task="grounding")
            self.assertTrue(any(d.code == "G-PRO-01" and d.severity == "S1" for d in corrupt.defects))

    def test_clean_grounding_hierarchical_metrics(self):
        proj = _sample_clean_grounding_project()
        rep = run_deterministic_evaluation(proj, task="grounding")
        self.assertEqual(rep.task, "grounding")
        self.assertEqual(rep.hierarchical_metrics.levels, ["object", "query", "image", "project"])
        self.assertEqual(len(rep.hierarchical_metrics.elements), 6)
        self.assertEqual(len(rep.hierarchical_metrics.queries), 9)
        self.assertEqual(len(rep.hierarchical_metrics.images), 1)
        self.assertIsNotNone(rep.hierarchical_metrics.project)
        self.assertGreaterEqual(rep.overall.score, 85.0)
        self.assertFalse(rep.overall.veto_triggered)
        self.assertEqual(rep.overall.gate_decision, "PASS")
        # Nested child detection works on el_part inside el_left
        part_m = next(e for e in rep.hierarchical_metrics.elements if e.element_id == "el_part")
        self.assertTrue(part_m.is_nested_child)
        self.assertEqual(part_m.host_element_id, "el_left")

    def test_grounding_mutations_trigger_exact_taxonomy_and_score_drop(self):
        base = _sample_clean_grounding_project()
        clean_rep = run_deterministic_evaluation(base, task="grounding")

        # Mutation 1: Self-intersecting bowtie polygon -> G-BND-06 S0 Hard Veto
        m1 = copy.deepcopy(base)
        m1["images"][0]["elements"][0]["shapes"][0]["points"] = [
            {"x": 40, "y": 60}, {"x": 170, "y": 220}, {"x": 170, "y": 60}, {"x": 40, "y": 220}
        ]
        r1 = run_deterministic_evaluation(m1, task="grounding")
        self.assertTrue(r1.overall.veto_triggered)
        self.assertIn("G-BND-06", {d.code for d in r1.defects})
        self.assertLess(r1.overall.score, clean_rep.overall.score)

        # Mutation 2: text_ref duplicating literal text box -> G-CAT-01
        m2 = copy.deepcopy(base)
        m2["images"][0]["expressions"][3]["elementIds"] = ["el_text"]
        r2 = run_deterministic_evaluation(m2, task="grounding")
        self.assertIn("G-CAT-01", {d.code for d in r2.defects})

        # Mutation 3: part enlarged to cover host -> G-CAT-03
        m3 = copy.deepcopy(base)
        m3["images"][0]["elements"][2]["shapes"][0]["points"] = [
            {"x": 40, "y": 60}, {"x": 170, "y": 60}, {"x": 170, "y": 220}, {"x": 40, "y": 220}
        ]
        r3 = run_deterministic_evaluation(m3, task="grounding")
        self.assertIn("G-CAT-03", {d.code for d in r3.defects})

        # Mutation 4: Spatial left/right inversion -> G-SEM-01
        m4 = copy.deepcopy(base)
        m4["images"][0]["expressions"][1]["elementIds"] = ["el_right"]
        m4["images"][0]["expressions"][2]["elementIds"] = ["el_left"]
        r4 = run_deterministic_evaluation(m4, task="grounding")
        self.assertIn("G-SEM-01", {d.code for d in r4.defects})

        # Mutation 5: no_target contradiction with positive query -> G-NEG-03 S0 veto
        m5 = copy.deepcopy(base)
        m5["images"][0]["expressions"][8]["text"] = "蓝色仪表"
        r5 = run_deterministic_evaluation(m5, task="grounding")
        self.assertTrue(r5.overall.veto_triggered)
        self.assertIn("G-NEG-03", {d.code for d in r5.defects})

        # Mutation 6: Duplicate cloned element -> G-REL-02
        m6 = copy.deepcopy(base)
        clone = copy.deepcopy(m6["images"][0]["elements"][0])
        clone["id"] = "el_left_clone"
        m6["images"][0]["elements"].append(clone)
        m6["images"][0]["expressions"][1]["elementIds"] = ["el_left_clone"]
        r6 = run_deterministic_evaluation(m6, task="grounding")
        self.assertIn("G-REL-02", {d.code for d in r6.defects})

    def test_grounding_gt_benchmark_and_monotonicity(self):
        gt_proj = _sample_clean_grounding_project()
        # Perfect match against self
        perfect = run_deterministic_evaluation(gt_proj, task="grounding", gt=gt_proj)
        self.assertEqual(perfect.eval_mode, "reference_based")
        self.assertIsNotNone(perfect.gt_benchmark)
        self.assertAlmostEqual(perfect.gt_benchmark["mIoU"], 1.0, places=3)
        self.assertAlmostEqual(perfect.gt_benchmark["mBF1"], 1.0, places=3)
        self.assertAlmostEqual(perfect.gt_benchmark["N_Acc"], 1.0, places=3)
        self.assertAlmostEqual(perfect.gt_benchmark["point_PCK@0.02"], 1.0, places=3)
        self.assertAlmostEqual(perfect.gt_benchmark["line_F1"], 1.0, places=3)

        # Shifted prediction decreases mIoU & mBF1 monotonically
        shifted = copy.deepcopy(gt_proj)
        for pt in shifted["images"][0]["elements"][0]["shapes"][0]["points"]:
            pt["x"] += 30
        rep_shift = run_deterministic_evaluation(shifted, task="grounding", gt=gt_proj)
        self.assertLess(rep_shift.gt_benchmark["mIoU"], perfect.gt_benchmark["mIoU"])
        self.assertLess(rep_shift.overall.score, perfect.overall.score)


class QDetMutationAndHierarchyTests(unittest.TestCase):
    def _sim_payload(self) -> dict:
        sim_imgs, sim_doc = qdet.build_25_scenario_simulation_suite()
        return qdet.to_studio_project(sim_doc, sim_imgs)

    def test_25_scenario_simulation_hierarchical_metrics_and_mutations(self):
        clean_proj = self._sim_payload()
        clean_rep = run_deterministic_evaluation(clean_proj, task="question-det")
        self.assertEqual(clean_rep.task, "question-det")
        self.assertEqual(clean_rep.hierarchical_metrics.levels, ["region", "entity", "relation", "page", "exam_set"])
        self.assertEqual(len(clean_rep.hierarchical_metrics.pages), 6)
        self.assertIsNotNone(clean_rep.hierarchical_metrics.exam_set)
        self.assertEqual(clean_rep.hierarchical_metrics.exam_set.cross_page_gap_safety_rate, 1.0)
        self.assertFalse(clean_rep.overall.veto_triggered)

        # Mutation 1: Page-gap false cross-page merge -> Q-XPG-01 S0 Veto
        m_gap = copy.deepcopy(clean_proj)
        qdoc = m_gap["questionDocument"]
        # Find two pages with printed_page_no gap (e.g., page 3 -> page 4 has gap 6 -> 8 in simulation)
        gap_idx = None
        for idx in range(len(qdoc["pages"]) - 1):
            a = qdoc["pages"][idx].get("printed_page_no")
            b = qdoc["pages"][idx + 1].get("printed_page_no")
            if a and b and a.isdigit() and b.isdigit() and int(b) - int(a) > 1:
                gap_idx = idx
                break
        self.assertIsNotNone(gap_idx)
        assert gap_idx is not None
        p_a = qdoc["pages"][gap_idx]
        p_b = qdoc["pages"][gap_idx + 1]
        if p_a["regions"] and p_b["regions"]:
            shared_id = p_a["regions"][-1]["bind_id"]
            p_b["regions"][0]["bind_id"] = shared_id
            p_b["regions"][0]["root_bind_id"] = shared_id
            r_gap = run_deterministic_evaluation(m_gap, task="question-det")
            self.assertTrue(r_gap.overall.veto_triggered)
            self.assertIn("Q-XPG-01", {d.code for d in r_gap.defects})
            self.assertEqual(r_gap.hierarchical_metrics.exam_set.cross_page_gap_safety_rate, 0.0)

        # Mutation 2: Foreign overlap between two distinct questions -> Q-GEO-03 S0 Veto
        m_ov = copy.deepcopy(clean_proj)
        p0_regs = m_ov["questionDocument"]["pages"][0]["regions"]
        # Make second distinct root entity overlap heavily with first
        r0 = p0_regs[0]
        r_other = next(r for r in p0_regs[1:] if r["root_bind_id"] != r0["root_bind_id"] and r["category"] != "handwritten_answer")
        r_other["polygon_norm"] = copy.deepcopy(r0["polygon_norm"])
        r_other["bbox_norm"] = copy.deepcopy(r0["bbox_norm"])
        r_ov = run_deterministic_evaluation(m_ov, task="question-det")
        self.assertTrue(r_ov.overall.veto_triggered)
        self.assertIn("Q-GEO-03", {d.code for d in r_ov.defects})

        # Mutation 3: Header whitelist intrusion -> Q-EXC-01
        m_wl = copy.deepcopy(clean_proj)
        m_wl["questionDocument"]["pages"][0]["regions"].append(
            {
                "region_id": "p0_header_fp",
                "page_index": 0,
                "q_label": "Q99",
                "bind_id": "bind_fp_hdr",
                "root_bind_id": "bind_fp_hdr",
                "category": "question",
                "polygon_norm": [[100, 10], [880, 10], [880, 52], [100, 52]],
                "bbox_norm": [100, 10, 880, 52],
                "completeness": "complete",
            }
        )
        r_wl = run_deterministic_evaluation(m_wl, task="question-det")
        self.assertIn("Q-EXC-01", {d.code for d in r_wl.defects})

        # Mutation 4: GT Benchmark (exact self match + A/B diff vs mutated)
        gt_rep = run_deterministic_evaluation(clean_proj, task="question-det", gt=clean_proj)
        self.assertAlmostEqual(gt_rep.gt_benchmark["region_mIoU"], 1.0, places=3)
        self.assertAlmostEqual(gt_rep.gt_benchmark["entity_EM_F1"], 1.0, places=3)
        self.assertAlmostEqual(gt_rep.gt_benchmark["relation_graph_F1"], 1.0, places=3)

        diff = compare_eval_reports(clean_rep, r_ov, label_a="Clean", label_b="OverlapBug")
        self.assertEqual(diff.verdict, "REGRESSED")
        self.assertLess(diff.score_delta, 0.0)

        batch = aggregate_batch_reports([clean_rep, r_ov])
        self.assertEqual(batch.unit_count, 2)
        self.assertEqual(batch.veto_count, 1)


class VisualsExportAndAPITests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self._old_db = os.environ.get("GROUNDING_DATABASE")
        self._old_eval = os.environ.get("GROUNDING_EVAL_DIR")
        os.environ["GROUNDING_DATABASE"] = str(self.tmp_dir / "test.sqlite3")
        os.environ["GROUNDING_EVAL_DIR"] = str(self.tmp_dir / "eval_runs")
        self.client = TestClient(main.app)

    def tearDown(self):
        if self._old_db is None:
            os.environ.pop("GROUNDING_DATABASE", None)
        else:
            os.environ["GROUNDING_DATABASE"] = self._old_db
        if self._old_eval is None:
            os.environ.pop("GROUNDING_EVAL_DIR", None)
        else:
            os.environ["GROUNDING_EVAL_DIR"] = self._old_eval
        self._tmp.cleanup()

    def test_all_evidence_renderers_and_bundle_exports(self):
        proj = _sample_clean_grounding_project()
        target = load_eval_target(proj, task="grounding")
        ev_dir = self.tmp_dir / "ev"
        eval_visuals.render_residual_map(target, ev_dir / "res.jpg")
        eval_visuals.render_item_spotlight(target, ["q1", "q5", "q6"], ev_dir / "spot.jpg")
        eval_visuals.render_relation_audit(target, ev_dir / "rel.jpg")
        eval_visuals.inspect_eval_crop(target, ev_dir / "zoom.jpg", target_id="q5", enhance="contrast")
        eval_visuals.render_gt_diff(target, target, ev_dir / "diff.jpg")
        for fn in ("res.jpg", "spot.jpg", "rel.jpg", "zoom.jpg", "diff.jpg"):
            self.assertTrue((ev_dir / fn).is_file())
            self.assertGreater((ev_dir / fn).stat().st_size, 1000)

        rep = run_deterministic_evaluation(
            proj,
            task="grounding",
            verdicts=[
                ItemVerdict(
                    item_id="q1",
                    scope_level="query",
                    status="pass",
                    scores={"D1_localization_geometry": 5.0},
                    evidence_ids=["ev_001"],
                    note="轮廓精准",
                )
            ],
            missed_findings=[
                MissedFinding(
                    finding_id="miss_001",
                    task="grounding",
                    image_id="img_01",
                    expected_category="part",
                    bbox_norm=[100, 100, 140, 140],
                    description="测试漏检部件",
                    severity="S2",
                    defect_code="G-COV-02",
                    evidence_ids=["ev_001"],
                )
            ],
        )
        out = export_eval_bundle(rep, self.tmp_dir / "bundle")
        for key in ("eval_report_json", "eval_report_md", "eval_dashboard_html", "fix_plan_json", "metrics_queries_csv", "metrics_images_csv"):
            self.assertTrue(Path(out[key]).is_file(), f"Missing {key}")

    def test_fastapi_eval_lifecycle_compare_batch_and_job(self):
        r_schema = self.client.get("/api/eval/schema")
        self.assertEqual(r_schema.status_code, 200)
        self.assertEqual(len(r_schema.json()["taxonomy"]["grounding"]), 32)
        self.assertEqual(len(r_schema.json()["taxonomy"]["question-det"]), 32)

        proj = _sample_clean_grounding_project()
        r1 = self.client.post("/api/eval/run", json={"project_payload": proj, "task": "grounding"})
        self.assertEqual(r1.status_code, 200, r1.text)
        eid1 = r1.json()["summary"]["id"]

        # Mutated second run
        bad_proj = copy.deepcopy(proj)
        bad_proj["images"][0]["expressions"][8]["text"] = "蓝色仪表"
        r2 = self.client.post("/api/eval/run", json={"project_payload": bad_proj, "task": "grounding"})
        self.assertEqual(r2.status_code, 200)
        eid2 = r2.json()["summary"]["id"]
        self.assertTrue(r2.json()["summary"]["veto_triggered"])

        # List, Detail, HTML Dashboard, Evidence JPEG
        r_list = self.client.get("/api/eval/reports")
        self.assertEqual(len(r_list.json()["reports"]), 2)

        r_det = self.client.get(f"/api/eval/reports/{eid1}")
        self.assertEqual(r_det.status_code, 200)
        ev_list = r_det.json()["report"]["evidence"]
        self.assertGreater(len(ev_list), 0)
        r_img = self.client.get(ev_list[0]["url"])
        self.assertEqual(r_img.status_code, 200)
        self.assertEqual(r_img.headers["content-type"], "image/jpeg")

        r_html = self.client.get(f"/api/eval/reports/{eid1}/html")
        self.assertEqual(r_html.status_code, 200)
        self.assertIn("Auto-Eval Dashboard", r_html.text)

        # A/B Compare & Batch Summary
        r_cmp = self.client.post("/api/eval/compare", json={"eval_id_a": eid1, "eval_id_b": eid2})
        self.assertEqual(r_cmp.status_code, 200)
        self.assertEqual(r_cmp.json()["verdict"], "REGRESSED")

        r_bat = self.client.post("/api/eval/batch-summary", json={"eval_ids": [eid1, eid2]})
        self.assertEqual(r_bat.status_code, 200)
        self.assertEqual(r_bat.json()["unit_count"], 2)

        # Background async job endpoint
        r_job = self.client.post("/api/jobs/auto-eval", json={"project_payload": proj, "task": "grounding"})
        self.assertEqual(r_job.status_code, 200)
        self.assertEqual(r_job.json()["task"], "auto-eval")

        # Delete report
        r_del = self.client.delete(f"/api/eval/reports/{eid2}")
        self.assertEqual(r_del.status_code, 200)

    def test_real_repo_samples_are_evaluated_strictly_read_only(self):
        repo_root = Path(__file__).resolve().parents[1]
        for rel in ("test/1/out/row-0129", "test/1/out/row-0129-qdet"):
            sample_dir = repo_root / rel
            if not sample_dir.is_dir():
                continue
            before_files = sorted((str(p.relative_to(sample_dir)), p.stat().st_mtime_ns) for p in sample_dir.rglob("*") if p.is_file())
            rep = run_deterministic_evaluation(sample_dir)
            after_files = sorted((str(p.relative_to(sample_dir)), p.stat().st_mtime_ns) for p in sample_dir.rglob("*") if p.is_file())
            self.assertEqual(before_files, after_files, f"Read-only violation in {sample_dir}")
            self.assertGreater(rep.overall.score, 50.0)


if __name__ == "__main__":
    unittest.main()
