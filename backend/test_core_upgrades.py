"""Unit and API tests for v1.1 upgrades: sandbox isolation, upgraded grounding/qdet validators,
local AssetStore, multi-workspace / Exam-Set CRUD, and persistent background job queue.
"""
from __future__ import annotations

import base64
import io
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from core.image_io import ImageInput
from core.sandbox import run_vision_python_in_subprocess
from harness import (
    AutoLabelHarness,
    GroundedTarget,
    HarnessConfig,
    PlannedQuery,
    _AgentState,
    _render_layered_verification_sheet,
)
from main import app
from question_det import (
    PageAnnotation,
    QuestionDetectionDocument,
    RegionAnnotation,
    RelationEdge,
    analyze_page_layout_prior,
    apply_stage2_patches,
    audit_exam_page_pixels,
    normalize_document,
    sync_region_geometry,
    validate_question_document,
)


def _pil_to_data_url(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _pil_to_bytes(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


class CoreSandboxAndGroundingVerifierTests(unittest.TestCase):
    def test_sandbox_enforces_hard_timeout_without_hanging(self):
        t0 = time.perf_counter()
        with self.assertRaises(ValueError) as ctx:
            run_vision_python_in_subprocess(
                "while True:\n    pass\n",
                width=400,
                height=300,
                timeout_sec=0.8,
            )
        elapsed = time.perf_counter() - t0
        self.assertIn("超时", str(ctx.exception))
        self.assertLess(elapsed, 4.0)

    def test_sandbox_executes_geometry_cleanly(self):
        out = run_vision_python_in_subprocess(
            "result = {'polygon': ellipse_polygon(200, 150, 60, 40, 12)}",
            width=400,
            height=300,
            timeout_sec=5.0,
        )
        self.assertIn("geometry", out)
        self.assertEqual(len(out["geometry"]["polygons"][0]), 12)

    def test_grounding_verifier_catches_geometry_and_semantic_defects(self):
        im = Image.new("RGB", (1000, 800), "white")
        img_in = ImageInput(name="circuit.png", data_url=_pil_to_data_url(im), width=1000, height=800)
        state = _AgentState(img_in, ["basic_category", "part", "text", "text_ref", "spatial", "line", "no_target"])

        state.planned = {
            "q_self_x": PlannedQuery(query_id="q_self_x", query_type="basic_category", category="基础类别", query="电池"),
            "q_oob_line": PlannedQuery(query_id="q_oob_line", query_type="line", category="线", query="导线"),
            "q_hole_bad": PlannedQuery(query_id="q_hole_bad", query_type="basic_category", category="基础类别", query="圆环"),
            "q_host": PlannedQuery(query_id="q_host", query_type="basic_category", category="基础类别", query="电流表"),
            "q_part_big": PlannedQuery(query_id="q_part_big", query_type="part", category="部件级指代", query="电流表的接线柱"),
            "q_txt": PlannedQuery(query_id="q_txt", query_type="text", category="文本", query='文本"A"'),
            "q_txtref": PlannedQuery(query_id="q_txtref", query_type="text_ref", category="文本指代", query="电流表A"),
            "q_spatial_left": PlannedQuery(query_id="q_spatial_left", query_type="spatial", category="空间与方位", query="左边的开关"),
            "q_spatial_right": PlannedQuery(query_id="q_spatial_right", query_type="spatial", category="空间与方位", query="右边的开关"),
            "q_neg_conflict": PlannedQuery(query_id="q_neg_conflict", query_type="no_target", category="无目标 / 拒识", query="电流表"),
        }
        state.grounded = {
            # Bowtie self-intersecting polygon
            "q_self_x": [
                GroundedTarget(
                    label="电池",
                    geometry="region",
                    bbox=(100, 100, 300, 300),
                    polygons=[[(100, 100), (300, 300), (300, 100), (100, 300)]],
                )
            ],
            # Line vertex outside image bounds
            "q_oob_line": [
                GroundedTarget(
                    label="导线",
                    geometry="line",
                    points=[(100, 100), (1250, 100)],
                    line_kind="segment",
                )
            ],
            # Hole placed outside its exterior ring
            "q_hole_bad": [
                GroundedTarget(
                    label="圆环",
                    geometry="region",
                    bbox=(100, 400, 220, 520),
                    polygons=[[(100, 400), (220, 400), (220, 520), (100, 520)]],
                    polygon_holes=[[[(500, 500), (550, 500), (550, 550), (500, 550)]]],
                )
            ],
            # Host object and oversized part covering >=85% of host
            "q_host": [
                GroundedTarget(
                    label="电流表",
                    geometry="region",
                    bbox=(400, 200, 600, 400),
                    polygons=[[(400, 200), (600, 200), (600, 400), (400, 400)]],
                )
            ],
            "q_part_big": [
                GroundedTarget(
                    label="接线柱",
                    geometry="region",
                    bbox=(400, 200, 595, 395),
                    polygons=[[(400, 200), (595, 200), (595, 395), (400, 395)]],
                )
            ],
            # text & text_ref with identical tiny box
            "q_txt": [
                GroundedTarget(
                    label='文本"A"',
                    geometry="region",
                    bbox=(480, 250, 510, 280),
                    polygons=[[(480, 250), (510, 250), (510, 280), (480, 280)]],
                )
            ],
            "q_txtref": [
                GroundedTarget(
                    label="电流表A",
                    geometry="region",
                    bbox=(480, 250, 510, 280),
                    polygons=[[(480, 250), (510, 250), (510, 280), (480, 280)]],
                )
            ],
            # Spatial query pair inverted: "左边的开关" placed to the right of "右边的开关"
            "q_spatial_left": [
                GroundedTarget(
                    label="开关1",
                    geometry="region",
                    bbox=(820, 400, 950, 500),
                    polygons=[[(820, 400), (950, 400), (950, 500), (820, 500)]],
                )
            ],
            "q_spatial_right": [
                GroundedTarget(
                    label="开关2",
                    geometry="region",
                    bbox=(100, 400, 220, 500),
                    polygons=[[(100, 400), (220, 400), (220, 500), (100, 500)]],
                )
            ],
            # no_target contradicts existing positive query "电流表"
            "q_neg_conflict": [],
        }

        harness = AutoLabelHarness(vlm=AsyncMock())
        cfg = HarnessConfig(drop_failed=False)
        grounded_list, report = harness._verify_deterministic(state, cfg, apply_drop=False)
        codes = {i.code for i in report.issues}
        self.assertIn("SELF_INTERSECTING_POLYGON", codes)
        self.assertIn("VERTEX_OUT_OF_BOUNDS", codes)
        self.assertIn("INVALID_HOLE_GEOMETRY", codes)
        self.assertIn("PART_NOT_SMALLER_THAN_HOST", codes)
        self.assertIn("TEXT_REF_DUPLICATES_TEXT_BOX", codes)
        self.assertIn("SPATIAL_DIRECTION_INVERTED", codes)
        self.assertIn("NO_TARGET_CONTRADICTION", codes)

        # Layered verification sheet renders when >= 10 targets exist
        dense_list = grounded_list + grounded_list
        sheet_url = _render_layered_verification_sheet(img_in, dense_list)
        self.assertIsNotNone(sheet_url)
        self.assertTrue(sheet_url.startswith("data:image/jpeg;base64,"))


class QuestionDetUpgradeTests(unittest.TestCase):
    def test_layout_prior_distinguishes_single_vs_double_column(self):
        # Single-column exam page with full-width lines AND 4-column options (creates a narrow gap at x=500)
        single = Image.new("RGB", (1000, 1400), "white")
        draw = ImageDraw.Draw(single)
        for y in range(140, 1240, 60):
            if y % 180 == 0:
                # 4-column short options with gap near center
                for ox in (80, 300, 550, 770):
                    draw.rectangle([ox, y, ox + 140, y + 18], fill="black")
            else:
                # Full-width question line bridging across center
                draw.rectangle([80, y, 910, y + 18], fill="black")
        prior_single = analyze_page_layout_prior(
            ImageInput(name="single.png", data_url=_pil_to_data_url(single), width=1000, height=1400)
        )
        self.assertEqual(prior_single["suggested_layout"], "single_column")

        # True double-column exam page with clean center gutter x=470..530
        double = Image.new("RGB", (1000, 1400), "white")
        draw2 = ImageDraw.Draw(double)
        for y in range(140, 1260, 45):
            draw2.rectangle([60, y, 450, y + 18], fill="black")
            draw2.rectangle([550, y, 940, y + 18], fill="black")
        prior_double = analyze_page_layout_prior(
            ImageInput(name="double.png", data_url=_pil_to_data_url(double), width=1000, height=1400)
        )
        self.assertEqual(prior_double["suggested_layout"], "double_column")

    def test_validator_and_pixel_audit_and_stage2_patch_sync(self):
        # Build synthetic exam page with:
        # 1) Covered question Q1 (with huge empty whitespace bottom)
        # 2) Uncovered dark ink block Q2 (should trigger UNCOVERED_INK_BLOCK!)
        im = Image.new("RGB", (1000, 1200), "white")
        d = ImageDraw.Draw(im)
        # Q1 text only at y=100..220, while box extends down to y=600 (excessive whitespace)
        for y in range(110, 210, 24):
            d.rectangle([80, y, 880, y + 12], fill="black")
        # Uncovered Q2 block at y=740..940
        for y in range(750, 930, 24):
            d.rectangle([80, y, 880, y + 14], fill="black")
        img_in = ImageInput(name="exam_p0.png", data_url=_pil_to_data_url(im), width=1000, height=1200)

        r_stem = RegionAnnotation(
            region_id="p0_r01",
            page_index=0,
            q_label="Q1",
            bind_id="bind_q1",
            root_bind_id="bind_q1",
            category="question_stem",
            polygon_norm=[[70, 80], [900, 80], [900, 500], [70, 500]],
            printed_no="1",
        )
        sync_region_geometry(r_stem, 1000, 1200)
        # Overlapping sibling sub-question inside same root_bind_id
        r_sub = RegionAnnotation(
            region_id="p0_r02",
            page_index=0,
            q_label="Q1(1)",
            bind_id="bind_q1_1",
            root_bind_id="bind_q1",
            parent_bind_id="bind_q1",
            category="sub_question",
            polygon_norm=[[70, 90], [900, 90], [900, 480], [70, 480]],
        )
        sync_region_geometry(r_sub, 1000, 1200)
        # Bowtie self-intersecting region
        r_bad = RegionAnnotation(
            region_id="p0_r03",
            page_index=0,
            q_label="Q3",
            bind_id="bind_q3",
            root_bind_id="bind_q3",
            category="question",
            polygon_norm=[[100, 520], [300, 620], [300, 520], [100, 620]],
        )
        sync_region_geometry(r_bad, 1000, 1200)

        page0 = PageAnnotation(
            page_index=0,
            image_id="p0",
            image_name="exam_p0.png",
            width=1000,
            height=1200,
            printed_page_no="1",
            layout_type="single_column",
            regions=[r_stem, r_sub, r_bad],
        )
        # Page 1 has a printed page gap (1 -> 3) AND empty question page
        page1 = PageAnnotation(
            page_index=1,
            image_id="p1",
            image_name="exam_p1.png",
            width=1000,
            height=1200,
            printed_page_no="3",
            layout_type="single_column",
            regions=[],
        )
        doc = QuestionDetectionDocument(
            document_id="doc_audit",
            document_name="测试卷",
            pages=[page0, page1],
            relations=[
                RelationEdge(
                    relation_id="rel_01",
                    type="sub_question_of",
                    source_bind_id="bind_q1_1",
                    target_bind_id="bind_q1",
                )
            ],
        )
        normalize_document(doc)
        report = validate_question_document(doc, images=[img_in, img_in])
        codes = {i.code for i in report.issues}
        self.assertIn("SELF_INTERSECTING_POLYGON", codes)
        self.assertIn("SUB_QUESTION_OVERLAP", codes)
        self.assertIn("EMPTY_QUESTION_PAGE", codes)
        self.assertIn("UNCOVERED_INK_BLOCK", codes)
        self.assertIn("EXCESSIVE_WHITESPACE_BOX", codes)

        # Verify pixel audit emits normalized bbox_norm for uncovered ink
        uncovered = [i for i in audit_exam_page_pixels(img_in, page0) if i.code == "UNCOVERED_INK_BLOCK"]
        self.assertTrue(len(uncovered) >= 1)
        self.assertIsNotNone(uncovered[0].bbox_norm)

        # Test Stage 2 patches sync: rebind updates relations + add emits relation + add/delete_relation
        applied = apply_stage2_patches(
            doc,
            0,
            [
                {"op": "rebind", "region_id": "p0_r01", "bind_id": "bind_q1_new"},
                {
                    "op": "add",
                    "region": {
                        "q_label": "H1",
                        "bind_id": "bind_hw1",
                        "parent_bind_id": "bind_q1_new",
                        "category": "handwritten_answer",
                        "bbox": [100, 300, 400, 400],
                    },
                },
                {
                    "op": "add_relation",
                    "type": "figure_of",
                    "source_bind_id": "bind_q3",
                    "target_bind_id": "bind_q1_new",
                },
            ],
        )
        self.assertEqual(applied, 3)
        self.assertTrue(
            any(r.type == "sub_question_of" and r.target_bind_id == "bind_q1_new" for r in doc.relations)
        )
        self.assertTrue(
            any(r.type == "handwriting_of" and r.source_bind_id == "bind_hw1" and r.target_bind_id == "bind_q1_new" for r in doc.relations)
        )
        self.assertTrue(
            any(r.type == "figure_of" and r.source_bind_id == "bind_q3" for r in doc.relations)
        )


class StorageWorkspacesAndJobsAPITests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory(prefix="grounding-v11-")
        self.addCleanup(self.tmpdir.cleanup)
        self.db_path = Path(self.tmpdir.name) / "studio.sqlite3"
        self.assets_dir = Path(self.tmpdir.name) / "assets"
        self.env_patch = patch.dict(
            os.environ,
            {
                "GROUNDING_DATABASE": str(self.db_path),
                "GROUNDING_ASSETS_DIR": str(self.assets_dir),
            },
        )
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)
        self.client = TestClient(app)

    def test_asset_upload_dedup_thumbnail_and_delete(self):
        im = Image.new("RGB", (640, 480), (40, 120, 200))
        raw = _pil_to_bytes(im)

        r1 = self.client.post(
            "/api/assets",
            content=raw,
            headers={"Content-Type": "image/png", "X-File-Name": "page_01.png"},
        )
        self.assertEqual(r1.status_code, 200, r1.text)
        a1 = r1.json()["asset"]
        self.assertEqual((a1["width"], a1["height"]), (640, 480))
        self.assertTrue(a1["url"].startswith("/api/assets/ast_"))

        # Uploading identical bytes deduplicates to the exact same asset ID
        r2 = self.client.post(
            "/api/assets",
            content=raw,
            headers={"Content-Type": "image/png", "X-File-Name": "dup.png"},
        )
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r2.json()["asset"]["id"], a1["id"])

        # Fetch original & thumbnail
        got = self.client.get(a1["url"])
        self.assertEqual(got.status_code, 200)
        self.assertEqual(got.headers["content-type"], "image/png")

        thumb = self.client.get(a1["thumb_url"])
        self.assertEqual(thumb.status_code, 200)
        self.assertEqual(thumb.headers["content-type"], "image/jpeg")

        # Delete
        d = self.client.delete(a1["url"])
        self.assertEqual(d.status_code, 200)
        self.assertEqual(self.client.get(a1["url"]).status_code, 404)

    def test_multi_workspace_exam_set_crud_and_base64_offloading(self):
        im = Image.new("RGB", (800, 1000), "white")
        data_url = _pil_to_data_url(im)

        # Create Exam Set 1 with inline Base64 page — backend must offload to /api/assets/*
        create_res = self.client.post(
            "/api/workspaces",
            json={
                "task": "question-det",
                "name": "七下数学期中卷",
                "project": {
                    "version": 1,
                    "task": "question-det",
                    "name": "七下数学期中卷",
                    "images": [
                        {
                            "id": "p1",
                            "name": "page_01.png",
                            "src": data_url,
                            "width": 800,
                            "height": 1000,
                            "status": "pending",
                            "elements": [],
                            "expressions": [],
                        }
                    ],
                },
            },
        )
        self.assertEqual(create_res.status_code, 200, create_res.text)
        ws1 = create_res.json()
        self.assertEqual(ws1["version"], 1)
        offloaded_src = ws1["project"]["images"][0]["src"]
        self.assertTrue(offloaded_src.startswith("/api/assets/ast_"))

        # Create Exam Set 2 (empty)
        ws2 = self.client.post(
            "/api/workspaces",
            json={"task": "question-det", "name": "八上物理月考卷"},
        ).json()
        self.assertEqual(ws2["summary"]["item_count"], 0)

        # Create a Grounding workspace — must NOT appear in question-det list
        self.client.post("/api/workspaces", json={"task": "grounding", "name": "电路精标项目"})

        qdet_list = self.client.get("/api/workspaces?task=question-det").json()["workspaces"]
        self.assertEqual(len(qdet_list), 2)
        grounding_list = self.client.get("/api/workspaces?task=grounding").json()["workspaces"]
        self.assertEqual(len(grounding_list), 1)

        # Update Exam Set 1 bumps version
        proj1 = ws1["project"]
        proj1["name"] = "七下数学期中卷（已订正）"
        upd = self.client.put(f"/api/workspaces/{ws1['id']}", json=proj1)
        self.assertEqual(upd.status_code, 200, upd.text)
        self.assertEqual(upd.json()["version"], 2)

        # Validate endpoint accepts /api/assets/... directly!
        val_res = self.client.post(
            "/api/question-det/validate",
            json={
                "document": {
                    "document_id": "d1",
                    "document_name": "七下数学期中卷",
                    "pages": [
                        {
                            "page_index": 0,
                            "image_id": "p1",
                            "image_name": "page_01.png",
                            "width": 800,
                            "height": 1000,
                            "layout_type": "non_question",
                            "regions": [],
                        }
                    ],
                },
                "pages": [
                    {
                        "id": "p1",
                        "name": "page_01.png",
                        "image": offloaded_src,
                        "image_width": 800,
                        "image_height": 1000,
                    }
                ],
                "enable_pixel_audit": True,
            },
        )
        self.assertEqual(val_res.status_code, 200, val_res.text)
        self.assertTrue(val_res.json()["validation"]["passed"])

        # Delete Exam Set 2
        self.assertEqual(self.client.delete(f"/api/workspaces/{ws2['id']}").status_code, 200)
        self.assertEqual(len(self.client.get("/api/workspaces?task=question-det").json()["workspaces"]), 1)

    def test_background_job_queue_lifecycle(self):
        im = Image.new("RGB", (600, 800), "white")
        asset = self.client.post(
            "/api/assets",
            content=_pil_to_bytes(im),
            headers={"Content-Type": "image/png", "X-File-Name": "p0.png"},
        ).json()["asset"]

        fake_stage1 = {
            "printed_page_no": "1",
            "layout_type": "single_column",
            "regions": [
                {
                    "q_label": "Q1",
                    "bind_id": "bind_p0_q1",
                    "category": "question",
                    "bbox": [50, 100, 900, 300],
                    "printed_no": "1",
                }
            ],
        }
        fake_usage = {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}

        async def mock_call(self_h, *, system_prompt, user_text, image_urls, stage, temperature, pricing):
            from refdet import compute_token_usage

            return json.dumps(fake_stage1, ensure_ascii=False), compute_token_usage(
                fake_usage, pricing, stage=stage, model="test-vlm"
            )

        with patch("question_det.QuestionDetectionHarness._call_vlm_json", new=mock_call):
            create = self.client.post(
                "/api/jobs/question-det",
                json={
                    "document_name": "后台测试卷",
                    "pages": [{"id": "p0", "name": "p0.png", "image": asset["url"]}],
                    "max_repair_turns": 0,
                    "base_url": "http://mock-vlm/v1",
                    "api_key": "sk-test",
                    "model": "test-vlm",
                },
            )
            self.assertEqual(create.status_code, 200, create.text)
            job_id = create.json()["id"]

            # Wait briefly for in-process mocked job to finish
            detail = None
            for _ in range(40):
                resp = self.client.get(f"/api/jobs/{job_id}")
                self.assertEqual(resp.status_code, 200)
                detail = resp.json()
                if detail["status"] in ("completed", "failed"):
                    break
                time.sleep(0.05)

            self.assertIsNotNone(detail)
            self.assertEqual(detail["status"], "completed", detail.get("error"))
            self.assertEqual(len(detail["result"]["document"]["pages"][0]["regions"]), 1)

            # Stream NDJSON replays snapshot + completion cleanly
            stream = self.client.get(f"/api/jobs/{job_id}/stream")
            self.assertEqual(stream.status_code, 200)
            lines = [json.loads(line) for line in stream.text.splitlines() if line.strip()]
            self.assertTrue(any(ev.get("type") == "job_snapshot" for ev in lines))
            self.assertTrue(any(ev.get("type") == "job_completed" for ev in lines))

            # List & delete job
            jobs_list = self.client.get("/api/jobs?task=question-det").json()["jobs"]
            self.assertTrue(any(j["id"] == job_id for j in jobs_list))
            self.assertEqual(self.client.delete(f"/api/jobs/{job_id}").status_code, 200)


if __name__ == "__main__":
    unittest.main()
