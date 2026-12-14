"""Comprehensive unit, adversarial, pipeline, and API tests for Multi-Page Question Detection."""
from __future__ import annotations

import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import main as api_main
from question_det import (
    QuestionDetConfig,
    QuestionDetectionDocument,
    QuestionDetectionHarness,
    QuestionDetPolicy,
    RegionAnnotation,
    RelationEdge,
    apply_stage2_patches,
    build_25_scenario_simulation_suite,
    build_stage1_system_prompt,
    get_question_det_schema,
    normalize_document,
    render_overview_grid_pil,
    render_question_composite_crop,
    to_studio_project,
    validate_question_document,
)
from refdet import RefDetAgent, TokenUsage


class QuestionDetSimulationAndValidatorTests(unittest.TestCase):
    def test_policy_and_region_integrity(self):
        prompt = build_stage1_system_prompt(QuestionDetPolicy(split_cloze_items=False, split_shared_materials=False))
        self.assertIn("不逐空拆分", prompt)
        self.assertIn("不额外拆出公共图文", prompt)
        self.assertNotIn("parent_local_id", prompt)
        _, doc = build_25_scenario_simulation_suite()
        first, second = doc.pages[:2]
        first.regions[0].region_id = second.regions[0].region_id
        first.regions[0].parent_bind_id = "missing"
        first.layout_type = "non_question"
        doc.relations[0].target_region_id = "invalid"
        second.image_id = first.image_id
        report = validate_question_document(normalize_document(doc))
        self.assertTrue({"INVALID_REGION_ID", "INVALID_PARENT", "INVALID_RELATION_REGION",
                         "NON_QUESTION_REGIONS", "INVALID_PAGE_SEQUENCE"}.issubset(
            {issue.code for issue in report.issues}))

    def test_cross_page_region_endpoints_and_stable_numbering(self):
        _, doc = build_25_scenario_simulation_suite()
        parts = [region for page in doc.pages for region in page.regions if region.bind_id == "bind_cp_q8"]
        first, last = parts[0], parts[-1]
        first.q_label = "Q8-42"
        doc.relations.insert(0, RelationEdge(
            relation_id="cross", type="continuation_of", source_bind_id=first.bind_id,
            target_bind_id=last.bind_id, source_region_id=first.region_id, target_region_id=last.region_id,
        ))
        normalize_document(doc)
        self.assertTrue(doc.relations[0].cross_page)
        self.assertEqual(first.q_label, f"Q8-{first.part_index}")
        self.assertEqual(normalize_document(doc.model_copy(deep=True)), doc)

    def test_repairs_do_not_reuse_existing_region_ids(self):
        _, doc = build_25_scenario_simulation_suite()
        page = doc.pages[0]
        removed = page.regions[2].region_id
        apply_stage2_patches(doc, 0, [{"op": "delete", "region_id": removed}])
        apply_stage2_patches(doc, 0, [{"op": "add", "region": {"bbox": [10, 10, 100, 100]}}])
        self.assertEqual(len({region.region_id for region in page.regions}), len(page.regions))
        self.assertFalse(any(removed in (edge.source_region_id, edge.target_region_id) for edge in doc.relations))

    def test_schema_exposes_13_categories_8_relations_7_completeness(self):
        schema = get_question_det_schema()
        self.assertEqual(schema["schema_version"], "1.0")
        self.assertEqual(len(schema["categories"]), 13)
        self.assertEqual(len(schema["relations"]), 8)
        self.assertEqual(len(schema["completeness_statuses"]), 7)
        cat_keys = {c["key"] for c in schema["categories"]}
        self.assertTrue(
            {
                "question",
                "question_stem",
                "sub_question",
                "continuation",
                "options",
                "figure",
                "table",
                "shared_stem",
                "shared_figure",
                "shared_table",
                "handwritten_answer",
                "example_question",
                "printed_solution",
            }.issubset(cat_keys)
        )

    def test_25_scenario_simulation_suite_integrity_and_rules(self):
        images, doc = build_25_scenario_simulation_suite()
        report = validate_question_document(doc)
        self.assertTrue(report.passed, msg=f"Unexpected validation issues: {report.issues}")
        self.assertEqual(report.error_count, 0)
        self.assertEqual(report.warning_count, 0)
        self.assertEqual(len(images), 6)
        self.assertEqual(report.total_pages, 6)

        # Verify dual-field semantics: q_label repeats across pages, bind_id is globally unique per entity
        entity_bind_ids = [e.bind_id for e in doc.entities]
        self.assertEqual(len(entity_bind_ids), len(set(entity_bind_ids)))
        q_labels = [e.q_label for e in doc.entities]
        self.assertGreater(q_labels.count("Q1"), 1, "q_label should allow page-reset duplicates like Q1")
        self.assertGreater(q_labels.count("Q0"), 1, "q_label should allow multiple incomplete_head Q0 across pages")

        # Verify sub-question decomposition + parent binding
        ent_map = {e.bind_id: e for e in doc.entities}
        q2 = ent_map["bind_p0_q2"]
        self.assertEqual(set(q2.sub_question_bind_ids), {"bind_p0_q2_1", "bind_p0_q2_2"})
        self.assertIn("bind_p0_hw2", q2.handwriting_bind_ids)
        self.assertEqual(ent_map["bind_p0_q2_1"].root_bind_id, "bind_p0_q2")
        self.assertEqual(ent_map["bind_p0_hw2"].root_bind_id, "bind_p0_q2")
        # Concave 6-vertex L-polygon preserved for handwriting wrapping around figure
        hw2_reg = next(r for r in doc.pages[0].regions if r.bind_id == "bind_p0_hw2")
        self.assertEqual(len(hw2_reg.polygon_norm), 6)

        # Verify worked example & printed solution separate macro boxes & relation
        e1 = ent_map["bind_p0_e1"]
        self.assertIn("bind_p0_s1", e1.solution_bind_ids)
        e1_macro = [b for b in doc.macro_boxes if b.root_bind_id == "bind_p0_e1"]
        s1_macro = [b for b in doc.macro_boxes if b.root_bind_id == "bind_p0_s1"]
        self.assertEqual(len(e1_macro), 1)
        self.assertEqual(len(s1_macro), 1)

        # Verify reference_hybrid ordering on Page 1:
        # 1) Same-column shared figure row (Q2: figure above text -> Q2-1 figure, Q2-2 text)
        q2_p1_macros = [b for b in doc.macro_boxes if b.root_bind_id == "bind_p1_q2"]
        self.assertEqual(len(q2_p1_macros), 2)
        q2_first = next(b for b in q2_p1_macros if b.part_index == 1)
        self.assertEqual(q2_first.region_ids, ["p1_r03"])  # figure above text in same col

        # 2) Cross-column detached figure (Q3: text right-top -> Q3-1, figure left-bottom -> Q3-2)
        q3_p1_macros = [b for b in doc.macro_boxes if b.root_bind_id == "bind_p1_q3"]
        self.assertEqual(len(q3_p1_macros), 2)
        q3_first = next(b for b in q3_p1_macros if b.part_index == 1)
        q3_second = next(b for b in q3_p1_macros if b.part_index == 2)
        self.assertEqual(q3_first.region_ids, ["p1_r07"])  # stem in right col
        self.assertEqual(q3_second.region_ids, ["p1_r08"])  # detached figure in left col
        self.assertEqual(q3_first.color, q3_second.color)

        # Verify 3-page spanning question Q8 shares exact color across P1, P2, P3
        q8_macros = [b for b in doc.macro_boxes if b.root_bind_id == "bind_cp_q8"]
        self.assertEqual([b.page_index for b in q8_macros], [1, 2, 3])
        self.assertEqual(len({b.color for b in q8_macros}), 1)
        self.assertIn("→P2", q8_macros[0].display_tag)
        self.assertIn("←P1", q8_macros[1].display_tag)
        self.assertIn("→P3", q8_macros[1].display_tag)
        self.assertIn("←P2", q8_macros[2].display_tag)

        # Verify cross-page shared reading stem + nested shared table + cloze test
        m2 = ent_map["bind_cp_m2"]
        self.assertTrue(m2.is_cross_page)
        self.assertEqual(m2.page_indices, [2, 3])
        self.assertEqual(set(ent_map["bind_p2_q11"].shared_material_bind_ids), {"bind_cp_m2", "bind_p2_m3"})
        self.assertEqual(ent_map["bind_p3_clz_1"].shared_material_bind_ids, ["bind_p3_cloze"])

        # Verify ALL 6 incomplete statuses are exercised and skipped page P3->P4 was NOT merged
        comp_statuses = {e.completeness for e in doc.entities}
        self.assertTrue(
            {
                "complete",
                "incomplete_head",
                "incomplete_tail",
                "incomplete_cropped",
                "incomplete_missing_ref",
                "incomplete_orphan_figure",
                "incomplete_occluded",
            }.issubset(comp_statuses)
        )
        self.assertNotEqual(ent_map["bind_p3_q14"].bind_id, ent_map["bind_p4_q0"].bind_id)
        # Non-question answer key page has 0 regions
        self.assertEqual(doc.pages[5].layout_type, "non_question")
        self.assertEqual(len(doc.pages[5].regions), 0)

        # Verify Grounding Studio Project v1 schema compatibility!
        proj = to_studio_project(doc, images, status="done")
        validated_proj = api_main.Project.model_validate(proj)
        self.assertEqual(len(validated_proj.images), 6)

        # Verify dual rendering & composite crop work cleanly
        self.assertIsNotNone(render_overview_grid_pil(images, doc, mode="macro"))
        self.assertIsNotNone(render_overview_grid_pil(images, doc, mode="fine"))
        self.assertIsNotNone(render_question_composite_crop(images, doc, "bind_p2_q11"))

    def test_adversarial_validator_catches_overlap_caption_mismatch_dangling_and_unstitched(self):
        _, doc = build_25_scenario_simulation_suite()
        # 1. Inject foreign overlap (stretch Q1 on Page 1 to swallow Q2's figure)
        doc.pages[1].regions[0].polygon_norm = [(35, 90), (480, 90), (480, 315), (35, 315)]
        # 2. Inject figure caption mismatch on Page 1 Q4 figure
        doc.pages[1].regions[5].figure_caption = "(第99题图)"
        # 3. Inject dangling relation
        doc.relations.append(
            RelationEdge(
                relation_id="rel_bad",
                type="handwriting_of",
                source_bind_id="bind_nonexistent",
                target_bind_id="bind_p0_q1",
            )
        )
        # 4. Inject unstitched cross-page boundary between Page 0 and Page 1
        tail_p0 = max(
            [r for r in doc.pages[0].regions if r.category != "handwritten_answer"],
            key=lambda r: (r.column_index, r.bbox_norm[3]),
        )
        head_p1 = min(
            [r for r in doc.pages[1].regions if r.category != "handwritten_answer"],
            key=lambda r: (r.column_index, r.bbox_norm[1]),
        )
        tail_p0.ends_incomplete = True
        head_p1.starts_mid_sentence = True

        normalize_document(doc)
        rep = validate_question_document(doc)
        codes = {i.code for i in rep.issues}
        self.assertFalse(rep.passed)
        self.assertIn("FOREIGN_OVERLAP", codes)
        self.assertIn("FIGURE_CAPTION_MISMATCH", codes)
        self.assertIn("DANGLING_RELATION", codes)
        self.assertIn("UNSTITCHED_CROSS_PAGE_BOUNDARY", codes)


class QuestionDetFiveStagePipelineTests(unittest.TestCase):
    def test_end_to_end_5_stage_pipeline_with_repair_cross_page_and_gap_guard(self):
        """Exercise full 5-stage harness with mocked VLM:
        - Stage 1 emits intentional overlap on Page 0 + unfinished tail -> Page 1 head + skipped Page 2!
        - Stage 2 repairs the overlap via patch!
        - Stage 3 merges Page 0->Page 1 continuation, links shared stem across pages, and refuses
          to merge Page 1 (p.4) -> Page 2 (p.6 skipped p.5), marking incomplete_tail & incomplete_head!
        """
        images, _ = build_25_scenario_simulation_suite()
        three_pages = [
            {"id": "t-p0", "name": "p0.jpg", "image": images[0].data_url, "width": images[0].width, "height": images[0].height},
            {"id": "t-p1", "name": "p1.jpg", "image": images[1].data_url, "width": images[1].width, "height": images[1].height},
            {"id": "t-p2", "name": "p2.jpg", "image": images[4].data_url, "width": images[4].width, "height": images[4].height},
        ]

        async def fake_call_vlm(self_h, *, system_prompt, user_text, image_urls, stage, temperature, pricing):
            usage = TokenUsage(
                stage=stage,
                model="doubao-seed-2-1-pro-260915",
                prompt_tokens=1000,
                uncached_input_tokens=500,
                cached_tokens=500,
                completion_tokens=200,
                total_tokens=1200,
                input_cost=0.0024,
                cache_hit_cost=0.0006,
                output_cost=0.0048,
                total_cost=0.0078,
            )
            if stage == "Stage1-Page0":
                payload = {
                    "printed_page_no": "3",
                    "layout_type": "double_column",
                    "section_titles": ["刷基础"],
                    "regions": [
                        {
                            "q_label": "M1",
                            "local_bind_key": "L_m1",
                            "category": "shared_stem",
                            "bbox": [40, 90, 480, 260],
                            "shared_scope_hint": "完成10~11题",
                            "first_line_snippet": "阅读材料完成10~11题",
                        },
                        {
                            "q_label": "Q10",
                            "local_bind_key": "L_q10",
                            "shared_material_keys": ["L_m1"],
                            "category": "question",
                            # Intentional overlap with Q10-next region below to trigger Stage 2 repair!
                            "bbox": [40, 280, 480, 520],
                            "printed_no": "10",
                        },
                        {
                            "q_label": "Q10-extra",
                            "local_bind_key": "L_q_other",
                            "category": "figure",
                            "bbox": [260, 400, 480, 520],
                            "printed_no": "11",
                            "figure_caption": "(第11题图)",
                        },
                        {
                            "q_label": "Q5",
                            "local_bind_key": "L_q5",
                            "category": "question_stem",
                            "bbox": [520, 740, 950, 920],
                            "printed_no": "5",
                            "ends_incomplete": True,
                            "first_line_snippet": "5. 已知动点 P...",
                            "last_line_snippet": "(1)求证...（接下页）",
                        },
                    ],
                    "relations": [],
                }
                return json.dumps(payload, ensure_ascii=False), usage

            if stage == "Stage1-Page1":
                payload = {
                    "printed_page_no": "4",
                    "layout_type": "double_column",
                    "regions": [
                        {
                            "q_label": "Q5-cont",
                            "local_bind_key": "L_q5_cont",
                            "category": "continuation",
                            "bbox": [40, 90, 480, 220],
                            "starts_mid_sentence": True,
                            "first_line_snippet": "(2)求线段 AP 的最小值。",
                        },
                        {
                            "q_label": "Q11",
                            "local_bind_key": "L_q11",
                            "category": "question",
                            "bbox": [40, 250, 480, 380],
                            "printed_no": "11",
                        },
                        {
                            "q_label": "Q14",
                            "local_bind_key": "L_q14",
                            "category": "question",
                            "bbox": [520, 760, 950, 910],
                            "printed_no": "14",
                            "ends_incomplete": True,
                            "last_line_snippet": "若函数图像经过...",
                        },
                    ],
                    "relations": [],
                }
                return json.dumps(payload, ensure_ascii=False), usage

            if stage == "Stage1-Page2":
                payload = {
                    "printed_page_no": "6",  # Skipped page 5!
                    "layout_type": "double_spread",
                    "regions": [
                        {
                            "q_label": "Q0",
                            "local_bind_key": "L_q0",
                            "category": "continuation",
                            "bbox": [30, 90, 470, 210],
                            "starts_mid_sentence": True,
                            "first_line_snippet": "...故解集为 x>3（来自缺页第5页）",
                        },
                    ],
                    "relations": [],
                }
                return json.dumps(payload, ensure_ascii=False), usage

            if stage == "Stage2-Page0-Repair1":
                # Shrink Q10 upward so it no longer swallows L_q_other!
                return json.dumps(
                    {
                        "ok": False,
                        "review_note": "收紧 Q10 底部避免重叠邻题配图",
                        "patches": [
                            {"op": "update", "region_id": "p0_r02", "bbox": [40, 280, 480, 390]},
                        ],
                    },
                    ensure_ascii=False,
                ), usage

            if stage.startswith("Stage2-"):
                return json.dumps({"ok": True, "patches": []}), usage

            if stage == "Stage3-CrossPage-0-1":
                return json.dumps(
                    {
                        "pages_continuous": True,
                        "merge_continuations": [
                            {
                                "prev_bind_id": "bind_p0_L_q5",
                                "next_bind_id": "bind_p1_L_q5_cont",
                                "relation_type": "continuation_of",
                                "reason": "印刷页码3->4连贯，(1)续接(2)",
                            }
                        ],
                        "shared_links": [],
                        "mark_incomplete": [],
                    },
                    ensure_ascii=False,
                ), usage

            if stage == "Stage3-CrossPage-1-2":
                return json.dumps(
                    {
                        "pages_continuous": False,
                        "discontinuity_reason": "印刷页码从 4 跳至 6（缺第 5 页）",
                        "merge_continuations": [],
                        "shared_links": [],
                        "mark_incomplete": [
                            {"bind_id": "bind_p1_L_q14", "completeness": "incomplete_tail", "reason": "缺第5页"},
                            {"bind_id": "bind_p2_L_q0", "completeness": "incomplete_head", "reason": "缺第5页"},
                        ],
                    },
                    ensure_ascii=False,
                ), usage

            return json.dumps({"ok": True}), usage

        events: list[dict] = []
        vlm = RefDetAgent(base_url="http://mock.local/v1", api_key="k", model="doubao-seed-2-1-pro-260915")
        harness = QuestionDetectionHarness(vlm=vlm)
        cfg = QuestionDetConfig(max_repair_turns=1, concurrency=2)

        with patch.object(QuestionDetectionHarness, "_call_vlm_json", fake_call_vlm):
            res = asyncio.run(
                harness.arun(
                    three_pages,
                    document_name="模拟3页测试",
                    config=cfg,
                    on_event=lambda evt: events.append(evt),
                )
            )

        self.assertTrue(res.validation.passed, msg=f"Issues: {res.validation.issues}")
        self.assertEqual(res.repair_count, 1)
        ent_map = {e.bind_id: e for e in res.document.entities}
        # Q5 merged across Page 0 & Page 1
        self.assertTrue(ent_map["bind_p0_L_q5"].is_cross_page)
        self.assertEqual(ent_map["bind_p0_L_q5"].page_indices, [0, 1])
        # Q11 on Page 1 auto-linked to Page 0 shared_stem M1 via scope hint "完成10~11题"
        self.assertIn("bind_p0_L_m1", ent_map["bind_p1_L_q11"].shared_material_bind_ids)
        # Skipped Page 5 guarded: Q14 & Q0 NOT merged and properly marked incomplete!
        self.assertEqual(ent_map["bind_p1_L_q14"].completeness, "incomplete_tail")
        self.assertEqual(ent_map["bind_p2_L_q0"].completeness, "incomplete_head")
        self.assertIsNotNone(res.cost)
        self.assertGreater(res.cost.total_cost, 0.0)
        event_types = {e["type"] for e in events}
        self.assertTrue({"start", "stage_start", "page_detected", "page_verified", "cross_page_checked", "result"}.issubset(event_types))
        api_main.Project.model_validate(res.studio_project)


class QuestionDetAPIEndpointTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(api_main.app)

    def test_mixed_project_round_trip_and_page_identity(self):
        images, document = build_25_scenario_simulation_suite()
        project = to_studio_project(document, images, status="done")
        self.assertEqual(project.pop("task"), "question-det")
        self.assertTrue(all(not image["elements"] and not image["expressions"] for image in project["images"]))
        project["images"][0]["expressions"].append({
            "id": "negative", "text": "不存在的目标", "category": "no_target", "elementIds": [],
        })
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {
            "GROUNDING_DATABASE": str(Path(folder) / "mixed.sqlite3"),
        }):
            self.assertEqual(self.client.put("/api/projects/question-det", json={**project, "task": "question-det"}).status_code, 422)
            self.assertEqual(self.client.put("/api/projects/grounding", json={**project, "task": "grounding"}).status_code, 422)
            self.assertEqual(self.client.put("/api/project", json=project).status_code, 200)
            saved = self.client.get("/api/project").json()
            self.assertEqual(saved["questionDocument"], project["questionDocument"])
            self.assertEqual(saved["images"][0]["expressions"], project["images"][0]["expressions"])
            project["images"][0]["width"] += 1
            self.assertEqual(self.client.put("/api/project", json=project).status_code, 422)
        page = {"id": "duplicate", "image": images[0].data_url}
        with patch.object(api_main, "_build_question_det_runtime") as runtime:
            response = self.client.post("/api/question-det/auto-label/stream", json={"pages": [page, page]})
            runtime.assert_not_called()
        self.assertEqual(response.status_code, 422)

    def test_schema_and_simulation_and_validate_endpoints(self):
        r_schema = self.client.get("/api/question-det/schema")
        self.assertEqual(r_schema.status_code, 200)
        self.assertEqual(len(r_schema.json()["categories"]), 13)

        r_sim = self.client.get("/api/question-det/simulation")
        self.assertEqual(r_sim.status_code, 200)
        body = r_sim.json()
        self.assertTrue(body["validation"]["passed"])
        self.assertEqual(body["validation"]["total_pages"], 6)
        self.assertTrue(body["overview_macro_image"].startswith("data:image/jpeg;base64,"))
        self.assertTrue(body["overview_fine_image"].startswith("data:image/jpeg;base64,"))
        api_main.Project.model_validate(body["studio_project"])

        r_val = self.client.post(
            "/api/question-det/validate",
            json={"document": body["document"], "pages": [], "render_previews": False},
        )
        self.assertEqual(r_val.status_code, 200)
        self.assertTrue(r_val.json()["validation"]["passed"])


if __name__ == "__main__":
    unittest.main()
