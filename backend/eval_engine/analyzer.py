"""Root-Cause Diagnosis, Pareto Taxonomy Analysis, Multi-Level Slices, FixPlan Compiler, A/B Diff & Batch Aggregation."""
from __future__ import annotations

import math
import statistics
from datetime import datetime, timezone
from typing import Any

from .adapters import NormalizedEvalTarget
from .schemas import (
    ABDiffReport,
    BatchEvalSummary,
    DimensionScore,
    EvalDefect,
    EvalMode,
    EvalProfile,
    EvalReport,
    EvidenceRecord,
    FixAction,
    FixPlan,
    HierarchicalMetrics,
    ItemVerdict,
    MissedFinding,
    OverallAssessment,
    SelfAuditCalibration,
)
from .taxonomy import (
    ROOT_CAUSE_SPECS,
    SEVERITY_ORDER,
    TAXONOMY_BY_CODE,
    EvalTask,
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _refine_root_causes(
    defects: list[EvalDefect],
    target: NormalizedEvalTarget,
    calibration: SelfAuditCalibration,
) -> None:
    """Enrich root-cause attribution using trace tool usage and original self-audit claims."""
    tool_counts = (target.trace_meta.get("tool_counts") or {}) if isinstance(target.trace_meta, dict) else {}
    used_zoom = any(tool_counts.get(k, 0) > 0 for k in ("crop_zoom", "inspect_page", "inspect_region", "run_python"))
    for d in defects:
        if d.source == "l2_visual" and calibration.original_claimed_pass and d.severity in ("S0", "S1"):
            # If original annotator visually confirmed pass despite severe visible defect, attribute self-check failure when appropriate
            if d.code in ("G-PRO-01", "Q-PRO-01"):
                d.root_cause = "RC-SELF-CHECK"
        elif d.code in ("Q-GEO-01", "Q-GEO-02", "G-BND-01", "G-BND-03") and tool_counts and not used_zoom:
            d.root_cause = "RC-TOOL-ROUTE"


def build_error_analysis(
    defects: list[EvalDefect],
    target: NormalizedEvalTarget,
    calibration: SelfAuditCalibration,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute Pareto defect taxonomy breakdown, 6-class root-cause attribution, and system recommendations."""
    _refine_root_causes(defects, target, calibration)

    # 1. Pareto by defect code
    code_stats: dict[str, dict[str, Any]] = {}
    for d in defects:
        spec = TAXONOMY_BY_CODE.get(d.code)
        bucket = code_stats.setdefault(
            d.code,
            {
                "code": d.code,
                "name": spec.name if spec else d.code,
                "group": spec.group_label if spec else "其他",
                "count": 0,
                "s0": 0,
                "s1": 0,
                "s2": 0,
                "s3": 0,
                "weighted_impact": 0.0,
                "sample_messages": [],
            },
        )
        bucket["count"] += 1
        bucket[d.severity.lower()] += 1
        bucket["weighted_impact"] += {"S0": 12.0, "S1": 4.0, "S2": 1.0, "S3": 0.3}[d.severity]
        if len(bucket["sample_messages"]) < 3:
            bucket["sample_messages"].append(d.message)

    pareto = sorted(code_stats.values(), key=lambda x: (-x["weighted_impact"], -x["count"]))
    total_impact = sum(x["weighted_impact"] for x in pareto) or 1.0
    cum = 0.0
    for item in pareto:
        item["share"] = round(item["weighted_impact"] / total_impact, 3)
        cum += item["share"]
        item["cumulative_share"] = round(min(1.0, cum), 3)
        item["weighted_impact"] = round(item["weighted_impact"], 1)

    # 2. Root-cause breakdown
    rc_stats: dict[str, dict[str, Any]] = {}
    for d in defects:
        info = ROOT_CAUSE_SPECS.get(d.root_cause, {"label": d.root_cause, "system_action": ""})
        b = rc_stats.setdefault(
            d.root_cause,
            {
                "code": d.root_cause,
                "label": info["label"],
                "count": 0,
                "s0_s1_count": 0,
                "defect_codes": set(),
                "system_action": info.get("system_action", ""),
            },
        )
        b["count"] += 1
        if d.severity in ("S0", "S1"):
            b["s0_s1_count"] += 1
        b["defect_codes"].add(d.code)

    rc_list = sorted(
        (
            {
                "code": v["code"],
                "label": v["label"],
                "count": v["count"],
                "s0_s1_count": v["s0_s1_count"],
                "share": round(v["count"] / max(1, len(defects)), 3),
                "defect_codes": sorted(v["defect_codes"]),
                "system_action": v["system_action"],
            }
            for v in rc_stats.values()
        ),
        key=lambda x: (-x["s0_s1_count"], -x["count"]),
    )

    # 3. System-level engineering recommendations
    recs: list[dict[str, Any]] = []
    for rc in rc_list[:4]:
        recs.append(
            {
                "root_cause": rc["code"],
                "title": f"针对「{rc['label']}」({rc['count']} 处缺陷，含 {rc['s0_s1_count']} 处 S0/S1)",
                "action": rc["system_action"],
                "related_codes": rc["defect_codes"],
            }
        )
    if calibration.false_confidence_count > 0:
        recs.append(
            {
                "root_cause": "RC-SELF-CHECK",
                "title": f"原标注自检存在 {calibration.false_confidence_count} 处伪确认漏网问题",
                "action": "建议在交付流水线中强制接入 $auto-eval 独立质检闸门，并将本次 L2 新发现盲区沉淀为 L1 确定性探针。",
                "related_codes": calibration.validator_blindspots[:5],
            }
        )

    analysis = {
        "total_defects": len(defects),
        "pareto_taxonomy": pareto,
        "root_cause_breakdown": rc_list,
        "by_source": {
            src: sum(1 for d in defects if d.source == src)
            for src in ("l1_probe", "l2_visual", "gt_diff", "oracle", "process")
        },
        "self_audit_calibration": calibration.model_dump(),
    }
    return analysis, recs


def build_slices(hierarchical: HierarchicalMetrics) -> dict[str, Any]:
    """Assemble multi-dimensional slice diagnostics per task."""
    if hierarchical.task == "grounding":
        proj = hierarchical.project
        return {
            "levels": hierarchical.levels,
            "by_category": proj.category_breakdown if proj else {},
            "by_size_bucket": proj.size_bucket_breakdown if proj else {},
            "by_tool_route": proj.tool_route_breakdown if proj else {},
            "by_granularity": {
                "macro_elements": sum(1 for e in hierarchical.elements if not e.is_nested_child),
                "nested_child_elements": sum(1 for e in hierarchical.elements if e.is_nested_child),
                "macro_mean_score": round(
                    sum(e.object_score for e in hierarchical.elements if not e.is_nested_child)
                    / max(1, sum(1 for e in hierarchical.elements if not e.is_nested_child)),
                    1,
                )
                if hierarchical.elements
                else 100.0,
                "nested_mean_score": round(
                    sum(e.object_score for e in hierarchical.elements if e.is_nested_child)
                    / max(1, sum(1 for e in hierarchical.elements if e.is_nested_child)),
                    1,
                )
                if any(e.is_nested_child for e in hierarchical.elements)
                else None,
            },
            "by_image": [
                {
                    "image_id": im.image_id,
                    "file_name": im.file_name,
                    "score": im.image_score,
                    "grade": im.grade,
                    "elements": im.element_count,
                    "queries": im.query_count,
                    "severity_counts": im.severity_counts,
                }
                for im in hierarchical.images
            ],
        }
    else:
        eset = hierarchical.exam_set
        return {
            "levels": hierarchical.levels,
            "by_category": eset.category_breakdown if eset else {},
            "by_layout": eset.layout_breakdown if eset else {},
            "by_relation_type": hierarchical.relations.by_type if hierarchical.relations else {},
            "by_completeness": {
                comp: sum(1 for e in hierarchical.entities if e.completeness == comp)
                for comp in sorted({e.completeness for e in hierarchical.entities})
            },
            "by_page": [
                {
                    "page_index": p.page_index,
                    "image_name": p.image_name,
                    "printed_page_no": p.printed_page_no,
                    "layout_type": p.layout_type,
                    "regions": p.region_count,
                    "score": p.page_score,
                    "grade": p.grade,
                    "ink_recall": p.page_ink_recall_ratio,
                    "uncovered_blocks": p.uncovered_ink_block_count,
                    "severity_counts": p.severity_counts,
                }
                for p in hierarchical.pages
            ],
        }


def _suggested_tool_for_defect(task: EvalTask, code: str) -> str:
    if task == "grounding":
        if code in ("G-COV-04",):
            return "save_description"
        if code in ("G-COV-01", "G-COV-02", "G-COV-03", "G-CAT-02", "G-CAT-04", "G-REL-03"):
            return "plan_queries"
        if code in ("G-BND-01", "G-BND-02", "G-BND-03", "G-BND-04", "G-BND-05"):
            return "run_python / extract_region / refine_mask"
        if code == "G-PRO-01":
            return "render_and_verify -> confirm_visual_review -> export"
        return "upsert_annotation"
    else:
        if code in ("Q-XPG-01", "Q-XPG-02", "Q-XPG-03"):
            return "render_boundary_strip -> link_cross_page"
        if code in ("Q-REL-01", "Q-REL-02", "Q-REL-03", "Q-REL-04", "Q-REL-05"):
            return "upsert_relations"
        if code in ("Q-EXC-04", "Q-PRO-01"):
            return "set_page_meta"
        return "crop_zoom -> upsert_page_regions"


def compile_fix_plan(
    eval_id: str,
    target: NormalizedEvalTarget,
    overall: OverallAssessment,
    defects: list[EvalDefect],
    evidence: list[EvidenceRecord],
) -> FixPlan:
    """Compile actionable, prioritized repair actions for the source labeling agent (read-only)."""
    ev_by_id = {e.evidence_id: e.rel_path for e in evidence}
    # Sort defects by severity (S0 -> S1 -> S2 -> S3)
    actionable = [d for d in defects if d.severity in ("S0", "S1", "S2")]
    actionable.sort(key=lambda d: (-SEVERITY_ORDER[d.severity], d.code))

    actions: list[FixAction] = []
    for idx, d in enumerate(actionable, 1):
        spec = TAXONOMY_BY_CODE.get(d.code)
        prio = "P0" if d.severity == "S0" else ("P1" if d.severity == "S1" else "P2")
        tref: dict[str, Any] = {}
        if d.image_id:
            tref["image_id"] = d.image_id
        if d.page_index is not None:
            tref["page_index"] = d.page_index
        if d.query_id:
            tref["query_id"] = d.query_id
        if d.region_id:
            tref["region_id"] = d.region_id
        if d.bind_id:
            tref["bind_id"] = d.bind_id
        if d.item_id and d.item_id not in tref.values():
            tref["item_id"] = d.item_id
        if d.bbox_norm:
            tref["bbox_norm"] = d.bbox_norm

        ev_imgs = [ev_by_id[eid] for eid in d.evidence_ids if eid in ev_by_id]
        actions.append(
            FixAction(
                action_id=f"fix_{idx:03d}",
                priority=prio,  # type: ignore[arg-type]
                severity=d.severity,
                defect_code=d.code,
                operation=spec.suggested_operation if spec else "manual_fix",
                suggested_tool=_suggested_tool_for_defect(target.task, d.code),
                target_ref=tref,
                instruction=d.message,
                evidence_images=ev_imgs,
                acceptance_criteria=f"修复后消除 {d.code} ({spec.name if spec else d.code}) 告警并通过重渲复核",
            )
        )

    return FixPlan(
        eval_id=eval_id,
        target_task=target.task,
        target_source=target.source_path,
        gate_decision=overall.gate_decision,
        total_actions=len(actions),
        s0_actions=sum(1 for a in actions if a.severity == "S0"),
        s1_actions=sum(1 for a in actions if a.severity == "S1"),
        actions=actions,
    )


def build_eval_report(
    *,
    eval_id: str,
    target: NormalizedEvalTarget,
    eval_mode: EvalMode,
    profile: EvalProfile,
    evaluator: dict[str, Any],
    overall: OverallAssessment,
    dimensions: list[DimensionScore],
    hierarchical: HierarchicalMetrics,
    defects: list[EvalDefect],
    missed_findings: list[MissedFinding],
    verdicts: list[ItemVerdict],
    evidence: list[EvidenceRecord],
    calibration: SelfAuditCalibration,
    gt_benchmark: dict[str, Any] | None = None,
    executive_summary: str = "",
    extra_recommendations: list[dict[str, Any]] | None = None,
) -> EvalReport:
    error_analysis, recs = build_error_analysis(defects, target, calibration)
    if extra_recommendations:
        recs.extend(extra_recommendations)
    slices = build_slices(hierarchical)
    fix_plan = compile_fix_plan(eval_id, target, overall, defects, evidence)

    total_items = len(hierarchical.queries) if target.task == "grounding" else len(hierarchical.regions)
    audited_ids = {v.item_id for v in verdicts}
    cov_rate = round(len(audited_ids) / max(1, total_items), 3) if total_items else 1.0

    if not executive_summary:
        s = overall.severity_counts
        executive_summary = (
            f"对「{target.name}」({target.task}) 完成 {eval_mode} 评估：综合得分 {overall.score}/100，"
            f"评级 {overall.grade}，门禁结论 {overall.gate_decision}。"
            f"共发现缺陷 {len(defects)} 处（S0={s['S0']}, S1={s['S1']}, S2={s['S2']}, S3={s['S3']}），"
            f"漏检登记 {len(missed_findings)} 项。"
            + (f"触发 S0 硬红线否决：{overall.veto_reasons[0]}" if overall.veto_triggered and overall.veto_reasons else "")
        )

    return EvalReport(
        eval_id=eval_id,
        task=target.task,
        eval_mode=eval_mode,
        profile=profile,
        evaluated_at=_now_iso(),
        evaluator=evaluator,
        target_info={
            "name": target.name,
            "source_path": target.source_path,
            "source_type": target.source_type,
            "items_total": total_items,
            "items_visually_audited": len(audited_ids),
            "visual_coverage_rate": cov_rate,
            "hierarchical_levels": hierarchical.levels,
            "trace_meta": target.trace_meta,
        },
        overall=overall,
        dimensions=dimensions,
        hierarchical_metrics=hierarchical,
        gt_benchmark=gt_benchmark,
        slices=slices,
        error_analysis=error_analysis,
        self_audit_calibration=calibration,
        defects=defects,
        missed_findings=missed_findings,
        item_verdicts=verdicts,
        evidence=evidence,
        executive_summary=executive_summary,
        system_recommendations=recs,
        fix_plan=fix_plan,
    )


# ---------------------------------------------------------------------------
# Mode C: A/B Regression Comparison & L5 Batch-Level Aggregation
# ---------------------------------------------------------------------------


def compare_eval_reports(
    report_a: EvalReport,
    report_b: EvalReport,
    *,
    label_a: str = "Baseline (A)",
    label_b: str = "Candidate (B)",
) -> ABDiffReport:
    if report_a.task != report_b.task:
        raise ValueError(f"无法跨任务对比：{report_a.task} vs {report_b.task}")

    delta = round(report_b.overall.score - report_a.overall.score, 2)
    dim_a = {d.key: d for d in report_a.dimensions}
    dim_b = {d.key: d for d in report_b.dimensions}
    dim_deltas: list[dict[str, Any]] = []
    for k, da in dim_a.items():
        db = dim_b.get(k)
        if not db:
            continue
        dim_deltas.append(
            {
                "key": k,
                "label": da.label,
                "score_a": da.score,
                "score_b": db.score,
                "delta": round(db.score - da.score, 2),
            }
        )

    sev_deltas = {
        sv: report_b.overall.severity_counts.get(sv, 0) - report_a.overall.severity_counts.get(sv, 0)
        for sv in ("S0", "S1", "S2", "S3")
    }

    # Defect code count migration
    cnt_a: dict[str, int] = {}
    cnt_b: dict[str, int] = {}
    for d in report_a.defects:
        cnt_a[d.code] = cnt_a.get(d.code, 0) + 1
    for d in report_b.defects:
        cnt_b[d.code] = cnt_b.get(d.code, 0) + 1
    migrations = []
    for code in sorted(set(cnt_a.keys()) | set(cnt_b.keys())):
        a_c, b_c = cnt_a.get(code, 0), cnt_b.get(code, 0)
        if a_c != b_c:
            spec = TAXONOMY_BY_CODE.get(code)
            migrations.append(
                {
                    "code": code,
                    "name": spec.name if spec else code,
                    "count_a": a_c,
                    "count_b": b_c,
                    "delta": b_c - a_c,
                }
            )
    migrations.sort(key=lambda x: x["delta"])

    # Per-item (query or region/page) improved vs regressed
    improved: list[dict[str, Any]] = []
    regressed: list[dict[str, Any]] = []
    hier_deltas: dict[str, Any] = {}
    if report_a.task == "grounding":
        qa = {q.query_id: q.query_score for q in report_a.hierarchical_metrics.queries}
        qb = {q.query_id: q.query_score for q in report_b.hierarchical_metrics.queries}
        for qid in set(qa.keys()) & set(qb.keys()):
            d_sc = round(qb[qid] - qa[qid], 1)
            if d_sc >= 5.0:
                improved.append({"item_id": qid, "score_a": qa[qid], "score_b": qb[qid], "delta": d_sc})
            elif d_sc <= -5.0:
                regressed.append({"item_id": qid, "score_a": qa[qid], "score_b": qb[qid], "delta": d_sc})
        if report_a.hierarchical_metrics.project and report_b.hierarchical_metrics.project:
            hier_deltas["project_mean_score_delta"] = round(
                report_b.hierarchical_metrics.project.mean_image_score - report_a.hierarchical_metrics.project.mean_image_score, 2
            )
    else:
        pa = {p.page_index: p.page_score for p in report_a.hierarchical_metrics.pages}
        pb = {p.page_index: p.page_score for p in report_b.hierarchical_metrics.pages}
        for pi in set(pa.keys()) & set(pb.keys()):
            d_sc = round(pb[pi] - pa[pi], 1)
            if d_sc >= 3.0:
                improved.append({"item_id": f"page_{pi}", "score_a": pa[pi], "score_b": pb[pi], "delta": d_sc})
            elif d_sc <= -3.0:
                regressed.append({"item_id": f"page_{pi}", "score_a": pa[pi], "score_b": pb[pi], "delta": d_sc})
        if report_a.hierarchical_metrics.exam_set and report_b.hierarchical_metrics.exam_set:
            hier_deltas["page_min_score_delta"] = round(
                report_b.hierarchical_metrics.exam_set.page_score_min - report_a.hierarchical_metrics.exam_set.page_score_min, 2
            )

    improved.sort(key=lambda x: -x["delta"])
    regressed.sort(key=lambda x: x["delta"])

    if sev_deltas["S0"] > 0 or delta <= -2.0:
        verdict = "REGRESSED"
    elif sev_deltas["S0"] < 0 or (delta >= 2.0 and not regressed):
        verdict = "IMPROVED"
    elif delta >= 2.0 and regressed:
        verdict = "MIXED"
    else:
        verdict = "NEUTRAL"

    summary = (
        f"{label_b} vs {label_a}: 总分 {report_a.overall.score} → {report_b.overall.score} (Δ={delta:+.2f}), "
        f"等级 {report_a.overall.grade} → {report_b.overall.grade}, "
        f"S0 变化 {sev_deltas['S0']:+d}, S1 变化 {sev_deltas['S1']:+d}，综合判定：{verdict}。"
    )
    return ABDiffReport(
        task=report_a.task,
        label_a=label_a,
        label_b=label_b,
        eval_id_a=report_a.eval_id,
        eval_id_b=report_b.eval_id,
        score_a=report_a.overall.score,
        score_b=report_b.overall.score,
        score_delta=delta,
        grade_a=report_a.overall.grade,
        grade_b=report_b.overall.grade,
        gate_a=report_a.overall.gate_decision,
        gate_b=report_b.overall.gate_decision,
        verdict=verdict,  # type: ignore[arg-type]
        dimension_deltas=dim_deltas,
        hierarchical_deltas=hier_deltas,
        severity_deltas=sev_deltas,
        defect_code_migration=migrations,
        improved_items=improved[:20],
        regressed_items=regressed[:20],
        summary=summary,
    )


def aggregate_batch_reports(reports: list[EvalReport]) -> BatchEvalSummary:
    """Aggregate multiple EvalReports into L5 Batch / Dataset-of-Sets Summary."""
    if not reports:
        raise ValueError("批量汇总至少需要 1 份评估报告")
    task = reports[0].task
    scores = [r.overall.score for r in reports]
    sorted_s = sorted(scores)
    p10 = sorted_s[max(0, int(math.floor(len(sorted_s) * 0.1)))]

    grade_dist = {"S": 0, "A": 0, "B": 0, "C": 0, "D": 0}
    pass_cnt = 0
    veto_cnt = 0
    total_pi = 0
    total_obj = 0
    dim_buckets: dict[str, list[float]] = {}
    all_defects: list[EvalDefect] = []
    units: list[dict[str, Any]] = []

    for r in reports:
        grade_dist[r.overall.grade] += 1
        if r.overall.gate_decision == "PASS":
            pass_cnt += 1
        if r.overall.veto_triggered:
            veto_cnt += 1
        if r.task == "grounding":
            total_pi += len(r.hierarchical_metrics.images)
            total_obj += len(r.hierarchical_metrics.elements)
        else:
            total_pi += len(r.hierarchical_metrics.pages)
            total_obj += len(r.hierarchical_metrics.regions)
        for d in r.dimensions:
            dim_buckets.setdefault(d.key, []).append(d.score)
        all_defects.extend(r.defects)
        units.append(
            {
                "eval_id": r.eval_id,
                "name": r.target_info.get("name", r.eval_id),
                "score": r.overall.score,
                "grade": r.overall.grade,
                "gate_decision": r.overall.gate_decision,
                "veto_triggered": r.overall.veto_triggered,
                "severity_counts": r.overall.severity_counts,
            }
        )

    # Global Pareto & root-cause across batch
    dummy_target = NormalizedEvalTarget(task=task, source_path="batch", source_type="batch", name="batch")
    err_an, _ = build_error_analysis(all_defects, dummy_target, SelfAuditCalibration())

    return BatchEvalSummary(
        task=task,
        generated_at=_now_iso(),
        unit_count=len(reports),
        total_pages_or_images=total_pi,
        total_objects=total_obj,
        pass_count=pass_cnt,
        pass_rate=round(pass_cnt / len(reports), 4),
        veto_count=veto_cnt,
        mean_score=round(sum(scores) / len(scores), 1),
        median_score=round(statistics.median(scores), 1),
        min_score=round(min(scores), 1),
        p10_score=round(p10, 1),
        grade_distribution=grade_dist,
        dimension_means={k: round(sum(v) / len(v), 1) for k, v in dim_buckets.items()},
        pareto_taxonomy=err_an["pareto_taxonomy"],
        root_cause_breakdown=err_an["root_cause_breakdown"],
        units=units,
    )
