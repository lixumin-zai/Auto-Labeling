"""Hierarchical Bottom-Up Scoring, Quality Gate, Hard Veto, Wilson 95% CI, and Self-Audit Calibration."""
from __future__ import annotations

import math
import statistics
from typing import Any

from .adapters import BlindAuditVault, NormalizedEvalTarget
from .schemas import (
    DimensionScore,
    EvalDefect,
    EvalMode,
    GateDecision,
    Grade,
    HierarchicalMetrics,
    ItemVerdict,
    MissedFinding,
    OverallAssessment,
    SelfAuditCalibration,
)
from .taxonomy import (
    DIMENSIONS_BY_TASK,
    EvalTask,
    SEVERITY_ORDER,
    SEVERITY_PENALTIES,
    TAXONOMY_BY_CODE,
    Severity,
)


def wilson_95_ci(successes: int, total: int) -> list[float] | None:
    """Compute Wilson score 95% confidence interval for a binomial proportion."""
    if total <= 0:
        return None
    z = 1.96
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def grade_and_gate(
    score: float,
    severity_counts: dict[str, int],
    veto_reasons: list[str],
) -> tuple[Grade, GateDecision]:
    s0 = severity_counts.get("S0", 0)
    s1 = severity_counts.get("S1", 0)
    s2 = severity_counts.get("S2", 0)

    if veto_reasons or s0 >= 1:
        if score < 50.0 or s0 >= 3:
            return "D", "REJECT"
        return "C", "REWORK"

    if score >= 92.0 and s1 == 0 and s2 <= 2:
        return "S", "PASS"
    if score >= 85.0 and s1 == 0:
        return "A", "PASS"
    if score >= 70.0 and s1 <= 3:
        return "B", "CONDITIONAL_REWORK"
    if score >= 50.0:
        return "C", "REWORK"
    return "D", "REJECT"


def _max_sev(a: Severity | None, b: Severity | None) -> Severity | None:
    if a is None:
        return b
    if b is None:
        return a
    return a if SEVERITY_ORDER[a] >= SEVERITY_ORDER[b] else b


def _verdict_to_defects(
    task: EvalTask,
    verdicts: list[ItemVerdict],
    missed_findings: list[MissedFinding],
    start_seq: int = 1,
) -> list[EvalDefect]:
    out: list[EvalDefect] = []
    seq = start_seq
    for v in verdicts:
        for raw_d in v.defects:
            code = str(raw_d.get("code") or ("G-LOC-01" if task == "grounding" else "Q-GEO-01"))
            spec = TAXONOMY_BY_CODE.get(code)
            sev: Severity = raw_d.get("severity") or (spec.default_severity if spec else "S2")
            dim = spec.dimension if spec else DIMENSIONS_BY_TASK[task][0].key
            rc = raw_d.get("root_cause") or raw_d.get("root_cause_hint") or (spec.default_root_cause if spec else "RC-PERCEPTION")
            seq += 1
            out.append(
                EvalDefect(
                    defect_id=f"def_v_{seq:04d}",
                    code=code,
                    severity=sev,
                    source="l2_visual",
                    dimension=dim,
                    root_cause=rc,
                    scope_level=v.scope_level if v.scope_level != "boundary" else "exam_set",  # type: ignore[arg-type]
                    item_id=v.item_id,
                    image_id=raw_d.get("image_id"),
                    page_index=raw_d.get("page_index"),
                    bind_id=raw_d.get("bind_id"),
                    region_id=raw_d.get("region_id"),
                    query_id=raw_d.get("query_id") or (v.item_id if task == "grounding" and v.scope_level == "query" else None),
                    bbox_norm=raw_d.get("bbox_norm"),
                    message=str(raw_d.get("detail") or raw_d.get("message") or (spec.name if spec else code)),
                    evidence_ids=list(v.evidence_ids),
                )
            )
    for mf in missed_findings:
        spec = TAXONOMY_BY_CODE.get(mf.defect_code)
        dim = spec.dimension if spec else (
            "D4_recall_granularity" if task == "grounding" else "D1_recall_exclusion_purity"
        )
        seq += 1
        out.append(
            EvalDefect(
                defect_id=f"def_m_{seq:04d}",
                code=mf.defect_code,
                severity=mf.severity,
                source="l2_visual",
                dimension=dim,
                root_cause=mf.root_cause,
                scope_level="image" if task == "grounding" else "page",
                item_id=mf.finding_id,
                image_id=mf.image_id,
                page_index=mf.page_index,
                bbox_norm=mf.bbox_norm or None,
                message=f"[漏检 FN/{mf.expected_category}] {mf.description}",
                evidence_ids=list(mf.evidence_ids),
            )
        )
    return out


def compute_self_audit_calibration(
    vault: BlindAuditVault,
    all_defects: list[EvalDefect],
    total_items: int,
) -> SelfAuditCalibration:
    """Unblind original annotator self-review claim and quantify false confidence & validator recall."""
    s0_s1 = [d for d in all_defects if d.severity in ("S0", "S1")]
    l2_s0_s1 = [d for d in s0_s1 if d.source == "l2_visual"]
    l1_caught = [d for d in s0_s1 if d.source in ("l1_probe", "process")]

    false_conf_cases: list[str] = []
    if vault.original_claimed_pass and s0_s1:
        for d in s0_s1[:12]:
            false_conf_cases.append(f"[{d.severity}/{d.code}] {d.message}")

    blindspots: list[str] = []
    seen_bs: set[str] = set()
    for d in l2_s0_s1:
        if d.code not in seen_bs:
            seen_bs.add(d.code)
            blindspots.append(f"{d.code}: {d.message}")

    cal_score: float | None = None
    if vault.has_original_ack:
        missed_weight = sum(2.0 if d.severity == "S0" else 1.0 for d in s0_s1) if vault.original_claimed_pass else 0.0
        rev_pen = 25.0 if vault.revision_integrity_pass is False else 0.0
        cal_score = round(max(0.0, min(100.0, 100.0 * (1.0 - missed_weight / max(3.0, float(total_items))) - rev_pen)), 1)

    val_recall: float | None = None
    if s0_s1:
        val_recall = round(len(l1_caught) / len(s0_s1), 3)

    return SelfAuditCalibration(
        has_original_ack=vault.has_original_ack,
        original_claimed_pass=vault.original_claimed_pass,
        original_summary=vault.original_summary,
        revision_integrity_pass=vault.revision_integrity_pass,
        calibration_score=cal_score,
        false_confidence_count=len(false_conf_cases),
        false_confidence_cases=false_conf_cases,
        validator_recall_rate=val_recall,
        validator_blindspots=blindspots[:10],
    )


def synthesize_scores(
    target: NormalizedEvalTarget,
    hierarchical: HierarchicalMetrics,
    l1_defects: list[EvalDefect],
    l1_dim_scores: dict[str, float],
    verdicts: list[ItemVerdict],
    missed_findings: list[MissedFinding],
    *,
    eval_mode: EvalMode = "reference_free",
    gt_benchmark: dict[str, Any] | None = None,
) -> tuple[OverallAssessment, list[DimensionScore], list[EvalDefect], SelfAuditCalibration]:
    """Fuse L1 objective probes, L2 visual verdicts, and optional GT benchmark across all hierarchy levels."""
    task = target.task
    dims_spec = DIMENSIONS_BY_TASK[task]
    l2_defects = _verdict_to_defects(task, verdicts, missed_findings, start_seq=len(l1_defects))

    # Include GT defects if available
    gt_defects: list[EvalDefect] = []
    if gt_benchmark:
        for idx, raw_gd in enumerate(gt_benchmark.get("gt_defects") or [], 1):
            code = str(raw_gd.get("code") or ("G-LOC-01" if task == "grounding" else "Q-REC-01"))
            spec = TAXONOMY_BY_CODE.get(code)
            gt_defects.append(
                EvalDefect(
                    defect_id=f"def_gt_{idx:04d}",
                    code=code,
                    severity=raw_gd.get("severity") or (spec.default_severity if spec else "S1"),
                    source="gt_diff",
                    dimension=spec.dimension if spec else dims_spec[0].key,
                    root_cause=spec.default_root_cause if spec else "RC-PERCEPTION",
                    scope_level="query" if task == "grounding" else "region",
                    item_id=raw_gd.get("query_id") or raw_gd.get("region_id") or raw_gd.get("bind_id"),
                    image_id=raw_gd.get("image_id"),
                    page_index=raw_gd.get("page_index"),
                    bind_id=raw_gd.get("bind_id"),
                    region_id=raw_gd.get("region_id"),
                    query_id=raw_gd.get("query_id"),
                    bbox_norm=raw_gd.get("bbox_norm"),
                    message=str(raw_gd.get("message") or code),
                )
            )

    all_defects = [*l1_defects, *l2_defects, *gt_defects]
    verdict_by_item = {v.item_id: v for v in verdicts}
    # If L2 visual audit explicitly cleared an item (status=="pass" with zero visual defects),
    # dismiss soft L1 pixel-heuristic suspects (S2 BORDER_INK_CLIP / UNCOVERED_INK_BLOCK) for that item/page
    cleared_ids = {v.item_id for v in verdicts if v.status == "pass" and not v.defects}
    cleared_residual_pages = {
        int(cid.split("page_", 1)[1])
        for cid in cleared_ids
        if cid.startswith("residual::page_") and cid.split("page_", 1)[1].isdigit()
    }
    if cleared_ids:
        filtered_defects: list[EvalDefect] = []
        for d in all_defects:
            is_soft_pixel_suspect = (
                d.source == "l1_probe"
                and d.severity == "S2"
                and (
                    d.legacy_code in ("UNCOVERED_INK_BLOCK", "BORDER_INK_CLIP")
                    or (d.code == "Q-GEO-01" and d.metrics.get("max_edge_ink", 1.0) < 0.50)
                )
            )
            if is_soft_pixel_suspect and (
                (d.item_id and d.item_id in cleared_ids)
                or (d.region_id and d.region_id in cleared_ids)
                or (d.legacy_code == "UNCOVERED_INK_BLOCK" and d.page_index in cleared_residual_pages)
            ):
                continue
            filtered_defects.append(d)
        all_defects = filtered_defects

    # Collect L2 dimension scores (0..5 scaled to 0..100) from verdicts
    l2_dim_buckets: dict[str, list[float]] = {d.key: [] for d in dims_spec}
    status_default_score = {"pass": 96.0, "minor_issue": 82.0, "major_issue": 58.0, "critical_fail": 20.0}
    for v in verdicts:
        if v.scores:
            for dk, val in v.scores.items():
                if dk in l2_dim_buckets:
                    sc = float(val) * 20.0 if float(val) <= 5.0 else float(val)
                    l2_dim_buckets[dk].append(max(0.0, min(100.0, sc)))
        else:
            fallback = status_default_score.get(v.status, 85.0)
            for dk in l2_dim_buckets:
                l2_dim_buckets[dk].append(fallback)

    # Missed findings reduce the recall dimension's L2 score directly
    recall_dim_key = "D4_recall_granularity" if task == "grounding" else "D1_recall_exclusion_purity"
    missed_penalty_l2 = sum({"S0": 22.0, "S1": 12.0, "S2": 5.0, "S3": 1.5}[m.severity] for m in missed_findings)

    gt_dim_scores = (gt_benchmark or {}).get("dimension_scores") or {}
    dimensions_out: list[DimensionScore] = []
    raw_weighted = 0.0

    for dspec in dims_spec:
        w = dspec.weight_gt if eval_mode == "reference_based" else dspec.weight_ref_free
        l1_sc = float(l1_dim_scores.get(dspec.key, 100.0))
        l2_vals = l2_dim_buckets.get(dspec.key, [])
        l2_sc: float | None = round(sum(l2_vals) / len(l2_vals), 1) if l2_vals else None
        if l2_sc is not None and dspec.key == recall_dim_key and missed_penalty_l2 > 0:
            l2_sc = round(max(0.0, l2_sc - missed_penalty_l2), 1)
        gt_sc: float | None = float(gt_dim_scores[dspec.key]) if dspec.key in gt_dim_scores else None

        if eval_mode == "reference_based" and gt_sc is not None:
            if l2_sc is not None:
                fused = dspec.beta_gt * gt_sc + dspec.beta_l1_gt * l1_sc + dspec.beta_l2_gt * l2_sc
            else:
                norm_w = dspec.beta_gt + dspec.beta_l1_gt
                fused = (dspec.beta_gt * gt_sc + dspec.beta_l1_gt * l1_sc) / max(1e-6, norm_w)
        else:
            if l2_sc is not None:
                fused = dspec.alpha_l1_ref_free * l1_sc + (1.0 - dspec.alpha_l1_ref_free) * l2_sc
            else:
                fused = l1_sc

        fused = round(max(0.0, min(100.0, fused)), 1)
        raw_weighted += w * fused
        d_cnt = sum(1 for d in all_defects if d.dimension == dspec.key)
        dimensions_out.append(
            DimensionScore(
                key=dspec.key,
                label=dspec.label,
                label_en=dspec.label_en,
                weight=w,
                score=fused,
                l1_score=round(l1_sc, 1),
                l2_score=l2_sc,
                gt_score=round(gt_sc, 1) if gt_sc is not None else None,
                defect_count=d_cnt,
            )
        )

    # Severity counts & Hard Veto detection
    sev_counts = {"S0": 0, "S1": 0, "S2": 0, "S3": 0}
    veto_reasons: list[str] = []
    for d in all_defects:
        sev_counts[d.severity] += 1
        if d.severity == "S0":
            veto_reasons.append(f"[{d.code}] {d.message}")

    penalty = min(
        35.0,
        sum(SEVERITY_PENALTIES[d.severity] for d in all_defects),
    )
    final_score = round(max(0.0, min(100.0, raw_weighted - penalty)), 1)
    grade, gate = grade_and_gate(final_score, sev_counts, veto_reasons)

    # Visual pass rate & Wilson 95% CI
    vis_pass_rate: float | None = None
    vis_ci: list[float] | None = None
    if verdicts:
        v_pass = sum(1 for v in verdicts if v.status in ("pass", "minor_issue"))
        vis_pass_rate = round(v_pass / len(verdicts), 4)
        vis_ci = wilson_95_ci(v_pass, len(verdicts))

    # Self-audit calibration (unblinded here)
    total_units = len(hierarchical.queries) if task == "grounding" else len(hierarchical.regions)
    calibration = compute_self_audit_calibration(target.blind_vault, all_defects, max(1, total_units))

    # Back-propagate visual scores & missed counts into EVERY hierarchical level!
    _update_hierarchical_scores(
        hierarchical,
        all_defects,
        verdict_by_item,
        missed_findings,
        dimensions_out,
        final_score,
        grade,
        gate,
        calibration.calibration_score,
    )

    overall = OverallAssessment(
        score=final_score,
        raw_weighted_score=round(raw_weighted, 1),
        severity_penalty=round(penalty, 1),
        grade=grade,
        gate_decision=gate,
        veto_triggered=bool(veto_reasons),
        veto_reasons=veto_reasons[:15],
        severity_counts=sev_counts,
        visual_pass_rate=vis_pass_rate,
        visual_confidence_95=vis_ci,
    )
    return overall, dimensions_out, all_defects, calibration


def _update_hierarchical_scores(
    hierarchical: HierarchicalMetrics,
    all_defects: list[EvalDefect],
    verdict_by_item: dict[str, ItemVerdict],
    missed_findings: list[MissedFinding],
    dimensions_out: list[DimensionScore],
    overall_score: float,
    overall_grade: Grade,
    overall_gate: GateDecision,
    calibration_score: float | None,
) -> None:
    status_score = {"pass": 96.0, "minor_issue": 82.0, "major_issue": 56.0, "critical_fail": 18.0}

    def _v_score(v: ItemVerdict) -> float:
        if v.scores:
            vals = [float(x) * 20.0 if float(x) <= 5.0 else float(x) for x in v.scores.values()]
            return round(max(0.0, min(100.0, sum(vals) / len(vals))), 1)
        return status_score.get(v.status, 85.0)

    if hierarchical.task == "grounding":
        # L1 Query & Element updates
        for qm in hierarchical.queries:
            v = verdict_by_item.get(qm.query_id)
            if v:
                vs = _v_score(v)
                qm.visual_score = vs
                qm.query_score = round(0.40 * qm.query_score + 0.60 * vs, 1)
                qm.status = v.status
            q_defs = [d for d in all_defects if d.query_id == qm.query_id or d.item_id == qm.query_id]
            for d in q_defs:
                qm.severity_max = _max_sev(qm.severity_max, d.severity)
        for em in hierarchical.elements:
            v = verdict_by_item.get(em.element_id)
            if v:
                vs = _v_score(v)
                em.visual_score = vs
                em.object_score = round(0.45 * em.object_score + 0.55 * vs, 1)
        # L2 Image updates
        dim_map = {d.key: d.score for d in dimensions_out}
        img_scores: list[float] = []
        grade_dist = {"S": 0, "A": 0, "B": 0, "C": 0, "D": 0}
        pass_cnt = 0
        veto_cnt = 0
        for im in hierarchical.images:
            im_defs = [d for d in all_defects if d.image_id == im.image_id]
            im_missed = [m for m in missed_findings if m.image_id == im.image_id]
            im.missed_findings_count = len(im_missed)
            sevs = {"S0": 0, "S1": 0, "S2": 0, "S3": 0}
            vetos: list[str] = []
            for d in im_defs:
                sevs[d.severity] += 1
                if d.severity == "S0":
                    vetos.append(d.code)
            im.severity_counts = sevs
            if len(hierarchical.images) == 1:
                im.image_score = overall_score
                im.grade = overall_grade
                im.gate_decision = overall_gate
                im.dimensions = dim_map
            else:
                im_qs = [q.query_score for q in hierarchical.queries if q.image_id == im.image_id]
                q_mean = sum(im_qs) / len(im_qs) if im_qs else im.image_score
                pen = min(30.0, 12.0 * sevs["S0"] + 4.0 * sevs["S1"] + 1.0 * sevs["S2"])
                im.image_score = round(max(0.0, min(100.0, 0.5 * im.image_score + 0.5 * q_mean - pen * 0.4)), 1)
                im.grade, im.gate_decision = grade_and_gate(im.image_score, sevs, vetos)
            im.self_audit_calibration_score = calibration_score
            img_scores.append(im.image_score)
            grade_dist[im.grade] += 1
            if im.gate_decision == "PASS":
                pass_cnt += 1
            if vetos:
                veto_cnt += 1
        # L3 Project updates
        if hierarchical.project is not None and img_scores:
            s_sc = sorted(img_scores)
            hierarchical.project.pass_count = pass_cnt
            hierarchical.project.pass_rate = round(pass_cnt / len(img_scores), 3)
            hierarchical.project.s0_veto_image_count = veto_cnt
            hierarchical.project.mean_image_score = round(sum(img_scores) / len(img_scores), 1)
            hierarchical.project.median_image_score = round(statistics.median(img_scores), 1)
            hierarchical.project.min_image_score = round(min(img_scores), 1)
            hierarchical.project.p10_image_score = round(s_sc[max(0, int(math.floor(len(s_sc) * 0.1)))], 1)
            hierarchical.project.grade_distribution = grade_dist
    else:
        # L1 Region updates
        for rm in hierarchical.regions:
            v = verdict_by_item.get(rm.region_id)
            if v:
                vs = _v_score(v)
                rm.visual_score = vs
                rm.region_score = round(0.45 * rm.region_score + 0.55 * vs, 1)
            for d in all_defects:
                if d.region_id == rm.region_id:
                    rm.severity_max = _max_sev(rm.severity_max, d.severity)
        # L2 Entity updates
        for em in hierarchical.entities:
            v = verdict_by_item.get(em.bind_id)
            if v:
                vs = _v_score(v)
                em.visual_score = vs
                em.entity_score = round(0.45 * em.entity_score + 0.55 * vs, 1)
            for d in all_defects:
                if d.bind_id == em.bind_id:
                    em.severity_max = _max_sev(em.severity_max, d.severity)
        # L3 Page updates
        page_scores: list[float] = []
        for pm in hierarchical.pages:
            p_defs = [d for d in all_defects if d.page_index == pm.page_index]
            p_missed = [m for m in missed_findings if m.page_index == pm.page_index]
            pm.missed_findings_count = len(p_missed)
            sevs = {"S0": 0, "S1": 0, "S2": 0, "S3": 0}
            vetos: list[str] = []
            for d in p_defs:
                sevs[d.severity] += 1
                if d.severity == "S0":
                    vetos.append(d.code)
            pm.severity_counts = sevs
            p_regs = [r.region_score for r in hierarchical.regions if r.page_index == pm.page_index]
            r_mean = sum(p_regs) / len(p_regs) if p_regs else pm.page_score
            pen = min(35.0, 12.0 * sevs["S0"] + 4.0 * sevs["S1"] + 1.0 * sevs["S2"])
            pm.page_score = round(max(0.0, min(100.0, 0.45 * pm.page_score + 0.55 * r_mean - pen * 0.35)), 1)
            pm.grade, _ = grade_and_gate(pm.page_score, sevs, vetos)
            page_scores.append(pm.page_score)
        # L4 Exam Set updates
        if hierarchical.exam_set is not None:
            if page_scores:
                s_ps = sorted(page_scores)
                hierarchical.exam_set.page_score_mean = round(sum(page_scores) / len(page_scores), 1)
                hierarchical.exam_set.page_score_min = round(min(page_scores), 1)
                hierarchical.exam_set.page_score_p10 = round(s_ps[max(0, int(math.floor(len(s_ps) * 0.1)))], 1)
            hierarchical.exam_set.set_score = overall_score
            hierarchical.exam_set.grade = overall_grade
            hierarchical.exam_set.gate_decision = overall_gate
