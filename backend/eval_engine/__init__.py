"""Grounding Studio Independent Auto-Evaluation Engine (shared across $auto-eval Skill, CLI & API)."""
from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any, Literal

from .adapters import NormalizedEvalTarget, detect_target_task, load_eval_target
from .analyzer import (
    aggregate_batch_reports,
    build_eval_report,
    compare_eval_reports,
    compile_fix_plan,
)
from .grounding_probes import GroundingProbeResult, run_grounding_probes
from .gt_matcher import evaluate_grounding_against_gt, evaluate_qdet_against_gt
from .qdet_probes import QDetProbeResult, run_qdet_probes
from .reporters import (
    export_ab_diff,
    export_batch_summary,
    export_eval_bundle,
    render_html_dashboard,
    render_markdown_report,
)
from .schemas import (
    ABDiffReport,
    BatchEvalSummary,
    EvalMode,
    EvalProfile,
    EvalReport,
    EvidenceRecord,
    ItemVerdict,
    MissedFinding,
)
from .scoring import synthesize_scores
from .taxonomy import EvalTask, get_schema_catalog


def run_deterministic_evaluation(
    target: str | Path | dict[str, Any],
    *,
    task: EvalTask | Literal["auto"] = "auto",
    gt: str | Path | dict[str, Any] | None = None,
    profile: EvalProfile = "strict",
    verdicts: list[ItemVerdict] | None = None,
    missed_findings: list[MissedFinding] | None = None,
    evidence: list[EvidenceRecord] | None = None,
    evaluator_actor: str = "deterministic_engine",
    executive_summary: str = "",
) -> EvalReport:
    """One-shot read-only L1 (+ optional GT + optional L2 verdicts) evaluation returning a full EvalReport."""
    loaded = load_eval_target(target, task=task)
    gt_loaded = load_eval_target(gt, task=loaded.task) if gt is not None else None
    eval_mode: EvalMode = "reference_based" if gt_loaded is not None else "reference_free"

    if loaded.task == "grounding":
        probe = run_grounding_probes(loaded)
        gt_bench = evaluate_grounding_against_gt(loaded, gt_loaded) if gt_loaded is not None else None
    else:
        probe = run_qdet_probes(loaded)
        gt_bench = evaluate_qdet_against_gt(loaded, gt_loaded) if gt_loaded is not None else None

    overall, dims, all_defects, calibration = synthesize_scores(
        loaded,
        probe.hierarchical,
        probe.defects,
        probe.l1_dimension_scores,
        verdicts or [],
        missed_findings or [],
        eval_mode=eval_mode,
        gt_benchmark=gt_bench,
    )

    eval_id = f"eval_{loaded.task}_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    return build_eval_report(
        eval_id=eval_id,
        target=loaded,
        eval_mode=eval_mode,
        profile=profile,
        evaluator={"actor": evaluator_actor, "engine_version": "0.8.0"},
        overall=overall,
        dimensions=dims,
        hierarchical=probe.hierarchical,
        defects=all_defects,
        missed_findings=missed_findings or [],
        verdicts=verdicts or [],
        evidence=evidence or [],
        calibration=calibration,
        gt_benchmark=gt_bench,
        executive_summary=executive_summary,
    )


__all__ = [
    "ABDiffReport",
    "BatchEvalSummary",
    "EvalReport",
    "NormalizedEvalTarget",
    "aggregate_batch_reports",
    "build_eval_report",
    "compare_eval_reports",
    "compile_fix_plan",
    "detect_target_task",
    "evaluate_grounding_against_gt",
    "evaluate_qdet_against_gt",
    "export_ab_diff",
    "export_batch_summary",
    "export_eval_bundle",
    "get_schema_catalog",
    "load_eval_target",
    "render_html_dashboard",
    "render_markdown_report",
    "run_deterministic_evaluation",
    "run_grounding_probes",
    "run_qdet_probes",
    "synthesize_scores",
]
