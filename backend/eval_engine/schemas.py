"""Pydantic v2 data contracts for the multi-level Auto-Evaluation Engine."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from .taxonomy import EvalTask, RootCauseCode, Severity

EvalMode = Literal["reference_free", "reference_based"]
EvalProfile = Literal["strict", "standard", "fast"]
Grade = Literal["S", "A", "B", "C", "D"]
GateDecision = Literal["PASS", "CONDITIONAL_REWORK", "REWORK", "REJECT"]
RiskPriority = Literal["P0", "P1", "P2"]
VerdictStatus = Literal["pass", "minor_issue", "major_issue", "critical_fail"]


# ---------------------------------------------------------------------------
# Core Atomic Audit Records
# ---------------------------------------------------------------------------


class EvalDefect(BaseModel):
    defect_id: str
    code: str
    severity: Severity
    source: Literal["l1_probe", "l2_visual", "gt_diff", "oracle", "process"]
    dimension: str
    root_cause: RootCauseCode
    scope_level: Literal["object", "query", "region", "entity", "relation", "image", "page", "exam_set", "project"]
    item_id: str | None = None
    image_id: str | None = None
    page_index: int | None = None
    bind_id: str | None = None
    region_id: str | None = None
    query_id: str | None = None
    bbox_norm: list[float] | None = None
    legacy_code: str | None = None
    message: str
    evidence_ids: list[str] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)


class MissedFinding(BaseModel):
    finding_id: str
    task: EvalTask
    image_id: str | None = None
    page_index: int | None = None
    expected_category: str
    bbox_norm: list[float] = Field(default_factory=list)
    description: str
    severity: Severity = "S1"
    defect_code: str
    root_cause: RootCauseCode = "RC-PERCEPTION"
    evidence_ids: list[str] = Field(default_factory=list)


class ItemVerdict(BaseModel):
    item_id: str
    scope_level: Literal["object", "query", "region", "entity", "relation", "page", "image", "boundary"]
    status: VerdictStatus
    scores: dict[str, float] = Field(default_factory=dict)  # dim_key -> 0..5 scale
    evidence_ids: list[str] = Field(default_factory=list)
    defects: list[dict[str, Any]] = Field(default_factory=list)
    note: str = ""
    recorded_at: str = ""


class EvidenceRecord(BaseModel):
    evidence_id: str
    kind: Literal[
        "residual_map",
        "spotlight_sheet",
        "relation_audit",
        "cross_page_strip",
        "microscope_zoom",
        "gt_diff",
        "oracle_check",
        "eval_python",
    ]
    title: str
    rel_path: str
    abs_path: str
    item_ids: list[str] = Field(default_factory=list)
    page_index: int | None = None
    image_id: str | None = None
    viewed: bool = False
    viewed_at: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)


class RiskQueueItem(BaseModel):
    item_id: str
    scope_level: Literal["object", "query", "region", "entity", "relation", "page", "image", "boundary"]
    priority: RiskPriority
    risk_score: float
    label: str
    category: str = ""
    image_id: str | None = None
    page_index: int | None = None
    bbox_norm: list[float] | None = None
    reasons: list[str] = Field(default_factory=list)
    audited: bool = False


# ---------------------------------------------------------------------------
# Hierarchical Multi-Level Metrics — Task 1: Grounding ($auto-label)
# Levels: Object (Element) -> Query -> Image -> Project -> Batch
# ---------------------------------------------------------------------------


class GroundingElementMetric(BaseModel):
    element_id: str
    image_id: str
    name: str
    geometry: Literal["point", "line", "region"]
    area_px: float = 0.0
    area_ratio: float = 0.0
    size_bucket: Literal["tiny", "small", "medium", "large", "point_or_line"] = "medium"
    is_nested_child: bool = False
    host_element_id: str | None = None
    polygon_count: int = 0
    hole_count: int = 0
    vertex_count: int = 0
    is_rect_approx: bool = False
    rect_overuse_suspect: bool = False
    boundary_gradient_align: float | None = None  # 0..1 higher is tighter edge snap
    boundary_edge_dist_px: float | None = None
    contour_jaggedness: float | None = None
    mask_exists: bool | None = None
    mask_sync_iou: float | None = None
    expression_count: int = 0
    expression_ids: list[str] = Field(default_factory=list)
    clone_suspect_ids: list[str] = Field(default_factory=list)
    bbox_norm: list[float] | None = None
    l1_issue_codes: list[str] = Field(default_factory=list)
    visual_score: float | None = None
    object_score: float = 100.0
    severity_max: Severity | None = None


class GroundingQueryMetric(BaseModel):
    query_id: str
    image_id: str
    query_type: str
    category: str
    query_text: str
    geometry: str
    target_count: int = 0
    element_ids: list[str] = Field(default_factory=list)
    executed_tools: list[str] = Field(default_factory=list)
    text_ink_tightness: float | None = None
    text_roi_std: float | None = None
    part_host_area_ratio: float | None = None
    semantic_consistency_pass: bool = True
    gt_iou: float | None = None
    gt_bf1: float | None = None
    gt_pck_err: float | None = None
    gt_line_f1: float | None = None
    l1_issue_codes: list[str] = Field(default_factory=list)
    visual_score: float | None = None
    query_score: float = 100.0
    severity_max: Severity | None = None
    status: str = "pending"


class GroundingImageMetric(BaseModel):
    image_id: str
    file_name: str
    width: int
    height: int
    element_count: int = 0
    query_count: int = 0
    positive_query_count: int = 0
    no_target_count: int = 0
    schema_validity_rate: float = 1.0
    mask_artifact_sync_rate: float | None = None
    avg_boundary_gradient_align: float | None = None
    avg_boundary_edge_dist_px: float | None = None
    rect_overuse_rate: float = 0.0
    contour_complexity_anomaly_rate: float = 0.0
    text_vs_ref_separation_rate: float = 1.0
    part_containment_ratio: float | None = None
    spatial_ordinal_consistency: float = 1.0
    no_target_conflict_rate: float = 0.0
    fine_grained_depth_ratio: float = 0.0
    nested_child_count: int = 0
    active_category_count: int = 0
    category_entropy_coverage: float = 0.0
    multi_expr_reuse_index: float = 0.0
    shared_element_ratio: float = 0.0
    duplicate_element_clone_rate: float = 0.0
    expression_lexical_diversity: float = 1.0
    missed_findings_count: int = 0
    dimensions: dict[str, float] = Field(default_factory=dict)
    image_score: float = 100.0
    grade: Grade = "A"
    gate_decision: GateDecision = "PASS"
    severity_counts: dict[str, int] = Field(default_factory=lambda: {"S0": 0, "S1": 0, "S2": 0, "S3": 0})
    self_audit_calibration_score: float | None = None


class GroundingProjectMetric(BaseModel):
    project_name: str
    image_count: int = 0
    pass_count: int = 0
    pass_rate: float = 1.0
    s0_veto_image_count: int = 0
    total_elements: int = 0
    total_queries: int = 0
    mean_image_score: float = 100.0
    median_image_score: float = 100.0
    min_image_score: float = 100.0
    p10_image_score: float = 100.0
    grade_distribution: dict[str, int] = Field(default_factory=lambda: {"S": 0, "A": 0, "B": 0, "C": 0, "D": 0})
    category_breakdown: dict[str, dict[str, Any]] = Field(default_factory=dict)
    size_bucket_breakdown: dict[str, dict[str, Any]] = Field(default_factory=dict)
    tool_route_breakdown: dict[str, dict[str, Any]] = Field(default_factory=dict)
    cost_cny_total: float | None = None
    cost_per_valid_query: float | None = None


# ---------------------------------------------------------------------------
# Hierarchical Multi-Level Metrics — Task 2: Question-Det ($question-det)
# Levels: Region (Object) -> Entity & Relation -> Page -> Exam Set -> Batch
# ---------------------------------------------------------------------------


class QDetRegionMetric(BaseModel):
    region_id: str
    page_index: int
    q_label: str
    bind_id: str
    root_bind_id: str
    category: str
    area_norm: float = 0.0
    bbox_norm: list[float] = Field(default_factory=list)
    vertex_count: int = 4
    is_non_rect_polygon: bool = False
    border_clip_sides: list[str] = Field(default_factory=list)
    border_clip_max_ink_ratio: float = 0.0
    whitespace_tail_ratio: float | None = None
    whitespace_bloat_flag: bool = False
    polygon_tightness_index: float | None = None
    whitelist_intrusion_reasons: list[str] = Field(default_factory=list)
    has_foreign_overlap: bool = False
    has_sub_overlap: bool = False
    linked_relation_count: int = 0
    completeness: str = "complete"
    gt_iou: float | None = None
    gt_bf1: float | None = None
    l1_issue_codes: list[str] = Field(default_factory=list)
    visual_score: float | None = None
    region_score: float = 100.0
    severity_max: Severity | None = None


class QDetEntityMetric(BaseModel):
    bind_id: str
    root_bind_id: str
    q_label: str
    entity_kind: str
    primary_category: str
    printed_no: str | None = None
    page_indices: list[int] = Field(default_factory=list)
    is_cross_page: bool = False
    fragment_count: int = 1
    fragment_order_compliant: bool = True
    sub_question_count: int = 0
    linked_figure_count: int = 0
    linked_handwriting_count: int = 0
    shared_ref_count: int = 0
    caption_consistency_pass: bool = True
    shared_scope_jaccard: float | None = None
    completeness: str = "complete"
    completeness_meta_valid: bool = True
    gt_entity_iou: float | None = None
    gt_exact_match: bool | None = None
    l1_issue_codes: list[str] = Field(default_factory=list)
    visual_score: float | None = None
    entity_score: float = 100.0
    severity_max: Severity | None = None


class QDetRelationLevelMetric(BaseModel):
    total_relations: int = 0
    valid_relations: int = 0
    dangling_relations: int = 0
    by_type: dict[str, dict[str, Any]] = Field(default_factory=dict)
    sub_question_linkage_rate: float = 1.0
    handwriting_linkage_rate: float = 1.0
    solution_linkage_rate: float = 1.0
    figure_caption_consistency_rate: float = 1.0
    shared_material_scope_coverage: float | None = None
    cross_page_gap_safety_rate: float = 1.0
    cross_page_boundary_resolution_rate: float = 1.0
    gt_relation_f1: float | None = None


class QDetPageMetric(BaseModel):
    page_index: int
    image_id: str
    image_name: str
    printed_page_no: str | None = None
    layout_type: str = "single_column"
    region_count: int = 0
    entity_count: int = 0
    structural_validity_rate: float = 1.0
    page_ink_recall_ratio: float | None = None
    uncovered_ink_block_count: int = 0
    border_clip_incident_rate: float = 0.0
    whitespace_bloat_rate: float = 0.0
    avg_polygon_tightness: float | None = None
    whitelist_intrusion_count: int = 0
    reading_order_monotonicity: float | None = None  # Kendall's tau in [-1, 1]
    question_no_gaps: list[str] = Field(default_factory=list)
    foreign_overlap_count: int = 0
    sub_overlap_count: int = 0
    macro_clean_merge_rate: float = 1.0
    missed_findings_count: int = 0
    page_score: float = 100.0
    grade: Grade = "A"
    severity_counts: dict[str, int] = Field(default_factory=lambda: {"S0": 0, "S1": 0, "S2": 0, "S3": 0})


class QDetExamSetMetric(BaseModel):
    document_id: str
    document_name: str
    page_count: int = 0
    total_regions: int = 0
    total_entities: int = 0
    total_relations: int = 0
    macro_box_count: int = 0
    cross_page_entities: int = 0
    incomplete_entities: int = 0
    cross_page_gap_safety_rate: float = 1.0
    cross_page_boundary_resolution_rate: float = 1.0
    completeness_metadata_integrity: float = 1.0
    macro_clean_merge_integrity: float = 1.0
    fragment_numbering_compliance: float = 1.0
    page_score_mean: float = 100.0
    page_score_min: float = 100.0
    page_score_p10: float = 100.0
    set_score: float = 100.0
    grade: Grade = "A"
    gate_decision: GateDecision = "PASS"
    category_breakdown: dict[str, dict[str, Any]] = Field(default_factory=dict)
    layout_breakdown: dict[str, dict[str, Any]] = Field(default_factory=dict)
    cost_cny_total: float | None = None
    cost_per_valid_entity: float | None = None


class HierarchicalMetrics(BaseModel):
    task: EvalTask
    levels: list[str] = Field(default_factory=list)
    # Grounding levels
    elements: list[GroundingElementMetric] = Field(default_factory=list)
    queries: list[GroundingQueryMetric] = Field(default_factory=list)
    images: list[GroundingImageMetric] = Field(default_factory=list)
    project: GroundingProjectMetric | None = None
    # Question-Det levels
    regions: list[QDetRegionMetric] = Field(default_factory=list)
    entities: list[QDetEntityMetric] = Field(default_factory=list)
    relations: QDetRelationLevelMetric | None = None
    pages: list[QDetPageMetric] = Field(default_factory=list)
    exam_set: QDetExamSetMetric | None = None


# ---------------------------------------------------------------------------
# Scoring, Calibration, FixPlan, Report & Regression Diff
# ---------------------------------------------------------------------------


class DimensionScore(BaseModel):
    key: str
    label: str
    label_en: str
    weight: float
    score: float
    l1_score: float
    l2_score: float | None = None
    gt_score: float | None = None
    defect_count: int = 0


class SelfAuditCalibration(BaseModel):
    has_original_ack: bool = False
    original_claimed_pass: bool | None = None
    original_summary: str = ""
    revision_integrity_pass: bool | None = None
    calibration_score: float | None = None
    false_confidence_count: int = 0
    false_confidence_cases: list[str] = Field(default_factory=list)
    validator_recall_rate: float | None = None
    validator_blindspots: list[str] = Field(default_factory=list)


class FixAction(BaseModel):
    action_id: str
    priority: RiskPriority
    severity: Severity
    defect_code: str
    operation: str
    suggested_tool: str
    target_ref: dict[str, Any] = Field(default_factory=dict)
    instruction: str
    evidence_images: list[str] = Field(default_factory=list)
    acceptance_criteria: str = ""


class FixPlan(BaseModel):
    schema_version: str = "1.0"
    eval_id: str
    target_task: EvalTask
    target_source: str
    gate_decision: GateDecision
    total_actions: int = 0
    s0_actions: int = 0
    s1_actions: int = 0
    actions: list[FixAction] = Field(default_factory=list)


class OverallAssessment(BaseModel):
    score: float
    raw_weighted_score: float
    severity_penalty: float
    grade: Grade
    gate_decision: GateDecision
    veto_triggered: bool = False
    veto_reasons: list[str] = Field(default_factory=list)
    severity_counts: dict[str, int] = Field(default_factory=lambda: {"S0": 0, "S1": 0, "S2": 0, "S3": 0})
    visual_pass_rate: float | None = None
    visual_confidence_95: list[float] | None = None


class EvalReport(BaseModel):
    schema_version: str = "1.0"
    eval_id: str
    task: EvalTask
    eval_mode: EvalMode
    profile: EvalProfile = "strict"
    evaluated_at: str
    evaluator: dict[str, Any] = Field(default_factory=dict)
    target_info: dict[str, Any] = Field(default_factory=dict)
    overall: OverallAssessment
    dimensions: list[DimensionScore] = Field(default_factory=list)
    hierarchical_metrics: HierarchicalMetrics
    gt_benchmark: dict[str, Any] | None = None
    slices: dict[str, Any] = Field(default_factory=dict)
    error_analysis: dict[str, Any] = Field(default_factory=dict)
    self_audit_calibration: SelfAuditCalibration = Field(default_factory=SelfAuditCalibration)
    defects: list[EvalDefect] = Field(default_factory=list)
    missed_findings: list[MissedFinding] = Field(default_factory=list)
    item_verdicts: list[ItemVerdict] = Field(default_factory=list)
    evidence: list[EvidenceRecord] = Field(default_factory=list)
    executive_summary: str = ""
    system_recommendations: list[dict[str, Any]] = Field(default_factory=list)
    fix_plan: FixPlan | None = None


class ABDiffReport(BaseModel):
    schema_version: str = "1.0"
    task: EvalTask
    label_a: str
    label_b: str
    eval_id_a: str
    eval_id_b: str
    score_a: float
    score_b: float
    score_delta: float
    grade_a: Grade
    grade_b: Grade
    gate_a: GateDecision
    gate_b: GateDecision
    verdict: Literal["IMPROVED", "REGRESSED", "NEUTRAL", "MIXED"]
    dimension_deltas: list[dict[str, Any]] = Field(default_factory=list)
    hierarchical_deltas: dict[str, Any] = Field(default_factory=dict)
    severity_deltas: dict[str, int] = Field(default_factory=dict)
    defect_code_migration: list[dict[str, Any]] = Field(default_factory=list)
    improved_items: list[dict[str, Any]] = Field(default_factory=list)
    regressed_items: list[dict[str, Any]] = Field(default_factory=list)
    summary: str = ""


class BatchEvalSummary(BaseModel):
    schema_version: str = "1.0"
    task: EvalTask
    generated_at: str
    unit_count: int
    total_pages_or_images: int
    total_objects: int
    pass_count: int
    pass_rate: float
    veto_count: int
    mean_score: float
    median_score: float
    min_score: float
    p10_score: float
    grade_distribution: dict[str, int] = Field(default_factory=lambda: {"S": 0, "A": 0, "B": 0, "C": 0, "D": 0})
    dimension_means: dict[str, float] = Field(default_factory=dict)
    pareto_taxonomy: list[dict[str, Any]] = Field(default_factory=list)
    root_cause_breakdown: list[dict[str, Any]] = Field(default_factory=list)
    units: list[dict[str, Any]] = Field(default_factory=list)
