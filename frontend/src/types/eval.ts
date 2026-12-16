import type { ProjectTask } from "./common";

export type EvalSeverity = "S0" | "S1" | "S2" | "S3";
export type EvalGrade = "S" | "A" | "B" | "C" | "D";
export type EvalGateDecision = "PASS" | "CONDITIONAL_REWORK" | "REWORK" | "REJECT";
export type EvalProfile = "strict" | "standard" | "fast";

export type EvalReportSummary = {
  id: string;
  task: ProjectTask;
  eval_mode: string;
  name: string;
  source_path: string;
  workspace_id?: string | null;
  score: number;
  grade: EvalGrade;
  gate_decision: EvalGateDecision;
  veto_triggered: boolean;
  s0_count: number;
  s1_count: number;
  s2_count: number;
  s3_count: number;
  evidence_dir?: string | null;
  created_at: string;
};

export type DimensionScore = {
  key: string;
  label: string;
  label_en: string;
  weight: number;
  score: number;
  l1_score: number;
  l2_score?: number | null;
  gt_score?: number | null;
  defect_count: number;
};

export type EvalDefect = {
  defect_id: string;
  code: string;
  severity: EvalSeverity;
  source: string;
  dimension: string;
  root_cause: string;
  scope_level: string;
  item_id?: string | null;
  image_id?: string | null;
  page_index?: number | null;
  bind_id?: string | null;
  region_id?: string | null;
  query_id?: string | null;
  bbox_norm?: number[] | null;
  message: string;
  evidence_ids: string[];
};

export type EvidenceRecord = {
  evidence_id: string;
  kind: string;
  title: string;
  rel_path: string;
  abs_path: string;
  url?: string;
  item_ids: string[];
  page_index?: number | null;
  image_id?: string | null;
  viewed: boolean;
};

export type FixAction = {
  action_id: string;
  priority: "P0" | "P1" | "P2";
  severity: EvalSeverity;
  defect_code: string;
  operation: string;
  suggested_tool: string;
  target_ref: Record<string, unknown>;
  instruction: string;
  evidence_images: string[];
  acceptance_criteria: string;
};

export type FixPlan = {
  schema_version: string;
  eval_id: string;
  target_task: ProjectTask;
  target_source: string;
  gate_decision: EvalGateDecision;
  total_actions: number;
  s0_actions: number;
  s1_actions: number;
  actions: FixAction[];
};

export type HierarchicalMetrics = {
  task: ProjectTask;
  levels: string[];
  elements?: Array<{
    element_id: string;
    image_id: string;
    name: string;
    geometry: string;
    area_px: number;
    area_ratio: number;
    size_bucket: string;
    is_nested_child: boolean;
    boundary_gradient_align?: number | null;
    boundary_edge_dist_px?: number | null;
    mask_sync_iou?: number | null;
    expression_count: number;
    object_score: number;
    severity_max?: EvalSeverity | null;
    l1_issue_codes: string[];
  }>;
  queries?: Array<{
    query_id: string;
    image_id: string;
    query_type: string;
    category: string;
    query_text: string;
    target_count: number;
    executed_tools: string[];
    query_score: number;
    visual_score?: number | null;
    severity_max?: EvalSeverity | null;
    l1_issue_codes: string[];
  }>;
  images?: Array<{
    image_id: string;
    file_name: string;
    element_count: number;
    query_count: number;
    schema_validity_rate: number;
    mask_artifact_sync_rate?: number | null;
    avg_boundary_gradient_align?: number | null;
    fine_grained_depth_ratio: number;
    multi_expr_reuse_index: number;
    duplicate_element_clone_rate: number;
    expression_lexical_diversity: number;
    missed_findings_count: number;
    image_score: number;
    grade: EvalGrade;
    gate_decision: EvalGateDecision;
  }>;
  project?: {
    project_name: string;
    image_count: number;
    pass_count: number;
    pass_rate: number;
    s0_veto_image_count: number;
    total_elements: number;
    total_queries: number;
    mean_image_score: number;
    median_image_score: number;
    min_image_score: number;
    p10_image_score: number;
    grade_distribution: Record<string, number>;
    category_breakdown: Record<string, Record<string, unknown>>;
    size_bucket_breakdown: Record<string, Record<string, unknown>>;
  } | null;
  regions?: Array<{
    region_id: string;
    page_index: number;
    q_label: string;
    bind_id: string;
    category: string;
    area_norm: number;
    vertex_count: number;
    is_non_rect_polygon: boolean;
    border_clip_sides: string[];
    whitespace_tail_ratio?: number | null;
    polygon_tightness_index?: number | null;
    completeness: string;
    region_score: number;
    severity_max?: EvalSeverity | null;
    l1_issue_codes: string[];
  }>;
  entities?: Array<{
    bind_id: string;
    q_label: string;
    entity_kind: string;
    primary_category: string;
    printed_no?: string | null;
    page_indices: number[];
    is_cross_page: boolean;
    fragment_count: number;
    sub_question_count: number;
    linked_figure_count: number;
    linked_handwriting_count: number;
    completeness: string;
    entity_score: number;
    severity_max?: EvalSeverity | null;
  }>;
  relations?: {
    total_relations: number;
    valid_relations: number;
    dangling_relations: number;
    by_type: Record<string, { count: number; valid: number; cross_page: number }>;
    sub_question_linkage_rate: number;
    handwriting_linkage_rate: number;
    solution_linkage_rate: number;
    figure_caption_consistency_rate: number;
    shared_material_scope_coverage?: number | null;
    cross_page_gap_safety_rate: number;
    cross_page_boundary_resolution_rate: number;
  } | null;
  pages?: Array<{
    page_index: number;
    image_name: string;
    printed_page_no?: string | null;
    layout_type: string;
    region_count: number;
    entity_count: number;
    page_ink_recall_ratio?: number | null;
    uncovered_ink_block_count: number;
    border_clip_incident_rate: number;
    whitespace_bloat_rate: number;
    whitelist_intrusion_count: number;
    reading_order_monotonicity?: number | null;
    question_no_gaps: string[];
    page_score: number;
    grade: EvalGrade;
  }>;
  exam_set?: {
    document_id: string;
    document_name: string;
    page_count: number;
    total_regions: number;
    total_entities: number;
    total_relations: number;
    cross_page_entities: number;
    incomplete_entities: number;
    cross_page_gap_safety_rate: number;
    cross_page_boundary_resolution_rate: number;
    completeness_metadata_integrity: number;
    macro_clean_merge_integrity: number;
    page_score_mean: number;
    page_score_min: number;
    page_score_p10: number;
    set_score: number;
    grade: EvalGrade;
    gate_decision: EvalGateDecision;
  } | null;
};

export type EvalReport = {
  schema_version: string;
  eval_id: string;
  task: ProjectTask;
  eval_mode: string;
  profile: EvalProfile;
  evaluated_at: string;
  evaluator: Record<string, unknown>;
  target_info: Record<string, unknown>;
  overall: {
    score: number;
    raw_weighted_score: number;
    severity_penalty: number;
    grade: EvalGrade;
    gate_decision: EvalGateDecision;
    veto_triggered: boolean;
    veto_reasons: string[];
    severity_counts: Record<EvalSeverity, number>;
    visual_pass_rate?: number | null;
    visual_confidence_95?: number[] | null;
  };
  dimensions: DimensionScore[];
  hierarchical_metrics: HierarchicalMetrics;
  gt_benchmark?: Record<string, unknown> | null;
  slices: Record<string, unknown>;
  error_analysis: {
    total_defects: number;
    pareto_taxonomy: Array<{
      code: string;
      name: string;
      group: string;
      count: number;
      s0: number;
      s1: number;
      s2: number;
      s3: number;
      weighted_impact: number;
      share: number;
      cumulative_share: number;
      sample_messages: string[];
    }>;
    root_cause_breakdown: Array<{
      code: string;
      label: string;
      count: number;
      s0_s1_count: number;
      share: number;
      defect_codes: string[];
      system_action: string;
    }>;
  };
  self_audit_calibration: {
    has_original_ack: boolean;
    original_claimed_pass?: boolean | null;
    revision_integrity_pass?: boolean | null;
    calibration_score?: number | null;
    false_confidence_count: number;
    false_confidence_cases: string[];
    validator_recall_rate?: number | null;
    validator_blindspots: string[];
  };
  defects: EvalDefect[];
  evidence: EvidenceRecord[];
  executive_summary: string;
  system_recommendations: Array<{
    root_cause: string;
    title: string;
    action: string;
    related_codes?: string[];
  }>;
  fix_plan?: FixPlan | null;
};

export type ABDiffReport = {
  task: ProjectTask;
  label_a: string;
  label_b: string;
  score_a: number;
  score_b: number;
  score_delta: number;
  grade_a: EvalGrade;
  grade_b: EvalGrade;
  verdict: "IMPROVED" | "REGRESSED" | "NEUTRAL" | "MIXED";
  dimension_deltas: Array<{ key: string; label: string; score_a: number; score_b: number; delta: number }>;
  severity_deltas: Record<string, number>;
  defect_code_migration: Array<{ code: string; name: string; count_a: number; count_b: number; delta: number }>;
  summary: string;
};

export type BatchEvalSummary = {
  task: ProjectTask;
  unit_count: number;
  total_pages_or_images: number;
  total_objects: number;
  pass_count: number;
  pass_rate: number;
  veto_count: number;
  mean_score: number;
  median_score: number;
  min_score: number;
  p10_score: number;
  grade_distribution: Record<string, number>;
  units: Array<{
    eval_id: string;
    name: string;
    score: number;
    grade: EvalGrade;
    gate_decision: EvalGateDecision;
    veto_triggered: boolean;
    severity_counts: Record<EvalSeverity, number>;
  }>;
};
