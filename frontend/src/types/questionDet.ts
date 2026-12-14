import type { CostSummary } from "./common";
import type { ImageRecord, Project } from "./grounding";

export type QuestionDetTool = "select" | "polygon" | "pan";
export type QuestionDetViewMode = "fine" | "macro";

export type QuestionDetPolicy = {
  split_sub_questions: boolean;
  split_handwriting: boolean;
  include_examples: boolean;
  include_printed_solutions: boolean;
  split_shared_materials: boolean;
  split_cloze_items: boolean;
  enable_cross_page: boolean;
  fragment_order_rule: "reference_hybrid" | "logical_first" | "spatial";
  macro_include_handwriting: boolean;
};

export const DEFAULT_QUESTION_DET_POLICY: QuestionDetPolicy = {
  split_sub_questions: true,
  split_handwriting: true,
  include_examples: true,
  include_printed_solutions: true,
  split_shared_materials: true,
  split_cloze_items: true,
  enable_cross_page: true,
  fragment_order_rule: "reference_hybrid",
  macro_include_handwriting: true,
};

export type QuestionSpec = { key: string; label: string; description: string };

export type QuestionSchema = {
  schema_version: string;
  categories: QuestionSpec[];
  relations: QuestionSpec[];
  completeness_statuses: QuestionSpec[];
  policy_defaults: QuestionDetPolicy;
};

export const FALLBACK_QUESTION_SCHEMA: QuestionSchema = {
  schema_version: "1.0",
  categories: [
    { key: "question", label: "独立题目", description: "完整单题" },
    { key: "question_stem", label: "大题引导题干", description: "含小题的大题题干" },
    { key: "sub_question", label: "小题", description: "大题下属小题" },
    { key: "continuation", label: "续接文本", description: "跨栏或跨页续接片段" },
    { key: "options", label: "独立选项区", description: "分离排列的选项区域" },
    { key: "figure", label: "独立/分离配图", description: "与题干分离的题目配图" },
    { key: "table", label: "独立/分离表格", description: "与题干分离的题目表格" },
    { key: "shared_stem", label: "公共题干/材料", description: "多题共享的阅读/完形/材料" },
    { key: "shared_figure", label: "共用配图", description: "多题共享的配图" },
    { key: "shared_table", label: "共用表格", description: "多题共享的表格" },
    { key: "handwritten_answer", label: "手写解答", description: "学生手写过程/作答" },
    { key: "example_question", label: "例题/典例", description: "教辅例题" },
    { key: "printed_solution", label: "印刷解析/答案", description: "印刷体解答/解析" },
  ],
  relations: [
    { key: "sub_question_of", label: "属于大题小题", description: "小题 → 大题题干" },
    { key: "figure_of", label: "题目配图", description: "分离配图/表格 → 所属题目" },
    { key: "uses_shared_stem", label: "引用公共题干", description: "题目 → 公共材料" },
    { key: "uses_shared_figure", label: "引用共用配图", description: "题目 → 共用图/表" },
    { key: "handwriting_of", label: "对应手写解答", description: "手写解答 → 对应题目" },
    { key: "solution_of", label: "对应印刷解析", description: "印刷解析 → 对应例题/题目" },
    { key: "continuation_of", label: "跨栏/跨页续接", description: "后段 → 前段" },
    { key: "part_of", label: "同题组成部分", description: "碎片 → 所属实体" },
  ],
  completeness_statuses: [
    { key: "complete", label: "完整", description: "题目内容完整" },
    { key: "incomplete_head", label: "缺头/缺前半段", description: "跨页前页缺失" },
    { key: "incomplete_tail", label: "缺尾/缺后半段", description: "跨页后页缺失" },
    { key: "incomplete_cropped", label: "边缘裁切残缺", description: "拍摄/扫描边缘被切" },
    { key: "incomplete_missing_ref", label: "缺少引用材料/配图", description: "引用了页外未出现的图/材料" },
    { key: "incomplete_orphan_figure", label: "孤立配图", description: "无对应题干的配图" },
    { key: "incomplete_occluded", label: "遮挡/污损残缺", description: "被遮挡或模糊不可读" },
  ],
  policy_defaults: DEFAULT_QUESTION_DET_POLICY,
};

export const LAYOUT_LABELS: Record<string, string> = {
  single_column: "单栏",
  double_column: "双栏",
  triple_column: "三栏",
  mixed: "混合分栏",
  double_spread: "双页对开",
  non_question: "非题页",
};

export type QuestionDetRegion = {
  region_id: string;
  page_index: number;
  q_label: string;
  bind_id: string;
  root_bind_id: string;
  parent_bind_id?: string | null;
  category: string;
  polygon_norm: [number, number][];
  polygon_px: [number, number][];
  bbox_norm: [number, number, number, number];
  bbox_px: [number, number, number, number];
  part_index: number;
  part_total: number;
  column_index: number;
  printed_no?: string | null;
  figure_caption?: string | null;
  shared_scope_hint?: string | null;
  completeness: string;
  incomplete_reason?: string | null;
  color: string;
  first_line_snippet?: string;
  last_line_snippet?: string;
};

export type QuestionDetEntity = {
  bind_id: string;
  root_bind_id: string;
  parent_bind_id?: string | null;
  q_label: string;
  entity_kind: string;
  primary_category: string;
  printed_no?: string | null;
  color: string;
  page_indices: number[];
  is_cross_page: boolean;
  is_cross_column: boolean;
  has_detached_figure: boolean;
  has_handwriting: boolean;
  sub_question_bind_ids: string[];
  shared_material_bind_ids: string[];
  handwriting_bind_ids: string[];
  figure_region_ids: string[];
  solution_bind_ids: string[];
  completeness: string;
  incomplete_reason?: string | null;
  region_refs: {
    page_index: number;
    region_id: string;
    part_index: number;
    category: string;
  }[];
  first_line_snippet?: string;
  last_line_snippet?: string;
};

export type QuestionDetRelation = {
  relation_id: string;
  type: string;
  source_bind_id: string;
  target_bind_id: string;
  source_region_id?: string | null;
  target_region_id?: string | null;
  cross_page: boolean;
  note?: string;
};

export type QuestionDetPageAnnotation = {
  review_status?: ImageRecord["status"];
  page_index: number;
  image_id: string;
  image_name: string;
  width: number;
  height: number;
  printed_page_no?: string | null;
  layout_type: string;
  column_splits_norm: number[];
  section_titles: string[];
  regions: QuestionDetRegion[];
};

export type QuestionDetMacroBox = {
  box_id: string;
  page_index: number;
  root_bind_id: string;
  q_label: string;
  display_tag: string;
  entity_kind: string;
  color: string;
  bbox_norm?: [number, number, number, number];
  polygon_norm?: [number, number][];
  is_cross_page: boolean;
  completeness: string;
};

export type QuestionDetDocument = {
  schema_version: string;
  document_id: string;
  document_name: string;
  policy: QuestionDetPolicy;
  pages: QuestionDetPageAnnotation[];
  entities: QuestionDetEntity[];
  relations: QuestionDetRelation[];
  macro_boxes: QuestionDetMacroBox[];
};

export type QuestionDetValidationIssue = {
  severity: "error" | "warning";
  code: string;
  page_index?: number | null;
  region_id?: string | null;
  bind_id?: string | null;
  bbox_norm?: [number, number, number, number] | null;
  message: string;
};

export type QuestionDetValidationReport = {
  passed: boolean;
  error_count: number;
  warning_count: number;
  total_pages: number;
  total_regions: number;
  total_entities: number;
  total_relations: number;
  cross_page_entities: number;
  incomplete_entities: number;
  issues: QuestionDetValidationIssue[];
};

export type QuestionDetRunResult = {
  document: QuestionDetDocument;
  validation: QuestionDetValidationReport;
  overview_macro_image?: string | null;
  overview_fine_image?: string | null;
  studio_project?: Project;
  stages: {
    stage: string;
    label: string;
    status: string;
    duration_ms: number;
    summary: string;
  }[];
  repair_count?: number;
  cross_page_decisions?: {
    prev_page: number;
    next_page: number;
    pages_continuous: boolean;
    merged_count: number;
    discontinuity_reason?: string | null;
  }[];
  cost?: CostSummary | null;
};
