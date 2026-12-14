import type { CostSummary, Point, ProjectTask } from "./common";
import type { QuestionDetDocument } from "./questionDet";

export type LineKind = "segment" | "line" | "path";

export type Shape = {
  kind: "polygon" | "stroke" | "point" | "line";
  points: Point[];
  operation: "add" | "subtract";
  radius?: number;
  lineKind?: LineKind;
};

export type Element = {
  id: string;
  name: string;
  color: string;
  visible: boolean;
  shapes: Shape[];
};

export type Expression = {
  id: string;
  text: string;
  category: string;
  elementIds: string[];
};

export type ImageRecord = {
  id: string;
  name: string;
  src: string;
  width: number;
  height: number;
  status: "pending" | "annotating" | "done";
  description?: string;
  cost?: CostSummary | null;
  elements: Element[];
  expressions: Expression[];
};

export type Project = {
  version: 1;
  task?: ProjectTask | null;
  name: string;
  images: ImageRecord[];
  questionDocument?: QuestionDetDocument | null;
  questionProjection?: boolean;
};

export type GroundingTool =
  | "select"
  | "polygon"
  | "point"
  | "line"
  | "brush"
  | "erase"
  | "sam"
  | "pan";

export type SamPoint = { x: number; y: number; label: 0 | 1 };

export type QueryTypeKey =
  | "point"
  | "line"
  | "text"
  | "basic_category"
  | "text_ref"
  | "state"
  | "spatial"
  | "ordinal"
  | "part"
  | "no_target";

export type QueryGroupKey = "geometry" | "text" | "region" | "negative";
export type QueryGeometry = "point" | "line" | "region" | "none";

export type QueryTypeSpec = {
  key: QueryTypeKey;
  label: string;
  group: QueryGroupKey;
  geometry: QueryGeometry;
  description: string;
  examples: string[];
  expectedOutput: string;
  shortHint: string;
};

export const QUERY_GROUPS: {
  key: QueryGroupKey;
  label: string;
  subtitle: string;
}[] = [
  { key: "geometry", label: "几何图元", subtitle: "点与线路径定位" },
  { key: "text", label: "文本", subtitle: "文字与标号区域本身" },
  { key: "region", label: "区域指代", subtitle: "面级多维指代与内部部件" },
  { key: "negative", label: "无目标拒识", subtitle: "不存在或属性矛盾" },
];

export const QUERY_TYPES: QueryTypeSpec[] = [
  {
    key: "point",
    label: "点",
    group: "geometry",
    geometry: "point",
    description: "具体的点（几何顶点、交点、标注点、受力作用点等）",
    examples: ["点A", "直线l与圆O的交点"],
    expectedOutput: "精确定位到单个目标点坐标",
    shortHint: "具体点 / 交点",
  },
  {
    key: "line",
    label: "线",
    group: "geometry",
    geometry: "line",
    description: "线段（Segment）、直线（Line）或曲线路径（Path）",
    examples: ["线段AB", "直线l", "光线传播路径"],
    expectedOutput: "按线段 / 直线 / 曲线描出对应路径",
    shortHint: "线段 · Line · Path",
  },
  {
    key: "text",
    label: "文本",
    group: "text",
    geometry: "region",
    description: "图中的文字、字母、数字、标号、刻度值、符号或公式区域本身",
    examples: ['文本"A"', '电流表的文本"0.6"', '文本"U"'],
    expectedOutput: "仅框选指定文字/标号区域本身，不含物理器件",
    shortHint: "文字/标号区域本身",
  },
  {
    key: "basic_category",
    label: "基础类别",
    group: "region",
    geometry: "region",
    description: "物体或内部细粒度同类子件的通用名称（全部同类实例）",
    examples: ["酒精灯", "电流表", "接线柱"],
    expectedOutput: "覆盖图中全部同类物理实体或细粒度子件实例",
    shortHint: "同类实体/细件全召回",
  },
  {
    key: "text_ref",
    label: "文本指代",
    group: "region",
    geometry: "region",
    description: "借图中附带文字/字母/数字指代物理实体或内部子件（非文字本身）",
    examples: ["小车A", "开关S₁", "电流表的0.6接线柱"],
    expectedOutput: "分割/框选该标号对应的物理实体或子件本身",
    shortHint: "借标号定位实体",
  },
  {
    key: "state",
    label: "状态",
    group: "region",
    geometry: "region",
    description: "物体或内部部件的物理状态、通断状态、盛装关系或动作受力",
    examples: ["点燃的酒精灯", "断开的刀开关", "向左偏转的指针"],
    expectedOutput: "仅定位符合状态条件的实体或部件",
    shortHint: "物理/通断状态",
  },
  {
    key: "spatial",
    label: "空间与方位",
    group: "region",
    geometry: "region",
    description: "绝对位置或带具体参照物（含母体内部相对方位）的空间指代",
    examples: ["左边的小球", "小车上的方块", "灯泡底座左侧接线柱"],
    expectedOutput: "依据具体参照物与方位定位目标",
    shortHint: "参照物相对方位",
  },
  {
    key: "ordinal",
    label: "序数",
    group: "region",
    geometry: "region",
    description: "空间排列顺序（第N个）或同类特征对比（最……的）",
    examples: ["从左数第二个试管", "最高的那支量筒"],
    expectedOutput: "按排序方向或比较条件定位唯一目标",
    shortHint: "第N个 / 最……的",
  },
  {
    key: "part",
    label: "部件级指代",
    group: "region",
    geometry: "region",
    description: "物体内部或附着的细粒度功能子件/局部组件",
    examples: ["电流表的负接线柱", "开关的刀片", "酒精灯的灯芯"],
    expectedOutput: "仅精确分割指定内部子部件，不含母体整体",
    shortHint: "内部细粒度部件",
  },
  {
    key: "no_target",
    label: "无目标 / 拒识",
    group: "negative",
    geometry: "none",
    description: "画面中不存在该物体，或属性/状态组合错误",
    examples: ["绿色的酒精灯", "显微镜（未出现）"],
    expectedOutput: "空关联（不绑定任何图元）",
    shortHint: "预期空输出",
  },
];

export const CATEGORIES = QUERY_TYPES.map((q) => q.label);

export function getQuerySpec(category: string): QueryTypeSpec {
  const exact = QUERY_TYPES.find((q) => q.label === category || q.key === category);
  if (exact) return exact;
  if (category === "空间方位") return QUERY_TYPES.find((q) => q.key === "spatial")!;
  if (category === "状态动作") return QUERY_TYPES.find((q) => q.key === "state")!;
  if (["文字", "文本区域", "文字区域"].includes(category)) {
    return QUERY_TYPES.find((q) => q.key === "text")!;
  }
  return QUERY_TYPES.find((q) => q.key === "basic_category")!;
}

export function isNoTargetCategory(category: string): boolean {
  return getQuerySpec(category).key === "no_target";
}

export function getElementGeometry(element: Element): {
  kind: "point" | "line" | "region";
  badge: string;
} {
  const first = element.shapes[0];
  if (!first) return { kind: "region", badge: "区域" };
  if (first.kind === "point") return { kind: "point", badge: "点" };
  if (first.kind === "line") {
    const lk = first.lineKind ?? "segment";
    return {
      kind: "line",
      badge: lk === "line" ? "直线" : lk === "path" ? "曲线" : "线段",
    };
  }
  return { kind: "region", badge: "区域" };
}

export type HarnessVerificationIssue = {
  query_id: string;
  query: string;
  severity: "error" | "warning";
  code: string;
  message: string;
};

export type HarnessVerification = {
  passed: boolean;
  total_queries: number;
  valid_queries: number;
  dropped_queries: number;
  warning_count: number;
  error_count: number;
  vlm_verified: boolean;
  issues: HarnessVerificationIssue[];
};

export type HarnessRunResult = {
  mode: "agent_loop";
  stop_reason: "finished" | "max_turns" | "budget_exceeded" | "no_tool_calls";
  description: {
    summary: string;
    domain: string;
    key_objects: string[];
    text_labels: string[];
    spatial_relations: string[];
  };
  description_text: string;
  repair_count: number;
  preview_image?: string | null;
  verification: HarnessVerification;
  cost: CostSummary;
  tool_stats: Record<string, number>;
  elements: Element[];
  expressions: Expression[];
};

export type GroundingRunConfig = {
  model?: string;
  verifierModel?: string;
  queryTypes?: QueryTypeKey[];
  extraInstruction?: string;
  maxQueries?: number;
  maxTurns?: number;
  maxCostCny?: number;
  enableSam2?: boolean;
  enableSegmentImage?: boolean;
  enableCodeExec?: boolean;
  enableVlmPolygon?: boolean;
  enableCropZoom?: boolean;
  enableImageTools?: boolean;
  enableVisualInspect?: boolean;
  enableIndependentVerify?: boolean;
};
