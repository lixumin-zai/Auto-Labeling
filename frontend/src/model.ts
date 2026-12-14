import type { QuestionDetDocument } from "./services";

export type Point = { x: number; y: number };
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
export type PricingConfig = {
  input_per_m: number;
  output_per_m: number;
  cache_hit_per_m: number;
  currency: string;
};
export type TokenUsage = {
  stage: string;
  model: string;
  prompt_tokens: number;
  uncached_input_tokens: number;
  cached_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  input_cost: number;
  cache_hit_cost: number;
  output_cost: number;
  total_cost: number;
};
export type CostSummary = {
  currency: string;
  pricing: PricingConfig;
  total_calls: number;
  prompt_tokens: number;
  uncached_input_tokens: number;
  cached_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  input_cost: number;
  cache_hit_cost: number;
  output_cost: number;
  total_cost: number;
  calls: TokenUsage[];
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

export function mergeCostSummaries(
  prev: CostSummary | null | undefined,
  next: CostSummary,
): CostSummary {
  if (!prev) return next;
  const round6 = (n: number) => Math.round(n * 1e6) / 1e6;
  return {
    currency: next.currency || prev.currency,
    pricing: next.pricing || prev.pricing,
    total_calls: prev.total_calls + next.total_calls,
    prompt_tokens: prev.prompt_tokens + next.prompt_tokens,
    uncached_input_tokens:
      prev.uncached_input_tokens + next.uncached_input_tokens,
    cached_tokens: prev.cached_tokens + next.cached_tokens,
    completion_tokens: prev.completion_tokens + next.completion_tokens,
    total_tokens: prev.total_tokens + next.total_tokens,
    input_cost: round6(prev.input_cost + next.input_cost),
    cache_hit_cost: round6(prev.cache_hit_cost + next.cache_hit_cost),
    output_cost: round6(prev.output_cost + next.output_cost),
    total_cost: round6(prev.total_cost + next.total_cost),
    calls: [...(prev.calls ?? []), ...(next.calls ?? [])],
  };
}
export type ProjectTask = "grounding" | "question-det";
export type Project = {
  version: 1;
  task?: ProjectTask | null;
  name: string;
  images: ImageRecord[];
  questionDocument?: QuestionDetDocument | null;
  questionProjection?: boolean;
};
export type Tool =
  | "select"
  | "polygon"
  | "point"
  | "line"
  | "brush"
  | "erase"
  | "pan";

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
  { key: "text", label: "文本", subtitle: "图中文字 / 标号区域本身" },
  { key: "region", label: "区域指代", subtitle: "面级多维指代与内部部件" },
  { key: "negative", label: "无目标拒识", subtitle: "不存在或矛盾组合" },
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
    description:
      "图中的文字、字母、数字、标号、刻度值、符号或公式区域本身（与点、线、面同级）",
    examples: ['文本"A"', '电流表的文本"0.6"', '电压表的文本"U"', '文本"乙"'],
    expectedOutput: "仅框选指定文字/标号区域本身的最小紧致包围盒，严禁包含周围物理器件",
    shortHint: "文字 / 标号区域本身",
  },
  {
    key: "basic_category",
    label: "基础类别",
    group: "region",
    geometry: "region",
    description:
      "物体或内部细粒度同类子件的通用名称（全部同类，如整件器具或接线柱；文字本身请用「文本」类别）",
    examples: ["酒精灯", "电流表", "接线柱", "电流表的接线柱"],
    expectedOutput: "覆盖图中（或母体内）全部同类物理实体或细粒度子件实例",
    shortHint: "同类实体 / 细件全召回",
  },
  {
    key: "text_ref",
    label: "文本指代",
    group: "region",
    geometry: "region",
    description:
      "通过图中附带的文字/字母/数字/正负号指代具体实体或内部子件（召回文字本身请用「文本」类别）",
    examples: ["小车A", "开关S₁", "电流表的0.6接线柱", "电池组的正极接线柱"],
    expectedOutput:
      "分割/框选该标号对应的实体或子件本身（如“小车A”标小车、“0.6接线柱”标接线柱，严禁只框文字）",
    shortHint: "借文字定位实体/子件（非文字）",
  },
  {
    key: "state",
    label: "状态",
    group: "region",
    geometry: "region",
    description: "物体或内部部件所处的物理状态、通断状态、盛装关系或动作/受力",
    examples: ["点燃的酒精灯", "断开的刀开关", "向左偏转的电流表指针"],
    expectedOutput: "仅定位符合该物理状态、通断状态、盛装关系或动作/受力条件的目标",
    shortHint: "物理/通断状态 · 受力动作",
  },
  {
    key: "spatial",
    label: "空间与方位",
    group: "region",
    geometry: "region",
    description: "绝对位置或与参照物（含母体内部相对方位）的相对方位，需带有具体参照物",
    examples: ["左边的小球", "小车上的方块", "灯泡L₂底座左侧的接线柱"],
    expectedOutput: "依据具体参照物与相对方位定位宏观实体或内部子件",
    shortHint: "带参照物 / 母体内部方位",
  },
  {
    key: "ordinal",
    label: "序数",
    group: "region",
    geometry: "region",
    description: "空间排列顺序（第N个）或同类特征对比（最……的），同样适用于内部有序子件",
    examples: ["从左数第二个试管", "最高的那支量筒", "电流表从左数第二个接线柱"],
    expectedOutput: "按排序方向或同类比较定位唯一目标（宏观实体或内部子件）",
    shortHint: "第N个 / 最……的",
  },
  {
    key: "part",
    label: "部件级指代",
    group: "region",
    geometry: "region",
    description:
      "指向物体内部或附着的细粒度功能子件/局部组件（如接线柱、正负极、表盘、指针、刀片、灯芯、轮子等）",
    examples: ["电流表的负接线柱", "灯泡L₂的左接线柱", "电流表的表盘", "开关S₁的刀片", "酒精灯的灯芯"],
    expectedOutput: "仅精确分割指定的内部细粒度子部件，严禁包含母体整件物体",
    shortHint: "内部细粒度部件 / 子结构",
  },
  {
    key: "no_target",
    label: "无目标 / 拒识",
    group: "negative",
    geometry: "none",
    description: "画面中根本不存在该物体，或属性/状态组合错误",
    examples: ["绿色的酒精灯", "显微镜（图中未出现）"],
    expectedOutput: "没有任何东西（不关联任何图中元素）",
    shortHint: "预期空输出",
  },
];

export const CATEGORIES = QUERY_TYPES.map((q) => q.label);

export const QUESTION_DET_CATEGORIES = [
  "独立题目",
  "大题引导题干",
  "小题",
  "续接文本",
  "独立选项区",
  "独立/分离配图",
  "独立/分离表格",
  "公共题干/材料",
  "共用配图",
  "共用表格",
  "手写解答",
  "例题/典例",
  "印刷解析/答案",
] as const;

export function getQuerySpec(category: string): QueryTypeSpec {
  const exact = QUERY_TYPES.find(
    (q) => q.label === category || q.key === category,
  );
  if (exact) return exact;
  if ((QUESTION_DET_CATEGORIES as readonly string[]).includes(category)) {
    return {
      key: "basic_category",
      label: category,
      group: "region",
      geometry: "region",
      description: `多页题目框选细粒度类别：${category}`,
      examples: [],
      expectedOutput: "多边形区域与跨页/父子关系绑定",
      shortHint: category,
    };
  }
  // Fallback mapping for legacy category names from older saved projects
  if (category === "空间方位") {
    return QUERY_TYPES.find((q) => q.key === "spatial") ?? QUERY_TYPES[0];
  }
  if (category === "状态动作") {
    return QUERY_TYPES.find((q) => q.key === "state") ?? QUERY_TYPES[0];
  }
  if (category === "文字" || category === "文本区域" || category === "文字区域") {
    return QUERY_TYPES.find((q) => q.key === "text") ?? QUERY_TYPES[0];
  }
  return QUERY_TYPES.find((q) => q.key === "basic_category") ?? QUERY_TYPES[0];
}

export function isNoTargetCategory(category: string): boolean {
  return getQuerySpec(category).key === "no_target";
}

export function getElementGeometry(
  element: Element,
): { kind: "point" | "line" | "region"; badge: string } {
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

export const COLORS = [
  "#10b981",
  "#f59e0b",
  "#6366f1",
  "#0ea5e9",
  "#ec4899",
  "#f97316",
  "#84cc16",
  "#a855f7",
];

export const uid = (): string => {
  if (
    typeof crypto !== "undefined" &&
    typeof crypto.randomUUID === "function"
  ) {
    return crypto.randomUUID();
  }
  if (
    typeof crypto !== "undefined" &&
    typeof crypto.getRandomValues === "function"
  ) {
    const bytes = new Uint8Array(16);
    crypto.getRandomValues(bytes);
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, "0"));
    return `${hex.slice(0, 4).join("")}-${hex.slice(4, 6).join("")}-${hex.slice(6, 8).join("")}-${hex.slice(8, 10).join("")}-${hex.slice(10, 16).join("")}`;
  }
  return "xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx".replace(/[xy]/g, (c) => {
    const r = (Math.random() * 16) | 0;
    return (c === "x" ? r : (r & 0x3) | 0x8).toString(16);
  });
};
const polygon = (coords: number[][]): Shape => ({
  kind: "polygon",
  operation: "add",
  points: coords.map(([x, y]) => ({ x, y })),
});

export function createDemo(): Project {
  return {
    version: 1,
    name: "日常空间",
    images: [
      {
        id: "living-room",
        name: "living_room_01.jpg",
        src: "/images/living-room.jpg",
        width: 1600,
        height: 1200,
        status: "annotating",
        elements: [
          {
            id: "sofa",
            name: "棕色皮质沙发",
            color: COLORS[0],
            visible: true,
            shapes: [
              polygon([
                [1031, 637],
                [1072, 636],
                [1124, 600],
                [1185, 607],
                [1218, 581],
                [1298, 605],
                [1396, 632],
                [1430, 626],
                [1514, 647],
                [1600, 672],
                [1600, 1029],
                [1547, 1038],
                [1553, 1085],
                [1518, 1088],
                [1515, 1042],
                [1249, 1031],
                [1241, 1085],
                [1218, 1083],
                [1216, 1021],
                [1130, 951],
                [1114, 860],
                [1060, 821],
                [1034, 772],
              ]),
            ],
          },
          {
            id: "table",
            name: "圆形木质茶几",
            color: COLORS[1],
            visible: true,
            shapes: [
              polygon([
                [633, 785],
                [647, 770],
                [695, 755],
                [765, 748],
                [833, 744],
                [906, 755],
                [964, 776],
                [984, 795],
                [982, 813],
                [956, 833],
                [955, 899],
                [889, 902],
                [888, 920],
                [831, 922],
                [830, 959],
                [808, 959],
                [807, 925],
                [664, 901],
                [654, 851],
                [649, 832],
                [634, 811],
              ]),
            ],
          },
          {
            id: "chair-front",
            name: "前景白色单椅",
            color: COLORS[2],
            visible: true,
            shapes: [
              polygon([
                [111, 692],
                [159, 696],
                [203, 757],
                [253, 809],
                [319, 800],
                [420, 808],
                [466, 835],
                [476, 893],
                [489, 1059],
                [113, 1157],
                [102, 1016],
                [87, 879],
                [71, 815],
                [78, 743],
                [98, 748],
              ]),
            ],
          },
          {
            id: "chair-back",
            name: "后方白色单椅",
            color: COLORS[3],
            visible: true,
            shapes: [
              polygon([
                [326, 626],
                [473, 606],
                [499, 691],
                [565, 691],
                [609, 704],
                [615, 740],
                [617, 817],
                [582, 821],
                [579, 783],
                [473, 802],
                [465, 837],
                [441, 833],
                [434, 793],
                [321, 756],
                [309, 704],
                [307, 654],
                [324, 650],
              ]),
            ],
          },
          {
            id: "table-center",
            name: "茶几中心点",
            color: COLORS[4],
            visible: true,
            shapes: [
              { kind: "point", operation: "add", points: [{ x: 810, y: 790 }] },
            ],
          },
        ],
        expressions: [
          {
            id: "exp-1",
            text: "白色单椅",
            category: "基础类别",
            elementIds: ["chair-front", "chair-back"],
          },
          {
            id: "exp-2",
            text: "靠近窗户的沙发",
            category: "空间与方位",
            elementIds: ["sofa"],
          },
          {
            id: "exp-3",
            text: "茶几左侧从前数第一把椅子",
            category: "序数",
            elementIds: ["chair-front"],
          },
          {
            id: "exp-4",
            text: "摆放在客厅中央的圆形茶几",
            category: "空间与方位",
            elementIds: ["table"],
          },
          {
            id: "exp-5",
            text: "茶几桌面中心点",
            category: "点",
            elementIds: ["table-center"],
          },
          {
            id: "exp-6",
            text: "画面中的绿色落地灯",
            category: "无目标 / 拒识",
            elementIds: [],
          },
        ],
      },
      ...[
        ["dining-room", "dining_room_02.jpg", 1600, 900],
        ["bedroom", "bedroom_03.jpg", 1600, 1600],
        ["studio", "workspace_04.jpg", 1600, 1068],
        ["reading-corner", "reading_corner_05.jpg", 1600, 900],
        ["kitchen", "kitchen_06.jpg", 1600, 1067],
      ].map(([id, name, width, height]) => ({
        id: id as string,
        name: name as string,
        src: `/images/${id}.jpg`,
        width: width as number,
        height: height as number,
        status: "pending" as const,
        elements: [],
        expressions: [],
      })),
    ],
  };
}

export function drawShape(
  ctx: CanvasRenderingContext2D,
  shape: Shape,
  color = "#fff",
) {
  if (!shape.points.length) return;
  ctx.globalCompositeOperation =
    shape.operation === "subtract" ? "destination-out" : "source-over";
  ctx.fillStyle = color;
  ctx.strokeStyle = color;
  ctx.beginPath();
  if (shape.kind === "point") {
    const p = shape.points[0];
    ctx.arc(p.x, p.y, shape.radius ?? 8, 0, Math.PI * 2);
    ctx.fill();
  } else if (shape.kind === "line") {
    ctx.moveTo(shape.points[0].x, shape.points[0].y);
    shape.points.slice(1).forEach((p) => ctx.lineTo(p.x, p.y));
    ctx.lineWidth = shape.radius ? shape.radius * 2 : 6;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.stroke();
  } else if (shape.kind === "polygon") {
    ctx.moveTo(shape.points[0].x, shape.points[0].y);
    shape.points.slice(1).forEach((p) => ctx.lineTo(p.x, p.y));
    ctx.closePath();
    ctx.fill();
  } else {
    ctx.moveTo(shape.points[0].x, shape.points[0].y);
    shape.points.slice(1).forEach((p) => ctx.lineTo(p.x, p.y));
    ctx.lineWidth = (shape.radius ?? 20) * 2;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    if (shape.points.length === 1) {
      ctx.arc(
        shape.points[0].x,
        shape.points[0].y,
        shape.radius ?? 20,
        0,
        Math.PI * 2,
      );
      ctx.fill();
    } else ctx.stroke();
  }
  ctx.globalCompositeOperation = "source-over";
}

export function makeMask(element: Element, width: number, height: number) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d")!;
  element.shapes.forEach((shape) => {
    if (shape.kind === "polygon" || shape.kind === "stroke") {
      drawShape(ctx, shape);
    }
  });
  return canvas;
}

export function makeExportMask(element: Element, width: number, height: number) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d")!;
  element.shapes.forEach((shape) => drawShape(ctx, shape));
  return canvas;
}

function distToSegment(p: Point, a: Point, b: Point): number {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const lenSq = dx * dx + dy * dy;
  if (lenSq === 0) return Math.hypot(p.x - a.x, p.y - a.y);
  const t = Math.max(0, Math.min(1, ((p.x - a.x) * dx + (p.y - a.y) * dy) / lenSq));
  return Math.hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy));
}

export function hitElement(
  image: ImageRecord,
  point: Point,
  hitRadius = 16,
): string | null {
  // Prefer hitting point / line primitives first since they have smaller footprints.
  for (const element of [...image.elements].reverse()) {
    if (!element.visible) continue;
    for (const shape of element.shapes) {
      if (shape.kind === "point" && shape.points[0]) {
        if (Math.hypot(point.x - shape.points[0].x, point.y - shape.points[0].y) <= hitRadius) {
          return element.id;
        }
      }
      if (shape.kind === "line" && shape.points.length >= 2) {
        for (let i = 0; i < shape.points.length - 1; i++) {
          if (distToSegment(point, shape.points[i], shape.points[i + 1]) <= hitRadius * 0.75) {
            return element.id;
          }
        }
      }
    }
  }
  for (const element of [...image.elements].reverse()) {
    if (!element.visible) continue;
    if (!element.shapes.some((s) => s.kind === "polygon" || s.kind === "stroke")) {
      continue;
    }
    const ctx = makeMask(element, image.width, image.height).getContext("2d")!;
    if (
      ctx.getImageData(
        Math.min(image.width - 1, Math.max(0, Math.round(point.x))),
        Math.min(image.height - 1, Math.max(0, Math.round(point.y))),
        1,
        1,
      ).data[3] > 100
    )
      return element.id;
  }
  return null;
}

const DB_NAME = "grounding-studio-v1";
function openDB(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => req.result.createObjectStore("projects");
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}
export async function loadProject(key: ProjectTask | "current"): Promise<Project | undefined> {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const transaction = db.transaction("projects", "readonly");
    const request = transaction.objectStore("projects").get(key);
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
    transaction.oncomplete = () => db.close();
  });
}
export async function saveProject(task: ProjectTask, project: Project) {
  if (project.task !== task) throw new Error("项目任务不匹配");
  const db = await openDB();
  return new Promise<void>((resolve, reject) => {
    const transaction = db.transaction("projects", "readwrite");
    transaction.objectStore("projects").put(project, task);
    transaction.oncomplete = () => {
      db.close();
      resolve();
    };
    transaction.onerror = () => {
      db.close();
      reject(transaction.error);
    };
  });
}
export function validateProject(value: unknown): value is Project {
  if (!value || typeof value !== "object") return false;
  const p = value as Project;
  if (
    p.version !== 1 ||
    (p.task != null && p.task !== "grounding" && p.task !== "question-det") ||
    typeof p.name !== "string" ||
    !Array.isArray(p.images) ||
    !p.images.length
  )
    return false;
  const ids = new Set<string>();
  if (p.questionProjection && !p.questionDocument) return false;
  if (p.questionDocument) {
    const { pages, relations } = p.questionDocument;
    const regionIds = new Set<string>();
    if (!Array.isArray(pages) || !Array.isArray(relations) ||
      !relations.every((edge) => edge && typeof edge.type === "string") ||
      !pages.every((page, index) => {
        const image = p.images.find((item) => item?.id === page?.image_id);
        if (!image || ids.has(image.id) || page.page_index !== index ||
          image.width !== page.width || image.height !== page.height || !Array.isArray(page.regions)) return false;
        ids.add(image.id);
        return page.regions.every((region) => {
          if (!region?.region_id || regionIds.has(region.region_id)) return false;
          regionIds.add(region.region_id);
          return typeof region.q_label === "string" && typeof region.bind_id === "string" &&
            typeof region.category === "string" && /^#[\da-fA-F]{6}$/.test(region.color) &&
            Array.isArray(region.polygon_norm) && region.polygon_norm.length >= 3 &&
            region.polygon_norm.every((pair) => Array.isArray(pair) && pair.length === 2 && pair.every(Number.isFinite));
        });
      })) return false;
    ids.clear();
  }
  return p.images.every((im) => {
    if (
      !im ||
      typeof im.id !== "string" ||
      ids.has(im.id) ||
      typeof im.name !== "string" ||
      typeof im.src !== "string" ||
      !/^(data:image\/(png|jpeg|webp|gif);base64,|\/images\/)/.test(im.src) ||
      !Number.isFinite(im.width) ||
      !Number.isFinite(im.height) ||
      !Number.isInteger(im.width) ||
      !Number.isInteger(im.height) ||
      im.width < 1 ||
      im.height < 1 ||
      im.width * im.height > 48000000 ||
      !["pending", "annotating", "done"].includes(im.status) ||
      !Array.isArray(im.elements) ||
      !Array.isArray(im.expressions)
    )
      return false;
    ids.add(im.id);
    const elementIds = new Set(im.elements.map((e) => e.id));
    if (elementIds.size !== im.elements.length) return false;
    return (
      im.elements.every(
        (e) =>
          e &&
          typeof e.id === "string" &&
          typeof e.name === "string" &&
          /^#[\da-fA-F]{6}$/.test(e.color) &&
          typeof e.visible === "boolean" &&
          Array.isArray(e.shapes) &&
          e.shapes.every(
            (s) =>
              ["polygon", "stroke", "point", "line"].includes(s.kind) &&
              ["add", "subtract"].includes(s.operation) &&
              Array.isArray(s.points) &&
              s.points.length >=
                (s.kind === "polygon" ? 3 : s.kind === "line" ? 2 : 1) &&
              s.points.every(
                (pt) => pt && Number.isFinite(pt.x) && Number.isFinite(pt.y),
              ) &&
              (s.kind !== "stroke" ||
                (Number.isFinite(s.radius) && s.radius! > 0)),
          ),
      ) &&
      im.expressions.every(
        (e) =>
          e &&
          typeof e.id === "string" &&
          typeof e.text === "string" &&
          typeof e.category === "string" &&
          Array.isArray(e.elementIds) &&
          e.elementIds.every((id) => elementIds.has(id)),
      )
    );
  });
}
