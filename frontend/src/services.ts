import JSZip from "jszip";
import { makeExportMask, uid } from "./model";
import type {
  CostSummary,
  Element,
  Expression,
  ImageRecord,
  Project,
  QueryTypeKey,
  Shape,
} from "./model";
import type { SamPoint } from "./AnnotationCanvas";

export type Settings = {
  apiUrl: string;
  samUrl: string;
  segmentImageUrl: string;
  refdetUrl: string;
  refdetApiKey: string;
  refdetModel: string;
  syncEnabled: boolean;
};

export const defaultSettings: Settings = {
  apiUrl: "/api",
  samUrl: "",
  segmentImageUrl: "",
  refdetUrl: "",
  refdetApiKey: "",
  refdetModel: "",
  syncEnabled: false,
};

export function getSettings(): Settings {
  try {
    const merged: Settings = {
      ...defaultSettings,
      ...JSON.parse(localStorage.getItem("grounding-settings") ?? "{}"),
    };
    // Clear legacy default "gpt-4o" when no custom refdetUrl is set so backend .env REFDET_MODEL takes effect.
    if (!merged.refdetUrl && merged.refdetModel === "gpt-4o") {
      merged.refdetModel = "";
    }
    return merged;
  } catch {
    return defaultSettings;
  }
}

export async function requestAPI(
  settings: Settings,
  path: string,
  init?: RequestInit,
  timeoutMs = 90000,
) {
  const response = await fetch(`${settings.apiUrl.replace(/\/$/, "")}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...init?.headers },
    signal: AbortSignal.timeout(timeoutMs),
  });
  if (!response.ok) {
    let message = `服务请求失败 (${response.status})`;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") message = body.detail;
    } catch {
      /* use HTTP status */
    }
    throw new Error(message);
  }
  return response.json();
}

export async function predictMask(
  settings: Settings,
  image: ImageRecord,
  points: SamPoint[],
  box: [number, number, number, number] | null,
): Promise<Shape[]> {
  const dataUrl = await imageAsDataURL(image.src);
  const body = await requestAPI(settings, "/inference/sam", {
    method: "POST",
    body: JSON.stringify({
      image: dataUrl,
      image_width: image.width,
      image_height: image.height,
      points: points.map((p) => ({ x: p.x, y: p.y, label: p.label })),
      box,
      service_url: settings.samUrl || undefined,
    }),
  }, 330000);
  if (
    !Array.isArray(body.polygons) ||
    !body.polygons.length ||
    !body.polygons.every(
      (polygon: unknown) =>
        Array.isArray(polygon) &&
        polygon.length >= 3 &&
        polygon.every(
          (p: unknown) =>
            Array.isArray(p) && p.length === 2 && p.every(Number.isFinite),
        ),
    )
  )
    throw new Error("SAM 返回结果中没有有效的多边形，请检查服务协议。");
  const toShape = (polygon: number[][], operation: "add" | "subtract"): Shape => ({
    kind: "polygon",
    operation,
    points: polygon.map(([x, y]) => ({
      x: Math.max(0, Math.min(image.width, x)),
      y: Math.max(0, Math.min(image.height, y)),
    })),
  });
  const area = (p: number[][]) => Math.abs(p.reduce((sum, [x, y], i) => {
    const [nx, ny] = p[(i + 1) % p.length];
    return sum + x * ny - nx * y;
  }, 0));
  return (body.polygons as number[][][])
    .map((polygon, i) => ({ polygon, holes: (body.polygon_holes?.[i] ?? []) as number[][][] }))
    .sort((a, b) => area(b.polygon) - area(a.polygon))
    .flatMap(({ polygon, holes }) => [toShape(polygon, "add"), ...holes.map(h => toShape(h, "subtract"))]);
}

export type HarnessStageTrace = {
  stage: string;
  label: string;
  status: "completed" | "skipped" | "degraded" | "failed";
  duration_ms: number;
  summary: string;
};

export type HarnessVerification = {
  passed: boolean;
  total_queries: number;
  valid_queries: number;
  dropped_queries: number;
  warning_count: number;
  error_count: number;
  vlm_verified: boolean;
  issues: {
    query_id: string;
    query: string;
    severity: "error" | "warning";
    code: string;
    message: string;
  }[];
};

export type AgentToolCallTrace = {
  name: string;
  args_summary: string;
  ok: boolean;
  result_summary: string;
  duration_ms: number;
  has_visual_feedback: boolean;
};

export type AgentTurnTrace = {
  turn: number;
  assistant_note: string;
  tool_calls: AgentToolCallTrace[];
  duration_ms: number;
  turn_cost: number;
  cumulative_cost: number;
  prompt_tokens: number;
  cached_tokens: number;
  completion_tokens: number;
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
  stages: HarnessStageTrace[];
  agent_turns: AgentTurnTrace[];
  repair_count: number;
  preview_image?: string | null;
  verification: HarnessVerification;
  cost: CostSummary;
  tool_stats: Record<string, number>;
  elements: Element[];
  expressions: Expression[];
};

export type PlannedQueryBrief = {
  query_id: string;
  query_type: QueryTypeKey;
  category: string;
  query: string;
};

export type HarnessStreamEvent =
  | {
      type: "start";
      image: { id: string; name: string; width: number; height: number };
      max_turns: number;
      max_cost_cny: number;
      pricing: CostSummary["pricing"];
      model: string;
    }
  | {
      type: "turn_start";
      turn: number;
      max_turns: number;
      cumulative_cost: number;
    }
  | {
      type: "assistant_delta";
      turn: number;
      channel: "reasoning" | "content" | "tool_args";
      delta: string;
      tool_index?: number;
      tool_name?: string;
    }
  | {
      type: "assistant_response";
      turn: number;
      assistant_note: string;
      tool_count: number;
      turn_cost: number;
      cumulative_cost: number;
      prompt_tokens: number;
      uncached_input_tokens: number;
      cached_tokens: number;
      completion_tokens: number;
      total_tokens: number;
    }
  | {
      type: "tool_start";
      turn: number;
      call_index: number;
      call_id: string;
      name: string;
      args_summary: string;
    }
  | {
      type: "tool_end";
      turn: number;
      call_index: number;
      call_id: string;
      name: string;
      args_summary: string;
      ok: boolean;
      result_summary: string;
      duration_ms: number;
      has_visual_feedback: boolean;
      planned_count: number;
      annotated_count: number;
      repair_count: number;
      description_text?: string;
      domain?: string;
      planned_queries?: PlannedQueryBrief[];
      query_id?: string;
      annotated_query_ids?: string[];
      is_repair?: boolean;
      visual_preview?: string;
    }
  | {
      type: "turn_end";
      turn: number;
      trace: AgentTurnTrace;
      planned_count: number;
      annotated_count: number;
      repair_count: number;
    }
  | {
      type: "budget_reached";
      turn: number;
      cumulative_cost: number;
      max_cost_cny: number;
    }
  | {
      type: "result";
      result: HarnessRunResult;
    }
  | {
      type: "error";
      message: string;
    };

export type ModelPreset = {
  id: string;
  label: string;
  provider: string;
  capabilities: string;
  context_window: string;
  max_output: string;
  native_currency: "CNY" | "USD";
  native_input_per_m: number;
  native_output_per_m: number;
  native_cache_hit_per_m: number;
  usd_to_cny_rate: number;
  pricing: CostSummary["pricing"];
  is_default: boolean;
};

export type ModelCatalog = {
  default_model: string;
  usd_to_cny_rate: number;
  currency: string;
  models: ModelPreset[];
};

export const DEFAULT_MODEL_CATALOG: ModelCatalog = {
  default_model: "doubao-seed-2-1-pro-260915",
  usd_to_cny_rate: 6.7,
  currency: "CNY",
  models: [
    {
      id: "doubao-seed-2-1-pro-260915",
      label: "豆包 Seed 2.1 Pro",
      provider: "火山引擎 / Doubao",
      capabilities: "全模态 · 视觉工具调用",
      context_window: "256K",
      max_output: "32K",
      native_currency: "CNY",
      native_input_per_m: 4.8,
      native_output_per_m: 24.0,
      native_cache_hit_per_m: 1.2,
      usd_to_cny_rate: 6.7,
      pricing: {
        input_per_m: 4.8,
        output_per_m: 24.0,
        cache_hit_per_m: 1.2,
        currency: "CNY",
      },
      is_default: true,
    },
    {
      id: "gemini-4-hydrogen",
      label: "Gemini 4 Hydrogen",
      provider: "Google / Gemini",
      capabilities: "全模态",
      context_window: "1M",
      max_output: "64K",
      native_currency: "USD",
      native_input_per_m: 1.05,
      native_output_per_m: 5.25,
      native_cache_hit_per_m: 0.053,
      usd_to_cny_rate: 6.7,
      pricing: {
        input_per_m: 7.035,
        output_per_m: 35.175,
        cache_hit_per_m: 0.3551,
        currency: "CNY",
      },
      is_default: false,
    },
  ],
};

export async function fetchModelCatalog(
  settings: Settings,
): Promise<ModelCatalog> {
  const body = await requestAPI(settings, "/models", undefined, 10000);
  if (!Array.isArray(body.models) || !body.models.length) {
    return DEFAULT_MODEL_CATALOG;
  }
  return body as ModelCatalog;
}

export type HarnessRunOptions = {
  model?: string;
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
  enableVisualInspect?: boolean;
};

function buildHarnessPayload(
  settings: Settings,
  image: ImageRecord,
  dataUrl: string,
  options: HarnessRunOptions,
) {
  return {
    image: dataUrl,
    image_width: image.width,
    image_height: image.height,
    image_name: image.name,
    query_types:
      options.queryTypes && options.queryTypes.length
        ? options.queryTypes
        : undefined,
    extra_instruction: options.extraInstruction ?? "",
    max_queries: options.maxQueries ?? 24,
    max_turns: options.maxTurns ?? 12,
    max_cost_cny: options.maxCostCny ?? 1.0,
    enable_sam2: options.enableSam2 ?? true,
    enable_segment_image: options.enableSegmentImage ?? true,
    enable_code_exec: options.enableCodeExec ?? true,
    enable_vlm_polygon: options.enableVlmPolygon ?? true,
    enable_crop_zoom: options.enableCropZoom ?? true,
    enable_visual_inspect: options.enableVisualInspect ?? true,
    base_url: settings.refdetUrl || undefined,
    api_key: settings.refdetApiKey || undefined,
    model: options.model || settings.refdetModel || undefined,
    sam2_url: settings.samUrl || undefined,
    segment_image_url: settings.segmentImageUrl || undefined,
    color_offset: image.elements.length,
  };
}

export async function runAutoLabelHarness(
  settings: Settings,
  image: ImageRecord,
  options: HarnessRunOptions,
): Promise<HarnessRunResult> {
  const dataUrl = await imageAsDataURL(image.src);
  const body = await requestAPI(
    settings,
    "/harness/auto-label",
    {
      method: "POST",
      body: JSON.stringify(buildHarnessPayload(settings, image, dataUrl, options)),
    },
    360000,
  );
  if (!Array.isArray(body.elements) || !Array.isArray(body.expressions)) {
    throw new Error("自动标注 Harness 返回格式无效。");
  }
  return body as HarnessRunResult;
}

export async function streamAutoLabelHarness(
  settings: Settings,
  image: ImageRecord,
  options: HarnessRunOptions,
  onEvent: (event: HarnessStreamEvent) => void,
  signal?: AbortSignal,
): Promise<HarnessRunResult> {
  const dataUrl = await imageAsDataURL(image.src);
  const response = await fetch(
    `${settings.apiUrl.replace(/\/$/, "")}/harness/auto-label/stream`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(buildHarnessPayload(settings, image, dataUrl, options)),
      signal,
    },
  );
  if (!response.ok) {
    let message = `服务请求失败 (${response.status})`;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") message = body.detail;
    } catch {
      /* fallback to HTTP status */
    }
    throw new Error(message);
  }
  if (!response.body) {
    throw new Error("当前浏览器不支持流式响应，请升级浏览器。");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let finalResult: HarnessRunResult | null = null;

  const processLine = (line: string) => {
    const trimmed = line.trim();
    if (!trimmed) return;
    const evt = JSON.parse(trimmed) as HarnessStreamEvent;
    onEvent(evt);
    if (evt.type === "error") {
      throw new Error(evt.message || "自动标注 Agent 执行失败");
    }
    if (evt.type === "result") {
      finalResult = evt.result;
    }
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let nl = buffer.indexOf("\n");
      while (nl !== -1) {
        const line = buffer.slice(0, nl);
        buffer = buffer.slice(nl + 1);
        processLine(line);
        nl = buffer.indexOf("\n");
      }
    }
    buffer += decoder.decode();
    if (buffer.trim()) {
      processLine(buffer);
    }
  } finally {
    reader.releaseLock();
  }

  if (!finalResult) {
    throw new Error("自动标注流已结束，但未收到最终标注结果。");
  }
  return finalResult;
}

export function downloadTextFile(filename: string, content: string) {
  download(new Blob([content], { type: "text/plain;charset=utf-8" }), filename);
}

export async function runRefDetInference(
  settings: Settings,
  image: ImageRecord,
  queryTypes?: QueryTypeKey[],
  extraInstruction = "",
): Promise<{ elements: Element[]; expressions: Expression[] }> {
  const dataUrl = await imageAsDataURL(image.src);
  const body = await requestAPI(settings, "/inference/refdet", {
    method: "POST",
    body: JSON.stringify({
      image: dataUrl,
      image_width: image.width,
      image_height: image.height,
      query_types: queryTypes && queryTypes.length ? queryTypes : undefined,
      extra_instruction: extraInstruction,
      base_url: settings.refdetUrl || undefined,
      api_key: settings.refdetApiKey || undefined,
      model: settings.refdetModel || undefined,
      color_offset: image.elements.length,
    }),
  });
  if (!Array.isArray(body.elements) || !Array.isArray(body.expressions)) {
    throw new Error("RefDet 返回格式无效。");
  }
  return {
    elements: body.elements as Element[],
    expressions: body.expressions as Expression[],
  };
}

async function imageAsDataURL(src: string): Promise<string> {
  if (src.startsWith("data:")) return src;
  const response = await fetch(src);
  if (!response.ok) throw new Error("无法读取图像文件");
  return blobAsDataURL(await response.blob());
}

export function blobAsDataURL(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result as string);
    reader.onerror = () => reject(new Error("读取文件失败"));
    reader.readAsDataURL(blob);
  });
}

export async function readImage(file: File): Promise<ImageRecord> {
  const src = await blobAsDataURL(file);
  const dimensions = await new Promise<{ width: number; height: number }>(
    (resolve, reject) => {
      const image = new Image();
      image.onload = () =>
        resolve({ width: image.naturalWidth, height: image.naturalHeight });
      image.onerror = () => reject(new Error(`无法读取 ${file.name}`));
      image.src = src;
    },
  );
  if (dimensions.width * dimensions.height > 48000000)
    throw new Error(`${file.name} 超过 4800 万像素，请缩小后导入。`);
  return {
    id: uid(),
    name: file.name,
    src,
    ...dimensions,
    status: "pending",
    elements: [],
    expressions: [],
  };
}

export async function exportProject(
  project: Project,
  format: "zip" | "json",
  includeMasks: boolean,
  onProgress: (n: number) => void,
) {
  const portable: Project = structuredClone(project);
  for (let i = 0; i < portable.images.length; i++) {
    portable.images[i].src = await imageAsDataURL(portable.images[i].src);
    onProgress(Math.round(((i + 1) / portable.images.length) * 40));
  }
  if (format === "json") {
    download(
      new Blob([JSON.stringify(portable, null, 2)], {
        type: "application/json",
      }),
      `${project.name}-project.json`,
    );
    return;
  }
  const zip = new JSZip();
  zip.file("project.json", JSON.stringify(portable, null, 2));
  const images = project.images.map((image) => ({
    id: image.id,
    file_name: image.name,
    width: image.width,
    height: image.height,
    status: image.status,
    description: image.description ?? "",
    cost: image.cost ?? undefined,
    elements: image.elements.map((e) => ({
      id: e.id,
      name: e.name,
      color: e.color,
      shapes: e.shapes,
      mask: includeMasks ? `masks/${image.id}/${e.id}.png` : undefined,
    })),
    expressions: image.expressions,
  }));
  const descEntries: string[] = [];
  for (const im of project.images) {
    if (im.description && im.description.trim()) {
      zip.file(`descriptions/${im.id}.txt`, im.description.trim() + "\n");
      descEntries.push(`# ${im.name}\n${im.description.trim()}`);
    }
  }
  if (descEntries.length) {
    zip.file("descriptions.txt", descEntries.join("\n\n---\n\n") + "\n");
  }
  zip.file(
    "annotations.json",
    JSON.stringify(
      {
        version: 1,
        coordinate_system: "image_pixels",
        task: "referring_segmentation",
        images,
      },
      null,
      2,
    ),
  );
  if (includeMasks) {
    for (const image of project.images) {
      for (const element of image.elements) {
        const mask = makeExportMask(element, image.width, image.height);
        const ctx = mask.getContext("2d")!;
        const pixels = ctx.getImageData(0, 0, image.width, image.height);
        for (let j = 0; j < pixels.data.length; j += 4) {
          const v = pixels.data[j + 3] >= 128 ? 255 : 0;
          pixels.data[j] = v;
          pixels.data[j + 1] = v;
          pixels.data[j + 2] = v;
          pixels.data[j + 3] = 255;
        }
        ctx.putImageData(pixels, 0, 0);
        const blob = await new Promise<Blob>((resolve, reject) =>
          mask.toBlob(
            (b) => (b ? resolve(b) : reject(new Error("Mask 导出失败"))),
            "image/png",
          ),
        );
        zip.file(`masks/${image.id}/${element.id}.png`, blob);
      }
    }
  }
  zip.file(
    "README.txt",
    "Grounding Studio / Referring Detection & Segmentation Dataset\n\nproject.json: 可在 Grounding Studio 中重新导入的完整项目（含嵌入图像）。\nannotations.json: 图像、元素（支持 polygon / stroke / point / line）、与 10 类 Query 表达（点 / 线 / 文本 / 面级指代 / 拒识）的多对多关联。\nmasks/: 单元素二值 PNG mask，白色为前景、黑色为背景。\n",
  );
  const result = await zip.generateAsync({ type: "blob" }, (metadata) =>
    onProgress(40 + Math.round(metadata.percent * 0.6)),
  );
  download(result, `${project.name}-refseg.zip`);
}

function download(blob: Blob, name: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

// ---------------------------------------------------------------------------
// Multi-Page Question Detection Types & API Helpers
// ---------------------------------------------------------------------------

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

export type QuestionDetDocument = {
  schema_version: string;
  document_id: string;
  document_name: string;
  policy: QuestionDetPolicy;
  pages: QuestionDetPageAnnotation[];
  entities: QuestionDetEntity[];
  relations: QuestionDetRelation[];
  macro_boxes: {
    box_id: string;
    page_index: number;
    root_bind_id: string;
    q_label: string;
    display_tag: string;
    entity_kind: string;
    color: string;
    is_cross_page: boolean;
    completeness: string;
  }[];
};

export type QuestionDetValidationIssue = {
  severity: "error" | "warning";
  code: string;
  page_index?: number | null;
  region_id?: string | null;
  bind_id?: string | null;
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
  page_macro_images?: (string | null)[];
  page_fine_images?: (string | null)[];
  studio_project: Project;
  stages: {
    stage: string;
    label: string;
    status: string;
    duration_ms: number;
    summary: string;
  }[];
  repair_count: number;
  cross_page_decisions: {
    prev_page: number;
    next_page: number;
    pages_continuous: boolean;
    merged_count: number;
    discontinuity_reason?: string | null;
  }[];
  cost?: CostSummary | null;
};

export type QuestionDetStreamEvent =
  | {
      type: "start";
      document_name: string;
      page_count: number;
      model: string;
      max_cost_cny: number;
    }
  | { type: "stage_start"; stage: string; label: string }
  | {
      type: "page_ingested";
      page_index: number;
      name: string;
      width: number;
      height: number;
    }
  | { type: "page_start"; stage: string; page_index: number; name: string }
  | {
      type: "page_detected";
      page_index: number;
      name: string;
      region_count: number;
      layout_type: string;
      printed_page_no?: string | null;
      cumulative_cost: number;
    }
  | {
      type: "page_verified";
      page_index: number;
      turn: number;
      applied_patches: number;
      review_note?: string;
      cumulative_cost: number;
    }
  | {
      type: "cross_page_checked";
      prev_page: number;
      next_page: number;
      pages_continuous: boolean;
      merged_count: number;
      discontinuity_reason?: string | null;
      cumulative_cost: number;
    }
  | { type: "result"; result: QuestionDetRunResult }
  | { type: "error"; message: string };

export async function fetchQuestionDetSimulation(
  settings: Settings,
): Promise<QuestionDetRunResult> {
  return requestAPI(settings, "/question-det/simulation", { method: "GET" }, 60000);
}

export async function streamQuestionDetAutoLabel(
  settings: Settings,
  pages: ImageRecord[],
  options: {
    documentName: string;
    policy: QuestionDetPolicy;
    extraInstruction?: string;
    maxRepairTurns?: number;
    concurrency?: number;
    maxCostCny?: number;
    alwaysVerifyPageBoundaries?: boolean;
    model?: string;
    signal?: AbortSignal;
    onEvent?: (evt: QuestionDetStreamEvent) => void;
  },
): Promise<QuestionDetRunResult> {
  const preparedPages = [];
  for (const im of pages) {
    const dataUrl = await imageAsDataURL(im.src);
    preparedPages.push({
      id: im.id,
      name: im.name,
      image: dataUrl,
      image_width: im.width,
      image_height: im.height,
    });
  }

  const url = `${settings.apiUrl.replace(/\/$/, "")}/question-det/auto-label/stream`;
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal: options.signal,
    body: JSON.stringify({
      document_name: options.documentName || "多页题目框选文档",
      pages: preparedPages,
      policy: options.policy,
      extra_instruction: options.extraInstruction ?? "",
      max_repair_turns: options.maxRepairTurns ?? 1,
      concurrency: options.concurrency ?? 2,
      max_cost_cny: options.maxCostCny ?? 3.0,
      always_verify_page_boundaries: options.alwaysVerifyPageBoundaries ?? false,
      base_url: settings.refdetUrl || undefined,
      api_key: settings.refdetApiKey || undefined,
      model: options.model || settings.refdetModel || undefined,
    }),
  });
  if (!response.ok) {
    let message = `多页题目检测请求失败 (${response.status})`;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") message = body.detail;
    } catch {
      /* fallback */
    }
    throw new Error(message);
  }
  if (!response.body) {
    throw new Error("后端未返回流式响应体");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let finalResult: QuestionDetRunResult | null = null;
  let streamError: string | null = null;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let nl = buffer.indexOf("\n");
    while (nl !== -1) {
      const line = buffer.slice(0, nl).trim();
      buffer = buffer.slice(nl + 1);
      if (line) {
        try {
          const evt = JSON.parse(line) as QuestionDetStreamEvent;
          options.onEvent?.(evt);
          if (evt.type === "result") finalResult = evt.result;
          if (evt.type === "error") streamError = evt.message;
        } catch {
          /* ignore malformed chunk */
        }
      }
      nl = buffer.indexOf("\n");
    }
  }
  const tail = buffer.trim();
  if (tail) {
    try {
      const evt = JSON.parse(tail) as QuestionDetStreamEvent;
      options.onEvent?.(evt);
      if (evt.type === "result") finalResult = evt.result;
      if (evt.type === "error") streamError = evt.message;
    } catch {
      /* ignore */
    }
  }
  if (streamError) throw new Error(streamError);
  if (!finalResult) throw new Error("多页题目检测流提前结束，未收到最终结果");
  return finalResult;
}

export function downloadJsonFile(data: unknown, filename: string) {
  download(
    new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }),
    filename,
  );
}

export function downloadDataUrl(dataUrl: string, filename: string) {
  const a = document.createElement("a");
  a.href = dataUrl;
  a.download = filename;
  a.click();
}
