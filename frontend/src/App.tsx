import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { ReactNode } from "react";
import {
  Activity,
  AlertCircle,
  ArrowDownToLine,
  ArrowRight,
  ArrowUpRight,
  BadgeCheck,
  Ban,
  BoxSelect,
  Brush,
  Check,
  CheckCheck,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Circle,
  CircleHelp,
  Compass,
  Component,
  Copy,
  Crosshair,
  Database,
  Download,
  Ellipsis,
  Eraser,
  Expand,
  Eye,
  EyeOff,
  FileImage,
  FileJson,
  FileText,
  FolderOpen,
  Hand,
  ImagePlus,
  Images,
  Keyboard,
  Layers,
  ListOrdered,
  LoaderCircle,
  MessageSquareText,
  Minus,
  MousePointer2,
  PanelLeftClose,
  Pencil,
  Plus,
  Redo2,
  RotateCw,
  Scan,
  Search,
  Settings2,
  ShieldCheck,
  Sparkles,
  Spline,
  Square,
  Tag,
  Trash2,
  Type,
  Undo2,
  Upload,
  Wand2,
  X,
  Zap,
  ZoomIn,
} from "lucide-react";
import { AnnotationCanvas } from "./AnnotationCanvas";
import type { CanvasHandle, SamPoint } from "./AnnotationCanvas";
import { QuestionDetModal } from "./QuestionDetModal";
import { QuestionInspector } from "./QuestionInspector";
import { applyQuestions, editQuestions, questionElements, subsetProject } from "./questions";
import { projectForTask, useWorkspace } from "./workspace";
import { validateQuestions } from "./services";
import type { QuestionSchema } from "./services";
import {
  COLORS,
  QUERY_GROUPS,
  QUERY_TYPES,
  getElementGeometry,
  getQuerySpec,
  isNoTargetCategory,
  mergeCostSummaries,
  uid,
  validateProject,
} from "./model";
import type {
  Element,
  Expression,
  ImageRecord,
  LineKind,
  Point,
  Project,
  QueryTypeKey,
  Shape,
  Tool,
} from "./model";
import {
  DEFAULT_MODEL_CATALOG,
  defaultSettings,
  downloadTextFile,
  exportProject,
  fetchModelCatalog,
  predictMask,
  readImage,
  requestAPI,
  streamAutoLabelHarness,
} from "./services";
import type {
  HarnessRunResult,
  HarnessStreamEvent,
  ModelCatalog,
  PlannedQueryBrief,
} from "./services";

type ModalName =
  | "help"
  | "settings"
  | "export"
  | "expression"
  | "overview"
  | "project"
  | "refdet"
  | "question-det"
  | null;

function IconButton({
  children,
  title,
  onClick,
  disabled = false,
  active = false,
  className = "",
}: {
  children: ReactNode;
  title: string;
  onClick?: () => void;
  disabled?: boolean;
  active?: boolean;
  className?: string;
}) {
  return (
    <button
      type="button"
      className={`icon-button ${active ? "active" : ""} ${className}`}
      title={title}
      aria-label={title}
      onClick={onClick}
      disabled={disabled}
    >
      {children}
    </button>
  );
}

const toolItems: {
  id: Tool;
  icon: typeof MousePointer2;
  label: string;
  key: string;
}[] = [
  { id: "select", icon: MousePointer2, label: "选择", key: "1" },
  { id: "polygon", icon: Scan, label: "区域", key: "2" },
  { id: "point", icon: Crosshair, label: "点", key: "3" },
  { id: "line", icon: Spline, label: "线", key: "4" },
  { id: "brush", icon: Brush, label: "画笔", key: "5" },
  { id: "erase", icon: Eraser, label: "橡皮", key: "6" },
  { id: "pan", icon: Hand, label: "移动", key: "7" },
];

const lineKindOptions: { id: LineKind; label: string; desc: string }[] = [
  { id: "segment", label: "线段", desc: "两点直连" },
  { id: "line", label: "直线", desc: "Line" },
  { id: "path", label: "曲线", desc: "Path 多点路径" },
];

const queryIcons: Record<QueryTypeKey, typeof Tag> = {
  point: Crosshair,
  line: Spline,
  text: Type,
  basic_category: Tag,
  text_ref: MessageSquareText,
  state: Activity,
  spatial: Compass,
  ordinal: ListOrdered,
  part: Component,
  no_target: Ban,
};

const toolDisplayLabels: Record<string, string> = {
  sam2_box: "SAM2 框分割",
  sam2_point: "SAM2 点分割",
  segment_image: "文本分割",
  doubao_grounding: "豆包一次性 Grounding",
  vlm_polygon: "VLM 轮廓描边",
  code_exec: "Python 几何代码",
  extract_region: "像素轮廓提取",
  refine_mask: "掩码修整",
  bbox_direct: "紧致 BBox",
  vlm_point: "VLM 点定位",
  vlm_line: "VLM 线定位",
  none: "无目标",
};

const agentToolMeta: Record<string, { label: string; tone: string }> = {
  save_description: { label: "保存图述", tone: "teal" },
  plan_queries: { label: "规划 Query", tone: "teal" },
  crop_zoom: { label: "局部放大", tone: "amber" },
  inspect_region: { label: "局部增强", tone: "amber" },
  extract_region: { label: "像素轮廓提取", tone: "violet" },
  refine_mask: { label: "掩码修整", tone: "violet" },
  run_python: { label: "Python 视觉代码", tone: "indigo" },
  run_sam2: { label: "SAM2 分割", tone: "violet" },
  run_segment_image: { label: "文本分割", tone: "violet" },
  upsert_annotation: { label: "写入标注", tone: "neutral" },
  render_and_verify: { label: "画图自检", tone: "emerald" },
  finish: { label: "完成确认", tone: "emerald" },
};

type LiveToolEntry = {
  callId: string;
  name: string;
  argsSummary: string;
  status: "running" | "ok" | "error";
  resultSummary?: string;
  durationMs?: number;
  hasVisualFeedback?: boolean;
  visualPreview?: string;
  isRepair?: boolean;
};

type LiveStreamToolDraft = {
  toolIndex: number;
  toolName: string;
  argsText: string;
};

type LiveTurnEntry = {
  turn: number;
  status: "thinking" | "running_tools" | "done";
  assistantNote: string;
  streamContent: string;
  streamReasoning: string;
  streamToolDrafts: LiveStreamToolDraft[];
  durationMs?: number;
  turnCost?: number;
  cachedTokens?: number;
  promptTokens?: number;
  completionTokens?: number;
  tools: LiveToolEntry[];
};

type LiveAgentStats = {
  model: string;
  currentTurn: number;
  maxTurns: number;
  cumulativeCost: number;
  maxCostCny: number;
  currency: string;
  uncachedInputTokens: number;
  cachedTokens: number;
  completionTokens: number;
  totalTokens: number;
  plannedCount: number;
  annotatedCount: number;
  repairCount: number;
  activeStatusText: string;
  activeToolName: string | null;
  descriptionText: string;
  domain: string;
  plannedQueries: PlannedQueryBrief[];
  annotatedQueryIds: Record<string, "done" | "repaired">;
  budgetReached: boolean;
  errorMessage: string | null;
  aborted: boolean;
};

function formatElapsed(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function formatDurationMs(ms?: number): string {
  if (ms === undefined) return "";
  if (ms < 1000) return `${ms}ms`;
  return `${(ms / 1000).toFixed(1)}s`;
}

function formatCurrency(amount: number, currency = "CNY"): string {
  const symbol = currency === "USD" ? "$" : "¥";
  if (amount === 0) return `${symbol}0.0000`;
  if (amount < 0.01) return `${symbol}${amount.toFixed(5)}`;
  return `${symbol}${amount.toFixed(4)}`;
}

function formatRateCny(ratePerM: number): string {
  return Number(ratePerM.toFixed(4)).toString();
}

function formatTokens(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`;
  return String(n);
}

const statusLabels = {
  pending: "待标注",
  annotating: "标注中",
  done: "已完成",
};

export default function App() {
  const grounding = useWorkspace("grounding");
  const questions = useWorkspace("question-det");
  const [questionMode, setQuestionMode] = useState(() => location.hash === "#/question-det");
  const workspace = questionMode ? questions : grounding;
  useEffect(() => {
    const navigate = () => setQuestionMode(location.hash === "#/question-det");
    window.addEventListener("hashchange", navigate);
    return () => window.removeEventListener("hashchange", navigate);
  }, []);
  useEffect(() => {
    document.title = `${questionMode ? "试卷框题" : "指代标注"} · Grounding Studio`;
  }, [questionMode]);
  if (!workspace.ready) return <div role="status">正在载入项目…</div>;
  return <Workspace key={workspace.task} workspace={workspace} />;
}

function Workspace({ workspace }: { workspace: ReturnType<typeof useWorkspace> }) {
  const { task, history, setHistory, settings, setSettings, currentId, setCurrentId, saveStatus } = workspace;
  const { project } = history;
  const questionMode = task === "question-det";
  const [schema, setSchema] = useState<QuestionSchema>();
  const [selectedId, setSelectedId] = useState<string | null>(() => questionMode ? null :
    project.images.find((item) => item.id === currentId)?.elements[0]?.id ?? null);
  const [tool, setTool] = useState<Tool>("select");
  const [lineKind, setLineKind] = useState<LineKind>("segment");
  const [zoom, setZoom] = useState(1);
  const [opacity, setOpacity] = useState(0.3);
  const [showMasks, setShowMasks] = useState(true);
  const [brushSize, setBrushSize] = useState(40);
  const [cursor, setCursor] = useState<Point | null>(null);
  const [toast, setToast] = useState<{ text: string; error?: boolean } | null>(
    null,
  );
  const [search, setSearch] = useState("");
  const [filter, setFilter] = useState<"all" | "pending" | "done">("all");
  const [rightTab, setRightTab] = useState<"queries" | "elements">("queries");
  const [activeQueryFilter, setActiveQueryFilter] = useState<
    QueryTypeKey | "all"
  >("all");
  const [modal, setModal] = useState<ModalName>(null);
  const [newRegion, setNewRegion] = useState(false);
  useEffect(() => {
    let active = true;
    if (questionMode) {
      requestAPI(settings, "/question-det/schema", undefined, 10000)
        .then((value) => { if (active) setSchema(value); })
        .catch(() => { if (active) setSchema(undefined); });
    }
    return () => { active = false; };
  }, [questionMode, settings]);
  const [elementMenu, setElementMenu] = useState<string | null>(null);
  const [imageMenu, setImageMenu] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [editingExpression, setEditingExpression] = useState<Expression | null>(
    null,
  );
  const [expressionText, setExpressionText] = useState("");
  const [expressionCategory, setExpressionCategory] = useState(
    () => getQuerySpec("basic_category").label,
  );
  const [expressionLinks, setExpressionLinks] = useState<string[]>([]);
  const [settingsDraft, setSettingsDraft] = useState(settings);
  const [testStatus, setTestStatus] = useState("");
  const [testing, setTesting] = useState(false);
  const [exportFormat, setExportFormat] = useState<"zip" | "json">("zip");
  const [exportScope, setExportScope] = useState<"all" | "current">("all");
  const [includeMasks, setIncludeMasks] = useState(true);
  const [exporting, setExporting] = useState(false);
  const [exportProgress, setExportProgress] = useState(0);
  const [projectName, setProjectName] = useState(project.name);
  const [samMode, setSamMode] = useState<"point" | "box" | null>(null);
  const [samPoints, setSamPoints] = useState<SamPoint[]>([]);
  const [samBox, setSamBox] = useState<[number, number, number, number] | null>(
    null,
  );
  const [predicting, setPredicting] = useState(false);
  const [refdetTypes, setRefdetTypes] = useState<QueryTypeKey[]>(() =>
    QUERY_TYPES.map((q) => q.key),
  );
  const [refdetPrompt, setRefdetPrompt] = useState("");
  const [harnessSam2, setHarnessSam2] = useState(true);
  const [harnessSegmentImage, setHarnessSegmentImage] = useState(true);
  const [harnessCodeExec, setHarnessCodeExec] = useState(true);
  const [harnessVlmPolygon, setHarnessVlmPolygon] = useState(true);
  const [harnessCropZoom, setHarnessCropZoom] = useState(true);
  const [harnessImageTools, setHarnessImageTools] = useState(true);
  const [harnessVisualInspect, setHarnessVisualInspect] = useState(true);
  const [harnessMaxQueries, setHarnessMaxQueries] = useState(36);
  const [harnessMaxTurns, setHarnessMaxTurns] = useState(12);
  const [harnessMaxCost, setHarnessMaxCost] = useState(1.0);
  const [modelCatalog, setModelCatalog] = useState<ModelCatalog>(
    DEFAULT_MODEL_CATALOG,
  );
  const [selectedModel, setSelectedModel] = useState<string>(
    () => settings.refdetModel || "",
  );
  const [harnessResult, setHarnessResult] = useState<HarnessRunResult | null>(
    null,
  );
  const [harnessDescDraft, setHarnessDescDraft] = useState("");
  const [descOpen, setDescOpen] = useState(false);
  const [runningRefdet, setRunningRefdet] = useState(false);
  const [liveTurns, setLiveTurns] = useState<LiveTurnEntry[]>([]);
  const [liveStats, setLiveStats] = useState<LiveAgentStats | null>(null);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [showToolArgsStream, setShowToolArgsStream] = useState(true);
  const [previewLightbox, setPreviewLightbox] = useState<{
    src: string;
    title: string;
  } | null>(null);

  const canvasRef = useRef<CanvasHandle>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const searchRef = useRef<HTMLInputElement>(null);
  const abortRef = useRef<AbortController | null>(null);
  const streamLogRef = useRef<HTMLDivElement>(null);
  const modelStreamRef = useRef<HTMLDivElement>(null);

  const notify = useCallback(
    (text: string, error = false) => setToast({ text, error }),
    [],
  );

  const image =
    project.images.find((i) => i.id === currentId) ?? project.images[0];
  const canvasImage = useMemo(() => questionMode
    ? { ...image, elements: questionElements(project.questionDocument, image), expressions: [] }
    : image, [image, project.questionDocument, questionMode]);
  const selected = canvasImage.elements.find((e) => e.id === selectedId);
  const index = project.images.findIndex((i) => i.id === image.id);
  const questionPages = useMemo(() => new Map(
    project.questionDocument?.pages.map((page) => [page.image_id, page]),
  ), [project.questionDocument]);
  const taskStatus = (item: ImageRecord) => questionMode
    ? questionPages.get(item.id)?.review_status ?? (questionPages.has(item.id) ? "annotating" : "pending")
    : item.status;
  const completeCount = project.images.filter((item) => taskStatus(item) === "done").length;
  const pendingCount = project.images.length - completeCount;
  const filteredImages = project.images.filter(
    (i) =>
      i.name.toLowerCase().includes(search.toLowerCase()) &&
      (filter === "all" ||
        (filter === "pending" ? taskStatus(i) !== "done" : taskStatus(i) === "done")),
  );
  const linkedExpressions = image.expressions.filter((e) =>
    e.elementIds.includes(selectedId ?? ""),
  );
  const activeExprSpec = getQuerySpec(expressionCategory);

  const expressionsByType = QUERY_TYPES.reduce(
    (acc, spec) => {
      acc[spec.key] = image.expressions.filter(
        (ex) => getQuerySpec(ex.category).key === spec.key,
      );
      return acc;
    },
    {} as Record<QueryTypeKey, Expression[]>,
  );

  const commit = useCallback((update: (p: Project) => Project) => {
    setHistory((prev) => ({
      project: update(structuredClone(prev.project)),
      past: [...prev.past, prev.project].slice(-35),
      future: [],
    }));
  }, []);

  const updateImage = useCallback(
    (update: (i: ImageRecord) => ImageRecord) => {
      commit((p) => ({
        ...p,
        images: p.images.map((i) => (i.id === image.id ? update(i) : i)),
      }));
    },
    [commit, image.id],
  );

  const undo = useCallback(
    () =>
      setHistory((h) =>
        h.past.length
          ? {
              project: h.past[h.past.length - 1],
              past: h.past.slice(0, -1),
              future: [h.project, ...h.future],
            }
          : h,
      ),
    [],
  );

  const redo = useCallback(
    () =>
      setHistory((h) =>
        h.future.length
          ? {
              project: h.future[0],
              past: [...h.past, h.project],
              future: h.future.slice(1),
            }
          : h,
      ),
    [],
  );

  useEffect(() => {
    if (!toast) return;
    const timer = setTimeout(() => setToast(null), 4500);
    return () => clearTimeout(timer);
  }, [toast]);

  useEffect(() => {
    if (!project.images.some((i) => i.id === currentId)) {
      setCurrentId(project.images[0].id);
      setSelectedId(project.images[0].elements[0]?.id ?? null);
    }
  }, [project, currentId]);

  useEffect(() => {
    if (selectedId && !selected)
      setSelectedId(null);
  }, [selected, selectedId]);

  useEffect(() => {
    if (!runningRefdet) return;
    const timer = setInterval(() => setElapsedSec((s) => s + 1), 1000);
    return () => clearInterval(timer);
  }, [runningRefdet]);

  useEffect(() => {
    if (!runningRefdet) return;
    const el = streamLogRef.current;
    if (el) {
      const nearBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 120;
      if (nearBottom) {
        el.scrollTop = el.scrollHeight;
      }
    }
    const streamEl = modelStreamRef.current;
    if (streamEl) {
      const nearBottom =
        streamEl.scrollHeight - streamEl.scrollTop - streamEl.clientHeight <
        120;
      if (nearBottom) {
        streamEl.scrollTop = streamEl.scrollHeight;
      }
    }
  }, [liveTurns, runningRefdet]);

  useEffect(() => () => abortRef.current?.abort(), []);

  function resetLiveHarness() {
    setHarnessResult(null);
    setLiveTurns([]);
    setLiveStats(null);
    setElapsedSec(0);
    setPreviewLightbox(null);
  }

  function switchImage(id: string) {
    if (predicting || runningRefdet) {
      notify("正在执行推理，请稍候再切换图像。");
      return;
    }
    setCurrentId(id);
    setSelectedId(questionMode ? null : project.images.find((i) => i.id === id)?.elements[0]?.id ?? null);
    setTool("select");
    setNewRegion(false);
    setZoom(1);
    setSamMode(null);
    setSamPoints([]);
    setSamBox(null);
    setImageMenu(false);
    resetLiveHarness();
  }

  function useTool(next: Tool) {
    if (questionMode && !["select", "polygon", "pan"].includes(next)) return;
    setSamMode(null);
    if ((next === "brush" || next === "erase") && !selected) {
      notify("请先选择一个区域元素，再使用画笔或橡皮擦。");
      return;
    }
    if (
      (next === "brush" || next === "erase") &&
      selected &&
      getElementGeometry(selected).kind !== "region"
    ) {
      notify("画笔与橡皮擦仅适用于区域 Mask 元素。");
      return;
    }
    setTool(next);
    if (next === "polygon" || next === "point" || next === "line") {
      setNewRegion(true);
    } else {
      setNewRegion(false);
    }
  }

  function startGeometry(next: "polygon" | "point" | "line", lk?: LineKind) {
    setTool(next);
    if (lk) setLineKind(lk);
    setSamMode(null);
    setNewRegion(true);
    canvasRef.current?.cancel();
    if (next === "point") notify("点击画布放置精确点坐标。");
    else if (next === "line")
      notify("点击画布绘制线段、直线或曲线路径（曲线按 Enter 完成）。");
    else notify("点击画布绘制新区域，按 Enter 完成。");
  }

  function addShapes(shapes: Shape[]) {
    const primary = shapes[0];
    if (questionMode) {
      if (primary?.kind !== "polygon") return;
      const id = uid();
      commit((draft) => editQuestions(draft, image, id, {}, primary.points, schema));
      setSelectedId(id);
      setTool("select");
      setNewRegion(false);
      return;
    }
    const isPoint = primary?.kind === "point";
    const isLine = primary?.kind === "line";
    if (newRegion || !selected || isPoint || isLine) {
      const id = uid();
      const prefix = isPoint
        ? "标注点"
        : isLine
          ? primary.lineKind === "line"
            ? "直线"
            : primary.lineKind === "path"
              ? "曲线"
              : "线段"
          : "新区域";
      const element: Element = {
        id,
        name: `${prefix} ${image.elements.length + 1}`,
        color: COLORS[image.elements.length % COLORS.length],
        visible: true,
        shapes,
      };
      updateImage((i) => ({
        ...i,
        status: "annotating",
        elements: [...i.elements, element],
      }));
      setSelectedId(id);
      setNewRegion(false);
      setTool("select");
      notify(
        isPoint
          ? "已添加点标注，可在右侧关联「点」Query。"
          : isLine
            ? "已添加线标注，可在右侧关联「线」Query。"
            : "已创建新区域元素，可以为它添加指代 Query。",
      );
    } else {
      updateImage((i) => ({
        ...i,
        status: "annotating",
        elements: i.elements.map((e) =>
          e.id === selectedId
            ? { ...e, visible: true, shapes: [...e.shapes, ...shapes] }
            : e,
        ),
      }));
    }
  }

  function addShape(shape: Shape) {
    addShapes([shape]);
  }

  function deleteElement(id: string) {
    if (questionMode) {
      commit((draft) => editQuestions(draft, image, id, null));
      setSelectedId(null);
      return;
    }
    updateImage((i) => ({
      ...i,
      elements: i.elements.filter((e) => e.id !== id),
      expressions: i.expressions.map((e) => ({
        ...e,
        elementIds: e.elementIds.filter((eid) => eid !== id),
      })),
    }));
    setElementMenu(null);
    notify("元素已删除，可通过撤销恢复；相关 Query 已保留。");
  }

  function duplicateElement(id: string) {
    const original = image.elements.find((e) => e.id === id);
    if (!original) return;
    const newId = uid();
    updateImage((i) => ({
      ...i,
      elements: [
        ...i.elements,
        {
          ...structuredClone(original),
          id: newId,
          name: `${original.name} 副本`,
          color: COLORS[i.elements.length % COLORS.length],
        },
      ],
    }));
    setSelectedId(newId);
    setElementMenu(null);
    notify("已复制元素及其几何标注。");
  }

  function openExpression(
    expression: Expression | null = null,
    presetKey?: QueryTypeKey,
  ) {
    const targetSpec = expression
      ? getQuerySpec(expression.category)
      : presetKey
        ? getQuerySpec(presetKey)
        : selected
          ? getElementGeometry(selected).kind === "point"
            ? getQuerySpec("point")
            : getElementGeometry(selected).kind === "line"
              ? getQuerySpec("line")
              : getQuerySpec("basic_category")
          : getQuerySpec("basic_category");

    if (targetSpec.key !== "no_target" && !image.elements.length && !expression) {
      // Allow opening directly even if no elements exist yet so user can switch to no_target or see guidance
    }

    setEditingExpression(expression);
    setExpressionText(expression?.text ?? "");
    setExpressionCategory(targetSpec.label);
    if (targetSpec.key === "no_target") {
      setExpressionLinks([]);
    } else if (expression) {
      setExpressionLinks(expression.elementIds);
    } else if (selected) {
      const selGeom = getElementGeometry(selected).kind;
      if (
        targetSpec.geometry === "point" ||
        targetSpec.geometry === "line"
      ) {
        setExpressionLinks(selGeom === targetSpec.geometry ? [selected.id] : []);
      } else {
        setExpressionLinks([selected.id]);
      }
    } else {
      setExpressionLinks([]);
    }
    setModal("expression");
  }

  function selectExpressionCategory(label: string) {
    setExpressionCategory(label);
    const spec = getQuerySpec(label);
    if (spec.key === "no_target") {
      setExpressionLinks([]);
    }
  }

  function saveExpression() {
    const isNeg = isNoTargetCategory(expressionCategory);
    if (!expressionText.trim()) return;
    if (!isNeg && !expressionLinks.length) return;
    const record: Expression = {
      id: editingExpression?.id ?? uid(),
      text: expressionText.trim(),
      category: expressionCategory,
      elementIds: isNeg ? [] : expressionLinks,
    };
    updateImage((i) => ({
      ...i,
      status: i.status === "pending" ? "annotating" : i.status,
      expressions: editingExpression
        ? i.expressions.map((e) => (e.id === editingExpression.id ? record : e))
        : [...i.expressions, record],
    }));
    setModal(null);
    notify(editingExpression ? "Query 已更新。" : "已添加指代 Query。");
  }

  async function importFiles(files: FileList | null) {
    if (!files?.length) return;
    try {
      const list = Array.from(files);
      if (list.some((f) => f.name.endsWith(".json"))) {
        if (list.length !== 1) throw new Error("项目 JSON 请单独导入。");
        const value = projectForTask(JSON.parse(await list[0].text()), task);
        commit(() => value);
        switchImage(value.images[0].id);
        setSelectedId(value.questionDocument ? null : value.images[0].elements[0]?.id ?? null);
        notify(`已导入项目「${value.name}」`);
      } else {
        const imported = await Promise.all(list.map(readImage));
        if (questionMode) imported.sort((left, right) => left.name.localeCompare(right.name, undefined, { numeric: true }));
        commit((p) => ({ ...p, images: [...p.images.filter((item) =>
          !questionMode || p.questionDocument || item.id !== "question-example"), ...imported] }));
        setCurrentId(imported[0].id);
        setSelectedId(null);
        setZoom(1);
        setTool("select");
        setSamMode(null);
        setSamPoints([]);
        setSamBox(null);
        notify(`已导入 ${imported.length} 张图像。`);
      }
    } catch (error) {
      notify(
        error instanceof Error ? error.message : "导入失败，请检查文件格式。",
        true,
      );
    } finally {
      if (inputRef.current) inputRef.current.value = "";
    }
  }

  function markComplete() {
    if (!image.elements.length && !image.expressions.length) {
      notify("请先标注至少一个元素或拒识 Query。");
      return;
    }
    const hasUnlinkedRegular = image.expressions.some(
      (e) => !isNoTargetCategory(e.category) && !e.elementIds.length,
    );
    const hasUnreferencedElement = image.elements.some(
      (el) => !image.expressions.some((ex) => ex.elementIds.includes(el.id)),
    );
    if (hasUnlinkedRegular || hasUnreferencedElement) {
      notify("请为每个图元关联至少一条 Query，并补全非拒识类 Query 的关联目标。");
      return;
    }
    updateImage((i) => ({
      ...i,
      status: i.status === "done" ? "annotating" : "done",
    }));
    notify(
      image.status === "done"
        ? "已重新打开标注。"
        : "标注已完成，所有 Query 与图元关联已通过检查。",
    );
  }

  async function runPrediction() {
    if (!samPoints.length && !samBox) {
      notify("请先在图像上添加提示点或绘制目标框。");
      return;
    }
    setPredicting(true);
    try {
      const shapes = await predictMask(settings, image, samPoints, samBox);
      addShapes(shapes);
      setSamMode(null);
      setSamPoints([]);
      setSamBox(null);
      notify("已生成 mask，可用节点、画笔和橡皮擦继续微调。");
    } catch (error) {
      notify(
        error instanceof Error
          ? error.message
          : "SAM 服务调用失败，请检查服务设置。",
        true,
      );
    } finally {
      setPredicting(false);
    }
  }

  function handleHarnessEvent(evt: HarnessStreamEvent) {
    switch (evt.type) {
      case "start":
        setLiveStats((prev) => ({
          model: evt.model || prev?.model || "",
          currentTurn: 0,
          maxTurns: evt.max_turns,
          cumulativeCost: 0,
          maxCostCny: evt.max_cost_cny,
          currency: evt.pricing.currency || "CNY",
          uncachedInputTokens: 0,
          cachedTokens: 0,
          completionTokens: 0,
          totalTokens: 0,
          plannedCount: 0,
          annotatedCount: 0,
          repairCount: 0,
          activeStatusText: "图像已载入，启动第 1 轮推理…",
          activeToolName: null,
          descriptionText: "",
          domain: "",
          plannedQueries: [],
          annotatedQueryIds: {},
          budgetReached: false,
          errorMessage: null,
          aborted: false,
        }));
        break;

      case "turn_start":
        setLiveStats((prev) =>
          prev
            ? {
                ...prev,
                currentTurn: evt.turn,
                maxTurns: evt.max_turns,
                cumulativeCost: evt.cumulative_cost,
                activeToolName: null,
                activeStatusText: `Turn ${String(evt.turn).padStart(2, "0")} / ${evt.max_turns} · 模型思考与决策中…`,
              }
            : prev,
        );
        setLiveTurns((prev) => [
          ...prev,
          {
            turn: evt.turn,
            status: "thinking",
            assistantNote: "",
            streamContent: "",
            streamReasoning: "",
            streamToolDrafts: [],
            tools: [],
          },
        ]);
        break;

      case "assistant_delta":
        setLiveStats((prev) => {
          if (!prev) return prev;
          const turnTag = `Turn ${String(evt.turn).padStart(2, "0")}`;
          const nextStatus =
            evt.channel === "reasoning"
              ? `${turnTag} · 模型思考推演中…`
              : evt.channel === "content"
                ? `${turnTag} · 模型流式输出文本中…`
                : `${turnTag} · 生成工具调用 ${evt.tool_name || ""}…`;
          return prev.activeStatusText === nextStatus
            ? prev
            : { ...prev, activeStatusText: nextStatus };
        });
        setLiveTurns((prev) =>
          prev.map((t) => {
            if (t.turn !== evt.turn) return t;
            if (evt.channel === "content") {
              const nextContent = t.streamContent + evt.delta;
              return {
                ...t,
                streamContent: nextContent,
                assistantNote: nextContent.trim(),
              };
            }
            if (evt.channel === "reasoning") {
              return {
                ...t,
                streamReasoning: t.streamReasoning + evt.delta,
              };
            }
            const toolIdx = evt.tool_index ?? 0;
            const existing = t.streamToolDrafts.find(
              (d) => d.toolIndex === toolIdx,
            );
            const nextDrafts = existing
              ? t.streamToolDrafts.map((d) =>
                  d.toolIndex === toolIdx
                    ? {
                        ...d,
                        toolName: evt.tool_name || d.toolName,
                        argsText: d.argsText + evt.delta,
                      }
                    : d,
                )
              : [
                  ...t.streamToolDrafts,
                  {
                    toolIndex: toolIdx,
                    toolName: evt.tool_name || "tool",
                    argsText: evt.delta,
                  },
                ];
            return { ...t, streamToolDrafts: nextDrafts };
          }),
        );
        break;

      case "assistant_response":
        setLiveStats((prev) =>
          prev
            ? {
                ...prev,
                cumulativeCost: evt.cumulative_cost,
                uncachedInputTokens:
                  prev.uncachedInputTokens + evt.uncached_input_tokens,
                cachedTokens: prev.cachedTokens + evt.cached_tokens,
                completionTokens: prev.completionTokens + evt.completion_tokens,
                totalTokens: prev.totalTokens + evt.total_tokens,
                activeStatusText:
                  evt.tool_count > 0
                    ? `Turn ${String(evt.turn).padStart(2, "0")} · 准备执行 ${evt.tool_count} 个工具调用…`
                    : `Turn ${String(evt.turn).padStart(2, "0")} · 模型已回复`,
              }
            : prev,
        );
        setLiveTurns((prev) =>
          prev.map((t) =>
            t.turn === evt.turn
              ? {
                  ...t,
                  status: evt.tool_count > 0 ? "running_tools" : "done",
                  assistantNote: evt.assistant_note || t.assistantNote,
                  streamContent: t.streamContent || evt.assistant_note,
                  turnCost: evt.turn_cost,
                  cachedTokens: evt.cached_tokens,
                  promptTokens: evt.prompt_tokens,
                  completionTokens: evt.completion_tokens,
                }
              : t,
          ),
        );
        break;

      case "tool_start": {
        const meta = agentToolMeta[evt.name];
        setLiveStats((prev) =>
          prev
            ? {
                ...prev,
                activeToolName: evt.name,
                activeStatusText: `Turn ${String(evt.turn).padStart(2, "0")} · 正在执行 ${meta?.label ?? evt.name} (${evt.name})…`,
              }
            : prev,
        );
        setLiveTurns((prev) =>
          prev.map((t) =>
            t.turn === evt.turn
              ? {
                  ...t,
                  status: "running_tools",
                  tools: [
                    ...t.tools,
                    {
                      callId: evt.call_id,
                      name: evt.name,
                      argsSummary: evt.args_summary,
                      status: "running",
                    },
                  ],
                }
              : t,
          ),
        );
        break;
      }

      case "tool_end":
        setLiveStats((prev) => {
          if (!prev) return prev;
          const nextAnnotatedIds = { ...prev.annotatedQueryIds };
          if (evt.ok) {
            const boundList =
              evt.annotated_query_ids && evt.annotated_query_ids.length
                ? evt.annotated_query_ids
                : evt.query_id
                  ? [evt.query_id]
                  : [];
            for (const qid of boundList) {
              nextAnnotatedIds[qid] = evt.is_repair ? "repaired" : "done";
            }
          }
          return {
            ...prev,
            plannedCount: evt.planned_count,
            annotatedCount: evt.annotated_count,
            repairCount: evt.repair_count,
            activeToolName: null,
            descriptionText: evt.description_text ?? prev.descriptionText,
            domain: evt.domain ?? prev.domain,
            plannedQueries: evt.planned_queries ?? prev.plannedQueries,
            annotatedQueryIds: nextAnnotatedIds,
          };
        });
        setLiveTurns((prev) =>
          prev.map((t) =>
            t.turn === evt.turn
              ? {
                  ...t,
                  tools: t.tools.map((c) =>
                    c.callId === evt.call_id
                      ? {
                          ...c,
                          status: evt.ok ? "ok" : "error",
                          resultSummary: evt.result_summary,
                          durationMs: evt.duration_ms,
                          hasVisualFeedback: evt.has_visual_feedback,
                          visualPreview: evt.visual_preview,
                          isRepair: evt.is_repair,
                        }
                      : c,
                  ),
                }
              : t,
          ),
        );
        break;

      case "turn_end":
        setLiveStats((prev) =>
          prev
            ? {
                ...prev,
                plannedCount: evt.planned_count,
                annotatedCount: evt.annotated_count,
                repairCount: evt.repair_count,
                activeToolName: null,
              }
            : prev,
        );
        setLiveTurns((prev) =>
          prev.map((t) =>
            t.turn === evt.turn
              ? {
                  ...t,
                  status: "done",
                  durationMs: evt.trace.duration_ms,
                  turnCost: evt.trace.turn_cost,
                  cachedTokens: evt.trace.cached_tokens,
                  promptTokens: evt.trace.prompt_tokens,
                  completionTokens: evt.trace.completion_tokens,
                }
              : t,
          ),
        );
        break;

      case "budget_reached":
        setLiveStats((prev) =>
          prev
            ? {
                ...prev,
                budgetReached: true,
                cumulativeCost: evt.cumulative_cost,
                activeStatusText: "已达单图预算上限，正在汇总当前已完成标注…",
              }
            : prev,
        );
        break;

      case "result":
        setLiveStats((prev) =>
          prev
            ? {
                ...prev,
                activeToolName: null,
                activeStatusText: "Agent 执行完成",
              }
            : prev,
        );
        break;

      case "error":
        setLiveStats((prev) =>
          prev
            ? {
                ...prev,
                activeToolName: null,
                errorMessage: evt.message,
                activeStatusText: "执行出错",
              }
            : prev,
        );
        break;
    }
  }

  useEffect(() => {
    let active = true;
    fetchModelCatalog(settings)
      .then((catalog) => {
        if (active) setModelCatalog(catalog);
      })
      .catch(() => {
        /* fallback to DEFAULT_MODEL_CATALOG when backend is offline */
      });
    return () => {
      active = false;
    };
  }, [settings, modal]);

  const effectiveModel =
    selectedModel || settings.refdetModel || modelCatalog.default_model;

  async function executeRefDet() {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setRunningRefdet(true);
    setHarnessResult(null);
    setLiveTurns([]);
    setElapsedSec(0);
    setPreviewLightbox(null);
    setLiveStats({
      model: effectiveModel,
      currentTurn: 0,
      maxTurns: harnessMaxTurns,
      cumulativeCost: 0,
      maxCostCny: harnessMaxCost,
      currency: "CNY",
      uncachedInputTokens: 0,
      cachedTokens: 0,
      completionTokens: 0,
      totalTokens: 0,
      plannedCount: 0,
      annotatedCount: 0,
      repairCount: 0,
      activeStatusText: "正在编码图像并连接 Agent 服务…",
      activeToolName: null,
      descriptionText: "",
      domain: "",
      plannedQueries: [],
      annotatedQueryIds: {},
      budgetReached: false,
      errorMessage: null,
      aborted: false,
    });

    try {
      const result = await streamAutoLabelHarness(
        settings,
        image,
        {
          model: effectiveModel || undefined,
          queryTypes: refdetTypes,
          extraInstruction: refdetPrompt,
          maxQueries: harnessMaxQueries,
          maxTurns: harnessMaxTurns,
          maxCostCny: harnessMaxCost,
          enableSam2: harnessSam2,
          enableSegmentImage: harnessSegmentImage,
          enableCodeExec: harnessCodeExec,
          enableVlmPolygon: harnessVlmPolygon,
          enableCropZoom: harnessCropZoom,
          enableImageTools: harnessImageTools,
          enableVisualInspect: harnessVisualInspect,
        },
        handleHarnessEvent,
        controller.signal,
      );
      setHarnessResult(result);
      setHarnessDescDraft(result.description_text || "");
      notify(
        `Agent 共运行 ${result.agent_turns.length} 轮（修正 ${result.repair_count} 次），规则通过 ${result.verification.valid_queries}/${result.verification.total_queries} 条，费用 ${formatCurrency(result.cost.total_cost, result.cost.currency)}。${result.stop_reason === "finished" ? "" : "尚未确认完成，请人工复核。"}`,
      );
    } catch (error) {
      const isAbort =
        controller.signal.aborted ||
        (error instanceof DOMException && error.name === "AbortError");
      if (isAbort) {
        setLiveStats((prev) =>
          prev
            ? {
                ...prev,
                aborted: true,
                activeToolName: null,
                activeStatusText: "已手动停止本次运行",
              }
            : prev,
        );
        setLiveTurns((prev) =>
          prev.map((t) => ({
            ...t,
            status: "done",
            tools: t.tools.map((c) =>
              c.status === "running"
                ? { ...c, status: "error", resultSummary: "已手动中止" }
                : c,
            ),
          })),
        );
        notify("已停止 Agent 自动标注。");
      } else {
        const message =
          error instanceof Error
            ? error.message
            : "自动标注流水线执行失败，请在服务设置中检查配置。";
        setLiveStats((prev) =>
          prev
            ? {
                ...prev,
                errorMessage: message,
                activeToolName: null,
                activeStatusText: "执行异常中断",
              }
            : prev,
        );
        notify(message, true);
      }
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
      }
      setRunningRefdet(false);
    }
  }

  function stopRefDet() {
    abortRef.current?.abort();
  }

  function applyHarnessResult() {
    if (!harnessResult) return;
    const descToSave = harnessDescDraft.trim() || harnessResult.description_text;
    updateImage((i) => ({
      ...i,
      status: "annotating",
      description: descToSave || i.description || "",
      cost: mergeCostSummaries(i.cost, harnessResult.cost),
      elements: [...i.elements, ...harnessResult.elements],
      expressions: [...i.expressions, ...harnessResult.expressions],
    }));
    if (harnessResult.elements[0]) setSelectedId(harnessResult.elements[0].id);
    setRightTab("queries");
    setActiveQueryFilter("all");
    const elCount = harnessResult.elements.length;
    const exCount = harnessResult.expressions.length;
    resetLiveHarness();
    setModal(null);
    notify(
      `已写入 ${elCount} 个图元、${exCount} 条 Query 及图片描述（本次费用 ${formatCurrency(harnessResult.cost.total_cost, harnessResult.cost.currency)}）。`,
    );
  }

  useEffect(() => {
    const listener = (event: KeyboardEvent) => {
      if (
        (event.metaKey || event.ctrlKey) &&
        event.key.toLowerCase() === "k" &&
        !modal
      ) {
        event.preventDefault();
        setSidebarOpen(true);
        setTimeout(() => searchRef.current?.focus(), 0);
        return;
      }
      if (
        (event.target as HTMLElement).closest(
          "input,textarea,select,[contenteditable]",
        ) ||
        modal
      )
        return;
      const key = event.key.toLowerCase();
      if ((event.metaKey || event.ctrlKey) && key === "z") {
        event.preventDefault();
        if (event.shiftKey) redo();
        else if (!canvasRef.current?.removeLast()) undo();
        return;
      }
      if ((event.metaKey || event.ctrlKey) && key === "y") {
        event.preventDefault();
        redo();
        return;
      }
      if (event.metaKey || event.ctrlKey || event.altKey) return;
      const matched = toolItems.find((t) => t.key.toLowerCase() === key);
      if (matched) {
        event.preventDefault();
        useTool(matched.id);
      }
      if (key === "escape") {
        canvasRef.current?.cancel();
        setSamMode(null);
        setTool("select");
        setNewRegion(false);
      }
      if (key === "enter" && (tool === "polygon" || tool === "line"))
        canvasRef.current?.finish();
      if (key === "m") setShowMasks((s) => !s);
      if (key === "[") setBrushSize((s) => Math.max(4, s - 8));
      if (key === "]") setBrushSize((s) => Math.min(200, s + 8));
      if (key === "=" || key === "+") setZoom((z) => Math.min(4, z + 0.1));
      if (key === "-") setZoom((z) => Math.max(0.25, z - 0.1));
      if (key === "0") {
        setZoom(1);
        canvasRef.current?.resetPan();
      }
      if (key === "arrowright" && index < project.images.length - 1)
        switchImage(project.images[index + 1].id);
      if (key === "arrowleft" && index > 0)
        switchImage(project.images[index - 1].id);
      if ((key === "delete" || key === "backspace") && selectedId) {
        event.preventDefault();
        deleteElement(selectedId);
      }
      if (key === "?") setModal("help");
    };
    window.addEventListener("keydown", listener);
    return () => window.removeEventListener("keydown", listener);
  });

  useEffect(() => {
    if (!modal) return;
    const previous = document.activeElement as HTMLElement | null;
    const frame = requestAnimationFrame(() => {
      const dialog = document.querySelector<HTMLElement>("[role=dialog]");
      dialog
        ?.querySelector<HTMLElement>(
          "[autofocus],textarea,input:not([type=checkbox]):not([type=radio]),button",
        )
        ?.focus();
    });
    const keydown = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !exporting && !runningRefdet) {
        setModal(null);
        return;
      }
      if (event.key === "Tab") {
        const nodes = Array.from(
          document.querySelectorAll<HTMLElement>(
            "[role=dialog] button:not(:disabled),[role=dialog] input:not(:disabled),[role=dialog] textarea",
          ),
        ).filter((el) => el.offsetParent !== null);
        const first = nodes[0],
          last = nodes[nodes.length - 1];
        if (event.shiftKey && document.activeElement === first) {
          event.preventDefault();
          last?.focus();
        } else if (!event.shiftKey && document.activeElement === last) {
          event.preventDefault();
          first?.focus();
        }
      }
    };
    window.addEventListener("keydown", keydown);
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener("keydown", keydown);
      previous?.focus();
    };
  }, [modal, exporting, runningRefdet]);

  function showSettings() {
    setSettingsDraft(settings);
    setTestStatus("");
    setModal("settings");
  }

  const totalElements = project.images.reduce(
    (n, i) => n + i.elements.length,
    0,
  );
  const totalExpressions = project.images.reduce(
    (n, i) => n + i.expressions.length,
    0,
  );
  const totalProjectCost = project.images.reduce(
    (sum, i) => sum + (i.cost?.total_cost ?? 0),
    0,
  );
  const totalProjectTokens = project.images.reduce(
    (sum, i) => sum + (i.cost?.total_tokens ?? 0),
    0,
  );
  const projectCurrency =
    project.images.find((i) => i.cost?.currency)?.cost?.currency ?? "CNY";

  const visibleQuerySpecs =
    activeQueryFilter === "all"
      ? [...QUERY_TYPES].sort((left, right) =>
          Number(!!expressionsByType[right.key].length) - Number(!!expressionsByType[left.key].length))
      : QUERY_TYPES.filter((q) => q.key === activeQueryFilter);

  // Order linkable elements in expression modal so matching geometry appears first
  const sortedLinkElements = [...image.elements].sort((a, b) => {
    const aMatch =
      getElementGeometry(a).kind === activeExprSpec.geometry ? 0 : 1;
    const bMatch =
      getElementGeometry(b).kind === activeExprSpec.geometry ? 0 : 1;
    return aMatch - bMatch;
  });

  function getPipelineStageStatus(idx: number): string {
    if (harnessResult) {
      return harnessResult.stages[idx]?.status ?? "";
    }
    if (!liveStats) return "";
    const active = liveStats.activeToolName;
    if (idx === 0) return liveStats.model ? "completed" : "active";
    if (idx === 1) {
      if (liveStats.descriptionText) return "completed";
      return active === "save_description" ? "active" : "";
    }
    if (idx === 2) {
      if (liveStats.plannedCount > 0) return "completed";
      return active === "plan_queries" ? "active" : "";
    }
    if (idx === 3) {
      if (active === "upsert_annotation" || active === "crop_zoom" || active === "inspect_region")
        return "active";
      if (
        liveStats.plannedCount > 0 &&
        liveStats.annotatedCount >= liveStats.plannedCount
      )
        return "completed";
      return liveStats.annotatedCount > 0 ? "active" : "";
    }
    if (idx === 4) {
      const segmentationTools = ["run_sam2", "run_segment_image", "run_python", "extract_region", "refine_mask"];
      if (active && segmentationTools.includes(active)) return "active";
      const hasSeg = liveTurns.some((t) =>
        t.tools.some(
          (c) =>
            (segmentationTools.includes(c.name) || c.name === "upsert_annotation") &&
            c.status === "ok",
        ),
      );
      return hasSeg ? "completed" : "";
    }
    if (idx === 5) {
      if (active === "render_and_verify" || active === "finish")
        return "active";
      const verified = liveTurns.some((t) =>
        t.tools.some((c) => c.name === "finish" && c.status === "ok"),
      );
      return verified ? "completed" : "";
    }
    return "";
  }

  function buildPlainModelOutput(turns: LiveTurnEntry[]): string {
    const blocks: string[] = [];
    for (const t of turns) {
      const lines: string[] = [];
      if (t.streamReasoning.trim()) {
        lines.push(`[思考]\n${t.streamReasoning.trim()}`);
      }
      if (t.streamContent.trim()) {
        lines.push(t.streamContent.trim());
      }
      if (showToolArgsStream && t.streamToolDrafts.length) {
        for (const d of t.streamToolDrafts) {
          lines.push(`▸ ${d.toolName}(${d.argsText})`);
        }
      }
      if (lines.length) {
        blocks.push(
          `--- Turn ${String(t.turn).padStart(2, "0")} ---\n${lines.join("\n")}`,
        );
      }
    }
    return blocks.join("\n\n");
  }

  function renderModelStreamBody(turns: LiveTurnEntry[], isStreaming: boolean) {
    const visibleTurns = turns.filter(
      (t) =>
        t.streamReasoning ||
        t.streamContent ||
        (showToolArgsStream && t.streamToolDrafts.length > 0) ||
        (isStreaming && t.status === "thinking"),
    );

    if (!visibleTurns.length) {
      return (
        <div className="model-stream-placeholder">
          <span>
            {isStreaming ? "等待模型首个输出 Token…" : "本轮未产生模型正文输出"}
          </span>
          {isStreaming && <span className="stream-caret" aria-hidden="true" />}
        </div>
      );
    }

    return visibleTurns.map((t) => {
      const isTurnStreaming = isStreaming && t.status === "thinking";
      const hasDrafts = showToolArgsStream && t.streamToolDrafts.length > 0;
      return (
        <div key={t.turn} className="model-stream-turn">
          <div className="model-stream-turn-tag">
            <span>Turn {String(t.turn).padStart(2, "0")}</span>
            {isTurnStreaming && <em>输出中</em>}
          </div>
          {t.streamReasoning && (
            <div className="model-stream-reasoning">
              <span className="stream-channel-tag">思考</span>
              <span>{t.streamReasoning}</span>
              {isTurnStreaming && !t.streamContent && !hasDrafts && (
                <span className="stream-caret" aria-hidden="true" />
              )}
            </div>
          )}
          {t.streamContent && (
            <div className="model-stream-content">
              {t.streamContent}
              {isTurnStreaming && !hasDrafts && (
                <span className="stream-caret" aria-hidden="true" />
              )}
            </div>
          )}
          {hasDrafts && (
            <div className="model-stream-tools">
              {t.streamToolDrafts.map((draft, idx) => {
                const isLast = idx === t.streamToolDrafts.length - 1;
                return (
                  <div key={draft.toolIndex} className="model-stream-tool-line">
                    <code>▸ {draft.toolName}</code>
                    <span>
                      ({draft.argsText}
                      {isTurnStreaming && isLast ? (
                        <span className="stream-caret" aria-hidden="true" />
                      ) : (
                        ")"
                      )}
                    </span>
                  </div>
                );
              })}
            </div>
          )}
          {isTurnStreaming &&
            !t.streamReasoning &&
            !t.streamContent &&
            !hasDrafts && (
              <div className="model-stream-placeholder is-inline">
                <span>正在生成回复…</span>
                <span className="stream-caret" aria-hidden="true" />
              </div>
            )}
        </div>
      );
    });
  }

  function renderLiveTurnCards(
    turns: LiveTurnEntry[],
    currency: string,
    compact = false,
  ) {
    if (!turns.length) {
      return (
        <div className="live-turn-empty">
          <LoaderCircle className="spin" size={16} />
          <span>等待 Agent 发出首轮工具调用…</span>
        </div>
      );
    }
    return turns.map((turn) => (
      <div
        key={turn.turn}
        className={`live-turn-card is-${turn.status} ${compact ? "is-compact" : ""}`}
      >
        <div className="live-turn-head">
          <div className="live-turn-title">
            <span className={`live-turn-badge is-${turn.status}`}>
              Turn {String(turn.turn).padStart(2, "0")}
            </span>
            {turn.status === "thinking" && (
              <span className="live-turn-state">
                <LoaderCircle className="spin" size={12} />
                模型思考决策中…
              </span>
            )}
            {turn.status === "running_tools" && (
              <span className="live-turn-state">
                <LoaderCircle className="spin" size={12} />
                执行工具调用中…
              </span>
            )}
          </div>
          <div className="live-turn-metrics">
            {turn.durationMs !== undefined && (
              <span>{formatDurationMs(turn.durationMs)}</span>
            )}
            {turn.turnCost !== undefined && (
              <span>{formatCurrency(turn.turnCost, currency)}</span>
            )}
            {turn.cachedTokens !== undefined && turn.cachedTokens > 0 && (
              <span className="live-cache-hit">
                命中 {formatTokens(turn.cachedTokens)}
              </span>
            )}
          </div>
        </div>

        {turn.assistantNote && (
          <p className="live-assistant-note">{turn.assistantNote}</p>
        )}

        {turn.tools.length > 0 && (
          <div className="live-tool-list">
            {turn.tools.map((tc) => {
              const meta = agentToolMeta[tc.name] ?? {
                label: tc.name,
                tone: "neutral",
              };
              return (
                <div
                  key={tc.callId}
                  className={`live-tool-row is-${tc.status}`}
                >
                  <span className="live-tool-icon" aria-hidden="true">
                    {tc.status === "running" ? (
                      <LoaderCircle className="spin" size={13} />
                    ) : tc.status === "ok" ? (
                      <Check size={13} />
                    ) : (
                      <AlertCircle size={13} />
                    )}
                  </span>
                  <div className="live-tool-body">
                    <div className="live-tool-top">
                      <span className={`live-tool-tag tone-${meta.tone}`}>
                        {meta.label}
                      </span>
                      <code className="live-tool-fn">{tc.name}</code>
                      {tc.argsSummary && (
                        <span className="live-tool-args">{tc.argsSummary}</span>
                      )}
                      {tc.isRepair && (
                        <span className="live-repair-badge">
                          <RotateCw size={10} />
                          自检修正
                        </span>
                      )}
                      {tc.durationMs !== undefined && (
                        <span className="live-tool-ms">
                          {formatDurationMs(tc.durationMs)}
                        </span>
                      )}
                    </div>
                    {tc.resultSummary && (
                      <div
                        className={`live-tool-result ${tc.status === "error" ? "is-error" : ""}`}
                      >
                        {tc.resultSummary}
                      </div>
                    )}
                    {tc.visualPreview && (
                      <button
                        type="button"
                        className="live-tool-thumb"
                        onClick={() =>
                          setPreviewLightbox({
                            src: tc.visualPreview!,
                            title: `Turn ${String(turn.turn).padStart(2, "0")} · ${meta.label} (${tc.argsSummary || tc.name})`,
                          })
                        }
                      >
                        <img
                          src={tc.visualPreview}
                          alt={`${meta.label} 视觉反馈`}
                        />
                        <span className="live-thumb-overlay">
                          <ZoomIn size={12} />
                          点击放大模型所见画面
                        </span>
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    ));
  }

  return (
    <div
      className={`app-shell${sidebarOpen ? "" : " sidebar-closed"}`}
      onClick={() => {
        if (elementMenu) setElementMenu(null);
        if (imageMenu) setImageMenu(false);
      }}
    >
      <input
        ref={inputRef}
        type="file"
        className="hidden-input"
        multiple
        accept="image/png,image/jpeg,image/webp,image/gif,.json"
        onChange={(e) => void importFiles(e.target.files)}
      />
      <header className="app-header">
        {!sidebarOpen && <IconButton title="展开图像集" onClick={() => setSidebarOpen(true)}>
          <Images size={18} />
        </IconButton>}
        <div className="header-image-bar">
          <div className="header-image-meta">
            <FileImage size={15} className="header-image-icon" />
            <h1 className="header-image-title" title={image.name}>
              {image.name}
            </h1>
            <span className={`status-pill status-${taskStatus(image)}`}>
              <i aria-hidden="true" />
              {statusLabels[taskStatus(image)]}
            </span>
          </div>
          <div className="image-navigation">
            <span className="nav-counter">
              <b>{String(index + 1).padStart(2, "0")}</b>/
              {String(project.images.length).padStart(2, "0")}
            </span>
            <IconButton
              title="上一张 (←)"
              disabled={index === 0}
              onClick={() => switchImage(project.images[index - 1].id)}
            >
              <ChevronLeft size={16} />
            </IconButton>
            <IconButton
              title="下一张 (→)"
              disabled={index === project.images.length - 1}
              onClick={() => switchImage(project.images[index + 1].id)}
            >
              <ChevronRight size={16} />
            </IconButton>
            <div className="menu-container">
              <IconButton
                title="图像操作"
                onClick={() => setImageMenu(!imageMenu)}
              >
                <Ellipsis size={16} />
              </IconButton>
              {imageMenu && (
                <div
                  className="dropdown image-dropdown"
                  onClick={(e) => e.stopPropagation()}
                >
                  <button
                    type="button"
                    onClick={() => {
                      setShowMasks(true);
                      if (!questionMode) updateImage((i) => ({
                        ...i,
                        elements: i.elements.map((e) => ({
                          ...e,
                          visible: true,
                        })),
                      }));
                      setImageMenu(false);
                    }}
                  >
                    <Eye size={14} />
                    {questionMode ? "显示所有题框" : "显示所有元素"}
                  </button>
                  <button
                    type="button"
                    className="danger"
                    disabled={project.images.length <= 1}
                    onClick={() => {
                      commit((draft) => subsetProject(draft, draft.images.filter((item) => item.id !== image.id)));
                      setImageMenu(false);
                      notify("图像已移除，可通过撤销恢复。");
                    }}
                  >
                    <Trash2 size={14} />
                    移除此图像
                  </button>
                </div>
              )}
            </div>
          </div>
        </div>

        <div className="header-actions">
          <span
            className={`save-state ${saveStatus === "error" || saveStatus === "sync-error" ? "save-error" : ""}`}
            aria-live="polite"
          >
            {saveStatus === "saving" ? (
              <LoaderCircle className="spin" size={13} />
            ) : saveStatus === "error" || saveStatus === "sync-error" ? (
              <Circle size={10} />
            ) : (
              <CheckCheck size={14} />
            )}
            <span>
              {saveStatus === "saving"
                ? "保存中…"
                : saveStatus === "error"
                  ? "保存失败"
                  : saveStatus === "sync-error"
                    ? "仅本地保存"
                    : settings.syncEnabled && saveStatus === "saved"
                      ? "已同步"
                      : "已自动保存"}
            </span>
          </span>
          <span className="header-separator" aria-hidden="true" />
          <button
            type="button"
            className="button button-secondary import-top"
            onClick={() => inputRef.current?.click()}
          >
            <Upload size={14} />
            导入
          </button>
          <button
            type="button"
            className="button button-primary"
            onClick={() => {
              if (questionMode) setExportScope("all");
              setModal("export");
            }}
          >
            <ArrowUpRight size={15} />
            导出数据集
          </button>
        </div>
        <nav className="studio-nav" aria-label="工作台设置">
            <IconButton
              title="数据概览"
              active={modal === "overview"}
              onClick={() => setModal("overview")}
            >
              <Database size={18} />
            </IconButton>
            <IconButton
              title="快捷键与帮助 (?)"
              active={modal === "help"}
              onClick={() => setModal("help")}
            >
              <CircleHelp size={19} />
            </IconButton>
            <IconButton
              title="服务设置"
              active={modal === "settings"}
              onClick={showSettings}
            >
              <Settings2 size={19} />
            </IconButton>
        </nav>
      </header>

      <div className="workspace-body">
        {sidebarOpen && (
          <aside className="dataset-sidebar" aria-label="项目图像列表">
            <div className="header-brand">
              <img src="/favicon.svg" width={23} height={23} alt="" />
              <strong>Grounding Studio</strong>
              <IconButton
                title="收起图像集"
                onClick={() => setSidebarOpen(false)}
              >
                <PanelLeftClose size={15} />
              </IconButton>
            </div>
            <button
              type="button"
              className="project-trigger"
              onClick={() => {
                setProjectName(project.name);
                setModal("project");
              }}
            >
              <FolderOpen size={16} />
              <span className="project-name-text">{project.name}</span>
              <ChevronDown size={14} />
            </button>
            <div className="dataset-search">
              <Search size={14} />
              <input
                ref={searchRef}
                aria-label="搜索图像"
                placeholder="搜索文件名…"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
              />
              {search ? (
                <button
                  type="button"
                  className="search-clear"
                  aria-label="清空搜索"
                  onClick={() => setSearch("")}
                >
                  <X size={13} />
                </button>
              ) : (
                <kbd>⌘K</kbd>
              )}
            </div>
            <div
              className="dataset-filter"
              role="tablist"
              aria-label="状态筛选"
            >
              <button
                type="button"
                role="tab"
                aria-selected={filter === "all"}
                className={filter === "all" ? "selected" : ""}
                onClick={() => setFilter("all")}
              >
                全部 <span>{project.images.length}</span>
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={filter === "pending"}
                className={filter === "pending" ? "selected" : ""}
                onClick={() => setFilter("pending")}
              >
                待完成 <span>{pendingCount}</span>
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={filter === "done"}
                className={filter === "done" ? "selected" : ""}
                onClick={() => setFilter("done")}
              >
                已完成 <span>{completeCount}</span>
              </button>
            </div>
            <div className="image-list">
              {filteredImages.map((item) => (
                <button
                  type="button"
                  className={`image-card ${image.id === item.id ? "selected" : ""}`}
                  key={item.id}
                  onClick={() => switchImage(item.id)}
                >
                  <div className="image-thumb">
                    <img src={item.src} alt="" />
                    <span className="thumbnail-number">
                      {String(project.images.indexOf(item) + 1).padStart(
                        2,
                        "0",
                      )}
                    </span>
                    {taskStatus(item) === "done" && (
                      <span className="thumbnail-done">
                        <Check size={10} />
                      </span>
                    )}
                  </div>
                  <div className="image-card-info">
                    <strong>{item.name}</strong>
                    <span className={`image-status status-${taskStatus(item)}`}>
                      <i />
                      {statusLabels[taskStatus(item)]}
                      <span className="image-element-count">
                        {questionMode ? `${questionPages.get(item.id)?.regions.length ?? 0} 题框` : `${item.expressions.length} Query`}
                      </span>
                    </span>
                  </div>
                  {image.id === item.id && <span className="card-active-dot" />}
                </button>
              ))}
              {!filteredImages.length && (
                <div className="empty-search">
                  <Search size={22} />
                  <p>没有找到图像</p>
                  <button
                    type="button"
                    onClick={() => {
                      setSearch("");
                      setFilter("all");
                    }}
                  >
                    清除筛选
                  </button>
                </div>
              )}
              <button
                type="button"
                className="import-dropzone"
                onClick={() => inputRef.current?.click()}
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault();
                  void importFiles(e.dataTransfer.files);
                }}
              >
                <ImagePlus size={20} />
                <span>添加图像</span>
                <small>点击上传或拖拽至此</small>
              </button>
            </div>
            <div className="dataset-footer">
              <div className="progress-label">
                <span>标注进度</span>
                <span>
                  <b>{completeCount}</b> / {project.images.length}
                </span>
              </div>
              <div
                className="progress-track"
                role="progressbar"
                aria-valuenow={completeCount}
                aria-valuemin={0}
                aria-valuemax={project.images.length}
                aria-label="项目标注完成进度"
              >
                <i
                  style={{
                    width: `${(completeCount / project.images.length) * 100}%`,
                  }}
                />
              </div>
            </div>
          </aside>
        )}

        <main className="annotation-workspace">
          <div className="task-strip">
            <div className="task-switch" role="group" aria-label="标注任务">
              {[false, true].map((isQuestion) => (
                <button key={String(isQuestion)} type="button" aria-pressed={questionMode === isQuestion}
                  disabled={runningRefdet || predicting}
                  onClick={() => {
                    if (questionMode === isQuestion) return;
                    location.hash = isQuestion ? "/question-det" : "/grounding";
                  }}>
                  {isQuestion ? <Layers size={15} /> : <Scan size={15} />}
                  {isQuestion ? "试卷框题" : "指代标注"}
                </button>
              ))}
            </div>
            <span>{questionMode ? `${project.questionDocument?.pages.length ?? 0} 页 · ${project.questionDocument?.relations.length ?? 0} 条关系` : `${image.elements.length} 个图元 · ${image.expressions.length} 条 Query`}</span>
            <button className="button button-primary" disabled={predicting} onClick={() => {
              if (!questionMode && !runningRefdet) resetLiveHarness();
              setModal(questionMode ? "question-det" : "refdet");
            }}><Wand2 size={15} />{questionMode ? "自动框题" : "自动标注"}</button>
          </div>
          <div className="editor-toolbar">
            <div className="tools" role="toolbar" aria-label="绘图工具">
              {toolItems.filter((item) => !questionMode || ["select", "polygon", "pan"].includes(item.id)).map((item) => (
                <button
                  type="button"
                  key={item.id}
                  className={`tool-button ${tool === item.id && !samMode ? "selected" : ""}`}
                  title={`${item.label} (${item.key})`}
                  aria-label={`${item.label} (${item.key})`}
                  aria-pressed={tool === item.id && !samMode}
                  onClick={() => useTool(item.id)}
                >
                  <item.icon size={15} />
                  <span>{item.label}</span>
                  <kbd>{item.key}</kbd>
                </button>
              ))}
            </div>
            <div className="toolbar-right">
              <span className="toolbar-separator" aria-hidden="true" />
              <IconButton
                title="撤销 (⌘Z)"
                onClick={undo}
                disabled={!history.past.length}
              >
                <Undo2 size={16} />
              </IconButton>
              <IconButton
                title="重做 (⌘⇧Z)"
                onClick={redo}
                disabled={!history.future.length}
              >
                <Redo2 size={16} />
              </IconButton>
              <span className="toolbar-separator" aria-hidden="true" />
              {!questionMode && <button
                type="button"
                className={`sam-button ${samMode ? "selected" : ""}`}
                aria-pressed={!!samMode}
                onClick={() => {
                  setSamMode(samMode ? null : "point");
                  setSamPoints([]);
                  setSamBox(null);
                  setNewRegion(false);
                }}
              >
                <Sparkles size={14} />
                <span>SAM</span>
              </button>}
            </div>
          </div>

          {samMode ? (
            <div className="tool-options sam-options">
              <span className="sam-options-title">
                <Sparkles size={13} />
                SAM 提示
              </span>
              <button
                type="button"
                className={samMode === "point" ? "option-selected" : ""}
                onClick={() => {
                  setSamMode("point");
                  setSamBox(null);
                }}
              >
                <MousePointer2 size={12} />
                点选
              </button>
              <button
                type="button"
                className={samMode === "box" ? "option-selected" : ""}
                onClick={() => {
                  setSamMode("box");
                  setSamPoints([]);
                }}
              >
                <BoxSelect size={12} />
                框选
              </button>
              <button
                type="button"
                title="清空提示"
                onClick={() => {
                  setSamPoints([]);
                  setSamBox(null);
                }}
              >
                清空
              </button>
              <label className="sam-new">
                <input
                  type="checkbox"
                  checked={newRegion || !selected}
                  disabled={!selected}
                  onChange={(e) => setNewRegion(e.target.checked)}
                />
                创建新元素
              </label>
              <button
                type="button"
                className="run-sam"
                disabled={predicting || (!samPoints.length && !samBox)}
                onClick={() => void runPrediction()}
              >
                {predicting ? (
                  <LoaderCircle size={12} className="spin" />
                ) : (
                  <Zap size={12} />
                )}
                生成 mask
              </button>
              <IconButton title="退出智能分割" onClick={() => setSamMode(null)}>
                <X size={13} />
              </IconButton>
            </div>
          ) : (
            <div className="tool-options">
              <span className="tool-option-status">
                <span className="tiny-status-dot" />
                {tool === "polygon"
                  ? newRegion
                    ? "绘制新区域"
                    : "追加到当前区域"
                  : tool === "point"
                    ? "点标注（点A / 交点）"
                    : tool === "line"
                      ? "线标注"
                      : tool === "brush"
                        ? "画笔补充"
                        : tool === "erase"
                          ? "橡皮擦除"
                          : "选择与微调"}
              </span>
              {tool === "polygon" ? (
                <>
                  <button
                    type="button"
                    className={newRegion ? "option-selected" : ""}
                    onClick={() => setNewRegion(true)}
                  >
                    新建区域
                  </button>
                  <button
                    type="button"
                    className={!newRegion ? "option-selected" : ""}
                    disabled={questionMode || !selected || getElementGeometry(selected).kind !== "region"}
                    onClick={() => setNewRegion(false)}
                  >
                    追加区域
                  </button>
                  <button
                    type="button"
                    className="finish-polygon"
                    onClick={() => canvasRef.current?.finish()}
                  >
                    <Check size={12} />
                    完成绘制
                  </button>
                </>
              ) : tool === "line" ? (
                <>
                  {lineKindOptions.map((opt) => (
                    <button
                      type="button"
                      key={opt.id}
                      className={lineKind === opt.id ? "option-selected" : ""}
                      onClick={() => setLineKind(opt.id)}
                    >
                      {opt.label}
                    </button>
                  ))}
                  {lineKind === "path" && (
                    <button
                      type="button"
                      className="finish-polygon"
                      onClick={() => canvasRef.current?.finish()}
                    >
                      <Check size={12} />
                      完成路径
                    </button>
                  )}
                </>
              ) : tool === "point" ? (
                <span className="option-tip">
                  单击画布即可精确定位点坐标，适合“点A”“xx与xx交点”等 Query
                </span>
              ) : tool === "brush" || tool === "erase" ? (
                <>
                  <span className="option-label">画笔大小</span>
                  <input
                    aria-label="画笔大小"
                    type="range"
                    min="4"
                    max="200"
                    value={brushSize}
                    onChange={(e) => setBrushSize(Number(e.target.value))}
                  />
                  <span className="option-value">{brushSize} px</span>
                </>
              ) : (
                <span className="option-tip">
                  {questionMode ? "按 2 新建题框，拖动节点微调，Shift 加点，Alt 删点" : selected
                    ? "拖动节点微调轮廓 / 点 / 线；Shift 加点，Alt 删点"
                    : "按 2 画区域、3 标点、4 画线，或使用 RefDet 自动预标注"}
                </span>
              )}
              <div className="mask-opacity">
                <button
                  type="button"
                  title="显示 / 隐藏标注层 (M)"
                  className={!showMasks ? "muted" : ""}
                  onClick={() => setShowMasks((s) => !s)}
                >
                  {showMasks ? <Eye size={13} /> : <EyeOff size={13} />}
                  <span>图层</span>
                </button>
                <input
                  type="range"
                  aria-label="Mask 不透明度"
                  min="0"
                  max=".8"
                  step=".05"
                  value={opacity}
                  onChange={(e) => setOpacity(Number(e.target.value))}
                />
                <span>{Math.round(opacity * 100)}%</span>
              </div>
            </div>
          )}

          <AnnotationCanvas
            key={questionMode ? "questions" : "grounding"}
            ref={canvasRef}
            image={canvasImage}
            questionMode={questionMode}
            selectedId={selectedId}
            tool={tool}
            lineKind={lineKind}
            zoom={zoom}
            opacity={opacity}
            showMasks={showMasks}
            brushSize={brushSize}
            onSelect={setSelectedId}
            onShape={addShape}
            onEdit={(id, shapes) => questionMode
              ? commit((draft) => editQuestions(draft, image, id, {}, shapes[0].points))
              : updateImage((i) => ({
                ...i,
                status: "annotating",
                elements: i.elements.map((e) =>
                  e.id === id ? { ...e, shapes } : e,
                ),
              }))
            }
            onZoom={setZoom}
            onCursor={setCursor}
            samMode={samMode}
            samPoints={samPoints}
            onSamPoints={setSamPoints}
            samBox={samBox}
            onSamBox={setSamBox}
          />

          <div className="workspace-bottom">
            <div className="canvas-status">
              <span className="coordinate">
                <CrosshairIcon />
                {cursor
                  ? `${Math.round(cursor.x)}, ${Math.round(cursor.y)}`
                  : "—, —"}
              </span>
              <span className="status-divider" aria-hidden="true" />
              <span className="status-dims">
                {image.width} × {image.height} px
              </span>
              <span className="status-divider" aria-hidden="true" />
              <span>
                <Layers size={13} />
                {showMasks ? canvasImage.elements.filter((element) => element.visible).length : 0} /{" "}
                {canvasImage.elements.length} {questionMode ? "题框" : "图元"}可见
              </span>
              {(image.cost || totalProjectCost > 0) && (
                <>
                  <span className="status-divider" aria-hidden="true" />
                  <button
                    type="button"
                    className="cost-pill-trigger"
                    onClick={() => setModal("overview")}
                    title={`当前图像：${formatCurrency(image.cost?.total_cost ?? 0, projectCurrency)} · 项目累计：${formatCurrency(totalProjectCost, projectCurrency)}（点击查看明细）`}
                  >
                    <span>
                      费用{" "}
                      <b>
                        {formatCurrency(
                          image.cost?.total_cost ?? totalProjectCost,
                          projectCurrency,
                        )}
                      </b>
                    </span>
                    <em>
                      {formatTokens(
                        image.cost?.total_tokens ?? totalProjectTokens,
                      )}{" "}
                      tok
                    </em>
                  </button>
                </>
              )}
            </div>
            <div className="zoom-controls">
              <IconButton
                title="缩小 (-)"
                disabled={zoom <= 0.25}
                onClick={() => setZoom((z) => Math.max(0.25, z - 0.1))}
              >
                <Minus size={14} />
              </IconButton>
              <button
                type="button"
                className="zoom-value"
                title="点击重置缩放 (0)"
                onClick={() => {
                  setZoom(1);
                  canvasRef.current?.resetPan();
                }}
              >
                {Math.round(zoom * 100)}%
              </button>
              <IconButton
                title="放大 (+)"
                disabled={zoom >= 4}
                onClick={() => setZoom((z) => Math.min(4, z + 0.1))}
              >
                <Plus size={14} />
              </IconButton>
              <IconButton
                title="适应画布 (0)"
                onClick={() => {
                  setZoom(1);
                  canvasRef.current?.resetPan();
                }}
              >
                <Expand size={14} />
              </IconButton>
              <span className="status-divider" aria-hidden="true" />
              <button
                type="button"
                className="shortcut-trigger"
                onClick={() => setModal("help")}
              >
                <Keyboard size={13} />
                <span>快捷键</span>
                <kbd>?</kbd>
              </button>
            </div>
          </div>
        </main>

        {questionMode ? <QuestionInspector
          document={project.questionDocument} schema={schema} settings={settings}
          imageId={image.id} selectedId={selectedId}
          onSelect={(imageId, regionId) => {
            if (image.id !== imageId) switchImage(imageId);
            setSelectedId(regionId);
          }}
          onEdit={(id, change) => {
            if (!change) deleteElement(id);
            else commit((draft) => editQuestions(draft, image, id, change));
          }}
          onDraw={() => startGeometry("polygon")}
          onComplete={() => commit((draft) => {
            const page = draft.questionDocument?.pages.find((item) => item.image_id === image.id);
            if (page) page.review_status = page.review_status === "done" ? "annotating" : "done";
            return draft;
          })}
        /> : <aside className="annotation-sidebar" aria-label="Query 与图元检查器">
          <div className="annotation-tabs">
            <button
              type="button"
              className={rightTab === "queries" ? "selected" : ""}
              onClick={() => setRightTab("queries")}
            >
              <MessageSquareText size={15} />
              Query 分组<span>{image.expressions.length}</span>
            </button>
            <button
              type="button"
              className={rightTab === "elements" ? "selected" : ""}
              onClick={() => setRightTab("elements")}
            >
              <Layers size={15} />
              图元<span>{image.elements.length}</span>
            </button>
            <span className="annotation-tab-fill" />
            <IconButton title="查看 Query 规范与快捷键" onClick={() => setModal("help")}>
              <CircleHelp size={15} />
            </IconButton>
          </div>

          <div className="annotation-scroll">
            {rightTab === "queries" ? (
              <div className="query-board">
                <section className="image-desc-card">
                  <div className="image-desc-head">
                    <button
                      type="button"
                      className="image-desc-toggle"
                      onClick={() => setDescOpen((v) => !v)}
                    >
                      <FileText size={13} />
                      <strong>图片描述文本</strong>
                      <span className="desc-status-tag">
                        {image.description?.trim() ? "已保存" : "待填写"}
                      </span>
                      <ChevronDown
                        size={13}
                        className={descOpen ? "rotated" : ""}
                      />
                    </button>
                    {image.description?.trim() && (
                      <div className="image-desc-actions">
                        <button
                          type="button"
                          title="导出为 .txt 文本文件"
                          onClick={() => {
                            const stem = image.name.replace(/\.[^.]+$/, "");
                            downloadTextFile(
                              `${stem}.description.txt`,
                              (image.description ?? "").trim() + "\n",
                            );
                            notify("已导出图片描述文本。");
                          }}
                        >
                          <Download size={12} />
                          .txt
                        </button>
                      </div>
                    )}
                  </div>
                  {descOpen ? (
                    <div className="image-desc-body">
                      <textarea
                        aria-label="图片描述文本"
                        rows={5}
                        placeholder="输入或由「自动标注」生成当前图片的完整描述文本（自动保存并随数据集导出）…"
                        value={image.description ?? ""}
                        onChange={(e) => {
                          const val = e.target.value;
                          updateImage((im) => ({ ...im, description: val }));
                        }}
                      />
                      <div className="image-desc-foot">
                        <span>{(image.description ?? "").length} 字</span>
                        {image.description?.trim() && (
                          <button
                            type="button"
                            className="text-button"
                            onClick={() => {
                              void navigator.clipboard
                                ?.writeText(image.description ?? "")
                                .then(() => notify("已复制图片描述文本。"));
                            }}
                          >
                            <Copy size={12} />
                            复制
                          </button>
                        )}
                      </div>
                    </div>
                  ) : (
                    image.description?.trim() && (
                      <p
                        className="image-desc-preview"
                        onClick={() => setDescOpen(true)}
                      >
                        {image.description}
                      </p>
                    )
                  )}
                </section>

                <div className="query-matrix">
                  <div className="query-matrix-header">
                    <span>按 Query 形式筛选</span>
                    {activeQueryFilter !== "all" && (
                      <button
                        type="button"
                        className="text-button"
                        onClick={() => setActiveQueryFilter("all")}
                      >
                        显示全部 ({image.expressions.length})
                      </button>
                    )}
                  </div>
                  <div className="query-chip-grid">
                        {QUERY_TYPES.map(
                          (spec) => {
                            const Icon = queryIcons[spec.key];
                            const count = expressionsByType[spec.key].length;
                            const isActive = activeQueryFilter === spec.key;
                            return (
                              <button
                                type="button"
                                key={spec.key}
                                className={`query-chip qtype-${spec.key} ${isActive ? "is-active" : ""} ${count > 0 ? "has-items" : ""}`}
                                onClick={() =>
                                  setActiveQueryFilter(
                                    isActive ? "all" : spec.key,
                                  )
                                }
                                title={`${spec.label}：${spec.description}`}
                              >
                                <Icon size={12} />
                                <span>{spec.label}</span>
                                {count > 0 && <b>{count}</b>}
                              </button>
                            );
                          },
                        )}
                  </div>
                </div>

                <div className="query-sections">
                  {visibleQuerySpecs.map((spec) => {
                    const items = expressionsByType[spec.key];
                    const Icon = queryIcons[spec.key];
                    return (
                      <section
                        key={spec.key}
                        className={`query-section qtype-${spec.key} ${items.length === 0 ? "is-empty" : ""}`}
                      >
                        <header className="query-section-head">
                          <div className="query-section-title">
                            <span className={`query-type-icon qtype-${spec.key}`}>
                              <Icon size={13} />
                            </span>
                            <div>
                              <div className="query-section-name">
                                <strong>{spec.label}</strong>
                                <span className="query-section-count">
                                  {items.length}
                                </span>
                              </div>
                              <p className="query-section-hint">
                                {spec.shortHint}
                              </p>
                            </div>
                          </div>
                          <div className="query-section-actions">
                            {spec.geometry === "point" && (
                              <button
                                type="button"
                                className="mini-draw-btn"
                                title="在画布上标点"
                                onClick={() => startGeometry("point")}
                              >
                                <Crosshair size={12} />
                                标点
                              </button>
                            )}
                            {spec.geometry === "line" && (
                              <button
                                type="button"
                                className="mini-draw-btn"
                                title="在画布上画线"
                                onClick={() => startGeometry("line", lineKind)}
                              >
                                <Spline size={12} />
                                画线
                              </button>
                            )}
                            <button
                              type="button"
                              className="mini-add-btn"
                              onClick={() => openExpression(null, spec.key)}
                            >
                              <Plus size={12} />
                              添加
                            </button>
                          </div>
                        </header>

                        {items.length > 0 ? (
                          <div className="expression-list">
                            {items.map((expression) => (
                              <ExpressionCard
                                key={expression.id}
                                expression={expression}
                                image={image}
                                onEdit={() => openExpression(expression)}
                                onFocusElement={(eid) => setSelectedId(eid)}
                              />
                            ))}
                          </div>
                        ) : (
                          <button
                            type="button"
                            className="query-empty-slot"
                            onClick={() => openExpression(null, spec.key)}
                          >
                            <span>
                              例：{spec.examples.join(" / ")}
                            </span>
                            <b>+ 添加</b>
                          </button>
                        )}
                      </section>
                    );
                  })}
                </div>
              </div>
            ) : (
              <>
                <div className="section-heading">
                  <span>已标注图元</span>
                  <span className="section-meta">
                    {image.elements.length} 项
                  </span>
                </div>
                <div className="geometry-quick-bar">
                  <button
                    type="button"
                    onClick={() => startGeometry("polygon")}
                  >
                    <Scan size={13} />+ 区域
                  </button>
                  <button type="button" onClick={() => startGeometry("point")}>
                    <Crosshair size={13} />+ 点
                  </button>
                  <button
                    type="button"
                    onClick={() => startGeometry("line", lineKind)}
                  >
                    <Spline size={13} />+ 线
                  </button>
                </div>
                <div className="element-list">
                  {image.elements.map((element, i) => {
                    const geom = getElementGeometry(element);
                    return (
                      <div
                        key={element.id}
                        className={`element-card ${selectedId === element.id ? "selected" : ""} ${!element.visible ? "is-hidden" : ""}`}
                        style={
                          {
                            "--element-color": element.color,
                          } as React.CSSProperties
                        }
                        onClick={() => {
                          setSelectedId(element.id);
                          setNewRegion(false);
                        }}
                      >
                        <span className="element-swatch" aria-hidden="true" />
                        <span className="element-number">
                          {String(i + 1).padStart(2, "0")}
                        </span>
                        <div className="element-info">
                          <div className="element-name-row">
                            <strong>{element.name}</strong>
                            <span className={`geom-badge geom-${geom.kind}`}>
                              {geom.badge}
                            </span>
                          </div>
                          <span>
                            {
                              image.expressions.filter((e) =>
                                e.elementIds.includes(element.id),
                              ).length
                            }{" "}
                            条 Query
                          </span>
                        </div>
                        <span
                          className="element-actions"
                          onClick={(e) => e.stopPropagation()}
                        >
                          <IconButton
                            title={element.visible ? "隐藏元素" : "显示元素"}
                            onClick={() =>
                              updateImage((im) => ({
                                ...im,
                                elements: im.elements.map((e) =>
                                  e.id === element.id
                                    ? { ...e, visible: !e.visible }
                                    : e,
                                ),
                              }))
                            }
                          >
                            {element.visible ? (
                              <Eye size={14} />
                            ) : (
                              <EyeOff size={14} />
                            )}
                          </IconButton>
                          <div className="menu-container">
                            <IconButton
                              title={`操作 ${element.name}`}
                              onClick={() =>
                                setElementMenu(
                                  elementMenu === element.id
                                    ? null
                                    : element.id,
                                )
                              }
                            >
                              <Ellipsis size={15} />
                            </IconButton>
                            {elementMenu === element.id && (
                              <div
                                className="dropdown element-dropdown"
                                onClick={(e) => e.stopPropagation()}
                              >
                                <button
                                  type="button"
                                  onClick={() => duplicateElement(element.id)}
                                >
                                  <Copy size={13} />
                                  复制元素
                                </button>
                                {geom.kind === "region" && (
                                  <button
                                    type="button"
                                    onClick={() => {
                                      setSelectedId(element.id);
                                      setTool("polygon");
                                      setNewRegion(false);
                                      setElementMenu(null);
                                    }}
                                  >
                                    <Plus size={13} />
                                    追加区域
                                  </button>
                                )}
                                <button
                                  type="button"
                                  className="danger"
                                  onClick={() => deleteElement(element.id)}
                                >
                                  <Trash2 size={13} />
                                  删除元素
                                </button>
                              </div>
                            )}
                          </div>
                        </span>
                      </div>
                    );
                  })}
                </div>
                {!image.elements.length && (
                  <div className="empty-elements">
                    <div>
                      <Scan size={24} />
                    </div>
                    <h3>从一个图元开始</h3>
                    <p>
                      按 2 绘制多边形区域、按 3 标点、按 4 画线，
                      <br />
                      或点击工具栏「RefDet 预标注」自动生成。
                    </p>
                  </div>
                )}
                {selected && (
                  <>
                    <div className="selected-element-properties">
                      <div className="property-label">
                        当前图元
                        <span>
                          #
                          {String(
                            image.elements.indexOf(selected) + 1,
                          ).padStart(2, "0")}
                        </span>
                      </div>
                      <div className="element-name-field">
                        <label
                          className="color-input"
                          title="修改元素颜色"
                          style={{ background: selected.color }}
                        >
                          <input
                            aria-label="元素颜色"
                            type="color"
                            value={selected.color}
                            onChange={(e) =>
                              updateImage((i) => ({
                                ...i,
                                elements: i.elements.map((el) =>
                                  el.id === selected.id
                                    ? { ...el, color: e.target.value }
                                    : el,
                                ),
                              }))
                            }
                          />
                        </label>
                        <input
                          aria-label="元素名称"
                          key={selected.id + selected.name}
                          defaultValue={selected.name}
                          onBlur={(e) => {
                            const name = e.target.value.trim();
                            if (name && name !== selected.name)
                              updateImage((i) => ({
                                ...i,
                                elements: i.elements.map((el) =>
                                  el.id === selected.id ? { ...el, name } : el,
                                ),
                              }));
                          }}
                          onKeyDown={(e) => {
                            if (e.key === "Enter") e.currentTarget.blur();
                          }}
                        />
                        <Pencil size={12} />
                      </div>
                    </div>
                    <div className="expressions-section">
                      <div className="section-heading">
                        <span>
                          关联 Query <b>{linkedExpressions.length}</b>
                        </span>
                        <button
                          type="button"
                          className="text-button"
                          onClick={() => openExpression()}
                        >
                          <Plus size={13} />
                          添加
                        </button>
                      </div>
                      <div className="expression-list">
                        {linkedExpressions.map((expression) => (
                          <ExpressionCard
                            key={expression.id}
                            expression={expression}
                            image={image}
                            onEdit={() => openExpression(expression)}
                            onFocusElement={(eid) => setSelectedId(eid)}
                          />
                        ))}
                        {!linkedExpressions.length && (
                          <button
                            type="button"
                            className="empty-expression"
                            onClick={() => openExpression()}
                          >
                            <Plus size={15} />
                            为当前图元添加第一条 Query
                          </button>
                        )}
                      </div>
                    </div>
                  </>
                )}
              </>
            )}
          </div>

          <div className="annotation-footer">
            <div className="footer-action-row">
              <button
                type="button"
                className="add-element-button"
                onClick={() =>
                  openExpression(
                    null,
                    activeQueryFilter === "all" ? undefined : activeQueryFilter,
                  )
                }
              >
                <Plus size={15} />
                新建 Query
              </button>
              <button
                type="button"
                className="add-element-button"
                onClick={() => startGeometry("polygon")}
              >
                <Scan size={14} />
                画区域
                <kbd>2</kbd>
              </button>
            </div>
            <button
              type="button"
              className={`complete-button ${image.status === "done" ? "is-done" : ""}`}
              onClick={markComplete}
            >
              {image.status === "done" ? (
                <BadgeCheck size={16} />
              ) : (
                <Check size={16} />
              )}{" "}
              {image.status === "done" ? "已完成 · 重新编辑" : "完成这张图像"}
              <ChevronRight size={14} />
            </button>
          </div>
        </aside>}
      </div>

      {toast && (
        <div
          className={`toast ${toast.error ? "error" : ""}`}
          role={toast.error ? "alert" : "status"}
          aria-live={toast.error ? "assertive" : "polite"}
        >
          {toast.error ? <CircleHelp size={16} /> : <Check size={16} />}
          <span>{toast.text}</span>
          <button
            type="button"
            aria-label="关闭提示"
            onClick={() => setToast(null)}
          >
            <X size={14} />
          </button>
        </div>
      )}

      {modal && (
        <div
          className="modal-backdrop"
          onMouseDown={(e) => {
            if (e.target === e.currentTarget && !exporting && !runningRefdet)
              setModal(null);
          }}
        >
          <section
            className={`modal modal-${modal}`}
            role="dialog"
            aria-modal="true"
            aria-labelledby="modal-title"
          >
            <div className="modal-heading">
              <h2 id="modal-title">
                {
                  {
                    help: "Query 标注规范与快捷键",
                    settings: "服务与存储设置",
                    export: "导出数据集",
                    expression: editingExpression
                      ? "编辑指代 Query"
                      : "添加指代 Query",
                    overview: "项目数据概览",
                    project: "项目设置",
                    refdet: "闭环 Agent 自动标注（Pi-Style Loop）",
                    "question-det": "试卷自动框题",
                  }[modal]
                }
              </h2>
              <IconButton
                title="关闭对话框"
                disabled={exporting || runningRefdet}
                onClick={() => setModal(null)}
              >
                <X size={20} />
              </IconButton>
            </div>

            {modal === "expression" && (
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  saveExpression();
                }}
              >
                <label className="form-label">Query 形式</label>
                <div className="modal-query-groups">
                  {QUERY_GROUPS.map((group) => (
                    <div key={group.key} className="modal-query-group">
                      <span className="modal-query-group-title">
                        {group.label}
                      </span>
                      <div className="category-options">
                        {QUERY_TYPES.filter((q) => q.group === group.key).map(
                          (spec) => {
                            const Icon = queryIcons[spec.key];
                            return (
                              <button
                                type="button"
                                key={spec.key}
                                className={`qtype-btn qtype-${spec.key} ${activeExprSpec.key === spec.key ? "selected" : ""}`}
                                onClick={() =>
                                  selectExpressionCategory(spec.label)
                                }
                              >
                                <Icon size={12} />
                                {spec.label}
                              </button>
                            );
                          },
                        )}
                      </div>
                    </div>
                  ))}
                </div>

                <div className={`spec-guide-box qtype-${activeExprSpec.key}`}>
                  <div className="spec-guide-row">
                    <b>定义</b>
                    <span>{activeExprSpec.description}</span>
                  </div>
                  <div className="spec-guide-row">
                    <b>预期</b>
                    <span>{activeExprSpec.expectedOutput}</span>
                  </div>
                  <div className="spec-guide-row">
                    <b>样例</b>
                    <div className="spec-examples">
                      {activeExprSpec.examples.map((ex) => (
                        <button
                          type="button"
                          key={ex}
                          onClick={() => {
                            if (!expressionText.trim()) setExpressionText(ex);
                          }}
                          title="点击填入空白输入框"
                        >
                          {ex}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>

                <label className="form-label" htmlFor="expression-text">
                  Query 文本<span className="required">*</span>
                </label>
                <textarea
                  id="expression-text"
                  autoFocus
                  placeholder={`例如：${activeExprSpec.examples[0]}`}
                  maxLength={1000}
                  rows={2}
                  value={expressionText}
                  onChange={(e) => setExpressionText(e.target.value)}
                />
                <div className="textarea-count">
                  {expressionText.length} / 1000
                </div>

                {activeExprSpec.key === "no_target" ? (
                  <div className="no-target-notice">
                    <Ban size={15} />
                    <span>
                      当前为「无目标 / 拒识」样本，预期输出为<strong>没有任何东西</strong>，无需关联任何图元。
                    </span>
                  </div>
                ) : (
                  <>
                    <label className="form-label">
                      关联图元
                      <span className="field-note">
                        可多选 · 已选择 {expressionLinks.length} 个
                      </span>
                    </label>
                    {sortedLinkElements.length > 0 ? (
                      <div className="link-options">
                        {sortedLinkElements.map((e) => {
                          const geom = getElementGeometry(e);
                          return (
                            <label
                              className={
                                expressionLinks.includes(e.id) ? "selected" : ""
                              }
                              key={e.id}
                            >
                              <input
                                type="checkbox"
                                checked={expressionLinks.includes(e.id)}
                                onChange={(event) =>
                                  setExpressionLinks((ids) =>
                                    event.target.checked
                                      ? [...ids, e.id]
                                      : ids.filter((id) => id !== e.id),
                                  )
                                }
                              />
                              <span
                                className="color-dot"
                                style={{ background: e.color }}
                              />
                              <span>{e.name}</span>
                              <em className={`geom-mini geom-${geom.kind}`}>
                                {geom.badge}
                              </em>
                            </label>
                          );
                        })}
                      </div>
                    ) : (
                      <div className="no-elements-cta">
                        <span>当前图像还没有已标注的图元。</span>
                        <button
                          type="button"
                          className="text-button"
                          onClick={() => {
                            setModal(null);
                            startGeometry(
                              activeExprSpec.geometry === "point"
                                ? "point"
                                : activeExprSpec.geometry === "line"
                                  ? "line"
                                  : "polygon",
                            );
                          }}
                        >
                          先去画布绘制
                        </button>
                      </div>
                    )}
                    {!expressionLinks.length && sortedLinkElements.length > 0 && (
                      <p className="field-hint">
                        非拒识类 Query 需至少关联一个图元。
                      </p>
                    )}
                  </>
                )}

                <div className="modal-footer">
                  {editingExpression && (
                    <button
                      type="button"
                      className="button button-danger"
                      onClick={() => {
                        updateImage((i) => ({
                          ...i,
                          expressions: i.expressions.filter(
                            (e) => e.id !== editingExpression.id,
                          ),
                        }));
                        setModal(null);
                        notify("Query 已删除，可通过撤销恢复。");
                      }}
                    >
                      <Trash2 size={14} />
                      删除
                    </button>
                  )}
                  <span className="spacer" />
                  <button
                    type="button"
                    className="button button-secondary"
                    onClick={() => setModal(null)}
                  >
                    取消
                  </button>
                  <button
                    className="button button-primary"
                    disabled={
                      !expressionText.trim() ||
                      (activeExprSpec.key !== "no_target" &&
                        !expressionLinks.length)
                    }
                  >
                    <Check size={14} />
                    保存 Query
                  </button>
                </div>
              </form>
            )}

            {modal === "question-det" && (
              <QuestionDetModal
                project={project}
                schema={schema}
                settings={settings}
                modelCatalog={modelCatalog}
                defaultModel={selectedModel || settings.refdetModel || modelCatalog.default_model}
                onApplyProject={(nextProject) => {
                  if (!validateProject(nextProject) || !nextProject.questionDocument) {
                    notify("导出的多页题目项目格式校验失败", true);
                    return;
                  }
                  try {
                    const merged = applyQuestions(project, projectForTask(nextProject, task));
                    commit(() => merged);
                  } catch (error) {
                    notify(error instanceof Error ? error.message : "合并失败", true);
                    return;
                  }
                  switchImage(nextProject.images[0].id);
                  setSelectedId(null);
                  setModal(null);
                  notify(
                    `已应用 ${nextProject.images.length} 页题框，可在画布微调`,
                  );
                }}
                notify={notify}
              />
            )}

            {modal === "refdet" && (
              <>
                <div className="harness-pipeline-bar" aria-label="6阶段流水线">
                  {[
                    "1 图片输入",
                    "2 图片描述",
                    "3 生成 Query",
                    "4 定位与路由",
                    "5 多工具执行",
                    "6 自动校验",
                  ].map((label, idx) => {
                    const status = getPipelineStageStatus(idx);
                    return (
                      <span
                        key={label}
                        className={`pipeline-step ${status ? `status-${status}` : ""}`}
                      >
                        {status === "active" && (
                          <LoaderCircle className="spin" size={10} />
                        )}
                        {label}
                      </span>
                    );
                  })}
                </div>

                {!harnessResult && !runningRefdet && !liveStats ? (
                  <>
                    <label className="form-label">
                      选择推理模型
                      <span className="field-note">
                        人民币计费展示（1 USD = ¥{modelCatalog.usd_to_cny_rate}）
                      </span>
                    </label>
                    <div
                      className="model-picker-grid"
                      role="radiogroup"
                      aria-label="选择自动标注模型"
                    >
                      {modelCatalog.models.map((preset) => {
                        const isSelected =
                          effectiveModel.toLowerCase() ===
                          preset.id.toLowerCase();
                        return (
                          <button
                            key={preset.id}
                            type="button"
                            role="radio"
                            aria-checked={isSelected}
                            className={`model-option-card ${isSelected ? "selected" : ""}`}
                            onClick={() => setSelectedModel(preset.id)}
                          >
                            <div className="model-card-head">
                              <strong>{preset.label}</strong>
                              <div className="model-card-badges">
                                {preset.is_default && (
                                  <span className="model-default-tag">默认</span>
                                )}
                                {isSelected && (
                                  <Check
                                    size={14}
                                    className="model-check-icon"
                                  />
                                )}
                              </div>
                            </div>
                            <code className="model-card-id">{preset.id}</code>
                            <div className="model-card-specs">
                              <span>{preset.capabilities}</span>
                              {preset.context_window && (
                                <span>上下文 {preset.context_window}</span>
                              )}
                              {preset.max_output && (
                                <span>输出 {preset.max_output}</span>
                              )}
                            </div>
                            <div className="model-card-price">
                              <span>
                                输入 ¥{formatRateCny(preset.pricing.input_per_m)}
                              </span>
                              <span>
                                命中 ¥
                                {formatRateCny(preset.pricing.cache_hit_per_m)}
                              </span>
                              <span>
                                输出 ¥
                                {formatRateCny(preset.pricing.output_per_m)}
                              </span>
                              <em>/百万tok</em>
                            </div>
                            {preset.native_currency === "USD" && (
                              <div className="model-card-usd">
                                原价 ${preset.native_input_per_m} / 命中 $
                                {preset.native_cache_hit_per_m} / 输出 $
                                {preset.native_output_per_m} ×{" "}
                                {preset.usd_to_cny_rate}
                              </div>
                            )}
                          </button>
                        );
                      })}
                    </div>

                    <label className="form-label">
                      启用的 Query 形式
                      <span className="field-note">
                        已选 {refdetTypes.length} / {QUERY_TYPES.length}
                      </span>
                    </label>
                    <div className="link-options">
                      {QUERY_TYPES.map((spec) => {
                        const checked = refdetTypes.includes(spec.key);
                        const Icon = queryIcons[spec.key];
                        return (
                          <label
                            key={spec.key}
                            className={checked ? "selected" : ""}
                          >
                            <input
                              type="checkbox"
                              checked={checked}
                              onChange={(e) =>
                                setRefdetTypes((prev) =>
                                  e.target.checked
                                    ? [...prev, spec.key]
                                    : prev.filter((k) => k !== spec.key),
                                )
                              }
                            />
                            <Icon size={12} />
                            <span>{spec.label}</span>
                          </label>
                        );
                      })}
                    </div>

                    <div className="harness-guardrails">
                      <label>
                        <span>最大 Query 数</span>
                        <input
                          type="number"
                          min={1}
                          max={80}
                          value={harnessMaxQueries}
                          onChange={(e) =>
                            setHarnessMaxQueries(
                              Math.max(
                                1,
                                Math.min(80, Number(e.target.value) || 36),
                              ),
                            )
                          }
                        />
                      </label>
                      <label>
                        <span>最大迭代轮数</span>
                        <input
                          type="number"
                          min={2}
                          max={30}
                          value={harnessMaxTurns}
                          onChange={(e) =>
                            setHarnessMaxTurns(
                              Math.max(
                                2,
                                Math.min(30, Number(e.target.value) || 12),
                              ),
                            )
                          }
                        />
                      </label>
                      <label>
                        <span>单图预算上限 (¥)</span>
                        <input
                          type="number"
                          min={0.05}
                          max={50}
                          step={0.1}
                          value={harnessMaxCost}
                          onChange={(e) =>
                            setHarnessMaxCost(
                              Math.max(
                                0.05,
                                Math.min(50, Number(e.target.value) || 1),
                              ),
                            )
                          }
                        />
                      </label>
                    </div>

                    <div className="harness-toggles">
                      <p className="harness-router-note">
                        双层多粒度召回：覆盖宏观核心主体并下钻物体内部关键细粒度子件（如接线柱、表盘、指针、正负极、刀片、拉手等），支持一物多表；独立「文本」类别召回文字区域本身、「文本指代」标实体/子件本身；调用文本分割后先看图验收，好则保留、不好再修改。
                      </p>
                      <label className="checkbox-row">
                        <input
                          type="checkbox"
                          checked={harnessVisualInspect}
                          onChange={(e) =>
                            setHarnessVisualInspect(e.target.checked)
                          }
                        />
                        <span>
                          看图自检渲染（render_and_verify）
                          <small>
                            模型在下一轮对照叠加图检查遗漏和偏框。修改后需重新复核，请预留轮次和预算。
                          </small>
                        </span>
                      </label>
                      <label className="checkbox-row">
                        <input
                          type="checkbox"
                          checked={harnessCropZoom}
                          onChange={(e) => setHarnessCropZoom(e.target.checked)}
                        />
                        <span>
                          允许局部裁切放大（crop_zoom）
                          <small>
                            针对小文字、灯芯、交点等细节自动裁切放大再精标。
                          </small>
                        </span>
                      </label>
                      <label className="checkbox-row">
                        <input
                          type="checkbox"
                          checked={harnessImageTools}
                          onChange={(e) => setHarnessImageTools(e.target.checked)}
                        />
                        <span>
                          局部增强与像素级分割
                          <small>
                            放大低对比细节，按颜色或亮度提取轮廓，去除噪点、修补小缝。无需开启 Python 工作台。
                          </small>
                        </span>
                      </label>
                      <label className="checkbox-row">
                        <input
                          type="checkbox"
                          checked={harnessCodeExec}
                          onChange={(e) => setHarnessCodeExec(e.target.checked)}
                        />
                        <span>
                          允许 Python 视觉与几何代码工作台（run_python）
                          <small>
                            模型可自由编写 Python 代码读取原图像素：自定义裁图与坐标网格、对比度/阈值轮廓提取、几何合成与 show_image() 回图检查。
                          </small>
                        </span>
                      </label>
                      <label className="checkbox-row">
                        <input
                          type="checkbox"
                          checked={harnessSam2}
                          onChange={(e) => setHarnessSam2(e.target.checked)}
                        />
                        <span>
                          允许按需调用 SAM2 工具（run_sam2）
                          <small>
                            根据已定位的目标框提取轮廓；旧版服务还可支持正负点提示。
                          </small>
                        </span>
                      </label>
                      <label className="checkbox-row">
                        <input
                          type="checkbox"
                          checked={harnessSegmentImage}
                          onChange={(e) => setHarnessSegmentImage(e.target.checked)}
                        />
                        <span>
                          允许按需调用文本分割（run_segment_image）
                          <small>
                            按类别或描述查找并分割多个实例，由模型自主选择和引用结果。
                          </small>
                        </span>
                      </label>
                      <label className="checkbox-row">
                        <input
                          type="checkbox"
                          checked={harnessVlmPolygon}
                          onChange={(e) =>
                            setHarnessVlmPolygon(e.target.checked)
                          }
                        />
                        <span>
                          允许模型直接多边形描边（vlm_polygon）
                          <small>
                            直接输出紧贴语义边缘的多顶点轮廓。
                          </small>
                        </span>
                      </label>
                    </div>

                    <label className="form-label" htmlFor="refdet-instruction">
                      补充指令 <span className="field-note">可选</span>
                    </label>
                    <textarea
                      id="refdet-instruction"
                      rows={2}
                      value={refdetPrompt}
                      onChange={(e) => setRefdetPrompt(e.target.value)}
                      placeholder="例如：重点关注实验器材局部部件、几何交点、文本标号与拒识样本"
                    />
                  </>
                ) : !harnessResult && liveStats ? (
                  <div className="live-console" aria-live="polite">
                    <div className="live-hud">
                      <div className="live-hud-top">
                        <div className="live-hud-status">
                          <span
                            className={`live-pulse-dot ${runningRefdet ? "is-running" : liveStats.errorMessage ? "is-error" : "is-paused"}`}
                            aria-hidden="true"
                          />
                          <strong className="live-hud-label">
                            {liveStats.activeStatusText}
                          </strong>
                        </div>
                        <div className="live-hud-badges">
                          {liveStats.model && (
                            <span className="live-model-pill">
                              {liveStats.model}
                            </span>
                          )}
                          <span className="live-clock">
                            {formatElapsed(elapsedSec)}
                          </span>
                        </div>
                      </div>

                      <div className="live-budget-row">
                        <span className="live-budget-label">
                          实时成本{" "}
                          <b>
                            {formatCurrency(
                              liveStats.cumulativeCost,
                              liveStats.currency,
                            )}
                          </b>{" "}
                          /{" "}
                          {formatCurrency(
                            liveStats.maxCostCny,
                            liveStats.currency,
                          )}
                        </span>
                        <span className="live-turn-counter">
                          轮次{" "}
                          <b>
                            {String(liveStats.currentTurn).padStart(2, "0")}
                          </b>{" "}
                          / {String(liveStats.maxTurns).padStart(2, "0")}
                        </span>
                      </div>
                      <div className="live-budget-track">
                        <i
                          className={
                            liveStats.cumulativeCost / liveStats.maxCostCny >=
                            0.95
                              ? "is-danger"
                              : liveStats.cumulativeCost /
                                    liveStats.maxCostCny >=
                                  0.75
                                ? "is-warn"
                                : ""
                          }
                          style={{
                            width: `${Math.min(100, (liveStats.cumulativeCost / Math.max(0.01, liveStats.maxCostCny)) * 100)}%`,
                          }}
                        />
                      </div>

                      <div className="live-telemetry-grid">
                        <div>
                          <span>未命中输入</span>
                          <b>{formatTokens(liveStats.uncachedInputTokens)}</b>
                        </div>
                        <div>
                          <span>缓存命中</span>
                          <b>
                            {formatTokens(liveStats.cachedTokens)}
                            {liveStats.cachedTokens +
                              liveStats.uncachedInputTokens >
                              0 && (
                              <small>
                                {" "}
                                (
                                {Math.round(
                                  (liveStats.cachedTokens /
                                    (liveStats.cachedTokens +
                                      liveStats.uncachedInputTokens)) *
                                    100,
                                )}
                                %)
                              </small>
                            )}
                          </b>
                        </div>
                        <div>
                          <span>输出 Token</span>
                          <b>{formatTokens(liveStats.completionTokens)}</b>
                        </div>
                        <div>
                          <span>标注进度</span>
                          <b>
                            {liveStats.annotatedCount}/{liveStats.plannedCount}
                            {liveStats.repairCount > 0 && (
                              <small> · 修 {liveStats.repairCount}</small>
                            )}
                          </b>
                        </div>
                      </div>
                    </div>

                    {liveStats.errorMessage && (
                      <div className="live-alert is-error" role="alert">
                        <AlertCircle size={14} />
                        <span>{liveStats.errorMessage}</span>
                      </div>
                    )}

                    {liveStats.aborted && !liveStats.errorMessage && (
                      <div className="live-alert is-warn">
                        <Square size={12} />
                        <span>
                          已中止执行。你可以查看上方已产生的执行日志，或返回调整参数后重新运行。
                        </span>
                      </div>
                    )}

                    <div className="model-stream-panel">
                      <div className="model-stream-head">
                        <div className="model-stream-title">
                          <MessageSquareText size={13} />
                          <strong>模型流式输出文本</strong>
                          {runningRefdet &&
                          liveTurns.some((t) => t.status === "thinking") ? (
                            <span className="model-stream-live-pill">
                              <i aria-hidden="true" />
                              流式输出中
                            </span>
                          ) : (
                            <span className="model-stream-count">
                              {buildPlainModelOutput(liveTurns).length} 字
                            </span>
                          )}
                        </div>
                        <div className="model-stream-actions">
                          <button
                            type="button"
                            className={showToolArgsStream ? "active" : ""}
                            onClick={() => setShowToolArgsStream((v) => !v)}
                            title="切换是否同步流式显示工具调用参数 JSON"
                          >
                            {showToolArgsStream ? "含工具参数" : "仅正文"}
                          </button>
                          <button
                            type="button"
                            disabled={!buildPlainModelOutput(liveTurns)}
                            onClick={() => {
                              const txt = buildPlainModelOutput(liveTurns);
                              if (!txt) return;
                              navigator.clipboard
                                ?.writeText(txt)
                                .then(() => notify("已复制模型输出文本。"))
                                .catch(() => notify("复制失败。", true));
                            }}
                          >
                            <Copy size={11} />
                            复制
                          </button>
                        </div>
                      </div>
                      <div className="model-stream-body" ref={modelStreamRef}>
                        {renderModelStreamBody(liveTurns, runningRefdet)}
                      </div>
                    </div>

                    {liveStats.plannedQueries.length > 0 && (
                      <div className="live-query-strip">
                        <div className="live-strip-head">
                          <span>
                            已规划 Query（{liveStats.annotatedCount}/
                            {liveStats.plannedQueries.length}）
                          </span>
                        </div>
                        <div className="live-query-chips">
                          {liveStats.plannedQueries.map((q) => {
                            const qState =
                              liveStats.annotatedQueryIds[q.query_id];
                            return (
                              <span
                                key={q.query_id}
                                className={`live-query-chip ${qState ? `is-${qState}` : ""}`}
                                title={`${q.category}: ${q.query}`}
                              >
                                {qState === "repaired" ? (
                                  <RotateCw size={10} />
                                ) : qState === "done" ? (
                                  <Check size={10} />
                                ) : (
                                  <Circle size={7} />
                                )}
                                <code>{q.query_id}</code>
                                <span>{q.query}</span>
                              </span>
                            );
                          })}
                        </div>
                      </div>
                    )}

                    {liveStats.descriptionText && (
                      <div className="live-desc-banner">
                        <div className="live-desc-head">
                          <strong>已生成图片描述</strong>
                          {liveStats.domain && (
                            <span className="status-pill status-done">
                              {liveStats.domain}
                            </span>
                          )}
                        </div>
                        <p>{liveStats.descriptionText}</p>
                      </div>
                    )}

                    <div className="live-turn-feed" ref={streamLogRef}>
                      {renderLiveTurnCards(liveTurns, liveStats.currency)}
                    </div>
                  </div>
                ) : harnessResult ? (
                  <div className="harness-report">
                    <div className="cost-summary-card">
                      <div className="cost-summary-top">
                        <div>
                          <span className="cost-label">
                            本次模型调用成本（
                            {harnessResult.cost.calls?.[0]?.model ||
                              effectiveModel}
                            ）
                          </span>
                          <strong className="cost-total-value">
                            {formatCurrency(
                              harnessResult.cost.total_cost,
                              harnessResult.cost.currency,
                            )}
                          </strong>
                        </div>
                        <span className="cost-rate-badge">
                          输入 ¥
                          {formatRateCny(
                            harnessResult.cost.pricing.input_per_m,
                          )}{" "}
                          · 命中 ¥
                          {formatRateCny(
                            harnessResult.cost.pricing.cache_hit_per_m,
                          )}{" "}
                          · 输出 ¥
                          {formatRateCny(
                            harnessResult.cost.pricing.output_per_m,
                          )}{" "}
                          / 百万tok
                        </span>
                      </div>
                      <div className="cost-breakdown-grid">
                        <div>
                          <span>未命中输入</span>
                          <b>
                            {formatTokens(
                              harnessResult.cost.uncached_input_tokens,
                            )}
                          </b>
                          <small>
                            {formatCurrency(
                              harnessResult.cost.input_cost,
                              harnessResult.cost.currency,
                            )}
                          </small>
                        </div>
                        <div>
                          <span>缓存命中</span>
                          <b>{formatTokens(harnessResult.cost.cached_tokens)}</b>
                          <small>
                            {formatCurrency(
                              harnessResult.cost.cache_hit_cost,
                              harnessResult.cost.currency,
                            )}
                          </small>
                        </div>
                        <div>
                          <span>输出 Token</span>
                          <b>
                            {formatTokens(harnessResult.cost.completion_tokens)}
                          </b>
                          <small>
                            {formatCurrency(
                              harnessResult.cost.output_cost,
                              harnessResult.cost.currency,
                            )}
                          </small>
                        </div>
                        <div>
                          <span>调用次数</span>
                          <b>{harnessResult.cost.total_calls} 次</b>
                          <small>
                            共 {formatTokens(harnessResult.cost.total_tokens)}{" "}
                            tok
                          </small>
                        </div>
                      </div>
                    </div>

                    {Object.keys(harnessResult.tool_stats).length > 0 && (
                      <div className="tool-routing-bar">
                        <span>模型选择的分割工具：</span>
                        {Object.entries(harnessResult.tool_stats).map(
                          ([toolKey, cnt]) => (
                            <span
                              key={toolKey}
                              className={`tool-stat-pill tool-key-${toolKey}`}
                            >
                              {toolDisplayLabels[toolKey] ?? toolKey}{" "}
                              <b>{cnt}</b>
                            </span>
                          ),
                        )}
                      </div>
                    )}

                    <div className="harness-caption-box">
                      <div className="harness-caption-head">
                        <strong>图片描述文本（将一并保存）</strong>
                        <div className="harness-caption-right">
                          <span className="status-pill status-done">
                            {harnessResult.description.domain}
                          </span>
                          <button
                            type="button"
                            className="mini-add-btn"
                            onClick={() => {
                              const stem = image.name.replace(/\.[^.]+$/, "");
                              downloadTextFile(
                                `${stem}.description.txt`,
                                harnessDescDraft.trim() + "\n",
                              );
                              notify("已导出图片描述 .txt 文件。");
                            }}
                          >
                            <Download size={11} />
                            导出 .txt
                          </button>
                        </div>
                      </div>
                      <textarea
                        className="harness-desc-editor"
                        rows={4}
                        value={harnessDescDraft}
                        onChange={(e) => setHarnessDescDraft(e.target.value)}
                      />
                    </div>

                    {liveTurns.length > 0 &&
                      buildPlainModelOutput(liveTurns).length > 0 && (
                        <details className="model-stream-panel is-review">
                          <summary className="model-stream-head">
                            <div className="model-stream-title">
                              <MessageSquareText size={13} />
                              <strong>
                                模型流式输出原文回放（
                                {buildPlainModelOutput(liveTurns).length} 字）
                              </strong>
                            </div>
                            <div
                              className="model-stream-actions"
                              onClick={(e) => e.stopPropagation()}
                            >
                              <button
                                type="button"
                                className={showToolArgsStream ? "active" : ""}
                                onClick={() => setShowToolArgsStream((v) => !v)}
                              >
                                {showToolArgsStream ? "含工具参数" : "仅正文"}
                              </button>
                              <button
                                type="button"
                                onClick={() => {
                                  const txt = buildPlainModelOutput(liveTurns);
                                  if (!txt) return;
                                  navigator.clipboard
                                    ?.writeText(txt)
                                    .then(() => notify("已复制模型输出文本。"))
                                    .catch(() => notify("复制失败。", true));
                                }}
                              >
                                <Copy size={11} />
                                复制
                              </button>
                            </div>
                          </summary>
                          <div className="model-stream-body">
                            {renderModelStreamBody(liveTurns, false)}
                          </div>
                        </details>
                      )}

                    {(liveTurns.length > 0 ||
                      (harnessResult.agent_turns &&
                        harnessResult.agent_turns.length > 0)) && (
                      <details className="agent-trace-box" open>
                        <summary className="agent-trace-head">
                          <strong>
                            Agent 执行过程回放（
                            {harnessResult.agent_turns.length} 轮 · 修正{" "}
                            {harnessResult.repair_count} 次）
                          </strong>
                          <span className={`status-pill ${harnessResult.stop_reason === "finished" ? "status-done" : ""}`}>
                            {harnessResult.stop_reason !== "finished"
                              ? `待复核 · ${harnessResult.stop_reason}`
                              : harnessResult.verification.vlm_verified ? "已看图复核" : "已完成规则校验"}
                          </span>
                        </summary>
                        <div className="live-turn-feed is-review">
                          {liveTurns.length > 0
                            ? renderLiveTurnCards(
                                liveTurns,
                                harnessResult.cost.currency,
                                true,
                              )
                            : harnessResult.agent_turns.map((turn) => (
                                <div
                                  key={turn.turn}
                                  className="agent-turn-item"
                                >
                                  <div className="agent-turn-meta">
                                    <b>
                                      Turn {String(turn.turn).padStart(2, "0")}
                                    </b>
                                    <span>
                                      {(turn.duration_ms / 1000).toFixed(1)}s ·{" "}
                                      {formatCurrency(
                                        turn.turn_cost,
                                        harnessResult.cost.currency,
                                      )}
                                      {turn.cached_tokens > 0
                                        ? ` · 命中 ${formatTokens(turn.cached_tokens)}`
                                        : ""}
                                    </span>
                                  </div>
                                  <div className="agent-tool-chips">
                                    {turn.tool_calls.map((tc, idx) => (
                                      <span
                                        key={`${turn.turn}-${idx}`}
                                        className={`agent-tool-chip ${tc.ok ? "is-ok" : "is-err"}`}
                                        title={tc.result_summary}
                                      >
                                        <code>{tc.name}</code>
                                        <span>{tc.args_summary}</span>
                                        {tc.has_visual_feedback && (
                                          <em>看图</em>
                                        )}
                                      </span>
                                    ))}
                                  </div>
                                </div>
                              ))}
                        </div>
                      </details>
                    )}

                    {harnessResult.preview_image && (
                      <details className="overlay-preview-details">
                        <summary>查看模型自检叠加渲染图</summary>
                        <img
                          src={harnessResult.preview_image}
                          alt="模型自检叠加预览图"
                        />
                      </details>
                    )}

                    <div className="harness-stage-list">
                      {harnessResult.stages.map((st) => (
                        <div key={st.stage} className="harness-stage-row">
                          <span className={`stage-dot status-${st.status}`} />
                          <strong>{st.label}</strong>
                          <span className="stage-summary">{st.summary}</span>
                          <span className="stage-time">
                            {(st.duration_ms / 1000).toFixed(1)}s
                          </span>
                        </div>
                      ))}
                    </div>

                    {harnessResult.verification.issues.length > 0 && (
                      <div className="harness-issues">
                        <strong>
                          校验诊断（{harnessResult.verification.issues.length}）
                        </strong>
                        {harnessResult.verification.issues.map((iss, idx) => (
                          <div
                            key={`${iss.query_id}-${idx}`}
                            className={`issue-item severity-${iss.severity}`}
                          >
                            <span>[{iss.code}]</span> {iss.query} —{" "}
                            {iss.message}
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                ) : null}

                {previewLightbox && (
                  <div
                    className="live-lightbox"
                    onClick={() => setPreviewLightbox(null)}
                  >
                    <div
                      className="live-lightbox-card"
                      onClick={(e) => e.stopPropagation()}
                    >
                      <div className="live-lightbox-head">
                        <span>{previewLightbox.title}</span>
                        <IconButton
                          title="关闭预览"
                          onClick={() => setPreviewLightbox(null)}
                        >
                          <X size={16} />
                        </IconButton>
                      </div>
                      <img
                        src={previewLightbox.src}
                        alt={previewLightbox.title}
                      />
                    </div>
                  </div>
                )}

                <div className="modal-footer">
                  {runningRefdet ? (
                    <>
                      <span className="live-footer-hint">
                        流式实时推送中 · 可随时中止
                      </span>
                      <span className="spacer" />
                      <button
                        type="button"
                        className="button button-danger"
                        onClick={stopRefDet}
                      >
                        <Square size={12} />
                        停止运行
                      </button>
                    </>
                  ) : harnessResult ? (
                    <>
                      <button
                        type="button"
                        className="button button-plain"
                        onClick={resetLiveHarness}
                      >
                        重新配置
                      </button>
                      <span className="spacer" />
                      <button
                        type="button"
                        className="button button-primary"
                        onClick={applyHarnessResult}
                      >
                        <Check size={14} />
                        应用标注（{harnessResult.elements.length} 图元 /{" "}
                        {harnessResult.expressions.length} Query）
                      </button>
                    </>
                  ) : liveStats ? (
                    <>
                      <button
                        type="button"
                        className="button button-plain"
                        onClick={resetLiveHarness}
                      >
                        返回配置
                      </button>
                      <span className="spacer" />
                      <button
                        type="button"
                        className="button button-primary"
                        disabled={!refdetTypes.length}
                        onClick={() => void executeRefDet()}
                      >
                        <RotateCw size={14} />
                        重新运行
                      </button>
                    </>
                  ) : (
                    <>
                      <button
                        type="button"
                        className="button button-plain"
                        onClick={() => {
                          setModal(null);
                          showSettings();
                        }}
                      >
                        <Settings2 size={14} />
                        配置模型 / SAM2
                      </button>
                      <span className="spacer" />
                      <button
                        type="button"
                        className="button button-primary"
                        disabled={!refdetTypes.length}
                        onClick={() => void executeRefDet()}
                      >
                        <Wand2 size={14} />
                        启动闭环 Agent 自动标注
                      </button>
                    </>
                  )}
                </div>
              </>
            )}

            {modal === "export" && (
              <>
                <p className="modal-description">
                  {questionMode ? "按整份试卷导出，保留跨页关系。ZIP 会校验全文，JSON 可保存未完成的草稿。" : "导出完整图元（区域 / 文本 / 点 / 线）、10 类 Query 表达及多对多关联。"}
                </p>
                <label className="form-label">导出范围</label>
                <div className="scope-options">
                  <label>
                    <input
                      type="radio"
                      name="scope"
                      checked={exportScope === "all"}
                      onChange={() => setExportScope("all")}
                    />
                    整个数据集 <span>{project.images.length} 张图像</span>
                  </label>
                  {!questionMode && <label>
                    <input
                      type="radio"
                      name="scope"
                      checked={exportScope === "current"}
                      onChange={() => setExportScope("current")}
                    />
                    当前图像 <span>1 张图像</span>
                  </label>}
                </div>
                <label className="form-label">文件格式</label>
                <div className="format-options">
                  <button
                    type="button"
                    className={exportFormat === "zip" ? "selected" : ""}
                    onClick={() => setExportFormat("zip")}
                  >
                    <FolderOpen size={21} />
                    <strong>{questionMode ? "试卷框题数据集" : "RefSeg / RefDet 数据集"}</strong>
                    <span>{questionMode ? "ZIP · 题框文档 + 项目图像" : "ZIP · 标注 + 图像 + Mask"}</span>
                    {exportFormat === "zip" && <Check size={15} />}
                  </button>
                  <button
                    type="button"
                    className={exportFormat === "json" ? "selected" : ""}
                    onClick={() => setExportFormat("json")}
                  >
                    <FileJson size={21} />
                    <strong>项目文件</strong>
                    <span>JSON · 完整项目，可重新导入</span>
                    {exportFormat === "json" && <Check size={15} />}
                  </button>
                </div>
                {!questionMode && exportFormat === "zip" && (
                  <label className="checkbox-row">
                    <input
                      type="checkbox"
                      checked={includeMasks}
                      onChange={(e) => setIncludeMasks(e.target.checked)}
                    />
                    <span>
                      包含每个元素的二值 PNG Mask
                      <small>原始分辨率，白色前景 / 黑色背景</small>
                    </span>
                  </label>
                )}
                <div className="export-note">
                  <ShieldCheck size={17} />
                  <span>{questionMode ? "整份项目包含嵌入图像、题框、页序及关系。" : "保留多对多关联与拒识空样本，所有图像嵌入项目文件。"}</span>
                </div>
                {exporting && (
                  <div className="export-progress">
                    <i style={{ width: `${exportProgress}%` }} />
                  </div>
                )}
                <div className="modal-footer">
                  <span className="export-total">
                    {questionMode ? `${project.images.length} 页 · ${project.questionDocument?.relations.length ?? 0} 条关系` : <>{exportScope === "all"
                      ? totalElements
                      : image.elements.length}{" "}
                    个图元 ·{" "}
                    {exportScope === "all"
                      ? totalExpressions
                      : image.expressions.length}{" "}
                    条 Query</>}
                  </span>
                  <span className="spacer" />
                  <button
                    type="button"
                    className="button button-primary"
                    disabled={exporting}
                    onClick={async () => {
                      setExporting(true);
                      setExportProgress(0);
                      try {
                        let data = exportScope === "all" ? project : subsetProject(project, [image]);
                        if (data.questionDocument && exportFormat === "zip") {
                          const checked = await validateQuestions(settings, data.questionDocument);
                          if (!checked.validation.passed) throw new Error("题框校验未通过，请在试卷框题中查看问题，或导出 JSON 草稿。");
                          data = { ...data, questionDocument: checked.document };
                        }
                        await exportProject(
                          data,
                          exportFormat,
                          includeMasks,
                          setExportProgress,
                        );
                        setModal(null);
                        notify("数据集已导出。");
                      } catch (error) {
                        notify(
                          error instanceof Error ? error.message : "导出失败",
                          true,
                        );
                      } finally {
                        setExporting(false);
                      }
                    }}
                  >
                    {exporting ? (
                      <LoaderCircle className="spin" size={15} />
                    ) : (
                      <Download size={15} />
                    )}{" "}
                    {exporting ? `正在导出 ${exportProgress}%` : "开始导出"}
                  </button>
                </div>
              </>
            )}

            {modal === "settings" && (
              <>
                <p className="modal-description">
                  {questionMode ? "以下设置仅用于试卷框题。" : "以下设置仅用于指代标注。"}
                </p>
                <div className="settings-section-title">
                  <Database size={16} />
                  <strong>数据服务</strong>
                  <span>FastAPI</span>
                </div>
                <label className="form-label" htmlFor="api-url">
                  后端 API 地址
                </label>
                <input
                  id="api-url"
                  className="text-input"
                  value={settingsDraft.apiUrl}
                  onChange={(e) =>
                    setSettingsDraft((s) => ({ ...s, apiUrl: e.target.value }))
                  }
                  placeholder="/api"
                />
                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={settingsDraft.syncEnabled}
                    onChange={(e) =>
                      setSettingsDraft((s) => ({
                        ...s,
                        syncEnabled: e.target.checked,
                      }))
                    }
                  />
                  <span>
                    自动同步到后端
                    <small>本地自动保存始终启用。远端项目需手动载入。</small>
                  </span>
                </label>

                <div className="settings-section-title">
                  <Wand2 size={16} />
                  <strong>{questionMode ? "框题多模态模型" : "RefDet 多模态模型"}</strong>
                  <span>OpenAI Compatible</span>
                </div>
                <label className="form-label" htmlFor="refdet-url">
                  RefDet Base URL <span className="field-note">可选</span>
                </label>
                <input
                  id="refdet-url"
                  className="text-input"
                  value={settingsDraft.refdetUrl}
                  onChange={(e) =>
                    setSettingsDraft((s) => ({
                      ...s,
                      refdetUrl: e.target.value,
                    }))
                  }
                  placeholder="留空使用后端 REFDET_BASE_URL"
                />
                <div className="settings-two-col">
                  <div>
                    <label className="form-label" htmlFor="refdet-model">
                      模型名称 <span className="field-note">可选</span>
                    </label>
                    <input
                      id="refdet-model"
                      className="text-input"
                      value={settingsDraft.refdetModel}
                      onChange={(e) =>
                        setSettingsDraft((s) => ({
                          ...s,
                          refdetModel: e.target.value,
                        }))
                      }
                      placeholder="留空使用后端 REFDET_MODEL"
                    />
                    <div className="settings-model-chips">
                      {modelCatalog.models.map((preset) => (
                        <button
                          key={preset.id}
                          type="button"
                          className={
                            settingsDraft.refdetModel === preset.id
                              ? "selected"
                              : ""
                          }
                          onClick={() =>
                            setSettingsDraft((s) => ({
                              ...s,
                              refdetModel: preset.id,
                            }))
                          }
                        >
                          {preset.label}
                        </button>
                      ))}
                      {settingsDraft.refdetModel && (
                        <button
                          type="button"
                          onClick={() =>
                            setSettingsDraft((s) => ({ ...s, refdetModel: "" }))
                          }
                        >
                          跟随后端默认
                        </button>
                      )}
                    </div>
                  </div>
                  <div>
                    <label className="form-label" htmlFor="refdet-key">
                      API Key <span className="field-note">可选</span>
                    </label>
                    <input
                      id="refdet-key"
                      type="password"
                      className="text-input"
                      value={settingsDraft.refdetApiKey}
                      onChange={(e) =>
                        setSettingsDraft((s) => ({
                          ...s,
                          refdetApiKey: e.target.value,
                        }))
                      }
                      placeholder="留空使用后端环境变量"
                    />
                  </div>
                </div>

                {!questionMode && <><div className="settings-section-title">
                  <Sparkles size={16} />
                  <strong>分割推理</strong>
                  <span>SAM2 / 文本分割</span>
                </div>
                <label className="form-label" htmlFor="sam-url">
                  SAM 服务地址 <span className="field-note">可选</span>
                </label>
                <input
                  id="sam-url"
                  className="text-input"
                  value={settingsDraft.samUrl}
                  onChange={(e) =>
                    setSettingsDraft((s) => ({ ...s, samUrl: e.target.value }))
                  }
                  placeholder="留空使用后端配置，或填写完整 /segment/sam2 地址"
                />
                <label className="form-label" htmlFor="segment-image-url">
                  文本分割服务地址 <span className="field-note">可选</span>
                </label>
                <input
                  id="segment-image-url"
                  className="text-input"
                  value={settingsDraft.segmentImageUrl}
                  onChange={(e) => setSettingsDraft((s) => ({ ...s, segmentImageUrl: e.target.value }))}
                  placeholder="留空使用后端配置，或填写完整 /segment/image 地址"
                /></>}
                <div className="settings-test">
                  <button
                    type="button"
                    className="button button-secondary"
                    disabled={testing}
                    onClick={async () => {
                      setTesting(true);
                      try {
                        const result = await requestAPI(
                          settingsDraft,
                          "/health",
                        );
                        setTestStatus(
                          `后端已连接 · SAM ${result.sam_configured ? "已配置" : "未配置"} · 文本分割 ${result.segment_image_configured ? "已配置" : "未配置"} · RefDet ${result.refdet_configured ? "已配置" : "未配置"}`,
                        );
                      } catch {
                        setTestStatus("连接失败，请检查地址和后端是否启动。");
                      } finally {
                        setTesting(false);
                      }
                    }}
                  >
                    {testing ? (
                      <LoaderCircle className="spin" size={13} />
                    ) : (
                      <Zap size={13} />
                    )}
                    测试连接
                  </button>
                  <span>{testStatus}</span>
                </div>
                <button
                  type="button"
                  className="remote-load"
                  onClick={async () => {
                    try {
                      const value = projectForTask(await requestAPI(settingsDraft, `/projects/${task}`), task);
                      commit(() => value);
                      switchImage(value.images[0].id);
                      setSelectedId(value.questionDocument ? null : value.images[0].elements[0]?.id ?? null);
                      setModal(null);
                      notify("已载入后端项目，原项目可通过撤销恢复。");
                    } catch (error) {
                      notify(
                        error instanceof Error ? error.message : "载入失败",
                        true,
                      );
                    }
                  }}
                >
                  <ArrowDownToLine size={14} />
                  载入后端项目
                  <ArrowRight size={13} />
                </button>
                <div className="modal-footer">
                  <button
                    type="button"
                    className="button button-plain"
                    onClick={() => setSettingsDraft(defaultSettings)}
                  >
                    恢复默认
                  </button>
                  <span className="spacer" />
                  <button
                    type="button"
                    className="button button-primary"
                    disabled={!settingsDraft.apiUrl.trim()}
                    onClick={() => {
                      const value = {
                        ...settingsDraft,
                        apiUrl: settingsDraft.apiUrl.trim(),
                        samUrl: settingsDraft.samUrl.trim(),
                        segmentImageUrl: settingsDraft.segmentImageUrl.trim(),
                        refdetUrl: settingsDraft.refdetUrl.trim(),
                        refdetApiKey: settingsDraft.refdetApiKey.trim(),
                        refdetModel: settingsDraft.refdetModel.trim(),
                      };
                      setSettings(value);
                      setSelectedModel(value.refdetModel);
                      localStorage.setItem(
                        `grounding-settings:${task}`,
                        JSON.stringify(value),
                      );
                      setModal(null);
                      notify("服务设置已保存。");
                    }}
                  >
                    <Check size={14} />
                    保存设置
                  </button>
                </div>
              </>
            )}

            {modal === "help" && (
              <>
                <p className="modal-description">
                  {questionMode ? "按阅读顺序导入页面。绘制题框后，在右侧修改题号、类别及完整性。跨页续题需核对同题片段与关系，交付前请校验全文。" : "支持 10 种显式 Query 形式（点、线、文本、基础类别、文本指代、状态、空间与方位、序数、部件级指代、无目标 / 拒识）。"}
                </p>
                {!questionMode && <div className="help-query-table">
                  {QUERY_TYPES.map((spec) => (
                    <div key={spec.key} className="help-query-row">
                      <span className={`category-tag qtype-${spec.key}`}>
                        {spec.label}
                      </span>
                      <div>
                        <strong>{spec.description}</strong>
                        <small>
                          例：{spec.examples.join("、")} · {spec.expectedOutput}
                        </small>
                      </div>
                    </div>
                  ))}
                </div>}
                <div className="keyboard-grid">
                  {[
                    ["选择 / 拖动节点", "1"],
                    ["多边形区域", "2"],
                    ["点标注", "3"],
                    ["线标注 (线段/直线/曲线)", "4"],
                    ["画笔补充", "5"],
                    ["橡皮擦除", "6"],
                    ["移动画布", "7 / 空格"],
                    ["完成绘制", "Enter"],
                    ["取消绘制", "Esc"],
                    ["显示 / 隐藏图层", "M"],
                    ["撤销 / 重做", "⌘Z / ⌘⇧Z"],
                    ["适应画布", "0"],
                    ["切换图像", "← / →"],
                    [questionMode ? "删除题框" : "删除元素", "Delete"],
                  ].filter(([, key]) => !questionMode || !["3", "4", "5", "6"].includes(key)).map(([name, key]) => (
                    <div key={name}>
                      <span>{name}</span>
                      <kbd>{key}</kbd>
                    </div>
                  ))}
                </div>
              </>
            )}

            {modal === "overview" && (
              <>
                <p className="modal-description">
                  {project.name} <span className="dot-separator">·</span>{" "}
                  {questionMode ? "试卷框题" : "指代标注"}
                </p>
                <div className="overview-stats">
                  {[
                    [project.images.length, "项目图像"],
                    questionMode ? [project.questionDocument?.pages.reduce((count, page) => count + page.regions.length, 0) ?? 0, "题框"] : [totalElements, "标注图元"],
                    questionMode ? [project.questionDocument?.relations.length ?? 0, "关系"] : [totalExpressions, "指代 Query"],
                    [
                      formatCurrency(totalProjectCost, projectCurrency),
                      `累计成本 (${formatTokens(totalProjectTokens)} tok)`,
                    ],
                  ].map(([value, label]) => (
                    <div key={label}>
                      <strong>{value}</strong>
                      <span>{label}</span>
                    </div>
                  ))}
                </div>
                <div className="overview-completion">
                  <span>完成进度</span>
                  <b>
                    {completeCount} / {project.images.length}
                  </b>
                </div>
                <div className="progress-track">
                  <i
                    style={{
                      width: `${(completeCount / project.images.length) * 100}%`,
                    }}
                  />
                </div>
                <div className="overview-list">
                  {project.images.map((item) => (
                    <button
                      type="button"
                      key={item.id}
                      onClick={() => {
                        switchImage(item.id);
                        setModal(null);
                      }}
                    >
                      <img src={item.src} alt="" />
                      <span>
                        <strong>{item.name}</strong>
                        <small>
                          {questionMode ? `${questionPages.get(item.id)?.regions.length ?? 0} 个题框` : `${item.elements.length} 个图元 · ${item.expressions.length} 条 Query`}
                          {item.cost
                            ? ` · ${formatCurrency(item.cost.total_cost, item.cost.currency)}`
                            : ""}
                          {item.description?.trim() ? " · 已存图述" : ""}
                        </small>
                      </span>
                      <span className={`status-pill status-${taskStatus(item)}`}>
                        <i aria-hidden="true" />
                        {statusLabels[taskStatus(item)]}
                      </span>
                      <ChevronRight size={14} />
                    </button>
                  ))}
                </div>
              </>
            )}

            {modal === "project" && (
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  if (!projectName.trim()) return;
                  commit((p) => ({ ...p, name: projectName.trim() }));
                  setModal(null);
                  notify("项目名称已更新。");
                }}
              >
                <p className="modal-description">
                  修改当前{questionMode ? "试卷框题" : "指代标注"}项目名称。
                </p>
                <label className="form-label" htmlFor="project-name">
                  项目名称
                </label>
                <input
                  id="project-name"
                  className="text-input"
                  autoFocus
                  maxLength={60}
                  value={projectName}
                  onChange={(e) => setProjectName(e.target.value)}
                />
                <div className="project-type">
                  <Scan size={20} />
                  <div>
                    <strong>Referring Detection &amp; Segmentation</strong>
                    <span>点 · 线 · 区域多维指代 · 部件级分割 · 拒识样本</span>
                  </div>
                  <Check size={17} />
                </div>
                <div className="modal-footer">
                  <button
                    type="button"
                    className="button button-secondary"
                    onClick={() => setModal(null)}
                  >
                    取消
                  </button>
                  <span className="spacer" />
                  <button
                    className="button button-primary"
                    disabled={!projectName.trim()}
                  >
                    保存项目
                  </button>
                </div>
              </form>
            )}
          </section>
        </div>
      )}
    </div>
  );
}

function CrosshairIcon() {
  return (
    <svg width="13" height="13" viewBox="0 0 16 16" fill="none">
      <path d="M8 1v14M1 8h14" stroke="currentColor" strokeWidth="1.4" />
      <circle cx="8" cy="8" r="4" stroke="currentColor" strokeWidth="1.4" />
    </svg>
  );
}

function ExpressionCard({
  expression,
  image,
  onEdit,
  onFocusElement,
}: {
  expression: Expression;
  image: ImageRecord;
  onEdit: () => void;
  onFocusElement: (elementId: string) => void;
}) {
  const spec = getQuerySpec(expression.category);
  const isNeg = spec.key === "no_target";
  const linked = expression.elementIds
    .map((id) => image.elements.find((e) => e.id === id))
    .filter((e): e is Element => Boolean(e));

  return (
    <div
      className={`expression-card ${!isNeg && !linked.length ? "unlinked" : ""} ${isNeg ? "is-no-target" : ""}`}
      onClick={onEdit}
      role="button"
      tabIndex={0}
      onKeyDown={(e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          onEdit();
        }
      }}
    >
      <div className="expression-card-top">
        <span className={`category-tag qtype-${spec.key}`}>{spec.label}</span>
        <Pencil size={12} />
      </div>
      <p>{expression.text}</p>
      {isNeg ? (
        <div className="no-target-badge">
          <Ban size={11} />
          <span>预期空输出 · 画面中无目标</span>
        </div>
      ) : linked.length > 0 ? (
        <div
          className="expression-target-pills"
          onClick={(e) => e.stopPropagation()}
        >
          {linked.map((el) => {
            const geom = getElementGeometry(el);
            return (
              <button
                type="button"
                key={el.id}
                className="target-pill"
                title={`定位到图元「${el.name}」`}
                onClick={() => onFocusElement(el.id)}
              >
                <span
                  className="color-dot"
                  style={{ background: el.color }}
                />
                <span>{el.name}</span>
                <em className={`geom-mini geom-${geom.kind}`}>{geom.badge}</em>
              </button>
            );
          })}
        </div>
      ) : (
        <div className="unlinked-note">尚未关联图元 · 点击补全</div>
      )}
    </div>
  );
}
