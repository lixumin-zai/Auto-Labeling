import { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  ArrowDown,
  ArrowUp,
  BadgeCheck,
  BookOpenCheck,
  Check,
  Download,
  Expand,
  FileJson,
  ImagePlus,
  Layers,
  Link2,
  LoaderCircle,
  Play,
  Sparkles,
  Square,
  Upload,
  X,
} from "lucide-react";
import type { ImageRecord, Project } from "./model";
import {
  DEFAULT_QUESTION_DET_POLICY,
  downloadDataUrl,
  downloadJsonFile,
  fetchQuestionDetSimulation,
  readImage,
  streamQuestionDetAutoLabel,
} from "./services";
import type {
  ModelCatalog,
  QuestionDetPolicy,
  QuestionDetRunResult,
  QuestionSchema,
  QuestionDetStreamEvent,
  Settings,
} from "./services";

type Props = {
  project: Project;
  settings: Settings;
  modelCatalog: ModelCatalog;
  defaultModel: string;
  schema?: QuestionSchema;
  onApplyProject: (nextProject: Project) => void;
  notify: (message: string) => void;
};

const STAGE_LIST = [
  { key: "ingest", label: "多页摄取" },
  { key: "detect", label: "细粒度检测" },
  { key: "repair", label: "视觉自检" },
  { key: "cross_page", label: "跨页衔接" },
  { key: "finalize", label: "拼图导出" },
];

export function QuestionDetModal({
  project,
  settings,
  modelCatalog,
  defaultModel,
  onApplyProject,
  schema,
  notify,
}: Props) {
  const [pageList, setPageList] = useState<ImageRecord[]>(() => project.images);
  const [selectedIds, setSelectedIds] = useState<string[]>(() =>
    project.questionDocument?.pages.map((page) => page.image_id) ?? project.images.map((im) => im.id),
  );
  const [documentName, setDocumentName] = useState(
    () => project.questionDocument?.document_name ?? `${project.name || "试卷"}-多页题框`,
  );
  const [policy, setPolicy] = useState<QuestionDetPolicy>({
    ...(project.questionDocument?.policy ?? schema?.policy_defaults ?? DEFAULT_QUESTION_DET_POLICY),
  });
  const [selectedModel, setSelectedModel] = useState(
    () => defaultModel || modelCatalog.default_model || "",
  );
  const [maxRepairTurns, setMaxRepairTurns] = useState(1);
  const [concurrency, setConcurrency] = useState(2);
  const [maxCostCny, setMaxCostCny] = useState(3.0);
  const [alwaysVerifyBoundaries, setAlwaysVerifyBoundaries] = useState(false);
  const [extraInstruction, setExtraInstruction] = useState("");

  const [running, setRunning] = useState(false);
  const [activeStage, setActiveStage] = useState<string>("");
  const [completedStages, setCompletedStages] = useState<string[]>([]);
  const [logs, setLogs] = useState<string[]>([]);
  const [liveCost, setLiveCost] = useState(0);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [result, setResult] = useState<QuestionDetRunResult | null>(null);
  const [resultTab, setResultTab] = useState<
    "macro" | "fine" | "entities" | "validation"
  >("macro");
  const [zoomImage, setZoomImage] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  const orderedSelectedPages = useMemo(() => {
    const idSet = new Set(selectedIds);
    return pageList.filter((im) => idSet.has(im.id));
  }, [pageList, selectedIds]);

  function togglePage(id: string) {
    setSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id],
    );
  }

  function movePage(index: number, delta: -1 | 1) {
    const target = index + delta;
    if (target < 0 || target >= pageList.length) return;
    setPageList((prev) => {
      const next = [...prev];
      const [item] = next.splice(index, 1);
      next.splice(target, 0, item);
      return next;
    });
  }

  async function handleUploadPages(files: FileList | null) {
    if (!files?.length) return;
    try {
      const sorted = Array.from(files).sort((a, b) =>
        a.name.localeCompare(b.name, undefined, { numeric: true }),
      );
      const loaded: ImageRecord[] = [];
      for (const f of sorted) {
        loaded.push(await readImage(f));
      }
      const keep = (id: string) => !!project.questionDocument || id !== "question-example";
      setPageList((prev) => [...prev.filter((image) => keep(image.id)), ...loaded]);
      setSelectedIds((prev) => [...prev.filter(keep), ...loaded.map((im) => im.id)]);
      notify(`已添加 ${loaded.length} 页图像到多页序列`);
    } catch (err) {
      notify(err instanceof Error ? err.message : "上传多页图像失败");
    }
  }

  function pushLog(line: string) {
    setLogs((prev) => [...prev.slice(-120), line]);
  }

  async function runAutoLabel() {
    if (!orderedSelectedPages.length) {
      notify("请至少选择 1 页图像");
      return;
    }
    if (orderedSelectedPages.length > 40) {
      setErrorMsg("每次最多处理 40 页，请调整勾选范围。");
      return;
    }
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setRunning(true);
    setErrorMsg(null);
    setResult(null);
    setLogs([]);
    setLiveCost(0);
    setActiveStage("ingest");
    setCompletedStages([]);

    const stageOrder = STAGE_LIST.map((s) => s.key);
    try {
      const res = await streamQuestionDetAutoLabel(
        settings,
        orderedSelectedPages,
        {
          documentName,
          policy,
          extraInstruction,
          maxRepairTurns,
          concurrency,
          maxCostCny,
          alwaysVerifyPageBoundaries: alwaysVerifyBoundaries,
          model: selectedModel || undefined,
          signal: ctrl.signal,
          onEvent: (evt: QuestionDetStreamEvent) => {
            if (evt.type === "start") {
              pushLog(
                `启动任务「${evt.document_name}」· ${evt.page_count} 页 · 模型 ${evt.model} · 预算上限 ¥${evt.max_cost_cny.toFixed(2)}`,
              );
            } else if (evt.type === "stage_start") {
              setActiveStage(evt.stage);
              const idx = stageOrder.indexOf(evt.stage);
              if (idx > 0) {
                setCompletedStages(stageOrder.slice(0, idx));
              }
              pushLog(`▶ 阶段 [${evt.label}] 开始`);
            } else if (evt.type === "page_detected") {
              setLiveCost(evt.cumulative_cost);
              pushLog(
                `  Page ${evt.page_index} (${evt.name}): 检出 ${evt.region_count} 个细粒度区域 (${evt.layout_type}${evt.printed_page_no ? `, 页码 ${evt.printed_page_no}` : ""})`,
              );
            } else if (evt.type === "page_verified") {
              setLiveCost(evt.cumulative_cost);
              pushLog(
                `  Page ${evt.page_index} 自检第 ${evt.turn} 轮: 修复 ${evt.applied_patches} 处${evt.review_note ? ` (${evt.review_note})` : ""}`,
              );
            } else if (evt.type === "cross_page_checked") {
              setLiveCost(evt.cumulative_cost);
              pushLog(
                `  跨页核查 P${evt.prev_page}↔P${evt.next_page}: ${evt.pages_continuous ? `连续 (合并 ${evt.merged_count} 处)` : `断层防误连 (${evt.discontinuity_reason || "缺页"})`}`,
              );
            } else if (evt.type === "result") {
              setCompletedStages(stageOrder);
              setActiveStage("");
              pushLog(
                `✔ 完成！共 ${evt.result.validation.total_entities} 个逻辑实体 / ${evt.result.validation.total_regions} 个多边形区域 / ${evt.result.validation.total_relations} 条关系`,
              );
            }
          },
        },
      );
      setResult(res);
      setResultTab("macro");
    } catch (err) {
      if ((err as Error)?.name === "AbortError") {
        pushLog("⏹ 用户已中止运行");
        notify("已中止多页题目检测");
      } else {
        const msg = err instanceof Error ? err.message : "多页题目检测执行失败";
        setErrorMsg(msg);
        pushLog(`✖ ${msg}`);
      }
    } finally {
      setRunning(false);
    }
  }

  async function runSimulation() {
    setRunning(true);
    setErrorMsg(null);
    setLogs(["▶ 正在载入内置 6 页 · 25 类全场景仿真测试集（0 费用）…"]);
    try {
      const res = await fetchQuestionDetSimulation(settings);
      setResult(res);
      setCompletedStages(STAGE_LIST.map((s) => s.key));
      setActiveStage("");
      setResultTab("macro");
      pushLog(
        `✔ 仿真集就绪：${res.validation.total_pages} 页 / ${res.validation.total_entities} 逻辑实体 / ${res.validation.total_regions} 多边形区域 / ${res.validation.total_relations} 条关系 / ${res.validation.cross_page_entities} 跨页 / ${res.validation.incomplete_entities} 残缺`,
      );
      notify("已载入 25 类全场景多页仿真样例");
    } catch (err) {
      const msg =
        err instanceof Error
          ? err.message
          : "无法连接后端，请确认 FastAPI 服务已启动 (:8174)";
      setErrorMsg(msg);
    } finally {
      setRunning(false);
    }
  }

  return (
    <div className="qdet-modal">
      <div className="qdet-top-bar">
        <div className="qdet-top-desc">
          <BookOpenCheck size={16} />
          <span>
            按阅读顺序选择页面。应用结果会{project.questionDocument ? "替换整份题框文档" : "创建题框文档"}，未选页面的旧题框会移除，可撤销。
          </span>
        </div>
        <button
          type="button"
          className="qdet-sim-btn"
          disabled={running}
          onClick={runSimulation}
          title="零费用载入内置 6 页 25 类全场景仿真测试集与双视图拼图"
        >
          <Sparkles size={14} />
          <span>载入 25 类全场景仿真</span>
        </button>
      </div>

      <div className="qdet-layout">
        {/* Left: Configuration & Page Sequence */}
        <div className="qdet-sidebar">
          <div className="qdet-section">
            <div className="qdet-section-head">
              <label className="form-label" htmlFor="qdet-doc-name">
                文档名称与多页序列（已选 {orderedSelectedPages.length} /{" "}
                {pageList.length} 页）
              </label>
              <button
                type="button"
                className="qdet-mini-btn"
                onClick={() => fileInputRef.current?.click()}
                disabled={running}
              >
                <ImagePlus size={12} />
                添加页面
              </button>
              <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                multiple
                hidden
                onChange={(e) => {
                  handleUploadPages(e.target.files);
                  e.target.value = "";
                }}
              />
            </div>
            <input
              id="qdet-doc-name"
              maxLength={120}
              className="text-input"
              value={documentName}
              onChange={(e) => setDocumentName(e.target.value)}
              disabled={running}
              placeholder="输入多页文档名称"
            />
            <div className="qdet-page-list">
              {pageList.map((im, idx) => {
                const checked = selectedIds.includes(im.id);
                return (
                  <div
                    key={im.id}
                    className={`qdet-page-row ${checked ? "selected" : ""}`}
                  >
                    <label className="qdet-page-check">
                      <input
                        type="checkbox"
                        checked={checked}
                        disabled={running}
                        onChange={() => togglePage(im.id)}
                      />
                      <span className="qdet-page-idx">P{idx}</span>
                      <span className="qdet-page-name" title={im.name}>
                        {im.name}
                      </span>
                      <span className="qdet-page-dim">
                        {im.width}×{im.height}
                      </span>
                    </label>
                    <div className="qdet-page-arrows">
                      <button
                        type="button"
                        disabled={running || idx === 0}
                        onClick={() => movePage(idx, -1)}
                        title="上移一页"
                      >
                        <ArrowUp size={12} />
                      </button>
                      <button
                        type="button"
                        disabled={running || idx === pageList.length - 1}
                        onClick={() => movePage(idx, 1)}
                        title="下移一页"
                      >
                        <ArrowDown size={12} />
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="qdet-section">
            <label className="form-label">拆分与绑定规则 · v{schema?.schema_version ?? "1.0"}</label>
            <div className="qdet-toggle-grid">
              {(
                [
                  ["split_sub_questions", "拆分子小题并保留父子关系"],
                  ["split_handwriting", "手写解答拆开标类并绑定"],
                  ["split_shared_materials", "公共题干/共用图拆框绑定"],
                  ["split_cloze_items", "完形填空拆框并绑定短文"],
                  ["include_examples", "标注例题/典例 (example)"],
                  ["include_printed_solutions", "标注印刷解析 (solution)"],
                  ["enable_cross_page", "启用跨页衔接与缺页防误连"],
                  ["macro_include_handwriting", "样例总览框包入关联手写"],
                ] as const
              ).map(([key, label]) => (
                <label key={key} className="qdet-toggle-item">
                  <input
                    type="checkbox"
                    checked={policy[key]}
                    disabled={running}
                    onChange={(e) =>
                      setPolicy((p) => ({ ...p, [key]: e.target.checked }))
                    }
                  />
                  <span>{label}</span>
                </label>
              ))}
            </div>
          </div>

          <div className="qdet-section qdet-params-row">
            <div>
              <label className="form-label" htmlFor="qdet-model">
                多模态模型
              </label>
              <select
                id="qdet-model"
                className="text-input"
                value={selectedModel}
                disabled={running}
                onChange={(e) => setSelectedModel(e.target.value)}
              >
                {modelCatalog.models.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label} ({m.id})
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="form-label" htmlFor="qdet-order">
                配图/题干分块序
              </label>
              <select
                id="qdet-order"
                className="text-input"
                value={policy.fragment_order_rule}
                disabled={running}
                onChange={(e) =>
                  setPolicy((p) => ({
                    ...p,
                    fragment_order_rule: e.target
                      .value as QuestionDetPolicy["fragment_order_rule"],
                  }))
                }
              >
                <option value="reference_hybrid">样例规则（同栏空间/跨栏主从）</option>
                <option value="logical_first">纯逻辑优先（先文后图）</option>
                <option value="spatial">纯空间阅读序</option>
              </select>
            </div>
          </div>

          <div className="qdet-section qdet-params-triple">
            <div>
              <label className="form-label" htmlFor="qdet-repair">
                自检轮数
              </label>
              <input
                id="qdet-repair"
                type="number"
                className="text-input"
                min={0}
                max={3}
                value={maxRepairTurns}
                disabled={running}
                onChange={(e) => setMaxRepairTurns(Number(e.target.value))}
              />
            </div>
            <div>
              <label className="form-label" htmlFor="qdet-conc">
                单页并发
              </label>
              <input
                id="qdet-conc"
                type="number"
                className="text-input"
                min={1}
                max={6}
                value={concurrency}
                disabled={running}
                onChange={(e) => setConcurrency(Number(e.target.value))}
              />
            </div>
            <div>
              <label className="form-label" htmlFor="qdet-budget">
                预算上限(¥)
              </label>
              <input
                id="qdet-budget"
                type="number"
                step="0.5"
                className="text-input"
                min={0.1}
                max={100}
                value={maxCostCny}
                disabled={running}
                onChange={(e) => setMaxCostCny(Number(e.target.value))}
              />
            </div>
          </div>

          <div className="qdet-section">
            <label className="qdet-toggle-item">
              <input
                type="checkbox"
                checked={alwaysVerifyBoundaries}
                disabled={running}
                onChange={(e) => setAlwaysVerifyBoundaries(e.target.checked)}
              />
              <span>强制对每一对相邻页做跨页视觉核查</span>
            </label>
            <input
              className="text-input"
              value={extraInstruction}
              disabled={running}
              onChange={(e) => setExtraInstruction(e.target.value)}
              placeholder="补充领域提示（可选，如：英语阅读含七选五、物理电路图需紧包标号）"
            />
          </div>

          <div className="qdet-run-actions">
            {running ? (
              <button
                type="button"
                className="qdet-stop-btn"
                onClick={() => abortRef.current?.abort()}
              >
                <Square size={14} />
                <span>停止运行</span>
              </button>
            ) : (
              <button
                type="button"
                className="primary-button qdet-start-btn"
                onClick={runAutoLabel}
                disabled={!orderedSelectedPages.length}
              >
                <Play size={14} />
                <span>启动多页闭环题框标注</span>
              </button>
            )}
          </div>
        </div>

        {/* Right: Live HUD + Dual-Mode Preview + Relation Inspector */}
        <div className="qdet-main">
          {/* 5-Stage Progress Strip */}
          <div className="qdet-stage-strip">
            {STAGE_LIST.map((st, i) => {
              const done = completedStages.includes(st.key);
              const active = activeStage === st.key;
              return (
                <div
                  key={st.key}
                  className={`qdet-stage-pill ${done ? "done" : ""} ${active ? "active" : ""}`}
                >
                  <span className="qdet-stage-num">
                    {done ? <Check size={11} /> : active ? <LoaderCircle size={11} className="spin" /> : i + 1}
                  </span>
                  <span>{st.label}</span>
                </div>
              );
            })}
            <div className="qdet-cost-chip">
              ¥{(result?.cost?.total_cost ?? liveCost).toFixed(4)}
            </div>
          </div>

          {errorMsg && (
            <div className="qdet-error-banner">
              <AlertCircle size={15} />
              <span>{errorMsg}</span>
            </div>
          )}

          {result ? (
            <div className="qdet-result-panel">
              {/* KPI Summary Strip */}
              <div className="qdet-kpi-row">
                <div className="qdet-kpi">
                  <span>页数</span>
                  <strong>{result.validation.total_pages}</strong>
                </div>
                <div className="qdet-kpi">
                  <span>逻辑实体</span>
                  <strong>{result.validation.total_entities}</strong>
                </div>
                <div className="qdet-kpi">
                  <span>多边形区域</span>
                  <strong>{result.validation.total_regions}</strong>
                </div>
                <div className="qdet-kpi">
                  <span>关联关系</span>
                  <strong>{result.validation.total_relations}</strong>
                </div>
                <div className="qdet-kpi">
                  <span>跨页实体</span>
                  <strong>{result.validation.cross_page_entities}</strong>
                </div>
                <div className="qdet-kpi">
                  <span>残缺题</span>
                  <strong>{result.validation.incomplete_entities}</strong>
                </div>
                <div
                  className={`qdet-kpi ${result.validation.passed ? "ok" : "warn"}`}
                >
                  <span>规则校验</span>
                  <strong>
                    {result.validation.passed
                      ? "通过"
                      : `${result.validation.error_count} 错`}
                  </strong>
                </div>
              </div>

              {/* Result Tabs */}
              <div className="qdet-tabs">
                <button
                  type="button"
                  className={resultTab === "macro" ? "active" : ""}
                  onClick={() => setResultTab("macro")}
                >
                  <Layers size={13} />
                  样例同款总览 (Macro)
                </button>
                <button
                  type="button"
                  className={resultTab === "fine" ? "active" : ""}
                  onClick={() => setResultTab("fine")}
                >
                  <Sparkles size={13} />
                  细粒度多边形 (Fine)
                </button>
                <button
                  type="button"
                  className={resultTab === "entities" ? "active" : ""}
                  onClick={() => setResultTab("entities")}
                >
                  <Link2 size={13} />
                  实体与关系 ({result.document.entities.length})
                </button>
                <button
                  type="button"
                  className={resultTab === "validation" ? "active" : ""}
                  onClick={() => setResultTab("validation")}
                >
                  <BadgeCheck size={13} />
                  校验与日志 ({result.validation.issues.length})
                </button>
              </div>

              <div className="qdet-tab-body">
                {resultTab === "macro" && result.overview_macro_image && (
                  <div className="qdet-preview-box">
                    <img
                      src={result.overview_macro_image}
                      alt="Macro 多页总览图"
                      onClick={() =>
                        setZoomImage(result.overview_macro_image || null)
                      }
                    />
                    <button
                      type="button"
                      className="qdet-zoom-btn"
                      onClick={() =>
                        setZoomImage(result.overview_macro_image || null)
                      }
                    >
                      <Expand size={13} /> 点击全屏放大
                    </button>
                  </div>
                )}

                {resultTab === "fine" && result.overview_fine_image && (
                  <div className="qdet-preview-box">
                    <img
                      src={result.overview_fine_image}
                      alt="Fine 细粒度多边形总览图"
                      onClick={() =>
                        setZoomImage(result.overview_fine_image || null)
                      }
                    />
                    <button
                      type="button"
                      className="qdet-zoom-btn"
                      onClick={() =>
                        setZoomImage(result.overview_fine_image || null)
                      }
                    >
                      <Expand size={13} /> 点击全屏放大
                    </button>
                  </div>
                )}

                {resultTab === "entities" && (
                  <div className="qdet-entity-split">
                    <div className="qdet-entity-list">
                      <h4>逻辑实体（q_label + 全局 bind_id）</h4>
                      {result.document.entities.map((ent) => (
                        <div key={ent.bind_id} className="qdet-entity-card">
                          <span
                            className="qdet-dot"
                            style={{ background: ent.color }}
                          />
                          <div className="qdet-entity-info">
                            <div className="qdet-entity-title">
                              <strong>{ent.q_label}</strong>
                              <code>{ent.bind_id}</code>
                              <span className="qdet-badge">
                                {ent.primary_category}
                              </span>
                              <span className="qdet-badge">
                                P{ent.page_indices.join(",P")}
                              </span>
                              {ent.is_cross_page && (
                                <span className="qdet-badge accent">跨页</span>
                              )}
                              {ent.is_cross_column && (
                                <span className="qdet-badge accent">跨栏</span>
                              )}
                              {ent.completeness !== "complete" && (
                                <span className="qdet-badge danger">
                                  {schema?.completeness_statuses.find((item) => item.key === ent.completeness)?.label ||
                                    ent.completeness}
                                </span>
                              )}
                            </div>
                            <div className="qdet-entity-meta">
                              区域 {ent.region_refs.length} 个
                              {ent.parent_bind_id
                                ? ` · 父实体 ${ent.parent_bind_id}`
                                : ""}
                              {ent.sub_question_bind_ids.length
                                ? ` · 小题 ${ent.sub_question_bind_ids.length} 道`
                                : ""}
                              {ent.shared_material_bind_ids.length
                                ? ` · 引用公共题干 ${ent.shared_material_bind_ids.join(",")}`
                                : ""}
                              {ent.handwriting_bind_ids.length
                                ? ` · 关联手写 ${ent.handwriting_bind_ids.length} 块`
                                : ""}
                            </div>
                          </div>
                        </div>
                      ))}
                    </div>

                    <div className="qdet-rel-list">
                      <h4>显式关系边（{result.document.relations.length}）</h4>
                      {result.document.relations.map((rel) => (
                        <div key={rel.relation_id} className="qdet-rel-row">
                          <span className="qdet-badge">
                            {schema?.relations.find((item) => item.key === rel.type)?.label || rel.type}
                          </span>
                          <code>{rel.source_bind_id}</code>
                          <span>→</span>
                          <code>{rel.target_bind_id}</code>
                          {rel.cross_page && (
                            <span className="qdet-badge accent">跨页</span>
                          )}
                          {rel.note && (
                            <span className="qdet-rel-note">{rel.note}</span>
                          )}
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {resultTab === "validation" && (
                  <div className="qdet-val-panel">
                    {result.validation.issues.length === 0 ? (
                      <div className="qdet-val-ok">
                        <BadgeCheck size={16} />
                        全部确定性几何、图题匹配与关系完整性校验通过（0 Error / 0 Warning）。
                      </div>
                    ) : (
                      result.validation.issues.map((iss, idx) => (
                        <div
                          key={idx}
                          className={`qdet-issue-row ${iss.severity}`}
                        >
                          <strong>[{iss.code}]</strong>
                          <span>{iss.message}</span>
                        </div>
                      ))
                    )}
                    {logs.length > 0 && (
                      <pre className="qdet-log-pre">{logs.join("\n")}</pre>
                    )}
                  </div>
                )}
              </div>

              {/* Action Footer */}
              <div className="qdet-footer-actions">
                <button
                  type="button"
                  className="secondary-button"
                  onClick={() =>
                    downloadJsonFile(
                      result.document,
                      `${result.document.document_name}-questions.json`,
                    )
                  }
                >
                  <FileJson size={14} /> 导出 questions.json
                </button>
                {result.overview_macro_image && (
                  <button
                    type="button"
                    className="secondary-button"
                    onClick={() =>
                      downloadDataUrl(
                        result.overview_macro_image!,
                        `${result.document.document_name}-overview-macro.jpg`,
                      )
                    }
                  >
                    <Download size={14} /> 下载总览图 (Macro)
                  </button>
                )}
                {result.overview_fine_image && (
                  <button
                    type="button"
                    className="secondary-button"
                    onClick={() =>
                      downloadDataUrl(
                        result.overview_fine_image!,
                        `${result.document.document_name}-overview-fine.jpg`,
                      )
                    }
                  >
                    <Download size={14} /> 下载细粒度图 (Fine)
                  </button>
                )}
                <button
                  type="button"
                  className="primary-button"
                  onClick={() => {
                    onApplyProject({
                      ...result.studio_project,
                      questionDocument: result.studio_project.questionDocument ?? result.document,
                    });
                  }}
                >
                  <Upload size={14} /> {project.questionDocument ? "替换整份题框" : "应用到题框图层"}
                </button>
              </div>
            </div>
          ) : (
            <div className="qdet-empty-stage">
              {logs.length > 0 ? (
                <pre className="qdet-log-pre">{logs.join("\n")}</pre>
              ) : (
                <div className="qdet-placeholder">
                  <BookOpenCheck size={34} />
                  <h3>多页题目检测闭环工作台</h3>
                  <p>
                    在左侧选择或上传有序试卷页面后点击「启动多页闭环题框标注」，
                    或点击右上角<strong>「载入 25 类全场景仿真」</strong>零费用预览样例同款拼图与细粒度关系拆解。
                  </p>
                </div>
              )}
            </div>
          )}
        </div>
      </div>

      {zoomImage && (
        <div
          className="qdet-zoom-backdrop"
          onClick={() => setZoomImage(null)}
          role="presentation"
        >
          <button
            type="button"
            className="qdet-zoom-close"
            onClick={() => setZoomImage(null)}
            aria-label="关闭放大预览"
          >
            <X size={20} />
          </button>
          <img
            src={zoomImage}
            alt="放大预览"
            onClick={(e) => e.stopPropagation()}
          />
        </div>
      )}
    </div>
  );
}
