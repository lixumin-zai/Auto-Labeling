import { useEffect, useMemo, useRef, useState } from "react";
import { ArrowLeft, ArrowRight, BarChart3, Download, ExternalLink, Eye, Layers, Loader2, Maximize2, RefreshCw, Search, X } from "lucide-react";
import { apiBase } from "../../api/client";
import { benchmarkFile, getBenchmark, getBenchmarkResult } from "../../api/benchmarks";
import type { Settings } from "../../types/common";
import type { BenchmarkCatalog, BenchmarkDetail, BenchmarkModel, BenchmarkResult } from "../../types/benchmark";
import { AnnotationPreview } from "./AnnotationPreview";

const MODELS: BenchmarkModel[] = ["codex", "doubao", "gemini"];
const NAMES = { codex: "Codex", doubao: "豆包", gemini: "Gemini" };
const VERSIONS = { codex: "6.1 sol · xhigh", doubao: "Seed 2.1 Pro", gemini: "4 Hydrogen" };
const GATES: Record<string, string> = { PASS: "通过", CONDITIONAL_REWORK: "需局部修正", REWORK: "需返修", REJECT: "不合格" };
const money = (value: number | null) => value === null ? "不可获取" : `¥${value.toFixed(4)}`;
const scoreTone = (score: number) => score >= 85 ? "good" : score >= 70 ? "warn" : "bad";
type Props = { settings: Settings; onOpenProject: (workspaceId: string, imageId: string) => void; onOpenEval: (id: string) => void };

export function BenchmarkWorkspace({ settings, onOpenProject, onOpenEval }: Props) {
  const [catalog, setCatalog] = useState<BenchmarkCatalog | null>(null);
  const [error, setError] = useState("");
  const [refresh, setRefresh] = useState(0);
  const [index, setIndex] = useState(() => Number(new URLSearchParams(window.location.hash.split("?")[1]).get("image")) || 1);
  const [subject, setSubject] = useState("");
  const [status, setStatus] = useState("");
  const [mode, setMode] = useState<"annotation" | "original" | "preview">("annotation");
  const [opacity, setOpacity] = useState(.28);
  const [details, setDetails] = useState<Record<string, BenchmarkDetail>>({});
  const [failures, setFailures] = useState<Record<string, string>>({});
  const cache = useRef<Record<string, BenchmarkDetail>>({});
  const [expanded, setExpanded] = useState<BenchmarkModel | null>(null);
  const [methodOpen, setMethodOpen] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    setError("");
    getBenchmark(settings, controller.signal).then(setCatalog).catch(err => {
      if (!controller.signal.aborted) setError(err instanceof Error ? err.message : "批测数据加载失败");
    });
    return () => controller.abort();
  }, [settings, refresh]);

  const images = useMemo(() => catalog?.results.filter(r => r.model === "codex") ?? [], [catalog]);
  const visibleImages = useMemo(() => images.filter(image => (!subject || image.subject === subject) && (!status || catalog?.results.some(r => r.index === image.index &&
    (status === "max_turns" ? r.stop_reason === "max_turns" : (r.severity_counts.S0 + r.severity_counts.S1 > 0))))), [images, subject, status, catalog]);
  useEffect(() => {
    if (visibleImages.length && !visibleImages.some(r => r.index === index)) setIndex(visibleImages[0].index);
  }, [visibleImages, index]);

  useEffect(() => {
    if (!catalog) return;
    const controller = new AbortController();
    setExpanded(null);
    setFailures({});
    for (const model of MODELS) {
      const key = `${model}:${index}`;
      if (cache.current[key]) { setDetails(prev => ({ ...prev, [key]: cache.current[key] })); continue; }
      getBenchmarkResult(settings, model, index, controller.signal).then(detail => {
        for (const image of detail.project.images) {
          if (image.src.startsWith("/api/")) image.src = `${apiBase(settings)}${image.src.slice(4)}`;
        }
        cache.current[key] = detail;
        setDetails(prev => ({ ...prev, [key]: detail }));
      }).catch(err => {
        if (!controller.signal.aborted) setFailures(prev => ({ ...prev, [key]: err instanceof Error ? err.message : "结果加载失败" }));
      });
    }
    return () => controller.abort();
  }, [catalog, index, settings, refresh]);

  useEffect(() => {
    const params = new URLSearchParams(window.location.hash.split("?")[1]);
    params.set("image", String(index));
    window.history.replaceState(null, "", `#/batch-results?${params}`);
  }, [index]);

  const currentPosition = visibleImages.findIndex(r => r.index === index);
  const currentRows = catalog?.results.filter(r => r.index === index) ?? [];
  const activeRow = currentRows.find(r => r.model === expanded);
  const activeDetail = expanded ? details[`${expanded}:${index}`] : null;

  if (error) return <main className="benchmark-empty"><BarChart3 size={34} /><h2>暂时无法加载批测结果</h2><p>{error}</p><button className="btn" onClick={() => setRefresh(v => v + 1)}><RefreshCw size={14} />重新加载</button></main>;
  if (!catalog) return <main className="benchmark-empty" role="status"><Loader2 className="spin" size={28} /><p>正在载入三方案批测结果…</p></main>;

  return <main className="benchmark-workspace">
    <div className="benchmark-heading">
      <div><div className="benchmark-eyebrow">BENCHMARK / 飞书图片集</div><h1>三方案标注对比 <span>{catalog.image_count} 张图片 · {catalog.result_count} 份结果</span></h1></div>
      <div className="benchmark-heading-actions"><button className="btn" onClick={() => setMethodOpen(true)}>评分与运行口径</button><a className="btn" href={benchmarkFile(settings, "reports/per_image.csv")} download><Download size={14} />逐图数据</a><a className="btn" href={catalog.source_url} target="_blank" rel="noreferrer"><ExternalLink size={14} />飞书表格</a></div>
    </div>

    <div className="benchmark-summaries">
      {catalog.summary.map(summary => <article className={`benchmark-summary model-${summary.model}`} key={summary.model}>
        <div className="benchmark-summary-label"><span className="benchmark-model-dot" /><strong>{NAMES[summary.model]}</strong><span>{VERSIONS[summary.model]}</span></div>
        <div className="benchmark-summary-score">{summary.mean_score.toFixed(2)}<small>/ 100 均分</small></div>
        <div className="benchmark-score-track"><div style={{ width: `${summary.mean_score}%` }} /></div>
        <div className="benchmark-summary-meta"><span>质量通过 <b>{summary.pass_count}/20</b></span><span>最终目视确认 <b>{summary.final_visual_inspected}/20</b></span><span>总费用估算 <b>{money(summary.cost_cny)}</b></span></div>
      </article>)}
    </div>

    <div className="benchmark-toolbar">
      <div className="benchmark-filters"><label>学科 <select value={subject} onChange={e => setSubject(e.target.value)}><option value="">全部学科</option>{[...new Set(images.map(r => r.subject))].map(s => <option key={s}>{s}</option>)}</select></label>
        <label>状态 <select value={status} onChange={e => setStatus(e.target.value)}><option value="">全部结果</option><option value="max_turns">有方案达到轮数上限</option><option value="severe">有严重缺陷</option></select></label><span>{visibleImages.length} 张</span></div>
      <div className="benchmark-view-controls"><div className="benchmark-segmented" aria-label="预览模式">{([['annotation', '交互标注'], ['original', '原图'], ['preview', '导出预览']] as const).map(([value, label]) => <button key={value} className={mode === value ? "active" : ""} onClick={() => setMode(value)}>{label}</button>)}</div>
        {mode === "annotation" && <label className="benchmark-opacity">透明度 <input aria-label="标注透明度" type="range" min="0.1" max="0.7" step="0.05" value={opacity} onChange={e => setOpacity(Number(e.target.value))} /></label>}</div>
    </div>

    <div className="benchmark-body">
      <aside className="benchmark-image-list" aria-label="批测图片列表">
        {visibleImages.map(image => <button key={image.index} className={`benchmark-image-item ${image.index === index ? "active" : ""}`} onClick={() => setIndex(image.index)} aria-pressed={image.index === index}>
          <img src={benchmarkFile(settings, `inputs/${String(image.index).padStart(2, "0")}.png`)} alt="" loading="lazy" />
          <div><strong>{String(image.index).padStart(2, "0")} <span>{image.subject}</span></strong><div className="benchmark-mini-scores">{MODELS.map(model => { const row = catalog.results.find(r => r.model === model && r.index === image.index)!; return <span key={model} title={`${NAMES[model]} ${row.score}分`} className={scoreTone(row.score)}>{row.score.toFixed(1)}</span>; })}</div></div>
        </button>)}
        {!visibleImages.length && <p className="benchmark-no-results">没有匹配的图片，请调整筛选。</p>}
      </aside>
      <div className="benchmark-results-area">
        <div className="benchmark-current-image"><strong>图 {String(index).padStart(2, "0")} · {currentRows[0]?.subject}</strong><span>选择一条指代可单独查看对应图元</span><div><button className="btn btn-icon-sm" title="上一张" disabled={currentPosition <= 0} onClick={() => setIndex(visibleImages[currentPosition - 1].index)}><ArrowLeft size={15} /></button><span>{Math.max(0, currentPosition + 1)} / {visibleImages.length}</span><button className="btn btn-icon-sm" title="下一张" disabled={currentPosition < 0 || currentPosition >= visibleImages.length - 1} onClick={() => setIndex(visibleImages[currentPosition + 1].index)}><ArrowRight size={15} /></button></div></div>
        {!!visibleImages.length && <div className="benchmark-result-grid">{MODELS.map(model => { const row = currentRows.find(r => r.model === model); return row && <ResultCard key={`${model}:${index}`} row={row} detail={details[`${model}:${index}`]} error={failures[`${model}:${index}`]} settings={settings} mode={mode} opacity={opacity} onExpand={() => setExpanded(model)} onOpenProject={onOpenProject} onOpenEval={onOpenEval} />; })}</div>}
        <p className="benchmark-footnote">严格无 GT 六维质量分，包含独立目视判定与自动探针。Codex 与 Gemini 本轮均分接近；各方案自主规划指代，耗时包含不同的并发与交错处理方式。</p>
      </div>
    </div>

    {methodOpen && <div className="benchmark-modal-backdrop" onClick={() => setMethodOpen(false)}><section role="dialog" aria-modal="true" aria-label="评分与运行口径" className="benchmark-modal" onClick={e => e.stopPropagation()}><div className="benchmark-modal-header"><h2>评分与运行口径</h2><button className="btn btn-icon" aria-label="关闭说明" onClick={() => setMethodOpen(false)}><X size={18} /></button></div><ol className="benchmark-methods">{catalog.methodology.map(line => <li key={line}>{line}</li>)}</ol></section></div>}
    {activeRow && activeDetail && <DetailModal key={`${expanded}:${index}`} row={activeRow} detail={activeDetail} settings={settings} onClose={() => setExpanded(null)} />}
  </main>;
}

function ResultCard({ row, detail, error, settings, mode, opacity, onExpand, onOpenProject, onOpenEval }: {
  row: BenchmarkResult; detail?: BenchmarkDetail; error?: string; settings: Settings; mode: string; opacity: number; onExpand: () => void;
  onOpenProject: Props['onOpenProject']; onOpenEval: Props['onOpenEval'];
}) {
  const [queryId, setQueryId] = useState<string | null>(null);
  const [search, setSearch] = useState("");
  const image = detail?.project.images[0];
  const selected = image?.expressions.find(q => q.id === queryId);
  const queries = image?.expressions.filter(q => `${q.text} ${q.category}`.toLowerCase().includes(search.toLowerCase())) ?? [];
  return <article className={`benchmark-result-card model-${row.model}`}>
    <header><div><h2><span className="benchmark-model-dot" />{NAMES[row.model]}</h2><span className="benchmark-model-version">{VERSIONS[row.model]}</span></div><div className={`benchmark-result-score ${scoreTone(row.score)}`}>{row.score.toFixed(1)}<small>{row.grade} · {GATES[row.gate_decision]}</small></div></header>
    <div className="benchmark-run-status"><span className={`badge ${row.stop_reason === "max_turns" ? "badge-warning" : "badge-success"}`}>{row.stop_reason === "max_turns" ? "达到轮数上限 · 部分结果" : "已正常结束"}</span><span title="标注Agent的最终目视确认，与独立质量评分分开统计">{row.visual_inspected ? "已目视确认" : "未完成最终目视确认"}</span></div>
    <div className="benchmark-stage">
      {image ? mode === "preview" ? <img className="benchmark-export-preview" src={benchmarkFile(settings, row.preview)} alt={`${NAMES[row.model]}导出预览`} /> : <AnnotationPreview image={image} selectedIds={selected ? selected.elementIds : null} original={mode === "original"} opacity={opacity} onSelect={id => setQueryId(image.expressions.find(q => q.elementIds.includes(id))?.id ?? null)} /> : <div role="status" className="benchmark-stage-status">{error || <><Loader2 className="spin" size={20} />加载标注…</>}</div>}
      <button className="benchmark-expand" title="放大并查看详细结果" disabled={!detail} onClick={onExpand}><Maximize2 size={16} /></button>
    </div>
    <div className="benchmark-metrics"><div><span>费用估算</span><strong>{money(row.cost_cny)}</strong></div><div><span>耗时</span><strong>{row.duration_sec.toFixed(1)} s</strong></div><div><span>指代 / 图元</span><strong>{row.query_count} / {row.element_count}</strong></div></div>
    <div className="benchmark-selfcheck"><span>自检 {row.successful_render_and_verify_count}/{row.render_and_verify_count} 次成功</span><span>修正 {row.repair_count} 次</span>{row.agent_turns !== null && <span>{row.agent_turns} 轮</span>}</div>
    <div className="benchmark-query-heading"><strong>指代表达 <small>{queries.length}</small></strong><button className="btn btn-sm btn-ghost" disabled={!queryId} onClick={() => setQueryId(null)}><Layers size={12} />显示全部</button></div>
    <label className="benchmark-search"><Search size={13} /><input aria-label={`${NAMES[row.model]}指代搜索`} placeholder="搜索表达或类别" value={search} onChange={e => setSearch(e.target.value)} /></label>
    <div className="benchmark-queries">{queries.map(query => <button key={query.id} className={queryId === query.id ? "active" : ""} onClick={() => setQueryId(queryId === query.id ? null : query.id)} aria-pressed={queryId === query.id}><span className="benchmark-query-dot" style={{ background: image?.elements.find(e => query.elementIds.includes(e.id))?.color ?? "#999" }} /><span>{query.text}<small>{query.category} · {query.elementIds.length ? `${query.elementIds.length} 个图元` : "无目标 / 拒识"}</small></span><Eye size={12} /></button>)}{image && !queries.length && <p className="benchmark-no-results">没有匹配的表达</p>}</div>
    <footer><button className="btn btn-sm" disabled={!detail} onClick={onExpand}><BarChart3 size={13} />结果详情</button><button className="btn btn-sm" disabled={!row.eval_id} onClick={() => row.eval_id && onOpenEval(row.eval_id)}>查看评估</button><button className="btn btn-sm" disabled={!row.workspace_id || !row.image_id} onClick={() => row.workspace_id && row.image_id && onOpenProject(row.workspace_id, row.image_id)}>打开标注 <ExternalLink size={12} /></button></footer>
  </article>;
}

function DetailModal({ row, detail, settings, onClose }: { row: BenchmarkResult; detail: BenchmarkDetail; settings: Settings; onClose: () => void }) {
  const [tab, setTab] = useState("quality");
  useEffect(() => { const escape = (event: KeyboardEvent) => { if (event.key === "Escape") onClose(); }; window.addEventListener("keydown", escape); return () => window.removeEventListener("keydown", escape); }, [onClose]);
  return <div className="benchmark-modal-backdrop" onClick={onClose}><section className="benchmark-modal benchmark-detail-modal" role="dialog" aria-modal="true" aria-label={`${NAMES[row.model]}图${row.index}结果详情`} onClick={e => e.stopPropagation()}>
    <div className="benchmark-modal-header"><div><span className="benchmark-eyebrow">图 {String(row.index).padStart(2, "0")} / {row.subject}</span><h2>{NAMES[row.model]} <span>{VERSIONS[row.model]}</span></h2></div><div className="benchmark-modal-actions"><a className="btn btn-sm" href={benchmarkFile(settings, row.annotations)} download>标注 JSON <Download size={13} /></a><a className="btn btn-sm" href={benchmarkFile(settings, row.trace)} target="_blank" rel="noreferrer">完整 trace <ExternalLink size={13} /></a><button className="btn btn-icon" aria-label="关闭详情" onClick={onClose}><X size={18} /></button></div></div>
    <div className="benchmark-segmented benchmark-detail-tabs">{[["quality", "质量与证据"], ["execution", "执行与修复"], ["description", "图像描述"]].map(([value, label]) => <button className={tab === value ? "active" : ""} key={value} onClick={() => setTab(value)}>{label}</button>)}</div>
    <div className="benchmark-detail-content">{tab === "quality" ? <>
      <div className="benchmark-detail-overview"><div className="benchmark-detail-image"><AnnotationPreview image={detail.project.images[0]} original={false} selectedIds={null} opacity={.25} onSelect={() => undefined} /></div><div><div className={`benchmark-detail-score ${scoreTone(row.score)}`}>{row.score.toFixed(1)}<small>/ 100 · {GATES[row.gate_decision]}</small></div>{detail.report.dimensions.map(dimension => <div className="benchmark-dimension" key={dimension.key}><span>{dimension.label}</span><meter min={0} max={100} value={dimension.score} /><strong>{dimension.score.toFixed(1)}</strong></div>)}</div></div>
      <p className="benchmark-observation">{row.observation}</p><h3>缺陷记录 <span>{detail.report.defects.length}</span></h3><div className="benchmark-defects">{detail.report.defects.map(defect => <div key={defect.defect_id}><span className={`badge ${["S0", "S1"].includes(defect.severity) ? "badge-danger" : "badge-warning"}`}>{defect.severity}</span><code>{defect.code}</code><p>{defect.message}</p></div>)}{!detail.report.defects.length && <p>本图未记录标准化缺陷。</p>}</div>
      <details className="benchmark-evidence"><summary>查看全部隔离检查证据</summary><img src={benchmarkFile(settings, row.evidence)} alt="残余图、逐项隔离卡与关系审计" loading="lazy" /></details>
    </> : tab === "execution" ? <>
      <div className="benchmark-execution-summary"><span>预览检验 <b>{row.successful_render_and_verify_count}/{row.render_and_verify_count}</b> 次成功</span><span>修正 <b>{row.repair_count}</b> 次</span><span>最终目视确认 <b>{row.visual_inspected ? "完成" : "未完成"}</b></span><span>独立 verifier <b>未启用</b></span></div>
      {detail.usage ? <p>输入 {detail.usage.prompt_tokens.toLocaleString()} tokens（缓存 {detail.usage.cached_tokens.toLocaleString()}） · 输出 {detail.usage.completion_tokens.toLocaleString()} tokens · 费用估算 {money(row.cost_cny)}</p> : <p>该独立 Codex 会话未提供精确 token usage 与费用。</p>}
      <div className="benchmark-execution">{detail.execution.map((step, i) => <details key={i}><summary><span className="benchmark-step-number">{step.turn}</span><span>{step.note || step.tools.map(t => t.name).join("、")}<small>{step.tools.map(t => t.name).join(" · ")}</small></span>{step.duration_ms !== undefined && <time>{(step.duration_ms / 1000).toFixed(1)} s</time>}</summary><pre>{JSON.stringify(step.tools, null, 2)}</pre></details>)}</div>
    </> : <p className="benchmark-description">{detail.project.images[0].description || "未记录图像描述"}</p>}</div>
  </section></div>;
}
