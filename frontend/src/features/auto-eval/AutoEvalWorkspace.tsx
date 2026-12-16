import { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  BarChart3,
  Copy,
  Download,
  ExternalLink,
  GitCompare,
  Layers,
  Loader2,
  Play,
  RefreshCw,
  ShieldCheck,
  Trash2,
  X,
} from "lucide-react";
import {
  compareEvalReports,
  createAutoEvalJob,
  deleteEvalReport,
  evalEvidenceUrl,
  evalHtmlUrl,
  getEvalReportDetail,
  listEvalReports,
  runAutoEvalSync,
  summarizeBatchEvals,
} from "../../api/eval";
import { listWorkspaces } from "../../api/workspaces";
import type { ProjectTask, Settings, ToastMessage, WorkspaceSummary } from "../../types/common";
import type {
  ABDiffReport,
  BatchEvalSummary,
  EvalProfile,
  EvalReport,
  EvalReportSummary,
  EvalSeverity,
  EvidenceRecord,
} from "../../types/eval";

type Props = {
  settings: Settings;
  onNotify: (tone: ToastMessage["tone"], text: string) => void;
  onJobCreated: () => void;
  pendingEvalIdToOpen?: string | null;
  onConsumedOpen?: () => void;
};

type EvalMainTab = "overview" | "levels" | "defects" | "evidence" | "fixplan";

function scoreTone(score: number): string {
  if (score >= 85) return "var(--success)";
  if (score >= 70) return "var(--warning)";
  return "var(--danger)";
}

export function AutoEvalWorkspace({
  settings,
  onNotify,
  onJobCreated,
  pendingEvalIdToOpen,
  onConsumedOpen,
}: Props) {
  const [reports, setReports] = useState<EvalReportSummary[]>([]);
  const [workspaces, setWorkspaces] = useState<WorkspaceSummary[]>([]);
  const [taskFilter, setTaskFilter] = useState<"all" | ProjectTask>("all");
  const [selectedId, setSelectedId] = useState<string | null>(() => new URLSearchParams(window.location.hash.split("?")[1]).get("report"));
  const [activeReport, setActiveReport] = useState<EvalReport | null>(null);
  const [loadingReport, setLoadingReport] = useState(false);

  // Launcher form state (strictly read-only evaluation target)
  const [sourceMode, setSourceMode] = useState<"workspace" | "path">("workspace");
  const [targetWorkspaceId, setTargetWorkspaceId] = useState<string>("");
  const [targetPath, setTargetPath] = useState<string>("test/1/out/row-0129-qdet");
  const [gtPath, setGtPath] = useState<string>("");
  const [profile, setProfile] = useState<EvalProfile>("strict");
  const [enableVlm, setEnableVlm] = useState<boolean>(false);
  const [runningEval, setRunningEval] = useState<boolean>(false);

  // Main viewer tabs & filters
  const [activeTab, setActiveTab] = useState<EvalMainTab>("overview");
  const [activeLevel, setActiveLevel] = useState<string>("summary");
  const [sevFilter, setSevFilter] = useState<"" | EvalSeverity>("");
  const [srcFilter, setSrcFilter] = useState<string>("");
  const [kwFilter, setKwFilter] = useState<string>("");
  const [lightboxEv, setLightboxEv] = useState<EvidenceRecord | null>(null);

  // Multi-select for A/B compare & L5 batch summary
  const [checkedIds, setCheckedIds] = useState<string[]>([]);
  const [abDiff, setAbDiff] = useState<ABDiffReport | null>(null);
  const [batchSummary, setBatchSummary] = useState<BatchEvalSummary | null>(null);

  const refreshAll = useCallback(async () => {
    try {
      const [repList, wsG, wsQ] = await Promise.all([
        listEvalReports(settings),
        listWorkspaces(settings, "grounding").catch(() => []),
        listWorkspaces(settings, "question-det").catch(() => []),
      ]);
      setReports(repList);
      const mergedWs = [...wsQ, ...wsG];
      setWorkspaces(mergedWs);
      if (!targetWorkspaceId && mergedWs.length > 0) {
        setTargetWorkspaceId(mergedWs[0].id);
      }
      if (!selectedId && repList.length > 0) {
        setSelectedId(current => current ?? repList[0].id);
      }
    } catch (err) {
      onNotify("warning", err instanceof Error ? err.message : "加载评估列表失败（请确认后端运行中）");
    }
  }, [settings, targetWorkspaceId, selectedId, onNotify]);

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  useEffect(() => {
    if (pendingEvalIdToOpen) {
      setSelectedId(pendingEvalIdToOpen);
      void refreshAll();
      onConsumedOpen?.();
    }
  }, [pendingEvalIdToOpen, refreshAll, onConsumedOpen]);

  useEffect(() => {
    if (!selectedId) {
      setActiveReport(null);
      return;
    }
    let alive = true;
    setLoadingReport(true);
    getEvalReportDetail(settings, selectedId)
      .then((res) => {
        if (!alive) return;
        setActiveReport(res.report);
        setActiveLevel(res.report.task === "grounding" ? "project" : "exam_set");
      })
      .catch((err) => {
        if (alive) onNotify("error", err instanceof Error ? err.message : "加载评估详情失败");
      })
      .finally(() => {
        if (alive) setLoadingReport(false);
      });
    return () => {
      alive = false;
    };
  }, [selectedId, settings, onNotify]);

  const visibleReports = useMemo(
    () => (taskFilter === "all" ? reports : reports.filter((r) => r.task === taskFilter)),
    [reports, taskFilter],
  );

  const handleLaunchEval = async (background: boolean) => {
    const payload = {
      workspace_id: sourceMode === "workspace" ? targetWorkspaceId || null : null,
      target_path: sourceMode === "path" ? targetPath.trim() || null : null,
      gt_path: gtPath.trim() || null,
      profile,
      enable_vlm: enableVlm,
      base_url: settings.refdetUrl || null,
      api_key: settings.refdetApiKey || null,
      judge_model: settings.verifierModel || settings.refdetModel || null,
      generate_evidence: true,
    };
    if (!payload.workspace_id && !payload.target_path) {
      onNotify("warning", "请先选择一个工作区或填写本地标注产物路径");
      return;
    }
    setRunningEval(true);
    try {
      if (background) {
        await createAutoEvalJob(settings, payload);
        onNotify("info", "已提交后台只读自动评估任务，可在任务中心查看进度");
        onJobCreated();
      } else {
        const res = await runAutoEvalSync(settings, payload);
        onNotify(
          "success",
          `评估完成：${res.summary.name} — ${res.summary.score} 分 (${res.summary.grade} / ${res.summary.gate_decision})`,
        );
        await refreshAll();
        setSelectedId(res.summary.id);
        setActiveTab("overview");
      }
    } catch (err) {
      onNotify("error", err instanceof Error ? err.message : "启动评估失败");
    } finally {
      setRunningEval(false);
    }
  };

  const handleDelete = async (id: string) => {
    try {
      await deleteEvalReport(settings, id);
      setCheckedIds((prev) => prev.filter((x) => x !== id));
      if (selectedId === id) {
        setSelectedId(null);
        setActiveReport(null);
      }
      await refreshAll();
      onNotify("info", "评估报告已删除");
    } catch (err) {
      onNotify("error", err instanceof Error ? err.message : "删除失败");
    }
  };

  const handleCompareChecked = async () => {
    if (checkedIds.length !== 2) {
      onNotify("warning", "请勾选 2 份同任务评估报告进行 A/B 回归对比");
      return;
    }
    const [a, b] = checkedIds;
    const ra = reports.find((r) => r.id === a);
    const rb = reports.find((r) => r.id === b);
    try {
      const diff = await compareEvalReports(settings, a, b, ra?.name || "A", rb?.name || "B");
      setAbDiff(diff);
      setBatchSummary(null);
    } catch (err) {
      onNotify("error", err instanceof Error ? err.message : "A/B 对比失败");
    }
  };

  const handleBatchChecked = async () => {
    if (checkedIds.length < 2) {
      onNotify("warning", "请至少勾选 2 份同任务评估报告生成 L5 批次级汇总");
      return;
    }
    try {
      const sum = await summarizeBatchEvals(settings, checkedIds);
      setBatchSummary(sum);
      setAbDiff(null);
    } catch (err) {
      onNotify("error", err instanceof Error ? err.message : "批次汇总失败");
    }
  };

  const filteredDefects = useMemo(() => {
    if (!activeReport) return [];
    const kw = kwFilter.trim().toLowerCase();
    return activeReport.defects.filter((d) => {
      if (sevFilter && d.severity !== sevFilter) return false;
      if (srcFilter && d.source !== srcFilter) return false;
      if (kw) {
        const hay = `${d.code} ${d.item_id ?? ""} ${d.region_id ?? ""} ${d.query_id ?? ""} ${d.message}`.toLowerCase();
        if (!hay.includes(kw)) return false;
      }
      return true;
    });
  }, [activeReport, sevFilter, srcFilter, kwFilter]);

  const downloadFixPlan = () => {
    if (!activeReport?.fix_plan) return;
    const blob = new Blob([JSON.stringify(activeReport.fix_plan, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${activeReport.eval_id}-fix_plan.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const hm = activeReport?.hierarchical_metrics;

  return (
    <div className="eval-workspace">
      {/* Left Sidebar: Read-only launcher + history list */}
      <aside className="eval-sidebar">
        <div className="eval-launcher">
          <div className="eval-launcher-title">
            <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
              <ShieldCheck size={15} />
              <span>独立只读质检启动器</span>
            </span>
            <button type="button" className="btn btn-icon btn-ghost" onClick={() => void refreshAll()} title="刷新">
              <RefreshCw size={13} />
            </button>
          </div>

          <div style={{ display: "flex", gap: 4 }}>
            <button
              type="button"
              className={`btn ${sourceMode === "workspace" ? "btn-primary" : ""}`}
              style={{ flex: 1, fontSize: 12 }}
              onClick={() => setSourceMode("workspace")}
            >
              已有工作区/套卷
            </button>
            <button
              type="button"
              className={`btn ${sourceMode === "path" ? "btn-primary" : ""}`}
              style={{ flex: 1, fontSize: 12 }}
              onClick={() => setSourceMode("path")}
            >
              本地产物路径
            </button>
          </div>

          {sourceMode === "workspace" ? (
            <select
              className="input"
              value={targetWorkspaceId}
              onChange={(e) => setTargetWorkspaceId(e.target.value)}
              aria-label="选择待评估工作区"
            >
              {workspaces.length === 0 && <option value="">暂无已保存工作区</option>}
              {workspaces.map((w) => (
                <option key={w.id} value={w.id}>
                  [{w.task === "question-det" ? "试卷" : "指代"}] {w.name} ({w.item_count}页/图)
                </option>
              ))}
            </select>
          ) : (
            <input
              type="text"
              className="input"
              value={targetPath}
              onChange={(e) => setTargetPath(e.target.value)}
              placeholder="如 test/1/out/row-0129-qdet 或 ZIP/JSON"
            />
          )}

          <input
            type="text"
            className="input"
            value={gtPath}
            onChange={(e) => setGtPath(e.target.value)}
            placeholder="可选 GT 真值路径（留空即独立无真值质检）"
          />

          <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
            <select
              className="input"
              style={{ flex: 1 }}
              value={profile}
              onChange={(e) => setProfile(e.target.value as EvalProfile)}
              aria-label="评估严苛档位"
            >
              <option value="strict">严苛档 (strict)</option>
              <option value="standard">标准档 (standard)</option>
              <option value="fast">快速档 (fast)</option>
            </select>
            <label style={{ display: "inline-flex", alignItems: "center", gap: 4, fontSize: 12, whiteSpace: "nowrap" }}>
              <input type="checkbox" checked={enableVlm} onChange={(e) => setEnableVlm(e.target.checked)} />
              独立VLM盲审
            </label>
          </div>

          <div style={{ display: "flex", gap: 6 }}>
            <button
              type="button"
              className="btn btn-primary"
              style={{ flex: 1 }}
              disabled={runningEval}
              onClick={() => void handleLaunchEval(false)}
            >
              {runningEval ? <Loader2 size={14} className="spin" /> : <Play size={14} />}
              <span>立即质检</span>
            </button>
            <button
              type="button"
              className="btn"
              disabled={runningEval}
              onClick={() => void handleLaunchEval(true)}
              title="提交至后台异步任务队列（推荐开启 VLM 盲审时使用）"
            >
              后台跑
            </button>
          </div>
        </div>

        {/* Filter & Multi-select Compare/Batch Toolbar */}
        <div style={{ padding: "8px 10px 6px", borderBottom: "1px solid var(--border)", display: "flex", flexDirection: "column", gap: 6 }}>
          <div style={{ display: "flex", gap: 4 }}>
            {(["all", "grounding", "question-det"] as const).map((tk) => (
              <button
                key={tk}
                type="button"
                className={`btn ${taskFilter === tk ? "btn-soft" : ""}`}
                style={{ flex: 1, fontSize: 11.5, padding: "4px 6px" }}
                onClick={() => setTaskFilter(tk)}
              >
                {tk === "all" ? "全部" : tk === "grounding" ? "指代标注" : "试卷框题"}
              </button>
            ))}
          </div>
          {checkedIds.length >= 2 && (
            <div style={{ display: "flex", gap: 4 }}>
              <button type="button" className="btn btn-soft" style={{ flex: 1, fontSize: 11.5 }} onClick={() => void handleCompareChecked()}>
                <GitCompare size={12} />
                <span>A/B 对比 ({checkedIds.length})</span>
              </button>
              <button type="button" className="btn btn-soft" style={{ flex: 1, fontSize: 11.5 }} onClick={() => void handleBatchChecked()}>
                <BarChart3 size={12} />
                <span>L5 批次汇总</span>
              </button>
            </div>
          )}
        </div>

        <div className="eval-list-wrap">
          {visibleReports.length === 0 ? (
            <div style={{ padding: 18, textAlign: "center", color: "var(--text-muted)", fontSize: 12.5 }}>
              暂无评估报告。请在上方选择工作区或本地路径点击「立即质检」。
            </div>
          ) : (
            visibleReports.map((r) => {
              const checked = checkedIds.includes(r.id);
              return (
                <div
                  key={r.id}
                  className={`eval-list-item ${selectedId === r.id ? "active" : ""}`}
                  onClick={() => {
                    setSelectedId(r.id);
                    setAbDiff(null);
                    setBatchSummary(null);
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
                    <label
                      style={{ display: "inline-flex", alignItems: "center", gap: 6, minWidth: 0, cursor: "pointer" }}
                      onClick={(e) => e.stopPropagation()}
                    >
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={(e) =>
                          setCheckedIds((prev) =>
                            e.target.checked ? [...prev, r.id] : prev.filter((x) => x !== r.id),
                          )
                        }
                      />
                      <span className="truncate" style={{ fontWeight: 700, fontSize: 13 }}>
                        {r.name}
                      </span>
                    </label>
                    <span style={{ fontWeight: 800, fontSize: 14, color: scoreTone(r.score) }}>{r.score}</span>
                  </div>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginTop: 6, fontSize: 11.5 }}>
                    <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
                      <span className="badge">{r.task === "question-det" ? "试卷" : "指代"}</span>
                      <span className={`badge eval-gate-${r.gate_decision}`}>{r.grade} · {r.gate_decision}</span>
                      {r.s0_count > 0 && <span className="badge eval-sev-S0">S0:{r.s0_count}</span>}
                    </div>
                    <button
                      type="button"
                      className="btn btn-icon btn-ghost"
                      title="删除报告"
                      onClick={(e) => {
                        e.stopPropagation();
                        void handleDelete(r.id);
                      }}
                    >
                      <Trash2 size={12} />
                    </button>
                  </div>
                </div>
              );
            })
          )}
        </div>
      </aside>

      {/* Main Content Stage */}
      <main className="eval-main">
        {abDiff && (
          <section className="eval-card">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <h3>A/B 回归对比：{abDiff.label_b} vs {abDiff.label_a} ({abDiff.verdict})</h3>
              <button type="button" className="btn btn-icon btn-ghost" onClick={() => setAbDiff(null)}>
                <X size={15} />
              </button>
            </div>
            <p style={{ margin: "0 0 12px", fontSize: 13.5 }}>{abDiff.summary}</p>
            <div className="eval-table-wrap" tabIndex={0} role="region" aria-label="A/B 维度对比表">
              <table className="eval-table">
                <thead>
                  <tr>
                    <th>维度</th>
                    <th>{abDiff.label_a}</th>
                    <th>{abDiff.label_b}</th>
                    <th>变化 Δ</th>
                  </tr>
                </thead>
                <tbody>
                  {abDiff.dimension_deltas.map((d) => (
                    <tr key={d.key}>
                      <td>{d.label}</td>
                      <td>{d.score_a}</td>
                      <td>{d.score_b}</td>
                      <td style={{ fontWeight: 700, color: d.delta >= 0 ? "var(--success)" : "var(--danger)" }}>
                        {d.delta >= 0 ? `+${d.delta}` : d.delta}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}

        {batchSummary && (
          <section className="eval-card">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <h3>L5 批次级总评测汇总 ({batchSummary.task})</h3>
              <button type="button" className="btn btn-icon btn-ghost" onClick={() => setBatchSummary(null)}>
                <X size={15} />
              </button>
            </div>
            <div className="eval-kpi-row">
              <div className="eval-kpi-card"><div className="eval-kpi-label">单元数 / 总页图数</div><div className="eval-kpi-val">{batchSummary.unit_count} / {batchSummary.total_pages_or_images}</div></div>
              <div className="eval-kpi-card"><div className="eval-kpi-label">合格率</div><div className="eval-kpi-val">{Math.round(batchSummary.pass_rate * 100)}%</div></div>
              <div className="eval-kpi-card"><div className="eval-kpi-label">均分 / P10 长尾</div><div className="eval-kpi-val">{batchSummary.mean_score} / {batchSummary.p10_score}</div></div>
              <div className="eval-kpi-card"><div className="eval-kpi-label">S0 否决单元数</div><div className="eval-kpi-val">{batchSummary.veto_count}</div></div>
            </div>
          </section>
        )}

        {loadingReport ? (
          <div style={{ padding: 48, textAlign: "center", color: "var(--text-muted)" }}>
            <Loader2 size={24} className="spin" />
            <div style={{ marginTop: 8 }}>正在加载多层级评估报告…</div>
          </div>
        ) : !activeReport ? (
          <div className="eval-card" style={{ padding: 40, textAlign: "center" }}>
            <ShieldCheck size={36} style={{ opacity: 0.5 }} />
            <h2 style={{ margin: "12px 0 6px" }}>自动评估独立质检工作台</h2>
            <p style={{ color: "var(--text-muted)", maxWidth: 560, margin: "0 auto", fontSize: 13.5 }}>
              支持对「指代标注」与「试卷框题」输出执行严格只读的多层级量化评估（对象/Query/区域 → 实体/关系 → 页/图 → 套卷/项目 → 批次）、6 类高信噪比视觉取证、64 项缺陷编码归因与返修工单生成。
            </p>
          </div>
        ) : (
          <>
            {/* Hero Scoreboard */}
            <section className="eval-hero">
              <div style={{ flex: "1 1 420px" }}>
                <div style={{ fontSize: 11.5, color: "var(--text-muted)", display: "flex", gap: 8, flexWrap: "wrap" }}>
                  <span>任务：{activeReport.task === "question-det" ? "多页试卷框题" : "多粒度指代分割"}</span>
                  <span>·</span>
                  <span>模式：{activeReport.eval_mode}</span>
                  <span>·</span>
                  <span>层级：{hm?.levels.join(" → ")}</span>
                </div>
                <h2 style={{ margin: "4px 0 6px", fontSize: 20 }}>
                  {String(activeReport.target_info.name || activeReport.eval_id)}
                </h2>
                <div style={{ fontSize: 13, color: "var(--text-secondary)" }}>{activeReport.executive_summary}</div>
                {activeReport.overall.veto_triggered && (
                  <div className="eval-veto-banner">
                    <AlertTriangle size={14} style={{ verticalAlign: "text-bottom", marginRight: 5 }} />
                    <strong>触发 S0 一票否决：</strong>
                    {activeReport.overall.veto_reasons.join("；")}
                  </div>
                )}
              </div>

              <div style={{ display: "flex", gap: 12, alignItems: "center" }}>
                <div className="eval-score-box">
                  <div className="eval-score-num" style={{ color: scoreTone(activeReport.overall.score) }}>
                    {activeReport.overall.score}
                  </div>
                  <div style={{ margin: "6px 0 4px" }}>
                    <span className={`badge eval-gate-${activeReport.overall.gate_decision}`} style={{ fontWeight: 700 }}>
                      评级 {activeReport.overall.grade} · {activeReport.overall.gate_decision}
                    </span>
                  </div>
                  <div style={{ fontSize: 11, color: "var(--text-muted)" }}>
                    加权 {activeReport.overall.raw_weighted_score} · 扣 -{activeReport.overall.severity_penalty}
                  </div>
                </div>
                <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                  <a
                    className="btn"
                    href={evalHtmlUrl(settings, activeReport.eval_id)}
                    target="_blank"
                    rel="noreferrer"
                    style={{ textDecoration: "none" }}
                  >
                    <ExternalLink size={13} />
                    <span>独立 HTML 看板</span>
                  </a>
                  <button type="button" className="btn" onClick={downloadFixPlan} disabled={!activeReport.fix_plan}>
                    <Download size={13} />
                    <span>下载 fix_plan</span>
                  </button>
                </div>
              </div>
            </section>

            {/* KPI Strip */}
            <div className="eval-kpi-row">
              <div className="eval-kpi-card">
                <div className="eval-kpi-label">缺陷分级 (S0 / S1 / S2 / S3)</div>
                <div className="eval-kpi-val">
                  {activeReport.overall.severity_counts.S0} / {activeReport.overall.severity_counts.S1} /{" "}
                  {activeReport.overall.severity_counts.S2} / {activeReport.overall.severity_counts.S3}
                </div>
              </div>
              <div className="eval-kpi-card">
                <div className="eval-kpi-label">原标注自检诚实度（解盲）</div>
                <div className="eval-kpi-val">
                  {activeReport.self_audit_calibration.calibration_score ?? "—"}
                </div>
              </div>
              <div className="eval-kpi-card">
                <div className="eval-kpi-label">取证图数量</div>
                <div className="eval-kpi-val">{activeReport.evidence.length}</div>
              </div>
              <div className="eval-kpi-card">
                <div className="eval-kpi-label">可执行返修项</div>
                <div className="eval-kpi-val">{activeReport.fix_plan?.total_actions ?? 0}</div>
              </div>
            </div>

            {/* Accessible single-row tablist */}
            <div className="eval-tablist" role="tablist" aria-label="评估详情标签页">
              {(
                [
                  ["overview", "总览与根因"],
                  ["levels", `多层级指标 (${hm?.levels.length ?? 0}层)`],
                  ["defects", `缺陷清单 (${activeReport.defects.length})`],
                  ["evidence", `视觉取证 (${activeReport.evidence.length})`],
                  ["fixplan", `返修工单 (${activeReport.fix_plan?.total_actions ?? 0})`],
                ] as const
              ).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  role="tab"
                  className="eval-tab-btn"
                  aria-selected={activeTab === key}
                  onClick={() => setActiveTab(key)}
                >
                  {label}
                </button>
              ))}
            </div>

            {/* TAB 1: Overview & Root Cause */}
            {activeTab === "overview" && (
              <div role="tabpanel">
                <div className="eval-grid-2">
                  <section className="eval-card">
                    <h3>六大维度量化得分</h3>
                    {activeReport.dimensions.map((d) => (
                      <div key={d.key} className="eval-bar-row">
                        <div className="eval-bar-meta">
                          <span>
                            <strong>{d.label}</strong>{" "}
                            <span style={{ color: "var(--text-muted)" }}>({Math.round(d.weight * 100)}%)</span>
                          </span>
                          <span>
                            <strong>{d.score}</strong>{" "}
                            <span style={{ color: "var(--text-muted)", fontSize: 11.5 }}>
                              L1:{d.l1_score}
                              {d.l2_score != null ? ` · L2:${d.l2_score}` : ""}
                              {d.gt_score != null ? ` · GT:${d.gt_score}` : ""}
                            </span>
                          </span>
                        </div>
                        <div className="eval-bar-track">
                          <div
                            className="eval-bar-fill"
                            style={{ width: `${Math.min(100, d.score)}%`, background: scoreTone(d.score) }}
                          />
                        </div>
                      </div>
                    ))}
                  </section>

                  <section className="eval-card">
                    <h3>缺陷编码帕累托排序 (Pareto)</h3>
                    <div className="eval-table-wrap" tabIndex={0} role="region" aria-label="帕累托缺陷表">
                      <table className="eval-table">
                        <thead>
                          <tr>
                            <th>编码</th>
                            <th>缺陷名称</th>
                            <th>次数</th>
                            <th>S0/S1/S2</th>
                            <th>累计占比</th>
                          </tr>
                        </thead>
                        <tbody>
                          {activeReport.error_analysis.pareto_taxonomy.length === 0 ? (
                            <tr>
                              <td colSpan={5} style={{ color: "var(--text-muted)" }}>
                                无缺陷记录
                              </td>
                            </tr>
                          ) : (
                            activeReport.error_analysis.pareto_taxonomy.map((p) => (
                              <tr key={p.code}>
                                <td><code>{p.code}</code></td>
                                <td>{p.name}</td>
                                <td>{p.count}</td>
                                <td>{p.s0}/{p.s1}/{p.s2}</td>
                                <td>{Math.round(p.cumulative_share * 100)}%</td>
                              </tr>
                            ))
                          )}
                        </tbody>
                      </table>
                    </div>
                  </section>
                </div>

                <section className="eval-card">
                  <h3>六大工程根因归因与系统优化建议</h3>
                  <div className="eval-table-wrap" tabIndex={0} role="region" aria-label="工程根因归因表">
                    <table className="eval-table">
                      <thead>
                        <tr>
                          <th>根因编码</th>
                          <th>根因类别</th>
                          <th>缺陷数 (S0/S1)</th>
                          <th>关联缺陷</th>
                          <th>系统优化动作</th>
                        </tr>
                      </thead>
                      <tbody>
                        {activeReport.error_analysis.root_cause_breakdown.length === 0 ? (
                          <tr>
                            <td colSpan={5} style={{ color: "var(--text-muted)" }}>
                              无根因告警，当前样本整体质量良好
                            </td>
                          </tr>
                        ) : (
                          activeReport.error_analysis.root_cause_breakdown.map((rc) => (
                            <tr key={rc.code}>
                              <td><code>{rc.code}</code></td>
                              <td><strong>{rc.label}</strong></td>
                              <td>{rc.count} ({rc.s0_s1_count})</td>
                              <td><code>{rc.defect_codes.join(", ")}</code></td>
                              <td>{rc.system_action}</td>
                            </tr>
                          ))
                        )}
                      </tbody>
                    </table>
                  </div>
                </section>
              </div>
            )}

            {/* TAB 2: Multi-Level Hierarchical Metrics Drilldown */}
            {activeTab === "levels" && hm && (
              <div role="tabpanel">
                <div className="eval-level-pills">
                  {hm.levels.map((lvl) => (
                    <button
                      key={lvl}
                      type="button"
                      className={`btn ${activeLevel === lvl ? "btn-primary" : ""}`}
                      onClick={() => setActiveLevel(lvl)}
                    >
                      <Layers size={13} />
                      <span>
                        {{
                          project: "L3 项目级 (Project)",
                          image: "L2 单图级 (Image)",
                          query: "L1 Query 级",
                          object: "L1 对象/图元级 (Object)",
                          exam_set: "L4 整套试卷级 (Exam Set)",
                          page: "L3 单页级 (Page)",
                          entity: "L2 逻辑题实体级 (Entity)",
                          relation: "L2 8类关系级 (Relation)",
                          region: "L1 区域/对象级 (Region)",
                        }[lvl] ?? lvl}
                      </span>
                    </button>
                  ))}
                </div>

                {/* Grounding levels */}
                {hm.task === "grounding" && activeLevel === "project" && hm.project && (
                  <section className="eval-card">
                    <h3>L3 项目层级统计 ({hm.project.project_name})</h3>
                    <div className="eval-kpi-row">
                      <div className="eval-kpi-card"><div className="eval-kpi-label">图像数 / 合格率</div><div className="eval-kpi-val">{hm.project.image_count} / {Math.round(hm.project.pass_rate * 100)}%</div></div>
                      <div className="eval-kpi-card"><div className="eval-kpi-label">图元数 / Query 数</div><div className="eval-kpi-val">{hm.project.total_elements} / {hm.project.total_queries}</div></div>
                      <div className="eval-kpi-card"><div className="eval-kpi-label">均分 / 最低 / P10</div><div className="eval-kpi-val">{hm.project.mean_image_score} / {hm.project.min_image_score} / {hm.project.p10_image_score}</div></div>
                      <div className="eval-kpi-card"><div className="eval-kpi-label">S0 否决图像数</div><div className="eval-kpi-val">{hm.project.s0_veto_image_count}</div></div>
                    </div>
                  </section>
                )}

                {hm.task === "grounding" && activeLevel === "image" && (
                  <section className="eval-card">
                    <h3>L2 单图层级指标</h3>
                    <div className="eval-table-wrap" tabIndex={0} role="region" aria-label="单图层级指标表">
                      <table className="eval-table">
                        <thead>
                          <tr>
                            <th>图像</th><th>得分/等级</th><th>图元/Query</th><th>结构合法</th><th>Mask同步</th>
                            <th>边缘贴合</th><th>细粒度深度</th><th>一物多表</th><th>克隆率</th><th>漏检</th>
                          </tr>
                        </thead>
                        <tbody>
                          {(hm.images ?? []).map((im) => (
                            <tr key={im.image_id}>
                              <td>{im.file_name}</td>
                              <td style={{ color: scoreTone(im.image_score), fontWeight: 700 }}>{im.image_score} ({im.grade})</td>
                              <td>{im.element_count}/{im.query_count}</td>
                              <td>{Math.round(im.schema_validity_rate * 100)}%</td>
                              <td>{im.mask_artifact_sync_rate != null ? `${Math.round(im.mask_artifact_sync_rate * 100)}%` : "—"}</td>
                              <td>{im.avg_boundary_gradient_align ?? "—"}</td>
                              <td>{Math.round(im.fine_grained_depth_ratio * 100)}%</td>
                              <td>{im.multi_expr_reuse_index}</td>
                              <td>{Math.round(im.duplicate_element_clone_rate * 100)}%</td>
                              <td>{im.missed_findings_count}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </section>
                )}

                {hm.task === "grounding" && activeLevel === "query" && (
                  <section className="eval-card">
                    <h3>L1 Query 层级指标</h3>
                    <div className="eval-table-wrap" tabIndex={0} role="region" aria-label="Query层级指标表">
                      <table className="eval-table">
                        <thead>
                          <tr><th>Query ID</th><th>类别</th><th>表述</th><th>目标数</th><th>工具</th><th>得分</th><th>问题</th></tr>
                        </thead>
                        <tbody>
                          {(hm.queries ?? []).map((q) => (
                            <tr key={`${q.image_id}-${q.query_id}`}>
                              <td><code>{q.query_id}</code></td>
                              <td>{q.category}</td>
                              <td>{q.query_text}</td>
                              <td>{q.target_count}</td>
                              <td><code>{q.executed_tools.join(",") || "—"}</code></td>
                              <td style={{ color: scoreTone(q.query_score), fontWeight: 700 }}>{q.query_score}</td>
                              <td><code>{q.l1_issue_codes.join(", ") || "—"}</code></td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </section>
                )}

                {hm.task === "grounding" && activeLevel === "object" && (
                  <section className="eval-card">
                    <h3>L1 对象/图元层级指标</h3>
                    <div className="eval-table-wrap" tabIndex={0} role="region" aria-label="对象层级指标表">
                      <table className="eval-table">
                        <thead>
                          <tr><th>图元名</th><th>几何</th><th>尺度桶</th><th>层级</th><th>边缘贴合</th><th>Mask IoU</th><th>复用表达数</th><th>对象分</th></tr>
                        </thead>
                        <tbody>
                          {(hm.elements ?? []).map((el) => (
                            <tr key={el.element_id}>
                              <td>{el.name}</td>
                              <td><code>{el.geometry}</code></td>
                              <td>{el.size_bucket} ({(el.area_ratio * 100).toFixed(2)}%)</td>
                              <td>{el.is_nested_child ? "内部子件" : "宏观主体"}</td>
                              <td>{el.boundary_gradient_align ?? "—"}</td>
                              <td>{el.mask_sync_iou ?? "—"}</td>
                              <td>{el.expression_count}</td>
                              <td style={{ color: scoreTone(el.object_score), fontWeight: 700 }}>{el.object_score}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </section>
                )}

                {/* Question-Det levels */}
                {hm.task === "question-det" && activeLevel === "exam_set" && hm.exam_set && (
                  <section className="eval-card">
                    <h3>L4 整套试卷层级统计 ({hm.exam_set.document_name})</h3>
                    <div className="eval-kpi-row">
                      <div className="eval-kpi-card"><div className="eval-kpi-label">页数 / 区域 / 实体 / 关系</div><div className="eval-kpi-val">{hm.exam_set.page_count} / {hm.exam_set.total_regions} / {hm.exam_set.total_entities} / {hm.exam_set.total_relations}</div></div>
                      <div className="eval-kpi-card"><div className="eval-kpi-label">页均分 / 短板最低页</div><div className="eval-kpi-val">{hm.exam_set.page_score_mean} / {hm.exam_set.page_score_min}</div></div>
                      <div className="eval-kpi-card"><div className="eval-kpi-label">缺页防误连安全率 (红线)</div><div className="eval-kpi-val" style={{ color: hm.exam_set.cross_page_gap_safety_rate < 1 ? "var(--danger)" : "var(--success)" }}>{Math.round(hm.exam_set.cross_page_gap_safety_rate * 100)}%</div></div>
                      <div className="eval-kpi-card"><div className="eval-kpi-label">残缺元数据完备 / Macro 洁净</div><div className="eval-kpi-val">{Math.round(hm.exam_set.completeness_metadata_integrity * 100)}% / {Math.round(hm.exam_set.macro_clean_merge_integrity * 100)}%</div></div>
                    </div>
                  </section>
                )}

                {hm.task === "question-det" && activeLevel === "page" && (
                  <section className="eval-card">
                    <h3>L3 单页层级指标</h3>
                    <div className="eval-table-wrap" tabIndex={0} role="region" aria-label="单页层级指标表">
                      <table className="eval-table">
                        <thead>
                          <tr>
                            <th>页序</th><th>图像名</th><th>印页</th><th>版面</th><th>区域</th><th>单页分</th>
                            <th>墨迹覆盖</th><th>未框块</th><th>切字率</th><th>留白率</th><th>白名单</th><th>序单调τ</th>
                          </tr>
                        </thead>
                        <tbody>
                          {(hm.pages ?? []).map((p) => (
                            <tr key={p.page_index}>
                              <td>P{p.page_index}</td>
                              <td>{p.image_name}</td>
                              <td>{p.printed_page_no ?? "—"}</td>
                              <td><code>{p.layout_type}</code></td>
                              <td>{p.region_count}</td>
                              <td style={{ color: scoreTone(p.page_score), fontWeight: 700 }}>{p.page_score} ({p.grade})</td>
                              <td>{p.page_ink_recall_ratio != null ? `${Math.round(p.page_ink_recall_ratio * 100)}%` : "—"}</td>
                              <td>{p.uncovered_ink_block_count}</td>
                              <td>{Math.round(p.border_clip_incident_rate * 100)}%</td>
                              <td>{Math.round(p.whitespace_bloat_rate * 100)}%</td>
                              <td>{p.whitelist_intrusion_count}</td>
                              <td>{p.reading_order_monotonicity ?? "—"}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </section>
                )}

                {hm.task === "question-det" && activeLevel === "entity" && (
                  <section className="eval-card">
                    <h3>L2 逻辑题实体层级指标</h3>
                    <div className="eval-table-wrap" tabIndex={0} role="region" aria-label="逻辑题实体表">
                      <table className="eval-table">
                        <thead>
                          <tr><th>标签</th><th>实体类</th><th>印号</th><th>跨页/页序</th><th>碎片数</th><th>小题/图/手写</th><th>完整性</th><th>实体分</th></tr>
                        </thead>
                        <tbody>
                          {(hm.entities ?? []).map((e) => (
                            <tr key={e.bind_id}>
                              <td><strong>{e.q_label}</strong></td>
                              <td><code>{e.entity_kind}</code></td>
                              <td>{e.printed_no ?? "—"}</td>
                              <td>{e.page_indices.join(",")}{e.is_cross_page ? " (跨页)" : ""}</td>
                              <td>{e.fragment_count}</td>
                              <td>{e.sub_question_count}/{e.linked_figure_count}/{e.linked_handwriting_count}</td>
                              <td>{e.completeness}</td>
                              <td style={{ color: scoreTone(e.entity_score), fontWeight: 700 }}>{e.entity_score}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </section>
                )}

                {hm.task === "question-det" && activeLevel === "relation" && hm.relations && (
                  <section className="eval-card">
                    <h3>L2 8 类结构关系层级指标</h3>
                    <div className="eval-kpi-row">
                      <div className="eval-kpi-card"><div className="eval-kpi-label">总关系 / 悬空</div><div className="eval-kpi-val">{hm.relations.total_relations} / {hm.relations.dangling_relations}</div></div>
                      <div className="eval-kpi-card"><div className="eval-kpi-label">小题绑定率</div><div className="eval-kpi-val">{Math.round(hm.relations.sub_question_linkage_rate * 100)}%</div></div>
                      <div className="eval-kpi-card"><div className="eval-kpi-label">图题号一致率</div><div className="eval-kpi-val">{Math.round(hm.relations.figure_caption_consistency_rate * 100)}%</div></div>
                      <div className="eval-kpi-card"><div className="eval-kpi-label">手写 / 解析绑定率</div><div className="eval-kpi-val">{Math.round(hm.relations.handwriting_linkage_rate * 100)}% / {Math.round(hm.relations.solution_linkage_rate * 100)}%</div></div>
                    </div>
                  </section>
                )}

                {hm.task === "question-det" && activeLevel === "region" && (
                  <section className="eval-card">
                    <h3>L1 区域/对象层级指标</h3>
                    <div className="eval-table-wrap" tabIndex={0} role="region" aria-label="区域层级指标表">
                      <table className="eval-table">
                        <thead>
                          <tr><th>区域 ID</th><th>标签</th><th>类别</th><th>形态</th><th>切字边</th><th>尾部留白</th><th>紧致度 PTI</th><th>区域分</th><th>问题</th></tr>
                        </thead>
                        <tbody>
                          {(hm.regions ?? []).map((r) => (
                            <tr key={r.region_id}>
                              <td>P{r.page_index} <code>{r.region_id}</code></td>
                              <td>{r.q_label}</td>
                              <td><code>{r.category}</code></td>
                              <td>{r.is_non_rect_polygon ? `多边形(${r.vertex_count})` : "矩形"}</td>
                              <td>{r.border_clip_sides.join("/") || "—"}</td>
                              <td>{r.whitespace_tail_ratio != null ? `${Math.round(r.whitespace_tail_ratio * 100)}%` : "—"}</td>
                              <td>{r.polygon_tightness_index ?? "—"}</td>
                              <td style={{ color: scoreTone(r.region_score), fontWeight: 700 }}>{r.region_score}</td>
                              <td><code>{r.l1_issue_codes.join(", ") || "—"}</code></td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </section>
                )}
              </div>
            )}

            {/* TAB 3: Defects */}
            {activeTab === "defects" && (
              <section className="eval-card" role="tabpanel">
                <div style={{ display: "flex", gap: 8, marginBottom: 10, flexWrap: "wrap" }}>
                  <select className="input" style={{ width: 130 }} value={sevFilter} onChange={(e) => setSevFilter(e.target.value as "" | EvalSeverity)}>
                    <option value="">全部严重度</option>
                    <option value="S0">S0 致命</option>
                    <option value="S1">S1 严重</option>
                    <option value="S2">S2 中等</option>
                    <option value="S3">S3 轻微</option>
                  </select>
                  <select className="input" style={{ width: 140 }} value={srcFilter} onChange={(e) => setSrcFilter(e.target.value)}>
                    <option value="">全部来源</option>
                    <option value="l1_probe">L1 确定性探针</option>
                    <option value="l2_visual">L2 视觉核验</option>
                    <option value="gt_diff">GT 差分</option>
                    <option value="process">过程契约</option>
                  </select>
                  <input
                    type="search"
                    className="input"
                    style={{ flex: "1 1 200px" }}
                    value={kwFilter}
                    onChange={(e) => setKwFilter(e.target.value)}
                    placeholder="按编码 / 区域 ID / 问题描述过滤…"
                  />
                </div>
                <div className="eval-table-wrap" tabIndex={0} role="region" aria-label="缺陷清单表">
                  <table className="eval-table">
                    <thead>
                      <tr><th>严重度</th><th>编码</th><th>来源</th><th>层级/对象</th><th>根因</th><th>问题描述</th></tr>
                    </thead>
                    <tbody>
                      {filteredDefects.length === 0 ? (
                        <tr><td colSpan={6} style={{ color: "var(--text-muted)" }}>无匹配缺陷</td></tr>
                      ) : (
                        filteredDefects.map((d) => (
                          <tr key={d.defect_id}>
                            <td><span className={`badge eval-sev-${d.severity}`}>{d.severity}</span></td>
                            <td><code>{d.code}</code></td>
                            <td><code>{d.source}</code></td>
                            <td>{d.scope_level} · <code>{d.region_id || d.query_id || d.item_id || "—"}</code></td>
                            <td><code>{d.root_cause}</code></td>
                            <td>{d.message}</td>
                          </tr>
                        ))
                      )}
                    </tbody>
                  </table>
                </div>
              </section>
            )}

            {/* TAB 4: Evidence Gallery */}
            {activeTab === "evidence" && (
              <section className="eval-card" role="tabpanel">
                <h3>高信噪比视觉取证画廊（点击放大）</h3>
                {activeReport.evidence.length === 0 ? (
                  <div style={{ color: "var(--text-muted)", fontSize: 13 }}>本次评估未生成取证图。</div>
                ) : (
                  <div className="eval-ev-grid">
                    {activeReport.evidence.map((ev) => (
                      <div key={ev.evidence_id} className="eval-ev-card" onClick={() => setLightboxEv(ev)}>
                        {ev.url && <img src={evalEvidenceUrl(settings, ev.url)} alt={ev.title} loading="lazy" />}
                        <div style={{ padding: "8px 10px", fontSize: 12 }}>
                          <strong>{ev.title}</strong>
                          <div style={{ color: "var(--text-muted)", marginTop: 2 }}>
                            <code>{ev.kind}</code> · {ev.evidence_id}
                          </div>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </section>
            )}

            {/* TAB 5: Fix Plan */}
            {activeTab === "fixplan" && (
              <section className="eval-card" role="tabpanel">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
                  <h3 style={{ margin: 0 }}>可执行返修工单 (fix_plan.json · 只读隔离)</h3>
                  <div style={{ display: "flex", gap: 6 }}>
                    <button
                      type="button"
                      className="btn"
                      onClick={() => {
                        if (activeReport.fix_plan) {
                          void navigator.clipboard.writeText(JSON.stringify(activeReport.fix_plan, null, 2));
                          onNotify("success", "已复制 fix_plan.json");
                        }
                      }}
                    >
                      <Copy size={13} />
                      <span>复制 JSON</span>
                    </button>
                    <button type="button" className="btn btn-primary" onClick={downloadFixPlan}>
                      <Download size={13} />
                      <span>下载</span>
                    </button>
                  </div>
                </div>
                <pre className="eval-pre">{JSON.stringify(activeReport.fix_plan ?? {}, null, 2)}</pre>
              </section>
            )}
          </>
        )}
      </main>

      {/* Lightbox Modal for Evidence Visual */}
      {lightboxEv && (
        <div className="modal-backdrop" onClick={() => setLightboxEv(null)}>
          <div
            className="modal-card"
            style={{ maxWidth: "92vw", maxHeight: "92vh", display: "flex", flexDirection: "column" }}
            onClick={(e) => e.stopPropagation()}
          >
            <div className="modal-header">
              <strong>{lightboxEv.title} ({lightboxEv.evidence_id})</strong>
              <button type="button" className="btn btn-icon btn-ghost" onClick={() => setLightboxEv(null)}>
                <X size={16} />
              </button>
            </div>
            <div style={{ overflow: "auto", padding: 12, textAlign: "center", background: "#18181b" }}>
              {lightboxEv.url && (
                <img
                  src={evalEvidenceUrl(settings, lightboxEv.url)}
                  alt={lightboxEv.title}
                  style={{ maxWidth: "100%", height: "auto", borderRadius: 6 }}
                />
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
