import { useEffect, useState } from "react";
import {
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Loader2,
  Play,
  RefreshCw,
  Square,
  Trash2,
  X,
  XCircle,
} from "lucide-react";
import { cancelJob, deleteJob, getJob } from "../api/jobs";
import type { AppView, Settings } from "../types/common";
import type { JobDetail, JobSummary, JobTask } from "../types/jobs";

type Props = {
  settings: Settings;
  activeTask: AppView;
  jobs: JobSummary[];
  onRefresh: () => void;
  onApplyJob: (job: JobDetail) => void;
  onClose: () => void;
};

const STATUS_META: Record<string, { label: string; cls: string }> = {
  queued: { label: "排队中", cls: "badge" },
  running: { label: "执行中", cls: "badge badge-accent" },
  completed: { label: "已完成", cls: "badge badge-success" },
  failed: { label: "失败", cls: "badge badge-danger" },
  cancelled: { label: "已取消", cls: "badge badge-warning" },
};

export function JobCenterDrawer({
  settings,
  activeTask,
  jobs,
  onRefresh,
  onApplyJob,
  onClose,
}: Props) {
  const [filter, setFilter] = useState<"all" | JobTask>("all");
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [details, setDetails] = useState<Record<string, JobDetail>>({});
  const [loadingId, setLoadingId] = useState<string | null>(null);

  const visibleJobs = filter === "all" ? jobs : jobs.filter((j) => j.task === filter);

  const loadDetail = async (jobId: string) => {
    setLoadingId(jobId);
    try {
      const detail = await getJob(settings, jobId);
      setDetails((prev) => ({ ...prev, [jobId]: detail }));
      return detail;
    } finally {
      setLoadingId(null);
    }
  };

  useEffect(() => {
    if (!expandedId) return;
    const summary = jobs.find((j) => j.id === expandedId);
    if (!summary) return;
    void loadDetail(expandedId);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [expandedId, jobs.find((j) => j.id === expandedId)?.updated_at]);

  const handleApply = async (jobId: string) => {
    const detail = details[jobId] ?? (await loadDetail(jobId));
    if (detail) onApplyJob(detail);
  };

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <aside className="drawer-panel" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div>
            <h3 className="modal-title">后台任务中心</h3>
            <div style={{ fontSize: 11.5, color: "var(--text-muted)", marginTop: 2 }}>
              异步执行不阻塞画布，支持查看日志、取消与结果应用
            </div>
          </div>
          <div style={{ display: "flex", gap: 4 }}>
            <button type="button" className="btn btn-icon btn-ghost" onClick={onRefresh} title="刷新列表">
              <RefreshCw size={15} />
            </button>
            <button type="button" className="btn btn-icon btn-ghost" onClick={onClose}>
              <X size={16} />
            </button>
          </div>
        </div>

        <div className="panel-section" style={{ padding: "8px 14px" }}>
          <div className="filter-pills">
            {(
              [
                ["all", `全部 (${jobs.length})`],
                ["grounding", `指代标注 (${jobs.filter((j) => j.task === "grounding").length})`],
                ["question-det", `试卷框题 (${jobs.filter((j) => j.task === "question-det").length})`],
                ["auto-eval", `自动评估 (${jobs.filter((j) => j.task === "auto-eval").length})`],
              ] as const
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                className={`filter-pill ${filter === key ? "active" : ""}`}
                onClick={() => setFilter(key)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="panel-scroll" style={{ padding: 14 }}>
          {visibleJobs.length === 0 ? (
            <div className="empty-state">
              <Play size={22} />
              <div style={{ fontWeight: 600, color: "var(--text-secondary)" }}>暂无后台任务</div>
              <div style={{ fontSize: 12 }}>
                在左侧发起「自动标注」或「整套自动框题」后，任务会在此持续运行并记录费用。
              </div>
            </div>
          ) : (
            visibleJobs.map((job) => {
              const meta = STATUS_META[job.status] ?? STATUS_META.queued;
              const expanded = expandedId === job.id;
              const detail = details[job.id];
              const pct = Math.round((job.progress ?? 0) * 100);
              const isRunning = job.status === "running" || job.status === "queued";
              return (
                <div key={job.id} className="card-box">
                  <div style={{ display: "flex", alignItems: "flex-start", justifyContent: "space-between", gap: 8 }}>
                    <button
                      type="button"
                      style={{ display: "flex", alignItems: "center", gap: 6, textAlign: "left", flex: 1, minWidth: 0 }}
                      onClick={() => setExpandedId(expanded ? null : job.id)}
                    >
                      {expanded ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                      <div style={{ minWidth: 0 }}>
                        <div className="truncate" style={{ fontWeight: 600, fontSize: 12.5 }}>
                          {job.title}
                        </div>
                        <div style={{ fontSize: 11, color: "var(--text-muted)", marginTop: 2 }}>
                          {job.task === "question-det" ? "试卷框题" : job.task === "auto-eval" ? "自动评估" : "指代标注"} · {job.stage || meta.label}
                          {job.cost_cny > 0 ? ` · ¥${job.cost_cny.toFixed(4)}` : ""}
                        </div>
                      </div>
                    </button>
                    <span className={meta.cls}>
                      {isRunning && <Loader2 size={11} className="spin" />}
                      {job.status === "completed" && <CheckCircle2 size={11} />}
                      {job.status === "failed" && <XCircle size={11} />}
                      {meta.label}
                    </span>
                  </div>

                  {isRunning && (
                    <div style={{ marginTop: 8 }}>
                      <div className="progress-track">
                        <div className="progress-fill" style={{ width: `${Math.max(6, pct)}%` }} />
                      </div>
                    </div>
                  )}

                  {job.error && (
                    <div style={{ marginTop: 6, fontSize: 11.5, color: "var(--danger)" }}>
                      {job.error}
                    </div>
                  )}

                  <div style={{ display: "flex", alignItems: "center", justifyContent: "flex-end", gap: 6, marginTop: 8 }}>
                    {isRunning && (
                      <button
                        type="button"
                        className="btn btn-sm btn-danger"
                        onClick={async () => {
                          await cancelJob(settings, job.id);
                          onRefresh();
                        }}
                      >
                        <Square size={11} />
                        <span>取消</span>
                      </button>
                    )}
                    {job.status === "completed" && (
                      <button
                        type="button"
                        className="btn btn-sm btn-primary"
                        disabled={loadingId === job.id}
                        onClick={() => void handleApply(job.id)}
                      >
                        {job.task === "auto-eval"
                          ? "打开评估报告"
                          : job.task === activeTask
                            ? "应用到当前工作区"
                            : "切换并应用结果"}
                      </button>
                    )}
                    {!isRunning && (
                      <button
                        type="button"
                        className="btn btn-sm btn-ghost"
                        onClick={async () => {
                          await deleteJob(settings, job.id);
                          onRefresh();
                        }}
                        title="删除记录"
                      >
                        <Trash2 size={12} />
                      </button>
                    )}
                  </div>

                  {expanded && (
                    <div style={{ marginTop: 10 }}>
                      {loadingId === job.id && !detail ? (
                        <div style={{ fontSize: 11.5, color: "var(--text-muted)" }}>加载日志…</div>
                      ) : detail ? (
                        <div className="log-box">
                          {detail.events.length === 0 ? (
                            <div>暂无事件日志</div>
                          ) : (
                            detail.events.slice(-40).map((ev, idx) => (
                              <div key={idx}>
                                [{String(ev.type ?? "event")}]{" "}
                                {String(
                                  ev.label ??
                                    ev.result_summary ??
                                    ev.name ??
                                    ev.message ??
                                    (ev.page_index !== undefined ? `第 ${Number(ev.page_index) + 1} 页` : "") ??
                                    "",
                                )}
                              </div>
                            ))
                          )}
                        </div>
                      ) : null}
                    </div>
                  )}
                </div>
              );
            })
          )}
        </div>
      </aside>
    </div>
  );
}
