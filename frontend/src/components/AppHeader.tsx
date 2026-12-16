import {
  Activity,
  BarChart3,
  Download,
  FileStack,
  HelpCircle,
  Loader2,
  ScanSearch,
  Settings as SettingsIcon,
  ShieldCheck,
  Upload,
} from "lucide-react";
import type { AppView, SaveStatus } from "../types/common";

type Props = {
  task: AppView;
  onSwitchTask: (task: AppView) => void;
  workspaceName: string;
  saveStatus: SaveStatus;
  runningJobCount: number;
  totalJobCount: number;
  onOpenJobs: () => void;
  onOpenSettings: () => void;
  onOpenExport: () => void;
  onImportProject: () => void;
  onOpenHelp: () => void;
};

const SAVE_LABELS: Record<SaveStatus, string> = {
  saved: "已同步",
  saving: "保存中…",
  local: "本地缓存",
  error: "保存异常",
  "sync-error": "同步失败",
};

export function AppHeader({
  task,
  onSwitchTask,
  workspaceName,
  saveStatus,
  runningJobCount,
  totalJobCount,
  onOpenJobs,
  onOpenSettings,
  onOpenExport,
  onImportProject,
  onOpenHelp,
}: Props) {
  return (
    <header className="app-header">
      <div className="header-left">
        <div className="header-brand">
          <div className="brand-mark">G</div>
          <span>Grounding Studio</span>
        </div>

        <nav className="task-switcher" aria-label="任务工作台切换">
          <button
            type="button"
            className={`task-tab ${task === "grounding" ? "active" : ""}`}
            onClick={() => onSwitchTask("grounding")}
          >
            <ScanSearch size={14} />
            <span>指代标注</span>
          </button>
          <button
            type="button"
            className={`task-tab ${task === "question-det" ? "active" : ""}`}
            onClick={() => onSwitchTask("question-det")}
          >
            <FileStack size={14} />
            <span>试卷框题</span>
          </button>
          <button
            type="button"
            className={`task-tab ${task === "batch-results" ? "active" : ""}`}
            onClick={() => onSwitchTask("batch-results")}
          >
            <BarChart3 size={14} />
            <span>批测对比</span>
          </button>
          <button
            type="button"
            className={`task-tab ${task === "auto-eval" ? "active" : ""}`}
            onClick={() => onSwitchTask("auto-eval")}
          >
            <ShieldCheck size={14} />
            <span>自动评估</span>
          </button>
        </nav>
      </div>

      <div className="header-center">
        <div className="header-workspace-chip" title={workspaceName}>
          <span className={`save-dot ${task === "auto-eval" || task === "batch-results" ? "saved" : saveStatus}`} title={SAVE_LABELS[saveStatus]} />
          <span className="truncate">
            {task === "batch-results" ? "飞书 · 三方案批测结果" : task === "auto-eval"
              ? "独立只读质检与多层级评估"
              : workspaceName || (task === "question-det" ? "未命名套卷" : "未命名项目")}
          </span>
          <span className="badge" style={{ fontSize: 10.5 }}>
            {task === "auto-eval" || task === "batch-results" ? "只读结果" : SAVE_LABELS[saveStatus]}
          </span>
        </div>
      </div>

      <div className="header-right">
        <button
          type="button"
          className={`btn ${runningJobCount > 0 ? "btn-soft" : ""}`}
          onClick={onOpenJobs}
          title="查看后台异步标注任务队列"
        >
          {runningJobCount > 0 ? (
            <Loader2 size={14} className="spin" />
          ) : (
            <Activity size={14} />
          )}
          <span>任务中心</span>
          {(runningJobCount > 0 || totalJobCount > 0) && (
            <span className="job-btn-badge">{runningJobCount > 0 ? runningJobCount : totalJobCount}</span>
          )}
        </button>

        {(task === "grounding" || task === "question-det") && (
          <>
            <button type="button" className="btn" onClick={onImportProject} title="导入 project.json">
              <Upload size={14} />
              <span>导入</span>
            </button>

            <button type="button" className="btn" onClick={onOpenExport} title="导出标注数据包">
              <Download size={14} />
              <span>导出</span>
            </button>
          </>
        )}

        <button type="button" className="btn btn-icon" onClick={onOpenSettings} title="模型与服务设置">
          <SettingsIcon size={15} />
        </button>

        <button type="button" className="btn btn-icon" onClick={onOpenHelp} title="快捷键与操作指南">
          <HelpCircle size={15} />
        </button>
      </div>
    </header>
  );
}
