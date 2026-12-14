import { useCallback, useEffect, useRef, useState } from "react";
import { fetchHealth, getSettings, saveSettings } from "./api/client";
import { listJobs } from "./api/jobs";
import { AppHeader } from "./components/AppHeader";
import { ExportModal } from "./components/ExportModal";
import { HelpModal } from "./components/HelpModal";
import { JobCenterDrawer } from "./components/JobCenterDrawer";
import { SettingsModal } from "./components/SettingsModal";
import { ToastStack } from "./components/Toast";
import { GroundingWorkspace } from "./features/grounding/GroundingWorkspace";
import { QuestionDetWorkspace } from "./features/question-det/QuestionDetWorkspace";
import type {
  HealthInfo,
  ProjectTask,
  SaveStatus,
  Settings,
  ToastMessage,
} from "./types/common";
import { uid } from "./types/common";
import type { Project } from "./types/grounding";
import type { JobDetail, JobSummary } from "./types/jobs";
import { projectForTask } from "./utils/project";

function taskFromHash(): ProjectTask {
  const hash = window.location.hash.replace(/^#\/?/, "").split("?")[0];
  return hash === "question-det" || hash === "questions" ? "question-det" : "grounding";
}

export default function App() {
  const [task, setTask] = useState<ProjectTask>(() => taskFromHash());
  const [settingsByTask, setSettingsByTask] = useState<Record<ProjectTask, Settings>>(() => ({
    grounding: getSettings("grounding"),
    "question-det": getSettings("question-det"),
  }));
  const [health, setHealth] = useState<HealthInfo | null>(null);

  // Active workspace mirror for header + export modal
  const [workspaceName, setWorkspaceName] = useState("");
  const [saveStatus, setSaveStatus] = useState<SaveStatus>("local");
  const [activeProject, setActiveProject] = useState<Project | null>(null);

  // Global modals / drawers
  const [jobsOpen, setJobsOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [exportOpen, setExportOpen] = useState(false);
  const [helpOpen, setHelpOpen] = useState(false);

  // Background jobs
  const [jobs, setJobs] = useState<JobSummary[]>([]);
  const [pendingJobToApply, setPendingJobToApply] = useState<JobDetail | null>(null);
  const prevRunningIdsRef = useRef<Set<string>>(new Set());

  // Import project.json
  const importInputRef = useRef<HTMLInputElement>(null);
  const [pendingImport, setPendingImport] = useState<{ task: ProjectTask; project: Project } | null>(null);

  // Toasts
  const [toasts, setToasts] = useState<ToastMessage[]>([]);

  const settings = settingsByTask[task];

  const notify = useCallback((tone: ToastMessage["tone"], text: string) => {
    const id = uid();
    setToasts((prev) => [...prev.slice(-3), { id, tone, text }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 4200);
  }, []);

  // Sync URL hash <-> task
  useEffect(() => {
    const onHash = () => setTask(taskFromHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const switchTask = useCallback((next: ProjectTask) => {
    window.location.hash = `#/${next}`;
    setTask(next);
  }, []);

  // Check backend health whenever active API URL changes
  useEffect(() => {
    let alive = true;
    fetchHealth(settings)
      .then((h) => alive && setHealth(h))
      .catch(() => alive && setHealth(null));
    return () => {
      alive = false;
    };
  }, [settings]);

  // Refresh background job list & detect newly completed jobs
  const refreshJobs = useCallback(async () => {
    try {
      const list = await listJobs(settings);
      const prevRunning = prevRunningIdsRef.current;
      for (const j of list) {
        if (prevRunning.has(j.id) && j.status === "completed") {
          notify("success", `后台任务已完成：${j.title}（可在任务中心一键应用）`);
        } else if (prevRunning.has(j.id) && j.status === "failed") {
          notify("error", `后台任务失败：${j.title}`);
        }
      }
      prevRunningIdsRef.current = new Set(
        list.filter((j) => j.status === "queued" || j.status === "running").map((j) => j.id),
      );
      setJobs(list);
    } catch {
      // Backend offline
    }
  }, [settings, notify]);

  useEffect(() => {
    void refreshJobs();
  }, [refreshJobs]);

  const runningJobCount = jobs.filter((j) => j.status === "running" || j.status === "queued").length;

  useEffect(() => {
    if (runningJobCount === 0 && !jobsOpen) return;
    const id = window.setInterval(() => void refreshJobs(), 2500);
    return () => window.clearInterval(id);
  }, [runningJobCount, jobsOpen, refreshJobs]);

  const handleWorkspaceInfoChange = useCallback(
    (name: string, status: SaveStatus, project: Project) => {
      setWorkspaceName(name);
      setSaveStatus(status);
      setActiveProject(project);
    },
    [],
  );

  const handleImportFile = async (file: File) => {
    try {
      const parsed = JSON.parse(await file.text()) as unknown;
      const checked = projectForTask(parsed, task, true);
      setPendingImport({ task, project: checked });
    } catch (err) {
      notify("error", err instanceof Error ? err.message : "导入 project.json 失败");
    }
  };

  return (
    <div className="app-shell" data-task={task}>
      <AppHeader
        task={task}
        onSwitchTask={switchTask}
        workspaceName={workspaceName}
        saveStatus={saveStatus}
        runningJobCount={runningJobCount}
        totalJobCount={jobs.length}
        onOpenJobs={() => {
          setJobsOpen(true);
          void refreshJobs();
        }}
        onOpenSettings={() => setSettingsOpen(true)}
        onOpenExport={() => setExportOpen(true)}
        onImportProject={() => importInputRef.current?.click()}
        onOpenHelp={() => setHelpOpen(true)}
      />

      <input
        ref={importInputRef}
        type="file"
        accept="application/json,.json"
        hidden
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) void handleImportFile(f);
          e.target.value = "";
        }}
      />

      {/* Strictly mount ONLY the active task workspace */}
      {task === "grounding" ? (
        <GroundingWorkspace
          key="grounding"
          settings={settings}
          samAvailable={Boolean(health?.sam_configured || settings.samUrl)}
          onWorkspaceInfoChange={handleWorkspaceInfoChange}
          onJobCreated={() => {
            void refreshJobs();
            setJobsOpen(true);
          }}
          onNotify={notify}
          pendingImportProject={pendingImport?.task === "grounding" ? pendingImport.project : null}
          onConsumedImport={() => setPendingImport(null)}
          pendingJobToApply={pendingJobToApply?.task === "grounding" ? pendingJobToApply : null}
          onConsumedJobApply={() => setPendingJobToApply(null)}
        />
      ) : (
        <QuestionDetWorkspace
          key="question-det"
          settings={settings}
          pdfAvailable={Boolean(health?.pdf_import_available)}
          onWorkspaceInfoChange={handleWorkspaceInfoChange}
          onJobCreated={() => {
            void refreshJobs();
            setJobsOpen(true);
          }}
          onNotify={notify}
          pendingImportProject={pendingImport?.task === "question-det" ? pendingImport.project : null}
          onConsumedImport={() => setPendingImport(null)}
          pendingJobToApply={pendingJobToApply?.task === "question-det" ? pendingJobToApply : null}
          onConsumedJobApply={() => setPendingJobToApply(null)}
        />
      )}

      {jobsOpen && (
        <JobCenterDrawer
          settings={settings}
          activeTask={task}
          jobs={jobs}
          onRefresh={() => void refreshJobs()}
          onApplyJob={(job) => {
            if (job.task !== task) {
              switchTask(job.task);
            }
            setPendingJobToApply(job);
            setJobsOpen(false);
          }}
          onClose={() => setJobsOpen(false)}
        />
      )}

      {settingsOpen && (
        <SettingsModal
          task={task}
          settings={settings}
          onSave={(next) => {
            saveSettings(task, next);
            setSettingsByTask((prev) => ({ ...prev, [task]: next }));
            notify("success", "设置已保存");
          }}
          onClose={() => setSettingsOpen(false)}
        />
      )}

      {exportOpen && activeProject && (
        <ExportModal
          task={task}
          project={activeProject}
          onClose={() => setExportOpen(false)}
          onNotify={(tone, text) => notify(tone, text)}
        />
      )}

      {helpOpen && <HelpModal task={task} onClose={() => setHelpOpen(false)} />}

      <ToastStack items={toasts} />
    </div>
  );
}
