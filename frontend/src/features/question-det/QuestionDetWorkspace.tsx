import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { importPdfToImageRecords, uploadImageFiles } from "../../api/assets";
import { startQuestionDetJob } from "../../api/jobs";
import {
  fetchQuestionSchema,
  fetchQuestionSimulation,
  validateQuestionDocument,
} from "../../api/questionDet";
import {
  createWorkspace,
  deleteWorkspace,
  getWorkspace,
  listWorkspaces,
  saveWorkspace,
} from "../../api/workspaces";
import { AnnotationCanvas } from "../../components/AnnotationCanvas";
import type { Point, SaveStatus, Settings, WorkspaceSummary } from "../../types/common";
import { uid } from "../../types/common";
import type { Project } from "../../types/grounding";
import type { JobDetail } from "../../types/jobs";
import type {
  QuestionDetDocument,
  QuestionDetRegion,
  QuestionDetTool,
  QuestionDetValidationReport,
  QuestionDetViewMode,
  QuestionSchema,
} from "../../types/questionDet";
import { FALLBACK_QUESTION_SCHEMA } from "../../types/questionDet";
import { createQuestionDetDemo } from "../../utils/demos";
import { loadLocalProject, saveLocalProject } from "../../utils/localStore";
import {
  addExamPages,
  addExamRelation,
  applyQuestionDocumentResult,
  deleteExamRelation,
  editExamRegion,
  ensureQuestionDocument,
  projectForTask,
  removeExamPage,
  reorderExamPages,
  updateExamPageMeta,
} from "../../utils/project";
import { ExamSetSidebar } from "./ExamSetSidebar";
import { QuestionDetRunModal } from "./QuestionDetRunModal";
import { QuestionInspector } from "./QuestionInspector";
import { useAnnotationLink } from "../../components/useAnnotationLink";

type Props = {
  settings: Settings;
  pdfAvailable: boolean;
  onWorkspaceInfoChange: (name: string, status: SaveStatus, project: Project) => void;
  onJobCreated: () => void;
  onNotify: (tone: "info" | "success" | "warning" | "error", text: string) => void;
  pendingImportProject: Project | null;
  onConsumedImport: () => void;
  pendingJobToApply: JobDetail | null;
  onConsumedJobApply: () => void;
};

type History = { project: Project; past: Project[]; future: Project[] };

export function QuestionDetWorkspace({
  settings,
  pdfAvailable,
  onWorkspaceInfoChange,
  onJobCreated,
  onNotify,
  pendingImportProject,
  onConsumedImport,
  pendingJobToApply,
  onConsumedJobApply,
}: Props) {
  const [workspaces, setWorkspaces] = useState<WorkspaceSummary[]>([]);
  const [activeWsId, setActiveWsId] = useState<string | null>(null);
  const [history, setHistory] = useState<History>(() => ({
    project: createQuestionDetDemo(),
    past: [],
    future: [],
  }));
  const [currentImageId, setCurrentImageId] = useState<string | null>(
    history.project.images[0]?.id ?? null,
  );
  const [selectedRegionId, setSelectedRegionId] = useState<string | null>(null);
  const [highlightBbox, setHighlightBbox] = useState<[number, number, number, number] | null>(null);
  const [tool, setTool] = useState<QuestionDetTool>("select");
  const link = useAnnotationLink(currentImageId ?? undefined, tool);
  const [viewMode, setViewMode] = useState<QuestionDetViewMode>("fine");
  const [schema, setSchema] = useState<QuestionSchema>(FALLBACK_QUESTION_SCHEMA);
  const [validation, setValidation] = useState<QuestionDetValidationReport | null>(null);
  const [validating, setValidating] = useState(false);
  const [runModalOpen, setRunModalOpen] = useState(false);
  const [saveStatus, setSaveStatus] = useState<SaveStatus>("local");
  const [ready, setReady] = useState(false);

  const project = history.project;
  const skipNextSaveRef = useRef(true);

  const commitProject = useCallback((updater: (prev: Project) => Project) => {
    setHistory((prev) => {
      const next = updater(prev.project);
      if (next === prev.project) return prev;
      return {
        project: next,
        past: [...prev.past.slice(-29), prev.project],
        future: [],
      };
    });
  }, []);

  const undo = useCallback(() => {
    setHistory((prev) => {
      if (!prev.past.length) return prev;
      const previous = prev.past[prev.past.length - 1];
      return {
        project: previous,
        past: prev.past.slice(0, -1),
        future: [prev.project, ...prev.future.slice(0, 29)],
      };
    });
  }, []);

  const redo = useCallback(() => {
    setHistory((prev) => {
      if (!prev.future.length) return prev;
      const next = prev.future[0];
      return {
        project: next,
        past: [...prev.past.slice(-29), prev.project],
        future: prev.future.slice(1),
      };
    });
  }, []);

  // Load schema & workspaces on mount
  const refreshWorkspaces = useCallback(async () => {
    try {
      const list = await listWorkspaces(settings, "question-det");
      setWorkspaces(list);
      return list;
    } catch {
      return [];
    }
  }, [settings]);

  useEffect(() => {
    let alive = true;
    void fetchQuestionSchema(settings).then((s) => alive && setSchema(s));
    (async () => {
      try {
        const list = await refreshWorkspaces();
        if (!alive) return;
        if (list.length > 0) {
          const ws = await getWorkspace(settings, list[0].id);
          if (!alive) return;
          const loaded = ensureQuestionDocument(ws.project);
          skipNextSaveRef.current = true;
          setActiveWsId(ws.id);
          setHistory({ project: loaded, past: [], future: [] });
          setCurrentImageId(loaded.images[0]?.id ?? null);
          setSaveStatus("saved");
        } else {
          // Seed initial demo Exam Set into backend if sync enabled, or restore IndexedDB
          const local = await loadLocalProject("question-det");
          const initial = local
            ? projectForTask(local, "question-det", true)
            : createQuestionDetDemo();
          if (settings.syncEnabled) {
            try {
              const created = await createWorkspace(settings, {
                task: "question-det",
                name: initial.name,
                project: initial,
              });
              if (!alive) return;
              skipNextSaveRef.current = true;
              setActiveWsId(created.id);
              const normalized = ensureQuestionDocument(created.project);
              setHistory({ project: normalized, past: [], future: [] });
              setCurrentImageId(normalized.images[0]?.id ?? null);
              setSaveStatus("saved");
              void refreshWorkspaces();
            } catch {
              skipNextSaveRef.current = true;
              setHistory({ project: initial, past: [], future: [] });
              setCurrentImageId(initial.images[0]?.id ?? null);
              setSaveStatus("local");
            }
          } else {
            skipNextSaveRef.current = true;
            setHistory({ project: initial, past: [], future: [] });
            setCurrentImageId(initial.images[0]?.id ?? null);
          }
        }
      } finally {
        if (alive) setReady(true);
      }
    })();
    return () => {
      alive = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Report workspace metadata up to AppShell
  useEffect(() => {
    onWorkspaceInfoChange(project.name, saveStatus, project);
  }, [project, saveStatus, onWorkspaceInfoChange]);

  // Debounced auto-save to active Exam Set workspace + IndexedDB fallback
  useEffect(() => {
    if (!ready) return;
    if (skipNextSaveRef.current) {
      skipNextSaveRef.current = false;
      return;
    }
    setSaveStatus("saving");
    const timer = window.setTimeout(async () => {
      await saveLocalProject("question-det", project);
      if (!settings.syncEnabled) {
        setSaveStatus("local");
        return;
      }
      try {
        if (activeWsId) {
          const saved = await saveWorkspace(settings, activeWsId, project);
          // Sync any offloaded asset URLs without breaking undo stack
          setWorkspaces((prev) =>
            prev.map((w) => (w.id === saved.id ? saved.summary : w)),
          );
          setSaveStatus("saved");
        } else {
          const created = await createWorkspace(settings, {
            task: "question-det",
            name: project.name,
            project,
          });
          setActiveWsId(created.id);
          await refreshWorkspaces();
          setSaveStatus("saved");
        }
      } catch {
        setSaveStatus("sync-error");
      }
    }, 700);
    return () => window.clearTimeout(timer);
  }, [project, ready, activeWsId, settings, refreshWorkspaces]);

  // Handle project.json import from top header (creates a new Exam Set!)
  useEffect(() => {
    if (!pendingImportProject) return;
    (async () => {
      try {
        const imported = ensureQuestionDocument(pendingImportProject);
        if (settings.syncEnabled) {
          const created = await createWorkspace(settings, {
            task: "question-det",
            name: imported.name,
            project: imported,
          });
          skipNextSaveRef.current = true;
          setActiveWsId(created.id);
          const norm = ensureQuestionDocument(created.project);
          setHistory({ project: norm, past: [], future: [] });
          setCurrentImageId(norm.images[0]?.id ?? null);
          setSelectedRegionId(null);
          setValidation(null);
          await refreshWorkspaces();
        } else {
          setHistory({ project: imported, past: [], future: [] });
          setCurrentImageId(imported.images[0]?.id ?? null);
        }
        onNotify("success", `已导入为独立套卷「${imported.name}」（${imported.images.length} 页）`);
      } catch (err) {
        onNotify("error", err instanceof Error ? err.message : "套卷导入失败");
      } finally {
        onConsumedImport();
      }
    })();
  }, [pendingImportProject, settings, onConsumedImport, onNotify, refreshWorkspaces]);

  // Apply completed Question-Det background job result
  useEffect(() => {
    if (!pendingJobToApply || pendingJobToApply.task !== "question-det") return;
    const res = pendingJobToApply.result as
      | { document?: QuestionDetDocument; validation?: QuestionDetValidationReport; cost?: Project["images"][0]["cost"] }
      | null
      | undefined;
    if (res?.document) {
      commitProject((prev) => applyQuestionDocumentResult(prev, res.document!, res.cost));
      if (res.validation) setValidation(res.validation);
      onNotify("success", `已将后台框题结果应用到当前套卷（${res.document.pages.length} 页）`);
    } else {
      onNotify("warning", "该任务结果中没有可用的题框文档");
    }
    onConsumedJobApply();
  }, [pendingJobToApply, commitProject, onConsumedJobApply, onNotify]);

  // Delete key removes selected region
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if ((e.key === "Delete" || e.key === "Backspace") && selectedRegionId && currentImageId) {
        e.preventDefault();
        commitProject((prev) => editExamRegion(prev, currentImageId, selectedRegionId, null));
        setSelectedRegionId(null);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [selectedRegionId, currentImageId, commitProject]);

  const currentImage = useMemo(
    () => project.images.find((im) => im.id === currentImageId) ?? project.images[0] ?? null,
    [project.images, currentImageId],
  );

  const currentPage = useMemo(
    () =>
      project.questionDocument?.pages.find((p) => p.image_id === currentImage?.id) ?? null,
    [project.questionDocument, currentImage],
  );

  // Handlers
  const handleSelectWorkspace = async (wsId: string) => {
    try {
      const ws = await getWorkspace(settings, wsId);
      const loaded = ensureQuestionDocument(ws.project);
      skipNextSaveRef.current = true;
      setActiveWsId(ws.id);
      setHistory({ project: loaded, past: [], future: [] });
      setCurrentImageId(loaded.images[0]?.id ?? null);
      setSelectedRegionId(null);
      setHighlightBbox(null);
      setValidation(null);
      setSaveStatus("saved");
    } catch (err) {
      onNotify("error", err instanceof Error ? err.message : "加载套卷失败");
    }
  };

  const handleCreateWorkspace = async (name: string) => {
    const emptyProj: Project = ensureQuestionDocument({
      version: 1,
      task: "question-det",
      name,
      images: [],
      questionDocument: null,
    });
    try {
      const created = await createWorkspace(settings, {
        task: "question-det",
        name,
        project: emptyProj,
      });
      skipNextSaveRef.current = true;
      setActiveWsId(created.id);
      setHistory({ project: ensureQuestionDocument(created.project), past: [], future: [] });
      setCurrentImageId(null);
      setSelectedRegionId(null);
      setValidation(null);
      await refreshWorkspaces();
      onNotify("success", `已新建套卷「${name}」`);
    } catch {
      setActiveWsId(null);
      setHistory({ project: emptyProj, past: [], future: [] });
      setCurrentImageId(null);
    }
  };

  const handleDeleteWorkspace = async (wsId: string) => {
    try {
      await deleteWorkspace(settings, wsId);
      const list = await refreshWorkspaces();
      if (wsId === activeWsId) {
        if (list.length > 0) {
          await handleSelectWorkspace(list[0].id);
        } else {
          await handleCreateWorkspace("新试卷套");
        }
      }
      onNotify("info", "已删除套卷");
    } catch (err) {
      onNotify("error", err instanceof Error ? err.message : "删除套卷失败");
    }
  };

  const handleLoadSimulation = async () => {
    try {
      onNotify("info", "正在加载内置 25 场景 6 页模拟套卷…");
      const sim = await fetchQuestionSimulation(settings);
      const simProj = ensureQuestionDocument({
        version: 1,
        task: "question-det",
        name: sim.document.document_name || "25场景模拟套卷",
        images: (sim.studio_project?.images ?? []).map((im) => ({
          ...im,
          elements: [],
          expressions: [],
        })),
        questionDocument: sim.document,
        questionProjection: false,
      });
      const created = await createWorkspace(settings, {
        task: "question-det",
        name: simProj.name,
        project: simProj,
      });
      skipNextSaveRef.current = true;
      setActiveWsId(created.id);
      const loaded = ensureQuestionDocument(created.project);
      setHistory({ project: loaded, past: [], future: [] });
      setCurrentImageId(loaded.images[0]?.id ?? null);
      setValidation(sim.validation);
      setSelectedRegionId(null);
      await refreshWorkspaces();
      onNotify("success", `已创建 6 页模拟套卷（${sim.validation.total_entities} 实体 / ${sim.validation.total_relations} 关系）`);
    } catch (err) {
      onNotify("error", err instanceof Error ? err.message : "加载模拟套卷失败");
    }
  };

  const handleUploadPages = async (files: File[]) => {
    try {
      const added = await uploadImageFiles(settings, files);
      if (!added.length) return;
      commitProject((prev) => addExamPages(prev, added));
      if (!currentImageId) setCurrentImageId(added[0].id);
      onNotify("success", `已向当前套卷追加 ${added.length} 页`);
    } catch (err) {
      onNotify("error", err instanceof Error ? err.message : "上传页面失败");
    }
  };

  const handleImportPdf = async (file: File) => {
    try {
      onNotify("info", `正在拆分 PDF：${file.name}…`);
      const pages = await importPdfToImageRecords(settings, file);
      commitProject((prev) => addExamPages(prev, pages));
      if (!currentImageId && pages[0]) setCurrentImageId(pages[0].id);
      onNotify("success", `PDF 已拆分为 ${pages.length} 页并加入当前套卷`);
    } catch (err) {
      onNotify("error", err instanceof Error ? err.message : "PDF 导入失败");
    }
  };

  const handleRunValidate = async (enablePixelAudit: boolean) => {
    if (!project.questionDocument) return;
    setValidating(true);
    try {
      const res = await validateQuestionDocument(
        settings,
        project.questionDocument,
        project.images,
        { enablePixelAudit, renderPreviews: false },
      );
      setValidation(res.validation);
      // Persist normalized entities & macro_boxes back into workspace!
      commitProject((prev) => ({
        ...prev,
        questionDocument: res.document,
      }));
      onNotify(
        res.validation.error_count === 0 ? "success" : "warning",
        `校验完成：${res.validation.error_count} 错误，${res.validation.warning_count} 警告`,
      );
    } catch (err) {
      onNotify("error", err instanceof Error ? err.message : "整套校验失败");
    } finally {
      setValidating(false);
    }
  };

  return (
    <div className="workspace-body">
      <ExamSetSidebar
        workspaces={workspaces}
        activeWorkspaceId={activeWsId}
        project={project}
        currentImageId={currentImage?.id ?? null}
        pdfAvailable={pdfAvailable}
        onSelectWorkspace={(id) => void handleSelectWorkspace(id)}
        onCreateWorkspace={(name) => void handleCreateWorkspace(name)}
        onRenameWorkspace={(name) =>
          commitProject((prev) => ({
            ...prev,
            name,
            questionDocument: prev.questionDocument
              ? { ...prev.questionDocument, document_name: name }
              : null,
          }))
        }
        onDeleteWorkspace={(id) => void handleDeleteWorkspace(id)}
        onLoadSimulation={() => void handleLoadSimulation()}
        onSelectPage={(id) => {
          setCurrentImageId(id);
          setSelectedRegionId(null);
          setHighlightBbox(null);
        }}
        onUploadPages={(files) => void handleUploadPages(files)}
        onImportPdf={(file) => void handleImportPdf(file)}
        onReorderPages={(from, to) => commitProject((prev) => reorderExamPages(prev, from, to))}
        onRemovePage={(id) => {
          commitProject((prev) => removeExamPage(prev, id));
          if (currentImageId === id) {
            const nextImg = project.images.find((im) => im.id !== id);
            setCurrentImageId(nextImg?.id ?? null);
          }
          setSelectedRegionId(null);
        }}
        onOpenAutoRun={() => setRunModalOpen(true)}
      />

      <AnnotationCanvas
        link={link}
        mode="question-det"
        image={currentImage}
        document={project.questionDocument ?? null}
        page={currentPage}
        tool={tool}
        onToolChange={setTool}
        viewMode={viewMode}
        onViewModeChange={setViewMode}
        selectedRegionId={selectedRegionId}
        onSelectRegionId={(id) => {
          link.setCanvasPick(id ? { id } : null);
          setSelectedRegionId(id);
          setHighlightBbox(null);
        }}
        highlightBboxNorm={highlightBbox}
        onAddRegionPolygon={(points: Point[]) => {
          if (!currentImage) return;
          const rid = `p${currentPage?.page_index ?? 0}_r${uid().slice(0, 6)}`;
          commitProject((prev) => editExamRegion(prev, currentImage.id, rid, {}, points));
          setSelectedRegionId(rid);
          setTool("select");
        }}
        onUpdateRegionPoints={(regionId, points) => {
          if (!currentImage) return;
          commitProject((prev) => editExamRegion(prev, currentImage.id, regionId, {}, points));
        }}
        canUndo={history.past.length > 0}
        canRedo={history.future.length > 0}
        onUndo={undo}
        onRedo={redo}
      />

      <QuestionInspector
        link={link}
        image={currentImage ?? null}
        document={project.questionDocument ?? null}
        page={currentPage}
        schema={schema}
        selectedRegionId={selectedRegionId}
        validation={validation}
        validating={validating}
        onSelectRegion={(id) => {
          if (id) setViewMode("fine");
          setSelectedRegionId(id);
          setHighlightBbox(null);
        }}
        onJumpToPageRegion={(pageIdx, regionId, bboxNorm) => {
          const targetImg = project.images[pageIdx];
          if (targetImg) setCurrentImageId(targetImg.id);
          setViewMode("fine");
          setSelectedRegionId(regionId ?? null);
          setHighlightBbox(bboxNorm ?? null);
        }}
        onUpdateRegion={(regionId, patch: Partial<QuestionDetRegion>) => {
          if (!currentImage) return;
          commitProject((prev) => editExamRegion(prev, currentImage.id, regionId, patch));
        }}
        onDeleteRegion={(regionId) => {
          if (!currentImage) return;
          commitProject((prev) => editExamRegion(prev, currentImage.id, regionId, null));
          setSelectedRegionId(null);
        }}
        onUpdatePageMeta={(patch) => {
          if (!currentImage) return;
          commitProject((prev) => updateExamPageMeta(prev, currentImage.id, patch));
        }}
        onAddRelation={(rel) => commitProject((prev) => addExamRelation(prev, rel))}
        onDeleteRelation={(relId) => commitProject((prev) => deleteExamRelation(prev, relId))}
        onRunValidate={(pixelAudit) => void handleRunValidate(pixelAudit)}
      />

      {runModalOpen && (
        <QuestionDetRunModal
          settings={settings}
          project={project}
          onClose={() => setRunModalOpen(false)}
          onStartJob={async (opts) => {
            try {
              const job = await startQuestionDetJob(settings, {
                workspaceId: activeWsId,
                documentName: project.name,
                pages: project.images,
                policy: opts.policy,
                extraInstruction: opts.extraInstruction,
                maxRepairTurns: opts.maxRepairTurns,
                concurrency: opts.concurrency,
                maxCostCny: opts.maxCostCny,
                alwaysVerifyPageBoundaries: opts.alwaysVerifyPageBoundaries,
                enablePixelAudit: opts.enablePixelAudit,
                model: opts.model,
                verifierModel: opts.verifierModel,
              });
              onJobCreated();
              onNotify("success", `后台任务已启动：${job.title}`);
            } catch (err) {
              onNotify("error", err instanceof Error ? err.message : "启动后台框题任务失败");
              throw err;
            }
          }}
        />
      )}
    </div>
  );
}
