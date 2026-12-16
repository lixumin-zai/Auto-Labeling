import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { uploadImageFiles } from "../../api/assets";
import { predictSamMask } from "../../api/grounding";
import { startGroundingJob } from "../../api/jobs";
import {
  createWorkspace,
  deleteWorkspace,
  getWorkspace,
  listWorkspaces,
  saveWorkspace,
} from "../../api/workspaces";
import { AnnotationCanvas } from "../../components/AnnotationCanvas";
import type { Point, SaveStatus, Settings, WorkspaceSummary } from "../../types/common";
import { COLORS, mergeCostSummaries, uid } from "../../types/common";
import type {
  Element,
  Expression,
  GroundingTool,
  HarnessRunResult,
  ImageRecord,
  Project,
  SamPoint,
} from "../../types/grounding";
import type { JobDetail } from "../../types/jobs";
import { createGroundingDemo } from "../../utils/demos";
import { loadLocalProject, saveLocalProject } from "../../utils/localStore";
import { projectForTask } from "../../utils/project";
import { ExpressionModal } from "./ExpressionModal";
import { GroundingInspector } from "./GroundingInspector";
import { useAnnotationLink } from "../../components/useAnnotationLink";
import { GroundingRunModal } from "./GroundingRunModal";
import { GroundingSidebar } from "./GroundingSidebar";

type Props = {
  settings: Settings;
  samAvailable: boolean;
  onWorkspaceInfoChange: (name: string, status: SaveStatus, project: Project) => void;
  onJobCreated: () => void;
  onNotify: (tone: "info" | "success" | "warning" | "error", text: string) => void;
  pendingImportProject: Project | null;
  onConsumedImport: () => void;
  pendingJobToApply: JobDetail | null;
  onConsumedJobApply: () => void;
};

type History = { project: Project; past: Project[]; future: Project[] };

export function GroundingWorkspace({
  settings,
  samAvailable,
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
    project: createGroundingDemo(),
    past: [],
    future: [],
  }));
  const [currentImageId, setCurrentImageId] = useState<string | null>(
    history.project.images[0]?.id ?? null,
  );
  const [selectedImageIds, setSelectedImageIds] = useState<Set<string>>(new Set());
  const [selectedElementId, setSelectedElementId] = useState<string | null>(null);
  const [selectedExpressionId, setSelectedExpressionId] = useState<string | null>(null);
  const [tool, setTool] = useState<GroundingTool>("select");
  const link = useAnnotationLink(currentImageId ?? undefined, tool);
  const [exprModal, setExprModal] = useState<{ open: boolean; editing: Expression | null }>({
    open: false,
    editing: null,
  });
  const [runModalImages, setRunModalImages] = useState<ImageRecord[] | null>(null);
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
      return {
        project: prev.past[prev.past.length - 1],
        past: prev.past.slice(0, -1),
        future: [prev.project, ...prev.future.slice(0, 29)],
      };
    });
  }, []);

  const redo = useCallback(() => {
    setHistory((prev) => {
      if (!prev.future.length) return prev;
      return {
        project: prev.future[0],
        past: [...prev.past.slice(-29), prev.project],
        future: prev.future.slice(1),
      };
    });
  }, []);

  const refreshWorkspaces = useCallback(async () => {
    try {
      const list = await listWorkspaces(settings, "grounding");
      setWorkspaces(list);
      return list;
    } catch {
      return [];
    }
  }, [settings]);

  // Initial load
  useEffect(() => {
    let alive = true;
    (async () => {
      try {
        const list = await refreshWorkspaces();
        if (!alive) return;
        if (list.length > 0) {
          const params = new URLSearchParams(window.location.hash.split("?")[1]);
          const target = list.find(w => w.id === params.get("workspace")) ?? list[0];
          const ws = await getWorkspace(settings, target.id);
          if (!alive) return;
          skipNextSaveRef.current = true;
          setActiveWsId(ws.id);
          setHistory({ project: ws.project, past: [], future: [] });
          setCurrentImageId(ws.project.images.find(image => image.id === params.get("image"))?.id ?? ws.project.images[0]?.id ?? null);
          setSaveStatus("saved");
        } else {
          const local = await loadLocalProject("grounding");
          const initial = local ? projectForTask(local, "grounding", true) : createGroundingDemo();
          if (settings.syncEnabled) {
            try {
              const created = await createWorkspace(settings, {
                task: "grounding",
                name: initial.name,
                project: initial,
              });
              if (!alive) return;
              skipNextSaveRef.current = true;
              setActiveWsId(created.id);
              setHistory({ project: created.project, past: [], future: [] });
              setCurrentImageId(created.project.images[0]?.id ?? null);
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

  useEffect(() => {
    onWorkspaceInfoChange(project.name, saveStatus, project);
  }, [project, saveStatus, onWorkspaceInfoChange]);

  // Debounced auto-save
  useEffect(() => {
    if (!ready) return;
    if (skipNextSaveRef.current) {
      skipNextSaveRef.current = false;
      return;
    }
    setSaveStatus("saving");
    const timer = window.setTimeout(async () => {
      await saveLocalProject("grounding", project);
      if (!settings.syncEnabled) {
        setSaveStatus("local");
        return;
      }
      try {
        if (activeWsId) {
          const saved = await saveWorkspace(settings, activeWsId, project);
          setWorkspaces((prev) => prev.map((w) => (w.id === saved.id ? saved.summary : w)));
          setSaveStatus("saved");
        } else {
          const created = await createWorkspace(settings, {
            task: "grounding",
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

  // Import project.json as a new Grounding workspace
  useEffect(() => {
    if (!pendingImportProject) return;
    (async () => {
      try {
        if (settings.syncEnabled) {
          const created = await createWorkspace(settings, {
            task: "grounding",
            name: pendingImportProject.name,
            project: pendingImportProject,
          });
          skipNextSaveRef.current = true;
          setActiveWsId(created.id);
          setHistory({ project: created.project, past: [], future: [] });
          setCurrentImageId(created.project.images[0]?.id ?? null);
          await refreshWorkspaces();
        } else {
          setHistory({ project: pendingImportProject, past: [], future: [] });
          setCurrentImageId(pendingImportProject.images[0]?.id ?? null);
        }
        onNotify("success", `已导入项目「${pendingImportProject.name}」（${pendingImportProject.images.length} 张图）`);
      } catch (err) {
        onNotify("error", err instanceof Error ? err.message : "项目导入失败");
      } finally {
        onConsumedImport();
      }
    })();
  }, [pendingImportProject, settings, onConsumedImport, onNotify, refreshWorkspaces]);

  // Apply completed Grounding background job (single or batch)
  useEffect(() => {
    if (!pendingJobToApply || pendingJobToApply.task !== "grounding") return;
    const payload = pendingJobToApply.result as
      | { items?: { image_id: string; ok: boolean; result?: HarnessRunResult }[] }
      | null
      | undefined;
    if (payload?.items?.length) {
      let applied = 0;
      commitProject((prev) => {
        const next = structuredClone(prev);
        for (const item of payload.items ?? []) {
          if (!item.ok || !item.result) continue;
          const img = next.images.find((im) => im.id === item.image_id);
          if (!img) continue;
          img.elements = [...img.elements, ...item.result.elements];
          img.expressions = [...img.expressions, ...item.result.expressions];
          if (item.result.description_text) img.description = item.result.description_text;
          if (item.result.cost) img.cost = mergeCostSummaries(img.cost, item.result.cost);
          img.status = "annotating";
          applied += 1;
        }
        return next;
      });
      onNotify("success", `已将后台标注结果合并至 ${applied} 张图片`);
    }
    onConsumedJobApply();
  }, [pendingJobToApply, commitProject, onConsumedJobApply, onNotify]);

  const currentImage = useMemo(
    () => project.images.find((im) => im.id === currentImageId) ?? project.images[0] ?? null,
    [project.images, currentImageId],
  );

  // Delete key deletes selected element
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if ((e.key === "Delete" || e.key === "Backspace") && selectedElementId && currentImage) {
        e.preventDefault();
        commitProject((prev) => ({
          ...prev,
          images: prev.images.map((im) =>
            im.id !== currentImage.id
              ? im
              : {
                  ...im,
                  elements: im.elements.filter((el) => el.id !== selectedElementId),
                  expressions: im.expressions.map((ex) => ({
                    ...ex,
                    elementIds: ex.elementIds.filter((id) => id !== selectedElementId),
                  })),
                },
          ),
        }));
        setSelectedElementId(null);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [selectedElementId, currentImage, commitProject]);

  const highlightedIds = useMemo(() => {
    if (!currentImage || !selectedExpressionId) return new Set<string>();
    const ex = currentImage.expressions.find((e) => e.id === selectedExpressionId);
    return new Set(ex?.elementIds ?? []);
  }, [currentImage, selectedExpressionId]);

  const mutateCurrentImage = useCallback(
    (fn: (im: ImageRecord) => ImageRecord) => {
      if (!currentImage) return;
      commitProject((prev) => ({
        ...prev,
        images: prev.images.map((im) => (im.id === currentImage.id ? fn(im) : im)),
      }));
    },
    [currentImage, commitProject],
  );

  const createNewElement = useCallback(
    (name: string, shape: Element["shapes"][0]) => {
      if (!currentImage) return;
      const id = uid();
      const color = COLORS[currentImage.elements.length % COLORS.length];
      mutateCurrentImage((im) => ({
        ...im,
        status: im.status === "pending" ? "annotating" : im.status,
        elements: [...im.elements, { id, name, color, visible: true, shapes: [shape] }],
      }));
      setSelectedElementId(id);
      setSelectedExpressionId(null);
    },
    [currentImage, mutateCurrentImage],
  );

  const handleSelectWorkspace = async (wsId: string) => {
    try {
      const ws = await getWorkspace(settings, wsId);
      skipNextSaveRef.current = true;
      setActiveWsId(ws.id);
      setHistory({ project: ws.project, past: [], future: [] });
      setCurrentImageId(ws.project.images[0]?.id ?? null);
      setSelectedImageIds(new Set());
      setSelectedElementId(null);
      setSelectedExpressionId(null);
      setSaveStatus("saved");
    } catch (err) {
      onNotify("error", err instanceof Error ? err.message : "加载项目失败");
    }
  };

  const handleCreateWorkspace = async (name: string) => {
    const emptyProj: Project = { version: 1, task: "grounding", name, images: [] };
    try {
      const created = await createWorkspace(settings, { task: "grounding", name, project: emptyProj });
      skipNextSaveRef.current = true;
      setActiveWsId(created.id);
      setHistory({ project: created.project, past: [], future: [] });
      setCurrentImageId(null);
      setSelectedImageIds(new Set());
      await refreshWorkspaces();
      onNotify("success", `已新建项目「${name}」`);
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
        if (list.length > 0) await handleSelectWorkspace(list[0].id);
        else await handleCreateWorkspace("新指代项目");
      }
      onNotify("info", "已删除项目");
    } catch (err) {
      onNotify("error", err instanceof Error ? err.message : "删除项目失败");
    }
  };

  return (
    <div className="workspace-body">
      <GroundingSidebar
        workspaces={workspaces}
        activeWorkspaceId={activeWsId}
        project={project}
        currentImageId={currentImage?.id ?? null}
        selectedImageIds={selectedImageIds}
        onSelectWorkspace={(id) => void handleSelectWorkspace(id)}
        onCreateWorkspace={(name) => void handleCreateWorkspace(name)}
        onRenameWorkspace={(name) => commitProject((prev) => ({ ...prev, name }))}
        onDeleteWorkspace={(id) => void handleDeleteWorkspace(id)}
        onSelectImage={(id) => {
          setCurrentImageId(id);
          setSelectedElementId(null);
          setSelectedExpressionId(null);
        }}
        onToggleImageSelect={(id) =>
          setSelectedImageIds((prev) => {
            const next = new Set(prev);
            if (next.has(id)) next.delete(id);
            else next.add(id);
            return next;
          })
        }
        onClearImageSelection={() => setSelectedImageIds(new Set())}
        onUploadImages={async (files) => {
          try {
            const added = await uploadImageFiles(settings, files);
            if (!added.length) return;
            commitProject((prev) => ({ ...prev, images: [...prev.images, ...added] }));
            if (!currentImageId) setCurrentImageId(added[0].id);
            onNotify("success", `已上传 ${added.length} 张图片`);
          } catch (err) {
            onNotify("error", err instanceof Error ? err.message : "图片上传失败");
          }
        }}
        onDeleteImages={(ids) => {
          const drop = new Set(ids);
          commitProject((prev) => ({
            ...prev,
            images: prev.images.filter((im) => !drop.has(im.id)),
          }));
          setSelectedImageIds(new Set());
          if (currentImageId && drop.has(currentImageId)) {
            const nextImg = project.images.find((im) => !drop.has(im.id));
            setCurrentImageId(nextImg?.id ?? null);
          }
        }}
        onOpenAutoRun={(imgs) => setRunModalImages(imgs)}
      />

      <AnnotationCanvas
        link={link}
        mode="grounding"
        image={currentImage}
        tool={tool}
        onToolChange={setTool}
        selectedId={selectedElementId}
        highlightedIds={highlightedIds}
        onSelectId={(id) => {
          link.setCanvasPick(id ? { id } : null);
          setSelectedElementId(id);
          setSelectedExpressionId(null);
        }}
        onAddPolygon={(points: Point[]) => {
          createNewElement(`区域 ${(currentImage?.elements.length ?? 0) + 1}`, {
            kind: "polygon",
            operation: "add",
            points,
          });
          setTool("select");
        }}
        onAddPoint={(point: Point) => {
          createNewElement(`点 ${(currentImage?.elements.length ?? 0) + 1}`, {
            kind: "point",
            operation: "add",
            points: [point],
          });
        }}
        onAddLine={(points: Point[]) => {
          createNewElement(`线 ${(currentImage?.elements.length ?? 0) + 1}`, {
            kind: "line",
            operation: "add",
            points,
            lineKind: points.length > 2 ? "path" : "segment",
          });
          setTool("select");
        }}
        onAddStroke={(points: Point[], radius: number, operation: "add" | "subtract") => {
          if (!currentImage) return;
          if (selectedElementId) {
            mutateCurrentImage((im) => ({
              ...im,
              status: im.status === "pending" ? "annotating" : im.status,
              elements: im.elements.map((el) =>
                el.id === selectedElementId
                  ? { ...el, shapes: [...el.shapes, { kind: "stroke", operation, radius, points }] }
                  : el,
              ),
            }));
          } else if (operation === "add") {
            createNewElement(`涂抹 ${(currentImage.elements.length ?? 0) + 1}`, {
              kind: "stroke",
              operation: "add",
              radius,
              points,
            });
          }
        }}
        onUpdateElementPoints={(elementId, shapeIndex, points) => {
          mutateCurrentImage((im) => ({
            ...im,
            elements: im.elements.map((el) =>
              el.id !== elementId
                ? el
                : {
                    ...el,
                    shapes: el.shapes.map((s, idx) => (idx === shapeIndex ? { ...s, points } : s)),
                  },
            ),
          }));
        }}
        samAvailable={samAvailable}
        onRunSam={async (pts: SamPoint[], box: [number, number, number, number] | null) => {
          if (!currentImage) return;
          try {
            const shapes = await predictSamMask(settings, currentImage, pts, box);
            const id = uid();
            const color = COLORS[currentImage.elements.length % COLORS.length];
            mutateCurrentImage((im) => ({
              ...im,
              status: im.status === "pending" ? "annotating" : im.status,
              elements: [
                ...im.elements,
                { id, name: `SAM 区域 ${im.elements.length + 1}`, color, visible: true, shapes },
              ],
            }));
            setSelectedElementId(id);
            setTool("select");
            onNotify("success", `SAM2 分割完成（${shapes.length} 个轮廓）`);
          } catch (err) {
            onNotify("error", err instanceof Error ? err.message : "SAM2 分割失败");
          }
        }}
        canUndo={history.past.length > 0}
        canRedo={history.future.length > 0}
        onUndo={undo}
        onRedo={redo}
      />

      <GroundingInspector
        link={link}
        image={currentImage}
        selectedElementId={selectedElementId}
        selectedExpressionId={selectedExpressionId}
        onSelectElement={setSelectedElementId}
        onSelectExpression={setSelectedExpressionId}
        onUpdateImageStatus={(status) => mutateCurrentImage((im) => ({ ...im, status }))}
        onUpdateImageDescription={(description) => mutateCurrentImage((im) => ({ ...im, description }))}
        onToggleElementVisible={(id) =>
          mutateCurrentImage((im) => ({
            ...im,
            elements: im.elements.map((el) => (el.id === id ? { ...el, visible: !el.visible } : el)),
          }))
        }
        onRenameElement={(id, name) =>
          mutateCurrentImage((im) => ({
            ...im,
            elements: im.elements.map((el) => (el.id === id ? { ...el, name } : el)),
          }))
        }
        onDeleteElement={(id) => {
          mutateCurrentImage((im) => ({
            ...im,
            elements: im.elements.filter((el) => el.id !== id),
            expressions: im.expressions.map((ex) => ({
              ...ex,
              elementIds: ex.elementIds.filter((eid) => eid !== id),
            })),
          }));
          if (selectedElementId === id) setSelectedElementId(null);
        }}
        onOpenNewExpression={() => setExprModal({ open: true, editing: null })}
        onEditExpression={(expr) => setExprModal({ open: true, editing: expr })}
        onDeleteExpression={(id) => {
          mutateCurrentImage((im) => ({
            ...im,
            expressions: im.expressions.filter((ex) => ex.id !== id),
          }));
          if (selectedExpressionId === id) setSelectedExpressionId(null);
        }}
      />

      {exprModal.open && currentImage && (
        <ExpressionModal
          initial={exprModal.editing}
          elements={currentImage.elements}
          defaultElementId={selectedElementId}
          onClose={() => setExprModal({ open: false, editing: null })}
          onSave={(data) => {
            mutateCurrentImage((im) => {
              if (data.id) {
                return {
                  ...im,
                  expressions: im.expressions.map((ex) =>
                    ex.id === data.id
                      ? { ...ex, text: data.text, category: data.category, elementIds: data.elementIds }
                      : ex,
                  ),
                };
              }
              return {
                ...im,
                status: im.status === "pending" ? "annotating" : im.status,
                expressions: [
                  ...im.expressions,
                  { id: uid(), text: data.text, category: data.category, elementIds: data.elementIds },
                ],
              };
            });
          }}
        />
      )}

      {runModalImages && (
        <GroundingRunModal
          settings={settings}
          targetImages={runModalImages}
          onClose={() => setRunModalImages(null)}
          onStartJob={async (cfg) => {
            try {
              const job = await startGroundingJob(settings, {
                workspaceId: activeWsId,
                images: runModalImages,
                config: cfg,
              });
              onJobCreated();
              onNotify("success", `后台任务已启动：${job.title}`);
            } catch (err) {
              onNotify("error", err instanceof Error ? err.message : "启动后台自动标注失败");
              throw err;
            }
          }}
        />
      )}
    </div>
  );
}
