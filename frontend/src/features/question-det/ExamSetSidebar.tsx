import { useRef, useState } from "react";
import {
  ArrowDown,
  ArrowUp,
  BookOpen,
  ChevronDown,
  FilePlus2,
  FileText,
  FolderPlus,
  Pencil,
  Sparkles,
  Trash2,
} from "lucide-react";
import { thumbUrlForSrc } from "../../api/assets";
import type { WorkspaceSummary } from "../../types/common";
import type { Project } from "../../types/grounding";
import { LAYOUT_LABELS } from "../../types/questionDet";

type Props = {
  workspaces: WorkspaceSummary[];
  activeWorkspaceId: string | null;
  project: Project;
  currentImageId: string | null;
  pdfAvailable: boolean;
  onSelectWorkspace: (id: string) => void;
  onCreateWorkspace: (name: string) => void;
  onRenameWorkspace: (name: string) => void;
  onDeleteWorkspace: (id: string) => void;
  onLoadSimulation: () => void;
  onSelectPage: (imageId: string) => void;
  onUploadPages: (files: File[]) => void;
  onImportPdf: (file: File) => void;
  onReorderPages: (fromIndex: number, toIndex: number) => void;
  onRemovePage: (imageId: string) => void;
  onOpenAutoRun: () => void;
};

export function ExamSetSidebar({
  workspaces,
  activeWorkspaceId,
  project,
  currentImageId,
  pdfAvailable,
  onSelectWorkspace,
  onCreateWorkspace,
  onRenameWorkspace,
  onDeleteWorkspace,
  onLoadSimulation,
  onSelectPage,
  onUploadPages,
  onImportPdf,
  onReorderPages,
  onRemovePage,
  onOpenAutoRun,
}: Props) {
  const [setListOpen, setSetListOpen] = useState(false);
  const [creating, setCreating] = useState(false);
  const [newSetName, setNewSetName] = useState("");
  const [renaming, setRenaming] = useState(false);
  const [renameDraft, setRenameDraft] = useState(project.name);
  const [dragIndex, setDragIndex] = useState<number | null>(null);
  const [dragOverIndex, setDragOverIndex] = useState<number | null>(null);

  const imgInputRef = useRef<HTMLInputElement>(null);
  const pdfInputRef = useRef<HTMLInputElement>(null);

  const doc = project.questionDocument;
  const pages = doc?.pages ?? [];
  const totalRegions = pages.reduce((sum, p) => sum + p.regions.length, 0);
  const donePages = pages.filter((p) => p.review_status === "done").length;

  return (
    <aside className="panel-left">
      {/* Level 1: Exam Set (套卷) Switcher & Management */}
      <div className="panel-section">
        <div className="panel-section-title">
          <span>试卷套卷（Exam Sets）</span>
          <span className="mono">{workspaces.length || 1} 套</span>
        </div>

        <div className="ws-selector-box">
          {renaming ? (
            <div className="ws-selector-row">
              <input
                className="input"
                value={renameDraft}
                autoFocus
                onChange={(e) => setRenameDraft(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && renameDraft.trim()) {
                    onRenameWorkspace(renameDraft.trim());
                    setRenaming(false);
                  } else if (e.key === "Escape") {
                    setRenaming(false);
                  }
                }}
              />
              <button
                type="button"
                className="btn btn-sm btn-primary"
                onClick={() => {
                  if (renameDraft.trim()) onRenameWorkspace(renameDraft.trim());
                  setRenaming(false);
                }}
              >
                确认
              </button>
            </div>
          ) : (
            <div className="ws-selector-row">
              <button
                type="button"
                className="btn"
                style={{ flex: 1, justifyContent: "space-between", minWidth: 0 }}
                onClick={() => setSetListOpen((v) => !v)}
              >
                <span className="truncate" style={{ fontWeight: 600 }}>
                  {project.name}
                </span>
                <ChevronDown size={14} />
              </button>
              <button
                type="button"
                className="btn btn-icon"
                title="重命名当前套卷"
                onClick={() => {
                  setRenameDraft(project.name);
                  setRenaming(true);
                }}
              >
                <Pencil size={13} />
              </button>
              <button
                type="button"
                className="btn btn-icon"
                title="新建空白套卷"
                onClick={() => {
                  setNewSetName("");
                  setCreating((v) => !v);
                }}
              >
                <FolderPlus size={14} />
              </button>
            </div>
          )}

          {creating && (
            <div className="ws-selector-row">
              <input
                className="input"
                placeholder="输入新套卷名称，如：七下数学期中卷"
                value={newSetName}
                autoFocus
                onChange={(e) => setNewSetName(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && newSetName.trim()) {
                    onCreateWorkspace(newSetName.trim());
                    setCreating(false);
                    setSetListOpen(false);
                  }
                }}
              />
              <button
                type="button"
                className="btn btn-sm btn-primary"
                onClick={() => {
                  onCreateWorkspace(newSetName.trim() || `新试卷套 ${workspaces.length + 1}`);
                  setCreating(false);
                  setSetListOpen(false);
                }}
              >
                创建
              </button>
            </div>
          )}

          {setListOpen && (
            <div className="ws-list-popover">
              {workspaces.length === 0 ? (
                <div style={{ padding: 8, fontSize: 11.5, color: "var(--text-muted)" }}>
                  当前套卷暂未同步到后端列表
                </div>
              ) : (
                workspaces.map((ws) => (
                  <div
                    key={ws.id}
                    className={`ws-list-item ${ws.id === activeWorkspaceId ? "active" : ""}`}
                    onClick={() => {
                      onSelectWorkspace(ws.id);
                      setSetListOpen(false);
                    }}
                    style={{ cursor: "pointer" }}
                  >
                    <div style={{ minWidth: 0, flex: 1 }}>
                      <div className="truncate" style={{ fontWeight: 600, fontSize: 12 }}>
                        {ws.name}
                      </div>
                      <div className="ws-item-meta mono">
                        {ws.item_count} 页 · {ws.annotation_count} 框 · {ws.done_count}/{ws.item_count} 完成
                      </div>
                    </div>
                    {workspaces.length > 1 && (
                      <button
                        type="button"
                        className="btn btn-icon-sm btn-ghost"
                        title="删除该套卷"
                        onClick={(e) => {
                          e.stopPropagation();
                          if (window.confirm(`确认删除套卷「${ws.name}」吗？`)) {
                            onDeleteWorkspace(ws.id);
                          }
                        }}
                      >
                        <Trash2 size={12} color="var(--danger)" />
                      </button>
                    )}
                  </div>
                ))
              )}
              <button
                type="button"
                className="btn btn-sm btn-soft"
                style={{ width: "100%", marginTop: 4 }}
                onClick={() => {
                  setSetListOpen(false);
                  onLoadSimulation();
                }}
              >
                <BookOpen size={12} />
                <span>加载内置 25 场景模拟套卷 (6 页)</span>
              </button>
            </div>
          )}

          {/* Exam Set Quick Summary & Primary CTA */}
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", fontSize: 11.5, color: "var(--text-muted)" }}>
            <span className="mono">
              {project.images.length} 页 · {totalRegions} 区域 · {doc?.relations.length ?? 0} 关系
            </span>
            <span className="mono">
              已审 {donePages}/{project.images.length}
            </span>
          </div>

          <button
            type="button"
            className="btn btn-primary"
            style={{ width: "100%" }}
            disabled={project.images.length === 0}
            onClick={onOpenAutoRun}
          >
            <Sparkles size={14} />
            <span>整套自动框题（后台队列）</span>
          </button>
        </div>
      </div>

      {/* Level 2: Ordered Pages inside Active Exam Set */}
      <div className="panel-section" style={{ padding: "8px 12px" }}>
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}>
          <span style={{ fontSize: 11.5, fontWeight: 600, color: "var(--text-muted)" }}>
            套卷有序页面（拖拽调序）
          </span>
          <div style={{ display: "flex", gap: 4 }}>
            <input
              ref={imgInputRef}
              type="file"
              accept="image/*"
              multiple
              hidden
              onChange={(e) => {
                const files = Array.from(e.target.files ?? []);
                if (files.length) onUploadPages(files);
                e.target.value = "";
              }}
            />
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => imgInputRef.current?.click()}
              title="向当前套卷追加多页图片"
            >
              <FilePlus2 size={12} />
              <span>加页</span>
            </button>
            <input
              ref={pdfInputRef}
              type="file"
              accept="application/pdf"
              hidden
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) onImportPdf(f);
                e.target.value = "";
              }}
            />
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => pdfInputRef.current?.click()}
              title={pdfAvailable ? "导入 PDF 自动拆分为有序页面" : "后端未安装 pdftoppm 时将提示"}
            >
              <FileText size={12} />
              <span>PDF</span>
            </button>
          </div>
        </div>
      </div>

      <div className="panel-scroll">
        {project.images.length === 0 ? (
          <div className="empty-state">
            <div style={{ fontWeight: 600, color: "var(--text-secondary)" }}>套卷为空</div>
            <div style={{ fontSize: 12 }}>点击上方「加页」上传有序试卷图片，或导入 PDF</div>
            <button type="button" className="btn btn-sm btn-soft" onClick={onLoadSimulation}>
              <BookOpen size={12} />
              <span>加载 6 页模拟套卷</span>
            </button>
          </div>
        ) : (
          project.images.map((im, idx) => {
            const page = pages.find((p) => p.image_id === im.id);
            const regionCount = page?.regions.length ?? 0;
            const layoutLabel = LAYOUT_LABELS[page?.layout_type ?? "single_column"] ?? "单栏";
            const status = page?.review_status ?? "pending";
            return (
              <div
                key={im.id}
                draggable
                onDragStart={() => setDragIndex(idx)}
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragOverIndex(idx);
                }}
                onDragLeave={() => setDragOverIndex((cur) => (cur === idx ? null : cur))}
                onDrop={(e) => {
                  e.preventDefault();
                  if (dragIndex !== null && dragIndex !== idx) {
                    onReorderPages(dragIndex, idx);
                  }
                  setDragIndex(null);
                  setDragOverIndex(null);
                }}
                onDragEnd={() => {
                  setDragIndex(null);
                  setDragOverIndex(null);
                }}
                className={`item-card ${im.id === currentImageId ? "active" : ""} ${
                  dragOverIndex === idx && dragIndex !== idx ? "drag-over" : ""
                }`}
                onClick={() => onSelectPage(im.id)}
              >
                <img
                  className="item-thumb"
                  src={thumbUrlForSrc(im.src)}
                  alt={im.name}
                  loading="lazy"
                />
                <div className="item-info">
                  <div className="item-name-row">
                    <span className="item-index-pill">P{String(idx + 1).padStart(2, "0")}</span>
                    <span className="item-title" title={im.name}>
                      {im.name}
                    </span>
                  </div>
                  <div className="item-sub">
                    {page?.printed_page_no && (
                      <span className="badge badge-accent">印 p.{page.printed_page_no}</span>
                    )}
                    <span>{layoutLabel}</span>
                    <span className="mono">{regionCount} 框</span>
                    <span
                      className={`badge ${
                        status === "done"
                          ? "badge-success"
                          : status === "annotating"
                            ? "badge-warning"
                            : ""
                      }`}
                    >
                      {status === "done" ? "已审" : status === "annotating" ? "标注中" : "待标"}
                    </span>
                  </div>
                </div>
                <div className="item-actions" onClick={(e) => e.stopPropagation()}>
                  <button
                    type="button"
                    className="btn btn-icon-sm btn-ghost"
                    disabled={idx === 0}
                    title="上移一页"
                    onClick={() => onReorderPages(idx, idx - 1)}
                  >
                    <ArrowUp size={11} />
                  </button>
                  <button
                    type="button"
                    className="btn btn-icon-sm btn-ghost"
                    disabled={idx === project.images.length - 1}
                    title="下移一页"
                    onClick={() => onReorderPages(idx, idx + 1)}
                  >
                    <ArrowDown size={11} />
                  </button>
                  <button
                    type="button"
                    className="btn btn-icon-sm btn-ghost"
                    title="从套卷中移除该页"
                    onClick={() => {
                      if (window.confirm(`确认从当前套卷移除第 ${idx + 1} 页（${im.name}）吗？`)) {
                        onRemovePage(im.id);
                      }
                    }}
                  >
                    <Trash2 size={11} color="var(--danger)" />
                  </button>
                </div>
              </div>
            );
          })
        )}
      </div>
    </aside>
  );
}
