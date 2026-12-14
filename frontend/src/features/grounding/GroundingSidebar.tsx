import { useRef, useState } from "react";
import {
  ChevronDown,
  FolderPlus,
  FolderUp,
  ImagePlus,
  Pencil,
  Search,
  Sparkles,
  Trash2,
} from "lucide-react";
import { thumbUrlForSrc } from "../../api/assets";
import type { WorkspaceSummary } from "../../types/common";
import type { ImageRecord, Project } from "../../types/grounding";

type Props = {
  workspaces: WorkspaceSummary[];
  activeWorkspaceId: string | null;
  project: Project;
  currentImageId: string | null;
  selectedImageIds: Set<string>;
  onSelectWorkspace: (id: string) => void;
  onCreateWorkspace: (name: string) => void;
  onRenameWorkspace: (name: string) => void;
  onDeleteWorkspace: (id: string) => void;
  onSelectImage: (imageId: string) => void;
  onToggleImageSelect: (imageId: string) => void;
  onClearImageSelection: () => void;
  onUploadImages: (files: File[]) => void;
  onDeleteImages: (ids: string[]) => void;
  onOpenAutoRun: (targetImages: ImageRecord[]) => void;
};

export function GroundingSidebar({
  workspaces,
  activeWorkspaceId,
  project,
  currentImageId,
  selectedImageIds,
  onSelectWorkspace,
  onCreateWorkspace,
  onRenameWorkspace,
  onDeleteWorkspace,
  onSelectImage,
  onToggleImageSelect,
  onClearImageSelection,
  onUploadImages,
  onDeleteImages,
  onOpenAutoRun,
}: Props) {
  const [wsOpen, setWsOpen] = useState(false);
  const [creating, setCreating] = useState(false);
  const [newName, setNewName] = useState("");
  const [renaming, setRenaming] = useState(false);
  const [renameDraft, setRenameDraft] = useState(project.name);
  const [search, setSearch] = useState("");
  const [statusFilter, setStatusFilter] = useState<"all" | ImageRecord["status"]>("all");

  const fileRef = useRef<HTMLInputElement>(null);
  const dirRef = useRef<HTMLInputElement>(null);

  const filteredImages = project.images.filter((im) => {
    if (statusFilter !== "all" && im.status !== statusFilter) return false;
    if (search.trim() && !im.name.toLowerCase().includes(search.trim().toLowerCase())) return false;
    return true;
  });

  const currentImage = project.images.find((im) => im.id === currentImageId) ?? project.images[0] ?? null;
  const batchSelectedImages = project.images.filter((im) => selectedImageIds.has(im.id));

  return (
    <aside className="panel-left">
      {/* Multi-Project Switcher */}
      <div className="panel-section">
        <div className="panel-section-title">
          <span>指代标注项目</span>
          <span className="mono">{workspaces.length || 1} 个</span>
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
                onClick={() => setWsOpen((v) => !v)}
              >
                <span className="truncate" style={{ fontWeight: 600 }}>
                  {project.name}
                </span>
                <ChevronDown size={14} />
              </button>
              <button
                type="button"
                className="btn btn-icon"
                title="重命名项目"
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
                title="新建项目"
                onClick={() => {
                  setNewName("");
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
                placeholder="新项目名称，如：物理电路图精标"
                value={newName}
                autoFocus
                onChange={(e) => setNewName(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && newName.trim()) {
                    onCreateWorkspace(newName.trim());
                    setCreating(false);
                    setWsOpen(false);
                  }
                }}
              />
              <button
                type="button"
                className="btn btn-sm btn-primary"
                onClick={() => {
                  onCreateWorkspace(newName.trim() || `新指代项目 ${workspaces.length + 1}`);
                  setCreating(false);
                  setWsOpen(false);
                }}
              >
                创建
              </button>
            </div>
          )}

          {wsOpen && (
            <div className="ws-list-popover">
              {workspaces.map((ws) => (
                <div
                  key={ws.id}
                  className={`ws-list-item ${ws.id === activeWorkspaceId ? "active" : ""}`}
                  style={{ cursor: "pointer" }}
                  onClick={() => {
                    onSelectWorkspace(ws.id);
                    setWsOpen(false);
                  }}
                >
                  <div style={{ minWidth: 0, flex: 1 }}>
                    <div className="truncate" style={{ fontWeight: 600, fontSize: 12 }}>
                      {ws.name}
                    </div>
                    <div className="ws-item-meta mono">
                      {ws.item_count} 图 · {ws.annotation_count} 表达 · {ws.done_count}/{ws.item_count} 完成
                    </div>
                  </div>
                  {workspaces.length > 1 && (
                    <button
                      type="button"
                      className="btn btn-icon-sm btn-ghost"
                      onClick={(e) => {
                        e.stopPropagation();
                        if (window.confirm(`确认删除项目「${ws.name}」吗？`)) {
                          onDeleteWorkspace(ws.id);
                        }
                      }}
                    >
                      <Trash2 size={12} color="var(--danger)" />
                    </button>
                  )}
                </div>
              ))}
            </div>
          )}

          <button
            type="button"
            className="btn btn-primary"
            style={{ width: "100%" }}
            disabled={!currentImage && batchSelectedImages.length === 0}
            onClick={() =>
              onOpenAutoRun(batchSelectedImages.length > 0 ? batchSelectedImages : currentImage ? [currentImage] : [])
            }
          >
            <Sparkles size={14} />
            <span>
              {batchSelectedImages.length > 0
                ? `批量自动标注（已选 ${batchSelectedImages.length} 张）`
                : "当前图自动标注（后台队列）"}
            </span>
          </button>
        </div>
      </div>

      {/* Image Search, Filter & Upload */}
      <div className="panel-section" style={{ padding: "8px 12px", display: "flex", flexDirection: "column", gap: 7 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 5 }}>
          <div style={{ position: "relative", flex: 1 }}>
            <Search
              size={13}
              style={{ position: "absolute", left: 8, top: "50%", transform: "translateY(-50%)", color: "var(--text-muted)" }}
            />
            <input
              className="input"
              style={{ paddingLeft: 26, height: 28 }}
              placeholder="搜索文件名…"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
          </div>
          <input
            ref={fileRef}
            type="file"
            accept="image/*"
            multiple
            hidden
            onChange={(e) => {
              const files = Array.from(e.target.files ?? []);
              if (files.length) onUploadImages(files);
              e.target.value = "";
            }}
          />
          <button type="button" className="btn btn-icon" title="上传图片" onClick={() => fileRef.current?.click()}>
            <ImagePlus size={14} />
          </button>
          <input
            ref={dirRef}
            type="file"
            accept="image/*"
            multiple
            // @ts-expect-error webkitdirectory is standard in Chromium/WebKit
            webkitdirectory=""
            hidden
            onChange={(e) => {
              const files = Array.from(e.target.files ?? []);
              if (files.length) onUploadImages(files);
              e.target.value = "";
            }}
          />
          <button type="button" className="btn btn-icon" title="批量导入文件夹" onClick={() => dirRef.current?.click()}>
            <FolderUp size={14} />
          </button>
        </div>

        <div className="filter-pills">
          {(
            [
              ["all", `全部 ${project.images.length}`],
              ["pending", "待标"],
              ["annotating", "进行中"],
              ["done", "完成"],
            ] as const
          ).map(([k, label]) => (
            <button
              key={k}
              type="button"
              className={`filter-pill ${statusFilter === k ? "active" : ""}`}
              onClick={() => setStatusFilter(k)}
            >
              {label}
            </button>
          ))}
        </div>

        {selectedImageIds.size > 0 && (
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", fontSize: 11.5 }}>
            <span>已多选 {selectedImageIds.size} 张</span>
            <div style={{ display: "flex", gap: 4 }}>
              <button type="button" className="btn btn-sm" onClick={onClearImageSelection}>
                取消
              </button>
              <button
                type="button"
                className="btn btn-sm btn-danger"
                onClick={() => {
                  if (window.confirm(`确认删除已选的 ${selectedImageIds.size} 张图片吗？`)) {
                    onDeleteImages(Array.from(selectedImageIds));
                  }
                }}
              >
                批量删除
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Image List */}
      <div className="panel-scroll">
        {filteredImages.length === 0 ? (
          <div className="empty-state">
            <div style={{ fontWeight: 600, color: "var(--text-secondary)" }}>暂无匹配图片</div>
            <div style={{ fontSize: 12 }}>点击右上角上传单张图片或整个文件夹</div>
          </div>
        ) : (
          filteredImages.map((im) => {
            const checked = selectedImageIds.has(im.id);
            return (
              <div
                key={im.id}
                className={`item-card ${im.id === currentImage?.id ? "active" : ""}`}
                onClick={() => onSelectImage(im.id)}
              >
                <input
                  type="checkbox"
                  checked={checked}
                  onClick={(e) => e.stopPropagation()}
                  onChange={() => onToggleImageSelect(im.id)}
                  style={{ accentColor: "var(--accent)", flexShrink: 0 }}
                />
                <img
                  className="item-thumb item-thumb-square"
                  src={thumbUrlForSrc(im.src)}
                  alt={im.name}
                  loading="lazy"
                />
                <div className="item-info">
                  <div className="item-title" title={im.name}>
                    {im.name}
                  </div>
                  <div className="item-sub">
                    <span className="mono">{im.expressions.length} 表达</span>
                    <span className="mono">{im.elements.length} 图元</span>
                    <span
                      className={`badge ${
                        im.status === "done"
                          ? "badge-success"
                          : im.status === "annotating"
                            ? "badge-warning"
                            : ""
                      }`}
                    >
                      {im.status === "done" ? "完成" : im.status === "annotating" ? "进行中" : "待标"}
                    </span>
                  </div>
                </div>
              </div>
            );
          })
        )}
      </div>
    </aside>
  );
}
