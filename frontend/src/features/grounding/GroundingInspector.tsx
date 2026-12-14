import { useState } from "react";
import {
  Eye,
  EyeOff,
  Layers,
  MessageSquareText,
  Pencil,
  Plus,
  Trash2,
} from "lucide-react";
import type { Element, Expression, ImageRecord } from "../../types/grounding";
import { getElementGeometry, isNoTargetCategory } from "../../types/grounding";

type Props = {
  image: ImageRecord | null;
  selectedElementId: string | null;
  selectedExpressionId: string | null;
  onSelectElement: (id: string | null) => void;
  onSelectExpression: (id: string | null) => void;
  onUpdateImageStatus: (status: ImageRecord["status"]) => void;
  onUpdateImageDescription: (desc: string) => void;
  onToggleElementVisible: (id: string) => void;
  onRenameElement: (id: string, name: string) => void;
  onDeleteElement: (id: string) => void;
  onOpenNewExpression: () => void;
  onEditExpression: (expr: Expression) => void;
  onDeleteExpression: (id: string) => void;
};

export function GroundingInspector({
  image,
  selectedElementId,
  selectedExpressionId,
  onSelectElement,
  onSelectExpression,
  onUpdateImageStatus,
  onUpdateImageDescription,
  onToggleElementVisible,
  onRenameElement,
  onDeleteElement,
  onOpenNewExpression,
  onEditExpression,
  onDeleteExpression,
}: Props) {
  const [tab, setTab] = useState<"expressions" | "elements">("expressions");
  const [catFilter, setCatFilter] = useState("all");
  const [editingElId, setEditingElId] = useState<string | null>(null);
  const [nameDraft, setNameDraft] = useState("");

  if (!image) {
    return (
      <aside className="panel-right">
        <div className="empty-state" style={{ marginTop: 40 }}>
          <div>请选择或上传图片</div>
        </div>
      </aside>
    );
  }

  const usedCategories = Array.from(new Set(image.expressions.map((e) => e.category)));
  const filteredExpressions =
    catFilter === "all"
      ? image.expressions
      : image.expressions.filter((e) => e.category === catFilter);

  const elementById = new Map<string, Element>(image.elements.map((e) => [e.id, e]));

  return (
    <aside className="panel-right">
      <div className="inspector-tabs">
        <button
          type="button"
          className={`inspector-tab ${tab === "expressions" ? "active" : ""}`}
          onClick={() => setTab("expressions")}
        >
          <MessageSquareText size={13} />
          <span>指代表达 ({image.expressions.length})</span>
        </button>
        <button
          type="button"
          className={`inspector-tab ${tab === "elements" ? "active" : ""}`}
          onClick={() => setTab("elements")}
        >
          <Layers size={13} />
          <span>几何图元 ({image.elements.length})</span>
        </button>
      </div>

      {/* Image Status & Cost Bar */}
      <div className="panel-section" style={{ padding: "8px 12px" }}>
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <span style={{ fontSize: 11.5, color: "var(--text-muted)" }}>图像状态</span>
            <select
              className="select"
              style={{ width: 92, padding: "2px 6px", fontSize: 11.5 }}
              value={image.status}
              onChange={(e) => onUpdateImageStatus(e.target.value as ImageRecord["status"])}
            >
              <option value="pending">待标</option>
              <option value="annotating">进行中</option>
              <option value="done">已完成</option>
            </select>
          </div>
          {image.cost && (
            <span className="badge badge-accent mono" title={`共 ${image.cost.total_calls} 次调用`}>
              ¥{image.cost.total_cost.toFixed(4)}
            </span>
          )}
        </div>
      </div>

      {tab === "expressions" && (
        <div className="panel-scroll">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
            <span style={{ fontSize: 11.5, fontWeight: 600, color: "var(--text-muted)" }}>
              10 类显式指代 Query
            </span>
            <button type="button" className="btn btn-sm btn-primary" onClick={onOpenNewExpression}>
              <Plus size={12} />
              <span>新建表达</span>
            </button>
          </div>

          {usedCategories.length > 0 && (
            <div className="filter-pills" style={{ marginBottom: 8 }}>
              <button
                type="button"
                className={`filter-pill ${catFilter === "all" ? "active" : ""}`}
                onClick={() => setCatFilter("all")}
              >
                全部 ({image.expressions.length})
              </button>
              {usedCategories.map((cat) => (
                <button
                  key={cat}
                  type="button"
                  className={`filter-pill ${catFilter === cat ? "active" : ""}`}
                  onClick={() => setCatFilter(cat)}
                >
                  {cat}
                </button>
              ))}
            </div>
          )}

          {filteredExpressions.length === 0 ? (
            <div className="empty-state">
              <div style={{ fontWeight: 600, color: "var(--text-secondary)" }}>暂无指代表达</div>
              <div style={{ fontSize: 12 }}>绘制图元后点击「新建表达」绑定，或发起自动标注</div>
            </div>
          ) : (
            filteredExpressions.map((expr) => {
              const selected = expr.id === selectedExpressionId;
              const isNeg = isNoTargetCategory(expr.category);
              return (
                <div
                  key={expr.id}
                  className={`card-box ${selected ? "selected" : ""}`}
                  style={{ cursor: "pointer" }}
                  onClick={() => {
                    onSelectExpression(selected ? null : expr.id);
                    if (!selected && expr.elementIds[0]) {
                      onSelectElement(expr.elementIds[0]);
                    }
                  }}
                >
                  <div style={{ display: "flex", alignItems: "flex-start", justifyContent: "space-between", gap: 6 }}>
                    <div style={{ fontWeight: 600, fontSize: 12.5, color: "var(--text)", flex: 1 }}>
                      {expr.text}
                    </div>
                    <div style={{ display: "flex", gap: 2 }} onClick={(e) => e.stopPropagation()}>
                      <button
                        type="button"
                        className="btn btn-icon-sm btn-ghost"
                        onClick={() => onEditExpression(expr)}
                        title="编辑表达与关联"
                      >
                        <Pencil size={11} />
                      </button>
                      <button
                        type="button"
                        className="btn btn-icon-sm btn-ghost"
                        onClick={() => onDeleteExpression(expr.id)}
                        title="删除表达"
                      >
                        <Trash2 size={11} color="var(--danger)" />
                      </button>
                    </div>
                  </div>
                  <div style={{ display: "flex", alignItems: "center", flexWrap: "wrap", gap: 4, marginTop: 6 }}>
                    <span className={`badge ${isNeg ? "badge-warning" : "badge-accent"}`}>
                      {expr.category}
                    </span>
                    {isNeg ? (
                      <span className="badge">拒识 · 空目标</span>
                    ) : expr.elementIds.length === 0 ? (
                      <span className="badge badge-danger">未关联图元</span>
                    ) : (
                      expr.elementIds.map((eid) => {
                        const el = elementById.get(eid);
                        return el ? (
                          <span key={eid} className="badge" style={{ gap: 4 }}>
                            <span
                              style={{
                                width: 7,
                                height: 7,
                                borderRadius: "50%",
                                background: el.color,
                              }}
                            />
                            {el.name}
                          </span>
                        ) : null;
                      })
                    )}
                  </div>
                </div>
              );
            })
          )}

          {/* Optional Image Description Card */}
          <div className="card-box" style={{ background: "var(--bg-subtle)", marginTop: 12 }}>
            <label className="field-label">图像描述（供自动标注与数据集导出）</label>
            <textarea
              className="textarea"
              style={{ minHeight: 56 }}
              value={image.description ?? ""}
              placeholder="可选：描述场景主体、关键部件、标号与空间关系…"
              onChange={(e) => onUpdateImageDescription(e.target.value)}
            />
          </div>
        </div>
      )}

      {tab === "elements" && (
        <div className="panel-scroll">
          {image.elements.length === 0 ? (
            <div className="empty-state">
              <div style={{ fontWeight: 600, color: "var(--text-secondary)" }}>暂无几何图元</div>
              <div style={{ fontSize: 12 }}>使用画布顶部多边形 / 点 / 线 / 画笔 / SAM2 工具绘制</div>
            </div>
          ) : (
            image.elements.map((el) => {
              const geom = getElementGeometry(el);
              const linkedCount = image.expressions.filter((ex) => ex.elementIds.includes(el.id)).length;
              const isSelected = el.id === selectedElementId;
              return (
                <div
                  key={el.id}
                  className={`card-box ${isSelected ? "selected" : ""}`}
                  style={{ display: "flex", alignItems: "center", gap: 8, cursor: "pointer", padding: "8px 9px" }}
                  onClick={() => {
                    onSelectExpression(null);
                    onSelectElement(el.id);
                  }}
                >
                  <div className="color-stripe" style={{ background: el.color }} />
                  <div style={{ flex: 1, minWidth: 0 }}>
                    {editingElId === el.id ? (
                      <input
                        className="input"
                        value={nameDraft}
                        autoFocus
                        onClick={(e) => e.stopPropagation()}
                        onChange={(e) => setNameDraft(e.target.value)}
                        onBlur={() => {
                          if (nameDraft.trim()) onRenameElement(el.id, nameDraft.trim());
                          setEditingElId(null);
                        }}
                        onKeyDown={(e) => {
                          if (e.key === "Enter" && nameDraft.trim()) {
                            onRenameElement(el.id, nameDraft.trim());
                            setEditingElId(null);
                          } else if (e.key === "Escape") {
                            setEditingElId(null);
                          }
                        }}
                      />
                    ) : (
                      <div className="truncate" style={{ fontWeight: 600, fontSize: 12.5 }}>
                        {el.name}
                      </div>
                    )}
                    <div style={{ display: "flex", alignItems: "center", gap: 5, marginTop: 3 }}>
                      <span className="badge">{geom.badge}</span>
                      <span className="badge mono">{el.shapes.length} 形状</span>
                      <span className="badge mono">{linkedCount} 表达</span>
                    </div>
                  </div>
                  <div style={{ display: "flex", gap: 2 }} onClick={(e) => e.stopPropagation()}>
                    <button
                      type="button"
                      className="btn btn-icon-sm btn-ghost"
                      title="重命名"
                      onClick={() => {
                        setNameDraft(el.name);
                        setEditingElId(el.id);
                      }}
                    >
                      <Pencil size={11} />
                    </button>
                    <button
                      type="button"
                      className="btn btn-icon-sm btn-ghost"
                      title={el.visible ? "隐藏" : "显示"}
                      onClick={() => onToggleElementVisible(el.id)}
                    >
                      {el.visible ? <Eye size={12} /> : <EyeOff size={12} />}
                    </button>
                    <button
                      type="button"
                      className="btn btn-icon-sm btn-ghost"
                      title="删除图元"
                      onClick={() => onDeleteElement(el.id)}
                    >
                      <Trash2 size={12} color="var(--danger)" />
                    </button>
                  </div>
                </div>
              );
            })
          )}
        </div>
      )}
    </aside>
  );
}
