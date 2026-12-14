import { useEffect, useRef, useState } from "react";
import {
  Eye,
  EyeOff,
  FileText,
  Layers,
  MessageSquareText,
  Pencil,
  Plus,
  Search,
  Trash2,
} from "lucide-react";
import type { Element, Expression, ImageRecord } from "../../types/grounding";
import { getElementGeometry, isNoTargetCategory } from "../../types/grounding";
import { TargetPreview } from "../../components/TargetPreview";
import type { AnnotationLink } from "../../components/useAnnotationLink";
import { pointsBounds } from "../../utils/geometry";

function ElementPreview({ image, element }: { image: ImageRecord; element?: Element }) {
  const points = element?.shapes.flatMap((shape) => shape.operation === "add" ? shape.points : []);
  return <TargetPreview image={image} bounds={points?.length ? pointsBounds(points) : undefined} marker={points?.length === 1 ? element?.color : undefined} />;
}

type Props = {
  link: AnnotationLink;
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
  link,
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
  const [tab, setTab] = useState<"expressions" | "elements" | "info">("expressions");
  const [catFilter, setCatFilter] = useState("all");
  const [editingElId, setEditingElId] = useState<string | null>(null);
  const [nameDraft, setNameDraft] = useState("");
  const [search, setSearch] = useState("");
  const selectedCard = useRef<HTMLDivElement>(null);

  useEffect(() => {
    setSearch("");
    setCatFilter("all");
  }, [image?.id, tab]);

  useEffect(() => {
    if (!link.canvasPick) return;
    const picked = link.canvasPick.id;
    const hasExpression = image?.expressions.some((expr) => expr.elementIds.includes(picked));
    setTab((current) => current === "elements" || !hasExpression ? "elements" : "expressions");
    setSearch("");
    setCatFilter("all");
    link.setCanvasPick(null);
  }, [link.canvasPick, image, link.setCanvasPick]);

  useEffect(() => {
    selectedCard.current?.scrollIntoView({ block: "nearest" });
  }, [selectedElementId, selectedExpressionId, tab, link.canvasPick]);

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
  const elementById = new Map<string, Element>(image.elements.map((e) => [e.id, e]));
  const category = usedCategories.includes(catFilter) ? catFilter : "all";
  const matches = (text: string) => text.toLowerCase().includes(search.trim().toLowerCase());
  const filteredExpressions = image.expressions.filter((expr) =>
    (category === "all" || expr.category === category) &&
    (matches(expr.text) || expr.elementIds.some((id) => matches(elementById.get(id)?.name ?? ""))),
  );
  const filteredElements = image.elements.filter((element) => matches(element.name));
  const firstLinked = selectedElementId && !selectedExpressionId
    ? filteredExpressions.find((expr) => expr.elementIds.includes(selectedElementId))
    : null;
  const noMatches = tab === "expressions"
    ? image.expressions.length > 0 && !filteredExpressions.length
    : tab === "elements" && image.elements.length > 0 && !filteredElements.length;

  return (
    <aside className="panel-right">
      <div className="inspector-tabs">
        <button
          type="button"
          className={`inspector-tab ${tab === "expressions" ? "active" : ""}`}
          onClick={() => setTab("expressions")}
        >
          <MessageSquareText size={13} />
          <span>表达 ({image.expressions.length})</span>
        </button>
        <button
          type="button"
          className={`inspector-tab ${tab === "elements" ? "active" : ""}`}
          onClick={() => setTab("elements")}
        >
          <Layers size={13} />
          <span>图元 ({image.elements.length})</span>
        </button>
        <button type="button" className={`inspector-tab ${tab === "info" ? "active" : ""}`} onClick={() => setTab("info")}>
          <FileText size={14} /> 图片信息
        </button>
      </div>

      <div className="inspector-bar">
        <label>图片状态</label>
            <select
              className="select"
              aria-label="图片状态"
              value={image.status}
              onChange={(e) => onUpdateImageStatus(e.target.value as ImageRecord["status"])}
            >
              <option value="pending">待标</option>
              <option value="annotating">进行中</option>
              <option value="done">已完成</option>
            </select>
        {tab === "expressions" && (
          <button type="button" className="btn btn-primary" onClick={onOpenNewExpression}>
            <Plus size={14} /> 新建表达
          </button>
        )}
      </div>

      {tab !== "info" && (
        <div className="inspector-search">
          <label>
            <Search size={15} />
            <input type="search" placeholder={tab === "expressions" ? "搜索表达或图元" : "搜索图元"} value={search} onChange={(event) => setSearch(event.target.value)} />
          </label>
          {tab === "expressions" && (
            <select className="select" aria-label="筛选表达类别" value={category} onChange={(event) => setCatFilter(event.target.value)}>
              <option value="all">全部类别</option>
              {usedCategories.map((category) => <option key={category}>{category}</option>)}
            </select>
          )}
        </div>
      )}
      {noMatches && (
        <div className="empty-state">
          没有匹配的标注
          <button className="btn" onClick={() => { setSearch(""); setCatFilter("all"); }}>清除筛选</button>
        </div>
      )}
      {tab === "expressions" && (
        <div className="panel-scroll">
          {image.expressions.length === 0 ? (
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
                  {...link.cardEvents(expr.elementIds)}
                  ref={selected || expr === firstLinked ? selectedCard : null}
                  data-linked={Boolean((link.canvasHover && expr.elementIds.includes(link.canvasHover)) ||
                    (firstLinked && selectedElementId && expr.elementIds.includes(selectedElementId)))}
                  className={`result-row ${selected ? "selected" : ""}`}
                >
                  <button
                    type="button"
                    className="result-main"
                    aria-pressed={selected}
                    onClick={() => {
                      onSelectExpression(selected ? null : expr.id);
                      onSelectElement(selected ? null : expr.elementIds[0] ?? null);
                    }}
                  >
                    <ElementPreview image={image} element={elementById.get(expr.elementIds[0])} />
                    <span className="result-copy">
                      <span className="category-label">{expr.category}</span>
                      <strong>{expr.text}</strong>
                    <span className="result-meta">
                      {!isNeg && !expr.elementIds.length && <span className="badge badge-danger">未关联图元</span>}
                      {!isNeg && expr.elementIds.slice(0, selected ? undefined : 2).map((elementId) => {
                        const element = elementById.get(elementId);
                        return element && (
                          <span key={elementId} className="target-name">
                            <i style={{ background: element.color }} />{element.name}
                          </span>
                        );
                      })}
                      {!selected && !isNeg && expr.elementIds.length > 2 && `+${expr.elementIds.length - 2}`}
                    </span>
                    </span>
                  </button>
                  <div className="row-actions">
                    <button type="button" className="btn btn-icon btn-ghost" onClick={() => onEditExpression(expr)} title="编辑表达与关联">
                      <Pencil size={14} />
                    </button>
                    <button type="button" className="btn btn-icon btn-ghost" onClick={() => onDeleteExpression(expr.id)} title="删除表达">
                      <Trash2 size={14} />
                    </button>
                  </div>
                </div>
              );
            })
          )}

        </div>
      )}

      {tab === "info" && (
        <div className="panel-scroll">
          <div className="list-heading">
            <strong>图片描述</strong>
            {image.cost && <span>调用 {image.cost.total_calls} 次 · ¥{image.cost.total_cost.toFixed(4)}</span>}
          </div>
            <textarea
              className="textarea"
              aria-label="图片描述"
              rows={10}
              value={image.description ?? ""}
              placeholder="可选：描述场景主体、关键部件、标号与空间关系…"
              onChange={(e) => onUpdateImageDescription(e.target.value)}
            />
          <p>描述用于自动标注和数据集导出。</p>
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
            filteredElements.map((el) => {
              const geom = getElementGeometry(el);
              const linkedCount = image.expressions.filter((ex) => ex.elementIds.includes(el.id)).length;
              const isSelected = el.id === selectedElementId;
              return (
                <div
                  key={el.id}
                  {...link.cardEvents([el.id])}
                  data-linked={link.canvasHover === el.id}
                  ref={isSelected ? selectedCard : null}
                  className={`result-row ${isSelected ? "selected" : ""}`}
                  onClick={() => {
                    onSelectExpression(null);
                    onSelectElement(el.id);
                  }}
                >
                  <ElementPreview image={image} element={el} />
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
                      <button className="element-name" aria-pressed={isSelected}>
                        <i className="target-dot" style={{ background: el.color }} />{el.name}
                      </button>
                    )}
                    <div className="result-meta">{geom.badge} · {el.shapes.length} 个形状 · {linkedCount} 条表达</div>
                  </div>
                  <div className="row-actions" onClick={(e) => e.stopPropagation()}>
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
                      <Trash2 size={14} />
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
