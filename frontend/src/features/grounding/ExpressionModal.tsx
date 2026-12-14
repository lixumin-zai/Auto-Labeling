import { useState } from "react";
import { X } from "lucide-react";
import type { Element, Expression } from "../../types/grounding";
import { QUERY_GROUPS, QUERY_TYPES, getQuerySpec, isNoTargetCategory } from "../../types/grounding";

type Props = {
  initial?: Expression | null;
  elements: Element[];
  defaultElementId?: string | null;
  onSave: (data: { id?: string; text: string; category: string; elementIds: string[] }) => void;
  onClose: () => void;
};

export function ExpressionModal({
  initial,
  elements,
  defaultElementId,
  onSave,
  onClose,
}: Props) {
  const [text, setText] = useState(initial?.text ?? "");
  const [category, setCategory] = useState(initial?.category ?? "基础类别");
  const [selectedIds, setSelectedIds] = useState<string[]>(
    initial ? initial.elementIds : defaultElementId ? [defaultElementId] : [],
  );

  const spec = getQuerySpec(category);
  const isNeg = isNoTargetCategory(category);

  const toggleId = (id: string) => {
    setSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id],
    );
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card modal-sm" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <h3 className="modal-title">{initial ? "编辑指代表达" : "新建指代表达"}</h3>
          <button type="button" className="btn btn-icon btn-ghost" onClick={onClose}>
            <X size={16} />
          </button>
        </div>

        <div className="modal-body">
          <div>
            <label className="field-label">Query 类别（10 类显式规范）</label>
            <select
              className="select"
              value={category}
              onChange={(e) => {
                const next = e.target.value;
                setCategory(next);
                if (isNoTargetCategory(next)) setSelectedIds([]);
              }}
            >
              {QUERY_GROUPS.map((grp) => (
                <optgroup key={grp.key} label={`${grp.label} — ${grp.subtitle}`}>
                  {QUERY_TYPES.filter((q) => q.group === grp.key).map((q) => (
                    <option key={q.key} value={q.label}>
                      {q.label} ({q.shortHint})
                    </option>
                  ))}
                </optgroup>
              ))}
            </select>
            <div style={{ fontSize: 11.5, color: "var(--text-muted)", marginTop: 4 }}>
              {spec.description} · 示例：{spec.examples.join(" / ")}
            </div>
          </div>

          <div>
            <label className="field-label">指代表达文本</label>
            <textarea
              className="textarea"
              value={text}
              autoFocus
              onChange={(e) => setText(e.target.value)}
              placeholder={`例如：${spec.examples[0] ?? "电流表的 0.6 接线柱"}`}
            />
          </div>

          {!isNeg && (
            <div>
              <label className="field-label">关联图元（支持一物多表 / 多目标集合）</label>
              {elements.length === 0 ? (
                <div style={{ fontSize: 12, color: "var(--text-muted)" }}>
                  当前图尚无图元，可先保存草稿再绘制关联
                </div>
              ) : (
                <div style={{ display: "flex", flexDirection: "column", gap: 4, maxHeight: 160, overflowY: "auto" }}>
                  {elements.map((el) => (
                    <label key={el.id} className="check-row" style={{ padding: "4px 6px", borderRadius: 6, background: "var(--bg-subtle)" }}>
                      <input
                        type="checkbox"
                        checked={selectedIds.includes(el.id)}
                        onChange={() => toggleId(el.id)}
                      />
                      <span style={{ width: 8, height: 8, borderRadius: "50%", background: el.color }} />
                      <span>{el.name}</span>
                    </label>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>

        <div className="modal-footer">
          <button type="button" className="btn" onClick={onClose}>
            取消
          </button>
          <button
            type="button"
            className="btn btn-primary"
            disabled={!text.trim()}
            onClick={() => {
              onSave({
                id: initial?.id,
                text: text.trim(),
                category,
                elementIds: isNeg ? [] : selectedIds,
              });
              onClose();
            }}
          >
            保存表达
          </button>
        </div>
      </div>
    </div>
  );
}
