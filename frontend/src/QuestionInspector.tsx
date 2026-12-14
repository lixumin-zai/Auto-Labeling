import { useState } from "react";
import { Download, Scan, Trash2 } from "lucide-react";
import { downloadJsonFile, validateQuestions } from "./services";
import type { QuestionDetDocument, QuestionDetRegion, QuestionSchema, Settings } from "./services";

type Props = {
  document?: QuestionDetDocument | null;
  schema?: QuestionSchema;
  settings: Settings;
  imageId: string;
  selectedId: string | null;
  onSelect: (imageId: string, regionId: string) => void;
  onEdit: (id: string, change: Partial<QuestionDetRegion> | null) => void;
  onDraw: () => void;
  onComplete: () => void;
};

export function QuestionInspector({ document, schema, settings, imageId, selectedId, onSelect, onEdit, onDraw, onComplete }: Props) {
  const [review, setReview] = useState<{
    source: QuestionDetDocument;
    result: Awaited<ReturnType<typeof validateQuestions>>;
  }>();
  const [checking, setChecking] = useState(false);
  const [error, setError] = useState("");
  const checked = review?.source === document ? review?.result : undefined;
  const current = checked?.document ?? document;
  const page = current?.pages.find((item) => item.image_id === imageId);
  const regions = page?.regions ?? [];
  const selected = regions.find((region) => region.region_id === selectedId);
  const categories = schema?.categories ?? [];
  const category = categories.find((item) => item.key === selected?.category);
  const related = current?.relations.filter((edge) =>
    edge.source_bind_id === selected?.bind_id || edge.target_bind_id === selected?.bind_id,
  ) ?? [];

  async function verify() {
    if (!document) return;
    setChecking(true);
    setError("");
    try {
      setReview({ source: document, result: await validateQuestions(settings, document) });
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "校验失败");
    } finally {
      setChecking(false);
    }
  }

  return (
    <aside className="annotation-sidebar question-panel" aria-label="题框检查器">
      <header>
        <strong>本页题框 · {regions.length}</strong>
        <button className="button button-primary" onClick={onDraw}><Scan size={14} /> 新建题框</button>
      </header>
      <div className="question-scroll">
        {!schema && <p>未连接分类服务。可编辑轮廓，连接后端后可调整类别和校验。</p>}
        {!regions.length && <div className="question-guide">
          <strong>{page?.layout_type === "non_question" ? "非题目页" : "从第一道题开始"}</strong>
          <p>按 2 沿题号、题干和选项画多边形，按 Enter 完成。避开页眉、页码、邻题和大块答题空白。</p>
          <p>使用「自动框题」可按顺序处理多页，拆分小题、公共材料和手写答案。</p>
        </div>}
        {selected && <section className="question-detail">
          <div className="question-fields">
            <label>题号<input key={`${selected.region_id}-${selected.q_label}`} defaultValue={selected.q_label.replace(/-\d+$/, "")}
              onKeyDown={(event) => { if (event.key === "Enter") event.currentTarget.blur(); }}
              onBlur={(event) => {
                const label = event.target.value.trim();
                const base = selected.q_label.replace(/-\d+$/, "");
                if (label && label !== base) onEdit(selected.region_id, { q_label: label });
                else event.target.value = base;
              }} /></label>
            <label>区域类别<select value={selected.category} disabled={!schema}
              onChange={(event) => onEdit(selected.region_id, { category: event.target.value })}>
              {!category && <option>{selected.category}</option>}
              {categories.map((item) => <option key={item.key} value={item.key}>{item.label}</option>)}
            </select></label>
          </div>
          <p>{category?.description}</p>
          <label>完整性<select value={selected.completeness} disabled={!schema}
            onChange={(event) => onEdit(selected.region_id, { completeness: event.target.value, incomplete_reason: null })}>
            {!schema && <option>{selected.completeness}</option>}
            {schema?.completeness_statuses.map((item) => <option key={item.key} value={item.key}>{item.label}</option>)}
          </select></label>
          <p>绑定 · {selected.bind_id}</p>
          {selected.parent_bind_id && <p>父级 · {selected.parent_bind_id}</p>}
          {related.map((edge) => <p key={edge.relation_id}>
            {schema?.relations.find((item) => item.key === edge.type)?.label ?? edge.type} · {edge.source_bind_id === selected.bind_id ? edge.target_bind_id : edge.source_bind_id}
          </p>)}
          {current?.pages.flatMap((other) => other.regions.filter((item) =>
            item.bind_id === selected.bind_id && item.region_id !== selected.region_id,
          ).map((item) => <button key={item.region_id} className="text-button" onClick={() => onSelect(other.image_id, item.region_id)}>
            第 {other.page_index + 1} 页 · {item.q_label} ↗
          </button>))}
          <button className="question-delete" onClick={() => onEdit(selected.region_id, null)}><Trash2 size={13}/> 删除题框</button>
        </section>}
        {regions.map((region) => <button key={region.region_id} className="question-row"
          aria-pressed={region === selected} onClick={() => onSelect(imageId, region.region_id)}>
          <i style={{ background: region.color }} />
          <strong>{region.q_label}</strong>
          <span>{categories.find((item) => item.key === region.category)?.label ?? region.category}</span>
          {region.completeness !== "complete" && <em>残缺</em>}
        </button>)}
      </div>
      <footer>
        {error && <p role="alert">{error}</p>}
        {checked && <div className="question-report">
          <strong>{checked.validation.error_count} 错误 · {checked.validation.warning_count} 提醒</strong>
          {checked.validation.issues.map((issue, index) => <p key={index}>{issue.message}</p>)}
        </div>}
        <button className="button" disabled={!document || checking} onClick={verify}>
          {checking ? "校验中…" : `校验全文 · ${document?.pages.length ?? 0} 页`}
        </button>
        <button className="button button-primary" disabled={!checked?.validation.passed} onClick={() => {
          if (checked) downloadJsonFile(checked.document, "questions.json");
        }}><Download size={14} /> 导出题框</button>
        {page && <button className="complete-button" onClick={onComplete}>
          {page.review_status === "done" ? "已完成 · 重新编辑" : "完成本页框题"}
        </button>}
      </footer>
    </aside>
  );
}
