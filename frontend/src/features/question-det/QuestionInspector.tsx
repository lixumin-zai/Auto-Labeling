import { useEffect, useMemo, useState } from "react";
import {
  ArrowLeft,
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  GitBranch,
  Layers,
  Plus,
  ShieldCheck,
  Trash2,
} from "lucide-react";
import type {
  QuestionDetDocument,
  QuestionDetPageAnnotation,
  QuestionDetRegion,
  QuestionDetValidationIssue,
  QuestionDetValidationReport,
  QuestionSchema,
} from "../../types/questionDet";
import { LAYOUT_LABELS } from "../../types/questionDet";
import type { ImageRecord } from "../../types/grounding";
import { TargetPreview } from "../../components/TargetPreview";
import type { AnnotationLink } from "../../components/useAnnotationLink";

type Props = {
  link: AnnotationLink;
  image: ImageRecord | null;
  document: QuestionDetDocument | null;
  page: QuestionDetPageAnnotation | null;
  schema: QuestionSchema;
  selectedRegionId: string | null;
  validation: QuestionDetValidationReport | null;
  validating: boolean;
  onSelectRegion: (regionId: string | null) => void;
  onJumpToPageRegion: (
    pageIndex: number,
    regionId?: string | null,
    bboxNorm?: [number, number, number, number] | null,
  ) => void;
  onUpdateRegion: (regionId: string, patch: Partial<QuestionDetRegion>) => void;
  onDeleteRegion: (regionId: string) => void;
  onUpdatePageMeta: (
    patch: Partial<Pick<QuestionDetPageAnnotation, "printed_page_no" | "layout_type" | "review_status">>,
  ) => void;
  onAddRelation: (rel: {
    type: string;
    source_bind_id: string;
    target_bind_id: string;
    note?: string;
  }) => void;
  onDeleteRelation: (relationId: string) => void;
  onRunValidate: (enablePixelAudit: boolean) => void;
};

export function QuestionInspector({
  link,
  image,
  document,
  page,
  schema,
  selectedRegionId,
  validation,
  validating,
  onSelectRegion,
  onJumpToPageRegion,
  onUpdateRegion,
  onDeleteRegion,
  onUpdatePageMeta,
  onAddRelation,
  onDeleteRelation,
  onRunValidate,
}: Props) {
  const [tab, setTab] = useState<"regions" | "relations" | "validate">("regions");
  const [catFilter, setCatFilter] = useState<string>("all");
  const [pixelAudit, setPixelAudit] = useState(true);

  useEffect(() => {
    if (link.canvasPick) {
      setTab("regions");
      setCatFilter("all");
      link.setCanvasPick(null);
    }
  }, [link.canvasPick, link.setCanvasPick]);

  // Add relation form state
  const [relSource, setRelSource] = useState("");
  const [relType, setRelType] = useState("sub_question_of");
  const [relTarget, setRelTarget] = useState("");
  const [relNote, setRelNote] = useState("");

  const catLabel = (key: string) =>
    schema.categories.find((c) => c.key === key)?.label ?? key;
  const relLabel = (key: string) =>
    schema.relations.find((r) => r.key === key)?.label ?? key;
  const compLabel = (key: string) =>
    schema.completeness_statuses.find((c) => c.key === key)?.label ?? key;

  const allRegions = useMemo(
    () => (document?.pages ?? []).flatMap((p) => p.regions),
    [document],
  );

  const uniqueBindOptions = useMemo(() => {
    const map = new Map<string, { bind_id: string; q_label: string; category: string; page_index: number }>();
    for (const r of allRegions) {
      if (!map.has(r.bind_id)) {
        map.set(r.bind_id, {
          bind_id: r.bind_id,
          q_label: r.q_label,
          category: r.category,
          page_index: r.page_index,
        });
      }
    }
    return Array.from(map.values());
  }, [allRegions]);

  const pageRegions = page?.regions ?? [];
  const categories = Array.from(new Set(pageRegions.map((region) => region.category)));
  const filteredRegions =
    catFilter === "all" || !categories.includes(catFilter)
      ? pageRegions
      : pageRegions.filter((r) => r.category === catFilter);

  const selectedRegion = pageRegions.find((r) => r.region_id === selectedRegionId) ?? null;
  const sequence = selectedRegion && filteredRegions.includes(selectedRegion) ? filteredRegions : pageRegions;
  const position = sequence.findIndex((region) => region.region_id === selectedRegionId);

  // Linked regions on OTHER pages sharing same bind_id
  const siblingRegions = useMemo(() => {
    if (!selectedRegion) return [];
    return allRegions.filter(
      (r) => r.bind_id === selectedRegion.bind_id && r.region_id !== selectedRegion.region_id,
    );
  }, [allRegions, selectedRegion]);

  // Group entities by root_bind_id for Tab 2
  const groupedEntities = useMemo(() => {
    const map = new Map<
      string,
      { root: string; label: string; color: string; pages: Set<number>; regions: QuestionDetRegion[] }
    >();
    for (const r of allRegions) {
      const root = r.root_bind_id || r.bind_id;
      if (!map.has(root)) {
        map.set(root, {
          root,
          label: r.q_label,
          color: r.color,
          pages: new Set([r.page_index]),
          regions: [r],
        });
      } else {
        const entry = map.get(root)!;
        entry.pages.add(r.page_index);
        entry.regions.push(r);
      }
    }
    return Array.from(map.values());
  }, [allRegions]);

  const issueCount = (validation?.error_count ?? 0) + (validation?.warning_count ?? 0);

  return (
    <aside className="panel-right">
      <div className="inspector-tabs">
        <button
          type="button"
          className={`inspector-tab ${tab === "regions" ? "active" : ""}`}
          onClick={() => setTab("regions")}
        >
          <Layers size={13} />
          <span>本页 ({pageRegions.length})</span>
        </button>
        <button
          type="button"
          className={`inspector-tab ${tab === "relations" ? "active" : ""}`}
          onClick={() => setTab("relations")}
        >
          <GitBranch size={13} />
          <span>关系 ({document?.relations.length ?? 0})</span>
        </button>
        <button
          type="button"
          className={`inspector-tab ${tab === "validate" ? "active" : ""}`}
          onClick={() => setTab("validate")}
        >
          <ShieldCheck size={13} />
          <span>校验 {issueCount > 0 ? `(${issueCount})` : ""}</span>
        </button>
      </div>

      {/* TAB 1: Current Page Meta & Regions */}
      {tab === "regions" && (
        <div className="panel-scroll" key={selectedRegion?.region_id ?? "list"}>
          {page && !selectedRegion && (
            <div className="card-box" style={{ background: "var(--bg-subtle)" }}>
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 6 }}>
                <span style={{ fontWeight: 600, fontSize: 12 }}>
                  第 {page.page_index + 1} 页属性
                </span>
                <select
                  className="select"
                  style={{ width: 96, padding: "2px 6px", fontSize: 11.5 }}
                  value={page.review_status ?? "pending"}
                  onChange={(e) =>
                    onUpdatePageMeta({
                      review_status: e.target.value as "pending" | "annotating" | "done",
                    })
                  }
                >
                  <option value="pending">待标</option>
                  <option value="annotating">标注中</option>
                  <option value="done">已审完</option>
                </select>
              </div>
              <details>
                <summary>页码与版面 · {LAYOUT_LABELS[page.layout_type] ?? page.layout_type}</summary>
              <div className="form-grid">
                <div>
                  <label className="field-label">印刷页码</label>
                  <input
                    className="input mono"
                    value={page.printed_page_no ?? ""}
                    placeholder="如 3"
                    onChange={(e) =>
                      onUpdatePageMeta({ printed_page_no: e.target.value.trim() || null })
                    }
                  />
                </div>
                <div>
                  <label className="field-label">版面类型</label>
                  <select
                    className="select"
                    value={page.layout_type}
                    onChange={(e) => onUpdatePageMeta({ layout_type: e.target.value })}
                  >
                    {Object.entries(LAYOUT_LABELS).map(([k, v]) => (
                      <option key={k} value={k}>
                        {v}
                      </option>
                    ))}
                  </select>
                </div>
              </div>
              </details>
            </div>
          )}

          {/* Selected Region Full Editor */}
          {selectedRegion && (
            <div className="region-editor">
              <div className="region-navigation">
                <button className="btn btn-ghost" type="button" onClick={() => onSelectRegion(null)}>
                  <ArrowLeft size={15} /> 返回题框列表
                </button>
                <button className="btn btn-icon" title="上一题框" disabled={position <= 0} onClick={() => onSelectRegion(sequence[position - 1].region_id)}><ChevronLeft size={15} /></button>
                <span>{position + 1} / {sequence.length}</span>
                <button className="btn btn-icon" title="下一题框" disabled={position >= sequence.length - 1} onClick={() => onSelectRegion(sequence[position + 1].region_id)}><ChevronRight size={15} /></button>
              </div>
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 8 }}>
                <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                  <span
                    style={{
                      width: 10,
                      height: 10,
                      borderRadius: "50%",
                      background: selectedRegion.color,
                    }}
                  />
                  <strong style={{ fontSize: 13 }}>{selectedRegion.q_label}</strong>

                </div>
                <button
                  type="button"
                  className="btn btn-sm btn-danger"
                  onClick={() => onDeleteRegion(selectedRegion.region_id)}
                >
                  <Trash2 size={12} />
                  <span>删除</span>
                </button>
              </div>

              <div className="form-grid" style={{ marginBottom: 8 }}>
                <div>
                  <label className="field-label">展示题号</label>
                  <input
                    className="input mono"
                    value={selectedRegion.q_label}
                    onChange={(e) => onUpdateRegion(selectedRegion.region_id, { q_label: e.target.value })}
                  />
                </div>
                <div>
                  <label className="field-label">印刷题号</label>
                  <input
                    className="input mono"
                    value={selectedRegion.printed_no ?? ""}
                    placeholder="如 1 / (2)"
                    onChange={(e) =>
                      onUpdateRegion(selectedRegion.region_id, {
                        printed_no: e.target.value.trim() || null,
                      })
                    }
                  />
                </div>
              </div>

              <div style={{ marginBottom: 8 }}>
                <label className="field-label">题框类别</label>
                <select
                  className="select"
                  value={selectedRegion.category}
                  onChange={(e) => onUpdateRegion(selectedRegion.region_id, { category: e.target.value })}
                >
                  {schema.categories.map((c) => (
                    <option key={c.key} value={c.key}>
                      {c.label}
                    </option>
                  ))}
                </select>
              </div>

              <div style={{ marginBottom: 8 }}>
                <label className="field-label">完整度</label>
                <select
                  className="select"
                  value={selectedRegion.completeness}
                  onChange={(e) => onUpdateRegion(selectedRegion.region_id, { completeness: e.target.value })}
                >
                  {schema.completeness_statuses.map((c) => (
                    <option key={c.key} value={c.key}>
                      {c.label}
                    </option>
                  ))}
                </select>
              </div>

              {(selectedRegion.category === "figure" ||
                selectedRegion.category === "shared_figure" ||
                selectedRegion.figure_caption) && (
                <div style={{ marginBottom: 8 }}>
                  <label className="field-label">图题注</label>
                  <input
                    className="input"
                    value={selectedRegion.figure_caption ?? ""}
                    placeholder="如 第5题图"
                    onChange={(e) =>
                      onUpdateRegion(selectedRegion.region_id, {
                        figure_caption: e.target.value.trim() || null,
                      })
                    }
                  />
                </div>
              )}

              {selectedRegion.completeness !== "complete" && (
                <div style={{ marginBottom: 8 }}>
                  <label className="field-label">残缺说明</label>
                  <input
                    className="input"
                    value={selectedRegion.incomplete_reason ?? ""}
                    placeholder="如 缺印刷第 4 页"
                    onChange={(e) =>
                      onUpdateRegion(selectedRegion.region_id, {
                        incomplete_reason: e.target.value.trim() || null,
                      })
                    }
                  />
                </div>
              )}

              <details>
                <summary>绑定与层级</summary>
                <p className="mono">题框编号 · {selectedRegion.region_id}</p>
              <div className="form-grid" style={{ marginBottom: 8 }}>
                <div>
                  <label className="field-label">绑定编号</label>
                  <input
                    className="input mono"
                    value={selectedRegion.bind_id}
                    onChange={(e) => onUpdateRegion(selectedRegion.region_id, { bind_id: e.target.value })}
                  />
                </div>
                <div>
                  <label className="field-label">所属上级</label>
                  <select
                    className="select"
                    value={selectedRegion.parent_bind_id ?? ""}
                    onChange={(e) =>
                      onUpdateRegion(selectedRegion.region_id, {
                        parent_bind_id: e.target.value || null,
                      })
                    }
                  >
                    <option value="">（无父级）</option>
                    {uniqueBindOptions
                      .filter((o) => o.bind_id !== selectedRegion.bind_id)
                      .map((o) => (
                        <option key={o.bind_id} value={o.bind_id}>
                          P{o.page_index + 1} · {o.q_label} ({o.bind_id})
                        </option>
                      ))}
                  </select>
                </div>
              </div>

              </details>
              {siblingRegions.length > 0 && (
                <div style={{ display: "flex", flexWrap: "wrap", gap: 4, marginTop: 6 }}>
                  <span style={{ fontSize: 11, color: "var(--text-muted)" }}>同实体片段：</span>
                  {siblingRegions.map((s) => (
                    <button
                      key={s.region_id}
                      type="button"
                      className="btn btn-sm btn-soft"
                      onClick={() => onJumpToPageRegion(s.page_index, s.region_id)}
                    >
                      第 {s.page_index + 1} 页 · {s.q_label}
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}

          {!selectedRegion && (
            <>
              <div className="list-heading">
                <strong>本页题框</strong>
                <select className="select" aria-label="筛选题框类别" value={categories.includes(catFilter) ? catFilter : "all"} onChange={(event) => setCatFilter(event.target.value)}>
                  <option value="all">全部类别</option>
                  {categories.map((category) => <option key={category} value={category}>{catLabel(category)}</option>)}
                </select>
              </div>
              {!pageRegions.length && <div className="empty-state">本页暂无题框，使用多边形工具绘制或选择整套自动框题。</div>}
              {filteredRegions.map((region) => (
                <button
                  key={region.region_id}
                  type="button"
                  className="result-row"
                  {...link.cardEvents([region.region_id])}
                  data-linked={link.canvasHover === region.region_id}
                  onClick={() => onSelectRegion(region.region_id)}
                >
                  <TargetPreview image={image} bounds={region.bbox_px} />
                  <span className="result-main">
                    <span className="region-heading">
                      <i className="target-dot" style={{ background: region.color }} />
                      <strong>{region.q_label}</strong>
                      <span className="category-label">{catLabel(region.category)}</span>
                      {region.completeness !== "complete" && <span className="badge badge-warning">{compLabel(region.completeness)}</span>}
                    </span>
                    {region.first_line_snippet && <span className="result-meta">{region.first_line_snippet}</span>}
                  </span>
                  <ChevronRight size={15} />
                </button>
              ))}
            </>
          )}
        </div>
      )}

      {/* TAB 2: Exam-Set Entities & Relations Editor */}
      {tab === "relations" && (
        <div className="panel-scroll">
          <details className="card-box">
            <summary>新建关系</summary>
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              <select
                className="select"
                value={relSource}
                onChange={(e) => setRelSource(e.target.value)}
              >
                <option value="">选择源实体（如 小题 / 配图 / 手写 / 续页）</option>
                {uniqueBindOptions.map((o) => (
                  <option key={o.bind_id} value={o.bind_id}>
                    P{o.page_index + 1} · {o.q_label} [{catLabel(o.category)}] ({o.bind_id})
                  </option>
                ))}
              </select>
              <select
                className="select"
                value={relType}
                onChange={(e) => setRelType(e.target.value)}
              >
                {schema.relations.map((r) => (
                  <option key={r.key} value={r.key}>
                    {r.label}
                  </option>
                ))}
              </select>
              <select
                className="select"
                value={relTarget}
                onChange={(e) => setRelTarget(e.target.value)}
              >
                <option value="">选择目标实体（如 大题题干 / 公共材料）</option>
                {uniqueBindOptions
                  .filter((o) => o.bind_id !== relSource)
                  .map((o) => (
                    <option key={o.bind_id} value={o.bind_id}>
                      P{o.page_index + 1} · {o.q_label} [{catLabel(o.category)}] ({o.bind_id})
                    </option>
                  ))}
              </select>
              <input
                className="input"
                placeholder="关系备注（可选）"
                value={relNote}
                onChange={(e) => setRelNote(e.target.value)}
              />
              <button
                type="button"
                className="btn btn-sm btn-primary"
                disabled={!relSource || !relTarget || relSource === relTarget}
                onClick={() => {
                  onAddRelation({
                    type: relType,
                    source_bind_id: relSource,
                    target_bind_id: relTarget,
                    note: relNote.trim(),
                  });
                  setRelNote("");
                }}
              >
                <Plus size={12} />
                <span>添加关系</span>
              </button>
            </div>
          </details>

          <div className="panel-section-title" style={{ marginTop: 12 }}>
            <span>已有关系 ({document?.relations.length ?? 0})</span>
          </div>
          {(document?.relations ?? []).length === 0 ? (
            <div style={{ fontSize: 12, color: "var(--text-muted)", padding: "6px 0 12px" }}>
              暂无关系
            </div>
          ) : (
            (document?.relations ?? []).map((rel) => {
              const srcReg = allRegions.find((r) => r.bind_id === rel.source_bind_id);
              const dstReg = allRegions.find((r) => r.bind_id === rel.target_bind_id);
              return (
                <div key={rel.relation_id} className="card-box" style={{ padding: "7px 9px" }}>
                  <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}>
                    <span className="badge badge-accent">{relLabel(rel.type)}</span>
                    <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
                      {rel.cross_page && <span className="badge badge-warning">跨页</span>}
                      <button
                        type="button"
                        className="btn btn-icon-sm btn-ghost"
                        onClick={() => onDeleteRelation(rel.relation_id)}
                        title="删除关系"
                      >
                        <Trash2 size={11} color="var(--danger)" />
                      </button>
                    </div>
                  </div>
                  <div style={{ fontSize: 12, marginTop: 5, display: "flex", alignItems: "center", gap: 5, flexWrap: "wrap" }}>
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() => srcReg && onJumpToPageRegion(srcReg.page_index, srcReg.region_id)}
                    >
                      {srcReg ? `P${srcReg.page_index + 1} ${srcReg.q_label}` : rel.source_bind_id}
                    </button>
                    <span>→</span>
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() => dstReg && onJumpToPageRegion(dstReg.page_index, dstReg.region_id)}
                    >
                      {dstReg ? `P${dstReg.page_index + 1} ${dstReg.q_label}` : rel.target_bind_id}
                    </button>
                  </div>
                  {rel.note && (
                    <div style={{ fontSize: 11, color: "var(--text-muted)", marginTop: 4 }}>{rel.note}</div>
                  )}
                </div>
              );
            })
          )}

          <div className="panel-section-title" style={{ marginTop: 12 }}>
            <span>整套大题实体树 ({groupedEntities.length})</span>
          </div>
          {groupedEntities.map((ent) => {
            const pageList = Array.from(ent.pages).sort((a, b) => a - b);
            return (
              <div key={ent.root} className="card-box" style={{ padding: "7px 9px" }}>
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                    <span style={{ width: 9, height: 9, borderRadius: "50%", background: ent.color }} />
                    <strong>{ent.label}</strong>
                  </div>
                  <span className="badge mono">
                    {pageList.length > 1
                      ? `跨页 P${pageList[0] + 1}→P${pageList[pageList.length - 1] + 1}`
                      : `P${pageList[0] + 1}`}
                  </span>
                </div>
                <div style={{ display: "flex", flexWrap: "wrap", gap: 4, marginTop: 6 }}>
                  {ent.regions.map((r) => (
                    <button
                      key={r.region_id}
                      type="button"
                      className="btn btn-sm"
                      onClick={() => onJumpToPageRegion(r.page_index, r.region_id)}
                    >
                      P{r.page_index + 1} · {r.q_label} ({catLabel(r.category)})
                    </button>
                  ))}
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* TAB 3: Full Exam-Set Structural + Pixel Audit Validation */}
      {tab === "validate" && (
        <div className="panel-scroll">
          <div className="card-box" style={{ background: "var(--bg-subtle)" }}>
            <label className="check-row" style={{ marginBottom: 8 }}>
              <input
                type="checkbox"
                checked={pixelAudit}
                onChange={(e) => setPixelAudit(e.target.checked)}
              />
              <span>启用像素级漏框 / 过度留白 / 边缘裁切审计</span>
            </label>
            <button
              type="button"
              className="btn btn-primary"
              style={{ width: "100%" }}
              disabled={validating || !document}
              onClick={() => onRunValidate(pixelAudit)}
            >
              <ShieldCheck size={14} />
              <span>{validating ? "正在校验与像素审计…" : "运行整套结构 + 像素校验"}</span>
            </button>
          </div>

          {validation && (
            <>
              <div className="kpi-strip">
                <div className="kpi-cell">
                  <div className="kpi-value" style={{ color: validation.error_count ? "var(--danger)" : "var(--success)" }}>
                    {validation.error_count}
                  </div>
                  <div className="kpi-label">错误</div>
                </div>
                <div className="kpi-cell">
                  <div className="kpi-value" style={{ color: validation.warning_count ? "var(--warning)" : "var(--text)" }}>
                    {validation.warning_count}
                  </div>
                  <div className="kpi-label">警告/漏框</div>
                </div>
                <div className="kpi-cell">
                  <div className="kpi-value">{validation.total_entities}</div>
                  <div className="kpi-label">实体数</div>
                </div>
                <div className="kpi-cell">
                  <div className="kpi-value">{validation.total_pages}</div>
                  <div className="kpi-label">总页数</div>
                </div>
                <div className="kpi-cell">
                  <div className="kpi-value">{validation.cross_page_entities}</div>
                  <div className="kpi-label">跨页题</div>
                </div>
                <div className="kpi-cell">
                  <div className="kpi-value">{validation.incomplete_entities}</div>
                  <div className="kpi-label">残缺题</div>
                </div>
              </div>

              {validation.issues.length === 0 ? (
                <div className="empty-state">
                  <CheckCircle2 size={26} color="var(--success)" />
                  <div style={{ fontWeight: 600, color: "var(--success)" }}>整套试卷全部校验通过</div>
                  <div style={{ fontSize: 12 }}>未发现结构冲突、跨页错误或像素漏框</div>
                </div>
              ) : (
                validation.issues.map((issue: QuestionDetValidationIssue, idx: number) => (
                  <div
                    key={`${issue.code}-${idx}`}
                    className="card-box"
                    style={{
                      cursor: issue.page_index != null ? "pointer" : "default",
                      borderColor: issue.severity === "error" ? "#fca5a5" : "#fde68a",
                      background: issue.severity === "error" ? "var(--danger-soft)" : "var(--warning-soft)",
                    }}
                    onClick={() => {
                      if (issue.page_index != null) {
                        onJumpToPageRegion(issue.page_index, issue.region_id ?? null, issue.bbox_norm ?? null);
                      }
                    }}
                  >
                    <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}>
                      <div style={{ display: "flex", alignItems: "center", gap: 5, fontWeight: 600, fontSize: 12 }}>
                        {issue.severity === "error" ? (
                          <AlertCircle size={13} color="var(--danger)" />
                        ) : (
                          <AlertTriangle size={13} color="var(--warning)" />
                        )}
                        <span className="mono">{issue.code}</span>
                      </div>
                      {issue.page_index != null && (
                        <span className="badge mono">跳至 P{issue.page_index + 1}</span>
                      )}
                    </div>
                    <div style={{ fontSize: 12, marginTop: 4, color: "var(--text)" }}>
                      {issue.message}
                    </div>
                  </div>
                ))
              )}
            </>
          )}
        </div>
      )}
    </aside>
  );
}
