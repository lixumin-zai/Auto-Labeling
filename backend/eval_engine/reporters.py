"""Multi-format Evaluation Reporters: JSON, Detailed Markdown, Interactive HTML Dashboard, FixPlan & CSV."""
from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from typing import Any

from .schemas import ABDiffReport, BatchEvalSummary, EvalReport


def render_markdown_report(report: EvalReport) -> str:
    o = report.overall
    t = report.target_info
    hm = report.hierarchical_metrics
    task_label = "指代与像素分割 ($auto-label)" if report.task == "grounding" else "多页试卷/教辅套卷框题 ($question-det)"
    lines: list[str] = [
        f"# 自动评估诊断报告：{t.get('name', report.eval_id)}",
        "",
        f"- **评估 ID**：`{report.eval_id}`",
        f"- **任务类型**：{task_label}",
        f"- **评估模式**：`{report.eval_mode}`（档位：`{report.profile}`）",
        f"- **评估时间**：{report.evaluated_at}",
        f"- **待评源路径**：`{t.get('source_path', '')}`（形态：`{t.get('source_type', '')}`）",
        f"- **视觉审查覆盖**：{t.get('items_visually_audited', 0)} / {t.get('items_total', 0)} ({t.get('visual_coverage_rate', 0):.0%})",
        f"- **评估层级**：`{' → '.join(hm.levels)}`",
        "",
        "---",
        "",
        "## 1. 综合结论与质量门禁",
        "",
        f"| 综合得分 | 加权基础分 | 严重度扣分 | 评级 | 门禁决策 | S0 否决 | S0 / S1 / S2 / S3 |",
        f"| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| **{o.score}** / 100 | {o.raw_weighted_score} | -{o.severity_penalty} | **{o.grade}** | **{o.gate_decision}** | {'是' if o.veto_triggered else '否'} | {o.severity_counts['S0']} / {o.severity_counts['S1']} / {o.severity_counts['S2']} / {o.severity_counts['S3']} |",
        "",
        f"> **综述**：{report.executive_summary}",
        "",
    ]
    if o.veto_reasons:
        lines.append("### 触发 S0 硬红线否决原因")
        for vr in o.veto_reasons:
            lines.append(f"- {vr}")
        lines.append("")

    # 2. 6-Dimension breakdown
    lines.extend(
        [
            "## 2. 六大维度量化得分",
            "",
            "| 维度 | 权重 | 综合分 | L1 客观分 | L2 视觉分 | GT 基准分 | 关联缺陷数 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for d in report.dimensions:
        l2_s = f"{d.l2_score:.1f}" if d.l2_score is not None else "—"
        gt_s = f"{d.gt_score:.1f}" if d.gt_score is not None else "—"
        lines.append(f"| {d.label} (`{d.key}`) | {d.weight:.0%} | **{d.score:.1f}** | {d.l1_score:.1f} | {l2_s} | {gt_s} | {d.defect_count} |")
    lines.append("")

    # 3. Hierarchical Multi-Level Metrics
    lines.append("## 3. 多层级指标明细")
    lines.append("")
    if report.task == "grounding":
        if hm.project:
            p = hm.project
            lines.extend(
                [
                    "### 3.1 项目层级（Project Level）",
                    "",
                    f"- 图像数：**{p.image_count}**（合格率 {p.pass_rate:.1%}，S0 否决图 {p.s0_veto_image_count}）",
                    f"- 图元总数：**{p.total_elements}** | Query 总数：**{p.total_queries}**",
                    f"- 得分分布：均值 **{p.mean_image_score}** / 中位数 {p.median_image_score} / 最低 {p.min_image_score} / P10 长尾 {p.p10_image_score}",
                    "",
                ]
            )
        lines.extend(
            [
                "### 3.2 单图层级（Image Level）",
                "",
                "| 图像 | 得分 | 等级 | 图元/Query | 结构合法率 | Mask同步 | 边缘贴合 | 细粒度深度 | 一物多表复用 | 克隆率 | 词汇多样性 | 漏检数 |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for im in hm.images:
            ms = f"{im.mask_artifact_sync_rate:.0%}" if im.mask_artifact_sync_rate is not None else "—"
            ea = f"{im.avg_boundary_gradient_align:.2f}" if im.avg_boundary_gradient_align is not None else "—"
            lines.append(
                f"| {im.file_name} | **{im.image_score}** | {im.grade} | {im.element_count}/{im.query_count} | {im.schema_validity_rate:.0%} | {ms} | {ea} | {im.fine_grained_depth_ratio:.0%} | {im.multi_expr_reuse_index:.2f} | {im.duplicate_element_clone_rate:.0%} | {im.expression_lexical_diversity:.2f} | {im.missed_findings_count} |"
            )
        lines.append("")
        flagged_qs = sorted([q for q in hm.queries if q.l1_issue_codes or q.query_score < 90], key=lambda x: x.query_score)[:20]
        if flagged_qs:
            lines.extend(
                [
                    "### 3.3 重点低分 Query / 对象层级（Top-20）",
                    "",
                    "| Query ID | 类别 | 表述 | 得分 | 最高严重度 | 问题编码 |",
                    "| :--- | :--- | :--- | :---: | :---: | :--- |",
                ]
            )
            for q in flagged_qs:
                lines.append(f"| `{q.query_id}` | {q.category} | {q.query_text[:34]} | {q.query_score} | {q.severity_max or '—'} | `{', '.join(q.l1_issue_codes)}` |")
            lines.append("")
    else:
        if hm.exam_set:
            es = hm.exam_set
            lines.extend(
                [
                    "### 3.1 整套试卷层级（Exam Set Level）",
                    "",
                    f"- 页数：**{es.page_count}** | 区域数：**{es.total_regions}** | 逻辑题实体：**{es.total_entities}** | 关系边：**{es.total_relations}** | Macro 框：**{es.macro_box_count}**",
                    f"- 跨页实体：**{es.cross_page_entities}** | 残缺实体：**{es.incomplete_entities}**",
                    f"- **缺页防误连安全率**：`{es.cross_page_gap_safety_rate:.0%}` | 跨页边界处置率：`{es.cross_page_boundary_resolution_rate:.0%}` | 残缺元数据完备率：`{es.completeness_metadata_integrity:.0%}` | Macro 洁净率：`{es.macro_clean_merge_integrity:.0%}`",
                    f"- 页得分统计：均值 **{es.page_score_mean}** / 短板最低页 **{es.page_score_min}** / P10 {es.page_score_p10}",
                    "",
                ]
            )
        lines.extend(
            [
                "### 3.2 单页层级（Page Level）",
                "",
                "| 页序 | 图像名 | 印页 | 版面 | 区域数 | 单页分 | 等级 | 墨迹覆盖 | 未框墨迹块 | 切字率 | 留白率 | 白名单入侵 | 序单调τ | 漏检 |",
                "| :---: | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for pm in hm.pages:
            ink_r = f"{pm.page_ink_recall_ratio:.0%}" if pm.page_ink_recall_ratio is not None else "—"
            tau_s = f"{pm.reading_order_monotonicity:.2f}" if pm.reading_order_monotonicity is not None else "—"
            lines.append(
                f"| P{pm.page_index} | {pm.image_name} | {pm.printed_page_no or '—'} | `{pm.layout_type}` | {pm.region_count} | **{pm.page_score}** | {pm.grade} | {ink_r} | {pm.uncovered_ink_block_count} | {pm.border_clip_incident_rate:.0%} | {pm.whitespace_bloat_rate:.0%} | {pm.whitelist_intrusion_count} | {tau_s} | {pm.missed_findings_count} |"
            )
        lines.append("")
        if hm.relations:
            rm = hm.relations
            lines.extend(
                [
                    "### 3.3 实体与关系层级（Entity & Relation Level）",
                    "",
                    f"- 关系总数：{rm.total_relations}（有效 {rm.valid_relations}，悬空 {rm.dangling_relations}）",
                    f"- 小题绑定率：{rm.sub_question_linkage_rate:.0%} | 手写绑定率：{rm.handwriting_linkage_rate:.0%} | 解析绑定率：{rm.solution_linkage_rate:.0%} | 图题号一致率：{rm.figure_caption_consistency_rate:.0%}"
                    + (f" | 公共材料作用域 Jaccard：{rm.shared_material_scope_coverage:.0%}" if rm.shared_material_scope_coverage is not None else ""),
                    "",
                ]
            )

    # 4. GT Benchmark if present
    if report.gt_benchmark:
        lines.append("## 4. Ground Truth 基准评测指标")
        lines.append("")
        for k, v in report.gt_benchmark.items():
            if k in ("per_query", "matched_regions", "gt_defects", "category_confusion_matrix", "by_category", "dimension_scores"):
                continue
            lines.append(f"- `{k}`: **{v}**")
        lines.append("")

    # 5. Error Taxonomy Pareto & Root Cause Analysis
    pareto = report.error_analysis.get("pareto_taxonomy") or []
    rcs = report.error_analysis.get("root_cause_breakdown") or []
    lines.append("## 5. 深度问题分析与根因归因")
    lines.append("")
    if pareto:
        lines.extend(
            [
                "### 5.1 缺陷编码帕累托排序（Pareto Top-N）",
                "",
                "| 编码 | 缺陷名称 | 次数 | S0/S1/S2/S3 | 影响权重 | 累计占比 | 示例 |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
            ]
        )
        for p in pareto[:15]:
            sample = (p["sample_messages"][0][:48] + "…") if p["sample_messages"] else ""
            lines.append(
                f"| `{p['code']}` | {p['name']} | {p['count']} | {p['s0']}/{p['s1']}/{p['s2']}/{p['s3']} | {p['weighted_impact']} | {p['cumulative_share']:.0%} | {sample} |"
            )
        lines.append("")
    else:
        lines.append("未检出任何缺陷项。\n")

    if rcs:
        lines.extend(
            [
                "### 5.2 六大工程根因归因",
                "",
                "| 根因编码 | 根因类别 | 缺陷数 (S0/S1) | 占比 | 关联编码 | 优化建议 |",
                "| :--- | :--- | :---: | :---: | :--- | :--- |",
            ]
        )
        for rc in rcs:
            lines.append(
                f"| `{rc['code']}` | {rc['label']} | {rc['count']} ({rc['s0_s1_count']}) | {rc['share']:.0%} | `{', '.join(rc['defect_codes'])}` | {rc['system_action']} |"
            )
        lines.append("")

    # 6. Self-Audit Calibration
    cal = report.self_audit_calibration
    lines.extend(
        [
            "## 6. 原标注 Agent 自检诚实度校准（解盲审计）",
            "",
            f"- 原标注含自检结论：{'是' if cal.has_original_ack else '否'} | 版本一致性：`{cal.revision_integrity_pass}` | 自检诚实度分：**{cal.calibration_score if cal.calibration_score is not None else '—'}**",
            f"- 伪确认漏网数（原宣称通过但查出 S0/S1）：**{cal.false_confidence_count}** | 内置 L1 校验器拦截率：`{f'{cal.validator_recall_rate:.0%}' if cal.validator_recall_rate is not None else '—'}`",
            "",
        ]
    )
    if cal.false_confidence_cases:
        for c in cal.false_confidence_cases[:8]:
            lines.append(f"- 漏网项：{c}")
        lines.append("")

    # 7. Fix Plan Summary
    if report.fix_plan and report.fix_plan.actions:
        lines.extend(
            [
                f"## 7. 可执行返修工单摘要（共 {report.fix_plan.total_actions} 项，详见 `fix_plan.json`）",
                "",
                "| 优先级 | 严重度 | 编码 | 建议工具 | 修复指令 |",
                "| :---: | :---: | :--- | :--- | :--- |",
            ]
        )
        for a in report.fix_plan.actions[:25]:
            lines.append(f"| {a.priority} | {a.severity} | `{a.defect_code}` | `{a.suggested_tool}` | {a.instruction[:80]} |")
        lines.append("")

    return "\n".join(lines)


def render_html_dashboard(report: EvalReport, report_dir: Path | None = None) -> str:
    """Render standalone single-file interactive HTML evaluation dashboard with multi-level tabs."""
    payload = report.model_dump()
    # Adjust evidence image paths relative to report_dir when nested inside eval_dir/report/
    if report_dir is not None:
        for ev in payload.get("evidence") or []:
            rel = str(ev.get("rel_path") or "")
            if rel and not rel.startswith("../") and not Path(rel).is_absolute():
                ev["display_src"] = f"../{rel}"
            else:
                ev["display_src"] = rel
    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    title = html.escape(f"Auto-Eval Dashboard — {report.target_info.get('name', report.eval_id)}")
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{title}</title>
<style>
:root {{
  --bg: #f1f0ec; --surface: #fffefa; --subtle: #f8f7f3; --border: #e1dfd8;
  --text: #1c1b18; --muted: #696860; --accent: #24231f; --gold: #d97706;
  --pass: #16a34a; --warn: #d97706; --danger: #dc2626; --info: #2563eb;
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; font-family: "Plus Jakarta Sans","Noto Sans SC",-apple-system,sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }}
.wrap {{ max-width: 1320px; margin: 0 auto; padding: 24px 20px 64px; }}
.top {{ display: flex; flex-wrap: wrap; gap: 16px; align-items: stretch; margin-bottom: 20px; }}
.hero {{ flex: 1 1 560px; background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 20px 24px; display: flex; justify-content: space-between; align-items: center; gap: 16px; }}
.score-ring {{ min-width: 118px; text-align: center; padding: 14px 16px; border-radius: 12px; background: var(--subtle); border: 1px solid var(--border); }}
.score-val {{ font-size: 36px; font-weight: 800; line-height: 1.05; }}
.pill {{ display: inline-flex; align-items: center; padding: 2px 10px; border-radius: 999px; font-size: 12px; font-weight: 700; }}
.pill-PASS {{ background: #dcfce7; color: #15803d; }}
.pill-CONDITIONAL_REWORK {{ background: #fef3c7; color: #b45309; }}
.pill-REWORK, .pill-REJECT {{ background: #fee2e2; color: #b91c1c; }}
.pill-S0 {{ background: #dc2626; color: #fff; }}
.pill-S1 {{ background: #ea580c; color: #fff; }}
.pill-S2 {{ background: #eab308; color: #1c1b18; }}
.pill-S3 {{ background: #e2e8f0; color: #334155; }}
.kpis {{ flex: 1 1 360px; display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; }}
.kpi {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; }}
.kpi-label {{ font-size: 12px; color: var(--muted); }}
.kpi-num {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
.tabs {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 18px 0 14px; }}
.tab {{ border: 1px solid var(--border); background: var(--surface); color: var(--text); padding: 8px 14px; border-radius: 999px; cursor: pointer; font-size: 13px; font-weight: 600; }}
.tab.active {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
.card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 18px 20px; margin-bottom: 16px; }}
.grid2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 16px; }}
.bar-row {{ margin: 10px 0; }}
.bar-meta {{ display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 4px; }}
.bar-track {{ height: 9px; background: #e8e6de; border-radius: 999px; overflow: hidden; }}
.bar-fill {{ height: 100%; border-radius: 999px; transition: width .25s ease; }}
table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }}
th {{ background: var(--subtle); font-weight: 700; color: var(--muted); position: sticky; top: 0; }}
.filters {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; align-items: center; }}
select, input[type=search] {{ padding: 6px 10px; border-radius: 8px; border: 1px solid var(--border); background: var(--surface); font-size: 13px; }}
.ev-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 14px; }}
.ev-card {{ border: 1px solid var(--border); border-radius: 10px; overflow: hidden; background: var(--subtle); cursor: pointer; }}
.ev-card img {{ width: 100%; height: 210px; object-fit: cover; display: block; background: #18181b; }}
.ev-cap {{ padding: 10px; font-size: 12px; }}
.hidden {{ display: none; }}
pre {{ background: #1c1b18; color: #f8f7f3; padding: 14px; border-radius: 10px; overflow: auto; font-size: 12px; max-height: 460px; }}
.btn {{ border: 1px solid var(--border); background: var(--accent); color: #fff; border-radius: 8px; padding: 6px 12px; cursor: pointer; font-size: 12.5px; }}
</style>
</head>
<body>
<div class="wrap">
  <div id="root"></div>
</div>
<script>
const REPORT = {safe_json};
const root = document.getElementById("root");
const o = REPORT.overall;
const hm = REPORT.hierarchical_metrics;
const sevColor = s => ({{S0:"#dc2626",S1:"#ea580c",S2:"#d97706",S3:"#64748b"}}[s] || "#64748b");
const scoreColor = sc => sc >= 85 ? "#16a34a" : sc >= 70 ? "#d97706" : "#dc2626";
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}}[c]));

function render() {{
  const vetoHtml = o.veto_triggered
    ? `<div style="margin-top:8px;padding:8px 12px;border-radius:8px;background:#fef2f2;color:#b91c1c;font-size:12.5px;"><b>触发 S0 一票否决：</b>${{esc(o.veto_reasons.join("；"))}}</div>`
    : "";
  const dimsHtml = REPORT.dimensions.map(d => `
    <div class="bar-row">
      <div class="bar-meta">
        <span><b>${{esc(d.label)}}</b> <span style="color:var(--muted)">(${{Math.round(d.weight*100)}}%)</span></span>
        <span><b>${{d.score}}</b> <span style="color:var(--muted);font-size:11.5px">L1:${{d.l1_score}}${{d.l2_score!=null?" · L2:"+d.l2_score:""}}${{d.gt_score!=null?" · GT:"+d.gt_score:""}}</span></span>
      </div>
      <div class="bar-track"><div class="bar-fill" style="width:${{Math.min(100,d.score)}}%;background:${{scoreColor(d.score)}}"></div></div>
    </div>`).join("");

  const paretoRows = (REPORT.error_analysis.pareto_taxonomy || []).map(p => `
    <tr><td><code>${{esc(p.code)}}</code></td><td>${{esc(p.name)}}</td><td>${{p.count}}</td><td>${{p.s0}}/${{p.s1}}/${{p.s2}}/${{p.s3}}</td><td>${{Math.round(p.share*100)}}%</td><td>${{Math.round(p.cumulative_share*100)}}%</td></tr>
  `).join("") || `<tr><td colspan="6" style="color:var(--muted)">无缺陷记录</td></tr>`;

  const rcRows = (REPORT.error_analysis.root_cause_breakdown || []).map(r => `
    <tr><td><code>${{esc(r.code)}}</code></td><td><b>${{esc(r.label)}}</b></td><td>${{r.count}} (S0/S1: ${{r.s0_s1_count}})</td><td>${{esc(r.system_action)}}</td></tr>
  `).join("") || `<tr><td colspan="4" style="color:var(--muted)">无根因告警</td></tr>`;

  // Hierarchical level tables
  let hierHtml = "";
  if (REPORT.task === "grounding") {{
    const imRows = (hm.images || []).map(im => `
      <tr><td>${{esc(im.file_name)}}</td><td style="color:${{scoreColor(im.image_score)}}"><b>${{im.image_score}}</b> (${{im.grade}})</td><td>${{im.element_count}} / ${{im.query_count}}</td><td>${{Math.round(im.schema_validity_rate*100)}}%</td><td>${{im.avg_boundary_gradient_align ?? "—"}}</td><td>${{Math.round(im.fine_grained_depth_ratio*100)}}%</td><td>${{im.multi_expr_reuse_index}}</td><td>${{im.missed_findings_count}}</td></tr>`).join("");
    const qRows = (hm.queries || []).map(q => `
      <tr><td><code>${{esc(q.query_id)}}</code></td><td>${{esc(q.category)}}</td><td>${{esc(q.query_text)}}</td><td style="color:${{scoreColor(q.query_score)}}"><b>${{q.query_score}}</b></td><td>${{q.severity_max ? `<span class="pill pill-${{q.severity_max}}">${{q.severity_max}}</span>` : "PASS"}}</td><td><code>${{esc((q.l1_issue_codes||[]).join(", "))}}</code></td></tr>`).join("");
    const elRows = (hm.elements || []).map(e => `
      <tr><td>${{esc(e.name)}}</td><td><code>${{e.geometry}}</code></td><td>${{e.size_bucket}} (${{(e.area_ratio*100).toFixed(2)}}%)</td><td>${{e.is_nested_child ? "子件" : "宏观"}}</td><td>${{e.boundary_gradient_align ?? "—"}}</td><td>${{e.expression_count}}</td><td style="color:${{scoreColor(e.object_score)}}"><b>${{e.object_score}}</b></td></tr>`).join("");
    hierHtml = `
      <div class="card"><h3>L2 单图层级指标 (Image Level)</h3><table><thead><tr><th>图像</th><th>得分/等级</th><th>图元/Query</th><th>结构合法</th><th>边缘贴合</th><th>细粒度深度</th><th>一物多表</th><th>漏检</th></tr></thead><tbody>${{imRows}}</tbody></table></div>
      <div class="card"><h3>L1 Query 层级指标 (Query Level)</h3><table><thead><tr><th>ID</th><th>类别</th><th>表述</th><th>得分</th><th>状态</th><th>问题编码</th></tr></thead><tbody>${{qRows}}</tbody></table></div>
      <div class="card"><h3>L1 对象/图元层级指标 (Object Level)</h3><table><thead><tr><th>图元名</th><th>几何</th><th>尺度占比</th><th>层级</th><th>边缘贴合</th><th>复用数</th><th>对象分</th></tr></thead><tbody>${{elRows}}</tbody></table></div>`;
  }} else {{
    const pRows = (hm.pages || []).map(p => `
      <tr><td>P${{p.page_index}}</td><td>${{esc(p.image_name)}}</td><td>${{esc(p.printed_page_no ?? "—")}}</td><td><code>${{p.layout_type}}</code></td><td>${{p.region_count}}</td><td style="color:${{scoreColor(p.page_score)}}"><b>${{p.page_score}}</b> (${{p.grade}})</td><td>${{p.page_ink_recall_ratio!=null?Math.round(p.page_ink_recall_ratio*100)+"%":"—"}}</td><td>${{p.uncovered_ink_block_count}}</td><td>${{Math.round(p.border_clip_incident_rate*100)}}%</td><td>${{p.whitelist_intrusion_count}}</td></tr>`).join("");
    const eRows = (hm.entities || []).map(e => `
      <tr><td><b>${{esc(e.q_label)}}</b></td><td><code>${{e.entity_kind}}</code></td><td>${{esc(e.printed_no ?? "—")}}</td><td>${{e.page_indices.join(",")}}${{e.is_cross_page?" (跨页)":""}}</td><td>${{e.fragment_count}}</td><td>${{e.completeness}}</td><td style="color:${{scoreColor(e.entity_score)}}"><b>${{e.entity_score}}</b></td></tr>`).join("");
    const rRows = (hm.regions || []).map(r => `
      <tr><td>P${{r.page_index}} <code>${{esc(r.region_id)}}</code></td><td>${{esc(r.q_label)}}</td><td><code>${{r.category}}</code></td><td>${{r.is_non_rect_polygon?"多边形":"矩形"}} (${{r.vertex_count}}点)</td><td>${{r.border_clip_sides.join("/")||"—"}}</td><td>${{r.whitespace_tail_ratio!=null?Math.round(r.whitespace_tail_ratio*100)+"%":"—"}}</td><td style="color:${{scoreColor(r.region_score)}}"><b>${{r.region_score}}</b></td></tr>`).join("");
    hierHtml = `
      <div class="card"><h3>L3 单页层级指标 (Page Level)</h3><table><thead><tr><th>页</th><th>图像</th><th>印页</th><th>版面</th><th>区域数</th><th>单页分</th><th>墨迹覆盖</th><th>未框块</th><th>切字率</th><th>白名单误框</th></tr></thead><tbody>${{pRows}}</tbody></table></div>
      <div class="card"><h3>L2 逻辑题实体层级指标 (Entity Level)</h3><table><thead><tr><th>标签</th><th>实体类型</th><th>印号</th><th>页码</th><th>碎片</th><th>完整性</th><th>实体分</th></tr></thead><tbody>${{eRows}}</tbody></table></div>
      <div class="card"><h3>L1 区域/对象层级指标 (Region Level)</h3><table><thead><tr><th>区域</th><th>标签</th><th>类别</th><th>形状</th><th>切边</th><th>尾部留白</th><th>区域分</th></tr></thead><tbody>${{rRows}}</tbody></table></div>`;
  }}

  const evHtml = (REPORT.evidence || []).map(ev => `
    <div class="ev-card" onclick="window.open('${{esc(ev.display_src || ev.rel_path)}}','_blank')">
      <img src="${{esc(ev.display_src || ev.rel_path)}}" alt="${{esc(ev.title)}}" />
      <div class="ev-cap"><b>${{esc(ev.title)}}</b><div style="color:var(--muted)"><code>${{ev.kind}}</code> · ${{ev.viewed ? "已看图确认" : "未标记看图"}}</div></div>
    </div>`).join("") || `<div style="color:var(--muted)">本次评估暂无渲染取证图。</div>`;

  const fixJson = esc(JSON.stringify(REPORT.fix_plan || {{}}, null, 2));

  root.innerHTML = `
    <div class="top">
      <div class="hero">
        <div>
          <div style="font-size:12px;color:var(--muted)">Grounding Studio · Auto-Eval (${{esc(REPORT.task)}} · ${{esc(REPORT.eval_mode)}})</div>
          <h1 style="margin:4px 0 6px;font-size:22px">${{esc(REPORT.target_info.name || REPORT.eval_id)}}</h1>
          <div style="font-size:13.5px;color:#42413b">${{esc(REPORT.executive_summary)}}</div>
          ${{vetoHtml}}
        </div>
        <div class="score-ring">
          <div class="score-val" style="color:${{scoreColor(o.score)}}">${{o.score}}</div>
          <div style="margin:6px 0 4px"><span class="pill pill-${{o.gate_decision}}">评级 ${{o.grade}} · ${{o.gate_decision}}</span></div>
          <div style="font-size:11.5px;color:var(--muted)">基础 ${{o.raw_weighted_score}} · 扣分 -${{o.severity_penalty}}</div>
        </div>
      </div>
      <div class="kpis">
        <div class="kpi"><div class="kpi-label">缺陷分布 (S0 / S1 / S2 / S3)</div><div class="kpi-num">${{o.severity_counts.S0}} / ${{o.severity_counts.S1}} / ${{o.severity_counts.S2}} / ${{o.severity_counts.S3}}</div></div>
        <div class="kpi"><div class="kpi-label">视觉核验覆盖率</div><div class="kpi-num">${{Math.round((REPORT.target_info.visual_coverage_rate||0)*100)}}%</div></div>
        <div class="kpi"><div class="kpi-label">原标注自检诚实度</div><div class="kpi-num">${{REPORT.self_audit_calibration.calibration_score ?? "—"}}</div></div>
        <div class="kpi"><div class="kpi-label">可执行返修工单项</div><div class="kpi-num">${{REPORT.fix_plan ? REPORT.fix_plan.total_actions : 0}}</div></div>
      </div>
    </div>

    <div class="tabs">
      <button class="tab active" onclick="showTab('overview', this)">总览与根因</button>
      <button class="tab" onclick="showTab('levels', this)">多层级指标 (${{hm.levels.join(' → ')}})</button>
      <button class="tab" onclick="showTab('defects', this)">缺陷清单 (${{REPORT.defects.length}})</button>
      <button class="tab" onclick="showTab('evidence', this)">视觉取证画廊 (${{(REPORT.evidence||[]).length}})</button>
      <button class="tab" onclick="showTab('fixplan', this)">返修工单 fix_plan.json</button>
    </div>

    <div id="tab-overview" class="tab-pane">
      <div class="grid2">
        <div class="card"><h3>六大维度量化得分</h3>${{dimsHtml}}</div>
        <div class="card"><h3>缺陷编码帕累托排序</h3><table><thead><tr><th>编码</th><th>名称</th><th>次数</th><th>S0/S1/S2/S3</th><th>占比</th><th>累计</th></tr></thead><tbody>${{paretoRows}}</tbody></table></div>
      </div>
      <div class="card"><h3>工程根因归因与系统优化建议</h3><table><thead><tr><th>根因</th><th>类别</th><th>影响缺陷</th><th>系统改进动作</th></tr></thead><tbody>${{rcRows}}</tbody></table></div>
    </div>

    <div id="tab-levels" class="tab-pane hidden">${{hierHtml}}</div>

    <div id="tab-defects" class="tab-pane hidden">
      <div class="card">
        <div class="filters">
          <select id="sevFilter" onchange="filterDefects()"><option value="">全部严重度</option><option value="S0">S0 致命</option><option value="S1">S1 严重</option><option value="S2">S2 中等</option><option value="S3">S3 轻微</option></select>
          <select id="srcFilter" onchange="filterDefects()"><option value="">全部来源</option><option value="l1_probe">L1 探针</option><option value="l2_visual">L2 视觉</option><option value="gt_diff">GT 差分</option><option value="process">过程契约</option></select>
          <input type="search" id="kwFilter" placeholder="搜索编码 / 项 ID / 描述…" oninput="filterDefects()" />
        </div>
        <table><thead><tr><th>严重度</th><th>编码</th><th>来源</th><th>层级/对象</th><th>根因</th><th>问题描述</th></tr></thead><tbody id="defBody"></tbody></table>
      </div>
    </div>

    <div id="tab-evidence" class="tab-pane hidden"><div class="card"><h3>高信噪比视觉取证图（点击新窗口原图查看）</h3><div class="ev-grid">${{evHtml}}</div></div></div>

    <div id="tab-fixplan" class="tab-pane hidden">
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px">
          <h3 style="margin:0">结构化返修工单 (fix_plan.json)</h3>
          <button class="btn" onclick="navigator.clipboard.writeText(JSON.stringify(REPORT.fix_plan,null,2))">复制 JSON</button>
        </div>
        <pre>${{fixJson}}</pre>
      </div>
    </div>
  `;
  filterDefects();
}}

window.showTab = function(name, btn) {{
  document.querySelectorAll(".tab-pane").forEach(el => el.classList.add("hidden"));
  document.getElementById("tab-" + name).classList.remove("hidden");
  document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
  btn.classList.add("active");
}};

window.filterDefects = function() {{
  const sev = document.getElementById("sevFilter")?.value || "";
  const src = document.getElementById("srcFilter")?.value || "";
  const kw = (document.getElementById("kwFilter")?.value || "").toLowerCase();
  const rows = (REPORT.defects || []).filter(d =>
    (!sev || d.severity === sev) && (!src || d.source === src) &&
    (!kw || (d.code + " " + (d.item_id||"") + " " + d.message).toLowerCase().includes(kw))
  ).map(d => `
    <tr>
      <td><span class="pill pill-${{d.severity}}">${{d.severity}}</span></td>
      <td><code>${{esc(d.code)}}</code></td>
      <td><code>${{esc(d.source)}}</code></td>
      <td>${{esc(d.scope_level)}} · <code>${{esc(d.item_id || d.region_id || d.query_id || "—")}}</code></td>
      <td><code>${{esc(d.root_cause)}}</code></td>
      <td>${{esc(d.message)}}</td>
    </tr>`).join("") || `<tr><td colspan="6" style="color:var(--muted)">无匹配缺陷</td></tr>`;
  const body = document.getElementById("defBody");
  if (body) body.innerHTML = rows;
}};

render();
</script>
</body>
</html>"""


def export_eval_bundle(
    report: EvalReport,
    out_dir: Path,
    *,
    include_html: bool = True,
) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, str] = {}

    json_path = out_dir / "eval_report.json"
    json_path.write_text(json.dumps(report.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
    outputs["eval_report_json"] = str(json_path)

    md_path = out_dir / "eval_report.md"
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    outputs["eval_report_md"] = str(md_path)

    if report.fix_plan is not None:
        fp_path = out_dir / "fix_plan.json"
        fp_path.write_text(json.dumps(report.fix_plan.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
        outputs["fix_plan_json"] = str(fp_path)

    if include_html:
        html_path = out_dir / "eval_dashboard.html"
        html_path.write_text(render_html_dashboard(report, report_dir=out_dir), encoding="utf-8")
        outputs["eval_dashboard_html"] = str(html_path)

    # Hierarchical CSV exports
    hm = report.hierarchical_metrics
    if report.task == "grounding":
        q_csv = out_dir / "metrics_queries.csv"
        with q_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_id", "query_id", "query_type", "category", "query_text", "target_count", "query_score", "visual_score", "severity_max", "issues"])
            for q in hm.queries:
                w.writerow([q.image_id, q.query_id, q.query_type, q.category, q.query_text, q.target_count, q.query_score, q.visual_score, q.severity_max or "", ";".join(q.l1_issue_codes)])
        outputs["metrics_queries_csv"] = str(q_csv)

        im_csv = out_dir / "metrics_images.csv"
        with im_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_id", "file_name", "elements", "queries", "image_score", "grade", "gate", "schema_valid", "edge_align", "fine_depth", "reuse_idx", "missed"])
            for im in hm.images:
                w.writerow([im.image_id, im.file_name, im.element_count, im.query_count, im.image_score, im.grade, im.gate_decision, im.schema_validity_rate, im.avg_boundary_gradient_align, im.fine_grained_depth_ratio, im.multi_expr_reuse_index, im.missed_findings_count])
        outputs["metrics_images_csv"] = str(im_csv)
    else:
        r_csv = out_dir / "metrics_regions.csv"
        with r_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["page_index", "region_id", "q_label", "bind_id", "category", "area_norm", "is_non_rect", "clip_sides", "ws_tail", "region_score", "severity_max", "issues"])
            for r in hm.regions:
                w.writerow([r.page_index, r.region_id, r.q_label, r.bind_id, r.category, r.area_norm, r.is_non_rect_polygon, "/".join(r.border_clip_sides), r.whitespace_tail_ratio, r.region_score, r.severity_max or "", ";".join(r.l1_issue_codes)])
        outputs["metrics_regions_csv"] = str(r_csv)

        p_csv = out_dir / "metrics_pages.csv"
        with p_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["page_index", "image_name", "printed_page_no", "layout_type", "regions", "page_score", "grade", "ink_recall", "uncovered_blocks", "clip_rate", "ws_rate", "whitelist_hits", "kendall_tau"])
            for p in hm.pages:
                w.writerow([p.page_index, p.image_name, p.printed_page_no or "", p.layout_type, p.region_count, p.page_score, p.grade, p.page_ink_recall_ratio, p.uncovered_ink_block_count, p.border_clip_incident_rate, p.whitespace_bloat_rate, p.whitelist_intrusion_count, p.reading_order_monotonicity])
        outputs["metrics_pages_csv"] = str(p_csv)

    return outputs


def export_ab_diff(diff: ABDiffReport, out_dir: Path) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    j_path = out_dir / "ab_diff.json"
    j_path.write_text(json.dumps(diff.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        f"# A/B 回归对比报告：{diff.label_b} vs {diff.label_a}",
        "",
        f"> **结论 ({diff.verdict})**：{diff.summary}",
        "",
        "## 维度对比",
        "",
        f"| 维度 | {diff.label_a} | {diff.label_b} | 变化 Δ |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for d in diff.dimension_deltas:
        md_lines.append(f"| {d['label']} | {d['score_a']} | {d['score_b']} | **{d['delta']:+.2f}** |")
    md_lines.append("")
    if diff.defect_code_migration:
        md_lines.extend(
            [
                "## 缺陷编码数量变化",
                "",
                f"| 编码 | 名称 | {diff.label_a} | {diff.label_b} | 变化 Δ |",
                "| :--- | :--- | :---: | :---: | :---: |",
            ]
        )
        for m in diff.defect_code_migration:
            md_lines.append(f"| `{m['code']}` | {m['name']} | {m['count_a']} | {m['count_b']} | {m['delta']:+d} |")
        md_lines.append("")
    md_path = out_dir / "ab_diff_report.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return {"ab_diff_json": str(j_path), "ab_diff_md": str(md_path)}


def export_batch_summary(summary: BatchEvalSummary, out_dir: Path) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    j_path = out_dir / "batch_summary.json"
    j_path.write_text(json.dumps(summary.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = out_dir / "batch_benchmark.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["eval_id", "name", "score", "grade", "gate_decision", "veto", "S0", "S1", "S2", "S3"])
        for u in summary.units:
            sc = u["severity_counts"]
            w.writerow([u["eval_id"], u["name"], u["score"], u["grade"], u["gate_decision"], u["veto_triggered"], sc["S0"], sc["S1"], sc["S2"], sc["S3"]])

    md_lines = [
        f"# 批次级自动评估总报告 ({summary.task})",
        "",
        f"- **单元数**：{summary.unit_count} | **总页/图数**：{summary.total_pages_or_images} | **总对象/区域数**：{summary.total_objects}",
        f"- **合格率**：**{summary.pass_rate:.1%}** ({summary.pass_count}/{summary.unit_count}) | **S0 否决单元数**：{summary.veto_count}",
        f"- **得分统计**：均值 **{summary.mean_score}** / 中位数 {summary.median_score} / 最低 {summary.min_score} / P10 {summary.p10_score}",
        f"- **等级分布**：`{summary.grade_distribution}`",
        "",
        "## 各单元明细",
        "",
        "| 名称 | 得分 | 等级 | 门禁 | S0/S1/S2/S3 |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for u in summary.units:
        sc = u["severity_counts"]
        md_lines.append(f"| {u['name']} | **{u['score']}** | {u['grade']} | {u['gate_decision']} | {sc['S0']}/{sc['S1']}/{sc['S2']}/{sc['S3']} |")
    md_path = out_dir / "batch_summary.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return {
        "batch_summary_json": str(j_path),
        "batch_summary_md": str(md_path),
        "batch_benchmark_csv": str(csv_path),
    }
