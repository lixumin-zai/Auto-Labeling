#!/usr/bin/env python3
"""Independent Auto-Evaluation Harness & CLI (Phase 4).

Runs Stage 0-6 read-only evaluation for Grounding ($auto-label) and Question-Det ($question-det):
- Always runs L1 deterministic/pixel/topology probes + optional GT benchmark + high-SNR visual evidence rendering.
- Optionally runs an independent multimodal VLM Blind Auditor (EVAL_JUDGE_MODEL / REFDET_VERIFIER_MODEL / REFDET_MODEL)
  against the generated Residual Map, Spotlight Contact Sheets, Relation Maps, and Cross-Page Strips to produce
  structured L2 verdicts and missed-finding (FN) detections with full CNY cost accounting.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal

import httpx
from pydantic import BaseModel, Field

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from eval_engine import (  # noqa: E402
    EvalReport,
    build_eval_report,
    evaluate_grounding_against_gt,
    evaluate_qdet_against_gt,
    export_eval_bundle,
    load_eval_target,
    run_grounding_probes,
    run_qdet_probes,
    synthesize_scores,
)
from eval_engine import visuals as eval_visuals  # noqa: E402
from eval_engine.schemas import (  # noqa: E402
    EvalMode,
    EvalProfile,
    EvidenceRecord,
    ItemVerdict,
    MissedFinding,
)
from eval_engine.taxonomy import EvalTask, TAXONOMY_BY_CODE  # noqa: E402
from refdet import (  # noqa: E402
    RefDetAgent,
    _extract_json_payload,
    aggregate_cost_summary,
    compute_token_usage,
    resolve_pricing_for_model,
)

DEFAULT_EVAL_MODEL = "doubao-seed-2-1-pro-260915"

EventCallback = Callable[[dict[str, Any]], Awaitable[None]] | None


class AutoEvalConfig(BaseModel):
    task: EvalTask | Literal["auto"] = "auto"
    profile: EvalProfile = "strict"
    enable_vlm: bool = False
    base_url: str | None = None
    api_key: str | None = None
    judge_model: str | None = None
    max_vlm_batches: int = Field(default=4, ge=1, le=12)
    max_cost_cny: float = Field(default=2.0, ge=0.05, le=50.0)
    generate_evidence: bool = True
    export_html: bool = True


def _file_to_data_url(path: Path) -> str:
    raw = path.read_bytes()
    return "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")


def _get_eval_storage_root() -> Path:
    env_dir = os.getenv("GROUNDING_EVAL_DIR", "").strip()
    if env_dir:
        p = Path(env_dir)
    else:
        from core.storage import get_db_path

        p = get_db_path().parent / "eval_runs"
    p.mkdir(parents=True, exist_ok=True)
    return p


class AutoEvalHarness:
    """Orchestrates full Stage 0-6 independent read-only evaluation (deterministic + optional blind VLM judge)."""

    async def arun(
        self,
        target: str | Path | dict[str, Any],
        *,
        config: AutoEvalConfig | None = None,
        gt: str | Path | dict[str, Any] | None = None,
        output_dir: str | Path | None = None,
        on_event: EventCallback = None,
    ) -> tuple[EvalReport, dict[str, str], float]:
        cfg = config or AutoEvalConfig()

        async def emit(ev: dict[str, Any]) -> None:
            if on_event is not None:
                await on_event(ev)

        await emit({"type": "stage", "stage": "ingest", "progress": 0.08, "message": "Stage 0: 只读摄取待评产物并建立盲审隔离区"})
        loaded = load_eval_target(target, task=cfg.task)
        gt_loaded = load_eval_target(gt, task=loaded.task) if gt is not None else None
        eval_mode: EvalMode = "reference_based" if gt_loaded is not None else "reference_free"

        eval_id = f"eval_{loaded.task}_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        run_dir = Path(output_dir).expanduser().resolve() if output_dir else (_get_eval_storage_root() / eval_id)
        ev_dir = run_dir / "evidence"
        ev_dir.mkdir(parents=True, exist_ok=True)

        await emit({"type": "stage", "stage": "l1_probes", "progress": 0.24, "message": f"Stage 1: 运行 {loaded.task} L1 多层级客观探针与像素审计"})
        if loaded.task == "grounding":
            probe = run_grounding_probes(loaded)
            gt_bench = evaluate_grounding_against_gt(loaded, gt_loaded) if gt_loaded is not None else None
        else:
            probe = run_qdet_probes(loaded)
            gt_bench = evaluate_qdet_against_gt(loaded, gt_loaded) if gt_loaded is not None else None

        evidence_records: list[EvidenceRecord] = []
        if cfg.generate_evidence:
            await emit({"type": "stage", "stage": "evidence", "progress": 0.45, "message": "Stage 2: 按风险队列合成高信噪比视觉取证图"})
            evidence_records = self._generate_evidence_suite(loaded, gt_loaded, probe, ev_dir, run_dir)

        verdicts: list[ItemVerdict] = []
        missed_findings: list[MissedFinding] = []
        total_cost_cny = 0.0
        vlm_model_used: str | None = None
        vlm_summary = ""

        if cfg.enable_vlm and evidence_records:
            await emit({"type": "stage", "stage": "vlm_blind_audit", "progress": 0.62, "message": "Stage 3: 独立高阶多模态裁判盲审取证图（屏蔽原标注自评）"})
            verdicts, missed_findings, total_cost_cny, vlm_model_used, vlm_summary = await self._run_vlm_blind_audit(
                loaded, probe, evidence_records, cfg, emit
            )

        await emit({"type": "stage", "stage": "scoring", "progress": 0.84, "message": "Stage 4-5: 解盲自检校准、多层级量化合成与根因诊断"})
        overall, dims, all_defects, calibration = synthesize_scores(
            loaded,
            probe.hierarchical,
            probe.defects,
            probe.l1_dimension_scores,
            verdicts,
            missed_findings,
            eval_mode=eval_mode,
            gt_benchmark=gt_bench,
        )

        report = build_eval_report(
            eval_id=eval_id,
            target=loaded,
            eval_mode=eval_mode,
            profile=cfg.profile,
            evaluator={
                "actor": "auto_eval_vlm_harness" if cfg.enable_vlm else "auto_eval_deterministic_harness",
                "engine_version": "0.8.0",
                "vlm_enabled": cfg.enable_vlm,
                "judge_model": vlm_model_used,
                "eval_cost_cny": round(total_cost_cny, 6) if cfg.enable_vlm else 0.0,
            },
            overall=overall,
            dimensions=dims,
            hierarchical=probe.hierarchical,
            defects=all_defects,
            missed_findings=missed_findings,
            verdicts=verdicts,
            evidence=evidence_records,
            calibration=calibration,
            gt_benchmark=gt_bench,
            executive_summary=vlm_summary,
        )

        await emit({"type": "stage", "stage": "export", "progress": 0.95, "message": "Stage 6: 导出多形态评估报告、HTML 看板与 fix_plan.json"})
        outputs = export_eval_bundle(report, run_dir / "report", include_html=cfg.export_html)
        outputs["evidence_dir"] = str(ev_dir)
        outputs["run_dir"] = str(run_dir)
        await emit({"type": "done", "progress": 1.0, "eval_id": eval_id, "score": report.overall.score, "grade": report.overall.grade})
        return report, outputs, total_cost_cny

    def _generate_evidence_suite(
        self,
        loaded: Any,
        gt_loaded: Any | None,
        probe: Any,
        ev_dir: Path,
        run_dir: Path,
    ) -> list[EvidenceRecord]:
        records: list[EvidenceRecord] = []

        def _add(kind: str, title: str, path: Path, item_ids: list[str] | None = None, page_index: int | None = None, image_id: str | None = None, meta: dict[str, Any] | None = None) -> None:
            eid = f"ev_{len(records) + 1:03d}"
            try:
                rel = str(path.relative_to(run_dir))
            except ValueError:
                rel = str(path)
            records.append(
                EvidenceRecord(
                    evidence_id=eid,
                    kind=kind,  # type: ignore[arg-type]
                    title=title,
                    rel_path=rel,
                    abs_path=str(path),
                    item_ids=list(item_ids or []),
                    page_index=page_index,
                    image_id=image_id,
                    viewed=False,
                    meta=meta or {},
                )
            )

        if loaded.task == "grounding":
            for im in loaded.grounding_images[:3]:
                if im.open_pil() is None:
                    continue
                rp = ev_dir / f"residual_{im.image_id[:10]}.jpg"
                try:
                    m = eval_visuals.render_residual_map(loaded, rp, image_id=im.image_id)
                    _add("residual_map", f"残余漏检排查图: {im.file_name}", rp, [f"residual::{im.image_id}"], image_id=im.image_id, meta=m)
                except Exception:
                    pass
                rel_p = ev_dir / f"relation_{im.image_id[:10]}.jpg"
                try:
                    m = eval_visuals.render_relation_audit(loaded, rel_p, focus="all", image_id=im.image_id)
                    _add("relation_audit", f"指代类别与嵌套层级专审图: {im.file_name}", rel_p, image_id=im.image_id, meta=m)
                except Exception:
                    pass
                if gt_loaded is not None:
                    gp = ev_dir / f"gt_diff_{im.image_id[:10]}.jpg"
                    try:
                        m = eval_visuals.render_gt_diff(loaded, gt_loaded, gp, image_id=im.image_id)
                        _add("gt_diff", f"GT 像素差分图: {im.file_name}", gp, image_id=im.image_id, meta=m)
                    except Exception:
                        pass
            # Top-12 risk queries into 2 spotlight contact sheets (6 per sheet)
            q_risk = [r.item_id for r in probe.risk_queue if r.scope_level == "query"][:12]
            for batch_i in range(0, len(q_risk), 6):
                chunk = q_risk[batch_i : batch_i + 6]
                sp = ev_dir / f"spotlight_{batch_i // 6 + 1:02d}.jpg"
                try:
                    m = eval_visuals.render_item_spotlight(loaded, chunk, sp, mode="side_by_side", max_per_sheet=6)
                    _add("spotlight_sheet", f"高风险 Query 隔离特写 #{batch_i // 6 + 1}", sp, chunk, meta=m)
                except Exception:
                    pass
        else:
            doc = loaded.qdet_doc
            if doc is None:
                return records
            for p in doc.pages[:6]:
                rp = ev_dir / f"residual_p{p.page_index}.jpg"
                sus = [d.bbox_norm for d in probe.defects if d.legacy_code == "UNCOVERED_INK_BLOCK" and d.page_index == p.page_index and d.bbox_norm]
                try:
                    m = eval_visuals.render_residual_map(loaded, rp, page_index=p.page_index, suspect_bboxes=sus)
                    _add("residual_map", f"残余漏框排查图: Page {p.page_index}", rp, [f"residual::page_{p.page_index}"], page_index=p.page_index, meta=m)
                except Exception:
                    pass
                rel_p = ev_dir / f"relation_p{p.page_index}.jpg"
                try:
                    m = eval_visuals.render_relation_audit(loaded, rel_p, focus="all", page_index=p.page_index)
                    _add("relation_audit", f"细粒度关系拓扑专审图: Page {p.page_index}", rel_p, page_index=p.page_index, meta=m)
                except Exception:
                    pass
                if gt_loaded is not None and p.page_index < len(gt_loaded.qdet_doc.pages):
                    gp = ev_dir / f"gt_diff_p{p.page_index}.jpg"
                    try:
                        m = eval_visuals.render_gt_diff(loaded, gt_loaded, gp, page_index=p.page_index)
                        _add("gt_diff", f"GT 像素差分图: Page {p.page_index}", gp, page_index=p.page_index, meta=m)
                    except Exception:
                        pass
            for pi in range(len(doc.pages) - 1):
                cp = ev_dir / f"cross_page_{pi}_{pi + 1}.jpg"
                try:
                    m = eval_visuals.render_cross_page_audit(loaded, pi, pi + 1, cp)
                    _add("cross_page_strip", f"跨页边界审计条: Page {pi} ↔ Page {pi + 1}", cp, [f"boundary::p{pi}_p{pi + 1}"], page_index=pi, meta=m)
                except Exception:
                    pass
            r_risk = [r.item_id for r in probe.risk_queue if r.scope_level == "region"][:12]
            for batch_i in range(0, len(r_risk), 6):
                chunk = r_risk[batch_i : batch_i + 6]
                sp = ev_dir / f"spotlight_{batch_i // 6 + 1:02d}.jpg"
                try:
                    m = eval_visuals.render_item_spotlight(loaded, chunk, sp, mode="side_by_side", max_per_sheet=6)
                    _add("spotlight_sheet", f"高风险题框隔离特写 #{batch_i // 6 + 1}", sp, chunk, meta=m)
                except Exception:
                    pass
        return records

    async def _run_vlm_blind_audit(
        self,
        loaded: Any,
        probe: Any,
        evidence_records: list[EvidenceRecord],
        cfg: AutoEvalConfig,
        emit: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> tuple[list[ItemVerdict], list[MissedFinding], float, str | None, str]:
        base_url = (cfg.base_url or os.getenv("EVAL_BASE_URL") or os.getenv("REFDET_BASE_URL") or "").strip()
        api_key = (cfg.api_key or os.getenv("EVAL_API_KEY") or os.getenv("REFDET_API_KEY") or "").strip()
        model = (
            cfg.judge_model
            or os.getenv("EVAL_JUDGE_MODEL")
            or (os.getenv("QDET_VERIFIER_MODEL") if loaded.task == "question-det" else os.getenv("REFDET_VERIFIER_MODEL"))
            or os.getenv("REFDET_MODEL")
            or DEFAULT_EVAL_MODEL
        ).strip()
        if not base_url:
            await emit({"type": "warning", "message": "未配置 EVAL_BASE_URL / REFDET_BASE_URL，跳过独立 VLM 视觉盲审，保留 L1 客观评估结果"})
            return [], [], 0.0, None, ""

        agent = RefDetAgent(base_url=base_url, api_key=api_key, model=model)
        pricing = resolve_pricing_for_model(model)
        usage_calls = []
        verdicts: list[ItemVerdict] = []
        missed: list[MissedFinding] = []
        summaries: list[str] = []
        total_cost = 0.0

        valid_codes = sorted(c for c, s in TAXONOMY_BY_CODE.items() if s.task == loaded.task)
        sys_prompt = (
            f"你是 Grounding Studio 独立多模态标注质检专家（任务：{loaded.task}，严格盲审模式）。\n"
            f"请仔细检查给出的高信噪比取证图（残余漏检图、左右原图/叠层隔离特写卡、关系图、跨页条），"
            f"严格排查漏检、误框、切字、留白、边界漂移、类别混绑、关系错误与缺页误连。\n"
            f"合法缺陷编码仅限：{', '.join(valid_codes)}\n"
            f"仅输出严格合法 JSON：\n"
            f'{{"summary": "中文结论", "verdicts": [{{"item_id": "...", "scope_level": "query|region|page|image|boundary", '
            f'"status": "pass|minor_issue|major_issue|critical_fail", "scores": {{"dim_key": 0..5}}, '
            f'"defects": [{{"code": "...", "severity": "S0|S1|S2|S3", "detail": "..."}}], "note": "..."}}], '
            f'"missed_findings": [{{"expected_category": "...", "page_index": 0, "bbox_norm": [x1,y1,x2,y2], '
            f'"description": "...", "severity": "S0|S1|S2", "defect_code": "..."}}]}}'
        )

        # Group evidence into at most cfg.max_vlm_batches calls (3 images per call)
        batch_size = 3
        batches = [evidence_records[i : i + batch_size] for i in range(0, len(evidence_records), batch_size)][: cfg.max_vlm_batches]

        async with httpx.AsyncClient(timeout=agent.timeout) as client:
            for bi, ev_batch in enumerate(batches):
                if total_cost >= cfg.max_cost_cny:
                    await emit({"type": "warning", "message": f"评估预算触顶 (¥{total_cost:.3f} ≥ ¥{cfg.max_cost_cny:.2f})，停止后续视觉批次"})
                    break
                ev_desc = "\n".join(
                    f"- 图{i + 1} [{ev.evidence_id}/{ev.kind}]: {ev.title} (覆盖项: {ev.item_ids})"
                    for i, ev in enumerate(ev_batch)
                )
                content: list[dict[str, Any]] = [
                    {"type": "text", "text": f"请逐图独立审查以下取证图并输出 JSON（第 {bi + 1}/{len(batches)} 批）：\n{ev_desc}"}
                ]
                batch_ev_ids = []
                for ev in ev_batch:
                    p = Path(ev.abs_path)
                    if p.is_file():
                        content.append({"type": "image_url", "image_url": {"url": _file_to_data_url(p)}})
                        batch_ev_ids.append(ev.evidence_id)
                if not batch_ev_ids:
                    continue
                try:
                    resp = await client.post(
                        agent._endpoint(),
                        json={
                            "model": agent.model,
                            "temperature": 0.05,
                            "messages": [
                                {"role": "system", "content": sys_prompt},
                                {"role": "user", "content": content},
                            ],
                        },
                        headers=agent._headers(),
                    )
                    agent._raise_for_status(resp)
                    body = resp.json()
                    raw_txt = agent._extract_message_content(body)
                    u = compute_token_usage(body.get("usage"), pricing, stage=f"盲审批次#{bi + 1}", model=str(body.get("model") or model))
                    usage_calls.append(u)
                    total_cost += float(u.total_cost)
                    parsed = _extract_json_payload(raw_txt)
                    for ev in ev_batch:
                        ev.viewed = True
                    if parsed.get("summary"):
                        summaries.append(str(parsed["summary"]).strip())
                    for rv in parsed.get("verdicts") or []:
                        if not isinstance(rv, dict) or not rv.get("item_id"):
                            continue
                        clean_defs = [
                            d for d in (rv.get("defects") or []) if isinstance(d, dict) and str(d.get("code") or "") in TAXONOMY_BY_CODE
                        ]
                        verdicts.append(
                            ItemVerdict(
                                item_id=str(rv["item_id"]),
                                scope_level=str(rv.get("scope_level") or ("query" if loaded.task == "grounding" else "region")),  # type: ignore[arg-type]
                                status=str(rv.get("status") or "pass"),  # type: ignore[arg-type]
                                scores={str(k): float(v) for k, v in (rv.get("scores") or {}).items() if isinstance(v, (int, float))},
                                evidence_ids=batch_ev_ids,
                                defects=clean_defs,
                                note=str(rv.get("note") or ""),
                            )
                        )
                    for rm in parsed.get("missed_findings") or []:
                        if not isinstance(rm, dict) or not rm.get("description"):
                            continue
                        dc = str(rm.get("defect_code") or ("G-COV-01" if loaded.task == "grounding" else "Q-REC-01"))
                        if dc not in TAXONOMY_BY_CODE:
                            dc = "G-COV-01" if loaded.task == "grounding" else "Q-REC-01"
                        missed.append(
                            MissedFinding(
                                finding_id=f"miss_vlm_{len(missed) + 1:03d}",
                                task=loaded.task,
                                page_index=rm.get("page_index"),
                                image_id=rm.get("image_id"),
                                expected_category=str(rm.get("expected_category") or "unknown"),
                                bbox_norm=[float(x) for x in (rm.get("bbox_norm") or [])[:4]],
                                description=str(rm["description"]),
                                severity=str(rm.get("severity") or "S1"),  # type: ignore[arg-type]
                                defect_code=dc,
                                evidence_ids=batch_ev_ids,
                            )
                        )
                    await emit({"type": "vlm_batch_done", "batch": bi + 1, "total_batches": len(batches), "cost_cny": round(total_cost, 5)})
                except Exception as exc:
                    await emit({"type": "warning", "message": f"独立盲审第 {bi + 1} 批调用失败（已保留 L1 结果）: {exc}"})

        if usage_calls:
            agg = aggregate_cost_summary(usage_calls, pricing)
            total_cost = float(agg.total_cost)
        return verdicts, missed, total_cost, model, "；".join(summaries[:3])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Grounding Studio 独立自动评估 Harness CLI")
    parser.add_argument("target", help="待评估产物目录/ZIP/JSON（只读）")
    parser.add_argument("-o", "--output-dir", required=True, help="独立评估产物输出目录")
    parser.add_argument("--task", choices=["auto", "grounding", "question-det"], default="auto")
    parser.add_argument("--gt", default=None, help="可选：人工精标 Ground Truth")
    parser.add_argument("--profile", choices=["strict", "standard", "fast"], default="strict")
    parser.add_argument("--vlm", action="store_true", help="启用独立高阶 VLM 视觉盲审（消耗模型费用）")
    parser.add_argument("--model", default=None, help="覆写独立裁判模型")
    parser.add_argument("--max-cost", type=float, default=2.0, help="人民币成本硬上限")
    parser.add_argument("--no-html", action="store_true")
    args = parser.parse_args(argv)

    cfg = AutoEvalConfig(
        task=args.task,
        profile=args.profile,
        enable_vlm=args.vlm,
        judge_model=args.model,
        max_cost_cny=args.max_cost,
        export_html=not args.no_html,
    )
    harness = AutoEvalHarness()
    report, outputs, cost = asyncio.run(harness.arun(args.target, config=cfg, gt=args.gt, output_dir=args.output_dir))
    print(
        json.dumps(
            {
                "ok": True,
                "eval_id": report.eval_id,
                "task": report.task,
                "overall": report.overall.model_dump(),
                "hierarchical_levels": report.hierarchical_metrics.levels,
                "eval_cost_cny": round(cost, 6),
                "outputs": outputs,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
