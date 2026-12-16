#!/usr/bin/env python3
"""Persistent independent Auto-Evaluation session CLI ($auto-eval) driven by the active Codex/Agent.

Strictly read-only with respect to evaluated annotation targets ($auto-label / $question-det).
Never invokes external LLMs: the active Agent directly inspects high-SNR evidence visuals,
records structured multi-level verdicts and missed findings, reviews unblinded self-audit
calibration and Pareto root-cause analysis, confirms review, and exports full diagnostic reports.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PLUGIN_VERSION = "0.8.0"
ROOT_MARKERS = ("backend/eval_engine/__init__.py", "backend/question_det.py", "backend/harness.py")
TOOLS = (
    "get_eval_brief",
    "render_residual_map",
    "render_item_spotlight",
    "render_relation_audit",
    "render_cross_page_audit",
    "inspect_eval_crop",
    "render_gt_diff",
    "run_eval_python",
    "cross_check_oracle",
    "mark_evidence_viewed",
    "record_item_verdict",
    "record_missed_findings",
    "compute_eval_summary",
    "confirm_eval_review",
    "finish",
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _emit(payload: dict[str, Any], *, code: int = 0) -> int:
    stream = sys.stdout if code == 0 else sys.stderr
    stream.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    return code


def find_project_root(explicit: str | None = None) -> Path:
    if explicit:
        root = Path(explicit).expanduser().resolve()
        if all((root / m).is_file() for m in ROOT_MARKERS):
            return root
        raise ValueError(f"Not a Grounding Studio checkout (missing eval_engine): {root}")
    env_root = os.environ.get("GROUNDING_STUDIO_ROOT", "").strip()
    if env_root:
        root = Path(env_root).expanduser().resolve()
        if all((root / m).is_file() for m in ROOT_MARKERS):
            return root
        raise ValueError(f"GROUNDING_STUDIO_ROOT is not valid: {root}")
    for start in (Path.cwd(), Path(__file__).resolve().parent):
        for candidate in (start, *start.parents):
            if all((candidate / m).is_file() for m in ROOT_MARKERS):
                return candidate
    raise ValueError("Grounding Studio checkout not found; use --project-root or GROUNDING_STUDIO_ROOT")


def maybe_reexec(args: argparse.Namespace, root: Path, argv: list[str]) -> int | None:
    if os.environ.get("GROUNDING_PLUGIN_REEXEC") == "1":
        return None
    explicit = getattr(args, "python", None)
    interpreter: Path | None = None
    if explicit:
        candidate = Path(shutil.which(explicit) or explicit).expanduser().absolute()
        if not candidate.is_file():
            raise ValueError(f"Python interpreter not found: {explicit}")
        if str(candidate) != str(Path(sys.executable).absolute()):
            interpreter = candidate
    else:
        for rel in ("backend/.venv/bin/python", "backend/.venv/Scripts/python.exe"):
            candidate = root / rel
            if candidate.is_file() and str(candidate) != str(Path(sys.executable).absolute()):
                interpreter = candidate
                break
    if interpreter:
        return subprocess.run(
            [str(interpreter), str(Path(__file__).resolve()), *argv],
            env={**os.environ, "GROUNDING_PLUGIN_REEXEC": "1", "PYTHONDONTWRITEBYTECODE": "1"},
        ).returncode
    return None


def _load_eval_backend(root: Path):
    backend_dir = str(root / "backend")
    if backend_dir not in sys.path:
        sys.path.insert(0, backend_dir)
    import eval_engine
    from eval_engine import (
        adapters,
        analyzer,
        grounding_probes,
        gt_matcher,
        qdet_probes,
        reporters,
        schemas,
        scoring,
        taxonomy,
        visuals,
    )
    from core import sandbox

    return (
        eval_engine,
        adapters,
        analyzer,
        grounding_probes,
        gt_matcher,
        qdet_probes,
        reporters,
        schemas,
        scoring,
        taxonomy,
        visuals,
        sandbox,
    )


def _session_path(session_dir: Path) -> Path:
    return session_dir / "eval_session.json"


def _load_session(session_dir: Path) -> dict[str, Any]:
    sp = _session_path(session_dir)
    if not sp.is_file():
        raise FileNotFoundError(f"评估会话文件不存在: {sp}")
    return json.loads(sp.read_text(encoding="utf-8"))


def _save_session(session_dir: Path, sess: dict[str, Any]) -> None:
    session_dir.mkdir(parents=True, exist_ok=True)
    _session_path(session_dir).write_text(json.dumps(sess, ensure_ascii=False, indent=2), encoding="utf-8")


def _register_evidence(
    sess: dict[str, Any],
    *,
    kind: str,
    title: str,
    abs_path: Path,
    session_dir: Path,
    item_ids: list[str] | None = None,
    page_index: int | None = None,
    image_id: str | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ev_list: list[dict[str, Any]] = sess.setdefault("evidence", [])
    ev_id = f"ev_{len(ev_list) + 1:03d}"
    try:
        rel = str(abs_path.relative_to(session_dir))
    except ValueError:
        rel = str(abs_path)
    rec = {
        "evidence_id": ev_id,
        "kind": kind,
        "title": title,
        "rel_path": rel,
        "abs_path": str(abs_path),
        "item_ids": list(item_ids or []),
        "page_index": page_index,
        "image_id": image_id,
        "viewed": False,
        "viewed_at": None,
        "meta": meta or {},
    }
    ev_list.append(rec)
    return rec


def _compute_review_status(sess: dict[str, Any]) -> dict[str, Any]:
    risk_queue = sess.get("risk_queue") or []
    verdicts = sess.get("verdicts") or []
    evidence = sess.get("evidence") or []
    verdict_ids = {v.get("item_id") for v in verdicts}
    p0_items = [r for r in risk_queue if r.get("priority") == "P0"]
    missing_p0 = [r["item_id"] for r in p0_items if r["item_id"] not in verdict_ids]
    p1_items = [r for r in risk_queue if r.get("priority") == "P1"]
    missing_p1 = [r["item_id"] for r in p1_items if r["item_id"] not in verdict_ids]

    viewed_ev_cnt = sum(1 for e in evidence if e.get("viewed"))
    unviewed_ev = [e["evidence_id"] for e in evidence if not e.get("viewed")]
    profile = sess.get("profile", "strict")

    missing_requirements: list[str] = []
    if missing_p0:
        missing_requirements.append(f"仍有 {len(missing_p0)} 项 P0 高危项未录入视觉判定: {missing_p0[:8]}")
    if profile == "strict" and p1_items:
        p1_cov = (len(p1_items) - len(missing_p1)) / len(p1_items)
        if p1_cov < 0.5:
            missing_requirements.append(f"strict 档位要求 P1 重点项覆盖率 ≥ 50% (当前 {p1_cov:.0%})")
    if evidence and viewed_ev_cnt == 0:
        missing_requirements.append("尚未实际查看任何取证图（需查看后调用 mark_evidence_viewed 或在 verdict 中引用已看证据）")
    if not sess.get("summary_computed_revision") or sess.get("summary_computed_revision") != sess.get("eval_revision"):
        missing_requirements.append("最新判定变更后尚未调用 compute_eval_summary")
    if not sess.get("confirmed") or sess.get("confirmed_revision") != sess.get("eval_revision"):
        missing_requirements.append("尚未调用 confirm_eval_review 确认最新评估结论")
    if not sess.get("finished"):
        missing_requirements.append("尚未调用 finish 封板")

    return {
        "complete": len(missing_requirements) == 0,
        "finished": bool(sess.get("finished")),
        "task": sess.get("task"),
        "eval_mode": sess.get("eval_mode"),
        "profile": profile,
        "eval_revision": sess.get("eval_revision", 0),
        "p0_total": len(p0_items),
        "p0_audited": len(p0_items) - len(missing_p0),
        "missing_p0_ids": missing_p0,
        "p1_total": len(p1_items),
        "p1_audited": len(p1_items) - len(missing_p1),
        "total_verdicts": len(verdicts),
        "missed_findings_count": len(sess.get("missed_findings") or []),
        "evidence_total": len(evidence),
        "evidence_viewed": viewed_ev_cnt,
        "unviewed_evidence_ids": unviewed_ev,
        "missing_requirements": missing_requirements,
    }


def _recompute_summary(root: Path, session_dir: Path, sess: dict[str, Any]) -> dict[str, Any]:
    _, adapters, analyzer, grounding_probes, gt_matcher, qdet_probes, _, schemas, scoring, _, _, _ = _load_eval_backend(root)
    target = adapters.load_eval_target(sess["target_path"], task=sess["task"])
    gt_target = adapters.load_eval_target(sess["gt_path"], task=sess["task"]) if sess.get("gt_path") else None

    if target.task == "grounding":
        probe = grounding_probes.run_grounding_probes(target)
        gt_bench = gt_matcher.evaluate_grounding_against_gt(target, gt_target) if gt_target is not None else None
    else:
        probe = qdet_probes.run_qdet_probes(target)
        gt_bench = gt_matcher.evaluate_qdet_against_gt(target, gt_target) if gt_target is not None else None

    verdicts = [schemas.ItemVerdict.model_validate(v) for v in (sess.get("verdicts") or [])]
    missed = [schemas.MissedFinding.model_validate(m) for m in (sess.get("missed_findings") or [])]
    ev_objs = [schemas.EvidenceRecord.model_validate(e) for e in (sess.get("evidence") or [])]

    overall, dims, all_defects, calibration = scoring.synthesize_scores(
        target,
        probe.hierarchical,
        probe.defects,
        probe.l1_dimension_scores,
        verdicts,
        missed,
        eval_mode=sess["eval_mode"],
        gt_benchmark=gt_bench,
    )

    report = analyzer.build_eval_report(
        eval_id=sess["eval_id"],
        target=target,
        eval_mode=sess["eval_mode"],
        profile=sess.get("profile", "strict"),
        evaluator={
            "actor": "current_agent",
            "skill": "$auto-eval",
            "plugin_version": PLUGIN_VERSION,
            "external_llm_used": False,
        },
        overall=overall,
        dimensions=dims,
        hierarchical=probe.hierarchical,
        defects=all_defects,
        missed_findings=missed,
        verdicts=verdicts,
        evidence=ev_objs,
        calibration=calibration,
        gt_benchmark=gt_bench,
        executive_summary=sess.get("executive_summary") or "",
        extra_recommendations=sess.get("extra_recommendations") or [],
    )
    return report.model_dump()


# ---------------------------------------------------------------------------
# Subcommand Handlers
# ---------------------------------------------------------------------------


def cmd_check(args: argparse.Namespace, root: Path) -> int:
    _, _, _, _, _, _, _, _, _, taxonomy, _, _ = _load_eval_backend(root)
    cat = taxonomy.get_schema_catalog()
    return _emit(
        {
            "ok": True,
            "skill": "auto-eval",
            "plugin_version": PLUGIN_VERSION,
            "project_root": str(root),
            "python": sys.executable,
            "external_llm_required": False,
            "supported_tasks": ["grounding", "question-det"],
            "hierarchical_levels": cat["hierarchical_levels"],
            "taxonomy_counts": {k: len(v) for k, v in cat["taxonomy"].items()},
            "tools": list(TOOLS),
        }
    )


def cmd_init(args: argparse.Namespace, root: Path) -> int:
    session_dir = Path(args.output_dir).expanduser().resolve()
    if _session_path(session_dir).is_file():
        raise FileExistsError(f"评估会话已存在（禁止覆盖，请先 review 或换新输出目录）: {session_dir}")

    _, adapters, _, grounding_probes, gt_matcher, qdet_probes, _, _, _, _, visuals, _ = _load_eval_backend(root)
    target = adapters.load_eval_target(args.target, task=args.task)
    gt_path_abs = str(Path(args.gt).expanduser().resolve()) if args.gt else None
    gt_target = adapters.load_eval_target(gt_path_abs, task=target.task) if gt_path_abs else None
    eval_mode = "reference_based" if gt_target is not None else "reference_free"

    if target.task == "grounding":
        probe = grounding_probes.run_grounding_probes(target)
        gt_bench = gt_matcher.evaluate_grounding_against_gt(target, gt_target) if gt_target is not None else None
    else:
        probe = qdet_probes.run_qdet_probes(target)
        gt_bench = gt_matcher.evaluate_qdet_against_gt(target, gt_target) if gt_target is not None else None

    eval_id = f"eval_{target.task}_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    sess: dict[str, Any] = {
        "schema": "auto_eval_plugin_session_v1",
        "plugin_version": PLUGIN_VERSION,
        "primary_model": "current_agent",
        "eval_id": eval_id,
        "task": target.task,
        "eval_mode": eval_mode,
        "profile": args.profile,
        "target_path": str(Path(args.target).expanduser().resolve()),
        "target_name": target.name,
        "source_type": target.source_type,
        "gt_path": gt_path_abs,
        "created_at": _now_iso(),
        "eval_revision": 1,
        "summary_computed_revision": None,
        "confirmed": False,
        "confirmed_revision": None,
        "finished": False,
        "blind_unsealed": False,
        "l1_summary": {
            "levels": probe.hierarchical.levels,
            "l1_dimension_scores": probe.l1_dimension_scores,
            "l1_defect_count": len(probe.defects),
            "l1_defects": [d.model_dump() for d in probe.defects],
        },
        "gt_summary": (
            {k: v for k, v in gt_bench.items() if k not in ("per_query", "matched_regions", "gt_defects")}
            if gt_bench
            else None
        ),
        "risk_queue": [r.model_dump() for r in probe.risk_queue],
        "evidence": [],
        "verdicts": [],
        "missed_findings": [],
        "executive_summary": "",
        "extra_recommendations": [],
        "latest_report": None,
        "events": [],
    }

    ev_dir = session_dir / "evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)
    initial_evidence: list[dict[str, Any]] = []

    # Generate initial residual map(s) automatically so the Agent can immediately hunt for FN
    try:
        if target.task == "grounding":
            for im in target.grounding_images[:3]:
                if im.open_pil() is not None:
                    rp = ev_dir / f"residual_{im.image_id[:12]}.jpg"
                    meta = visuals.render_residual_map(target, rp, image_id=im.image_id)
                    initial_evidence.append(
                        _register_evidence(
                            sess,
                            kind="residual_map",
                            title=f"残余漏检排查图: {im.file_name}",
                            abs_path=rp,
                            session_dir=session_dir,
                            item_ids=[f"residual::{im.image_id}"],
                            image_id=im.image_id,
                            meta=meta,
                        )
                    )
        else:
            assert target.qdet_doc is not None
            for p in target.qdet_doc.pages[:4]:
                rp = ev_dir / f"residual_p{p.page_index}.jpg"
                sus = [d.bbox_norm for d in probe.defects if d.legacy_code == "UNCOVERED_INK_BLOCK" and d.page_index == p.page_index and d.bbox_norm]
                try:
                    meta = visuals.render_residual_map(target, rp, page_index=p.page_index, suspect_bboxes=sus)
                    initial_evidence.append(
                        _register_evidence(
                            sess,
                            kind="residual_map",
                            title=f"残余漏框排查图: Page {p.page_index} ({p.image_name})",
                            abs_path=rp,
                            session_dir=session_dir,
                            item_ids=[f"residual::page_{p.page_index}"],
                            page_index=p.page_index,
                            meta=meta,
                        )
                    )
                except Exception:
                    pass
    except Exception:
        pass

    _save_session(session_dir, sess)
    p0_cnt = sum(1 for r in probe.risk_queue if r.priority == "P0")
    p1_cnt = sum(1 for r in probe.risk_queue if r.priority == "P1")
    return _emit(
        {
            "ok": True,
            "eval_id": eval_id,
            "session_dir": str(session_dir),
            "task": target.task,
            "eval_mode": eval_mode,
            "profile": args.profile,
            "target_name": target.name,
            "hierarchical_levels": probe.hierarchical.levels,
            "blind_mode": True,
            "l1_defect_count": len(probe.defects),
            "risk_counts": {"P0": p0_cnt, "P1": p1_cnt, "P2": len(probe.risk_queue) - p0_cnt - p1_cnt},
            "initial_evidence": [{"evidence_id": e["evidence_id"], "title": e["title"], "path": e["abs_path"]} for e in initial_evidence],
            "next_step": "请先调用 get_eval_brief 查看风险队列，用 view_image 查看 initial_evidence 残余排查图，再按 P0/P1 生成 render_item_spotlight / render_relation_audit / inspect_eval_crop 逐项判分。",
        }
    )


def _read_tool_args(args: argparse.Namespace) -> dict[str, Any]:
    if args.args_file:
        return json.loads(Path(args.args_file).expanduser().read_text(encoding="utf-8"))
    if args.args:
        return json.loads(args.args)
    return {}


def cmd_tool(args: argparse.Namespace, root: Path) -> int:
    session_dir = Path(args.session_dir).expanduser().resolve()
    sess = _load_session(session_dir)
    tool_name = args.name
    if tool_name not in TOOLS:
        raise ValueError(f"未知评估工具: {tool_name}；可选: {', '.join(TOOLS)}")
    if sess.get("finished") and tool_name not in ("get_eval_brief", "compute_eval_summary"):
        raise ValueError("评估会话已封板完成，不能再修改；请创建新评估会话或执行 export。")

    params = _read_tool_args(args)
    _, adapters, _, _, _, _, _, _, _, taxonomy, visuals, sandbox = _load_eval_backend(root)
    ev_dir = session_dir / "evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {}

    if tool_name == "get_eval_brief":
        pf = set(params.get("priority_filter") or ["P0", "P1", "P2"])
        verdict_ids = {v.get("item_id") for v in (sess.get("verdicts") or [])}
        queue = [
            {**r, "audited": r["item_id"] in verdict_ids}
            for r in (sess.get("risk_queue") or [])
            if r.get("priority") in pf
        ]
        # STRICT BLINDING: never expose original annotator's visual_ack here
        result = {
            "eval_id": sess["eval_id"],
            "task": sess["task"],
            "eval_mode": sess["eval_mode"],
            "profile": sess["profile"],
            "target_name": sess["target_name"],
            "blind_mode": not bool(sess.get("blind_unsealed")),
            "l1_dimension_scores": sess["l1_summary"]["l1_dimension_scores"],
            "l1_defect_count": sess["l1_summary"]["l1_defect_count"],
            "l1_defects_preview": sess["l1_summary"]["l1_defects"][:20],
            "gt_summary": sess.get("gt_summary") if params.get("include_gt_summary", True) else None,
            "risk_queue_total": len(queue),
            "unaudited_p0": [r for r in queue if r["priority"] == "P0" and not r["audited"]],
            "unaudited_p1": [r for r in queue if r["priority"] == "P1" and not r["audited"]][:25],
            "evidence_list": [
                {"evidence_id": e["evidence_id"], "kind": e["kind"], "title": e["title"], "path": e["abs_path"], "viewed": e["viewed"]}
                for e in (sess.get("evidence") or [])
            ],
        }

    elif tool_name == "render_residual_map":
        target = adapters.load_eval_target(sess["target_path"], task=sess["task"])
        idx = len(sess.get("evidence") or []) + 1
        out_p = ev_dir / f"residual_{idx:03d}.jpg"
        p_idx = params.get("page_index")
        img_id = params.get("image_id")
        sus = [
            d.get("bbox_norm")
            for d in sess["l1_summary"]["l1_defects"]
            if d.get("legacy_code") == "UNCOVERED_INK_BLOCK" and d.get("page_index") == p_idx and d.get("bbox_norm")
        ]
        meta = visuals.render_residual_map(
            target,
            out_p,
            image_id=img_id,
            page_index=p_idx,
            dim_alpha=float(params.get("dim_alpha", 0.62)),
            suspect_bboxes=sus,
        )
        ev = _register_evidence(
            sess,
            kind="residual_map",
            title=f"残余漏检排查图 ({'Page ' + str(p_idx) if p_idx is not None else (img_id or 'main')})",
            abs_path=out_p,
            session_dir=session_dir,
            item_ids=[f"residual::page_{p_idx}"] if p_idx is not None else ([f"residual::{img_id}"] if img_id else []),
            page_index=p_idx,
            image_id=img_id,
            meta=meta,
        )
        result = {"evidence_id": ev["evidence_id"], "visual_path": ev["abs_path"], **meta}

    elif tool_name == "render_item_spotlight":
        target = adapters.load_eval_target(sess["target_path"], task=sess["task"])
        item_ids = list(params.get("item_ids") or [])
        if not item_ids:
            # Auto-pick next unaudited P0/P1 object items
            verdict_ids = {v.get("item_id") for v in (sess.get("verdicts") or [])}
            item_ids = [
                r["item_id"]
                for r in (sess.get("risk_queue") or [])
                if r["scope_level"] in ("query", "region", "object") and r["item_id"] not in verdict_ids
            ][: int(params.get("max_per_sheet", 6))]
        if not item_ids:
            raise ValueError("请提供 item_ids，或当前已无未审对象项")
        idx = len(sess.get("evidence") or []) + 1
        out_p = ev_dir / f"spotlight_{idx:03d}.jpg"
        meta = visuals.render_item_spotlight(
            target,
            item_ids,
            out_p,
            mode=str(params.get("mode", "side_by_side")),
            max_per_sheet=int(params.get("max_per_sheet", 6)),
        )
        ev = _register_evidence(
            sess,
            kind="spotlight_sheet",
            title=f"逐项隔离特写卡片 ({', '.join(item_ids[:4])}{'…' if len(item_ids) > 4 else ''})",
            abs_path=out_p,
            session_dir=session_dir,
            item_ids=item_ids,
            meta=meta,
        )
        result = {"evidence_id": ev["evidence_id"], "visual_path": ev["abs_path"], **meta}

    elif tool_name == "render_relation_audit":
        target = adapters.load_eval_target(sess["target_path"], task=sess["task"])
        idx = len(sess.get("evidence") or []) + 1
        out_p = ev_dir / f"relation_{idx:03d}.jpg"
        focus = str(params.get("focus", "all"))
        meta = visuals.render_relation_audit(
            target,
            out_p,
            focus=focus,
            image_id=params.get("image_id"),
            page_index=params.get("page_index"),
        )
        ev = _register_evidence(
            sess,
            kind="relation_audit",
            title=f"关系与层级专审图 (focus={focus})",
            abs_path=out_p,
            session_dir=session_dir,
            page_index=params.get("page_index"),
            image_id=params.get("image_id"),
            meta=meta,
        )
        result = {"evidence_id": ev["evidence_id"], "visual_path": ev["abs_path"], **meta}

    elif tool_name == "render_cross_page_audit":
        if sess["task"] != "question-det":
            raise ValueError("render_cross_page_audit 仅适用于 question-det 任务")
        target = adapters.load_eval_target(sess["target_path"], task="question-det")
        assert target.qdet_doc is not None
        pairs = params.get("page_pairs")
        if not pairs:
            pairs = [[i, i + 1] for i in range(max(0, len(target.qdet_doc.pages) - 1))]
        if not pairs:
            result = {"message": "当前文档仅 1 页，无跨页边界", "visuals": []}
        else:
            outs = []
            for a, b in pairs:
                idx = len(sess.get("evidence") or []) + 1
                out_p = ev_dir / f"cross_page_{a}_{b}_{idx:03d}.jpg"
                meta = visuals.render_cross_page_audit(target, int(a), int(b), out_p)
                ev = _register_evidence(
                    sess,
                    kind="cross_page_strip",
                    title=f"跨页审计条 Page {a} ↔ Page {b}",
                    abs_path=out_p,
                    session_dir=session_dir,
                    item_ids=[f"boundary::p{a}_p{b}"],
                    page_index=int(a),
                    meta=meta,
                )
                outs.append({"evidence_id": ev["evidence_id"], "visual_path": ev["abs_path"], **meta})
            result = {"visuals": outs}

    elif tool_name == "inspect_eval_crop":
        target = adapters.load_eval_target(sess["target_path"], task=sess["task"])
        idx = len(sess.get("evidence") or []) + 1
        out_p = ev_dir / f"zoom_{idx:03d}.jpg"
        meta = visuals.inspect_eval_crop(
            target,
            out_p,
            bbox_norm=params.get("bbox_norm"),
            target_id=params.get("target_id"),
            image_id=params.get("image_id"),
            page_index=params.get("page_index"),
            enhance=str(params.get("enhance", "none")),
            with_overlay=bool(params.get("with_overlay", True)),
            zoom=float(params.get("zoom", 2.5)),
        )
        tid = params.get("target_id")
        ev = _register_evidence(
            sess,
            kind="microscope_zoom",
            title=f"高清边界放大镜 ({tid or meta['bbox_norm']})",
            abs_path=out_p,
            session_dir=session_dir,
            item_ids=[tid] if tid else [],
            page_index=params.get("page_index"),
            image_id=params.get("image_id"),
            meta=meta,
        )
        result = {"evidence_id": ev["evidence_id"], "visual_path": ev["abs_path"], **meta}

    elif tool_name == "render_gt_diff":
        if not sess.get("gt_path"):
            raise ValueError("当前评估会话未绑定 GT 文件，无法生成 GT 差分图")
        target = adapters.load_eval_target(sess["target_path"], task=sess["task"])
        gt_target = adapters.load_eval_target(sess["gt_path"], task=sess["task"])
        idx = len(sess.get("evidence") or []) + 1
        out_p = ev_dir / f"gt_diff_{idx:03d}.jpg"
        meta = visuals.render_gt_diff(
            target,
            gt_target,
            out_p,
            image_id=params.get("image_id"),
            page_index=params.get("page_index"),
        )
        ev = _register_evidence(
            sess,
            kind="gt_diff",
            title="GT vs Pred 像素差分图",
            abs_path=out_p,
            session_dir=session_dir,
            page_index=params.get("page_index"),
            image_id=params.get("image_id"),
            meta=meta,
        )
        result = {"evidence_id": ev["evidence_id"], "visual_path": ev["abs_path"], **meta}

    elif tool_name == "run_eval_python":
        code = str(params.get("code") or "").strip()
        if not code:
            raise ValueError("run_eval_python 缺少 code 参数")
        target = adapters.load_eval_target(sess["target_path"], task=sess["task"])
        img_bytes: bytes | None = None
        w = h = 0
        if target.task == "grounding":
            im = next((x for x in target.grounding_images if not params.get("image_id") or x.image_id == params.get("image_id")), None)
            if im and im.image_bytes:
                img_bytes, w, h = im.image_bytes, im.width, im.height
        else:
            p_idx = int(params.get("page_index") or 0)
            if 0 <= p_idx < len(target.qdet_images):
                raw_b = target.qdet_images[p_idx].decode_bytes()
                if raw_b:
                    img_bytes, w, h = raw_b, target.qdet_images[p_idx].width, target.qdet_images[p_idx].height
        if img_bytes is None:
            raise ValueError("无法读取目标原图字节供 run_eval_python 测量")
        sb_res = sandbox.execute_vision_python_isolated(
            code,
            image_bytes=img_bytes,
            width=w,
            height=h,
            timeout_sec=15,
        )
        saved_evs = []
        for vi, v_item in enumerate(sb_res.get("visuals") or []):
            # visuals are returned as data_url
            raw_v = adapters._decode_data_url(v_item.get("data_url"))[0]
            if raw_v:
                idx = len(sess.get("evidence") or []) + 1
                vp = ev_dir / f"py_eval_{idx:03d}_{vi}.jpg"
                vp.write_bytes(raw_v)
                ev = _register_evidence(
                    sess,
                    kind="eval_python",
                    title=str(v_item.get("caption") or f"Python 测量图 #{vi + 1}"),
                    abs_path=vp,
                    session_dir=session_dir,
                )
                saved_evs.append({"evidence_id": ev["evidence_id"], "visual_path": ev["abs_path"], "caption": ev["title"]})
        result = {
            "ok": sb_res.get("ok", False),
            "stdout": sb_res.get("stdout", ""),
            "error": sb_res.get("error"),
            "result": sb_res.get("result"),
            "visuals": saved_evs,
        }

    elif tool_name == "cross_check_oracle":
        # Objective local pixel-edge snap secondary verification (zero external LLM)
        target = adapters.load_eval_target(sess["target_path"], task=sess["task"])
        tid = str(params.get("item_id") or "")
        if not tid:
            raise ValueError("cross_check_oracle 需要提供 item_id")
        idx = len(sess.get("evidence") or []) + 1
        out_p = ev_dir / f"oracle_{idx:03d}.jpg"
        meta = visuals.inspect_eval_crop(
            target,
            out_p,
            target_id=tid,
            enhance="edges",
            with_overlay=True,
            zoom=3.0,
        )
        ev = _register_evidence(
            sess,
            kind="oracle_check",
            title=f"客观边缘梯度交叉佐证 ({tid})",
            abs_path=out_p,
            session_dir=session_dir,
            item_ids=[tid],
            meta=meta,
        )
        result = {"evidence_id": ev["evidence_id"], "visual_path": ev["abs_path"], "oracle": "pixel_edge_snap", **meta}

    elif tool_name == "mark_evidence_viewed":
        ids = set(params.get("evidence_ids") or [])
        if not ids:
            raise ValueError("请提供 evidence_ids 列表")
        marked = []
        for e in sess.get("evidence") or []:
            if e["evidence_id"] in ids:
                e["viewed"] = True
                e["viewed_at"] = _now_iso()
                marked.append(e["evidence_id"])
        result = {"marked_viewed": marked, "count": len(marked)}

    elif tool_name == "record_item_verdict":
        incoming = params.get("verdicts")
        if incoming is None:
            incoming = [params]
        if not isinstance(incoming, list) or not incoming:
            raise ValueError("record_item_verdict 需要非空 verdicts 列表或单个 verdict 对象")
        ev_by_id = {e["evidence_id"]: e for e in (sess.get("evidence") or [])}
        verdicts: list[dict[str, Any]] = sess.setdefault("verdicts", [])
        idx_by_item = {v["item_id"]: i for i, v in enumerate(verdicts)}
        recorded = []
        for raw_v in incoming:
            iid = str(raw_v.get("item_id") or "").strip()
            if not iid:
                raise ValueError("每条 verdict 必须包含非空 item_id")
            ev_ids = [str(x) for x in (raw_v.get("evidence_ids") or [])]
            if not ev_ids:
                raise ValueError(f"item_id={iid} 必须引用至少一个已生成的 evidence_id（禁止无取证盲判）")
            missing_ev = [eid for eid in ev_ids if eid not in ev_by_id]
            if missing_ev:
                raise ValueError(f"item_id={iid} 引用了不存在的 evidence_ids: {missing_ev}")
            # Mark referenced evidence as viewed if Agent explicitly provides visual notes/verdict
            for eid in ev_ids:
                ev_by_id[eid]["viewed"] = True
                ev_by_id[eid]["viewed_at"] = ev_by_id[eid]["viewed_at"] or _now_iso()
            # Validate defect codes if provided
            v_defs = list(raw_v.get("defects") or [])
            for vd in v_defs:
                c = str(vd.get("code") or "")
                if c and c not in taxonomy.TAXONOMY_BY_CODE:
                    raise ValueError(f"未知缺陷编码: {c}")
            entry = {
                "item_id": iid,
                "scope_level": str(raw_v.get("scope_level") or ("query" if sess["task"] == "grounding" else "region")),
                "status": str(raw_v.get("status") or "pass"),
                "scores": dict(raw_v.get("scores") or {}),
                "evidence_ids": ev_ids,
                "defects": v_defs,
                "note": str(raw_v.get("note") or ""),
                "recorded_at": _now_iso(),
            }
            if iid in idx_by_item:
                verdicts[idx_by_item[iid]] = entry
            else:
                idx_by_item[iid] = len(verdicts)
                verdicts.append(entry)
            recorded.append(iid)
        sess["eval_revision"] = int(sess.get("eval_revision", 1)) + 1
        sess["confirmed"] = False
        result = {"recorded_item_ids": recorded, "total_verdicts": len(verdicts), "eval_revision": sess["eval_revision"]}

    elif tool_name == "record_missed_findings":
        findings_in = params.get("findings") or ([params] if params.get("description") else [])
        if not findings_in:
            raise ValueError("record_missed_findings 需要非空 findings 列表")
        ev_by_id = {e["evidence_id"]: e for e in (sess.get("evidence") or [])}
        missed_list: list[dict[str, Any]] = sess.setdefault("missed_findings", [])
        added = []
        for raw_f in findings_in:
            ev_ids = [str(x) for x in (raw_f.get("evidence_ids") or [])]
            if not ev_ids or any(eid not in ev_by_id for eid in ev_ids):
                raise ValueError("漏检项必须引用有效的 evidence_ids（如残余排查图 ID）")
            for eid in ev_ids:
                ev_by_id[eid]["viewed"] = True
                ev_by_id[eid]["viewed_at"] = ev_by_id[eid]["viewed_at"] or _now_iso()
            code = str(raw_f.get("defect_code") or ("G-COV-01" if sess["task"] == "grounding" else "Q-REC-01"))
            if code not in taxonomy.TAXONOMY_BY_CODE:
                raise ValueError(f"未知漏检缺陷编码: {code}")
            fid = f"miss_{len(missed_list) + 1:03d}"
            item = {
                "finding_id": fid,
                "task": sess["task"],
                "image_id": raw_f.get("image_id"),
                "page_index": raw_f.get("page_index"),
                "expected_category": str(raw_f.get("expected_category") or "unknown"),
                "bbox_norm": list(raw_f.get("bbox_norm") or []),
                "description": str(raw_f.get("description") or ""),
                "severity": str(raw_f.get("severity") or "S1"),
                "defect_code": code,
                "root_cause": str(raw_f.get("root_cause") or "RC-PERCEPTION"),
                "evidence_ids": ev_ids,
            }
            missed_list.append(item)
            added.append(fid)
        sess["eval_revision"] = int(sess.get("eval_revision", 1)) + 1
        sess["confirmed"] = False
        result = {"added_finding_ids": added, "missed_findings_count": len(missed_list), "eval_revision": sess["eval_revision"]}

    elif tool_name == "compute_eval_summary":
        # Unblind original self-audit vault and compute complete hierarchical report preview
        sess["blind_unsealed"] = True
        rep_dict = _recompute_summary(root, session_dir, sess)
        sess["latest_report"] = rep_dict
        sess["summary_computed_revision"] = sess["eval_revision"]
        result = {
            "eval_revision": sess["eval_revision"],
            "overall": rep_dict["overall"],
            "dimensions": rep_dict["dimensions"],
            "hierarchical_levels": rep_dict["hierarchical_metrics"]["levels"],
            "self_audit_calibration": rep_dict["self_audit_calibration"],
            "pareto_top5": (rep_dict["error_analysis"].get("pareto_taxonomy") or [])[:5],
            "root_causes": rep_dict["error_analysis"].get("root_cause_breakdown") or [],
            "fix_plan_count": (rep_dict.get("fix_plan") or {}).get("total_actions", 0),
        }

    elif tool_name == "confirm_eval_review":
        summary_txt = str(params.get("executive_summary") or params.get("conclusion") or "").strip()
        if len(summary_txt) < 12:
            raise ValueError("confirm_eval_review 必须提供至少 12 字的详尽 executive_summary 评估综述")
        if sess.get("summary_computed_revision") != sess.get("eval_revision"):
            raise ValueError("请先调用 compute_eval_summary 获取最新评分与自检校准结果，再执行 confirm_eval_review")
        rev_arg = params.get("eval_revision")
        if rev_arg is not None and int(rev_arg) != int(sess["eval_revision"]):
            raise ValueError(f"eval_revision 不匹配：传入 {rev_arg}，当前最新为 {sess['eval_revision']}")
        sess["executive_summary"] = summary_txt
        if isinstance(params.get("system_recommendations"), list):
            sess["extra_recommendations"] = params["system_recommendations"]
        sess["confirmed"] = True
        sess["confirmed_revision"] = sess["eval_revision"]
        sess["latest_report"] = _recompute_summary(root, session_dir, sess)
        result = {
            "confirmed": True,
            "confirmed_revision": sess["confirmed_revision"],
            "overall": sess["latest_report"]["overall"],
        }

    elif tool_name == "finish":
        status = _compute_review_status(sess)
        # Exclude the "not yet finished" requirement itself when validating finish
        blockers = [m for m in status["missing_requirements"] if "finish" not in m]
        if blockers:
            raise ValueError("尚不满足封板条件: " + "；".join(blockers))
        sess["finished"] = True
        sess["finished_at"] = _now_iso()
        sess["latest_report"] = _recompute_summary(root, session_dir, sess)
        result = {
            "finished": True,
            "eval_id": sess["eval_id"],
            "overall": sess["latest_report"]["overall"],
        }

    sess.setdefault("events", []).append(
        {"seq": len(sess.get("events") or []) + 1, "tool": tool_name, "at": _now_iso(), "ok": True}
    )
    _save_session(session_dir, sess)
    return _emit({"ok": True, "tool": tool_name, "result": result})


def cmd_review(args: argparse.Namespace, root: Path) -> int:
    session_dir = Path(args.session_dir).expanduser().resolve()
    sess = _load_session(session_dir)
    status = _compute_review_status(sess)
    return _emit(status, code=0 if status["complete"] else 2)


def cmd_export(args: argparse.Namespace, root: Path) -> int:
    session_dir = Path(args.session_dir).expanduser().resolve()
    sess = _load_session(session_dir)
    status = _compute_review_status(sess)
    if not status["complete"] and not args.allow_partial:
        return _emit(
            {
                "ok": False,
                "error": "评估会话尚未完成封板，拒绝正式导出（如需导出草稿请显式加 --allow-partial）",
                "review": status,
            },
            code=2,
        )
    _, _, _, _, _, _, reporters, schemas, _, _, _, _ = _load_eval_backend(root)
    rep_dict = _recompute_summary(root, session_dir, sess)
    sess["latest_report"] = rep_dict
    _save_session(session_dir, sess)
    report_obj = schemas.EvalReport.model_validate(rep_dict)

    out_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else (session_dir / "report")
    files = reporters.export_eval_bundle(report_obj, out_dir, include_html=not args.no_html)
    return _emit(
        {
            "ok": True,
            "partial": not status["complete"],
            "eval_id": report_obj.eval_id,
            "overall": report_obj.overall.model_dump(),
            "hierarchical_levels": report_obj.hierarchical_metrics.levels,
            "outputs": files,
        }
    )


def _load_report_from_path(path: Path, schemas: Any):
    if path.is_dir():
        for cand in (path / "report" / "eval_report.json", path / "eval_report.json"):
            if cand.is_file():
                return schemas.EvalReport.model_validate(json.loads(cand.read_text(encoding="utf-8")))
        if (path / "eval_session.json").is_file():
            sess = json.loads((path / "eval_session.json").read_text(encoding="utf-8"))
            if sess.get("latest_report"):
                return schemas.EvalReport.model_validate(sess["latest_report"])
        raise FileNotFoundError(f"目录中未找到 eval_report.json: {path}")
    return schemas.EvalReport.model_validate(json.loads(path.read_text(encoding="utf-8")))


def cmd_compare(args: argparse.Namespace, root: Path) -> int:
    _, _, analyzer, _, _, _, reporters, schemas, _, _, _, _ = _load_eval_backend(root)
    rep_a = _load_report_from_path(Path(args.eval_a).expanduser().resolve(), schemas)
    rep_b = _load_report_from_path(Path(args.eval_b).expanduser().resolve(), schemas)
    diff = analyzer.compare_eval_reports(rep_a, rep_b, label_a=args.label_a, label_b=args.label_b)
    out_dir = Path(args.output_dir).expanduser().resolve()
    files = reporters.export_ab_diff(diff, out_dir)
    return _emit({"ok": True, "diff": diff.model_dump(), "outputs": files})


def cmd_batch_summary(args: argparse.Namespace, root: Path) -> int:
    _, _, analyzer, _, _, _, reporters, schemas, _, _, _, _ = _load_eval_backend(root)
    reports = [_load_report_from_path(Path(p).expanduser().resolve(), schemas) for p in args.eval_dirs]
    summary = analyzer.aggregate_batch_reports(reports)
    out_dir = Path(args.output_dir).expanduser().resolve()
    files = reporters.export_batch_summary(summary, out_dir)
    return _emit({"ok": True, "batch_summary": summary.model_dump(), "outputs": files})


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Grounding Studio $auto-eval 独立自动评估 CLI")
    p.add_argument("--project-root", default=None, help="Grounding Studio 仓库根目录")
    p.add_argument("--python", default=None, help="显式指定 Python 解释器")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp_chk = sub.add_parser("check", help="检查本地评估引擎依赖与能力")
    sp_chk.add_argument("--project-root", default=None)

    sp_init = sub.add_parser("init", help="只读摄取待评产物并初始化盲审评估会话")
    sp_init.add_argument("target", help="待评估产物目录/ZIP/JSON（只读，绝不修改）")
    sp_init.add_argument("--output-dir", "-o", required=True, help="独立评估会话输出目录")
    sp_init.add_argument("--task", choices=["auto", "grounding", "question-det"], default="auto")
    sp_init.add_argument("--gt", default=None, help="可选：人工精标 Ground Truth 文件/目录")
    sp_init.add_argument("--profile", choices=["strict", "standard", "fast"], default="strict")
    sp_init.add_argument("--project-root", default=None)

    sp_tool = sub.add_parser("tool", help="串行执行单个确定性评估工具")
    sp_tool.add_argument("session_dir", help="评估会话目录")
    sp_tool.add_argument("--name", required=True, choices=list(TOOLS))
    sp_tool.add_argument("--args", default=None, help="JSON 参数字符串")
    sp_tool.add_argument("--args-file", default=None, help="JSON 参数文件路径")
    sp_tool.add_argument("--project-root", default=None)

    sp_rev = sub.add_parser("review", help="检查评估会话完整度（未完成退出码 2）")
    sp_rev.add_argument("session_dir")
    sp_rev.add_argument("--project-root", default=None)

    sp_exp = sub.add_parser("export", help="导出 JSON/MD/HTML/fix_plan/CSV 完整评估报告包")
    sp_exp.add_argument("session_dir")
    sp_exp.add_argument("--output-dir", "-o", default=None)
    sp_exp.add_argument("--allow-partial", action="store_true")
    sp_exp.add_argument("--no-html", action="store_true")
    sp_exp.add_argument("--project-root", default=None)

    sp_cmp = sub.add_parser("compare", help="A/B 两版本评估结果回归对比")
    sp_cmp.add_argument("eval_a")
    sp_cmp.add_argument("eval_b")
    sp_cmp.add_argument("--output-dir", "-o", required=True)
    sp_cmp.add_argument("--label-a", default="Baseline (A)")
    sp_cmp.add_argument("--label-b", default="Candidate (B)")
    sp_cmp.add_argument("--project-root", default=None)

    sp_bat = sub.add_parser("batch-summary", help="汇总多份评估会话为 L5 批次级总评测报告")
    sp_bat.add_argument("eval_dirs", nargs="+")
    sp_bat.add_argument("--output-dir", "-o", required=True)
    sp_bat.add_argument("--project-root", default=None)

    return p


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(raw_argv)
    try:
        root = find_project_root(args.project_root)
        rc = maybe_reexec(args, root, raw_argv)
        if rc is not None:
            return rc
        if args.cmd == "check":
            return cmd_check(args, root)
        if args.cmd == "init":
            return cmd_init(args, root)
        if args.cmd == "tool":
            return cmd_tool(args, root)
        if args.cmd == "review":
            return cmd_review(args, root)
        if args.cmd == "export":
            return cmd_export(args, root)
        if args.cmd == "compare":
            return cmd_compare(args, root)
        if args.cmd == "batch-summary":
            return cmd_batch_summary(args, root)
        raise ValueError(f"Unsupported command: {args.cmd}")
    except Exception as exc:
        return _emit({"ok": False, "error": str(exc)}, code=2)


if __name__ == "__main__":
    raise SystemExit(main())
