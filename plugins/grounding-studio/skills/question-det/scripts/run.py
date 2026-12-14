#!/usr/bin/env python3
"""Persistent multi-page question-detection session CLI driven by the active Codex/Agent.

Never invokes external LLMs: the active Agent directly inspects pages, submits fine-grained
polygons (questions, stems, sub-questions, detached figures, shared stems/cloze, split handwriting,
examples & printed solutions) and cross-page links, inspects rendered Macro/Fine overview grids,
confirms visual review, and exports `questions.json` + Grounding Studio `project.json`.
"""
from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

PLUGIN_VERSION = "0.7.0"
ROOT_MARKERS = ("backend/question_det.py", "backend/core/image_io.py")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
TOOLS = (
    "inspect_page",
    "crop_zoom",
    "set_page_meta",
    "upsert_page_regions",
    "upsert_relations",
    "render_boundary_strip",
    "link_cross_page",
    "render_and_verify",
    "confirm_visual_review",
    "finish",
)


def find_project_root(explicit: str | None = None) -> Path:
    if explicit:
        root = Path(explicit).expanduser().resolve()
        if all((root / m).is_file() for m in ROOT_MARKERS):
            return root
        raise ValueError(f"Not a Grounding Studio checkout (missing question_det.py): {root}")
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


def _load_backend(root: Path):
    backend_dir = str(root / "backend")
    if backend_dir not in sys.path:
        sys.path.insert(0, backend_dir)
    import question_det as qdet
    from core import image_io
    return qdet, image_io


def _natural_key(p: Path) -> list[Any]:
    return [int(tok) if tok.isdigit() else tok for tok in re.split(r"(\d+)", p.name.lower())]


def _collect_inputs(inputs: list[str]) -> list[Path]:
    result: list[Path] = []
    for raw in inputs:
        p = Path(raw).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"输入不存在: {p}")
        if p.is_dir():
            files = [f for f in p.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS]
            files.sort(key=_natural_key)
            result.extend(files)
        elif p.suffix.lower() == ".txt":
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                c = Path(line).expanduser()
                if not c.is_absolute():
                    c = (p.parent / c).resolve()
                result.append(c)
        elif p.suffix.lower() in IMAGE_EXTS:
            result.append(p)
        else:
            raise ValueError(f"不支持的文件类型: {p}")
    if not result:
        raise ValueError("未找到任何有效图像页面")
    return result


def _session_path(session_arg: str) -> tuple[Path, Path]:
    p = Path(session_arg).expanduser().resolve()
    if p.is_file() and p.name == "session.json":
        return p.parent, p
    return p, p / "session.json"


def _read_session(session_arg: str) -> tuple[Path, dict[str, Any]]:
    sdir, spath = _session_path(session_arg)
    if not spath.is_file():
        raise FileNotFoundError(f"会话文件不存在: {spath}")
    return sdir, json.loads(spath.read_text(encoding="utf-8"))


def _write_session(sdir: Path, data: dict[str, Any]) -> None:
    sdir.mkdir(parents=True, exist_ok=True)
    tmp = sdir / "session.json.tmp"
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(sdir / "session.json")


def _load_session_images(sdir: Path, session: dict[str, Any], hmod: Any) -> list[Any]:
    imgs = []
    for rec in session["page_files"]:
        img_path = sdir / rec["rel_path"]
        imgs.append(asyncio.run(hmod.ingest_image(img_path, name=rec["name"])))
    return imgs


def _invalidate_preview(session: dict[str, Any]) -> None:
    session["content_revision"] = int(session.get("content_revision", 0)) + 1
    session["visual_review_confirmed_revision"] = None
    session["visual_review_conclusion"] = ""
    session["finished"] = False


def cmd_check(root: Path) -> int:
    deps = {name: importlib.util.find_spec(name) is not None for name in ("httpx", "pydantic", "PIL")}
    qdet_ok = False
    schema_version = None
    err = None
    try:
        qdet, _ = _load_backend(root)
        schema_version = qdet.QUESTION_DET_SCHEMA_VERSION
        qdet_ok = True
    except Exception as exc:
        err = str(exc)
    ok = all(deps.values()) and qdet_ok
    print(
        json.dumps(
            {
                "ok": ok,
                "ready": ok,
                "plugin_version": PLUGIN_VERSION,
                "skill": "question-det",
                "primary_model": "current_agent",
                "external_llm_required": False,
                "project_root": str(root),
                "python": sys.executable,
                "dependencies": deps,
                "question_det_available": qdet_ok,
                "schema_version": schema_version,
                "tools": list(TOOLS),
                "error": err,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if ok else 2


def cmd_init(args: argparse.Namespace, root: Path) -> int:
    qdet, hmod = _load_backend(root)
    sdir = Path(args.output_dir).expanduser().resolve()
    spath = sdir / "session.json"
    if spath.exists():
        raise FileExistsError(f"会话已存在，请先 review 或更换目录: {spath}")

    page_paths = _collect_inputs(args.inputs)
    pages_dir = sdir / "inputs"
    pages_dir.mkdir(parents=True, exist_ok=True)
    (sdir / "visuals").mkdir(parents=True, exist_ok=True)

    page_files: list[dict[str, Any]] = []
    page_anns: list[dict[str, Any]] = []
    for idx, src_path in enumerate(page_paths):
        dst_name = f"page_{idx:02d}_{src_path.name}"
        dst_path = pages_dir / dst_name
        shutil.copy2(src_path, dst_path)
        ing = asyncio.run(hmod.ingest_image(dst_path, name=src_path.name))
        prior = qdet.analyze_page_layout_prior(ing)
        page_files.append(
            {
                "page_index": idx,
                "name": src_path.name,
                "rel_path": f"inputs/{dst_name}",
                "abs_path": str(dst_path),
                "width": ing.width,
                "height": ing.height,
                "layout_prior": prior,
            }
        )
        page_anns.append(
            qdet.PageAnnotation(
                page_index=idx,
                image_id=f"qdet-p{idx:02d}",
                image_name=src_path.name,
                width=ing.width,
                height=ing.height,
                layout_type=prior["suggested_layout"],
                column_splits_norm=prior["column_splits_norm"],
            ).model_dump()
        )

    doc = qdet.QuestionDetectionDocument(
        document_id=f"qdet_{int(time.time())}",
        document_name=args.document_name,
        policy=qdet.QuestionDetPolicy(),
        pages=[qdet.PageAnnotation.model_validate(p) for p in page_anns],
    )
    session = {
        "schema": "question_det_plugin_session_v1",
        "primary_model": "current_agent",
        "created_at": time.time(),
        "content_revision": 0,
        "preview_revision": 0,
        "preview_content_revision": -1,
        "visual_review_confirmed_revision": None,
        "visual_review_conclusion": "",
        "finished": False,
        "page_files": page_files,
        "document": doc.model_dump(),
        "events": [{"ts": time.time(), "op": "init", "pages": len(page_files)}],
    }
    _write_session(sdir, session)
    print(
        json.dumps(
            {
                "session_dir": str(sdir),
                "document_name": args.document_name,
                "page_count": len(page_files),
                "pages": [
                    {
                        "page_index": p["page_index"],
                        "name": p["name"],
                        "path": p["abs_path"],
                        "width": p["width"],
                        "height": p["height"],
                        "layout_prior": p["layout_prior"],
                    }
                    for p in page_files
                ],
                "next_step": "请逐页查看上述原图，再依次提交 set_page_meta / upsert_page_regions / upsert_relations / link_cross_page / render_and_verify。",
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _load_tool_args(args: argparse.Namespace) -> dict[str, Any]:
    if getattr(args, "args_file", None):
        raw = Path(args.args_file).expanduser().read_text(encoding="utf-8")
        data = json.loads(raw)
    elif getattr(args, "args", None):
        data = json.loads(args.args)
    else:
        data = {}
    if not isinstance(data, dict):
        raise ValueError("工具参数必须是 JSON 对象")
    return data


def cmd_tool(args: argparse.Namespace, root: Path) -> int:
    qdet, hmod = _load_backend(root)
    sdir, session = _read_session(args.session)
    tool_name = args.name
    payload = _load_tool_args(args)

    if session.get("finished") and tool_name not in ("render_and_verify", "inspect_page", "crop_zoom"):
        raise RuntimeError("该会话已 finish，不能再修改；如需重新标注请新建会话。")

    doc = qdet.QuestionDetectionDocument.model_validate(session["document"])
    result_out: dict[str, Any] = {"ok": True, "tool": tool_name}

    if tool_name == "inspect_page":
        p_idx = int(payload["page_index"])
        page = next((p for p in doc.pages if p.page_index == p_idx), None)
        if page is None:
            raise ValueError(f"无效 page_index: {p_idx}")
        with_overlay = bool(payload.get("with_overlay", False))
        max_side = int(payload.get("max_side") or 1800)
        max_side = max(800, min(2600, max_side))
        imgs = _load_session_images(sdir, session, hmod)
        im = qdet.render_page_with_rulers_pil(
            imgs[p_idx],
            doc=doc if with_overlay else None,
            page_index=p_idx if with_overlay else None,
            overlay_mode="fine" if with_overlay else "none",
            max_side=max_side,
        )
        if im is None:
            raise RuntimeError("无法生成标尺巡检图（请确认 Pillow 已安装）")
        vis_dir = sdir / "visuals"
        vis_dir.mkdir(parents=True, exist_ok=True)
        suffix = "overlay" if with_overlay else "raw"
        out_path = vis_dir / f"inspect_p{p_idx:02d}_{suffix}.jpg"
        im.save(out_path, format="JPEG", quality=92)
        pf = next((f for f in session.get("page_files", []) if f.get("page_index") == p_idx), {})
        result_out.update(
            {
                "page_index": p_idx,
                "with_overlay": with_overlay,
                "width": imgs[p_idx].width,
                "height": imgs[p_idx].height,
                "layout_prior": pf.get("layout_prior"),
                "visual_path": str(out_path),
            }
        )

    elif tool_name == "crop_zoom":
        p_idx = int(payload["page_index"])
        page = next((p for p in doc.pages if p.page_index == p_idx), None)
        if page is None:
            raise ValueError(f"无效 page_index: {p_idx}")
        raw_bbox = payload.get("bbox")
        if isinstance(raw_bbox, dict):
            coords = [raw_bbox.get("xmin"), raw_bbox.get("ymin"), raw_bbox.get("xmax"), raw_bbox.get("ymax")]
        elif isinstance(raw_bbox, list) and len(raw_bbox) == 4:
            coords = raw_bbox
        else:
            raise ValueError("crop_zoom 需要 bbox（[x1,y1,x2,y2] 或 {xmin,ymin,xmax,ymax}，0..1000 归一化）")
        if any(v is None for v in coords):
            raise ValueError("bbox 坐标不能为空")
        x1, y1, x2, y2 = [max(0, min(1000, int(round(float(v))))) for v in coords]
        if x2 <= x1 or y2 <= y1:
            raise ValueError("bbox 必须满足 xmin < xmax 且 ymin < ymax")
        padding = max(0, min(120, int(payload.get("padding_norm", 24))))
        with_overlay = bool(payload.get("with_overlay", True))
        imgs = _load_session_images(sdir, session, hmod)
        crop_box = (
            max(0, x1 - padding),
            max(0, y1 - padding),
            min(1000, x2 + padding),
            min(1000, y2 + padding),
        )
        crop_im = qdet.render_page_with_rulers_pil(
            imgs[p_idx],
            bbox_norm=crop_box,
            doc=doc if with_overlay else None,
            page_index=p_idx if with_overlay else None,
            overlay_mode="fine" if with_overlay else "none",
            grid_step=0,
            max_side=960,
        )
        if crop_im is None:
            raise RuntimeError("无法生成局部标尺放大图")
        vis_dir = sdir / "visuals"
        vis_dir.mkdir(parents=True, exist_ok=True)
        seq = len(session.get("events", [])) + 1
        out_path = vis_dir / f"crop_p{p_idx:02d}_{seq:03d}.jpg"
        crop_im.save(out_path, format="JPEG", quality=92)
        result_out.update(
            {
                "page_index": p_idx,
                "with_overlay": with_overlay,
                "crop_bounds_norm": {
                    "xmin": crop_box[0],
                    "ymin": crop_box[1],
                    "xmax": crop_box[2],
                    "ymax": crop_box[3],
                },
                "visual_path": str(out_path),
            }
        )

    elif tool_name == "set_page_meta":
        p_idx = int(payload["page_index"])
        page = next((p for p in doc.pages if p.page_index == p_idx), None)
        if page is None:
            raise ValueError(f"无效 page_index: {p_idx}")
        if "printed_page_no" in payload:
            v = payload["printed_page_no"]
            page.printed_page_no = str(v).strip() if v not in (None, "") else None
        if "layout_type" in payload:
            page.layout_type = payload["layout_type"]
        if "column_splits_norm" in payload and isinstance(payload["column_splits_norm"], list):
            page.column_splits_norm = [int(x) for x in payload["column_splits_norm"]]
        if "section_titles" in payload and isinstance(payload["section_titles"], list):
            page.section_titles = [str(x).strip() for x in payload["section_titles"] if str(x).strip()]
        _invalidate_preview(session)
        result_out["page_index"] = p_idx

    elif tool_name == "upsert_page_regions":
        p_idx = int(payload["page_index"])
        page = next((p for p in doc.pages if p.page_index == p_idx), None)
        if page is None:
            raise ValueError(f"无效 page_index: {p_idx}")
        mode = str(payload.get("mode") or "replace").lower()
        raw_regions = payload.get("regions") or []
        new_regs: list[Any] = []
        base_num = 0 if mode == "replace" else len(page.regions)
        for i, entry in enumerate(raw_regions, start=1):
            poly = qdet._extract_polygon_from_entry(entry)
            if poly is None:
                raise ValueError(f"第 {i} 个区域缺少有效的 polygon 或 bbox")
            rid = str(entry.get("region_id") or f"p{p_idx}_r{base_num + i:02d}")
            bind_id = str(entry.get("bind_id") or f"bind_p{p_idx}_e{base_num + i:02d}").strip()
            reg = qdet.RegionAnnotation(
                region_id=rid,
                page_index=p_idx,
                q_label=str(entry.get("q_label") or f"Q{base_num + i}").strip(),
                bind_id=bind_id,
                root_bind_id=str(entry.get("root_bind_id") or bind_id).strip(),
                parent_bind_id=str(entry["parent_bind_id"]).strip() if entry.get("parent_bind_id") else None,
                category=qdet._coerce_category(entry.get("category")),
                polygon_norm=poly,
                printed_no=str(entry["printed_no"]).strip() if entry.get("printed_no") not in (None, "") else None,
                figure_caption=str(entry["figure_caption"]).strip() if entry.get("figure_caption") not in (None, "") else None,
                shared_scope_hint=str(entry["shared_scope_hint"]).strip() if entry.get("shared_scope_hint") not in (None, "") else None,
                completeness=qdet._coerce_completeness(entry.get("completeness")),
                incomplete_reason=str(entry["incomplete_reason"]).strip() if entry.get("incomplete_reason") else None,
                clipped_edges=[e for e in (entry.get("clipped_edges") or []) if e in ("top", "bottom", "left", "right")],
                missing_refs=[str(x).strip() for x in (entry.get("missing_refs") or []) if str(x).strip()],
                starts_mid_sentence=bool(entry.get("starts_mid_sentence", False)),
                ends_incomplete=bool(entry.get("ends_incomplete", False)),
                first_line_snippet=str(entry.get("first_line_snippet") or "").strip(),
                last_line_snippet=str(entry.get("last_line_snippet") or "").strip(),
            )
            qdet.sync_region_geometry(reg, page.width, page.height)
            new_regs.append(reg)

        if mode == "replace":
            page.regions = new_regs
        else:
            existing_ids = {r.region_id: idx for idx, r in enumerate(page.regions)}
            for r in new_regs:
                if r.region_id in existing_ids:
                    page.regions[existing_ids[r.region_id]] = r
                else:
                    page.regions.append(r)

        qdet.normalize_document(doc)
        _invalidate_preview(session)
        result_out.update({"page_index": p_idx, "region_count": len(page.regions)})

    elif tool_name == "upsert_relations":
        mode = str(payload.get("mode") or "append").lower()
        raw_rels = payload.get("relations") or []
        if mode == "replace":
            doc.relations = []
        for idx, item in enumerate(raw_rels, start=1):
            doc.relations.append(
                qdet.RelationEdge(
                    relation_id=str(item.get("relation_id") or f"rel_{len(doc.relations) + idx:03d}"),
                    type=qdet._coerce_relation_type(item.get("type")),
                    source_bind_id=str(item["source_bind_id"]).strip(),
                    target_bind_id=str(item["target_bind_id"]).strip(),
                    source_region_id=item.get("source_region_id"),
                    target_region_id=item.get("target_region_id"),
                    note=str(item.get("note") or "").strip(),
                )
            )
        qdet.normalize_document(doc)
        _invalidate_preview(session)
        result_out["total_relations"] = len(doc.relations)

    elif tool_name == "render_boundary_strip":
        prev_p = int(payload["prev_page"])
        next_p = int(payload["next_page"])
        imgs = _load_session_images(sdir, session, hmod)
        strip_url = qdet.render_cross_page_boundary_strip(imgs[prev_p], imgs[next_p], doc, prev_p, next_p)
        if not strip_url:
            raise RuntimeError("无法生成跨页边界拼图")
        import base64
        out_path = sdir / "visuals" / f"boundary_p{prev_p}_p{next_p}.jpg"
        out_path.write_bytes(base64.b64decode(strip_url.split(",", 1)[1]))
        result_out["visual_path"] = str(out_path)

    elif tool_name == "link_cross_page":
        merged = 0
        for item in payload.get("merge_continuations") or []:
            ok = qdet.merge_cross_page_bind_ids(
                doc,
                str(item["prev_bind_id"]),
                str(item["next_bind_id"]),
                relation_type=qdet._coerce_relation_type(item.get("relation_type") or "continuation_of"),
                prev_region_id=item.get("prev_region_id"),
                next_region_id=item.get("next_region_id"),
                note=str(item.get("reason") or item.get("note") or ""),
            )
            if ok:
                merged += 1
        for sl in payload.get("shared_links") or []:
            doc.relations.append(
                qdet.RelationEdge(
                    relation_id=f"rel_cps_{len(doc.relations) + 1:03d}",
                    type=qdet._coerce_relation_type(sl.get("relation_type") or "uses_shared_stem"),
                    source_bind_id=str(sl["question_bind_id"]).strip(),
                    target_bind_id=str(sl["material_bind_id"]).strip(),
                    cross_page=True,
                    note=str(sl.get("reason") or "跨页公共题干关联"),
                )
            )
        for inc in payload.get("mark_incomplete") or []:
            t_bid = str(inc["bind_id"]).strip()
            comp = qdet._coerce_completeness(inc["completeness"])
            reason = str(inc.get("reason") or "").strip() or None
            for p in doc.pages:
                for r in p.regions:
                    if r.bind_id == t_bid:
                        r.completeness = comp
                        r.incomplete_reason = reason
        qdet.normalize_document(doc)
        _invalidate_preview(session)
        result_out["merged_count"] = merged

    elif tool_name == "render_and_verify":
        enable_pixel_audit = bool(payload.get("enable_pixel_audit", True))
        imgs = _load_session_images(sdir, session, hmod)
        qdet.run_global_completeness_audit(doc)
        qdet.normalize_document(doc)
        val = qdet.validate_question_document(doc, images=imgs if enable_pixel_audit else None)

        vis_dir = sdir / "visuals"
        vis_dir.mkdir(parents=True, exist_ok=True)
        rev = int(session.get("preview_revision", 0)) + 1
        macro_path = vis_dir / f"overview_macro_rev{rev}.jpg"
        fine_path = vis_dir / f"overview_fine_rev{rev}.jpg"
        mg = qdet.render_overview_grid_pil(imgs, doc, mode="macro")
        fg = qdet.render_overview_grid_pil(imgs, doc, mode="fine")
        if mg is not None:
            mg.save(macro_path, format="JPEG", quality=92)
        if fg is not None:
            fg.save(fine_path, format="JPEG", quality=92)

        page_verify_paths: list[str] = []
        for idx, img_in in enumerate(imgs):
            pv_im = qdet.render_page_overlay_pil(img_in, doc, idx, mode="verify", max_side=1500)
            if pv_im is not None:
                pv_path = vis_dir / f"page_{idx:02d}_verify_rev{rev}.jpg"
                pv_im.save(pv_path, format="JPEG", quality=90)
                page_verify_paths.append(str(pv_path))

        session["preview_revision"] = rev
        session["preview_content_revision"] = int(session.get("content_revision", 0))
        result_out.update(
            {
                "preview_revision": rev,
                "pixel_audit_enabled": enable_pixel_audit,
                "overview_macro_path": str(macro_path) if mg is not None else None,
                "overview_fine_path": str(fine_path) if fg is not None else None,
                "page_verify_paths": page_verify_paths,
                "validation": val.model_dump(),
            }
        )

    elif tool_name == "confirm_visual_review":
        rev = int(payload.get("preview_revision", -1))
        conclusion = str(payload.get("conclusion") or "").strip()
        if not conclusion:
            raise ValueError("confirm_visual_review 必须提供非空的看图检查结论 conclusion")
        cur_rev = int(session.get("preview_revision", 0))
        if cur_rev <= 0 or rev != cur_rev:
            raise ValueError(f"preview_revision 不匹配（当前最新为 {cur_rev}，提交为 {rev}）")
        if int(session.get("preview_content_revision", -1)) != int(session.get("content_revision", 0)):
            raise ValueError("标注内容在最新渲染后发生变更，请先重新调用 render_and_verify 并看图")
        session["visual_review_confirmed_revision"] = rev
        session["visual_review_conclusion"] = conclusion
        if isinstance(payload.get("checked_pages"), list):
            session["visual_review_checked_pages"] = [int(p) for p in payload["checked_pages"]]
        if "checked_cross_page" in payload:
            session["visual_review_checked_cross_page"] = bool(payload["checked_cross_page"])
        result_out.update(
            {
                "confirmed_revision": rev,
                "conclusion": conclusion,
                "checked_pages": session.get("visual_review_checked_pages"),
                "checked_cross_page": session.get("visual_review_checked_cross_page"),
            }
        )

    elif tool_name == "finish":
        qdet.normalize_document(doc)
        val = qdet.validate_question_document(doc)
        missing: list[str] = []
        if not val.passed:
            missing.append(f"存在 {val.error_count} 个校验 error，请先修复")
        cur_rev = int(session.get("preview_revision", 0))
        if cur_rev <= 0 or int(session.get("preview_content_revision", -1)) != int(session.get("content_revision", 0)):
            missing.append("尚未对当前版本执行 render_and_verify")
        if session.get("visual_review_confirmed_revision") != cur_rev:
            missing.append("尚未对最新 preview_revision 提交 confirm_visual_review")
        if missing:
            print(json.dumps({"ok": False, "missing": missing, "validation": val.model_dump()}, ensure_ascii=False, indent=2))
            return 2
        session["finished"] = True
        result_out["validation"] = val.model_dump()

    session["document"] = doc.model_dump()
    session.setdefault("events", []).append({"ts": time.time(), "op": tool_name})
    _write_session(sdir, session)
    print(json.dumps(result_out, ensure_ascii=False, indent=2))
    return 0


def cmd_review(args: argparse.Namespace, root: Path) -> int:
    qdet, _ = _load_backend(root)
    sdir, session = _read_session(args.session)
    doc = qdet.QuestionDetectionDocument.model_validate(session["document"])
    val = qdet.validate_question_document(doc)
    ready = bool(session.get("finished")) and val.passed
    missing: list[str] = []
    if not val.passed:
        missing.append(f"{val.error_count} 个校验 error")
    if session.get("visual_review_confirmed_revision") != session.get("preview_revision") or not session.get("preview_revision"):
        missing.append("未完成最新看图确认")
    if not session.get("finished"):
        missing.append("未调用 finish")
    print(
        json.dumps(
            {
                "session_dir": str(sdir),
                "ready": ready,
                "finished": bool(session.get("finished")),
                "missing": missing,
                "validation": val.model_dump(),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if ready else 2


def cmd_export(args: argparse.Namespace, root: Path) -> int:
    qdet, hmod = _load_backend(root)
    backend_dir = str(root / "backend")
    if backend_dir not in sys.path:
        sys.path.insert(0, backend_dir)
    import batch_question_det as bq

    sdir, session = _read_session(args.session)
    if not session.get("finished") and not args.allow_partial:
        raise RuntimeError("会话尚未 finish；若需导出部分结果请显式传 --allow-partial")
    if args.allow_partial and args.status == "done":
        raise ValueError("部分导出 (--allow-partial) 不能设置 --status done")

    doc = qdet.QuestionDetectionDocument.model_validate(session["document"])
    qdet.normalize_document(doc)
    val = qdet.validate_question_document(doc)
    imgs = _load_session_images(sdir, session, hmod)
    studio_project = qdet.to_studio_project(doc, imgs, status=args.status)
    out_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else sdir / "export"
    outputs = bq.save_outputs(
        out_dir,
        doc=doc,
        validation=val,
        images=imgs,
        studio_project=studio_project,
        render_crops=args.render_crops,
    )
    print(json.dumps({"ok": True, "outputs": outputs, "validation": val.model_dump()}, ensure_ascii=False, indent=2))
    return 0


def cmd_upload(args: argparse.Namespace, root: Path) -> int:
    import httpx

    src = Path(args.source).expanduser().resolve()
    proj_path = src if src.is_file() else (src / "project.json" if (src / "project.json").is_file() else src / "export" / "project.json")
    if not proj_path.is_file():
        raise FileNotFoundError(f"未找到 project.json，请先运行 export: {src}")
    incoming = json.loads(proj_path.read_text(encoding="utf-8"))
    if not incoming.get("questionDocument") or incoming.get("task") not in (None, "question-det"):
        raise ValueError("请上传包含 questionDocument 的试卷框题项目")
    incoming["task"] = "question-det"
    if incoming.pop("questionProjection", False):
        for image in incoming["images"]:
            image.update(elements=[], expressions=[])
    base_api = args.api_url.rstrip("/")
    with httpx.Client(timeout=60.0) as client:
        if getattr(args, "workspace_id", None):
            endpoint = f"{base_api}/workspaces/{args.workspace_id}"
            resp = client.put(endpoint, json=incoming)
            resp.raise_for_status()
            print(json.dumps({"ok": True, "uploaded": True, "mode": "workspace_update", "response": resp.json()}, ensure_ascii=False, indent=2))
            return 0
        if getattr(args, "as_workspace", False):
            endpoint = f"{base_api}/workspaces"
            resp = client.post(
                endpoint,
                json={"task": "question-det", "name": incoming.get("name", "试卷套"), "project": incoming},
            )
            resp.raise_for_status()
            print(json.dumps({"ok": True, "uploaded": True, "mode": "workspace_create", "response": resp.json()}, ensure_ascii=False, indent=2))
            return 0

        endpoint = base_api + "/projects/question-det"
        if args.merge_remote:
            cur = client.get(endpoint)
            if cur.status_code != 404:
                cur.raise_for_status()
                remote = cur.json()
                inc_ids = {im["id"] for im in incoming["images"]}
                kept = [im for im in remote["images"] if im["id"] not in inc_ids]
                incoming["images"].extend(kept)
        resp = client.put(endpoint, json=incoming)
        resp.raise_for_status()
        print(json.dumps({"ok": True, "uploaded": True, "mode": "legacy_project", "response": resp.json()}, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--project-root", default=argparse.SUPPRESS)
    common.add_argument("--python", default=argparse.SUPPRESS)
    parser = argparse.ArgumentParser(description=__doc__, parents=[common])
    subs = parser.add_subparsers(dest="command", required=True)

    subs.add_parser("check", parents=[common])

    init_p = subs.add_parser("init", parents=[common])
    init_p.add_argument("inputs", nargs="+", help="图片目录、多张有序图片路径或 .txt 清单")
    init_p.add_argument("--output-dir", required=True)
    init_p.add_argument("--document-name", default="多页题目框选文档")

    tool_p = subs.add_parser("tool", parents=[common])
    tool_p.add_argument("session")
    tool_p.add_argument("--name", required=True, choices=TOOLS)
    grp = tool_p.add_mutually_exclusive_group()
    grp.add_argument("--args-file")
    grp.add_argument("--args")

    rev_p = subs.add_parser("review", parents=[common])
    rev_p.add_argument("session")

    exp_p = subs.add_parser("export", parents=[common])
    exp_p.add_argument("session")
    exp_p.add_argument("--output-dir", default="")
    exp_p.add_argument("--render-crops", action="store_true")
    exp_p.add_argument("--allow-partial", action="store_true")
    exp_p.add_argument("--status", choices=("annotating", "done"), default="annotating")

    up_p = subs.add_parser("upload", parents=[common])
    up_p.add_argument("source")
    up_p.add_argument("--api-url", default="http://127.0.0.1:8174/api")
    up_p.add_argument("--merge-remote", action="store_true")
    up_p.add_argument("--as-workspace", action="store_true", help="创建为独立的试卷套工作区 (POST /api/workspaces)")
    up_p.add_argument("--workspace-id", default="", help="更新指定的试卷套工作区 ID (PUT /api/workspaces/<id>)")
    return parser


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(raw_argv)
    try:
        root = find_project_root(getattr(args, "project_root", None))
        reexec_code = maybe_reexec(args, root, raw_argv)
        if reexec_code is not None:
            return reexec_code

        if args.command == "check":
            return cmd_check(root)
        if args.command == "init":
            return cmd_init(args, root)
        if args.command == "tool":
            return cmd_tool(args, root)
        if args.command == "review":
            return cmd_review(args, root)
        if args.command == "export":
            return cmd_export(args, root)
        if args.command == "upload":
            return cmd_upload(args, root)
        return 2
    except Exception as exc:
        print(
            json.dumps(
                {"ok": False, "skill": "question-det", "error": str(exc), "primary_model": "current_agent"},
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
