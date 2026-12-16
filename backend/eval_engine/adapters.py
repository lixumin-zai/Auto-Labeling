"""Read-only target ingestion adapters for Grounding ($auto-label) and Question-Det ($question-det).

Supports plugin sessions, export directories, standalone JSONs, ZIP archives, and in-memory
Studio workspace/project payloads without ever mutating the evaluated target directory.
Separates original annotator self-review claims into a blind-audit vault to prevent confirmation bias.
"""
from __future__ import annotations

import base64
import io
import json
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from PIL import Image

from .taxonomy import EvalTask

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from core.image_io import ImageInput, normalize_exif_orientation  # noqa: E402
from core.storage import get_asset_store  # noqa: E402
import question_det as qdet  # noqa: E402
from refdet import QUERY_TYPE_SPECS as QUERY_SPECS  # noqa: E402

CATEGORY_LABEL_TO_KEY: dict[str, str] = {}
for _spec in QUERY_SPECS:
    CATEGORY_LABEL_TO_KEY[_spec.key] = _spec.key
    CATEGORY_LABEL_TO_KEY[_spec.label] = _spec.key
CATEGORY_LABEL_TO_KEY.update(
    {
        "无目标": "no_target",
        "拒识": "no_target",
        "无目标 / 拒识": "no_target",
        "文本": "text",
        "文本指代": "text_ref",
        "基础类别": "basic_category",
        "空间与方位": "spatial",
        "序数": "ordinal",
        "状态": "state",
        "部件级指代": "part",
        "点": "point",
        "线": "line",
    }
)


@dataclass
class NormalizedGroundingElement:
    element_id: str
    name: str
    color: str
    geometry: str  # "point" | "line" | "region"
    shapes: list[dict[str, Any]]
    mask_rel_path: str | None = None
    mask_bytes: bytes | None = None


@dataclass
class NormalizedGroundingExpression:
    query_id: str
    query_type: str
    category: str
    text: str
    element_ids: list[str]
    executed_tools: list[str] = field(default_factory=list)


@dataclass
class NormalizedGroundingImage:
    image_id: str
    file_name: str
    width: int
    height: int
    status: str = "annotating"
    description: str = ""
    image_bytes: bytes | None = None
    image_mime: str = "image/jpeg"
    image_path: str | None = None
    elements: list[NormalizedGroundingElement] = field(default_factory=list)
    expressions: list[NormalizedGroundingExpression] = field(default_factory=list)
    active_query_types: list[str] = field(default_factory=list)
    contract_issues: list[dict[str, Any]] = field(default_factory=list)

    def open_pil(self) -> Image.Image | None:
        if self.image_bytes:
            try:
                return Image.open(io.BytesIO(self.image_bytes)).convert("RGB")
            except Exception:
                return None
        if self.image_path and Path(self.image_path).is_file():
            try:
                raw = Path(self.image_path).read_bytes()
                raw, _ = _norm_img_bytes(raw, Path(self.image_path).name)
                return Image.open(io.BytesIO(raw)).convert("RGB")
            except Exception:
                return None
        return None


@dataclass
class BlindAuditVault:
    """Segregated storage for original annotator self-review claims (hidden during L2 visual audit)."""

    has_original_ack: bool = False
    original_claimed_pass: bool | None = None
    original_summary: str = ""
    original_validation_errors: int | None = None
    original_validation_warnings: int | None = None
    original_issue_codes: list[str] = field(default_factory=list)
    finished_flag: bool | None = None
    revision_integrity_pass: bool | None = None
    revision_details: dict[str, Any] = field(default_factory=dict)


@dataclass
class NormalizedEvalTarget:
    task: EvalTask
    source_path: str
    source_type: str
    name: str
    # Grounding payload
    grounding_images: list[NormalizedGroundingImage] = field(default_factory=list)
    # Question-det payload
    qdet_doc: qdet.QuestionDetectionDocument | None = None
    qdet_images: list[ImageInput] = field(default_factory=list)
    # Metadata & blinding
    trace_meta: dict[str, Any] = field(default_factory=dict)
    blind_vault: BlindAuditVault = field(default_factory=BlindAuditVault)
    contract_issues: list[dict[str, Any]] = field(default_factory=list)


def _guess_mime(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    return {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".gif": "image/gif",
    }.get(ext, "image/jpeg")


def _norm_img_bytes(raw: bytes, filename: str) -> tuple[bytes, str]:
    out_bytes, out_mime, _ = normalize_exif_orientation(raw, _guess_mime(filename))
    return out_bytes, out_mime


def _decode_data_url(data_url: str | None) -> tuple[bytes | None, str]:
    if not data_url or not isinstance(data_url, str) or "," not in data_url:
        return None, "image/jpeg"
    header, b64 = data_url.split(",", 1)
    mime = "image/jpeg"
    if header.startswith("data:") and ";" in header:
        mime = header[5 : header.index(";")]
    try:
        return base64.b64decode(b64), mime
    except Exception:
        return None, mime


def _resolve_asset_bytes(asset_id: str | None, asset_url: str | None = None) -> tuple[bytes | None, str]:
    aid = asset_id
    if not aid and isinstance(asset_url, str) and "/assets/" in asset_url:
        tail = asset_url.split("/assets/", 1)[1].split("/", 1)[0].split("?", 1)[0].strip()
        if tail:
            aid = tail
    if not aid:
        return None, "image/jpeg"
    try:
        store = get_asset_store()
        res = store.get_bytes(aid)
        if res is not None:
            return res[0], res[1]
    except Exception:
        pass
    return None, "image/jpeg"


def _infer_element_geometry(shapes: list[dict[str, Any]]) -> str:
    for s in shapes:
        kind = str(s.get("kind") or "")
        if kind == "point":
            return "point"
        if kind == "line":
            return "line"
    return "region"


def _normalize_query_key(raw_cat: str | None) -> tuple[str, str]:
    text = str(raw_cat or "").strip()
    key = CATEGORY_LABEL_TO_KEY.get(text)
    if key:
        label = next((s.label for s in QUERY_SPECS if s.key == key), text)
        return key, label
    return text or "unknown", text or "未知类别"


def _detect_task_from_json(data: dict[str, Any]) -> EvalTask | None:
    if data.get("schema") == "question_det_plugin_session_v1":
        return "question-det"
    if "pages" in data and "entities" in data and "relations" in data:
        return "question-det"
    if data.get("task") == "question-det" or data.get("questionDocument"):
        return "question-det"
    if data.get("task") in ("grounding", "referring_segmentation"):
        return "grounding"
    if "state" in data and isinstance(data.get("state"), dict) and "planned_queries" in data["state"]:
        return "grounding"
    if "images" in data and isinstance(data["images"], list):
        if data["images"] and ("expressions" in data["images"][0] or "elements" in data["images"][0]):
            return "grounding"
    return None


def detect_target_task(target: str | Path | dict[str, Any]) -> EvalTask:
    if isinstance(target, dict):
        t = _detect_task_from_json(target)
        if t:
            return t
        raise ValueError("无法从内存字典自动识别任务类型，请显式指定 task='grounding' 或 'question-det'")

    p = Path(target).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"待评估路径不存在: {p}")

    if p.is_file():
        if p.suffix.lower() == ".zip":
            with zipfile.ZipFile(p, "r") as zf:
                names = set(zf.namelist())
                if "questions.json" in names:
                    return "question-det"
                if "annotations.json" in names:
                    return "grounding"
                if "project.json" in names:
                    proj = json.loads(zf.read("project.json").decode("utf-8"))
                    t = _detect_task_from_json(proj)
                    if t:
                        return t
            raise ValueError(f"无法识别 ZIP 任务类型: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        t = _detect_task_from_json(data)
        if t:
            return t
        raise ValueError(f"无法识别 JSON 文件任务类型: {p}")

    # Directory detection
    if (p / "questions.json").is_file() or (p / "export" / "questions.json").is_file():
        return "question-det"
    if (p / "session.json").is_file():
        sess = json.loads((p / "session.json").read_text(encoding="utf-8"))
        t = _detect_task_from_json(sess)
        if t:
            return t
    if (p / "annotations.json").is_file():
        return "grounding"
    if (p / "project.json").is_file():
        proj = json.loads((p / "project.json").read_text(encoding="utf-8"))
        t = _detect_task_from_json(proj)
        if t:
            return t
    raise ValueError(f"无法从目录自动识别任务类型（未找到 session.json / questions.json / annotations.json / project.json）: {p}")


def _extract_grounding_from_studio_images(
    images_payload: list[dict[str, Any]],
    *,
    base_dir: Path | None = None,
    zip_file: zipfile.ZipFile | None = None,
    tool_map_by_query: dict[str, list[str]] | None = None,
    active_query_types: list[str] | None = None,
) -> list[NormalizedGroundingImage]:
    out: list[NormalizedGroundingImage] = []
    for idx, raw_img in enumerate(images_payload):
        image_id = str(raw_img.get("id") or f"img-{idx:03d}")
        file_name = str(raw_img.get("file_name") or raw_img.get("name") or f"image_{idx}.jpg")
        width = int(raw_img.get("width") or 0)
        height = int(raw_img.get("height") or 0)
        status = str(raw_img.get("status") or "annotating")
        description = str(raw_img.get("description") or "")
        contract_issues: list[dict[str, Any]] = []

        img_bytes: bytes | None = None
        img_mime = "image/jpeg"
        img_path: str | None = None

        if raw_img.get("dataUrl"):
            img_bytes, img_mime = _decode_data_url(raw_img.get("dataUrl"))
        elif raw_img.get("assetId") or raw_img.get("assetUrl"):
            img_bytes, img_mime = _resolve_asset_bytes(raw_img.get("assetId"), raw_img.get("assetUrl"))

        if img_bytes is None and base_dir is not None:
            candidates = [
                base_dir / file_name,
                base_dir / "source.jpg",
                base_dir / "source.png",
                base_dir / "source.jpeg",
                base_dir / "source.webp",
                base_dir / "image.png",
                base_dir / "image.jpg",
                base_dir.parent / file_name,
            ]
            for cand in candidates:
                if cand.is_file():
                    raw_b = cand.read_bytes()
                    raw_b, img_mime = _norm_img_bytes(raw_b, cand.name)
                    img_bytes = raw_b
                    img_path = str(cand)
                    break

        if img_bytes is not None and (width <= 0 or height <= 0):
            try:
                with Image.open(io.BytesIO(img_bytes)) as im:
                    width, height = im.size
            except Exception:
                pass

        if img_bytes is None and img_path is None:
            contract_issues.append(
                {
                    "code": "G-PRO-01",
                    "severity": "S1",
                    "message": f"图像 {file_name} ({image_id}) 未找到可读原图字节或路径，像素级探针已降级跳过",
                }
            )

        elements: list[NormalizedGroundingElement] = []
        for raw_el in raw_img.get("elements") or []:
            el_id = str(raw_el.get("id") or "")
            shapes = list(raw_el.get("shapes") or [])
            mask_rel = raw_el.get("mask")
            mask_bytes: bytes | None = None
            if mask_rel:
                if zip_file is not None and mask_rel in zip_file.namelist():
                    mask_bytes = zip_file.read(mask_rel)
                elif base_dir is not None:
                    mp = base_dir / str(mask_rel)
                    if mp.is_file():
                        mask_bytes = mp.read_bytes()
                    else:
                        contract_issues.append(
                            {
                                "code": "G-PRO-01",
                                "severity": "S0",
                                "item_id": el_id,
                                "message": f"图元 {raw_el.get('name') or el_id} 引用的 Mask 文件缺失: {mask_rel}",
                            }
                        )
            elements.append(
                NormalizedGroundingElement(
                    element_id=el_id,
                    name=str(raw_el.get("name") or el_id),
                    color=str(raw_el.get("color") or "#10b981"),
                    geometry=_infer_element_geometry(shapes),
                    shapes=shapes,
                    mask_rel_path=str(mask_rel) if mask_rel else None,
                    mask_bytes=mask_bytes,
                )
            )

        expressions: list[NormalizedGroundingExpression] = []
        for e_idx, raw_ex in enumerate(raw_img.get("expressions") or []):
            qid = str(raw_ex.get("query_id") or raw_ex.get("id") or f"q{e_idx + 1}")
            qkey, qlabel = _normalize_query_key(raw_ex.get("query_type") or raw_ex.get("category"))
            el_ids = [str(x) for x in (raw_ex.get("elementIds") or raw_ex.get("element_ids") or [])]
            tools = list((tool_map_by_query or {}).get(qid, []))
            expressions.append(
                NormalizedGroundingExpression(
                    query_id=qid,
                    query_type=qkey,
                    category=qlabel,
                    text=str(raw_ex.get("text") or raw_ex.get("query") or ""),
                    element_ids=el_ids,
                    executed_tools=tools,
                )
            )

        out.append(
            NormalizedGroundingImage(
                image_id=image_id,
                file_name=file_name,
                width=width,
                height=height,
                status=status,
                description=description,
                image_bytes=img_bytes,
                image_mime=img_mime,
                image_path=img_path,
                elements=elements,
                expressions=expressions,
                active_query_types=list(active_query_types or [s.key for s in QUERY_SPECS]),
                contract_issues=contract_issues,
            )
        )
    return out


def _load_grounding_from_session(session_dir: Path, sess: dict[str, Any]) -> NormalizedEvalTarget:
    state = sess.get("state") or {}
    img_raw = state.get("image") or {}
    img_bytes, img_mime = _decode_data_url(img_raw.get("data_url"))
    img_path: str | None = None
    src_rel = sess.get("source_image")
    if src_rel and (session_dir / str(src_rel)).is_file():
        img_path = str(session_dir / str(src_rel))
        if img_bytes is None:
            raw_b = Path(img_path).read_bytes()
            img_bytes, img_mime = _norm_img_bytes(raw_b, Path(img_path).name)

    # Extract per-query executed tools from session grounded state
    tool_map: dict[str, list[str]] = {}
    grounded_dict = state.get("grounded") or {}
    for qid, gval in grounded_dict.items():
        if isinstance(gval, dict):
            tools = [str(t.get("executed_tool") or "unknown") for t in (gval.get("targets") or []) if isinstance(t, dict)]
            tool_map[str(qid)] = tools

    # Prefer annotations.json or project.json if present for full mask/studio sync check; otherwise reconstruct from state
    images: list[NormalizedGroundingImage] = []
    contract_issues: list[dict[str, Any]] = []
    active_keys = list((sess.get("config") or {}).get("query_types") or [s.key for s in QUERY_SPECS])

    ann_path = session_dir / "annotations.json"
    proj_path = session_dir / "project.json"
    if ann_path.is_file():
        ann = json.loads(ann_path.read_text(encoding="utf-8"))
        images = _extract_grounding_from_studio_images(
            ann.get("images") or [],
            base_dir=session_dir,
            tool_map_by_query=tool_map,
            active_query_types=active_keys,
        )
        # Attach source bytes from session if annotations.json omitted dataUrl
        if images and images[0].image_bytes is None and img_bytes is not None:
            images[0].image_bytes = img_bytes
            images[0].image_mime = img_mime
            images[0].image_path = img_path
        # Align query_ids back to q1/q2 if planned_queries match text order
        planned = state.get("planned_queries") or []
        if images and planned and len(images[0].expressions) == len(planned):
            text_to_qid = {(str(p.get("query") or "").strip(), str(p.get("query_type") or "")): str(p.get("query_id") or "") for p in planned}
            for ex in images[0].expressions:
                matched_qid = text_to_qid.get((ex.text.strip(), ex.query_type))
                if matched_qid:
                    ex.query_id = matched_qid
                    if matched_qid in tool_map:
                        ex.executed_tools = tool_map[matched_qid]
    elif proj_path.is_file():
        proj = json.loads(proj_path.read_text(encoding="utf-8"))
        images = _extract_grounding_from_studio_images(
            proj.get("images") or [],
            base_dir=session_dir,
            tool_map_by_query=tool_map,
            active_query_types=active_keys,
        )
    else:
        # Build directly from session state.grounded + state.planned_queries
        width = int(img_raw.get("width") or 0)
        height = int(img_raw.get("height") or 0)
        image_id = str(img_raw.get("image_id") or "session-img-0")
        file_name = str(img_raw.get("name") or src_rel or "source.jpg")
        elements: list[NormalizedGroundingElement] = []
        expressions: list[NormalizedGroundingExpression] = []
        sig_to_el: dict[str, str] = {}

        def _target_sig(t: dict[str, Any]) -> str:
            return json.dumps(
                {
                    "g": t.get("geometry"),
                    "p": t.get("point"),
                    "pts": t.get("points"),
                    "lk": t.get("line_kind"),
                    "polys": t.get("polygons"),
                    "holes": t.get("polygon_holes"),
                },
                sort_keys=True,
            )

        el_counter = 0
        for p_item in state.get("planned_queries") or []:
            qid = str(p_item.get("query_id") or "")
            qkey, qlabel = _normalize_query_key(p_item.get("query_type"))
            qtext = str(p_item.get("query") or "")
            g_entry = grounded_dict.get(qid)
            el_ids: list[str] = []
            tools: list[str] = []
            if isinstance(g_entry, dict):
                for tgt in g_entry.get("targets") or []:
                    tools.append(str(tgt.get("executed_tool") or "unknown"))
                    sig = _target_sig(tgt)
                    if sig in sig_to_el:
                        el_id = sig_to_el[sig]
                    else:
                        el_counter += 1
                        el_id = f"el_{el_counter:03d}"
                        sig_to_el[sig] = el_id
                        geom = str(tgt.get("geometry") or "region")
                        shapes: list[dict[str, Any]] = []
                        if geom == "point" and tgt.get("point"):
                            pt = tgt["point"]
                            shapes.append({"kind": "point", "operation": "add", "point": {"x": float(pt[0]), "y": float(pt[1])}})
                        elif geom == "line" and tgt.get("points"):
                            shapes.append(
                                {
                                    "kind": "line",
                                    "operation": "add",
                                    "lineKind": str(tgt.get("line_kind") or "segment"),
                                    "points": [{"x": float(p[0]), "y": float(p[1])} for p in tgt["points"]],
                                }
                            )
                        else:
                            polys = tgt.get("polygons") or []
                            holes_list = tgt.get("polygon_holes") or []
                            for pi, poly in enumerate(polys):
                                shapes.append(
                                    {
                                        "kind": "polygon",
                                        "operation": "add",
                                        "points": [{"x": float(p[0]), "y": float(p[1])} for p in poly],
                                    }
                                )
                                if pi < len(holes_list):
                                    for h in holes_list[pi] or []:
                                        shapes.append(
                                            {
                                                "kind": "polygon",
                                                "operation": "subtract",
                                                "points": [{"x": float(p[0]), "y": float(p[1])} for p in h],
                                            }
                                        )
                        elements.append(
                            NormalizedGroundingElement(
                                element_id=el_id,
                                name=str(tgt.get("label") or f"目标 {el_counter}"),
                                color="#10b981",
                                geometry=geom,
                                shapes=shapes,
                            )
                        )
                    el_ids.append(el_id)
            expressions.append(
                NormalizedGroundingExpression(
                    query_id=qid,
                    query_type=qkey,
                    category=qlabel,
                    text=qtext,
                    element_ids=el_ids,
                    executed_tools=tools,
                )
            )

        desc_obj = state.get("description") or {}
        desc_text = str(desc_obj.get("summary") or "")
        images = [
            NormalizedGroundingImage(
                image_id=image_id,
                file_name=file_name,
                width=width,
                height=height,
                status="done" if sess.get("finished") else "annotating",
                description=desc_text,
                image_bytes=img_bytes,
                image_mime=img_mime,
                image_path=img_path,
                elements=elements,
                expressions=expressions,
                active_query_types=active_keys,
            )
        ]

    # Blind audit vault (revision integrity + original self-review claim)
    content_rev = sess.get("content_revision")
    preview_rev = sess.get("preview_revision")
    visual_ack = sess.get("visual_ack") if isinstance(sess.get("visual_ack"), dict) else None
    ack_rev = visual_ack.get("preview_revision") if visual_ack else None
    latest_verif = sess.get("latest_verification") if isinstance(sess.get("latest_verification"), dict) else None
    finished_flag = bool(
        sess.get("finished")
        or state.get("finished")
        or any(isinstance(ev, dict) and ev.get("tool") == "finish" and ev.get("ok") for ev in (sess.get("events") or []))
    )

    rev_ok = (
        content_rev is not None
        and preview_rev == content_rev
        and ack_rev == preview_rev
        and bool(visual_ack and str(visual_ack.get("summary") or "").strip())
    )
    if finished_flag and not rev_ok:
        contract_issues.append(
            {
                "code": "G-PRO-01",
                "severity": "S0",
                "message": (
                    f"会话已标记 finished=true，但版本一致性校验失败 "
                    f"(content_rev={content_rev}, preview_rev={preview_rev}, ack_rev={ack_rev})"
                ),
            }
        )

    vault = BlindAuditVault(
        has_original_ack=bool(visual_ack),
        original_claimed_pass=bool(finished_flag and visual_ack and (latest_verif or {}).get("error_count", 0) == 0),
        original_summary=str((visual_ack or {}).get("summary") or ""),
        original_validation_errors=int(latest_verif.get("error_count")) if latest_verif and "error_count" in latest_verif else None,
        original_validation_warnings=int(latest_verif.get("warning_count")) if latest_verif and "warning_count" in latest_verif else None,
        original_issue_codes=[str(i.get("code") or "") for i in (latest_verif or {}).get("issues") or [] if isinstance(i, dict)],
        finished_flag=finished_flag,
        revision_integrity_pass=rev_ok,
        revision_details={
            "content_revision": content_rev,
            "preview_revision": preview_rev,
            "ack_revision": ack_rev,
            "finished": finished_flag,
        },
    )

    trace_meta: dict[str, Any] = {
        "primary_model": sess.get("primary_model"),
        "plugin_version": sess.get("plugin_version"),
        "events_count": len(sess.get("events") or []),
        "tool_counts": {},
        "cost_cny": None,
    }
    for ev in sess.get("events") or []:
        if isinstance(ev, dict):
            tname = str(ev.get("tool") or ev.get("action") or "event")
            trace_meta["tool_counts"][tname] = trace_meta["tool_counts"].get(tname, 0) + 1
    if (session_dir / "trace.json").is_file():
        try:
            tr = json.loads((session_dir / "trace.json").read_text(encoding="utf-8"))
            if isinstance(tr.get("cost"), dict) and tr["cost"].get("total_cost") is not None:
                trace_meta["cost_cny"] = float(tr["cost"]["total_cost"])
        except Exception:
            pass

    return NormalizedEvalTarget(
        task="grounding",
        source_path=str(session_dir),
        source_type="plugin_session",
        name=str(sess.get("project_name") or session_dir.name),
        grounding_images=images,
        trace_meta=trace_meta,
        blind_vault=vault,
        contract_issues=contract_issues,
    )


def _load_qdet_images_from_sources(
    doc: qdet.QuestionDetectionDocument,
    *,
    base_dir: Path | None = None,
    page_files: list[dict[str, Any]] | None = None,
    studio_images: list[dict[str, Any]] | None = None,
    zip_file: zipfile.ZipFile | None = None,
) -> tuple[list[ImageInput], list[dict[str, Any]]]:
    images_out: list[ImageInput] = []
    issues: list[dict[str, Any]] = []
    studio_by_id = {str(im.get("id") or ""): im for im in (studio_images or [])}
    pf_by_idx = {int(pf.get("page_index", -1)): pf for pf in (page_files or [])}

    for page in doc.pages:
        raw_bytes: bytes | None = None
        mime = "image/jpeg"
        # 1) Try session page_files
        pf = pf_by_idx.get(page.page_index)
        if pf and base_dir is not None:
            for cand in [base_dir / str(pf.get("rel_path") or ""), Path(str(pf.get("abs_path") or ""))]:
                if cand.is_file():
                    raw_bytes = cand.read_bytes()
                    raw_bytes, mime = _norm_img_bytes(raw_bytes, cand.name)
                    break
        # 2) Try studio_images (project.json or workspace payload)
        if raw_bytes is None and studio_images:
            st = studio_by_id.get(page.image_id) or (studio_images[page.page_index] if page.page_index < len(studio_images) else None)
            if st:
                if st.get("dataUrl"):
                    raw_bytes, mime = _decode_data_url(st.get("dataUrl"))
                elif st.get("assetId") or st.get("assetUrl"):
                    raw_bytes, mime = _resolve_asset_bytes(st.get("assetId"), st.get("assetUrl"))
        # 3) Try common directory files
        if raw_bytes is None and base_dir is not None:
            search_dirs = [base_dir / "inputs", base_dir, base_dir.parent, base_dir.parent / "inputs"]
            for sdir in search_dirs:
                if not sdir.is_dir():
                    continue
                direct = sdir / page.image_name
                if direct.is_file():
                    raw_bytes = direct.read_bytes()
                    raw_bytes, mime = _norm_img_bytes(raw_bytes, direct.name)
                    break
                for f in sdir.iterdir():
                    if f.is_file() and f.name.endswith(page.image_name):
                        raw_bytes = f.read_bytes()
                        raw_bytes, mime = _norm_img_bytes(raw_bytes, f.name)
                        break
                if raw_bytes is not None:
                    break
        # 4) Try zip archive
        if raw_bytes is None and zip_file is not None:
            for zname in zip_file.namelist():
                if zname.endswith(page.image_name):
                    raw_bytes = zip_file.read(zname)
                    raw_bytes, mime = _norm_img_bytes(raw_bytes, Path(zname).name)
                    break

        w, h = page.width, page.height
        data_url = ""
        if raw_bytes is not None:
            try:
                with Image.open(io.BytesIO(raw_bytes)) as im:
                    w, h = im.size
            except Exception:
                pass
            data_url = f"data:{mime};base64,{base64.b64encode(raw_bytes).decode('ascii')}"
        else:
            issues.append(
                {
                    "code": "Q-PRO-01",
                    "severity": "S1",
                    "page_index": page.page_index,
                    "message": f"Page {page.page_index} ({page.image_name}) 原图未找到，像素级墨迹/切字探针已降级跳过",
                }
            )

        images_out.append(
            ImageInput(
                image_id=page.image_id,
                name=page.image_name,
                data_url=data_url,
                width=max(1, int(w)),
                height=max(1, int(h)),
                mime=mime,
            )
        )
    return images_out, issues


def _load_qdet_from_session(session_dir: Path, sess: dict[str, Any]) -> NormalizedEvalTarget:
    raw_doc = sess.get("document") or {}
    doc = qdet.QuestionDetectionDocument.model_validate(raw_doc)
    doc = qdet.normalize_document(doc)

    # Also inspect export/project.json if session inputs were moved
    studio_images: list[dict[str, Any]] | None = None
    exp_proj = session_dir / "export" / "project.json"
    if exp_proj.is_file():
        try:
            studio_images = json.loads(exp_proj.read_text(encoding="utf-8")).get("images") or []
        except Exception:
            studio_images = None

    qdet_images, img_issues = _load_qdet_images_from_sources(
        doc,
        base_dir=session_dir,
        page_files=sess.get("page_files") or [],
        studio_images=studio_images,
    )

    content_rev = sess.get("content_revision")
    preview_rev = sess.get("preview_revision")
    preview_content_rev = sess.get("preview_content_revision")
    confirmed_rev = sess.get("visual_review_confirmed_revision")
    conclusion = str(sess.get("visual_review_conclusion") or "")
    finished_flag = bool(
        sess.get("finished")
        or state.get("finished")
        or any(isinstance(ev, dict) and ev.get("tool") == "finish" and ev.get("ok") for ev in (sess.get("events") or []))
    )

    rev_ok = (
        content_rev is not None
        and preview_content_rev == content_rev
        and confirmed_rev == preview_rev
        and bool(conclusion.strip())
    )
    contract_issues = list(img_issues)
    if finished_flag and not rev_ok:
        contract_issues.append(
            {
                "code": "Q-PRO-01",
                "severity": "S0",
                "message": (
                    f"试卷框题会话已标记 finished=true，但版本一致性校验失败 "
                    f"(content_rev={content_rev}, preview_content_rev={preview_content_rev}, "
                    f"preview_rev={preview_rev}, confirmed_rev={confirmed_rev})"
                ),
            }
        )

    orig_val: dict[str, Any] = {}
    for cand in [session_dir / "export" / "validation_report.json", session_dir / "validation_report.json"]:
        if cand.is_file():
            try:
                orig_val = json.loads(cand.read_text(encoding="utf-8"))
                break
            except Exception:
                pass

    vault = BlindAuditVault(
        has_original_ack=bool(conclusion.strip()),
        original_claimed_pass=bool(finished_flag and conclusion.strip() and orig_val.get("error_count", 0) == 0),
        original_summary=conclusion,
        original_validation_errors=int(orig_val["error_count"]) if "error_count" in orig_val else None,
        original_validation_warnings=int(orig_val["warning_count"]) if "warning_count" in orig_val else None,
        original_issue_codes=[str(i.get("code") or "") for i in orig_val.get("issues") or [] if isinstance(i, dict)],
        finished_flag=finished_flag,
        revision_integrity_pass=rev_ok,
        revision_details={
            "content_revision": content_rev,
            "preview_content_revision": preview_content_rev,
            "preview_revision": preview_rev,
            "confirmed_revision": confirmed_rev,
            "finished": finished_flag,
        },
    )

    trace_meta: dict[str, Any] = {
        "primary_model": sess.get("primary_model"),
        "events_count": len(sess.get("events") or []),
        "tool_counts": {},
        "cost_cny": None,
    }
    for ev in sess.get("events") or []:
        if isinstance(ev, dict):
            tname = str(ev.get("tool") or ev.get("action") or "event")
            trace_meta["tool_counts"][tname] = trace_meta["tool_counts"].get(tname, 0) + 1

    return NormalizedEvalTarget(
        task="question-det",
        source_path=str(session_dir),
        source_type="plugin_session",
        name=doc.document_name or session_dir.name,
        qdet_doc=doc,
        qdet_images=qdet_images,
        trace_meta=trace_meta,
        blind_vault=vault,
        contract_issues=contract_issues,
    )


def load_eval_target(
    target: str | Path | dict[str, Any],
    *,
    task: EvalTask | Literal["auto"] = "auto",
) -> NormalizedEvalTarget:
    """Read-only ingest of any Grounding or Question-Det session/export/ZIP/JSON/payload."""
    resolved_task: EvalTask = detect_target_task(target) if task == "auto" else task

    # Case 1: In-memory dictionary (API workspace / project / document payload)
    if isinstance(target, dict):
        if resolved_task == "grounding":
            imgs = _extract_grounding_from_studio_images(target.get("images") or [])
            return NormalizedEvalTarget(
                task="grounding",
                source_path="<memory:project>",
                source_type="workspace_payload",
                name=str(target.get("name") or "未命名指代项目"),
                grounding_images=imgs,
            )
        else:
            raw_doc = target.get("questionDocument") if "questionDocument" in target else target
            doc = qdet.normalize_document(qdet.QuestionDetectionDocument.model_validate(raw_doc))
            q_imgs, img_issues = _load_qdet_images_from_sources(
                doc,
                studio_images=target.get("images") if isinstance(target.get("images"), list) else None,
            )
            return NormalizedEvalTarget(
                task="question-det",
                source_path="<memory:exam-set>",
                source_type="workspace_payload",
                name=doc.document_name or str(target.get("name") or "未命名试卷"),
                qdet_doc=doc,
                qdet_images=q_imgs,
                contract_issues=img_issues,
            )

    p = Path(target).expanduser().resolve()

    # Case 2: ZIP archive
    if p.is_file() and p.suffix.lower() == ".zip":
        with zipfile.ZipFile(p, "r") as zf:
            names = set(zf.namelist())
            if resolved_task == "grounding":
                if "project.json" in names:
                    proj = json.loads(zf.read("project.json").decode("utf-8"))
                    ann = json.loads(zf.read("annotations.json").decode("utf-8")) if "annotations.json" in names else None
                    # Merge mask paths from annotations.json into project images if both exist
                    imgs_payload = proj.get("images") or []
                    if ann:
                        ann_by_id = {str(i.get("id")): i for i in ann.get("images") or []}
                        for im in imgs_payload:
                            aim = ann_by_id.get(str(im.get("id")))
                            if aim:
                                amask = {str(e.get("id")): e.get("mask") for e in aim.get("elements") or []}
                                for el in im.get("elements") or []:
                                    if str(el.get("id")) in amask and amask[str(el.get("id"))]:
                                        el["mask"] = amask[str(el.get("id"))]
                    imgs = _extract_grounding_from_studio_images(imgs_payload, zip_file=zf)
                    name = str(proj.get("name") or p.stem)
                else:
                    ann = json.loads(zf.read("annotations.json").decode("utf-8"))
                    imgs = _extract_grounding_from_studio_images(ann.get("images") or [], zip_file=zf)
                    name = p.stem
                return NormalizedEvalTarget(
                    task="grounding",
                    source_path=str(p),
                    source_type="zip_archive",
                    name=name,
                    grounding_images=imgs,
                )
            else:
                qjson = json.loads(zf.read("questions.json").decode("utf-8")) if "questions.json" in names else None
                proj = json.loads(zf.read("project.json").decode("utf-8")) if "project.json" in names else None
                raw_doc = qjson or (proj or {}).get("questionDocument")
                doc = qdet.normalize_document(qdet.QuestionDetectionDocument.model_validate(raw_doc))
                q_imgs, img_issues = _load_qdet_images_from_sources(
                    doc,
                    studio_images=(proj or {}).get("images"),
                    zip_file=zf,
                )
                return NormalizedEvalTarget(
                    task="question-det",
                    source_path=str(p),
                    source_type="zip_archive",
                    name=doc.document_name or p.stem,
                    qdet_doc=doc,
                    qdet_images=q_imgs,
                    contract_issues=img_issues,
                )

    # Case 3: Standalone JSON file
    if p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
        if p.name == "session.json":
            return (
                _load_grounding_from_session(p.parent, data)
                if resolved_task == "grounding"
                else _load_qdet_from_session(p.parent, data)
            )
        if resolved_task == "grounding":
            imgs = _extract_grounding_from_studio_images(data.get("images") or [], base_dir=p.parent)
            return NormalizedEvalTarget(
                task="grounding",
                source_path=str(p),
                source_type="project_json" if "version" in data and data.get("task") else "annotations_json",
                name=str(data.get("name") or p.stem),
                grounding_images=imgs,
            )
        else:
            raw_doc = data.get("questionDocument") if "questionDocument" in data else data
            doc = qdet.normalize_document(qdet.QuestionDetectionDocument.model_validate(raw_doc))
            q_imgs, img_issues = _load_qdet_images_from_sources(
                doc,
                base_dir=p.parent,
                studio_images=data.get("images") if isinstance(data.get("images"), list) else None,
            )
            return NormalizedEvalTarget(
                task="question-det",
                source_path=str(p),
                source_type="questions_json" if "pages" in data else "project_json",
                name=doc.document_name or p.stem,
                qdet_doc=doc,
                qdet_images=q_imgs,
                contract_issues=img_issues,
            )

    # Case 4: Directory (plugin session / export dir / batch dir)
    if (p / "session.json").is_file():
        sess = json.loads((p / "session.json").read_text(encoding="utf-8"))
        if resolved_task == "grounding":
            return _load_grounding_from_session(p, sess)
        return _load_qdet_from_session(p, sess)

    if resolved_task == "grounding":
        proj_p = p / "project.json"
        ann_p = p / "annotations.json"
        trace_meta: dict[str, Any] = {}
        if (p / "summary.json").is_file():
            try:
                sm = json.loads((p / "summary.json").read_text(encoding="utf-8"))
                trace_meta["summary"] = sm
                if isinstance(sm.get("cost"), dict) and sm["cost"].get("total_cost") is not None:
                    trace_meta["cost_cny"] = float(sm["cost"]["total_cost"])
                elif sm.get("total_cost_cny") is not None:
                    trace_meta["cost_cny"] = float(sm["total_cost_cny"])
            except Exception:
                pass
        if proj_p.is_file():
            proj = json.loads(proj_p.read_text(encoding="utf-8"))
            imgs_payload = proj.get("images") or []
            if ann_p.is_file():
                ann = json.loads(ann_p.read_text(encoding="utf-8"))
                ann_by_id = {str(i.get("id")): i for i in ann.get("images") or []}
                for im in imgs_payload:
                    aim = ann_by_id.get(str(im.get("id")))
                    if aim:
                        amask = {str(e.get("id")): e.get("mask") for e in aim.get("elements") or []}
                        for el in im.get("elements") or []:
                            if str(el.get("id")) in amask and amask[str(el.get("id"))]:
                                el["mask"] = amask[str(el.get("id"))]
            imgs = _extract_grounding_from_studio_images(imgs_payload, base_dir=p)
            name = str(proj.get("name") or p.name)
        elif ann_p.is_file():
            ann = json.loads(ann_p.read_text(encoding="utf-8"))
            imgs = _extract_grounding_from_studio_images(ann.get("images") or [], base_dir=p)
            name = p.name
        else:
            raise FileNotFoundError(f"指代目录中未找到 session.json / project.json / annotations.json: {p}")
        return NormalizedEvalTarget(
            task="grounding",
            source_path=str(p),
            source_type="export_dir",
            name=name,
            grounding_images=imgs,
            trace_meta=trace_meta,
        )

    # Question-Det export dir
    q_path = p / "questions.json" if (p / "questions.json").is_file() else p / "export" / "questions.json"
    exp_dir = q_path.parent
    proj_p = exp_dir / "project.json"
    if q_path.is_file():
        qdata = json.loads(q_path.read_text(encoding="utf-8"))
        doc = qdet.normalize_document(qdet.QuestionDetectionDocument.model_validate(qdata))
        studio_imgs = json.loads(proj_p.read_text(encoding="utf-8")).get("images") if proj_p.is_file() else None
    elif (p / "project.json").is_file():
        proj = json.loads((p / "project.json").read_text(encoding="utf-8"))
        doc = qdet.normalize_document(qdet.QuestionDetectionDocument.model_validate(proj["questionDocument"]))
        studio_imgs = proj.get("images")
    else:
        raise FileNotFoundError(f"试卷目录中未找到 session.json / questions.json / project.json: {p}")

    q_imgs, img_issues = _load_qdet_images_from_sources(doc, base_dir=exp_dir, studio_images=studio_imgs)
    trace_meta = {}
    if (exp_dir / "summary.json").is_file():
        try:
            sm = json.loads((exp_dir / "summary.json").read_text(encoding="utf-8"))
            trace_meta["summary"] = sm
            if isinstance(sm.get("cost"), dict) and sm["cost"].get("total_cost") is not None:
                trace_meta["cost_cny"] = float(sm["cost"]["total_cost"])
        except Exception:
            pass
    orig_val = {}
    if (exp_dir / "validation_report.json").is_file():
        try:
            orig_val = json.loads((exp_dir / "validation_report.json").read_text(encoding="utf-8"))
        except Exception:
            pass
    vault = BlindAuditVault(
        original_validation_errors=int(orig_val["error_count"]) if "error_count" in orig_val else None,
        original_validation_warnings=int(orig_val["warning_count"]) if "warning_count" in orig_val else None,
        original_issue_codes=[str(i.get("code") or "") for i in orig_val.get("issues") or [] if isinstance(i, dict)],
    )
    return NormalizedEvalTarget(
        task="question-det",
        source_path=str(p),
        source_type="export_dir",
        name=doc.document_name or p.name,
        qdet_doc=doc,
        qdet_images=q_imgs,
        trace_meta=trace_meta,
        blind_vault=vault,
        contract_issues=img_issues,
    )
