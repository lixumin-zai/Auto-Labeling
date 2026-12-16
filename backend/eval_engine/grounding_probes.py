"""L1 deterministic, pixel, topological, and semantic probes for Grounding ($auto-label).

Computes hierarchical metrics across:
  L1 Object (Element) -> L1 Query -> L2 Image -> L3 Project
"""
from __future__ import annotations

import io
import math
import re
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter, ImageStat

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from core.geometry import (  # noqa: E402
    bbox_area,
    bbox_intersection_area,
    bbox_of_polygon,
    point_in_polygon,
    polygon_area,
    polygon_contains_polygon,
    polygon_self_intersects,
)
from refdet import QUERY_SPEC_BY_KEY  # noqa: E402

from .adapters import NormalizedEvalTarget, NormalizedGroundingElement, NormalizedGroundingImage  # noqa: E402
from .schemas import (  # noqa: E402
    EvalDefect,
    GroundingElementMetric,
    GroundingImageMetric,
    GroundingProjectMetric,
    GroundingQueryMetric,
    HierarchicalMetrics,
    RiskQueueItem,
)
from .taxonomy import SEVERITY_ORDER, TAXONOMY_BY_CODE, Severity  # noqa: E402

ACTIVE_KEYS = set(QUERY_SPEC_BY_KEY.keys())
DEPRECATED_LABELS = {"外观属性", "功能与常识推理", "appearance", "function_commonsense"}


@dataclass
class GroundingProbeResult:
    hierarchical: HierarchicalMetrics
    defects: list[EvalDefect] = field(default_factory=list)
    risk_queue: list[RiskQueueItem] = field(default_factory=list)
    l1_dimension_scores: dict[str, float] = field(default_factory=dict)
    extra_meta: dict[str, Any] = field(default_factory=dict)


def _extract_add_sub_polygons(el: NormalizedGroundingElement) -> tuple[list[list[tuple[float, float]]], list[list[tuple[float, float]]]]:
    adds: list[list[tuple[float, float]]] = []
    subs: list[list[tuple[float, float]]] = []
    for sh in el.shapes:
        if sh.get("kind") != "polygon":
            continue
        pts = [(float(p["x"]), float(p["y"])) for p in (sh.get("points") or []) if "x" in p and "y" in p]
        if len(pts) < 3:
            continue
        if str(sh.get("operation") or "add") == "subtract":
            subs.append(pts)
        else:
            adds.append(pts)
    return adds, subs


def _element_bbox_px(el: NormalizedGroundingElement) -> tuple[float, float, float, float] | None:
    pts: list[tuple[float, float]] = []
    for sh in el.shapes:
        kind = sh.get("kind")
        if kind == "point" and isinstance(sh.get("point"), dict):
            pts.append((float(sh["point"]["x"]), float(sh["point"]["y"])))
        elif kind in ("line", "polygon"):
            for p in sh.get("points") or []:
                if "x" in p and "y" in p:
                    pts.append((float(p["x"]), float(p["y"])))
    if not pts:
        return None
    return bbox_of_polygon(pts)


def _to_bbox_norm(bbox_px: tuple[float, float, float, float] | None, w: int, h: int) -> list[float] | None:
    if bbox_px is None or w <= 0 or h <= 0:
        return None
    return [
        round(max(0.0, min(1000.0, bbox_px[0] * 1000.0 / w)), 1),
        round(max(0.0, min(1000.0, bbox_px[1] * 1000.0 / h)), 1),
        round(max(0.0, min(1000.0, bbox_px[2] * 1000.0 / w)), 1),
        round(max(0.0, min(1000.0, bbox_px[3] * 1000.0 / h)), 1),
    ]


def _is_axis_aligned_rect(poly: list[tuple[float, float]], eps_ratio: float = 0.025) -> bool:
    if len(poly) != 4:
        return False
    bx1, by1, bx2, by2 = bbox_of_polygon(poly)
    bw, bh = max(1.0, bx2 - bx1), max(1.0, by2 - by1)
    area = polygon_area(poly)
    rect_area = bw * bh
    if rect_area <= 0 or abs(area - rect_area) / rect_area > 0.04:
        return False
    tol_x = bw * eps_ratio + 2.0
    tol_y = bh * eps_ratio + 2.0
    for x, y in poly:
        on_x = abs(x - bx1) <= tol_x or abs(x - bx2) <= tol_x
        on_y = abs(y - by1) <= tol_y or abs(y - by2) <= tol_y
        if not (on_x and on_y):
            return False
    return True


def _polygon_perimeter(poly: list[tuple[float, float]]) -> float:
    n = len(poly)
    if n < 2:
        return 0.0
    return sum(math.hypot(poly[(i + 1) % n][0] - poly[i][0], poly[(i + 1) % n][1] - poly[i][1]) for i in range(n))


def _rasterize_element_mask(
    el: NormalizedGroundingElement,
    out_w: int,
    out_h: int,
    orig_w: int,
    orig_h: int,
) -> Image.Image:
    mask = Image.new("L", (out_w, out_h), 0)
    draw = ImageDraw.Draw(mask)
    sx = out_w / max(1.0, float(orig_w))
    sy = out_h / max(1.0, float(orig_h))
    adds, subs = _extract_add_sub_polygons(el)
    for poly in adds:
        pts = [(p[0] * sx, p[1] * sy) for p in poly]
        if len(pts) >= 3:
            draw.polygon(pts, fill=255)
    for hole in subs:
        pts = [(p[0] * sx, p[1] * sy) for p in hole]
        if len(pts) >= 3:
            draw.polygon(pts, fill=0)
    return mask


def _binary_mask_iou(m1: Image.Image, m2: Image.Image) -> float:
    b1 = m1.tobytes()
    b2 = m2.tobytes()
    inter = 0
    union = 0
    for a, b in zip(b1, b2):
        va = a > 127
        vb = b > 127
        if va and vb:
            inter += 1
            union += 1
        elif va or vb:
            union += 1
    return (inter / union) if union > 0 else 1.0


def _compute_edge_alignment(
    grad_bytes: bytes,
    gw: int,
    gh: int,
    orig_w: int,
    orig_h: int,
    adds: list[list[tuple[float, float]]],
    max_grad: float,
) -> tuple[float | None, float | None]:
    """Sample normal profiles along actual polygon edges against Sobel/FIND_EDGES gradient map."""
    if not adds or gw <= 4 or gh <= 4 or max_grad < 8.0:
        return None, None
    sx = gw / max(1.0, float(orig_w))
    sy = gh / max(1.0, float(orig_h))
    inv_scale = max(float(orig_w) / gw, float(orig_h) / gh)

    # Collect up to 64 evenly distributed boundary samples with normals
    samples: list[tuple[float, float, float, float]] = []
    for poly in adds:
        n = len(poly)
        for i in range(n):
            p1 = (poly[i][0] * sx, poly[i][1] * sy)
            p2 = (poly[(i + 1) % n][0] * sx, poly[(i + 1) % n][1] * sy)
            dx, dy = p2[0] - p1[0], p2[1] - p1[1]
            seg_len = math.hypot(dx, dy)
            if seg_len < 1.5:
                continue
            nx, ny = -dy / seg_len, dx / seg_len
            steps = max(1, min(10, int(seg_len / 6.0)))
            for s in range(steps):
                t = (s + 0.5) / steps
                samples.append((p1[0] + dx * t, p1[1] + dy * t, nx, ny))
    if not samples:
        return None, None
    if len(samples) > 72:
        step = len(samples) / 72.0
        samples = [samples[int(i * step)] for i in range(72)]

    align_scores: list[float] = []
    edge_dists_px: list[float] = []
    norm_ref = max(35.0, max_grad * 0.45)

    for px, py, nx, ny in samples:
        best_val = 0.0
        best_off = 4.0
        for off in range(-4, 5):
            xx = int(round(px + nx * off))
            yy = int(round(py + ny * off))
            if 0 <= xx < gw and 0 <= yy < gh:
                val = float(grad_bytes[yy * gw + xx])
                # Slight preference for being right on boundary (off=0)
                weighted = val * (1.0 - 0.06 * abs(off))
                if weighted > best_val:
                    best_val = weighted
                    best_off = abs(float(off))
        align_scores.append(min(1.0, best_val / norm_ref))
        edge_dists_px.append(best_off * inv_scale)

    if not align_scores:
        return None, None
    return round(sum(align_scores) / len(align_scores), 3), round(sum(edge_dists_px) / len(edge_dists_px), 2)


def _distinct_2_score(texts: list[str]) -> float:
    bigrams: list[str] = []
    for t in texts:
        cleaned = re.sub(r"\s+", "", t.strip())
        for i in range(len(cleaned) - 1):
            bigrams.append(cleaned[i : i + 2])
    if not bigrams:
        return 1.0
    return round(len(set(bigrams)) / len(bigrams), 3)


def _max_severity(sevs: list[Severity]) -> Severity | None:
    if not sevs:
        return None
    return max(sevs, key=lambda s: SEVERITY_ORDER[s])


def _size_bucket(area_ratio: float, geom: str) -> str:
    if geom != "region":
        return "point_or_line"
    if area_ratio < 0.005:
        return "tiny"
    if area_ratio < 0.02:
        return "small"
    if area_ratio < 0.15:
        return "medium"
    return "large"


def run_grounding_probes(target: NormalizedEvalTarget) -> GroundingProbeResult:
    """Run all L1 deterministic, pixel, topology, and semantic probes for Grounding."""
    all_elements: list[GroundingElementMetric] = []
    all_queries: list[GroundingQueryMetric] = []
    all_images: list[GroundingImageMetric] = []
    defects: list[EvalDefect] = []
    risk_queue: list[RiskQueueItem] = []
    defect_seq = 0

    def add_defect(
        code: str,
        *,
        message: str,
        scope_level: str,
        severity: Severity | None = None,
        source: str = "l1_probe",
        item_id: str | None = None,
        image_id: str | None = None,
        query_id: str | None = None,
        bbox_norm: list[float] | None = None,
        legacy_code: str | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> EvalDefect:
        nonlocal defect_seq
        defect_seq += 1
        spec = TAXONOMY_BY_CODE.get(code)
        sev = severity or (spec.default_severity if spec else "S2")
        dim = spec.dimension if spec else "D1_localization_geometry"
        rc = spec.default_root_cause if spec else "RC-PERCEPTION"
        d = EvalDefect(
            defect_id=f"def_g_{defect_seq:04d}",
            code=code,
            severity=sev,
            source=source,  # type: ignore[arg-type]
            dimension=dim,
            root_cause=rc,
            scope_level=scope_level,  # type: ignore[arg-type]
            item_id=item_id,
            image_id=image_id,
            query_id=query_id,
            bbox_norm=bbox_norm,
            legacy_code=legacy_code,
            message=message,
            metrics=metrics or {},
        )
        defects.append(d)
        return d

    # Include top-level adapter contract issues
    for ci in target.contract_issues:
        add_defect(
            str(ci.get("code") or "G-PRO-01"),
            severity=ci.get("severity") or "S0",
            source="process",
            scope_level="project",
            item_id=ci.get("item_id"),
            message=str(ci.get("message") or "契约校验异常"),
        )

    cat_acc: dict[str, dict[str, Any]] = {}
    size_acc: dict[str, dict[str, Any]] = {}
    tool_acc: dict[str, dict[str, Any]] = {}

    for img in target.grounding_images:
        img_defects: list[EvalDefect] = []
        for ci in img.contract_issues:
            d = add_defect(
                str(ci.get("code") or "G-PRO-01"),
                severity=ci.get("severity") or "S1",
                source="process",
                scope_level="object" if ci.get("item_id") else "image",
                item_id=ci.get("item_id"),
                image_id=img.image_id,
                message=str(ci.get("message") or "图像契约异常"),
            )
            img_defects.append(d)

        pil_img = img.open_pil()
        gray_img: Image.Image | None = None
        grad_bytes: bytes = b""
        gw = gh = 0
        max_grad = 0.0
        img_has_texture = False

        if pil_img is not None:
            if img.width <= 0 or img.height <= 0:
                img.width, img.height = pil_img.size
            gray_img = pil_img.convert("L")
            try:
                img_std = ImageStat.Stat(gray_img).stddev[0]
                img_has_texture = img_std >= 12.0
            except Exception:
                img_has_texture = False
            # Downsample for fast gradient / IoU mask probes (long side <= 640)
            scale = min(1.0, 640.0 / max(1, max(pil_img.width, pil_img.height)))
            gw = max(16, int(round(pil_img.width * scale)))
            gh = max(16, int(round(pil_img.height * scale)))
            small_gray = gray_img.resize((gw, gh), Image.Resampling.BILINEAR)
            edges = small_gray.filter(ImageFilter.FIND_EDGES)
            grad_bytes = edges.tobytes()
            max_grad = float(max(grad_bytes)) if grad_bytes else 0.0

        img_area = float(max(1, img.width * img.height))
        el_by_id = {el.element_id: el for el in img.elements}
        el_expr_ids: dict[str, list[str]] = {el.element_id: [] for el in img.elements}
        el_query_types: dict[str, set[str]] = {el.element_id: set() for el in img.elements}
        for ex in img.expressions:
            for eid in ex.element_ids:
                if eid in el_expr_ids:
                    el_expr_ids[eid].append(ex.query_id)
                    el_query_types[eid].add(ex.query_type)

        # Precompute element areas, bboxes, polygons, and downsampled masks
        el_metrics_map: dict[str, GroundingElementMetric] = {}
        el_bboxes_px: dict[str, tuple[float, float, float, float] | None] = {}
        el_adds_map: dict[str, list[list[tuple[float, float]]]] = {}
        el_masks_small: dict[str, Image.Image] = {}
        mask_sync_scores: list[float] = []
        edge_aligns: list[float] = []
        edge_dists: list[float] = []

        for el in img.elements:
            adds, subs = _extract_add_sub_polygons(el)
            el_adds_map[el.element_id] = adds
            bpx = _element_bbox_px(el)
            el_bboxes_px[el.element_id] = bpx
            bnorm = _to_bbox_norm(bpx, img.width, img.height)

            area_px = 0.0
            vcount = 0
            issue_codes: list[str] = []
            issue_sevs: list[Severity] = []
            rect_approx = False
            rect_suspect = False
            jaggedness: float | None = None
            edge_align: float | None = None
            edge_dist: float | None = None
            mask_exists: bool | None = None
            mask_sync_iou: float | None = None

            if el.geometry == "point":
                for sh in el.shapes:
                    if sh.get("kind") == "point" and isinstance(sh.get("point"), dict):
                        vcount += 1
                        px, py = float(sh["point"]["x"]), float(sh["point"]["y"])
                        if not (-2.0 <= px <= img.width + 2.0 and -2.0 <= py <= img.height + 2.0):
                            d = add_defect(
                                "G-BND-06",
                                severity="S0",
                                scope_level="object",
                                item_id=el.element_id,
                                image_id=img.image_id,
                                bbox_norm=bnorm,
                                legacy_code="POINT_OUT_OF_BOUNDS",
                                message=f"点图元 {el.name} 坐标 ({px:.1f}, {py:.1f}) 超出图像边界",
                            )
                            img_defects.append(d)
                            issue_codes.append(d.code)
                            issue_sevs.append(d.severity)
            elif el.geometry == "line":
                for sh in el.shapes:
                    if sh.get("kind") == "line":
                        pts = [(float(p["x"]), float(p["y"])) for p in (sh.get("points") or []) if "x" in p and "y" in p]
                        vcount += len(pts)
                        if len(pts) < 2:
                            d = add_defect(
                                "G-BND-06",
                                severity="S0",
                                scope_level="object",
                                item_id=el.element_id,
                                image_id=img.image_id,
                                bbox_norm=bnorm,
                                legacy_code="LINE_TOO_SHORT",
                                message=f"线图元 {el.name} 顶点不足 2 个",
                            )
                            img_defects.append(d)
                            issue_codes.append(d.code)
                            issue_sevs.append(d.severity)
                        else:
                            if any(not (-2.0 <= x <= img.width + 2.0 and -2.0 <= y <= img.height + 2.0) for x, y in pts):
                                d = add_defect(
                                    "G-BND-06",
                                    severity="S0",
                                    scope_level="object",
                                    item_id=el.element_id,
                                    image_id=img.image_id,
                                    bbox_norm=bnorm,
                                    legacy_code="VERTEX_OUT_OF_BOUNDS",
                                    message=f"线图元 {el.name} 存在越界顶点",
                                )
                                img_defects.append(d)
                                issue_codes.append(d.code)
                                issue_sevs.append(d.severity)
                            seg_len = sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1))
                            if seg_len < 2.0:
                                d = add_defect(
                                    "G-LOC-05",
                                    severity="S2",
                                    scope_level="object",
                                    item_id=el.element_id,
                                    image_id=img.image_id,
                                    bbox_norm=bnorm,
                                    legacy_code="DEGENERATE_LINE",
                                    message=f"线图元 {el.name} 长度退化 ({seg_len:.1f}px < 2px)",
                                )
                                img_defects.append(d)
                                issue_codes.append(d.code)
                                issue_sevs.append(d.severity)
            else:
                # Region polygon checks
                for poly in adds:
                    vcount += len(poly)
                    area_px += polygon_area(poly)
                    if any(not (-2.0 <= x <= img.width + 2.0 and -2.0 <= y <= img.height + 2.0) for x, y in poly):
                        d = add_defect(
                            "G-BND-06",
                            severity="S0",
                            scope_level="object",
                            item_id=el.element_id,
                            image_id=img.image_id,
                            bbox_norm=bnorm,
                            legacy_code="VERTEX_OUT_OF_BOUNDS",
                            message=f"区域图元 {el.name} 存在越界多边形顶点",
                        )
                        img_defects.append(d)
                        issue_codes.append(d.code)
                        issue_sevs.append(d.severity)
                    if polygon_self_intersects(poly):
                        d = add_defect(
                            "G-BND-06",
                            severity="S0",
                            scope_level="object",
                            item_id=el.element_id,
                            image_id=img.image_id,
                            bbox_norm=bnorm,
                            legacy_code="SELF_INTERSECTING_POLYGON",
                            message=f"区域图元 {el.name} 多边形边线自相交",
                        )
                        img_defects.append(d)
                        issue_codes.append(d.code)
                        issue_sevs.append(d.severity)
                for hole in subs:
                    vcount += len(hole)
                    area_px -= polygon_area(hole)
                    valid_host = any(polygon_contains_polygon(outer, hole) for outer in adds)
                    if polygon_self_intersects(hole) or not valid_host:
                        d = add_defect(
                            "G-BND-06",
                            severity="S0",
                            scope_level="object",
                            item_id=el.element_id,
                            image_id=img.image_id,
                            bbox_norm=bnorm,
                            legacy_code="INVALID_HOLE_GEOMETRY",
                            message=f"区域图元 {el.name} 孔洞轮廓自相交或越出外轮廓",
                        )
                        img_defects.append(d)
                        issue_codes.append(d.code)
                        issue_sevs.append(d.severity)
                area_px = max(0.0, area_px)
                if not adds or area_px < 16.0:
                    d = add_defect(
                        "G-BND-06",
                        severity="S0",
                        scope_level="object",
                        item_id=el.element_id,
                        image_id=img.image_id,
                        bbox_norm=bnorm,
                        legacy_code="REGION_AREA_TOO_SMALL",
                        message=f"区域图元 {el.name} 有效面积过小 ({area_px:.1f} px²)",
                    )
                    img_defects.append(d)
                    issue_codes.append(d.code)
                    issue_sevs.append(d.severity)

                if len(adds) == 1 and not subs:
                    rect_approx = _is_axis_aligned_rect(adds[0])
                    qtypes = el_query_types.get(el.element_id, set())
                    # Heuristic: large non-text rectangular box on textured image is suspect of coarse bbox abuse
                    if rect_approx and qtypes and "text" not in qtypes and (area_px / img_area) > 0.035 and img_has_texture:
                        rect_suspect = True

                # Contour complexity / jaggedness (isoperimetric quotient P^2 / 4piA)
                if adds and area_px > 50.0:
                    total_perim = sum(_polygon_perimeter(p) for p in adds)
                    iso = (total_perim * total_perim) / max(1.0, 4.0 * math.pi * area_px)
                    jaggedness = round(iso, 2)
                    if iso > 18.0 and vcount > 45:
                        d = add_defect(
                            "G-BND-05",
                            severity="S2",
                            scope_level="object",
                            item_id=el.element_id,
                            image_id=img.image_id,
                            bbox_norm=bnorm,
                            message=f"图元 {el.name} 轮廓周长面积比异常偏高 (iso={iso:.1f}, vertices={vcount})，疑似存在锯齿噪点",
                            metrics={"isoperimetric": iso, "vertex_count": vcount},
                        )
                        img_defects.append(d)
                        issue_codes.append(d.code)
                        issue_sevs.append(d.severity)

                # Edge gradient alignment probe
                if grad_bytes and adds:
                    edge_align, edge_dist = _compute_edge_alignment(
                        grad_bytes, gw, gh, img.width, img.height, adds, max_grad
                    )
                    if edge_align is not None:
                        edge_aligns.append(edge_align)
                    if edge_dist is not None:
                        edge_dists.append(edge_dist)

                # Downsampled mask for clone detection & Mask PNG artifact sync verification
                if gw > 0 and gh > 0 and adds:
                    m_poly = _rasterize_element_mask(el, gw, gh, img.width, img.height)
                    el_masks_small[el.element_id] = m_poly
                    if el.mask_rel_path is not None:
                        mask_exists = el.mask_bytes is not None
                        if el.mask_bytes is not None:
                            try:
                                with Image.open(io.BytesIO(el.mask_bytes)) as raw_m:
                                    if raw_m.size != (img.width, img.height):
                                        d = add_defect(
                                            "G-PRO-01",
                                            severity="S0",
                                            source="process",
                                            scope_level="object",
                                            item_id=el.element_id,
                                            image_id=img.image_id,
                                            bbox_norm=bnorm,
                                            message=f"图元 {el.name} 的 Mask PNG 尺寸 {raw_m.size} 与原图 {(img.width, img.height)} 不一致",
                                        )
                                        img_defects.append(d)
                                        issue_codes.append(d.code)
                                        issue_sevs.append(d.severity)
                                        mask_sync_iou = 0.0
                                    else:
                                        # Compare on element's padded original-resolution ROI (capped at 512px) to prevent downsample aliasing on small masks
                                        if bpx is not None:
                                            rx1 = max(0, int(math.floor(bpx[0])) - 4)
                                            ry1 = max(0, int(math.floor(bpx[1])) - 4)
                                            rx2 = min(img.width, int(math.ceil(bpx[2])) + 4)
                                            ry2 = min(img.height, int(math.ceil(bpx[3])) + 4)
                                            rw_r = max(1, rx2 - rx1)
                                            rh_r = max(1, ry2 - ry1)
                                            rsc = min(1.0, 512.0 / max(rw_r, rh_r))
                                            cw = max(1, int(round(rw_r * rsc)))
                                            ch = max(1, int(round(rh_r * rsc)))
                                            m_poly_roi = Image.new("L", (cw, ch), 0)
                                            pdraw_r = ImageDraw.Draw(m_poly_roi)
                                            for poly in adds:
                                                pdraw_r.polygon([((p[0] - rx1) * rsc, (p[1] - ry1) * rsc) for p in poly], fill=255)
                                            for hole in subs:
                                                pdraw_r.polygon([((p[0] - rx1) * rsc, (p[1] - ry1) * rsc) for p in hole], fill=0)
                                            m_disk_roi = raw_m.convert("L").crop((rx1, ry1, rx2, ry2))
                                            if (cw, ch) != m_disk_roi.size:
                                                m_disk_roi = m_disk_roi.resize((cw, ch), Image.Resampling.NEAREST)
                                            mask_sync_iou = round(_binary_mask_iou(m_poly_roi, m_disk_roi), 4)
                                        else:
                                            m_disk = raw_m.convert("L").resize((gw, gh), Image.Resampling.NEAREST)
                                            mask_sync_iou = round(_binary_mask_iou(m_poly, m_disk), 4)
                                        if mask_sync_iou < 0.92:
                                            d = add_defect(
                                                "G-PRO-01",
                                                severity="S1",
                                                source="process",
                                                scope_level="object",
                                                item_id=el.element_id,
                                                image_id=img.image_id,
                                                bbox_norm=bnorm,
                                                message=f"图元 {el.name} 磁盘 Mask PNG 与 JSON 多边形渲染差异过大 (IoU={mask_sync_iou:.3f})",
                                            )
                                            img_defects.append(d)
                                            issue_codes.append(d.code)
                                            issue_sevs.append(d.severity)
                                    mask_sync_scores.append(mask_sync_iou)
                            except Exception as exc:
                                d = add_defect(
                                    "G-PRO-01",
                                    severity="S0",
                                    source="process",
                                    scope_level="object",
                                    item_id=el.element_id,
                                    image_id=img.image_id,
                                    message=f"图元 {el.name} 的 Mask PNG 文件损坏无法解析: {exc}",
                                )
                                img_defects.append(d)
                                issue_codes.append(d.code)
                                issue_sevs.append(d.severity)
                                mask_sync_iou = 0.0
                                mask_sync_scores.append(0.0)
                        else:
                            mask_sync_iou = 0.0
                            mask_sync_scores.append(0.0)

            area_ratio = round(area_px / img_area, 5)
            sbucket = _size_bucket(area_ratio, el.geometry)

            # Orphan element (not referenced by any expression)
            expr_ids = el_expr_ids.get(el.element_id, [])
            if not expr_ids:
                d = add_defect(
                    "G-REL-03",
                    severity="S2",
                    scope_level="object",
                    item_id=el.element_id,
                    image_id=img.image_id,
                    bbox_norm=bnorm,
                    message=f"孤立图元 {el.name} 未被任何 Query 引用",
                )
                img_defects.append(d)
                issue_codes.append(d.code)
                issue_sevs.append(d.severity)

            el_score = 100.0
            for sv in issue_sevs:
                el_score -= {"S0": 50.0, "S1": 22.0, "S2": 8.0, "S3": 2.0}[sv]
            if rect_suspect:
                el_score -= 6.0
            if edge_align is not None and edge_align < 0.35 and img_has_texture:
                el_score -= 8.0

            em = GroundingElementMetric(
                element_id=el.element_id,
                image_id=img.image_id,
                name=el.name,
                geometry=el.geometry,  # type: ignore[arg-type]
                area_px=round(area_px, 1),
                area_ratio=area_ratio,
                size_bucket=sbucket,  # type: ignore[arg-type]
                polygon_count=len(adds),
                hole_count=len(subs),
                vertex_count=vcount,
                is_rect_approx=rect_approx,
                rect_overuse_suspect=rect_suspect,
                boundary_gradient_align=edge_align,
                boundary_edge_dist_px=edge_dist,
                contour_jaggedness=jaggedness,
                mask_exists=mask_exists,
                mask_sync_iou=mask_sync_iou,
                expression_count=len(expr_ids),
                expression_ids=expr_ids,
                bbox_norm=bnorm,
                l1_issue_codes=sorted(set(issue_codes)),
                object_score=round(max(0.0, min(100.0, el_score)), 1),
                severity_max=_max_severity(issue_sevs),
            )
            el_metrics_map[el.element_id] = em

        # Detect nested fine-grained children & duplicate cloned elements across region elements
        region_eids = [eid for eid, em in el_metrics_map.items() if em.geometry == "region" and em.area_px > 0]
        clone_pairs = 0
        for i in range(len(region_eids)):
            ea = el_metrics_map[region_eids[i]]
            ba = el_bboxes_px.get(ea.element_id)
            if ba is None:
                continue
            for j in range(i + 1, len(region_eids)):
                eb = el_metrics_map[region_eids[j]]
                bb = el_bboxes_px.get(eb.element_id)
                if bb is None:
                    continue
                inter_b = bbox_intersection_area(ba, bb)
                if inter_b <= 0:
                    continue
                union_b = bbox_area(ba) + bbox_area(bb) - inter_b
                bbox_iou = inter_b / union_b if union_b > 0 else 0.0
                # Duplicate clone check (high bbox IoU confirmed by mask IoU if available)
                if bbox_iou > 0.88:
                    m_iou = bbox_iou
                    if ea.element_id in el_masks_small and eb.element_id in el_masks_small:
                        m_iou = _binary_mask_iou(el_masks_small[ea.element_id], el_masks_small[eb.element_id])
                    if m_iou > 0.90:
                        clone_pairs += 1
                        ea.clone_suspect_ids.append(eb.element_id)
                        eb.clone_suspect_ids.append(ea.element_id)
                        d = add_defect(
                            "G-REL-02",
                            severity="S2",
                            scope_level="object",
                            item_id=eb.element_id,
                            image_id=img.image_id,
                            bbox_norm=eb.bbox_norm,
                            message=f"图元 {ea.name} 与 {eb.name} 高度重合 (IoU={m_iou:.2f})，疑似未复用共享图元而重复绘制",
                            metrics={"iou": round(m_iou, 3), "peer_element_id": ea.element_id},
                        )
                        img_defects.append(d)
                        eb.l1_issue_codes = sorted(set(eb.l1_issue_codes + [d.code]))
                        eb.object_score = round(max(0.0, eb.object_score - 8.0), 1)
                # Nested child check (smaller inside larger host)
                smaller, larger = (ea, eb) if ea.area_px <= eb.area_px else (eb, ea)
                if smaller.area_px < larger.area_px * 0.55:
                    s_bb = el_bboxes_px[smaller.element_id]
                    l_bb = el_bboxes_px[larger.element_id]
                    if s_bb and l_bb and bbox_area(s_bb) > 0:
                        if bbox_intersection_area(s_bb, l_bb) / bbox_area(s_bb) >= 0.78:
                            smaller.is_nested_child = True
                            if smaller.host_element_id is None or el_metrics_map[smaller.host_element_id].area_px > larger.area_px:
                                smaller.host_element_id = larger.element_id

        # Query-level semantic, consistency, text tightness, part-host, spatial/ordinal checks
        pos_texts = {
            ex.text.strip(): ex.query_id
            for ex in img.expressions
            if ex.query_type != "no_target" and ex.element_ids
        }
        text_boxes: list[tuple[str, tuple[float, float, float, float]]] = []
        macro_areas_by_name: dict[str, float] = {}
        for ex in img.expressions:
            if ex.query_type == "text":
                for eid in ex.element_ids:
                    b = el_bboxes_px.get(eid)
                    if b:
                        text_boxes.append((ex.query_id, b))
            elif ex.query_type in ("basic_category", "text_ref", "spatial", "state", "ordinal") and len(ex.element_ids) == 1:
                em = el_metrics_map.get(ex.element_ids[0])
                if em and em.geometry == "region":
                    macro_areas_by_name[ex.text.strip()] = max(macro_areas_by_name.get(ex.text.strip(), 0.0), em.area_px)

        # Track directional & comparative pairs for full graph consistency
        dir_left: dict[str, tuple[str, float]] = {}
        dir_right: dict[str, tuple[str, float]] = {}
        dir_top: dict[str, tuple[str, float]] = {}
        dir_bottom: dict[str, tuple[str, float]] = {}
        dir_largest: dict[str, tuple[str, float]] = {}
        dir_smallest: dict[str, tuple[str, float]] = {}

        valid_queries_count = 0
        text_ref_total = 0
        text_ref_conflict = 0
        part_host_checked = 0
        part_host_ok = 0
        no_target_conflicts = 0
        img_query_metrics: list[GroundingQueryMetric] = []

        for ex in img.expressions:
            q_issues: list[str] = []
            q_sevs: list[Severity] = []
            q_bnorm: list[float] | None = None
            if ex.element_ids and ex.element_ids[0] in el_metrics_map:
                q_bnorm = el_metrics_map[ex.element_ids[0]].bbox_norm
            spec = QUERY_SPEC_BY_KEY.get(ex.query_type)
            geom_expected = spec.geometry if spec else "region"
            text_ink_tight: float | None = None
            text_roi_std: float | None = None
            part_host_ratio: float | None = None
            sem_ok = True

            # Deprecated or unknown query category
            if ex.query_type not in ACTIVE_KEYS or ex.category in DEPRECATED_LABELS:
                d = add_defect(
                    "G-CAT-04",
                    severity="S0",
                    scope_level="query",
                    item_id=ex.query_id,
                    image_id=img.image_id,
                    query_id=ex.query_id,
                    bbox_norm=q_bnorm,
                    message=f"Query {ex.query_id} 使用非法或已废弃类别: {ex.query_type}/{ex.category}",
                )
                img_defects.append(d)
                q_issues.append(d.code)
                q_sevs.append(d.severity)
                sem_ok = False

            # Dangling element references
            missing_eids = [eid for eid in ex.element_ids if eid not in el_by_id]
            if missing_eids:
                d = add_defect(
                    "G-BND-06",
                    severity="S0",
                    scope_level="query",
                    item_id=ex.query_id,
                    image_id=img.image_id,
                    query_id=ex.query_id,
                    message=f"Query {ex.query_id} 引用了不存在的图元 ID: {missing_eids}",
                )
                img_defects.append(d)
                q_issues.append(d.code)
                q_sevs.append(d.severity)

            if ex.query_type == "no_target":
                if ex.element_ids:
                    no_target_conflicts += 1
                    d = add_defect(
                        "G-NEG-03",
                        severity="S0",
                        scope_level="query",
                        item_id=ex.query_id,
                        image_id=img.image_id,
                        query_id=ex.query_id,
                        legacy_code="NO_TARGET_NON_EMPTY",
                        message=f"拒识 Query {ex.query_id} ({ex.text}) 绑有非空图元 ({len(ex.element_ids)})",
                    )
                    img_defects.append(d)
                    q_issues.append(d.code)
                    q_sevs.append(d.severity)
                    sem_ok = False
                if ex.text.strip() in pos_texts:
                    no_target_conflicts += 1
                    d = add_defect(
                        "G-NEG-03",
                        severity="S0",
                        scope_level="query",
                        item_id=ex.query_id,
                        image_id=img.image_id,
                        query_id=ex.query_id,
                        legacy_code="NO_TARGET_CONTRADICTION",
                        message=f"拒识 Query {ex.query_id} 与正向 Query {pos_texts[ex.text.strip()]} 文本完全冲突",
                    )
                    img_defects.append(d)
                    q_issues.append(d.code)
                    q_sevs.append(d.severity)
                    sem_ok = False
            else:
                if not ex.element_ids:
                    d = add_defect(
                        "G-BND-06",
                        severity="S0",
                        scope_level="query",
                        item_id=ex.query_id,
                        image_id=img.image_id,
                        query_id=ex.query_id,
                        legacy_code="EMPTY_TARGETS",
                        message=f"非拒识 Query {ex.query_id} ({ex.category}: {ex.text}) 缺少绑定图元",
                    )
                    img_defects.append(d)
                    q_issues.append(d.code)
                    q_sevs.append(d.severity)
                    sem_ok = False
                else:
                    # Geometry compatibility check
                    for eid in ex.element_ids:
                        em = el_metrics_map.get(eid)
                        if em and spec and em.geometry != spec.geometry:
                            d = add_defect(
                                "G-CAT-04",
                                severity="S0",
                                scope_level="query",
                                item_id=ex.query_id,
                                image_id=img.image_id,
                                query_id=ex.query_id,
                                bbox_norm=em.bbox_norm,
                                message=f"Query {ex.query_id} 类别 {ex.query_type} 要求几何 {spec.geometry}，但绑定图元为 {em.geometry}",
                            )
                            img_defects.append(d)
                            q_issues.append(d.code)
                            q_sevs.append(d.severity)
                            sem_ok = False

                    # Duplicate targets inside the same query
                    if len(ex.element_ids) != len(set(ex.element_ids)):
                        d = add_defect(
                            "G-LOC-03",
                            severity="S2",
                            scope_level="query",
                            item_id=ex.query_id,
                            image_id=img.image_id,
                            query_id=ex.query_id,
                            legacy_code="DUPLICATE_TARGET_IN_QUERY",
                            message=f"Query {ex.query_id} 中包含重复引用的图元 ID",
                        )
                        img_defects.append(d)
                        q_issues.append(d.code)
                        q_sevs.append(d.severity)

            # Literal text vs text_ref / basic_category boundary audit
            looks_literal_text = bool(
                re.search(r'文本\s*["“\'「]', ex.text) or ex.text.strip().startswith(("文本", "文字", "字符"))
            )
            if ex.query_type == "text_ref" and looks_literal_text:
                d = add_defect(
                    "G-CAT-02",
                    severity="S2",
                    scope_level="query",
                    item_id=ex.query_id,
                    image_id=img.image_id,
                    query_id=ex.query_id,
                    bbox_norm=q_bnorm,
                    legacy_code="TEXT_REF_MISUSED_FOR_LITERAL_TEXT",
                    message=f"Query {ex.query_id} ({ex.text}) 疑似召回纯文字区域，应使用独立 text 类别而非 text_ref",
                )
                img_defects.append(d)
                q_issues.append(d.code)
                q_sevs.append(d.severity)
                sem_ok = False
            elif ex.query_type == "basic_category" and "text" in img.active_query_types and looks_literal_text:
                d = add_defect(
                    "G-CAT-02",
                    severity="S2",
                    scope_level="query",
                    item_id=ex.query_id,
                    image_id=img.image_id,
                    query_id=ex.query_id,
                    bbox_norm=q_bnorm,
                    legacy_code="TEXT_IN_BASIC_CATEGORY",
                    message=f"Query {ex.query_id} ({ex.text}) 为纯文字召回，建议归类为独立 text 类别",
                )
                img_defects.append(d)
                q_issues.append(d.code)
                q_sevs.append(d.severity)

            # text_ref boxing the exact same rectangle as a literal text query
            if ex.query_type == "text_ref" and ex.element_ids:
                text_ref_total += 1
                conflicted = False
                for eid in ex.element_ids:
                    rb = el_bboxes_px.get(eid)
                    if not rb:
                        continue
                    for t_qid, tb in text_boxes:
                        inter = bbox_intersection_area(rb, tb)
                        union = bbox_area(rb) + bbox_area(tb) - inter
                        if union > 0 and inter / union > 0.85:
                            conflicted = True
                            d = add_defect(
                                "G-CAT-01",
                                severity="S1",
                                scope_level="query",
                                item_id=ex.query_id,
                                image_id=img.image_id,
                                query_id=ex.query_id,
                                bbox_norm=el_metrics_map[eid].bbox_norm,
                                legacy_code="TEXT_REF_DUPLICATES_TEXT_BOX",
                                message=f"text_ref {ex.query_id} ({ex.text}) 与纯文本框 {t_qid} 几乎重合 (IoU>0.85)，疑似误框字符而非实体",
                            )
                            img_defects.append(d)
                            q_issues.append(d.code)
                            q_sevs.append(d.severity)
                            sem_ok = False
                            break
                    if conflicted:
                        break
                if conflicted:
                    text_ref_conflict += 1

            # Text box contrast & ink tightness probe
            if ex.query_type == "text" and gray_img is not None and img_has_texture:
                for eid in ex.element_ids:
                    b = el_bboxes_px.get(eid)
                    if not b:
                        continue
                    c1 = max(0, int(math.floor(b[0])))
                    c2 = max(0, int(math.floor(b[1])))
                    c3 = min(gray_img.width, int(math.ceil(b[2])))
                    c4 = min(gray_img.height, int(math.ceil(b[3])))
                    if c3 - c1 >= 4 and c4 - c2 >= 4:
                        roi = gray_img.crop((c1, c2, c3, c4))
                        roi_std = float(ImageStat.Stat(roi).stddev[0])
                        text_roi_std = round(roi_std, 2)
                        if roi_std < 5.0:
                            d = add_defect(
                                "G-LOC-01",
                                severity="S1",
                                scope_level="query",
                                item_id=ex.query_id,
                                image_id=img.image_id,
                                query_id=ex.query_id,
                                bbox_norm=el_metrics_map[eid].bbox_norm,
                                legacy_code="TEXT_REGION_BLANK",
                                message=f"文本 Query {ex.query_id} ({ex.text}) 框内对比度极低 (std={roi_std:.1f})，疑似框偏至空白",
                            )
                            img_defects.append(d)
                            q_issues.append(d.code)
                            q_sevs.append(d.severity)
                            sem_ok = False
                        else:
                            # Measure foreground stroke tightness inside text box
                            roi_small = roi.resize((min(64, max(8, c3 - c1)), min(64, max(8, c4 - c2))))
                            rbytes = list(roi_small.tobytes())
                            mean_v = sum(rbytes) / len(rbytes)
                            fg_ratio = sum(1 for v in rbytes if abs(v - mean_v) > max(14.0, roi_std * 0.7)) / len(rbytes)
                            text_ink_tight = round(fg_ratio, 3)

            # Part vs host size & containment probe
            if ex.query_type == "part" and ex.element_ids:
                em0 = el_metrics_map.get(ex.element_ids[0])
                if em0 and em0.geometry == "region":
                    if em0.area_ratio > 0.55:
                        d = add_defect(
                            "G-CAT-03",
                            severity="S1",
                            scope_level="query",
                            item_id=ex.query_id,
                            image_id=img.image_id,
                            query_id=ex.query_id,
                            bbox_norm=em0.bbox_norm,
                            legacy_code="PART_TOO_LARGE",
                            message=f"部件 Query {ex.query_id} ({ex.text}) 面积占全图 {em0.area_ratio:.1%} (>55%)，疑似误框整物",
                        )
                        img_defects.append(d)
                        q_issues.append(d.code)
                        q_sevs.append(d.severity)
                        sem_ok = False
                    if "的" in ex.text:
                        host_prefix = ex.text.split("的", 1)[0].strip()
                        host_area = macro_areas_by_name.get(host_prefix)
                        if host_area and host_area > 0:
                            part_host_checked += 1
                            ratio = em0.area_px / host_area
                            part_host_ratio = round(ratio, 3)
                            if ratio >= 0.88:
                                d = add_defect(
                                    "G-CAT-03",
                                    severity="S1",
                                    scope_level="query",
                                    item_id=ex.query_id,
                                    image_id=img.image_id,
                                    query_id=ex.query_id,
                                    bbox_norm=em0.bbox_norm,
                                    legacy_code="PART_NOT_SMALLER_THAN_HOST",
                                    message=f"部件 {ex.query_id} 面积已达母体「{host_prefix}」的 {ratio:.0%}，疑似误框整件物体",
                                )
                                img_defects.append(d)
                                q_issues.append(d.code)
                                q_sevs.append(d.severity)
                                sem_ok = False
                            else:
                                part_host_ok += 1

            # Spatial & Ordinal partial-order tracking (left/right, top/bottom, largest/smallest)
            if ex.query_type in ("spatial", "ordinal") and len(ex.element_ids) == 1:
                eid = ex.element_ids[0]
                b = el_bboxes_px.get(eid)
                em = el_metrics_map.get(eid)
                if b and em:
                    cx = (b[0] + b[2]) * 0.5
                    cy = (b[1] + b[3]) * 0.5
                    qc = ex.text.strip()
                    m_l = re.match(r"^(?:最)?(?:左|左侧|左边)的(.+)$", qc)
                    m_r = re.match(r"^(?:最)?(?:右|右侧|右边)的(.+)$", qc)
                    m_t = re.match(r"^(?:最)?(?:上|上方|上边|顶部)的(.+)$", qc)
                    m_b = re.match(r"^(?:最)?(?:下|下方|下边|底部)的(.+)$", qc)
                    m_big = re.match(r"^最(?:大|高)的(.+)$", qc)
                    m_sml = re.match(r"^最(?:小|矮)的(.+)$", qc)
                    if m_l:
                        dir_left[m_l.group(1).strip()] = (ex.query_id, cx)
                    elif m_r:
                        dir_right[m_r.group(1).strip()] = (ex.query_id, cx)
                    if m_t:
                        dir_top[m_t.group(1).strip()] = (ex.query_id, cy)
                    elif m_b:
                        dir_bottom[m_b.group(1).strip()] = (ex.query_id, cy)
                    if m_big:
                        dir_largest[m_big.group(1).strip()] = (ex.query_id, em.area_px)
                    elif m_sml:
                        dir_smallest[m_sml.group(1).strip()] = (ex.query_id, em.area_px)

            # Aggregate element-level issues onto query
            for eid in ex.element_ids:
                em = el_metrics_map.get(eid)
                if em and em.severity_max == "S0":
                    q_sevs.append("S0")
                    q_issues.extend(em.l1_issue_codes)

            if not any(s == "S0" for s in q_sevs):
                valid_queries_count += 1

            q_score = 100.0
            for sv in q_sevs:
                q_score -= {"S0": 50.0, "S1": 22.0, "S2": 8.0, "S3": 2.0}[sv]
            if ex.element_ids:
                avg_el_sc = sum(el_metrics_map[eid].object_score for eid in ex.element_ids if eid in el_metrics_map) / max(
                    1, sum(1 for eid in ex.element_ids if eid in el_metrics_map)
                )
                q_score = min(q_score, 0.55 * q_score + 0.45 * avg_el_sc)

            qm = GroundingQueryMetric(
                query_id=ex.query_id,
                image_id=img.image_id,
                query_type=ex.query_type,
                category=ex.category,
                query_text=ex.text,
                geometry=geom_expected,
                target_count=len(ex.element_ids),
                element_ids=list(ex.element_ids),
                executed_tools=list(ex.executed_tools),
                text_ink_tightness=text_ink_tight,
                text_roi_std=text_roi_std,
                part_host_area_ratio=part_host_ratio,
                semantic_consistency_pass=sem_ok,
                l1_issue_codes=sorted(set(q_issues)),
                query_score=round(max(0.0, min(100.0, q_score)), 1),
                severity_max=_max_severity(q_sevs),
                status="l1_flagged" if q_issues else "l1_clean",
            )
            img_query_metrics.append(qm)

            # Update category & tool slice accumulators
            ca = cat_acc.setdefault(ex.query_type, {"label": ex.category, "count": 0, "issue_count": 0, "scores": []})
            ca["count"] += 1
            if q_issues:
                ca["issue_count"] += 1
            ca["scores"].append(qm.query_score)
            for tl in (ex.executed_tools or ["unspecified"]):
                ta = tool_acc.setdefault(tl, {"count": 0, "issue_count": 0, "scores": []})
                ta["count"] += 1
                if q_issues:
                    ta["issue_count"] += 1
                ta["scores"].append(qm.query_score)

        # Pairwise spatial/ordinal graph checks
        spatial_pairs_checked = 0
        spatial_pairs_failed = 0
        for stem, (l_qid, l_cx) in dir_left.items():
            if stem in dir_right:
                spatial_pairs_checked += 1
                r_qid, r_cx = dir_right[stem]
                if l_cx > r_cx + 10.0:
                    spatial_pairs_failed += 1
                    d = add_defect(
                        "G-SEM-01",
                        severity="S1",
                        scope_level="query",
                        item_id=l_qid,
                        image_id=img.image_id,
                        query_id=l_qid,
                        legacy_code="SPATIAL_DIRECTION_INVERTED",
                        message=f"左右方位矛盾：「左边的{stem}」({l_qid}, x={l_cx:.0f}) 位于「右边的{stem}」({r_qid}, x={r_cx:.0f}) 右侧",
                    )
                    img_defects.append(d)
        for stem, (t_qid, t_cy) in dir_top.items():
            if stem in dir_bottom:
                spatial_pairs_checked += 1
                b_qid, b_cy = dir_bottom[stem]
                if t_cy > b_cy + 10.0:
                    spatial_pairs_failed += 1
                    d = add_defect(
                        "G-SEM-01",
                        severity="S1",
                        scope_level="query",
                        item_id=t_qid,
                        image_id=img.image_id,
                        query_id=t_qid,
                        message=f"上下方位矛盾：「上方的{stem}」({t_qid}, y={t_cy:.0f}) 位于「下方的{stem}」({b_qid}, y={b_cy:.0f}) 下方",
                    )
                    img_defects.append(d)
        for stem, (big_qid, big_area) in dir_largest.items():
            if stem in dir_smallest:
                spatial_pairs_checked += 1
                sml_qid, sml_area = dir_smallest[stem]
                if big_area < sml_area * 0.95:
                    spatial_pairs_failed += 1
                    d = add_defect(
                        "G-SEM-02",
                        severity="S1",
                        scope_level="query",
                        item_id=big_qid,
                        image_id=img.image_id,
                        query_id=big_qid,
                        message=f"大小序数矛盾：「最大的{stem}」({big_qid}, area={big_area:.0f}) 面积小于「最小的{stem}」({sml_qid}, area={sml_area:.0f})",
                    )
                    img_defects.append(d)

        # Description check
        if len(img.description.strip()) < 15:
            d = add_defect(
                "G-COV-04",
                severity="S2",
                scope_level="image",
                item_id=img.image_id,
                image_id=img.image_id,
                message=f"图像 {img.file_name} 缺少有效的结构化图像描述文本",
            )
            img_defects.append(d)

        # Image-level richness, granularity, entropy, lexical diversity
        total_q = len(img.expressions)
        pos_q = [ex for ex in img.expressions if ex.query_type != "no_target"]
        neg_q = [ex for ex in img.expressions if ex.query_type == "no_target"]
        el_list = list(el_metrics_map.values())
        for em in el_list:
            sa = size_acc.setdefault(em.size_bucket, {"count": 0, "issue_count": 0, "scores": []})
            sa["count"] += 1
            if em.l1_issue_codes:
                sa["issue_count"] += 1
            sa["scores"].append(em.object_score)

        nested_cnt = sum(1 for em in el_list if em.is_nested_child)
        fine_q_cnt = sum(
            1
            for ex in pos_q
            if ex.query_type == "part"
            or any(el_metrics_map.get(eid) and el_metrics_map[eid].is_nested_child for eid in ex.element_ids)
        )
        fine_depth_ratio = round(fine_q_cnt / max(1, len(pos_q)), 3)
        if len(pos_q) >= 8 and nested_cnt == 0 and fine_q_cnt == 0 and "part" in img.active_query_types:
            d = add_defect(
                "G-COV-02",
                severity="S2",
                scope_level="image",
                item_id=img.image_id,
                image_id=img.image_id,
                legacy_code="LOW_FINE_GRAINED_COVERAGE",
                message=f"图像 {img.file_name} 缺少物体内部细粒度子件标注 (part=0, nested_children=0)",
            )
            img_defects.append(d)

        # Category entropy coverage
        cat_counts: dict[str, int] = {}
        for ex in img.expressions:
            cat_counts[ex.query_type] = cat_counts.get(ex.query_type, 0) + 1
        active_cat_cnt = len(cat_counts)
        if total_q > 0 and len(img.active_query_types) > 1:
            entropy = -sum((c / total_q) * math.log(c / total_q) for c in cat_counts.values() if c > 0)
            norm_entropy = round(entropy / math.log(max(2, len(img.active_query_types))), 3)
        else:
            norm_entropy = 1.0 if total_q > 0 else 0.0

        # Multi-expression reuse index
        total_links = sum(em.expression_count for em in el_list)
        reuse_idx = round(total_links / max(1, len(el_list)), 3) if el_list else 0.0
        shared_el_ratio = round(sum(1 for em in el_list if em.expression_count >= 2) / max(1, len(el_list)), 3) if el_list else 0.0
        if len(el_list) >= 4 and reuse_idx < 1.35:
            d = add_defect(
                "G-REL-03",
                severity="S3",
                scope_level="image",
                item_id=img.image_id,
                image_id=img.image_id,
                legacy_code="LOW_EXPRESSIONS_PER_ELEMENT",
                message=f"一物多表复用度偏低 (平均 {reuse_idx:.2f} 条/图元，共享图元占比 {shared_el_ratio:.0%})",
            )
            img_defects.append(d)

        non_text_regions = [
            em for em in el_list
            if em.geometry == "region" and "text" not in el_query_types.get(em.element_id, set())
        ]
        rect_overuse = round(sum(1 for em in non_text_regions if em.rect_overuse_suspect) / max(1, len(non_text_regions)), 3) if non_text_regions else 0.0
        jagged_rate = round(sum(1 for em in el_list if "G-BND-05" in em.l1_issue_codes) / max(1, len(el_list)), 3) if el_list else 0.0
        clone_rate = round(sum(1 for em in el_list if em.clone_suspect_ids) / max(1, len(el_list)), 3) if el_list else 0.0
        lex_div = _distinct_2_score([ex.text for ex in pos_q])

        schema_val_rate = round(valid_queries_count / max(1, total_q), 3) if total_q else 0.0
        mask_sync_rate = round(sum(1 for s in mask_sync_scores if s >= 0.92) / len(mask_sync_scores), 3) if mask_sync_scores else None
        avg_edge_align = round(sum(edge_aligns) / len(edge_aligns), 3) if edge_aligns else None
        avg_edge_dist = round(sum(edge_dists) / len(edge_dists), 2) if edge_dists else None
        text_sep_rate = round(1.0 - text_ref_conflict / max(1, text_ref_total), 3) if text_ref_total else 1.0
        part_cont_ratio = round(part_host_ok / part_host_checked, 3) if part_host_checked else None
        spatial_cons = round(1.0 - spatial_pairs_failed / max(1, spatial_pairs_checked), 3) if spatial_pairs_checked else 1.0
        neg_conflict_rate = round(no_target_conflicts / max(1, len(neg_q)), 3) if neg_q else 0.0

        # Compute L1 6-dimension scores for this image
        d1_l1 = max(0.0, min(100.0, 100.0 * schema_val_rate - sum(15.0 for d in img_defects if d.dimension == "D1_localization_geometry" and d.severity in ("S0", "S1"))))
        d2_base = 100.0
        if mask_sync_rate is not None:
            d2_base -= (1.0 - mask_sync_rate) * 35.0
        if avg_edge_align is not None and img_has_texture:
            d2_base -= max(0.0, (0.60 - avg_edge_align) * 40.0)
        d2_base -= rect_overuse * 22.0 + jagged_rate * 25.0
        d2_l1 = max(0.0, min(100.0, d2_base))

        d3_l1 = max(
            0.0,
            min(
                100.0,
                100.0
                - (1.0 - text_sep_rate) * 30.0
                - (1.0 - (part_cont_ratio if part_cont_ratio is not None else 1.0)) * 25.0
                - (1.0 - spatial_cons) * 30.0
                - neg_conflict_rate * 40.0
                - sum(8.0 for d in img_defects if d.code == "G-CAT-02"),
            ),
        )
        d4_l1 = max(
            0.0,
            min(
                100.0,
                65.0
                + min(18.0, fine_depth_ratio * 60.0)
                + min(17.0, norm_entropy * 22.0)
                - (10.0 if len(img.description.strip()) < 15 else 0.0),
            ),
        )
        d5_l1 = max(
            0.0,
            min(
                100.0,
                60.0
                + min(25.0, (reuse_idx / 2.2) * 25.0)
                + min(15.0, (lex_div / 0.70) * 15.0)
                - clone_rate * 35.0,
            ),
        )
        d6_l1 = 100.0
        if target.blind_vault.revision_integrity_pass is False:
            d6_l1 -= 45.0
        d6_l1 -= sum(20.0 for d in img_defects if d.source == "process" and d.severity == "S0")
        d6_l1 -= sum(8.0 for d in img_defects if d.source == "process" and d.severity == "S1")
        d6_l1 = max(0.0, min(100.0, d6_l1))

        dims_map = {
            "D1_localization_geometry": round(d1_l1, 1),
            "D2_boundary_mask_fidelity": round(d2_l1, 1),
            "D3_semantic_taxonomy": round(d3_l1, 1),
            "D4_recall_granularity": round(d4_l1, 1),
            "D5_multi_expr_cohesion": round(d5_l1, 1),
            "D6_process_audit_integrity": round(d6_l1, 1),
        }
        sev_cnts = {"S0": 0, "S1": 0, "S2": 0, "S3": 0}
        for d in img_defects:
            sev_cnts[d.severity] += 1

        img_raw_score = (
            0.25 * d1_l1
            + 0.20 * d2_l1
            + 0.20 * d3_l1
            + 0.15 * d4_l1
            + 0.10 * d5_l1
            + 0.10 * d6_l1
        )
        img_pen = min(35.0, 12.0 * sev_cnts["S0"] + 4.0 * sev_cnts["S1"] + 1.0 * sev_cnts["S2"])
        img_score = round(max(0.0, min(100.0, img_raw_score - img_pen)), 1)

        all_elements.extend(el_list)
        all_queries.extend(img_query_metrics)
        all_images.append(
            GroundingImageMetric(
                image_id=img.image_id,
                file_name=img.file_name,
                width=img.width,
                height=img.height,
                element_count=len(el_list),
                query_count=total_q,
                positive_query_count=len(pos_q),
                no_target_count=len(neg_q),
                schema_validity_rate=schema_val_rate,
                mask_artifact_sync_rate=mask_sync_rate,
                avg_boundary_gradient_align=avg_edge_align,
                avg_boundary_edge_dist_px=avg_edge_dist,
                rect_overuse_rate=rect_overuse,
                contour_complexity_anomaly_rate=jagged_rate,
                text_vs_ref_separation_rate=text_sep_rate,
                part_containment_ratio=part_cont_ratio,
                spatial_ordinal_consistency=spatial_cons,
                no_target_conflict_rate=neg_conflict_rate,
                fine_grained_depth_ratio=fine_depth_ratio,
                nested_child_count=nested_cnt,
                active_category_count=active_cat_cnt,
                category_entropy_coverage=norm_entropy,
                multi_expr_reuse_index=reuse_idx,
                shared_element_ratio=shared_el_ratio,
                duplicate_element_clone_rate=clone_rate,
                expression_lexical_diversity=lex_div,
                dimensions=dims_map,
                image_score=img_score,
                severity_counts=sev_cnts,
            )
        )

        # Build Risk Queue for this image (Queries + Residual Recall check)
        risk_queue.append(
            RiskQueueItem(
                item_id=f"residual::{img.image_id}",
                scope_level="image",
                priority="P0",
                risk_score=90.0,
                label=f"{img.file_name} 残余漏检与全景覆盖核查",
                category="residual_recall",
                image_id=img.image_id,
                reasons=["必检：查看残余图确认无核心主体与内部细粒度子件漏标"],
            )
        )
        for qm in img_query_metrics:
            rscore = 15.0
            reasons: list[str] = []
            if qm.severity_max == "S0":
                rscore += 80.0
                reasons.append(f"L1 S0 阻断告警: {','.join(qm.l1_issue_codes)}")
            elif qm.severity_max == "S1":
                rscore += 55.0
                reasons.append(f"L1 S1 严重告警: {','.join(qm.l1_issue_codes)}")
            elif qm.l1_issue_codes:
                rscore += 30.0
                reasons.append(f"L1 告警: {','.join(qm.l1_issue_codes)}")

            if qm.query_type == "no_target":
                rscore += 45.0
                reasons.append("拒识项必查（反向搜图防误拒识）")
            elif qm.query_type in ("part", "text_ref", "text"):
                rscore += 25.0
                reasons.append(f"高易错细粒度/文本边界类 ({qm.query_type})")
            elif qm.query_type in ("spatial", "ordinal", "state"):
                rscore += 20.0
                reasons.append(f"语义逻辑真值核验 ({qm.query_type})")

            first_bnorm = None
            for eid in qm.element_ids:
                em = el_metrics_map.get(eid)
                if not em:
                    continue
                if first_bnorm is None:
                    first_bnorm = em.bbox_norm
                if em.size_bucket == "tiny":
                    rscore += 18.0
                    reasons.append("极小目标 (<0.5% 图面)")
                if em.rect_overuse_suspect:
                    rscore += 15.0
                    reasons.append("疑似粗矩形替代不规则轮廓")
                if em.boundary_gradient_align is not None and em.boundary_gradient_align < 0.38:
                    rscore += 15.0
                    reasons.append(f"边缘梯度贴合偏低 ({em.boundary_gradient_align:.2f})")

            rscore = min(100.0, rscore)
            prio = "P0" if rscore >= 60.0 else ("P1" if rscore >= 35.0 else "P2")
            risk_queue.append(
                RiskQueueItem(
                    item_id=qm.query_id,
                    scope_level="query",
                    priority=prio,  # type: ignore[arg-type]
                    risk_score=round(rscore, 1),
                    label=f"[{qm.category}] {qm.query_text[:40]}",
                    category=qm.query_type,
                    image_id=img.image_id,
                    bbox_norm=first_bnorm,
                    reasons=reasons or ["常规核验项"],
                )
            )

    risk_queue.sort(key=lambda r: -r.risk_score)

    # Project-level aggregation
    img_scores = [im.image_score for im in all_images] or [0.0]
    sorted_scores = sorted(img_scores)
    p10_idx = max(0, int(math.floor(len(sorted_scores) * 0.1)))
    cat_breakdown = {
        k: {
            "label": v["label"],
            "count": v["count"],
            "issue_count": v["issue_count"],
            "pass_rate": round(1.0 - v["issue_count"] / max(1, v["count"]), 3),
            "mean_score": round(sum(v["scores"]) / max(1, len(v["scores"])), 1),
        }
        for k, v in cat_acc.items()
    }
    size_breakdown = {
        k: {
            "count": v["count"],
            "issue_count": v["issue_count"],
            "mean_score": round(sum(v["scores"]) / max(1, len(v["scores"])), 1),
        }
        for k, v in size_acc.items()
    }
    tool_breakdown = {
        k: {
            "count": v["count"],
            "issue_count": v["issue_count"],
            "mean_score": round(sum(v["scores"]) / max(1, len(v["scores"])), 1),
        }
        for k, v in tool_acc.items()
    }

    cost_total = target.trace_meta.get("cost_cny")
    valid_q_total = sum(1 for q in all_queries if q.severity_max != "S0")
    cost_per_q = round(float(cost_total) / max(1, valid_q_total), 5) if isinstance(cost_total, (int, float)) else None

    proj_metric = GroundingProjectMetric(
        project_name=target.name,
        image_count=len(all_images),
        total_elements=len(all_elements),
        total_queries=len(all_queries),
        mean_image_score=round(sum(img_scores) / len(img_scores), 1),
        median_image_score=round(statistics.median(img_scores), 1),
        min_image_score=round(min(img_scores), 1),
        p10_image_score=round(sorted_scores[p10_idx], 1),
        category_breakdown=cat_breakdown,
        size_bucket_breakdown=size_breakdown,
        tool_route_breakdown=tool_breakdown,
        cost_cny_total=cost_total if isinstance(cost_total, (int, float)) else None,
        cost_per_valid_query=cost_per_q,
    )

    # Aggregate L1 dimension scores across images
    l1_dims: dict[str, float] = {}
    if all_images:
        for dk in all_images[0].dimensions.keys():
            l1_dims[dk] = round(sum(im.dimensions.get(dk, 100.0) for im in all_images) / len(all_images), 1)

    return GroundingProbeResult(
        hierarchical=HierarchicalMetrics(
            task="grounding",
            levels=["object", "query", "image", "project"],
            elements=all_elements,
            queries=all_queries,
            images=all_images,
            project=proj_metric,
        ),
        defects=defects,
        risk_queue=risk_queue,
        l1_dimension_scores=l1_dims,
    )
