"""L1 deterministic, pixel, polygon-edge, topology, and layout probes for Question-Det ($question-det).

Computes hierarchical metrics across:
  L1 Region (Object) -> L2 Entity & Relation -> L3 Page -> L4 Exam Set
"""
from __future__ import annotations

import math
import re
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from core.geometry import bbox_of_polygon, polygon_area  # noqa: E402
from core.rendering import open_pil_image  # noqa: E402
import question_det as qdet  # noqa: E402

from .adapters import NormalizedEvalTarget  # noqa: E402
from .schemas import (  # noqa: E402
    EvalDefect,
    HierarchicalMetrics,
    QDetEntityMetric,
    QDetExamSetMetric,
    QDetPageMetric,
    QDetRegionMetric,
    QDetRelationLevelMetric,
    RiskQueueItem,
)
from .taxonomy import LEGACY_QDET_CODE_MAP, SEVERITY_ORDER, TAXONOMY_BY_CODE, Severity  # noqa: E402

_RANGE_SCOPE_RE = re.compile(r"(\d{1,3})\s*[~\-—至到]\s*(\d{1,3})")
_LIST_SCOPE_RE = re.compile(r"第\s*(\d{1,3})\s*[、,，和与]\s*(\d{1,3})\s*题")


@dataclass
class QDetProbeResult:
    hierarchical: HierarchicalMetrics
    defects: list[EvalDefect] = field(default_factory=list)
    risk_queue: list[RiskQueueItem] = field(default_factory=list)
    l1_dimension_scores: dict[str, float] = field(default_factory=dict)
    legacy_validation_report: dict[str, Any] = field(default_factory=dict)


def _max_severity(sevs: list[Severity]) -> Severity | None:
    if not sevs:
        return None
    return max(sevs, key=lambda s: SEVERITY_ORDER[s])


def _kendall_tau(values: list[int]) -> float | None:
    n = len(values)
    if n < 2:
        return None
    concordant = 0
    discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            if values[i] < values[j]:
                concordant += 1
            elif values[i] > values[j]:
                discordant += 1
    denom = concordant + discordant
    if denom == 0:
        return 1.0
    return round((concordant - discordant) / denom, 3)


def _extract_expected_scope_numbers(text: str | None) -> set[int]:
    if not text:
        return set()
    nums: set[int] = set()
    for a, b in _RANGE_SCOPE_RE.findall(text):
        lo, hi = int(a), int(b)
        if 0 < lo <= hi and (hi - lo) <= 30:
            nums.update(range(lo, hi + 1))
    for a, b in _LIST_SCOPE_RE.findall(text):
        nums.add(int(a))
        nums.add(int(b))
    return nums


def _build_page_ink_grid(pil_rgba: Image.Image) -> tuple[list[int], int, int]:
    """Build downsampled adaptive binary ink map (width=320) ignoring faint paper grain/bleed."""
    gray = pil_rgba.convert("L")
    tw = 320
    th = max(100, int(round(gray.height * (tw / max(1, gray.width)))))
    small = gray.resize((tw, th), Image.Resampling.BILINEAR)
    px = list(small.tobytes())
    y0, y1 = int(th * 0.08), int(th * 0.93)
    x0, x1 = int(tw * 0.04), int(tw * 0.96)
    body_vals = sorted(px[y * tw + x] for y in range(y0, y1) for x in range(x0, x1))
    bg_p75 = body_vals[int(len(body_vals) * 0.75)] if body_vals else 240
    ink_thresh = max(55, min(195, int(bg_p75 * 0.76)))
    ink_grid = [1 if v < ink_thresh else 0 for v in px]
    return ink_grid, tw, th


def _probe_polygon_edges_and_whitespace(
    reg: qdet.RegionAnnotation,
    ink_grid: list[int],
    tw: int,
    th: int,
) -> tuple[list[str], float, float | None, bool, float | None]:
    """Sample ink along EVERY actual edge of arbitrary polygon (L-shape/tilted) + whitespace + PTI."""
    sx = tw / 1000.0
    sy = th / 1000.0
    poly_s = [(p[0] * sx, p[1] * sy) for p in reg.polygon_norm]
    if len(poly_s) < 3:
        return [], 0.0, None, False, None

    # 1. True per-segment edge ink sampling (handles concave L-shapes & tilted scans!)
    clipped_sides: set[str] = set()
    max_edge_ink = 0.0
    n = len(poly_s)
    for i in range(n):
        x1, y1 = poly_s[i]
        x2, y2 = poly_s[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        seg_len = math.hypot(dx, dy)
        if seg_len < 6.0:
            continue
        steps = max(6, int(round(seg_len)))
        hits = 0
        for s in range(steps):
            t = s / max(1, steps - 1)
            px = max(0, min(tw - 1, int(round(x1 + dx * t))))
            py = max(0, min(th - 1, int(round(y1 + dy * t))))
            if ink_grid[py * tw + px]:
                hits += 1
        ratio = hits / steps
        if ratio > max_edge_ink:
            max_edge_ink = ratio
        is_horiz = abs(dx) >= abs(dy)
        if is_horiz and ratio > 0.24:
            mid_y = (y1 + y2) * 0.5
            by_mid = (reg.bbox_norm[1] + reg.bbox_norm[3]) * 0.5 * sy
            clipped_sides.add("上边" if mid_y <= by_mid else "下边")
        elif (not is_horiz) and ratio > 0.28:
            mid_x = (x1 + x2) * 0.5
            bx_mid = (reg.bbox_norm[0] + reg.bbox_norm[2]) * 0.5 * sx
            clipped_sides.add("左边" if mid_x <= bx_mid else "右边")

    # 2. Polygon-masked ink bounding box & trailing whitespace ratio
    pmask = Image.new("L", (tw, th), 0)
    ImageDraw.Draw(pmask).polygon(poly_s, fill=255)
    pm_bytes = pmask.tobytes()

    bx1 = max(0, min(tw - 1, int(math.floor(reg.bbox_norm[0] * sx))))
    by1 = max(0, min(th - 1, int(math.floor(reg.bbox_norm[1] * sy))))
    bx2 = max(bx1 + 1, min(tw, int(math.ceil(reg.bbox_norm[2] * sx))))
    by2 = max(by1 + 1, min(th, int(math.ceil(reg.bbox_norm[3] * sy))))
    bh = by2 - by1
    bw = bx2 - bx1

    poly_px_cnt = 0
    ink_xs: list[int] = []
    ink_ys: list[int] = []
    tail_y0 = by1 + int(bh * 0.65)
    tail_poly_px = 0
    tail_ink_px = 0

    for y in range(by1, by2):
        row_off = y * tw
        for x in range(bx1, bx2):
            idx = row_off + x
            if pm_bytes[idx]:
                poly_px_cnt += 1
                is_ink = ink_grid[idx]
                if is_ink:
                    ink_xs.append(x)
                    ink_ys.append(y)
                if y >= tail_y0:
                    tail_poly_px += 1
                    if is_ink:
                        tail_ink_px += 1

    ws_tail_ratio: float | None = None
    ws_bloat = False
    if reg.category in ("question", "question_stem", "sub_question", "example_question") and (reg.bbox_norm[3] - reg.bbox_norm[1]) >= 140 and tail_poly_px >= 40:
        tail_density = tail_ink_px / tail_poly_px
        # Fraction of bottom empty band from lowest ink row to bottom of box
        if ink_ys:
            empty_tail_frac = max(0.0, (by2 - 1 - max(ink_ys)) / max(1.0, float(bh)))
        else:
            empty_tail_frac = 1.0
        ws_tail_ratio = round(empty_tail_frac, 3)
        if tail_density < 0.0025 or empty_tail_frac >= 0.34:
            ws_bloat = True

    # 3. Polygon Tightness Index (padded ink bbox area / polygon area)
    pti: float | None = None
    if ink_xs and ink_ys and poly_px_cnt >= 20:
        ix1, ix2 = max(0, min(ink_xs) - 2), min(tw, max(ink_xs) + 3)
        iy1, iy2 = max(0, min(ink_ys) - 2), min(th, max(ink_ys) + 3)
        ink_box_area = float((ix2 - ix1) * (iy2 - iy1))
        pti = round(min(1.5, ink_box_area / max(1.0, float(poly_px_cnt))), 3)

    return sorted(clipped_sides), round(max_edge_ink, 3), ws_tail_ratio, ws_bloat, pti


def _check_whitelist_intrusion(reg: qdet.RegionAnnotation) -> list[str]:
    """Detect suspicious overlap with standard exclusion zones (header, footer, page gutter)."""
    reasons: list[str] = []
    x1, y1, x2, y2 = reg.bbox_norm
    h = y2 - y1
    w = x2 - x1
    # Top header band (<6.5% height and short strip)
    if y2 <= 72 and h < 60:
        reasons.append("位于页顶页眉/书名排除区 (y2≤72)")
    # Bottom footer / page number band (>93.5% height and small strip)
    if y1 >= 930 and h < 65:
        reasons.append("位于页底页脚/页码排除区 (y1≥930)")
    # Extreme left/right narrow gutter sliver (adjacent page leak)
    if (x2 <= 42 or x1 >= 958) and w < 45:
        reasons.append("位于图像极限侧边中缝残字区 (宽<4.5%)")
    # Pure structural header pattern inside first_line_snippet
    snippet = (reg.first_line_snippet or "").strip()
    if snippet and reg.category in ("question", "shared_stem"):
        if re.match(r"^(?:刷基础|刷提升|刷素养|刷易错|知识点\s*\d+|典例精析|知识梳理|易错警示)$", snippet):
            reasons.append(f"首行疑似白名单板块头/知识点标题: {snippet}")
    return reasons


def run_qdet_probes(target: NormalizedEvalTarget) -> QDetProbeResult:
    """Run all L1 deterministic, pixel, polygon-edge, relation, and cross-page probes for Question-Det."""
    doc = target.qdet_doc
    if doc is None:
        raise ValueError("Question-Det 评估目标缺少 QuestionDetectionDocument")

    # 1. Run built-in comprehensive deterministic + pixel validator
    has_images = any(bool(im.data_url) for im in target.qdet_images)
    legacy_report = qdet.validate_question_document(doc, images=target.qdet_images if has_images else None)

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
        page_index: int | None = None,
        bind_id: str | None = None,
        region_id: str | None = None,
        bbox_norm: list[float] | None = None,
        legacy_code: str | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> EvalDefect:
        nonlocal defect_seq
        defect_seq += 1
        spec = TAXONOMY_BY_CODE.get(code)
        sev = severity or (spec.default_severity if spec else "S2")
        dim = spec.dimension if spec else "D2_polygon_tightness_conflict"
        rc = spec.default_root_cause if spec else "RC-PERCEPTION"
        d = EvalDefect(
            defect_id=f"def_q_{defect_seq:04d}",
            code=code,
            severity=sev,
            source=source,  # type: ignore[arg-type]
            dimension=dim,
            root_cause=rc,
            scope_level=scope_level,  # type: ignore[arg-type]
            item_id=item_id or region_id or bind_id,
            page_index=page_index,
            bind_id=bind_id,
            region_id=region_id,
            bbox_norm=bbox_norm,
            legacy_code=legacy_code,
            message=message,
            metrics=metrics or {},
        )
        defects.append(d)
        return d

    # Adapter contract issues
    for ci in target.contract_issues:
        add_defect(
            str(ci.get("code") or "Q-PRO-01"),
            severity=ci.get("severity") or "S1",
            source="process",
            scope_level="page" if ci.get("page_index") is not None else "exam_set",
            page_index=ci.get("page_index"),
            message=str(ci.get("message") or "契约校验异常"),
        )

    # Translate legacy validator issues into unified taxonomy defects
    reg_issue_codes: dict[str, list[str]] = {}
    reg_issue_sevs: dict[str, list[Severity]] = {}
    ent_issue_codes: dict[str, list[str]] = {}
    ent_issue_sevs: dict[str, list[Severity]] = {}
    page_uncovered_blocks: dict[int, list[list[float]]] = {p.page_index: [] for p in doc.pages}
    page_foreign_ov: dict[int, int] = {p.page_index: 0 for p in doc.pages}
    page_sub_ov: dict[int, int] = {p.page_index: 0 for p in doc.pages}
    reg_foreign_ov: set[str] = set()
    reg_sub_ov: set[str] = set()
    caption_mismatch_binds: set[str] = set()
    cross_page_gap_violations = 0
    unstitched_boundaries = 0

    for iss in legacy_report.issues:
        mapped_code, mapped_sev = LEGACY_QDET_CODE_MAP.get(iss.code, ("Q-PRO-01", "S2"))
        scope = "region" if iss.region_id else ("entity" if iss.bind_id else ("page" if iss.page_index is not None else "exam_set"))
        bn = list(iss.bbox_norm) if iss.bbox_norm else None
        d = add_defect(
            mapped_code,
            severity=mapped_sev,
            scope_level=scope,
            item_id=iss.region_id or iss.bind_id or (f"page_{iss.page_index}" if iss.page_index is not None else doc.document_id),
            page_index=iss.page_index,
            bind_id=iss.bind_id,
            region_id=iss.region_id,
            bbox_norm=bn,
            legacy_code=iss.code,
            message=iss.message,
        )
        if iss.region_id:
            reg_issue_codes.setdefault(iss.region_id, []).append(d.code)
            reg_issue_sevs.setdefault(iss.region_id, []).append(d.severity)
        if iss.bind_id:
            ent_issue_codes.setdefault(iss.bind_id, []).append(d.code)
            ent_issue_sevs.setdefault(iss.bind_id, []).append(d.severity)
        if iss.code == "UNCOVERED_INK_BLOCK" and iss.page_index is not None and bn:
            page_uncovered_blocks.setdefault(iss.page_index, []).append(bn)
        elif iss.code == "FOREIGN_OVERLAP":
            if iss.page_index is not None:
                page_foreign_ov[iss.page_index] = page_foreign_ov.get(iss.page_index, 0) + 1
            if iss.region_id:
                reg_foreign_ov.add(iss.region_id)
        elif iss.code == "SUB_QUESTION_OVERLAP":
            if iss.page_index is not None:
                page_sub_ov[iss.page_index] = page_sub_ov.get(iss.page_index, 0) + 1
            if iss.region_id:
                reg_sub_ov.add(iss.region_id)
        elif iss.code == "FIGURE_CAPTION_MISMATCH" and iss.bind_id:
            caption_mismatch_binds.add(iss.bind_id)
        elif iss.code == "CROSS_PAGE_ON_PAGE_GAP":
            cross_page_gap_violations += 1
        elif iss.code == "UNSTITCHED_CROSS_PAGE_BOUNDARY":
            unstitched_boundaries += 1

    # Helper lookups
    rels_by_bind: dict[str, list[qdet.RelationEdge]] = {}
    for rel in doc.relations:
        rels_by_bind.setdefault(rel.source_bind_id, []).append(rel)
        rels_by_bind.setdefault(rel.target_bind_id, []).append(rel)

    all_region_metrics: list[QDetRegionMetric] = []
    all_page_metrics: list[QDetPageMetric] = []
    cat_acc: dict[str, dict[str, Any]] = {}
    layout_acc: dict[str, dict[str, Any]] = {}

    # 2. Per-Page & Per-Region enhanced pixel + true-polygon-edge + whitelist + reading order probes
    for page in doc.pages:
        p_idx = page.page_index
        pil_im = open_pil_image(target.qdet_images[p_idx]) if p_idx < len(target.qdet_images) else None
        ink_grid: list[int] = []
        tw = th = 0
        page_ink_recall: float | None = None
        if pil_im is not None and page.layout_type != "non_question":
            ink_grid, tw, th = _build_page_ink_grid(pil_im)
            # Compute body ink recall ratio (y in 8%..93%, x in 4%..96%)
            cov_mask = Image.new("L", (tw, th), 0)
            cdraw = ImageDraw.Draw(cov_mask)
            sx, sy = tw / 1000.0, th / 1000.0
            for reg in page.regions:
                pts_s = [(p[0] * sx, p[1] * sy) for p in reg.polygon_norm]
                if len(pts_s) >= 3:
                    cdraw.polygon(pts_s, fill=255)
                    cdraw.line(pts_s + [pts_s[0]], fill=255, width=3)
            cov_bytes = cov_mask.tobytes()
            y0, y1 = int(th * 0.08), int(th * 0.93)
            x0, x1 = int(tw * 0.04), int(tw * 0.96)
            total_body_ink = 0
            covered_body_ink = 0
            for y in range(y0, y1):
                ro = y * tw
                for x in range(x0, x1):
                    if ink_grid[ro + x]:
                        total_body_ink += 1
                        if cov_bytes[ro + x]:
                            covered_body_ink += 1
            if total_body_ink >= 30:
                page_ink_recall = round(covered_body_ink / total_body_ink, 3)

        page_reg_metrics: list[QDetRegionMetric] = []
        page_whitelist_hits = 0
        page_clip_cnt = 0
        page_ws_cnt = 0
        ptis: list[float] = []

        for reg in page.regions:
            r_codes = list(reg_issue_codes.get(reg.region_id, []))
            r_sevs = list(reg_issue_sevs.get(reg.region_id, []))
            area_norm = round(polygon_area(reg.polygon_norm), 1)
            is_non_rect = not qdet.is_rect_polygon(reg.polygon_norm, reg.bbox_norm)

            clip_sides: list[str] = []
            max_edge_ink = 0.0
            ws_tail: float | None = None
            ws_bloat = False
            pti: float | None = None

            if ink_grid and tw > 0 and th > 0:
                clip_sides, max_edge_ink, ws_tail, ws_bloat, pti = _probe_polygon_edges_and_whitespace(
                    reg, ink_grid, tw, th
                )
                if pti is not None:
                    ptis.append(pti)
                if clip_sides and "Q-GEO-01" not in r_codes and reg.category != "handwritten_answer":
                    clip_sev: Severity = "S1" if max_edge_ink >= 0.50 else "S2"
                    d = add_defect(
                        "Q-GEO-01",
                        severity=clip_sev,
                        scope_level="region",
                        page_index=p_idx,
                        bind_id=reg.bind_id,
                        region_id=reg.region_id,
                        bbox_norm=list(reg.bbox_norm),
                        message=f"多边形 {reg.region_id} ({reg.q_label}) 实际边线({'/'.join(clip_sides)})压在密集笔画上 (ink={max_edge_ink:.0%})",
                        metrics={"clipped_sides": clip_sides, "max_edge_ink": max_edge_ink},
                    )
                    r_codes.append(d.code)
                    r_sevs.append(d.severity)
                if ws_bloat and "Q-GEO-02" not in r_codes:
                    d = add_defect(
                        "Q-GEO-02",
                        severity="S1",
                        scope_level="region",
                        page_index=p_idx,
                        bind_id=reg.bind_id,
                        region_id=reg.region_id,
                        bbox_norm=list(reg.bbox_norm),
                        message=f"区域 {reg.region_id} ({reg.q_label}) 底部尾部留白占比 {ws_tail:.0%}，疑似框入空白答题区",
                        metrics={"whitespace_tail_ratio": ws_tail},
                    )
                    r_codes.append(d.code)
                    r_sevs.append(d.severity)

            if clip_sides or "Q-GEO-01" in r_codes:
                page_clip_cnt += 1
            if ws_bloat or "Q-GEO-02" in r_codes:
                page_ws_cnt += 1

            wl_reasons = _check_whitelist_intrusion(reg)
            if wl_reasons:
                page_whitelist_hits += 1
                code_wl = "Q-EXC-02" if any("白名单板块" in r for r in wl_reasons) else "Q-EXC-01"
                d = add_defect(
                    code_wl,
                    severity="S1",
                    scope_level="region",
                    page_index=p_idx,
                    bind_id=reg.bind_id,
                    region_id=reg.region_id,
                    bbox_norm=list(reg.bbox_norm),
                    message=f"区域 {reg.region_id} ({reg.q_label}) 疑似误框排除白名单：{'; '.join(wl_reasons)}",
                )
                r_codes.append(d.code)
                r_sevs.append(d.severity)

            rel_cnt = len(rels_by_bind.get(reg.bind_id, []))
            r_score = 100.0
            for sv in r_sevs:
                r_score -= {"S0": 50.0, "S1": 22.0, "S2": 8.0, "S3": 2.0}[sv]
            rm = QDetRegionMetric(
                region_id=reg.region_id,
                page_index=p_idx,
                q_label=reg.q_label,
                bind_id=reg.bind_id,
                root_bind_id=reg.root_bind_id or reg.bind_id,
                category=reg.category,
                area_norm=area_norm,
                bbox_norm=[round(float(x), 1) for x in reg.bbox_norm],
                vertex_count=len(reg.polygon_norm),
                is_non_rect_polygon=is_non_rect,
                border_clip_sides=clip_sides,
                border_clip_max_ink_ratio=max_edge_ink,
                whitespace_tail_ratio=ws_tail,
                whitespace_bloat_flag=ws_bloat,
                polygon_tightness_index=pti,
                whitelist_intrusion_reasons=wl_reasons,
                has_foreign_overlap=reg.region_id in reg_foreign_ov,
                has_sub_overlap=reg.region_id in reg_sub_ov,
                linked_relation_count=rel_cnt,
                completeness=reg.completeness,
                l1_issue_codes=sorted(set(r_codes)),
                region_score=round(max(0.0, min(100.0, r_score)), 1),
                severity_max=_max_severity(r_sevs),
            )
            page_reg_metrics.append(rm)

            ca = cat_acc.setdefault(reg.category, {"count": 0, "issue_count": 0, "scores": []})
            ca["count"] += 1
            if rm.l1_issue_codes:
                ca["issue_count"] += 1
            ca["scores"].append(rm.region_score)

            # Enqueue region in risk queue
            rscore = 15.0
            reasons: list[str] = []
            if rm.severity_max == "S0":
                rscore += 80.0
                reasons.append(f"L1 S0 阻断: {','.join(rm.l1_issue_codes)}")
            elif rm.severity_max == "S1":
                rscore += 55.0
                reasons.append(f"L1 S1 告警: {','.join(rm.l1_issue_codes)}")
            elif rm.l1_issue_codes:
                rscore += 28.0
                reasons.append(f"L1 告警: {','.join(rm.l1_issue_codes)}")
            if reg.category in ("handwritten_answer", "shared_stem", "shared_figure", "shared_table", "figure", "table", "printed_solution"):
                rscore += 22.0
                reasons.append(f"关系敏感细粒度类 ({reg.category})")
            if reg.completeness != "complete":
                rscore += 25.0
                reasons.append(f"残缺态 ({reg.completeness})")
            if is_non_rect:
                rscore += 12.0
                reasons.append("非矩形多边形贴合核查")
            rscore = min(100.0, rscore)
            prio = "P0" if rscore >= 60.0 else ("P1" if rscore >= 35.0 else "P2")
            risk_queue.append(
                RiskQueueItem(
                    item_id=reg.region_id,
                    scope_level="region",
                    priority=prio,  # type: ignore[arg-type]
                    risk_score=round(rscore, 1),
                    label=f"P{p_idx} {reg.q_label} [{reg.category}]",
                    category=reg.category,
                    page_index=p_idx,
                    bbox_norm=rm.bbox_norm,
                    reasons=reasons or ["常规题框核验"],
                )
            )

        # Page-level reading order monotonicity & question printed_no gap detection
        main_q_regs = [
            r for r in page.regions
            if r.category in ("question", "question_stem", "example_question")
            and r.printed_no
            and r.printed_no.isdigit()
        ]
        # Sort by spatial reading order: (column_index, y1, x1)
        main_q_regs.sort(key=lambda r: (r.column_index, r.bbox_norm[1], r.bbox_norm[0]))
        seq_nums = [int(r.printed_no) for r in main_q_regs if r.printed_no and r.printed_no.isdigit()]
        # Deduplicate adjacent equal numbers (fragments of same question)
        dedup_nums: list[int] = []
        for num in seq_nums:
            if not dedup_nums or dedup_nums[-1] != num:
                dedup_nums.append(num)
        tau = _kendall_tau(dedup_nums)
        q_gaps: list[str] = []
        if len(dedup_nums) >= 2:
            for k in range(len(dedup_nums) - 1):
                a, b = dedup_nums[k], dedup_nums[k + 1]
                # Allow section reset (b == 1), flag small forward skips like 5 -> 7
                if b > a + 1 and (b - a) <= 4:
                    missing = ",".join(str(x) for x in range(a + 1, b))
                    q_gaps.append(f"P{p_idx}: {a}→{b} (疑似缺题号 {missing})")
                    add_defect(
                        "Q-REC-01",
                        severity="S2",
                        scope_level="page",
                        item_id=f"page_{p_idx}",
                        page_index=p_idx,
                        message=f"Page {p_idx} 主干题号序列出现跳号 {a}→{b}（疑似漏框第 {missing} 题或题号误读）",
                    )
        if tau is not None and tau < 0.70 and len(dedup_nums) >= 4:
            add_defect(
                "Q-PRO-01",
                severity="S2",
                scope_level="page",
                item_id=f"page_{p_idx}",
                page_index=p_idx,
                message=f"Page {p_idx} 题号阅读序单调性异常低 (Kendall τ={tau:.2f})，请检查分栏/layout_type 识别或题号误标",
            )

        # Page-level Macro clean merge integrity check
        page_macros = [m for m in doc.macro_boxes if m.page_index == p_idx]
        bad_macros = 0
        reg_by_id_page = {r.region_id: r for r in page.regions}
        for mb in page_macros:
            cats_in_mb = {reg_by_id_page[rid].category for rid in mb.region_ids if rid in reg_by_id_page}
            if ("printed_solution" in cats_in_mb and len(cats_in_mb) > 1) or (
                any(c.startswith("shared_") for c in cats_in_mb) and any(c in ("question", "question_stem", "sub_question") for c in cats_in_mb)
            ):
                bad_macros += 1
        macro_clean_rate = round(1.0 - bad_macros / max(1, len(page_macros)), 3) if page_macros else 1.0

        # Enqueue Page residual recall check
        uncov_list = page_uncovered_blocks.get(p_idx, [])
        risk_queue.append(
            RiskQueueItem(
                item_id=f"residual::page_{p_idx}",
                scope_level="page",
                priority="P0",
                risk_score=95.0 if uncov_list else 85.0,
                label=f"Page {p_idx} ({page.image_name}) 残余墨迹漏框与白名单复核",
                category="residual_recall",
                page_index=p_idx,
                bbox_norm=uncov_list[0] if uncov_list else None,
                reasons=(
                    [f"检测到 {len(uncov_list)} 处大片未框墨迹块"] if uncov_list else ["必检：整页残余墨迹漏框巡检"]
                ),
            )
        )

        p_defects = [d for d in defects if d.page_index == p_idx]
        p_sevs = {"S0": 0, "S1": 0, "S2": 0, "S3": 0}
        for d in p_defects:
            p_sevs[d.severity] += 1
        struct_val_rate = round(
            sum(1 for rm in page_reg_metrics if rm.severity_max != "S0") / max(1, len(page_reg_metrics)), 3
        ) if page_reg_metrics else (1.0 if page.layout_type == "non_question" else 0.0)
        clip_rate = round(page_clip_cnt / max(1, len(page_reg_metrics)), 3) if page_reg_metrics else 0.0
        ws_rate = round(page_ws_cnt / max(1, len(page_reg_metrics)), 3) if page_reg_metrics else 0.0

        p_score = 100.0
        if page_ink_recall is not None and page_ink_recall < 0.85:
            p_score -= (0.85 - page_ink_recall) * 45.0
        p_score -= min(35.0, 14.0 * p_sevs["S0"] + 5.0 * p_sevs["S1"] + 1.5 * p_sevs["S2"])
        p_score = round(max(0.0, min(100.0, p_score)), 1)

        page_entity_ids = {r.bind_id for r in page.regions}
        pm = QDetPageMetric(
            page_index=p_idx,
            image_id=page.image_id,
            image_name=page.image_name,
            printed_page_no=page.printed_page_no,
            layout_type=page.layout_type,
            region_count=len(page_reg_metrics),
            entity_count=len(page_entity_ids),
            structural_validity_rate=struct_val_rate,
            page_ink_recall_ratio=page_ink_recall,
            uncovered_ink_block_count=len(uncov_list),
            border_clip_incident_rate=clip_rate,
            whitespace_bloat_rate=ws_rate,
            avg_polygon_tightness=round(sum(ptis) / len(ptis), 3) if ptis else None,
            whitelist_intrusion_count=page_whitelist_hits,
            reading_order_monotonicity=tau,
            question_no_gaps=q_gaps,
            foreign_overlap_count=page_foreign_ov.get(p_idx, 0),
            sub_overlap_count=page_sub_ov.get(p_idx, 0),
            macro_clean_merge_rate=macro_clean_rate,
            page_score=p_score,
            severity_counts=p_sevs,
        )
        all_region_metrics.extend(page_reg_metrics)
        all_page_metrics.append(pm)

        la = layout_acc.setdefault(page.layout_type, {"pages": 0, "regions": 0, "scores": []})
        la["pages"] += 1
        la["regions"] += len(page_reg_metrics)
        la["scores"].append(p_score)

    # 3. Entity-Level & Relation-Level Probes
    regs_by_bind: dict[str, list[qdet.RegionAnnotation]] = {}
    for page in doc.pages:
        for reg in page.regions:
            regs_by_bind.setdefault(reg.bind_id, []).append(reg)

    entity_by_id = {e.bind_id: e for e in doc.entities}
    all_entity_metrics: list[QDetEntityMetric] = []
    scope_jaccards: list[float] = []
    completeness_meta_ok = 0
    completeness_meta_total = 0
    frag_order_ok = 0
    frag_order_total = 0

    for ent in doc.entities:
        e_regs = regs_by_bind.get(ent.bind_id, [])
        e_codes = list(ent_issue_codes.get(ent.bind_id, []))
        e_sevs = list(ent_issue_sevs.get(ent.bind_id, []))
        for r in e_regs:
            e_codes.extend(reg_issue_codes.get(r.region_id, []))
            e_sevs.extend(reg_issue_sevs.get(r.region_id, []))

        # Fragment numbering compliance
        frag_ok = True
        if len(e_regs) > 1:
            frag_order_total += 1
            indices = sorted(r.part_index for r in e_regs)
            if indices != list(range(1, len(e_regs) + 1)) or any(r.part_total != len(e_regs) for r in e_regs):
                frag_ok = False
                d = add_defect(
                    "Q-REL-06",
                    severity="S2",
                    scope_level="entity",
                    item_id=ent.bind_id,
                    bind_id=ent.bind_id,
                    page_index=ent.page_indices[0] if ent.page_indices else None,
                    message=f"多碎片实体 {ent.q_label} ({ent.bind_id}) 的 part_index/part_total 编号不连续",
                )
                e_codes.append(d.code)
                e_sevs.append(d.severity)
            else:
                frag_order_ok += 1

        # Completeness metadata integrity
        comp_meta_ok = True
        if ent.completeness != "complete":
            completeness_meta_total += 1
            if ent.completeness == "incomplete_cropped" and not any(r.clipped_edges for r in e_regs):
                comp_meta_ok = False
                d = add_defect(
                    "Q-CMP-02",
                    severity="S2",
                    scope_level="entity",
                    item_id=ent.bind_id,
                    bind_id=ent.bind_id,
                    page_index=ent.page_indices[0] if ent.page_indices else None,
                    message=f"边缘裁切残缺实体 {ent.q_label} 未填写 clipped_edges 字段",
                )
                e_codes.append(d.code)
                e_sevs.append(d.severity)
            elif ent.completeness == "incomplete_missing_ref" and not any(r.missing_refs for r in e_regs):
                comp_meta_ok = False
                d = add_defect(
                    "Q-CMP-02",
                    severity="S2",
                    scope_level="entity",
                    item_id=ent.bind_id,
                    bind_id=ent.bind_id,
                    page_index=ent.page_indices[0] if ent.page_indices else None,
                    message=f"缺引用残缺实体 {ent.q_label} 未填写 missing_refs 字段",
                )
                e_codes.append(d.code)
                e_sevs.append(d.severity)
            if comp_meta_ok:
                completeness_meta_ok += 1

        # Shared material declared scope range vs actual linked question numbers (Jaccard)
        shared_jaccard: float | None = None
        if ent.entity_kind == "shared_material":
            hint_texts = " ".join(
                filter(
                    None,
                    [
                        *(r.shared_scope_hint for r in e_regs),
                        *(r.figure_caption for r in e_regs),
                        *(r.first_line_snippet for r in e_regs),
                    ],
                )
            )
            expected_nums = _extract_expected_scope_numbers(hint_texts)
            if expected_nums:
                linked_nums: set[int] = set()
                for rel in doc.relations:
                    if rel.target_bind_id == ent.bind_id and rel.type in ("uses_shared_stem", "uses_shared_figure"):
                        src_ent = entity_by_id.get(rel.source_bind_id)
                        if src_ent and src_ent.printed_no and src_ent.printed_no.isdigit():
                            linked_nums.add(int(src_ent.printed_no))
                union_n = expected_nums | linked_nums
                shared_jaccard = round(len(expected_nums & linked_nums) / max(1, len(union_n)), 3)
                scope_jaccards.append(shared_jaccard)
                if shared_jaccard < 0.99:
                    missing_q = sorted(expected_nums - linked_nums)
                    extra_q = sorted(linked_nums - expected_nums)
                    d = add_defect(
                        "Q-REL-04",
                        severity="S1",
                        scope_level="entity",
                        item_id=ent.bind_id,
                        bind_id=ent.bind_id,
                        page_index=ent.page_indices[0] if ent.page_indices else None,
                        message=(
                            f"公共材料 {ent.q_label} 声明作用域题号 {sorted(expected_nums)} 与实际绑定题号 {sorted(linked_nums)} 不完全一致 "
                            f"(漏绑={missing_q}, 多绑={extra_q})"
                        ),
                        metrics={"expected": sorted(expected_nums), "linked": sorted(linked_nums), "jaccard": shared_jaccard},
                    )
                    e_codes.append(d.code)
                    e_sevs.append(d.severity)

        cap_ok = ent.bind_id not in caption_mismatch_binds
        e_score = 100.0
        for sv in e_sevs:
            e_score -= {"S0": 50.0, "S1": 22.0, "S2": 8.0, "S3": 2.0}[sv]
        all_entity_metrics.append(
            QDetEntityMetric(
                bind_id=ent.bind_id,
                root_bind_id=ent.root_bind_id,
                q_label=ent.q_label,
                entity_kind=ent.entity_kind,
                primary_category=ent.primary_category,
                printed_no=ent.printed_no,
                page_indices=list(ent.page_indices),
                is_cross_page=ent.is_cross_page,
                fragment_count=len(e_regs),
                fragment_order_compliant=frag_ok,
                sub_question_count=len(ent.sub_question_bind_ids),
                linked_figure_count=len(ent.figure_region_ids),
                linked_handwriting_count=len(ent.handwriting_bind_ids),
                shared_ref_count=len(ent.shared_material_bind_ids),
                caption_consistency_pass=cap_ok,
                shared_scope_jaccard=shared_jaccard,
                completeness=ent.completeness,
                completeness_meta_valid=comp_meta_ok,
                l1_issue_codes=sorted(set(e_codes)),
                entity_score=round(max(0.0, min(100.0, e_score)), 1),
                severity_max=_max_severity(e_sevs),
            )
        )

    # Enqueue all adjacent page boundaries for cross-page audit
    gap_pairs_total = 0
    candidate_boundaries = 0
    for idx in range(len(doc.pages) - 1):
        p_cur, p_nxt = doc.pages[idx], doc.pages[idx + 1]
        pno_a = int(p_cur.printed_page_no) if p_cur.printed_page_no and p_cur.printed_page_no.isdigit() else None
        pno_b = int(p_nxt.printed_page_no) if p_nxt.printed_page_no and p_nxt.printed_page_no.isdigit() else None
        has_gap = pno_a is not None and pno_b is not None and (pno_b - pno_a) > 1
        if has_gap:
            gap_pairs_total += 1
        shared_binds = {r.bind_id for r in p_cur.regions} & {r.bind_id for r in p_nxt.regions}
        has_signal = (
            bool(shared_binds)
            or has_gap
            or any(r.ends_incomplete for r in p_cur.regions)
            or any(r.starts_mid_sentence for r in p_nxt.regions)
        )
        if has_signal:
            candidate_boundaries += 1
        risk_queue.append(
            RiskQueueItem(
                item_id=f"boundary::p{idx}_p{idx + 1}",
                scope_level="boundary",
                priority="P0" if (has_gap or shared_binds or has_signal) else "P1",
                risk_score=96.0 if has_gap else (88.0 if shared_binds else (76.0 if has_signal else 45.0)),
                label=f"跨页边界 Page {idx} ↔ Page {idx + 1}" + (f" (页码 {pno_a}→{pno_b})" if pno_a and pno_b else ""),
                category="cross_page_boundary",
                page_index=idx,
                reasons=[
                    *(["检测到印刷页码跳号，严查防缺页误连红线"] if has_gap else []),
                    *(["存在跨页合并实体，需核验语义连贯性"] if shared_binds else []),
                    *(["常规相邻页衔接排查"] if not has_gap and not shared_binds else []),
                ],
            )
        )

    # Relation-level aggregation
    rel_by_type: dict[str, dict[str, Any]] = {}
    dangling_cnt = 0
    for rel in doc.relations:
        ok = rel.source_bind_id in entity_by_id and rel.target_bind_id in entity_by_id
        if not ok:
            dangling_cnt += 1
        rt = rel_by_type.setdefault(rel.type, {"count": 0, "valid": 0, "cross_page": 0})
        rt["count"] += 1
        if ok:
            rt["valid"] += 1
        if rel.cross_page:
            rt["cross_page"] += 1

    sub_regs = [r for p in doc.pages for r in p.regions if r.category == "sub_question"]
    hw_regs = [r for p in doc.pages for r in p.regions if r.category == "handwritten_answer"]
    sol_regs = [r for p in doc.pages for r in p.regions if r.category == "printed_solution"]
    cap_regs = [r for p in doc.pages for r in p.regions if r.figure_caption]

    unlinked_sub = sum(1 for i in legacy_report.issues if i.code == "SUB_QUESTION_UNLINKED")
    unlinked_hw = sum(1 for i in legacy_report.issues if i.code == "HANDWRITING_UNLINKED")
    unlinked_sol = sum(1 for i in legacy_report.issues if i.code == "SOLUTION_UNLINKED")

    sub_link_rate = round(1.0 - unlinked_sub / max(1, len(sub_regs)), 3) if sub_regs else 1.0
    hw_link_rate = round(1.0 - unlinked_hw / max(1, len(hw_regs)), 3) if hw_regs else 1.0
    sol_link_rate = round(1.0 - unlinked_sol / max(1, len(sol_regs)), 3) if sol_regs else 1.0
    cap_cons_rate = round(1.0 - len(caption_mismatch_binds) / max(1, len(cap_regs)), 3) if cap_regs else 1.0
    shared_scope_cov = round(sum(scope_jaccards) / len(scope_jaccards), 3) if scope_jaccards else None
    gap_safety_rate = 0.0 if cross_page_gap_violations > 0 else 1.0
    boundary_res_rate = round(1.0 - unstitched_boundaries / max(1, candidate_boundaries), 3) if candidate_boundaries else 1.0

    rel_metric = QDetRelationLevelMetric(
        total_relations=len(doc.relations),
        valid_relations=len(doc.relations) - dangling_cnt,
        dangling_relations=dangling_cnt,
        by_type=rel_by_type,
        sub_question_linkage_rate=sub_link_rate,
        handwriting_linkage_rate=hw_link_rate,
        solution_linkage_rate=sol_link_rate,
        figure_caption_consistency_rate=cap_cons_rate,
        shared_material_scope_coverage=shared_scope_cov,
        cross_page_gap_safety_rate=gap_safety_rate,
        cross_page_boundary_resolution_rate=boundary_res_rate,
    )

    risk_queue.sort(key=lambda r: -r.risk_score)

    # 4. Exam-Set Level Metrics & L1 6-Dimension Scores
    page_scores = [pm.page_score for pm in all_page_metrics] or [0.0]
    sorted_ps = sorted(page_scores)
    p10_idx = max(0, int(math.floor(len(sorted_ps) * 0.1)))

    comp_meta_integrity = round(completeness_meta_ok / completeness_meta_total, 3) if completeness_meta_total else 1.0
    frag_compliance = round(frag_order_ok / frag_order_total, 3) if frag_order_total else 1.0
    macro_clean_int = round(sum(pm.macro_clean_merge_rate for pm in all_page_metrics) / max(1, len(all_page_metrics)), 3) if all_page_metrics else 1.0

    # Dimension L1 scores
    ink_recalls = [pm.page_ink_recall_ratio for pm in all_page_metrics if pm.page_ink_recall_ratio is not None]
    avg_ink_recall = sum(ink_recalls) / len(ink_recalls) if ink_recalls else 1.0
    total_uncov = sum(pm.uncovered_ink_block_count for pm in all_page_metrics)
    total_wl = sum(pm.whitelist_intrusion_count for pm in all_page_metrics)
    non_q_viol = sum(1 for i in legacy_report.issues if i.code in ("NON_QUESTION_REGIONS", "EMPTY_QUESTION_PAGE"))
    d1_l1 = max(0.0, min(100.0, 100.0 - max(0.0, (0.90 - avg_ink_recall) * 60.0) - total_uncov * 8.0 - total_wl * 9.0 - non_q_viol * 35.0))

    avg_clip = sum(pm.border_clip_incident_rate for pm in all_page_metrics) / max(1, len(all_page_metrics))
    avg_ws = sum(pm.whitespace_bloat_rate for pm in all_page_metrics) / max(1, len(all_page_metrics))
    tot_fov = sum(pm.foreign_overlap_count for pm in all_page_metrics)
    tot_sov = sum(pm.sub_overlap_count for pm in all_page_metrics)
    topo_errs = sum(1 for i in legacy_report.issues if i.code in ("INVALID_POLYGON", "SELF_INTERSECTING_POLYGON", "DUPLICATE_REGION"))
    d2_l1 = max(0.0, min(100.0, 100.0 - avg_clip * 35.0 - avg_ws * 30.0 - tot_fov * 18.0 - tot_sov * 10.0 - topo_errs * 25.0))

    d3_l1 = max(0.0, min(100.0, 100.0 - sum(10.0 for d in defects if d.dimension == "D3_category_granularity")))

    d4_l1 = max(
        0.0,
        min(
            100.0,
            100.0
            - (1.0 - cap_cons_rate) * 45.0
            - (1.0 - sub_link_rate) * 25.0
            - (1.0 - hw_link_rate) * 20.0
            - (1.0 - sol_link_rate) * 20.0
            - (1.0 - (shared_scope_cov if shared_scope_cov is not None else 1.0)) * 25.0
            - dangling_cnt * 20.0
            - (1.0 - frag_compliance) * 15.0,
        ),
    )

    d5_l1 = max(
        0.0,
        min(
            100.0,
            100.0
            - (50.0 if cross_page_gap_violations > 0 else 0.0)
            - (1.0 - boundary_res_rate) * 30.0
            - (1.0 - comp_meta_integrity) * 20.0
            - sum(8.0 for i in legacy_report.issues if i.code in ("EDGE_CLIP_CANDIDATE", "ORPHAN_FIGURE_UNFLAGGED")),
        ),
    )

    d6_l1 = 100.0
    if target.blind_vault.revision_integrity_pass is False:
        d6_l1 -= 45.0
    d6_l1 -= (1.0 - macro_clean_int) * 30.0
    d6_l1 -= sum(15.0 for d in defects if d.dimension == "D6_metadata_process_integrity" and d.severity == "S0")
    d6_l1 -= sum(8.0 for d in defects if d.dimension == "D6_metadata_process_integrity" and d.severity in ("S1", "S2"))
    d6_l1 = max(0.0, min(100.0, d6_l1))

    l1_dims = {
        "D1_recall_exclusion_purity": round(d1_l1, 1),
        "D2_polygon_tightness_conflict": round(d2_l1, 1),
        "D3_category_granularity": round(d3_l1, 1),
        "D4_relation_graph_binding": round(d4_l1, 1),
        "D5_cross_page_completeness": round(d5_l1, 1),
        "D6_metadata_process_integrity": round(d6_l1, 1),
    }

    cat_breakdown = {
        k: {
            "count": v["count"],
            "issue_count": v["issue_count"],
            "pass_rate": round(1.0 - v["issue_count"] / max(1, v["count"]), 3),
            "mean_score": round(sum(v["scores"]) / max(1, len(v["scores"])), 1),
        }
        for k, v in cat_acc.items()
    }
    layout_breakdown = {
        k: {
            "pages": v["pages"],
            "regions": v["regions"],
            "mean_page_score": round(sum(v["scores"]) / max(1, len(v["scores"])), 1),
        }
        for k, v in layout_acc.items()
    }

    cost_total = target.trace_meta.get("cost_cny")
    valid_ent_cnt = sum(1 for e in all_entity_metrics if e.severity_max != "S0")
    cost_per_ent = round(float(cost_total) / max(1, valid_ent_cnt), 5) if isinstance(cost_total, (int, float)) else None

    set_metric = QDetExamSetMetric(
        document_id=doc.document_id,
        document_name=doc.document_name,
        page_count=len(doc.pages),
        total_regions=len(all_region_metrics),
        total_entities=len(all_entity_metrics),
        total_relations=len(doc.relations),
        macro_box_count=len(doc.macro_boxes),
        cross_page_entities=sum(1 for e in doc.entities if e.is_cross_page),
        incomplete_entities=sum(1 for e in doc.entities if e.completeness != "complete"),
        cross_page_gap_safety_rate=gap_safety_rate,
        cross_page_boundary_resolution_rate=boundary_res_rate,
        completeness_metadata_integrity=comp_meta_integrity,
        macro_clean_merge_integrity=macro_clean_int,
        fragment_numbering_compliance=frag_compliance,
        page_score_mean=round(sum(page_scores) / len(page_scores), 1),
        page_score_min=round(min(page_scores), 1),
        page_score_p10=round(sorted_ps[p10_idx], 1),
        category_breakdown=cat_breakdown,
        layout_breakdown=layout_breakdown,
        cost_cny_total=cost_total if isinstance(cost_total, (int, float)) else None,
        cost_per_valid_entity=cost_per_ent,
    )

    return QDetProbeResult(
        hierarchical=HierarchicalMetrics(
            task="question-det",
            levels=["region", "entity", "relation", "page", "exam_set"],
            regions=all_region_metrics,
            entities=all_entity_metrics,
            relations=rel_metric,
            pages=all_page_metrics,
            exam_set=set_metric,
        ),
        defects=defects,
        risk_queue=risk_queue,
        l1_dimension_scores=l1_dims,
        legacy_validation_report=legacy_report.model_dump(),
    )
