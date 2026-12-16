"""Reference-based Ground Truth matching & benchmark metrics (pure Python + Pillow).

Implements exact Kuhn-Munkres (Hungarian) optimal assignment, rasterized polygon/mask IoU,
Boundary F1 (BF1), Point PCK/NME, Line Chamfer/HD95/Line-F1, Entity-Level Multi-Page EM F1,
8-Class Relation Graph F1, and 13-Class Confusion Matrix without numpy/scipy dependencies.
"""
from __future__ import annotations

import math
from typing import Any

from PIL import Image, ImageDraw, ImageFilter

from .adapters import NormalizedEvalTarget, NormalizedGroundingElement
from .grounding_probes import _extract_add_sub_polygons, _rasterize_element_mask
from .schemas import EvalDefect
from .taxonomy import TAXONOMY_BY_CODE


# ---------------------------------------------------------------------------
# Pure-Python Hungarian Algorithm (O(n^3) Kuhn-Munkres for maximizing score)
# ---------------------------------------------------------------------------


def hungarian_maximize(score_matrix: list[list[float]]) -> list[tuple[int, int, float]]:
    """Return optimal 1-to-1 assignment [(row, col, score), ...] maximizing total score."""
    n_rows = len(score_matrix)
    if n_rows == 0:
        return []
    n_cols = len(score_matrix[0])
    if n_cols == 0:
        return []

    transposed = False
    mat = score_matrix
    if n_rows > n_cols:
        mat = [[score_matrix[r][c] for r in range(n_rows)] for c in range(n_cols)]
        n_rows, n_cols = n_cols, n_rows
        transposed = True

    max_val = max((max(row) for row in mat), default=0.0)
    cost = [[max_val - mat[r][c] for c in range(n_cols)] for r in range(n_rows)]

    # 1-indexed standard Hungarian algorithm
    u = [0.0] * (n_rows + 1)
    v = [0.0] * (n_cols + 1)
    p = [0] * (n_cols + 1)
    way = [0] * (n_cols + 1)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (n_cols + 1)
        used = [False] * (n_cols + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs: list[tuple[int, int, float]] = []
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            r, c = p[j] - 1, j - 1
            if transposed:
                pairs.append((c, r, score_matrix[c][r]))
            else:
                pairs.append((r, c, score_matrix[r][c]))
    return pairs


# ---------------------------------------------------------------------------
# Mask IoU, Boundary F1, Point PCK, Line Chamfer/HD95/F1
# ---------------------------------------------------------------------------


def raster_polygon_norm(polygon_norm: list[list[float]], w: int, h: int) -> Image.Image:
    im = Image.new("L", (w, h), 0)
    pts = [(p[0] * w / 1000.0, p[1] * h / 1000.0) for p in polygon_norm]
    if len(pts) >= 3:
        ImageDraw.Draw(im).polygon(pts, fill=255)
    return im


def mask_iou_and_counts(m1: Image.Image, m2: Image.Image) -> tuple[float, int, int]:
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
    return ((inter / union) if union > 0 else 0.0), inter, union


def boundary_f1(m_pred: Image.Image, m_gt: Image.Image, tol_px: int = 2) -> float:
    """Compute Boundary F1 (BF1) between two binary masks using Pillow MinFilter/MaxFilter dilation."""
    k = max(3, tol_px * 2 + 1)
    if k % 2 == 0:
        k += 1

    def _edge_img(m: Image.Image) -> Image.Image:
        eroded = m.filter(ImageFilter.MinFilter(3))
        eb = bytes(255 if (a > 127 and b <= 127) else 0 for a, b in zip(m.tobytes(), eroded.tobytes()))
        return Image.frombytes("L", m.size, eb)

    ep = _edge_img(m_pred)
    eg = _edge_img(m_gt)
    dp = ep.filter(ImageFilter.MaxFilter(k)).tobytes()
    dg = eg.filter(ImageFilter.MaxFilter(k)).tobytes()
    epb = ep.tobytes()
    egb = eg.tobytes()

    p_tot = sum(1 for v in epb if v > 127)
    g_tot = sum(1 for v in egb if v > 127)
    if p_tot == 0 and g_tot == 0:
        return 1.0
    if p_tot == 0 or g_tot == 0:
        return 0.0
    p_hit = sum(1 for a, b in zip(epb, dg) if a > 127 and b > 127)
    g_hit = sum(1 for a, b in zip(egb, dp) if a > 127 and b > 127)
    prec = p_hit / p_tot
    rec = g_hit / g_tot
    return round((2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0, 4)


def _resample_polyline(points: list[tuple[float, float]], count: int = 64) -> list[tuple[float, float]]:
    if not points:
        return []
    if len(points) == 1:
        return [points[0]] * count
    cum = [0.0]
    for i in range(1, len(points)):
        cum.append(cum[-1] + math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]))
    total = cum[-1]
    if total <= 1e-6:
        return [points[0]] * count
    out: list[tuple[float, float]] = []
    seg_idx = 0
    for k in range(count):
        target_d = total * (k / max(1, count - 1))
        while seg_idx < len(cum) - 2 and cum[seg_idx + 1] < target_d:
            seg_idx += 1
        seg_len = max(1e-6, cum[seg_idx + 1] - cum[seg_idx])
        t = max(0.0, min(1.0, (target_d - cum[seg_idx]) / seg_len))
        x = points[seg_idx][0] + t * (points[seg_idx + 1][0] - points[seg_idx][0])
        y = points[seg_idx][1] + t * (points[seg_idx + 1][1] - points[seg_idx][1])
        out.append((x, y))
    return out


def line_metrics(
    pts_pred: list[tuple[float, float]],
    pts_gt: list[tuple[float, float]],
    diag: float,
) -> dict[str, float]:
    sp = _resample_polyline(pts_pred, 64)
    sg = _resample_polyline(pts_gt, 64)
    if not sp or not sg or diag <= 0:
        return {"chamfer_norm": 1.0, "hd95_norm": 1.0, "line_f1": 0.0}
    d_p2g = [min(math.hypot(a[0] - b[0], a[1] - b[1]) for b in sg) / diag for a in sp]
    d_g2p = [min(math.hypot(a[0] - b[0], a[1] - b[1]) for a in sp) / diag for b in sg]
    chamfer = 0.5 * (sum(d_p2g) / len(d_p2g) + sum(d_g2p) / len(d_g2p))
    all_d = sorted(d_p2g + d_g2p)
    hd95 = all_d[min(len(all_d) - 1, int(len(all_d) * 0.95))]
    tol = 0.015
    prec = sum(1 for d in d_p2g if d <= tol) / len(d_p2g)
    rec = sum(1 for d in d_g2p if d <= tol) / len(d_g2p)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "chamfer_norm": round(chamfer, 4),
        "hd95_norm": round(hd95, 4),
        "line_f1": round(f1, 4),
    }


def _extract_point_from_element(el: NormalizedGroundingElement) -> tuple[float, float] | None:
    for sh in el.shapes:
        if sh.get("kind") == "point" and isinstance(sh.get("point"), dict):
            return (float(sh["point"]["x"]), float(sh["point"]["y"]))
    return None


def _extract_line_from_element(el: NormalizedGroundingElement) -> tuple[list[tuple[float, float]], str]:
    for sh in el.shapes:
        if sh.get("kind") == "line":
            pts = [(float(p["x"]), float(p["y"])) for p in (sh.get("points") or []) if "x" in p and "y" in p]
            return pts, str(sh.get("lineKind") or "segment")
    return [], "segment"


# ---------------------------------------------------------------------------
# Grounding GT Benchmark
# ---------------------------------------------------------------------------


def evaluate_grounding_against_gt(
    pred: NormalizedEvalTarget,
    gt: NormalizedEvalTarget,
) -> dict[str, Any]:
    """Evaluate predicted Grounding target against Ground Truth."""
    gt_imgs_by_name = {im.file_name: im for im in gt.grounding_images}
    gt_imgs_by_id = {im.image_id: im for im in gt.grounding_images}

    ious: list[float] = []
    gious: list[float] = []
    bf1s: list[float] = []
    tot_inter = 0
    tot_union = 0
    pck_errs: list[float] = []
    line_f1s: list[float] = []
    line_kind_hits: list[int] = []
    neg_gt_total = 0
    neg_gt_hit = 0
    pos_gt_total = 0
    pos_gt_hit = 0
    multi_inst_f1s: list[float] = []
    exact_counts: list[int] = []
    by_category: dict[str, dict[str, Any]] = {}
    per_query_results: list[dict[str, Any]] = []
    gt_defects: list[dict[str, Any]] = []

    for idx, p_img in enumerate(pred.grounding_images):
        g_img = (
            gt_imgs_by_id.get(p_img.image_id)
            or gt_imgs_by_name.get(p_img.file_name)
            or (gt.grounding_images[idx] if idx < len(gt.grounding_images) else None)
        )
        if g_img is None:
            continue
        w = max(1, g_img.width or p_img.width)
        h = max(1, g_img.height or p_img.height)
        diag = math.hypot(w, h)
        # Raster grid <= 256px long side for fast exact IoU/BF1
        scale = min(1.0, 256.0 / max(w, h))
        rw = max(16, int(round(w * scale)))
        rh = max(16, int(round(h * scale)))

        p_el_map = {e.element_id: e for e in p_img.elements}
        g_el_map = {e.element_id: e for e in g_img.elements}
        p_ex_by_text = {(e.query_type, e.text.strip()): e for e in p_img.expressions}
        p_ex_by_id = {e.query_id: e for e in p_img.expressions}

        matched_pred_qids: set[str] = set()
        for g_ex in g_img.expressions:
            p_ex = p_ex_by_text.get((g_ex.query_type, g_ex.text.strip())) or p_ex_by_id.get(g_ex.query_id)
            cat_bucket = by_category.setdefault(g_ex.query_type, {"count": 0, "ious": [], "bf1s": [], "pass": 0})
            cat_bucket["count"] += 1

            if g_ex.query_type == "no_target":
                neg_gt_total += 1
                is_empty_pred = p_ex is not None and (p_ex.query_type == "no_target" and len(p_ex.element_ids) == 0)
                if is_empty_pred:
                    neg_gt_hit += 1
                    gious.append(1.0)
                    cat_bucket["pass"] += 1
                else:
                    gious.append(0.0)
                    gt_defects.append(
                        {
                            "code": "G-NEG-01",
                            "severity": "S1",
                            "image_id": p_img.image_id,
                            "query_id": p_ex.query_id if p_ex else g_ex.query_id,
                            "message": f"GT 拒识 Query '{g_ex.text}' 预测未正确拒识",
                        }
                    )
                if p_ex:
                    matched_pred_qids.add(p_ex.query_id)
                continue

            pos_gt_total += 1
            if p_ex is None or not p_ex.element_ids:
                gious.append(0.0)
                ious.append(0.0)
                cat_bucket["ious"].append(0.0)
                gt_defects.append(
                    {
                        "code": "G-COV-01",
                        "severity": "S1",
                        "image_id": p_img.image_id,
                        "query_id": g_ex.query_id,
                        "message": f"GT Query '{g_ex.text}' ({g_ex.query_type}) 在预测中漏标或被误拒识",
                    }
                )
                continue

            matched_pred_qids.add(p_ex.query_id)
            pos_gt_hit += 1
            p_els = [p_el_map[eid] for eid in p_ex.element_ids if eid in p_el_map]
            g_els = [g_el_map[eid] for eid in g_ex.element_ids if eid in g_el_map]
            exact_counts.append(1 if len(p_els) == len(g_els) else 0)

            if g_ex.query_type == "point":
                p_pts = [pt for el in p_els if (pt := _extract_point_from_element(el)) is not None]
                g_pts = [pt for el in g_els if (pt := _extract_point_from_element(el)) is not None]
                if p_pts and g_pts:
                    mat = [[max(0.0, 1.0 - math.hypot(a[0] - b[0], a[1] - b[1]) / diag) for b in g_pts] for a in p_pts]
                    pairs = hungarian_maximize(mat)
                    errs = [1.0 - sc for _, _, sc in pairs]
                    err = sum(errs) / max(1, len(errs))
                    pck_errs.append(err)
                    if err <= 0.02:
                        cat_bucket["pass"] += 1
                    per_query_results.append({"query_id": p_ex.query_id, "query_type": "point", "pck_err": round(err, 4)})
            elif g_ex.query_type == "line":
                p_lines = [_extract_line_from_element(el) for el in p_els]
                g_lines = [_extract_line_from_element(el) for el in g_els]
                if p_lines and g_lines:
                    lm = line_metrics(p_lines[0][0], g_lines[0][0], diag)
                    line_f1s.append(lm["line_f1"])
                    line_kind_hits.append(1 if p_lines[0][1] == g_lines[0][1] else 0)
                    if lm["line_f1"] >= 0.70:
                        cat_bucket["pass"] += 1
                    per_query_results.append({"query_id": p_ex.query_id, "query_type": "line", **lm})
            else:
                # Region union IoU + multi-instance Hungarian F1
                m_p_union = Image.new("L", (rw, rh), 0)
                m_g_union = Image.new("L", (rw, rh), 0)
                p_masks = [_rasterize_element_mask(el, rw, rh, w, h) for el in p_els]
                g_masks = [_rasterize_element_mask(el, rw, rh, w, h) for el in g_els]
                for mp in p_masks:
                    m_p_union = Image.composite(Image.new("L", (rw, rh), 255), m_p_union, mp)
                for mg in g_masks:
                    m_g_union = Image.composite(Image.new("L", (rw, rh), 255), m_g_union, mg)
                iou, inter, union = mask_iou_and_counts(m_p_union, m_g_union)
                bf = boundary_f1(m_p_union, m_g_union, tol_px=2)
                tot_inter += inter
                tot_union += union
                ious.append(iou)
                gious.append(iou)
                bf1s.append(bf)
                cat_bucket["ious"].append(iou)
                cat_bucket["bf1s"].append(bf)
                if iou >= 0.70:
                    cat_bucket["pass"] += 1
                elif iou < 0.50:
                    gt_defects.append(
                        {
                            "code": "G-LOC-01",
                            "severity": "S1",
                            "image_id": p_img.image_id,
                            "query_id": p_ex.query_id,
                            "message": f"GT 对比偏位：Query '{g_ex.text}' Mask IoU={iou:.3f} (<0.50), BF1={bf:.3f}",
                        }
                    )
                if len(g_masks) >= 1 and len(p_masks) >= 1:
                    smat = [[mask_iou_and_counts(mp, mg)[0] for mg in g_masks] for mp in p_masks]
                    pairs = hungarian_maximize(smat)
                    tp = sum(1 for _, _, sc in pairs if sc >= 0.50)
                    prec = tp / len(p_masks)
                    rec = tp / len(g_masks)
                    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
                    multi_inst_f1s.append(f1)
                per_query_results.append(
                    {"query_id": p_ex.query_id, "query_type": g_ex.query_type, "iou": round(iou, 4), "bf1": bf}
                )

    miou = round(sum(ious) / len(ious), 4) if ious else None
    ciou = round(tot_inter / tot_union, 4) if tot_union > 0 else None
    giou = round(sum(gious) / len(gious), 4) if gious else None
    mbf1 = round(sum(bf1s) / len(bf1s), 4) if bf1s else None
    pr50 = round(sum(1 for x in ious if x >= 0.50) / len(ious), 4) if ious else None
    pr70 = round(sum(1 for x in ious if x >= 0.70) / len(ious), 4) if ious else None
    pr90 = round(sum(1 for x in ious if x >= 0.90) / len(ious), 4) if ious else None
    n_acc = round(neg_gt_hit / neg_gt_total, 4) if neg_gt_total else None
    t_acc = round(pos_gt_hit / pos_gt_total, 4) if pos_gt_total else None

    # Dimension GT sub-scores (0..100)
    gt_dim_scores: dict[str, float] = {}
    if miou is not None:
        gt_dim_scores["D1_localization_geometry"] = round(min(100.0, (0.65 * miou + 0.35 * (pr70 or miou)) * 105.0), 1)
    if mbf1 is not None:
        gt_dim_scores["D2_boundary_mask_fidelity"] = round(min(100.0, (0.5 * (miou or mbf1) + 0.5 * mbf1) * 105.0), 1)
    if t_acc is not None or n_acc is not None:
        sem_parts = [x for x in (t_acc, n_acc) if x is not None]
        gt_dim_scores["D3_semantic_taxonomy"] = round((sum(sem_parts) / len(sem_parts)) * 100.0, 1)
    if multi_inst_f1s:
        gt_dim_scores["D4_recall_granularity"] = round((sum(multi_inst_f1s) / len(multi_inst_f1s)) * 100.0, 1)

    return {
        "task": "grounding",
        "mIoU": miou,
        "cIoU": ciou,
        "gIoU": giou,
        "mBF1": mbf1,
        "Pr@0.5": pr50,
        "Pr@0.7": pr70,
        "Pr@0.9": pr90,
        "point_PCK@0.02": round(sum(1 for e in pck_errs if e <= 0.02) / len(pck_errs), 4) if pck_errs else None,
        "point_NME": round(sum(pck_errs) / len(pck_errs), 4) if pck_errs else None,
        "line_F1": round(sum(line_f1s) / len(line_f1s), 4) if line_f1s else None,
        "line_kind_acc": round(sum(line_kind_hits) / len(line_kind_hits), 4) if line_kind_hits else None,
        "multi_instance_F1": round(sum(multi_inst_f1s) / len(multi_inst_f1s), 4) if multi_inst_f1s else None,
        "exact_count_acc": round(sum(exact_counts) / len(exact_counts), 4) if exact_counts else None,
        "N_Acc": n_acc,
        "T_Acc": t_acc,
        "by_category": {
            k: {
                "count": v["count"],
                "mIoU": round(sum(v["ious"]) / len(v["ious"]), 4) if v["ious"] else None,
                "mBF1": round(sum(v["bf1s"]) / len(v["bf1s"]), 4) if v["bf1s"] else None,
                "pass_rate": round(v["pass"] / max(1, v["count"]), 4),
            }
            for k, v in by_category.items()
        },
        "dimension_scores": gt_dim_scores,
        "per_query": per_query_results,
        "gt_defects": gt_defects,
    }


# ---------------------------------------------------------------------------
# Question-Det GT Benchmark
# ---------------------------------------------------------------------------


def evaluate_qdet_against_gt(
    pred: NormalizedEvalTarget,
    gt: NormalizedEvalTarget,
) -> dict[str, Any]:
    """Evaluate predicted QuestionDetectionDocument against Ground Truth document."""
    pdoc = pred.qdet_doc
    gdoc = gt.qdet_doc
    if pdoc is None or gdoc is None:
        return {}

    rw, rh = 200, 280
    reg_ious: list[float] = []
    reg_bf1s: list[float] = []
    reg_tp50 = 0
    reg_tp75 = 0
    reg_tp90 = 0
    total_pred_regs = 0
    total_gt_regs = 0
    cat_confusion: dict[str, dict[str, int]] = {}
    cat_tp: dict[str, int] = {}
    cat_fp: dict[str, int] = {}
    cat_fn: dict[str, int] = {}
    matched_region_pairs: list[dict[str, Any]] = []
    gt_defects: list[dict[str, Any]] = []

    p_pages_by_idx = {p.page_index: p for p in pdoc.pages}
    g_pages_by_idx = {p.page_index: p for p in gdoc.pages}

    # Pre-rasterize regions per page for both Region matching and Entity multi-page union matching
    p_reg_masks: dict[str, Image.Image] = {}
    g_reg_masks: dict[str, Image.Image] = {}

    for p_idx in sorted(set(p_pages_by_idx.keys()) | set(g_pages_by_idx.keys())):
        pp = p_pages_by_idx.get(p_idx)
        gp = g_pages_by_idx.get(p_idx)
        p_regs = pp.regions if pp else []
        g_regs = gp.regions if gp else []
        total_pred_regs += len(p_regs)
        total_gt_regs += len(g_regs)

        pmasks = [raster_polygon_norm(r.polygon_norm, rw, rh) for r in p_regs]
        gmasks = [raster_polygon_norm(r.polygon_norm, rw, rh) for r in g_regs]
        for r, m in zip(p_regs, pmasks):
            p_reg_masks[r.region_id] = m
        for r, m in zip(g_regs, gmasks):
            g_reg_masks[r.region_id] = m

        if not p_regs and not g_regs:
            continue
        smat = [[mask_iou_and_counts(pm, gm)[0] for gm in gmasks] for pm in pmasks]
        pairs = hungarian_maximize(smat)
        matched_p: set[int] = set()
        matched_g: set[int] = set()

        for pi, gi, iou in pairs:
            if iou < 0.30:
                continue
            matched_p.add(pi)
            matched_g.add(gi)
            pr, gr = p_regs[pi], g_regs[gi]
            bf = boundary_f1(pmasks[pi], gmasks[gi], tol_px=2)
            reg_ious.append(iou)
            reg_bf1s.append(bf)
            if iou >= 0.50:
                reg_tp50 += 1
            if iou >= 0.75:
                reg_tp75 += 1
            if iou >= 0.90:
                reg_tp90 += 1
            cat_confusion.setdefault(gr.category, {})
            cat_confusion[gr.category][pr.category] = cat_confusion[gr.category].get(pr.category, 0) + 1
            if pr.category == gr.category and iou >= 0.50:
                cat_tp[gr.category] = cat_tp.get(gr.category, 0) + 1
            else:
                cat_fp[pr.category] = cat_fp.get(pr.category, 0) + 1
                cat_fn[gr.category] = cat_fn.get(gr.category, 0) + 1
                if pr.category != gr.category:
                    gt_defects.append(
                        {
                            "code": "Q-CAT-05",
                            "severity": "S1",
                            "page_index": p_idx,
                            "region_id": pr.region_id,
                            "bind_id": pr.bind_id,
                            "message": f"GT 类别错配：{pr.region_id} 预测为 {pr.category}，GT 为 {gr.category} (IoU={iou:.2f})",
                        }
                    )
            matched_region_pairs.append(
                {
                    "page_index": p_idx,
                    "pred_region_id": pr.region_id,
                    "gt_region_id": gr.region_id,
                    "pred_category": pr.category,
                    "gt_category": gr.category,
                    "iou": round(iou, 4),
                    "bf1": bf,
                }
            )

        for pi, pr in enumerate(p_regs):
            if pi not in matched_p:
                cat_fp[pr.category] = cat_fp.get(pr.category, 0) + 1
                gt_defects.append(
                    {
                        "code": "Q-EXC-01",
                        "severity": "S1",
                        "page_index": p_idx,
                        "region_id": pr.region_id,
                        "bind_id": pr.bind_id,
                        "message": f"GT 误框 (FP)：Page {p_idx} 区域 {pr.region_id} ({pr.q_label}/{pr.category}) 在 GT 中无匹配",
                    }
                )
        for gi, gr in enumerate(g_regs):
            if gi not in matched_g:
                cat_fn[gr.category] = cat_fn.get(gr.category, 0) + 1
                gt_defects.append(
                    {
                        "code": "Q-REC-01" if gr.category in ("question", "question_stem", "example_question") else "Q-REC-02",
                        "severity": "S0" if gr.category in ("question", "question_stem", "example_question") else "S1",
                        "page_index": p_idx,
                        "bbox_norm": list(gr.bbox_norm),
                        "message": f"GT 漏框 (FN)：Page {p_idx} 真值 {gr.q_label} ({gr.category}) 未被检出",
                    }
                )

    # Entity-Level Multi-Page Union IoU Exact Match
    p_ent_masks: dict[str, dict[int, Image.Image]] = {}
    for p in pdoc.pages:
        for r in p.regions:
            m = p_reg_masks[r.region_id]
            cur = p_ent_masks.setdefault(r.bind_id, {}).get(p.page_index)
            p_ent_masks[r.bind_id][p.page_index] = m if cur is None else Image.composite(Image.new("L", (rw, rh), 255), cur, m)

    g_ent_masks: dict[str, dict[int, Image.Image]] = {}
    for p in gdoc.pages:
        for r in p.regions:
            m = g_reg_masks[r.region_id]
            cur = g_ent_masks.setdefault(r.bind_id, {}).get(p.page_index)
            g_ent_masks[r.bind_id][p.page_index] = m if cur is None else Image.composite(Image.new("L", (rw, rh), 255), cur, m)

    def _entity_union_iou(m_a: dict[int, Image.Image], m_b: dict[int, Image.Image]) -> float:
        inter = 0
        union = 0
        for pi in set(m_a.keys()) | set(m_b.keys()):
            ma = m_a.get(pi)
            mb = m_b.get(pi)
            if ma is not None and mb is not None:
                _, ic, uc = mask_iou_and_counts(ma, mb)
                inter += ic
                union += uc
            elif ma is not None:
                union += sum(1 for v in ma.tobytes() if v > 127)
            elif mb is not None:
                union += sum(1 for v in mb.tobytes() if v > 127)
        return (inter / union) if union > 0 else 0.0

    p_ents = pdoc.entities
    g_ents = gdoc.entities
    ent_mat = [
        [_entity_union_iou(p_ent_masks.get(pe.bind_id, {}), g_ent_masks.get(ge.bind_id, {})) for ge in g_ents]
        for pe in p_ents
    ]
    ent_pairs = hungarian_maximize(ent_mat)
    pred_to_gt_bind: dict[str, str] = {}
    ent_em_tp = 0
    comp_tp = 0
    comp_total = 0
    cp_tp = 0
    cp_pred = sum(1 for e in p_ents if e.is_cross_page)
    cp_gt = sum(1 for e in g_ents if e.is_cross_page)

    for pi, gi, eiou in ent_pairs:
        if eiou >= 0.50:
            pe, ge = p_ents[pi], g_ents[gi]
            pred_to_gt_bind[pe.bind_id] = ge.bind_id
            comp_total += 1
            if pe.completeness == ge.completeness:
                comp_tp += 1
            if eiou >= 0.75 and set(pe.page_indices) == set(ge.page_indices):
                ent_em_tp += 1
            if pe.is_cross_page and ge.is_cross_page and set(pe.page_indices) == set(ge.page_indices):
                cp_tp += 1

    ent_prec = ent_em_tp / max(1, len(p_ents)) if p_ents else 0.0
    ent_rec = ent_em_tp / max(1, len(g_ents)) if g_ents else 0.0
    ent_f1 = round((2 * ent_prec * ent_rec / (ent_prec + ent_rec)) if (ent_prec + ent_rec) > 0 else 0.0, 4)

    cp_prec = cp_tp / max(1, cp_pred) if cp_pred else (1.0 if cp_gt == 0 else 0.0)
    cp_rec = cp_tp / max(1, cp_gt) if cp_gt else (1.0 if cp_pred == 0 else 0.0)
    cp_f1 = round((2 * cp_prec * cp_rec / (cp_prec + cp_rec)) if (cp_prec + cp_rec) > 0 else 0.0, 4)

    # 8-Class Relation Graph F1 (mapped onto matched GT bind_ids)
    gt_rel_set = {(r.source_bind_id, r.type, r.target_bind_id) for r in gdoc.relations}
    pred_rel_mapped = {
        (pred_to_gt_bind[r.source_bind_id], r.type, pred_to_gt_bind[r.target_bind_id])
        for r in pdoc.relations
        if r.source_bind_id in pred_to_gt_bind and r.target_bind_id in pred_to_gt_bind
    }
    rel_tp = len(gt_rel_set & pred_rel_mapped)
    rel_prec = rel_tp / max(1, len(pdoc.relations)) if pdoc.relations else (1.0 if not gdoc.relations else 0.0)
    rel_rec = rel_tp / max(1, len(gdoc.relations)) if gdoc.relations else (1.0 if not pdoc.relations else 0.0)
    rel_f1 = round((2 * rel_prec * rel_rec / (rel_prec + rel_rec)) if (rel_prec + rel_rec) > 0 else 0.0, 4)

    rel_by_type_f1: dict[str, float] = {}
    all_rtypes = sorted({r.type for r in gdoc.relations} | {r.type for r in pdoc.relations})
    for rt in all_rtypes:
        gs = {t for t in gt_rel_set if t[1] == rt}
        ps = {t for t in pred_rel_mapped if t[1] == rt}
        p_cnt = sum(1 for r in pdoc.relations if r.type == rt)
        tp_t = len(gs & ps)
        pr_t = tp_t / max(1, p_cnt) if p_cnt else 0.0
        rc_t = tp_t / max(1, len(gs)) if gs else 0.0
        rel_by_type_f1[rt] = round((2 * pr_t * rc_t / (pr_t + rc_t)) if (pr_t + rc_t) > 0 else 0.0, 4)

    # 13-Class Macro-F1
    all_cats = sorted(set(cat_tp.keys()) | set(cat_fp.keys()) | set(cat_fn.keys()))
    cat_f1s: dict[str, float] = {}
    for c in all_cats:
        tp = cat_tp.get(c, 0)
        fp = cat_fp.get(c, 0)
        fn = cat_fn.get(c, 0)
        cat_f1s[c] = round((2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0, 4)
    macro_cat_f1 = round(sum(cat_f1s.values()) / max(1, len(cat_f1s)), 4) if cat_f1s else 1.0

    reg_prec50 = reg_tp50 / max(1, total_pred_regs) if total_pred_regs else 0.0
    reg_rec50 = reg_tp50 / max(1, total_gt_regs) if total_gt_regs else 0.0
    reg_f1_50 = round((2 * reg_prec50 * reg_rec50 / (reg_prec50 + reg_rec50)) if (reg_prec50 + reg_rec50) > 0 else 0.0, 4)
    reg_f1_75 = round((2 * reg_tp75 / max(1, total_pred_regs + total_gt_regs)), 4)
    reg_f1_90 = round((2 * reg_tp90 / max(1, total_pred_regs + total_gt_regs)), 4)
    miou = round(sum(reg_ious) / len(reg_ious), 4) if reg_ious else 0.0
    mbf1 = round(sum(reg_bf1s) / len(reg_bf1s), 4) if reg_bf1s else 0.0
    comp_acc = round(comp_tp / max(1, comp_total), 4) if comp_total else 1.0

    gt_dim_scores = {
        "D1_recall_exclusion_purity": round(reg_f1_50 * 100.0, 1),
        "D2_polygon_tightness_conflict": round((0.55 * miou + 0.45 * mbf1) * 105.0 if miou else 0.0, 1),
        "D3_category_granularity": round(macro_cat_f1 * 100.0, 1),
        "D4_relation_graph_binding": round((0.5 * ent_f1 + 0.5 * rel_f1) * 100.0, 1),
        "D5_cross_page_completeness": round((0.55 * cp_f1 + 0.45 * comp_acc) * 100.0, 1),
    }
    gt_dim_scores["D2_polygon_tightness_conflict"] = min(100.0, gt_dim_scores["D2_polygon_tightness_conflict"])

    return {
        "task": "question-det",
        "region_mIoU": miou,
        "region_mBF1": mbf1,
        "region_F1@0.5": reg_f1_50,
        "region_F1@0.75": reg_f1_75,
        "region_F1@0.9": reg_f1_90,
        "category_macro_F1": macro_cat_f1,
        "category_F1_by_class": cat_f1s,
        "category_confusion_matrix": cat_confusion,
        "entity_EM_F1": ent_f1,
        "entity_EM_precision": round(ent_prec, 4),
        "entity_EM_recall": round(ent_rec, 4),
        "relation_graph_F1": rel_f1,
        "relation_F1_by_type": rel_by_type_f1,
        "cross_page_F1": cp_f1,
        "completeness_acc": comp_acc,
        "dimension_scores": gt_dim_scores,
        "matched_regions": matched_region_pairs,
        "gt_defects": gt_defects,
    }
