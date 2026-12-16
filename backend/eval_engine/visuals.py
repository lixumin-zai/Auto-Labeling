"""High-SNR Visual Evidence Synthesizers for Independent Evaluation (6 evidence types).

Produces anti-clutter, inspection-ready images:
1. Residual / Uncovered Map (dims covered regions, highlights uncovered foreground/ink + 0-1000 grid)
2. Item Spotlight Contact Sheet (isolated Clean Original vs Overlay+Ruler side-by-side per item)
3. Relation & Hierarchy Audit Map (host-vs-part / text-vs-text_ref / QDet 8-class relation lines)
4. Cross-Page Stitch & Page-Gap Audit Strip (adjacent pages bottom 42% | top 42% + printed page badges)
5. Boundary Microscope Zoom (2x-4x cropped ROI with optional contrast/edge enhance + 0-1000 ticks + ink stats)
6. GT Pixel Diff Overlay (Green=TP, Red=FP, Blue=FN)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageStat

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from core.geometry import bbox_of_polygon  # noqa: E402
from core.rendering import LabelPlacer, hex_to_rgb, load_font, open_pil_image  # noqa: E402
import question_det as qdet  # noqa: E402

from .adapters import NormalizedEvalTarget, NormalizedGroundingElement, NormalizedGroundingImage  # noqa: E402
from .grounding_probes import _element_bbox_px, _extract_add_sub_polygons  # noqa: E402


def _draw_coord_grid(draw: ImageDraw.ImageDraw, w: int, h: int, step: int = 100) -> None:
    font = load_font(max(10, int(min(w, h) * 0.015)))
    for v in range(step, 1000, step):
        x = int(round(w * v / 1000.0))
        y = int(round(h * v / 1000.0))
        draw.line([(x, 0), (x, h)], fill=(20, 140, 220, 75), width=1)
        draw.line([(0, y), (w, y)], fill=(20, 140, 220, 75), width=1)
        draw.text((x + 2, 2), str(v), fill=(15, 95, 175, 210), font=font)
        draw.text((2, y + 2), str(v), fill=(15, 95, 175, 210), font=font)


def _draw_grounding_element(
    draw: ImageDraw.ImageDraw,
    el: NormalizedGroundingElement,
    *,
    sx: float,
    sy: float,
    ox: float = 0.0,
    oy: float = 0.0,
    rgb: tuple[int, int, int] = (220, 38, 38),
    fill_alpha: int = 58,
    line_width: int = 3,
) -> None:
    if el.geometry == "point":
        for sh in el.shapes:
            if sh.get("kind") == "point" and isinstance(sh.get("point"), dict):
                px = ox + float(sh["point"]["x"]) * sx
                py = oy + float(sh["point"]["y"]) * sy
                r = max(5, line_width * 2)
                draw.ellipse((px - r, py - r, px + r, py + r), fill=(*rgb, 210), outline=(255, 255, 255, 255), width=2)
                draw.line([(px - r * 2, py), (px + r * 2, py)], fill=(*rgb, 230), width=2)
                draw.line([(px, py - r * 2), (px, py + r * 2)], fill=(*rgb, 230), width=2)
    elif el.geometry == "line":
        for sh in el.shapes:
            if sh.get("kind") == "line":
                pts = [(ox + float(p["x"]) * sx, oy + float(p["y"]) * sy) for p in (sh.get("points") or []) if "x" in p and "y" in p]
                if len(pts) >= 2:
                    draw.line(pts, fill=(*rgb, 235), width=max(3, line_width))
                    for pt in pts:
                        draw.ellipse((pt[0] - 3, pt[1] - 3, pt[0] + 3, pt[1] + 3), fill=(255, 255, 255, 255), outline=(*rgb, 255), width=2)
    else:
        adds, subs = _extract_add_sub_polygons(el)
        for poly in adds:
            pts = [(ox + p[0] * sx, oy + p[1] * sy) for p in poly]
            if len(pts) >= 3:
                draw.polygon(pts, fill=(*rgb, fill_alpha), outline=(*rgb, 240))
                draw.line(pts + [pts[0]], fill=(*rgb, 245), width=line_width)
        for hole in subs:
            pts = [(ox + p[0] * sx, oy + p[1] * sy) for p in hole]
            if len(pts) >= 3:
                draw.polygon(pts, fill=(255, 255, 255, 110), outline=(37, 99, 235, 245))
                draw.line(pts + [pts[0]], fill=(37, 99, 235, 245), width=max(2, line_width - 1))


def _fit_resize(im: Image.Image, max_side: int = 1400) -> tuple[Image.Image, float]:
    scale = min(1.0, max_side / max(1, max(im.width, im.height)))
    if scale < 1.0:
        out = im.resize((max(1, int(round(im.width * scale))), max(1, int(round(im.height * scale)))), Image.Resampling.LANCZOS)
        return out, scale
    return im.copy(), 1.0


# ---------------------------------------------------------------------------
# 1. Residual / Uncovered Map (False-Negative Hunter)
# ---------------------------------------------------------------------------


def render_residual_map(
    target: NormalizedEvalTarget,
    out_path: Path,
    *,
    image_id: str | None = None,
    page_index: int | None = None,
    dim_alpha: float = 0.62,
    suspect_bboxes: list[list[float]] | None = None,
) -> dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    alpha_val = int(max(0.2, min(0.88, dim_alpha)) * 255)

    if target.task == "grounding":
        g_img = next((im for im in target.grounding_images if not image_id or im.image_id == image_id), None)
        if g_img is None:
            raise ValueError(f"未找到图像: {image_id}")
        base = g_img.open_pil()
        if base is None:
            raise ValueError(f"图像 {g_img.file_name} 无法打开原图")
        resized, scale = _fit_resize(base, 1400)
        rw, rh = resized.size
        canvas = resized.convert("RGBA")
        # Build union mask of all covered regions
        cov = Image.new("L", (rw, rh), 0)
        cdraw = ImageDraw.Draw(cov)
        for el in g_img.elements:
            if el.geometry == "region":
                adds, subs = _extract_add_sub_polygons(el)
                for poly in adds:
                    cdraw.polygon([(p[0] * scale, p[1] * scale) for p in poly], fill=255)
                for hole in subs:
                    cdraw.polygon([(p[0] * scale, p[1] * scale) for p in hole], fill=0)
            elif el.geometry == "point":
                for sh in el.shapes:
                    if sh.get("kind") == "point" and isinstance(sh.get("point"), dict):
                        px, py = float(sh["point"]["x"]) * scale, float(sh["point"]["y"]) * scale
                        cdraw.ellipse((px - 8, py - 8, px + 8, py + 8), fill=255)
            elif el.geometry == "line":
                for sh in el.shapes:
                    if sh.get("kind") == "line":
                        pts = [(float(p["x"]) * scale, float(p["y"]) * scale) for p in (sh.get("points") or []) if "x" in p and "y" in p]
                        if len(pts) >= 2:
                            cdraw.line(pts, fill=255, width=8)
        # Dim covered pixels with cool slate tint so uncovered objects pop brightly
        dim_layer = Image.new("RGBA", (rw, rh), (28, 36, 48, alpha_val))
        mask_alpha = cov.point(lambda p: alpha_val if p > 127 else 0)
        dim_layer.putalpha(mask_alpha)
        canvas = Image.alpha_composite(canvas, dim_layer)

        ov = Image.new("RGBA", (rw, rh), (0, 0, 0, 0))
        odraw = ImageDraw.Draw(ov)
        _draw_coord_grid(odraw, rw, rh, step=100)
        for el in g_img.elements:
            if el.geometry == "region":
                adds, _ = _extract_add_sub_polygons(el)
                for poly in adds:
                    pts = [(p[0] * scale, p[1] * scale) for p in poly]
                    if len(pts) >= 3:
                        odraw.line(pts + [pts[0]], fill=(148, 163, 184, 150), width=1)
        canvas = Image.alpha_composite(canvas, ov)
        # Add concise top banner
        banner_h = 34
        final = Image.new("RGB", (rw, rh + banner_h), (24, 24, 27))
        final.paste(canvas.convert("RGB"), (0, banner_h))
        bdraw = ImageDraw.Draw(final)
        bdraw.text(
            (12, 8),
            f"[残余漏检排查图] {g_img.file_name} | 暗色=已覆盖({len(g_img.elements)}图元/{len(g_img.expressions)}Query) | 亮色=未覆盖区域",
            fill=(250, 204, 21),
            font=load_font(14),
        )
        final.save(out_path, format="JPEG", quality=88)
        return {"width": rw, "height": rh, "suspect_bboxes": suspect_bboxes or []}

    # Question-Det residual map
    doc = target.qdet_doc
    p_idx = int(page_index or 0)
    if doc is None or not (0 <= p_idx < len(doc.pages)):
        raise ValueError(f"无效页码: {p_idx}")
    page = doc.pages[p_idx]
    pil_im = open_pil_image(target.qdet_images[p_idx]) if p_idx < len(target.qdet_images) else None
    if pil_im is None:
        raise ValueError(f"Page {p_idx} 原图不可用")
    resized, _ = _fit_resize(pil_im.convert("RGB"), 1400)
    rw, rh = resized.size
    canvas = resized.convert("RGBA")

    cov = Image.new("L", (rw, rh), 0)
    cdraw = ImageDraw.Draw(cov)
    for reg in page.regions:
        pts = [(p[0] * rw / 1000.0, p[1] * rh / 1000.0) for p in reg.polygon_norm]
        if len(pts) >= 3:
            cdraw.polygon(pts, fill=255)
    dim_layer = Image.new("RGBA", (rw, rh), (30, 41, 59, alpha_val))
    dim_layer.putalpha(cov.point(lambda p: alpha_val if p > 127 else 0))
    canvas = Image.alpha_composite(canvas, dim_layer)

    ov = Image.new("RGBA", (rw, rh), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(ov)
    _draw_coord_grid(odraw, rw, rh, step=100)
    # Highlight suspect uncovered ink blocks in vivid amber/red
    for idx_b, bn in enumerate(suspect_bboxes or []):
        if len(bn) == 4:
            x1, y1, x2, y2 = bn[0] * rw / 1000.0, bn[1] * rh / 1000.0, bn[2] * rw / 1000.0, bn[3] * rh / 1000.0
            odraw.rectangle((x1, y1, x2, y2), fill=(239, 68, 68, 45), outline=(220, 38, 38, 245), width=3)
            odraw.text((x1 + 4, max(2, y1 - 16)), f"SUSPECT_MISS_{idx_b + 1}", fill=(220, 38, 38, 255), font=load_font(13))
    canvas = Image.alpha_composite(canvas, ov)

    banner_h = 34
    final = Image.new("RGB", (rw, rh + banner_h), (24, 24, 27))
    final.paste(canvas.convert("RGB"), (0, banner_h))
    ImageDraw.Draw(final).text(
        (12, 8),
        f"[残余漏框排查图] Page {p_idx} ({page.image_name}) | 暗色=已框({len(page.regions)}区) | 亮色/红框=未框区域",
        fill=(250, 204, 21),
        font=load_font(14),
    )
    final.save(out_path, format="JPEG", quality=88)
    return {"width": rw, "height": rh, "suspect_bboxes": suspect_bboxes or []}


# ---------------------------------------------------------------------------
# 2. Item Spotlight Contact Sheet (Side-by-Side Clean vs Isolated Overlay)
# ---------------------------------------------------------------------------


def render_item_spotlight(
    target: NormalizedEvalTarget,
    item_ids: list[str],
    out_path: Path,
    *,
    mode: str = "side_by_side",
    max_per_sheet: int = 6,
) -> dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    selected = item_ids[: max(1, min(8, max_per_sheet))]
    cards: list[Image.Image] = []
    card_meta: list[dict[str, Any]] = []
    card_w = 880 if mode == "side_by_side" else 560
    card_h = 380
    hdr_h = 34
    font_h = load_font(14)
    font_s = load_font(11)

    if target.task == "grounding":
        for iid in selected:
            found_img: NormalizedGroundingImage | None = None
            found_ex = None
            found_el = None
            for im in target.grounding_images:
                for ex in im.expressions:
                    if ex.query_id == iid:
                        found_img, found_ex = im, ex
                        break
                if found_ex:
                    break
                for el in im.elements:
                    if el.element_id == iid:
                        found_img, found_el = im, el
                        break
                if found_el:
                    break
            if found_img is None:
                continue
            pil_base = found_img.open_pil()
            if pil_base is None:
                continue
            el_map = {e.element_id: e for e in found_img.elements}
            els = [el_map[eid] for eid in found_ex.element_ids if eid in el_map] if found_ex else ([found_el] if found_el else [])
            title = f"{found_ex.query_id} [{found_ex.category}] {found_ex.text}" if found_ex else f"Element {found_el.name}"

            # Compute crop ROI around targets (or full image if no_target / empty)
            boxes = [b for el in els if (b := _element_bbox_px(el)) is not None]
            if boxes:
                x1 = min(b[0] for b in boxes)
                y1 = min(b[1] for b in boxes)
                x2 = max(b[2] for b in boxes)
                y2 = max(b[3] for b in boxes)
                pad = max(36.0, max(x2 - x1, y2 - y1) * 0.35)
                cx1 = max(0, int(math.floor(x1 - pad)))
                cy1 = max(0, int(math.floor(y1 - pad)))
                cx2 = min(pil_base.width, int(math.ceil(x2 + pad)))
                cy2 = min(pil_base.height, int(math.ceil(y2 + pad)))
            else:
                cx1, cy1, cx2, cy2 = 0, 0, pil_base.width, pil_base.height

            crop = pil_base.crop((cx1, cy1, max(cx1 + 1, cx2), max(cy1 + 1, cy2)))
            pane_w = (card_w - 24) // 2 if mode == "side_by_side" else (card_w - 16)
            pane_h = card_h - hdr_h - 14
            sc = min(pane_w / max(1, crop.width), pane_h / max(1, crop.height))
            tw, th = max(1, int(round(crop.width * sc))), max(1, int(round(crop.height * sc)))
            clean_p = crop.resize((tw, th), Image.Resampling.LANCZOS)

            ov_p = clean_p.convert("RGBA")
            ov_layer = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
            odraw = ImageDraw.Draw(ov_layer)
            for el in els:
                _draw_grounding_element(
                    odraw, el, sx=sc, sy=sc, ox=-cx1 * sc, oy=-cy1 * sc, rgb=(220, 38, 38), fill_alpha=68, line_width=3
                )
            ov_p = Image.alpha_composite(ov_p, ov_layer).convert("RGB")

            card = Image.new("RGB", (card_w, card_h), (255, 254, 250))
            cdraw = ImageDraw.Draw(card)
            cdraw.rectangle((0, 0, card_w, hdr_h), fill=(36, 35, 31))
            cdraw.text((10, 8), title[:68], fill=(255, 254, 250), font=font_h)
            roi_norm = [
                round(cx1 * 1000 / max(1, pil_base.width)),
                round(cy1 * 1000 / max(1, pil_base.height)),
                round(cx2 * 1000 / max(1, pil_base.width)),
                round(cy2 * 1000 / max(1, pil_base.height)),
            ]
            cdraw.text((card_w - 230, 10), f"ROI 0-1000: {roi_norm}", fill=(235, 198, 106), font=font_s)

            y_off = hdr_h + 7 + (pane_h - th) // 2
            if mode == "side_by_side":
                x_left = 8 + (pane_w - tw) // 2
                x_right = 16 + pane_w + (pane_w - tw) // 2
                card.paste(clean_p, (x_left, y_off))
                card.paste(ov_p, (x_right, y_off))
                cdraw.rectangle((x_left, y_off, x_left + tw, y_off + th), outline=(200, 196, 185), width=1)
                cdraw.rectangle((x_right, y_off, x_right + tw, y_off + th), outline=(220, 38, 38), width=1)
            else:
                x_mid = 8 + (pane_w - tw) // 2
                card.paste(ov_p, (x_mid, y_off))
            cdraw.rectangle((0, 0, card_w - 1, card_h - 1), outline=(199, 196, 185), width=1)
            cards.append(card)
            card_meta.append({"item_id": iid, "title": title, "roi_norm": roi_norm, "target_count": len(els)})
    else:
        doc = target.qdet_doc
        if doc is None:
            raise ValueError("缺少 QuestionDetectionDocument")
        reg_lookup: dict[str, tuple[int, qdet.RegionAnnotation]] = {}
        for p in doc.pages:
            for r in p.regions:
                reg_lookup[r.region_id] = (p.page_index, r)
        for iid in selected:
            entry = reg_lookup.get(iid)
            if entry is None:
                continue
            p_idx, reg = entry
            pil_im = open_pil_image(target.qdet_images[p_idx]) if p_idx < len(target.qdet_images) else None
            if pil_im is None:
                continue
            pil_rgb = pil_im.convert("RGB")
            bx1, by1, bx2, by2 = reg.bbox_norm
            pad_x = max(35.0, (bx2 - bx1) * 0.16)
            pad_y = max(35.0, (by2 - by1) * 0.25)
            rx1 = max(0.0, bx1 - pad_x)
            ry1 = max(0.0, by1 - pad_y)
            rx2 = min(1000.0, bx2 + pad_x)
            ry2 = min(1000.0, by2 + pad_y)
            cx1 = int(round(rx1 * pil_rgb.width / 1000.0))
            cy1 = int(round(ry1 * pil_rgb.height / 1000.0))
            cx2 = max(cx1 + 1, int(round(rx2 * pil_rgb.width / 1000.0)))
            cy2 = max(cy1 + 1, int(round(ry2 * pil_rgb.height / 1000.0)))

            crop = pil_rgb.crop((cx1, cy1, cx2, cy2))
            pane_w = (card_w - 24) // 2 if mode == "side_by_side" else (card_w - 16)
            pane_h = card_h - hdr_h - 14
            sc = min(pane_w / max(1, crop.width), pane_h / max(1, crop.height))
            tw, th = max(1, int(round(crop.width * sc))), max(1, int(round(crop.height * sc)))
            clean_p = crop.resize((tw, th), Image.Resampling.LANCZOS)

            ov_p = clean_p.convert("RGBA")
            ov_layer = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
            odraw = ImageDraw.Draw(ov_layer)
            rgb = hex_to_rgb(reg.color or "#ea580c")
            pts = [
                ((p[0] * pil_rgb.width / 1000.0 - cx1) * sc, (p[1] * pil_rgb.height / 1000.0 - cy1) * sc)
                for p in reg.polygon_norm
            ]
            if len(pts) >= 3:
                odraw.polygon(pts, fill=(*rgb, 55))
                odraw.line(pts + [pts[0]], fill=(*rgb, 245), width=3)
                for pt in pts:
                    odraw.ellipse((pt[0] - 3, pt[1] - 3, pt[0] + 3, pt[1] + 3), fill=(255, 255, 255, 255), outline=(*rgb, 255), width=2)
            ov_p = Image.alpha_composite(ov_p, ov_layer).convert("RGB")

            title = f"P{p_idx} {reg.region_id} | {reg.q_label} [{reg.category}] ({reg.completeness})"
            card = Image.new("RGB", (card_w, card_h), (255, 254, 250))
            cdraw = ImageDraw.Draw(card)
            cdraw.rectangle((0, 0, card_w, hdr_h), fill=(36, 35, 31))
            cdraw.text((10, 8), title[:64], fill=(255, 254, 250), font=font_h)
            cdraw.text((card_w - 245, 10), f"bbox={[int(v) for v in reg.bbox_norm]}", fill=(235, 198, 106), font=font_s)

            y_off = hdr_h + 7 + (pane_h - th) // 2
            if mode == "side_by_side":
                x_left = 8 + (pane_w - tw) // 2
                x_right = 16 + pane_w + (pane_w - tw) // 2
                card.paste(clean_p, (x_left, y_off))
                card.paste(ov_p, (x_right, y_off))
                cdraw.rectangle((x_left, y_off, x_left + tw, y_off + th), outline=(200, 196, 185), width=1)
                cdraw.rectangle((x_right, y_off, x_right + tw, y_off + th), outline=rgb, width=1)
            else:
                x_mid = 8 + (pane_w - tw) // 2
                card.paste(ov_p, (x_mid, y_off))
            cdraw.rectangle((0, 0, card_w - 1, card_h - 1), outline=(199, 196, 185), width=1)
            cards.append(card)
            card_meta.append({"item_id": iid, "title": title, "bbox_norm": list(reg.bbox_norm), "category": reg.category})

    if not cards:
        raise ValueError("没有可用于生成隔离特写卡的有效 item_ids")

    cols = 1 if len(cards) <= 3 else 2
    rows = (len(cards) + cols - 1) // cols
    gap = 12
    sheet = Image.new("RGB", (cols * card_w + (cols + 1) * gap, rows * card_h + (rows + 1) * gap), (241, 240, 236))
    for i, c in enumerate(cards):
        r, col = divmod(i, cols)
        sheet.paste(c, (gap + col * (card_w + gap), gap + r * (card_h + gap)))
    sheet.save(out_path, format="JPEG", quality=88)
    return {"cards": card_meta, "count": len(cards)}


# ---------------------------------------------------------------------------
# 3. Relation & Hierarchy Audit Map
# ---------------------------------------------------------------------------


def render_relation_audit(
    target: NormalizedEvalTarget,
    out_path: Path,
    *,
    focus: str = "all",
    image_id: str | None = None,
    page_index: int | None = None,
) -> dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if target.task == "grounding":
        g_img = next((im for im in target.grounding_images if not image_id or im.image_id == image_id), None)
        if g_img is None or g_img.open_pil() is None:
            raise ValueError("无法打开原图生成指代关系审计图")
        base = g_img.open_pil()
        assert base is not None
        resized, scale = _fit_resize(base, 1400)
        rw, rh = resized.size
        canvas = resized.convert("RGBA")
        ov = Image.new("RGBA", (rw, rh), (0, 0, 0, 0))
        odraw = ImageDraw.Draw(ov)
        placer = LabelPlacer(rw, rh)
        font = load_font(12)
        el_map = {e.element_id: e for e in g_img.elements}

        palette = {
            "text": (234, 88, 12),
            "text_ref": (37, 99, 235),
            "part": (219, 39, 119),
            "basic_category": (15, 118, 110),
            "spatial": (124, 58, 237),
            "ordinal": (2, 132, 199),
        }
        drawn_count = 0
        for ex in g_img.expressions:
            if focus == "text_vs_ref" and ex.query_type not in ("text", "text_ref"):
                continue
            if focus == "hierarchy" and ex.query_type not in ("part", "basic_category", "text_ref"):
                continue
            if focus == "spatial_order" and ex.query_type not in ("spatial", "ordinal"):
                continue
            rgb = palette.get(ex.query_type, (100, 116, 139))
            for eid in ex.element_ids:
                el = el_map.get(eid)
                if not el:
                    continue
                _draw_grounding_element(odraw, el, sx=scale, sy=scale, rgb=rgb, fill_alpha=42, line_width=2)
                b = _element_bbox_px(el)
                if b:
                    sb = (b[0] * scale, b[1] * scale, b[2] * scale, b[3] * scale)
                    placer.place_and_draw(odraw, f"{ex.query_id}:{ex.query_type[:4]}", box=sb, rgb=rgb, font=font)
                drawn_count += 1

        canvas = Image.alpha_composite(canvas, ov)
        banner_h = 34
        final = Image.new("RGB", (rw, rh + banner_h), (24, 24, 27))
        final.paste(canvas.convert("RGB"), (0, banner_h))
        ImageDraw.Draw(final).text(
            (12, 8),
            f"[关系与层级专审图 focus={focus}] 橙=text 蓝=text_ref 粉=part 青=basic 紫=spatial 天蓝=ordinal",
            fill=(250, 204, 21),
            font=load_font(13),
        )
        final.save(out_path, format="JPEG", quality=88)
        return {"focus": focus, "drawn_count": drawn_count}

    # Question-Det relation audit (fine overlay + bold relation arrows)
    doc = target.qdet_doc
    p_idx = int(page_index or 0)
    if doc is None or not (0 <= p_idx < len(doc.pages)):
        raise ValueError(f"无效页码: {p_idx}")
    page = doc.pages[p_idx]
    img_src = target.qdet_images[p_idx] if p_idx < len(target.qdet_images) else None
    fine_img = qdet.render_page_overlay_pil(img_src, doc, p_idx, mode="fine") if img_src is not None else None
    if fine_img is None:
        raise ValueError(f"Page {p_idx} 原图不可用")
    resized, _ = _fit_resize(fine_img.convert("RGB"), 1500)
    rw, rh = resized.size
    canvas = resized.convert("RGBA")
    ov = Image.new("RGBA", (rw, rh), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(ov)
    font = load_font(12)

    # Map bind_id -> center on this page
    centers: dict[str, tuple[float, float]] = {}
    for r in page.regions:
        cx = (r.bbox_norm[0] + r.bbox_norm[2]) * 0.5 * rw / 1000.0
        cy = (r.bbox_norm[1] + r.bbox_norm[3]) * 0.5 * rh / 1000.0
        centers[r.bind_id] = (cx, cy)

    rel_colors = {
        "sub_question_of": (37, 99, 235),
        "figure_of": (15, 118, 110),
        "handwriting_of": (217, 119, 6),
        "uses_shared_stem": (124, 58, 237),
        "uses_shared_figure": (147, 51, 234),
        "solution_of": (71, 85, 105),
        "continuation_of": (220, 38, 38),
        "part_of": (234, 88, 12),
    }
    focus_map = {
        "figures": {"figure_of", "uses_shared_figure"},
        "handwriting": {"handwriting_of"},
        "shared_materials": {"uses_shared_stem", "uses_shared_figure"},
        "hierarchy": {"sub_question_of", "solution_of", "continuation_of", "part_of"},
    }
    allowed_types = focus_map.get(focus)
    rel_drawn = 0
    for rel in doc.relations:
        if allowed_types and rel.type not in allowed_types:
            continue
        p1 = centers.get(rel.source_bind_id)
        p2 = centers.get(rel.target_bind_id)
        if not p1 or not p2:
            continue
        rgb = rel_colors.get(rel.type, (100, 116, 139))
        odraw.line([p1, p2], fill=(*rgb, 230), width=3)
        odraw.ellipse((p1[0] - 5, p1[1] - 5, p1[0] + 5, p1[1] + 5), fill=(*rgb, 240))
        odraw.rectangle((p2[0] - 5, p2[1] - 5, p2[0] + 5, p2[1] + 5), outline=(*rgb, 255), width=2)
        mx, my = (p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5
        odraw.text((mx + 3, my - 8), rel.type.replace("_", " "), fill=(*rgb, 255), font=font)
        rel_drawn += 1

    canvas = Image.alpha_composite(canvas, ov)
    banner_h = 34
    final = Image.new("RGB", (rw, rh + banner_h), (24, 24, 27))
    final.paste(canvas.convert("RGB"), (0, banner_h))
    ImageDraw.Draw(final).text(
        (12, 8),
        f"[关系拓扑审计图 Page {p_idx} focus={focus}] 同页连线={rel_drawn} | 圆点=源 方框=目标",
        fill=(250, 204, 21),
        font=load_font(13),
    )
    final.save(out_path, format="JPEG", quality=88)
    return {"focus": focus, "page_index": p_idx, "relations_drawn": rel_drawn}


# ---------------------------------------------------------------------------
# 4. Cross-Page Stitch & Page-Gap Audit Strip
# ---------------------------------------------------------------------------


def render_cross_page_audit(
    target: NormalizedEvalTarget,
    prev_page: int,
    next_page: int,
    out_path: Path,
) -> dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = target.qdet_doc
    if doc is None or not (0 <= prev_page < len(doc.pages) and 0 <= next_page < len(doc.pages)):
        raise ValueError(f"跨页索引越界: ({prev_page}, {next_page})")
    p1 = doc.pages[prev_page]
    p2 = doc.pages[next_page]
    im1_src = target.qdet_images[prev_page] if prev_page < len(target.qdet_images) else None
    im2_src = target.qdet_images[next_page] if next_page < len(target.qdet_images) else None
    ov1_raw = qdet.render_page_overlay_pil(im1_src, doc, prev_page, mode="fine") if im1_src is not None else None
    ov2_raw = qdet.render_page_overlay_pil(im2_src, doc, next_page, mode="fine") if im2_src is not None else None
    if ov1_raw is None or ov2_raw is None:
        raise ValueError(f"跨页 ({prev_page}, {next_page}) 原图不可用")

    ov1 = ov1_raw.convert("RGB")
    ov2 = ov2_raw.convert("RGB")
    # Crop bottom 45% of prev page and top 45% of next page
    c1 = ov1.crop((0, int(ov1.height * 0.55), ov1.width, ov1.height))
    c2 = ov2.crop((0, 0, ov2.width, int(ov2.height * 0.45)))

    target_h = 620
    c1 = c1.resize((max(1, int(round(c1.width * target_h / max(1, c1.height)))), target_h), Image.Resampling.LANCZOS)
    c2 = c2.resize((max(1, int(round(c2.width * target_h / max(1, c2.height)))), target_h), Image.Resampling.LANCZOS)

    shared = sorted({r.bind_id for r in p1.regions} & {r.bind_id for r in p2.regions})
    pno1 = int(p1.printed_page_no) if p1.printed_page_no and p1.printed_page_no.isdigit() else None
    pno2 = int(p2.printed_page_no) if p2.printed_page_no and p2.printed_page_no.isdigit() else None
    has_gap = pno1 is not None and pno2 is not None and (pno2 - pno1) > 1

    hdr_h = 48
    gap_w = 18
    total_w = c1.width + c2.width + gap_w * 3
    canvas = Image.new("RGB", (total_w, target_h + hdr_h + 16), (241, 240, 236))
    draw = ImageDraw.Draw(canvas)
    hdr_bg = (185, 28, 28) if (has_gap and shared) else ((180, 83, 9) if has_gap else (36, 35, 31))
    draw.rectangle((0, 0, total_w, hdr_h), fill=hdr_bg)
    status_txt = (
        "!!! 警告：印刷页码跳号且存在跨页合并 (S0 缺页误连红线) !!!"
        if (has_gap and shared)
        else (f"印刷页码跳号 ({pno1}→{pno2})：已拦截未合并" if has_gap else f"共享跨页实体: {shared or '无'}")
    )
    draw.text(
        (14, 14),
        f"[跨页审计条] 左=Page {prev_page} 底45% (印页:{p1.printed_page_no or '?'}) | 右=Page {next_page} 顶45% (印页:{p2.printed_page_no or '?'}) | {status_txt}",
        fill=(255, 255, 255),
        font=load_font(14),
    )
    canvas.paste(c1, (gap_w, hdr_h + 8))
    canvas.paste(c2, (gap_w * 2 + c1.width, hdr_h + 8))
    canvas.save(out_path, format="JPEG", quality=88)
    return {
        "prev_page": prev_page,
        "next_page": next_page,
        "printed_page_nos": [p1.printed_page_no, p2.printed_page_no],
        "has_page_gap": has_gap,
        "shared_bind_ids": shared,
    }


# ---------------------------------------------------------------------------
# 5. Boundary Microscope Zoom (2x-4x High-Res Crop + Ruler + Pixel Stats)
# ---------------------------------------------------------------------------


def inspect_eval_crop(
    target: NormalizedEvalTarget,
    out_path: Path,
    *,
    bbox_norm: list[float] | None = None,
    target_id: str | None = None,
    image_id: str | None = None,
    page_index: int | None = None,
    enhance: str = "none",
    with_overlay: bool = True,
    zoom: float = 2.5,
) -> dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil_rgb: Image.Image | None = None
    overlay_draw_fn = None
    resolved_bbox = list(bbox_norm) if bbox_norm and len(bbox_norm) == 4 else None

    if target.task == "grounding":
        g_img = next((im for im in target.grounding_images if not image_id or im.image_id == image_id), None)
        if g_img is None:
            raise ValueError("未找到目标图像")
        pil_rgb = g_img.open_pil()
        if pil_rgb is None:
            raise ValueError("无法打开原图")
        els_to_draw: list[NormalizedGroundingElement] = []
        el_map = {e.element_id: e for e in g_img.elements}
        if target_id:
            for ex in g_img.expressions:
                if ex.query_id == target_id:
                    els_to_draw = [el_map[eid] for eid in ex.element_ids if eid in el_map]
                    break
            if not els_to_draw and target_id in el_map:
                els_to_draw = [el_map[target_id]]
            if resolved_bbox is None and els_to_draw:
                bs = [b for el in els_to_draw if (b := _element_bbox_px(el)) is not None]
                if bs:
                    x1 = min(b[0] for b in bs) * 1000.0 / pil_rgb.width
                    y1 = min(b[1] for b in bs) * 1000.0 / pil_rgb.height
                    x2 = max(b[2] for b in bs) * 1000.0 / pil_rgb.width
                    y2 = max(b[3] for b in bs) * 1000.0 / pil_rgb.height
                    resolved_bbox = [max(0.0, x1 - 25), max(0.0, y1 - 25), min(1000.0, x2 + 25), min(1000.0, y2 + 25)]
        else:
            els_to_draw = g_img.elements

        def _draw_g(odraw: ImageDraw.ImageDraw, cx1: int, cy1: int, sc: float) -> None:
            for el in els_to_draw:
                _draw_grounding_element(odraw, el, sx=sc, sy=sc, ox=-cx1 * sc, oy=-cy1 * sc, rgb=(220, 38, 38), fill_alpha=48, line_width=2)

        overlay_draw_fn = _draw_g
    else:
        doc = target.qdet_doc
        if doc is None:
            raise ValueError("缺少 QuestionDetectionDocument")
        p_idx = int(page_index or 0)
        regs_to_draw: list[qdet.RegionAnnotation] = []
        if target_id:
            for p in doc.pages:
                for r in p.regions:
                    if r.region_id == target_id or r.bind_id == target_id:
                        p_idx = p.page_index
                        regs_to_draw.append(r)
            if resolved_bbox is None and regs_to_draw:
                x1 = min(r.bbox_norm[0] for r in regs_to_draw)
                y1 = min(r.bbox_norm[1] for r in regs_to_draw)
                x2 = max(r.bbox_norm[2] for r in regs_to_draw)
                y2 = max(r.bbox_norm[3] for r in regs_to_draw)
                resolved_bbox = [max(0.0, x1 - 22), max(0.0, y1 - 22), min(1000.0, x2 + 22), min(1000.0, y2 + 22)]
        else:
            regs_to_draw = doc.pages[p_idx].regions
        pil_im = open_pil_image(target.qdet_images[p_idx]) if p_idx < len(target.qdet_images) else None
        if pil_im is None:
            raise ValueError(f"Page {p_idx} 原图不可用")
        pil_rgb = pil_im.convert("RGB")
        iw, ih = pil_rgb.size

        def _draw_q(odraw: ImageDraw.ImageDraw, cx1: int, cy1: int, sc: float) -> None:
            for r in regs_to_draw:
                rgb = hex_to_rgb(r.color or "#ea580c")
                pts = [((p[0] * iw / 1000.0 - cx1) * sc, (p[1] * ih / 1000.0 - cy1) * sc) for p in r.polygon_norm]
                if len(pts) >= 3:
                    odraw.polygon(pts, fill=(*rgb, 42))
                    odraw.line(pts + [pts[0]], fill=(*rgb, 245), width=2)

        overlay_draw_fn = _draw_q

    if resolved_bbox is None:
        resolved_bbox = [0.0, 0.0, 1000.0, 1000.0]

    bx1, by1, bx2, by2 = resolved_bbox
    cx1 = max(0, int(math.floor(bx1 * pil_rgb.width / 1000.0)))
    cy1 = max(0, int(math.floor(by1 * pil_rgb.height / 1000.0)))
    cx2 = min(pil_rgb.width, max(cx1 + 8, int(math.ceil(bx2 * pil_rgb.width / 1000.0))))
    cy2 = min(pil_rgb.height, max(cy1 + 8, int(math.ceil(by2 * pil_rgb.height / 1000.0))))

    roi = pil_rgb.crop((cx1, cy1, cx2, cy2))
    gray_roi = roi.convert("L")
    roi_stat = ImageStat.Stat(gray_roi)

    if enhance == "contrast":
        roi = ImageEnhance.Contrast(roi).enhance(2.2)
    elif enhance == "edges":
        roi = gray_roi.filter(ImageFilter.FIND_EDGES).convert("RGB")

    z = max(1.0, min(4.0, float(zoom)))
    max_out = 1400
    sc = min(z, max_out / max(1, max(roi.width, roi.height)))
    tw, th = max(1, int(round(roi.width * sc))), max(1, int(round(roi.height * sc)))
    zoomed = roi.resize((tw, th), Image.Resampling.LANCZOS).convert("RGBA")

    if with_overlay and overlay_draw_fn is not None:
        ov = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
        overlay_draw_fn(ImageDraw.Draw(ov), cx1, cy1, sc)
        zoomed = Image.alpha_composite(zoomed, ov)

    # Frame with 0-1000 coordinate rulers
    margin_l, margin_t = 46, 36
    framed = Image.new("RGB", (tw + margin_l + 12, th + margin_t + 12), (248, 247, 243))
    framed.paste(zoomed.convert("RGB"), (margin_l, margin_t))
    fdraw = ImageDraw.Draw(framed)
    font = load_font(11)
    for k in range(5):
        frac = k / 4.0
        nx = round(bx1 + (bx2 - bx1) * frac)
        ny = round(by1 + (by2 - by1) * frac)
        px = margin_l + int(round(tw * frac))
        py = margin_t + int(round(th * frac))
        fdraw.line([(px, margin_t - 6), (px, margin_t)], fill=(36, 35, 31), width=1)
        fdraw.text((max(margin_l, px - 14), 10), str(nx), fill=(36, 35, 31), font=font)
        fdraw.line([(margin_l - 6, py), (margin_l, py)], fill=(36, 35, 31), width=1)
        fdraw.text((4, max(margin_t, py - 6)), str(ny), fill=(36, 35, 31), font=font)
    framed.save(out_path, format="JPEG", quality=90)
    return {
        "bbox_norm": [round(v, 1) for v in resolved_bbox],
        "crop_px": [cx1, cy1, cx2, cy2],
        "enhance": enhance,
        "roi_mean_luma": round(float(roi_stat.mean[0]), 2),
        "roi_std_luma": round(float(roi_stat.stddev[0]), 2),
    }


# ---------------------------------------------------------------------------
# 6. GT Diff Overlay (Green=TP, Red=FP, Blue=FN)
# ---------------------------------------------------------------------------


def render_gt_diff(
    pred: NormalizedEvalTarget,
    gt: NormalizedEvalTarget,
    out_path: Path,
    *,
    image_id: str | None = None,
    page_index: int | None = None,
) -> dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if pred.task == "grounding":
        p_img = next((im for im in pred.grounding_images if not image_id or im.image_id == image_id), None)
        g_img = next((im for im in gt.grounding_images if p_img and (im.image_id == p_img.image_id or im.file_name == p_img.file_name)), None)
        if p_img is None or g_img is None or p_img.open_pil() is None:
            raise ValueError("无法打开预测/真值图像生成 GT 差分图")
        base = p_img.open_pil()
        assert base is not None
        resized, sc = _fit_resize(base, 1200)
        rw, rh = resized.size
        pm = Image.new("L", (rw, rh), 0)
        gm = Image.new("L", (rw, rh), 0)
        pdraw, gdraw = ImageDraw.Draw(pm), ImageDraw.Draw(gm)
        for el in p_img.elements:
            if el.geometry == "region":
                adds, subs = _extract_add_sub_polygons(el)
                for poly in adds:
                    pdraw.polygon([(p[0] * sc, p[1] * sc) for p in poly], fill=255)
                for h in subs:
                    pdraw.polygon([(p[0] * sc, p[1] * sc) for p in h], fill=0)
        for el in g_img.elements:
            if el.geometry == "region":
                adds, subs = _extract_add_sub_polygons(el)
                for poly in adds:
                    gdraw.polygon([(p[0] * sc, p[1] * sc) for p in poly], fill=255)
                for h in subs:
                    gdraw.polygon([(p[0] * sc, p[1] * sc) for p in h], fill=0)
        title = f"[GT 像素差分图] {p_img.file_name} | 绿=TP交集 红=FP溢出/多标 蓝=FN漏标/欠切"
    else:
        p_idx = int(page_index or 0)
        if pred.qdet_doc is None or gt.qdet_doc is None:
            raise ValueError("缺少预测或 GT 文档")
        pp = pred.qdet_doc.pages[p_idx]
        gp = gt.qdet_doc.pages[p_idx]
        pil_im = open_pil_image(pred.qdet_images[p_idx])
        if pil_im is None:
            raise ValueError("原图不可用")
        resized, _ = _fit_resize(pil_im.convert("RGB"), 1200)
        rw, rh = resized.size
        pm = Image.new("L", (rw, rh), 0)
        gm = Image.new("L", (rw, rh), 0)
        pdraw, gdraw = ImageDraw.Draw(pm), ImageDraw.Draw(gm)
        for r in pp.regions:
            pdraw.polygon([(p[0] * rw / 1000.0, p[1] * rh / 1000.0) for p in r.polygon_norm], fill=255)
        for r in gp.regions:
            gdraw.polygon([(p[0] * rw / 1000.0, p[1] * rh / 1000.0) for p in r.polygon_norm], fill=255)
        title = f"[GT 像素差分图] Page {p_idx} | 绿=TP交集 红=FP误框/溢出 蓝=FN漏框/欠切"

    pb = pm.tobytes()
    gb = gm.tobytes()
    diff_rgba = bytearray(rw * rh * 4)
    tp_px = fp_px = fn_px = 0
    for i in range(rw * rh):
        vp = pb[i] > 127
        vg = gb[i] > 127
        off = i * 4
        if vp and vg:
            tp_px += 1
            diff_rgba[off : off + 4] = b"\x16\xa3\x4a\x5a"  # green TP
        elif vp and not vg:
            fp_px += 1
            diff_rgba[off : off + 4] = b"\xdc\x26\x26\x88"  # red FP
        elif vg and not vp:
            fn_px += 1
            diff_rgba[off : off + 4] = b"\x25\x63\xeb\x88"  # blue FN

    ov = Image.frombytes("RGBA", (rw, rh), bytes(diff_rgba))
    blended = Image.alpha_composite(resized.convert("RGBA"), ov).convert("RGB")
    banner_h = 34
    final = Image.new("RGB", (rw, rh + banner_h), (24, 24, 27))
    final.paste(blended, (0, banner_h))
    ImageDraw.Draw(final).text((12, 8), title, fill=(255, 255, 255), font=load_font(13))
    final.save(out_path, format="JPEG", quality=88)
    union_px = tp_px + fp_px + fn_px
    return {
        "pixel_iou": round(tp_px / union_px, 4) if union_px > 0 else 1.0,
        "tp_pixels": tp_px,
        "fp_pixels": fp_px,
        "fn_pixels": fn_px,
    }
