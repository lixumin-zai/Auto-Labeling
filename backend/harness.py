"""Pi-Style Minimalist Closed-Loop Agent Harness for Referring Detection & Segmentation.

Core philosophy (inspired by Pi's `pi-agent-core`):
- Transparent, state-driven `while turn < max_turns and cost < max_cost_cny:` tool-use loop.
- No rigid hardcoded per-target pipeline: the multimodal model autonomously chooses tools,
  inspects cropped details (`crop_zoom`), writes & self-repairs Python geometry code (`run_python`),
  invokes SAM2 when helpful (`run_sam2`), renders its own annotations back onto the image for
  visual self-inspection (`render_and_verify`), repairs any defects, and finishes once verified.
- Full Doubao / OpenAI token & RMB cost accounting (uncached input / cache-hit / output)
  with hard budget guardrails and persistent plain-text image description export.

CLI usage (single image or folder):
    backend/.venv/bin/python backend/harness.py frontend/public/images/living-room.jpg \
        --output out/project.json --trace out/trace.json
For high-throughput local batch processing with resume & concurrency, see `backend/batch_label.py`.
"""
from __future__ import annotations

import ast
import asyncio
import base64
import collections
import colorsys
import heapq
import importlib
import io
import itertools
import json
import math
import mimetypes
import os
import re
import statistics
import struct
import time
import uuid
import zipfile
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Literal, Protocol

import httpx
from pydantic import BaseModel, Field
from core.geometry import (
    bbox_area as _core_bbox_area,
    bbox_intersection_area as _core_bbox_inter,
    bbox_of_polygon as _core_bbox_of_polygon,
    polygon_contains_polygon as _core_polygon_contains,
    polygon_self_intersects as _core_polygon_self_intersects,
)
from core.rendering import LabelPlacer as _LabelPlacer, load_font as _core_load_font
from core.sandbox import arun_vision_python_isolated
from services.vision import draw_pixel_polygon, image_tool_schemas, integer, process_region

from services import (
    ImageSegmentationHttpAdapter,
    Sam2HttpAdapter,
    SegmentationMask,
    SglangSam2HttpAdapter,
    is_sglang_sam2,
    make_sam2_adapter,
    resolve_segmentation_urls,
    segmentation_api_key,
)
from refdet import (
    QUERY_SPEC_BY_KEY,
    QUERY_TYPE_SPECS,
    STUDIO_COLORS,
    CostSummary,
    LineKind,
    PricingConfig,
    QueryGeometry,
    QueryTypeKey,
    RefDetAgent,
    RefDetTarget,
    TokenUsage,
    aggregate_cost_summary,
    load_dotenv_files,
    load_pricing_from_env,
    normalize_query_type,
    resolve_pricing_for_model,
)

load_dotenv_files()

try:
    from PIL import (
        Image,
        ImageChops,
        ImageDraw,
        ImageEnhance,
        ImageFilter,
        ImageOps,
        ImageStat,
    )
except ImportError:  # pragma: no cover
    Image = None  # type: ignore[assignment]
    ImageChops = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]
    ImageEnhance = None  # type: ignore[assignment]
    ImageFilter = None  # type: ignore[assignment]
    ImageOps = None  # type: ignore[assignment]
    ImageStat = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Stage 1: Image Ingestion & Pure-Stdlib Dimension Reader
# ---------------------------------------------------------------------------


def _probe_image_dimensions(raw: bytes) -> tuple[int, int]:
    """Read (width, height) from PNG / JPEG / GIF / WebP headers without Pillow."""
    if len(raw) >= 24 and raw[:8] == b"\x89PNG\r\n\x1a\n":
        w, h = struct.unpack(">II", raw[16:24])
        if w > 0 and h > 0:
            return w, h
    if len(raw) >= 10 and raw[:6] in (b"GIF87a", b"GIF89a"):
        w, h = struct.unpack("<HH", raw[6:10])
        if w > 0 and h > 0:
            return w, h
    if len(raw) >= 30 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        chunk = raw[12:16]
        if chunk == b"VP8X" and len(raw) >= 30:
            w = 1 + int.from_bytes(raw[24:27], "little")
            h = 1 + int.from_bytes(raw[27:30], "little")
            return w, h
        if chunk == b"VP8 " and len(raw) >= 30:
            w = struct.unpack("<H", raw[26:28])[0] & 0x3FFF
            h = struct.unpack("<H", raw[28:30])[0] & 0x3FFF
            return w, h
        if chunk == b"VP8L" and len(raw) >= 25:
            bits = struct.unpack("<I", raw[21:25])[0]
            w = (bits & 0x3FFF) + 1
            h = ((bits >> 14) & 0x3FFF) + 1
            return w, h
    if len(raw) >= 4 and raw[:2] == b"\xff\xd8":
        idx = 2
        while idx + 4 < len(raw):
            while idx < len(raw) and raw[idx] == 0xFF:
                idx += 1
            if idx >= len(raw):
                break
            marker = raw[idx]
            idx += 1
            if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
                continue
            if idx + 2 > len(raw):
                break
            seg_len = struct.unpack(">H", raw[idx : idx + 2])[0]
            if marker in (
                0xC0,
                0xC1,
                0xC2,
                0xC3,
                0xC5,
                0xC6,
                0xC7,
                0xC9,
                0xCA,
                0xCB,
                0xCD,
                0xCE,
                0xCF,
            ):
                if idx + 7 <= len(raw):
                    h, w = struct.unpack(">HH", raw[idx + 3 : idx + 7])
                    if w > 0 and h > 0:
                        return w, h
                break
            if seg_len < 2:
                break
            idx += seg_len
    raise ValueError("Unable to determine image dimensions from header bytes")


from core.image_io import ImageInput, ingest_image as _core_ingest_image


async def ingest_image(
    source: str | Path,
    *,
    width: int | None = None,
    height: int | None = None,
    name: str | None = None,
    timeout: float = 30.0,
) -> ImageInput:
    """Normalize file path / asset URL / bundled sample / data URL / HTTP URL into ImageInput."""
    return await _core_ingest_image(
        source,
        width=width,
        height=height,
        name=name,
        timeout=timeout,
    )


# ---------------------------------------------------------------------------
# Visual Tools: Crop-and-Zoom & Overlay Preview Renderer (Pillow)
# ---------------------------------------------------------------------------


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    c = hex_color.lstrip("#")
    if len(c) != 6:
        return (16, 185, 129)
    return (int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16))


def _crop_zoom_image(
    image: ImageInput,
    norm_box: tuple[int, int, int, int],
    *,
    margin_ratio: float = 0.06,
    max_side: int = 768,
) -> tuple[str | None, dict[str, int]]:
    """Crop normalized (ymin, xmin, ymax, xmax) region with slight context margin for visual zoom."""
    y1, x1, y2, x2 = norm_box
    bw = max(10, x2 - x1)
    bh = max(10, y2 - y1)
    pad_x = max(15, int(bw * margin_ratio))
    pad_y = max(15, int(bh * margin_ratio))
    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(1000, x2 + pad_x)
    cy2 = min(1000, y2 + pad_y)
    bounds = {"xmin": cx1, "ymin": cy1, "xmax": cx2, "ymax": cy2}

    if Image is None:
        return None, bounds
    raw = image.decode_bytes()
    if not raw:
        return None, bounds
    try:
        im = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        return None, bounds

    px1 = max(0, min(im.width - 1, int(round(cx1 / 1000.0 * im.width))))
    py1 = max(0, min(im.height - 1, int(round(cy1 / 1000.0 * im.height))))
    px2 = max(px1 + 2, min(im.width, int(round(cx2 / 1000.0 * im.width))))
    py2 = max(py1 + 2, min(im.height, int(round(cy2 / 1000.0 * im.height))))
    crop = im.crop((px1, py1, px2, py2))

    scale = min(max_side / max(crop.width, 1), max_side / max(crop.height, 1), 2.5)
    if scale != 1.0:
        crop = crop.resize(
            (max(32, int(crop.width * scale)), max(32, int(crop.height * scale))),
            Image.Resampling.LANCZOS,
        )

    buf = io.BytesIO()
    crop.save(buf, format="JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}", bounds


def _render_overlay_preview(
    image: ImageInput,
    queries: list[GroundedQuery],
    *,
    max_side: int = 1024,
) -> str | None:
    """Render all current annotations (polygons, points, lines, IDs) onto the image for visual inspection."""
    if Image is None or ImageDraw is None:
        return None
    raw = image.decode_bytes()
    if not raw:
        return None
    try:
        base = Image.open(io.BytesIO(raw)).convert("RGBA")
    except Exception:
        return None

    scale = min(1.0, max_side / max(base.width, base.height, 1))
    rw = max(1, int(round(base.width * scale)))
    rh = max(1, int(round(base.height * scale)))
    if scale < 1.0:
        base = base.resize((rw, rh), Image.Resampling.LANCZOS)

    sx = rw / float(image.width)
    sy = rh / float(image.height)
    overlay = Image.new("RGBA", (rw, rh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")

    # Draw larger regions first and smaller nested fine-grained parts on top,
    # followed by lines and points, so internal parts (e.g. binding posts) stay visible.
    draw_items: list[tuple[int, float, int, tuple[int, int, int], GroundedQuery, GroundedTarget]] = []
    color_idx = 0
    order_seq = 0
    for g in queries:
        rgb = _hex_to_rgb(STUDIO_COLORS[color_idx % len(STUDIO_COLORS)])
        color_idx += 1
        for t in g.targets:
            order_seq += 1
            if t.geometry == "region" and t.polygons:
                area = sum(_polygon_area(p) for p in t.polygons)
                draw_items.append((0, -area, order_seq, rgb, g, t))
            elif t.geometry == "line" and t.points and len(t.points) >= 2:
                draw_items.append((1, 0.0, order_seq, rgb, g, t))
            elif t.geometry == "point" and t.point is not None:
                draw_items.append((2, 0.0, order_seq, rgb, g, t))
    draw_items.sort(key=lambda item: (item[0], item[1], item[2]))

    placer = _LabelPlacer(rw, rh, margin=2, padding=2)
    tag_font = _core_load_font(12)
    pending_tags: list[tuple[str, tuple[float, float, float, float], tuple[int, int, int]]] = []

    for _, _, _, rgb, g, t in draw_items:
        tag_box: tuple[float, float, float, float] | None = None
        if t.geometry == "region" and t.polygons:
            # A target-local layer prevents holes from erasing other targets.
            region = Image.new("RGBA", (rw, rh), (0, 0, 0, 0))
            region_draw = ImageDraw.Draw(region, "RGBA")
            all_xs: list[float] = []
            all_ys: list[float] = []
            for idx in sorted(range(len(t.polygons)), key=lambda i: _polygon_area(t.polygons[i]), reverse=True):
                poly = t.polygons[idx]
                if len(poly) < 3:
                    continue
                pts = [(p[0] * sx, p[1] * sy) for p in poly]
                region_draw.polygon(pts, fill=(rgb[0], rgb[1], rgb[2], 54))
                region_draw.line(pts + [pts[0]], fill=(rgb[0], rgb[1], rgb[2], 242), width=3)
                for hole in t.polygon_holes[idx] if idx < len(t.polygon_holes) else []:
                    hole_pts = [(x * sx, y * sy) for x, y in hole]
                    region_draw.polygon(hole_pts, fill=(0, 0, 0, 0))
                    region_draw.line(hole_pts + [hole_pts[0]], fill=(*rgb, 240), width=2)
                all_xs.extend(p[0] for p in pts)
                all_ys.extend(p[1] for p in pts)
            overlay.alpha_composite(region)
            draw = ImageDraw.Draw(overlay, "RGBA")
            if all_xs and all_ys:
                tag_box = (min(all_xs), min(all_ys), max(all_xs), max(all_ys))
        elif t.geometry == "point" and t.point is not None:
            px, py = t.point[0] * sx, t.point[1] * sy
            r = 9
            draw.ellipse((px - r, py - r, px + r, py + r), fill=(rgb[0], rgb[1], rgb[2], 95), outline=(rgb[0], rgb[1], rgb[2], 255), width=2)
            draw.line((px - 13, py, px + 13, py), fill=(255, 255, 255, 230), width=2)
            draw.line((px, py - 13, px, py + 13), fill=(255, 255, 255, 230), width=2)
            tag_box = (px - r, py - r, px + r, py + r)
        elif t.geometry == "line" and t.points and len(t.points) >= 2:
            pts = [(p[0] * sx, p[1] * sy) for p in t.points]
            draw.line(pts, fill=(0, 0, 0, 170), width=6)
            draw.line(pts, fill=(rgb[0], rgb[1], rgb[2], 255), width=3)
            for end_pt in (pts[0], pts[-1]):
                draw.ellipse((end_pt[0] - 4, end_pt[1] - 4, end_pt[0] + 4, end_pt[1] + 4), fill=(255, 255, 255, 255), outline=(rgb[0], rgb[1], rgb[2], 255), width=2)
            tag_box = (min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts))

        if tag_box is not None:
            pending_tags.append((g.query_id, tag_box, rgb))

    # Draw all tags on top using 2D collision avoidance + leader lines so labels never pile up
    for tag_text, box, rgb in pending_tags:
        placer.place_and_draw(
            draw,
            tag_text,
            box=box,
            rgb=rgb,
            font=tag_font,
            prefer="top_left",
            pad_x=5,
            pad_y=2,
            draw_leader=True,
        )

    combined = Image.alpha_composite(base, overlay).convert("RGB")
    buf = io.BytesIO()
    combined.save(buf, format="JPEG", quality=86)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _render_layered_verification_sheet(
    image: ImageInput,
    queries: list[GroundedQuery],
    *,
    max_side: int = 900,
) -> str | None:
    """When annotations are dense, render a 2-panel de-cluttered sheet: [Macro Regions] | [Fine Parts/Text/Point/Line]."""
    if Image is None or ImageDraw is None:
        return None
    total_targets = sum(len(q.targets) for q in queries)
    fine_queries = [q for q in queries if q.query_type in ("part", "text", "point", "line") and q.targets]
    macro_queries = [q for q in queries if q.query_type not in ("part", "text", "point", "line", "no_target") and q.targets]
    if total_targets < 10 or not fine_queries or not macro_queries:
        return None

    macro_url = _render_overlay_preview(image, macro_queries, max_side=max_side)
    fine_url = _render_overlay_preview(image, fine_queries, max_side=max_side)
    if not macro_url or not fine_url:
        return None
    try:
        im_m = Image.open(io.BytesIO(base64.b64decode(macro_url.split(",", 1)[1]))).convert("RGB")
        im_f = Image.open(io.BytesIO(base64.b64decode(fine_url.split(",", 1)[1]))).convert("RGB")
    except Exception:
        return None
    header_h = 28
    pad = 10
    w = im_m.width + im_f.width + pad * 3
    h = max(im_m.height, im_f.height) + header_h + pad * 2
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = _core_load_font(14)
    draw.text((pad, 6), f"LEFT: 宏观目标层 ({len(macro_queries)} Query)", fill=(20, 40, 60), font=font)
    draw.text((pad * 2 + im_m.width, 6), f"RIGHT: 细粒度部件/文本/点线层 ({len(fine_queries)} Query)", fill=(120, 40, 20), font=font)
    canvas.paste(im_m, (pad, header_h))
    canvas.paste(im_f, (pad * 2 + im_m.width, header_h))
    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=86)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _render_segmentation_preview(
    image: ImageInput,
    masks: list[SegmentationMask],
    refs: list[str | None],
    text_prompt: str,
    *,
    max_side: int = 1024,
) -> tuple[str, str] | None:
    """Render text-segmentation candidate masks onto the original image so the agent can visually accept or modify them."""
    if Image is None or ImageDraw is None:
        return None
    if not any(m.polygons for m in masks):
        return None
    raw = image.decode_bytes()
    if not raw:
        return None
    try:
        base = Image.open(io.BytesIO(raw)).convert("RGBA")
    except Exception:
        return None

    scale = min(1.0, max_side / max(base.width, base.height, 1))
    rw = max(1, int(round(base.width * scale)))
    rh = max(1, int(round(base.height * scale)))
    if scale < 1.0:
        base = base.resize((rw, rh), Image.Resampling.LANCZOS)

    sx = rw / float(image.width)
    sy = rh / float(image.height)
    overlay = Image.new("RGBA", (rw, rh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")

    drawn = 0
    for idx, mask in enumerate(masks):
        if not mask.polygons:
            continue
        rgb = _hex_to_rgb(STUDIO_COLORS[idx % len(STUDIO_COLORS)])
        region = Image.new("RGBA", (rw, rh), (0, 0, 0, 0))
        region_draw = ImageDraw.Draw(region, "RGBA")
        anchor: tuple[float, float] | None = None
        for p_idx in sorted(range(len(mask.polygons)), key=lambda i: _polygon_area(mask.polygons[i]), reverse=True):
            poly = mask.polygons[p_idx]
            if len(poly) < 3:
                continue
            pts = [(p[0] * sx, p[1] * sy) for p in poly]
            region_draw.polygon(pts, fill=(rgb[0], rgb[1], rgb[2], 78))
            region_draw.line(pts + [pts[0]], fill=(rgb[0], rgb[1], rgb[2], 245), width=3)
            for hole in mask.polygon_holes[p_idx] if p_idx < len(mask.polygon_holes) else []:
                hole_pts = [(x * sx, y * sy) for x, y in hole]
                region_draw.polygon(hole_pts, fill=(0, 0, 0, 0))
                region_draw.line(hole_pts + [hole_pts[0]], fill=(*rgb, 240), width=2)
            if anchor is None:
                anchor = (min(p[0] for p in pts), min(p[1] for p in pts))
        overlay.alpha_composite(region)
        draw = ImageDraw.Draw(overlay, "RGBA")
        if anchor is not None:
            ref_tag = refs[idx] or f"#{idx}"
            tag = f"#{idx} {ref_tag}"
            tx = max(2, min(rw - max(48, len(tag) * 7 + 12), int(anchor[0])))
            ty = max(2, min(rh - 20, int(anchor[1]) - 18))
            draw.rectangle((tx, ty, tx + max(36, len(tag) * 7 + 10), ty + 18), fill=(rgb[0], rgb[1], rgb[2], 235))
            draw.text((tx + 5, ty + 3), tag, fill=(255, 255, 255, 255))
        drawn += 1

    if drawn == 0:
        return None
    combined = Image.alpha_composite(base, overlay).convert("RGB")
    buf = io.BytesIO()
    combined.save(buf, format="JPEG", quality=86)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    short_prompt = text_prompt.strip()[:40]
    caption = (
        f"[文本分割预览: {short_prompt}，共 {drawn} 个有效掩码] "
        "请肉眼检查轮廓质量：贴合准确则直接保留对应 geometry_ref 写入 upsert_annotation；"
        "若偏位/漏切/粘连/误含标号文字，请调参重试或改用 run_python / vlm_polygon 修正。"
    )
    return caption, f"data:image/jpeg;base64,{b64}"


# ---------------------------------------------------------------------------
# Safe Pure-Python Geometry Code Sandbox (`run_python` tool)
# ---------------------------------------------------------------------------


def _geom_ellipse_polygon(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    steps: int = 32,
    rotation_deg: float = 0.0,
) -> list[tuple[float, float]]:
    n = max(8, min(128, int(steps)))
    rad = math.radians(rotation_deg)
    cos_r, sin_r = math.cos(rad), math.sin(rad)
    pts: list[tuple[float, float]] = []
    for i in range(n):
        theta = (2.0 * math.pi * i) / n
        lx = rx * math.cos(theta)
        ly = ry * math.sin(theta)
        pts.append((round(cx + lx * cos_r - ly * sin_r, 1), round(cy + lx * sin_r + ly * cos_r, 1)))
    return pts


def _geom_rounded_rect_polygon(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    radius: float,
    steps_per_corner: int = 6,
) -> list[tuple[float, float]]:
    left, right = min(x1, x2), max(x1, x2)
    top, bottom = min(y1, y2), max(y1, y2)
    r = max(0.0, min(radius, (right - left) / 2.0, (bottom - top) / 2.0))
    if r < 0.5:
        return [(left, top), (right, top), (right, bottom), (left, bottom)]
    s = max(2, min(16, int(steps_per_corner)))
    corners = [
        (right - r, top + r, -math.pi / 2, 0.0),
        (right - r, bottom - r, 0.0, math.pi / 2),
        (left + r, bottom - r, math.pi / 2, math.pi),
        (left + r, top + r, math.pi, 3 * math.pi / 2),
    ]
    pts: list[tuple[float, float]] = []
    for cx, cy, a0, a1 in corners:
        for i in range(s + 1):
            a = a0 + (a1 - a0) * (i / s)
            pts.append((round(cx + r * math.cos(a), 1), round(cy + r * math.sin(a), 1)))
    return pts


def _geom_regular_polygon(
    cx: float,
    cy: float,
    radius: float,
    sides: int = 6,
    rotation_deg: float = -90.0,
) -> list[tuple[float, float]]:
    n = max(3, min(64, int(sides)))
    base = math.radians(rotation_deg)
    return [
        (
            round(cx + radius * math.cos(base + 2.0 * math.pi * i / n), 1),
            round(cy + radius * math.sin(base + 2.0 * math.pi * i / n), 1),
        )
        for i in range(n)
    ]


def _geom_arc_points(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    start_deg: float,
    end_deg: float,
    steps: int = 24,
) -> list[tuple[float, float]]:
    n = max(3, min(128, int(steps)))
    a0, a1 = math.radians(start_deg), math.radians(end_deg)
    return [
        (
            round(cx + rx * math.cos(a0 + (a1 - a0) * (i / (n - 1))), 1),
            round(cy + ry * math.sin(a0 + (a1 - a0) * (i / (n - 1))), 1),
        )
        for i in range(n)
    ]


def _geom_bezier_curve(
    control_points: list[tuple[float, float]],
    steps: int = 24,
) -> list[tuple[float, float]]:
    if len(control_points) < 2:
        return list(control_points)
    n = max(4, min(128, int(steps)))
    pts: list[tuple[float, float]] = []
    for i in range(n):
        t = i / (n - 1)
        curr = [(float(p[0]), float(p[1])) for p in control_points]
        while len(curr) > 1:
            curr = [
                (
                    (1 - t) * curr[j][0] + t * curr[j + 1][0],
                    (1 - t) * curr[j][1] + t * curr[j + 1][1],
                )
                for j in range(len(curr) - 1)
            ]
        pts.append((round(curr[0][0], 1), round(curr[0][1], 1)))
    return pts


def _geom_line_intersection(
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    p4: tuple[float, float],
) -> tuple[float, float] | None:
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4, y4 = p4
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-9:
        return None
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
    return (round(px, 1), round(py, 1))


_FORBIDDEN_AST_NODES = (
    ast.Global,
    ast.Nonlocal,
    ast.AsyncWith,
    ast.AsyncFor,
    ast.AsyncFunctionDef,
)

_SAFE_IMPORT_MODULES = {
    "math",
    "statistics",
    "json",
    "re",
    "collections",
    "itertools",
    "heapq",
    "colorsys",
    "PIL",
    "PIL.Image",
    "PIL.ImageDraw",
    "PIL.ImageFilter",
    "PIL.ImageOps",
    "PIL.ImageEnhance",
    "PIL.ImageStat",
    "PIL.ImageChops",
    "numpy",
    "cv2",
}

_FORBIDDEN_NAMES = {
    "__import__",
    "eval",
    "exec",
    "compile",
    "open",
    "input",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "dir",
    "breakpoint",
    "exit",
    "quit",
}


def _vision_encode_preview(pil_img: Any, max_side: int = 1024) -> str:
    if Image is None or not isinstance(pil_img, Image.Image):
        raise ValueError("show_image 需要传入 PIL.Image.Image 对象")
    out = pil_img.convert("RGB")
    scale = min(1.0, max_side / max(out.width, out.height, 1))
    if scale < 1.0:
        out = out.resize(
            (max(32, int(round(out.width * scale))), max(32, int(round(out.height * scale)))),
            Image.Resampling.LANCZOS,
        )
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _vision_draw_grid(
    pil_img: Any,
    step: int = 100,
    origin_norm: tuple[float, float] = (0.0, 0.0),
    size_norm: tuple[float, float] = (1000.0, 1000.0),
) -> Any:
    if Image is None or ImageDraw is None or not isinstance(pil_img, Image.Image):
        raise ValueError("draw_grid 需要传入 PIL.Image.Image 对象")
    step_n = max(10, min(500, int(step)))
    base = pil_img.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")
    w, h = base.size
    ox, oy = float(origin_norm[0]), float(origin_norm[1])
    sw, sh = max(1.0, float(size_norm[0])), max(1.0, float(size_norm[1]))

    start_x = int(math.ceil(ox / step_n) * step_n)
    end_x = int(math.floor((ox + sw) / step_n) * step_n)
    for gx in range(start_x, end_x + 1, step_n):
        px = int(round((gx - ox) / sw * w))
        if 0 <= px < w:
            draw.line([(px, 0), (px, h)], fill=(0, 220, 200, 115), width=1)
            draw.rectangle((px + 1, 2, min(w - 1, px + 34), 16), fill=(15, 23, 30, 175))
            draw.text((px + 3, 3), str(gx), fill=(240, 255, 250, 245))

    start_y = int(math.ceil(oy / step_n) * step_n)
    end_y = int(math.floor((oy + sh) / step_n) * step_n)
    for gy in range(start_y, end_y + 1, step_n):
        py = int(round((gy - oy) / sh * h))
        if 0 <= py < h:
            draw.line([(0, py), (w, py)], fill=(0, 220, 200, 115), width=1)
            draw.rectangle((2, py + 1, 35, min(h - 1, py + 15)), fill=(15, 23, 30, 175))
            draw.text((4, py + 2), str(gy), fill=(240, 255, 250, 245))

    return Image.alpha_composite(base, overlay).convert("RGB")


def _dp_simplify_ring(pts: list[tuple[float, float]], eps: float) -> list[tuple[float, float]]:
    if len(pts) <= 4 or eps <= 0:
        return pts

    def _dp(seg: list[tuple[float, float]]) -> list[tuple[float, float]]:
        if len(seg) <= 2:
            return seg
        ax, ay = seg[0]
        bx, by = seg[-1]
        dx, dy = bx - ax, by - ay
        denom = math.hypot(dx, dy)
        best_i, best_d = 0, -1.0
        for i in range(1, len(seg) - 1):
            px, py = seg[i]
            d = math.hypot(px - ax, py - ay) if denom < 1e-9 else abs(dy * px - dx * py + bx * ay - by * ax) / denom
            if d > best_d:
                best_d, best_i = d, i
        if best_d > eps:
            left = _dp(seg[: best_i + 1])
            right = _dp(seg[best_i:])
            return left[:-1] + right
        return [seg[0], seg[-1]]

    simplified = _dp(pts + [pts[0]])
    if len(simplified) >= 2 and simplified[0] == simplified[-1]:
        simplified = simplified[:-1]
    return simplified if len(simplified) >= 3 else pts


def _vision_mask_to_polygons(
    mask_img: Any,
    width: int,
    height: int,
    threshold: int = 128,
    min_area: float = 16.0,
    simplify_eps: float = 2.0,
    max_contours: int = 40,
    max_trace: int = 640,
    holes_out: list | None = None,
) -> list[list[tuple[float, float]]]:
    """Trace closed foreground polygon contours from a PIL mask image or 2D array in pure Python."""
    if Image is not None and isinstance(mask_img, Image.Image):
        gray = mask_img.convert("L")
        mw, mh = gray.size
        trace_cap = max(64, min(2048 if holes_out is not None else 1024, int(max_trace)))
        scale = min(1.0, trace_cap / max(mw, mh, 1))
        if scale < 1.0:
            tw = max(8, int(round(mw * scale)))
            th = max(8, int(round(mh * scale)))
            gray = gray.resize((tw, th), Image.Resampling.NEAREST)
        else:
            tw, th = mw, mh
        raw = gray.tobytes()
        grid = [bytearray(1 if raw[y * tw + x] >= threshold else 0 for x in range(tw)) for y in range(th)]
    elif isinstance(mask_img, (list, tuple)) and mask_img and isinstance(mask_img[0], (list, tuple)):
        th = len(mask_img)
        tw = len(mask_img[0])
        grid = [bytearray(1 if float(mask_img[y][x]) >= threshold else 0 for x in range(tw)) for y in range(th)]
    else:
        raise ValueError("mask_to_polygons 需要传入 PIL.Image.Image 或二维像素数组")

    adj: dict[tuple[int, int], list[tuple[int, int]]] = collections.defaultdict(list)
    for y in range(th):
        if holes_out is not None and len(adj) > 60000:
            raise ValueError("轮廓过于复杂，请缩小 bbox 或提供前景 seed")
        row = grid[y]
        row_up = grid[y - 1] if y > 0 else None
        row_dn = grid[y + 1] if y + 1 < th else None
        for x in range(tw):
            if not row[x]:
                continue
            if row_up is None or not row_up[x]:
                adj[(x, y)].append((x + 1, y))
            if x + 1 >= tw or not row[x + 1]:
                adj[(x + 1, y)].append((x + 1, y + 1))
            if row_dn is None or not row_dn[x]:
                adj[(x + 1, y + 1)].append((x, y + 1))
            if x == 0 or not row[x - 1]:
                adj[(x, y + 1)].append((x, y))

    sx = float(width) / float(tw)
    sy = float(height) / float(th)
    polys: list[tuple[float, list[tuple[float, float]]]] = []

    while adj:
        start = next(iter(adj))
        nxt = adj[start].pop()
        if not adj[start]:
            del adj[start]
        loop = [start]
        prev, curr = start, nxt
        while curr != start and curr in adj:
            loop.append(curr)
            cands = adj[curr]
            if len(cands) == 1:
                chosen = cands.pop()
            else:
                # Turn right preference at saddle points to avoid self-crossings
                dx, dy = curr[0] - prev[0], curr[1] - prev[1]
                right_dir = (-dy, dx)
                pick_idx = 0
                for ci, cand in enumerate(cands):
                    if (cand[0] - curr[0], cand[1] - curr[1]) == right_dir:
                        pick_idx = ci
                        break
                chosen = cands.pop(pick_idx)
            if not cands:
                del adj[curr]
            prev, curr = curr, chosen

        if len(loop) < 3:
            continue
        # Remove collinear grid vertices
        compressed: list[tuple[int, int]] = []
        n_loop = len(loop)
        for i in range(n_loop):
            p0 = loop[(i - 1) % n_loop]
            p1 = loop[i]
            p2 = loop[(i + 1) % n_loop]
            if (p1[0] - p0[0]) * (p2[1] - p1[1]) != (p1[1] - p0[1]) * (p2[0] - p1[0]):
                compressed.append(p1)
        if len(compressed) < 3:
            continue
        # Signed shoelace area in image coords (positive = CW outer loop)
        signed = 0.0
        for i in range(len(compressed)):
            x1, y1 = compressed[i]
            x2, y2 = compressed[(i + 1) % len(compressed)]
            signed += x1 * y2 - x2 * y1
        if signed <= 0:
            if signed < 0 and holes_out is not None:
                holes_out.append(compressed)
            continue
        scaled = [
            (round(max(0.0, min(float(width), x * sx)), 1), round(max(0.0, min(float(height), y * sy)), 1))
            for x, y in compressed
        ]
        simplified = _dp_simplify_ring(scaled, float(simplify_eps))
        area = _polygon_area(simplified)
        if len(simplified) >= 3 and area >= float(min_area):
            polys.append((area, simplified))

    polys.sort(key=lambda item: item[0], reverse=True)
    limit = max(1, min(100, int(max_contours)))
    if holes_out is not None and len(polys) + len(holes_out) > limit:
        raise ValueError("候选轮廓过多，请缩小 bbox 或用 seed 限定连通块")
    return [poly for _, poly in polys[:limit]]


def _region_candidate(image: ImageInput, name: str, args: dict, record: dict | None) -> tuple:
    preview, mask, details = process_region(image, name, args, record)
    left, top, right, bottom = details["roi_px"]
    scale = min(8, 896 / max(preview.size))
    preview = preview.resize((max(1, round(preview.width * scale)), max(1, round(preview.height * scale))),
                             Image.Resampling.NEAREST if scale > 1 else Image.Resampling.LANCZOS)
    origin = (left * 1000 / image.width, top * 1000 / image.height)
    extent = ((right - left) * 1000 / image.width, (bottom - top) * 1000 / image.height)
    bounds = [round(value, 2) for value in (*origin, origin[0] + extent[0], origin[1] + extent[1])]
    details["roi_norm"] = bounds
    if mask is None:
        if "grid_step" in args:
            preview = _vision_draw_grid(preview, integer(args["grid_step"], "grid_step", 10, 500), origin, extent)
        return details, None, _vision_encode_preview(preview)

    holes = []
    polygons = _vision_mask_to_polygons(mask, *mask.size, min_area=1, simplify_eps=0, max_trace=2048,
                                        max_contours=100, holes_out=holes)
    grouped = [[] for _ in polygons]

    def translate(ring):
        return [(horizontal + left, vertical + top) for horizontal, vertical in ring]

    for hole in holes:
        corner_x, corner_y = min(hole)
        sample_x, sample_y = corner_x + .5, corner_y + .5
        for index in reversed(range(len(polygons))):
            ring = polygons[index]
            crossings = sum(1 for start, end in zip(ring, ring[1:] + ring[:1])
                            if (start[1] > sample_y) != (end[1] > sample_y) and start[0] > sample_x)
            if crossings % 2:
                grouped[index].append(translate(hole))
                break
        else:
            raise ValueError("无法匹配内部孔洞，请缩小范围后重试")
    details.update(polygon_count=len(polygons), hole_count=len(holes))
    candidate = {"tool": name, "polygons": [translate(ring) for ring in polygons],
                 "polygon_holes": grouped, "bbox": details["bbox_px"]}
    return details, candidate, _vision_encode_preview(preview)


def _clean_geometry_dict(raw: dict[str, Any], width: int, height: int) -> dict[str, Any]:
    tol_x = max(12.0, width * 0.03)
    tol_y = max(12.0, height * 0.03)

    def clamp_pt(pt: Any) -> tuple[float, float]:
        if isinstance(pt, dict) and "x" in pt and "y" in pt:
            x, y = float(pt["x"]), float(pt["y"])
        elif isinstance(pt, (list, tuple)) and len(pt) == 2:
            x, y = float(pt[0]), float(pt[1])
        else:
            raise ValueError(f"Invalid coordinate point: {pt}")
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("Non-finite coordinate generated")
        if x < -tol_x or x > width + tol_x or y < -tol_y or y > height + tol_y:
            raise ValueError(
                f"坐标 ({x:.1f}, {y:.1f}) 超出原图像素范围 (0..{width}, 0..{height})！"
                f"run_python 的 result 必须使用原图像素坐标而非 0-1000 归一化坐标，请先用 to_px(xn, yn) 转换后再输出。"
            )
        return (
            round(max(0.0, min(float(width), x)), 1),
            round(max(0.0, min(float(height), y)), 1),
        )

    cleaned: dict[str, Any] = {}
    if "point" in raw and raw["point"] is not None:
        cleaned["point"] = clamp_pt(raw["point"])
    if "points" in raw and isinstance(raw["points"], (list, tuple)):
        pts = [clamp_pt(p) for p in raw["points"]]
        if len(pts) >= 2:
            cleaned["points"] = pts
            if raw.get("line_kind") in ("segment", "line", "path"):
                cleaned["line_kind"] = raw["line_kind"]
    if "polygons" in raw and isinstance(raw["polygons"], (list, tuple)):
        polys = []
        for poly in raw["polygons"]:
            if isinstance(poly, (list, tuple)) and len(poly) >= 3:
                polys.append([clamp_pt(p) for p in poly])
        if polys:
            cleaned["polygons"] = polys
    elif "polygon" in raw and isinstance(raw["polygon"], (list, tuple)):
        if len(raw["polygon"]) >= 3:
            cleaned["polygons"] = [[clamp_pt(p) for p in raw["polygon"]]]
    if "holes" in raw and isinstance(raw["holes"], (list, tuple)) and "polygons" in cleaned:
        cleaned["polygon_holes"] = [
            [[clamp_pt(p) for p in hole] for hole in group if isinstance(hole, (list, tuple)) and len(hole) >= 3]
            for group in raw["holes"]
            if isinstance(group, (list, tuple))
        ]
    return cleaned


def execute_vision_python(
    code: str,
    *,
    width: int,
    height: int,
    bbox: tuple[float, float, float, float] | None = None,
    pil_image: Any = None,
    annotations: dict[str, Any] | None = None,
    geometries: dict[str, Any] | None = None,
    require_geometry: bool = False,
) -> dict[str, Any]:
    """Execute AST-verified vision & geometry Python code with image pixel access, print capture, and show_image()."""
    tree = ast.parse(code, mode="exec")
    node_count = 0
    for node in ast.walk(tree):
        node_count += 1
        if node_count > 2500:
            raise ValueError("Python code exceeds AST complexity limit (2500 nodes)")
        if isinstance(node, _FORBIDDEN_AST_NODES):
            raise ValueError(f"Disallowed Python syntax in sandbox: {type(node).__name__}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in _SAFE_IMPORT_MODULES:
                    raise ValueError(f"Disallowed import in sandbox: {alias.name}")
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level != 0 or mod not in _SAFE_IMPORT_MODULES:
                raise ValueError(f"Disallowed import in sandbox: {mod}")
            for alias in node.names:
                if alias.name.startswith("_"):
                    raise ValueError("Private import is disallowed")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError("Private/dunder attribute access is disallowed")
        if isinstance(node, ast.Name) and (
            (len(node.id) > 1 and node.id.startswith("_")) or node.id in _FORBIDDEN_NAMES
        ):
            raise ValueError(f"Disallowed identifier in sandbox: {node.id}")

    stdout_lines: list[str] = []
    visual_outputs: list[tuple[str, str]] = []

    def safe_print(*pargs: Any, sep: str = " ", end: str = "\n", **_: Any) -> None:
        text = sep.join(str(a) for a in pargs) + end
        if sum(len(s) for s in stdout_lines) < 4000:
            stdout_lines.append(text)

    def safe_import(name: str, globals_dict: Any = None, locals_dict: Any = None, fromlist: Any = (), level: int = 0) -> Any:
        if level != 0 or name not in _SAFE_IMPORT_MODULES:
            raise ValueError(f"Disallowed import in sandbox: {name}")
        return importlib.import_module(name) if not fromlist else __import__(name, globals_dict, locals_dict, fromlist, 0)

    def show_image(img_obj: Any, caption: str = "") -> str:
        if len(visual_outputs) >= 8:
            raise ValueError("单次 run_python 最多调用 8 次 show_image（多图请用 PIL 拼成网格图后展示）")
        data_url = _vision_encode_preview(img_obj)
        cap = str(caption).strip() or f"[Python 视觉输出 #{len(visual_outputs) + 1}]"
        visual_outputs.append((cap, data_url))
        return f"queued_visual_{len(visual_outputs)}"

    working_img = pil_image.copy() if (Image is not None and isinstance(pil_image, Image.Image)) else None

    def crop_norm(
        xmin: float,
        ymin: float,
        xmax: float,
        ymax: float,
        scale: float = 2.0,
        grid: bool = True,
    ) -> Any:
        if working_img is None or Image is None:
            raise ValueError("当前上下文无可用图像对象")
        cx1 = max(0.0, min(999.0, float(xmin)))
        cy1 = max(0.0, min(999.0, float(ymin)))
        cx2 = max(cx1 + 1.0, min(1000.0, float(xmax)))
        cy2 = max(cy1 + 1.0, min(1000.0, float(ymax)))
        px1 = max(0, min(working_img.width - 1, int(round(cx1 / 1000.0 * working_img.width))))
        py1 = max(0, min(working_img.height - 1, int(round(cy1 / 1000.0 * working_img.height))))
        px2 = max(px1 + 2, min(working_img.width, int(round(cx2 / 1000.0 * working_img.width))))
        py2 = max(py1 + 2, min(working_img.height, int(round(cy2 / 1000.0 * working_img.height))))
        crop = working_img.crop((px1, py1, px2, py2))
        s = max(0.2, min(float(scale), 1024.0 / max(crop.width, crop.height, 1)))
        if abs(s - 1.0) > 0.05:
            crop = crop.resize(
                (max(32, int(round(crop.width * s))), max(32, int(round(crop.height * s)))),
                Image.Resampling.LANCZOS,
            )
        if grid:
            span = max(cx2 - cx1, cy2 - cy1)
            g_step = 20 if span <= 160 else (50 if span <= 400 else 100)
            crop = _vision_draw_grid(crop, step=g_step, origin_norm=(cx1, cy1), size_norm=(cx2 - cx1, cy2 - cy1))
        return crop

    safe_builtins = {
        "__import__": safe_import,
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "chr": chr,
        "dict": dict,
        "divmod": divmod,
        "enumerate": enumerate,
        "filter": filter,
        "float": float,
        "frozenset": frozenset,
        "int": int,
        "isinstance": isinstance,
        "len": len,
        "list": list,
        "map": map,
        "max": max,
        "min": min,
        "ord": ord,
        "pow": pow,
        "print": safe_print,
        "range": range,
        "reversed": reversed,
        "round": round,
        "set": set,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
        "ValueError": ValueError,
        "TypeError": TypeError,
        "KeyError": KeyError,
        "IndexError": IndexError,
        "ZeroDivisionError": ZeroDivisionError,
    }
    env: dict[str, Any] = {
        "__builtins__": safe_builtins,
        "math": math,
        "statistics": statistics,
        "json": json,
        "re": re,
        "colorsys": colorsys,
        "collections": collections,
        "itertools": itertools,
        "heapq": heapq,
        "width": int(width),
        "height": int(height),
        "bbox": bbox,
        "image": working_img,
        "annotations": annotations or {},
        "geometries": geometries or {},
        "Image": Image,
        "ImageDraw": ImageDraw,
        "ImageFilter": ImageFilter,
        "ImageOps": ImageOps,
        "ImageEnhance": ImageEnhance,
        "ImageStat": ImageStat,
        "ImageChops": ImageChops,
        "show_image": show_image,
        "crop_norm": crop_norm,
        "draw_grid": lambda img_obj=None, step=100, origin_norm=(0.0, 0.0), size_norm=(1000.0, 1000.0): _vision_draw_grid(
            img_obj if img_obj is not None else working_img, step=step, origin_norm=origin_norm, size_norm=size_norm
        ),
        "to_px": lambda xn, yn: (round(float(xn) / 1000.0 * width, 1), round(float(yn) / 1000.0 * height, 1)),
        "to_norm": lambda xp, yp: (round(float(xp) / max(1, width) * 1000.0, 1), round(float(yp) / max(1, height) * 1000.0, 1)),
        "mask_to_polygons": lambda mask_obj, threshold=128, min_area=16.0, simplify_eps=2.0, max_contours=40, max_trace=640: _vision_mask_to_polygons(
            mask_obj,
            width,
            height,
            threshold=threshold,
            min_area=min_area,
            simplify_eps=simplify_eps,
            max_contours=max_contours,
            max_trace=max_trace,
        ),
        "ellipse_polygon": _geom_ellipse_polygon,
        "rounded_rect_polygon": _geom_rounded_rect_polygon,
        "regular_polygon": _geom_regular_polygon,
        "arc_points": _geom_arc_points,
        "bezier_curve": _geom_bezier_curve,
        "line_intersection": _geom_line_intersection,
        "bbox_poly": lambda x1, y1, x2, y2: [(x1, y1), (x2, y1), (x2, y2), (x1, y2)],
    }
    for opt_name, alias in (("numpy", "np"), ("cv2", "cv2")):
        try:
            env[alias] = importlib.import_module(opt_name)
        except ImportError:
            pass

    exec(compile(tree, "<vision_python_sandbox>", "exec"), env, env)  # noqa: S102

    result = env.get("result")
    single_geom: dict[str, Any] | None = None
    batch_geoms: dict[str, dict[str, Any]] = {}

    if isinstance(result, dict):
        if Image is not None and isinstance(result.get("preview_image"), Image.Image):
            show_image(result["preview_image"], str(result.get("caption") or ""))
        if isinstance(result.get("geometries"), dict):
            for g_key, g_val in result["geometries"].items():
                if isinstance(g_val, dict):
                    cleaned = _clean_geometry_dict(g_val, width, height)
                    if cleaned:
                        batch_geoms[str(g_key)] = cleaned
        cleaned_single = _clean_geometry_dict(result, width, height)
        if cleaned_single:
            single_geom = cleaned_single

    stdout_text = "".join(stdout_lines).strip()[:4000]
    if require_geometry:
        if not single_geom:
            raise ValueError("Geometry code must assign valid geometry to `result`")
        return single_geom

    if single_geom is None and not batch_geoms and not stdout_text and not visual_outputs:
        raise ValueError(
            "代码未产出任何结果：请将几何赋给 `result`（或 `result={'geometries': {...}}`），或调用 `show_image(...)` / `print(...)`"
        )

    return {
        "geometry": single_geom,
        "geometries": batch_geoms,
        "stdout": stdout_text,
        "visuals": visual_outputs,
    }


def execute_geometry_code(
    code: str,
    *,
    width: int,
    height: int,
    bbox: tuple[float, float, float, float] | None = None,
) -> dict[str, Any]:
    """Execute an AST-verified pure-Python geometry snippet (backward-compatible entrypoint)."""
    return execute_vision_python(
        code, width=width, height=height, bbox=bbox, require_geometry=True
    )


def render_element_mask_bytes(element: dict[str, Any], width: int, height: int) -> bytes:
    """Render a Grounding Studio element into an original-resolution binary PNG mask (white=255, black=0)."""
    if Image is None or ImageDraw is None:
        raise RuntimeError("Pillow is required to render binary PNG masks")
    mask = Image.new("L", (int(width), int(height)), 0)
    draw = ImageDraw.Draw(mask)
    for shape in element.get("shapes") or []:
        pts_raw = shape.get("points") or []
        if not pts_raw:
            continue
        pts = [(float(p["x"]), float(p["y"])) for p in pts_raw if isinstance(p, dict) and "x" in p and "y" in p]
        if not pts:
            continue
        fill_val = 0 if shape.get("operation") == "subtract" else 255
        kind = shape.get("kind")
        if kind == "polygon" and len(pts) >= 3:
            draw_pixel_polygon(draw, pts, fill_val, (0, 0, width, height))
        elif kind == "point":
            px, py = pts[0]
            r = float(shape.get("radius") or 8.0)
            draw.ellipse((px - r, py - r, px + r, py + r), fill=fill_val)
        elif kind == "line" and len(pts) >= 2:
            r = float(shape.get("radius") or 3.0)
            line_w = max(1, int(round(r * 2)))
            draw.line(pts, fill=fill_val, width=line_w, joint="curve")
            for px, py in pts:
                draw.ellipse((px - r, py - r, px + r, py + r), fill=fill_val)
        elif kind == "stroke":
            r = float(shape.get("radius") or 20.0)
            if len(pts) == 1:
                px, py = pts[0]
                draw.ellipse((px - r, py - r, px + r, py + r), fill=fill_val)
            else:
                draw.line(pts, fill=fill_val, width=max(1, int(round(r * 2))), joint="curve")
                for px, py in pts:
                    draw.ellipse((px - r, py - r, px + r, py + r), fill=fill_val)
    buf = io.BytesIO()
    mask.save(buf, format="PNG")
    return buf.getvalue()


def export_studio_dataset_bundle(
    project_payload: dict[str, Any],
    output_dir: Path,
    *,
    include_masks: bool = True,
    create_zip: bool = True,
) -> dict[str, Any]:
    """Export platform-uploadable RefSeg/RefDet dataset files (annotations.json, masks/, descriptions/, dataset.zip)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    images_in = project_payload.get("images") or []
    ann_images: list[dict[str, Any]] = []
    mask_files: list[tuple[str, bytes]] = []
    desc_files: list[tuple[str, str]] = []
    desc_blocks: list[str] = []

    masks_root = output_dir / "masks"
    desc_root = output_dir / "descriptions"

    for im in images_in:
        im_id = str(im["id"])
        im_name = str(im["name"])
        w, h = int(im["width"]), int(im["height"])
        desc_text = str(im.get("description") or "").strip()
        if desc_text:
            rel_desc = f"descriptions/{im_id}.txt"
            desc_path = output_dir / rel_desc
            desc_path.parent.mkdir(parents=True, exist_ok=True)
            desc_path.write_text(desc_text + "\n", encoding="utf-8")
            desc_files.append((rel_desc, desc_text + "\n"))
            desc_blocks.append(f"# {im_name}\n{desc_text}")

        ann_elements: list[dict[str, Any]] = []
        for el in im.get("elements") or []:
            el_id = str(el["id"])
            entry: dict[str, Any] = {
                "id": el_id,
                "name": el["name"],
                "color": el["color"],
                "shapes": el["shapes"],
            }
            if include_masks:
                rel_mask = f"masks/{im_id}/{el_id}.png"
                png_bytes = render_element_mask_bytes(el, w, h)
                mask_path = output_dir / rel_mask
                mask_path.parent.mkdir(parents=True, exist_ok=True)
                mask_path.write_bytes(png_bytes)
                mask_files.append((rel_mask, png_bytes))
                entry["mask"] = rel_mask
            ann_elements.append(entry)

        im_entry: dict[str, Any] = {
            "id": im_id,
            "file_name": im_name,
            "width": w,
            "height": h,
            "status": im.get("status", "annotating"),
            "description": desc_text,
            "elements": ann_elements,
            "expressions": im.get("expressions") or [],
        }
        if im.get("cost") is not None:
            im_entry["cost"] = im["cost"]
        ann_images.append(im_entry)

    annotations_payload = {
        "version": 1,
        "coordinate_system": "image_pixels",
        "task": "referring_segmentation",
        "images": ann_images,
    }
    annotations_json_str = json.dumps(annotations_payload, ensure_ascii=False, indent=2) + "\n"
    annotations_path = output_dir / "annotations.json"
    annotations_path.write_text(annotations_json_str, encoding="utf-8")

    merged_desc_text = ("\n\n---\n\n".join(desc_blocks) + "\n") if desc_blocks else ""
    if merged_desc_text:
        (output_dir / "descriptions.txt").write_text(merged_desc_text, encoding="utf-8")

    readme_text = (
        "Grounding Studio / Referring Detection & Segmentation Dataset\n\n"
        "project.json: 可在 Grounding Studio 平台直接「导入」或通过 PUT /api/project 上传的完整项目（含嵌入图像）。\n"
        "annotations.json: 图像、元素（支持 polygon / stroke / point / line）、与 10 类 Query 表达（点 / 线 / 文本 / 面级指代 / 拒识）的多对多关联。\n"
        "masks/: 单元素原分辨率二值 PNG mask，白色(255)为前景、黑色(0)为背景。\n"
        "descriptions/: 逐图与汇总的纯文本图像描述。\n"
    )

    zip_path: Path | None = None
    if create_zip:
        raw_name = str(project_payload.get("name") or "grounding-dataset").strip()
        safe_name = re.sub(r'[\\/:*?"<>|\s]+', "-", raw_name).strip("-") or "grounding-dataset"
        zip_path = output_dir / f"{safe_name}-refseg.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("project.json", json.dumps(project_payload, ensure_ascii=False, indent=2) + "\n")
            zf.writestr("annotations.json", annotations_json_str)
            zf.writestr("README.txt", readme_text)
            if merged_desc_text:
                zf.writestr("descriptions.txt", merged_desc_text)
            for rel_d, txt in desc_files:
                zf.writestr(rel_d, txt)
            for rel_m, raw_png in mask_files:
                zf.writestr(rel_m, raw_png)

    return {
        "annotations_json": str(annotations_path),
        "masks_dir": str(masks_root) if include_masks else None,
        "mask_count": len(mask_files),
        "descriptions_dir": str(desc_root) if desc_files else None,
        "dataset_zip": str(zip_path) if zip_path else None,
    }


# ---------------------------------------------------------------------------
# Typed Data Models
# ---------------------------------------------------------------------------

SegmentationToolName = Literal[
    "extract_region",
    "refine_mask",
    "segment_image",
    "doubao_grounding",
    "sam2_box",
    "sam2_point",
    "vlm_polygon",
    "code_exec",
    "bbox_direct",
    "vlm_point",
    "vlm_line",
    "none",
]


class ImageDescription(BaseModel):
    summary: str = ""
    domain: str = "通用图像"
    key_objects: list[str] = Field(default_factory=list)
    fine_grained_parts: list[str] = Field(default_factory=list)
    text_labels: list[str] = Field(default_factory=list)
    spatial_relations: list[str] = Field(default_factory=list)

    def to_plain_text(self, image_name: str = "") -> str:
        lines: list[str] = []
        header = f"【图像描述】{image_name}" if image_name else "【图像描述】"
        lines.append(f"{header}（{self.domain}）")
        if self.summary:
            lines.append(self.summary)
        if self.key_objects:
            lines.append("关键对象：" + "、".join(self.key_objects))
        if self.fine_grained_parts:
            lines.append("内部细粒度部件：" + "、".join(self.fine_grained_parts))
        if self.text_labels:
            lines.append("文本标号：" + "、".join(self.text_labels))
        if self.spatial_relations:
            lines.append("空间与状态关系：\n- " + "\n- ".join(self.spatial_relations))
        return "\n".join(lines).strip()


class PlannedQuery(BaseModel):
    query_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    query_type: QueryTypeKey
    category: str
    query: str = Field(min_length=1, max_length=1000)
    hint: str = ""


class GroundedTarget(BaseModel):
    label: str = ""
    geometry: QueryGeometry
    point: tuple[float, float] | None = None
    points: list[tuple[float, float]] | None = None
    line_kind: LineKind | None = None
    bbox: tuple[float, float, float, float] | None = None
    polygons: list[list[tuple[float, float]]] = Field(default_factory=list)
    polygon_holes: list[list[list[tuple[float, float]]]] = Field(default_factory=list)
    chosen_tool: SegmentationToolName = "bbox_direct"
    executed_tool: SegmentationToolName = "bbox_direct"
    tool_reason: str = ""
    fallback_used: bool = False
    code_snippet: str | None = None
    segmentation_source: str = "bbox_direct"
    sam2_score: float | None = None


class GroundedQuery(BaseModel):
    query_id: str
    query_type: QueryTypeKey
    category: str
    query: str
    targets: list[GroundedTarget] = Field(default_factory=list)


class VerificationIssue(BaseModel):
    query_id: str
    query: str
    severity: Literal["error", "warning"]
    code: str
    message: str


class VerificationReport(BaseModel):
    passed: bool
    total_queries: int
    valid_queries: int
    dropped_queries: int
    warning_count: int
    error_count: int
    vlm_verified: bool = False
    issues: list[VerificationIssue] = Field(default_factory=list)


class AgentToolCallTrace(BaseModel):
    name: str
    args_summary: str
    ok: bool
    result_summary: str
    duration_ms: int
    has_visual_feedback: bool = False


class AgentTurnTrace(BaseModel):
    turn: int
    assistant_note: str = ""
    tool_calls: list[AgentToolCallTrace] = Field(default_factory=list)
    duration_ms: int = 0
    turn_cost: float = 0.0
    cumulative_cost: float = 0.0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0


StageName = Literal[
    "image_input",
    "image_description",
    "query_generation",
    "query_grounding",
    "tool_segmentation",
    "verification",
]


class StageTrace(BaseModel):
    stage: StageName
    label: str
    status: Literal["completed", "skipped", "degraded", "failed"]
    duration_ms: int
    summary: str
    detail: dict[str, Any] = Field(default_factory=dict)


class HarnessConfig(BaseModel):
    query_types: list[QueryTypeKey] | None = None
    extra_instruction: str = ""
    max_queries: int = Field(default=36, ge=1, le=80)
    max_turns: int = Field(default=12, ge=2, le=30)
    max_cost_cny: float = Field(default=1.0, ge=0.01, le=50.0)
    enable_sam2: bool = True
    enable_segment_image: bool = True
    enable_code_exec: bool = True
    enable_vlm_polygon: bool = True
    enable_crop_zoom: bool = True
    enable_image_tools: bool = True
    enable_visual_inspect: bool = True
    sam2_url: str | None = None
    sam2_api_key: str | None = None
    segment_image_url: str | None = None
    fallback_to_bbox: bool = True
    enable_vlm_verify: bool = True
    enable_independent_verify: bool = False
    verifier_model: str | None = None
    isolate_python_sandbox: bool = True
    drop_failed: bool = True
    min_box_area_px: float = 16.0
    color_offset: int = 0
    temperature: float = 0.2
    pricing: PricingConfig | None = None


class HarnessRunResult(BaseModel):
    mode: Literal["agent_loop"] = "agent_loop"
    stop_reason: Literal["finished", "max_turns", "budget_exceeded", "no_tool_calls"] = "finished"
    image: dict[str, Any]
    description: ImageDescription
    description_text: str
    planned_queries: list[PlannedQuery]
    grounded_queries: list[GroundedQuery]
    verification: VerificationReport
    cost: CostSummary
    tool_stats: dict[str, int] = Field(default_factory=dict)
    repair_count: int = 0
    agent_turns: list[AgentTurnTrace] = Field(default_factory=list)
    stages: list[StageTrace] = Field(default_factory=list)
    preview_image: str | None = None
    elements: list[dict[str, Any]]
    expressions: list[dict[str, Any]]

    def to_studio_image_record(self, data_url: str) -> dict[str, Any]:
        return {
            "id": self.image["id"],
            "name": self.image["name"],
            "src": data_url,
            "width": self.image["width"],
            "height": self.image["height"],
            "status": "annotating",
            "description": self.description_text,
            "cost": self.cost.model_dump(),
            "elements": self.elements,
            "expressions": self.expressions,
        }


# ---------------------------------------------------------------------------
# Pluggable Segmentation Model Adapter (SAM2 & others)
# ---------------------------------------------------------------------------


class SegmentationAdapter(Protocol):
    async def segment(
        self,
        image: ImageInput,
        *,
        box: tuple[float, float, float, float] | None = None,
        points: list[dict[str, Any]] | None = None,
    ) -> SegmentationMask | tuple[list[list[tuple[float, float]]], float | None]: ...


def _make_sam2_adapter(endpoint: str, api_key: str) -> SegmentationAdapter:
    return make_sam2_adapter(endpoint, api_key)


# ---------------------------------------------------------------------------
# Tool Definitions (OpenAI Function Calling Schema — Pi-Style Minimal Core)
# ---------------------------------------------------------------------------


def _build_agent_tools(
    *,
    sam2_available: bool,
    enable_code_exec: bool,
    enable_crop_zoom: bool,
    enable_image_tools: bool = True,
    segment_image_available: bool = False,
    sam2_supports_points: bool = True,
) -> list[dict[str, Any]]:
    tools: list[dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "save_description",
                "description": "保存当前图像的结构化描述文本（第 1 步必须调用；需同时盘点宏观主体与物体内部的关键细粒度子部件）。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "domain": {"type": "string", "description": "学科或场景类型"},
                        "summary": {"type": "string", "description": "2-4 句客观画面描述"},
                        "key_objects": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "宏观核心对象清单（如电流表、灯泡L1/L2、开关S1/S2、电池组等）",
                        },
                        "fine_grained_parts": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "物体内部的关键细粒度功能子件清单（如电流表的'-'/0.6/3接线柱、表盘、红色指针、各灯泡/开关的左右接线柱、电池组正负极接线柱、开关刀片、玻璃泡、按钮/拉手/灯芯等）",
                        },
                        "text_labels": {"type": "array", "items": {"type": "string"}},
                        "spatial_relations": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["domain", "summary"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "plan_queries",
                "description": "登记本次要标注的 Query 清单（覆盖多种允许的 Query 形式，严禁使用废弃类别）。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "queries": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "query_id": {"type": "string", "description": "如 q1, q2"},
                                    "query_type": {
                                        "type": "string",
                                        "enum": [s.key for s in QUERY_TYPE_SPECS],
                                    },
                                    "query": {"type": "string"},
                                    "hint": {"type": "string"},
                                },
                                "required": ["query_id", "query_type", "query"],
                            },
                        }
                    },
                    "required": ["queries"],
                },
            },
        },
    ]

    if enable_image_tools:
        tools.extend(image_tool_schemas())
    if enable_crop_zoom:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "crop_zoom",
                    "description": "裁切并放大图像局部区域以看清小文字、局部部件或交点。使用 0-1000 归一化坐标。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "bbox": {
                                "type": "object",
                                "properties": {
                                    "xmin": {"type": "integer"},
                                    "ymin": {"type": "integer"},
                                    "xmax": {"type": "integer"},
                                    "ymax": {"type": "integer"},
                                },
                                "required": ["xmin", "ymin", "xmax", "ymax"],
                            },
                            "reason": {"type": "string"},
                        },
                        "required": ["bbox"],
                    },
                },
            }
        )

    if enable_code_exec:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "run_python",
                    "description": (
                        "通用 Python 视觉与几何代码工作台（自主编写代码处理图像、分析像素、生成视图或合成几何，无需受限于固定裁剪操作）。"
                        "【坐标系注意】image/width/height 与 result 中所有几何坐标均为原图像素坐标 (0..width, 0..height)，切勿直接把 0-1000 归一化坐标写入 result；"
                        "若需把 0-1000 归一化坐标转为像素，请调用 to_px(xn, yn)。"
                        "内置变量：image(当前原图 PIL RGB 对象), width, height, bbox(可选像素tuple), annotations(已写标注只读快照), geometries(已有几何快照), "
                        "Image/ImageDraw/ImageFilter/ImageOps/ImageEnhance/ImageStat/ImageChops, math, statistics, colorsys, json, re（注意：仅保证内置 PIL 与标准库，请勿假设安装 numpy/cv2，优先使用 PIL image.load()/crop()/point() 与 mask_to_polygons()）。"
                        "内置函数：show_image(pil_img, caption)（单次最多 8 张，多图可用 PIL 拼接）可直接回传任意自定义裁图/坐标网格图/增强图/掩码叠加图供你肉眼检查；"
                        "crop_norm(xmin, ymin, xmax, ymax, scale=2.0, grid=True), draw_grid(img, step=100), to_px(xn, yn), to_norm(xp, yp), "
                        "mask_to_polygons(mask_img, threshold=128, min_area=16, simplify_eps=2.0, max_contours=40, max_trace=640) 可从二值掩码提取多边形轮廓；"
                        "以及 ellipse_polygon, rounded_rect_polygon, regular_polygon, arc_points, bezier_curve, line_intersection, bbox_poly。"
                        "输出：可仅调用 print()/show_image() 做探索分析，或给 result 赋单个几何（{'polygon'|'polygons'|'points'|'point'}）或批量几何（{'geometries': {'name1': {...}, 'name2': {...}}}）自动注册 geometry_ref。"
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "code": {"type": "string"},
                            "bbox": {
                                "type": "object",
                                "description": "可选 0-1000 归一化参考框，将自动转为像素 tuple 注入变量 bbox",
                                "properties": {
                                    "xmin": {"type": "integer"},
                                    "ymin": {"type": "integer"},
                                    "xmax": {"type": "integer"},
                                    "ymax": {"type": "integer"},
                                },
                            },
                            "label": {"type": "string"},
                        },
                        "required": ["code"],
                    },
                },
            }
        )

    if sam2_available:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "run_sam2",
                    "description": "调用 SAM2 分割工具提取像素级 Mask（仅对复杂自然物体按需调用），返回 geometry_ref 供 upsert_annotation 引用。坐标为 0-1000 归一化整数。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "bbox": {
                                "type": "object",
                                "properties": {
                                    "xmin": {"type": "integer"},
                                    "ymin": {"type": "integer"},
                                    "xmax": {"type": "integer"},
                                    "ymax": {"type": "integer"},
                                },
                            },
                            "points": {
                                "type": "array",
                                "description": "正负点提示：label=1 正点，label=0 负点",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "x": {"type": "integer"},
                                        "y": {"type": "integer"},
                                        "label": {"type": "integer", "description": "1 表示正点，0 表示负点"},
                                    },
                                    "required": ["x", "y", "label"],
                                },
                            },
                            "label": {"type": "string"},
                        },
                    },
                },
            }
        )

        if not sam2_supports_points:
            fn = tools[-1]["function"]
            fn["description"] = "根据已定位的 bbox 调用 SAM2 提取精确轮廓，返回 geometry_ref 供 upsert_annotation 引用。bbox 为原图 0-1000 归一化整数；仅支持框提示。"
            fn["parameters"]["properties"].pop("points")
            fn["parameters"]["required"] = ["bbox"]
            fn["parameters"]["properties"]["bbox"]["required"] = ["xmin", "ymin", "xmax", "ymax"]

    if segment_image_available:
        tools.append({
            "type": "function",
            "function": {
                "name": "run_segment_image",
                "description": (
                    "调用文本分割服务按目标类别或自然语言描述定位并分割图中所有匹配实例，无需先提供 bbox。"
                    "返回每个实例的 geometry_ref、标签、归一化 bbox 及叠加预览图供肉眼验收："
                    "若掩码轮廓准确贴合，可直接保留该 geometry_ref 写入 upsert_annotation；"
                    "若偏位、漏切、粘连或误含周围文字，请调整 text / mask_threshold / polygon_epsilon 重试，或改用 run_python / vlm_polygon / bbox_direct 精确修正。"
                    "无匹配目标返回空 instances，不能把服务错误当作无目标。"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "description": "目标类别或自然语言描述（1-4096 字符）"},
                        "mask_threshold": {"type": "number", "description": "掩码阈值，范围 (0, 1]，默认 0.5"},
                        "polygon_epsilon": {"type": "number", "description": "多边形简化精度，范围 [0, 10]，默认 1.0"},
                        "max_new_tokens": {"type": "integer", "description": "最大生成 token 数，范围 [1, 8192]，默认 512"},
                    },
                    "required": ["text"],
                },
            },
        })

    tools.extend(
        [
            {
                "type": "function",
                "function": {
                    "name": "upsert_annotation",
                    "description": (
                        "写入或修正某条 Query 的标注结果（重复调用同一 query_id 即覆盖修复）。"
                        "所有坐标为 0-1000 归一化整数（x 水平左到右，y 垂直上到下）。"
                        "【推荐：一物多表批量绑定】同一个元素的多条不同表述（如空间、序数、状态、文本指代、基础类别等）"
                        "可直接用 also_query_ids=['q2','q3','q4'] 在一次调用中全部绑定到同一个图元，或用 reuse_query_id（及可选 target_index）复用已有 Query 的图元，完全避免重复分割。"
                        "几何来源支持 geometry_ref（run_python / run_sam2 / run_segment_image）或直接 bbox / polygon / point / points。"
                        "对于 no_target 拒识类，传 targets=[]。"
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query_id": {"type": "string"},
                            "also_query_ids": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "推荐用于一物多表：将本次 targets 同步绑定到这些同几何类型的已规划 query_id，让同一个图元同时拥有多种表述",
                            },
                            "reuse_query_id": {
                                "type": "string",
                                "description": "可选：直接复用另一条已标注 Query 的全部目标（或配合 target_index 复用其中第 N 个目标），实现一物多表无需重复分割",
                            },
                            "target_index": {
                                "type": "integer",
                                "description": "配合顶层 reuse_query_id 使用，指定复用来源 Query 的第几个目标（0 开始）",
                            },
                            "targets": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "label": {"type": "string"},
                                        "reuse_query_id": {
                                            "type": "string",
                                            "description": "可选：复用另一条已标注 Query 的目标几何（可配 target_index）",
                                        },
                                        "target_index": {
                                            "type": "integer",
                                            "description": "可选：指定复用 reuse_query_id 中的第几个目标（0 开始）",
                                        },
                                        "tool": {
                                            "type": "string",
                                            "enum": [
                                                "bbox_direct",
                                                "vlm_polygon",
                                                "code_exec",
                                                "sam2_box",
                                                "sam2_point",
                                                "segment_image",
                                                "vlm_point",
                                                "vlm_line",
                                                "none",
                                            ],
                                        },
                                        "tool_reason": {"type": "string"},
                                        "geometry_ref": {
                                            "type": "string",
                                            "description": "引用 run_python、run_sam2 或 run_segment_image 返回的 geometry_ref",
                                        },
                                        "bbox": {
                                            "type": "object",
                                            "properties": {
                                                "xmin": {"type": "integer"},
                                                "ymin": {"type": "integer"},
                                                "xmax": {"type": "integer"},
                                                "ymax": {"type": "integer"},
                                            },
                                        },
                                        "polygon": {
                                            "type": "array",
                                            "items": {
                                                "type": "object",
                                                "properties": {
                                                    "x": {"type": "integer"},
                                                    "y": {"type": "integer"},
                                                },
                                                "required": ["x", "y"],
                                            },
                                        },
                                        "point": {
                                            "type": "object",
                                            "properties": {
                                                "x": {"type": "integer"},
                                                "y": {"type": "integer"},
                                            },
                                            "required": ["x", "y"],
                                        },
                                        "line_kind": {
                                            "type": "string",
                                            "enum": ["segment", "line", "path"],
                                        },
                                        "points": {
                                            "type": "array",
                                            "items": {
                                                "type": "object",
                                                "properties": {
                                                    "x": {"type": "integer"},
                                                    "y": {"type": "integer"},
                                                },
                                                "required": ["x", "y"],
                                            },
                                        },
                                    },
                                },
                            },
                        },
                        "required": ["query_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "render_and_verify",
                    "description": "运行规则校验。开启看图复核时，下一轮查看叠加图并修正漏检或边界偏差，改动后重新渲染。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "visual_inspect": {
                                "type": "boolean",
                                "description": "是否渲染叠加图回传视觉自查（默认 true）",
                            }
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "finish",
                    "description": "当你确认描述已保存、所有 Query 已标注且经过 render_and_verify 检查无误后，调用此工具结束任务。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "summary": {"type": "string", "description": "本次标注与自检总结"}
                        },
                        "required": ["summary"],
                    },
                },
            },
        ]
    )
    return tools


def _build_agent_system_prompt(
    active_keys: list[QueryTypeKey],
    cfg: HarnessConfig,
    *,
    sam2_available: bool,
    segment_image_available: bool = False,
    sam2_supports_points: bool = True,
) -> str:
    specs = [QUERY_SPEC_BY_KEY[k] for k in active_keys if k in QUERY_SPEC_BY_KEY]
    spec_lines = [
        f"- `{s.key}`（{s.label}）：{s.description} | 样例：{'、'.join(s.examples)} | 预期：{s.expected_output}"
        for s in specs
    ]
    tool_guidance = [
        "- 规整矩形、文字标签、相框、流程图方框 → 用 `bbox_direct`（在 `upsert_annotation` 中给 `bbox`）",
    ]
    if cfg.enable_vlm_polygon:
        tool_guidance.append(
            "- 不规则物体、软质织物、局部部件 → 用 `vlm_polygon`（直接在 `upsert_annotation` 给出 8–20 个紧贴轮廓的 `polygon` 顶点）"
        )
    if cfg.enable_image_tools:
        tool_guidance.extend([
            "- 小目标、弱对比或交点先 inspect_region 查看局部原图或 contrast/sharpen/edges/binary 增强图，可加 grid_step 辅助对齐。只用原图 0–1000 坐标，增强产生的边缘须对照原图。",
            "- 纯色或明暗可分的部件优先 extract_region，框略留边。用内部 seed 排除邻近同色物。候选有噪点/小缝可 refine_mask。核对青色覆盖与孔洞，触边先排查截断或错选背景。",
            "- 先查看候选预览，再引用返回的 geometry_ref，不猜编号。复杂纹理或工具失败时换用其他定位方法，不能据此判定 no_target。",
        ])
    if cfg.enable_code_exec:
        tool_guidance.append(
            "- 复杂测量、自定义像素处理和批量几何可用 `run_python`，用 `show_image(img, caption)` 回图检查。"
        )
    if sam2_available:
        tool_guidance.append(
            "- 已有准确目标框、需要提取边界 → 可自主选择 `run_sam2`（"
            + ("支持 bbox 或正负点 points" if sam2_supports_points else "仅支持 bbox，不支持点提示")
            + "）获得 geometry_ref；不要求所有目标都调用 SAM2"
        )
    if segment_image_available:
        tool_guidance.append(
            "- **文本分割优先核验工作流 (`run_segment_image`)**：对物体或内部部件需要像素级轮廓时，可调用 `run_segment_image(text=目标描述)`。"
            "每次调用后务必结合回传的叠加预览图自行判断分割质量：**轮廓贴合准确就直接保留对应 `geometry_ref` 写入标注；若偏位、多切、漏切或粘连，则放弃该候选或改用 `run_python` / `vlm_polygon` / 调参重试修正**。"
            "instances=[] 才表示无匹配目标，mask_area=0 仅表示空掩码；工具失败应修正参数、重试或选择其他工具，不可伪装成拒识。"
        )
    if cfg.enable_crop_zoom:
        tool_guidance.append(
            "- 快速裁切放大可用 `crop_zoom`。"
        )

    review_guidance = (
        "调用 render_and_verify(visual_inspect=true)，预留下一轮查看叠加图，严禁同轮 finish。对照原图核查遗漏、错位、内部子件与文字指代，修改后重新渲染并复核。"
        if cfg.enable_visual_inspect and cfg.enable_vlm_verify else "调用 render_and_verify 检查规则错误，修正后确认。"
    )

    rich_target = min(cfg.max_queries, max(16, int(cfg.max_queries * 0.72)))
    return f"""你是一个自主闭环视觉标注 Agent（Referring Detection & Segmentation）。你拥有一组原子工具和完整的 Python 视觉代码工作台，可以在多轮循环中自主规划、编写代码分析与处理图像、调用分割工具、看图自查并修正错误。

# 坐标系
所有工具入参坐标均为 `0`–`1000` 归一化整数：`x` 水平从左到右，`y` 垂直从上到下。`run_python` 代码内使用原图像素坐标（可用 `to_px`/`to_norm` 互转）。

# 允许的 Query 形式（总数上限 {cfg.max_queries} 条；严禁生成废弃的「外观属性」与「功能与常识推理」）
{chr(10).join(spec_lines)}

# 核心原则一：多粒度分层召回（宏观主体 + 物体内部细粒度子件）× 一物多表
- **严禁只停留在宏观整物层级，遗漏物体内部的关键细粒度子元素；也严禁把额度浪费在互不相关的背景杂物上！**
- 正确做法是 **「双层核心元素（宏观整物 + 内部细粒度关键子件）× 高密度多维表述」**：
  1. **L1 宏观核心主体**（约 3–6 个主要器件/实体）：
     - 先覆盖宏观主体的同类集合（`basic_category`）及每个核心主体的 **2–4 条自然多维表述**（`text_ref` / `spatial` / `ordinal` / `state`），避免反复机械堆砌同质长词（例如不要每条都僵硬重复“及其底座”）。
  2. **L2 物体内部细粒度关键子件（必须主动往物体内部下钻，严禁遗漏！）**：
     - 逐一检查每个核心物体**内部或附着的功能性、交互性、连接性、读数性细小元素**：
       - 电路/仪器图：**接线柱**（如电流表的 `-` / `0.6` / `3` 接线柱、灯泡/开关的左右接线柱、电池组正负极接线柱）、表盘/刻度区、指针、刀片/绝缘手柄、灯泡玻璃泡/灯座、滑片等；
       - 实验/机械/图表：灯芯、液面、刻度线、支点/挂钩、轮子、活塞、导管口、图例/局部网格等；
       - UI/自然场景：按钮、旋钮、插口、抽屉拉手、门把手、屏幕区域等。
     - **细粒度子件同样要做到「集合召回 + 一物多表」**：
       - **细粒度同类集合召回**：用 `basic_category` 或 `part` 一次召回全部同类细件（例如 `"图中的所有接线柱"`、`"电流表的接线柱"`、`"开关S₁的接线柱"`）；
       - **重点细粒度单件的多维指代**：对最关键的内部小部件（如电流表中间接线柱、电池组正负极接线柱、灯泡左/右接线柱、开关刀片、表盘），同样围绕**同一细粒度图元**绑定多条不同维度表述！例如电流表中间接线柱可同时拥有：
         - `part`：`"电流表的中间接线柱"`
         - `text_ref`：`"电流表的0.6接线柱"` / `"电流表标有0.6的接线柱"`（标的是接线柱实体本身！）
         - `ordinal`：`"电流表从左数第二个接线柱"`
         - `spatial`：`"电流表表盘正下方的中间接线柱"`
     - 细粒度小目标（如十几像素宽的接线柱）优先用已启用的局部放大、网格或像素工具核对边界，切勿粗估偏位！
  3. **L3 关键几何、文本区域与拒识**：按需补充精确的 `point`（铰接点/交点/端点）、`line`（指针中心线/连线/经纬线）、独立的 `text`（「文本」类别：召回图中关键文字/标号/数值/公式本身，如 `文本"A"`、`电流表的文本"0.6"`、`文本"乙"`）和 1–2 条合理的 `no_target` 拒识样本。
- **目标密度**：总体规划约 **{rich_target}–{cfg.max_queries} 条** Query，兼顾宏观整物与物体内部细粒度子件，让**核心整物与重点细粒度部件都具备多维度共享表述（`expressions` 数量显著大于 `elements` 数量）**。
- **零重复分割绑定**：精标一个元素（无论是宏观主体还是内部细粒度子件）后，直接在 `upsert_annotation` 中传 `also_query_ids=["q2", "q3", "q4"]` 一次性把目标集合完全相同的多条表述绑定到**同一个图元**；从多实例集合中取单个实例时用 `reuse_query_id="q1", target_index=0` 直接复用！

# 核心原则二：严格区分「文本 (`text`)」与「文本指代 (`text_ref`)」
- **`text`（文本，与点 / 线 / 面同级）专门用于召回图中的文字区域本身！**
  - 例如 `文本"A"`、`电流表的文本"0.6"`、`电压表的文本"U"`、`文本"乙"`：归入 `text`（文本）类别，仅框选该文字/符号区域的最小紧致包围盒，严禁包含周围物理器件！
- **`text_ref`（文本指代，属于面级区域指代）标注的是实体或内部子件本身，绝不是文字！**
  - 例如 `"小车A"`、`"开关S₁"`、`"电流表的0.6接线柱"`、`"电池组的正极接线柱"`：其中的 `A`、`S₁`、`0.6`、`+` 只是用来定位具体物体或具体接线柱的标号，**必须分割/框选小车 / 开关 / 接线柱实体本身，严禁只框字母、数字或正负号文字！**
- **`basic_category`（基础类别）只用于物理实体或细粒度子件的通用名称**（如 `"灯泡"`、`"电流表的接线柱"`），不要把文字区域放进 `basic_category` 或 `text_ref`！

# 工具选择原则（由你自主判断，不要千篇一律）
{chr(10).join(tool_guidance)}
- `point` / `line` 直接在 `upsert_annotation` 中给出 `point` 或 `line_kind + points`（或由 `run_python` 精确计算后引用）；
- `no_target`（无目标 / 拒识）传 `targets: []`。

# 高效工作流程
0. 每轮调用工具前，先在正文用 1–2 句简短中文说明你本轮的画面观察与计划调用的工具，便于前端流式展示你的思考与操作进展。
1. 第 1 轮调用 `save_description`，盘点宏观主体与内部细粒度子件，结合 `plan_queries` 规划一物多表的 Query 清单。
2. 按需使用已启用的工具，优先核查易混淆的相似物和细小部件。逐个核对实例数量和边界，再用 `upsert_annotation` 写入，使用 `also_query_ids` / `reuse_query_id` 复用同一目标。
3. 所有 Query 写完后，{review_guidance}
4. 确认无误后调用 `finish` 结束。最多 {cfg.max_turns} 轮，预算上限 ¥{cfg.max_cost_cny:.2f}。"""


# ---------------------------------------------------------------------------
# Pure Geometry & Verification Helpers
# ---------------------------------------------------------------------------


def _polygon_area(points: list[tuple[float, float]]) -> float:
    if len(points) < 3:
        return 0.0
    area = 0.0
    for i, (x1, y1) in enumerate(points):
        x2, y2 = points[(i + 1) % len(points)]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


def _bbox_to_polygon(box: tuple[float, float, float, float]) -> list[tuple[float, float]]:
    x1, y1, x2, y2 = box
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]


class _AgentState:
    def __init__(self, image: ImageInput, active_keys: list[QueryTypeKey]):
        self.image = image
        self.active_keys = set(active_keys)
        self.description: ImageDescription | None = None
        self.planned: dict[str, PlannedQuery] = {}
        self.grounded: dict[str, list[GroundedTarget]] = {}
        self.geometry_store: dict[str, dict[str, Any]] = {}
        self.geom_counter = 0
        self.repair_count = 0
        self.preview_delivered = False
        self.visual_inspected = False
        self.last_preview: str | None = None
        self.finished = False
        self.finish_summary = ""

    def invalidate_review(self) -> None:
        self.last_preview = None
        self.preview_delivered = False
        self.visual_inspected = False
        self.finished = False
        self.finish_summary = ""

    def put_geometry(self, prefix: str, record: dict[str, Any]) -> str:
        self.geom_counter += 1
        ref = f"{prefix}_{self.geom_counter}"
        self.geometry_store[ref] = record
        return ref

    def grounded_list(self) -> list[GroundedQuery]:
        return [
            GroundedQuery(
                query_id=q.query_id,
                query_type=q.query_type,
                category=q.category,
                query=q.query,
                targets=self.grounded.get(q.query_id, []),
            )
            for q in self.planned.values()
        ]


# ---------------------------------------------------------------------------
# Closed-Loop Agent Harness Orchestrator
# ---------------------------------------------------------------------------


class AutoLabelHarness:
    """Pi-style closed-loop multi-turn Agent Harness with tool calling, visual inspection & budget guardrails."""

    def __init__(
        self,
        vlm: RefDetAgent,
        sam2: SegmentationAdapter | None = None,
        segment_image: ImageSegmentationHttpAdapter | None = None,
    ):
        self.vlm = vlm
        self.sam2 = sam2
        self.segment_image = segment_image

    @classmethod
    def from_env(
        cls,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        sam2_url: str | None = None,
        sam2_api_key: str | None = None,
        segment_image_url: str | None = None,
    ) -> AutoLabelHarness:
        load_dotenv_files()
        resolved_base = (base_url or os.getenv("REFDET_BASE_URL", "")).strip()
        if not resolved_base:
            raise ValueError("Missing REFDET_BASE_URL configuration")
        resolved_key = (api_key if api_key is not None else os.getenv("REFDET_API_KEY", "")).strip()
        resolved_model = (model or os.getenv("REFDET_MODEL", "gpt-4o")).strip() or "gpt-4o"
        vlm = RefDetAgent(base_url=resolved_base, api_key=resolved_key, model=resolved_model)

        resolved_sam2, resolved_text = resolve_segmentation_urls(sam2_url, segment_image_url)
        resolved_sam2_key = sam2_api_key if sam2_api_key is not None else segmentation_api_key(resolved_sam2)
        sam2 = _make_sam2_adapter(resolved_sam2, resolved_sam2_key) if resolved_sam2 else None
        segment_image = ImageSegmentationHttpAdapter(resolved_text, segmentation_api_key(resolved_text)) if resolved_text else None
        return cls(vlm=vlm, sam2=sam2, segment_image=segment_image)

    async def arun(
        self,
        image_source: str | Path,
        *,
        width: int | None = None,
        height: int | None = None,
        image_name: str | None = None,
        config: HarnessConfig | None = None,
        on_event: Callable[[dict[str, Any]], Awaitable[None] | None] | None = None,
    ) -> HarnessRunResult:
        async def emit(event: dict[str, Any]) -> None:
            if on_event is None:
                return
            maybe = on_event(event)
            if maybe is not None:
                await maybe

        cfg = config or HarnessConfig()
        pricing = cfg.pricing or resolve_pricing_for_model(self.vlm.model)
        usage_calls: list[TokenUsage] = []
        agent_turns: list[AgentTurnTrace] = []

        # Ingest image
        t_ingest = time.perf_counter()
        image = await ingest_image(
            image_source, width=width, height=height, name=image_name
        )
        ingest_ms = int((time.perf_counter() - t_ingest) * 1000)

        await emit(
            {
                "type": "start",
                "image": {
                    "id": image.image_id,
                    "name": image.name,
                    "width": image.width,
                    "height": image.height,
                },
                "max_turns": cfg.max_turns,
                "max_cost_cny": cfg.max_cost_cny,
                "pricing": pricing.model_dump(),
                "model": self.vlm.model,
            }
        )

        active_keys: list[QueryTypeKey] = (
            [k for k in cfg.query_types if k in QUERY_SPEC_BY_KEY]
            if cfg.query_types
            else [s.key for s in QUERY_TYPE_SPECS]
        )
        if not active_keys:
            active_keys = [s.key for s in QUERY_TYPE_SPECS]

        sam2_adapter: SegmentationAdapter | None = self.sam2
        if cfg.enable_sam2 and cfg.sam2_url:
            sam2_adapter = _make_sam2_adapter(cfg.sam2_url, cfg.sam2_api_key if cfg.sam2_api_key is not None else segmentation_api_key(cfg.sam2_url))
        if not cfg.enable_sam2:
            sam2_adapter = None
        segment_image_adapter = self.segment_image
        if cfg.enable_segment_image and cfg.segment_image_url:
            segment_image_adapter = ImageSegmentationHttpAdapter(cfg.segment_image_url, segmentation_api_key(cfg.segment_image_url))
        if not cfg.enable_segment_image:
            segment_image_adapter = None
        sam2_supports_points = getattr(sam2_adapter, "supports_points", True)

        state = _AgentState(image, active_keys)
        tools = _build_agent_tools(
            sam2_available=sam2_adapter is not None,
            enable_code_exec=cfg.enable_code_exec,
            enable_crop_zoom=cfg.enable_crop_zoom,
            enable_image_tools=cfg.enable_image_tools,
            segment_image_available=segment_image_adapter is not None,
            sam2_supports_points=sam2_supports_points,
        )
        system_prompt = _build_agent_system_prompt(
            active_keys, cfg, sam2_available=sam2_adapter is not None,
            segment_image_available=segment_image_adapter is not None,
            sam2_supports_points=sam2_supports_points,
        )

        init_user_text = (
            f"请对图像 `{image.name}`（{image.width}×{image.height}）执行完整的闭环自动标注："
            "先保存描述与规划 Query，再自主选择合适工具标注每条 Query，调用 render_and_verify 看图自检并修复瑕疵，最后调用 finish。"
        )
        if cfg.extra_instruction.strip():
            init_user_text += f"\n补充要求：{cfg.extra_instruction.strip()}"

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": init_user_text},
                    {"type": "image_url", "image_url": {"url": image.data_url}},
                ],
            },
        ]

        stop_reason: Literal["finished", "max_turns", "budget_exceeded", "no_tool_calls"] = "max_turns"
        nudged = False
        stage_durations: dict[str, int] = {
            "image_input": ingest_ms,
            "image_description": 0,
            "query_generation": 0,
            "query_grounding": 0,
            "tool_segmentation": 0,
            "verification": 0,
        }

        # ----- Pi-Style Core While Loop -----
        for turn_idx in range(1, cfg.max_turns + 1):
            curr_cost = round(sum(u.total_cost for u in usage_calls), 6)
            if curr_cost >= cfg.max_cost_cny:
                stop_reason = "budget_exceeded"
                await emit(
                    {
                        "type": "budget_reached",
                        "turn": turn_idx,
                        "cumulative_cost": curr_cost,
                        "max_cost_cny": cfg.max_cost_cny,
                    }
                )
                break

            await emit(
                {
                    "type": "turn_start",
                    "turn": turn_idx,
                    "max_turns": cfg.max_turns,
                    "cumulative_cost": curr_cost,
                }
            )

            t_turn = time.perf_counter()

            async def _on_model_delta(delta_evt: dict[str, Any], _turn: int = turn_idx) -> None:
                await emit({"type": "assistant_delta", "turn": _turn, **delta_evt})

            assistant_msg, usage = await self.vlm.achat_tools(
                messages,
                tools,
                temperature=cfg.temperature,
                stage=f"Agent 第 {turn_idx} 轮",
                pricing=pricing,
                on_delta=_on_model_delta if on_event is not None else None,
            )
            if state.last_preview is not None:
                state.preview_delivered = True
            usage_calls.append(usage)
            cum_cost = round(sum(u.total_cost for u in usage_calls), 6)

            raw_content = assistant_msg.get("content") or ""
            if isinstance(raw_content, list):
                assistant_note = " ".join(
                    str(p.get("text", "")) for p in raw_content if isinstance(p, dict)
                ).strip()
            else:
                assistant_note = str(raw_content).strip()
            raw_tcs = assistant_msg.get("tool_calls") or []

            await emit(
                {
                    "type": "assistant_response",
                    "turn": turn_idx,
                    "assistant_note": assistant_note[:800],
                    "tool_count": len(raw_tcs),
                    "turn_cost": usage.total_cost,
                    "cumulative_cost": cum_cost,
                    "prompt_tokens": usage.prompt_tokens,
                    "uncached_input_tokens": usage.uncached_input_tokens,
                    "cached_tokens": usage.cached_tokens,
                    "completion_tokens": usage.completion_tokens,
                    "total_tokens": usage.total_tokens,
                }
            )

            # Preserve exact assistant message in conversation history (including Gemini thought_signature / thinking_blocks)
            stored_assistant: dict[str, Any] = {
                "role": "assistant",
                "content": assistant_note,
            }
            if raw_tcs:
                stored_assistant["tool_calls"] = raw_tcs
            for extra_key in ("provider_specific_fields", "reasoning_content", "thinking_blocks"):
                if extra_key in assistant_msg and assistant_msg[extra_key] is not None:
                    stored_assistant[extra_key] = assistant_msg[extra_key]
            messages.append(stored_assistant)

            if not raw_tcs:
                turn_trace = AgentTurnTrace(
                    turn=turn_idx,
                    assistant_note=assistant_note[:240],
                    tool_calls=[],
                    duration_ms=int((time.perf_counter() - t_turn) * 1000),
                    turn_cost=usage.total_cost,
                    cumulative_cost=cum_cost,
                    prompt_tokens=usage.prompt_tokens,
                    cached_tokens=usage.cached_tokens,
                    completion_tokens=usage.completion_tokens,
                )
                agent_turns.append(turn_trace)
                await emit(
                    {
                        "type": "turn_end",
                        "turn": turn_idx,
                        "trace": turn_trace.model_dump(),
                        "planned_count": len(state.planned),
                        "annotated_count": len(state.grounded),
                        "repair_count": state.repair_count,
                    }
                )
                if not nudged and (not state.description or not state.planned or not state.finished):
                    nudged = True
                    messages.append(
                        {
                            "role": "user",
                            "content": "请继续通过工具调用完成剩余步骤（若已完成全部标注与检查，请直接调用 finish 工具结束）。",
                        }
                    )
                    continue
                stop_reason = "no_tool_calls"
                break

            turn_tool_traces: list[AgentToolCallTrace] = []
            visual_attachments: list[tuple[str, str]] = []
            review_attachments: list[tuple[str, str]] = []

            for tc_idx, tc in enumerate(raw_tcs):
                tc_id = str(tc.get("id") or f"call_{uuid.uuid4().hex[:8]}")
                fn = tc.get("function") or {}
                fn_name = str(fn.get("name") or "")
                raw_args = fn.get("arguments") or "{}"
                t_tool = time.perf_counter()
                prev_repair_count = state.repair_count
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    if not isinstance(args, dict):
                        raise ValueError("工具参数应为 JSON 对象")
                except Exception as exc:
                    args = {}
                    args_summary = "(参数解析异常)"
                    await emit(
                        {
                            "type": "tool_start",
                            "turn": turn_idx,
                            "call_index": tc_idx,
                            "call_id": tc_id,
                            "name": fn_name,
                            "args_summary": args_summary,
                        }
                    )
                    tool_out: dict[str, Any] = {"ok": False, "error": f"工具参数 JSON 解析失败：{exc}"}
                    visual_img: tuple[str, str] | None = None
                else:
                    args_summary = _summarize_args(fn_name, args)
                    await emit(
                        {
                            "type": "tool_start",
                            "turn": turn_idx,
                            "call_index": tc_idx,
                            "call_id": tc_id,
                            "name": fn_name,
                            "args_summary": args_summary,
                        }
                    )
                    try:
                        if fn_name == "finish" and tc_idx != len(raw_tcs) - 1:
                            raise ValueError("finish 需放在本轮最后")
                        tool_out, visual_img = await self._dispatch_tool(
                            fn_name, args, state, sam2_adapter, cfg, segment_image_adapter
                        )
                    except (ValueError, TypeError, KeyError, OverflowError) as exc:
                        tool_out, visual_img = {"ok": False, "error": f"请修正工具参数：{exc}"}, None
                tool_ms = int((time.perf_counter() - t_tool) * 1000)

                if fn_name == "save_description":
                    stage_durations["image_description"] += tool_ms
                elif fn_name == "plan_queries":
                    stage_durations["query_generation"] += tool_ms
                elif fn_name in ("upsert_annotation", "crop_zoom", "inspect_region"):
                    stage_durations["query_grounding"] += tool_ms
                elif fn_name in ("run_sam2", "run_segment_image", "run_python", "extract_region", "refine_mask"):
                    stage_durations["tool_segmentation"] += tool_ms
                elif fn_name in ("render_and_verify", "finish"):
                    stage_durations["verification"] += tool_ms

                visual_list: list[tuple[str, str]] = []
                if isinstance(visual_img, tuple):
                    visual_list = [visual_img]
                elif isinstance(visual_img, list):
                    visual_list = [v for v in visual_img if isinstance(v, tuple) and len(v) == 2]

                ok = bool(tool_out.get("ok", True))
                result_summary = str(tool_out.get("summary") or tool_out.get("error") or ("ok" if ok else "failed"))[:180]
                turn_tool_traces.append(
                    AgentToolCallTrace(
                        name=fn_name,
                        args_summary=args_summary,
                        ok=ok,
                        result_summary=result_summary,
                        duration_ms=tool_ms,
                        has_visual_feedback=bool(visual_list),
                    )
                )
                tool_end_event: dict[str, Any] = {
                    "type": "tool_end",
                    "turn": turn_idx,
                    "call_index": tc_idx,
                    "call_id": tc_id,
                    "name": fn_name,
                    "args_summary": args_summary,
                    "ok": ok,
                    "result_summary": result_summary,
                    "duration_ms": tool_ms,
                    "has_visual_feedback": bool(visual_list),
                    "planned_count": len(state.planned),
                    "annotated_count": len(state.grounded),
                    "repair_count": state.repair_count,
                }
                if fn_name == "save_description" and state.description is not None:
                    tool_end_event["description_text"] = state.description.to_plain_text(image.name)
                    tool_end_event["domain"] = state.description.domain
                if fn_name == "plan_queries" and state.planned:
                    tool_end_event["planned_queries"] = [
                        {
                            "query_id": q.query_id,
                            "query_type": q.query_type,
                            "category": q.category,
                            "query": q.query,
                        }
                        for q in state.planned.values()
                    ]
                if fn_name == "upsert_annotation" and ok:
                    primary_qid = str(args.get("query_id") or "").strip()
                    bound_qids = tool_out.get("bound_query_ids")
                    tool_end_event["query_id"] = primary_qid
                    if isinstance(bound_qids, list) and bound_qids:
                        tool_end_event["annotated_query_ids"] = bound_qids
                    tool_end_event["is_repair"] = state.repair_count > prev_repair_count
                if visual_list:
                    tool_end_event["visual_preview"] = visual_list[-1][1]
                await emit(tool_end_event)

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "content": json.dumps(tool_out, ensure_ascii=False),
                    }
                )
                for vis_item in visual_list:
                    if fn_name == "render_and_verify":
                        review_attachments.append(vis_item)
                    elif len(visual_attachments) < 8:
                        visual_attachments.append(vis_item)

            # Deliver cropped zoom or rendered overlay preview (+ optional layered view) as multimodal user observation
            if review_attachments and any(item[1] == state.last_preview for item in review_attachments):
                keep_cap = max(0, 8 - len(review_attachments))
                visual_attachments = [*review_attachments, *visual_attachments[:keep_cap]]
            if visual_attachments:
                obs_content: list[dict[str, Any]] = []
                for caption_txt, data_url in visual_attachments:
                    obs_content.append({"type": "text", "text": caption_txt})
                    obs_content.append({"type": "image_url", "image_url": {"url": data_url}})
                messages.append({"role": "user", "content": obs_content})

            turn_trace = AgentTurnTrace(
                turn=turn_idx,
                assistant_note=assistant_note[:240],
                tool_calls=turn_tool_traces,
                duration_ms=int((time.perf_counter() - t_turn) * 1000),
                turn_cost=usage.total_cost,
                cumulative_cost=cum_cost,
                prompt_tokens=usage.prompt_tokens,
                cached_tokens=usage.cached_tokens,
                completion_tokens=usage.completion_tokens,
            )
            agent_turns.append(turn_trace)
            await emit(
                {
                    "type": "turn_end",
                    "turn": turn_idx,
                    "trace": turn_trace.model_dump(),
                    "planned_count": len(state.planned),
                    "annotated_count": len(state.grounded),
                    "repair_count": state.repair_count,
                }
            )

            if state.finished:
                stop_reason = "finished"
                break

        # Final deterministic verification & cleanup
        final_grounded, report = self._verify_deterministic(state, cfg)
        if state.last_preview is None and final_grounded and cfg.enable_visual_inspect:
            state.last_preview = _render_overlay_preview(image, final_grounded)

        # Optional independent Judge VLM verification pass (cross-model or decoupled judge)
        if (
            cfg.enable_independent_verify
            and final_grounded
            and state.last_preview is not None
            and round(sum(u.total_cost for u in usage_calls), 6) < cfg.max_cost_cny
        ):
            judge_model = (cfg.verifier_model or os.getenv("REFDET_VERIFIER_MODEL", "") or self.vlm.model).strip()
            judge_agent = (
                RefDetAgent(
                    base_url=self.vlm.base_url,
                    api_key=self.vlm.api_key,
                    model=judge_model,
                    timeout=self.vlm.timeout,
                )
                if judge_model != self.vlm.model
                else self.vlm
            )
            judge_pricing = resolve_pricing_for_model(judge_agent.model)
            legend_lines = "\n".join(
                f"- {g.query_id} [{g.query_type}/{g.category}]: {g.query} -> {len(g.targets)} 目标"
                for g in final_grounded
            )
            judge_sys = (
                "你是独立的多模态指代标注质检裁判（Independent Visual Verifier）。"
                "对照干净原图与带防遮挡编号的叠加标注图，严格排查：偏框/漏标、part 误框整体、"
                "text 与 text_ref 混淆、spatial/ordinal 方位序数错误、no_target 误拒识。"
                "仅输出合法 JSON：{\"passed\": bool, \"issues\": [{\"query_id\": \"q1\", \"severity\": \"warning\"|\"error\", \"code\": \"VLM_JUDGE_MISMATCH\", \"message\": \"具体问题描述\"}]}"
            )
            judge_user = (
                f"请严格独立复核以下 {len(final_grounded)} 条标注（图1=叠加标注图，图2=干净原图）：\n{legend_lines}"
            )
            try:
                content_j: list[dict[str, Any]] = [
                    {"type": "text", "text": judge_user},
                    {"type": "image_url", "image_url": {"url": state.last_preview}},
                    {"type": "image_url", "image_url": {"url": image.data_url}},
                ]
                layered_j = _render_layered_verification_sheet(image, final_grounded)
                if layered_j:
                    content_j.append({"type": "image_url", "image_url": {"url": layered_j}})
                async with httpx.AsyncClient(timeout=judge_agent.timeout) as j_client:
                    j_resp = await j_client.post(
                        judge_agent._endpoint(),
                        json={
                            "model": judge_agent.model,
                            "temperature": 0.05,
                            "messages": [
                                {"role": "system", "content": judge_sys},
                                {"role": "user", "content": content_j},
                            ],
                        },
                        headers=judge_agent._headers(),
                    )
                    judge_agent._raise_for_status(j_resp)
                    j_body = j_resp.json()
                    j_raw = judge_agent._extract_message_content(j_body)
                from refdet import _extract_json_payload as _parse_j, compute_token_usage as _calc_u

                usage_calls.append(
                    _calc_u(
                        j_body.get("usage"),
                        judge_pricing,
                        stage="独立视觉裁判复核",
                        model=str(j_body.get("model") or judge_agent.model),
                    )
                )
                j_data = _parse_j(j_raw)
                query_by_id = {g.query_id: g.query for g in final_grounded}
                for ji in j_data.get("issues") or []:
                    if not isinstance(ji, dict):
                        continue
                    jqid = str(ji.get("query_id") or "global")
                    jsev = "error" if ji.get("severity") == "error" else "warning"
                    report.issues.append(
                        VerificationIssue(
                            query_id=jqid,
                            query=query_by_id.get(jqid, jqid),
                            severity=jsev,
                            code=str(ji.get("code") or "VLM_JUDGE_ISSUE"),
                            message=f"[独立裁判] {str(ji.get('message') or '').strip()}",
                        )
                    )
                report.error_count = sum(1 for i in report.issues if i.severity == "error")
                report.warning_count = sum(1 for i in report.issues if i.severity == "warning")
                report.passed = report.error_count == 0
                report.vlm_verified = True
                state.visual_inspected = True
            except Exception as exc:
                report.issues.append(
                    VerificationIssue(
                        query_id="global",
                        query="独立视觉裁判复核",
                        severity="warning",
                        code="INDEPENDENT_VERIFY_FAILED",
                        message=f"独立视觉复核调用失败（已保留规则校验结果）：{exc}",
                    )
                )
                report.warning_count = sum(1 for i in report.issues if i.severity == "warning")

        description = state.description or ImageDescription(summary=f"图像 {image.name}")
        description_text = description.to_plain_text(image.name)
        cost_summary = aggregate_cost_summary(usage_calls, pricing)

        tool_stats: dict[str, int] = {}
        for g in final_grounded:
            for t in g.targets:
                tool_stats[t.executed_tool] = tool_stats.get(t.executed_tool, 0) + 1

        elements, expressions = self._to_studio_payload(final_grounded, cfg.color_offset)

        total_model_ms = sum(t.duration_ms for t in agent_turns)
        stages = [
            StageTrace(
                stage="image_input",
                label="图片输入",
                status="completed",
                duration_ms=stage_durations["image_input"],
                summary=f"{image.name} ({image.width} × {image.height})",
            ),
            StageTrace(
                stage="image_description",
                label="图片描述",
                status="completed" if state.description else "degraded",
                duration_ms=stage_durations["image_description"],
                summary=(
                    f"[{description.domain}] 识别 {len(description.key_objects)} 个对象、{len(description.text_labels)} 个标号"
                    if state.description
                    else "Agent 未显式写入描述，使用默认摘要"
                ),
            ),
            StageTrace(
                stage="query_generation",
                label="给出所有 Query",
                status="completed" if state.planned else "degraded",
                duration_ms=stage_durations["query_generation"],
                summary=f"规划 {len(state.planned)} 条 Query（覆盖 {len({q.query_type for q in state.planned.values()})} 种形式）",
            ),
            StageTrace(
                stage="query_grounding",
                label="Agent 多轮定位与修正",
                status="completed",
                duration_ms=total_model_ms,
                summary=f"共迭代 {len(agent_turns)} 轮（修正 {state.repair_count} 次，停止原因：{stop_reason}）",
            ),
            StageTrace(
                stage="tool_segmentation",
                label="多工具分割执行",
                status="completed",
                duration_ms=stage_durations["tool_segmentation"],
                summary=(
                    " · ".join(f"{k}:{v}" for k, v in sorted(tool_stats.items()))
                    if tool_stats
                    else "无区域/几何目标"
                ),
                detail={"executed_tools": tool_stats},
            ),
            StageTrace(
                stage="verification",
                label="闭环自检与校验",
                status="completed" if state.finished and report.error_count == 0 else "degraded",
                duration_ms=stage_durations["verification"],
                summary=f"通过 {report.valid_queries}/{report.total_queries} 条"
                + (" · 已看图自查" if state.visual_inspected else " · 未确认完成" if not state.finished else "")
                + (f" · 剔除 {report.dropped_queries}" if report.dropped_queries else ""),
                detail={
                    "valid": report.valid_queries,
                    "warnings": report.warning_count,
                    "errors": report.error_count,
                    "visual_inspected": state.visual_inspected,
                },
            ),
        ]

        final_result = HarnessRunResult(
            mode="agent_loop",
            stop_reason=stop_reason,
            image={
                "id": image.image_id,
                "name": image.name,
                "width": image.width,
                "height": image.height,
            },
            description=description,
            description_text=description_text,
            planned_queries=list(state.planned.values()),
            grounded_queries=final_grounded,
            verification=report,
            cost=cost_summary,
            tool_stats=tool_stats,
            repair_count=state.repair_count,
            agent_turns=agent_turns,
            stages=stages,
            preview_image=state.last_preview,
            elements=elements,
            expressions=expressions,
        )
        await emit({"type": "result", "result": final_result.model_dump()})
        return final_result

    def run(
        self,
        image_source: str | Path,
        *,
        width: int | None = None,
        height: int | None = None,
        image_name: str | None = None,
        config: HarnessConfig | None = None,
    ) -> HarnessRunResult:
        return asyncio.run(
            self.arun(
                image_source,
                width=width,
                height=height,
                image_name=image_name,
                config=config,
            )
        )

    # ----- Tool Dispatcher -----

    async def _dispatch_tool(
        self,
        name: str,
        args: dict[str, Any],
        state: _AgentState,
        sam2: SegmentationAdapter | None,
        cfg: HarnessConfig,
        segment_image: ImageSegmentationHttpAdapter | None = None,
    ) -> tuple[dict[str, Any], tuple[str, str] | None]:
        image = state.image

        def norm_box_to_px(raw_box: Any) -> tuple[float, float, float, float] | None:
            if isinstance(raw_box, dict) and all(k in raw_box for k in ("xmin", "ymin", "xmax", "ymax")):
                x1 = max(0.0, min(1000.0, float(raw_box["xmin"]))) / 1000.0 * image.width
                y1 = max(0.0, min(1000.0, float(raw_box["ymin"]))) / 1000.0 * image.height
                x2 = max(0.0, min(1000.0, float(raw_box["xmax"]))) / 1000.0 * image.width
                y2 = max(0.0, min(1000.0, float(raw_box["ymax"]))) / 1000.0 * image.height
                lx, rx = min(x1, x2), max(x1, x2)
                ty, by = min(y1, y2), max(y1, y2)
                if rx > lx and by > ty:
                    return (round(lx, 1), round(ty, 1), round(rx, 1), round(by, 1))
            return None

        if name == "save_description":
            desc = ImageDescription(
                domain=str(args.get("domain") or "通用图像").strip(),
                summary=str(args.get("summary") or "").strip(),
                key_objects=[str(x).strip() for x in args.get("key_objects", []) if str(x).strip()],
                fine_grained_parts=[str(x).strip() for x in args.get("fine_grained_parts", []) if str(x).strip()],
                text_labels=[str(x).strip() for x in args.get("text_labels", []) if str(x).strip()],
                spatial_relations=[str(x).strip() for x in args.get("spatial_relations", []) if str(x).strip()],
            )
            state.invalidate_review()
            state.description = desc
            return (
                {
                    "ok": True,
                    "summary": f"已保存描述 [{desc.domain}]，{len(desc.key_objects)} 个对象、{len(desc.fine_grained_parts)} 个细粒度部件、{len(desc.text_labels)} 个标号",
                },
                None,
            )

        if name == "plan_queries":
            raw_list = args.get("queries")
            if not isinstance(raw_list, list) or not raw_list:
                return {"ok": False, "error": "queries 必须是非空数组"}, None
            accepted: list[str] = []
            rejected: list[str] = []
            for idx, entry in enumerate(raw_list, start=1):
                if not isinstance(entry, dict):
                    continue
                raw_type = str(entry.get("query_type") or entry.get("category") or "")
                spec = normalize_query_type(raw_type)
                text = str(entry.get("query") or "").strip()
                if spec is None or spec.key not in state.active_keys:
                    rejected.append(f"{raw_type}:{text}（不支持或已废弃类别）")
                    continue
                if not text:
                    continue
                qid = str(entry.get("query_id") or f"q{len(state.planned) + idx}").strip()
                if len(state.planned) >= cfg.max_queries and qid not in state.planned:
                    break
                planned = PlannedQuery(
                    query_id=qid,
                    query_type=spec.key,
                    category=spec.label,
                    query=text,
                    hint=str(entry.get("hint") or "").strip(),
                )
                if state.planned.get(qid) != planned:
                    state.invalidate_review()
                    state.grounded.pop(qid, None)
                    state.planned[qid] = planned
                accepted.append(f"{qid}({spec.label})")
            return (
                {
                    "ok": True,
                    "accepted": accepted,
                    "rejected": rejected,
                    "summary": f"已登记 {len(accepted)} 条 Query" + (f"，忽略 {len(rejected)} 条非法类" if rejected else ""),
                },
                None,
            )

        if name in ("inspect_region", "extract_region", "refine_mask"):
            if not cfg.enable_image_tools:
                return {"ok": False, "error": "图片处理工具已关闭"}, None
            record = state.geometry_store.get(str(args.get("geometry_ref", "")))
            try:
                details, candidate, preview = await asyncio.to_thread(_region_candidate, image, name, args, record)
            except (ValueError, TypeError, OSError, OverflowError) as exc:
                return {"ok": False, "error": f"图像处理失败：{exc}"}, None
            summary = f"{details['mode']} · 原图归一化范围 {details['roi_norm']}"
            if candidate is not None:
                ref = state.put_geometry("mask", candidate)
                details["geometry_ref"] = ref
                summary = f"{ref} 青色候选 · {details['mask_area']}px² · {summary}"
                if details["touches_edge"]:
                    summary += " · 触边，请检查截断或误选背景"
            return {"ok": True, **details, "summary": summary}, (summary, preview)

        if name == "crop_zoom":
            if not cfg.enable_crop_zoom:
                return {"ok": False, "error": "crop_zoom 已禁用"}, None
            b = args.get("bbox")
            if not isinstance(b, dict) or not all(k in b for k in ("xmin", "ymin", "xmax", "ymax")):
                return {"ok": False, "error": "bbox 需包含 xmin, ymin, xmax, ymax"}, None
            y1 = max(0, min(1000, int(round(float(b["ymin"])))))
            x1 = max(0, min(1000, int(round(float(b["xmin"])))))
            y2 = max(0, min(1000, int(round(float(b["ymax"])))))
            x2 = max(0, min(1000, int(round(float(b["xmax"])))))
            crop_url, bounds = _crop_zoom_image(image, (min(y1, y2), min(x1, x2), max(y1, y2), max(x1, x2)))
            if crop_url is None:
                return {"ok": False, "error": "当前图像无法执行裁切放大"}, None
            note = (
                f"[crop_zoom 放大图] 对应原图归一化区域 xmin={bounds['xmin']}..{bounds['xmax']}, "
                f"ymin={bounds['ymin']}..{bounds['ymax']}（原因：{args.get('reason', '局部细看')}）。"
                "注意：后续调用 upsert_annotation 时仍需提交原图 0-1000 归一化坐标。"
            )
            return (
                {
                    "ok": True,
                    "crop_bounds": bounds,
                    "summary": f"已裁切放大 [{bounds['xmin']},{bounds['ymin']},{bounds['xmax']},{bounds['ymax']}]",
                },
                (note, crop_url),
            )

        if name == "run_python":
            if not cfg.enable_code_exec:
                return {"ok": False, "error": "run_python 已禁用"}, None
            code = str(args.get("code") or "").strip()
            if not code:
                return {"ok": False, "error": "code 不能为空"}, None
            px_box = norm_box_to_px(args.get("bbox"))
            pil_img = None
            if Image is not None:
                raw_bytes = image.decode_bytes()
                if raw_bytes:
                    try:
                        pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                    except Exception:
                        pil_img = None
            ann_snapshot = {
                qid: {
                    "query": q.query,
                    "category": q.category,
                    "query_type": q.query_type,
                    "targets": [
                        {
                            "label": t.label,
                            "geometry": t.geometry,
                            "bbox": t.bbox,
                            "point": t.point,
                            "points": t.points,
                            "polygons": t.polygons,
                        }
                        for t in state.grounded.get(qid, [])
                    ],
                }
                for qid, q in state.planned.items()
            }
            geom_snapshot = {
                ref_k: {
                    k: v
                    for k, v in rec.items()
                    if k in ("tool", "bbox", "point", "points", "line_kind", "polygons")
                }
                for ref_k, rec in state.geometry_store.items()
            }
            try:
                if cfg.isolate_python_sandbox:
                    exec_out = await arun_vision_python_isolated(
                        code,
                        width=image.width,
                        height=image.height,
                        bbox=px_box,
                        pil_image=pil_img,
                        annotations=ann_snapshot,
                        geometries=geom_snapshot,
                        require_geometry=False,
                    )
                else:
                    exec_out = execute_vision_python(
                        code,
                        width=image.width,
                        height=image.height,
                        bbox=px_box,
                        pil_image=pil_img,
                        annotations=ann_snapshot,
                        geometries=geom_snapshot,
                        require_geometry=False,
                    )
            except Exception as exc:
                return (
                    {
                        "ok": False,
                        "error": f"Python 代码执行失败：{exc}。请修正代码后重试，或改用其他标注方式。",
                    },
                    None,
                )

            def _geom_norm_bbox(g_dict: dict[str, Any]) -> dict[str, int] | None:
                pts_all: list[tuple[float, float]] = []
                if "point" in g_dict and g_dict["point"] is not None:
                    pts_all.append(tuple(g_dict["point"]))
                if "points" in g_dict and g_dict["points"]:
                    pts_all.extend(tuple(p) for p in g_dict["points"])
                if "polygons" in g_dict and g_dict["polygons"]:
                    for poly in g_dict["polygons"]:
                        pts_all.extend(tuple(p) for p in poly)
                if not pts_all:
                    return None
                xs = [p[0] for p in pts_all]
                ys = [p[1] for p in pts_all]
                return {
                    "xmin": round(min(xs) / image.width * 1000),
                    "ymin": round(min(ys) / image.height * 1000),
                    "xmax": round(max(xs) / image.width * 1000),
                    "ymax": round(max(ys) / image.height * 1000),
                }

            payload_out: dict[str, Any] = {"ok": True}
            summary_parts: list[str] = []

            single_geom = exec_out.get("geometry")
            if isinstance(single_geom, dict) and single_geom:
                ref = state.put_geometry(
                    "geom",
                    {
                        "tool": "code_exec",
                        "code": code,
                        "bbox": px_box,
                        **single_geom,
                    },
                )
                payload_out["geometry_ref"] = ref
                nb = _geom_norm_bbox(single_geom)
                if nb is not None:
                    payload_out["bbox_norm"] = nb
                summary_parts.append(f"geometry_ref={ref}")
                if "polygons" in single_geom:
                    verts = sum(len(p) for p in single_geom["polygons"])
                    summary_parts.append(f"{len(single_geom['polygons'])} polygon ({verts} 顶点)")
                if "points" in single_geom:
                    summary_parts.append(f"line ({len(single_geom['points'])} 点)")
                if "point" in single_geom:
                    summary_parts.append(f"point {single_geom['point']}")

            batch_geoms = exec_out.get("geometries") or {}
            if batch_geoms:
                refs_map: dict[str, str] = {}
                bboxes_norm: dict[str, dict[str, int]] = {}
                for g_name, g_val in batch_geoms.items():
                    refs_map[g_name] = state.put_geometry(
                        "geom",
                        {
                            "tool": "code_exec",
                            "code": code,
                            "bbox": px_box,
                            **g_val,
                        },
                    )
                    nb = _geom_norm_bbox(g_val)
                    if nb is not None:
                        bboxes_norm[g_name] = nb
                payload_out["geometry_refs"] = refs_map
                if bboxes_norm:
                    payload_out["geometry_bboxes_norm"] = bboxes_norm
                summary_parts.append(f"批量注册 {len(refs_map)} 个几何 ({', '.join(f'{k}={v}' for k, v in list(refs_map.items())[:4])})")

            stdout_text = exec_out.get("stdout") or ""
            if stdout_text:
                payload_out["stdout"] = stdout_text
                summary_parts.append(f"stdout({len(stdout_text)}字)")

            visuals: list[tuple[str, str]] = exec_out.get("visuals") or []
            if visuals:
                payload_out["visual_count"] = len(visuals)
                summary_parts.append(f"回传 {len(visuals)} 张视觉图")

            payload_out["summary"] = "Python 执行成功：" + ("，".join(summary_parts) if summary_parts else "ok")
            visual_ret: Any = visuals[0] if len(visuals) == 1 else (visuals if visuals else None)
            return payload_out, visual_ret

        if name == "run_segment_image":
            if not cfg.enable_segment_image or segment_image is None:
                return {"ok": False, "error": "文本分割未配置或已禁用，请选择其他标注工具"}, None
            prompt_text = str(args.get("text") or "")
            try:
                masks = await segment_image.segment(
                    image, text=prompt_text,
                    mask_threshold=args.get("mask_threshold", 0.5),
                    polygon_epsilon=args.get("polygon_epsilon", 1.0),
                    max_new_tokens=args.get("max_new_tokens", 512),
                )
            except Exception as exc:
                return {"ok": False, "error": f"文本分割调用失败：{exc}。请修正参数、稍后重试或选择其他工具；服务错误不表示无目标。"}, None
            instances = []
            refs: list[str | None] = []
            for idx, mask in enumerate(masks):
                entry: dict[str, Any] = {
                    "instance_index": idx,
                    "label": mask.label,
                    "mask_area": mask.mask_area,
                    "polygon_count": len(mask.polygons),
                    "hole_count": sum(len(h) for h in mask.polygon_holes),
                }
                if mask.bbox is not None:
                    x1, y1, x2, y2 = mask.bbox
                    entry["bbox"] = {"xmin": round(x1 / image.width * 1000), "ymin": round(y1 / image.height * 1000),
                                     "xmax": round(x2 / image.width * 1000), "ymax": round(y2 / image.height * 1000)}
                ref: str | None = None
                if mask.polygons:
                    ref = state.put_geometry("seg", {
                        "tool": "segment_image", "bbox": mask.bbox, "polygons": mask.polygons,
                        "polygon_holes": mask.polygon_holes,
                    })
                    entry["geometry_ref"] = ref
                refs.append(ref)
                instances.append(entry)
            visual_preview = _render_segmentation_preview(image, masks, refs, prompt_text)
            valid_count = sum("geometry_ref" in i for i in instances)
            summary = (
                f"文本分割返回 {len(instances)} 个实例、{valid_count} 个有效掩码"
                + ("（已生成叠加预览图：效果准确直接保留 geometry_ref，不好请调参重试或用 run_python / vlm_polygon 修改）" if visual_preview else "")
                if instances
                else "文本分割成功：无匹配目标（instances=[]）"
            )
            return {
                "ok": True,
                "coordinate_system": "normalized_0_1000",
                "instances": instances,
                "has_visual_preview": visual_preview is not None,
                "summary": summary,
            }, visual_preview

        if name == "run_sam2":
            if sam2 is None:
                return {"ok": False, "error": "SAM2 未配置，请改用 vlm_polygon / run_python / bbox_direct"}, None
            if not getattr(sam2, "supports_points", True) and args.get("points"):
                return {"ok": False, "error": "当前 SAM2 接口仅支持 bbox，请移除 points 并提供 bbox"}, None
            if not getattr(sam2, "supports_points", True):
                raw_box = args.get("bbox")
                try:
                    values = [raw_box[k] for k in ("xmin", "ymin", "xmax", "ymax")]
                    valid = all(not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v) for v in values)
                    valid = valid and 0 <= values[0] < values[2] <= 1000 and 0 <= values[1] < values[3] <= 1000
                except (TypeError, KeyError):
                    valid = False
                if not valid:
                    return {"ok": False, "error": "SAM2 bbox 必须满足 0 ≤ xmin < xmax ≤ 1000、0 ≤ ymin < ymax ≤ 1000；不会自动裁剪或交换坐标"}, None
            px_box = norm_box_to_px(args.get("bbox"))
            px_pts: list[dict[str, Any]] = []
            if isinstance(args.get("points"), list):
                for sp in args["points"]:
                    if isinstance(sp, dict) and "x" in sp and "y" in sp:
                        px_pts.append(
                            {
                                "x": round(max(0.0, min(1000.0, float(sp["x"]))) / 1000.0 * image.width, 1),
                                "y": round(max(0.0, min(1000.0, float(sp["y"]))) / 1000.0 * image.height, 1),
                                "label": 0 if sp.get("label") == 0 else 1,
                            }
                        )
            if px_box is None and not px_pts:
                return {"ok": False, "error": "请至少提供 bbox 或 points 提示"}, None
            try:
                result = await sam2.segment(
                    image, box=px_box, points=px_pts or None
                )
                if isinstance(result, SegmentationMask):
                    polys, score, holes = result.polygons, result.score, result.polygon_holes
                else:
                    polys, score = result
                    holes = []
            except Exception as exc:
                return (
                    {
                        "ok": False,
                        "error": f"SAM2 调用失败：{exc}。可调整提示重试，或选择文本分割、vlm_polygon / run_python / bbox_direct。",
                    },
                    None,
                )
            if not polys:
                return {"ok": False, "error": "SAM2 返回空掩码（mask_area=0），请调整 bbox 或选择其他工具"}, None
            used_tool: SegmentationToolName = "sam2_point" if px_pts and px_box is None else "sam2_box"
            horizontal, vertical = zip(*(point for ring in polys for point in ring))
            tight_box = (min(horizontal), min(vertical), max(horizontal), max(vertical))
            area = sum(_polygon_area(ring) for ring in polys) - sum(_polygon_area(ring) for group in holes for ring in group)
            candidate = SegmentationMask(polygons=polys, polygon_holes=holes, bbox=tight_box,
                                         mask_area=max(0, round(area)), score=score, label=str(args.get("label") or "SAM2"))
            ref = state.put_geometry(
                "sam",
                {
                    "tool": used_tool,
                    "bbox": tight_box,
                    "polygons": polys,
                    "polygon_holes": holes,
                    "sam2_score": score,
                },
            )
            verts = sum(len(p) for p in polys)
            return (
                {
                    "ok": True,
                    "geometry_ref": ref,
                    "polygon_count": len(polys),
                    "vertex_count": verts,
                    "bbox_px": tight_box,
                    "score": score,
                    "summary": f"SAM2 成功 ({ref}, {verts} 顶点" + (f", score={score:.2f}" if score is not None else "") + ")",
                },
                _render_segmentation_preview(image, [candidate], [ref], candidate.label),
            )

        if name == "upsert_annotation":
            qid = str(args.get("query_id") or "").strip()
            q = state.planned.get(qid)
            if q is None:
                return {
                    "ok": False,
                    "error": f"未知 query_id={qid}，请先在 plan_queries 中登记。",
                }, None
            spec = QUERY_SPEC_BY_KEY[q.query_type]
            raw_also = args.get("also_query_ids")
            extra_qids: list[str] = []
            if raw_also is not None:
                if not isinstance(raw_also, list):
                    return {"ok": False, "error": "also_query_ids 必须是 query_id 字符串数组"}, None
                for item in raw_also:
                    eqid = str(item or "").strip()
                    if not eqid or eqid == qid or eqid in extra_qids:
                        continue
                    eq = state.planned.get(eqid)
                    if eq is None:
                        return {"ok": False, "error": f"also_query_ids 中存在未规划的 query_id={eqid}"}, None
                    if QUERY_SPEC_BY_KEY[eq.query_type].geometry != spec.geometry:
                        return {
                            "ok": False,
                            "error": f"also_query_ids 中的 {eqid}({eq.category}) 与 {qid}({q.category}) 几何类型不一致",
                        }, None
                    extra_qids.append(eqid)

            top_reuse_qid = str(args.get("reuse_query_id") or "").strip()
            raw_targets = args.get("targets")

            all_qids = [qid, *extra_qids]
            replacing = any(target_qid in state.grounded for target_qid in all_qids)

            if spec.geometry == "none":
                if raw_targets != [] or top_reuse_qid:
                    return {"ok": False, "error": "确认目标不存在后，请明确填写 targets: []"}, None
                state.invalidate_review()
                state.repair_count += int(replacing)
                for target_qid in all_qids:
                    state.grounded[target_qid] = []
                return {
                    "ok": True,
                    "bound_query_ids": all_qids,
                    "summary": f"{','.join(all_qids)}（拒识）已写入空目标 []",
                }, None

            if top_reuse_qid and raw_targets is None:
                raw_targets = [
                    {
                        "reuse_query_id": top_reuse_qid,
                        **(
                            {"target_index": args["target_index"]}
                            if args.get("target_index") is not None
                            else {}
                        ),
                    }
                ]

            if not isinstance(raw_targets, list):
                return {"ok": False, "error": "targets 必须是数组（或提供 reuse_query_id）"}, None

            parsed: list[GroundedTarget] = []
            errors: list[str] = []
            for idx, rt in enumerate(raw_targets):
                if not isinstance(rt, dict):
                    errors.append(f"target[{idx}] 必须是对象")
                    continue
                reuse_qid = str(rt.get("reuse_query_id") or "").strip()
                if reuse_qid:
                    src_targets = state.grounded.get(reuse_qid)
                    if not src_targets:
                        errors.append(f"target[{idx}] 复用的来源 query_id={reuse_qid} 尚未标注或无目标")
                        continue
                    t_idx_raw = rt.get("target_index")
                    if t_idx_raw is not None:
                        try:
                            t_idx = int(t_idx_raw)
                        except (TypeError, ValueError):
                            errors.append(f"target[{idx}] target_index 必须是整数")
                            continue
                        if not (0 <= t_idx < len(src_targets)):
                            errors.append(f"target[{idx}] target_index={t_idx} 超出 {reuse_qid} 目标数({len(src_targets)})")
                            continue
                        chosen_list = [src_targets[t_idx]]
                    else:
                        chosen_list = list(src_targets)
                    compatible = [t.model_copy(deep=True) for t in chosen_list if t.geometry == spec.geometry]
                    if not compatible:
                        errors.append(f"target[{idx}] 复用的 {reuse_qid} 几何类型与 {q.category} 不匹配")
                        continue
                    if isinstance(rt.get("label"), str) and rt["label"].strip() and len(compatible) == 1:
                        compatible[0].label = rt["label"].strip()
                    parsed.extend(compatible)
                    continue

                label = str(rt.get("label") or q.query).strip()
                reason = str(rt.get("tool_reason") or "").strip()
                gref = str(rt.get("geometry_ref") or "").strip()

                if gref:
                    stored = state.geometry_store.get(gref)
                    if stored is None:
                        errors.append(f"target[{idx}] 引用了不存在的 geometry_ref={gref}")
                        continue
                    tool_used: SegmentationToolName = stored.get("tool", "code_exec")
                    if spec.geometry == "point" and "point" in stored:
                        parsed.append(
                            GroundedTarget(
                                label=label,
                                geometry="point",
                                point=stored["point"],
                                chosen_tool=tool_used,
                                executed_tool=tool_used,
                                tool_reason=reason,
                                code_snippet=stored.get("code"),
                                segmentation_source=tool_used,
                            )
                        )
                    elif spec.geometry == "line" and "points" in stored:
                        parsed.append(
                            GroundedTarget(
                                label=label,
                                geometry="line",
                                points=stored["points"],
                                line_kind=stored.get("line_kind", "path"),
                                chosen_tool=tool_used,
                                executed_tool=tool_used,
                                tool_reason=reason,
                                code_snippet=stored.get("code"),
                                segmentation_source=tool_used,
                            )
                        )
                    elif spec.geometry == "region" and "polygons" in stored:
                        polys = stored["polygons"]
                        all_x = [p[0] for poly in polys for p in poly]
                        all_y = [p[1] for poly in polys for p in poly]
                        box = (min(all_x), min(all_y), max(all_x), max(all_y))
                        parsed.append(
                            GroundedTarget(
                                label=label,
                                geometry="region",
                                bbox=stored.get("bbox") or box,
                                polygons=polys,
                                polygon_holes=stored.get("polygon_holes", []),
                                chosen_tool=tool_used,
                                executed_tool=tool_used,
                                tool_reason=reason,
                                code_snippet=stored.get("code"),
                                segmentation_source=tool_used,
                                sam2_score=stored.get("sam2_score"),
                            )
                        )
                    else:
                        errors.append(f"target[{idx}] 的 {gref} 几何类型与 {q.category} 不匹配")
                    continue

                # Direct normalized coordinates via RefDetTarget validator
                try:
                    nt = RefDetTarget.model_validate(rt)
                except Exception as exc:
                    errors.append(f"target[{idx}] 坐标格式无效：{exc}")
                    continue

                def to_px_xy(y_n: int, x_n: int) -> tuple[float, float]:
                    return (
                        round(x_n / 1000.0 * image.width, 1),
                        round(y_n / 1000.0 * image.height, 1),
                    )

                if spec.geometry == "point" and nt.point is not None:
                    parsed.append(
                        GroundedTarget(
                            label=label,
                            geometry="point",
                            point=to_px_xy(nt.point[0], nt.point[1]),
                            chosen_tool="vlm_point",
                            executed_tool="vlm_point",
                            tool_reason=reason or "直接点定位",
                            segmentation_source="vlm_point",
                        )
                    )
                elif spec.geometry == "line" and nt.points and len(nt.points) >= 2:
                    px_pts = [to_px_xy(y, x) for y, x in nt.points]
                    lk: LineKind = nt.line_kind or ("path" if len(px_pts) > 2 else "segment")
                    parsed.append(
                        GroundedTarget(
                            label=label,
                            geometry="line",
                            points=px_pts,
                            line_kind=lk,
                            chosen_tool="vlm_line",
                            executed_tool="vlm_line",
                            tool_reason=reason or "直接线定位",
                            segmentation_source="vlm_line",
                        )
                    )
                elif spec.geometry == "region":
                    if nt.polygon and len(nt.polygon) >= 3:
                        poly_px = [to_px_xy(y, x) for y, x in nt.polygon]
                        if _polygon_area(poly_px) < cfg.min_box_area_px:
                            errors.append(f"target[{idx}] 多边形面积过小")
                            continue
                        xs = [p[0] for p in poly_px]
                        ys = [p[1] for p in poly_px]
                        parsed.append(
                            GroundedTarget(
                                label=label,
                                geometry="region",
                                bbox=(min(xs), min(ys), max(xs), max(ys)),
                                polygons=[poly_px],
                                chosen_tool="vlm_polygon",
                                executed_tool="vlm_polygon",
                                tool_reason=reason or "VLM 直接多边形描边",
                                segmentation_source="vlm_polygon",
                            )
                        )
                    elif nt.bbox is not None:
                        y1, x1, y2, x2 = nt.bbox
                        px1, py1 = to_px_xy(y1, x1)
                        px2, py2 = to_px_xy(y2, x2)
                        if px2 <= px1 or py2 <= py1:
                            errors.append(f"target[{idx}] bbox 宽高为 0")
                            continue
                        box = (px1, py1, px2, py2)
                        parsed.append(
                            GroundedTarget(
                                label=label,
                                geometry="region",
                                bbox=box,
                                polygons=[_bbox_to_polygon(box)],
                                chosen_tool="bbox_direct",
                                executed_tool="bbox_direct",
                                tool_reason=reason or "紧致矩形框",
                                segmentation_source="bbox_direct",
                            )
                        )
                    else:
                        errors.append(f"target[{idx}] 缺少 polygon / bbox / geometry_ref")
                else:
                    errors.append(f"target[{idx}] 缺少对应 {q.category} 所需的坐标字段")

            if errors or not parsed:
                return {
                    "ok": False,
                    "error": f"{qid} 未能写入有效目标：" + "; ".join(errors or ["targets 为空"]),
                }, None

            state.invalidate_review()
            state.repair_count += int(replacing)
            for target_qid in all_qids:
                state.grounded[target_qid] = (
                    parsed if target_qid == qid else [t.model_copy(deep=True) for t in parsed]
                )
            bound_desc = (
                f"{qid} 等 {len(all_qids)} 条表述（{','.join(all_qids)}）"
                if len(all_qids) > 1
                else f"{qid}({q.category})"
            )
            return (
                {
                    "ok": True,
                    "bound_query_ids": all_qids,
                    "warnings": errors,
                    "summary": f"{bound_desc} 已绑定 {len(parsed)} 个目标（{','.join(t.executed_tool for t in parsed)}）",
                },
                None,
            )

        if name == "render_and_verify":
            _, report = self._verify_deterministic(state, cfg, apply_drop=False)
            visual_inspect = bool(args.get("visual_inspect", True)) and cfg.enable_visual_inspect
            grounded_snapshot = state.grounded_list()
            preview_url = (
                _render_overlay_preview(image, grounded_snapshot)
                if visual_inspect
                else None
            )
            layered_url = (
                _render_layered_verification_sheet(image, grounded_snapshot)
                if visual_inspect and preview_url is not None
                else None
            )
            visual_attachments_out: list[tuple[str, str]] = []
            if preview_url is not None:
                state.last_preview = preview_url
                state.preview_delivered = False
                state.visual_inspected = False
                legend = "；".join(
                    f"{q.query_id}={q.query}({q.category})" for q in state.planned.values()
                )
                visual_attachments_out.append(
                    (
                        f"[叠加预览图（防遮挡标签）] 图上已用带编号色块/轮廓/点线标出当前全部结果（{legend}）。"
                        "请对照原图逐项核查：1）是否存在偏框、框太小/太大；2）part 部件级是否误框整件物体；"
                        "3）text 与 text_ref 边界是否混淆；4）spatial/ordinal 方位与顺序是否准确；5）no_target 是否确实不存在。"
                        "如有问题请用已启用工具修正并重新渲染；确认全部准确后在 finish(summary=...) 中写出具体核查结论。",
                        preview_url,
                    )
                )
                if layered_url is not None:
                    visual_attachments_out.append(
                        (
                            "[分层对比核验图] 左图为宏观目标层，右图为细粒度部件/文本/点线层，便于无遮挡核验小部件与文字边界。",
                            layered_url,
                        )
                    )

            visual_ret_verify: Any = (
                visual_attachments_out[0]
                if len(visual_attachments_out) == 1
                else (visual_attachments_out if visual_attachments_out else None)
            )
            return (
                {
                    "ok": report.error_count == 0,
                    "passed": report.passed,
                    "valid_queries": report.valid_queries,
                    "total_queries": report.total_queries,
                    "issues": [i.model_dump() for i in report.issues],
                    "visual_preview_attached": preview_url is not None,
                    "layered_preview_attached": layered_url is not None,
                    "summary": f"规则校验通过 {report.valid_queries}/{report.total_queries}（错误 {report.error_count}，警告 {report.warning_count}）"
                    + (" + 已渲染防遮挡叠加图" if preview_url else "")
                    + (" + 分层对比图" if layered_url else ""),
                },
                visual_ret_verify,
            )

        if name == "finish":
            missing_steps: list[str] = []
            if cfg.enable_visual_inspect and cfg.enable_vlm_verify and not (state.visual_inspected or state.preview_delivered):
                missing_steps.append("请先 render_and_verify(visual_inspect=true)，下一轮查看最新叠加图后再 finish")
            if state.description is None:
                missing_steps.append("尚未调用 save_description 保存图片描述")
            if not state.planned:
                missing_steps.append("尚未调用 plan_queries 规划 Query")
            _, report = self._verify_deterministic(state, cfg, apply_drop=False)
            if report.error_count > 0:
                missing_steps.append(
                    f"仍有 {report.error_count} 条校验错误未修复："
                    + "；".join(f"{i.query_id}:{i.message}" for i in report.issues if i.severity == "error")
                )
            if missing_steps:
                return (
                    {
                        "ok": False,
                        "error": "暂不能结束，请先修复：" + " | ".join(missing_steps),
                    },
                    None,
                )
            state.finished = True
            state.visual_inspected = state.visual_inspected or state.preview_delivered
            state.finish_summary = str(args.get("summary") or "已完成全部标注与自检").strip()
            return {"ok": True, "summary": state.finish_summary}, None

        return {"ok": False, "error": f"未知工具：{name}"}, None

    # ----- Deterministic Rule Verification -----

    def _verify_deterministic(
        self,
        state: _AgentState,
        cfg: HarnessConfig,
        *,
        apply_drop: bool = True,
    ) -> tuple[list[GroundedQuery], VerificationReport]:
        image = state.image
        grounded = state.grounded_list()
        issues: list[VerificationIssue] = []
        failed_ids: set[str] = set()
        img_area = float(image.width * image.height)

        for g in grounded:
            spec = QUERY_SPEC_BY_KEY[g.query_type]
            if spec.key == "no_target" and g.query_id in state.grounded:
                if g.targets:
                    issues.append(
                        VerificationIssue(
                            query_id=g.query_id,
                            query=g.query,
                            severity="warning",
                            code="NO_TARGET_NON_EMPTY",
                            message="拒识样本包含非空目标，已自动清空 targets",
                        )
                    )
                    g.targets = []
                continue

            if not g.targets:
                failed_ids.add(g.query_id)
                issues.append(
                    VerificationIssue(
                        query_id=g.query_id,
                        query=g.query,
                        severity="error",
                        code="EMPTY_TARGETS",
                        message=("请确认目标不存在并明确写入 targets: []" if spec.key == "no_target"
                                 else f"「{g.category}」类 Query 尚未完成标注或无有效目标"),
                    )
                )
                continue

            valid_targets: list[GroundedTarget] = []
            for t in g.targets:
                if spec.geometry == "point":
                    if t.point is None or not (
                        0 <= t.point[0] <= image.width and 0 <= t.point[1] <= image.height
                    ):
                        issues.append(
                            VerificationIssue(
                                query_id=g.query_id,
                                query=g.query,
                                severity="error",
                                code="POINT_OUT_OF_BOUNDS",
                                message="点坐标超出图像边界",
                            )
                        )
                        continue
                    valid_targets.append(t)
                elif spec.geometry == "line":
                    if not t.points or len(t.points) < 2:
                        issues.append(
                            VerificationIssue(
                                query_id=g.query_id,
                                query=g.query,
                                severity="error",
                                code="LINE_TOO_SHORT",
                                message="线标注至少需要 2 个点",
                            )
                        )
                        continue
                    if any(
                        not (-2.0 <= p[0] <= image.width + 2.0 and -2.0 <= p[1] <= image.height + 2.0)
                        for p in t.points
                    ):
                        issues.append(
                            VerificationIssue(
                                query_id=g.query_id,
                                query=g.query,
                                severity="error",
                                code="VERTEX_OUT_OF_BOUNDS",
                                message="线标注存在超出图像边界的顶点坐标",
                            )
                        )
                        continue
                    seg_len = sum(
                        math.hypot(
                            t.points[i + 1][0] - t.points[i][0],
                            t.points[i + 1][1] - t.points[i][1],
                        )
                        for i in range(len(t.points) - 1)
                    )
                    if seg_len < 2.0:
                        issues.append(
                            VerificationIssue(
                                query_id=g.query_id,
                                query=g.query,
                                severity="warning",
                                code="DEGENERATE_LINE",
                                message="线段长度过短（< 2px）",
                            )
                        )
                    valid_targets.append(t)
                elif spec.geometry == "region":
                    if not t.polygons:
                        issues.append(
                            VerificationIssue(
                                query_id=g.query_id,
                                query=g.query,
                                severity="error",
                                code="REGION_AREA_TOO_SMALL",
                                message="目标区域缺少有效多边形",
                            )
                        )
                        continue
                    oob = any(
                        not (-2.0 <= p[0] <= image.width + 2.0 and -2.0 <= p[1] <= image.height + 2.0)
                        for poly in t.polygons
                        for p in poly
                    )
                    if oob:
                        issues.append(
                            VerificationIssue(
                                query_id=g.query_id,
                                query=g.query,
                                severity="error",
                                code="VERTEX_OUT_OF_BOUNDS",
                                message="多边形存在超出图像边界的顶点坐标",
                            )
                        )
                        continue
                    if any(_core_polygon_self_intersects(p) for p in t.polygons):
                        issues.append(
                            VerificationIssue(
                                query_id=g.query_id,
                                query=g.query,
                                severity="error",
                                code="SELF_INTERSECTING_POLYGON",
                                message="多边形边线存在自相交，请按顺时针或逆时针重排顶点",
                            )
                        )
                        continue
                    bad_hole = False
                    for idx_p, poly in enumerate(t.polygons):
                        holes = t.polygon_holes[idx_p] if idx_p < len(t.polygon_holes) else []
                        for h in holes:
                            if len(h) < 3 or _core_polygon_self_intersects(h) or not _core_polygon_contains(poly, h):
                                bad_hole = True
                                break
                        if bad_hole:
                            break
                    if bad_hole:
                        issues.append(
                            VerificationIssue(
                                query_id=g.query_id,
                                query=g.query,
                                severity="error",
                                code="INVALID_HOLE_GEOMETRY",
                                message="内部孔洞轮廓越出外轮廓或发生自相交，请重新提取掩码",
                            )
                        )
                        continue
                    poly_area = sum(_polygon_area(p) for p in t.polygons) - sum(
                        _polygon_area(hole) for holes in t.polygon_holes for hole in holes
                    )
                    if poly_area < cfg.min_box_area_px:
                        issues.append(
                            VerificationIssue(
                                query_id=g.query_id,
                                query=g.query,
                                severity="error",
                                code="REGION_AREA_TOO_SMALL",
                                message=f"目标区域面积过小（{poly_area:.1f} px²）",
                            )
                        )
                        continue
                    if spec.key == "part" and (poly_area / img_area) > 0.55:
                        issues.append(
                            VerificationIssue(
                                query_id=g.query_id,
                                query=g.query,
                                severity="warning",
                                code="PART_TOO_LARGE",
                                message="部件级指代面积占全图超过 55%，请确认未误框整件物体",
                            )
                        )
                    valid_targets.append(t)

            # Duplicate target detection within the same query
            if len(valid_targets) >= 2:
                dup_found = False
                for i_t in range(len(valid_targets)):
                    for j_t in range(i_t + 1, len(valid_targets)):
                        ta, tb = valid_targets[i_t], valid_targets[j_t]
                        if ta.geometry == "point" and tb.geometry == "point" and ta.point and tb.point:
                            if math.hypot(ta.point[0] - tb.point[0], ta.point[1] - tb.point[1]) < 3.0:
                                dup_found = True
                        elif ta.geometry == "region" and tb.geometry == "region" and ta.polygons and tb.polygons:
                            ba = _core_bbox_of_polygon([p for poly in ta.polygons for p in poly])
                            bb = _core_bbox_of_polygon([p for poly in tb.polygons for p in poly])
                            inter = _core_bbox_inter(ba, bb)
                            union = _core_bbox_area(ba) + _core_bbox_area(bb) - inter
                            if union > 0 and inter / union > 0.90:
                                dup_found = True
                if dup_found:
                    issues.append(
                        VerificationIssue(
                            query_id=g.query_id,
                            query=g.query,
                            severity="warning",
                            code="DUPLICATE_TARGET_IN_QUERY",
                            message="同一条 Query 下存在几乎完全重合的重复目标，请去重",
                        )
                    )

            g.targets = valid_targets
            if not g.targets:
                failed_ids.add(g.query_id)

        kept = (
            [g for g in grounded if g.query_id not in failed_ids]
            if (apply_drop and cfg.drop_failed)
            else grounded
        )

        # Cross-query semantic-geometric verification (no_target contradictions, part vs host,
        # text_ref vs literal text overlap, spatial left/right consistency, text pixel contrast)
        pos_texts = {g.query.strip(): g.query_id for g in kept if g.query_type != "no_target" and g.targets}
        text_boxes: list[tuple[str, tuple[float, float, float, float]]] = []
        macro_areas_by_name: dict[str, float] = {}
        for g in kept:
            if g.query_type == "text":
                for t in g.targets:
                    if t.polygons:
                        text_boxes.append((g.query_id, _core_bbox_of_polygon([p for poly in t.polygons for p in poly])))
            elif g.query_type in ("basic_category", "text_ref", "spatial", "state", "ordinal") and len(g.targets) == 1:
                t0 = g.targets[0]
                if t0.polygons:
                    macro_areas_by_name[g.query.strip()] = max(
                        macro_areas_by_name.get(g.query.strip(), 0.0),
                        sum(_polygon_area(p) for p in t0.polygons),
                    )

        # Decode image once for text-region blank contrast audit (skip uniform synthetic test images)
        gray_img = None
        img_has_texture = False
        if Image is not None and ImageStat is not None and any(g.query_type == "text" for g in kept):
            raw_im = image.decode_bytes()
            if raw_im:
                try:
                    gray_img = Image.open(io.BytesIO(raw_im)).convert("L")
                    img_std = ImageStat.Stat(gray_img).stddev[0]
                    img_has_texture = img_std >= 12.0
                except Exception:
                    gray_img = None

        spatial_left: dict[str, tuple[str, float]] = {}
        spatial_right: dict[str, tuple[str, float]] = {}

        # Check literal-text vs text_ref / basic_category boundaries & semantic-geometric consistency
        for g in kept:
            if g.query_type == "no_target" and g.query.strip() in pos_texts:
                issues.append(
                    VerificationIssue(
                        query_id=g.query_id,
                        query=g.query,
                        severity="error",
                        code="NO_TARGET_CONTRADICTION",
                        message=f"拒识 Query 与已标注正向 Query ({pos_texts[g.query.strip()]}) 文本完全冲突",
                    )
                )

            looks_literal_text = bool(
                re.search(r'文本\s*["“\'「]', g.query) or g.query.strip().startswith(("文本", "文字", "字符"))
            )
            if g.query_type == "text_ref" and looks_literal_text:
                issues.append(
                    VerificationIssue(
                        query_id=g.query_id,
                        query=g.query,
                        severity="warning",
                        code="TEXT_REF_MISUSED_FOR_LITERAL_TEXT",
                        message="文本指代(text_ref)用于通过标号定位实体或内部子件本身（如“小车A”标小车）；若要召回文字区域本身，请改用独立的「文本」(text) 类别",
                    )
                )
            elif g.query_type == "basic_category" and "text" in state.active_keys and looks_literal_text:
                issues.append(
                    VerificationIssue(
                        query_id=g.query_id,
                        query=g.query,
                        severity="warning",
                        code="TEXT_IN_BASIC_CATEGORY",
                        message="检测到文字区域 Query 写在基础类别(basic_category)中；已启用独立的「文本」(text) 类别（与点/线/面同级），建议改归类为 text",
                    )
                )

            # Check text_ref accidentally boxing the exact same rectangle as a literal text query
            if g.query_type == "text_ref" and text_boxes:
                for t in g.targets:
                    if not t.polygons:
                        continue
                    rb = _core_bbox_of_polygon([p for poly in t.polygons for p in poly])
                    for t_qid, tb in text_boxes:
                        inter = _core_bbox_inter(rb, tb)
                        union = _core_bbox_area(rb) + _core_bbox_area(tb) - inter
                        if union > 0 and inter / union > 0.85:
                            issues.append(
                                VerificationIssue(
                                    query_id=g.query_id,
                                    query=g.query,
                                    severity="warning",
                                    code="TEXT_REF_DUPLICATES_TEXT_BOX",
                                    message=f"文本指代 {g.query_id} 与纯文本框 {t_qid} 几乎完全重合（IoU>0.85），请核查是否误框字符本身而非对应实体/子件",
                                )
                            )
                            break

            # Check text region is not blank background on real textured photos
            if g.query_type == "text" and gray_img is not None and img_has_texture:
                for t in g.targets:
                    if not t.polygons:
                        continue
                    bx1, by1, bx2, by2 = _core_bbox_of_polygon([p for poly in t.polygons for p in poly])
                    c1 = max(0, int(math.floor(bx1)))
                    c2 = max(0, int(math.floor(by1)))
                    c3 = min(gray_img.width, int(math.ceil(bx2)))
                    c4 = min(gray_img.height, int(math.ceil(by2)))
                    if c3 - c1 >= 4 and c4 - c2 >= 4:
                        roi_std = ImageStat.Stat(gray_img.crop((c1, c2, c3, c4))).stddev[0]
                        if roi_std < 5.0:
                            issues.append(
                                VerificationIssue(
                                    query_id=g.query_id,
                                    query=g.query,
                                    severity="warning",
                                    code="TEXT_REGION_BLANK",
                                    message=f"文本 Query {g.query_id} 框内像素对比度极低（std={roi_std:.1f}），疑似框偏至空白背景",
                                )
                            )
                            break

            # Check part area is strictly smaller than its named host object when both are annotated
            if g.query_type == "part" and "的" in g.query and g.targets and g.targets[0].polygons:
                host_prefix = g.query.split("的", 1)[0].strip()
                host_area = macro_areas_by_name.get(host_prefix)
                if host_area and host_area > 0:
                    part_area = sum(_polygon_area(p) for p in g.targets[0].polygons)
                    if part_area >= host_area * 0.92:
                        issues.append(
                            VerificationIssue(
                                query_id=g.query_id,
                                query=g.query,
                                severity="warning",
                                code="PART_NOT_SMALLER_THAN_HOST",
                                message=f"部件 {g.query_id} 面积已接近或超过母体「{host_prefix}」，请确认仅框选内部局部子件而非整件物体",
                            )
                        )

            # Track left/right spatial pairs on same noun stem for contradiction detection
            if g.query_type in ("spatial", "ordinal") and len(g.targets) == 1 and g.targets[0].polygons:
                bb = _core_bbox_of_polygon([p for poly in g.targets[0].polygons for p in poly])
                cx = (bb[0] + bb[2]) * 0.5
                q_clean = g.query.strip()
                m_l = re.match(r"^(?:最)?(?:左|左侧|左边)的(.+)$", q_clean)
                m_r = re.match(r"^(?:最)?(?:右|右侧|右边)的(.+)$", q_clean)
                if m_l:
                    spatial_left[m_l.group(1).strip()] = (g.query_id, cx)
                elif m_r:
                    spatial_right[m_r.group(1).strip()] = (g.query_id, cx)

        for stem, (l_qid, l_cx) in spatial_left.items():
            if stem in spatial_right:
                r_qid, r_cx = spatial_right[stem]
                if l_cx > r_cx + 10.0:
                    issues.append(
                        VerificationIssue(
                            query_id=l_qid,
                            query=f"左右方位一致性 ({l_qid} vs {r_qid})",
                            severity="warning",
                            code="SPATIAL_DIRECTION_INVERTED",
                            message=f"「左边的{stem}」({l_qid}, x={l_cx:.0f}) 中心反而位于「右边的{stem}」({r_qid}, x={r_cx:.0f}) 右侧，请核对左右方位",
                        )
                    )

        # Non-blocking richness check: ensure core elements have multiple diverse expressions (一物多表)
        if (
            cfg.max_queries >= 12
            and len(state.active_keys) >= 3
            and len(kept) > 0
            and not apply_drop
        ):
            preview_elements, preview_exprs = self._to_studio_payload(kept, 0)
            pos_exprs = [ex for ex in preview_exprs if ex.get("elementIds")]
            el_expr_counts: dict[str, int] = {}
            for ex in pos_exprs:
                for eid in set(ex["elementIds"]):
                    el_expr_counts[eid] = el_expr_counts.get(eid, 0) + 1
            n_el = len(preview_elements)
            n_pos = len(pos_exprs)
            total_links = sum(el_expr_counts.values())
            multi_el = sum(1 for c in el_expr_counts.values() if c >= 2)
            avg_links = (total_links / n_el) if n_el else 0.0
            if n_el >= 1 and (avg_links < 1.8 or multi_el == 0):
                issues.append(
                    VerificationIssue(
                        query_id="global",
                        query="一物多表丰富度检查",
                        severity="warning",
                        code="LOW_EXPRESSIONS_PER_ELEMENT",
                        message=(
                            f"当前 {n_el} 个图元仅对应 {n_pos} 条正向表述 / {total_links} 次关联（仅 {multi_el}/{n_el} 个图元拥有≥2条表述，平均 {avg_links:.1f} 条/图元）。"
                            "请围绕已有核心图元及重点内部子件补充多维度表述（不同参照物的空间与方位、序数、状态、文本指代、基础类别等），并用 also_query_ids 或 reuse_query_id 绑定到同一图元"
                        ),
                    )
                )

            # Non-blocking fine-grained internal-part recall check:
            # Verify whether nested sub-elements inside macro objects (e.g., 接线柱/表盘/指针/正负极/刀片/按钮) were inspected.
            if "part" in state.active_keys and cfg.max_queries >= 16 and len(kept) >= 8:
                region_boxes: list[tuple[str, float, float, float, float, float]] = []
                for el in preview_elements:
                    xs: list[float] = []
                    ys: list[float] = []
                    has_poly = False
                    for s in el.get("shapes") or []:
                        if s.get("kind") == "polygon":
                            has_poly = True
                            for p in s.get("points") or []:
                                xs.append(float(p["x"]))
                                ys.append(float(p["y"]))
                    if has_poly and xs and ys:
                        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
                        area = max(1.0, (x2 - x1) * (y2 - y1))
                        region_boxes.append((el["id"], x1, y1, x2, y2, area))

                nested_children: set[str] = set()
                for cid, cx1, cy1, cx2, cy2, carea in region_boxes:
                    for pid, px1, py1, px2, py2, parea in region_boxes:
                        if cid == pid or carea > parea * 0.45:
                            continue
                        ix1, iy1 = max(cx1, px1), max(cy1, py1)
                        ix2, iy2 = min(cx2, px2), min(cy2, py2)
                        if ix2 > ix1 and iy2 > iy1:
                            inter = (ix2 - ix1) * (iy2 - iy1)
                            if inter / carea >= 0.75:
                                nested_children.add(cid)
                                break

                part_q_count = sum(1 for g in kept if g.query_type == "part")
                if len(region_boxes) >= 2 and part_q_count < 2 and len(nested_children) < 2:
                    issues.append(
                        VerificationIssue(
                            query_id="global",
                            query="细粒度内部子件覆盖检查",
                            severity="warning",
                            code="LOW_FINE_GRAINED_COVERAGE",
                            message=(
                                f"当前标注主要停留在宏观整物层级（仅 {len(nested_children)} 个物体内部嵌套子图元、{part_q_count} 条部件级 Query）。"
                                "请向核心物体内部下钻检查是否存在接线柱、正负极、表盘、指针、开关刀片、玻璃泡、按钮/拉手、灯芯、滑片等关键细粒度子元素，"
                                "并补充细粒度同类集合召回（如“图中的所有接线柱”“电流表的接线柱”）及重点子件的多维度表述。"
                            ),
                        )
                    )
        error_count = sum(1 for i in issues if i.severity == "error")
        warning_count = sum(1 for i in issues if i.severity == "warning")
        valid_count = len([g for g in grounded if g.query_id not in failed_ids])
        report = VerificationReport(
            passed=error_count == 0,
            total_queries=len(grounded),
            valid_queries=valid_count,
            dropped_queries=len(grounded) - len(kept),
            warning_count=warning_count,
            error_count=error_count,
            vlm_verified=state.visual_inspected,
            issues=issues,
        )
        return kept, report

    def _to_studio_payload(
        self,
        verified: list[GroundedQuery],
        color_offset: int,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        elements: list[dict[str, Any]] = []
        expressions: list[dict[str, Any]] = []
        dedup_shapes: dict[str, str] = {}

        for g in verified:
            linked_ids: list[str] = []
            for idx, target in enumerate(g.targets):
                shapes: list[dict[str, Any]] = []
                if target.geometry == "point" and target.point is not None:
                    shapes.append(
                        {
                            "kind": "point",
                            "operation": "add",
                            "points": [{"x": target.point[0], "y": target.point[1]}],
                        }
                    )
                elif target.geometry == "line" and target.points and len(target.points) >= 2:
                    shapes.append(
                        {
                            "kind": "line",
                            "operation": "add",
                            "lineKind": target.line_kind or "segment",
                            "points": [{"x": x, "y": y} for x, y in target.points],
                        }
                    )
                elif target.geometry == "region" and target.polygons:
                    for idx in sorted(range(len(target.polygons)), key=lambda i: _polygon_area(target.polygons[i]), reverse=True):
                        poly = target.polygons[idx]
                        if len(poly) >= 3:
                            shapes.append(
                                {
                                    "kind": "polygon",
                                    "operation": "add",
                                    "points": [{"x": x, "y": y} for x, y in poly],
                                }
                            )
                            for hole in target.polygon_holes[idx] if idx < len(target.polygon_holes) else []:
                                shapes.append({
                                    "kind": "polygon", "operation": "subtract",
                                    "points": [{"x": x, "y": y} for x, y in hole],
                                })
                if not shapes:
                    continue

                sig = json.dumps(shapes, sort_keys=True)
                if sig in dedup_shapes:
                    el_id = dedup_shapes[sig]
                else:
                    el_id = str(uuid.uuid4())
                    dedup_shapes[sig] = el_id
                    el_name = (
                        target.label.strip()
                        if target.label.strip()
                        else (g.query if len(g.targets) == 1 else f"{g.query} #{idx + 1}")
                    )
                    elements.append(
                        {
                            "id": el_id,
                            "name": el_name[:40],
                            "color": STUDIO_COLORS[(color_offset + len(elements)) % len(STUDIO_COLORS)],
                            "visible": True,
                            "shapes": shapes,
                        }
                    )
                if el_id not in linked_ids:
                    linked_ids.append(el_id)

            expressions.append(
                {
                    "id": str(uuid.uuid4()),
                    "text": g.query,
                    "category": g.category,
                    "elementIds": linked_ids,
                }
            )

        return elements, expressions


def _summarize_args(name: str, args: dict[str, Any]) -> str:
    if name == "save_description":
        return f"domain={args.get('domain', '')}"
    if name == "plan_queries":
        qs = args.get("queries")
        return f"{len(qs) if isinstance(qs, list) else 0} 条 Query"
    if name in ("inspect_region", "extract_region", "refine_mask", "crop_zoom"):
        return f"{args.get('mode', '')} {args.get('geometry_ref') or args.get('bbox') or '全图'}".strip()
    if name == "run_python":
        return f"{args.get('label', 'geometry')} ({len(str(args.get('code', '')))} chars)"
    if name == "run_sam2":
        points = args.get("points")
        return f"{args.get('label', 'sam2')} (box={'yes' if args.get('bbox') else 'no'}, pts={len(points) if isinstance(points, list) else 0})"
    if name == "run_segment_image":
        return str(args.get("text", ""))[:100]
    if name == "upsert_annotation":
        ts = args.get("targets")
        also = args.get("also_query_ids")
        also_suffix = f"+{len(also)}表" if isinstance(also, list) and also else ""
        reuse = args.get("reuse_query_id")
        if reuse and not isinstance(ts, list):
            return f"{args.get('query_id', '')}{also_suffix} (复用 {reuse})"
        return f"{args.get('query_id', '')}{also_suffix} ({len(ts) if isinstance(ts, list) else 0} 目标)"
    if name == "render_and_verify":
        return f"visual_inspect={args.get('visual_inspect', True)}"
    if name == "finish":
        return str(args.get("summary", ""))[:60]
    return ""


# ---------------------------------------------------------------------------
# Single-File / Quick CLI Entrypoint
# ---------------------------------------------------------------------------


async def _run_cli() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Grounding Studio Pi-Style Closed-Loop Auto-Labeling Agent Harness"
    )
    parser.add_argument("input", help="Image file path or directory of images")
    parser.add_argument("--output", "-o", default="", help="Output path for project.json")
    parser.add_argument("--description-out", default="", help="Output path for saved image description .txt")
    parser.add_argument("--trace", default="", help="Output path for full agent trace JSON")
    parser.add_argument("--preview", default="", help="Optional path to save overlay preview JPEG")
    parser.add_argument("--project-name", default="自动标注项目")
    parser.add_argument("--model", default=None, help="Override VLM model ID, e.g. gemini-4-hydrogen")
    parser.add_argument("--max-queries", type=int, default=24)
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--max-cost", type=float, default=1.0, help="Max RMB cost per image")
    parser.add_argument("--sam2-url", default=None)
    parser.add_argument("--segment-image-url", default=None)
    parser.add_argument("--no-sam2", action="store_true")
    parser.add_argument("--no-segment-image", action="store_true")
    parser.add_argument("--no-code-exec", action="store_true")
    parser.add_argument("--no-image-tools", action="store_true")
    parser.add_argument("--no-visual-inspect", action="store_true")
    parser.add_argument("--instruction", default="")
    args = parser.parse_args()

    target_path = Path(args.input)
    if target_path.is_dir():
        image_paths = sorted(
            p
            for p in target_path.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".gif"}
        )
    elif target_path.is_file():
        image_paths = [target_path]
    else:
        raise SystemExit(f"Input path not found: {target_path}")

    harness = AutoLabelHarness.from_env(model=args.model, sam2_url=args.sam2_url, segment_image_url=args.segment_image_url)
    cfg = HarnessConfig(
        max_queries=args.max_queries,
        max_turns=args.max_turns,
        max_cost_cny=args.max_cost,
        enable_sam2=not args.no_sam2,
        enable_segment_image=not args.no_segment_image,
        enable_code_exec=not args.no_code_exec,
        enable_image_tools=not args.no_image_tools,
        enable_visual_inspect=not args.no_visual_inspect,
        sam2_url=args.sam2_url,
        segment_image_url=args.segment_image_url,
        extra_instruction=args.instruction,
    )

    traces: list[dict[str, Any]] = []
    studio_images: list[dict[str, Any]] = []
    desc_blocks: list[str] = []
    total_cost = 0.0

    for path in image_paths:
        print(f"[AgentHarness] Processing {path.name} ...", flush=True)
        ingested = await ingest_image(path)
        res = await harness.arun(path, config=cfg)
        traces.append(res.model_dump(exclude={"preview_image"}))
        studio_images.append(res.to_studio_image_record(ingested.data_url))
        desc_blocks.append(res.description_text)
        total_cost += res.cost.total_cost

        for t in res.agent_turns:
            calls_str = ", ".join(f"{c.name}({'ok' if c.ok else 'err'})" for c in t.tool_calls) or "(no tool)"
            print(
                f"  Turn {t.turn:02d} ({t.duration_ms}ms, ¥{t.turn_cost:.4f}, hit:{t.cached_tokens}): {calls_str}",
                flush=True,
            )
        print(
            f"  => stop={res.stop_reason}, valid={res.verification.valid_queries}/{res.verification.total_queries}, "
            f"repairs={res.repair_count}, tools={res.tool_stats}, "
            f"cost=¥{res.cost.total_cost:.4f} (in:{res.cost.uncached_input_tokens} hit:{res.cost.cached_tokens} out:{res.cost.completion_tokens})",
            flush=True,
        )
        if args.preview and res.preview_image and "," in res.preview_image and len(image_paths) == 1:
            pp = Path(args.preview)
            pp.parent.mkdir(parents=True, exist_ok=True)
            pp.write_bytes(base64.b64decode(res.preview_image.split(",", 1)[1]))
            print(f"[AgentHarness] Saved overlay preview to {pp}", flush=True)

    if args.trace:
        trace_path = Path(args.trace)
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        trace_path.write_text(
            json.dumps(traces if len(traces) > 1 else traces[0], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[AgentHarness] Saved trace to {trace_path}", flush=True)

    desc_out = args.description_out or (
        str(Path(args.output).with_suffix(".description.txt")) if args.output else ""
    )
    if desc_out:
        dp = Path(desc_out)
        dp.parent.mkdir(parents=True, exist_ok=True)
        dp.write_text("\n\n---\n\n".join(desc_blocks) + "\n", encoding="utf-8")
        print(f"[AgentHarness] Saved image description text to {dp}", flush=True)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        project = {"version": 1, "task": "grounding", "name": args.project_name, "images": studio_images}
        out_path.write_text(json.dumps(project, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[AgentHarness] Saved project to {out_path} (total cost: ¥{total_cost:.4f})", flush=True)


if __name__ == "__main__":
    asyncio.run(_run_cli())
