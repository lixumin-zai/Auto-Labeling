from __future__ import annotations

import io
import math
from typing import Any

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps


def image_tool_schemas() -> list[dict[str, Any]]:
    def coordinates(*keys: str) -> dict:
        return {"type": "object", "properties": {key: {"type": "integer"} for key in keys}, "required": list(keys)}

    def tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
        return {"type": "function", "function": {
            "name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        }}

    bbox = coordinates("xmin", "ymin", "xmax", "ymax")
    threshold = {"type": "integer", "description": "灰度阈值 0–255，省略自动计算 Otsu 阈值"}
    return [
        tool("inspect_region", "放大原图局部并增强细节。bbox 用原图 0–1000 坐标，省略查看全图。只返回观察图。", {
            "bbox": bbox,
            "mode": {"type": "string", "enum": ["original", "contrast", "sharpen", "edges", "binary"]},
            "grid_step": {"type": "integer", "description": "可选原图坐标网格间距 10–500"},
            "threshold": threshold,
        }, ["mode"]),
        tool("extract_region", "提取局部的暗色(≤阈值)、亮色或种子同色区域。bbox 略留边，seed 是目标内部点，均用原图 0–1000 坐标。给 seed 仅保留该连通块。返回候选 geometry_ref 和预览。", {
            "bbox": bbox, "mode": {"type": "string", "enum": ["dark", "light", "color"]},
            "seed": coordinates("x", "y"), "threshold": threshold,
            "tolerance": {"type": "integer", "description": "color 必须给 seed。RGB 各通道容差 0–255，默认 25"},
        }, ["mode", "bbox"]),
        tool("refine_mask", "按原图像素修整已有面候选。open 去噪，close 补小缝，erode 内缩，dilate 扩张。返回新 geometry_ref 和预览，保留原候选。", {
            "geometry_ref": {"type": "string"},
            "mode": {"type": "string", "enum": ["open", "close", "erode", "dilate"]},
            "radius": {"type": "integer", "description": "半径 1–4 像素，默认 1"},
        }, ["geometry_ref", "mode"]),
    ]


def integer(value: Any, label: str, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{label} 需要 {low}–{high} 的整数")
    return value


def _otsu(gray: Image.Image) -> int:
    histogram = gray.histogram()
    total = sum(histogram)
    weighted = sum(level * count for level, count in enumerate(histogram))
    left = partial = 0
    best = -1
    threshold = 0
    for level, count in enumerate(histogram):
        left += count
        partial += level * count
        if 0 < left < total:
            score = (partial * total - weighted * left) ** 2 / (left * (total - left))
            if score > best:
                best, threshold = score, level
    if best < 0:
        raise ValueError("区域灰度一致，无法自动区分前景，请扩大 bbox 或改用颜色提取")
    return threshold


def draw_pixel_polygon(draw: ImageDraw.ImageDraw, ring: list, fill: int, bounds: tuple[int, int, int, int]) -> None:
    left, top, _, bottom = bounds
    rows = {}
    for start, end in zip(ring, ring[1:] + ring[:1]):
        (start_x, start_y), (end_x, end_y) = sorted((start, end), key=lambda point: point[1])
        for row in range(max(top, math.ceil(start_y - .5)), min(bottom, math.ceil(end_y - .5))):
            cross = start_x + (row + .5 - start_y) * (end_x - start_x) / (end_y - start_y)
            rows.setdefault(row - top, []).append(math.ceil(cross - .5) - left)
    for row, crossings in rows.items():
        crossings.sort()
        for start, stop in zip(crossings[::2], crossings[1::2]):
            if stop > start:
                draw.line((start, row, stop - 1, row), fill=fill)


def _rasterize(record: dict, bounds: tuple[int, int, int, int]) -> Image.Image:
    left, top, right, bottom = bounds
    mask = Image.new("L", (right - left, bottom - top))
    holes = record.get("polygon_holes") or []
    for index, exterior in enumerate(record["polygons"]):
        interiors = holes[index] if index < len(holes) else []
        component = Image.new("L", mask.size) if interiors else mask
        draw = ImageDraw.Draw(component)
        draw_pixel_polygon(draw, exterior, 255, bounds)
        for hole in interiors:
            draw_pixel_polygon(draw, hole, 0, bounds)
        if interiors:
            mask = ImageChops.lighter(mask, component)
    return mask


def process_region(image: Any, name: str, args: dict, record: dict | None) -> tuple:
    width, height = image.width, image.height
    mode = args.get("mode")
    details = {"mode": mode}
    if name == "refine_mask":
        if not record or not record.get("polygons"):
            raise ValueError("需要已有面候选的 geometry_ref")
        radius = integer(args.get("radius", 1), "radius", 1, 4)
        padding = 2 * radius + 2
        horizontal, vertical = zip(*(point for ring in record["polygons"] for point in ring))
        bounds = (max(0, math.floor(min(horizontal)) - padding), max(0, math.floor(min(vertical)) - padding),
                  min(width, math.ceil(max(horizontal)) + padding), min(height, math.ceil(max(vertical)) + padding))
    else:
        box = args.get("bbox")
        if box is None and name == "inspect_region":
            bounds = (0, 0, width, height)
        else:
            if not isinstance(box, dict):
                raise ValueError("需要原图坐标 bbox")
            bounds = tuple(round(integer(box.get(key), key, 0, 1000) * size / 1000)
                           for key, size in zip(("xmin", "ymin", "xmax", "ymax"), (width, height, width, height)))
    left, top, right, bottom = bounds
    if left >= right or top >= bottom:
        raise ValueError("bbox 为空或坐标顺序错误")
    if name != "inspect_region" and max(right - left, bottom - top) > 2048:
        raise ValueError("像素处理区域长边超过 2048px，请缩小范围或使用分割服务")
    with Image.open(io.BytesIO(image.decode_bytes())) as source:
        if source.size != (width, height):
            raise ValueError("原图尺寸与标注画布不一致，请校正尺寸")
        crop = source.crop(bounds).convert("RGB")
    details["roi_px"] = bounds
    mask = None
    if name == "refine_mask":
        filters = {"erode": "e", "dilate": "d", "open": "ed", "close": "de"}
        if mode not in filters:
            raise ValueError("修整模式应为 erode/dilate/open/close")
        mask = _rasterize(record, bounds)
        details["before_area"] = mask.histogram()[255]
        for operation in filters[mode]:
            kernel = ImageFilter.MinFilter if operation == "e" else ImageFilter.MaxFilter
            mask = mask.filter(kernel(2 * radius + 1))
    elif name == "inspect_region" or name == "extract_region":
        if name == "inspect_region":
            crop.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        if mode in ("binary", "dark", "light"):
            gray = crop.convert("L")
            threshold = integer(args["threshold"], "threshold", 0, 255) if "threshold" in args else _otsu(gray)
            details["threshold"] = threshold
            mask = gray.point(lambda level: 255 if (level <= threshold) == (mode == "dark") else 0)
        if name == "inspect_region":
            if mode == "contrast":
                crop = ImageOps.autocontrast(crop)
            elif mode == "sharpen":
                crop = crop.filter(ImageFilter.UnsharpMask(radius=1.5, percent=180, threshold=2))
            elif mode == "edges":
                crop = ImageOps.autocontrast(crop.convert("L").filter(ImageFilter.FIND_EDGES))
            elif mode == "binary":
                crop = mask
            elif mode != "original":
                raise ValueError("查看模式应为 original/contrast/sharpen/edges/binary")
            return crop.convert("RGB"), None, details
        if mode not in ("color", "dark", "light"):
            raise ValueError("提取模式应为 color/dark/light")
        if mode == "color" or "seed" in args:
            seed = args.get("seed")
            if not isinstance(seed, dict):
                raise ValueError("需要目标内部 seed 点 {x,y}")
            pixel = (min(width - 1, integer(seed.get("x"), "x", 0, 1000) * width // 1000) - left,
                     min(height - 1, integer(seed.get("y"), "y", 0, 1000) * height // 1000) - top)
            if not (0 <= pixel[0] < crop.width and 0 <= pixel[1] < crop.height):
                raise ValueError("seed 不在 bbox 内")
            if mode == "color":
                tolerance = integer(args.get("tolerance", 25), "tolerance", 0, 255)
                color = crop.getpixel(pixel)
                details["seed_rgb"] = color
                red, green, blue = ImageChops.difference(crop, Image.new("RGB", crop.size, color)).split()
                distance = ImageChops.lighter(red, ImageChops.lighter(green, blue))
                mask = distance.point(lambda level: 255 if level <= tolerance else 0)
            if not mask.getpixel(pixel):
                raise ValueError("seed 落在背景，请核对位置、明暗模式或阈值")
            ImageDraw.floodfill(mask, pixel, 128)
            mask = mask.point(lambda level: 255 if level == 128 else 0)
    tight = mask.getbbox()
    if tight is None:
        raise ValueError("掩码为空，请调整参数，不能据此判断目标不存在")
    details["bbox_px"] = (left + tight[0], top + tight[1], left + tight[2], top + tight[3])
    details["touches_edge"] = any(value == edge for value, edge in zip(tight, (0, 0, crop.width, crop.height)))
    details["mask_area"] = mask.histogram()[255]
    tint = Image.blend(crop, Image.new("RGB", crop.size, "#00d8ff"), .45)
    return Image.composite(tint, crop, mask), mask, details
