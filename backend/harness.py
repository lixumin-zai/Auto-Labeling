"""Robust Agentic 6-Stage Auto-Labeling Harness for Referring Detection & Segmentation.

Key design:
- SAM2 is treated as ONE pluggable tool among several — NOT forced onto every target.
- The multimodal model decides per-target how to obtain the best segmentation/geometry:
  * `bbox_direct`  — tight rectangle (text boxes, frames, flowchart blocks)
  * `vlm_polygon`  — multi-vertex semantic contour traced by VLM (Doubao/GPT/etc.)
  * `code_exec`    — safe pure-Python geometry synthesis sandbox (ellipses, arcs, intersections, curves)
  * `sam2_box` / `sam2_point` — SAM2 mask refinement when SAM2 is available and suited to the object
  * `vlm_point` / `vlm_line` — direct point/line/path geometry
  * `none`         — empty target for `无目标 / 拒识`
- Tracks token usage (uncached input / cache-hit / output) and RMB cost configured in `.env`.
- Generates and exports a persistent plain-text image description (`description_text`).

CLI usage:
    backend/.venv/bin/python backend/harness.py frontend/public/images/living-room.jpg \
        --output out/project.json --description-out out/desc.txt --trace out/trace.json
"""
from __future__ import annotations

import ast
import asyncio
import base64
import json
import math
import mimetypes
import os
import struct
import time
import uuid
from pathlib import Path
from typing import Any, Literal, Protocol

import httpx
from pydantic import BaseModel, Field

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
)

load_dotenv_files()


# ---------------------------------------------------------------------------
# Stage 1: Image Input & Pure-Stdlib Dimension Reader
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


class ImageInput(BaseModel):
    image_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    data_url: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)


async def ingest_image(
    source: str | Path,
    *,
    width: int | None = None,
    height: int | None = None,
    name: str | None = None,
    timeout: float = 30.0,
) -> ImageInput:
    """Stage 1: Normalize file path / data URL / HTTP URL into ImageInput with exact dimensions."""
    raw_bytes: bytes | None = None
    data_url: str
    resolved_name = name or "image.jpg"

    if isinstance(source, Path) or (
        isinstance(source, str)
        and not source.startswith(("data:image/", "http://", "https://"))
    ):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        raw_bytes = path.read_bytes()
        mime, _ = mimetypes.guess_type(path.name)
        mime = mime or "image/jpeg"
        encoded = base64.b64encode(raw_bytes).decode("ascii")
        data_url = f"data:{mime};base64,{encoded}"
        resolved_name = name or path.name
    elif isinstance(source, str) and source.startswith("data:image/"):
        data_url = source
        if (width is None or height is None) and "," in source:
            _, b64 = source.split(",", 1)
            raw_bytes = base64.b64decode(b64)
    else:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.get(str(source))
            resp.raise_for_status()
            raw_bytes = resp.content
            mime = resp.headers.get("content-type", "image/jpeg").split(";")[0].strip()
            encoded = base64.b64encode(raw_bytes).decode("ascii")
            data_url = f"data:{mime};base64,{encoded}"
            resolved_name = name or Path(str(source).split("?")[0]).name or "remote_image.jpg"

    if width is None or height is None:
        if raw_bytes is None:
            raise ValueError("Image width and height are required when raw bytes are unavailable")
        probed_w, probed_h = _probe_image_dimensions(raw_bytes)
        width = width or probed_w
        height = height or probed_h

    if width * height > 48_000_000:
        raise ValueError("Image exceeds 48 megapixels limit")

    return ImageInput(
        name=resolved_name,
        data_url=data_url,
        width=int(width),
        height=int(height),
    )


# ---------------------------------------------------------------------------
# Safe Pure-Python Geometry Code Sandbox (`code_exec` tool)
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
    ast.Import,
    ast.ImportFrom,
    ast.Global,
    ast.Nonlocal,
    ast.Delete,
    ast.With,
    ast.AsyncWith,
    ast.AsyncFor,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Try,
    ast.Raise,
)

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


def execute_geometry_code(
    code: str,
    *,
    width: int,
    height: int,
    bbox: tuple[float, float, float, float] | None = None,
) -> dict[str, Any]:
    """Execute a small, AST-verified pure-Python geometry snippet in a restricted sandbox.

    The snippet must assign `result` to a dict containing one of:
      - `{"polygon": [(x, y), ...]}` or `{"polygons": [[(x, y), ...], ...]}`
      - `{"points": [(x, y), ...], "line_kind"?: "segment"|"line"|"path"}`
      - `{"point": (x, y)}`
    Coordinates are in original image pixels.
    """
    tree = ast.parse(code, mode="exec")
    node_count = 0
    for node in ast.walk(tree):
        node_count += 1
        if node_count > 300:
            raise ValueError("Geometry code exceeds AST complexity limit (300 nodes)")
        if isinstance(node, _FORBIDDEN_AST_NODES):
            raise ValueError(f"Disallowed Python syntax in geometry sandbox: {type(node).__name__}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError("Private/dunder attribute access is disallowed")
        if isinstance(node, ast.Name) and (
            node.id.startswith("_") or node.id in _FORBIDDEN_NAMES
        ):
            raise ValueError(f"Disallowed identifier in geometry sandbox: {node.id}")

    safe_builtins = {
        "abs": abs,
        "min": min,
        "max": max,
        "round": round,
        "len": len,
        "sum": sum,
        "range": range,
        "enumerate": enumerate,
        "zip": zip,
        "list": list,
        "tuple": tuple,
        "dict": dict,
        "float": float,
        "int": int,
        "bool": bool,
    }
    env: dict[str, Any] = {
        "__builtins__": safe_builtins,
        "math": math,
        "width": float(width),
        "height": float(height),
        "bbox": bbox,
        "ellipse_polygon": _geom_ellipse_polygon,
        "rounded_rect_polygon": _geom_rounded_rect_polygon,
        "regular_polygon": _geom_regular_polygon,
        "arc_points": _geom_arc_points,
        "bezier_curve": _geom_bezier_curve,
        "line_intersection": _geom_line_intersection,
        "bbox_poly": lambda x1, y1, x2, y2: [(x1, y1), (x2, y1), (x2, y2), (x1, y2)],
    }
    exec(compile(tree, "<geometry_sandbox>", "exec"), env, env)  # noqa: S102
    result = env.get("result")
    if not isinstance(result, dict):
        raise ValueError("Geometry code must assign a dict to `result`")

    def clamp_pt(pt: Any) -> tuple[float, float]:
        if isinstance(pt, dict) and "x" in pt and "y" in pt:
            x, y = float(pt["x"]), float(pt["y"])
        elif isinstance(pt, (list, tuple)) and len(pt) == 2:
            x, y = float(pt[0]), float(pt[1])
        else:
            raise ValueError(f"Invalid coordinate point: {pt}")
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("Non-finite coordinate generated")
        return (
            round(max(0.0, min(float(width), x)), 1),
            round(max(0.0, min(float(height), y)), 1),
        )

    cleaned: dict[str, Any] = {}
    if "point" in result and result["point"] is not None:
        cleaned["point"] = clamp_pt(result["point"])
    if "points" in result and isinstance(result["points"], (list, tuple)):
        pts = [clamp_pt(p) for p in result["points"]]
        if len(pts) >= 2:
            cleaned["points"] = pts
            if result.get("line_kind") in ("segment", "line", "path"):
                cleaned["line_kind"] = result["line_kind"]
    if "polygons" in result and isinstance(result["polygons"], (list, tuple)):
        polys = []
        for poly in result["polygons"]:
            if isinstance(poly, (list, tuple)) and len(poly) >= 3:
                polys.append([clamp_pt(p) for p in poly])
        if polys:
            cleaned["polygons"] = polys
    elif "polygon" in result and isinstance(result["polygon"], (list, tuple)):
        if len(result["polygon"]) >= 3:
            cleaned["polygons"] = [[clamp_pt(p) for p in result["polygon"]]]

    if not cleaned:
        raise ValueError("Geometry code produced empty geometry")
    return cleaned


# ---------------------------------------------------------------------------
# Typed Models for Stages 2–6 + Agentic Tool Routing + Cost Accounting
# ---------------------------------------------------------------------------

SegmentationToolName = Literal[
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
    bbox: tuple[float, float, float, float] | None = None  # pixel [x1, y1, x2, y2]
    polygons: list[list[tuple[float, float]]] = Field(default_factory=list)
    sam_points: list[dict[str, Any]] = Field(default_factory=list)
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
    max_queries: int = Field(default=14, ge=1, le=60)
    enable_sam2: bool = True
    enable_code_exec: bool = True
    enable_vlm_polygon: bool = True
    sam2_url: str | None = None
    sam2_api_key: str | None = None
    fallback_to_bbox: bool = True
    enable_vlm_verify: bool = False
    drop_failed: bool = True
    min_box_area_px: float = 16.0
    color_offset: int = 0
    temperature: float = 0.2
    pricing: PricingConfig | None = None


class HarnessRunResult(BaseModel):
    image: dict[str, Any]
    description: ImageDescription
    description_text: str
    planned_queries: list[PlannedQuery]
    grounded_queries: list[GroundedQuery]
    verification: VerificationReport
    cost: CostSummary
    tool_stats: dict[str, int] = Field(default_factory=dict)
    stages: list[StageTrace]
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
    ) -> tuple[list[list[tuple[float, float]]], float | None]: ...


class Sam2HttpAdapter:
    """HTTP adapter for an independent SAM2 segmentation service."""

    def __init__(self, endpoint: str, api_key: str = "", timeout: float = 60.0):
        self.endpoint = endpoint.strip()
        self.api_key = api_key.strip()
        self.timeout = timeout

    async def segment(
        self,
        image: ImageInput,
        *,
        box: tuple[float, float, float, float] | None = None,
        points: list[dict[str, Any]] | None = None,
    ) -> tuple[list[list[tuple[float, float]]], float | None]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "image": image.data_url,
            "image_width": image.width,
            "image_height": image.height,
            "points": points or [],
            "box": [box[0], box[1], box[2], box[3]] if box is not None else None,
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(self.endpoint, json=payload, headers=headers)
            resp.raise_for_status()
            body = resp.json()

        raw_polys = body.get("polygons")
        if not isinstance(raw_polys, list) or not raw_polys:
            raise ValueError("SAM2 returned no polygons")
        polygons: list[list[tuple[float, float]]] = []
        for poly in raw_polys:
            if not isinstance(poly, list) or len(poly) < 3:
                continue
            pts: list[tuple[float, float]] = []
            for pt in poly:
                if (
                    isinstance(pt, (list, tuple))
                    and len(pt) == 2
                    and all(isinstance(v, (int, float)) and math.isfinite(v) for v in pt)
                ):
                    pts.append(
                        (
                            max(0.0, min(float(image.width), float(pt[0]))),
                            max(0.0, min(float(image.height), float(pt[1]))),
                        )
                    )
            if len(pts) >= 3:
                polygons.append(pts)
        if not polygons:
            raise ValueError("SAM2 returned invalid polygon vertices")
        score = body.get("score")
        return polygons, float(score) if isinstance(score, (int, float)) else None


# ---------------------------------------------------------------------------
# Prompts for Agentic Stages
# ---------------------------------------------------------------------------

CAPTION_SYSTEM_PROMPT = """你是一位精确的视觉场景与试题图表分析专家。请仔细观察图像，输出客观、结构化的图像描述，为后续指代 Query 生成与标注留档提供事实依据。
仅输出合法 JSON，不要附带任何解释文字：
{
  "domain": "学科或场景类别（如：物理实验图 / 几何图形 / 室内场景 / 化学装置等）",
  "summary": "用 2-4 句话客观概括图像主体内容、布局和关键细节，不臆造图中不存在的元素",
  "key_objects": ["列出图中可见的关键物体及显著局部部件"],
  "text_labels": ["列出图中实际出现的字母、数字或文字标号；若无文字则为空数组"],
  "spatial_relations": ["列出关键的空间方位、排序和物理状态关系"]
}"""


def _build_query_plan_prompt(
    active_keys: list[QueryTypeKey],
    max_queries: int,
) -> str:
    specs = [QUERY_SPEC_BY_KEY[k] for k in active_keys if k in QUERY_SPEC_BY_KEY]
    lines = [
        f"{i}. `{spec.key}`（{spec.label}）：{spec.description} | 样例：{'、'.join(spec.examples)} | 预期：{spec.expected_output}"
        for i, spec in enumerate(specs, start=1)
    ]
    return f"""你是 Referring Detection & Segmentation 数据集构建专家。请基于图像与已生成的图像描述，规划出一组覆盖多种形式的精炼 Query（总数不超过 {max_queries} 条）。

# 允许的 Query 形式（严格限定在以下范围内）
{chr(10).join(lines)}

# 严格规则
1. 禁止生成废弃类别：不得生成纯「外观属性」状语（如“白色的纱布”）或「功能与常识推理」（如“用来加热的仪器”“最重的小球”）。
2. 每条 Query 必须准确归类到最贴切的 `query_type`，且必须基于图像事实（`no_target` 除外）。
3. 若允许 `spatial`（空间与方位），Query 必须带明确参照物或画面方位。
4. 若允许 `part`（部件级指代），Query 必须明确指向某完整物体的局部部件（如“xx的yy”）。
5. 若允许 `no_target`（无目标 / 拒识），请构造 1-2 条图中实际不存在或属性组合错误的拒识 Query。
6. 图中不适用某种形式（如无几何点/线或无文本标号）时可跳过该形式，不要生造。

# 输出格式（仅输出合法 JSON）
{{
  "queries": [
    {{"query_type": "basic_category", "query": "酒精灯", "hint": "覆盖图中全部酒精灯"}},
    {{"query_type": "part", "query": "酒精灯的灯芯", "hint": "仅分割灯芯部件"}},
    {{"query_type": "no_target", "query": "显微镜", "hint": "图中未出现"}}
  ]
}}"""


def _build_grounding_router_prompt(
    *,
    sam2_available: bool,
    code_exec_available: bool,
    vlm_polygon_available: bool,
) -> str:
    tool_docs = [
        "- `bbox_direct`: 直接使用紧致矩形框。最适合**文本标签（如 U、CHANEL）、矩形相框/画框、流程图方框、表格单元格、规整矩形物体**。",
    ]
    if vlm_polygon_available:
        tool_docs.append(
            "- `vlm_polygon`: 由视觉大模型直接描出多边形轮廓（6–20 个顶点）。最适合**不规则物体、精细局部部件（如灯芯/抱枕/织物/植物）、或语义边界需要模型理解的目标**；若选此项可直接在目标中提供 `polygon` 顶点，或只给 `bbox` 由下一步精细描边。"
        )
    if code_exec_available:
        tool_docs.append(
            "- `code_exec`: 通过安全 Python 几何代码生成精确轮廓或交点。最适合**圆形/椭圆物体（如圆形茶几、烧杯口、圆O）、圆角矩形、正多边形、圆弧/抛物线路径、几何交点**。"
        )
    if sam2_available:
        tool_docs.append(
            "- `sam2_box` / `sam2_point`: 调用 SAM2 分割工具基于 BBox 或正负点提示提取像素级 Mask。最适合**边界复杂的自然照片物体（沙发、椅子、人物、动物、不规则器皿）**。不要对纯文字或简单几何直线滥用 SAM2。"
        )
    tool_docs.extend(
        [
            "- `vlm_point`: 用于 `point` 类 Query，直接给出精确点坐标。",
            "- `vlm_line`: 用于 `line` 类 Query，直接给出 `line_kind` 与有序点列。",
            "- `none`: 用于 `no_target` 拒识类 Query，`targets` 必须为 `[]`。",
        ]
    )

    return f"""你是高精度多模态视觉定位与工具路由专家。给定图像与一组待定位的 Query，请同时完成：
1. 给出准确的归一化定位坐标（`0`–`1000` 整数，使用显式字段名 `x`/`y` 与 `xmin`/`ymin`/`xmax`/`ymax`，`x` 水平左到右，`y` 垂直上到下）。
2. **自主判断**每个目标最合适的分割/几何获取工具（`tool`）及简短理由（`tool_reason`），不要千篇一律全选同一个工具！

# 可用工具清单
{chr(10).join(tool_docs)}

# 输出格式（仅输出合法 JSON，严格保留输入中的 query_id）
{{
  "results": [
    {{
      "query_id": "q1",
      "targets": [
        {{
          "label": "目标名称",
          "tool": "bbox_direct",
          "tool_reason": "规整文本区域直接用最小包围盒最准确",
          "bbox": {{"xmin": 150, "ymin": 200, "xmax": 480, "ymax": 620}}
        }}
      ]
    }}
  ]
}}"""


VLM_POLYGON_SYSTEM_PROMPT = """你是像素级轮廓描边专家。给定图像、目标名称以及其大致 BBox（归一化 0-1000，x 水平左到右，y 垂直上到下），请沿目标真实边缘按顺时针顺序输出 8 到 20 个紧贴轮廓的归一化顶点。
若目标是局部部件（part），严禁把整件物体的其余部分包含进来。
仅输出合法 JSON：
{
  "polygon": [{"x": 160, "y": 210}, {"x": 240, "y": 205}, ...]
}"""


CODE_EXEC_SYSTEM_PROMPT = """你是计算几何与图像标注代码专家。请编写一段极简纯 Python 几何代码，为给定目标生成精确的像素级轮廓/曲线/点坐标，并将结果赋值给变量 `result`。

# 可用内置变量与函数（无需 import，禁止 import）
- `width`: 图像宽度 (float), `height`: 图像高度 (float)
- `bbox`: 目标像素包围盒 `(x1, y1, x2, y2)` 或 `None`
- `math`: 标准 math 模块
- `ellipse_polygon(cx, cy, rx, ry, steps=32, rotation_deg=0)` -> 多边形顶点列表
- `rounded_rect_polygon(x1, y1, x2, y2, radius, steps_per_corner=6)` -> 圆角矩形顶点列表
- `regular_polygon(cx, cy, radius, sides=6, rotation_deg=-90)` -> 正多边形顶点列表
- `arc_points(cx, cy, rx, ry, start_deg, end_deg, steps=24)` -> 圆弧点列
- `bezier_curve([(x0,y0), ...], steps=24)` -> 贝塞尔曲线点列
- `line_intersection(p1, p2, p3, p4)` -> 两直线交点 `(x, y)`
- `bbox_poly(x1, y1, x2, y2)` -> 矩形顶点列表

# 输出要求（仅输出合法 JSON）
`code` 必须把最终结果赋给 `result`，格式为 `{"polygon": [...]}` 或 `{"points": [...], "line_kind": "path"}` 或 `{"point": (x, y)}`：
{
  "code": "x1, y1, x2, y2 = bbox\\ncx, cy = (x1 + x2) / 2, (y1 + y2) / 2\\nresult = {'polygon': ellipse_polygon(cx, cy, (x2 - x1) / 2, (y2 - y1) / 2, 28)}",
  "explanation": "用椭圆方程精确拟合圆形物体轮廓"
}"""


VERIFY_SYSTEM_PROMPT = """你是数据标注质检专家（QA Verifier）。请对照图像审查以下自动标注结果（归一化坐标 0-1000，x 为水平从左到右，y 为垂直从上到下），重点检查：
1. `no_target` 拒识样本是否真的在图中不存在（若实际存在则判定 fail）。
2. `part` 部件级指代是否错框了整个主体（若是则判定 fail 或 warning）。
3. `basic_category` / `spatial` / `ordinal` / `state` / `text_ref` / `point` / `line` 的定位是否准确覆盖对应目标。

仅输出合法 JSON：
{
  "checks": [
    {"query_id": "q1", "verdict": "pass|warning|fail", "reason": "简短原因"}
  ]
}"""


# ---------------------------------------------------------------------------
# Auto-Labeling Harness Orchestrator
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


def _normalize_tool_choice(
    raw: str,
    geometry: QueryGeometry,
    *,
    sam2_available: bool,
    code_exec_available: bool,
    vlm_polygon_available: bool,
) -> SegmentationToolName:
    cleaned = raw.strip().lower()
    if geometry == "none":
        return "none"
    if geometry == "point":
        if cleaned == "code_exec" and code_exec_available:
            return "code_exec"
        return "vlm_point"
    if geometry == "line":
        if cleaned == "code_exec" and code_exec_available:
            return "code_exec"
        return "vlm_line"
    # Regional tools
    if cleaned in ("sam2", "sam", "sam2_box"):
        return "sam2_box" if sam2_available else ("vlm_polygon" if vlm_polygon_available else "bbox_direct")
    if cleaned in ("sam2_point", "sam_point"):
        return "sam2_point" if sam2_available else ("vlm_polygon" if vlm_polygon_available else "bbox_direct")
    if cleaned in ("code_exec", "code", "python"):
        return "code_exec" if code_exec_available else "bbox_direct"
    if cleaned in ("vlm_polygon", "polygon", "doubao_polygon"):
        return "vlm_polygon" if vlm_polygon_available else "bbox_direct"
    if cleaned in ("bbox", "bbox_direct", "rect"):
        return "bbox_direct"
    return "sam2_box" if sam2_available else ("vlm_polygon" if vlm_polygon_available else "bbox_direct")


class AutoLabelHarness:
    """Modular, robust, tool-routing 6-stage auto-labeling harness with cost accounting."""

    def __init__(
        self,
        vlm: RefDetAgent,
        sam2: SegmentationAdapter | None = None,
    ):
        self.vlm = vlm
        self.sam2 = sam2

    @classmethod
    def from_env(
        cls,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        sam2_url: str | None = None,
        sam2_api_key: str | None = None,
    ) -> AutoLabelHarness:
        load_dotenv_files()
        resolved_base = (base_url or os.getenv("REFDET_BASE_URL", "")).strip()
        if not resolved_base:
            raise ValueError("Missing REFDET_BASE_URL configuration")
        resolved_key = (api_key if api_key is not None else os.getenv("REFDET_API_KEY", "")).strip()
        resolved_model = (model or os.getenv("REFDET_MODEL", "gpt-4o")).strip() or "gpt-4o"
        vlm = RefDetAgent(base_url=resolved_base, api_key=resolved_key, model=resolved_model)

        resolved_sam2 = (sam2_url if sam2_url is not None else os.getenv("SAM_SERVICE_URL", "")).strip()
        resolved_sam2_key = (sam2_api_key if sam2_api_key is not None else os.getenv("SAM_API_KEY", "")).strip()
        sam2 = Sam2HttpAdapter(resolved_sam2, resolved_sam2_key) if resolved_sam2 else None
        return cls(vlm=vlm, sam2=sam2)

    async def arun(
        self,
        image_source: str | Path,
        *,
        width: int | None = None,
        height: int | None = None,
        image_name: str | None = None,
        config: HarnessConfig | None = None,
    ) -> HarnessRunResult:
        cfg = config or HarnessConfig()
        pricing = cfg.pricing or load_pricing_from_env()
        usage_calls: list[TokenUsage] = []
        stages: list[StageTrace] = []

        # ----- Stage 1: 图片输入 -----
        t0 = time.perf_counter()
        image = await ingest_image(
            image_source, width=width, height=height, name=image_name
        )
        stages.append(
            StageTrace(
                stage="image_input",
                label="图片输入",
                status="completed",
                duration_ms=int((time.perf_counter() - t0) * 1000),
                summary=f"{image.name} ({image.width} × {image.height})",
                detail={"width": image.width, "height": image.height},
            )
        )

        # ----- Stage 2: 图片描述 -----
        t0 = time.perf_counter()
        description = await self._stage_describe(image, cfg, pricing, usage_calls)
        description_text = description.to_plain_text(image.name)
        stages.append(
            StageTrace(
                stage="image_description",
                label="图片描述",
                status="completed",
                duration_ms=int((time.perf_counter() - t0) * 1000),
                summary=f"[{description.domain}] 识别 {len(description.key_objects)} 个对象、{len(description.text_labels)} 个标号",
                detail={"domain": description.domain},
            )
        )

        # ----- Stage 3: 给出所有 Query -----
        t0 = time.perf_counter()
        active_keys: list[QueryTypeKey] = (
            [k for k in cfg.query_types if k in QUERY_SPEC_BY_KEY]
            if cfg.query_types
            else [s.key for s in QUERY_TYPE_SPECS]
        )
        if not active_keys:
            active_keys = [s.key for s in QUERY_TYPE_SPECS]
        planned_queries = await self._stage_plan_queries(
            image, description, active_keys, cfg, pricing, usage_calls
        )
        stages.append(
            StageTrace(
                stage="query_generation",
                label="给出所有 Query",
                status="completed",
                duration_ms=int((time.perf_counter() - t0) * 1000),
                summary=f"规划 {len(planned_queries)} 条 Query（覆盖 {len({q.query_type for q in planned_queries})} 种形式）",
                detail={
                    "count": len(planned_queries),
                    "types": sorted({q.category for q in planned_queries}),
                },
            )
        )

        # Resolve SAM2 adapter availability before Stage 4 so the model knows what tools exist
        sam2_adapter: SegmentationAdapter | None = self.sam2
        if cfg.enable_sam2 and cfg.sam2_url:
            sam2_adapter = Sam2HttpAdapter(cfg.sam2_url, cfg.sam2_api_key or "")
        if not cfg.enable_sam2:
            sam2_adapter = None

        # ----- Stage 4: 定位 + 模型自主工具决策 -----
        t0 = time.perf_counter()
        grounded_queries = await self._stage_ground_and_route(
            image,
            planned_queries,
            cfg,
            pricing,
            usage_calls,
            sam2_available=sam2_adapter is not None,
        )
        total_targets = sum(len(g.targets) for g in grounded_queries)
        chosen_counts: dict[str, int] = {}
        for g in grounded_queries:
            for t in g.targets:
                chosen_counts[t.chosen_tool] = chosen_counts.get(t.chosen_tool, 0) + 1
        stages.append(
            StageTrace(
                stage="query_grounding",
                label="定位与工具路由决策",
                status="completed",
                duration_ms=int((time.perf_counter() - t0) * 1000),
                summary=f"完成 {len(grounded_queries)} 条 Query 定位与策略规划（{total_targets} 个目标）",
                detail={"targets": total_targets, "chosen_tools": chosen_counts},
            )
        )

        # ----- Stage 5: 多工具执行引擎（SAM2 / 豆包描边 / Python几何代码 / BBox） -----
        t0 = time.perf_counter()
        tool_stats, fallback_count = await self._stage_execute_tools(
            image, grounded_queries, sam2_adapter, cfg, pricing, usage_calls
        )
        tool_summary_parts = [f"{k}:{v}" for k, v in sorted(tool_stats.items()) if v > 0]
        tool_status: Literal["completed", "skipped", "degraded", "failed"] = (
            "degraded" if fallback_count > 0 else "completed"
        )
        stages.append(
            StageTrace(
                stage="tool_segmentation",
                label="多工具分割执行",
                status=tool_status,
                duration_ms=int((time.perf_counter() - t0) * 1000),
                summary=(
                    " · ".join(tool_summary_parts)
                    + (f"（{fallback_count} 处自动回退）" if fallback_count else "")
                    if tool_summary_parts
                    else "无待执行图元工具"
                ),
                detail={"executed_tools": tool_stats, "fallbacks": fallback_count},
            )
        )

        # ----- Stage 6: 自动校验 -----
        t0 = time.perf_counter()
        verified_queries, report = await self._stage_verify(
            image, grounded_queries, cfg, pricing, usage_calls
        )
        stages.append(
            StageTrace(
                stage="verification",
                label="自动校验",
                status="completed" if report.error_count == 0 else "degraded",
                duration_ms=int((time.perf_counter() - t0) * 1000),
                summary=f"通过 {report.valid_queries}/{report.total_queries} 条，警告 {report.warning_count}，剔除 {report.dropped_queries}",
                detail={
                    "valid": report.valid_queries,
                    "warnings": report.warning_count,
                    "errors": report.error_count,
                    "vlm_verified": report.vlm_verified,
                },
            )
        )

        cost_summary = aggregate_cost_summary(usage_calls, pricing)
        elements, expressions = self._to_studio_payload(verified_queries, cfg.color_offset)
        return HarnessRunResult(
            image={
                "id": image.image_id,
                "name": image.name,
                "width": image.width,
                "height": image.height,
            },
            description=description,
            description_text=description_text,
            planned_queries=planned_queries,
            grounded_queries=verified_queries,
            verification=report,
            cost=cost_summary,
            tool_stats=tool_stats,
            stages=stages,
            elements=elements,
            expressions=expressions,
        )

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

    # ----- Internal Stage Implementations -----

    async def _stage_describe(
        self,
        image: ImageInput,
        cfg: HarnessConfig,
        pricing: PricingConfig,
        usage_calls: list[TokenUsage],
    ) -> ImageDescription:
        user_text = "请仔细观察这张图像并输出结构化描述 JSON。"
        if cfg.extra_instruction.strip():
            user_text += f"\n关注重点：{cfg.extra_instruction.strip()}"
        data, _, usages = await self.vlm.achat_json_with_usage(
            CAPTION_SYSTEM_PROMPT,
            user_text,
            image=image.data_url,
            temperature=cfg.temperature,
            stage="图片描述",
            pricing=pricing,
        )
        usage_calls.extend(usages)
        return ImageDescription(
            summary=str(data.get("summary") or "").strip(),
            domain=str(data.get("domain") or "通用图像").strip(),
            key_objects=[str(x).strip() for x in data.get("key_objects", []) if str(x).strip()],
            text_labels=[str(x).strip() for x in data.get("text_labels", []) if str(x).strip()],
            spatial_relations=[
                str(x).strip() for x in data.get("spatial_relations", []) if str(x).strip()
            ],
        )

    async def _stage_plan_queries(
        self,
        image: ImageInput,
        description: ImageDescription,
        active_keys: list[QueryTypeKey],
        cfg: HarnessConfig,
        pricing: PricingConfig,
        usage_calls: list[TokenUsage],
    ) -> list[PlannedQuery]:
        system_prompt = _build_query_plan_prompt(active_keys, cfg.max_queries)
        desc_json = description.model_dump_json(ensure_ascii=False)
        user_text = (
            f"已知该图像的结构化描述如下：\n{desc_json}\n\n"
            f"请结合图像与上述描述，生成最多 {cfg.max_queries} 条覆盖多种形式的 Query JSON。"
        )
        if cfg.extra_instruction.strip():
            user_text += f"\n补充要求：{cfg.extra_instruction.strip()}"
        data, _, usages = await self.vlm.achat_json_with_usage(
            system_prompt,
            user_text,
            image=image.data_url,
            temperature=cfg.temperature,
            stage="生成 Query",
            pricing=pricing,
        )
        usage_calls.extend(usages)
        raw_queries = data.get("queries") if isinstance(data.get("queries"), list) else data.get("items", [])
        planned: list[PlannedQuery] = []
        seen: set[tuple[str, str]] = set()
        allowed_set = set(active_keys)
        for idx, item in enumerate(raw_queries or [], start=1):
            if not isinstance(item, dict):
                continue
            spec = normalize_query_type(str(item.get("query_type") or item.get("category") or ""))
            if spec is None or spec.key not in allowed_set:
                continue
            text = str(item.get("query") or item.get("text") or "").strip()
            if not text:
                continue
            dedup_key = (spec.key, text.lower())
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            planned.append(
                PlannedQuery(
                    query_id=f"q{idx}",
                    query_type=spec.key,
                    category=spec.label,
                    query=text,
                    hint=str(item.get("hint") or "").strip(),
                )
            )
            if len(planned) >= cfg.max_queries:
                break
        return planned

    async def _stage_ground_and_route(
        self,
        image: ImageInput,
        planned: list[PlannedQuery],
        cfg: HarnessConfig,
        pricing: PricingConfig,
        usage_calls: list[TokenUsage],
        *,
        sam2_available: bool,
    ) -> list[GroundedQuery]:
        if not planned:
            return []

        def to_px_xy(y_norm: int, x_norm: int) -> tuple[float, float]:
            return (
                round((x_norm / 1000.0) * image.width, 1),
                round((y_norm / 1000.0) * image.height, 1),
            )

        grounded_by_id: dict[str, list[GroundedTarget]] = {}
        groundable: list[PlannedQuery] = []
        for q in planned:
            if QUERY_SPEC_BY_KEY[q.query_type].geometry == "none":
                grounded_by_id[q.query_id] = []
            else:
                groundable.append(q)

        system_prompt = _build_grounding_router_prompt(
            sam2_available=sam2_available,
            code_exec_available=cfg.enable_code_exec,
            vlm_polygon_available=cfg.enable_vlm_polygon,
        )
        chunk_size = 4
        sem = asyncio.Semaphore(3)
        chunk_usages: list[TokenUsage] = []

        async def ground_chunk(chunk_idx: int, chunk: list[PlannedQuery]) -> None:
            req_list = [
                {
                    "query_id": q.query_id,
                    "query_type": q.query_type,
                    "category": q.category,
                    "query": q.query,
                    "hint": q.hint,
                }
                for q in chunk
            ]
            user_text = (
                "请对以下每一条 Query 进行定位，并自主为每个目标选择最合适的获取工具 `tool`（如 bbox_direct / vlm_polygon / code_exec / sam2_box 等），严格按 query_id 返回 JSON：\n"
                + json.dumps(req_list, ensure_ascii=False)
            )
            async with sem:
                data, _, usages = await self.vlm.achat_json_with_usage(
                    system_prompt,
                    user_text,
                    image=image.data_url,
                    temperature=0.1,
                    stage=f"定位与工具路由 #{chunk_idx + 1}",
                    pricing=pricing,
                )
                chunk_usages.extend(usages)

            raw_results = data.get("results") or data.get("items") or []
            chunk_map = {q.query_id: q for q in chunk}
            for entry in raw_results:
                if not isinstance(entry, dict):
                    continue
                qid = str(entry.get("query_id") or "").strip()
                qspec_item = chunk_map.get(qid)
                if qspec_item is None:
                    continue
                spec = QUERY_SPEC_BY_KEY[qspec_item.query_type]
                if spec.geometry == "none":
                    grounded_by_id[qid] = []
                    continue

                parsed_targets: list[GroundedTarget] = []
                for raw_t in entry.get("targets") or []:
                    if not isinstance(raw_t, dict):
                        continue
                    try:
                        nt = RefDetTarget.model_validate(raw_t)
                    except Exception:
                        continue
                    label = nt.label.strip() or qspec_item.query
                    raw_tool = str(raw_t.get("tool") or "")
                    tool_reason = str(raw_t.get("tool_reason") or "").strip()
                    chosen = _normalize_tool_choice(
                        raw_tool,
                        spec.geometry,
                        sam2_available=sam2_available,
                        code_exec_available=cfg.enable_code_exec,
                        vlm_polygon_available=cfg.enable_vlm_polygon,
                    )
                    inline_code = str(raw_t.get("code") or "").strip() or None

                    if spec.geometry == "point" and nt.point is not None:
                        px, py = to_px_xy(nt.point[0], nt.point[1])
                        parsed_targets.append(
                            GroundedTarget(
                                label=label,
                                geometry="point",
                                point=(px, py),
                                chosen_tool=chosen,
                                executed_tool="vlm_point",
                                tool_reason=tool_reason or "直接定位点坐标",
                                code_snippet=inline_code,
                                segmentation_source="vlm_point",
                            )
                        )
                    elif spec.geometry == "line" and nt.points and len(nt.points) >= 2:
                        px_pts = [to_px_xy(y, x) for y, x in nt.points]
                        lk: LineKind = nt.line_kind or ("path" if len(px_pts) > 2 else "segment")
                        parsed_targets.append(
                            GroundedTarget(
                                label=label,
                                geometry="line",
                                points=px_pts,
                                line_kind=lk,
                                chosen_tool=chosen,
                                executed_tool="vlm_line",
                                tool_reason=tool_reason or "直接定位线路径",
                                code_snippet=inline_code,
                                segmentation_source="vlm_line",
                            )
                        )
                    elif spec.geometry == "region":
                        inline_poly: list[list[tuple[float, float]]] = []
                        box: tuple[float, float, float, float] | None = None
                        if nt.polygon and len(nt.polygon) >= 3:
                            poly_px = [to_px_xy(y, x) for y, x in nt.polygon]
                            inline_poly = [poly_px]
                            xs = [p[0] for p in poly_px]
                            ys = [p[1] for p in poly_px]
                            box = (min(xs), min(ys), max(xs), max(ys))
                        if nt.bbox is not None:
                            y1, x1, y2, x2 = nt.bbox
                            px1, py1 = to_px_xy(y1, x1)
                            px2, py2 = to_px_xy(y2, x2)
                            if px2 > px1 and py2 > py1:
                                box = (px1, py1, px2, py2)
                        if box is None:
                            continue
                        sam_pts: list[dict[str, Any]] = []
                        if isinstance(raw_t.get("sam_points"), list):
                            for sp in raw_t["sam_points"]:
                                if isinstance(sp, dict) and "x" in sp and "y" in sp:
                                    spx, spy = to_px_xy(int(round(float(sp["y"]))), int(round(float(sp["x"]))))
                                    sam_pts.append({"x": spx, "y": spy, "label": 0 if sp.get("label") == 0 else 1})
                        parsed_targets.append(
                            GroundedTarget(
                                label=label,
                                geometry="region",
                                bbox=box,
                                polygons=inline_poly if inline_poly else [_bbox_to_polygon(box)],
                                sam_points=sam_pts,
                                chosen_tool=chosen,
                                executed_tool="vlm_polygon" if inline_poly else "bbox_direct",
                                tool_reason=tool_reason,
                                code_snippet=inline_code,
                                segmentation_source="vlm_polygon" if inline_poly else "bbox_direct",
                            )
                        )
                grounded_by_id[qid] = parsed_targets

        chunks = [
            groundable[i : i + chunk_size]
            for i in range(0, len(groundable), chunk_size)
        ]
        if chunks:
            await asyncio.gather(*(ground_chunk(i, c) for i, c in enumerate(chunks)))
        usage_calls.extend(chunk_usages)

        return [
            GroundedQuery(
                query_id=q.query_id,
                query_type=q.query_type,
                category=q.category,
                query=q.query,
                targets=grounded_by_id.get(q.query_id, []),
            )
            for q in planned
        ]

    async def _stage_execute_tools(
        self,
        image: ImageInput,
        grounded: list[GroundedQuery],
        sam2: SegmentationAdapter | None,
        cfg: HarnessConfig,
        pricing: PricingConfig,
        usage_calls: list[TokenUsage],
    ) -> tuple[dict[str, int], int]:
        """Stage 5: Dispatch each target to the tool selected by the model, with graceful fallbacks."""
        tool_stats: dict[str, int] = {}
        fallback_count = 0
        sem = asyncio.Semaphore(3)
        stage_usages: list[TokenUsage] = []

        async def run_vlm_polygon_tool(g: GroundedQuery, target: GroundedTarget) -> bool:
            if target.bbox is None:
                return False
            # If inline polygon already has > 4 vertices, keep it directly without extra VLM call
            if target.polygons and len(target.polygons[0]) >= 5:
                target.executed_tool = "vlm_polygon"
                target.segmentation_source = "vlm_polygon"
                return True
            x1, y1, x2, y2 = target.bbox
            norm_box = {
                "xmin": round(x1 / image.width * 1000),
                "ymin": round(y1 / image.height * 1000),
                "xmax": round(x2 / image.width * 1000),
                "ymax": round(y2 / image.height * 1000),
            }
            user_text = (
                f"目标 Query：{g.query}（类别：{g.category}，目标名：{target.label}）\n"
                f"参考归一化 BBox：{json.dumps(norm_box)}\n"
                "请沿目标真实边缘输出紧致多边形顶点 JSON。"
            )
            async with sem:
                data, _, usages = await self.vlm.achat_json_with_usage(
                    VLM_POLYGON_SYSTEM_PROMPT,
                    user_text,
                    image=image.data_url,
                    temperature=0.1,
                    stage=f"VLM 轮廓描边 ({target.label[:12]})",
                    pricing=pricing,
                )
                stage_usages.extend(usages)
            raw_poly = data.get("polygon")
            if not isinstance(raw_poly, list) or len(raw_poly) < 3:
                return False
            pts: list[tuple[float, float]] = []
            for p in raw_poly:
                if isinstance(p, dict) and "x" in p and "y" in p:
                    px = max(0.0, min(float(image.width), round(float(p["x"]) / 1000.0 * image.width, 1)))
                    py = max(0.0, min(float(image.height), round(float(p["y"]) / 1000.0 * image.height, 1)))
                    pts.append((px, py))
                elif isinstance(p, (list, tuple)) and len(p) == 2:
                    px = max(0.0, min(float(image.width), round(float(p[0]) / 1000.0 * image.width, 1)))
                    py = max(0.0, min(float(image.height), round(float(p[1]) / 1000.0 * image.height, 1)))
                    pts.append((px, py))
            if len(pts) >= 3 and _polygon_area(pts) >= cfg.min_box_area_px:
                target.polygons = [pts]
                target.executed_tool = "vlm_polygon"
                target.segmentation_source = "vlm_polygon"
                return True
            return False

        async def run_code_exec_tool(g: GroundedQuery, target: GroundedTarget) -> bool:
            code = target.code_snippet
            if not code:
                user_text = (
                    f"目标 Query：{g.query}（类型：{g.category}，目标名：{target.label}）\n"
                    f"图像尺寸：width={image.width}, height={image.height}\n"
                    f"参考像素 BBox：{target.bbox}\n"
                    "请输出纯 Python 几何代码 JSON，将结果赋值给 `result`。"
                )
                async with sem:
                    data, _, usages = await self.vlm.achat_json_with_usage(
                        CODE_EXEC_SYSTEM_PROMPT,
                        user_text,
                        image=image.data_url,
                        temperature=0.1,
                        stage=f"几何代码生成 ({target.label[:12]})",
                        pricing=pricing,
                    )
                    stage_usages.extend(usages)
                code = str(data.get("code") or "").strip()
            if not code:
                return False
            result = execute_geometry_code(
                code, width=image.width, height=image.height, bbox=target.bbox
            )
            target.code_snippet = code
            if target.geometry == "point" and "point" in result:
                target.point = result["point"]
                target.executed_tool = "code_exec"
                target.segmentation_source = "code_exec"
                return True
            if target.geometry == "line" and "points" in result:
                target.points = result["points"]
                if "line_kind" in result:
                    target.line_kind = result["line_kind"]
                target.executed_tool = "code_exec"
                target.segmentation_source = "code_exec"
                return True
            if target.geometry == "region" and "polygons" in result:
                polys = result["polygons"]
                if sum(_polygon_area(p) for p in polys) >= cfg.min_box_area_px:
                    target.polygons = polys
                    target.executed_tool = "code_exec"
                    target.segmentation_source = "code_exec"
                    return True
            return False

        async def process_target(g: GroundedQuery, target: GroundedTarget) -> None:
            nonlocal fallback_count
            tool = target.chosen_tool

            if tool in ("vlm_point", "vlm_line", "none"):
                target.executed_tool = tool
                target.segmentation_source = tool
                return

            if tool == "bbox_direct":
                if target.bbox is not None:
                    target.polygons = [_bbox_to_polygon(target.bbox)]
                target.executed_tool = "bbox_direct"
                target.segmentation_source = "bbox_direct"
                return

            if tool in ("sam2_box", "sam2_point"):
                if sam2 is not None and (target.bbox is not None or target.sam_points):
                    try:
                        pts_prompt = target.sam_points if tool == "sam2_point" else []
                        if tool == "sam2_point" and not pts_prompt and target.bbox is not None:
                            cx = (target.bbox[0] + target.bbox[2]) / 2.0
                            cy = (target.bbox[1] + target.bbox[3]) / 2.0
                            pts_prompt = [{"x": cx, "y": cy, "label": 1}]
                        polys, score = await sam2.segment(
                            image,
                            box=target.bbox if tool == "sam2_box" else None,
                            points=pts_prompt or None,
                        )
                        target.polygons = polys
                        target.sam2_score = score
                        target.executed_tool = tool
                        target.segmentation_source = tool
                        return
                    except Exception:
                        pass
                # Graceful fallback: SAM2 -> vlm_polygon (if enabled) -> bbox_direct
                target.fallback_used = True
                fallback_count += 1
                if cfg.enable_vlm_polygon and target.bbox is not None:
                    try:
                        if await run_vlm_polygon_tool(g, target):
                            return
                    except Exception:
                        pass
                if cfg.fallback_to_bbox and target.bbox is not None:
                    target.polygons = [_bbox_to_polygon(target.bbox)]
                    target.executed_tool = "bbox_direct"
                    target.segmentation_source = "bbox_fallback"
                return

            if tool == "code_exec":
                if cfg.enable_code_exec:
                    try:
                        if await run_code_exec_tool(g, target):
                            return
                    except Exception:
                        pass
                target.fallback_used = True
                fallback_count += 1
                if target.geometry == "region" and target.bbox is not None:
                    target.polygons = [_bbox_to_polygon(target.bbox)]
                    target.executed_tool = "bbox_direct"
                    target.segmentation_source = "bbox_fallback"
                elif target.geometry == "point":
                    target.executed_tool = "vlm_point"
                    target.segmentation_source = "vlm_point"
                elif target.geometry == "line":
                    target.executed_tool = "vlm_line"
                    target.segmentation_source = "vlm_line"
                return

            if tool == "vlm_polygon":
                if cfg.enable_vlm_polygon:
                    try:
                        if await run_vlm_polygon_tool(g, target):
                            return
                    except Exception:
                        pass
                target.fallback_used = True
                fallback_count += 1
                if target.bbox is not None:
                    target.polygons = [_bbox_to_polygon(target.bbox)]
                    target.executed_tool = "bbox_direct"
                    target.segmentation_source = "bbox_fallback"

        tasks = [process_target(g, t) for g in grounded for t in g.targets]
        if tasks:
            await asyncio.gather(*tasks)
        usage_calls.extend(stage_usages)

        for g in grounded:
            for t in g.targets:
                tool_stats[t.executed_tool] = tool_stats.get(t.executed_tool, 0) + 1
        return tool_stats, fallback_count

    async def _stage_verify(
        self,
        image: ImageInput,
        grounded: list[GroundedQuery],
        cfg: HarnessConfig,
        pricing: PricingConfig,
        usage_calls: list[TokenUsage],
    ) -> tuple[list[GroundedQuery], VerificationReport]:
        issues: list[VerificationIssue] = []
        failed_ids: set[str] = set()
        img_area = float(image.width * image.height)

        for g in grounded:
            spec = QUERY_SPEC_BY_KEY[g.query_type]
            if spec.key == "no_target":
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
                        message=f"「{g.category}」类 Query 未定位到有效目标",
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
                    poly_area = sum(_polygon_area(p) for p in t.polygons)
                    if not t.polygons or poly_area < cfg.min_box_area_px:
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
                    if spec.key == "part" and (poly_area / img_area) > 0.75:
                        issues.append(
                            VerificationIssue(
                                query_id=g.query_id,
                                query=g.query,
                                severity="warning",
                                code="PART_TOO_LARGE",
                                message="部件级指代面积占全图超过 75%，请复核是否误框整件物体",
                            )
                        )
                    valid_targets.append(t)

            g.targets = valid_targets
            if not g.targets:
                failed_ids.add(g.query_id)

        vlm_verified = False
        if cfg.enable_vlm_verify and grounded:
            candidates = [g for g in grounded if g.query_id not in failed_ids]
            if candidates:
                summary_rows = []
                for g in candidates:
                    norm_targets = []
                    for t in g.targets:
                        if t.point is not None:
                            norm_targets.append(
                                {
                                    "tool": t.executed_tool,
                                    "point": {
                                        "x": round(t.point[0] / image.width * 1000),
                                        "y": round(t.point[1] / image.height * 1000),
                                    },
                                }
                            )
                        elif t.points is not None:
                            norm_targets.append(
                                {
                                    "tool": t.executed_tool,
                                    "line_kind": t.line_kind,
                                    "points": [
                                        {
                                            "x": round(px / image.width * 1000),
                                            "y": round(py / image.height * 1000),
                                        }
                                        for px, py in t.points
                                    ],
                                }
                            )
                        elif t.bbox is not None:
                            x1, y1, x2, y2 = t.bbox
                            norm_targets.append(
                                {
                                    "tool": t.executed_tool,
                                    "bbox": {
                                        "xmin": round(x1 / image.width * 1000),
                                        "ymin": round(y1 / image.height * 1000),
                                        "xmax": round(x2 / image.width * 1000),
                                        "ymax": round(y2 / image.height * 1000),
                                    },
                                }
                            )
                    summary_rows.append(
                        {
                            "query_id": g.query_id,
                            "query_type": g.query_type,
                            "category": g.category,
                            "query": g.query,
                            "targets": norm_targets,
                        }
                    )
                try:
                    vdata, _, usages = await self.vlm.achat_json_with_usage(
                        VERIFY_SYSTEM_PROMPT,
                        "请逐条核验以下标注结果：\n"
                        + json.dumps(summary_rows, ensure_ascii=False),
                        image=image.data_url,
                        temperature=0.0,
                        stage="VLM 语义校验",
                        pricing=pricing,
                    )
                    usage_calls.extend(usages)
                    vlm_verified = True
                    by_id = {g.query_id: g for g in candidates}
                    for chk in vdata.get("checks") or []:
                        if not isinstance(chk, dict):
                            continue
                        qid = str(chk.get("query_id") or "")
                        verdict = str(chk.get("verdict") or "pass").lower()
                        reason = str(chk.get("reason") or "").strip()
                        if qid not in by_id:
                            continue
                        if verdict == "fail":
                            failed_ids.add(qid)
                            issues.append(
                                VerificationIssue(
                                    query_id=qid,
                                    query=by_id[qid].query,
                                    severity="error",
                                    code="VLM_CHECK_FAILED",
                                    message=reason or "VLM 语义复核未通过",
                                )
                            )
                        elif verdict == "warning":
                            issues.append(
                                VerificationIssue(
                                    query_id=qid,
                                    query=by_id[qid].query,
                                    severity="warning",
                                    code="VLM_CHECK_WARNING",
                                    message=reason or "VLM 复核提示需人工确认",
                                )
                            )
                except Exception as exc:
                    issues.append(
                        VerificationIssue(
                            query_id="_vlm",
                            query="VLM 复核",
                            severity="warning",
                            code="VLM_VERIFY_SKIPPED",
                            message=f"VLM 语义复核执行失败，保留规则校验结果：{exc}",
                        )
                    )

        kept = (
            [g for g in grounded if g.query_id not in failed_ids]
            if cfg.drop_failed
            else grounded
        )
        error_count = sum(1 for i in issues if i.severity == "error")
        warning_count = sum(1 for i in issues if i.severity == "warning")
        report = VerificationReport(
            passed=error_count == 0,
            total_queries=len(grounded),
            valid_queries=len(kept),
            dropped_queries=len(grounded) - len(kept),
            warning_count=warning_count,
            error_count=error_count,
            vlm_verified=vlm_verified,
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
                    for poly in target.polygons:
                        if len(poly) >= 3:
                            shapes.append(
                                {
                                    "kind": "polygon",
                                    "operation": "add",
                                    "points": [{"x": x, "y": y} for x, y in poly],
                                }
                            )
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


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


async def _run_cli() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Grounding Studio Agentic 6-Stage Auto-Labeling Harness"
    )
    parser.add_argument("input", help="Image file path or directory of images")
    parser.add_argument("--output", "-o", default="", help="Output path for project.json")
    parser.add_argument("--description-out", default="", help="Output path for saved image description .txt")
    parser.add_argument("--trace", default="", help="Output path for full pipeline trace JSON")
    parser.add_argument("--project-name", default="自动标注项目")
    parser.add_argument("--max-queries", type=int, default=14)
    parser.add_argument("--sam2-url", default=None)
    parser.add_argument("--no-sam2", action="store_true")
    parser.add_argument("--no-code-exec", action="store_true")
    parser.add_argument("--no-vlm-polygon", action="store_true")
    parser.add_argument("--vlm-verify", action="store_true")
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

    harness = AutoLabelHarness.from_env(sam2_url=args.sam2_url)
    cfg = HarnessConfig(
        max_queries=args.max_queries,
        enable_sam2=not args.no_sam2,
        enable_code_exec=not args.no_code_exec,
        enable_vlm_polygon=not args.no_vlm_polygon,
        sam2_url=args.sam2_url,
        enable_vlm_verify=args.vlm_verify,
        extra_instruction=args.instruction,
    )

    traces: list[dict[str, Any]] = []
    studio_images: list[dict[str, Any]] = []
    desc_blocks: list[str] = []
    total_cost = 0.0

    for path in image_paths:
        print(f"[Harness] Processing {path.name} ...", flush=True)
        ingested = await ingest_image(path)
        res = await harness.arun(path, config=cfg)
        traces.append(res.model_dump())
        studio_images.append(res.to_studio_image_record(ingested.data_url))
        desc_blocks.append(res.description_text)
        total_cost += res.cost.total_cost
        for st in res.stages:
            print(f"  - {st.label} [{st.status}] ({st.duration_ms}ms): {st.summary}", flush=True)
        print(
            f"  => elements={len(res.elements)}, expressions={len(res.expressions)}, "
            f"valid={res.verification.valid_queries}/{res.verification.total_queries}, "
            f"cost=¥{res.cost.total_cost:.4f} (in:{res.cost.uncached_input_tokens} hit:{res.cost.cached_tokens} out:{res.cost.completion_tokens})",
            flush=True,
        )

    if args.trace:
        trace_path = Path(args.trace)
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        trace_path.write_text(
            json.dumps(traces if len(traces) > 1 else traces[0], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[Harness] Saved trace to {trace_path}", flush=True)

    desc_out = args.description_out or (
        str(Path(args.output).with_suffix(".description.txt")) if args.output else ""
    )
    if desc_out:
        dp = Path(desc_out)
        dp.parent.mkdir(parents=True, exist_ok=True)
        dp.write_text("\n\n---\n\n".join(desc_blocks) + "\n", encoding="utf-8")
        print(f"[Harness] Saved image description text to {dp}", flush=True)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        project = {
            "version": 1,
            "name": args.project_name,
            "images": studio_images,
        }
        out_path.write_text(
            json.dumps(project, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[Harness] Saved Grounding Studio project to {out_path} (total cost: ¥{total_cost:.4f})", flush=True)


if __name__ == "__main__":
    asyncio.run(_run_cli())
