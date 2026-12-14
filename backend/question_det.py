"""Multi-Page Fine-Grained Question Detection & Relation-Graph Auto-Labeling Engine.

Implements Question Detection Standard v1.0 for Grounding Studio (`feature-question-det`):
- Polygon-first geometry (`polygon_norm` 0..1000 & `polygon_px`, plus tight `bbox`)
- Dual identity fields:
  * `q_label`: non-unique display label (`Q1`, `Q2(1)`, `Q5-1`, `M1`, `H2`, `E1`, ...)
  * `bind_id`: globally unique logical binding ID across columns, detached figures, and pages
  * `root_bind_id` & `parent_bind_id`: hierarchy & macro bundle anchors
- 13 fine-grained categories covering questions, stems, sub-questions, continuations, options,
  figures, tables, shared stems/figures/tables (reading/cloze/material), split handwritten answers,
  worked examples, and printed solutions.
- Explicit relation graph (`part_of`, `continuation_of`, `sub_question_of`, `uses_shared_stem`,
  `uses_shared_figure`, `figure_of`, `handwriting_of`, `solution_of`).
- Explicit completeness state machine (`complete`, `incomplete_head`, `incomplete_tail`,
  `incomplete_cropped`, `incomplete_missing_ref`, `incomplete_orphan_figure`, `incomplete_occluded`).
- Dual-mode Pillow renderer:
  * Macro Overview Grid (`overview_grid.jpg`): reference-style multi-page contact sheet
  * Fine-Grained Grid (`overview_fine_grid.jpg`): every sub-question, shared stem, figure & handwriting polygon
- 5-stage closed-loop multi-page VLM pipeline with deterministic validation, visual self-repair,
  sliding-window cross-page stitching (with skipped-page anti-hallucination guard), and Grounding
  Studio `Project v1` conversion.
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import math
import os
import re
import time
import uuid
from collections import defaultdict
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from core.geometry import polygon_self_intersects
from core.image_io import ImageInput, ingest_image
from core.rendering import (
    LabelPlacer,
    draw_wrapped_footer,
    hex_to_rgb as _core_hex_to_rgb,
    load_font as _core_load_font,
    open_pil_image as _core_open_pil_image,
    pil_to_data_url as _core_pil_to_data_url,
)
from refdet import (
    CostSummary,
    PricingConfig,
    RefDetAgent,
    TokenUsage,
    _extract_json_payload,
    aggregate_cost_summary,
    compute_token_usage,
    load_dotenv_files,
    resolve_pricing_for_model,
)
from services.base import ImageSource

load_dotenv_files()

try:
    from PIL import Image, ImageDraw, ImageFont, ImageOps
except ImportError:  # pragma: no cover
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]
    ImageFont = None  # type: ignore[assignment]
    ImageOps = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# 1. Formal Taxonomy & Schema Definitions (v1.0)
# ---------------------------------------------------------------------------

QUESTION_DET_SCHEMA_VERSION = "1.0"

RegionCategory = Literal[
    "question",
    "question_stem",
    "sub_question",
    "continuation",
    "options",
    "figure",
    "table",
    "shared_stem",
    "shared_figure",
    "shared_table",
    "handwritten_answer",
    "example_question",
    "printed_solution",
]

RelationType = Literal[
    "part_of",
    "continuation_of",
    "sub_question_of",
    "uses_shared_stem",
    "uses_shared_figure",
    "figure_of",
    "handwriting_of",
    "solution_of",
]

CompletenessStatus = Literal[
    "complete",
    "incomplete_head",
    "incomplete_tail",
    "incomplete_cropped",
    "incomplete_missing_ref",
    "incomplete_orphan_figure",
    "incomplete_occluded",
]

LayoutType = Literal[
    "single_column",
    "double_column",
    "triple_column",
    "mixed",
    "double_spread",
    "non_question",
]

EntityKind = Literal[
    "question",
    "sub_question",
    "shared_material",
    "handwritten_answer",
    "example_question",
    "printed_solution",
]

ClippedEdge = Literal["top", "bottom", "left", "right"]

# Reference-style vivid high-contrast palette (matches Page 0-5 sample colors)
QUESTION_PALETTE: tuple[str, ...] = (
    "#ea580c",  # Orange (Q1)
    "#2563eb",  # Blue (Q2)
    "#16a34a",  # Green (Q3)
    "#9333ea",  # Purple (Q4)
    "#dc2626",  # Red (Q5)
    "#0284c7",  # Cyan (Q6)
    "#7c3aed",  # Violet (Q7)
    "#84a90c",  # Olive (Q8)
    "#e11d48",  # Coral/Rose (Q9)
    "#0d9488",  # Teal
    "#d97706",  # Amber
    "#4f46e5",  # Indigo
)

SHARED_MATERIAL_PALETTE: tuple[str, ...] = (
    "#0f766e",  # Deep Optical Teal
    "#0369a1",  # Ocean Blue
    "#b45309",  # Warm Ochre
    "#6d28d9",  # Deep Violet
)

HANDWRITING_COLOR = "#d97706"
EXAMPLE_COLOR = "#0891b2"
SOLUTION_COLOR = "#64748b"


class CategorySpec(BaseModel):
    key: RegionCategory
    label: str
    short_tag: str
    group: Literal["question", "material", "auxiliary", "handwriting", "example"]
    border_style: Literal["solid", "dashed", "dotted"] = "solid"
    description: str


CATEGORY_SPECS: tuple[CategorySpec, ...] = (
    CategorySpec(
        key="question",
        label="独立题目",
        short_tag="题",
        group="question",
        border_style="solid",
        description="无拆分子小题的完整单题正文/选项（或主块）",
    ),
    CategorySpec(
        key="question_stem",
        label="大题引导题干",
        short_tag="题干",
        group="question",
        border_style="solid",
        description="包含多个小题 (1)(2)(3) 的大题公共引导题干与已知条件",
    ),
    CategorySpec(
        key="sub_question",
        label="小题",
        short_tag="小题",
        group="question",
        border_style="solid",
        description="大题下的独立小题 (1)(2)(3) 或完形填空/阅读理解的独立小题",
    ),
    CategorySpec(
        key="continuation",
        label="续接文本",
        short_tag="续",
        group="question",
        border_style="solid",
        description="跨栏或跨页延续的正文/选项续段",
    ),
    CategorySpec(
        key="options",
        label="独立选项区",
        short_tag="选项",
        group="question",
        border_style="solid",
        description="与题干分离排版的 A/B/C/D 选项区域",
    ),
    CategorySpec(
        key="figure",
        label="独立/分离配图",
        short_tag="图",
        group="auxiliary",
        border_style="solid",
        description="题目配图（含并排图带、跨栏分离图、子图及图题 caption）",
    ),
    CategorySpec(
        key="table",
        label="独立/分离表格",
        short_tag="表",
        group="auxiliary",
        border_style="solid",
        description="独立或分离排布的题目数据表",
    ),
    CategorySpec(
        key="shared_stem",
        label="公共题干/材料",
        short_tag="公干",
        group="material",
        border_style="dashed",
        description="多题共享的阅读短文、完形短文、案例材料或共同前提条件",
    ),
    CategorySpec(
        key="shared_figure",
        label="共用配图",
        short_tag="公图",
        group="material",
        border_style="dashed",
        description="多题共用的配图（如 第4~5题图、共用地图/电路图）",
    ),
    CategorySpec(
        key="shared_table",
        label="共用表格",
        short_tag="公表",
        group="material",
        border_style="dashed",
        description="多题共用的统计表或实验数据表",
    ),
    CategorySpec(
        key="handwritten_answer",
        label="手写解答",
        short_tag="手写",
        group="handwriting",
        border_style="dotted",
        description="学生手写填空、括号答案、证明过程或辅助线，绑定到所答的最小题目，排除教师批改符号",
    ),
    CategorySpec(
        key="example_question",
        label="例题/典例",
        short_tag="例题",
        group="example",
        border_style="solid",
        description="教辅中的【例1】/典例精析题干",
    ),
    CategorySpec(
        key="printed_solution",
        label="印刷解析/答案",
        short_tag="解析",
        group="example",
        border_style="dashed",
        description="例题配套的印刷体【解析】/【解答】/【答案】/【思路点拨】",
    ),
)

CATEGORY_SPEC_MAP: dict[str, CategorySpec] = {spec.key: spec for spec in CATEGORY_SPECS}

RELATION_SPECS: tuple[dict[str, str], ...] = (
    {"key": "part_of", "label": "同实体碎片", "description": "跨栏/跨页/分离块归属于同一逻辑实体"},
    {"key": "continuation_of", "label": "跨栏/跨页续接", "description": "后段文本/选项接续前段内容"},
    {"key": "sub_question_of", "label": "小题归属", "description": "小题 (1)(2) 归属于所属大题题干"},
    {"key": "uses_shared_stem", "label": "引用公共题干", "description": "题目/完形子题引用公共题干或阅读材料"},
    {"key": "uses_shared_figure", "label": "引用共用图表", "description": "题目引用多题共用配图或共用表格"},
    {"key": "figure_of", "label": "配图归属", "description": "独立/分离配图或表格归属于对应题目或小题"},
    {"key": "handwriting_of", "label": "手写解答归属", "description": "学生手写解答归属于对应题目或小题"},
    {"key": "solution_of", "label": "印刷解析归属", "description": "印刷解析/答案归属于对应例题"},
)

COMPLETENESS_SPECS: tuple[dict[str, str], ...] = (
    {"key": "complete", "label": "完整", "description": "题目内容完整无缺损"},
    {"key": "incomplete_head", "label": "残缺·缺头", "description": "首页顶部残头或中间缺页导致的无头续段"},
    {"key": "incomplete_tail", "label": "残缺·缺尾", "description": "末页底部未完或中间缺页导致的无尾起题"},
    {"key": "incomplete_cropped", "label": "残缺·边缘裁切", "description": "图像边缘裁切导致题干/选项/配图不完整"},
    {"key": "incomplete_missing_ref", "label": "残缺·缺引用图/材", "description": "提及如图或上文但全序列未找到对应图或公共材料"},
    {"key": "incomplete_orphan_figure", "label": "残缺·孤立配图", "description": "存在无主配图，全序列缺少对应题目正文"},
    {"key": "incomplete_occluded", "label": "残缺·遮挡/模糊", "description": "手指、折角、强反光或糊图导致局部不可读"},
)

SHARED_CATEGORIES: set[str] = {"shared_stem", "shared_figure", "shared_table"}
AUXILIARY_CATEGORIES: set[str] = {"figure", "table"}
QUESTION_TEXT_CATEGORIES: set[str] = {
    "question",
    "question_stem",
    "sub_question",
    "continuation",
    "options",
    "example_question",
}


def get_question_det_schema() -> dict[str, Any]:
    """Return complete schema metadata for API/UI/Plugin consumption."""
    return {
        "schema_version": QUESTION_DET_SCHEMA_VERSION,
        "categories": [spec.model_dump() for spec in CATEGORY_SPECS],
        "relations": list(RELATION_SPECS),
        "completeness_statuses": list(COMPLETENESS_SPECS),
        "policy_defaults": QuestionDetPolicy().model_dump(),
    }


# ---------------------------------------------------------------------------
# 2. Core Pydantic Models
# ---------------------------------------------------------------------------


class QuestionDetPolicy(BaseModel):
    split_sub_questions: bool = True
    split_handwriting: bool = True
    include_examples: bool = True
    include_printed_solutions: bool = True
    split_shared_materials: bool = True
    split_cloze_items: bool = True
    enable_cross_page: bool = True
    fragment_order_rule: Literal["reference_hybrid", "logical_first", "spatial"] = "reference_hybrid"
    macro_include_handwriting: bool = True


class RegionAnnotation(BaseModel):
    region_id: str
    page_index: int = Field(ge=0)
    q_label: str = Field(min_length=1, description="非唯一展示标签，如 Q1 / Q2(1) / Q5-1 / M1 / H2 / E1")
    bind_id: str = Field(min_length=1, description="全局唯一绑定 ID，用于跨栏/跨页/关系关联")
    root_bind_id: str = Field(default="", description="顶层逻辑题/公共材料绑定 ID（用于配色与 Macro 聚合）")
    parent_bind_id: str | None = None
    category: RegionCategory = "question"
    geometry_type: Literal["polygon"] = "polygon"
    polygon_norm: list[tuple[float, float]] = Field(min_length=3)
    polygon_px: list[tuple[float, float]] = Field(default_factory=list)
    bbox_norm: tuple[int, int, int, int] = (0, 0, 1, 1)
    bbox_px: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    part_index: int = Field(default=1, ge=1)
    part_total: int = Field(default=1, ge=1)
    column_index: int = Field(default=0, ge=0)
    printed_no: str | None = None
    figure_caption: str | None = None
    shared_scope_hint: str | None = None
    completeness: CompletenessStatus = "complete"
    incomplete_reason: str | None = None
    clipped_edges: list[ClippedEdge] = Field(default_factory=list)
    missing_refs: list[str] = Field(default_factory=list)
    starts_mid_sentence: bool = False
    ends_incomplete: bool = False
    first_line_snippet: str = ""
    last_line_snippet: str = ""
    color: str = "#2563eb"
    confidence: float | None = None
    raw_coord_clamped: bool = False


class RelationEdge(BaseModel):
    relation_id: str
    type: RelationType
    source_bind_id: str
    target_bind_id: str
    source_region_id: str | None = None
    target_region_id: str | None = None
    cross_page: bool = False
    note: str = ""


class LogicalEntity(BaseModel):
    bind_id: str
    root_bind_id: str
    parent_bind_id: str | None = None
    q_label: str
    entity_kind: EntityKind
    primary_category: RegionCategory
    printed_no: str | None = None
    section_title: str | None = None
    color: str = "#2563eb"
    page_indices: list[int] = Field(default_factory=list)
    is_cross_page: bool = False
    is_cross_column: bool = False
    has_detached_figure: bool = False
    has_handwriting: bool = False
    sub_question_bind_ids: list[str] = Field(default_factory=list)
    shared_material_bind_ids: list[str] = Field(default_factory=list)
    handwriting_bind_ids: list[str] = Field(default_factory=list)
    figure_region_ids: list[str] = Field(default_factory=list)
    solution_bind_ids: list[str] = Field(default_factory=list)
    completeness: CompletenessStatus = "complete"
    incomplete_reason: str | None = None
    region_refs: list[dict[str, Any]] = Field(default_factory=list)
    first_line_snippet: str = ""
    last_line_snippet: str = ""


class PageAnnotation(BaseModel):
    review_status: Literal["pending", "annotating", "done"] = "annotating"
    page_index: int = Field(ge=0)
    image_id: str
    image_name: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    printed_page_no: str | None = None
    layout_type: LayoutType = "double_column"
    column_splits_norm: list[int] = Field(default_factory=list)
    section_titles: list[str] = Field(default_factory=list)
    regions: list[RegionAnnotation] = Field(default_factory=list)


class MacroDisplayBox(BaseModel):
    box_id: str
    page_index: int = Field(ge=0)
    root_bind_id: str
    q_label: str
    display_tag: str
    entity_kind: EntityKind
    part_index: int = 1
    part_total: int = 1
    bbox_norm: tuple[int, int, int, int]
    bbox_px: tuple[float, float, float, float]
    polygon_norm: list[tuple[float, float]]
    polygon_px: list[tuple[float, float]]
    color: str
    border_style: Literal["solid", "dashed", "dotted"] = "solid"
    is_cross_page: bool = False
    cross_page_hint: str | None = None
    completeness: CompletenessStatus = "complete"
    region_ids: list[str] = Field(default_factory=list)
    linked_shared_labels: list[str] = Field(default_factory=list)
    column_index: int = 0


class QuestionDetectionDocument(BaseModel):
    schema_version: str = QUESTION_DET_SCHEMA_VERSION
    document_id: str
    document_name: str
    policy: QuestionDetPolicy = Field(default_factory=QuestionDetPolicy)
    pages: list[PageAnnotation] = Field(default_factory=list)
    entities: list[LogicalEntity] = Field(default_factory=list)
    relations: list[RelationEdge] = Field(default_factory=list)
    macro_boxes: list[MacroDisplayBox] = Field(default_factory=list)


class QuestionDetValidationIssue(BaseModel):
    severity: Literal["error", "warning"]
    code: str
    page_index: int | None = None
    region_id: str | None = None
    bind_id: str | None = None
    bbox_norm: tuple[int, int, int, int] | None = None
    message: str


class QuestionDetValidationReport(BaseModel):
    passed: bool
    error_count: int
    warning_count: int
    total_pages: int
    total_regions: int
    total_entities: int
    total_relations: int
    cross_page_entities: int
    incomplete_entities: int
    issues: list[QuestionDetValidationIssue] = Field(default_factory=list)


class QuestionDetConfig(BaseModel):
    policy: QuestionDetPolicy = Field(default_factory=QuestionDetPolicy)
    extra_instruction: str = ""
    max_repair_turns: int = Field(default=1, ge=0, le=3)
    concurrency: int = Field(default=2, ge=1, le=6)
    max_cost_cny: float = Field(default=3.0, ge=0.05, le=100.0)
    always_verify_page_boundaries: bool = False
    enable_pixel_audit: bool = True
    verifier_model: str | None = None
    render_crops: bool = False
    temperature: float = Field(default=0.1, ge=0.0, le=1.0)


class QuestionDetStageTrace(BaseModel):
    stage: str
    label: str
    status: Literal["completed", "skipped", "degraded", "failed"] = "completed"
    duration_ms: int = 0
    summary: str = ""


class QuestionDetRunResult(BaseModel):
    document: QuestionDetectionDocument
    validation: QuestionDetValidationReport
    overview_macro_image: str | None = None
    overview_fine_image: str | None = None
    page_macro_images: list[str | None] = Field(default_factory=list)
    page_fine_images: list[str | None] = Field(default_factory=list)
    studio_project: dict[str, Any] = Field(default_factory=dict)
    stages: list[QuestionDetStageTrace] = Field(default_factory=list)
    repair_count: int = 0
    cross_page_decisions: list[dict[str, Any]] = Field(default_factory=list)
    cost: CostSummary | None = None


# ---------------------------------------------------------------------------
# 3. Geometry & Layout Utilities (Pure Python + Pillow)
# ---------------------------------------------------------------------------


def bbox_to_polygon(bbox: tuple[float, float, float, float] | list[float]) -> list[tuple[float, float]]:
    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]


def clamp_polygon_norm(points: list[tuple[float, float]] | list[list[float]]) -> list[tuple[float, float]]:
    cleaned: list[tuple[float, float]] = []
    for pt in points:
        if len(pt) < 2:
            continue
        x = max(0.0, min(1000.0, float(pt[0])))
        y = max(0.0, min(1000.0, float(pt[1])))
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        pt_t = (round(x, 2), round(y, 2))
        if not cleaned or cleaned[-1] != pt_t:
            cleaned.append(pt_t)
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1]:
        cleaned.pop()
    return cleaned


def polygon_to_bbox_norm(poly: list[tuple[float, float]]) -> tuple[int, int, int, int]:
    if not poly:
        return (0, 0, 1, 1)
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    x1 = max(0, min(999, int(math.floor(min(xs)))))
    y1 = max(0, min(999, int(math.floor(min(ys)))))
    x2 = max(x1 + 1, min(1000, int(math.ceil(max(xs)))))
    y2 = max(y1 + 1, min(1000, int(math.ceil(max(ys)))))
    return (x1, y1, x2, y2)


def norm_polygon_to_px(
    poly_norm: list[tuple[float, float]], width: int, height: int
) -> list[tuple[float, float]]:
    return [
        (round(x / 1000.0 * width, 1), round(y / 1000.0 * height, 1))
        for x, y in poly_norm
    ]


def norm_bbox_to_px(
    bbox_norm: tuple[int, int, int, int], width: int, height: int
) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = bbox_norm
    return (
        round(x1 / 1000.0 * width, 1),
        round(y1 / 1000.0 * height, 1),
        round(x2 / 1000.0 * width, 1),
        round(y2 / 1000.0 * height, 1),
    )


def polygon_area(poly: list[tuple[float, float]]) -> float:
    if len(poly) < 3:
        return 0.0
    total = 0.0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        total += x1 * y2 - x2 * y1
    return abs(total) * 0.5


def bbox_area(b: tuple[int, int, int, int] | tuple[float, float, float, float]) -> float:
    return max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))


def bbox_intersection_area(
    a: tuple[int, int, int, int] | tuple[float, float, float, float],
    b: tuple[int, int, int, int] | tuple[float, float, float, float],
) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return (ix2 - ix1) * (iy2 - iy1)


def is_rect_polygon(poly: list[tuple[float, float]], bbox: tuple[int, int, int, int]) -> bool:
    if len(poly) != 4:
        return False
    b_area = bbox_area(bbox)
    if b_area <= 0:
        return True
    return abs(polygon_area(poly) - b_area) / b_area < 0.04


def polygon_overlap_metrics(
    poly_a: list[tuple[float, float]],
    bbox_a: tuple[int, int, int, int],
    poly_b: list[tuple[float, float]],
    bbox_b: tuple[int, int, int, int],
) -> tuple[float, float]:
    """Return (iou, overlap_over_min_area) in 0..1, supporting arbitrary non-convex polygons."""
    b_inter = bbox_intersection_area(bbox_a, bbox_b)
    if b_inter <= 0:
        return (0.0, 0.0)
    if is_rect_polygon(poly_a, bbox_a) and is_rect_polygon(poly_b, bbox_b):
        area_a = max(1.0, bbox_area(bbox_a))
        area_b = max(1.0, bbox_area(bbox_b))
        union = area_a + area_b - b_inter
        return (b_inter / max(1.0, union), b_inter / min(area_a, area_b))

    if Image is None or ImageDraw is None:
        area_a = max(1.0, polygon_area(poly_a))
        area_b = max(1.0, polygon_area(poly_b))
        inter = min(b_inter, area_a, area_b)
        return (inter / max(1.0, area_a + area_b - inter), inter / min(area_a, area_b))

    # Fast local raster intersection inside the union bbox (accurate for concave/L-shaped polygons)
    ux1 = min(bbox_a[0], bbox_b[0])
    uy1 = min(bbox_a[1], bbox_b[1])
    ux2 = max(bbox_a[2], bbox_b[2])
    uy2 = max(bbox_a[3], bbox_b[3])
    span = max(1.0, float(max(ux2 - ux1, uy2 - uy1)))
    grid = 200
    scale = (grid - 2) / span

    def _raster(poly: list[tuple[float, float]]) -> bytes:
        img = Image.new("L", (grid, grid), 0)
        pts = [((x - ux1) * scale + 1.0, (y - uy1) * scale + 1.0) for x, y in poly]
        ImageDraw.Draw(img).polygon(pts, fill=255)
        return img.tobytes()

    ba = _raster(poly_a)
    bb = _raster(poly_b)
    cnt_a = 0
    cnt_b = 0
    cnt_inter = 0
    for pa, pb in zip(ba, bb):
        if pa:
            cnt_a += 1
        if pb:
            cnt_b += 1
        if pa and pb:
            cnt_inter += 1
    if cnt_a == 0 or cnt_b == 0:
        return (0.0, 0.0)
    union = cnt_a + cnt_b - cnt_inter
    return (cnt_inter / max(1, union), cnt_inter / min(cnt_a, cnt_b))


def sync_region_geometry(region: RegionAnnotation, width: int, height: int) -> RegionAnnotation:
    """Ensure polygon_norm, polygon_px, bbox_norm, bbox_px are strictly synchronized."""
    poly = clamp_polygon_norm(region.polygon_norm)
    if len(poly) < 3:
        poly = bbox_to_polygon(region.bbox_norm)
    bbox_n = polygon_to_bbox_norm(poly)
    region.polygon_norm = poly
    region.bbox_norm = bbox_n
    region.polygon_px = norm_polygon_to_px(poly, width, height)
    region.bbox_px = norm_bbox_to_px(bbox_n, width, height)
    if not region.root_bind_id:
        region.root_bind_id = region.bind_id
    return region


def detect_clipped_edges(bbox_norm: tuple[int, int, int, int], margin: int = 4) -> list[ClippedEdge]:
    edges: list[ClippedEdge] = []
    if bbox_norm[0] <= margin:
        edges.append("left")
    if bbox_norm[1] <= margin:
        edges.append("top")
    if bbox_norm[2] >= 1000 - margin:
        edges.append("right")
    if bbox_norm[3] >= 1000 - margin:
        edges.append("bottom")
    return edges


def analyze_page_layout_prior(image: ImageSource) -> dict[str, Any]:
    """Lightweight pure-Pillow column-gutter & double-spread layout prior."""
    aspect = round(image.width / max(1, image.height), 3)
    suggested_layout: LayoutType = "double_spread" if aspect >= 1.18 else "double_column"
    column_splits: list[int] = []

    if Image is not None and "," in image.data_url:
        try:
            raw = base64.b64decode(image.data_url.split(",", 1)[1])
            im = Image.open(io.BytesIO(raw)).convert("L")
            tw = 240
            th = max(60, int(round(im.height * (tw / max(1, im.width)))))
            small = im.resize((tw, th), Image.Resampling.BILINEAR)
            pixels = list(small.tobytes())
            # Ignore top 10% header and bottom 8% footer
            y_start = int(th * 0.12)
            y_end = int(th * 0.90)
            # Adaptive ink threshold (ignore light bleed-through)
            sample_vals = sorted(pixels[y_start * tw : y_end * tw])
            median_bg = sample_vals[int(len(sample_vals) * 0.7)] if sample_vals else 220
            ink_thresh = max(60, min(200, int(median_bg * 0.78)))

            col_ink: list[float] = []
            span_y = max(1, y_end - y_start)
            for x in range(tw):
                ink = 0
                for y in range(y_start, y_end):
                    if pixels[y * tw + x] < ink_thresh:
                        ink += 1
                col_ink.append(ink / span_y)

            def _find_gutter(lo_frac: float, hi_frac: float) -> int | None:
                lo = max(1, int(tw * lo_frac))
                hi = min(tw - 2, int(tw * hi_frac))
                if hi <= lo:
                    return None
                # 5-pixel sliding window average ink density; pick center of min-ink plateau
                window_vals: list[tuple[int, float]] = []
                for x in range(lo, hi):
                    val = sum(col_ink[max(0, x - 2) : min(tw, x + 3)]) / 5.0
                    window_vals.append((x, val))
                if not window_vals:
                    return None
                best_val = min(v for _, v in window_vals)
                plateau = [x for x, v in window_vals if v <= best_val + 0.002]
                best_x = plateau[len(plateau) // 2] if plateau else None
                mean_ink = sum(col_ink[int(tw * 0.08) : int(tw * 0.92)]) / max(1, int(tw * 0.84))
                if best_x is None or best_val >= min(0.032, mean_ink * 0.30):
                    return None
                # Verify real multi-column structure: both left and right sides of the gutter must
                # carry meaningful ink across multiple vertical bands (prevents single-column pages
                # with short lines on the right from being falsely flagged as double_column!).
                left_lo = max(1, int(tw * 0.08))
                left_hi = max(left_lo + 1, best_x - 4)
                right_lo = min(tw - 2, best_x + 5)
                right_hi = max(right_lo + 1, int(tw * 0.92))
                band_count = 6
                band_h = max(4, span_y // band_count)
                both_active_bands = 0
                for b in range(band_count):
                    by0 = y_start + b * band_h
                    by1 = min(y_end, by0 + band_h)
                    if by1 <= by0:
                        continue
                    l_ink = sum(
                        1
                        for y in range(by0, by1)
                        for x in range(left_lo, left_hi)
                        if pixels[y * tw + x] < ink_thresh
                    ) / max(1, (by1 - by0) * (left_hi - left_lo))
                    r_ink = sum(
                        1
                        for y in range(by0, by1)
                        for x in range(right_lo, right_hi)
                        if pixels[y * tw + x] < ink_thresh
                    ) / max(1, (by1 - by0) * (right_hi - right_lo))
                    if l_ink >= 0.015 and r_ink >= 0.015:
                        both_active_bands += 1
                if both_active_bands < 3:
                    return None
                # Real multi-column gutters must NOT be crossed repeatedly by full-width text lines.
                text_rows = 0
                gutter_hit_rows = 0
                bridging_rows = 0
                for y in range(y_start, y_end):
                    if not any(pixels[y * tw + x] < ink_thresh for x in range(left_lo, right_hi)):
                        continue
                    text_rows += 1
                    if any(pixels[y * tw + x] < ink_thresh for x in range(max(0, best_x - 3), min(tw, best_x + 4))):
                        gutter_hit_rows += 1
                    near_l = any(pixels[y * tw + x] < ink_thresh for x in range(max(0, best_x - 6), best_x + 1))
                    near_r = any(pixels[y * tw + x] < ink_thresh for x in range(best_x, min(tw, best_x + 7)))
                    if near_l and near_r:
                        bridging_rows += 1
                if text_rows > 0 and (
                    gutter_hit_rows / text_rows > 0.07 or bridging_rows / text_rows > 0.05
                ):
                    return None
                return int(round(best_x / tw * 1000))

            if aspect >= 1.18:
                mid = _find_gutter(0.45, 0.55)
                left_split = _find_gutter(0.20, 0.30)
                right_split = _find_gutter(0.70, 0.80)
                column_splits = [x for x in (left_split, mid, right_split) if x is not None]
                suggested_layout = "double_spread"
            else:
                mid = _find_gutter(0.44, 0.58)
                t1 = _find_gutter(0.29, 0.38)
                t2 = _find_gutter(0.62, 0.71)
                if t1 is not None and t2 is not None and mid is None:
                    column_splits = [t1, t2]
                    suggested_layout = "triple_column"
                elif mid is not None:
                    column_splits = [mid]
                    suggested_layout = "double_column"
                else:
                    column_splits = []
                    suggested_layout = "single_column"
        except Exception:
            pass

    return {
        "aspect_ratio": aspect,
        "suggested_layout": suggested_layout,
        "column_splits_norm": column_splits,
    }


def assign_column_index(bbox_norm: tuple[int, int, int, int], splits: list[int]) -> int:
    if not splits:
        return 0
    cx = (bbox_norm[0] + bbox_norm[2]) * 0.5
    idx = 0
    for s in sorted(splits):
        if cx > s:
            idx += 1
    return idx


# ---------------------------------------------------------------------------
# 4. Normalization, Graph Coloring, Entity Aggregation & Macro Merging
# ---------------------------------------------------------------------------

_FIGURE_RANGE_RE = re.compile(r"第\s*(\d+)\s*[~～\-—至到、,，]\s*(\d+)\s*(?:题|小题)?\s*图")
_FIGURE_NO_RE = re.compile(r"(?:第\s*(\d+)\s*(?:题|小题)?\s*图|(?<![0-9])题\s*(\d+)\s*图)")
_MENTIONS_FIGURE_RE = re.compile(r"(?:如图|下图|上图|如图所示|见图|右图|左图|图\s*[（(]?\s*1|图\s*\d)")
_MENTIONS_SHARED_RE = re.compile(r"(?:根据上文|结合上述材料|阅读下面|结合材料|由上表|根据材料)")
_RANGE_SCOPE_RE = re.compile(r"(\d+)\s*[~～\-—至到、,，]\s*(\d+)\s*题")
_PAGE_NO_INT_RE = re.compile(r"(\d+)")


def _parse_printed_page_int(raw: str | None) -> int | None:
    if not raw:
        return None
    m = _PAGE_NO_INT_RE.search(str(raw).strip())
    return int(m.group(1)) if m else None


def _extract_caption_question_numbers(caption: str) -> set[int]:
    """Extract question number(s) referenced by a figure caption (handles single & range captions)."""
    nums: set[int] = set()
    m_range = _FIGURE_RANGE_RE.search(caption)
    if m_range:
        lo, hi = int(m_range.group(1)), int(m_range.group(2))
        if lo <= hi and hi - lo <= 20:
            nums.update(range(lo, hi + 1))
            return nums
    m_single = _FIGURE_NO_RE.search(caption)
    if m_single:
        val = m_single.group(1) or m_single.group(2)
        if val:
            nums.add(int(val))
    return nums


def _entity_kind_for_category(category: RegionCategory) -> EntityKind:
    if category in SHARED_CATEGORIES:
        return "shared_material"
    if category == "sub_question":
        return "sub_question"
    if category == "handwritten_answer":
        return "handwritten_answer"
    if category == "example_question":
        return "example_question"
    if category == "printed_solution":
        return "printed_solution"
    return "question"


def _strip_part_suffix(label: str) -> str:
    return re.sub(r"-\d+$", "", label.strip())


def _is_visually_adjacent(a: tuple[int, int, int, int], b: tuple[int, int, int, int], pad: int = 60) -> bool:
    return not (a[2] + pad < b[0] or b[2] + pad < a[0] or a[3] + pad < b[1] or b[3] + pad < a[1])


def _assign_document_colors(doc: QuestionDetectionDocument) -> None:
    """Graph-color top-level `root_bind_id`s so adjacent regions on any page never share a color,
    while all fragments of the same logical question across columns & pages share ONE color."""
    root_kind: dict[str, EntityKind] = {}
    root_order: list[str] = []
    adjacency: dict[str, set[str]] = defaultdict(set)

    for page in doc.pages:
        page_roots: dict[str, list[tuple[int, int, int, int]]] = defaultdict(list)
        for reg in page.regions:
            rid = reg.root_bind_id or reg.bind_id
            if rid not in root_kind:
                root_kind[rid] = _entity_kind_for_category(reg.category)
                root_order.append(rid)
            elif root_kind[rid] in ("handwritten_answer", "sub_question") and reg.category in (
                "question",
                "question_stem",
                "example_question",
            ):
                root_kind[rid] = _entity_kind_for_category(reg.category)
            page_roots[rid].append(reg.bbox_norm)

        keys = list(page_roots.keys())
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                ra, rb = keys[i], keys[j]
                if any(_is_visually_adjacent(ba, bb) for ba in page_roots[ra] for bb in page_roots[rb]):
                    adjacency[ra].add(rb)
                    adjacency[rb].add(ra)

    assigned: dict[str, str] = {}
    q_idx = 0
    m_idx = 0
    for rid in root_order:
        kind = root_kind.get(rid, "question")
        if kind == "shared_material":
            palette = SHARED_MATERIAL_PALETTE
            start = m_idx % len(palette)
            m_idx += 1
        elif kind == "printed_solution":
            assigned[rid] = SOLUTION_COLOR
            continue
        elif kind == "handwritten_answer":
            assigned[rid] = HANDWRITING_COLOR
            continue
        else:
            palette = QUESTION_PALETTE
            start = q_idx % len(palette)
            q_idx += 1

        neighbor_colors = {assigned[n] for n in adjacency.get(rid, set()) if n in assigned}
        chosen = palette[start]
        for offset in range(len(palette)):
            cand = palette[(start + offset) % len(palette)]
            if cand not in neighbor_colors:
                chosen = cand
                break
        assigned[rid] = chosen

    for page in doc.pages:
        for reg in page.regions:
            if reg.category == "printed_solution":
                reg.color = SOLUTION_COLOR
            else:
                reg.color = assigned.get(reg.root_bind_id or reg.bind_id, QUESTION_PALETTE[0])


def _sort_entity_regions(
    regions: list[RegionAnnotation],
    order_rule: Literal["reference_hybrid", "logical_first", "spatial"],
) -> list[RegionAnnotation]:
    """Order regions belonging to a single `bind_id` according to the confirmed `-1/-2` rule."""
    if len(regions) <= 1:
        return regions

    if order_rule == "spatial":
        return sorted(regions, key=lambda r: (r.page_index, r.column_index, r.bbox_norm[1], r.bbox_norm[0]))

    if order_rule == "logical_first":
        def _logic_rank(r: RegionAnnotation) -> tuple[int, int, int, int, int]:
            is_aux = 1 if r.category in AUXILIARY_CATEGORIES else 0
            return (is_aux, r.page_index, r.column_index, r.bbox_norm[1], r.bbox_norm[0])
        return sorted(regions, key=_logic_rank)

    # reference_hybrid (user confirmed #2):
    # - Same page + same column -> spatial top-to-bottom (e.g., Page 2 Q7-1 figure above Q7-2 text)
    # - Cross-column / cross-page detached figure -> text/stem first (-1), detached figure after (-2)
    #   (e.g., Page 2 Q5-1 text in right col, Q5-2 detached figure in left col)
    text_regs = [r for r in regions if r.category not in AUXILIARY_CATEGORIES]
    aux_regs = [r for r in regions if r.category in AUXILIARY_CATEGORIES]
    if not text_regs or not aux_regs:
        return sorted(regions, key=lambda r: (r.page_index, r.column_index, r.bbox_norm[1], r.bbox_norm[0]))

    primary_cols = {(r.page_index, r.column_index) for r in text_regs}
    in_same_col = [r for r in aux_regs if (r.page_index, r.column_index) in primary_cols]
    detached_other_col = [r for r in aux_regs if (r.page_index, r.column_index) not in primary_cols]

    main_sorted = sorted(
        text_regs + in_same_col,
        key=lambda r: (r.page_index, r.column_index, r.bbox_norm[1], r.bbox_norm[0]),
    )
    detached_sorted = sorted(
        detached_other_col,
        key=lambda r: (r.page_index, r.column_index, r.bbox_norm[1], r.bbox_norm[0]),
    )
    return main_sorted + detached_sorted


def build_macro_boxes(doc: QuestionDetectionDocument) -> list[MacroDisplayBox]:
    """Aggregate fine-grained regions into clean reference-style macro boxes (zero foreign collisions).

    Rules:
    - Regions sharing `(page_index, root_bind_id)` in the same column merge into ONE macro box IFF
      their combined AABB does NOT overlap any region belonging to a DIFFERENT `root_bind_id` (>3% area).
    - Otherwise they stay cleanly split into `-1`, `-2`, ... (automatically handling Page 2 Q6/Q7 shared
      figure rows, Page 2 Q5 cross-column detached figure, Page 1/4/5 cross-column splits, and cross-page).
    - Shared materials (`M1`) remain distinct dashed boxes with linked question badges (`M1 [→Q10-12]`).
    - Printed solutions (`printed_solution`) keep their own macro box separate from `example_question`.
    """
    entity_map = {e.bind_id: e for e in doc.entities}
    # Build mapping: root_bind_id -> linked shared material labels
    root_shared_labels: dict[str, list[str]] = defaultdict(list)
    shared_linked_qlabels: dict[str, list[str]] = defaultdict(list)
    for rel in doc.relations:
        if rel.type in ("uses_shared_stem", "uses_shared_figure"):
            src_e = entity_map.get(rel.source_bind_id)
            tgt_e = entity_map.get(rel.target_bind_id)
            if src_e and tgt_e:
                s_root = src_e.root_bind_id
                t_root = tgt_e.root_bind_id
                t_lbl = _strip_part_suffix(tgt_e.q_label)
                s_lbl = _strip_part_suffix(src_e.q_label)
                if t_lbl not in root_shared_labels[s_root]:
                    root_shared_labels[s_root].append(t_lbl)
                if s_lbl not in shared_linked_qlabels[t_root]:
                    shared_linked_qlabels[t_root].append(s_lbl)

    # Track per-root macro boxes across all pages so part_index/part_total and cross-page hints are exact
    per_root_clusters: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for page in doc.pages:
        active_regions: list[RegionAnnotation] = []
        for reg in page.regions:
            if reg.category == "handwritten_answer" and not doc.policy.macro_include_handwriting:
                continue
            active_regions.append(reg)

        # Group by macro group key: printed_solution stays separate from example_question
        def _macro_key(r: RegionAnnotation) -> str:
            if r.category == "printed_solution":
                return r.bind_id
            return r.root_bind_id or r.bind_id

        groups: dict[str, list[RegionAnnotation]] = defaultdict(list)
        for reg in active_regions:
            groups[_macro_key(reg)].append(reg)

        for mkey, regs in groups.items():
            # Foreign regions on this page (excluding handwriting of same group)
            foreign_regs = [r for r in active_regions if _macro_key(r) != mkey]

            # Start each region as its own cluster, then greedily merge same-column clusters if clean AABB
            ordered_regs = _sort_entity_regions(regs, doc.policy.fragment_order_rule)
            clusters: list[list[RegionAnnotation]] = [[r] for r in ordered_regs]

            def _cluster_bbox(cl: list[RegionAnnotation]) -> tuple[int, int, int, int]:
                return (
                    min(r.bbox_norm[0] for r in cl),
                    min(r.bbox_norm[1] for r in cl),
                    max(r.bbox_norm[2] for r in cl),
                    max(r.bbox_norm[3] for r in cl),
                )

            def _can_merge(c1: list[RegionAnnotation], c2: list[RegionAnnotation]) -> bool:
                # Must share same column_index
                cols1 = {r.column_index for r in c1}
                cols2 = {r.column_index for r in c2}
                if cols1 != cols2:
                    return False
                merged_bb = _cluster_bbox(c1 + c2)
                # Ensure merged AABB does not collide with ANY foreign region (> 3% of foreign area)
                for fr in foreign_regs:
                    inter = bbox_intersection_area(merged_bb, fr.bbox_norm)
                    if inter <= 0:
                        continue
                    f_area = max(1.0, bbox_area(fr.bbox_norm))
                    if inter / f_area > 0.03:
                        return False
                # Also prevent merging separated figure + text if there's an unreasonably huge vertical gap (>180/1000)
                b1, b2 = _cluster_bbox(c1), _cluster_bbox(c2)
                v_gap = max(0, max(b1[1], b2[1]) - min(b1[3], b2[3]))
                if v_gap > 160:
                    return False
                return True

            merged = True
            while merged and len(clusters) > 1:
                merged = False
                for i in range(len(clusters)):
                    for j in range(i + 1, len(clusters)):
                        if _can_merge(clusters[i], clusters[j]):
                            clusters[i] = clusters[i] + clusters[j]
                            clusters.pop(j)
                            merged = True
                            break
                    if merged:
                        break

            # Avoid emitting noisy standalone macro boxes for tiny isolated handwriting fragments
            # that couldn't merge only because a shared material sat in between; fold them into
            # the nearest same-page non-handwriting cluster of the same root when overlapping/close,
            # or drop them from the Macro summary view (they remain fully visible in Fine view).
            non_hw_clusters = [
                cl for cl in clusters if any(r.category != "handwritten_answer" for r in cl)
            ]
            if non_hw_clusters:
                cleaned_clusters: list[list[RegionAnnotation]] = []
                for cl in clusters:
                    if all(r.category == "handwritten_answer" for r in cl):
                        # If it overlaps an existing non-hw cluster of the same root, fold without expanding bbox past foreigns
                        cl_bb = _cluster_bbox(cl)
                        attached = False
                        for target_cl in non_hw_clusters:
                            t_bb = _cluster_bbox(target_cl)
                            if bbox_intersection_area(cl_bb, t_bb) > 0:
                                target_cl.extend(cl)
                                attached = True
                                break
                        if not attached:
                            # Keep handwriting in Fine view; don't clutter Macro view with duplicate Q8-3/Q8-4 pills
                            continue
                    else:
                        cleaned_clusters.append(cl)
                clusters = cleaned_clusters

            for cl in clusters:
                bb = _cluster_bbox(cl)
                if len(cl) == 1 and not is_rect_polygon(cl[0].polygon_norm, cl[0].bbox_norm):
                    poly_n = list(cl[0].polygon_norm)
                else:
                    poly_n = bbox_to_polygon(bb)
                per_root_clusters[mkey].append(
                    {
                        "page_index": page.page_index,
                        "page_width": page.width,
                        "page_height": page.height,
                        "regions": cl,
                        "bbox_norm": bb,
                        "polygon_norm": poly_n,
                        "column_index": cl[0].column_index,
                    }
                )

    macro_boxes: list[MacroDisplayBox] = []
    for mkey, cl_list in per_root_clusters.items():
        # Compute primary text/non-auxiliary columns BEFORE sorting (list.sort empties list in-place during key eval!)
        primary_cols = {
            (item["page_index"], item["column_index"])
            for item in cl_list
            if not all(r.category in AUXILIARY_CATEGORIES for r in item["regions"])
        }

        # Order clusters according to fragment order rule
        def _cl_sort_key(c: dict[str, Any]) -> tuple[int, int, int, int, int]:
            regs: list[RegionAnnotation] = c["regions"]
            only_aux = all(r.category in AUXILIARY_CATEGORIES for r in regs)
            if doc.policy.fragment_order_rule == "logical_first":
                tier = 1 if only_aux else 0
            elif doc.policy.fragment_order_rule == "spatial":
                tier = 0
            else:
                # reference_hybrid
                tier = 1 if (only_aux and primary_cols and (c["page_index"], c["column_index"]) not in primary_cols) else 0
            return (tier, c["page_index"], c["column_index"], c["bbox_norm"][1], c["bbox_norm"][0])

        cl_list.sort(key=_cl_sort_key)
        all_regs = [r for c in cl_list for r in c["regions"]]
        ent = entity_map.get(mkey)
        # Base label
        if ent is not None:
            base_label = _strip_part_suffix(ent.q_label)
            ekind = ent.entity_kind
            color = ent.color
            completeness = ent.completeness
        else:
            primary_reg = next((r for r in all_regs if r.category not in ("handwritten_answer", "figure", "table")), all_regs[0])
            base_label = _strip_part_suffix(primary_reg.q_label)
            ekind = _entity_kind_for_category(primary_reg.category)
            color = primary_reg.color
            completeness = primary_reg.completeness

        # Aggregate completeness from member regions if entity completeness is still complete
        if completeness == "complete":
            for r in all_regs:
                if r.completeness != "complete":
                    completeness = r.completeness
                    break

        pages_spanned = sorted({c["page_index"] for c in cl_list})
        is_cross_page = len(pages_spanned) > 1
        total_parts = len(cl_list)
        border_style: Literal["solid", "dashed", "dotted"] = "solid"
        if ekind in ("shared_material", "printed_solution"):
            border_style = "dashed"
        elif completeness != "complete":
            border_style = "dotted"

        for idx, c in enumerate(cl_list, start=1):
            tag = base_label if total_parts == 1 else f"{base_label}-{idx}"
            cp_hint: str | None = None
            if is_cross_page:
                cur_p = c["page_index"]
                prev_p = cl_list[idx - 2]["page_index"] if idx > 1 else None
                next_p = cl_list[idx]["page_index"] if idx < total_parts else None
                arrows: list[str] = []
                if prev_p is not None and prev_p != cur_p:
                    arrows.append(f"←P{prev_p}")
                if next_p is not None and next_p != cur_p:
                    arrows.append(f"→P{next_p}")
                if arrows:
                    cp_hint = " ".join(arrows)
                    tag = f"{tag} {cp_hint}"
            if ekind == "shared_material" and idx == 1 and shared_linked_qlabels.get(mkey):
                linked = shared_linked_qlabels[mkey]
                span_txt = f"{linked[0]}-{linked[-1]}" if len(linked) > 2 else ",".join(linked)
                tag = f"{tag} [→{span_txt}]"
            if completeness != "complete":
                tag = f"{tag} [残]"

            bb = c["bbox_norm"]
            poly_n = c["polygon_norm"]
            w, h = c["page_width"], c["page_height"]
            macro_boxes.append(
                MacroDisplayBox(
                    box_id=f"m_{mkey}_{idx}",
                    page_index=c["page_index"],
                    root_bind_id=mkey,
                    q_label=base_label,
                    display_tag=tag,
                    entity_kind=ekind,
                    part_index=idx,
                    part_total=total_parts,
                    bbox_norm=bb,
                    bbox_px=norm_bbox_to_px(bb, w, h),
                    polygon_norm=poly_n,
                    polygon_px=norm_polygon_to_px(poly_n, w, h),
                    color=color,
                    border_style=border_style,
                    is_cross_page=is_cross_page,
                    cross_page_hint=cp_hint,
                    completeness=completeness,
                    region_ids=[r.region_id for r in c["regions"]],
                    linked_shared_labels=root_shared_labels.get(mkey, []),
                    column_index=c["column_index"],
                )
            )

    macro_boxes.sort(key=lambda b: (b.page_index, b.column_index, b.bbox_norm[1], b.bbox_norm[0]))
    return macro_boxes


def normalize_document(doc: QuestionDetectionDocument) -> QuestionDetectionDocument:
    """Synchronize geometry, root_bind_id inheritance, part indices, entities, colors, and macro boxes."""
    # 1. Sync geometry & column_index for all regions
    all_regions: list[RegionAnnotation] = []
    bind_to_regions: dict[str, list[RegionAnnotation]] = defaultdict(list)
    for page in doc.pages:
        for reg in page.regions:
            reg.page_index = page.page_index
            sync_region_geometry(reg, page.width, page.height)
            if page.column_splits_norm:
                reg.column_index = assign_column_index(reg.bbox_norm, page.column_splits_norm)
            if not reg.clipped_edges:
                # Only populate detected edges if region already marked cropped
                if reg.completeness == "incomplete_cropped":
                    reg.clipped_edges = detect_clipped_edges(reg.bbox_norm)
            all_regions.append(reg)
            bind_to_regions[reg.bind_id].append(reg)

    # 2. Infer parent_bind_id from relations when missing
    parent_map: dict[str, str] = {}
    for reg in all_regions:
        if reg.parent_bind_id:
            parent_map[reg.bind_id] = reg.parent_bind_id
    for rel in doc.relations:
        if rel.type in ("sub_question_of", "handwriting_of", "figure_of", "solution_of"):
            parent_map.setdefault(rel.source_bind_id, rel.target_bind_id)

    # Propagate root_bind_id up parent chains (except printed_solution & shared_material keep their own root!)
    category_by_bind: dict[str, RegionCategory] = {}
    for bid, regs in bind_to_regions.items():
        primary = next((r for r in regs if r.category not in ("continuation", "options")), regs[0])
        category_by_bind[bid] = primary.category

    def _resolve_root(bid: str) -> str:
        cat = category_by_bind.get(bid, "question")
        if cat in SHARED_CATEGORIES or cat == "printed_solution":
            return bid
        cur = bid
        visited: set[str] = {cur}
        while cur in parent_map:
            nxt = parent_map[cur]
            if nxt in visited or nxt not in bind_to_regions:
                break
            nxt_cat = category_by_bind.get(nxt, "question")
            # Independent questions linked to shared_stem do NOT inherit shared_stem as root_bind_id!
            if nxt_cat in SHARED_CATEGORIES:
                break
            cur = nxt
            visited.add(cur)
        return cur

    for reg in all_regions:
        if not reg.parent_bind_id and reg.bind_id in parent_map:
            reg.parent_bind_id = parent_map[reg.bind_id]
        reg.root_bind_id = _resolve_root(reg.bind_id)

    # 3. Assign part_index & part_total per bind_id according to fragment_order_rule
    for bid, regs in bind_to_regions.items():
        ordered = _sort_entity_regions(regs, doc.policy.fragment_order_rule)
        total = len(ordered)
        base_lbl = _strip_part_suffix(ordered[0].q_label)
        for idx, r in enumerate(ordered, start=1):
            r.part_index = idx
            r.part_total = total
            r.q_label = f"{base_lbl}-{idx}" if total > 1 else base_lbl

    # 4. Graph-color roots across the entire document
    _assign_document_colors(doc)

    # 5. Deduplicate & tag cross_page on relations
    dedup_rels: list[RelationEdge] = []
    seen_rel_keys: set[tuple[str, str, str, str | None, str | None]] = set()
    region_pages = {reg.region_id: reg.page_index for reg in all_regions}
    for rel in doc.relations:
        if rel.type == "uses_shared_stem" and category_by_bind.get(rel.target_bind_id) in ("shared_figure", "shared_table"):
            rel.type = "uses_shared_figure"
        key = (rel.type, rel.source_bind_id, rel.target_bind_id, rel.source_region_id, rel.target_region_id)
        if key in seen_rel_keys:
            continue
        seen_rel_keys.add(key)
        src_pages = {r.page_index for r in bind_to_regions.get(rel.source_bind_id, [])}
        tgt_pages = {r.page_index for r in bind_to_regions.get(rel.target_bind_id, [])}
        if rel.source_region_id in region_pages and rel.target_region_id in region_pages:
            rel.cross_page = region_pages[rel.source_region_id] != region_pages[rel.target_region_id]
        else:
            rel.cross_page = bool(src_pages and tgt_pages and src_pages != tgt_pages)
        dedup_rels.append(rel)
    doc.relations = dedup_rels

    # 6. Rebuild document-level LogicalEntity list
    rel_sub_children: dict[str, list[str]] = defaultdict(list)
    rel_shared_refs: dict[str, list[str]] = defaultdict(list)
    rel_hw_refs: dict[str, list[str]] = defaultdict(list)
    rel_sol_refs: dict[str, list[str]] = defaultdict(list)
    rel_fig_refs: dict[str, list[str]] = defaultdict(list)

    for rel in doc.relations:
        if rel.type == "sub_question_of":
            if rel.source_bind_id not in rel_sub_children[rel.target_bind_id]:
                rel_sub_children[rel.target_bind_id].append(rel.source_bind_id)
        elif rel.type in ("uses_shared_stem", "uses_shared_figure"):
            if rel.target_bind_id not in rel_shared_refs[rel.source_bind_id]:
                rel_shared_refs[rel.source_bind_id].append(rel.target_bind_id)
        elif rel.type == "handwriting_of":
            if rel.source_bind_id not in rel_hw_refs[rel.target_bind_id]:
                rel_hw_refs[rel.target_bind_id].append(rel.source_bind_id)
        elif rel.type == "solution_of":
            if rel.source_bind_id not in rel_sol_refs[rel.target_bind_id]:
                rel_sol_refs[rel.target_bind_id].append(rel.source_bind_id)
        elif rel.type == "figure_of":
            for fr in bind_to_regions.get(rel.source_bind_id, []):
                if fr.region_id not in rel_fig_refs[rel.target_bind_id]:
                    rel_fig_refs[rel.target_bind_id].append(fr.region_id)

    entities: list[LogicalEntity] = []
    for bid, regs in bind_to_regions.items():
        ordered = _sort_entity_regions(regs, doc.policy.fragment_order_rule)
        primary = next((r for r in ordered if r.category not in ("continuation", "options", "figure", "table")), ordered[0])
        pages_spanned = sorted({r.page_index for r in ordered})
        cols_spanned = {(r.page_index, r.column_index) for r in ordered}
        fig_ids = [r.region_id for r in ordered if r.category in AUXILIARY_CATEGORIES]
        for fid in rel_fig_refs.get(bid, []):
            if fid not in fig_ids:
                fig_ids.append(fid)

        comp: CompletenessStatus = "complete"
        comp_reason: str | None = None
        for r in ordered:
            if r.completeness != "complete":
                comp = r.completeness
                comp_reason = r.incomplete_reason
                break

        first_snip = next((r.first_line_snippet for r in ordered if r.first_line_snippet), "")
        last_snip = next((r.last_line_snippet for r in reversed(ordered) if r.last_line_snippet), "")

        entities.append(
            LogicalEntity(
                bind_id=bid,
                root_bind_id=primary.root_bind_id,
                parent_bind_id=primary.parent_bind_id,
                q_label=_strip_part_suffix(primary.q_label),
                entity_kind=_entity_kind_for_category(primary.category),
                primary_category=primary.category,
                printed_no=next((r.printed_no for r in ordered if r.printed_no), None),
                color=primary.color,
                page_indices=pages_spanned,
                is_cross_page=len(pages_spanned) > 1,
                is_cross_column=len(cols_spanned) > 1 and len(pages_spanned) == 1,
                has_detached_figure=bool(fig_ids),
                has_handwriting=bool(rel_hw_refs.get(bid)),
                sub_question_bind_ids=rel_sub_children.get(bid, []),
                shared_material_bind_ids=rel_shared_refs.get(bid, []),
                handwriting_bind_ids=rel_hw_refs.get(bid, []),
                figure_region_ids=fig_ids,
                solution_bind_ids=rel_sol_refs.get(bid, []),
                completeness=comp,
                incomplete_reason=comp_reason,
                region_refs=[
                    {
                        "page_index": r.page_index,
                        "region_id": r.region_id,
                        "part_index": r.part_index,
                        "category": r.category,
                    }
                    for r in ordered
                ],
                first_line_snippet=first_snip,
                last_line_snippet=last_snip,
            )
        )

    entities.sort(
        key=lambda e: (
            e.page_indices[0] if e.page_indices else 0,
            bind_to_regions[e.bind_id][0].column_index if bind_to_regions[e.bind_id] else 0,
            bind_to_regions[e.bind_id][0].bbox_norm[1] if bind_to_regions[e.bind_id] else 0,
        )
    )
    doc.entities = entities

    # 7. Rebuild Macro Display Boxes (reference-style clean non-overlapping boxes)
    doc.macro_boxes = build_macro_boxes(doc)
    return doc


# ---------------------------------------------------------------------------
# 5. Deterministic Document Validator (Catches All Geometric & Semantic Bugs)
# ---------------------------------------------------------------------------


def audit_exam_page_pixels(
    image: ImageSource,
    page: PageAnnotation,
) -> list[QuestionDetValidationIssue]:
    """Pixel-level exam verification: detect uncovered ink blocks, excessive answer whitespace, and border ink clipping."""
    if Image is None or ImageDraw is None or page.layout_type == "non_question":
        return []
    base = _core_open_pil_image(image)
    if base is None:
        return []

    issues: list[QuestionDetValidationIssue] = []
    gray = base.convert("L")
    tw = 250
    th = max(80, int(round(gray.height * (tw / max(1, gray.width)))))
    small = gray.resize((tw, th), Image.Resampling.BILINEAR)
    px = list(small.tobytes())

    # Adaptive ink threshold ignoring light paper grain / bleed-through
    y_body0 = int(th * 0.10)
    y_body1 = int(th * 0.92)
    x_body0 = int(tw * 0.04)
    x_body1 = int(tw * 0.96)
    body_vals = sorted(
        px[y * tw + x] for y in range(y_body0, y_body1) for x in range(x_body0, x_body1)
    )
    if not body_vals:
        return []
    bg_p75 = body_vals[int(len(body_vals) * 0.75)]
    ink_thresh = max(55, min(195, int(bg_p75 * 0.76)))

    # Build ink bitmap on downsampled grid
    ink_grid = [1 if v < ink_thresh else 0 for v in px]

    # 1. Check per-region excessive trailing whitespace & border ink clipping
    sx = tw / 1000.0
    sy = th / 1000.0
    covered_mask = Image.new("L", (tw, th), 0)
    cdraw = ImageDraw.Draw(covered_mask)

    for reg in page.regions:
        pts_s = [(p[0] * sx, p[1] * sy) for p in reg.polygon_norm]
        if len(pts_s) >= 3:
            cdraw.polygon(pts_s, fill=255)
            cdraw.line(pts_s + [pts_s[0]], fill=255, width=4)

        if reg.category in ("question", "question_stem", "sub_question", "example_question"):
            bx1 = max(0, min(tw - 1, int(round(reg.bbox_norm[0] * sx))))
            by1 = max(0, min(th - 1, int(round(reg.bbox_norm[1] * sy))))
            bx2 = max(bx1 + 1, min(tw, int(round(reg.bbox_norm[2] * sx))))
            by2 = max(by1 + 1, min(th, int(round(reg.bbox_norm[3] * sy))))
            bh = by2 - by1
            bw = bx2 - bx1
            # Check bottom 35% blank space on tall question boxes (>16% page height)
            if (reg.bbox_norm[3] - reg.bbox_norm[1]) >= 160 and bh >= 24 and bw >= 20:
                tail_y0 = by1 + int(bh * 0.65)
                tail_total = max(1, (by2 - tail_y0) * bw)
                tail_ink = sum(
                    ink_grid[y * tw + x] for y in range(tail_y0, by2) for x in range(bx1, bx2)
                )
                if tail_ink / tail_total < 0.0025:
                    issues.append(
                        QuestionDetValidationIssue(
                            severity="warning",
                            code="EXCESSIVE_WHITESPACE_BOX",
                            page_index=page.page_index,
                            region_id=reg.region_id,
                            bind_id=reg.bind_id,
                            bbox_norm=reg.bbox_norm,
                            message=f"区域 {reg.region_id} ({reg.q_label}) 底部 35% 几乎无文字墨迹，疑似框入大块空白答题区，请收紧底边",
                        )
                    )
            # Check dense ink sitting directly on top/bottom/left/right edge (clipped text)
            if bw >= 12 and bh >= 10:
                clipped_sides: list[str] = []
                top_ink = sum(ink_grid[by1 * tw + x] for x in range(bx1, bx2)) / max(1, bw)
                bot_ink = sum(ink_grid[(by2 - 1) * tw + x] for x in range(bx1, bx2)) / max(1, bw)
                left_ink = sum(ink_grid[y * tw + bx1] for y in range(by1, by2)) / max(1, bh)
                right_ink = sum(ink_grid[y * tw + (bx2 - 1)] for y in range(by1, by2)) / max(1, bh)
                if top_ink > 0.22:
                    clipped_sides.append("上边")
                if bot_ink > 0.22:
                    clipped_sides.append("下边")
                if left_ink > 0.26:
                    clipped_sides.append("左边")
                if right_ink > 0.26:
                    clipped_sides.append("右边")
                if clipped_sides:
                    issues.append(
                        QuestionDetValidationIssue(
                            severity="warning",
                            code="BORDER_INK_CLIP",
                            page_index=page.page_index,
                            region_id=reg.region_id,
                            bind_id=reg.bind_id,
                            bbox_norm=reg.bbox_norm,
                            message=f"区域 {reg.region_id} ({reg.q_label}) 的{'/'.join(clipped_sides)}压在密集笔画上，请确认未切字或切图",
                        )
                    )

    # 2. Find substantial uncovered ink blocks inside the page body (missed questions / figures!)
    cov = list(covered_mask.tobytes())
    uncovered = [
        1 if (ink_grid[i] and not cov[i]) else 0 for i in range(tw * th)
    ]
    # Coarse 10x8 block pooling to find contiguous unboxed text/figure blocks cleanly
    cell_w, cell_h = 8, 8
    gw, gh = (tw + cell_w - 1) // cell_w, (th + cell_h - 1) // cell_h
    active_cells: set[tuple[int, int]] = set()
    cell_ink_counts: dict[tuple[int, int], int] = {}
    for gy in range(gh):
        py0 = max(y_body0, gy * cell_h)
        py1 = min(y_body1, (gy + 1) * cell_h)
        if py1 <= py0:
            continue
        for gx in range(gw):
            px0 = max(x_body0, gx * cell_w)
            px1 = min(x_body1, (gx + 1) * cell_w)
            if px1 <= px0:
                continue
            cnt = sum(uncovered[y * tw + x] for y in range(py0, py1) for x in range(px0, px1))
            if cnt >= 4:
                active_cells.add((gx, gy))
                cell_ink_counts[(gx, gy)] = cnt

    visited: set[tuple[int, int]] = set()
    body_area = max(1, (x_body1 - x_body0) * (y_body1 - y_body0))
    uncovered_blocks: list[tuple[int, tuple[int, int, int, int]]] = []
    for cell in active_cells:
        if cell in visited:
            continue
        stack = [cell]
        comp: list[tuple[int, int]] = []
        visited.add(cell)
        while stack:
            cx, cy = stack.pop()
            comp.append((cx, cy))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nb = (cx + dx, cy + dy)
                    if nb in active_cells and nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
        total_ink = sum(cell_ink_counts[c] for c in comp)
        gx1 = min(c[0] for c in comp) * cell_w
        gy1 = min(c[1] for c in comp) * cell_h
        gx2 = min(tw, (max(c[0] for c in comp) + 1) * cell_w)
        gy2 = min(th, (max(c[1] for c in comp) + 1) * cell_h)
        comp_area = (gx2 - gx1) * (gy2 - gy1)
        # Skip small marks/section headers/single stamps; flag substantial unboxed content blocks
        if total_ink >= 90 and comp_area >= body_area * 0.025 and (gy2 - gy1) >= int(th * 0.04):
            bn = (
                max(0, min(999, int(round(gx1 / tw * 1000)))),
                max(0, min(999, int(round(gy1 / th * 1000)))),
                max(1, min(1000, int(round(gx2 / tw * 1000)))),
                max(1, min(1000, int(round(gy2 / th * 1000)))),
            )
            uncovered_blocks.append((total_ink, bn))

    uncovered_blocks.sort(key=lambda item: -item[0])
    for _, bn in uncovered_blocks[:3]:
        issues.append(
            QuestionDetValidationIssue(
                severity="warning",
                code="UNCOVERED_INK_BLOCK",
                page_index=page.page_index,
                bbox_norm=bn,
                message=f"Page {page.page_index} 区域 bbox={list(bn)} 存在大片未框选墨迹，请核查是否漏标题目/小题/配图/手写（若为标题或水印可忽略）",
            )
        )

    return issues


def validate_question_document(
    doc: QuestionDetectionDocument,
    *,
    images: list[ImageSource] | None = None,
) -> QuestionDetValidationReport:
    """Run comprehensive deterministic checks across all pages, polygons, captions, relations, and optional pixels."""
    issues: list[QuestionDetValidationIssue] = []
    entity_map = {e.bind_id: e for e in doc.entities}
    region_map: dict[str, RegionAnnotation] = {}
    seen_images: set[str] = set()
    for index, page in enumerate(doc.pages):
        if page.page_index != index or page.image_id in seen_images:
            issues.append(QuestionDetValidationIssue(
                severity="error", code="INVALID_PAGE_SEQUENCE", page_index=index,
                message="页序必须从 0 连续编号，每张图片只能出现一次",
            ))
        seen_images.add(page.image_id)
        if page.layout_type == "non_question" and page.regions:
            issues.append(QuestionDetValidationIssue(
                severity="error", code="NON_QUESTION_REGIONS", page_index=index,
                message="非题目页应留空，请检查版面类型或清除误标区域",
            ))
        if page.layout_type != "non_question" and not page.regions:
            issues.append(QuestionDetValidationIssue(
                severity="error", code="EMPTY_QUESTION_PAGE", page_index=index,
                message=f"Page {index} 未标出任何题框；若该页确实不含题目，请将 layout_type 设为 non_question",
            ))
        for reg in page.regions:
            if not reg.region_id.strip() or reg.region_id in region_map:
                issues.append(QuestionDetValidationIssue(
                    severity="error", code="INVALID_REGION_ID", page_index=index, region_id=reg.region_id,
                    message=f"区域 ID 不能为空或重复：{reg.region_id}",
                ))
            if reg.parent_bind_id and (reg.parent_bind_id == reg.bind_id or reg.parent_bind_id not in entity_map):
                issues.append(QuestionDetValidationIssue(
                    severity="error", code="INVALID_PARENT", page_index=index, region_id=reg.region_id,
                    message=f"{reg.q_label} 的父实体不存在或指向自身：{reg.parent_bind_id}",
                ))
            region_map[reg.region_id] = reg

    # 1. Per-page geometric & semantic checks
    for page in doc.pages:
        regs = page.regions
        for reg in regs:
            area = polygon_area(reg.polygon_norm)
            if len(reg.polygon_norm) < 3:
                issues.append(
                    QuestionDetValidationIssue(
                        severity="error",
                        code="INVALID_POLYGON",
                        page_index=page.page_index,
                        region_id=reg.region_id,
                        bind_id=reg.bind_id,
                        bbox_norm=reg.bbox_norm,
                        message=f"区域 {reg.region_id} ({reg.q_label}) 多边形顶点不足 3 个",
                    )
                )
            elif polygon_self_intersects(reg.polygon_norm):
                issues.append(
                    QuestionDetValidationIssue(
                        severity="error",
                        code="SELF_INTERSECTING_POLYGON",
                        page_index=page.page_index,
                        region_id=reg.region_id,
                        bind_id=reg.bind_id,
                        bbox_norm=reg.bbox_norm,
                        message=f"区域 {reg.region_id} ({reg.q_label}) 多边形边线自相交，请按顺时针或逆时针重新整理顶点",
                    )
                )
            elif area < 25.0:
                issues.append(
                    QuestionDetValidationIssue(
                        severity="error",
                        code="INVALID_POLYGON",
                        page_index=page.page_index,
                        region_id=reg.region_id,
                        bind_id=reg.bind_id,
                        bbox_norm=reg.bbox_norm,
                        message=f"区域 {reg.region_id} ({reg.q_label}) 多边形面积过小 ({area:.1f})",
                    )
                )

            if reg.raw_coord_clamped:
                issues.append(
                    QuestionDetValidationIssue(
                        severity="warning",
                        code="OUT_OF_BOUNDS_CLAMPED",
                        page_index=page.page_index,
                        region_id=reg.region_id,
                        bind_id=reg.bind_id,
                        bbox_norm=reg.bbox_norm,
                        message=f"区域 {reg.region_id} ({reg.q_label}) 原始预测坐标明显超出 0..1000 边界已被截断，请复核定位是否漂移",
                    )
                )

            # Figure caption vs linked printed_no consistency check (handles single & range captions)
            if reg.figure_caption:
                cap_nums = _extract_caption_question_numbers(reg.figure_caption)
                if cap_nums:
                    target_ent = entity_map.get(reg.root_bind_id) or entity_map.get(reg.bind_id)
                    if (
                        target_ent
                        and target_ent.entity_kind != "shared_material"
                        and target_ent.printed_no
                        and target_ent.printed_no.isdigit()
                    ):
                        if int(target_ent.printed_no) not in cap_nums:
                            issues.append(
                                QuestionDetValidationIssue(
                                    severity="error",
                                    code="FIGURE_CAPTION_MISMATCH",
                                    page_index=page.page_index,
                                    region_id=reg.region_id,
                                    bind_id=reg.bind_id,
                                    bbox_norm=reg.bbox_norm,
                                    message=(
                                        f"配图 {reg.region_id} 图题为「{reg.figure_caption}」(题号 {sorted(cap_nums)})，"
                                        f"但绑定到了题号 {target_ent.printed_no} ({target_ent.q_label})"
                                    ),
                                )
                            )

            # Edge clip check
            touching = detect_clipped_edges(reg.bbox_norm, margin=3)
            if touching and reg.completeness == "complete" and reg.category != "handwritten_answer":
                issues.append(
                    QuestionDetValidationIssue(
                        severity="warning",
                        code="EDGE_CLIP_CANDIDATE",
                        page_index=page.page_index,
                        region_id=reg.region_id,
                        bind_id=reg.bind_id,
                        bbox_norm=reg.bbox_norm,
                        message=f"区域 {reg.region_id} ({reg.q_label}) 紧贴图像边缘 {touching}，请确认是否被裁切残缺",
                    )
                )

            # Missing parent check for sub_question / handwriting / printed_solution
            if reg.category == "sub_question" and not reg.parent_bind_id:
                has_rel = any(
                    r.source_bind_id == reg.bind_id and r.type in ("sub_question_of", "uses_shared_stem")
                    for r in doc.relations
                )
                if not has_rel:
                    issues.append(
                        QuestionDetValidationIssue(
                            severity="warning",
                            code="SUB_QUESTION_UNLINKED",
                            page_index=page.page_index,
                            region_id=reg.region_id,
                            bind_id=reg.bind_id,
                            bbox_norm=reg.bbox_norm,
                            message=f"小题 {reg.region_id} ({reg.q_label}) 尚未关联大题题干或公共题干",
                        )
                    )
            if reg.category == "handwritten_answer" and not reg.parent_bind_id:
                has_rel = any(
                    r.source_bind_id == reg.bind_id and r.type == "handwriting_of"
                    for r in doc.relations
                )
                if not has_rel:
                    issues.append(
                        QuestionDetValidationIssue(
                            severity="warning",
                            code="HANDWRITING_UNLINKED",
                            page_index=page.page_index,
                            region_id=reg.region_id,
                            bind_id=reg.bind_id,
                            bbox_norm=reg.bbox_norm,
                            message=f"手写解答 {reg.region_id} ({reg.q_label}) 未绑定对应的题目/小题",
                        )
                    )
            if reg.category == "printed_solution" and not reg.parent_bind_id:
                has_rel = any(
                    r.source_bind_id == reg.bind_id and r.type == "solution_of"
                    for r in doc.relations
                )
                if not has_rel:
                    issues.append(
                        QuestionDetValidationIssue(
                            severity="warning",
                            code="SOLUTION_UNLINKED",
                            page_index=page.page_index,
                            region_id=reg.region_id,
                            bind_id=reg.bind_id,
                            bbox_norm=reg.bbox_norm,
                            message=f"印刷解析 {reg.region_id} ({reg.q_label}) 未绑定对应例题",
                        )
                    )

        # Pairwise overlap checks on this page
        for i in range(len(regs)):
            for j in range(i + 1, len(regs)):
                ra, rb = regs[i], regs[j]
                iou, min_ov = polygon_overlap_metrics(
                    ra.polygon_norm, ra.bbox_norm, rb.polygon_norm, rb.bbox_norm
                )
                if min_ov <= 0.05:
                    continue

                # Duplicate region check (same category, nearly identical)
                if iou > 0.80 and ra.category == rb.category:
                    issues.append(
                        QuestionDetValidationIssue(
                            severity="error",
                            code="DUPLICATE_REGION",
                            page_index=page.page_index,
                            region_id=rb.region_id,
                            bind_id=rb.bind_id,
                            bbox_norm=rb.bbox_norm,
                            message=f"区域 {ra.region_id} 与 {rb.region_id} 高度重复 (IoU={iou:.2f})",
                        )
                    )
                    continue

                # Allowed overlap: handwriting inside/on top of its OWN target question/sub-question/figure
                if (
                    ra.category == "handwritten_answer"
                    and (ra.parent_bind_id == rb.bind_id or ra.root_bind_id == rb.root_bind_id)
                ) or (
                    rb.category == "handwritten_answer"
                    and (rb.parent_bind_id == ra.bind_id or rb.root_bind_id == ra.root_bind_id)
                ):
                    continue

                # Same root_bind_id: allow inline figure/table nested inside its own question/stem/sub_question,
                # BUT catch overlapping sibling sub_questions or question_stem overlapping sub_question!
                if ra.root_bind_id == rb.root_bind_id:
                    same_family_aux = (
                        (ra.category in AUXILIARY_CATEGORIES and rb.category in QUESTION_TEXT_CATEGORIES)
                        or (rb.category in AUXILIARY_CATEGORIES and ra.category in QUESTION_TEXT_CATEGORIES)
                    )
                    if same_family_aux or ra.bind_id == rb.bind_id:
                        continue
                    if min_ov > 0.15:
                        issues.append(
                            QuestionDetValidationIssue(
                                severity="error",
                                code="SUB_QUESTION_OVERLAP",
                                page_index=page.page_index,
                                region_id=ra.region_id,
                                bind_id=ra.bind_id,
                                bbox_norm=ra.bbox_norm,
                                message=(
                                    f"同大题内子区域发生重叠：{ra.region_id}({ra.q_label}) 与 "
                                    f"{rb.region_id}({rb.q_label}) 重叠占比 {min_ov:.0%}，请拆清题干与小题边界"
                                ),
                            )
                        )
                    continue

                # Disallowed foreign overlap (e.g., L-shape swallowing neighbor question's figure!)
                if min_ov > 0.08:
                    issues.append(
                        QuestionDetValidationIssue(
                            severity="error",
                            code="FOREIGN_OVERLAP",
                            page_index=page.page_index,
                            region_id=ra.region_id,
                            bind_id=ra.bind_id,
                            bbox_norm=ra.bbox_norm,
                            message=(
                                f"不同实体框发生重叠：{ra.region_id}({ra.q_label}) 与 "
                                f"{rb.region_id}({rb.q_label}) 重叠占比 {min_ov:.0%}，请拆框或收紧多边形"
                            ),
                        )
                    )

        # Optional pixel-level audit when page images are available
        if images is not None and 0 <= page.page_index < len(images):
            issues.extend(audit_exam_page_pixels(images[page.page_index], page))

    # 2. Relation graph integrity checks
    for rel in doc.relations:
        for region_id, bind_id in ((rel.source_region_id, rel.source_bind_id), (rel.target_region_id, rel.target_bind_id)):
            if region_id and (region_id not in region_map or region_map[region_id].bind_id != bind_id):
                issues.append(QuestionDetValidationIssue(
                    severity="error", code="INVALID_RELATION_REGION", region_id=region_id, bind_id=bind_id,
                    message=f"关系 {rel.relation_id} 的区域 {region_id} 不属于实体 {bind_id}",
                ))
        if rel.source_bind_id not in entity_map:
            issues.append(
                QuestionDetValidationIssue(
                    severity="error",
                    code="DANGLING_RELATION",
                    bind_id=rel.source_bind_id,
                    message=f"关系 {rel.relation_id}({rel.type}) 的源实体 {rel.source_bind_id} 不存在",
                )
            )
        if rel.target_bind_id not in entity_map:
            issues.append(
                QuestionDetValidationIssue(
                    severity="error",
                    code="DANGLING_RELATION",
                    bind_id=rel.target_bind_id,
                    message=f"关系 {rel.relation_id}({rel.type}) 的目标实体 {rel.target_bind_id} 不存在",
                )
            )

    # 3. Document-level semantic completeness checks
    used_shared = {
        rel.target_bind_id
        for rel in doc.relations
        if rel.type in ("uses_shared_stem", "uses_shared_figure")
    }
    linked_figure_sources = {
        rel.source_bind_id
        for rel in doc.relations
        if rel.type in ("figure_of", "uses_shared_figure")
    }
    for ent in doc.entities:
        if ent.entity_kind == "shared_material" and ent.bind_id not in used_shared:
            issues.append(
                QuestionDetValidationIssue(
                    severity="warning",
                    code="SHARED_MATERIAL_UNUSED",
                    page_index=ent.page_indices[0] if ent.page_indices else None,
                    bind_id=ent.bind_id,
                    message=f"公共材料 {ent.q_label} ({ent.bind_id}) 未被任何题目引用",
                )
            )
        # Check orphan figure not marked incomplete
        ent_regs = [region_map[ref["region_id"]] for ref in ent.region_refs if ref["region_id"] in region_map]
        if (
            ent.entity_kind == "question"
            and ent_regs
            and not ent.parent_bind_id
            and ent.bind_id not in linked_figure_sources
            and all(r.category in AUXILIARY_CATEGORIES for r in ent_regs)
            and ent.completeness == "complete"
        ):
            issues.append(
                QuestionDetValidationIssue(
                    severity="warning",
                    code="ORPHAN_FIGURE_UNFLAGGED",
                    page_index=ent.page_indices[0] if ent.page_indices else None,
                    bind_id=ent.bind_id,
                    message=f"实体 {ent.q_label} 仅含配图/表格且无题干，若为孤立无主图请标为 incomplete_orphan_figure",
                )
            )

    # 4. Cross-page boundary & printed page-number gap sanity checks
    for idx in range(len(doc.pages) - 1):
        p_cur = doc.pages[idx]
        p_nxt = doc.pages[idx + 1]
        n_cur = _parse_printed_page_int(p_cur.printed_page_no)
        n_nxt = _parse_printed_page_int(p_nxt.printed_page_no)
        page_gap = n_cur is not None and n_nxt is not None and n_nxt != n_cur + 1
        if page_gap:
            cur_binds = {r.bind_id for r in p_cur.regions}
            nxt_binds = {r.bind_id for r in p_nxt.regions}
            merged_across_gap = cur_binds & nxt_binds
            for bid in sorted(merged_across_gap):
                issues.append(
                    QuestionDetValidationIssue(
                        severity="error",
                        code="CROSS_PAGE_ON_PAGE_GAP",
                        page_index=p_cur.page_index,
                        bind_id=bid,
                        message=(
                            f"印刷页码跳号（Page {p_cur.page_index} 为第 {n_cur} 页 → Page {p_nxt.page_index} 为第 {n_nxt} 页），"
                            f"严禁将实体 {bid} 跨缺页合并，请拆开并标记残缺"
                        ),
                    )
                )

        cur_non_hw = [r for r in p_cur.regions if r.category != "handwritten_answer"]
        nxt_non_hw = [r for r in p_nxt.regions if r.category != "handwritten_answer"]
        if cur_non_hw and nxt_non_hw:
            tail = max(cur_non_hw, key=lambda r: (r.column_index, r.bbox_norm[3]))
            head = min(nxt_non_hw, key=lambda r: (r.column_index, r.bbox_norm[1]))
            if (
                tail.ends_incomplete
                and head.starts_mid_sentence
                and tail.bind_id != head.bind_id
                and tail.completeness == "complete"
                and head.completeness == "complete"
            ):
                issues.append(
                    QuestionDetValidationIssue(
                        severity="warning",
                        code="UNSTITCHED_CROSS_PAGE_BOUNDARY",
                        page_index=p_cur.page_index,
                        region_id=tail.region_id,
                        bind_id=tail.bind_id,
                        bbox_norm=tail.bbox_norm,
                        message=(
                            f"Page {p_cur.page_index} 末尾 {tail.q_label} 未完且 "
                            f"Page {p_nxt.page_index} 顶部 {head.q_label} 似为续段，但既未跨页合并也未标记缺页残缺"
                        ),
                    )
                )

    err_count = sum(1 for i in issues if i.severity == "error")
    warn_count = sum(1 for i in issues if i.severity == "warning")
    return QuestionDetValidationReport(
        passed=err_count == 0,
        error_count=err_count,
        warning_count=warn_count,
        total_pages=len(doc.pages),
        total_regions=len(region_map),
        total_entities=len(doc.entities),
        total_relations=len(doc.relations),
        cross_page_entities=sum(1 for e in doc.entities if e.is_cross_page),
        incomplete_entities=sum(1 for e in doc.entities if e.completeness != "complete"),
        issues=issues,
    )


# ---------------------------------------------------------------------------
# 6. Dual-Mode Renderer (Reference-Style Macro Grid + Fine-Grained Grid + Crops)
# ---------------------------------------------------------------------------

_FONT_CANDIDATES = (
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)


def _load_font(size: int) -> Any:
    if ImageFont is None:
        return None
    for path in _FONT_CANDIDATES:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    if len(h) == 6:
        try:
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
        except ValueError:
            pass
    return (37, 99, 235)


def _draw_styled_polyline(
    draw: Any,
    pts: list[tuple[float, float]],
    color: tuple[int, int, int, int],
    width: int,
    style: Literal["solid", "dashed", "dotted"],
) -> None:
    if len(pts) < 2:
        return
    if style == "solid":
        draw.line(pts + [pts[0]], fill=color, width=width, joint="curve")
        return

    dash_len = 12.0 if style == "dashed" else 4.0
    gap_len = 7.0 if style == "dashed" else 5.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        dist = math.hypot(x2 - x1, y2 - y1)
        if dist < 1e-3:
            continue
        dx, dy = (x2 - x1) / dist, (y2 - y1) / dist
        pos = 0.0
        while pos < dist:
            seg_end = min(dist, pos + dash_len)
            draw.line(
                [(x1 + dx * pos, y1 + dy * pos), (x1 + dx * seg_end, y1 + dy * seg_end)],
                fill=color,
                width=width,
            )
            pos += dash_len + gap_len


def _open_pil_image(src: ImageSource) -> Any:
    if Image is None:
        return None
    if "," not in src.data_url:
        return None
    raw = base64.b64decode(src.data_url.split(",", 1)[1])
    return Image.open(io.BytesIO(raw)).convert("RGBA")


def _pil_to_data_url(im: Any, *, quality: int = 88) -> str:
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _draw_corner_pill(
    draw: Any,
    text: str,
    x2: float,
    y1: float,
    rw: int,
    rh: int,
    rgb: tuple[int, int, int],
    font: Any,
    *,
    align_left_x: float | None = None,
) -> None:
    try:
        tb = draw.textbbox((0, 0), text, font=font)
        tw = tb[2] - tb[0]
        th = tb[3] - tb[1]
    except Exception:
        tw = max(20, len(text) * 9)
        th = 14
    pad_x = 6
    pad_y = 3
    pw = tw + pad_x * 2
    ph = th + pad_y * 2
    if align_left_x is not None:
        px = max(2, min(rw - pw - 2, int(round(align_left_x))))
    else:
        px = max(2, min(rw - pw - 2, int(round(x2 - pw))))
    py = max(2, min(rh - ph - 2, int(round(y1))))
    draw.rectangle((px, py, px + pw, py + ph), fill=(rgb[0], rgb[1], rgb[2], 238))
    draw.text((px + pad_x, py + pad_y - 1), text, fill=(255, 255, 255, 255), font=font)


def render_page_overlay_pil(
    image: ImageSource,
    doc: QuestionDetectionDocument,
    page_index: int,
    *,
    mode: Literal["macro", "fine", "verify"] = "macro",
    max_side: int = 1280,
) -> Any:
    """Render either reference-style Macro overlay, Fine-grained polygon overlay, or Verify ID overlay."""
    base = _open_pil_image(image)
    if base is None:
        return None
    scale = min(1.0, max_side / max(base.width, base.height, 1))
    rw = max(1, int(round(base.width * scale)))
    rh = max(1, int(round(base.height * scale)))
    if scale < 1.0:
        base = base.resize((rw, rh), Image.Resampling.LANCZOS)

    sx = rw / float(image.width)
    sy = rh / float(image.height)
    overlay = Image.new("RGBA", (rw, rh), (0, 0, 0, 0))
    font_size = max(13, min(22, int(round(rw * 0.022))))
    font = _load_font(font_size)
    stroke_w = max(2, min(4, int(round(rw * 0.004))))

    if mode == "macro":
        boxes = [b for b in doc.macro_boxes if b.page_index == page_index]
        # Draw larger boxes first so smaller nested items sit cleanly on top
        boxes.sort(key=lambda b: -bbox_area(b.bbox_norm))
        for b in boxes:
            rgb = _hex_to_rgb(b.color)
            pts = [(x * sx, y * sy) for x, y in b.polygon_px]
            layer = Image.new("RGBA", (rw, rh), (0, 0, 0, 0))
            ldraw = ImageDraw.Draw(layer, "RGBA")
            fill_alpha = 32 if b.entity_kind != "shared_material" else 26
            ldraw.polygon(pts, fill=(rgb[0], rgb[1], rgb[2], fill_alpha))
            _draw_styled_polyline(ldraw, pts, (rgb[0], rgb[1], rgb[2], 245), stroke_w, b.border_style)
            overlay.alpha_composite(layer)

        draw = ImageDraw.Draw(overlay, "RGBA")
        placer = LabelPlacer(rw, rh, margin=2, padding=2)
        for b in boxes:
            rgb = _hex_to_rgb(b.color)
            x1, y1, x2, y2 = b.bbox_px
            placer.place_and_draw(
                draw,
                b.display_tag,
                box=(x1 * sx, y1 * sy, x2 * sx, y2 * sy),
                rgb=rgb,
                font=font,
                prefer="top_right",
            )
    else:
        page = next((p for p in doc.pages if p.page_index == page_index), None)
        regs = list(page.regions) if page else []
        # Draw larger printed containers first, smaller sub-questions/figures/handwriting on top
        regs.sort(key=lambda r: (1 if r.category == "handwritten_answer" else 0, -bbox_area(r.bbox_norm)))
        for r in regs:
            rgb = _hex_to_rgb(r.color)
            spec = CATEGORY_SPEC_MAP.get(r.category)
            style: Literal["solid", "dashed", "dotted"] = spec.border_style if spec else "solid"
            if r.completeness != "complete" and style == "solid":
                style = "dotted"
            pts = [(x * sx, y * sy) for x, y in r.polygon_px]
            layer = Image.new("RGBA", (rw, rh), (0, 0, 0, 0))
            ldraw = ImageDraw.Draw(layer, "RGBA")
            fill_alpha = 34 if r.category == "handwritten_answer" else 24
            ldraw.polygon(pts, fill=(rgb[0], rgb[1], rgb[2], fill_alpha))
            _draw_styled_polyline(ldraw, pts, (rgb[0], rgb[1], rgb[2], 242), max(2, stroke_w - 1), style)
            overlay.alpha_composite(layer)

        # Draw subtle connector lines for detached figures / handwriting / sub_question relations on same page
        draw = ImageDraw.Draw(overlay, "RGBA")
        reg_by_bind: dict[str, list[RegionAnnotation]] = defaultdict(list)
        for r in regs:
            reg_by_bind[r.bind_id].append(r)

        if mode == "fine":
            for rel in doc.relations:
                if rel.type not in ("handwriting_of", "figure_of", "uses_shared_stem", "uses_shared_figure", "solution_of"):
                    continue
                srcs = reg_by_bind.get(rel.source_bind_id, [])
                tgts = reg_by_bind.get(rel.target_bind_id, [])
                if not srcs or not tgts:
                    continue
                sr, tr = srcs[0], tgts[0]
                sc = ((sr.bbox_px[0] + sr.bbox_px[2]) * 0.5 * sx, (sr.bbox_px[1] + sr.bbox_px[3]) * 0.5 * sy)
                tc = ((tr.bbox_px[0] + tr.bbox_px[2]) * 0.5 * sx, (tr.bbox_px[1] + tr.bbox_px[3]) * 0.5 * sy)
                if math.hypot(sc[0] - tc[0], sc[1] - tc[1]) > 18:
                    rgb = _hex_to_rgb(tr.color)
                    draw.line([sc, tc], fill=(rgb[0], rgb[1], rgb[2], 145), width=2)
                    draw.ellipse((sc[0] - 4, sc[1] - 4, sc[0] + 4, sc[1] + 4), fill=(rgb[0], rgb[1], rgb[2], 220))

        small_font = _load_font(max(11, font_size - 2))
        placer = LabelPlacer(rw, rh, margin=2, padding=2)
        for r in regs:
            rgb = _hex_to_rgb(r.color)
            spec = CATEGORY_SPEC_MAP.get(r.category)
            short_tag = spec.short_tag if spec else r.category
            if mode == "verify":
                tag = f"{r.region_id}:{r.q_label}({short_tag})"
            else:
                tag = f"{r.q_label}·{short_tag}"
                if r.completeness != "complete":
                    tag += "[残]"
            x1, y1, x2, y2 = r.bbox_px
            prefer = "top_left" if r.category == "handwritten_answer" else "top_right"
            placer.place_and_draw(
                draw,
                tag,
                box=(x1 * sx, y1 * sy, x2 * sx, y2 * sy),
                rgb=rgb,
                font=small_font,
                prefer=prefer,
                pad_x=5,
                pad_y=2,
            )

    return Image.alpha_composite(base, overlay).convert("RGB")


def render_overview_grid_pil(
    images: list[ImageSource],
    doc: QuestionDetectionDocument,
    *,
    mode: Literal["macro", "fine"] = "macro",
    cols: int = 3,
    cell_max_height: int = 640,
) -> Any:
    """Render the exact reference-style multi-page contact sheet (`Page i (WxH)` header + colored boxes)."""
    if Image is None or not images:
        return None
    n = len(images)
    grid_cols = max(1, min(cols, n))
    grid_rows = math.ceil(n / grid_cols)

    rendered_pages: list[tuple[Any, str]] = []
    for idx, img_src in enumerate(images):
        ov = render_page_overlay_pil(img_src, doc, idx, mode=mode, max_side=cell_max_height)
        if ov is None:
            continue
        title = f"Page {idx} ({img_src.width}x{img_src.height})"
        rendered_pages.append((ov, title))

    if not rendered_pages:
        return None

    cell_w = max(im.width for im, _ in rendered_pages)
    cell_h = max(im.height for im, _ in rendered_pages)
    header_h = 34
    pad = 16
    title_font = _load_font(18)
    footer_font = _load_font(13)

    mode_lbl = "样例总览视图 (Macro)" if mode == "macro" else "细粒度拆解视图 (Fine: 小题/配图/公共题干/手写/例题解析)"
    summary_txt = (
        f"{doc.document_name} · {mode_lbl} · {len(doc.pages)} 页 / "
        f"{len(doc.entities)} 逻辑实体 / {sum(len(p.regions) for p in doc.pages)} 细粒度区域 / "
        f"{len(doc.relations)} 关联关系 · 虚线=公共题干/解析 · 点线/[残]=残缺题 · →P/←P=跨页"
    )
    total_w = grid_cols * cell_w + (grid_cols + 1) * pad
    # Measure wrapped footer lines cleanly so footer text is never clipped on narrow grids
    tmp_draw = ImageDraw.Draw(Image.new("RGB", (max(200, total_w), 40)))
    from core.rendering import wrap_text_lines as _wrap_lines

    footer_lines = _wrap_lines(tmp_draw, summary_txt, footer_font, max(180, total_w - pad * 2))
    footer_h = max(32, len(footer_lines) * 19 + 14)
    total_h = grid_rows * (cell_h + header_h) + (grid_rows + 1) * pad + footer_h
    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    for idx, (im, title) in enumerate(rendered_pages):
        r = idx // grid_cols
        c = idx % grid_cols
        ox = pad + c * (cell_w + pad)
        oy = pad + r * (cell_h + header_h + pad)
        # Centered title above page
        try:
            tb = draw.textbbox((0, 0), title, font=title_font)
            tw = tb[2] - tb[0]
        except Exception:
            tw = len(title) * 9
        draw.text((ox + (cell_w - tw) // 2, oy + 6), title, fill=(24, 32, 38), font=title_font)
        # Center image in cell
        ix = ox + (cell_w - im.width) // 2
        iy = oy + header_h
        canvas.paste(im, (ix, iy))
        draw.rectangle((ix - 1, iy - 1, ix + im.width, iy + im.height), outline=(216, 222, 226), width=1)

    draw_wrapped_footer(
        draw,
        summary_txt,
        x=pad,
        y=total_h - footer_h + 7,
        max_width=max(180, total_w - pad * 2),
        font=footer_font,
        fill=(88, 102, 115),
        line_height=19,
    )
    return canvas


def render_question_composite_crop(
    images: list[ImageSource],
    doc: QuestionDetectionDocument,
    bind_id: str,
    *,
    include_shared_materials: bool = True,
    include_handwriting: bool = True,
) -> Any:
    """Stitch all regions (plus linked shared materials / sub-questions / handwriting) for one logical question."""
    if Image is None:
        return None
    ent = next((e for e in doc.entities if e.bind_id == bind_id), None)
    if ent is None:
        return None

    # Collect ordered target bind_ids: shared materials first, then entity + its sub-questions + handwriting
    target_binds: list[tuple[str, str]] = []
    if include_shared_materials:
        for mid in ent.shared_material_bind_ids:
            target_binds.append((mid, "公共题干/材料"))
    target_binds.append((ent.bind_id, ent.q_label))
    for sq_id in ent.sub_question_bind_ids:
        sq_e = next((e for e in doc.entities if e.bind_id == sq_id), None)
        target_binds.append((sq_id, sq_e.q_label if sq_e else sq_id))
    if include_handwriting:
        for hw_id in ent.handwriting_bind_ids:
            target_binds.append((hw_id, "手写解答"))

    # Cache opened pages
    opened: dict[int, Any] = {}
    crops: list[tuple[Any, str]] = []
    seen_regions: set[str] = set()
    for bid, tag_prefix in target_binds:
        for page in doc.pages:
            for reg in page.regions:
                if reg.bind_id != bid or reg.region_id in seen_regions:
                    continue
                seen_regions.add(reg.region_id)
                if page.page_index not in opened and page.page_index < len(images):
                    opened[page.page_index] = _open_pil_image(images[page.page_index])
                base = opened.get(page.page_index)
                if base is None:
                    continue
                x1, y1, x2, y2 = reg.bbox_px
                pad = 8
                cx1 = max(0, int(math.floor(x1)) - pad)
                cy1 = max(0, int(math.floor(y1)) - pad)
                cx2 = min(base.width, int(math.ceil(x2)) + pad)
                cy2 = min(base.height, int(math.ceil(y2)) + pad)
                if cx2 <= cx1 or cy2 <= cy1:
                    continue
                crop = base.crop((cx1, cy1, cx2, cy2)).convert("RGB")
                spec = CATEGORY_SPEC_MAP.get(reg.category)
                caption = f"Page {page.page_index} · {tag_prefix} ({spec.label if spec else reg.category})"
                crops.append((crop, caption))

    if not crops:
        return None
    max_w = max(c.width for c, _ in crops)
    header_h = 26
    pad = 12
    total_h = sum(c.height + header_h + pad for c, _ in crops) + pad
    out = Image.new("RGB", (max_w + pad * 2, total_h), (248, 250, 252))
    draw = ImageDraw.Draw(out)
    font = _load_font(13)
    y = pad
    for crop, caption in crops:
        draw.rectangle((pad, y, pad + max_w, y + header_h), fill=(226, 232, 240))
        draw.text((pad + 8, y + 5), caption, fill=(15, 23, 42), font=font)
        y += header_h
        out.paste(crop, (pad, y))
        y += crop.height + pad
    return out


def render_cross_page_boundary_strip(
    img_prev: ImageSource,
    img_next: ImageSource,
    doc: QuestionDetectionDocument,
    prev_idx: int,
    next_idx: int,
) -> str | None:
    """Create side-by-side comparison strip: [Page p bottom 40%] | [Page p+1 top 40%] for VLM stitching."""
    if Image is None:
        return None
    ov_prev = render_page_overlay_pil(img_prev, doc, prev_idx, mode="verify", max_side=1100)
    ov_next = render_page_overlay_pil(img_next, doc, next_idx, mode="verify", max_side=1100)
    if ov_prev is None or ov_next is None:
        return None
    c1 = ov_prev.crop((0, int(ov_prev.height * 0.58), ov_prev.width, ov_prev.height))
    c2 = ov_next.crop((0, 0, ov_next.width, int(ov_next.height * 0.42)))

    header_h = 30
    pad = 12
    w = c1.width + c2.width + pad * 3
    h = max(c1.height, c2.height) + header_h + pad * 2
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(15)
    draw.text((pad, 6), f"LEFT: Page {prev_idx} Bottom (前页底部)", fill=(180, 30, 30), font=font)
    draw.text((pad * 2 + c1.width, 6), f"RIGHT: Page {next_idx} Top (后页顶部)", fill=(20, 90, 180), font=font)
    canvas.paste(c1, (pad, header_h))
    canvas.paste(c2, (pad * 2 + c1.width, header_h))
    draw.line([(pad + c1.width + pad // 2, 0), (pad + c1.width + pad // 2, h)], fill=(180, 180, 180), width=2)
    return _pil_to_data_url(canvas, quality=86)


def render_page_with_rulers_pil(
    image: ImageSource,
    *,
    bbox_norm: tuple[int, int, int, int] | None = None,
    doc: QuestionDetectionDocument | None = None,
    page_index: int | None = None,
    overlay_mode: Literal["none", "fine", "verify", "macro"] = "none",
    grid_step: int = 100,
    max_side: int = 1400,
) -> Any:
    """Render a full page or zoomed crop with crisp 0..1000 normalized coordinate rulers & optional overlay."""
    if Image is None or ImageDraw is None:
        return None
    if doc is not None and page_index is not None and overlay_mode != "none":
        base = render_page_overlay_pil(image, doc, page_index, mode=overlay_mode, max_side=max_side)
    else:
        raw_base = _open_pil_image(image)
        base = raw_base.convert("RGB") if raw_base is not None else None
    if base is None:
        return None

    x0_n, y0_n, x1_n, y1_n = (0, 0, 1000, 1000)
    if bbox_norm is not None:
        x0_n = max(0, min(999, int(bbox_norm[0])))
        y0_n = max(0, min(999, int(bbox_norm[1])))
        x1_n = max(x0_n + 1, min(1000, int(bbox_norm[2])))
        y1_n = max(y0_n + 1, min(1000, int(bbox_norm[3])))
        px1 = int(round(x0_n / 1000.0 * base.width))
        py1 = int(round(y0_n / 1000.0 * base.height))
        px2 = max(px1 + 2, int(round(x1_n / 1000.0 * base.width)))
        py2 = max(py1 + 2, int(round(y1_n / 1000.0 * base.height)))
        base = base.crop((px1, py1, px2, py2))

    scale = min(2.4, max_side / max(base.width, base.height, 1)) if bbox_norm is not None else min(1.0, max_side / max(base.width, base.height, 1))
    if abs(scale - 1.0) > 0.05:
        base = base.resize(
            (max(64, int(round(base.width * scale))), max(64, int(round(base.height * scale)))),
            Image.Resampling.LANCZOS,
        )

    margin_l, margin_t = 38, 26
    canvas = Image.new("RGB", (base.width + margin_l + 6, base.height + margin_t + 6), (248, 250, 252))
    canvas.paste(base, (margin_l, margin_t))
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay, "RGBA")
    draw = ImageDraw.Draw(canvas)
    font = _load_font(11)

    span = max(x1_n - x0_n, y1_n - y0_n)
    step = max(10, min(250, grid_step if grid_step > 0 else (25 if span <= 200 else (50 if span <= 450 else 100))))

    # Vertical gridlines & top X ticks
    gx = ((x0_n + step - 1) // step) * step
    while gx <= x1_n:
        px = margin_l + int(round((gx - x0_n) / max(1, x1_n - x0_n) * base.width))
        odraw.line([(px, margin_t), (px, margin_t + base.height)], fill=(37, 99, 235, 72), width=1)
        draw.text((max(margin_l, px - 12), 6), str(gx), fill=(30, 64, 175), font=font)
        gx += step

    # Horizontal gridlines & left Y ticks
    gy = ((y0_n + step - 1) // step) * step
    while gy <= y1_n:
        py = margin_t + int(round((gy - y0_n) / max(1, y1_n - y0_n) * base.height))
        odraw.line([(margin_l, py), (margin_l + base.width, py)], fill=(37, 99, 235, 72), width=1)
        draw.text((4, max(margin_t, py - 6)), str(gy), fill=(30, 64, 175), font=font)
        gy += step

    return Image.alpha_composite(canvas.convert("RGBA"), overlay).convert("RGB")


def render_region_zoom_crop(image: ImageSource, bbox_norm: tuple[int, int, int, int], pad_norm: int = 45) -> str | None:
    """Zoom crop around a flagged region with coordinate rulers for Stage 2 visual self-repair."""
    x1 = max(0, bbox_norm[0] - pad_norm)
    y1 = max(0, bbox_norm[1] - pad_norm)
    x2 = min(1000, bbox_norm[2] + pad_norm)
    y2 = min(1000, bbox_norm[3] + pad_norm)
    if x2 <= x1 or y2 <= y1:
        return None
    crop = render_page_with_rulers_pil(image, bbox_norm=(x1, y1, x2, y2), grid_step=0, max_side=780)
    if crop is None:
        return None
    return _pil_to_data_url(crop, quality=88)


# ---------------------------------------------------------------------------
# 7. Grounding Studio `Project v1` Converter (100% Editable in React UI)
# ---------------------------------------------------------------------------


def to_studio_project(
    doc: QuestionDetectionDocument,
    images: list[ImageSource],
    *,
    status: Literal["pending", "annotating", "done"] = "annotating",
    cost: CostSummary | None = None,
) -> dict[str, Any]:
    """Convert a QuestionDetectionDocument into Grounding Studio `version: 1` `project.json`."""
    studio_images: list[dict[str, Any]] = []
    for page in doc.pages:
        if not 0 <= page.page_index < len(images):
            raise ValueError("题框页缺少对应图像")
        img_src = images[page.page_index]
        studio_images.append(
            {
                "id": page.image_id,
                "name": page.image_name,
                "src": img_src.data_url,
                "width": page.width,
                "height": page.height,
                "status": status,
                "cost": cost.model_dump() if (cost is not None and page.page_index == 0) else None,
                "elements": [],
                "expressions": [],
            }
        )

    question_document = doc.model_dump(mode="json")
    for page in question_document["pages"]:
        page["review_status"] = status
    return {
        "version": 1,
        "name": doc.document_name[:60] or "多页题目框选项目",
        "questionDocument": question_document,
        "task": "question-det",
        "images": studio_images,
    }


# ---------------------------------------------------------------------------
# 8. VLM Prompt Builders & Response Parsers (Stages 1, 2, 3)
# ---------------------------------------------------------------------------


def build_stage1_system_prompt(policy: QuestionDetPolicy) -> str:
    return f"""你是顶级 K-12 试卷与教辅文档版面分析与细粒度题目多边形检测专家。
你的任务是对单页文档图像执行**全量、高精度、细粒度多边形框选与关系标注**，并准确提供跨页衔接信号。

## 一、坐标与几何规范
- 所有坐标归一化到 `0..1000`（`x` 从左到右，`y` 从上到下）。
- 支持任意多边形 `polygon: [[x1,y1], [x2,y2], ...]`（至少 3 顶点）：
  - 规则矩形区域可直接给 4 顶点或直接提供 `bbox: [x1, y1, x2, y2]`；
  - 倾斜拍摄、L 形绕排、绕过几何图的手写解答等不规则区域**强烈推荐使用精确多边形 `polygon`**，避免吞并邻题或配图！
- 框选必须**紧致包络**：完整覆盖题号、年份来源标签、题干、选项、图题 `(第X题图)`，不裁切任何笔画，也**不要囊括题下大块空白答题区**。

## 二、13 类细粒度标注类别 (`category`)
1. `question`：无拆分子小题的独立完整题目正文与选项。
2. `question_stem`：包含多个小题 `(1)(2)(3)` 的大题公共引导题干/已知条件。
3. `sub_question`：有独立作答要求的小题，连续填空、选项和步骤序号不单独拆题。{"大题下的小题通过 parent_local_key 关联到 question_stem。" if policy.split_sub_questions else "普通大题及小题合并为 question。"}
4. `continuation`：同页跨栏续接块，或页顶无题号的跨页续接文本块。
5. `options`：与题干分离排布的独立选项区。
6. `figure`：独立/分离配图（含图题如 `(第4题图)`、`图(1)`），特别注意**并排共用图带**和**跨栏分离配图**必须拆分为独立 `figure` 框！
7. `table`：独立或分离的题目数据表。
8. `shared_stem`：多题共用的公共题干、阅读理解短文、完形填空短文、材料分析文本（可拆多个框，通过 `local_bind_key` 绑定）。
9. `shared_figure`：多题共用的配图（如 `第4~5题图`、共用地图/电路图）。
10. `shared_table`：多题共用的表格。
11. `handwritten_answer`：学生手写填空、括号选项、证明计算过程和辅助作图，排除教师批改符号。{"与印刷题拆开，通过 parent_local_key 关联至所答的最小题目。" if policy.split_handwriting else "手写无需单独拆分。"}
12. `example_question`：教辅中的【例1】/典例精析题干。{"（已启用：需标出并归为 example_question）" if policy.include_examples else "（未启用：忽略例题）"}
13. `printed_solution`：例题配套的印刷体【解析】/【解答】/【答案】/【思路点拨】，通过 `parent_local_key` 关联对应 `example_question`。{"（已启用）" if policy.include_printed_solutions and policy.include_examples else "（未启用：忽略印刷解析）"}

本次任务的拆分策略优先于示例：
- {"公共材料只框一次，引用题用 shared_material_keys 绑定。" if policy.split_shared_materials else "普通共用材料与所属题组合框，不额外拆出公共图文。"}
- {"完形短文独立为 shared_stem，每道有独立选项的题拆为 sub_question 并引用短文。" if policy.split_cloze_items else "完形短文与全部选项合为一题，不逐空拆分。"}

## 三、双字段标识与关系绑定规则
- `q_label`：卷面展示编号（非全局唯一），如 `Q1`、`Q2`、`Q2(1)`、`Q2(2)`、`Q5-1`、`Q5-2`、`M1`、`H2`、`E1`、`E1-解`。
- `local_bind_key`：页内同一逻辑实体的绑定键（例如左栏底 `Q5-1` 和右栏顶 `Q5-2` 必须使用**完全相同的 `local_bind_key`** 如 `"L_q5"`；右栏顶 `Q5-1` 与左栏底 `(第5题图)` 也必须共享 `"L_q5"`！）。
- `parent_local_key`：指向父实体的 `local_bind_key`（用于 `sub_question → question_stem`、`handwritten_answer → question/sub_question`、`printed_solution → example_question`、`figure → question/sub_question`）。
- `shared_material_keys`：该题引用的公共题干/共用图 `local_bind_key` 列表（例如 `["L_m1"]`）。

## 四、关键防错与排除规范
- **严禁框选**：页眉、书名、章名、章节标题（`7.1.2 两条直线垂直`）、模块条（`刷基础/刷提升/刷素养/刷易错`）、知识点小标题（`知识点1 ...`）、纯题型导语（`一、选择题（每题3分）`）、**紧邻题目的二维码**、页脚/页码/励志语、密封线、姓名考号栏、**纸背反面透字**、单页拍摄时中缝露出的相邻页边缘残字。
- **整页为参考答案页**时，设 `layout_type: "non_question"` 且 `regions: []`。
- **并排图带与跨栏分离配图**：如 `(第6题图)` 与 `(第7题图)` 并排，必须各自拆出独立 `figure` 框并填入 `figure_caption: "(第6题图)"`，严禁画大框吞并邻题配图！
- **残缺与跨页信号**：
  - 页顶无主序号、从半句/`(2)`/`C.` 开始 → 设 `starts_mid_sentence: true`；
  - 页底/末栏题目未结束（缺选项、句子未完、仅完成 `(1)` 且明显有后续）→ 设 `ends_incomplete: true`；
  - 四边被图像边界裁断 → 设 `completeness: "incomplete_cropped"` 与 `clipped_edges`；
  - 题干提「如图」「结合材料」但本页找不到图/材料 → 记录 `missing_refs: ["figure"]` 或 `["shared_material"]`；
  - 手指/折角/糊图遮挡 → 设 `completeness: "incomplete_occluded"`。

## 五、严格 JSON 输出格式（不要附加解释文字）
```json
{{
  "printed_page_no": "4",
  "layout_type": "double_column",
  "section_titles": ["刷提升", "刷素养"],
  "regions": [
    {{
      "local_id": "r1",
      "q_label": "Q1",
      "local_bind_key": "L_q1",
      "parent_local_key": null,
      "shared_material_keys": [],
      "category": "question",
      "polygon": [[42, 118], [510, 118], [510, 476], [42, 476]],
      "printed_no": "1",
      "figure_caption": null,
      "shared_scope_hint": null,
      "completeness": "complete",
      "incomplete_reason": null,
      "clipped_edges": [],
      "missing_refs": [],
      "starts_mid_sentence": false,
      "ends_incomplete": false,
      "first_line_snippet": "1 [2024 云南昆明期中] 引江济淮工程...",
      "last_line_snippet": "D. 村庄A到河道的距离等于550m"
    }}
  ],
  "relations": [
    {{
      "type": "handwriting_of",
      "source_local_key": "L_hw1",
      "target_local_key": "L_q1",
      "note": "括号内手写答案 C"
    }}
  ]
}}
```"""


def build_stage2_system_prompt(policy: QuestionDetPolicy) -> str:
    """Dedicated Stage 2 visual QA & patch repair system prompt (eliminates Stage 1 schema conflicts!)."""
    return f"""你是顶级 K-12 试卷与教辅文档题框**视觉质检与增量返修专家**（Verifier & Repair Judge）。
你会同时看到：
1. **图 1：带 `region_id:q_label(类别)` 标签的叠加标注图**；
2. **图 2：无遮挡干净原图**（用于核查被框线/角标遮住的文字、切字、遗漏题目或手写）；
3. **图 3+（如有）：自动诊断定位的问题区域带 0..1000 标尺放大图**（含重叠区、未框选墨迹块、切字边缘）。

你的唯一职责是严格核查并输出**增量修复补丁 JSON**（严禁重新输出 Stage 1 的整页 schema！）：
- 所有坐标归一化到 `0..1000`，支持任意多边形 `polygon: [[x,y], ...]` 或矩形 `bbox: [x1,y1,x2,y2]`。
- 当前拆分策略：小题拆开={policy.split_sub_questions}、手写拆开={policy.split_handwriting}、公共材料拆开={policy.split_shared_materials}、例题={policy.include_examples}、印刷解析={policy.include_printed_solutions}。
- 存在任何 `ERROR` 级别诊断时，**必须给出实质性修复 patch**，禁止直接返回 `ok: true`！
- 对于像素审计提示的 `UNCOVERED_INK_BLOCK` / `EXCESSIVE_WHITESPACE_BOX` / `BORDER_INK_CLIP`，请对照干净原图逐一核实：确实漏标/包入空白/切字就立即修补，若确为页眉标题/水印/答题横线则在 `review_note` 说明原因。

严格只输出单个合法 JSON 对象（不要加解释文字）：
```json
{{
  "ok": false,
  "review_note": "简述发现的问题与核查结论",
  "resolved_issues": ["FOREIGN_OVERLAP", "UNCOVERED_INK_BLOCK"],
  "patches": [
    {{"op": "update", "region_id": "p0_r05", "polygon": [[x,y], ...], "category": "figure", "q_label": "Q5-2", "bind_id": "bind_p0_L_q5", "completeness": "complete"}},
    {{"op": "delete", "region_id": "p0_r09"}},
    {{"op": "add", "region": {{ "q_label": "Q6-2", "local_bind_key": "bind_p0_L_q6", "parent_local_key": null, "shared_material_keys": [], "category": "figure", "polygon": [[x,y], ...], "figure_caption": "(第6题图)" }}}},
    {{"op": "rebind", "region_id": "p0_r08", "bind_id": "bind_p0_L_q5", "parent_bind_id": null, "q_label": "Q5-2"}},
    {{"op": "add_relation", "type": "handwriting_of", "source_bind_id": "bind_p0_hw1", "target_bind_id": "bind_p0_q1", "note": "手写归属"}},
    {{"op": "delete_relation", "relation_id": "rel_p0_001"}}
  ]
}}
```
仅当无任何未解 `ERROR` 且对照干净原图确认无漏题、无错绑、无切字、无大块空白区时，返回 `{{"ok": true, "review_note": "已对照原图核查通过", "resolved_issues": [], "patches": []}}`。"""


def build_stage2_repair_prompt(
    page_index: int,
    issues: list[QuestionDetValidationIssue],
    regions: list[RegionAnnotation],
) -> str:
    issue_lines = "\n".join(
        f"- [{it.severity.upper()}] {it.code} ({it.region_id or it.bind_id or (f'bbox={list(it.bbox_norm)}' if it.bbox_norm else '-')}): {it.message}"
        for it in issues
    ) or "- 无确定性规则报错，请对照**干净原图**与**叠加图**逐项核查：是否漏标题目/小题/手写、边界是否切字或包入大块空白答题区、是否误框标题/二维码、并排配图是否绑错题号。"

    reg_summary = "\n".join(
        f"- {r.region_id}: label={r.q_label}, bind={r.bind_id}, parent={r.parent_bind_id}, cat={r.category}, bbox={list(r.bbox_norm)}, cap={r.figure_caption}, comp={r.completeness}"
        for r in regions
    )

    return f"""请对照 **图1（Page {page_index} 叠加标注图）**、**图2（无遮挡原图）** 及附带的局部标尺放大图，结合以下清单与自动诊断执行**精准质检与返修**：

### 当前区域清单
{reg_summary or '(无区域)'}

### 自动规则与像素审计诊断
{issue_lines}

### 强制核查项
1. 所有 `[ERROR]` 项必须全部修复（重叠、自相交、图题不匹配、悬挂关系、空页等）；
2. 对照干净原图检查所有 `UNCOVERED_INK_BLOCK` 是否为漏标题目/小题/配图/手写；
3. 检查所有 `EXCESSIVE_WHITESPACE_BOX` / `BORDER_INK_CLIP` 是否包入大块空白或切到笔画；
4. 检查同大题的小题、手写、公共材料关系绑定是否完整无遗漏。

请严格按 system prompt 的增量 patch JSON 格式输出。"""


def build_stage3_cross_page_prompt(
    prev_page: PageAnnotation,
    next_page: PageAnnotation,
    active_shared: list[LogicalEntity],
) -> str:
    tail_regs = sorted(
        [r for r in prev_page.regions if r.category != "handwritten_answer"],
        key=lambda r: (r.column_index, r.bbox_norm[3]),
    )[-4:]
    head_regs = sorted(
        [r for r in next_page.regions if r.category != "handwritten_answer"],
        key=lambda r: (r.column_index, r.bbox_norm[1]),
    )[:4]

    def _fmt(regs: list[RegionAnnotation]) -> str:
        return "\n".join(
            f"  - {r.region_id} | label={r.q_label} | bind={r.bind_id} | cat={r.category} | "
            f"no={r.printed_no} | mid_start={r.starts_mid_sentence} | end_inc={r.ends_incomplete} | "
            f"scope={r.shared_scope_hint} | first='{r.first_line_snippet[:50]}' | last='{r.last_line_snippet[:50]}'"
            for r in regs
        ) or "  (无)"

    shared_txt = "\n".join(
        f"  - {m.bind_id} ({m.q_label}, P{m.page_indices}): snippet='{m.first_line_snippet[:60]}'"
        for m in active_shared
    ) or "  (无)"

    return f"""你是多页试卷跨页衔接审校专家。请观察左右拼接对照图：
- 左图 = Page {prev_page.page_index}（印刷页码: {prev_page.printed_page_no or '未知'}）底部区域
- 右图 = Page {next_page.page_index}（印刷页码: {next_page.printed_page_no or '未知'}）顶部区域

### 左页底部候选区域
{_fmt(tail_regs)}

### 右页顶部候选区域
{_fmt(head_regs)}

### 当前可能跨页生效的公共题干/材料
{shared_txt}

### 判断准则（极其重要：严防缺页误拼接！）
1. 若左右两页印刷页码跳跃（如第 3 页跳到第 5 页），或左页结尾与右页开头句法/数学符号/小题号（如左页止于第 5 题，右页顶部是第 9 题残尾）不连贯 → 必须判定为 `discontinuous_missing_page`，**严禁合并**，并分别标残缺！
2. 若右页顶部确为左页底部题目的自然延续（句子衔接、`(1)→(2)`、`A.B.→C.D.`、或「图见下页」配图）→ 输出 `merge_continuations`！
3. 若右页的公共题干续段接续左页公共题干 → 同理加入 `merge_continuations`；若右页独立题目（如 Q12、Q13）仍属于左页公共题干范围（如「完成 10~13 题」）→ 输出 `shared_links`！

请严格输出 JSON（不要附加解释）：
```json
{{
  "pages_continuous": true,
  "discontinuity_reason": null,
  "merge_continuations": [
    {{
      "prev_bind_id": "bind_p0_L_q7",
      "next_bind_id": "bind_p1_L_cont",
      "prev_region_id": "p0_r12",
      "next_region_id": "p1_r01",
      "relation_type": "continuation_of",
      "reason": "左页底止于(1)求证...，右页顶无主序号直接以(2)求...接续"
    }}
  ],
  "shared_links": [
    {{
      "question_bind_id": "bind_p1_L_q12",
      "material_bind_id": "bind_p0_L_m1",
      "relation_type": "uses_shared_stem",
      "reason": "公共材料声明完成10~13题"
    }}
  ],
  "mark_incomplete": [
    {{
      "bind_id": "bind_p0_L_q5",
      "completeness": "incomplete_tail",
      "reason": "缺中间页导致后半段丢失"
    }}
  ]
}}
```"""


def _coerce_category(raw: Any) -> RegionCategory:
    s = str(raw or "question").strip().lower()
    if s in CATEGORY_SPEC_MAP:
        return s  # type: ignore[return-value]
    aliases: dict[str, RegionCategory] = {
        "stem": "question_stem",
        "subquestion": "sub_question",
        "sub": "sub_question",
        "fig": "figure",
        "image": "figure",
        "diagram": "figure",
        "shared_material": "shared_stem",
        "reading_passage": "shared_stem",
        "cloze_passage": "shared_stem",
        "handwriting": "handwritten_answer",
        "answer": "handwritten_answer",
        "example": "example_question",
        "solution": "printed_solution",
        "analysis": "printed_solution",
    }
    return aliases.get(s, "question")


def _coerce_completeness(raw: Any) -> CompletenessStatus:
    s = str(raw or "complete").strip().lower()
    valid = {
        "complete",
        "incomplete_head",
        "incomplete_tail",
        "incomplete_cropped",
        "incomplete_missing_ref",
        "incomplete_orphan_figure",
        "incomplete_occluded",
    }
    if s in valid:
        return s  # type: ignore[return-value]
    if "head" in s:
        return "incomplete_head"
    if "tail" in s:
        return "incomplete_tail"
    if "crop" in s or "clip" in s:
        return "incomplete_cropped"
    if "orphan" in s:
        return "incomplete_orphan_figure"
    if "miss" in s or "ref" in s:
        return "incomplete_missing_ref"
    if "occlu" in s or "blur" in s:
        return "incomplete_occluded"
    return "complete"


def _coerce_relation_type(raw: Any) -> RelationType:
    s = str(raw or "part_of").strip().lower()
    valid = {
        "part_of",
        "continuation_of",
        "sub_question_of",
        "uses_shared_stem",
        "uses_shared_figure",
        "figure_of",
        "handwriting_of",
        "solution_of",
    }
    if s in valid:
        return s  # type: ignore[return-value]
    return "part_of"


def _extract_polygon_with_clamped_flag(entry: dict[str, Any]) -> tuple[list[tuple[float, float]] | None, bool]:
    raw_poly = entry.get("polygon") or entry.get("polygon_norm")
    if isinstance(raw_poly, list) and len(raw_poly) >= 3:
        pts: list[tuple[float, float]] = []
        clamped_far = False
        for p in raw_poly:
            if isinstance(p, (list, tuple)) and len(p) >= 2:
                fx, fy = float(p[0]), float(p[1])
            elif isinstance(p, dict) and "x" in p and "y" in p:
                fx, fy = float(p["x"]), float(p["y"])
            else:
                continue
            if fx < -15.0 or fx > 1015.0 or fy < -15.0 or fy > 1015.0:
                clamped_far = True
            pts.append((fx, fy))
        cleaned = clamp_polygon_norm(pts)
        if len(cleaned) >= 3:
            return cleaned, clamped_far
    raw_bb = entry.get("bbox") or entry.get("bbox_norm")
    if isinstance(raw_bb, (list, tuple)) and len(raw_bb) == 4:
        vals = [float(v) for v in raw_bb]
        clamped_far = any(v < -15.0 or v > 1015.0 for v in vals)
        return clamp_polygon_norm(bbox_to_polygon(vals)), clamped_far
    if isinstance(raw_bb, dict) and all(k in raw_bb for k in ("xmin", "ymin", "xmax", "ymax")):
        vals = [float(raw_bb["xmin"]), float(raw_bb["ymin"]), float(raw_bb["xmax"]), float(raw_bb["ymax"])]
        clamped_far = any(v < -15.0 or v > 1015.0 for v in vals)
        return clamp_polygon_norm(bbox_to_polygon(vals)), clamped_far
    return None, False


def _extract_polygon_from_entry(entry: dict[str, Any]) -> list[tuple[float, float]] | None:
    poly, _ = _extract_polygon_with_clamped_flag(entry)
    return poly


def parse_stage1_page_response(
    raw_text: str,
    *,
    page_index: int,
    image_id: str,
    image_name: str,
    width: int,
    height: int,
    layout_prior: dict[str, Any],
) -> tuple[PageAnnotation, list[RelationEdge]]:
    """Parse Stage 1 VLM JSON into a validated PageAnnotation and local RelationEdges."""
    payload = _extract_json_payload(raw_text)
    raw_layout = str(payload.get("layout_type") or layout_prior.get("suggested_layout") or "double_column")
    valid_layouts = {"single_column", "double_column", "triple_column", "mixed", "double_spread", "non_question"}
    layout_type: LayoutType = raw_layout if raw_layout in valid_layouts else "double_column"  # type: ignore[assignment]

    printed_page_no = payload.get("printed_page_no")
    printed_page_no_str = str(printed_page_no).strip() if printed_page_no not in (None, "") else None
    section_titles = [
        str(t).strip() for t in (payload.get("section_titles") or []) if isinstance(t, str) and t.strip()
    ]
    col_splits = list(layout_prior.get("column_splits_norm") or [])

    raw_regions = payload.get("regions") or payload.get("items") or []
    regions: list[RegionAnnotation] = []
    relations: list[RelationEdge] = []
    local_key_to_bind: dict[str, str] = {}

    def _to_global_bind(local_key: str) -> str:
        k = local_key.strip()
        if k.startswith("bind_"):
            return k
        if k not in local_key_to_bind:
            safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", k).strip("_") or f"e{len(local_key_to_bind) + 1}"
            local_key_to_bind[k] = f"bind_p{page_index}_{safe}"
        return local_key_to_bind[k]

    rel_counter = 1
    for idx, entry in enumerate(raw_regions, start=1):
        if not isinstance(entry, dict):
            continue
        poly, clamped_far = _extract_polygon_with_clamped_flag(entry)
        if poly is None:
            continue
        category = _coerce_category(entry.get("category"))
        q_label = str(entry.get("q_label") or entry.get("label") or f"Q{idx}").strip()
        local_key = str(entry.get("local_bind_key") or entry.get("bind_id") or f"r{idx}").strip()
        bind_id = _to_global_bind(local_key)

        raw_parent = entry.get("parent_local_key") or entry.get("parent_bind_id")
        parent_bind = _to_global_bind(str(raw_parent)) if raw_parent not in (None, "") else None

        clipped_raw = entry.get("clipped_edges") or []
        clipped: list[ClippedEdge] = [
            e for e in clipped_raw if isinstance(e, str) and e in ("top", "bottom", "left", "right")
        ]  # type: ignore[misc]
        missing_refs = [
            str(m).strip() for m in (entry.get("missing_refs") or []) if isinstance(m, str) and m.strip()
        ]

        reg = RegionAnnotation(
            region_id=f"p{page_index}_r{idx:02d}",
            page_index=page_index,
            q_label=q_label,
            bind_id=bind_id,
            root_bind_id=bind_id,
            parent_bind_id=parent_bind,
            category=category,
            polygon_norm=poly,
            printed_no=str(entry["printed_no"]).strip() if entry.get("printed_no") not in (None, "") else None,
            figure_caption=(
                str(entry["figure_caption"]).strip() if entry.get("figure_caption") not in (None, "") else None
            ),
            shared_scope_hint=(
                str(entry["shared_scope_hint"]).strip()
                if entry.get("shared_scope_hint") not in (None, "")
                else None
            ),
            completeness=_coerce_completeness(entry.get("completeness")),
            incomplete_reason=(
                str(entry["incomplete_reason"]).strip()
                if entry.get("incomplete_reason") not in (None, "")
                else None
            ),
            clipped_edges=clipped,
            missing_refs=missing_refs,
            starts_mid_sentence=bool(entry.get("starts_mid_sentence", False)),
            ends_incomplete=bool(entry.get("ends_incomplete", False)),
            first_line_snippet=str(entry.get("first_line_snippet") or "").strip(),
            last_line_snippet=str(entry.get("last_line_snippet") or "").strip(),
            raw_coord_clamped=clamped_far,
        )
        sync_region_geometry(reg, width, height)
        if col_splits:
            reg.column_index = assign_column_index(reg.bbox_norm, col_splits)
        regions.append(reg)

        # Auto-emit structural relations from parent_local_key & shared_material_keys
        if parent_bind and parent_bind != bind_id:
            inferred_rel: RelationType = "part_of"
            if category == "sub_question":
                inferred_rel = "sub_question_of"
            elif category == "handwritten_answer":
                inferred_rel = "handwriting_of"
            elif category == "printed_solution":
                inferred_rel = "solution_of"
            elif category in AUXILIARY_CATEGORIES:
                inferred_rel = "figure_of"
            relations.append(
                RelationEdge(
                    relation_id=f"rel_p{page_index}_{rel_counter:03d}",
                    type=inferred_rel,
                    source_bind_id=bind_id,
                    target_bind_id=parent_bind,
                    source_region_id=reg.region_id,
                )
            )
            rel_counter += 1

        for mk in entry.get("shared_material_keys") or []:
            if not isinstance(mk, str) or not mk.strip():
                continue
            m_bind = _to_global_bind(mk)
            relations.append(
                RelationEdge(
                    relation_id=f"rel_p{page_index}_{rel_counter:03d}",
                    type="uses_shared_stem",
                    source_bind_id=bind_id,
                    target_bind_id=m_bind,
                    source_region_id=reg.region_id,
                )
            )
            rel_counter += 1

    # Explicit relations emitted by model
    for r_entry in payload.get("relations") or []:
        if not isinstance(r_entry, dict):
            continue
        sk = r_entry.get("source_local_key") or r_entry.get("source_bind_id")
        tk = r_entry.get("target_local_key") or r_entry.get("target_bind_id")
        if not sk or not tk:
            continue
        relations.append(
            RelationEdge(
                relation_id=f"rel_p{page_index}_{rel_counter:03d}",
                type=_coerce_relation_type(r_entry.get("type")),
                source_bind_id=_to_global_bind(str(sk)),
                target_bind_id=_to_global_bind(str(tk)),
                note=str(r_entry.get("note") or "").strip(),
            )
        )
        rel_counter += 1

    page = PageAnnotation(
        page_index=page_index,
        image_id=image_id,
        image_name=image_name,
        width=width,
        height=height,
        printed_page_no=printed_page_no_str,
        layout_type=layout_type,
        column_splits_norm=col_splits,
        section_titles=section_titles,
        regions=regions,
    )
    return page, relations


def apply_stage2_patches(
    doc: QuestionDetectionDocument,
    page_index: int,
    patches: list[dict[str, Any]],
) -> int:
    """Apply VLM incremental repair patches to a single page. Returns count of applied edits."""
    page = next((p for p in doc.pages if p.page_index == page_index), None)
    if page is None:
        return 0
    applied = 0
    next_idx = max((int(match.group(1)) for region in page.regions
                    if (match := re.fullmatch(rf"p{page_index}_r(\d+)", region.region_id))), default=0) + 1

    for patch in patches:
        if not isinstance(patch, dict):
            continue
        op = str(patch.get("op") or "").strip().lower()
        if op == "delete":
            rid = str(patch.get("region_id") or "")
            removed = next((region for region in page.regions if region.region_id == rid), None)
            if removed is None:
                continue
            page.regions.remove(removed)
            remaining = [region for part in doc.pages for region in part.regions]
            last = not any(region.bind_id == removed.bind_id for region in remaining)
            doc.relations = [edge for edge in doc.relations
                             if rid not in (edge.source_region_id, edge.target_region_id)
                             and not (last and removed.bind_id in (edge.source_bind_id, edge.target_bind_id))]
            if last:
                for region in remaining:
                    if region.parent_bind_id == removed.bind_id:
                        region.parent_bind_id = None
            applied += 1
        elif op in ("update", "rebind"):
            rid = str(patch.get("region_id") or "")
            reg = next((r for r in page.regions if r.region_id == rid), None)
            if reg is None:
                continue
            old_bind = reg.bind_id
            old_parent = reg.parent_bind_id
            poly, clamped_far = _extract_polygon_with_clamped_flag(patch)
            if poly is not None:
                reg.polygon_norm = poly
                reg.raw_coord_clamped = clamped_far
            if patch.get("category"):
                reg.category = _coerce_category(patch["category"])
            if patch.get("q_label"):
                reg.q_label = str(patch["q_label"]).strip()
            if patch.get("bind_id"):
                new_bind = str(patch["bind_id"]).strip()
                if new_bind and new_bind != old_bind:
                    reg.bind_id = new_bind
                    still_has_old = any(
                        r.bind_id == old_bind for part in doc.pages for r in part.regions
                    )
                    for edge in doc.relations:
                        if edge.source_region_id == rid or (not still_has_old and edge.source_bind_id == old_bind):
                            edge.source_bind_id = new_bind
                        if edge.target_region_id == rid or (not still_has_old and edge.target_bind_id == old_bind):
                            edge.target_bind_id = new_bind
                    if not still_has_old:
                        for part in doc.pages:
                            for r in part.regions:
                                if r.parent_bind_id == old_bind:
                                    r.parent_bind_id = new_bind
            if "parent_bind_id" in patch:
                raw_pb = patch["parent_bind_id"]
                new_parent = str(raw_pb).strip() if raw_pb else None
                reg.parent_bind_id = new_parent
                if new_parent and new_parent != reg.bind_id and new_parent != old_parent:
                    inferred_rel: RelationType = "part_of"
                    if reg.category == "sub_question":
                        inferred_rel = "sub_question_of"
                    elif reg.category == "handwritten_answer":
                        inferred_rel = "handwriting_of"
                    elif reg.category == "printed_solution":
                        inferred_rel = "solution_of"
                    elif reg.category in AUXILIARY_CATEGORIES:
                        inferred_rel = "figure_of"
                    doc.relations.append(
                        RelationEdge(
                            relation_id=f"rel_p{page_index}_rep_{len(doc.relations) + 1:03d}",
                            type=inferred_rel,
                            source_bind_id=reg.bind_id,
                            target_bind_id=new_parent,
                            source_region_id=reg.region_id,
                        )
                    )
            if patch.get("completeness"):
                reg.completeness = _coerce_completeness(patch["completeness"])
            if "figure_caption" in patch:
                reg.figure_caption = str(patch["figure_caption"]).strip() if patch["figure_caption"] else None
            sync_region_geometry(reg, page.width, page.height)
            applied += 1
        elif op == "add":
            entry = patch.get("region") if isinstance(patch.get("region"), dict) else patch
            poly, clamped_far = _extract_polygon_with_clamped_flag(entry)
            if poly is None:
                continue
            cat = _coerce_category(entry.get("category"))
            q_label = str(entry.get("q_label") or f"Q{next_idx}").strip()
            raw_bind = str(entry.get("bind_id") or entry.get("local_bind_key") or f"bind_p{page_index}_add{next_idx}").strip()
            if not raw_bind.startswith("bind_"):
                raw_bind = f"bind_p{page_index}_{raw_bind}"
            raw_parent = entry.get("parent_bind_id") or entry.get("parent_local_key")
            parent_bind = str(raw_parent).strip() if raw_parent else None
            if parent_bind and not parent_bind.startswith("bind_"):
                parent_bind = f"bind_p{page_index}_{parent_bind}"
            reg = RegionAnnotation(
                region_id=f"p{page_index}_r{next_idx:02d}",
                page_index=page_index,
                q_label=q_label,
                bind_id=raw_bind,
                root_bind_id=raw_bind,
                parent_bind_id=parent_bind,
                category=cat,
                polygon_norm=poly,
                printed_no=str(entry["printed_no"]).strip() if entry.get("printed_no") else None,
                figure_caption=str(entry["figure_caption"]).strip() if entry.get("figure_caption") else None,
                completeness=_coerce_completeness(entry.get("completeness")),
                raw_coord_clamped=clamped_far,
            )
            sync_region_geometry(reg, page.width, page.height)
            page.regions.append(reg)
            # Emit structural relation edges so normalize_document keeps entities & relations synchronized
            if parent_bind and parent_bind != raw_bind:
                inferred_rel = "part_of"
                if cat == "sub_question":
                    inferred_rel = "sub_question_of"
                elif cat == "handwritten_answer":
                    inferred_rel = "handwriting_of"
                elif cat == "printed_solution":
                    inferred_rel = "solution_of"
                elif cat in AUXILIARY_CATEGORIES:
                    inferred_rel = "figure_of"
                doc.relations.append(
                    RelationEdge(
                        relation_id=f"rel_p{page_index}_add_{len(doc.relations) + 1:03d}",
                        type=inferred_rel,
                        source_bind_id=raw_bind,
                        target_bind_id=parent_bind,
                        source_region_id=reg.region_id,
                    )
                )
            for mk in entry.get("shared_material_keys") or []:
                if not isinstance(mk, str) or not mk.strip():
                    continue
                m_bind = mk.strip()
                if not m_bind.startswith("bind_"):
                    m_bind = f"bind_p{page_index}_{m_bind}"
                doc.relations.append(
                    RelationEdge(
                        relation_id=f"rel_p{page_index}_add_{len(doc.relations) + 1:03d}",
                        type="uses_shared_stem",
                        source_bind_id=raw_bind,
                        target_bind_id=m_bind,
                        source_region_id=reg.region_id,
                    )
                )
            next_idx += 1
            applied += 1
        elif op == "add_relation":
            src_b = str(patch.get("source_bind_id") or "").strip()
            tgt_b = str(patch.get("target_bind_id") or "").strip()
            if src_b and tgt_b:
                doc.relations.append(
                    RelationEdge(
                        relation_id=str(patch.get("relation_id") or f"rel_p{page_index}_rep_{len(doc.relations) + 1:03d}"),
                        type=_coerce_relation_type(patch.get("type")),
                        source_bind_id=src_b,
                        target_bind_id=tgt_b,
                        source_region_id=patch.get("source_region_id"),
                        target_region_id=patch.get("target_region_id"),
                        note=str(patch.get("note") or "").strip(),
                    )
                )
                applied += 1
        elif op == "delete_relation":
            rel_id = str(patch.get("relation_id") or "").strip()
            before_n = len(doc.relations)
            doc.relations = [e for e in doc.relations if e.relation_id != rel_id]
            if len(doc.relations) < before_n:
                applied += 1

    return applied


def merge_cross_page_bind_ids(
    doc: QuestionDetectionDocument,
    prev_bind_id: str,
    next_bind_id: str,
    *,
    relation_type: RelationType = "continuation_of",
    prev_region_id: str | None = None,
    next_region_id: str | None = None,
    note: str = "",
) -> bool:
    """Merge `next_bind_id` into `prev_bind_id` across pages while preserving explicit continuity relation."""
    if not prev_bind_id or not next_bind_id or prev_bind_id == next_bind_id:
        return False
    prev_regs = [r for p in doc.pages for r in p.regions if r.bind_id == prev_bind_id]
    next_regs = [r for p in doc.pages for r in p.regions if r.bind_id == next_bind_id]
    if not prev_regs or not next_regs:
        return False

    base_label = _strip_part_suffix(prev_regs[0].q_label)
    for r in next_regs:
        r.bind_id = prev_bind_id
        r.root_bind_id = prev_regs[0].root_bind_id or prev_bind_id
        r.q_label = base_label
        if r.completeness == "incomplete_head":
            r.completeness = "complete"
            r.incomplete_reason = None
    for r in prev_regs:
        if r.completeness == "incomplete_tail":
            r.completeness = "complete"
            r.incomplete_reason = None

    # Remap any child/relation pointing to next_bind_id
    for p in doc.pages:
        for r in p.regions:
            if r.parent_bind_id == next_bind_id:
                r.parent_bind_id = prev_bind_id
    for rel in doc.relations:
        if rel.source_bind_id == next_bind_id:
            rel.source_bind_id = prev_bind_id
        if rel.target_bind_id == next_bind_id:
            rel.target_bind_id = prev_bind_id

    doc.relations.append(
        RelationEdge(
            relation_id=f"rel_cp_{len(doc.relations) + 1:03d}",
            type=relation_type,
            source_bind_id=prev_bind_id,
            target_bind_id=prev_bind_id,
            source_region_id=prev_region_id or prev_regs[-1].region_id,
            target_region_id=next_region_id or next_regs[0].region_id,
            cross_page=True,
            note=note or "跨页连续合并",
        )
    )
    return True


def run_global_completeness_audit(doc: QuestionDetectionDocument) -> None:
    """Stage 4 deterministic completeness audit across first/last pages, figure refs, and orphan figures."""
    if not doc.pages:
        return
    entity_map = {e.bind_id: e for e in doc.entities}

    # 1. First page orphan head -> incomplete_head
    first_page = doc.pages[0]
    first_non_hw = [r for r in first_page.regions if r.category != "handwritten_answer"]
    if first_non_hw:
        top_reg = min(first_non_hw, key=lambda r: (r.column_index, r.bbox_norm[1]))
        if top_reg.starts_mid_sentence and top_reg.completeness == "complete":
            top_reg.completeness = "incomplete_head"
            top_reg.incomplete_reason = top_reg.incomplete_reason or "首页顶部起于题中残段（缺上一页）"

    # 2. Last page open tail -> incomplete_tail
    last_page = doc.pages[-1]
    last_non_hw = [r for r in last_page.regions if r.category != "handwritten_answer"]
    if last_non_hw:
        bot_reg = max(last_non_hw, key=lambda r: (r.column_index, r.bbox_norm[3]))
        if bot_reg.ends_incomplete and bot_reg.completeness == "complete":
            bot_reg.completeness = "incomplete_tail"
            bot_reg.incomplete_reason = bot_reg.incomplete_reason or "末页底部未完（缺下一页）"

    # 3. Orphan figures (entire entity consists only of figure/table with no parent question)
    linked_fig_sources = {r.source_bind_id for r in doc.relations if r.type in ("figure_of", "uses_shared_figure")}
    for page in doc.pages:
        for reg in page.regions:
            if reg.category in AUXILIARY_CATEGORIES and not reg.parent_bind_id and reg.bind_id not in linked_fig_sources:
                same_bind = [r for p in doc.pages for r in p.regions if r.bind_id == reg.bind_id]
                if all(r.category in AUXILIARY_CATEGORIES for r in same_bind) and reg.completeness == "complete":
                    reg.completeness = "incomplete_orphan_figure"
                    reg.incomplete_reason = reg.incomplete_reason or "孤立配图，全序列中缺少对应题干"

            # 4. Explicit missing_refs -> incomplete_missing_ref
            if reg.missing_refs and reg.completeness == "complete":
                ent = entity_map.get(reg.bind_id)
                has_fig = bool(ent and (ent.figure_region_ids or ent.shared_material_bind_ids))
                if not has_fig:
                    reg.completeness = "incomplete_missing_ref"
                    reg.incomplete_reason = reg.incomplete_reason or f"缺失引用资源: {', '.join(reg.missing_refs)}"


def _propagate_shared_material_scopes(doc: QuestionDetectionDocument) -> int:
    """Deterministically link questions whose printed_no falls in an active shared material's numeric range
    (e.g. '完成10~13题') across the same and subsequent pages."""
    added = 0
    existing = {(r.source_bind_id, r.target_bind_id) for r in doc.relations}
    for p_idx, page in enumerate(doc.pages):
        for reg in page.regions:
            if reg.category not in SHARED_CATEGORIES or not reg.shared_scope_hint:
                continue
            m = _RANGE_SCOPE_RE.search(reg.shared_scope_hint)
            if not m:
                continue
            lo, hi = int(m.group(1)), int(m.group(2))
            if hi < lo or hi - lo > 40:
                continue
            rel_type: RelationType = (
                "uses_shared_figure" if reg.category in ("shared_figure", "shared_table") else "uses_shared_stem"
            )
            # Search this page and up to 2 subsequent pages
            for q_page in doc.pages[p_idx : min(len(doc.pages), p_idx + 3)]:
                for qreg in q_page.regions:
                    if qreg.category not in ("question", "question_stem", "sub_question"):
                        continue
                    if not qreg.printed_no or not qreg.printed_no.isdigit():
                        continue
                    qno = int(qreg.printed_no)
                    if lo <= qno <= hi and (qreg.bind_id, reg.bind_id) not in existing:
                        doc.relations.append(
                            RelationEdge(
                                relation_id=f"rel_scope_{len(doc.relations) + 1:03d}",
                                type=rel_type,
                                source_bind_id=qreg.bind_id,
                                target_bind_id=reg.bind_id,
                                cross_page=q_page.page_index != p_idx,
                                note=f"作用域自动匹配: {reg.shared_scope_hint}",
                            )
                        )
                        existing.add((qreg.bind_id, reg.bind_id))
                        added += 1
    return added


# ---------------------------------------------------------------------------
# 9. Five-Stage Closed-Loop Multi-Page Auto-Annotation Harness
# ---------------------------------------------------------------------------


class QuestionDetectionHarness:
    """5-stage closed-loop multi-page question detection & relation-graph auto-labeling harness."""

    def __init__(self, vlm: RefDetAgent, verifier_vlm: RefDetAgent | None = None):
        self.vlm = vlm
        self.verifier_vlm = verifier_vlm

    @classmethod
    def from_env(
        cls,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        verifier_model: str | None = None,
    ) -> QuestionDetectionHarness:
        load_dotenv_files()
        resolved_base = (
            (base_url or "").strip()
            or os.getenv("QDET_BASE_URL", "").strip()
            or os.getenv("REFDET_BASE_URL", "").strip()
        )
        if not resolved_base:
            raise LookupError("尚未配置多模态模型服务 QDET_BASE_URL / REFDET_BASE_URL。")
        resolved_key = (
            api_key
            if api_key is not None
            else (os.getenv("QDET_API_KEY", "").strip() or os.getenv("REFDET_API_KEY", "").strip())
        )
        resolved_model = (
            (model or "").strip()
            or os.getenv("QDET_MODEL", "").strip()
            or os.getenv("REFDET_MODEL", "doubao-seed-2-1-pro-260915").strip()
            or "doubao-seed-2-1-pro-260915"
        )
        resolved_verifier = (
            (verifier_model or "").strip()
            or os.getenv("QDET_VERIFIER_MODEL", "").strip()
        )
        vlm = RefDetAgent(base_url=resolved_base, api_key=resolved_key, model=resolved_model)
        v_agent = (
            RefDetAgent(base_url=resolved_base, api_key=resolved_key, model=resolved_verifier)
            if resolved_verifier and resolved_verifier != resolved_model
            else None
        )
        return cls(vlm=vlm, verifier_vlm=v_agent)

    async def _call_vlm_json(
        self,
        *,
        system_prompt: str,
        user_text: str,
        image_urls: list[str],
        stage: str,
        temperature: float,
        pricing: PricingConfig,
    ) -> tuple[str, TokenUsage]:
        client_agent = (
            self.verifier_vlm
            if (self.verifier_vlm is not None and stage.startswith(("Stage2", "Stage3")))
            else self.vlm
        )
        effective_pricing = (
            resolve_pricing_for_model(client_agent.model)
            if client_agent is not self.vlm
            else pricing
        )
        content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
        for url in image_urls:
            content.append({"type": "image_url", "image_url": {"url": url}})
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ]

        last_text = ""
        last_usage: TokenUsage | None = None
        for attempt in range(2):
            payload: dict[str, Any] = {
                "model": client_agent.model,
                "temperature": temperature,
                "messages": messages,
            }
            if client_agent.reasoning_effort:
                payload["reasoning_effort"] = client_agent.reasoning_effort

            async with httpx.AsyncClient(timeout=client_agent.timeout) as client:
                response = await client.post(
                    client_agent._endpoint(),
                    json=payload,
                    headers=client_agent._headers(),
                )
                client_agent._raise_for_status(response)
                body = response.json()
                raw_text = client_agent._extract_message_content(body)

            usage = compute_token_usage(
                body.get("usage"),
                effective_pricing,
                stage=stage if attempt == 0 else f"{stage}-retry",
                model=str(body.get("model") or client_agent.model),
            )
            last_text, last_usage = raw_text, usage
            try:
                _extract_json_payload(raw_text)
                return raw_text, usage
            except ValueError:
                if attempt == 0:
                    messages.append({"role": "assistant", "content": raw_text})
                    messages.append(
                        {
                            "role": "user",
                            "content": "你刚才的输出不是合法 JSON。请严格只输出一个符合要求的合法 JSON 对象，不要包含任何多余说明。",
                        }
                    )
        assert last_usage is not None
        return last_text, last_usage

    async def arun(
        self,
        pages: list[dict[str, Any]],
        *,
        document_name: str = "多页题目检测文档",
        config: QuestionDetConfig | None = None,
        on_event: Callable[[dict[str, Any]], Awaitable[None] | None] | None = None,
    ) -> QuestionDetRunResult:
        """Execute full 5-stage multi-page question detection pipeline.

        `pages`: ordered list of dicts `{image: path_or_data_url, name?: str, id?: str, width?: int, height?: int}`.
        """
        cfg = config or QuestionDetConfig()
        pricing = resolve_pricing_for_model(self.vlm.model)
        usages: list[TokenUsage] = []
        stages: list[QuestionDetStageTrace] = []
        repair_count = 0
        cross_page_decisions: list[dict[str, Any]] = []

        async def emit(evt: dict[str, Any]) -> None:
            if on_event is not None:
                res = on_event(evt)
                if res is not None:
                    await res

        def _cum_cost() -> float:
            return round(sum(u.total_cost for u in usages), 6)

        await emit(
            {
                "type": "start",
                "document_name": document_name,
                "page_count": len(pages),
                "model": self.vlm.model,
                "max_cost_cny": cfg.max_cost_cny,
                "pricing": pricing.model_dump(),
            }
        )

        # ---- Stage 0: Multi-Page Ingestion & Layout Priors ----
        t0 = time.perf_counter()
        await emit({"type": "stage_start", "stage": "ingest", "label": "多页摄取与版面先验"})
        ingested: list[tuple[str, str, ImageSource, dict[str, Any]]] = []
        for idx, item in enumerate(pages):
            img_ref = item["image"]
            name = str(item.get("name") or (Path(img_ref).name if isinstance(img_ref, (str, Path)) and not str(img_ref).startswith("data:") else f"page_{idx}.jpg"))
            img_id = str(item.get("id") or f"page-{idx:02d}-{uuid.uuid4().hex[:6]}")
            src = await ingest_image(img_ref, width=item.get("width"), height=item.get("height"))
            prior = analyze_page_layout_prior(src)
            ingested.append((img_id, name, src, prior))
            await emit(
                {
                    "type": "page_ingested",
                    "page_index": idx,
                    "name": name,
                    "width": src.width,
                    "height": src.height,
                    "layout_prior": prior,
                }
            )
        stages.append(
            QuestionDetStageTrace(
                stage="ingest",
                label="多页摄取与版面先验",
                duration_ms=int((time.perf_counter() - t0) * 1000),
                summary=f"载入 {len(ingested)} 页图像并完成栏线与版面先验分析",
            )
        )

        # ---- Stage 1: Concurrent Per-Page Atomic Fine-Grained Detection ----
        t1 = time.perf_counter()
        await emit({"type": "stage_start", "stage": "detect", "label": "单页细粒度多边形检测"})
        sys_prompt = build_stage1_system_prompt(cfg.policy)
        stage2_sys_prompt = build_stage2_system_prompt(cfg.policy)
        if cfg.verifier_model and cfg.verifier_model.strip() and cfg.verifier_model.strip() != self.vlm.model and self.verifier_vlm is None:
            self.verifier_vlm = RefDetAgent(
                base_url=self.vlm.base_url,
                api_key=self.vlm.api_key,
                model=cfg.verifier_model.strip(),
                timeout=self.vlm.timeout,
            )
        sem = asyncio.Semaphore(cfg.concurrency)
        budget_lock = asyncio.Lock()
        page_results: list[tuple[PageAnnotation, list[RelationEdge]] | None] = [None] * len(ingested)
        detect_failures: list[str] = []

        async def _detect_one(idx: int) -> None:
            img_id, name, src, prior = ingested[idx]
            async with sem:
                async with budget_lock:
                    if _cum_cost() >= cfg.max_cost_cny:
                        detect_failures.append(f"Page {idx} 因达到预算上限跳过")
                        page_results[idx] = (
                            PageAnnotation(
                                page_index=idx,
                                image_id=img_id,
                                image_name=name,
                                width=src.width,
                                height=src.height,
                                layout_type=prior["suggested_layout"],
                                column_splits_norm=prior["column_splits_norm"],
                            ),
                            [],
                        )
                        return
                await emit({"type": "page_start", "stage": "detect", "page_index": idx, "name": name})
                splits_hint = (
                    f"参考栏线 x≈{prior['column_splits_norm']}，疑似版式 {prior['suggested_layout']}"
                    if prior["column_splits_norm"]
                    else f"疑似版式 {prior['suggested_layout']}"
                )
                user_text = (
                    f"请对第 {idx} 页（{name}，分辨率 {src.width}x{src.height}，{splits_hint}）执行全量细粒度多边形题目检测与关系标注。"
                )
                if cfg.extra_instruction.strip():
                    user_text += f"\n补充要求：{cfg.extra_instruction.strip()}"

                raw_reply, usage = await self._call_vlm_json(
                    system_prompt=sys_prompt,
                    user_text=user_text,
                    image_urls=[src.data_url],
                    stage=f"Stage1-Page{idx}",
                    temperature=cfg.temperature,
                    pricing=pricing,
                )
                async with budget_lock:
                    usages.append(usage)
                try:
                    p_ann, p_rels = parse_stage1_page_response(
                        raw_reply,
                        page_index=idx,
                        image_id=img_id,
                        image_name=name,
                        width=src.width,
                        height=src.height,
                        layout_prior=prior,
                    )
                except Exception as exc:
                    detect_failures.append(f"Page {idx} JSON 解析失败: {exc}")
                    p_ann = PageAnnotation(
                        page_index=idx,
                        image_id=img_id,
                        image_name=name,
                        width=src.width,
                        height=src.height,
                        layout_type=prior["suggested_layout"],
                        column_splits_norm=prior["column_splits_norm"],
                    )
                    p_rels = []
                page_results[idx] = (p_ann, p_rels)
                await emit(
                    {
                        "type": "page_detected",
                        "page_index": idx,
                        "name": name,
                        "region_count": len(p_ann.regions),
                        "layout_type": p_ann.layout_type,
                        "printed_page_no": p_ann.printed_page_no,
                        "cumulative_cost": _cum_cost(),
                    }
                )

        await asyncio.gather(*(_detect_one(i) for i in range(len(ingested))))

        doc = QuestionDetectionDocument(
            document_id=f"qdoc_{uuid.uuid4().hex[:10]}",
            document_name=document_name,
            policy=cfg.policy,
            pages=[res[0] for res in page_results if res is not None],
            relations=[rel for res in page_results if res is not None for rel in res[1]],
        )
        normalize_document(doc)
        stages.append(
            QuestionDetStageTrace(
                stage="detect",
                label="单页细粒度多边形检测",
                status="degraded" if detect_failures else "completed",
                duration_ms=int((time.perf_counter() - t1) * 1000),
                summary=(
                    f"初检 {sum(len(p.regions) for p in doc.pages)} 个细粒度区域，费用 ¥{_cum_cost():.4f}"
                    + (f"（异常 {len(detect_failures)} 页）" if detect_failures else "")
                ),
            )
        )

        # ---- Stage 2: Deterministic + Pixel Audit + Visual Self-Repair Loop ----
        t2 = time.perf_counter()
        repair_degraded = False
        img_sources = [item[2] for item in ingested]
        if cfg.max_repair_turns > 0:
            await emit({"type": "stage_start", "stage": "repair", "label": "几何与像素审计 · 视觉闭环自修"})
            for page in doc.pages:
                if page.layout_type == "non_question" and not page.regions:
                    continue
                src = ingested[page.page_index][2]
                for turn in range(1, cfg.max_repair_turns + 1):
                    if _cum_cost() >= cfg.max_cost_cny:
                        break
                    val = validate_question_document(
                        doc, images=img_sources if cfg.enable_pixel_audit else None
                    )
                    page_issues = [i for i in val.issues if i.page_index == page.page_index]
                    has_errors = any(i.severity == "error" for i in page_issues)
                    # Skip turn > 1 if no errors remain
                    if turn > 1 and not has_errors:
                        break
                    verify_pil = render_page_overlay_pil(src, doc, page.page_index, mode="verify", max_side=1280)
                    if verify_pil is None:
                        break
                    verify_url = _pil_to_data_url(verify_pil, quality=86)
                    # Always pass BOTH the labeled verify overlay AND clean original image!
                    orig_pil = _open_pil_image(src)
                    orig_url = (
                        _pil_to_data_url(orig_pil.resize(verify_pil.size, Image.Resampling.LANCZOS), quality=86)
                        if orig_pil is not None
                        else src.data_url
                    )
                    img_urls = [verify_url, orig_url]
                    # Attach up to 3 ruler-annotated zoom crops for error regions AND uncovered ink blocks
                    crop_targets: list[tuple[int, int, int, int]] = []
                    for iss in [i for i in page_issues if i.severity == "error"]:
                        if iss.bbox_norm:
                            crop_targets.append(iss.bbox_norm)
                        elif iss.region_id:
                            reg = next((r for r in page.regions if r.region_id == iss.region_id), None)
                            if reg:
                                crop_targets.append(reg.bbox_norm)
                    for iss in [i for i in page_issues if i.code in ("UNCOVERED_INK_BLOCK", "BORDER_INK_CLIP", "EXCESSIVE_WHITESPACE_BOX")]:
                        if iss.bbox_norm:
                            crop_targets.append(iss.bbox_norm)
                    for bb in crop_targets[:3]:
                        crop_url = render_region_zoom_crop(src, bb)
                        if crop_url:
                            img_urls.append(crop_url)

                    repair_prompt = build_stage2_repair_prompt(page.page_index, page_issues, page.regions)
                    raw_rep, usage = await self._call_vlm_json(
                        system_prompt=stage2_sys_prompt,
                        user_text=repair_prompt,
                        image_urls=img_urls,
                        stage=f"Stage2-Page{page.page_index}-Repair{turn}",
                        temperature=0.05,
                        pricing=pricing,
                    )
                    usages.append(usage)
                    try:
                        rep_payload = _extract_json_payload(raw_rep)
                    except Exception:
                        repair_degraded = True
                        break
                    patches = rep_payload.get("patches") or []
                    if (rep_payload.get("ok") and not has_errors) or not patches:
                        await emit(
                            {
                                "type": "page_verified",
                                "page_index": page.page_index,
                                "turn": turn,
                                "applied_patches": 0,
                                "review_note": str(rep_payload.get("review_note") or ""),
                                "cumulative_cost": _cum_cost(),
                            }
                        )
                        if not has_errors:
                            break
                        # If errors remain despite empty patches, allow next repair turn if configured
                        continue
                    applied = apply_stage2_patches(doc, page.page_index, patches)
                    if applied > 0:
                        repair_count += applied
                        normalize_document(doc)
                    await emit(
                        {
                            "type": "page_verified",
                            "page_index": page.page_index,
                            "turn": turn,
                            "applied_patches": applied,
                            "review_note": str(rep_payload.get("review_note") or ""),
                            "cumulative_cost": _cum_cost(),
                        }
                    )
                    if applied == 0 and not has_errors:
                        break

        stages.append(
            QuestionDetStageTrace(
                stage="repair",
                label="几何与像素审计 · 视觉闭环自修",
                status=(
                    "skipped"
                    if cfg.max_repair_turns <= 0
                    else ("degraded" if repair_degraded else "completed")
                ),
                duration_ms=int((time.perf_counter() - t2) * 1000),
                summary=f"完成视觉自检，累计应用 {repair_count} 处精准修复" + ("（部分轮次 JSON 解析降级）" if repair_degraded else ""),
            )
        )

        # ---- Stage 3: Sliding-Window Cross-Page Stitching & Shared Scope Resolution ----
        t3 = time.perf_counter()
        cross_page_degraded = False
        if cfg.policy.enable_cross_page and len(doc.pages) >= 2:
            await emit({"type": "stage_start", "stage": "cross_page", "label": "跨页衔接与公共题干追踪"})
            _propagate_shared_material_scopes(doc)
            normalize_document(doc)

            for p_idx in range(len(doc.pages) - 1):
                if _cum_cost() >= cfg.max_cost_cny:
                    break
                p_cur = doc.pages[p_idx]
                p_nxt = doc.pages[p_idx + 1]
                cur_non_hw = [r for r in p_cur.regions if r.category != "handwritten_answer"]
                nxt_non_hw = [r for r in p_nxt.regions if r.category != "handwritten_answer"]
                if not cur_non_hw or not nxt_non_hw:
                    continue

                tail = max(cur_non_hw, key=lambda r: (r.column_index, r.bbox_norm[3]))
                head = min(nxt_non_hw, key=lambda r: (r.column_index, r.bbox_norm[1]))
                n_cur = _parse_printed_page_int(p_cur.printed_page_no)
                n_nxt = _parse_printed_page_int(p_nxt.printed_page_no)
                deterministic_gap = n_cur is not None and n_nxt is not None and n_nxt != n_cur + 1

                active_shared = [
                    e for e in doc.entities if e.entity_kind == "shared_material" and p_idx in e.page_indices
                ]
                should_check = (
                    cfg.always_verify_page_boundaries
                    or deterministic_gap
                    or tail.ends_incomplete
                    or head.starts_mid_sentence
                    or head.printed_no is None
                    or head.category in ("continuation", "options")
                    or bool(active_shared)
                    or ("下页" in tail.last_line_snippet)
                    or ("上页" in head.first_line_snippet)
                )
                if not should_check:
                    continue

                strip_url = render_cross_page_boundary_strip(
                    ingested[p_idx][2], ingested[p_idx + 1][2], doc, p_idx, p_idx + 1
                )
                if not strip_url:
                    continue
                cp_prompt = build_stage3_cross_page_prompt(p_cur, p_nxt, active_shared)
                if deterministic_gap:
                    cp_prompt += f"\n\n【系统硬约束】检测到印刷页码跳号（{p_cur.printed_page_no} → {p_nxt.printed_page_no}），严禁合并跨页续题，必须置 pages_continuous=false 并对残尾/残头标残缺。"
                raw_cp, usage = await self._call_vlm_json(
                    system_prompt="你是精准的跨页试卷衔接审校专家，必须结合印刷页码、视觉图像与语义严格区分真实跨页续接与缺页断层，仅输出 JSON。",
                    user_text=cp_prompt,
                    image_urls=[strip_url],
                    stage=f"Stage3-CrossPage-{p_idx}-{p_idx + 1}",
                    temperature=0.05,
                    pricing=pricing,
                )
                usages.append(usage)
                try:
                    cp_payload = _extract_json_payload(raw_cp)
                except Exception:
                    cross_page_degraded = True
                    continue

                # Hard deterministic guard: never allow cross-page merge across a skipped printed page number!
                pages_cont = False if deterministic_gap else bool(cp_payload.get("pages_continuous", True))
                merged_count = 0
                if pages_cont:
                    for m_item in cp_payload.get("merge_continuations") or []:
                        if not isinstance(m_item, dict):
                            continue
                        ok = merge_cross_page_bind_ids(
                            doc,
                            str(m_item.get("prev_bind_id") or ""),
                            str(m_item.get("next_bind_id") or ""),
                            relation_type=_coerce_relation_type(m_item.get("relation_type") or "continuation_of"),
                            prev_region_id=m_item.get("prev_region_id"),
                            next_region_id=m_item.get("next_region_id"),
                            note=str(m_item.get("reason") or ""),
                        )
                        if ok:
                            merged_count += 1
                    for sl in cp_payload.get("shared_links") or []:
                        if not isinstance(sl, dict):
                            continue
                        q_bid = str(sl.get("question_bind_id") or "")
                        m_bid = str(sl.get("material_bind_id") or "")
                        if q_bid and m_bid:
                            doc.relations.append(
                                RelationEdge(
                                    relation_id=f"rel_cps_{len(doc.relations) + 1:03d}",
                                    type=_coerce_relation_type(sl.get("relation_type") or "uses_shared_stem"),
                                    source_bind_id=q_bid,
                                    target_bind_id=m_bid,
                                    cross_page=True,
                                    note=str(sl.get("reason") or "跨页公共题干关联"),
                                )
                            )

                for inc in cp_payload.get("mark_incomplete") or []:
                    if not isinstance(inc, dict):
                        continue
                    t_bid = str(inc.get("bind_id") or "")
                    comp = _coerce_completeness(inc.get("completeness"))
                    reason = str(inc.get("reason") or cp_payload.get("discontinuity_reason") or "").strip() or None
                    for p in doc.pages:
                        for r in p.regions:
                            if r.bind_id == t_bid:
                                r.completeness = comp
                                r.incomplete_reason = reason

                # Deterministic fallback marking on page gap if VLM omitted mark_incomplete
                if deterministic_gap:
                    gap_reason = str(cp_payload.get("discontinuity_reason") or f"印刷页码跳号（{p_cur.printed_page_no} → {p_nxt.printed_page_no}）")
                    if tail.ends_incomplete and tail.completeness == "complete":
                        tail.completeness = "incomplete_tail"
                        tail.incomplete_reason = gap_reason
                    if head.starts_mid_sentence and head.completeness == "complete":
                        head.completeness = "incomplete_head"
                        head.incomplete_reason = gap_reason

                decision_rec = {
                    "prev_page": p_idx,
                    "next_page": p_idx + 1,
                    "pages_continuous": pages_cont,
                    "merged_count": merged_count,
                    "discontinuity_reason": (
                        cp_payload.get("discontinuity_reason")
                        or (f"印刷页码跳号（{p_cur.printed_page_no} → {p_nxt.printed_page_no}）" if deterministic_gap else None)
                    ),
                }
                cross_page_decisions.append(decision_rec)
                await emit({"type": "cross_page_checked", **decision_rec, "cumulative_cost": _cum_cost()})

            normalize_document(doc)

        stages.append(
            QuestionDetStageTrace(
                stage="cross_page",
                label="跨页衔接与公共题干追踪",
                status=(
                    "skipped"
                    if not (cfg.policy.enable_cross_page and len(doc.pages) >= 2)
                    else ("degraded" if cross_page_degraded else "completed")
                ),
                duration_ms=int((time.perf_counter() - t3) * 1000),
                summary=f"检查 {len(cross_page_decisions)} 处跨页边界，识别跨页实体 {sum(1 for e in doc.entities if e.is_cross_page)} 个",
            )
        )

        # ---- Stage 4: Global Completeness Audit, Dual Rendering & Export ----
        t4 = time.perf_counter()
        await emit({"type": "stage_start", "stage": "finalize", "label": "全局审计、拼图渲染与导出"})
        run_global_completeness_audit(doc)
        normalize_document(doc)
        validation = validate_question_document(doc, images=img_sources if cfg.enable_pixel_audit else None)
        cost_summary = aggregate_cost_summary(usages, pricing) if usages else None

        macro_grid_pil = render_overview_grid_pil(img_sources, doc, mode="macro")
        fine_grid_pil = render_overview_grid_pil(img_sources, doc, mode="fine")
        overview_macro = _pil_to_data_url(macro_grid_pil) if macro_grid_pil is not None else None
        overview_fine = _pil_to_data_url(fine_grid_pil) if fine_grid_pil is not None else None

        page_macro_urls: list[str | None] = []
        page_fine_urls: list[str | None] = []
        for idx, src in enumerate(img_sources):
            mp = render_page_overlay_pil(src, doc, idx, mode="macro")
            fp = render_page_overlay_pil(src, doc, idx, mode="fine")
            page_macro_urls.append(_pil_to_data_url(mp) if mp is not None else None)
            page_fine_urls.append(_pil_to_data_url(fp) if fp is not None else None)

        studio_project = to_studio_project(doc, img_sources, status="annotating", cost=cost_summary)
        stages.append(
            QuestionDetStageTrace(
                stage="finalize",
                label="全局审计、拼图渲染与导出",
                duration_ms=int((time.perf_counter() - t4) * 1000),
                summary=f"校验 {'通过' if validation.passed else '存在问题'} ({validation.error_count} err / {validation.warning_count} warn)",
            )
        )

        result = QuestionDetRunResult(
            document=doc,
            validation=validation,
            overview_macro_image=overview_macro,
            overview_fine_image=overview_fine,
            page_macro_images=page_macro_urls,
            page_fine_images=page_fine_urls,
            studio_project=studio_project,
            stages=stages,
            repair_count=repair_count,
            cross_page_decisions=cross_page_decisions,
            cost=cost_summary,
        )
        await emit({"type": "result", "result": result.model_dump()})
        return result


# ---------------------------------------------------------------------------
# 10. Full 25-Scenario Synthetic Multi-Page Benchmark Generator
# ---------------------------------------------------------------------------


def build_25_scenario_simulation_suite() -> tuple[list[ImageSource], QuestionDetectionDocument]:
    """Generate a deterministic 6-page synthetic multi-page exam dataset covering ALL 25 scenarios:

    - Page 0: Double-column with A1 (normal), A2/A3 (multi-subquestion split into question_stem +
      sub_question(1)/(2) + figure + split handwritten_answer polygon), E1 (first-page incomplete_head),
      B1 (cross-column Q4-1 -> Q4-2), F2 (example_question + printed_solution), QR & header exclusions.
    - Page 1: Double-column with B2 (side-by-side shared figure row Q2-1/Q2-2 & Q3-1/Q3-2),
      B3 (cross-column detached figure Q4-1 right-top + Q4-2 left-bottom), B5 (L-shaped concave polygon),
      C1 (cross-page start Q5 -> Page 2), D2 (shared_figure M_fig shared by Q6 & Q7).
    - Page 2: Double-column with C1/C2 (3-page spanning Q5 continuation -> Page 3), C3 (cross-page figure),
      D1/C4 (cross-page shared_stem M1-1 reading passage + Q8/Q9), D3 (nested shared_table M2 for Q9),
      E3 (edge-cropped incomplete_cropped), E4 (incomplete_missing_ref).
    - Page 3: Mixed full-width + double-column (B6) with C2 (Q5 final part on Page 3),
      C4 (M1-2 reading passage continuation + Q10/Q11 linked to M1), D4 (Cloze test M3 + sub_questions
      Cloze-1..Cloze-3), E6 (incomplete_occluded), and C6 (skipped-page discontinuity tail Q12 -> Page 4!).
    - Page 4 (Printed page 8, SKIPPED page 7!): Double-spread layout (C5) demonstrating C6 anti-hallucination
      discontinuity (top orphan incomplete_head NOT merged with Page 3 Q12!), E5 (incomplete_orphan_figure),
      and E2 (last-page incomplete_tail).
    - Page 5: Non-question answer key page (`layout_type: "non_question"`, 0 regions).
    """
    if Image is None:
        raise RuntimeError("Pillow is required to generate synthetic simulation pages")

    pages_img: list[ImageSource] = []
    page_anns: list[PageAnnotation] = []
    relations: list[RelationEdge] = []
    font_h = _load_font(20)
    font_b = _load_font(15)
    font_s = _load_font(12)

    def _new_page(w: int, h: int, header: str, footer_no: str) -> tuple[Any, Any]:
        im = Image.new("RGB", (w, h), (250, 249, 245))
        dr = ImageDraw.Draw(im)
        # Subtle bleed-through noise in background (F3)
        dr.text((w // 4, h // 3), "REVERSE BLEED-THROUGH 12345", fill=(238, 237, 233), font=font_h)
        # Page header & QR code (excluded)
        dr.rectangle((20, 12, w - 20, 52), fill=(241, 245, 249), outline=(203, 213, 225))
        dr.text((34, 22), header, fill=(51, 65, 85), font=font_b)
        dr.rectangle((w - 86, 16, w - 28, 72), fill=(30, 41, 59))
        dr.text((w - 78, 36), "QR", fill=(255, 255, 255), font=font_s)
        # Footer
        dr.line([(20, h - 42), (w - 20, h - 42)], fill=(203, 213, 225), width=1)
        dr.text((w - 60, h - 32), footer_no, fill=(100, 116, 139), font=font_s)
        return im, dr

    def _draw_printed_block(dr: Any, w: int, h: int, bb: tuple[int, int, int, int], lines: list[str], *, bg=(255, 255, 255), fg=(30, 41, 59)) -> None:
        x1, y1, x2, y2 = norm_bbox_to_px(bb, w, h)
        dr.rectangle((x1, y1, x2, y2), fill=bg, outline=(226, 232, 240), width=1)
        cy = y1 + 8
        for ln in lines:
            if cy > y2 - 14:
                break
            dr.text((x1 + 8, cy), ln, fill=fg, font=font_s)
            cy += 18

    def _draw_handwriting(dr: Any, w: int, h: int, poly_n: list[tuple[float, float]], lines: list[str]) -> None:
        pts = norm_polygon_to_px(poly_n, w, h)
        dr.polygon(pts, fill=(254, 252, 232))
        bx = min(p[0] for p in pts) + 8
        by = min(p[1] for p in pts) + 8
        for idx_l, ln in enumerate(lines):
            dr.text((bx, by + idx_l * 18), ln, fill=(30, 64, 175), font=font_s)

    def _draw_diagram(dr: Any, w: int, h: int, bb: tuple[int, int, int, int], caption: str) -> None:
        x1, y1, x2, y2 = norm_bbox_to_px(bb, w, h)
        dr.rectangle((x1, y1, x2, y2), fill=(255, 255, 255), outline=(203, 213, 225), width=1)
        mx, my = (x1 + x2) / 2, (y1 + y2 - 18) / 2
        dr.line([(x1 + 16, my), (x2 - 16, my)], fill=(15, 23, 42), width=2)
        dr.line([(mx, y1 + 12), (mx, y2 - 24)], fill=(15, 23, 42), width=2)
        dr.line([(x1 + 22, y2 - 26), (x2 - 22, y1 + 16)], fill=(15, 23, 42), width=2)
        dr.text((x1 + 10, y2 - 20), caption, fill=(51, 65, 85), font=font_s)

    def _mk_reg(
        page_idx: int,
        rid: str,
        q_label: str,
        bind_id: str,
        cat: RegionCategory,
        bb_or_poly: tuple[int, int, int, int] | list[tuple[float, float]],
        w: int,
        h: int,
        **kw: Any,
    ) -> RegionAnnotation:
        poly = bbox_to_polygon(bb_or_poly) if isinstance(bb_or_poly, tuple) else bb_or_poly
        reg = RegionAnnotation(
            region_id=rid,
            page_index=page_idx,
            q_label=q_label,
            bind_id=bind_id,
            root_bind_id=kw.pop("root_bind_id", bind_id),
            category=cat,
            polygon_norm=poly,
            **kw,
        )
        return sync_region_geometry(reg, w, h)

    def _rel(rtype: RelationType, src: str, tgt: str, note: str = "") -> None:
        relations.append(
            RelationEdge(
                relation_id=f"sim_rel_{len(relations) + 1:03d}",
                type=rtype,
                source_bind_id=src,
                target_bind_id=tgt,
                note=note,
            )
        )

    # ================= PAGE 0 (780x1200, Double Column) =================
    W, H = 780, 1200
    im0, dr0 = _new_page(W, H, "7.1.2 两条直线垂直 · 刷基础", "3")
    dr0.line([(W // 2, 70), (W // 2, H - 50)], fill=(220, 226, 232), width=1)
    dr0.text((34, 72), "知识点1 垂直的定义", fill=(15, 118, 110), font=font_b)

    p0_regs: list[RegionAnnotation] = []
    # E1: First-page incomplete_head (top of left col)
    _draw_printed_block(dr0, W, H, (35, 92, 480, 155), ["...由上页可知 ∠AOC=90°，则选 ( )", "C. ∠1=∠2   D. ∠AOC=∠BOD"])
    p0_regs.append(_mk_reg(0, "p0_r01", "Q0", "bind_p0_q0", "continuation", (35, 92, 480, 155), W, H, starts_mid_sentence=True, completeness="incomplete_head", incomplete_reason="首页顶部残缺（缺上一页）", first_line_snippet="...由上页可知 ∠AOC=90°"))

    # A1: Standard single question Q1 + split handwritten_answer
    _draw_printed_block(dr0, W, H, (35, 172, 480, 290), ["1. [2024 郑州期末] 如图，AB 与 CD 相交于 O，", "能说明 AB⊥CD 的是 (    )", "A. AO=OB   B. CO=OD", "C. ∠AOC=∠BOD   D. ∠AOC=∠BOC"])
    _draw_handwriting(dr0, W, H, [(395, 200), (455, 200), (455, 228), (395, 228)], ["( D )"])
    p0_regs.append(_mk_reg(0, "p0_r02", "Q1", "bind_p0_q1", "question", (35, 172, 480, 290), W, H, printed_no="1", first_line_snippet="1. [2024 郑州期末] 如图，AB 与 CD 相交于 O"))
    p0_regs.append(_mk_reg(0, "p0_r03", "H1", "bind_p0_hw1", "handwritten_answer", (395, 200, 455, 228), W, H, parent_bind_id="bind_p0_q1"))
    _rel("handwriting_of", "bind_p0_hw1", "bind_p0_q1", "括号手写选项 D")

    # A2+A3+F1: Main question Q2 split into question_stem + sub_question (1)/(2) + figure + non-rectangular polygon handwriting!
    _draw_printed_block(dr0, W, H, (35, 310, 480, 365), ["2. 如图，直线 AB 与 CD 相交于点 O，OM⊥AB。"])
    _draw_printed_block(dr0, W, H, (35, 370, 480, 412), ["(1) 若 ∠1=∠2，试说明 ON⊥CD；"])
    _draw_printed_block(dr0, W, H, (35, 416, 480, 462), ["(2) 若 ∠1=1/2∠BOD，求 ∠BOC 的度数。"])
    _draw_diagram(dr0, W, H, (315, 470, 478, 605), "图(2)")
    # L-shaped concave polygon for student handwritten proof wrapping around the figure!
    hw2_poly = [(42, 470), (305, 470), (305, 610), (460, 610), (460, 668), (42, 668)]
    _draw_handwriting(dr0, W, H, hw2_poly, ["解: (2) 180°-90°=90°", "90°÷3=30°", "∠BOC=120°", "(1) ∠COA+∠2=90°"])
    p0_regs.append(_mk_reg(0, "p0_r04", "Q2", "bind_p0_q2", "question_stem", (35, 310, 480, 365), W, H, printed_no="2", first_line_snippet="2. 如图，直线 AB 与 CD 相交于点 O"))
    p0_regs.append(_mk_reg(0, "p0_r05", "Q2(1)", "bind_p0_q2_1", "sub_question", (35, 370, 480, 412), W, H, parent_bind_id="bind_p0_q2", printed_no="1"))
    p0_regs.append(_mk_reg(0, "p0_r06", "Q2(2)", "bind_p0_q2_2", "sub_question", (35, 416, 480, 462), W, H, parent_bind_id="bind_p0_q2", printed_no="2"))
    p0_regs.append(_mk_reg(0, "p0_r07", "Q2-图", "bind_p0_q2_fig", "figure", (315, 470, 478, 605), W, H, parent_bind_id="bind_p0_q2", figure_caption="图(2)"))
    p0_regs.append(_mk_reg(0, "p0_r08", "H2", "bind_p0_hw2", "handwritten_answer", hw2_poly, W, H, parent_bind_id="bind_p0_q2"))
    _rel("sub_question_of", "bind_p0_q2_1", "bind_p0_q2")
    _rel("sub_question_of", "bind_p0_q2_2", "bind_p0_q2")
    _rel("figure_of", "bind_p0_q2_fig", "bind_p0_q2")
    _rel("handwriting_of", "bind_p0_hw2", "bind_p0_q2", "绕图多边形手写证明过程")

    # B1: Cross-column Q3 (bottom-left -> top-right)
    _draw_printed_block(dr0, W, H, (35, 830, 480, 920), ["3. [较难] 已知 ∠AOB 和 ∠BOC 互为邻补角，", "OD 平分 ∠BOC，射线 OE 在"])
    _draw_printed_block(dr0, W, H, (520, 92, 955, 190), ["∠AOB 内部，且 4∠BOE+∠DOE=180°，", "OM⊥OB，则 ∠MOE=____。"])
    p0_regs.append(_mk_reg(0, "p0_r09", "Q3", "bind_p0_q3", "question", (35, 830, 480, 920), W, H, printed_no="3", first_line_snippet="3. [较难] 已知 ∠AOB 和 ∠BOC 互为邻补角"))
    p0_regs.append(_mk_reg(0, "p0_r10", "Q3", "bind_p0_q3", "continuation", (520, 92, 955, 190), W, H, printed_no="3", last_line_snippet="则 ∠MOE=____。"))

    # F2: Worked Example + Printed Solution (right col)
    dr0.text((520, 215), "典例精析（例题 + 解析独立类别）", fill=(8, 145, 178), font=font_b)
    _draw_printed_block(dr0, W, H, (520, 240, 955, 360), ["【例1】点 P 到直线 l 的距离为 4cm，", "点 A 在直线 l 上，则 PA 的最小值为____。"], bg=(236, 254, 255))
    _draw_printed_block(dr0, W, H, (520, 368, 955, 480), ["【解析】根据垂线段最短性质，", "PA ≥ 4cm，故最小值为 4cm。【答案】4cm"], bg=(241, 245, 249))
    p0_regs.append(_mk_reg(0, "p0_r11", "E1", "bind_p0_e1", "example_question", (520, 240, 955, 360), W, H, printed_no="例1"))
    p0_regs.append(_mk_reg(0, "p0_r12", "E1-解", "bind_p0_s1", "printed_solution", (520, 368, 955, 480), W, H, parent_bind_id="bind_p0_e1"))
    _rel("solution_of", "bind_p0_s1", "bind_p0_e1", "例1印刷解析")

    pages_img.append(ImageInput(name="sim_page_0.jpg", data_url=_pil_to_data_url(im0), width=W, height=H))
    page_anns.append(PageAnnotation(page_index=0, image_id="sim-p0", image_name="sim_page_0.jpg", width=W, height=H, printed_page_no="3", layout_type="double_column", column_splits_norm=[500], section_titles=["知识点1 垂直的定义", "典例精析"], regions=p0_regs))

    # ================= PAGE 1 (780x1200, Shared Fig Row + Cross-Col Detached Fig + L-Shape + Shared Fig + Cross-Page Start) =================
    im1, dr1 = _new_page(W, H, "7.1.3 三线八角 · 分离配图与跨页起题", "4")
    dr1.line([(W // 2, 70), (W // 2, H - 50)], fill=(220, 226, 232), width=1)
    p1_regs: list[RegionAnnotation] = []

    # B2: Side-by-side shared figure band (Q1-1/Q1-2 & Q2-1/Q2-2 in left col)
    _draw_printed_block(dr1, W, H, (35, 90, 480, 195), ["1. 如图，已知直线 l 及外一点 O，", "与直线 l 相交的至少有 ( )", "A.1条  B.2条  C.3条  D.4条"])
    _draw_diagram(dr1, W, H, (35, 204, 245, 315), "(第1题图)")
    _draw_diagram(dr1, W, H, (260, 204, 480, 315), "(第2题图)")
    _draw_printed_block(dr1, W, H, (35, 325, 480, 425), ["2. 如图为一可折叠支架，AB 是地平线，", "判定三点共线的依据是______。"])
    p1_regs.append(_mk_reg(1, "p1_r01", "Q1", "bind_p1_q1", "question", (35, 90, 480, 195), W, H, printed_no="1"))
    p1_regs.append(_mk_reg(1, "p1_r02", "Q1", "bind_p1_q1", "figure", (35, 204, 245, 315), W, H, printed_no="1", figure_caption="(第1题图)"))
    p1_regs.append(_mk_reg(1, "p1_r03", "Q2", "bind_p1_q2", "figure", (260, 204, 480, 315), W, H, printed_no="2", figure_caption="(第2题图)"))
    p1_regs.append(_mk_reg(1, "p1_r04", "Q2", "bind_p1_q2", "question", (35, 325, 480, 425), W, H, printed_no="2"))

    # B3: Cross-column detached figure (Q3 text top-right, (第3题图) bottom-left beside Q4 fig!)
    _draw_printed_block(dr1, W, H, (35, 670, 480, 770), ["4. 如图，AB, DE 被截，∠4 的内错角是 ( )", "A.∠1  B.∠2  C.∠3  D.∠4"])
    _draw_diagram(dr1, W, H, (35, 780, 245, 910), "(第4题图)")
    _draw_diagram(dr1, W, H, (260, 780, 480, 910), "(第3题图)")
    _draw_printed_block(dr1, W, H, (520, 90, 955, 195), ["3. [跨栏配图] 如图，△ABC 边 BC 在 MD 上，", "图中共有内错角 ____ 对。"])
    p1_regs.append(_mk_reg(1, "p1_r05", "Q4", "bind_p1_q4", "question", (35, 670, 480, 770), W, H, printed_no="4"))
    p1_regs.append(_mk_reg(1, "p1_r06", "Q4", "bind_p1_q4", "figure", (35, 780, 245, 910), W, H, printed_no="4", figure_caption="(第4题图)"))
    p1_regs.append(_mk_reg(1, "p1_r07", "Q3", "bind_p1_q3", "question", (520, 90, 955, 195), W, H, printed_no="3"))
    p1_regs.append(_mk_reg(1, "p1_r08", "Q3", "bind_p1_q3", "figure", (260, 780, 480, 910), W, H, printed_no="3", figure_caption="(第3题图)"))

    # B5: L-shaped concave polygon wraparound around inset "易错警示" box
    dr1.rectangle(norm_bbox_to_px((760, 260, 955, 365), W, H), fill=(254, 242, 242), outline=(248, 113, 113))
    dr1.text((int(768 / 1000 * W), int(275 / 1000 * H)), "易错警示(排除)", fill=(185, 28, 28), font=font_s)
    l_poly = [(520, 215), (955, 215), (955, 250), (748, 250), (748, 375), (955, 375), (955, 430), (520, 430)]
    dr1.polygon(norm_polygon_to_px(l_poly, W, H), fill=(255, 255, 255), outline=(203, 213, 225))
    dr1.text((int(530 / 1000 * W), int(225 / 1000 * H)), "5. [L形绕排多边形] 避开右侧易错框...", fill=(30, 41, 59), font=font_s)
    p1_regs.append(_mk_reg(1, "p1_r09", "Q5", "bind_p1_q5", "question", l_poly, W, H, printed_no="5"))

    # D2: Multi-question shared figure (M_fig shared by Q6 & Q7)
    _draw_diagram(dr1, W, H, (520, 455, 955, 575), "(第6~7题共用图)")
    _draw_printed_block(dr1, W, H, (520, 585, 955, 655), ["6. 根据第6~7题图，求电流表读数 ( )"])
    _draw_printed_block(dr1, W, H, (520, 665, 955, 735), ["7. 承第6~7题图，若闭合开关 S2，则 ( )"])
    p1_regs.append(_mk_reg(1, "p1_r10", "M1", "bind_p1_mfig", "shared_figure", (520, 455, 955, 575), W, H, figure_caption="(第6~7题共用图)", shared_scope_hint="第6~7题共用"))
    p1_regs.append(_mk_reg(1, "p1_r11", "Q6", "bind_p1_q6", "question", (520, 585, 955, 655), W, H, printed_no="6"))
    p1_regs.append(_mk_reg(1, "p1_r12", "Q7", "bind_p1_q7", "question", (520, 665, 955, 735), W, H, printed_no="7"))
    _rel("uses_shared_figure", "bind_p1_q6", "bind_p1_mfig")
    _rel("uses_shared_figure", "bind_p1_q7", "bind_p1_mfig")

    # C1/C2: 3-page spanning question Q8 starts at bottom-right of Page 1!
    _draw_printed_block(dr1, W, H, (520, 765, 955, 920), ["8. [跨3页综合探究] 已知动点 P 沿折线运动，", "(1) 当 t=2 时求 △ABP 面积；", "（接下页）"])
    p1_regs.append(_mk_reg(1, "p1_r13", "Q8", "bind_cp_q8", "question_stem", (520, 765, 955, 920), W, H, printed_no="8", ends_incomplete=True, first_line_snippet="8. [跨3页综合探究] 已知动点 P...", last_line_snippet="（接下页）"))

    pages_img.append(ImageInput(name="sim_page_1.jpg", data_url=_pil_to_data_url(im1), width=W, height=H))
    page_anns.append(PageAnnotation(page_index=1, image_id="sim-p1", image_name="sim_page_1.jpg", width=W, height=H, printed_page_no="4", layout_type="double_column", column_splits_norm=[500], regions=p1_regs))

    # ================= PAGE 2 (780x1200, 3-Page Middle + Cross-Page Figure + Cross-Page Shared Stem + Nested Table + Cropped + Missing Ref) =================
    im2, dr2 = _new_page(W, H, "综合素养 · 跨页续接与公共阅读材料", "5")
    dr2.line([(W // 2, 70), (W // 2, H - 50)], fill=(220, 226, 232), width=1)
    p2_regs: list[RegionAnnotation] = []

    # C2+C3: Middle continuation + cross-page figure of Q8 (bound to bind_cp_q8!)
    _draw_printed_block(dr2, W, H, (35, 90, 480, 195), ["(2) 如图(下页图)，求折线总长 L(t) 表达式；"])
    _draw_diagram(dr2, W, H, (35, 205, 480, 325), "(第8题跨页图)")
    p2_regs.append(_mk_reg(2, "p2_r01", "Q8", "bind_cp_q8", "continuation", (35, 90, 480, 195), W, H, printed_no="8", starts_mid_sentence=True, ends_incomplete=True))
    p2_regs.append(_mk_reg(2, "p2_r02", "Q8", "bind_cp_q8", "figure", (35, 205, 480, 325), W, H, printed_no="8", figure_caption="(第8题图)"))

    # E3: Edge-cropped incomplete_cropped (touches left border x=0)
    _draw_printed_block(dr2, W, H, (0, 350, 470, 465), ["..9. 拍摄边缘裁切导致左侧文字丢失...", "A. 12   B. 15   C. 18   D. 20"])
    p2_regs.append(_mk_reg(2, "p2_r03", "Q9", "bind_p2_q9", "question", (0, 350, 470, 465), W, H, printed_no="9", completeness="incomplete_cropped", clipped_edges=["left"], incomplete_reason="左边缘被相机裁切"))

    # E4: Missing referenced figure
    _draw_printed_block(dr2, W, H, (35, 495, 480, 610), ["10. 如图所示，求阴影部分面积（但全书未见配图）"])
    p2_regs.append(_mk_reg(2, "p2_r04", "Q10", "bind_p2_q10", "question", (35, 495, 480, 610), W, H, printed_no="10", completeness="incomplete_missing_ref", missing_refs=["figure"], incomplete_reason="题干提及如图但缺失配图"))

    # D1+D3+C4: Cross-page Shared Reading Material M2 (starts on Page 2, continues on Page 3!) + nested table M3 + Q11
    _draw_printed_block(dr2, W, H, (520, 90, 955, 390), ["阅读下面材料，完成第 11~13 题：", "材料一：湿地生态系统具有极强的固碳能力...", "（材料续接下页）"], bg=(240, 253, 250))
    _draw_printed_block(dr2, W, H, (520, 405, 955, 535), ["表1：2020-2025 湿地面积变化（供11~12题用）", "年份 | 2020 | 2022 | 2025", "面积 | 120  | 135  | 158"], bg=(240, 249, 255))
    _draw_printed_block(dr2, W, H, (520, 555, 955, 710), ["11. 根据材料一与表1，下列说法正确的是 ( )", "A. ...  B. ...  C. ...  D. ..."])
    p2_regs.append(_mk_reg(2, "p2_r05", "M2", "bind_cp_m2", "shared_stem", (520, 90, 955, 390), W, H, shared_scope_hint="完成第11~13题", ends_incomplete=True))
    p2_regs.append(_mk_reg(2, "p2_r06", "M3", "bind_p2_m3", "shared_table", (520, 405, 955, 535), W, H, shared_scope_hint="11~12题共用"))
    p2_regs.append(_mk_reg(2, "p2_r07", "Q11", "bind_p2_q11", "question", (520, 555, 955, 710), W, H, printed_no="11"))
    _rel("uses_shared_stem", "bind_p2_q11", "bind_cp_m2")
    _rel("uses_shared_figure", "bind_p2_q11", "bind_p2_m3")

    pages_img.append(ImageInput(name="sim_page_2.jpg", data_url=_pil_to_data_url(im2), width=W, height=H))
    page_anns.append(PageAnnotation(page_index=2, image_id="sim-p2", image_name="sim_page_2.jpg", width=W, height=H, printed_page_no="5", layout_type="double_column", column_splits_norm=[500], regions=p2_regs))

    # ================= PAGE 3 (780x1200, Mixed Full-Width + Double-Col, Q8 end, M2 cont + Q12/Q13, Cloze, Occluded, Discontinuous Tail) =================
    im3, dr3 = _new_page(W, H, "综合素养 · 混排版面与完形填空", "6")
    p3_regs: list[RegionAnnotation] = []

    # B6: Top full-width zone -> Q8 final part (3rd page!) + M2 continuation
    _draw_printed_block(dr3, W, H, (35, 86, 955, 170), ["(3) [第8题第3页结尾] 若存在点 Q 使 PQ⊥AB，求所有满足条件的 t 值。"])
    _draw_printed_block(dr3, W, H, (35, 182, 955, 290), ["材料二（续上页材料）：专家进一步指出，生态修复需兼顾社区收益..."], bg=(240, 253, 250))
    p3_regs.append(_mk_reg(3, "p3_r01", "Q8", "bind_cp_q8", "continuation", (35, 86, 955, 170), W, H, printed_no="8", starts_mid_sentence=True))
    p3_regs.append(_mk_reg(3, "p3_r02", "M2", "bind_cp_m2", "shared_stem", (35, 182, 955, 290), W, H, starts_mid_sentence=True))

    # Bottom double-column
    dr3.line([(W // 2, 310), (W // 2, H - 50)], fill=(220, 226, 232), width=1)
    _draw_printed_block(dr3, W, H, (35, 315, 480, 415), ["12. 结合材料一、二与表1，简析湿地保护意义。"])
    _draw_printed_block(dr3, W, H, (35, 430, 480, 540), ["13. [遮挡残缺] 结合材料二... [手指遮挡区域]"])
    dr3.ellipse(norm_bbox_to_px((340, 465, 470, 530), W, H), fill=(214, 175, 148), outline=(146, 108, 82))
    p3_regs.append(_mk_reg(3, "p3_r03", "Q12", "bind_p3_q12", "question", (35, 315, 480, 415), W, H, printed_no="12"))
    p3_regs.append(_mk_reg(3, "p3_r04", "Q13", "bind_p3_q13", "question", (35, 430, 480, 540), W, H, printed_no="13", completeness="incomplete_occluded", incomplete_reason="手指遮挡右侧选项"))
    _rel("uses_shared_stem", "bind_p3_q12", "bind_cp_m2")
    _rel("uses_shared_figure", "bind_p3_q12", "bind_p2_m3")
    _rel("uses_shared_stem", "bind_p3_q13", "bind_cp_m2")

    # D4: Cloze Test (shared_stem M4 + individual sub_questions Cloze-1..3 bound via uses_shared_stem!)
    _draw_printed_block(dr3, W, H, (520, 315, 955, 485), ["完形填空：Last summer I went to __1__ small town.", "The people there were __2__ friendly that I...", "finally decided to __3__ for another week."], bg=(240, 253, 250))
    _draw_printed_block(dr3, W, H, (520, 495, 955, 545), ["1. A. a   B. an   C. the   D. /"])
    _draw_printed_block(dr3, W, H, (520, 552, 955, 602), ["2. A. very   B. so   C. such   D. too"])
    _draw_printed_block(dr3, W, H, (520, 609, 955, 659), ["3. A. leave   B. stay   C. run   D. go"])
    p3_regs.append(_mk_reg(3, "p3_r05", "M4", "bind_p3_cloze", "shared_stem", (520, 315, 955, 485), W, H, shared_scope_hint="完形1~3题"))
    for ci, ytop in enumerate((495, 552, 609), start=1):
        cbid = f"bind_p3_clz_{ci}"
        p3_regs.append(_mk_reg(3, f"p3_r0{5 + ci}", f"C{ci}", cbid, "sub_question", (520, ytop, 955, ytop + 50), W, H, printed_no=str(ci)))
        _rel("uses_shared_stem", cbid, "bind_p3_cloze", f"完形第{ci}空")

    # C6: Discontinuous tail before skipped Page 7! (Page 3 is printed p.6, Page 4 is printed p.8!)
    _draw_printed_block(dr3, W, H, (520, 780, 955, 920), ["14. [缺页前断尾] 已知二次函数 y=ax²+bx+c，", "若图象经过点 (1, 0)，则..."])
    p3_regs.append(_mk_reg(3, "p3_r09", "Q14", "bind_p3_q14", "question", (520, 780, 955, 920), W, H, printed_no="14", ends_incomplete=True, completeness="incomplete_tail", incomplete_reason="后续缺印刷第7页，未与第8页误拼"))

    pages_img.append(ImageInput(name="sim_page_3.jpg", data_url=_pil_to_data_url(im3), width=W, height=H))
    page_anns.append(PageAnnotation(page_index=3, image_id="sim-p3", image_name="sim_page_3.jpg", width=W, height=H, printed_page_no="6", layout_type="mixed", column_splits_norm=[500], regions=p3_regs))

    # ================= PAGE 4 (1160x860 Double-Page Spread, Printed Page 8 — SKIPPED Page 7!) =================
    SW, SH = 1160, 860
    im4, dr4 = _new_page(SW, SH, "一图双页连拍（印刷第8-9页 · 跳过第7页防误连）", "8 | 9")
    dr4.line([(SW // 2, 56), (SW // 2, SH - 45)], fill=(148, 163, 184), width=3)  # Book spine gutter
    p4_regs: list[RegionAnnotation] = []

    # C6: Orphan head after skipped Page 7 -> NOT merged with Page 3 Q14!
    _draw_printed_block(dr4, SW, SH, (25, 100, 475, 220), ["...（第19题残尾，来自缺失的第7页）", "故原不等式解集为 x > 3。"])
    p4_regs.append(_mk_reg(4, "p4_r01", "Q0", "bind_p4_q0", "continuation", (25, 100, 475, 220), SW, SH, starts_mid_sentence=True, completeness="incomplete_head", incomplete_reason="前页跳号(p.6->p.8)缺第7页，严禁误连"))

    # E5: Orphan figure (no matching question text in entire sequence)
    _draw_diagram(dr4, SW, SH, (25, 250, 240, 420), "(第25题图)")
    p4_regs.append(_mk_reg(4, "p4_r02", "F25", "bind_p4_orphan", "figure", (25, 250, 240, 420), SW, SH, printed_no="25", figure_caption="(第25题图)", completeness="incomplete_orphan_figure", incomplete_reason="孤立配图，缺少第25题正文"))

    # C5: Cross-spread question across book spine (left page bottom -> right page top)
    _draw_printed_block(dr4, SW, SH, (25, 730, 475, 890), ["20. [双页跨中缝题] 如图，点 E 是正方形 ABCD 边上一点，"])
    _draw_printed_block(dr4, SW, SH, (525, 100, 975, 240), ["连接 AE 并延长交 BC 延长线于 F，求证 △ABE∽△FCE。"])
    p4_regs.append(_mk_reg(4, "p4_r03", "Q20", "bind_p4_q20", "question", (25, 730, 475, 890), SW, SH, printed_no="20"))
    p4_regs.append(_mk_reg(4, "p4_r04", "Q20", "bind_p4_q20", "continuation", (525, 100, 975, 240), SW, SH, printed_no="20"))

    # E2: Last active question page open tail
    _draw_printed_block(dr4, SW, SH, (525, 740, 975, 900), ["21. [末页残尾] 在平面直角坐标系中，已知抛物线...", "（未完，缺后续页）"])
    p4_regs.append(_mk_reg(4, "p4_r05", "Q21", "bind_p4_q21", "question", (525, 740, 975, 900), SW, SH, printed_no="21", ends_incomplete=True, completeness="incomplete_tail", incomplete_reason="序列末页底部未完"))

    pages_img.append(ImageInput(name="sim_page_4_spread.jpg", data_url=_pil_to_data_url(im4), width=SW, height=SH))
    page_anns.append(PageAnnotation(page_index=4, image_id="sim-p4", image_name="sim_page_4_spread.jpg", width=SW, height=SH, printed_page_no="8", layout_type="double_spread", column_splits_norm=[500], regions=p4_regs))

    # ================= PAGE 5 (780x1200, Non-Question Answer Key Page) =================
    im5, dr5 = _new_page(W, H, "参考答案与解析（非题目页 · 应输出 0 框）", "答案P1")
    _draw_printed_block(dr5, W, H, (40, 120, 940, 420), ["参考答案（整页为纯答案页，自动标注应识别为 non_question）", "1. D  2. (1)略 (2)120°  3. 55°  4. B", "5. 18  6. A  7. C  8. 略"], bg=(248, 250, 252))
    pages_img.append(ImageInput(name="sim_page_5_answers.jpg", data_url=_pil_to_data_url(im5), width=W, height=H))
    page_anns.append(PageAnnotation(page_index=5, image_id="sim-p5", image_name="sim_page_5_answers.jpg", width=W, height=H, printed_page_no="答案P1", layout_type="non_question", regions=[]))

    doc = QuestionDetectionDocument(
        document_id="sim_25_scenarios_v1",
        document_name="全场景25类仿真测试卷",
        policy=QuestionDetPolicy(),
        pages=page_anns,
        relations=relations,
    )
    run_global_completeness_audit(doc)
    normalize_document(doc)
    return pages_img, doc
