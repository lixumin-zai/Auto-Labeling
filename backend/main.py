"""Grounding Studio data API and independent SAM service gateway.

Run: uvicorn main:app --reload --port 8174 (from backend/).
No model weights or inference runtime are required by this service.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field, ConfigDict, model_validator

from harness import (
    AutoLabelHarness,
    HarnessConfig,
    HarnessRunResult,
    _make_sam2_adapter,
    _render_segmentation_preview,
    ingest_image,
)
from services import (
    DoubaoGroundingResult,
    DoubaoGroundingService,
    ImageSegmentationHttpAdapter,
    SglangSam2HttpAdapter,
    get_external_services_status,
    is_sglang_sam2,
    resolve_segmentation_urls,
    run_text_segmentation,
    segmentation_api_key,
)
from refdet import (
    QUERY_TYPE_SPECS,
    CostSummary,
    QueryTypeKey,
    RefDetAgent,
    RefDetQueryItem,
    get_model_presets,
    load_dotenv_files,
    load_pricing_from_env,
    load_usd_to_cny_rate,
    resolve_pricing_for_model,
)
from question_det import (
    QuestionDetConfig,
    QuestionDetectionDocument,
    QuestionDetectionHarness,
    QuestionDetPolicy,
    QuestionDetRunResult,
    build_25_scenario_simulation_suite,
    get_question_det_schema,
    normalize_document,
    render_overview_grid_pil,
    to_studio_project,
    validate_question_document,
    _pil_to_data_url,
)

load_dotenv_files()

app = FastAPI(title="Grounding Studio", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:5174,http://127.0.0.1:5174").split(","),
    allow_methods=["GET", "PUT", "POST"],
    allow_headers=["Content-Type"],
)


class Point(BaseModel):
    x: float = Field(allow_inf_nan=False)
    y: float = Field(allow_inf_nan=False)


class Shape(BaseModel):
    kind: Literal["polygon", "stroke", "point", "line"]
    points: list[Point] = Field(min_length=1)
    operation: Literal["add", "subtract"]
    radius: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    lineKind: Literal["segment", "line", "path"] | None = None

    @model_validator(mode="after")
    def validate_shape(self):
        if self.kind == "polygon" and len(self.points) < 3:
            raise ValueError("A polygon needs at least three vertices")
        if self.kind == "stroke" and self.radius is None:
            raise ValueError("A stroke needs a radius")
        if self.kind == "point" and len(self.points) != 1:
            raise ValueError("A point needs exactly one coordinate")
        if self.kind == "line" and len(self.points) < 2:
            raise ValueError("A line needs at least two vertices")
        return self


class Element(BaseModel):
    id: str
    name: str = Field(min_length=1)
    color: str = Field(pattern=r"^#[\da-fA-F]{6}$")
    visible: bool
    shapes: list[Shape]


class Expression(BaseModel):
    id: str
    text: str = Field(min_length=1, max_length=1000)
    category: str
    elementIds: list[str]


class ImageRecord(BaseModel):
    id: str
    name: str
    src: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    status: Literal["pending", "annotating", "done"]
    description: str = ""
    cost: CostSummary | None = None
    elements: list[Element]
    expressions: list[Expression]

    @model_validator(mode="after")
    def validate_image(self):
        if self.width * self.height > 48_000_000:
            raise ValueError("Image exceeds 48 megapixels")
        if not re.match(r"^(data:image/(png|jpeg|webp|gif);base64,|/images/)", self.src):
            raise ValueError("Image must be an embedded image or bundled sample")
        ids = {e.id for e in self.elements}
        if len(ids) != len(self.elements):
            raise ValueError("Duplicate element IDs")
        if len({e.id for e in self.expressions}) != len(self.expressions):
            raise ValueError("Duplicate expression IDs")
        if any(not set(e.elementIds).issubset(ids) for e in self.expressions):
            raise ValueError("Expression references an unknown element")
        return self


ProjectTask = Literal["grounding", "question-det"]


class Project(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: Literal[1]
    task: ProjectTask | None = None
    name: str = Field(min_length=1, max_length=60)
    images: list[ImageRecord] = Field(min_length=1)
    questionDocument: QuestionDetectionDocument | None = None
    questionProjection: bool = False

    @model_validator(mode="after")
    def unique_images(self):
        if self.task == "grounding" and self.questionDocument:
            raise ValueError("指代项目不能包含题框文档")
        if self.task == "question-det" and not self.questionProjection and any(
            image.elements or image.expressions for image in self.images
        ):
            raise ValueError("框题项目不能包含指代图元或 Query")
        if len({image.id for image in self.images}) != len(self.images):
            raise ValueError("Duplicate image IDs")
        if self.questionProjection and not self.questionDocument:
            raise ValueError("题框投影缺少原始文档")
        if self.questionDocument:
            sizes = {image.id: (image.width, image.height) for image in self.images}
            for index, page in enumerate(self.questionDocument.pages):
                if page.page_index != index or sizes.pop(page.image_id, None) != (page.width, page.height):
                    raise ValueError("题框文档页序、图像 ID 或尺寸与项目不符")
        return self


class SamPoint(Point):
    label: Literal[0, 1] = 1


class SamRequest(BaseModel):
    image: str = Field(max_length=90_000_000, pattern=r"^data:image/(png|jpeg|webp|gif);base64,")
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)
    points: list[SamPoint] = Field(default_factory=list, max_length=1000)
    box: tuple[float, float, float, float] | None = None
    service_url: str | None = None

    @model_validator(mode="after")
    def validate_prompts(self):
        if self.image_width * self.image_height > 48_000_000:
            raise ValueError("Image exceeds 48 megapixels")
        if not self.points and self.box is None:
            raise ValueError("Provide at least one point or a box")
        for point in self.points:
            if not 0 <= point.x <= self.image_width or not 0 <= point.y <= self.image_height:
                raise ValueError("Prompt points must be inside the image")
        if self.box is not None:
            x1, y1, x2, y2 = self.box
            if not all(math.isfinite(v) for v in self.box) or not (0 <= x1 < x2 <= self.image_width and 0 <= y1 < y2 <= self.image_height):
                raise ValueError("Invalid prompt box")
        return self


class SamResponse(BaseModel):
    polygons: list[list[tuple[float, float]]]
    polygon_holes: list[list[list[tuple[float, float]]]] = Field(default_factory=list)
    score: float | None = None

    @model_validator(mode="after")
    def validate_polygons(self):
        if not self.polygons or any(len(polygon) < 3 for polygon in self.polygons):
            raise ValueError("SAM must return at least one valid polygon")
        if self.polygon_holes and len(self.polygon_holes) != len(self.polygons):
            raise ValueError("SAM holes must correspond to polygon exteriors")
        rings = self.polygons + [hole for holes in self.polygon_holes for hole in holes]
        if any(len(ring) < 3 for ring in rings):
            raise ValueError("SAM holes need at least three vertices")
        if any(not math.isfinite(v) for polygon in rings for point in polygon for v in point):
            raise ValueError("Polygon coordinates must be finite")
        return self


class RefDetRequest(BaseModel):
    image: str = Field(max_length=90_000_000, pattern=r"^data:image/(png|jpeg|webp|gif);base64,")
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)
    query_types: list[QueryTypeKey] | None = None
    extra_instruction: str = Field(default="", max_length=1000)
    base_url: str | None = None
    api_key: str | None = None
    model: str | None = None
    color_offset: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_dimensions(self):
        if self.image_width * self.image_height > 48_000_000:
            raise ValueError("Image exceeds 48 megapixels")
        return self


class QuestionDetPageInput(BaseModel):
    id: str | None = None
    name: str = Field(default="page.jpg", max_length=200)
    image: str = Field(max_length=90_000_000, pattern=r"^data:image/(png|jpeg|webp|gif);base64,")
    image_width: int | None = Field(default=None, gt=0)
    image_height: int | None = Field(default=None, gt=0)


class QuestionDetAPIRequest(BaseModel):
    document_name: str = Field(default="多页题目框选文档", max_length=120)
    pages: list[QuestionDetPageInput] = Field(min_length=1, max_length=40)
    policy: QuestionDetPolicy = Field(default_factory=QuestionDetPolicy)
    extra_instruction: str = Field(default="", max_length=2000)
    max_repair_turns: int = Field(default=1, ge=0, le=3)
    concurrency: int = Field(default=2, ge=1, le=6)
    max_cost_cny: float = Field(default=3.0, ge=0.05, le=100.0)
    always_verify_page_boundaries: bool = False
    base_url: str | None = None
    api_key: str | None = None
    model: str | None = None

    @model_validator(mode="after")
    def unique_pages(self):
        ids = {page.id or f"qdet-page-{index:02d}" for index, page in enumerate(self.pages)}
        if len(ids) != len(self.pages):
            raise ValueError("框题序列的图片 ID 不能重复")
        return self


class QuestionDetValidateRequest(BaseModel):
    document: QuestionDetectionDocument
    pages: list[QuestionDetPageInput] = Field(default_factory=list)
    render_previews: bool = False


class RefDetAPIResponse(BaseModel):
    items: list[RefDetQueryItem]
    elements: list[Element]
    expressions: list[Expression]
    cost: CostSummary | None = None


class SegmentImageServiceRequest(BaseModel):
    image: str = Field(max_length=90_000_000, pattern=r"^data:image/(png|jpeg|webp|gif);base64,")
    image_width: int | None = Field(default=None, gt=0)
    image_height: int | None = Field(default=None, gt=0)
    text: str = Field(min_length=1, max_length=4096)
    mask_threshold: float = Field(default=0.5, gt=0, le=1.0)
    polygon_epsilon: float = Field(default=1.0, ge=0, le=10.0)
    max_new_tokens: int = Field(default=512, ge=1, le=8192)
    service_url: str | None = None
    include_preview: bool = False


class DoubaoGroundingRequest(BaseModel):
    image: str = Field(max_length=90_000_000, pattern=r"^data:image/(png|jpeg|webp|gif);base64,")
    image_width: int | None = Field(default=None, gt=0)
    image_height: int | None = Field(default=None, gt=0)
    prompt: str | None = Field(default=None, max_length=4000)
    queries: list[str] | None = None
    extra_instruction: str = Field(default="", max_length=2000)
    model: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    color_offset: int = Field(default=0, ge=0)
    include_preview: bool = False
    response_format: Literal["json", "text"] = "json"
    temperature: float = Field(default=0.1, ge=0.0, le=1.5)

    @model_validator(mode="after")
    def validate_query_input(self):
        has_prompt = bool(self.prompt and self.prompt.strip())
        has_queries = bool(self.queries and any(isinstance(q, str) and q.strip() for q in self.queries))
        if not has_prompt and not has_queries:
            raise ValueError("请提供 prompt 或 queries（至少一条元素描述）")
        return self


class HarnessRequest(BaseModel):
    image: str = Field(max_length=90_000_000, pattern=r"^data:image/(png|jpeg|webp|gif);base64,")
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)
    image_name: str = Field(default="image.jpg", max_length=200)
    query_types: list[QueryTypeKey] | None = None
    extra_instruction: str = Field(default="", max_length=1000)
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
    fallback_to_bbox: bool = True
    enable_vlm_verify: bool = True
    drop_failed: bool = True
    base_url: str | None = None
    api_key: str | None = None
    model: str | None = None
    sam2_url: str | None = None
    segment_image_url: str | None = None
    color_offset: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_dimensions(self):
        if self.image_width * self.image_height > 48_000_000:
            raise ValueError("Image exceeds 48 megapixels")
        return self


@contextmanager
def database():
    path = Path(os.getenv("GROUNDING_DATABASE", str(Path(__file__).parent / "data" / "grounding.sqlite3")))
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=10)
    try:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE IF NOT EXISTS projects (id TEXT PRIMARY KEY, content TEXT NOT NULL, updated_at TEXT NOT NULL)")
        yield db
        db.commit()
    finally:
        db.close()


@app.get("/api/health")
def health():
    default_model = (
        os.getenv("REFDET_MODEL", "doubao-seed-2-1-pro-260915").strip()
        or "doubao-seed-2-1-pro-260915"
    )
    services_status = get_external_services_status()
    return {
        "status": "ok",
        "version": "1.0.0",
        "sam_configured": bool(services_status["sam"]["configured"]),
        "segment_image_configured": bool(services_status["segment_image"]["configured"]),
        "doubao_grounding_configured": bool(services_status["doubao_grounding"]["configured"]),
        "refdet_configured": bool(os.getenv("REFDET_BASE_URL")),
        "default_model": default_model,
        "usd_to_cny_rate": load_usd_to_cny_rate(),
        "pricing": resolve_pricing_for_model(default_model).model_dump(),
        "storage": "sqlite",
    }


@app.get("/api/services/status")
def external_services_status():
    """List sanitized status for all external services (segment_image, sam, doubao_grounding)."""
    return {"services": get_external_services_status()}


@app.get("/api/models")
def list_models():
    """Return available multimodal model presets with CNY pricing converted via USD_TO_CNY_RATE."""
    presets = get_model_presets()
    default_model = next((p.id for p in presets if p.is_default), presets[0].id if presets else "")
    return {
        "default_model": default_model,
        "usd_to_cny_rate": load_usd_to_cny_rate(),
        "currency": "CNY",
        "models": [p.model_dump() for p in presets],
    }


@app.get("/api/query-schema")
def query_schema():
    return {"query_types": [spec.model_dump() for spec in QUERY_TYPE_SPECS]}


@app.get("/api/project", response_model=Project)
def get_project():
    return _read_project("current")


@app.get("/api/projects/{task}", response_model=Project)
def get_task_project(task: ProjectTask):
    return _read_project(task)


def _read_project(key: str):
    with database() as db:
        row = db.execute("SELECT content FROM projects WHERE id = ?", (key,)).fetchone()
    if row is None:
        raise HTTPException(404, "后端还没有项目。请先启用自动同步保存一个项目。")
    return json.loads(row[0])


@app.put("/api/project")
def put_project(project: Project):
    return _write_project("current", project)


@app.put("/api/projects/{task}")
def put_task_project(task: ProjectTask, project: Project):
    if project.task != task:
        raise HTTPException(422, "项目 task 必须与请求路径中的任务一致")
    if project.questionProjection:
        raise HTTPException(422, "请先将兼容投影转换为独立题框文档")
    return _write_project(task, project)


def _write_project(key: str, project: Project):
    now = datetime.now(timezone.utc).isoformat()
    with database() as db:
        db.execute("INSERT INTO projects (id, content, updated_at) VALUES (?, ?, ?) ON CONFLICT(id) DO UPDATE SET content=excluded.content, updated_at=excluded.updated_at", (key, project.model_dump_json(), now))
    return {"saved": True, "updated_at": now, "images": len(project.images)}


@app.post("/api/services/sam", response_model=SamResponse)
@app.post("/api/inference/sam", response_model=SamResponse)
async def segment(request: SamRequest):
    """Replace this adapter to integrate a SAM service with another wire format.

    Forwarded input: image data URL, original dimensions, points, box.
    Expected output: {polygons: [[[x, y], ...], ...], score?: number}.
    Coordinates are original image pixels, with origin at top left.
    """
    try:
        endpoint, _ = resolve_segmentation_urls(request.service_url)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if not endpoint:
        raise HTTPException(503, "尚未配置 SAM 服务。请在服务设置中填写地址，或配置后端 SAM_SERVICE_URL。")
    if not endpoint.startswith(("http://", "https://")):
        raise HTTPException(422, "SAM 服务地址必须以 http:// 或 https:// 开头。")
    if is_sglang_sam2(endpoint):
        if request.points or request.box is None:
            raise HTTPException(422, "当前 /segment/sam2 接口仅支持框提示，请切换到框选并清除正负点。")
        try:
            image = await ingest_image(request.image, width=request.image_width, height=request.image_height)
            result = await SglangSam2HttpAdapter(endpoint, segmentation_api_key(endpoint)).segment(image, box=request.box)
            if not result.polygons:
                raise ValueError("SAM2 返回空掩码，请调整框选区域")
            return SamResponse(polygons=result.polygons, polygon_holes=result.polygon_holes, score=result.score)
        except httpx.TimeoutException as exc:
            raise HTTPException(504, "SAM2 服务响应超时，请稍后重试。") from exc
        except httpx.HTTPError as exc:
            raise HTTPException(502, "SAM2 服务连接失败，请检查服务地址。") from exc
        except (ValueError, TypeError) as exc:
            raise HTTPException(502, f"SAM2 分割失败：{exc}") from exc
    headers = {}
    if key := os.getenv("SAM_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    try:
        async with httpx.AsyncClient(timeout=75) as client:
            response = await client.post(endpoint, json=request.model_dump(exclude={"service_url"}), headers=headers)
            response.raise_for_status()
            return SamResponse.model_validate(response.json())
    except httpx.TimeoutException as exc:
        raise HTTPException(504, "SAM 服务响应超时，请稍后重试。") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(502, "SAM 服务连接失败，请检查服务地址与运行状态。") from exc
    except (ValueError, TypeError) as exc:
        raise HTTPException(502, "SAM 返回格式无效，需要 polygons: [[[x,y],...],...]。") from exc


@app.post("/api/services/segment-image")
async def service_segment_image(request: SegmentImageServiceRequest):
    """Unified FastAPI gateway to external text-guided image segmentation (/segment/image)."""
    try:
        image = await ingest_image(request.image, width=request.image_width, height=request.image_height)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if image.width * image.height > 20_000_000:
        raise HTTPException(422, "图像超过 2000 万像素上限。")
    try:
        masks = await run_text_segmentation(
            image,
            text=request.text,
            mask_threshold=request.mask_threshold,
            polygon_epsilon=request.polygon_epsilon,
            max_new_tokens=request.max_new_tokens,
            service_url=request.service_url,
        )
    except LookupError as exc:
        raise HTTPException(503, str(exc)) from exc
    except httpx.TimeoutException as exc:
        raise HTTPException(504, "文本分割服务响应超时，请稍后重试。") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"文本分割服务连接失败：{exc}") from exc
    except (ValueError, TypeError) as exc:
        raise HTTPException(502, f"文本分割失败：{exc}") from exc

    instances = []
    refs: list[str | None] = []
    for idx, mask in enumerate(masks):
        bbox_px = list(mask.bbox) if mask.bbox is not None else None
        bbox_norm = None
        if mask.bbox is not None:
            x1, y1, x2, y2 = mask.bbox
            bbox_norm = {
                "xmin": round(x1 / image.width * 1000),
                "ymin": round(y1 / image.height * 1000),
                "xmax": round(x2 / image.width * 1000),
                "ymax": round(y2 / image.height * 1000),
            }
        instances.append(
            {
                "instance_index": idx,
                "label": mask.label,
                "mask_area": mask.mask_area,
                "bbox_px": bbox_px,
                "bbox_norm": bbox_norm,
                "polygons": mask.polygons,
                "polygon_holes": mask.polygon_holes,
            }
        )
        refs.append(f"inst_{idx}")

    preview_image = None
    if request.include_preview:
        rendered = _render_segmentation_preview(image, masks, refs, request.text)
        if rendered is not None:
            preview_image = rendered[1]

    return {
        "width": image.width,
        "height": image.height,
        "coordinate_system": "pixel_xy",
        "instances": instances,
        "preview_image": preview_image,
    }


@app.post("/api/services/doubao-grounding", response_model=DoubaoGroundingResult)
async def service_doubao_grounding(request: DoubaoGroundingRequest):
    """One-shot multi-object Doubao Grounding service (`label:caption:[x1,y1,x2,y2]` or `NONE`)."""
    try:
        image = await ingest_image(request.image, width=request.image_width, height=request.image_height)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if image.width * image.height > 48_000_000:
        raise HTTPException(422, "图像超过 4800 万像素上限。")
    try:
        service = DoubaoGroundingService.from_env(
            base_url=request.base_url,
            api_key=request.api_key,
            model=request.model,
        )
    except LookupError as exc:
        raise HTTPException(503, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc

    try:
        result = await service.ground(
            image,
            prompt=request.prompt,
            queries=request.queries,
            extra_instruction=request.extra_instruction,
            color_offset=request.color_offset,
            include_preview=request.include_preview,
            temperature=request.temperature,
        )
    except httpx.TimeoutException as exc:
        raise HTTPException(504, "豆包一次性 Grounding 服务响应超时，请稍后重试。") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"豆包一次性 Grounding 服务连接失败：{exc}") from exc
    except (ValueError, TypeError) as exc:
        raise HTTPException(502, f"豆包一次性 Grounding 解析失败：{exc}") from exc

    if request.response_format == "text":
        return PlainTextResponse(result.raw_text, media_type="text/plain; charset=utf-8")
    return result


@app.post("/api/inference/refdet", response_model=RefDetAPIResponse)
async def run_refdet(request: RefDetRequest):
    """Run multimodal RefDet agent across the 9 explicit query forms."""
    base_url = (request.base_url or os.getenv("REFDET_BASE_URL", "")).strip()
    if not base_url:
        raise HTTPException(503, "尚未配置 RefDet 服务。请在服务设置中填写地址，或配置后端 REFDET_BASE_URL。")
    if not base_url.startswith(("http://", "https://")):
        raise HTTPException(422, "RefDet 服务地址必须以 http:// 或 https:// 开头。")
    api_key = (request.api_key or os.getenv("REFDET_API_KEY", "")).strip()
    model = (request.model or os.getenv("REFDET_MODEL", "gpt-4o")).strip() or "gpt-4o"

    agent = RefDetAgent(base_url=base_url, api_key=api_key, model=model)
    try:
        result = await agent.adetect(
            image=request.image,
            query_types=request.query_types,
            extra_instruction=request.extra_instruction,
        )
        converted = result.to_studio_annotations(
            image_width=request.image_width,
            image_height=request.image_height,
            color_offset=request.color_offset,
        )
        return RefDetAPIResponse(
            items=result.items,
            elements=[Element.model_validate(el) for el in converted["elements"]],
            expressions=[Expression.model_validate(ex) for ex in converted["expressions"]],
            cost=result.cost,
        )
    except httpx.TimeoutException as exc:
        raise HTTPException(504, "RefDet 服务响应超时，请稍后重试。") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(502, "RefDet 服务连接失败，请检查服务地址、模型名与密钥。") from exc
    except (ValueError, TypeError) as exc:
        raise HTTPException(502, f"RefDet 返回格式无法解析：{exc}") from exc


def _build_harness_runtime(request: HarnessRequest) -> tuple[AutoLabelHarness, HarnessConfig]:
    base_url = (request.base_url or os.getenv("REFDET_BASE_URL", "")).strip()
    if not base_url:
        raise HTTPException(503, "尚未配置模型服务。请在服务设置或 .env 中配置 REFDET_BASE_URL。")
    if not base_url.startswith(("http://", "https://")):
        raise HTTPException(422, "模型服务地址必须以 http:// 或 https:// 开头。")
    api_key = (request.api_key or os.getenv("REFDET_API_KEY", "")).strip()
    model = (request.model or os.getenv("REFDET_MODEL", "gpt-4o")).strip() or "gpt-4o"
    try:
        sam2_url, segment_image_url = resolve_segmentation_urls(request.sam2_url, request.segment_image_url)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    sam2_key = segmentation_api_key(sam2_url)

    vlm = RefDetAgent(base_url=base_url, api_key=api_key, model=model)
    sam2 = _make_sam2_adapter(sam2_url, sam2_key) if (request.enable_sam2 and sam2_url) else None
    segment_image = ImageSegmentationHttpAdapter(segment_image_url, segmentation_api_key(segment_image_url)) if (request.enable_segment_image and segment_image_url) else None
    harness = AutoLabelHarness(vlm=vlm, sam2=sam2, segment_image=segment_image)
    cfg = HarnessConfig(
        query_types=request.query_types,
        extra_instruction=request.extra_instruction,
        max_queries=request.max_queries,
        max_turns=request.max_turns,
        max_cost_cny=request.max_cost_cny,
        enable_sam2=request.enable_sam2,
        enable_segment_image=request.enable_segment_image,
        enable_code_exec=request.enable_code_exec,
        enable_vlm_polygon=request.enable_vlm_polygon,
        enable_crop_zoom=request.enable_crop_zoom,
        enable_image_tools=request.enable_image_tools,
        enable_visual_inspect=request.enable_visual_inspect,
        sam2_url=sam2_url or None,
        sam2_api_key=sam2_key or None,
        segment_image_url=segment_image_url or None,
        fallback_to_bbox=request.fallback_to_bbox,
        enable_vlm_verify=request.enable_vlm_verify,
        drop_failed=request.drop_failed,
        color_offset=request.color_offset,
    )
    return harness, cfg


@app.post("/api/harness/auto-label", response_model=HarnessRunResult)
async def run_auto_label_harness(request: HarnessRequest):
    """Execute the closed-loop auto-labeling agent harness and return the final result."""
    harness, cfg = _build_harness_runtime(request)
    try:
        return await harness.arun(
            request.image,
            width=request.image_width,
            height=request.image_height,
            image_name=request.image_name,
            config=cfg,
        )
    except httpx.TimeoutException as exc:
        raise HTTPException(504, "自动标注流水线调用模型超时，请稍后重试。") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"自动标注流水线调用上游服务失败：{exc}") from exc
    except (ValueError, TypeError) as exc:
        raise HTTPException(502, f"自动标注流水线解析失败：{exc}") from exc


@app.post("/api/harness/auto-label/stream")
async def stream_auto_label_harness(request: HarnessRequest):
    """Stream real-time NDJSON agent loop events (turn/tool/visual preview/cost/result)."""
    harness, cfg = _build_harness_runtime(request)
    queue: asyncio.Queue[dict | None] = asyncio.Queue()

    async def on_event(evt: dict) -> None:
        await queue.put(evt)

    async def worker() -> None:
        try:
            await harness.arun(
                request.image,
                width=request.image_width,
                height=request.image_height,
                image_name=request.image_name,
                config=cfg,
                on_event=on_event,
            )
        except httpx.TimeoutException:
            await queue.put({"type": "error", "message": "自动标注 Agent 调用模型超时，请稍后重试。"})
        except httpx.HTTPError as exc:
            await queue.put({"type": "error", "message": f"自动标注 Agent 调用上游服务失败：{exc}"})
        except Exception as exc:
            await queue.put({"type": "error", "message": f"自动标注 Agent 执行失败：{exc}"})
        finally:
            await queue.put(None)

    task = asyncio.create_task(worker())

    async def ndjson_generator():
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield (json.dumps(item, ensure_ascii=False) + "\n").encode("utf-8")
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(
        ndjson_generator(),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


def _build_question_det_runtime(
    request: QuestionDetAPIRequest,
) -> tuple[QuestionDetectionHarness, QuestionDetConfig, list[dict]]:
    base_url = (request.base_url or os.getenv("REFDET_BASE_URL", "")).strip()
    if not base_url:
        raise HTTPException(503, "尚未配置模型服务。请在服务设置或 .env 中配置 REFDET_BASE_URL。")
    if not base_url.startswith(("http://", "https://")):
        raise HTTPException(422, "模型服务地址必须以 http:// 或 https:// 开头。")
    api_key = (request.api_key or os.getenv("REFDET_API_KEY", "")).strip()
    model = (request.model or os.getenv("REFDET_MODEL", "doubao-seed-2-1-pro-260915")).strip() or "doubao-seed-2-1-pro-260915"
    vlm = RefDetAgent(base_url=base_url, api_key=api_key, model=model)
    harness = QuestionDetectionHarness(vlm=vlm)
    cfg = QuestionDetConfig(
        policy=request.policy,
        extra_instruction=request.extra_instruction,
        max_repair_turns=request.max_repair_turns,
        concurrency=request.concurrency,
        max_cost_cny=request.max_cost_cny,
        always_verify_page_boundaries=request.always_verify_page_boundaries,
    )
    pages_payload = [
        {
            "id": p.id or f"qdet-page-{idx:02d}",
            "name": p.name,
            "image": p.image,
            "width": p.image_width,
            "height": p.image_height,
        }
        for idx, p in enumerate(request.pages)
    ]
    return harness, cfg, pages_payload


@app.get("/api/question-det/schema")
def question_det_schema():
    """Return full Question Detection v1.0 taxonomy (13 fine-grained categories, relations, completeness)."""
    return get_question_det_schema()


@app.get("/api/question-det/simulation", response_model=QuestionDetRunResult)
def question_det_simulation():
    """Return built-in 6-page 25-scenario synthetic simulation suite with Macro & Fine grids (0 API cost)."""
    images, doc = build_25_scenario_simulation_suite()
    validation = validate_question_document(doc)
    macro_im = render_overview_grid_pil(images, doc, mode="macro")
    fine_im = render_overview_grid_pil(images, doc, mode="fine")
    studio_proj = to_studio_project(doc, images, status="done")
    return QuestionDetRunResult(
        document=doc,
        validation=validation,
        overview_macro_image=_pil_to_data_url(macro_im) if macro_im is not None else None,
        overview_fine_image=_pil_to_data_url(fine_im) if fine_im is not None else None,
        studio_project=studio_proj,
        stages=[],
    )


@app.post("/api/question-det/validate")
async def question_det_validate(request: QuestionDetValidateRequest):
    """Normalize, validate, and optionally re-render Macro/Fine contact sheets for a QuestionDetectionDocument."""
    doc = normalize_document(request.document)
    validation = validate_question_document(doc)
    overview_macro = None
    overview_fine = None
    studio_project = None
    if request.pages:
        if len(request.pages) != len(doc.pages) or any(
            page.page_index != index or (source.id and source.id != page.image_id)
            for index, (source, page) in enumerate(zip(request.pages, doc.pages))
        ):
            raise HTTPException(422, "原图与题框文档的页数或顺序不一致")
        images = [
            await ingest_image(p.image, width=p.image_width, height=p.image_height, name=p.name)
            for p in request.pages
        ]
        if any((src.width, src.height) != (page.width, page.height) for src, page in zip(images, doc.pages)):
            raise HTTPException(422, "原图与题框文档尺寸不一致")
        if request.render_previews:
            m_im = render_overview_grid_pil(images, doc, mode="macro")
            f_im = render_overview_grid_pil(images, doc, mode="fine")
            overview_macro = _pil_to_data_url(m_im) if m_im is not None else None
            overview_fine = _pil_to_data_url(f_im) if f_im is not None else None
        studio_project = to_studio_project(doc, images, status="annotating")
    return {
        "document": doc.model_dump(),
        "validation": validation.model_dump(),
        "overview_macro_image": overview_macro,
        "overview_fine_image": overview_fine,
        "studio_project": studio_project,
    }


@app.post("/api/question-det/auto-label", response_model=QuestionDetRunResult)
async def run_question_det_auto_label(request: QuestionDetAPIRequest):
    """Run synchronous 5-stage multi-page question detection & relation-graph auto-labeling."""
    harness, cfg, pages_payload = _build_question_det_runtime(request)
    try:
        return await harness.arun(
            pages_payload,
            document_name=request.document_name,
            config=cfg,
        )
    except httpx.TimeoutException as exc:
        raise HTTPException(504, "多页题目检测调用模型超时，请稍后重试。") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"多页题目检测调用上游服务失败：{exc}") from exc
    except (ValueError, TypeError) as exc:
        raise HTTPException(502, f"多页题目检测解析失败：{exc}") from exc


@app.post("/api/question-det/auto-label/stream")
async def stream_question_det_auto_label(request: QuestionDetAPIRequest):
    """Stream real-time NDJSON progress events for 5-stage multi-page question detection."""
    harness, cfg, pages_payload = _build_question_det_runtime(request)
    queue: asyncio.Queue[dict | None] = asyncio.Queue()

    async def on_event(evt: dict) -> None:
        await queue.put(evt)

    async def worker() -> None:
        try:
            await harness.arun(
                pages_payload,
                document_name=request.document_name,
                config=cfg,
                on_event=on_event,
            )
        except httpx.TimeoutException:
            await queue.put({"type": "error", "message": "多页题目检测调用模型超时，请稍后重试。"})
        except httpx.HTTPError as exc:
            await queue.put({"type": "error", "message": f"多页题目检测调用上游服务失败：{exc}"})
        except Exception as exc:
            await queue.put({"type": "error", "message": f"多页题目检测执行失败：{exc}"})
        finally:
            await queue.put(None)

    task = asyncio.create_task(worker())

    async def ndjson_generator():
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield (json.dumps(item, ensure_ascii=False) + "\n").encode("utf-8")
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(
        ndjson_generator(),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=os.getenv("SERVER_HOST", "0.0.0.0"),
        port=int(os.getenv("SERVER_PORT", "8174")),
        workers=1,
    )
