"""Universal Diagram & Referring Detection (RefDet) Agent.

Supports ten explicit query forms across four top-level tiers (点 / 线 / 文本 / 面 + 拒识):
1. 点 (point)
2. 线 (line: segment / line / path)
3. 文本 (text: literal text / label / formula regions)
4. 基础类别 (basic_category)
5. 文本指代 (text_ref)
6. 状态 (state)
7. 空间与方位 (spatial)
8. 序数 (ordinal)
9. 部件级指代 (part)
10. 无目标 / 拒识 (no_target)

Deprecated categories (excluded from generation): 外观属性 (pure attribute modifier), 功能与常识推理.
"""
from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field, model_validator


def load_dotenv_files() -> None:
    """Load key=value entries from backend/.env and project root .env without overwriting existing env vars."""
    here = Path(__file__).resolve().parent
    for env_path in (here / ".env", here.parent / ".env"):
        if not env_path.is_file():
            continue
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip("\"'")
            if key:
                os.environ.setdefault(key, value)

QueryTypeKey = Literal[
    "point",
    "line",
    "text",
    "basic_category",
    "text_ref",
    "state",
    "spatial",
    "ordinal",
    "part",
    "no_target",
]
QueryGeometry = Literal["point", "line", "region", "none"]
LineKind = Literal["segment", "line", "path"]


class QueryTypeSpec(BaseModel):
    key: QueryTypeKey
    label: str
    group: Literal["geometry", "text", "region", "negative"]
    geometry: QueryGeometry
    description: str
    examples: list[str]
    expected_output: str


QUERY_TYPE_SPECS: tuple[QueryTypeSpec, ...] = (
    QueryTypeSpec(
        key="point",
        label="点",
        group="geometry",
        geometry="point",
        description="具体的点（几何顶点、交点、标注点、受力作用点等）",
        examples=["点A", "直线l与圆O的交点"],
        expected_output="输出精确的单个点坐标 [y, x]",
    ),
    QueryTypeSpec(
        key="line",
        label="线",
        group="geometry",
        geometry="line",
        description="线段（segment）、直线（line）或曲线路径（path）",
        examples=["线段AB", "直线l", "光线传播路径"],
        expected_output="标明 line_kind（segment/line/path）并输出有序点列 [[y1, x1], [y2, x2], ...]",
    ),
    QueryTypeSpec(
        key="text",
        label="文本",
        group="text",
        geometry="region",
        description="图中的文字、字母、数字、标号、刻度值、符号或公式区域本身（与点、线、面同级，专门用于召回文字区域）",
        examples=['文本"A"', '电流表的文本"0.6"', '电压表的文本"U"', '文本"乙"'],
        expected_output="仅框选指定文字/标号区域本身的最小紧致包围盒，严禁包含周围物理器件或无关背景",
    ),
    QueryTypeSpec(
        key="basic_category",
        label="基础类别",
        group="region",
        geometry="region",
        description="物体或内部细粒度同类子件的通用名称（召回全部同类实例，如整件器具或物体内的全部接线柱；召回文字区域本身请使用独立的「文本」类别）",
        examples=["酒精灯", "电流表", "接线柱", "电流表的接线柱"],
        expected_output="覆盖图中（或指定母体内）全部同类物理实体或细粒度子件实例",
    ),
    QueryTypeSpec(
        key="text_ref",
        label="文本指代",
        group="region",
        geometry="region",
        description="通过图中附带的文字/字母/数字/正负号来定位某个具体实体或内部子件（文字仅用来定位该对象；若要召回文字本身请使用「文本」类别）",
        examples=["小车A", "开关S₁", "电流表的0.6接线柱", "电池组的正极接线柱"],
        expected_output="必须分割/框选该标号所指代的具体实体或子部件本身（如“小车A”标小车、“0.6接线柱”标接线柱实体，严禁只框字符 A 或 0.6）；召回文字本身请用独立的「文本」(text) 类别",
    ),
    QueryTypeSpec(
        key="state",
        label="状态",
        group="region",
        geometry="region",
        description="物体或其内部部件当前所处的物理状态、通断/开关状态、盛装关系或正在发生的动作/受力",
        examples=["点燃的酒精灯", "断开的刀开关", "向左偏转的电流表指针", "被镊子夹住的木块"],
        expected_output="仅定位满足该物理状态、通断状态、盛装关系或动作/受力条件的目标",
    ),
    QueryTypeSpec(
        key="spatial",
        label="空间与方位",
        group="region",
        geometry="region",
        description="绝对位置或与参照物（含母体内部相对方位）的相对方位，必须带有具体参照物",
        examples=["左边的小球", "小车上的方块", "灯泡L₂底座左侧的接线柱", "电流表表盘正下方的接线柱"],
        expected_output="根据具体参照物与空间方位精确定位宏观实体或内部细粒度部件",
    ),
    QueryTypeSpec(
        key="ordinal",
        label="序数",
        group="region",
        geometry="region",
        description="空间排列顺序（第N个）或同类别中的特征对比（最……的），同样适用于物体内部的有序子件",
        examples=["从左数第二个试管", "最高的那支量筒", "电流表从左数第二个接线柱"],
        expected_output="按指定排序方向或同类对比定位唯一对应目标（宏观实体或内部子件）",
    ),
    QueryTypeSpec(
        key="part",
        label="部件级指代",
        group="region",
        geometry="region",
        description="指向某个完整物体内部或附着的细粒度功能子件/局部组件（如接线柱、正负极、表盘、指针、刀片、灯芯、拉手、轮子等），支持单件或同一母体内的同类子件",
        examples=["电流表的负接线柱", "灯泡L₂的左接线柱", "电流表的表盘", "开关S₁的刀片", "酒精灯的灯芯", "小车的轮子"],
        expected_output="仅精确分割/框选指定的内部细粒度子部件，严禁包含物体的其余部分或母体整件",
    ),
    QueryTypeSpec(
        key="no_target",
        label="无目标 / 拒识",
        group="negative",
        geometry="none",
        description="画面中根本不存在该物体，或属性/状态组合与图像矛盾",
        examples=["绿色的酒精灯", "显微镜（图中未出现）"],
        expected_output="targets 必须为空数组 []，不定位任何目标",
    ),
)

QUERY_SPEC_BY_KEY: dict[str, QueryTypeSpec] = {spec.key: spec for spec in QUERY_TYPE_SPECS}
QUERY_SPEC_BY_LABEL: dict[str, QueryTypeSpec] = {spec.label: spec for spec in QUERY_TYPE_SPECS}

STUDIO_COLORS: tuple[str, ...] = (
    "#10b981",
    "#f59e0b",
    "#6366f1",
    "#0ea5e9",
    "#ec4899",
    "#f97316",
    "#84cc16",
    "#a855f7",
)


def normalize_query_type(raw: str) -> QueryTypeSpec | None:
    cleaned = raw.strip()
    if cleaned in QUERY_SPEC_BY_KEY:
        return QUERY_SPEC_BY_KEY[cleaned]
    if cleaned in QUERY_SPEC_BY_LABEL:
        return QUERY_SPEC_BY_LABEL[cleaned]
    aliases: dict[str, QueryTypeKey] = {
        "点标注": "point",
        "线标注": "line",
        "线段": "line",
        "直线": "line",
        "曲线": "line",
        "基础类别指代": "basic_category",
        "文字": "text",
        "文本区域": "text",
        "文字区域": "text",
        "字符": "text",
        "文本标注": "text",
        "状态与动作": "state",
        "状态动作": "state",
        "空间方位": "spatial",
        "序数指代": "ordinal",
        "部件": "part",
        "部件指代": "part",
        "无目标": "no_target",
        "拒识": "no_target",
        "无目标/拒识": "no_target",
    }
    key = aliases.get(cleaned.replace(" ", ""))
    return QUERY_SPEC_BY_KEY[key] if key else None


def _parse_xy_pair(val: Any) -> tuple[int, int] | None:
    """Parse either {'x': x, 'y': y} or legacy [y, x] into normalized (y, x)."""
    if isinstance(val, dict) and "x" in val and "y" in val:
        return (int(round(float(val["y"]))), int(round(float(val["x"]))))
    if isinstance(val, (list, tuple)) and len(val) == 2:
        return (int(round(float(val[0]))), int(round(float(val[1]))))
    return None


class RefDetTarget(BaseModel):
    """Normalized [0, 1000] target geometry for a RefDet query item."""

    label: str = Field(default="", description="目标简短名称（用于元素命名）")
    point: tuple[int, int] | None = Field(default=None, description="[y, x] in 0..1000")
    points: list[tuple[int, int]] | None = Field(
        default=None, description="Ordered [[y, x], ...] in 0..1000 for line/path"
    )
    line_kind: LineKind | None = Field(default=None, description="segment | line | path")
    bbox: tuple[int, int, int, int] | None = Field(
        default=None, description="[ymin, xmin, ymax, xmax] in 0..1000"
    )
    polygon: list[tuple[int, int]] | None = Field(
        default=None, description="Optional polygon [[y, x], ...] in 0..1000"
    )

    @model_validator(mode="before")
    @classmethod
    def normalize_named_coords(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "point" in out and out["point"] is not None:
            parsed = _parse_xy_pair(out["point"])
            if parsed is not None:
                out["point"] = parsed
        if "points" in out and isinstance(out["points"], list):
            out["points"] = [p for raw in out["points"] if (p := _parse_xy_pair(raw)) is not None]
        if "polygon" in out and isinstance(out["polygon"], list):
            out["polygon"] = [p for raw in out["polygon"] if (p := _parse_xy_pair(raw)) is not None]
        if "bbox" in out and isinstance(out["bbox"], dict):
            b = out["bbox"]
            if all(k in b for k in ("xmin", "ymin", "xmax", "ymax")):
                out["bbox"] = (
                    int(round(float(b["ymin"]))),
                    int(round(float(b["xmin"]))),
                    int(round(float(b["ymax"]))),
                    int(round(float(b["xmax"]))),
                )
            elif all(k in b for k in ("x1", "y1", "x2", "y2")):
                out["bbox"] = (
                    int(round(float(b["y1"]))),
                    int(round(float(b["x1"]))),
                    int(round(float(b["y2"]))),
                    int(round(float(b["x2"]))),
                )
        return out

    @model_validator(mode="after")
    def clamp_coordinates(self) -> RefDetTarget:
        def clamp(v: int | float) -> int:
            return max(0, min(1000, int(round(v))))

        if self.point is not None:
            self.point = (clamp(self.point[0]), clamp(self.point[1]))
        if self.points is not None:
            self.points = [(clamp(y), clamp(x)) for y, x in self.points]
        if self.bbox is not None:
            y1, x1, y2, x2 = (clamp(v) for v in self.bbox)
            self.bbox = (min(y1, y2), min(x1, x2), max(y1, y2), max(x1, x2))
        if self.polygon is not None:
            self.polygon = [(clamp(y), clamp(x)) for y, x in self.polygon]
        return self


class RefDetQueryItem(BaseModel):
    query_type: QueryTypeKey
    category: str
    query: str = Field(min_length=1, max_length=1000)
    targets: list[RefDetTarget] = Field(default_factory=list)
    rationale: str | None = None

    @model_validator(mode="after")
    def enforce_contract(self) -> RefDetQueryItem:
        spec = QUERY_SPEC_BY_KEY[self.query_type]
        self.category = spec.label
        if self.query_type == "no_target":
            self.targets = []
        elif self.query_type == "point":
            self.targets = [t for t in self.targets if t.point is not None]
        elif self.query_type == "line":
            valid: list[RefDetTarget] = []
            for t in self.targets:
                if t.points and len(t.points) >= 2:
                    if t.line_kind is None:
                        t.line_kind = "path" if len(t.points) > 2 else "segment"
                    valid.append(t)
            self.targets = valid
        else:
            self.targets = [
                t
                for t in self.targets
                if (t.polygon and len(t.polygon) >= 3)
                or (t.bbox is not None and t.bbox[2] > t.bbox[0] and t.bbox[3] > t.bbox[1])
            ]
        return self


class PricingConfig(BaseModel):
    input_per_m: float = Field(default=4.8, ge=0.0)
    output_per_m: float = Field(default=24.0, ge=0.0)
    cache_hit_per_m: float = Field(default=1.2, ge=0.0)
    currency: str = Field(default="CNY")


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(0.0, float(raw))
    except ValueError:
        return default


def load_usd_to_cny_rate() -> float:
    load_dotenv_files()
    rate = _env_float("USD_TO_CNY_RATE", 6.7)
    return rate if rate > 0 else 6.7


def load_pricing_from_env() -> PricingConfig:
    load_dotenv_files()
    return PricingConfig(
        input_per_m=_env_float("REFDET_PRICE_INPUT_PER_M", 4.8),
        output_per_m=_env_float("REFDET_PRICE_OUTPUT_PER_M", 24.0),
        cache_hit_per_m=_env_float("REFDET_PRICE_CACHE_HIT_PER_M", 1.2),
        currency=os.getenv("REFDET_CURRENCY", "CNY").strip() or "CNY",
    )


class ModelPreset(BaseModel):
    id: str
    label: str
    provider: str = ""
    capabilities: str = ""
    context_window: str = ""
    max_output: str = ""
    native_currency: Literal["CNY", "USD"] = "CNY"
    native_input_per_m: float
    native_output_per_m: float
    native_cache_hit_per_m: float
    usd_to_cny_rate: float = 6.7
    pricing: PricingConfig
    is_default: bool = False


def get_model_presets() -> list[ModelPreset]:
    """Return selectable multimodal model presets with all billing normalized to CNY."""
    load_dotenv_files()
    rate = load_usd_to_cny_rate()
    default_model = (
        os.getenv("REFDET_MODEL", "doubao-seed-2-1-pro-260915").strip()
        or "doubao-seed-2-1-pro-260915"
    )

    doubao_in = _env_float("REFDET_PRICE_INPUT_PER_M", 4.8)
    doubao_out = _env_float("REFDET_PRICE_OUTPUT_PER_M", 24.0)
    doubao_hit = _env_float("REFDET_PRICE_CACHE_HIT_PER_M", 1.2)

    gem_in_usd = _env_float("GEMINI_HYDROGEN_PRICE_INPUT_USD", 1.05)
    gem_out_usd = _env_float("GEMINI_HYDROGEN_PRICE_OUTPUT_USD", 5.25)
    gem_hit_usd = _env_float("GEMINI_HYDROGEN_PRICE_CACHE_HIT_USD", 0.053)

    presets: list[ModelPreset] = [
        ModelPreset(
            id="doubao-seed-2-1-pro-260915",
            label="豆包 Seed 2.1 Pro",
            provider="火山引擎 / Doubao",
            capabilities="全模态 · 视觉工具调用",
            context_window="256K",
            max_output="32K",
            native_currency="CNY",
            native_input_per_m=doubao_in,
            native_output_per_m=doubao_out,
            native_cache_hit_per_m=doubao_hit,
            usd_to_cny_rate=rate,
            pricing=PricingConfig(
                input_per_m=round(doubao_in, 6),
                output_per_m=round(doubao_out, 6),
                cache_hit_per_m=round(doubao_hit, 6),
                currency="CNY",
            ),
        ),
        ModelPreset(
            id="gemini-4-hydrogen",
            label="Gemini 4 Hydrogen",
            provider="Google / Gemini",
            capabilities="全模态",
            context_window="1M",
            max_output="64K",
            native_currency="USD",
            native_input_per_m=gem_in_usd,
            native_output_per_m=gem_out_usd,
            native_cache_hit_per_m=gem_hit_usd,
            usd_to_cny_rate=rate,
            pricing=PricingConfig(
                input_per_m=round(gem_in_usd * rate, 6),
                output_per_m=round(gem_out_usd * rate, 6),
                cache_hit_per_m=round(gem_hit_usd * rate, 6),
                currency="CNY",
            ),
        ),
    ]

    if not any(p.id.lower() == default_model.lower() for p in presets):
        env_pricing = load_pricing_from_env()
        presets.insert(
            0,
            ModelPreset(
                id=default_model,
                label=default_model,
                provider="自定义配置",
                capabilities="全模态",
                native_currency="USD" if env_pricing.currency.upper() == "USD" else "CNY",
                native_input_per_m=env_pricing.input_per_m,
                native_output_per_m=env_pricing.output_per_m,
                native_cache_hit_per_m=env_pricing.cache_hit_per_m,
                usd_to_cny_rate=rate,
                pricing=PricingConfig(
                    input_per_m=round(
                        env_pricing.input_per_m * (rate if env_pricing.currency.upper() == "USD" else 1.0),
                        6,
                    ),
                    output_per_m=round(
                        env_pricing.output_per_m * (rate if env_pricing.currency.upper() == "USD" else 1.0),
                        6,
                    ),
                    cache_hit_per_m=round(
                        env_pricing.cache_hit_per_m * (rate if env_pricing.currency.upper() == "USD" else 1.0),
                        6,
                    ),
                    currency="CNY",
                ),
            ),
        )

    for p in presets:
        p.is_default = p.id.lower() == default_model.lower()

    return presets


def resolve_pricing_for_model(model: str | None) -> PricingConfig:
    """Resolve CNY pricing for a selected model ID, automatically converting USD presets via USD_TO_CNY_RATE."""
    target = (model or "").strip().lower()
    if target:
        for preset in get_model_presets():
            if preset.id.lower() == target:
                return preset.pricing
    return load_pricing_from_env()


class TokenUsage(BaseModel):
    stage: str = ""
    model: str = ""
    prompt_tokens: int = 0
    uncached_input_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    input_cost: float = 0.0
    cache_hit_cost: float = 0.0
    output_cost: float = 0.0
    total_cost: float = 0.0


class CostSummary(BaseModel):
    currency: str = "CNY"
    pricing: PricingConfig = Field(default_factory=load_pricing_from_env)
    total_calls: int = 0
    prompt_tokens: int = 0
    uncached_input_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    input_cost: float = 0.0
    cache_hit_cost: float = 0.0
    output_cost: float = 0.0
    total_cost: float = 0.0
    calls: list[TokenUsage] = Field(default_factory=list)


def compute_token_usage(
    raw_usage: dict[str, Any] | None,
    pricing: PricingConfig,
    *,
    stage: str = "",
    model: str = "",
) -> TokenUsage:
    if not isinstance(raw_usage, dict):
        return TokenUsage(stage=stage, model=model)
    prompt_tokens = max(0, int(raw_usage.get("prompt_tokens") or raw_usage.get("input_tokens") or 0))
    completion_tokens = max(0, int(raw_usage.get("completion_tokens") or raw_usage.get("output_tokens") or 0))

    cached_tokens = 0
    details = raw_usage.get("prompt_tokens_details")
    if isinstance(details, dict) and details.get("cached_tokens") is not None:
        cached_tokens = int(details.get("cached_tokens") or 0)
    elif raw_usage.get("cache_read_input_tokens") is not None:
        cached_tokens = int(raw_usage.get("cache_read_input_tokens") or 0)
    elif raw_usage.get("cached_tokens") is not None:
        cached_tokens = int(raw_usage.get("cached_tokens") or 0)

    cached_tokens = max(0, min(cached_tokens, prompt_tokens))
    uncached_input = max(0, prompt_tokens - cached_tokens)
    total_tokens = int(raw_usage.get("total_tokens") or (prompt_tokens + completion_tokens))

    input_cost = round((uncached_input / 1_000_000.0) * pricing.input_per_m, 6)
    cache_hit_cost = round((cached_tokens / 1_000_000.0) * pricing.cache_hit_per_m, 6)
    output_cost = round((completion_tokens / 1_000_000.0) * pricing.output_per_m, 6)
    total_cost = round(input_cost + cache_hit_cost + output_cost, 6)

    return TokenUsage(
        stage=stage,
        model=model,
        prompt_tokens=prompt_tokens,
        uncached_input_tokens=uncached_input,
        cached_tokens=cached_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        input_cost=input_cost,
        cache_hit_cost=cache_hit_cost,
        output_cost=output_cost,
        total_cost=total_cost,
    )


def aggregate_cost_summary(
    calls: list[TokenUsage],
    pricing: PricingConfig | None = None,
) -> CostSummary:
    cfg = pricing or load_pricing_from_env()
    prompt_tokens = sum(c.prompt_tokens for c in calls)
    uncached_input = sum(c.uncached_input_tokens for c in calls)
    cached_tokens = sum(c.cached_tokens for c in calls)
    completion_tokens = sum(c.completion_tokens for c in calls)
    total_tokens = sum(c.total_tokens for c in calls)
    input_cost = round(sum(c.input_cost for c in calls), 6)
    cache_hit_cost = round(sum(c.cache_hit_cost for c in calls), 6)
    output_cost = round(sum(c.output_cost for c in calls), 6)
    total_cost = round(input_cost + cache_hit_cost + output_cost, 6)
    return CostSummary(
        currency=cfg.currency,
        pricing=cfg,
        total_calls=len(calls),
        prompt_tokens=prompt_tokens,
        uncached_input_tokens=uncached_input,
        cached_tokens=cached_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        input_cost=input_cost,
        cache_hit_cost=cache_hit_cost,
        output_cost=output_cost,
        total_cost=total_cost,
        calls=calls,
    )


class RefDetResult(BaseModel):
    items: list[RefDetQueryItem] = Field(default_factory=list)
    raw_text: str = ""
    cost: CostSummary | None = None

    def to_studio_annotations(
        self,
        image_width: int,
        image_height: int,
        color_offset: int = 0,
    ) -> dict[str, list[dict[str, Any]]]:
        """Convert normalized RefDet outputs into Grounding Studio elements & expressions."""
        elements: list[dict[str, Any]] = []
        expressions: list[dict[str, Any]] = []
        dedup_map: dict[str, str] = {}

        def to_px(y: int, x: int) -> dict[str, float]:
            return {
                "x": round((x / 1000.0) * image_width, 1),
                "y": round((y / 1000.0) * image_height, 1),
            }

        def shape_from_target(spec: QueryTypeSpec, target: RefDetTarget) -> dict[str, Any] | None:
            if spec.geometry == "point" and target.point is not None:
                return {
                    "kind": "point",
                    "operation": "add",
                    "points": [to_px(target.point[0], target.point[1])],
                }
            if spec.geometry == "line" and target.points and len(target.points) >= 2:
                return {
                    "kind": "line",
                    "operation": "add",
                    "lineKind": target.line_kind or ("path" if len(target.points) > 2 else "segment"),
                    "points": [to_px(y, x) for y, x in target.points],
                }
            if spec.geometry == "region":
                if target.polygon and len(target.polygon) >= 3:
                    return {
                        "kind": "polygon",
                        "operation": "add",
                        "points": [to_px(y, x) for y, x in target.polygon],
                    }
                if target.bbox is not None:
                    y1, x1, y2, x2 = target.bbox
                    if y2 > y1 and x2 > x1:
                        return {
                            "kind": "polygon",
                            "operation": "add",
                            "points": [
                                to_px(y1, x1),
                                to_px(y1, x2),
                                to_px(y2, x2),
                                to_px(y2, x1),
                            ],
                        }
            return None

        for item in self.items:
            spec = QUERY_SPEC_BY_KEY[item.query_type]
            linked_ids: list[str] = []

            if spec.geometry != "none":
                for idx, target in enumerate(item.targets):
                    shape = shape_from_target(spec, target)
                    if shape is None:
                        continue
                    sig = json.dumps(shape, sort_keys=True)
                    if sig in dedup_map:
                        el_id = dedup_map[sig]
                    else:
                        el_id = str(uuid.uuid4())
                        dedup_map[sig] = el_id
                        fallback_name = (
                            target.label.strip()
                            if target.label and target.label.strip()
                            else (item.query if len(item.targets) == 1 else f"{item.query} #{idx + 1}")
                        )
                        color = STUDIO_COLORS[(color_offset + len(elements)) % len(STUDIO_COLORS)]
                        elements.append(
                            {
                                "id": el_id,
                                "name": fallback_name[:40],
                                "color": color,
                                "visible": True,
                                "shapes": [shape],
                            }
                        )
                    if el_id not in linked_ids:
                        linked_ids.append(el_id)

                # Skip regional/geometry queries whose parsed targets were all invalid.
                if not linked_ids:
                    continue

            expressions.append(
                {
                    "id": str(uuid.uuid4()),
                    "text": item.query,
                    "category": spec.label,
                    "elementIds": linked_ids,
                }
            )

        return {"elements": elements, "expressions": expressions}


def build_system_prompt(query_types: list[QueryTypeKey] | None = None) -> str:
    active_specs = (
        [QUERY_SPEC_BY_KEY[k] for k in query_types if k in QUERY_SPEC_BY_KEY]
        if query_types
        else list(QUERY_TYPE_SPECS)
    )
    if not active_specs:
        active_specs = list(QUERY_TYPE_SPECS)

    spec_lines: list[str] = []
    for idx, spec in enumerate(active_specs, start=1):
        examples = "、".join(spec.examples)
        spec_lines.append(
            f"{idx}. **{spec.label} (`{spec.key}`)**\n"
            f"   - 定义：{spec.description}\n"
            f"   - 样例：{examples}\n"
            f"   - 预期输出：{spec.expected_output}"
        )

    return f"""# Role
你是一个面向全学科试题图表与自然场景的指代检测与分割（Referring Detection / Grounding）专家。你的任务是精准分析输入图像，严格按照指定的 Query 形式生成高质量指代查询与精确几何标注。

# Coordinate System (必须使用具名字段，严禁混淆 x 与 y)
- 所有坐标均使用归一化整数坐标，范围 `0` 到 `1000`：`x` 水平从左到右（0=最左，1000=最右），`y` 垂直从上到下（0=最顶，1000=最底）。
- 点坐标格式：`{{"x": 480, "y": 320}}`
- 线/路径格式：有序点列 `[{{"x": 480, "y": 320}}, {{"x": 760, "y": 320}}, ...]`，并指定 `line_kind`（`segment` 线段 / `line` 直线 / `path` 曲线）
- 区域/文本包围盒格式：`{{"xmin": 120, "ymin": 410, "xmax": 290, "ymax": 740}}`（若轮廓清晰且非矩形，也可额外给出 `polygon`: `[{{"x": 120, "y": 410}}, ...]`）

# Query 形式规范（严格遵守）
{chr(10).join(spec_lines)}

# 严格禁止与注意事项
1. **不再单独生成以下废弃类别**：
   - 不使用纯「外观属性」状语（如“白色的纱布”）作为独立类别；
   - 不使用「功能与常识推理」（如“用来加热的仪器”“用于测量电流的仪表”“最重的小球”）。
2. **独立「文本 (`text`)」类别 vs 实体指代边界**：
   - **`text`（文本，与点/线/面同级）**：专门用于召回图中的文字、字符、数字、符号、公式区域本身（如 `文本"A"`、`电流表的文本"0.6"`、`文本"乙"`），框选文字本身的最小紧致包围盒。
   - **`basic_category`（基础类别）**：只用于物理实体或细粒度同类子件的全量召回（如“酒精灯”“接线柱”“电流表的接线柱”），覆盖图中（或母体内）**全部**该类实例。
3. **文本指代（`text_ref`）必须标实体/子件本身**：`text_ref` 是借图中文字/标号/符号来定位具体物体或内部子部件（如“小车A”“开关S₁”“电流表的0.6接线柱”“电池组的正极接线柱”），目标实际是**小车 / 开关 / 接线柱本身**，字母、数字或正负号仅用于定位对象，**严禁只框文字本身**（框文字请使用 `text` 类别）！
4. **多粒度与物体内部细粒度召回**：既要覆盖宏观主体，也必须深入物体内部召回关键功能/交互子件（如接线柱、正负极、表盘、指针、刀片、玻璃泡、按钮、拉手、灯芯、滑片等）；对核心细粒度子件同样可使用 `part`、`text_ref`、`spatial`、`ordinal` 多维度表述。
5. **部件级指代边界**：`part` 类 Query 必须**仅框选/分割指定的局部部件**（如“电流表的0.6接线柱”“灯泡L₂的左接线柱”“酒精灯的灯芯”），严禁把整件物体包含进去。
6. **无目标 / 拒识**：`no_target` 类 Query 必须构造图中实际不存在的物体或矛盾的属性组合，且 `targets` 必须为 `[]`。

# Output Format
仅输出合法 JSON（不要输出解释性前后缀），格式如下：
```json
{{
  "items": [
    {{
      "query_type": "point",
      "query": "点A",
      "targets": [{{"label": "点A", "point": {{"x": 480, "y": 320}}}}]
    }},
    {{
      "query_type": "line",
      "query": "线段AB",
      "targets": [{{"label": "线段AB", "line_kind": "segment", "points": [{{"x": 480, "y": 320}}, {{"x": 760, "y": 320}}]}}]
    }},
    {{
      "query_type": "text",
      "query": "文本\"A\"",
      "targets": [{{"label": "文本\"A\"", "bbox": {{"xmin": 460, "ymin": 270, "xmax": 500, "ymax": 310}}}}]
    }},
    {{
      "query_type": "basic_category",
      "query": "酒精灯",
      "targets": [
        {{"label": "酒精灯 1", "bbox": {{"xmin": 120, "ymin": 410, "xmax": 290, "ymax": 740}}}},
        {{"label": "酒精灯 2", "bbox": {{"xmin": 520, "ymin": 415, "xmax": 690, "ymax": 745}}}}
      ]
    }},
    {{
      "query_type": "part",
      "query": "酒精灯的灯芯",
      "targets": [{{"label": "酒精灯灯芯", "bbox": {{"xmin": 195, "ymin": 410, "xmax": 220, "ymax": 470}}}}]
    }},
    {{
      "query_type": "no_target",
      "query": "显微镜",
      "targets": []
    }}
  ]
}}
```"""


def _extract_json_payload(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    if fenced:
        cleaned = fenced.group(1).strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("Model output does not contain valid JSON object")
        data = json.loads(cleaned[start : end + 1])

    if isinstance(data, list):
        return {"items": data}
    if not isinstance(data, dict):
        raise ValueError("Model output JSON must be an object or array")
    return data


def parse_refdet_response(raw_text: str) -> RefDetResult:
    """Parse VLM JSON response into validated RefDetResult."""
    payload = _extract_json_payload(raw_text)
    raw_items = payload.get("items")
    if not isinstance(raw_items, list):
        raise ValueError("RefDet JSON response must include an 'items' list")

    items: list[RefDetQueryItem] = []
    for entry in raw_items:
        if not isinstance(entry, dict):
            continue
        raw_type = str(entry.get("query_type") or entry.get("category") or "").strip()
        spec = normalize_query_type(raw_type)
        if spec is None:
            continue
        query_text = str(entry.get("query") or entry.get("text") or "").strip()
        if not query_text:
            continue
        raw_targets = entry.get("targets")
        targets: list[RefDetTarget] = []
        if isinstance(raw_targets, list):
            for t in raw_targets:
                if not isinstance(t, dict):
                    continue
                try:
                    targets.append(RefDetTarget.model_validate(t))
                except Exception:
                    continue
        item = RefDetQueryItem(
            query_type=spec.key,
            category=spec.label,
            query=query_text,
            targets=targets,
            rationale=entry.get("rationale") if isinstance(entry.get("rationale"), str) else None,
        )
        # Keep no_target always; keep others only if they have >=1 valid target
        if item.query_type == "no_target" or item.targets:
            items.append(item)

    return RefDetResult(items=items, raw_text=raw_text)


def _to_image_url(image: str | Path) -> str:
    if isinstance(image, Path) or (
        isinstance(image, str)
        and not image.startswith(("data:image/", "http://", "https://"))
    ):
        path = Path(image)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        mime, _ = mimetypes.guess_type(path.name)
        mime = mime or "image/jpeg"
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{encoded}"
    return image


_VERTEX_UNSUPPORTED_SCHEMA_KEYS = {
    "exclusiveMinimum",
    "exclusiveMaximum",
    "additionalProperties",
    "$schema",
    "default",
    "const",
    "examples",
}


def _sanitize_schema_node(node: Any) -> Any:
    if isinstance(node, list):
        return [_sanitize_schema_node(item) for item in node]
    if not isinstance(node, dict):
        return node
    cleaned: dict[str, Any] = {}
    for k, v in node.items():
        if k in _VERTEX_UNSUPPORTED_SCHEMA_KEYS:
            continue
        if k == "enum" and isinstance(v, list) and not all(isinstance(x, str) for x in v):
            continue
        cleaned[k] = _sanitize_schema_node(v)
    return cleaned


def _sanitize_tools_for_vertex(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip JSON Schema fields rejected by Vertex AI / Gemini function_declarations."""
    sanitized: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            sanitized.append(tool)
            continue
        copy_tool = dict(tool)
        fn = copy_tool.get("function")
        if isinstance(fn, dict):
            copy_fn = dict(fn)
            if "parameters" in copy_fn:
                copy_fn["parameters"] = _sanitize_schema_node(copy_fn["parameters"])
            copy_tool["function"] = copy_fn
        sanitized.append(copy_tool)
    return sanitized


class RefDetAgent:
    """OpenAI-compatible multimodal RefDet agent supporting all 9 query forms."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str = "gpt-4o",
        timeout: float | None = None,
        reasoning_effort: str | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = (
            timeout
            if timeout is not None
            else float(os.getenv("REFDET_TIMEOUT", "180"))
        )
        env_effort = os.getenv("REFDET_REASONING_EFFORT", "").strip()
        if reasoning_effort is not None:
            cleaned = reasoning_effort.strip()
            self.reasoning_effort = None if cleaned.lower() in ("", "off", "none") else cleaned
        elif env_effort:
            self.reasoning_effort = None if env_effort.lower() in ("off", "none") else env_effort
        elif any(tok in model.lower() for tok in ("seed-2", "seed-1-6", "thinking")):
            self.reasoning_effort = "minimal"
        else:
            self.reasoning_effort = None
        self.system_prompt = build_system_prompt()

    def _endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _build_payload(
        self,
        image: str | Path,
        query_types: list[QueryTypeKey] | None = None,
        extra_instruction: str = "",
        temperature: float = 0.2,
    ) -> dict[str, Any]:
        image_url = _to_image_url(image)
        system_prompt = build_system_prompt(query_types)
        selected_labels = (
            [QUERY_SPEC_BY_KEY[k].label for k in query_types if k in QUERY_SPEC_BY_KEY]
            if query_types
            else [spec.label for spec in QUERY_TYPE_SPECS]
        )
        user_text = (
            f"请分析这张图像，围绕以下 Query 形式生成高质量指代标注：{', '.join(selected_labels)}。"
            "对于图中不适用的形式可以省略；若包含“无目标 / 拒识”，请至少给出 1–2 条合理的拒识样本（targets 为 []）。"
        )
        if extra_instruction.strip():
            user_text = f"{user_text}\n补充要求：{extra_instruction.strip()}"

        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                },
            ],
        }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        return payload

    def _extract_message_content(self, body: dict[str, Any]) -> str:
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("Upstream RefDet response missing 'choices'")
        message = choices[0].get("message", {})
        content = message.get("content", "")
        if isinstance(content, list):
            return "\n".join(
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
        return str(content)

    def _raise_for_status(self, response: httpx.Response) -> None:
        if response.is_success:
            return
        detail = ""
        try:
            body = response.json()
            if isinstance(body, dict):
                err = body.get("error")
                if isinstance(err, dict) and err.get("message"):
                    detail = str(err["message"])
                elif body.get("detail"):
                    detail = str(body["detail"])
        except Exception:
            detail = response.text[:300].strip()
        msg = f"HTTP {response.status_code}" + (f": {detail}" if detail else "")
        raise httpx.HTTPStatusError(msg, request=response.request, response=response)

    async def achat_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        temperature: float = 0.2,
        stage: str = "agent_turn",
        pricing: PricingConfig | None = None,
        tool_choice: str | dict[str, Any] = "auto",
        on_delta: Callable[[dict[str, Any]], Awaitable[None] | None] | None = None,
    ) -> tuple[dict[str, Any], TokenUsage]:
        """Single turn of OpenAI-compatible function/tool calling with optional SSE streaming & cost accounting."""
        resolved_pricing = pricing or resolve_pricing_for_model(self.model)
        safe_tools = (
            _sanitize_tools_for_vertex(tools)
            if "gemini" in self.model.lower()
            else tools
        )
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": temperature,
            "messages": messages,
            "tools": safe_tools,
            "tool_choice": tool_choice,
        }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort

        if on_delta is None:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    self._endpoint(), json=payload, headers=self._headers()
                )
                self._raise_for_status(response)
                body = response.json()

            choices = body.get("choices")
            if not isinstance(choices, list) or not choices:
                raise ValueError("Upstream response missing 'choices'")
            message = choices[0].get("message") or {}
            usage = compute_token_usage(
                body.get("usage"),
                resolved_pricing,
                stage=stage,
                model=str(body.get("model") or self.model),
            )
            return message, usage

        async def _emit_delta(item: dict[str, Any]) -> None:
            maybe = on_delta(item)
            if maybe is not None:
                await maybe

        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}

        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls_by_idx: dict[int, dict[str, Any]] = {}
        thinking_blocks: list[Any] = []
        top_provider_fields: dict[str, Any] = {}
        raw_usage: dict[str, Any] | None = None
        resp_model = self.model

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            async with client.stream(
                "POST", self._endpoint(), json=payload, headers=self._headers()
            ) as response:
                if not response.is_success:
                    await response.aread()
                    self._raise_for_status(response)

                content_type = (response.headers.get("content-type") or "").lower()
                if "text/event-stream" not in content_type:
                    await response.aread()
                    body = response.json()
                    choices = body.get("choices")
                    if not isinstance(choices, list) or not choices:
                        raise ValueError("Upstream response missing 'choices'")
                    message = choices[0].get("message") or {}
                    raw_c = message.get("content") or ""
                    if isinstance(raw_c, str) and raw_c:
                        await _emit_delta({"channel": "content", "delta": raw_c})
                    usage = compute_token_usage(
                        body.get("usage"),
                        resolved_pricing,
                        stage=stage,
                        model=str(body.get("model") or self.model),
                    )
                    return message, usage

                async for raw_line in response.aiter_lines():
                    line = raw_line.strip()
                    if not line or line.startswith(":") or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        continue
                    try:
                        chunk = json.loads(data_str)
                    except ValueError:
                        continue
                    if not isinstance(chunk, dict):
                        continue
                    if chunk.get("model"):
                        resp_model = str(chunk["model"])
                    if isinstance(chunk.get("usage"), dict):
                        raw_usage = chunk["usage"]
                    choices = chunk.get("choices") or []
                    if not isinstance(choices, list) or not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    if not isinstance(delta, dict):
                        continue

                    if isinstance(delta.get("provider_specific_fields"), dict):
                        top_provider_fields.update(delta["provider_specific_fields"])
                    if isinstance(delta.get("thinking_blocks"), list):
                        thinking_blocks.extend(delta["thinking_blocks"])

                    reasoning_delta = delta.get("reasoning_content") or delta.get("reasoning")
                    if isinstance(reasoning_delta, str) and reasoning_delta:
                        reasoning_parts.append(reasoning_delta)
                        await _emit_delta({"channel": "reasoning", "delta": reasoning_delta})

                    content_delta = delta.get("content")
                    c_text = ""
                    if isinstance(content_delta, str):
                        c_text = content_delta
                    elif isinstance(content_delta, list):
                        c_text = "".join(
                            str(part.get("text", ""))
                            for part in content_delta
                            if isinstance(part, dict) and part.get("text")
                        )
                    if c_text:
                        content_parts.append(c_text)
                        await _emit_delta({"channel": "content", "delta": c_text})

                    tc_deltas = delta.get("tool_calls")
                    if isinstance(tc_deltas, list):
                        for tc_delta in tc_deltas:
                            if not isinstance(tc_delta, dict):
                                continue
                            idx = int(tc_delta.get("index", len(tool_calls_by_idx)))
                            entry = tool_calls_by_idx.get(idx)
                            if entry is None:
                                entry = {
                                    "id": "",
                                    "type": "function",
                                    "function": {"name": "", "arguments": ""},
                                }
                                tool_calls_by_idx[idx] = entry
                            if tc_delta.get("id"):
                                entry["id"] = str(tc_delta["id"])
                            if tc_delta.get("type"):
                                entry["type"] = str(tc_delta["type"])
                            if isinstance(tc_delta.get("provider_specific_fields"), dict):
                                entry.setdefault("provider_specific_fields", {}).update(
                                    tc_delta["provider_specific_fields"]
                                )
                            fn_delta = tc_delta.get("function") or {}
                            if isinstance(fn_delta, dict):
                                name_part = str(fn_delta.get("name") or "")
                                args_part = str(fn_delta.get("arguments") or "")
                                if name_part:
                                    entry["function"]["name"] += name_part
                                if args_part:
                                    entry["function"]["arguments"] += args_part
                                if name_part or args_part:
                                    await _emit_delta(
                                        {
                                            "channel": "tool_args",
                                            "tool_index": idx,
                                            "tool_name": entry["function"]["name"],
                                            "delta": args_part,
                                        }
                                    )

        message: dict[str, Any] = {
            "role": "assistant",
            "content": "".join(content_parts),
        }
        if tool_calls_by_idx:
            message["tool_calls"] = [tool_calls_by_idx[i] for i in sorted(tool_calls_by_idx)]
        if reasoning_parts:
            message["reasoning_content"] = "".join(reasoning_parts)
        if thinking_blocks:
            message["thinking_blocks"] = thinking_blocks
        if top_provider_fields:
            message["provider_specific_fields"] = top_provider_fields

        usage = compute_token_usage(
            raw_usage,
            resolved_pricing,
            stage=stage,
            model=resp_model,
        )
        return message, usage

    async def achat_json_with_usage(
        self,
        system_prompt: str,
        user_text: str,
        image: str | Path | None = None,
        *,
        temperature: float = 0.2,
        stage: str = "",
        pricing: PricingConfig | None = None,
        max_retries: int = 2,
    ) -> tuple[dict[str, Any], str, list[TokenUsage]]:
        """Send a chat completion request, parse JSON (with retry on format error), and return token usage."""
        resolved_pricing = pricing or resolve_pricing_for_model(self.model)
        user_content: Any
        if image is not None:
            image_url = _to_image_url(image)
            user_content = [
                {"type": "text", "text": user_text},
                {"type": "image_url", "image_url": {"url": image_url}},
            ]
        else:
            user_content = user_text

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        usages: list[TokenUsage] = []
        last_error: Exception | None = None

        for attempt in range(max_retries):
            payload: dict[str, Any] = {
                "model": self.model,
                "temperature": temperature,
                "messages": messages,
            }
            if self.reasoning_effort:
                payload["reasoning_effort"] = self.reasoning_effort

            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    self._endpoint(), json=payload, headers=self._headers()
                )
                self._raise_for_status(response)
                body = response.json()

            raw_text = self._extract_message_content(body)
            usages.append(
                compute_token_usage(
                    body.get("usage"),
                    resolved_pricing,
                    stage=stage or f"call_{attempt + 1}",
                    model=str(body.get("model") or self.model),
                )
            )
            try:
                return _extract_json_payload(raw_text), raw_text, usages
            except ValueError as exc:
                last_error = exc
                if attempt + 1 >= max_retries:
                    break
                messages.append({"role": "assistant", "content": raw_text})
                messages.append(
                    {
                        "role": "user",
                        "content": "你刚才的输出不是合法 JSON。请严格只输出一个合法 JSON 对象，不要包含任何多余说明文字。",
                    }
                )

        raise ValueError(f"Model JSON parsing failed after {max_retries} attempts: {last_error}")

    async def achat_json(
        self,
        system_prompt: str,
        user_text: str,
        image: str | Path | None = None,
        temperature: float = 0.2,
    ) -> tuple[dict[str, Any], str]:
        """Send a multimodal or text chat completion request and parse its JSON body."""
        data, raw_text, _ = await self.achat_json_with_usage(
            system_prompt,
            user_text,
            image=image,
            temperature=temperature,
        )
        return data, raw_text

    def detect(
        self,
        image: str | Path,
        query_types: list[QueryTypeKey] | None = None,
        extra_instruction: str = "",
        temperature: float = 0.2,
    ) -> RefDetResult:
        payload = self._build_payload(image, query_types, extra_instruction, temperature)
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(self._endpoint(), json=payload, headers=self._headers())
            self._raise_for_status(response)
            raw_text = self._extract_message_content(response.json())
        return parse_refdet_response(raw_text)

    async def adetect(
        self,
        image: str | Path,
        query_types: list[QueryTypeKey] | None = None,
        extra_instruction: str = "",
        temperature: float = 0.2,
    ) -> RefDetResult:
        pricing = resolve_pricing_for_model(self.model)
        payload = self._build_payload(image, query_types, extra_instruction, temperature)
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(self._endpoint(), json=payload, headers=self._headers())
            self._raise_for_status(response)
            body = response.json()
            raw_text = self._extract_message_content(body)
        result = parse_refdet_response(raw_text)
        usage = compute_token_usage(
            body.get("usage"),
            pricing,
            stage="refdet",
            model=str(body.get("model") or self.model),
        )
        result.cost = aggregate_cost_summary([usage], pricing)
        return result

    def __call__(
        self,
        image: str | Path,
        query_types: list[QueryTypeKey] | None = None,
        extra_instruction: str = "",
        temperature: float = 0.2,
    ) -> RefDetResult:
        return self.detect(image, query_types, extra_instruction, temperature)


if __name__ == "__main__":
    import sys

    load_dotenv_files()
    agent = RefDetAgent(
        base_url=os.getenv("REFDET_BASE_URL", "https://api.openai.com/v1"),
        api_key=os.getenv("REFDET_API_KEY", ""),
        model=os.getenv("REFDET_MODEL", "gpt-4o"),
    )
    if len(sys.argv) > 1:
        res = agent(sys.argv[1])
        print(res.model_dump_json(indent=2))
    else:
        print(agent.system_prompt)
