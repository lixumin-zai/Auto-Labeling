"""One-shot Doubao Multi-Object Grounding Service.

Uses the concise native line format:
    label:caption:[x1,y1,x2,y2]
(or NONE when nothing matches) in a 0..1000 normalized integer coordinate space,
supporting both single-description multi-instance queries (e.g. "所有的接线柱")
and multi-object/multi-description queries in a single VLM call.
"""
from __future__ import annotations

import base64
import io
import os
import re
from typing import Any

import httpx
from pydantic import BaseModel, Field

from refdet import (
    STUDIO_COLORS,
    CostSummary,
    RefDetAgent,
    aggregate_cost_summary,
    compute_token_usage,
    load_dotenv_files,
    resolve_pricing_for_model,
)

from .base import ImageSource, redact_url

try:
    from PIL import Image, ImageDraw
except Exception:  # pragma: no cover
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]

DEFAULT_DOUBAO_MODEL = "doubao-seed-2-1-pro-260915"

DOUBAO_GROUNDING_SYSTEM_PROMPT = """#Role
根据用户给出的元素描述, 在图中定位所有符合该描述的目标, 用坐标指出其位置。

# attention
- 只输出符合描述的目标, 不要把图中其它无关物体也列出来
- 支持多物体与多目标定位：用户可能一次给出多个物体/元素描述，一句描述也可能对应多个目标(如"所有的滚轮"、"电流表的所有接线柱")，有几个符合条件的目标就输出几行，每行一个
- 图中找不到符合描述的目标时, 只输出 NONE, 不要硬凑一个框；若一次给出多个物体描述，仅输出图中实际存在的目标行（全部不存在时输出 NONE）
- 坐标归一化到 1000*1000 坐标系, 取整数, 格式严格为 [x1,y1,x2,y2]（x1<x2 水平从左到右，y1<y2 垂直从上到下）
- 直接输出结果, 不要加解释或代码块

# output format
label:caption:[x1,y1,x2,y2]

# 示例
小车:左边的小车:[234,125,457,798]
小车:右边的小车:[560,125,790,798]"""


class DoubaoDetection(BaseModel):
    index: int
    label: str
    caption: str
    bbox_norm: tuple[int, int, int, int] = Field(description="[x1, y1, x2, y2] in 0..1000")
    bbox_px: tuple[float, float, float, float] = Field(description="[x1, y1, x2, y2] in original image pixels")
    line: str


class DoubaoGroundingResult(BaseModel):
    model: str
    width: int
    height: int
    prompt: str
    raw_text: str
    lines: list[str] = Field(default_factory=list)
    detections: list[DoubaoDetection] = Field(default_factory=list)
    elements: list[dict[str, Any]] = Field(default_factory=list)
    cost: CostSummary | None = None
    preview_image: str | None = None


def resolve_doubao_config(
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> tuple[str, str, str]:
    load_dotenv_files()
    resolved_base = (
        (base_url or "").strip()
        or os.getenv("DOUBAO_BASE_URL", "").strip()
        or os.getenv("REFDET_BASE_URL", "").strip()
    )
    resolved_key = (
        api_key.strip()
        if api_key is not None
        else (os.getenv("DOUBAO_API_KEY", "").strip() or os.getenv("REFDET_API_KEY", "").strip())
    )
    resolved_model = (
        (model or "").strip()
        or os.getenv("DOUBAO_GROUNDING_MODEL", "").strip()
        or DEFAULT_DOUBAO_MODEL
    )
    return resolved_base, resolved_key, resolved_model


def get_doubao_grounding_status(
    *,
    base_url: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    resolved_base, resolved_key, resolved_model = resolve_doubao_config(base_url=base_url, model=model)
    pricing = resolve_pricing_for_model(resolved_model)
    return {
        "configured": bool(resolved_base),
        "base_url": redact_url(resolved_base) if resolved_base else None,
        "model": resolved_model,
        "api_key_set": bool(resolved_key),
        "output_format": "label:caption:[x1,y1,x2,y2]",
        "pricing": pricing.model_dump(),
    }


_BBOX_TAIL_RE = re.compile(
    r"[:：]\s*\[\s*(-?\d+(?:\.\d+)?)\s*[,，]\s*(-?\d+(?:\.\d+)?)\s*[,，]\s*(-?\d+(?:\.\d+)?)\s*[,，]\s*(-?\d+(?:\.\d+)?)\s*\]\s*$"
)
_LEADING_BULLET_RE = re.compile(r"^\s*(?:[-*•]+|\d+[.)、])\s+")


def parse_doubao_grounding_lines(
    raw_text: str,
    width: int,
    height: int,
) -> tuple[list[DoubaoDetection], list[str], str]:
    """Parse `label:caption:[x1,y1,x2,y2]` lines (or `NONE`) into structured detections + canonical text."""
    cleaned = raw_text.strip()
    fenced = re.search(r"```(?:text|txt|plain)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    if fenced:
        cleaned = fenced.group(1).strip()

    if not cleaned or cleaned.strip().upper() == "NONE":
        return [], [], "NONE"

    detections: list[DoubaoDetection] = []
    canonical_lines: list[str] = []

    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if not line or line.upper() == "NONE":
            continue
        line = _LEADING_BULLET_RE.sub("", line).strip()
        m = _BBOX_TAIL_RE.search(line)
        if not m:
            continue
        prefix = line[: m.start()].strip()
        if not prefix:
            continue
        # Split prefix into label : caption (first colon separates label from caption)
        colon_match = re.search(r"[:：]", prefix)
        if colon_match:
            label = prefix[: colon_match.start()].strip()
            caption = prefix[colon_match.end() :].strip()
        else:
            label = prefix
            caption = prefix
        label = label or caption or "目标"
        caption = caption or label

        coords = [int(round(float(m.group(i)))) for i in range(1, 5)]
        x1 = max(0, min(1000, coords[0]))
        y1 = max(0, min(1000, coords[1]))
        x2 = max(0, min(1000, coords[2]))
        y2 = max(0, min(1000, coords[3]))
        if x1 > x2:
            x1, x2 = x2, x1
        if y1 > y2:
            y1, y2 = y2, y1
        if x2 <= x1 or y2 <= y1:
            continue

        px1 = round(x1 / 1000.0 * width, 1)
        py1 = round(y1 / 1000.0 * height, 1)
        px2 = round(x2 / 1000.0 * width, 1)
        py2 = round(y2 / 1000.0 * height, 1)
        canon = f"{label}:{caption}:[{x1},{y1},{x2},{y2}]"
        detections.append(
            DoubaoDetection(
                index=len(detections),
                label=label,
                caption=caption,
                bbox_norm=(x1, y1, x2, y2),
                bbox_px=(px1, py1, px2, py2),
                line=canon,
            )
        )
        canonical_lines.append(canon)

    if not detections:
        return [], [], "NONE"
    return detections, canonical_lines, "\n".join(canonical_lines)


def _detections_to_studio_elements(
    detections: list[DoubaoDetection],
    color_offset: int = 0,
) -> list[dict[str, Any]]:
    elements: list[dict[str, Any]] = []
    for idx, det in enumerate(detections):
        x1, y1, x2, y2 = det.bbox_px
        elements.append(
            {
                "id": f"doubao-{idx + 1}",
                "name": det.caption if det.caption != det.label else det.label,
                "color": STUDIO_COLORS[(color_offset + idx) % len(STUDIO_COLORS)],
                "visible": True,
                "shapes": [
                    {
                        "kind": "polygon",
                        "operation": "add",
                        "points": [
                            {"x": x1, "y": y1},
                            {"x": x2, "y": y1},
                            {"x": x2, "y": y2},
                            {"x": x1, "y": y2},
                        ],
                    }
                ],
            }
        )
    return elements


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    if len(h) == 6:
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    return (16, 185, 129)


def render_detections_preview(
    image: ImageSource,
    detections: list[DoubaoDetection],
    *,
    max_side: int = 1024,
) -> str | None:
    """Render grounded bounding boxes onto the original image (larger boxes first, smaller parts on top)."""
    if Image is None or ImageDraw is None or not detections:
        return None
    if "," not in image.data_url:
        return None
    try:
        raw = base64.b64decode(image.data_url.split(",", 1)[1])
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

    ordered = sorted(
        detections,
        key=lambda d: -((d.bbox_px[2] - d.bbox_px[0]) * (d.bbox_px[3] - d.bbox_px[1])),
    )
    for det in ordered:
        rgb = _hex_to_rgb(STUDIO_COLORS[det.index % len(STUDIO_COLORS)])
        x1, y1, x2, y2 = det.bbox_px
        rx1, ry1, rx2, ry2 = x1 * sx, y1 * sy, x2 * sx, y2 * sy
        region = Image.new("RGBA", (rw, rh), (0, 0, 0, 0))
        rdraw = ImageDraw.Draw(region, "RGBA")
        rdraw.rectangle((rx1, ry1, rx2, ry2), fill=(rgb[0], rgb[1], rgb[2], 58), outline=(rgb[0], rgb[1], rgb[2], 245), width=3)
        overlay.alpha_composite(region)
        draw = ImageDraw.Draw(overlay, "RGBA")
        tag = f"#{det.index}"
        tx = max(2, min(rw - 42, int(rx1)))
        ty = max(2, min(rh - 20, int(ry1) - 18))
        draw.rectangle((tx, ty, tx + max(28, len(tag) * 9 + 8), ty + 18), fill=(rgb[0], rgb[1], rgb[2], 235))
        draw.text((tx + 5, ty + 3), tag, fill=(255, 255, 255, 255))

    combined = Image.alpha_composite(base, overlay).convert("RGB")
    buf = io.BytesIO()
    combined.save(buf, format="JPEG", quality=86)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build_user_prompt(
    *,
    prompt: str | None = None,
    queries: list[str] | None = None,
    extra_instruction: str = "",
) -> str:
    parts: list[str] = []
    if prompt and prompt.strip():
        parts.append(prompt.strip())
    cleaned_queries = [q.strip() for q in (queries or []) if isinstance(q, str) and q.strip()]
    if cleaned_queries:
        if len(cleaned_queries) == 1 and not parts:
            parts.append(cleaned_queries[0])
        else:
            lines = ["请定位图中符合以下所有描述的目标（每个匹配目标输出一行 label:caption:[x1,y1,x2,y2]）："]
            for idx, q in enumerate(cleaned_queries, start=1):
                lines.append(f"{idx}. {q}")
            parts.append("\n".join(lines))
    if not parts:
        raise ValueError("请提供 prompt 或 queries（至少一条元素描述）")
    if extra_instruction.strip():
        parts.append(f"补充要求：{extra_instruction.strip()}")
    return "\n\n".join(parts)


class DoubaoGroundingService:
    """External one-shot Doubao Grounding service using `label:caption:[x1,y1,x2,y2]` format."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str = "",
        model: str = DEFAULT_DOUBAO_MODEL,
        timeout: float | None = None,
    ):
        self.base_url = base_url.strip()
        if not self.base_url:
            raise ValueError("Missing DOUBAO_BASE_URL / REFDET_BASE_URL configuration")
        self.api_key = api_key.strip()
        self.model = model.strip() or DEFAULT_DOUBAO_MODEL
        self.timeout = timeout
        self._agent = RefDetAgent(
            base_url=self.base_url,
            api_key=self.api_key,
            model=self.model,
            timeout=self.timeout,
        )

    @classmethod
    def from_env(
        cls,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
    ) -> DoubaoGroundingService:
        resolved_base, resolved_key, resolved_model = resolve_doubao_config(
            base_url=base_url,
            api_key=api_key,
            model=model,
        )
        if not resolved_base:
            raise LookupError("尚未配置豆包 Grounding 服务。请配置 REFDET_BASE_URL（或 DOUBAO_BASE_URL）与 REFDET_API_KEY。")
        return cls(
            base_url=resolved_base,
            api_key=resolved_key,
            model=resolved_model,
            timeout=timeout,
        )

    async def ground(
        self,
        image: ImageSource,
        *,
        prompt: str | None = None,
        queries: list[str] | None = None,
        extra_instruction: str = "",
        color_offset: int = 0,
        include_preview: bool = False,
        temperature: float = 0.1,
    ) -> DoubaoGroundingResult:
        user_prompt = build_user_prompt(
            prompt=prompt,
            queries=queries,
            extra_instruction=extra_instruction,
        )
        pricing = resolve_pricing_for_model(self.model)
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": DOUBAO_GROUNDING_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {"type": "image_url", "image_url": {"url": image.data_url}},
                    ],
                },
            ],
        }
        if self._agent.reasoning_effort:
            payload["reasoning_effort"] = self._agent.reasoning_effort

        async with httpx.AsyncClient(timeout=self._agent.timeout) as client:
            response = await client.post(
                self._agent._endpoint(),
                json=payload,
                headers=self._agent._headers(),
            )
            self._agent._raise_for_status(response)
            body = response.json()
            raw_reply = self._agent._extract_message_content(body)

        usage = compute_token_usage(
            body.get("usage"),
            pricing,
            stage="豆包一次性 Grounding",
            model=str(body.get("model") or self.model),
        )
        cost = aggregate_cost_summary([usage], pricing)

        detections, lines, canonical_text = parse_doubao_grounding_lines(
            raw_reply,
            width=image.width,
            height=image.height,
        )
        elements = _detections_to_studio_elements(detections, color_offset=color_offset)
        preview = render_detections_preview(image, detections) if include_preview else None

        return DoubaoGroundingResult(
            model=self.model,
            width=image.width,
            height=image.height,
            prompt=user_prompt,
            raw_text=canonical_text,
            lines=lines,
            detections=detections,
            elements=elements,
            cost=cost,
            preview_image=preview,
        )
