"""External SAM / SAM2 segmentation service adapters (/segment/sam2 & legacy SAM HTTP)."""
from __future__ import annotations

import math
from typing import Any

import httpx

from .base import (
    ImageSource,
    SegmentationMask,
    _SglangClient,
    _parse_mask,
    is_sglang_sam2,
    redact_url,
    resolve_segmentation_urls,
    segmentation_api_key,
)


class SglangSam2HttpAdapter(_SglangClient):
    """Client for SGLang /segment/sam2 JSON bbox segmentation endpoint."""

    supports_points = False

    async def segment(
        self,
        image: ImageSource,
        *,
        box: tuple[float, float, float, float] | None = None,
        points: list[dict[str, Any]] | None = None,
    ) -> SegmentationMask:
        if box is None or points:
            raise ValueError("/segment/sam2 仅支持 bbox 提示，请提供 bbox，不要传正负点")
        if any(not math.isfinite(v) for v in box) or not (
            0 <= box[0] < box[2] <= image.width and 0 <= box[1] < box[3] <= image.height
        ):
            raise ValueError("SAM2 bbox 必须为原图范围内的 xyxy 像素坐标")
        data = await self._post(image, {"bbox": list(box)})
        return _parse_mask(data, image, sam2=True)


class Sam2HttpAdapter:
    """HTTP adapter for an independent legacy SAM/SAM2 segmentation service supporting points & box."""

    supports_points = True

    def __init__(self, endpoint: str, api_key: str = "", timeout: float = 60.0):
        self.endpoint = endpoint.strip()
        self.api_key = api_key.strip()
        self.timeout = timeout

    async def segment(
        self,
        image: ImageSource,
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
            raise ValueError("SAM2 returned no valid polygons")
        score = body.get("score")
        return polygons, float(score) if isinstance(score, (int, float)) else None


def make_sam2_adapter(endpoint: str, api_key: str = "") -> SglangSam2HttpAdapter | Sam2HttpAdapter:
    return SglangSam2HttpAdapter(endpoint, api_key) if is_sglang_sam2(endpoint) else Sam2HttpAdapter(endpoint, api_key)


def get_sam_status(service_url: str | None = None) -> dict[str, Any]:
    try:
        endpoint, _ = resolve_segmentation_urls(service_url, None)
    except ValueError as exc:
        return {"configured": False, "endpoint": None, "supports_points": False, "api_key_set": False, "error": str(exc)}
    api_key = segmentation_api_key(endpoint) if endpoint else ""
    return {
        "configured": bool(endpoint),
        "endpoint": redact_url(endpoint) if endpoint else None,
        "supports_points": bool(endpoint and not is_sglang_sam2(endpoint)),
        "api_key_set": bool(api_key),
        "error": None,
    }
