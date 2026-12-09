"""Clients for the JSON SGLang segmentation endpoints; no local model runtime."""
from __future__ import annotations

import asyncio
import base64
import math
import os
import uuid
from typing import Any, Protocol
from urllib.parse import urlsplit, urlunsplit

import httpx
from pydantic import BaseModel, Field


class ImageSource(Protocol):
    data_url: str
    width: int
    height: int


class SegmentationMask(BaseModel):
    label: str = ""
    bbox: tuple[float, float, float, float] | None = None
    polygons: list[list[tuple[float, float]]] = Field(default_factory=list)
    # One list of holes for each exterior, in the same order as polygons.
    polygon_holes: list[list[list[tuple[float, float]]]] = Field(default_factory=list)
    mask_area: int = Field(ge=0)
    score: float | None = None


def is_sglang_sam2(endpoint: str) -> bool:
    return urlsplit(endpoint).path.rstrip("/").endswith("/segment/sam2")


def _sibling_endpoint(endpoint: str, kind: str) -> str:
    parts = urlsplit(endpoint.strip())
    path = parts.path.rstrip("/")
    for suffix in ("/segment/sam2", "/segment/image"):
        if path.endswith(suffix):
            path = path[:-len(suffix)]
            break
    return urlunsplit((parts.scheme, parts.netloc, f"{path}/segment/{kind}", "", ""))


def resolve_segmentation_urls(
    sam2_url: str | None = None,
    segment_image_url: str | None = None,
) -> tuple[str, str]:
    base = os.getenv("SGLANG_URL", "").strip()
    sam = (sam2_url or "").strip() or os.getenv("SAM_SERVICE_URL", "").strip()
    text = (segment_image_url or "").strip() or os.getenv("SEGMENT_IMAGE_URL", "").strip()
    if not sam and (base or text):
        sam = _sibling_endpoint(base or text, "sam2")
    if not text and (base or is_sglang_sam2(sam)):
        text = _sibling_endpoint(base or sam, "image")
    for endpoint in (sam, text):
        if endpoint:
            parts = urlsplit(endpoint)
            if parts.scheme not in ("http", "https") or not parts.netloc:
                raise ValueError("分割服务地址必须为有效的 http:// 或 https:// URL")
    return sam, text


def segmentation_api_key(endpoint: str) -> str:
    if is_sglang_sam2(endpoint) or urlsplit(endpoint).path.rstrip("/").endswith("/segment/image"):
        return os.getenv("SGLANG_API_KEY", "").strip() or os.getenv("SAM_API_KEY", "").strip()
    return os.getenv("SAM_API_KEY", "").strip()


def _ring(raw: Any, image: ImageSource) -> list[tuple[float, float]]:
    if not isinstance(raw, list) or len(raw) < 3:
        raise ValueError("分割服务返回无效轮廓")
    ring = []
    for point in raw:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError("分割轮廓顶点必须为 [x, y]")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in point):
            raise ValueError("分割轮廓坐标必须为有限数值")
        x, y = point
        if not (0 <= x <= image.width and 0 <= y <= image.height):
            raise ValueError("分割轮廓坐标超出原图范围")
        ring.append((float(x), float(y)))
    if len(set(ring)) < 3:
        raise ValueError("分割轮廓至少需要三个不同的顶点")
    return ring


def _parse_mask(raw: Any, image: ImageSource, *, sam2: bool = False) -> SegmentationMask:
    if not isinstance(raw, dict):
        raise ValueError("分割实例格式无效")
    box = raw.get("bbox")
    if not isinstance(box, list) or len(box) != 4 or any(
        isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in box
    ):
        raise ValueError("分割 bbox 必须为有限像素坐标 [xmin, ymin, xmax, ymax]")
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height):
        raise ValueError("分割 bbox 超出原图范围或顺序无效")
    area = raw.get("mask_area")
    if isinstance(area, bool) or not isinstance(area, int) or not 0 <= area <= image.width * image.height:
        raise ValueError("分割 mask_area 无效")
    components = raw.get("polygons")
    if not isinstance(components, list):
        raise ValueError("分割服务缺少 polygons 数组")
    polygons, holes = [], []
    for component in components:
        if not isinstance(component, dict) or not isinstance(component.get("holes"), list):
            raise ValueError("分割 polygon 必须包含 exterior 和 holes")
        polygons.append(_ring(component.get("exterior"), image))
        holes.append([_ring(hole, image) for hole in component["holes"]])
    if (area > 0) != bool(polygons):
        raise ValueError("分割面积与轮廓不一致")
    score = raw.get("score") if sam2 else None
    if sam2 and (isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score)):
        raise ValueError("SAM2 返回无效的 mask 质量分数")
    return SegmentationMask(
        label=str(raw.get("label") or ""), bbox=box, polygons=polygons,
        polygon_holes=holes, mask_area=area, score=score,
    )


class _SglangClient:
    def __init__(self, endpoint: str, api_key: str = "", timeout: float | None = None):
        self.endpoint = endpoint.strip()
        parts = urlsplit(self.endpoint)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            raise ValueError("分割服务地址必须为有效的 HTTP(S) URL")
        self.api_key = api_key.strip()
        self.timeout = timeout if timeout is not None else float(os.getenv("SGLANG_TIMEOUT", "300"))

    async def _post(self, image: ImageSource, params: dict[str, Any]) -> dict[str, Any]:
        if image.width * image.height > 20_000_000:
            raise ValueError("分割接口图片不能超过 2000 万像素")
        try:
            encoded = image.data_url.split(",", 1)[1]
            size = len(base64.b64decode(encoded, validate=True))
        except (ValueError, IndexError) as exc:
            raise ValueError("分割图片必须为有效的 Base64 data URL") from exc
        if size > 20 * 1024 * 1024:
            raise ValueError("分割接口图片不能超过 20 MiB")
        headers = {"Content-Type": "application/json", "X-Request-Id": str(uuid.uuid4())}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {"image_base64": encoded, **params}
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            for attempt in range(3):
                response = await client.post(self.endpoint, json=payload, headers=headers)
                retry_after = response.headers.get("Retry-After")
                if response.status_code == 503 and retry_after is not None and attempt < 2:
                    try:
                        delay = float(retry_after)
                    except ValueError:
                        delay = -1
                    if math.isfinite(delay) and 0 <= delay <= 30:
                        await asyncio.sleep(delay)
                        continue
                break
        request_id = response.headers.get("X-Request-Id", headers["X-Request-Id"])
        try:
            body = response.json()
        except ValueError as exc:
            raise ValueError(f"分割服务返回非 JSON 响应 (HTTP {response.status_code}, request_id={request_id})") from exc
        if not isinstance(body, dict):
            raise ValueError(f"分割服务响应必须为 JSON 对象 (request_id={request_id})")
        if not response.is_success or type(body.get("code")) is not int or body["code"] != 0:
            message = str(body.get("msg") or "分割服务失败")[:400]
            raise ValueError(f"{message} (HTTP {response.status_code}, code={body.get('code')}, request_id={request_id})")
        data = body.get("data")
        if not isinstance(data, dict):
            raise ValueError("分割服务缺少 data 对象")
        if data.get("width") != image.width or data.get("height") != image.height:
            raise ValueError("分割结果尺寸与当前图像不一致，请检查 EXIF 方向或图像尺寸")
        if data.get("coordinate_system") != "pixel_xy" or data.get("bbox_format") != "xyxy":
            raise ValueError("分割服务坐标协议必须为 pixel_xy / xyxy")
        return data


class SglangSam2HttpAdapter(_SglangClient):
    supports_points = False

    async def segment(
        self, image: ImageSource, *, box: tuple[float, float, float, float] | None = None,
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


class ImageSegmentationHttpAdapter(_SglangClient):
    async def segment(
        self, image: ImageSource, *, text: str, mask_threshold: float = 0.5,
        polygon_epsilon: float = 1.0, max_new_tokens: int = 512,
    ) -> list[SegmentationMask]:
        text = text.strip()
        if not text or len(text) > 4096:
            raise ValueError("分割 text 必须为 1–4096 个字符")
        if not 0 < mask_threshold <= 1 or not 0 <= polygon_epsilon <= 10:
            raise ValueError("mask_threshold 或 polygon_epsilon 超出允许范围")
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or not 1 <= max_new_tokens <= 8192:
            raise ValueError("max_new_tokens 必须为 1–8192 的整数")
        data = await self._post(image, {
            "text": text, "mask_threshold": mask_threshold, "polygon_epsilon": polygon_epsilon,
            "max_new_tokens": max_new_tokens, "include_masks": False,
        })
        instances = data.get("instances")
        if not isinstance(instances, list):
            raise ValueError("文本分割响应缺少 instances 数组")
        return [_parse_mask(instance, image) for instance in instances]
