"""External text-prompted image segmentation service client (/segment/image)."""
from __future__ import annotations

from typing import Any

from .base import (
    ImageSource,
    SegmentationMask,
    _SglangClient,
    _parse_mask,
    redact_url,
    resolve_segmentation_urls,
    segmentation_api_key,
)


class ImageSegmentationHttpAdapter(_SglangClient):
    """Client for external text-guided segmentation service (e.g. http://10.195.0.3:45678/segment/image)."""

    async def segment(
        self,
        image: ImageSource,
        *,
        text: str,
        mask_threshold: float = 0.5,
        polygon_epsilon: float = 1.0,
        max_new_tokens: int = 512,
    ) -> list[SegmentationMask]:
        text = text.strip()
        if not text or len(text) > 4096:
            raise ValueError("分割 text 必须为 1–4096 个字符")
        if not 0 < mask_threshold <= 1 or not 0 <= polygon_epsilon <= 10:
            raise ValueError("mask_threshold 或 polygon_epsilon 超出允许范围")
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or not 1 <= max_new_tokens <= 8192:
            raise ValueError("max_new_tokens 必须为 1–8192 的整数")
        data = await self._post(
            image,
            {
                "text": text,
                "mask_threshold": mask_threshold,
                "polygon_epsilon": polygon_epsilon,
                "max_new_tokens": max_new_tokens,
                "include_masks": False,
            },
        )
        instances = data.get("instances")
        if not isinstance(instances, list):
            raise ValueError("文本分割响应缺少 instances 数组")
        return [_parse_mask(instance, image) for instance in instances]


def get_text_segmentation_status(service_url: str | None = None) -> dict[str, Any]:
    try:
        _, endpoint = resolve_segmentation_urls(None, service_url)
    except ValueError as exc:
        return {"configured": False, "endpoint": None, "api_key_set": False, "error": str(exc)}
    api_key = segmentation_api_key(endpoint) if endpoint else ""
    return {
        "configured": bool(endpoint),
        "endpoint": redact_url(endpoint) if endpoint else None,
        "api_key_set": bool(api_key),
        "error": None,
    }


async def run_text_segmentation(
    image: ImageSource,
    *,
    text: str,
    mask_threshold: float = 0.5,
    polygon_epsilon: float = 1.0,
    max_new_tokens: int = 512,
    service_url: str | None = None,
    api_key: str | None = None,
) -> list[SegmentationMask]:
    """Resolve endpoint from env/args and call the external /segment/image service."""
    _, endpoint = resolve_segmentation_urls(None, service_url)
    if not endpoint:
        raise LookupError("尚未配置文本分割服务。请配置 SGLANG_URL 或 SEGMENT_IMAGE_URL。")
    resolved_key = api_key if api_key is not None else segmentation_api_key(endpoint)
    adapter = ImageSegmentationHttpAdapter(endpoint, resolved_key)
    return await adapter.segment(
        image,
        text=text,
        mask_threshold=mask_threshold,
        polygon_epsilon=polygon_epsilon,
        max_new_tokens=max_new_tokens,
    )
