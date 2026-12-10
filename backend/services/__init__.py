"""Unified external service clients (Text Segmentation, SAM/SAM2, One-Shot Doubao Grounding)."""
from __future__ import annotations

from typing import Any

from .base import (
    ImageSource,
    SegmentationMask,
    _SglangClient,
    _parse_mask,
    _ring,
    _sibling_endpoint,
    is_sglang_sam2,
    redact_url,
    resolve_segmentation_urls,
    segmentation_api_key,
)
from .doubao_grounding import (
    DEFAULT_DOUBAO_MODEL,
    DOUBAO_GROUNDING_SYSTEM_PROMPT,
    DoubaoDetection,
    DoubaoGroundingResult,
    DoubaoGroundingService,
    build_user_prompt,
    get_doubao_grounding_status,
    parse_doubao_grounding_lines,
    render_detections_preview,
    resolve_doubao_config,
)
from .sam import (
    Sam2HttpAdapter,
    SglangSam2HttpAdapter,
    get_sam_status,
    make_sam2_adapter,
)
from .segment_image import (
    ImageSegmentationHttpAdapter,
    get_text_segmentation_status,
    run_text_segmentation,
)


def get_external_services_status() -> dict[str, Any]:
    """Return sanitized configuration status for all external services exposed by FastAPI."""
    return {
        "segment_image": get_text_segmentation_status(),
        "sam": get_sam_status(),
        "doubao_grounding": get_doubao_grounding_status(),
    }


__all__ = [
    "DEFAULT_DOUBAO_MODEL",
    "DOUBAO_GROUNDING_SYSTEM_PROMPT",
    "DoubaoDetection",
    "DoubaoGroundingResult",
    "DoubaoGroundingService",
    "ImageSegmentationHttpAdapter",
    "ImageSource",
    "Sam2HttpAdapter",
    "SegmentationMask",
    "SglangSam2HttpAdapter",
    "_SglangClient",
    "_parse_mask",
    "_ring",
    "_sibling_endpoint",
    "build_user_prompt",
    "get_doubao_grounding_status",
    "get_external_services_status",
    "get_sam_status",
    "get_text_segmentation_status",
    "is_sglang_sam2",
    "make_sam2_adapter",
    "parse_doubao_grounding_lines",
    "redact_url",
    "render_detections_preview",
    "resolve_doubao_config",
    "resolve_segmentation_urls",
    "run_text_segmentation",
    "segmentation_api_key",
]
