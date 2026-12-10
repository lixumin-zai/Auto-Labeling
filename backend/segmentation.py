"""Backward-compatible re-export shim for external segmentation clients (now under backend/services/)."""
from __future__ import annotations

import asyncio  # noqa: F401 - preserved for monkeypatch targets in legacy tests
import httpx  # noqa: F401 - preserved for monkeypatch targets in legacy tests

from services.base import (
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
from services.sam import Sam2HttpAdapter, SglangSam2HttpAdapter, make_sam2_adapter
from services.segment_image import ImageSegmentationHttpAdapter, run_text_segmentation

__all__ = [
    "ImageSegmentationHttpAdapter",
    "ImageSource",
    "Sam2HttpAdapter",
    "SegmentationMask",
    "SglangSam2HttpAdapter",
    "_SglangClient",
    "_parse_mask",
    "_ring",
    "_sibling_endpoint",
    "asyncio",
    "httpx",
    "is_sglang_sam2",
    "make_sam2_adapter",
    "redact_url",
    "resolve_segmentation_urls",
    "run_text_segmentation",
    "segmentation_api_key",
]
