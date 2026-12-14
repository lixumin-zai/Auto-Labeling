"""Shared backend core utilities decoupled from task-specific engines."""
from __future__ import annotations

from .geometry import (
    bbox_area,
    bbox_intersection_area,
    bbox_of_polygon,
    point_in_polygon,
    polygon_area,
    polygon_contains_polygon,
    polygon_self_intersects,
)
from .image_io import ImageInput, ingest_image, probe_image_dimensions
from .rendering import LabelPlacer, draw_wrapped_footer, hex_to_rgb, load_font, open_pil_image, pil_to_data_url

__all__ = [
    "ImageInput",
    "LabelPlacer",
    "bbox_area",
    "bbox_intersection_area",
    "bbox_of_polygon",
    "draw_wrapped_footer",
    "hex_to_rgb",
    "ingest_image",
    "load_font",
    "open_pil_image",
    "pil_to_data_url",
    "point_in_polygon",
    "polygon_area",
    "polygon_contains_polygon",
    "polygon_self_intersects",
    "probe_image_dimensions",
]
