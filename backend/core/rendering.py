"""Shared Pillow rendering utilities with collision-avoiding label placement."""
from __future__ import annotations

import base64
import io
import math
from typing import Any

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # pragma: no cover
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]
    ImageFont = None  # type: ignore[assignment]


_FONT_CANDIDATES = (
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)


def load_font(size: int) -> Any:
    if ImageFont is None:
        return None
    for path in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    if len(h) == 6:
        try:
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
        except ValueError:
            pass
    return (16, 185, 129)


def open_pil_image(image: Any) -> Any:
    if Image is None:
        return None
    data_url = getattr(image, "data_url", "")
    if not isinstance(data_url, str) or "," not in data_url:
        return None
    try:
        raw = base64.b64decode(data_url.split(",", 1)[1])
        return Image.open(io.BytesIO(raw)).convert("RGBA")
    except Exception:
        return None


def pil_to_data_url(im: Any, *, quality: int = 88) -> str:
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _rect_overlap_area(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0
    return (ix2 - ix1) * (iy2 - iy1)


class LabelPlacer:
    """2D greedy collision-avoiding pill label placer for clean, readable verification overlays."""

    def __init__(self, width: int, height: int, *, margin: int = 2, padding: int = 2):
        self.width = max(1, int(width))
        self.height = max(1, int(height))
        self.margin = margin
        self.padding = padding
        self.placed: list[tuple[int, int, int, int]] = []

    def measure_pill(self, draw: Any, text: str, font: Any, pad_x: int = 6, pad_y: int = 3) -> tuple[int, int]:
        try:
            tb = draw.textbbox((0, 0), text, font=font)
            tw, th = int(tb[2] - tb[0]), int(tb[3] - tb[1])
        except Exception:
            tw, th = len(text) * 8, 13
        return tw + pad_x * 2, th + pad_y * 2

    def place_and_draw(
        self,
        draw: Any,
        text: str,
        *,
        box: tuple[float, float, float, float],
        rgb: tuple[int, int, int],
        font: Any,
        prefer: str = "top_right",
        pad_x: int = 6,
        pad_y: int = 3,
        draw_leader: bool = True,
        alpha: int = 232,
    ) -> tuple[int, int, int, int]:
        """Place a pill label near `box` avoiding previously placed pills, drawing a leader if shifted."""
        pw, ph = self.measure_pill(draw, text, font, pad_x=pad_x, pad_y=pad_y)
        bx1, by1, bx2, by2 = box
        cx = (bx1 + bx2) * 0.5
        cy = (by1 + by2) * 0.5

        def clamp_rect(x: float, y: float) -> tuple[int, int, int, int]:
            rx1 = max(self.margin, min(self.width - pw - self.margin, int(round(x))))
            ry1 = max(self.margin, min(self.height - ph - self.margin, int(round(y))))
            return (rx1, ry1, rx1 + pw, ry1 + ph)

        # Ordered candidate positions around the target box
        base_candidates: list[tuple[float, float]] = []
        if prefer == "top_left":
            base_candidates.extend([
                (bx1, by1 - ph - 2),
                (bx1, by1 + 2),
                (bx2 - pw, by1 - ph - 2),
                (bx2 - pw, by1 + 2),
                (bx1, by2 + 2),
                (bx2 + 3, by1),
                (bx1 - pw - 3, by1),
            ])
        elif prefer == "bottom_left":
            base_candidates.extend([
                (bx1, by2 + 2),
                (bx1, by1 - ph - 2),
                (bx2 - pw, by2 + 2),
                (bx1, by1 + 2),
                (bx2 + 3, by1),
            ])
        else:  # top_right (default for exam question tags)
            base_candidates.extend([
                (bx2 - pw, by1 + 2),
                (bx2 - pw, by1 - ph - 2),
                (bx1, by1 + 2),
                (bx1, by1 - ph - 2),
                (bx2 - pw, by2 - ph - 2),
                (bx2 - pw, by2 + 2),
                (bx1, by2 + 2),
                (bx2 + 3, by1),
                (bx1 - pw - 3, by1),
            ])

        # Add vertical/horizontal step offsets around primary anchor if crowded
        anchor_x, anchor_y = base_candidates[0]
        step_y = ph + 3
        step_x = max(24, pw // 2)
        for ring in range(1, 5):
            base_candidates.extend([
                (anchor_x, anchor_y - ring * step_y),
                (anchor_x, anchor_y + ring * step_y),
                (anchor_x - ring * step_x, anchor_y),
                (anchor_x + ring * step_x, anchor_y),
                (anchor_x - ring * step_x, anchor_y - ring * step_y),
                (anchor_x + ring * step_x, anchor_y - ring * step_y),
                (anchor_x - ring * step_x, anchor_y + ring * step_y),
                (anchor_x + ring * step_x, anchor_y + ring * step_y),
            ])

        best_rect = clamp_rect(anchor_x, anchor_y)
        best_score = float("inf")
        seen: set[tuple[int, int, int, int]] = set()
        anchor_pt = (
            bx2 if prefer == "top_right" else bx1,
            by1,
        )

        for cand_x, cand_y in base_candidates:
            rect = clamp_rect(cand_x, cand_y)
            if rect in seen:
                continue
            seen.add(rect)
            padded = (
                rect[0] - self.padding,
                rect[1] - self.padding,
                rect[2] + self.padding,
                rect[3] + self.padding,
            )
            overlap = sum(_rect_overlap_area(padded, existing) for existing in self.placed)
            rcx = (rect[0] + rect[2]) * 0.5
            rcy = (rect[1] + rect[3]) * 0.5
            dist = math.hypot(rcx - anchor_pt[0], rcy - anchor_pt[1])
            # Heavily penalize overlap, break ties by proximity to anchor
            score = overlap * 1000.0 + dist
            if score < best_score:
                best_score = score
                best_rect = rect
                if overlap == 0 and dist <= max(pw, ph) * 1.4:
                    break

        self.placed.append(best_rect)

        # Draw subtle leader line if pill had to move far from the box
        rx1, ry1, rx2, ry2 = best_rect
        rcx, rcy = (rx1 + rx2) * 0.5, (ry1 + ry2) * 0.5
        nearest_x = max(bx1, min(bx2, rcx))
        nearest_y = max(by1, min(by2, rcy))
        shift_dist = math.hypot(rcx - nearest_x, rcy - nearest_y)
        if draw_leader and shift_dist > max(ph * 1.35, 22):
            draw.line([(rcx, rcy), (nearest_x, nearest_y)], fill=(rgb[0], rgb[1], rgb[2], 195), width=2)
            draw.ellipse((nearest_x - 3, nearest_y - 3, nearest_x + 3, nearest_y + 3), fill=(rgb[0], rgb[1], rgb[2], 235))

        try:
            draw.rounded_rectangle(best_rect, radius=4, fill=(rgb[0], rgb[1], rgb[2], alpha))
        except Exception:
            draw.rectangle(best_rect, fill=(rgb[0], rgb[1], rgb[2], alpha))

        # High-contrast text color based on luminance
        lum = (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]) / 255.0
        fg = (18, 22, 26, 255) if lum > 0.68 else (255, 255, 255, 255)
        draw.text((rx1 + pad_x, ry1 + pad_y - 1), text, fill=fg, font=font)
        return best_rect


def wrap_text_lines(draw: Any, text: str, font: Any, max_width: int) -> list[str]:
    """Wrap CJK/Latin mixed text into lines that fit inside `max_width` pixels."""
    if not text or max_width <= 40:
        return [text] if text else []
    lines: list[str] = []
    current = ""
    for ch in text:
        if ch == "\n":
            lines.append(current)
            current = ""
            continue
        candidate = current + ch
        try:
            tb = draw.textbbox((0, 0), candidate, font=font)
            w = tb[2] - tb[0]
        except Exception:
            w = len(candidate) * 10
        if w > max_width and current:
            lines.append(current)
            current = ch
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def draw_wrapped_footer(
    draw: Any,
    text: str,
    *,
    x: int,
    y: int,
    max_width: int,
    font: Any,
    fill: tuple[int, int, int] = (88, 102, 115),
    line_height: int = 18,
) -> int:
    """Draw wrapped footer text and return total height consumed."""
    lines = wrap_text_lines(draw, text, font, max_width)
    for idx, line in enumerate(lines):
        draw.text((x, y + idx * line_height), line, fill=fill, font=font)
    return max(line_height, len(lines) * line_height)
