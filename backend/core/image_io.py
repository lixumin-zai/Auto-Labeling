"""Shared image ingestion and dimension probing (independent of grounding/question_det engines)."""
from __future__ import annotations

import base64
import io
import mimetypes
import struct
import uuid
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field

try:
    from PIL import Image, ImageOps
except ImportError:  # pragma: no cover
    Image = None  # type: ignore[assignment]
    ImageOps = None  # type: ignore[assignment]


def probe_image_dimensions(raw: bytes) -> tuple[int, int]:
    """Read (width, height) from PNG, JPEG, GIF, or WebP bytes without external dependencies."""
    if len(raw) >= 24 and raw[:8] == b"\x89PNG\r\n\x1a\n":
        w, h = struct.unpack(">II", raw[16:24])
        return int(w), int(h)
    if len(raw) >= 10 and raw[:6] in (b"GIF87a", b"GIF89a"):
        w, h = struct.unpack("<HH", raw[6:10])
        return int(w), int(h)
    if len(raw) >= 30 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        chunk = raw[12:16]
        if chunk == b"VP8X" and len(raw) >= 30:
            w = 1 + int.from_bytes(raw[24:27], "little")
            h = 1 + int.from_bytes(raw[27:30], "little")
            return w, h
        if chunk == b"VP8 " and len(raw) >= 30:
            w = struct.unpack("<H", raw[26:28])[0] & 0x3FFF
            h = struct.unpack("<H", raw[28:30])[0] & 0x3FFF
            return int(w), int(h)
        if chunk == b"VP8L" and len(raw) >= 25:
            bits = struct.unpack("<I", raw[21:25])[0]
            return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    if len(raw) >= 4 and raw[:2] == b"\xff\xd8":
        idx = 2
        while idx + 4 < len(raw):
            while idx < len(raw) and raw[idx] == 0xFF:
                idx += 1
            if idx >= len(raw):
                break
            marker = raw[idx]
            idx += 1
            if marker in (0xD8, 0xD9, 0x01) or 0xD0 <= marker <= 0xD7:
                continue
            if idx + 2 > len(raw):
                break
            seg_len = struct.unpack(">H", raw[idx : idx + 2])[0]
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                if idx + 7 <= len(raw):
                    h, w = struct.unpack(">HH", raw[idx + 3 : idx + 7])
                    return int(w), int(h)
            idx += seg_len
    if Image is not None:
        try:
            with Image.open(io.BytesIO(raw)) as im:
                return int(im.width), int(im.height)
        except Exception:
            pass
    raise ValueError("Unable to determine image dimensions; pass width and height explicitly")


def normalize_exif_orientation(raw: bytes, mime: str) -> tuple[bytes, str, bool]:
    """Apply EXIF rotation when Pillow is available so coordinates align with browser rendering."""
    if Image is None or ImageOps is None:
        return raw, mime, False
    try:
        with Image.open(io.BytesIO(raw)) as im:
            exif = im.getexif()
            orientation = exif.get(274, 1) if exif else 1
            if orientation not in range(2, 9):
                return raw, mime, False
            transposed = ImageOps.exif_transpose(im)
            if transposed.mode not in ("RGB", "RGBA", "L", "LA", "P", "1", "I", "I;16"):
                transposed = transposed.convert("RGB")
            buf = io.BytesIO()
            fmt = "PNG" if "png" in mime else "JPEG"
            if fmt == "JPEG":
                transposed.convert("RGB").save(buf, format="JPEG", quality=94)
                return buf.getvalue(), "image/jpeg", True
            transposed.save(buf, format="PNG")
            return buf.getvalue(), "image/png", True
    except Exception:
        return raw, mime, False


class ImageInput(BaseModel):
    image_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str = "image.jpg"
    data_url: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    source: str = ""

    def decode_bytes(self) -> bytes | None:
        if "," not in self.data_url:
            return None
        try:
            return base64.b64decode(self.data_url.split(",", 1)[1])
        except Exception:
            return None


async def ingest_image(
    image: str | Path,
    *,
    width: int | None = None,
    height: int | None = None,
    name: str | None = None,
    timeout: float = 30.0,
    asset_resolver: Any = None,
) -> ImageInput:
    """Ingest a local file path, asset URL (/api/assets/<id>), bundled sample, HTTP(S) URL, or base64 data URL."""
    raw_bytes: bytes | None = None
    mime = "image/jpeg"
    src_str = str(image)
    resolved_name = name or "image.jpg"

    if isinstance(image, Path) or (
        not src_str.startswith(("data:", "http://", "https://", "/api/assets/", "/images/"))
    ):
        path = Path(image)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        raw_bytes = path.read_bytes()
        guessed, _ = mimetypes.guess_type(path.name)
        mime = guessed or "image/jpeg"
        resolved_name = name or path.name
        data_url = f"data:{mime};base64,{base64.b64encode(raw_bytes).decode('ascii')}"
    elif src_str.startswith("/api/assets/"):
        asset_id = src_str.removeprefix("/api/assets/").split("?", 1)[0].split("/", 1)[0].strip()
        if asset_resolver is not None:
            raw_bytes, mime, asset_name = asset_resolver(asset_id)
        else:
            from .storage import get_asset_store

            raw_bytes, mime, asset_name = get_asset_store().get_bytes(asset_id)
        data_url = f"data:{mime};base64,{base64.b64encode(raw_bytes).decode('ascii')}"
        resolved_name = name or asset_name or f"{asset_id}.jpg"
    elif src_str.startswith("/images/"):
        repo_root = Path(__file__).resolve().parents[2]
        sample_path = repo_root / "frontend" / "public" / src_str.lstrip("/")
        if not sample_path.is_file():
            raise ValueError(f"Bundled sample image not found: {src_str}")
        raw_bytes = sample_path.read_bytes()
        guessed, _ = mimetypes.guess_type(sample_path.name)
        mime = guessed or "image/jpeg"
        data_url = f"data:{mime};base64,{base64.b64encode(raw_bytes).decode('ascii')}"
        resolved_name = name or sample_path.name
    elif src_str.startswith(("http://", "https://")):
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            resp = await client.get(src_str)
            resp.raise_for_status()
            raw_bytes = resp.content
            mime = (resp.headers.get("content-type") or "image/jpeg").split(";")[0].strip()
        data_url = f"data:{mime};base64,{base64.b64encode(raw_bytes).decode('ascii')}"
        resolved_name = name or Path(src_str.split("?")[0]).name or "remote_image.jpg"
    elif src_str.startswith("data:image/"):
        data_url = src_str
        header, _, b64 = src_str.partition(",")
        mime = header.removeprefix("data:").split(";", 1)[0] or "image/png"
        if b64:
            try:
                raw_bytes = base64.b64decode(b64)
            except Exception:
                raw_bytes = None
    else:
        raise ValueError("Unsupported image source: provide a file path, /api/assets/ URL, HTTP(S) URL, or data:image/... URL")

    if raw_bytes is not None:
        raw_bytes, norm_mime, rotated = normalize_exif_orientation(raw_bytes, mime)
        if rotated:
            data_url = f"data:{norm_mime};base64,{base64.b64encode(raw_bytes).decode('ascii')}"
            width, height = probe_image_dimensions(raw_bytes)

    if width is None or height is None:
        if raw_bytes is None:
            raise ValueError("width and height are required when image bytes cannot be decoded")
        probed_w, probed_h = probe_image_dimensions(raw_bytes)
        width = width or probed_w
        height = height or probed_h

    if int(width) * int(height) > 48_000_000:
        raise ValueError("Image exceeds 48 megapixels limit")

    return ImageInput(
        name=resolved_name,
        data_url=data_url,
        width=int(width),
        height=int(height),
        source=src_str if not src_str.startswith("data:") else "data_url",
    )
