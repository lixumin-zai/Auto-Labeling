"""Subprocess-isolated Vision Python sandbox with hard wall-clock timeout.

Protects the FastAPI server from infinite loops, runaway allocations, or blocking CPU work
when executing model-generated Python image/geometry inspection snippets.
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None  # type: ignore[assignment]

DEFAULT_SANDBOX_TIMEOUT_SEC = float(os.getenv("VISION_PYTHON_TIMEOUT_SEC", "15"))


def run_vision_python_in_subprocess(
    code: str,
    *,
    width: int,
    height: int,
    bbox: tuple[float, float, float, float] | None = None,
    pil_image: Any = None,
    annotations: dict[str, Any] | None = None,
    geometries: dict[str, Any] | None = None,
    require_geometry: bool = False,
    timeout_sec: float | None = None,
) -> dict[str, Any]:
    """Execute `harness.execute_vision_python` inside a short-lived isolated child process."""
    image_b64: str | None = None
    if pil_image is not None and Image is not None and isinstance(pil_image, Image.Image):
        buf = io.BytesIO()
        pil_image.save(buf, format="PNG")
        image_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    payload = {
        "code": code,
        "width": int(width),
        "height": int(height),
        "bbox": list(bbox) if bbox is not None else None,
        "image_b64": image_b64,
        "annotations": annotations or {},
        "geometries": geometries or {},
        "require_geometry": bool(require_geometry),
    }

    worker_script = str(Path(__file__).resolve())
    worker_cmd = [sys.executable, "-B", worker_script, "--worker"]

    effective_timeout = timeout_sec if timeout_sec is not None else DEFAULT_SANDBOX_TIMEOUT_SEC
    try:
        proc = subprocess.run(
            worker_cmd,
            input=json.dumps(payload, ensure_ascii=False),
            text=True,
            capture_output=True,
            timeout=effective_timeout,
            env={
                "PATH": os.environ.get("PATH", ""),
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONUTF8": "1",
            },
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"Python 视觉代码执行超时（超过 {effective_timeout:.1f}s），请简化循环或缩小处理区域") from exc

    stdout = (proc.stdout or "").strip()
    if not stdout:
        err = (proc.stderr or "").strip()[:300]
        raise ValueError(f"Python 沙箱子进程异常退出 (code={proc.returncode}): {err}")
    try:
        body = json.loads(stdout)
    except ValueError as exc:
        raise ValueError(f"Python 沙箱返回非 JSON 输出: {stdout[:200]}") from exc
    if not body.get("ok"):
        raise ValueError(str(body.get("error") or "Python 视觉代码执行失败"))
    data = body["data"]
    if isinstance(data, dict) and isinstance(data.get("visuals"), list):
        data["visuals"] = [
            (str(v[0]), str(v[1]))
            for v in data["visuals"]
            if isinstance(v, (list, tuple)) and len(v) == 2
        ]
    return data


def _worker_main() -> None:
    backend_dir = str(Path(__file__).resolve().parents[1])
    if backend_dir not in sys.path:
        sys.path.insert(0, backend_dir)
    from harness import execute_vision_python

    raw_in = sys.stdin.read()
    req = json.loads(raw_in) if raw_in.strip() else {}
    pil_im = None
    if req.get("image_b64") and Image is not None:
        pil_im = Image.open(io.BytesIO(base64.b64decode(req["image_b64"]))).convert("RGB")
    try:
        out = execute_vision_python(
            req["code"],
            width=req["width"],
            height=req["height"],
            bbox=tuple(req["bbox"]) if req.get("bbox") else None,
            pil_image=pil_im,
            annotations=req.get("annotations"),
            geometries=req.get("geometries"),
            require_geometry=req.get("require_geometry", False),
        )
        sys.stdout.write(json.dumps({"ok": True, "data": out}, ensure_ascii=False))
    except Exception as exc:
        sys.stdout.write(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))


async def arun_vision_python_isolated(
    code: str,
    *,
    width: int,
    height: int,
    bbox: tuple[float, float, float, float] | None = None,
    pil_image: Any = None,
    annotations: dict[str, Any] | None = None,
    geometries: dict[str, Any] | None = None,
    require_geometry: bool = False,
    timeout_sec: float | None = None,
) -> dict[str, Any]:
    """Non-blocking async wrapper running the isolated Python sandbox on a worker thread."""
    return await asyncio.to_thread(
        run_vision_python_in_subprocess,
        code,
        width=width,
        height=height,
        bbox=bbox,
        pil_image=pil_image,
        annotations=annotations,
        geometries=geometries,
        require_geometry=require_geometry,
        timeout_sec=timeout_sec,
    )


if __name__ == "__main__":
    if "--worker" in sys.argv:
        _worker_main()
