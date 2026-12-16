"""Local-first storage layer with file-server-ready AssetStore abstraction and multi-workspace SQLite DB.

Designed for local single-user workflows today, while keeping image binary persistence behind
`AssetStore` so a future HTTP file server / S3 / OSS backend can be swapped in without touching
API routes or frontend code.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from .image_io import normalize_exif_orientation, probe_image_dimensions

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None  # type: ignore[assignment]

ProjectTask = Literal["grounding", "question-det"]

_MIME_TO_EXT = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
}
_DATA_URL_RE = re.compile(r"^data:(image/(?:png|jpeg|jpg|webp|gif));base64,(.*)$", re.DOTALL)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_db_path() -> Path:
    default = Path(__file__).resolve().parents[1] / "data" / "grounding.sqlite3"
    return Path(os.getenv("GROUNDING_DATABASE", str(default)))


def get_assets_root() -> Path:
    env_dir = os.getenv("GROUNDING_ASSETS_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return get_db_path().parent / "assets"


class AssetRecord(BaseModel):
    id: str
    sha256: str
    name: str
    mime: str
    width: int
    height: int
    size_bytes: int
    url: str
    thumb_url: str
    created_at: str


class WorkspaceSummary(BaseModel):
    id: str
    task: ProjectTask
    name: str
    item_count: int = 0
    done_count: int = 0
    annotation_count: int = 0
    relation_count: int = 0
    cover_url: str | None = None
    version: int = 1
    meta: dict[str, Any] = Field(default_factory=dict)
    created_at: str
    updated_at: str


class AssetStore(Protocol):
    """Pluggable binary asset storage backend (local disk now; future HTTP/S3 file server)."""

    def put_bytes(self, raw: bytes, *, mime: str, name: str) -> AssetRecord: ...

    def get_bytes(self, asset_id: str) -> tuple[bytes, str, str]: ...

    def get_thumbnail_bytes(self, asset_id: str, max_side: int = 320) -> tuple[bytes, str]: ...

    def delete(self, asset_id: str) -> bool: ...


@contextmanager
def open_database():
    path = get_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=15)
    db.row_factory = sqlite3.Row
    try:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS projects (
                id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS assets (
                id TEXT PRIMARY KEY,
                sha256 TEXT NOT NULL,
                name TEXT NOT NULL,
                mime TEXT NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                size_bytes INTEGER NOT NULL,
                rel_path TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        db.execute("CREATE INDEX IF NOT EXISTS idx_assets_sha256 ON assets(sha256)")
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS workspaces (
                id TEXT PRIMARY KEY,
                task TEXT NOT NULL,
                name TEXT NOT NULL,
                item_count INTEGER NOT NULL DEFAULT 0,
                done_count INTEGER NOT NULL DEFAULT 0,
                annotation_count INTEGER NOT NULL DEFAULT 0,
                relation_count INTEGER NOT NULL DEFAULT 0,
                cover_url TEXT,
                meta_json TEXT NOT NULL DEFAULT '{}',
                content_json TEXT NOT NULL,
                version INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        db.execute("CREATE INDEX IF NOT EXISTS idx_workspaces_task_updated ON workspaces(task, updated_at DESC)")
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                task TEXT NOT NULL,
                workspace_id TEXT,
                title TEXT NOT NULL,
                status TEXT NOT NULL,
                progress REAL NOT NULL DEFAULT 0.0,
                stage TEXT NOT NULL DEFAULT '',
                config_json TEXT NOT NULL DEFAULT '{}',
                events_json TEXT NOT NULL DEFAULT '[]',
                result_json TEXT,
                error TEXT,
                cost_cny REAL NOT NULL DEFAULT 0.0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                finished_at TEXT
            )
            """
        )
        db.execute("CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created_at DESC)")
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS eval_reports (
                id TEXT PRIMARY KEY,
                task TEXT NOT NULL,
                eval_mode TEXT NOT NULL,
                name TEXT NOT NULL,
                source_path TEXT NOT NULL,
                workspace_id TEXT,
                score REAL NOT NULL,
                grade TEXT NOT NULL,
                gate_decision TEXT NOT NULL,
                veto_triggered INTEGER NOT NULL DEFAULT 0,
                s0_count INTEGER NOT NULL DEFAULT 0,
                s1_count INTEGER NOT NULL DEFAULT 0,
                s2_count INTEGER NOT NULL DEFAULT 0,
                s3_count INTEGER NOT NULL DEFAULT 0,
                evidence_dir TEXT,
                report_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        db.execute("CREATE INDEX IF NOT EXISTS idx_eval_reports_created ON eval_reports(created_at DESC)")
        yield db
        db.commit()
    finally:
        db.close()


class LocalFileAssetStore:
    """Stores image binaries on local disk with SHA-256 deduplication and thumbnail caching."""

    def __init__(self, root: Path | None = None):
        self._explicit_root = root

    @property
    def root(self) -> Path:
        r = self._explicit_root or get_assets_root()
        r.mkdir(parents=True, exist_ok=True)
        return r

    def put_bytes(self, raw: bytes, *, mime: str, name: str) -> AssetRecord:
        norm_mime = "image/jpeg" if mime == "image/jpg" else (mime if mime in _MIME_TO_EXT else "image/jpeg")
        raw, norm_mime, _ = normalize_exif_orientation(raw, norm_mime)
        width, height = probe_image_dimensions(raw)
        if width * height > 48_000_000:
            raise ValueError("Image exceeds 48 megapixels")
        sha = hashlib.sha256(raw).hexdigest()
        now = _now_iso()

        with open_database() as db:
            existing = db.execute("SELECT * FROM assets WHERE sha256 = ? LIMIT 1", (sha,)).fetchone()
            if existing is not None:
                disk_path = self.root / existing["rel_path"]
                if disk_path.is_file():
                    aid = existing["id"]
                    return AssetRecord(
                        id=aid,
                        sha256=sha,
                        name=name or existing["name"],
                        mime=existing["mime"],
                        width=existing["width"],
                        height=existing["height"],
                        size_bytes=existing["size_bytes"],
                        url=f"/api/assets/{aid}",
                        thumb_url=f"/api/assets/{aid}/thumb",
                        created_at=existing["created_at"],
                    )
                # File missing on disk: rewrite
                disk_path.parent.mkdir(parents=True, exist_ok=True)
                disk_path.write_bytes(raw)
                aid = existing["id"]
                return AssetRecord(
                    id=aid,
                    sha256=sha,
                    name=name or existing["name"],
                    mime=norm_mime,
                    width=width,
                    height=height,
                    size_bytes=len(raw),
                    url=f"/api/assets/{aid}",
                    thumb_url=f"/api/assets/{aid}/thumb",
                    created_at=existing["created_at"],
                )

            aid = f"ast_{uuid.uuid4().hex[:16]}"
            ext = _MIME_TO_EXT.get(norm_mime, ".jpg")
            rel_path = f"{sha[:2]}/{aid}{ext}"
            full_path = self.root / rel_path
            full_path.parent.mkdir(parents=True, exist_ok=True)
            full_path.write_bytes(raw)
            db.execute(
                """
                INSERT INTO assets (id, sha256, name, mime, width, height, size_bytes, rel_path, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (aid, sha, name or f"{aid}{ext}", norm_mime, width, height, len(raw), rel_path, now),
            )
            return AssetRecord(
                id=aid,
                sha256=sha,
                name=name or f"{aid}{ext}",
                mime=norm_mime,
                width=width,
                height=height,
                size_bytes=len(raw),
                url=f"/api/assets/{aid}",
                thumb_url=f"/api/assets/{aid}/thumb",
                created_at=now,
            )

    def put_data_url(self, data_url: str, *, name: str) -> AssetRecord:
        m = _DATA_URL_RE.match(data_url.strip())
        if not m:
            raise ValueError("Invalid image data URL")
        mime = m.group(1)
        raw = base64.b64decode(m.group(2))
        return self.put_bytes(raw, mime=mime, name=name)

    def get_bytes(self, asset_id: str) -> tuple[bytes, str, str]:
        with open_database() as db:
            row = db.execute("SELECT name, mime, rel_path FROM assets WHERE id = ?", (asset_id,)).fetchone()
        if row is None:
            raise FileNotFoundError(f"Asset not found: {asset_id}")
        full_path = self.root / row["rel_path"]
        if not full_path.is_file():
            raise FileNotFoundError(f"Asset file missing on disk: {asset_id}")
        return full_path.read_bytes(), str(row["mime"]), str(row["name"])

    def get_thumbnail_bytes(self, asset_id: str, max_side: int = 320) -> tuple[bytes, str]:
        thumb_dir = self.root / "_thumbs"
        thumb_dir.mkdir(parents=True, exist_ok=True)
        thumb_path = thumb_dir / f"{asset_id}_{max_side}.jpg"
        if thumb_path.is_file():
            return thumb_path.read_bytes(), "image/jpeg"
        raw, mime, _ = self.get_bytes(asset_id)
        if Image is None:
            return raw, mime
        try:
            with Image.open(io.BytesIO(raw)) as im:
                im = im.convert("RGB")
                im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=82)
                thumb_bytes = buf.getvalue()
                thumb_path.write_bytes(thumb_bytes)
                return thumb_bytes, "image/jpeg"
        except Exception:
            return raw, mime

    def delete(self, asset_id: str) -> bool:
        with open_database() as db:
            row = db.execute("SELECT rel_path FROM assets WHERE id = ?", (asset_id,)).fetchone()
            if row is None:
                return False
            db.execute("DELETE FROM assets WHERE id = ?", (asset_id,))
        full_path = self.root / row["rel_path"]
        if full_path.is_file():
            full_path.unlink(missing_ok=True)
        return True


def get_asset_store() -> LocalFileAssetStore:
    """Factory returning configured AssetStore (currently LocalFileAssetStore; extensible)."""
    return LocalFileAssetStore()


def offload_project_images_to_assets(project_dict: dict[str, Any], store: LocalFileAssetStore | None = None) -> dict[str, Any]:
    """Replace inline base64 data URLs inside a project dict with `/api/assets/<id>` URLs."""
    asset_store = store or get_asset_store()
    images = project_dict.get("images")
    if not isinstance(images, list):
        return project_dict
    for img in images:
        if not isinstance(img, dict):
            continue
        src = str(img.get("src") or "")
        if src.startswith("data:image/"):
            rec = asset_store.put_data_url(src, name=str(img.get("name") or "image.jpg"))
            img["src"] = rec.url
            img["width"] = rec.width
            img["height"] = rec.height
    return project_dict


def compute_workspace_stats(task: ProjectTask, project_dict: dict[str, Any]) -> dict[str, Any]:
    images = project_dict.get("images") or []
    item_count = len(images)
    cover_url: str | None = None
    if images and isinstance(images[0], dict):
        src = str(images[0].get("src") or "")
        if src.startswith("/api/assets/"):
            cover_url = f"{src}/thumb"
        elif src.startswith("/images/"):
            cover_url = src

    if task == "question-det":
        qdoc = project_dict.get("questionDocument") or {}
        pages = qdoc.get("pages") or []
        done_count = sum(1 for p in pages if isinstance(p, dict) and p.get("review_status") == "done")
        annotation_count = sum(len(p.get("regions") or []) for p in pages if isinstance(p, dict))
        relation_count = len(qdoc.get("relations") or [])
        entity_count = len(qdoc.get("entities") or [])
        meta = {
            "entity_count": entity_count,
            "cross_page_count": sum(1 for e in (qdoc.get("entities") or []) if isinstance(e, dict) and e.get("is_cross_page")),
            "document_name": qdoc.get("document_name") or project_dict.get("name") or "",
        }
    else:
        done_count = sum(1 for im in images if isinstance(im, dict) and im.get("status") == "done")
        annotation_count = sum(len(im.get("expressions") or []) for im in images if isinstance(im, dict))
        element_count = sum(len(im.get("elements") or []) for im in images if isinstance(im, dict))
        relation_count = element_count
        meta = {"element_count": element_count}

    return {
        "item_count": item_count,
        "done_count": done_count,
        "annotation_count": annotation_count,
        "relation_count": relation_count,
        "cover_url": cover_url,
        "meta": meta,
    }


def list_workspaces(task: ProjectTask) -> list[WorkspaceSummary]:
    with open_database() as db:
        rows = db.execute(
            """
            SELECT id, task, name, item_count, done_count, annotation_count, relation_count,
                   cover_url, meta_json, version, created_at, updated_at
            FROM workspaces
            WHERE task = ?
            ORDER BY updated_at DESC
            """,
            (task,),
        ).fetchall()
    return [
        WorkspaceSummary(
            id=row["id"],
            task=row["task"],
            name=row["name"],
            item_count=row["item_count"],
            done_count=row["done_count"],
            annotation_count=row["annotation_count"],
            relation_count=row["relation_count"],
            cover_url=row["cover_url"],
            version=row["version"],
            meta=json.loads(row["meta_json"] or "{}"),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
        for row in rows
    ]


def get_workspace(workspace_id: str) -> dict[str, Any] | None:
    with open_database() as db:
        row = db.execute("SELECT * FROM workspaces WHERE id = ?", (workspace_id,)).fetchone()
    if row is None:
        return None
    return {
        "id": row["id"],
        "task": row["task"],
        "name": row["name"],
        "version": row["version"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "summary": WorkspaceSummary(
            id=row["id"],
            task=row["task"],
            name=row["name"],
            item_count=row["item_count"],
            done_count=row["done_count"],
            annotation_count=row["annotation_count"],
            relation_count=row["relation_count"],
            cover_url=row["cover_url"],
            version=row["version"],
            meta=json.loads(row["meta_json"] or "{}"),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        ).model_dump(),
        "project": json.loads(row["content_json"]),
    }


def save_workspace(
    *,
    task: ProjectTask,
    project_dict: dict[str, Any],
    workspace_id: str | None = None,
    offload_assets: bool = True,
) -> dict[str, Any]:
    data = json.loads(json.dumps(project_dict))
    data["task"] = task
    if offload_assets:
        offload_project_images_to_assets(data)
    stats = compute_workspace_stats(task, data)
    now = _now_iso()
    ws_id = workspace_id or f"ws_{task[:4]}_{uuid.uuid4().hex[:10]}"
    name = str(data.get("name") or ("新试卷套" if task == "question-det" else "未命名项目")).strip()[:60]
    data["name"] = name

    with open_database() as db:
        existing = db.execute("SELECT version, created_at FROM workspaces WHERE id = ?", (ws_id,)).fetchone()
        if existing is not None:
            new_ver = int(existing["version"]) + 1
            created_at = existing["created_at"]
            db.execute(
                """
                UPDATE workspaces
                SET name=?, item_count=?, done_count=?, annotation_count=?, relation_count=?,
                    cover_url=?, meta_json=?, content_json=?, version=?, updated_at=?
                WHERE id=?
                """,
                (
                    name,
                    stats["item_count"],
                    stats["done_count"],
                    stats["annotation_count"],
                    stats["relation_count"],
                    stats["cover_url"],
                    json.dumps(stats["meta"], ensure_ascii=False),
                    json.dumps(data, ensure_ascii=False),
                    new_ver,
                    now,
                    ws_id,
                ),
            )
        else:
            new_ver = 1
            created_at = now
            db.execute(
                """
                INSERT INTO workspaces (
                    id, task, name, item_count, done_count, annotation_count, relation_count,
                    cover_url, meta_json, content_json, version, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ws_id,
                    task,
                    name,
                    stats["item_count"],
                    stats["done_count"],
                    stats["annotation_count"],
                    stats["relation_count"],
                    stats["cover_url"],
                    json.dumps(stats["meta"], ensure_ascii=False),
                    json.dumps(data, ensure_ascii=False),
                    new_ver,
                    created_at,
                    now,
                ),
            )

    return {
        "id": ws_id,
        "task": task,
        "name": name,
        "version": new_ver,
        "created_at": created_at,
        "updated_at": now,
        "summary": WorkspaceSummary(
            id=ws_id,
            task=task,
            name=name,
            item_count=stats["item_count"],
            done_count=stats["done_count"],
            annotation_count=stats["annotation_count"],
            relation_count=stats["relation_count"],
            cover_url=stats["cover_url"],
            version=new_ver,
            meta=stats["meta"],
            created_at=created_at,
            updated_at=now,
        ).model_dump(),
        "project": data,
    }


def delete_workspace(workspace_id: str) -> bool:
    with open_database() as db:
        cur = db.execute("DELETE FROM workspaces WHERE id = ?", (workspace_id,))
        return cur.rowcount > 0


# ---------------------------------------------------------------------------
# Auto-Evaluation Reports Persistence (Isolated Read-Only Evaluation Store)
# ---------------------------------------------------------------------------


class EvalReportSummary(BaseModel):
    id: str
    task: ProjectTask
    eval_mode: str
    name: str
    source_path: str
    workspace_id: str | None = None
    score: float
    grade: str
    gate_decision: str
    veto_triggered: bool = False
    s0_count: int = 0
    s1_count: int = 0
    s2_count: int = 0
    s3_count: int = 0
    evidence_dir: str | None = None
    created_at: str


def save_eval_report(
    report_dict: dict[str, Any],
    *,
    workspace_id: str | None = None,
    evidence_dir: str | None = None,
) -> EvalReportSummary:
    eval_id = str(report_dict["eval_id"])
    task = str(report_dict["task"])
    eval_mode = str(report_dict.get("eval_mode") or "reference_free")
    tinfo = report_dict.get("target_info") or {}
    name = str(tinfo.get("name") or eval_id)
    source_path = str(tinfo.get("source_path") or "")
    overall = report_dict.get("overall") or {}
    score = float(overall.get("score") or 0.0)
    grade = str(overall.get("grade") or "C")
    gate = str(overall.get("gate_decision") or "REWORK")
    veto = 1 if overall.get("veto_triggered") else 0
    sevs = overall.get("severity_counts") or {}
    s0, s1, s2, s3 = int(sevs.get("S0", 0)), int(sevs.get("S1", 0)), int(sevs.get("S2", 0)), int(sevs.get("S3", 0))
    now = str(report_dict.get("evaluated_at") or _now_iso())

    with open_database() as db:
        db.execute(
            """
            INSERT OR REPLACE INTO eval_reports (
                id, task, eval_mode, name, source_path, workspace_id, score, grade,
                gate_decision, veto_triggered, s0_count, s1_count, s2_count, s3_count,
                evidence_dir, report_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                eval_id,
                task,
                eval_mode,
                name,
                source_path,
                workspace_id,
                score,
                grade,
                gate,
                veto,
                s0,
                s1,
                s2,
                s3,
                evidence_dir,
                json.dumps(report_dict, ensure_ascii=False),
                now,
            ),
        )
    return EvalReportSummary(
        id=eval_id,
        task=task,  # type: ignore[arg-type]
        eval_mode=eval_mode,
        name=name,
        source_path=source_path,
        workspace_id=workspace_id,
        score=score,
        grade=grade,
        gate_decision=gate,
        veto_triggered=bool(veto),
        s0_count=s0,
        s1_count=s1,
        s2_count=s2,
        s3_count=s3,
        evidence_dir=evidence_dir,
        created_at=now,
    )


def list_eval_reports(*, task: ProjectTask | None = None, limit: int = 100) -> list[EvalReportSummary]:
    with open_database() as db:
        if task:
            rows = db.execute(
                """
                SELECT id, task, eval_mode, name, source_path, workspace_id, score, grade,
                       gate_decision, veto_triggered, s0_count, s1_count, s2_count, s3_count,
                       evidence_dir, created_at
                FROM eval_reports WHERE task = ? ORDER BY created_at DESC LIMIT ?
                """,
                (task, limit),
            ).fetchall()
        else:
            rows = db.execute(
                """
                SELECT id, task, eval_mode, name, source_path, workspace_id, score, grade,
                       gate_decision, veto_triggered, s0_count, s1_count, s2_count, s3_count,
                       evidence_dir, created_at
                FROM eval_reports ORDER BY created_at DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
    return [
        EvalReportSummary(
            id=r["id"],
            task=r["task"],
            eval_mode=r["eval_mode"],
            name=r["name"],
            source_path=r["source_path"],
            workspace_id=r["workspace_id"],
            score=r["score"],
            grade=r["grade"],
            gate_decision=r["gate_decision"],
            veto_triggered=bool(r["veto_triggered"]),
            s0_count=r["s0_count"],
            s1_count=r["s1_count"],
            s2_count=r["s2_count"],
            s3_count=r["s3_count"],
            evidence_dir=r["evidence_dir"],
            created_at=r["created_at"],
        )
        for r in rows
    ]


def get_eval_report(eval_id: str) -> dict[str, Any] | None:
    with open_database() as db:
        row = db.execute("SELECT * FROM eval_reports WHERE id = ?", (eval_id,)).fetchone()
    if row is None:
        return None
    return {
        "summary": EvalReportSummary(
            id=row["id"],
            task=row["task"],
            eval_mode=row["eval_mode"],
            name=row["name"],
            source_path=row["source_path"],
            workspace_id=row["workspace_id"],
            score=row["score"],
            grade=row["grade"],
            gate_decision=row["gate_decision"],
            veto_triggered=bool(row["veto_triggered"]),
            s0_count=row["s0_count"],
            s1_count=row["s1_count"],
            s2_count=row["s2_count"],
            s3_count=row["s3_count"],
            evidence_dir=row["evidence_dir"],
            created_at=row["created_at"],
        ).model_dump(),
        "evidence_dir": row["evidence_dir"],
        "report": json.loads(row["report_json"]),
    }


def delete_eval_report(eval_id: str) -> bool:
    with open_database() as db:
        cur = db.execute("DELETE FROM eval_reports WHERE id = ?", (eval_id,))
        return cur.rowcount > 0
