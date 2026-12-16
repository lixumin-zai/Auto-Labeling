"""Persistent async background job manager for Grounding and Question Detection tasks.

Jobs survive modal closes and route switches, persist status/events/results/costs in SQLite,
and allow live NDJSON event subscription as well as cancellation.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Literal

from pydantic import BaseModel, Field

from .storage import ProjectTask, open_database

JobTask = Literal["grounding", "question-det", "auto-eval"]
JobStatus = Literal["queued", "running", "completed", "failed", "cancelled"]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobSummary(BaseModel):
    id: str
    task: JobTask
    workspace_id: str | None = None
    title: str
    status: JobStatus
    progress: float = 0.0
    stage: str = ""
    cost_cny: float = 0.0
    error: str | None = None
    created_at: str
    updated_at: str
    finished_at: str | None = None


class JobDetail(JobSummary):
    config: dict[str, Any] = Field(default_factory=dict)
    events: list[dict[str, Any]] = Field(default_factory=list)
    result: dict[str, Any] | None = None


class JobManager:
    """In-process async background job coordinator backed by SQLite persistence."""

    def __init__(self) -> None:
        self._tasks: dict[str, asyncio.Task[Any]] = {}
        self._subscribers: dict[str, list[asyncio.Queue[dict[str, Any] | None]]] = {}

    def create_job(
        self,
        *,
        task: JobTask,
        title: str,
        workspace_id: str | None = None,
        config: dict[str, Any] | None = None,
    ) -> JobSummary:
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        now = _now_iso()
        with open_database() as db:
            db.execute(
                """
                INSERT INTO jobs (
                    id, task, workspace_id, title, status, progress, stage,
                    config_json, events_json, result_json, error, cost_cny,
                    created_at, updated_at, finished_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    task,
                    workspace_id,
                    title[:120],
                    "queued",
                    0.0,
                    "排队中",
                    json.dumps(config or {}, ensure_ascii=False),
                    "[]",
                    None,
                    None,
                    0.0,
                    now,
                    now,
                    None,
                ),
            )
        return JobSummary(
            id=job_id,
            task=task,
            workspace_id=workspace_id,
            title=title[:120],
            status="queued",
            progress=0.0,
            stage="排队中",
            cost_cny=0.0,
            created_at=now,
            updated_at=now,
        )

    def _broadcast(self, job_id: str, event: dict[str, Any] | None) -> None:
        for q in list(self._subscribers.get(job_id, [])):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                pass

    def _update_db(
        self,
        job_id: str,
        *,
        status: JobStatus | None = None,
        progress: float | None = None,
        stage: str | None = None,
        cost_cny: float | None = None,
        error: str | None = None,
        result: dict[str, Any] | None = None,
        append_event: dict[str, Any] | None = None,
        finished: bool = False,
    ) -> None:
        now = _now_iso()
        with open_database() as db:
            row = db.execute(
                "SELECT status, progress, stage, cost_cny, events_json, error, result_json, finished_at FROM jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
            if row is None:
                return
            events: list[dict[str, Any]] = json.loads(row["events_json"] or "[]")
            if append_event is not None:
                # Avoid storing huge base64 deltas/previews inside the event log column
                compact = {
                    k: v
                    for k, v in append_event.items()
                    if k not in ("result", "visual_preview")
                }
                if compact.get("type") != "assistant_delta":
                    events.append(compact)
                    if len(events) > 250:
                        events = events[-250:]
            db.execute(
                """
                UPDATE jobs
                SET status=?, progress=?, stage=?, cost_cny=?, events_json=?,
                    result_json=?, error=?, updated_at=?, finished_at=?
                WHERE id=?
                """,
                (
                    status if status is not None else row["status"],
                    float(progress) if progress is not None else row["progress"],
                    stage if stage is not None else row["stage"],
                    float(cost_cny) if cost_cny is not None else row["cost_cny"],
                    json.dumps(events, ensure_ascii=False),
                    json.dumps(result, ensure_ascii=False) if result is not None else row["result_json"],
                    error if error is not None else row["error"],
                    now,
                    now if finished else row["finished_at"],
                    job_id,
                ),
            )

    def start_job(
        self,
        job_id: str,
        runner: Callable[[Callable[[dict[str, Any]], Awaitable[None]]], Awaitable[dict[str, Any]]],
    ) -> None:
        async def _emit(evt: dict[str, Any]) -> None:
            etype = evt.get("type")
            progress: float | None = None
            stage: str | None = None
            cost: float | None = None
            if "cumulative_cost" in evt and isinstance(evt["cumulative_cost"], (int, float)):
                cost = float(evt["cumulative_cost"])
            if etype == "stage_start":
                stage = str(evt.get("label") or evt.get("stage") or "")
                stage_map = {"ingest": 0.1, "detect": 0.3, "repair": 0.65, "cross_page": 0.82, "finalize": 0.94}
                progress = stage_map.get(str(evt.get("stage") or ""), None)
            elif etype == "turn_start":
                turn = int(evt.get("turn") or 1)
                max_turns = max(1, int(evt.get("max_turns") or 12))
                stage = f"Turn {turn:02d}/{max_turns}"
                progress = min(0.92, turn / (max_turns + 1))
            elif etype == "batch_item_done":
                done = int(evt.get("completed") or 0)
                total = max(1, int(evt.get("total") or 1))
                stage = f"已完成 {done}/{total} 张"
                progress = min(0.95, done / total)
            elif etype == "page_detected":
                stage = f"已检测第 {int(evt.get('page_index') or 0) + 1} 页"
            elif etype == "page_verified":
                stage = f"已校验第 {int(evt.get('page_index') or 0) + 1} 页"

            self._update_db(
                job_id,
                progress=progress,
                stage=stage,
                cost_cny=cost,
                append_event=evt,
            )
            self._broadcast(job_id, evt)

        async def _worker() -> None:
            self._update_db(job_id, status="running", progress=0.05, stage="正在启动…")
            self._broadcast(job_id, {"type": "job_status", "job_id": job_id, "status": "running"})
            try:
                result = await runner(_emit)
                cost = 0.0
                if isinstance(result, dict):
                    c_obj = result.get("cost")
                    if isinstance(c_obj, dict) and isinstance(c_obj.get("total_cost"), (int, float)):
                        cost = float(c_obj["total_cost"])
                    elif isinstance(result.get("total_cost_cny"), (int, float)):
                        cost = float(result["total_cost_cny"])
                self._update_db(
                    job_id,
                    status="completed",
                    progress=1.0,
                    stage="已完成",
                    cost_cny=cost,
                    result=result,
                    finished=True,
                )
                self._broadcast(job_id, {"type": "job_completed", "job_id": job_id, "result": result})
            except asyncio.CancelledError:
                self._update_db(job_id, status="cancelled", stage="已取消", finished=True)
                self._broadcast(job_id, {"type": "job_cancelled", "job_id": job_id})
                raise
            except Exception as exc:
                msg = str(exc) or exc.__class__.__name__
                self._update_db(job_id, status="failed", stage="执行失败", error=msg, finished=True)
                self._broadcast(job_id, {"type": "error", "message": msg, "job_id": job_id})
            finally:
                self._broadcast(job_id, None)
                self._tasks.pop(job_id, None)

        self._tasks[job_id] = asyncio.create_task(_worker())

    def cancel_job(self, job_id: str) -> bool:
        task = self._tasks.get(job_id)
        if task is not None and not task.done():
            task.cancel()
            return True
        with open_database() as db:
            row = db.execute("SELECT status FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row and row["status"] in ("queued", "running"):
                now = _now_iso()
                db.execute(
                    "UPDATE jobs SET status='cancelled', stage='已取消', updated_at=?, finished_at=? WHERE id=?",
                    (now, now, job_id),
                )
                return True
        return False

    def subscribe(self, job_id: str) -> asyncio.Queue[dict[str, Any] | None]:
        q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(maxsize=512)
        self._subscribers.setdefault(job_id, []).append(q)
        return q

    def unsubscribe(self, job_id: str, q: asyncio.Queue[dict[str, Any] | None]) -> None:
        subs = self._subscribers.get(job_id)
        if subs and q in subs:
            subs.remove(q)

    def is_running(self, job_id: str) -> bool:
        t = self._tasks.get(job_id)
        return t is not None and not t.done()

    def list_jobs(self, *, task: JobTask | None = None, limit: int = 50) -> list[JobSummary]:
        with open_database() as db:
            if task:
                rows = db.execute(
                    """
                    SELECT id, task, workspace_id, title, status, progress, stage,
                           cost_cny, error, created_at, updated_at, finished_at
                    FROM jobs WHERE task = ? ORDER BY created_at DESC LIMIT ?
                    """,
                    (task, limit),
                ).fetchall()
            else:
                rows = db.execute(
                    """
                    SELECT id, task, workspace_id, title, status, progress, stage,
                           cost_cny, error, created_at, updated_at, finished_at
                    FROM jobs ORDER BY created_at DESC LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        summaries: list[JobSummary] = []
        for row in rows:
            status = row["status"]
            # Reconcile stale running jobs after server restart
            if status in ("queued", "running") and not self.is_running(row["id"]):
                status = "failed"
            summaries.append(
                JobSummary(
                    id=row["id"],
                    task=row["task"],
                    workspace_id=row["workspace_id"],
                    title=row["title"],
                    status=status,
                    progress=row["progress"],
                    stage=row["stage"],
                    cost_cny=row["cost_cny"],
                    error=row["error"] or ("服务重启导致任务中断" if status == "failed" and row["status"] in ("queued", "running") else None),
                    created_at=row["created_at"],
                    updated_at=row["updated_at"],
                    finished_at=row["finished_at"],
                )
            )
        return summaries

    def get_job(self, job_id: str) -> JobDetail | None:
        with open_database() as db:
            row = db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            return None
        status = row["status"]
        error = row["error"]
        if status in ("queued", "running") and not self.is_running(job_id):
            status = "failed"
            error = error or "服务重启导致任务中断"
        return JobDetail(
            id=row["id"],
            task=row["task"],
            workspace_id=row["workspace_id"],
            title=row["title"],
            status=status,
            progress=row["progress"],
            stage=row["stage"],
            cost_cny=row["cost_cny"],
            error=error,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            finished_at=row["finished_at"],
            config=json.loads(row["config_json"] or "{}"),
            events=json.loads(row["events_json"] or "[]"),
            result=json.loads(row["result_json"]) if row["result_json"] else None,
        )

    def delete_job(self, job_id: str) -> bool:
        self.cancel_job(job_id)
        with open_database() as db:
            cur = db.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
            return cur.rowcount > 0


job_manager = JobManager()
