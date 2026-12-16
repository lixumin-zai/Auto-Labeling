"""Read-only access to the Feishu benchmark and explicit, repeatable Studio import."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from core.storage import get_eval_report, get_workspace, save_eval_report, save_workspace

router = APIRouter(prefix="/api/benchmarks/feishu", tags=["benchmarks"])
MODELS = ("codex", "doubao", "gemini")
Model = Literal["codex", "doubao", "gemini"]


def data_root() -> Path:
    return Path(os.getenv("FEISHU_BENCHMARK_DIR", str(Path(__file__).resolve().parents[1] / "feishu-test"))).resolve()


def read_json(path: Path) -> dict:
    if not path.is_file():
        raise HTTPException(404, "批测数据尚未接入，请先生成批测报告并运行导入脚本。")
    return json.loads(path.read_text())


def result_row(model: str, index: int) -> dict:
    catalog = read_json(data_root() / "reports/comparison.json")
    row = next((r for r in catalog["results"] if r["model"] == model and r["index"] == index), None)
    if row is None:
        raise HTTPException(404, "批测结果不存在")
    return row


def safe_file(relative: str) -> Path:
    root = data_root()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise HTTPException(404, "批测文件不存在")
    return path


@router.get("")
def get_benchmark():
    catalog = read_json(data_root() / "reports/comparison.json")
    mapping_file = data_root() / "reports/frontend_import.json"
    mapping = read_json(mapping_file) if mapping_file.exists() else {"results": []}
    links = {(r["model"], r["index"]): r for r in mapping["results"]}
    # Token call breakdowns and configuration are loaded from the execution trace on demand.
    for row in catalog["results"]:
        row.pop("usage_and_pricing", None)
        row.pop("config", None)
        row.update(links.get((row["model"], row["index"]), {}))
    return catalog


@router.get("/results/{model}/{index}")
def get_benchmark_result(model: Model, index: int):
    row = result_row(model, index)
    project = read_json(safe_file(row["project"]))
    # Serve the exact original through this scoped endpoint instead of shipping base64 three times.
    for image in project["images"]:
        image["src"] = f"/api/benchmarks/feishu/files/inputs/{index:02d}.png"
    trace = read_json(safe_file(row["trace"]))
    if model == "codex":
        session = read_json(safe_file(str(Path(row["project"]).parent / "session.json")))
        execution = [{"turn": e["seq"], "note": e["tool"], "ok": e.get("ok"),
                      "tools": [{"name": e["tool"], "args": e.get("args"), "result": e.get("result")}],
                      "timestamp": e.get("timestamp")} for e in session["events"]]
    else:
        execution = [{"turn": t["turn"], "note": t.get("assistant_note", ""),
                      "duration_ms": t.get("duration_ms"), "cost": t.get("turn_cost"),
                      "tools": t.get("tool_calls", [])} for t in trace["agent_turns"]]
    return {"project": project, "execution": execution, "usage": trace.get("cost"),
            "report": read_json(safe_file(str(Path(row["eval_session"]).parent / "report/eval_report.json")))}


@router.get("/files/{relative:path}")
def get_benchmark_file(relative: str):
    catalog = read_json(data_root() / "reports/comparison.json")
    allowed = {"reports/per_image.csv", "reports/comparison.json", "reports/README.md"}
    for row in catalog["results"]:
        allowed.update(row[key] for key in ["preview", "trace", "project", "annotations", "evidence", "report"])
        allowed.add(f"inputs/{row['index']:02d}.png")
    for model in MODELS:
        allowed.update(str(p.relative_to(data_root())) for p in (data_root() / model / "export").glob("*.zip"))
    if relative not in allowed:
        raise HTTPException(404, "批测文件不存在")
    path = safe_file(relative)
    # The original downloads retain .png names even when the actual bytes are JPEG.
    mime = "image/jpeg" if path.suffix == ".png" and path.read_bytes()[:3] == b"\xff\xd8\xff" else None
    return FileResponse(path, media_type=mime)


def import_benchmark() -> dict:
    """Create separate editable copies; reruns never overwrite an edited Studio workspace."""
    root = data_root()
    catalog = read_json(root / "reports/comparison.json")
    links = []
    for model in MODELS:
        workspace_id = f"ws_feishu_{model}"
        rows = [r for r in catalog["results"] if r["model"] == model]
        images = {r["index"]: read_json(safe_file(r["project"]))["images"][0] for r in rows}
        statuses = {images[r["index"]]["id"]: "done" if r["stop_reason"] in ("done", "finished") else "annotating" for r in rows}
        if get_workspace(workspace_id) is None:
            project = read_json(root / model / "export/project.json")
            project["name"] = f"飞书批测 · {next(s['label'] for s in catalog['summary'] if s['model'] == model)}"[:60]
            for image in project["images"]:
                image["status"] = statuses.get(image["id"], "pending")
                for element in image["elements"]:
                    element.setdefault("visible", True)
            save_workspace(task="grounding", project_dict=project, workspace_id=workspace_id)
        for row in rows:
            folder = safe_file(row["eval_session"]).parent
            report = copy.deepcopy(read_json(folder / "report/eval_report.json"))
            eval_id = f"feishu_{model}_{row['index']:02d}"
            if get_eval_report(eval_id) is None:
                report["eval_id"] = eval_id
                report["fix_plan"]["eval_id"] = eval_id
                report["target_info"]["name"] = f"飞书 · {model} · {row['index']:02d} · {row['subject']}"
                save_eval_report(report, workspace_id=workspace_id, evidence_dir=str(folder / "evidence"))
            image = images[row["index"]]
            links.append({"model": model, "index": row["index"], "workspace_id": workspace_id,
                          "image_id": image["id"], "eval_id": eval_id})
    receipt = {"workspace_count": len(MODELS), "report_count": len(links), "results": links}
    (root / "reports/frontend_import.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2))
    return receipt


if __name__ == "__main__":
    result = import_benchmark()
    print(json.dumps({k: v for k, v in result.items() if k != "results"}, ensure_ascii=False))
