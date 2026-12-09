#!/usr/bin/env python3
"""Persistent deterministic annotation tools driven by the current Codex agent.

Never constructs an external LLM. Only explicit run_sam2/run_segment_image calls
may contact configured auxiliary segmentation services.
"""
from __future__ import annotations
import argparse
import asyncio
import base64
import copy
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

PLUGIN_VERSION = "0.2.0"
QUERY_TYPES = {"point", "line", "basic_category", "text_ref", "state", "spatial", "ordinal", "part", "no_target"}
TOOLS = ("save_description", "plan_queries", "crop_zoom", "run_python", "run_sam2", "run_segment_image", "upsert_annotation", "render_and_verify", "confirm_visual_review", "finish")
ROOT_MARKERS = ("backend/harness.py", "backend/refdet.py", "backend/segmentation.py")

def resolve_path(raw):
    return Path(raw).expanduser().resolve()

def project_root(explicit):
    configured = explicit or os.environ.get("GROUNDING_STUDIO_ROOT")
    if configured:
        root = resolve_path(configured)
        if all((root / marker).is_file() for marker in ROOT_MARKERS):
            return root
        raise ValueError(f"Not a Grounding Studio checkout: {root}")
    for start in (Path.cwd(), Path(__file__).resolve().parent):
        for candidate in (start, *start.parents):
            if all((candidate / marker).is_file() for marker in ROOT_MARKERS):
                return candidate
    raise ValueError("Grounding Studio checkout not found; use --project-root or GROUNDING_STUDIO_ROOT")

def integer_range(low, high):
    def parse(value):
        try:
            number = int(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError("must be an integer") from exc
        if not low <= number <= high:
            raise argparse.ArgumentTypeError(f"must be in {low}..{high}")
        return number
    return parse

def query_types(value):
    keys = [key.strip() for key in value.split(",")]
    if not keys or set(keys) - QUERY_TYPES:
        raise argparse.ArgumentTypeError("Query types must be keys from " + ",".join(sorted(QUERY_TYPES)))
    return list(dict.fromkeys(keys))

def make_parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--project-root", default=argparse.SUPPRESS)
    common.add_argument("--python", default=argparse.SUPPRESS)
    parser = argparse.ArgumentParser(description=__doc__, parents=[common])
    subs = parser.add_subparsers(dest="command", required=True)
    subs.add_parser("check", parents=[common])
    init = subs.add_parser("init", parents=[common])
    init.add_argument("input")
    init.add_argument("--output-dir", required=True)
    init.add_argument("--query-types", type=query_types, default=sorted(QUERY_TYPES))
    init.add_argument("--max-queries", type=integer_range(1, 60), default=10)
    init.add_argument("--project-name", default="Codex 自动标注项目")
    tool = subs.add_parser("tool", parents=[common])
    tool.add_argument("session")
    tool.add_argument("--name", required=True, choices=TOOLS)
    group = tool.add_mutually_exclusive_group()
    group.add_argument("--args-file")
    group.add_argument("--args", help="Literal JSON object; prefer --args-file for code/multiline content")
    tool.add_argument("--sam2-url")
    tool.add_argument("--segment-image-url")
    review = subs.add_parser("review", parents=[common])
    review.add_argument("session")
    export = subs.add_parser("export", parents=[common])
    export.add_argument("session")
    export.add_argument("--output-dir")
    export.add_argument("--allow-partial", action="store_true")
    merge = subs.add_parser("merge", parents=[common])
    merge.add_argument("sessions", nargs="+")
    merge.add_argument("--output-dir", required=True)
    merge.add_argument("--project-name", default="Codex 批量标注项目")
    merge.add_argument("--allow-partial", action="store_true")
    return parser

def dependencies():
    return {name: importlib.util.find_spec(name) is not None for name in ("httpx", "pydantic", "PIL")}

def maybe_reexec(args, root, argv):
    if os.environ.get("GROUNDING_PLUGIN_REEXEC") == "1":
        return None
    explicit = getattr(args, "python", None)
    interpreter = None
    if explicit:
        candidate = Path(shutil.which(explicit) or explicit).expanduser().absolute()
        if not candidate.is_file():
            raise ValueError(f"Python interpreter not found: {explicit}")
        if str(candidate) != str(Path(sys.executable).absolute()):
            interpreter = candidate
    else:
        for relative in ("backend/.venv/bin/python", "backend/.venv/Scripts/python.exe"):
            candidate = root / relative
            if candidate.is_file() and str(candidate) != str(Path(sys.executable).absolute()):
                interpreter = candidate
                break
    if interpreter:
        return subprocess.run([str(interpreter), str(Path(__file__).resolve()), *argv], env={**os.environ, "GROUNDING_PLUGIN_REEXEC": "1", "PYTHONDONTWRITEBYTECODE": "1"}).returncode
    return None

def load_backend(root):
    if not all(dependencies().values()):
        raise ValueError("Missing local dependencies; install backend/requirements.txt or use --python")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root / "backend"))
    refdet = importlib.import_module("refdet")
    loader = refdet.load_dotenv_files
    # Suppress harness import-time provider configuration loading. Optional
    # segmentation commands explicitly load service settings when requested.
    refdet.load_dotenv_files = lambda: None
    try:
        backend = importlib.import_module("harness")
    finally:
        refdet.load_dotenv_files = loader
    backend.load_dotenv_files = loader
    class ExternalLLMDisabled:
        def __getattr__(self, name):
            raise RuntimeError("External LLM access is disabled; current Codex agent chooses every tool")
    class AgentToolRuntime(backend.AutoLabelHarness):
        def __init__(self):
            super().__init__(vlm=ExternalLLMDisabled())
        async def arun(self, *args, **kwargs):
            raise RuntimeError("External agent loops are disabled")
        @classmethod
        def from_env(cls, *args, **kwargs):
            raise RuntimeError("External LLM construction is disabled")
    return backend, AgentToolRuntime()

def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read JSON: {path}") from exc

def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=".session-", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        temporary.replace(path)
    finally:
        if temporary and temporary.exists():
            temporary.unlink()

def session_path(raw):
    path = resolve_path(raw)
    return path if path.suffix.lower() == ".json" else path / "session.json"

def load_session(path):
    value = read_json(path)
    if not isinstance(value, dict) or value.get("version") != 1 or value.get("primary_model") != "current_agent":
        raise ValueError("Expected a current-agent session.json created by init")
    if not isinstance(value.get("state"), dict) or not isinstance(value.get("config"), dict) or not isinstance(value.get("events"), list):
        raise ValueError("Malformed session: missing state/config/events")
    revision = value.get("content_revision")
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
        raise ValueError("Malformed session: invalid content_revision")
    return value

def encode_state(state):
    return {"image": state.image.model_dump(), "active_keys": sorted(state.active_keys),
            "description": state.description.model_dump() if state.description else None,
            "planned": {key: item.model_dump() for key, item in state.planned.items()},
            "grounded": {key: [target.model_dump() for target in targets] for key, targets in state.grounded.items()},
            "geometry_store": state.geometry_store, "geom_counter": state.geom_counter,
            "repair_count": state.repair_count, "visual_inspected": state.visual_inspected,
            "last_preview": state.last_preview, "finished": state.finished, "finish_summary": state.finish_summary}

def decode_state(data, backend):
    state = backend._AgentState(backend.ImageInput.model_validate(data["image"]), data["active_keys"])
    state.description = backend.ImageDescription.model_validate(data["description"]) if data.get("description") else None
    state.planned = {key: backend.PlannedQuery.model_validate(item) for key, item in data["planned"].items()}
    state.grounded = {key: [backend.GroundedTarget.model_validate(item) for item in targets] for key, targets in data["grounded"].items()}
    for name in ("geometry_store", "geom_counter", "repair_count", "visual_inspected", "last_preview", "finished", "finish_summary"):
        setattr(state, name, data[name])
    return state

def config(session, backend):
    return backend.HarnessConfig(query_types=session["config"]["query_types"], max_queries=session["config"]["max_queries"], enable_visual_inspect=True, drop_failed=False)

def invalidate(session, state):
    session["content_revision"] += 1
    session["preview_revision"] = None
    session["visual_ack"] = None
    session["latest_preview"] = None
    state.visual_inspected = False
    state.last_preview = None

def numeric(value, label, low=0, high=1000):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{label} must be a finite number in {low}..{high}")
    return value

def validate_coords(args):
    def point(value, label):
        if not isinstance(value, dict) or not {"x", "y"} <= value.keys():
            raise ValueError(f"{label} requires named {{x,y}} normalized coordinates")
        numeric(value["x"], label + ".x")
        numeric(value["y"], label + ".y")
    def walk(value, label):
        for key, item in value.items():
            if key == "bbox":
                if not isinstance(item, dict) or not {"xmin", "ymin", "xmax", "ymax"} <= item.keys():
                    raise ValueError(f"{label}.bbox requires named xmin,ymin,xmax,ymax")
                for field in ("xmin", "ymin", "xmax", "ymax"):
                    numeric(item[field], f"{label}.bbox.{field}")
                if item["xmin"] >= item["xmax"] or item["ymin"] >= item["ymax"]:
                    raise ValueError(f"{label}.bbox must satisfy xmin < xmax and ymin < ymax")
            elif key == "point":
                point(item, label + ".point")
            elif key in ("points", "polygon"):
                if not isinstance(item, list):
                    raise ValueError(f"{label}.{key} must be an array of named {{x,y}} points")
                for index, coordinate in enumerate(item):
                    point(coordinate, f"{label}.{key}[{index}]")
            elif isinstance(item, dict):
                walk(item, label + "." + key)
            elif isinstance(item, list):
                for index, entry in enumerate(item):
                    if isinstance(entry, dict):
                        walk(entry, f"{label}.{key}[{index}]")
    walk(args, "args")

def validate_args(name, args, state, cfg):
    if not isinstance(args, dict):
        raise ValueError("Tool arguments must be a JSON object")
    validate_coords(args)
    if name == "save_description":
        if not isinstance(args.get("summary"), str) or not args["summary"].strip():
            raise ValueError("save_description requires a nonempty summary")
        for field in ("key_objects", "text_labels", "spatial_relations"):
            if field in args and (not isinstance(args[field], list) or any(not isinstance(item, str) for item in args[field])):
                raise ValueError(field + " must be an array of strings")
    elif name == "plan_queries":
        entries = args.get("queries")
        if not isinstance(entries, list) or not entries:
            raise ValueError("plan_queries requires a nonempty queries array")
        ids = []
        for entry in entries:
            if not isinstance(entry, dict) or any(not isinstance(entry.get(field), str) or not entry[field].strip() for field in ("query_id", "query_type", "query")):
                raise ValueError("Each Query requires nonempty query_id, query_type and query")
            if entry["query_type"] not in state.active_keys:
                raise ValueError("Unsupported or disabled Query type: " + entry["query_type"])
            if entry["query_id"] != entry["query_id"].strip():
                raise ValueError("query_id must not contain leading or trailing whitespace")
            if len(entry["query"]) > 1000:
                raise ValueError("Query text must be at most 1000 characters")
            ids.append(entry["query_id"])
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate query_id within plan_queries")
        if len(set(state.planned) | set(ids)) > cfg.max_queries:
            raise ValueError("Query count exceeds max_queries")
    elif name == "upsert_annotation":
        query, targets = state.planned.get(args.get("query_id")), args.get("targets")
        if query is None:
            raise ValueError("Unknown query_id; first register it with plan_queries")
        if not isinstance(targets, list):
            raise ValueError("targets must be an array")
        if query.query_type == "no_target":
            if targets:
                raise ValueError("no_target must explicitly use targets=[]")
            return
        if not targets:
            raise ValueError("Non-rejection queries require at least one target")
        expected = "point" if query.query_type == "point" else "points" if query.query_type == "line" else "polygons"
        for target in targets:
            if not isinstance(target, dict):
                raise ValueError("Each target must be an object")
            ref = target.get("geometry_ref")
            if ref:
                geometry = state.geometry_store.get(ref)
                if geometry is None or expected not in geometry:
                    raise ValueError("Unknown or incompatible geometry_ref: " + str(ref))
            elif expected == "point" and "point" not in target:
                raise ValueError("point Query requires point or geometry_ref")
            elif expected == "points" and (not isinstance(target.get("points"), list) or len(target["points"]) < 2):
                raise ValueError("line Query requires at least two points or geometry_ref")
            elif expected == "polygons" and "bbox" not in target and (not isinstance(target.get("polygon"), list) or len(target["polygon"]) < 3):
                raise ValueError("Region Query requires bbox, polygon >=3 vertices or geometry_ref")
            if "line_kind" in target and target["line_kind"] not in ("segment", "line", "path"):
                raise ValueError("line_kind must be segment, line or path")
    elif name == "crop_zoom" and "bbox" not in args:
        raise ValueError("crop_zoom requires bbox")
    elif name == "run_python" and (not isinstance(args.get("code"), str) or not args["code"].strip()):
        raise ValueError("run_python requires nonempty code assigning result")
    elif name == "render_and_verify" and args.get("visual_inspect", True) is not True:
        raise ValueError("This workflow requires visual_inspect=true")
    elif name == "run_segment_image" and (not isinstance(args.get("text"), str) or not 1 <= len(args["text"].strip()) <= 4096):
        raise ValueError("run_segment_image requires text of 1..4096 characters")

def local_asset(folder, relative):
    if not relative:
        return None
    path = (folder / relative).resolve()
    if not path.is_relative_to(folder.resolve()):
        raise ValueError("Session visual must be inside its own directory")
    return path

def assess(session, state, runtime, cfg, folder):
    before = encode_state(state)["grounded"]
    _, report = runtime._verify_deterministic(state, cfg, apply_drop=False)
    changed = before != encode_state(state)["grounded"]
    missing = sorted(set(state.planned) - set(state.grounded))
    reasons = []
    if state.description is None or not state.description.summary.strip(): reasons.append("description_missing")
    if not state.planned: reasons.append("query_plan_missing")
    if missing: reasons.append("planned_queries_not_explicitly_annotated")
    if report.error_count or report.dropped_queries or not report.passed: reasons.append("verification_errors")
    if changed: reasons.append("verification_changed_geometry")
    revision = session["content_revision"]
    preview = local_asset(folder, session.get("latest_preview"))
    fresh = session.get("preview_revision") == revision and preview is not None and preview.is_file()
    if not fresh: reasons.append("fresh_preview_required")
    ack = session.get("visual_ack")
    acknowledged = bool(isinstance(ack, dict) and ack.get("preview_revision") == revision and isinstance(ack.get("summary"), str) and ack["summary"].strip() and fresh)
    if not acknowledged: reasons.append("visual_review_acknowledgement_required")
    if not state.finished: reasons.append("finish_required")
    complete = not reasons
    return {"primary_model": "current_agent", "external_llm_required": False, "classification": "complete" if complete else "needs_review",
            "complete": complete, "semantic_review_required": not complete, "finished": state.finished,
            "content_revision": revision, "preview_revision": session.get("preview_revision"), "visual_review_acknowledged": acknowledged,
            "missing_query_ids": missing, "planned_count": len(state.planned), "annotated_count": len(state.grounded),
            "verification": report.model_dump(), "reasons": reasons, "visual_path": str(preview) if preview else None}

async def initialize(args, backend):
    source, folder = resolve_path(args.input), resolve_path(args.output_dir)
    path = folder / "session.json"
    if not source.is_file(): raise ValueError("init requires a local image file")
    if path.exists(): raise ValueError(f"Session already exists: {path}; choose a new output directory")
    image = await backend.ingest_image(source)
    state = backend._AgentState(image, args.query_types)
    mime = image.data_url.split(";", 1)[0]
    suffix = {"data:image/png": ".png", "data:image/webp": ".webp", "data:image/gif": ".gif"}.get(mime, ".jpg")
    image_path, raw = folder / ("source" + suffix), image.decode_bytes()
    if raw is None: raise ValueError("Unable to decode ingested image")
    folder.mkdir(parents=True, exist_ok=True)
    image_path.write_bytes(raw)
    session = {"version": 1, "plugin_version": PLUGIN_VERSION, "primary_model": "current_agent", "project_name": args.project_name,
               "source_image": image_path.name, "source_sha256": hashlib.sha256(raw).hexdigest(),
               "config": {"query_types": args.query_types, "max_queries": args.max_queries}, "content_revision": 0,
               "preview_revision": None, "visual_ack": None, "latest_preview": None, "latest_verification": None,
               "state": encode_state(state), "events": []}
    atomic_json(path, session)
    return {"ok": True, "session": str(path), "source_image": str(image_path), "image": {"id": image.image_id, "name": image.name, "width": image.width, "height": image.height},
            "primary_model": "current_agent", "external_llm_required": False, "content_revision": 0}

async def execute_tool(args, path, session, backend, runtime):
    if session["state"].get("finished"): raise ValueError("Session is finished; only review/export/merge are allowed")
    name, original, visual_path, values = args.name, copy.deepcopy(session), None, {}
    state, cfg = decode_state(session["state"], backend), config(session, backend)
    try:
        if args.args_file: values = read_json(resolve_path(args.args_file))
        elif args.args:
            try: values = json.loads(args.args)
            except json.JSONDecodeError as exc: raise ValueError("--args must be JSON; prefer --args-file") from exc
        validate_args(name, values, state, cfg)
        if name == "confirm_visual_review":
            revision = values.get("preview_revision")
            if isinstance(revision, bool) or not isinstance(revision, int) or revision != session["content_revision"] or revision != session.get("preview_revision"):
                raise ValueError("preview_revision must exactly match the latest successful render and current content_revision")
            preview, summary = local_asset(path.parent, session.get("latest_preview")), values.get("summary")
            if preview is None or not preview.is_file(): raise ValueError("Rendered preview is missing; render again")
            if not isinstance(summary, str) or not summary.strip(): raise ValueError("Visual review requires a nonempty summary of observed checks")
            session["visual_ack"] = {"preview_revision": revision, "summary": summary.strip(), "actor": "current_agent"}
            state.visual_inspected = True
            result = {"ok": True, "summary": "Current agent recorded visual review acknowledgement", "preview_revision": revision}
        elif name == "finish":
            report = assess(session, state, runtime, cfg, path.parent)
            pending = [reason for reason in report["reasons"] if reason != "finish_required"]
            if "verification_changed_geometry" in pending:
                invalidate(session, state)
                session["latest_verification"] = report["verification"]
                result = {"ok": False, "error": "Verification changed geometry; render and inspect again", "reasons": pending}
            elif pending: raise ValueError("Cannot finish: " + ", ".join(pending))
            else: result, _ = await runtime._dispatch_tool(name, values, state, None, cfg, None)
        else:
            sam = text = None
            if name in ("run_sam2", "run_segment_image"):
                backend.load_dotenv_files()
                sam_url, text_url = backend.resolve_segmentation_urls(args.sam2_url, args.segment_image_url)
                if name == "run_sam2" and sam_url: sam = backend._make_sam2_adapter(sam_url, backend.segmentation_api_key(sam_url))
                if name == "run_segment_image" and text_url: text = backend.ImageSegmentationHttpAdapter(text_url, backend.segmentation_api_key(text_url))
            before_geometry = encode_state(state)["grounded"]
            before_plan = {key: item.model_dump() for key, item in state.planned.items()}
            result, visual = await runtime._dispatch_tool(name, values, state, sam, cfg, text)
            # The backend can accept a subset of targets and report the rejected
            # ones as warnings. A persistent agent action must be all-or-nothing.
            if name == "upsert_annotation" and result.get("warnings"):
                raise ValueError("No targets written; fix all target diagnostics: " + "; ".join(map(str, result["warnings"])))
            if result.get("ok", True) and name in ("save_description", "plan_queries", "upsert_annotation"):
                if name == "plan_queries":
                    for key, item in state.planned.items():
                        if key in before_plan and item.model_dump() != before_plan[key]: state.grounded.pop(key, None)
                invalidate(session, state)
            if name == "render_and_verify":
                if before_geometry != encode_state(state)["grounded"]: invalidate(session, state)
                session["visual_ack"], session["preview_revision"] = None, None
                session["latest_verification"] = runtime._verify_deterministic(state, cfg, apply_drop=False)[1].model_dump()
            if visual is not None:
                visuals = path.parent / "visuals"
                visuals.mkdir(exist_ok=True)
                kind = "preview" if name == "render_and_verify" else "crop"
                visual_path = visuals / f"{kind}-r{session['content_revision']}-e{len(session['events']) + 1}.jpg"
                visual_path.write_bytes(base64.b64decode(visual[1].split(",", 1)[1]))
                if name == "render_and_verify":
                    session["latest_preview"] = str(visual_path.relative_to(path.parent))
                    if result.get("ok", True): session["preview_revision"] = session["content_revision"]
            if not result.get("ok", True) and name != "render_and_verify":
                session, state = original, decode_state(original["state"], backend)
            if name == "plan_queries" and result.get("ok", True): result["planned_queries"] = [item.model_dump() for item in state.planned.values()]
    except Exception as exc:
        session, state = original, decode_state(original["state"], backend)
        result = {"ok": False, "error": str(exc)}
    session["state"] = encode_state(state)
    event = {"seq": len(session["events"]) + 1, "actor": "current_agent", "tool": name, "args": values,
             "ok": bool(result.get("ok", True)), "result": result, "content_revision": session["content_revision"],
             "preview_revision": session.get("preview_revision"), "timestamp": time.time()}
    if visual_path: event["visual_path"] = str(visual_path.relative_to(path.parent))
    session["events"].append(event)
    atomic_json(path, session)
    response = {"ok": event["ok"], "result": result, "session": str(path), "content_revision": session["content_revision"],
                "preview_revision": session.get("preview_revision"), "primary_model": "current_agent"}
    if visual_path: response["visual_path"] = str(visual_path)
    return response, 0 if event["ok"] else 2

def image_record(state, runtime, cfg):
    # Verification filters targets on temporary GroundedQuery wrappers. Export
    # those returned wrappers, rather than the unfiltered persistent state.
    verified, _ = runtime._verify_deterministic(state, cfg.model_copy(update={"drop_failed": True}), apply_drop=True)
    verified = [query for query in verified if query.query_id in state.grounded]
    elements, expressions = runtime._to_studio_payload(verified, cfg.color_offset)
    return {"id": state.image.image_id, "name": state.image.name, "src": state.image.data_url, "width": state.image.width, "height": state.image.height,
            "status": "annotating", "description": state.description.to_plain_text(state.image.name) if state.description else "", "elements": elements, "expressions": expressions}

def export_session(path, session, state, runtime, cfg, output, allow_partial):
    report = assess(session, state, runtime, cfg, path.parent)
    if not report["complete"] and not allow_partial:
        raise ValueError("Session incomplete; finish first or explicitly use --allow-partial: " + ", ".join(report["reasons"]))
    output.mkdir(parents=True, exist_ok=True)
    record = image_record(state, runtime, cfg)
    atomic_json(output / "project.json", {"version": 1, "name": session["project_name"], "images": [record]})
    (output / "description.txt").write_text(record["description"] + "\n", encoding="utf-8")
    atomic_json(output / "trace.json", {"plugin_version": PLUGIN_VERSION, "primary_model": "current_agent",
                "image": {key: value for key, value in session["state"]["image"].items() if key != "data_url"}, "review": report, "events": session["events"]})
    preview = local_asset(path.parent, session.get("latest_preview"))
    preview_current = bool(preview is not None and preview.is_file() and session.get("preview_revision") == session["content_revision"])
    target = output / "preview.jpg"
    if preview_current:
        if preview.resolve() != target.resolve(): shutil.copyfile(preview, target)
    elif target.is_file():
        # Reusing an output directory must not pair today's geometry with a
        # previous revision's overlay. Original visuals remain in tool history.
        target.unlink()
    return {"ok": True, "primary_model": "current_agent", "classification": report["classification"], "output_dir": str(output), "project_json": str(output / "project.json"), "preview_exported": preview_current, "review": report}

async def execute(args, root):
    if args.command == "check":
        deps, ready = dependencies(), all(dependencies().values())
        if ready:
            try: load_backend(root)
            except (ImportError, AttributeError): ready = False
        return {"ready": ready, "project_root": str(root), "dependencies": deps, "primary_model": "current_agent", "external_llm_required": False,
                "network_checked": False, "segmentation_dotenv_checked": False,
                "optional_segmentation_in_process_env": any(bool(os.environ.get(key, "").strip()) for key in ("SGLANG_URL", "SAM_SERVICE_URL", "SEGMENT_IMAGE_URL"))}, 0 if ready else 2
    backend, runtime = load_backend(root)
    if args.command == "init": return await initialize(args, backend), 0
    if args.command == "merge":
        images, reviews, seen = [], [], set()
        for raw in args.sessions:
            path = session_path(raw)
            session = load_session(path)
            state, cfg = decode_state(session["state"], backend), config(session, backend)
            report = assess(session, state, runtime, cfg, path.parent)
            if not report["complete"] and not args.allow_partial: raise ValueError(f"Incomplete session {path}; finish or use --allow-partial")
            if state.image.image_id in seen: raise ValueError("Duplicate image session in merge: " + str(path))
            seen.add(state.image.image_id)
            images.append(image_record(state, runtime, cfg))
            reviews.append({"session": str(path), **report})
        output = resolve_path(args.output_dir)
        atomic_json(output / "project.json", {"version": 1, "name": args.project_name, "images": images})
        atomic_json(output / "review.json", {"primary_model": "current_agent", "sessions": reviews})
        (output / "descriptions.txt").write_text("\n\n---\n\n".join(image["description"] for image in images) + "\n", encoding="utf-8")
        return {"ok": True, "project_json": str(output / "project.json"), "image_count": len(images), "primary_model": "current_agent"}, 0
    path = session_path(args.session)
    session = load_session(path)
    if args.command == "tool": return await execute_tool(args, path, session, backend, runtime)
    state, cfg = decode_state(session["state"], backend), config(session, backend)
    if args.command == "review":
        report = assess(session, state, runtime, cfg, path.parent)
        return {"session": str(path), **report}, 0 if report["complete"] else 2
    output = resolve_path(args.output_dir) if args.output_dir else path.parent
    return export_session(path, session, state, runtime, cfg, output, args.allow_partial), 0

def main(argv=None):
    actual = sys.argv[1:] if argv is None else argv
    args = make_parser().parse_args(actual)
    try:
        root = project_root(getattr(args, "project_root", None))
        status = maybe_reexec(args, root, actual)
        if status is not None: return status
        report, status = asyncio.run(execute(args, root))
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        return status
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc), "primary_model": "current_agent"}, ensure_ascii=False), file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())
