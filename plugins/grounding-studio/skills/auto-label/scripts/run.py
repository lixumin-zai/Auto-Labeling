#!/usr/bin/env python3
"""Persistent deterministic annotation tools driven by the current Codex agent.

Never constructs an external LLM or SAM2 client. Only explicit run_segment_image calls
may contact the configured text-segmentation service (reading SEGMENT_IMAGE_URL / SGLANG_URL from local .env).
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
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any
from urllib.parse import urlsplit, urlunsplit

PLUGIN_VERSION = "0.7.0"
REQUIRED_BACKEND_HELPERS = ("execute_vision_python", "export_studio_dataset_bundle")
QUERY_TYPES = {"point", "line", "text", "basic_category", "text_ref", "state", "spatial", "ordinal", "part", "no_target"}
TOOLS = ("save_description", "plan_queries", "crop_zoom", "inspect_region", "extract_region", "refine_mask", "run_python", "run_segment_image", "run_doubao_grounding", "upsert_annotation", "render_and_verify", "confirm_visual_review", "finish")
ROOT_MARKERS = ("backend/harness.py", "backend/refdet.py", "backend/segmentation.py")
SEGMENTATION_ENV_KEYS = ("SEGMENT_IMAGE_URL", "SGLANG_URL", "SGLANG_API_KEY", "SGLANG_TIMEOUT", "GROUNDING_API_URL", "SERVER_PORT")


def _read_segmentation_dotenv(root: Path) -> tuple[dict[str, str], list[str]]:
    """Read ONLY text-segmentation env vars from local .env files (never LLM or SAM keys)."""
    values: dict[str, str] = {}
    loaded_files: list[str] = []
    for candidate in (root / "backend" / ".env", root / ".env"):
        if not candidate.is_file():
            continue
        found_any = False
        try:
            lines = candidate.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for raw_line in lines:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            if key not in SEGMENTATION_ENV_KEYS:
                continue
            cleaned = val.strip().strip("\"'")
            if key not in values and cleaned:
                values[key] = cleaned
                found_any = True
        if found_any:
            try:
                loaded_files.append(str(candidate.relative_to(root)))
            except ValueError:
                loaded_files.append(str(candidate))
    return values, loaded_files


def _redact_url_userinfo(endpoint: str) -> str:
    parts = urlsplit(endpoint)
    if "@" not in parts.netloc:
        return endpoint
    _, hostport = parts.netloc.rsplit("@", 1)
    return urlunsplit((parts.scheme, hostport, parts.path, parts.query, parts.fragment))


def resolve_text_segmentation_config(root: Path, explicit_url: str | None = None) -> dict[str, Any]:
    """Resolve text-segmentation endpoint/key/timeout from explicit flag > process env > local .env."""
    dotenv_vals, loaded_files = _read_segmentation_dotenv(root)

    def pick(key: str) -> str:
        proc = os.environ.get(key, "").strip()
        return proc if proc else dotenv_vals.get(key, "").strip()

    explicit = (explicit_url or "").strip()
    direct_url = pick("SEGMENT_IMAGE_URL")
    base_url = pick("SGLANG_URL")
    endpoint = ""
    if explicit:
        endpoint = explicit
    elif direct_url:
        endpoint = direct_url
    elif base_url:
        parts = urlsplit(base_url)
        path = parts.path.rstrip("/")
        for suffix in ("/segment/sam2", "/segment/image"):
            if path.endswith(suffix):
                path = path[: -len(suffix)]
                break
        endpoint = urlunsplit((parts.scheme, parts.netloc, f"{path}/segment/image", "", ""))

    if endpoint:
        parts = urlsplit(endpoint)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            raise ValueError("文本分割服务地址必须为有效的 http:// 或 https:// URL")

    api_key = pick("SGLANG_API_KEY")
    raw_timeout = pick("SGLANG_TIMEOUT")
    try:
        timeout = float(raw_timeout) if raw_timeout else 300.0
        if not math.isfinite(timeout) or timeout <= 0:
            timeout = 300.0
    except ValueError:
        timeout = 300.0

    return {
        "configured": bool(endpoint),
        "endpoint": endpoint,
        "display_endpoint": _redact_url_userinfo(endpoint) if endpoint else None,
        "api_key": api_key,
        "api_key_set": bool(api_key),
        "timeout": timeout,
        "dotenv_files": loaded_files,
    }


def resolve_fastapi_api_base(root: Path, explicit_api_url: str | None = None) -> str:
    """Resolve FastAPI base URL (explicit --api-url > GROUNDING_API_URL env/.env > http://127.0.0.1:<SERVER_PORT>/api)."""
    if explicit_api_url and explicit_api_url.strip():
        return explicit_api_url.strip()
    proc = os.environ.get("GROUNDING_API_URL", "").strip()
    if proc:
        return proc
    dotenv_vals, _ = _read_segmentation_dotenv(root)
    if dotenv_vals.get("GROUNDING_API_URL"):
        return dotenv_vals["GROUNDING_API_URL"]
    port = os.environ.get("SERVER_PORT", "").strip() or dotenv_vals.get("SERVER_PORT", "").strip() or "8174"
    return f"http://127.0.0.1:{port}/api"


def platform_service_url(raw: str, service_name: str) -> str:
    """Resolve <origin|/api> to <origin|/prefix>/api/services/<service_name>."""
    project_endpoint = platform_project_url(raw)
    base_api = project_endpoint.removesuffix("/projects/grounding")
    return f"{base_api}/services/{service_name.lstrip('/')}"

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
    init.add_argument("--max-queries", type=integer_range(1, 80), default=36)
    init.add_argument("--project-name", default="Codex 自动标注项目")
    tool = subs.add_parser("tool", parents=[common])
    tool.add_argument("session")
    tool.add_argument("--name", required=True, choices=TOOLS)
    group = tool.add_mutually_exclusive_group()
    group.add_argument("--args-file")
    group.add_argument("--args", help="Literal JSON object; prefer --args-file for code/multiline content")
    tool.add_argument("--segment-image-url", help="Override text-segmentation /segment/image endpoint (defaults to local .env SEGMENT_IMAGE_URL / SGLANG_URL)")
    tool.add_argument("--api-url", default=None, help="Main FastAPI API base URL for /api/services/* (default: GROUNDING_API_URL or http://127.0.0.1:8174/api)")
    tool.add_argument("--via-api", action="store_true", help="Route run_segment_image through main FastAPI POST /api/services/segment-image")
    review = subs.add_parser("review", parents=[common])
    review.add_argument("session")
    export = subs.add_parser("export", parents=[common])
    export.add_argument("session")
    export.add_argument("--output-dir")
    export.add_argument("--allow-partial", action="store_true")
    export.add_argument("--status", choices=("annotating", "done"), default="annotating")
    export.add_argument("--no-masks", action="store_true", help="Skip binary PNG masks/")
    export.add_argument("--no-zip", action="store_true", help="Skip platform uploadable *-refseg.zip")
    merge = subs.add_parser("merge", parents=[common])
    merge.add_argument("sessions", nargs="+")
    merge.add_argument("--output-dir", required=True)
    merge.add_argument("--project-name", default="Codex 批量标注项目")
    merge.add_argument("--allow-partial", action="store_true")
    merge.add_argument("--status", choices=("annotating", "done"), default="annotating")
    merge.add_argument("--no-masks", action="store_true", help="Skip binary PNG masks/")
    merge.add_argument("--no-zip", action="store_true", help="Skip platform uploadable *-refseg.zip")
    upload = subs.add_parser("upload", parents=[common])
    upload.add_argument("source", help="Exported project.json, exported directory, or session directory/session.json")
    upload.add_argument("--api-url", default="http://127.0.0.1:8174/api", help="Grounding Studio backend API base URL")
    upload.add_argument("--merge-remote", action="store_true", help="Merge images into existing remote platform project instead of replacing")
    upload.add_argument("--status", choices=("annotating", "done"), default=None,
                        help="Override incoming image status; default preserves projects and uses annotating for sessions")
    upload.add_argument("--allow-partial", action="store_true")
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

def missing_backend_helpers(backend):
    missing = [name for name in REQUIRED_BACKEND_HELPERS if not callable(getattr(backend, name, None))]
    # v0.3 also exposes the vision/export helpers but silently ignores fanout.
    # Inspect the local tool schema without invoking its dispatcher or services.
    try:
        definitions = backend._build_agent_tools(sam2_available=False, enable_code_exec=True, enable_crop_zoom=True)
        annotation = next(item["function"] for item in definitions if item.get("function", {}).get("name") == "upsert_annotation")
        fanout = annotation["parameters"]["properties"]["also_query_ids"]
        supported = fanout.get("type") == "array" and fanout.get("items", {}).get("type") == "string"
    except (AttributeError, KeyError, TypeError, StopIteration):
        supported = False
    if not supported:
        missing.append("upsert_annotation.also_query_ids")
    spec_map = getattr(backend, "QUERY_SPEC_BY_KEY", None)
    if not isinstance(spec_map, dict) or "text" not in spec_map:
        missing.append("query_type.text")
    return missing

def load_backend(root, require_current=True):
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
    missing = missing_backend_helpers(backend)
    if require_current and missing:
        raise ValueError(f"Backend incompatible with plugin {PLUGIN_VERSION}: missing {', '.join(missing)}; update the checkout or select a current --project-root")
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
        for field in ("key_objects", "fine_grained_parts", "text_labels", "spatial_relations"):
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
        qid = args.get("query_id")
        if not isinstance(qid, str) or not qid or qid != qid.strip():
            raise ValueError("query_id must be a nonempty string without surrounding whitespace")
        query, targets = state.planned.get(qid), args.get("targets")
        top_reuse = args.get("reuse_query_id")
        if query is None:
            raise ValueError("Unknown query_id; first register it with plan_queries")
        expected_geom = "none" if query.query_type == "no_target" else ("point" if query.query_type == "point" else "line" if query.query_type == "line" else "region")
        raw_also = args.get("also_query_ids")
        if "also_query_ids" in args:
            if not isinstance(raw_also, list) or any(not isinstance(item, str) or not item.strip() for item in raw_also):
                raise ValueError("also_query_ids must be an array of planned query_id strings")
            canonical = []
            for eqid in raw_also:
                if eqid != eqid.strip():
                    raise ValueError("also_query_ids must not contain leading or trailing whitespace")
                if eqid == qid or eqid in canonical:
                    continue
                eq = state.planned.get(eqid)
                if eq is None:
                    raise ValueError("Unknown query_id in also_query_ids: " + eqid)
                eq_geom = "none" if eq.query_type == "no_target" else ("point" if eq.query_type == "point" else "line" if eq.query_type == "line" else "region")
                if eq_geom != expected_geom:
                    raise ValueError("Incompatible geometry type in also_query_ids: " + eqid)
                canonical.append(eqid)
            args["also_query_ids"] = canonical
        if query.query_type == "no_target":
            if targets is not None and (not isinstance(targets, list) or targets):
                raise ValueError("no_target must explicitly use targets=[]")
            if targets is None:
                raise ValueError("no_target must explicitly use targets=[]")
            return
        if top_reuse is not None and targets is None:
            targets = [{"reuse_query_id": top_reuse, **({"target_index": args["target_index"]} if "target_index" in args else {})}]
        if not isinstance(targets, list):
            raise ValueError("targets must be an array (or provide reuse_query_id)")
        if not targets:
            raise ValueError("Non-rejection queries require at least one target")
        expected = "point" if query.query_type == "point" else "points" if query.query_type == "line" else "polygons"
        for target in targets:
            if not isinstance(target, dict):
                raise ValueError("Each target must be an object")
            reuse_qid = target.get("reuse_query_id")
            if reuse_qid:
                src_targets = state.grounded.get(str(reuse_qid).strip())
                if not src_targets:
                    raise ValueError("reuse_query_id not yet annotated or empty: " + str(reuse_qid))
                if "target_index" in target and target["target_index"] is not None:
                    t_idx = target["target_index"]
                    if isinstance(t_idx, bool) or not isinstance(t_idx, int) or not 0 <= t_idx < len(src_targets):
                        raise ValueError("target_index out of range for " + str(reuse_qid))
                    if src_targets[t_idx].geometry != expected_geom:
                        raise ValueError("Incompatible geometry type in reuse_query_id: " + str(reuse_qid))
                elif not any(t.geometry == expected_geom for t in src_targets):
                    raise ValueError("Incompatible geometry type in reuse_query_id: " + str(reuse_qid))
                continue
            ref = target.get("geometry_ref")
            if ref:
                geometry = state.geometry_store.get(ref)
                if geometry is None or expected not in geometry:
                    raise ValueError("Unknown or incompatible geometry_ref: " + str(ref))
            elif expected == "point" and "point" not in target:
                raise ValueError("point Query requires point, geometry_ref, or reuse_query_id")
            elif expected == "points" and (not isinstance(target.get("points"), list) or len(target["points"]) < 2):
                raise ValueError("line Query requires at least two points, geometry_ref, or reuse_query_id")
            elif expected == "polygons" and "bbox" not in target and (not isinstance(target.get("polygon"), list) or len(target["polygon"]) < 3):
                raise ValueError("Region Query requires bbox, polygon >=3 vertices, geometry_ref, or reuse_query_id")
            if "line_kind" in target and target["line_kind"] not in ("segment", "line", "path"):
                raise ValueError("line_kind must be segment, line or path")
    elif name == "crop_zoom" and "bbox" not in args:
        raise ValueError("crop_zoom requires bbox")
    elif name == "run_python" and (not isinstance(args.get("code"), str) or not args["code"].strip()):
        raise ValueError("run_python requires nonempty Python code")
    elif name == "render_and_verify" and args.get("visual_inspect", True) is not True:
        raise ValueError("This workflow requires visual_inspect=true")
    elif name == "run_segment_image" and (not isinstance(args.get("text"), str) or not 1 <= len(args["text"].strip()) <= 4096):
        raise ValueError("run_segment_image requires text of 1..4096 characters")
    elif name == "run_doubao_grounding":
        has_prompt = isinstance(args.get("prompt"), str) and bool(args["prompt"].strip())
        has_queries = False
        if "prompt" in args and args["prompt"] is not None:
            if not isinstance(args["prompt"], str) or not args["prompt"].strip() or len(args["prompt"]) > 4000:
                raise ValueError("run_doubao_grounding prompt must be a nonempty string <= 4000 chars")
        if "queries" in args and args["queries"] is not None:
            if not isinstance(args["queries"], list) or not args["queries"]:
                raise ValueError("run_doubao_grounding queries must be a nonempty string array when provided")
            for item in args["queries"]:
                if not isinstance(item, str) or not item.strip():
                    raise ValueError("run_doubao_grounding queries entries must be nonempty strings")
            has_queries = True
        if not has_prompt and not has_queries:
            raise ValueError("run_doubao_grounding requires prompt or queries")
        if "extra_instruction" in args and args["extra_instruction"] is not None:
            if not isinstance(args["extra_instruction"], str) or len(args["extra_instruction"]) > 2000:
                raise ValueError("run_doubao_grounding extra_instruction must be a string <= 2000 chars")
        if "model" in args and args["model"] is not None and (not isinstance(args["model"], str) or not args["model"].strip()):
            raise ValueError("run_doubao_grounding model must be a nonempty string")

def local_asset(folder, relative):
    if not relative:
        return None
    path = (folder / relative).resolve()
    if not path.is_relative_to(folder.resolve()):
        raise ValueError("Session visual must be inside its own directory")
    return path

def assess(session, state, runtime, cfg, folder):
    before = encode_state(state)["grounded"]
    verified, report = runtime._verify_deterministic(state, cfg, apply_drop=False)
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
    # Use the same shape deduplication as Studio: fanout aliases should count as
    # several expressions for one element rather than repeated segmentation.
    explicit = [query for query in verified if query.query_id in state.grounded]
    elements, expressions = runtime._to_studio_payload(explicit, cfg.color_offset)
    counts = {element["id"]: 0 for element in elements}
    positives = [expression for expression in expressions if expression["elementIds"]]
    for expression in positives:
        for eid in set(expression["elementIds"]):
            counts[eid] += 1
    region_boxes = []
    for element in elements:
        xs, ys, has_poly = [], [], False
        for shape in element.get("shapes") or []:
            if shape.get("kind") == "polygon":
                has_poly = True
                for pt in shape.get("points") or []:
                    xs.append(float(pt["x"]))
                    ys.append(float(pt["y"]))
        if has_poly and xs and ys:
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
            region_boxes.append((element["id"], x1, y1, x2, y2, max(1.0, (x2 - x1) * (y2 - y1))))
    nested_children = set()
    for cid, cx1, cy1, cx2, cy2, carea in region_boxes:
        for pid, px1, py1, px2, py2, parea in region_boxes:
            if cid == pid or carea > parea * 0.45:
                continue
            ix1, iy1, ix2, iy2 = max(cx1, px1), max(cy1, py1), min(cx2, px2), min(cy2, py2)
            if ix2 > ix1 and iy2 > iy1 and ((ix2 - ix1) * (iy2 - iy1)) / carea >= 0.75:
                nested_children.add(cid)
                break
    richness = {"element_count": len(elements), "positive_expression_count": len(positives),
                "shared_element_count": sum(count >= 2 for count in counts.values()),
                "expressions_per_element": round(sum(counts.values()) / len(elements), 3) if elements else 0.0,
                "expression_counts": sorted(counts.values(), reverse=True),
                "nested_child_count": len(nested_children),
                "part_query_count": sum(1 for query in explicit if query.query_type == "part"),
                "text_query_count": sum(1 for query in explicit if query.query_type == "text")}
    return {"primary_model": "current_agent", "external_llm_required": False, "classification": "complete" if complete else "needs_review",
            "complete": complete, "semantic_review_required": not complete, "finished": state.finished,
            "content_revision": revision, "preview_revision": session.get("preview_revision"), "visual_review_acknowledged": acknowledged,
            "missing_query_ids": missing, "planned_count": len(state.planned), "annotated_count": len(state.grounded),
            "verification": report.model_dump(), "richness": richness,
            "reasons": reasons, "visual_path": str(preview) if preview else None}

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

async def execute_tool(args, path, session, backend, runtime, root):
    if session["state"].get("finished"): raise ValueError("Session is finished; only review/export/merge are allowed")
    name, original, visual_path, visual_paths, values = args.name, copy.deepcopy(session), None, [], {}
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
            checked_items = values.get("checked_items")
            ack_payload = {"preview_revision": revision, "summary": summary.strip(), "actor": "current_agent"}
            if isinstance(checked_items, list):
                ack_payload["checked_items"] = [str(item).strip() for item in checked_items if str(item).strip()]
            session["visual_ack"] = ack_payload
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
        elif name == "run_doubao_grounding":
            import httpx
            api_base = resolve_fastapi_api_base(root, args.api_url)
            endpoint = platform_service_url(api_base, "doubao-grounding")
            payload = {
                "image": state.image.data_url,
                "image_width": state.image.width,
                "image_height": state.image.height,
                "include_preview": True,
            }
            for field in ("prompt", "queries", "extra_instruction", "model", "temperature"):
                if field in values and values[field] is not None:
                    payload[field] = values[field]
            async with httpx.AsyncClient(timeout=180.0) as client:
                resp = await client.post(endpoint, json=payload)
                resp.raise_for_status()
                body = resp.json()
            if not isinstance(body, dict) or not isinstance(body.get("detections"), list):
                raise ValueError("FastAPI /api/services/doubao-grounding returned invalid response")
            detections_out = []
            for idx, det in enumerate(body["detections"]):
                bbox_px = det.get("bbox_px")
                bbox_norm = det.get("bbox_norm")
                if not isinstance(bbox_px, list) or len(bbox_px) != 4:
                    continue
                x1, y1, x2, y2 = [float(v) for v in bbox_px]
                poly = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
                ref = state.put_geometry(
                    "doubao",
                    {
                        "tool": "doubao_grounding",
                        "bbox": (x1, y1, x2, y2),
                        "polygons": [poly],
                        "polygon_holes": [[]],
                    },
                )
                detections_out.append({
                    "index": det.get("index", idx),
                    "geometry_ref": ref,
                    "label": det.get("label", ""),
                    "caption": det.get("caption", ""),
                    "bbox_norm": bbox_norm,
                    "line": det.get("line", ""),
                })
            preview_url = body.get("preview_image")
            visual = (
                f"[豆包一次性 Grounding 预览: {len(detections_out)} 个目标] 定位准确可直接保留 geometry_ref，偏位请改用 run_python / run_segment_image / 手动几何修正。",
                preview_url,
            ) if isinstance(preview_url, str) and preview_url.startswith("data:image/") else None
            raw_text = str(body.get("raw_text") or "NONE")
            result = {
                "ok": True,
                "service_endpoint": _redact_url_userinfo(endpoint),
                "model": body.get("model"),
                "raw_text": raw_text,
                "lines": body.get("lines") or [],
                "detections": detections_out,
                "cost": body.get("cost"),
                "has_visual_preview": visual is not None,
                "summary": (
                    f"豆包一次性 Grounding ({body.get('model')}) 返回 {len(detections_out)} 个目标；请打开 visual_path 验收：准确则保留 geometry_ref，不好请修改。"
                    if detections_out
                    else f"豆包一次性 Grounding ({body.get('model')}) 返回 NONE（未找到匹配目标）"
                ),
            }
            if visual is not None:
                visuals = path.parent / "visuals"
                visuals.mkdir(exist_ok=True)
                saved_path = visuals / f"doubao-r{session['content_revision']}-e{len(session['events']) + 1}.jpg"
                saved_path.write_bytes(base64.b64decode(visual[1].split(",", 1)[1]))
                visual_paths.append((visual[0], saved_path))
                visual_path = saved_path
        elif name == "run_segment_image" and (getattr(args, "via_api", False) or (args.api_url and not args.segment_image_url and not resolve_text_segmentation_config(root).get("configured"))):
            import httpx
            api_base = resolve_fastapi_api_base(root, args.api_url)
            endpoint = platform_service_url(api_base, "segment-image")
            payload = {
                "image": state.image.data_url,
                "image_width": state.image.width,
                "image_height": state.image.height,
                "text": values["text"],
                "mask_threshold": values.get("mask_threshold", 0.5),
                "polygon_epsilon": values.get("polygon_epsilon", 1.0),
                "max_new_tokens": values.get("max_new_tokens", 512),
                "include_preview": True,
            }
            if args.segment_image_url:
                payload["service_url"] = args.segment_image_url
            async with httpx.AsyncClient(timeout=300.0) as client:
                resp = await client.post(endpoint, json=payload)
                resp.raise_for_status()
                body = resp.json()
            if not isinstance(body, dict) or not isinstance(body.get("instances"), list):
                raise ValueError("FastAPI /api/services/segment-image returned invalid response")
            instances_out = []
            for idx, inst in enumerate(body["instances"]):
                polys = [[(float(pt[0]), float(pt[1])) for pt in poly] for poly in (inst.get("polygons") or [])]
                holes = [[[(float(pt[0]), float(pt[1])) for pt in h] for h in group] for group in (inst.get("polygon_holes") or [])]
                entry = {
                    "instance_index": inst.get("instance_index", idx),
                    "label": inst.get("label", ""),
                    "mask_area": inst.get("mask_area", 0),
                    "polygon_count": len(polys),
                    "hole_count": sum(len(h) for h in holes),
                }
                if inst.get("bbox_norm") is not None:
                    entry["bbox"] = inst["bbox_norm"]
                if polys:
                    px_box = tuple(inst["bbox_px"]) if isinstance(inst.get("bbox_px"), list) and len(inst["bbox_px"]) == 4 else None
                    entry["geometry_ref"] = state.put_geometry("seg", {
                        "tool": "segment_image", "bbox": px_box, "polygons": polys, "polygon_holes": holes,
                    })
                instances_out.append(entry)
            preview_url = body.get("preview_image")
            visual = (
                f"[文本分割预览: {values['text'][:40]}，共 {sum('geometry_ref' in i for i in instances_out)} 个有效掩码]",
                preview_url,
            ) if isinstance(preview_url, str) and preview_url.startswith("data:image/") else None
            result = {
                "ok": True,
                "service_endpoint": _redact_url_userinfo(endpoint),
                "coordinate_system": "normalized_0_1000",
                "instances": instances_out,
                "has_visual_preview": visual is not None,
                "summary": f"通过 FastAPI 文本分割返回 {len(instances_out)} 个实例、{sum('geometry_ref' in i for i in instances_out)} 个有效掩码",
            }
            if visual is not None:
                visuals = path.parent / "visuals"
                visuals.mkdir(exist_ok=True)
                saved_path = visuals / f"seg-r{session['content_revision']}-e{len(session['events']) + 1}.jpg"
                saved_path.write_bytes(base64.b64decode(visual[1].split(",", 1)[1]))
                visual_paths.append((visual[0], saved_path))
                visual_path = saved_path
        else:
            text_adapter = None
            if name == "run_segment_image":
                seg_cfg = resolve_text_segmentation_config(root, args.segment_image_url)
                if seg_cfg["configured"]:
                    text_adapter = backend.ImageSegmentationHttpAdapter(
                        seg_cfg["endpoint"],
                        seg_cfg["api_key"],
                        timeout=seg_cfg["timeout"],
                    )
            before_geometry = encode_state(state)["grounded"]
            before_plan = {key: item.model_dump() for key, item in state.planned.items()}
            result, visual = await runtime._dispatch_tool(name, values, state, None, cfg, text_adapter)
            # The backend can accept a subset of targets and report the rejected
            # ones as warnings. A persistent agent action must be all-or-nothing.
            if name == "upsert_annotation" and result.get("warnings"):
                raise ValueError("No targets written; fix all target diagnostics: " + "; ".join(map(str, result["warnings"])))
            if name == "upsert_annotation" and result.get("ok", True) and "also_query_ids" in values:
                expected_ids = [values["query_id"], *values["also_query_ids"]]
                bound = result.get("bound_query_ids")
                primary_targets = state.grounded.get(expected_ids[0])
                actual = encode_state(state)["grounded"]
                if bound != expected_ids or primary_targets is None or any(
                    qid not in actual or actual[qid] != actual[expected_ids[0]] for qid in expected_ids
                ):
                    raise ValueError("No annotations written: backend did not atomically bind all requested also_query_ids; update the backend checkout")
            if result.get("ok", True) and name in ("save_description", "plan_queries", "upsert_annotation"):
                if name == "plan_queries":
                    for key, item in state.planned.items():
                        if key in before_plan and item.model_dump() != before_plan[key]: state.grounded.pop(key, None)
                invalidate(session, state)
            if name == "render_and_verify":
                if before_geometry != encode_state(state)["grounded"]: invalidate(session, state)
                session["visual_ack"], session["preview_revision"] = None, None
                session["latest_verification"] = runtime._verify_deterministic(state, cfg, apply_drop=False)[1].model_dump()
            visual_items = []
            if isinstance(visual, tuple) and len(visual) == 2:
                visual_items = [visual]
            elif isinstance(visual, list):
                visual_items = [item for item in visual if isinstance(item, tuple) and len(item) == 2]
            if visual_items:
                visuals = path.parent / "visuals"
                visuals.mkdir(exist_ok=True)
                kind = (
                    "preview"
                    if name == "render_and_verify"
                    else ("py" if name == "run_python" else ("seg" if name == "run_segment_image" else "crop"))
                )
                for v_idx, (v_cap, v_url) in enumerate(visual_items, start=1):
                    suffix_idx = f"-{v_idx}" if len(visual_items) > 1 else ""
                    saved_path = visuals / f"{kind}-r{session['content_revision']}-e{len(session['events']) + 1}{suffix_idx}.jpg"
                    saved_path.write_bytes(base64.b64decode(v_url.split(",", 1)[1]))
                    visual_paths.append((v_cap, saved_path))
                visual_path = visual_paths[0][1] if name == "render_and_verify" else visual_paths[-1][1]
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
    if len(visual_paths) > 1:
        event["visual_paths"] = [{"caption": cap, "path": str(vp.relative_to(path.parent))} for cap, vp in visual_paths]
    session["events"].append(event)
    atomic_json(path, session)
    response = {"ok": event["ok"], "result": result, "session": str(path), "content_revision": session["content_revision"],
                "preview_revision": session.get("preview_revision"), "primary_model": "current_agent"}
    if visual_path: response["visual_path"] = str(visual_path)
    if visual_paths:
        response["visual_paths"] = [{"caption": cap, "path": str(vp)} for cap, vp in visual_paths]
    return response, 0 if event["ok"] else 2

def image_record(state, runtime, cfg, status="annotating"):
    # Verification filters targets on temporary GroundedQuery wrappers. Export
    # those returned wrappers, rather than the unfiltered persistent state.
    verified, _ = runtime._verify_deterministic(state, cfg.model_copy(update={"drop_failed": True}), apply_drop=True)
    verified = [query for query in verified if query.query_id in state.grounded]
    elements, expressions = runtime._to_studio_payload(verified, cfg.color_offset)
    return {"id": state.image.image_id, "name": state.image.name, "src": state.image.data_url, "width": state.image.width, "height": state.image.height,
            "status": status, "description": state.description.to_plain_text(state.image.name) if state.description else "", "elements": elements, "expressions": expressions}

def export_session(path, session, state, runtime, cfg, output, allow_partial, backend, *, status="annotating", include_masks=True, create_zip=True):
    report = assess(session, state, runtime, cfg, path.parent)
    require_session_status(report, status)
    if not report["complete"] and not allow_partial:
        raise ValueError("Session incomplete; finish first or explicitly use --allow-partial: " + ", ".join(report["reasons"]))
    output.mkdir(parents=True, exist_ok=True)
    record = image_record(state, runtime, cfg, status=status)
    project_payload = {"version": 1, "task": "grounding", "name": session["project_name"], "images": [record]}
    atomic_json(output / "project.json", project_payload)
    (output / "description.txt").write_text(record["description"] + "\n", encoding="utf-8")
    bundle = backend.export_studio_dataset_bundle(
        project_payload, output, include_masks=include_masks, create_zip=create_zip
    )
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
    return {
        "ok": True,
        "primary_model": "current_agent",
        "classification": report["classification"],
        "output_dir": str(output),
        "project_json": str(output / "project.json"),
        "annotations_json": bundle["annotations_json"],
        "masks_dir": bundle["masks_dir"],
        "mask_count": bundle["mask_count"],
        "dataset_zip": bundle["dataset_zip"],
        "preview_exported": preview_current,
        "review": report,
    }


def require_session_status(report, status):
    if status == "done" and not report["complete"]:
        raise ValueError("Incomplete local sessions cannot use --status done, including with --allow-partial; finish the session or use --status annotating")

def platform_project_url(raw):
    try:
        parsed = urlsplit(raw.strip())
        valid = parsed.scheme in ("http", "https") and bool(parsed.hostname)
        parsed.port  # Reject malformed ports before any network request.
    except (AttributeError, ValueError) as exc:
        raise ValueError("--api-url must be a valid HTTP(S) origin or /api base URL") from exc
    if not valid or parsed.query or parsed.fragment:
        raise ValueError("--api-url must be an HTTP(S) origin or /api base URL without query or fragment")
    path = parsed.path.rstrip("/")
    components = [component.lower() for component in path.split("/") if component]
    if any(left == right == "api" for left, right in zip(components, components[1:])):
        raise ValueError("--api-url contains a repeated /api/api path; provide the origin or a single /api base")
    if not path:
        path = "/api"
    path = path.removesuffix("/projects/grounding").removesuffix("/project")
    if not path.endswith("/api"):
        raise ValueError("--api-url must be a server origin or /api base")
    path += "/projects/grounding"
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))

async def upload_to_platform(args, backend, runtime):
    import httpx
    main_mod = importlib.import_module("main")

    project_url = platform_project_url(args.api_url)
    src = resolve_path(args.source)
    if src.is_dir():
        src = src / ("session.json" if (src / "session.json").is_file() else "project.json")
    raw_doc = read_json(src)
    if isinstance(raw_doc, dict) and raw_doc.get("primary_model") == "current_agent" and "state" in raw_doc:
        session = load_session(src)
        state, cfg = decode_state(session["state"], backend), config(session, backend)
        report = assess(session, state, runtime, cfg, src.parent)
        status = args.status or "annotating"
        require_session_status(report, status)
        if not report["complete"] and not args.allow_partial:
            raise ValueError("Session incomplete; finish first or use --allow-partial")
        project_payload = {"version": 1, "name": session["project_name"], "images": [image_record(state, runtime, cfg, status=status)]}
    else:
        project_payload = copy.deepcopy(raw_doc)
        if args.status is not None and isinstance(project_payload, dict) and isinstance(project_payload.get("images"), list):
            for image in project_payload["images"]:
                if isinstance(image, dict):
                    image["status"] = args.status

    if project_payload.get("task") not in (None, "grounding") or project_payload.get("questionDocument"):
        raise ValueError("请上传独立的指代标注项目")
    project_payload["task"] = "grounding"
    validated = main_mod.Project.model_validate(project_payload)
    payload_dict = json.loads(validated.model_dump_json())

    async with httpx.AsyncClient(timeout=60) as client:
        if args.merge_remote:
            get_resp = await client.get(project_url)
            if get_resp.status_code == 200:
                remote = json.loads(main_mod.Project.model_validate(get_resp.json()).model_dump_json())
                existing_images = remote["images"]
                incoming_by_id = {im["id"]: im for im in payload_dict["images"]}
                merged_images = [incoming_by_id.pop(im["id"], im) for im in existing_images]
                merged_images.extend(incoming_by_id.values())
                payload_dict = {
                    "version": 1,
                    "task": "grounding",
                    "name": remote.get("name") or payload_dict["name"],
                    "images": merged_images,
                }
                main_mod.Project.model_validate(payload_dict)
            elif get_resp.status_code != 404:
                get_resp.raise_for_status()

        put_resp = await client.put(project_url, json=payload_dict)
        put_resp.raise_for_status()
        body = put_resp.json()

    return {
        "ok": True,
        "uploaded": True,
        "api_url": project_url,
        "project_name": payload_dict["name"],
        "images": len(payload_dict["images"]),
        "merged_remote": bool(args.merge_remote),
        "backend_response": body,
        "primary_model": "current_agent",
    }, 0

async def execute(args, root):
    if args.command == "check":
        deps, ready = dependencies(), all(dependencies().values())
        missing, compatibility_error = [], None
        if ready:
            try:
                backend, _ = load_backend(root, require_current=False)
                missing = missing_backend_helpers(backend)
                if missing:
                    ready = False
                    compatibility_error = "Update the backend checkout or select a current --project-root; missing " + ", ".join(missing)
            except (ImportError, AttributeError, ValueError) as exc:
                ready, compatibility_error = False, str(exc)
        seg_cfg: dict[str, Any] = {
            "configured": False,
            "display_endpoint": None,
            "api_key_set": False,
            "timeout": 300.0,
            "dotenv_files": [],
        }
        seg_config_error = None
        try:
            seg_cfg = resolve_text_segmentation_config(root)
        except ValueError as exc:
            seg_config_error = str(exc)
        return {"ok": ready, "ready": ready, "plugin_version": PLUGIN_VERSION, "skill": "auto-label", "project_root": str(root), "dependencies": deps, "primary_model": "current_agent", "external_llm_required": False,
                "backend_compatible": ready, "missing_backend_helpers": missing, "compatibility_error": compatibility_error,
                "network_checked": False, "sam2_enabled": False,
                "segmentation_dotenv_checked": True,
                "segmentation_dotenv_files": seg_cfg["dotenv_files"],
                "text_segmentation_configured": seg_cfg["configured"],
                "text_segmentation_endpoint": seg_cfg["display_endpoint"],
                "text_segmentation_api_key_set": seg_cfg["api_key_set"],
                "text_segmentation_timeout": seg_cfg["timeout"],
                "text_segmentation_config_error": seg_config_error,
                "fastapi_services_url": _redact_url_userinfo(resolve_fastapi_api_base(root))}, 0 if ready else 2
    backend, runtime = load_backend(root)
    if args.command == "init": return await initialize(args, backend), 0
    if args.command == "upload": return await upload_to_platform(args, backend, runtime)
    if args.command == "merge":
        images, reviews, seen = [], [], set()
        for raw in args.sessions:
            path = session_path(raw)
            session = load_session(path)
            state, cfg = decode_state(session["state"], backend), config(session, backend)
            report = assess(session, state, runtime, cfg, path.parent)
            require_session_status(report, args.status)
            if not report["complete"] and not args.allow_partial: raise ValueError(f"Incomplete session {path}; finish or use --allow-partial")
            if state.image.image_id in seen: raise ValueError("Duplicate image session in merge: " + str(path))
            seen.add(state.image.image_id)
            images.append(image_record(state, runtime, cfg, status=args.status))
            reviews.append({"session": str(path), **report})
        output = resolve_path(args.output_dir)
        project_payload = {"version": 1, "task": "grounding", "name": args.project_name, "images": images}
        atomic_json(output / "project.json", project_payload)
        atomic_json(output / "review.json", {"primary_model": "current_agent", "sessions": reviews})
        (output / "descriptions.txt").write_text("\n\n---\n\n".join(image["description"] for image in images) + "\n", encoding="utf-8")
        bundle = backend.export_studio_dataset_bundle(
            project_payload,
            output,
            include_masks=not args.no_masks,
            create_zip=not args.no_zip,
        )
        return {
            "ok": True,
            "project_json": str(output / "project.json"),
            "annotations_json": bundle["annotations_json"],
            "masks_dir": bundle["masks_dir"],
            "mask_count": bundle["mask_count"],
            "dataset_zip": bundle["dataset_zip"],
            "image_count": len(images),
            "primary_model": "current_agent",
        }, 0
    path = session_path(args.session)
    session = load_session(path)
    if args.command == "tool": return await execute_tool(args, path, session, backend, runtime, root)
    state, cfg = decode_state(session["state"], backend), config(session, backend)
    if args.command == "review":
        report = assess(session, state, runtime, cfg, path.parent)
        return {"session": str(path), **report}, 0 if report["complete"] else 2
    output = resolve_path(args.output_dir) if args.output_dir else path.parent
    return export_session(
        path,
        session,
        state,
        runtime,
        cfg,
        output,
        args.allow_partial,
        backend,
        status=args.status,
        include_masks=not args.no_masks,
        create_zip=not args.no_zip,
    ), 0

def without_inline_images(value):
    """Keep display output compact; actual projects and upload payloads retain images."""
    if isinstance(value, str):
        return re.sub(r"data:image/[A-Za-z0-9.+-]+;base64,[A-Za-z0-9+/=_-]*", "[image data omitted]", value)
    if isinstance(value, dict):
        return {key: without_inline_images(item) for key, item in value.items()}
    if isinstance(value, list):
        return [without_inline_images(item) for item in value]
    return value

def main(argv=None):
    actual = sys.argv[1:] if argv is None else argv
    args = make_parser().parse_args(actual)
    try:
        root = project_root(getattr(args, "project_root", None))
        status = maybe_reexec(args, root, actual)
        if status is not None: return status
        report, status = asyncio.run(execute(args, root))
        print(json.dumps(without_inline_images(report), ensure_ascii=False, indent=2, allow_nan=False))
        return status
    except Exception as exc:
        print(json.dumps(without_inline_images({"ok": False, "error": str(exc), "primary_model": "current_agent"}), ensure_ascii=False), file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())
