"""Local Batch Auto-Labeling Entrypoint powered by the Pi-style Closed-Loop Agent Harness.

Features:
- Concurrent multi-image batch execution (`--concurrency`)
- Checkpoint & resume (`--resume`) so interrupted batches never re-pay for finished images
- Hard per-image (`--max-cost-per-image`) and whole-batch (`--max-total-cost`) RMB budget guardrails
- Outputs directly importable Grounding Studio `project.json`, per-image `.txt` descriptions,
  per-turn agent traces, visual overlay preview JPEGs, and a batch cost/tool `summary.json`.

Usage:
    npm run batch-label -- ./my_images --output-dir ./batch_out --concurrency 2 --resume
    backend/.venv/bin/python backend/batch_label.py frontend/public/images --output-dir ./batch_out --max-total-cost 5.0
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import time
from pathlib import Path
from typing import Any

from harness import AutoLabelHarness, HarnessConfig, ingest_image
from refdet import QUERY_SPEC_BY_KEY, QueryTypeKey, load_dotenv_files

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}


def collect_images(input_path: Path) -> list[Path]:
    if input_path.is_dir():
        return sorted(
            p for p in input_path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
    if input_path.is_file() and input_path.suffix.lower() == ".txt":
        paths: list[Path] = []
        for raw in input_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            p = Path(line)
            if not p.is_absolute():
                p = (input_path.parent / p).resolve()
            if p.is_file():
                paths.append(p)
        return paths
    if input_path.is_file():
        return [input_path]
    raise FileNotFoundError(f"Input path not found: {input_path}")


async def run_batch(args: argparse.Namespace) -> None:
    load_dotenv_files()
    input_path = Path(args.input)
    image_paths = collect_images(input_path)
    if not image_paths:
        raise SystemExit(f"No images found under: {input_path}")
    if args.limit and args.limit > 0:
        image_paths = image_paths[: args.limit]

    out_dir = Path(args.output_dir)
    records_dir = out_dir / "records"
    desc_dir = out_dir / "descriptions"
    traces_dir = out_dir / "traces"
    previews_dir = out_dir / "previews"
    for d in (out_dir, records_dir, desc_dir, traces_dir, previews_dir):
        d.mkdir(parents=True, exist_ok=True)

    query_types: list[QueryTypeKey] | None = None
    if args.query_types:
        raw_keys = [k.strip() for k in args.query_types.split(",") if k.strip()]
        query_types = [k for k in raw_keys if k in QUERY_SPEC_BY_KEY]  # type: ignore[misc]

    harness = AutoLabelHarness.from_env(
        model=args.model,
        sam2_url=args.sam2_url,
        segment_image_url=args.segment_image_url,
    )
    cfg = HarnessConfig(
        query_types=query_types,
        max_queries=args.max_queries,
        max_turns=args.max_turns,
        max_cost_cny=args.max_cost_per_image,
        enable_sam2=not args.no_sam2,
        enable_segment_image=not args.no_segment_image,
        enable_code_exec=not args.no_code_exec,
        enable_vlm_polygon=not args.no_vlm_polygon,
        enable_crop_zoom=not args.no_crop_zoom,
        enable_image_tools=not args.no_image_tools,
        enable_visual_inspect=not args.no_visual_inspect,
        sam2_url=args.sam2_url,
        segment_image_url=args.segment_image_url,
        extra_instruction=args.instruction,
    )

    sem = asyncio.Semaphore(max(1, args.concurrency))
    budget_lock = asyncio.Lock()
    batch_state: dict[str, Any] = {
        "spent_cny": 0.0,
        "budget_stopped": False,
        "succeeded": 0,
        "resumed": 0,
        "failed": [],
        "tool_stats": {},
        "total_tokens": 0,
        "uncached_input_tokens": 0,
        "cached_tokens": 0,
        "completion_tokens": 0,
    }
    ordered_records: dict[int, dict[str, Any]] = {}
    ordered_descs: dict[int, str] = {}

    t_batch_start = time.perf_counter()
    print(
        f"[BatchLabel] Start: {len(image_paths)} images | model={harness.vlm.model} | concurrency={args.concurrency} | "
        f"max_turns={cfg.max_turns} | max_cost/img=¥{cfg.max_cost_cny:.2f} | "
        f"max_total=¥{args.max_total_cost:.2f} | resume={args.resume}",
        flush=True,
    )

    async def process_one(idx: int, path: Path) -> None:
        stem = f"{idx + 1:04d}_{path.stem}"
        rec_file = records_dir / f"{stem}.record.json"
        desc_file = desc_dir / f"{stem}.txt"
        trace_file = traces_dir / f"{stem}.trace.json"
        preview_file = previews_dir / f"{stem}.overlay.jpg"

        if args.resume and rec_file.is_file():
            try:
                cached_rec = json.loads(rec_file.read_text(encoding="utf-8"))
                ordered_records[idx] = cached_rec
                if cached_rec.get("description"):
                    ordered_descs[idx] = f"# {path.name}\n{cached_rec['description']}"
                async with budget_lock:
                    batch_state["resumed"] += 1
                    cost_obj = cached_rec.get("cost") or {}
                    batch_state["spent_cny"] += float(cost_obj.get("total_cost") or 0.0)
                    batch_state["total_tokens"] += int(cost_obj.get("total_tokens") or 0)
                print(f"[{idx + 1}/{len(image_paths)}] SKIP (resumed): {path.name}", flush=True)
                return
            except Exception:
                pass

        async with sem:
            async with budget_lock:
                if batch_state["spent_cny"] >= args.max_total_cost:
                    batch_state["budget_stopped"] = True
                    print(
                        f"[{idx + 1}/{len(image_paths)}] SKIP (batch budget ¥{args.max_total_cost:.2f} reached): {path.name}",
                        flush=True,
                    )
                    return

            t0 = time.perf_counter()
            try:
                ingested = await ingest_image(path)
                res = await harness.arun(path, config=cfg)
                record = res.to_studio_image_record(ingested.data_url)

                rec_file.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
                desc_file.write_text(res.description_text + "\n", encoding="utf-8")
                trace_file.write_text(
                    json.dumps(res.model_dump(exclude={"preview_image"}), ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                if res.preview_image and "," in res.preview_image:
                    preview_file.write_bytes(base64.b64decode(res.preview_image.split(",", 1)[1]))

                ordered_records[idx] = record
                ordered_descs[idx] = f"# {path.name}\n{res.description_text}"

                async with budget_lock:
                    batch_state["succeeded"] += 1
                    batch_state["spent_cny"] = round(batch_state["spent_cny"] + res.cost.total_cost, 6)
                    batch_state["total_tokens"] += res.cost.total_tokens
                    batch_state["uncached_input_tokens"] += res.cost.uncached_input_tokens
                    batch_state["cached_tokens"] += res.cost.cached_tokens
                    batch_state["completion_tokens"] += res.cost.completion_tokens
                    for k, v in res.tool_stats.items():
                        batch_state["tool_stats"][k] = batch_state["tool_stats"].get(k, 0) + v
                    spent_now = batch_state["spent_cny"]

                elapsed = time.perf_counter() - t0
                print(
                    f"[{idx + 1}/{len(image_paths)}] OK {path.name} ({elapsed:.1f}s) | "
                    f"turns={len(res.agent_turns)} repairs={res.repair_count} "
                    f"valid={res.verification.valid_queries}/{res.verification.total_queries} "
                    f"tools={res.tool_stats} cost=¥{res.cost.total_cost:.4f} (cum ¥{spent_now:.4f})",
                    flush=True,
                )
            except Exception as exc:
                async with budget_lock:
                    batch_state["failed"].append({"file": str(path), "error": str(exc)})
                print(f"[{idx + 1}/{len(image_paths)}] FAIL {path.name}: {exc}", flush=True)

    await asyncio.gather(*(process_one(i, p) for i, p in enumerate(image_paths)))

    # Assemble merged project.json, descriptions.txt, and summary.json
    merged_images = [ordered_records[i] for i in sorted(ordered_records)]
    if merged_images:
        project_payload = {
            "version": 1,
            "task": "grounding",
            "name": args.project_name,
            "images": merged_images,
        }
        (out_dir / "project.json").write_text(
            json.dumps(project_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    merged_descs = [ordered_descs[i] for i in sorted(ordered_descs)]
    if merged_descs:
        (out_dir / "descriptions.txt").write_text(
            "\n\n---\n\n".join(merged_descs) + "\n",
            encoding="utf-8",
        )

    summary = {
        "input": str(input_path),
        "model": harness.vlm.model,
        "total_images": len(image_paths),
        "succeeded": batch_state["succeeded"],
        "resumed": batch_state["resumed"],
        "failed_count": len(batch_state["failed"]),
        "failed": batch_state["failed"],
        "budget_stopped": batch_state["budget_stopped"],
        "total_cost_cny": round(batch_state["spent_cny"], 6),
        "total_tokens": batch_state["total_tokens"],
        "uncached_input_tokens": batch_state["uncached_input_tokens"],
        "cached_tokens": batch_state["cached_tokens"],
        "completion_tokens": batch_state["completion_tokens"],
        "tool_stats": batch_state["tool_stats"],
        "duration_sec": round(time.perf_counter() - t_batch_start, 2),
        "artifacts": {
            "project_json": str(out_dir / "project.json"),
            "descriptions_txt": str(out_dir / "descriptions.txt"),
            "descriptions_dir": str(desc_dir),
            "traces_dir": str(traces_dir),
            "previews_dir": str(previews_dir),
        },
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"[BatchLabel] Done in {summary['duration_sec']}s | ok={summary['succeeded']} resumed={summary['resumed']} "
        f"fail={summary['failed_count']} | total_cost=¥{summary['total_cost_cny']:.4f} | out={out_dir}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Local batch auto-labeling runner (Pi-style Closed-Loop Agent Harness)"
    )
    parser.add_argument("input", help="Directory of images, single image, or .txt manifest file")
    parser.add_argument("--output-dir", "-o", default="batch_output", help="Output directory")
    parser.add_argument("--project-name", default="批量自动标注项目", help="Project name inside project.json")
    parser.add_argument("--model", default=None, help="Override VLM model ID, e.g. doubao-seed-2-1-pro-260915 or gemini-4-hydrogen")
    parser.add_argument("--concurrency", "-c", type=int, default=2, help="Parallel images to process")
    parser.add_argument("--limit", type=int, default=0, help="Process only the first N images (0 = all)")
    parser.add_argument("--resume", action="store_true", help="Skip already-completed images via checkpoint")
    parser.add_argument("--max-queries", type=int, default=36, help="Max queries per image")
    parser.add_argument("--max-turns", type=int, default=12, help="Max agent turns per image")
    parser.add_argument("--max-cost-per-image", type=float, default=1.0, help="Max RMB cost per image")
    parser.add_argument("--max-total-cost", type=float, default=20.0, help="Max total RMB cost for whole batch")
    parser.add_argument("--query-types", default="", help="Comma-separated query keys, e.g. point,line,part,no_target")
    parser.add_argument("--sam2-url", default=None, help="Optional SAM2 HTTP endpoint")
    parser.add_argument("--segment-image-url", default=None, help="Optional /segment/image HTTP endpoint")
    parser.add_argument("--no-sam2", action="store_true")
    parser.add_argument("--no-segment-image", action="store_true")
    parser.add_argument("--no-code-exec", action="store_true")
    parser.add_argument("--no-vlm-polygon", action="store_true")
    parser.add_argument("--no-crop-zoom", action="store_true")
    parser.add_argument("--no-image-tools", action="store_true")
    parser.add_argument("--no-visual-inspect", action="store_true")
    parser.add_argument("--instruction", default="", help="Extra prompt instruction for all images")
    args = parser.parse_args()
    asyncio.run(run_batch(args))


if __name__ == "__main__":
    main()
