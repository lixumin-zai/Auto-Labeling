"""Multi-Page Question Detection CLI Runner (`npm run question-det`).

Examples:
    # Run closed-loop 5-stage auto-labeling on a folder of ordered page photos
    npm run question-det -- ./my_exam_pages --output-dir ./qdet_out --render-crops

    # Export the built-in 25-scenario synthetic simulation suite (0 API cost)
    npm run question-det -- --simulate --output-dir ./qdet_sim --render-crops
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path
from typing import Any

from harness import ingest_image
from question_det import (
    QuestionDetConfig,
    QuestionDetectionHarness,
    QuestionDetPolicy,
    build_25_scenario_simulation_suite,
    render_overview_grid_pil,
    render_page_overlay_pil,
    render_question_composite_crop,
    to_studio_project,
    validate_question_document,
)
from refdet import load_dotenv_files

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _natural_sort_key(path: Path) -> list[Any]:
    parts = re.split(r"(\d+)", path.name.lower())
    return [int(p) if p.isdigit() else p for p in parts]


def collect_page_paths(input_arg: str) -> list[Path]:
    p = Path(input_arg).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"输入路径不存在: {p}")
    if p.is_dir():
        files = [f for f in p.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS]
        files.sort(key=_natural_sort_key)
        if not files:
            raise ValueError(f"目录下未找到图像文件: {p}")
        return files
    if p.suffix.lower() == ".txt":
        paths: list[Path] = []
        for raw in p.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            cand = Path(line).expanduser()
            if not cand.is_absolute():
                cand = (p.parent / cand).resolve()
            if not cand.is_file():
                raise FileNotFoundError(f"清单中的图像不存在: {cand}")
            paths.append(cand)
        if not paths:
            raise ValueError(f"清单为空: {p}")
        return paths
    if p.suffix.lower() in IMAGE_EXTS:
        return [p]
    raise ValueError(f"不支持的输入类型: {p}")


def save_outputs(
    output_dir: Path,
    *,
    doc: Any,
    validation: Any,
    images: list[Any],
    studio_project: dict[str, Any],
    stages: list[Any] | None = None,
    cross_page_decisions: list[dict[str, Any]] | None = None,
    cost: Any = None,
    render_crops: bool = False,
) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    pages_dir = output_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    q_path = output_dir / "questions.json"
    q_path.write_text(doc.model_dump_json(indent=2), encoding="utf-8")

    p_path = output_dir / "project.json"
    p_path.write_text(json.dumps(studio_project, ensure_ascii=False, indent=2), encoding="utf-8")

    v_path = output_dir / "validation_report.json"
    v_path.write_text(validation.model_dump_json(indent=2), encoding="utf-8")

    paths_out: dict[str, str] = {
        "questions_json": str(q_path),
        "project_json": str(p_path),
        "validation_report": str(v_path),
    }

    macro_grid = render_overview_grid_pil(images, doc, mode="macro")
    if macro_grid is not None:
        mg_path = output_dir / "overview_grid.jpg"
        macro_grid.save(mg_path, format="JPEG", quality=92)
        paths_out["overview_grid"] = str(mg_path)

    fine_grid = render_overview_grid_pil(images, doc, mode="fine")
    if fine_grid is not None:
        fg_path = output_dir / "overview_fine_grid.jpg"
        fine_grid.save(fg_path, format="JPEG", quality=92)
        paths_out["overview_fine_grid"] = str(fg_path)

    for idx, img_src in enumerate(images):
        mp = render_page_overlay_pil(img_src, doc, idx, mode="macro")
        if mp is not None:
            mp.save(pages_dir / f"page_{idx:02d}_macro.jpg", format="JPEG", quality=90)
        fp = render_page_overlay_pil(img_src, doc, idx, mode="fine")
        if fp is not None:
            fp.save(pages_dir / f"page_{idx:02d}_fine.jpg", format="JPEG", quality=90)

    if render_crops:
        crops_dir = output_dir / "crops"
        crops_dir.mkdir(parents=True, exist_ok=True)
        for ent in doc.entities:
            if ent.entity_kind not in ("question", "sub_question", "example_question"):
                continue
            crop = render_question_composite_crop(images, doc, ent.bind_id)
            if crop is not None:
                safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", ent.bind_id)
                crop.save(crops_dir / f"{safe}.jpg", format="JPEG", quality=90)
        paths_out["crops_dir"] = str(crops_dir)

    summary = {
        "document_id": doc.document_id,
        "document_name": doc.document_name,
        "pages": len(doc.pages),
        "entities": len(doc.entities),
        "regions": sum(len(p.regions) for p in doc.pages),
        "relations": len(doc.relations),
        "macro_boxes": len(doc.macro_boxes),
        "cross_page_entities": validation.cross_page_entities,
        "incomplete_entities": validation.incomplete_entities,
        "validation_passed": validation.passed,
        "error_count": validation.error_count,
        "warning_count": validation.warning_count,
        "stages": [s.model_dump() for s in (stages or [])],
        "cross_page_decisions": cross_page_decisions or [],
        "cost": cost.model_dump() if cost is not None else None,
        "outputs": paths_out,
    }
    s_path = output_dir / "summary.json"
    s_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    paths_out["summary"] = str(s_path)
    return paths_out


async def _run_cli(args: argparse.Namespace) -> int:
    load_dotenv_files()
    out_dir = Path(args.output_dir).expanduser().resolve()

    if args.simulate:
        images, doc = build_25_scenario_simulation_suite()
        validation = validate_question_document(doc)
        studio_project = to_studio_project(doc, images, status="done")
        outputs = save_outputs(
            out_dir,
            doc=doc,
            validation=validation,
            images=images,
            studio_project=studio_project,
            render_crops=args.render_crops,
        )
        print(json.dumps({"mode": "simulation", "validation": validation.model_dump(), "outputs": outputs}, ensure_ascii=False, indent=2))
        return 0 if validation.passed else 2

    if not args.input:
        print("错误：请提供图片目录/文件清单，或传入 --simulate 运行 25 类场景仿真。", file=sys.stderr)
        return 2

    page_paths = collect_page_paths(args.input)
    if args.limit > 0:
        page_paths = page_paths[: args.limit]
    doc_name = args.document_name or Path(args.input).stem or "多页题目检测文档"

    policy = QuestionDetPolicy(
        split_sub_questions=not args.no_split_sub_questions,
        split_handwriting=not args.no_split_handwriting,
        include_examples=not args.no_examples,
        include_printed_solutions=not args.no_solutions,
        split_shared_materials=not args.no_shared_materials,
        split_cloze_items=not args.no_split_cloze,
        enable_cross_page=not args.no_cross_page,
        fragment_order_rule=args.fragment_order_rule,
        macro_include_handwriting=not args.macro_exclude_handwriting,
    )
    cfg = QuestionDetConfig(
        policy=policy,
        extra_instruction=args.instruction,
        max_repair_turns=args.max_repair_turns,
        concurrency=args.concurrency,
        max_cost_cny=args.max_cost,
        always_verify_page_boundaries=args.always_verify_boundaries,
        render_crops=args.render_crops,
    )

    harness = QuestionDetectionHarness.from_env(
        base_url=args.base_url or None,
        api_key=args.api_key or None,
        model=args.model or None,
    )

    def _on_event(evt: dict[str, Any]) -> None:
        et = evt.get("type")
        if et == "stage_start":
            print(f"==> [{evt.get('stage')}] {evt.get('label')}", flush=True)
        elif et == "page_detected":
            print(
                f"  - Page {evt.get('page_index')} ({evt.get('name')}): "
                f"{evt.get('region_count')} 区域, 版式={evt.get('layout_type')}, "
                f"累计费用=¥{evt.get('cumulative_cost', 0):.4f}",
                flush=True,
            )
        elif et == "page_verified":
            print(
                f"  - Page {evt.get('page_index')} 自检第 {evt.get('turn')} 轮: "
                f"修复 {evt.get('applied_patches')} 处",
                flush=True,
            )
        elif et == "cross_page_checked":
            print(
                f"  - 跨页 P{evt.get('prev_page')}↔P{evt.get('next_page')}: "
                f"连续={evt.get('pages_continuous')}, 合并={evt.get('merged_count')}",
                flush=True,
            )

    pages_payload = [{"image": p, "name": p.name, "id": f"page-{i:02d}-{p.stem}"} for i, p in enumerate(page_paths)]
    result = await harness.arun(
        pages_payload,
        document_name=doc_name,
        config=cfg,
        on_event=_on_event,
    )
    images = [await ingest_image(p, name=p.name) for p in page_paths]
    outputs = save_outputs(
        out_dir,
        doc=result.document,
        validation=result.validation,
        images=images,
        studio_project=result.studio_project,
        stages=result.stages,
        cross_page_decisions=result.cross_page_decisions,
        cost=result.cost,
        render_crops=args.render_crops,
    )
    print(json.dumps({"outputs": outputs, "validation": result.validation.model_dump()}, ensure_ascii=False, indent=2))
    return 0 if result.validation.passed else 1


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Grounding Studio 多页题目框选自动标注 CLI")
    parser.add_argument("input", nargs="?", default="", help="有序页面图片目录、单图或路径清单 .txt")
    parser.add_argument("--simulate", action="store_true", help="导出内置 25 类全场景仿真测试集与拼图（零费用）")
    parser.add_argument("-o", "--output-dir", default="qdet_output", help="输出目录")
    parser.add_argument("--document-name", default="", help="文档名称")
    parser.add_argument("--model", default="", help="覆盖模型 ID（如 doubao-seed-2-1-pro-260915 / gemini-4-hydrogen）")
    parser.add_argument("--base-url", default="", help="覆盖 REFDET_BASE_URL")
    parser.add_argument("--api-key", default="", help="覆盖 REFDET_API_KEY")
    parser.add_argument("-c", "--concurrency", type=int, default=2, help="单页检测并发数")
    parser.add_argument("--limit", type=int, default=0, help="仅处理前 N 页（0 表示全部）")
    parser.add_argument("--max-repair-turns", type=int, default=1, help="单页最大视觉自检修复轮数 (0..3)")
    parser.add_argument("--max-cost", type=float, default=3.0, help="整篇文档人民币预算上限 (¥)")
    parser.add_argument("--render-crops", action="store_true", help="导出按题拼接裁切图到 crops/")
    parser.add_argument("--always-verify-boundaries", action="store_true", help="对每一对相邻页均执行跨页视觉核查")
    parser.add_argument("--fragment-order-rule", choices=["reference_hybrid", "logical_first", "spatial"], default="reference_hybrid")
    parser.add_argument("--no-split-sub-questions", action="store_true")
    parser.add_argument("--no-split-handwriting", action="store_true")
    parser.add_argument("--macro-exclude-handwriting", action="store_true")
    parser.add_argument("--no-examples", action="store_true")
    parser.add_argument("--no-solutions", action="store_true")
    parser.add_argument("--no-shared-materials", action="store_true")
    parser.add_argument("--no-split-cloze", action="store_true")
    parser.add_argument("--no-cross-page", action="store_true")
    parser.add_argument("--instruction", default="", help="额外领域指令")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    code = asyncio.run(_run_cli(args))
    raise SystemExit(code)


if __name__ == "__main__":
    main()
