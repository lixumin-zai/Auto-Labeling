"""End-to-end tests for the `$question-det` Codex Plugin session CLI."""
from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
RUN_PY = Path(__file__).resolve().parent / "run.py"
VENV_PY = ROOT / "backend" / ".venv" / "bin" / "python"
PYTHON = str(VENV_PY if VENV_PY.is_file() else Path(sys.executable))


def _write_png(path: Path, width: int = 400, height: int = 600, rgb: tuple[int, int, int] = (248, 248, 245)) -> None:
    """Create a valid RGB PNG using only Python stdlib (works under bare system python3)."""
    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    row = b"\x00" + bytes(rgb) * width
    raw = zlib.compress(row * height, level=1)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", raw) + _chunk(b"IEND", b"")
    path.write_bytes(png)


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [PYTHON, str(RUN_PY), *args, "--project-root", str(ROOT)],
        capture_output=True,
        text=True,
        check=False,
    )


class QuestionDetPluginCLITests(unittest.TestCase):
    def test_check_init_tool_confirm_finish_export_workflow(self):
        # 1. check (harmonized ok + ready + tools)
        res = _run_cli("check")
        self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
        chk = json.loads(res.stdout)
        self.assertTrue(chk["ok"])
        self.assertTrue(chk["ready"])
        self.assertTrue(chk["question_det_available"])
        self.assertIn("inspect_page", chk["tools"])
        self.assertIn("crop_zoom", chk["tools"])

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            in_dir = td_path / "pages"
            in_dir.mkdir()
            for idx in (0, 1):
                _write_png(in_dir / f"page_{idx}.png", width=400, height=600)

            session_dir = td_path / "sess"
            # 2. init
            r_init = _run_cli("init", str(in_dir), "--output-dir", str(session_dir), "--document-name", "插件测试卷")
            self.assertEqual(r_init.returncode, 0, msg=r_init.stderr + r_init.stdout)
            init_data = json.loads(r_init.stdout)
            self.assertEqual(init_data["page_count"], 2)

            # 2b. inspect_page (0-1000 rulers) & crop_zoom
            r_insp = _run_cli(
                "tool", str(session_dir), "--name", "inspect_page",
                "--args", json.dumps({"page_index": 0, "with_overlay": False}),
            )
            self.assertEqual(r_insp.returncode, 0, msg=r_insp.stderr + r_insp.stdout)
            self.assertTrue(Path(json.loads(r_insp.stdout)["visual_path"]).is_file())

            r_crop = _run_cli(
                "tool", str(session_dir), "--name", "crop_zoom",
                "--args", json.dumps({"page_index": 0, "bbox": [40, 100, 480, 350], "with_overlay": False}),
            )
            self.assertEqual(r_crop.returncode, 0, msg=r_crop.stderr + r_crop.stdout)
            self.assertTrue(Path(json.loads(r_crop.stdout)["visual_path"]).is_file())

            # Invalid page_index returns clean JSON error on stderr with exit code 2
            r_err = _run_cli("tool", str(session_dir), "--name", "inspect_page", "--args", json.dumps({"page_index": 99}))
            self.assertEqual(r_err.returncode, 2)
            err_body = json.loads(r_err.stderr)
            self.assertFalse(err_body["ok"])
            self.assertEqual(err_body["skill"], "question-det")

            # 3. set_page_meta & upsert_page_regions (with sub-question, handwriting, cross-page tail/head)
            r_m0 = _run_cli(
                "tool", str(session_dir), "--name", "set_page_meta",
                "--args", json.dumps({"page_index": 0, "printed_page_no": "3", "layout_type": "double_column", "column_splits_norm": [500]}),
            )
            self.assertEqual(r_m0.returncode, 0, msg=r_m0.stderr + r_m0.stdout)

            p0_args = {
                "page_index": 0,
                "regions": [
                    {"q_label": "Q1", "bind_id": "bind_q1", "category": "question_stem", "bbox": [40, 100, 480, 200], "printed_no": "1"},
                    {"q_label": "Q1(1)", "bind_id": "bind_q1_1", "parent_bind_id": "bind_q1", "category": "sub_question", "bbox": [40, 210, 480, 290], "printed_no": "1"},
                    {"q_label": "H1", "bind_id": "bind_hw1", "parent_bind_id": "bind_q1_1", "category": "handwritten_answer", "polygon": [[50, 295], [420, 295], [420, 360], [50, 360]]},
                    {"q_label": "Q2", "bind_id": "bind_cp", "category": "question", "bbox": [520, 760, 950, 920], "printed_no": "2", "ends_incomplete": True},
                ],
            }
            r_p0 = _run_cli("tool", str(session_dir), "--name", "upsert_page_regions", "--args", json.dumps(p0_args))
            self.assertEqual(r_p0.returncode, 0, msg=r_p0.stderr + r_p0.stdout)

            p1_args = {
                "page_index": 1,
                "regions": [
                    {"q_label": "Q2-cont", "bind_id": "bind_cp_p1", "category": "continuation", "bbox": [40, 90, 480, 220], "starts_mid_sentence": True},
                ],
            }
            r_p1 = _run_cli("tool", str(session_dir), "--name", "upsert_page_regions", "--args", json.dumps(p1_args))
            self.assertEqual(r_p1.returncode, 0, msg=r_p1.stderr + r_p1.stdout)

            rels_args = {
                "relations": [
                    {"type": "sub_question_of", "source_bind_id": "bind_q1_1", "target_bind_id": "bind_q1"},
                    {"type": "handwriting_of", "source_bind_id": "bind_hw1", "target_bind_id": "bind_q1_1"},
                ]
            }
            self.assertEqual(_run_cli("tool", str(session_dir), "--name", "upsert_relations", "--args", json.dumps(rels_args)).returncode, 0)

            # 4. render_boundary_strip & link_cross_page
            r_strip = _run_cli("tool", str(session_dir), "--name", "render_boundary_strip", "--args", json.dumps({"prev_page": 0, "next_page": 1}))
            self.assertEqual(r_strip.returncode, 0, msg=r_strip.stderr + r_strip.stdout)
            self.assertTrue(Path(json.loads(r_strip.stdout)["visual_path"]).is_file())

            r_link = _run_cli(
                "tool", str(session_dir), "--name", "link_cross_page",
                "--args", json.dumps({"merge_continuations": [{"prev_bind_id": "bind_cp", "next_bind_id": "bind_cp_p1", "reason": "跨页续接"}]}),
            )
            self.assertEqual(r_link.returncode, 0, msg=r_link.stderr + r_link.stdout)
            self.assertEqual(json.loads(r_link.stdout)["merged_count"], 1)

            # 5. render_and_verify (returns Macro, Fine, and high-res per-page verify images)
            r_ver = _run_cli("tool", str(session_dir), "--name", "render_and_verify", "--args", "{}")
            self.assertEqual(r_ver.returncode, 0, msg=r_ver.stderr + r_ver.stdout)
            ver_out = json.loads(r_ver.stdout)
            self.assertTrue(ver_out["validation"]["passed"])
            self.assertEqual(ver_out["validation"]["cross_page_entities"], 1)
            self.assertTrue(ver_out["pixel_audit_enabled"])
            self.assertTrue(Path(ver_out["overview_macro_path"]).is_file())
            self.assertTrue(Path(ver_out["overview_fine_path"]).is_file())
            self.assertEqual(len(ver_out["page_verify_paths"]), 2)
            self.assertTrue(all(Path(p).is_file() for p in ver_out["page_verify_paths"]))

            # 6. finish MUST fail before confirm_visual_review
            r_fin_early = _run_cli("tool", str(session_dir), "--name", "finish", "--args", "{}")
            self.assertEqual(r_fin_early.returncode, 2)

            # 7. confirm_visual_review -> finish -> review -> export
            r_conf = _run_cli(
                "tool", str(session_dir), "--name", "confirm_visual_review",
                "--args", json.dumps({
                    "preview_revision": ver_out["preview_revision"],
                    "checked_pages": [0, 1],
                    "checked_cross_page": True,
                    "conclusion": "Macro与Fine及逐页高清图均已核对准确",
                }),
            )
            self.assertEqual(r_conf.returncode, 0, msg=r_conf.stderr + r_conf.stdout)

            r_fin = _run_cli("tool", str(session_dir), "--name", "finish", "--args", "{}")
            self.assertEqual(r_fin.returncode, 0, msg=r_fin.stderr + r_fin.stdout)

            r_rev = _run_cli("review", str(session_dir))
            self.assertEqual(r_rev.returncode, 0, msg=r_rev.stderr + r_rev.stdout)
            self.assertTrue(json.loads(r_rev.stdout)["ready"])

            exp_dir = td_path / "exported"
            r_exp = _run_cli("export", str(session_dir), "--output-dir", str(exp_dir), "--render-crops", "--status", "done")
            self.assertEqual(r_exp.returncode, 0, msg=r_exp.stderr + r_exp.stdout)
            exp_out = json.loads(r_exp.stdout)["outputs"]
            self.assertTrue(Path(exp_out["questions_json"]).is_file())
            self.assertTrue(Path(exp_out["project_json"]).is_file())
            self.assertTrue(Path(exp_out["overview_grid"]).is_file())
            self.assertTrue(Path(exp_out["overview_fine_grid"]).is_file())
            self.assertTrue(Path(exp_out["crops_dir"]).is_dir())


if __name__ == "__main__":
    unittest.main()
