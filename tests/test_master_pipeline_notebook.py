"""
Read-only verification tests for `Pipeline_VFI Animasi 2D.ipynb` (50-epoch clean-crop
pipeline, Val-1200 BT.709, dynamic manifest checks, live Popen streaming, clean human
prose, NTFS hardlink preservation, and Linux Colab portability of `08b`, `08c`, `09`).

Strictly zero mutations inside the repository.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable

MASTER_NB = ROOT / "Pipeline_VFI Animasi 2D.ipynb"
UPLOAD_NB = ROOT / "12_UPLOAD_KE_GOOGLE_DRIVE" / "VFI_Animasi_2D" / "Pipeline_VFI Animasi 2D.ipynb"
SCRIPT_08B = ROOT / "scripts" / "08b_build_all_methods_video_showcase.py"
SCRIPT_08C = ROOT / "scripts" / "08c_extract_best_comparison_frame_by_method.py"
SCRIPT_09 = ROOT / "scripts" / "09_make_figures_v2_r3.py"
FROZEN_TEST_SHA256 = "adb481e377127d7fb824596a7efd4b04303f95010fbf07dc4a39b37290133108"


def _cell_src(cell: dict) -> str:
    return "".join(cell.get("source", []))


def _cell_stdout(cell: dict) -> str:
    parts = []
    for out in cell.get("outputs", []):
        if out.get("output_type") == "stream":
            parts.append("".join(out.get("text", [])))
    return "".join(parts)


def _count_png_outputs(cell: dict) -> int:
    return sum(
        1
        for out in cell.get("outputs", [])
        if out.get("output_type") == "display_data" and "image/png" in out.get("data", {})
    )


class TestMasterPipelineNotebook(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_text = MASTER_NB.read_text(encoding="utf-8")
        cls.nb = json.loads(cls.raw_text)
        cls.by_id = {c["id"]: c for c in cls.nb["cells"]}

    def test_notebook_valid_nbformat_ast_hardlink_and_clean_prose(self) -> None:
        self.assertTrue(MASTER_NB.is_file(), f"Missing master notebook: {MASTER_NB}")
        self.assertEqual(self.nb.get("nbformat"), 4)
        self.assertGreaterEqual(self.nb.get("nbformat_minor", 0), 5)
        self.assertGreaterEqual(len(self.nb["cells"]), 18)

        if UPLOAD_NB.is_file():
            self.assertTrue(
                os.path.samefile(MASTER_NB, UPLOAD_NB),
                "Pipeline_VFI Animasi 2D.ipynb must keep its NTFS hardlink to 12_UPLOAD_KE_GOOGLE_DRIVE",
            )

        for forbidden in (
            "_legacy_v1",
                        "Susunan A",
            "Opsi 2",
            "resep O1",
            "gerbang C3",
            "Pilot C1",
        ):
            self.assertNotIn(forbidden, self.raw_text, f"Forbidden internal/legacy token in notebook: {forbidden}")

        code_cells = [c for c in self.nb["cells"] if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 12)
        for c in code_cells:
            src = _cell_src(c)
            try:
                ast.parse(src)
            except SyntaxError as exc:
                self.fail(f"SyntaxError in cell {c.get('id')}: {exc}")

    def test_chapters_control_flags_clean_ckpt_dir_and_cpu_safety(self) -> None:
        md_cells = [_cell_src(c) for c in self.nb["cells"] if c.get("cell_type") == "markdown"]
        joined_md = "\n".join(md_cells)
        positions = []
        for ch in ("## Bab 1", "## Bab 2", "## Bab 3", "## Bab 4", "## Bab 5", "## Bab 6", "## Bab 7"):
            pos = joined_md.find(ch)
            self.assertNotEqual(pos, -1, f"Missing chapter heading: {ch}")
            positions.append(pos)
        self.assertEqual(positions, sorted(positions), "Bab 1..7 must appear in order")

        ctrl_src = _cell_src(self.by_id["nb-control"])
        for token in (
            "EPOCHS = 50",
            "RUN_EDA = True",
            "RUN_TRAINING = True",
            "RUN_TEST_EVAL_AND_STATS = False",
            "RUN_VIDEO_SHOWCASE_AND_FIGURES = False",
            "REQUIRE_DAGSHUB = False",
            "AUTO_DISCONNECT = True",
            "checkpoints_v2_r3_clean",
            "def run_live(",
            "subprocess.Popen(",
            "stdout=subprocess.PIPE",
            "stderr=subprocess.STDOUT",
            FROZEN_TEST_SHA256,
        ):
            self.assertIn(token, ctrl_src, f"Control cell missing: {token}")

        # Top control cell MUST remain 100% CPU-safe for supervision
        self.assertNotIn("torch.cuda.is_available", ctrl_src)
        self.assertIn("torch.cuda.is_available()", _cell_src(self.by_id["bab5-train"]))
        self.assertIn("torch.cuda.is_available()", _cell_src(self.by_id["bab6-eval-run"]))

    def test_prepopulated_outputs_bab1_to_bab5_val1200_and_refs(self) -> None:
        for cid in (
            "nb-control",
            "bab1-audit",
            "bab2-audit",
            "bab3-audit",
            "bab4-eda",
            "bab5-ablation-preview",
            "bab6-eval-display",
            "bab7-gallery-and-refs",
        ):
            c = self.by_id[cid]
            self.assertIsNotNone(c.get("execution_count"), f"Cell {cid} missing execution_count")
            self.assertGreater(len(c.get("outputs", [])), 0, f"Cell {cid} missing pre-populated outputs")
            self.assertFalse(
                [o for o in c.get("outputs", []) if o.get("output_type") == "error"],
                f"Cell {cid} contains error output",
            )

        for gpu_cid in ("bab5-train", "bab6-eval-run", "bab7-run-showcase-and-figs", "bab7-autodisconnect"):
            self.assertEqual(len(self.by_id[gpu_cid].get("outputs", [])), 0, f"GPU cell {gpu_cid} should start clean")

        b1 = _cell_stdout(self.by_id["bab1-audit"])
        self.assertIn("5,392", b1)
        self.assertIn("17", b1)

        b2 = _cell_stdout(self.by_id["bab2-audit"])
        self.assertIn(FROZEN_TEST_SHA256, b2)
        self.assertIn("45103", b2)
        self.assertIn("8935", b2)
        self.assertIn("8938", b2)

        b3 = _cell_stdout(self.by_id["bab3-audit"])
        self.assertIn("1,200 triplet | 775 klip", b3)
        for mname in (
            "colab_v2_r3_bundle_manifest.json",
            "colab_v2_code_and_eda_manifest.json",
            "colab_v2_test_eval_bundle_manifest.json",
        ):
            self.assertIn(f"[Manifest OK] {mname}", b3)

        self.assertGreaterEqual(_count_png_outputs(self.by_id["bab4-eda"]), 3)
        self.assertGreaterEqual(_count_png_outputs(self.by_id["bab5-ablation-preview"]), 1)
        self.assertIn("130.512", _cell_stdout(self.by_id["bab5-ablation-preview"]))

        b7 = _cell_stdout(self.by_id["bab7-gallery-and-refs"])
        self.assertIn("22 artikel", b7)
        self.assertIn("4 berkas", b7)
        self.assertIn("Detail metode,rumus dan refrensi.md", b7)

    def test_dynamic_manifest_live_popen_workers4_and_cli_contracts(self) -> None:
        all_code = "\n".join(_cell_src(c) for c in self.nb["cells"] if c.get("cell_type") == "code")
        for token in (
            "vfi_colab_v2_r3.tar",
            "colab_v2_r3_bundle_manifest.json",
            "vfi_colab_v2_code_and_eda.tar",
            "colab_v2_code_and_eda_manifest.json",
            "vfi_colab_v2_test_eval.tar",
            "colab_v2_test_eval_bundle_manifest.json",
            'filter="data"',
            "forbid_test_triplets=True",
            "overlay=True",
            "os.link(mp4, dst)",
            "--required-epochs",
            "06_evaluate_v2_r3.py",
            "07_statistics_v2_r3.py",
            "08b_build_all_methods_video_showcase.py",
            "08c_extract_best_comparison_frame_by_method.py",
            "09_make_figures_v2_r3.py",
            "--data-root",
            "Detail metode,rumus dan refrensi.md",
        ):
            self.assertIn(token, all_code, f"Notebook code missing contract token: {token}")

        # Bab 5 must read Train/Val counts dynamically from manifest, pass --workers 4, and use run_live
        b5_tr = _cell_src(self.by_id["bab5-train"])
        self.assertNotIn("133770", b5_tr)
        self.assertIn('tmeta["train_triplets"]', b5_tr)
        self.assertIn('tmeta["val_triplets"]', b5_tr)
        self.assertIn('"--workers", "4"', b5_tr)
        self.assertIn("run_live(cmd_train", b5_tr)

        # Bab 6 uses run_live + --data-root & --eval-dir (never --v2-dir)
        b6_run = _cell_src(self.by_id["bab6-eval-run"])
        self.assertNotIn("--v2-dir", b6_run)
        self.assertIn('"--data-root", str(eval_root)', b6_run)
        self.assertIn('"--eval-dir", str(EVAL_OUT_DIR)', b6_run)
        self.assertIn("run_live(cmd_06", b6_run)
        self.assertIn("run_live(cmd_07", b6_run)

        # Bab 7 uses run_live & syncs Detail metode,rumus dan refrensi.md
        b7_run = _cell_src(self.by_id["bab7-run-showcase-and-figs"])
        self.assertIn("run_live(cmd_08b", b7_run)
        self.assertIn("run_live(cmd_08c", b7_run)
        self.assertIn("run_live(cmd_09", b7_run)
        self.assertIn("Detail metode,rumus dan refrensi.md", b7_run)

        # Verify flush_and_unmount always executes BEFORE runtime.unassign
        disc_src = _cell_src(self.by_id["bab7-autodisconnect"])
        idx_flush = disc_src.find("flush_and_unmount()")
        idx_unassign = disc_src.find("unassign()")
        self.assertGreater(idx_flush, -1)
        self.assertGreater(idx_unassign, idx_flush)

    def test_scripts_08b_08c_09_linux_colab_portability_and_help(self) -> None:
        for script in (SCRIPT_08B, SCRIPT_08C, SCRIPT_09):
            src = script.read_text(encoding="utf-8")
            self.assertIn("--data-root", src, f"{script.name} missing --data-root")
            self.assertNotIn("C:\\Users\\", src, f"{script.name} still has hardcoded Windows user path")

            proc = subprocess.run(
                [PY, "-B", str(script), "--help"],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=60,
                check=True,
            )
            self.assertIn("--data-root", proc.stdout, f"{script.name} --help missing --data-root")

        s08b = SCRIPT_08B.read_text(encoding="utf-8")
        s08c = SCRIPT_08C.read_text(encoding="utf-8")
        self.assertNotIn("\nfrom prepare_val600_raft_and_pilot_cache", s08b)
        self.assertNotIn("from prepare_val600_raft_and_pilot_cache", s08c)
        self.assertIn("DejaVuSans", s08c)


if __name__ == "__main__":
    unittest.main(verbosity=2)
