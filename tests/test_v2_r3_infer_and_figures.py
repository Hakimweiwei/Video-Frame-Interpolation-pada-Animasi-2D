"""
Read-only verification tests for Wave 13 (Stage 08 v2 inference, Stage 09 v2 figures,
Stage 00..09 v2 runbook, and cross-stage Stage 06->07->09 contract compatibility).

Strictly zero mutations inside the repository: all dynamic runs execute inside
`tempfile.TemporaryDirectory`.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable

FROZEN_TEST_CSV = ROOT / "04_TRIPLETS" / "v2" / "test_triplets_v2.csv"
FROZEN_TEST_SHA256 = "adb481e377127d7fb824596a7efd4b04303f95010fbf07dc4a39b37290133108"

STAGE08_SCRIPT = ROOT / "scripts" / "08_test_inference_v2_r3.py"
STAGE09_SCRIPT = ROOT / "scripts" / "09_make_figures_v2_r3.py"
STAGE06_SCRIPT = ROOT / "scripts" / "06_evaluate_v2_r3.py"
STAGE07_SCRIPT = ROOT / "scripts" / "07_statistics_v2_r3.py"
RUNBOOK_MD = ROOT / "scripts" / "README_URUTAN_RUN_V2.md"
ROOT_README_MD = ROOT / "README_STRUKTUR_PROYEK.md"
FIG_DIR = ROOT / "09_FIGURES" / "v2_r3"

EXPECTED_PRETRAIN_FIGS = [
    "fig01_v2_dataset_split_and_hdr_curation.png",
    "fig02_v2_stage_a_c1_c2_ablation_progression.png",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class TestV2R3InferAndFigures(unittest.TestCase):
    def test_deliverables_exist_and_pretrain_figures_only(self) -> None:
        for p in (STAGE08_SCRIPT, STAGE09_SCRIPT, RUNBOOK_MD, ROOT_README_MD):
            self.assertTrue(p.is_file(), f"Missing deliverable: {p}")

        self.assertTrue(FIG_DIR.is_dir(), f"Missing figure directory: {FIG_DIR}")
        actual_files = sorted(p.name for p in FIG_DIR.iterdir())
        self.assertEqual(
            actual_files,
            EXPECTED_PRETRAIN_FIGS,
            f"09_FIGURES/v2_r3 must contain ONLY fig01 & fig02 pre-Colab; found {actual_files}",
        )

        for fname in EXPECTED_PRETRAIN_FIGS:
            fp = FIG_DIR / fname
            self.assertGreater(fp.stat().st_size, 50_000, f"PNG suspiciously small: {fp}")
            with Image.open(fp) as im:
                w, h = im.size
                self.assertGreaterEqual(w, 1500, f"{fname} width too small: {w}")
                self.assertGreaterEqual(h, 900, f"{fname} height too small: {h}")
                self.assertIn(im.mode, ("RGB", "RGBA"))
                dpi = im.info.get("dpi")
                self.assertIsNotNone(dpi, f"{fname} missing DPI metadata")
                self.assertGreaterEqual(dpi[0], 299.0, f"{fname} DPI < 300: {dpi}")

    def test_frozen_test_manifest_sha256_intact(self) -> None:
        self.assertTrue(FROZEN_TEST_CSV.is_file())
        self.assertEqual(_sha256(FROZEN_TEST_CSV), FROZEN_TEST_SHA256)

    def test_stage08_inference_smoke_zero_mutation(self) -> None:
        pre_figs = sorted(p.name for p in FIG_DIR.iterdir())
        out_v2_exists_before = (ROOT / "11_TEST_OUTPUT" / "v2_r3").exists()

        proc = subprocess.run(
            [PY, "-B", str(STAGE08_SCRIPT), "--smoke"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )
        doc = json.loads(proc.stdout)
        self.assertTrue(doc["smoke_ok"])
        runs = doc["runs"]
        self.assertIn("pre_adaptive_nohead__native_interp__x2", runs)
        self.assertIn("r3_pilot_mvp__native_interp__x4", runs)
        self.assertIn("r3_pilot_mvp__held_frame_infill__x2", runs)

        self.assertEqual(runs["pre_adaptive_nohead__native_interp__x2"]["frames_out"], 19)
        self.assertGreaterEqual(runs["pre_adaptive_nohead__native_interp__x2"]["scene_cuts_guarded"], 1)
        self.assertEqual(runs["r3_pilot_mvp__native_interp__x4"]["frames_out"], 37)
        self.assertGreaterEqual(runs["r3_pilot_mvp__native_interp__x4"]["scene_cuts_guarded"], 1)
        self.assertEqual(runs["r3_pilot_mvp__held_frame_infill__x2"]["frames_out"], 10)
        self.assertGreaterEqual(runs["r3_pilot_mvp__held_frame_infill__x2"]["held_slots_filled"], 3)
        self.assertGreaterEqual(runs["r3_pilot_mvp__held_frame_infill__x2"]["scene_cuts_guarded"], 1)

        self.assertEqual(sorted(p.name for p in FIG_DIR.iterdir()), pre_figs)
        self.assertEqual((ROOT / "11_TEST_OUTPUT" / "v2_r3").exists(), out_v2_exists_before)

    def test_stage09_figures_smoke_all_6_zero_mutation(self) -> None:
        proc = subprocess.run(
            [PY, "-B", str(STAGE09_SCRIPT), "--smoke"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )
        doc = json.loads(proc.stdout)
        self.assertTrue(doc["smoke_ok"])
        self.assertEqual(doc["n_figures"], 6)
        self.assertGreater(doc["markdown_bytes"], 600)
        for name, meta in doc["figures"].items():
            self.assertGreaterEqual(meta["width"], 1500, f"{name} width")
            self.assertGreaterEqual(meta["height"], 900, f"{name} height")
            self.assertGreater(meta["bytes"], 50_000, f"{name} bytes")

        # Confirm zero repo mutation in 09_FIGURES/v2_r3
        self.assertEqual(sorted(p.name for p in FIG_DIR.iterdir()), EXPECTED_PRETRAIN_FIGS)

    def test_stage09_consumes_real_stage06_07_smoke_contract(self) -> None:
        if not (STAGE06_SCRIPT.is_file() and STAGE07_SCRIPT.is_file()):
            self.skipTest("Stage 06/07 scripts not present yet")

        import os
        sys.path.insert(0, str(ROOT / "08_VISUAL_COMPARISON" / "stage_c_prep"))
        from prepare_val600_raft_and_pilot_cache import resolve_ffmpeg_exe

        env = os.environ.copy()
        ffmpeg_dir = str(Path(resolve_ffmpeg_exe()).resolve().parent)
        env["PATH"] = ffmpeg_dir + os.pathsep + env.get("PATH", "")

        with tempfile.TemporaryDirectory(prefix="vfi_e2e_06_07_09_") as tmp:
            tdir = Path(tmp)
            eval_dir = tdir / "eval"
            figs_dir = tdir / "figs"

            subprocess.run(
                [PY, "-B", str(STAGE06_SCRIPT), "--smoke", "--out-dir", str(eval_dir)],
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=180,
                check=True,
            )
            subprocess.run(
                [PY, "-B", str(STAGE07_SCRIPT), "--smoke", "--eval-dir", str(eval_dir)],
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=180,
                check=True,
            )
            subprocess.run(
                [
                    PY, "-B", str(STAGE09_SCRIPT),
                    "--eval-dir", str(eval_dir),
                    "--out-dir", str(figs_dir),
                    "--history-csv", str(tdir / "missing_history.csv"),
                ],
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=180,
                check=True,
            )

            for fname in (
                "fig01_v2_dataset_split_and_hdr_curation.png",
                "fig02_v2_stage_a_c1_c2_ablation_progression.png",
                "fig04_v2_rq1_test_methods_and_bootstrap_ci.png",
                "fig05_v2_per_franchise_and_unseen_consistency.png",
                "fig06_v2_rq2_motion_edge_3x3_and_400px_regime.png",
            ):
                fp = figs_dir / fname
                self.assertTrue(fp.is_file(), f"Missing Stage 09 output from real 06->07 smoke: {fname}")
                with Image.open(fp) as im:
                    self.assertGreaterEqual(im.size[0], 1500)
                    self.assertGreaterEqual(im.size[1], 900)

            md_p = figs_dir / "BAB4_V2_R3_TABLES_AND_SUMMARY.md"
            self.assertTrue(md_p.is_file())
            md_txt = md_p.read_text(encoding="utf-8")
            self.assertIn("summary_metrics_all_methods_v2.csv", md_txt)
            self.assertIn("statistical_tests_rq1_v2.csv", md_txt)
            self.assertIn("test_reference_only", md_txt)
            self.assertIn("Probe Kasar IFNet.block0 (<400 px vs >=400 px, skala input A→C)", md_txt)
            self.assertIn("val_1080p", md_txt)
            self.assertIn("BT.709", md_txt)

    def test_stage09_data_root_and_dynamic_50epoch_fig03(self) -> None:
        with tempfile.TemporaryDirectory(prefix="vfi_stage09_50ep_") as tmp:
            tdir = Path(tmp)
            hist_csv = tdir / "training_history_v2_r3.csv"
            figs_dir = tdir / "figs_50ep"

            rows = [
                "epoch,model,val_loss,PSNR,HM_PSNR,LM_PSNR,DISTS,HM_DISTS,LPIPS_720p,HM_LPIPS,LM_LPIPS",
                "0,pre_s10,0.4100,23.970,17.220,27.640,0.2770,0.3910,0.2170,0.3354,0.1529",
                "0,pre_adaptive_nohead,0.4050,24.000,17.270,27.640,0.2760,0.3890,0.2160,0.3327,0.1526",
            ]
            for ep in range(1, 51):
                frac = ep / 50.0
                # Dip lowest at epoch 44
                hm_lp = 0.3320 - 0.0110 * frac + (0.0015 if ep > 44 else 0.0)
                if ep == 44:
                    hm_lp = 0.3195
                rows.append(
                    f"{ep},r3_ema,{0.400 - 0.045 * frac:.5f},{24.00 + 0.18 * frac:.4f},"
                    f"{17.27 + 0.24 * frac:.4f},{27.64 - 0.02 * frac:.4f},"
                    f"{0.274 - 0.018 * frac:.5f},{0.385 - 0.028 * frac:.5f},"
                    f"{0.215 - 0.008 * frac:.5f},{hm_lp:.5f},{0.152 - 0.002 * frac:.5f}"
                )
            hist_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")

            subprocess.run(
                [
                    PY, "-B", str(STAGE09_SCRIPT),
                    "--data-root", str(ROOT),
                    "--history-csv", str(hist_csv),
                    "--eval-dir", str(tdir / "missing_eval"),
                    "--out-dir", str(figs_dir),
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=120,
                check=True,
            )

            fig03 = figs_dir / "fig03_v2_r3_20epoch_training_convergence.png"
            self.assertTrue(fig03.is_file(), "fig03 missing for 50-epoch synthetic history")
            with Image.open(fig03) as im:
                self.assertGreaterEqual(im.size[0], 1500)
                self.assertGreaterEqual(im.size[1], 900)

            md_txt = (figs_dir / "BAB4_V2_R3_TABLES_AND_SUMMARY.md").read_text(encoding="utf-8")
            self.assertIn("Konvergensi Training 50 Epoch", md_txt)
            self.assertIn("**Epoch 44**", md_txt)

        self.assertEqual(sorted(p.name for p in FIG_DIR.iterdir()), EXPECTED_PRETRAIN_FIGS)

    def test_runbook_and_readme_cover_stage00_to_09_and_legacy_separation(self) -> None:
        rb = RUNBOOK_MD.read_text(encoding="utf-8")
        for token in (
            "Stage 00", "Stage 01", "Stage 02", "Stage 04", "Stage 05",
            "Stage 06", "Stage 07", "Stage 08", "Stage 09",
            "45.103 / 8.935 / 8.938",
            "HISTORIS BEKU",
            "val_1080p",
            "zscale` BT.709",
            "00b_sakuga_scanner.py", "01_preflight_video.py",
            "02c_build_stage02_v2_manifests.py", "04c_pack_colab_v2_r3.py",
            "04d_pack_colab_v2_test_eval.py",
            "05_train_rife_v2_r3.py", "Pipeline_VFI Animasi 2D.ipynb",
            "colab_train_runner_v2_r3.ipynb",
            "EPOCHS = 50", "--required-epochs 50",
            "06_evaluate_v2_r3.py", "07_statistics_v2_r3.py",
            "08_test_inference_v2_r3.py", "08b_build_all_methods_video_showcase.py",
            "08c_extract_best_comparison_frame_by_method.py",
            "09_make_figures_v2_r3.py",
            FROZEN_TEST_SHA256,
            # Separate legacy/destructive v1 section
            "02_preprocessing.py", "03_split_dataset.py", "04_make_patches.py",
            "05_train_rife.py", "06_evaluate.py", "07_statistics.py",
            "08_test_inference.py", "09_make_figures.py",
        ):
            self.assertIn(token, rb, f"Runbook missing token: {token}")

        s08_src = STAGE08_SCRIPT.read_text(encoding="utf-8")
        self.assertIn("weights_only=True", s08_src)
        self.assertIn("strict=True", s08_src)
        self.assertIn("mod._run_fixed_scale(a, c, t_tensor, routed)", s08_src)

        rm = ROOT_README_MD.read_text(encoding="utf-8")
        for token in (
            "README_URUTAN_RUN_V2.md",
            "ALL_METHODS_VIDEO_SHOWCASE",
            "Pipeline_VFI Animasi 2D.ipynb",
            "colab_train_runner_v2_r3.ipynb",
            "04d_pack_colab_v2_test_eval.py",
            "06_evaluate_v2_r3.py",
            "07_statistics_v2_r3.py",
            "08_test_inference_v2_r3.py",
            "09_make_figures_v2_r3.py",
        ):
            self.assertIn(token, rm, f"Root README missing token: {token}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
