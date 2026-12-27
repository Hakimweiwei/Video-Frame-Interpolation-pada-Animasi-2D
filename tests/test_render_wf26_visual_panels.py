"""Unit test offline CPU-only untuk `scripts/render_wf26_visual_panels.py`."""

from __future__ import annotations

import ast
import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import render_wf26_visual_panels as rv


class TestRenderWf26VisualPanels(unittest.TestCase):
    def test_lazy_import_no_torch_and_zero_prod_assert(self) -> None:
        cmd = [
            sys.executable,
            "-B",
            "-c",
            (
                "import sys; "
                f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
                "import scripts.render_wf26_visual_panels as m; "
                "print('TORCH_IN_MODULES=' + str('torch' in sys.modules))"
            ),
        ]
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=True)
        self.assertIn("TORCH_IN_MODULES=False", proc.stdout)

        src_path = REPO_ROOT / "scripts" / "render_wf26_visual_panels.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        assert_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        self.assertEqual(len(assert_nodes), 0, f"Ditemukan {len(assert_nodes)} statement assert di produksi")

    def test_assert_safe_visual_output_dir_blocks_wf26_and_frozen(self) -> None:
        bad_dirs = [
            Path("07_EVAL_RESULTS/wf26_precheck_multiscale_v4"),
            Path("07_EVAL_RESULTS/wf26_precheck_multiscale_v4_smoke"),
            Path("07_EVAL_RESULTS/wf25_precheck_flow_corr_v3"),
            Path("07_EVAL_RESULTS/m1_diag_anatomy_80"),
            Path("05_PATCHES_V3_NOBG/vis"),
            Path("06_CHECKPOINTS/vis"),
            Path("model/vis"),
            Path("07_EVAL_RESULTS/../wf26_visual_panels"),
        ]
        for bd in bad_dirs:
            with self.assertRaises(ValueError, msg=f"Seharusnya menolak {bd}"):
                rv.assert_safe_visual_output_dir(bd, data_root=REPO_ROOT)

        ok_dir = rv.assert_safe_visual_output_dir(rv.DEFAULT_OUT_DIR_REL, data_root=REPO_ROOT)
        self.assertEqual(ok_dir, (REPO_ROOT / rv.DEFAULT_OUT_DIR_REL).resolve())

    def test_load_manifest_rows_default_clips_and_rejects_g2_val_test(self) -> None:
        real_manifest = REPO_ROOT / rv.DEFAULT_MANIFEST_REL
        self.assertTrue(real_manifest.is_file(), f"Manifest nyata tidak ditemukan: {real_manifest}")

        # Seluruh 5 klip default wajib ada & steril di dev56_locked_manifest.csv
        rows = rv.load_manifest_rows_for_clips(real_manifest, rv.DEFAULT_CLIPS)
        self.assertEqual(len(rows), 5)
        self.assertEqual([r["clip_id"] for r in rows], list(rv.DEFAULT_CLIPS))

        # Klip hilang -> ValueError
        with self.assertRaises(ValueError):
            rv.load_manifest_rows_for_clips(real_manifest, ["CLIP_DOES_NOT_EXIST"])

        # Kontaminasi G2 & Val/Test -> ValueError
        with tempfile.TemporaryDirectory() as tmp:
            bad_csv = Path(tmp) / "bad_manifest.csv"
            with bad_csv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["triplet_id", "clip_id", "Series_Group_ID", "rel_A"])
                w.writeheader()
                w.writerow(
                    {
                        "triplet_id": "T_VIVY",
                        "clip_id": "CLIP_VIVY",
                        "Series_Group_ID": "VIVY",
                        "rel_A": "train/VIVY/a.webp",
                    }
                )
                w.writerow(
                    {
                        "triplet_id": "T_VAL",
                        "clip_id": "CLIP_CSM",
                        "Series_Group_ID": "CHAINSAW_MAN",
                        "rel_A": "val_1080p/CHAINSAW_MAN/a.webp",
                    }
                )
            with self.assertRaises(ValueError):
                rv.load_manifest_rows_for_clips(bad_csv, ["CLIP_VIVY"])
            with self.assertRaises(ValueError):
                rv.load_manifest_rows_for_clips(bad_csv, ["CLIP_CSM"])

    def test_find_densest_damaged_crop_box_selects_peak_region(self) -> None:
        mask = np.zeros((1080, 1920), dtype=bool)
        mask[400:650, 900:1150] = True
        x0, y0, size = rv.find_densest_damaged_crop_box(mask, crop_size=512)
        self.assertEqual(size, 512)
        # Kotak 512x512 terpilih wajib mencakup seluruh klaster 250x250
        self.assertLessEqual(x0, 900)
        self.assertGreaterEqual(x0 + size, 1150)
        self.assertLessEqual(y0, 400)
        self.assertGreaterEqual(y0 + size, 650)

    def test_render_wf26_visual_panels_mock_e2e_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "vis_out"
            rc = rv.main(
                [
                    "--data-root",
                    str(REPO_ROOT),
                    "--clips",
                    "CLIP_4414,CLIP_4359",
                    "--out-dir",
                    str(out_dir),
                    "--device",
                    "cpu",
                    "--dry-run-mock",
                ]
            )
            self.assertEqual(rc, 0)

            summary_path = out_dir / "render_summary.json"
            self.assertTrue(summary_path.is_file())
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["n_clips_rendered"], 2)
            self.assertTrue(summary["dry_run_mock"])

            for cid in ("CLIP_4414", "CLIP_4359"):
                panel_p = out_dir / f"panel_3x3_{cid}.png"
                zoom_p = out_dir / f"zoom512_{cid}.png"
                self.assertTrue(panel_p.is_file())
                self.assertTrue(zoom_p.is_file())
                with Image.open(panel_p) as im:
                    self.assertEqual(im.size, (1920, 1080))
                with Image.open(zoom_p) as im:
                    self.assertGreater(im.size[0], 0)
                    self.assertGreater(im.size[1], 0)

                mp4_p = out_dir / f"motion_{cid}.mp4"
                gif_p = out_dir / f"motion_{cid}.gif"
                self.assertTrue(mp4_p.is_file() or gif_p.is_file())
                motion_file = mp4_p if mp4_p.is_file() else gif_p
                self.assertGreater(motion_file.stat().st_size, 0)

                frames_dir = out_dir / "frames" / cid
                for key, _ in rv.PANEL_3X3_ORDER:
                    fp = frames_dir / f"{key}.png"
                    self.assertTrue(fp.is_file(), f"Frame {fp} tidak ditemukan")

    def test_motion_pingpong_falls_back_to_gif_when_mp4_unavailable(self) -> None:
        dummy_img = np.full((32, 32, 3), 0.4, dtype=np.float32)
        images = {k: dummy_img for k, _ in rv.PANEL_3X3_ORDER}

        class _FailWriter:
            def isOpened(self) -> bool:
                return False

            def release(self) -> None:
                return None

        with tempfile.TemporaryDirectory() as tmp:
            mp4_target = Path(tmp) / "motion_TEST.mp4"
            with mock.patch("cv2.VideoWriter", return_value=_FailWriter()):
                out_path, fmt = rv.render_motion_pingpong(images, mp4_target, fps=4, n_cycles=2, tile_hw=(64, 64))
            self.assertEqual(fmt, "gif")
            self.assertEqual(out_path.suffix, ".gif")
            self.assertTrue(out_path.is_file())
            self.assertGreater(out_path.stat().st_size, 0)
            self.assertFalse(mp4_target.exists())


if __name__ == "__main__":
    unittest.main()
