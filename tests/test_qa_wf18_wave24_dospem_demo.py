"""
QA #248 wave 24 (wf#18) - offline checks for the advisor demo (character-only vs full frame).
Written by Claude1. No ONNX download, no real demo run, no image/video opened; only synthetic arrays,
CSV metadata and an ffprobe packet count on the three source clips.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CENSUS = ROOT / "09_FIGURES" / "eda_v2_calib" / "corpus_color_hdr_census.csv"
TEST_V2 = ROOT / "04_TRIPLETS" / "v2" / "test_triplets_v2.csv"
VAL_V2 = ROOT / "04_TRIPLETS" / "v2" / "val_triplets_v2.csv"
DEMO_DIR = ROOT / "08_VISUAL_COMPARISON" / "DOSPEM_DEMO_KARAKTER_VS_BACKGROUND"
WATCHED = [ROOT / "scripts" / "08d_build_dospem_bg_vs_full_demo.py",
           ROOT / "scripts" / "vfi_v2" / "character_bg_roi.py", CENSUS, TEST_V2]
_BEFORE: dict = {}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _demo_dir_state():
    """(exists, sorted (relpath, size, mtime_ns)) of the owner's demo output; never read file contents."""
    if not DEMO_DIR.exists():
        return (False, ())
    return (True, tuple(sorted((p.relative_to(DEMO_DIR).as_posix(), p.stat().st_size, p.stat().st_mtime_ns)
                               for p in DEMO_DIR.rglob("*") if p.is_file())))


def setUpModule():
    for p in WATCHED:
        _BEFORE[p] = _sha(p)
    _BEFORE["demo_dir"] = _demo_dir_state()


def tearDownModule():
    changed = [str(p) for p in WATCHED if _sha(p) != _BEFORE[p]]
    if _demo_dir_state() != _BEFORE["demo_dir"]:
        changed.append(str(DEMO_DIR))
    if changed:
        raise AssertionError(f"QA wave24 suite mutated files: {changed}")


class TestLazyImportAndScope(unittest.TestCase):
    def test_import_does_not_load_onnx_or_hub(self):
        code = ("import sys; sys.path.insert(0, r'%s'); import scripts.vfi_v2.character_bg_roi as m; "
                "import importlib; importlib.import_module('scripts.08d_build_dospem_bg_vs_full_demo'); "
                "bad=[k for k in ('onnxruntime','huggingface_hub') if k in sys.modules]; print(bad)") % ROOT
        r = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=300,
                           cwd=str(ROOT))
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        self.assertEqual(r.stdout.strip().splitlines()[-1], "[]")

    def test_demo_output_dir_left_for_owner(self):
        # The owner renders the demo himself; the folder may already exist from his run, but nothing in
        # this suite (imports, clip resolution, ffprobe) may create, delete or touch anything inside it.
        import importlib
        importlib.import_module("scripts.08d_build_dospem_bg_vs_full_demo")
        self.assertEqual(_demo_dir_state(), _BEFORE["demo_dir"])

    def test_default_clips_are_val_sdr_and_long_enough(self):
        import importlib
        d = importlib.import_module("scripts.08d_build_dospem_bg_vs_full_demo")
        self.assertEqual(sorted(c["clip_id"] for c in d.DEMO_CLIPS), ["CLIP_0400", "CLIP_1993", "CLIP_4613"])
        self.assertEqual(d.DEFAULT_MAX_FRAMES, 48)
        self.assertEqual(d.DEFAULT_OUT_DIR, DEMO_DIR)
        cen = pd.read_csv(CENSUS).set_index("clip_id")
        test_clips = set(pd.read_csv(TEST_V2, usecols=["clip_id"])["clip_id"])
        val_clips = set(pd.read_csv(VAL_V2, usecols=["clip_id"])["clip_id"])
        ffprobe = shutil.which("ffprobe")
        for c in d.DEMO_CLIPS:
            row = cen.loc[c["clip_id"]]
            self.assertEqual(row["split"], "val")
            self.assertEqual(row["franchise"], c["anime"])
            self.assertTrue(str(row["color_policy"]).startswith("sdr_bt709"))
            self.assertNotIn(c["clip_id"], test_clips)
            self.assertIn(c["clip_id"], val_clips)
            path, _ = d._resolve_clip_source(c, ROOT)
            self.assertEqual(path.resolve(), (ROOT / row["path"]).resolve())
            if ffprobe:
                n = int(subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-count_packets",
                                        "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)],
                                       capture_output=True, text=True, check=True).stdout.strip())
                self.assertGreaterEqual(n, int(c["start_frame"]) + d.DEFAULT_MAX_FRAMES, c["clip_id"])


class TestCharacterBgRoiMath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import scripts.vfi_v2.character_bg_roi as m
        cls.m = m
        rng = np.random.default_rng(0)
        cls.rng = rng

    def test_smith_blinn_roundtrip(self):
        m, rng = self.m, self.rng
        fg = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        alpha = np.zeros((64, 64), np.float32)
        alpha[16:48, 16:48] = 1.0
        alpha[8:16, 8:56] = 0.5
        cb = m.composite_on_canvas(fg, alpha, (0, 0, 0))
        cw = m.composite_on_canvas(fg, alpha, (255, 255, 255))
        fg2, a2 = m.extract_triangulated_matte(cb, cw)
        self.assertLess(float(np.abs(a2 - alpha).max()), 0.01)
        full = alpha == 1.0
        self.assertEqual(int(np.abs(fg2[full].astype(int) - fg[full]).max()), 0)

    def test_recomposite_modes(self):
        m, rng = self.m, self.rng
        a_img = rng.integers(0, 256, (48, 48, 3), dtype=np.uint8)
        c_img = rng.integers(0, 256, (48, 48, 3), dtype=np.uint8)
        fg = rng.integers(0, 256, (48, 48, 3), dtype=np.uint8)
        aa = np.zeros((48, 48), np.float32); aa[5:15, 5:15] = 1
        ac = np.zeros((48, 48), np.float32); ac[30:40, 30:40] = 1
        ab = np.zeros((48, 48), np.float32); ab[18:28, 18:28] = 1
        naive = m.recomposite_two_stage(fg, ab, a_img, c_img, aa, ac, mode="naive_hold_bg")
        np.testing.assert_array_equal(naive["hole_mask_u8"] > 0, np.maximum(aa, ac) > 0.25)
        np.testing.assert_array_equal(naive["bg_mid_u8"], a_img)  # baseline holds A's background
        inp = m.recomposite_two_stage(fg, ab, a_img, c_img, aa, ac, mode="inpaint_bg")
        self.assertTrue(np.all((inp["hole_mask_u8"] > 0) >= (naive["hole_mask_u8"] > 0)))  # dilated superset
        self.assertGreater(int((inp["hole_mask_u8"] > 0).sum()), int((naive["hole_mask_u8"] > 0).sum()))
        for r in (naive, inp):
            np.testing.assert_array_equal(r["composited_u8"][ab == 1], fg[ab == 1])
        with self.assertRaises(ValueError):
            m.recomposite_two_stage(fg, ab, a_img, c_img, aa, ac, mode="bogus")

    def test_whole_char_motion_metrics(self):
        m = self.m
        gt = np.full((32, 32, 3), 100, np.uint8)
        a = gt.copy(); c = gt.copy()
        a[0:8, 0:16] = 200  # 128 px differ from GT -> motion ROI
        r = m.compute_whole_and_roi_metrics(gt, gt, a, c, char_alpha_gt=None)
        self.assertEqual(r["whole_psnr"], float("inf"))
        self.assertEqual(r["whole_mae"], 0.0)
        self.assertTrue(np.isnan(r["char_roi_psnr"]) and np.isnan(r["char_roi_frac"]))
        self.assertAlmostEqual(r["motion_roi_frac"], 128 / 1024)
        pred = gt.copy(); pred[:] = 110  # uniform error of 10 levels
        alpha = np.zeros((32, 32), np.float32); alpha[16:, 16:] = 1.0
        r = m.compute_whole_and_roi_metrics(pred, gt, a, c, char_alpha_gt=alpha)
        want = 20 * np.log10(255 / 10)
        self.assertAlmostEqual(r["whole_psnr"], want, places=6)
        self.assertAlmostEqual(r["char_roi_psnr"], want, places=6)
        self.assertAlmostEqual(r["char_roi_frac"], 0.25)
        self.assertAlmostEqual(r["whole_mae"], 10.0)
        tiny = np.zeros((32, 32), np.float32); tiny[0, 0:10] = 1.0  # 10 px < min_roi_px
        r = m.compute_whole_and_roi_metrics(pred, gt, a, c, char_alpha_gt=tiny)
        self.assertTrue(np.isnan(r["char_roi_psnr"]))
        self.assertAlmostEqual(r["char_roi_frac"], 10 / 1024)

    def test_temporal_flicker(self):
        m = self.m
        base = np.zeros((20, 20), np.float32); base[5:15, 5:15] = 1
        same = m.compute_mask_temporal_flicker([base, base, base])
        self.assertEqual((same["adj_iou_median"], same["adj_iou_min"]), (1.0, 1.0))
        self.assertEqual(same["boundary_xor_mean"], 0.0)
        shifted = np.zeros_like(base); shifted[5:15, 10:20] = 1  # half overlap: IoU = 50/150
        r = m.compute_mask_temporal_flicker([base, shifted])
        self.assertAlmostEqual(r["adj_iou_min"], 50 / 150)
        self.assertAlmostEqual(r["boundary_xor_mean"], 100 / 400)
        empty = np.zeros_like(base)
        self.assertEqual(m.compute_mask_temporal_flicker([empty, empty])["adj_iou_min"], 1.0)
        with self.assertRaises(ValueError):
            m.compute_mask_temporal_flicker([base])

    def test_segmenter_injected_predict_fn_skips_onnx(self):
        m = self.m
        seg = m.AnimeCharacterSegmenter(predict_fn=lambda x: np.full(x.shape[:2], 0.7, np.float32))
        a = seg.predict_alpha(np.zeros((40, 60, 3), np.uint8))
        self.assertEqual(a.shape, (40, 60))
        self.assertEqual(a.dtype, np.float32)
        self.assertTrue(np.allclose(a, 0.7))
        self.assertNotIn("onnxruntime", sys.modules)


if __name__ == "__main__":
    unittest.main()
