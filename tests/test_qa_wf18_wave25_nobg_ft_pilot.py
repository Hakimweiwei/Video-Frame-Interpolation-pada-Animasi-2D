"""
QA #248 wave 25 (wf#18) - independent offline checks for the no-BG fine-tune pilot
(package #250: character_bg_roi.py / losses_and_ema.py; package #261: 08e_run_dospem_nobg_ft_pilot.py).
Written by Claude1. No GPU, no ONNX download, no real pilot run, no image/video opened by an LLM:
only synthetic arrays in a TemporaryDirectory and CSV metadata of the real manifests (read-only).
"""

from __future__ import annotations

import csv
import hashlib
import importlib
import inspect
import os
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CENSUS = ROOT / "09_FIGURES" / "eda_v2_calib" / "corpus_color_hdr_census.csv"
TEST_V2 = ROOT / "04_TRIPLETS" / "v2" / "test_triplets_v2.csv"
TRAIN_V2 = ROOT / "04_TRIPLETS" / "v2" / "train_triplets_v2.csv"
CROPS = ROOT / "06_CHECKPOINTS" / "colab_v2_r3" / "train_v2_r3_crops_manifest.csv"
VAL_MAN = ROOT / "05_PATCHES_576_V2" / "val_1080p" / "val_manifest_v2.csv"
PILOT_DIR = ROOT / "08_VISUAL_COMPARISON" / "DOSPEM_PILOT_NOBG_FT"
DEMO_DIR = ROOT / "08_VISUAL_COMPARISON" / "DOSPEM_DEMO_KARAKTER_VS_BACKGROUND"
WATCHED = [ROOT / "scripts" / "08e_run_dospem_nobg_ft_pilot.py",
           ROOT / "scripts" / "vfi_v2" / "character_bg_roi.py",
           ROOT / "scripts" / "vfi_v2" / "losses_and_ema.py",
           CENSUS, TEST_V2, TRAIN_V2, CROPS, VAL_MAN]
MOD_08E = "scripts.08e_run_dospem_nobg_ft_pilot"
_BEFORE: dict = {}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _dir_state(d: Path):
    """(exists, sorted (relpath, size, mtime_ns)); never reads file contents."""
    if not d.exists():
        return (False, ())
    return (True, tuple(sorted((p.relative_to(d).as_posix(), p.stat().st_size, p.stat().st_mtime_ns)
                               for p in d.rglob("*") if p.is_file())))


def _csv(p: Path):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def setUpModule():
    for p in WATCHED:
        _BEFORE[p] = _sha(p)
    _BEFORE["pilot"] = _dir_state(PILOT_DIR)
    _BEFORE["demo"] = _dir_state(DEMO_DIR)


def tearDownModule():
    changed = [str(p) for p in WATCHED if _sha(p) != _BEFORE[p]]
    if _dir_state(PILOT_DIR) != _BEFORE["pilot"]:
        changed.append(str(PILOT_DIR))
    if _dir_state(DEMO_DIR) != _BEFORE["demo"]:
        changed.append(str(DEMO_DIR))
    if changed:
        raise AssertionError(f"QA suite mutated watched paths: {changed}")


def _m():
    return importlib.import_module(MOD_08E)


class _DummyDists:
    """Stand-in for DISTSMetric: records inputs, returns mean |pred-target| (unweighted)."""

    def __init__(self):
        self.calls = []

    def __call__(self, pred, target, require_grad=True):
        self.calls.append((pred.detach().clone(), target.detach().clone()))
        return (pred - target).abs().mean()


# --------------------------------------------------------------------------- lazy import / side effects
class TestLazyImportAndNoSideEffects(unittest.TestCase):
    def test_import_does_not_load_heavy_or_network_modules(self):
        code = ("import sys,importlib; sys.path.insert(0, r'%s'); importlib.import_module('%s');"
                "print(','.join(m for m in ('torch','onnxruntime','huggingface_hub','lpips') if m in sys.modules))"
                % (ROOT, MOD_08E))
        r = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=300)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        self.assertEqual(r.stdout.strip(), "", f"heavy modules loaded at import: {r.stdout.strip()}")

    def test_import_and_defaults_leave_output_dirs_untouched(self):
        m = _m()
        self.assertEqual(Path(m.DEFAULT_OUT_DIR), PILOT_DIR)
        self.assertEqual(_dir_state(PILOT_DIR), _BEFORE["pilot"])
        self.assertEqual(_dir_state(DEMO_DIR), _BEFORE["demo"])

    def test_locked_pilot_hyperparameters(self):
        m = _m()
        self.assertEqual((m.DEFAULT_TRAIN_N, m.DEFAULT_VAL_N, m.CROP_SIZE_PREP, m.SUBCROP_SIZE_TRAIN), (600, 240, 576, 512))
        self.assertEqual((m.DEFAULT_EPOCHS, m.DEFAULT_BATCH_SIZE, m.DEFAULT_SEED), (5, 4, 42))
        self.assertAlmostEqual(m.DEFAULT_TAU_ROUTE, 130.512)
        self.assertEqual((m.DEFAULT_LR_FLOW, m.DEFAULT_LR_HEAD), (3e-5, 3e-4))
        self.assertEqual(m.TRAIN_ARMS, ("ft_nobg", "ft_fullbg", "ft_char_weighted"))
        self.assertEqual(m.EVAL_ARMS[0], "pretrained")
        self.assertAlmostEqual(m.BG_ALPHA_THRESH, 0.1)


# --------------------------------------------------------------------------- package #250 math
class TestCharacterBgRoiV2(unittest.TestCase):
    def setUp(self):
        from scripts.vfi_v2 import character_bg_roi as cbr
        self.cbr = cbr

    def test_bg_roi_threshold_psnr_and_key_order(self):
        h, w = 32, 32
        gt = np.full((h, w, 3), 100, np.uint8)
        alpha = np.zeros((h, w), np.float32)
        alpha[:, 16:] = 1.0          # character: right half
        alpha[:, 12:16] = 0.3        # semi-transparent edge: neither char (>0.5) nor bg (<0.1)
        alpha[:, 8:12] = 0.05        # still background (< 0.1)
        pred = gt.copy()
        pred[:, :12] = 110           # error 10 only on true background
        r = self.cbr.compute_whole_and_roi_metrics(pred, gt, gt, gt, char_alpha_gt=alpha)
        self.assertEqual(list(r)[:8], ["whole_psnr", "whole_mae", "char_roi_psnr", "char_roi_mae", "char_roi_frac",
                                       "motion_roi_psnr", "motion_roi_mae", "motion_roi_frac"])
        self.assertEqual(list(r)[8:], ["bg_roi_psnr", "bg_roi_mae", "bg_roi_frac"])
        self.assertAlmostEqual(r["bg_roi_frac"], 12 / 32)
        self.assertAlmostEqual(r["bg_roi_psnr"], 20 * np.log10(255 / 10), places=4)
        self.assertAlmostEqual(r["bg_roi_mae"], 10.0, places=6)
        self.assertTrue(np.isinf(r["char_roi_psnr"]))
        none = self.cbr.compute_whole_and_roi_metrics(pred, gt, gt, gt, char_alpha_gt=None)
        self.assertTrue(all(np.isnan(none[k]) for k in ("bg_roi_psnr", "bg_roi_mae", "bg_roi_frac")))
        tiny = np.ones((h, w), np.float32)
        tiny[0, :5] = 0.0            # 5 bg px < min_roi_px
        t = self.cbr.compute_whole_and_roi_metrics(pred, gt, gt, gt, char_alpha_gt=tiny)
        self.assertTrue(np.isnan(t["bg_roi_psnr"]))
        self.assertAlmostEqual(t["bg_roi_frac"], 5 / (h * w))

    def test_area_jump_bounded_and_empty_mask_frames(self):
        full = np.ones((40, 50), np.float32)
        empty = np.zeros((40, 50), np.float32)
        r = self.cbr.compute_mask_temporal_flicker([full, empty, full, empty])
        self.assertEqual(r["empty_mask_frames"], 2)
        self.assertAlmostEqual(r["area_jump_p95_pct"], 100.0)
        half = full.copy()
        half[:20] = 0
        r2 = self.cbr.compute_mask_temporal_flicker([half, full])
        self.assertAlmostEqual(r2["area_jump_p95_pct"], 50.0)
        self.assertEqual(r2["empty_mask_frames"], 0)
        # dropout that produced 79,626,620 % under the old max(area,1) denominator
        dot = np.zeros((1080, 1920), np.float32)
        r3 = self.cbr.compute_mask_temporal_flicker([empty[:1, :1].repeat(1080, 0).repeat(1920, 1), dot + 1.0])
        self.assertLessEqual(r3["area_jump_p95_pct"], 100.0)


class TestVFILossSpatialWeight(unittest.TestCase):
    def setUp(self):
        import torch
        from scripts.vfi_v2.losses_and_ema import VFILoss
        self.torch = torch
        self.VFILoss = VFILoss
        g = torch.Generator().manual_seed(0)
        self.pred = torch.rand(2, 3, 64, 128, generator=g)
        self.tgt = torch.rand(2, 3, 64, 128, generator=g)

    def _loss(self, w=None):
        d = _DummyDists()
        crit = self.VFILoss(d, lambda_dists=0.5, lap_weight=0.25, lap_levels=3)
        total, parts = crit(self.pred, self.tgt, spatial_weight=w)
        return total, parts, d

    def test_none_and_any_constant_weight_equal_unweighted(self):
        _, p0, _ = self._loss(None)
        for w in (self.torch.ones(2, 1, 64, 128), self.torch.full((2, 64, 128), 7.5)):
            _, p, _ = self._loss(w)
            for k in ("charb", "lap", "dists", "total"):
                self.assertAlmostEqual(p[k], p0[k], places=5, msg=k)

    def test_weight_isolates_region_in_charbonnier_and_every_laplacian_band(self):
        torch = self.torch
        pred = self.tgt.clone()
        pred[..., :16] += 0.5        # error only in the left 16 columns
        w = torch.zeros(2, 1, 64, 128)
        w[..., 64:] = 1.0            # weight only on the right half
        d = _DummyDists()
        crit = self.VFILoss(d, lambda_dists=0.5, lap_weight=0.25, lap_levels=3)
        _, p = crit(pred, self.tgt, spatial_weight=w)
        _, p_u = crit(pred, self.tgt, spatial_weight=None)
        self.assertAlmostEqual(p["charb"], 1e-3, places=6)      # sqrt(0 + eps^2) * mean(normalized w)=1
        self.assertGreater(p_u["lap"], 1e-3)
        self.assertLess(p["lap"], 1e-6 + 1e-4 * p_u["lap"])
        self.assertAlmostEqual(p["dists"], p_u["dists"], places=6)  # DISTS never weighted
        # concentrating weight on the error region raises the weighted Charbonnier above unweighted
        w2 = torch.zeros(2, 1, 64, 128)
        w2[..., :16] = 1.0
        _, p2 = crit(pred, self.tgt, spatial_weight=w2)
        self.assertGreater(p2["charb"], 4 * p_u["charb"])

    def test_dists_receives_unmodified_tensors(self):
        w = self.torch.rand(2, 1, 64, 128) * 3
        _, _, d = self._loss(w)
        self.assertEqual(len(d.calls), 1)
        self.assertTrue(self.torch.equal(d.calls[0][0], self.pred))
        self.assertTrue(self.torch.equal(d.calls[0][1], self.tgt))

    def test_invalid_weights_rejected(self):
        torch = self.torch
        bad = [torch.full((2, 1, 64, 128), -1.0), torch.full((2, 1, 64, 128), float("nan")),
               torch.ones(2, 1, 32, 128), torch.ones(1, 1, 64, 128), torch.ones(2, 3, 64, 128)]
        for w in bad:
            with self.assertRaises(ValueError):
                self._loss(w)


# --------------------------------------------------------------------------- package #261: real manifests (read-only)
class TestPilotSamplingRealManifests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        m = _m()
        cls.m = m
        joined = m.join_train_manifests(_csv(CROPS), _csv(TRAIN_V2))
        cls.train = m.select_stratified_train_triplets(joined, n_high=300, n_low=300, max_per_clip=5, seed=42)
        cls.train2 = m.select_stratified_train_triplets(joined, n_high=300, n_low=300, max_per_clip=5, seed=42)
        cls.val_rows = _csv(VAL_MAN)
        cls.val = m.select_stratified_val_triplets(cls.val_rows, n_high=120, n_low=120, seed=42)
        cls.test_clips = {r["clip_id"] for r in _csv(TEST_V2)}
        census = _csv(CENSUS)
        cls.hdr_clips = {r["clip_id"] for r in census if "2084" in (r.get("color_transfer") or "").lower()
                         or "hlg" in (r.get("color_transfer") or "").lower()
                         or "b67" in (r.get("color_transfer") or "").lower()}
        cls.census_split = {r["clip_id"]: r.get("split", "") for r in census}

    def test_train_600_balanced_capped_and_deterministic(self):
        tr = self.train
        self.assertEqual(len(tr), 600)
        self.assertEqual(len({r["triplet_id"] for r in tr}), 600)
        c = Counter(r["motion_category"] for r in tr)
        self.assertEqual((c["High"], c["Low"]), (300, 300))
        self.assertLessEqual(max(Counter(r["clip_id"] for r in tr).values()), 5)
        self.assertEqual([r["triplet_id"] for r in tr], [r["triplet_id"] for r in self.train2])
        crop_ids = {r["triplet_id"] for r in _csv(CROPS)}
        self.assertTrue({r["triplet_id"] for r in tr} <= crop_ids, "pilot train must come from the clean crops manifest")

    def test_val_240_one_triplet_per_clip(self):
        v = self.val
        self.assertEqual(len(v), 240)
        c = Counter(r["motion_category"] for r in v)
        self.assertEqual((c["High"], c["Low"]), (120, 120))
        self.assertEqual(len({r["clip_id"] for r in v}), 240)
        val_ids = {r["triplet_id"] for r in self.val_rows}
        self.assertTrue({r["triplet_id"] for r in v} <= val_ids)

    def test_no_leakage_into_test_hdr_or_across_splits(self):
        tr_clips = {r["clip_id"] for r in self.train}
        va_clips = {r["clip_id"] for r in self.val}
        self.assertFalse(tr_clips & self.test_clips)
        self.assertFalse(va_clips & self.test_clips)
        self.assertFalse(tr_clips & va_clips)
        self.assertFalse(tr_clips & self.hdr_clips)
        self.assertFalse(va_clips & self.hdr_clips)
        self.assertEqual({self.census_split.get(c, "?").lower() for c in tr_clips}, {"train"})
        self.assertEqual({self.census_split.get(c, "?").lower() for c in va_clips}, {"val"})

    def test_val_frames_resolve_through_junction(self):
        m = self.m
        row = self.val[0]
        for k in ("frame_A_rel", "frame_B_rel", "frame_C_rel"):
            p = m.resolve_safe_relpath(ROOT, row[k])
            self.assertTrue(p.is_file(), p)
        vdir = ROOT / "05_PATCHES_576_V2" / "val_1080p"
        is_junc = getattr(os.path, "isjunction", lambda _p: False)(str(vdir))
        if is_junc:
            self.assertNotEqual(Path(os.path.realpath(vdir)).drive.upper(), "D:")

    def test_resolve_safe_relpath_rejects_traversal_and_absolute(self):
        m = self.m
        for bad in ("../x.png", "a/../../b.png", "a\\..\\b.png", "C:/x.png", "E:\\x.png", "/abs.png", "\\abs.png",
                    "~/x.png", ""):
            with self.assertRaises(ValueError, msg=bad):
                m.resolve_safe_relpath(ROOT, bad)
        self.assertEqual(m.resolve_safe_relpath(ROOT, "a\\b.png"), ROOT / "a" / "b.png")


# --------------------------------------------------------------------------- package #261: synthetic prep / RNG / bootstrap
class _FakeSeg:
    def __init__(self, alpha):
        self.alpha = alpha
        self.calls = 0

    def predict_alpha(self, frame):
        self.calls += 1
        return self.alpha.copy()


class TestPilotPrepCropAndCoverage(unittest.TestCase):
    def test_crop_is_native_576_and_frame_too_small_is_rejected(self):
        m = _m()
        h, w = 1080, 1920
        rng = np.random.default_rng(0)
        fa = np.zeros((h, w, 3), np.uint8)
        fb, fc = fa.copy(), fa.copy()
        alpha = np.zeros((h, w), np.float32)
        alpha[100:400, 1500:1800] = 1.0
        fb[100:400, 1500:1800] = rng.integers(0, 255, (300, 300, 3), dtype=np.uint8)
        x0, y0, src = m.compute_char_motion_crop_576(fa, fb, fc, alpha, alpha, alpha)
        self.assertEqual(src, "char_motion_centroid")
        self.assertTrue(0 <= x0 <= w - 576 and 0 <= y0 <= h - 576)
        self.assertEqual((x0, y0), (min(w - 576, 1650 - 288), max(0, 250 - 288)))
        small = np.zeros((500, 700, 3), np.uint8)
        with self.assertRaises(ValueError):
            m.compute_char_motion_crop_576(small, small, small, *(np.zeros((500, 700), np.float32),) * 3)
        src_prep = inspect.getsource(m.run_prep) + inspect.getsource(m.compute_char_motion_crop_576)
        self.assertNotIn("resize(", src_prep)
        self.assertNotIn("interpolate(", src_prep)

    def test_coverage_denominator_is_full_frame_silhouette(self):
        m = _m()
        h, w = 1080, 1920
        alpha = np.zeros((h, w), np.float32)
        alpha[100:900, 500:1300] = 1.0                    # 800x800 character, larger than the crop
        rng = np.random.default_rng(1)

        def decoder(_vp, idxs, _cr):
            out = {}
            for i in idxs:
                f = np.zeros((h, w, 3), np.uint8)
                f[100:900, 500:1300] = rng.integers(0, 255, (800, 800, 3), dtype=np.uint8)
                out[int(i)] = f
            return out

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            (td / "vid").mkdir()
            (td / "vid" / "c.mp4").write_bytes(b"\0")
            (td / "val").mkdir()
            from PIL import Image
            for k in "ABC":
                Image.fromarray(np.zeros((64, 64, 3), np.uint8)).save(td / "val" / f"V_{k}.png")
            crops = td / "crops.csv"
            tv2 = td / "tv2.csv"
            vman = td / "vman.csv"
            with open(crops, "w", newline="") as f:
                wr = csv.writer(f)
                wr.writerow(["triplet_id", "clip_id", "Series_Group_ID", "stratum_v2", "t_pts", "x0", "y0"])
                wr.writerow(["T_H", "CLIP_TR1", "FR", "s", "0.5", "0", "0"])
                wr.writerow(["T_L", "CLIP_TR1", "FR", "s", "0.5", "0", "0"])
            with open(tv2, "w", newline="") as f:
                wr = csv.writer(f)
                wr.writerow(["triplet_id", "idx_A", "idx_B", "idx_C", "motion_category", "video_path"])
                wr.writerow(["T_H", "0", "1", "2", "High", "vid/c.mp4"])
                wr.writerow(["T_L", "4", "5", "6", "Low", "vid/c.mp4"])
            with open(vman, "w", newline="") as f:
                wr = csv.writer(f)
                wr.writerow(["triplet_id", "clip_id", "Series_Group_ID", "idx_A", "idx_B", "idx_C", "t_pts",
                             "motion_category", "is_high_motion", "frame_A_rel", "frame_B_rel", "frame_C_rel"])
                for tid, mc in (("V_H", "High"), ("V_L", "Low")):
                    wr.writerow([tid, f"CLIP_{tid}", "FRV", 0, 1, 2, 0.5, mc, mc == "High",
                                 "val/V_A.png", "val/V_B.png", "val/V_C.png"])
            seg = _FakeSeg(alpha)
            out = td / "out"
            summ = m.run_prep(td, out, train_n=2, val_n=2, segmenter=seg, decode_clip_frames_fn=decoder,
                              train_crops_manifest=crops, train_triplets_v2=tv2, val_manifest_v2=vman)
            rows = _csv(out / "prep" / "train_pilot_manifest.csv")
            self.assertEqual(len(rows), 2)
            expect = 576 * 576 / (800 * 800)
            for r in rows:
                self.assertAlmostEqual(float(r["char_coverage_frac"]), expect, places=4)
                self.assertAlmostEqual(float(r["char_union_coverage_frac"]), expect, places=4)
                self.assertEqual(int(r["crop_size"]), 576)
            self.assertEqual(seg.calls, 6 + 2)               # 6 unique train frames + 2 val B frames
            self.assertEqual(summ["train_max_triplets_in_any_clip"], 2)
            self.assertFalse(PILOT_DIR.exists() and _dir_state(PILOT_DIR) != _BEFORE["pilot"])


class TestPilotArmsShareRng(unittest.TestCase):
    def test_three_arms_see_identical_crops_flips_and_reversal(self):
        import torch
        m = _m()
        with tempfile.TemporaryDirectory() as td:
            prep = Path(td)
            (prep / "c").mkdir()
            rng = np.random.default_rng(3)
            rows = []
            for i in range(3):
                row = {"triplet_id": f"T{i}", "t_pts": "0.25"}
                for k in "ABC":
                    m._save_image_atomic(rng.integers(0, 255, (48, 48, 3), dtype=np.uint8), prep / "c" / f"{i}{k}.png")
                    a = rng.random((48, 48)).astype(np.float32)
                    m._save_alpha_atomic(a, prep / "c" / f"{i}a{k}.png")
                    row[f"rel_{k}"] = f"c/{i}{k}.png"
                    row[f"alpha_{k}_rel"] = f"c/{i}a{k}.png"
                rows.append(row)
            ds = {arm: m.make_pilot_train_dataset(prep, rows, arm=arm, seed=42, subcrop_size=32)
                  for arm in m.TRAIN_ARMS}
            saw_reverse = False
            for epoch in range(4):
                for arm in ds.values():
                    arm.epoch = epoch
                for idx in range(3):
                    nb = ds["ft_nobg"][idx]
                    fb = ds["ft_fullbg"][idx]
                    cw = ds["ft_char_weighted"][idx]
                    for j in range(3):
                        self.assertTrue(torch.equal(fb[j], cw[j]))
                    self.assertEqual(float(fb[4]), float(cw[4]))
                    self.assertEqual(float(fb[4]), float(nb[4]))
                    saw_reverse |= abs(float(fb[4]) - 0.75) < 1e-6
                    self.assertTrue(torch.equal(fb[3], torch.ones_like(fb[3])))
                    self.assertTrue(torch.equal(nb[3], torch.ones_like(nb[3])))
                    # recover alpha_B from char weight, then check no-BG arm = full * alpha for every frame
                    alpha_b = (cw[3] - 1.0) / 2.0
                    self.assertTrue(torch.allclose(nb[1], fb[1] * alpha_b, atol=1e-6))
                    self.assertGreaterEqual(float(alpha_b.min()), 0.0)
                    self.assertLessEqual(float(alpha_b.max()), 1.0 + 1e-6)
            self.assertTrue(saw_reverse, "temporal reversal (t -> 1-t) never sampled in 12 draws")
        with self.assertRaises(ValueError):
            m.make_pilot_train_dataset(Path("."), [], arm="pretrained")

    def test_train_loop_reseeds_per_arm_and_uses_shared_epoch_order(self):
        src = inspect.getsource(_m().run_train)
        self.assertIn("_seed_everything(seed, device)", src)
        self.assertIn("manual_seed(int(seed) + epoch)", src)
        self.assertIn('use_spatial_weight = arm == "ft_char_weighted"', src)


class TestClipLevelPairedBootstrap(unittest.TestCase):
    def test_unit_is_clip_not_triplet(self):
        m = _m()
        rows = []
        # clip X: 3 triplets with diff 1; clip Y: 1 triplet with diff 7 -> clip mean 4.0 vs triplet mean 2.5
        for tid, cid, diff in (("x1", "X", 1.0), ("x2", "X", 1.0), ("x3", "X", 1.0), ("y1", "Y", 7.0)):
            rows.append({"arm": "pretrained", "triplet_id": tid, "clip_id": cid, "is_high_motion": "True",
                         "whole_psnr": 30.0})
            rows.append({"arm": "ft_nobg", "triplet_id": tid, "clip_id": cid, "is_high_motion": "True",
                         "whole_psnr": 30.0 + diff})
        out = m.compute_paired_bootstrap_table(rows, comparisons=(("ft_nobg", "pretrained"),),
                                               metrics=("whole_psnr",), n_bootstrap=200, seed=1)
        allrow = [r for r in out if r["split"] == "ALL"][0]
        self.assertEqual(allrow["unit"], "clip")
        self.assertEqual((allrow["n_pairs"], allrow["n_triplets"]), (2, 4))
        self.assertAlmostEqual(allrow["mean_diff"], 4.0)
        self.assertFalse([r for r in out if r["split"] == "LM"])


if __name__ == "__main__":
    unittest.main()
