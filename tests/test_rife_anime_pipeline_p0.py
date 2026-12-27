"""
Offline CPU unit tests for `scripts/rife_anime_pipeline_p0.py` (Paket #268 / P0 M-Pipe).

Strict guarantees:
  - 100% CPU offline, zero GPU/CUDA calls.
  - Real-asset tests are strictly read-only (CPU torch.load on pretrained/FT checkpoints,
    BT.709 ffmpeg encode->decode round-trip strictly inside `tempfile.TemporaryDirectory`).
  - Zero mutations to repository files.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import rife_anime_pipeline_p0 as p0

# Locked deterministic 1080p Train-only pair list (0 Val/Test clips) for eval-cuts CLI regression.
LOCKED_1080P_TRAIN_PAIRS = (
    {
        "pair_id": "eval_reg_solo_4169_4301",
        "split": "eval",
        "category": "same_series_cut",
        "label": "hard_cut",
        "clip0": "SOLO_LEVELING/CLIP_4169.mp4",
        "idx0": 2,
        "prev0": 1,
        "clip1": "SOLO_LEVELING/CLIP_4301.mp4",
        "idx1": 2,
        "next1": 3,
    },
    {
        "pair_id": "eval_reg_ktr_3335_3290",
        "split": "eval",
        "category": "same_series_cut",
        "label": "hard_cut",
        "clip0": "KATSUGEKI_TOUKEN_RANBU/CLIP_3335.mp4",
        "idx0": -1,
        "prev0": -2,
        "clip1": "KATSUGEKI_TOUKEN_RANBU/CLIP_3290.mp4",
        "idx1": 0,
        "next1": 1,
    },
    {
        "pair_id": "eval_reg_solo_4075_jjk_3238",
        "split": "eval",
        "category": "cross_series_cut",
        "label": "hard_cut",
        "clip0": "SOLO_LEVELING/CLIP_4075.mp4",
        "idx0": -1,
        "prev0": -2,
        "clip1": "JUJUTSU_KAISEN/CLIP_3238.mp4",
        "idx1": 0,
        "next1": 1,
    },
    {
        "pair_id": "calib_reg_aku_0035_0022",
        "split": "calib",
        "category": "same_series_cut",
        "label": "hard_cut",
        "clip0": "AKUDAMA_DRIVE/CLIP_0035.mp4",
        "idx0": -1,
        "prev0": -2,
        "clip1": "AKUDAMA_DRIVE/CLIP_0022.mp4",
        "idx1": 0,
        "next1": 1,
    },
    {
        "pair_id": "eval_same_vivy_4902_4965",
        "split": "eval",
        "category": "same_series_cut",
        "label": "hard_cut",
        "clip0": "VIVY/CLIP_4902.mp4",
        "idx0": 2,
        "prev0": 1,
        "clip1": "VIVY/CLIP_4965.mp4",
        "idx1": 2,
        "next1": 3,
    },
    {
        "pair_id": "eval_cross_solo_vivy",
        "split": "eval",
        "category": "cross_series_cut",
        "label": "hard_cut",
        "clip0": "SOLO_LEVELING/CLIP_4169.mp4",
        "idx0": 2,
        "prev0": 1,
        "clip1": "VIVY/CLIP_4902.mp4",
        "idx1": 2,
        "next1": 3,
    },
    {
        "pair_id": "eval_cross_wb_solo",
        "split": "eval",
        "category": "cross_series_cut",
        "label": "hard_cut",
        "clip0": "WIND_BREAKER/CLIP_5280.mp4",
        "idx0": 2,
        "prev0": 1,
        "clip1": "SOLO_LEVELING/CLIP_4301.mp4",
        "idx1": 2,
        "next1": 3,
    },
    {
        "pair_id": "calib_same_aku_0001_0064",
        "split": "calib",
        "category": "same_series_cut",
        "label": "hard_cut",
        "clip0": "AKUDAMA_DRIVE/CLIP_0001.mp4",
        "idx0": 2,
        "prev0": 1,
        "clip1": "AKUDAMA_DRIVE/CLIP_0064.mp4",
        "idx1": 2,
        "next1": 3,
    },
    {
        "pair_id": "eval_adj_solo_4169",
        "split": "eval",
        "category": "adj_noncut",
        "label": "normal",
        "clip0": "SOLO_LEVELING/CLIP_4169.mp4",
        "idx0": 1,
        "prev0": 0,
        "clip1": "SOLO_LEVELING/CLIP_4169.mp4",
        "idx1": 2,
        "next1": 3,
    },
    {
        "pair_id": "eval_adj_vivy_4902",
        "split": "eval",
        "category": "adj_noncut",
        "label": "normal",
        "clip0": "VIVY/CLIP_4902.mp4",
        "idx0": 1,
        "prev0": 0,
        "clip1": "VIVY/CLIP_4902.mp4",
        "idx1": 2,
        "next1": 3,
    },
    {
        "pair_id": "eval_ac_wb_5280",
        "split": "eval",
        "category": "ac_noncut",
        "label": "normal",
        "clip0": "WIND_BREAKER/CLIP_5280.mp4",
        "idx0": 1,
        "prev0": 0,
        "clip1": "WIND_BREAKER/CLIP_5280.mp4",
        "idx1": 3,
        "next1": 4,
    },
    {
        "pair_id": "calib_adj_aku_0001",
        "split": "calib",
        "category": "adj_noncut",
        "label": "normal",
        "clip0": "AKUDAMA_DRIVE/CLIP_0001.mp4",
        "idx0": 1,
        "prev0": 0,
        "clip1": "AKUDAMA_DRIVE/CLIP_0001.mp4",
        "idx1": 2,
        "next1": 3,
    },
    {
        "pair_id": "calib_ac_aku_0064",
        "split": "calib",
        "category": "ac_noncut",
        "label": "normal",
        "clip0": "AKUDAMA_DRIVE/CLIP_0064.mp4",
        "idx0": 1,
        "prev0": 0,
        "clip1": "AKUDAMA_DRIVE/CLIP_0064.mp4",
        "idx1": 3,
        "next1": 4,
    },
    {
        "pair_id": "eval_flash_solo_4169_add",
        "split": "eval",
        "category": "flash_control",
        "label": "flash",
        "clip0": "SOLO_LEVELING/CLIP_4169.mp4",
        "idx0": 1,
        "prev0": 0,
        "clip1": "SOLO_LEVELING/CLIP_4169.mp4",
        "idx1": 2,
        "next1": 3,
        "flash_mode": "global_add",
    },
    {
        "pair_id": "eval_flash_vivy_4902_whiteout",
        "split": "eval",
        "category": "flash_control",
        "label": "flash",
        "clip0": "VIVY/CLIP_4902.mp4",
        "idx0": 1,
        "prev0": 0,
        "clip1": "VIVY/CLIP_4902.mp4",
        "idx1": 2,
        "next1": 3,
        "flash_mode": "near_whiteout",
    },
    {
        "pair_id": "calib_flash_aku_0001_exp",
        "split": "calib",
        "category": "flash_control",
        "label": "flash",
        "clip0": "AKUDAMA_DRIVE/CLIP_0001.mp4",
        "idx0": 1,
        "prev0": 0,
        "clip1": "AKUDAMA_DRIVE/CLIP_0001.mp4",
        "idx1": 2,
        "next1": 3,
        "flash_mode": "local_explosion",
    },
    {
        "pair_id": "synth_low_contrast_10_31",
        "split": "synthetic",
        "category": "low_contrast_cut",
        "label": "hard_cut",
        "synth_pair": "rgb_10_31",
    },
)
LOCKED_1080P_TRAIN_PAIRS_SHA256 = "6ad8f54cfc136fed41ef8882a051b000e98b3f075966436073dcebce03a58803"


def _make_anime_scene_a(h: int = 128, w: int = 192, shift_x: int = 0) -> np.ndarray:
    """Synthetic cel-shaded anime frame A: cool blue sky + dark building silhouette + orange character."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # Sky gradient (cool blue)
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    img[..., 0] = np.clip(30 + 35 * ys, 0, 255).astype(np.uint8)
    img[..., 1] = np.clip(60 + 50 * ys, 0, 255).astype(np.uint8)
    img[..., 2] = np.clip(140 + 60 * ys, 0, 255).astype(np.uint8)
    # Static background rooftops with dark outlines
    img[int(h * 0.68):, :, :] = (32, 36, 52)
    img[int(h * 0.68) - 2:int(h * 0.68) + 1, :, :] = (10, 10, 14)
    img[int(h * 0.45):int(h * 0.68), 10:48, :] = (44, 48, 66)
    img[int(h * 0.45):int(h * 0.68), 140:182, :] = (40, 44, 62)
    # High-contrast moving character block with sharp black cel-outline
    cx = max(20, min(w - 40, 72 + shift_x))
    cy = int(h * 0.30)
    img[cy:cy + 46, cx:cx + 30, :] = (230, 145, 55)
    img[cy:cy + 2, cx:cx + 30, :] = (12, 12, 12)
    img[cy + 44:cy + 46, cx:cx + 30, :] = (12, 12, 12)
    img[cy:cy + 46, cx:cx + 2, :] = (12, 12, 12)
    img[cy:cy + 46, cx + 28:cx + 30, :] = (12, 12, 12)
    # Diagonal sword lineart
    for k in range(36):
        yy = cy + 6 + k
        xx = cx + 26 + (k // 2)
        if 0 <= yy < h and 0 <= xx < w - 2:
            img[yy, xx:xx + 2, :] = (240, 240, 245)
    return img


def _make_anime_scene_b(h: int = 128, w: int = 192, variant: int = 0) -> np.ndarray:
    """Completely different scene (hard cut): warm sunset/forest palette + orthogonal diagonal layout."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    if variant % 2 == 0:
        # Warm crimson/gold sunset with vertical pillars
        img[..., 0] = np.clip(185 + 50 * xs, 0, 255).astype(np.uint8)
        img[..., 1] = np.clip(75 + 40 * (1.0 - xs), 0, 255).astype(np.uint8)
        img[..., 2] = np.clip(35 + 20 * xs, 0, 255).astype(np.uint8)
        for px in (24, 88, 152):
            img[8:h - 8, px:px + 14, :] = (55, 22, 28)
            img[8:h - 8, px:px + 2, :] = (15, 8, 10)
        # Bright yellow circle on opposite side
        yy, xx = np.ogrid[:h, :w]
        mask = (yy - 34) ** 2 + (xx - 150) ** 2 <= 22 ** 2
        img[mask] = (250, 225, 90)
    else:
        # Dark emerald cavern with sharp diagonal bright beams
        img[..., 0] = 18
        img[..., 1] = 85
        img[..., 2] = 55
        yy, xx = np.ogrid[:h, :w]
        stripe = ((yy * 2 + xx) % 28) < 7
        img[stripe] = (140, 220, 120)
        img[12:44, 18:90, :] = (210, 60, 150)
    return img


def _make_global_flash(base: np.ndarray, boost: int = 105) -> np.ndarray:
    """In-shot global flash: strong luminance spike preserving underlying cel lineart/structure."""
    return np.clip(base.astype(np.int32) + int(boost), 0, 255).astype(np.uint8)


def _make_local_explosion(base: np.ndarray) -> np.ndarray:
    """In-shot localized bright explosion covering ~25% of frame with bright core while rest of shot stays intact."""
    out = base.copy().astype(np.float32)
    h, w = out.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((yy - int(h * 0.48)) ** 2 + (xx - int(w * 0.50)) ** 2)
    r_core = float(min(h, w) * 0.26)
    r_outer = float(min(h, w) * 0.42)
    alpha = np.clip((r_outer - dist) / max(r_outer - r_core, 1.0), 0.0, 1.0)[..., None]
    glow = np.array([255.0, 245.0, 215.0], dtype=np.float32)
    out = out * (1.0 - alpha) + glow * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def _make_smear_frame(base: np.ndarray) -> np.ndarray:
    """Simulated heavy horizontal motion smear (strong high-freq edge collapse + high MAD)."""
    shifted = np.roll(base, shift=28, axis=1).astype(np.float32)
    acc = np.zeros_like(shifted)
    for dx in range(-32, 33, 2):
        acc += np.roll(shifted, shift=dx, axis=1)
    acc /= 33.0
    # Add classic horizontal speed-blur wash
    acc = 0.85 * acc + 0.15 * np.mean(acc, axis=1, keepdims=True)
    return np.clip(acc, 0, 255).astype(np.uint8)


class RecordingMockInterpolator:
    """Deterministic linear-blend mock interpolator that records every call (t, shape)."""

    def __init__(self) -> None:
        self.calls: List[Tuple[float, Tuple[int, ...]]] = []

    def __call__(self, f0: np.ndarray, f1: np.ndarray, t: float) -> np.ndarray:
        self.calls.append((float(t), tuple(f0.shape)))
        out = (1.0 - float(t)) * f0.astype(np.float32) + float(t) * f1.astype(np.float32)
        return np.clip(np.round(out), 0, 255).astype(np.uint8)


class TestRifeAnimePipelineP0(unittest.TestCase):
    def test_01_default_flags(self) -> None:
        """Hard-cut guard defaults to True; all experimental opt-in flags default to False."""
        cfg = p0.PipelineConfig()
        self.assertTrue(cfg.hard_cut_guard)
        self.assertFalse(cfg.enable_on_twos_dedup)
        self.assertFalse(cfg.enable_flash_fallback)
        self.assertFalse(cfg.enable_smear_fallback)
        self.assertEqual(cfg.multiplier, 2)
        self.assertIsNone(cfg.slow_fps)

        parser = p0.build_arg_parser()
        args = parser.parse_args(["render", "--input", "in.mp4", "--output", "out.mp4"])
        self.assertTrue(args.hard_cut_guard)
        self.assertFalse(args.enable_on_twos_dedup)
        self.assertFalse(args.enable_flash_fallback)
        self.assertFalse(args.enable_smear_fallback)
        self.assertEqual(args.multiplier, 2)
        self.assertIsNone(args.slow_fps)

        args_no_guard = parser.parse_args(["render", "--input", "in.mp4", "--output", "out.mp4", "--no-hard-cut-guard"])
        self.assertFalse(args_no_guard.hard_cut_guard)

    def test_02_hard_cut_exact_nearest_hold_zero_blending(self) -> None:
        """On a hard cut, pipeline holds exact nearest frame (f0 for t<=0.5, f1 for t>0.5) with 0 morphing."""
        fa = _make_anime_scene_a(shift_x=0)
        fb = _make_anime_scene_b(variant=0)

        det = p0.HardCutDetector()
        dec = det.detect(fa, fb)
        self.assertTrue(dec.is_hard_cut, msg=f"Expected hard cut, got {dec}")
        self.assertFalse(dec.is_flash)

        for mult in (2, 3, 4):
            mock = RecordingMockInterpolator()
            seq = np.stack([fa, fb], axis=0)
            out, tel = p0.render_frame_sequence(
                seq,
                interpolator=mock,
                input_fps=24.0,
                config=p0.PipelineConfig(multiplier=mult),
                detector=det,
            )
            self.assertEqual(len(mock.calls), 0, msg="Interpolator must NOT be called across a hard cut")
            self.assertEqual(tel["hard_cuts_held"], mult - 1)
            self.assertEqual(tel["interpolated_frames"], 0)
            self.assertEqual(out.shape[0], mult + 1)

            for k in range(1, mult):
                t_val = float(k) / float(mult)
                expected = fa if t_val <= 0.5 else fb
                self.assertTrue(
                    np.array_equal(out[k], expected),
                    msg=f"mult={mult}, k={k} (t={t_val}) must be exact nearest frame, not blended",
                )

    def test_03_in_shot_flash_interpolated_and_cut_to_white_held(self) -> None:
        """In-shot global flash & local explosion are interpolated by default; cut-to-white is a hard cut (held)."""
        det = p0.HardCutDetector()
        f0 = _make_anime_scene_a(shift_x=0)
        f_global_flash = _make_global_flash(_make_anime_scene_a(shift_x=4), boost=110)
        f_local_exp = _make_local_explosion(_make_anime_scene_a(shift_x=4))
        f_white_cut = np.full_like(f0, 248)

        for name, f1 in (("global_flash", f_global_flash), ("local_explosion", f_local_exp)):
            dec = det.detect(f0, f1)
            self.assertFalse(dec.is_hard_cut, msg=f"{name} must NOT be classified as hard_cut: {dec}")
            self.assertTrue(dec.is_flash, msg=f"{name} should be tagged is_flash=True: {dec}")

            # Default config (enable_flash_fallback=False): must still interpolate!
            mock = RecordingMockInterpolator()
            out, tel = p0.render_frame_sequence(
                np.stack([f0, f1], axis=0),
                interpolator=mock,
                config=p0.PipelineConfig(multiplier=2),
                detector=det,
            )
            self.assertEqual(tel["hard_cuts_held"], 0)
            self.assertEqual(tel["flash_fallbacks_triggered"], 0)
            self.assertEqual(tel["interpolated_frames"], 1)
            self.assertEqual(len(mock.calls), 1)
            self.assertEqual(out.shape[0], 3)

        # Cut to uniform white frame MUST be classified as hard_cut (NOT flash) and held without blending
        dec_white = det.detect(f0, f_white_cut)
        self.assertTrue(dec_white.is_hard_cut, msg=f"cut_to_white must be hard_cut=True: {dec_white}")
        self.assertFalse(dec_white.is_flash, msg=f"cut_to_white must NOT be flash: {dec_white}")
        mock_white = RecordingMockInterpolator()
        out_white, tel_white = p0.render_frame_sequence(
            np.stack([f0, f_white_cut], axis=0),
            interpolator=mock_white,
            config=p0.PipelineConfig(multiplier=2),
            detector=det,
        )
        self.assertEqual(tel_white["hard_cuts_held"], 1)
        self.assertEqual(tel_white["interpolated_frames"], 0)
        self.assertEqual(len(mock_white.calls), 0)
        self.assertTrue(np.array_equal(out_white[1], f0))

        # Opt-in --enable-flash-fallback: holds nearest frame on genuine in-shot flash
        mock_opt = RecordingMockInterpolator()
        out_opt, tel_opt = p0.render_frame_sequence(
            np.stack([f0, f_global_flash], axis=0),
            interpolator=mock_opt,
            config=p0.PipelineConfig(multiplier=2, enable_flash_fallback=True),
            detector=det,
        )
        self.assertEqual(tel_opt["flash_fallbacks_triggered"], 1)
        self.assertEqual(tel_opt["interpolated_frames"], 0)
        self.assertTrue(np.array_equal(out_opt[1], f0))

    def test_04_opt_in_on_twos_dedup_vs_default_cadence(self) -> None:
        """Default keeps on-2s/on-3s cadence untouched; opt-in interpolates across unique spans with multi-t."""
        rng = np.random.default_rng(42)
        k0 = _make_anime_scene_a(shift_x=0)
        k1 = _make_anime_scene_a(shift_x=10)
        k2 = _make_anime_scene_a(shift_x=20)

        # Add subtle film grain (+/- 1 level) to held duplicates to verify grain-resistant 8x8 pooling
        def _grain(img: np.ndarray) -> np.ndarray:
            noise = rng.integers(-1, 2, size=img.shape, dtype=np.int16)
            return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # 6 frames: [K0, K0_g, K1, K1_g, K1_g, K2] -> spans of length 2 and 3
        seq = np.stack([k0, _grain(k0), k1, _grain(k1), _grain(k1), k2], axis=0)

        # Default (enable_on_twos_dedup=False)
        mock_def = RecordingMockInterpolator()
        out_def, tel_def = p0.render_frame_sequence(
            seq,
            interpolator=mock_def,
            config=p0.PipelineConfig(multiplier=2, enable_on_twos_dedup=False),
        )
        self.assertEqual(out_def.shape[0], 11)
        self.assertEqual(tel_def["on_twos_spans"], 0)
        self.assertEqual(tel_def["on_twos_spans_detected"], 2)
        self.assertEqual(tel_def["total_pairs"], 5)
        self.assertEqual(tel_def["interpolated_frames"], 5)

        # Opt-in (enable_on_twos_dedup=True, multiplier=2)
        mock_dedup = RecordingMockInterpolator()
        out_dedup, tel_dedup = p0.render_frame_sequence(
            seq,
            interpolator=mock_dedup,
            config=p0.PipelineConfig(multiplier=2, enable_on_twos_dedup=True),
        )
        self.assertEqual(out_dedup.shape[0], 11)
        self.assertEqual(tel_dedup["on_twos_spans"], 2)
        self.assertEqual(tel_dedup["total_pairs"], 2)
        # Span 2*2 -> 3 substeps (0.25, 0.5, 0.75); Span 3*2 -> 5 substeps (1/6..5/6) => 8 interpolated frames
        self.assertEqual(tel_dedup["interpolated_frames"], 8)
        ts = [round(c[0], 6) for c in mock_dedup.calls]
        expected_ts = [round(x, 6) for x in (0.25, 0.5, 0.75, 1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6)]
        self.assertEqual(ts, expected_ts)

    def test_05_smear_fallback_opt_in_only(self) -> None:
        """Smear frames are interpolated by default and only held when --enable-smear-fallback is True."""
        f0 = _make_anime_scene_b(variant=1)
        f_smear = _make_smear_frame(f0)
        det = p0.HardCutDetector()
        dec = det.detect(f0, f_smear)
        self.assertFalse(dec.is_hard_cut)
        self.assertTrue(dec.is_smear, msg=f"Expected smear detection on heavily smeared frame: {dec}")

        mock_def = RecordingMockInterpolator()
        _, tel_def = p0.render_frame_sequence(
            np.stack([f0, f_smear], axis=0),
            interpolator=mock_def,
            config=p0.PipelineConfig(multiplier=2, enable_smear_fallback=False),
            detector=det,
        )
        self.assertEqual(tel_def["smear_fallbacks_triggered"], 0)
        self.assertEqual(tel_def["interpolated_frames"], 1)

        mock_opt = RecordingMockInterpolator()
        out_opt, tel_opt = p0.render_frame_sequence(
            np.stack([f0, f_smear], axis=0),
            interpolator=mock_opt,
            config=p0.PipelineConfig(multiplier=2, enable_smear_fallback=True),
            detector=det,
        )
        self.assertEqual(tel_opt["smear_fallbacks_triggered"], 1)
        self.assertEqual(tel_opt["interpolated_frames"], 0)
        self.assertTrue(np.array_equal(out_opt[1], f0))

    def test_06_multipliers_2x_3x_4x_and_slow_fps_timing(self) -> None:
        """Verify exact frame count, multi-t timesteps, and output FPS/timestamps for 2x, 3x, 4x, and slow-fps."""
        seq = np.stack([_make_anime_scene_a(shift_x=i * 4) for i in range(5)], axis=0)
        in_fps = 24.0

        expected_t_map = {
            2: [0.5],
            3: [1.0 / 3.0, 2.0 / 3.0],
            4: [0.25, 0.5, 0.75],
        }
        for mult, exp_ts in expected_t_map.items():
            mock = RecordingMockInterpolator()
            out, tel = p0.render_frame_sequence(
                seq,
                interpolator=mock,
                input_fps=in_fps,
                config=p0.PipelineConfig(multiplier=mult),
            )
            exp_n = (5 - 1) * mult + 1
            self.assertEqual(out.shape[0], exp_n)
            self.assertEqual(tel["output_frames"], exp_n)
            self.assertAlmostEqual(tel["output_fps"], in_fps * mult, places=5)
            self.assertEqual(tel["interpolated_frames"], 4 * (mult - 1))
            got_ts = [round(c[0], 6) for c in mock.calls]
            self.assertEqual(got_ts, [round(x, 6) for x in exp_ts] * 4)
            stamps = p0.compute_output_timestamps(exp_n, tel["output_fps"])
            self.assertEqual(len(stamps), exp_n)
            self.assertAlmostEqual(stamps[-1], (exp_n - 1) / (in_fps * mult), places=6)

        # Slow-motion option: 3x frames played back at 24.0 fps
        mock_slow = RecordingMockInterpolator()
        out_slow, tel_slow = p0.render_frame_sequence(
            seq,
            interpolator=mock_slow,
            input_fps=24.0,
            config=p0.PipelineConfig(multiplier=3, slow_fps=24.0),
        )
        self.assertEqual(out_slow.shape[0], 13)
        self.assertAlmostEqual(tel_slow["output_fps"], 24.0, places=5)
        self.assertEqual(tel_slow["slow_fps"], 24.0)
        stamps_slow = p0.compute_output_timestamps(13, tel_slow["output_fps"])
        self.assertAlmostEqual(stamps_slow[-1], 12.0 / 24.0, places=6)

    def test_07_eval_cuts_subcommand_metrics(self) -> None:
        """eval-cuts CLI computes cut_recall=1.0 and flash_false_positive_rate=0.0 on synthetic labeled set."""
        with tempfile.TemporaryDirectory(prefix="p0_eval_cuts_") as tmp:
            td = Path(tmp)
            a0 = _make_anime_scene_a(shift_x=0)
            a1 = _make_anime_scene_a(shift_x=6)
            b0 = _make_anime_scene_b(variant=0)
            b1 = _make_anime_scene_b(variant=1)
            fl_global = _make_global_flash(a1, boost=110)
            fl_local = _make_local_explosion(a1)
            fl_white = np.full_like(a0, 248)

            def _save(name: str, arr: np.ndarray) -> str:
                p = td / name
                Image.fromarray(arr, mode="RGB").save(p)
                return name

            f_a0 = _save("a0.png", a0)
            f_a1 = _save("a1.png", a1)
            f_b0 = _save("b0.png", b0)
            f_b1 = _save("b1.png", b1)
            f_fg = _save("fg.png", fl_global)
            f_fl = _save("fl.png", fl_local)
            f_fw = _save("fw.png", fl_white)

            csv_manifest = td / "cuts_manifest.csv"
            with csv_manifest.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["pair_id", "frame0_path", "frame1_path", "label"])
                w.writeheader()
                w.writerow({"pair_id": "cut_1", "frame0_path": f_a0, "frame1_path": f_b0, "label": "hard_cut"})
                w.writerow({"pair_id": "cut_2", "frame0_path": f_b0, "frame1_path": f_b1, "label": "hard_cut"})
                w.writerow({"pair_id": "cut_3", "frame0_path": f_b1, "frame1_path": f_a1, "label": "hard_cut"})
                w.writerow({"pair_id": "cut_white", "frame0_path": f_a0, "frame1_path": f_fw, "label": "hard_cut"})
                w.writerow({"pair_id": "flash_global", "frame0_path": f_a0, "frame1_path": f_fg, "label": "flash"})
                w.writerow({"pair_id": "flash_local", "frame0_path": f_a0, "frame1_path": f_fl, "label": "flash"})
                w.writerow({"pair_id": "norm_1", "frame0_path": f_a0, "frame1_path": f_a1, "label": "normal"})

            out_json = td / "eval_cuts_report.json"
            rc = p0.main(["eval-cuts", "--manifest", str(csv_manifest), "--out-json", str(out_json)])
            self.assertEqual(rc, 0)
            self.assertTrue(out_json.is_file())
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(rep["total_pairs"], 7)
            self.assertEqual(rep["n_hard_cut"], 4)
            self.assertEqual(rep["n_flash"], 2)
            self.assertEqual(rep["cut_recall"], 1.0)
            self.assertEqual(rep["flash_false_positive_rate"], 0.0)
            self.assertEqual(rep["normal_false_positive_rate"], 0.0)
            self.assertEqual(rep["overall_precision"], 1.0)
            self.assertEqual(rep["overall_f1"], 1.0)

    def test_08_end_to_end_dry_run_mock_render_and_telemetry(self) -> None:
        """Dry-run video render with mock interpolator in TemporaryDirectory verifies MP4 + JSON telemetry."""
        with tempfile.TemporaryDirectory(prefix="p0_dry_run_") as tmp:
            td = Path(tmp)
            in_mp4 = td / "input_clip.mp4"
            out_mp4 = td / "output_clip.mp4"
            tel_json = td / "telemetry.json"

            # 6 frames: A0 -> A1 (motion) -> A_flash (in-shot flash) -> A2 (motion) -> B0 (HARD CUT) -> B0_shift (motion)
            a0 = _make_anime_scene_a(shift_x=0)
            a1 = _make_anime_scene_a(shift_x=4)
            a_flash = _make_global_flash(_make_anime_scene_a(shift_x=8), boost=105)
            a2 = _make_anime_scene_a(shift_x=12)
            b0 = _make_anime_scene_b(variant=0)
            b1 = np.roll(b0, shift=3, axis=1)
            src = np.stack([a0, a1, a_flash, a2, b0, b1], axis=0)

            mock = RecordingMockInterpolator()
            encoded_meta: dict = {}

            def _mock_probe(_p: Path) -> dict:
                return {
                    "width": int(src.shape[2]),
                    "height": int(src.shape[1]),
                    "fps": 24.0,
                    "color_range": "tv",
                    "nb_frames": int(src.shape[0]),
                    "has_audio": False,
                }

            def _mock_decode(_p: Path, _info: dict, _mf: int) -> np.ndarray:
                return src.copy()

            def _mock_encode(frames: np.ndarray, out_p: Path, fps_out: float, crf: int, _aud) -> None:
                encoded_meta["shape"] = tuple(frames.shape)
                encoded_meta["fps_out"] = float(fps_out)
                encoded_meta["crf"] = int(crf)
                out_p.write_bytes(b"MOCK_MP4_CONTAINER")

            tel = p0.render_video_file(
                input_path=in_mp4,
                output_path=out_mp4,
                config=p0.PipelineConfig(multiplier=3, slow_fps=24.0),
                interpolator=mock,
                telemetry_path=tel_json,
                probe_fn=_mock_probe,
                decode_fn=_mock_decode,
                encode_fn=_mock_encode,
            )

            self.assertTrue(out_mp4.is_file())
            self.assertTrue(tel_json.is_file())
            saved = json.loads(tel_json.read_text(encoding="utf-8"))

            required_keys = (
                "total_pairs",
                "hard_cuts_held",
                "on_twos_spans",
                "interpolated_frames",
                "p95_pair_latency_ms",
                "p95_latency_ms",
                "latency_unit",
                "peak_vram_mib",
            )
            for k in required_keys:
                self.assertIn(k, saved, msg=f"Missing required telemetry key: {k}")

            self.assertEqual(saved["latency_unit"], "ms_per_pair")
            self.assertEqual(saved["p95_pair_latency_ms"], saved["p95_latency_ms"])

            self.assertEqual(saved["total_pairs"], 5)
            self.assertEqual(saved["hard_cuts_held"], 2)  # 1 hard cut x (3 - 1) substeps
            self.assertEqual(saved["interpolated_frames"], 8)  # 4 non-cut pairs x 2 substeps
            self.assertEqual(saved["on_twos_spans"], 0)
            self.assertEqual(saved["peak_vram_mib"], 0.0)
            self.assertGreaterEqual(saved["p95_latency_ms"], 0.0)
            self.assertEqual(saved["output_frames"], 16)
            self.assertEqual(tel["output_frames"], 16)
            self.assertEqual(encoded_meta["shape"], (16, 128, 192, 3))
            self.assertAlmostEqual(encoded_meta["fps_out"], 24.0, places=5)

    def test_09_checkpoint_loader_flownet_and_module_prefixes_strict(self) -> None:
        """Loader updates IFNet weights for `flownet.` (08f) and `module.` (pretrained) prefixes and rejects bad ckpts."""
        import torch
        from model.IFNet_HDv3 import IFNet

        with tempfile.TemporaryDirectory(prefix="p0_ckpt_strict_") as tmp:
            td = Path(tmp)
            ref_model = IFNet().cpu().eval()
            with torch.no_grad():
                for idx, (_, param) in enumerate(ref_model.state_dict().items()):
                    if param.is_floating_point():
                        param.fill_(0.01 * ((idx % 7) + 1))

            ref_sd = {k: v.detach().cpu().clone() for k, v in ref_model.state_dict().items()}

            # 1) 08f/08g format: top-key "model" + "flownet." prefix
            ckpt_08f = td / "ema_step750_synth.pt"
            torch.save({"model": {f"flownet.{k}": v for k, v in ref_sd.items()}}, ckpt_08f)

            target_08f = IFNet().cpu().eval()
            with torch.no_grad():
                for p in target_08f.parameters():
                    p.zero_()
            res_08f = p0.load_ifnet_weights_strict(target_08f, ckpt_08f)
            self.assertEqual(res_08f["loaded_keys"], len(ref_sd))
            for k, v in ref_sd.items():
                self.assertTrue(
                    torch.equal(target_08f.state_dict()[k], v),
                    msg=f"08f flownet. weight not updated for key {k}",
                )

            # 2) Pretrained format: "module." prefix + extra training-only teacher key
            ckpt_pre = td / "flownet_pre_synth.pkl"
            pre_blob = {f"module.{k}": v for k, v in ref_sd.items()}
            pre_blob["module.teacher.dummy_weight"] = torch.ones((2, 2))
            torch.save(pre_blob, ckpt_pre)

            target_pre = IFNet().cpu().eval()
            with torch.no_grad():
                for p in target_pre.parameters():
                    p.zero_()
            res_pre = p0.load_ifnet_weights_strict(target_pre, ckpt_pre)
            self.assertEqual(res_pre["loaded_keys"], len(ref_sd))
            for k, v in ref_sd.items():
                self.assertTrue(
                    torch.equal(target_pre.state_dict()[k], v),
                    msg=f"pretrained module. weight not updated for key {k}",
                )

            # 3) Corrupted / mismatched prefix checkpoint must raise RuntimeError (never silent strict=False)
            ckpt_bad_prefix = td / "bad_prefix.pt"
            torch.save({"model": {f"unknown_wrap.{k}": v for k, v in ref_sd.items()}}, ckpt_bad_prefix)
            with self.assertRaises(RuntimeError):
                p0.load_ifnet_weights_strict(IFNet().cpu(), ckpt_bad_prefix)

            # 4) Missing-key checkpoint must raise RuntimeError
            ckpt_missing = td / "missing_key.pt"
            partial = {f"flownet.{k}": v for k, v in list(ref_sd.items())[:-3]}
            torch.save({"model": partial}, ckpt_missing)
            with self.assertRaises(RuntimeError):
                p0.load_ifnet_weights_strict(IFNet().cpu(), ckpt_missing)

            # 5) Unknown extra key outside allowlist ("teacher.", "caltime.") must raise RuntimeError (#485)
            ckpt_extra = td / "extra_m2_head.pt"
            extra_blob = {f"module.{k}": v for k, v in ref_sd.items()}
            extra_blob["module.caltime.0.weight"] = torch.ones((1,))  # allowlisted
            extra_blob["module.extra_m2_head.weight"] = torch.ones((2, 2))  # disallowed
            torch.save(extra_blob, ckpt_extra)
            with self.assertRaises(RuntimeError):
                p0.load_ifnet_weights_strict(IFNet().cpu(), ckpt_extra)

    def test_10_output_write_protection_and_overwrite_flag(self) -> None:
        """Blocks overwriting input source, frozen repo dirs, and existing files unless --overwrite is explicit."""
        with tempfile.TemporaryDirectory(prefix="p0_write_guard_") as tmp:
            td = Path(tmp)
            in_mp4 = td / "source.mp4"
            in_mp4.write_bytes(b"SRC")
            out_mp4 = td / "out.mp4"
            tel_json = td / "out.mp4.telemetry.json"

            # 1) Refuses overwriting input source even with overwrite=True
            with self.assertRaises(ValueError):
                p0.validate_output_path(in_mp4, input_path=in_mp4, overwrite=True)

            # 2) Refuses writing inside ALL frozen repository directories even with overwrite=True
            for frozen_rel in (
                "00_SOURCE_VIDEO/hack.mp4",
                "01_CLIPS_CANDIDATE/hack.mp4",
                "02_CLIPS_APPROVED/clips/test_out.mp4",
                "03_FRAMES/hack.json",
                "04_TRIPLETS/v2/hack.json",
                "05_PATCHES_V3_NOBG/hack_out.mp4",
                "05_PATCHES_576_V3_CLEAN/hack_out.json",
                "06_CHECKPOINTS/pretrained/hack.mp4",
                "10_TEST_INPUT/hack.mp4",
                "model/hack.json",
                "scripts/08f_run_v3_nobg_pilot.py",
                "scripts/08g_train_v3_full.py",
                "tests/test_rife_anime_pipeline_p0.py",
            ):
                with self.assertRaises(ValueError, msg=f"Should reject frozen path: {frozen_rel}"):
                    p0.validate_output_path(ROOT / frozen_rel, input_path=in_mp4, overwrite=True)

            # 3) Refuses overwriting existing output or telemetry JSON when overwrite=False
            out_mp4.write_bytes(b"EXISTING_OUT")
            with self.assertRaises(ValueError):
                p0.validate_output_path(out_mp4, input_path=in_mp4, overwrite=False)

            tel_json.write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                p0.validate_output_path(tel_json, input_path=in_mp4, overwrite=False)

            # 4) render_video_file enforces protection before running, and allows when overwrite=True
            src = np.stack([_make_anime_scene_a(shift_x=0), _make_anime_scene_a(shift_x=4)], axis=0)
            mock = RecordingMockInterpolator()

            def _m_probe(_p: Path) -> dict:
                return {"width": 192, "height": 128, "fps": 24.0, "color_range": "tv", "nb_frames": 2, "has_audio": False}

            def _m_decode(_p: Path, _i: dict, _mf: int) -> np.ndarray:
                return src.copy()

            def _m_encode(_f: np.ndarray, op: Path, _fps: float, _crf: int, _a) -> None:
                op.write_bytes(b"NEW_MP4")

            with self.assertRaises(ValueError):
                p0.render_video_file(
                    input_path=in_mp4,
                    output_path=out_mp4,
                    config=p0.PipelineConfig(overwrite=False),
                    interpolator=mock,
                    telemetry_path=tel_json,
                    probe_fn=_m_probe,
                    decode_fn=_m_decode,
                    encode_fn=_m_encode,
                )

            tel = p0.render_video_file(
                input_path=in_mp4,
                output_path=out_mp4,
                config=p0.PipelineConfig(overwrite=True),
                interpolator=mock,
                telemetry_path=tel_json,
                probe_fn=_m_probe,
                decode_fn=_m_decode,
                encode_fn=_m_encode,
            )
            self.assertEqual(tel["latency_unit"], "ms_per_pair")
            self.assertIn("p95_pair_latency_ms", tel)

    def test_11_eval_cuts_utf8_sig_bom_csv(self) -> None:
        """Manifest loader handles UTF-8 BOM (utf-8-sig) CSVs cleanly."""
        with tempfile.TemporaryDirectory(prefix="p0_bom_csv_") as tmp:
            td = Path(tmp)
            a0 = _make_anime_scene_a(shift_x=0)
            b0 = _make_anime_scene_b(variant=0)
            Image.fromarray(a0, mode="RGB").save(td / "a0.png")
            Image.fromarray(b0, mode="RGB").save(td / "b0.png")

            bom_csv = td / "bom_manifest.csv"
            with bom_csv.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["pair_id", "frame0_path", "frame1_path", "label"])
                w.writeheader()
                w.writerow({"pair_id": "bom_cut", "frame0_path": "a0.png", "frame1_path": "b0.png", "label": "hard_cut"})

            pairs = p0.load_cut_eval_manifest(bom_csv)
            self.assertEqual(len(pairs), 1)
            self.assertEqual(pairs[0]["pair_id"], "bom_cut")
            rep = p0.evaluate_cut_pairs(pairs)
            self.assertEqual(rep["cut_recall"], 1.0)

    def test_12_bt709_encode_decode_roundtrip_and_streaming(self) -> None:
        """Real ffmpeg BT.709 streaming encode -> decode preserves [200,40,40] & [40,180,60] within <=4 RGB levels."""
        import subprocess

        ff_exe = p0.resolve_ffmpeg_exe()
        fp_exe = p0.resolve_ffprobe_exe()

        with tempfile.TemporaryDirectory(prefix="p0_bt709_rt_") as tmp:
            td = Path(tmp)
            out_mp4 = td / "bt709_test.mp4"
            # Build 4 frames with two saturated BT.709 color panels: [200,40,40] (left) and [40,180,60] (right)
            h, w = 64, 128
            frame = np.zeros((h, w, 3), dtype=np.uint8)
            frame[:, : w // 2, :] = (200, 40, 40)
            frame[:, w // 2 :, :] = (40, 180, 60)
            seq = np.stack([frame.copy() for _ in range(4)], axis=0)

            p0.encode_video_frames(seq, out_mp4, fps_out=24.0, crf=10, ffmpeg_exe=ff_exe, overwrite=False)
            self.assertTrue(out_mp4.is_file())
            self.assertFalse(out_mp4.with_name("bt709_test.part.mp4").exists())

            # Verify explicit BT.709 stream color tags via ffprobe
            probe_cmd = [fp_exe, "-v", "error", "-show_streams", "-of", "json", str(out_mp4)]
            vstream = json.loads(
                subprocess.run(probe_cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True).stdout
            )["streams"][0]
            self.assertEqual(vstream.get("color_space"), "bt709")
            self.assertEqual(vstream.get("color_primaries"), "bt709")
            self.assertEqual(vstream.get("color_transfer"), "bt709")
            self.assertEqual(vstream.get("color_range"), "tv")

            # Decode back via BT.709 decoder and check interior of both panels (avoid chroma-subsampling boundary)
            info = p0.probe_video_info(out_mp4, ffprobe_exe=fp_exe)
            dec = p0.decode_bt709_video_frames(out_mp4, info, ffmpeg_exe=ff_exe)
            self.assertEqual(dec.shape, seq.shape)
            red_patch = dec[:, 8 : h - 8, 8 : (w // 2) - 8, :].astype(np.int32)
            grn_patch = dec[:, 8 : h - 8, (w // 2) + 8 : w - 8, :].astype(np.int32)
            red_diff = int(np.max(np.abs(red_patch - np.array([200, 40, 40], dtype=np.int32))))
            grn_diff = int(np.max(np.abs(grn_patch - np.array([40, 180, 60], dtype=np.int32))))
            self.assertLessEqual(red_diff, 4, msg=f"BT.709 red panel drifted by {red_diff} levels (expected <= 4)")
            self.assertLessEqual(grn_diff, 4, msg=f"BT.709 green panel drifted by {grn_diff} levels (expected <= 4)")

            # Also verify streaming render_video_file end-to-end with real StreamingVideoEncoder (encode_fn=None)
            stream_out = td / "stream_render.mp4"
            stream_tel = td / "stream_render.telemetry.json"
            mock = RecordingMockInterpolator()
            tel = p0.render_video_file(
                input_path=out_mp4,
                output_path=stream_out,
                config=p0.PipelineConfig(multiplier=2, crf=14),
                interpolator=mock,
                telemetry_path=stream_tel,
                ffmpeg_exe=ff_exe,
                ffprobe_exe=fp_exe,
            )
            self.assertTrue(stream_out.is_file())
            self.assertTrue(stream_tel.is_file())
            self.assertEqual(tel["output_frames"], 7)

    def test_13_telemetry_collision_and_eval_cuts_output_guards(self) -> None:
        """Blocks --telemetry-json == --output and enforces validate_output_path on eval-cuts --out-json."""
        with tempfile.TemporaryDirectory(prefix="p0_b3_guards_") as tmp:
            td = Path(tmp)
            in_mp4 = td / "in.mp4"
            in_mp4.write_bytes(b"IN")
            out_mp4 = td / "out.mp4"

            # 1) telemetry_path == output_path must raise ValueError even with overwrite=True
            with self.assertRaises(ValueError):
                p0.render_video_file(
                    input_path=in_mp4,
                    output_path=out_mp4,
                    telemetry_path=out_mp4,
                    config=p0.PipelineConfig(overwrite=True),
                    interpolator=RecordingMockInterpolator(),
                )

            # 2) eval-cuts --out-json refuses frozen dirs and existing files unless --overwrite
            a0 = _make_anime_scene_a(shift_x=0)
            b0 = _make_anime_scene_b(variant=0)
            Image.fromarray(a0, mode="RGB").save(td / "a0.png")
            Image.fromarray(b0, mode="RGB").save(td / "b0.png")
            manifest = td / "m.csv"
            with manifest.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["pair_id", "frame0_path", "frame1_path", "label"])
                w.writeheader()
                w.writerow({"pair_id": "c1", "frame0_path": "a0.png", "frame1_path": "b0.png", "label": "hard_cut"})

            with self.assertRaises(ValueError):
                p0.main(["eval-cuts", "--manifest", str(manifest), "--out-json", str(ROOT / "04_TRIPLETS" / "hack.json"), "--overwrite"])

            out_json = td / "rep.json"
            out_json.write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                p0.main(["eval-cuts", "--manifest", str(manifest), "--out-json", str(out_json)])

            rc = p0.main(["eval-cuts", "--manifest", str(manifest), "--out-json", str(out_json), "--overwrite"])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(out_json.read_text(encoding="utf-8"))["cut_recall"], 1.0)

    def test_14_key_collision_and_real_checkpoints_cpu_readonly(self) -> None:
        """Rejects normalized key collisions and verifies read-only CPU load of real flownet.pkl & ema_step750.pt."""
        import torch
        from model.IFNet_HDv3 import IFNet

        # 1) Normalized key collision (module.k + flownet.k -> same k) must raise RuntimeError
        collision_blob = {
            "module.block0.conv.weight": torch.zeros((1,)),
            "flownet.block0.conv.weight": torch.ones((1,)),
        }
        with self.assertRaises(RuntimeError):
            p0.extract_ifnet_state_dict(collision_blob, ["block0.conv.weight"])

        # 2) Read-only CPU load of real repo checkpoints (pretrained flownet.pkl + V3 pilot ema_step750.pt)
        real_ckpts = [
            ROOT / "06_CHECKPOINTS" / "pretrained" / "flownet.pkl",
            ROOT / "08_VISUAL_COMPARISON" / "V3_PILOT_NOBG_FT" / "checkpoints" / "ft_fullbg" / "seed_42" / "ema_step750.pt",
        ]
        for ckpt in real_ckpts:
            if not ckpt.is_file():
                self.skipTest(f"Real checkpoint not present on disk: {ckpt}")
            model = IFNet().cpu().eval()
            res = p0.load_ifnet_weights_strict(model, ckpt)
            self.assertEqual(res["loaded_keys"], res["expected_keys"])
            self.assertEqual(res["loaded_keys"], 158)

    def test_15_hard_cut_regressions_low_contrast_and_temporal_context(self) -> None:
        """Verifies low-contrast RGB 10->31 cut and prev/next temporal context (return-to-shot vs permanent cut)."""
        det = p0.HardCutDetector()

        # 1) Low-contrast dark uniform cut: RGB 10 -> RGB 31 (MAD = 0.0824) must be hard_cut=True
        f10 = np.full((128, 192, 3), 10, dtype=np.uint8)
        f31 = np.full((128, 192, 3), 31, dtype=np.uint8)
        dec_dark = det.evaluate_pair(f10, f31)
        self.assertTrue(dec_dark.is_hard_cut, msg=f"RGB 10->31 must be hard_cut=True: {dec_dark}")
        self.assertFalse(dec_dark.is_flash)
        self.assertEqual(dec_dark.reason, "hard_cut_uniform_endpoint")

        # 2) In-shot 1-frame flash returning to same shot (prev=a0, curr=a1, flash=fl, next=a2): is_flash=True, is_hard_cut=False
        a0 = _make_anime_scene_a(shift_x=0)
        a1 = _make_anime_scene_a(shift_x=2)
        a2 = _make_anime_scene_a(shift_x=4)
        fl = _make_global_flash(a1, boost=145)
        dec_fl_ctx = det.evaluate_pair(a1, fl, prev_frame_u8=a0, next_frame_u8=a2)
        self.assertFalse(dec_fl_ctx.is_hard_cut, msg=f"In-shot flash with return-to-shot must NOT be hard_cut: {dec_fl_ctx}")
        self.assertTrue(dec_fl_ctx.is_flash)

        # 3) Permanent scene cut between two stable shots (prev=a0, curr=a1 -> b0, next=b1): is_hard_cut=True, is_flash=False
        b0 = _make_anime_scene_b(variant=0)
        b1 = np.roll(b0, shift=2, axis=1)
        dec_perm = det.evaluate_pair(a1, b0, prev_frame_u8=a0, next_frame_u8=b1)
        self.assertTrue(dec_perm.is_hard_cut, msg=f"Permanent cut with context must be hard_cut=True: {dec_perm}")
        self.assertFalse(dec_perm.is_flash)

    def test_16_unique_temp_file_preserves_part_named_input(self) -> None:
        """#464: StreamingVideoEncoder uses unique temp files so an input named `out.part.mp4` is NEVER unlinked."""
        ff_exe = p0.resolve_ffmpeg_exe()
        fp_exe = p0.resolve_ffprobe_exe()

        with tempfile.TemporaryDirectory(prefix="p0_part_input_") as tmp:
            td = Path(tmp)
            in_part_mp4 = td / "out.part.mp4"
            out_mp4 = td / "out.mp4"
            tel_json = td / "out.telemetry.json"

            seq = np.stack([_make_anime_scene_a(h=64, w=96, shift_x=i * 3) for i in range(3)], axis=0)
            p0.encode_video_frames(seq, in_part_mp4, fps_out=24.0, crf=14, ffmpeg_exe=ff_exe)
            orig_bytes = in_part_mp4.read_bytes()
            orig_sha = hashlib.sha256(orig_bytes).hexdigest()

            tel = p0.render_video_file(
                input_path=in_part_mp4,
                output_path=out_mp4,
                config=p0.PipelineConfig(multiplier=2, crf=14),
                interpolator=RecordingMockInterpolator(),
                telemetry_path=tel_json,
                ffmpeg_exe=ff_exe,
                ffprobe_exe=fp_exe,
            )
            self.assertTrue(out_mp4.is_file())
            self.assertEqual(tel["output_frames"], 5)
            self.assertTrue(in_part_mp4.is_file(), msg="Input file named out.part.mp4 was deleted!")
            self.assertEqual(hashlib.sha256(in_part_mp4.read_bytes()).hexdigest(), orig_sha)

    def test_17_streaming_decode_and_generator_render_parity(self) -> None:
        """#465: iter_bt709_video_frames matches decode_bt709_video_frames and generator render matches ndarray render."""
        ff_exe = p0.resolve_ffmpeg_exe()
        fp_exe = p0.resolve_ffprobe_exe()

        with tempfile.TemporaryDirectory(prefix="p0_stream_dec_") as tmp:
            td = Path(tmp)
            vid = td / "stream_src.mp4"
            k0 = _make_anime_scene_a(h=64, w=96, shift_x=0)
            k1 = _make_anime_scene_a(h=64, w=96, shift_x=8)
            k2 = _make_anime_scene_a(h=64, w=96, shift_x=16)
            # Include held spans and trailing held frame for on-twos streaming parity check
            seq = np.stack([k0, k0.copy(), k1, k1.copy(), k1.copy(), k2, k2.copy()], axis=0)
            p0.encode_video_frames(seq, vid, fps_out=24.0, crf=10, ffmpeg_exe=ff_exe)

            info = p0.probe_video_info(vid, ffprobe_exe=fp_exe)
            full_arr = p0.decode_bt709_video_frames(vid, info, ffmpeg_exe=ff_exe)
            streamed = list(p0.iter_bt709_video_frames(vid, info, ffmpeg_exe=ff_exe))
            self.assertEqual(len(streamed), full_arr.shape[0])
            for idx, fr in enumerate(streamed):
                self.assertTrue(np.array_equal(fr, full_arr[idx]))

            # Early termination of generator must clean up ffmpeg process without error
            it_early = p0.iter_bt709_video_frames(vid, info, ffmpeg_exe=ff_exe)
            first_fr = next(it_early)
            self.assertEqual(first_fr.shape, (64, 96, 3))
            it_early.close()

            # Parity between ndarray and single-pass generator in both default & on_twos_dedup modes
            for dedup in (False, True):
                cfg = p0.PipelineConfig(multiplier=2, enable_on_twos_dedup=dedup)
                out_arr, tel_arr = p0.render_frame_sequence(seq, interpolator=RecordingMockInterpolator(), config=cfg)

                gen_frames = (seq[i] for i in range(seq.shape[0]))
                out_gen_list: List[np.ndarray] = []
                tel_gen = p0.stream_render_frame_sequence(
                    gen_frames,
                    interpolator=RecordingMockInterpolator(),
                    frame_sink=out_gen_list.append,
                    config=cfg,
                )
                out_gen = np.stack(out_gen_list, axis=0)
                self.assertTrue(np.array_equal(out_arr, out_gen), msg=f"Generator parity mismatch for dedup={dedup}")
                for key in (
                    "total_pairs",
                    "hard_cuts_held",
                    "on_twos_spans",
                    "on_twos_spans_detected",
                    "interpolated_frames",
                    "input_frames",
                    "output_frames",
                ):
                    self.assertEqual(tel_arr[key], tel_gen[key], msg=f"Telemetry key {key} mismatch for dedup={dedup}")

    def test_18_probe_video_info_utf8_real_clip(self) -> None:
        """#479: probe_video_info decodes ffprobe stdout as UTF-8 cleanly on real WIND_BREAKER/CLIP_5280.mp4."""
        clip = ROOT / "02_CLIPS_APPROVED" / "clips" / "WIND_BREAKER" / "CLIP_5280.mp4"
        if not clip.is_file():
            self.skipTest(f"Real Train clip not present on disk: {clip}")
        info = p0.probe_video_info(clip)
        self.assertGreater(info["width"], 0)
        self.assertGreater(info["height"], 0)
        self.assertGreater(info["fps"], 0.0)

    def test_19_locked_1080p_train_pairs_eval_cuts_cli(self) -> None:
        """#463/#489/#497: Verifies expanded locked 1080p Train pairs (with split/category/prev/next & flash controls)."""
        raw_pairs = json.dumps(list(LOCKED_1080P_TRAIN_PAIRS), sort_keys=True, separators=(",", ":")).encode("utf-8")
        self.assertEqual(hashlib.sha256(raw_pairs).hexdigest(), LOCKED_1080P_TRAIN_PAIRS_SHA256)

        clips_root = ROOT / "02_CLIPS_APPROVED" / "clips"
        needed_full: set[str] = set()
        needed_head: set[str] = set()
        for item in LOCKED_1080P_TRAIN_PAIRS:
            if "clip0" in item:
                if int(item["idx0"]) < 0 or int(item.get("prev0", 0)) < 0:
                    needed_full.add(str(item["clip0"]))
                else:
                    needed_head.add(str(item["clip0"]))
            if "clip1" in item:
                if int(item["idx1"]) < 0 or int(item.get("next1", 0)) < 0:
                    needed_full.add(str(item["clip1"]))
                else:
                    needed_head.add(str(item["clip1"]))
        needed_clips = sorted(needed_full | needed_head)
        for rel in needed_clips:
            if not (clips_root / rel).is_file():
                self.skipTest(f"Real 1080p Train clip not present on disk: {clips_root / rel}")

        ff_exe = p0.resolve_ffmpeg_exe()
        fp_exe = p0.resolve_ffprobe_exe()
        decoded_cache: Dict[str, np.ndarray] = {}
        for rel in needed_clips:
            cp = clips_root / rel
            info = p0.probe_video_info(cp, ffprobe_exe=fp_exe)
            mf = 0 if rel in needed_full else 5
            decoded_cache[rel] = p0.decode_bt709_video_frames(cp, info, ffmpeg_exe=ff_exe, max_frames=mf)

        def _apply_flash(frame_u8: np.ndarray, mode: str) -> np.ndarray:
            if mode == "global_add":
                return _make_global_flash(frame_u8, boost=105)
            if mode == "near_whiteout":
                return np.clip(frame_u8.astype(np.float32) * 0.35 + 165.0, 0, 255).astype(np.uint8)
            if mode == "local_explosion":
                return _make_local_explosion(frame_u8)
            raise ValueError(mode)

        with tempfile.TemporaryDirectory(prefix="p0_locked_1080p_") as tmp:
            td = Path(tmp)
            manifest_rows: List[Dict[str, str]] = []
            for item in LOCKED_1080P_TRAIN_PAIRS:
                pid = str(item["pair_id"])
                row: Dict[str, str] = {
                    "pair_id": pid,
                    "label": str(item["label"]),
                    "split": str(item["split"]),
                    "category": str(item["category"]),
                    "prev_frame_path": "",
                    "next_frame_path": "",
                }
                if item.get("synth_pair") == "rgb_10_31":
                    f0 = np.full((128, 192, 3), 10, dtype=np.uint8)
                    f1 = np.full((128, 192, 3), 31, dtype=np.uint8)
                    pf = None
                    nf = None
                else:
                    c0 = decoded_cache[str(item["clip0"])]
                    c1 = decoded_cache[str(item["clip1"])]
                    f0 = c0[int(item["idx0"])]
                    f1 = c1[int(item["idx1"])]
                    if item.get("flash_mode"):
                        f1 = _apply_flash(f1, str(item["flash_mode"]))
                    pf = c0[int(item["prev0"])] if "prev0" in item else None
                    nf = c1[int(item["next1"])] if "next1" in item else None

                p0_name = f"{pid}_0.png"
                p1_name = f"{pid}_1.png"
                Image.fromarray(f0, mode="RGB").save(td / p0_name)
                Image.fromarray(f1, mode="RGB").save(td / p1_name)
                row["frame0_path"] = p0_name
                row["frame1_path"] = p1_name
                if pf is not None:
                    prev_name = f"{pid}_prev.png"
                    Image.fromarray(pf, mode="RGB").save(td / prev_name)
                    row["prev_frame_path"] = prev_name
                if nf is not None:
                    next_name = f"{pid}_next.png"
                    Image.fromarray(nf, mode="RGB").save(td / next_name)
                    row["next_frame_path"] = next_name
                manifest_rows.append(row)

            manifest_csv = td / "locked_1080p_train.csv"
            fields = [
                "pair_id", "frame0_path", "frame1_path", "label",
                "split", "category", "prev_frame_path", "next_frame_path",
            ]
            with manifest_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(manifest_rows)

            out_json = td / "locked_1080p_report.json"
            rc = p0.main(["eval-cuts", "--manifest", str(manifest_csv), "--out-json", str(out_json)])
            self.assertEqual(rc, 0)
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(rep["total_pairs"], len(LOCKED_1080P_TRAIN_PAIRS))
            self.assertEqual(rep["cut_recall"], 1.0, msg=f"Expected 100% recall on locked cuts: {rep['per_pair']}")
            self.assertEqual(rep["flash_false_positive_rate"], 0.0, msg=f"Expected 0% flash FP: {rep['per_pair']}")
            self.assertEqual(rep["normal_false_positive_rate"], 0.0, msg=f"Expected 0% normal FP: {rep['per_pair']}")

            # Verify by_split and by_category breakdowns are preserved
            self.assertIn("eval", rep["by_split"])
            self.assertIn("calib", rep["by_split"])
            self.assertIn("same_series_cut", rep["by_category"])
            self.assertIn("cross_series_cut", rep["by_category"])
            self.assertIn("flash_control", rep["by_category"])
            self.assertEqual(rep["by_split"]["eval"]["cut_recall"], 1.0)
            self.assertEqual(rep["by_split"]["eval"]["flash_false_positive_rate"], 0.0)
            self.assertEqual(rep["by_split"]["eval"]["normal_false_positive_rate"], 0.0)

            by_id = {r["pair_id"]: r for r in rep["per_pair"]}
            for reg_id in (
                "eval_reg_solo_4169_4301",
                "eval_reg_ktr_3335_3290",
                "eval_reg_solo_4075_jjk_3238",
                "calib_reg_aku_0035_0022",
                "synth_low_contrast_10_31",
            ):
                self.assertTrue(by_id[reg_id]["is_hard_cut"], msg=f"Regression {reg_id} missed: {by_id[reg_id]}")
                self.assertFalse(by_id[reg_id]["is_flash"], msg=f"Regression {reg_id} flagged flash: {by_id[reg_id]}")
            self.assertTrue(by_id["eval_reg_solo_4169_4301"]["has_context"])

    def test_20_stderr_over_128kib_no_deadlock(self) -> None:
        """#490: Streaming decode & encode do not deadlock even when child writes >128 KiB to stderr."""
        with tempfile.TemporaryDirectory(prefix="p0_stderr_deadlock_") as tmp:
            td = Path(tmp)
            # 1) Create a fake ffmpeg wrapper batch/cmd script that emits >160 KiB to stderr
            dec_py = td / "fake_dec.py"
            dec_py.write_text(
                "import sys\n"
                "sys.stderr.buffer.write(b'W' * (180 * 1024))\n"
                "sys.stderr.buffer.flush()\n"
                "frame = bytes([120, 80, 40]) * (16 * 16)\n"
                "for _ in range(3):\n"
                "    sys.stdout.buffer.write(frame)\n"
                "sys.stdout.buffer.flush()\n",
                encoding="utf-8",
            )
            dec_cmd = td / "fake_dec.cmd"
            dec_cmd.write_text(f'@"{sys.executable}" "{dec_py}"\r\n', encoding="utf-8")

            frames = list(
                p0.iter_bt709_video_frames(
                    td / "dummy.mp4",
                    {"width": 16, "height": 16, "color_range": "tv"},
                    ffmpeg_exe=str(dec_cmd),
                )
            )
            self.assertEqual(len(frames), 3)
            self.assertEqual(frames[0].shape, (16, 16, 3))

            # 2) Fake encoder that emits >160 KiB to stderr while consuming stdin and creating output file
            enc_py = td / "fake_enc.py"
            enc_py.write_text(
                "import sys, pathlib\n"
                "out_path = pathlib.Path(sys.argv[-1])\n"
                "sys.stderr.buffer.write(b'E' * (180 * 1024))\n"
                "sys.stderr.buffer.flush()\n"
                "data = sys.stdin.buffer.read()\n"
                "out_path.write_bytes(b'OK:' + str(len(data)).encode())\n",
                encoding="utf-8",
            )
            enc_cmd = td / "fake_enc.cmd"
            enc_cmd.write_text(f'@"{sys.executable}" "{enc_py}" %*\r\n', encoding="utf-8")

            out_mp4 = td / "encoded.mp4"
            with p0.StreamingVideoEncoder(
                out_path=out_mp4,
                width=16,
                height=16,
                fps_out=24.0,
                ffmpeg_exe=str(enc_cmd),
            ) as enc:
                for fr in frames:
                    enc.write_frame(fr)
            self.assertTrue(out_mp4.is_file())
            self.assertEqual(out_mp4.read_bytes(), f"OK:{3 * 16 * 16 * 3}".encode())

    def test_21_contiguous_real_sequence_render_cut_and_flash(self) -> None:
        """#489: Contiguous 1080p sequence render holds real cut boundary while interpolating in-shot flash."""
        clips_root = ROOT / "02_CLIPS_APPROVED" / "clips"
        c0_path = clips_root / "SOLO_LEVELING" / "CLIP_4169.mp4"
        c1_path = clips_root / "SOLO_LEVELING" / "CLIP_4301.mp4"
        if not (c0_path.is_file() and c1_path.is_file()):
            self.skipTest("Real 1080p Train clips CLIP_4169/CLIP_4301 not present on disk")

        ff_exe = p0.resolve_ffmpeg_exe()
        fp_exe = p0.resolve_ffprobe_exe()
        a_frames = p0.decode_bt709_video_frames(c0_path, p0.probe_video_info(c0_path, ffprobe_exe=fp_exe), ffmpeg_exe=ff_exe, max_frames=5)
        b_frames = p0.decode_bt709_video_frames(c1_path, p0.probe_video_info(c1_path, ffprobe_exe=fp_exe), ffmpeg_exe=ff_exe, max_frames=4)

        # Sequence: [A0, A1, Flash(A2), A3, B0, B1, B2] -> 6 pairs:
        #   pairs 0..2: same shot A with in-shot flash at index 2 (MUST interpolate)
        #   pair 3 (A3 -> B0): real 1080p hard cut (MUST hold exact nearest, 0 interpolation)
        #   pairs 4..5: same shot B (MUST interpolate)
        fl_a2 = _make_global_flash(a_frames[2], boost=105)
        seq = np.stack([a_frames[0], a_frames[1], fl_a2, a_frames[3], b_frames[0], b_frames[1], b_frames[2]], axis=0)

        mock = RecordingMockInterpolator()
        out, tel = p0.render_frame_sequence(
            seq,
            interpolator=mock,
            input_fps=24.0,
            config=p0.PipelineConfig(multiplier=2, hard_cut_guard=True),
        )
        self.assertEqual(out.shape[0], 13)
        self.assertEqual(tel["hard_cuts_held"], 1, msg=f"Expected exactly 1 hard cut held across A3->B0: {tel}")
        self.assertEqual(tel["interpolated_frames"], 5, msg=f"In-shot flash & continuous pairs must interpolate: {tel}")
        # Index 7 in 2x output is the midpoint between input[3]=A3 and input[4]=B0 -> must equal A3 exactly
        self.assertTrue(np.array_equal(out[7], a_frames[3]))

    def test_22_vfr_detection_and_bounded_latency_reservoir(self) -> None:
        """#491 & #496: VFR disables audio passthrough + logs warning; latency reservoir stays O(1) <= 4096."""
        # 1) Bounded reservoir check (10,000 samples -> retained == MAX_LATENCY_RESERVOIR_SAMPLES)
        res = p0._BoundedReservoir(max_size=p0.MAX_LATENCY_RESERVOIR_SAMPLES, seed=0)
        for i in range(10000):
            res.add(float(i))
        self.assertEqual(len(res), p0.MAX_LATENCY_RESERVOIR_SAMPLES)
        self.assertEqual(res.seen, 10000)
        self.assertGreater(res.percentile(95), 9000.0)

        # 2) VFR detection disables audio passthrough and records warning + 3x latency units
        with tempfile.TemporaryDirectory(prefix="p0_vfr_tel_") as tmp:
            td = Path(tmp)
            in_mp4 = td / "vfr_in.mp4"
            in_mp4.write_bytes(b"VFR")
            out_mp4 = td / "vfr_out.mp4"
            tel_json = td / "vfr_out.telemetry.json"
            src = np.stack([_make_anime_scene_a(h=64, w=96, shift_x=i * 3) for i in range(4)], axis=0)

            def _vfr_probe(_p: Path) -> dict:
                return {
                    "width": 96,
                    "height": 64,
                    "fps": 23.976,
                    "avg_fps": 23.976,
                    "r_fps": 30.0,
                    "vfr_detected": True,
                    "color_range": "tv",
                    "nb_frames": 4,
                    "has_audio": True,
                }

            captured_audio: List[object] = []

            def _mock_enc(_f: np.ndarray, op: Path, _fps: float, _crf: int, aud: object) -> None:
                captured_audio.append(aud)
                op.write_bytes(b"MP4")

            tel = p0.render_video_file(
                input_path=in_mp4,
                output_path=out_mp4,
                config=p0.PipelineConfig(multiplier=3),
                interpolator=RecordingMockInterpolator(),
                telemetry_path=tel_json,
                probe_fn=_vfr_probe,
                decode_fn=lambda _p, _i, _mf: src.copy(),
                encode_fn=_mock_enc,
            )
            self.assertTrue(tel["vfr_detected"])
            self.assertIn("vfr_warning", tel)
            self.assertFalse(tel["audio_passthrough"])
            self.assertEqual(captured_audio, [None])
            self.assertEqual(tel["latency_unit"], "ms_per_pair")
            self.assertEqual(tel["frame_latency_unit"], "ms_per_interpolated_frame")
            self.assertIn("p95_frame_latency_ms", tel)
            self.assertEqual(tel["latency_reservoir_max_samples"], p0.MAX_LATENCY_RESERVOIR_SAMPLES)
            self.assertEqual(tel["latency_samples_retained"], 3)  # 3 pairs
            self.assertEqual(tel["frame_latency_samples_retained"], 6)  # 3 pairs x (3-1) frames


if __name__ == "__main__":
    unittest.main(verbosity=2)
