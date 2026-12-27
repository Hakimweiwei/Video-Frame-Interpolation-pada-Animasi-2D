"""
tests/test_rife_anime_pipeline_p0_v3.py — Uji unit & integrasi CPU-only WF #30 Paket 30E (#394):
  - `scripts/anime_v3/l2_guards.py`
  - Ekstensi WF #30 L2 & backend `anime_v3` pada `scripts/rife_anime_pipeline_p0.py`

Invarian pengujian:
  - 100% CPU-only (`CUDA_VISIBLE_DEVICES=-1`), 0 GPU, 0 akses `hold24`/`Val v3`/`Test`.
  - Seluruh artefak sementara hanya di dalam `tempfile.TemporaryDirectory`.
  - Tidak memodifikasi berkas repo maupun berkas beku.
"""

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
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import rife_anime_pipeline_p0 as p0
from scripts.anime_v3 import l2_guards as l2


def _make_cel_scene_a(h: int = 128, w: int = 128, shift_x: int = 0) -> np.ndarray:
    """Adegan cel-shaded anime sintetis A: langit biru + bangunan gelap + karakter oranye."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    img[..., 0] = np.clip(30 + 35 * ys, 0, 255).astype(np.uint8)
    img[..., 1] = np.clip(60 + 50 * ys, 0, 255).astype(np.uint8)
    img[..., 2] = np.clip(140 + 60 * ys, 0, 255).astype(np.uint8)
    img[int(h * 0.68) :, :, :] = (32, 36, 52)
    img[int(h * 0.68) - 2 : int(h * 0.68) + 1, :, :] = (10, 10, 14)
    img[int(h * 0.45) : int(h * 0.68), 8:36, :] = (44, 48, 66)
    img[int(h * 0.45) : int(h * 0.68), w - 36 : w - 8, :] = (40, 44, 62)
    cx = max(14, min(w - 34, 48 + int(shift_x)))
    cy = int(h * 0.30)
    img[cy : cy + 40, cx : cx + 26, :] = (230, 145, 55)
    img[cy : cy + 2, cx : cx + 26, :] = (12, 12, 12)
    img[cy + 38 : cy + 40, cx : cx + 26, :] = (12, 12, 12)
    img[cy : cy + 40, cx : cx + 2, :] = (12, 12, 12)
    img[cy : cy + 40, cx + 24 : cx + 26, :] = (12, 12, 12)
    return img


def _make_cel_scene_b(h: int = 128, w: int = 128, variant: int = 0) -> np.ndarray:
    """Adegan benar-benar berbeda (hard cut) dengan palet & tata letak ortogonal."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    if variant % 2 == 0:
        img[..., 0] = np.clip(185 + 50 * xs, 0, 255).astype(np.uint8)
        img[..., 1] = np.clip(75 + 40 * (1.0 - xs), 0, 255).astype(np.uint8)
        img[..., 2] = np.clip(35 + 20 * xs, 0, 255).astype(np.uint8)
        for px in (18, 60, 100):
            img[8 : h - 8, px : px + 10, :] = (55, 22, 28)
        yy, xx = np.ogrid[:h, :w]
        mask = (yy - 32) ** 2 + (xx - 96) ** 2 <= 18**2
        img[mask] = (250, 225, 90)
    else:
        img[..., 0] = 18
        img[..., 1] = 85
        img[..., 2] = 55
        yy, xx = np.ogrid[:h, :w]
        stripe = ((yy * 2 + xx) % 24) < 6
        img[stripe] = (140, 220, 120)
        img[12:42, 14:76, :] = (210, 60, 150)
    return img


def _make_global_flash(base: np.ndarray, boost: int = 105) -> np.ndarray:
    return np.clip(base.astype(np.int32) + int(boost), 0, 255).astype(np.uint8)


def _make_local_explosion(base: np.ndarray) -> np.ndarray:
    out = base.copy().astype(np.float32)
    h, w = out.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((yy - int(h * 0.48)) ** 2 + (xx - int(w * 0.50)) ** 2)
    r_core = float(min(h, w) * 0.24)
    r_outer = float(min(h, w) * 0.40)
    alpha = np.clip((r_outer - dist) / max(r_outer - r_core, 1.0), 0.0, 1.0)[..., None]
    glow = np.array([255.0, 245.0, 215.0], dtype=np.float32)
    out = out * (1.0 - alpha) + glow * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def _make_fast_pan(base: np.ndarray, dx: int = 12) -> np.ndarray:
    return np.roll(base, shift=int(dx), axis=1)


def _make_smear(base: np.ndarray) -> np.ndarray:
    shifted = np.roll(base, shift=10, axis=1).astype(np.float32)
    acc = np.zeros_like(shifted)
    for dx in range(-10, 11, 2):
        acc += np.roll(shifted, shift=dx, axis=1)
    acc /= 11.0
    return np.clip(acc, 0, 255).astype(np.uint8)


class TestRifeAnimePipelineP0V3(unittest.TestCase):
    def test_01_static_invariants_lazy_torch_zero_assert_and_cli_defaults(self) -> None:
        """Verifikasi torch_on_import=False, 0 AST assert produksi, dan default CLI/config 30E."""
        for rel in ("scripts/anime_v3/l2_guards.py", "scripts/rife_anime_pipeline_p0.py"):
            src = (ROOT / rel).read_text(encoding="utf-8")
            tree = ast.parse(src)
            asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            self.assertEqual(asserts, [], msg=f"Ditemukan AST assert pada {rel}: baris {asserts}")

        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        cmd = [
            sys.executable,
            "-B",
            "-c",
            (
                "import sys; sys.path.insert(0, '.'); "
                "import scripts.anime_v3.l2_guards; "
                "import scripts.rife_anime_pipeline_p0; "
                "print('TORCH_LOADED=' + str('torch' in sys.modules))"
            ),
        ]
        res = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, check=True)
        self.assertIn("TORCH_LOADED=False", res.stdout)

        cfg = p0.PipelineConfig()
        cfg.validate()
        self.assertEqual(cfg.backend, "rife426")
        self.assertTrue(cfg.hard_cut_guard)
        self.assertFalse(cfg.enable_held_frame_guard)
        self.assertFalse(cfg.enable_on_twos_dedup)
        self.assertFalse(cfg.enable_confidence_fallback)

        parser = p0.build_arg_parser()
        args = parser.parse_args(["render", "--input", "in.mp4", "--output", "out.mp4"])
        self.assertEqual(args.backend, "rife426")
        self.assertFalse(args.enable_held_frame_guard)
        self.assertFalse(args.enable_on_twos_dedup)
        self.assertFalse(args.enable_confidence_fallback)

        args_v3 = parser.parse_args(
            [
                "render",
                "--input",
                "in.mp4",
                "--output",
                "out.mp4",
                "--backend",
                "anime_v3",
                "--ckpt",
                "v3.pt",
                "--enable-held-frame-guard",
                "--enable-confidence-fallback",
            ]
        )
        self.assertEqual(args_v3.backend, "anime_v3")
        self.assertTrue(args_v3.enable_held_frame_guard)
        self.assertTrue(args_v3.enable_confidence_fallback)

        with self.assertRaises(ValueError):
            p0.PipelineConfig(backend="unknown_backend").validate()
        with self.assertRaises(ValueError):
            p0.PipelineConfig(conf_flip_mae_thr=-0.1).validate()

    def test_02_backend_anime_v3_load_0gt_and_rife426_parity_on_cpu(self) -> None:
        """Muat backend anime_v3 0-GT via load_anime_v3_checkpoint & cek paritas step-0 vs rife426 di CPU."""
        from model.IFNet_AnimeV3 import build_ifnet_anime_v3, save_anime_v3_checkpoint

        flownet_ckpt = ROOT / "06_CHECKPOINTS" / "pretrained" / "flownet.pkl"
        has_pretrained = flownet_ckpt.is_file()

        with tempfile.TemporaryDirectory(prefix="p0_v3_backend_") as tmp:
            td = Path(tmp)
            v3_ckpt = td / "anime_v3_step0.pt"
            model_v3 = build_ifnet_anime_v3(
                backbone_ckpt_path=(flownet_ckpt if has_pretrained else None),
                device="cpu",
            )
            save_anime_v3_checkpoint(model_v3, v3_ckpt, metadata={"tag": "unit_test_30e"})

            # Fail-closed: anime_v3 tanpa --ckpt wajib ditolak
            with self.assertRaises(ValueError):
                p0.load_backend_interpolator(backend="anime_v3", ckpt_path=None, device_str="cpu")

            # Fail-closed: checkpoint rusak / bukan skema IFNetAnimeV3 wajib ditolak
            bad_ckpt = td / "bad.pt"
            import torch

            torch.save({"schema_version": "wrong_schema", "arch": "wrong"}, str(bad_ckpt))
            with self.assertRaises(ValueError):
                p0.load_backend_interpolator(backend="anime_v3", ckpt_path=bad_ckpt, device_str="cpu")

            interp_v3, det_v3, dev_v3, peak_v3, meta_v3 = p0.load_backend_interpolator(
                backend="anime_v3",
                ckpt_path=v3_ckpt,
                scale=1.0,
                device_str="cpu",
                use_ema=True,
            )
            self.assertEqual(dev_v3, "cpu")
            self.assertEqual(meta_v3["backend"], "anime_v3")
            self.assertAlmostEqual(float(meta_v3["alpha"]), 0.0, places=6)
            self.assertEqual(peak_v3(), 0.0)

            fa = _make_cel_scene_a(h=128, w=128, shift_x=0)
            fc = _make_cel_scene_a(h=128, w=128, shift_x=6)
            det_res = det_v3(fa, fc, 0.5)
            pred_simple = interp_v3(fa, fc, 0.5)
            self.assertEqual(det_res.pred_u8.shape, (128, 128, 3))
            self.assertEqual(det_res.pred_u8.dtype, np.uint8)
            self.assertIsNotNone(det_res.w0_u8)
            self.assertIsNotNone(det_res.w1_u8)
            self.assertEqual(det_res.w0_u8.shape, (128, 128, 3))
            self.assertEqual(det_res.w1_u8.shape, (128, 128, 3))
            self.assertTrue(np.array_equal(det_res.pred_u8, pred_simple))

            if has_pretrained:
                _, det_rife, _, _, meta_rife = p0.load_backend_interpolator(
                    backend="rife426",
                    ckpt_path=flownet_ckpt,
                    scale=1.0,
                    device_str="cpu",
                )
                self.assertEqual(meta_rife["backend"], "rife426")
                res_rife = det_rife(fa, fc, 0.5)
                self.assertIsNotNone(res_rife.w0_u8)
                self.assertIsNotNone(res_rife.w1_u8)
                max_diff = int(
                    np.max(np.abs(det_res.pred_u8.astype(np.int16) - res_rife.pred_u8.astype(np.int16)))
                )
                self.assertLessEqual(
                    max_diff,
                    1,
                    msg=f"Step-0 anime_v3 harus cocok dengan rife426 (max_diff={max_diff} uint8)",
                )

    def test_03_multicat_eval_cuts_calibration_series_disjoint_and_sterility(self) -> None:
        """Kalibrasi eval-cuts multi-kategori (cut/flash/fast_pan/explosion/smear), seri disjoint & steril."""
        with tempfile.TemporaryDirectory(prefix="p0_v3_calib_") as tmp:
            td = Path(tmp)
            a0 = _make_cel_scene_a(shift_x=0)
            a1 = _make_cel_scene_a(shift_x=4)
            b0 = _make_cel_scene_b(variant=0)
            b1 = _make_cel_scene_b(variant=1)
            fl = _make_global_flash(a1, boost=105)
            ex = _make_local_explosion(a1)
            pn = _make_fast_pan(a0, dx=8)
            sm = _make_smear(a0)
            wh = np.full_like(a0, 248)

            def _save(name: str, arr: np.ndarray) -> str:
                p = td / name
                Image.fromarray(arr, mode="RGB").save(p)
                return name

            files = {
                "a0": _save("a0.png", a0),
                "a1": _save("a1.png", a1),
                "b0": _save("b0.png", b0),
                "b1": _save("b1.png", b1),
                "fl": _save("fl.png", fl),
                "ex": _save("ex.png", ex),
                "pn": _save("pn.png", pn),
                "sm": _save("sm.png", sm),
                "wh": _save("wh.png", wh),
            }

            # Seri kalibrasi (DEMON_SLAYER) != seri uji (JUJUTSU_KAISEN); AKUDAMA & KATSUGEKI terlarang untuk kalibrasi WF #30
            rows: List[Dict[str, str]] = [
                # Calib split (DEMON_SLAYER)
                {"pair_id": "c_cut1", "split": "calib", "series": "DEMON_SLAYER", "category": "cut", "label": "cut", "frame0_path": files["a0"], "frame1_path": files["b0"], "prev_frame_path": files["a0"], "next_frame_path": files["b0"]},
                {"pair_id": "c_cut2", "split": "calib", "series": "DEMON_SLAYER", "category": "cut", "label": "cut", "frame0_path": files["b0"], "frame1_path": files["b1"], "prev_frame_path": files["b0"], "next_frame_path": files["b1"]},
                {"pair_id": "c_cut3", "split": "calib", "series": "DEMON_SLAYER", "category": "cut", "label": "cut", "frame0_path": files["a0"], "frame1_path": files["wh"], "prev_frame_path": files["a0"], "next_frame_path": files["wh"]},
                {"pair_id": "c_flash", "split": "calib", "series": "DEMON_SLAYER", "category": "flash", "label": "flash", "frame0_path": files["a0"], "frame1_path": files["fl"], "prev_frame_path": files["a0"], "next_frame_path": files["a1"]},
                {"pair_id": "c_exp", "split": "calib", "series": "DEMON_SLAYER", "category": "explosion", "label": "explosion", "frame0_path": files["a0"], "frame1_path": files["ex"], "prev_frame_path": files["a0"], "next_frame_path": files["a1"]},
                {"pair_id": "c_pan", "split": "calib", "series": "DEMON_SLAYER", "category": "fast_pan", "label": "fast_pan", "frame0_path": files["a0"], "frame1_path": files["pn"], "prev_frame_path": files["a0"], "next_frame_path": files["pn"]},
                {"pair_id": "c_smear", "split": "calib", "series": "DEMON_SLAYER", "category": "smear", "label": "smear", "frame0_path": files["a0"], "frame1_path": files["sm"], "prev_frame_path": files["a0"], "next_frame_path": files["a1"]},
                # Test split (JUJUTSU_KAISEN — seri disjoint!)
                {"pair_id": "t_cut1", "split": "test", "series": "JUJUTSU_KAISEN", "category": "cut", "label": "cut", "frame0_path": files["a0"], "frame1_path": files["b0"], "prev_frame_path": files["a0"], "next_frame_path": files["b0"]},
                {"pair_id": "t_cut2", "split": "test", "series": "JUJUTSU_KAISEN", "category": "cut", "label": "cut", "frame0_path": files["b1"], "frame1_path": files["a1"], "prev_frame_path": files["b1"], "next_frame_path": files["a1"]},
                {"pair_id": "t_flash", "split": "test", "series": "JUJUTSU_KAISEN", "category": "flash", "label": "flash", "frame0_path": files["a0"], "frame1_path": files["fl"], "prev_frame_path": files["a0"], "next_frame_path": files["a1"]},
                {"pair_id": "t_exp", "split": "test", "series": "JUJUTSU_KAISEN", "category": "explosion", "label": "explosion", "frame0_path": files["a0"], "frame1_path": files["ex"], "prev_frame_path": files["a0"], "next_frame_path": files["a1"]},
                {"pair_id": "t_pan", "split": "test", "series": "JUJUTSU_KAISEN", "category": "fast_pan", "label": "fast_pan", "frame0_path": files["a0"], "frame1_path": files["pn"], "prev_frame_path": files["a0"], "next_frame_path": files["pn"]},
                {"pair_id": "t_smear", "split": "test", "series": "JUJUTSU_KAISEN", "category": "smear", "label": "smear", "frame0_path": files["a0"], "frame1_path": files["sm"], "prev_frame_path": files["a0"], "next_frame_path": files["a1"]},
            ]

            manifest_csv = td / "multicat_cuts.csv"
            fields = [
                "pair_id",
                "split",
                "series",
                "category",
                "label",
                "frame0_path",
                "frame1_path",
                "prev_frame_path",
                "next_frame_path",
            ]
            with manifest_csv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=fields)
                w.writeheader()
                w.writerows(rows)

            out_json = td / "calib_report.json"
            rc = p0.main(["eval-cuts", "--manifest", str(manifest_csv), "--calibrate", "--out-json", str(out_json)])
            self.assertEqual(rc, 0)
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(rep["series_audit"]["series_disjoint_ok"])
            self.assertEqual(rep["series_audit"]["series_overlap"], [])
            test_sum = rep["test_summary"]
            self.assertGreaterEqual(test_sum["cut_recall"], 0.98)
            self.assertLessEqual(test_sum["flash_false_positive_rate"], 0.02)
            self.assertTrue(test_sum["meets_targets"])
            for cat in l2.CUT_EVAL_MULTICAT_CATEGORIES:
                self.assertIn(cat, test_sum["per_category_metrics"])

            # Fail-closed 1: seri tumpang tindih antara calib dan test WAJIB ditolak
            leaked_pairs = p0.load_cut_eval_manifest(manifest_csv)
            leaked_pairs[-1]["series"] = "DEMON_SLAYER"
            with self.assertRaises(ValueError):
                p0.calibrate_cut_pairs(leaked_pairs, strict_sterile=True)

            # Fail-closed 2: seri holdout & dev unseen WF #30 (hold24 / FATE_GROUP / AKUDAMA / KATSUGEKI) WAJIB ditolak
            for forbidden_ser in ("SOLO_LEVELING", "FATE_GROUP", "AKUDAMA_DRIVE", "KATSUGEKI_TOUKEN_RANBU"):
                bad_ser_pairs = p0.load_cut_eval_manifest(manifest_csv)
                bad_ser_pairs[0]["series"] = forbidden_ser
                with self.assertRaises(ValueError, msg=f"Seri terlarang {forbidden_ser} tidak ditolak!"):
                    p0.calibrate_cut_pairs(bad_ser_pairs, strict_sterile=True)

            # Fail-closed 3: token split val_v3 / test_v3 WAJIB ditolak
            val_pairs = p0.load_cut_eval_manifest(manifest_csv)
            val_pairs[0]["split"] = "val_v3"
            with self.assertRaises(ValueError):
                l2.assert_sterile_cut_calib_pairs(val_pairs, strict_sterile=True)

            # Fail-closed 4: eval-cuts CLI TANPA --calibrate wajib steril secara default!
            bad_cli_csv = td / "bad_eval_akudama.csv"
            bad_rows = [dict(r) for r in rows[:2]]
            bad_rows[0]["series"] = "AKUDAMA_DRIVE"
            with bad_cli_csv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=fields)
                w.writeheader()
                w.writerows(bad_rows)
            with self.assertRaises(ValueError):
                p0.main(["eval-cuts", "--manifest", str(bad_cli_csv)])

            # Default argumen CLI --strict-sterile wajib True
            ev_args = p0.build_arg_parser().parse_args(["eval-cuts", "--manifest", str(manifest_csv)])
            self.assertTrue(ev_args.strict_sterile)

    def test_04_held_frame_guard_pool8_mae_preserves_cadence_and_on_twos_opt_in(self) -> None:
        """Held-frame guard (_pool8_mae_01) menyalin frame identik tanpa mengubah durasi pose; on-twos tetap opt-in."""
        rng = np.random.default_rng(7)
        k0 = _make_cel_scene_a(shift_x=0)
        k1 = _make_cel_scene_a(shift_x=14)
        k2 = _make_cel_scene_a(shift_x=28)

        def _grain(img: np.ndarray) -> np.ndarray:
            noise = rng.integers(-1, 2, size=img.shape, dtype=np.int16)
            return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # 6 frame: [K0, K0_g, K1, K1_g, K1_g, K2] -> 3 pasang identik + 2 pasang bergerak
        seq = np.stack([k0, _grain(k0), k1, _grain(k1), _grain(k1), k2], axis=0)
        calls: List[float] = []

        def _linear_interp(fa: np.ndarray, fc: np.ndarray, t: float) -> np.ndarray:
            calls.append(float(t))
            out = (1.0 - float(t)) * fa.astype(np.float32) + float(t) * fc.astype(np.float32)
            return np.clip(np.round(out), 0, 255).astype(np.uint8)

        out, tel = p0.render_frame_sequence(
            seq,
            interpolator=_linear_interp,
            config=p0.PipelineConfig(
                multiplier=2,
                enable_held_frame_guard=True,
                enable_on_twos_dedup=False,
            ),
        )
        self.assertEqual(out.shape[0], 11)
        self.assertEqual(tel["held_frames_copied"], 3)
        self.assertEqual(tel["interpolated_frames"], 2)
        self.assertEqual(len(calls), 2)
        self.assertEqual(tel["on_twos_spans"], 0)
        self.assertEqual(tel["fallback_reason_counts"]["held_frame"], 3)
        # Slot 1 (antara K0 dan K0_g) harus salinan tepat K0
        self.assertTrue(np.array_equal(out[1], seq[0]))
        # Slot 5 & 7 (antara K1 dan K1_g) harus salinan tepat frame pendahulu
        self.assertTrue(np.array_equal(out[5], seq[2]))
        self.assertTrue(np.array_equal(out[7], seq[3]))

    def test_05_confidence_fallback_frame_level_hflip_and_warp_residual_and_calibration(self) -> None:
        """Confidence fallback frame-level memakai |pred - unflip(pred_flip)| + residual warp |w0 - w1| tanpa training."""
        f0 = _make_cel_scene_a(shift_x=0)
        f1 = _make_cel_scene_a(shift_x=10)

        # Kasus 1: interpolator simetris bersih -> hflip MAE = 0 -> tetap diinterpolasi
        def _clean_interp(fa: np.ndarray, fc: np.ndarray, t: float) -> np.ndarray:
            out = (1.0 - float(t)) * fa.astype(np.float32) + float(t) * fc.astype(np.float32)
            return np.clip(np.round(out), 0, 255).astype(np.uint8)

        out_clean, tel_clean = p0.render_frame_sequence(
            np.stack([f0, f1], axis=0),
            interpolator=_clean_interp,
            config=p0.PipelineConfig(multiplier=2, enable_confidence_fallback=True),
        )
        self.assertEqual(tel_clean["confidence_fallbacks_triggered"], 0)
        self.assertEqual(tel_clean["interpolated_frames"], 1)
        self.assertFalse(np.array_equal(out_clean[1], f0))

        # Kasus 2: interpolator rusak/asimetris (tidak konsisten saat di-hflip) -> fallback frame utuh (0 jahitan)
        def _asymmetric_broken_interp(fa: np.ndarray, fc: np.ndarray, t: float) -> np.ndarray:
            out = (0.5 * fa.astype(np.float32) + 0.5 * fc.astype(np.float32))
            # Artefak berat di separuh kiri saja -> saat di-flip pindah ke kanan -> |pred - unflip(pred_flip)| besar
            out[:, : fa.shape[1] // 2, :] = 250.0
            return np.clip(np.round(out), 0, 255).astype(np.uint8)

        out_broken, tel_broken = p0.render_frame_sequence(
            np.stack([f0, f1], axis=0),
            interpolator=_asymmetric_broken_interp,
            config=p0.PipelineConfig(multiplier=2, enable_confidence_fallback=True),
        )
        self.assertEqual(tel_broken["confidence_fallbacks_triggered"], 1)
        self.assertEqual(tel_broken["interpolated_frames"], 0)
        self.assertEqual(tel_broken["fallback_reason_counts"]["confidence_fallback"], 1)
        self.assertTrue(np.array_equal(out_broken[1], f0))

        # Kasus 3: hflip simetris tetapi residual antar-warp |w0 - w1| sangat besar -> tetap memicu fallback
        def _high_warp_res_detailed(fa: np.ndarray, fc: np.ndarray, t: float) -> l2.DetailedInterpolationResult:
            pred = _clean_interp(fa, fc, t)
            w0 = np.zeros_like(fa)
            w1 = np.full_like(fc, 240)
            return l2.DetailedInterpolationResult(pred_u8=pred, w0_u8=w0, w1_u8=w1, backend="anime_v3")

        out_wres, tel_wres = p0.render_frame_sequence(
            np.stack([f0, f1], axis=0),
            interpolator=_clean_interp,
            detailed_interpolator=_high_warp_res_detailed,
            config=p0.PipelineConfig(multiplier=2, enable_confidence_fallback=True),
        )
        self.assertEqual(tel_wres["confidence_fallbacks_triggered"], 1)
        self.assertTrue(np.array_equal(out_wres[1], f0))

        # Uji kalibrasi ambang confidence fallback (ROC-AUC & FPR<=5%)
        scored = [
            {"risk_score": 0.01, "is_damaged": 0},
            {"risk_score": 0.015, "is_damaged": 0},
            {"risk_score": 0.02, "is_damaged": 0},
            {"risk_score": 0.025, "is_damaged": 0},
            {"risk_score": 0.08, "is_damaged": 1},
            {"risk_score": 0.11, "is_damaged": 1},
            {"risk_score": 0.15, "is_damaged": 1},
        ]
        cal = l2.calibrate_confidence_thresholds(scored, max_clean_fpr=0.05)
        self.assertEqual(cal["roc_auc"], 1.0)
        self.assertLessEqual(cal["fpr_at_selected"], 0.05)
        self.assertEqual(cal["tpr_at_selected"], 1.0)

    def test_06_telemetry_streaks_latency_and_ab_stutter_comparison(self) -> None:
        """Telemetri alasan, % ditahan, max streak, latency, dan A/B stutter flag regresi beruntun."""
        # 7 frame (6 pasang):
        #  pair 0: gerak bersih (tag pixel 0)
        #  pair 1: held frame identik
        #  pair 2, 3, 4: 3 pasang beruntun yang memicu confidence fallback (streak=3 > max_acceptable_streak=2)
        #  pair 5: gerak bersih
        f0 = _make_cel_scene_a(shift_x=0)
        f1 = _make_cel_scene_a(shift_x=6)
        f2 = f1.copy()  # held frame
        f3 = _make_cel_scene_a(shift_x=10)
        f4 = _make_cel_scene_a(shift_x=14)
        f5 = _make_cel_scene_a(shift_x=18)
        f6 = _make_cel_scene_a(shift_x=22)
        # Tandai frame f3, f4, f5 dengan nilai unik di sudut kiri atas (tidak mempengaruhi detektor cut)
        # agar mock interpolator menstimulasi kegagalan asimetris hanya pada pair 2, 3, 4
        f3[0, 0, 0] = 251
        f4[0, 0, 0] = 252
        f5[0, 0, 0] = 253
        seq = np.stack([f0, f1, f2, f3, f4, f5, f6], axis=0)

        def _selective_broken_interp(fa: np.ndarray, fc: np.ndarray, t: float) -> np.ndarray:
            out = (1.0 - float(t)) * fa.astype(np.float32) + float(t) * fc.astype(np.float32)
            # Jika salah satu endpoint bertanda 251..253 pada sudut asli (ataupun setelah flip di kanan atas),
            # buat artefak asimetris di sisi kiri saja -> memicu hflip inconsistency
            is_bad = (
                int(fa[0, 0, 0]) in (251, 252, 253)
                or int(fc[0, 0, 0]) in (251, 252, 253)
                or int(fa[0, -1, 0]) in (251, 252, 253)
                or int(fc[0, -1, 0]) in (251, 252, 253)
            )
            if is_bad and int(fc[0, 0, 0]) != int(fa[0, 0, 0]):
                out[:, : fa.shape[1] // 2, :] = 252.0
            return np.clip(np.round(out), 0, 255).astype(np.uint8)

        ab = p0.run_ab_stutter_benchmark(
            seq,
            interpolator=_selective_broken_interp,
            input_fps=24.0,
            multiplier=2,
            max_acceptable_streak=2,
            max_acceptable_held_pct=20.0,
        )
        m_no = ab["modes"]["no_guard"]
        m_ch = ab["modes"]["cut_and_held"]
        m_full = ab["modes"]["full_l2_confidence"]

        self.assertEqual(m_no["total_held_slots"], 0)
        self.assertEqual(m_no["held_slot_pct"], 0.0)
        self.assertEqual(m_no["max_hold_streak"], 0)
        self.assertFalse(m_no["stutter_regression"])

        self.assertEqual(m_ch["fallback_reason_counts"]["held_frame"], 1)
        self.assertEqual(m_ch["max_hold_streak"], 1)
        self.assertFalse(m_ch["stutter_regression"])

        self.assertGreaterEqual(m_full["fallback_reason_counts"]["confidence_fallback"], 3)
        self.assertGreaterEqual(m_full["max_hold_streak"], 3)
        self.assertTrue(m_full["stutter_regression"])
        self.assertTrue(ab["deltas_full_vs_cut_and_held"]["stutter_regression_introduced"])
        self.assertGreater(m_full["held_slot_pct"], m_ch["held_slot_pct"])
        self.assertGreaterEqual(m_full["total_render_latency_ms"], 0.0)

    def test_07_e2e_render_video_file_anime_v3_and_l2_guards_dry_run_cpu(self) -> None:
        """Uji E2E render_video_file dengan backend anime_v3 riil (CPU) + held-frame + confidence fallback."""
        from model.IFNet_AnimeV3 import build_ifnet_anime_v3, save_anime_v3_checkpoint

        with tempfile.TemporaryDirectory(prefix="p0_v3_e2e_") as tmp:
            td = Path(tmp)
            v3_ckpt = td / "v3_e2e.pt"
            model_v3 = build_ifnet_anime_v3(backbone_ckpt_path=None, device="cpu")
            save_anime_v3_checkpoint(model_v3, v3_ckpt, metadata={"purpose": "e2e_30e"})

            in_mp4 = td / "in.mp4"
            out_mp4 = td / "out_v3.mp4"
            tel_json = td / "out_v3.telemetry.json"
            in_mp4.write_bytes(b"mock_input")

            a0 = _make_cel_scene_a(h=128, w=128, shift_x=0)
            a0_dup = a0.copy()
            a1 = _make_cel_scene_a(h=128, w=128, shift_x=8)
            b0 = _make_cel_scene_b(h=128, w=128, variant=0)
            src = np.stack([a0, a0_dup, a1, b0], axis=0)

            encoded: Dict[str, Any] = {}

            def _mock_probe(_p: Path) -> Dict[str, Any]:
                return {
                    "width": 128,
                    "height": 128,
                    "fps": 24.0,
                    "color_range": "tv",
                    "nb_frames": 4,
                    "has_audio": False,
                    "vfr_detected": False,
                }

            def _mock_decode(_p: Path, _info: Any, _mf: int) -> np.ndarray:
                return src.copy()

            def _mock_encode(arr: np.ndarray, out_p: Path, fps_out: float, crf: int, _aud: Any) -> None:
                encoded["shape"] = arr.shape
                encoded["fps_out"] = fps_out
                out_p.write_bytes(b"mock_mp4")

            cfg = p0.PipelineConfig(
                backend="anime_v3",
                multiplier=2,
                hard_cut_guard=True,
                enable_held_frame_guard=True,
                enable_confidence_fallback=True,
                conf_flip_mae_thr=0.50,
                conf_flip_p95_thr=0.90,
                conf_warp_res_mae_thr=0.90,
                conf_combined_risk_thr=0.90,
            )
            tel = p0.render_video_file(
                input_path=in_mp4,
                output_path=out_mp4,
                config=cfg,
                ckpt_path=v3_ckpt,
                scale=1.0,
                device_str="cpu",
                telemetry_path=tel_json,
                probe_fn=_mock_probe,
                decode_fn=_mock_decode,
                encode_fn=_mock_encode,
            )
            self.assertEqual(encoded["shape"], (7, 128, 128, 3))
            self.assertEqual(tel["backend"], "anime_v3")
            self.assertIn("backend_meta", tel)
            self.assertEqual(tel["backend_meta"]["backend"], "anime_v3")
            self.assertEqual(len(tel["backend_meta"]["ckpt_sha256"]), 64)
            self.assertEqual(tel["held_frames_copied"], 1)
            self.assertEqual(tel["hard_cuts_held"], 1)
            self.assertEqual(tel["interpolated_frames"], 1)
            self.assertEqual(tel["total_synthetic_slots"], 3)
            self.assertEqual(tel["total_held_slots"], 2)
            self.assertTrue(tel_json.is_file())
            loaded_tel = json.loads(tel_json.read_text(encoding="utf-8"))
            self.assertEqual(loaded_tel["backend"], "anime_v3")
            self.assertTrue(loaded_tel["flags"]["enable_held_frame_guard"])
            self.assertTrue(loaded_tel["flags"]["enable_confidence_fallback"])

    def test_08_rev2_regressions_zero_flash_fail_closed_and_on_twos_stutter_detection(self) -> None:
        """Uji regresi Rev 2 (#398): n_flash==0 fail-closed, stutter on-twos terdeteksi, dan AKUDAMA/KATSUGEKI diblokir."""
        # 1) Fail-closed saat n_flash == 0 (summarize_multicat_cut_rows & calibrate_cut_pairs)
        rows_no_flash = [
            {"label": "hard_cut", "category": "cut", "is_hard_cut": True},
            {"label": "hard_cut", "category": "cut", "is_hard_cut": True},
            {"label": "normal", "category": "fast_pan", "is_hard_cut": False},
        ]
        mc = l2.summarize_multicat_cut_rows(rows_no_flash)
        self.assertEqual(mc["n_flash"], 0)
        self.assertIsNone(mc["flash_false_positive_rate"])
        self.assertTrue(mc["meets_cut_recall_target"])
        self.assertFalse(mc["meets_flash_fpr_target"])
        self.assertFalse(mc["meets_targets"])

        a0 = _make_cel_scene_a(shift_x=0)
        a1 = _make_cel_scene_a(shift_x=4)
        b0 = _make_cel_scene_b(variant=0)
        no_flash_pairs = [
            {"pair_id": "c1", "split": "calib", "series": "DEMON_SLAYER", "category": "cut", "label": "cut", "frame0": a0, "frame1": b0},
            {"pair_id": "c2", "split": "calib", "series": "DEMON_SLAYER", "category": "normal", "label": "normal", "frame0": a0, "frame1": a1},
            {"pair_id": "t1", "split": "test", "series": "JUJUTSU_KAISEN", "category": "cut", "label": "cut", "frame0": a0, "frame1": b0},
            {"pair_id": "t2", "split": "test", "series": "JUJUTSU_KAISEN", "category": "normal", "label": "normal", "frame0": a0, "frame1": a1},
        ]
        cal_no_flash = p0.calibrate_cut_pairs(no_flash_pairs, strict_sterile=True)
        self.assertFalse(cal_no_flash["calibration_summary"]["meets_flash_fpr_target"])
        self.assertFalse(cal_no_flash["calibration_summary"]["meets_targets"])
        self.assertFalse(cal_no_flash["test_summary"]["meets_flash_fpr_target"])
        self.assertFalse(cal_no_flash["test_summary"]["meets_targets"])

        # 2) Simulasi on-twos (#698): 12 pose unik diulang 2x -> 24 frame, 23 pasang (12 held + 11 gerak = 52.17% held, streak=1)
        poses: List[np.ndarray] = []
        for i in range(12):
            fr = _make_cel_scene_a(shift_x=(-20 + ((i * 11) % 44)))
            # Geser balok karakter besar agar _pool8_mae_01 antar pose nyata >> 0.008 (bukan held-frame)
            bx = 8 + (i * 8) % 88
            fr[24:96, bx : bx + 28, :] = (235, 130, 45)
            poses.append(fr)
        on_twos_seq: List[np.ndarray] = []
        for pose in poses:
            on_twos_seq.append(pose.copy())
            on_twos_seq.append(pose.copy())
        seq_arr = np.stack(on_twos_seq, axis=0)

        # Kasus A: confidence fallback agresif gagal pada semua pasangan bergerak -> held 52.2% -> 100%, streak 1 -> 23
        def _always_broken_interp(fa: np.ndarray, fc: np.ndarray, t: float) -> np.ndarray:
            out = (0.5 * fa.astype(np.float32) + 0.5 * fc.astype(np.float32))
            out[:, : fa.shape[1] // 2, :] = 250.0
            return np.clip(np.round(out), 0, 255).astype(np.uint8)

        ab_bad = p0.run_ab_stutter_benchmark(
            seq_arr,
            interpolator=_always_broken_interp,
            input_fps=24.0,
            multiplier=2,
            max_acceptable_streak=2,
            max_acceptable_held_pct=15.0,
        )
        ch_bad = ab_bad["modes"]["cut_and_held"]
        full_bad = ab_bad["modes"]["full_l2_confidence"]
        self.assertGreater(ch_bad["held_slot_pct"], 50.0)
        self.assertEqual(ch_bad["max_hold_streak"], 1)
        self.assertTrue(ch_bad["stutter_regression"])  # sudah > 15% karena natural on-twos
        self.assertEqual(full_bad["held_slot_pct"], 100.0)
        self.assertEqual(full_bad["max_hold_streak"], 23)
        self.assertTrue(ab_bad["deltas_full_vs_cut_and_held"]["stutter_regression_introduced"])

        # Kasus B: interpolator bersih (0 confidence fallback pada klip on-twos yang sama) -> tidak ada false alarm
        def _clean_interp(fa: np.ndarray, fc: np.ndarray, t: float) -> np.ndarray:
            out = (1.0 - float(t)) * fa.astype(np.float32) + float(t) * fc.astype(np.float32)
            return np.clip(np.round(out), 0, 255).astype(np.uint8)

        ab_ok = p0.run_ab_stutter_benchmark(
            seq_arr,
            interpolator=_clean_interp,
            input_fps=24.0,
            multiplier=2,
            max_acceptable_streak=2,
            max_acceptable_held_pct=15.0,
        )
        self.assertEqual(ab_ok["modes"]["full_l2_confidence"]["fallback_reason_counts"]["confidence_fallback"], 0)
        self.assertFalse(ab_ok["deltas_full_vs_cut_and_held"]["stutter_regression_introduced"])


if __name__ == "__main__":
    unittest.main()
