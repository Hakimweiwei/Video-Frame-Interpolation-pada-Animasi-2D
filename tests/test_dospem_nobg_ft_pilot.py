"""
Unit & end-to-end offline integration tests untuk `scripts/08e_run_dospem_nobg_ft_pilot.py`.

Seluruh pengujian berjalan 100% offline di dalam `tempfile.TemporaryDirectory`:
  * 0 eksekusi GPU nyata
  * 0 unduhan bobot ONNX / DISTS / LPIPS
  * 0 penulisan ke `08_VISUAL_COMPARISON/`
"""

from __future__ import annotations

import contextlib
import csv
import importlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

m08e = importlib.import_module("scripts.08e_run_dospem_nobg_ft_pilot")
m08d = importlib.import_module("scripts.08d_build_dospem_bg_vs_full_demo")
from scripts.vfi_v2.blind_ab_packager import _probe_frame_count
from scripts.vfi_v2.character_bg_roi import AnimeCharacterSegmenter


def _make_synthetic_frame(h: int, w: int, cx: int, cy: int, radius: int, bg_val: int, fg_rgb: Tuple[int, int, int]) -> np.ndarray:
    """Buat frame RGB uint8 sintetis dengan latar bergradien lembut dan kotak karakter tegas."""
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[..., 0] = np.clip((bg_val + (xx * 40) // max(1, w)) % 255, 0, 255)
    img[..., 1] = np.clip((bg_val + 30 + (yy * 40) // max(1, h)) % 255, 0, 255)
    img[..., 2] = np.clip((bg_val + 70) % 255, 0, 255)
    y0, y1 = max(0, cy - radius), min(h, cy + radius)
    x0, x1 = max(0, cx - radius), min(w, cx + radius)
    img[y0:y1, x0:x1] = fg_rgb
    return img


def _synthetic_alpha_fn(rgb_u8: np.ndarray) -> np.ndarray:
    """Detektor karakter sintetis: piksel merah dominan (`R > 200` dan `G < 80`) -> alpha = 1.0."""
    mask = (rgb_u8[..., 0] > 200) & (rgb_u8[..., 1] < 80)
    return mask.astype(np.float32)


def _create_junction_or_symlink(link_path: Path, target_dir: Path) -> bool:
    """Buat NTFS Junction nyata di Windows (atau symlink di OS lain) untuk uji cross-root."""
    if os.name == "nt":
        res = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link_path), str(target_dir)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
        )
        return res.returncode == 0 and link_path.exists()
    os.symlink(str(target_dir), str(link_path), target_is_directory=True)
    return link_path.exists()


class TestPilotImportAndPaths(unittest.TestCase):
    def test_import_zero_side_effects_and_cli_parse(self) -> None:
        code = (
            "import sys, importlib; "
            "m = importlib.import_module('scripts.08e_run_dospem_nobg_ft_pilot'); "
            "bad = [k for k in ('torch', 'lpips', 'onnxruntime', 'huggingface_hub') if k in sys.modules]; "
            "assert not bad, f'Side-effect imports detected: {bad}'; "
            "print('OK')"
        )
        res = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=str(ROOT),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"stderr={res.stderr}")
        self.assertIn("OK", res.stdout)

        args = m08e.parse_args(
            ["--stage", "prep", "--resume", "--train-n", "600", "--val-n", "240", "--epochs", "5", "--batch-size", "4"]
        )
        self.assertEqual(args.stage, "prep")
        self.assertTrue(args.resume)
        self.assertEqual(args.train_n, 600)
        self.assertEqual(args.val_n, 240)
        self.assertEqual(args.epochs, 5)
        self.assertEqual(args.batch_size, 4)
        self.assertAlmostEqual(args.tau_route, 130.512)

        with self.assertRaises(SystemExit):
            m08e.parse_args(["--train-n", "0"])
        with self.assertRaises(SystemExit):
            m08e.parse_args(["--max-frames", "2"])

    def test_lexical_path_validation_allows_junction_and_blocks_traversal(self) -> None:
        with tempfile.TemporaryDirectory(prefix="vfi_08e_junc_") as tmp:
            base = Path(tmp)
            root_d = base / "drive_d"
            ext_e = base / "drive_e_val"
            (root_d / "05_PATCHES_576_V2").mkdir(parents=True)
            ext_e.mkdir(parents=True)

            sample_file = ext_e / "CHAINSAW_MAN_sample.png"
            Image.fromarray(np.full((8, 8, 3), 120, dtype=np.uint8)).save(sample_file)

            junc = root_d / "05_PATCHES_576_V2" / "val_1080p"
            created = _create_junction_or_symlink(junc, ext_e)
            self.assertTrue(created, "Gagal membuat NTFS Junction / symlink untuk uji path")

            rel = "05_PATCHES_576_V2/val_1080p/CHAINSAW_MAN_sample.png"
            resolved_via_helper = m08e.resolve_safe_relpath(root_d, rel)
            self.assertTrue(resolved_via_helper.is_file())
            # Buktikan path resolve benar-benar berada di luar root_d (seperti D: -> E:),
            # namun helper leksikal tetap menerimanya dengan aman.
            self.assertFalse(resolved_via_helper.resolve().is_relative_to(root_d.resolve()))

            for bad in (
                "",
                "../escape.png",
                "a/b/../../escape.png",
                "/etc/passwd",
                "C:/Windows/win.ini",
                r"E:\Projek\escape.png",
                r"\\server\share\file.png",
                "~/secret.png",
            ):
                with self.assertRaises(ValueError, msg=f"Seharusnya menolak {bad!r}"):
                    m08e.resolve_safe_relpath(root_d, bad)


class TestPilotSamplingAndCrop(unittest.TestCase):
    def test_stratified_sampling_balances_franchises_and_caps_per_clip(self) -> None:
        crops_rows: List[Dict[str, str]] = []
        v2_rows: List[Dict[str, str]] = []
        # 11 franchise sintetis, masing-masing 4 klip x 8 triplet (campuran High/Low + baris kosong).
        for f_idx in range(11):
            fr = f"FRANCHISE_{f_idx:02d}"
            for c_idx in range(4):
                cid = f"CLIP_{f_idx:02d}_{c_idx:02d}"
                for t_idx in range(8):
                    tid = f"{cid}_T{t_idx:03d}"
                    mcat = "High" if t_idx < 4 else "Low"
                    crops_rows.append(
                        {
                            "triplet_id": tid,
                            "clip_id": cid,
                            "Series_Group_ID": fr,
                            "stratum_v2": "strict_clean",
                            "t_pts": "0.5",
                            "x0": "100",
                            "y0": "100",
                        }
                    )
                    v2_rows.append(
                        {
                            "triplet_id": tid,
                            "clip_id": cid,
                            "Series_Group_ID": fr,
                            "motion_category": mcat,
                            "idx_A": str(t_idx * 2),
                            "idx_B": str(t_idx * 2 + 1),
                            "idx_C": str(t_idx * 2 + 2),
                            "t_pts": "0.5",
                            "video_path": f"02_CLIPS_APPROVED/clips/{fr}/{cid}.mp4",
                        }
                    )
        # Tambahkan baris dengan motion_category kosong (harus disaring keluar).
        crops_rows.append(
            {
                "triplet_id": "EMPTY_MOT",
                "clip_id": "CLIP_00_00",
                "Series_Group_ID": "FRANCHISE_00",
                "stratum_v2": "strict_clean",
                "t_pts": "0.5",
                "x0": "0",
                "y0": "0",
            }
        )
        v2_rows.append(
            {
                "triplet_id": "EMPTY_MOT",
                "clip_id": "CLIP_00_00",
                "Series_Group_ID": "FRANCHISE_00",
                "motion_category": "",
                "idx_A": "0",
                "idx_B": "1",
                "idx_C": "2",
                "t_pts": "0.5",
                "video_path": "02_CLIPS_APPROVED/clips/FRANCHISE_00/CLIP_00_00.mp4",
            }
        )

        joined = m08e.join_train_manifests(crops_rows, v2_rows)
        self.assertEqual(len(joined), 11 * 4 * 8)

        sel1 = m08e.select_stratified_train_triplets(joined, n_high=55, n_low=55, max_per_clip=5, seed=42)
        sel2 = m08e.select_stratified_train_triplets(joined, n_high=55, n_low=55, max_per_clip=5, seed=42)
        self.assertEqual([r["triplet_id"] for r in sel1], [r["triplet_id"] for r in sel2])
        self.assertEqual(len(sel1), 110)
        self.assertEqual(sum(1 for r in sel1 if r["motion_category"] == "High"), 55)
        self.assertEqual(sum(1 for r in sel1 if r["motion_category"] == "Low"), 55)

        fr_counts = Counter(r["Series_Group_ID"] for r in sel1)
        self.assertEqual(len(fr_counts), 11)
        self.assertTrue(all(v == 10 for v in fr_counts.values()), f"Franchise tidak seimbang: {fr_counts}")

        clip_counts = Counter(r["clip_id"] for r in sel1)
        self.assertLessEqual(max(clip_counts.values()), 5)

    def test_compute_char_motion_crop_576_priorities_and_no_resize(self) -> None:
        h, w = 1080, 1920
        # Kasus 1: ada karakter diam di (200, 200) DAN karakter bergerak di (1400, 700).
        a = np.full((h, w, 3), 20, dtype=np.uint8)
        b = a.copy()
        c = a.copy()
        a[180:220, 180:220] = (230, 10, 10)
        b[180:220, 180:220] = (230, 10, 10)
        c[180:220, 180:220] = (230, 10, 10)
        # Karakter bergerak jauh di kanan bawah.
        a[660:720, 1340:1400] = (240, 20, 20)
        b[670:730, 1380:1440] = (240, 20, 20)
        c[680:740, 1420:1480] = (240, 20, 20)
        aa, ab, ac = _synthetic_alpha_fn(a), _synthetic_alpha_fn(b), _synthetic_alpha_fn(c)
        x0, y0, src = m08e.compute_char_motion_crop_576(a, b, c, aa, ab, ac, fallback_xy=(10, 10), crop_size=576)
        self.assertEqual(src, "char_motion_centroid")
        self.assertGreater(x0, 900)
        self.assertGreater(y0, 350)
        self.assertEqual(b[y0 : y0 + 576, x0 : x0 + 576].shape, (576, 576, 3))

        # Kasus 2: karakter diam (A == B == C) -> fallback ke centroid mask karakter.
        x0_s, y0_s, src_s = m08e.compute_char_motion_crop_576(a, a, a, aa, aa, aa, fallback_xy=(10, 10), crop_size=576)
        self.assertEqual(src_s, "char_mask_centroid")
        self.assertTrue(0 <= x0_s <= w - 576 and 0 <= y0_s <= h - 576)

        # Kasus 3: alpha kosong -> fallback ke manifest (x0, y0) dengan clamp batas frame.
        zeros = np.zeros((h, w), dtype=np.float32)
        x0_f, y0_f, src_f = m08e.compute_char_motion_crop_576(
            a, b, c, zeros, zeros, zeros, fallback_xy=(1800, 900), crop_size=576
        )
        self.assertEqual(src_f, "manifest_fallback")
        self.assertEqual((x0_f, y0_f), (w - 576, h - 576))

        # Kasus 4: frame lebih kecil dari crop_size -> wajib error (tanpa resize).
        tiny = np.zeros((300, 300, 3), dtype=np.uint8)
        tiny_a = np.zeros((300, 300), dtype=np.float32)
        with self.assertRaises(ValueError):
            m08e.compute_char_motion_crop_576(tiny, tiny, tiny, tiny_a, tiny_a, tiny_a, crop_size=576)

    def test_decode_selected_frames_bt709_single_pass_real_ffmpeg(self) -> None:
        with tempfile.TemporaryDirectory(prefix="vfi_08e_ff_") as tmp:
            mp4 = Path(tmp) / "synth.mp4"
            colors = [
                (220, 20, 20),
                (20, 220, 20),
                (20, 20, 220),
                (220, 220, 20),
                (220, 20, 220),
                (20, 220, 220),
            ]
            frames = [np.full((64, 64, 3), c, dtype=np.uint8) for c in colors]
            n_enc = m08d.default_encode_mp4(frames, mp4, fps=24, crf=0)
            self.assertEqual(n_enc, 6)

            decoded = m08e._decode_selected_frames_bt709(mp4, [0, 2, 5], color_range_tag="tv")
            self.assertEqual(sorted(decoded.keys()), [0, 2, 5])
            for idx in (0, 2, 5):
                self.assertEqual(decoded[idx].shape, (64, 64, 3))
                self.assertEqual(decoded[idx].dtype, np.uint8)
            # Pastikan frame 0 dominan merah, frame 2 dominan biru, frame 5 dominan cyan (G & B tinggi).
            self.assertGreater(float(decoded[0][..., 0].mean()), float(decoded[0][..., 2].mean()) + 100.0)
            self.assertGreater(float(decoded[2][..., 2].mean()), float(decoded[2][..., 0].mean()) + 100.0)
            self.assertGreater(float(decoded[5][..., 1].mean()), float(decoded[5][..., 0].mean()) + 100.0)


class TestPilotDatasetAndEndToEndPipeline(unittest.TestCase):
    def test_identical_rng_and_arm_transforms_in_train_dataset(self) -> None:
        import torch

        with tempfile.TemporaryDirectory(prefix="vfi_08e_ds_") as tmp:
            prep_dir = Path(tmp) / "prep"
            rows = []
            for idx in range(3):
                tid = f"T_{idx:03d}"
                fa = _make_synthetic_frame(64, 64, 24 + idx * 4, 28, 12, 60 + idx * 10, (240, 20, 20))
                fb = _make_synthetic_frame(64, 64, 28 + idx * 4, 30, 12, 60 + idx * 10, (240, 20, 20))
                fc = _make_synthetic_frame(64, 64, 32 + idx * 4, 32, 12, 60 + idx * 10, (240, 20, 20))
                aa, ab, ac = _synthetic_alpha_fn(fa), _synthetic_alpha_fn(fb), _synthetic_alpha_fn(fc)
                for k, im, al in zip("ABC", (fa, fb, fc), (aa, ab, ac)):
                    m08e._save_image_atomic(im, prep_dir / f"train_crops/{tid}_{k}.png")
                    m08e._save_alpha_atomic(al, prep_dir / f"train_crops/{tid}_alpha_{k}.png")
                rows.append(
                    {
                        "triplet_id": tid,
                        "t_pts": "0.333333",
                        "rel_A": f"train_crops/{tid}_A.png",
                        "rel_B": f"train_crops/{tid}_B.png",
                        "rel_C": f"train_crops/{tid}_C.png",
                        "alpha_A_rel": f"train_crops/{tid}_alpha_A.png",
                        "alpha_B_rel": f"train_crops/{tid}_alpha_B.png",
                        "alpha_C_rel": f"train_crops/{tid}_alpha_C.png",
                    }
                )

            ds_nobg = m08e.make_pilot_train_dataset(prep_dir, rows, arm="ft_nobg", seed=42, subcrop_size=48)
            ds_full = m08e.make_pilot_train_dataset(prep_dir, rows, arm="ft_fullbg", seed=42, subcrop_size=48)
            ds_cw = m08e.make_pilot_train_dataset(prep_dir, rows, arm="ft_char_weighted", seed=42, subcrop_size=48)

            for ep in (0, 1):
                ds_nobg.epoch = ep
                ds_full.epoch = ep
                ds_cw.epoch = ep
                for idx in range(len(rows)):
                    a_n, b_n, c_n, sw_n, t_n, id_n = ds_nobg[idx]
                    a_f, b_f, c_f, sw_f, t_f, id_f = ds_full[idx]
                    a_w, b_w, c_w, sw_w, t_w, id_w = ds_cw[idx]

                    self.assertEqual((id_n, id_f, id_w), (rows[idx]["triplet_id"],) * 3)
                    self.assertTrue(torch.equal(t_n, t_f) and torch.equal(t_f, t_w))
                    self.assertTrue(torch.equal(a_f, a_w) and torch.equal(b_f, b_w) and torch.equal(c_f, c_w))
                    self.assertEqual(tuple(a_f.shape), (3, 48, 48))
                    self.assertEqual(tuple(sw_w.shape), (1, 48, 48))

                    # `ft_char_weighted` -> spatial_weight = 1 + 2 * alpha_B dalam [1, 3].
                    alpha_b_recovered = (sw_w - 1.0) / 2.0
                    self.assertTrue(bool(((sw_w >= 1.0 - 1e-6) & (sw_w <= 3.0 + 1e-6)).all()))
                    # `ft_nobg` -> B = B_full * alpha_B tepat sama!
                    self.assertTrue(torch.allclose(b_n, b_f * alpha_b_recovered, atol=1e-5))
                    # Piksel latar (alpha_B == 0) pada `ft_nobg` benar-benar 0 (hitam).
                    bg_mask = alpha_b_recovered < 0.01
                    self.assertTrue(bool(bg_mask.any()))
                    self.assertEqual(float(b_n[:, bg_mask[0]].abs().max().item()), 0.0)

    def test_end_to_end_offline_pipeline_and_resume(self) -> None:
        import torch
        from torch import nn

        class _TinyFlownet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv = nn.Conv2d(6, 3, kernel_size=3, padding=1)

            def forward(self, a: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
                return 0.5 * (a + c) + 0.05 * torch.tanh(self.conv(torch.cat([a, c], dim=1)))

        class _TinyPilotWrapper(nn.Module):
            """Model CPU mungil dengan grup `flownet.*` + `head.*` agar `optimizer_for` menguji kedua LR."""

            def __init__(self) -> None:
                super().__init__()
                self.flownet = _TinyFlownet()
                self.head = nn.Conv2d(3, 3, kernel_size=1)
                nn.init.zeros_(self.head.weight)
                nn.init.zeros_(self.head.bias)

            def forward(self, a: torch.Tensor, c: torch.Tensor, timestep=0.5) -> torch.Tensor:
                base = self.flownet(a, c)
                return torch.clamp(base + 0.05 * torch.tanh(self.head(base)), 0.0, 1.0)

        class _TinyPerceptualLoss(nn.Module):
            def forward(self, pred: torch.Tensor, target: torch.Tensor, require_grad: bool = False) -> torch.Tensor:
                return (pred - target).abs().mean()

        with tempfile.TemporaryDirectory(prefix="vfi_08e_e2e_") as tmp:
            base = Path(tmp)
            data_root = base / "data_root"
            ext_val = base / "external_e_val"
            out_dir = base / "pilot_out"
            (data_root / "06_CHECKPOINTS/colab_v2_r3").mkdir(parents=True)
            (data_root / "04_TRIPLETS/v2").mkdir(parents=True)
            (data_root / "05_PATCHES_576_V2").mkdir(parents=True)
            (data_root / "02_CLIPS_APPROVED/clips/FR_A").mkdir(parents=True)
            (data_root / "02_CLIPS_APPROVED/clips/FR_B").mkdir(parents=True)
            ext_val.mkdir(parents=True)

            # Pasang NTFS Junction untuk `val_1080p` menunjuk direktori di luar `data_root`.
            junc = data_root / "05_PATCHES_576_V2" / "val_1080p"
            self.assertTrue(_create_junction_or_symlink(junc, ext_val))

            # Buat 2 klip train sintetis (96x96, 8 frame) dengan 2 triplet yang berbagi frame idx=2
            # untuk membuktikan decode 1-pass per klip & deduplikasi segmentasi per frame unik.
            clip_frames_store: Dict[str, List[np.ndarray]] = {}
            train_crops_rows: List[Dict[str, str]] = []
            train_v2_rows: List[Dict[str, str]] = []
            for f_idx, fr in enumerate(("FR_A", "FR_B")):
                cid = f"CLIP_TR_{f_idx}"
                vrel = f"02_CLIPS_APPROVED/clips/{fr}/{cid}.mp4"
                vpath = data_root / vrel
                vpath.write_bytes(b"synthetic-placeholder")
                frames = [
                    _make_synthetic_frame(96, 96, 26 + k * 5, 44, 14, 50 + f_idx * 25, (235, 15, 15))
                    for k in range(8)
                ]
                clip_frames_store[cid] = frames
                # Triplet 0 (High): (0, 1, 2); Triplet 1 (Low): (2, 3, 4) -> frame 2 dipakai bersama!
                for t_idx, (ia, ib, ic, mcat) in enumerate(((0, 1, 2, "High"), (2, 3, 4, "Low"))):
                    tid = f"{cid}_T{t_idx}"
                    train_crops_rows.append(
                        {
                            "triplet_id": tid,
                            "clip_id": cid,
                            "Series_Group_ID": fr,
                            "stratum_v2": "strict_clean",
                            "t_pts": "0.5",
                            "x0": "8",
                            "y0": "8",
                        }
                    )
                    train_v2_rows.append(
                        {
                            "triplet_id": tid,
                            "clip_id": cid,
                            "Series_Group_ID": fr,
                            "motion_category": mcat,
                            "idx_A": str(ia),
                            "idx_B": str(ib),
                            "idx_C": str(ic),
                            "t_pts": "0.5",
                            "video_path": vrel,
                        }
                    )

            m08e._write_csv_atomic(
                train_crops_rows,
                ["triplet_id", "clip_id", "Series_Group_ID", "stratum_v2", "t_pts", "x0", "y0"],
                data_root / m08e.TRAIN_CROPS_MANIFEST_REL,
            )
            m08e._write_csv_atomic(
                train_v2_rows,
                ["triplet_id", "clip_id", "Series_Group_ID", "motion_category", "idx_A", "idx_B", "idx_C", "t_pts", "video_path"],
                data_root / m08e.TRAIN_TRIPLETS_V2_REL,
            )

            # Buat 4 triplet Val (2 HM + 2 LM) di folder eksternal lewat NTFS Junction.
            val_rows: List[Dict[str, str]] = []
            for v_idx in range(4):
                fr = "VAL_FR_0" if v_idx < 2 else "VAL_FR_1"
                mcat = "High" if v_idx % 2 == 0 else "Low"
                tid = f"VAL_T{v_idx}"
                cid = f"CLIP_VAL_{v_idx}"
                sub = ext_val / fr
                sub.mkdir(parents=True, exist_ok=True)
                fa = _make_synthetic_frame(80, 96, 28 + v_idx * 3, 40, 14, 70, (240, 10, 10))
                fb = _make_synthetic_frame(80, 96, 32 + v_idx * 3, 40, 14, 70, (240, 10, 10))
                fc = _make_synthetic_frame(80, 96, 36 + v_idx * 3, 40, 14, 70, (240, 10, 10))
                for k, im in zip("ABC", (fa, fb, fc)):
                    Image.fromarray(im).save(sub / f"{tid}_{k}.png")
                val_rows.append(
                    {
                        "triplet_id": tid,
                        "clip_id": cid,
                        "Series_Group_ID": fr,
                        "idx_A": "0",
                        "idx_B": "1",
                        "idx_C": "2",
                        "t_pts": "0.5",
                        "motion_category": mcat,
                        "is_high_motion": str(mcat == "High"),
                        "frame_A_rel": f"05_PATCHES_576_V2/val_1080p/{fr}/{tid}_A.png",
                        "frame_B_rel": f"05_PATCHES_576_V2/val_1080p/{fr}/{tid}_B.png",
                        "frame_C_rel": f"05_PATCHES_576_V2/val_1080p/{fr}/{tid}_C.png",
                    }
                )
            m08e._write_csv_atomic(
                val_rows,
                [
                    "triplet_id", "clip_id", "Series_Group_ID", "idx_A", "idx_B", "idx_C", "t_pts",
                    "motion_category", "is_high_motion", "frame_A_rel", "frame_B_rel", "frame_C_rel",
                ],
                data_root / m08e.VAL_MANIFEST_V2_REL,
            )

            # ---- Stage 1: prep + resume ----
            decode_calls: List[Tuple[str, Tuple[int, ...]]] = []
            seg_calls = [0]

            def _mock_decode(vp: Path, idxs: Sequence[int], crange: str) -> Dict[int, np.ndarray]:
                cid = vp.stem
                decode_calls.append((cid, tuple(sorted(idxs))))
                return {i: clip_frames_store[cid][i].copy() for i in idxs}

            def _counting_seg(rgb_u8: np.ndarray) -> np.ndarray:
                seg_calls[0] += 1
                return _synthetic_alpha_fn(rgb_u8)

            seg = AnimeCharacterSegmenter(predict_fn=_counting_seg)
            prep_res = m08e.run_prep(
                data_root=data_root,
                out_dir=out_dir,
                train_n=4,
                val_n=4,
                max_per_clip=5,
                seed=42,
                crop_size=64,
                resume=False,
                segmenter=seg,
                decode_clip_frames_fn=_mock_decode,
            )
            self.assertEqual(prep_res["train_n"], 4)
            self.assertEqual(prep_res["val_n"], 4)
            # 2 klip -> tepat 2 kali decode 1-pass; tiap klip punya indeks unik (0,1,2,3,4) = 5 frame unik -> 10 seg train + 4 seg val = 14!
            self.assertEqual(len(decode_calls), 2)
            self.assertEqual(prep_res["train_unique_frames_segmented"], 10)
            self.assertEqual(seg_calls[0], 14)

            # Uji `--resume` prep: 0 decode baru & 0 segmentasi baru!
            prep_res_2 = m08e.run_prep(
                data_root=data_root,
                out_dir=out_dir,
                train_n=4,
                val_n=4,
                max_per_clip=5,
                seed=42,
                crop_size=64,
                resume=True,
                segmenter=seg,
                decode_clip_frames_fn=_mock_decode,
            )
            self.assertEqual(prep_res_2["train_skipped_resume"], 4)
            self.assertEqual(prep_res_2["val_skipped_resume"], 4)
            self.assertEqual(len(decode_calls), 2)
            self.assertEqual(seg_calls[0], 14)

            # ---- Stage 2: train (1 epoch -> resume to 2 epochs -> skip resume) ----
            def _model_factory(dev):
                return _TinyPilotWrapper().to(dev)

            def _dists_factory(dev):
                return _TinyPerceptualLoss().to(dev).eval()

            tr1 = m08e.run_train(
                data_root=data_root,
                out_dir=out_dir,
                epochs=1,
                batch_size=2,
                seed=42,
                subcrop_size=48,
                device_arg="cpu",
                resume=False,
                model_factory=_model_factory,
                dists_factory=_dists_factory,
            )
            for arm in m08e.TRAIN_ARMS:
                self.assertEqual(tr1[arm]["status"], "trained")
                self.assertEqual(tr1[arm]["epochs_completed"], 1)
                self.assertTrue((out_dir / "checkpoints" / arm / "ema_final.pt").is_file())
                self.assertTrue((out_dir / "checkpoints" / arm / "last_state.pt").is_file())

            # Pastikan bobot akhir antar-arm memang berbeda (karena transformasi no-bg vs full-bg vs spatial_weight!).
            sd_nobg = torch.load(out_dir / "checkpoints/ft_nobg/ema_final.pt", map_location="cpu", weights_only=True)["model"]
            sd_full = torch.load(out_dir / "checkpoints/ft_fullbg/ema_final.pt", map_location="cpu", weights_only=True)["model"]
            sd_cw = torch.load(out_dir / "checkpoints/ft_char_weighted/ema_final.pt", map_location="cpu", weights_only=True)["model"]
            self.assertFalse(torch.allclose(sd_nobg["flownet.conv.weight"], sd_full["flownet.conv.weight"]))
            self.assertFalse(torch.allclose(sd_cw["flownet.conv.weight"], sd_full["flownet.conv.weight"]))

            # Uji `--resume` skip ketika signature & epochs cocok.
            tr_skip = m08e.run_train(
                data_root=data_root,
                out_dir=out_dir,
                epochs=1,
                batch_size=2,
                seed=42,
                subcrop_size=48,
                device_arg="cpu",
                resume=True,
                model_factory=_model_factory,
                dists_factory=_dists_factory,
            )
            for arm in m08e.TRAIN_ARMS:
                self.assertEqual(tr_skip[arm]["status"], "skipped_resume")

            # Uji `--resume` lanjut dari epoch 1 -> epoch 2 (hapus ema_final.pt & sesuaikan signature epochs=2 di last_state).
            # Jalankan 2 epoch fresh pada arm ft_char_weighted lalu simulasikan interupsi setelah epoch 1:
            ckpt_cw = out_dir / "checkpoints/ft_char_weighted"
            (ckpt_cw / "ema_final.pt").unlink()
            st = torch.load(ckpt_cw / "last_state.pt", map_location="cpu", weights_only=True)
            st["signature"]["epochs"] = 2
            torch.save(st, ckpt_cw / "last_state.pt")
            tr_resumed = m08e.run_train(
                data_root=data_root,
                out_dir=out_dir,
                arms=("ft_char_weighted",),
                epochs=2,
                batch_size=2,
                seed=42,
                subcrop_size=48,
                device_arg="cpu",
                resume=True,
                model_factory=_model_factory,
                dists_factory=_dists_factory,
            )
            self.assertEqual(tr_resumed["ft_char_weighted"]["epochs_completed"], 2)
            self.assertEqual(tr_resumed["ft_char_weighted"]["ema_updates"], 4)  # 2 steps/ep x 2 ep

            # ---- Stage 3: eval (4 arms on full unmasked Val + bg_roi + paired bootstrap CI + resume) ----
            eval_load_count = Counter()

            def _arm_infer_factory(arm: str, dev):
                eval_load_count[arm] += 1
                mod = _TinyPilotWrapper().to(dev).eval()
                if arm != "pretrained":
                    blob = torch.load(out_dir / "checkpoints" / arm / "ema_final.pt", map_location="cpu", weights_only=True)
                    mod.load_state_dict(blob["model"], strict=True)

                @torch.inference_mode()
                def _infer(a_u8: np.ndarray, c_u8: np.ndarray, t_val: float) -> np.ndarray:
                    ta = torch.from_numpy(np.ascontiguousarray(a_u8)).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(dev)
                    tc = torch.from_numpy(np.ascontiguousarray(c_u8)).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(dev)
                    p = mod(ta, tc, t_val).clamp(0.0, 1.0)
                    return (p[0] * 255.0).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()

                return _infer, [mod]

            def _mock_dists_u8(p: np.ndarray, g: np.ndarray) -> float:
                return float(np.abs(p.astype(np.float32) - g.astype(np.float32)).mean() / 255.0)

            def _mock_lpips_u8(p: np.ndarray, g: np.ndarray) -> float:
                return float(np.sqrt(np.mean(((p.astype(np.float32) - g.astype(np.float32)) / 255.0) ** 2)))

            ev = m08e.run_eval(
                data_root=data_root,
                out_dir=out_dir,
                bootstrap_b=100,
                seed=42,
                device_arg="cpu",
                resume=False,
                arm_infer_factory=_arm_infer_factory,
                dists_fn=_mock_dists_u8,
                lpips_fn=_mock_lpips_u8,
            )
            self.assertEqual(ev["n_val_triplets"], 4)
            self.assertEqual(dict(eval_load_count), {a: 1 for a in m08e.EVAL_ARMS})
            self.assertTrue((out_dir / "eval/eval_per_triplet.csv").is_file())
            self.assertTrue((out_dir / "eval/eval_summary_by_arm.csv").is_file())
            self.assertTrue((out_dir / "eval/eval_paired_bootstrap_ci.csv").is_file())
            self.assertTrue((out_dir / "eval/eval_summary.json").is_file())
            # Pastikan `bg_roi_psnr_mean` dan `char_roi_psnr_mean` finite (bukan NaN).
            all_rows = [r for r in ev["summary_by_arm"] if r["split"] == "ALL"]
            self.assertEqual(len(all_rows), 4)
            for r in all_rows:
                self.assertTrue(math.isfinite(r["whole_psnr_mean"]))
                self.assertTrue(math.isfinite(r["char_roi_psnr_mean"]))
                self.assertTrue(math.isfinite(r["bg_roi_psnr_mean"]))
                self.assertTrue(math.isfinite(r["dists_mean"]))
                self.assertTrue(math.isfinite(r["lpips_720p_mean"]))
            self.assertGreater(len(ev["paired_bootstrap_ci"]), 0)

            # Uji `--resume` eval: 0 pemanggilan ulang `_arm_infer_factory`!
            m08e.run_eval(
                data_root=data_root,
                out_dir=out_dir,
                bootstrap_b=100,
                seed=42,
                device_arg="cpu",
                resume=True,
                arm_infer_factory=_arm_infer_factory,
                dists_fn=_mock_dists_u8,
                lpips_fn=_mock_lpips_u8,
            )
            self.assertEqual(dict(eval_load_count), {a: 1 for a in m08e.EVAL_ARMS})

            # ---- Stage 4: render (real 08d.default_encode_mp4 + concat_mp4_files + proof PNG + MD + resume) ----
            synth_clips = [
                {"clip_key": "SYNTH_CLIP_1", "anime": "FIRE_FORCE", "clip_id": "C1", "label": "Synth Clip 1"},
                {"clip_key": "SYNTH_CLIP_2", "anime": "CHAINSAW_MAN", "clip_id": "C2", "label": "Synth Clip 2"},
            ]

            def _mock_clip_loader(spec: Mapping[str, object], droot: Path, n_fr: int) -> List[np.ndarray]:
                base_bg = 40 if spec["clip_key"] == "SYNTH_CLIP_1" else 90
                return [
                    _make_synthetic_frame(96, 128, 30 + k * 8, 48, 16, base_bg, (235, 15, 15))
                    for k in range(n_fr)
                ]

            render_load_count = Counter()

            def _render_infer_factory(arm: str, dev):
                render_load_count[arm] += 1
                return _arm_infer_factory(arm, dev)

            ren = m08e.run_render(
                data_root=data_root,
                out_dir=out_dir,
                clips=synth_clips,
                max_frames=6,
                fps=48,
                crf=18,
                device_arg="cpu",
                resume=False,
                arm_infer_factory=_render_infer_factory,
                clip_frames_loader=_mock_clip_loader,
                segmenter=AnimeCharacterSegmenter(predict_fn=_synthetic_alpha_fn),
                grid_size=(320, 180),
            )
            # 2 klip x (2*6 - 1 = 11 frame) = 22 frame master grid.
            self.assertEqual(ren["master_grid_frames"], 22)
            master_mp4 = Path(ren["master_grid_mp4"])
            self.assertTrue(master_mp4.is_file())
            self.assertEqual(_probe_frame_count(master_mp4, m08d._resolve_exe("ffprobe")), 22)
            self.assertEqual(dict(render_load_count), {a: 1 for a in m08e.EVAL_ARMS})

            self.assertEqual(len(ren["proof_panels"]), 2)
            for p_str in ren["proof_panels"]:
                pp = Path(p_str)
                self.assertTrue(pp.is_file())
                with Image.open(pp) as im:
                    self.assertEqual(im.size, (1920, 720))

            report_md = Path(ren["report_md"])
            self.assertTrue(report_md.is_file())
            md_txt = report_md.read_text(encoding="utf-8")
            for needle in ("`pretrained`", "`ft_nobg`", "`ft_fullbg`", "`ft_char_weighted`", "BG-ROI PSNR", "Paired Bootstrap 95% CI"):
                self.assertIn(needle, md_txt)

            # Uji `--resume` render: 0 pemuatan ulang model arm!
            m08e.run_render(
                data_root=data_root,
                out_dir=out_dir,
                clips=synth_clips,
                max_frames=6,
                fps=48,
                crf=18,
                device_arg="cpu",
                resume=True,
                arm_infer_factory=_render_infer_factory,
                clip_frames_loader=_mock_clip_loader,
                segmenter=AnimeCharacterSegmenter(predict_fn=_synthetic_alpha_fn),
                grid_size=(320, 180),
            )
            self.assertEqual(dict(render_load_count), {a: 1 for a in m08e.EVAL_ARMS})


class TestRealManifestReadOnlyDryRun(unittest.TestCase):
    def test_real_manifests_stratified_dry_selection_readonly(self) -> None:
        crops_p = ROOT / m08e.TRAIN_CROPS_MANIFEST_REL
        v2_p = ROOT / m08e.TRAIN_TRIPLETS_V2_REL
        val_p = ROOT / m08e.VAL_MANIFEST_V2_REL
        if not (crops_p.is_file() and v2_p.is_file() and val_p.is_file()):
            self.skipTest("Manifest dataset lokal tidak tersedia di workspace")

        joined = m08e.join_train_manifests(m08e._read_csv(crops_p), m08e._read_csv(v2_p))
        tr_sel = m08e.select_stratified_train_triplets(joined, n_high=300, n_low=300, max_per_clip=5, seed=42)
        val_sel = m08e.select_stratified_val_triplets(m08e._read_csv(val_p), n_high=120, n_low=120, seed=42)

        self.assertEqual(len(tr_sel), 600)
        self.assertEqual(sum(1 for r in tr_sel if r["motion_category"] == "High"), 300)
        self.assertEqual(sum(1 for r in tr_sel if r["motion_category"] == "Low"), 300)
        self.assertLessEqual(max(Counter(r["clip_id"] for r in tr_sel).values()), 5)
        all_tr_franchises = {r["Series_Group_ID"] for r in joined}
        self.assertEqual({r["Series_Group_ID"] for r in tr_sel}, all_tr_franchises)

        self.assertEqual(len(val_sel), 240)
        self.assertEqual(sum(1 for r in val_sel if r["motion_category"] == "High"), 120)
        self.assertEqual(sum(1 for r in val_sel if r["motion_category"] == "Low"), 120)
        # Seluruh 240 Val harus berasal dari 240 klip unik (<= 1 triplet/klip secara global).
        self.assertEqual(len({r["clip_id"] for r in val_sel}), 240)
        self.assertEqual({r["clip_id"] for r in tr_sel} & {r["clip_id"] for r in val_sel}, set())

        # Validasi leksikal seluruh 240 path Val & sampel video train tanpa memicu error junction.
        for r in val_sel[:10]:
            p_a = m08e.resolve_safe_relpath(ROOT, r["frame_A_rel"])
            self.assertTrue(p_a.is_file(), f"Frame Val via NTFS Junction tidak terbaca: {p_a}")


class TestWave320AuditFixes(unittest.TestCase):
    def test_val_clip_independence_and_clip_level_paired_bootstrap(self) -> None:
        # 1. Ketika klip unik cukup: select_stratified_val_triplets wajib <= 1 triplet/klip secara global (HM+LM).
        val_rows_many: List[Dict[str, str]] = []
        for f_idx, fr in enumerate(("VAL_A", "VAL_B")):
            for c_idx in range(10):
                cid = f"C_{fr}_{c_idx:02d}"
                for t_idx in range(3):
                    mcat = "High" if (c_idx + t_idx) % 2 == 0 else "Low"
                    val_rows_many.append(
                        {
                            "triplet_id": f"{cid}_T{t_idx}",
                            "clip_id": cid,
                            "Series_Group_ID": fr,
                            "idx_A": str(t_idx * 2),
                            "idx_B": str(t_idx * 2 + 1),
                            "idx_C": str(t_idx * 2 + 2),
                            "t_pts": "0.5",
                            "motion_category": mcat,
                            "is_high_motion": str(mcat == "High"),
                            "frame_A_rel": f"val/{cid}_T{t_idx}_A.png",
                            "frame_B_rel": f"val/{cid}_T{t_idx}_B.png",
                            "frame_C_rel": f"val/{cid}_T{t_idx}_C.png",
                        }
                    )
        sel = m08e.select_stratified_val_triplets(val_rows_many, n_high=6, n_low=6, seed=42)
        self.assertEqual(len(sel), 12)
        self.assertEqual(len({r["clip_id"] for r in sel}), 12)

        # 2. Ketika korpus sintetis kecil kehabisan klip unik: tetap spillover rapi tanpa gagal.
        val_rows_small: List[Dict[str, str]] = []
        for c_idx in range(2):
            cid = f"SMALL_C{c_idx}"
            for t_idx in range(4):
                mcat = "High" if t_idx < 2 else "Low"
                val_rows_small.append(
                    {
                        "triplet_id": f"{cid}_T{t_idx}",
                        "clip_id": cid,
                        "Series_Group_ID": "VAL_A",
                        "idx_A": str(t_idx * 2),
                        "idx_B": str(t_idx * 2 + 1),
                        "idx_C": str(t_idx * 2 + 2),
                        "t_pts": "0.5",
                        "motion_category": mcat,
                        "is_high_motion": str(mcat == "High"),
                        "frame_A_rel": f"val/{cid}_T{t_idx}_A.png",
                        "frame_B_rel": f"val/{cid}_T{t_idx}_B.png",
                        "frame_C_rel": f"val/{cid}_T{t_idx}_C.png",
                    }
                )
        sel_small = m08e.select_stratified_val_triplets(val_rows_small, n_high=3, n_low=3, seed=42)
        self.assertEqual(len(sel_small), 6)

        # 3. Paired bootstrap wajib agregasi rata-rata selisih per `clip_id` sebelum resampling:
        #    CLIP_A punya 10 triplet identik dengan diff +10.0, CLIP_B punya 1 triplet dengan diff 0.0.
        #    Rata-rata level klip = (10.0 + 0.0)/2 = 5.0 (n_pairs=2, n_triplets=11), BUKAN 100/11 = 9.09!
        per_triplet: List[Dict[str, object]] = []
        for arm, val_a, val_b in (("pretrained", 20.0, 20.0), ("ft_nobg", 30.0, 20.0)):
            for k in range(10):
                per_triplet.append(
                    {
                        "arm": arm,
                        "triplet_id": f"CA_T{k}",
                        "clip_id": "CLIP_A",
                        "is_high_motion": "True",
                        "whole_psnr": val_a,
                    }
                )
            per_triplet.append(
                {
                    "arm": arm,
                    "triplet_id": "CB_T0",
                    "clip_id": "CLIP_B",
                    "is_high_motion": "True",
                    "whole_psnr": val_b,
                }
            )
        ci_rows = m08e.compute_paired_bootstrap_table(
            per_triplet,
            comparisons=(("ft_nobg", "pretrained"),),
            metrics=("whole_psnr",),
            n_bootstrap=200,
            seed=42,
        )
        hm_row = [r for r in ci_rows if r["split"] == "HM"][0]
        self.assertEqual(hm_row["unit"], "clip")
        self.assertEqual(hm_row["n_pairs"], 2)
        self.assertEqual(hm_row["n_triplets"], 11)
        self.assertAlmostEqual(hm_row["mean_diff"], 5.0, places=6)

    def test_prep_char_coverage_denominator_and_progress_logs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="vfi_08e_cov_log_") as tmp:
            base = Path(tmp)
            data_root = base / "data"
            out_dir = base / "out"
            (data_root / "06_CHECKPOINTS/colab_v2_r3").mkdir(parents=True)
            (data_root / "04_TRIPLETS/v2").mkdir(parents=True)
            (data_root / "05_PATCHES_576_V2/val_1080p/VF").mkdir(parents=True)
            (data_root / "02_CLIPS_APPROVED/clips/FR").mkdir(parents=True)

            # 16 klip train (1 triplet/klip) untuk memicu log progres klip ke-15 & ke-16,
            # serta 3 skenario cakupan karakter penuh vs terpotong tepi vs frame kosong:
            #   - CLIP_00: 100% siluet karakter berada di dalam crop 64x64 -> char_cov == 1.0
            #   - CLIP_01: 2 blok karakter identik (16x16 = 256 px): satu bergerak di (16..32, 16..32)
            #              (masuk crop), satu diam jauh di (110..126, 110..126) (terpotong tepi) -> char_cov == 0.5
            #   - CLIP_02: tanpa karakter sama sekali (full_b == 0) -> char_cov == NaN & union_cov == NaN
            frames_store: Dict[str, List[np.ndarray]] = {}
            crops_rows: List[Dict[str, str]] = []
            v2_rows: List[Dict[str, str]] = []
            for idx in range(16):
                cid = f"CLIP_{idx:02d}"
                tid = f"{cid}_T0"
                vrel = f"02_CLIPS_APPROVED/clips/FR/{cid}.mp4"
                (data_root / vrel).write_bytes(b"placeholder")
                if idx == 1:
                    fa = np.full((128, 128, 3), 30, dtype=np.uint8)
                    fb = fa.copy()
                    fc = fa.copy()
                    # Blob 1 bergerak di sudut kiri atas (16x16 = 256 px) -> masuk crop (x0=0, y0=0)
                    fa[12:28, 12:28] = (240, 10, 10)
                    fb[16:32, 16:32] = (240, 10, 10)
                    fc[20:36, 20:36] = (240, 10, 10)
                    # Blob 2 diam jauh di sudut kanan bawah (16x16 = 256 px) -> di luar crop 64x64!
                    for im in (fa, fb, fc):
                        im[108:124, 108:124] = (240, 10, 10)
                    frames_store[cid] = [fa, fb, fc]
                elif idx == 2:
                    blank = np.full((128, 128, 3), 40, dtype=np.uint8)
                    frames_store[cid] = [blank.copy(), blank.copy(), blank.copy()]
                else:
                    fa = _make_synthetic_frame(128, 128, 50, 50, 10, 40, (240, 10, 10))
                    fb = _make_synthetic_frame(128, 128, 54, 50, 10, 40, (240, 10, 10))
                    fc = _make_synthetic_frame(128, 128, 58, 50, 10, 40, (240, 10, 10))
                    frames_store[cid] = [fa, fb, fc]

                mcat = "High" if idx < 8 else "Low"
                crops_rows.append(
                    {
                        "triplet_id": tid,
                        "clip_id": cid,
                        "Series_Group_ID": "FR",
                        "stratum_v2": "strict_clean",
                        "t_pts": "0.5",
                        "x0": "0",
                        "y0": "0",
                    }
                )
                v2_rows.append(
                    {
                        "triplet_id": tid,
                        "clip_id": cid,
                        "Series_Group_ID": "FR",
                        "motion_category": mcat,
                        "idx_A": "0",
                        "idx_B": "1",
                        "idx_C": "2",
                        "t_pts": "0.5",
                        "video_path": vrel,
                    }
                )
            m08e._write_csv_atomic(
                crops_rows,
                ["triplet_id", "clip_id", "Series_Group_ID", "stratum_v2", "t_pts", "x0", "y0"],
                data_root / m08e.TRAIN_CROPS_MANIFEST_REL,
            )
            m08e._write_csv_atomic(
                v2_rows,
                ["triplet_id", "clip_id", "Series_Group_ID", "motion_category", "idx_A", "idx_B", "idx_C", "t_pts", "video_path"],
                data_root / m08e.TRAIN_TRIPLETS_V2_REL,
            )

            # 42 triplet Val (42 klip unik) untuk memicu log progres triplet Val ke-40 & ke-42.
            val_img = _make_synthetic_frame(32, 32, 16, 16, 6, 40, (240, 10, 10))
            val_a_path = data_root / "05_PATCHES_576_V2/val_1080p/VF/shared_A.png"
            Image.fromarray(val_img).save(val_a_path)
            val_rows: List[Dict[str, str]] = []
            for v_idx in range(42):
                mcat = "High" if v_idx < 21 else "Low"
                val_rows.append(
                    {
                        "triplet_id": f"VT_{v_idx:02d}",
                        "clip_id": f"VC_{v_idx:02d}",
                        "Series_Group_ID": "VF",
                        "idx_A": "0",
                        "idx_B": "1",
                        "idx_C": "2",
                        "t_pts": "0.5",
                        "motion_category": mcat,
                        "is_high_motion": str(mcat == "High"),
                        "frame_A_rel": "05_PATCHES_576_V2/val_1080p/VF/shared_A.png",
                        "frame_B_rel": "05_PATCHES_576_V2/val_1080p/VF/shared_A.png",
                        "frame_C_rel": "05_PATCHES_576_V2/val_1080p/VF/shared_A.png",
                    }
                )
            m08e._write_csv_atomic(
                val_rows,
                [
                    "triplet_id", "clip_id", "Series_Group_ID", "idx_A", "idx_B", "idx_C", "t_pts",
                    "motion_category", "is_high_motion", "frame_A_rel", "frame_B_rel", "frame_C_rel",
                ],
                data_root / m08e.VAL_MANIFEST_V2_REL,
            )

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                prep_sum = m08e.run_prep(
                    data_root=data_root,
                    out_dir=out_dir,
                    train_n=16,
                    val_n=42,
                    max_per_clip=5,
                    seed=42,
                    crop_size=64,
                    resume=False,
                    segmenter=AnimeCharacterSegmenter(predict_fn=_synthetic_alpha_fn),
                    decode_clip_frames_fn=lambda vp, idxs, cr: {i: frames_store[vp.stem][i].copy() for i in idxs},
                )
            out_txt = buf.getvalue()
            self.assertIn("[prep:train] klip 15/16", out_txt)
            self.assertIn("[prep:train] klip 16/16", out_txt)
            self.assertIn("[prep:val] triplet 40/42", out_txt)
            self.assertIn("[prep:val] triplet 42/42", out_txt)
            self.assertEqual(prep_sum["val_unique_clips"], 42)
            self.assertEqual(prep_sum["val_max_triplets_in_any_clip"], 1)

            by_tid = {r["triplet_id"]: r for r in m08e._read_csv(out_dir / "prep/train_pilot_manifest.csv")}
            # CLIP_00: seluruh karakter masuk crop -> 1.0 (bukan luas karakter / 64^2 = 0.0977).
            self.assertAlmostEqual(float(by_tid["CLIP_00_T0"]["char_coverage_frac"]), 1.0, places=5)
            self.assertAlmostEqual(float(by_tid["CLIP_00_T0"]["char_union_coverage_frac"]), 1.0, places=5)
            # CLIP_01: hanya 1 dari 2 blok karakter identik masuk crop -> 256/512 = 0.50 tepat!
            self.assertAlmostEqual(float(by_tid["CLIP_01_T0"]["char_coverage_frac"]), 0.5, places=5)
            self.assertLess(float(by_tid["CLIP_01_T0"]["char_union_coverage_frac"]), 1.0)
            self.assertGreater(float(by_tid["CLIP_01_T0"]["char_union_coverage_frac"]), 0.5)
            # CLIP_02: tanpa piksel karakter di frame penuh -> NaN (bukan 0 atau ZeroDivisionError).
            self.assertTrue(math.isnan(float(by_tid["CLIP_02_T0"]["char_coverage_frac"])))
            self.assertTrue(math.isnan(float(by_tid["CLIP_02_T0"]["char_union_coverage_frac"])))


if __name__ == "__main__":
    unittest.main()
