"""CPU-only unit tests for WF #31 Paket C (#429): scripts/diagnose_m4_train.py.

Memverifikasi (0 GPU, 0 akses dev/ctrl/holdout):
  1. Invarian statis: 0 AST `assert`, `torch_on_import == False`.
  2. Sterilitas keras: tolak dev_unseen, ctrl_seen, hold24, FATE/GOHS/VIVY, AKUDAMA/KATSUGEKI,
     Val v3, Test, duplikat, ketidakseimbangan seri, serta `--out-dir` beku/bertumpukan.
  3. Loader 24 latih G1 tidak pernah membuka CSV dev/ctrl & menolak tamper SHA-256 / overlap.
  4. Partisi 5 bin jarak non-tumpang-tindih & menyeluruh (termasuk tepi `y0=504` pada 1080p).
  5. Definisi gerak piksel temporal & catatan non-ekuivalensi identitas karakter.
  6. Perhitungan eksak `dClean` berbobot piksel, tabulasi silang 10 sel gerak × jarak,
     rincian per seri/klip/triplet, dan rekonsiliasi agregat fail-closed (termasuk uji rusak).
  7. Fail-closed pada output/LPIPS non-finite (`NaN`/`Inf`).
  8. Integrasi checkpoint nyata `IFNetAnimeV3` + jalur evaluator diperbaiki Paket B (`orig_hw`)
     + paritas langsung terhadap `build_g1_inside_crop_evaluator` + tolak tamper PNG 1 byte.
  9. Integrasi loader `--train-fullframe-dir` (Paket A `TrainFullframeLoader`).
 10. CLI E2E `--dry-run-mock` 24 triplet CPU menghasilkan JSON & Markdown atomik yang valid.
"""

from __future__ import annotations

import ast
import copy
import csv
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.diagnose_m4_train as dmt  # noqa: E402
from scripts.anime_v3.splits_and_teacher import WF30_SPLIT_SCHEMA_VERSION  # noqa: E402
from scripts.anime_v3.train_fullframe import (  # noqa: E402
    TRAIN_FULLFRAME_SCHEMA_VERSION,
    _encode_rgb_u8_to_canonical_png_bytes,
)


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _write_png_u8(path: Path, rgb_u8: np.ndarray) -> str:
    raw = _encode_rgb_u8_to_canonical_png_bytes(rgb_u8)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return _sha256_bytes(raw)


def _make_valid_audit_json(train_csv_sha: str, *, overlap_dev: int = 0) -> Dict[str, Any]:
    return {
        "schema_version": WF30_SPLIT_SCHEMA_VERSION,
        "output_csv_sha256": {
            "wf30_train_1529_manifest.csv": train_csv_sha,
        },
        "sterility": {
            "val_manifest_checked": True,
            "test_manifest_checked": True,
            "train_vs_ctrl_seen_clip_overlap": 0,
            "train_vs_ctrl_seen_source_frame_overlap": 0,
            "train_vs_dev_unseen_clip_overlap": int(overlap_dev),
            "train_vs_dev_unseen_series_overlap": 0,
            "train_vs_locked_clip_overlap": 0,
            "train_vs_locked_series_overlap": 0,
            "frame_hash_audit": {
                "checked": True,
                "frame_dhash_audit_sha256": "a" * 64,
                "overlap_train_vs_ctrl_seen": 0,
                "overlap_train_vs_dev_unseen": 0,
            },
            "locked_splits_metadata_audit": {
                "metadata_checked": True,
                "overlap_clip_id": 0,
            },
        },
    }


def _write_csv_rows(path: Path, rows: List[Dict[str, str]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    fieldnames = list(rows[0].keys())
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    raw = buf.getvalue().encode("utf-8")
    path.write_bytes(raw)
    return _sha256_bytes(raw)


class TestDiagnoseM4Train(unittest.TestCase):
    def test_01_static_invariants_zero_assert_and_lazy_torch(self) -> None:
        src_path = REPO_ROOT / "scripts" / "diagnose_m4_train.py"
        src = src_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(src_path))
        asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        self.assertEqual(asserts, [], f"Produksi tidak boleh mengandung AST assert, ditemukan di baris: {asserts}")

        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "import sys, scripts.diagnose_m4_train; print('TORCH_LOADED=' + str('torch' in sys.modules))",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("TORCH_LOADED=False", proc.stdout.strip())

    def test_02_sterility_rejects_dev_ctrl_holdout_and_unsafe_out_dir(self) -> None:
        base_rows = dmt.synthesize_sterile_mock_g1_rows(24, mock_hw=128, crop_size=64)
        self.assertEqual(len(base_rows), 24)

        # Tolak seri dev_unseen (AKUDAMA_DRIVE, KATSUGEKI_TOUKEN_RANBU) & holdout (FATE_GROUP, VIVY, GOD_OF_HIGH_SCHOOL)
        for bad_series in ("AKUDAMA_DRIVE", "KATSUGEKI_TOUKEN_RANBU", "FATE_GROUP", "GOD_OF_HIGH_SCHOOL", "VIVY"):
            rows_bad = copy.deepcopy(base_rows)
            rows_bad[0]["Series_Group_ID"] = bad_series
            with self.assertRaises(ValueError, msg=f"Harus menolak seri {bad_series}"):
                dmt.validate_sterile_g1_train_rows(rows_bad, expected_count=24, enforce_exact_counts=True)

        # Tolak label split dev/ctrl/holdout
        for bad_split in ("dev", "dev_unseen", "ctrl", "ctrl_seen", "hold24", "val_v3", "test_v3"):
            rows_bad = copy.deepcopy(base_rows)
            rows_bad[0]["split"] = bad_split
            with self.assertRaises(ValueError, msg=f"Harus menolak split {bad_split}"):
                dmt.validate_sterile_g1_train_rows(rows_bad, expected_count=24, enforce_exact_counts=True)

        # Tolak token terlarang di path
        rows_tok = copy.deepcopy(base_rows)
        rows_tok[3]["rel_A"] = "val_v3/DEMON_SLAYER/CLIP_0662/x_A.webp"
        with self.assertRaises(ValueError):
            dmt.validate_sterile_g1_train_rows(rows_tok, expected_count=24, enforce_exact_counts=True)

        # Tolak duplikat triplet_id
        rows_dup = copy.deepcopy(base_rows)
        rows_dup[1]["triplet_id"] = rows_dup[0]["triplet_id"]
        with self.assertRaises(ValueError):
            dmt.validate_sterile_g1_train_rows(rows_dup, expected_count=24, enforce_exact_counts=True)

        # Tolak ketidakseimbangan seri (13 DS + 11 JJK)
        rows_imb = copy.deepcopy(base_rows)
        rows_imb[1]["Series_Group_ID"] = "DEMON_SLAYER"
        with self.assertRaises(ValueError):
            dmt.validate_sterile_g1_train_rows(rows_imb, expected_count=24, enforce_exact_counts=True)

        # Tolak jumlah != 24 saat enforce_exact_counts=True
        with self.assertRaises(ValueError):
            dmt.validate_sterile_g1_train_rows(base_rows[:12], expected_count=24, enforce_exact_counts=True)

        # Tolak --out-dir ke repo root, direktori beku, atau bertumpukan input
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inp_dir = root / "inputs_safe"
            inp_dir.mkdir(parents=True, exist_ok=True)
            for bad_out in (
                root,
                root / "model",
                root / "09_WORK_WF30" / "data_v3",
                root / "09_WORK_WF30" / "colab_bundle" / "eval_frames_png",
                root / "09_WORK_WF30" / "runs" / "g1_overfit_C_rev8_m192",
                root / "hold24_out",
                root / "dev_unseen_diag",
                inp_dir / "nested_out",
            ):
                with self.assertRaises(ValueError, msg=f"Harus menolak out_dir {bad_out}"):
                    dmt._assert_safe_out_dir(bad_out, data_root=root, protected_dirs=(inp_dir,))

    def test_03_load_sterile_g1_train_rows_never_opens_dev_or_ctrl_and_rejects_tamper(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sp_dir = Path(td) / "splits_clean"
            rows = dmt.synthesize_sterile_mock_g1_rows(24, mock_hw=128, crop_size=64)
            csv_p = sp_dir / "wf30_train_1529_manifest.csv"
            csv_sha = _write_csv_rows(csv_p, rows)
            audit_p = sp_dir / "wf30_split_audit.json"
            audit_p.write_text(json.dumps(_make_valid_audit_json(csv_sha)), encoding="utf-8")

            # Tidak ada CSV dev_unseen maupun ctrl_seen sama sekali di sp_dir -> harus tetap lulus!
            loaded, prov = dmt.load_sterile_g1_train_rows(
                sp_dir,
                n_triplets=24,
                enforce_exact_counts=False,
                require_audit_checks=True,
            )
            self.assertEqual(len(loaded), 24)
            self.assertFalse(prov["dev_manifest_opened"])
            self.assertFalse(prov["ctrl_manifest_opened"])
            self.assertFalse(prov["holdout_accessed"])

            # Tamper 1 byte di CSV latih -> wajib ditolak SHA-256
            raw = csv_p.read_bytes()
            csv_p.write_bytes(raw + b"\n")
            with self.assertRaises(ValueError):
                dmt.load_sterile_g1_train_rows(sp_dir, n_triplets=24, enforce_exact_counts=False, require_audit_checks=True)

            # Kembalikan CSV, tetapi buat overlap dev != 0 di audit JSON -> wajib ditolak
            csv_p.write_bytes(raw)
            audit_p.write_text(json.dumps(_make_valid_audit_json(csv_sha, overlap_dev=1)), encoding="utf-8")
            with self.assertRaises(ValueError):
                dmt.load_sterile_g1_train_rows(sp_dir, n_triplets=24, enforce_exact_counts=False, require_audit_checks=True)

        # Verifikasi read-only metadata manifest WF30 asli di repo jika tersedia (0 akses dev/ctrl)
        real_splits = REPO_ROOT / "09_WORK_WF30" / "data_v3"
        if (real_splits / "wf30_split_audit.json").is_file():
            g1_real, prov_real = dmt.load_sterile_g1_train_rows(
                real_splits,
                n_triplets=24,
                enforce_exact_counts=True,
                require_audit_checks=True,
            )
            self.assertEqual(len(g1_real), 24)
            self.assertEqual(sum(1 for r in g1_real if r["Series_Group_ID"] == "DEMON_SLAYER"), 12)
            self.assertEqual(sum(1 for r in g1_real if r["Series_Group_ID"] == "JUJUTSU_KAISEN"), 12)
            self.assertFalse(prov_real["dev_manifest_opened"])
            self.assertFalse(prov_real["ctrl_manifest_opened"])
            self.assertFalse(prov_real["holdout_accessed"])

    def test_04_distance_bins_non_overlapping_exhaustive_all_five_bins_and_y0_edge(self) -> None:
        hw = (1080, 1920)
        # Uji langsung koordinat tepi bawah nyata y0=504, x0=1344, crop_size=576
        sy = slice(504, 1080)
        sx = slice(1344, 1920)
        in_crop, dist_px = dmt.compute_distance_to_crop_px(hw, sy, sx)
        masks = dmt.build_distance_bin_masks(in_crop, dist_px)

        self.assertEqual(int(masks["inside_crop"].sum()), 576 * 576)
        self.assertTrue(np.all(dist_px[in_crop] == 0.0))
        self.assertTrue(np.all(dist_px[~in_crop] >= 1.0))

        # Kelima bin wajib terisi (non-empty) & saling lepas & menjumlah ke 1080*1920
        total_sum = 0
        for name in dmt.DISTANCE_BIN_NAMES:
            cnt = int(masks[name].sum())
            self.assertGreater(cnt, 0, f"Bin jarak {name} seharusnya non-empty pada 1080p.")
            total_sum += cnt
        self.assertEqual(total_sum, 1080 * 1920)

        # Verifikasi titik batas eksak: 0, 1, 96, 97, 192, 193, 400, 401 px & sudut diagonal sqrt(2)
        self.assertTrue(masks["inside_crop"][504, 1344])
        self.assertTrue(masks["inside_crop"][1079, 1919])
        self.assertTrue(masks["outside_0_96"][503, 1344])  # dist == 1
        self.assertAlmostEqual(float(dist_px[503, 1343]), math.sqrt(2.0), places=9)
        self.assertTrue(masks["outside_0_96"][503, 1343])
        self.assertTrue(masks["outside_0_96"][504 - 96, 1344])  # dist == 96
        self.assertTrue(masks["outside_96_192"][504 - 97, 1344])  # dist == 97
        self.assertTrue(masks["outside_96_192"][504 - 192, 1344])  # dist == 192
        self.assertTrue(masks["outside_192_400"][504 - 193, 1344])  # dist == 193
        self.assertTrue(masks["outside_192_400"][504 - 400, 1344])  # dist == 400
        self.assertTrue(masks["outside_gt_400"][504 - 401, 1344])  # dist == 401
        self.assertTrue(masks["outside_gt_400"][0, 0])

    def test_05_motion_definition_and_non_equivalence_notice(self) -> None:
        h, w = 16, 16
        img_a = np.full((h, w, 3), 0.40, dtype=np.float32)
        gt = np.full((h, w, 3), 0.40, dtype=np.float32)
        img_c = np.full((h, w, 3), 0.40, dtype=np.float32)

        # Kuadran 0..4: statis (<0.02, noise kecil 0.005)
        img_c[0:4, :, :] = 0.405
        # Kuadran 4..8: gerak transien hanya di frame B (A == C, |B - A| = 0.05 -> moderate_motion)
        gt[4:8, :, :] = 0.45
        # Kuadran 8..12: gerak sedang pada endpoint (|C - A| = 0.04)
        img_c[8:12, :, :] = 0.44
        # Kuadran 12..16: gerak kuat (|C - A| = 0.25 -> strong_motion)
        img_c[12:16, :, :] = 0.65

        m_info = dmt.compute_pixel_motion_activity(img_a, gt, img_c, motion_thresh=0.02, strong_motion_thresh=0.08)
        self.assertTrue(np.all(m_info["primary_masks"]["static"][0:4, :]))
        self.assertTrue(np.all(m_info["primary_masks"]["moving"][4:16, :]))
        self.assertTrue(np.all(m_info["tier_masks"]["moderate_motion"][4:12, :]))
        self.assertTrue(np.all(m_info["tier_masks"]["strong_motion"][12:16, :]))
        # Sensitivitas endpoint-only tidak mendeteksi baris 4..8 karena A == C
        self.assertTrue(np.all(m_info["endpoint_ac_masks"]["static"][4:8, :]))

        defs = dmt.build_definitions_metadata(crop_size=576, motion_thresh=0.02, strong_motion_thresh=0.08)
        self.assertFalse(defs["motion"]["equates_motion_with_character_identity"])
        self.assertIn("karakter", defs["motion"]["non_equivalence_notice"].lower())

    def test_06_exact_pixel_weighted_dclean_crosstab_all_10_cells_and_reconciliation(self) -> None:
        # Ukuran 600x1200 dengan crop 100x100 di (y0=500, x0=1100) agar KELIMA bin jarak terisi!
        h, w = 600, 1200
        cs = 100
        rows = [
            {
                "triplet_id": "CLIP_0662_S2_F0001_0003_0005",
                "clip_id": "CLIP_0662",
                "Series_Group_ID": "DEMON_SLAYER",
                "x0": "1100",
                "y0": "500",
                "crop_size": str(cs),
                "rel_A": "train/DEMON_SLAYER/CLIP_0662/a.webp",
                "rel_B": "train/DEMON_SLAYER/CLIP_0662/b.webp",
                "rel_C": "train/DEMON_SLAYER/CLIP_0662/c.webp",
            },
            {
                "triplet_id": "CLIP_0662_S2_F0007_0009_0011",
                "clip_id": "CLIP_0662",
                "Series_Group_ID": "DEMON_SLAYER",
                "x0": "0",
                "y0": "0",
                "crop_size": str(cs),
                "rel_A": "train/DEMON_SLAYER/CLIP_0662/a2.webp",
                "rel_B": "train/DEMON_SLAYER/CLIP_0662/b2.webp",
                "rel_C": "train/DEMON_SLAYER/CLIP_0662/c2.webp",
            },
            {
                "triplet_id": "CLIP_2581_S2_F0002_0004_0006",
                "clip_id": "CLIP_2581",
                "Series_Group_ID": "JUJUTSU_KAISEN",
                "x0": "1100",
                "y0": "500",
                "crop_size": str(cs),
                "rel_A": "train/JUJUTSU_KAISEN/CLIP_2581/a.webp",
                "rel_B": "train/JUJUTSU_KAISEN/CLIP_2581/b.webp",
                "rel_C": "train/JUJUTSU_KAISEN/CLIP_2581/c.webp",
            },
        ]

        # Separuh kolom kiri bergerak (|C - A| = 0.10), separuh kanan statis; tapi agar semua 10 sel terisi,
        # gunakan pita horizontal: baris genap statis, baris ganjil bergerak!
        def _decode_analytical(row: Mapping[str, str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            a = np.full((h, w, 3), 0.30, dtype=np.float32)
            b = np.full((h, w, 3), 0.30, dtype=np.float32)
            c = np.full((h, w, 3), 0.30, dtype=np.float32)
            # Baris ganjil bergerak
            c[1::2, :, :] = 0.45
            # Buat strip rusak (damaged) pada beberapa kolom agar damaged_mask juga non-empty
            b[:, :10, :] = 0.90
            return a, b, c

        # Spatial LPIPS analitis eksak: |pred - gt| rata-rata RGB (agar kita tahu nilai persis per piksel)
        def _analytical_lpips(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
            return np.mean(np.abs(pred.astype(np.float32) - gt.astype(np.float32)), axis=2).astype(np.float32)

        def _rife_base(a: np.ndarray, c: np.ndarray) -> Dict[str, np.ndarray]:
            # Pada kolom >= 10: |base - gt| = 0.10 (< 0.35 -> CLEAN); kolom < 10: |base - gt| = 0.50 (>= 0.35 -> DAMAGED)
            base = np.full((h, w, 3), 0.40, dtype=np.float32)
            return {"pred": base}

        # EMA Run 2: perburuk semua clean sebesar +0.020 pada baris statis dan +0.050 pada baris bergerak
        def _ema_run2(a: np.ndarray, gt: np.ndarray, c: np.ndarray, base: np.ndarray) -> np.ndarray:
            p = base.copy()
            p[0::2, 10:, :] = 0.42  # |p - gt| = 0.12 -> delta = +0.02
            p[1::2, 10:, :] = 0.45  # |p - gt| = 0.15 -> delta = +0.05
            p[:, :10, :] = 0.65  # damaged: base_lp=0.50, pred_lp=0.25 -> recovered!
            return p

        # M4 G1: perbaiki clean sebesar -0.010 di statis, perburuk +0.030 di bergerak
        def _m4_g1(a: np.ndarray, gt: np.ndarray, c: np.ndarray, base: np.ndarray) -> np.ndarray:
            p = base.copy()
            p[0::2, 10:, :] = 0.39  # |p - gt| = 0.09 -> delta = -0.01
            p[1::2, 10:, :] = 0.43  # |p - gt| = 0.13 -> delta = +0.03
            p[:, :10, :] = 0.70  # damaged: base_lp=0.50, pred_lp=0.20 -> recovered!
            return p

        res = dmt.run_m4_train_diagnosis(
            crop_size=cs,
            n_triplets=len(rows),
            dry_run_mock=True,
            enforce_exact_counts=False,
            rows_override=rows,
            decode_triplet_fn=_decode_analytical,
            precheck_bundle_override={
                "rife_s10_fn": _rife_base,
                "lpips_spatial_fn": _analytical_lpips,
            },
            models_override={
                "ema_run2": _ema_run2,
                "m4_g1": _m4_g1,
            },
        )

        self.assertTrue(res["cross_model_reconciliation"]["all_passed"])
        self.assertEqual(set(res["models"].keys()), {"rife_base", "ema_run2", "m4_g1"})

        # Cek semua 10 sel gerak x jarak terisi non-empty dan eksak sesuai nilai analitis!
        rife_m = res["models"]["rife_base"]
        ema_m = res["models"]["ema_run2"]
        m4_m = res["models"]["m4_g1"]
        for m_name in dmt.MOTION_BIN_NAMES:
            for d_name in dmt.DISTANCE_BIN_NAMES:
                self.assertGreater(ema_m["motion_x_distance"][m_name][d_name]["n_clean_px"], 0)
                self.assertAlmostEqual(rife_m["motion_x_distance"][m_name][d_name]["dclean"], 0.0, places=12)
                exp_ema = 0.02 if m_name == "static" else 0.05
                exp_m4 = -0.01 if m_name == "static" else 0.03
                self.assertAlmostEqual(ema_m["motion_x_distance"][m_name][d_name]["dclean"], exp_ema, places=6)
                self.assertAlmostEqual(m4_m["motion_x_distance"][m_name][d_name]["dclean"], exp_m4, places=6)

        # Full-frame dClean EMA Run 2 harus tepat (0.02 + 0.05)/2 = 0.035 (karena 50% baris statis, 50% bergerak)
        self.assertAlmostEqual(ema_m["full_frame"]["dclean"], 0.035, places=6)
        self.assertAlmostEqual(m4_m["full_frame"]["dclean"], 0.010, places=6)
        self.assertAlmostEqual(rife_m["full_frame"]["dclean"], 0.0, places=12)

        # Jumlah delta_sum_share_of_outside_crop di 8 sel luar == 1.0
        share_sum = sum(
            ema_m["motion_x_distance"][m][d]["delta_sum_share_of_outside_crop"]
            for m in dmt.MOTION_BIN_NAMES
            for d in dmt.OUTSIDE_DISTANCE_BIN_NAMES
        )
        self.assertAlmostEqual(share_sum, 1.0, places=11)

        # Uji fail-closed rekonsiliasi jika 1 sel dirusak
        tampered_ema = copy.deepcopy(ema_m)
        tampered_ema["motion_x_distance"]["moving"]["outside_gt_400"]["clean_delta_sum"] += 1.0
        with self.assertRaises(RuntimeError):
            dmt.reconcile_model_aggregates(tampered_ema, strict=True)

        tampered_models = copy.deepcopy(res["models"])
        tampered_models["m4_g1"]["outside_crop"]["n_clean_px"] -= 1
        with self.assertRaises(RuntimeError):
            dmt.reconcile_cross_model_clean_geometry(tampered_models, strict=True)

    def test_07_nonfinite_lpips_or_pred_fails_closed(self) -> None:
        rows = dmt.synthesize_sterile_mock_g1_rows(2, mock_hw=64, crop_size=32)

        def _dec(r: Mapping[str, str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            arr = np.full((64, 64, 3), 0.3, dtype=np.float32)
            return arr, arr.copy(), arr.copy()

        def _nan_pred(a: np.ndarray, gt: np.ndarray, c: np.ndarray, base: np.ndarray) -> np.ndarray:
            out = base.copy()
            out[0, 0, 0] = np.nan
            return out

        with self.assertRaises(RuntimeError):
            dmt.run_m4_train_diagnosis(
                crop_size=32,
                n_triplets=2,
                dry_run_mock=True,
                enforce_exact_counts=False,
                rows_override=rows,
                decode_triplet_fn=_dec,
                precheck_bundle_override={
                    "rife_s10_fn": lambda a, c: {"pred": a.copy()},
                    "lpips_spatial_fn": lambda p, g: np.mean(np.abs(p - g), axis=2).astype(np.float32),
                },
                models_override={"ema_run2": _nan_pred},
            )

    def test_08_real_ifnet_anime_v3_orig_hw_and_g1_evaluator_parity_on_cpu(self) -> None:
        import torch
        from model.IFNet_AnimeV3 import build_ifnet_anime_v3, save_anime_v3_checkpoint

        # Non-multiple-of-128 (136x192) dengan tepi bawah y0=72 (72+64=136) untuk menguji jalur orig_hw Paket B!
        h, w, cs = 136, 192, 64
        rows = [
            {
                "triplet_id": "CLIP_0662_S2_F0001_0003_0005",
                "clip_id": "CLIP_0662",
                "Series_Group_ID": "DEMON_SLAYER",
                "x0": "128",
                "y0": "72",  # tepat di tepi bawah (analog y0=504 pada 1080p)
                "crop_size": str(cs),
                "rel_A": "train/DEMON_SLAYER/CLIP_0662/a.webp",
                "rel_B": "train/DEMON_SLAYER/CLIP_0662/b.webp",
                "rel_C": "train/DEMON_SLAYER/CLIP_0662/c.webp",
            },
            {
                "triplet_id": "CLIP_2581_S2_F0002_0004_0006",
                "clip_id": "CLIP_2581",
                "Series_Group_ID": "JUJUTSU_KAISEN",
                "x0": "0",
                "y0": "0",
                "crop_size": str(cs),
                "rel_A": "train/JUJUTSU_KAISEN/CLIP_2581/a.webp",
                "rel_B": "train/JUJUTSU_KAISEN/CLIP_2581/b.webp",
                "rel_C": "train/JUJUTSU_KAISEN/CLIP_2581/c.webp",
            },
        ]

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ef_dir = root / "eval_png"
            out_dir = root / "diag_out"
            triplets_man: Dict[str, Any] = {}
            rng = np.random.default_rng(1234)
            for idx, r in enumerate(rows):
                tid = r["triplet_id"]
                base_img = rng.integers(30, 180, size=(h, w, 3), dtype=np.uint8)
                a_u8 = base_img.copy()
                b_u8 = base_img.copy()
                c_u8 = base_img.copy()
                # Kotak bergerak di dalam dan luar crop
                a_u8[20:40, 20:40] = (240, 30, 30)
                b_u8[20:40, 30:50] = (240, 30, 30)
                c_u8[20:40, 40:60] = (240, 30, 30)
                sha_a = _write_png_u8(ef_dir / f"{tid}_A.png", a_u8)
                sha_b = _write_png_u8(ef_dir / f"{tid}_B.png", b_u8)
                sha_c = _write_png_u8(ef_dir / f"{tid}_C.png", c_u8)
                triplets_man[tid] = {
                    "hw": [h, w],
                    "rel_A": f"{tid}_A.png",
                    "rel_B": f"{tid}_B.png",
                    "rel_C": f"{tid}_C.png",
                    "sha256_A": sha_a,
                    "sha256_B": sha_b,
                    "sha256_C": sha_c,
                }
            (ef_dir / "eval_frames_manifest.json").write_text(
                json.dumps({"schema_version": "wf30_eval_frames_png_v1", "n_triplets": len(rows), "triplets": triplets_man}),
                encoding="utf-8",
            )

            torch.manual_seed(7)
            mdl1 = build_ifnet_anime_v3(device="cpu")
            with torch.no_grad():
                mdl1.alpha_raw.fill_(0.02)
            ckpt1 = root / "ema_run2.pt"
            save_anime_v3_checkpoint(mdl1, ckpt1, metadata={"step": 1500}, ema_state_dict=mdl1.state_dict())

            mdl2 = build_ifnet_anime_v3(device="cpu")
            with torch.no_grad():
                mdl2.alpha_raw.fill_(0.05)
            ckpt2 = root / "m4_g1.pt"
            save_anime_v3_checkpoint(mdl2, ckpt2, metadata={"step": 1500}, ema_state_dict=mdl2.state_dict())

            res = dmt.run_m4_train_diagnosis(
                data_root=root,
                eval_frames_dir=ef_dir,
                ema_run2_ckpt=ckpt1,
                m4_g1_ckpt=ckpt2,
                out_dir=out_dir,
                crop_size=cs,
                n_triplets=len(rows),
                device="cpu",
                dry_run_mock=True,
                enforce_exact_counts=False,
                verify_g1_evaluator_parity=True,
                rows_override=rows,
            )

            self.assertTrue(res["orig_hw_fixed"])
            self.assertTrue(res["cross_model_reconciliation"]["all_passed"])
            self.assertIsNotNone(res["g1_evaluator_parity"])
            self.assertTrue(res["g1_evaluator_parity"]["ema_run2"]["all_passed"])
            self.assertTrue(res["g1_evaluator_parity"]["m4_g1"]["all_passed"])
            self.assertEqual(res["models"]["ema_run2"]["metadata"]["kind"], "ifnet_anime_v3_checkpoint")
            self.assertEqual(res["models"]["m4_g1"]["metadata"]["kind"], "ifnet_anime_v3_checkpoint")

            # Tamper 1 byte PNG -> wajib fail-closed SHA-256 mismatch
            png_target = ef_dir / f"{rows[0]['triplet_id']}_B.png"
            orig_bytes = bytearray(png_target.read_bytes())
            orig_bytes[-1] ^= 0xFF
            png_target.write_bytes(bytes(orig_bytes))
            with self.assertRaises(ValueError):
                dmt.run_m4_train_diagnosis(
                    data_root=root,
                    eval_frames_dir=ef_dir,
                    ema_run2_ckpt=ckpt1,
                    m4_g1_ckpt=ckpt2,
                    crop_size=cs,
                    n_triplets=len(rows),
                    device="cpu",
                    dry_run_mock=True,
                    enforce_exact_counts=False,
                    rows_override=rows,
                )

    def test_09_train_fullframe_dir_integration_with_paket_a(self) -> None:
        h, w, cs = 128, 128, 64
        rows = dmt.synthesize_sterile_mock_g1_rows(2, mock_hw=h, crop_size=cs)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tf_dir = root / "train_ff"
            triplets_man: Dict[str, Any] = {}
            rng = np.random.default_rng(99)
            for r in rows:
                tid = r["triplet_id"]
                a_u8 = rng.integers(20, 200, size=(h, w, 3), dtype=np.uint8)
                b_u8 = a_u8.copy()
                c_u8 = a_u8.copy()
                c_u8[10:30, 10:30] = (230, 20, 20)
                sha_a = _write_png_u8(tf_dir / f"{tid}_A.png", a_u8)
                sha_b = _write_png_u8(tf_dir / f"{tid}_B.png", b_u8)
                sha_c = _write_png_u8(tf_dir / f"{tid}_C.png", c_u8)
                triplets_man[tid] = {
                    "triplet_id": tid,
                    "clip_id": r["clip_id"],
                    "Series_Group_ID": r["Series_Group_ID"],
                    "original_path": f"01_CLIPS_CANDIDATE/{r['Series_Group_ID']}/{r['clip_id']}.mp4",
                    "step": int(r["step"]),
                    "idx_A": int(r["idx_A"]),
                    "idx_B": int(r["idx_B"]),
                    "idx_C": int(r["idx_C"]),
                    "x0": int(r["x0"]),
                    "y0": int(r["y0"]),
                    "crop_size": int(r["crop_size"]),
                    "hw": [h, w],
                    "rel_A": f"{tid}_A.png",
                    "rel_B": f"{tid}_B.png",
                    "rel_C": f"{tid}_C.png",
                    "sha256_A": sha_a,
                    "sha256_B": sha_b,
                    "sha256_C": sha_c,
                }
            man = {
                "schema_version": TRAIN_FULLFRAME_SCHEMA_VERSION,
                "n_triplets": len(rows),
                "n_unique_clips": len({r["clip_id"] for r in rows}),
                "triplets": triplets_man,
            }
            (tf_dir / "train_fullframe_manifest.json").write_text(json.dumps(man), encoding="utf-8")

            res = dmt.run_m4_train_diagnosis(
                data_root=root,
                train_fullframe_dir=tf_dir,
                crop_size=cs,
                n_triplets=len(rows),
                device="cpu",
                dry_run_mock=True,
                enforce_exact_counts=False,
                rows_override=rows,
            )
            self.assertEqual(res["source_png_provenance"]["source_kind"], "train_fullframe_dir")
            self.assertTrue(res["cross_model_reconciliation"]["all_passed"])

    def test_10_cli_e2e_dry_run_mock_24_triplets_writes_atomic_json_and_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "wf31_diag_mock_out"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = dmt.main(
                    [
                        "--dry-run-mock",
                        "--device",
                        "cpu",
                        "--mock-hw",
                        "128",
                        "--out-dir",
                        str(out_dir),
                    ]
                )
            self.assertEqual(rc, 0)
            stdout_obj = json.loads(buf.getvalue())
            self.assertEqual(stdout_obj["n_triplets"], 24)
            self.assertEqual(stdout_obj["series_counts"], {"DEMON_SLAYER": 12, "JUJUTSU_KAISEN": 12})
            self.assertFalse(stdout_obj["dev_ctrl_holdout_accessed"])
            self.assertTrue(stdout_obj["cross_model_reconciliation_ok"])

            json_p = out_dir / "diagnose_m4_train_result.json"
            md_p = out_dir / "diagnose_m4_train_report.md"
            self.assertTrue(json_p.is_file())
            self.assertTrue(md_p.is_file())

            # Pastikan JSON valid ketat tanpa NaN/Infinity
            raw_json = json_p.read_text(encoding="utf-8")
            parsed = json.loads(raw_json, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-JSON: {c}")))
            self.assertEqual(parsed["schema_version"], dmt.SCHEMA_VERSION)
            self.assertEqual(parsed["wf31_plan_digest_prefix"], dmt.WF31_PLAN_DIGEST_PREFIX)
            self.assertEqual(set(parsed["models"].keys()), {"rife_base", "ema_run2", "m4_g1"})
            self.assertAlmostEqual(parsed["models"]["rife_base"]["full_frame"]["dclean"], 0.0, places=12)
            self.assertTrue(parsed["models"]["ema_run2"]["reconciliation"]["all_passed"])
            self.assertTrue(parsed["models"]["m4_g1"]["reconciliation"]["all_passed"])

            md_text = md_p.read_text(encoding="utf-8")
            self.assertIn("Tabulasi Silang Gerak × Jarak", md_text)
            self.assertIn("TIDAK boleh disamakan dengan identitas karakter", md_text)
            self.assertIn("`rife_base`", md_text)
            self.assertIn("`ema_run2`", md_text)
            self.assertIn("`m4_g1`", md_text)

        # Verifikasi --device cuda ditolak fail-closed saat torch.cuda.is_available() == False
        # (menggunakan unittest.mock agar independen dari env CUDA proses pemanggil / bridge)
        with mock.patch("torch.cuda.is_available", return_value=False):
            with self.assertRaises(RuntimeError):
                dmt._resolve_device_or_fail("cuda", dry_run_mock=False)
        with mock.patch("torch.cuda.is_available", return_value=True):
            self.assertEqual(dmt._resolve_device_or_fail("cuda", dry_run_mock=False), "cuda")

    def test_11_post_g2_ctrl_seen_guard_and_synthetic_diagnosis(self) -> None:
        import torch
        from model.IFNet_AnimeV3 import build_ifnet_anime_v3, save_anime_v3_checkpoint

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Bangun checkpoint EMA G2 sintetis valid (step=1528, epoch=4, mode=g2_screen, ada ema_state_dict)
            torch.manual_seed(17)
            g2_mdl = build_ifnet_anime_v3(device="cpu")
            with torch.no_grad():
                g2_mdl.alpha_raw.fill_(0.03)
            g2_ema_ckpt = root / "ema_g2_screen_C.pt"
            save_anime_v3_checkpoint(
                g2_mdl,
                g2_ema_ckpt,
                metadata={
                    "mode": "g2_screen",
                    "arm": "C",
                    "step": 1528,
                    "epoch": 4,
                    "context_mode": "fullframe",
                    "context_margin": 192,
                    "augment": False,
                },
                ema_state_dict=g2_mdl.state_dict(),
            )
            # Checkpoint negatif: (a) raw tanpa ema_state_dict, (b) G1 bukan G2, (c) G2 berbeda bobot
            raw_only_ckpt = root / "raw_g2_screen_C.pt"
            save_anime_v3_checkpoint(
                g2_mdl,
                raw_only_ckpt,
                metadata={"mode": "g2_screen", "arm": "C", "step": 1528, "epoch": 4},
                ema_state_dict=None,
            )
            g1_mode_ckpt = root / "ema_g1_overfit_C.pt"
            save_anime_v3_checkpoint(
                g2_mdl,
                g1_mode_ckpt,
                metadata={"mode": "g1_overfit", "arm": "C", "step": 1528, "epoch": 4},
                ema_state_dict=g2_mdl.state_dict(),
            )
            other_mdl = build_ifnet_anime_v3(device="cpu")
            with torch.no_grad():
                other_mdl.alpha_raw.fill_(0.09)
            other_g2_ckpt = root / "ema_g2_other.pt"
            save_anime_v3_checkpoint(
                other_mdl,
                other_g2_ckpt,
                metadata={"mode": "g2_screen", "arm": "C", "step": 1528, "epoch": 4},
                ema_state_dict=other_mdl.state_dict(),
            )

            valid_g2_payload: Dict[str, Any] = {
                "mode": "g2_screen",
                "arm": "C",
                "context_mode": "fullframe",
                "context_margin": 192,
                "augment": False,
                "passed": False,
                "gate": {"passed": False, "checks": {"dclean": False, "rec_all": True}},
                "step": 1528,
                "epoch": 4,
                "dev_unseen_eval": {
                    "recovery_all_damaged": 0.065,
                    "delta_lpips_clean": 0.0024,
                    "n_clips": 16,
                    "use_ema": True,
                    "ckpt_meta_step": 1528,
                },
                "ema_ckpt_path": str(g2_ema_ckpt),
            }
            valid_g2_p = root / "g2_screen_result.json"
            valid_g2_p.write_text(json.dumps(valid_g2_payload), encoding="utf-8")

            # 1) Pengaman eksplisit pasca-G2: seluruh bukti palsu / tidak lengkap wajib ditolak fail-closed
            with self.assertRaises(ValueError):
                dmt.run_m4_train_diagnosis(dry_run_mock=True, include_ctrl_seen=True, post_g2_result_json=None)
            with self.assertRaises(ValueError):
                dmt.run_m4_train_diagnosis(dry_run_mock=True, include_ctrl_seen=False, post_g2_result_json=valid_g2_p)

            bad_json_cases = {
                "step_1": dict(valid_g2_payload, step=1),
                "step_1527": dict(valid_g2_payload, step=1527),
                "epoch_3": dict(valid_g2_payload, epoch=3),
                "mode_g1": dict(valid_g2_payload, mode="g1_overfit"),
                "dry_run_mock_true": dict(valid_g2_payload, dry_run_mock=True),
                "n_clips_4": {**copy.deepcopy(valid_g2_payload), "dev_unseen_eval": {**valid_g2_payload["dev_unseen_eval"], "n_clips": 4}},
                "dclean_none": {**copy.deepcopy(valid_g2_payload), "dev_unseen_eval": {**valid_g2_payload["dev_unseen_eval"], "delta_lpips_clean": None}},
                "use_ema_false": {**copy.deepcopy(valid_g2_payload), "dev_unseen_eval": {**valid_g2_payload["dev_unseen_eval"], "use_ema": False}},
                "gate_passed_mismatch": {**copy.deepcopy(valid_g2_payload), "passed": True},
                "gate_checks_empty": {**copy.deepcopy(valid_g2_payload), "gate": {"passed": False, "checks": {}}},
                "missing_ema_path": dict(valid_g2_payload, ema_ckpt_path=""),
                "none_ema_path": dict(valid_g2_payload, ema_ckpt_path=None),
                "raw_ckpt_not_ema": dict(valid_g2_payload, ema_ckpt_path=str(raw_only_ckpt)),
                "g1_ckpt_mode": dict(valid_g2_payload, ema_ckpt_path=str(g1_mode_ckpt)),
            }
            for cname, payload in bad_json_cases.items():
                with self.subTest(bad_g2_proof=cname):
                    fp = root / f"bad_{cname}.json"
                    fp.write_text(json.dumps(payload), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        dmt.verify_post_g2_gate_proof(
                            fp,
                            data_root=root,
                            diagnosed_ckpts=[("g2_run1", g2_ema_ckpt)],
                            dry_run_mock=False,
                        )

            # Checkpoint EMA tidak ada di disk -> FileNotFoundError
            missing_file_p = root / "bad_missing_ckpt.json"
            missing_file_p.write_text(json.dumps(dict(valid_g2_payload, ema_ckpt_path=str(root / "nonexistent.pt"))), encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                dmt.verify_post_g2_gate_proof(missing_file_p, data_root=root, diagnosed_ckpts=[("g2_run1", g2_ema_ckpt)])

            # Bukti G2 valid, tetapi checkpoint EMA tidak cocok dengan run yang didiagnosis -> ValueError fail-closed
            with self.assertRaises(ValueError):
                dmt.verify_post_g2_gate_proof(
                    valid_g2_p,
                    data_root=root,
                    diagnosed_ckpts=[("ema_run2", None), ("m4_g1", None)],
                    dry_run_mock=True,
                )
            with self.assertRaises(ValueError):
                dmt.verify_post_g2_gate_proof(
                    valid_g2_p,
                    data_root=root,
                    diagnosed_ckpts=[("g2_run1", other_g2_ckpt)],
                    dry_run_mock=True,
                )
            with self.assertRaises(ValueError):
                dmt.run_m4_train_diagnosis(
                    data_root=root,
                    dry_run_mock=True,
                    include_ctrl_seen=True,
                    post_g2_result_json=valid_g2_p,
                    extra_ckpts=[("g2_run1", other_g2_ckpt)],
                )

            proof = dmt.verify_post_g2_gate_proof(
                valid_g2_p,
                data_root=root,
                diagnosed_ckpts=[("ema_run2", None), ("g2_run1", g2_ema_ckpt)],
                dry_run_mock=False,
            )
            self.assertEqual(proof["mode"], "g2_screen")
            self.assertEqual(proof["n_clips"], 16)
            self.assertEqual(proof["step"], 1528)
            self.assertEqual(proof["epoch"], 4)
            self.assertEqual(proof["matched_diagnosed_models"], ["g2_run1"])
            self.assertEqual(proof["ema_ckpt_sha256"], dmt._sha256_file(g2_ema_ckpt))

            # 2) Validasi sterilitas ctrl_seen: tolak dev_unseen, holdout, duplikat ctrl, & overlap clip latih
            ctrl_rows = dmt.synthesize_sterile_mock_ctrl_seen_rows(14, include_crop_coords=False, mock_hw=128, crop_size=64)
            self.assertEqual(len(ctrl_rows), 14)
            for bad_ser in ("AKUDAMA_DRIVE", "KATSUGEKI_TOUKEN_RANBU", "FATE_GROUP", "GOD_OF_HIGH_SCHOOL", "VIVY"):
                bad = copy.deepcopy(ctrl_rows)
                bad[0]["Series_Group_ID"] = bad_ser
                with self.assertRaises(ValueError):
                    dmt.validate_sterile_ctrl_seen_rows(bad)
            for bad_split in ("dev", "dev_unseen", "hold24", "val_v3", "test_v3"):
                bad = copy.deepcopy(ctrl_rows)
                bad[0]["split"] = bad_split
                with self.assertRaises(ValueError):
                    dmt.validate_sterile_ctrl_seen_rows(bad)
            bad_dup_ctrl = copy.deepcopy(ctrl_rows)
            bad_dup_ctrl[0]["clip_id"] = "CLIP_2724"
            with self.assertRaises(ValueError):
                dmt.validate_sterile_ctrl_seen_rows(bad_dup_ctrl)
            with self.assertRaises(ValueError):
                dmt.validate_sterile_ctrl_seen_rows(ctrl_rows, train_clip_ids={ctrl_rows[0]["clip_id"]})

            # 3) Loader ctrl_seen sintetis di temp splits_dir (0 berkas dev_unseen) + tolak tamper SHA 1 byte
            sp_dir = root / "splits_synth"
            train_rows = dmt.synthesize_sterile_mock_g1_rows(24, mock_hw=128, crop_size=64)
            tr_sha = _write_csv_rows(sp_dir / "wf30_train_1529_manifest.csv", train_rows)
            ctrl_csv_p = sp_dir / "wf30_ctrl_seen_14_manifest.csv"
            ctrl_sha = _write_csv_rows(ctrl_csv_p, ctrl_rows)
            audit_obj = _make_valid_audit_json(tr_sha)
            audit_obj["output_csv_sha256"]["wf30_ctrl_seen_14_manifest.csv"] = ctrl_sha
            (sp_dir / "wf30_split_audit.json").write_text(json.dumps(audit_obj), encoding="utf-8")

            loaded_ctrl, ctrl_prov = dmt.load_sterile_ctrl_seen_rows(
                sp_dir,
                post_g2_proof=proof,
                train_clip_ids={r["clip_id"] for r in train_rows},
                enforce_exact_counts=True,
                require_audit_checks=True,
            )
            self.assertEqual(len(loaded_ctrl), 14)
            self.assertFalse(ctrl_prov["dev_manifest_opened"])
            self.assertTrue(ctrl_prov["ctrl_manifest_opened"])
            self.assertFalse(ctrl_prov["holdout_accessed"])

            orig_ctrl_bytes = ctrl_csv_p.read_bytes()
            ctrl_csv_p.write_bytes(orig_ctrl_bytes + b"\n")
            with self.assertRaises(ValueError):
                dmt.load_sterile_ctrl_seen_rows(sp_dir, post_g2_proof=proof, enforce_exact_counts=True)
            ctrl_csv_p.write_bytes(orig_ctrl_bytes)

            # 4) Uji derive_max_motion_crop_slices menemukan jendela gerak maksimum secara eksak
            ms = np.zeros((100, 120), dtype=np.float64)
            ms[30:62, 50:82] = 0.75
            sy, sx = dmt.derive_max_motion_crop_slices(ms, crop_size=32)
            self.assertEqual((sy, sx), (slice(30, 62), slice(50, 82)))

            # 5) CLI E2E sintetis pasca-G2 (24 latih + 14 ctrl_seen + --extra-ckpt g2_run1 cocok SHA EMA G2)
            out_dir = root / "wf31_post_g2_ctrl_out"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = dmt.main(
                    [
                        "--data-root",
                        str(root),
                        "--dry-run-mock",
                        "--device",
                        "cpu",
                        "--mock-hw",
                        "128",
                        "--include-ctrl-seen",
                        "--post-g2-result-json",
                        str(valid_g2_p),
                        "--extra-ckpt",
                        f"g2_run1={g2_ema_ckpt}",
                        "--out-dir",
                        str(out_dir),
                    ]
                )
            self.assertEqual(rc, 0)
            out_summary = json.loads(buf.getvalue())
            self.assertEqual(out_summary["n_triplets"], 24)
            self.assertFalse(out_summary["dev_accessed"])
            self.assertFalse(out_summary["holdout_accessed"])
            self.assertTrue(out_summary["ctrl_seen_accessed"])
            self.assertTrue(out_summary["post_g2_ctrl_seen_enabled"])
            self.assertTrue(out_summary["cross_model_reconciliation_ok"])
            self.assertTrue(out_summary["ctrl_seen_reconciliation_ok"])

            parsed = json.loads(
                (out_dir / "diagnose_m4_train_result.json").read_text(encoding="utf-8"),
                parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-JSON: {c}")),
            )
            self.assertEqual(set(parsed["models"].keys()), {"rife_base", "ema_run2", "m4_g1", "g2_run1"})
            self.assertEqual(parsed["post_g2_gate_proof"]["matched_diagnosed_models"], ["g2_run1"])
            self.assertEqual(parsed["post_g2_gate_proof"]["ema_ckpt_sha256"], dmt._sha256_file(g2_ema_ckpt))
            ctrl_diag = parsed["ctrl_seen_diagnosis"]
            self.assertIsNotNone(ctrl_diag)
            self.assertEqual(ctrl_diag["n_triplets"], 14)
            self.assertEqual(ctrl_diag["series_counts"], {"DEMON_SLAYER": 8, "JUJUTSU_KAISEN": 6})
            self.assertEqual(ctrl_diag["crop_box_sources"], {"derived_max_motion_window": 14})
            self.assertEqual(set(ctrl_diag["models"].keys()), {"rife_base", "ema_run2", "m4_g1", "g2_run1"})
            self.assertAlmostEqual(ctrl_diag["models"]["rife_base"]["full_frame"]["dclean"], 0.0, places=12)
            self.assertTrue(ctrl_diag["models"]["g2_run1"]["reconciliation"]["all_passed"])
            self.assertTrue(ctrl_diag["cross_model_reconciliation"]["all_passed"])

            md_text = (out_dir / "diagnose_m4_train_report.md").read_text(encoding="utf-8")
            self.assertIn("Diagnosis Pasca-G2", md_text)
            self.assertIn("`g2_run1`", md_text)

            # 6) Pastikan ctrl_seen dengan x0/y0 memakai manifest_x0_y0 (bukan derived_max_motion_window)
            ctrl_with_xy = dmt.synthesize_sterile_mock_ctrl_seen_rows(
                4, include_crop_coords=True, mock_hw=128, crop_size=64
            )
            res_xy = dmt.run_m4_train_diagnosis(
                data_root=root,
                dry_run_mock=True,
                device="cpu",
                mock_hw=128,
                crop_size=64,
                n_triplets=4,
                enforce_exact_counts=False,
                include_ctrl_seen=True,
                post_g2_result_json=valid_g2_p,
                extra_ckpts=[("g2_run1", g2_ema_ckpt)],
                rows_override=train_rows[:4],
                ctrl_rows_override=ctrl_with_xy,
            )
            self.assertEqual(res_xy["ctrl_seen_diagnosis"]["crop_box_sources"], {"manifest_x0_y0": 4})
            self.assertTrue(res_xy["ctrl_seen_diagnosis"]["cross_model_reconciliation"]["all_passed"])

    def test_12_non_mock_path_backbone_resolver_and_patched_bundle(self) -> None:
        """Uji jalur non-mock (dry_run_mock=False) secara penuh di CPU:
        - Memanggil `_resolve_and_verify_backbone_ckpt(data_root=root, backbone_ckpt=None, dry_run_mock=False)` asli
          (verifikasi keyword-only + return Path tunggal + SHA-256)
        - Memverifikasi fail-closed bila SHA flownet.pkl tidak cocok
        - Menjalankan inferensi IFNetAnimeV3 nyata + rekonsiliasi agregat dengan `build_precheck_models` ter-patch.
        """
        import torch
        import scripts.train_ifnet_anime_v3 as tr_mod
        from model.IFNet_AnimeV3 import build_ifnet_anime_v3, save_anime_v3_checkpoint

        h, w, cs = 128, 128, 64
        rows = dmt.synthesize_sterile_mock_g1_rows(2, mock_hw=h, crop_size=cs)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1) Siapkan flownet.pkl sintetis di lokasi kanonik 06_CHECKPOINTS/pretrained/flownet.pkl
            flownet_p = root / "06_CHECKPOINTS" / "pretrained" / "flownet.pkl"
            flownet_p.parent.mkdir(parents=True, exist_ok=True)
            flownet_bytes = b"synthetic-flownet-backbone-checkpoint-for-nonmock-cpu-test"
            flownet_p.write_bytes(flownet_bytes)
            flownet_sha = _sha256_bytes(flownet_bytes)

            # 2) Siapkan splits_dir sintetis (0 dev/ctrl)
            sp_dir = root / "splits_nonmock"
            tr_sha = _write_csv_rows(sp_dir / "wf30_train_1529_manifest.csv", rows)
            (sp_dir / "wf30_split_audit.json").write_text(
                json.dumps(_make_valid_audit_json(tr_sha)),
                encoding="utf-8",
            )

            # 3) Siapkan eval_frames_png sintetis
            ef_dir = root / "eval_png_nonmock"
            triplets_man: Dict[str, Any] = {}
            rng = np.random.default_rng(2026)
            for r in rows:
                tid = r["triplet_id"]
                a_u8 = rng.integers(30, 190, size=(h, w, 3), dtype=np.uint8)
                b_u8 = a_u8.copy()
                c_u8 = a_u8.copy()
                b_u8[16:40, 24:48] = (230, 40, 40)
                c_u8[16:40, 36:60] = (230, 40, 40)
                triplets_man[tid] = {
                    "hw": [h, w],
                    "rel_A": f"{tid}_A.png",
                    "rel_B": f"{tid}_B.png",
                    "rel_C": f"{tid}_C.png",
                    "sha256_A": _write_png_u8(ef_dir / f"{tid}_A.png", a_u8),
                    "sha256_B": _write_png_u8(ef_dir / f"{tid}_B.png", b_u8),
                    "sha256_C": _write_png_u8(ef_dir / f"{tid}_C.png", c_u8),
                }
            (ef_dir / "eval_frames_manifest.json").write_text(
                json.dumps({"schema_version": "wf30_eval_frames_png_v1", "n_triplets": len(rows), "triplets": triplets_man}),
                encoding="utf-8",
            )

            # 4) Siapkan 2 checkpoint IFNetAnimeV3 nyata (ema_run2 & m4_g1)
            torch.manual_seed(11)
            mdl1 = build_ifnet_anime_v3(device="cpu")
            with torch.no_grad():
                mdl1.alpha_raw.fill_(0.02)
            ckpt1 = root / "ema_run2.pt"
            save_anime_v3_checkpoint(mdl1, ckpt1, metadata={"step": 1500}, ema_state_dict=mdl1.state_dict())

            mdl2 = build_ifnet_anime_v3(device="cpu")
            with torch.no_grad():
                mdl2.alpha_raw.fill_(0.04)
            ckpt2 = root / "m4_g1.pt"
            save_anime_v3_checkpoint(mdl2, ckpt2, metadata={"step": 1500}, ema_state_dict=mdl2.state_dict())

            fake_bundle = {
                "rife_s10_fn": lambda a, c: {"pred": (0.5 * (a + c)).astype(np.float32)},
                "lpips_spatial_fn": lambda p, g: np.mean(np.abs(p - g), axis=2).astype(np.float32),
            }
            out_dir = root / "diag_nonmock_out"

            # Jalankan jalur non-mock penuh dengan _resolve_and_verify_backbone_ckpt ASLI (bukan di-bypass!)
            with (
                mock.patch.object(tr_mod, "PINNED_FLOWNET_SHA256", flownet_sha),
                mock.patch.object(dmt, "PINNED_FLOWNET_SHA256", flownet_sha),
                mock.patch.object(dmt, "EXPECTED_FULLFRAME_HW", (h, w)),
                mock.patch(
                    "scripts.precheck_v3.data_and_models.build_precheck_models",
                    return_value=fake_bundle,
                ) as mock_build_precheck,
                mock.patch.object(
                    dmt,
                    "_resolve_and_verify_backbone_ckpt",
                    wraps=tr_mod._resolve_and_verify_backbone_ckpt,
                ) as spy_resolver,
            ):
                res = dmt.run_m4_train_diagnosis(
                    data_root=root,
                    splits_dir=sp_dir,
                    eval_frames_dir=ef_dir,
                    ema_run2_ckpt=ckpt1,
                    m4_g1_ckpt=ckpt2,
                    out_dir=out_dir,
                    crop_size=cs,
                    n_triplets=len(rows),
                    device="cpu",
                    dry_run_mock=False,
                    enforce_exact_counts=False,
                )

            spy_resolver.assert_called_once_with(
                data_root=root,
                backbone_ckpt=None,
                dry_run_mock=False,
            )
            mock_build_precheck.assert_called_once_with(data_root=root, device="cpu", dry_run_mock=False)
            self.assertFalse(res["dry_run_mock"])
            self.assertEqual(res["models"]["rife_base"]["metadata"]["backbone_sha256"], flownet_sha)
            self.assertEqual(res["models"]["ema_run2"]["metadata"]["kind"], "ifnet_anime_v3_checkpoint")
            self.assertEqual(res["models"]["m4_g1"]["metadata"]["kind"], "ifnet_anime_v3_checkpoint")
            self.assertTrue(res["cross_model_reconciliation"]["all_passed"])
            self.assertTrue((out_dir / "diagnose_m4_train_result.json").is_file())

            # Pastikan SHA flownet.pkl mismatch gagal fail-closed di jalur non-mock
            with (
                mock.patch.object(tr_mod, "PINNED_FLOWNET_SHA256", "0" * 64),
                mock.patch.object(dmt, "PINNED_FLOWNET_SHA256", "0" * 64),
                mock.patch.object(dmt, "EXPECTED_FULLFRAME_HW", (h, w)),
                mock.patch("scripts.precheck_v3.data_and_models.build_precheck_models", return_value=fake_bundle),
            ):
                with self.assertRaises(ValueError):
                    dmt.run_m4_train_diagnosis(
                        data_root=root,
                        splits_dir=sp_dir,
                        eval_frames_dir=ef_dir,
                        ema_run2_ckpt=ckpt1,
                        m4_g1_ckpt=ckpt2,
                        crop_size=cs,
                        n_triplets=len(rows),
                        device="cpu",
                        dry_run_mock=False,
                        enforce_exact_counts=False,
                    )


if __name__ == "__main__":
    unittest.main()
