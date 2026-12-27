"""Unit test offline CPU-only untuk Paket 25A (`scripts/precheck_v3/data_and_models.py`)."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.precheck_v3 import data_and_models as dm


class TestPrecheckV3DataAndModels(unittest.TestCase):
    def test_lazy_import_no_torch_and_zero_prod_assert(self) -> None:
        # 1) Pastikan impor modul tidak memuat torch (torch_on_import = False)
        cmd = [
            sys.executable,
            "-B",
            "-c",
            (
                "import sys; "
                f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
                "import scripts.precheck_v3.data_and_models as m; "
                "print('TORCH_IN_MODULES=' + str('torch' in sys.modules))"
            ),
        ]
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=True)
        self.assertIn("TORCH_IN_MODULES=False", proc.stdout)

        # 2) Pastikan 0 statement `assert` di kode produksi
        src_path = REPO_ROOT / "scripts" / "precheck_v3" / "data_and_models.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        assert_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        self.assertEqual(len(assert_nodes), 0, f"Ditemukan {len(assert_nodes)} statement assert di produksi")

    def test_public_constants_match_contract(self) -> None:
        self.assertEqual(dm.RAFT_TEACHER_HW, (576, 1024))
        self.assertEqual(dm.SCALE_10_LIST, (16, 8, 4, 2, 1))
        self.assertEqual(dm.PAD_FACTOR_10, 128)
        self.assertEqual(dm.SCALE_05_LIST, (32, 16, 8, 4, 2))
        self.assertEqual(dm.PAD_FACTOR_05, 256)
        self.assertAlmostEqual(dm.TAU_ROUTE_PX, 130.512, places=6)
        self.assertEqual(len(dm.DEV_CAL_SERIES), 4)
        self.assertEqual(len(dm.DEV_HOLD_SERIES), 3)
        self.assertEqual(len(dm.DEV_ALL_SERIES), 7)
        self.assertEqual(dm.FORBIDDEN_HOLDOUT_G2_SERIES, frozenset({"FATE_GROUP", "GOD_OF_HIGH_SCHOOL", "VIVY"}))
        self.assertTrue(dm.FORBIDDEN_HOLDOUT_G2_SERIES.issubset(dm.FORBIDDEN_EVAL_SERIES))
        spec_names = {s[0] for s in dm.CANDIDATE_WINDOW_SPECS}
        self.assertTrue({"r4_s16", "r8_s16", "r16_s16", "r4_s16_s32"}.issubset(spec_names))

    def test_assert_sterile_dev_rows_rejects_g2_val_test_and_traversal(self) -> None:
        clean_row = {
            "triplet_id": "CLIP_0025_S1_F0000_0001_0002",
            "clip_id": "CLIP_0025",
            "Series_Group_ID": "AKUDAMA_DRIVE",
            "rel_A": "train/AKUDAMA_DRIVE/CLIP_0025/a.webp",
            "rel_B": "train/AKUDAMA_DRIVE/CLIP_0025/b.webp",
            "rel_C": "train/AKUDAMA_DRIVE/CLIP_0025/c.webp",
            "seg_status": "isnet_valid",
        }
        # Harus lolos (isnet_valid bukan token Val terlarang)
        dm.assert_sterile_dev_rows([clean_row], strict_reject_g2=True)

        # Tolak semua 3 seri Holdout G2 saat strict_reject_g2=True
        for g2_series in sorted(dm.FORBIDDEN_HOLDOUT_G2_SERIES):
            bad_g2 = dict(clean_row, Series_Group_ID=g2_series)
            with self.assertRaises(ValueError):
                dm.assert_sterile_dev_rows([bad_g2], strict_reject_g2=True)
            # Diizinkan hanya saat strict_reject_g2=False (untuk proses filtering sumber)
            dm.assert_sterile_dev_rows([bad_g2], strict_reject_g2=False)

        # Tolak seri Val/Test bahkan saat strict_reject_g2=False
        for eval_series in ("CHAINSAW_MAN", "FIRE_FORCE", "TOKYO_GHOUL", "UNKNOWN_ANIME"):
            bad_eval = dict(clean_row, Series_Group_ID=eval_series)
            with self.assertRaises(ValueError):
                dm.assert_sterile_dev_rows([bad_eval], strict_reject_g2=False)

        # Tolak token path terlarang & traversal `..`
        bad_paths = [
            "val_1080p/AKUDAMA_DRIVE/a.webp",
            "test_v3_clean/AKUDAMA_DRIVE/a.webp",
            "train/../val/a.webp",
            "train/showcase/a.webp",
            "val/AKUDAMA_DRIVE/a.webp",
            "test/AKUDAMA_DRIVE/a.webp",
        ]
        for bp in bad_paths:
            with self.assertRaises(ValueError):
                dm.assert_sterile_dev_rows([dict(clean_row, rel_A=bp)], strict_reject_g2=True)

    def test_load_dev56_and_locked_splits_real_manifest(self) -> None:
        manifest_path = REPO_ROOT / dm.DEFAULT_DIAG_MANIFEST_REL
        self.assertTrue(manifest_path.is_file(), f"Manifest asli tidak ditemukan: {manifest_path}")

        # Memuat manifest 80-klip dengan filter_out_g2_from_source=False wajib ditolak
        with self.assertRaises(ValueError):
            dm.load_dev56_and_locked_splits(manifest_path, filter_out_g2_from_source=False)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "locked_out"
            res = dm.load_dev56_and_locked_splits(manifest_path, out_dir=out_dir, filter_out_g2_from_source=True)

            self.assertEqual(len(res["all_dev56"]), 56)
            self.assertEqual(len(res["cal32"]), 32)
            self.assertEqual(len(res["hold24"]), 24)
            self.assertEqual(res["excluded_g2_count"], 24)
            self.assertEqual(res["excluded_g2_series"], ["FATE_GROUP", "GOD_OF_HIGH_SCHOOL", "VIVY"])
            self.assertEqual(len(res["series_counts"]), 7)
            for s in dm.DEV_ALL_SERIES:
                self.assertEqual(res["series_counts"][s], 8)

            # Disjoint 100% dan bebas G2
            cal_ids = {r["triplet_id"] for r in res["cal32"]}
            hold_ids = {r["triplet_id"] for r in res["hold24"]}
            self.assertEqual(len(cal_ids & hold_ids), 0)
            self.assertTrue(all(r["dev_split"] == "cal32" for r in res["cal32"]))
            self.assertTrue(all(r["dev_split"] == "hold24" for r in res["hold24"]))
            all_series = {r["Series_Group_ID"] for r in res["all_dev56"]}
            self.assertEqual(len(all_series & dm.FORBIDDEN_HOLDOUT_G2_SERIES), 0)

            # Verifikasi file atomik & SHA-256
            csv_file = out_dir / "dev56_locked_manifest.csv"
            sha_file = out_dir / "dev56_locked_manifest.sha256.json"
            self.assertTrue(csv_file.is_file())
            self.assertTrue(sha_file.is_file())
            self.assertEqual(res["manifest_path"], str(csv_file))

            disk_sha = hashlib.sha256(csv_file.read_bytes()).hexdigest()
            self.assertEqual(res["manifest_sha256"], disk_sha)
            sha_json = json.loads(sha_file.read_text(encoding="utf-8"))
            self.assertEqual(sha_json["manifest_sha256"], disk_sha)
            self.assertEqual(sha_json["total_dev56"], 56)
            self.assertEqual(len(sha_json["cal32_triplet_ids"]), 32)
            self.assertEqual(len(sha_json["hold24_triplet_ids"]), 24)

            # Muat ulang manifest terkunci dengan filter_out_g2_from_source=False harus lolos & SHA identik
            res_reload = dm.load_dev56_and_locked_splits(csv_file, filter_out_g2_from_source=False)
            self.assertEqual(res_reload["manifest_sha256"], disk_sha)
            self.assertEqual(res_reload["excluded_g2_count"], 0)

    def test_load_dev56_rejects_val_test_contamination(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_csv = Path(tmp) / "bad.csv"
            with bad_csv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["triplet_id", "clip_id", "Series_Group_ID", "rel_A"])
                w.writeheader()
                w.writerow(
                    {
                        "triplet_id": "T1",
                        "clip_id": "C1",
                        "Series_Group_ID": "AKUDAMA_DRIVE",
                        "rel_A": "train/AKUDAMA_DRIVE/a.webp",
                    }
                )
                w.writerow(
                    {
                        "triplet_id": "T2",
                        "clip_id": "C2",
                        "Series_Group_ID": "CHAINSAW_MAN",
                        "rel_A": "val_1080p/CHAINSAW_MAN/a.webp",
                    }
                )
            with self.assertRaises(ValueError):
                dm.load_dev56_and_locked_splits(bad_csv, filter_out_g2_from_source=True, allow_custom_counts=True)

    def test_build_precheck_models_mock_and_missing_local_ckpt(self) -> None:
        models = dm.build_precheck_models(dry_run_mock=True, raft_hw=(576, 1024))
        self.assertTrue(models["dry_run_mock"])
        self.assertEqual(models["device"], "cpu")
        self.assertEqual(models["raft_hw_logged"], (576, 1024))
        for k in ("rife_s10_fn", "rife_s05_fn", "raft_flow_fn", "raft_fnet_fn", "lpips_spatial_fn", "checkpoints"):
            self.assertIn(k, models)

        # Mode real dengan direktori kosong wajib gagal lokal (0 unduhan)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                dm.build_precheck_models(data_root=Path(tmp), device="cpu", dry_run_mock=False)

    def test_compute_post_block0_residual_and_crop576_audit(self) -> None:
        h, w = 600, 600
        flow_b0 = np.zeros((4, h, w), dtype=np.float32)
        flow_teacher = np.zeros((4, h, w), dtype=np.float32)
        # Galat t0 = (3, 4) -> norm 5.0; t1 = (0, 5) -> norm 5.0; rata-rata = 5.0 eksak
        flow_teacher[0] = 3.0
        flow_teacher[1] = 4.0
        flow_teacher[3] = 5.0
        valid_mask = np.ones((h, w), dtype=bool)
        row = {"x0": 10, "y0": 10, "crop_size": 576}

        # Flow A->C nol -> 0% terpotong
        zero_ac = np.zeros((2, h, w), dtype=np.float32)
        audit_zero = dm.compute_post_block0_residual_and_crop576_audit(
            flow_b0, flow_teacher, valid_mask, row, flow_ac=zero_ac
        )
        self.assertAlmostEqual(audit_zero["median"], 5.0, places=5)
        self.assertAlmostEqual(audit_zero["p95"], 5.0, places=5)
        self.assertAlmostEqual(audit_zero["mean"], 5.0, places=5)
        self.assertEqual(audit_zero["n_valid_px"], h * w)
        self.assertAlmostEqual(audit_zero["crop576_clip_pct"], 0.0, places=5)

        # Flow A->C geser +144 px ke kanan -> tepat 144/576 = 25.0% kolom keluar kotak crop 576x576
        shift_ac = np.zeros((2, h, w), dtype=np.float32)
        shift_ac[0] = 144.0
        audit_shift = dm.compute_post_block0_residual_and_crop576_audit(
            flow_b0, flow_teacher, valid_mask, row, flow_ac=shift_ac
        )
        self.assertAlmostEqual(audit_shift["crop576_clip_pct"], 25.0, places=3)

        # Fail-closed saat valid_mask kosong
        empty_mask = np.zeros((h, w), dtype=bool)
        audit_empty = dm.compute_post_block0_residual_and_crop576_audit(
            flow_b0, flow_teacher, empty_mask, row, flow_ac=zero_ac
        )
        self.assertEqual(audit_empty["n_valid_px"], 0)
        self.assertTrue(math.isnan(audit_empty["median"]))

    def test_run_four_arms_on_sample_dry_run_mock_and_routing(self) -> None:
        models = dm.build_precheck_models(dry_run_mock=True)
        sample_cal = {
            "triplet_id": "CLIP_0017_S1_F0022_0023_0024",
            "clip_id": "CLIP_0017",
            "Series_Group_ID": "AKUDAMA_DRIVE",
            "dev_split": "cal32",
            "x0": "570",
            "y0": "56",
            "crop_size": "576",
        }
        out1 = dm.run_four_arms_on_sample(sample_cal, models, dry_run_mock=True)
        out2 = dm.run_four_arms_on_sample(sample_cal, models, dry_run_mock=True)

        required_top_keys = {
            "triplet_id",
            "clip_id",
            "series",
            "dev_split",
            "raft_hw_logged",
            "img_a",
            "gt",
            "img_c",
            "alpha_mask",
            "base_s10",
            "damaged_mask",
            "flow_miss_mask",
            "clean_mask",
            "d0_cat_map",
            "motion_mag_px",
            "motion_bucket",
            "residual_audit",
            "arm1_oracle_teacher",
            "arm2_global",
            "arm3_windowed",
            "arm4_multiscale_nohead",
        }
        self.assertTrue(required_top_keys.issubset(set(out1.keys())))
        self.assertEqual(out1["img_a"].dtype, np.float32)
        self.assertEqual(out1["alpha_mask"].dtype, np.bool_)
        self.assertEqual(out1["damaged_mask"].dtype, np.bool_)
        self.assertEqual(out1["clean_mask"].dtype, np.bool_)
        self.assertEqual(out1["d0_cat_map"].dtype, np.uint8)
        self.assertTrue(np.array_equal(out1["clean_mask"], ~out1["damaged_mask"]))
        self.assertTrue(np.array_equal(out1["base_s10"], out2["base_s10"]))

        # Lengan 1
        self.assertIn("asym", out1["arm1_oracle_teacher"])
        self.assertIn("sym", out1["arm1_oracle_teacher"])
        self.assertEqual(out1["arm1_oracle_teacher"]["asym"]["pred"].shape, out1["gt"].shape)

        # Lengan 2 + 6 sinyal bebas-GT
        expected_signals = {
            "fb_err",
            "hole_conf",
            "conflict_conf",
            "photo_disagree",
            "flow_delta_vs_block0",
            "base_photo_err",
        }
        self.assertEqual(set(out1["arm2_global"]["signals"].keys()), expected_signals)
        for s_arr in out1["arm2_global"]["signals"].values():
            self.assertEqual(s_arr.shape, out1["gt"].shape[:2])
            self.assertEqual(s_arr.dtype, np.float32)

        self.assertIn("has_alpha", out1)
        self.assertIn("halo_valid_region_mask", out1)
        self.assertTrue(out1["has_alpha"])
        self.assertEqual(out1["halo_valid_region_mask"].dtype, np.bool_)
        self.assertTrue(np.all(out1["halo_valid_region_mask"]))
        self.assertEqual(dm.FLOW_MISS_D0_CODES, (5, 6, 7))
        self.assertTrue(np.array_equal(out1["flow_miss_mask"], np.isin(out1["d0_cat_map"], (5, 6, 7))))

        # Lengan 3 (seluruh 4 kandidat jendela + audit residual + skala sel nyata + prior_splat_conf)
        self.assertEqual(len(out1["arm3_windowed"]), len(dm.CANDIDATE_WINDOW_SPECS))
        for spec_name, r_feat, f_stride in dm.CANDIDATE_WINDOW_SPECS:
            spec_out = out1["arm3_windowed"][spec_name]
            self.assertEqual(spec_out["radius_feat"], r_feat)
            self.assertEqual(spec_out["feat_stride"], f_stride)
            self.assertIn("cell_px", spec_out)
            self.assertIn("search_r_cells", spec_out)
            self.assertEqual(spec_out.get("prior_splat_conf_role"), "diagnostic_only")
            self.assertAlmostEqual(
                spec_out["effective_radius_px"],
                float(spec_out["search_r_cells"] * spec_out["cell_px"]),
                places=5,
            )
            self.assertTrue(expected_signals.issubset(set(spec_out["signals"].keys())))
            self.assertIn("prior_splat_conf", spec_out["signals"])
            self.assertEqual(spec_out["pred_full_inject"].shape, out1["gt"].shape)
            self.assertEqual(spec_out["pred_soft_conf"].shape, out1["gt"].shape)

        # Lengan 4 routing berdasarkan TAU_ROUTE_PX (gerak rendah -> tidak route ke s05)
        self.assertFalse(out1["arm4_multiscale_nohead"]["routed_to_s05"])
        self.assertTrue(np.array_equal(out1["arm4_multiscale_nohead"]["pre_adaptive_nohead"], out1["base_s10"]))

        # Uji routing ekstrem (>= TAU_ROUTE_PX -> route ke pre_s05)
        models_extreme = dict(models)
        models_extreme["raft_flow_fn"] = lambda i1, i2: np.full((2, i1.shape[0], i1.shape[1]), 150.0, dtype=np.float32)
        out_ext = dm.run_four_arms_on_sample(sample_cal, models_extreme, dry_run_mock=True)
        self.assertTrue(out_ext["arm4_multiscale_nohead"]["routed_to_s05"])
        self.assertEqual(out_ext["motion_bucket"], "extreme_>=130px")
        self.assertTrue(
            np.array_equal(
                out_ext["arm4_multiscale_nohead"]["pre_adaptive_nohead"],
                out_ext["arm4_multiscale_nohead"]["pre_s05"],
            )
        )

        # Tolak keras baris G2 pada run_four_arms_on_sample
        bad_g2 = dict(sample_cal, Series_Group_ID="VIVY")
        with self.assertRaises(ValueError):
            dm.run_four_arms_on_sample(bad_g2, models, dry_run_mock=True)

    def test_windowed_arm3_finds_match_inside_radius_independent_of_global_raft(self) -> None:
        # Pastikan fungsi kliping lama sudah dihapus permanen
        self.assertFalse(hasattr(dm, "_constrain_flow_to_window_around_block0"))

        models = dm.build_precheck_models(dry_run_mock=True)
        # 1) Verifikasi fitur raft_fnet_fn ter-L2-normalisasi di 1/16 dan 1/32
        h, w = 160, 160
        img_a = np.full((h, w, 3), 0.2, dtype=np.float32)
        img_c = np.full((h, w, 3), 0.2, dtype=np.float32)
        # Blok karakter unik 32x32 di (y=64..96, x=32..64) pada A -> bergeser +32 px ke (x=64..96) pada C
        yy, xx = np.mgrid[0:32, 0:32].astype(np.float32)
        patch = np.stack(
            [
                0.85 * (xx / 31.0),
                0.85 * (yy / 31.0),
                0.90 - 0.5 * ((xx + yy) / 62.0),
            ],
            axis=-1,
        ).astype(np.float32)
        img_a[64:96, 32:64] = patch
        img_c[64:96, 64:96] = patch

        fa = models["raft_fnet_fn"](img_a)
        fc = models["raft_fnet_fn"](img_c)
        self.assertEqual(fa["s16"].shape[1:], (10, 10))
        self.assertEqual(fa["s32"].shape[1:], (5, 5))
        norms_16 = np.sqrt(np.sum(fa["s16"] ** 2, axis=0))
        self.assertTrue(np.all(norms_16 <= 1.0 + 1e-4))

        # Prior flow_block0 = 0; objek bergeser +32 px (2 sel di s16 -> di dalam radius r=4)
        zero_b0 = np.zeros((4, h, w), dtype=np.float32)
        flow_ac_win, flow_ca_win = dm.compute_windowed_feature_flow(
            fa, fc, zero_b0, radius_feat=4, feat_stride=16, spec_name="r4_s16"
        )
        # Cek di pusat blok pada A (y=72..88, x=40..56) dan pada C (y=72..88, x=72..88)
        med_ac_x = float(np.median(flow_ac_win[0, 72:88, 40:56]))
        med_ca_x = float(np.median(flow_ca_win[0, 72:88, 72:88]))
        self.assertAlmostEqual(med_ac_x, 32.0, delta=6.0)
        self.assertAlmostEqual(med_ca_x, -32.0, delta=6.0)

        # 2) Buktikan Lengan 3 di run_four_arms_on_sample 100% independen dari RAFT global (tidak memangkas RAFT global)
        sample_cal = {
            "triplet_id": "CLIP_0017_S1_F0022_0023_0024",
            "clip_id": "CLIP_0017",
            "Series_Group_ID": "AKUDAMA_DRIVE",
            "dev_split": "cal32",
            "x0": "570",
            "y0": "56",
            "crop_size": "576",
        }
        out_normal = dm.run_four_arms_on_sample(sample_cal, models, dry_run_mock=True)

        models_corrupt_global = dict(models)
        models_corrupt_global["raft_flow_fn"] = lambda i1, i2: np.stack(
            [
                np.full(i1.shape[:2], 250.0, dtype=np.float32),
                np.full(i1.shape[:2], -180.0, dtype=np.float32),
            ],
            axis=0,
        )
        out_corrupt = dm.run_four_arms_on_sample(sample_cal, models_corrupt_global, dry_run_mock=True)

        for spec_name, _, _ in dm.CANDIDATE_WINDOW_SPECS:
            self.assertTrue(
                np.array_equal(
                    out_normal["arm3_windowed"][spec_name]["pred_full_inject"],
                    out_corrupt["arm3_windowed"][spec_name]["pred_full_inject"],
                ),
                f"Lengan 3 {spec_name} tidak boleh berubah ketika RAFT global dirusak",
            )
            self.assertTrue(
                np.array_equal(
                    out_normal["arm3_windowed"][spec_name]["signals"]["flow_delta_vs_block0"],
                    out_corrupt["arm3_windowed"][spec_name]["signals"]["flow_delta_vs_block0"],
                )
            )

    def test_windowed_arm3_pyramid_s32_to_s16_recovers_large_shift_without_clipping(self) -> None:
        models = dm.build_precheck_models(dry_run_mock=True)
        # 256x256 -> s16 = 16x16 (stride 16), s32 = 8x8 (stride 32)
        h, w = 256, 256
        img_a = np.full((h, w, 3), 0.15, dtype=np.float32)
        img_c = np.full((h, w, 3), 0.15, dtype=np.float32)
        # Blok unik 64x64 di x=32..96 pada A -> bergeser +96 px (6 sel di s16, 3 sel di s32) ke x=128..192 pada C
        yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
        patch = np.stack(
            [
                0.90 * (xx / 63.0),
                0.85 * (yy / 63.0),
                0.88 - 0.55 * ((xx + yy) / 126.0),
            ],
            axis=-1,
        ).astype(np.float32)
        img_a[96:160, 32:96] = patch
        img_c[96:160, 128:192] = patch

        fa = models["raft_fnet_fn"](img_a)
        fc = models["raft_fnet_fn"](img_c)
        zero_b0 = np.zeros((4, h, w), dtype=np.float32)

        # Piramida r4_s16_s32 (kasar 1/32 radius 4 -> 128 px, lalu halus 1/16) wajib menemukan +96 px
        flow_ac_pyr, _ = dm.compute_windowed_feature_flow(
            fa, fc, zero_b0, radius_feat=4, feat_stride=32, spec_name="r4_s16_s32"
        )
        med_pyr_x = float(np.median(flow_ac_pyr[0, 112:144, 48:80]))
        self.assertAlmostEqual(med_pyr_x, 96.0, delta=12.0)

        # Jendela tunggal r4_s16 (maks +/-64 px dari prior 0 + subpiksel <= 0.5 sel = 8 px)
        flow_ac_s16, _ = dm.compute_windowed_feature_flow(
            fa, fc, zero_b0, radius_feat=4, feat_stride=16, spec_name="r4_s16"
        )
        self.assertLessEqual(float(np.max(np.abs(flow_ac_s16))), 72.0 + 1e-3)

    def test_subpixel_parabolic_refinement_1p5_cell_shift_and_1080p_cell_scale(self) -> None:
        # 1) Uji refinement subpiksel pada pergeseran 1.5 sel (target galat < 0.25 sel)
        hf, wf = 16, 16
        yy, xx = np.mgrid[0:hf, 0:wf].astype(np.float32)

        def _make_smooth_feature(shift_x: float, shift_y: float) -> np.ndarray:
            xs = xx - shift_x
            ys = yy - shift_y
            # Multi-channel bump kontinu agar cosine similarity cekung mulus di sekitar pergeseran 1.5 sel
            chans = []
            for cy, cx in ((5.0, 5.0), (5.0, 10.0), (10.0, 5.0), (10.0, 10.0), (7.5, 7.5)):
                g = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2.0 * 1.6 ** 2))
                chans.append(g)
            chans.append(0.35 * np.sin(xs * 0.6))
            chans.append(0.35 * np.cos(ys * 0.6))
            arr = np.stack(chans, axis=0).astype(np.float32)
            norm = np.sqrt(np.sum(arr * arr, axis=0, keepdims=True))
            return (arr / np.maximum(norm, 1e-6)).astype(np.float32)

        feat_src = _make_smooth_feature(0.0, 0.0)
        feat_dst = _make_smooth_feature(1.5, -0.5)
        prior_zero = np.zeros((2, hf, wf), dtype=np.float32)
        flow_f = dm._local_window_corr_search(feat_src, feat_dst, prior_zero, radius=4)

        est_dx = float(np.median(flow_f[0, 5:11, 5:11]))
        est_dy = float(np.median(flow_f[1, 5:11, 5:11]))
        self.assertLess(abs(est_dx - 1.5), 0.25, f"Galat subpiksel dx terlalu besar: est={est_dx:.4f} vs 1.5")
        self.assertLess(abs(est_dy - (-0.5)), 0.25, f"Galat subpiksel dy terlalu besar: est={est_dy:.4f} vs -0.5")

        # 2) Uji skala sel 1080p nyata: 72x128 -> 15 px/sel, 36x64 -> 30 px/sel
        # Pakai dimensi 1080x1920 ringan dengan feature map 1-kanal untuk verifikasi cepat di CPU
        h1080, w1080 = 1080, 1920
        feat_1080 = {
            "s16": np.ones((1, 72, 128), dtype=np.float32),
            "s32": np.ones((1, 36, 64), dtype=np.float32),
        }
        fb0_1080 = np.zeros((4, h1080, w1080), dtype=np.float32)

        expected_1080 = {
            "r4_s16": (15.0, 4, 60.0),
            "r8_s16": (15.0, 9, 135.0),
            "r16_s16": (15.0, 17, 255.0),
            "r4_s16_s32": (30.0, 4, 120.0),
        }
        for spec_name, r_feat, f_stride in dm.CANDIDATE_WINDOW_SPECS:
            _, _, meta = dm.compute_windowed_feature_flow(
                feat_1080,
                feat_1080,
                fb0_1080,
                radius_feat=r_feat,
                feat_stride=f_stride,
                spec_name=spec_name,
                return_meta=True,
            )
            exp_cell, exp_r, exp_eff = expected_1080[spec_name]
            self.assertAlmostEqual(meta["cell_px"], exp_cell, places=5)
            self.assertEqual(meta["search_r_cells"], exp_r)
            self.assertAlmostEqual(meta["effective_radius_px"], exp_eff, places=5)
            self.assertAlmostEqual(meta["effective_radius_px"], meta["search_r_cells"] * meta["cell_px"], places=5)

    def test_splat_block0_prior_rigid_translation_aligns_object_on_grid_a_and_c(self) -> None:
        # Objek kotak rigid 40x40 bergerak v_AC = (+40, 0) px:
        # Frame A: x in [20, 60), Frame B (t=0.5): x in [40, 80), Frame C: x in [60, 100)
        h, w = 80, 120
        fb0 = np.zeros((4, h, w), dtype=np.float32)
        obj_b = (slice(20, 60), slice(40, 80))
        fb0[0][obj_b] = -20.0  # f_t0: B -> A
        fb0[2][obj_b] = +20.0  # f_t1: B -> C

        res = dm.splat_block0_prior_to_ac_grids(fb0)
        prior_ac_a = res["prior_ac_grid_a"]
        prior_ca_c = res["prior_ca_grid_c"]
        prior_conf = res["prior_splat_conf"]

        # Di grid A, seluruh objek termasuk batas kiri (x=20) & batas kanan (x=59) wajib mendekati +40.0 px (galat < 0.2 px)
        obj_a_patch = prior_ac_a[0, 20:60, 20:60]
        self.assertAlmostEqual(float(np.min(obj_a_patch)), 40.0, delta=0.2)
        self.assertAlmostEqual(float(np.max(obj_a_patch)), 40.0, delta=0.2)
        self.assertAlmostEqual(float(prior_ac_a[0, 20, 20]), 40.0, delta=0.2)
        self.assertAlmostEqual(float(prior_ac_a[0, 59, 59]), 40.0, delta=0.2)

        # Di grid C, seluruh objek termasuk batas kiri (x=60) & batas kanan (x=99) wajib mendekati -40.0 px (galat < 0.2 px)
        obj_c_patch = prior_ca_c[0, 20:60, 60:100]
        self.assertAlmostEqual(float(np.min(obj_c_patch)), -40.0, delta=0.2)
        self.assertAlmostEqual(float(np.max(obj_c_patch)), -40.0, delta=0.2)
        self.assertAlmostEqual(float(prior_ca_c[0, 20, 60]), -40.0, delta=0.2)
        self.assertAlmostEqual(float(prior_ca_c[0, 59, 99]), -40.0, delta=0.2)

        # Lubang disocclusion di grid A (x in [60, 80)) ditandai bobot splat w_ac == 0.0 & prior_splat_conf == 0.0
        self.assertAlmostEqual(float(np.max(res["w_ac"][20:60, 60:80])), 0.0, places=5)
        self.assertAlmostEqual(float(np.max(prior_conf[20:60, 60:80])), 0.0, places=5)

    def test_real_alpha_loader_05_patches_v3_nobg_50_of_56_and_halo_crop(self) -> None:
        manifest_path = REPO_ROOT / dm.DEFAULT_DIAG_MANIFEST_REL
        splits = dm.load_dev56_and_locked_splits(manifest_path, filter_out_g2_from_source=True)
        n_with_alpha = 0
        n_without_alpha = 0
        checked_halo_ring = False

        for row in splits["all_dev56"]:
            alpha_mask, has_alpha, halo_valid = dm.load_real_alpha_mask_for_sample(REPO_ROOT, row, (1080, 1920))
            self.assertEqual(alpha_mask.shape, (1080, 1920))
            self.assertEqual(halo_valid.shape, (1080, 1920))
            self.assertEqual(alpha_mask.dtype, np.bool_)
            self.assertEqual(halo_valid.dtype, np.bool_)
            if has_alpha:
                n_with_alpha += 1
                self.assertGreater(int(halo_valid.sum()), 0)
                if not checked_halo_ring and int(alpha_mask.sum()) > 0:
                    # Pastikan ada area non-karakter di dalam kotak crop untuk cincin halo
                    ring_candidates = (~alpha_mask) & halo_valid
                    self.assertGreater(int(ring_candidates.sum()), 0)
                    checked_halo_ring = True
            else:
                n_without_alpha += 1
                self.assertEqual(int(alpha_mask.sum()), 0)
                self.assertEqual(int(halo_valid.sum()), 0)

        self.assertEqual(n_with_alpha, 50)
        self.assertEqual(n_without_alpha, 6)
        self.assertTrue(checked_halo_ring)

    def test_oob_fb_inconsistency_and_splat_zero_confidence(self) -> None:
        # Probe Codex: lebar 16 px, x=10, flow +8 menuju x=18 (OOB!)
        h, w = 16, 16
        flow_ac = np.zeros((2, h, w), dtype=np.float32)
        flow_ca = np.zeros((2, h, w), dtype=np.float32)
        flow_ac[0, :, :] = 8.0
        flow_ca[0, :, :] = -8.0

        inc_ac, err_ac = dm._compute_fb_inconsistency_numpy(flow_ac, flow_ca)
        # x=10..15 menuju x=18..23 (OOB) wajib inconsistent=True dan fb_err besar (bukan 0!)
        self.assertTrue(bool(np.all(inc_ac[:, 10:])))
        self.assertGreater(float(np.min(err_ac[:, 10:])), 1e4)
        # x=0..7 menuju x=8..15 (in-bounds) konsisten
        self.assertTrue(bool(np.all(~inc_ac[:, :8])))
        self.assertAlmostEqual(float(np.max(err_ac[:, :8])), 0.0, places=5)

        # Jika seluruh flow OOB (+20 pada lebar 16), conf=0 -> hole_conf wajib all-0.0
        img_dummy = np.zeros((h, w, 3), dtype=np.float32)
        fb0_zero = np.zeros((4, h, w), dtype=np.float32)
        oob_ac = np.zeros((2, h, w), dtype=np.float32)
        oob_ca = np.zeros((2, h, w), dtype=np.float32)
        oob_ac[0] = 20.0
        oob_ca[0] = -20.0
        cand = dm._prepare_ac_candidate_and_signals(img_dummy, img_dummy, oob_ac, oob_ca, fb0_zero, fb0_zero, t=0.5)
        self.assertAlmostEqual(float(np.max(cand["signals"]["hole_conf"])), 0.0, places=6)
        self.assertAlmostEqual(float(np.max(cand["conf_t"])), 0.0, places=6)

    def test_3x3_descriptor_adjacent_objects_2axis_subpixel_and_torch_numpy_parity(self) -> None:
        # (a) Dua objek bersebelahan dengan prior berbeda tidak tercampur di batas
        hf, wf, c = 16, 16, 8
        rng = np.random.default_rng(123)
        feat_left = rng.normal(size=(c, hf, wf)).astype(np.float32)
        feat_right = rng.normal(size=(c, hf, wf)).astype(np.float32)
        feat_src = np.concatenate([feat_left[:, :, :8], feat_right[:, :, 8:]], axis=2)
        # Objek kiri geser +2 di X, objek kanan geser -2 di X (di dalam separuh masing-masing)
        feat_dst = np.zeros_like(feat_src)
        feat_dst[:, :, 2:8] = feat_left[:, :, 0:6]
        feat_dst[:, :, 8:14] = feat_right[:, :, 10:16]
        prior = np.zeros((2, hf, wf), dtype=np.float32)
        prior[0, :, :8] = 2.0
        prior[0, :, 8:] = -2.0

        fl_adj = dm._local_window_corr_search(feat_src, feat_dst, prior, radius=2, backend="numpy")
        # Piksel dekat batas kiri (x=5) tetap +2 dan dekat batas kanan (x=10) tetap -2
        self.assertAlmostEqual(float(np.median(fl_adj[0, 3:13, 3:6])), 2.0, delta=0.25)
        self.assertAlmostEqual(float(np.median(fl_adj[0, 3:13, 10:13])), -2.0, delta=0.25)

        # (b) Geseran pecahan sel 2-sumbu (dx=+1.5, dy=-1.5) galat < 0.25 sel di kedua sumbu
        yy, xx = np.mgrid[0:hf, 0:wf].astype(np.float32)

        def _make_2d_feat(sx: float, sy: float) -> np.ndarray:
            xs = xx - sx
            ys = yy - sy
            ch = [
                np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2.0 * 1.8 ** 2))
                for cy, cx in ((4.0, 4.0), (4.0, 11.0), (11.0, 4.0), (11.0, 11.0), (7.5, 7.5))
            ]
            ch.append(0.35 * np.sin(xs * 0.55))
            ch.append(0.35 * np.cos(ys * 0.55))
            arr = np.stack(ch, axis=0).astype(np.float32)
            n = np.sqrt(np.sum(arr * arr, axis=0, keepdims=True))
            return (arr / np.maximum(n, 1e-6)).astype(np.float32)

        f_s = _make_2d_feat(0.0, 0.0)
        f_d = _make_2d_feat(1.5, -1.5)
        fl_2d_np = dm._local_window_corr_search(f_s, f_d, np.zeros((2, hf, wf), dtype=np.float32), radius=4, backend="numpy")
        est_x = float(np.median(fl_2d_np[0, 5:11, 5:11]))
        est_y = float(np.median(fl_2d_np[1, 5:11, 5:11]))
        self.assertLess(abs(est_x - 1.5), 0.25)
        self.assertLess(abs(est_y - (-1.5)), 0.25)

        # (c) Paritas ketat PyTorch CPU vs NumPy CPU <= 0.05 sel termasuk tepi gambar & prior acak
        f_rand_a = rng.normal(size=(16, 12, 14)).astype(np.float32)
        f_rand_c = rng.normal(size=(16, 12, 14)).astype(np.float32)
        prior_rand = rng.uniform(-3.5, 3.5, size=(2, 12, 14)).astype(np.float32)
        out_np = dm._local_window_corr_search(f_rand_a, f_rand_c, prior_rand, radius=3, backend="numpy")
        out_th = dm._local_window_corr_search(
            f_rand_a, f_rand_c, prior_rand, radius=3, backend="torch", device="cpu"
        )
        max_diff = float(np.max(np.abs(out_np - out_th)))
        self.assertLessEqual(max_diff, 0.05, f"Paritas Torch CPU vs NumPy melampaui 0.05 sel: {max_diff}")

        # Paritas juga pada fitur kontinu 2-sumbu
        fl_2d_th = dm._local_window_corr_search(
            f_s, f_d, np.zeros((2, hf, wf), dtype=np.float32), radius=4, backend="torch", device="cpu"
        )
        self.assertLessEqual(float(np.max(np.abs(fl_2d_np - fl_2d_th))), 0.05)

    def test_flow_miss_d0_codes_567_and_residual_rel_ac_fields(self) -> None:
        self.assertEqual(dm.FLOW_MISS_D0_CODES, (5, 6, 7))
        cat_map = np.arange(9, dtype=np.uint8).reshape(3, 3)
        fm = np.isin(cat_map, dm.FLOW_MISS_D0_CODES)
        included = set(int(v) for v in cat_map[fm])
        excluded = set(int(v) for v in cat_map[~fm])
        self.assertEqual(included, {5, 6, 7})
        self.assertTrue({2, 3, 4}.issubset(excluded))

        # Probe Codex: translasi simetris t0=-40, t1=+40 -> endpoint residual 40 px, rel_ac residual 80 px
        h, w = 32, 32
        fb0 = np.zeros((4, h, w), dtype=np.float32)
        ftb = np.zeros((4, h, w), dtype=np.float32)
        ftb[0] = -40.0
        ftb[2] = +40.0
        vm = np.ones((h, w), dtype=bool)
        audit = dm.compute_post_block0_residual_and_crop576_audit(fb0, ftb, vm, {"x0": 0, "y0": 0, "crop_size": 32})
        self.assertAlmostEqual(audit["median"], 40.0, places=4)
        self.assertAlmostEqual(audit["rel_ac_median"], 80.0, places=4)
        self.assertAlmostEqual(audit["rel_ac_p95"], 80.0, places=4)
        self.assertAlmostEqual(audit["rel_ac_mean"], 80.0, places=4)


if __name__ == "__main__":
    unittest.main()
