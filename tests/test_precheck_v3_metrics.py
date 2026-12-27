"""
tests/test_precheck_v3_metrics.py — Unit test CPU-only untuk Paket 25B (WF #25 Rev 2).
Memverifikasi seluruh kontrak, invarian kalibrasi G1 baru, fail-closed NaN/Inf,
fallback EDT murni NumPy, dan bootstrap klaster level clip_id tanpa GPU.
"""

from __future__ import annotations

import ast
import math
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.precheck_v3 import metrics_g1_v3 as M


class TestPrecheckV3Metrics(unittest.TestCase):
    def test_01_static_invariants_no_torch_on_import_and_zero_prod_assert(self) -> None:
        mod_path = PROJECT_ROOT / "scripts" / "precheck_v3" / "metrics_g1_v3.py"
        src = mod_path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        asserts = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        self.assertEqual(len(asserts), 0, f"Ditemukan assert produksi pada {mod_path}")

        # Pastikan tidak mengimpor torch saat modul diimpor dalam proses bersih
        cmd = [
            sys.executable,
            "-B",
            "-c",
            (
                "import sys; "
                f"sys.path.insert(0, {str(PROJECT_ROOT)!r}); "
                "import scripts.precheck_v3.metrics_g1_v3 as m; "
                "print('TORCH_LOADED=' + str('torch' in sys.modules)); "
                "print('D0_LEN=' + str(len(m.D0_CATEGORY_NAMES)))"
            ),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        self.assertIn("TORCH_LOADED=False", res.stdout)
        self.assertIn("D0_LEN=8", res.stdout)

        # Pastikan konstanta kontrak terkunci tepat
        self.assertAlmostEqual(M.DAMAGED_LPIPS_THRESH, 0.35)
        self.assertAlmostEqual(M.RECOVERED_REL_DROP, 0.20)
        self.assertEqual(M.HALO_RING_MIN_PX, 8)
        self.assertEqual(M.HALO_RING_MAX_PX, 32)
        self.assertEqual(M.DEFAULT_BOOTSTRAP_B, 2000)

    def test_02_spatial_lpips_map_identity_proxy_and_custom_fn(self) -> None:
        img, _ = M._render_synthetic_anime_frame((64, 64), 32.0, 32.0, 12.0)
        zero_map = M.compute_spatial_lpips_map(img, img.copy())
        self.assertEqual(zero_map.shape, (64, 64))
        self.assertEqual(zero_map.dtype, np.float32)
        self.assertTrue(np.all(zero_map == 0.0))

        blurred = M._blur_rgb(img, radius=2, passes=2)
        diff_map = M.compute_spatial_lpips_map(blurred, img)
        self.assertEqual(diff_map.shape, (64, 64))
        self.assertGreater(float(diff_map.mean()), 0.01)
        self.assertTrue(np.all(diff_map >= 0.0))

        # Custom lpips_spatial_fn dengan shape (1, 1, H, W)
        def _fake_fn(p: np.ndarray, g: np.ndarray) -> np.ndarray:
            return np.mean(np.abs(p - g), axis=-1)[None, None, :, :]

        custom = M.compute_spatial_lpips_map(blurred, img, lpips_spatial_fn=_fake_fn)
        self.assertEqual(custom.shape, (64, 64))
        self.assertEqual(custom.dtype, np.float32)

        # Non-finite propagasi NaN
        bad = img.copy()
        bad[5, 5, 0] = np.nan
        nan_map = M.compute_spatial_lpips_map(bad, img)
        self.assertTrue(np.all(np.isnan(nan_map)))

        # Shape tidak cocok -> ValueError
        with self.assertRaises(ValueError):
            M.compute_spatial_lpips_map(img[:32, :32, :], img)

    def test_03_temporal_edge_err_vs_gt_invariants(self) -> None:
        # Gerak non-linear kuat: B jauh dari 0.5*(A + C)
        img_a, _ = M._render_synthetic_anime_frame((96, 96), 34.0, 56.0, 16.0)
        gt, _ = M._render_synthetic_anime_frame((96, 96), 48.0, 44.0, 16.0)
        img_c, _ = M._render_synthetic_anime_frame((96, 96), 54.0, 62.0, 16.0)

        # GT eksak WAJIB tepat 0.0
        err_gt = M.compute_temporal_edge_err_vs_gt(gt, gt, img_a, img_c)
        self.assertEqual(err_gt, 0.0)

        # Kontrol degradasi harus memicu galat besar
        err_blur = M.compute_temporal_edge_err_vs_gt(M._blur_rgb(gt, 2, 3), gt, img_a, img_c)
        err_double = M.compute_temporal_edge_err_vs_gt(
            0.5 * M._shift_rgb_edge(gt, -2, -3) + 0.5 * M._shift_rgb_edge(gt, 2, 3),
            gt,
            img_a,
            img_c,
        )
        err_hold = M.compute_temporal_edge_err_vs_gt(img_a, gt, img_a, img_c)
        err_flicker = M.compute_temporal_edge_err_vs_gt(
            np.clip(gt - 0.16, 0.0, 1.0), gt, img_a, img_c
        )

        for label, val in (
            ("blur", err_blur),
            ("double", err_double),
            ("hold", err_hold),
            ("flicker", err_flicker),
        ):
            self.assertGreater(val, 0.03, f"temporal_edge_err_vs_gt terlalu kecil untuk {label}: {val}")

        # Propagasi NaN
        bad = gt.copy()
        bad[0, 0, 0] = np.inf
        self.assertTrue(math.isnan(M.compute_temporal_edge_err_vs_gt(bad, gt, img_a, img_c)))

    def test_04_line_art_metrics_tolerance_thickness_and_edt_fallback(self) -> None:
        # Bangun garis vertikal hitam 1 px di atas latar cerah
        gt_1px = np.full((64, 64, 3), 0.90, dtype=np.float32)
        gt_1px[8:56, 32:33, :] = 0.05

        # Identitas
        res_id = M.compute_line_art_metrics(gt_1px, gt_1px)
        self.assertEqual(res_id["line_recall_1px"], 1.0)
        self.assertEqual(res_id["line_precision_1px"], 1.0)
        self.assertEqual(res_id["line_f1_1px"], 1.0)
        self.assertEqual(res_id["line_f1_2px"], 1.0)
        self.assertEqual(res_id["line_thickness_err_px"], 0.0)
        self.assertEqual(res_id["gt_line_px_count"], 48)

        # Geser 1 px -> tetap masuk toleransi 1 px & 2 px
        shift_1 = M._shift_rgb_edge(gt_1px, 0, 1)
        res_s1 = M.compute_line_art_metrics(shift_1, gt_1px)
        self.assertEqual(res_s1["line_f1_1px"], 1.0)
        self.assertEqual(res_s1["line_f1_2px"], 1.0)

        # Geser 3 px -> gagal pada 1 px & 2 px
        shift_3 = M._shift_rgb_edge(gt_1px, 0, 3)
        res_s3 = M.compute_line_art_metrics(shift_3, gt_1px)
        self.assertEqual(res_s3["line_f1_1px"], 0.0)
        self.assertEqual(res_s3["line_f1_2px"], 0.0)

        # Perubahan ketebalan: garis 1 px menjadi 3 px -> line_thickness_err_px ~ 2.0 px
        pred_3px = np.full((64, 64, 3), 0.90, dtype=np.float32)
        pred_3px[8:56, 31:34, :] = 0.05
        res_thick = M.compute_line_art_metrics(pred_3px, gt_1px)
        self.assertGreater(res_thick["line_thickness_err_px"], 1.5)

        # Verifikasi fallback EDT murni NumPy cocok dengan SciPy EDT (jika tersedia)
        mask = np.ones((32, 32), dtype=bool)
        mask[5, 7] = False
        mask[20, 22] = False
        mask[12, 15] = False
        edt_np = M._distance_transform_edt(mask, force_numpy=True)
        edt_default = M._distance_transform_edt(mask, force_numpy=False)
        np.testing.assert_allclose(edt_np, edt_default, rtol=1e-5, atol=1e-5)

        # Frame kosong tanpa garis (pred == gt) -> tetap 1.0 dan thickness 0.0
        blank = np.full((32, 32, 3), 0.85, dtype=np.float32)
        res_blank = M.compute_line_art_metrics(blank, blank)
        self.assertEqual(res_blank["line_f1_1px"], 1.0)
        self.assertEqual(res_blank["line_thickness_err_px"], 0.0)
        self.assertEqual(res_blank["gt_line_px_count"], 0)

    def test_05_halo_ring_lpips_and_empty_ring_behavior(self) -> None:
        img, alpha = M._render_synthetic_anime_frame((128, 128), 64.0, 64.0, 20.0)
        ring = M.build_halo_ring_mask(alpha, min_px=8, max_px=32)
        self.assertGreater(int(ring.sum()), 0)
        # Tidak boleh tumpang tindih dengan karakter
        self.assertFalse(np.any(ring & (alpha >= 0.5)))

        lp = np.zeros((128, 128), dtype=np.float32)
        lp[ring] = 0.25
        val = M.compute_halo_ring_lpips(img, img, alpha, lpips_map=lp)
        self.assertAlmostEqual(val, 0.25, places=6)
        # Bool alpha_mask harus identik dengan float32
        val_bool = M.compute_halo_ring_lpips(img, img, alpha >= 0.5, lpips_map=lp)
        self.assertAlmostEqual(val_bool, 0.25, places=6)

        # Cincin kosong (alpha semua 0) -> NaN jika strict_empty_nan=True, 0.0 jika False
        empty_alpha = np.zeros((128, 128), dtype=np.float32)
        self.assertTrue(math.isnan(M.compute_halo_ring_lpips(img, img, empty_alpha, lpips_map=lp, strict_empty_nan=True)))
        self.assertEqual(M.compute_halo_ring_lpips(img, img, empty_alpha, lpips_map=lp, strict_empty_nan=False), 0.0)

        # NaN di dalam cincin -> fail-closed NaN
        lp_nan = lp.copy()
        ys, xs = np.where(ring)
        lp_nan[ys[0], xs[0]] = np.nan
        self.assertTrue(math.isnan(M.compute_halo_ring_lpips(img, img, alpha, lpips_map=lp_nan)))

    def test_06_sample_metrics_locked_denominator_d0_and_nan_fail_closed(self) -> None:
        h, w = 64, 64
        img_a, _ = M._render_synthetic_anime_frame((h, w), 28.0, 32.0, 12.0)
        gt, alpha = M._render_synthetic_anime_frame((h, w), 32.0, 32.0, 12.0)
        img_c, _ = M._render_synthetic_anime_frame((h, w), 36.0, 32.0, 12.0)

        # Buat peta LPIPS eksak untuk memeriksa hitungan penyebut terkunci
        base_lp = np.full((h, w), 0.10, dtype=np.float32)
        pred_lp = np.full((h, w), 0.10, dtype=np.float32)

        damaged = np.zeros((h, w), dtype=bool)
        damaged[0:10, 0:10] = True  # 100 piksel rusak
        base_lp[damaged] = 0.50
        # 40 piksel pulih (drop >= 20%: 0.50 -> 0.30, rel_drop=0.40)
        pred_lp[0:4, 0:10] = 0.30
        # 10 piksel memburuk (0.50 -> 0.70, rel_inc=0.40)
        pred_lp[4:5, 0:10] = 0.70
        # 50 piksel tetap 0.50
        pred_lp[5:10, 0:10] = 0.50

        flow_miss = np.zeros((h, w), dtype=bool)
        flow_miss[0:5, 0:10] = True  # 50 piksel flow-miss: 40 improved, 10 worsened -> net = +30/50 = +0.60

        # Bersih: naik +0.002 pada seluruh ~damaged
        pred_lp[~damaged] = 0.102

        # Peta D0 mengikuti konvensi classify_d0_exclusive (0=clean, 1..8=D0_CATEGORY_NAMES[0..7])
        d0_map = np.zeros((h, w), dtype=np.int32)
        d0_map[0:4, 0:10] = 6  # straight_near_midpoint_rife_miss (40 piksel, 100% pulih)
        d0_map[4:10, 0:10] = 2  # one_sided_valid_source (60 piksel, 0% pulih)

        res = M.compute_sample_metrics(
            pred=gt,
            base=img_a,
            gt=gt,
            img_a=img_a,
            img_c=img_c,
            damaged_mask=damaged,
            flow_miss_mask=flow_miss,
            alpha_mask=alpha,
            d0_cat_map=d0_map,
            base_lpips_map=base_lp,
            pred_lpips_map=pred_lp,
        )
        self.assertEqual(res["n_damaged"], 100)
        self.assertEqual(res["n_recovered_damaged"], 40)
        self.assertAlmostEqual(res["recovery_all_damaged"], 0.40, places=6)
        self.assertEqual(res["n_flow_miss"], 50)
        self.assertEqual(res["n_improved_fm"], 40)
        self.assertEqual(res["n_worsened_fm"], 10)
        self.assertAlmostEqual(res["net_flow_miss_recovery"], 0.60, places=6)
        self.assertAlmostEqual(res["delta_lpips_clean"], 0.002, places=6)
        self.assertEqual(len(res["d0_breakdown"]), 8)
        self.assertAlmostEqual(res["d0_breakdown"]["straight_near_midpoint_rife_miss"]["recovery_rate"], 1.0, places=6)
        self.assertAlmostEqual(res["d0_breakdown"]["one_sided_valid_source"]["recovery_rate"], 0.0, places=6)

        # Fail-closed NaN di dalam damaged_mask: recovery_all_damaged WAJIB NaN (bukan 0.0)
        pred_lp_nan = pred_lp.copy()
        pred_lp_nan[0, 0] = np.nan
        res_nan = M.compute_sample_metrics(
            pred=gt,
            base=img_a,
            gt=gt,
            img_a=img_a,
            img_c=img_c,
            damaged_mask=damaged,
            flow_miss_mask=flow_miss,
            alpha_mask=alpha,
            base_lpips_map=base_lp,
            pred_lpips_map=pred_lp_nan,
        )
        self.assertTrue(math.isnan(res_nan["recovery_all_damaged"]))
        self.assertTrue(math.isnan(res_nan["net_flow_miss_recovery"]))
        self.assertTrue(math.isnan(res_nan["lpips_all_pred"]))

    def test_07_clip_clustered_bootstrap_determinism_and_fail_closed(self) -> None:
        # Dict vs list berduplikat & urutan teracak harus menghasilkan CI95 identik
        pairs_a = [("c2", 0.30), ("c1", 0.10), ("c1", 0.20), ("c3", 0.40), ("c4", 0.25)]
        pairs_b = [("c4", 0.25), ("c3", 0.40), ("c2", 0.30), ("c1", 0.20), ("c1", 0.10)]
        ci_a = M.compute_clip_clustered_ci95(pairs_a, n_bootstrap=500, seed=42)
        ci_b = M.compute_clip_clustered_ci95(pairs_b, n_bootstrap=500, seed=42)
        self.assertTrue(ci_a["valid"])
        self.assertEqual(ci_a["n_clips"], 4)
        self.assertAlmostEqual(ci_a["mean"], (0.15 + 0.30 + 0.40 + 0.25) / 4.0, places=8)
        self.assertEqual(ci_a["ci95_lo"], ci_b["ci95_lo"])
        self.assertEqual(ci_a["ci95_hi"], ci_b["ci95_hi"])
        self.assertLessEqual(ci_a["ci95_lo"], ci_a["mean"])
        self.assertLessEqual(ci_a["mean"], ci_a["ci95_hi"])

        # Fail-closed untuk kosong, NaN, Inf
        for bad_in in ([], [("c1", float("nan")), ("c2", 0.1)], {"c1": float("inf")}):
            r = M.compute_clip_clustered_ci95(bad_in, n_bootstrap=200, seed=42)
            self.assertFalse(r["valid"])
            self.assertEqual(r["n_clips"], 0)
            self.assertTrue(math.isnan(r["mean"]))
            self.assertTrue(math.isnan(r["ci95_lo"]))
            self.assertTrue(math.isnan(r["ci95_hi"]))

        # Ratio bootstrap klaster (termasuk multi-triplet pada clip_id yang sama)
        recs = [
            {"clip_id": "c1", "num": 4, "den": 40},
            {"clip_id": "c1", "num": 6, "den": 60},
            {"clip_id": "c2", "num": 20, "den": 100},
            {"clip_id": "c3", "num": 30, "den": 100},
            {"clip_id": "c4", "num": 40, "den": 100},
        ]
        r_ci = M.compute_clip_clustered_ratio_ci95(recs, "num", "den", n_bootstrap=500, seed=42)
        self.assertTrue(r_ci["valid"])
        self.assertEqual(r_ci["n_clips"], 4)
        self.assertAlmostEqual(r_ci["mean"], 0.25, places=8)
        self.assertLess(r_ci["ci95_lo"], r_ci["mean"])
        self.assertGreater(r_ci["ci95_hi"], r_ci["mean"])

        # Ratio fail-closed bila total den == 0 atau ada NaN
        bad_recs = [{"clip_id": "c1", "num": 0, "den": 0}]
        r_bad = M.compute_clip_clustered_ratio_ci95(bad_recs, "num", "den", n_bootstrap=200, seed=42)
        self.assertFalse(r_bad["valid"])
        self.assertTrue(math.isnan(r_bad["mean"]))

    def test_08_g1_calibration_controls_and_fail_closed_gate(self) -> None:
        out = M.run_g1_calibration_controls(size_hw=(128, 128), seed=42)
        self.assertTrue(out["all_invariants_passed"], f"Kontrol kalibrasi G1 gagal: {out['controls']}")

        ctrls = out["controls"]
        self.assertNotIn("pretrained_like", ctrls)
        for req_key in (
            "gt_exact",
            "synthetic_near_gt",
            "synthetic_blur",
            "synthetic_double_edge",
            "synthetic_hold",
            "synthetic_flicker",
        ):
            self.assertIn(req_key, ctrls)

        # Metadata wajib menegaskan ambang absolut hanya untuk kontrol sintetis
        meta = out.get("metadata", {})
        self.assertTrue(meta.get("synthetic_only_thresholds"))
        self.assertEqual(meta.get("case_c_real_clip_line_rule"), "relative_vs_baseline_pre_s10")

        # GT WAJIB lulus 100%
        self.assertTrue(ctrls["gt_exact"]["passed"])
        self.assertEqual(ctrls["gt_exact"]["temporal_edge_err_vs_gt"], 0.0)
        self.assertEqual(ctrls["gt_exact"]["line_f1_1px"], 1.0)
        self.assertEqual(ctrls["gt_exact"]["line_thickness_err_px"], 0.0)

        # Seluruh 4 kontrol degradasi WAJIB gagal
        for deg_key in ("synthetic_blur", "synthetic_double_edge", "synthetic_hold", "synthetic_flicker"):
            self.assertFalse(
                ctrls[deg_key]["passed"],
                f"Degradasi {deg_key} seharusnya gagal G1, namun malah lolos: {ctrls[deg_key]}",
            )
            self.assertGreater(len(ctrls[deg_key]["failed_checks"]), 0)

        # Determinisme
        out2 = M.run_g1_calibration_controls(size_hw=(128, 128), seed=42)
        self.assertEqual(out["controls"], out2["controls"])

        # evaluate_g1_single_sample_pass wajib fail-closed pada NaN/hilang
        v_nan = M.evaluate_g1_single_sample_pass(
            {
                "temporal_edge_err_vs_gt": float("nan"),
                "line_art": {"line_f1_1px": 1.0, "line_thickness_err_px": 0.0},
                "halo_ring_8_32px_lpips": 0.0,
                "lpips_all_pred": 0.0,
            }
        )
        self.assertFalse(v_nan["passed"])
        self.assertIn("temporal_edge_err_vs_gt", v_nan["failed_checks"])

    def test_09_ratio_bootstrap_filters_zero_den_and_fails_closed_on_corrupted_pos_den(self) -> None:
        # 1 klip berpenyebut 0 + 4 klip valid -> klip den=0 dibuang sebelum resampling, CI tetap valid & finite
        valid_only = [
            {"clip_id": "c1", "num": 10, "den": 100},
            {"clip_id": "c2", "num": 20, "den": 100},
            {"clip_id": "c3", "num": 30, "den": 100},
            {"clip_id": "c4", "num": 40, "den": 100},
        ]
        with_zero_clip = valid_only + [{"clip_id": "c0_empty", "num": 0, "den": 0}]
        ci_valid = M.compute_clip_clustered_ratio_ci95(valid_only, "num", "den", n_bootstrap=500, seed=42)
        ci_with_zero = M.compute_clip_clustered_ratio_ci95(with_zero_clip, "num", "den", n_bootstrap=500, seed=42)

        self.assertTrue(ci_with_zero["valid"])
        self.assertEqual(ci_with_zero["n_clips"], 4)
        self.assertAlmostEqual(ci_with_zero["mean"], ci_valid["mean"], places=10)
        self.assertEqual(ci_with_zero["ci95_lo"], ci_valid["ci95_lo"])
        self.assertEqual(ci_with_zero["ci95_hi"], ci_valid["ci95_hi"])

        # Klip den=0 dengan num=NaN tetap dibuang tanpa merusak 4 klip valid
        with_zero_nan = valid_only + [{"clip_id": "c0_empty_nan", "num": float("nan"), "den": 0}]
        ci_zero_nan = M.compute_clip_clustered_ratio_ci95(with_zero_nan, "num", "den", n_bootstrap=500, seed=42)
        self.assertTrue(ci_zero_nan["valid"])
        self.assertEqual(ci_zero_nan["n_clips"], 4)

        # Klip dengan den > 0 namun num NaN/Inf -> WAJIB fail-closed (valid=False)
        for bad_num in (float("nan"), float("inf"), None):
            corrupted = valid_only + [{"clip_id": "c_bad", "num": bad_num, "den": 50}]
            r_cor = M.compute_clip_clustered_ratio_ci95(corrupted, "num", "den", n_bootstrap=200, seed=42)
            self.assertFalse(r_cor["valid"])
            self.assertEqual(r_cor["n_clips"], 0)
            self.assertTrue(math.isnan(r_cor["mean"]))

        # Semua klip berpenyebut 0 atau penyebut negatif/NaN -> WAJIB fail-closed
        for bad_records in (
            [{"clip_id": "c1", "num": 0, "den": 0}, {"clip_id": "c2", "num": 0, "den": 0}],
            valid_only + [{"clip_id": "c_neg", "num": 1, "den": -10}],
            valid_only + [{"clip_id": "c_nan_d", "num": 1, "den": float("nan")}],
        ):
            r_bad = M.compute_clip_clustered_ratio_ci95(bad_records, "num", "den", n_bootstrap=200, seed=42)
            self.assertFalse(r_bad["valid"])
            self.assertTrue(math.isnan(r_bad["mean"]))

    def test_10_halo_valid_region_mask_and_has_alpha_false(self) -> None:
        h, w = 128, 128
        img_a, _ = M._render_synthetic_anime_frame((h, w), 60.0, 64.0, 20.0)
        gt, alpha = M._render_synthetic_anime_frame((h, w), 64.0, 64.0, 20.0)
        img_c, _ = M._render_synthetic_anime_frame((h, w), 68.0, 64.0, 20.0)

        full_ring = M.build_halo_ring_mask(alpha, min_px=8, max_px=32)
        # Batasi area crop valid hanya di separuh kiri gambar (x < 64)
        crop_mask = np.zeros((h, w), dtype=bool)
        crop_mask[:, :64] = True

        cropped_ring = M.build_halo_ring_mask(alpha, min_px=8, max_px=32, valid_region_mask=crop_mask)
        self.assertGreater(int(cropped_ring.sum()), 0)
        self.assertLess(int(cropped_ring.sum()), int(full_ring.sum()))
        self.assertFalse(np.any(cropped_ring & (~crop_mask)))

        # Nilai LPIPS di dalam crop = 0.20, di luar crop = 99.0 -> halo WAJIB 0.20 persis
        lp = np.full((h, w), 99.0, dtype=np.float32)
        lp[crop_mask] = 0.20
        val_crop = M.compute_halo_ring_lpips(
            gt, gt, alpha, lpips_map=lp, valid_region_mask=crop_mask, has_alpha=True
        )
        self.assertAlmostEqual(val_crop, 0.20, places=6)

        damaged = np.zeros((h, w), dtype=bool)
        damaged[0:10, 0:10] = True
        base_lp = np.full((h, w), 0.10, dtype=np.float32)
        base_lp[damaged] = 0.50

        sm_crop = M.compute_sample_metrics(
            pred=gt,
            base=img_a,
            gt=gt,
            img_a=img_a,
            img_c=img_c,
            damaged_mask=damaged,
            flow_miss_mask=damaged,
            alpha_mask=alpha,
            base_lpips_map=base_lp,
            pred_lpips_map=lp,
            valid_region_mask=crop_mask,
            has_alpha=True,
        )
        self.assertTrue(sm_crop["halo_available"])
        self.assertEqual(sm_crop["halo_ring_px_count"], int(cropped_ring.sum()))
        self.assertAlmostEqual(sm_crop["halo_ring_8_32px_lpips"], 0.20, places=6)

        # has_alpha=False -> halo_available=False, px_count=0, halo_lpips=NaN (walau alpha non-kosong)
        val_no_alpha = M.compute_halo_ring_lpips(
            gt, gt, alpha, lpips_map=lp, valid_region_mask=crop_mask, has_alpha=False
        )
        self.assertTrue(math.isnan(val_no_alpha))

        sm_no_alpha = M.compute_sample_metrics(
            pred=gt,
            base=img_a,
            gt=gt,
            img_a=img_a,
            img_c=img_c,
            damaged_mask=damaged,
            flow_miss_mask=damaged,
            alpha_mask=alpha,
            base_lpips_map=base_lp,
            pred_lpips_map=base_lp,
            valid_region_mask=crop_mask,
            has_alpha=False,
        )
        self.assertFalse(sm_no_alpha["halo_available"])
        self.assertEqual(sm_no_alpha["halo_ring_px_count"], 0)
        self.assertTrue(math.isnan(sm_no_alpha["halo_ring_8_32px_lpips"]))

        # evaluate_g1_single_sample_pass: halo_available=False tidak memicu kegagalan halo,
        # namun bila halo_available=True (atau absen) dan halo NaN -> tetap fail-closed.
        v_no_alpha = M.evaluate_g1_single_sample_pass(
            {
                "temporal_edge_err_vs_gt": 0.0,
                "line_art": {"line_f1_1px": 1.0, "line_thickness_err_px": 0.0},
                "halo_ring_8_32px_lpips": float("nan"),
                "halo_available": False,
                "lpips_all_pred": 0.0,
            }
        )
        self.assertTrue(v_no_alpha["passed"])

        v_nan_halo = M.evaluate_g1_single_sample_pass(
            {
                "temporal_edge_err_vs_gt": 0.0,
                "line_art": {"line_f1_1px": 1.0, "line_thickness_err_px": 0.0},
                "halo_ring_8_32px_lpips": float("nan"),
                "halo_available": True,
                "lpips_all_pred": 0.0,
            }
        )
        self.assertFalse(v_nan_halo["passed"])
        self.assertIn("halo_ring_8_32px_lpips", v_nan_halo["failed_checks"])


if __name__ == "__main__":
    unittest.main()
