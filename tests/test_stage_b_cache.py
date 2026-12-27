"""Unit test CPU-only Paket 27A (`scripts/stage_b_mhss/cache_and_data.py`)."""

from __future__ import annotations

import ast
import csv
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.precheck_v3.data_and_models import (
    DEFAULT_DATA_ROOT,
    DEV_CAL_SERIES,
    FORBIDDEN_EVAL_SERIES,
    FORBIDDEN_HOLDOUT_G2_SERIES,
    _extract_row_series,
)
from scripts.precheck_v3.metrics_g1_v3 import (
    DAMAGED_LPIPS_THRESH,
    RECOVERED_REL_DROP,
)
from scripts.stage_b_mhss import cache_and_data as cd


def _bilinear_backward_warp(img_hwc: np.ndarray, flow_2hw: np.ndarray) -> np.ndarray:
    """Warp backward sederhana (NumPy murni) untuk uji equivariance hflip+flow."""
    h, w, c = img_hwc.shape
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    sx = np.clip(xx + flow_2hw[0], 0.0, float(w - 1))
    sy = np.clip(yy + flow_2hw[1], 0.0, float(h - 1))
    x0 = np.floor(sx).astype(np.int32)
    y0 = np.floor(sy).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (sx - x0)[..., None]
    wy = (sy - y0)[..., None]
    out = (
        img_hwc[y0, x0] * (1.0 - wx) * (1.0 - wy)
        + img_hwc[y0, x1] * wx * (1.0 - wy)
        + img_hwc[y1, x0] * (1.0 - wx) * wy
        + img_hwc[y1, x1] * wx * wy
    )
    return out.astype(np.float32)


class TestStageBCacheAndData(unittest.TestCase):
    def test_lazy_torch_import_and_zero_prod_assert(self) -> None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        code = (
            "import sys; "
            "import scripts.stage_b_mhss.cache_and_data as m; "
            "print('TORCH_IN_MODULES=' + str('torch' in sys.modules))"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("TORCH_IN_MODULES=False", proc.stdout)

        src = Path(cd.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        assert_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        self.assertEqual(len(assert_nodes), 0, "Kode produksi cache_and_data.py tidak boleh mengandung statement assert.")

    def test_public_constants_and_single_source_thresholds(self) -> None:
        self.assertEqual(
            cd.PLAN_DIGEST_LOCKED,
            "afa6d523b0bfabdf969a88cba2745f96d398f1a850b4a873e2b9720db67645f2",
        )
        self.assertEqual(cd.CROP_ORIGIN_ALIGN, 2)
        self.assertEqual(cd.EXPECTED_CAL4_STERILE_ROWS, 1703)
        self.assertEqual(cd.EXPECTED_CAL4_STERILE_CLIPS, 764)
        self.assertEqual(len(cd.INPUT_NPZ_KEYS), 15)
        self.assertEqual(len(cd.SUPERVISION_NPZ_KEYS), 11)
        self.assertTrue(set(cd.INPUT_NPZ_KEYS).isdisjoint(set(cd.SUPERVISION_NPZ_KEYS)))
        self.assertAlmostEqual(float(cd.DAMAGED_LPIPS_THRESH), float(DAMAGED_LPIPS_THRESH), places=7)
        self.assertAlmostEqual(float(cd.RECOVERED_REL_DROP), float(RECOVERED_REL_DROP), places=7)
        self.assertAlmostEqual(float(cd.DAMAGED_LPIPS_THRESH), 0.35, places=7)
        self.assertAlmostEqual(float(cd.RECOVERED_REL_DROP), 0.20, places=7)

    def test_assert_safe_stage_b_dir(self) -> None:
        forbidden_cases = [
            Path("../escape_dir"),
            DEFAULT_DATA_ROOT,
            DEFAULT_DATA_ROOT / "05_PATCHES_576_V3_CLEAN",
            DEFAULT_DATA_ROOT / "06_MODELS",
            DEFAULT_DATA_ROOT / "07_EVAL_RESULTS" / "wf25_precheck_v3",
            DEFAULT_DATA_ROOT / "07_EVAL_RESULTS" / "wf26_precheck_multiscale_v4",
            DEFAULT_DATA_ROOT / "model",
            DEFAULT_DATA_ROOT / "scripts",
            DEFAULT_DATA_ROOT / "tests",
            DEFAULT_DATA_ROOT / "val_1080p",
            DEFAULT_DATA_ROOT / "test_1080p",
        ]
        for bad in forbidden_cases:
            with self.assertRaises(ValueError, msg=f"Seharusnya ditolak: {bad}"):
                cd.assert_safe_stage_b_dir(bad, data_root=DEFAULT_DATA_ROOT)

        allowed_cache = cd.assert_safe_stage_b_dir(Path(r"./cache/wf27_stageb"), data_root=DEFAULT_DATA_ROOT)
        self.assertTrue(str(allowed_cache).lower().endswith("wf27_stageb"))
        allowed_eval = cd.assert_safe_stage_b_dir(
            DEFAULT_DATA_ROOT / "07_EVAL_RESULTS" / "wf27_stage_b_mhss",
            data_root=DEFAULT_DATA_ROOT,
        )
        self.assertTrue(str(allowed_eval).lower().endswith("wf27_stage_b_mhss"))
        with tempfile.TemporaryDirectory() as td:
            resolved_td = cd.assert_safe_stage_b_dir(Path(td), data_root=DEFAULT_DATA_ROOT)
            self.assertEqual(resolved_td, Path(td).resolve())

    def test_load_sterile_cal4_train_rows_real_manifests(self) -> None:
        train_p = DEFAULT_DATA_ROOT / cd.DEFAULT_TRAIN_MANIFEST_REL
        dev56_p = DEFAULT_DATA_ROOT / cd.DEFAULT_DEV56_MANIFEST_REL
        self.assertTrue(train_p.is_file(), f"Manifest train wajib ada: {train_p}")
        self.assertTrue(dev56_p.is_file(), f"Manifest dev56 wajib ada: {dev56_p}")

        rows = cd.load_sterile_cal4_train_rows(data_root=DEFAULT_DATA_ROOT, enforce_exact_counts=True)
        self.assertEqual(len(rows), 1703)
        unique_clips = {str(r["clip_id"]).strip() for r in rows}
        self.assertEqual(len(unique_clips), 764)

        with dev56_p.open("r", encoding="utf-8-sig", newline="") as fh:
            dev56_rows = list(csv.DictReader(fh))
        dev56_cids = {str(r.get("clip_id", "")).strip() for r in dev56_rows}
        dev56_tids = {str(r.get("triplet_id", "")).strip() for r in dev56_rows}

        row_cids = {str(r["clip_id"]).strip() for r in rows}
        row_tids = {str(r["triplet_id"]).strip() for r in rows}
        self.assertEqual(len(row_cids & dev56_cids), 0)
        self.assertEqual(len(row_tids & dev56_tids), 0)

        cal_set = set(DEV_CAL_SERIES)
        for r in rows:
            sg = _extract_row_series(r)
            self.assertIn(sg, cal_set)

    def test_load_sterile_cal4_train_rows_rejects_val_test_contamination(self) -> None:
        cal_series = sorted(DEV_CAL_SERIES)[0]
        val_test_series = sorted(FORBIDDEN_EVAL_SERIES - FORBIDDEN_HOLDOUT_G2_SERIES)[0]
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            train_csv = td_p / "train.csv"
            dev56_csv = td_p / "dev56.csv"
            with train_csv.open("w", encoding="utf-8-sig", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["triplet_id", "clip_id", "Series_Group_ID"])
                w.writeheader()
                w.writerow({"triplet_id": "t1", "clip_id": "c1", "Series_Group_ID": cal_series})
                w.writerow({"triplet_id": "t2", "clip_id": "c2", "Series_Group_ID": val_test_series})
            with dev56_csv.open("w", encoding="utf-8-sig", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["triplet_id", "clip_id", "Series_Group_ID"])
                w.writeheader()
                w.writerow({"triplet_id": "td1", "clip_id": "cd1", "Series_Group_ID": cal_series})

            with self.assertRaises(ValueError):
                cd.load_sterile_cal4_train_rows(
                    data_root=td_p,
                    train_manifest_csv=train_csv,
                    dev56_manifest_csv=dev56_csv,
                    enforce_exact_counts=False,
                )

    def test_run_hflip_rife_s10_with_flow_equivariance(self) -> None:
        h, w = 32, 48
        yy, xx = np.meshgrid(np.linspace(0.0, 1.0, h, dtype=np.float32), np.linspace(0.0, 1.0, w, dtype=np.float32), indexing="ij")
        # Pola asimetris horizontal (gradien kuat di kiri-kanan)
        img_a = np.stack([xx, yy, np.sin(xx * 5.0 + yy * 2.0) * 0.5 + 0.5], axis=-1).astype(np.float32)
        img_c = np.roll(img_a, shift=-3, axis=1)

        # Mock rife_s10 yang memberi flow horizontal konstan berdasar arah gradien input
        def mock_rife_s10(a_in: np.ndarray, c_in: np.ndarray, timestep: float = 0.5) -> Dict[str, np.ndarray]:
            # Jika gradien x positif (asli), shift +3; jika negatif (terbalik horizontal), shift -3
            grad_x = float(np.mean(a_in[:, -1, 0] - a_in[:, 0, 0]))
            dx0 = 3.0 if grad_x > 0.0 else -3.0
            dy0 = 1.5
            dx1 = -2.0 if grad_x > 0.0 else 2.0
            dy1 = -1.0
            flow = np.zeros((4, h, w), dtype=np.float32)
            flow[0] = dx0
            flow[1] = dy0
            flow[2] = dx1
            flow[3] = dy1
            w0 = _bilinear_backward_warp(a_in, flow[:2])
            w1 = _bilinear_backward_warp(c_in, flow[2:4])
            mask = np.clip(a_in[:, :, 0:1], 0.0, 1.0).astype(np.float32)
            pred = w0 * mask + w1 * (1.0 - mask)
            return {"pred": pred, "w0": w0, "w1": w1, "mask": mask[:, :, 0], "flow": flow}

        out_orig = mock_rife_s10(img_a, img_c, 0.5)
        out_flip = cd.run_hflip_rife_s10_with_flow(mock_rife_s10, img_a, img_c, 0.5)

        # Setelah unflip + negasi dx, flow harus identik dengan koordinat asli
        np.testing.assert_allclose(out_flip["flow"], out_orig["flow"], atol=1e-6)
        # Warp img_a dengan out_flip["flow"][:2] harus cocok dengan out_flip["w0"]
        rewarped_w0 = _bilinear_backward_warp(img_a, out_flip["flow"][:2])
        np.testing.assert_allclose(rewarped_w0, out_flip["w0"], atol=1e-5)
        np.testing.assert_allclose(out_flip["w0"], out_orig["w0"], atol=1e-5)
        np.testing.assert_allclose(out_flip["w1"], out_orig["w1"], atol=1e-5)
        np.testing.assert_allclose(out_flip["mask"], out_orig["mask"], atol=1e-5)

    def test_select_deterministic_crop_coords(self) -> None:
        h, w, cs = 128, 128, 48
        w0 = np.zeros((h, w, 3), dtype=np.float32)
        w1 = np.zeros((h, w, 3), dtype=np.float32)
        # Fokuskan perbedaan |w0 - w1| di kuadran kanan-bawah
        w1[80:, 80:, :] = 1.0

        c1 = cd.select_deterministic_crop_coords(h, w, w0, w1, triplet_id="trip_001", crop_size=cs, seed=42)
        c2 = cd.select_deterministic_crop_coords(h, w, w0, w1, triplet_id="trip_001", crop_size=cs, seed=42)
        self.assertEqual(c1, c2)
        self.assertEqual(len(c1), 2)
        for y0, x0 in c1:
            self.assertGreaterEqual(y0, 0)
            self.assertLessEqual(y0, h - cs)
            self.assertGreaterEqual(x0, 0)
            self.assertLessEqual(x0, w - cs)

        # Pastikan Crop 1 mayoritas jatuh di area aktif (overlap dengan [80:, 80:])
        hits_active = 0
        for s in range(30):
            _, (y1, x1) = cd.select_deterministic_crop_coords(h, w, w0, w1, triplet_id=f"t_{s}", crop_size=cs, seed=42)
            if (y1 + cs) > 80 and (x1 + cs) > 80:
                hits_active += 1
        self.assertEqual(hits_active, 30)

        # Fallback uniform saat diff == 0 semua
        w1_zero = np.zeros_like(w0)
        c_zero = cd.select_deterministic_crop_coords(h, w, w0, w1_zero, triplet_id="trip_zero", crop_size=cs, seed=42)
        self.assertEqual(len(c_zero), 2)

    def test_compute_fp32_supervision_masks_boundaries_and_fail_closed(self) -> None:
        base = np.array([[0.349, 0.350], [0.500, 0.500]], dtype=np.float32)
        # C3: (0,1) base=0.350 -> 0.80*0.350 = 0.280 (pass); (1,0) base=0.500 -> 0.400 (pass); (1,1) 0.401 (fail)
        c3_a = np.array([[0.100, 0.280], [0.400, 0.401]], dtype=np.float32)
        c3_b = np.array([[0.500, 0.500], [0.500, 0.500]], dtype=np.float32)
        # C5: hanya (1,1) yang lolos 0.399
        c5_a = np.array([[0.100, 0.281], [0.401, 0.399]], dtype=np.float32)
        c5_b = np.array([[0.500, 0.500], [0.500, 0.500]], dtype=np.float32)

        masks = cd.compute_fp32_supervision_masks(base, (c3_a, c3_b), (c5_a, c5_b))
        np.testing.assert_array_equal(masks["damaged_mask_u8"], np.array([[0, 1], [1, 1]], dtype=np.uint8))
        np.testing.assert_array_equal(masks["selector_valid_c3_u8"], np.array([[0, 1], [1, 0]], dtype=np.uint8))
        np.testing.assert_array_equal(masks["selector_valid_c5_u8"], np.array([[0, 0], [0, 1]], dtype=np.uint8))

        # Fail-closed pada NaN / Inf
        bad_nan = base.copy()
        bad_nan[0, 0] = np.nan
        with self.assertRaises(ValueError):
            cd.compute_fp32_supervision_masks(bad_nan, (c3_a,), (c5_a,))

        bad_inf = c3_a.copy()
        bad_inf[1, 1] = np.inf
        with self.assertRaises(ValueError):
            cd.compute_fp32_supervision_masks(base, (bad_inf,), (c5_a,))

    def test_extract_cache_isolation_parity_resume_and_fingerprint_mismatch(self) -> None:
        cal_list = sorted(DEV_CAL_SERIES)
        mock_rows: List[Dict[str, str]] = [
            {"triplet_id": "DS_0001", "clip_id": "DS_clip_01", "Series_Group_ID": cal_list[0]},
            {"triplet_id": "DS_0002", "clip_id": "DS_clip_02", "Series_Group_ID": cal_list[0]},
            {"triplet_id": "JK_0001", "clip_id": "JK_clip_01", "Series_Group_ID": cal_list[1]},
        ]

        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / "wf27_mock_cache"
            res1 = cd.extract_and_cache_cal4_crops(
                mock_rows,
                cdir,
                data_root=DEFAULT_DATA_ROOT,
                device="cpu",
                dry_run_mock=True,
                crop_size=48,
                seed=42,
                resume=True,
            )
            self.assertEqual(res1["n_triplets"], 3)
            self.assertEqual(res1["n_crops"], 6)
            self.assertEqual(res1["n_cache_hits"], 0)

            rec0 = res1["records"][0]
            inp_p = cdir / rec0["inputs_relpath"]
            sup_p = cdir / rec0["supervision_relpath"]
            self.assertTrue(inp_p.is_file())
            self.assertTrue(sup_p.is_file())

            with np.load(str(inp_p), allow_pickle=False) as d_in:
                self.assertEqual(set(d_in.files), set(cd.INPUT_NPZ_KEYS))
                for k in cd.INPUT_NPZ_KEYS:
                    self.assertEqual(d_in[k].dtype, np.float16)

            with np.load(str(sup_p), allow_pickle=False) as d_sup:
                self.assertEqual(set(d_sup.files), set(cd.SUPERVISION_NPZ_KEYS))
                for k in cd.SUPERVISION_NPZ_KEYS:
                    if k.endswith("_u8"):
                        self.assertEqual(d_sup[k].dtype, np.uint8)
                    else:
                        self.assertEqual(d_sup[k].dtype, np.float16)

            # Uji paritas FP16 vs FP32 langsung
            parity = cd.verify_cache_fp16_vs_fp32_parity(
                mock_rows,
                cdir,
                data_root=DEFAULT_DATA_ROOT,
                device="cpu",
                dry_run_mock=True,
                max_triplets=3,
            )
            self.assertTrue(parity["passed"], f"Paritas gagal: {parity}")
            self.assertEqual(parity["mask_mismatch_px"], 0)
            self.assertEqual(parity["n_checked_crops"], 6)

            # Uji resume cache hit 100%
            res2 = cd.extract_and_cache_cal4_crops(
                mock_rows,
                cdir,
                data_root=DEFAULT_DATA_ROOT,
                device="cpu",
                dry_run_mock=True,
                crop_size=48,
                seed=42,
                resume=True,
            )
            self.assertEqual(res2["n_cache_hits"], 3)

            # Uji fail-closed saat fingerprint berubah (seed berbeda)
            with self.assertRaises(ValueError):
                cd.extract_and_cache_cal4_crops(
                    mock_rows,
                    cdir,
                    data_root=DEFAULT_DATA_ROOT,
                    device="cpu",
                    dry_run_mock=True,
                    crop_size=48,
                    seed=99,
                    resume=True,
                )

            # Uji isolasi mutlak: hapus berkas supervision -> include_supervision=False tetap sukses
            sup_p.unlink()
            item_no_sup = cd.load_cache_item(cdir, rec0, include_supervision=False)
            self.assertNotIn("supervision", item_no_sup)
            self.assertEqual(set(item_no_sup["inputs"].keys()), set(cd.INPUT_NPZ_KEYS))
            with self.assertRaises(FileNotFoundError):
                cd.load_cache_item(cdir, rec0, include_supervision=True)

            # Uji tolak kebocoran key supervision di dalam berkas inputs/
            with np.load(str(inp_p), allow_pickle=False) as d_in:
                leaked_dict = {k: np.array(d_in[k], copy=True) for k in d_in.files}
            leaked_dict["gt"] = np.zeros((48, 48, 3), dtype=np.float16)
            np.savez(str(inp_p), **leaked_dict)
            with self.assertRaises(ValueError):
                cd.load_cache_item(cdir, rec0, include_supervision=False)

    def test_build_series_balanced_sample_weights(self) -> None:
        records: List[Dict[str, str]] = []
        # Seri A: 1 klip, 4 crop (sengaja tidak rata per klip)
        for i in range(4):
            records.append({"series": "Solo_Leveling_S1", "clip_id": "A_c0", "triplet_id": f"A_t{i}"})
        # Seri B: 4 klip, 2 crop per klip
        for c in range(4):
            for i in range(2):
                records.append({"series": "Frieren", "clip_id": f"B_c{c}", "triplet_id": f"B_t{c}_{i}"})
        # Seri C: 9 klip, 2 crop per klip
        for c in range(9):
            for i in range(2):
                records.append({"series": "Kimetsu_no_Yaiba", "clip_id": f"C_c{c}", "triplet_id": f"C_t{c}_{i}"})

        weights = cd.build_series_balanced_sample_weights(records)
        self.assertEqual(weights.shape, (len(records),))
        self.assertAlmostEqual(float(np.sum(weights)), 1.0, places=12)

        # Rasio sqrt(n_clips): sqrt(1) : sqrt(4) : sqrt(9) = 1 : 2 : 3 -> total 6
        sum_a = float(np.sum([w for r, w in zip(records, weights) if r["series"] == "Solo_Leveling_S1"]))
        sum_b = float(np.sum([w for r, w in zip(records, weights) if r["series"] == "Frieren"]))
        sum_c = float(np.sum([w for r, w in zip(records, weights) if r["series"] == "Kimetsu_no_Yaiba"]))
        self.assertAlmostEqual(sum_a, 1.0 / 6.0, places=12)
        self.assertAlmostEqual(sum_b, 2.0 / 6.0, places=12)
        self.assertAlmostEqual(sum_c, 3.0 / 6.0, places=12)

        # Semua klip dalam Seri B punya total bobot yang sama persis
        b_clip_totals = {}
        for r, w in zip(records, weights):
            if r["series"] == "Frieren":
                b_clip_totals[r["clip_id"]] = b_clip_totals.get(r["clip_id"], 0.0) + float(w)
        for tot in b_clip_totals.values():
            self.assertAlmostEqual(tot, (2.0 / 6.0) / 4.0, places=12)

    def test_parity_fail_closed_on_nan_mask_drift_and_incomplete_coverage(self) -> None:
        cal_list = sorted(DEV_CAL_SERIES)
        mock_rows: List[Dict[str, str]] = [
            {"triplet_id": "P_0001", "clip_id": "P_clip_01", "Series_Group_ID": cal_list[0], "idx_A": "10", "idx_B": "12", "idx_C": "14"},
            {"triplet_id": "P_0002", "clip_id": "P_clip_02", "Series_Group_ID": cal_list[1], "idx_A": "20", "idx_B": "22", "idx_C": "24"},
        ]

        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / "wf27_parity_guard"
            res = cd.extract_and_cache_cal4_crops(
                mock_rows,
                cdir,
                data_root=DEFAULT_DATA_ROOT,
                device="cpu",
                dry_run_mock=True,
                crop_size=48,
                seed=42,
                resume=False,
            )
            base_parity = cd.verify_cache_fp16_vs_fp32_parity(
                mock_rows,
                cdir,
                data_root=DEFAULT_DATA_ROOT,
                device="cpu",
                dry_run_mock=True,
                max_triplets=2,
            )
            self.assertTrue(base_parity["passed"])
            self.assertFalse(base_parity["any_nonfinite"])
            self.assertEqual(base_parity["n_checked_crops"], 4)
            self.assertEqual(base_parity["expected_crops"], 4)
            self.assertEqual(base_parity["missing_triplets"], [])
            self.assertEqual(base_parity["incomplete_triplets"], [])
            self.assertLessEqual(base_parity["max_mask_abs_diff"], 2e-3)

            rec0 = res["records"][0]
            inp_p = cdir / rec0["inputs_relpath"]
            with np.load(str(inp_p), allow_pickle=False) as d_in:
                orig_inp = {k: np.array(d_in[k], copy=True) for k in d_in.files}

            # 1) Injeksi NaN pada img_a -> fail-closed
            nan_inp = {k: v.copy() for k, v in orig_inp.items()}
            nan_inp["img_a"][0, 0, 0] = np.float16(np.nan)
            np.savez(str(inp_p), **nan_inp)
            p_nan = cd.verify_cache_fp16_vs_fp32_parity(
                mock_rows, cdir, data_root=DEFAULT_DATA_ROOT, device="cpu", dry_run_mock=True, max_triplets=2
            )
            self.assertFalse(p_nan["passed"])
            self.assertTrue(p_nan["any_nonfinite"])

            # 2) Ubah mask_s10 (0 -> 1 / drift besar) -> fail-closed
            mask_inp = {k: v.copy() for k, v in orig_inp.items()}
            mask_inp["mask_s10"] = np.where(mask_inp["mask_s10"] > np.float16(0.5), np.float16(0.0), np.float16(1.0))
            np.savez(str(inp_p), **mask_inp)
            p_mask = cd.verify_cache_fp16_vs_fp32_parity(
                mock_rows, cdir, data_root=DEFAULT_DATA_ROOT, device="cpu", dry_run_mock=True, max_triplets=2
            )
            self.assertFalse(p_mask["passed"])
            self.assertGreater(p_mask["max_mask_abs_diff"], 0.4)

            # Kembalikan berkas asli untuk uji cakupan tidak lengkap
            np.savez(str(inp_p), **orig_inp)
            idx_p = cdir / "cache_index.json"
            idx_obj = json.loads(idx_p.read_text(encoding="utf-8"))

            # 3) Hapus 1 crop dari triplet pertama -> incomplete_triplets
            idx_incomplete = dict(idx_obj)
            idx_incomplete["records"] = [r for r in idx_obj["records"] if not (r["triplet_id"] == "P_0001" and r["crop_idx"] == 1)]
            idx_p.write_text(json.dumps(idx_incomplete), encoding="utf-8")
            p_inc = cd.verify_cache_fp16_vs_fp32_parity(
                mock_rows, cdir, data_root=DEFAULT_DATA_ROOT, device="cpu", dry_run_mock=True, max_triplets=2
            )
            self.assertFalse(p_inc["passed"])
            self.assertEqual(p_inc["n_checked_crops"], 3)
            self.assertEqual(p_inc["expected_crops"], 4)
            self.assertIn("P_0001", p_inc["incomplete_triplets"])

            # 4) Hapus seluruh crop triplet kedua -> missing_triplets
            idx_missing = dict(idx_obj)
            idx_missing["records"] = [r for r in idx_obj["records"] if r["triplet_id"] != "P_0002"]
            idx_p.write_text(json.dumps(idx_missing), encoding="utf-8")
            p_miss = cd.verify_cache_fp16_vs_fp32_parity(
                mock_rows, cdir, data_root=DEFAULT_DATA_ROOT, device="cpu", dry_run_mock=True, max_triplets=2
            )
            self.assertFalse(p_miss["passed"])
            self.assertIn("P_0002", p_miss["missing_triplets"])

    def test_fingerprint_changes_on_idx_b_and_source_mutation(self) -> None:
        cal_series = sorted(DEV_CAL_SERIES)[0]
        rows_a = [
            {
                "triplet_id": "FP_0001",
                "clip_id": "FP_clip_01",
                "Series_Group_ID": cal_series,
                "idx_A": "10",
                "idx_B": "12",
                "idx_C": "14",
                "rel_B": "train/S/C/a_B.webp",
            }
        ]
        rows_b_idx = [dict(rows_a[0], idx_B="13")]
        rows_b_rel = [dict(rows_a[0], rel_B="train/S/C/other_B.webp")]

        fp_a = cd._build_cache_fingerprint(rows_a, crop_size=48, seed=42, dry_run_mock=True, flownet_sha256="abc")
        fp_idx = cd._build_cache_fingerprint(rows_b_idx, crop_size=48, seed=42, dry_run_mock=True, flownet_sha256="abc")
        fp_rel = cd._build_cache_fingerprint(rows_b_rel, crop_size=48, seed=42, dry_run_mock=True, flownet_sha256="abc")

        self.assertNotEqual(fp_a["manifest_rows_sha256"], fp_idx["manifest_rows_sha256"])
        self.assertNotEqual(fp_a["manifest_rows_sha256"], fp_rel["manifest_rows_sha256"])

    def test_record_full_hw_corrupt_resume_and_incremental_flush(self) -> None:
        cal_list = sorted(DEV_CAL_SERIES)
        mock_rows: List[Dict[str, str]] = [
            {"triplet_id": "FL_0001", "clip_id": "FL_c1", "Series_Group_ID": cal_list[0], "idx_A": "1", "idx_B": "2", "idx_C": "3"},
            {"triplet_id": "FL_0002", "clip_id": "FL_c2", "Series_Group_ID": cal_list[0], "idx_A": "4", "idx_B": "5", "idx_C": "6"},
            {"triplet_id": "FL_0003", "clip_id": "FL_c3", "Series_Group_ID": cal_list[1], "idx_A": "7", "idx_B": "8", "idx_C": "9"},
        ]

        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / "wf27_flush_resume"
            base_models = cd.build_stage_b_extractor_models(data_root=DEFAULT_DATA_ROOT, device="cpu", dry_run_mock=True)

            # Simulasi crash pada triplet ke-3 (setelah 2 triplet pertama di-flush inkremental)
            call_counter = {"n": 0}
            orig_s10 = base_models["rife_s10_fn"]

            def crashing_s10(img_a: np.ndarray, img_c: np.ndarray, timestep: float = 0.5) -> Dict[str, np.ndarray]:
                call_counter["n"] += 1
                # Tiap triplet memanggil rife_s10_fn 2x (normal + hflip) -> panggilan ke-5 adalah triplet ke-3
                if call_counter["n"] >= 5:
                    raise RuntimeError("Simulated mid-extraction interruption")
                return orig_s10(img_a, img_c, timestep)

            crashing_models = dict(base_models, rife_s10_fn=crashing_s10)
            with self.assertRaises(RuntimeError):
                cd.extract_and_cache_cal4_crops(
                    mock_rows,
                    cdir,
                    data_root=DEFAULT_DATA_ROOT,
                    device="cpu",
                    dry_run_mock=True,
                    crop_size=48,
                    seed=42,
                    resume=True,
                    models=crashing_models,
                    flush_every_triplets=1,
                )

            idx_p = cdir / "cache_index.json"
            self.assertTrue(idx_p.is_file(), "Flush inkremental wajib menulis cache_index.json sebelum crash.")
            partial_idx = json.loads(idx_p.read_text(encoding="utf-8"))
            self.assertFalse(partial_idx["complete"])
            self.assertEqual(len(partial_idx["records"]), 4)
            for rec in partial_idx["records"]:
                self.assertIn("full_h", rec)
                self.assertIn("full_w", rec)
                self.assertGreaterEqual(int(rec["full_h"]), 48)
                self.assertGreaterEqual(int(rec["full_w"]), 48)

            # Resume setelah crash -> 2 triplet pertama jadi cache hit, triplet ke-3 diekstrak
            resumed = cd.extract_and_cache_cal4_crops(
                mock_rows,
                cdir,
                data_root=DEFAULT_DATA_ROOT,
                device="cpu",
                dry_run_mock=True,
                crop_size=48,
                seed=42,
                resume=True,
                models=base_models,
                flush_every_triplets=1,
            )
            self.assertTrue(resumed["complete"])
            self.assertEqual(resumed["n_cache_hits"], 2)
            self.assertEqual(resumed["n_crops"], 6)

            # Rusak metadata record triplet pertama (y0 keluar batas) -> wajib ditolak & diekstrak ulang
            corrupt_idx = json.loads(idx_p.read_text(encoding="utf-8"))
            corrupt_idx["records"][0]["y0"] = 99999
            idx_p.write_text(json.dumps(corrupt_idx), encoding="utf-8")

            repaired = cd.extract_and_cache_cal4_crops(
                mock_rows,
                cdir,
                data_root=DEFAULT_DATA_ROOT,
                device="cpu",
                dry_run_mock=True,
                crop_size=48,
                seed=42,
                resume=True,
                models=base_models,
            )
            self.assertEqual(repaired["n_cache_hits"], 2)
            rec0_repaired = repaired["records"][0]
            self.assertGreaterEqual(int(rec0_repaired["y0"]), 0)
            self.assertLessEqual(int(rec0_repaired["y0"]), int(rec0_repaired["full_h"]) - 48)

    def test_resume_rejects_shifted_x0_or_tampered_npz_via_record_sha256(self) -> None:
        cal_list = sorted(DEV_CAL_SERIES)
        mock_rows: List[Dict[str, str]] = [
            {"triplet_id": "R626_0001", "clip_id": "R626_c1", "Series_Group_ID": cal_list[0], "idx_A": "10", "idx_B": "12", "idx_C": "14"},
            {"triplet_id": "R626_0002", "clip_id": "R626_c2", "Series_Group_ID": cal_list[1], "idx_A": "20", "idx_B": "22", "idx_C": "24"},
        ]

        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / "wf27_r626_integrity"
            res = cd.extract_and_cache_cal4_crops(
                mock_rows,
                cdir,
                data_root=DEFAULT_DATA_ROOT,
                device="cpu",
                dry_run_mock=True,
                crop_size=48,
                seed=42,
                resume=False,
            )
            self.assertEqual(res["n_crops"], 4)
            rec0_orig = dict(res["records"][0])
            for sha_key in ("inputs_sha256", "supervision_sha256", "record_sha256"):
                self.assertIn(sha_key, rec0_orig)
                self.assertEqual(len(rec0_orig[sha_key]), 64)

            # Pastikan daftar key .npz tidak berubah sama sekali
            inp_p = cdir / rec0_orig["inputs_relpath"]
            sup_p = cdir / rec0_orig["supervision_relpath"]
            with np.load(str(inp_p), allow_pickle=False) as d_in:
                self.assertEqual(set(d_in.files), set(cd.INPUT_NPZ_KEYS))
            with np.load(str(sup_p), allow_pickle=False) as d_sup:
                self.assertEqual(set(d_sup.files), set(cd.SUPERVISION_NPZ_KEYS))

            idx_p = cdir / "cache_index.json"

            # 1) Geser x0 (+1 atau -1 agar tetap dalam batas) tanpa mengubah .npz -> wajib ditolak & diekstrak ulang
            idx_shifted = json.loads(idx_p.read_text(encoding="utf-8"))
            orig_x0 = int(rec0_orig["x0"])
            max_x0 = int(rec0_orig["full_w"]) - int(rec0_orig["crop_size"])
            shifted_x0 = orig_x0 + 1 if orig_x0 < max_x0 else orig_x0 - 1
            idx_shifted["records"][0]["x0"] = shifted_x0
            idx_p.write_text(json.dumps(idx_shifted), encoding="utf-8")

            res_after_shift = cd.extract_and_cache_cal4_crops(
                mock_rows,
                cdir,
                data_root=DEFAULT_DATA_ROOT,
                device="cpu",
                dry_run_mock=True,
                crop_size=48,
                seed=42,
                resume=True,
            )
            self.assertEqual(res_after_shift["n_cache_hits"], 1)
            self.assertEqual(res_after_shift["records"][0]["x0"], orig_x0)
            self.assertEqual(res_after_shift["records"][0]["record_sha256"], rec0_orig["record_sha256"])

            # 2) Ubah byte .npz di disk tanpa mengubah cache_index.json -> wajib ditolak & diekstrak ulang
            with np.load(str(inp_p), allow_pickle=False) as d_in:
                tampered = {k: np.array(d_in[k], copy=True) for k in d_in.files}
            tampered["img_a"][0, 0, 0] = np.float16(0.999) if float(tampered["img_a"][0, 0, 0]) < 0.5 else np.float16(0.001)
            np.savez(str(inp_p), **tampered)

            res_after_tamper = cd.extract_and_cache_cal4_crops(
                mock_rows,
                cdir,
                data_root=DEFAULT_DATA_ROOT,
                device="cpu",
                dry_run_mock=True,
                crop_size=48,
                seed=42,
                resume=True,
            )
            self.assertEqual(res_after_tamper["n_cache_hits"], 1)
            self.assertEqual(res_after_tamper["records"][0]["inputs_sha256"], rec0_orig["inputs_sha256"])

            # 3) Nilai bool pada koordinat int (y0=True) -> wajib ditolak & diekstrak ulang
            idx_bool = json.loads(idx_p.read_text(encoding="utf-8"))
            idx_bool["records"][0]["y0"] = True
            idx_p.write_text(json.dumps(idx_bool), encoding="utf-8")

            res_after_bool = cd.extract_and_cache_cal4_crops(
                mock_rows,
                cdir,
                data_root=DEFAULT_DATA_ROOT,
                device="cpu",
                dry_run_mock=True,
                crop_size=48,
                seed=42,
                resume=True,
            )
            self.assertEqual(res_after_bool["n_cache_hits"], 1)
            self.assertIs(type(res_after_bool["records"][0]["y0"]), int)

    def test_cuda_determinism_noop_on_cpu_mock_and_lazy_torch_import(self) -> None:
        """Wave 474: CPU/mock is NO-OP with TORCH_LOADED==False and 0 global backend mutation."""
        det_cpu = cd.configure_stage_b_cuda_determinism("cpu", dry_run_mock=False)
        self.assertIs(det_cpu["active"], False)
        self.assertEqual(det_cpu["device_type"], "cpu")
        self.assertIsNone(det_cpu["previous_state"])

        det_mock = cd.configure_stage_b_cuda_determinism("cuda", dry_run_mock=True)
        self.assertIs(det_mock["active"], False)
        self.assertEqual(det_mock["device_type"], "cpu")

        # Subprocess check: importing cache_and_data + calling configure_stage_b_cuda_determinism('cpu') keeps TORCH_LOADED=False
        code = (
            "import sys; "
            "from scripts.stage_b_mhss import cache_and_data as cd; "
            "r = cd.configure_stage_b_cuda_determinism('cpu', dry_run_mock=False); "
            "r2 = cd.configure_stage_b_cuda_determinism('cuda', dry_run_mock=True); "
            "print('TORCH_LOADED=', 'torch' in sys.modules, 'ACT=', r['active'], r2['active'])"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=str(DEFAULT_DATA_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("TORCH_LOADED= False ACT= False False", proc.stdout)

    def test_cuda_determinism_b_prime_sets_restores_and_rejects_readback_mismatch(self) -> None:
        """Wave 474: CUDA B' sets 4 flags, restores cleanly via try/finally, and raises RuntimeError on readback mismatch."""
        from types import SimpleNamespace
        from unittest import mock
        import torch

        orig_det = bool(torch.backends.cudnn.deterministic)
        orig_bench = bool(torch.backends.cudnn.benchmark)
        orig_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
        orig_mm_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
        try:
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = True

            res = cd.configure_stage_b_cuda_determinism("cuda", dry_run_mock=False)
            self.assertIs(res["active"], True)
            self.assertEqual(res["device_type"], "cuda")
            self.assertIs(res["cudnn_deterministic"], True)
            self.assertIs(res["cudnn_benchmark"], False)
            self.assertIs(res["cudnn_allow_tf32"], True)
            self.assertIs(res["cuda_matmul_allow_tf32"], False)
            self.assertEqual(
                res["previous_state"],
                {
                    "cudnn_deterministic": False,
                    "cudnn_benchmark": True,
                    "cudnn_allow_tf32": False,
                    "cuda_matmul_allow_tf32": True,
                },
            )
            # Idempotent second call
            res2 = cd.configure_stage_b_cuda_determinism("cuda", dry_run_mock=False)
            self.assertEqual(
                cd.canonical_cuda_determinism_metadata(res),
                cd.canonical_cuda_determinism_metadata(res2),
            )

            # Readback mismatch MUST raise RuntimeError (fail-closed)
            class _StubbornCudnn:
                benchmark = False
                allow_tf32 = True

                @property
                def deterministic(self) -> bool:
                    return False

                @deterministic.setter
                def deterministic(self, _v: bool) -> None:
                    pass

                @staticmethod
                def version() -> int:
                    return 90000

            fake_torch = SimpleNamespace(
                __version__="2.6.0-fake",
                backends=SimpleNamespace(
                    cudnn=_StubbornCudnn(),
                    cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False)),
                ),
                cuda=SimpleNamespace(is_available=lambda: False),
            )
            with mock.patch.dict(sys.modules, {"torch": fake_torch}):
                with self.assertRaises(RuntimeError):
                    cd.configure_stage_b_cuda_determinism("cuda", dry_run_mock=False)
        finally:
            torch.backends.cudnn.deterministic = orig_det
            torch.backends.cudnn.benchmark = orig_bench
            torch.backends.cudnn.allow_tf32 = orig_cudnn_tf32
            torch.backends.cuda.matmul.allow_tf32 = orig_mm_tf32

    def test_fingerprint_binds_device_type_and_cuda_determinism_and_rejects_resume(self) -> None:
        """Wave 474: fingerprint distinguishes CPU vs CUDA and rejects resuming legacy/mismatched cache_index.json."""
        import torch

        cal_list = sorted(DEV_CAL_SERIES)
        mock_rows: List[Dict[str, str]] = [
            {"triplet_id": "W474_0001", "clip_id": "W474_c1", "Series_Group_ID": cal_list[0], "idx_A": "10", "idx_B": "12", "idx_C": "14"},
        ]

        orig_det = bool(torch.backends.cudnn.deterministic)
        orig_bench = bool(torch.backends.cudnn.benchmark)
        orig_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
        orig_mm_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
        try:
            fp_cpu = cd._build_cache_fingerprint(
                mock_rows, crop_size=48, seed=42, dry_run_mock=False, flownet_sha256="aa" * 32, device="cpu"
            )
            fp_cuda = cd._build_cache_fingerprint(
                mock_rows, crop_size=48, seed=42, dry_run_mock=False, flownet_sha256="aa" * 32, device="cuda"
            )
            self.assertEqual(fp_cpu["device_type"], "cpu")
            self.assertIs(fp_cpu["cuda_determinism"]["active"], False)
            self.assertEqual(fp_cuda["device_type"], "cuda")
            self.assertIs(fp_cuda["cuda_determinism"]["active"], True)
            self.assertNotEqual(fp_cpu, fp_cuda)
        finally:
            torch.backends.cudnn.deterministic = orig_det
            torch.backends.cudnn.benchmark = orig_bench
            torch.backends.cudnn.allow_tf32 = orig_cudnn_tf32
            torch.backends.cuda.matmul.allow_tf32 = orig_mm_tf32

        # Resume MUST reject legacy cache_index.json lacking cuda_determinism/device_type
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / "wf27_w474_resume"
            _ = cd.extract_and_cache_cal4_crops(
                mock_rows,
                cdir,
                data_root=DEFAULT_DATA_ROOT,
                device="cpu",
                dry_run_mock=True,
                crop_size=48,
                seed=42,
                resume=False,
            )
            idx_p = cdir / "cache_index.json"
            legacy = json.loads(idx_p.read_text(encoding="utf-8"))
            legacy["fingerprint"].pop("cuda_determinism", None)
            legacy["fingerprint"].pop("device_type", None)
            idx_p.write_text(json.dumps(legacy), encoding="utf-8")
            with self.assertRaises(ValueError):
                cd.extract_and_cache_cal4_crops(
                    mock_rows,
                    cdir,
                    data_root=DEFAULT_DATA_ROOT,
                    device="cpu",
                    dry_run_mock=True,
                    crop_size=48,
                    seed=42,
                    resume=True,
                )

    def test_wf28_even_crop_origin_alignment_and_odd_dimension_rejection(self) -> None:
        # 1) Tolak img_h, img_w, atau crop_size ganjil (fail-closed ValueError)
        for h, w, cs in [(65, 64, 48), (64, 65, 48), (64, 64, 49), (65, 65, 49)]:
            w0 = np.zeros((h, w, 3), dtype=np.float32)
            w1 = np.ones((h, w, 3), dtype=np.float32)
            with self.assertRaises(ValueError, msg=f"Dimensi ganjil seharusnya ditolak: {(h, w, cs)}"):
                cd.select_deterministic_crop_coords(h, w, w0, w1, triplet_id="odd_case", crop_size=cs, seed=42)

        # 2) Uji batas max == 0, max kecil genap (2, 6), dan non-kelipatan-16 genap (18, 22)
        for h, w, cs in [(48, 48, 48), (50, 54, 48), (66, 70, 48)]:
            w0 = np.zeros((h, w, 3), dtype=np.float32)
            w1 = np.zeros((h, w, 3), dtype=np.float32)
            w1[-4:, -4:, :] = 1.0
            for s in range(25):
                coords = cd.select_deterministic_crop_coords(
                    h, w, w0, w1, triplet_id=f"even_{h}_{w}_{s}", crop_size=cs, seed=42 + s
                )
                self.assertEqual(len(coords), 2)
                for y0, x0 in coords:
                    self.assertEqual(y0 % 2, 0)
                    self.assertEqual(x0 % 2, 0)
                    self.assertGreaterEqual(y0, 0)
                    self.assertLessEqual(y0, h - cs)
                    self.assertGreaterEqual(x0, 0)
                    self.assertLessEqual(x0, w - cs)

            # Fallback uniform saat total_w == 0 juga wajib genap dan dalam batas
            w1_zero = np.zeros((h, w, 3), dtype=np.float32)
            for s in range(25):
                coords_fb = cd.select_deterministic_crop_coords(
                    h, w, w0, w1_zero, triplet_id=f"fb_{h}_{w}_{s}", crop_size=cs, seed=100 + s
                )
                for y0, x0 in coords_fb:
                    self.assertEqual(y0 % 2, 0)
                    self.assertEqual(x0 % 2, 0)
                    self.assertGreaterEqual(y0, 0)
                    self.assertLessEqual(y0, h - cs)
                    self.assertGreaterEqual(x0, 0)
                    self.assertLessEqual(x0, w - cs)

    def test_wf28_cached_record_rejects_odd_origin_and_fingerprint_binds_align(self) -> None:
        cal_series = sorted(DEV_CAL_SERIES)[0]
        mock_rows = [
            {"triplet_id": "W28_0001", "clip_id": "W28_c1", "Series_Group_ID": cal_series, "idx_A": "10", "idx_B": "12", "idx_C": "14"}
        ]
        fp = cd._build_cache_fingerprint(
            mock_rows, crop_size=48, seed=42, dry_run_mock=True, flownet_sha256="dry_run_mock"
        )
        self.assertEqual(fp.get("crop_origin_align"), 2)

        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / "wf28_align_cache"
            res = cd.extract_and_cache_cal4_crops(
                mock_rows,
                cdir,
                data_root=DEFAULT_DATA_ROOT,
                device="cpu",
                dry_run_mock=True,
                crop_size=48,
                seed=42,
                resume=False,
            )
            rec0 = dict(res["records"][0])
            self.assertEqual(rec0["y0"] % 2, 0)
            self.assertEqual(rec0["x0"] % 2, 0)

            fp_sha = cd._compute_fingerprint_sha256(res["fingerprint"])
            self.assertTrue(
                cd._is_valid_cached_record(
                    rec0,
                    cdir,
                    expected_fingerprint_sha256=fp_sha,
                    expected_tid=rec0["triplet_id"],
                    expected_cid=rec0["clip_id"],
                    expected_series=rec0["series"],
                    expected_crop_idx=rec0["crop_idx"],
                    expected_crop_size=rec0["crop_size"],
                )
            )

            # Bahkan jika record_sha256 dihitung ulang untuk y0/x0 ganjil, _is_valid_cached_record WAJIB menolak
            for field in ("y0", "x0"):
                odd_rec = dict(rec0)
                odd_val = int(rec0[field]) + 1 if int(rec0[field]) < (int(rec0["full_h"]) - int(rec0["crop_size"])) else int(rec0[field]) - 1
                odd_rec[field] = odd_val
                odd_rec["record_sha256"] = cd._compute_record_sha256(
                    fp_sha,
                    triplet_id=odd_rec["triplet_id"],
                    clip_id=odd_rec["clip_id"],
                    series=odd_rec["series"],
                    crop_idx=odd_rec["crop_idx"],
                    y0=odd_rec["y0"],
                    x0=odd_rec["x0"],
                    full_h=odd_rec["full_h"],
                    full_w=odd_rec["full_w"],
                    crop_size=odd_rec["crop_size"],
                    inputs_relpath=odd_rec["inputs_relpath"],
                    supervision_relpath=odd_rec["supervision_relpath"],
                    inputs_sha256=odd_rec["inputs_sha256"],
                    supervision_sha256=odd_rec["supervision_sha256"],
                )
                self.assertFalse(
                    cd._is_valid_cached_record(
                        odd_rec,
                        cdir,
                        expected_fingerprint_sha256=fp_sha,
                        expected_tid=odd_rec["triplet_id"],
                        expected_cid=odd_rec["clip_id"],
                        expected_series=odd_rec["series"],
                        expected_crop_idx=odd_rec["crop_idx"],
                        expected_crop_size=odd_rec["crop_size"],
                    ),
                    msg=f"Record dengan {field} ganjil ({odd_val}) wajib ditolak.",
                )

            # Fingerprint lama tanpa crop_origin_align=2 wajib ditolak saat resume=True
            idx_p = cdir / "cache_index.json"
            legacy = json.loads(idx_p.read_text(encoding="utf-8"))
            legacy["fingerprint"].pop("crop_origin_align", None)
            idx_p.write_text(json.dumps(legacy), encoding="utf-8")
            with self.assertRaises(ValueError):
                cd.extract_and_cache_cal4_crops(
                    mock_rows,
                    cdir,
                    data_root=DEFAULT_DATA_ROOT,
                    device="cpu",
                    dry_run_mock=True,
                    crop_size=48,
                    seed=42,
                    resume=True,
                )


if __name__ == "__main__":
    unittest.main()
