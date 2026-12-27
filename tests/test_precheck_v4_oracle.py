"""
tests/test_precheck_v4_oracle.py — Unit test CPU-only untuk Paket 26B (WF #26 Rev 2).
Memverifikasi seluruh kontrak Bagian 2 & Kriteria Uji Bagian 4 CONTRACT_WF26_R2.md:
  - torch_on_import=False & 0 assert produksi (AST).
  - Multi-way oracle: tie-break base_s10, recompute LPIPS penuh pasca-komposit, cache lossless,
    dan fail-closed raw_nonfinite pada 1 piksel NaN/Inf.
  - Paired clip-clustered ratio diff CI95 & non-regression CI95 batas tepat.
  - Seleksi & fallback deterministik cal32 (normal, fallback, tie-break, fail-closed).
  - Mesin putusan Tahap A (seluruh 6 putusan saling eksklusif + larangan uji ulang kedua).
"""

from __future__ import annotations

import ast
import inspect
import math
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.precheck_v4 import oracle_and_stats as O


def _make_clip_records(
    clip_specs: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Bangun record sampel sintetis valid untuk uji agregasi & putusan."""
    out: List[Dict[str, Any]] = []
    for sp in clip_specs:
        nd = int(sp.get("n_damaged", 1000))
        nr = int(sp.get("n_recovered_damaged", 200))
        nfm = int(sp.get("n_flow_miss", 500))
        nimp = int(sp.get("n_improved_fm", 120))
        nwor = int(sp.get("n_worsened_fm", 20))
        nc = int(sp.get("n_clean", 4000))
        dc = float(sp.get("delta_lpips_clean", 0.0))
        rec = {
            "clip_id": str(sp["clip_id"]),
            "n_damaged": nd,
            "n_recovered_damaged": nr,
            "recovery_all_damaged": (nr / nd) if nd > 0 else float("nan"),
            "n_flow_miss": nfm,
            "n_improved_fm": nimp,
            "n_worsened_fm": nwor,
            "net_flow_miss_recovery": ((nimp - nwor) / nfm) if nfm > 0 else float("nan"),
            "n_clean": nc,
            "delta_lpips_clean": dc,
            "delta_lpips_clean_sum": dc * nc,
            "delta_lpips_all": float(sp.get("delta_lpips_all", -0.01)),
            "temporal_edge_err_vs_gt": float(sp.get("temporal_edge_err_vs_gt", 0.02)),
            "line_f1_1px": float(sp.get("line_f1_1px", 0.25)),
            "line_f1_2px": float(sp.get("line_f1_2px", 0.40)),
            "line_thickness_err_px": float(sp.get("line_thickness_err_px", 0.15)),
            "halo_ring_8_32px_lpips": float(sp.get("halo_ring_8_32px_lpips", 0.40)),
            "halo_ring_px_count": int(sp.get("halo_ring_px_count", 500)),
            "halo_available": bool(sp.get("halo_available", True)),
            "has_alpha": bool(sp.get("has_alpha", True)),
            "motion_bucket": str(sp.get("motion_bucket", "large_60_130px")),
            "raw_nonfinite": bool(sp.get("raw_nonfinite", False)),
            "d0_breakdown": sp.get(
                "d0_breakdown",
                {
                    "one_sided_valid_source": {
                        "n_px": 400,
                        "n_damaged": 400,
                        "n_recovered": int(sp.get("os_rec", 80)),
                        "recovery_rate": int(sp.get("os_rec", 80)) / 400.0,
                        "delta_lpips": -0.02,
                    }
                },
            ),
        }
        out.append(rec)
    return out


def _make_summary_stub(
    rec: float,
    ci_lo: float,
    clean: float,
    *,
    non_reg_passed: bool = True,
    non_reg_invalid: bool = False,
    decisive_valid: bool = True,
) -> Dict[str, Any]:
    return {
        "decisive_valid": decisive_valid,
        "recovery_all_damaged": rec,
        "recovery_ci95": {
            "mean": rec,
            "ci95_lo": ci_lo,
            "ci95_hi": rec + 0.04,
            "n_clips": 24,
            "valid": decisive_valid and math.isfinite(ci_lo),
        },
        "delta_lpips_clean": clean,
        "non_regression_vs_base": {
            "passed": non_reg_passed,
            "any_invalid": non_reg_invalid,
        },
    }


class TestPrecheckV4OracleAndStats(unittest.TestCase):
    def test_01_static_invariants_no_torch_on_import_and_zero_prod_assert(self) -> None:
        mod_path = PROJECT_ROOT / "scripts" / "precheck_v4" / "oracle_and_stats.py"
        src = mod_path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        asserts = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        self.assertEqual(len(asserts), 0, f"Ditemukan assert produksi pada {mod_path}")

        cmd = [
            sys.executable,
            "-B",
            "-c",
            (
                "import sys; "
                f"sys.path.insert(0, {str(PROJECT_ROOT)!r}); "
                "import scripts.precheck_v4.oracle_and_stats as o; "
                "print('TORCH_LOADED=' + str('torch' in sys.modules)); "
                "print('C4_ORDER=' + ','.join(o.C4_TIEBREAK_ORDER)); "
                "print('BR_ORDER=' + ','.join(o.BRANCH_B_TIEBREAK_ORDER))"
            ),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        self.assertIn("TORCH_LOADED=False", res.stdout)
        self.assertIn("C4_ORDER=C4a,C4b", res.stdout)
        self.assertIn("BR_ORDER=s05,C4a,C4b", res.stdout)

        self.assertEqual(O.PLAN_DIGEST_LOCKED, "81b0e155e423c74b6545b9b580edfdaf636a510738299f9721a934bb0190054f")
        self.assertEqual(O.ORACLE_DECISION_BLOCK_SIZE, 17)
        self.assertEqual(O.ORACLE_DIAGNOSTIC_BLOCK_SIZE, 65)
        self.assertEqual(O.ORACLE_ROLLBACK_MAX_ROUNDS, 2)
        self.assertEqual(O.DEFAULT_BOOTSTRAP_B, 2000)
        self.assertEqual(O.DEFAULT_SEED, 42)
        self.assertAlmostEqual(O.C4_DIRECT_RECOVERY_MIN, 0.10)
        self.assertAlmostEqual(O.C3_RECOVERY_MIN, 0.15)
        self.assertAlmostEqual(O.C3_CI95_LO_MIN, 0.10)
        self.assertAlmostEqual(O.C3_MINUS_C2_MIN, 0.05)
        self.assertAlmostEqual(O.CLEAN_LPIPS_MAX, 0.001)

        # Larangan keras Rev 3: evaluate_multiway_oracle_proxy tidak boleh menerima clean_mask/damaged_mask
        sig = inspect.signature(O.evaluate_multiway_oracle_proxy)
        self.assertNotIn("clean_mask", sig.parameters)
        self.assertNotIn("damaged_mask", sig.parameters)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "evaluate_multiway_oracle_proxy":
                used_names = {
                    n.id for n in ast.walk(node) if isinstance(n, ast.Name)
                }
                self.assertNotIn("clean_mask", used_names)
                self.assertNotIn("damaged_mask", used_names)

    def test_02_multiway_oracle_tiebreak_recompute_cache_and_pools(self) -> None:
        # Ukuran tidak habis dibagi 17 (40x55) untuk menguji tepi blok
        h, w = 40, 55
        gt = np.full((h, w, 3), 0.50, dtype=np.float32)

        # (a) Uji tie-break: base_s10 & cand1 identik -> base_s10 (indeks 0) WAJIB menang
        base_img = np.full((h, w, 3), 0.40, dtype=np.float32)
        cand1 = base_img.copy()
        calls: List[np.ndarray] = []

        def _counting_lpips(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
            calls.append(pred.copy())
            # Sertakan penalti gradien spasial agar jahitan antar blok terdeteksi!
            l1 = np.mean(np.abs(pred - target), axis=-1)
            gx = np.abs(np.diff(pred[..., 0], axis=1, prepend=pred[:, :1, 0]))
            return (l1 + 2.0 * gx).astype(np.float32)

        pre_maps = {
            "base_s10": np.full((h, w), 0.20, dtype=np.float32),
            "cand1": np.full((h, w), 0.20, dtype=np.float32),
        }
        tie_out = O.evaluate_multiway_oracle_proxy(
            [("base_s10", base_img), ("cand1", cand1)],
            gt,
            block_size=17,
            lpips_spatial_fn=_counting_lpips,
            precomputed_lpips_maps=pre_maps,
        )
        self.assertFalse(tie_out["raw_nonfinite"])
        self.assertFalse(tie_out["recomputed_post_composite"])
        self.assertEqual(len(calls), 0)  # Seragam 1 kandidat -> langsung reuse lmap_0
        self.assertTrue(np.all(tie_out["choice_map"] == 0))
        self.assertAlmostEqual(tie_out["selected_fraction_by_candidate"]["base_s10"], 1.0)
        self.assertAlmostEqual(tie_out["selected_fraction_by_candidate"]["cand1"], 0.0)

        # (b) Uji campuran >=2 kandidat: WAJIB memanggil recompute LPIPS pada citra komposit penuh!
        cand_better_right = np.full((h, w, 3), 0.48, dtype=np.float32)
        lm_base = np.full((h, w), 0.10, dtype=np.float32)
        lm_base[:, 17:] = 0.60  # kanan buruk di base
        lm_cand = np.full((h, w), 0.60, dtype=np.float32)
        lm_cand[:, 17:] = 0.05  # kanan jauh lebih baik di cand
        cache: Dict[bytes, np.ndarray] = {}

        mix_out = O.evaluate_multiway_oracle_proxy(
            [("base_s10", base_img), ("W0_s05", cand_better_right)],
            gt,
            block_size=17,
            lpips_spatial_fn=_counting_lpips,
            precomputed_lpips_maps={"base_s10": lm_base, "W0_s05": lm_cand},
            composite_lpips_cache=cache,
        )
        self.assertFalse(mix_out["raw_nonfinite"])
        self.assertTrue(mix_out["recomputed_post_composite"])
        self.assertEqual(len(calls), 1)  # Tepat 1 pemanggilan recompute pada komposit penuh
        self.assertTrue(np.array_equal(calls[0], mix_out["pred"]))
        # Pada batas x=17 terjadi lompatan 0.40 -> 0.48 sehingga penalti gx=2*0.08=0.16 muncul di komposit!
        seam_val = float(mix_out["lpips_map"][0, 17])
        interior_val = float(mix_out["lpips_map"][0, 25])
        self.assertGreater(seam_val, interior_val + 0.10)

        # (c) Panggilan kedua dengan cache yang sama -> cache hit (0 pemanggilan ekstra), hasil identik
        mix_out2 = O.evaluate_multiway_oracle_proxy(
            [("base_s10", base_img), ("W0_s05", cand_better_right)],
            gt,
            block_size=17,
            lpips_spatial_fn=_counting_lpips,
            precomputed_lpips_maps={"base_s10": lm_base, "W0_s05": lm_cand},
            composite_lpips_cache=cache,
        )
        self.assertEqual(len(calls), 1)
        self.assertTrue(mix_out2["recomputed_post_composite"])
        np.testing.assert_array_equal(mix_out["lpips_map"], mix_out2["lpips_map"])

        # (d) build_standard_oracle_pools: 6 pool standar dengan kardinalitas tepat
        dummy = np.zeros((16, 16, 3), dtype=np.float32)
        sample_out = {
            "branches": {
                br: {"pred": dummy, "w0": dummy, "w1": dummy}
                for br in ("s10", "s05", "C4a", "C4b", "s10_hflip")
            }
        }
        pools = O.build_standard_oracle_pools(sample_out)
        self.assertEqual(set(pools.keys()), {"C2", "C3_s05", "C3_C4a", "C3_C4b", "C5", "C1"})
        self.assertEqual(len(pools["C2"]), 3)
        self.assertEqual(len(pools["C3_s05"]), 5)
        self.assertEqual(len(pools["C3_C4a"]), 5)
        self.assertEqual(len(pools["C3_C4b"]), 5)
        self.assertEqual(len(pools["C5"]), 5)
        self.assertEqual(len(pools["C1"]), 2)
        for p_name, plist in pools.items():
            self.assertEqual(plist[0][0], "base_s10", f"Pool {p_name} tidak berawal dari base_s10")

    def test_03_multiway_oracle_raw_nonfinite_fail_closed(self) -> None:
        h, w = 34, 34
        gt = np.full((h, w, 3), 0.5, dtype=np.float32)
        base = np.full((h, w, 3), 0.4, dtype=np.float32)
        cand = np.full((h, w, 3), 0.45, dtype=np.float32)

        # 1) 1 piksel NaN di kandidat -> raw_nonfinite=True (tidak boleh diam-diam memilih base_s10)
        cand_nan = cand.copy()
        cand_nan[3, 4, 1] = np.nan
        out1 = O.evaluate_multiway_oracle_proxy([("base_s10", base), ("W0_s05", cand_nan)], gt)
        self.assertTrue(out1["raw_nonfinite"])
        self.assertTrue(np.all(np.isnan(out1["lpips_map"])))

        # 2) 1 piksel Inf di gt -> raw_nonfinite=True
        gt_inf = gt.copy()
        gt_inf[0, 0, 0] = np.inf
        out2 = O.evaluate_multiway_oracle_proxy([("base_s10", base), ("W0_s05", cand)], gt_inf)
        self.assertTrue(out2["raw_nonfinite"])

        # 3) 1 piksel NaN di precomputed_lpips_maps kandidat -> raw_nonfinite=True
        bad_lm = np.full((h, w), 0.1, dtype=np.float32)
        bad_lm[10, 10] = np.nan
        out3 = O.evaluate_multiway_oracle_proxy(
            [("base_s10", base), ("W0_s05", cand)],
            gt,
            precomputed_lpips_maps={"base_s10": np.full((h, w), 0.2, dtype=np.float32), "W0_s05": bad_lm},
        )
        self.assertTrue(out3["raw_nonfinite"])

        # 4) Pasca-komposit mengembalikan NaN -> raw_nonfinite=True
        lm_base = np.full((h, w), 0.1, dtype=np.float32)
        lm_base[:, 17:] = 0.5
        lm_cand = np.full((h, w), 0.5, dtype=np.float32)
        lm_cand[:, 17:] = 0.05

        def _nan_lpips(p: np.ndarray, g: np.ndarray) -> np.ndarray:
            arr = np.zeros((p.shape[0], p.shape[1]), dtype=np.float32)
            arr[0, 0] = np.nan
            return arr

        out4 = O.evaluate_multiway_oracle_proxy(
            [("base_s10", base), ("W0_s05", cand)],
            gt,
            lpips_spatial_fn=_nan_lpips,
            precomputed_lpips_maps={"base_s10": lm_base, "W0_s05": lm_cand},
        )
        self.assertTrue(out4["raw_nonfinite"])

    def test_04_paired_ratio_diff_ci95_shared_bootstrap_and_fail_closed(self) -> None:
        recs_b = [
            {"clip_id": "c1", "num": 10, "den": 100},
            {"clip_id": "c2", "num": 20, "den": 100},
            {"clip_id": "c3", "num": 30, "den": 100},
            {"clip_id": "c4", "num": 40, "den": 100},
            {"clip_id": "c0_empty", "num": 0, "den": 0},
        ]
        # Identik -> selisih berpasangan WAJIB tepat 0.0 dengan CI [0.0, 0.0] (membuktikan indeks bootstrap bersama)
        same_ci = O.compute_paired_clip_ratio_diff_ci95(recs_b, recs_b, "num", "den", n_bootstrap=500, seed=42)
        self.assertTrue(same_ci["valid"])
        self.assertEqual(same_ci["n_clips"], 4)  # c0_empty dibuang sebelum resampling
        self.assertEqual(same_ci["mean"], 0.0)
        self.assertEqual(same_ci["ci95_lo"], 0.0)
        self.assertEqual(same_ci["ci95_hi"], 0.0)

        # A konsisten +10 poin di atas B pada setiap klip -> CI95_lo == +0.10 > 0
        recs_a = [
            {"clip_id": r["clip_id"], "num": r["num"] + (10 if r["den"] > 0 else 0), "den": r["den"]}
            for r in recs_b
        ]
        diff_ci = O.compute_paired_clip_ratio_diff_ci95(recs_a, recs_b, "num", "den", n_bootstrap=500, seed=42)
        self.assertTrue(diff_ci["valid"])
        self.assertAlmostEqual(diff_ci["mean"], 0.10, places=8)
        self.assertAlmostEqual(diff_ci["ci95_lo"], 0.10, places=8)
        self.assertAlmostEqual(diff_ci["point_a"], 0.35, places=8)
        self.assertAlmostEqual(diff_ci["point_b"], 0.25, places=8)

        # Fail-closed: set clip_id beda, penyebut beda, NaN pada den>0, atau semua den=0
        self.assertFalse(O.compute_paired_clip_ratio_diff_ci95(recs_a[:-1], recs_b, "num", "den", n_bootstrap=100)["valid"])
        recs_bad_den = [dict(r) for r in recs_b]
        recs_bad_den[0]["den"] = 105
        self.assertFalse(O.compute_paired_clip_ratio_diff_ci95(recs_a, recs_bad_den, "num", "den", n_bootstrap=100)["valid"])
        recs_nan = [dict(r) for r in recs_a]
        recs_nan[1]["num"] = float("nan")
        self.assertFalse(O.compute_paired_clip_ratio_diff_ci95(recs_nan, recs_b, "num", "den", n_bootstrap=100)["valid"])
        recs_raw_bad = [dict(r) for r in recs_a]
        recs_raw_bad[0]["raw_nonfinite"] = True
        self.assertFalse(O.compute_paired_clip_ratio_diff_ci95(recs_raw_bad, recs_b, "num", "den", n_bootstrap=100)["valid"])
        all_zero = [{"clip_id": "c1", "num": 0, "den": 0}]
        self.assertFalse(O.compute_paired_clip_ratio_diff_ci95(all_zero, all_zero, "num", "den", n_bootstrap=100)["valid"])

    def test_05_non_regression_vs_base_exact_boundaries(self) -> None:
        base = _make_clip_records(
            [{"clip_id": f"c{i}", "line_f1_1px": 0.25, "temporal_edge_err_vs_gt": 0.020} for i in range(6)]
        )
        # 1) Identik -> lolos
        nr_same = O.evaluate_non_regression_vs_base(base, base, n_bootstrap=400, seed=42)
        self.assertTrue(nr_same["passed"])
        self.assertFalse(nr_same["any_invalid"])

        # 2) Line F1 turun signifikan pada semua klip (ci95_hi < 0) -> gagal
        worse_line = _make_clip_records(
            [{"clip_id": f"c{i}", "line_f1_1px": 0.20, "temporal_edge_err_vs_gt": 0.020} for i in range(6)]
        )
        nr_line = O.evaluate_non_regression_vs_base(worse_line, base, n_bootstrap=400, seed=42)
        self.assertFalse(nr_line["line_f1_non_regressed"])
        self.assertTrue(nr_line["temp_edge_non_regressed"])
        self.assertFalse(nr_line["passed"])
        self.assertFalse(nr_line["any_invalid"])

        # 3) Temporal edge memburuk signifikan (ci95_lo > 0) -> gagal
        worse_edge = _make_clip_records(
            [{"clip_id": f"c{i}", "line_f1_1px": 0.25, "temporal_edge_err_vs_gt": 0.030} for i in range(6)]
        )
        nr_edge = O.evaluate_non_regression_vs_base(worse_edge, base, n_bootstrap=400, seed=42)
        self.assertTrue(nr_edge["line_f1_non_regressed"])
        self.assertFalse(nr_edge["temp_edge_non_regressed"])
        self.assertFalse(nr_edge["passed"])

        # 4) Selisih bervariasi melintasi 0 -> tidak signifikan regresi -> lolos
        mixed = _make_clip_records(
            [
                {"clip_id": f"c{i}", "line_f1_1px": 0.25 + (0.02 if i % 2 == 0 else -0.02), "temporal_edge_err_vs_gt": 0.020 + (0.002 if i % 2 == 0 else -0.002)}
                for i in range(6)
            ]
        )
        nr_mix = O.evaluate_non_regression_vs_base(mixed, base, n_bootstrap=400, seed=42)
        self.assertTrue(nr_mix["passed"])

        # 5) NaN atau mismatch clip_id -> any_invalid=True & passed=False
        nan_cand = [dict(r) for r in base]
        nan_cand[0]["line_f1_1px"] = float("nan")
        nr_nan = O.evaluate_non_regression_vs_base(nan_cand, base, n_bootstrap=200, seed=42)
        self.assertTrue(nr_nan["any_invalid"])
        self.assertFalse(nr_nan["passed"])

        nr_mis = O.evaluate_non_regression_vs_base(base[:-1], base, n_bootstrap=200, seed=42)
        self.assertTrue(nr_mis["any_invalid"])
        self.assertFalse(nr_mis["passed"])

    def test_06_aggregate_variant_metrics_v4_halo_and_nonfinite(self) -> None:
        base_recs = _make_clip_records(
            [{"clip_id": f"c{i}", "n_recovered_damaged": 0, "delta_lpips_clean": 0.0} for i in range(4)]
        )
        cand_recs = _make_clip_records(
            [
                {"clip_id": "c0", "n_damaged": 1000, "n_recovered_damaged": 200, "n_clean": 4000, "delta_lpips_clean": -0.001, "halo_available": True, "halo_ring_8_32px_lpips": 0.30, "motion_bucket": "med_20_60px"},
                {"clip_id": "c1", "n_damaged": 1000, "n_recovered_damaged": 300, "n_clean": 4000, "delta_lpips_clean": 0.000, "halo_available": True, "halo_ring_8_32px_lpips": 0.40, "motion_bucket": "large_60_130px"},
                {"clip_id": "c2", "n_damaged": 1000, "n_recovered_damaged": 250, "n_clean": 4000, "delta_lpips_clean": 0.0005, "halo_available": False, "has_alpha": False, "halo_ring_8_32px_lpips": float("nan"), "motion_bucket": "large_60_130px"},
                {"clip_id": "c3", "n_damaged": 1000, "n_recovered_damaged": 250, "n_clean": 4000, "delta_lpips_clean": 0.0005, "halo_available": False, "has_alpha": False, "halo_ring_8_32px_lpips": float("nan"), "motion_bucket": "extreme_>=130px"},
            ]
        )
        agg = O.aggregate_variant_metrics_v4(cand_recs, base_records=base_recs, n_bootstrap=400, seed=42)
        self.assertTrue(agg["decisive_valid"])
        self.assertAlmostEqual(agg["recovery_all_damaged"], 0.25, places=6)
        self.assertAlmostEqual(agg["delta_lpips_clean"], 0.0, places=6)
        self.assertEqual(agg["n_halo_valid"], 2)
        self.assertAlmostEqual(agg["halo_ring_8_32px_lpips"], 0.35, places=6)
        self.assertAlmostEqual(agg["motion_bin_recovery"]["large_60_130px"]["recovery_rate"], 0.275, places=6)

        # raw_nonfinite=True di 1 record -> decisive_valid WAJIB False
        cand_bad = [dict(r) for r in cand_recs]
        cand_bad[2]["raw_nonfinite"] = True
        agg_bad = O.aggregate_variant_metrics_v4(cand_bad, base_records=base_recs, n_bootstrap=200, seed=42)
        self.assertTrue(agg_bad["any_raw_nonfinite"])
        self.assertFalse(agg_bad["decisive_valid"])

    def test_07_select_and_freeze_on_cal32_normal_fallback_tiebreak_and_fail_closed(self) -> None:
        # 1) Normal: kedua jalur punya kandidat aman -> pilih recovery tertinggi
        cal_normal = {
            "C4a": _make_summary_stub(0.08, 0.04, 0.0005, non_reg_passed=True),
            "C4b": _make_summary_stub(0.12, 0.08, 0.0008, non_reg_passed=True),
            "C3_s05_b17": _make_summary_stub(0.18, 0.13, 0.0002),
            "C3_C4a_b17": _make_summary_stub(0.22, 0.17, 0.0004),
            "C3_C4b_b17": _make_summary_stub(0.25, 0.20, 0.0030),  # tidak aman (>0.001)
        }
        sel1 = O.select_and_freeze_on_cal32(cal_normal)
        self.assertTrue(sel1["valid"])
        self.assertEqual(sel1["frozen_c4_variant"], "C4b")
        self.assertFalse(sel1["c4_is_fallback"])
        self.assertEqual(sel1["frozen_branch_b"], "C4a")
        self.assertEqual(sel1["frozen_c3_key"], "C3_C4a_b17")
        self.assertFalse(sel1["c3_is_fallback"])

        # 2) Fallback deterministik saat semua gagal syarat aman -> pilih delta_clean terkecil
        cal_fb = {
            "C4a": _make_summary_stub(0.14, 0.09, 0.0040, non_reg_passed=True),
            "C4b": _make_summary_stub(0.11, 0.07, 0.0020, non_reg_passed=False),
            "C3_s05_b17": _make_summary_stub(0.20, 0.15, 0.0050),
            "C3_C4a_b17": _make_summary_stub(0.19, 0.14, 0.0030),
            "C3_C4b_b17": _make_summary_stub(0.21, 0.16, 0.0030),  # seri clean 0.003 -> recovery lebih tinggi menang!
        }
        sel2 = O.select_and_freeze_on_cal32(cal_fb)
        self.assertTrue(sel2["valid"])
        self.assertTrue(sel2["c4_is_fallback"])
        self.assertEqual(sel2["frozen_c4_variant"], "C4b")
        self.assertTrue(sel2["c3_is_fallback"])
        self.assertEqual(sel2["frozen_branch_b"], "C4b")

        # 3) Tie-break deterministik penuh -> C4a & s05
        cal_tie = {
            "C4a": _make_summary_stub(0.10, 0.05, 0.0005, non_reg_passed=True),
            "C4b": _make_summary_stub(0.10, 0.05, 0.0005, non_reg_passed=True),
            "C3_s05_b17": _make_summary_stub(0.18, 0.12, 0.0005),
            "C3_C4a_b17": _make_summary_stub(0.18, 0.12, 0.0005),
            "C3_C4b_b17": _make_summary_stub(0.18, 0.12, 0.0005),
        }
        sel3 = O.select_and_freeze_on_cal32(cal_tie)
        self.assertEqual(sel3["frozen_c4_variant"], "C4a")
        self.assertEqual(sel3["frozen_branch_b"], "s05")

        # 4) Fail-closed bila 1 kandidat penentu NaN atau decisive_valid=False
        cal_nan = dict(cal_normal)
        cal_nan["C3_s05_b17"] = _make_summary_stub(float("nan"), float("nan"), 0.0, decisive_valid=False)
        sel_bad = O.select_and_freeze_on_cal32(cal_nan)
        self.assertFalse(sel_bad["valid"])
        self.assertGreater(len(sel_bad["invalid_reasons"]), 0)

    def test_08_evaluate_stage_a_decision_all_exclusive_branches(self) -> None:
        cal_sel = {
            "valid": True,
            "invalid_reasons": [],
            "frozen_c4_variant": "C4a",
            "frozen_branch_b": "s05",
            "frozen_c3_key": "C3_s05_b17",
        }

        def _make_records_set(c3_num: int, c2_num: int, c5_num: int) -> Dict[str, List[Dict[str, Any]]]:
            return {
                "C3_s05_b17": [{"clip_id": f"c{i}", "n_recovered_damaged": c3_num, "n_damaged": 1000} for i in range(8)],
                "C2_b17": [{"clip_id": f"c{i}", "n_recovered_damaged": c2_num, "n_damaged": 1000} for i in range(8)],
                "C5_b17": [{"clip_id": f"c{i}", "n_recovered_damaged": c5_num, "n_damaged": 1000} for i in range(8)],
            }

        def _base_summaries(
            *,
            c4_rec: float = 0.05,
            c4_clean: float = 0.005,
            c4_nr: bool = True,
            c3_rec: float = 0.20,
            c3_lo: float = 0.14,
            c3_clean: float = 0.0005,
            c3_nr: bool = True,
        ) -> Dict[str, Dict[str, Any]]:
            return {
                "C4a": _make_summary_stub(c4_rec, c4_rec - 0.02, c4_clean, non_reg_passed=c4_nr),
                "C3_s05_b17": _make_summary_stub(c3_rec, c3_lo, c3_clean, non_reg_passed=c3_nr),
                "C2_b17": _make_summary_stub(0.10, 0.07, 0.0002),
                "C5_b17": _make_summary_stub(0.14, 0.10, 0.0002),
                "D_onesided": {
                    "recovery_all_damaged": 0.18,
                    "d0_breakdown": {"one_sided_valid_source": {"recovery_rate": 0.50, "n_damaged": 5000}},
                },
            }

        # 1) PASS_C4_DIRECT (prioritas 1 menang bahkan ketika C3 juga lolos 6/6)
        d1 = O.evaluate_stage_a_decision(
            g1_calibration_passed=True,
            cal32_selection=cal_sel,
            eval_variant_summaries=_base_summaries(c4_rec=0.12, c4_clean=0.0005, c4_nr=True),
            eval_variant_records=_make_records_set(200, 100, 140),
            n_bootstrap=300,
        )
        self.assertEqual(d1["verdict"], "PASS_C4_DIRECT")

        # 2) PASS_C3_TO_STAGE_B (C4 gagal, C3 lolos 6/6)
        d2 = O.evaluate_stage_a_decision(
            g1_calibration_passed=True,
            cal32_selection=cal_sel,
            eval_variant_summaries=_base_summaries(),
            eval_variant_records=_make_records_set(200, 100, 140),
            n_bootstrap=300,
        )
        self.assertEqual(d2["verdict"], "PASS_C3_TO_STAGE_B")

        # 3) RETRY_48_ONCE (HANYA gate2_ci_lo gagal; uji batas ketat ci95_lo == 0.10 gagal!)
        d3 = O.evaluate_stage_a_decision(
            g1_calibration_passed=True,
            cal32_selection=cal_sel,
            eval_variant_summaries=_base_summaries(c3_rec=0.16, c3_lo=0.10),
            eval_variant_records=_make_records_set(160, 100, 120),
            n_bootstrap=300,
        )
        self.assertEqual(d3["verdict"], "RETRY_48_ONCE")

        # 4) REDESIGN_HYPOTHESIS_SOURCE (HANYA gate5_vs_c5 gagal: C3 == C5)
        d4 = O.evaluate_stage_a_decision(
            g1_calibration_passed=True,
            cal32_selection=cal_sel,
            eval_variant_summaries=_base_summaries(c3_rec=0.20, c3_lo=0.14),
            eval_variant_records=_make_records_set(200, 100, 200),
            n_bootstrap=300,
        )
        self.assertEqual(d4["verdict"], "REDESIGN_HYPOTHESIS_SOURCE")
        self.assertIn("manfaat khusus skala kasar belum terbukti", d4["reason"])

        # 5) CANCEL_DUAL_SCALE (gagal gabungan gate2 + gate5, atau gagal gate3 clean)
        d5a = O.evaluate_stage_a_decision(
            g1_calibration_passed=True,
            cal32_selection=cal_sel,
            eval_variant_summaries=_base_summaries(c3_rec=0.16, c3_lo=0.09),
            eval_variant_records=_make_records_set(160, 100, 160),
            n_bootstrap=300,
        )
        self.assertEqual(d5a["verdict"], "CANCEL_DUAL_SCALE")
        self.assertTrue(d5a["d_onesided_guidance"]["available"])

        d5b = O.evaluate_stage_a_decision(
            g1_calibration_passed=True,
            cal32_selection=cal_sel,
            eval_variant_summaries=_base_summaries(c3_clean=0.002),
            eval_variant_records=_make_records_set(200, 100, 140),
            n_bootstrap=300,
        )
        self.assertEqual(d5b["verdict"], "CANCEL_DUAL_SCALE")

        # 6) LARANGAN UJI ULANG KEDUA (is_retry48=True):
        #    - hanya gate2 gagal -> WAJIB CANCEL_DUAL_SCALE (bukan RETRY_48_ONCE!)
        #    - semua 6 lolos -> PASS_C3_TO_STAGE_B (C4 tidak boleh memicu PASS_C4_DIRECT di retry48)
        d6_fail = O.evaluate_stage_a_decision(
            g1_calibration_passed=True,
            cal32_selection=cal_sel,
            eval_variant_summaries=_base_summaries(c4_rec=0.25, c4_clean=0.0, c3_rec=0.16, c3_lo=0.095),
            eval_variant_records=_make_records_set(160, 100, 120),
            is_retry48=True,
            n_bootstrap=300,
        )
        self.assertEqual(d6_fail["verdict"], "CANCEL_DUAL_SCALE")

        #    - hanya gate5 gagal saat retry48 -> WAJIB CANCEL_DUAL_SCALE (bukan REDESIGN_HYPOTHESIS_SOURCE!)
        d6_fail_g5 = O.evaluate_stage_a_decision(
            g1_calibration_passed=True,
            cal32_selection=cal_sel,
            eval_variant_summaries=_base_summaries(c3_rec=0.20, c3_lo=0.14),
            eval_variant_records=_make_records_set(200, 100, 200),
            is_retry48=True,
            n_bootstrap=300,
        )
        self.assertEqual(d6_fail_g5["verdict"], "CANCEL_DUAL_SCALE")

        d6_pass = O.evaluate_stage_a_decision(
            g1_calibration_passed=True,
            cal32_selection=cal_sel,
            eval_variant_summaries=_base_summaries(c4_rec=0.25, c4_clean=0.0, c3_rec=0.20, c3_lo=0.14),
            eval_variant_records=_make_records_set(200, 100, 140),
            is_retry48=True,
            n_bootstrap=300,
        )
        self.assertEqual(d6_pass["verdict"], "PASS_C3_TO_STAGE_B")

        # 7) HOLD_UNDEFINED (g1 gagal, cal32 invalid, ci95_lo NaN, atau paired CI invalid)
        d7_g1 = O.evaluate_stage_a_decision(
            g1_calibration_passed=False,
            cal32_selection=cal_sel,
            eval_variant_summaries=_base_summaries(),
            eval_variant_records=_make_records_set(200, 100, 140),
            n_bootstrap=200,
        )
        self.assertEqual(d7_g1["verdict"], "HOLD_UNDEFINED")

        d7_nan = O.evaluate_stage_a_decision(
            g1_calibration_passed=True,
            cal32_selection=cal_sel,
            eval_variant_summaries=_base_summaries(c3_lo=float("nan")),
            eval_variant_records=_make_records_set(200, 100, 140),
            n_bootstrap=200,
        )
        self.assertEqual(d7_nan["verdict"], "HOLD_UNDEFINED")

        bad_recs = _make_records_set(200, 100, 140)
        bad_recs["C5_b17"] = bad_recs["C5_b17"][:-1]  # mismatch clip_id
        d7_pair = O.evaluate_stage_a_decision(
            g1_calibration_passed=True,
            cal32_selection=cal_sel,
            eval_variant_summaries=_base_summaries(),
            eval_variant_records=bad_recs,
            n_bootstrap=200,
        )
        self.assertEqual(d7_pair["verdict"], "HOLD_UNDEFINED")

    def test_09_rollback_simultaneous_two_rounds_early_stop_oneway_and_nan(self) -> None:
        # 3 blok lebar 17 px: B0=[0:17], B1=[17:34], B2=[34:51]
        h, w = 17, 51
        gt = np.full((h, w, 3), 0.50, dtype=np.float32)
        base = np.full((h, w, 3), 0.20, dtype=np.float32)
        cand = np.full((h, w, 3), 0.80, dtype=np.float32)

        # Putaran 0: B0 pilih base (0.10 < 0.50), B1 & B2 pilih cand (0.15 < 0.20)
        lm_base = np.full((h, w), 0.20, dtype=np.float32)
        lm_base[:, :17] = 0.10
        lm_cand = np.full((h, w), 0.15, dtype=np.float32)
        lm_cand[:, :17] = 0.50

        # Simulasi penalti sambungan realistis: setiap batas antar-blok beda nilai (0.20 vs 0.80)
        # menaikkan LPIPS blok di sisi kanan sambungan menjadi 0.45 (> base 0.20).
        # - Putaran 0: [0, 1, 1] -> sambungan di x=17 memburukkan B1 (0.45 > 0.20), B2 tetap baik (0.15 <= 0.20).
        # - Putaran 1: B1 rollback ke 0 -> [0, 0, 1] -> sambungan pindah ke x=34 memburukkan B2 (0.45 > 0.20).
        # - Putaran 2: B2 rollback ke 0 -> [0, 0, 0] -> pakai lmap base asli, konvergen!
        def _seam_lpips(pred: np.ndarray, _target: np.ndarray) -> np.ndarray:
            out = np.full((h, w), 0.15, dtype=np.float32)
            # Di blok yang masih bernilai base (0.20) gunakan nilai base
            is_base = np.abs(pred[..., 0] - 0.20) < 0.05
            out[is_base] = lm_base[is_base]
            # Deteksi sambungan horizontal di batas blok x=17 dan x=34
            gx = np.abs(np.diff(pred[..., 0], axis=1, prepend=pred[:, :1, 0]))
            if float(gx[0, 17]) > 0.1:
                out[:, 17:34] = 0.45
            if float(gx[0, 34]) > 0.1:
                out[:, 34:51] = 0.45
            return out

        res = O.evaluate_multiway_oracle_proxy(
            [("base_s10", base), ("W0_s05", cand)],
            gt,
            block_size=17,
            lpips_spatial_fn=_seam_lpips,
            precomputed_lpips_maps={"base_s10": lm_base, "W0_s05": lm_cand},
            max_rollback_rounds=2,
            return_pass_diagnostics=True,
        )
        self.assertFalse(res["raw_nonfinite"])
        self.assertEqual(res["rollback_rounds_max"], 2)
        self.assertEqual(res["rollback_rounds_executed"], 2)
        self.assertEqual(res["n_initial_nonbase_blocks"], 2)
        self.assertEqual(res["n_reverted_blocks"], 2)
        self.assertAlmostEqual(res["rollback_rate_of_nonbase"], 1.0, places=8)
        self.assertAlmostEqual(res["rollback_rate_of_all_blocks"], 2.0 / 3.0, places=8)
        self.assertTrue(np.all(res["choice_map"] == 0))
        self.assertIn("pass_diagnostics", res)
        self.assertEqual(res["pass_diagnostics"]["pass0"]["n_reverted"], 0)
        self.assertEqual(res["pass_diagnostics"]["pass1"]["n_reverted"], 1)
        self.assertAlmostEqual(res["pass_diagnostics"]["pass1"]["rollback_rate_of_nonbase"], 0.5, places=8)
        # Di pass1 hanya B1 yang balik, B2 masih cand (0.80)
        self.assertAlmostEqual(float(res["pass_diagnostics"]["pass1"]["pred"][0, 20, 0]), 0.20, places=5)
        self.assertAlmostEqual(float(res["pass_diagnostics"]["pass1"]["pred"][0, 40, 0]), 0.80, places=5)

        # (b) Uji simetri serentak (tidak bergantung urutan pemindaian): balik kiri-kanan -> jumlah & posisi cermin identik
        def _sym_seam_lpips(pred: np.ndarray, _target: np.ndarray) -> np.ndarray:
            out = np.full((h, w), 0.15, dtype=np.float32)
            is_base = np.abs(pred[..., 0] - 0.20) < 0.05
            out[is_base] = lm_base[:, ::-1][is_base]
            # Deteksi sambungan simetris di kedua sisi batas
            diff_r = np.abs(pred[:, 1:, 0] - pred[:, :-1, 0])
            if float(diff_r[0, 16]) > 0.1:
                out[:, :17] = np.where(is_base[:, :17], out[:, :17], 0.45)
                out[:, 17:34] = np.where(is_base[:, 17:34], out[:, 17:34], 0.45)
            if float(diff_r[0, 33]) > 0.1:
                out[:, 17:34] = np.where(is_base[:, 17:34], out[:, 17:34], 0.45)
                out[:, 34:51] = np.where(is_base[:, 34:51], out[:, 34:51], 0.45)
            return out

        res_flip = O.evaluate_multiway_oracle_proxy(
            [("base_s10", base), ("W0_s05", cand)],
            gt,
            block_size=17,
            lpips_spatial_fn=_sym_seam_lpips,
            precomputed_lpips_maps={"base_s10": lm_base[:, ::-1], "W0_s05": lm_cand[:, ::-1]},
            max_rollback_rounds=2,
        )
        self.assertEqual(res_flip["rollback_rounds_executed"], 2)
        self.assertEqual(res_flip["n_reverted_blocks"], 2)
        np.testing.assert_array_equal(res_flip["choice_map"], np.zeros((h, w), dtype=np.uint8))

        # (c) Early stop: bila putaran 0 sudah lebih baik dari base di semua blok non-base -> 0 putaran rollback
        def _always_good_lpips(pred: np.ndarray, _target: np.ndarray) -> np.ndarray:
            return np.full((h, w), 0.12, dtype=np.float32)

        res_early = O.evaluate_multiway_oracle_proxy(
            [("base_s10", base), ("W0_s05", cand)],
            gt,
            block_size=17,
            lpips_spatial_fn=_always_good_lpips,
            precomputed_lpips_maps={"base_s10": lm_base, "W0_s05": lm_cand},
            max_rollback_rounds=2,
            return_pass_diagnostics=True,
        )
        self.assertEqual(res_early["rollback_rounds_executed"], 0)
        self.assertEqual(res_early["n_initial_nonbase_blocks"], 2)
        self.assertEqual(res_early["n_reverted_blocks"], 0)
        self.assertAlmostEqual(res_early["rollback_rate_of_nonbase"], 0.0)
        np.testing.assert_array_equal(
            res_early["pass_diagnostics"]["pass0"]["pred"],
            res_early["pass_diagnostics"]["pass1"]["pred"],
        )

        # (d) NaN pasca-komposit muncul di putaran rollback 1 -> WAJIB raw_nonfinite=True
        call_counter = {"n": 0}

        def _nan_on_round1(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
            call_counter["n"] += 1
            if call_counter["n"] == 1:
                return _seam_lpips(pred, target)
            bad = np.full((h, w), 0.15, dtype=np.float32)
            bad[0, 0] = np.nan
            return bad

        res_nan_r1 = O.evaluate_multiway_oracle_proxy(
            [("base_s10", base), ("W0_s05", cand)],
            gt,
            block_size=17,
            lpips_spatial_fn=_nan_on_round1,
            precomputed_lpips_maps={"base_s10": lm_base, "W0_s05": lm_cand},
            max_rollback_rounds=2,
        )
        self.assertTrue(res_nan_r1["raw_nonfinite"])
        self.assertTrue(np.all(np.isnan(res_nan_r1["lpips_map"])))

    def test_10_shared_denominator_exact_0p05_b1_global_nonfinite_and_diag_agg(self) -> None:
        # 1) Penyebut bersama eksak: 24 klip C3=15/100 vs C2=10/100 -> mean == 0.05 tepat (tanpa galat 0.04999999999999999)
        recs_c3 = [{"clip_id": f"c{i:02d}", "n_recovered_damaged": 15, "n_damaged": 100} for i in range(24)]
        recs_c2 = [{"clip_id": f"c{i:02d}", "n_recovered_damaged": 10, "n_damaged": 100} for i in range(24)]
        recs_c5 = [{"clip_id": f"c{i:02d}", "n_recovered_damaged": 12, "n_damaged": 100} for i in range(24)]
        diff = O.compute_paired_clip_ratio_diff_ci95(recs_c3, recs_c2, "n_recovered_damaged", "n_damaged", n_bootstrap=300)
        self.assertTrue(diff["valid"])
        self.assertEqual(diff["mean"], 0.05)
        self.assertGreaterEqual(diff["mean"], O.C3_MINUS_C2_MIN)
        self.assertEqual(diff["ci95_lo"], 0.05)

        cal_sel = {
            "valid": True,
            "invalid_reasons": [],
            "frozen_c4_variant": "C4a",
            "frozen_branch_b": "s05",
            "frozen_c3_key": "C3_s05_b17",
        }
        summaries = {
            "C4a": _make_summary_stub(0.06, 0.03, 0.0002),
            "C3_s05_b17": _make_summary_stub(0.15, 0.11, 0.0005),
            "C2_b17": _make_summary_stub(0.10, 0.07, 0.0002),
            "C5_b17": _make_summary_stub(0.12, 0.09, 0.0002),
            "D_onesided": {
                "recovery_all_damaged": 0.18,
                "d0_breakdown": {"one_sided_valid_source": {"recovery_rate": 0.50, "n_damaged": 5000}},
            },
        }
        dec_exact = O.evaluate_stage_a_decision(
            g1_calibration_passed=True,
            cal32_selection=cal_sel,
            eval_variant_summaries=summaries,
            eval_variant_records={"C3_s05_b17": recs_c3, "C2_b17": recs_c2, "C5_b17": recs_c5},
            n_bootstrap=300,
        )
        self.assertTrue(dec_exact["priority2_c3_gates"]["gate4_vs_c2"])
        self.assertEqual(dec_exact["verdict"], "PASS_C3_TO_STAGE_B")
        self.assertTrue(dec_exact["d_onesided_guidance"]["non_binding_diagnostic_only"])
        self.assertIn("non-mengikat", dec_exact["d_onesided_guidance"]["recommendation"])

        # 2) Penutupan B1: walau C4a memenuhi syarat PASS_C4_DIRECT, raw_nonfinite global/varian mana pun WAJIB HOLD_UNDEFINED
        summaries_c4_pass = dict(summaries)
        summaries_c4_pass["C4a"] = _make_summary_stub(0.14, 0.10, 0.0002, non_reg_passed=True)
        # Kontrol: tanpa nonfinite -> PASS_C4_DIRECT
        dec_ok = O.evaluate_stage_a_decision(
            g1_calibration_passed=True,
            cal32_selection=cal_sel,
            eval_variant_summaries=summaries_c4_pass,
            eval_variant_records={"C3_s05_b17": recs_c3, "C2_b17": recs_c2, "C5_b17": recs_c5},
            n_bootstrap=200,
        )
        self.assertEqual(dec_ok["verdict"], "PASS_C4_DIRECT")

        # 2a) global_any_raw_nonfinite=True (standar & retry48) -> HOLD_UNDEFINED
        for retry_flag in (False, True):
            dec_b1_flag = O.evaluate_stage_a_decision(
                g1_calibration_passed=True,
                cal32_selection=cal_sel,
                eval_variant_summaries=summaries_c4_pass,
                eval_variant_records={"C3_s05_b17": recs_c3, "C2_b17": recs_c2, "C5_b17": recs_c5},
                is_retry48=retry_flag,
                global_any_raw_nonfinite=True,
                n_bootstrap=200,
            )
            self.assertEqual(dec_b1_flag["verdict"], "HOLD_UNDEFINED")
            self.assertIn("global_raw_nonfinite_detected", dec_b1_flag["hold_reasons"])

        # 2b) Varian non-C4 (C5_b17, s05, atau C4b) memiliki any_raw_nonfinite=True -> HOLD_UNDEFINED
        for bad_var in ("C5_b17", "s05", "C4b"):
            s_bad = {k: dict(v) for k, v in summaries_c4_pass.items()}
            s_bad[bad_var] = dict(s_bad.get(bad_var, _make_summary_stub(0.10, 0.06, 0.0)))
            s_bad[bad_var]["any_raw_nonfinite"] = True
            dec_b1_var = O.evaluate_stage_a_decision(
                g1_calibration_passed=True,
                cal32_selection=cal_sel,
                eval_variant_summaries=s_bad,
                eval_variant_records={"C3_s05_b17": recs_c3, "C2_b17": recs_c2, "C5_b17": recs_c5},
                n_bootstrap=200,
            )
            self.assertEqual(dec_b1_var["verdict"], "HOLD_UNDEFINED", f"Gagal HOLD untuk {bad_var}")
            self.assertIn("global_raw_nonfinite_detected", dec_b1_var["hold_reasons"])

        # 3) Agregasi rollback_stats & pass0_diag/pass1_diag tanpa memengaruhi decisive_valid
        base_recs = _make_clip_records([{"clip_id": f"c{i}", "n_recovered_damaged": 0} for i in range(4)])
        rb_recs = _make_clip_records([{"clip_id": f"c{i}", "n_damaged": 1000, "n_recovered_damaged": 200, "n_clean": 4000, "delta_lpips_clean": -0.001} for i in range(4)])
        for idx_r, r in enumerate(rb_recs):
            r["n_blocks"] = 100
            r["n_initial_nonbase_blocks"] = 40
            r["n_reverted_blocks"] = 10
            r["pass0_n_recovered_damaged"] = 220
            r["pass0_delta_lpips_clean_sum"] = 0.020 * 4000
            r["pass1_n_recovered_damaged"] = 210 if idx_r > 0 else float("nan")  # NaN diagnostik tidak boleh merusak decisive_valid!
            r["pass1_delta_lpips_clean_sum"] = 0.001 * 4000
        agg_rb = O.aggregate_variant_metrics_v4(rb_recs, base_records=base_recs, n_bootstrap=200)
        self.assertTrue(agg_rb["decisive_valid"])
        self.assertEqual(agg_rb["rollback_stats"]["total_blocks"], 400)
        self.assertEqual(agg_rb["rollback_stats"]["total_initial_nonbase_blocks"], 160)
        self.assertEqual(agg_rb["rollback_stats"]["total_reverted_blocks"], 40)
        self.assertAlmostEqual(agg_rb["rollback_stats"]["rollback_rate_of_nonbase"], 0.25, places=8)
        self.assertAlmostEqual(agg_rb["rollback_stats"]["rollback_rate_of_all_blocks"], 0.10, places=8)
        self.assertAlmostEqual(agg_rb["pass0_diag"]["recovery_all_damaged"], 0.22, places=8)
        self.assertAlmostEqual(agg_rb["pass0_diag"]["delta_lpips_clean"], 0.020, places=8)
        self.assertTrue(math.isnan(agg_rb["pass1_diag"]["recovery_all_damaged"]))
        self.assertAlmostEqual(agg_rb["pass1_diag"]["delta_lpips_clean"], 0.001, places=8)


if __name__ == "__main__":
    unittest.main()
