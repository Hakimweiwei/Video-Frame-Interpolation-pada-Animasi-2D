"""Unit & DI integration tests for Package 25C (WF #25 Rev 2).

CPU-only, offline, zero edits to frozen files, zero GPU.
"""

from __future__ import annotations

import csv
import gc
import json
import math
import os
import subprocess
import sys
import tempfile
import tracemalloc
import unittest
import weakref
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import precheck_flow_corr_v3 as pfc  # noqa: E402


def _make_cal32_rows() -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for series in pfc.DEV_CAL_SERIES:
        for i in range(8):
            rows.append(
                {
                    "Series_Group_ID": series,
                    "series": series,
                    "dev_split": "cal32",
                    "clip_id": f"{series}_clip_{i:02d}",
                    "triplet_id": f"{series}_trip_{i:02d}",
                    "path": f"04_TRIPLETS/train/{series}/trip_{i:02d}",
                }
            )
    return rows


def _make_hold24_rows() -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for series in pfc.DEV_HOLD_SERIES:
        for i in range(8):
            rows.append(
                {
                    "Series_Group_ID": series,
                    "series": series,
                    "dev_split": "hold24",
                    "clip_id": f"{series}_clip_{i:02d}",
                    "triplet_id": f"{series}_trip_{i:02d}",
                    "path": f"04_TRIPLETS/train/{series}/trip_{i:02d}",
                }
            )
    return rows


class _StubMetricsMod:
    """Deterministic lightweight metrics module for DI testing of 25C."""

    def __init__(self, *, g1_controls_pass: bool = True) -> None:
        self.g1_controls_pass = g1_controls_pass

    @staticmethod
    def compute_spatial_lpips_map(
        pred: np.ndarray,
        gt: np.ndarray,
        lpips_spatial_fn: Any = None,
    ) -> np.ndarray:
        if lpips_spatial_fn is not None:
            return np.asarray(lpips_spatial_fn(pred, gt), dtype=np.float32)
        return np.mean(np.abs(np.asarray(pred, dtype=np.float32) - np.asarray(gt, dtype=np.float32)), axis=2).astype(
            np.float32
        )

    def compute_sample_metrics(
        self,
        pred: np.ndarray,
        base: np.ndarray,
        gt: np.ndarray,
        img_a: np.ndarray,
        img_c: np.ndarray,
        damaged_mask: np.ndarray,
        flow_miss_mask: np.ndarray,
        alpha_mask: np.ndarray,
        *,
        d0_cat_map: Optional[np.ndarray] = None,
        lpips_spatial_fn: Any = None,
        base_lpips_map: Optional[np.ndarray] = None,
        pred_lpips_map: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        b_map = base_lpips_map if base_lpips_map is not None else self.compute_spatial_lpips_map(base, gt, lpips_spatial_fn)
        p_map = pred_lpips_map if pred_lpips_map is not None else self.compute_spatial_lpips_map(pred, gt, lpips_spatial_fn)

        dam = np.asarray(damaged_mask, dtype=bool)
        fm = np.asarray(flow_miss_mask, dtype=bool)
        clean = ~dam

        rel_drop = (b_map - p_map) / np.maximum(b_map, 1e-6)
        rel_inc = (p_map - b_map) / np.maximum(b_map, 1e-6)

        n_dam = int(np.sum(dam))
        n_rec = int(np.sum(dam & (rel_drop >= 0.20)))
        n_fm = int(np.sum(fm))
        n_imp = int(np.sum(fm & (rel_drop >= 0.20)))
        n_wors = int(np.sum(fm & (rel_inc >= 0.20)))
        n_clean = int(np.sum(clean))

        rec_rate = float(n_rec / n_dam) if n_dam > 0 else float("nan")
        nfm_rate = float((n_imp - n_wors) / n_fm) if n_fm > 0 else float("nan")
        d_clean = float(np.mean(p_map[clean] - b_map[clean])) if n_clean > 0 else float("nan")
        lp_p = float(np.mean(p_map))
        lp_b = float(np.mean(b_map))

        return {
            "recovery_all_damaged": rec_rate,
            "n_recovered_damaged": n_rec,
            "n_damaged": n_dam,
            "net_flow_miss_recovery": nfm_rate,
            "n_improved_fm": n_imp,
            "n_worsened_fm": n_wors,
            "n_flow_miss": n_fm,
            "delta_lpips_clean": d_clean,
            "n_clean": n_clean,
            "lpips_all_pred": lp_p,
            "lpips_all_base": lp_b,
            "delta_lpips_all": lp_p - lp_b,
            "temporal_edge_err_vs_gt": float(np.mean(np.abs(pred - gt))),
            "line_art": {
                "line_recall_1px": 1.0,
                "line_precision_1px": 1.0,
                "line_f1_1px": 1.0,
                "line_recall_2px": 1.0,
                "line_precision_2px": 1.0,
                "line_f1_2px": 1.0,
                "line_thickness_err_px": 0.0,
                "gt_line_px_count": 100,
            },
            "halo_ring_8_32px_lpips": lp_p,
            "halo_ring_px_count": 100,
            "d0_breakdown": {
                "straight_near_midpoint_rife_miss": {
                    "n_px": n_fm,
                    "n_damaged": n_fm,
                    "n_recovered": n_imp,
                    "recovery_rate": float(n_imp / max(n_fm, 1)),
                    "delta_lpips": lp_p - lp_b,
                }
            },
        }

    @staticmethod
    def compute_clip_clustered_ci95(
        per_clip_values: Sequence[Tuple[str, float]],
        *,
        n_bootstrap: int = 2000,
        seed: int = 42,
    ) -> Dict[str, Any]:
        if not per_clip_values:
            return {"mean": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan"), "n_clips": 0, "valid": False}
        vals = [float(v) for _, v in per_clip_values]
        if any(not math.isfinite(v) for v in vals):
            return {"mean": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan"), "n_clips": 0, "valid": False}
        arr = np.asarray(vals, dtype=np.float64)
        rng = np.random.default_rng(int(seed))
        idx = rng.integers(0, len(arr), size=(int(n_bootstrap), len(arr)))
        means = arr[idx].mean(axis=1)
        return {
            "mean": float(arr.mean()),
            "ci95_lo": float(np.percentile(means, 2.5)),
            "ci95_hi": float(np.percentile(means, 97.5)),
            "n_clips": len(arr),
            "valid": True,
        }

    def run_g1_calibration_controls(
        self,
        lpips_spatial_fn: Any = None,
        *,
        size_hw: Tuple[int, int] = (64, 64),
        seed: int = 42,
    ) -> Dict[str, Any]:
        return {
            "all_invariants_passed": bool(self.g1_controls_pass),
            "controls": {"gt_exact": {"passed": True}},
            "thresholds": {"temporal_edge_err_vs_gt_max": 0.05},
        }


def _make_stub_arm_output(row: Mapping[str, Any], *, scenario: str = "case_b") -> Dict[str, Any]:
    """Build deterministic 34x34 synthetic sample (4 tiles of 17x17) for DI E2E testing."""
    h, w = 34, 34
    gt = np.full((h, w, 3), 0.5, dtype=np.float32)
    img_a = np.full((h, w, 3), 0.4, dtype=np.float32)
    img_c = np.full((h, w, 3), 0.6, dtype=np.float32)
    alpha_mask = np.zeros((h, w), dtype=bool)
    alpha_mask[4:16, 4:16] = True

    # Top-left 17x17 tile is damaged & flow_miss; remaining 3 tiles are clean.
    base_s10 = gt.copy()
    base_s10[0:17, 0:17, :] = 0.0  # error 0.5 >= 0.35 (damaged)
    damaged_mask = np.zeros((h, w), dtype=bool)
    damaged_mask[0:17, 0:17] = True
    flow_miss_mask = damaged_mask.copy()
    clean_mask = ~damaged_mask

    # Signals: high confidence & high base_photo_err strictly inside damaged block
    fb_err = np.full((h, w), 5.0, dtype=np.float32)
    hole_conf = np.full((h, w), 0.1, dtype=np.float32)
    conflict_conf = np.full((h, w), 0.1, dtype=np.float32)
    base_photo_err = np.full((h, w), 0.01, dtype=np.float32)
    fb_err[0:17, 0:17] = 0.2
    hole_conf[0:17, 0:17] = 0.95
    conflict_conf[0:17, 0:17] = 0.95
    base_photo_err[0:17, 0:17] = 0.25

    signals = {
        "fb_err": fb_err,
        "hole_conf": hole_conf,
        "conflict_conf": conflict_conf,
        "photo_disagree": np.zeros((h, w), dtype=np.float32),
        "flow_delta_vs_block0": np.ones((h, w), dtype=np.float32),
        "base_photo_err": base_photo_err,
    }

    if scenario == "case_b":
        # Global candidate fixes damaged tile cleanly, slightly noisy in clean tile (blocked by gate/oracle)
        cand_global = gt.copy()
        cand_global[17:34, 17:34, :] = 0.7  # clean region error if ungated
        cand_win_best = gt.copy()
        cand_win_best[0:17, 0:17, :] = 0.45  # strong fix
        cand_win_weak = base_s10.copy()
    elif scenario == "case_a1":
        # Neither candidate improves damaged tile
        cand_global = base_s10.copy()
        cand_win_best = base_s10.copy()
        cand_win_weak = base_s10.copy()
    else:
        raise ValueError(f"Unsupported stub scenario: {scenario}")

    return {
        "triplet_id": row["triplet_id"],
        "clip_id": row["clip_id"],
        "series": row["series"],
        "dev_split": row["dev_split"],
        "raft_hw_logged": [576, 1024],
        "img_a": img_a,
        "gt": gt,
        "img_c": img_c,
        "alpha_mask": alpha_mask,
        "base_s10": base_s10,
        "damaged_mask": damaged_mask,
        "flow_miss_mask": flow_miss_mask,
        "clean_mask": clean_mask,
        "d0_cat_map": np.zeros((h, w), dtype=np.int32),
        "motion_mag_px": 42.0,
        "motion_bucket": "med_20_60px",
        "residual_audit": {
            "median": 12.0,
            "p75": 24.0,
            "p90": 40.0,
            "p95": 58.0,
            "mean": 18.0,
            "crop576_clip_pct": 4.5,
            "rel_ac_median": 22.0,
            "rel_ac_p75": 41.0,
            "rel_ac_p90": 68.0,
            "rel_ac_p95": 92.0,
            "rel_ac_mean": 31.0,
            "n_valid_px": 1000,
        },
        "has_alpha": True,
        "halo_valid_region_mask": np.ones((h, w), dtype=bool),
        "arm1_oracle_teacher": {
            "asym": gt.copy(),
            "sym": base_s10.copy(),
        },
        "arm2_global": {
            "pred": cand_global,
            "pred_full_inject": cand_global,
            "pred_soft_conf": cand_global,
            "signals": signals,
        },
        "arm3_windowed": {
            "r4_s16": {
                "pred": cand_win_weak,
                "pred_full_inject": cand_win_weak,
                "pred_soft_conf": cand_win_weak,
                "signals": signals,
                "radius_feat": 4,
                "feat_stride": 16,
                "cell_px": 15.0,
                "search_r_cells": 4,
                "effective_radius_px": 60.0,
                "prior_splat_conf_role": "diagnostic_only",
            },
            "r8_s16": {
                "pred": cand_win_best,
                "pred_full_inject": cand_win_best,
                "pred_soft_conf": cand_win_best,
                "signals": signals,
                "radius_feat": 8,
                "feat_stride": 16,
                "cell_px": 15.0,
                "search_r_cells": 9,
                "effective_radius_px": 135.0,
                "prior_splat_conf_role": "diagnostic_only",
            },
        },
        "arm4_multiscale_nohead": {
            "pre_s05": base_s10.copy(),
            "pre_adaptive_nohead": {"pred": base_s10.copy(), "routed_to_s05": False},
        },
    }


class TestPrecheckFlowCorrV3(unittest.TestCase):
    def test_01_init_no_eager_imports_and_no_torch_on_import(self) -> None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        code = (
            "import sys; sys.path.insert(0, r'" + str(SCRIPTS_DIR) + "'); "
            "import precheck_v3; import precheck_flow_corr_v3; "
            "assert 'torch' not in sys.modules, 'torch eagerly imported'; "
            "assert 'precheck_v3.data_and_models' not in sys.modules, 'data_and_models eagerly imported'; "
            "assert 'precheck_v3.metrics_g1_v3' not in sys.modules, 'metrics_g1_v3 eagerly imported'; "
            "print(precheck_v3.__version__)"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}")
        self.assertEqual(proc.stdout.strip(), "3.0.0")

    def test_02_oracle_selection_proxy_17px_vs_65px(self) -> None:
        h, w = 40, 50  # non-divisible by 17
        gt = np.full((h, w, 3), 0.5, dtype=np.float32)
        base = gt.copy()
        cand = gt.copy()

        # Block (0:17, 0:17): cand is better than base
        base[0:17, 0:17, :] = 0.0
        cand[0:17, 0:17, :] = 0.45
        # Block (17:34, 17:34): base is better than cand
        cand[17:34, 17:34, :] = 0.95

        res17 = pfc.apply_oracle_selection_proxy(base, cand, gt, block_size=17)
        self.assertEqual(res17["label"], "ORACLE_SELECTION_PROXY")
        self.assertTrue(res17["is_decision_config"])
        self.assertTrue(np.all(res17["select_mask"][0:17, 0:17]))
        self.assertFalse(np.any(res17["select_mask"][17:34, 17:34]))
        self.assertTrue(np.allclose(res17["pred"][0:17, 0:17], 0.45))
        self.assertTrue(np.allclose(res17["pred"][17:34, 17:34], 0.5))

        res65 = pfc.apply_oracle_selection_proxy(base, cand, gt, block_size=65)
        self.assertFalse(res65["is_decision_config"])
        self.assertEqual(res65["n_total_blocks"], 1)

    def test_03_locked_decision_table_all_4_cases_and_hold_undefined(self) -> None:
        def _a(r: float, c: float, ci_lo: float = 0.05, valid: bool = True) -> Dict[str, Any]:
            return {"recovery_all_damaged": r, "delta_lpips_clean": c, "ci95_lo": ci_lo, "valid": valid}

        def _b(r: float, c: float, nfm: float, ci_lo: float, valid: bool = True) -> Dict[str, Any]:
            return {
                "recovery_all_damaged": r,
                "delta_lpips_clean": c,
                "net_flow_miss_recovery": nfm,
                "ci95_lo": ci_lo,
                "valid": valid,
            }

        # CASE_A1: both 2a and 3a fail
        d_a1 = pfc.evaluate_locked_decision_table(
            _a(0.09, 0.0005), _b(0.12, 0.0001, 0.10, 0.05),
            _a(0.15, 0.0012), _b(0.15, 0.0001, 0.10, 0.05),
            arm3_frozen_spec="r8_s16",
        )
        self.assertEqual(d_a1["decision"], "CASE_A1")
        self.assertIsNone(d_a1["winner_arm"])

        # CASE_A2: 2a passes, 2b fails both pass and directional (ci_lo <= 0)
        d_a2 = pfc.evaluate_locked_decision_table(
            _a(0.18, 0.0002), _b(0.05, 0.002, 0.03, -0.01),
            _a(0.05, 0.0002), _b(0.02, 0.002, 0.01, -0.02),
            arm3_frozen_spec="r8_s16",
        )
        self.assertEqual(d_a2["decision"], "CASE_A2")

        # CASE_B: both pass a & b -> pick highest b.recovery_all_damaged
        d_b = pfc.evaluate_locked_decision_table(
            _a(0.20, 0.0005), _b(0.12, 0.0008, 0.10, 0.04),
            _a(0.18, 0.0004), _b(0.15, 0.0006, 0.12, 0.06),
            arm3_frozen_spec="r8_s16",
        )
        self.assertEqual(d_b["decision"], "CASE_B")
        self.assertEqual(d_b["winner_arm"], "arm3_windowed")
        self.assertEqual(d_b["winner_spec"], "r8_s16")

        # CASE_C: both pass a & directional b, neither passes b -> pick highest a.recovery_all_damaged
        d_c = pfc.evaluate_locked_decision_table(
            _a(0.22, 0.0003), _b(0.08, 0.003, 0.06, 0.01),
            _a(0.15, 0.0003), _b(0.09, 0.004, 0.09, 0.02),
            arm3_frozen_spec="r8_s16",
        )
        self.assertEqual(d_c["decision"], "CASE_C")
        self.assertEqual(d_c["winner_arm"], "arm2_global")
        self.assertEqual(d_c["winner_spec"], "global")

        # CASE_A2 when clean exceeds 0.005 even if ci_lo > 0
        d_a2_clean = pfc.evaluate_locked_decision_table(
            _a(0.22, 0.0003), _b(0.08, 0.0051, 0.06, 0.01),
            _a(0.05, 0.0003), _b(0.02, 0.0003, 0.01, 0.005),
            arm3_frozen_spec="r8_s16",
        )
        self.assertEqual(d_a2_clean["decision"], "CASE_A2")

        # HOLD_UNDEFINED: NaN, Inf, None, valid=False, bool
        for bad_args in (
            (_a(float("nan"), 0.0), _b(0.12, 0.0, 0.1, 0.05), _a(0.15, 0.0), _b(0.12, 0.0, 0.1, 0.05)),
            (_a(0.15, 0.0), _b(0.12, float("inf"), 0.1, 0.05), _a(0.15, 0.0), _b(0.12, 0.0, 0.1, 0.05)),
            (_a(0.15, 0.0), _b(0.12, 0.0, 0.1, None), _a(0.15, 0.0), _b(0.12, 0.0, 0.1, 0.05)),  # type: ignore[arg-type]
            (_a(0.15, 0.0, valid=False), _b(0.12, 0.0, 0.1, 0.05), _a(0.15, 0.0), _b(0.12, 0.0, 0.1, 0.05)),
            ({"recovery_all_damaged": True, "delta_lpips_clean": 0.0}, _b(0.12, 0.0, 0.1, 0.05), _a(0.15, 0.0), _b(0.12, 0.0, 0.1, 0.05)),
        ):
            d_hold = pfc.evaluate_locked_decision_table(*bad_args, arm3_frozen_spec="r8_s16")
            self.assertEqual(d_hold["decision"], "HOLD_UNDEFINED")
            self.assertTrue(len(d_hold["undefined_reasons"]) >= 1)

    def test_04_case_c_g1_split_strictly_cal32_and_rejects_leakage(self) -> None:
        cal32 = _make_cal32_rows()
        split1 = pfc.build_case_c_g1_split_from_cal32(cal32, seed=42)
        split2 = pfc.build_case_c_g1_split_from_cal32(list(reversed(cal32)), seed=42)

        self.assertEqual(split1["n_train24"], 24)
        self.assertEqual(split1["n_unseen8"], 8)
        self.assertEqual(split1["split_sha256"], split2["split_sha256"])
        for series in pfc.DEV_CAL_SERIES:
            self.assertEqual(split1["series_breakdown"][series], {"train24": 6, "unseen8": 2})

        # Reject hold24 leakage
        bad_hold = _make_cal32_rows()
        bad_hold[0]["Series_Group_ID"] = "NARUTO_GROUP"
        bad_hold[0]["series"] = "NARUTO_GROUP"
        with self.assertRaises(ValueError):
            pfc.build_case_c_g1_split_from_cal32(bad_hold, seed=42)

        # Reject holdout G2 leakage
        bad_g2 = _make_cal32_rows()
        bad_g2[0]["Series_Group_ID"] = "VIVY"
        bad_g2[0]["series"] = "VIVY"
        with self.assertRaises(ValueError):
            pfc.build_case_c_g1_split_from_cal32(bad_g2, seed=42)

        # Reject Val/Test token in path
        bad_val = _make_cal32_rows()
        bad_val[0]["path"] = "04_TRIPLETS/val_v3/AKUDAMA_DRIVE/x"
        with self.assertRaises(ValueError):
            pfc.build_case_c_g1_split_from_cal32(bad_val, seed=42)

    def test_05_assert_safe_output_dir_blocks_frozen_paths(self) -> None:
        root = REPO_ROOT
        for bad in (
            root,
            root / "07_EVAL_RESULTS" / "m1_diag_anatomy_80",
            root / "07_EVAL_RESULTS" / "m2_g1_overfit_v3",
            root / "06_CHECKPOINTS" / "new_dir",
            root / "05_EVAL" / "sub",
            root / "08_VISUAL_COMPARISON" / "stage_c2_rife_ablation",
            root / "model" / "tmp",
            root / "scripts" / "tmp",
            Path("07_EVAL_RESULTS/../06_CHECKPOINTS"),
        ):
            with self.assertRaises(ValueError, msg=f"Should reject frozen path: {bad}"):
                pfc.assert_safe_output_dir(bad, data_root=root)

        ok_path = pfc.assert_safe_output_dir(root / "07_EVAL_RESULTS" / "wf25_precheck_flow_corr_v3", data_root=root)
        self.assertTrue(str(ok_path).endswith("wf25_precheck_flow_corr_v3"))

    def test_06_run_precheck_v3_di_e2e_case_b_case_a1_and_g1_fail_closed(self) -> None:
        cal32 = _make_cal32_rows()
        hold24 = _make_hold24_rows()

        def _load_splits(manifest_path: Path, out_dir: Optional[Path] = None) -> Dict[str, Any]:
            return {
                "all_dev56": cal32 + hold24,
                "cal32": cal32,
                "hold24": hold24,
                "excluded_g2_count": 24,
                "excluded_g2_series": sorted(pfc.FORBIDDEN_HOLDOUT_G2_SERIES),
                "manifest_sha256": "deadbeef" * 8,
                "manifest_path": str(manifest_path),
                "series_counts": {s: 8 for s in pfc.DEV_ALL_SERIES},
            }

        def _build_models(**kwargs: Any) -> Dict[str, Any]:
            return {
                "dry_run_mock": True,
                "device": kwargs.get("device", "cpu"),
                "raft_hw_logged": list(kwargs.get("raft_hw", (576, 1024))),
                "lpips_spatial_fn": None,
                "checkpoints": {},
            }

        # Case B run
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "wf25_out_case_b"
            summary = pfc.run_precheck_v3(
                data_root=REPO_ROOT,
                manifest_csv=Path(td) / "dummy.csv",
                out_dir=out_dir,
                device="cpu",
                bootstrap_b=100,
                seed=42,
                dry_run_mock=True,
                load_splits_fn=_load_splits,
                build_models_fn=_build_models,
                run_arms_fn=lambda row, models, **kw: _make_stub_arm_output(row, scenario="case_b"),
                metrics_mod=_StubMetricsMod(g1_controls_pass=True),
            )
            self.assertEqual(summary["decision"]["decision"], "CASE_B")
            self.assertEqual(summary["arm3_calibration"]["frozen_spec_name"], "r8_s16")
            self.assertEqual(summary["arm3_calibration"]["diagnostic_only_specs"], ["r4_s16"])
            for fpath in summary["output_files"].values():
                self.assertTrue(Path(fpath).is_file(), msg=f"Missing output: {fpath}")
            # Verify strict JSON parse and CSV non-empty
            loaded = json.loads(Path(summary["output_files"]["summary_json"]).read_text(encoding="utf-8"))
            self.assertEqual(loaded["decision"]["decision"], "CASE_B")
            with Path(summary["output_files"]["per_clip_csv"]).open("r", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertGreater(len(rows), 0)

        # Case A1 run
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "wf25_out_case_a1"
            summary_a1 = pfc.run_precheck_v3(
                data_root=REPO_ROOT,
                manifest_csv=Path(td) / "dummy.csv",
                out_dir=out_dir,
                device="cpu",
                bootstrap_b=100,
                seed=42,
                dry_run_mock=True,
                load_splits_fn=_load_splits,
                build_models_fn=_build_models,
                run_arms_fn=lambda row, models, **kw: _make_stub_arm_output(row, scenario="case_a1"),
                metrics_mod=_StubMetricsMod(g1_controls_pass=True),
            )
            self.assertEqual(summary_a1["decision"]["decision"], "CASE_A1")

        # G1 calibration control failure -> fail-closed HOLD_UNDEFINED
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "wf25_out_g1_fail"
            summary_hold = pfc.run_precheck_v3(
                data_root=REPO_ROOT,
                manifest_csv=Path(td) / "dummy.csv",
                out_dir=out_dir,
                device="cpu",
                bootstrap_b=100,
                seed=42,
                dry_run_mock=True,
                load_splits_fn=_load_splits,
                build_models_fn=_build_models,
                run_arms_fn=lambda row, models, **kw: _make_stub_arm_output(row, scenario="case_b"),
                metrics_mod=_StubMetricsMod(g1_controls_pass=False),
            )
            self.assertEqual(summary_hold["decision"]["decision"], "HOLD_UNDEFINED")
            self.assertIn("g1_calibration_controls_failed", summary_hold["decision"]["undefined_reasons"])

    def test_07_calibration_rejects_hold24_samples(self) -> None:
        hold_sample = _make_stub_arm_output(_make_hold24_rows()[0], scenario="case_b")
        with self.assertRaises(ValueError):
            pfc.calibrate_free_gt_gate_on_cal32(
                [hold_sample],
                lambda s: s["arm2_global"],
                _StubMetricsMod(),
            )
        with self.assertRaises(ValueError):
            pfc.select_and_freeze_arm3_radius_on_cal32([hold_sample], _StubMetricsMod())

    def test_08_streaming_memory_o1_weakref_and_tracemalloc(self) -> None:
        cal32 = _make_cal32_rows()
        hold24 = _make_hold24_rows()

        class _SampleToken:
            pass

        live_refs: List[weakref.ref[_SampleToken]] = []
        max_alive_before_next = 0
        payload_bytes_per_sample = 1_500_000  # ~1.5 MB per sample (~84 MB if all 56 held)

        def _load_splits(manifest_path: Path, out_dir: Optional[Path] = None) -> Dict[str, Any]:
            return {
                "all_dev56": cal32 + hold24,
                "cal32": cal32,
                "hold24": hold24,
                "excluded_g2_count": 24,
                "excluded_g2_series": sorted(pfc.FORBIDDEN_HOLDOUT_G2_SERIES),
                "manifest_sha256": "deadbeef" * 8,
                "manifest_path": str(manifest_path),
                "series_counts": {s: 8 for s in pfc.DEV_ALL_SERIES},
            }

        def _build_models(**kwargs: Any) -> Dict[str, Any]:
            return {
                "dry_run_mock": True,
                "device": "cpu",
                "raft_hw_logged": [576, 1024],
                "lpips_spatial_fn": None,
                "checkpoints": {},
            }

        def _run_arms_tracked(row: Mapping[str, Any], models: Mapping[str, Any], **kw: Any) -> Dict[str, Any]:
            nonlocal max_alive_before_next
            gc.collect()
            alive_now = sum(1 for r in live_refs if r() is not None)
            if alive_now > max_alive_before_next:
                max_alive_before_next = alive_now
            out = _make_stub_arm_output(row, scenario="case_b")
            tok = _SampleToken()
            out["_weakref_sentinel"] = tok
            out["_heavy_blob"] = bytearray(payload_bytes_per_sample)
            live_refs.append(weakref.ref(tok))
            return out

        gc.collect()
        tracemalloc.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                summary = pfc.run_precheck_v3(
                    data_root=REPO_ROOT,
                    manifest_csv=Path(td) / "dummy.csv",
                    out_dir=Path(td) / "wf25_stream_mem_test",
                    device="cpu",
                    bootstrap_b=50,
                    seed=42,
                    dry_run_mock=True,
                    load_splits_fn=_load_splits,
                    build_models_fn=_build_models,
                    run_arms_fn=_run_arms_tracked,
                    metrics_mod=_StubMetricsMod(g1_controls_pass=True),
                )
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        gc.collect()
        alive_after = sum(1 for r in live_refs if r() is not None)

        self.assertTrue(summary["streaming_o1_ram"])
        self.assertEqual(len(live_refs), 56)
        self.assertEqual(max_alive_before_next, 0, msg="Previous sample was not released before next sample ran")
        self.assertEqual(alive_after, 0, msg="Samples still retained in memory after run_precheck_v3 returned")
        # If all 56 samples (~84 MB) were retained, peak would exceed 84 MB; streaming must stay far below 20 MB.
        self.assertLess(peak_bytes, 20_000_000, msg=f"Peak memory {peak_bytes} too high for O(1) streaming")

    def test_09_lossless_per_sample_lpips_cache_reuses_identical_masks(self) -> None:
        sample = _make_stub_arm_output(_make_cal32_rows()[0], scenario="case_b")
        call_count = 0

        def _counting_lpips(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
            nonlocal call_count
            call_count += 1
            return np.mean(np.abs(np.asarray(pred, dtype=np.float32) - np.asarray(gt, dtype=np.float32)), axis=2).astype(
                np.float32
            )

        custom_grid = [
            # All-False gate (impossible threshold) -> reuses base_lpips_map (0 extra calls)
            {"name": "all_false", "fb_err_max": -1.0, "hole_conf_min": 2.0, "block_size": 17},
            # All-True gate (always-open threshold) -> reuses cand_lpips_map (0 extra calls)
            {"name": "all_true", "fb_err_max": 99.0, "hole_conf_min": 0.0, "conflict_conf_min": 0.0, "base_photo_err_min": 0.0, "block_size": 17},
            # Partial mask #1 -> 1 new LPIPS call
            {"name": "partial_a", "fb_err_max": 1.0, "hole_conf_min": 0.8, "conflict_conf_min": 0.8, "base_photo_err_min": 0.1, "block_size": 17},
            # Partial mask #2 producing identical mask -> reuses cached map (0 extra calls)
            {"name": "partial_b_dup", "fb_err_max": 1.2, "hole_conf_min": 0.75, "conflict_conf_min": 0.75, "base_photo_err_min": 0.09, "block_size": 17},
        ]

        res = pfc.calibrate_free_gt_gate_on_cal32(
            [sample],
            lambda s: s["arm2_global"],
            _StubMetricsMod(),
            gate_grid=custom_grid,
            lpips_spatial_fn=_counting_lpips,
            n_bootstrap=20,
            seed=42,
        )
        # Expected exact calls: 1 (base) + 1 (cand) + 1 (unique partial mask) = 3 total (not 6!)
        self.assertEqual(call_count, 3, msg=f"Expected 3 lossless LPIPS calls, got {call_count}")
        self.assertEqual(res["grid_results"][2]["cal32_summary"]["recovery_all_damaged"], res["grid_results"][3]["cal32_summary"]["recovery_all_damaged"])

    def test_10_fast_path_nan_in_half_damaged_fails_closed_hold_undefined(self) -> None:
        sample = _make_stub_arm_output(_make_cal32_rows()[0], scenario="case_b")
        gt = sample["gt"]
        b_map = _StubMetricsMod.compute_spatial_lpips_map(sample["base_s10"], gt)
        p_map = _StubMetricsMod.compute_spatial_lpips_map(sample["arm2_global"]["pred"], gt)
        # Inject NaN into half of damaged_mask (rows 0..8, cols 0..17)
        p_map[0:8, 0:17] = np.nan

        fast_rec = pfc._compute_fast_cal_metrics(
            sample, sample["arm2_global"]["pred"], _StubMetricsMod(), base_lpips_map=b_map, pred_lpips_map=p_map
        )
        self.assertTrue(fast_rec["nonfinite_corrupted"])
        self.assertTrue(math.isnan(fast_rec["recovery_all_damaged"]))
        self.assertTrue(math.isnan(fast_rec["net_flow_miss_recovery"]))

        agg = pfc.aggregate_variant_metrics([fast_rec], _StubMetricsMod(), n_bootstrap=50, seed=42)
        self.assertFalse(agg["valid"])

        ok_a = {"recovery_all_damaged": 0.20, "delta_lpips_clean": 0.0, "ci95_lo": 0.05, "valid": True}
        ok_b = {"recovery_all_damaged": 0.20, "delta_lpips_clean": 0.0, "net_flow_miss_recovery": 0.15, "ci95_lo": 0.05, "valid": True}
        dec = pfc.evaluate_locked_decision_table(agg, ok_b, ok_a, ok_b)
        self.assertEqual(dec["decision"], "HOLD_UNDEFINED")

    def test_11_2a_ci95_lo_nan_forces_hold_undefined(self) -> None:
        bad_2a = {"recovery_all_damaged": 0.25, "delta_lpips_clean": 0.0, "ci95_lo": float("nan"), "valid": True}
        ok_b = {"recovery_all_damaged": 0.20, "delta_lpips_clean": 0.0, "net_flow_miss_recovery": 0.15, "ci95_lo": 0.05, "valid": True}
        ok_3a = {"recovery_all_damaged": 0.20, "delta_lpips_clean": 0.0, "ci95_lo": 0.05, "valid": True}
        dec = pfc.evaluate_locked_decision_table(bad_2a, ok_b, ok_3a, ok_b, arm3_frozen_spec="r8_s16")
        self.assertEqual(dec["decision"], "HOLD_UNDEFINED")
        self.assertTrue(any("2a.ci95_lo" in r for r in dec["undefined_reasons"]))

    def test_12_single_clip_zero_flow_miss_skipped_all_zero_hold_undefined(self) -> None:
        rec_valid_1 = {
            "clip_id": "c1", "n_damaged": 100, "n_recovered_damaged": 30, "recovery_all_damaged": 0.30,
            "n_flow_miss": 50, "n_improved_fm": 20, "n_worsened_fm": 2, "net_flow_miss_recovery": 0.36,
            "n_clean": 200, "delta_lpips_clean": 0.0002, "delta_lpips_clean_sum": 0.04,
            "nonfinite_corrupted": False, "has_alpha": True, "halo_available": True, "halo_ring_8_32px_lpips": 0.2,
        }
        rec_valid_2 = {
            "clip_id": "c2", "n_damaged": 100, "n_recovered_damaged": 25, "recovery_all_damaged": 0.25,
            "n_flow_miss": 50, "n_improved_fm": 15, "n_worsened_fm": 1, "net_flow_miss_recovery": 0.28,
            "n_clean": 200, "delta_lpips_clean": 0.0003, "delta_lpips_clean_sum": 0.06,
            "nonfinite_corrupted": False, "has_alpha": True, "halo_available": True, "halo_ring_8_32px_lpips": 0.22,
        }
        rec_zero_fm = {
            "clip_id": "c3", "n_damaged": 100, "n_recovered_damaged": 20, "recovery_all_damaged": 0.20,
            "n_flow_miss": 0, "n_improved_fm": 0, "n_worsened_fm": 0, "net_flow_miss_recovery": float("nan"),
            "n_clean": 200, "delta_lpips_clean": 0.0001, "delta_lpips_clean_sum": 0.02,
            "nonfinite_corrupted": False, "has_alpha": True, "halo_available": True, "halo_ring_8_32px_lpips": 0.19,
        }

        # 1 clip with n_flow_miss == 0 + 2 valid clips -> aggregate MUST remain valid & finite
        agg_ok = pfc.aggregate_variant_metrics([rec_valid_1, rec_valid_2, rec_zero_fm], _StubMetricsMod(), n_bootstrap=100, seed=42)
        self.assertTrue(agg_ok["valid"], msg=f"Unexpected invalid_reasons={agg_ok['invalid_reasons']}")
        self.assertTrue(math.isfinite(agg_ok["net_flow_miss_recovery"]))
        self.assertTrue(math.isfinite(agg_ok["ci95_lo"]))
        self.assertEqual(agg_ok["n_effective_samples"]["net_flow_miss_recovery"], 2)
        self.assertEqual(agg_ok["n_effective_samples"]["recovery_all_damaged"], 3)

        # ALL clips with n_flow_miss == 0 -> total den == 0 -> valid=False -> HOLD_UNDEFINED
        agg_all_zero = pfc.aggregate_variant_metrics([rec_zero_fm], _StubMetricsMod(), n_bootstrap=100, seed=42)
        self.assertFalse(agg_all_zero["valid"])
        ok_a = {"recovery_all_damaged": 0.20, "delta_lpips_clean": 0.0, "ci95_lo": 0.05, "valid": True}
        ok_b = {"recovery_all_damaged": 0.20, "delta_lpips_clean": 0.0, "net_flow_miss_recovery": 0.15, "ci95_lo": 0.05, "valid": True}
        dec = pfc.evaluate_locked_decision_table(ok_a, agg_all_zero, ok_a, ok_b)
        self.assertEqual(dec["decision"], "HOLD_UNDEFINED")

    def test_13_missing_alpha_halo_nan_does_not_trigger_hold_undefined(self) -> None:
        records = []
        for i in range(10):
            has_a = i >= 6  # 6 clips has_alpha=False (halo=NaN), 4 clips valid
            records.append(
                {
                    "clip_id": f"clip_{i}", "n_damaged": 100, "n_recovered_damaged": 25, "recovery_all_damaged": 0.25,
                    "n_flow_miss": 50, "n_improved_fm": 15, "n_worsened_fm": 1, "net_flow_miss_recovery": 0.28,
                    "n_clean": 200, "delta_lpips_clean": 0.0002, "delta_lpips_clean_sum": 0.04,
                    "nonfinite_corrupted": False,
                    "has_alpha": has_a,
                    "halo_available": has_a,
                    "halo_ring_8_32px_lpips": 0.25 if has_a else float("nan"),
                }
            )
        agg = pfc.aggregate_variant_metrics(records, _StubMetricsMod(), n_bootstrap=100, seed=42)
        self.assertTrue(agg["valid"])
        self.assertEqual(agg["n_halo_valid"], 4)
        self.assertEqual(agg["n_effective_samples"]["halo_ring_8_32px_lpips"], 4)
        self.assertAlmostEqual(agg["halo_ring_8_32px_lpips"], 0.25, places=6)

        dec = pfc.evaluate_locked_decision_table(agg, agg, agg, agg, arm3_frozen_spec="r8_s16")
        self.assertEqual(dec["decision"], "CASE_B")

    def test_14_resume_cache_reused_on_match_and_rejected_on_fingerprint_change(self) -> None:
        cal32 = _make_cal32_rows()
        hold24 = _make_hold24_rows()

        def _load_splits(manifest_path: Path, out_dir: Optional[Path] = None, sha: str = "aaaa" * 16) -> Dict[str, Any]:
            return {
                "all_dev56": cal32 + hold24,
                "cal32": cal32,
                "hold24": hold24,
                "excluded_g2_count": 24,
                "excluded_g2_series": sorted(pfc.FORBIDDEN_HOLDOUT_G2_SERIES),
                "manifest_sha256": sha,
                "manifest_path": str(manifest_path),
                "series_counts": {s: 8 for s in pfc.DEV_ALL_SERIES},
            }

        def _build_models(**kwargs: Any) -> Dict[str, Any]:
            return {
                "dry_run_mock": True,
                "device": "cpu",
                "raft_hw_logged": list(kwargs.get("raft_hw", (576, 1024))),
                "lpips_spatial_fn": None,
                "checkpoints": {},
            }

        calls = 0

        def _counting_arms(row: Mapping[str, Any], models: Mapping[str, Any], **kw: Any) -> Dict[str, Any]:
            nonlocal calls
            calls += 1
            return _make_stub_arm_output(row, scenario="case_b")

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "wf25_resume_test"
            s1 = pfc.run_precheck_v3(
                data_root=REPO_ROOT,
                manifest_csv=Path(td) / "dummy.csv",
                out_dir=out_dir,
                device="cpu",
                bootstrap_b=50,
                seed=42,
                dry_run_mock=True,
                resume=True,
                load_splits_fn=_load_splits,
                build_models_fn=_build_models,
                run_arms_fn=_counting_arms,
                metrics_mod=_StubMetricsMod(g1_controls_pass=True),
            )
            self.assertEqual(calls, 56)
            self.assertEqual(s1["resume_hits"], {"cal32": 0, "hold24": 0})

            # Second run with identical fingerprint -> 0 new run_arms_fn calls!
            s2 = pfc.run_precheck_v3(
                data_root=REPO_ROOT,
                manifest_csv=Path(td) / "dummy.csv",
                out_dir=out_dir,
                device="cpu",
                bootstrap_b=50,
                seed=42,
                dry_run_mock=True,
                resume=True,
                load_splits_fn=_load_splits,
                build_models_fn=_build_models,
                run_arms_fn=_counting_arms,
                metrics_mod=_StubMetricsMod(g1_controls_pass=True),
            )
            self.assertEqual(calls, 56, msg="Resume cache should have prevented re-running all 56 clips")
            self.assertEqual(s2["resume_hits"], {"cal32": 32, "hold24": 24})
            self.assertEqual(s2["decision"]["decision"], s1["decision"]["decision"])

            # Third run with changed manifest SHA -> MUST raise ValueError (fail-closed)
            with self.assertRaises(ValueError):
                pfc.run_precheck_v3(
                    data_root=REPO_ROOT,
                    manifest_csv=Path(td) / "dummy.csv",
                    out_dir=out_dir,
                    device="cpu",
                    bootstrap_b=50,
                    seed=42,
                    dry_run_mock=True,
                    resume=True,
                    load_splits_fn=lambda mp, out_dir=None: _load_splits(mp, out_dir=out_dir, sha="bbbb" * 16),
                    build_models_fn=_build_models,
                    run_arms_fn=_counting_arms,
                    metrics_mod=_StubMetricsMod(g1_controls_pass=True),
                )

    def test_15_smoke_test_limit_cal_emits_smoke_test_no_decision_and_telemetry(self) -> None:
        cal32 = _make_cal32_rows()
        hold24 = _make_hold24_rows()

        def _load_splits(manifest_path: Path, out_dir: Optional[Path] = None) -> Dict[str, Any]:
            return {
                "all_dev56": cal32 + hold24,
                "cal32": cal32,
                "hold24": hold24,
                "excluded_g2_count": 24,
                "excluded_g2_series": sorted(pfc.FORBIDDEN_HOLDOUT_G2_SERIES),
                "manifest_sha256": "cccc" * 16,
                "manifest_path": str(manifest_path),
                "series_counts": {s: 8 for s in pfc.DEV_ALL_SERIES},
            }

        def _build_models(**kwargs: Any) -> Dict[str, Any]:
            return {
                "dry_run_mock": True,
                "device": "cpu",
                "raft_hw_logged": [576, 1024],
                "lpips_spatial_fn": None,
                "checkpoints": {},
            }

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "wf25_smoke_test"
            summary = pfc.run_precheck_v3(
                data_root=REPO_ROOT,
                manifest_csv=Path(td) / "dummy.csv",
                out_dir=out_dir,
                device="cpu",
                bootstrap_b=50,
                seed=42,
                dry_run_mock=True,
                limit_cal=2,
                load_splits_fn=_load_splits,
                build_models_fn=_build_models,
                run_arms_fn=lambda row, models, **kw: _make_stub_arm_output(row, scenario="case_b"),
                metrics_mod=_StubMetricsMod(g1_controls_pass=True),
            )
            self.assertTrue(summary["smoke_test"])
            self.assertEqual(summary["decision"]["decision"], "SMOKE_TEST_NO_DECISION")
            self.assertEqual(summary["n_cal32"], 2)
            self.assertEqual(summary["n_hold24"], 0)
            self.assertEqual(len(summary["telemetry"]["per_clip_timing_sec"]), 2)
            self.assertIn("peak_cuda_vram_mib", summary["telemetry"])
            # Traceability fields forwarded
            spec_cal = summary["arm3_calibration"]["spec_calibrations"]["r8_s16"]
            self.assertEqual(spec_cal["cell_px"], 15.0)
            self.assertEqual(spec_cal["search_r_cells"], 9)
            self.assertEqual(spec_cal["effective_radius_px"], 135.0)
            self.assertEqual(spec_cal["prior_splat_conf_role"], "diagnostic_only")
            self.assertAlmostEqual(summary["residual_audit_cal32"]["rel_ac_median"], 22.0, places=4)

    def test_16_raw_nan_candidate_with_zero_hole_conf_forces_hold_undefined(self) -> None:
        cal32 = _make_cal32_rows()
        hold24 = _make_hold24_rows()

        def _load_splits(manifest_path: Path, out_dir: Optional[Path] = None) -> Dict[str, Any]:
            return {
                "all_dev56": cal32 + hold24,
                "cal32": cal32,
                "hold24": hold24,
                "excluded_g2_count": 24,
                "excluded_g2_series": sorted(pfc.FORBIDDEN_HOLDOUT_G2_SERIES),
                "manifest_sha256": "dddd" * 16,
                "manifest_path": str(manifest_path),
                "series_counts": {s: 8 for s in pfc.DEV_ALL_SERIES},
            }

        def _build_models(**kwargs: Any) -> Dict[str, Any]:
            return {
                "dry_run_mock": True,
                "device": "cpu",
                "raft_hw_logged": [576, 1024],
                "lpips_spatial_fn": None,
                "checkpoints": {},
            }

        # (a) Exact Codex repro: hold24 cand2 = NaN + hole_conf = 0 -> MUST be HOLD_UNDEFINED (not CASE_A2)
        def _run_arms_hold_nan(row: Mapping[str, Any], models: Mapping[str, Any], **kw: Any) -> Dict[str, Any]:
            out = _make_stub_arm_output(row, scenario="case_b")
            if row["dev_split"] == "hold24":
                nan_img = np.full_like(out["base_s10"], np.nan)
                out["arm2_global"]["pred"] = nan_img
                out["arm2_global"]["pred_full_inject"] = nan_img
                out["arm2_global"]["signals"]["hole_conf"] = np.zeros_like(out["arm2_global"]["signals"]["hole_conf"])
            return out

        with tempfile.TemporaryDirectory() as td:
            summary_hold = pfc.run_precheck_v3(
                data_root=REPO_ROOT,
                manifest_csv=Path(td) / "dummy.csv",
                out_dir=Path(td) / "wf25_nan_hold",
                device="cpu",
                bootstrap_b=50,
                seed=42,
                dry_run_mock=True,
                load_splits_fn=_load_splits,
                build_models_fn=_build_models,
                run_arms_fn=_run_arms_hold_nan,
                metrics_mod=_StubMetricsMod(g1_controls_pass=True),
            )
            self.assertEqual(summary_hold["decision"]["decision"], "HOLD_UNDEFINED")
            self.assertTrue(len(summary_hold["decision"]["undefined_reasons"]) >= 1)

        # (b) cal32 cand2 = NaN + hole_conf = 0 -> MUST also yield HOLD_UNDEFINED (not crash / not CASE_*)
        def _run_arms_cal_nan(row: Mapping[str, Any], models: Mapping[str, Any], **kw: Any) -> Dict[str, Any]:
            out = _make_stub_arm_output(row, scenario="case_b")
            if row["dev_split"] == "cal32":
                nan_img = np.full_like(out["base_s10"], np.nan)
                out["arm2_global"]["pred"] = nan_img
                out["arm2_global"]["pred_full_inject"] = nan_img
                out["arm2_global"]["signals"]["hole_conf"] = np.zeros_like(out["arm2_global"]["signals"]["hole_conf"])
            return out

        with tempfile.TemporaryDirectory() as td:
            summary_cal = pfc.run_precheck_v3(
                data_root=REPO_ROOT,
                manifest_csv=Path(td) / "dummy.csv",
                out_dir=Path(td) / "wf25_nan_cal",
                device="cpu",
                bootstrap_b=50,
                seed=42,
                dry_run_mock=True,
                load_splits_fn=_load_splits,
                build_models_fn=_build_models,
                run_arms_fn=_run_arms_cal_nan,
                metrics_mod=_StubMetricsMod(g1_controls_pass=True),
            )
            self.assertEqual(summary_cal["decision"]["decision"], "HOLD_UNDEFINED")
            self.assertTrue(len(summary_cal["decision"]["undefined_reasons"]) >= 1)

    def test_17_resume_meta_has_non_null_candidate_window_specs(self) -> None:
        cal32 = _make_cal32_rows()
        hold24 = _make_hold24_rows()

        def _load_splits(manifest_path: Path, out_dir: Optional[Path] = None) -> Dict[str, Any]:
            return {
                "all_dev56": cal32 + hold24,
                "cal32": cal32,
                "hold24": hold24,
                "excluded_g2_count": 24,
                "excluded_g2_series": sorted(pfc.FORBIDDEN_HOLDOUT_G2_SERIES),
                "manifest_sha256": "eeee" * 16,
                "manifest_path": str(manifest_path),
                "series_counts": {s: 8 for s in pfc.DEV_ALL_SERIES},
            }

        def _build_models(**kwargs: Any) -> Dict[str, Any]:
            # Intentionally omit candidate_window_specs to test fallback population
            return {
                "dry_run_mock": True,
                "device": "cpu",
                "raft_hw_logged": [576, 1024],
                "lpips_spatial_fn": None,
                "checkpoints": {},
            }

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "wf25_resume_specs"
            pfc.run_precheck_v3(
                data_root=REPO_ROOT,
                manifest_csv=Path(td) / "dummy.csv",
                out_dir=out_dir,
                device="cpu",
                bootstrap_b=50,
                seed=42,
                dry_run_mock=True,
                limit_cal=2,
                load_splits_fn=_load_splits,
                build_models_fn=_build_models,
                run_arms_fn=lambda row, models, **kw: _make_stub_arm_output(row, scenario="case_b"),
                metrics_mod=_StubMetricsMod(g1_controls_pass=True),
            )
            meta_path = out_dir / "_resume_cache" / "resume_meta.json"
            self.assertTrue(meta_path.is_file())
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            specs = meta["fingerprint_payload"]["candidate_window_specs"]
            self.assertIsNotNone(specs)
            self.assertEqual(len(specs), len(pfc.DEFAULT_CANDIDATE_WINDOW_SPECS))


if __name__ == "__main__":
    unittest.main()
