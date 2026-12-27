"""CPU-only unit tests for Package 27C (scripts/stage_b_mhss/__init__.py & scripts/train_eval_stage_b_mhss.py)."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import scripts.stage_b_mhss as stage_b_pkg
import scripts.train_eval_stage_b_mhss as sb_orch
from scripts.precheck_v3 import metrics_g1_v3 as v3_metrics
from scripts.precheck_v4 import oracle_and_stats as v4_oracle


# --------------------------------------------------------------------------- Helpers


def _mk_valid_overfit_16() -> Dict[str, Any]:
    return {
        "passed": True,
        "selector_arch_version": sb_orch.SELECTOR_ARCH_VERSION,
        "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
        "res_block_scale": sb_orch.RES_BLOCK_SCALE,
        "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
        "lr": sb_orch.OVERFIT_16_LR,
        "n_warmup_steps_executed": sb_orch.OVERFIT_16_WARMUP_STEPS,
        "n_main_steps_executed": 300,
        "actual_opt_steps_warmup": sb_orch.OVERFIT_16_WARMUP_STEPS,
        "actual_opt_steps_main": 300,
        "amp_skipped_steps_warmup": 0,
        "amp_skipped_steps_main": 0,
        "amp_skipped_steps": 0,
        "max_abs_conv_act": 146.0,
        "max_abs_conv_act_nonfinite": False,
        "final_delta_clean": 0.00023,
        "final_recovery_damaged": 0.1186,
        "mean_g_sel_valid": 0.861,
        "mean_g_clean": 0.124,
        "checks": {
            "warmup_supervised_gt_0": True,
            "loss_decreased": True,
            "lpips_improved": True,
            "clean_ok": True,
            "recovery_ok": True,
            "gate_selective_ok": True,
            "conv_act_finite_ok": True,
            "opt_steps_ok": True,
        },
    }


def _mk_valid_invariance_diag() -> Dict[str, Any]:
    return {
        "available": True,
        "applicable": True,
        "status": "PASS",
        "passed": True,
        "strict_passed": True,
        "live_passed": True,
        "used_trained_checkpoint": True,
        "mode": "full_frame_vs_crop",
        "crop_origin_yx": [32, 64],
        "origin_yx": [32, 64],
        "origin_is_even": True,
        "crop_hw": [448, 448],
        "full_hw": [1080, 1920],
        "interior_margin_px": sb_orch.INTERIOR_INVARIANCE_MARGIN_PX,
        "interior_pixels": 65536,
        "max_abs_pred_diff": 1e-4,
        "mean_abs_pred_diff": 1e-5,
        "max_abs_g_diff": 2e-4,
        "mean_abs_g_diff": 2e-5,
        "strict_interior_mean_abs_g_diff": 1e-5,
        "strict_interior_max_abs_g_diff": 1e-4,
        "live_interior_mean_abs_g_diff": 2e-4,
        "live_interior_max_abs_g_diff": 1e-3,
    }


def _mk_summary(
    *,
    rec: float = 0.12,
    dcln: float = 0.0002,
    nr_passed: bool = True,
    nr_invalid: bool = False,
    fm_ci_lo: float = 0.05,
    fm_valid: bool = True,
    any_nf: bool = False,
    dec_valid: bool = True,
) -> Dict[str, Any]:
    return {
        "recovery_all_damaged": rec,
        "recovery_ci95": {"mean": rec, "ci95_lo": rec - 0.01, "ci95_hi": rec + 0.01, "n_clips": 24, "valid": dec_valid},
        "net_flow_miss_recovery": fm_ci_lo + 0.02,
        "net_flow_miss_ci95": {
            "mean": fm_ci_lo + 0.02,
            "ci95_lo": fm_ci_lo,
            "ci95_hi": fm_ci_lo + 0.04,
            "n_clips": 24,
            "valid": fm_valid,
        },
        "delta_lpips_clean": dcln,
        "delta_lpips_clean_ci95": {"mean": dcln, "ci95_lo": dcln, "ci95_hi": dcln, "n_clips": 24, "valid": dec_valid},
        "line_f1_1px": 0.25,
        "temporal_edge_err_vs_gt": 0.02,
        "non_regression_vs_base": {
            "passed": nr_passed,
            "any_invalid": nr_invalid,
            "line_f1_non_regressed": nr_passed,
            "temp_edge_non_regressed": nr_passed,
        },
        "any_raw_nonfinite": any_nf,
        "decisive_valid": dec_valid,
    }


def _mk_clip_records(
    split: str,
    variant: str,
    series_list: Sequence[str],
    *,
    n_rec: int = 120,
    n_dmg: int = 1000,
    dcln: float = 0.0001,
    n_imp: int = 80,
    n_wor: int = 10,
    n_fm: int = 500,
) -> List[Dict[str, Any]]:
    recs: List[Dict[str, Any]] = []
    idx = 0
    for s in series_list:
        for k in range(2):
            idx += 1
            n_cln = 2000
            recs.append(
                {
                    "split": split,
                    "variant": variant,
                    "series": s,
                    "clip_id": f"{split}_{s}_c{idx:03d}",
                    "triplet_id": f"{split}_{s}_t{idx:03d}",
                    "motion_bucket": "med_20_60px",
                    "recovery_all_damaged": float(n_rec / float(n_dmg)),
                    "n_recovered_damaged": int(n_rec),
                    "n_damaged": int(n_dmg),
                    "net_flow_miss_recovery": float((n_imp - n_wor) / float(n_fm)),
                    "n_improved_fm": int(n_imp),
                    "n_worsened_fm": int(n_wor),
                    "n_flow_miss": int(n_fm),
                    "delta_lpips_clean": float(dcln),
                    "n_clean": n_cln,
                    "delta_lpips_clean_sum": float(dcln * n_cln),
                    "delta_lpips_all": -0.005,
                    "temporal_edge_err_vs_gt": 0.02,
                    "line_f1_1px": 0.26,
                    "line_f1_2px": 0.40,
                    "line_thickness_err_px": 0.20,
                    "halo_ring_8_32px_lpips": 0.10,
                    "halo_available": True,
                    "d0_breakdown": {},
                    "g_mean": 0.12,
                    "g_p50": 0.05,
                    "g_p90": 0.40,
                    "g_frac_gt_0": 0.35,
                    "p_means": [0.25, 0.25, 0.25, 0.25],
                    "raw_nonfinite": False,
                }
            )
    return recs


class _StubCacheMod:
    """Minimal DI stub for 27A so 27C tests run fast and standalone on CPU."""

    @staticmethod
    def assert_safe_stage_b_dir(path: Path, *, data_root: Path = sb_orch.DEFAULT_DATA_ROOT) -> Path:
        return sb_orch._assert_safe_stage_b_dir_local(path, data_root=data_root)

    @staticmethod
    def load_sterile_cal4_train_rows(data_root: Path, enforce_exact_counts: bool = False) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        idx = 0
        for s in sb_orch.DEV_CAL_SERIES:
            for k in range(2):
                idx += 1
                rows.append({"triplet_id": f"cal4_{s}_t{idx:03d}", "clip_id": f"cal4_{s}_c{idx:03d}", "Series_Group_ID": s})
        return rows

    @staticmethod
    def build_stage_b_extractor_models(**kw: Any) -> Dict[str, Any]:
        return {"mock": True}

    @staticmethod
    def extract_and_cache_cal4_crops(rows: Sequence[Mapping[str, Any]], cache_dir: Path, **kw: Any) -> Dict[str, Any]:
        recs = [
            {
                "triplet_id": str(r["triplet_id"]),
                "clip_id": str(r["clip_id"]),
                "series": str(r["Series_Group_ID"]),
                "crop_idx": 0,
            }
            for r in rows
        ]
        return {"records": recs, "fingerprint": "stub_fp"}

    @staticmethod
    def verify_cache_fp16_vs_fp32_parity(*args: Any, **kw: Any) -> Dict[str, Any]:
        return {"passed": True, "max_rgb_abs_diff": 0.0005, "max_flow_abs_diff": 0.01, "max_lpips_abs_diff": 0.001, "mask_mismatch_px": 0, "n_checked_crops": 8}

    @staticmethod
    def load_cache_item(cache_dir: Path, rec: Mapping[str, Any], *, include_supervision: bool = False) -> Dict[str, Any]:
        h, w = 32, 32
        img = np.full((h, w, 3), 0.5, dtype=np.float32)
        inp = {
            "img_a": img, "img_c": img, "base_s10": img,
            "w0_s10": img, "w1_s10": img, "w0_c4b": img, "w1_c4b": img, "w0_flip": img, "w1_flip": img,
            "mask_s10": np.full((h, w), 0.5, dtype=np.float32),
            "mask_c4b": np.full((h, w), 0.5, dtype=np.float32),
            "mask_flip": np.full((h, w), 0.5, dtype=np.float32),
            "flow_s10": np.zeros((4, h, w), dtype=np.float32),
            "flow_c4b": np.zeros((4, h, w), dtype=np.float32),
            "flow_flip": np.zeros((4, h, w), dtype=np.float32),
        }
        out: Dict[str, Any] = {"inputs": inp, "meta": dict(rec)}
        if include_supervision:
            out["supervision"] = {
                "gt": img,
                "lpips_base": np.full((h, w), 0.1, dtype=np.float32),
                "damaged_mask_u8": np.zeros((h, w), dtype=np.uint8),
                "selector_valid_c3_u8": np.ones((h, w), dtype=np.uint8),
                "selector_valid_c5_u8": np.ones((h, w), dtype=np.uint8),
            }
        return out


class _StubSelectorMod:
    """Minimal DI stub for 27B bench sanity in pure orchestrator tests."""

    def __init__(self, *, step0_dclean: float = 0.0001, overfit_pass: bool = True) -> None:
        self.step0_dclean = step0_dclean
        self.overfit_pass = overfit_pass

    def build_mhss_selector(self, *, bias_g: float = -3.0) -> Any:
        import torch

        delta = self.step0_dclean

        class _Tiny(torch.nn.Module):
            def __init__(self_m) -> None:
                super().__init__()
                self_m.p = torch.nn.Parameter(torch.zeros(1))

            def forward(self_m, feats, base_t, src_t, *, tau: float = 0.0):
                pred = (base_t + delta + self_m.p * 0.0).clamp(0.0, 1.0)
                g_eff = torch.full((base_t.shape[0], 1, base_t.shape[2], base_t.shape[3]), 0.05, dtype=torch.float32, device=base_t.device)
                return {"pred": pred, "g_eff": g_eff}

        return _Tiny()

    def build_differentiable_lpips_spatial_fn(self, **kw: Any) -> Any:
        def _fn(pred, gt):
            return (pred - gt).abs().mean(dim=1)

        return _fn

    @staticmethod
    def build_zero_gt_selector_features(inp_b: Mapping[str, Any], *, pool_name: str, device: Any = "cpu") -> Any:
        base_t = inp_b["base_s10"].to(device)
        return base_t, base_t, base_t.unsqueeze(1).repeat(1, 4, 1, 1, 1)

    def run_overfit_16_crops_sanity(self, *args: Any, **kw: Any) -> Dict[str, Any]:
        return {
            **_mk_valid_overfit_16(),
            "passed": self.overfit_pass,
            "total_warmup_supervised_px": 1000,
        }


class _StubDataMod:
    @staticmethod
    def load_dev56_and_locked_splits(manifest_csv: Path, allow_custom_counts: bool = True) -> Dict[str, Any]:
        cal32 = [{"triplet_id": f"cal32_{s}_{k}", "clip_id": f"cal32_{s}_c{k}", "Series_Group_ID": s} for s in sb_orch.DEV_CAL_SERIES for k in range(2)]
        hold24 = [{"triplet_id": f"hold24_{s}_{k}", "clip_id": f"hold24_{s}_c{k}", "Series_Group_ID": s} for s in ("NARUTO_GROUP", "SOLO_LEVELING", "WIND_BREAKER") for k in range(2)]
        return {"cal32": cal32, "hold24": hold24, "manifest_sha256": "abcd" * 16}


class _StubArmsMod:
    @staticmethod
    def build_precheck_v4_models(**kw: Any) -> Dict[str, Any]:
        return {"mock": True}


# --------------------------------------------------------------------------- Test Suite


class TestStageBOrchestrator(unittest.TestCase):
    def test_torch_on_import_false_zero_prod_asserts_and_single_source_constants(self) -> None:
        code = (
            "import sys; "
            f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
            "import scripts.stage_b_mhss; "
            "import scripts.train_eval_stage_b_mhss; "
            "print('TORCH_LOADED=' + str('torch' in sys.modules))"
        )
        proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=True)
        self.assertIn("TORCH_LOADED=False", proc.stdout)

        for fpath in (
            REPO_ROOT / "scripts" / "stage_b_mhss" / "__init__.py",
            REPO_ROOT / "scripts" / "train_eval_stage_b_mhss.py",
        ):
            tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
            asserts = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
            self.assertEqual(asserts, [], f"{fpath.name} must contain 0 assert statements.")

        self.assertEqual(stage_b_pkg.PLAN_DIGEST_LOCKED, sb_orch.PLAN_DIGEST_LOCKED)
        self.assertEqual(sb_orch.DAMAGED_LPIPS_THRESH, v3_metrics.DAMAGED_LPIPS_THRESH)
        self.assertEqual(sb_orch.RECOVERED_REL_DROP, v3_metrics.RECOVERED_REL_DROP)
        self.assertEqual(sb_orch.CLEAN_LPIPS_MAX, v4_oracle.CLEAN_LPIPS_MAX)

    def test_safe_dir_guard_and_official_param_locks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo"
            root.mkdir(parents=True, exist_ok=True)
            for bad in (
                root,
                root / "07_EVAL_RESULTS" / "wf25_precheck_flow_corr_v3",
                root / "07_EVAL_RESULTS" / "wf26_precheck_multiscale_v4",
                root / "05_PATCHES_576_V3_CLEAN",
                root / "06_CHECKPOINTS",
                root / "model",
                root / "val",
                Path("07_EVAL_RESULTS") / ".." / "escape",
            ):
                with self.assertRaises(ValueError):
                    sb_orch._assert_safe_stage_b_dir_local(bad, data_root=root)

            good = root / "07_EVAL_RESULTS" / "wf27_stage_b_mhss"
            self.assertEqual(sb_orch._assert_safe_stage_b_dir_local(good, data_root=root), good.resolve())

            # Official non-mock non-bench locks seed=42 and bootstrap_b=2000
            with self.assertRaises(ValueError):
                sb_orch.run_stage_b_pipeline(stage="full", data_root=root, out_dir=good, cache_dir=root / "cache", dry_run_mock=False, seed=7)
            with self.assertRaises(ValueError):
                sb_orch.run_stage_b_pipeline(stage="loso", data_root=root, out_dir=good, cache_dir=root / "cache", dry_run_mock=False, bootstrap_b=50)

    def test_evaluate_stage_b_decision_mutually_exclusive_and_all_four_claim_statuses(self) -> None:
        base_ok = _mk_summary(rec=0.0, dcln=0.0)
        c5_ok = _mk_summary(rec=0.08, dcln=0.0002)

        # 1) HOLD on NaN/invalid
        d_hold = sb_orch.evaluate_stage_b_decision(
            base_summary=base_ok,
            c3_summary=_mk_summary(rec=0.15, any_nf=True, dec_valid=False),
            c5_summary=c5_ok,
        )
        self.assertEqual(d_hold["verdict"], "HOLD")
        self.assertEqual(d_hold["dual_scale_claim_status"], "HOLD_INVALID")

        # 2) GO even when CI_lo(net_fm) <= 0.0 -> proves NO overlap between GO and STOP!
        d_go = sb_orch.evaluate_stage_b_decision(
            base_summary=base_ok,
            c3_summary=_mk_summary(rec=0.11, dcln=0.0005, nr_passed=True, fm_ci_lo=-0.02),
            c5_summary=c5_ok,
            c3_minus_c5_ci={"mean": 0.03, "ci95_lo": 0.01, "ci95_hi": 0.05, "valid": True},
            c5_is_fallback=False,
        )
        self.assertEqual(d_go["verdict"], "GO")
        self.assertEqual(d_go["dual_scale_claim_status"], "DUAL_SCALE_SUPPORTED")

        # 3) PIVOT in [3%, 10%) with CI_lo(net_fm) > 0 + c5_is_fallback claim guard
        d_pivot = sb_orch.evaluate_stage_b_decision(
            base_summary=base_ok,
            c3_summary=_mk_summary(rec=0.06, dcln=0.0002, nr_passed=True, fm_ci_lo=0.01),
            c5_summary=c5_ok,
            c3_minus_c5_ci={"mean": 0.04, "ci95_lo": 0.02, "ci95_hi": 0.06, "valid": True},
            c5_is_fallback=True,
        )
        self.assertEqual(d_pivot["verdict"], "PIVOT")
        self.assertEqual(d_pivot["dual_scale_claim_status"], "C5_FALLBACK_NO_SOLO_DUAL_SCALE_CLAIM")

        # 4) STOP when [3%, 10%) with CI_lo(net_fm) <= 0 + C5_SUPERIOR_REVIEW_BRANCH
        d_stop_fm = sb_orch.evaluate_stage_b_decision(
            base_summary=base_ok,
            c3_summary=_mk_summary(rec=0.06, dcln=0.0002, nr_passed=True, fm_ci_lo=0.0),
            c5_summary=c5_ok,
            c3_minus_c5_ci={"mean": -0.03, "ci95_lo": -0.05, "ci95_hi": -0.01, "valid": True},
            c5_is_fallback=False,
        )
        self.assertEqual(d_stop_fm["verdict"], "STOP")
        self.assertEqual(d_stop_fm["dual_scale_claim_status"], "C5_SUPERIOR_REVIEW_BRANCH")

        # 5) STOP when < 3% + MULTI_HYPOTHESIS_ONLY_DUAL_SCALE_UNPROVEN
        d_stop_low = sb_orch.evaluate_stage_b_decision(
            base_summary=base_ok,
            c3_summary=_mk_summary(rec=0.02, dcln=0.0001, nr_passed=True, fm_ci_lo=0.02),
            c5_summary=c5_ok,
            c3_minus_c5_ci={"mean": 0.005, "ci95_lo": -0.01, "ci95_hi": 0.02, "valid": True},
            c5_is_fallback=False,
        )
        self.assertEqual(d_stop_low["verdict"], "STOP")
        self.assertEqual(d_stop_low["dual_scale_claim_status"], "MULTI_HYPOTHESIS_ONLY_DUAL_SCALE_UNPROVEN")

        # 6) STOP when safety fails (Δclean > +0.001) even if Rec >= 10%
        d_stop_unsafe = sb_orch.evaluate_stage_b_decision(
            base_summary=base_ok,
            c3_summary=_mk_summary(rec=0.14, dcln=0.0020, nr_passed=True, fm_ci_lo=0.05),
            c5_summary=c5_ok,
            c3_minus_c5_ci={"mean": 0.02, "ci95_lo": 0.01, "ci95_hi": 0.03, "valid": True},
        )
        self.assertEqual(d_stop_unsafe["verdict"], "STOP")

    def test_select_best_oof_config_stop_gate_c5_fallback_and_hold(self) -> None:
        # 1) Stop-gate triggered (< 3% rec) for C3
        grid_low = {
            (1.0, 0.0): _mk_summary(rec=0.02, dcln=0.0005, nr_passed=True),
            (3.0, 0.05): _mk_summary(rec=0.025, dcln=0.0001, nr_passed=True),
        }
        sel_stop = sb_orch.select_best_oof_config(grid_low, allow_fallback=False)
        self.assertEqual(sel_stop["status"], "STOP_LOSO_GATE")
        self.assertFalse(sel_stop["passed_stop_gate"])

        # 2) Deterministic fallback for C5 when all configs fail safety
        grid_unsafe = {
            (1.0, 0.0): _mk_summary(rec=0.08, dcln=0.005, nr_passed=False),
            (3.0, 0.10): _mk_summary(rec=0.05, dcln=0.002, nr_passed=True),
        }
        sel_c5_fb = sb_orch.select_best_oof_config(grid_unsafe, allow_fallback=True)
        self.assertEqual(sel_c5_fb["status"], "FALLBACK_UNSAFE_OOF")
        self.assertTrue(sel_c5_fb["is_fallback"])
        self.assertEqual(sel_c5_fb["selected_lambda_clean"], 3.0)
        self.assertEqual(sel_c5_fb["selected_tau"], 0.10)

        # 3) Fail-closed HOLD on non-finite OOF
        grid_nan = {(1.0, 0.0): _mk_summary(rec=float("nan"), any_nf=True, dec_valid=False)}
        sel_hold = sb_orch.select_best_oof_config(grid_nan, allow_fallback=False)
        self.assertEqual(sel_hold["status"], "HOLD")
        self.assertFalse(sel_hold["valid"])

    def test_stop_loso_gate_and_warmup_zero_px_abort_before_c5_and_hold24(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo"
            out_stop = root / "07_EVAL_RESULTS" / "wf27_stop_loso"
            out_w0 = root / "07_EVAL_RESULTS" / "wf27_warmup0"
            cache_d = root / "cache"

            # Case 1: STOP_LOSO_GATE -> C5 training and hold24 evaluation MUST NEVER be called
            calls: List[str] = []

            def _train_ok(recs, **kw):
                calls.append(f"train:{kw['pool_name']}")
                p = Path(kw["ckpt_path"])
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"stub")
                return {"aborted_hold": False, "ckpt_path": str(p), "total_warmup_supervised_px": 500}

            def _eval_low_rec(ckpt, rows, **kw):
                calls.append(f"eval:{kw['split_label']}:{kw['pool_name']}")
                series_here = sorted({str(r["Series_Group_ID"]) for r in rows})
                base_r = _mk_clip_records(kw["split_label"], "base_s10", series_here, n_rec=0, dcln=0.0)
                tau_r = {
                    float(t): _mk_clip_records(kw["split_label"], f"{kw['pool_name']}_learned", series_here, n_rec=15, n_dmg=1000, dcln=0.0001)
                    for t in kw["tau_values"]
                }
                return {"base_records": base_r, "tau_records": tau_r}

            res_stop = sb_orch.run_stage_b_pipeline(
                stage="full",
                data_root=root,
                cache_dir=cache_d,
                out_dir=out_stop,
                device="cpu",
                dry_run_mock=True,
                bootstrap_b=50,
                bench_steps=2,
                lambda_clean_grid=(1.0,),
                tau_grid=(0.0,),
                cache_mod=_StubCacheMod(),
                selector_mod=_StubSelectorMod(),
                arms_mod=_StubArmsMod(),
                oracle_mod=v4_oracle,
                data_mod=_StubDataMod(),
                metrics_mod=v3_metrics,
                train_run_fn=_train_ok,
                eval_ckpt_fn=_eval_low_rec,
                bench_step_override=lambda mb, acc, csz: {"passed": True, "effective_microbatch": mb, "effective_grad_accum": acc, "effective_crop_size": csz, "sec_per_step": 0.01, "peak_cuda_vram_mib": 0.0},
            )
            self.assertEqual(res_stop["decision"]["verdict"], "STOP_LOSO_GATE")
            self.assertFalse(any("C5" in c for c in calls), f"C5 should NOT run after STOP_LOSO_GATE: {calls}")
            self.assertFalse(any("hold24" in c for c in calls), f"hold24 should NOT open after STOP_LOSO_GATE: {calls}")

            # Case 2: Warm-up 0 supervised pixels -> HOLD immediately!
            calls_w0: List[str] = []

            def _train_w0(recs, **kw):
                calls_w0.append(f"train:{kw['pool_name']}")
                return {"aborted_hold": True, "hold_reason": "zero_supervised_pixels_in_warmup", "total_warmup_supervised_px": 0, "ckpt_path": None}

            res_w0 = sb_orch.run_stage_b_pipeline(
                stage="loso",
                data_root=root,
                cache_dir=cache_d,
                out_dir=out_w0,
                device="cpu",
                dry_run_mock=True,
                bootstrap_b=50,
                lambda_clean_grid=(1.0,),
                tau_grid=(0.0,),
                cache_mod=_StubCacheMod(),
                selector_mod=_StubSelectorMod(),
                arms_mod=_StubArmsMod(),
                oracle_mod=v4_oracle,
                data_mod=_StubDataMod(),
                metrics_mod=v3_metrics,
                train_run_fn=_train_w0,
                eval_ckpt_fn=_eval_low_rec,
            )
            self.assertEqual(res_w0["decision"]["verdict"], "HOLD")
            self.assertIn("zero_supervised_pixels_in_warmup", res_w0["decision"]["reason"])
            self.assertEqual(len(calls_w0), 1)

    def test_e2e_bench_vram_fallback_and_full_mock_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo"
            out_bench = root / "07_EVAL_RESULTS" / "wf27_bench"
            out_full = root / "07_EVAL_RESULTS" / "wf27_full"
            cache_d = root / "cache"

            # 1) Bench with simulated OOM on (2,4,448) -> falls back to (1,8,448) + step0_dclean > 0.0005 -> bias_g = -4.0
            def _oom_first(mb: int, acc: int, csz: int) -> Dict[str, Any]:
                if mb == 2:
                    raise RuntimeError("CUDA out of memory")
                return {
                    "passed": True,
                    "effective_microbatch": mb,
                    "effective_grad_accum": acc,
                    "effective_crop_size": csz,
                    "sec_per_step": 0.05,
                    "peak_cuda_vram_mib": 4200.0,
                }

            b_res = sb_orch.run_stage_b_pipeline(
                stage="bench",
                data_root=root,
                cache_dir=cache_d,
                out_dir=out_bench,
                device="cpu",
                dry_run_mock=True,
                bench_steps=2,
                cache_mod=_StubCacheMod(),
                selector_mod=_StubSelectorMod(step0_dclean=0.0012, overfit_pass=True),
                arms_mod=_StubArmsMod(),
                oracle_mod=v4_oracle,
                data_mod=_StubDataMod(),
                metrics_mod=v3_metrics,
                bench_step_override=_oom_first,
            )
            self.assertEqual(b_res["status"], "BENCH_PASS")
            self.assertEqual(b_res["effective_microbatch"], 1)
            self.assertEqual(b_res["effective_grad_accum"], 8)
            self.assertEqual(b_res["selected_bias_g"], -4.0)
            self.assertIn("supervision_dist", b_res)
            self.assertIn("groupnorm_full_vs_crop_diag", b_res)
            self.assertIn("est_oof_eval_hours", b_res)
            self.assertGreaterEqual(b_res["est_loso_hours"], b_res["est_loso_train_hours"])
            self.assertTrue((out_bench / "stage0_benchmark.json").is_file())
            self.assertTrue((out_bench / "stage0_benchmark.md").is_file())

            # 2) E2E --stage full -> GO + atomic JSON/CSV/MD valid
            def _train_stub(recs, **kw):
                p = Path(kw["ckpt_path"])
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"stub_ckpt")
                return {"aborted_hold": False, "ckpt_path": str(p), "total_warmup_supervised_px": 800}

            def _eval_strong(ckpt, rows, **kw):
                series_here = sorted({str(r["Series_Group_ID"]) for r in rows})
                base_r = _mk_clip_records(kw["split_label"], "base_s10", series_here, n_rec=0, dcln=0.0)
                n_rec = 140 if kw["pool_name"] == "C3" else 90
                tau_r = {
                    float(t): _mk_clip_records(kw["split_label"], f"{kw['pool_name']}_learned", series_here, n_rec=n_rec, n_dmg=1000, dcln=0.0001)
                    for t in kw["tau_values"]
                }
                return {"base_records": base_r, "tau_records": tau_r}

            f_res = sb_orch.run_stage_b_pipeline(
                stage="full",
                data_root=root,
                cache_dir=cache_d,
                out_dir=out_full,
                device="cpu",
                dry_run_mock=True,
                bootstrap_b=50,
                bench_steps=2,
                lambda_clean_grid=(1.0,),
                tau_grid=(0.0, 0.05),
                cache_mod=_StubCacheMod(),
                selector_mod=_StubSelectorMod(step0_dclean=0.0001, overfit_pass=True),
                arms_mod=_StubArmsMod(),
                oracle_mod=v4_oracle,
                data_mod=_StubDataMod(),
                metrics_mod=v3_metrics,
                train_run_fn=_train_stub,
                eval_ckpt_fn=_eval_strong,
                bench_step_override=lambda mb, acc, csz: {"passed": True, "effective_microbatch": mb, "effective_grad_accum": acc, "effective_crop_size": csz, "sec_per_step": 0.02, "peak_cuda_vram_mib": 0.0},
            )
            self.assertEqual(f_res["decision"]["verdict"], "GO")
            self.assertEqual(f_res["decision"]["dual_scale_claim_status"], "DUAL_SCALE_SUPPORTED")
            for fn in ("stage0_benchmark.json", "stage_b_summary.json", "stage_b_per_sample.csv", "stage_b_report.md"):
                self.assertTrue((out_full / fn).is_file(), f"Missing output {fn}")
            parsed = json.loads((out_full / "stage_b_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(parsed["decision"]["verdict"], "GO")

    def test_b1_step0_delta_clean_zero_when_pred_equals_base_and_eval_only_guard(self) -> None:
        """B1 regression: pred == base_s10 -> _measure_step0_delta_clean == 0.0 even if cached lpips_base is shifted.
        Minor 4 regression: --stage eval-only rejects re-opening hold24 when stage_b_summary.json already exists.
        """
        # 1) B1: shifted cache lpips_base (+0.5) must NOT bias _measure_step0_delta_clean when pred == base
        item = _StubCacheMod.load_cache_item(Path("."), {"triplet_id": "t1"}, include_supervision=True)
        item["supervision"]["lpips_base"] = np.full((32, 32), 0.99, dtype=np.float32)  # deliberate huge cache shift
        d_clean = sb_orch._measure_step0_delta_clean(
            [item],
            selector_mod=_StubSelectorMod(step0_dclean=0.0),
            device="cpu",
            dry_run_mock=True,
            bias_g=-3.0,
            margin_px=4,
        )
        self.assertLess(abs(d_clean), 1e-7, f"Expected 0.0 when pred==base, got {d_clean}")

            # 2) Minor 4: eval-only rejects existing stage_b_summary.json with hold24_summaries
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo"
            out_dir = root / "07_EVAL_RESULTS" / "wf27_eval_once"
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "stage_b_summary.json").write_text(
                '{"decision": {"verdict": "GO"}, "hold24_summaries": {"C3_learned": {}}}\n',
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                sb_orch.run_stage_b_pipeline(
                    stage="eval-only",
                    data_root=root,
                    cache_dir=root / "cache",
                    out_dir=out_dir,
                    device="cpu",
                    dry_run_mock=True,
                    cache_mod=_StubCacheMod(),
                    selector_mod=_StubSelectorMod(),
                    arms_mod=_StubArmsMod(),
                    oracle_mod=v4_oracle,
                    data_mod=_StubDataMod(),
                    metrics_mod=v3_metrics,
                )

    def test_audit_r2_loso_bench_gate_hold24_sentinel_and_ckpt_prevalidation(self) -> None:
        """Audit R2 regressions: #612/Veren B1 (BENCH_PASS gate), #614/Claude1 B1/Veren B2 (hold24_opened.json
        blocks full & eval-only but allows full after loso), #615 (prevalidate swapped pool & SHA BEFORE sentinel),
        #616 (strict CI lo<=hi & finite), #617 (dry_run_mock forces cpu)."""
        # #616: inverted CI and NaN upper bound -> HOLD
        base_ok = _mk_summary(rec=0.0, dcln=0.0)
        c5_ok = _mk_summary(rec=0.08, dcln=0.0002)
        c3_nan_hi = _mk_summary(rec=0.12, dcln=0.0002)
        c3_nan_hi["net_flow_miss_ci95"]["ci95_hi"] = float("nan")
        self.assertEqual(
            sb_orch.evaluate_stage_b_decision(base_summary=base_ok, c3_summary=c3_nan_hi, c5_summary=c5_ok)["verdict"],
            "HOLD",
        )
        d_inv = sb_orch.evaluate_stage_b_decision(
            base_summary=base_ok,
            c3_summary=_mk_summary(rec=0.12, dcln=0.0002),
            c5_summary=c5_ok,
            c3_minus_c5_ci={"mean": 0.0, "ci95_lo": 0.5, "ci95_hi": -0.5, "valid": True},
        )
        self.assertEqual(d_inv["verdict"], "HOLD")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo"
            cache_d = root / "cache"
            code_sha = sb_orch._code_files_sha256()

            # #612 / Veren B1: --stage loso non-mock rejects missing, BENCH_FAILED_OVERFIT, dry_run_mock=True, bad code_sha
            out_gate = root / "07_EVAL_RESULTS" / "wf27_gate"
            out_gate.mkdir(parents=True, exist_ok=True)
            fn_p = root / "06_CHECKPOINTS" / "pretrained" / "flownet.pkl"
            fn_p.parent.mkdir(parents=True, exist_ok=True)
            fn_p.write_bytes(b"fake-flownet-weights-for-r2-gate")
            cal4_rows = _StubCacheMod.load_sterile_cal4_train_rows(root)
            cal4_sha = sb_orch._compute_rows_manifest_sha256(cal4_rows)
            gate_kw = dict(
                stage="loso",
                data_root=root,
                cache_dir=cache_d,
                out_dir=out_gate,
                device="cpu",
                dry_run_mock=False,
                seed=42,
                bootstrap_b=2000,
                cache_mod=_StubCacheMod(),
                selector_mod=_StubSelectorMod(),
                arms_mod=_StubArmsMod(),
                oracle_mod=v4_oracle,
                data_mod=_StubDataMod(),
                metrics_mod=v3_metrics,
            )
            with self.assertRaises(ValueError):
                sb_orch.run_stage_b_pipeline(**gate_kw)  # missing stage0_benchmark.json

            for bad_patch in (
                {"status": "BENCH_FAILED_OVERFIT"},
                {"dry_run_mock": True},
                {"code_sha256": {"train_eval_stage_b_mhss.py": "0000"}},
            ):
                b_doc = {
                    "status": "BENCH_PASS",
                    "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                    "dry_run_mock": False,
                    "code_sha256": code_sha,
                    "cal4_manifest_sha256": cal4_sha,
                    "effective_crop_size": 448,
                    "effective_microbatch": 2,
                    "effective_grad_accum": 4,
                    "selected_bias_g": -3.0,
                }
                b_doc.update(bad_patch)
                sb_orch._atomic_write_json(out_gate / "stage0_benchmark.json", b_doc)
                with self.assertRaises(ValueError):
                    sb_orch.run_stage_b_pipeline(**gate_kw)

            # #617: --dry-run-mock with --device cuda forces eff_device == "cpu"
            out_dev = root / "07_EVAL_RESULTS" / "wf27_dev_cpu"
            b_dev = sb_orch.run_stage_b_pipeline(
                stage="bench",
                data_root=root,
                cache_dir=cache_d,
                out_dir=out_dev,
                device="cuda",
                dry_run_mock=True,
                bench_steps=2,
                cache_mod=_StubCacheMod(),
                selector_mod=_StubSelectorMod(),
                arms_mod=_StubArmsMod(),
                oracle_mod=v4_oracle,
                data_mod=_StubDataMod(),
                metrics_mod=v3_metrics,
                bench_step_override=lambda mb, acc, csz: {"passed": True, "effective_microbatch": mb, "effective_grad_accum": acc, "effective_crop_size": csz, "sec_per_step": 0.01, "peak_cuda_vram_mib": 0.0},
            )
            self.assertEqual(b_dev["device"], "cpu")

            # #614 / Claude1 B1 / Veren B2: loso -> full succeeds (not blocked by loso summary),
            # then 2nd full AND eval-only are BOTH blocked by hold24_opened.json!
            out_seq = root / "07_EVAL_RESULTS" / "wf27_seq"

            def _train_stub(recs, **kw):
                p = Path(kw["ckpt_path"])
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(f"ckpt_{kw['pool_name']}".encode("utf-8"))
                return {"aborted_hold": False, "ckpt_path": str(p), "total_warmup_supervised_px": 500}

            def _eval_strong(ckpt, rows, **kw):
                base_r = []
                n_rec = 130 if kw["pool_name"] == "C3" else 90
                tau_r: Dict[float, List[Dict[str, Any]]] = {float(t): [] for t in kw["tau_values"]}
                for r in rows:
                    ser = str(r["Series_Group_ID"])
                    cid = str(r["clip_id"])
                    rb = _mk_clip_records(kw["split_label"], "base_s10", [ser], n_rec=0, dcln=0.0)[0]
                    rb["clip_id"] = cid
                    base_r.append(rb)
                    for t in kw["tau_values"]:
                        rt = _mk_clip_records(kw["split_label"], f"{kw['pool_name']}_learned", [ser], n_rec=n_rec, n_dmg=1000, dcln=0.0001)[0]
                        rt["clip_id"] = cid
                        tau_r[float(t)].append(rt)
                return {"base_records": base_r, "tau_records": tau_r}

            seq_common = dict(
                data_root=root,
                cache_dir=cache_d,
                out_dir=out_seq,
                device="cpu",
                dry_run_mock=True,
                bootstrap_b=50,
                bench_steps=2,
                lambda_clean_grid=(1.0,),
                tau_grid=(0.0,),
                cache_mod=_StubCacheMod(),
                selector_mod=_StubSelectorMod(),
                arms_mod=_StubArmsMod(),
                oracle_mod=v4_oracle,
                data_mod=_StubDataMod(),
                metrics_mod=v3_metrics,
                train_run_fn=_train_stub,
                eval_ckpt_fn=_eval_strong,
                bench_step_override=lambda mb, acc, csz: {"passed": True, "effective_microbatch": mb, "effective_grad_accum": acc, "effective_crop_size": csz, "sec_per_step": 0.01, "peak_cuda_vram_mib": 0.0},
            )
            r_loso = sb_orch.run_stage_b_pipeline(stage="loso", **seq_common)
            self.assertEqual(r_loso["decision"]["verdict"], "LOSO_PASS_READY_FOR_STAGE2")
            self.assertFalse((out_seq / "hold24_opened.json").is_file())
            self.assertTrue(len(r_loso["loso_c3"]["oof_per_series"]) > 0)

            # Full after loso MUST succeed!
            r_full = sb_orch.run_stage_b_pipeline(stage="full", **seq_common)
            self.assertEqual(r_full["decision"]["verdict"], "GO")
            self.assertTrue((out_seq / "hold24_opened.json").is_file())

            # 2nd full AND eval-only MUST both fail with ValueError!
            with self.assertRaises(ValueError):
                sb_orch.run_stage_b_pipeline(stage="full", **seq_common)
            with self.assertRaises(ValueError):
                sb_orch.run_stage_b_pipeline(stage="eval-only", **seq_common)

            # #615: eval-only rejects swapped C3/C5 pool and SHA mismatch BEFORE creating hold24_opened.json!
            import torch

            out_preval = root / "07_EVAL_RESULTS" / "wf27_preval"
            ckpt_dir = out_preval / "checkpoints"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            c3_p = ckpt_dir / "C3_learned_final.pt"
            c5_p = ckpt_dir / "C5_learned_final.pt"
            # Deliberately put pool_name="C5" inside C3 checkpoint!
            torch.save(
                {"plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED, "code_sha256": code_sha, "dry_run_mock": True, "pool_name": "C5", "model_state_dict": {}},
                str(c3_p),
            )
            torch.save(
                {"plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED, "code_sha256": code_sha, "dry_run_mock": True, "pool_name": "C5", "model_state_dict": {}},
                str(c5_p),
            )
            sb_orch._atomic_write_json(
                out_preval / "stage2_refit_meta.json",
                {
                    "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                    "code_sha256": code_sha,
                    "dry_run_mock": True,
                    "dev56_manifest_sha256": "abcd" * 16,
                    "tau_c3": 0.0,
                    "tau_c5": 0.0,
                    "c5_is_fallback": False,
                    "c3_ckpt_sha256": sb_orch._sha256_file(c3_p),
                    "c5_ckpt_sha256": sb_orch._sha256_file(c5_p),
                },
            )
            with self.assertRaises(ValueError):
                sb_orch.run_stage_b_pipeline(
                    stage="eval-only",
                    data_root=root,
                    cache_dir=cache_d,
                    out_dir=out_preval,
                    device="cpu",
                    dry_run_mock=True,
                    cache_mod=_StubCacheMod(),
                    selector_mod=_StubSelectorMod(),
                    arms_mod=_StubArmsMod(),
                    oracle_mod=v4_oracle,
                    data_mod=_StubDataMod(),
                    metrics_mod=v3_metrics,
                )
            self.assertFalse(
                (out_preval / "hold24_opened.json").is_file(),
                "hold24_opened.json MUST NOT be created when checkpoint prevalidation fails!",
            )

    def test_audit_r2_groupnorm_trained_diag_and_nonfinite_valueerror_to_hold(self) -> None:
        """Audit R2 regressions: GroupNorm diag with trained non-zero model + non-finite ValueError -> HOLD."""
        import torch
        from scripts.stage_b_mhss import selector_and_loss as real_sel

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # 1) Trained non-zero weights (varied across channels so ChannelLayerNorm2d is non-degenerate at border)
            model = real_sel.build_mhss_selector(bias_g=-1.0)
            torch.manual_seed(7)
            with torch.no_grad():
                for p in model.parameters():
                    p.normal_(0.0, 0.05)
            ckpt_p = td_p / "trained_overfit.pt"
            torch.save(
                {
                    "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                    "selector_arch_version": sb_orch.SELECTOR_ARCH_VERSION,
                    "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
                        "res_block_scale": sb_orch.RES_BLOCK_SCALE,
                        "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
                    "model_state_dict": model.state_dict(),
                },
                str(ckpt_p),
            )

            rng = np.random.default_rng(7)
            fh, fw = 64, 64
            full_inp = {
                "img_a": rng.uniform(0.0, 1.0, (fh, fw, 3)).astype(np.float32),
                "img_c": rng.uniform(0.0, 1.0, (fh, fw, 3)).astype(np.float32),
                "base_s10": rng.uniform(0.0, 1.0, (fh, fw, 3)).astype(np.float32),
                "w0_s10": rng.uniform(0.0, 1.0, (fh, fw, 3)).astype(np.float32),
                "w1_s10": rng.uniform(0.0, 1.0, (fh, fw, 3)).astype(np.float32),
                "w0_c4b": rng.uniform(0.0, 1.0, (fh, fw, 3)).astype(np.float32),
                "w1_c4b": rng.uniform(0.0, 1.0, (fh, fw, 3)).astype(np.float32),
                "mask_s10": np.full((fh, fw), 0.5, dtype=np.float32),
                "mask_c4b": np.full((fh, fw), 0.5, dtype=np.float32),
                "flow_s10": rng.normal(0.0, 3.0, (4, fh, fw)).astype(np.float32),
                "flow_c4b": rng.normal(0.0, 3.0, (4, fh, fw)).astype(np.float32),
            }
            # Make right half bright vs left half dark so border/context differs between full and crop
            full_inp["base_s10"][:, 32:, :] = 1.0
            full_inp["base_s10"][:, :32, :] = 0.05
            gn = sb_orch._measure_groupnorm_full_vs_crop_diag(
                [],
                selector_mod=real_sel,
                device="cpu",
                bias_g=-1.0,
                trained_state_path=ckpt_p,
                full_frame_inputs_0gt=full_inp,
                crop_origin_yx=(0, 0),
                crop_size=32,
                dry_run_mock=True,
            )
            self.assertTrue(gn["available"])
            self.assertTrue(gn["used_trained_checkpoint"])
            self.assertGreater(gn["max_abs_pred_diff"], 0.0)

            # 2) Non-finite ValueError inside compute_stage_b_losses -> clean aborted_hold=True (NOT uncaught crash)
            class _NanRaisingSel(_StubSelectorMod):
                @staticmethod
                def build_mhss_selector(bias_g: float = -3.0) -> Any:
                    return real_sel.build_mhss_selector(bias_g=bias_g)

                @staticmethod
                def build_zero_gt_selector_features(inp_b, **kw):
                    return real_sel.build_zero_gt_selector_features(inp_b, **kw)

                @staticmethod
                def compute_stage_b_losses(*args, **kwargs):
                    raise ValueError("total_loss mengandung NaN/Inf (non-finite)!")

            class _MiniCache(_StubCacheMod):
                @staticmethod
                def build_series_balanced_sample_weights(recs):
                    return np.full(len(recs), 1.0 / len(recs), dtype=np.float64)

            tr_res = sb_orch._train_single_selector_run(
                [{"triplet_id": "t1", "clip_id": "c1", "series": "AKUDAMA_DRIVE"}],
                cache_dir=td_p,
                cache_mod=_MiniCache(),
                selector_mod=_NanRaisingSel(),
                pool_name="C3",
                lambda_clean=1.0,
                bias_g=-3.0,
                crop_size=32,
                microbatch=1,
                grad_accum=1,
                warmup_epochs=1,
                main_epochs=1,
                device="cpu",
                dry_run_mock=True,
                seed=42,
                ckpt_path=td_p / "out.pt",
                code_sha256={"a": "b"},
            )
            self.assertTrue(tr_res["aborted_hold"])
            self.assertEqual(tr_res["hold_reason"], "nonfinite_loss_in_warmup")

    def test_select_stratified_bench_rows_prioritizes_unique_clips_and_fallback(self) -> None:
        """Wave 455 micro-fix: Pass 1 prioritizes unique clip_id per series; Pass 2 fills unseen triplets if < n clips."""
        # Case 1: >= 4 unique clips per series, multiple triplets per clip -> must pick 16 unique clip_ids (4 per series)
        rows_many = []
        for ser in sb_orch.DEV_CAL_SERIES:
            for c_idx in range(5):
                cid = f"{ser}_clip{c_idx:02d}"
                for t_idx in range(3):
                    rows_many.append(
                        {
                            "Series_Group_ID": ser,
                            "clip_id": cid,
                            "triplet_id": f"{cid}_t{t_idx:03d}",
                        }
                    )
        picked = sb_orch._select_stratified_bench_rows(rows_many, n=16)
        self.assertEqual(len(picked), 16)
        self.assertEqual(len({r["triplet_id"] for r in picked}), 16)
        self.assertEqual(len({r["clip_id"] for r in picked}), 16)
        for ser in sb_orch.DEV_CAL_SERIES:
            ser_rows = [r for r in picked if r["Series_Group_ID"] == ser]
            self.assertEqual(len(ser_rows), 4)
            self.assertEqual(len({r["clip_id"] for r in ser_rows}), 4)

        # Case 2: only 2 unique clips per series (8 total unique clips) -> Pass 1 covers all 8 unique clips, Pass 2 fills to 16
        rows_few = []
        for ser in sb_orch.DEV_CAL_SERIES:
            for c_idx in range(2):
                cid = f"{ser}_c{c_idx}"
                for t_idx in range(4):
                    rows_few.append(
                        {
                            "Series_Group_ID": ser,
                            "clip_id": cid,
                            "triplet_id": f"{cid}_t{t_idx:03d}",
                        }
                    )
        picked_fb = sb_orch._select_stratified_bench_rows(rows_few, n=16)
        self.assertEqual(len(picked_fb), 16)
        self.assertEqual(len({r["triplet_id"] for r in picked_fb}), 16)
        self.assertEqual(len({r["clip_id"] for r in picked_fb[:8]}), 8)
        self.assertEqual(len({r["clip_id"] for r in picked_fb}), 8)

    def test_bench_fails_closed_on_s10_v3_vs_v4_parity_mismatch(self) -> None:
        """Wave 455 micro-fix: s10_v3_vs_v4_parity available=True & passed=False MUST set BENCH_FAILED_S10_PARITY."""
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_dir = root / "07_EVAL_RESULTS" / "wf27_s10_fail"
            cache_d = root / "cache"
            cache_d.mkdir(parents=True, exist_ok=True)

            bad_probe = {
                "eval_1clip_sec": 0.05,
                "eval_1clip_peak_vram_mib": 0.0,
                "s10_v3_vs_v4_parity": {
                    "available": True,
                    "max_abs_diffs": {"pred": 0.25, "w0": 0.0},
                    "passed": False,
                },
                "full_inputs_0gt": None,
            }
            with mock.patch.object(sb_orch, "_run_stage0_eval_and_s10_parity_probe", return_value=bad_probe):
                res = sb_orch.run_stage_b_pipeline(
                    stage="bench",
                    data_root=root,
                    cache_dir=cache_d,
                    out_dir=out_dir,
                    device="cpu",
                    dry_run_mock=True,
                    bench_steps=2,
                    cache_mod=_StubCacheMod(),
                    selector_mod=_StubSelectorMod(),
                    arms_mod=_StubArmsMod(),
                    oracle_mod=v4_oracle,
                    data_mod=_StubDataMod(),
                    metrics_mod=v3_metrics,
                    bench_step_override=lambda mb, acc, csz: {
                        "passed": True,
                        "effective_microbatch": mb,
                        "effective_grad_accum": acc,
                        "effective_crop_size": csz,
                        "sec_per_step": 0.01,
                        "peak_cuda_vram_mib": 0.0,
                    },
                )
            self.assertEqual(res["status"], "BENCH_FAILED_S10_PARITY")
            bench_json = json.loads((out_dir / "stage0_benchmark.json").read_text(encoding="utf-8"))
            self.assertEqual(bench_json["status"], "BENCH_FAILED_S10_PARITY")
            self.assertFalse(bench_json["s10_v3_vs_v4_parity"]["passed"])

            # Gate MUST block --stage loso when stage0_benchmark.json has BENCH_FAILED_S10_PARITY
            with self.assertRaises(ValueError):
                sb_orch.run_stage_b_pipeline(
                    stage="loso",
                    data_root=root,
                    cache_dir=cache_d,
                    out_dir=out_dir,
                    device="cpu",
                    dry_run_mock=True,
                    cache_mod=_StubCacheMod(),
                    selector_mod=_StubSelectorMod(),
                    arms_mod=_StubArmsMod(),
                    oracle_mod=v4_oracle,
                    data_mod=_StubDataMod(),
                    metrics_mod=v3_metrics,
                )

    def test_r3_623_m6_strict_state_dict_finite_and_eval_models_before_sentinel(self) -> None:
        """Audit R3 #623 & Veren M6: empty/NaN model_state_dict rejected & eval_models load failure does NOT lock hold24."""
        import torch
        from scripts.stage_b_mhss import selector_and_loss as real_sel

        code_sha = sb_orch._code_files_sha256()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cache_d = root / "cache"
            cache_d.mkdir(parents=True, exist_ok=True)
            splits = _StubDataMod.load_dev56_and_locked_splits(root / "dummy.csv", allow_custom_counts=True)
            dev56_sha = str(splits["manifest_sha256"])

            def _write_pair(out_p: Path, sd_c3: Any, sd_c5: Any) -> None:
                ckpt_d = out_p / "checkpoints"
                ckpt_d.mkdir(parents=True, exist_ok=True)
                c3_p = ckpt_d / "C3_learned_final.pt"
                c5_p = ckpt_d / "C5_learned_final.pt"
                cpu_det = sb_orch._configure_stage_b_cuda_determinism_safe(None, "cpu", dry_run_mock=True)
                torch.save(
                    {
                        "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                        "selector_arch_version": sb_orch.SELECTOR_ARCH_VERSION,
                        "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
                        "res_block_scale": sb_orch.RES_BLOCK_SCALE,
                        "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
                        "code_sha256": code_sha,
                        "flownet_sha256": "dry_run_mock",
                        "cuda_determinism": cpu_det,
                        "dry_run_mock": True,
                        "pool_name": "C3",
                        "bias_g": -3.0,
                        "model_state_dict": sd_c3,
                    },
                    str(c3_p),
                )
                torch.save(
                    {
                        "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                        "selector_arch_version": sb_orch.SELECTOR_ARCH_VERSION,
                        "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
                        "res_block_scale": sb_orch.RES_BLOCK_SCALE,
                        "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
                        "code_sha256": code_sha,
                        "flownet_sha256": "dry_run_mock",
                        "cuda_determinism": cpu_det,
                        "dry_run_mock": True,
                        "pool_name": "C5",
                        "bias_g": -3.0,
                        "model_state_dict": sd_c5,
                    },
                    str(c5_p),
                )
                sb_orch._atomic_write_json(
                    out_p / "stage2_refit_meta.json",
                    {
                        "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                        "selector_arch_version": sb_orch.SELECTOR_ARCH_VERSION,
                        "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
                        "res_block_scale": sb_orch.RES_BLOCK_SCALE,
                        "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
                        "code_sha256": code_sha,
                        "flownet_sha256": "dry_run_mock",
                        "cuda_determinism": cpu_det,
                        "dry_run_mock": True,
                        "dev56_manifest_sha256": dev56_sha,
                        "tau_c3": 0.0,
                        "tau_c5": 0.0,
                        "c5_is_fallback": False,
                        "c3_ckpt_sha256": sb_orch._sha256_file(c3_p),
                        "c5_ckpt_sha256": sb_orch._sha256_file(c5_p),
                    },
                )

            # 1) Empty model_state_dict -> ValueError BEFORE sentinel
            out_empty = root / "07_EVAL_RESULTS" / "wf27_r3_empty_sd"
            _write_pair(out_empty, {}, {})
            with self.assertRaises(ValueError):
                sb_orch.run_stage_b_pipeline(
                    stage="eval-only",
                    data_root=root,
                    cache_dir=cache_d,
                    out_dir=out_empty,
                    device="cpu",
                    dry_run_mock=True,
                    cache_mod=_StubCacheMod(),
                    selector_mod=real_sel,
                    arms_mod=_StubArmsMod(),
                    oracle_mod=v4_oracle,
                    data_mod=_StubDataMod(),
                    metrics_mod=v3_metrics,
                )
            self.assertFalse((out_empty / "hold24_opened.json").is_file())

            # 2) NaN weight in model_state_dict -> ValueError BEFORE sentinel
            valid_sd = real_sel.build_mhss_selector(bias_g=-3.0).state_dict()
            nan_sd = {k: v.clone() for k, v in valid_sd.items()}
            first_k = next(iter(nan_sd))
            nan_sd[first_k] = nan_sd[first_k].float()
            nan_sd[first_k].fill_(float("nan"))
            out_nan = root / "07_EVAL_RESULTS" / "wf27_r3_nan_sd"
            _write_pair(out_nan, nan_sd, valid_sd)
            with self.assertRaises(ValueError):
                sb_orch.run_stage_b_pipeline(
                    stage="eval-only",
                    data_root=root,
                    cache_dir=cache_d,
                    out_dir=out_nan,
                    device="cpu",
                    dry_run_mock=True,
                    cache_mod=_StubCacheMod(),
                    selector_mod=real_sel,
                    arms_mod=_StubArmsMod(),
                    oracle_mod=v4_oracle,
                    data_mod=_StubDataMod(),
                    metrics_mod=v3_metrics,
                )
            self.assertFalse((out_nan / "hold24_opened.json").is_file())

            # 3) Veren M6: valid checkpoints, but build_precheck_v4_models fails -> hold24_opened.json MUST NOT exist!
            class _FailingArmsMod(_StubArmsMod):
                @staticmethod
                def build_precheck_v4_models(**kw):
                    raise RuntimeError("simulated eval model load failure")

            out_m6 = root / "07_EVAL_RESULTS" / "wf27_r3_m6"
            _write_pair(out_m6, valid_sd, valid_sd)
            with self.assertRaises(RuntimeError):
                sb_orch.run_stage_b_pipeline(
                    stage="eval-only",
                    data_root=root,
                    cache_dir=cache_d,
                    out_dir=out_m6,
                    device="cpu",
                    dry_run_mock=True,
                    cache_mod=_StubCacheMod(),
                    selector_mod=real_sel,
                    arms_mod=_FailingArmsMod(),
                    oracle_mod=v4_oracle,
                    data_mod=_StubDataMod(),
                    metrics_mod=v3_metrics,
                )
            self.assertFalse((out_m6 / "hold24_opened.json").is_file())

    def test_r3_624_m3_protocol_locks_on_bench_and_loso_gate(self) -> None:
        """Audit R3 #624 & Claude1 M3: non-mock bench locks seed/steps/crop; non-mock loso rejects (1,1,128) & cpu!=cuda."""
        code_sha = sb_orch._code_files_sha256()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cache_d = root / "cache"
            cache_d.mkdir(parents=True, exist_ok=True)
            out_dir = root / "07_EVAL_RESULTS" / "wf27_r3_proto"
            out_dir.mkdir(parents=True, exist_ok=True)

            # Non-mock --stage bench rejects seed != 42, bench_steps != 100, crop_size != 448
            for bad_kw in (
                {"seed": 7},
                {"bench_steps": 10},
                {"crop_size": 256},
                {"microbatch_size": 1, "grad_accum": 1, "crop_size": 128},
            ):
                kw = {
                    "stage": "bench",
                    "data_root": root,
                    "cache_dir": cache_d,
                    "out_dir": out_dir,
                    "device": "cpu",
                    "dry_run_mock": False,
                    "seed": 42,
                    "bench_steps": 100,
                    "crop_size": 448,
                    "microbatch_size": 2,
                    "grad_accum": 4,
                    **bad_kw,
                }
                with self.assertRaises(ValueError):
                    sb_orch.run_stage_b_pipeline(**kw)

            # Non-mock _validate_stage0_benchmark_gate rejects (1, 1, 128) and device mismatch (cpu vs cuda)
            bench_p = out_dir / "stage0_benchmark.json"
            base_bench = {
                "status": "BENCH_PASS",
                "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                "selector_arch_version": sb_orch.SELECTOR_ARCH_VERSION,
                "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
                        "res_block_scale": sb_orch.RES_BLOCK_SCALE,
                        "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
                "dry_run_mock": False,
                "code_sha256": code_sha,
                "flownet_sha256": "a1b2c3d4" * 8,
                "cal4_manifest_sha256": "deadbeef" * 8,
                "device": "cuda",
                "seed": 42,
                "bench_steps": 100,
                "actual_opt_steps": 100,
                "effective_microbatch": 2,
                "effective_grad_accum": 4,
                "effective_crop_size": 448,
                "selected_bias_g": -3.0,
                "peak_cuda_vram_mib": 4200.0,
                "eval_2clip_peak_vram_mib": 5100.0,
                "crop_full_invariance_diag": _mk_valid_invariance_diag(),
                "overfit_16": _mk_valid_overfit_16(),
            }
            # Valid passes
            sb_orch._atomic_write_json(bench_p, base_bench)
            ok_b = sb_orch._validate_stage0_benchmark_gate(
                bench_p,
                dry_run_mock=False,
                code_sha256=code_sha,
                cal4_manifest_sha256="deadbeef" * 8,
                expected_device="cuda",
            )
            self.assertEqual(ok_b["status"], "BENCH_PASS")

            # (1, 1, 128) rejected
            sb_orch._atomic_write_json(
                bench_p,
                {**base_bench, "effective_microbatch": 1, "effective_grad_accum": 1, "effective_crop_size": 128},
            )
            with self.assertRaises(ValueError):
                sb_orch._validate_stage0_benchmark_gate(
                    bench_p,
                    dry_run_mock=False,
                    code_sha256=code_sha,
                    cal4_manifest_sha256="deadbeef" * 8,
                    expected_device="cuda",
                )

            # device="cpu" when expected_device="cuda" rejected
            sb_orch._atomic_write_json(bench_p, {**base_bench, "device": "cpu", "peak_cuda_vram_mib": 0.0})
            with self.assertRaises(ValueError):
                sb_orch._validate_stage0_benchmark_gate(
                    bench_p,
                    dry_run_mock=False,
                    code_sha256=code_sha,
                    cal4_manifest_sha256="deadbeef" * 8,
                    expected_device="cuda",
                )

    def test_r3_625_strict_bool_ci_and_summary_flags(self) -> None:
        """Audit R3 #625: string 'false' on CI valid or non-bool summary flags MUST produce HOLD, never GO."""
        base_s = _mk_summary(rec=0.0, dcln=0.0, fm_ci_lo=0.0)
        c3_bad_ci = _mk_summary(rec=0.14, dcln=0.0002, fm_ci_lo=0.02)
        c3_bad_ci["net_flow_miss_ci95"]["valid"] = "false"
        d1 = sb_orch.evaluate_stage_b_decision(base_summary=base_s, c3_summary=c3_bad_ci)
        self.assertEqual(d1["verdict"], "HOLD")
        self.assertIn("invalid_c3_net_flow_miss_ci95", d1["hold_reasons"])

        c3_bad_nr = _mk_summary(rec=0.14, dcln=0.0002, fm_ci_lo=0.02)
        c3_bad_nr["non_regression_vs_base"]["any_invalid"] = "false"
        d2 = sb_orch.evaluate_stage_b_decision(base_summary=base_s, c3_summary=c3_bad_nr)
        self.assertEqual(d2["verdict"], "HOLD")

        oof_bad = _mk_summary(rec=0.12, dcln=0.0002, fm_ci_lo=0.02)
        oof_bad["decisive_valid"] = "true"
        sel = sb_orch.select_best_oof_config({(1.0, 0.0): oof_bad})
        self.assertEqual(sel["status"], "HOLD")

    def test_r3_627_s10_parity_unavailable_fails_nonmock_and_5key_strict(self) -> None:
        """Audit R3 #627: non-mock s10 available=False -> BENCH_FAILED_S10_PARITY; missing 1 of 5 keys -> passed=False."""
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_dir = root / "07_EVAL_RESULTS" / "wf27_r3_s10_nonmock"
            cache_d = root / "cache"
            cache_d.mkdir(parents=True, exist_ok=True)
            fn_p = root / "06_CHECKPOINTS" / "pretrained" / "flownet.pkl"
            fn_p.parent.mkdir(parents=True, exist_ok=True)
            fn_p.write_bytes(b"fake-flownet-weights-for-r3-627")

            unavail_probe = {
                "eval_1clip_sec": 0.05,
                "eval_1clip_peak_vram_mib": 0.0,
                "eval_2clip_peak_vram_mib": 0.0,
                "s10_v3_vs_v4_parity": {"available": False, "passed": False},
                "full_inputs_0gt": None,
            }
            with mock.patch.object(sb_orch, "_run_stage0_eval_and_s10_parity_probe", return_value=unavail_probe):
                res = sb_orch.run_stage_b_pipeline(
                    stage="bench",
                    data_root=root,
                    cache_dir=cache_d,
                    out_dir=out_dir,
                    device="cpu",
                    dry_run_mock=False,
                    seed=42,
                    bench_steps=100,
                    crop_size=448,
                    microbatch_size=2,
                    grad_accum=4,
                    cache_mod=_StubCacheMod(),
                    selector_mod=_StubSelectorMod(),
                    arms_mod=_StubArmsMod(),
                    oracle_mod=v4_oracle,
                    data_mod=_StubDataMod(),
                    metrics_mod=v3_metrics,
                    bench_step_override=lambda mb, acc, csz: {
                        "passed": True,
                        "effective_microbatch": mb,
                        "effective_grad_accum": acc,
                        "effective_crop_size": csz,
                        "sec_per_step": 0.01,
                        "peak_cuda_vram_mib": 0.0,
                    },
                )
            self.assertEqual(res["status"], "BENCH_FAILED_S10_PARITY")

    def test_r3_628_n1_vram_budget_cap_and_oom_weakref_release(self) -> None:
        """Audit R3 #628 & N1: >7600 MiB triggers fallback -> BENCH_FAILED_VRAM; OOM attempt model freed before retry."""
        import weakref
        from scripts.stage_b_mhss import selector_and_loss as real_sel

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_dir = root / "07_EVAL_RESULTS" / "wf27_r3_vram_fail"
            cache_d = root / "cache"
            cache_d.mkdir(parents=True, exist_ok=True)

            # 1) All fallback configs report 8100 MiB (> 7600 MiB) -> BENCH_FAILED_VRAM written to JSON
            res = sb_orch.run_stage_b_pipeline(
                stage="bench",
                data_root=root,
                cache_dir=cache_d,
                out_dir=out_dir,
                device="cpu",
                dry_run_mock=True,
                bench_steps=2,
                cache_mod=_StubCacheMod(),
                selector_mod=_StubSelectorMod(),
                arms_mod=_StubArmsMod(),
                oracle_mod=v4_oracle,
                data_mod=_StubDataMod(),
                metrics_mod=v3_metrics,
                bench_step_override=lambda mb, acc, csz: {
                    "passed": True,
                    "effective_microbatch": mb,
                    "effective_grad_accum": acc,
                    "effective_crop_size": csz,
                    "sec_per_step": 0.05,
                    "peak_cuda_vram_mib": 8100.0,
                },
            )
            self.assertEqual(res["status"], "BENCH_FAILED_VRAM")
            self.assertEqual(len(res["vram_attempts"]), 3)
            self.assertTrue(all(a["status"] == "vram_budget_exceeded" for a in res["vram_attempts"]))
            disk_j = json.loads((out_dir / "stage0_benchmark.json").read_text(encoding="utf-8"))
            self.assertEqual(disk_j["status"], "BENCH_FAILED_VRAM")

            # 2) #628: weakref of OOM attempt 1 model MUST be dead before attempt 2 builds its model!
            model_refs: List[Any] = []
            prev_alive_on_retry: List[bool] = []
            call_count = {"n": 0}

            class _OomOnceSel:
                @staticmethod
                def build_mhss_selector(bias_g: float = -3.0) -> Any:
                    if model_refs:
                        prev_alive_on_retry.append(model_refs[-1]() is not None)
                    m = real_sel.build_mhss_selector(bias_g=bias_g)
                    model_refs.append(weakref.ref(m))
                    return m

                @staticmethod
                def build_differentiable_lpips_spatial_fn(**kw):
                    return real_sel.build_differentiable_lpips_spatial_fn(device="cpu", dry_run_mock=True)

                @staticmethod
                def build_zero_gt_selector_features(inp_b, **kw):
                    return real_sel.build_zero_gt_selector_features(inp_b, **kw)

                @staticmethod
                def compute_stage_b_losses(out, *args, **kwargs):
                    call_count["n"] += 1
                    if call_count["n"] == 1:
                        raise RuntimeError("CUDA out of memory (simulated)")
                    return {"total_loss": out["pred"].mean() * 0.0 + out["g_eff"].mean()}

            dummy_items = [_StubCacheMod.load_cache_item(cache_d, {}, include_supervision=True) for _ in range(4)]
            vb = sb_orch._run_100_step_vram_benchmark(
                dummy_items,
                selector_mod=_OomOnceSel(),
                device="cpu",
                dry_run_mock=True,
                bias_g=-3.0,
                initial_crop_size=32,
                initial_microbatch=2,
                initial_grad_accum=2,
                n_steps=1,
                seed=42,
            )
            self.assertTrue(vb["passed"])
            self.assertEqual(vb["effective_microbatch"], 1)
            self.assertEqual(prev_alive_on_retry, [False], "Attempt 1 model MUST be freed before attempt 2!")

    def test_r3_m1_629_m2_sentinel_all_stages_fail_fast_and_hdd_eta(self) -> None:
        """Audit R3 M1/#629/M2: sentinel blocks bench/loso; parity failure fail-fasts & invalidates stale BENCH_PASS; HDD ETA reported."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cache_d = root / "cache"
            cache_d.mkdir(parents=True, exist_ok=True)
            out_dir = root / "07_EVAL_RESULTS" / "wf27_r3_ff"
            out_dir.mkdir(parents=True, exist_ok=True)

            # 1) Normal bench reports avg_crop_npz_mib and est_hdd_cold_io_hours_at_95mibs
            res_ok = sb_orch.run_stage_b_pipeline(
                stage="bench",
                data_root=root,
                cache_dir=cache_d,
                out_dir=out_dir,
                device="cpu",
                dry_run_mock=True,
                bench_steps=2,
                cache_mod=_StubCacheMod(),
                selector_mod=_StubSelectorMod(),
                arms_mod=_StubArmsMod(),
                oracle_mod=v4_oracle,
                data_mod=_StubDataMod(),
                metrics_mod=v3_metrics,
                bench_step_override=lambda mb, acc, csz: {
                    "passed": True,
                    "effective_microbatch": mb,
                    "effective_grad_accum": acc,
                    "effective_crop_size": csz,
                    "sec_per_step": 0.01,
                    "peak_cuda_vram_mib": 0.0,
                },
            )
            self.assertEqual(res_ok["status"], "BENCH_PASS")
            self.assertIn("avg_crop_npz_mib", res_ok)
            self.assertIn("est_hdd_cold_io_hours_at_95mibs", res_ok)
            self.assertIn("eval_2clip_peak_vram_mib", res_ok)

            # 2) #629: parity failure fail-fasts WITHOUT running overfit AND overwrites stale BENCH_PASS
            overfit_called = {"flag": False}

            class _BadParityCache(_StubCacheMod):
                @staticmethod
                def verify_cache_fp16_vs_fp32_parity(*args, **kwargs):
                    return {"passed": False, "max_abs_diff": 0.5}

            class _SpySel(_StubSelectorMod):
                @staticmethod
                def run_overfit_16_crops_sanity(*args, **kwargs):
                    overfit_called["flag"] = True
                    return _StubSelectorMod.run_overfit_16_crops_sanity(*args, **kwargs)

            res_ff = sb_orch.run_stage_b_pipeline(
                stage="bench",
                data_root=root,
                cache_dir=cache_d,
                out_dir=out_dir,
                device="cpu",
                dry_run_mock=True,
                bench_steps=2,
                cache_mod=_BadParityCache(),
                selector_mod=_SpySel(),
                arms_mod=_StubArmsMod(),
                oracle_mod=v4_oracle,
                data_mod=_StubDataMod(),
                metrics_mod=v3_metrics,
            )
            self.assertEqual(res_ff["status"], "BENCH_FAILED_PARITY")
            self.assertFalse(overfit_called["flag"], "Overfit MUST NOT run when parity fails!")
            disk_j = json.loads((out_dir / "stage0_benchmark.json").read_text(encoding="utf-8"))
            self.assertEqual(disk_j["status"], "BENCH_FAILED_PARITY")

            # 3) Claude1 M1: once hold24_opened.json exists, BOTH --stage bench and --stage loso MUST fail-closed!
            sb_orch._create_hold24_opened_sentinel_exclusive(out_dir, {"opened": True})
            for blocked_stage in ("bench", "loso"):
                with self.assertRaises(ValueError):
                    sb_orch.run_stage_b_pipeline(
                        stage=blocked_stage,
                        data_root=root,
                        cache_dir=cache_d,
                        out_dir=out_dir,
                        device="cpu",
                        dry_run_mock=True,
                        cache_mod=_StubCacheMod(),
                        selector_mod=_StubSelectorMod(),
                        arms_mod=_StubArmsMod(),
                        oracle_mod=v4_oracle,
                        data_mod=_StubDataMod(),
                        metrics_mod=v3_metrics,
                    )

    def test_r3_wave459_real_arms_metrics_e2e_bench_mock(self) -> None:
        """Wave 459 regression: E2E --stage bench dry_run_mock with REAL multiscale_arms & metrics_g1_v3 (no stub)."""
        from scripts.precheck_v4 import multiscale_arms as real_arms

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            cache_d = td_p / "cache_real_e2e"
            out_d = td_p / "out_real_e2e"
            res = sb_orch.run_stage_b_pipeline(
                stage="bench",
                data_root=sb_orch.DEFAULT_DATA_ROOT,
                cache_dir=cache_d,
                out_dir=out_d,
                device="cpu",
                dry_run_mock=True,
                crop_size=64,
                bench_steps=2,
                arms_mod=real_arms,
                metrics_mod=v3_metrics,
            )
            self.assertEqual(res["status"], "BENCH_PASS")
            self.assertEqual(res["n_bench_triplets"], 16)
            self.assertTrue((out_d / "stage0_benchmark.json").is_file())
            self.assertTrue(res["s10_v3_vs_v4_parity"]["available"])
            self.assertTrue(res["s10_v3_vs_v4_parity"]["passed"])

    def test_r3_wave461_peak_cuda_vram_uses_max_reserved_and_allocated(self) -> None:
        """Wave 461 R3-1 regression: _peak_cuda_vram_mib uses max(reserved, allocated) so 7900 MiB reserved trips 7600 cap."""
        from types import SimpleNamespace
        from unittest import mock

        mib = 1024 * 1024
        fake_cuda = SimpleNamespace(
            is_available=lambda: True,
            max_memory_allocated=lambda: 7000 * mib,
            max_memory_reserved=lambda: 7900 * mib,
        )
        fake_torch = SimpleNamespace(cuda=fake_cuda)
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            peak = sb_orch._peak_cuda_vram_mib("cuda")
        self.assertAlmostEqual(peak, 7900.0, places=4)
        self.assertGreater(peak, sb_orch.MAX_CUDA_VRAM_MIB)

    def test_r4_631_amp_zero_opt_steps_fails_and_retry_recovers(self) -> None:
        """Audit R4 #631: GradScaler skipping all opt.step() -> BENCH_FAILED_NONFINITE (actual=0); 2 skips recovers; train skip limit -> HOLD."""
        from contextlib import nullcontext
        from unittest import mock
        import torch
        from scripts.stage_b_mhss import selector_and_loss as real_sel

        class _DiffSel:
            @staticmethod
            def build_mhss_selector(bias_g: float = -3.0) -> Any:
                return real_sel.build_mhss_selector(bias_g=bias_g)

            @staticmethod
            def build_differentiable_lpips_spatial_fn(**kw):
                return real_sel.build_differentiable_lpips_spatial_fn(device="cpu", dry_run_mock=True)

            @staticmethod
            def build_zero_gt_selector_features(inp_b, **kw):
                kw = dict(kw)
                kw["device"] = "cpu"
                return real_sel.build_zero_gt_selector_features(inp_b, **kw)

            @staticmethod
            def compute_stage_b_losses(out, *args, **kwargs):
                return {"total_loss": out["pred"].mean() * 0.0 + out["g_eff"].mean(), "n_selector_supervised_px": 10}

        with tempfile.TemporaryDirectory() as td:
            cache_d = Path(td)
            dummy_items = [_StubCacheMod.load_cache_item(cache_d, {}, include_supervision=True) for _ in range(4)]

            # 1) Mock GradScaler skipping ALL opt.step() -> BENCH_FAILED_NONFINITE, actual_opt_steps=0
            class _SkipAllScaler:
                def __init__(self, *a, **kw):
                    pass

                def scale(self, loss):
                    return loss

                def unscale_(self, opt):
                    pass

                def step(self, opt):
                    # Simulates GradScaler skipping opt.step() on inf/nan grads
                    return None

                def update(self):
                    pass

            with mock.patch.object(torch.cuda, "is_available", return_value=True), \
                 mock.patch.object(torch.cuda, "reset_peak_memory_stats", lambda: None), \
                 mock.patch.object(torch.cuda, "empty_cache", lambda: None), \
                 mock.patch.object(torch.cuda, "max_memory_allocated", lambda: 0), \
                 mock.patch.object(torch.cuda, "max_memory_reserved", lambda: 0), \
                 mock.patch.object(torch.amp, "GradScaler", _SkipAllScaler), \
                 mock.patch.object(torch.amp, "autocast", lambda *a, **kw: nullcontext()), \
                 mock.patch.object(torch.nn.Module, "to", lambda self, *a, **kw: self), \
                 mock.patch.object(torch.Tensor, "to", lambda self, *a, **kw: self):
                vb_zero = sb_orch._run_100_step_vram_benchmark(
                    dummy_items,
                    selector_mod=_DiffSel(),
                    device="cuda",
                    dry_run_mock=True,
                    bias_g=-3.0,
                    initial_crop_size=32,
                    initial_microbatch=1,
                    initial_grad_accum=1,
                    n_steps=3,
                    seed=42,
                )
            self.assertFalse(vb_zero["passed"])
            self.assertEqual(vb_zero["status"], "BENCH_FAILED_NONFINITE")
            self.assertEqual(vb_zero["actual_opt_steps"], 0)
            self.assertGreater(vb_zero["amp_skipped_steps"], 0)

            # 2) Mock GradScaler skipping 2 steps then succeeding -> passed=True, actual_opt_steps=3
            class _SkipTwoScaler:
                def __init__(self, *a, **kw):
                    self.calls = 0

                def scale(self, loss):
                    return loss

                def unscale_(self, opt):
                    pass

                def step(self, opt):
                    self.calls += 1
                    if self.calls <= 2:
                        return None
                    opt.step()

                def update(self):
                    pass

            with mock.patch.object(torch.cuda, "is_available", return_value=True), \
                 mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False), \
                 mock.patch.object(torch.cuda, "reset_peak_memory_stats", lambda: None), \
                 mock.patch.object(torch.cuda, "empty_cache", lambda: None), \
                 mock.patch.object(torch.cuda, "max_memory_allocated", lambda: 0), \
                 mock.patch.object(torch.cuda, "max_memory_reserved", lambda: 0), \
                 mock.patch.object(torch.amp, "GradScaler", _SkipTwoScaler), \
                 mock.patch.object(torch.amp, "autocast", lambda *a, **kw: nullcontext()), \
                 mock.patch.object(torch.nn.Module, "to", lambda self, *a, **kw: self), \
                 mock.patch.object(torch.Tensor, "to", lambda self, *a, **kw: self):
                vb_rec = sb_orch._run_100_step_vram_benchmark(
                    dummy_items,
                    selector_mod=_DiffSel(),
                    device="cuda",
                    dry_run_mock=True,
                    bias_g=-3.0,
                    initial_crop_size=32,
                    initial_microbatch=1,
                    initial_grad_accum=1,
                    n_steps=3,
                    seed=42,
                )
            self.assertTrue(vb_rec["passed"])
            self.assertEqual(vb_rec["actual_opt_steps"], 3)
            self.assertEqual(vb_rec["amp_skipped_steps"], 2)

            # 3) _train_single_selector_run exceeding AMP skip limit -> aborted_hold=True
            class _MiniCache(_StubCacheMod):
                @staticmethod
                def build_series_balanced_sample_weights(recs):
                    return np.full(len(recs), 1.0 / len(recs), dtype=np.float64)

            with mock.patch.object(torch.cuda, "is_available", return_value=True), \
                 mock.patch.object(torch.cuda, "manual_seed_all", lambda s: None), \
                 mock.patch.object(torch.cuda, "empty_cache", lambda: None), \
                 mock.patch.object(torch.amp, "GradScaler", _SkipAllScaler), \
                 mock.patch.object(torch.amp, "autocast", lambda *a, **kw: nullcontext()), \
                 mock.patch.object(torch.nn.Module, "to", lambda self, *a, **kw: self), \
                 mock.patch.object(torch.Tensor, "to", lambda self, *a, **kw: self):
                tr_abort = sb_orch._train_single_selector_run(
                    [{"triplet_id": "t1", "clip_id": "c1", "series": "AKUDAMA_DRIVE"}],
                    cache_dir=cache_d,
                    cache_mod=_MiniCache(),
                    selector_mod=_DiffSel(),
                    pool_name="C3",
                    lambda_clean=1.0,
                    bias_g=-3.0,
                    crop_size=32,
                    microbatch=1,
                    grad_accum=1,
                    warmup_epochs=1,
                    main_epochs=1,
                    device="cuda",
                    dry_run_mock=True,
                    seed=42,
                    ckpt_path=cache_d / "abort.pt",
                    code_sha256={"a": "b"},
                    flownet_sha256="dry_run_mock",
                )
            self.assertTrue(tr_abort["aborted_hold"])
            self.assertEqual(tr_abort["hold_reason"], "amp_overflow_skip_limit_exceeded")

    def test_r4_632_fp64_overflow_to_fp32_inf_rejected_before_sentinel(self) -> None:
        """Audit R4 #632: float64(1e100) weight (finite in fp64, inf in fp32) rejected BEFORE hold24_opened.json."""
        import torch
        from scripts.stage_b_mhss import selector_and_loss as real_sel

        code_sha = sb_orch._code_files_sha256()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_p = root / "07_EVAL_RESULTS" / "wf27_r4_632"
            ckpt_d = out_p / "checkpoints"
            ckpt_d.mkdir(parents=True, exist_ok=True)
            splits = _StubDataMod.load_dev56_and_locked_splits(root / "dummy.csv", allow_custom_counts=True)
            dev56_sha = str(splits["manifest_sha256"])

            valid_sd = real_sel.build_mhss_selector(bias_g=-3.0).state_dict()
            fp64_sd = {k: v.clone() for k, v in valid_sd.items()}
            first_k = next(iter(fp64_sd))
            fp64_sd[first_k] = torch.full_like(fp64_sd[first_k], 1e100, dtype=torch.float64)
            self.assertTrue(bool(torch.isfinite(fp64_sd[first_k]).all().item()))

            c3_p = ckpt_d / "C3_learned_final.pt"
            c5_p = ckpt_d / "C5_learned_final.pt"
            torch.save(
                {
                    "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                    "selector_arch_version": sb_orch.SELECTOR_ARCH_VERSION,
                    "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
                        "res_block_scale": sb_orch.RES_BLOCK_SCALE,
                        "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
                    "code_sha256": code_sha,
                    "flownet_sha256": "dry_run_mock",
                    "dry_run_mock": True,
                    "pool_name": "C3",
                    "bias_g": -3.0,
                    "model_state_dict": fp64_sd,
                },
                str(c3_p),
            )
            torch.save(
                {
                    "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                    "selector_arch_version": sb_orch.SELECTOR_ARCH_VERSION,
                    "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
                        "res_block_scale": sb_orch.RES_BLOCK_SCALE,
                        "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
                    "code_sha256": code_sha,
                    "flownet_sha256": "dry_run_mock",
                    "dry_run_mock": True,
                    "pool_name": "C5",
                    "bias_g": -3.0,
                    "model_state_dict": valid_sd,
                },
                str(c5_p),
            )
            sb_orch._atomic_write_json(
                out_p / "stage2_refit_meta.json",
                {
                    "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                    "selector_arch_version": sb_orch.SELECTOR_ARCH_VERSION,
                    "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
                        "res_block_scale": sb_orch.RES_BLOCK_SCALE,
                        "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
                    "code_sha256": code_sha,
                    "flownet_sha256": "dry_run_mock",
                    "dry_run_mock": True,
                    "dev56_manifest_sha256": dev56_sha,
                    "tau_c3": 0.0,
                    "tau_c5": 0.0,
                    "c5_is_fallback": False,
                    "c3_ckpt_sha256": sb_orch._sha256_file(c3_p),
                    "c5_ckpt_sha256": sb_orch._sha256_file(c5_p),
                },
            )
            with self.assertRaises(ValueError):
                sb_orch.run_stage_b_pipeline(
                    stage="eval-only",
                    data_root=root,
                    cache_dir=root / "cache",
                    out_dir=out_p,
                    device="cpu",
                    dry_run_mock=True,
                    cache_mod=_StubCacheMod(),
                    selector_mod=real_sel,
                    arms_mod=_StubArmsMod(),
                    oracle_mod=v4_oracle,
                    data_mod=_StubDataMod(),
                    metrics_mod=v3_metrics,
                )
            self.assertFalse((out_p / "hold24_opened.json").is_file())

    def test_r4_633_flownet_sha256_mismatch_rejected_across_gates(self) -> None:
        """Audit R4 #633: flownet_sha256 mismatch rejected in bench gate, hold24 prevalidation, and shared evaluator."""
        import torch
        from scripts.stage_b_mhss import selector_and_loss as real_sel

        code_sha = sb_orch._code_files_sha256()
        sha_a = "11" * 32
        sha_b = "22" * 32
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # 1) _validate_stage0_benchmark_gate rejects mismatch
            bench_p = td_p / "stage0_benchmark.json"
            sb_orch._atomic_write_json(
                bench_p,
                {
                    "status": "BENCH_PASS",
                    "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                    "selector_arch_version": sb_orch.SELECTOR_ARCH_VERSION,
                    "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
                        "res_block_scale": sb_orch.RES_BLOCK_SCALE,
                        "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
                    "dry_run_mock": False,
                    "code_sha256": code_sha,
                    "flownet_sha256": sha_a,
                    "cal4_manifest_sha256": "deadbeef" * 8,
                    "device": "cuda",
                    "seed": 42,
                    "bench_steps": 100,
                    "actual_opt_steps": 100,
                    "effective_microbatch": 2,
                    "effective_grad_accum": 4,
                    "effective_crop_size": 448,
                    "selected_bias_g": -3.0,
                    "peak_cuda_vram_mib": 4000.0,
                    "eval_2clip_peak_vram_mib": 5100.0,
                    "crop_full_invariance_diag": _mk_valid_invariance_diag(),
                "overfit_16": _mk_valid_overfit_16(),
                },
            )
            with self.assertRaises(ValueError):
                sb_orch._validate_stage0_benchmark_gate(
                    bench_p,
                    dry_run_mock=False,
                    code_sha256=code_sha,
                    cal4_manifest_sha256="deadbeef" * 8,
                    expected_device="cuda",
                    expected_flownet_sha256=sha_b,
                )

            # 2) _prevalidate_hold24_checkpoints_and_meta rejects mismatch in meta AND in ckpt
            valid_sd = real_sel.build_mhss_selector(bias_g=-3.0).state_dict()
            c3_p = td_p / "C3.pt"
            c5_p = td_p / "C5.pt"
            torch.save(
                {
                    "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                    "selector_arch_version": sb_orch.SELECTOR_ARCH_VERSION,
                    "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
                        "res_block_scale": sb_orch.RES_BLOCK_SCALE,
                        "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
                    "code_sha256": code_sha,
                    "flownet_sha256": sha_a,
                    "dry_run_mock": True,
                    "pool_name": "C3",
                    "bias_g": -3.0,
                    "model_state_dict": valid_sd,
                },
                str(c3_p),
            )
            torch.save(
                {
                    "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                    "selector_arch_version": sb_orch.SELECTOR_ARCH_VERSION,
                    "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
                        "res_block_scale": sb_orch.RES_BLOCK_SCALE,
                        "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
                    "code_sha256": code_sha,
                    "flownet_sha256": sha_b,
                    "dry_run_mock": True,
                    "pool_name": "C5",
                    "bias_g": -3.0,
                    "model_state_dict": valid_sd,
                },
                str(c5_p),
            )
            meta_p = td_p / "stage2_refit_meta.json"
            sb_orch._atomic_write_json(
                meta_p,
                {
                    "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                    "selector_arch_version": sb_orch.SELECTOR_ARCH_VERSION,
                    "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
                        "res_block_scale": sb_orch.RES_BLOCK_SCALE,
                        "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
                    "code_sha256": code_sha,
                    "flownet_sha256": sha_a,
                    "dry_run_mock": True,
                    "dev56_manifest_sha256": "abcd" * 16,
                    "tau_c3": 0.0,
                    "tau_c5": 0.0,
                    "c3_ckpt_sha256": sb_orch._sha256_file(c3_p),
                    "c5_ckpt_sha256": sb_orch._sha256_file(c5_p),
                },
            )
            # Meta mismatch vs expected sha_b
            with self.assertRaises(ValueError):
                sb_orch._prevalidate_hold24_checkpoints_and_meta(
                    c3_p,
                    c5_p,
                    meta_p,
                    expected_code_sha256=code_sha,
                    expected_dev56_sha256="abcd" * 16,
                    expected_dry_run_mock=True,
                    allowed_tau_grid=(0.0,),
                    verify_torch_payload=True,
                    selector_mod=real_sel,
                    expected_flownet_sha256=sha_b,
                )
            # C5 ckpt mismatch vs expected sha_a
            with self.assertRaises(ValueError):
                sb_orch._prevalidate_hold24_checkpoints_and_meta(
                    c3_p,
                    c5_p,
                    meta_p,
                    expected_code_sha256=code_sha,
                    expected_dev56_sha256="abcd" * 16,
                    expected_dry_run_mock=True,
                    allowed_tau_grid=(0.0,),
                    verify_torch_payload=True,
                    selector_mod=real_sel,
                    expected_flownet_sha256=sha_a,
                )

            # 3) _evaluate_checkpoints_shared_arms_on_rows rejects mismatch
            with self.assertRaises(ValueError):
                sb_orch._evaluate_checkpoints_shared_arms_on_rows(
                    [(1.0, c3_p)],
                    [],
                    pool_name="C3",
                    tau_values=[0.0],
                    models={},
                    data_root=td_p,
                    device="cpu",
                    dry_run_mock=True,
                    cache_mod=_StubCacheMod(),
                    selector_mod=real_sel,
                    arms_mod=_StubArmsMod(),
                    metrics_mod=v3_metrics,
                    split_label="hold24",
                    expected_code_sha256=code_sha,
                    expected_flownet_sha256=sha_b,
                )

    def test_r4_634_bench_microbatch_crop_indices_unique(self) -> None:
        """Audit R4 #634: mb=2, accum=4 on step 0 visits 8 unique indices [0..7] without duplicate crops."""
        from unittest import mock
        from scripts.stage_b_mhss import selector_and_loss as real_sel

        seen_ids: List[int] = []

        class _DiffSel:
            @staticmethod
            def build_mhss_selector(bias_g: float = -3.0) -> Any:
                return real_sel.build_mhss_selector(bias_g=bias_g)

            @staticmethod
            def build_differentiable_lpips_spatial_fn(**kw):
                return real_sel.build_differentiable_lpips_spatial_fn(device="cpu", dry_run_mock=True)

            @staticmethod
            def build_zero_gt_selector_features(inp_b, **kw):
                kw = dict(kw)
                kw["device"] = "cpu"
                return real_sel.build_zero_gt_selector_features(inp_b, **kw)

            @staticmethod
            def compute_stage_b_losses(out, *args, **kwargs):
                return {"total_loss": out["pred"].mean() * 0.0 + out["g_eff"].mean()}

        orig_collate = sb_orch._collate_cache_items

        def _spy_collate(items, **kw):
            for it in items:
                seen_ids.append(int(it["idx_tag"]))
            return orig_collate(items, **kw)

        with tempfile.TemporaryDirectory() as td:
            cache_d = Path(td)
            items = []
            for i in range(16):
                it = _StubCacheMod.load_cache_item(cache_d, {}, include_supervision=True)
                it["idx_tag"] = i
                items.append(it)

            with mock.patch.object(sb_orch, "_collate_cache_items", side_effect=_spy_collate):
                res = sb_orch._try_single_vram_bench_attempt(
                    items,
                    selector_mod=_DiffSel(),
                    device="cpu",
                    dry_run_mock=True,
                    bias_g=-3.0,
                    mb=2,
                    accum=4,
                    csz=32,
                    n_steps=1,
                    seed=42,
                )
            self.assertEqual(res["status"], "ok")
            self.assertEqual(seen_ids, [0, 1, 2, 3, 4, 5, 6, 7])

    def test_r4_636_probe_missing_keys_and_oom_write_terminal_status(self) -> None:
        """Audit R4 #636: missing mask/flow in s10_v3 -> BENCH_FAILED_S10_PARITY; probe OOM -> BENCH_FAILED_VRAM (never BENCH_IN_PROGRESS)."""
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cache_d = root / "cache"
            cache_d.mkdir(parents=True, exist_ok=True)

            # 1) Missing 'mask'/'flow' in s10_v3 -> structured BENCH_FAILED_S10_PARITY (no KeyError!)
            class _MissingKeysArms(_StubArmsMod):
                @staticmethod
                def build_precheck_v4_models(**kw):
                    h, w = 32, 32
                    z = np.zeros((h, w, 3), dtype=np.float32)
                    return {
                        "rife_s10_fn": lambda a, c, t: {"pred": z, "w0": z, "w1": z},  # missing mask & flow!
                        "rife_c4b_fn": lambda a, c, t: {"pred": z, "w0": z, "w1": z},
                    }

                @staticmethod
                def run_multiscale_arms_on_sample(row, models, **kw):
                    z = np.zeros((32, 32, 3), dtype=np.float32)
                    return {"img_a": z, "img_c": z, "base_s10": z, "branches": {"s10": {"w0": z, "w1": z}, "C4b": {"w0": z, "w1": z}}}

            class _MissingKeysCache(_StubCacheMod):
                @staticmethod
                def run_hflip_rife_s10_with_flow(fn, img_a, img_c, t):
                    return fn(img_a, img_c, t)

            out_mk = root / "07_EVAL_RESULTS" / "wf27_r4_mk"
            res_mk = sb_orch.run_stage_b_pipeline(
                stage="bench",
                data_root=root,
                cache_dir=cache_d,
                out_dir=out_mk,
                device="cpu",
                dry_run_mock=True,
                bench_steps=2,
                cache_mod=_MissingKeysCache(),
                selector_mod=_StubSelectorMod(),
                arms_mod=_MissingKeysArms(),
                oracle_mod=v4_oracle,
                data_mod=_StubDataMod(),
                metrics_mod=v3_metrics,
                bench_step_override=lambda mb, acc, csz: {
                    "passed": True,
                    "effective_microbatch": mb,
                    "effective_grad_accum": acc,
                    "effective_crop_size": csz,
                    "sec_per_step": 0.01,
                    "peak_cuda_vram_mib": 0.0,
                },
            )
            self.assertEqual(res_mk["status"], "BENCH_FAILED_S10_PARITY")
            disk_mk = json.loads((out_mk / "stage0_benchmark.json").read_text(encoding="utf-8"))
            self.assertEqual(disk_mk["status"], "BENCH_FAILED_S10_PARITY")
            self.assertIn("s10_v3.mask", disk_mk["s10_v3_vs_v4_parity"]["missing_keys"])

            # 2) OOM inside probe -> BENCH_FAILED_VRAM written cleanly (never stuck in BENCH_IN_PROGRESS)
            out_oom = root / "07_EVAL_RESULTS" / "wf27_r4_probe_oom"
            with mock.patch.object(
                sb_orch,
                "_run_stage0_eval_and_s10_parity_probe",
                side_effect=RuntimeError("CUDA out of memory in probe"),
            ):
                res_oom = sb_orch.run_stage_b_pipeline(
                    stage="bench",
                    data_root=root,
                    cache_dir=cache_d,
                    out_dir=out_oom,
                    device="cpu",
                    dry_run_mock=True,
                    bench_steps=2,
                    cache_mod=_StubCacheMod(),
                    selector_mod=_StubSelectorMod(),
                    arms_mod=_StubArmsMod(),
                    oracle_mod=v4_oracle,
                    data_mod=_StubDataMod(),
                    metrics_mod=v3_metrics,
                    bench_step_override=lambda mb, acc, csz: {
                        "passed": True,
                        "effective_microbatch": mb,
                        "effective_grad_accum": acc,
                        "effective_crop_size": csz,
                        "sec_per_step": 0.01,
                        "peak_cuda_vram_mib": 0.0,
                    },
                )
            self.assertEqual(res_oom["status"], "BENCH_FAILED_VRAM")
            self.assertEqual(res_oom["oom_phase"], "_run_stage0_eval_and_s10_parity_probe")
            disk_oom = json.loads((out_oom / "stage0_benchmark.json").read_text(encoding="utf-8"))
            self.assertEqual(disk_oom["status"], "BENCH_FAILED_VRAM")

    def test_r4_veren_m1_effective_vram_cap_from_mem_get_info(self) -> None:
        """Audit R4 Veren M1: mem_get_info() 6700 MiB free -> effective_vram_cap_mib=6444.0, peak 6600 MiB fails cap."""
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cache_d = root / "cache"
            cache_d.mkdir(parents=True, exist_ok=True)
            fn_p = root / "06_CHECKPOINTS" / "pretrained" / "flownet.pkl"
            fn_p.parent.mkdir(parents=True, exist_ok=True)
            fn_p.write_bytes(b"fake-flownet-weights-for-m1")
            out_dir = root / "07_EVAL_RESULTS" / "wf27_r4_m1_cap"

            with mock.patch.object(sb_orch, "_query_cuda_free_total_mib", return_value=(6700.0, 8188.0)), \
                 mock.patch.object(sb_orch, "_measure_step0_delta_clean", return_value=0.0):
                res = sb_orch.run_stage_b_pipeline(
                    stage="bench",
                    data_root=root,
                    cache_dir=cache_d,
                    out_dir=out_dir,
                    device="cuda",
                    dry_run_mock=False,
                    seed=42,
                    bench_steps=100,
                    crop_size=448,
                    microbatch_size=2,
                    grad_accum=4,
                    cache_mod=_StubCacheMod(),
                    selector_mod=_StubSelectorMod(),
                    arms_mod=_StubArmsMod(),
                    oracle_mod=v4_oracle,
                    data_mod=_StubDataMod(),
                    metrics_mod=v3_metrics,
                    bench_step_override=lambda mb, acc, csz: {
                        "passed": True,
                        "effective_microbatch": mb,
                        "effective_grad_accum": acc,
                        "effective_crop_size": csz,
                        "actual_opt_steps": 100,
                        "sec_per_step": 0.05,
                        "peak_cuda_vram_mib": 6600.0,
                    },
                )
            self.assertEqual(res["status"], "BENCH_FAILED_VRAM")
            self.assertAlmostEqual(res["effective_vram_cap_mib"], 6444.0, places=3)
            self.assertAlmostEqual(res["cuda_free_vram_start_mib"], 6700.0, places=3)
            self.assertTrue(all(a["status"] == "vram_budget_exceeded" for a in res["vram_attempts"]))

    def test_r5_637_warmup_sup_px_only_counted_on_confirmed_opt_step(self) -> None:
        """Audit R5 #637: skipped AMP step with 10 sup_px + confirmed retry with 0 sup_px -> zero_supervised_pixels_in_warmup HOLD."""
        from contextlib import nullcontext
        from unittest import mock
        import torch
        from scripts.stage_b_mhss import selector_and_loss as real_sel

        loss_call = {"n": 0}

        class _SkipFirstWith10ThenZeroSel:
            @staticmethod
            def build_mhss_selector(bias_g: float = -3.0) -> Any:
                return real_sel.build_mhss_selector(bias_g=bias_g)

            @staticmethod
            def build_differentiable_lpips_spatial_fn(**kw):
                return real_sel.build_differentiable_lpips_spatial_fn(device="cpu", dry_run_mock=True)

            @staticmethod
            def build_zero_gt_selector_features(inp_b, **kw):
                kw = dict(kw)
                kw["device"] = "cpu"
                return real_sel.build_zero_gt_selector_features(inp_b, **kw)

            @staticmethod
            def compute_stage_b_losses(out, *args, **kwargs):
                loss_call["n"] += 1
                sup_px = 10 if loss_call["n"] == 1 else 0
                return {"total_loss": out["pred"].mean() * 0.0 + out["g_eff"].mean(), "n_selector_supervised_px": sup_px}

        class _SkipFirstScaler:
            def __init__(self, *a, **kw):
                self.calls = 0

            def scale(self, loss):
                return loss

            def unscale_(self, opt):
                pass

            def step(self, opt):
                self.calls += 1
                if self.calls == 1:
                    return None
                opt.step()

            def update(self):
                pass

        class _MiniCache(_StubCacheMod):
            @staticmethod
            def build_series_balanced_sample_weights(recs):
                return np.full(len(recs), 1.0 / len(recs), dtype=np.float64)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ckpt_p = td_p / "should_not_exist.pt"
            with mock.patch.object(torch.cuda, "is_available", return_value=True), \
                 mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False), \
                 mock.patch.object(torch.cuda, "manual_seed_all", lambda s: None), \
                 mock.patch.object(torch.cuda, "empty_cache", lambda: None), \
                 mock.patch.object(torch.amp, "GradScaler", _SkipFirstScaler), \
                 mock.patch.object(torch.amp, "autocast", lambda *a, **kw: nullcontext()), \
                 mock.patch.object(torch.nn.Module, "to", lambda self, *a, **kw: self), \
                 mock.patch.object(torch.Tensor, "to", lambda self, *a, **kw: self):
                tr = sb_orch._train_single_selector_run(
                    [{"triplet_id": "t1", "clip_id": "c1", "series": "AKUDAMA_DRIVE"}],
                    cache_dir=td_p,
                    cache_mod=_MiniCache(),
                    selector_mod=_SkipFirstWith10ThenZeroSel(),
                    pool_name="C3",
                    lambda_clean=1.0,
                    bias_g=-3.0,
                    crop_size=32,
                    microbatch=1,
                    grad_accum=1,
                    warmup_epochs=1,
                    main_epochs=1,
                    device="cuda",
                    dry_run_mock=True,
                    seed=42,
                    ckpt_path=ckpt_p,
                    code_sha256={"a": "b"},
                    flownet_sha256="dry_run_mock",
                )
            self.assertTrue(tr["aborted_hold"])
            self.assertEqual(tr["hold_reason"], "zero_supervised_pixels_in_warmup")
            self.assertEqual(tr["total_warmup_supervised_px"], 0)
            self.assertFalse(ckpt_p.exists())

    def test_r5_638_probe_missing_keys_with_real_hflip_wrapper(self) -> None:
        """Audit R5 #638: missing keys in s10_v3 with REAL cache_and_data.run_hflip_rife_s10_with_flow -> BENCH_FAILED_S10_PARITY (no KeyError)."""
        from scripts.stage_b_mhss import cache_and_data as real_cache

        class _RealHflipCache(_StubCacheMod):
            run_hflip_rife_s10_with_flow = staticmethod(real_cache.run_hflip_rife_s10_with_flow)

        class _MissingKeysArms(_StubArmsMod):
            @staticmethod
            def build_precheck_v4_models(**kw):
                z = np.zeros((32, 32, 3), dtype=np.float32)
                return {
                    "rife_s10_fn": lambda a, c, t: {"pred": z, "w0": z, "w1": z},  # missing mask & flow
                    "rife_c4b_fn": lambda a, c, t: {"pred": z, "w0": z, "w1": z},
                }

            @staticmethod
            def run_multiscale_arms_on_sample(row, models, **kw):
                z = np.zeros((32, 32, 3), dtype=np.float32)
                return {"img_a": z, "img_c": z, "base_s10": z, "branches": {"s10": {"w0": z, "w1": z}, "C4b": {"w0": z, "w1": z}}}

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cache_d = root / "cache"
            cache_d.mkdir(parents=True, exist_ok=True)
            out_dir = root / "07_EVAL_RESULTS" / "wf27_r5_638"
            res = sb_orch.run_stage_b_pipeline(
                stage="bench",
                data_root=root,
                cache_dir=cache_d,
                out_dir=out_dir,
                device="cpu",
                dry_run_mock=True,
                bench_steps=2,
                cache_mod=_RealHflipCache(),
                selector_mod=_StubSelectorMod(),
                arms_mod=_MissingKeysArms(),
                oracle_mod=v4_oracle,
                data_mod=_StubDataMod(),
                metrics_mod=v3_metrics,
                bench_step_override=lambda mb, acc, csz: {
                    "passed": True,
                    "effective_microbatch": mb,
                    "effective_grad_accum": acc,
                    "effective_crop_size": csz,
                    "sec_per_step": 0.01,
                    "peak_cuda_vram_mib": 0.0,
                },
            )
            self.assertEqual(res["status"], "BENCH_FAILED_S10_PARITY")
            self.assertIn("s10_v3.mask", res["s10_v3_vs_v4_parity"]["missing_keys"])

    def test_r5_639_extractor_init_oom_writes_terminal_vram_status(self) -> None:
        """Audit R5 #639: OOM in build_stage_b_extractor_models writes BENCH_FAILED_VRAM (not BENCH_IN_PROGRESS)."""
        class _OomInitCache(_StubCacheMod):
            @staticmethod
            def build_stage_b_extractor_models(**kw):
                raise RuntimeError("CUDA out of memory during extractor init")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cache_d = root / "cache"
            cache_d.mkdir(parents=True, exist_ok=True)
            out_dir = root / "07_EVAL_RESULTS" / "wf27_r5_639"
            res = sb_orch.run_stage_b_pipeline(
                stage="bench",
                data_root=root,
                cache_dir=cache_d,
                out_dir=out_dir,
                device="cpu",
                dry_run_mock=True,
                bench_steps=2,
                cache_mod=_OomInitCache(),
                selector_mod=_StubSelectorMod(),
                arms_mod=_StubArmsMod(),
                oracle_mod=v4_oracle,
                data_mod=_StubDataMod(),
                metrics_mod=v3_metrics,
            )
            self.assertEqual(res["status"], "BENCH_FAILED_VRAM")
            self.assertEqual(res["oom_phase"], "build_stage_b_extractor_models")
            disk_j = json.loads((out_dir / "stage0_benchmark.json").read_text(encoding="utf-8"))
            self.assertEqual(disk_j["status"], "BENCH_FAILED_VRAM")

    def test_r5_640_gate_validates_vram_cap_consistency_vs_free_total(self) -> None:
        """Audit R5 #640 & #642: gate rejects inflated effective_vram_cap_mib vs free/total; MD renders extract secs & total VRAM."""
        code_sha = sb_orch._code_files_sha256()
        with tempfile.TemporaryDirectory() as td:
            bench_p = Path(td) / "stage0_benchmark.json"
            bad_doc = {
                "status": "BENCH_PASS",
                "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                "selector_arch_version": sb_orch.SELECTOR_ARCH_VERSION,
                "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
                        "res_block_scale": sb_orch.RES_BLOCK_SCALE,
                        "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
                "dry_run_mock": False,
                "code_sha256": code_sha,
                "flownet_sha256": "a1b2c3d4" * 8,
                "cal4_manifest_sha256": "deadbeef" * 8,
                "device": "cuda",
                "seed": 42,
                "bench_steps": 100,
                "actual_opt_steps": 100,
                "effective_microbatch": 2,
                "effective_grad_accum": 4,
                "effective_crop_size": 448,
                "selected_bias_g": -3.0,
                "cuda_free_vram_start_mib": 6700.0,
                "cuda_total_vram_mib": 8188.0,
                "effective_vram_cap_mib": 8192.0,
                "peak_cuda_vram_mib": 6600.0,
                "eval_2clip_peak_vram_mib": 5100.0,
                "bench_extract_sec": 12.34,
                "bench_extract_sec_per_triplet": 0.77,
                "bench_extract_n_cache_hits": 0,
                "crop_full_invariance_diag": _mk_valid_invariance_diag(),
                "overfit_16": _mk_valid_overfit_16(),
            }
            sb_orch._atomic_write_json(bench_p, bad_doc)
            with self.assertRaises(ValueError):
                sb_orch._validate_stage0_benchmark_gate(
                    bench_p,
                    dry_run_mock=False,
                    code_sha256=code_sha,
                    cal4_manifest_sha256="deadbeef" * 8,
                    expected_device="cuda",
                    expected_flownet_sha256="a1b2c3d4" * 8,
                )

            md_txt = sb_orch.render_stage0_benchmark_md(bad_doc)
            self.assertIn("bench_extract_sec=12.34 s", md_txt)
            self.assertIn("bench_extract_sec_per_triplet=0.77 s", md_txt)
            self.assertIn("total `8188.0 MiB`", md_txt)

    def test_r5_641_missing_explicit_eval_flownet_path_rejected(self) -> None:
        """Audit R5 #641: nonexistent eval_models['checkpoints']['pretrained_flownet'] rejected BEFORE sentinel hold24_opened.json."""
        import torch
        from scripts.stage_b_mhss import selector_and_loss as real_sel

        code_sha = sb_orch._code_files_sha256()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fn_p = root / "06_CHECKPOINTS" / "pretrained" / "flownet.pkl"
            fn_p.parent.mkdir(parents=True, exist_ok=True)
            fn_p.write_bytes(b"fake-flownet-for-641")
            fsha = sb_orch._sha256_file(fn_p)

            out_p = root / "07_EVAL_RESULTS" / "wf27_r5_641"
            ckpt_d = out_p / "checkpoints"
            ckpt_d.mkdir(parents=True, exist_ok=True)
            splits = _StubDataMod.load_dev56_and_locked_splits(root / "dummy.csv", allow_custom_counts=True)
            dev56_sha = str(splits["manifest_sha256"])
            valid_sd = real_sel.build_mhss_selector(bias_g=-3.0).state_dict()
            c3_p = ckpt_d / "C3_learned_final.pt"
            c5_p = ckpt_d / "C5_learned_final.pt"
            cpu_det_641 = sb_orch._configure_stage_b_cuda_determinism_safe(None, "cpu", dry_run_mock=False)
            for pool_n, p_out in (("C3", c3_p), ("C5", c5_p)):
                torch.save(
                    {
                        "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                        "selector_arch_version": sb_orch.SELECTOR_ARCH_VERSION,
                        "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
                        "res_block_scale": sb_orch.RES_BLOCK_SCALE,
                        "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
                        "code_sha256": code_sha,
                        "flownet_sha256": fsha,
                        "cuda_determinism": cpu_det_641,
                        "dry_run_mock": False,
                        "pool_name": pool_n,
                        "bias_g": -3.0,
                        "model_state_dict": valid_sd,
                    },
                    str(p_out),
                )
            sb_orch._atomic_write_json(
                out_p / "stage2_refit_meta.json",
                {
                    "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                    "selector_arch_version": sb_orch.SELECTOR_ARCH_VERSION,
                    "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
                        "res_block_scale": sb_orch.RES_BLOCK_SCALE,
                        "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
                    "code_sha256": code_sha,
                    "flownet_sha256": fsha,
                    "cuda_determinism": cpu_det_641,
                    "dry_run_mock": False,
                    "dev56_manifest_sha256": dev56_sha,
                    "tau_c3": 0.0,
                    "tau_c5": 0.0,
                    "c5_is_fallback": False,
                    "c3_ckpt_sha256": sb_orch._sha256_file(c3_p),
                    "c5_ckpt_sha256": sb_orch._sha256_file(c5_p),
                },
            )

            class _MissingFlownetPathArms(_StubArmsMod):
                @staticmethod
                def build_precheck_v4_models(**kw):
                    return {"checkpoints": {"pretrained_flownet": str(root / "nonexistent_flownet.pkl")}}

            with self.assertRaises(ValueError):
                sb_orch.run_stage_b_pipeline(
                    stage="eval-only",
                    data_root=root,
                    cache_dir=root / "cache",
                    out_dir=out_p,
                    device="cpu",
                    dry_run_mock=False,
                    seed=42,
                    bootstrap_b=2000,
                    cache_mod=_StubCacheMod(),
                    selector_mod=real_sel,
                    arms_mod=_MissingFlownetPathArms(),
                    oracle_mod=v4_oracle,
                    data_mod=_StubDataMod(),
                    metrics_mod=v3_metrics,
                )
            self.assertFalse((out_p / "hold24_opened.json").is_file())

    def test_r5_retry_rng_preserves_main_epoch_sequence(self) -> None:
        """Audit R5 Veren M2: 1 AMP skip on epoch 0 MUST NOT alter the sample index sequence of epoch 1."""
        from contextlib import nullcontext
        from unittest import mock
        import torch
        from scripts.stage_b_mhss import selector_and_loss as real_sel

        class _DiffSel:
            @staticmethod
            def build_mhss_selector(bias_g: float = -3.0) -> Any:
                return real_sel.build_mhss_selector(bias_g=bias_g)

            @staticmethod
            def build_differentiable_lpips_spatial_fn(**kw):
                return real_sel.build_differentiable_lpips_spatial_fn(device="cpu", dry_run_mock=True)

            @staticmethod
            def build_zero_gt_selector_features(inp_b, **kw):
                kw = dict(kw)
                kw["device"] = "cpu"
                return real_sel.build_zero_gt_selector_features(inp_b, **kw)

            @staticmethod
            def compute_stage_b_losses(out, *args, **kwargs):
                return {"total_loss": out["pred"].mean() * 0.0 + out["g_eff"].mean(), "n_selector_supervised_px": 5}

        def _run_and_record(*, skip_first: bool) -> List[str]:
            seen_tids: List[str] = []

            class _SpyCache(_StubCacheMod):
                @staticmethod
                def build_series_balanced_sample_weights(recs):
                    return np.full(len(recs), 1.0 / len(recs), dtype=np.float64)

                @staticmethod
                def load_cache_item(cache_dir, rec, include_supervision=True):
                    seen_tids.append(str(rec["triplet_id"]))
                    return _StubCacheMod.load_cache_item(cache_dir, rec, include_supervision=include_supervision)

            class _CondScaler:
                def __init__(self, *a, **kw):
                    self.calls = 0

                def scale(self, loss):
                    return loss

                def unscale_(self, opt):
                    pass

                def step(self, opt):
                    self.calls += 1
                    if skip_first and self.calls == 1:
                        return None
                    opt.step()

                def update(self):
                    pass

            recs = [{"triplet_id": f"t{i:02d}", "clip_id": f"c{i:02d}", "series": "AKUDAMA_DRIVE"} for i in range(8)]
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                with mock.patch.object(torch.cuda, "is_available", return_value=True), \
                     mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False), \
                     mock.patch.object(torch.cuda, "manual_seed_all", lambda s: None), \
                     mock.patch.object(torch.cuda, "empty_cache", lambda: None), \
                     mock.patch.object(torch.amp, "GradScaler", _CondScaler), \
                     mock.patch.object(torch.amp, "autocast", lambda *a, **kw: nullcontext()), \
                     mock.patch.object(torch.nn.Module, "to", lambda self, *a, **kw: self), \
                     mock.patch.object(torch.Tensor, "to", lambda self, *a, **kw: self):
                    sb_orch._train_single_selector_run(
                        recs,
                        cache_dir=td_p,
                        cache_mod=_SpyCache(),
                        selector_mod=_DiffSel(),
                        pool_name="C3",
                        lambda_clean=1.0,
                        bias_g=-3.0,
                        crop_size=32,
                        microbatch=2,
                        grad_accum=1,
                        warmup_epochs=0,
                        main_epochs=2,
                        device="cuda",
                        dry_run_mock=True,
                        seed=42,
                        ckpt_path=td_p / "out.pt",
                        code_sha256={"a": "b"},
                        flownet_sha256="dry_run_mock",
                    )
            return seen_tids

        seq_no_skip = _run_and_record(skip_first=False)
        seq_with_skip = _run_and_record(skip_first=True)
        # Epoch 0 has 4 steps * 2 mb = 8 samples (10 with 1 retry); Epoch 1 is the final 8 samples in both runs!
        self.assertEqual(len(seq_no_skip), 16)
        self.assertEqual(len(seq_with_skip), 18)
        self.assertEqual(seq_no_skip[-8:], seq_with_skip[-8:])

    def test_wave474_cuda_determinism_fail_closed_across_gate_ckpt_and_eval_only(self) -> None:
        """Wave 474: missing/mismatched cuda_determinism MUST fail-closed in bench gate, evaluator ckpt load, & eval-only before sentinel."""
        import torch
        from scripts.stage_b_mhss import selector_and_loss as real_sel

        code_sha = sb_orch._code_files_sha256()
        det_cuda = {
            "active": True,
            "device_type": "cuda",
            "cudnn_deterministic": True,
            "cudnn_benchmark": False,
            "cudnn_allow_tf32": True,
            "cuda_matmul_allow_tf32": False,
            "torch_version": "2.6.0",
            "cudnn_version": 90100,
            "gpu_name": "RTX 4060 Ti",
        }
        det_bad = {**det_cuda, "cudnn_deterministic": False}
        det_cpu = sb_orch._configure_stage_b_cuda_determinism_safe(None, "cpu", dry_run_mock=True)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1) _validate_stage0_benchmark_gate rejects missing & mismatched cuda_determinism
            bench_p = root / "stage0_benchmark.json"
            base_bench = {
                "status": "BENCH_PASS",
                "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                "selector_arch_version": sb_orch.SELECTOR_ARCH_VERSION,
                "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
                        "res_block_scale": sb_orch.RES_BLOCK_SCALE,
                        "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
                "dry_run_mock": False,
                "code_sha256": code_sha,
                "flownet_sha256": "a1b2c3d4" * 8,
                "cal4_manifest_sha256": "deadbeef" * 8,
                "device": "cuda",
                "seed": 42,
                "bench_steps": 100,
                "actual_opt_steps": 100,
                "effective_microbatch": 2,
                "effective_grad_accum": 4,
                "effective_crop_size": 448,
                "selected_bias_g": -3.0,
                "peak_cuda_vram_mib": 4200.0,
                "eval_2clip_peak_vram_mib": 5100.0,
                "crop_full_invariance_diag": _mk_valid_invariance_diag(),
                "overfit_16": _mk_valid_overfit_16(),
            }
            # Missing cuda_determinism -> ValueError
            sb_orch._atomic_write_json(bench_p, base_bench)
            with self.assertRaises(ValueError):
                sb_orch._validate_stage0_benchmark_gate(
                    bench_p,
                    dry_run_mock=False,
                    code_sha256=code_sha,
                    cal4_manifest_sha256="deadbeef" * 8,
                    expected_device="cuda",
                    expected_flownet_sha256="a1b2c3d4" * 8,
                    expected_cuda_determinism=det_cuda,
                )
            # Mismatched cudnn_deterministic=False -> ValueError
            sb_orch._atomic_write_json(bench_p, {**base_bench, "cuda_determinism": det_bad})
            with self.assertRaises(ValueError):
                sb_orch._validate_stage0_benchmark_gate(
                    bench_p,
                    dry_run_mock=False,
                    code_sha256=code_sha,
                    cal4_manifest_sha256="deadbeef" * 8,
                    expected_device="cuda",
                    expected_flownet_sha256="a1b2c3d4" * 8,
                    expected_cuda_determinism=det_cuda,
                )
            # Matching det_cuda -> PASS
            sb_orch._atomic_write_json(bench_p, {**base_bench, "cuda_determinism": det_cuda})
            ok_b = sb_orch._validate_stage0_benchmark_gate(
                bench_p,
                dry_run_mock=False,
                code_sha256=code_sha,
                cal4_manifest_sha256="deadbeef" * 8,
                expected_device="cuda",
                expected_flownet_sha256="a1b2c3d4" * 8,
                expected_cuda_determinism=det_cuda,
            )
            self.assertEqual(ok_b["cuda_determinism"], det_cuda)

            # 2) Evaluator & eval-only prevalidation reject missing/mismatched cuda_determinism BEFORE sentinel
            out_p = root / "07_EVAL_RESULTS" / "wf27_w474_eval"
            ckpt_d = out_p / "checkpoints"
            ckpt_d.mkdir(parents=True, exist_ok=True)
            splits = _StubDataMod.load_dev56_and_locked_splits(root / "dummy.csv", allow_custom_counts=True)
            dev56_sha = str(splits["manifest_sha256"])
            valid_sd = real_sel.build_mhss_selector(bias_g=-3.0).state_dict()
            c3_p = ckpt_d / "C3_learned_final.pt"
            c5_p = ckpt_d / "C5_learned_final.pt"

            # C3 has mismatched cuda_determinism (det_cuda instead of det_cpu)
            torch.save(
                {
                    "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                    "selector_arch_version": sb_orch.SELECTOR_ARCH_VERSION,
                    "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
                        "res_block_scale": sb_orch.RES_BLOCK_SCALE,
                        "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
                    "code_sha256": code_sha,
                    "flownet_sha256": "dry_run_mock",
                    "cuda_determinism": det_cuda,
                    "dry_run_mock": True,
                    "pool_name": "C3",
                    "bias_g": -3.0,
                    "model_state_dict": valid_sd,
                },
                str(c3_p),
            )
            torch.save(
                {
                    "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                    "selector_arch_version": sb_orch.SELECTOR_ARCH_VERSION,
                    "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
                        "res_block_scale": sb_orch.RES_BLOCK_SCALE,
                        "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
                    "code_sha256": code_sha,
                    "flownet_sha256": "dry_run_mock",
                    "cuda_determinism": det_cpu,
                    "dry_run_mock": True,
                    "pool_name": "C5",
                    "bias_g": -3.0,
                    "model_state_dict": valid_sd,
                },
                str(c5_p),
            )
            sb_orch._atomic_write_json(
                out_p / "stage2_refit_meta.json",
                {
                    "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                    "selector_arch_version": sb_orch.SELECTOR_ARCH_VERSION,
                    "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
                        "res_block_scale": sb_orch.RES_BLOCK_SCALE,
                        "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
                    "code_sha256": code_sha,
                    "flownet_sha256": "dry_run_mock",
                    "cuda_determinism": det_cpu,
                    "dry_run_mock": True,
                    "dev56_manifest_sha256": dev56_sha,
                    "tau_c3": 0.0,
                    "tau_c5": 0.0,
                    "c5_is_fallback": False,
                    "c3_ckpt_sha256": sb_orch._sha256_file(c3_p),
                    "c5_ckpt_sha256": sb_orch._sha256_file(c5_p),
                },
            )
            # Evaluator rejects mismatch
            with self.assertRaises(ValueError):
                sb_orch._evaluate_checkpoints_shared_arms_on_rows(
                    [(1.0, c3_p)],
                    [],
                    pool_name="C3",
                    tau_values=[0.0],
                    models={},
                    data_root=root,
                    device="cpu",
                    dry_run_mock=True,
                    cache_mod=_StubCacheMod(),
                    selector_mod=real_sel,
                    arms_mod=_StubArmsMod(),
                    metrics_mod=v3_metrics,
                    split_label="hold24",
                    expected_code_sha256=code_sha,
                    expected_flownet_sha256="dry_run_mock",
                    expected_cuda_determinism=det_cpu,
                )
            # eval-only rejects C3 mismatch BEFORE creating hold24_opened.json
            with self.assertRaises(ValueError):
                sb_orch.run_stage_b_pipeline(
                    stage="eval-only",
                    data_root=root,
                    cache_dir=root / "cache",
                    out_dir=out_p,
                    device="cpu",
                    dry_run_mock=True,
                    cache_mod=_StubCacheMod(),
                    selector_mod=real_sel,
                    arms_mod=_StubArmsMod(),
                    oracle_mod=v4_oracle,
                    data_mod=_StubDataMod(),
                    metrics_mod=v3_metrics,
                )
            self.assertFalse((out_p / "hold24_opened.json").is_file())

            # 3) Markdown reports include cuda_determinism and honest F.interpolate backward note
            bench_md = sb_orch.render_stage0_benchmark_md({**base_bench, "cuda_determinism": det_cuda})
            self.assertIn("cudnn_deterministic", bench_md)
            rep_md = sb_orch.render_stage_b_report_md(
                {"stage": "full", "dry_run_mock": False, "device": "cuda", "cuda_determinism": det_cuda, "decision": {"verdict": "HOLD"}}
            )
            self.assertIn("F.interpolate(bilinear)", rep_md)
            self.assertIn("cudnn_deterministic", rep_md)

    def test_wf28_eval_3phase_frees_selector_tensors_before_metrics(self) -> None:
        """WF28 28C: selector tensors (feats/out) MUST be freed & _cleanup_cuda called BEFORE compute_sample_metrics in BOTH probe & evaluator."""
        import gc
        import weakref
        from unittest import mock
        import torch

        h, w = 32, 32
        img = np.full((h, w, 3), 0.5, dtype=np.float32)

        class _TrackableTensorBox:
            def __init__(self, t: Any) -> None:
                self.t = t

        class _TrackingSelMod:
            def __init__(self) -> None:
                self.feats_refs: List[Any] = []
                self.out_refs: List[Any] = []

            def build_mhss_selector(self, *, bias_g: float = -3.0) -> Any:
                outer = self

                class _M(torch.nn.Module):
                    def __init__(self_m) -> None:
                        super().__init__()
                        self_m.p = torch.nn.Parameter(torch.zeros(1))

                    def forward(self_m, feats, base_t, src_t, *, tau: float = 0.0):
                        events.append("selector_forward")
                        pred = (base_t + 0.01 + self_m.p * 0.0).clamp(0.0, 1.0)
                        g_eff = torch.full((base_t.shape[0], 1, base_t.shape[2], base_t.shape[3]), 0.1, dtype=torch.float32)
                        p_t = torch.full((base_t.shape[0], 4, base_t.shape[2], base_t.shape[3]), 0.25, dtype=torch.float32)
                        out_box = _TrackableTensorBox(pred)
                        outer.out_refs.append(weakref.ref(out_box))
                        return {"pred": pred, "g_eff": g_eff, "p": p_t, "_box": out_box}

                return _M()

            def build_zero_gt_selector_features(self, inp_b: Mapping[str, Any], *, pool_name: str, device: Any = "cpu") -> Any:
                base_t = torch.from_numpy(np.ascontiguousarray(np.transpose(np.asarray(inp_b["base_s10"]), (2, 0, 1)))).unsqueeze(0).float()
                feats_box = _TrackableTensorBox(base_t.clone())
                self.feats_refs.append(weakref.ref(feats_box))
                return feats_box, base_t, base_t.unsqueeze(1).repeat(1, 4, 1, 1, 1)

        class _MiniArms(_StubArmsMod):
            @staticmethod
            def build_precheck_v4_models(**kw: Any) -> Dict[str, Any]:
                return {
                    "rife_s10_fn": lambda a, c, t: {
                        "pred": img, "w0": img, "w1": img,
                        "mask": np.full((h, w), 0.5, dtype=np.float32),
                        "flow": np.zeros((4, h, w), dtype=np.float32),
                    },
                    "rife_c4b_fn": lambda a, c, t: {
                        "pred": img, "w0": img, "w1": img,
                        "mask": np.full((h, w), 0.5, dtype=np.float32),
                        "flow": np.zeros((4, h, w), dtype=np.float32),
                    },
                    "lpips_spatial_fn": lambda a, b: np.full((h, w), 0.1, dtype=np.float32),
                }

            @staticmethod
            def run_multiscale_arms_on_sample(row: Mapping[str, Any], models: Mapping[str, Any], **kw: Any) -> Dict[str, Any]:
                return {
                    "img_a": img, "img_c": img, "gt": img, "base_s10": img,
                    "alpha_mask": np.zeros((h, w), dtype=bool), "has_alpha": False,
                    "damaged_mask": np.ones((h, w), dtype=bool), "flow_miss_mask": np.ones((h, w), dtype=bool),
                    "d0_cat_map": np.zeros((h, w), dtype=np.int32),
                    "base_lpips_map": np.full((h, w), 0.2, dtype=np.float32),
                    "halo_valid": np.ones((h, w), dtype=bool),
                    "branches": {
                        "s10": {
                            "pred": img, "w0": img, "w1": img,
                            "mask": np.full((h, w), 0.5, dtype=np.float32),
                            "flow": np.zeros((4, h, w), dtype=np.float32),
                        },
                        "C4b": {
                            "pred": img, "w0": img, "w1": img,
                            "mask": np.full((h, w), 0.5, dtype=np.float32),
                            "flow": np.zeros((4, h, w), dtype=np.float32),
                        },
                    },
                }

        class _MiniCache(_StubCacheMod):
            @staticmethod
            def run_hflip_rife_s10_with_flow(fn: Any, a: Any, c: Any, t: Any) -> Dict[str, Any]:
                return fn(a, c, t)

        events: List[str] = []
        alive_states_at_metrics: List[Tuple[bool, bool]] = []
        orig_cleanup = sb_orch._cleanup_cuda

        def _spy_cleanup(dev: str) -> None:
            events.append("cleanup")
            orig_cleanup(dev)

        def _make_spy_metrics(sel_tracker: _TrackingSelMod, *, record_only_learned: bool) -> Any:
            class _SpyMetrics:
                @staticmethod
                def compute_sample_metrics(**kw: Any) -> Dict[str, Any]:
                    is_base = kw.get("pred") is kw.get("base")
                    if (not record_only_learned) or (not is_base):
                        gc.collect()
                        f_alive = any(r() is not None for r in sel_tracker.feats_refs)
                        o_alive = any(r() is not None for r in sel_tracker.out_refs)
                        alive_states_at_metrics.append((f_alive, o_alive))
                        events.append("metrics")
                    return {
                        "recovery_all_damaged": 0.1, "n_recovered_damaged": 10, "n_damaged": 100,
                        "net_flow_miss_recovery": 0.1, "n_improved_fm": 10, "n_worsened_fm": 0, "n_flow_miss": 100,
                        "delta_lpips_clean": 0.0, "n_clean": 100, "delta_lpips_all": -0.01,
                        "temporal_edge_err_vs_gt": 0.01,
                        "line_art": {"line_f1_1px": 0.3, "line_f1_2px": 0.5, "line_thickness_err_px": 0.1},
                        "halo_ring_8_32px_lpips": 0.1, "halo_available": True, "d0_breakdown": {},
                    }

            return _SpyMetrics

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sample_rows = [
                {"triplet_id": "t0", "clip_id": "c0", "Series_Group_ID": "AKUDAMA_DRIVE", "motion_bucket": "med"},
                {"triplet_id": "t1", "clip_id": "c1", "Series_Group_ID": "AKUDAMA_DRIVE", "motion_bucket": "med"},
            ]

            # 1) Probe: _run_stage0_eval_and_s10_parity_probe
            sel_p = _TrackingSelMod()
            events.clear()
            alive_states_at_metrics.clear()
            with mock.patch.object(sb_orch, "_cleanup_cuda", side_effect=_spy_cleanup):
                sb_orch._run_stage0_eval_and_s10_parity_probe(
                    sample_rows,
                    data_root=root,
                    device="cpu",
                    dry_run_mock=True,
                    bias_g=-3.0,
                    trained_state_path=None,
                    cache_mod=_MiniCache(),
                    selector_mod=sel_p,
                    arms_mod=_MiniArms(),
                    metrics_mod=_make_spy_metrics(sel_p, record_only_learned=False),
                )
            self.assertEqual(len(alive_states_at_metrics), 2)
            self.assertTrue(
                all(state == (False, False) for state in alive_states_at_metrics),
                f"Probe MUST free feats & out BEFORE compute_sample_metrics, got {alive_states_at_metrics}",
            )
            # Veren M5: strict phase order — every selector_forward is followed by cleanup BEFORE metrics
            sf_idxs = [i for i, e in enumerate(events) if e == "selector_forward"]
            m_idxs = [i for i, e in enumerate(events) if e == "metrics"]
            self.assertEqual(len(sf_idxs), 2)
            self.assertEqual(len(m_idxs), 2)
            for sf_i, m_i in zip(sf_idxs, m_idxs):
                self.assertLess(sf_i, m_i)
                self.assertIn("cleanup", events[sf_i + 1 : m_i], f"Probe missing cleanup between forward & metrics: {events}")

            # 2) Evaluator: _evaluate_checkpoints_shared_arms_on_rows
            sel_e = _TrackingSelMod()
            ckpt_p = root / "C3_stub.pt"
            code_sha = sb_orch._code_files_sha256()
            cpu_det = sb_orch._configure_stage_b_cuda_determinism_safe(None, "cpu", dry_run_mock=True)
            m_tmp = sel_e.build_mhss_selector(bias_g=-3.0)
            torch.save(
                {
                    "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                    "selector_arch_version": sb_orch.SELECTOR_ARCH_VERSION,
                    "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
                        "res_block_scale": sb_orch.RES_BLOCK_SCALE,
                        "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
                    "code_sha256": code_sha,
                    "flownet_sha256": "dry_run_mock",
                    "cuda_determinism": cpu_det,
                    "dry_run_mock": True,
                    "pool_name": "C3",
                    "bias_g": -3.0,
                    "model_state_dict": m_tmp.state_dict(),
                },
                str(ckpt_p),
            )
            events.clear()
            alive_states_at_metrics.clear()
            with mock.patch.object(sb_orch, "_cleanup_cuda", side_effect=_spy_cleanup):
                sb_orch._evaluate_checkpoints_shared_arms_on_rows(
                    [(1.0, ckpt_p)],
                    sample_rows[:1],
                    pool_name="C3",
                    tau_values=[0.0, 0.05],
                    models=_MiniArms.build_precheck_v4_models(),
                    data_root=root,
                    device="cpu",
                    dry_run_mock=True,
                    cache_mod=_MiniCache(),
                    selector_mod=sel_e,
                    arms_mod=_MiniArms(),
                    metrics_mod=_make_spy_metrics(sel_e, record_only_learned=True),
                    split_label="hold24",
                    expected_code_sha256=code_sha,
                    expected_flownet_sha256="dry_run_mock",
                    expected_cuda_determinism=cpu_det,
                )
            self.assertEqual(len(alive_states_at_metrics), 2)
            self.assertTrue(
                all(state == (False, False) for state in alive_states_at_metrics),
                f"Evaluator MUST free feats & out BEFORE compute_sample_metrics, got {alive_states_at_metrics}",
            )
            # Veren M5: strict phase order in evaluator — ALL selector_forwards finish, then cleanup, THEN ALL metrics!
            last_sf = max(i for i, e in enumerate(events) if e == "selector_forward")
            first_m = min(i for i, e in enumerate(events) if e == "metrics")
            self.assertLess(last_sf, first_m, f"Evaluator must finish all selector forwards before metrics: {events}")
            self.assertIn("cleanup", events[last_sf + 1 : first_m], f"Evaluator missing cleanup between Phase 2 & Phase 3: {events}")

    def test_wf28_free_vram_guard_blocks_before_hold24_sentinel_and_oof_retry(self) -> None:
        """WF28 28C: dynamic free-VRAM guard blocks eval-only & full BEFORE hold24_opened.json; OOF retry succeeds on 2nd poll & fails on timeout."""
        from unittest import mock
        import torch
        from scripts.stage_b_mhss import selector_and_loss as real_sel

        # 1) Pre-OOF retry: fails poll 1 (4000 MiB), succeeds poll 2 (6000 MiB)
        poll_vals = iter([(4000.0, 8188.0), (6000.0, 8188.0)])
        with mock.patch.object(sb_orch, "_query_cuda_free_total_mib", side_effect=lambda dev: next(poll_vals)):
            got = sb_orch._assert_sufficient_cuda_free_vram(
                "cuda",
                required_free_mib=5756.0,
                context="unit_test_oof_retry",
                wait_timeout_sec=0.5,
                poll_interval_sec=0.01,
                dry_run_mock=False,
            )
        self.assertAlmostEqual(float(got), 6000.0, places=3)

        # 2) Pre-OOF timeout: always 4000 MiB -> RuntimeError
        with mock.patch.object(sb_orch, "_query_cuda_free_total_mib", return_value=(4000.0, 8188.0)):
            with self.assertRaises(RuntimeError):
                sb_orch._assert_sufficient_cuda_free_vram(
                    "cuda",
                    required_free_mib=5756.0,
                    context="unit_test_oof_timeout",
                    wait_timeout_sec=0.04,
                    poll_interval_sec=0.01,
                    dry_run_mock=False,
                )

        # 3) eval-only CUDA non-mock: free VRAM 4000 < 5500 + 256 -> RuntimeError BEFORE build_precheck_v4_models & sentinel!
        code_sha = sb_orch._code_files_sha256()
        det_cuda = {
            "active": True,
            "device_type": "cuda",
            "cudnn_deterministic": True,
            "cudnn_benchmark": False,
            "cudnn_allow_tf32": True,
            "cuda_matmul_allow_tf32": False,
            "torch_version": "2.6.0",
            "cudnn_version": 90100,
            "gpu_name": "RTX 4060 Ti",
        }
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fn_p = root / "06_CHECKPOINTS" / "pretrained" / "flownet.pkl"
            fn_p.parent.mkdir(parents=True, exist_ok=True)
            fn_p.write_bytes(b"fake-flownet-wf28-vram-guard")
            fsha = sb_orch._sha256_file(fn_p)

            out_ev = root / "07_EVAL_RESULTS" / "wf28_vram_eval_only"
            ckpt_d = out_ev / "checkpoints"
            ckpt_d.mkdir(parents=True, exist_ok=True)
            splits = _StubDataMod.load_dev56_and_locked_splits(root / "dummy.csv", allow_custom_counts=True)
            dev56_sha = str(splits["manifest_sha256"])
            valid_sd = real_sel.build_mhss_selector(bias_g=-3.0).state_dict()
            c3_p = ckpt_d / "C3_learned_final.pt"
            c5_p = ckpt_d / "C5_learned_final.pt"
            for pool_n, p_out in (("C3", c3_p), ("C5", c5_p)):
                torch.save(
                    {
                        "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                        "selector_arch_version": sb_orch.SELECTOR_ARCH_VERSION,
                        "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
                        "res_block_scale": sb_orch.RES_BLOCK_SCALE,
                        "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
                        "code_sha256": code_sha,
                        "flownet_sha256": fsha,
                        "cuda_determinism": det_cuda,
                        "dry_run_mock": False,
                        "pool_name": pool_n,
                        "bias_g": -3.0,
                        "model_state_dict": valid_sd,
                    },
                    str(p_out),
                )
            sb_orch._atomic_write_json(
                out_ev / "stage2_refit_meta.json",
                {
                    "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                    "selector_arch_version": sb_orch.SELECTOR_ARCH_VERSION,
                    "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
                        "res_block_scale": sb_orch.RES_BLOCK_SCALE,
                        "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
                    "code_sha256": code_sha,
                    "flownet_sha256": fsha,
                    "cuda_determinism": det_cuda,
                    "dry_run_mock": False,
                    "dev56_manifest_sha256": dev56_sha,
                    "eval_2clip_peak_vram_mib": 5500.0,
                    "tau_c3": 0.0,
                    "tau_c5": 0.0,
                    "c5_is_fallback": False,
                    "c3_ckpt_sha256": sb_orch._sha256_file(c3_p),
                    "c5_ckpt_sha256": sb_orch._sha256_file(c5_p),
                },
            )
            build_called = {"flag": False}

            class _SpyArms(_StubArmsMod):
                @staticmethod
                def build_precheck_v4_models(**kw: Any) -> Dict[str, Any]:
                    build_called["flag"] = True
                    return {"mock": True}

            with mock.patch.object(sb_orch, "_configure_stage_b_cuda_determinism_safe", return_value=det_cuda), \
                 mock.patch.object(sb_orch, "_query_cuda_free_total_mib", return_value=(4000.0, 8188.0)):
                with self.assertRaises(RuntimeError):
                    sb_orch.run_stage_b_pipeline(
                        stage="eval-only",
                        data_root=root,
                        cache_dir=root / "cache",
                        out_dir=out_ev,
                        device="cuda",
                        dry_run_mock=False,
                        seed=42,
                        bootstrap_b=2000,
                        cache_mod=_StubCacheMod(),
                        selector_mod=real_sel,
                        arms_mod=_SpyArms(),
                        oracle_mod=v4_oracle,
                        data_mod=_StubDataMod(),
                        metrics_mod=v3_metrics,
                    )
            self.assertFalse(build_called["flag"], "build_precheck_v4_models MUST NOT be called when free VRAM < required!")
            self.assertFalse((out_ev / "hold24_opened.json").is_file(), "hold24_opened.json MUST NOT be written on VRAM guard block!")

            # 4) full CUDA non-mock: free VRAM drops right before hold24 -> RuntimeError BEFORE sentinel!
            out_full = root / "07_EVAL_RESULTS" / "wf28_vram_full"
            vram_state = {"free": 7400.0}

            def _dyn_free(_dev: str) -> Tuple[float, float]:
                return (vram_state["free"], 8188.0)

            class _FullDataMod:
                @staticmethod
                def load_dev56_and_locked_splits(manifest_csv: Path, allow_custom_counts: bool = False) -> Dict[str, Any]:
                    cal32 = [
                        {"triplet_id": f"cal32_{s}_{k}", "clip_id": f"cal32_{s}_c{k}", "Series_Group_ID": s}
                        for s in sb_orch.DEV_CAL_SERIES
                        for k in range(8)
                    ]
                    hold24 = [
                        {"triplet_id": f"hold24_{s}_{k}", "clip_id": f"hold24_{s}_c{k}", "Series_Group_ID": s}
                        for s in ("NARUTO_GROUP", "SOLO_LEVELING", "WIND_BREAKER")
                        for k in range(2)
                    ]
                    return {"cal32": cal32, "hold24": hold24, "manifest_sha256": dev56_sha}

            class _FullCacheMod(_StubCacheMod):
                @staticmethod
                def extract_and_cache_cal4_crops(rows: Sequence[Mapping[str, Any]], cache_dir: Path, **kw: Any) -> Dict[str, Any]:
                    recs = [
                        {"triplet_id": str(r["triplet_id"]), "clip_id": str(r["clip_id"]), "series": str(r["Series_Group_ID"]), "crop_idx": 0}
                        for r in rows
                    ]
                    return {"records": recs, "fingerprint": {"flownet_sha256": fsha}}

            stub_sel_full = _StubSelectorMod()
            stub_sd_full = stub_sel_full.build_mhss_selector(bias_g=-3.0).state_dict()

            def _train_full(recs, **kw):
                p = Path(kw["ckpt_path"])
                p.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                        "selector_arch_version": sb_orch.SELECTOR_ARCH_VERSION,
                        "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
                        "res_block_scale": sb_orch.RES_BLOCK_SCALE,
                        "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
                        "code_sha256": code_sha,
                        "flownet_sha256": fsha,
                        "cuda_determinism": det_cuda,
                        "dry_run_mock": False,
                        "pool_name": kw["pool_name"],
                        "bias_g": -3.0,
                        "model_state_dict": stub_sd_full,
                    },
                    str(p),
                )
                if p.name == "C5_learned_final.pt":
                    # Simulate another GPU app consuming VRAM right before Stage 3 hold24!
                    vram_state["free"] = 4000.0
                return {"aborted_hold": False, "ckpt_path": str(p), "total_warmup_supervised_px": 500}

            def _eval_full(ckpt, rows, **kw):
                series_here = sorted({str(r["Series_Group_ID"]) for r in rows})
                base_r = []
                tau_r = {float(t): [] for t in kw["tau_values"]}
                for r in rows:
                    s = str(r["Series_Group_ID"])
                    cid = str(r["clip_id"])
                    tid = str(r["triplet_id"])
                    rec_b = _mk_clip_records(kw["split_label"], "base_s10", [s], n_rec=0, dcln=0.0)[0]
                    rec_b["clip_id"] = cid
                    rec_b["triplet_id"] = tid
                    base_r.append(rec_b)
                    for t in kw["tau_values"]:
                        rec_p = _mk_clip_records(kw["split_label"], f"{kw['pool_name']}_learned", [s], n_rec=140, n_dmg=1000, dcln=0.0001)[0]
                        rec_p["clip_id"] = cid
                        rec_p["triplet_id"] = tid
                        tau_r[float(t)].append(rec_p)
                return {"base_records": base_r, "tau_records": tau_r}

            good_probe = {
                "eval_1clip_sec": 0.1,
                "eval_1clip_peak_vram_mib": 5400.0,
                "eval_2clip_peak_vram_mib": 5500.0,
                "s10_v3_vs_v4_parity": {"available": True, "passed": True, "max_abs_diffs": {}},
                "full_inputs_0gt": None,
            }
            with mock.patch.object(sb_orch, "_configure_stage_b_cuda_determinism_safe", return_value=det_cuda), \
                 mock.patch.object(sb_orch, "_query_cuda_free_total_mib", side_effect=_dyn_free), \
                 mock.patch.object(sb_orch, "_measure_step0_delta_clean", return_value=0.0), \
                 mock.patch.object(sb_orch, "_run_stage0_eval_and_s10_parity_probe", return_value=good_probe), \
                 mock.patch.object(sb_orch, "_measure_groupnorm_full_vs_crop_diag", return_value=_mk_valid_invariance_diag()):
                with self.assertRaises(RuntimeError):
                    sb_orch.run_stage_b_pipeline(
                        stage="full",
                        data_root=root,
                        cache_dir=root / "cache",
                        out_dir=out_full,
                        device="cuda",
                        dry_run_mock=False,
                        seed=42,
                        bootstrap_b=2000,
                        bench_steps=100,
                        crop_size=448,
                        microbatch_size=2,
                        grad_accum=4,
                        lambda_clean_grid=(1.0,),
                        tau_grid=(0.0,),
                        oof_vram_wait_timeout_sec=0.0,
                        oof_vram_poll_interval_sec=0.01,
                        cache_mod=_FullCacheMod(),
                        selector_mod=stub_sel_full,
                        arms_mod=_StubArmsMod(),
                        oracle_mod=v4_oracle,
                        data_mod=_FullDataMod(),
                        metrics_mod=v3_metrics,
                        train_run_fn=_train_full,
                        eval_ckpt_fn=_eval_full,
                        bench_step_override=lambda mb, acc, csz: {
                            "passed": True,
                            "effective_microbatch": mb,
                            "effective_grad_accum": acc,
                            "effective_crop_size": csz,
                            "actual_opt_steps": 100,
                            "sec_per_step": 0.02,
                            "peak_cuda_vram_mib": 3500.0,
                        },
                    )
            self.assertFalse((out_full / "hold24_opened.json").is_file(), "full mode MUST block BEFORE hold24_opened.json on low VRAM!")

    def test_wf28_invariance_gates_strict_tf32_and_loso_revalidation(self) -> None:
        """WF28 28C: BENCH_FAILED_CROP_FULL_INVARIANCE, BENCH_FAILED_CROP_FULL_TF32_DRIFT, and strict non-mock gate re-validation."""
        from unittest import mock

        code_sha = sb_orch._code_files_sha256()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cache_d = root / "cache"
            cache_d.mkdir(parents=True, exist_ok=True)

            # 1) strict_passed=False -> BENCH_FAILED_CROP_FULL_INVARIANCE
            out_strict = root / "07_EVAL_RESULTS" / "wf28_inv_strict"
            fail_strict = {**_mk_valid_invariance_diag(), "status": "FAIL_STRICT", "passed": False, "strict_passed": False, "live_passed": False}
            with mock.patch.object(sb_orch, "_measure_groupnorm_full_vs_crop_diag", return_value=fail_strict):
                res_s = sb_orch.run_stage_b_pipeline(
                    stage="bench",
                    data_root=root,
                    cache_dir=cache_d,
                    out_dir=out_strict,
                    device="cpu",
                    dry_run_mock=True,
                    bench_steps=2,
                    cache_mod=_StubCacheMod(),
                    selector_mod=_StubSelectorMod(),
                    arms_mod=_StubArmsMod(),
                    oracle_mod=v4_oracle,
                    data_mod=_StubDataMod(),
                    metrics_mod=v3_metrics,
                    bench_step_override=lambda mb, acc, csz: {
                        "passed": True, "effective_microbatch": mb, "effective_grad_accum": acc,
                        "effective_crop_size": csz, "sec_per_step": 0.01, "peak_cuda_vram_mib": 0.0,
                    },
                )
            self.assertEqual(res_s["status"], "BENCH_FAILED_CROP_FULL_INVARIANCE")
            self.assertIn("crop_full_invariance_diag", res_s)

            # 2) strict_passed=True, live_passed=False -> BENCH_FAILED_CROP_FULL_TF32_DRIFT
            out_tf32 = root / "07_EVAL_RESULTS" / "wf28_inv_tf32"
            fail_tf32 = {**_mk_valid_invariance_diag(), "status": "FAIL_LIVE_TF32", "passed": False, "strict_passed": True, "live_passed": False}
            with mock.patch.object(sb_orch, "_measure_groupnorm_full_vs_crop_diag", return_value=fail_tf32):
                res_t = sb_orch.run_stage_b_pipeline(
                    stage="bench",
                    data_root=root,
                    cache_dir=cache_d,
                    out_dir=out_tf32,
                    device="cpu",
                    dry_run_mock=True,
                    bench_steps=2,
                    cache_mod=_StubCacheMod(),
                    selector_mod=_StubSelectorMod(),
                    arms_mod=_StubArmsMod(),
                    oracle_mod=v4_oracle,
                    data_mod=_StubDataMod(),
                    metrics_mod=v3_metrics,
                    bench_step_override=lambda mb, acc, csz: {
                        "passed": True, "effective_microbatch": mb, "effective_grad_accum": acc,
                        "effective_crop_size": csz, "sec_per_step": 0.01, "peak_cuda_vram_mib": 0.0,
                    },
                )
            self.assertEqual(res_t["status"], "BENCH_FAILED_CROP_FULL_TF32_DRIFT")

            # 3) _validate_stage0_benchmark_gate non-mock rejects not_applicable_mock & corrupted numbers even if status == BENCH_PASS
            bench_p = root / "stage0_benchmark.json"
            good_bench = {
                "status": "BENCH_PASS",
                "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                "selector_arch_version": sb_orch.SELECTOR_ARCH_VERSION,
                "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
                        "res_block_scale": sb_orch.RES_BLOCK_SCALE,
                        "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
                "dry_run_mock": False,
                "code_sha256": code_sha,
                "flownet_sha256": "a1b2c3d4" * 8,
                "cal4_manifest_sha256": "deadbeef" * 8,
                "device": "cuda",
                "seed": 42,
                "bench_steps": 100,
                "actual_opt_steps": 100,
                "effective_microbatch": 2,
                "effective_grad_accum": 4,
                "effective_crop_size": 448,
                "selected_bias_g": -3.0,
                "peak_cuda_vram_mib": 4200.0,
                "eval_2clip_peak_vram_mib": 5100.0,
                "crop_full_invariance_diag": _mk_valid_invariance_diag(),
                "overfit_16": _mk_valid_overfit_16(),
            }
            for bad_diag in (
                {"status": "not_applicable_mock", "applicable": False, "passed": True, "strict_passed": True, "live_passed": True},
                {**_mk_valid_invariance_diag(), "strict_interior_mean_abs_g_diff": 0.05},
                {**_mk_valid_invariance_diag(), "live_interior_max_abs_g_diff": 0.09},
                {**_mk_valid_invariance_diag(), "interior_pixels": 100},
                {**_mk_valid_invariance_diag(), "origin_is_even": False},
            ):
                sb_orch._atomic_write_json(bench_p, {**good_bench, "crop_full_invariance_diag": bad_diag})
                with self.assertRaises(ValueError):
                    sb_orch._validate_stage0_benchmark_gate(
                        bench_p,
                        dry_run_mock=False,
                        code_sha256=code_sha,
                        cal4_manifest_sha256="deadbeef" * 8,
                        expected_device="cuda",
                        expected_flownet_sha256="a1b2c3d4" * 8,
                    )

    def test_wf28_arch_norm_binding_and_even_center_crop_offset_rejection(self) -> None:
        """WF28 28C: odd center-crop offset rejected; missing/mismatched selector_arch_version/norm_type rejected across gate, ckpt, meta, & eval-only."""
        import torch
        from scripts.stage_b_mhss import selector_and_loss as real_sel

        # 1) Even center-crop offset validation
        self.assertEqual(sb_orch._compute_even_center_crop_offset(448, 384, context="test"), 32)
        self.assertEqual(sb_orch._compute_even_center_crop_offset(448, 448, context="test"), 0)
        with self.assertRaises(ValueError):
            sb_orch._compute_even_center_crop_offset(448, 386, context="test_odd_off")  # off=31 odd
        with self.assertRaises(ValueError):
            sb_orch._compute_even_center_crop_offset(448, 385, context="test_odd_cs")  # crop_size odd

        # 2) Gate, ckpt, meta, eval-only reject missing/mismatched selector_arch_version & selector_norm_type
        code_sha = sb_orch._code_files_sha256()
        cpu_det = sb_orch._configure_stage_b_cuda_determinism_safe(None, "cpu", dry_run_mock=True)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bench_p = root / "stage0_benchmark.json"
            base_bench = {
                "status": "BENCH_PASS",
                "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                "selector_arch_version": sb_orch.SELECTOR_ARCH_VERSION,
                "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
                        "res_block_scale": sb_orch.RES_BLOCK_SCALE,
                        "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
                "dry_run_mock": False,
                "code_sha256": code_sha,
                "flownet_sha256": "a1b2c3d4" * 8,
                "cal4_manifest_sha256": "deadbeef" * 8,
                "device": "cuda",
                "seed": 42,
                "bench_steps": 100,
                "actual_opt_steps": 100,
                "effective_microbatch": 2,
                "effective_grad_accum": 4,
                "effective_crop_size": 448,
                "selected_bias_g": -3.0,
                "peak_cuda_vram_mib": 4200.0,
                "eval_2clip_peak_vram_mib": 5100.0,
                "crop_full_invariance_diag": _mk_valid_invariance_diag(),
                "overfit_16": _mk_valid_overfit_16(),
            }
            for bad_patch in (
                {"selector_arch_version": "mhss_v2_gn"},
                {"selector_norm_type": "groupnorm"},
            ):
                sb_orch._atomic_write_json(bench_p, {**base_bench, **bad_patch})
                with self.assertRaises(ValueError):
                    sb_orch._validate_stage0_benchmark_gate(
                        bench_p,
                        dry_run_mock=False,
                        code_sha256=code_sha,
                        cal4_manifest_sha256="deadbeef" * 8,
                        expected_device="cuda",
                        expected_flownet_sha256="a1b2c3d4" * 8,
                    )

            # Checkpoint & eval-only pre-sentinel rejection
            out_p = root / "07_EVAL_RESULTS" / "wf28_arch_eval"
            ckpt_d = out_p / "checkpoints"
            ckpt_d.mkdir(parents=True, exist_ok=True)
            splits = _StubDataMod.load_dev56_and_locked_splits(root / "dummy.csv", allow_custom_counts=True)
            dev56_sha = str(splits["manifest_sha256"])
            valid_sd = real_sel.build_mhss_selector(bias_g=-3.0).state_dict()
            c3_p = ckpt_d / "C3_learned_final.pt"
            c5_p = ckpt_d / "C5_learned_final.pt"

            torch.save(
                {
                    "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                    "selector_arch_version": "mhss_v2_gn",  # WRONG
                    "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
                        "res_block_scale": sb_orch.RES_BLOCK_SCALE,
                        "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
                    "code_sha256": code_sha,
                    "flownet_sha256": "dry_run_mock",
                    "cuda_determinism": cpu_det,
                    "dry_run_mock": True,
                    "pool_name": "C3",
                    "bias_g": -3.0,
                    "model_state_dict": valid_sd,
                },
                str(c3_p),
            )
            torch.save(
                {
                    "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                    "selector_arch_version": sb_orch.SELECTOR_ARCH_VERSION,
                    "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
                        "res_block_scale": sb_orch.RES_BLOCK_SCALE,
                        "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
                    "code_sha256": code_sha,
                    "flownet_sha256": "dry_run_mock",
                    "cuda_determinism": cpu_det,
                    "dry_run_mock": True,
                    "pool_name": "C5",
                    "bias_g": -3.0,
                    "model_state_dict": valid_sd,
                },
                str(c5_p),
            )
            sb_orch._atomic_write_json(
                out_p / "stage2_refit_meta.json",
                {
                    "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                    "selector_arch_version": sb_orch.SELECTOR_ARCH_VERSION,
                    "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
                        "res_block_scale": sb_orch.RES_BLOCK_SCALE,
                        "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
                    "code_sha256": code_sha,
                    "flownet_sha256": "dry_run_mock",
                    "cuda_determinism": cpu_det,
                    "dry_run_mock": True,
                    "dev56_manifest_sha256": dev56_sha,
                    "tau_c3": 0.0,
                    "tau_c5": 0.0,
                    "c5_is_fallback": False,
                    "c3_ckpt_sha256": sb_orch._sha256_file(c3_p),
                    "c5_ckpt_sha256": sb_orch._sha256_file(c5_p),
                },
            )
            # Evaluator rejects mismatched C3 arch
            with self.assertRaises(ValueError):
                sb_orch._evaluate_checkpoints_shared_arms_on_rows(
                    [(1.0, c3_p)],
                    [],
                    pool_name="C3",
                    tau_values=[0.0],
                    models={},
                    data_root=root,
                    device="cpu",
                    dry_run_mock=True,
                    cache_mod=_StubCacheMod(),
                    selector_mod=real_sel,
                    arms_mod=_StubArmsMod(),
                    metrics_mod=v3_metrics,
                    split_label="hold24",
                    expected_code_sha256=code_sha,
                    expected_flownet_sha256="dry_run_mock",
                    expected_cuda_determinism=cpu_det,
                )
            # eval-only rejects BEFORE creating hold24_opened.json
            with self.assertRaises(ValueError):
                sb_orch.run_stage_b_pipeline(
                    stage="eval-only",
                    data_root=root,
                    cache_dir=root / "cache",
                    out_dir=out_p,
                    device="cpu",
                    dry_run_mock=True,
                    cache_mod=_StubCacheMod(),
                    selector_mod=real_sel,
                    arms_mod=_StubArmsMod(),
                    oracle_mod=v4_oracle,
                    data_mod=_StubDataMod(),
                    metrics_mod=v3_metrics,
                )
            self.assertFalse((out_p / "hold24_opened.json").is_file())

            # Non-mock CUDA prevalidation rejects missing eval_2clip_peak_vram_mib in stage2_refit_meta.json
            det_cuda = {
                "active": True,
                "device_type": "cuda",
                "cudnn_deterministic": True,
                "cudnn_benchmark": False,
                "cudnn_allow_tf32": True,
                "cuda_matmul_allow_tf32": False,
                "torch_version": "2.6.0",
                "cudnn_version": 90100,
                "gpu_name": "RTX 4060 Ti",
            }
            meta_cuda_p = root / "stage2_refit_meta_cuda.json"
            sb_orch._atomic_write_json(
                meta_cuda_p,
                {
                    "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                    "selector_arch_version": sb_orch.SELECTOR_ARCH_VERSION,
                    "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
                        "res_block_scale": sb_orch.RES_BLOCK_SCALE,
                        "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
                    "code_sha256": code_sha,
                    "flownet_sha256": "a1b2c3d4" * 8,
                    "cuda_determinism": det_cuda,
                    "dry_run_mock": False,
                    "dev56_manifest_sha256": dev56_sha,
                    "tau_c3": 0.0,
                    "tau_c5": 0.0,
                    "c3_ckpt_sha256": sb_orch._sha256_file(c3_p),
                    "c5_ckpt_sha256": sb_orch._sha256_file(c5_p),
                },
            )
            with self.assertRaises(ValueError):
                sb_orch._prevalidate_hold24_checkpoints_and_meta(
                    c3_p,
                    c5_p,
                    meta_cuda_p,
                    expected_code_sha256=code_sha,
                    expected_dev56_sha256=dev56_sha,
                    expected_dry_run_mock=False,
                    allowed_tau_grid=(0.0,),
                    verify_torch_payload=False,
                    expected_flownet_sha256="a1b2c3d4" * 8,
                    expected_cuda_determinism=det_cuda,
                )

    def test_wf28_rev2_647_648_m4_m5_strict_gate_and_tf32_recovery(self) -> None:
        """WF28 Rev 2: #647 (peak/eval2 None/0/-1), #648 (margin/origin/neg-diff/passed/crop_hw), Claude1 M4 (sm drift), Veren M5 (TF32 toggle+finally)."""
        from unittest import mock
        import torch

        code_sha = sb_orch._code_files_sha256()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bench_p = root / "stage0_benchmark.json"
            good_bench = {
                "status": "BENCH_PASS",
                "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                "selector_arch_version": sb_orch.SELECTOR_ARCH_VERSION,
                "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
                        "res_block_scale": sb_orch.RES_BLOCK_SCALE,
                        "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
                "dry_run_mock": False,
                "code_sha256": code_sha,
                "flownet_sha256": "a1b2c3d4" * 8,
                "cal4_manifest_sha256": "deadbeef" * 8,
                "device": "cuda",
                "seed": 42,
                "bench_steps": 100,
                "actual_opt_steps": 100,
                "effective_microbatch": 2,
                "effective_grad_accum": 4,
                "effective_crop_size": 448,
                "selected_bias_g": -3.0,
                "peak_cuda_vram_mib": 4200.0,
                "eval_2clip_peak_vram_mib": 5100.0,
                "crop_full_invariance_diag": _mk_valid_invariance_diag(),
                "overfit_16": _mk_valid_overfit_16(),
            }
            # Sanity: good_bench passes
            sb_orch._atomic_write_json(bench_p, good_bench)
            sb_orch._validate_stage0_benchmark_gate(
                bench_p,
                dry_run_mock=False,
                code_sha256=code_sha,
                cal4_manifest_sha256="deadbeef" * 8,
                expected_device="cuda",
                expected_flownet_sha256="a1b2c3d4" * 8,
            )

            # 1) Blocker #647: peak_cuda_vram_mib or eval_2clip_peak_vram_mib in (None, 0.0, -1.0) MUST fail
            for field in ("peak_cuda_vram_mib", "eval_2clip_peak_vram_mib"):
                for bad_val in (None, 0.0, -1.0):
                    doc = dict(good_bench)
                    if bad_val is None:
                        doc.pop(field, None)
                    else:
                        doc[field] = bad_val
                    sb_orch._atomic_write_json(bench_p, doc)
                    with self.assertRaises(ValueError, msg=f"#647 failed to reject {field}={bad_val!r}"):
                        sb_orch._validate_stage0_benchmark_gate(
                            bench_p,
                            dry_run_mock=False,
                            code_sha256=code_sha,
                            cal4_manifest_sha256="deadbeef" * 8,
                            expected_device="cuda",
                            expected_flownet_sha256="a1b2c3d4" * 8,
                        )

            # 2) Blocker #648: margin=0/8/True, origin=[1,1]/[-2,0], negative diffs, passed=False, crop_hw mismatch
            for bad_patch in (
                {"interior_margin_px": 0},
                {"interior_margin_px": 8},
                {"interior_margin_px": True},
                {"crop_origin_yx": [1, 1], "origin_is_even": True},
                {"crop_origin_yx": [-2, 0], "origin_is_even": True},
                {"strict_interior_mean_abs_g_diff": -1e-5},
                {"strict_interior_max_abs_g_diff": -1e-5},
                {"live_interior_mean_abs_g_diff": -1e-5},
                {"live_interior_max_abs_g_diff": -1e-5},
                {"passed": False},
                {"crop_hw": [384, 384]},
            ):
                bad_diag = {**_mk_valid_invariance_diag(), **bad_patch}
                sb_orch._atomic_write_json(bench_p, {**good_bench, "crop_full_invariance_diag": bad_diag})
                with self.assertRaises(ValueError, msg=f"#648 failed to reject diag patch {bad_patch!r}"):
                    sb_orch._validate_stage0_benchmark_gate(
                        bench_p,
                        dry_run_mock=False,
                        code_sha256=code_sha,
                        cal4_manifest_sha256="deadbeef" * 8,
                        expected_device="cuda",
                        expected_flownet_sha256="a1b2c3d4" * 8,
                    )

            # 3) Claude1 M4: selector_mod with mismatched SELECTOR_ARCH_VERSION / SELECTOR_NORM_TYPE rejected fail-closed
            class _DriftSel(_StubSelectorMod):
                SELECTOR_ARCH_VERSION = "mhss_v99_wrong"
                SELECTOR_NORM_TYPE = sb_orch.SELECTOR_NORM_TYPE

            with self.assertRaises(ValueError):
                sb_orch.run_stage_b_pipeline(
                    stage="bench",
                    data_root=root,
                    cache_dir=root / "cache",
                    out_dir=root / "07_EVAL_RESULTS" / "wf28_m4_drift",
                    device="cpu",
                    dry_run_mock=True,
                    bench_steps=2,
                    cache_mod=_StubCacheMod(),
                    selector_mod=_DriftSel(),
                    arms_mod=_StubArmsMod(),
                    oracle_mod=v4_oracle,
                    data_mod=_StubDataMod(),
                    metrics_mod=v3_metrics,
                )

            # 4) Veren M5: Tier 1 strict pass disables TF32 and ALWAYS restores B' in finally (normal + exception path!)
            tf32_log: List[Tuple[bool, bool]] = []
            restore_calls: List[str] = []
            orig_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
            orig_matmul_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)

            def _fake_restore(_cm: Any, dev: str, *, dry_run_mock: bool = False) -> Dict[str, Any]:
                torch.backends.cudnn.allow_tf32 = True
                torch.backends.cuda.matmul.allow_tf32 = False
                restore_calls.append(dev)
                return {"active": True, "device_type": "cuda"}

            class _Tf32SpySel:
                def __init__(self, *, fail_on_strict: bool = False) -> None:
                    self.fail_on_strict = fail_on_strict
                    self.fwd_calls = 0

                def build_mhss_selector(self, *, bias_g: float = -3.0) -> Any:
                    outer = self

                    class _M(torch.nn.Module):
                        def __init__(self_m) -> None:
                            super().__init__()
                            self_m.p = torch.nn.Parameter(torch.zeros(1))

                        def to(self_m, *a: Any, **kw: Any) -> Any:
                            return self_m

                        def forward(self_m, feats: Any, base_t: Any, src_t: Any, *, tau: float = 0.0) -> Dict[str, Any]:
                            outer.fwd_calls += 1
                            tf32_log.append((bool(torch.backends.cudnn.allow_tf32), bool(torch.backends.cuda.matmul.allow_tf32)))
                            if outer.fail_on_strict and (not bool(torch.backends.cudnn.allow_tf32)):
                                raise RuntimeError("CUDA out of memory during strict TF32 pass")
                            g_eff = torch.full((base_t.shape[0], 1, base_t.shape[2], base_t.shape[3]), 0.1, dtype=torch.float32)
                            return {"pred": base_t.clone(), "g_eff": g_eff}

                    return _M()

                @staticmethod
                def build_zero_gt_selector_features(inp_b: Mapping[str, Any], *, pool_name: str, device: Any = "cpu", **kw: Any) -> Any:
                    base_t = torch.from_numpy(np.ascontiguousarray(np.transpose(np.asarray(inp_b["base_s10"]), (2, 0, 1)))).unsqueeze(0).float()
                    return base_t, base_t, base_t.unsqueeze(1).repeat(1, 4, 1, 1, 1)

            fh, fw, cs = 320, 320, 260
            full_inp = {"base_s10": np.full((fh, fw, 3), 0.5, dtype=np.float32)}
            ckpt_ov = root / "ov_tf32.pt"
            torch.save(
                {
                    "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                    "selector_arch_version": sb_orch.SELECTOR_ARCH_VERSION,
                    "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
                        "res_block_scale": sb_orch.RES_BLOCK_SCALE,
                        "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
                    "model_state_dict": _Tf32SpySel().build_mhss_selector().state_dict(),
                },
                str(ckpt_ov),
            )
            try:
                # 4a) Normal path: live pass sees (True, False), strict pass sees (False, False), finally restores (True, False)
                torch.backends.cudnn.allow_tf32 = True
                torch.backends.cuda.matmul.allow_tf32 = False
                tf32_log.clear()
                restore_calls.clear()
                with mock.patch.object(sb_orch, "_configure_stage_b_cuda_determinism_safe", side_effect=_fake_restore):
                    diag_ok = sb_orch._measure_groupnorm_full_vs_crop_diag(
                        [],
                        selector_mod=_Tf32SpySel(fail_on_strict=False),
                        device="cuda",
                        bias_g=-3.0,
                        trained_state_path=ckpt_ov,
                        full_frame_inputs_0gt=full_inp,
                        crop_origin_yx=(16, 16),
                        crop_size=cs,
                        dry_run_mock=False,
                    )
                self.assertTrue(diag_ok["strict_passed"])
                self.assertEqual(diag_ok["crop_origin_yx"], [16, 16])
                # First 2 calls are live pass (True, False), next 2 calls are strict pass (False, False)
                self.assertEqual(tf32_log[:2], [(True, False), (True, False)])
                self.assertEqual(tf32_log[2:4], [(False, False), (False, False)])
                self.assertEqual(len(restore_calls), 1)
                self.assertTrue(bool(torch.backends.cudnn.allow_tf32))
                self.assertFalse(bool(torch.backends.cuda.matmul.allow_tf32))

                # 4b) Exception path (OOM during strict pass): finally STILL restores B'!
                tf32_log.clear()
                restore_calls.clear()
                with mock.patch.object(sb_orch, "_configure_stage_b_cuda_determinism_safe", side_effect=_fake_restore):
                    with self.assertRaises(RuntimeError):
                        sb_orch._measure_groupnorm_full_vs_crop_diag(
                            [],
                            selector_mod=_Tf32SpySel(fail_on_strict=True),
                            device="cuda",
                            bias_g=-3.0,
                            trained_state_path=ckpt_ov,
                            full_frame_inputs_0gt=full_inp,
                            crop_origin_yx=(16, 16),
                            crop_size=cs,
                            dry_run_mock=False,
                        )
                self.assertEqual(len(restore_calls), 1, "finally MUST restore B' even on exception!")
                self.assertTrue(bool(torch.backends.cudnn.allow_tf32))
                self.assertFalse(bool(torch.backends.cuda.matmul.allow_tf32))
            finally:
                torch.backends.cudnn.allow_tf32 = orig_cudnn_tf32
                torch.backends.cuda.matmul.allow_tf32 = orig_matmul_tf32

    def test_wf28_rev3_651_652_veren_m1_m2_regressions(self) -> None:
        """WF28 Rev 3: #651 (4 top-level diffs), #652 (pre-fold max(train,eval2)+256), Veren M1 (eval2<=0), Veren M2 (interior_pixels exact)."""
        from unittest import mock

        code_sha = sb_orch._code_files_sha256()
        det_cuda = {
            "active": True,
            "device_type": "cuda",
            "cudnn_deterministic": True,
            "cudnn_benchmark": False,
            "cudnn_allow_tf32": True,
            "cuda_matmul_allow_tf32": False,
            "torch_version": "2.6.0",
            "cudnn_version": 90100,
            "gpu_name": "RTX 4060 Ti",
        }
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bench_p = root / "stage0_benchmark.json"
            good_bench = {
                "status": "BENCH_PASS",
                "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                "selector_arch_version": sb_orch.SELECTOR_ARCH_VERSION,
                "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
                        "res_block_scale": sb_orch.RES_BLOCK_SCALE,
                        "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
                "dry_run_mock": False,
                "code_sha256": code_sha,
                "flownet_sha256": "a1b2c3d4" * 8,
                "cuda_determinism": det_cuda,
                "cal4_manifest_sha256": "deadbeef" * 8,
                "device": "cuda",
                "seed": 42,
                "bench_steps": 100,
                "actual_opt_steps": 100,
                "effective_microbatch": 2,
                "effective_grad_accum": 4,
                "effective_crop_size": 448,
                "selected_bias_g": -3.0,
                "peak_cuda_vram_mib": 4200.0,
                "eval_2clip_peak_vram_mib": 5100.0,
                "crop_full_invariance_diag": _mk_valid_invariance_diag(),
                "overfit_16": _mk_valid_overfit_16(),
            }

            # 1) Blocker #651: None, True, -1e-5 on any of the 4 top-level diff metrics MUST fail
            for top_k in ("max_abs_pred_diff", "mean_abs_pred_diff", "max_abs_g_diff", "mean_abs_g_diff"):
                for bad_v in (None, True, -1e-5):
                    bad_diag = {**_mk_valid_invariance_diag(), top_k: bad_v}
                    sb_orch._atomic_write_json(bench_p, {**good_bench, "crop_full_invariance_diag": bad_diag})
                    with self.assertRaises(ValueError, msg=f"#651 failed to reject {top_k}={bad_v!r}"):
                        sb_orch._validate_stage0_benchmark_gate(
                            bench_p,
                            dry_run_mock=False,
                            code_sha256=code_sha,
                            cal4_manifest_sha256="deadbeef" * 8,
                            expected_device="cuda",
                            expected_flownet_sha256="a1b2c3d4" * 8,
                            expected_cuda_determinism=det_cuda,
                        )

            # 2) Veren M2: interior_pixels=4096 with crop_hw=[448,448] (expected 65536) MUST fail
            bad_int_diag = {**_mk_valid_invariance_diag(), "interior_pixels": 4096}
            sb_orch._atomic_write_json(bench_p, {**good_bench, "crop_full_invariance_diag": bad_int_diag})
            with self.assertRaises(ValueError, msg="Veren M2 failed to reject interior_pixels=4096 for 448x448"):
                sb_orch._validate_stage0_benchmark_gate(
                    bench_p,
                    dry_run_mock=False,
                    code_sha256=code_sha,
                    cal4_manifest_sha256="deadbeef" * 8,
                    expected_device="cuda",
                    expected_flownet_sha256="a1b2c3d4" * 8,
                    expected_cuda_determinism=det_cuda,
                )

            # 3) Veren M1: --stage bench non-mock CUDA with probe eval_2clip_peak_vram_mib <= 0 -> BENCH_FAILED_VRAM
            fn_p = root / "06_CHECKPOINTS" / "pretrained" / "flownet.pkl"
            fn_p.parent.mkdir(parents=True, exist_ok=True)
            fn_p.write_bytes(b"fake-flownet-rev3")
            fsha = sb_orch._sha256_file(fn_p)
            out_m1 = root / "07_EVAL_RESULTS" / "wf28_rev3_m1"
            zero_probe = {
                "eval_1clip_sec": 0.1,
                "eval_1clip_peak_vram_mib": 0.0,
                "eval_2clip_peak_vram_mib": 0.0,
                "s10_v3_vs_v4_parity": {"available": True, "passed": True, "max_abs_diffs": {}},
                "full_inputs_0gt": None,
            }
            with mock.patch.object(sb_orch, "_configure_stage_b_cuda_determinism_safe", return_value=det_cuda), \
                 mock.patch.object(sb_orch, "_query_cuda_free_total_mib", return_value=(7400.0, 8188.0)), \
                 mock.patch.object(sb_orch, "_measure_step0_delta_clean", return_value=0.0), \
                 mock.patch.object(sb_orch, "_run_stage0_eval_and_s10_parity_probe", return_value=zero_probe), \
                 mock.patch.object(sb_orch, "_measure_groupnorm_full_vs_crop_diag", return_value=_mk_valid_invariance_diag()):
                res_m1 = sb_orch.run_stage_b_pipeline(
                    stage="bench",
                    data_root=root,
                    cache_dir=root / "cache",
                    out_dir=out_m1,
                    device="cuda",
                    dry_run_mock=False,
                    seed=42,
                    bench_steps=100,
                    crop_size=448,
                    microbatch_size=2,
                    grad_accum=4,
                    cache_mod=_StubCacheMod(),
                    selector_mod=_StubSelectorMod(),
                    arms_mod=_StubArmsMod(),
                    oracle_mod=v4_oracle,
                    data_mod=_StubDataMod(),
                    metrics_mod=v3_metrics,
                    bench_step_override=lambda mb, acc, csz: {
                        "passed": True,
                        "effective_microbatch": mb,
                        "effective_grad_accum": acc,
                        "effective_crop_size": csz,
                        "actual_opt_steps": 100,
                        "sec_per_step": 0.02,
                        "peak_cuda_vram_mib": 3500.0,
                    },
                )
            self.assertEqual(res_m1["status"], "BENCH_FAILED_VRAM")

            # 4) Blocker #652: pre-fold guard rejects free=4600 MiB when train=4200, eval2=5100 (max+256=5356) BEFORE training!
            out_652 = root / "07_EVAL_RESULTS" / "wf28_rev3_652"
            out_652.mkdir(parents=True, exist_ok=True)
            cal4_rows = _StubCacheMod.load_sterile_cal4_train_rows(root)
            cal4_sha = sb_orch._compute_rows_manifest_sha256(cal4_rows)
            sb_orch._atomic_write_json(
                out_652 / "stage0_benchmark.json",
                {**good_bench, "flownet_sha256": fsha, "cal4_manifest_sha256": cal4_sha},
            )
            train_called = {"flag": False}

            def _train_should_not_run(recs, **kw):
                train_called["flag"] = True
                return {"aborted_hold": False, "ckpt_path": str(kw["ckpt_path"]), "total_warmup_supervised_px": 100}

            class _CacheWithFlowSha(_StubCacheMod):
                @staticmethod
                def extract_and_cache_cal4_crops(rows: Sequence[Mapping[str, Any]], cache_dir: Path, **kw: Any) -> Dict[str, Any]:
                    base = _StubCacheMod.extract_and_cache_cal4_crops(rows, cache_dir, **kw)
                    base["fingerprint"] = {"flownet_sha256": fsha}
                    return base

            with mock.patch.object(sb_orch, "_configure_stage_b_cuda_determinism_safe", return_value=det_cuda), \
                 mock.patch.object(sb_orch, "_query_cuda_free_total_mib", return_value=(4600.0, 8188.0)):
                with self.assertRaises(RuntimeError):
                    sb_orch.run_stage_b_pipeline(
                        stage="loso",
                        data_root=root,
                        cache_dir=root / "cache",
                        out_dir=out_652,
                        device="cuda",
                        dry_run_mock=False,
                        seed=42,
                        bootstrap_b=2000,
                        lambda_clean_grid=(1.0,),
                        tau_grid=(0.0,),
                        cache_mod=_CacheWithFlowSha(),
                        selector_mod=_StubSelectorMod(),
                        arms_mod=_StubArmsMod(),
                        oracle_mod=v4_oracle,
                        data_mod=_StubDataMod(),
                        metrics_mod=v3_metrics,
                        train_run_fn=_train_should_not_run,
                        eval_ckpt_fn=lambda ckpt, rows, **kw: {"base_records": [], "tau_records": {0.0: []}},
                    )
            self.assertFalse(train_called["flag"], "#652: pre-fold guard MUST block BEFORE training when free=4600 < max(4200,5100)+256!")

    def test_wf29_vram_cleanup_entry_diag_and_fullframe_metrics_diag(self) -> None:
        """WF29 29C: _cleanup_cuda post-overfit_16 & pre-reset_peak_memory_stats + probe_entry_vram_diag + probe_fullframe_metrics_diag."""
        from unittest import mock
        import torch

        h, w = 32, 32
        img = np.full((h, w, 3), 0.5, dtype=np.float32)
        events: List[str] = []
        orig_cleanup = sb_orch._cleanup_cuda

        def _spy_cleanup(dev: str) -> None:
            events.append("cleanup")
            orig_cleanup(dev)

        class _SpySel(_StubSelectorMod):
            def run_overfit_16_crops_sanity(self, *args: Any, **kw: Any) -> Dict[str, Any]:
                events.append("overfit_16")
                return {
                    **_mk_valid_overfit_16(),
                    "total_warmup_supervised_px": 1000,
                    "final_delta_clean": 0.0,
                }

        class _FullArms(_StubArmsMod):
            @staticmethod
            def build_precheck_v4_models(**kw: Any) -> Dict[str, Any]:
                return {
                    "rife_s10_fn": lambda a, c, t: {
                        "pred": img, "w0": img, "w1": img,
                        "mask": np.full((h, w), 0.5, dtype=np.float32),
                        "flow": np.zeros((4, h, w), dtype=np.float32),
                    },
                    "rife_c4b_fn": lambda a, c, t: {
                        "pred": img, "w0": img, "w1": img,
                        "mask": np.full((h, w), 0.5, dtype=np.float32),
                        "flow": np.zeros((4, h, w), dtype=np.float32),
                    },
                    "lpips_spatial_fn": lambda a, b: np.full((h, w), 0.1, dtype=np.float32),
                }

            @staticmethod
            def run_multiscale_arms_on_sample(row: Mapping[str, Any], models: Mapping[str, Any], **kw: Any) -> Dict[str, Any]:
                return {
                    "img_a": img, "img_c": img, "gt": img, "base_s10": img,
                    "alpha_mask": np.zeros((h, w), dtype=bool), "has_alpha": False,
                    "damaged_mask": np.ones((h, w), dtype=bool), "flow_miss_mask": np.ones((h, w), dtype=bool),
                    "d0_cat_map": np.zeros((h, w), dtype=np.int32),
                    "base_lpips_map": np.full((h, w), 0.2, dtype=np.float32),
                    "halo_valid_region_mask": np.ones((h, w), dtype=bool),
                    "branches": {
                        "s10": {
                            "pred": img, "w0": img, "w1": img,
                            "mask": np.full((h, w), 0.5, dtype=np.float32),
                            "flow": np.zeros((4, h, w), dtype=np.float32),
                        },
                        "C4b": {
                            "pred": img, "w0": img, "w1": img,
                            "mask": np.full((h, w), 0.5, dtype=np.float32),
                            "flow": np.zeros((4, h, w), dtype=np.float32),
                        },
                    },
                }

        class _FullCache(_StubCacheMod):
            @staticmethod
            def run_hflip_rife_s10_with_flow(fn: Any, a: Any, c: Any, t: Any) -> Dict[str, Any]:
                return fn(a, c, t)

            @staticmethod
            def build_stage_b_extractor_models(**kw: Any) -> Dict[str, Any]:
                return {
                    "rife_s10_fn": lambda a, c, t: {
                        "pred": img, "w0": img, "w1": img,
                        "mask": np.full((h, w), 0.5, dtype=np.float32),
                        "flow": np.zeros((4, h, w), dtype=np.float32),
                    }
                }

        class _SpySelFeatures(_SpySel):
            @staticmethod
            def build_zero_gt_selector_features(inp_b: Mapping[str, Any], *, pool_name: str, device: Any = "cpu") -> Any:
                arr = np.asarray(inp_b["base_s10"], dtype=np.float32)
                if arr.ndim == 3 and arr.shape[-1] == 3:
                    base_t = torch.from_numpy(np.ascontiguousarray(np.transpose(arr, (2, 0, 1)))).unsqueeze(0).float()
                else:
                    base_t = torch.as_tensor(arr, dtype=torch.float32)
                return base_t, base_t, base_t.unsqueeze(1).repeat(1, 4, 1, 1, 1)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_d = root / "07_EVAL_RESULTS" / "wf29_vram_diag"
            cache_d = root / "cache"
            cache_d.mkdir(parents=True, exist_ok=True)
            with mock.patch.object(sb_orch, "_cleanup_cuda", side_effect=_spy_cleanup), \
                 mock.patch.object(sb_orch, "_cuda_mem_snapshot", side_effect=lambda d: (events.append("snap"), {"alloc_mib": 0.0, "resv_mib": 100.0, "free_mib": 7000.0})[1]):
                res = sb_orch.run_stage_b_pipeline(
                    stage="bench",
                    data_root=root,
                    cache_dir=cache_d,
                    out_dir=out_d,
                    device="cpu",
                    dry_run_mock=True,
                    bench_steps=2,
                    cache_mod=_FullCache(),
                    selector_mod=_SpySelFeatures(),
                    arms_mod=_FullArms(),
                    oracle_mod=v4_oracle,
                    data_mod=_StubDataMod(),
                    metrics_mod=v3_metrics,
                    bench_step_override=lambda mb, acc, csz: {
                        "passed": True, "effective_microbatch": mb, "effective_grad_accum": acc,
                        "effective_crop_size": csz, "sec_per_step": 0.01, "peak_cuda_vram_mib": 0.0,
                    },
                )
            self.assertEqual(res["status"], "BENCH_PASS")
            # Verify cleanup ran after overfit_16 AND between pre_cleanup snap and post_cleanup snap!
            ov_i = events.index("overfit_16")
            snap_idxs = [i for i, e in enumerate(events) if e == "snap"]
            self.assertGreaterEqual(len(snap_idxs), 2)
            self.assertIn("cleanup", events[ov_i + 1 : snap_idxs[0]], f"Missing post-overfit_16 cleanup: {events}")
            self.assertIn("cleanup", events[snap_idxs[0] + 1 : snap_idxs[1]], f"Missing pre-reset cleanup in probe: {events}")

            # Verify probe_entry_vram_diag & probe_fullframe_metrics_diag persisted to JSON & MD
            disk_j = json.loads((out_d / "stage0_benchmark.json").read_text(encoding="utf-8"))
            self.assertIn("probe_entry_vram_diag", disk_j)
            self.assertIn("pre_cleanup", disk_j["probe_entry_vram_diag"])
            self.assertIn("post_cleanup", disk_j["probe_entry_vram_diag"])
            self.assertIn("probe_fullframe_metrics_diag", disk_j)
            self.assertEqual(len(disk_j["probe_fullframe_metrics_diag"]), 2)
            for entry in disk_j["probe_fullframe_metrics_diag"]:
                for req_k in ("clip_id", "recovery_all_damaged", "delta_lpips_clean", "delta_lpips_all", "n_damaged", "n_clean", "g_mean", "g_p90", "g_frac_gt_0"):
                    self.assertIn(req_k, entry)
            md_txt = (out_d / "stage0_benchmark.md").read_text(encoding="utf-8")
            self.assertIn("Probe Entry VRAM", md_txt)
            self.assertIn("Diagnostik 1080p Full-Frame Probe", md_txt)

    def test_wf29_hardening_655_656_657_658_659_and_arch_overfit_gates(self) -> None:
        """WF29 29C: #655 (full_hw/origin bounds), #656 (PASS stderr log), #657 (no eval_1clip fallback), #658 (pre-fold retry C3>=1 & C5), #659 (pred_np ref release), & WF29 arch/overfit gate."""
        import gc
        import io
        import weakref
        from contextlib import redirect_stderr
        from unittest import mock
        import torch

        code_sha = sb_orch._code_files_sha256()
        det_cuda = {
            "active": True,
            "device_type": "cuda",
            "cudnn_deterministic": True,
            "cudnn_benchmark": False,
            "cudnn_allow_tf32": True,
            "cuda_matmul_allow_tf32": False,
            "torch_version": "2.6.0",
            "cudnn_version": 90100,
            "gpu_name": "RTX 4060 Ti",
        }

        # 1) Hardening #656: _assert_sufficient_cuda_free_vram logs PASS to stderr
        buf = io.StringIO()
        with mock.patch.object(sb_orch, "_query_cuda_free_total_mib", return_value=(7000.0, 8188.0)):
            with redirect_stderr(buf):
                got_free = sb_orch._assert_sufficient_cuda_free_vram(
                    "cuda", required_free_mib=5500.0, context="test_656_pass", wait_timeout_sec=0.0, dry_run_mock=False
                )
        self.assertAlmostEqual(float(got_free), 7000.0, places=2)
        self.assertIn("PASS", buf.getvalue())
        self.assertIn("test_656_pass", buf.getvalue())

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bench_p = root / "stage0_benchmark.json"
            good_bench = {
                "status": "BENCH_PASS",
                "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                "selector_arch_version": sb_orch.SELECTOR_ARCH_VERSION,
                "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
                "res_block_scale": sb_orch.RES_BLOCK_SCALE,
                "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
                "dry_run_mock": False,
                "code_sha256": code_sha,
                "flownet_sha256": "a1b2c3d4" * 8,
                "cuda_determinism": det_cuda,
                "cal4_manifest_sha256": "deadbeef" * 8,
                "device": "cuda",
                "seed": 42,
                "bench_steps": 100,
                "actual_opt_steps": 100,
                "effective_microbatch": 2,
                "effective_grad_accum": 4,
                "effective_crop_size": 448,
                "selected_bias_g": -3.0,
                "peak_cuda_vram_mib": 2540.0,
                "eval_2clip_peak_vram_mib": 6140.0,
                "crop_full_invariance_diag": _mk_valid_invariance_diag(),
                "overfit_16": _mk_valid_overfit_16(),
            }

            # 2) Hardening #655: full_hw missing / odd / < crop_hw / origin+crop > full_hw MUST fail
            for bad_patch in (
                {"full_hw": None},
                {"full_hw": [1079, 1920]},
                {"full_hw": [384, 384]},
                {"full_hw": [1080, 1920], "crop_origin_yx": [700, 1500]},
            ):
                bad_diag = {**_mk_valid_invariance_diag(), **bad_patch}
                sb_orch._atomic_write_json(bench_p, {**good_bench, "crop_full_invariance_diag": bad_diag})
                with self.assertRaises(ValueError, msg=f"#655 failed to reject {bad_patch!r}"):
                    sb_orch._validate_stage0_benchmark_gate(
                        bench_p,
                        dry_run_mock=False,
                        code_sha256=code_sha,
                        cal4_manifest_sha256="deadbeef" * 8,
                        expected_device="cuda",
                        expected_flownet_sha256="a1b2c3d4" * 8,
                        expected_cuda_determinism=det_cuda,
                    )

            # 3) WF29 arch/loss/overfit_16 gate rejections
            for bad_top in (
                {"res_block_scale": 0.2},
                {"aux_gate_bce_weights": {"pos": 0.1, "neg": 0.05}},
                {"overfit_16": {**_mk_valid_overfit_16(), "passed": False}},
                {"overfit_16": {**_mk_valid_overfit_16(), "lr": 1e-3}},
                {"overfit_16": {**_mk_valid_overfit_16(), "n_warmup_steps_executed": 10}},
                {"overfit_16": {**_mk_valid_overfit_16(), "final_recovery_damaged": 0.01}},
                {"overfit_16": {**_mk_valid_overfit_16(), "mean_g_sel_valid": 0.05, "mean_g_clean": 0.01}},
                {"overfit_16": {**_mk_valid_overfit_16(), "mean_g_sel_valid": 0.12, "mean_g_clean": 0.05}},
                {"overfit_16": {**_mk_valid_overfit_16(), "checks": {"recovery_ok": True, "gate_selective_ok": False}}},
            ):
                sb_orch._atomic_write_json(bench_p, {**good_bench, **bad_top})
                with self.assertRaises(ValueError, msg=f"WF29 gate failed to reject {bad_top!r}"):
                    sb_orch._validate_stage0_benchmark_gate(
                        bench_p,
                        dry_run_mock=False,
                        code_sha256=code_sha,
                        cal4_manifest_sha256="deadbeef" * 8,
                        expected_device="cuda",
                        expected_flownet_sha256="a1b2c3d4" * 8,
                        expected_cuda_determinism=det_cuda,
                    )

            # 4) Hardening #657: missing eval_2clip_peak_vram_mib on CUDA non-mock MUST NOT fall back to eval_1clip -> BENCH_FAILED_VRAM
            fn_p = root / "06_CHECKPOINTS" / "pretrained" / "flownet.pkl"
            fn_p.parent.mkdir(parents=True, exist_ok=True)
            fn_p.write_bytes(b"fake-flownet-wf29-657")
            fsha = sb_orch._sha256_file(fn_p)
            probe_no_ev2 = {
                "eval_1clip_sec": 0.1,
                "eval_1clip_peak_vram_mib": 5000.0,
                # Deliberately omit eval_2clip_peak_vram_mib!
                "s10_v3_vs_v4_parity": {"available": True, "passed": True, "max_abs_diffs": {}},
                "full_inputs_0gt": None,
            }
            with mock.patch.object(sb_orch, "_configure_stage_b_cuda_determinism_safe", return_value=det_cuda), \
                 mock.patch.object(sb_orch, "_query_cuda_free_total_mib", return_value=(7400.0, 8188.0)), \
                 mock.patch.object(sb_orch, "_measure_step0_delta_clean", return_value=0.0), \
                 mock.patch.object(sb_orch, "_run_stage0_eval_and_s10_parity_probe", return_value=probe_no_ev2), \
                 mock.patch.object(sb_orch, "_measure_groupnorm_full_vs_crop_diag", return_value=_mk_valid_invariance_diag()):
                res_657 = sb_orch.run_stage_b_pipeline(
                    stage="bench",
                    data_root=root,
                    cache_dir=root / "cache",
                    out_dir=root / "07_EVAL_RESULTS" / "wf29_657",
                    device="cuda",
                    dry_run_mock=False,
                    seed=42,
                    bench_steps=100,
                    crop_size=448,
                    microbatch_size=2,
                    grad_accum=4,
                    cache_mod=_StubCacheMod(),
                    selector_mod=_StubSelectorMod(),
                    arms_mod=_StubArmsMod(),
                    oracle_mod=v4_oracle,
                    data_mod=_StubDataMod(),
                    metrics_mod=v3_metrics,
                    bench_step_override=lambda mb, acc, csz: {
                        "passed": True, "effective_microbatch": mb, "effective_grad_accum": acc,
                        "effective_crop_size": csz, "actual_opt_steps": 100, "sec_per_step": 0.02, "peak_cuda_vram_mib": 2540.0,
                    },
                )
            self.assertEqual(res_657["status"], "BENCH_FAILED_VRAM")

            # 5) Hardening #658: pre-fold wait_timeout_sec == 0.0 ONLY on C3 fold 0, and == oof_vram_wait_timeout_sec on C3 fold>=1 & all C5
            recorded_guards: List[Tuple[str, float]] = []

            def _spy_guard(device: str, *, required_free_mib: float, context: str, wait_timeout_sec: float = 0.0, **kw: Any) -> float:
                recorded_guards.append((context, float(wait_timeout_sec)))
                return 7400.0

            out_658 = root / "07_EVAL_RESULTS" / "wf29_658"
            cal4_rows = _StubCacheMod.load_sterile_cal4_train_rows(root)
            cal4_sha = sb_orch._compute_rows_manifest_sha256(cal4_rows)
            dev56_sha = "abcd" * 16

            class _FullData658:
                @staticmethod
                def load_dev56_and_locked_splits(manifest_csv: Path, allow_custom_counts: bool = False) -> Dict[str, Any]:
                    cal32 = [
                        {"triplet_id": f"cal32_{s}_{k}", "clip_id": f"cal32_{s}_c{k}", "Series_Group_ID": s}
                        for s in sb_orch.DEV_CAL_SERIES
                        for k in range(8)
                    ]
                    hold24 = [
                        {"triplet_id": f"hold24_{s}_{k}", "clip_id": f"hold24_{s}_c{k}", "Series_Group_ID": s}
                        for s in ("NARUTO_GROUP", "SOLO_LEVELING", "WIND_BREAKER")
                        for k in range(2)
                    ]
                    return {"cal32": cal32, "hold24": hold24, "manifest_sha256": dev56_sha}

            class _Cache658(_StubCacheMod):
                @staticmethod
                def extract_and_cache_cal4_crops(rows: Sequence[Mapping[str, Any]], cache_dir: Path, **kw: Any) -> Dict[str, Any]:
                    base = _StubCacheMod.extract_and_cache_cal4_crops(rows, cache_dir, **kw)
                    base["fingerprint"] = {"flownet_sha256": fsha}
                    return base

            stub_sel_658 = _StubSelectorMod()
            stub_sd_658 = stub_sel_658.build_mhss_selector(bias_g=-3.0).state_dict()

            def _train_658(recs, **kw):
                p = Path(kw["ckpt_path"])
                p.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                        "selector_arch_version": sb_orch.SELECTOR_ARCH_VERSION,
                        "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
                        "res_block_scale": sb_orch.RES_BLOCK_SCALE,
                        "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
                        "code_sha256": code_sha,
                        "flownet_sha256": fsha,
                        "cuda_determinism": det_cuda,
                        "dry_run_mock": False,
                        "pool_name": kw["pool_name"],
                        "bias_g": -3.0,
                        "model_state_dict": stub_sd_658,
                    },
                    str(p),
                )
                return {"aborted_hold": False, "ckpt_path": str(p), "total_warmup_supervised_px": 500}

            def _eval_658(ckpt, rows, **kw):
                base_r = []
                tau_r = {float(t): [] for t in kw["tau_values"]}
                for r in rows:
                    s = str(r["Series_Group_ID"])
                    rec_b = _mk_clip_records(kw["split_label"], "base_s10", [s], n_rec=0, dcln=0.0)[0]
                    rec_b["clip_id"] = str(r["clip_id"])
                    rec_b["triplet_id"] = str(r["triplet_id"])
                    base_r.append(rec_b)
                    for t in kw["tau_values"]:
                        rec_p = _mk_clip_records(kw["split_label"], f"{kw['pool_name']}_learned", [s], n_rec=140, n_dmg=1000, dcln=0.0001)[0]
                        rec_p["clip_id"] = str(r["clip_id"])
                        rec_p["triplet_id"] = str(r["triplet_id"])
                        tau_r[float(t)].append(rec_p)
                return {"base_records": base_r, "tau_records": tau_r}

            good_probe_658 = {
                "eval_1clip_sec": 0.1,
                "eval_1clip_peak_vram_mib": 5700.0,
                "eval_2clip_peak_vram_mib": 6140.0,
                "s10_v3_vs_v4_parity": {"available": True, "passed": True, "max_abs_diffs": {}},
                "full_inputs_0gt": None,
            }
            with mock.patch.object(sb_orch, "_configure_stage_b_cuda_determinism_safe", return_value=det_cuda), \
                 mock.patch.object(sb_orch, "_query_cuda_free_total_mib", return_value=(7400.0, 8188.0)), \
                 mock.patch.object(sb_orch, "_assert_sufficient_cuda_free_vram", side_effect=_spy_guard), \
                 mock.patch.object(sb_orch, "_measure_step0_delta_clean", return_value=0.0), \
                 mock.patch.object(sb_orch, "_run_stage0_eval_and_s10_parity_probe", return_value=good_probe_658), \
                 mock.patch.object(sb_orch, "_measure_groupnorm_full_vs_crop_diag", return_value=_mk_valid_invariance_diag()):
                sb_orch.run_stage_b_pipeline(
                    stage="full",
                    data_root=root,
                    cache_dir=root / "cache",
                    out_dir=out_658,
                    device="cuda",
                    dry_run_mock=False,
                    seed=42,
                    bootstrap_b=2000,
                    bench_steps=100,
                    crop_size=448,
                    microbatch_size=2,
                    grad_accum=4,
                    lambda_clean_grid=(1.0,),
                    tau_grid=(0.0,),
                    oof_vram_wait_timeout_sec=123.0,
                    oof_vram_poll_interval_sec=0.01,
                    cache_mod=_Cache658(),
                    selector_mod=stub_sel_658,
                    arms_mod=_StubArmsMod(),
                    oracle_mod=v4_oracle,
                    data_mod=_FullData658(),
                    metrics_mod=v3_metrics,
                    train_run_fn=_train_658,
                    eval_ckpt_fn=_eval_658,
                    bench_step_override=lambda mb, acc, csz: {
                        "passed": True, "effective_microbatch": mb, "effective_grad_accum": acc,
                        "effective_crop_size": csz, "actual_opt_steps": 100, "sec_per_step": 0.02, "peak_cuda_vram_mib": 2540.0,
                    },
                )
            train_guards = [(ctx, wt) for ctx, wt in recorded_guards if ctx.endswith("_train")]
            self.assertEqual(len(train_guards), 8)  # 4 C3 + 4 C5
            self.assertEqual(train_guards[0][1], 0.0, "#658: C3 fold 0 MUST use wait=0.0")
            for ctx, wt in train_guards[1:]:
                self.assertEqual(wt, 123.0, f"#658: {ctx} MUST use oof_vram_wait_timeout_sec=123.0, got {wt}")

            # 6) Hardening #659 (regression for #654): last pred_np local ref released BEFORE Phase 3 so refcount is minimal
            h, w = 16, 16
            img = np.full((h, w, 3), 0.5, dtype=np.float32)
            pred_refcounts: List[int] = []

            class _RefCountMetrics:
                @staticmethod
                def compute_sample_metrics(**kw: Any) -> Dict[str, Any]:
                    if kw.get("pred") is not kw.get("base"):
                        # If Phase 2 kept local `pred_np` alive, the last tau's pred_buf would have +1 higher refcount!
                        pred_refcounts.append(sys.getrefcount(kw["pred"]))
                    return {
                        "recovery_all_damaged": 0.1, "n_recovered_damaged": 10, "n_damaged": 100,
                        "net_flow_miss_recovery": 0.1, "n_improved_fm": 10, "n_worsened_fm": 0, "n_flow_miss": 100,
                        "delta_lpips_clean": 0.0, "n_clean": 100, "delta_lpips_all": -0.01,
                        "temporal_edge_err_vs_gt": 0.01,
                        "line_art": {"line_f1_1px": 0.3, "line_f1_2px": 0.5, "line_thickness_err_px": 0.1},
                        "halo_ring_8_32px_lpips": 0.1, "halo_available": True, "d0_breakdown": {},
                    }

            class _MiniArms659(_StubArmsMod):
                @staticmethod
                def build_precheck_v4_models(**kw: Any) -> Dict[str, Any]:
                    return {
                        "rife_s10_fn": lambda a, c, t: {"pred": img, "w0": img, "w1": img, "mask": np.full((h, w), 0.5, dtype=np.float32), "flow": np.zeros((4, h, w), dtype=np.float32)},
                        "rife_c4b_fn": lambda a, c, t: {"pred": img, "w0": img, "w1": img, "mask": np.full((h, w), 0.5, dtype=np.float32), "flow": np.zeros((4, h, w), dtype=np.float32)},
                        "lpips_spatial_fn": lambda a, b: np.full((h, w), 0.1, dtype=np.float32),
                    }

                @staticmethod
                def run_multiscale_arms_on_sample(row: Mapping[str, Any], models: Mapping[str, Any], **kw: Any) -> Dict[str, Any]:
                    return {
                        "img_a": img, "img_c": img, "gt": img, "base_s10": img,
                        "alpha_mask": np.zeros((h, w), dtype=bool), "has_alpha": False,
                        "damaged_mask": np.ones((h, w), dtype=bool), "flow_miss_mask": np.ones((h, w), dtype=bool),
                        "d0_cat_map": np.zeros((h, w), dtype=np.int32),
                        "base_lpips_map": np.full((h, w), 0.2, dtype=np.float32),
                        "halo_valid": np.ones((h, w), dtype=bool),
                        "branches": {
                            "s10": {"pred": img, "w0": img, "w1": img, "mask": np.full((h, w), 0.5, dtype=np.float32), "flow": np.zeros((4, h, w), dtype=np.float32)},
                            "C4b": {"pred": img, "w0": img, "w1": img, "mask": np.full((h, w), 0.5, dtype=np.float32), "flow": np.zeros((4, h, w), dtype=np.float32)},
                        },
                    }

            class _MiniCache659(_StubCacheMod):
                @staticmethod
                def run_hflip_rife_s10_with_flow(fn: Any, a: Any, c: Any, t: Any) -> Dict[str, Any]:
                    return fn(a, c, t)

            class _MiniSel659:
                @staticmethod
                def build_mhss_selector(*, bias_g: float = -3.0) -> Any:
                    class _M(torch.nn.Module):
                        def __init__(self_m) -> None:
                            super().__init__()
                            self_m.p = torch.nn.Parameter(torch.zeros(1))

                        def forward(self_m, feats: Any, base_t: Any, src_t: Any, *, tau: float = 0.0) -> Dict[str, Any]:
                            pred = (base_t + 0.01 + self_m.p * 0.0).clamp(0.0, 1.0)
                            g_eff = torch.full((1, 1, base_t.shape[2], base_t.shape[3]), 0.1, dtype=torch.float32)
                            p_t = torch.full((1, 4, base_t.shape[2], base_t.shape[3]), 0.25, dtype=torch.float32)
                            return {"pred": pred, "g_eff": g_eff, "p": p_t}

                    return _M()

                @staticmethod
                def build_zero_gt_selector_features(inp_b: Mapping[str, Any], *, pool_name: str, device: Any = "cpu") -> Any:
                    base_t = torch.from_numpy(np.ascontiguousarray(np.transpose(np.asarray(inp_b["base_s10"]), (2, 0, 1)))).unsqueeze(0).float()
                    return base_t, base_t, base_t.unsqueeze(1).repeat(1, 4, 1, 1, 1)

            ckpt_659 = root / "C3_659.pt"
            cpu_det = sb_orch._configure_stage_b_cuda_determinism_safe(None, "cpu", dry_run_mock=True)
            torch.save(
                {
                    "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                    "selector_arch_version": sb_orch.SELECTOR_ARCH_VERSION,
                    "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
                    "res_block_scale": sb_orch.RES_BLOCK_SCALE,
                    "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
                    "code_sha256": code_sha,
                    "flownet_sha256": "dry_run_mock",
                    "cuda_determinism": cpu_det,
                    "dry_run_mock": True,
                    "pool_name": "C3",
                    "bias_g": -3.0,
                    "model_state_dict": _MiniSel659.build_mhss_selector().state_dict(),
                },
                str(ckpt_659),
            )
            sb_orch._evaluate_checkpoints_shared_arms_on_rows(
                [(1.0, ckpt_659)],
                [{"triplet_id": "t0", "clip_id": "c0", "Series_Group_ID": "AKUDAMA_DRIVE", "motion_bucket": "med"}],
                pool_name="C3",
                tau_values=[0.0, 0.05],
                models=_MiniArms659.build_precheck_v4_models(),
                data_root=root,
                device="cpu",
                dry_run_mock=True,
                cache_mod=_MiniCache659(),
                selector_mod=_MiniSel659(),
                arms_mod=_MiniArms659(),
                metrics_mod=_RefCountMetrics(),
                split_label="hold24",
                expected_code_sha256=code_sha,
                expected_flownet_sha256="dry_run_mock",
                expected_cuda_determinism=cpu_det,
            )
            self.assertEqual(len(pred_refcounts), 2)
            self.assertEqual(
                pred_refcounts[0],
                pred_refcounts[1],
                f"#659/#654: last pred_np ref MUST be cleared before Phase 3 (refcounts={pred_refcounts})",
            )

    def test_wf29_rev2_660_661_veren_m2_claude1_m3_regressions(self) -> None:
        """WF29 Rev 2: #660 (full sentinel res_scale+aux_bce), #661 (nested overfit_16 strict gate), Veren M2 (probe OOM preserves diag+overfit_16), Claude1 M3 (explicit aux_bce kwargs)."""
        from unittest import mock
        from scripts.stage_b_mhss import selector_and_loss as real_sel

        code_sha = sb_orch._code_files_sha256()
        det_cuda = {
            "active": True,
            "device_type": "cuda",
            "cudnn_deterministic": True,
            "cudnn_benchmark": False,
            "cudnn_allow_tf32": True,
            "cuda_matmul_allow_tf32": False,
            "torch_version": "2.6.0",
            "cudnn_version": 90100,
            "gpu_name": "RTX 4060 Ti",
        }
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1) #660: hold24_opened.json on --stage full MUST contain res_block_scale & aux_gate_bce_weights
            out_full = root / "07_EVAL_RESULTS" / "wf29_rev2_660_full"
            def _train_stub(recs, **kw):
                p = Path(kw["ckpt_path"])
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"stub_ckpt")
                return {"aborted_hold": False, "ckpt_path": str(p), "total_warmup_supervised_px": 500}

            def _eval_stub(ckpt, rows, **kw):
                series_here = sorted({str(r["Series_Group_ID"]) for r in rows})
                base_r = _mk_clip_records(kw["split_label"], "base_s10", series_here, n_rec=0, dcln=0.0)
                n_rec = 140 if kw["pool_name"] == "C3" else 90
                tau_r = {
                    float(t): _mk_clip_records(kw["split_label"], f"{kw['pool_name']}_learned", series_here, n_rec=n_rec, n_dmg=1000, dcln=0.0001)
                    for t in kw["tau_values"]
                }
                return {"base_records": base_r, "tau_records": tau_r}

            sb_orch.run_stage_b_pipeline(
                stage="full",
                data_root=root,
                cache_dir=root / "cache",
                out_dir=out_full,
                device="cpu",
                dry_run_mock=True,
                bootstrap_b=50,
                bench_steps=2,
                lambda_clean_grid=(1.0,),
                tau_grid=(0.0,),
                cache_mod=_StubCacheMod(),
                selector_mod=_StubSelectorMod(),
                arms_mod=_StubArmsMod(),
                oracle_mod=v4_oracle,
                data_mod=_StubDataMod(),
                metrics_mod=v3_metrics,
                train_run_fn=_train_stub,
                eval_ckpt_fn=_eval_stub,
                bench_step_override=lambda mb, acc, csz: {
                    "passed": True, "effective_microbatch": mb, "effective_grad_accum": acc,
                    "effective_crop_size": csz, "sec_per_step": 0.01, "peak_cuda_vram_mib": 0.0,
                },
            )
            sentinel_j = json.loads((out_full / "hold24_opened.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(float(sentinel_j["res_block_scale"]), sb_orch.RES_BLOCK_SCALE, places=9)
            self.assertEqual(
                sentinel_j["aux_gate_bce_weights"],
                {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
            )

            # 2) #661: _validate_stage0_benchmark_gate rejects contradictory/corrupt nested overfit_16 fields
            bench_p = root / "stage0_benchmark_661.json"
            good_bench = {
                "status": "BENCH_PASS",
                "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                "selector_arch_version": sb_orch.SELECTOR_ARCH_VERSION,
                "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
                "res_block_scale": sb_orch.RES_BLOCK_SCALE,
                "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
                "dry_run_mock": False,
                "code_sha256": code_sha,
                "flownet_sha256": "a1b2c3d4" * 8,
                "cuda_determinism": det_cuda,
                "cal4_manifest_sha256": "deadbeef" * 8,
                "device": "cuda",
                "seed": 42,
                "bench_steps": 100,
                "actual_opt_steps": 100,
                "effective_microbatch": 2,
                "effective_grad_accum": 4,
                "effective_crop_size": 448,
                "selected_bias_g": -3.0,
                "peak_cuda_vram_mib": 2540.0,
                "eval_2clip_peak_vram_mib": 6140.0,
                "crop_full_invariance_diag": _mk_valid_invariance_diag(),
                "overfit_16": _mk_valid_overfit_16(),
            }
            for bad_ov_patch in (
                {"selector_arch_version": "mhss_v3_cln"},
                {"final_delta_clean": 0.2},
                {"checks": {**_mk_valid_overfit_16()["checks"], "clean_ok": False}},
                {"checks": {**_mk_valid_overfit_16()["checks"], "loss_decreased": False}},
                {"max_abs_conv_act_nonfinite": True},
                {"actual_opt_steps_warmup": 0},
                {"actual_opt_steps_main": 0},
                {"actual_opt_steps_main": 250, "amp_skipped_steps_main": 0},
            ):
                bad_ov = {**_mk_valid_overfit_16(), **bad_ov_patch}
                sb_orch._atomic_write_json(bench_p, {**good_bench, "overfit_16": bad_ov})
                with self.assertRaises(ValueError, msg=f"#661 failed to reject overfit_16 patch {bad_ov_patch!r}"):
                    sb_orch._validate_stage0_benchmark_gate(
                        bench_p,
                        dry_run_mock=False,
                        code_sha256=code_sha,
                        cal4_manifest_sha256="deadbeef" * 8,
                        expected_device="cuda",
                        expected_flownet_sha256="a1b2c3d4" * 8,
                        expected_cuda_determinism=det_cuda,
                    )

            # 3) Veren M2: probe OOM preserves BOTH probe_entry_vram_diag AND overfit_16 in terminal BENCH_FAILED_VRAM JSON
            out_oom = root / "07_EVAL_RESULTS" / "wf29_rev2_m2_oom"
            oom_probe = {
                "eval_1clip_sec": 0.0,
                "eval_1clip_peak_vram_mib": 7800.0,
                "eval_2clip_peak_vram_mib": 7800.0,
                "n_probe_clips": 0,
                "oom": True,
                "oom_error": "CUDA out of memory in probe (simulated)",
                "probe_entry_vram_diag": {
                    "pre_cleanup": {"alloc_mib": 0.0, "resv_mib": 2500.0, "free_mib": 4500.0},
                    "post_cleanup": {"alloc_mib": 0.0, "resv_mib": 20.0, "free_mib": 7000.0},
                },
                "probe_fullframe_metrics_diag": [],
                "s10_v3_vs_v4_parity": {"available": False, "passed": False},
                "full_inputs_0gt": None,
            }
            with mock.patch.object(sb_orch, "_run_stage0_eval_and_s10_parity_probe", return_value=oom_probe):
                res_oom = sb_orch.run_stage_b_pipeline(
                    stage="bench",
                    data_root=root,
                    cache_dir=root / "cache",
                    out_dir=out_oom,
                    device="cpu",
                    dry_run_mock=True,
                    bench_steps=2,
                    cache_mod=_StubCacheMod(),
                    selector_mod=_StubSelectorMod(),
                    arms_mod=_StubArmsMod(),
                    oracle_mod=v4_oracle,
                    data_mod=_StubDataMod(),
                    metrics_mod=v3_metrics,
                    bench_step_override=lambda mb, acc, csz: {
                        "passed": True, "effective_microbatch": mb, "effective_grad_accum": acc,
                        "effective_crop_size": csz, "sec_per_step": 0.01, "peak_cuda_vram_mib": 0.0,
                    },
                )
            self.assertEqual(res_oom["status"], "BENCH_FAILED_VRAM")
            disk_oom = json.loads((out_oom / "stage0_benchmark.json").read_text(encoding="utf-8"))
            self.assertEqual(disk_oom["probe_entry_vram_diag"], oom_probe["probe_entry_vram_diag"])
            self.assertIn("overfit_16", disk_oom)
            self.assertTrue(disk_oom["overfit_16"]["passed"])

            # 4) Claude1 M3: explicit aux_gate_bce_w_pos/neg forwarded in BOTH _try_single_vram_bench_attempt & _train_single_selector_run
            seen_aux_kwargs: List[Tuple[float, float]] = []

            class _SpyLossSel:
                @staticmethod
                def build_mhss_selector(bias_g: float = -3.0) -> Any:
                    return real_sel.build_mhss_selector(bias_g=bias_g)

                @staticmethod
                def build_differentiable_lpips_spatial_fn(**kw: Any) -> Any:
                    return real_sel.build_differentiable_lpips_spatial_fn(device="cpu", dry_run_mock=True)

                @staticmethod
                def build_zero_gt_selector_features(inp_b: Mapping[str, Any], **kw: Any) -> Any:
                    return real_sel.build_zero_gt_selector_features(inp_b, **kw)

                @staticmethod
                def compute_stage_b_losses(
                    out: Any, base_t: Any, sup_dev: Any, *,
                    pool_name: str, lpips_spatial_tensor_fn: Any, lambda_clean: float,
                    warmup_p_only: bool, margin_px: int,
                    aux_gate_bce_w_pos: float = -1.0, aux_gate_bce_w_neg: float = -1.0,
                ) -> Dict[str, Any]:
                    seen_aux_kwargs.append((float(aux_gate_bce_w_pos), float(aux_gate_bce_w_neg)))
                    return {"total_loss": out["pred"].mean() * 0.0 + out["g_eff"].mean(), "n_selector_supervised_px": 10}

            cache_d = root / "cache_m3"
            cache_d.mkdir(parents=True, exist_ok=True)
            dummy_items = [_StubCacheMod.load_cache_item(cache_d, {}, include_supervision=True) for _ in range(2)]
            vb = sb_orch._try_single_vram_bench_attempt(
                dummy_items,
                selector_mod=_SpyLossSel(),
                device="cpu",
                dry_run_mock=True,
                bias_g=-3.0,
                mb=1,
                accum=1,
                csz=32,
                n_steps=1,
                seed=42,
            )
            self.assertEqual(vb["status"], "ok")
            self.assertEqual(seen_aux_kwargs[-1], (sb_orch.AUX_GATE_BCE_W_POS, sb_orch.AUX_GATE_BCE_W_NEG))

            class _MiniCacheM3(_StubCacheMod):
                @staticmethod
                def build_series_balanced_sample_weights(recs: Any) -> Any:
                    return np.full(len(recs), 1.0 / len(recs), dtype=np.float64)

            seen_aux_kwargs.clear()
            tr_m3 = sb_orch._train_single_selector_run(
                [{"triplet_id": "t1", "clip_id": "c1", "series": "AKUDAMA_DRIVE"}],
                cache_dir=cache_d,
                cache_mod=_MiniCacheM3(),
                selector_mod=_SpyLossSel(),
                pool_name="C3",
                lambda_clean=1.0,
                bias_g=-3.0,
                crop_size=32,
                microbatch=1,
                grad_accum=1,
                warmup_epochs=1,
                main_epochs=1,
                device="cpu",
                dry_run_mock=True,
                seed=42,
                ckpt_path=cache_d / "m3.pt",
                code_sha256={"a": "b"},
                flownet_sha256="dry_run_mock",
            )
            self.assertFalse(tr_m3["aborted_hold"])
            self.assertGreaterEqual(len(seen_aux_kwargs), 2)
            self.assertTrue(
                all(pair == (sb_orch.AUX_GATE_BCE_W_POS, sb_orch.AUX_GATE_BCE_W_NEG) for pair in seen_aux_kwargs),
                f"Claude1 M3: expected explicit aux_bce weights on all calls, got {seen_aux_kwargs}",
            )

    def test_wf29_rev3_663_664_claude1_m4_regressions(self) -> None:
        """WF29 Rev 3: #663 (--stage full rejects bad overfit_16 before LOSO), #664 (strict 5 counters + bool nonfinite + 8 checks), Claude1 M4 (probe OOM except preserves overfit_16)."""
        from unittest import mock

        code_sha = sb_orch._code_files_sha256()
        det_cuda = {
            "active": True,
            "device_type": "cuda",
            "cudnn_deterministic": True,
            "cudnn_benchmark": False,
            "cudnn_allow_tf32": True,
            "cuda_matmul_allow_tf32": False,
            "torch_version": "2.6.0",
            "cudnn_version": 90100,
            "gpu_name": "RTX 4060 Ti",
        }
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fn_p = root / "06_CHECKPOINTS" / "pretrained" / "flownet.pkl"
            fn_p.parent.mkdir(parents=True, exist_ok=True)
            fn_p.write_bytes(b"fake-flownet-wf29-rev3")
            fsha = sb_orch._sha256_file(fn_p)

            # 1) #664: _validate_stage0_benchmark_gate rejects missing counters, non-bool flag, inconsistent sums, missing checks
            bench_p = root / "stage0_benchmark_664.json"
            good_bench = {
                "status": "BENCH_PASS",
                "plan_digest_locked": sb_orch.PLAN_DIGEST_LOCKED,
                "selector_arch_version": sb_orch.SELECTOR_ARCH_VERSION,
                "selector_norm_type": sb_orch.SELECTOR_NORM_TYPE,
                "res_block_scale": sb_orch.RES_BLOCK_SCALE,
                "aux_gate_bce_weights": {"pos": sb_orch.AUX_GATE_BCE_W_POS, "neg": sb_orch.AUX_GATE_BCE_W_NEG},
                "dry_run_mock": False,
                "code_sha256": code_sha,
                "flownet_sha256": fsha,
                "cuda_determinism": det_cuda,
                "cal4_manifest_sha256": "deadbeef" * 8,
                "device": "cuda",
                "seed": 42,
                "bench_steps": 100,
                "actual_opt_steps": 100,
                "effective_microbatch": 2,
                "effective_grad_accum": 4,
                "effective_crop_size": 448,
                "selected_bias_g": -3.0,
                "peak_cuda_vram_mib": 2540.0,
                "eval_2clip_peak_vram_mib": 6140.0,
                "crop_full_invariance_diag": _mk_valid_invariance_diag(),
                "overfit_16": _mk_valid_overfit_16(),
            }
            bad_ov_cases: List[Dict[str, Any]] = [
                {k: v for k, v in _mk_valid_overfit_16().items() if k != "actual_opt_steps_warmup"},
                {k: v for k, v in _mk_valid_overfit_16().items() if k != "amp_skipped_steps"},
                {**_mk_valid_overfit_16(), "max_abs_conv_act_nonfinite": 0},
                {**_mk_valid_overfit_16(), "max_abs_conv_act_nonfinite": None},
                {**_mk_valid_overfit_16(), "max_abs_conv_act_nonfinite": "false"},
                {**_mk_valid_overfit_16(), "actual_opt_steps_warmup": 61, "amp_skipped_steps_warmup": 0},
                {**_mk_valid_overfit_16(), "actual_opt_steps_main": 1, "amp_skipped_steps_main": 1, "amp_skipped_steps": 1},
                {**_mk_valid_overfit_16(), "amp_skipped_steps": 5},
                {**_mk_valid_overfit_16(), "checks": {**_mk_valid_overfit_16()["checks"], "conv_act_finite_ok": False}},
                {**_mk_valid_overfit_16(), "checks": {**_mk_valid_overfit_16()["checks"], "opt_steps_ok": False}},
            ]
            for idx_c, bad_ov in enumerate(bad_ov_cases):
                sb_orch._atomic_write_json(bench_p, {**good_bench, "overfit_16": bad_ov})
                with self.assertRaises(ValueError, msg=f"#664 case {idx_c} failed to reject"):
                    sb_orch._validate_stage0_benchmark_gate(
                        bench_p,
                        dry_run_mock=False,
                        code_sha256=code_sha,
                        cal4_manifest_sha256="deadbeef" * 8,
                        expected_device="cuda",
                        expected_flownet_sha256=fsha,
                        expected_cuda_determinism=det_cuda,
                    )

            # 2) Blocker #663 + Minor #665/#667: BOTH --stage bench and --stage full non-mock reject
            #    max_abs_conv_act_nonfinite=True (-> BENCH_FAILED_NONFINITE) and actual_opt_steps_warmup=0
            #    (-> BENCH_FAILED_OVERFIT) BEFORE LOSO, and record overfit_16_gate_error in JSON & MD!
            good_probe = {
                "eval_1clip_sec": 0.1,
                "eval_1clip_peak_vram_mib": 5700.0,
                "eval_2clip_peak_vram_mib": 6140.0,
                "probe_entry_vram_diag": {"pre_cleanup": {}, "post_cleanup": {}},
                "probe_fullframe_metrics_diag": [],
                "s10_v3_vs_v4_parity": {"available": True, "passed": True, "max_abs_diffs": {}},
                "full_inputs_0gt": None,
            }
            for stg_665 in ("bench", "full"):
                for tag, ov_override, expected_status in (
                    ("nonfinite", {**_mk_valid_overfit_16(), "passed": True, "max_abs_conv_act_nonfinite": True}, "BENCH_FAILED_NONFINITE"),
                    ("zero_warm", {**_mk_valid_overfit_16(), "passed": True, "actual_opt_steps_warmup": 0, "amp_skipped_steps_warmup": 60, "amp_skipped_steps": 60}, "BENCH_FAILED_OVERFIT"),
                ):
                    train_called = {"flag": False}

                    class _CustomOvSel(_StubSelectorMod):
                        def run_overfit_16_crops_sanity(self_s, *args: Any, **kw: Any) -> Dict[str, Any]:
                            return dict(ov_override)

                    def _train_blocked(recs, **kw):
                        train_called["flag"] = True
                        return {"aborted_hold": False, "ckpt_path": str(kw["ckpt_path"]), "total_warmup_supervised_px": 100}

                    out_663 = root / "07_EVAL_RESULTS" / f"wf29_663_{stg_665}_{tag}"
                    with mock.patch.object(sb_orch, "_configure_stage_b_cuda_determinism_safe", return_value=det_cuda), \
                         mock.patch.object(sb_orch, "_query_cuda_free_total_mib", return_value=(7400.0, 8188.0)), \
                         mock.patch.object(sb_orch, "_measure_step0_delta_clean", return_value=0.0), \
                         mock.patch.object(sb_orch, "_run_stage0_eval_and_s10_parity_probe", return_value=good_probe), \
                         mock.patch.object(sb_orch, "_measure_groupnorm_full_vs_crop_diag", return_value=_mk_valid_invariance_diag()):
                        res_663 = sb_orch.run_stage_b_pipeline(
                            stage=stg_665,
                            data_root=root,
                            cache_dir=root / "cache",
                            out_dir=out_663,
                            device="cuda",
                            dry_run_mock=False,
                            seed=42,
                            bootstrap_b=2000,
                            bench_steps=100,
                            crop_size=448,
                            microbatch_size=2,
                            grad_accum=4,
                            cache_mod=_StubCacheMod(),
                            selector_mod=_CustomOvSel(),
                            arms_mod=_StubArmsMod(),
                            oracle_mod=v4_oracle,
                            data_mod=_StubDataMod(),
                            metrics_mod=v3_metrics,
                            train_run_fn=_train_blocked,
                            eval_ckpt_fn=lambda ckpt, rows, **kw: {"base_records": [], "tau_records": {0.0: []}},
                            bench_step_override=lambda mb, acc, csz: {
                                "passed": True, "effective_microbatch": mb, "effective_grad_accum": acc,
                                "effective_crop_size": csz, "actual_opt_steps": 100, "sec_per_step": 0.02, "peak_cuda_vram_mib": 2540.0,
                            },
                        )
                    self.assertEqual(res_663["status"], expected_status, f"#663/#665 {stg_665}/{tag} expected {expected_status}")
                    self.assertFalse(train_called["flag"], f"#663/#665 {stg_665}/{tag} MUST block LOSO before _train_fn!")
                    if tag == "zero_warm":
                        self.assertIsInstance(res_663.get("overfit_16_gate_error"), str)
                        self.assertIn("actual_opt_steps_warmup", res_663["overfit_16_gate_error"])
                        md_txt = (out_663 / "stage0_benchmark.md").read_text(encoding="utf-8")
                        self.assertIn("Overfit 16-Crop Gate Error", md_txt)
                        self.assertIn("actual_opt_steps_warmup", md_txt)

            # 3) Claude1 M4: RuntimeError OOM raised directly from probe preserves overfit_16 in terminal JSON
            out_m4 = root / "07_EVAL_RESULTS" / "wf29_rev3_m4_oom"
            with mock.patch.object(
                sb_orch, "_run_stage0_eval_and_s10_parity_probe", side_effect=RuntimeError("CUDA out of memory (raised)")
            ):
                res_m4 = sb_orch.run_stage_b_pipeline(
                    stage="bench",
                    data_root=root,
                    cache_dir=root / "cache",
                    out_dir=out_m4,
                    device="cpu",
                    dry_run_mock=True,
                    bench_steps=2,
                    cache_mod=_StubCacheMod(),
                    selector_mod=_StubSelectorMod(),
                    arms_mod=_StubArmsMod(),
                    oracle_mod=v4_oracle,
                    data_mod=_StubDataMod(),
                    metrics_mod=v3_metrics,
                    bench_step_override=lambda mb, acc, csz: {
                        "passed": True, "effective_microbatch": mb, "effective_grad_accum": acc,
                        "effective_crop_size": csz, "sec_per_step": 0.01, "peak_cuda_vram_mib": 0.0,
                    },
                )
            self.assertEqual(res_m4["status"], "BENCH_FAILED_VRAM")
            disk_m4 = json.loads((out_m4 / "stage0_benchmark.json").read_text(encoding="utf-8"))
            self.assertIn("overfit_16", disk_m4)
            self.assertTrue(disk_m4["overfit_16"]["passed"])

    def test_wf29_rev4_per_fold_resume_stop_after_fold_full_reuse_and_minors(self) -> None:
        """WF29 Rev 4: per-fold persist/resume, --stop-after-fold, --stage full --resume reuse, and #666/#667/#668/#669."""
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1) #669: max_abs_conv_act strict finite >= 0.0
            for bad_mact in (None, True, False, float("nan"), float("inf"), -0.01, "12.0"):
                ov_bad = {**_mk_valid_overfit_16(), "max_abs_conv_act": bad_mact}
                with self.assertRaises(ValueError, msg=f"#669 failed to reject max_abs_conv_act={bad_mact!r}"):
                    sb_orch._validate_overfit_16_for_gate(ov_bad, context="test_669")
            # Valid 0.0 and positive float accepted
            sb_orch._validate_overfit_16_for_gate({**_mk_valid_overfit_16(), "max_abs_conv_act": 0.0}, context="test_669_ok")

            # 2) #666/#668: OOM in _measure_groupnorm_full_vs_crop_diag preserves overfit_16 + eval_2clip + probe_entry_vram_diag
            out_666 = root / "07_EVAL_RESULTS" / "wf29_rev4_666_oom"
            probe_666 = {
                "eval_1clip_sec": 0.1,
                "eval_1clip_peak_vram_mib": 5700.0,
                "eval_2clip_peak_vram_mib": 6140.0,
                "probe_entry_vram_diag": {"pre_cleanup": {"resv": 500.0}, "post_cleanup": {"resv": 34.0}},
                "probe_fullframe_metrics_diag": [],
                "s10_v3_vs_v4_parity": {"available": True, "passed": True, "max_abs_diffs": {}},
                "full_inputs_0gt": None,
            }
            with mock.patch.object(sb_orch, "_run_stage0_eval_and_s10_parity_probe", return_value=probe_666), \
                 mock.patch.object(sb_orch, "_measure_groupnorm_full_vs_crop_diag", side_effect=RuntimeError("CUDA out of memory in diag")):
                res_666 = sb_orch.run_stage_b_pipeline(
                    stage="bench",
                    data_root=root,
                    cache_dir=root / "cache",
                    out_dir=out_666,
                    device="cpu",
                    dry_run_mock=True,
                    bench_steps=2,
                    cache_mod=_StubCacheMod(),
                    selector_mod=_StubSelectorMod(),
                    arms_mod=_StubArmsMod(),
                    oracle_mod=v4_oracle,
                    data_mod=_StubDataMod(),
                    metrics_mod=v3_metrics,
                    bench_step_override=lambda mb, acc, csz: {
                        "passed": True, "effective_microbatch": mb, "effective_grad_accum": acc,
                        "effective_crop_size": csz, "sec_per_step": 0.01, "peak_cuda_vram_mib": 0.0,
                    },
                )
            self.assertEqual(res_666["status"], "BENCH_FAILED_VRAM")
            disk_666 = json.loads((out_666 / "stage0_benchmark.json").read_text(encoding="utf-8"))
            self.assertIn("overfit_16", disk_666)
            self.assertEqual(disk_666["eval_2clip_peak_vram_mib"], 6140.0)
            self.assertEqual(disk_666["probe_entry_vram_diag"]["post_cleanup"]["resv"], 34.0)

            # 3) --stop-after-fold CLI & fail-closed validation
            parsed_cli = sb_orch.build_arg_parser().parse_args(["--stage", "loso", "--stop-after-fold", "0"])
            self.assertEqual(parsed_cli.stop_after_fold, 0)
            for bad_saf in (True, False, -1, 4):
                with self.assertRaises(ValueError):
                    sb_orch.run_stage_b_pipeline(stage="loso", data_root=root, dry_run_mock=True, stop_after_fold=bad_saf)
            for bad_stg in ("bench", "full", "eval-only"):
                with self.assertRaises(ValueError):
                    sb_orch.run_stage_b_pipeline(stage=bad_stg, data_root=root, dry_run_mock=True, stop_after_fold=0)

            # Helper train/eval stubs emitting exact clip_ids matching fold_val_rows
            def _mk_stubs(dcln_val: float = 0.0001, n_rec_c3: int = 140, n_rec_c5: int = 90):
                events: List[str] = []

                def _tr(recs, **kw):
                    p = Path(kw["ckpt_path"])
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(f"ckpt:{kw['pool_name']}:{kw['lambda_clean']}:{p.name}".encode("utf-8"))
                    events.append(f"train:{kw['pool_name']}:{p.name}")
                    return {"aborted_hold": False, "ckpt_path": str(p), "total_warmup_supervised_px": 500}

                def _ev(ckpt, rows, **kw):
                    events.append(f"eval:{kw['split_label']}:{kw['pool_name']}")
                    base_r = []
                    tau_r: Dict[float, List[Dict[str, Any]]] = {float(t): [] for t in kw["tau_values"]}
                    n_rec = n_rec_c3 if kw["pool_name"] == "C3" else n_rec_c5
                    for r in rows:
                        ser = str(r["Series_Group_ID"])
                        cid = str(r["clip_id"])
                        rb = _mk_clip_records(kw["split_label"], "base_s10", [ser], n_rec=0, dcln=0.0)[0]
                        rb["clip_id"] = cid
                        base_r.append(rb)
                        for t in kw["tau_values"]:
                            rt = _mk_clip_records(kw["split_label"], f"{kw['pool_name']}_learned", [ser], n_rec=n_rec, n_dmg=1000, dcln=dcln_val)[0]
                            rt["clip_id"] = cid
                            tau_r[float(t)].append(rt)
                    return {"base_records": base_r, "tau_records": tau_r}

                return events, _tr, _ev

            # 4) Partial stop after fold 0 with catastrophic d_clean > 0.005 -> fold0_catastrophic_filter_triggered=True
            out_cat = root / "07_EVAL_RESULTS" / "wf29_rev4_catastrophic"
            ev_cat, tr_cat, eval_cat = _mk_stubs(dcln_val=0.008)
            res_cat = sb_orch.run_stage_b_pipeline(
                stage="loso",
                data_root=root,
                cache_dir=root / "cache",
                out_dir=out_cat,
                device="cpu",
                dry_run_mock=True,
                bootstrap_b=20,
                lambda_clean_grid=(1.0, 3.0),
                tau_grid=(0.0, 0.1),
                stop_after_fold=0,
                resume=True,
                cache_mod=_StubCacheMod(),
                selector_mod=_StubSelectorMod(),
                arms_mod=_StubArmsMod(),
                oracle_mod=v4_oracle,
                data_mod=_StubDataMod(),
                metrics_mod=v3_metrics,
                train_run_fn=tr_cat,
                eval_ckpt_fn=eval_cat,
            )
            self.assertEqual(res_cat["decision"]["verdict"], "LOSO_PARTIAL_STOPPED_AFTER_FOLD")
            self.assertEqual(res_cat["stopped_after_fold"], 0)
            self.assertEqual(res_cat["completed_folds"], [0])
            self.assertAlmostEqual(res_cat["fold0_catastrophic_dclean_thresh"], 0.005, places=9)
            self.assertTrue(res_cat["fold0_catastrophic_filter_triggered"])
            self.assertTrue((out_cat / "stage1_loso_c3_fold0.json").is_file())
            self.assertFalse((out_cat / "stage1_loso_c3.json").is_file())
            self.assertIn("LOSO_PARTIAL_STOPPED_AFTER_FOLD", (out_cat / "stage_b_report.md").read_text(encoding="utf-8"))

            # 5) Full lifecycle: bench -> loso(stop_after_fold=0) -> loso(resume=True, folds 1..3) -> full(resume=True reuses bench & stage1_loso_c3.json)
            out_life = root / "07_EVAL_RESULTS" / "wf29_rev4_lifecycle"
            bench_calls = {"n": 0}

            def _bench_ov(mb, acc, csz):
                bench_calls["n"] += 1
                return {
                    "passed": True, "effective_microbatch": mb, "effective_grad_accum": acc,
                    "effective_crop_size": csz, "sec_per_step": 0.01, "peak_cuda_vram_mib": 0.0,
                }

            res_b = sb_orch.run_stage_b_pipeline(
                stage="bench",
                data_root=root,
                cache_dir=root / "cache",
                out_dir=out_life,
                device="cpu",
                dry_run_mock=True,
                bootstrap_b=20,
                bench_steps=2,
                cache_mod=_StubCacheMod(),
                selector_mod=_StubSelectorMod(),
                arms_mod=_StubArmsMod(),
                oracle_mod=v4_oracle,
                data_mod=_StubDataMod(),
                metrics_mod=v3_metrics,
                bench_step_override=_bench_ov,
            )
            self.assertEqual(res_b["status"], "BENCH_PASS")
            self.assertIsNone(res_b["overfit_16_gate_error"])
            self.assertEqual(bench_calls["n"], 1)

            ev_f0, tr_f0, eval_f0 = _mk_stubs(dcln_val=0.0001)
            res_p0 = sb_orch.run_stage_b_pipeline(
                stage="loso",
                data_root=root,
                cache_dir=root / "cache",
                out_dir=out_life,
                device="cpu",
                dry_run_mock=True,
                bootstrap_b=20,
                lambda_clean_grid=(1.0,),
                tau_grid=(0.0,),
                stop_after_fold=0,
                resume=True,
                cache_mod=_StubCacheMod(),
                selector_mod=_StubSelectorMod(),
                arms_mod=_StubArmsMod(),
                oracle_mod=v4_oracle,
                data_mod=_StubDataMod(),
                metrics_mod=v3_metrics,
                train_run_fn=tr_f0,
                eval_ckpt_fn=eval_f0,
            )
            self.assertFalse(res_p0["fold0_catastrophic_filter_triggered"])
            self.assertEqual(len([e for e in ev_f0 if e.startswith("train:C3:")]), 1)
            self.assertFalse((out_life / "stage1_loso_c3.json").is_file())

            # Fail-closed fold corruption checks before resuming
            f0_path = out_life / "stage1_loso_c3_fold0.json"
            f0_orig_bytes = f0_path.read_bytes()
            f0_orig = json.loads(f0_orig_bytes.decode("utf-8"))
            # 5a) complete=False -> ValueError
            sb_orch._atomic_write_json(f0_path, {**f0_orig, "complete": False})
            with self.assertRaises(ValueError):
                sb_orch.run_stage_b_pipeline(
                    stage="loso", data_root=root, cache_dir=root / "cache", out_dir=out_life,
                    device="cpu", dry_run_mock=True, bootstrap_b=20, lambda_clean_grid=(1.0,), tau_grid=(0.0,),
                    resume=True, cache_mod=_StubCacheMod(), selector_mod=_StubSelectorMod(),
                    arms_mod=_StubArmsMod(), oracle_mod=v4_oracle, data_mod=_StubDataMod(),
                    metrics_mod=v3_metrics, train_run_fn=tr_f0, eval_ckpt_fn=eval_f0,
                )
            # 5b) tampered checkpoint .pt sha256 -> ValueError
            sb_orch._atomic_write_json(f0_path, f0_orig)
            ckpt0_p = Path(f0_orig["checkpoints"][0]["path"])
            ckpt0_orig = ckpt0_p.read_bytes()
            ckpt0_p.write_bytes(b"TAMPERED_CKPT")
            with self.assertRaises(ValueError):
                sb_orch.run_stage_b_pipeline(
                    stage="loso", data_root=root, cache_dir=root / "cache", out_dir=out_life,
                    device="cpu", dry_run_mock=True, bootstrap_b=20, lambda_clean_grid=(1.0,), tau_grid=(0.0,),
                    resume=True, cache_mod=_StubCacheMod(), selector_mod=_StubSelectorMod(),
                    arms_mod=_StubArmsMod(), oracle_mod=v4_oracle, data_mod=_StubDataMod(),
                    metrics_mod=v3_metrics, train_run_fn=tr_f0, eval_ckpt_fn=eval_f0,
                )
            ckpt0_p.write_bytes(ckpt0_orig)

            # 5b2) QA-2: checkpoint path pointing to arbitrary .py file (even with valid SHA!) -> ValueError
            fake_py = root / "evil_ckpt.py"
            fake_py.write_text("# not a checkpoint\n", encoding="utf-8")
            fake_py_sha = sb_orch._sha256_file(fake_py)
            f0_bad_py = {
                **f0_orig,
                "checkpoints": [{"lambda_clean": 1.0, "path": str(fake_py), "sha256": fake_py_sha}],
            }
            sb_orch._atomic_write_json(f0_path, f0_bad_py)
            with self.assertRaises(ValueError, msg="QA-2 must reject .py checkpoint path even with matching SHA"):
                sb_orch.run_stage_b_pipeline(
                    stage="loso", data_root=root, cache_dir=root / "cache", out_dir=out_life,
                    device="cpu", dry_run_mock=True, bootstrap_b=20, lambda_clean_grid=(1.0,), tau_grid=(0.0,),
                    resume=True, cache_mod=_StubCacheMod(), selector_mod=_StubSelectorMod(),
                    arms_mod=_StubArmsMod(), oracle_mod=v4_oracle, data_mod=_StubDataMod(),
                    metrics_mod=v3_metrics, train_run_fn=tr_f0, eval_ckpt_fn=eval_f0,
                )

            # 5b3) QA-2: raw record algebraic mismatch (delta_lpips_clean_sum=99 with n_clean=100, dcln=0.0001) -> ValueError
            f0_bad_sum = json.loads(f0_orig_bytes.decode("utf-8"))
            f0_bad_sum["per_lam_tau_records"]["lam=1.0|tau=0.0"][0]["n_clean"] = 100
            f0_bad_sum["per_lam_tau_records"]["lam=1.0|tau=0.0"][0]["delta_lpips_clean"] = 0.0001
            f0_bad_sum["per_lam_tau_records"]["lam=1.0|tau=0.0"][0]["delta_lpips_clean_sum"] = 99.0
            sb_orch._atomic_write_json(f0_path, f0_bad_sum)
            with self.assertRaises(ValueError, msg="QA-2 must reject delta_lpips_clean_sum != delta_lpips_clean * n_clean"):
                sb_orch.run_stage_b_pipeline(
                    stage="loso", data_root=root, cache_dir=root / "cache", out_dir=out_life,
                    device="cpu", dry_run_mock=True, bootstrap_b=20, lambda_clean_grid=(1.0,), tau_grid=(0.0,),
                    resume=True, cache_mod=_StubCacheMod(), selector_mod=_StubSelectorMod(),
                    arms_mod=_StubArmsMod(), oracle_mod=v4_oracle, data_mod=_StubDataMod(),
                    metrics_mod=v3_metrics, train_run_fn=tr_f0, eval_ckpt_fn=eval_f0,
                )

            # 5b4) QA-2: tampered fold_grid_summary disagreeing with recomputed raw records -> ValueError
            f0_bad_fgs = json.loads(f0_orig_bytes.decode("utf-8"))
            f0_bad_fgs["fold_grid_summary"]["lam=1.0|tau=0.0"]["recovery_all_damaged"] = 0.99
            f0_bad_fgs["fold_max_recovery_all_damaged"] = 0.99
            sb_orch._atomic_write_json(f0_path, f0_bad_fgs)
            with self.assertRaises(ValueError, msg="QA-2 must reject fold_grid_summary mismatch vs raw records"):
                sb_orch.run_stage_b_pipeline(
                    stage="loso", data_root=root, cache_dir=root / "cache", out_dir=out_life,
                    device="cpu", dry_run_mock=True, bootstrap_b=20, lambda_clean_grid=(1.0,), tau_grid=(0.0,),
                    resume=True, cache_mod=_StubCacheMod(), selector_mod=_StubSelectorMod(),
                    arms_mod=_StubArmsMod(), oracle_mod=v4_oracle, data_mod=_StubDataMod(),
                    metrics_mod=v3_metrics, train_run_fn=tr_f0, eval_ckpt_fn=eval_f0,
                )
            sb_orch._atomic_write_json(f0_path, f0_orig)

            # 5c) Resume fold 0 and finish folds 1..3 (fold 0 MUST NOT re-train or re-eval!)
            ev_res, tr_res, eval_res = _mk_stubs(dcln_val=0.0001)
            res_loso = sb_orch.run_stage_b_pipeline(
                stage="loso",
                data_root=root,
                cache_dir=root / "cache",
                out_dir=out_life,
                device="cpu",
                dry_run_mock=True,
                bootstrap_b=20,
                lambda_clean_grid=(1.0,),
                tau_grid=(0.0,),
                resume=True,
                cache_mod=_StubCacheMod(),
                selector_mod=_StubSelectorMod(),
                arms_mod=_StubArmsMod(),
                oracle_mod=v4_oracle,
                data_mod=_StubDataMod(),
                metrics_mod=v3_metrics,
                train_run_fn=tr_res,
                eval_ckpt_fn=eval_res,
            )
            self.assertEqual(res_loso["decision"]["verdict"], "LOSO_PASS_READY_FOR_STAGE2")
            self.assertTrue((out_life / "stage1_loso_c3.json").is_file())
            self.assertFalse(any("fold0_" in e for e in ev_res), f"Fold 0 should have been resumed, not re-run: {ev_res}")
            self.assertEqual(len([e for e in ev_res if e.startswith("train:C3:")]), 3)

            # 5d) QA-1: Tampered stage1_loso_c3.json (status, completed_folds=[], oof_per_series=None,
            #     oof_grid drift vs 4 folds, or missing fold artifact) rejected on --stage full --resume
            s1_path = out_life / "stage1_loso_c3.json"
            s1_orig_bytes = s1_path.read_bytes()
            s1_orig = json.loads(s1_orig_bytes.decode("utf-8"))
            s1_bad_grid = json.loads(s1_orig_bytes.decode("utf-8"))
            s1_bad_grid["oof_grid"]["lam=1.0|tau=0.0"]["recovery_all_damaged"] = 0.55
            for qa1_tag, bad_s1 in (
                ("status", {**s1_orig, "status": "STOP_LOSO_GATE"}),
                ("empty_completed_folds", {**s1_orig, "completed_folds": []}),
                ("null_oof_per_series", {**s1_orig, "oof_per_series": {s: None for s in sb_orch.DEV_CAL_SERIES}}),
                ("drifted_oof_grid", s1_bad_grid),
            ):
                sb_orch._atomic_write_json(s1_path, bad_s1)
                with self.assertRaises(ValueError, msg=f"QA-1 must reject {qa1_tag}"):
                    sb_orch.run_stage_b_pipeline(
                        stage="full", data_root=root, cache_dir=root / "cache", out_dir=out_life,
                        device="cpu", dry_run_mock=True, bootstrap_b=20, bench_steps=2,
                        lambda_clean_grid=(1.0,), tau_grid=(0.0,), resume=True,
                        cache_mod=_StubCacheMod(), selector_mod=_StubSelectorMod(),
                        arms_mod=_StubArmsMod(), oracle_mod=v4_oracle, data_mod=_StubDataMod(),
                        metrics_mod=v3_metrics, train_run_fn=tr_res, eval_ckpt_fn=eval_res,
                        bench_step_override=_bench_ov,
                    )
            sb_orch._atomic_write_json(s1_path, s1_orig)

            # Missing fold artifact on disk MUST fail-closed on --stage full --resume
            f3_path = out_life / "stage1_loso_c3_fold3.json"
            f3_orig_bytes = f3_path.read_bytes()
            f3_path.unlink()
            with self.assertRaises(ValueError, msg="QA-1 must reject missing fold3 artifact on reuse"):
                sb_orch.run_stage_b_pipeline(
                    stage="full", data_root=root, cache_dir=root / "cache", out_dir=out_life,
                    device="cpu", dry_run_mock=True, bootstrap_b=20, bench_steps=2,
                    lambda_clean_grid=(1.0,), tau_grid=(0.0,), resume=True,
                    cache_mod=_StubCacheMod(), selector_mod=_StubSelectorMod(),
                    arms_mod=_StubArmsMod(), oracle_mod=v4_oracle, data_mod=_StubDataMod(),
                    metrics_mod=v3_metrics, train_run_fn=tr_res, eval_ckpt_fn=eval_res,
                    bench_step_override=_bench_ov,
                )
            f3_path.write_bytes(f3_orig_bytes)

            # 5e) --stage full --resume reuses BOTH stage0_benchmark.json AND stage1_loso_c3.json!
            ev_full, tr_full, eval_full = _mk_stubs(dcln_val=0.0001)
            res_full = sb_orch.run_stage_b_pipeline(
                stage="full",
                data_root=root,
                cache_dir=root / "cache",
                out_dir=out_life,
                device="cpu",
                dry_run_mock=True,
                bootstrap_b=20,
                bench_steps=2,
                lambda_clean_grid=(1.0,),
                tau_grid=(0.0,),
                resume=True,
                cache_mod=_StubCacheMod(),
                selector_mod=_StubSelectorMod(),
                arms_mod=_StubArmsMod(),
                oracle_mod=v4_oracle,
                data_mod=_StubDataMod(),
                metrics_mod=v3_metrics,
                train_run_fn=tr_full,
                eval_ckpt_fn=eval_full,
                bench_step_override=_bench_ov,
            )
            self.assertEqual(bench_calls["n"], 1, "--stage full --resume MUST reuse valid stage0_benchmark.json!")
            self.assertFalse(any("train:C3:C3_lam" in e for e in ev_full), f"C3 LOSO folds MUST be reused: {ev_full}")
            self.assertTrue(any("C3_learned_final.pt" in e for e in ev_full))
            self.assertEqual(res_full["decision"]["verdict"], "GO")

            # 6) --stage full --resume with valid STOP_LOSO_GATE stage1_loso_c3.json stops BEFORE C3 refit/C5/hold24
            out_stop_reuse = root / "07_EVAL_RESULTS" / "wf29_rev4_stop_reuse"
            sb_orch.run_stage_b_pipeline(
                stage="bench", data_root=root, cache_dir=root / "cache", out_dir=out_stop_reuse,
                device="cpu", dry_run_mock=True, bootstrap_b=20, bench_steps=2,
                cache_mod=_StubCacheMod(), selector_mod=_StubSelectorMod(),
                arms_mod=_StubArmsMod(), oracle_mod=v4_oracle, data_mod=_StubDataMod(),
                metrics_mod=v3_metrics, bench_step_override=_bench_ov,
            )
            _, tr_low, eval_low = _mk_stubs(dcln_val=0.0001, n_rec_c3=15)
            sb_orch.run_stage_b_pipeline(
                stage="loso", data_root=root, cache_dir=root / "cache", out_dir=out_stop_reuse,
                device="cpu", dry_run_mock=True, bootstrap_b=20, lambda_clean_grid=(1.0,), tau_grid=(0.0,),
                resume=True, cache_mod=_StubCacheMod(), selector_mod=_StubSelectorMod(),
                arms_mod=_StubArmsMod(), oracle_mod=v4_oracle, data_mod=_StubDataMod(),
                metrics_mod=v3_metrics, train_run_fn=tr_low, eval_ckpt_fn=eval_low,
            )
            ev_sr, tr_sr, eval_sr = _mk_stubs(dcln_val=0.0001, n_rec_c3=15)
            res_sr = sb_orch.run_stage_b_pipeline(
                stage="full", data_root=root, cache_dir=root / "cache", out_dir=out_stop_reuse,
                device="cpu", dry_run_mock=True, bootstrap_b=20, bench_steps=2,
                lambda_clean_grid=(1.0,), tau_grid=(0.0,), resume=True,
                cache_mod=_StubCacheMod(), selector_mod=_StubSelectorMod(),
                arms_mod=_StubArmsMod(), oracle_mod=v4_oracle, data_mod=_StubDataMod(),
                metrics_mod=v3_metrics, train_run_fn=tr_sr, eval_ckpt_fn=eval_sr,
                bench_step_override=_bench_ov,
            )
            self.assertEqual(res_sr["decision"]["verdict"], "STOP_LOSO_GATE")
            self.assertEqual(ev_sr, [], f"STOP_LOSO_GATE reuse MUST NOT run any train/eval: {ev_sr}")
            self.assertFalse((out_stop_reuse / "hold24_opened.json").is_file())

            # 7) Rev 5 regressions: #670, #671/M4, #672, M1, M2, M3
            out_r5 = root / "07_EVAL_RESULTS" / "wf29_rev5_regressions"
            sb_orch.run_stage_b_pipeline(
                stage="bench", data_root=root, cache_dir=root / "cache", out_dir=out_r5,
                device="cpu", dry_run_mock=True, bootstrap_b=20, bench_steps=2,
                cache_mod=_StubCacheMod(), selector_mod=_StubSelectorMod(),
                arms_mod=_StubArmsMod(), oracle_mod=v4_oracle, data_mod=_StubDataMod(),
                metrics_mod=v3_metrics, bench_step_override=_bench_ov,
            )
            _, tr_r5, eval_r5 = _mk_stubs(dcln_val=0.0001, n_rec_c3=80)
            sb_orch.run_stage_b_pipeline(
                stage="loso", data_root=root, cache_dir=root / "cache", out_dir=out_r5,
                device="cpu", dry_run_mock=True, bootstrap_b=20, lambda_clean_grid=(1.0,), tau_grid=(0.0,),
                resume=True, cache_mod=_StubCacheMod(), selector_mod=_StubSelectorMod(),
                arms_mod=_StubArmsMod(), oracle_mod=v4_oracle, data_mod=_StubDataMod(),
                metrics_mod=v3_metrics, train_run_fn=tr_r5, eval_ckpt_fn=eval_r5,
            )
            r5_f0_p = out_r5 / "stage1_loso_c3_fold0.json"
            r5_f0_orig = r5_f0_p.read_bytes()
            r5_s1_p = out_r5 / "stage1_loso_c3.json"
            r5_s1_orig = r5_s1_p.read_bytes()

            # 7a) Blocker #670: doubling variant denominator 80/1000 -> 160/2000 while base stays 1000 -> ValueError
            f0_670 = json.loads(r5_f0_orig.decode("utf-8"))
            f0_670["per_lam_tau_records"]["lam=1.0|tau=0.0"][0]["n_recovered_damaged"] = 160
            f0_670["per_lam_tau_records"]["lam=1.0|tau=0.0"][0]["n_damaged"] = 2000
            f0_670["per_lam_tau_records"]["lam=1.0|tau=0.0"][0]["recovery_all_damaged"] = 0.08
            sb_orch._atomic_write_json(r5_f0_p, f0_670)
            with self.assertRaises(ValueError, msg="#670 must reject variant n_damaged != base n_damaged"):
                sb_orch.run_stage_b_pipeline(
                    stage="full", data_root=root, cache_dir=root / "cache", out_dir=out_r5,
                    device="cpu", dry_run_mock=True, bootstrap_b=20, bench_steps=2,
                    lambda_clean_grid=(1.0,), tau_grid=(0.0,), resume=True,
                    cache_mod=_StubCacheMod(), selector_mod=_StubSelectorMod(),
                    arms_mod=_StubArmsMod(), oracle_mod=v4_oracle, data_mod=_StubDataMod(),
                    metrics_mod=v3_metrics, train_run_fn=tr_r5, eval_ckpt_fn=eval_r5,
                    bench_step_override=_bench_ov,
                )

            # 7b) Minor #672: net_flow_miss_num=999999 rejected with ValueError
            f0_672 = json.loads(r5_f0_orig.decode("utf-8"))
            f0_672["per_lam_tau_records"]["lam=1.0|tau=0.0"][0]["net_flow_miss_num"] = 999999
            sb_orch._atomic_write_json(r5_f0_p, f0_672)
            with self.assertRaises(ValueError, msg="#672 must reject mismatched net_flow_miss_num"):
                sb_orch.run_stage_b_pipeline(
                    stage="full", data_root=root, cache_dir=root / "cache", out_dir=out_r5,
                    device="cpu", dry_run_mock=True, bootstrap_b=20, bench_steps=2,
                    lambda_clean_grid=(1.0,), tau_grid=(0.0,), resume=True,
                    cache_mod=_StubCacheMod(), selector_mod=_StubSelectorMod(),
                    arms_mod=_StubArmsMod(), oracle_mod=v4_oracle, data_mod=_StubDataMod(),
                    metrics_mod=v3_metrics, train_run_fn=tr_r5, eval_ckpt_fn=eval_r5,
                    bench_step_override=_bench_ov,
                )
            r5_f0_p.write_bytes(r5_f0_orig)

            # 7c) Minor #671 / M4: any_invalid=True & spoofed selected_summary rejected with ValueError
            s1_any_inv = json.loads(r5_s1_orig.decode("utf-8"))
            s1_any_inv["oof_grid"]["lam=1.0|tau=0.0"]["non_regression_vs_base"]["any_invalid"] = True
            s1_bad_sel = json.loads(r5_s1_orig.decode("utf-8"))
            s1_bad_sel["selected_summary"]["recovery_all_damaged"] = 0.99
            s1_hold = json.loads(r5_s1_orig.decode("utf-8"))
            s1_hold["status"] = "HOLD"
            s1_hold["aborted_hold"] = True
            for tag_r5, bad_s1_r5 in (
                ("#671_any_invalid", s1_any_inv),
                ("#671_selected_summary", s1_bad_sel),
                ("M1_HOLD_reuse", s1_hold),
            ):
                sb_orch._atomic_write_json(r5_s1_p, bad_s1_r5)
                with self.assertRaises(ValueError, msg=f"Rev 5 {tag_r5} must fail-closed"):
                    sb_orch.run_stage_b_pipeline(
                        stage="full", data_root=root, cache_dir=root / "cache", out_dir=out_r5,
                        device="cpu", dry_run_mock=True, bootstrap_b=20, bench_steps=2,
                        lambda_clean_grid=(1.0,), tau_grid=(0.0,), resume=True,
                        cache_mod=_StubCacheMod(), selector_mod=_StubSelectorMod(),
                        arms_mod=_StubArmsMod(), oracle_mod=v4_oracle, data_mod=_StubDataMod(),
                        metrics_mod=v3_metrics, train_run_fn=tr_r5, eval_ckpt_fn=eval_r5,
                        bench_step_override=_bench_ov,
                    )
            r5_s1_p.write_bytes(r5_s1_orig)

            # 7d) M3: resume=False MUST unlink stale stage1_loso_c3.json & fold0 JSON BEFORE training starts
            def _train_boom(recs, **kw):
                raise RuntimeError("INTENTIONAL_CRASH_M3")

            with self.assertRaises(RuntimeError):
                sb_orch.run_stage_b_pipeline(
                    stage="loso", data_root=root, cache_dir=root / "cache", out_dir=out_r5,
                    device="cpu", dry_run_mock=True, bootstrap_b=20, lambda_clean_grid=(1.0,), tau_grid=(0.0,),
                    resume=False, cache_mod=_StubCacheMod(), selector_mod=_StubSelectorMod(),
                    arms_mod=_StubArmsMod(), oracle_mod=v4_oracle, data_mod=_StubDataMod(),
                    metrics_mod=v3_metrics, train_run_fn=_train_boom, eval_ckpt_fn=eval_r5,
                )
            self.assertFalse(r5_s1_p.is_file(), "M3: resume=False must unlink stale stage1_loso_c3.json before training")
            self.assertFalse(r5_f0_p.is_file(), "M3: resume=False must unlink stale fold0 JSON before training")

            # 7e) M2: fold with raw_nonfinite=True MUST NOT write fold JSON (and deletes any stale one)
            out_m2 = root / "07_EVAL_RESULTS" / "wf29_rev5_m2_nonfinite"
            def _eval_nf(ckpt, rows, **kw):
                out_e = eval_r5(ckpt, rows, **kw)
                out_e["tau_records"][0.0][0]["raw_nonfinite"] = True
                out_e["tau_records"][0.0][0]["recovery_all_damaged"] = float("nan")
                return out_e

            res_m2 = sb_orch.run_stage_b_pipeline(
                stage="loso", data_root=root, cache_dir=root / "cache", out_dir=out_m2,
                device="cpu", dry_run_mock=True, bootstrap_b=20, lambda_clean_grid=(1.0,), tau_grid=(0.0,),
                stop_after_fold=0, resume=True, cache_mod=_StubCacheMod(), selector_mod=_StubSelectorMod(),
                arms_mod=_StubArmsMod(), oracle_mod=v4_oracle, data_mod=_StubDataMod(),
                metrics_mod=v3_metrics, train_run_fn=tr_r5, eval_ckpt_fn=_eval_nf,
            )
            self.assertEqual(res_m2["decision"]["verdict"], "LOSO_PARTIAL_STOPPED_AFTER_FOLD")
            self.assertFalse((out_m2 / "stage1_loso_c3_fold0.json").is_file(), "M2: non-finite fold MUST NOT write fold JSON")


if __name__ == "__main__":
    unittest.main()
