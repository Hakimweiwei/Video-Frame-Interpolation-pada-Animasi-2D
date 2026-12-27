"""CPU-only unit tests for Package 26C Rev 3 (scripts/precheck_multiscale_v4.py & scripts/precheck_v4/__init__.py)."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
import unittest
import weakref
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import scripts.precheck_v4 as precheck_v4_pkg
import scripts.precheck_multiscale_v4 as v4_orch
from scripts.precheck_v3 import metrics_g1_v3 as v3_metrics
from scripts.precheck_v4 import oracle_and_stats as real_oracle_mod


# --------------------------------------------------------------------------- Deterministic Test Fixtures


def _make_fake_rows(
    split: str,
    series_list: Sequence[str],
    per_series: int,
    *,
    include_clip_3934: bool = False,
) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    idx = 0
    for s_idx, series in enumerate(series_list):
        for k in range(per_series):
            idx += 1
            cf = 20.0 + 10.0 * s_idx + 2.0 * k
            cid = "CLIP_3934" if (include_clip_3934 and idx == 1) else f"{split}_{series}_c{idx:03d}"
            rows.append(
                {
                    "triplet_id": f"{split}_{series}_t{idx:03d}",
                    "clip_id": cid,
                    "Series_Group_ID": series,
                    "dev_split": split,
                    "diag_role": "good_control" if k == 0 else "diagnosis_case",
                    "core_flow_p50_ab": f"{cf:.2f}",
                    "core_flow_p50_bc": f"{cf + 2.0:.2f}",
                }
            )
    return rows


def _make_synthetic_sample_out(
    row: Mapping[str, Any],
    *,
    hw: Tuple[int, int] = (48, 48),
    inject_nan_in: Optional[str] = None,
    c3_gain: float = 0.35,
    c4_gain: float = 0.02,
    tracker_refs: Optional[List[weakref.ref]] = None,
) -> Dict[str, Any]:
    h, w = hw
    rng = np.random.default_rng(abs(hash(str(row["triplet_id"]))) % (2**31))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    gt = np.zeros((h, w, 3), dtype=np.float32)
    gt[..., 0] = 0.35 + 0.3 * (yy / max(1.0, float(h - 1)))
    gt[..., 1] = 0.45 + 0.25 * (xx / max(1.0, float(w - 1)))
    gt[..., 2] = 0.55
    ink = (np.abs(yy - h * 0.5) <= 0.8) | (np.abs(xx - w * 0.5) <= 0.8)
    gt[ink] = np.array([0.05, 0.05, 0.07], dtype=np.float32)

    img_a = np.roll(gt, shift=-2, axis=1).astype(np.float32)
    img_c = np.roll(gt, shift=2, axis=1).astype(np.float32)

    alpha = ((yy - h * 0.5) ** 2 + (xx - w * 0.5) ** 2 <= (min(h, w) * 0.20) ** 2).astype(np.float32)
    halo_valid = np.ones((h, w), dtype=bool)

    damaged_mask = np.zeros((h, w), dtype=bool)
    damaged_mask[4:20, 4:20] = True
    flow_miss_mask = damaged_mask.copy()
    clean_mask = ~damaged_mask

    d0_cat_map = np.zeros((h, w), dtype=np.int32)
    d0_cat_map[4:12, 4:20] = 2  # one_sided_valid_source
    d0_cat_map[12:20, 4:20] = 6  # straight_near_midpoint_rife_miss

    noise = rng.normal(0.0, 0.005, size=(h, w, 3)).astype(np.float32)
    base_s10 = np.clip(gt + noise, 0.0, 1.0).astype(np.float32)
    base_s10[damaged_mask] = np.clip(1.0 - gt[damaged_mask], 0.0, 1.0)

    def _mix_towards_gt(strength: float) -> np.ndarray:
        out = base_s10.copy()
        out[damaged_mask] = np.clip(
            (1.0 - strength) * base_s10[damaged_mask] + strength * gt[damaged_mask],
            0.0,
            1.0,
        )
        return out

    w0_s10 = _mix_towards_gt(0.10)
    w1_s10 = _mix_towards_gt(0.12)
    pred_s05 = _mix_towards_gt(c3_gain * 0.9)
    w0_s05 = _mix_towards_gt(c3_gain)
    w1_s05 = _mix_towards_gt(c3_gain * 0.8)
    pred_c4a = _mix_towards_gt(c4_gain)
    w0_c4a = _mix_towards_gt(c4_gain + 0.05)
    w1_c4a = _mix_towards_gt(c4_gain + 0.03)
    pred_c4b = _mix_towards_gt(c4_gain * 0.5)
    w0_c4b = _mix_towards_gt(c4_gain + 0.02)
    w1_c4b = _mix_towards_gt(c4_gain + 0.01)
    pred_flip = _mix_towards_gt(0.08)
    w0_flip = _mix_towards_gt(0.11)
    w1_flip = _mix_towards_gt(0.09)
    d_onesided_pred = base_s10.copy()
    one_sided_mask = d0_cat_map == 2
    d_onesided_pred[one_sided_mask] = gt[one_sided_mask]

    if inject_nan_in == "C4a":
        pred_c4a = pred_c4a.copy()
        pred_c4a[0, 0, 0] = np.nan
    elif inject_nan_in == "W0_s05":
        w0_s05 = w0_s05.copy()
        w0_s05[2, 2, 1] = np.inf
    elif inject_nan_in == "s10_hflip_w0":
        w0_flip = w0_flip.copy()
        w0_flip[1, 1, 0] = np.nan
    elif inject_nan_in == "s05_w0":
        w0_s05 = w0_s05.copy()
        w0_s05[1, 1, 0] = np.nan
    elif inject_nan_in == "C4b_w0":
        w0_c4b = w0_c4b.copy()
        w0_c4b[1, 1, 0] = np.nan

    base_lpips_map = np.abs(base_s10 - gt).mean(axis=-1).astype(np.float32) * 1.5

    class _TrackedBlob(dict):
        pass

    out = _TrackedBlob(
        {
            "triplet_id": str(row["triplet_id"]),
            "clip_id": str(row["clip_id"]),
            "series": str(row["Series_Group_ID"]),
            "dev_split": str(row["dev_split"]),
            "core_flow_ref": 0.5 * (float(row["core_flow_p50_ab"]) + float(row["core_flow_p50_bc"])),
            "raft_hw_logged": (576, 1024),
            "img_a": img_a,
            "gt": gt,
            "img_c": img_c,
            "alpha_mask": alpha,
            "has_alpha": True,
            "halo_valid_region_mask": halo_valid,
            "s10": {"pred": base_s10, "w0": w0_s10, "w1": w1_s10},
            "base_s10": base_s10,
            "base_lpips_map": base_lpips_map,
            "damaged_mask": damaged_mask,
            "flow_miss_mask": flow_miss_mask,
            "clean_mask": clean_mask,
            "d0_cat_map": d0_cat_map,
            "motion_mag_px": 45.0,
            "motion_bucket": "med_20_60px",
            "branches": {
                "s10": {"pred": base_s10, "w0": w0_s10, "w1": w1_s10},
                "s05": {"pred": pred_s05, "w0": w0_s05, "w1": w1_s05},
                "C4a": {"pred": pred_c4a, "w0": w0_c4a, "w1": w1_c4a},
                "C4b": {"pred": pred_c4b, "w0": w0_c4b, "w1": w1_c4b},
                "s10_hflip": {"pred": pred_flip, "w0": w0_flip, "w1": w1_flip},
            },
            "d_onesided": {
                "pred": d_onesided_pred,
                "n_one_sided_px": int(one_sided_mask.sum()),
                "n_only_a_px": int(one_sided_mask.sum() // 2),
                "n_only_c_px": int(one_sided_mask.sum() - one_sided_mask.sum() // 2),
            },
        }
    )
    if tracker_refs is not None:
        tracker_refs.append(weakref.ref(out))
    return out


def _fast_lpips_spatial_fn(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    return (np.abs(np.asarray(pred, dtype=np.float32) - np.asarray(gt, dtype=np.float32)).mean(axis=-1) * 1.5).astype(
        np.float32
    )


def _write_retry48_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    fieldnames = list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mock_save_d0_artifact(phase1_out: Mapping[str, Any], out_npz_path: Path) -> Dict[str, Any]:
    out_npz_path = Path(out_npz_path)
    out_npz_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "triplet_id": str(phase1_out["triplet_id"]),
        "clip_id": str(phase1_out["clip_id"]),
        "series": str(phase1_out["series"]),
        "dev_split": str(phase1_out["dev_split"]),
        "core_flow_ref": float(phase1_out["core_flow_ref"]),
        "raft_hw_logged": list(phase1_out["raft_hw_logged"]),
        "motion_mag_px": float(phase1_out["motion_mag_px"]),
        "motion_bucket": str(phase1_out["motion_bucket"]),
        "n_one_sided_px": int(phase1_out["d_onesided"]["n_one_sided_px"]),
        "n_only_a_px": int(phase1_out["d_onesided"]["n_only_a_px"]),
        "n_only_c_px": int(phase1_out["d_onesided"]["n_only_c_px"]),
    }
    np.savez(
        out_npz_path,
        base_s10=phase1_out["base_s10"],
        w0_s10=phase1_out["s10"]["w0"],
        w1_s10=phase1_out["s10"]["w1"],
        base_lpips_map=phase1_out["base_lpips_map"],
        damaged_mask=phase1_out["damaged_mask"],
        flow_miss_mask=phase1_out["flow_miss_mask"],
        clean_mask=phase1_out["clean_mask"],
        d0_cat_map=phase1_out["d0_cat_map"],
        d_onesided_pred=phase1_out["d_onesided"]["pred"],
        meta_json=np.array(json.dumps(meta)),
    )
    sha = hashlib.sha256(out_npz_path.read_bytes()).hexdigest()
    return {
        "artifact_path": str(out_npz_path),
        "artifact_sha256": sha,
        "triplet_id": meta["triplet_id"],
        "clip_id": meta["clip_id"],
    }


def _mock_load_d0_artifact(
    npz_path: Path,
    expected_sha256: str,
    expected_triplet_id: str,
    expected_clip_id: Optional[str] = None,
) -> Dict[str, Any]:
    npz_path = Path(npz_path)
    if not npz_path.is_file():
        raise FileNotFoundError(str(npz_path))
    actual_sha = hashlib.sha256(npz_path.read_bytes()).hexdigest()
    if actual_sha != expected_sha256:
        raise ValueError("SHA mismatch")
    with np.load(npz_path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta_json"].item()))
        if meta["triplet_id"] != expected_triplet_id:
            raise ValueError("triplet_id mismatch")
        if expected_clip_id is not None and meta["clip_id"] != expected_clip_id:
            raise ValueError("clip_id mismatch")
        return {
            "meta": meta,
            "base_s10": z["base_s10"].copy(),
            "w0_s10": z["w0_s10"].copy(),
            "w1_s10": z["w1_s10"].copy(),
            "base_lpips_map": z["base_lpips_map"].copy(),
            "damaged_mask": z["damaged_mask"].copy(),
            "flow_miss_mask": z["flow_miss_mask"].copy(),
            "clean_mask": z["clean_mask"].copy(),
            "d0_cat_map": z["d0_cat_map"].copy(),
            "d_onesided_pred": z["d_onesided_pred"].copy(),
        }


class _StubOracleForcedVerdict:
    """Thin wrapper over real_oracle_mod that overrides only the final verdict string."""

    def __init__(self, forced_verdict: str) -> None:
        self.forced_verdict = forced_verdict

    def __getattr__(self, name: str) -> Any:
        return getattr(real_oracle_mod, name)

    def evaluate_stage_a_decision(self, **kwargs: Any) -> Dict[str, Any]:
        res = dict(real_oracle_mod.evaluate_stage_a_decision(**kwargs))
        res["verdict"] = self.forced_verdict
        return res


# --------------------------------------------------------------------------- Test Cases


class TestPrecheckMultiscaleV4(unittest.TestCase):
    def test_torch_on_import_false_and_zero_prod_asserts(self) -> None:
        code = (
            "import sys; "
            f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
            "import scripts.precheck_v4; "
            "import scripts.precheck_multiscale_v4; "
            "print('TORCH_LOADED=' + str('torch' in sys.modules))"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("TORCH_LOADED=False", proc.stdout)

        prod_files = [
            REPO_ROOT / "scripts" / "precheck_v4" / "__init__.py",
            REPO_ROOT / "scripts" / "precheck_multiscale_v4.py",
        ]
        for fpath in prod_files:
            tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
            asserts = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
            self.assertEqual(asserts, [], f"Production file {fpath.name} must contain 0 assert statements.")
        self.assertEqual(precheck_v4_pkg.__version__, "4.0.0")
        self.assertEqual(
            v4_orch.PLAN_DIGEST_LOCKED,
            "81b0e155e423c74b6545b9b580edfdaf636a510738299f9721a934bb0190054f",
        )

    def test_assert_safe_output_dir_protects_frozen_and_wf25(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo"
            root.mkdir(parents=True, exist_ok=True)
            forbidden_cases = [
                root,
                root / "07_EVAL_RESULTS" / "wf25_precheck_flow_corr_v3",
                root / "07_EVAL_RESULTS" / "wf25_precheck_flow_corr_v3" / "sub",
                root / "07_EVAL_RESULTS" / "m1_diag_anatomy_80",
                root / "05_PATCHES_576_V3_CLEAN" / "tmp",
                root / "06_CHECKPOINTS" / "tmp",
                root / "07_EVAL_RESULTS" / "val" / "out",
                root / "07_EVAL_RESULTS" / "test" / "out",
                Path("07_EVAL_RESULTS") / ".." / "escape",
            ]
            for bad in forbidden_cases:
                with self.assertRaises(ValueError, msg=f"Should reject {bad}"):
                    v4_orch.assert_safe_output_dir(bad, data_root=root)

            good = root / "07_EVAL_RESULTS" / "wf26_precheck_multiscale_v4"
            resolved = v4_orch.assert_safe_output_dir(good, data_root=root)
            self.assertEqual(resolved, good.resolve())

    def test_b1_regression_real_oracle_nan_in_three_paths_forces_hold_undefined_and_resume(self) -> None:
        """B1 regression using REAL production oracle_and_stats (no stub):
        C4a has high gain (would PASS_C4_DIRECT), but 1 NaN pixel in
        (i) s10_hflip@cal32, (ii) s05@hold24, (iii) C4b@hold24 MUST yield HOLD_UNDEFINED
        on both initial run and --resume!
        """
        cases = [
            ("cal32", "s10_hflip_w0"),
            ("hold24", "s05_w0"),
            ("hold24", "C4b_w0"),
        ]
        for target_split, nan_key in cases:
            with self.subTest(target_split=target_split, nan_key=nan_key):
                with tempfile.TemporaryDirectory() as td:
                    root = Path(td) / "repo"
                    out_dir = root / "07_EVAL_RESULTS" / f"wf26_b1_{target_split}_{nan_key}"
                    cal_rows = _make_fake_rows("cal32", v4_orch.DEV_CAL_SERIES[:2], per_series=2)
                    hold_rows = _make_fake_rows("hold24", v4_orch.DEV_HOLD_SERIES[:2], per_series=2)
                    r48_rows = _make_fake_rows("retry48", v4_orch.DEV_HOLD_SERIES, per_series=16)

                    target_tid = cal_rows[0]["triplet_id"] if target_split == "cal32" else hold_rows[0]["triplet_id"]

                    def _run_arms(row, models, **kw):
                        inj = nan_key if row["triplet_id"] == target_tid else None
                        return _make_synthetic_sample_out(row, inject_nan_in=inj, c4_gain=0.45, c3_gain=0.40)

                    kwargs = dict(
                        data_root=root,
                        out_dir=out_dir,
                        device="cpu",
                        dry_run_mock=True,
                        bootstrap_b=50,
                        seed=42,
                        load_splits_fn=lambda m, out_dir=None: {
                            "cal32": cal_rows,
                            "hold24": hold_rows,
                            "all_dev56": cal_rows + hold_rows,
                            "manifest_sha256": "b1b1" * 16,
                        },
                        assert_sterile_fn=lambda rows, strict_reject_g2=True: None,
                        build_models_fn=lambda **kw: {"lpips_spatial_fn": _fast_lpips_spatial_fn, "checkpoints": {}},
                        run_arms_fn=_run_arms,
                        build_retry48_fn=lambda dr, h24, out_csv, **kw: {
                            "manifest_path": str(out_csv),
                            "manifest_sha256": _write_retry48_csv(Path(out_csv), r48_rows),
                            "n_rows": 48,
                            "n_unique_clips": 48,
                            "pilot_alpha_count": 300,
                            "n_with_pilot_alpha": 40,
                            "per_series_counts": {},
                            "core_flow_summary": {},
                            "rows": r48_rows,
                        },
                        oracle_mod=real_oracle_mod,
                        metrics_mod=v3_metrics,
                    )
                    s1 = v4_orch.run_precheck_v4(resume=True, **kwargs)
                    self.assertTrue(s1["global_any_raw_nonfinite"])
                    self.assertEqual(s1["decision"]["verdict"], "HOLD_UNDEFINED")

                    # Resume must also remain HOLD_UNDEFINED
                    s2 = v4_orch.run_precheck_v4(resume=True, **kwargs)
                    self.assertTrue(s2["global_any_raw_nonfinite"])
                    self.assertEqual(s2["decision"]["verdict"], "HOLD_UNDEFINED")
                    self.assertEqual(s2["telemetry"]["n_cache_hits"], len(cal_rows) + len(hold_rows))

    def test_b2_standard_freezes_cal32_before_hold24_plus_report_m1_m2_and_clip3934(self) -> None:
        """B2 standard + M1 (recovery_rate in Section 6) + M2 (full elapsed_sec) + Rev 3 report tables."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo"
            out_dir = root / "07_EVAL_RESULTS" / "wf26_b2_std"
            cal_rows = _make_fake_rows("cal32", v4_orch.DEV_CAL_SERIES[:2], per_series=2)
            hold_rows = _make_fake_rows("hold24", v4_orch.DEV_HOLD_SERIES[:2], per_series=2, include_clip_3934=True)
            r48_rows = _make_fake_rows("retry48", v4_orch.DEV_HOLD_SERIES, per_series=16)

            events: List[str] = []
            sample_refs: List[weakref.ref] = []
            cal32_frozen_before_hold24 = {"ok": False}

            def _run_arms(row, models, **kw):
                events.append(f"run_arm:{row['dev_split']}:{row['triplet_id']}")
                if row["dev_split"] == "hold24" and not cal32_frozen_before_hold24["ok"]:
                    cal32_frozen_before_hold24["ok"] = (out_dir / "cal32_selection_frozen.json").is_file()
                if sample_refs:
                    self.assertIsNone(sample_refs[-1](), "Previous sample_out must be GC'd.")
                time.sleep(0.05)  # M2 verification: must be captured in elapsed_sec
                return _make_synthetic_sample_out(row, tracker_refs=sample_refs)

            summary = v4_orch.run_precheck_v4(
                data_root=root,
                out_dir=out_dir,
                device="cpu",
                dry_run_mock=True,
                bootstrap_b=50,
                seed=42,
                load_splits_fn=lambda m, out_dir=None: {
                    "cal32": cal_rows,
                    "hold24": hold_rows,
                    "all_dev56": cal_rows + hold_rows,
                    "manifest_sha256": "deadbeef" * 8,
                },
                assert_sterile_fn=lambda rows, strict_reject_g2=True: None,
                build_models_fn=lambda **kw: {"lpips_spatial_fn": _fast_lpips_spatial_fn, "checkpoints": {"mock": "ckpt"}},
                run_arms_fn=_run_arms,
                build_retry48_fn=lambda dr, h24, out_csv, **kw: (
                    events.append("lock_retry48"),
                    {
                        "manifest_path": str(out_csv),
                        "manifest_sha256": _write_retry48_csv(Path(out_csv), r48_rows),
                        "n_rows": 48,
                        "n_unique_clips": 48,
                        "pilot_alpha_count": 300,
                        "n_with_pilot_alpha": 40,
                        "per_series_counts": {},
                        "core_flow_summary": {},
                        "rows": r48_rows,
                    },
                )[1],
                oracle_mod=real_oracle_mod,
                metrics_mod=v3_metrics,
            )

            # B2: retry48 locked before clip 1, and cal32_selection_frozen.json existed before hold24 clip 1
            self.assertEqual(events[0], "lock_retry48")
            self.assertTrue(cal32_frozen_before_hold24["ok"], "cal32_selection_frozen.json must exist BEFORE hold24 clip 1.")
            self.assertIsNone(sample_refs[-1]())

            # M2: mean_clip_sec must reflect the 0.05s sleep in run_arms_fn
            self.assertGreaterEqual(summary["telemetry"]["mean_clip_sec"], 0.045)

            # M1 + Rev 3 Report checks
            report_md = (out_dir / "precheck_v4_report.md").read_text(encoding="utf-8")
            self.assertIn("pass0 (1-pass) Rec / dClean", report_md)
            self.assertIn("Sensitivitas `hold24` Tanpa `CLIP_3934`", report_md)
            self.assertIn("Pengungkapan Keterbatasan Amandemen Rev 3", report_md)
            # Section 6 must print a real percentage, NOT N/A
            sec6_idx = report_md.index("## 6. Recovery per `motion_bucket`")
            sec7_idx = report_md.index("## 7. Telemetri")
            sec6_text = report_md[sec6_idx:sec7_idx]
            self.assertIn("%", sec6_text)
            self.assertNotIn("| N/A |", sec6_text)
            self.assertTrue(summary["hold24_sensitivity_excl_CLIP_3934"]["clip_3934_present"])
            self.assertEqual(summary["hold24_sensitivity_excl_CLIP_3934"]["n_clips_excl"], len(hold_rows) - 1)

    def test_m3_official_param_lock_and_resume_seed_and_triplet_id_checks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo"
            out_dir = root / "07_EVAL_RESULTS" / "wf26_m3"
            cal_rows = _make_fake_rows("cal32", v4_orch.DEV_CAL_SERIES[:1], per_series=2)
            hold_rows = _make_fake_rows("hold24", v4_orch.DEV_HOLD_SERIES[:1], per_series=2)
            r48_rows = _make_fake_rows("retry48", v4_orch.DEV_HOLD_SERIES, per_series=16)

            # M3: official non-smoke non-mock rejects seed != 42 and bootstrap_b != 2000
            with self.assertRaises(ValueError):
                v4_orch.run_precheck_v4(data_root=root, out_dir=out_dir, dry_run_mock=False, seed=7, bootstrap_b=2000)
            with self.assertRaises(ValueError):
                v4_orch.run_precheck_v4(data_root=root, out_dir=out_dir, dry_run_mock=False, seed=42, bootstrap_b=50)

            arm_calls = {"count": 0}

            def _run_arms(row, models, **kw):
                arm_calls["count"] += 1
                return _make_synthetic_sample_out(row)

            common = dict(
                data_root=root,
                out_dir=out_dir,
                device="cpu",
                dry_run_mock=True,
                bootstrap_b=50,
                load_splits_fn=lambda m, out_dir=None: {
                    "cal32": cal_rows,
                    "hold24": hold_rows,
                    "all_dev56": cal_rows + hold_rows,
                    "manifest_sha256": "aaaa" * 16,
                },
                assert_sterile_fn=lambda rows, strict_reject_g2=True: None,
                build_models_fn=lambda **kw: {"lpips_spatial_fn": _fast_lpips_spatial_fn, "checkpoints": {"k": "v"}},
                run_arms_fn=_run_arms,
                build_retry48_fn=lambda dr, h24, out_csv, **kw: {
                    "manifest_path": str(out_csv),
                    "manifest_sha256": _write_retry48_csv(Path(out_csv), r48_rows),
                    "n_rows": 48,
                    "n_unique_clips": 48,
                    "pilot_alpha_count": 300,
                    "n_with_pilot_alpha": 40,
                    "per_series_counts": {},
                    "core_flow_summary": {},
                    "rows": r48_rows,
                },
                oracle_mod=real_oracle_mod,
                metrics_mod=v3_metrics,
            )

            # Run 1 (seed=42) -> 4 misses
            v4_orch.run_precheck_v4(resume=True, seed=42, **common)
            self.assertEqual(arm_calls["count"], 4)

            # Run 2 (seed=42) -> 4 hits, 0 re-runs
            s2 = v4_orch.run_precheck_v4(resume=True, seed=42, **common)
            self.assertEqual(arm_calls["count"], 4)
            self.assertEqual(s2["telemetry"]["n_cache_hits"], 4)

            # Run 3 (seed=43) -> MUST reject fingerprint mismatch!
            with self.assertRaises(ValueError):
                v4_orch.run_precheck_v4(resume=True, seed=43, **common)

            # Run 4: tamper triplet_id inside a clip cache file -> MUST reject!
            clip_files = list((out_dir / "_resume_cache" / "cal32").glob("*.json"))
            self.assertTrue(clip_files)
            tampered = json.loads(clip_files[0].read_text(encoding="utf-8"))
            tampered["triplet_id"] = "WRONG_TRIPLET_ID"
            clip_files[0].write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaises(ValueError):
                v4_orch.run_precheck_v4(resume=True, seed=42, **common)

    def test_smoke_mode_limit_cal_2_emits_no_decision_and_telemetry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo"
            out_dir = root / "07_EVAL_RESULTS" / "wf26_smoke"
            cal_rows = _make_fake_rows("cal32", v4_orch.DEV_CAL_SERIES[:2], per_series=2)
            hold_rows = _make_fake_rows("hold24", v4_orch.DEV_HOLD_SERIES[:1], per_series=2)
            r48_rows = _make_fake_rows("retry48", v4_orch.DEV_HOLD_SERIES, per_series=16)

            arm_calls: List[str] = []
            summary = v4_orch.run_precheck_v4(
                data_root=root,
                out_dir=out_dir,
                device="cpu",
                dry_run_mock=True,
                bootstrap_b=50,
                limit_cal=2,
                limit_hold=1,
                load_splits_fn=lambda m, out_dir=None: {
                    "cal32": cal_rows,
                    "hold24": hold_rows,
                    "all_dev56": cal_rows + hold_rows,
                    "manifest_sha256": "1111" * 16,
                },
                assert_sterile_fn=lambda rows, strict_reject_g2=True: None,
                build_models_fn=lambda **kw: {"lpips_spatial_fn": _fast_lpips_spatial_fn, "checkpoints": {}},
                run_arms_fn=lambda row, models, **kw: (arm_calls.append(row["triplet_id"]), _make_synthetic_sample_out(row))[1],
                build_retry48_fn=lambda dr, h24, out_csv, **kw: {
                    "manifest_path": str(out_csv),
                    "manifest_sha256": _write_retry48_csv(Path(out_csv), r48_rows),
                    "n_rows": 48,
                    "n_unique_clips": 48,
                    "pilot_alpha_count": 300,
                    "n_with_pilot_alpha": 40,
                    "per_series_counts": {},
                    "core_flow_summary": {},
                    "rows": r48_rows,
                },
                oracle_mod=real_oracle_mod,
                metrics_mod=v3_metrics,
            )

            self.assertTrue(summary["smoke_test"])
            self.assertEqual(summary["decision"]["verdict"], "SMOKE_TEST_NO_DECISION")
            self.assertEqual(len(arm_calls), 3)
            for k in ("per_clip_elapsed_sec", "mean_clip_sec", "total_elapsed_sec", "peak_cuda_vram_mib", "est_full_56_min"):
                self.assertIn(k, summary["telemetry"])

    def test_b2_m3_m4_retry48_locked_two_phase_and_validations(self) -> None:
        """B2 2-phase retry48 + M3 plan_digest/code_sha256 check + M4 reject --limit-cal > 0 + no 2nd RETRY."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo"
            base_out = root / "07_EVAL_RESULTS" / "wf26_initial"
            retry_out = root / "07_EVAL_RESULTS" / "wf26_retry48"
            r48_rows = _make_fake_rows("retry48", v4_orch.DEV_HOLD_SERIES, per_series=16)
            r48_csv = base_out / "retry48_locked_manifest.csv"
            r48_sha = _write_retry48_csv(r48_csv, r48_rows)

            current_code_sha = v4_orch._code_files_sha256()
            frozen_summary_path = base_out / "precheck_v4_summary.json"
            frozen_payload = {
                "plan_digest_locked": v4_orch.PLAN_DIGEST_LOCKED,
                "code_sha256": current_code_sha,
                "decision": {"verdict": "RETRY_48_ONCE"},
                "retry48_lock": {
                    "manifest_path": str(r48_csv),
                    "manifest_sha256": r48_sha,
                    "n_unique_clips": 48,
                    "core_flow_summary": {
                        "retry48_by_series_median": {"NARUTO_GROUP": 35.0, "SOLO_LEVELING": 45.0, "WIND_BREAKER": 55.0},
                        "hold24_by_series_median": {"NARUTO_GROUP": 28.0, "SOLO_LEVELING": 38.0, "WIND_BREAKER": 48.0},
                        "retry48_diag_median": 45.0,
                        "hold24_diag_median": 38.0,
                    },
                },
                "cal32_selection": {
                    "valid": True,
                    "invalid_reasons": [],
                    "frozen_c4_variant": "C4a",
                    "c4_is_fallback": False,
                    "c4_selection_reason": "best",
                    "frozen_branch_b": "s05",
                    "frozen_c3_key": "C3_s05_b17",
                    "c3_is_fallback": False,
                    "c3_selection_reason": "best",
                },
            }
            v4_orch._atomic_write_json(frozen_summary_path, frozen_payload)

            # M4: --limit-cal > 0 MUST be rejected in retry48 mode
            with self.assertRaises(ValueError):
                v4_orch.run_precheck_v4(
                    data_root=root,
                    out_dir=retry_out,
                    device="cpu",
                    dry_run_mock=True,
                    limit_cal=1,
                    run_retry48_locked=r48_csv,
                    frozen_cal32_summary=frozen_summary_path,
                )

            # M3: mismatch plan_digest_locked MUST be rejected
            bad_digest_path = base_out / "bad_digest.json"
            bad_digest = dict(frozen_payload, plan_digest_locked="0000" * 16)
            v4_orch._atomic_write_json(bad_digest_path, bad_digest)
            with self.assertRaises(ValueError):
                v4_orch.run_precheck_v4(
                    data_root=root,
                    out_dir=retry_out,
                    device="cpu",
                    dry_run_mock=True,
                    run_retry48_locked=r48_csv,
                    frozen_cal32_summary=bad_digest_path,
                    assert_sterile_fn=lambda rows, strict_reject_g2=True: None,
                    build_models_fn=lambda **kw: {"lpips_spatial_fn": _fast_lpips_spatial_fn, "checkpoints": {}},
                    phase1_d0_fn=lambda row, models, **kw: _make_synthetic_sample_out(row),
                    save_d0_artifact_fn=_mock_save_d0_artifact,
                    load_d0_artifact_fn=_mock_load_d0_artifact,
                    run_arms_from_d0_fn=lambda row, models, fd0, **kw: _make_synthetic_sample_out(row),
                    oracle_mod=real_oracle_mod,
                    metrics_mod=v3_metrics,
                )

            # M3: mismatch code_sha256 MUST be rejected
            bad_code_path = base_out / "bad_code.json"
            bad_code = dict(frozen_payload, code_sha256={"precheck_multiscale_v4.py": "ffff"})
            v4_orch._atomic_write_json(bad_code_path, bad_code)
            with self.assertRaises(ValueError):
                v4_orch.run_precheck_v4(
                    data_root=root,
                    out_dir=retry_out,
                    device="cpu",
                    dry_run_mock=True,
                    run_retry48_locked=r48_csv,
                    frozen_cal32_summary=bad_code_path,
                    assert_sterile_fn=lambda rows, strict_reject_g2=True: None,
                    build_models_fn=lambda **kw: {"lpips_spatial_fn": _fast_lpips_spatial_fn, "checkpoints": {}},
                    phase1_d0_fn=lambda row, models, **kw: _make_synthetic_sample_out(row),
                    save_d0_artifact_fn=_mock_save_d0_artifact,
                    load_d0_artifact_fn=_mock_load_d0_artifact,
                    run_arms_from_d0_fn=lambda row, models, fd0, **kw: _make_synthetic_sample_out(row),
                    oracle_mod=real_oracle_mod,
                    metrics_mod=v3_metrics,
                )

            # B2 2-Phase call order: retry48_d0_frozen.json MUST exist BEFORE run_arms_from_d0_fn is EVER called!
            phase2_saw_d0_frozen = {"checked": False, "existed": False}

            def _run_from_d0(row, models, frozen_d0, **kw):
                if not phase2_saw_d0_frozen["checked"]:
                    phase2_saw_d0_frozen["checked"] = True
                    phase2_saw_d0_frozen["existed"] = (retry_out / "retry48_d0_frozen.json").is_file()
                return _make_synthetic_sample_out(row)

            summary = v4_orch.run_precheck_v4(
                data_root=root,
                out_dir=retry_out,
                device="cpu",
                dry_run_mock=True,
                bootstrap_b=50,
                seed=42,
                run_retry48_locked=r48_csv,
                frozen_cal32_summary=frozen_summary_path,
                assert_sterile_fn=lambda rows, strict_reject_g2=True: None,
                build_models_fn=lambda **kw: {"lpips_spatial_fn": _fast_lpips_spatial_fn, "checkpoints": {}},
                phase1_d0_fn=lambda row, models, **kw: _make_synthetic_sample_out(row),
                save_d0_artifact_fn=_mock_save_d0_artifact,
                load_d0_artifact_fn=_mock_load_d0_artifact,
                run_arms_from_d0_fn=_run_from_d0,
                oracle_mod=real_oracle_mod,
                metrics_mod=v3_metrics,
            )

            self.assertTrue(phase2_saw_d0_frozen["existed"], "retry48_d0_frozen.json MUST exist BEFORE Phase 2 starts.")
            self.assertIn(summary["decision"]["verdict"], v4_orch.RETRY48_ALLOWED_VERDICTS)
            report_md = (retry_out / "precheck_v4_report.md").read_text(encoding="utf-8")
            self.assertIn("Perbandingan `core_flow` Median (`retry48` vs `hold24`)", report_md)
            self.assertIn("Recovery per `motion_bucket`", report_md)

            # Hard prohibition: if oracle ever illegally emitted RETRY_48_ONCE in retry48 mode -> RuntimeError
            retry_out_illegal = root / "07_EVAL_RESULTS" / "wf26_retry48_illegal"
            with self.assertRaises(RuntimeError):
                v4_orch.run_precheck_v4(
                    data_root=root,
                    out_dir=retry_out_illegal,
                    device="cpu",
                    dry_run_mock=True,
                    bootstrap_b=50,
                    seed=42,
                    run_retry48_locked=r48_csv,
                    frozen_cal32_summary=frozen_summary_path,
                    assert_sterile_fn=lambda rows, strict_reject_g2=True: None,
                    build_models_fn=lambda **kw: {"lpips_spatial_fn": _fast_lpips_spatial_fn, "checkpoints": {}},
                    phase1_d0_fn=lambda row, models, **kw: _make_synthetic_sample_out(row),
                    save_d0_artifact_fn=_mock_save_d0_artifact,
                    load_d0_artifact_fn=_mock_load_d0_artifact,
                    run_arms_from_d0_fn=lambda row, models, fd0, **kw: _make_synthetic_sample_out(row),
                    oracle_mod=_StubOracleForcedVerdict("RETRY_48_ONCE"),
                    metrics_mod=v3_metrics,
                )

    def test_retry48_resume_d0_immutability_and_phase2_sha_binding(self) -> None:
        """Regression for Codex wave#437 Blocker:
        (a) Missing or tampered .npz while retry48_d0_frozen.json exists -> ValueError & frozen JSON untouched.
        (b) retry48_d0_frozen.json deleted + .npz regenerated (with NaN) vs stale Phase 2 cache -> ValueError.
        (c) Intact retry48 --resume -> 48/48 cache hits, 0 Phase 1/2 recomputes, frozen JSON untouched.
        """
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo"
            base_out = root / "07_EVAL_RESULTS" / "wf26_initial_r48"
            retry_out = root / "07_EVAL_RESULTS" / "wf26_retry48_resume"
            r48_rows = _make_fake_rows("retry48", v4_orch.DEV_HOLD_SERIES, per_series=16)
            r48_csv = base_out / "retry48_locked_manifest.csv"
            r48_sha = _write_retry48_csv(r48_csv, r48_rows)

            current_code_sha = v4_orch._code_files_sha256()
            frozen_summary_path = base_out / "precheck_v4_summary.json"
            frozen_payload = {
                "plan_digest_locked": v4_orch.PLAN_DIGEST_LOCKED,
                "code_sha256": current_code_sha,
                "decision": {"verdict": "RETRY_48_ONCE"},
                "retry48_lock": {
                    "manifest_path": str(r48_csv),
                    "manifest_sha256": r48_sha,
                    "n_unique_clips": 48,
                    "core_flow_summary": {
                        "retry48_by_series_median": {"NARUTO_GROUP": 35.0, "SOLO_LEVELING": 45.0, "WIND_BREAKER": 55.0},
                        "hold24_by_series_median": {"NARUTO_GROUP": 28.0, "SOLO_LEVELING": 38.0, "WIND_BREAKER": 48.0},
                        "retry48_diag_median": 45.0,
                        "hold24_diag_median": 38.0,
                    },
                },
                "cal32_selection": {
                    "valid": True,
                    "invalid_reasons": [],
                    "frozen_c4_variant": "C4a",
                    "c4_is_fallback": False,
                    "c4_selection_reason": "best",
                    "frozen_branch_b": "s05",
                    "frozen_c3_key": "C3_s05_b17",
                    "c3_is_fallback": False,
                    "c3_selection_reason": "best",
                },
            }
            v4_orch._atomic_write_json(frozen_summary_path, frozen_payload)

            counters = {"phase1": 0, "phase2": 0}
            inject_nan_first_clip = {"flag": False}

            def _p1(row, models, **kw):
                counters["phase1"] += 1
                out = _make_synthetic_sample_out(row)
                if inject_nan_first_clip["flag"] and row["triplet_id"] == r48_rows[0]["triplet_id"]:
                    w0_bad = out["s10"]["w0"].copy()
                    w0_bad[0, 0, 0] = np.nan
                    out["s10"]["w0"] = w0_bad
                    out["branches"]["s10"]["w0"] = w0_bad
                return out

            def _p2(row, models, fd0, **kw):
                counters["phase2"] += 1
                return _make_synthetic_sample_out(row)

            common_kw = dict(
                data_root=root,
                out_dir=retry_out,
                device="cpu",
                dry_run_mock=True,
                bootstrap_b=50,
                seed=42,
                resume=True,
                run_retry48_locked=r48_csv,
                frozen_cal32_summary=frozen_summary_path,
                assert_sterile_fn=lambda rows, strict_reject_g2=True: None,
                build_models_fn=lambda **kw: {"lpips_spatial_fn": _fast_lpips_spatial_fn, "checkpoints": {}},
                phase1_d0_fn=_p1,
                save_d0_artifact_fn=_mock_save_d0_artifact,
                load_d0_artifact_fn=_mock_load_d0_artifact,
                run_arms_from_d0_fn=_p2,
                oracle_mod=real_oracle_mod,
                metrics_mod=v3_metrics,
            )

            # Initial full run
            v4_orch.run_precheck_v4(**common_kw)
            self.assertEqual(counters["phase1"], 48)
            self.assertEqual(counters["phase2"], 48)

            d0_frozen_path = retry_out / "retry48_d0_frozen.json"
            frozen_bytes_orig = d0_frozen_path.read_bytes()

            # (c) Intact resume -> 48/48 cache hits, 0 recomputes, frozen JSON untouched
            s_resume = v4_orch.run_precheck_v4(**common_kw)
            self.assertEqual(counters["phase1"], 48)
            self.assertEqual(counters["phase2"], 48)
            self.assertEqual(s_resume["telemetry"]["n_cache_hits"], 48)
            self.assertEqual(s_resume["telemetry"]["n_cache_misses"], 0)
            self.assertEqual(d0_frozen_path.read_bytes(), frozen_bytes_orig)

            # Locate clip 0 .npz artifact
            first_tid = r48_rows[0]["triplet_id"]
            first_cid = r48_rows[0]["clip_id"]
            stem0 = v4_orch._safe_cache_stem(first_tid, first_cid, 0)
            npz0 = retry_out / "_resume_cache" / "retry48_d0" / f"{stem0}.npz"
            npz0_orig = npz0.read_bytes()

            # (a1) Tampered .npz while retry48_d0_frozen.json exists -> ValueError & frozen JSON untouched
            npz0.write_bytes(npz0_orig + b"\x00")
            with self.assertRaises(ValueError):
                v4_orch.run_precheck_v4(**common_kw)
            self.assertEqual(counters["phase1"], 48)
            self.assertEqual(d0_frozen_path.read_bytes(), frozen_bytes_orig)

            # (a2) Missing .npz while retry48_d0_frozen.json exists -> ValueError & frozen JSON untouched
            npz0.unlink()
            with self.assertRaises(ValueError):
                v4_orch.run_precheck_v4(**common_kw)
            self.assertEqual(counters["phase1"], 48)
            self.assertEqual(d0_frozen_path.read_bytes(), frozen_bytes_orig)

            # (b) Delete retry48_d0_frozen.json + regenerate .npz (with NaN) while stale Phase 2 cache exists -> ValueError!
            d0_frozen_path.unlink()
            inject_nan_first_clip["flag"] = True
            with self.assertRaises(ValueError):
                v4_orch.run_precheck_v4(**common_kw)
            self.assertEqual(counters["phase1"], 49)  # regenerated clip 0 only
            self.assertEqual(counters["phase2"], 48)  # failed closed before reusing stale cache!


if __name__ == "__main__":
    unittest.main()
