"""CPU-only synthetic & mock E2E unit tests for WF #37 Paket C (#521):
scripts/anime_v3/wf37_metrics.py and scripts/eval_wf37_raft_rife_jjk.py.

Zero GPU, zero real checkpoint/video inference, zero AST asserts.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _make_clean_scene(h: int = 96, w: int = 96) -> np.ndarray:
    """Create a clean anime-like frame with sharp horizontal dark line at row h//2 and smooth background."""
    img = np.full((h, w, 3), 0.85, dtype=np.float32)
    img[:, : w // 2, 0] = 0.78
    img[h // 2, :, :] = 0.10
    return img


def _mock_lpips_spatial(pred_hw3: np.ndarray, gt_hw3: np.ndarray) -> np.ndarray:
    return (np.mean(np.abs(pred_hw3 - gt_hw3), axis=2) * 1.5).astype(np.float32)


class TestWF37PaketCEval(unittest.TestCase):
    def test_01_static_invariants_lazy_torch_and_zero_ast_assert(self) -> None:
        metrics_p = REPO_ROOT / "scripts" / "anime_v3" / "wf37_metrics.py"
        eval_p = REPO_ROOT / "scripts" / "eval_wf37_raft_rife_jjk.py"
        for p in (metrics_p, eval_p):
            self.assertTrue(p.is_file(), f"Missing {p}")
            tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
            n_assert = sum(1 for n in ast.walk(tree) if isinstance(n, ast.Assert))
            self.assertEqual(n_assert, 0, f"AST assert forbidden in {p}")

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                (
                    "import sys; "
                    "import scripts.anime_v3.wf37_metrics as wm; "
                    "import scripts.eval_wf37_raft_rife_jjk as we; "
                    "print('TORCH=' + str('torch' in sys.modules)); "
                    "print('LPIPS=' + str('lpips' in sys.modules))"
                ),
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("TORCH=False", proc.stdout)
        self.assertIn("LPIPS=False", proc.stdout)

        from scripts.eval_wf37_raft_rife_jjk import build_arg_parser

        parser = build_arg_parser()
        opt_strings = [opt for act in parser._actions for opt in act.option_strings]
        for forbidden in ("--skip-parity", "--bypass-parity", "--no-parity"):
            self.assertNotIn(forbidden, opt_strings)
        self.assertIn("--verify-sources-only", opt_strings)
        self.assertIsNone(parser.get_default("seed"))

    def test_02_allowlist_and_predecode_rejection(self) -> None:
        from scripts.anime_v3.wf37_metrics import ALLOWED_WF37_CLIPS, validate_allowed_clip_id
        from scripts.eval_wf37_raft_rife_jjk import run_wf37_eval_and_render, verify_wf37_sources

        self.assertEqual(ALLOWED_WF37_CLIPS, ("CLIP_2646", "CLIP_2834", "CLIP_2901"))
        for bad in ("CLIP_0001", "CLIP_9999", "DEV_001", "", "AKUDAMA"):
            with self.assertRaises(ValueError):
                validate_allowed_clip_id(bad)

        decode_calls = 0

        def _spy_decode(*_args: Any, **_kwargs: Any) -> Any:
            nonlocal decode_calls
            decode_calls += 1
            raise RuntimeError("Should not reach video decode on invalid clip allowlist")

        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                run_wf37_eval_and_render(
                    clips=["CLIP_2646", "CLIP_9999"],
                    out_dir=Path(td) / "out",
                    dry_run_mock=True,
                    decode_clip_fn=_spy_decode,
                )
        self.assertEqual(decode_calls, 0)

        # verify_wf37_sources fails closed on invalid clip or missing checkpoint without inference
        with self.assertRaises(ValueError):
            verify_wf37_sources(clips=["CLIP_2646", "FRESH_JJK_01"], dry_run_mock=True)

    def test_03_ring_boundaries_empty_ring_no_gt_lines_and_double_edge_local_regression(self) -> None:
        from scripts.anime_v3.wf37_metrics import (
            WF37_DOUBLE_EDGE_CONFIG,
            compute_double_edge_map,
            compute_selector_distance_bands_np,
            evaluate_gt_triplet_metrics,
            evaluate_wf37_screening,
        )

        # Exact boundary test at d=8 and d=32 (1D row geometry, selector pixel at y=20, x=20)
        sel = np.zeros((70, 50), dtype=bool)
        sel[20, 20] = True
        bands = compute_selector_distance_bands_np(sel)
        self.assertFalse(bands["selector_empty"])
        self.assertAlmostEqual(float(bands["dist_px"][20, 20]), 0.0)
        # Straight vertical offset d = 8 -> inside 0<d<=8, outside 8<d<=32
        self.assertTrue(bool(bands["ring_0_8"][28, 20]))
        self.assertFalse(bool(bands["ring_8_32"][28, 20]))
        # Straight offset d = 9 -> inside 8<d<=32
        self.assertFalse(bool(bands["ring_0_8"][29, 20]))
        self.assertTrue(bool(bands["ring_8_32"][29, 20]))
        # Straight offset d = 32 -> inside 8<d<=32, outside >32
        self.assertTrue(bool(bands["ring_8_32"][52, 20]))
        self.assertFalse(bool(bands["ring_gt32"][52, 20]))
        # Straight offset d = 33 -> inside >32
        self.assertFalse(bool(bands["ring_8_32"][53, 20]))
        self.assertTrue(bool(bands["ring_gt32"][53, 20]))
        # Belt 16-24 and feather 12-16
        self.assertTrue(bool(bands["feather_12_16"][34, 20]))  # d=14 -> 12 < d < 16
        self.assertFalse(bool(bands["belt_16_24"][34, 20]))
        self.assertTrue(bool(bands["belt_16_24"][36, 20]))     # d=16 -> 16 <= d <= 24
        self.assertTrue(bool(bands["belt_16_24"][44, 20]))     # d=24

        # Empty selector -> all finite rings empty (denom=0), never reported as passing 0
        empty_sel = np.zeros((32, 32), dtype=bool)
        eb = compute_selector_distance_bands_np(empty_sel)
        self.assertTrue(eb["selector_empty"])
        self.assertEqual(int(eb["ring_0_8"].sum()), 0)
        self.assertEqual(int(eb["ring_8_32"].sum()), 0)
        self.assertEqual(int(eb["belt_16_24"].sum()), 0)
        self.assertEqual(int(eb["feather_12_16"].sum()), 0)

        # Double-edge detector locked config check
        self.assertGreater(WF37_DOUBLE_EDGE_CONFIG.edge_sobel_thresh, 0.0)
        self.assertGreaterEqual(WF37_DOUBLE_EDGE_CONFIG.min_dist_from_ref_px, 2.0)

        # Flat scene with NO GT lines anywhere inside clean 0<d<=8 ring -> LineF1=NA only, guard still passes
        flat_gt = np.full((96, 96, 3), 0.80, dtype=np.float32)
        flat_l0 = flat_gt.copy()
        flat_l0[12:18, 12:18, :] = 0.20  # small damaged patch inside larger selector so outer 0<d<=8 ring is clean
        flat_l3 = flat_l0.copy()
        flat_l3[12:18, 12:18, :] = flat_gt[12:18, 12:18, :]
        sel_corner = np.zeros((96, 96), dtype=bool)
        sel_corner[2:30, 2:30] = True
        m_no_line = evaluate_gt_triplet_metrics(
            flat_l0, flat_l3, flat_gt, sel_corner, _mock_lpips_spatial, cfg=WF37_DOUBLE_EDGE_CONFIG
        )
        r08 = m_no_line["guards"]["ring_0_8"]
        self.assertGreater(r08["clean_denom"], 0)
        self.assertTrue(r08["line_f1_na"])
        self.assertIsNone(r08["delta_line_f1"])
        self.assertTrue(r08["passed"])

        # Local ring 8<d<=32 regression (double-edge inserted only inside 8<d<=32) while total clean still <= 0.001
        gt = _make_clean_scene(128, 128)
        l0 = gt.copy()
        # Big damaged patch at bottom [96:124, :] covered by selector so ring 8<d<=32 is around y in [64..88]
        l0[96:124, 20:100, :] = 0.15
        l3 = l0.copy()
        l3[96:124, 20:100, :] = gt[96:124, 20:100, :]
        # Insert a spurious parallel ghost line 4px long in a tiny spot inside ring 8<d<=32 (y=72, x=40:80)
        # Keep overall delta LPIPS tiny so total clean passes (<= +0.001), but ring 8<d<=32 fails double-edge!
        l3[72:74, 56:72, :] = 0.10
        sel_big = np.zeros((128, 128), dtype=bool)
        sel_big[96:124, 20:100] = True

        de_l0 = compute_double_edge_map(l0, gt, cfg=WF37_DOUBLE_EDGE_CONFIG)
        de_l3 = compute_double_edge_map(l3, gt, cfg=WF37_DOUBLE_EDGE_CONFIG)
        sel_big_bands = compute_selector_distance_bands_np(sel_big)
        self.assertEqual(int((de_l0 & sel_big_bands["ring_8_32"]).sum()), 0)
        self.assertGreater(int((de_l3 & sel_big_bands["ring_8_32"]).sum()), 0)

        m_local_reg = evaluate_gt_triplet_metrics(
            l0, l3, gt, sel_big, _mock_lpips_spatial, cfg=WF37_DOUBLE_EDGE_CONFIG
        )
        # Total clean dClean may be small, check guard fails in ring_8_32!
        self.assertFalse(m_local_reg["guards"]["ring_8_32"]["passed"])
        self.assertGreater(m_local_reg["guards"]["ring_8_32"]["delta_double_edge_count"], 0)

        # Screening decision MUST be STOP on single ring violation
        clip_rep = {
            "clip_id": "CLIP_2646",
            "evaluable_gt_count": 1,
            "nonzero_damaged_strict_inj": True,
            "guards": m_local_reg["guards"],
            "damaged_strict": m_local_reg["damaged_strict"],
            "leakage": {"p99_gt16": 0.0, "denom_gt16": 100},
        }
        scr = evaluate_wf37_screening([clip_rep, clip_rep, clip_rep], parity_ok=True)
        self.assertEqual(scr["decision"], "STOP")

    def test_04_residual_proxy_p99_cumulative_clamp_identity_and_heatmap(self) -> None:
        from scripts.anime_v3.wf37_metrics import (
            WF37_HEATMAP_VMAX,
            WF37LeakageAccumulator,
            aggregate_pullback_records,
            aggregate_state_fracs,
            compute_clip_leakage_p99,
            compute_residual_motion_coverage,
            compute_selector_distance_bands_np,
            compute_state_fracs_from_map,
            evaluate_clamp_belts_metrics,
            render_fixed_scale_diff_heatmap_u8,
        )

        # Flow L0 with uniform camera pan (dx=30, dy=0) everywhere EXCEPT block [0:16, 0:16] moving +20 relative
        flow_l0 = np.zeros((1, 4, 64, 64), dtype=np.float32)
        flow_l0[:, 0, :, :] = 30.0
        flow_l0[:, 0, :16, :16] = 50.0  # residual |50 - 30| = 20 >= 16
        sel_half = np.zeros((64, 64), dtype=bool)
        sel_half[:8, :16] = True  # covers 50% of >=16px residual region
        res_cov = compute_residual_motion_coverage(flow_l0, sel_half, thresh_px=16.0)
        self.assertEqual(res_cov["denom"], 256)
        self.assertAlmostEqual(float(res_cov["coverage"]), 0.5, places=6)
        self.assertFalse(res_cov["low_coverage"])
        self.assertIn("zoom", res_cov["limitation_note"].lower())

        # Pure camera pan (zero residual >= 16px) -> denom=0, coverage=None ("NA")
        pan_only = np.zeros((1, 4, 64, 64), dtype=np.float32)
        pan_only[:, 0, :, :] = 40.0
        pan_cov = compute_residual_motion_coverage(pan_only, sel_half, thresh_px=16.0)
        self.assertEqual(pan_cov["denom"], 0)
        self.assertIsNone(pan_cov["coverage"])

        # Leakage p99 across rings and cumulative >16, >32, >64 + raw alert + max diff crop
        sel_pt = np.zeros((128, 128), dtype=bool)
        sel_pt[10:20, 10:20] = True
        bands = compute_selector_distance_bands_np(sel_pt)
        diff = np.zeros((128, 128), dtype=np.float32)
        diff[95:115, 95:115] = 0.08  # > 1/255 (~0.00392) and at d > 64!
        diff2 = np.zeros((128, 128), dtype=np.float32)
        diff2[12:18, 22:26] = 0.02  # inside 0-8 / 8-32 bands
        diff2[100:115, 100:115] = 0.05  # keeps >1% nonzero at d > 64 across 2 midpoints
        recs = [
            {"midpoint_idx": 3, "diff_max_ch_hw": diff, "bands": bands},
            {"midpoint_idx": 4, "diff_max_ch_hw": diff2, "bands": bands},
        ]
        leak = compute_clip_leakage_p99(recs)
        acc = WF37LeakageAccumulator()
        for r in recs:
            acc.update(r["midpoint_idx"], r["diff_max_ch_hw"], r["bands"])
        leak_stream = acc.finalize(clear=True)
        self.assertEqual(leak, leak_stream)
        # Raw fallback (bands without dist_px) produces exact same percentiles & crop
        bands_no_dist = {k: v for k, v in bands.items() if k != "dist_px"}
        acc_raw = WF37LeakageAccumulator()
        acc_raw.update(3, diff, bands_no_dist)
        acc_raw.update(4, diff2, bands_no_dist)
        self.assertEqual(leak, acc_raw.finalize(clear=True))
        self.assertIn("cum_gt16", leak["p99"])
        self.assertIn("cum_gt32", leak["p99"])
        self.assertIn("cum_gt64", leak["p99"])
        self.assertTrue(leak["raw_p99_gt16_alert"])
        self.assertIsNotNone(leak["max_diff_gt16_crop"])
        self.assertEqual(leak["max_diff_gt16_crop"]["midpoint_idx"], 3)

        # State fracs & pullback denom-weighted aggregation + NA when denom == 0
        st_map = np.array([[0, 1], [2, 3]], dtype=np.int64)
        st_whole = compute_state_fracs_from_map(st_map)
        self.assertEqual(st_whole["denom"], 4)
        self.assertAlmostEqual(st_whole["both_consistent"], 0.25)
        st_empty = compute_state_fracs_from_map(st_map, np.zeros((2, 2), dtype=bool))
        self.assertEqual(st_empty["denom"], 0)
        self.assertIsNone(st_empty["both_consistent"])
        self.assertEqual(aggregate_state_fracs([st_empty])["denom"], 0)
        self.assertIsNone(aggregate_state_fracs([st_empty])["only_a"])

        pb_empty = aggregate_pullback_records(
            [{"denom": 0, "pullback_proj_denom": 0, "shift_l2_mean_px": None, "pullback_proj_mean": None}]
        )
        self.assertEqual(pb_empty["denom"], 0)
        self.assertEqual(pb_empty["pullback_proj_denom"], 0)
        self.assertIsNone(pb_empty["shift_l2_mean_px"])
        self.assertIsNone(pb_empty["pullback_proj_mean"])
        pb_w = aggregate_pullback_records(
            [
                {
                    "denom": 10,
                    "pullback_proj_denom": 4,
                    "shift_l2_mean_px": 2.0,
                    "shift_max_dir_mean_px": 1.0,
                    "dist_init_to_l0_mean_px": 8.0,
                    "dist_final_to_l0_mean_px": 6.0,
                    "delta_dist_to_l0_mean_px": 2.0,
                    "pulled_toward_l0_frac": 1.0,
                    "pullback_proj_mean": 0.5,
                },
                {
                    "denom": 30,
                    "pullback_proj_denom": 0,
                    "shift_l2_mean_px": 6.0,
                    "shift_max_dir_mean_px": 5.0,
                    "dist_init_to_l0_mean_px": 12.0,
                    "dist_final_to_l0_mean_px": 12.0,
                    "delta_dist_to_l0_mean_px": 0.0,
                    "pulled_toward_l0_frac": 0.0,
                    "pullback_proj_mean": None,
                },
            ]
        )
        self.assertEqual(pb_w["denom"], 40)
        self.assertEqual(pb_w["pullback_proj_denom"], 4)
        self.assertAlmostEqual(pb_w["shift_l2_mean_px"], (10 * 2.0 + 30 * 6.0) / 40.0)
        self.assertAlmostEqual(pb_w["pullback_proj_mean"], 0.5)

        # Clamp belts (16-24px & feather 12-16px) & outside identity check
        gt = _make_clean_scene(96, 96)
        l0 = gt.copy()
        l3_raw = gt.copy()
        sel_c = np.zeros((96, 96), dtype=bool)
        sel_c[10:20, 10:20] = True
        l3_raw[50:60, 50:60, :] = 0.25  # leakage far outside (>16px)
        b_c = compute_selector_distance_bands_np(sel_c)
        # Perfect clamp zeroes outside d >= 16
        l3_clamp = np.where(b_c["dist_px"][..., None] >= 16.0, l0, l3_raw).astype(np.float32)
        belt_m = evaluate_clamp_belts_metrics(
            l0, l3_raw, l3_clamp, gt, sel_c, _mock_lpips_spatial
        )
        self.assertLessEqual(float(belt_m["clamp_outside_max_abs_diff"]), 1e-6)
        self.assertIn("belt_16_24", belt_m["variants"]["L3_clamp"])
        self.assertIn("feather_12_16", belt_m["variants"]["L3_clamp"])

        # Fixed-scale heatmap deterministic & monotonic
        hm0 = render_fixed_scale_diff_heatmap_u8(l0, l0, vmax=WF37_HEATMAP_VMAX)
        hm1 = render_fixed_scale_diff_heatmap_u8(l3_raw, l0, vmax=WF37_HEATMAP_VMAX)
        self.assertEqual(hm0.dtype, np.uint8)
        self.assertEqual(hm0.shape, (96, 96, 3))
        self.assertGreater(int(hm1[55, 55].sum()), int(hm0[55, 55].sum()))
        self.assertEqual(int(hm0.max()), int(hm0[0, 0].max()))

    def test_05_pre_render_parity_fail_hard_cut_blind_ab_and_mock_e2e_cli(self) -> None:
        from scripts.anime_v3.wf37_metrics import evaluate_wf37_screening
        from scripts.eval_wf37_raft_rife_jjk import main, run_wf37_eval_and_render

        # Screening decision branches: INCONCLUSIVE (<2 clips with nonzero damaged_strict inj)
        good_guard = {
            "total_clean": {"clean_denom": 500, "d_clean": 0.0, "delta_line_f1": 0.0, "delta_double_edge_count": 0, "line_f1_na": False, "passed": True},
            "ring_0_8": {"clean_denom": 100, "d_clean": 0.0, "delta_line_f1": 0.0, "delta_double_edge_count": 0, "line_f1_na": False, "passed": True},
            "ring_8_32": {"clean_denom": 200, "d_clean": 0.0, "delta_line_f1": 0.0, "delta_double_edge_count": 0, "line_f1_na": False, "passed": True},
        }
        r_one_inj = {
            "clip_id": "CLIP_2646",
            "evaluable_gt_count": 1,
            "nonzero_damaged_strict_inj": True,
            "guards": good_guard,
            "damaged_strict": {"denom": 50, "cov": 0.5, "low_coverage": False, "net_rec20": 0.2},
            "leakage": {"p99_gt16": 0.0, "denom_gt16": 100},
        }
        r_zero_inj = {**r_one_inj, "clip_id": "CLIP_2834", "nonzero_damaged_strict_inj": False}
        r_zero_inj2 = {**r_one_inj, "clip_id": "CLIP_2901", "nonzero_damaged_strict_inj": False}
        self.assertEqual(
            evaluate_wf37_screening([r_one_inj, r_zero_inj, r_zero_inj2], parity_ok=True)["decision"],
            "INCONCLUSIVE",
        )
        # With >=2 clips nonzero inj & passing guards -> AWAITING_WEIWEI_BLIND_REVIEW
        r_two_inj = {**r_one_inj, "clip_id": "CLIP_2834", "nonzero_damaged_strict_inj": True}
        self.assertEqual(
            evaluate_wf37_screening([r_one_inj, r_two_inj, r_zero_inj2], parity_ok=True)["decision"],
            "AWAITING_WEIWEI_BLIND_REVIEW",
        )

        # Synthetic clip decoder returning 6 native frames [64, 64, 3] with 2 GT rows & shared hard cut test
        def _mock_decode_clip(clip_id: str, **_kw: Any) -> Dict[str, Any]:
            frames: List[np.ndarray] = []
            for k in range(6):
                fr = _make_clean_scene(64, 64)
                # Move a vertical bar rightwards across k=0..5 except hard cut at boundary 3->4
                if k >= 4:
                    fr[:, :, :] = 0.20
                    fr[10:20, :, :] = 0.90
                else:
                    x_pos = 12 + k * 6
                    fr[8:24, x_pos : x_pos + 8, :] = 0.15
                frames.append(fr)
            gt_rows = [
                {"triplet_id": f"{clip_id}_t0", "clip_id": clip_id, "idx_A": 0, "idx_B": 1, "idx_C": 2},
            ]
            return {"clip_id": clip_id, "fps": 24.0, "frames_f32": frames, "gt_rows": gt_rows}

        # 1) Pre-render parity fail simulation -> aborts cleanly BEFORE any video/panel output!
        with tempfile.TemporaryDirectory() as td:
            out_fail = Path(td) / "parity_fail"
            with mock.patch(
                "scripts.anime_v3.wf37_rife.verify_zero_selector_parity",
                return_value={"passed": False, "status": "TECHNICAL_INVALID", "max_abs": 1e-3, "mean_abs": 1e-4, "tol": 1e-6},
            ):
                res_fail = run_wf37_eval_and_render(
                    clips=["CLIP_2646"],
                    out_dir=out_fail,
                    dry_run_mock=True,
                    decode_clip_fn=_mock_decode_clip,
                    lpips_spatial_fn=_mock_lpips_spatial,
                    raise_on_technical_invalid=False,
                )
            self.assertEqual(res_fail["status"], "TECHNICAL_INVALID")
            self.assertFalse((out_fail / "blind_ab").exists())

        # 2) Full synthetic CPU E2E via CLI (--dry-run-mock using patched synthetic clip decoder & real wf37_rife wrapper)
        with tempfile.TemporaryDirectory() as td:
            out_ok = Path(td) / "wf37_ok"
            with (
                mock.patch("scripts.eval_wf37_raft_rife_jjk._decode_real_clip_and_rows", side_effect=_mock_decode_clip),
                mock.patch(
                    "scripts.eval_wf37_raft_rife_jjk._make_mock_raft_flow_pair",
                    side_effect=lambda h, w: (
                        np.full((1, 2, h, w), 10.0, dtype=np.float32),
                        np.full((1, 2, h, w), -10.0, dtype=np.float32),
                    ),
                ),
            ):
                rc = main(
                    [
                        "--clips",
                        "CLIP_2646",
                        "CLIP_2834",
                        "CLIP_2901",
                        "--out-dir",
                        str(out_ok),
                        "--device",
                        "cpu",
                        "--dry-run-mock",
                        "--seed",
                        "42",
                    ]
                )
            self.assertEqual(rc, 0)
            sum_p = out_ok / "wf37_screening_summary.json"
            key_p = out_ok / "keys" / "blind_ab_key.json"
            self.assertTrue(sum_p.is_file())
            self.assertTrue(key_p.is_file())
            summary = json.loads(sum_p.read_text(encoding="utf-8"))
            key_data = json.loads(key_p.read_text(encoding="utf-8"))
            self.assertEqual(summary["parity_status"], "VALID")
            self.assertEqual(summary["dev_unseen_frames_decoded"], 0)
            self.assertIn("powershell_commands", summary)
            self.assertNotIn("seed", summary)
            self.assertEqual(key_data["seed"], 42)
            self.assertEqual(key_data["seed_source"], "explicit")
            self.assertEqual(set(key_data["clips"].keys()), {"CLIP_2646", "CLIP_2834", "CLIP_2901"})
            for cid in ("CLIP_2646", "CLIP_2834", "CLIP_2901"):
                par_rec = summary["parity_records"][cid]
                self.assertTrue(par_rec["passed"])
                self.assertTrue(par_rec["prod_path_parity"]["passed"])
                self.assertEqual(par_rec["prod_path_parity"]["selector_count"], 0)
                self.assertEqual(par_rec["prod_path_parity"]["diff_thresh_px"], 1e9)
                self.assertLessEqual(par_rec["prod_path_parity"]["max_abs"], 1e-6)

                clip_json = out_ok / f"clip_{cid}.json"
                self.assertTrue(clip_json.is_file())
                cdata = json.loads(clip_json.read_text(encoding="utf-8"))
                self.assertNotIn("seed", cdata)
                self.assertEqual(len(cdata["hard_cut_boundaries"]), 1)
                self.assertAlmostEqual(cdata["fps_1x"], 48.0, places=3)
                self.assertAlmostEqual(cdata["fps_025x"], 12.0, places=3)

                # Blocker #846: FB per-source, whole-frame & active-selector state_fracs, pullback L2/L3 + GT
                fb_s = cdata["fb_raft_summary"]
                self.assertIsNotNone(fb_s["mean_fb_valid_0_frac"])
                self.assertIsNotNone(fb_s["mean_fb_valid_1_frac"])
                self.assertGreater(fb_s["state_fracs_whole_frame"]["denom"], 0)
                self.assertAlmostEqual(
                    sum(fb_s["state_fracs_whole_frame"][k] for k in ("both_consistent", "only_a", "only_c", "hole_or_invalid")),
                    1.0,
                    places=5,
                )
                self.assertIn("state_fracs_selector_active", fb_s)
                self.assertIn("denom", fb_s["state_fracs_selector_active"])
                for arm_k in ("L2", "L3"):
                    self.assertIn("denom", cdata["pullback"][arm_k])
                    self.assertIn("pullback_proj_denom", cdata["pullback"][arm_k])
                    self.assertIn("pullback_proj_mean", cdata["pullback"][arm_k])
                    self.assertIn("denom", cdata["gt_pullback"][arm_k])
                    self.assertIn("pullback_proj_denom", cdata["gt_pullback"][arm_k])
                self.assertGreater(len(cdata["gt_triplets"]), 0)
                gt0 = cdata["gt_triplets"][0]
                self.assertIn("fb_raft_stats", gt0)
                self.assertIn("state_fracs_selector_active", gt0["fb_raft_stats"])
                self.assertIn("L2", gt0["pullback"])
                self.assertIn("L3", gt0["pullback"])

                # Separate diagnostic heatmap & clamp panels exist
                diag_imgs = list((out_ok / "diagnostics").glob(f"{cid}_*diag*.png"))
                self.assertGreater(len(diag_imgs), 0)
                # Blind 1x and 0.25x media exist
                ab_1x = list((out_ok / "blind_ab").glob(f"{cid}_ab_1x.*"))
                ab_025x = list((out_ok / "blind_ab").glob(f"{cid}_ab_025x.*"))
                self.assertEqual(len(ab_1x), 1)
                self.assertEqual(len(ab_025x), 1)

    def test_06_rev2_all_clip_parity_gate_before_render_no_partial_artifacts(self) -> None:
        import scripts.anime_v3.wf37_rife as rife_mod
        from scripts.eval_wf37_raft_rife_jjk import _build_synthetic_mock_clip, run_wf37_eval_and_render

        # Case 1: Clip 1 passes parity, Clip 2 fails verify_zero_selector_parity -> ZERO partial files for Clip 1!
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "clip2_fail"
            calls = {"n": 0}

            def _parity_clip2_fail(*_a: Any, **_k: Any) -> Dict[str, Any]:
                calls["n"] += 1
                if calls["n"] == 1:
                    return {"passed": True, "status": "VALID", "max_abs": 0.0, "mean_abs": 0.0, "tol": 1e-6}
                return {"passed": False, "status": "TECHNICAL_INVALID", "max_abs": 2e-3, "mean_abs": 1e-4, "tol": 1e-6}

            with mock.patch.object(rife_mod, "verify_zero_selector_parity", side_effect=_parity_clip2_fail):
                res = run_wf37_eval_and_render(
                    clips=["CLIP_2646", "CLIP_2834"],
                    out_dir=out_p,
                    dry_run_mock=True,
                    decode_clip_fn=_build_synthetic_mock_clip,
                    lpips_spatial_fn=_mock_lpips_spatial,
                    raise_on_technical_invalid=False,
                )
            self.assertEqual(res["status"], "TECHNICAL_INVALID")
            self.assertEqual(res["failed_clip_id"], "CLIP_2834")
            self.assertFalse((out_p / "blind_ab").exists())
            self.assertFalse((out_p / "diagnostics").exists())
            self.assertFalse((out_p / "keys").exists())
            self.assertFalse((out_p / "clip_CLIP_2646.json").exists())
            self.assertFalse((out_p / "clip_CLIP_2834.json").exists())
            self.assertTrue((out_p / "wf37_screening_summary.json").is_file())

        # Case 2: Clip 2 fails production-path run_wf37_pair parity while wrapper check passes -> ZERO partial files!
        real_run_pair = rife_mod.run_wf37_pair
        prod_calls: List[float] = []

        def _spy_corrupt_clip2(*args: Any, **kwargs: Any) -> Dict[str, Any]:
            res = real_run_pair(*args, **kwargs)
            fc = kwargs.get("flow_config")
            if fc is not None and getattr(fc, "diff_thresh_px", 6.0) >= 1e8:
                prod_calls.append(float(fc.diff_thresh_px))
                if len(prod_calls) == 2:
                    res["arms"]["L3"]["merged_raw"] = res["arms"]["L3"]["merged_raw"] + 0.05
            return res

        with tempfile.TemporaryDirectory() as td:
            out_p2 = Path(td) / "prod_clip2_fail"
            with mock.patch.object(rife_mod, "run_wf37_pair", side_effect=_spy_corrupt_clip2):
                with self.assertRaises(RuntimeError):
                    run_wf37_eval_and_render(
                        clips=["CLIP_2646", "CLIP_2834"],
                        out_dir=out_p2,
                        dry_run_mock=True,
                        decode_clip_fn=_build_synthetic_mock_clip,
                        lpips_spatial_fn=_mock_lpips_spatial,
                        raise_on_technical_invalid=True,
                    )
            self.assertEqual(len(prod_calls), 2)
            self.assertFalse((out_p2 / "blind_ab").exists())
            self.assertFalse((out_p2 / "keys").exists())
            self.assertFalse((out_p2 / "clip_CLIP_2646.json").exists())

    def test_07_rev2_direct_lpips_os_seed_and_zero_denom_na(self) -> None:
        import scripts.anime_v3.wf37_rife as wf37_rife_mod
        import scripts.diag_rife_anime_anatomy as diag_mod
        import scripts.eval_wf37_raft_rife_jjk as ev
        import scripts.precheck_v3.data_and_models as dam_mod

        # 1) Non-mock path loads _default_lpips_spatial_fn directly and NEVER calls build_precheck_models
        lpips_calls = {"n": 0}

        def _fake_lpips_loader(_dev: Any) -> Tuple[Any, List[Any]]:
            lpips_calls["n"] += 1
            return _mock_lpips_spatial, [object()]

        fake_src = {
            "dry_run_mock": False,
            "clips": ["CLIP_2646"],
            "frozen_code_sha256": {},
            "flownet_sha256": "fake_sha",
            "clip_sources": {"CLIP_2646": {"clip_id": "CLIP_2646", "video_relpath": "dummy_clip.mp4", "dry_run_mock": True}},
            "verified": True,
        }

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "direct_lpips_os_seed"
            with (
                mock.patch.object(ev, "verify_wf37_sources", return_value=fake_src),
                mock.patch.object(wf37_rife_mod, "load_frozen_rife_v426", return_value=(ev._MockIFNet(), "fake_sha")),
                mock.patch.object(ev, "_read_first_non_cut_pair_mp4", return_value=(_make_clean_scene(64, 64), _make_clean_scene(64, 64), 0)),
                mock.patch.object(ev, "_decode_real_clip_and_rows", return_value=ev._build_synthetic_mock_clip("CLIP_2646")),
                mock.patch("scripts.anime_v3.wf37_flow.load_raft_animerun_fp32", return_value=None),
                mock.patch.object(ev, "_make_mock_raft_flow_pair", side_effect=lambda h, w: (np.zeros((1, 2, h, w), dtype=np.float32), np.zeros((1, 2, h, w), dtype=np.float32))),
                mock.patch.object(diag_mod, "_default_lpips_spatial_fn", side_effect=_fake_lpips_loader),
                mock.patch.object(dam_mod, "build_precheck_models", side_effect=AssertionError("build_precheck_models dilarang dipanggil")),
                mock.patch.object(ev.os, "urandom", return_value=(123456789).to_bytes(8, "little")),
            ):
                # Force zero RAFT flow so selector_native is empty and denom == 0 -> null in JSON!
                import torch
                real_pair = wf37_rife_mod.run_wf37_pair

                def _zero_flow_pair(bb: Any, i0: Any, i1: Any, **kw: Any) -> Dict[str, Any]:
                    if "f_01_native" not in kw:
                        _, _, hh, ww = i0.shape
                        kw["f_01_native"] = torch.zeros((1, 2, hh, ww), dtype=torch.float32)
                        kw["f_10_native"] = torch.zeros((1, 2, hh, ww), dtype=torch.float32)
                        kw.pop("raft_model", None)
                    return real_pair(bb, i0, i1, **kw)

                with mock.patch.object(wf37_rife_mod, "run_wf37_pair", side_effect=_zero_flow_pair):
                    summ = ev.run_wf37_eval_and_render(
                        clips=["CLIP_2646"],
                        out_dir=out_dir,
                        device="cpu",
                        seed=None,
                        dry_run_mock=False,
                    )

            self.assertEqual(lpips_calls["n"], 1)
            self.assertNotIn("seed", summ)
            key_json = json.loads((out_dir / "keys" / "blind_ab_key.json").read_text(encoding="utf-8"))
            self.assertEqual(key_json["seed"], 123456789)
            self.assertEqual(key_json["seed_source"], "os_urandom")

            clip_json = json.loads((out_dir / "clip_CLIP_2646.json").read_text(encoding="utf-8"))
            self.assertEqual(clip_json["fb_raft_summary"]["state_fracs_selector_active"]["denom"], 0)
            self.assertIsNone(clip_json["fb_raft_summary"]["state_fracs_selector_active"]["both_consistent"])
            self.assertEqual(clip_json["pullback"]["L3"]["denom"], 0)
            self.assertEqual(clip_json["pullback"]["L3"]["pullback_proj_denom"], 0)
            self.assertIsNone(clip_json["pullback"]["L3"]["pullback_proj_mean"])
            self.assertEqual(clip_json["gt_pullback"]["L3"]["denom"], 0)
            self.assertIsNone(clip_json["gt_pullback"]["L3"]["shift_l2_mean_px"])

    def test_08_rev3_metrics_na_lowcov_finite_and_linef1_doc(self) -> None:
        from scripts.anime_v3.wf37_metrics import (
            WF37_LINE_F1_AGGREGATION,
            WF37LeakageAccumulator,
            aggregate_clip_gt_metrics,
            compute_selector_distance_bands_np,
            evaluate_gt_triplet_metrics,
            evaluate_region_clean_guard,
        )

        self.assertEqual(WF37_LINE_F1_AGGREGATION, "gt_line_px_weighted_mean")

        # 1) Empty optional clean guard regions MUST report passed=None (NA != pass)
        z = np.zeros((16, 16, 3), dtype=np.float32)
        lp = np.zeros((16, 16), dtype=np.float32)
        empty_mask = np.zeros((16, 16), dtype=bool)
        clean_all = np.ones((16, 16), dtype=bool)
        reg_opt = evaluate_region_clean_guard(
            z, z, z, lp, lp, empty_mask, clean_all, region_name="ring_gt32", require_measure=False
        )
        self.assertFalse(reg_opt["measured"])
        self.assertIsNone(reg_opt["passed"])

        # Same for clip-level optional ring_gt32 aggregation when clean_denom == 0
        gt = _make_clean_scene(32, 32)
        l0 = gt.copy()
        l3 = gt.copy()
        l0[12:18, 12:18, :] = 0.20  # damaged patch, empty selector -> ring_gt32 region clean_denom == 0 when clean_strict=False
        sel_all = np.ones((32, 32), dtype=bool)  # all pixels inside selector -> all outer rings empty!
        tm = evaluate_gt_triplet_metrics(l0, l3, gt, sel_all, _mock_lpips_spatial)
        self.assertIsNone(tm["guards"]["ring_gt32"]["passed"])
        agg_opt = aggregate_clip_gt_metrics([tm])
        self.assertFalse(agg_opt["guards"]["ring_gt32"]["measured"])
        self.assertIsNone(agg_opt["guards"]["ring_gt32"]["passed"])

        # 2) low_coverage consistency when denom > 0 and cov == 0.0 (selector disjoint from damaged_strict)
        sel_disjoint = np.zeros((32, 32), dtype=bool)
        sel_disjoint[0:4, 0:4] = True
        tm_zero_inj = evaluate_gt_triplet_metrics(l0, l0.copy(), gt, sel_disjoint, _mock_lpips_spatial)
        self.assertGreater(tm_zero_inj["damaged_strict"]["denom"], 0)
        self.assertEqual(tm_zero_inj["damaged_strict"]["inj_count"], 0)
        self.assertAlmostEqual(float(tm_zero_inj["damaged_strict"]["cov"]), 0.0)
        self.assertTrue(tm_zero_inj["damaged_strict"]["low_coverage"])
        agg_zero_inj = aggregate_clip_gt_metrics([tm_zero_inj])
        self.assertTrue(agg_zero_inj["damaged_strict"]["low_coverage"])

        # 3) WF37LeakageAccumulator.update fails closed on NaN/Inf in diff_max_ch_hw
        bands = compute_selector_distance_bands_np(sel_disjoint)
        for bad_val in (float("nan"), float("inf")):
            diff_bad = np.zeros((32, 32), dtype=np.float32)
            diff_bad[10, 10] = bad_val
            acc = WF37LeakageAccumulator()
            with self.assertRaisesRegex(ValueError, "non-finite"):
                acc.update(0, diff_bad, bands)

    def test_09_rev3_parity_ref_nonfinite_mock_contract_and_json_no_nan(self) -> None:
        import torch
        import scripts.anime_v3.wf37_rife as wf37_rife_mod
        from scripts.eval_wf37_raft_rife_jjk import (
            _MockIFNet,
            _atomic_write_json,
            _build_synthetic_mock_clip,
            _run_clip_prerender_parity,
            run_wf37_eval_and_render,
        )
        from scripts.anime_v3.wf37_flow import WF37FlowConfig

        # 1) _MockIFNet returns (flow_list, mask, merged) matching IFNet signature
        mock_bb = _MockIFNet()
        x_in = torch.zeros((1, 6, 128, 128), dtype=torch.float32)
        flow_list, mask_out, merged_list = mock_bb(x_in)
        self.assertIsInstance(flow_list, list)
        self.assertEqual(len(flow_list), 5)
        self.assertTrue(torch.is_tensor(mask_out))
        self.assertEqual(tuple(mask_out.shape), (1, 1, 128, 128))
        self.assertEqual(len(merged_list), 5)

        # 2) _atomic_write_json MUST reject NaN/Inf (allow_nan=False)
        with tempfile.TemporaryDirectory() as td:
            for bad in (float("nan"), float("inf")):
                with self.assertRaises(ValueError):
                    _atomic_write_json(Path(td) / "bad.json", {"x": bad})

        img0 = torch.full((1, 3, 64, 64), 0.5, dtype=torch.float32)
        img1 = torch.full((1, 3, 64, 64), 0.5, dtype=torch.float32)

        # 3) Second reference non-finite scenarios: (a) flow_list non-finite on constant image,
        # (b) mask non-finite, (c) merged[4] padding NaN before crop
        class _BadDirectRefBB:
            def __init__(self, mode: str) -> None:
                self._mode = mode
                self._real = _MockIFNet()
                self._calls = 0

            def encode(self, img: Any) -> Any:
                return self._real.encode(img)

            def block0(self, *args: Any, **kwargs: Any) -> Any:
                return self._real.block0(*args, **kwargs)

            def block1(self, *args: Any, **kwargs: Any) -> Any:
                return self._real.block1(*args, **kwargs)

            def block2(self, *args: Any, **kwargs: Any) -> Any:
                return self._real.block2(*args, **kwargs)

            def block3(self, *args: Any, **kwargs: Any) -> Any:
                return self._real.block3(*args, **kwargs)

            def block4(self, *args: Any, **kwargs: Any) -> Any:
                return self._real.block4(*args, **kwargs)

            def __call__(self, x: Any, timestep: float = 0.5, scale_list: Any = (16, 8, 4, 2, 1)) -> Tuple[Any, Any, Any]:
                self._calls += 1
                fl, mk, mg = self._real(x, timestep=timestep, scale_list=scale_list)
                # Calls 1 & 2 come from verify_zero_selector_parity (call 1) or second direct ref (call 2);
                # pass call 1 cleanly when testing the second reference call directly.
                if self._calls >= 2:
                    if self._mode == "flow":
                        fl[2] = fl[2].clone()
                        fl[2][0, 0, 0, 0] = float("nan")
                    elif self._mode == "mask":
                        mk = mk.clone()
                        mk[0, 0, 0, 0] = float("inf")
                    elif self._mode == "merged_pad":
                        mg[4] = mg[4].clone()
                        mg[4][0, 0, -1, -1] = float("nan")
                return fl, mk, mg

        for bad_mode in ("flow", "mask", "merged_pad"):
            res_bad = _run_clip_prerender_parity(
                _BadDirectRefBB(bad_mode),
                img0,
                img1,
                wf37_rife=wf37_rife_mod,
                wf37_flow_cfg_cls=WF37FlowConfig,
            )
            self.assertFalse(res_bad["passed"], msg=f"mode={bad_mode}")
            self.assertEqual(res_bad["status"], "TECHNICAL_INVALID", msg=f"mode={bad_mode}")
            self.assertIsNone(res_bad["max_abs"], msg=f"mode={bad_mode}")
            self.assertIsNone(res_bad["prod_path_parity"]["max_abs"], msg=f"mode={bad_mode}")
            json.dumps(res_bad, allow_nan=False)

        # Also fail on FIRST reference (unmocked verify_zero_selector_parity on constant image) AND
        # on prod_path run_wf37_pair non-finite ValueError
        class _BadFirstRefBB(_BadDirectRefBB):
            def __call__(self, x: Any, timestep: float = 0.5, scale_list: Any = (16, 8, 4, 2, 1)) -> Tuple[Any, Any, Any]:
                self._calls += 1
                fl, mk, mg = self._real(x, timestep=timestep, scale_list=scale_list)
                if self._calls == 1:
                    fl[1] = fl[1].clone()
                    fl[1][0, 0, 0, 0] = float("nan")
                return fl, mk, mg

        res_first_bad = _run_clip_prerender_parity(
            _BadFirstRefBB("flow"),
            img0,
            img1,
            wf37_rife=wf37_rife_mod,
            wf37_flow_cfg_cls=WF37FlowConfig,
        )
        self.assertFalse(res_first_bad["passed"])
        self.assertEqual(res_first_bad["status"], "TECHNICAL_INVALID")
        self.assertEqual(res_first_bad["reason"], "nonfinite_output")
        self.assertIsNone(res_first_bad["max_abs"])
        json.dumps(res_first_bad, allow_nan=False)

        with mock.patch.object(
            wf37_rife_mod,
            "run_wf37_pair",
            side_effect=ValueError("flow_final_pad mengandung nilai non-finite (NaN/Inf)."),
        ):
            res_prod_err = _run_clip_prerender_parity(
                _MockIFNet(),
                img0,
                img1,
                wf37_rife=wf37_rife_mod,
                wf37_flow_cfg_cls=WF37FlowConfig,
            )
            self.assertFalse(res_prod_err["passed"])
            self.assertEqual(res_prod_err["status"], "TECHNICAL_INVALID")
            self.assertEqual(res_prod_err["reason"], "nonfinite_output")
            self.assertIsNone(res_prod_err["max_abs"])
            self.assertFalse(res_prod_err["prod_path_parity"]["passed"])
            self.assertIsNone(res_prod_err["prod_path_parity"]["max_abs"])
            json.dumps(res_prod_err, allow_nan=False)

        # 4) First reference / wrapper ValueError non-finite writes valid TECHNICAL_INVALID JSON,
        # whereas non-finite-unrelated ValueError (e.g., shape error) MUST still propagate!
        with tempfile.TemporaryDirectory() as td:
            out_nf = Path(td) / "nf_parity"
            with mock.patch.object(
                wf37_rife_mod,
                "verify_zero_selector_parity",
                side_effect=ValueError("merged_pad mengandung nilai non-finite (NaN/Inf); ditolak fail-closed."),
            ):
                res_nf = run_wf37_eval_and_render(
                    clips=["CLIP_2646"],
                    out_dir=out_nf,
                    dry_run_mock=True,
                    decode_clip_fn=_build_synthetic_mock_clip,
                    lpips_spatial_fn=_mock_lpips_spatial,
                    raise_on_technical_invalid=False,
                )
            self.assertEqual(res_nf["status"], "TECHNICAL_INVALID")
            self.assertFalse((out_nf / "keys").exists())
            sum_txt = (out_nf / "wf37_screening_summary.json").read_text(encoding="utf-8")
            sum_loaded = json.loads(sum_txt)
            self.assertEqual(sum_loaded["status"], "TECHNICAL_INVALID")
            self.assertIsNone(sum_loaded["parity_records"]["CLIP_2646"]["max_abs"])

        with tempfile.TemporaryDirectory() as td:
            out_shape = Path(td) / "shape_err"
            with mock.patch.object(
                wf37_rife_mod,
                "verify_zero_selector_parity",
                side_effect=ValueError("Mismatch shape bug"),
            ):
                with self.assertRaisesRegex(ValueError, "Mismatch shape"):
                    run_wf37_eval_and_render(
                        clips=["CLIP_2646"],
                        out_dir=out_shape,
                        dry_run_mock=True,
                        decode_clip_fn=_build_synthetic_mock_clip,
                        lpips_spatial_fn=_mock_lpips_spatial,
                        raise_on_technical_invalid=False,
                    )

    def test_10_rev3_stale_out_dir_atomic_key_before_render_and_diag_split(self) -> None:
        from scripts.eval_wf37_raft_rife_jjk import _build_synthetic_mock_clip, run_wf37_eval_and_render

        # 1) wf37_sources_check.json IS allowed in --out-dir, whereas prior WF37 artifacts MUST fail closed
        with tempfile.TemporaryDirectory() as td:
            out_reuse = Path(td) / "reuse_with_src_check"
            src_res = run_wf37_eval_and_render(
                clips=["CLIP_2646"],
                out_dir=out_reuse,
                dry_run_mock=True,
                verify_sources_only=True,
            )
            self.assertEqual(src_res["status"], "SOURCES_VERIFIED")
            self.assertTrue((out_reuse / "wf37_sources_check.json").is_file())

            # Normal run succeeds cleanly into the same directory containing only wf37_sources_check.json
            ok_res = run_wf37_eval_and_render(
                clips=["CLIP_2646"],
                out_dir=out_reuse,
                dry_run_mock=True,
                decode_clip_fn=_build_synthetic_mock_clip,
                lpips_spatial_fn=_mock_lpips_spatial,
            )
            self.assertEqual(ok_res["parity_status"], "VALID")
            self.assertIn("line_f1_aggregation", ok_res)

            # Rerunning into the same populated --out-dir MUST fail closed without modifying prior keys!
            prior_key_txt = (out_reuse / "keys" / "blind_ab_key.json").read_text(encoding="utf-8")
            with self.assertRaises((FileExistsError, ValueError)):
                run_wf37_eval_and_render(
                    clips=["CLIP_2834"],
                    out_dir=out_reuse,
                    dry_run_mock=True,
                    decode_clip_fn=_build_synthetic_mock_clip,
                    lpips_spatial_fn=_mock_lpips_spatial,
                )
            self.assertEqual((out_reuse / "keys" / "blind_ab_key.json").read_text(encoding="utf-8"), prior_key_txt)

        # Also test stale detection individually for stale clip_*.json / wf37_screening_summary.json / blind_ab
        for stale_rel in ("clip_CLIP_2646.json", "wf37_screening_summary.json", "WF37_SCREENING_REPORT.md"):
            with tempfile.TemporaryDirectory() as td:
                out_st = Path(td) / "stale_file"
                out_st.mkdir(parents=True, exist_ok=True)
                (out_st / stale_rel).write_text("{}", encoding="utf-8")
                with self.assertRaises((FileExistsError, ValueError)):
                    run_wf37_eval_and_render(
                        clips=["CLIP_2646"],
                        out_dir=out_st,
                        dry_run_mock=True,
                        decode_clip_fn=_build_synthetic_mock_clip,
                        lpips_spatial_fn=_mock_lpips_spatial,
                    )

        # 2) Atomic blind_ab_key.json is saved BEFORE rendering Clip 1: if Clip 2 crashes mid-render,
        # Clip 1 videos exist AND keys/blind_ab_key.json already holds keys for BOTH Clip 1 and Clip 2!
        with tempfile.TemporaryDirectory() as td:
            out_crash = Path(td) / "crash_clip2"
            decode_counts = {"CLIP_2646": 0, "CLIP_2834": 0}

            def _crash_on_clip2_render(cid: str) -> Dict[str, Any]:
                decode_counts[cid] += 1
                # Phase 1 parity passes for both clips (call #1 per clip); crash on Phase 2 render of CLIP_2834!
                if cid == "CLIP_2834" and decode_counts[cid] >= 2:
                    raise RuntimeError("Simulasi crash disk/CUDA pada klip kedua")
                return _build_synthetic_mock_clip(cid)

            with self.assertRaisesRegex(RuntimeError, "klip kedua"):
                run_wf37_eval_and_render(
                    clips=["CLIP_2646", "CLIP_2834"],
                    out_dir=out_crash,
                    dry_run_mock=True,
                    decode_clip_fn=_crash_on_clip2_render,
                    lpips_spatial_fn=_mock_lpips_spatial,
                )
            key_p = out_crash / "keys" / "blind_ab_key.json"
            self.assertTrue(key_p.is_file(), "Kunci blind harus sudah tersimpan sebelum render klip 1")
            key_obj = json.loads(key_p.read_text(encoding="utf-8"))
            self.assertEqual(set(key_obj["clips"].keys()), {"CLIP_2646", "CLIP_2834"})
            self.assertTrue((out_crash / "clip_CLIP_2646.json").is_file())

        # Model load failure AFTER parity MUST NOT write blind_ab_key.json
        import scripts.eval_wf37_raft_rife_jjk as ev
        import scripts.anime_v3.wf37_rife as wf37_rife_mod
        with tempfile.TemporaryDirectory() as td:
            out_ml = Path(td) / "model_load_fail"
            fake_src = {
                "dry_run_mock": False,
                "clips": ["CLIP_2646"],
                "frozen_code_sha256": {},
                "flownet_sha256": "fake_sha",
                "clip_sources": {"CLIP_2646": {"clip_id": "CLIP_2646", "video_relpath": "dummy.mp4", "dry_run_mock": True}},
                "verified": True,
            }
            with (
                mock.patch.object(ev, "verify_wf37_sources", return_value=fake_src),
                mock.patch.object(wf37_rife_mod, "load_frozen_rife_v426", return_value=(ev._MockIFNet(), "fake_sha")),
                mock.patch.object(ev, "_read_first_non_cut_pair_mp4", return_value=(_make_clean_scene(64, 64), _make_clean_scene(64, 64), 0)),
                mock.patch("scripts.anime_v3.wf37_flow.load_raft_animerun_fp32", side_effect=RuntimeError("OOM RAFT")),
            ):
                with self.assertRaisesRegex(RuntimeError, "OOM RAFT"):
                    ev.run_wf37_eval_and_render(clips=["CLIP_2646"], out_dir=out_ml, device="cpu", dry_run_mock=False)
            self.assertFalse((out_ml / "keys").exists())

        # 3) Fallback representative midpoint diagnostic panel (when all GT triplets are cut/held)
        # MUST be separated into diagnostics_after_review/, NEVER inside diagnostics/!
        with tempfile.TemporaryDirectory() as td:
            out_diag = Path(td) / "diag_split"

            def _clip_no_gt_triplets(cid: str) -> Dict[str, Any]:
                d = _build_synthetic_mock_clip(cid)
                d["gt_rows"] = []  # triggers fallback rep_mid_for_diag panel
                return d

            res_diag = run_wf37_eval_and_render(
                clips=["CLIP_2646"],
                out_dir=out_diag,
                dry_run_mock=True,
                decode_clip_fn=_clip_no_gt_triplets,
                lpips_spatial_fn=_mock_lpips_spatial,
            )
            self.assertEqual(res_diag["parity_status"], "VALID")
            self.assertFalse((out_diag / "diagnostics").exists(), "Panel cadangan dilarang masuk diagnostics/")
            after_dir = out_diag / "diagnostics_after_review"
            self.assertTrue(after_dir.is_dir())
            self.assertGreater(len(list(after_dir.glob("CLIP_2646_*diag*.png"))), 0)
            cjson = json.loads((out_diag / "clip_CLIP_2646.json").read_text(encoding="utf-8"))
            self.assertEqual(cjson["diagnostic_panels"], [])
            self.assertGreater(len(cjson["diagnostic_panels_after_review"]), 0)


if __name__ == "__main__":
    unittest.main()
