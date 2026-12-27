"""CPU unit & contract tests for WF #33 Paket D (`scripts/eval_wf32_sterile.py`)."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _make_line_rgb(h: int = 64, w: int = 64, *, half_widths: Dict[int, int] | None = None, drop_cols: tuple[int, ...] = ()) -> np.ndarray:
    """Create a white canvas with a horizontal dark anime line around y=32."""
    img = np.full((h, w, 3), 0.92, dtype=np.float32)
    for x in range(w):
        if x in drop_cols:
            continue
        r = 0 if half_widths is None else int(half_widths.get(x, 0))
        y0 = max(0, 32 - r)
        y1 = min(h, 32 + r + 1)
        img[y0:y1, x, :] = 0.08
    return img


def _make_rows(series: str, n: int, prefix: str) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for i in range(n):
        rows.append(
            {
                "triplet_id": f"{prefix}_t{i:03d}",
                "clip_id": f"{series}_ep01_clip_{i:02d}",
                "Series_Group_ID": series,
                "Series_ID": series,
                "Episode_ID": "ep01",
                "x0": "8",
                "y0": "8",
                "crop_size": "32",
            }
        )
    return rows


class TestEvalWF32Sterile(unittest.TestCase):
    def test_01_static_invariants_lazy_torch_no_assert_relative_root(self) -> None:
        script_path = REPO_ROOT / "scripts" / "eval_wf32_sterile.py"
        self.assertTrue(script_path.is_file(), f"Missing {script_path}")

        src = script_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(script_path))
        compile(tree, str(script_path), "exec")
        asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        self.assertEqual(asserts, [], f"Production assert found in eval_wf32_sterile.py: {asserts}")
        self.assertNotIn(r"<PROJECT_ROOT>", src)

        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONDONTWRITEBYTECODE": "1"}
        proc = subprocess.run(
            [sys.executable, "-B", "-c", "import sys, scripts.eval_wf32_sterile as e; print('torch' in sys.modules, e.REPO_ROOT)"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        parts = proc.stdout.strip().split(" ", 1)
        self.assertEqual(parts[0], "False", "eval_wf32_sterile must not import torch at import time")
        self.assertEqual(Path(parts[1]).resolve(), REPO_ROOT.resolve())

    def test_02_contract_c_d_sha256_and_schema_version(self) -> None:
        import scripts.eval_wf32_sterile as ev

        script_path = REPO_ROOT / "scripts" / "eval_wf32_sterile.py"
        expected_sha = hashlib.sha256(script_path.read_bytes()).hexdigest().lower()
        self.assertEqual(ev.EVALUATOR_SCHEMA_VERSION, "wf33_sterile_eval_v1")
        self.assertEqual(ev.get_evaluator_sha256(), expected_sha)
        self.assertEqual(ev.EVALUATOR_SHA256, expected_sha)

    def test_03_fail_closed_dev_unseen_id_and_real_counter(self) -> None:
        import scripts.eval_wf32_sterile as ev

        guard = ev.SterileEvalGuard(
            forbidden_triplet_ids={"dev_unseen_t001"},
            forbidden_clip_ids={"AKUDAMA_CLIP_01"},
        )
        self.assertEqual(guard.dev_unseen_frames_decoded, 0)
        self.assertFalse(guard.dev_unseen_evaluated)

        # Safe seen row leaves counter at 0
        guard.assert_row_allowed(
            {"triplet_id": "jjk_t001", "clip_id": "JJK_CLIP_01", "Series_Group_ID": "JUJUTSU_KAISEN"},
            context="unit_safe",
        )
        self.assertEqual(guard.dev_unseen_frames_decoded, 0)

        # Touching dev_unseen ID increments real counter & fails closed immediately
        with self.assertRaises(RuntimeError):
            guard.assert_row_allowed(
                {"triplet_id": "dev_unseen_t001", "clip_id": "JJK_CLIP_01", "Series_Group_ID": "JUJUTSU_KAISEN"},
                context="unit_breach",
            )
        self.assertEqual(guard.dev_unseen_frames_decoded, 1)
        self.assertTrue(guard.dev_unseen_evaluated)

        # Touching forbidden series also fails closed
        guard2 = ev.SterileEvalGuard()
        with self.assertRaises(RuntimeError):
            guard2.assert_row_allowed(
                {"triplet_id": "ak_t001", "clip_id": "AK_01", "Series_Group_ID": "AKUDAMA_DRIVE"},
                context="unit_series_breach",
            )
        self.assertEqual(guard2.dev_unseen_frames_decoded, 1)

    def test_04_fail_closed_max_sanity_diff(self) -> None:
        import scripts.eval_wf32_sterile as ev

        ev.enforce_max_sanity_diff({"base": 0.0, "cand": 1e-6})
        with self.assertRaises(RuntimeError):
            ev.enforce_max_sanity_diff({"base": 0.0, "cand": 2e-5})
        with self.assertRaises(RuntimeError):
            ev.enforce_max_sanity_diff({"base": float("nan"), "cand": 0.0})

    def test_05_strict_pregate_checkpoint_validation(self) -> None:
        import torch
        import scripts.eval_wf32_sterile as ev

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            dummy_tensor = {"backbone.block2.0.weight": torch.zeros(1)}

            # 1. Missing/empty ema_state_dict rejected under --strict-pregate
            p_no_ema = tdp / "no_ema.pt"
            torch.save(
                {
                    "state_dict": dummy_tensor,
                    "ema_state_dict": {},
                    "metadata": {"mode": "g2_train_sterile", "step": 1528, "signature": {"total_steps": 1528}},
                },
                p_no_ema,
            )
            with self.assertRaises((ValueError, RuntimeError)):
                ev.validate_eval_checkpoint(p_no_ema, strict_pregate=True)

            # 2. Missing mode rejected under --strict-pregate
            p_no_mode = tdp / "no_mode.pt"
            torch.save(
                {
                    "ema_state_dict": dummy_tensor,
                    "metadata": {"step": 1528, "signature": {"total_steps": 1528}},
                },
                p_no_mode,
            )
            with self.assertRaises((ValueError, RuntimeError)):
                ev.validate_eval_checkpoint(p_no_mode, strict_pregate=True)

            # 3. Missing total_steps rejected under --strict-pregate
            p_no_ts = tdp / "no_ts.pt"
            torch.save(
                {
                    "ema_state_dict": dummy_tensor,
                    "metadata": {"mode": "g2_train_sterile", "step": 1528, "signature": {}},
                },
                p_no_ts,
            )
            with self.assertRaises((ValueError, RuntimeError)):
                ev.validate_eval_checkpoint(p_no_ts, strict_pregate=True)

            # 4. Valid checkpoint accepted
            p_ok = tdp / "ok.pt"
            torch.save(
                {
                    "ema_state_dict": dummy_tensor,
                    "metadata": {"mode": "g2_train_sterile", "step": 1528, "signature": {"total_steps": 1528}},
                },
                p_ok,
            )
            info = ev.validate_eval_checkpoint(p_ok, strict_pregate=True)
            self.assertEqual(info["step"], 1528)
            self.assertEqual(info["total_steps"], 1528)
            self.assertEqual(info["mode"], "g2_train_sterile")

    def test_06_line_thickness_std_delta_via_distance_transform(self) -> None:
        import scripts.eval_wf32_sterile as ev

        gt = _make_line_rgb(64, 64, half_widths={x: 0 for x in range(64)})
        # Identical prediction must yield 0.0
        self.assertAlmostEqual(ev.compute_line_thickness_std_delta(gt, gt), 0.0, places=6)

        # Variable thickness (thin gaps + bloated middle) must yield positive std delta vs uniform GT
        hw_var = {x: (2 if 20 <= x <= 40 else 0) for x in range(64)}
        pred_var = _make_line_rgb(64, 64, half_widths=hw_var, drop_cols=(5, 6, 7, 50, 51, 52))
        delta = ev.compute_line_thickness_std_delta(pred_var, gt)
        self.assertGreater(delta, 0.05)

    def test_07_eval_series_filter_and_h2_gate_diagnostics(self) -> None:
        import scripts.eval_wf32_sterile as ev

        # Verify series filter counts: JJK rand64=32, ctrl=6
        train_rows = _make_rows("DEMON_SLAYER", 40, "ds") + _make_rows("JUJUTSU_KAISEN", 40, "jjk")
        g1_rows = train_rows[:4] + train_rows[40:44]
        rand64 = ev.select_rand64_train_rows(train_rows, g1_rows, seed=42, per_series=32)
        ctrl_rows = _make_rows("DEMON_SLAYER", 8, "cds") + _make_rows("JUJUTSU_KAISEN", 6, "cjjk")

        f_rand, f_ctrl, counts = ev.filter_rows_by_series(
            rand64, ctrl_rows, eval_series_filter="JUJUTSU_KAISEN"
        )
        self.assertEqual(len(f_rand), 32)
        self.assertEqual(len(f_ctrl), 6)
        self.assertEqual(counts["jjk_rand64_eval_count"], 32)
        self.assertEqual(counts["ctrl_seen_eval_count"], 6)

        with self.assertRaises(ValueError):
            ev.filter_rows_by_series(rand64, ctrl_rows, eval_series_filter="AKUDAMA_DRIVE")

        # Verify H2 gate diagnostic calculation
        h, w = 32, 32
        damaged = np.zeros((h, w), dtype=bool)
        damaged[4:12, 4:12] = True
        clean_mask = ~damaged
        gt_line = np.zeros((h, w), dtype=bool)
        gt_line[20, 4:28] = True
        gate_prob = np.full((h, w), 0.1, dtype=np.float32)
        gate_prob[damaged] = 0.85
        gate_prob[gt_line & clean_mask] = 0.05
        gate_half = np.full((h // 2, w // 2), 0.15, dtype=np.float32)
        gate_half[10, 2:14] = 0.08

        diag = ev.compute_gate_diagnostics_summary(
            [
                {
                    "damaged": damaged,
                    "clean_mask": clean_mask,
                    "clean_line_mask": gt_line & clean_mask,
                    "gate_prob": gate_prob,
                    "gate_prob_half": gate_half,
                }
            ]
        )
        self.assertGreater(diag["gate_auroc_dmg_vs_cln_line"], 0.99)
        self.assertGreater(diag["gate_auroc_dmg_vs_clean"], 0.99)
        self.assertAlmostEqual(diag["gate_mean_dmg"], 0.85, places=4)
        self.assertAlmostEqual(diag["gate_mean_cln_line_full"], 0.05, places=4)
        self.assertAlmostEqual(diag["gate_mean_cln_line_half"], 0.08, places=4)

    def test_08_cd_payload_schema_and_determinism_flags(self) -> None:
        import scripts.eval_wf32_sterile as ev
        from scripts.train_ifnet_anime_v3 import evaluate_wf32_pregate_metrics

        with tempfile.TemporaryDirectory() as td:
            ckpt_p = Path(td) / "ema_1528.pt"
            ckpt_p.write_bytes(b"dummy-ckpt-bytes")

            def _mk_split_res(n_trips: int) -> Dict[str, Any]:
                return {
                    "subset": "dummy",
                    "n_triplets": n_trips,
                    "max_sanity_diff": {"base": 0.0, "winner": 1e-6},
                    "variants": {
                        "winner_flow_only": {
                            "recovery_all_damaged": 0.025,
                            "delta_lpips_clean": 0.0002,
                            "delta_lpips_clean_inside": 0.0002,
                            "delta_lpips_clean_outside": 0.0001,
                            "delta_psnr_db": 0.05,
                            "net_flow_miss_recovery": 0.01,
                            "line_f1": {
                                "all": {"delta_f1_clip_clustered": {"mean": -0.002, "ci95_lo": -0.005, "ci95_hi": 0.001}},
                                "clean": {"delta_f1_clip_clustered": {"mean": -0.010, "ci95_lo": -0.020, "ci95_hi": 0.000}},
                                "damaged": {"delta_f1_clip_clustered": {"mean": 0.010, "ci95_lo": 0.002, "ci95_hi": 0.018}},
                            },
                        },
                        "winner_mask_only": {
                            "recovery_all_damaged": 0.015,
                            "delta_lpips_clean": 0.0001,
                            "delta_lpips_clean_inside": 0.0001,
                            "delta_lpips_clean_outside": 0.0001,
                            "delta_psnr_db": 0.02,
                            "net_flow_miss_recovery": 0.005,
                            "line_f1": {
                                "all": {"delta_f1_clip_clustered": {"mean": -0.001, "ci95_lo": -0.004, "ci95_hi": 0.002}},
                                "clean": {"delta_f1_clip_clustered": {"mean": -0.005, "ci95_lo": -0.012, "ci95_hi": 0.002}},
                                "damaged": {"delta_f1_clip_clustered": {"mean": 0.004, "ci95_lo": -0.001, "ci95_hi": 0.009}},
                            },
                        },
                        "winner_full": {
                            "recovery_all_damaged": 0.050,
                            "full_rec_all_ci95_lo": 0.022,
                            "delta_lpips_clean": 0.0003,
                            "delta_lpips_clean_inside": 0.0003,
                            "delta_lpips_clean_outside": 0.0002,
                            "delta_psnr_db": 0.12,
                            "net_flow_miss_recovery": 0.02,
                            "line_thickness_std_delta": 0.012,
                            "gate_diagnostics": {
                                "gate_auroc_dmg_vs_cln_line": 0.91,
                                "gate_auroc_dmg_vs_clean": 0.89,
                                "gate_mean_dmg": 0.72,
                                "gate_mean_cln_line_half": 0.11,
                                "gate_mean_cln_line_full": 0.08,
                            },
                            "line_f1": {
                                "all": {"delta_f1_clip_clustered": {"mean": -0.001, "ci95_lo": -0.004, "ci95_hi": 0.002}},
                                "clean": {"delta_f1_clip_clustered": {"mean": -0.008, "ci95_lo": -0.015, "ci95_hi": -0.001}},
                                "damaged": {"delta_f1_clip_clustered": {"mean": 0.015, "ci95_lo": 0.005, "ci95_hi": 0.025}},
                            },
                        },
                    },
                    "clean_flow_drift_fullres": {"winner": {"clean_px": {"mean_px": 0.1}, "clean_lines": {"mean_px": 0.05}}},
                }

            guard = ev.SterileEvalGuard()
            payload = ev.extract_pregate_payload(
                "winner",
                ckpt_p,
                _mk_split_res(32),
                _mk_split_res(6),
                guard=guard,
                eval_series_filter="JUJUTSU_KAISEN",
                ctrl_seen_eval_count=6,
                jjk_rand64_eval_count=32,
                cudnn_deterministic=True,
                allow_tf32=False,
            )

            req_top = (
                "schema_version",
                "evaluator_sha256",
                "dev_unseen_frames_decoded",
                "dev_unseen_evaluated",
                "max_sanity_diff",
                "ctrl_seen_eval_count",
                "jjk_rand64_eval_count",
                "cudnn_deterministic",
                "allow_tf32",
                "train_rand64",
                "ctrl_seen_14",
                "diagnostics",
            )
            for k in req_top:
                self.assertIn(k, payload, f"Missing top key {k}")
            self.assertEqual(payload["schema_version"], "wf33_sterile_eval_v1")
            self.assertEqual(payload["evaluator_sha256"], ev.get_evaluator_sha256())
            self.assertEqual(payload["dev_unseen_frames_decoded"], 0)
            self.assertFalse(payload["dev_unseen_evaluated"])
            self.assertTrue(payload["cudnn_deterministic"])
            self.assertFalse(payload["allow_tf32"])
            self.assertLessEqual(payload["max_sanity_diff"], 1e-5)

            req_split = (
                "flow_only_rec_all",
                "mask_only_rec_all",
                "full_rec_all",
                "full_rec_all_ci95_lo",
                "flow_only_dclean",
                "full_dclean",
                "dclean_outside",
                "flow_only_clean_line_f1_ci95_lo",
                "all_delta_line_f1",
                "all_delta_line_f1_ci95_hi",
                "gate_auroc_dmg_vs_cln_line",
                "gate_auroc_dmg_vs_clean",
                "gate_mean_dmg",
                "gate_mean_cln_line_half",
                "gate_mean_cln_line_full",
                "line_thickness_std_delta",
            )
            for sk in ("train_rand64", "ctrl_seen_14"):
                for k in req_split:
                    self.assertIn(k, payload[sk], f"Missing {sk}.{k}")

            gchk = evaluate_wf32_pregate_metrics(payload)
            self.assertTrue(gchk["passed"])

    def test_09_e2e_eval_models_2x2_h2_aux_and_fail_closed(self) -> None:
        import torch
        import torch.nn as nn
        import scripts.eval_wf32_sterile as ev

        class _MockBaseModel(nn.Module):
            def forward(self, x: torch.Tensor, timestep: float = 0.5, orig_hw=None, return_aux: bool = False):
                b, _, h, w = x.shape
                img0, img1 = x[:, :3], x[:, 3:6]
                mask = torch.full((b, 1, h, w), 0.5, dtype=x.dtype, device=x.device)
                pred = torch.clamp(img0 * mask + img1 * (1.0 - mask), 0.0, 1.0)
                flow = torch.zeros((b, 4, h, w), dtype=x.dtype, device=x.device)
                aux = {
                    "pred": pred,
                    "warped_img0": img0,
                    "warped_img1": img1,
                    "mask": mask,
                    "flow_list": [flow, flow],
                }
                return [flow, flow], mask, [None, None, None, None, pred], aux

        class _MockH2Model(nn.Module):
            def __init__(self, *, break_sanity: bool = False) -> None:
                super().__init__()
                self.break_sanity = break_sanity

            def forward(self, x: torch.Tensor, timestep: float = 0.5, orig_hw=None, return_aux: bool = False):
                b, _, h, w = x.shape
                img0, img1 = x[:, :3], x[:, 3:6]
                mask = torch.full((b, 1, h, w), 0.8, dtype=x.dtype, device=x.device)
                pred = torch.clamp(img0 * mask + img1 * (1.0 - mask), 0.0, 1.0)
                if self.break_sanity:
                    pred = torch.clamp(pred + 0.05, 0.0, 1.0)
                oh, ow = orig_hw if orig_hw is not None else (h, w)
                gate_prob = torch.full((b, 1, h, w), 0.05, dtype=x.dtype, device=x.device)
                gate_prob[:, :, : oh // 2, : ow // 2] = 0.90
                gate_logits_half = torch.full((b, 1, max(1, h // 2), max(1, w // 2)), -2.0, dtype=x.dtype, device=x.device)
                gate_logits_half[:, :, : max(1, oh // 4), : max(1, ow // 4)] = 2.0
                flow = torch.ones((b, 4, h, w), dtype=x.dtype, device=x.device)
                aux = {
                    "pred": pred,
                    "w0_final": img0,
                    "w1_final": img1,
                    "mask_final": mask,
                    "flow_final": flow,
                    "flow_list": [flow, flow],
                    "gate_prob": gate_prob,
                    "gate_logits_half": gate_logits_half,
                }
                return [flow, flow], mask, [None, None, None, None, pred], aux

        h, w = 64, 64
        gt = _make_line_rgb(h, w, half_widths={x: 0 for x in range(w)})
        a_rgb = gt.copy()
        a_rgb[:24, :24, :] = 0.2
        c_rgb = gt.copy()
        c_rgb[:24, :24, :] = 0.3
        a_u8 = (a_rgb * 255.0).clip(0, 255).astype(np.uint8)
        b_u8 = (gt * 255.0).clip(0, 255).astype(np.uint8)
        c_u8 = (c_rgb * 255.0).clip(0, 255).astype(np.uint8)

        rows = _make_rows("JUJUTSU_KAISEN", 2, "jjk")
        allowed_ids = {r["triplet_id"] for r in rows}
        decode_calls: List[str] = []

        def _fake_decode(tid: str, _cache: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            decode_calls.append(tid)
            return a_u8, b_u8, c_u8

        guard = ev.SterileEvalGuard(forbidden_triplet_ids={"dev_unseen_forbidden_01"})
        res, _ = ev.eval_models_2x2_and_drift(
            "train_rand64",
            rows,
            allowed_ids,
            {},
            _MockBaseModel().eval(),
            {"h2": _MockH2Model(break_sanity=False).eval()},
            None,
            None,
            "cpu",
            guard=guard,
            decode_fn=_fake_decode,
        )
        self.assertEqual(guard.dev_unseen_frames_decoded, 0)
        self.assertEqual(guard.allowed_frames_decoded, 2)
        h2_full = res["variants"]["h2_full"]
        self.assertIn("full_rec_all_ci95_lo", h2_full)
        self.assertIn("line_thickness_std_delta", h2_full)
        self.assertGreater(h2_full["gate_diagnostics"]["gate_auroc_dmg_vs_clean"], 0.8)

        # Broken sanity model must fail closed immediately
        with self.assertRaises(RuntimeError):
            ev.eval_models_2x2_and_drift(
                "train_rand64",
                rows,
                allowed_ids,
                {},
                _MockBaseModel().eval(),
                {"broken": _MockH2Model(break_sanity=True).eval()},
                None,
                None,
                "cpu",
                guard=ev.SterileEvalGuard(),
                decode_fn=_fake_decode,
            )

        # dev_unseen row inside rows must fail BEFORE calling _fake_decode
        decode_calls.clear()
        breach_rows = [
            {
                "triplet_id": "dev_unseen_forbidden_01",
                "clip_id": "AK_01",
                "Series_Group_ID": "JUJUTSU_KAISEN",
                "x0": "8",
                "y0": "8",
                "crop_size": "32",
            }
        ]
        guard_breach = ev.SterileEvalGuard(forbidden_triplet_ids={"dev_unseen_forbidden_01"})
        with self.assertRaises(RuntimeError):
            ev.eval_models_2x2_and_drift(
                "train_rand64",
                breach_rows,
                {"dev_unseen_forbidden_01"},
                {},
                _MockBaseModel().eval(),
                {"h2": _MockH2Model().eval()},
                None,
                None,
                "cpu",
                guard=guard_breach,
                decode_fn=_fake_decode,
            )
        self.assertEqual(decode_calls, [])
        self.assertEqual(guard_breach.dev_unseen_frames_decoded, 1)

    def test_10_c_d_handshake_with_train_ifnet_anime_v3_pregate_proof(self) -> None:
        import torch
        import scripts.eval_wf32_sterile as ev
        from scripts.train_ifnet_anime_v3 import build_wf32_pregate_proof, verify_wf32_pregate_proof

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            ckpt_p = tdp / "ema_1528.pt"
            torch.save(
                {
                    "schema_version": "ifnet_anime_v3_v1",
                    "arch": "IFNetAnimeV3",
                    "ema_state_dict": {"backbone.block2.0.weight": torch.zeros(1)},
                    "metadata": {
                        "mode": "g2_train_sterile",
                        "step": 1528,
                        "signature": {"total_steps": 1528},
                    },
                },
                ckpt_p,
            )

            def _mk_res() -> Dict[str, Any]:
                return {
                    "subset": "s",
                    "n_triplets": 6,
                    "max_sanity_diff": {"base": 0.0, "h2": 1e-6},
                    "variants": {
                        "h2_flow_only": {
                            "recovery_all_damaged": 0.020,
                            "delta_lpips_clean": 0.0002,
                            "delta_lpips_clean_inside": 0.0002,
                            "delta_lpips_clean_outside": 0.0002,
                            "delta_psnr_db": 0.05,
                            "net_flow_miss_recovery": 0.01,
                            "line_f1": {
                                "all": {"delta_f1_clip_clustered": {"mean": -0.002, "ci95_lo": -0.005, "ci95_hi": 0.001}},
                                "clean": {"delta_f1_clip_clustered": {"mean": -0.010, "ci95_lo": -0.020, "ci95_hi": 0.000}},
                                "damaged": {"delta_f1_clip_clustered": {"mean": 0.010, "ci95_lo": 0.002, "ci95_hi": 0.018}},
                            },
                        },
                        "h2_mask_only": {
                            "recovery_all_damaged": 0.012,
                            "delta_lpips_clean": 0.0001,
                            "delta_lpips_clean_inside": 0.0001,
                            "delta_lpips_clean_outside": 0.0001,
                            "delta_psnr_db": 0.02,
                            "net_flow_miss_recovery": 0.005,
                            "line_f1": {
                                "all": {"delta_f1_clip_clustered": {"mean": -0.001, "ci95_lo": -0.004, "ci95_hi": 0.002}},
                                "clean": {"delta_f1_clip_clustered": {"mean": -0.005, "ci95_lo": -0.010, "ci95_hi": 0.000}},
                                "damaged": {"delta_f1_clip_clustered": {"mean": 0.003, "ci95_lo": -0.001, "ci95_hi": 0.008}},
                            },
                        },
                        "h2_full": {
                            "recovery_all_damaged": 0.045,
                            "full_rec_all_ci95_lo": 0.020,
                            "delta_lpips_clean": 0.0003,
                            "delta_lpips_clean_inside": 0.0003,
                            "delta_lpips_clean_outside": 0.0002,
                            "delta_psnr_db": 0.10,
                            "net_flow_miss_recovery": 0.02,
                            "line_thickness_std_delta": 0.01,
                            "gate_diagnostics": {
                                "gate_auroc_dmg_vs_cln_line": 0.90,
                                "gate_auroc_dmg_vs_clean": 0.88,
                                "gate_mean_dmg": 0.70,
                                "gate_mean_cln_line_half": 0.10,
                                "gate_mean_cln_line_full": 0.07,
                            },
                            "line_f1": {
                                "all": {"delta_f1_clip_clustered": {"mean": -0.001, "ci95_lo": -0.004, "ci95_hi": 0.002}},
                                "clean": {"delta_f1_clip_clustered": {"mean": -0.008, "ci95_lo": -0.015, "ci95_hi": -0.001}},
                                "damaged": {"delta_f1_clip_clustered": {"mean": 0.015, "ci95_lo": 0.005, "ci95_hi": 0.025}},
                            },
                        },
                    },
                    "clean_flow_drift_fullres": {"h2": {}},
                }

            payload = ev.extract_pregate_payload(
                "h2",
                ckpt_p,
                _mk_res(),
                _mk_res(),
                guard=ev.SterileEvalGuard(),
                eval_series_filter="",
                ctrl_seen_eval_count=14,
                jjk_rand64_eval_count=32,
                cudnn_deterministic=True,
                allow_tf32=False,
            )
            eval_json = tdp / "eval_wf33.json"
            eval_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

            proof_json = tdp / "proof_wf33.json"
            proof = build_wf32_pregate_proof(eval_json, ckpt_p, proof_json)
            self.assertEqual(proof["schema_version"], "wf33_pregate_proof_v1")
            self.assertEqual(proof["evaluator_schema_version"], "wf33_sterile_eval_v1")
            self.assertEqual(proof["evaluator_sha256"], ev.get_evaluator_sha256())

            verified = verify_wf32_pregate_proof(proof_json, ckpt_p)
            self.assertTrue(verified["passed"])
            self.assertEqual(verified["evaluator_sha256"], ev.get_evaluator_sha256())

            # Partial eval_series_filter or tampered evaluator_sha256 must fail closed in C
            partial_payload = dict(payload)
            partial_payload["eval_series_filter"] = "JUJUTSU_KAISEN"
            partial_eval = tdp / "partial_eval.json"
            partial_eval.write_text(json.dumps(partial_payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                build_wf32_pregate_proof(partial_eval, ckpt_p, tdp / "partial_proof.json")

            # Tampered evaluator_sha256 must fail closed
            bad_payload = dict(payload)
            bad_payload["evaluator_sha256"] = "0" * 64
            bad_eval = tdp / "bad_eval.json"
            bad_eval.write_text(json.dumps(bad_payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                build_wf32_pregate_proof(bad_eval, ckpt_p, tdp / "bad_proof.json")

    def test_11_strict_pregate_rejects_nonempty_eval_series_filter(self) -> None:
        import scripts.eval_wf32_sterile as ev

        with self.assertRaises(ValueError):
            ev.validate_strict_pregate_cli_args(strict_pregate=True, eval_series_filter="JUJUTSU_KAISEN")
        with self.assertRaises(ValueError):
            ev.validate_strict_pregate_cli_args(strict_pregate=True, eval_series_filter=" , ")

        # Empty/whitespace filter passes strict pregate; non-strict allows filter
        ev.validate_strict_pregate_cli_args(strict_pregate=True, eval_series_filter="")
        ev.validate_strict_pregate_cli_args(strict_pregate=True, eval_series_filter="   ")
        ev.validate_strict_pregate_cli_args(strict_pregate=False, eval_series_filter="JUJUTSU_KAISEN")

        # CLI main() must fail-closed before touching splits or CUDA
        with self.assertRaises(ValueError):
            ev.main(
                [
                    "--mode",
                    "eval_4ep_pregate",
                    "--strict-pregate",
                    "--eval-series-filter",
                    "JUJUTSU_KAISEN",
                    "--ckpt",
                    "dummy.pt",
                    "--out-json",
                    "out.json",
                ]
            )

    def test_12_extract_pregate_payload_jjk_fallback_and_guard_docstring(self) -> None:
        import torch
        import torch.nn as nn
        import scripts.eval_wf32_sterile as ev

        doc = (ev.SterileEvalGuard.__doc__ or "").lower()
        self.assertIn("before", doc)
        self.assertIn("decod", doc)

        class _SimpleBase(nn.Module):
            def forward(self, x: torch.Tensor, timestep: float = 0.5, orig_hw=None, return_aux: bool = False):
                b, _, h, w = x.shape
                img0, img1 = x[:, :3], x[:, 3:6]
                mask = torch.full((b, 1, h, w), 0.5, dtype=x.dtype, device=x.device)
                pred = torch.clamp(img0 * mask + img1 * (1.0 - mask), 0.0, 1.0)
                flow = torch.zeros((b, 4, h, w), dtype=x.dtype, device=x.device)
                return [flow, flow], mask, [None, None, None, None, pred], {
                    "pred": pred,
                    "warped_img0": img0,
                    "warped_img1": img1,
                    "mask": mask,
                    "flow_list": [flow, flow],
                }

        class _SimpleH2(nn.Module):
            def forward(self, x: torch.Tensor, timestep: float = 0.5, orig_hw=None, return_aux: bool = False):
                b, _, h, w = x.shape
                img0, img1 = x[:, :3], x[:, 3:6]
                mask = torch.full((b, 1, h, w), 0.75, dtype=x.dtype, device=x.device)
                pred = torch.clamp(img0 * mask + img1 * (1.0 - mask), 0.0, 1.0)
                flow = torch.zeros((b, 4, h, w), dtype=x.dtype, device=x.device)
                return [flow, flow], mask, [None, None, None, None, pred], {
                    "pred": pred,
                    "w0_final": img0,
                    "w1_final": img1,
                    "mask_final": mask,
                    "flow_final": flow,
                    "flow_list": [flow, flow],
                    "gate_prob": torch.full((b, 1, h, w), 0.1, dtype=x.dtype, device=x.device),
                    "gate_logits_half": torch.zeros((b, 1, max(1, h // 2), max(1, w // 2)), dtype=x.dtype, device=x.device),
                }

        gt = _make_line_rgb(64, 64, half_widths={x: 0 for x in range(64)})
        u8 = (gt * 255.0).clip(0, 255).astype(np.uint8)
        mixed_rows = _make_rows("JUJUTSU_KAISEN", 2, "jjk") + _make_rows("DEMON_SLAYER", 2, "ds")
        ctrl_rows = _make_rows("DEMON_SLAYER", 1, "ctrl")
        allowed = {r["triplet_id"] for r in mixed_rows + ctrl_rows}

        r64_res, _ = ev.eval_models_2x2_and_drift(
            "train_rand64",
            mixed_rows,
            allowed,
            {},
            _SimpleBase().eval(),
            {"winner": _SimpleH2().eval()},
            lambda a, b: np.full((64, 64), 0.05, dtype=np.float32),
            None,
            "cpu",
            guard=ev.SterileEvalGuard(),
            decode_fn=lambda _tid, _c: (u8, u8, u8),
        )
        self.assertEqual(r64_res["n_triplets"], 4)
        self.assertEqual(r64_res.get("jjk_count"), 2)

        ctrl_res, _ = ev.eval_models_2x2_and_drift(
            "ctrl_seen_14",
            ctrl_rows,
            allowed,
            {},
            _SimpleBase().eval(),
            {"winner": _SimpleH2().eval()},
            lambda a, b: np.full((64, 64), 0.05, dtype=np.float32),
            None,
            "cpu",
            guard=ev.SterileEvalGuard(),
            decode_fn=lambda _tid, _c: (u8, u8, u8),
        )

        with tempfile.TemporaryDirectory() as td:
            ckpt_p = Path(td) / "winner.pt"
            ckpt_p.write_bytes(b"mock")

            # Fallback with jjk_count in rand64_res must report 2 (never mixed n_triplets=4)
            pl = ev.extract_pregate_payload("winner", ckpt_p, r64_res, ctrl_res, jjk_rand64_eval_count=None)
            self.assertEqual(pl["eval_series_filter"], "")
            self.assertEqual(pl["jjk_rand64_eval_count"], 2)

            # Fallback when jjk_count is absent on mixed/unfiltered dict must NOT assume n_triplets
            r64_no_jjk = dict(r64_res)
            r64_no_jjk.pop("jjk_count", None)
            r64_no_jjk["n_triplets"] = 64
            pl_unknown = ev.extract_pregate_payload("winner", ckpt_p, r64_no_jjk, ctrl_res, jjk_rand64_eval_count=None)
            self.assertEqual(pl_unknown["jjk_rand64_eval_count"], 0)

    def test_13_eval_4ep_pregate_battle6_cli_and_render(self) -> None:
        import torch
        import torch.nn as nn
        import scripts.eval_wf32_sterile as ev

        class _BaseM(nn.Module):
            def forward(self, x: torch.Tensor, timestep: float = 0.5, orig_hw=None, return_aux: bool = False):
                b, _, h, w = x.shape
                img0, img1 = x[:, :3], x[:, 3:6]
                mask = torch.full((b, 1, h, w), 0.5, dtype=x.dtype, device=x.device)
                pred = torch.clamp(img0 * mask + img1 * (1.0 - mask), 0.0, 1.0)
                flow = torch.zeros((b, 4, h, w), dtype=x.dtype, device=x.device)
                return [flow, flow], mask, [None, None, None, None, pred], {
                    "pred": pred,
                    "warped_img0": img0,
                    "warped_img1": img1,
                    "mask": mask,
                    "flow_list": [flow, flow],
                }

        class _WinM(nn.Module):
            def forward(self, x: torch.Tensor, timestep: float = 0.5, orig_hw=None, return_aux: bool = False):
                b, _, h, w = x.shape
                img0, img1 = x[:, :3], x[:, 3:6]
                mask = torch.full((b, 1, h, w), 0.7, dtype=x.dtype, device=x.device)
                pred = torch.clamp(img0 * mask + img1 * (1.0 - mask), 0.0, 1.0)
                oh, ow = orig_hw if orig_hw is not None else (h, w)
                gp = torch.full((b, 1, h, w), 0.05, dtype=x.dtype, device=x.device)
                gp[:, :, : oh // 2, : ow // 2] = 0.9
                glh = torch.full((b, 1, max(1, h // 2), max(1, w // 2)), -2.0, dtype=x.dtype, device=x.device)
                glh[:, :, : max(1, oh // 4), : max(1, ow // 4)] = 2.0
                flow = torch.zeros((b, 4, h, w), dtype=x.dtype, device=x.device)
                return [flow, flow], mask, [None, None, None, None, pred], {
                    "pred": pred,
                    "w0_final": img0,
                    "w1_final": img1,
                    "mask_final": mask,
                    "flow_final": flow,
                    "flow_list": [flow, flow],
                    "gate_prob": gp,
                    "gate_logits_half": glh,
                }

        gt = _make_line_rgb(64, 64, half_widths={x: 0 for x in range(64)})
        u8 = (gt * 255.0).clip(0, 255).astype(np.uint8)
        train_rows = _make_rows("JUJUTSU_KAISEN", 2, "jjk") + _make_rows("DEMON_SLAYER", 2, "ds")
        ctrl_rows = _make_rows("DEMON_SLAYER", 1, "ctrl")
        g1_rows = train_rows[:1]

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            ckpt_p = tdp / "winner.pt"
            ckpt_p.write_bytes(b"ckpt")
            bb_p = tdp / "backbone.pkl"
            bb_p.write_bytes(b"bb")
            out_json = tdp / "eval_4ep.json"
            render_dir = tdp / "panels_4ep"
            battle_json = tdp / "battle6.json"
            battle_json.write_text(
                json.dumps(
                    {
                        "selected_6": [
                            {"subset": "train_rand64", "triplet_id": train_rows[0]["triplet_id"]},
                            {"subset": "ctrl_seen_14", "triplet_id": ctrl_rows[0]["triplet_id"]},
                        ]
                    }
                ),
                encoding="utf-8",
            )

            seen_battle_tids: List[Any] = []
            orig_eval_fn = ev.eval_models_2x2_and_drift

            def _spy_eval(*args: Any, **kwargs: Any):
                if len(args) >= 10:
                    seen_battle_tids.append(args[9])
                return orig_eval_fn(*args, **kwargs)

            with (
                mock.patch("scripts.eval_wf32_sterile.load_and_verify_prebuilt_wf30_splits", return_value={"train_rows": train_rows, "ctrl_seen_rows": ctrl_rows, "dev_unseen_rows": []}),
                mock.patch("scripts.eval_wf32_sterile.assert_sterile_wf30_rows"),
                mock.patch("scripts.eval_wf32_sterile.select_g1_stratified_rows", return_value=g1_rows),
                mock.patch("scripts.eval_wf32_sterile.select_rand64_train_rows", return_value=train_rows),
                mock.patch("scripts.eval_wf32_sterile._resolve_and_verify_backbone_ckpt", return_value=bb_p),
                mock.patch("scripts.eval_wf32_sterile.verify_teacher_shards_manifest", return_value={"ok": True}),
                mock.patch("scripts.eval_wf32_sterile._load_fullframe_source_png_cache", return_value={}),
                mock.patch("scripts.eval_wf32_sterile._load_eval_frames_png_manifest", return_value={}),
                mock.patch("scripts.eval_wf32_sterile.build_precheck_models", return_value={"lpips_spatial_fn": (lambda a, b: np.full((64, 64), 0.05, dtype=np.float32)), "raft_flow_fn": None, "rife_s10_fn": None}),
                mock.patch("model.IFNet_AnimeV3.build_ifnet_anime_v3", return_value=_BaseM().eval()),
                mock.patch("model.IFNet_AnimeV3.load_anime_v3_checkpoint", return_value=(_WinM().eval(), {})),
                mock.patch("scripts.eval_wf32_sterile.validate_eval_checkpoint"),
                mock.patch("scripts.eval_wf32_sterile._decode_from_eval_png_cache_u8", return_value=(u8, u8, u8)),
                mock.patch("scripts.eval_wf32_sterile.eval_models_2x2_and_drift", side_effect=_spy_eval),
                mock.patch("scripts.eval_wf32_sterile.eval_teacher_epe_and_block1_shift", return_value={}),
                mock.patch("scripts.eval_wf32_sterile.compute_weight_movement", return_value={}),
                mock.patch("scripts.eval_wf32_sterile.evaluate_wf32_pregate_metrics", return_value={"passed": True}),
            ):
                rc = ev.main(
                    [
                        "--mode",
                        "eval_4ep_pregate",
                        "--ckpt",
                        str(ckpt_p),
                        "--model-name",
                        "winner_4ep",
                        "--out-json",
                        str(out_json),
                        "--device",
                        "cpu",
                        "--battle6-json",
                        str(battle_json),
                        "--render-battle6-dir",
                        str(render_dir),
                    ]
                )
            self.assertEqual(rc, 0)
            expected_tids = {train_rows[0]["triplet_id"], ctrl_rows[0]["triplet_id"]}
            self.assertEqual(seen_battle_tids, [expected_tids, expected_tids])
            out_data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIn("visual_panel_files", out_data)
            self.assertEqual(len(out_data["visual_panel_files"]), 4)
            for pf in out_data["visual_panel_files"]:
                self.assertTrue(Path(pf).is_file(), f"Missing rendered battle6 panel {pf}")

    def test_14_eval_teacher_epe_closes_npz_context_manager(self) -> None:
        import torch
        import torch.nn as nn
        import scripts.eval_wf32_sterile as ev

        src = (REPO_ROOT / "scripts" / "eval_wf32_sterile.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "eval_teacher_epe_and_block1_shift")
        with_npload = [
            node
            for node in ast.walk(fn_node)
            if isinstance(node, ast.With)
            and any(
                isinstance(item.context_expr, ast.Call)
                and isinstance(item.context_expr.func, ast.Attribute)
                and item.context_expr.func.attr == "load"
                for item in node.items
            )
        ]
        self.assertTrue(with_npload, "np.load inside eval_teacher_epe_and_block1_shift must use a `with` context manager")

        class _CropModel(nn.Module):
            def forward_fullframe_crop(self, x_full, _ib, margin: int = 192, orig_hw=None, return_aux: bool = False):
                b, _, h, w = x_full.shape
                f = torch.zeros((b, 4, h, w), dtype=torch.float32)
                return None, None, None, {"flow_list": [f, f, f, f]}

        u8 = np.full((64, 64, 3), 128, dtype=np.uint8)
        rows = _make_rows("JUJUTSU_KAISEN", 1, "jjk")
        tid = rows[0]["triplet_id"]
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            npz_p = tdp / f"{ev._safe_cache_stem(tid)}.npz"
            np.savez(
                npz_p,
                inner_box=np.array([0, 0, 32, 32], dtype=np.int32),
                clean_mask_u8=np.zeros((1, 16, 16), dtype=np.uint8),
            )
            fake_ts = {
                "teacher_flow_t0": np.zeros((2, 16, 16), dtype=np.float32),
                "teacher_flow_t1": np.zeros((2, 16, 16), dtype=np.float32),
                "valid_ba": np.ones((1, 16, 16), dtype=np.float32),
                "valid_bc": np.ones((1, 16, 16), dtype=np.float32),
            }
            with (
                mock.patch("scripts.eval_wf32_sterile._decode_from_eval_png_cache_u8", return_value=(u8, u8, u8)),
                mock.patch("scripts.eval_wf32_sterile._g1_train_crop_slices", return_value=(slice(0, 32), slice(0, 32))),
                mock.patch("scripts.eval_wf32_sterile.load_teacher_shard_sample", return_value=fake_ts),
            ):
                res = ev.eval_teacher_epe_and_block1_shift(
                    rows,
                    {tid},
                    {},
                    {},
                    tdp,
                    {"pretrained": _CropModel().eval(), "winner": _CropModel().eval()},
                    "cpu",
                    teacher_dir=tdp,
                    guard=ev.SterileEvalGuard(),
                )
            self.assertIn("winner", res)
            # On Windows, an unclosed np.load handle triggers PermissionError on immediate unlink
            npz_p.unlink()
            self.assertFalse(npz_p.exists())


if __name__ == "__main__":
    unittest.main()
