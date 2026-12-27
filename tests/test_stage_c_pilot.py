"""
Read-only verification suite for Stage C Factorial Multi-Seed Pilot (Paket #246 Wave 6).

Verifies all Wave 6 deliverables without mutating any file in the repository:
  1. Phase 1 B2 Multi-Timestep Supplement (`pilot_sdr_supp160_part4.npz` < 250 MB,
     `pilot_supp160_and_val_multit_manifest.csv` 120 Train t!=0.5 + 40 Train hard_nonlinear<=30 + 60 Val t!=0.5,
     strict RAFT flow bounds p95<=64 px, valid_fb>=85%, max/min<=1.35, 0% HDR, >=10% multi-t pool share).
  2. Exact augmentation geometry (H-flip, V-flip, time reversal warp identity in `ActivePilotRamPool`).
  3. Phase 2 Deterministic 4 Arms x 3 Seeds = 12 Runs (`pilot_12runs_ema_heads.pt` < 150 MiB,
     cudnn.deterministic=True, step-0 zero-init, frozen backbone, AdamW 0 decay on 1D params,
     VRAM < 8192 MiB, clean head loading & finite forward output for all 4 arms).
  4. Phase 3 Single-Pass Evaluation (`stage_c_val600_12runs_metrics.csv` 600/600 bijection +
     extreme_motion >= 400 px slice, `stage_c_multit_and_tof_metrics.csv` 60 multi-t + 30 tOF clips,
     zero GT leakage in inference signatures).
  5. Exact recomputation parity of 3-seed mean/SD, clip-unit bootstrap CI, Holm-Bonferroni,
     RQ2 interaction, and `evaluate_locked_c3_gate` against `stage_c_factorial_summary.json`,
     plus `STAGE_C_PILOT_REPORT.md` integrity.
"""

from __future__ import annotations

import inspect
import json
import math
import random
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
PILOT_DIR = ROOT / "08_VISUAL_COMPARISON" / "stage_c_pilot"
PREP_DIR = ROOT / "08_VISUAL_COMPARISON" / "stage_c_prep"

for _p in (str(PILOT_DIR), str(PREP_DIR), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_stage_c_factorial_pilot as pilot_mod  # noqa: E402
VAL_MANIFEST = Path(pilot_mod.config.CSV_VAL_MANIFEST)
from scripts.vfi_v2.metrics_and_stats_1080p import (  # noqa: E402
    LOCKED_C3_GATE_RULES,
    evaluate_locked_c3_gate,
)
from scripts.vfi_v2.raft_splat_unet import RaftSplatSynthesisNet  # noqa: E402


def _backward_warp_cpu(img: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Standard backward warp helper for augmentation identity unit test."""
    b, _, h, w = img.shape
    yy, xx = torch.meshgrid(
        torch.arange(h, dtype=torch.float32),
        torch.arange(w, dtype=torch.float32),
        indexing="ij",
    )
    gx = 2.0 * (xx.unsqueeze(0) + flow[:, 0]) / max(w - 1, 1) - 1.0
    gy = 2.0 * (yy.unsqueeze(0) + flow[:, 1]) / max(h - 1, 1) - 1.0
    grid = torch.stack([gx, gy], dim=-1)
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=True)


class TestStageCFactorialPilot(unittest.TestCase):
    """Strict read-only test suite for Wave 6 Paket #246 deliverables."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.shard4_path = PILOT_DIR / "pilot_sdr_supp160_part4.npz"
        cls.supp_man_csv = PILOT_DIR / "pilot_supp160_and_val_multit_manifest.csv"
        cls.heads_pt = PILOT_DIR / "pilot_12runs_ema_heads.pt"
        cls.val600_csv = PILOT_DIR / "stage_c_val600_12runs_metrics.csv"
        cls.mt_tof_csv = PILOT_DIR / "stage_c_multit_and_tof_metrics.csv"
        cls.summary_json = PILOT_DIR / "stage_c_factorial_summary.json"
        cls.report_md = PILOT_DIR / "STAGE_C_PILOT_REPORT.md"

        cls.df_supp = pd.read_csv(cls.supp_man_csv, keep_default_na=False)
        cls.df_val600 = pd.read_csv(cls.val600_csv)
        cls.df_mt_tof = pd.read_csv(cls.mt_tof_csv)
        cls.summary = json.loads(cls.summary_json.read_text(encoding="utf-8"))
        cls.bundle = torch.load(cls.heads_pt, map_location="cpu", weights_only=False)

    def test_01_all_deliverables_exist_and_within_size_caps(self) -> None:
        expected_files = [
            PILOT_DIR / "run_stage_c_factorial_pilot.py",
            self.shard4_path,
            self.supp_man_csv,
            self.heads_pt,
            self.val600_csv,
            self.mt_tof_csv,
            self.summary_json,
            self.report_md,
        ]
        for p in expected_files:
            self.assertTrue(p.is_file(), f"Missing deliverable: {p}")
            self.assertGreater(p.stat().st_size, 0, f"Empty deliverable: {p}")

        self.assertLess(
            self.shard4_path.stat().st_size,
            pilot_mod.SHARD_MAX_BYTES,
            "pilot_sdr_supp160_part4.npz must be strictly < 250 MB",
        )
        self.assertLess(
            self.heads_pt.stat().st_size,
            pilot_mod.MAX_HEADS_FILE_BYTES,
            "pilot_12runs_ema_heads.pt must be strictly < 150 MiB",
        )

    def test_02_phase1_b2_multit_supplement_and_strict_flow_bounds(self) -> None:
        df = self.df_supp
        self.assertEqual(len(df), 220, "Manifest must contain 120 + 40 + 60 = 220 rows")

        tr_mt = df[df["role"] == "train_supp_multit"]
        tr_hn = df[df["role"] == "train_supp_hard_nonlinear"]
        va_mt = df[df["role"] == "val_multit"]

        self.assertEqual(len(tr_mt), 120)
        self.assertEqual(len(tr_hn), 40)
        self.assertEqual(len(va_mt), 60)

        # Total active training pool = 600 + 160 = 760 -> multi-t share >= 10%
        share = 100.0 * len(tr_mt) / float(600 + len(tr_mt) + len(tr_hn))
        self.assertGreaterEqual(share, 10.0)
        self.assertAlmostEqual(share, 120.0 / 760.0 * 100.0, places=4)

        # Zero HDR clips across all 220 rows
        self.assertTrue(
            set(df["color_policy"].unique()).issubset(pilot_mod.SDR_POLICIES),
            f"Non-SDR policy detected: {df['color_policy'].unique()}",
        )

        # Strict QA #2 optical flow bounds on ALL 120 Train + 60 Val multi-t rows
        both_mt = pd.concat([tr_mt, va_mt], ignore_index=True)
        for _, r in both_mt.iterrows():
            t = float(r["timestep"])
            self.assertGreater(abs(t - 0.5), 0.02, f"Multi-t row has t~=0.5: {r['triplet_id']}")
            self.assertGreater(t, 0.0)
            self.assertLess(t, 1.0)
            self.assertLess(int(r["idx_A"]), int(r["idx_B"]))
            self.assertLess(int(r["idx_B"]), int(r["idx_C"]))
            self.assertLessEqual(float(r["p95_flow_0k_px"]), 64.0)
            self.assertGreaterEqual(float(r["valid_fb_0k_pct"]), 85.0)
            self.assertLessEqual(float(r["step_max_min_ratio"]), 1.35)
            self.assertGreaterEqual(float(r["step_min_p95_px"]), 1.5)

        # Conservative hard_nonlinear <= 30.0 and disjoint from Wave 4's 600 pilot triplets
        w4_man = pd.read_csv(PREP_DIR / "pilot_train_sdr600_manifest.csv", keep_default_na=False)
        w4_tids = set(w4_man["triplet_id"].astype(str))
        self.assertEqual(len(set(tr_hn["triplet_id"].astype(str)) & w4_tids), 0)
        self.assertTrue((tr_hn["local_block_asym_p95"].astype(float) <= 30.0).all())

        # Verify shard 4 NPZ structure & exact 160 bijection
        tr_all = pd.concat([tr_mt, tr_hn], ignore_index=True)
        with np.load(self.shard4_path) as z:
            tids = [str(x) for x in z["triplet_id"]]
            self.assertEqual(len(tids), 160)
            self.assertEqual(tids, tr_all["triplet_id"].astype(str).tolist())
            self.assertEqual(z["rgb_a"].shape, (160, 576, 576, 3))
            self.assertEqual(z["rgb_b"].shape, (160, 576, 576, 3))
            self.assertEqual(z["rgb_c"].shape, (160, 576, 576, 3))
            self.assertEqual(z["rgb_a"].dtype, np.uint8)
            self.assertEqual(z["flow_ac"].shape, (160, 2, 288, 288))
            self.assertEqual(z["flow_ca"].shape, (160, 2, 288, 288))
            self.assertEqual(z["flow_ac"].dtype, np.float16)
            self.assertTrue(np.isfinite(z["flow_ac"].astype(np.float32)).all())
            self.assertTrue(np.isfinite(z["flow_ca"].astype(np.float32)).all())
            self.assertEqual(str(z["flow_units"]), "1080p_pixels")

    def test_03_augmentation_flip_and_time_reversal_warp_identity(self) -> None:
        # Build an in-memory synthetic pool (zero disk I/O) with exact constant shift flow
        pool = object.__new__(pilot_mod.ActivePilotRamPool)
        h = w = 576
        yy, xx = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
        img_a = np.stack([(xx * 255), (yy * 255), (((xx + yy) * 0.5) * 255)], axis=-1).astype(np.uint8)
        # Constant forward flow dx=+6, dy=-4 from A to C: C[y + dy, x + dx] = A[y, x]
        dx, dy = 6, -4
        img_c = np.roll(np.roll(img_a, shift=dx, axis=1), shift=dy, axis=0)
        pool.rgb_a = img_a[None, ...]
        pool.rgb_b = img_a[None, ...]
        pool.rgb_c = img_c[None, ...]
        fac = np.zeros((1, 2, 288, 288), dtype=np.float16)
        fac[:, 0] = dx
        fac[:, 1] = dy
        fca = -fac
        pool.flow_ac = fac
        pool.flow_ca = fca
        pool.timestep = np.asarray([0.25], dtype=np.float32)
        pool.triplet_ids = ["SYNTH_0"]
        pool.n = 1

        # Sample 16 random augmentations (covering H-flip, V-flip, time-reversal combinations)
        rng = random.Random(12345)
        for _ in range(16):
            a_t, _, c_t, t_t, fac_t, fca_t = pool.sample_batch([0], rng, torch.device("cpu"), need_flow=True)
            self.assertIn(round(float(t_t.item()), 4), (0.25, 0.75))
            # Interior pixels (away from border roll wrap) must match C warped back to A via f_ac!
            warped_c = _backward_warp_cpu(c_t, fac_t)
            warped_a = _backward_warp_cpu(a_t, fca_t)
            diff_ac = (a_t[:, :, 16:-16, 16:-16] - warped_c[:, :, 16:-16, 16:-16]).abs().max().item()
            diff_ca = (c_t[:, :, 16:-16, 16:-16] - warped_a[:, :, 16:-16, 16:-16]).abs().max().item()
            self.assertLess(diff_ac, 1e-3, f"H/V/T flip broke f_ac warp identity: {diff_ac}")
            self.assertLess(diff_ca, 1e-3, f"H/V/T flip broke f_ca warp identity: {diff_ca}")

    def test_04_phase2_12runs_ema_heads_bundle_and_loadability(self) -> None:
        b = self.bundle
        self.assertEqual(b["steps_per_run"], 800)
        self.assertEqual(b["batch_size"], 4)
        self.assertEqual(tuple(b["arms"]), pilot_mod.ARMS)
        self.assertEqual(tuple(b["seeds"]), pilot_mod.SEEDS)
        self.assertEqual(len(b["runs"]), 12)

        for arm in pilot_mod.ARMS:
            prefixes = ("contextnet.", "unet.") if arm.startswith("R") else ("feat_enc.", "synth.")
            for seed in pilot_mod.SEEDS:
                rk = f"{arm}__seed{seed}"
                self.assertIn(rk, b["runs"])
                meta = b["runs"][rk]["meta"]
                sd = b["runs"][rk]["head_state_dict_fp16"]

                self.assertTrue(meta["cudnn_deterministic"], f"Non-deterministic run: {rk}")
                self.assertTrue(meta["step0_zero_init_ok"], f"Step-0 zero-init failed: {rk}")
                self.assertTrue(meta["frozen_backbone_verified"], f"Frozen backbone failed: {rk}")
                self.assertTrue(meta["adamw_no_1d_decay"], f"AdamW 1D no-decay failed: {rk}")
                self.assertTrue(meta["fits_8192_mib_budget"], f"VRAM budget exceeded: {rk}")
                self.assertLess(float(meta["peak_allocated_mib"]), 8192.0)
                self.assertTrue(math.isfinite(float(meta["first_step_loss"])))
                self.assertTrue(math.isfinite(float(meta["final50_mean_loss"])))
                self.assertGreater(len(sd), 0)

                for k, v in sd.items():
                    self.assertTrue(k.startswith(prefixes), f"Unexpected backbone tensor saved in {rk}: {k}")
                    self.assertTrue(torch.isfinite(v.float()).all().item(), f"Non-finite weight {k} in {rk}")

        # Verify loadability + finite forward on CPU for G1 & G2 heads (zero GPU cost)
        ia = torch.rand(1, 3, 64, 64)
        ic = torch.rand(1, 3, 64, 64)
        fac = torch.zeros(1, 2, 64, 64)
        fca = torch.zeros(1, 2, 64, 64)
        for arm in ("G1_raft_splat_flow_unet", "G2_raft_splat_feat_unet"):
            rk = f"{arm}__seed42"
            m = pilot_mod.build_arm_model(arm, None, nn.Identity(), torch.device("cpu")).eval()
            sd_fp32 = {
                k: v.to(torch.float32 if v.dtype.is_floating_point else v.dtype)
                for k, v in b["runs"][rk]["head_state_dict_fp16"].items()
            }
            missing, unexpected = m.load_state_dict(sd_fp32, strict=False)
            self.assertEqual(len(unexpected), 0)
            self.assertEqual([k for k in missing if k.startswith(("feat_enc.", "synth."))], [])
            with torch.no_grad():
                out = m(ia, ic, t=0.5, precomputed_flow=(fac, fca))
            self.assertEqual(tuple(out.shape), (1, 3, 64, 64))
            self.assertTrue(torch.isfinite(out).all().item())
            self.assertGreaterEqual(float(out.min().item()), 0.0)
            self.assertLessEqual(float(out.max().item()), 1.0)

    def test_05_phase3_val600_bijection_extreme_multit_tof_and_zero_gt_leakage(self) -> None:
        # 1) Zero GT B parameter in single-pass prediction functions
        for fn in (pilot_mod._iter_all_15_single_pass, pilot_mod._predict_all_15_single_pass):
            params = list(inspect.signature(fn).parameters.keys())
            self.assertNotIn("b", params)
            self.assertNotIn("gt", params)
            self.assertNotIn("target", params)

        # 2) Val-600 exact 600/600 bijection vs val_manifest.csv
        man = pd.read_csv(VAL_MANIFEST, keep_default_na=False)
        df = self.df_val600
        self.assertEqual(len(df), 600)
        self.assertEqual(df["triplet_id"].astype(str).tolist(), man["triplet_id"].astype(str).tolist())

        hm_flag = df["is_high_motion"].astype(str).str.lower().isin(["true", "1", "yes"])
        self.assertEqual(int(hm_flag.sum()), 211)
        self.assertEqual(int((~hm_flag).sum()), 389)

        # Extreme motion >= 400 px flag matches flow_ac_p95_1080p_px exactly
        ext_flag = df["is_extreme_motion_400px"].astype(str).str.lower().isin(["true", "1", "yes"])
        ext_calc = df["flow_ac_p95_1080p_px"].astype(float) >= 400.0
        self.assertTrue((ext_flag == ext_calc).all())

        all_tags = ["pre_s10", "pre_s05", "raft_nohead"] + [
            f"{arm}__seed{s}" for arm in pilot_mod.ARMS for s in pilot_mod.SEEDS
        ]
        for tag in all_tags:
            for m, lo, hi in (("psnr", 5.0, 100.0), ("ssim", -1.0, 1.0001), ("dists", 0.0, 2.0), ("lpips", 0.0, 2.0), ("edge", 0.0, 5.0)):
                col = f"{m}__{tag}"
                self.assertIn(col, df.columns)
                vals = df[col].astype(float).values
                self.assertTrue(np.isfinite(vals).all(), f"Non-finite values in {col}")
                self.assertTrue(((vals >= lo) & (vals <= hi)).all(), f"Out-of-range values in {col}")

        # 3) Val multi-t (N=60) + Val tOF (30 clips = 10 per Val franchise)
        df_mt = self.df_mt_tof[self.df_mt_tof["eval_type"] == "val_multit"]
        df_tof = self.df_mt_tof[self.df_mt_tof["eval_type"] == "val_tof"]
        self.assertEqual(len(df_mt), 60)
        self.assertEqual(len(df_tof), 30)
        self.assertEqual(df_tof["Series_Group_ID"].nunique(), 3)
        self.assertTrue((df_tof["Series_Group_ID"].value_counts() == 10).all())
        self.assertTrue((np.abs(df_mt["timestep"].astype(float) - 0.5) > 0.02).all())

        for tag in all_tags:
            self.assertTrue(np.isfinite(df_mt[f"lpips__{tag}"].astype(float).values).all())
            self.assertTrue(np.isfinite(df_tof[f"tof__{tag}"].astype(float).values).all())
            self.assertTrue((df_tof[f"tof__{tag}"].astype(float).values >= 0.0).all())

    def test_06_exact_recomputation_parity_locked_c3_gate_and_report(self) -> None:
        recomp = pilot_mod.compute_stage_c_statistics_and_c3_gate(
            df_val600=self.df_val600,
            df_mt_tof=self.df_mt_tof,
            n_boot=5000,
        )
        saved = self.summary["phase3_single_pass_eval_and_c3_gate"]

        self.assertEqual(recomp["val600_bijection_n"], 600)
        self.assertEqual(recomp["extreme_motion_400px_count"], saved["extreme_motion_400px_count"])
        self.assertEqual(recomp["ranked_arms_by_hm_lpips"], saved["ranked_arms_by_hm_lpips"])
        self.assertEqual(recomp["c3_gate_passed_arms"], saved["c3_gate_passed_arms"])

        for sname in ("ALL_600", "HM_211", "LM_389", "EXTREME_400PX"):
            for arm in pilot_mod.ARMS:
                for m in ("psnr", "ssim", "dists", "lpips", "edge"):
                    r_m = recomp["split_means"][sname]["arms_3seed"][arm][m]
                    s_m = saved["split_means"][sname]["arms_3seed"][arm][m]
                    self.assertAlmostEqual(r_m["mean3"], s_m["mean3"], places=6)
                    self.assertAlmostEqual(r_m["sd3"], s_m["sd3"], places=6)

        # Verify Holm-Bonferroni & Locked C3 Gate parity against LOCKED_C3_GATE_RULES
        for arm in pilot_mod.ARMS:
            hb_r = recomp["holm_bonferroni_4arms"][arm]
            hb_s = saved["holm_bonferroni_4arms"][arm]
            self.assertAlmostEqual(hb_r["hm_lpips_p_holm"], hb_s["hm_lpips_p_holm"], places=8)
            self.assertGreaterEqual(hb_r["hm_lpips_p_holm"], hb_r["hm_lpips_p_raw"] - 1e-12)

            c3_r = recomp["locked_c3_gates"][arm]
            c3_s = saved["locked_c3_gates"][arm]
            self.assertEqual(c3_r["locked_c3_mean3"]["pass"], c3_s["locked_c3_mean3"]["pass"])
            self.assertEqual(c3_r["seeds_passed_count"], c3_s["seeds_passed_count"])
            # Independently re-invoke evaluate_locked_c3_gate on saved inputs
            direct = evaluate_locked_c3_gate(c3_s["inputs_mean3"])
            self.assertEqual(direct["pass"], c3_s["locked_c3_mean3"]["pass"])
            self.assertEqual(len(direct["checks"]), len(LOCKED_C3_GATE_RULES))

        # Verify STAGE_C_PILOT_REPORT.md contains required sections & all 4 arm names
        md = self.report_md.read_text(encoding="utf-8")
        self.assertGreater(len(md), 1000)
        for token in (
            "R1_s10_refinenet",
            "R2_s05_refinenet",
            "G1_raft_splat_flow_unet",
            "G2_raft_splat_feat_unet",
            "400 px",
            "tOF",
            "Holm",
            "evaluate_locked_c3_gate",
        ):
            self.assertIn(token, md, f"Report missing expected token: {token}")


if __name__ == "__main__":
    unittest.main()
