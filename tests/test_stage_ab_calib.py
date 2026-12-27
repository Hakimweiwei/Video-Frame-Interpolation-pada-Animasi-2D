"""
Read-only, non-mutating unit and artifact-integrity test suite for Stage AB GPU Calibration
(Paket #246 Wave 2: QA #3, QA #4, QA #6).

Verifies:
  1. RIFE scale=1.0 (IFNet FROZEN) + ContextNet/RefineNet (zero-init) step-0 exact identity
     and strict IFNet gradient isolation (`grad is None`).
  2. `b1_300_raft_dense_flow_metrics.csv`: exact 300/300 bijection vs `sample_audit_metrics.csv`,
     100% non-null foreground displacement coverage (`300/300` total, `50/50` acceleration),
     and physically valid dense flow / FB / asymmetry / crop-512 escape values.
  3. Leak-free Train-only calibration: recomputes `compute_train_only_calibration` directly from
     CSV in-memory and matches `stage_ab_calib_summary.json` (`Train SDR` only; `Val`/`Test` held-out).
  4. `fp32_gmflow_vs_raft_val30.csv`: exact 30 triplets (`20 HM + 10 LM`), 0% Gate-0 overlap,
     100% subset of Wave 1 `stage_a_global_blind_val.csv`, finite FP32 + BF16 metrics, and exact
     mean_diff recomputation parity vs summary JSON.
  5. Strict zero-GT-B signature & FP32 execution verification for QA #4.
  6. Complete `stage_ab_calib_summary.json` & `STAGE_AB_CALIB_REPORT.md` schema and `< 8192 MiB`
     VRAM compliance checks without mutating any file on disk.
"""

from __future__ import annotations

import gc
import inspect
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
STAGE_AB_DIR = ROOT / "08_VISUAL_COMPARISON" / "stage_ab_calib"
STAGE_A_DIR = ROOT / "08_VISUAL_COMPARISON" / "stage_a_gate"
GATE0_DIR = ROOT / "08_VISUAL_COMPARISON" / "gate0_flow_teacher_audit"
EDA_V2_DIR = ROOT / "09_FIGURES" / "eda_v2"

for p in (str(STAGE_AB_DIR), str(STAGE_A_DIR), str(GATE0_DIR), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import scripts.config as config
from audit_gate0_flow_teachers import select_hm20_records
from model.warplayer import backwarp_tenGrid
from run_gpu_flow_and_s10_telemetry import (
    PAD_FACTOR_10,
    SCALE_10_LIST,
    VRAM_BUDGET_MIB,
    RifeFrozenWithRefineNet,
    blind_softmax_splat_interpolate,
    compute_train_only_calibration,
    load_rife_flownet,
    rife_infer_1080p,
    run_fp32_gmflow_vs_raft_val30,
)


class TestStageABCalib(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        config.set_seed(config.SEED, deterministic=True)
        cls.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def tearDown(self) -> None:
        backwarp_tenGrid.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def test_01_rife_s10_frozen_refinenet_step0_identity_and_grad_isolation(self) -> None:
        flownet = load_rife_flownet(config.PRETRAINED_DIR, self.device)
        g = torch.Generator(device="cpu").manual_seed(42)
        img0 = torch.rand(1, 3, 256, 256, generator=g).to(self.device)
        img1 = torch.rand(1, 3, 256, 256, generator=g).to(self.device)
        target = torch.rand(1, 3, 256, 256, generator=g).to(self.device)

        with torch.inference_mode():
            base_out = rife_infer_1080p(flownet, img0, img1, 0.5, SCALE_10_LIST, PAD_FACTOR_10)

        model = RifeFrozenWithRefineNet(flownet, scale_list=SCALE_10_LIST).to(self.device).eval()
        for p in model.flownet.parameters():
            self.assertFalse(p.requires_grad)

        with torch.inference_mode():
            step0_out = model(img0, img1, timestep=0.5)
        max_diff = float((step0_out - base_out).abs().max().item())
        self.assertLess(max_diff, 1e-6)

        model.train()
        pred = model(img0, img1, timestep=0.5)
        loss = torch.nn.functional.l1_loss(pred, target)
        loss.backward()

        self.assertTrue(all(p.grad is None for p in model.flownet.parameters()))
        ref_grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
        self.assertGreater(len(ref_grads), 0)
        self.assertTrue(all(torch.isfinite(gr).all().item() for gr in ref_grads))
        grad_norm = float(torch.sqrt(sum((gr.float() ** 2).sum() for gr in ref_grads)).item())
        self.assertGreater(grad_norm, 0.0)

    def test_02_b1_300_raft_dense_flow_csv_bijection_and_100pct_coverage(self) -> None:
        csv_path = STAGE_AB_DIR / "b1_300_raft_dense_flow_metrics.csv"
        self.assertTrue(csv_path.is_file(), f"Missing {csv_path}")

        b1_df = pd.read_csv(EDA_V2_DIR / "sample_audit_metrics.csv", keep_default_na=False)
        df = pd.read_csv(csv_path, keep_default_na=False)

        self.assertEqual(len(df), 300)
        self.assertEqual(df["sample_id"].nunique(), 300)
        self.assertEqual(set(df["sample_id"].astype(str)), set(b1_df["sample_id"].astype(str)))

        merged = pd.merge(
            b1_df[["sample_id", "group", "split", "franchise"]],
            df[["sample_id", "group", "split", "franchise"]],
            on="sample_id",
            suffixes=("_b1", "_q6"),
            how="inner",
        )
        self.assertEqual(len(merged), 300)
        for col in ("group", "split", "franchise"):
            self.assertTrue((merged[f"{col}_b1"] == merged[f"{col}_q6"]).all(), f"Mismatch in {col}")

        # 100% coverage across ALL 300 triplets and ALL 50 acceleration candidates
        required_non_null = [
            "ab_dense_p95_px", "bc_dense_p95_px", "ac_dense_p95_px",
            "ab_fg_p95_px", "bc_fg_p95_px", "ac_fg_p95_px", "ac_fg_p99_px",
            "ab_valid_fb_pct", "bc_valid_fb_pct", "ac_valid_fb_pct",
            "ab_crop512_escape_pct", "bc_crop512_escape_pct", "ac_crop512_escape_pct",
            "flow_patch_asym_p95", "flow_fg_asym_ratio_p95",
            "flow_min_step_fg_p95_px", "flow_dir_cos_median_ab_bc",
        ]
        for col in required_non_null:
            self.assertIn(col, df.columns)
            vals = df[col].astype(float).values
            self.assertTrue(bool(np.isfinite(vals).all()), f"Non-finite values in {col}")

        accel = df[df["group"] == "rej_nonlinear_accel"]
        self.assertEqual(len(accel), 50)
        self.assertEqual(int(accel["ac_fg_p95_px"].astype(float).notna().sum()), 50)

        # Physical bounds
        for pfx in ("ab", "bc", "ac"):
            fb = df[f"{pfx}_valid_fb_pct"].astype(float).values
            self.assertGreaterEqual(float(fb.min()), 0.0)
            self.assertLessEqual(float(fb.max()), 100.0)
            esc = df[f"{pfx}_crop512_escape_pct"].astype(float).values
            self.assertGreaterEqual(float(esc.min()), 0.0)
            self.assertLessEqual(float(esc.max()), 100.0)
            fg95 = df[f"{pfx}_fg_p95_px"].astype(float).values
            self.assertGreaterEqual(float(fg95.min()), 0.0)

        cos_v = df["flow_dir_cos_median_ab_bc"].astype(float).values
        self.assertGreaterEqual(float(cos_v.min()), -1.0001)
        self.assertLessEqual(float(cos_v.max()), 1.0001)

    def test_03_train_only_calibration_leak_free_recomputation(self) -> None:
        df = pd.read_csv(STAGE_AB_DIR / "b1_300_raft_dense_flow_metrics.csv")
        summary = json.loads((STAGE_AB_DIR / "stage_ab_calib_summary.json").read_text(encoding="utf-8"))

        recomputed = compute_train_only_calibration(df)
        stored = summary["qa6_b1_300_raft_dense_flow"]["calibration"]

        self.assertTrue(stored["train_only_calibration_leak_free"])
        self.assertEqual(
            stored["candidate_rules_train_only"]["calibrated_on_split_only"],
            "train (sdr_screen_eligible == True)",
        )
        for k, v in recomputed["candidate_rules_train_only"].items():
            self.assertEqual(stored["candidate_rules_train_only"][k], v, f"Calibration rule mismatch on {k}")

        # Verify Train-only threshold does NOT change if Val/Test values are perturbed
        df_mut = df.copy()
        vt_mask = df_mut["split"].isin(["val", "test"])
        df_mut.loc[vt_mask, "ac_fg_p95_px"] = 9999.0
        df_mut.loc[vt_mask, "flow_min_step_fg_p95_px"] = 9999.0
        df_mut.loc[vt_mask, "ac_valid_fb_pct"] = 0.0
        df_mut.loc[vt_mask, "flow_dir_cos_median_ab_bc"] = -1.0
        recomp_perturbed = compute_train_only_calibration(df_mut)
        self.assertEqual(
            recomp_perturbed["candidate_rules_train_only"],
            stored["candidate_rules_train_only"],
            "Train-only thresholds changed when Val/Test were perturbed — leakage detected!",
        )

    def test_04_fp32_gmflow_vs_raft_val30_disjoint_and_parity(self) -> None:
        csv_path = STAGE_AB_DIR / "fp32_gmflow_vs_raft_val30.csv"
        self.assertTrue(csv_path.is_file(), f"Missing {csv_path}")

        df_fp32 = pd.read_csv(csv_path, keep_default_na=False)
        a2_df = pd.read_csv(STAGE_A_DIR / "stage_a_global_blind_val.csv", keep_default_na=False)
        summary = json.loads((STAGE_AB_DIR / "stage_ab_calib_summary.json").read_text(encoding="utf-8"))

        self.assertEqual(len(df_fp32), 30)
        self.assertEqual(df_fp32["triplet_id"].nunique(), 30)
        self.assertTrue(set(df_fp32["triplet_id"].astype(str)).issubset(set(a2_df["triplet_id"].astype(str))))

        hm_mask = df_fp32["is_high_motion"].astype(str).str.lower().isin(["true", "1"])
        self.assertEqual(int(hm_mask.sum()), 20)
        self.assertEqual(int((~hm_mask).sum()), 10)

        gate0_ids = {str(r["triplet_id"]) for r in select_hm20_records(20)}
        self.assertEqual(len(set(df_fp32["triplet_id"].astype(str)) & gate0_ids), 0)

        for tag in ("gmflow_fp32", "raft_fp32", "gmflow_bf16", "raft_bf16"):
            for m in ("psnr", "ssim", "dists", "lpips", "edge"):
                vals = df_fp32[f"{m}_{tag}"].astype(float).values
                self.assertTrue(bool(np.isfinite(vals).all()), f"Non-finite in {m}_{tag}")

        # Exact recomputation check against summary JSON
        q4_boot = summary["qa4_fp32_gmflow_vs_raft_val30"]["paired_frame_bootstrap"]["ALL_30"]["gmflow_fp32_vs_raft_fp32"]
        for m in ("psnr", "ssim", "dists", "lpips", "edge"):
            diff = (df_fp32[f"{m}_gmflow_fp32"].astype(float) - df_fp32[f"{m}_raft_fp32"].astype(float)).mean()
            self.assertAlmostEqual(float(diff), float(q4_boot[m]["mean_diff"]), places=6)

    def test_05_blind_fp32_zero_gt_b_contract(self) -> None:
        sig = inspect.signature(blind_softmax_splat_interpolate)
        forbidden = {"b", "img_b", "gt", "b_gt", "target", "gt_b"}
        self.assertEqual(len({k.lower() for k in sig.parameters.keys()} & forbidden), 0)

        src = inspect.getsource(run_fp32_gmflow_vs_raft_val30)
        self.assertIn("autocast_dtype=torch.float32", src)

    def test_06_summary_json_a3_s10_vram_and_report_integrity(self) -> None:
        sum_path = STAGE_AB_DIR / "stage_ab_calib_summary.json"
        rep_path = STAGE_AB_DIR / "STAGE_AB_CALIB_REPORT.md"
        self.assertTrue(sum_path.is_file(), f"Missing {sum_path}")
        self.assertTrue(rep_path.is_file(), f"Missing {rep_path}")

        summary = json.loads(sum_path.read_text(encoding="utf-8"))
        for k in (
            "qa3_rife_s10_refinenet_telemetry",
            "qa4_fp32_gmflow_vs_raft_val30",
            "qa6_b1_300_raft_dense_flow",
            "calibration_verdict",
        ):
            self.assertIn(k, summary)

        q3 = summary["qa3_rife_s10_refinenet_telemetry"]
        r10 = q3["rife_s10_frozen_plus_refinenet_infer_1080p_fp32"]
        t10 = q3["rife_s10_frozen_plus_refinenet_train_1step_b4_512_fp16"]

        self.assertLess(r10["step0_zero_init_max_abs_diff_vs_base_rife_s10"], 1e-6)
        self.assertGreater(r10["peak_allocated_mib"], 0.0)
        self.assertLess(r10["peak_allocated_mib"], VRAM_BUDGET_MIB)
        self.assertTrue(r10["fits_8192_mib_budget"])

        self.assertTrue(t10["fits_8192_mib_budget"])
        self.assertLess(t10["peak_allocated_mib"], VRAM_BUDGET_MIB)
        self.assertTrue(t10["loss_finite"])
        self.assertTrue(t10["ifnet_all_grads_none"])
        self.assertTrue(t10["refinenet_grads_finite"])
        self.assertGreater(t10["refinenet_grad_norm"], 0.0)

        q4 = summary["qa4_fp32_gmflow_vs_raft_val30"]
        self.assertFalse(q4["gt_b_access_during_inference"])
        self.assertEqual(q4["gate0_overlap_count"], 0)
        for tag in ("gmflow", "raft"):
            self.assertTrue(q4["fp32_telemetry"][tag]["fits_8192_mib_budget"])

        q6 = summary["qa6_b1_300_raft_dense_flow"]
        self.assertTrue(q6["bijection"]["exact_bijection_300"])
        self.assertEqual(q6["coverage"]["total_fg_p95_non_null"], 300)
        self.assertEqual(q6["coverage"]["accel_fg_p95_non_null"], 50)

        report_text = rep_path.read_text(encoding="utf-8")
        self.assertGreater(len(report_text), 1200)
        for token in ("QA #6", "QA #3", "QA #4", "8192 MiB", "RAFT_AnimeRun", "GMFlow_AnimeRun", "Train SDR", "FP32"):
            self.assertIn(token, report_text)


if __name__ == "__main__":
    unittest.main()
