"""
Read-only, non-mutating unit and artifact-integrity test suite for Stage A Gate (Paket #246).

Verifies:
  1. Pure-PyTorch DISTSMetric invariants (identity, symmetry, monotonicity, target-cache parity,
     finite non-zero gradient flow, frozen VGG backbone, uniform weight provenance).
  2. Canonical Gaussian SSIM 11x11 (sigma=1.5) numerical parity (< 1e-4) vs scikit-image.
  3. In-memory RifeFrozenWithRefineNet (scale=0.5 + zero-init Contextnet/Unet from model/refine.py):
     step-0 exact identity to base RIFE scale=0.5, frozen IFNet grads == None, finite RefineNet grads.
  4. Pure-PyTorch blind (A, C) Softmax Splatting: strictly zero GT B parameter in signature,
     finite [0, 1] output on zero-flow & shift-flow inputs without CuPy.
  5. Produced artifacts integrity (read-only; NEVER mutates any file):
     - stage_a_rife_val600.csv: exact 600-row bijection vs val_manifest.csv (211 HM + 389 LM)
     - stage_a_global_blind_val.csv: 0% overlap with Gate-0's 20 frames, superset of Gate-1's 45 frames
     - stage_a_summary.json & STAGE_A_REPORT.md: complete schema, finite values, VRAM < 8192 MiB.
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
from skimage.metrics import structural_similarity as skimage_ssim

ROOT = Path(__file__).resolve().parents[1]
STAGE_A_DIR = ROOT / "08_VISUAL_COMPARISON" / "stage_a_gate"
GATE0_DIR = ROOT / "08_VISUAL_COMPARISON" / "gate0_flow_teacher_audit"

for p in (str(STAGE_A_DIR), str(GATE0_DIR), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import scripts.config as config
from audit_gate0_flow_teachers import select_hm20_records
from dists_metric import DISTSMetric, gaussian_ssim_1080p_gpu
from model.warplayer import backwarp_tenGrid
from run_stage_a_gate import (
    PAD_FACTOR_05,
    SCALE_05_LIST,
    VRAM_BUDGET_MIB,
    RifeFrozenWithRefineNet,
    blind_softmax_splat_interpolate,
    compute_sobel_edge_error_rgb,
    load_rife_flownet,
    rife_infer_1080p,
)


class TestStageAGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        config.set_seed(config.SEED, deterministic=True)
        cls.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def tearDown(self) -> None:
        backwarp_tenGrid.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def test_01_dists_metric_invariants_and_grad_flow(self) -> None:
        metric = DISTSMetric(pretrained=True, use_bf16_backbone=True).to(self.device)
        self.assertEqual(metric.TOTAL_CHNS, 1475)
        self.assertEqual(sum(metric.CHNS), 1475)
        self.assertEqual(metric.WEIGHT_MODE, "uniform_uncalibrated_vgg16_l2pool")
        self.assertAlmostEqual(float((metric.alpha.sum() + metric.beta.sum()).item()), 1.0, places=5)

        g = torch.Generator(device="cpu").manual_seed(123)
        x = torch.rand(1, 3, 128, 128, generator=g).to(self.device)
        noise = torch.randn(1, 3, 128, 128, generator=g).to(self.device)
        y_near = (x + 0.05 * noise).clamp(0.0, 1.0)
        y_far = (x + 0.25 * noise).clamp(0.0, 1.0)

        with torch.inference_mode():
            d_id = float(metric(x, x).item())
            d_xy = float(metric(x, y_near).item())
            d_yx = float(metric(y_near, x).item())
            d_far = float(metric(x, y_far).item())
            cache = metric.prepare_target_cache(y_near)
            d_cached = float(metric.forward_with_target_cache(x, cache))

        self.assertLess(d_id, 1e-6)
        self.assertLess(abs(d_xy - d_yx), 1e-5)
        self.assertLess(abs(d_xy - d_cached), 1e-5)
        self.assertGreater(d_xy, d_id)
        self.assertGreater(d_far, d_xy)

        # Differentiability check (require_grad=True) with frozen VGG backbone
        xg = x.detach().clone().requires_grad_(True)
        loss = metric(xg, y_near, require_grad=True)
        loss.backward()
        self.assertIsNotNone(xg.grad)
        self.assertTrue(bool(torch.isfinite(xg.grad).all().item()))
        self.assertGreater(float(xg.grad.norm().item()), 1e-6)
        for p in metric.parameters():
            self.assertFalse(p.requires_grad)
            self.assertIsNone(p.grad)

    def test_02_gaussian_ssim_matches_skimage_canonical(self) -> None:
        val_df = pd.read_csv(config.CSV_VAL_MANIFEST, keep_default_na=False)
        row = val_df.iloc[0]
        img_a = config.load_rgb_uint8(ROOT / row["frame_A_rel"])
        img_b = config.load_rgb_uint8(ROOT / row["frame_B_rel"])

        # Center 256x256 anime crop for fast exact parity check
        h, w = img_a.shape[:2]
        y0, x0 = (h - 256) // 2, (w - 256) // 2
        ca = img_a[y0 : y0 + 256, x0 : x0 + 256]
        cb = img_b[y0 : y0 + 256, x0 : x0 + 256]

        ref_ssim = float(
            skimage_ssim(
                ca,
                cb,
                data_range=255,
                channel_axis=2,
                gaussian_weights=True,
                sigma=1.5,
                use_sample_covariance=False,
                win_size=11,
            )
        )
        ta = torch.from_numpy(ca).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(self.device)
        tb = torch.from_numpy(cb).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(self.device)

        gpu_ssim = gaussian_ssim_1080p_gpu(ta, tb, win_size=11, sigma=1.5, data_range=255.0)
        gpu_id = gaussian_ssim_1080p_gpu(ta, ta, win_size=11, sigma=1.5, data_range=255.0)

        self.assertAlmostEqual(gpu_id, 1.0, places=5)
        self.assertLess(abs(gpu_ssim - ref_ssim), 1e-4)

    def test_03_rife_frozen_refinenet_zero_init_and_grad_isolation(self) -> None:
        flownet = load_rife_flownet(config.PRETRAINED_DIR, self.device)
        g = torch.Generator(device="cpu").manual_seed(42)
        img0 = torch.rand(1, 3, 256, 256, generator=g).to(self.device)
        img1 = torch.rand(1, 3, 256, 256, generator=g).to(self.device)
        target = torch.rand(1, 3, 256, 256, generator=g).to(self.device)

        with torch.inference_mode():
            base_out = rife_infer_1080p(flownet, img0, img1, 0.5, SCALE_05_LIST, PAD_FACTOR_05)

        model = RifeFrozenWithRefineNet(flownet, scale_list=SCALE_05_LIST).to(self.device).eval()
        for p in model.flownet.parameters():
            self.assertFalse(p.requires_grad)
        self.assertGreater(sum(p.numel() for p in model.parameters() if p.requires_grad), 1_000_000)

        with torch.inference_mode():
            step0_out = model(img0, img1, timestep=0.5)
        max_diff = float((step0_out - base_out).abs().max().item())
        self.assertLess(max_diff, 1e-5)

        # Single backward step: IFNet grads must stay None while RefineNet grads are finite & non-zero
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

    def test_04_blind_softmax_splat_signature_and_pure_pytorch_math(self) -> None:
        sig = inspect.signature(blind_softmax_splat_interpolate)
        param_names = {k.lower() for k in sig.parameters.keys()}
        forbidden = {"b", "img_b", "gt", "b_gt", "target", "gt_b"}
        self.assertEqual(len(param_names & forbidden), 0, f"Forbidden GT parameter found: {param_names & forbidden}")

        g = torch.Generator(device="cpu").manual_seed(7)
        a = torch.rand(1, 3, 64, 64, generator=g).to(self.device)
        c = torch.rand(1, 3, 64, 64, generator=g).to(self.device)

        def zero_flow(x0: torch.Tensor, x1: torch.Tensor):
            z = torch.zeros((x0.shape[0], 2, x0.shape[2], x0.shape[3]), device=x0.device, dtype=torch.float32)
            return z, z

        def shift_flow(x0: torch.Tensor, x1: torch.Tensor):
            f_ac = torch.zeros((x0.shape[0], 2, x0.shape[2], x0.shape[3]), device=x0.device, dtype=torch.float32)
            f_ca = torch.zeros_like(f_ac)
            f_ac[:, 0] = 4.0
            f_ca[:, 0] = -4.0
            return f_ac, f_ca

        out_z, diag_z = blind_softmax_splat_interpolate(a, c, 0.5, zero_flow, autocast_dtype=torch.float32)
        self.assertEqual(tuple(out_z.shape), (1, 3, 64, 64))
        self.assertTrue(bool(torch.isfinite(out_z).all().item()))
        self.assertGreaterEqual(float(out_z.min().item()), 0.0)
        self.assertLessEqual(float(out_z.max().item()), 1.0)
        expected_mid = 0.5 * (a + c)
        self.assertLess(float((out_z - expected_mid).abs().max().item()), 1e-3)
        self.assertAlmostEqual(diag_z["hole_pct_full"], 0.0, places=3)

        out_s, diag_s = blind_softmax_splat_interpolate(a, c, 0.5, shift_flow, autocast_dtype=torch.float32)
        self.assertTrue(bool(torch.isfinite(out_s).all().item()))
        self.assertGreaterEqual(float(out_s.min().item()), 0.0)
        self.assertLessEqual(float(out_s.max().item()), 1.0)
        self.assertAlmostEqual(diag_s["mean_flow_mag_px"], 4.0, places=3)

        # Sobel edge error sanity
        self.assertAlmostEqual(compute_sobel_edge_error_rgb(a, a), 0.0, places=6)
        self.assertGreater(compute_sobel_edge_error_rgb(a, c), 0.0)

    def test_05_stage_a1_val600_csv_bijection_and_schema(self) -> None:
        csv_path = STAGE_A_DIR / "stage_a_rife_val600.csv"
        self.assertTrue(csv_path.is_file(), f"Missing {csv_path}")

        val_df = pd.read_csv(config.CSV_VAL_MANIFEST, keep_default_na=False)
        df_a1 = pd.read_csv(csv_path, keep_default_na=False)

        self.assertEqual(len(df_a1), 600)
        self.assertEqual(df_a1["triplet_id"].nunique(), 600)
        self.assertEqual(set(df_a1["triplet_id"].astype(str)), set(val_df["triplet_id"].astype(str)))

        hm_mask = df_a1["is_high_motion"].astype(str).str.lower().isin(["true", "1"])
        self.assertEqual(int(hm_mask.sum()), 211)
        self.assertEqual(int((~hm_mask).sum()), 389)

        for tag in ("pre_s10", "pre_s05", "c4_s10", "c4_s05"):
            for m, (lo, hi) in (
                ("psnr", (5.0, 100.0)),
                ("ssim", (-1.0, 1.0001)),
                ("dists", (0.0, 1.0)),
                ("lpips", (0.0, 2.0)),
                ("edge", (0.0, 10.0)),
            ):
                col = f"{m}_{tag}"
                self.assertIn(col, df_a1.columns)
                vals = df_a1[col].astype(float).values
                self.assertTrue(bool(np.isfinite(vals).all()), f"Non-finite values in {col}")
                self.assertGreaterEqual(float(vals.min()), lo, f"{col} min out of bounds")
                self.assertLessEqual(float(vals.max()), hi, f"{col} max out of bounds")

    def test_06_stage_a2_global_blind_csv_disjoint_and_schema(self) -> None:
        csv_path = STAGE_A_DIR / "stage_a_global_blind_val.csv"
        self.assertTrue(csv_path.is_file(), f"Missing {csv_path}")

        df_a2 = pd.read_csv(csv_path, keep_default_na=False)
        self.assertGreaterEqual(len(df_a2), 45)
        self.assertEqual(df_a2["triplet_id"].nunique(), len(df_a2))

        gate0_ids = {str(r["triplet_id"]) for r in select_hm20_records(20)}
        overlap = set(df_a2["triplet_id"].astype(str)) & gate0_ids
        self.assertEqual(len(overlap), 0, f"Gate-0 overlap detected: {sorted(overlap)}")

        g1_mask = df_a2["in_gate1_val45"].astype(str).str.lower().isin(["true", "1"])
        self.assertEqual(int(g1_mask.sum()), 45)

        for tag in ("gmflow", "raft"):
            for m, (lo, hi) in (
                ("psnr", (5.0, 100.0)),
                ("ssim", (-1.0, 1.0001)),
                ("dists", (0.0, 1.0)),
                ("lpips", (0.0, 2.0)),
                ("edge", (0.0, 10.0)),
            ):
                col = f"{m}_{tag}"
                self.assertIn(col, df_a2.columns)
                vals = df_a2[col].astype(float).values
                self.assertTrue(bool(np.isfinite(vals).all()), f"Non-finite values in {col}")
                self.assertGreaterEqual(float(vals.min()), lo)
                self.assertLessEqual(float(vals.max()), hi)

    def test_07_stage_a_summary_json_and_report_integrity(self) -> None:
        sum_path = STAGE_A_DIR / "stage_a_summary.json"
        rep_path = STAGE_A_DIR / "STAGE_A_REPORT.md"
        self.assertTrue(sum_path.is_file(), f"Missing {sum_path}")
        self.assertTrue(rep_path.is_file(), f"Missing {rep_path}")

        summary = json.loads(sum_path.read_text(encoding="utf-8"))
        for key in (
            "dists_provenance",
            "ssim_provenance",
            "stage_a1_rife_val600",
            "stage_a2_global_blind",
            "stage_a3_hardware_telemetry",
            "gate_verdict",
        ):
            self.assertIn(key, summary)

        self.assertTrue(summary["stage_a1_rife_val600"]["bijection"]["exact_bijection"])
        self.assertFalse(summary["stage_a2_global_blind"]["gt_b_access_during_inference"])
        self.assertEqual(summary["stage_a2_global_blind"]["gate0_overlap_count"], 0)
        self.assertEqual(summary["dists_provenance"]["weight_mode"], "uniform_uncalibrated_vgg16_l2pool")
        self.assertEqual(summary["dists_provenance"]["total_chns"], 1475)

        a3 = summary["stage_a3_hardware_telemetry"]
        self.assertEqual(a3["vram_budget_mib"], VRAM_BUDGET_MIB)
        self.assertIn("gmflow", a3["fp16_hardware_probes"])
        self.assertIn("raft", a3["fp16_hardware_probes"])

        ref_inf = a3["inference_1080p"]["rife_s05_frozen_plus_refinenet_fp32"]
        self.assertLess(ref_inf["step0_zero_init_max_abs_diff_vs_base_rife_s05"], 1e-5)
        self.assertGreater(ref_inf["peak_allocated_mib"], 0.0)
        self.assertLess(ref_inf["peak_allocated_mib"], VRAM_BUDGET_MIB)

        ref_tr = a3["training_1step_b4_512_amp"]["rife_s05_frozen_ifnet_plus_refinenet"]
        self.assertTrue(ref_tr["loss_finite"])
        self.assertTrue(ref_tr["ifnet_all_grads_none"])
        self.assertTrue(ref_tr["refinenet_grads_finite"])
        self.assertGreater(ref_tr["refinenet_grad_norm"], 0.0)
        self.assertLess(ref_tr["peak_allocated_mib"], VRAM_BUDGET_MIB)

        for grp in ("inference_1080p", "training_1step_b4_512_amp"):
            for name, rec in a3[grp].items():
                self.assertGreater(rec["peak_allocated_mib"], 0.0, f"{grp}.{name} peak_allocated_mib <= 0")
                self.assertTrue(rec["fits_8192_mib_budget"], f"{grp}.{name} exceeded 8192 MiB budget")

        report_text = rep_path.read_text(encoding="utf-8")
        self.assertGreater(len(report_text), 1000)
        for token in ("A1", "A2", "A3", "8192 MiB", "uniform_uncalibrated_vgg16_l2pool", "GMFlow_AnimeRun", "RAFT_AnimeRun"):
            self.assertIn(token, report_text)


if __name__ == "__main__":
    unittest.main()
