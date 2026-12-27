"""
Read-only, non-mutating unit and artifact-integrity test suite for Stage C Prep (Paket #246 Wave 4).

Verifies:
  1. `val600_raft_splat_nohead.csv`: exact 600/600 bijection vs `stage_a_rife_val600.csv`,
     211 HM + 389 LM, finite canonical metrics, exact recomputation parity vs summary JSON.
  2. Blind zero-GT-B contract for `RAFT_AnimeRun` FP16 Softmax Splatting No-Head.
  3. `pilot_train_sdr600_manifest.csv`: 600 unique triplets across all 10 Train SDR franchises
     (60/franchise, 420 High + 180 Low), 0% Val/Test leakage, 0% HDR (`quarantine_hdr_pq`).
  4. `pilot_sdr600_part0..3.npz`: all 4 shards strictly < 250 MiB, exact array shapes/dtypes
     (`rgb`: 576x576 uint8; `flow`: 288x288 float16 finite 1080p_pixels), and exact 600/600
     bijection & coordinate alignment with manifest.
  5. Proportional flow crop `align_corners=False` geometric accuracy (< 1e-3 px error).
  6. Real GPU checkpoint verification (`RIFE s=1.0`, `RIFE s=0.5`, `RAFT_AnimeRun` < 8192 MiB,
     step-0 zero-init identity) and `STAGE_C_PREP_REPORT.md` integrity without mutating any file.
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
STAGE_C_DIR = ROOT / "08_VISUAL_COMPARISON" / "stage_c_prep"
STAGE_A_DIR = ROOT / "08_VISUAL_COMPARISON" / "stage_a_gate"
CALIB_DIR = ROOT / "09_FIGURES" / "eda_v2_calib"

for p in (str(STAGE_C_DIR), str(STAGE_A_DIR), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import scripts.config as config
from model.warplayer import backwarp_tenGrid, warp as rife_warp
from prepare_val600_raft_and_pilot_cache import (
    CROP_SIZE,
    FLOW_CROP_SIZE,
    N_SHARDS,
    PAD_FACTOR_05,
    PAD_FACTOR_10,
    SCALE_05_LIST,
    SCALE_10_LIST,
    SDR_POLICIES,
    SHARD_MAX_BYTES,
    VRAM_BUDGET_MIB,
    RifeFrozenWithRefineNet,
    blind_softmax_splat_interpolate,
    crop_fullframe_flow_proportional,
    load_rife_flownet,
    rife_infer_1080p,
    run_val600_raft_splat_nohead,
)


class TestStageCPrep(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        config.set_seed(config.SEED, deterministic=True)
        cls.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def tearDown(self) -> None:
        backwarp_tenGrid.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def test_01_val600_raft_nohead_bijection_and_recomputation(self) -> None:
        csv_path = STAGE_C_DIR / "val600_raft_splat_nohead.csv"
        sum_path = STAGE_C_DIR / "stage_c_prep_summary.json"
        self.assertTrue(csv_path.is_file(), f"Missing {csv_path}")
        self.assertTrue(sum_path.is_file(), f"Missing {sum_path}")

        df_raft = pd.read_csv(csv_path, keep_default_na=False)
        df_rife = pd.read_csv(STAGE_A_DIR / "stage_a_rife_val600.csv", keep_default_na=False)
        summary = json.loads(sum_path.read_text(encoding="utf-8"))

        self.assertEqual(len(df_raft), 600)
        self.assertEqual(df_raft["triplet_id"].nunique(), 600)
        self.assertEqual(set(df_raft["triplet_id"].astype(str)), set(df_rife["triplet_id"].astype(str)))

        hm_mask = df_raft["is_high_motion"].astype(str).str.lower().isin(["true", "1"])
        self.assertEqual(int(hm_mask.sum()), 211)
        self.assertEqual(int((~hm_mask).sum()), 389)

        for m, (lo, hi) in (
            ("psnr_raft_nohead", (5.0, 100.0)),
            ("ssim_raft_nohead", (-1.0, 1.0001)),
            ("dists_raft_nohead", (0.0, 1.0)),
            ("lpips_raft_nohead", (0.0, 2.0)),
            ("edge_raft_nohead", (0.0, 10.0)),
            ("hole_full_pct_raft", (0.0, 100.0)),
            ("fb_valid_pct_raft", (0.0, 100.0)),
        ):
            vals = df_raft[m].astype(float).values
            self.assertTrue(bool(np.isfinite(vals).all()), f"Non-finite in {m}")
            self.assertGreaterEqual(float(vals.min()), lo)
            self.assertLessEqual(float(vals.max()), hi)

        # Exact recomputation parity against summary JSON
        m_df = pd.merge(df_raft, df_rife[["triplet_id", "psnr_pre_s10", "ssim_pre_s10", "dists_pre_s10", "lpips_pre_s10", "edge_pre_s10"]], on="triplet_id")
        p1_sum = summary["part1_val600_raft_nohead"]
        self.assertTrue(p1_sum["bijection"]["exact_bijection_600"])
        for m in ("psnr", "ssim", "dists", "lpips", "edge"):
            mean_v = float(m_df[f"{m}_raft_nohead"].astype(float).mean())
            self.assertAlmostEqual(mean_v, float(p1_sum["means"]["ALL"]["raft_nohead"][m]), places=6)
            diff_v = float((m_df[f"{m}_raft_nohead"].astype(float) - m_df[f"{m}_pre_s10"].astype(float)).mean())
            self.assertAlmostEqual(diff_v, float(p1_sum["paired_frame_bootstrap"]["ALL"]["raft_nohead_vs_pre_s10"][m]["mean_diff"]), places=6)

    def test_02_blind_nohead_zero_gt_b_contract(self) -> None:
        sig = inspect.signature(blind_softmax_splat_interpolate)
        forbidden = {"b", "img_b", "gt", "b_gt", "target", "gt_b"}
        self.assertEqual(len({k.lower() for k in sig.parameters.keys()} & forbidden), 0)
        src = inspect.getsource(run_val600_raft_splat_nohead)
        self.assertIn("autocast_dtype=torch.float16", src)

    def test_03_pilot_manifest_10_train_sdr_franchises_zero_hdr(self) -> None:
        man_path = STAGE_C_DIR / "pilot_train_sdr600_manifest.csv"
        self.assertTrue(man_path.is_file(), f"Missing {man_path}")

        df_man = pd.read_csv(man_path, keep_default_na=False)
        hdr_df = pd.read_csv(CALIB_DIR / "corpus_color_hdr_census.csv", keep_default_na=False)
        split_man = json.loads(config.JSON_SPLIT_MANIFEST.read_text(encoding="utf-8-sig"))

        train_franchises = set(split_man["train"]["groups"])
        hdr_clips = set(hdr_df[hdr_df["color_policy"] == "quarantine_hdr_pq"]["clip_id"].astype(str))

        self.assertEqual(len(df_man), 600)
        self.assertEqual(df_man["triplet_id"].nunique(), 600)
        self.assertEqual(set(df_man["Series_Group_ID"].astype(str)), train_franchises)
        self.assertTrue(all(v == 60 for v in df_man["Series_Group_ID"].value_counts().values))
        self.assertEqual(int((df_man["motion_category"] == "High").sum()), 420)
        self.assertEqual(int((df_man["motion_category"] == "Low").sum()), 180)

        # Strictly ZERO HDR clips
        self.assertEqual(len(set(df_man["clip_id"].astype(str)) & hdr_clips), 0)
        self.assertTrue(set(df_man["color_policy"].astype(str)).issubset(set(SDR_POLICIES)))

        # Window bounds & multiples of 8
        x0 = df_man["crop_x0"].astype(int).values
        y0 = df_man["crop_y0"].astype(int).values
        x1 = df_man["crop_x1"].astype(int).values
        y1 = df_man["crop_y1"].astype(int).values
        self.assertTrue(bool(((x1 - x0) == CROP_SIZE).all()))
        self.assertTrue(bool(((y1 - y0) == CROP_SIZE).all()))
        self.assertTrue(bool(((x0 >= 0) & (x1 <= 1920) & (y0 >= 0) & (y1 <= 1080)).all()))
        self.assertTrue(bool((((x0 % 8) == 0) & ((y0 % 8) == 0)).all()))

    def test_04_four_npz_shards_shapes_finiteness_and_under_250mb(self) -> None:
        df_man = pd.read_csv(STAGE_C_DIR / "pilot_train_sdr600_manifest.csv", keep_default_na=False)
        all_shard_tids = []

        for shard_id in range(N_SHARDS):
            sp = STAGE_C_DIR / f"pilot_sdr600_part{shard_id}.npz"
            self.assertTrue(sp.is_file(), f"Missing shard {sp}")
            sz = sp.stat().st_size
            self.assertGreater(sz, 1_000_000)
            self.assertLess(sz, SHARD_MAX_BYTES, f"{sp.name} exceeded 250 MiB: {sz / (1024**2):.2f} MiB")

            sub_man = df_man[df_man["shard_id"].astype(int) == shard_id].reset_index(drop=True)
            with np.load(sp) as z:
                tids = [str(x) for x in z["triplet_id"]]
                self.assertEqual(len(tids), 150)
                self.assertEqual(tids, sub_man["triplet_id"].astype(str).tolist())
                all_shard_tids.extend(tids)

                for rk in ("rgb_a", "rgb_b", "rgb_c"):
                    arr = z[rk]
                    self.assertEqual(arr.shape, (150, CROP_SIZE, CROP_SIZE, 3))
                    self.assertEqual(arr.dtype, np.uint8)

                for fk in ("flow_ac", "flow_ca"):
                    farr = z[fk]
                    self.assertEqual(farr.shape, (150, 2, FLOW_CROP_SIZE, FLOW_CROP_SIZE))
                    self.assertEqual(farr.dtype, np.float16)
                    self.assertTrue(bool(np.isfinite(farr).all()), f"Non-finite values in {sp.name}:{fk}")

                xyxy = z["crop_xyxy"]
                self.assertEqual(xyxy.shape, (150, 4))
                self.assertTrue(bool((xyxy[:, 0] == sub_man["crop_x0"].astype(int).values).all()))
                self.assertTrue(bool((xyxy[:, 1] == sub_man["crop_y0"].astype(int).values).all()))

                ts = z["timestep"]
                self.assertEqual(ts.shape, (150,))
                self.assertTrue(bool(((ts >= 0.01) & (ts <= 0.99)).all()))
                self.assertEqual(str(z["flow_units"]), "1080p_pixels")
                self.assertAlmostEqual(float(z["flow_grid_scale"]), 0.5, places=5)

        self.assertEqual(len(all_shard_tids), 600)
        self.assertEqual(len(set(all_shard_tids)), 600)

    def test_05_proportional_flow_crop_geometry_accuracy(self) -> None:
        # Synthetic flow encoding exact 1080p pixel coordinates (u=X_1080, v=Y_1080) on 576x1024 grid
        hf, wf = 576, 1024
        xs = (torch.arange(wf, dtype=torch.float32) + 0.5) * (1920.0 / wf)
        ys = (torch.arange(hf, dtype=torch.float32) + 0.5) * (1080.0 / hf)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        coord_flow = torch.stack([gx, gy], dim=0).unsqueeze(0)

        x0, y0 = 400, 216
        cropped = crop_fullframe_flow_proportional(coord_flow, x0, y0, crop_size=CROP_SIZE, out_size=FLOW_CROP_SIZE)
        exp_x = x0 + (torch.arange(FLOW_CROP_SIZE, dtype=torch.float32) + 0.5) * 2.0
        exp_y = y0 + (torch.arange(FLOW_CROP_SIZE, dtype=torch.float32) + 0.5) * 2.0
        egy, egx = torch.meshgrid(exp_y, exp_x, indexing="ij")
        err_x = float((cropped[0, 0] - egx).abs().max().item())
        err_y = float((cropped[0, 1] - egy).abs().max().item())
        self.assertLess(err_x, 1e-3)
        self.assertLess(err_y, 1e-3)

    def test_06_gpu_checkpoints_summary_and_report_integrity(self) -> None:
        sum_path = STAGE_C_DIR / "stage_c_prep_summary.json"
        rep_path = STAGE_C_DIR / "STAGE_C_PREP_REPORT.md"
        self.assertTrue(sum_path.is_file())
        self.assertTrue(rep_path.is_file())

        summary = json.loads(sum_path.read_text(encoding="utf-8"))
        p1 = summary["part1_val600_raft_nohead"]
        p2 = summary["part2_pilot_train_sdr600_cache"]
        p3 = summary["part3_gpu_checkpoint_verification"]

        self.assertFalse(p1["gt_b_access_during_inference"])
        self.assertTrue(p1["fits_8192_mib_budget"])
        self.assertEqual(p2["n_total"], 600)
        self.assertEqual(p2["n_franchises"], 10)
        self.assertEqual(p2["hdr_quarantined_count"], 0)
        self.assertTrue(p2["all_shards_under_250_mib"])
        self.assertGreater(p2["warp_l1_alignment_check"]["mean_l1_reduction_unwarped_minus_warped"], 0.0)
        self.assertTrue(p3["all_checkpoints_passed"])

        for name, ck in p3["checkpoints"].items():
            self.assertTrue(ck["output_finite"], f"{name} not finite")
            self.assertTrue(ck["fits_8192_mib_budget"], f"{name} exceeded 8192 MiB")

        # Live read-only real checkpoint smoke verification on shard 0 sample (512x512 crop)
        with np.load(STAGE_C_DIR / "pilot_sdr600_part0.npz") as z:
            a512 = torch.from_numpy(z["rgb_a"][0, 32:544, 32:544].copy()).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(self.device)
            c512 = torch.from_numpy(z["rgb_c"][0, 32:544, 32:544].copy()).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(self.device)
            t0 = float(z["timestep"][0])

        pre = load_rife_flownet(config.PRETRAINED_DIR, self.device)
        with torch.inference_mode():
            for slist, pfac in ((SCALE_10_LIST, PAD_FACTOR_10), (SCALE_05_LIST, PAD_FACTOR_05)):
                base = rife_infer_1080p(pre, a512, c512, t0, slist, pfac)
                ref = RifeFrozenWithRefineNet(pre, scale_list=slist).to(self.device).eval()
                out = ref(a512, c512, timestep=t0)
                self.assertTrue(bool(torch.isfinite(out).all().item()))
                self.assertLess(float((out - base).abs().max().item()), 1e-6)
                del ref, base, out
        del pre, a512, c512

        rep_text = rep_path.read_text(encoding="utf-8")
        self.assertGreater(len(rep_text), 1000)
        for tok in ("RAFT_AnimeRun", "600", "250 MiB", "pilot_sdr600_part0.npz", "pilot_sdr600_part3.npz", "8192 MiB"):
            self.assertIn(tok, rep_text)


if __name__ == "__main__":
    unittest.main()
