"""
Read-only verification suite for Stage C2-RIFE Ablation & Sealed Blind A/B (Paket #246 Wave 8).

Strictly read-only (mutates ZERO files -> digest_changed=False) and strictly single-blind safe
(NEVER logs or prints any Option_1/Option_2 mapping to stdout).
"""

from __future__ import annotations

import csv
import hashlib
import inspect
import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
C2_DIR = ROOT / "08_VISUAL_COMPARISON" / "stage_c2_rife_ablation"
C1_DIR = ROOT / "08_VISUAL_COMPARISON" / "stage_c_pilot"

for _p in (str(C2_DIR), str(C1_DIR), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_stage_c2_rife_and_blind_ab as c2_mod  # noqa: E402
from scripts.vfi_v2.blind_ab_packager import (  # noqa: E402
    KEY_VERSION,
    select_best_pretrained_baseline,
    unblind_ratings,
)
from scripts.vfi_v2.metrics_and_stats_1080p import (  # noqa: E402
    LOCKED_C3_GATE_RULES,
    evaluate_locked_c3_gate,
)

VAL_MANIFEST = Path(c2_mod.config.CSV_VAL_MANIFEST)


class TestStageC2RifeAndBlindAB(unittest.TestCase):
    """Comprehensive read-only QA tests for all 33 Wave 8 deliverables."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.overfit_json = C2_DIR / "overfit_1batch_diagnostic.json"
        cls.heads_pt = C2_DIR / "stage_c2_heads_5runs.pt"
        cls.val600_csv = C2_DIR / "stage_c2_val600_metrics.csv"
        cls.summary_json = C2_DIR / "stage_c2_summary.json"
        cls.report_md = C2_DIR / "STAGE_C2_RIFE_REPORT.md"
        cls.n24_dir = C2_DIR / "rater_native_24_to_48"
        cls.hld_dir = C2_DIR / "rater_held_frame_infill"
        cls.keys_dir = C2_DIR / "sealed_keys"

        cls.diag = json.loads(cls.overfit_json.read_text(encoding="utf-8"))
        cls.summary = json.loads(cls.summary_json.read_text(encoding="utf-8"))
        cls.df_val600 = pd.read_csv(cls.val600_csv)
        cls.bundle = torch.load(cls.heads_pt, map_location="cpu", weights_only=False)

    def test_01_exact_33_deliverables_and_size_caps(self) -> None:
        expected_c2 = {
            "run_stage_c2_rife_and_blind_ab.py",
            "overfit_1batch_diagnostic.json",
            "stage_c2_heads_5runs.pt",
            "stage_c2_val600_metrics.csv",
            "stage_c2_summary.json",
            "STAGE_C2_RIFE_REPORT.md",
            "rater_native_24_to_48/rating_sheet.csv",
            "rater_held_frame_infill/rating_sheet.csv",
            "sealed_keys/blind_key_native_24_to_48.json",
            "sealed_keys/blind_key_native_24_to_48.json.sha256",
            "sealed_keys/blind_key_held_frame_infill.json",
            "sealed_keys/blind_key_held_frame_infill.json.sha256",
        }
        for i in range(1, 6):
            for opt in ("Option_1", "Option_2"):
                expected_c2.add(f"rater_native_24_to_48/videos/N24_{i:02d}_{opt}.mp4")
                expected_c2.add(f"rater_held_frame_infill/videos/HLD_{i:02d}_{opt}.mp4")

        actual_c2 = {p.relative_to(C2_DIR).as_posix() for p in C2_DIR.rglob("*") if p.is_file()}
        self.assertEqual(actual_c2, expected_c2, "Deliverable tree inside stage_c2_rife_ablation must match exact 32 files")
        self.assertEqual(len(actual_c2) + 1, 33)  # + tests/test_stage_c2_rife_and_blind_ab.py
        self.assertFalse((C2_DIR / "__pycache__").exists())

        for rel in expected_c2:
            self.assertGreater((C2_DIR / rel).stat().st_size, 0, f"Empty deliverable: {rel}")

        self.assertLess(
            self.heads_pt.stat().st_size,
            c2_mod.MAX_HEADS_FILE_BYTES,
            "stage_c2_heads_5runs.pt must be strictly < 150 MiB",
        )

    def test_02_clean_sdr_pool_and_train_only_input_routing(self) -> None:
        cp = self.summary["substage0_clean_pool_and_routing"]["clean_pool"]
        rc = self.summary["substage0_clean_pool_and_routing"]["routing_calibration"]

        self.assertGreaterEqual(cp["clean_pool_n"], 720)
        self.assertEqual(cp["motion_asymmetry_count"], 0)
        self.assertEqual(cp["hdr_count"], 0)
        self.assertGreater(cp["dropped_motion_asymmetry"], 0)
        self.assertGreaterEqual(cp["multit_share_pct"], 15.0)

        # Routing threshold calibrated 100% on Train SDR only, probe is pure input-only
        self.assertTrue(rc["zero_val_test_access"])
        self.assertEqual(rc["calibration_split"], "train_only_clean_sdr_730")
        self.assertGreaterEqual(float(rc["tau_route_px"]), 120.0)
        self.assertEqual(float(rc["tau_route_px"]), float(self.bundle["routing_calibration"]["tau_route_px"]))

        probe_params = list(inspect.signature(c2_mod.rife_coarse_flow_p95).parameters.keys())
        self.assertEqual(probe_params, ["flownet", "img0", "img1"])

    def test_03_substage1_overfit_1batch_diagnostic_and_o1_contracts(self) -> None:
        d = self.diag
        self.assertEqual(d["steps"], 200)
        self.assertEqual(d["batch_size"], 4)
        self.assertTrue(d["cudnn_deterministic"])
        self.assertEqual(set(d["runs"].keys()), {"R1_s10__O0", "R1_s10__O1", "G1_raft__O0", "G1_raft__O1"})

        for rk, r in d["runs"].items():
            self.assertTrue(r["cudnn_deterministic"], rk)
            self.assertTrue(r["fits_8192_mib_budget"], rk)
            self.assertLess(float(r["peak_allocated_mib"]), 8192.0)
            for field in ("loss_base", "loss_step0", "loss_step200", "delta_loss_vs_base", "mean_abs_pred_minus_base"):
                self.assertTrue(math.isfinite(float(r[field])), f"{rk}.{field}")
            self.assertAlmostEqual(
                float(r["delta_loss_vs_base"]),
                float(r["loss_step200"]) - float(r["loss_base"]),
                places=4,
            )

        # Verify O1 settings
        self.assertEqual(d["runs"]["R1_s10__O1"]["flow_div"], 64.0)
        self.assertEqual(d["runs"]["R1_s10__O1"]["init_std"], 1e-3)
        self.assertEqual(d["runs"]["R1_s10__O1"]["lambda_dists"], 0.5)
        self.assertEqual(d["runs"]["R1_s10__O1"]["lap_weight"], 0.25)
        self.assertEqual(d["runs"]["G1_raft__O1"]["flow_div"], 64.0)
        self.assertEqual(d["runs"]["G1_raft__O1"]["init_std"], 1e-3)

    def test_04_substage2_5runs_bundle_and_loadability(self) -> None:
        b = self.bundle
        self.assertEqual(b["steps_per_run"], 1200)
        self.assertEqual(b["warmup_steps"], 150)
        self.assertEqual(b["ema_start_step"], 300)
        self.assertEqual(len(b["runs"]), 5)

        win = b["winner_rife_arm"]
        self.assertIn(win, ("R1b_s10_frozen_optfixed", "R3_adaptive_joint_rife"))
        expected_rks = {
            "R1b_s10_frozen_optfixed__seed42",
            "R3_adaptive_joint_rife__seed42",
            "G1b_raft_splat_optfixed__seed42",
            f"{win}__seed1337",
            f"{win}__seed2026",
        }
        self.assertEqual(set(b["runs"].keys()), expected_rks)

        for rk, entry in b["runs"].items():
            m = entry["meta"]
            sd = entry["state_dict_fp16"]
            self.assertTrue(m["cudnn_deterministic"], rk)
            self.assertTrue(m["frozen_partition_verified"], rk)
            self.assertTrue(m["adamw_no_1d_decay"], rk)
            self.assertTrue(m["fits_8192_mib_budget"], rk)
            self.assertLess(float(m["peak_allocated_mib"]), 8192.0)
            self.assertEqual(m["ema_start_step"], 300)
            self.assertGreater(len(sd), 0)
            for k, v in sd.items():
                self.assertTrue(torch.isfinite(v.float()).all().item(), f"Non-finite weight {k} in {rk}")
            if m["arm"] == "R3_adaptive_joint_rife":
                self.assertTrue(any(k.startswith("flownet.block2.") for k in sd))
                self.assertTrue(any(k.startswith("flownet.block3.") for k in sd))
                self.assertFalse(any(k.startswith("flownet.block0.") for k in sd))
                self.assertFalse(any(k.startswith("flownet.block1.") for k in sd))
                self.assertFalse(any(k.startswith("flownet.encode.") for k in sd))

        # Verify CPU loadability + finite forward on G1b
        g1b = c2_mod.build_c2_arm_model("G1b_raft_splat_optfixed", None, nn.Identity(), 130.0, torch.device("cpu")).eval()
        sd_g = {
            k: v.to(torch.float32 if v.dtype.is_floating_point else v.dtype)
            for k, v in b["runs"]["G1b_raft_splat_optfixed__seed42"]["state_dict_fp16"].items()
        }
        missing, unexpected = g1b.load_state_dict(sd_g, strict=False)
        self.assertEqual(len(unexpected), 0)
        self.assertEqual([k for k in missing if k.startswith("inner.synth.")], [])
        ia = torch.rand(1, 3, 64, 64)
        ic = torch.rand(1, 3, 64, 64)
        with torch.no_grad():
            out = g1b(ia, ic, t=0.5, precomputed_flow=(torch.zeros(1, 2, 64, 64), torch.zeros(1, 2, 64, 64)))
        self.assertEqual(tuple(out.shape), (1, 3, 64, 64))
        self.assertTrue(torch.isfinite(out).all().item())

    def test_05_substage3_val600_bijection_fixed_nohead_and_recomputation_parity(self) -> None:
        man = pd.read_csv(VAL_MANIFEST, keep_default_na=False)
        df = self.df_val600
        self.assertEqual(len(df), 600)
        self.assertEqual(df["triplet_id"].astype(str).tolist(), man["triplet_id"].astype(str).tolist())

        # Exact match of reused Wave 6 baselines
        w6 = pd.read_csv(C1_DIR / "stage_c_val600_12runs_metrics.csv")
        for btag in ("pre_s10", "pre_s05", "raft_nohead"):
            for m in ("psnr", "ssim", "dists", "lpips", "edge"):
                col = f"{m}__{btag}"
                np.testing.assert_allclose(df[col].values, w6[col].values, atol=1e-9, rtol=0.0)

        # Exact identity: pre_adaptive_nohead == pre_s05 if r3_routed_s05 else pre_s10
        routed = df["r3_routed_s05"].astype(str).str.lower().isin(["true", "1", "yes"]).values
        for m in ("psnr", "ssim", "dists", "lpips", "edge"):
            expected_pa = np.where(routed, df[f"{m}__pre_s05"].values, df[f"{m}__pre_s10"].values)
            np.testing.assert_allclose(df[f"{m}__pre_adaptive_nohead"].values, expected_pa, atol=1e-9, rtol=0.0)

        # Verify QA #1 fixed no-head pairing & select_best_pretrained_baseline contract
        saved = self.summary["substage3_val600_eval_and_c3_gate"]
        self.assertEqual(saved["n_boot_cluster"], 10000)
        self.assertEqual(
            saved["paired_nohead_map"],
            {
                "R1b_s10_frozen_optfixed": "pre_s10",
                "R3_adaptive_joint_rife": "pre_adaptive_nohead",
                "G1b_raft_splat_optfixed": "raft_nohead",
            },
        )
        self.assertEqual(
            saved["best_pretrained_hm_tag"],
            select_best_pretrained_baseline(saved["hm_pretrained_lpips_map"]),
        )

        # Full recomputation parity with 10,000 clip-cluster bootstrap
        win = saved["winner_rife_arm"]
        recomp = c2_mod.compute_stage_c2_statistics_and_c3_gate(df, winner_arm=win, n_boot=10000)
        self.assertEqual(recomp["winner_median_seed"], saved["winner_median_seed"])
        self.assertEqual(
            recomp["winner_3seed_locked_c3"]["locked_c3_mean3"]["pass"],
            saved["winner_3seed_locked_c3"]["locked_c3_mean3"]["pass"],
        )
        for arm in c2_mod.SCREEN_ARMS:
            r_c3 = recomp["screen_seed42_locked_c3"][arm]
            s_c3 = saved["screen_seed42_locked_c3"][arm]
            self.assertEqual(r_c3["paired_nohead_tag"], s_c3["paired_nohead_tag"])
            self.assertEqual(r_c3["locked_c3"]["pass"], s_c3["locked_c3"]["pass"])
            for k in s_c3["inputs"]:
                self.assertAlmostEqual(r_c3["inputs"][k], s_c3["inputs"][k], places=6)
            direct = evaluate_locked_c3_gate(s_c3["inputs"])
            self.assertEqual(direct["pass"], s_c3["locked_c3"]["pass"])
            self.assertEqual(len(direct["checks"]), len(LOCKED_C3_GATE_RULES))

        # Check multi-t (N=60) and tOF (30 clips) summaries present and finite
        mt = self.summary["substage3_multit_and_tof"]["val_multit"]
        tof = self.summary["substage3_multit_and_tof"]["val_tof"]
        self.assertEqual(mt["n_frames"], 60)
        self.assertEqual(tof["n_clips"], 30)
        for rk in self.bundle["runs"].keys():
            self.assertTrue(math.isfinite(float(mt["per_model_means"][rk]["lpips"])))
            self.assertTrue(math.isfinite(float(tof["per_model_means"][rk])))
            self.assertGreaterEqual(float(tof["per_model_means"][rk]), 0.0)

    def test_06_sealed_blind_ab_integrity_and_zero_leakage(self) -> None:
        best_pre = self.summary["substage3_val600_eval_and_c3_gate"]["best_pretrained_hm_tag"]
        p4 = self.summary["substage4_blind_ab_packages"]
        self.assertEqual(p4["baseline_name"], best_pre)

        scenarios = [
            ("native_24_to_48", self.n24_dir, self.keys_dir / "blind_key_native_24_to_48.json", [f"N24_{i:02d}" for i in range(1, 6)], 48),
            ("held_frame_infill", self.hld_dir, self.keys_dir / "blind_key_held_frame_infill.json", [f"HLD_{i:02d}" for i in range(1, 6)], 24),
        ]
        for scen, rdir, kpath, exp_uids, exp_fps in scenarios:
            # 1) Key strictly outside rater_dir & sealed sha256 matches
            self.assertNotIn(rdir.resolve(), kpath.resolve().parents)
            kbytes = kpath.read_bytes()
            sha_file = Path(str(kpath) + ".sha256").read_text(encoding="utf-8").strip()
            self.assertEqual(hashlib.sha256(kbytes).hexdigest(), sha_file)

            kdoc = json.loads(kbytes.decode("utf-8"))
            self.assertEqual(kdoc["key_version"], KEY_VERSION)
            self.assertEqual(kdoc["scenario"], scen)
            self.assertEqual(kdoc["fps_out"], exp_fps)
            self.assertEqual(kdoc["crf"], 10)
            self.assertEqual(kdoc["baseline_name"], best_pre)
            self.assertEqual(sorted(kdoc["units"].keys()), exp_uids)
            for uid, umeta in kdoc["units"].items():
                self.assertEqual({umeta["Option_1"], umeta["Option_2"]}, {"candidate", "baseline"})
                self.assertFalse(umeta["identical_sequences"], f"Candidate and baseline identical for {uid}")
                if scen == "held_frame_infill":
                    self.assertGreaterEqual(len(umeta["filled_slots"]), 8)

            # 2) Rating sheet clean, unrated, and leaks ZERO model names
            sheet_csv = rdir / "rating_sheet.csv"
            sheet_txt = sheet_csv.read_text(encoding="utf-8")
            for forbidden in ("R1b", "R3_", "G1b", "pre_s10", "pre_s05", "candidate", "baseline"):
                self.assertNotIn(forbidden, sheet_txt)
            with sheet_csv.open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["unit_id"] for r in rows], exp_uids)
            for r in rows:
                self.assertEqual(r["rating"], "")
                self.assertTrue((rdir / r["Option_1_video"]).is_file())
                self.assertTrue((rdir / r["Option_2_video"]).is_file())

            # 3) Official `unblind_ratings` validates empty sheet cleanly (read-only)
            ub = unblind_ratings(sheet_csv, kpath)
            self.assertEqual(ub["n_rated"], 0)
            self.assertEqual(ub["baseline_name"], best_pre)

        # 4) ZERO single-blind leakage inside report markdown or summary JSON!
        md_txt = self.report_md.read_text(encoding="utf-8")
        sum_txt = self.summary_json.read_text(encoding="utf-8")
        for blob_name, blob in (("STAGE_C2_RIFE_REPORT.md", md_txt), ("stage_c2_summary.json", sum_txt)):
            for leak_tok in ('"Option_1"', '"Option_2"', "Option_1:", "Option_2:", "candidate_is_option_2", "20260801", "20260802"):
                self.assertNotIn(leak_tok, blob, f"Single-blind leak token {leak_tok!r} found in {blob_name}")


if __name__ == "__main__":
    unittest.main()
