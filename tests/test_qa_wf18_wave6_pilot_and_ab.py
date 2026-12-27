"""
QA #248 wave 6 (wf#18) - independent read-only checks for the Stage C factorial pilot (pkg#246),
derived test strata (pkg#247) and the rescue spot-check (pkg#249). Written by Claude1 (QA).
CPU-only, no image decoding. Every inspected file is hashed before/after the module run.
"""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "08_VISUAL_COMPARISON" / "stage_c_pilot"
V2 = ROOT / "04_TRIPLETS" / "v2"
CAL = ROOT / "09_FIGURES" / "eda_v2_calib"
VAL_MANIFEST = ROOT / "05_PATCHES_384" / "val_1080p" / "val_manifest.csv"
OLD_TEST = ROOT / "04_TRIPLETS" / "test_triplets.csv"
FROZEN = {
    OLD_TEST: "7db0d234535c1ebc1d8284c45401d04c53ff66394e36f95594f6aaede2085a3b",
    ROOT / "model" / "IFNet_HDv3.py": "655b4c772b037967b86c2dd31c8fa3b5323b79dd9a0e0088708d89149bbc8a32",
    ROOT / "model" / "refine.py": "0c5698b4a05b9f6ab551740575c1c35e248e5b1829bab6445186081ebe15f032",
}
WATCHED = sorted([p for d in (PILOT, V2) for p in d.iterdir() if p.is_file()]
                 + [CAL / "leticia_rescue_spotcheck30.csv", VAL_MANIFEST] + list(FROZEN))
_BEFORE: dict = {}
ARMS = ("R1_s10_refinenet", "R2_s05_refinenet", "G1_raft_splat_flow_unet", "G2_raft_splat_feat_unet")
SEEDS = (42, 1337, 2026)


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def setUpModule():
    for p in WATCHED:
        _BEFORE[p] = _sha(p)


def tearDownModule():
    changed = [str(p) for p in WATCHED if _sha(p) != _BEFORE[p]]
    if changed:
        raise AssertionError(f"QA wave6 suite mutated files: {changed}")


def _arm_mean(df, metric, arm):
    return np.mean([df[f"{metric}__{arm}__seed{s}"].to_numpy() for s in SEEDS], axis=0)


class TestPilotPkg246(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = json.loads((PILOT / "stage_c_factorial_summary.json").read_text(encoding="utf-8"))
        cls.d = pd.read_csv(PILOT / "stage_c_val600_12runs_metrics.csv")
        cls.hm = cls.d[cls.d["is_high_motion"].astype(bool)]
        cls.lm = cls.d[~cls.d["is_high_motion"].astype(bool)]

    def test_runs_deterministic_and_within_vram(self):
        runs = self.s["phase2_factorial_12runs_training"]["runs"]
        self.assertEqual(len(runs), 12)
        self.assertEqual({(r["arm"], r["seed"]) for r in runs.values()},
                         {(a, s) for a in ARMS for s in SEEDS})
        for k, r in runs.items():
            self.assertTrue(r["cudnn_deterministic"], k)
            self.assertTrue(r["step0_zero_init_ok"], k)
            self.assertTrue(r["frozen_backbone_verified"], k)
            self.assertTrue(r["adamw_no_1d_decay"], k)
            self.assertLess(r["peak_allocated_mib"], 8192.0, k)
        self.assertLess(self.s["phase3_single_pass_eval_and_c3_gate"]["peak_allocated_mib"], 8192.0)

    def test_multit_share_and_flow_bounds(self):
        m = pd.read_csv(PILOT / "pilot_supp160_and_val_multit_manifest.csv")
        self.assertEqual(m["role"].value_counts().to_dict(),
                         {"train_supp_multit": 120, "val_multit": 60, "train_supp_hard_nonlinear": 40})
        mt = m[m["role"].isin(["train_supp_multit", "val_multit"])]
        self.assertTrue((np.abs(mt["timestep"] - 0.5) > 1e-6).all())
        self.assertTrue((mt["p95_flow_0k_px"] <= 64.0 + 1e-6).all())
        self.assertTrue((mt["valid_fb_0k_pct"] >= 85.0 - 1e-6).all())
        self.assertTrue((mt["step_max_min_ratio"] <= 1.35 + 1e-6).all())
        share = 120 / (600 + 160)
        self.assertAlmostEqual(share * 100, 15.79, places=2)
        self.assertGreaterEqual(share, 0.10)
        tr = set(pd.read_csv(V2 / "train_triplets_v2.csv", usecols=["triplet_id"])["triplet_id"].astype(str))
        te = set(pd.read_csv(V2 / "test_triplets_v2.csv", usecols=["triplet_id"])["triplet_id"].astype(str))
        self.assertEqual(set(m["triplet_id"].astype(str)) & te, set())
        hn = m[m["role"] == "train_supp_hard_nonlinear"]
        self.assertTrue((hn["local_block_asym_p95"] <= 30.0 + 1e-9).all())
        # supplementary multi-t rows are built from 4-5 frame spans, so not v2 triplet IDs; HN rows are
        self.assertTrue(set(hn["triplet_id"].astype(str)) <= tr)

    def test_val600_bijection_and_eval_slices(self):
        ids = self.d["triplet_id"].astype(str)
        self.assertEqual(ids.duplicated().sum(), 0)
        self.assertEqual(set(ids), set(pd.read_csv(VAL_MANIFEST)["triplet_id"].astype(str)))
        ext = self.d["flow_ac_p95_1080p_px"] >= 400.0
        self.assertTrue((ext == self.d["is_extreme_motion_400px"].astype(bool)).all())
        self.assertEqual(int(ext.sum()), 47)
        t = pd.read_csv(PILOT / "stage_c_multit_and_tof_metrics.csv")
        self.assertEqual(t["eval_type"].value_counts().to_dict(), {"val_multit": 60, "val_tof": 30})
        self.assertFalse(self.d.select_dtypes("number").isna().any().any())

    def test_c3_fail_recomputed_independently(self):
        sys.path.insert(0, str(ROOT / "08_VISUAL_COMPARISON" / "stage_a_gate"))
        sys.path.insert(0, str(ROOT))
        from scripts.vfi_v2.metrics_and_stats_1080p import evaluate_locked_c3_gate
        min_pre = "pre_s10" if self.hm["lpips__pre_s10"].mean() <= self.hm["lpips__pre_s05"].mean() else "pre_s05"
        self.assertEqual(min_pre, self.s["phase3_single_pass_eval_and_c3_gate"]["best_pretrained_hm_tag"])
        gates = self.s["phase3_single_pass_eval_and_c3_gate"]["locked_c3_gates"]
        for arm in ARMS:
            d_hm = float((_arm_mean(self.hm, "lpips", arm) - self.hm[f"lpips__{min_pre}"]).mean())
            d_lm = float((_arm_mean(self.lm, "lpips", arm) - self.lm[f"lpips__{min_pre}"]).mean())
            d_lp = float((_arm_mean(self.lm, "psnr", arm) - self.lm[f"psnr__{min_pre}"]).mean())
            inp = gates[arm]["inputs_mean3"]
            self.assertAlmostEqual(inp["delta_hm_lpips_mean"], d_hm, places=7, msg=arm)
            self.assertAlmostEqual(inp["delta_lm_lpips_mean"], d_lm, places=7, msg=arm)
            self.assertAlmostEqual(inp["delta_lm_psnr_mean"], d_lp, places=6, msg=arm)
            self.assertGreater(d_hm, -0.010, arm)  # point estimate alone already fails
            self.assertFalse(evaluate_locked_c3_gate(inp)["pass"], arm)
        self.assertEqual(self.s["phase3_single_pass_eval_and_c3_gate"]["c3_gate_passed_arms"], [])

    def test_caveat_rife_nohead_control_is_raft_not_frozen_rife(self):
        """QA note pinned: for R1/R2 the 'vs no-head' gate input matches the RAFT no-head control,
        not the same-path frozen RIFE (pre_s10/pre_s05). Plan C3 asks for the per-path control."""
        gates = self.s["phase3_single_pass_eval_and_c3_gate"]["locked_c3_gates"]
        r1 = _arm_mean(self.hm, "lpips", "R1_s10_refinenet")
        self.assertLess(float((r1 - self.hm["lpips__pre_s10"]).mean()), 0.0)
        self.assertGreater(gates["R1_s10_refinenet"]["inputs_mean3"]["delta_hm_lpips_ci95_hi_vs_nohead"], 0.0)

    def test_caveat_heads_barely_move_outputs(self):
        """QA note pinned: G1/G2 heads change HM LPIPS by <0.001 vs their own no-head control,
        i.e. the heads hardly learned - an optimisation question, not yet proof of a flow ceiling."""
        for arm in ("G1_raft_splat_flow_unet", "G2_raft_splat_feat_unet"):
            delta = float((_arm_mean(self.hm, "lpips", arm) - self.hm["lpips__raft_nohead"]).mean())
            self.assertLess(abs(delta), 0.001, arm)


class TestDerivedStrataPkg247(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e = pd.read_csv(V2 / "derived_test_evaluation_strata_v2.csv", low_memory=False)

    def test_frozen_hashes(self):
        for p, h in FROZEN.items():
            self.assertEqual(_sha(p), h, str(p))
        man = json.loads((V2 / "split_manifest_v2.json").read_text(encoding="utf-8"))
        self.assertIn(_sha(V2 / "test_triplets_v2.csv"), json.dumps(man))

    def test_bijective_with_frozen_test(self):
        te = pd.read_csv(V2 / "test_triplets_v2.csv", usecols=["triplet_id"])["triplet_id"].astype(str)
        ids = self.e["triplet_id"].astype(str)
        self.assertEqual(ids.duplicated().sum(), 0)
        self.assertEqual(set(ids), set(te))
        self.assertTrue((self.e["split"] == "test").all())

    def test_unseen_and_history_counts(self):
        u = self.e[self.e["is_unseen_episode_visual_diag"].astype(bool)]
        self.assertEqual((len(u), u["clip_id"].nunique(),
                          len(u[["Series_ID", "Episode_ID"]].drop_duplicates())), (523, 39, 8))
        self.assertEqual(self.e[self.e["is_unseen_clip_visual_diag"].astype(bool)]["clip_id"].nunique(), 573)
        # an unseen episode implies every clip in it is unseen
        self.assertTrue(u["is_unseen_clip_visual_diag"].astype(bool).all())
        c4 = self.e["is_in_historical_c4_quantitative_eval"].astype(bool)
        new = self.e["is_new_v2_rescue_not_in_v1"].astype(bool)
        self.assertEqual((int(c4.sum()), int(new.sum())), (8786, 152))
        self.assertFalse((c4 & new).any())
        old = set(pd.read_csv(OLD_TEST, usecols=["triplet_id"])["triplet_id"].astype(str))
        self.assertEqual(set(self.e.loc[c4, "triplet_id"].astype(str)), old)


class TestRescueSpotcheckPkg249(unittest.TestCase):
    def test_train_val_only(self):
        l = pd.read_csv(CAL / "leticia_rescue_spotcheck30.csv")
        self.assertEqual(len(l), 30)
        self.assertEqual(l["triplet_id"].duplicated().sum(), 0)
        self.assertEqual(l["split"].value_counts().to_dict(), {"train": 20, "val": 10})
        te = set(pd.read_csv(V2 / "test_triplets_v2.csv", usecols=["triplet_id"])["triplet_id"].astype(str))
        self.assertEqual(set(l["triplet_id"].astype(str)) & te, set())
        hn = pd.concat([pd.read_csv(V2 / f"{s}_triplets_v2.csv", usecols=["triplet_id", "stratum_v2"],
                                    low_memory=False) for s in ("train", "val")])
        hn_ids = set(hn.loc[hn["stratum_v2"] == "hard_nonlinear", "triplet_id"].astype(str))
        self.assertTrue(set(l["triplet_id"].astype(str)) <= hn_ids)


if __name__ == "__main__":
    unittest.main(verbosity=2)
