"""
QA #248 wave 8 (wf#18) - independent read-only checks for Stage C2-RIFE + sealed blind A/B (pkg#246).
Written by Claude1 (QA). No image/video frame is decoded; MP4s are checked via ffprobe only.
The sealed keys are read only to verify hashes and absence of leaks; their mapping is never printed.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
C2 = ROOT / "08_VISUAL_COMPARISON" / "stage_c2_rife_ablation"
VAL_MANIFEST = ROOT / "05_PATCHES_384" / "val_1080p" / "val_manifest.csv"
WATCHED = sorted([p for p in C2.rglob("*") if p.is_file() and "__pycache__" not in p.parts] + [VAL_MANIFEST])
_BEFORE: dict = {}
SCEN = {"native_24_to_48": ("N24", 95), "held_frame_infill": ("HLD", 48)}
R3 = "R3_adaptive_joint_rife"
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
        raise AssertionError(f"QA wave8 suite mutated files: {changed}")


class TestC2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = json.loads((C2 / "stage_c2_summary.json").read_text(encoding="utf-8"))
        cls.d = pd.read_csv(C2 / "stage_c2_val600_metrics.csv")
        cls.hm = cls.d[cls.d["is_high_motion"].astype(bool)]
        cls.lm = cls.d[~cls.d["is_high_motion"].astype(bool)]

    # (1) clean pool + routing
    def test_clean_pool_and_routing_train_only(self):
        s0 = self.s["substage0_clean_pool_and_routing"]
        cp, rc = s0["clean_pool"], s0["routing_calibration"]
        self.assertEqual(cp["clean_pool_n"], 730)
        self.assertEqual(cp["raw_total_crops"] - cp["dropped_motion_asymmetry"], 730)
        self.assertEqual((cp["motion_asymmetry_count"], cp["hdr_count"]), (0, 0))
        self.assertAlmostEqual(cp["n_multit_t_neq_05"] / cp["clean_pool_n"] * 100, cp["multit_share_pct"], places=2)
        self.assertGreaterEqual(cp["multit_share_pct"], 15.0)
        self.assertTrue(rc["zero_val_test_access"])
        self.assertTrue(rc["calibration_split"].startswith("train_only"))
        self.assertAlmostEqual(rc["tau_route_px"], max(120.0, rc["non_hm_p95_px"]), places=3)
        self.assertAlmostEqual(rc["tau_route_px"], 130.512, places=3)
        # routing decision in eval must follow the fixed tau on the input-only probe
        routed = self.d["r3_coarse_flow_p95_px"] > rc["tau_route_px"]
        self.assertTrue((routed == self.d["r3_routed_s05"].astype(bool)).all())

    # (2) overfit diagnostic + runs
    def test_overfit_and_runs(self):
        o = json.loads((C2 / "overfit_1batch_diagnostic.json").read_text(encoding="utf-8"))
        self.assertTrue(o["cudnn_deterministic"])
        runs = o["runs"]
        for arch in ("R1", "G1"):
            o0 = [v for v in runs.values() if v["arch"] == arch and v["recipe"] == "O0"][0]
            o1 = [v for v in runs.values() if v["arch"] == arch and v["recipe"] == "O1"][0]
            self.assertLess(o1["dists_step200"] - o1["dists_base"], o0["dists_step200"] - o0["dists_base"], arch)
        tr = self.s["substage2_5runs_training"]
        self.assertEqual(tr["n_runs_completed"], 5)
        self.assertEqual(len(tr["runs"]), 5)
        for k, r in tr["runs"].items():
            self.assertTrue(r["cudnn_deterministic"], k)
            self.assertLess(r["peak_allocated_mib"], 8192.0, k)
        pt = C2 / "stage_c2_heads_5runs.pt"
        self.assertLess(pt.stat().st_size, 150 * 2**20)
        self.assertEqual(pt.stat().st_size, tr["heads_file_bytes"])
        self.assertEqual({k for k in tr["runs"] if k.startswith(R3)}, {f"{R3}__seed{s}" for s in SEEDS})

    # (3) bijection, no-head wiring, C3 recompute
    def test_val600_bijection(self):
        ids = self.d["triplet_id"].astype(str)
        self.assertEqual(ids.duplicated().sum(), 0)
        self.assertEqual(set(ids), set(pd.read_csv(VAL_MANIFEST)["triplet_id"].astype(str)))
        self.assertEqual(int(self.d["is_extreme_motion_400px"].astype(bool).sum()), 47)
        self.assertFalse(self.d.select_dtypes("number").isna().any().any())

    def test_nohead_wiring_fixed(self):
        g = self.s["substage3_val600_eval_and_c3_gate"]
        self.assertEqual(g["paired_nohead_map"], {"R1b_s10_frozen_optfixed": "pre_s10",
                                                  R3: "pre_adaptive_nohead",
                                                  "G1b_raft_splat_optfixed": "raft_nohead"})
        # pre_adaptive_nohead must equal pre_s10 wherever routing did not switch to s=0.5
        nr = ~self.d["r3_routed_s05"].astype(bool)
        self.assertTrue(np.allclose(self.d.loc[nr, "lpips__pre_adaptive_nohead"], self.d.loc[nr, "lpips__pre_s10"]))
        r = self.d["r3_routed_s05"].astype(bool)
        self.assertTrue(np.allclose(self.d.loc[r, "lpips__pre_adaptive_nohead"], self.d.loc[r, "lpips__pre_s05"]))

    def test_c3_recomputed(self):
        sys.path.insert(0, str(ROOT / "08_VISUAL_COMPARISON" / "stage_a_gate"))
        sys.path.insert(0, str(ROOT))
        from scripts.vfi_v2.metrics_and_stats_1080p import evaluate_locked_c3_gate
        g = self.s["substage3_val600_eval_and_c3_gate"]
        self.assertEqual(g["best_pretrained_hm_tag"], "pre_s10")
        m_hm = np.mean([self.hm[f"lpips__{R3}__seed{s}"] for s in SEEDS], axis=0)
        m_lm = np.mean([self.lm[f"lpips__{R3}__seed{s}"] for s in SEEDS], axis=0)
        m_lp = np.mean([self.lm[f"psnr__{R3}__seed{s}"] for s in SEEDS], axis=0)
        inp = g["winner_3seed_locked_c3"]["inputs_mean3"]
        self.assertAlmostEqual(inp["delta_hm_lpips_mean"], float((m_hm - self.hm["lpips__pre_s10"]).mean()), places=7)
        self.assertAlmostEqual(inp["delta_lm_lpips_mean"], float((m_lm - self.lm["lpips__pre_s10"]).mean()), places=7)
        self.assertAlmostEqual(inp["delta_lm_psnr_mean"], float((m_lp - self.lm["psnr__pre_s10"]).mean()), places=6)
        self.assertFalse(evaluate_locked_c3_gate(inp)["pass"])
        self.assertFalse(g["winner_3seed_locked_c3"]["locked_c3_mean3"]["pass"])

    def test_caveat_routing_alone_explains_most_of_r3_gain(self):
        """QA note pinned: the untrained routing control already gives most of R3's HM-LPIPS gain."""
        m_hm = np.mean([self.hm[f"lpips__{R3}__seed{s}"] for s in SEEDS], axis=0)
        total = float((m_hm - self.hm["lpips__pre_s10"]).mean())
        routing_only = float((self.hm["lpips__pre_adaptive_nohead"] - self.hm["lpips__pre_s10"]).mean())
        self.assertLess(total, 0)
        self.assertGreater(routing_only / total, 0.5)

    # (4) blind A/B integrity
    def test_blind_ab_packages(self):
        pk = self.s["substage4_blind_ab_packages"]
        self.assertEqual(pk["baseline_name"], "pre_s10")
        self.assertEqual(pk["candidate_name"], f"{R3}__seed{self.s['substage3_val600_eval_and_c3_gate']['winner_median_seed']}")
        ffprobe = shutil.which("ffprobe")
        for scen, (prefix, nframes) in SCEN.items():
            rdir = C2 / f"rater_{scen}"
            with (rdir / "rating_sheet.csv").open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["unit_id"] for r in rows], [f"{prefix}_{i:02d}" for i in range(1, 6)])
            self.assertTrue(all(r["rating"] == "" for r in rows), scen)
            self.assertNotIn("candidate", (rdir / "rating_sheet.csv").read_text(encoding="utf-8"))
            mp4s = sorted((rdir / "videos").glob("*.mp4"))
            self.assertEqual(len(mp4s), 10, scen)
            for v in mp4s:
                self.assertGreater(v.stat().st_size, 10_000, v.name)
                if ffprobe:
                    out = subprocess.run([ffprobe, "-v", "error", "-count_packets", "-select_streams", "v:0",
                                          "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(v)],
                                         capture_output=True, text=True, stdin=subprocess.DEVNULL, check=True)
                    self.assertEqual(int(out.stdout.strip()), nframes, v.name)
            key = C2 / "sealed_keys" / f"blind_key_{scen}.json"
            digest = _sha(key)
            self.assertEqual(digest, (key.parent / (key.name + ".sha256")).read_text(encoding="utf-8").strip())
            self.assertEqual(digest, pk[scen]["key_sha256"])
            self.assertFalse(key.resolve().is_relative_to(rdir.resolve()))

    def test_no_key_mapping_leak(self):
        texts = {p.name: p.read_text(encoding="utf-8") for p in
                 (C2 / "STAGE_C2_RIFE_REPORT.md", C2 / "stage_c2_summary.json")}
        pat = re.compile(r"Option_[12]\W{0,6}(candidate|baseline|finetuned|pretrained|pre_s10|R3)", re.I)
        pat2 = re.compile(r"(candidate|baseline)\W{0,6}Option_[12]", re.I)
        for name, t in texts.items():
            self.assertIsNone(pat.search(t), name)
            self.assertIsNone(pat2.search(t), name)
            self.assertNotIn("candidate_is_option_2", t, name)
        for scen in SCEN:
            self.assertNotIn("units", self.s["substage4_blind_ab_packages"][scen].get("key_units", {}))


if __name__ == "__main__":
    unittest.main(verbosity=2)
