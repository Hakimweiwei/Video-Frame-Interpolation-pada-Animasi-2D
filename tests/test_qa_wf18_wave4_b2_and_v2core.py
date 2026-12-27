"""
QA #248 wave 4 (wf#18) - independent read-only checks for pkg#247 (Stage 02-03 v2), pkg#249
(second rater + journal refs), pkg#250 (scripts/vfi_v2) and pkg#246 (stage_c_prep).
Written by Claude1 (QA). No image is decoded into any model context. The CUDA test exists because
tests/test_vfi_v2_modules.py skips the RIFE identity/freeze checks whenever CUDA is visible.
Every inspected file is hashed before and after the module run.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "04_TRIPLETS" / "v2"
PREP = ROOT / "08_VISUAL_COMPARISON" / "stage_c_prep"
CAL = ROOT / "09_FIGURES" / "eda_v2_calib"
CORE = ROOT / "scripts" / "vfi_v2"
REFS = ROOT / "AI_AGENT_GUIDE" / "VERIFIED_JOURNAL_REFERENCES_V2.md"
VAL_MANIFEST = ROOT / "05_PATCHES_384" / "val_1080p" / "val_manifest.csv"
A1_CSV = ROOT / "08_VISUAL_COMPARISON" / "stage_a_gate" / "stage_a_rife_val600.csv"
CENSUS = CAL / "corpus_color_hdr_census.csv"
OLD_SPLIT = ROOT / "04_TRIPLETS" / "split_manifest.json"
OLD_TEST = ROOT / "04_TRIPLETS" / "test_triplets.csv"
PROTECTED = {
    OLD_TEST: "7db0d234535c1ebc1d8284c45401d04c53ff66394e36f95594f6aaede2085a3b",
    ROOT / "model" / "IFNet_HDv3.py": "655b4c772b037967b86c2dd31c8fa3b5323b79dd9a0e0088708d89149bbc8a32",
    ROOT / "model" / "refine.py": "0c5698b4a05b9f6ab551740575c1c35e248e5b1829bab6445186081ebe15f032",
}
WATCHED = sorted(
    [p for d in (V2, PREP, CORE) for p in d.iterdir() if p.is_file()]
    + [CAL / "leticia_second_rater_visual_audit.csv", CAL / "agent_visual_audit_labels.csv", REFS,
       VAL_MANIFEST, A1_CSV, CENSUS, OLD_SPLIT] + list(PROTECTED)
)
_BEFORE: dict = {}
SPLITS = ("train", "val", "test")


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
        raise AssertionError(f"QA wave4 suite mutated files: {changed}")


def _load_v2():
    return {s: pd.read_csv(V2 / f"{s}_triplets_v2.csv", low_memory=False) for s in SPLITS}


# ============================================================================ pkg#247
class TestStage02V2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = _load_v2()
        cls.man = json.loads((V2 / "split_manifest_v2.json").read_text(encoding="utf-8"))
        cls.census = pd.read_csv(CENSUS)

    def test_protected_hashes(self):
        for p, h in PROTECTED.items():
            self.assertEqual(_sha(p), h, str(p))

    def test_counts_and_composition(self):
        n = {s: len(self.d[s]) for s in SPLITS}
        self.assertEqual(n, {"train": 45103, "val": 8935, "test": 8938})
        allv2 = pd.concat(self.d.values())
        self.assertEqual(len(allv2), 62976)
        self.assertEqual(int((allv2["route_v2"] == "retained_clean").sum()), 62157)
        self.assertEqual(int((allv2["stratum_v2"] == "hard_nonlinear").sum()), 819)
        self.assertEqual(allv2["triplet_id"].astype(str).duplicated().sum(), 0)

    def test_no_hdr_clip_in_any_split(self):
        hdr = set(self.census.loc[self.census["color_policy"] == "quarantine_hdr_pq", "clip_id"].astype(str))
        q = set(pd.read_csv(V2 / "hdr_quarantined_clips_v2.csv")["clip_id"].astype(str))
        self.assertEqual(hdr, q)
        self.assertEqual(len(q), 123)
        for s in SPLITS:
            self.assertEqual(set(self.d[s]["clip_id"].astype(str)) & hdr, set(), s)
            self.assertFalse((self.d[s]["color_policy_v2"] == "quarantine_hdr_pq").any(), s)

    def test_franchise_partition_identical_to_v1(self):
        old = json.loads(OLD_SPLIT.read_text(encoding="utf-8"))
        groups = {s: set(self.d[s]["Series_Group_ID"]) for s in SPLITS}
        for s in SPLITS:
            self.assertEqual(groups[s], set(old[s]["groups"]), s)
            self.assertTrue((self.d[s]["split"] == s).all(), s)
        self.assertFalse(groups["train"] & groups["val"] or groups["train"] & groups["test"]
                         or groups["val"] & groups["test"])

    def test_t_pts_open_interval_and_ordered_indices(self):
        for s in SPLITS:
            d = self.d[s]
            self.assertTrue(((d["t_pts"] > 0) & (d["t_pts"] < 1)).all(), s)
            self.assertTrue(((d["idx_A"] < d["idx_B"]) & (d["idx_B"] < d["idx_C"])).all(), s)
            t = (d["pts_b_tick"] - d["pts_a_tick"]) / (d["pts_c_tick"] - d["pts_a_tick"])
            self.assertTrue(np.allclose(t, d["t_pts"], atol=1e-9), s)

    def test_frozen_test_hash_recorded(self):
        blob = json.dumps(self.man)
        self.assertIn(_sha(V2 / "test_triplets_v2.csv"), blob)
        self.assertIn(PROTECTED[OLD_TEST], blob)
        self.assertTrue(self.man.get("frozen"))

    def test_quantiles_train_only(self):
        tr = self.d["train"]
        retained = tr[tr["route_v2"] == "retained_clean"]
        q = self.man["train_sdr_score_quantiles"]["motion_score"]
        # p90 cut for extreme_motion must come from Train SDR only
        p90 = float(np.quantile(retained["motion_score"], 0.90))
        em = tr[tr["stratum_v2"] == "extreme_motion"]["motion_score"]
        self.assertGreaterEqual(float(em.min()), p90 - 1e-6)
        self.assertEqual(len(q), 3)

    def test_rescue_cutoff_zero_fp_on_train(self):
        rc = self.man["rescue_calibration"]
        self.assertEqual(rc["evaluation"]["train"]["fp"], 0)
        chosen = next(r for r in rc["train_grid"] if r["cutoff"] == rc["cutoff"])
        self.assertEqual(chosen["fp"], 0)

    def test_caveat_multi_timestep_still_rare(self):
        """QA note pinned: t != 0.5 remains <1% of Train, so multi-timestep is not yet realised."""
        tr = self.d["train"]
        frac = float((np.abs(tr["t_pts"] - 0.5) > 0.02).mean())
        self.assertLess(frac, 0.01)

    def test_caveat_v2_test_reuses_all_old_test_ids(self):
        """QA note pinned: v2 test is a superset of the diagnosis-exposed v1 test set."""
        old = set(pd.read_csv(OLD_TEST, usecols=["triplet_id"])["triplet_id"].astype(str))
        self.assertTrue(old <= set(self.d["test"]["triplet_id"].astype(str)))


# ============================================================================ pkg#249
class TestSecondRaterAndRefs(unittest.TestCase):
    def test_second_rater_rows(self):
        l2 = pd.read_csv(CAL / "leticia_second_rater_visual_audit.csv")
        self.assertEqual(len(l2), 26)
        self.assertEqual(l2["sample_id"].duplicated().sum(), 0)
        need = ["rater2_global_label", "rater2_local_label", "global_agree", "local_agree"]
        self.assertFalse(l2[need].isna().any().any())
        self.assertTrue(l2["global_agree"].astype(bool).all())
        r1 = pd.read_csv(CAL / "agent_visual_audit_labels.csv").set_index("sample_id")
        for _, row in l2.iterrows():
            self.assertEqual(row["rater1_global_label"], r1.loc[row["sample_id"], "global_label"])
            self.assertEqual(row["rater1_local_label"], r1.loc[row["sample_id"], "local_label"])
            self.assertEqual(bool(row["local_agree"]), row["rater1_local_label"] == row["rater2_local_label"])

    def test_journal_refs_have_doi_or_openalex(self):
        txt = REFS.read_text(encoding="utf-8")
        dois = set(re.findall(r"10\.\d{4,9}/[^\s|)`,;]+", txt))
        self.assertGreaterEqual(len(dois), 20)
        self.assertNotRegex(txt.lower(), r"arxiv\.org/abs")
        self.assertGreaterEqual(len(re.findall(r"\b\d{4}-\d{3}[\dXx]\b", txt)), 15)  # ISSN


# ============================================================================ pkg#250
def _fn(tree, cls, name):
    for n in ast.walk(tree):
        if isinstance(n, ast.ClassDef) and n.name == cls:
            for m in n.body:
                if isinstance(m, ast.FunctionDef) and m.name == name:
                    return m
    raise AssertionError(f"{cls}.{name} not found")


class TestV2CoreStatic(unittest.TestCase):
    BANNED = {"img_b", "gt", "gt_b", "frame_b", "target", "img_gt"}

    def _check(self, file, cls, allowed):
        tree = ast.parse((CORE / file).read_text(encoding="utf-8"))
        fn = _fn(tree, cls, "forward")
        args = [a.arg for a in fn.args.args][1:]
        self.assertEqual(args, allowed)
        names = {n.id.lower() for n in ast.walk(fn) if isinstance(n, ast.Name)}
        self.assertFalse(self.BANNED & names, f"{cls}: {self.BANNED & names}")

    def test_zero_gt_leakage_signatures(self):
        self._check("rife_refine_models.py", "RifeFrozenWithRefineNet", ["img0", "img1", "timestep"])
        self._check("raft_splat_unet.py", "RaftSplatSynthesisNet", ["img_a", "img_c", "t", "precomputed_flow"])

    def test_locked_c3_rules_match_approved_plan(self):
        sys.path.insert(0, str(ROOT / "08_VISUAL_COMPARISON" / "stage_a_gate"))
        sys.path.insert(0, str(ROOT))
        from scripts.vfi_v2.metrics_and_stats_1080p import LOCKED_C3_GATE_RULES, evaluate_locked_c3_gate
        rules = {r["key"]: (r["op"], r["threshold"]) for r in LOCKED_C3_GATE_RULES}
        self.assertEqual(rules["delta_hm_lpips_mean"], ("<=", -0.010))
        self.assertEqual(rules["delta_hm_lpips_ci95_hi_vs_min_pre"], ("<", 0.0))
        self.assertEqual(rules["delta_lm_lpips_mean"], ("<=", 0.003))
        self.assertEqual(rules["delta_lm_psnr_mean"], (">=", -0.15))
        ok = {"delta_hm_lpips_mean": -0.011, "delta_hm_lpips_ci95_hi_vs_min_pre": -0.001,
              "delta_hm_lpips_ci95_hi_vs_nohead": -0.001, "delta_lm_lpips_mean": 0.003,
              "delta_lm_psnr_mean": -0.15}
        self.assertTrue(evaluate_locked_c3_gate(ok)["pass"])
        for k, bad in (("delta_hm_lpips_mean", -0.0099), ("delta_hm_lpips_ci95_hi_vs_min_pre", 0.0),
                       ("delta_lm_lpips_mean", 0.0031), ("delta_lm_psnr_mean", -0.151)):
            self.assertFalse(evaluate_locked_c3_gate({**ok, k: bad})["pass"], k)
        self.assertFalse(evaluate_locked_c3_gate({k: v for k, v in ok.items() if k != "delta_lm_psnr_mean"})["pass"])

    def test_manifest_bijection_hard_fails(self):
        sys.path.insert(0, str(ROOT / "08_VISUAL_COMPARISON" / "stage_a_gate"))
        from scripts.vfi_v2.metrics_and_stats_1080p import verify_manifest_bijection
        man = pd.DataFrame({"triplet_id": ["a", "b", "c"]})
        verify_manifest_bijection(man, ["c", "a", "b"])
        for bad in (["a", "b"], ["a", "b", "c", "d"], ["a", "b", "b", "c"]):
            with self.assertRaises(ValueError):
                verify_manifest_bijection(man, bad)

    def test_adamw_1d_no_decay(self):
        import torch
        from scripts.vfi_v2.losses_and_ema import build_adamw_no_decay_1d
        m = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.BatchNorm2d(4), torch.nn.Linear(4, 2))
        m[2].weight.requires_grad_(False)
        opt = build_adamw_no_decay_1d(m, lr=1e-3, weight_decay=0.05)
        for g in opt.param_groups:
            for p in g["params"]:
                self.assertTrue(p.requires_grad)
                if p.ndim < 2:
                    self.assertEqual(g["weight_decay"], 0.0)
                else:
                    self.assertGreater(g["weight_decay"], 0.0)

    def test_blind_key_isolation(self):
        from scripts.vfi_v2.blind_ab_packager import build_blind_ab_package, model_is_option_2
        with tempfile.TemporaryDirectory() as td:
            rater = Path(td) / "rater"
            with self.assertRaises(ValueError):
                build_blind_ab_package([], rater, rater / "key.json", seed=1)
            with self.assertRaises(ValueError):
                build_blind_ab_package([], rater, rater / "sub" / "key.json", seed=1)
        flips = [model_is_option_2(f"u{i}", 7) for i in range(200)]
        self.assertTrue(60 < sum(flips) < 140)
        self.assertEqual(flips, [model_is_option_2(f"u{i}", 7) for i in range(200)])

    def test_ab_packager_candidate_vs_baseline_roundtrip(self):
        """Former caveat (model vs held) closed in wave#274: options must be candidate vs baseline,
        legacy model/held units rejected, and unblinding must map ratings to the right method."""
        import csv
        import shutil
        from scripts.vfi_v2 import blind_ab_packager as P
        self.assertEqual(tuple(P.METHODS), ("candidate", "baseline"))
        self.assertEqual(P.select_best_pretrained_baseline({"pre_s10": 0.30, "pre_s05": 0.31}), "pre_s10")
        self.assertEqual(P.select_best_pretrained_baseline({"pre_s10": 0.31, "pre_s05": 0.30}), "pre_s05")
        plan = P.held_slot_plan(7, [0, 3, 6])
        self.assertEqual([round(p["t"], 6) for p in plan], [round(1 / 3, 6), round(2 / 3, 6)] * 2)
        if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
            self.skipTest("ffmpeg/ffprobe missing")
        rng = np.random.default_rng(0)
        units = [{"unit_id": f"u{i}",
                  "candidate": rng.integers(0, 255, (4, 32, 32, 3), dtype=np.uint8),
                  "baseline": rng.integers(0, 255, (4, 32, 32, 3), dtype=np.uint8)} for i in range(4)]
        with tempfile.TemporaryDirectory() as td:
            rater, key = Path(td) / "rater", Path(td) / "sealed" / "key.json"
            with self.assertRaises(ValueError):
                P.build_blind_ab_package([{"unit_id": "x", "model": units[0]["candidate"],
                                           "held": units[0]["baseline"]}], rater, key, seed=3, crf=0)
            P.build_blind_ab_package(units, rater, key, seed=3, crf=0)
            sheet = rater / "rating_sheet.csv"
            with sheet.open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertNotIn("candidate", sheet.read_text(encoding="utf-8"))
            # rate the option that holds the candidate for u0,u1; tie for u2; baseline for u3
            for r in rows:
                cand2 = P.candidate_is_option_2(r["unit_id"], 3)
                cand_opt, base_opt = ("Option_2", "Option_1") if cand2 else ("Option_1", "Option_2")
                r["rating"] = {"u0": cand_opt, "u1": cand_opt, "u2": "Tie", "u3": base_opt}[r["unit_id"]]
            with sheet.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            res = P.unblind_ratings(sheet, key)
            self.assertEqual((res["wins_candidate"], res["wins_baseline"], res["ties"]), (2, 1, 1))
            self.assertTrue(res["net_preference_positive"])
            key.write_bytes(key.read_bytes() + b" ")
            with self.assertRaises(ValueError):
                P.unblind_ratings(sheet, key)


@unittest.skipUnless(__import__("torch").cuda.is_available(), "no CUDA")
class TestRifeOnActiveDevice(unittest.TestCase):
    """Covers the checks test_vfi_v2_modules.py skips when CUDA is visible."""

    def test_step0_identity_and_frozen_ifnet_on_cuda(self):
        import torch
        sys.path.insert(0, str(ROOT))
        import scripts.config as config
        from scripts.vfi_v2.rife_refine_models import (RifeFrozenWithRefineNet, check_flownet_frozen,
                                                      load_rife_flownet, unet_zero_init_ok)
        # Real frames + deterministic cuDNN: on random-noise input IFNet itself is not
        # run-to-run reproducible under non-deterministic cuDNN (QA observation).
        config.set_seed(config.SEED, deterministic=True)
        dev = torch.device("cuda")
        with np.load(PREP / "pilot_sdr600_part0.npz", allow_pickle=False) as z:
            ra, rc = z["rgb_a"][:2, :512, :512].copy(), z["rgb_c"][:2, :512, :512].copy()
        a = torch.from_numpy(ra).permute(0, 3, 1, 2).float().div(255).to(dev)
        c = torch.from_numpy(rc).permute(0, 3, 1, 2).float().div(255).to(dev)
        t = torch.tensor([0.5, 0.33], device=dev)
        for scale in ("1.0", "0.5"):
            fn = load_rife_flownet(config.PRETRAINED_DIR, dev)
            m = RifeFrozenWithRefineNet(fn, scale=scale).to(dev).train()
            self.assertTrue(unet_zero_init_ok(m))
            out = m(a, c, t)
            base = m.base_only(a, c, t)
            self.assertEqual(float((out - base).abs().max()), 0.0, scale)
            out.mean().backward()
            st = check_flownet_frozen(m)
            self.assertEqual(st["flownet_trainable_params"], 0)
            self.assertTrue(st["ifnet_all_grads_none"])
            self.assertTrue(st["flownet_mode_eval"])
            g = m.unet.conv.weight.grad
            self.assertIsNotNone(g)
            self.assertTrue(bool(torch.isfinite(g).all()))
            self.assertLess(torch.cuda.max_memory_allocated() / 2**20, 8192.0)
            del m, fn, out, base
            torch.cuda.empty_cache()


# ============================================================================ pkg#246
class TestStageCPrep(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = json.loads((PREP / "stage_c_prep_summary.json").read_text(encoding="utf-8"))
        cls.p = pd.read_csv(PREP / "pilot_train_sdr600_manifest.csv")

    def test_val600_nohead_bijection(self):
        v = pd.read_csv(PREP / "val600_raft_splat_nohead.csv")
        ids = v["triplet_id"].astype(str)
        self.assertEqual(ids.duplicated().sum(), 0)
        self.assertEqual(set(ids), set(pd.read_csv(VAL_MANIFEST)["triplet_id"].astype(str)))
        self.assertEqual(set(ids), set(pd.read_csv(A1_CSV)["triplet_id"].astype(str)))
        self.assertFalse(v.select_dtypes("number").isna().any().any())
        self.assertFalse(self.s["part1_val600_raft_nohead"]["gt_b_access_during_inference"])
        self.assertLess(self.s["part1_val600_raft_nohead"]["peak_allocated_mib"], 8192.0)

    def test_pilot_manifest_train_sdr_balanced(self):
        p = self.p
        self.assertEqual(len(p), 600)
        self.assertEqual(p["triplet_id"].duplicated().sum(), 0)
        vc = p["Series_Group_ID"].value_counts()
        self.assertEqual(len(vc), 10)
        self.assertTrue((vc == 60).all())
        old = json.loads(OLD_SPLIT.read_text(encoding="utf-8"))
        self.assertTrue(set(vc.index) <= set(old["train"]["groups"]))
        hdr = set(pd.read_csv(CENSUS).query("color_policy == 'quarantine_hdr_pq'")["clip_id"])
        self.assertEqual(set(p["clip_id"]) & hdr, set())
        tr = pd.read_csv(V2 / "train_triplets_v2.csv", usecols=["triplet_id", "idx_A", "idx_B", "idx_C"])
        m = p.merge(tr, on="triplet_id", suffixes=("", "_v2"))
        self.assertEqual(len(m), 600)
        for k in ("idx_A", "idx_B", "idx_C"):
            self.assertTrue((m[k] == m[f"{k}_v2"]).all(), k)

    def test_shards_size_and_ids(self):
        ids = []
        for i in range(4):
            f = PREP / f"pilot_sdr600_part{i}.npz"
            self.assertLess(f.stat().st_size, 250 * 2**20, f.name)
            with zipfile.ZipFile(f) as z:
                names = {n.filename for n in z.infolist()}
            self.assertTrue({"triplet_id.npy", "rgb_a.npy", "rgb_b.npy", "rgb_c.npy",
                             "flow_ac.npy", "flow_ca.npy", "timestep.npy"} <= names)
            with np.load(f, allow_pickle=False) as z:
                tid = [str(x) for x in z["triplet_id"]]
                self.assertEqual(z["rgb_a"].shape[1:], (576, 576, 3))
                self.assertEqual(z["rgb_a"].dtype, np.uint8)
                self.assertEqual(z["flow_ac"].shape[0], len(tid))
            ids += tid
        self.assertEqual(len(ids), 600)
        self.assertEqual(set(ids), set(self.p["triplet_id"].astype(str)))

    def test_gpu_peaks_within_budget(self):
        part3 = self.s["part3_gpu_checkpoint_verification"]
        peaks = [v for k, v in _walk(part3) if k.endswith("peak_allocated_mib")]
        self.assertGreaterEqual(len(peaks), 3)
        self.assertTrue(all(0 < x < 8192.0 for x in peaks))


def _walk(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _walk(v, f"{path}.{k}")
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        yield path, o


if __name__ == "__main__":
    unittest.main(verbosity=2)
