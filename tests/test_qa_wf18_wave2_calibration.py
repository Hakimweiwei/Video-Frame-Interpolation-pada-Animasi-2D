"""
QA #248 wave 2 (wf#18) - independent, read-only checks for pkg#246 wave 2 (stage_ab_calib) and
pkg#247 wave 2 (eda_v2_calib). Written by Claude1 (QA). CPU-only, no torch, images are checked
only through PIL headers (never decoded into a model context). All inspected files are hashed in
setUpModule and must be byte-identical in tearDownModule.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AB = ROOT / "08_VISUAL_COMPARISON" / "stage_ab_calib"
BC = ROOT / "09_FIGURES" / "eda_v2_calib"
B1 = ROOT / "09_FIGURES" / "eda_v2"
A_DIR = ROOT / "08_VISUAL_COMPARISON" / "stage_a_gate"
GATE0_CSV = ROOT / "08_VISUAL_COMPARISON" / "gate0_flow_teacher_audit" / "gate0_per_triplet.csv"
SPLIT_MANIFEST = ROOT / "04_TRIPLETS" / "split_manifest.json"
META = ROOT / "02_CLIPS_APPROVED" / "metadata.csv"

PROTECTED = {
    ROOT / "04_TRIPLETS" / "test_triplets.csv":
        "7db0d234535c1ebc1d8284c45401d04c53ff66394e36f95594f6aaede2085a3b",
    ROOT / "model" / "IFNet_HDv3.py":
        "655b4c772b037967b86c2dd31c8fa3b5323b79dd9a0e0088708d89149bbc8a32",
    ROOT / "model" / "refine.py":
        "0c5698b4a05b9f6ab551740575c1c35e248e5b1829bab6445186081ebe15f032",
}
WATCHED = sorted(
    [p for d in (AB, BC, B1, A_DIR) for p in d.iterdir() if p.is_file()]
    + list(PROTECTED) + [GATE0_CSV, SPLIT_MANIFEST, META,
                         ROOT / "scripts" / "02b_hdr_census_and_threshold_calibration.py"]
)
_BEFORE: dict = {}
BUDGET = 8192.0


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
        raise AssertionError(f"QA wave2 suite mutated files: {changed}")


class TestProtected(unittest.TestCase):
    def test_protected_hashes(self):
        for p, h in PROTECTED.items():
            self.assertEqual(_sha(p), h, str(p))


class TestHdrCensus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = pd.read_csv(BC / "corpus_color_hdr_census.csv")
        cls.spec = json.loads((BC / "stage02_v2_calibrated_spec.json").read_text(encoding="utf-8"))

    def test_census_is_bijective_with_approved_metadata(self):
        meta_ids = set(pd.read_csv(META, usecols=["clip_id"])["clip_id"].astype(str))
        ids = self.c["clip_id"].astype(str)
        self.assertEqual(len(ids), 5303)
        self.assertEqual(ids.duplicated().sum(), 0)
        self.assertEqual(set(ids), meta_ids)
        self.assertTrue((self.c["status"] == "ok").all())

    def test_policy_counts_match_spec(self):
        vc = self.c["color_policy"].value_counts().to_dict()
        self.assertEqual(vc, {"sdr_bt709_assumed": 3232, "sdr_bt709_explicit": 1948, "quarantine_hdr_pq": 123})
        self.assertEqual(self.spec["census"]["policies"], vc)

    def test_policy_rule_recomputed(self):
        hdr = (self.c["color_transfer"].astype(str).isin(["smpte2084", "arib-std-b67"])
               | self.c["color_primaries"].astype(str).str.startswith("bt2020")
               | self.c["color_space"].astype(str).str.startswith("bt2020"))
        self.assertTrue((hdr == (self.c["color_policy"] == "quarantine_hdr_pq")).all())

    def test_hdr_only_in_train_and_split_matches_franchise(self):
        sm = json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))
        g2s = {g: s for s in ("train", "val", "test") for g in sm[s]["groups"]}
        self.assertTrue((self.c["franchise"].map(g2s) == self.c["split"]).all())
        q = self.c[self.c["color_policy"] == "quarantine_hdr_pq"]
        self.assertEqual(set(q["split"]), {"train"})


class TestCalibrationLeakage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = json.loads((BC / "stage02_v2_calibrated_spec.json").read_text(encoding="utf-8"))
        cls.lab = pd.read_csv(BC / "agent_visual_audit_labels.csv")

    def test_labels_unique_and_from_b1_sample(self):
        ids = self.lab["sample_id"].astype(str)
        self.assertEqual(ids.duplicated().sum(), 0)
        b1 = set(pd.read_csv(B1 / "sample_audit_metrics.csv")["sample_id"].astype(str))
        self.assertTrue(set(ids) <= b1)

    def test_global_train_grid_uses_only_train_labels(self):
        tr = self.lab[(self.lab["split"] == "train")]
        n_train_labelled = int(tr["global_label"].isin(["positive", "negative"]).sum())
        for row in self.spec["global"]["train_grid"]:
            self.assertLessEqual(row["n_scored"], n_train_labelled)
            self.assertEqual(row["tp"] + row["fp"] + row["tn"] + row["fn"], row["n_scored"])
        pos_train = int((tr["global_label"] == "positive").sum())
        best = self.spec["global"]["diagnostic_train"]
        self.assertLessEqual(best["tp"] + best["fn"], pos_train)

    def test_held_out_reported_separately(self):
        ho = self.spec["global"]["held_out"]
        self.assertEqual(set(ho), {"val", "test"})
        for s, rec in ho.items():
            n = int(self.lab[(self.lab["split"] == s)]["global_label"].isin(["positive", "negative"]).sum())
            self.assertLessEqual(rec["n_scored"], n, s)

    def test_thresholds_null_review_only(self):
        for k in ("global", "local"):
            self.assertIsNone(self.spec[k]["threshold"])
            self.assertEqual(self.spec[k]["status"], "review_only")

    def test_caveat_train_positive_count_is_tiny(self):
        """QA note pinned: only 2 train global positives exist -> no threshold is estimable."""
        tr = self.lab[self.lab["split"] == "train"]
        self.assertLessEqual(int((tr["global_label"] == "positive").sum()), 2)


class TestDenseFlow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = pd.read_csv(AB / "b1_300_raft_dense_flow_metrics.csv")
        cls.b1 = pd.read_csv(B1 / "sample_audit_metrics.csv")
        cls.s = json.loads((AB / "stage_ab_calib_summary.json").read_text(encoding="utf-8"))

    def test_exact_bijection_300(self):
        ids = self.d["sample_id"].astype(str)
        self.assertEqual(ids.duplicated().sum(), 0)
        self.assertEqual(set(ids), set(self.b1["sample_id"].astype(str)))
        m = self.d.merge(self.b1[["sample_id", "group", "split"]], on="sample_id", suffixes=("", "_b1"))
        self.assertTrue((m["group"] == m["group_b1"]).all())
        self.assertTrue((m["split"] == m["split_b1"]).all())

    def test_fg_coverage_and_fallback_disclosed(self):
        self.assertEqual(int(self.d["ac_fg_p95_px"].notna().sum()), 300)
        acc = self.d[self.d["group"] == "rej_nonlinear_accel"]
        self.assertEqual(int(acc["ac_fg_p95_px"].notna().sum()), 50)
        modes = set(self.d["ac_fg_mask_mode"].dropna())
        self.assertTrue(modes <= {"strict_fg", "top5_active_fallback"}, modes)

    def test_values_finite_and_physical(self):
        for c in ("ac_fg_p95_px", "ac_dense_p95_px"):
            self.assertTrue((self.d[c] >= 0).all(), c)
        for c in ("ab_valid_fb_pct", "bc_valid_fb_pct", "ac_valid_fb_pct", "ac_crop512_escape_pct"):
            v = self.d[c].dropna()
            self.assertTrue(((v >= 0) & (v <= 100)).all(), c)
        cos = self.d["flow_dir_cos_median_ab_bc"].dropna()
        self.assertTrue(((cos >= -1.0001) & (cos <= 1.0001)).all())

    def test_train_sdr_quantile_recomputed(self):
        tr = self.d[(self.d["split"] == "train") & self.d["sdr_screen_eligible"].astype(bool)]
        self.assertEqual(len(tr), 174)
        acc = tr[tr["group"] == "rej_nonlinear_accel"]["ac_fg_p95_px"]
        self.assertEqual(len(acc), 29)
        self.assertAlmostEqual(float(acc.median()), 195.1, delta=0.1)


class TestTelemetryAndFp32(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = json.loads((AB / "stage_ab_calib_summary.json").read_text(encoding="utf-8"))
        cls.f = pd.read_csv(AB / "fp32_gmflow_vs_raft_val30.csv")

    def test_qa3_s10_refinenet(self):
        q = self.s["qa3_rife_s10_refinenet_telemetry"]
        inf = q["rife_s10_frozen_plus_refinenet_infer_1080p_fp32"]
        tr = q["rife_s10_frozen_plus_refinenet_train_1step_b4_512_fp16"]
        self.assertEqual(inf["step0_zero_init_max_abs_diff_vs_base_rife_s10"], 0.0)
        self.assertEqual(inf["pad_factor"], 128)
        self.assertEqual(list(inf["scale_list"]), [16, 8, 4, 2, 1])
        for rec in (inf, tr, q["rife_pre_s10_infer_1080p_fp32"]):
            self.assertTrue(0 < rec["peak_allocated_mib"] < BUDGET)
            self.assertEqual(rec["fits_8192_mib_budget"], rec["peak_allocated_mib"] < BUDGET)
        self.assertTrue(tr["ifnet_all_grads_none"])
        self.assertTrue(tr["refinenet_grads_finite"])
        self.assertTrue(tr["loss_finite"])

    def test_qa4_ids_disjoint_and_subset(self):
        ids = self.f["triplet_id"].astype(str)
        self.assertEqual(len(ids), 30)
        self.assertEqual(ids.duplicated().sum(), 0)
        self.assertEqual(int(self.f["is_high_motion"].astype(bool).sum()), 20)
        a2 = set(pd.read_csv(A_DIR / "stage_a_global_blind_val.csv")["triplet_id"].astype(str))
        self.assertTrue(set(ids) <= a2)
        g0 = set(pd.read_csv(GATE0_CSV)["triplet_id"].astype(str))
        self.assertEqual(set(ids) & g0, set())

    def test_qa4_direction_recomputed(self):
        for m in ("ssim", "dists", "lpips"):
            diff = (self.f[f"{m}_gmflow_fp32"] - self.f[f"{m}_raft_fp32"]).mean()
            self.assertTrue(math.isfinite(diff))
            if m == "ssim":
                self.assertLess(diff, 0)
            else:
                self.assertGreater(diff, 0)

    def test_qa4_no_gt_b_in_blind_path(self):
        src = (AB / "run_gpu_flow_and_s10_telemetry.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        banned = {"img_b", "gt_b", "frame_b"}
        for fn in ast.walk(tree):
            if isinstance(fn, ast.FunctionDef) and ("splat" in fn.name or "blind" in fn.name):
                args = {a.arg.lower() for a in fn.args.args + fn.args.kwonlyargs}
                self.assertFalse(banned & args, f"{fn.name}: {args}")


class TestImagesHeaderOnly(unittest.TestCase):
    def test_png_header_valid(self):
        from PIL import Image
        p = BC / "zoom_panels_clean7_and_hold19.png"
        with Image.open(p) as im:
            self.assertEqual(im.format, "PNG")
            w, h = im.size
        self.assertGreater(w * h, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
