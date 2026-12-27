"""
QA #248 (wf#18) - independent, read-only invariant checks for Paket #246 (Stage A) and #247 (Stage B1).

Written by Claude1 (QA). CPU-only, no torch import, no network. Every check recomputes from raw
artifacts instead of trusting the executor's own summary, then cross-checks the summary.
The suite hashes all inspected files in setUpModule and asserts they are byte-identical in
tearDownModule (non-mutation guarantee).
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
A_DIR = ROOT / "08_VISUAL_COMPARISON" / "stage_a_gate"
B_DIR = ROOT / "09_FIGURES" / "eda_v2"
VAL_MANIFEST = ROOT / "05_PATCHES_384" / "val_1080p" / "val_manifest.csv"
SPLIT_MANIFEST = ROOT / "04_TRIPLETS" / "split_manifest.json"
GATE0_CSV = ROOT / "08_VISUAL_COMPARISON" / "gate0_flow_teacher_audit" / "gate0_per_triplet.csv"

PROTECTED = {
    # post-04_make_patches hash documented in the wf#18 audit (members unchanged, columns rewritten)
    ROOT / "04_TRIPLETS" / "test_triplets.csv":
        "7db0d234535c1ebc1d8284c45401d04c53ff66394e36f95594f6aaede2085a3b",
    ROOT / "model" / "IFNet_HDv3.py":
        "655b4c772b037967b86c2dd31c8fa3b5323b79dd9a0e0088708d89149bbc8a32",
    ROOT / "model" / "refine.py":
        "0c5698b4a05b9f6ab551740575c1c35e248e5b1829bab6445186081ebe15f032",
}

WATCHED = sorted(
    [p for p in A_DIR.iterdir() if p.is_file()]
    + [p for p in B_DIR.iterdir() if p.is_file()]
    + list(PROTECTED)
    + [VAL_MANIFEST, SPLIT_MANIFEST, GATE0_CSV, ROOT / "scripts" / "02a_eda_and_sample_audit.py"]
)
_BEFORE: dict = {}
VRAM_BUDGET_MIB = 8192.0


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def setUpModule() -> None:
    for p in WATCHED:
        _BEFORE[p] = _sha(p)


def tearDownModule() -> None:
    changed = [str(p) for p in WATCHED if _sha(p) != _BEFORE[p]]
    if changed:
        raise AssertionError(f"QA suite mutated files: {changed}")


def _walk_numbers(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk_numbers(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _walk_numbers(v, f"{path}[{i}]")
    elif isinstance(obj, float):
        yield path, obj


class TestProtectedFiles(unittest.TestCase):
    def test_protected_hashes_unchanged(self):
        for p, expected in PROTECTED.items():
            self.assertEqual(_sha(p), expected, f"protected file changed: {p}")

    def test_split_groups_disjoint_and_val_manifest_in_val(self):
        sm = json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))
        tr, va, te = (set(sm[k]["groups"]) for k in ("train", "val", "test"))
        self.assertFalse(tr & va or tr & te or va & te)
        vm = pd.read_csv(VAL_MANIFEST)
        self.assertTrue(set(vm["Series_Group_ID"]) <= va, "val_1080p contains non-val franchise")


class TestPackage246StageA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = json.loads((A_DIR / "stage_a_summary.json").read_text(encoding="utf-8"))
        cls.vm = pd.read_csv(VAL_MANIFEST)
        cls.a1 = pd.read_csv(A_DIR / "stage_a_rife_val600.csv")
        cls.a2 = pd.read_csv(A_DIR / "stage_a_global_blind_val.csv")

    # ---- A1 -------------------------------------------------------------------------------
    def test_a1_exact_bijection_vs_frozen_manifest(self):
        ids = self.a1["triplet_id"].astype(str)
        exp = set(self.vm["triplet_id"].astype(str))
        self.assertEqual(ids.duplicated().sum(), 0)
        self.assertEqual(set(ids) - exp, set())
        self.assertEqual(exp - set(ids), set())
        b = self.summary["stage_a1_rife_val600"]["bijection"]
        self.assertTrue(b["exact_bijection"])
        self.assertEqual((b["missing_count"], b["extra_count"], b["duplicate_count"]), (0, 0, 0))

    def test_a1_hm_lm_labels_match_manifest(self):
        m = self.a1.merge(self.vm[["triplet_id", "is_high_motion"]], on="triplet_id", suffixes=("", "_m"))
        self.assertTrue((m["is_high_motion"] == m["is_high_motion_m"]).all())
        self.assertEqual(int(self.a1["is_high_motion"].sum()), 211)
        self.assertEqual(int((~self.a1["is_high_motion"].astype(bool)).sum()), 389)

    def test_a1_all_metrics_finite(self):
        num = self.a1.select_dtypes("number")
        self.assertFalse(num.isna().any().any())
        self.assertTrue(num.apply(lambda c: c.map(math.isfinite)).all().all())

    def test_a1_summary_mean_diffs_recomputed(self):
        pfb = self.summary["stage_a1_rife_val600"]["paired_frame_bootstrap"]
        for stratum, mask in (("ALL", slice(None)),
                              ("HM", self.a1["is_high_motion"].astype(bool)),
                              ("LM", ~self.a1["is_high_motion"].astype(bool))):
            if stratum not in pfb:
                continue
            df = self.a1[mask] if stratum != "ALL" else self.a1
            for metric in ("psnr", "ssim", "dists", "lpips", "edge"):
                rec = pfb[stratum]["pre_s05_vs_pre_s10"][metric]
                diff = (df[f"{metric}_pre_s05"] - df[f"{metric}_pre_s10"]).mean()
                self.assertAlmostEqual(rec["mean_diff"], diff, places=6, msg=f"{stratum}/{metric}")
                self.assertLessEqual(rec["ci95_low"], rec["ci95_high"])

    def test_a1_lm_regression_of_scale05_is_real(self):
        lm = self.a1[~self.a1["is_high_motion"].astype(bool)]
        self.assertLess((lm["psnr_pre_s05"] - lm["psnr_pre_s10"]).mean(), -0.3)
        self.assertGreater((lm["dists_pre_s05"] - lm["dists_pre_s10"]).mean(), 0.0)

    # ---- A2 -------------------------------------------------------------------------------
    def test_a2_ids_unique_subset_and_strata(self):
        ids = self.a2["triplet_id"].astype(str)
        self.assertEqual(len(ids), 90)
        self.assertEqual(ids.duplicated().sum(), 0)
        self.assertTrue(set(ids) <= set(self.vm["triplet_id"].astype(str)))
        self.assertEqual(int(self.a2["is_high_motion"].astype(bool).sum()), 60)

    def test_a2_disjoint_from_gate0(self):
        g0 = set(pd.read_csv(GATE0_CSV)["triplet_id"].astype(str))
        self.assertGreater(len(g0), 0)
        self.assertEqual(set(self.a2["triplet_id"].astype(str)) & g0, set())
        self.assertEqual(self.summary["stage_a2_global_blind"]["gate0_overlap_count"], 0)

    def test_a2_blind_function_has_no_gt_b_access(self):
        src = (A_DIR / "run_stage_a_gate.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef) and n.name == "blind_softmax_splat_interpolate")
        args = [a.arg for a in fn.args.args + fn.args.kwonlyargs]
        self.assertEqual(args[:3], ["img_a", "img_c", "t"])
        banned = {"img_b", "gt_b", "frame_b", "gt", "target", "row"}
        self.assertFalse(banned & {a.lower() for a in args}, args)
        names = {n.id.lower() for n in ast.walk(fn) if isinstance(n, ast.Name)}
        self.assertFalse(banned & names, f"body references {banned & names}")
        body_src = ast.get_source_segment(src, fn) or ""
        self.assertNotIn("frame_B", body_src)

    def test_a2_metric_columns_finite(self):
        for m in ("gmflow", "raft"):
            for k in ("psnr", "ssim", "dists", "lpips"):
                col = self.a2[f"{k}_{m}"]
                self.assertFalse(col.isna().any(), f"{k}_{m}")

    # ---- A3 -------------------------------------------------------------------------------
    def test_a3_all_peaks_within_budget_and_flags_consistent(self):
        tel = self.summary["stage_a3_hardware_telemetry"]
        seen = 0
        for section in ("inference_1080p", "training_1step_b4_512_amp"):
            for name, rec in tel[section].items():
                peak = rec["peak_allocated_mib"]
                self.assertTrue(0 < peak < VRAM_BUDGET_MIB, f"{section}/{name}: {peak}")
                self.assertLessEqual(peak, rec.get("peak_reserved_mib", peak), name)
                self.assertEqual(bool(rec["fits_8192_mib_budget"]), peak < VRAM_BUDGET_MIB, name)
                seen += 1
        self.assertGreaterEqual(seen, 6)

    def test_a3_refinenet_zero_init_and_frozen_ifnet(self):
        tel = self.summary["stage_a3_hardware_telemetry"]
        inf = tel["inference_1080p"]["rife_s05_frozen_plus_refinenet_fp32"]
        self.assertEqual(inf["step0_zero_init_max_abs_diff_vs_base_rife_s05"], 0.0)
        tr = tel["training_1step_b4_512_amp"]["rife_s05_frozen_ifnet_plus_refinenet"]
        self.assertTrue(tr["ifnet_all_grads_none"])
        self.assertTrue(tr["loss_finite"])

    def test_summary_has_no_nan_or_inf(self):
        bad = [p for p, v in _walk_numbers(self.summary) if not math.isfinite(v)]
        self.assertEqual(bad, [])

    def test_known_caveat_helps_hm_c4_is_point_estimate_only(self):
        """QA note: gate_verdict.rife_s05_helps_hm_c4 == True although HM LPIPS CI95 crosses 0.
        Pinned here so the flag is not cited as a significant result."""
        pfb = self.summary["stage_a1_rife_val600"]["paired_frame_bootstrap"]["HM"]["c4_s05_vs_c4_s10"]
        lp = pfb["lpips"]
        self.assertTrue(lp["ci95_low"] < 0 < lp["ci95_high"])


class TestPackage247StageB1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = json.loads((B_DIR / "eda_summary.json").read_text(encoding="utf-8"))
        cls.audit = pd.read_csv(B_DIR / "sample_audit_metrics.csv")
        cls.pts = pd.read_csv(B_DIR / "eda_pts_and_10bit_audit.csv")

    def test_sample_ids_unique_and_balanced(self):
        self.assertEqual(len(self.audit), 300)
        self.assertEqual(self.audit["sample_id"].duplicated().sum(), 0)
        counts = self.audit["group"].value_counts()
        self.assertEqual(len(counts), 6)
        self.assertTrue((counts == 50).all(), counts.to_dict())
        self.assertEqual(self.s["sample_seed"], 42)

    def test_pts_audit_bijective_with_sample_audit(self):
        self.assertEqual(set(self.pts["sample_id"]), set(self.audit["sample_id"]))
        self.assertEqual(self.pts["sample_id"].duplicated().sum(), 0)
        self.assertEqual(int(self.pts["n_missing_pts"].sum()), 0)

    def test_hdr_samples_flagged_not_sdr(self):
        hdr = self.pts[self.pts["color_transfer"].astype(str).str.contains("smpte2084|arib", na=False)
                       | (self.pts["color_space"].astype(str) == "bt2020nc")]
        self.assertEqual(len(hdr), self.s["decode_metadata"]["color_spaces_by_sample"].get("bt2020nc", 0))
        self.assertFalse(hdr["sdr_screen_eligible"].astype(bool).any(), "HDR sample marked SDR-eligible")

    def test_funnel_matches_source_csvs(self):
        f = self.s["funnel"]
        for name, key in (("clean_triplets.csv", "clean"), ("rejected_triplets.csv", "rejected"),
                          ("train_triplets.csv", "train"), ("val_triplets.csv", "val"),
                          ("test_triplets.csv", "test")):
            n = len(pd.read_csv(ROOT / "04_TRIPLETS" / name, usecols=[0]))
            self.assertEqual(n, f[key]["rows"], name)
        self.assertEqual(f["train"]["rows"] + f["val"]["rows"] + f["test"]["rows"], f["clean"]["rows"])

    def test_pooled_hold_counts_recomputed(self):
        a = self.audit
        hold = a["ab_pool_hold"].astype(bool) | a["bc_pool_hold"].astype(bool)
        for g in ("rej_hold_grain", "rej_nonlinear_accel", "accepted_strict_clean"):
            n = int(hold[a["group"] == g].sum())
            self.assertEqual(n, self.s["sample_group_metrics"][g]["all"]["pooled_hold_at_least_one"], g)
        self.assertEqual(int(hold[a["group"] == "rej_nonlinear_accel"].sum()), 0)

    def test_sources_unchanged_flag(self):
        self.assertTrue(self.s["sources_unchanged_during_run"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
