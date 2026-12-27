"""Unit tests for Stage 04e Val-1200 BT.709 export and pan-aligned Train crop quality audit."""
from __future__ import annotations

import csv
import importlib
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
s04e = importlib.import_module("scripts.04e_export_val1200_and_crop_audit")


class TestVal1200AndCropAudit(unittest.TestCase):
    def test_clip_first_stratified_selector_covers_all_775_clips(self):
        val_rows = s04e.read_csv_rows(ROOT / "04_TRIPLETS" / "v2" / "val_triplets_v2.csv")
        colors = {r["clip_id"]: r for r in s04e.read_csv_rows(ROOT / "09_FIGURES" / "eda_v2_calib" / "corpus_color_hdr_census.csv")}
        eligible = [
            r for r in val_rows
            if "MotionAsymmetry" not in r["rejection_reason"]
            and r["split"] == "val"
            and colors[r["clip_id"]]["status"] == "ok"
            and colors[r["clip_id"]]["color_policy"].startswith("sdr_")
        ]
        selected = s04e.select_stratified_clip_first_val(eligible, target_n=1200, seed=42)
        self.assertEqual(len(selected), 1200)
        self.assertEqual(len({r["triplet_id"] for r in selected}), 1200)
        self.assertEqual(len({r["clip_id"] for r in selected}), len({r["clip_id"] for r in eligible}))

    def test_pan_aligned_hold_detector_catches_camera_panned_duplicate_cel(self):
        canvas = np.full((320, 320, 3), 24, dtype=np.uint8)
        canvas[80:220, 90:210] = (220, 180, 140)
        canvas[110:180, 120:180] = (45, 70, 160)
        canvas[130:155, 135:165] = (240, 240, 250)
        # Frame A and Frame B are the exact same drawing shifted rigidly by (10, -8) px; Frame C changes pose
        a = canvas[20:276, 20:276].copy()
        b = canvas[28:284, 10:266].copy()
        c = canvas[28:284, 10:266].copy()
        c[60:190, 50:200] = 255 - c[60:190, 50:200]
        cab, cbc, ratio = s04e.pan_aligned_mae_and_ratio(a, b, c, t_pts=0.5)
        self.assertLess(cab, 2.0)
        self.assertGreater(cbc, 15.0)
        self.assertGreater(ratio, 10.0)

    def test_val1200_manifest_if_present_matches_frozen_val_v2(self):
        manifest = ROOT / "05_PATCHES_576_V2" / "val_1080p" / "val_manifest_v2.csv"
        if not manifest.is_file():
            self.skipTest("val_manifest_v2.csv not yet generated")
        with manifest.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 1200)
        self.assertEqual(len({r["triplet_id"] for r in rows}), 1200)
        self.assertEqual(len({r["clip_id"] for r in rows}), 775)
        anchors = {r["triplet_id"]: r for r in s04e.read_csv_rows(ROOT / "04_TRIPLETS" / "v2" / "val_triplets_v2.csv")}
        for r in rows:
            self.assertIn(r["triplet_id"], anchors)
            anc = anchors[r["triplet_id"]]
            for k in ("clip_id", "Series_Group_ID", "idx_A", "idx_B", "idx_C"):
                self.assertEqual(r[k], anc[k])
            self.assertIn(r["motion_category"], {"High", "Low"})
            self.assertIn(r["is_high_motion"], {"True", "False"})
            for k in "ABC":
                self.assertTrue((ROOT / r[f"frame_{k}_rel"]).is_file())


if __name__ == "__main__":
    unittest.main()
