import importlib
import json
import math
import unittest

import numpy as np

v2 = importlib.import_module("scripts.02c_build_stage02_v2_manifests")


class Stage02V2Test(unittest.TestCase):
    def test_timestamp_uses_decoded_pts_and_protects_order(self):
        self.assertEqual(v2.pts_fields([0, 100, 210, 320], (0, 1, 3), "1/1000", "frames")["t_pts"], 0.3125)
        with self.assertRaises(ValueError):
            v2.pts_fields([0, 100, 100], (0, 1, 2), "1/1000", "frames")

    def test_regular_tick_clock_accepts_one_tick_quantization(self):
        self.assertTrue(v2.is_regular([0, 667, 1335, 2002], "24000/1001", "1/16000"))
        self.assertFalse(v2.is_regular([0, 667, 2002, 2669], "24000/1001", "1/16000"))

    def test_rescue_filter_does_not_use_motion_score_asymmetry(self):
        row = dict(rejection_reason="Asymmetry|MotionAsymmetry", gap_AB="2", gap_BC="1",
                   mae_AB="5.0", mae_BC="8", p95_asym_ratio="4", motion_asym_ratio="3")
        self.assertTrue(v2.prefilter(row))
        self.assertFalse(v2.prefilter(dict(row, rejection_reason="MotionAsymmetry|SceneCut")))
        self.assertFalse(v2.prefilter(dict(row, mae_AB="4.99")))

    def test_train_cutoff_ignores_held_out_and_uncertain(self):
        train = [dict(split="train", target="eligible", pair_hit=False, asym=32),
                 dict(split="train", target="hold", pair_hit=False, asym=42)]
        val = [dict(split="val", target="hold", pair_hit=False, asym=1)]
        self.assertEqual(v2.calibrate(train + val)["cutoff"], 35.0)
        self.assertEqual(v2.calibrate(train + val)["evaluation"]["val"]["fp"], 1)

    def test_feature_equivalence_b1(self):
        rng = np.random.default_rng(42)
        frames = rng.integers(0, 256, (3, 64, 64, 3), dtype=np.uint8)
        ab, bc, asym = v2.features(*frames)
        self.assertEqual(ab, v2.b1.pair_metrics(frames[0], frames[1])["pool_hold"])
        self.assertEqual(bc, v2.b1.pair_metrics(frames[1], frames[2])["pool_hold"])
        self.assertTrue(math.isclose(asym, v2.b1.local_asymmetry(*frames), rel_tol=1e-6))


class FrozenManifestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        marker = v2.OUT / "split_manifest_v2.json"
        if not marker.is_file():
            raise unittest.SkipTest("Generate the frozen manifests before artifact checks")
        cls.manifest = json.loads(marker.read_text(encoding="utf-8"))
        cls.quarantine = v2.b1.read_csv(v2.OUT / "hdr_quarantined_clips_v2.csv")
        cls.parts = {split: v2.b1.read_csv(v2.OUT / f"{split}_triplets_v2.csv") for split in v2.SPLITS}

    def test_frozen_hashes_and_legacy_sources(self):
        self.assertTrue(self.manifest["frozen"])
        for name, digest in self.manifest["files_sha256"].items():
            self.assertEqual(v2.sha(v2.OUT / name), digest)
        for name, digest in self.manifest["source_sha256"].items():
            self.assertEqual(v2.sha(v2.ROOT / name), digest)

    def test_clean_conservation_and_quarantine(self):
        blocked = {row["clip_id"] for row in self.quarantine}
        self.assertEqual(len(blocked), 123)
        self.assertEqual({row["split"] for row in self.quarantine}, {"train"})
        expected = {row["triplet_id"] for row in v2.b1.read_csv(v2.SOURCE / "clean_triplets.csv")
                    if row["clip_id"] not in blocked}
        observed = {row["triplet_id"] for rows in self.parts.values() for row in rows
                    if row["route_v2"] == "retained_clean"}
        self.assertEqual(expected, observed)
        self.assertEqual(len(observed), 62157)
        self.assertTrue(all(row["clip_id"] not in blocked for rows in self.parts.values() for row in rows))

    def test_split_bijection_and_pts(self):
        old = json.loads((v2.SOURCE / "split_manifest.json").read_text(encoding="utf-8-sig"))
        all_ids = []
        for split, rows in self.parts.items():
            self.assertEqual({r["Series_Group_ID"] for r in rows}, set(old[split]["groups"]))
            self.assertEqual(self.manifest[split]["triplets"], len(rows))
            for row in rows:
                self.assertEqual(row["split"], split)
                gap_a = int(row["pts_b_tick"]) - int(row["pts_a_tick"])
                gap_b = int(row["pts_c_tick"]) - int(row["pts_b_tick"])
                self.assertTrue(gap_a > 0 and gap_b > 0)
                self.assertEqual(float(row["t_pts"]), gap_a / (gap_a + gap_b))
                if row["route_v2"] == "rescued_asymmetry":
                    self.assertTrue(v2.prefilter(row))
                    self.assertEqual(row["pts_source"], "decoded_frame_pts")
                    self.assertEqual(row["stratum_v2"], "hard_nonlinear")
                    self.assertTrue(0.15 <= float(row["t_pts"]) <= 0.85)
                    self.assertEqual((row["ab_pool_hold"], row["bc_pool_hold"]), ("False", "False"))
                    self.assertLessEqual(float(row["local_block_asym_p95"]), self.manifest["rescue_calibration"]["cutoff"])
                all_ids.append(row["triplet_id"])
        self.assertEqual(len(set(all_ids)), len(all_ids))

