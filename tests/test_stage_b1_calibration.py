import importlib.util
from pathlib import Path
import unittest


class CalibrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "scripts" / "02b_hdr_census_and_threshold_calibration.py"
        spec = importlib.util.spec_from_file_location("calibration", path)
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def test_transfer_and_gamut_are_distinct(self):
        classify = self.module.color_policy
        self.assertEqual(classify({"color_transfer": "smpte2084"}), "quarantine_hdr_pq")
        self.assertEqual(classify({"color_transfer": "arib-std-b67"}), "quarantine_hdr_hlg")
        self.assertEqual(classify({"color_primaries": "bt2020"}), "quarantine_bt2020_transfer_unconfirmed")
        self.assertEqual(classify({"color_space": "bt709"}), "sdr_bt709_explicit")
        self.assertEqual(classify({}), "sdr_bt709_assumed")

    def test_threshold_depends_only_on_train_and_abstains_on_ambiguous_labels(self):
        rows = [
            dict(split="train", sample_id="a", global_score=0.011, global_label="positive", color_eligible=True),
            dict(split="train", sample_id="b", global_score=0.013, global_label="negative", color_eligible=True),
            dict(split="train", sample_id="c", global_score=0.002, global_label="uncertain", color_eligible=True),
            dict(split="test", sample_id="d", global_score=0.002, global_label="negative", color_eligible=True),
        ]
        fit = self.module.fit_rule
        expected = fit(rows[:3], "global", (0.009, 0.012, 0.015))
        actual = fit(rows, "global", (0.009, 0.012, 0.015))
        self.assertEqual(expected, actual)
        self.assertEqual(actual["threshold"], 0.012)
        self.assertEqual(actual["train"]["n_scored"], 2)

    def test_local_score_uses_spatially_aligned_tiles(self):
        import numpy as np
        a = np.full((12, 12), 12.0)
        b = np.full_like(a, 12)
        textured = np.ones_like(a, dtype=bool)
        a[3:7, 3:7] = 0
        self.assertGreater(self.module.local_score(a, b, textured), 0)
        b[3:7, 3:7] = 0
        self.assertEqual(self.module.local_score(a, b, textured), 0)

    def test_overlapping_train_scores_disable_automatic_rule(self):
        rows = [dict(split="train", sample_id=i, global_score=0.005,
                     global_label=label, color_eligible=True)
                for i, label in enumerate(("positive", "negative"))]
        result = self.module.fit_rule(rows, "global", (0.005, 0.009))
        self.assertIsNone(result["threshold"])
        self.assertEqual(result["diagnostic_train"]["fp"], 1)
