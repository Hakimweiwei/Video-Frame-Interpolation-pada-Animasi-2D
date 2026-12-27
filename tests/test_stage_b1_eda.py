import importlib.util
from pathlib import Path
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location(
    "stage_b1", Path(__file__).resolve().parents[1] / "scripts/02a_eda_and_sample_audit.py"
)
eda = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eda)


class StageB1Tests(unittest.TestCase):
    def test_pts_uses_exact_ticks_and_reports_gaps(self):
        result = eda.pts_metrics([0, 10, 20, 40], "1/240", (1, 2, 3))
        self.assertTrue(result["pts_strict"])
        self.assertAlmostEqual(result["t_pts"], 1 / 3)
        self.assertEqual(result["n_irregular_steps"], 1)
        self.assertFalse(eda.pts_metrics([10, 10, 12], "1/240", (0, 1, 2))["pts_strict"])
        self.assertIsNone(eda.pts_metrics([10, None, 30], "1/240", (0, 1, 2))["t_pts"])

    def test_pooling_suppresses_grain_but_not_a_luma_change(self):
        a = np.full((16, 16, 3), 100, np.uint8)
        grain = ((np.indices((16, 16)).sum(axis=0) % 2) * 6 - 3).astype(np.int16)
        b = (a + grain[..., None]).astype(np.uint8)
        metrics = eda.pair_metrics(a, b)
        self.assertEqual(metrics["mse_raw"], 9)
        self.assertEqual(metrics["pool_mae"], 0)
        self.assertTrue(metrics["pool_hold"])
        self.assertFalse(eda.pair_metrics(a, a + 12)["pool_hold"])

    def test_local_asymmetry_uses_the_same_active_cells(self):
        a = np.full((32, 32, 3), 70, np.uint8)
        b = a.copy()
        c = a.copy()
        b[:16, :16] += 5
        c[:16, :16] += 20
        self.assertEqual(eda.local_asymmetry(a, b, c), 3.0)
        self.assertIsNone(eda.local_asymmetry(a, a, a))
    def test_validity_excludes_out_of_image_and_inconsistent_matches(self):
        flow = np.zeros((12, 16, 2), np.float32)
        flow[..., 0] = 3
        valid = eda.fb_mask(flow, -flow)
        self.assertTrue(valid[:, :-3].all())
        self.assertFalse(valid[:, -3:].any())
        self.assertFalse(eda.fb_mask(flow, flow).any())

    def test_motion_units_and_crop_escape(self):
        flow = np.zeros((540, 960, 2), np.float32)
        flow[..., 0] = 10
        mask = np.zeros(flow.shape[:2], bool)
        mask[100:500, 100:500] = True
        result = eda.motion_geometry(flow, mask, (1920, 1080), crop=(200, 200, 512, 512))
        self.assertAlmostEqual(result["p95_px"], 20)
        self.assertAlmostEqual(result["crop_escape_pct"], 100 * 20 / 512)

    def test_sampling_is_deterministic_balanced_and_order_independent(self):
        rows = [
            {"triplet_id": f"{group}{i}", "Series_Group_ID": group, "clip_id": f"{group}{i // 2}"}
            for group in "ABC" for i in range(16)
        ]
        first = eda.sample_rows(rows, 9, 42)
        self.assertEqual(first, eda.sample_rows(list(reversed(rows)), 9, 42))
        self.assertEqual(len({r["clip_id"] for r in first}), 9)
        self.assertEqual([sum(r["Series_Group_ID"] == g for r in first) for g in "ABC"], [3] * 3)

    def test_empirical_threshold_screen_excludes_held_out_splits(self):
        def sample(group, split, mean):
            row = {"group": group, "split": split, "status": "ok", "ac_p95_px": None}
            row.update(ab_pool_mae=mean, bc_pool_mae=255, ab_pool_p995=0, bc_pool_p995=255)
            return row

        samples = [
            sample("rej_hold_grain", "train", 1),
            sample("rej_nonlinear_accel", "train", 6),
            sample("rej_nonlinear_accel", "test", 1),
        ]
        result = eda.empirical_screen(samples)
        self.assertEqual(result["n_candidate_accel"], 1)
        self.assertEqual(result["n_candidate_hold"], 1)
        self.assertEqual(result["existing_pool_threshold"]["candidate_balanced_agreement"], 1)
    def test_motion_candidate_is_not_a_visual_label(self):
        row = {"rejection_reason": "MotionAsymmetry", "mae_AB": "2", "mae_BC": "18"}
        self.assertEqual(eda.rejection_group(row), "rej_hold_grain")
        row["mae_AB"] = "4"
        self.assertEqual(eda.rejection_group(row), "rej_nonlinear_accel")
        row["rejection_reason"] += "|Impact"
        self.assertEqual(eda.rejection_group(row), "impact_or_scenecut")


if __name__ == "__main__":
    unittest.main()



