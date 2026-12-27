import importlib
import unittest

m = importlib.import_module("scripts.02d_build_derived_strata_and_unseen_audit")


def row(clip, franchise, season, episode):
    return dict(clip_id=clip, Series_Group_ID=franchise, Series_ID=season, Episode_ID=episode)


class DerivedStrataTest(unittest.TestCase):
    def test_episode_policy_is_conservative_across_series(self):
        rows = [row("CLIP_0001", "F1", "S1", "EP01"), row("CLIP_0002", "F1", "S1", "EP01"),
                row("CLIP_0003", "F2", "S2", "EP01"), row("CLIP_0004", "F1", "S1", "EP02")]
        observed = m.exposure_fields(rows, {"CLIP_0001"})
        self.assertFalse(observed["CLIP_0002"]["is_unseen_episode_visual_diag"])
        self.assertFalse(observed["CLIP_0003"]["is_unseen_episode_visual_diag"])
        self.assertTrue(observed["CLIP_0003"]["is_unseen_series_episode_visual_diag"])
        self.assertTrue(observed["CLIP_0004"]["is_unseen_episode_visual_diag"])

    def test_rescue_boundary(self):
        self.assertTrue(m.conservative_rescue(dict(route_v2="rescued_asymmetry", local_block_asym_p95="30")))
        self.assertFalse(m.conservative_rescue(dict(route_v2="rescued_asymmetry", local_block_asym_p95="30.01")))
        self.assertIsNone(m.conservative_rescue(dict(route_v2="retained_clean")))

    def test_estimator_monotonic_and_abstains_outside_support(self):
        model = m.fit_motion([(10, 40), (20, 80), (30, 60), (40, 400)])
        self.assertLessEqual(m.predict(model, 18), m.predict(model, 28))
        self.assertIsNone(m.predict(model, 41))

    def test_match_rejects_misaligned_frames(self):
        a = dict(clip_id="A", Series_Group_ID="F", idx_A="0", idx_B="1", idx_C="2")
        with self.assertRaises(ValueError):
            m.validate_frame_join(a, dict(a, idx_B="2"), "ID")


class DerivedArtifactTest(unittest.TestCase):
    def test_frozen_bijection_and_conservative_rescue(self):
        test = m.index(m.read(m.V2 / "derived_test_evaluation_strata_v2.csv"))
        train_val = m.index(m.read(m.V2 / "derived_train_val_strata_v2.csv"))
        sources = {split: m.index(m.read(m.V2 / f"{split}_triplets_v2.csv"))
                   for split in ("train", "val", "test")}
        self.assertEqual(test.keys(), sources["test"].keys())
        self.assertEqual(train_val.keys(), sources["train"].keys() | sources["val"].keys())
        self.assertFalse(test.keys() & train_val.keys())
        for split, rows in sources.items():
            for tid, row in rows.items():
                derived = (test if split == "test" else train_val)[tid]
                m.validate_frame_join(row, derived, tid)
                expected = m.conservative_rescue(row)
                self.assertEqual(derived["pass_conservative_rescue_30"], "" if expected is None else str(expected))

    def test_exposure_and_missing_measurements_remain_distinct(self):
        rows = m.read(m.V2 / "derived_test_evaluation_strata_v2.csv")
        episodes = [r for r in rows if r["is_unseen_episode_visual_diag"] == "True"]
        self.assertEqual(len(episodes), 523)
        self.assertEqual(len({r["Episode_ID"] for r in episodes}), 8)
        self.assertEqual(len({r["clip_id"] for r in episodes}), 39)
        self.assertEqual(len({r["clip_id"] for r in rows if r["is_unseen_clip_visual_diag"] == "True"}), 573)
        self.assertEqual(sum(r["is_in_historical_c4_quantitative_eval"] == "True" for r in rows), 8786)
        self.assertEqual(sum(r["is_new_v2_rescue_not_in_v1"] == "True" for r in rows), 152)
        keys = ("ac_fg_p95_px_measured", "is_extreme_motion_400_px_measured",
                "is_extreme_motion_900_px_measured", "ac_mean_bidir_px_val600")
        self.assertTrue(all(r[key] == "" for r in rows for key in keys))

    def test_flow_definitions_remain_distinct(self):
        rows = m.read(m.V2 / "derived_train_val_strata_v2.csv")
        val600 = {r["triplet_id"] for r in rows if r["ac_mean_bidir_px_val600"]}
        self.assertEqual(val600, set(m.index(m.read(m.VAL600))))
        seen = [r for r in rows if r["ac_fg_p95_px_measured"]]
        self.assertEqual(sum(r["split"] == "train" for r in seen), 55)
        self.assertEqual(sum(r["split"] == "val" for r in seen), 13)
        self.assertTrue(all(r["ac_fg_mask_mode"] == "strict_fg" for r in seen))
        self.assertEqual(sum(r["is_extreme_motion_400_px_measured"] == "True" for r in seen), 2)

