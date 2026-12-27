import contextlib
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import cv2
import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "04f_pilot_triplet_filter_20.py"
SPEC = importlib.util.spec_from_file_location("pilot_filter", SCRIPT)
pilot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pilot)



H, W, S = 720, 960, 300
X0, Y0 = 300, 200


def texture(rng, h, w, sigma=4.0, levels=6):
    """Anime-like texture: smooth noise posterized into flat colour regions with hard edges."""
    noise = rng.integers(0, 256, (h, w), dtype=np.uint8).astype(np.float32)
    smooth = cv2.normalize(cv2.GaussianBlur(noise, (0, 0), sigma), None, 0, 255, cv2.NORM_MINMAX)
    return ((smooth // (256 / levels)) * (255 // (levels - 1))).clip(0, 255).astype(np.uint8)


class Scene:
    """Synthetic triplet: textured background plus a textured actor of size S×S."""

    def __init__(self, seed=117, bg_sigma=4.0, shape=None):
        rng = np.random.default_rng(seed)
        self.background = texture(rng, H, W, bg_sigma)
        self.actor = texture(rng, S, S)
        self.shape = np.ones((S, S), bool) if shape is None else shape

    def actor_pose(self, k, deform):
        if not deform:
            return self.actor
        pose = self.actor.copy()  # articulated: upper half moves right, lower half left
        pose[:S // 2] = np.roll(pose[:S // 2], k, axis=1)
        pose[S // 2:] = np.roll(pose[S // 2:], -k, axis=1)
        return pose

    def build(self, pose=(0, 15, 30), pos=(0, 0, 0), bg=(0, 0, 0), deform=True, score=0.9):
        frames, boxes, masks = [], [], []
        for k, p, b in zip(pose, pos, bg):
            gray = np.roll(self.background, b, axis=1).copy()
            x0, y0 = X0 + p, Y0
            gray[y0:y0 + S, x0:x0 + S][self.shape] = self.actor_pose(k, deform)[self.shape]
            mask = np.zeros((H, W), bool)
            mask[y0:y0 + S, x0:x0 + S] = self.shape
            frames.append(np.repeat(gray[..., None], 3, axis=2))
            boxes.append([(x0, y0, x0 + S, y0 + S, score)])
            masks.append(mask)
        return frames, boxes, masks


class MaskSegmenter:
    """Mock matting model returning the true actor mask (optionally dilated) for each crop, in call order A, B, C."""

    def __init__(self, masks, crop, halo=0):
        self.masks, self.crop, self.halo, self.calls = masks, crop, halo, 0

    def predict_alpha(self, rgb):
        x, y = self.crop
        alpha = self.masks[self.calls][y:y + pilot.CROP, x:x + pilot.CROP].astype(np.uint8)
        if self.halo:
            alpha = cv2.dilate(alpha, np.ones((2 * self.halo + 1,) * 2, np.uint8))
        self.calls += 1
        return alpha.astype(np.float32)


class ZeroSegmenter:
    def predict_alpha(self, rgb):
        return np.zeros(rgb.shape[:2], np.float32)


def ellipse(ax_y=0.47, ax_x=0.25):
    yy, xx = np.mgrid[:S, :S]
    return ((yy - S / 2) / (S * ax_y)) ** 2 + ((xx - S / 2) / (S * ax_x)) ** 2 <= 1


def textured_frames(seed, h, w):
    return [np.repeat(texture(np.random.default_rng(seed), h, w)[..., None], 3, axis=2)] * 3


class TripletFilterTests(unittest.TestCase):
    def test_articulated_motion_passes_with_and_without_camera_pan(self):
        scene = Scene()
        for cam in (0, 7):
            with self.subTest(camera_step=cam):
                # pose step 24: the counter-moving half still clears MIN_CORE_FLOW_P50 = 11 under a 7 px pan
                frames, boxes, _ = scene.build(pose=(0, 24, 48), pos=(0, cam, 2 * cam), bg=(0, cam, 2 * cam))
                result = pilot.assess(frames, boxes)
                self.assertEqual(result["reason"], "accepted")
                self.assertEqual(result["seg_status"], "disabled")
                self.assertLessEqual(result["char_rigid_inlier_ab"], pilot.MAX_RIGID_INLIER)
                for pair in ("ab", "bc"):
                    self.assertGreaterEqual(result[f"flow_nr_p75_{pair}"], pilot.MIN_FLOW_NONRIGID_P75)
                    self.assertGreaterEqual(result[f"core_flow_p50_{pair}"], pilot.MIN_CORE_FLOW_P50)
                    self.assertGreaterEqual(result[f"core_solid_{pair}"], pilot.MIN_CORE_SOLID)

    def test_a_static_character_with_falling_snow_is_hold(self):
        frames, boxes, _ = Scene().build(pose=(0, 0, 0))
        rng = np.random.default_rng(5)
        for frame in frames:  # 2x2 snow flakes, different in every frame
            ys, xs = rng.integers(0, H - 2, 1500), rng.integers(0, W - 2, 1500)
            for dy in (0, 1):
                for dx in (0, 1):
                    frame[ys + dy, xs + dx] = 255
        self.assertEqual(pilot.assess(frames, boxes)["reason"], "hold_ab")

    def test_b_rigid_camera_pan_is_rejected(self):
        frames, boxes, _ = Scene().build(pose=(0, 0, 0), pos=(0, 8, 16), bg=(0, 8, 16), deform=False)
        result = pilot.assess(frames, boxes)
        self.assertIn(result["reason"], {"rigid_pan_ab", "rigid_inlier_ab"})
        self.assertGreaterEqual(result["raw_mae_ab"], pilot.MIN_MAE)

    def test_g_rigid_slide_is_rejected_without_bypass(self):
        scene = Scene()
        # Rigid jump over a static background (formerly bypassed by rigid_jump_ok).
        frames, boxes, _ = scene.build(pose=(0, 0, 0), pos=(0, 30, 60), deform=False)
        result = pilot.assess(frames, boxes)
        self.assertEqual(result["reason"], "rigid_pan_ab")
        self.assertNotIn("rigid_jump_ok_ab", result)
        # Rigid slide only in A->B, real pose change in B->C: still rejected on AB.
        frames, boxes, _ = scene.build(pose=(0, 0, 15), pos=(0, 30, 45))
        self.assertEqual(pilot.assess(frames, boxes)["reason"], "rigid_pan_ab")

    def test_c_static_character_over_moving_background_is_rejected(self):
        scene = Scene(bg_sigma=6.0, shape=ellipse(0.47, 0.30))
        frames, boxes, masks = scene.build(pose=(0, 0, 15), bg=(0, 14, 28))
        plain = pilot.assess(frames, boxes)
        self.assertIn(plain["reason"], {"bg_dominated_box_ab", "flow_rigid_ab", "flow_static_ab",
                                        "thin_or_static_core_ab"})
        segmented = pilot.assess(frames, boxes, MaskSegmenter(masks, plain["crop"]))
        self.assertNotEqual(segmented["reason"], "accepted")

    def test_c_segmentation_gate_erodes_matte_halo(self):
        scene = Scene(bg_sigma=6.0, shape=ellipse(0.47, 0.30))
        frames, boxes, masks = scene.build(pose=(0, 0, 15), bg=(0, 14, 28))
        boxes = [b[0] for b in boxes]
        crop = (int(np.clip(round(X0 + S / 2 - 288), 0, W - 576)), int(np.clip(round(Y0 + S / 2 - 288), 0, H - 576)))
        med = [cv2.medianBlur(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), 5) for f in frames]
        motions = {p: {"_transforms": {"raw": None, "char_phase": None, "char_affine": None}} for p in ("ab", "bc")}
        eroded, reason = pilot.segmentation_gate(frames, med, boxes, crop, motions, MaskSegmenter(masks, crop, halo=3))
        self.assertEqual((eroded["seg_status"], reason), ("isnet_valid", "fg_hold_ab"))
        with mock.patch.object(pilot, "CORE_ERODE_KERNEL", np.ones((1, 1), np.uint8)):
            leaky, _ = pilot.segmentation_gate(frames, med, boxes, crop, motions, MaskSegmenter(masks, crop, halo=3))
        # The 3 px halo of moving background leaks into the un-eroded matte; the 9x9 core removes it.
        self.assertGreater(leaky["fg_raw_mae_ab"], 5 * eroded["fg_raw_mae_ab"])
        self.assertLess(eroded["fg_raw_mae_ab"], pilot.MIN_MAE)

    def test_bg_dominated_threshold(self):
        frames, boxes, masks = Scene(shape=ellipse(0.47, 0.40)).build(pose=(0, 0, 0))
        crop = pilot.assess(*Scene(shape=ellipse(0.47, 0.40)).build()[:2])["crop"]
        base = cv2.medianBlur(cv2.cvtColor(frames[0], cv2.COLOR_RGB2GRAY), 5)
        rng = np.random.default_rng(11)
        ys, xs = np.nonzero(masks[0])
        still_bg = [base.copy()]
        for _ in (1, 2):  # modest actor change: ~15 % of the matte as solid 16x16 patches, +30 levels
            frame = still_bg[-1].copy()
            patch = np.zeros_like(masks[0])
            while (patch & masks[0]).sum() < 0.15 * masks[0].sum():
                i = rng.integers(len(ys))
                patch[ys[i]:ys[i] + 16, xs[i]:xs[i] + 16] = True
            region = patch & masks[0]
            frame[region] = (frame[region].astype(int) + 30).clip(0, 255)
            still_bg.append(frame.astype(np.uint8))
        moving_bg = [still_bg[0]] + [np.where(masks[0], m, 255 - m).astype(np.uint8) for m in still_bg[1:]]
        motions = {p: {"_transforms": {"raw": None}} for p in ("ab", "bc")}
        box_list = [b[0] for b in boxes]
        out, reason = pilot.segmentation_gate(frames, still_bg, box_list, crop, motions, MaskSegmenter(masks, crop))
        self.assertIsNone(reason)
        self.assertLess(out["fg_deform_mae_ab"], 6.0)
        out, reason = pilot.segmentation_gate(frames, moving_bg, box_list, crop, motions, MaskSegmenter(masks, crop))
        self.assertEqual(reason, "bg_dominated_ab")
        self.assertGreater(out["seg_bg_raw_mae_ab"], 2.0 * out["fg_deform_mae_ab"])

    def test_d_segmenter_dropout_falls_back_to_box_gates(self):
        frames, boxes, _ = Scene().build()
        result = pilot.assess(frames, boxes, ZeroSegmenter())
        self.assertEqual(result["seg_status"], "fallback_box")
        self.assertEqual(result["reason"], "accepted")

    def test_valid_segmentation_accepts_articulated_actor(self):
        frames, boxes, masks = Scene(shape=ellipse(0.47, 0.40)).build()
        crop = pilot.assess(frames, boxes)["crop"]
        result = pilot.assess(frames, boxes, MaskSegmenter(masks, crop))
        self.assertEqual((result["seg_status"], result["reason"]), ("isnet_valid", "accepted"))

    def test_e_framing_anchor_containment_and_closeups(self):
        frames = textured_frames(3, 1000, 1000)
        tall = pilot.assess(frames, [[(300, 50, 600, 950, 0.9)]] * 3)
        self.assertEqual(tall["crop"][1], 27)  # 50 - 0.04 * 576, not centred on the waist
        big = textured_frames(4, 1400, 1400)
        closeup = pilot.assess(big, [[(100, 30, 1300, 1300, 0.9)]] * 3)
        self.assertEqual(closeup["reason"], "too_cropped_closeup")
        self.assertLess(closeup["min_box_containment"], pilot.MIN_CONTAINMENT)
        medium = pilot.assess(big, [[(200, 100, 1000, 1400, 0.9)]] * 3)  # containment ~0.30 now allowed
        self.assertAlmostEqual(medium["min_box_containment"], 0.306, delta=0.01)
        self.assertNotIn(medium["reason"], {"too_cropped_closeup", "headless_closeup", "small_or_clipped_character"})
        headless = pilot.assess(frames, [[(300, 0, 700, 800, 0.9)]] * 3)
        self.assertEqual(headless["reason"], "headless_closeup")
        wide = textured_frames(5, 700, 1100)
        clipped = pilot.assess(wide, [[(0, 0, 1100, 700, 0.9)]] * 3)
        self.assertEqual(clipped["reason"], "extreme_closeup_clipped")

    def test_f_blurred_frames_without_contours_rejected(self):
        rng = np.random.default_rng(9)
        frames = []
        for _ in range(3):
            noise = rng.integers(0, 256, (H, W), dtype=np.uint8)
            frames.append(np.repeat(cv2.GaussianBlur(noise, (0, 0), 20)[..., None], 3, axis=2))
        boxes = [[(X0, Y0, X0 + S, Y0 + S, 0.9)]] * 3
        self.assertEqual(pilot.assess(frames, boxes)["reason"], "blur_or_abstract")

    def test_letterbox_bar_rejected_but_dark_scene_kept(self):
        frames, boxes, _ = Scene().build()
        for frame in frames:
            frame[600:] = 0  # black bar at the bottom of the frame, inside the crop
        result = pilot.assess(frames, boxes)
        self.assertEqual(result["reason"], "letterbox_bar")
        self.assertTrue(result["letterbox_side"].endswith("bottom"))
        dark = (texture(np.random.default_rng(2), 576, 576) * 0.03).astype(np.uint8)
        self.assertIsNone(pilot.letterbox_bar(dark))
        night = (texture(np.random.default_rng(6), 576, 576) * 0.08).astype(np.uint8)
        self.assertIsNone(pilot.letterbox_bar(night))

    def test_flow_gate_thresholds(self):
        scene = Scene()
        frames, boxes, _ = scene.build(pose=(0, 2, 4))  # tiny pose change: below flow thresholds
        gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
        med = [cv2.medianBlur(g, 5) for g in gray]
        crop = pilot.assess(frames, boxes)["crop"]
        weak = pilot.flow_gate(gray[0], gray[1], med[0], med[1], boxes[0][0], boxes[1][0], crop)
        self.assertLess(weak["flow_nr_p75"], pilot.MIN_FLOW_NONRIGID_P75)
        self.assertLess(weak["core_flow_p50"], pilot.MIN_CORE_FLOW_P50)
        frames, boxes, _ = scene.build(pose=(0, 0, 0), pos=(0, 20, 40), deform=False)  # rigid slide
        gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
        med = [cv2.medianBlur(g, 5) for g in gray]
        rigid = pilot.flow_gate(gray[0], gray[1], med[0], med[1], boxes[0][0], boxes[1][0], crop)
        self.assertGreaterEqual(rigid["core_flow_p50"], pilot.MIN_CORE_FLOW_P50)
        self.assertLess(rigid["flow_nr_p75"], pilot.MIN_FLOW_NONRIGID_P75)
        same = pilot.flow_gate(gray[0], gray[0], med[0], med[0], boxes[0][0], boxes[0][0], crop)
        self.assertLess(same["core_solid"], pilot.MIN_CORE_SOLID)

    def test_h_two_of_three_detection_bridge(self):
        frames, boxes, _ = Scene().build()
        a, c = boxes[0], boxes[2]
        bridged = pilot.assess(frames, [a, [], c])
        self.assertEqual((bridged["reason"], bridged["box_bridge"]), ("accepted", "interp_B"))
        weak_b = [(X0 + 5, Y0, X0 + S + 5, Y0 + S, 0.20)]
        weak = pilot.assess(frames, [a, weak_b, c])
        self.assertEqual((weak["reason"], weak["box_bridge"]), ("accepted", "weak_B"))
        mid = [[(X0, Y0, X0 + S, Y0 + S, 0.35)]]
        self.assertEqual(pilot.assess(frames, [mid[0], [], mid[0]])["reason"], "no_character")
        self.assertEqual(pilot.assess(frames, [a, [], []])["reason"], "no_character")
        far_c = [(X0 + 400, Y0, X0 + S + 400, Y0 + S, 0.9)]
        self.assertEqual(pilot.bridge_boxes([a, [], far_c])[0], None)

    def test_i_phase_correlate_does_not_modify_inputs(self):
        rng = np.random.default_rng(1)
        a = rng.random((64, 80), dtype=np.float32)
        b = np.roll(a, 3, axis=1)
        window = cv2.createHanningWindow((80, 64), cv2.CV_32F)
        before = (a.copy(), b.copy(), window.copy())
        shift, _ = pilot.phase_correlate(a, b, window)
        for original, now in zip(before, (a, b, window)):
            np.testing.assert_array_equal(original, now)
        self.assertAlmostEqual(shift[0], 3.0, delta=0.2)

    def test_missing_and_small_character_fail(self):
        frames, boxes, _ = Scene().build()
        self.assertEqual(pilot.assess(frames, [boxes[0], [], []])["reason"], "no_character")
        tiny = [[(250, 250, 310, 310, 0.9)]] * 3
        self.assertEqual(pilot.assess(frames, tiny)["reason"], "small_or_clipped_character")

    def test_scene_return_fails(self):
        frames, boxes, _ = Scene().build()
        frames[1] = np.full_like(frames[1], (230, 40, 90))
        self.assertEqual(pilot.assess(frames, boxes)["reason"], "scene_jump")

    def test_detector_mapping_and_nms(self):
        predictions = np.array([[300, 310, 100], [200, 200, 100],
                                [120, 120, 40], [100, 100, 40], [.9, .8, .05]])
        boxes = pilot.decode_boxes(predictions, 0.5, 0, 12, 1400, 900)
        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0][:4], (480, 276, 720, 476))
        weak = pilot.decode_boxes(np.array([[300], [200], [120], [100], [.2]]), 0.5, 0, 12, 1400, 900)
        self.assertEqual(len(weak), 1)  # candidates down to 0.18 survive decoding

    def test_camera_transform_low_confidence_without_background(self):
        frame = cv2.cvtColor(textured_frames(7, 640, 640)[0], cv2.COLOR_RGB2GRAY)
        box = [(0, 0, 640, 640, 0.9)]
        self.assertEqual(pilot.camera_transform(frame, frame, box, box)[1], "low_confidence")

    def test_v4_moving_actor_chosen_over_confident_static_actor(self):
        rng = np.random.default_rng(21)
        width = 1400
        background = texture(rng, H, width)
        still, dancer = texture(rng, S, S), texture(rng, S, S)
        frames, detections = [], []
        for k in (0, 15, 30):
            gray = background.copy()
            gray[Y0:Y0 + S, 100:100 + S] = still  # actor 1: static pose, very confident detection
            pose = dancer.copy()
            pose[:S // 2] = np.roll(pose[:S // 2], k, axis=1)
            pose[S // 2:] = np.roll(pose[S // 2:], -k, axis=1)
            gray[Y0:Y0 + S, 950:950 + S] = pose  # actor 2: articulated, weaker detection
            frames.append(np.repeat(gray[..., None], 3, axis=2))
            detections.append([(100, Y0, 100 + S, Y0 + S, 0.95), (950, Y0, 950 + S, Y0 + S, 0.55)])
        self.assertEqual(len(pilot.candidate_tracks(detections)), 2)
        result = pilot.assess(frames, detections)
        self.assertEqual(result["reason"], "accepted")
        self.assertEqual(result["crop"][0], 950 + S // 2 - pilot.CROP // 2)
        self.assertEqual(result["tracks_considered"], 2)
        # The legacy single-anchor choice is the static, more confident actor.
        self.assertEqual(pilot.bridge_boxes(detections)[0][1][0], 100)

    def test_v4_seed_from_a_when_b_actor_is_weak(self):
        a = [(300, 200, 600, 500, 0.9)]
        b = [(310, 200, 610, 500, 0.2)]
        c = [(320, 200, 620, 500, 0.9)]
        boxes, bridge = pilot.bridge_boxes([a, b, c])
        self.assertEqual((boxes[1][0], bridge), (310, "weak_B"))
        self.assertEqual(pilot.candidate_tracks([a, [], [(320, 200, 620, 500, 0.35)]]), [])

    def test_v4_flow_asymmetry_rejected(self):
        frames, boxes, _ = Scene().build()
        good = {"core_flow_p50": 15.0, "flow_nr_p75": 16.0, "core_solid": 0.20}
        for bc in ({**good, "core_flow_p50": 45.0}, {**good, "core_solid": 0.60}):
            with self.subTest(bc=bc), mock.patch.object(pilot, "flow_gate", side_effect=[good, bc]):
                result = pilot.assess(frames, boxes)
                self.assertEqual(result["reason"], "flow_asymmetry")
                self.assertGreater(max(result["flow_asym_p50"], result["flow_asym_solid"]), pilot.MAX_FLOW_ASYM)
        with mock.patch.object(pilot, "flow_gate", side_effect=[good, {**good, "core_flow_p50": 30.0}]):
            self.assertEqual(pilot.assess(frames, boxes)["reason"], "accepted")  # 2.0x is within limits

    def test_v4_background_dominated_box_without_segmenter(self):
        scene = Scene()
        frames, boxes, _ = scene.build(bg=(0, 25, 50))  # fast camera pan of the background only
        result = pilot.assess(frames, boxes)
        self.assertEqual(result["reason"], "bg_dominated_box_ab")
        self.assertGreater(result["bg_raw_mae_ab"], pilot.BG_BOX_RATIO * result["deform_mae_ab"])
        frames, boxes, _ = scene.build()  # same actor motion over a still background passes
        self.assertEqual(pilot.assess(frames, boxes)["reason"], "accepted")

    def test_v4_thresholds(self):
        self.assertEqual((pilot.MIN_BOX_COVERAGE, pilot.MIN_FLOW_NONRIGID_P75), (0.25, 12.5))
        frames, _, _ = Scene().build()
        small = [[(X0, Y0, X0 + 270, Y0 + 270, 0.9)]] * 3  # coverage 0.22 < 0.25
        result = pilot.assess(frames, small)
        self.assertEqual(result["reason"], "small_or_clipped_character")
        self.assertLess(result["min_box_coverage"], 0.25)
        weak = {"core_flow_p50": 15.0, "flow_nr_p75": 11.0, "core_solid": 0.20}
        with mock.patch.object(pilot, "flow_gate", return_value=weak):
            self.assertEqual(pilot.assess(*Scene().build()[:2])["reason"], "flow_rigid_ab")


class V5Tests(unittest.TestCase):
    def test_v5_core_flow_threshold_rejects_slow_core(self):
        self.assertEqual(pilot.MIN_CORE_FLOW_P50, 11.0)
        # Slow core (|flow| ~8 px on the counter-moving half): accepted by v4 (5.0), rejected by v5.
        frames, boxes, _ = Scene().build(pose=(0, 15, 30), pos=(0, 7, 14), bg=(0, 7, 14))
        result = pilot.assess(frames, boxes)
        self.assertEqual(result["reason"], "flow_static_ab")
        self.assertTrue(5.0 <= result["core_flow_p50_ab"] < 11.0)

    def test_v5_character_motion_skips_camera_transform(self):
        frames, boxes, _ = Scene().build()
        gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
        med = [cv2.medianBlur(g, 5) for g in gray]
        with mock.patch.object(pilot, "camera_transform", side_effect=AssertionError("dead code called")):
            m = pilot.character_motion(gray[0], gray[1], med[0], med[1], boxes[0][0], boxes[1][0],
                                       boxes[0], boxes[1], (200, 100))
        self.assertEqual((m["camera"], m["bg_shift_norm"]), ("skipped", float("inf")))
        bg = pilot.background_mask(gray[0].shape, (*boxes[0], *boxes[1])) > 0
        self.assertEqual(m["bg_mask_frac"], float(bg.mean()))
        self.assertEqual(m["bg_raw_mae"], float(cv2.absdiff(med[0], med[1])[bg].mean()))
        self.assertTrue(callable(pilot.camera_transform))  # still exported

    def test_v5_crop_local_warp_matches_full_frame_warp(self):
        rng = np.random.default_rng(3)
        a = cv2.medianBlur(texture(rng, 1080, 1920), 5)
        b = cv2.medianBlur(texture(rng, 1080, 1920), 5)
        rois = ((0, 0), (1920 - pilot.CROP, 1080 - pilot.CROP), (700, 250))
        transforms = (np.array(((1, 0, 3.25), (0, 1, -7.5))), np.array(((1, 0, -40.0), (0, 1, 22.0))),
                      cv2.getRotationMatrix2D((960, 540), 4.0, 1.03), cv2.getRotationMatrix2D((300, 900), -9.0, 0.9))
        for (x, y) in rois:
            roi = np.s_[y:y + pilot.CROP, x:x + pilot.CROP]
            support = np.zeros((pilot.CROP, pilot.CROP), bool)
            support[40:500, 60:520] = True
            for t in transforms:
                with self.subTest(roi=(x, y), t=t.tolist()):
                    full = cv2.warpAffine(a, t, (1920, 1080), borderMode=cv2.BORDER_REPLICATE)
                    diff = cv2.absdiff(full[roi], b[roi])
                    blob = cv2.morphologyEx((diff >= pilot.DIFF_LEVEL).astype(np.uint8), cv2.MORPH_OPEN,
                                            pilot.OPEN_KERNEL)
                    expected = (float(diff[support].mean()), float(blob[support].mean()))
                    got = pilot.diff_stats(a, b, t, roi, support)
                    self.assertAlmostEqual(got[0], expected[0], places=3)
                    self.assertAlmostEqual(got[1], expected[1], places=3)
            raw = pilot.diff_stats(a, b, None, roi, support)
            self.assertEqual(raw[0], float(cv2.absdiff(a[roi], b[roi])[support].mean()))

    def test_v5_precomputed_cache_gives_identical_result(self):
        frames, boxes, _ = Scene().build(pose=(0, 24, 48))
        gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
        med = [cv2.medianBlur(g, 5) for g in gray]
        hsv = pilot.hist_distances([pilot.frame_histogram(f) for f in frames])
        self.assertEqual(hsv, pilot.histogram_distances(frames))
        plain = pilot.assess(frames, boxes)
        calls = []
        cached = pilot.assess(frames, boxes, precomputed={
            "hsv": hsv, "gray": lambda: calls.append("gray") or gray, "med": med})
        self.assertEqual(plain["reason"], "accepted")
        self.assertEqual(cached, plain)
        self.assertEqual(calls, ["gray"])
        lazy = []
        no_actor = pilot.assess(frames, [[], [], []], precomputed={"hsv": hsv, "gray": lambda: lazy.append(1)})
        self.assertEqual((no_actor["reason"], lazy), ("no_character", []))  # gray never built without a track
        with mock.patch.object(pilot, "histogram_distances", side_effect=AssertionError("recomputed")):
            self.assertEqual(pilot.assess(frames, boxes, precomputed={"hsv": hsv})["reason"], "accepted")

    def test_v5_ab_failure_short_circuits_bc(self):
        frames, boxes, _ = Scene().build(pose=(0, 0, 24))  # A->B hold, B->C moves
        calls = []
        real = pilot.character_motion
        with mock.patch.object(pilot, "character_motion",
                               side_effect=lambda *a: calls.append(1) or real(*a)), \
                mock.patch.object(pilot, "flow_gate", side_effect=AssertionError("flow after ab reject")):
            result = pilot.assess(frames, boxes)
        self.assertEqual(result["reason"], "hold_ab")
        self.assertEqual(len(calls), 1)
        self.assertNotIn("raw_mae_bc", result)
        flows = []
        weak_ab = {"core_flow_p50": 15.0, "flow_nr_p75": 5.0, "core_solid": 0.20}
        with mock.patch.object(pilot, "flow_gate", side_effect=lambda *a: flows.append(1) or weak_ab):
            self.assertEqual(pilot.assess(*Scene().build()[:2])["reason"], "flow_rigid_ab")
        self.assertEqual(len(flows), 1)


class FakeSession:
    def __init__(self, path, options, providers):
        self.providers = providers

    def get_providers(self):
        return list(self.providers)

    def get_inputs(self):
        return [types.SimpleNamespace(name="images", shape=[1, 3, 640, 640])]


def fake_ort(available):
    return types.SimpleNamespace(get_available_providers=lambda: list(available),
                                 SessionOptions=types.SimpleNamespace,
                                 InferenceSession=FakeSession)


class DeviceProviderTests(unittest.TestCase):
    def test_select_providers(self):
        cuda = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        cpu = ["AzureExecutionProvider", "CPUExecutionProvider"]
        self.assertEqual(pilot.select_providers(cuda, "auto"), cuda)
        self.assertEqual(pilot.select_providers(cuda, "cuda"), cuda)
        self.assertEqual(pilot.select_providers(cuda, "cpu"), ["CPUExecutionProvider"])
        self.assertEqual(pilot.select_providers(cpu, "auto"), ["CPUExecutionProvider"])
        with self.assertRaisesRegex(RuntimeError, "onnxruntime-gpu.*--device auto"):
            pilot.select_providers(cpu, "cuda")
        with self.assertRaises(ValueError):
            pilot.select_providers(cpu, "gpu")

    def test_detector_uses_and_prints_active_providers(self):
        cases = ((["CUDAExecutionProvider", "CPUExecutionProvider"], "auto",
                  ["CUDAExecutionProvider", "CPUExecutionProvider"]),
                 (["CPUExecutionProvider"], "auto", ["CPUExecutionProvider"]))
        for available, device, expected in cases:
            with self.subTest(available=available), mock.patch.object(pilot, "ensure_cuda_dll_dirs"), \
                    mock.patch.dict(sys.modules, {"onnxruntime": fake_ort(available)}):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    detector = pilot.PersonDetector("fake.onnx", device)
                self.assertEqual(detector.active_providers, expected)
                self.assertIn(f"active_providers={expected}", out.getvalue())

    def test_detector_cuda_preloads_dlls_and_rejects_silent_cpu_fallback(self):
        class DroppedCuda(FakeSession):
            def get_providers(self):
                return ["CPUExecutionProvider"]  # CUDA requested but DLLs failed to load
        cuda = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        ort = types.SimpleNamespace(get_available_providers=lambda: cuda, SessionOptions=types.SimpleNamespace,
                                    InferenceSession=DroppedCuda)
        with mock.patch.object(pilot, "ensure_cuda_dll_dirs") as dll, \
                mock.patch.dict(sys.modules, {"onnxruntime": ort}), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "--device cuda.*jatuh"):
                pilot.PersonDetector("fake.onnx", "cuda")
            dll.assert_called_once_with()
            detector = pilot.PersonDetector("fake.onnx", "auto")  # auto may degrade to CPU
            self.assertEqual(detector.active_providers, ["CPUExecutionProvider"])
            self.assertEqual(dll.call_count, 2)
        with mock.patch.object(pilot, "ensure_cuda_dll_dirs") as dll, \
                mock.patch.dict(sys.modules, {"onnxruntime": fake_ort(cuda)}), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(pilot.PersonDetector("fake.onnx", "cuda").active_providers, cuda)
            pilot.PersonDetector("fake.onnx", "cpu")
            dll.assert_called_once_with()  # cpu never touches DLL dirs / PATH

    def test_ensure_cuda_dll_dirs_comes_from_character_bg_roi(self):
        roi = pilot.roi_module()
        self.assertIs(pilot.roi_module(), roi)
        with mock.patch.object(roi, "ensure_cuda_dll_dirs", return_value=["X"]) as fn:
            self.assertEqual(pilot.ensure_cuda_dll_dirs(), ["X"])
            fn.assert_called_once_with()

    def test_load_segmenter_requires_cuda_only_for_device_cuda(self):
        flags = {d: (s.prefer_cuda, s.require_cuda, s._sess)
                 for d in pilot.DEVICES for s in [pilot.load_segmenter(d)]}
        self.assertEqual(flags, {"auto": (True, False, None), "cuda": (True, True, None),
                                 "cpu": (False, False, None)})

    def test_cli_device_choices(self):
        with mock.patch.object(sys, "argv", ["04f", "--device", "gpu"]), \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            pilot.main()




class DarkSession(FakeSession):
    def run(self, _outputs, feeds):
        tensor = next(iter(feeds.values()))
        score = 0.8 if tensor.mean() > 0.2 else 0.2  # only the gamma-lifted pass "sees" the actor
        return [np.array([[[320.0], [320.0], [200.0], [200.0], [score]]], dtype=np.float32)]


class DarkSceneDetectorTests(unittest.TestCase):
    def test_dark_frame_gets_gamma_second_pass(self):
        ort = types.SimpleNamespace(get_available_providers=lambda: ["CPUExecutionProvider"],
                                    SessionOptions=types.SimpleNamespace, InferenceSession=DarkSession)
        with mock.patch.dict(sys.modules, {"onnxruntime": ort}), contextlib.redirect_stdout(io.StringIO()):
            detector = pilot.PersonDetector("fake.onnx", "cpu")
        dark = np.full((640, 640, 3), 30, np.uint8)
        self.assertEqual(max(b[4] for b in detector(dark)), np.float32(0.8))
        bright = np.full((640, 640, 3), 40, np.uint8)
        bright[:, :320] = 200  # mean above the dark threshold: single pass only
        self.assertEqual(max(b[4] for b in detector(bright)), np.float32(0.8))


class OutputDirTests(unittest.TestCase):
    def test_prepare_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fresh = pilot.prepare_output(root / "new" / "out")
            self.assertTrue(fresh.is_dir())
            empty = root / "empty"
            empty.mkdir()
            self.assertEqual(pilot.prepare_output(empty), empty)

            old = root / "old"
            (old / "ANIME").mkdir(parents=True)
            (old / pilot.REPORT_NAME).write_text("x", encoding="utf-8")
            (old / "ANIME" / "stale.webp").write_bytes(b"x")
            with self.assertRaisesRegex(FileExistsError, "--overwrite"):
                pilot.prepare_output(old)
            self.assertTrue((old / "ANIME" / "stale.webp").exists())
            pilot.prepare_output(old, overwrite=True)
            self.assertTrue(old.is_dir())
            self.assertEqual(list(old.iterdir()), [])

            foreign = root / "foreign"
            foreign.mkdir()
            (foreign / "keep.txt").write_text("x", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "bukan keluaran pilot"):
                pilot.prepare_output(foreign, overwrite=True)
            self.assertTrue((foreign / "keep.txt").exists())

            not_dir = root / "file.txt"
            not_dir.write_text("x", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                pilot.prepare_output(not_dir, overwrite=True)


if __name__ == "__main__":
    unittest.main()

