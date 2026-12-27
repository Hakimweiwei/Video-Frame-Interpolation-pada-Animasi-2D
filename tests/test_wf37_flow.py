"""CPU-only synthetic unit tests for WF #37 Paket A (#519): scripts/anime_v3/wf37_flow.py."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TestWF37Flow(unittest.TestCase):
    def test_01_static_invariants_lazy_torch_and_zero_ast_assert(self) -> None:
        mod_p = REPO_ROOT / "scripts" / "anime_v3" / "wf37_flow.py"
        tst_p = REPO_ROOT / "tests" / "test_wf37_flow.py"
        for p in (mod_p, tst_p):
            self.assertTrue(p.is_file(), f"Missing {p}")
            tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
            asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            self.assertEqual(len(asserts), 0, f"AST assert forbidden in {p}: {asserts}")

        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                (
                    "import sys; "
                    "import scripts.anime_v3.wf37_flow as m; "
                    "print('TORCH=' + str('torch' in sys.modules)); "
                    "print('LPIPS=' + str('lpips' in sys.modules))"
                ),
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("TORCH=False", proc.stdout, proc.stdout)
        self.assertIn("LPIPS=False", proc.stdout, proc.stdout)

    def test_02_per_axis_rescaling_1080p_and_anisotropic_and_mock_raft(self) -> None:
        import torch
        from scripts.anime_v3.wf37_flow import estimate_raft_bidir_flow, rescale_flow_per_axis

        # 1) 1024x576 -> 1920x1080 exact 1.875x per axis
        f_lo = torch.zeros((1, 2, 576, 1024), dtype=torch.float32)
        f_lo[:, 0] = 8.0
        f_lo[:, 1] = -4.0
        f_hi = rescale_flow_per_axis(f_lo, (1080, 1920))
        self.assertEqual(tuple(f_hi.shape), (1, 2, 1080, 1920))
        self.assertAlmostEqual(float(f_hi[0, 0].mean().item()), 8.0 * 1.875, places=4)
        self.assertAlmostEqual(float(f_hi[0, 1].mean().item()), -4.0 * 1.875, places=4)

        # 2) Anisotropic scaling (32x64 -> 48x192 => sy=1.5, sx=3.0)
        f_aniso = torch.zeros((1, 2, 32, 64), dtype=torch.float32)
        f_aniso[:, 0] = 5.0
        f_aniso[:, 1] = -2.0
        f_aniso_hi = rescale_flow_per_axis(f_aniso, (48, 192))
        self.assertEqual(tuple(f_aniso_hi.shape), (1, 2, 48, 192))
        self.assertAlmostEqual(float(f_aniso_hi[0, 0].mean().item()), 15.0, places=4)
        self.assertAlmostEqual(float(f_aniso_hi[0, 1].mean().item()), -3.0, places=4)

        # 3) estimate_raft_bidir_flow calls RAFT once per direction without RIFE padding and rescales per axis
        calls = []

        class _MockRAFT:
            def __call__(self, x0, x1, num_flow_updates=20):
                calls.append((tuple(x0.shape), int(num_flow_updates)))
                b, _, fh, fw = x0.shape
                out = torch.zeros((b, 2, fh, fw), dtype=torch.float32)
                if len(calls) == 1:
                    out[:, 0] = 4.0
                    out[:, 1] = 2.0
                else:
                    out[:, 0] = -4.0
                    out[:, 1] = -2.0
                return [out]

        img0 = torch.full((1, 3, 48, 96), 0.25, dtype=torch.float32)
        img1 = torch.full((1, 3, 48, 96), 0.75, dtype=torch.float32)
        f01, f10 = estimate_raft_bidir_flow(_MockRAFT(), img0, img1, flow_hw=(32, 64), iters=12)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], ((1, 3, 32, 64), 12))
        self.assertEqual(calls[1], ((1, 3, 32, 64), 12))
        self.assertEqual(tuple(f01.shape), (1, 2, 48, 96))
        self.assertAlmostEqual(float(f01[0, 0].mean().item()), 6.0, places=4)
        self.assertAlmostEqual(float(f01[0, 1].mean().item()), 3.0, places=4)
        self.assertAlmostEqual(float(f10[0, 0].mean().item()), -6.0, places=4)
        self.assertAlmostEqual(float(f10[0, 1].mean().item()), -3.0, places=4)

    def test_03_pure_translation_sign_and_zero_ghost_reconstruction(self) -> None:
        import torch
        from scripts.anime_v3.wf37_flow import (
            STATE_BOTH_CONSISTENT,
            reverse_bidir_flow_two_den,
            warp_device_safe,
        )

        h, w = 64, 96
        dx = 16
        # Sharp vertical 2-px line translating +16 px from x=24..26 in img0 to x=40..42 in img1
        # Midpoint GT at t=0.5 has the line at x=32..34
        img0 = torch.full((1, 3, h, w), 0.9, dtype=torch.float32)
        img1 = torch.full((1, 3, h, w), 0.9, dtype=torch.float32)
        gt_mid = torch.full((1, 3, h, w), 0.9, dtype=torch.float32)
        img0[:, :, 16:48, 24:26] = 0.1
        img1[:, :, 16:48, 24 + dx : 26 + dx] = 0.1
        gt_mid[:, :, 16:48, 24 + dx // 2 : 26 + dx // 2] = 0.1

        f01 = torch.zeros((1, 2, h, w), dtype=torch.float32)
        f10 = torch.zeros((1, 2, h, w), dtype=torch.float32)
        f01[:, 0] = float(dx)
        f10[:, 0] = float(-dx)

        flow_b0 = torch.zeros((1, 4, h, w), dtype=torch.float32)
        mask_b0 = torch.full((1, 1, h, w), 0.25, dtype=torch.float32)

        res = reverse_bidir_flow_two_den(img0, img1, f01, f10, flow_b0, mask_b0, t=0.5)
        # Interior strip x in [20, 76] is visible in both img0 and img1 under +16 px translation
        sl = (0, slice(None), slice(16, 48), slice(20, 76))
        self.assertTrue(bool((res["state_map"][0, 0, 16:48, 20:76] == STATE_BOTH_CONSISTENT).all().item()))
        self.assertAlmostEqual(float(res["flow_init"][0, 0, 16:48, 20:76].mean().item()), -8.0, places=4)
        self.assertAlmostEqual(float(res["flow_init"][0, 1, 16:48, 20:76].mean().item()), 0.0, places=4)
        self.assertAlmostEqual(float(res["flow_init"][0, 2, 16:48, 20:76].mean().item()), 8.0, places=4)
        self.assertAlmostEqual(float(res["flow_init"][0, 3, 16:48, 20:76].mean().item()), 0.0, places=4)
        self.assertAlmostEqual(float(res["mask_init"][0, 0, 16:48, 20:76].abs().max().item()), 0.0, places=5)

        w0 = warp_device_safe(img0, res["flow_init"][:, 0:2])
        w1 = warp_device_safe(img1, res["flow_init"][:, 2:4])
        m = torch.sigmoid(res["mask_init"])
        pred = w0 * m + w1 * (1.0 - m)
        max_err = float((pred[sl] - gt_mid[sl]).abs().max().item())
        self.assertLess(max_err, 1e-4)

    def test_04_one_sided_occlusion_only_a_and_only_c_logits_and_projection(self) -> None:
        import torch
        from scripts.anime_v3.wf37_flow import (
            STATE_BOTH_CONSISTENT,
            STATE_ONLY_A,
            STATE_ONLY_C,
            reverse_bidir_flow_two_den,
        )

        # Foreground block [x=24..40] moves +16 px -> [x=40..56] in img1, over static background (flow=0).
        # At midpoint t=0.5:
        #   - Disoccluded in img0, visible ONLY in img1 (C): background x in [24..32) (den_0=0, den_1>0) -> logit -3.0
        #   - Sprite at midpoint: x in [32..48) -> BOTH_CONSISTENT, F_t0=(-8,0), F_t1=(+8,0), logit 0.0
        #   - Occluded in img1, visible ONLY in img0 (A): background x in [48..56) (den_0>0, den_1=0) -> logit +3.0
        h, w = 48, 80
        img0 = torch.full((1, 3, h, w), 0.8, dtype=torch.float32)
        img1 = torch.full((1, 3, h, w), 0.8, dtype=torch.float32)
        img0[:, :, 12:36, 24:40] = 0.2
        img1[:, :, 12:36, 40:56] = 0.2

        f01 = torch.zeros((1, 2, h, w), dtype=torch.float32)
        f10 = torch.zeros((1, 2, h, w), dtype=torch.float32)
        f01[:, 0, 12:36, 24:40] = 16.0
        f10[:, 0, 12:36, 40:56] = -16.0

        flow_b0 = torch.full((1, 4, h, w), 99.0, dtype=torch.float32)
        mask_b0 = torch.full((1, 1, h, w), 0.5, dtype=torch.float32)

        res = reverse_bidir_flow_two_den(img0, img1, f01, f10, flow_b0, mask_b0, t=0.5)
        st = res["state_map"][0, 0]
        mk = res["mask_init"][0, 0]
        fl = res["flow_init"][0]

        # ONLY_C strip (interior [25..31])
        self.assertTrue(bool((st[14:34, 25:31] == STATE_ONLY_C).all().item()))
        self.assertAlmostEqual(float(mk[14:34, 25:31].mean().item()), -3.0, places=4)
        self.assertAlmostEqual(float(fl[:, 14:34, 25:31].abs().max().item()), 0.0, places=4)

        # Sprite BOTH_CONSISTENT strip (interior [33..47])
        self.assertTrue(bool((st[14:34, 33:47] == STATE_BOTH_CONSISTENT).all().item()))
        self.assertAlmostEqual(float(mk[14:34, 33:47].abs().max().item()), 0.0, places=4)
        self.assertAlmostEqual(float(fl[0, 14:34, 33:47].mean().item()), -8.0, places=2)
        self.assertAlmostEqual(float(fl[2, 14:34, 33:47].mean().item()), 8.0, places=2)

        # ONLY_A strip (interior [49..55])
        self.assertTrue(bool((st[14:34, 49:55] == STATE_ONLY_A).all().item()))
        self.assertAlmostEqual(float(mk[14:34, 49:55].mean().item()), 3.0, places=4)
        self.assertAlmostEqual(float(fl[:, 14:34, 49:55].abs().max().item()), 0.0, places=4)

    def test_05_bilateral_hole_and_conflict_fallback_to_block0(self) -> None:
        import torch
        from scripts.anime_v3.wf37_flow import STATE_HOLE_OR_INVALID, reverse_bidir_flow_two_den

        h, w = 48, 80
        img0 = torch.full((1, 3, h, w), 0.5, dtype=torch.float32)
        img1 = torch.full((1, 3, h, w), 0.5, dtype=torch.float32)
        flow_b0 = torch.full((1, 4, h, w), 1.25, dtype=torch.float32)
        mask_b0 = torch.full((1, 1, h, w), -0.75, dtype=torch.float32)

        # 1) Bilateral hole: left half moves left (-20), right half moves right (+20) in both directions -> empty center
        f01_hole = torch.zeros((1, 2, h, w), dtype=torch.float32)
        f10_hole = torch.zeros((1, 2, h, w), dtype=torch.float32)
        f01_hole[:, 0, :, :40] = -20.0
        f01_hole[:, 0, :, 40:] = 20.0
        f10_hole[:, 0, :, :40] = -20.0
        f10_hole[:, 0, :, 40:] = 20.0
        res_h = reverse_bidir_flow_two_den(img0, img1, f01_hole, f10_hole, flow_b0, mask_b0, t=0.5)
        self.assertTrue(bool((res_h["state_map"][0, 0, :, 34:46] == STATE_HOLE_OR_INVALID).all().item()))
        self.assertFalse(bool(res_h["valid_mask"][0, 0, :, 34:46].any().item()))
        self.assertTrue(torch.equal(res_h["flow_init"][:, :, :, 34:46], flow_b0[:, :, :, 34:46]))
        self.assertTrue(torch.equal(res_h["mask_init"][:, :, :, 34:46], mask_b0[:, :, :, 34:46]))

        # 2) Bilateral conflict: both f01 and f10 point +16 px (contradictory motions landing on same midpoint pixels)
        f01_conf = torch.zeros((1, 2, h, w), dtype=torch.float32)
        f10_conf = torch.zeros((1, 2, h, w), dtype=torch.float32)
        f01_conf[:, 0] = 16.0
        f10_conf[:, 0] = 16.0
        res_c = reverse_bidir_flow_two_den(img0, img1, f01_conf, f10_conf, flow_b0, mask_b0, t=0.5)
        self.assertTrue(bool(res_c["conflict_mask"][0, 0, :, 20:60].all().item()))
        self.assertFalse(bool(res_c["valid_mask"][0, 0, :, 20:60].any().item()))
        self.assertTrue(torch.equal(res_c["flow_init"][:, :, :, 20:60], flow_b0[:, :, :, 20:60]))
        self.assertTrue(torch.equal(res_c["mask_init"][:, :, :, 20:60], mask_b0[:, :, :, 20:60]))

    def test_06_discrete_selector_1_8_revalidation_and_separate_pad128_and_gate_off_parity(self) -> None:
        import torch
        from scripts.anime_v3.wf37_flow import (
            WF37FlowConfig,
            build_discrete_selector,
            compute_rife_pad,
            prepare_wf37_raft_init,
        )

        # 1) 1/8 coarse grid + native per-pixel revalidation
        h, w = 64, 64
        flow_b0 = torch.zeros((1, 4, h, w), dtype=torch.float32)
        flow_raft = torch.zeros((1, 4, h, w), dtype=torch.float32)
        valid = torch.ones((1, 1, h, w), dtype=torch.bool)

        # Isolated 1-px spike in cell (0,0) -> rejected by 1/8 cell_min_frac=0.25
        flow_raft[0, 0, 2, 2] = 20.0
        # Active 16x16 block [16:32, 16:32] with diff=10.0 (> 6.0)
        flow_raft[0, 0, 16:32, 16:32] = 10.0
        # Punch one sub-threshold pixel (diff=5.9 < 6.0) and one invalid pixel inside the active block
        flow_raft[0, 0, 20, 20] = 5.9
        valid[0, 0, 21, 21] = False
        # Sub-threshold block [40:56, 40:56] with diff=5.99 (< 6.0) -> rejected
        flow_raft[0, 2, 40:56, 40:56] = 5.99

        sel_res = build_discrete_selector(flow_raft, flow_b0, valid)
        sel = sel_res["selector"][0, 0]
        self.assertFalse(bool(sel[2, 2].item()))
        self.assertTrue(bool(sel[18, 18].item()))
        self.assertFalse(bool(sel[20, 20].item()))  # native per-pixel revalidation (< 6 px)
        self.assertFalse(bool(sel[21, 21].item()))  # native per-pixel revalidation (invalid)
        self.assertFalse(bool(sel[40:56, 40:56].any().item()))

        # 2) Separate pad128 with selector==0 in padding + gate-off exact parity
        nh, nw = 108, 192
        pad = compute_rife_pad(nh, nw, pad_factor=128)
        self.assertEqual(pad, (0, 64, 0, 20))
        ph, pw = nh + pad[3], nw + pad[1]
        img0 = torch.full((1, 3, nh, nw), 0.5, dtype=torch.float32)
        img1 = torch.full((1, 3, nh, nw), 0.5, dtype=torch.float32)
        f01 = torch.zeros((1, 2, nh, nw), dtype=torch.float32)
        f10 = torch.zeros((1, 2, nh, nw), dtype=torch.float32)
        f01[:, 0] = 20.0
        f10[:, 0] = -20.0

        fb0_pad = torch.randn((1, 4, ph, pw), dtype=torch.float32) * 0.1
        mb0_pad = torch.randn((1, 1, ph, pw), dtype=torch.float32) * 0.1
        out = prepare_wf37_raft_init(
            img0,
            img1,
            fb0_pad,
            mb0_pad,
            f_01_native=f01,
            f_10_native=f10,
            t=0.5,
            config=WF37FlowConfig(),
        )
        self.assertEqual(out["orig_hw"], (nh, nw))
        self.assertEqual(out["padded_hw"], (128, 256))
        # Selector & valid strictly 0 in padding
        self.assertFalse(bool(out["selector_padded"][:, :, nh:, :].any().item()))
        self.assertFalse(bool(out["selector_padded"][:, :, :, nw:].any().item()))
        self.assertFalse(bool(out["valid_padded"][:, :, nh:, :].any().item()))
        self.assertFalse(bool(out["valid_padded"][:, :, :, nw:].any().item()))
        # Padding in flow_l3_padded / mask_l3_padded bit-identical to block0
        self.assertTrue(torch.equal(out["flow_l3_padded"][:, :, nh:, :], fb0_pad[:, :, nh:, :]))
        self.assertTrue(torch.equal(out["flow_l3_padded"][:, :, :, nw:], fb0_pad[:, :, :, nw:]))
        self.assertTrue(torch.equal(out["mask_l3_padded"][:, :, nh:, :], mb0_pad[:, :, nh:, :]))
        self.assertTrue(torch.equal(out["mask_l3_padded"][:, :, :, nw:], mb0_pad[:, :, :, nw:]))

        # Gate-off identity: when RAFT flow matches block0 (diff < 6 px), selector=0 and L3 bit-identical to block0
        f01_zero = torch.zeros((1, 2, nh, nw), dtype=torch.float32)
        f10_zero = torch.zeros((1, 2, nh, nw), dtype=torch.float32)
        out_off = prepare_wf37_raft_init(
            img0,
            img1,
            fb0_pad,
            mb0_pad,
            f_01_native=f01_zero,
            f_10_native=f10_zero,
            t=0.5,
            config=WF37FlowConfig(),
        )
        self.assertFalse(bool(out_off["selector_native"].any().item()))
        self.assertTrue(torch.equal(out_off["flow_l3_padded"], fb0_pad))
        self.assertTrue(torch.equal(out_off["mask_l3_padded"], mb0_pad))

    def test_07_nonfinite_fail_closed_and_invalid_args(self) -> None:
        import torch
        from scripts.anime_v3.wf37_flow import prepare_wf37_raft_init, rescale_flow_per_axis

        bad_nan = torch.zeros((1, 2, 16, 16), dtype=torch.float32)
        bad_nan[0, 0, 0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            rescale_flow_per_axis(bad_nan, (32, 32))

        bad_inf = torch.zeros((1, 2, 16, 16), dtype=torch.float32)
        bad_inf[0, 1, 1, 1] = float("inf")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            rescale_flow_per_axis(bad_inf, (32, 32))

        img0 = torch.full((1, 3, 32, 32), 0.5, dtype=torch.float32)
        img1 = torch.full((1, 3, 32, 32), 0.5, dtype=torch.float32)
        fb0 = torch.zeros((1, 4, 128, 128), dtype=torch.float32)
        mb0 = torch.zeros((1, 1, 128, 128), dtype=torch.float32)
        f01 = torch.zeros((1, 2, 32, 32), dtype=torch.float32)
        f10 = torch.zeros((1, 2, 32, 32), dtype=torch.float32)

        for bad_t in (0.0, 1.0, -0.5, float("nan"), True):
            with self.assertRaises(ValueError):
                prepare_wf37_raft_init(img0, img1, fb0, mb0, f_01_native=f01, f_10_native=f10, t=bad_t)

        f01_bad = f01.clone()
        f01_bad[0, 0, 5, 5] = float("-inf")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            prepare_wf37_raft_init(img0, img1, fb0, mb0, f_01_native=f01_bad, f_10_native=f10, t=0.5)

        # Wrong padded shape rejected fail-closed
        with self.assertRaises(ValueError):
            prepare_wf37_raft_init(
                img0, img1, torch.zeros((1, 4, 64, 64)), torch.zeros((1, 1, 64, 64)), f_01_native=f01, f_10_native=f10
            )


if __name__ == "__main__":
    unittest.main()
