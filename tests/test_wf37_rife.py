"""CPU-only synthetic unit tests for WF #37 Paket B (#520): scripts/anime_v3/wf37_rife.py.

Zero GPU, zero real video/checkpoint inference, zero AST asserts.
"""

from __future__ import annotations

import ast
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class _SpyIFBlock:
    """Lightweight deterministic mock IFBlock that records its inputs and outputs small controlled residuals."""

    def __init__(self, idx: int, flow_bias: float = 0.0, mask_bias: float = 0.0, feat_scale: float = 1.0) -> None:
        self.idx = idx
        self.flow_bias = float(flow_bias)
        self.mask_bias = float(mask_bias)
        self.feat_scale = float(feat_scale)
        self.calls: List[dict] = []

    def __call__(self, x: Any, flow: Any = None, scale: int = 1) -> Tuple[Any, Any, Any]:
        import torch

        b, _, h, w = x.shape
        dev = x.device
        dtype = x.dtype
        self.calls.append(
            {
                "x_shape": tuple(x.shape),
                "has_flow": flow is not None,
                "flow_clone": (flow.detach().clone() if flow is not None else None),
                "x_tail_feat": (x[:, -8:].detach().clone() if flow is not None else None),
                "x_mask": (x[:, -9:-8].detach().clone() if flow is not None else None),
                "scale": int(scale),
            }
        )
        if flow is None:
            # block0: return small deterministic flow, mask, feat
            f_out = torch.full((b, 4, h, w), self.flow_bias, device=dev, dtype=dtype)
            m_out = torch.full((b, 1, h, w), self.mask_bias, device=dev, dtype=dtype)
            feat_out = torch.full((b, 8, h, w), 0.25 * self.feat_scale, device=dev, dtype=dtype)
            return f_out, m_out, feat_out
        # block1..4: return deterministic residual flow depending on warped RGB difference + flow_bias
        w0 = x[:, 0:3]
        w1 = x[:, 3:6]
        rgb_diff = (w0 - w1).mean(dim=1, keepdim=True)
        fd = torch.cat([rgb_diff * 0.5 + self.flow_bias] * 4, dim=1)
        m_out = x[:, -9:-8] + self.mask_bias + rgb_diff * 0.1
        feat_out = x[:, -8:] * self.feat_scale + 0.01
        return fd, m_out, feat_out


class _SpyIFNet:
    """Mock RIFE IFNet with identical interface to model/IFNet_HDv3.IFNet for fast CPU testing."""

    def __init__(self, *, nonfinite_block: int = -1) -> None:
        self.block0 = _SpyIFBlock(0, flow_bias=0.5, mask_bias=0.1, feat_scale=1.0)
        self.block1 = _SpyIFBlock(1, flow_bias=-0.2, mask_bias=0.2, feat_scale=0.9)
        self.block2 = _SpyIFBlock(2, flow_bias=-0.1, mask_bias=-0.1, feat_scale=0.95)
        self.block3 = _SpyIFBlock(3, flow_bias=0.05, mask_bias=0.15, feat_scale=1.0)
        self.block4 = _SpyIFBlock(4, flow_bias=0.02, mask_bias=0.05, feat_scale=1.0)
        self._nonfinite_block = int(nonfinite_block)

    def encode(self, img: Any) -> Any:
        import torch

        return torch.cat([img, img[:, :1]], dim=1) * 0.5

    def __call__(self, x: Any, timestep: float = 0.5, scale_list: Any = (16, 8, 4, 2, 1)) -> Tuple[Any, Any, Any]:
        import torch
        from model.warplayer import warp

        img0 = x[:, :3]
        img1 = x[:, 3:6]
        t_map = (x[:, :1].clone() * 0 + 1) * float(timestep)
        f0 = self.encode(img0)
        f1 = self.encode(img1)
        blocks = [self.block0, self.block1, self.block2, self.block3, self.block4]
        flow = None
        mask = None
        feat = None
        w0 = img0
        w1 = img1
        flow_list = []
        mask_list = []
        merged = []
        for i, blk in enumerate(blocks):
            if flow is None:
                flow, mask, feat = blk(torch.cat((img0, img1, f0, f1, t_map), 1), None, scale=scale_list[i])
            else:
                wf0 = warp(f0, flow[:, :2])
                wf1 = warp(f1, flow[:, 2:4])
                fd, m0, feat = blk(torch.cat((w0, w1, wf0, wf1, t_map, mask, feat), 1), flow, scale=scale_list[i])
                mask = m0
                flow = flow + fd
            if i == self._nonfinite_block:
                flow = flow.clone()
                flow[:, :, 0, 0] = float("nan")
            mask_list.append(mask)
            flow_list.append(flow)
            w0 = warp(img0, flow[:, :2])
            w1 = warp(img1, flow[:, 2:4])
            merged.append((w0, w1))
        mp = torch.sigmoid(mask)
        merged[4] = w0 * mp + w1 * (1.0 - mp)
        return flow_list, mask_list[4], merged


class TestWF37Rife(unittest.TestCase):
    def test_01_lazy_import_and_zero_ast_asserts(self) -> None:
        cmd = [
            sys.executable,
            "-B",
            "-c",
            (
                f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r}); "
                "import scripts.anime_v3.wf37_rife as m; "
                "print('torch' in sys.modules, 'lpips' in sys.modules)"
            ),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        self.assertEqual(proc.stdout.strip(), "False False")

        for rel in ("scripts/anime_v3/wf37_rife.py", "tests/test_wf37_rife.py"):
            p = REPO_ROOT / rel
            tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
            asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            self.assertEqual(asserts, [], f"AST assert ditemukan pada {rel}: {asserts}")

        from scripts.anime_v3.wf37_rife import configure_wf37_deterministic_fp32

        det = configure_wf37_deterministic_fp32()
        self.assertEqual(det["dtype"], "float32")
        self.assertTrue(det["cudnn_deterministic"])
        self.assertFalse(det["cudnn_benchmark"])
        self.assertFalse(det["cudnn_allow_tf32"])
        self.assertFalse(det["cuda_matmul_allow_tf32"])

    def test_02_zero_selector_parity_real_ifnet_and_fail_simulation(self) -> None:
        import torch
        from model.IFNet_HDv3 import IFNet
        from scripts.anime_v3.wf37_flow import WF37FlowConfig
        from scripts.anime_v3.wf37_rife import (
            WF37_PARITY_MAX_ABS_TOL,
            run_wf37_pair,
            verify_zero_selector_parity,
        )

        torch.manual_seed(37)
        backbone = IFNet().float().eval()
        for p in backbone.parameters():
            p.requires_grad_(False)

        # Non-multiple of 128 to exercise pad128 & native cropping
        img0 = torch.rand((1, 3, 70, 110), dtype=torch.float32)
        img1 = torch.rand((1, 3, 70, 110), dtype=torch.float32)

        parity = verify_zero_selector_parity(backbone, img0, img1, tol=WF37_PARITY_MAX_ABS_TOL, raise_on_fail=True)
        self.assertTrue(parity["passed"])
        self.assertEqual(parity["status"], "VALID")
        self.assertLessEqual(parity["max_abs"], 1e-6)
        self.assertEqual(parity["orig_hw"], [70, 110])
        self.assertEqual(parity["padded_hw"], [128, 128])

        # Natural zero selector via high diff_thresh_px in run_wf37_pair also preserves parity <= 1e-6
        f01 = torch.full((1, 2, 70, 110), 2.0, dtype=torch.float32)
        f10 = torch.full((1, 2, 70, 110), -2.0, dtype=torch.float32)
        cfg_zero_sel = WF37FlowConfig(diff_thresh_px=1e6)
        out = run_wf37_pair(
            backbone,
            img0,
            img1,
            f_01_native=f01,
            f_10_native=f10,
            arms=("L0", "L3"),
            flow_config=cfg_zero_sel,
            include_l2_composites=False,
            include_l3_clamp=True,
            include_pullback=True,
        )
        self.assertEqual(int(out["raft_init"]["selector_native"].sum().item()), 0)
        max_abs_l3 = float((out["arms"]["L0"]["merged_raw"] - out["arms"]["L3"]["merged_raw"]).abs().max().item())
        self.assertLessEqual(max_abs_l3, 1e-6)
        self.assertEqual(out["pullback"]["L3"]["denom"], 0)
        self.assertIsNone(out["pullback"]["L3"]["pulled_toward_l0_frac"])

        # Simulate parity failure (corrupting reference forward) -> TECHNICAL_INVALID
        class _DriftingRefIFNet(_SpyIFNet):
            def __call__(self, x: Any, timestep: float = 0.5, scale_list: Any = (16, 8, 4, 2, 1)) -> Tuple[Any, Any, Any]:
                fl, mk, mg = super().__call__(x, timestep=timestep, scale_list=scale_list)
                mg[4] = mg[4] + 0.05
                return fl, mk, mg

        bad_bb = _DriftingRefIFNet()
        res_fail = verify_zero_selector_parity(bad_bb, img0, img1, tol=1e-6, raise_on_fail=False)
        self.assertFalse(res_fail["passed"])
        self.assertEqual(res_fail["status"], "TECHNICAL_INVALID")
        self.assertGreater(res_fail["max_abs"], 1e-3)
        with self.assertRaises(RuntimeError):
            verify_zero_selector_parity(bad_bb, img0, img1, tol=1e-6, raise_on_fail=True)

    def test_03_arms_l0_l2_l3_l4_composites_and_reject_disallowed_arms(self) -> None:
        import torch
        from scripts.anime_v3.wf37_rife import WF37_COMPOSITE_KEYS, run_wf37_pair

        torch.manual_seed(101)
        bb = _SpyIFNet()
        h, w = 64, 80
        img0 = torch.rand((1, 3, h, w), dtype=torch.float32)
        img1 = torch.rand((1, 3, h, w), dtype=torch.float32)
        # Constant translation of +16px in x so diff vs block0 (~0.5px) >= 6px and selector activates
        f01 = torch.zeros((1, 2, h, w), dtype=torch.float32)
        f01[:, 0] = 16.0
        f10 = torch.zeros((1, 2, h, w), dtype=torch.float32)
        f10[:, 0] = -16.0

        # Disallowed arms (naive / post-block1 / empty) rejected fail-closed
        for bad_arms in ([], ("L1",), ("naive",), ("post_block1",), ("L0", "L5")):
            with self.assertRaises(ValueError):
                run_wf37_pair(bb, img0, img1, f_01_native=f01, f_10_native=f10, arms=bad_arms)

        out = run_wf37_pair(
            bb,
            img0,
            img1,
            f_01_native=f01,
            f_10_native=f10,
            arms=("L0", "L2", "L3", "L4"),
        )

        # Verify block0 ran ONCE, block1..4 ran 3 times (L0, L2, L3) and NOT for L4
        self.assertEqual(len(bb.block0.calls), 1)
        self.assertEqual(len(bb.block1.calls), 3)
        self.assertEqual(len(bb.block4.calls), 3)

        # Verify block1 received original feat_b0 (0.25 everywhere) for L0, L2, and L3
        for call in bb.block1.calls:
            self.assertTrue(call["has_flow"])
            feat_in = call["x_tail_feat"]
            self.assertAlmostEqual(float((feat_in - 0.25).abs().max().item()), 0.0, places=6)

        # Verify L2 and L3 injected flow != block0 flow (0.5) inside active region
        l0_b1_flow = bb.block1.calls[0]["flow_clone"]
        l2_b1_flow = bb.block1.calls[1]["flow_clone"]
        l3_b1_flow = bb.block1.calls[2]["flow_clone"]
        self.assertGreater(float((l2_b1_flow - l0_b1_flow).abs().max().item()), 5.0)
        self.assertGreater(float((l3_b1_flow - l0_b1_flow).abs().max().item()), 5.0)
        # Padding region (rows h..128, cols w..128) MUST preserve exact block0 flow
        self.assertAlmostEqual(float((l2_b1_flow[:, :, h:, :] - l0_b1_flow[:, :, h:, :]).abs().max().item()), 0.0, places=6)
        self.assertAlmostEqual(float((l3_b1_flow[:, :, :, w:] - l0_b1_flow[:, :, :, w:]).abs().max().item()), 0.0, places=6)

        # Verify 2x2 L2 composites match L4 (init/init) and L2 (final/final)
        comp = out["l2_composites"]
        self.assertIsNotNone(comp)
        self.assertEqual(tuple(comp.keys()), WF37_COMPOSITE_KEYS)
        for k in WF37_COMPOSITE_KEYS:
            self.assertEqual(tuple(comp[k].shape), (1, 3, h, w))
        self.assertAlmostEqual(
            float((comp["flow_init_mask_init"] - out["arms"]["L4"]["rgb"]).abs().max().item()), 0.0, places=6
        )
        self.assertAlmostEqual(
            float((comp["flow_final_mask_final"] - out["arms"]["L2"]["rgb"]).abs().max().item()), 0.0, places=6
        )
        # Cross composites must be distinct from each other since flow & mask both changed
        self.assertGreater(
            float((comp["flow_init_mask_final"] - comp["flow_init_mask_init"]).abs().max().item()), 1e-4
        )
        self.assertGreater(
            float((comp["flow_final_mask_init"] - comp["flow_init_mask_init"]).abs().max().item()), 1e-4
        )

    def test_04_pullback_diagnostics_and_empty_denom_na(self) -> None:
        import torch
        from scripts.anime_v3.wf37_rife import compute_pullback_diagnostics

        h, w = 16, 16
        f_init = torch.zeros((1, 4, h, w), dtype=torch.float32)
        f_init[:, 0] = 10.0
        f_l0 = torch.zeros((1, 4, h, w), dtype=torch.float32)  # distance from init to L0 = 10.0
        # 50% pull-back toward L0
        f_final_pull = torch.zeros((1, 4, h, w), dtype=torch.float32)
        f_final_pull[:, 0] = 5.0
        mask = torch.zeros((1, 1, h, w), dtype=torch.bool)
        mask[:, :, 4:12, 4:12] = True

        pb_pull = compute_pullback_diagnostics(f_init, f_final_pull, f_l0, mask)
        self.assertEqual(pb_pull["denom"], 64)
        self.assertAlmostEqual(pb_pull["shift_l2_mean_px"], 5.0, places=5)
        self.assertAlmostEqual(pb_pull["dist_init_to_l0_mean_px"], 10.0, places=5)
        self.assertAlmostEqual(pb_pull["dist_final_to_l0_mean_px"], 5.0, places=5)
        self.assertAlmostEqual(pb_pull["delta_dist_to_l0_mean_px"], 5.0, places=5)
        self.assertAlmostEqual(pb_pull["pulled_toward_l0_frac"], 1.0, places=5)
        self.assertAlmostEqual(pb_pull["pullback_proj_mean"], 0.5, places=5)

        # Moving away from L0
        f_final_away = torch.zeros((1, 4, h, w), dtype=torch.float32)
        f_final_away[:, 0] = 12.0
        pb_away = compute_pullback_diagnostics(f_init, f_final_away, f_l0, mask)
        self.assertAlmostEqual(pb_away["pulled_toward_l0_frac"], 0.0, places=5)
        self.assertAlmostEqual(pb_away["pullback_proj_mean"], -0.2, places=5)

        # Empty mask -> NA (None)
        empty = torch.zeros((1, 1, h, w), dtype=torch.bool)
        pb_empty = compute_pullback_diagnostics(f_init, f_final_pull, f_l0, empty)
        self.assertEqual(pb_empty["denom"], 0)
        self.assertIsNone(pb_empty["pulled_toward_l0_frac"])
        self.assertIsNone(pb_empty["pullback_proj_mean"])

    def test_05_l3_diagnostic_clamp_dilate16_feather4_exact_identity(self) -> None:
        import torch
        from scripts.anime_v3.wf37_rife import apply_l3_diagnostic_clamp

        h, w = 64, 64
        rgb_l0 = torch.full((1, 3, h, w), 0.2, dtype=torch.float32)
        rgb_l3 = torch.full((1, 3, h, w), 0.9, dtype=torch.float32)
        sel = torch.zeros((1, 1, h, w), dtype=torch.bool)
        cy, cx = 32, 32
        sel[:, :, cy, cx] = True

        cl = apply_l3_diagnostic_clamp(rgb_l3, rgb_l0, sel, dilate_px=16.0, feather_px=4.0)
        rgb_c = cl["rgb_clamp"]
        w_map = cl["weight_map"]
        dist = cl["dist_px"]

        # Inside d <= 12: exact L3
        self.assertAlmostEqual(float(w_map[0, 0, cy, cx].item()), 1.0, places=6)
        self.assertAlmostEqual(float(w_map[0, 0, cy, cx + 12].item()), 1.0, places=6)
        self.assertAlmostEqual(float(rgb_c[0, 0, cy, cx + 12].item()), 0.9, places=6)

        # Midpoint of 4px internal feather (d = 14 -> alpha = 0.5 -> 0.5*0.9 + 0.5*0.2 = 0.55)
        self.assertAlmostEqual(float(dist[0, 0, cy, cx + 14].item()), 14.0, places=5)
        self.assertAlmostEqual(float(w_map[0, 0, cy, cx + 14].item()), 0.5, places=5)
        self.assertAlmostEqual(float(rgb_c[0, 0, cy, cx + 14].item()), 0.55, places=5)
        self.assertTrue(bool(cl["feather_band_mask"][0, 0, cy, cx + 14].item()))

        # Outside d >= 16 (including 16-24px outer belt): exact bit-for-bit identity to L0
        outside = cl["outside_mask"]
        self.assertTrue(bool(outside[0, 0, cy, cx + 16].item()))
        self.assertTrue(bool(outside[0, 0, cy, cx + 20].item()))
        outside_diff = (rgb_c - rgb_l0).abs() * outside.float()
        self.assertEqual(float(outside_diff.max().item()), 0.0)

        # Empty selector -> exact identity to L0 everywhere
        empty_sel = torch.zeros((1, 1, h, w), dtype=torch.bool)
        cl_empty = apply_l3_diagnostic_clamp(rgb_l3, rgb_l0, empty_sel, dilate_px=16.0, feather_px=4.0)
        self.assertTrue(bool(cl_empty["outside_mask"].all().item()))
        self.assertEqual(float((cl_empty["rgb_clamp"] - rgb_l0).abs().max().item()), 0.0)

        # Invalid parameters rejected
        with self.assertRaises(ValueError):
            apply_l3_diagnostic_clamp(rgb_l3, rgb_l0, sel, dilate_px=0.0, feather_px=0.0)
        with self.assertRaises(ValueError):
            apply_l3_diagnostic_clamp(rgb_l3, rgb_l0, sel, dilate_px=8.0, feather_px=10.0)

    def test_06_nonfinite_fail_closed(self) -> None:
        import torch
        from scripts.anime_v3.wf37_rife import apply_l3_diagnostic_clamp, run_wf37_pair

        bb = _SpyIFNet()
        img0 = torch.rand((1, 3, 32, 32), dtype=torch.float32)
        img1 = torch.rand((1, 3, 32, 32), dtype=torch.float32)
        f01 = torch.zeros((1, 2, 32, 32), dtype=torch.float32)
        f10 = torch.zeros((1, 2, 32, 32), dtype=torch.float32)

        bad_img = img0.clone()
        bad_img[0, 0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            run_wf37_pair(bb, bad_img, img1, arms=("L0",))

        bad_f01 = f01.clone()
        bad_f01[0, 0, 0, 0] = float("inf")
        with self.assertRaises(ValueError):
            run_wf37_pair(bb, img0, img1, f_01_native=bad_f01, f_10_native=f10, arms=("L0", "L3"))

        sel = torch.zeros((1, 1, 32, 32), dtype=torch.bool)
        with self.assertRaises(ValueError):
            apply_l3_diagnostic_clamp(bad_img, img1, sel)

    def test_07_rev3_nonfinite_parity_reference_wrapper_and_f0_f1_validation(self) -> None:
        import json
        import torch
        from scripts.anime_v3.wf37_rife import (
            pad_rife_pair,
            run_block0_stage,
            run_blocks1_to_4_from_init,
            verify_zero_selector_parity,
        )

        # 1) Masked NaN in reference flow[4] on constant 70x110 image (grid_sample border-clamp keeps RGB finite!)
        const0 = torch.full((1, 3, 70, 110), 0.5, dtype=torch.float32)
        const1 = torch.full((1, 3, 70, 110), 0.5, dtype=torch.float32)
        bb_ref_flow_nan = _SpyIFNet(nonfinite_block=4)
        res_rf = verify_zero_selector_parity(bb_ref_flow_nan, const0, const1, tol=1e-6, raise_on_fail=False)
        self.assertFalse(res_rf["passed"])
        self.assertEqual(res_rf["status"], "TECHNICAL_INVALID")
        self.assertEqual(res_rf["reason"], "nonfinite_output")
        self.assertIsNone(res_rf["max_abs"])
        self.assertIsNone(res_rf["mean_abs"])
        json.dumps(res_rf, allow_nan=False)
        with self.assertRaises(RuntimeError):
            verify_zero_selector_parity(bb_ref_flow_nan, const0, const1, tol=1e-6, raise_on_fail=True)

        # 2) NaN in reference mask and NaN in reference RGB (merged[4])
        class _RefMaskNanIFNet(_SpyIFNet):
            def __call__(self, x: Any, timestep: float = 0.5, scale_list: Any = (16, 8, 4, 2, 1)) -> Tuple[Any, Any, Any]:
                fl, mk, mg = super().__call__(x, timestep=timestep, scale_list=scale_list)
                mk = mk.clone()
                mk[0, 0, 0, 0] = float("nan")
                return fl, mk, mg

        class _RefRgbNanIFNet(_SpyIFNet):
            def __call__(self, x: Any, timestep: float = 0.5, scale_list: Any = (16, 8, 4, 2, 1)) -> Tuple[Any, Any, Any]:
                fl, mk, mg = super().__call__(x, timestep=timestep, scale_list=scale_list)
                mg = list(mg)
                mg[4] = mg[4].clone()
                mg[4][0, 0, 0, 0] = float("nan")
                return fl, mk, mg

        for bad_ref_bb in (_RefMaskNanIFNet(), _RefRgbNanIFNet()):
            res_b = verify_zero_selector_parity(bad_ref_bb, const0, const1, tol=1e-6, raise_on_fail=False)
            self.assertFalse(res_b["passed"])
            self.assertEqual(res_b["status"], "TECHNICAL_INVALID")
            self.assertEqual(res_b["reason"], "nonfinite_output")
            self.assertIsNone(res_b["max_abs"])
            self.assertIsNone(res_b["mean_abs"])
            json.dumps(res_b, allow_nan=False)
            with self.assertRaises(RuntimeError):
                verify_zero_selector_parity(bad_ref_bb, const0, const1, tol=1e-6, raise_on_fail=True)

        # 3) NaN in wrapper block4 output -> caught and returned as TECHNICAL_INVALID when raise_on_fail=False
        class _WrapBlock4NanIFNet(_SpyIFNet):
            def __init__(self) -> None:
                super().__init__()
                orig_b4 = self.block4

                def _bad_b4(x: Any, flow: Any = None, scale: int = 1) -> Tuple[Any, Any, Any]:
                    fd, m0, feat = orig_b4(x, flow=flow, scale=scale)
                    if len(orig_b4.calls) >= 2:
                        fd = fd.clone()
                        fd[0, 0, 0, 0] = float("nan")
                    return fd, m0, feat

                self.block4 = _bad_b4  # type: ignore[assignment]

        bb_wrap_nan = _WrapBlock4NanIFNet()
        res_wn = verify_zero_selector_parity(bb_wrap_nan, const0, const1, tol=1e-6, raise_on_fail=False)
        self.assertFalse(res_wn["passed"])
        self.assertEqual(res_wn["status"], "TECHNICAL_INVALID")
        self.assertEqual(res_wn["reason"], "nonfinite_output")
        self.assertIsNone(res_wn["max_abs"])
        self.assertIsNone(res_wn["mean_abs"])
        json.dumps(res_wn, allow_nan=False)
        with self.assertRaises(RuntimeError):
            verify_zero_selector_parity(_WrapBlock4NanIFNet(), const0, const1, tol=1e-6, raise_on_fail=True)

        # 4) Exception contract preserved: non-nonfinite ValueError is NOT swallowed into TECHNICAL_INVALID
        with self.assertRaises(ValueError):
            verify_zero_selector_parity(_SpyIFNet(), const0, const1, tol=-1.0, raise_on_fail=False)
        with self.assertRaises(ValueError):
            verify_zero_selector_parity(
                _SpyIFNet(),
                const0,
                torch.full((1, 3, 64, 64), 0.5, dtype=torch.float32),
                tol=1e-6,
                raise_on_fail=False,
            )

        # 5) f0 / f1 validation in run_blocks1_to_4_from_init (#857)
        bb_ok = _SpyIFNet()
        pad_info = pad_rife_pair(const0, const1)
        b0 = run_block0_stage(bb_ok, pad_info["img0_pad"], pad_info["img1_pad"])
        bad_f0_nan = b0["f0"].clone()
        bad_f0_nan[0, 0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            run_blocks1_to_4_from_init(
                bb_ok,
                pad_info["img0_pad"],
                pad_info["img1_pad"],
                bad_f0_nan,
                b0["f1"],
                b0["timestep_map"],
                b0["flow_b0"],
                b0["mask_b0"],
                b0["feat_b0"],
            )
        bad_f1_ch = b0["f1"][:, :2]
        with self.assertRaises(ValueError):
            run_blocks1_to_4_from_init(
                bb_ok,
                pad_info["img0_pad"],
                pad_info["img1_pad"],
                b0["f0"],
                bad_f1_ch,
                b0["timestep_map"],
                b0["flow_b0"],
                b0["mask_b0"],
                b0["feat_b0"],
            )


if __name__ == "__main__":
    unittest.main()
