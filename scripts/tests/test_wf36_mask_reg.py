"""CPU unit tests for WF #36 Paket B: compute_mask_clean_reg in scripts/anime_v3/losses_v3.py."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class TestWF36MaskRegStatic(unittest.TestCase):
    def test_01_static_invariants_and_lazy_torch_import(self) -> None:
        losses_path = ROOT / "scripts" / "anime_v3" / "losses_v3.py"
        src = losses_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(losses_path))

        asserts = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        self.assertEqual(len(asserts), 0, f"Ditemukan AST assert di losses_v3.py: {len(asserts)}")

        lpips_hits = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "lpips" in alias.name.lower():
                        lpips_hits.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").lower()
                if "lpips" in mod or any("lpips" in a.name.lower() for a in node.names):
                    lpips_hits.append(mod or "from-import")
        self.assertEqual(lpips_hits, [], f"Import LPIPS terlarang di losses_v3.py: {lpips_hits}")

        cmd = [
            sys.executable,
            "-B",
            "-c",
            (
                "import sys; "
                f"sys.path.insert(0, {str(ROOT)!r}); "
                "import scripts.anime_v3.losses_v3 as m; "
                "assert 'torch' not in sys.modules, 'torch imported eagerly'; "
                "assert 'compute_mask_clean_reg' in m.__all__, 'missing from __all__'; "
                "assert callable(m.compute_mask_clean_reg), 'not callable'; "
                "print('OK')"
            ),
        ]
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
        self.assertEqual(
            proc.returncode,
            0,
            f"Lazy import check gagal: stdout={proc.stdout!r}, stderr={proc.stderr!r}",
        )
        self.assertIn("OK", proc.stdout)


class TestWF36MaskRegBehavior(unittest.TestCase):
    def test_02_exact_masked_l2_and_grad_isolation(self) -> None:
        import torch
        from scripts.anime_v3.losses_v3 import compute_mask_clean_reg

        dm = torch.tensor(
            [[[[1.0, -2.0], [3.0, 4.0]]]],
            dtype=torch.float32,
            requires_grad=True,
        )
        # Clean pixels: (0,0)=1.0, (0,1)=-2.0; damaged/non-clean: (1,0)=3.0, (1,1)=4.0
        clean = torch.tensor([[[[1.0, 0.8], [0.5, 0.0]]]], dtype=torch.float32)

        loss = compute_mask_clean_reg(dm, clean, w_tv=0.0)
        expected = (1.0**2 + (-2.0) ** 2) / 2.0  # 2.5
        self.assertEqual(loss.dtype, torch.float32)
        self.assertEqual(loss.ndim, 0)
        self.assertAlmostEqual(float(loss.item()), expected, places=6)

        loss.backward()
        self.assertIsNotNone(dm.grad)
        self.assertTrue(torch.isfinite(dm.grad).all())
        expected_grad = torch.tensor([[[[1.0, -2.0], [0.0, 0.0]]]], dtype=torch.float32)
        self.assertTrue(torch.allclose(dm.grad, expected_grad, atol=1e-6))

    def test_03_fp32_under_cpu_autocast_bfloat16(self) -> None:
        import torch
        from scripts.anime_v3.losses_v3 import compute_mask_clean_reg

        dm = torch.tensor([[[[0.25, -0.5], [1.5, -2.0]]]], dtype=torch.bfloat16, requires_grad=True)
        clean = torch.ones((1, 1, 2, 2), dtype=torch.bfloat16)

        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            loss = compute_mask_clean_reg(dm, clean, w_tv=0.1)

        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertIsNotNone(dm.grad)
        self.assertTrue(torch.isfinite(dm.grad).all())

    def test_04_nearest_resize_clean_v2(self) -> None:
        import torch
        import torch.nn.functional as F
        from scripts.anime_v3.losses_v3 import compute_mask_clean_reg

        dm = torch.arange(1, 17, dtype=torch.float32).reshape(1, 1, 4, 4)
        # 2x2 clean mask upscaled to 4x4 via nearest
        clean_small = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]], dtype=torch.float32)
        loss_up = compute_mask_clean_reg(dm, clean_small, w_tv=0.0)

        clean_ref = (F.interpolate(clean_small, size=(4, 4), mode="nearest") > 0.5).float()
        expected_up = float((((dm * dm) * clean_ref).sum() / clean_ref.sum()).item())
        self.assertAlmostEqual(float(loss_up.item()), expected_up, places=6)

        # 8x8 clean mask downscaled to 4x4 via nearest
        clean_big = torch.zeros((1, 1, 8, 8), dtype=torch.float32)
        clean_big[:, :, :4, :4] = 1.0
        loss_dn = compute_mask_clean_reg(dm, clean_big, w_tv=0.0)
        clean_dn_ref = (F.interpolate(clean_big, size=(4, 4), mode="nearest") > 0.5).float()
        expected_dn = float((((dm * dm) * clean_dn_ref).sum() / clean_dn_ref.sum()).item())
        self.assertAlmostEqual(float(loss_dn.item()), expected_dn, places=6)

    def test_05_tv_exact_formula_and_1x1_edge(self) -> None:
        import torch
        from scripts.anime_v3.losses_v3 import compute_mask_clean_reg

        dm = torch.tensor([[[[1.0, 3.0], [2.0, 6.0]]]], dtype=torch.float32, requires_grad=True)
        clean = torch.ones((1, 1, 2, 2), dtype=torch.float32)
        w_tv = 0.25

        loss = compute_mask_clean_reg(dm, clean, w_tv=w_tv)
        l2 = (1.0 + 9.0 + 4.0 + 36.0) / 4.0  # 12.5
        tv_h = (abs(2.0 - 1.0) + abs(6.0 - 3.0)) / 2.0  # 2.0
        tv_w = (abs(3.0 - 1.0) + abs(6.0 - 2.0)) / 2.0  # 3.0
        expected = l2 + w_tv * 0.5 * (tv_h + tv_w)  # 12.5 + 0.25 * 2.5 = 13.125
        self.assertAlmostEqual(float(loss.item()), expected, places=6)

        # 1x1 spatial edge case: TV must be 0 without error
        dm_1x1 = torch.tensor([[[[2.0]]]], dtype=torch.float32, requires_grad=True)
        clean_1x1 = torch.ones((1, 1, 1, 1), dtype=torch.float32)
        loss_1x1 = compute_mask_clean_reg(dm_1x1, clean_1x1, w_tv=0.5)
        self.assertAlmostEqual(float(loss_1x1.item()), 4.0, places=6)
        loss_1x1.backward()
        self.assertIsNotNone(dm_1x1.grad)
        self.assertTrue(torch.isfinite(dm_1x1.grad).all())

    def test_06_zero_clean_fallback_with_and_without_tv(self) -> None:
        import torch
        from scripts.anime_v3.losses_v3 import compute_mask_clean_reg

        dm0 = torch.tensor([[[[1.0, -3.0], [2.0, 5.0]]]], dtype=torch.float32, requires_grad=True)
        clean_empty = torch.zeros((1, 1, 2, 2), dtype=torch.float32)

        loss0 = compute_mask_clean_reg(dm0, clean_empty, w_tv=0.0)
        self.assertEqual(loss0.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss0).item())
        self.assertEqual(float(loss0.item()), 0.0)
        self.assertTrue(loss0.requires_grad)
        loss0.backward()
        self.assertIsNotNone(dm0.grad)
        self.assertTrue(torch.isfinite(dm0.grad).all())
        self.assertTrue(torch.allclose(dm0.grad, torch.zeros_like(dm0)))

        # With w_tv > 0.0, TV still contributes even when clean_v2 is all-zero
        dm1 = torch.tensor([[[[1.0, 3.0], [2.0, 6.0]]]], dtype=torch.float32, requires_grad=True)
        loss1 = compute_mask_clean_reg(dm1, clean_empty, w_tv=0.4)
        expected_tv_only = 0.4 * 0.5 * (2.0 + 3.0)  # 1.0
        self.assertAlmostEqual(float(loss1.item()), expected_tv_only, places=6)
        loss1.backward()
        self.assertIsNotNone(dm1.grad)
        self.assertTrue(torch.isfinite(dm1.grad).all())
        self.assertGreater(float(dm1.grad.abs().sum().item()), 0.0)

    def test_07_fail_closed_validation(self) -> None:
        import torch
        from scripts.anime_v3.losses_v3 import compute_mask_clean_reg

        ok_dm = torch.zeros((2, 1, 4, 4), dtype=torch.float32)
        ok_cln = torch.ones((2, 1, 4, 4), dtype=torch.float32)

        # Non-tensor inputs
        with self.assertRaises(ValueError):
            compute_mask_clean_reg([[[[0.0]]]], ok_cln)
        with self.assertRaises(ValueError):
            compute_mask_clean_reg(ok_dm, None)

        # Bad ndim / shape / batch / channels / zero dims
        with self.assertRaises(ValueError):
            compute_mask_clean_reg(torch.zeros((2, 4, 4)), ok_cln)
        with self.assertRaises(ValueError):
            compute_mask_clean_reg(torch.zeros((2, 2, 4, 4)), ok_cln)
        with self.assertRaises(ValueError):
            compute_mask_clean_reg(ok_dm, torch.ones((1, 1, 4, 4)))
        with self.assertRaises(ValueError):
            compute_mask_clean_reg(ok_dm, torch.ones((2, 2, 4, 4)))
        with self.assertRaises(ValueError):
            compute_mask_clean_reg(torch.zeros((0, 1, 4, 4)), torch.ones((0, 1, 4, 4)))
        with self.assertRaises(ValueError):
            compute_mask_clean_reg(ok_dm, torch.ones((2, 1, 0, 4)))

        # Non-finite delta_mask_logit
        dm_nan = ok_dm.clone()
        dm_nan[0, 0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            compute_mask_clean_reg(dm_nan, ok_cln)

        dm_inf = ok_dm.clone()
        dm_inf[0, 0, 1, 1] = float("inf")
        with self.assertRaises(ValueError):
            compute_mask_clean_reg(dm_inf, ok_cln)

        # Non-finite clean_v2
        cln_nan = ok_cln.clone()
        cln_nan[0, 0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            compute_mask_clean_reg(ok_dm, cln_nan)

        cln_ninf = ok_cln.clone()
        cln_ninf[0, 0, 0, 0] = float("-inf")
        with self.assertRaises(ValueError):
            compute_mask_clean_reg(ok_dm, cln_ninf)

        # Invalid w_tv
        for bad_w in (True, False, -0.01, float("nan"), float("inf"), "abc"):
            with self.assertRaises(ValueError, msg=f"w_tv={bad_w!r} seharusnya ditolak"):
                compute_mask_clean_reg(ok_dm, ok_cln, w_tv=bad_w)  # type: ignore[arg-type]

    def test_08_backward_compat_existing_losses(self) -> None:
        import torch
        from scripts.anime_v3.losses_v3 import (
            compute_anime_v3_losses,
            compute_delta_flow_clean_reg,
            compute_gate_loss,
        )

        torch.manual_seed(36)
        b, h, w = 2, 16, 16
        pred = torch.rand((b, 3, h, w), dtype=torch.float32, requires_grad=True)
        gt = torch.rand((b, 3, h, w), dtype=torch.float32)
        dmg = (torch.rand((b, 1, h, w)) > 0.5).float()
        cln = 1.0 - dmg
        cln_line = torch.zeros((b, 1, h, w), dtype=torch.float32)
        cln_line[:, :, :4, :4] = cln[:, :, :4, :4]

        out_v3 = compute_anime_v3_losses(
            {"pred": pred},
            {"gt": gt},
            w_dists=0.0,
            w_clean_anchor=0.0,
            w_clean_flow_anchor=0.0,
            w_teacher_flow=0.0,
            w_vis_bce=0.0,
        )
        self.assertTrue(torch.isfinite(out_v3["total_loss"]).item())

        logits = torch.randn((b, 1, h, w), dtype=torch.float32, requires_grad=True)
        prob = torch.sigmoid(logits)
        out_gate = compute_gate_loss(logits, prob, dmg, cln_line)
        self.assertTrue(torch.isfinite(out_gate["total"]).item())

        df = torch.randn((b, 4, h, w), dtype=torch.float32, requires_grad=True)
        reg_df = compute_delta_flow_clean_reg(df, cln, cln_line)
        self.assertTrue(torch.isfinite(reg_df).item())


if __name__ == "__main__":
    unittest.main()
