"""Unit test CPU-only WF #36 Paket A (#489): opt-in `enable_gated_twin_mask` di `model/IFNet_AnimeV3.py`."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model import IFNet_AnimeV3 as m_v3


class TestWF36GatedTwinMask(unittest.TestCase):
    def test_01_static_invariants_lazy_torch_zero_assert_zero_lpips_and_zero_new_params(self) -> None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        code = (
            "import sys; "
            "import model.IFNet_AnimeV3; "
            "print('TORCH_IN_MODULES=' + str('torch' in sys.modules))"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("TORCH_IN_MODULES=False", proc.stdout)

        src = Path(m_v3.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        self.assertEqual(asserts, [], f"Statement assert terlarang di {m_v3.__file__}: {asserts}")

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn("lpips", alias.name.lower())
            elif isinstance(node, ast.ImportFrom):
                self.assertNotIn("lpips", (node.module or "").lower())

        m_off = m_v3.build_ifnet_anime_v3(
            enable_gated_residual_flow=True,
            gate_base_ch=16,
            gate_arch_version="v2",
            enable_gated_twin_mask=False,
            device="cpu",
        )
        m_on = m_v3.build_ifnet_anime_v3(
            enable_gated_residual_flow=True,
            gate_base_ch=16,
            gate_arch_version="v2",
            enable_gated_twin_mask=True,
            device="cpu",
        )
        self.assertEqual(
            sum(p.numel() for p in m_off.parameters()),
            sum(p.numel() for p in m_on.parameters()),
        )
        self.assertEqual(list(m_off.state_dict().keys()), list(m_on.state_dict().keys()))

    def test_02_step0_parity_zero_and_default_off_bit_identical(self) -> None:
        import torch

        torch.manual_seed(3602)
        m_off = m_v3.build_ifnet_anime_v3(
            enable_gated_residual_flow=True,
            gate_base_ch=16,
            gate_arch_version="v2",
            enable_gated_twin_mask=False,
            device="cpu",
        ).eval()
        m_on = m_v3.build_ifnet_anime_v3(
            enable_gated_residual_flow=True,
            gate_base_ch=16,
            gate_arch_version="v2",
            enable_gated_twin_mask=True,
            device="cpu",
        ).eval()
        m_on.load_state_dict(m_off.state_dict(), strict=True)
        m_off.sync_twin_from_backbone()
        m_on.sync_twin_from_backbone()

        # Full-frame forward()
        x = torch.rand(1, 6, 128, 128, dtype=torch.float32)
        with torch.no_grad():
            _, ml_off, mg_off, aux_off = m_off(x, timestep=0.5, return_aux=True)
            _, ml_on, mg_on, aux_on = m_on(x, timestep=0.5, return_aux=True)

        self.assertNotIn("delta_mask_logit", aux_off)
        self.assertIn("delta_mask_logit", aux_on)
        self.assertEqual(aux_on["delta_mask_logit"].dtype, torch.float32)
        self.assertEqual(tuple(aux_on["delta_mask_logit"].shape), (1, 1, 128, 128))
        self.assertTrue(torch.equal(aux_on["delta_mask_logit"], torch.zeros_like(aux_on["delta_mask_logit"])))
        self.assertTrue(torch.equal(mg_on[4], mg_off[4]))
        self.assertTrue(torch.equal(mg_on[4], aux_on["pred_base"]))
        self.assertTrue(torch.equal(ml_on, ml_off))

        # forward_fullframe_crop()
        x_full = torch.rand(2, 6, 256, 256, dtype=torch.float32)
        inner_boxes = [(32, 32, 64, 64), (128, 96, 64, 64)]
        with torch.no_grad():
            _, ml_c_off, mg_c_off, aux_c_off = m_off.forward_fullframe_crop(
                x_full, inner_boxes=inner_boxes, margin=32, timestep=0.5, return_aux=True
            )
            _, ml_c_on, mg_c_on, aux_c_on = m_on.forward_fullframe_crop(
                x_full, inner_boxes=inner_boxes, margin=32, timestep=0.5, return_aux=True
            )

        self.assertNotIn("delta_mask_logit", aux_c_off)
        self.assertIn("delta_mask_logit", aux_c_on)
        self.assertEqual(aux_c_on["delta_mask_logit"].dtype, torch.float32)
        self.assertEqual(tuple(aux_c_on["delta_mask_logit"].shape), (2, 1, 64, 64))
        self.assertTrue(torch.equal(aux_c_on["delta_mask_logit"], torch.zeros_like(aux_c_on["delta_mask_logit"])))
        self.assertTrue(torch.equal(mg_c_on[4], mg_c_off[4]))
        self.assertTrue(torch.equal(mg_c_on[4], aux_c_on["pred_base"]))
        self.assertTrue(torch.equal(ml_c_on, ml_c_off))

    def test_03_gated_twin_mask_formula_crop_vs_fullframe_parity_and_gradients(self) -> None:
        import torch

        torch.manual_seed(3603)
        m_on = m_v3.build_ifnet_anime_v3(
            enable_gated_residual_flow=True,
            gate_base_ch=16,
            gate_arch_version="v2",
            detach_gate_in_flow=True,
            enable_gated_twin_mask=True,
            device="cpu",
        ).eval()
        m_off = m_v3.build_ifnet_anime_v3(
            enable_gated_residual_flow=True,
            gate_base_ch=16,
            gate_arch_version="v2",
            detach_gate_in_flow=True,
            enable_gated_twin_mask=False,
            device="cpu",
        ).eval()
        m_on.sync_twin_from_backbone()
        with torch.no_grad():
            # Perturb res_block4 mask + flow & set alpha_raw != 0 so both alpha*(v0-v1) and g*delta_mask are active
            m_on.res_block4.lastconv[0].weight.add_(0.02)
            m_on.res_block4.lastconv[0].bias.add_(0.15)
            m_on.alpha_raw.fill_(0.05)
        m_off.load_state_dict(m_on.state_dict(), strict=True)

        x = torch.rand(1, 6, 128, 128, dtype=torch.float32)
        with torch.no_grad():
            _, ml_f, mg_f, aux_f = m_on(x, timestep=0.5, return_aux=True)
            _, ml_f_off, _, _ = m_off(x, timestep=0.5, return_aux=True)
            _, ml_c, mg_c, aux_c = m_on.forward_fullframe_crop(
                x,
                inner_boxes=[(16, 16, 64, 64)],
                outer_boxes=[(0, 0, 128, 128)],
                timestep=0.5,
                return_aux=True,
            )

        # Exact formula check on full-frame: fused = base + alpha*(v0-v1) + g*delta_mask
        v4_f = aux_f["vis_probs"]["vis4"]
        exp_ml_f = (
            aux_f["mask_logit_base"]
            + m_on.alpha * (v4_f[:, 0:1] - v4_f[:, 1:2])
            + aux_f["gate_prob"] * aux_f["delta_mask_logit"]
        )
        self.assertLessEqual(float((ml_f - exp_ml_f).abs().max().item()), 1e-6)
        self.assertGreater(float(aux_f["delta_mask_logit"].abs().max().item()), 0.0)
        self.assertGreater(float((ml_f - ml_f_off).abs().max().item()), 0.0)
        exp_pred_f = aux_f["warped_img0"] * aux_f["mask_final"] + aux_f["warped_img1"] * (1.0 - aux_f["mask_final"])
        self.assertLessEqual(float((mg_f[4] - exp_pred_f).abs().max().item()), 1e-6)

        # Crop vs full-frame parity (outer covers entire 128x128 frame, inner is [16:80, 16:80])
        self.assertLessEqual(float((mg_c[4] - mg_f[4][:, :, 16:80, 16:80]).abs().max().item()), 1e-5)
        self.assertLessEqual(float((ml_c - ml_f[:, :, 16:80, 16:80]).abs().max().item()), 1e-5)
        self.assertLessEqual(
            float((aux_c["delta_mask_logit"] - aux_f["delta_mask_logit"][:, :, 16:80, 16:80]).abs().max().item()),
            1e-5,
        )

        # AMP BF16 FP32 dtype & decoupled gradient checks
        m_on.train()
        m_on.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
            _, _, _, aux_amp = m_on.forward_fullframe_crop(
                x,
                inner_boxes=[(16, 16, 64, 64)],
                outer_boxes=[(0, 0, 128, 128)],
                timestep=0.5,
                return_aux=True,
            )
        self.assertEqual(aux_amp["delta_mask_logit"].dtype, torch.float32)
        (aux_amp["pred"].float().mean() + 0.05 * aux_amp["delta_mask_logit"].pow(2).mean()).backward()

        # Gradient flows to res_block4, alpha_raw, vis4, while damage_gate stays decoupled (None grad)
        self.assertIsNotNone(m_on.res_block4.lastconv[0].weight.grad)
        self.assertGreater(float(m_on.res_block4.lastconv[0].weight.grad.abs().max().item()), 0.0)
        self.assertIsNotNone(m_on.alpha_raw.grad)
        self.assertGreater(float(m_on.alpha_raw.grad.abs().max().item()), 0.0)
        for name, p in m_on.damage_gate.named_parameters():
            self.assertIsNone(p.grad, f"damage_gate.{name} wajib None grad saat detach_gate_in_flow=True")

    def test_04_checkpoint_roundtrip_backward_compat_orig_hw_and_l2_guards(self) -> None:
        import torch
        from scripts.anime_v3.l2_guards import load_anime_v3_interpolator

        torch.manual_seed(3604)
        mdl = m_v3.build_ifnet_anime_v3(
            enable_gated_residual_flow=True,
            gate_base_ch=16,
            gate_arch_version="v2",
            detach_gate_in_flow=True,
            enable_gated_twin_mask=True,
            device="cpu",
        ).eval()
        with torch.no_grad():
            mdl.res_block4.lastconv[0].weight.add_(0.01)
            mdl.alpha_raw.fill_(0.03)

        x_np = torch.rand(1, 6, 96, 112, dtype=torch.float32)
        with torch.no_grad():
            _, _, mg_ref, aux_ref = mdl(x_np, timestep=0.5, orig_hw=(96, 112), return_aux=True)
        self.assertEqual(tuple(mg_ref[4].shape), (1, 3, 96, 112))
        self.assertEqual(tuple(aux_ref["delta_mask_logit"].shape), (1, 1, 96, 112))
        self.assertEqual(aux_ref["delta_mask_logit"].dtype, torch.float32)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            p_on = td_p / "wf36_mask_on.pt"
            m_v3.save_anime_v3_checkpoint(mdl, p_on, metadata={"wf": 36, "arm": "M"})

            raw = torch.load(str(p_on), map_location="cpu", weights_only=True)
            self.assertEqual(raw["schema_version"], m_v3.SCHEMA_VERSION_H2_V2)
            self.assertIs(raw["enable_gated_twin_mask"], True)

            loaded, meta = m_v3.load_anime_v3_checkpoint(p_on, device="cpu")
            self.assertIs(loaded.enable_gated_twin_mask, True)
            self.assertEqual(meta, {"wf": 36, "arm": "M"})
            with torch.no_grad():
                _, _, mg_got, aux_got = loaded.eval()(x_np, timestep=0.5, orig_hw=(96, 112), return_aux=True)
            self.assertTrue(torch.equal(mg_ref[4], mg_got[4]))
            self.assertTrue(torch.equal(aux_ref["delta_mask_logit"], aux_got["delta_mask_logit"]))

            # Backward-compat: checkpoint without enable_gated_twin_mask defaults cleanly to False
            p_legacy_v2 = td_p / "wf35_no_flag.pt"
            raw_old = dict(raw)
            raw_old.pop("enable_gated_twin_mask", None)
            torch.save(raw_old, str(p_legacy_v2))
            loaded_old, _ = m_v3.load_anime_v3_checkpoint(p_legacy_v2, device="cpu")
            self.assertIs(loaded_old.enable_gated_twin_mask, False)

            # l2_guards.load_anime_v3_interpolator compatibility on non-128-multiple orig_hw
            simple_fn, detailed_fn, dev_s, _, bmeta = load_anime_v3_interpolator(p_on, device_str="cpu")
            self.assertEqual(dev_s, "cpu")
            self.assertEqual(bmeta["backend"], "anime_v3")
            rng = np.random.default_rng(36)
            fa = rng.integers(0, 256, size=(96, 112, 3), dtype=np.uint8)
            fc = rng.integers(0, 256, size=(96, 112, 3), dtype=np.uint8)
            res = detailed_fn(fa, fc, 0.5)
            self.assertEqual(res.pred_u8.shape, (96, 112, 3))
            self.assertTrue(np.array_equal(simple_fn(fa, fc, 0.5), res.pred_u8))

    def test_05_fail_closed_validation(self) -> None:
        import torch

        for bad in (1, 0, "true", None):
            with self.assertRaises(ValueError):
                m_v3.build_ifnet_anime_v3(
                    enable_gated_residual_flow=True,
                    enable_gated_twin_mask=bad,  # type: ignore[arg-type]
                    device="cpu",
                )
        with self.assertRaises(ValueError):
            m_v3.build_ifnet_anime_v3(
                enable_gated_residual_flow=False,
                enable_gated_twin_mask=True,
                device="cpu",
            )

        mdl_h2 = m_v3.build_ifnet_anime_v3(
            enable_gated_residual_flow=True,
            gate_base_ch=16,
            gate_arch_version="v2",
            device="cpu",
        )
        mdl_leg = m_v3.build_ifnet_anime_v3(enable_gated_residual_flow=False, device="cpu")
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            p_h2 = td_p / "h2.pt"
            p_leg = td_p / "leg.pt"
            m_v3.save_anime_v3_checkpoint(mdl_h2, p_h2)
            m_v3.save_anime_v3_checkpoint(mdl_leg, p_leg)

            raw_h2 = torch.load(str(p_h2), map_location="cpu", weights_only=True)
            for idx, bad_val in enumerate((1, "true", None)):
                p_bad = td_p / f"bad_gtm_{idx}.pt"
                torch.save(dict(raw_h2, enable_gated_twin_mask=bad_val), str(p_bad))
                with self.assertRaises(ValueError):
                    m_v3.load_anime_v3_checkpoint(p_bad, device="cpu")

            raw_leg = torch.load(str(p_leg), map_location="cpu", weights_only=True)
            p_bad_leg = td_p / "bad_leg_gtm.pt"
            torch.save(dict(raw_leg, enable_gated_twin_mask=True), str(p_bad_leg))
            with self.assertRaises(ValueError):
                m_v3.load_anime_v3_checkpoint(p_bad_leg, device="cpu")


if __name__ == "__main__":
    unittest.main()
