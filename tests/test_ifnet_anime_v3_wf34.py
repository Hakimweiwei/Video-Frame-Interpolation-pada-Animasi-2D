"""Unit test CPU-only WF #34 Paket A (#464): DamageGateNet v2, gradient decoupling, flow_twin FP32 & pre-pass helper."""

from __future__ import annotations

import ast
import hashlib
import inspect
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model import IFNet_AnimeV3 as m_v3


def _state_dict_sha256(sd: Dict[str, object]) -> str:
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        t = sd[k]
        h.update(k.encode("utf-8"))
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class TestIFNetAnimeV3WF34(unittest.TestCase):
    def test_01_static_invariants_lazy_torch_zero_assert_zero_lpips_and_v2_exports(self) -> None:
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
        asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        self.assertEqual(len(asserts), 0, f"Statement assert terlarang ditemukan di {m_v3.__file__}")

        # 0 LPIPS & 0 impor dari scripts/ di model/IFNet_AnimeV3.py
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn("lpips", alias.name.lower())
                    self.assertFalse(alias.name.startswith("scripts"))
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").lower()
                self.assertNotIn("lpips", mod)
                self.assertFalse(mod.startswith("scripts"))

        self.assertEqual(m_v3.SCHEMA_VERSION_H2_V2, "ifnet_anime_v3_h2_v2")
        self.assertEqual(m_v3.GATE_V2_INPUT_CHANNELS, 32)
        self.assertEqual(m_v3.GATE_V2_REFINE_CHANNELS, 15)
        self.assertIn(m_v3.SCHEMA_VERSION_H2_V2, m_v3.SUPPORTED_SCHEMA_VERSIONS)
        for name in (
            "SCHEMA_VERSION_H2_V2",
            "GATE_V2_INPUT_CHANNELS",
            "GATE_V2_REFINE_CHANNELS",
            "SUPPORTED_GATE_ARCH_VERSIONS",
        ):
            self.assertIn(name, m_v3.__all__)

        # Verifikasi struktur DamageGateNet v2 (32 ch, d1_proj, refine 2-layer, normal std=0.02 init)
        import torch

        torch.manual_seed(34)
        gate_v2 = m_v3.DamageGateNet(gate_arch_version="v2", base_channels=24, gate_dropout=0.1)
        self.assertEqual(gate_v2.in_channels, 32)
        self.assertEqual(gate_v2.expected_refine_extra_channels, 6)
        self.assertTrue(hasattr(gate_v2, "d1_proj"))
        self.assertTrue(hasattr(gate_v2, "refine_net"))
        self.assertIsNotNone(gate_v2.bottleneck_drop)
        self.assertGreater(float(gate_v2.out_half.weight.abs().max().item()), 0.0)
        self.assertGreater(float(gate_v2.refine_out.weight.abs().max().item()), 0.0)
        self.assertTrue(torch.equal(gate_v2.out_half.bias, torch.zeros_like(gate_v2.out_half.bias)))
        self.assertTrue(torch.equal(gate_v2.refine_out.bias, torch.zeros_like(gate_v2.refine_out.bias)))

        # Verifikasi 0-GT pada signature forward(), forward_fullframe_crop(), predict_base_crop_no_grad()
        for fn in (
            m_v3.IFNetAnimeV3.forward,
            m_v3.IFNetAnimeV3.forward_fullframe_crop,
            m_v3.IFNetAnimeV3.predict_base_crop_no_grad,
        ):
            sig = inspect.signature(fn)
            for forbidden in ("gt", "teacher_flow", "teacher_flow_t0", "vis_target", "clean_mask"):
                self.assertNotIn(forbidden, sig.parameters)

    def test_02_v2_step0_parity_bit_exact_determinism_and_predict_base_crop_no_grad(self) -> None:
        import torch
        from model.IFNet_HDv3 import IFNet

        torch.manual_seed(3402)
        base_net = IFNet().eval()
        pretrained_p = REPO_ROOT / "06_CHECKPOINTS" / "pretrained" / "flownet.pkl"
        if pretrained_p.is_file():
            m_v3.load_backbone_weights_strict(base_net, pretrained_p)
            mdl = m_v3.build_ifnet_anime_v3(
                backbone_ckpt_path=pretrained_p,
                enable_gated_residual_flow=True,
                gate_base_ch=16,
                gate_arch_version="v2",
                gate_dropout=0.1,
                device="cpu",
            ).eval()
        else:
            mdl = m_v3.build_ifnet_anime_v3(
                enable_gated_residual_flow=True,
                gate_base_ch=16,
                gate_arch_version="v2",
                gate_dropout=0.1,
                device="cpu",
            ).eval()
            mdl.backbone.load_state_dict(base_net.state_dict(), strict=True)
            mdl.sync_twin_from_backbone()

        self.assertEqual(mdl.schema_version, m_v3.SCHEMA_VERSION_H2_V2)
        self.assertEqual(mdl.gate_arch_version, "v2")
        self.assertTrue(mdl.detach_gate_in_flow)
        self.assertAlmostEqual(mdl.gate_dropout, 0.1)

        # 1) Full-frame forward() 128x128 & auto-padded 96x112
        x = torch.rand(1, 6, 128, 128, dtype=torch.float32)
        with torch.no_grad():
            _, _, mg_b = base_net(x, timestep=0.5, scale_list=list(m_v3.SCALE_10_LIST))
            fl_1, _, mg_1, aux_1 = mdl(x, timestep=0.5, return_aux=True)
            fl_2, _, mg_2, aux_2 = mdl(x, timestep=0.5, return_aux=True)

        # Bit-identical determinism in .eval() even with gate_dropout=0.1
        self.assertTrue(torch.equal(mg_1[4], mg_2[4]))
        self.assertTrue(torch.equal(aux_1["gate_prob"], aux_2["gate_prob"]))
        self.assertTrue(torch.equal(aux_1["delta_flow"], torch.zeros_like(aux_1["delta_flow"])))
        self.assertTrue(torch.equal(aux_1["pred"], aux_1["pred_base"]))
        self.assertLessEqual(float((mg_1[4] - mg_b[4]).abs().max().item()), 1e-5)
        self.assertEqual(aux_1["flow_twin"].dtype, torch.float32)
        self.assertEqual(fl_1[4].dtype, torch.float32)
        # Gate logits tidak mati di step-0 (std=0.02 init)
        self.assertGreater(float(aux_1["gate_logits_full"].abs().max().item()), 0.0)

        x_np = torch.rand(1, 6, 96, 112, dtype=torch.float32)
        with torch.no_grad():
            _, _, mg_np, aux_np = mdl(x_np, timestep=0.5, orig_hw=(96, 112), return_aux=True)
        self.assertEqual(tuple(mg_np[4].shape), (1, 3, 96, 112))
        self.assertEqual(tuple(aux_np["flow_twin"].shape), (1, 4, 96, 112))
        self.assertTrue(torch.equal(aux_np["pred"], aux_np["pred_base"]))

        # 2) forward_fullframe_crop() + predict_base_crop_no_grad() bit-exact parity
        x_full = torch.rand(2, 6, 256, 256, dtype=torch.float32)
        inner_boxes = [(32, 32, 64, 64), (128, 96, 64, 64)]
        with torch.no_grad():
            _, _, mg_c, aux_c = mdl.forward_fullframe_crop(
                x_full, inner_boxes=inner_boxes, margin=32, timestep=0.5, return_aux=True
            )
            pred_base_fast = mdl.predict_base_crop_no_grad(
                x_full, inner_boxes=inner_boxes, margin=32, timestep=0.5
            )
        self.assertEqual(tuple(pred_base_fast.shape), (2, 3, 64, 64))
        self.assertTrue(torch.equal(pred_base_fast, aux_c["pred_base"]))
        self.assertTrue(torch.equal(aux_c["pred"], aux_c["pred_base"]))
        self.assertTrue(torch.equal(aux_c["delta_flow"], torch.zeros_like(aux_c["delta_flow"])))

        # 3) Cek langsung rentang & jumlah kanal _build_gate_inputs(..., gate_arch_version="v2")
        with torch.no_grad():
            i0 = torch.rand(1, 3, 64, 64)
            i1 = torch.rand(1, 3, 64, 64)
            w0 = torch.rand(1, 3, 64, 64)
            w1 = torch.rand(1, 3, 64, 64)
            pb = 0.5 * (w0 + w1)
            mp = torch.full((1, 1, 64, 64), 0.5)
            fb = torch.randn(1, 4, 64, 64) * 4.0
            g32, r6 = m_v3.IFNetAnimeV3._build_gate_inputs(
                i0, i1, w0, w1, pb, mp, fb, gate_arch_version="v2"
            )
        self.assertEqual(tuple(g32.shape), (1, 32, 64, 64))
        self.assertEqual(tuple(r6.shape), (1, 6, 64, 64))
        self.assertTrue(bool(torch.isfinite(g32).all().item()))
        self.assertTrue(bool(torch.isfinite(r6).all().item()))
        # one_minus_ssim_w0w1 (ch 29), rel_abs_w (ch 30), dark_ridge_pred (ch 31)
        self.assertGreaterEqual(float(g32[:, 29].min().item()), 0.0)
        self.assertLessEqual(float(g32[:, 29].max().item()), 1.0)
        self.assertGreaterEqual(float(g32[:, 30].min().item()), 0.0)
        self.assertLessEqual(float(g32[:, 30].max().item()), 1.0)
        self.assertGreaterEqual(float(g32[:, 31].min().item()), 0.0)

    def test_03_detach_gate_in_flow_gradient_decoupling_flow_twin_fp32_and_backbone_immutability(self) -> None:
        import torch

        torch.manual_seed(3403)
        mdl = m_v3.build_ifnet_anime_v3(
            enable_gated_residual_flow=True,
            gate_base_ch=16,
            gate_arch_version="v2",
            detach_gate_in_flow=True,
            gate_dropout=0.1,
            device="cpu",
        ).train()
        with torch.no_grad():
            mdl.res_block4.lastconv[0].weight.add_(0.01)

        x_full = torch.rand(1, 6, 256, 256, dtype=torch.float32)

        # A) Backward HANYA dari pred + flow_list[4]: damage_gate wajib 0 / None grad; twin & vis wajib hidup
        mdl.zero_grad(set_to_none=True)
        fl_c, _, _, aux_c = mdl.forward_fullframe_crop(
            x_full, inner_boxes=[(32, 32, 64, 64)], margin=32, timestep=0.5, return_aux=True
        )
        loss_flow_pred = aux_c["pred"].mean() + 0.1 * fl_c[4].pow(2).mean() + 0.05 * aux_c["vis_logits"]["vis4"].pow(2).mean()
        loss_flow_pred.backward()

        for name, p in mdl.damage_gate.named_parameters():
            self.assertIsNone(p.grad, f"damage_gate.{name} tidak boleh menerima gradien dari pred/flow saat detach_gate_in_flow=True")
        for blk_name in ("res_block2", "res_block3", "res_block4"):
            blk = getattr(mdl, blk_name)
            grads = [p.grad for p in blk.parameters() if p.grad is not None]
            self.assertGreater(len(grads), 0, f"{blk_name} wajib menerima gradien")
            self.assertGreater(max(float(g.abs().max().item()) for g in grads), 0.0)
        self.assertIsNotNone(mdl.alpha_raw.grad)
        self.assertTrue(bool(torch.isfinite(mdl.alpha_raw.grad).all().item()))

        # Sama untuk full-frame forward()
        mdl.zero_grad(set_to_none=True)
        fl_f, _, _, aux_f = mdl(x_full[:, :, :128, :128], timestep=0.5, return_aux=True)
        (aux_f["pred"].mean() + 0.1 * fl_f[4].pow(2).mean()).backward()
        for name, p in mdl.damage_gate.named_parameters():
            self.assertIsNone(p.grad, f"full-frame damage_gate.{name} wajib None grad saat detach_gate_in_flow=True")

        # B) Backward dari gate_logits_full pada step-0 (sebelum optimizer step): UNet body wajib langsung punya gradien hidup
        mdl.zero_grad(set_to_none=True)
        _, _, _, aux_g = mdl.forward_fullframe_crop(
            x_full, inner_boxes=[(32, 32, 64, 64)], margin=32, timestep=0.5, return_aux=True
        )
        aux_g["gate_logits_full"].pow(2).mean().backward()
        for sub_name in ("enc1", "bottleneck", "dec1", "d1_proj", "refine_net", "out_half", "refine_out"):
            sub = getattr(mdl.damage_gate, sub_name)
            grads = [p.grad for p in sub.parameters() if p.grad is not None]
            self.assertGreater(len(grads), 0, f"damage_gate.{sub_name} wajib punya gradien hidup di step-0")
            self.assertTrue(all(bool(torch.isfinite(g).all().item()) for g in grads))
            self.assertGreater(max(float(g.abs().max().item()) for g in grads), 0.0)

        # C) aux["flow_twin"] wajib FP32 meski di bawah BF16 autocast & mengalirkan gradien ungated ke res_block2..4
        mdl.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
            fl_amp_c, _, _, aux_amp_c = mdl.forward_fullframe_crop(
                x_full, inner_boxes=[(32, 32, 64, 64)], margin=32, timestep=0.5, return_aux=True
            )
            fl_amp_f, _, _, aux_amp_f = mdl(x_full[:, :, :128, :128], timestep=0.5, return_aux=True)
        self.assertEqual(aux_amp_c["flow_twin"].dtype, torch.float32)
        self.assertEqual(aux_amp_f["flow_twin"].dtype, torch.float32)
        self.assertEqual(fl_amp_c[4].dtype, torch.float32)
        self.assertEqual(fl_amp_f[4].dtype, torch.float32)
        (aux_amp_c["flow_twin"].pow(2).mean() + aux_amp_f["flow_twin"].pow(2).mean()).backward()
        for blk_name in ("res_block2", "res_block3", "res_block4"):
            blk = getattr(mdl, blk_name)
            grads = [p.grad for p in blk.parameters() if p.grad is not None]
            self.assertGreater(max(float(g.abs().max().item()) for g in grads), 0.0)
        for p in mdl.damage_gate.parameters():
            self.assertIsNone(p.grad)

        # D) Backbone SHA-256 wajib 100% immutable setelah 3 langkah optimizer
        bb_sha_before = _state_dict_sha256(mdl.backbone.state_dict())
        gate_sha_before = _state_dict_sha256(mdl.damage_gate.state_dict())
        twin_sha_before = _state_dict_sha256(mdl.res_block4.state_dict())
        opt = torch.optim.AdamW([p for p in mdl.parameters() if p.requires_grad], lr=1e-3)
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            _, _, _, aux_step = mdl.forward_fullframe_crop(
                x_full, inner_boxes=[(32, 32, 64, 64)], margin=32, timestep=0.5, return_aux=True
            )
            loss_step = (
                aux_step["pred"].mean()
                + 0.1 * aux_step["flow_twin"].pow(2).mean()
                + 0.2 * aux_step["gate_logits_full"].pow(2).mean()
            )
            loss_step.backward()
            opt.step()
        self.assertEqual(_state_dict_sha256(mdl.backbone.state_dict()), bb_sha_before)
        self.assertNotEqual(_state_dict_sha256(mdl.damage_gate.state_dict()), gate_sha_before)
        self.assertNotEqual(_state_dict_sha256(mdl.res_block4.state_dict()), twin_sha_before)

    def test_04_bottleneck_dropout2d_train_vs_eval(self) -> None:
        import torch

        torch.manual_seed(3404)
        gate = m_v3.DamageGateNet(gate_arch_version="v2", base_channels=16, gate_dropout=0.5)
        x32 = torch.randn(2, 32, 32, 32)
        r6 = torch.randn(2, 6, 32, 32)

        gate.eval()
        with torch.no_grad():
            _, l_e1, p_e1 = gate(x32, r6)
            _, l_e2, p_e2 = gate(x32, r6)
        self.assertTrue(torch.equal(l_e1, l_e2))
        self.assertTrue(torch.equal(p_e1, p_e2))

        gate.train()
        torch.manual_seed(101)
        _, l_t1, _ = gate(x32, r6)
        torch.manual_seed(202)
        _, l_t2, _ = gate(x32, r6)
        self.assertFalse(torch.equal(l_t1, l_t2), "Dropout2d pada bottleneck wajib aktif saat .train()")

    def test_05_checkpoint_roundtrip_v2_v1_legacy_and_l2_guards_compat(self) -> None:
        import torch
        from scripts.anime_v3.l2_guards import load_anime_v3_interpolator

        torch.manual_seed(3405)
        m_v2 = m_v3.build_ifnet_anime_v3(
            enable_gated_residual_flow=True,
            gate_base_ch=16,
            gate_arch_version="v2",
            detach_gate_in_flow=True,
            gate_dropout=0.1,
            device="cpu",
        ).eval()
        with torch.no_grad():
            m_v2.res_block4.lastconv[0].weight.add_(0.005)
            m_v2.damage_gate.out_half.bias.fill_(0.15)
            m_v2.alpha_raw.fill_(0.03)

        m_v1 = m_v3.build_ifnet_anime_v3(
            enable_gated_residual_flow=True,
            gate_base_ch=16,
            gate_arch_version="v1",
            device="cpu",
        ).eval()

        x = torch.rand(1, 6, 128, 128, dtype=torch.float32)
        with torch.no_grad():
            _, _, mg_v2_ref, aux_v2_ref = m_v2(x, timestep=0.5, return_aux=True)
            _, _, mg_v1_ref, aux_v1_ref = m_v1(x, timestep=0.5, return_aux=True)

        with tempfile.TemporaryDirectory() as td:
            p_v2 = Path(td) / "h2_v2.pt"
            p_v1 = Path(td) / "h2_v1.pt"
            p_v1_legacy_keys = Path(td) / "h2_v1_legacy_keys.pt"

            m_v3.save_anime_v3_checkpoint(m_v2, p_v2, metadata={"wf": 34, "arch_ver": "v2"})
            m_v3.save_anime_v3_checkpoint(m_v1, p_v1, metadata={"wf": 33, "arch_ver": "v1"})

            raw_v2 = torch.load(str(p_v2), map_location="cpu", weights_only=True)
            self.assertEqual(raw_v2["schema_version"], m_v3.SCHEMA_VERSION_H2_V2)
            self.assertEqual(raw_v2["gate_arch_version"], "v2")
            self.assertTrue(raw_v2["detach_gate_in_flow"])
            self.assertAlmostEqual(raw_v2["gate_dropout"], 0.1)

            # Simulasi checkpoint H2 v1 WF #33 lama tanpa kunci baru v2
            raw_v1_old = torch.load(str(p_v1), map_location="cpu", weights_only=True)
            for k_drop in ("gate_arch_version", "detach_gate_in_flow", "gate_dropout"):
                raw_v1_old.pop(k_drop, None)
            torch.save(raw_v1_old, str(p_v1_legacy_keys))

            loaded_v2, meta_v2 = m_v3.load_anime_v3_checkpoint(p_v2, device="cpu")
            loaded_v1, meta_v1 = m_v3.load_anime_v3_checkpoint(p_v1_legacy_keys, device="cpu")

            self.assertEqual(loaded_v2.schema_version, m_v3.SCHEMA_VERSION_H2_V2)
            self.assertEqual(loaded_v2.gate_arch_version, "v2")
            self.assertTrue(loaded_v2.detach_gate_in_flow)
            self.assertAlmostEqual(loaded_v2.gate_dropout, 0.1)
            self.assertEqual(meta_v2, {"wf": 34, "arch_ver": "v2"})

            self.assertEqual(loaded_v1.schema_version, m_v3.SCHEMA_VERSION_H2)
            self.assertEqual(loaded_v1.gate_arch_version, "v1")
            self.assertFalse(loaded_v1.detach_gate_in_flow)
            self.assertAlmostEqual(loaded_v1.gate_dropout, 0.0)
            self.assertEqual(meta_v1, {"wf": 33, "arch_ver": "v1"})

            with torch.no_grad():
                _, _, mg_v2_got, aux_v2_got = loaded_v2.eval()(x, timestep=0.5, return_aux=True)
                _, _, mg_v1_got, aux_v1_got = loaded_v1.eval()(x, timestep=0.5, return_aux=True)
            self.assertTrue(torch.equal(mg_v2_ref[4], mg_v2_got[4]))
            self.assertTrue(torch.equal(aux_v2_ref["gate_prob"], aux_v2_got["gate_prob"]))
            self.assertTrue(torch.equal(mg_v1_ref[4], mg_v1_got[4]))
            self.assertTrue(torch.equal(aux_v1_ref["gate_prob"], aux_v1_got["gate_prob"]))

            # Uji integrasi langsung l2_guards.load_anime_v3_interpolator dengan checkpoint H2 v2
            simple_fn, detailed_fn, dev_s, _, bmeta = load_anime_v3_interpolator(p_v2, device_str="cpu")
            self.assertEqual(dev_s, "cpu")
            self.assertEqual(bmeta["backend"], "anime_v3")
            rng = np.random.default_rng(34)
            fa = rng.integers(0, 256, size=(96, 112, 3), dtype=np.uint8)
            fc = rng.integers(0, 256, size=(96, 112, 3), dtype=np.uint8)
            res = detailed_fn(fa, fc, 0.5)
            self.assertEqual(res.pred_u8.shape, (96, 112, 3))
            self.assertTrue(np.array_equal(simple_fn(fa, fc, 0.5), res.pred_u8))

    def test_06_fail_closed_validation_and_checkpoint_mismatch(self) -> None:
        import torch

        for bad_arch in ("v3", "V2", "", 2, None):
            with self.assertRaises(ValueError):
                m_v3.build_ifnet_anime_v3(
                    enable_gated_residual_flow=True, gate_arch_version=bad_arch, device="cpu"  # type: ignore[arg-type]
                )
        for bad_det in (1, 0, "true", 0.5):
            with self.assertRaises(ValueError):
                m_v3.build_ifnet_anime_v3(
                    enable_gated_residual_flow=True, detach_gate_in_flow=bad_det, device="cpu"  # type: ignore[arg-type]
                )
        for bad_drop in (-0.1, 1.0, 1.5, float("nan"), float("inf"), True, "0.1"):
            with self.assertRaises(ValueError):
                m_v3.build_ifnet_anime_v3(
                    enable_gated_residual_flow=True, gate_dropout=bad_drop, device="cpu"  # type: ignore[arg-type]
                )

        m_v2 = m_v3.build_ifnet_anime_v3(
            enable_gated_residual_flow=True, gate_base_ch=16, gate_arch_version="v2", device="cpu"
        )
        m_v1 = m_v3.build_ifnet_anime_v3(
            enable_gated_residual_flow=True, gate_base_ch=16, gate_arch_version="v1", device="cpu"
        )

        with tempfile.TemporaryDirectory() as td:
            p_v2 = Path(td) / "v2.pt"
            p_v1 = Path(td) / "v1.pt"
            m_v3.save_anime_v3_checkpoint(m_v2, p_v2)
            m_v3.save_anime_v3_checkpoint(m_v1, p_v1)

            raw_v2 = torch.load(str(p_v2), map_location="cpu", weights_only=True)
            raw_v1 = torch.load(str(p_v1), map_location="cpu", weights_only=True)

            # 1) schema v1 + gate_arch_version="v2" -> ValueError
            bad1 = dict(raw_v1)
            bad1["gate_arch_version"] = "v2"
            p_bad1 = Path(td) / "bad1.pt"
            torch.save(bad1, str(p_bad1))
            with self.assertRaises(ValueError):
                m_v3.load_anime_v3_checkpoint(p_bad1, device="cpu")

            # 2) schema v2 + gate_arch_version="v1" -> ValueError
            bad2 = dict(raw_v2)
            bad2["gate_arch_version"] = "v1"
            p_bad2 = Path(td) / "bad2.pt"
            torch.save(bad2, str(p_bad2))
            with self.assertRaises(ValueError):
                m_v3.load_anime_v3_checkpoint(p_bad2, device="cpu")

            # 3) schema v2 + state_dict v1 (29ch enc1) -> ValueError
            bad3 = dict(raw_v2)
            bad3["state_dict"] = raw_v1["state_dict"]
            p_bad3 = Path(td) / "bad3.pt"
            torch.save(bad3, str(p_bad3))
            with self.assertRaises(ValueError):
                m_v3.load_anime_v3_checkpoint(p_bad3, device="cpu")

            # 4) schema v1 + state_dict v2 (32ch enc1) -> ValueError
            bad4 = dict(raw_v1)
            bad4["state_dict"] = raw_v2["state_dict"]
            p_bad4 = Path(td) / "bad4.pt"
            torch.save(bad4, str(p_bad4))
            with self.assertRaises(ValueError):
                m_v3.load_anime_v3_checkpoint(p_bad4, device="cpu")

            # 5) schema legacy + enable_gated_residual_flow=True -> ValueError
            bad5 = dict(raw_v1)
            bad5["schema_version"] = m_v3.SCHEMA_VERSION
            bad5["enable_gated_residual_flow"] = True
            p_bad5 = Path(td) / "bad5.pt"
            torch.save(bad5, str(p_bad5))
            with self.assertRaises(ValueError):
                m_v3.load_anime_v3_checkpoint(p_bad5, device="cpu")


if __name__ == "__main__":
    unittest.main()
