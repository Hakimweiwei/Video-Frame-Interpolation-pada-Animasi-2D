"""Unit test CPU-only WF #33 Paket A (#454): H2 Gated Residual Flow di `model/IFNet_AnimeV3.py`."""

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
from typing import Dict, List
from unittest import mock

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


class TestIFNetAnimeV3WF33H2(unittest.TestCase):
    def test_01_static_invariants_lazy_torch_zero_assert_and_h2_exports(self) -> None:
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

        self.assertEqual(m_v3.SCHEMA_VERSION, "ifnet_anime_v3_ckpt_v1")
        self.assertEqual(m_v3.SCHEMA_VERSION_H2, "ifnet_anime_v3_h2_v1")
        self.assertEqual(m_v3.DEFAULT_GATE_BASE_CH, 24)
        self.assertEqual(m_v3.GATE_INPUT_CHANNELS, 29)
        for name in ("SCHEMA_VERSION_H2", "SUPPORTED_SCHEMA_VERSIONS", "DEFAULT_GATE_BASE_CH", "DamageGateNet"):
            self.assertIn(name, m_v3.__all__)

        # Verifikasi ukuran parameter DamageGateNet (base=24) berada di kisaran ~200K-560K
        gate = m_v3.DamageGateNet(in_channels=29, base_channels=24)
        n_gate_params = sum(p.numel() for p in gate.parameters())
        self.assertGreaterEqual(n_gate_params, 200_000)
        self.assertLessEqual(n_gate_params, 560_000)

        # Verifikasi 0-GT pada signature forward() dan forward_fullframe_crop()
        for fn in (m_v3.IFNetAnimeV3.forward, m_v3.IFNetAnimeV3.forward_fullframe_crop):
            sig = inspect.signature(fn)
            for forbidden in ("gt", "teacher_flow", "teacher_flow_t0", "vis_target", "clean_mask"):
                self.assertNotIn(forbidden, sig.parameters)

    def test_02_step0_parity_bit_exact_cpu_gt_none_and_aux_contract(self) -> None:
        import torch
        from model.IFNet_HDv3 import IFNet

        torch.manual_seed(17)
        base_net = IFNet().eval()
        pretrained_p = REPO_ROOT / "06_CHECKPOINTS" / "pretrained" / "flownet.pkl"
        if pretrained_p.is_file():
            m_v3.load_backbone_weights_strict(base_net, pretrained_p)
            h2_model = m_v3.build_ifnet_anime_v3(
                backbone_ckpt_path=pretrained_p,
                enable_gated_residual_flow=True,
                gate_base_ch=16,
                device="cpu",
            ).eval()
        else:
            h2_model = m_v3.build_ifnet_anime_v3(
                enable_gated_residual_flow=True,
                gate_base_ch=16,
                device="cpu",
            ).eval()
            h2_model.backbone.load_state_dict(base_net.state_dict(), strict=True)
            h2_model.sync_twin_from_backbone()

        self.assertEqual(h2_model.schema_version, m_v3.SCHEMA_VERSION_H2)
        self.assertFalse(hasattr(h2_model, "mask_res_head"))

        # 1) Full-frame forward() (128x128 & auto-padded 96x112)
        x = torch.rand(1, 6, 128, 128, dtype=torch.float32)
        with torch.no_grad():
            fl_b, mask_b, mg_b = base_net(x, timestep=0.5, scale_list=list(m_v3.SCALE_10_LIST))
            fl_h1, mask_h1, mg_h1, aux1 = h2_model(x, timestep=0.5, return_aux=True)
            fl_h2, mask_h2, mg_h2, aux2 = h2_model(x, timestep=0.5, return_aux=True)

        # Deterministik & 0-GT bit-identik
        self.assertTrue(torch.equal(mg_h1[4], mg_h2[4]))
        self.assertTrue(torch.equal(aux1["gate_prob"], aux2["gate_prob"]))

        # Step-0 parity: delta_flow == 0 bit-exact, g_init == 0.5, pred == pred_base bit-exact, vs IFNet <= 1e-5
        self.assertTrue(torch.equal(aux1["delta_flow"], torch.zeros_like(aux1["delta_flow"])))
        self.assertTrue(torch.equal(aux1["flow_twin"], aux1["flow_base"]))
        self.assertTrue(torch.equal(aux1["gate_logits_half"], torch.zeros_like(aux1["gate_logits_half"])))
        self.assertTrue(torch.equal(aux1["gate_logits_full"], torch.zeros_like(aux1["gate_logits_full"])))
        self.assertTrue(torch.equal(aux1["gate_prob"], torch.full_like(aux1["gate_prob"], 0.5)))
        self.assertTrue(torch.equal(aux1["pred"], aux1["pred_base"]))
        self.assertTrue(torch.equal(aux1["mask_final"], aux1["mask_base"]))
        self.assertLessEqual(float((mg_h1[4] - mg_b[4]).abs().max().item()), 1e-5)
        self.assertLessEqual(float((fl_h1[4] - fl_b[4]).abs().max().item()), 1e-5)
        self.assertLessEqual(float((mask_h1 - mask_b).abs().max().item()), 1e-5)

        required_aux_keys = (
            "flow_base",
            "flow_twin",
            "delta_flow",
            "gate_logits_half",
            "gate_logits_full",
            "gate_prob",
            "pred_base",
            "mask_base",
            "mask_final",
        )
        for k in required_aux_keys:
            self.assertIn(k, aux1)

        # Auto-padding non-kelipatan-128 (96x112)
        x_np = torch.rand(1, 6, 96, 112, dtype=torch.float32)
        with torch.no_grad():
            _, _, mg_np, aux_np = h2_model(x_np, timestep=0.5, return_aux=True)
        self.assertEqual(tuple(mg_np[4].shape), (1, 3, 96, 112))
        self.assertEqual(tuple(aux_np["gate_logits_half"].shape), (1, 1, 48, 56))
        self.assertEqual(tuple(aux_np["gate_logits_full"].shape), (1, 1, 96, 112))
        self.assertTrue(torch.equal(aux_np["pred"], aux_np["pred_base"]))

        # 2) forward_fullframe_crop() step-0 bit-exact parity
        x_full = torch.rand(2, 6, 256, 384, dtype=torch.float32)
        inner_boxes = [(33, 25, 64, 64), (241, 137, 64, 64)]
        with torch.no_grad():
            _, _, mg_c, aux_c = h2_model.forward_fullframe_crop(
                x_full, inner_boxes=inner_boxes, margin=64, timestep=0.5, return_aux=True
            )
        self.assertEqual(tuple(mg_c[4].shape), (2, 3, 64, 64))
        self.assertEqual(tuple(aux_c["gate_logits_half"].shape), (2, 1, 32, 32))
        self.assertEqual(tuple(aux_c["gate_logits_full"].shape), (2, 1, 64, 64))
        self.assertTrue(torch.equal(aux_c["delta_flow"], torch.zeros_like(aux_c["delta_flow"])))
        self.assertTrue(torch.equal(aux_c["pred"], aux_c["pred_base"]))
        self.assertTrue(torch.equal(aux_c["gate_prob"], torch.full_like(aux_c["gate_prob"], 0.5)))

    def test_03_h2_live_grads_step0_step1_param_groups_and_backbone_immutable(self) -> None:
        import torch

        torch.manual_seed(29)
        model = m_v3.build_ifnet_anime_v3(
            enable_gated_residual_flow=True,
            gate_base_ch=16,
            device="cpu",
        ).train()

        # Seluruh backbone wajib beku & eval; res_block2..4 & damage_gate trainable
        for bname in m_v3.ALL_BACKBONE_BLOCKS:
            mod = getattr(model.backbone, bname)
            self.assertFalse(mod.training)
            self.assertTrue(all(not p.requires_grad for p in mod.parameters()))

        # Kontrak h2_param_groups(): kunci persis {"twin", "gate", "vis"}, disjoin, 0 backbone
        h2_pg = model.h2_param_groups()
        self.assertEqual(set(h2_pg.keys()), {"twin", "gate", "vis"})
        backbone_ids = {id(p) for p in model.backbone.parameters()}
        seen_ids = set()
        for gname, plist in h2_pg.items():
            self.assertGreater(len(plist), 0, f"Grup {gname} kosong.")
            for p in plist:
                self.assertNotIn(id(p), backbone_ids)
                self.assertNotIn(id(p), seen_ids)
                seen_ids.add(id(p))
        trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}
        self.assertEqual(seen_ids, trainable_ids)

        backbone_sha_before = _state_dict_sha256(model.backbone.state_dict())
        twin_sha_before = _state_dict_sha256(model.res_block4.state_dict())
        gate_sha_before = _state_dict_sha256(model.damage_gate.state_dict())

        opt = torch.optim.AdamW(model.get_optimizer_param_groups(base_lr=1e-3, new_module_lr_scale=1.0))
        x_full = torch.rand(1, 6, 256, 256, dtype=torch.float32)
        inner_boxes = [(32, 32, 64, 64)]
        target_img = torch.rand(1, 3, 64, 64, dtype=torch.float32)
        target_gate = (torch.rand(1, 1, 64, 64) > 0.5).float()

        for step_idx in range(3):
            opt.zero_grad(set_to_none=True)
            fl, _, _, aux = model.forward_fullframe_crop(
                x_full, inner_boxes=inner_boxes, margin=32, timestep=0.5, return_aux=True
            )
            loss = (
                torch.abs(aux["pred"] - target_img).mean()
                + 0.2 * fl[4].abs().mean()
                + torch.nn.functional.binary_cross_entropy_with_logits(aux["gate_logits_full"], target_gate)
                + 0.1 * aux["vis_logits"]["vis2"].mean()
                + 0.1 * aux["vis_logits"]["vis3"].mean()
                + 0.1 * aux["vis_logits"]["vis4"].mean()
            )
            loss.backward()

            # Backbone wajib grad None di setiap step
            for p in model.backbone.parameters():
                self.assertIsNone(p.grad)

            # Step 0: twin res_block2..4 dan kepala gate WAJIB sudah punya gradien non-nol finite
            if step_idx == 0:
                for tname in ("res_block2", "res_block3", "res_block4"):
                    tgrads = [p.grad for p in getattr(model, tname).parameters() if p.grad is not None]
                    self.assertGreater(len(tgrads), 0)
                    self.assertGreater(max(float(g.abs().max().item()) for g in tgrads), 0.0)
                self.assertIsNotNone(model.damage_gate.out_half.weight.grad)
                self.assertGreater(float(model.damage_gate.out_half.weight.grad.abs().max().item()), 0.0)
                self.assertIsNotNone(model.damage_gate.refine_out.weight.grad)
                self.assertGreater(float(model.damage_gate.refine_out.weight.grad.abs().max().item()), 0.0)

            # Step 1: seluruh UNet damage_gate (enc1/bottleneck/dec1) WAJIB sudah punya gradien non-nol finite
            if step_idx == 1:
                for uname in ("enc1", "enc2", "enc3", "bottleneck", "dec3", "dec2", "dec1"):
                    ugrads = [p.grad for p in getattr(model.damage_gate, uname).parameters() if p.grad is not None]
                    self.assertGreater(len(ugrads), 0, f"damage_gate.{uname} grad kosong di step 1.")
                    self.assertGreater(max(float(g.abs().max().item()) for g in ugrads), 0.0)

            opt.step()

        # Pasca-3 optimizer step: SHA backbone 100% immutable; twin & gate berubah
        self.assertEqual(_state_dict_sha256(model.backbone.state_dict()), backbone_sha_before)
        self.assertNotEqual(_state_dict_sha256(model.res_block4.state_dict()), twin_sha_before)
        self.assertNotEqual(_state_dict_sha256(model.damage_gate.state_dict()), gate_sha_before)

    def test_04_twin_grad_ckpt_parity_1e6_and_use_reentrant_false(self) -> None:
        import torch
        import torch.utils.checkpoint as ckpt_mod

        torch.manual_seed(41)
        m_plain = m_v3.build_ifnet_anime_v3(
            enable_gated_residual_flow=True,
            gate_base_ch=16,
            twin_grad_ckpt=False,
            device="cpu",
        ).train()
        with torch.no_grad():
            # Geser sedikit bobot twin & gate agar delta_flow != 0 dan gate_prob != 0.5
            m_plain.res_block4.lastconv[0].weight.add_(0.01)
            m_plain.damage_gate.out_half.weight.fill_(0.02)
            m_plain.damage_gate.refine_out.weight.fill_(0.01)
            m_plain.alpha_raw.fill_(0.05)

        m_ckpt = m_v3.build_ifnet_anime_v3(
            enable_gated_residual_flow=True,
            gate_base_ch=16,
            twin_grad_ckpt=True,
            device="cpu",
        ).train()
        m_ckpt.load_state_dict(m_plain.state_dict(), strict=True)

        x_full = torch.rand(1, 6, 256, 256, dtype=torch.float32)
        inner_boxes = [(32, 32, 64, 64)]

        _, _, mg_p, aux_p = m_plain.forward_fullframe_crop(
            x_full, inner_boxes=inner_boxes, margin=32, timestep=0.5, return_aux=True
        )
        loss_p = aux_p["pred"].mean() + 0.1 * aux_p["delta_flow"].abs().mean() + 0.1 * aux_p["gate_logits_full"].mean()
        loss_p.backward()

        ckpt_calls: List[object] = []
        orig_ckpt = ckpt_mod.checkpoint

        def _spy_ckpt(fn, *args, **kwargs):
            ckpt_calls.append(kwargs.get("use_reentrant"))
            return orig_ckpt(fn, *args, **kwargs)

        with mock.patch.object(ckpt_mod, "checkpoint", side_effect=_spy_ckpt):
            _, _, mg_c, aux_c = m_ckpt.forward_fullframe_crop(
                x_full, inner_boxes=inner_boxes, margin=32, timestep=0.5, return_aux=True
            )
            loss_c = aux_c["pred"].mean() + 0.1 * aux_c["delta_flow"].abs().mean() + 0.1 * aux_c["gate_logits_full"].mean()
            loss_c.backward()

        self.assertEqual(ckpt_calls, [False, False, False])
        self.assertLessEqual(float((mg_p[4] - mg_c[4]).abs().max().item()), 1e-6)
        self.assertLessEqual(float((aux_p["delta_flow"] - aux_c["delta_flow"]).abs().max().item()), 1e-6)
        self.assertLessEqual(float((aux_p["gate_prob"] - aux_c["gate_prob"]).abs().max().item()), 1e-6)

        for (np_name, pp), (nc_name, cp) in zip(m_plain.named_parameters(), m_ckpt.named_parameters()):
            self.assertEqual(np_name, nc_name)
            if pp.grad is None:
                self.assertIsNone(cp.grad)
            else:
                self.assertIsNotNone(cp.grad)
                self.assertLessEqual(float((pp.grad - cp.grad).abs().max().item()), 1e-6, f"Grad diff pada {np_name}")

    def test_05_checkpoint_roundtrip_h2_legacy_and_l2_guards_compat(self) -> None:
        import torch
        from scripts.anime_v3.l2_guards import load_anime_v3_interpolator

        torch.manual_seed(53)
        h2_model = m_v3.build_ifnet_anime_v3(
            enable_gated_residual_flow=True,
            gate_base_ch=16,
            twin_grad_ckpt=False,
            device="cpu",
        ).eval()
        with torch.no_grad():
            h2_model.res_block4.lastconv[0].weight.add_(0.005)
            h2_model.damage_gate.out_half.bias.fill_(0.25)
            h2_model.alpha_raw.fill_(0.04)

        leg_model = m_v3.build_ifnet_anime_v3(enable_gated_residual_flow=False, device="cpu").eval()

        x = torch.rand(1, 6, 128, 128, dtype=torch.float32)
        with torch.no_grad():
            _, _, mg_h2_ref, aux_h2_ref = h2_model(x, timestep=0.5, return_aux=True)
            _, _, mg_leg_ref = leg_model(x, timestep=0.5)

        with tempfile.TemporaryDirectory() as td:
            h2_p = Path(td) / "h2_ckpt.pt"
            leg_p = Path(td) / "leg_ckpt.pt"
            m_v3.save_anime_v3_checkpoint(h2_model, h2_p, metadata={"wf": 33, "mode": "g2_train_sterile"})
            m_v3.save_anime_v3_checkpoint(leg_model, leg_p, metadata={"wf": 32})

            raw_h2 = torch.load(str(h2_p), map_location="cpu", weights_only=True)
            raw_leg = torch.load(str(leg_p), map_location="cpu", weights_only=True)
            self.assertEqual(raw_h2["schema_version"], m_v3.SCHEMA_VERSION_H2)
            self.assertEqual(raw_leg["schema_version"], m_v3.SCHEMA_VERSION)
            self.assertNotIn("enable_gated_residual_flow", raw_leg)

            loaded_h2, meta_h2 = m_v3.load_anime_v3_checkpoint(h2_p, device="cpu")
            loaded_leg, meta_leg = m_v3.load_anime_v3_checkpoint(leg_p, device="cpu")
            self.assertTrue(loaded_h2.enable_gated_residual_flow)
            self.assertEqual(loaded_h2.gate_base_ch, 16)
            self.assertEqual(meta_h2, {"wf": 33, "mode": "g2_train_sterile"})
            self.assertFalse(loaded_leg.enable_gated_residual_flow)
            self.assertEqual(meta_leg, {"wf": 32})

            with torch.no_grad():
                _, _, mg_h2_got, aux_h2_got = loaded_h2.eval()(x, timestep=0.5, return_aux=True)
                _, _, mg_leg_got = loaded_leg.eval()(x, timestep=0.5)
            self.assertTrue(torch.equal(mg_h2_ref[4], mg_h2_got[4]))
            self.assertTrue(torch.equal(aux_h2_ref["gate_prob"], aux_h2_got["gate_prob"]))
            self.assertTrue(torch.equal(mg_leg_ref[4], mg_leg_got[4]))

            # Uji integrasi langsung l2_guards.load_anime_v3_interpolator dengan checkpoint H2 (orig_hw non-kelipatan-128)
            simple_fn, detailed_fn, dev_s, _, bmeta = load_anime_v3_interpolator(h2_p, device_str="cpu")
            self.assertEqual(dev_s, "cpu")
            self.assertEqual(bmeta["backend"], "anime_v3")
            rng = np.random.default_rng(7)
            fa = rng.integers(0, 256, size=(96, 112, 3), dtype=np.uint8)
            fc = rng.integers(0, 256, size=(96, 112, 3), dtype=np.uint8)
            res = detailed_fn(fa, fc, 0.5)
            self.assertEqual(res.pred_u8.shape, (96, 112, 3))
            self.assertEqual(res.w0_u8.shape, (96, 112, 3))
            self.assertEqual(res.w1_u8.shape, (96, 112, 3))
            self.assertEqual(res.backend, "anime_v3")
            self.assertTrue(np.array_equal(simple_fn(fa, fc, 0.5), res.pred_u8))

    def test_06_fail_closed_guards_h2(self) -> None:
        import torch

        for bad_flag in (1, 0, "true", None):
            with self.assertRaises(ValueError):
                m_v3.build_ifnet_anime_v3(enable_gated_residual_flow=bad_flag, device="cpu")  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                m_v3.build_ifnet_anime_v3(
                    enable_gated_residual_flow=True, twin_grad_ckpt=bad_flag, device="cpu"  # type: ignore[arg-type]
                )
        for bad_ch in (0, -8, True):
            with self.assertRaises(ValueError):
                m_v3.build_ifnet_anime_v3(
                    enable_gated_residual_flow=True, gate_base_ch=bad_ch, device="cpu"  # type: ignore[arg-type]
                )

        # Legacy model menolak h2_param_groups() & sync_twin_from_backbone()
        leg = m_v3.build_ifnet_anime_v3(enable_gated_residual_flow=False, device="cpu")
        with self.assertRaises(RuntimeError):
            leg.h2_param_groups()
        with self.assertRaises(RuntimeError):
            leg.sync_twin_from_backbone()

        # Memanggil set_trainable_blocks pada H2 tetap menjaga seluruh backbone beku
        h2 = m_v3.build_ifnet_anime_v3(enable_gated_residual_flow=True, gate_base_ch=16, device="cpu")
        h2.set_trainable_blocks(("block1", "block2", "block3", "block4"))
        self.assertTrue(all(not p.requires_grad for p in h2.backbone.parameters()))

        # Memaksa requires_grad=True pada blok backbone mana pun di H2 -> RuntimeError fail-closed (crop & full-frame)
        x_full = torch.rand(1, 6, 256, 256, dtype=torch.float32)
        for bname in ("encode", "block0", "block2", "block4"):
            mdl = m_v3.build_ifnet_anime_v3(enable_gated_residual_flow=True, gate_base_ch=16, device="cpu")
            next(getattr(mdl.backbone, bname).parameters()).requires_grad = True
            with self.assertRaises(RuntimeError):
                mdl.forward_fullframe_crop(x_full, inner_boxes=[(32, 32, 64, 64)], margin=32)
            with self.assertRaises(RuntimeError):
                mdl(x_full[:, :, :128, :128], timestep=0.5, return_aux=True)

    def test_07_rev2_788_fp32_flow_final_under_amp(self) -> None:
        import torch

        torch.manual_seed(788)
        mdl = m_v3.build_ifnet_anime_v3(
            enable_gated_residual_flow=True,
            gate_base_ch=16,
            device="cpu",
        ).train()
        with torch.no_grad():
            mdl.res_block4.lastconv[0].weight.add_(0.005)
            mdl.damage_gate.out_half.bias.fill_(0.2)

        x_full = torch.rand(1, 6, 256, 256, dtype=torch.float32)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
            fl_c, _, _, aux_c = mdl.forward_fullframe_crop(
                x_full, inner_boxes=[(32, 32, 64, 64)], margin=32, timestep=0.5, return_aux=True
            )
            fl_f, _, _, aux_f = mdl(x_full[:, :, :128, :128], timestep=0.5, return_aux=True)

        # #788: flow_final (flow_list[4]) wajib tetap FP32 meski di bawah AMP (tidak di-downcast ke BF16/FP16)
        self.assertEqual(fl_c[4].dtype, torch.float32)
        self.assertEqual(fl_f[4].dtype, torch.float32)
        self.assertEqual(aux_c["delta_flow"].dtype, torch.float32)
        self.assertEqual(aux_f["delta_flow"].dtype, torch.float32)
        self.assertTrue(bool(torch.isfinite(aux_c["pred"]).all().item()))
        self.assertTrue(bool(torch.isfinite(aux_f["pred"]).all().item()))

        (aux_c["pred"].float().mean() + aux_f["pred"].float().mean()).backward()
        self.assertIsNotNone(mdl.res_block4.lastconv[0].weight.grad)
        self.assertTrue(bool(torch.isfinite(mdl.res_block4.lastconv[0].weight.grad).all().item()))


if __name__ == "__main__":
    unittest.main()
