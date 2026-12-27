"""Unit test CPU-only WF #30 Paket 30C (#395): `model/IFNet_AnimeV3.py` & `scripts/anime_v3/losses_v3.py`."""

from __future__ import annotations

import ast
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
from scripts import anime_v3 as pkg_v3
from scripts.anime_v3 import losses_v3 as lv3


class TestIFNetAnimeV3AndLosses(unittest.TestCase):
    def test_01_lazy_torch_import_zero_prod_assert_and_zero_lpips(self) -> None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        code = (
            "import sys; "
            "import model.IFNet_AnimeV3; "
            "import scripts.anime_v3; "
            "import scripts.anime_v3.losses_v3; "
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

        for mod in (m_v3, pkg_v3, lv3):
            src = Path(mod.__file__).read_text(encoding="utf-8")
            tree = ast.parse(src)
            asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            self.assertEqual(len(asserts), 0, f"Statement assert terlarang ditemukan di {mod.__file__}")

        # Pastikan 0 impor lpips pada losses_v3.py
        loss_src = Path(lv3.__file__).read_text(encoding="utf-8")
        loss_tree = ast.parse(loss_src)
        for node in ast.walk(loss_tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn("lpips", alias.name.lower())
            elif isinstance(node, ast.ImportFrom):
                self.assertNotIn("lpips", (node.module or "").lower())

    def test_02_architecture_spec_trainable_blocks_and_alpha_wd0(self) -> None:
        import torch

        model = m_v3.build_ifnet_anime_v3(device="cpu")

        # Cek blok beku vs terbuka default: encode, block0, block1 beku; block2..4 + modul baru terbuka
        for frozen_name in ("encode", "block0", "block1"):
            for p in getattr(model.backbone, frozen_name).parameters():
                self.assertFalse(p.requires_grad, f"{frozen_name} seharusnya beku default.")
        for open_name in ("block2", "block3", "block4"):
            for p in getattr(model.backbone, open_name).parameters():
                self.assertTrue(p.requires_grad, f"{open_name} seharusnya terbuka default.")

        # Cek 3 head visibilitas (22->16->16(dil=2)->2) dan TIDAK zero-init
        for hname in ("vis2", "vis3", "vis4"):
            head = getattr(model, hname)
            self.assertEqual(head.conv1.in_channels, 22)
            self.assertEqual(head.conv1.out_channels, 16)
            self.assertEqual(head.conv1.kernel_size, (3, 3))
            self.assertEqual(head.conv2.in_channels, 16)
            self.assertEqual(head.conv2.out_channels, 16)
            self.assertEqual(head.conv2.dilation, (2, 2))
            self.assertEqual(head.conv_out.in_channels, 16)
            self.assertEqual(head.conv_out.out_channels, 2)
            self.assertEqual(head.conv_out.kernel_size, (1, 1))
            self.assertGreater(float(head.conv_out.weight.abs().max().item()), 0.0)

        # Cek injeksi 2->8 zero-init
        for iname in ("inj_2to3", "inj_3to4"):
            inj = getattr(model, iname)
            self.assertEqual(inj.in_channels, 2)
            self.assertEqual(inj.out_channels, 8)
            self.assertEqual(inj.kernel_size, (1, 1))
            self.assertEqual(float(inj.weight.abs().max().item()), 0.0)
            self.assertEqual(float(inj.bias.abs().max().item()), 0.0)

        # Cek alpha_raw init 0.0 & default param groups selaras resep terkunci (3e-5/3e-4, wd=0 pd a & bias/1D)
        self.assertEqual(float(model.alpha_raw.item()), 0.0)
        self.assertEqual(float(model.alpha.item()), 0.0)
        pgroups = model.get_optimizer_param_groups()
        by_name = {g["name"]: g for g in pgroups}
        self.assertAlmostEqual(by_name["backbone_fine"]["lr"], 3e-5, places=12)
        self.assertAlmostEqual(by_name["backbone_fine"]["weight_decay"], 1e-4, places=12)
        self.assertAlmostEqual(by_name["backbone_fine_no_decay"]["lr"], 3e-5, places=12)
        self.assertEqual(by_name["backbone_fine_no_decay"]["weight_decay"], 0.0)
        self.assertAlmostEqual(by_name["vis_and_injection"]["lr"], 3e-4, places=12)
        self.assertAlmostEqual(by_name["vis_and_injection"]["weight_decay"], 1e-4, places=12)
        self.assertAlmostEqual(by_name["vis_and_injection_no_decay"]["lr"], 3e-4, places=12)
        self.assertEqual(by_name["vis_and_injection_no_decay"]["weight_decay"], 0.0)
        self.assertAlmostEqual(by_name["fusion_alpha"]["lr"], 3e-4, places=12)
        self.assertEqual(by_name["fusion_alpha"]["weight_decay"], 0.0)
        self.assertEqual(len(by_name["fusion_alpha"]["params"]), 1)
        self.assertIs(by_name["fusion_alpha"]["params"][0], model.alpha_raw)
        # Pastikan tidak ada bias/1D yang terkena weight_decay > 0
        param_to_name = {id(p): n for n, p in model.named_parameters()}
        for g in pgroups:
            if g["weight_decay"] > 0.0:
                for p in g["params"]:
                    pname = param_to_name[id(p)]
                    self.assertFalse(pname.endswith(".bias"), f"Bias {pname} tidak boleh kena weight_decay.")
                    self.assertGreater(p.ndim, 1, f"Param 1D {pname} tidak boleh kena weight_decay.")

        # Tanpa RGB residual maupun head delta_flow terpisah
        self.assertFalse(hasattr(model, "rgb_residual"))
        self.assertFalse(hasattr(model, "delta_flow_head"))

        # Signature forward() 0-GT
        sig = inspect.signature(model.forward)
        for forbidden_arg in ("gt", "teacher_flow", "teacher_flow_t0", "vis_target", "clean_mask"):
            self.assertNotIn(forbidden_arg, sig.parameters)

    def test_03_step0_fp32_parity_vs_ifnet_hdv3(self) -> None:
        import torch
        from model.IFNet_HDv3 import IFNet

        torch.manual_seed(42)
        base_net = IFNet().eval()
        v3_net = m_v3.build_ifnet_anime_v3(device="cpu").eval()

        pretrained_p = REPO_ROOT / "06_CHECKPOINTS" / "pretrained" / "flownet.pkl"
        if pretrained_p.is_file():
            sha = m_v3.load_backbone_weights_strict(base_net, pretrained_p)
            sha2 = m_v3.load_backbone_weights_strict(v3_net.backbone, pretrained_p)
            self.assertEqual(sha, sha2)
            self.assertEqual(len(sha), 64)
        else:
            v3_net.backbone.load_state_dict(base_net.state_dict(), strict=True)

        x = torch.rand(1, 6, 128, 128, dtype=torch.float32)
        with torch.no_grad():
            fl_b, mask_b, merged_b = base_net(x, timestep=0.5, scale_list=list(m_v3.SCALE_10_LIST))
            fl_v, mask_v, merged_v, aux = v3_net(x, timestep=0.5, scale_list=m_v3.SCALE_10_LIST, return_aux=True)

        pred_diff = float((merged_v[4] - merged_b[4]).abs().max().item())
        flow_diff = float((fl_v[4] - fl_b[4]).abs().max().item())
        mask_diff = float((mask_v - mask_b).abs().max().item())
        self.assertLessEqual(pred_diff, 1e-5)
        self.assertLessEqual(flow_diff, 1e-5)
        self.assertLessEqual(mask_diff, 1e-5)
        self.assertEqual(float(aux["alpha"].item()), 0.0)

        # Uji auto-padding pada dimensi non-kelipatan-128 (96x112)
        x_np = torch.rand(1, 6, 96, 112, dtype=torch.float32)
        with torch.no_grad():
            fl_np, m_np, mg_np, aux_np = v3_net(x_np, timestep=0.5, return_aux=True)
        self.assertEqual(tuple(mg_np[4].shape), (1, 3, 96, 112))
        self.assertEqual(tuple(fl_np[4].shape), (1, 4, 96, 112))
        self.assertEqual(tuple(m_np.shape), (1, 1, 96, 112))
        self.assertEqual(tuple(aux_np["vis_logits"]["vis4"].shape), (1, 2, 96, 112))

    def test_04_live_finite_gradients_at_step0_via_bce_and_fusion(self) -> None:
        import torch

        torch.manual_seed(7)
        model = m_v3.build_ifnet_anime_v3(device="cpu").train()
        dists_fn = lv3.build_dists_loss_fn(device="cpu", dry_run_mock=True)

        b, h, w = 2, 128, 128
        x = torch.rand(b, 6, h, w, dtype=torch.float32)
        gt = torch.rand(b, 3, h, w, dtype=torch.float32)
        base_s10 = torch.rand(b, 3, h, w, dtype=torch.float32)

        batch = {
            "gt": gt,
            "base_s10": base_s10,
            "clean_mask": (torch.rand(b, 1, h, w) > 0.4).float(),
            # Teacher flow & vis target pada half-res (64x64)
            "teacher_flow_t0": torch.randn(b, 2, h // 2, w // 2) * 2.0,
            "teacher_flow_t1": torch.randn(b, 2, h // 2, w // 2) * 2.0,
            "valid_ba": (torch.rand(b, 1, h // 2, w // 2) > 0.5).float(),
            "valid_bc": (torch.rand(b, 1, h // 2, w // 2) > 0.5).float(),
            "vis_target": (torch.rand(b, 2, h // 2, w // 2) > 0.5).float(),
            "vis_valid": (torch.rand(b, 2, h // 2, w // 2) > 0.3).float(),
        }

        _, _, _, aux = model(x, timestep=0.5, return_aux=True)
        losses = lv3.compute_anime_v3_losses(aux, batch, dists_fn=dists_fn)
        losses["total_loss"].backward()

        # Modul baru & block2..4 WAJIB punya gradien hidup, non-nol, finite
        for name, param in (
            ("vis2.conv_out.weight", model.vis2.conv_out.weight),
            ("vis3.conv_out.weight", model.vis3.conv_out.weight),
            ("vis4.conv_out.weight", model.vis4.conv_out.weight),
            ("inj_2to3.weight", model.inj_2to3.weight),
            ("inj_3to4.weight", model.inj_3to4.weight),
            ("alpha_raw", model.alpha_raw),
        ):
            self.assertIsNotNone(param.grad, f"Gradien {name} tidak boleh None.")
            self.assertTrue(bool(torch.isfinite(param.grad).all().item()), f"Gradien {name} non-finite.")
            self.assertGreater(float(param.grad.abs().max().item()), 0.0, f"Gradien {name} mati (0.0).")

        for open_name in ("block2", "block3", "block4"):
            grads = [p.grad for p in getattr(model.backbone, open_name).parameters() if p.grad is not None]
            self.assertGreater(len(grads), 0)
            self.assertGreater(max(float(g.abs().max().item()) for g in grads), 0.0)

        for frozen_name in ("encode", "block0", "block1"):
            for p in getattr(model.backbone, frozen_name).parameters():
                self.assertIsNone(p.grad, f"Blok beku {frozen_name} tidak boleh menerima gradien.")

    def test_05_effective_batch_valid_pixel_norm_and_zero_denom(self) -> None:
        import torch

        torch.manual_seed(11)
        dists_fn = lv3.build_dists_loss_fn(device="cpu", dry_run_mock=True)
        b, h, w = 4, 64, 64

        pred = torch.rand(b, 3, h, w, requires_grad=True)
        flow_final = torch.randn(b, 4, h, w, requires_grad=True)
        v2 = torch.randn(b, 2, h, w, requires_grad=True)
        v3 = torch.randn(b, 2, h, w, requires_grad=True)
        v4 = torch.randn(b, 2, h, w, requires_grad=True)

        # Buat ketidakseimbangan ekstrem antar microbatch (0:2 sedikit piksel valid, 2:4 banyak)
        valid_ba = torch.zeros(b, 1, h // 2, w // 2)
        valid_ba[:2, :, :4, :4] = 1.0
        valid_ba[2:, :, :24, :24] = 1.0

        valid_bc = torch.zeros(b, 1, h // 2, w // 2)
        valid_bc[:2, :, :2, :2] = 1.0
        valid_bc[2:, :, :20, :20] = 1.0

        vis_valid = torch.zeros(b, 2, h // 2, w // 2)
        vis_valid[:2, :, :3, :3] = 1.0
        vis_valid[2:, :, :22, :22] = 1.0

        clean_mask = torch.zeros(b, 1, h, w)
        clean_mask[:2, :, :8, :8] = 1.0
        clean_mask[2:, :, :48, :48] = 1.0

        full_batch = {
            "gt": torch.rand(b, 3, h, w),
            "base_s10": torch.rand(b, 3, h, w),
            "clean_mask": clean_mask,
            "teacher_flow_t0": torch.randn(b, 2, h // 2, w // 2),
            "teacher_flow_t1": torch.randn(b, 2, h // 2, w // 2),
            "valid_ba": valid_ba,
            "valid_bc": valid_bc,
            "vis_target": (torch.rand(b, 2, h // 2, w // 2) > 0.5).float(),
            "vis_valid": vis_valid,
        }
        full_aux = {
            "pred": pred,
            "flow_list": [flow_final],
            "vis_logits": {"vis2": v2, "vis3": v3, "vis4": v4},
        }

        full_losses = lv3.compute_anime_v3_losses(full_aux, full_batch, dists_fn=dists_fn)

        # Hitung denom per batch efektif SEBELUM loop microbatch
        eff_denoms = lv3.compute_effective_batch_valid_denoms(full_batch)
        loss_keys = [k for k, v in full_losses.items() if torch.is_tensor(v)]
        self.assertEqual(full_losses["teacher_kept_ratio_ba"], 1.0)
        self.assertEqual(full_losses["teacher_kept_ratio_bc"], 1.0)
        accum: Dict[str, float] = {k: 0.0 for k in loss_keys}
        for s, e in ((0, 2), (2, 4)):
            mb_aux = {
                "pred": pred[s:e],
                "flow_list": [flow_final[s:e]],
                "vis_logits": {"vis2": v2[s:e], "vis3": v3[s:e], "vis4": v4[s:e]},
            }
            mb_batch = {k: v[s:e] for k, v in full_batch.items()}
            mb_losses = lv3.compute_anime_v3_losses(
                mb_aux,
                mb_batch,
                dists_fn=dists_fn,
                effective_denoms=eff_denoms,
                microbatch_weight=float(e - s) / float(b),
            )
            for k in loss_keys:
                accum[k] += float(mb_losses[k].item())

        for k in loss_keys:
            ref_t = full_losses[k]
            self.assertAlmostEqual(
                accum[k],
                float(ref_t.item()),
                places=5,
                msg=f"Akumulasi microbatch tidak cocok dengan batch penuh untuk {k}",
            )

        # Uji denom == 0 -> loss bermask tepat 0.0, finite, dan backward bersih
        zero_batch = dict(full_batch)
        zero_batch["valid_ba"] = torch.zeros_like(valid_ba)
        zero_batch["valid_bc"] = torch.zeros_like(valid_bc)
        zero_batch["vis_valid"] = torch.zeros_like(vis_valid)
        zero_batch["clean_mask"] = torch.zeros_like(clean_mask)
        zero_denoms = lv3.compute_effective_batch_valid_denoms(zero_batch)
        self.assertEqual(
            zero_denoms,
            {"valid_ba": 0.0, "valid_bc": 0.0, "vis_valid": 0.0, "clean_mask": 0.0, "clean_mask_hw": (h, w)},
        )

        z_losses = lv3.compute_anime_v3_losses(full_aux, zero_batch, dists_fn=dists_fn, effective_denoms=zero_denoms)
        for mk in ("loss_clean_anchor", "loss_flow_ba", "loss_flow_bc", "loss_teacher_flow", "loss_vis_bce"):
            self.assertEqual(float(z_losses[mk].item()), 0.0)
        z_losses["total_loss"].backward()
        for t in (pred, flow_final, v2, v3, v4):
            self.assertIsNotNone(t.grad)
            self.assertTrue(bool(torch.isfinite(t.grad).all().item()))

    def test_06_augmentation_hflip_vflip_time_reverse_invariants(self) -> None:
        import torch

        torch.manual_seed(23)
        h, w = 32, 40
        sample_t = {
            "img0": torch.rand(3, h, w),
            "img1": torch.rand(3, h, w),
            "gt": torch.rand(3, h, w),
            "base_s10": torch.rand(3, h, w),
            "teacher_flow_t0": torch.randn(2, h // 2, w // 2),
            "teacher_flow_t1": torch.randn(2, h // 2, w // 2),
            "valid_ba": (torch.rand(1, h // 2, w // 2) > 0.5).float(),
            "valid_bc": (torch.rand(1, h // 2, w // 2) > 0.5).float(),
            "vis_target": torch.stack([torch.full((h // 2, w // 2), 0.2), torch.full((h // 2, w // 2), 0.8)], dim=0),
            "vis_valid": torch.stack([torch.ones((h // 2, w // 2)), torch.zeros((h // 2, w // 2))], dim=0),
            "clean_mask": (torch.rand(1, h, w) > 0.5).float(),
            "timestep": 0.25,
        }

        # 1) hflip: balik lebar & negasi u (ch 0), v (ch 1) tetap tanda
        hf = lv3.apply_anime_v3_augmentation(sample_t, hflip=True)
        torch.testing.assert_close(hf["teacher_flow_t0"][0], -torch.flip(sample_t["teacher_flow_t0"][0], dims=[-1]))
        torch.testing.assert_close(hf["teacher_flow_t0"][1], torch.flip(sample_t["teacher_flow_t0"][1], dims=[-1]))
        torch.testing.assert_close(hf["teacher_flow_t1"][0], -torch.flip(sample_t["teacher_flow_t1"][0], dims=[-1]))
        torch.testing.assert_close(hf["teacher_flow_t1"][1], torch.flip(sample_t["teacher_flow_t1"][1], dims=[-1]))
        hf2 = lv3.apply_anime_v3_augmentation(hf, hflip=True)
        torch.testing.assert_close(hf2["teacher_flow_t0"], sample_t["teacher_flow_t0"])
        torch.testing.assert_close(hf2["img0"], sample_t["img0"])

        # 2) vflip: balik tinggi & negasi v (ch 1), u (ch 0) tetap tanda
        vf = lv3.apply_anime_v3_augmentation(sample_t, vflip=True)
        torch.testing.assert_close(vf["teacher_flow_t0"][0], torch.flip(sample_t["teacher_flow_t0"][0], dims=[-2]))
        torch.testing.assert_close(vf["teacher_flow_t0"][1], -torch.flip(sample_t["teacher_flow_t0"][1], dims=[-2]))
        torch.testing.assert_close(vf["teacher_flow_t1"][0], torch.flip(sample_t["teacher_flow_t1"][0], dims=[-2]))
        torch.testing.assert_close(vf["teacher_flow_t1"][1], -torch.flip(sample_t["teacher_flow_t1"][1], dims=[-2]))
        vf2 = lv3.apply_anime_v3_augmentation(vf, vflip=True)
        torch.testing.assert_close(vf2["teacher_flow_t1"], sample_t["teacher_flow_t1"])

        # 3) time_reverse: tukar img0<->img1, BA<->BC, valid_ba<->valid_bc, v0<->v1, t->1-t; gt/base_s10/clean_mask tetap
        tr = lv3.apply_anime_v3_augmentation(sample_t, time_reverse=True)
        torch.testing.assert_close(tr["img0"], sample_t["img1"])
        torch.testing.assert_close(tr["img1"], sample_t["img0"])
        torch.testing.assert_close(tr["teacher_flow_t0"], sample_t["teacher_flow_t1"])
        torch.testing.assert_close(tr["teacher_flow_t1"], sample_t["teacher_flow_t0"])
        torch.testing.assert_close(tr["valid_ba"], sample_t["valid_bc"])
        torch.testing.assert_close(tr["valid_bc"], sample_t["valid_ba"])
        torch.testing.assert_close(tr["vis_target"][0], sample_t["vis_target"][1])
        torch.testing.assert_close(tr["vis_target"][1], sample_t["vis_target"][0])
        torch.testing.assert_close(tr["vis_valid"][0], sample_t["vis_valid"][1])
        torch.testing.assert_close(tr["vis_valid"][1], sample_t["vis_valid"][0])
        torch.testing.assert_close(tr["gt"], sample_t["gt"])
        torch.testing.assert_close(tr["base_s10"], sample_t["base_s10"])
        torch.testing.assert_close(tr["clean_mask"], sample_t["clean_mask"])
        self.assertAlmostEqual(float(tr["timestep"]), 0.75, places=7)

        # 4) Uji kompatibilitas NumPy ndarray
        sample_np = {k: (v.numpy() if torch.is_tensor(v) else v) for k, v in sample_t.items()}
        comb_np = lv3.apply_anime_v3_augmentation(sample_np, hflip=True, vflip=True, time_reverse=True)
        comb_np2 = lv3.apply_anime_v3_augmentation(comb_np, hflip=True, vflip=True, time_reverse=True)
        np.testing.assert_allclose(comb_np2["teacher_flow_t0"], sample_np["teacher_flow_t0"], atol=1e-7)
        np.testing.assert_allclose(comb_np2["vis_target"], sample_np["vis_target"], atol=1e-7)

    def test_07_checkpoint_weights_only_and_grad_norm_cosine_diag(self) -> None:
        import torch

        torch.manual_seed(31)
        model = m_v3.build_ifnet_anime_v3(device="cpu").eval()
        with torch.no_grad():
            model.alpha_raw.fill_(0.15)

        x = torch.rand(1, 6, 128, 128)
        with torch.no_grad():
            _, _, merged_orig = model(x, timestep=0.5)

        with tempfile.TemporaryDirectory() as td:
            ckpt_p = Path(td) / "anime_v3_test.pt"
            m_v3.save_anime_v3_checkpoint(model, ckpt_p, metadata={"step": 10, "arm": "C"})
            loaded, meta = m_v3.load_anime_v3_checkpoint(ckpt_p, device="cpu")
            self.assertEqual(meta, {"step": 10, "arm": "C"})
            self.assertAlmostEqual(float(loaded.alpha.item()), 1.5, places=6)
            with torch.no_grad():
                _, _, merged_loaded = loaded.eval()(x, timestep=0.5)
            torch.testing.assert_close(merged_loaded[4], merged_orig[4], atol=1e-7, rtol=0.0)

        # Uji helper rasio norma & cosine gradien
        w_param = torch.randn(4, 4, requires_grad=True)
        la = (w_param**2).sum()
        lb = (2.0 * w_param**2).sum()
        diag = lv3.compute_grad_norm_ratio_and_cosine(la, lb, [w_param])
        self.assertAlmostEqual(diag["norm_ratio_b_over_a"], 2.0, places=5)
        self.assertAlmostEqual(diag["cosine_sim"], 1.0, places=5)

    def test_08_dists_require_grad_and_no_silent_fallback(self) -> None:
        import types
        from unittest import mock
        import torch
        import torch.nn as nn

        # 1) Metadata pada mode dry_run_mock
        mock_fn = lv3.build_dists_loss_fn(device="cpu", dry_run_mock=True)
        self.assertEqual(getattr(mock_fn, "dists_backend", None), "dry_run_mock")
        self.assertTrue(bool(getattr(mock_fn, "dists_metadata", {}).get("dry_run_mock")))

        # 2) Backend tidak dikenali wajib ditolak
        with self.assertRaises(ValueError):
            lv3.build_dists_loss_fn(device="cpu", dry_run_mock=False, backend="invalid_backend")

        # 3) Backend default vfi_v2 wajib meneruskan require_grad=True agar gradien DISTS mengalir
        seen_require_grad = []

        class _StubDISTSMetric(nn.Module):
            WEIGHT_MODE = "uniform_uncalibrated_vgg16_l2pool"

            def __init__(self, pretrained: bool = True, use_bf16_backbone: bool = True) -> None:
                super().__init__()
                self.w = nn.Parameter(torch.ones(1))
                self.pretrained = pretrained
                self.use_bf16_backbone = use_bf16_backbone

            def forward(
                self,
                pred: torch.Tensor,
                target: torch.Tensor,
                require_grad: bool = False,
                batch_average: bool = True,
            ) -> torch.Tensor:
                seen_require_grad.append(bool(require_grad))
                p = pred.float() if require_grad else pred.detach().float()
                d = torch.abs(p - target.detach().float()).mean(dim=(1, 2, 3))
                return d.mean() if batch_average else d

        fake_v2_mod = types.ModuleType("scripts.vfi_v2.metrics_and_stats_1080p")
        fake_v2_mod.DISTSMetric = _StubDISTSMetric
        with mock.patch.dict(sys.modules, {"scripts.vfi_v2.metrics_and_stats_1080p": fake_v2_mod}):
            dists_fn = lv3.build_dists_loss_fn(device="cpu", dry_run_mock=False)
            self.assertEqual(getattr(dists_fn, "dists_backend", None), "vfi_v2")
            meta = getattr(dists_fn, "dists_metadata", {})
            self.assertEqual(meta.get("backend"), "vfi_v2")
            self.assertEqual(meta.get("weight_mode"), "uniform_uncalibrated_vgg16_l2pool")
            self.assertTrue(bool(meta.get("require_grad")))
            self.assertFalse(bool(meta.get("dry_run_mock")))

            pred = torch.full((1, 3, 16, 16), 0.7, dtype=torch.float32, requires_grad=True)
            target = torch.full((1, 3, 16, 16), 0.2, dtype=torch.float32)
            loss = dists_fn(pred, target)
            loss.backward()
            self.assertEqual(seen_require_grad, [True])
            self.assertIsNotNone(pred.grad)
            self.assertTrue(bool(torch.isfinite(pred.grad).all().item()))
            self.assertGreater(float(pred.grad.abs().max().item()), 0.0)

        # 4) Fail-closed: kegagalan DISTSMetric TIDAK BOLEH jatuh diam-diam ke piq
        class _FailingDISTSMetric:
            def __init__(self, *args, **kwargs) -> None:
                raise RuntimeError("simulated_dists_v2_failure")

        piq_called = []

        class _SentinelPiqDISTS(nn.Module):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__()
                piq_called.append(True)

            def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
                return torch.abs(pred - target).mean()

        fake_fail_mod = types.ModuleType("scripts.vfi_v2.metrics_and_stats_1080p")
        fake_fail_mod.DISTSMetric = _FailingDISTSMetric
        fake_piq_mod = types.ModuleType("piq")
        fake_piq_mod.DISTS = _SentinelPiqDISTS
        with mock.patch.dict(
            sys.modules,
            {
                "scripts.vfi_v2.metrics_and_stats_1080p": fake_fail_mod,
                "piq": fake_piq_mod,
            },
        ):
            with self.assertRaisesRegex(RuntimeError, "simulated_dists_v2_failure"):
                lv3.build_dists_loss_fn(device="cpu", dry_run_mock=False)
            self.assertEqual(piq_called, [], "Tidak boleh ada fallback diam-diam ke piq.")

            # 5) Backend piq hanya dipakai bila diminta eksplisit
            piq_fn = lv3.build_dists_loss_fn(device="cpu", dry_run_mock=False, backend="piq")
            self.assertEqual(piq_called, [True])
            self.assertEqual(getattr(piq_fn, "dists_backend", None), "piq")
            self.assertEqual(getattr(piq_fn, "dists_metadata", {}).get("backend"), "piq")

    def test_09_clean_anchor_halfres_vs_fullres_parity_and_hw_guard(self) -> None:
        import torch
        import torch.nn.functional as F

        torch.manual_seed(53)
        dists_fn = lv3.build_dists_loss_fn(device="cpu", dry_run_mock=True)
        b, h, w = 4, 64, 80
        pred = torch.rand(b, 3, h, w, requires_grad=True)
        gt = torch.rand(b, 3, h, w)
        base_s10 = torch.rand(b, 3, h, w)

        cm_half = (torch.rand(b, 1, h // 2, w // 2) > 0.45).float()
        cm_full = F.interpolate(cm_half, size=(h, w), mode="nearest")

        batch_half = {"gt": gt, "base_s10": base_s10, "clean_mask": cm_half}
        batch_full = {"gt": gt, "base_s10": base_s10, "clean_mask": cm_full}
        aux = {"pred": pred}

        denoms_half = lv3.compute_effective_batch_valid_denoms(batch_half)
        denoms_full = lv3.compute_effective_batch_valid_denoms(batch_full)
        self.assertEqual(denoms_half["clean_mask_hw"], (h, w))
        self.assertEqual(denoms_full["clean_mask_hw"], (h, w))
        self.assertEqual(denoms_half["clean_mask"], denoms_full["clean_mask"])
        self.assertEqual(denoms_half["clean_mask"], float((cm_half > 0.5).sum().item()) * 4.0)

        # Uji kesetaraan pada input NumPy ndarray + clean_target_hw eksplisit
        denoms_np = lv3.compute_effective_batch_valid_denoms(
            {"clean_mask": cm_half.numpy()},
            clean_target_hw=(h, w),
        )
        self.assertEqual(denoms_np["clean_mask"], denoms_full["clean_mask"])
        self.assertEqual(denoms_np["clean_mask_hw"], (h, w))

        # Paritas loss_clean_anchor half-res vs full-res wajib <= 1e-5 (termasuk lewat akumulasi microbatch)
        loss_full = lv3.compute_anime_v3_losses(aux, batch_full, dists_fn=dists_fn, effective_denoms=denoms_full)
        loss_half = lv3.compute_anime_v3_losses(aux, batch_half, dists_fn=dists_fn, effective_denoms=denoms_half)
        self.assertLessEqual(
            abs(float(loss_half["loss_clean_anchor"].item()) - float(loss_full["loss_clean_anchor"].item())),
            1e-5,
        )

        accum_half = 0.0
        for s, e in ((0, 2), (2, 4)):
            mb = lv3.compute_anime_v3_losses(
                {"pred": pred[s:e]},
                {"gt": gt[s:e], "base_s10": base_s10[s:e], "clean_mask": cm_half[s:e]},
                dists_fn=dists_fn,
                effective_denoms=denoms_half,
                microbatch_weight=float(e - s) / float(b),
            )
            accum_half += float(mb["loss_clean_anchor"].item())
        self.assertLessEqual(abs(accum_half - float(loss_full["loss_clean_anchor"].item())), 1e-5)

        # Fail-closed bila clean_mask_hw != pred.shape[-2:]
        bad_denoms = dict(denoms_half)
        bad_denoms["clean_mask_hw"] = (h // 2, w // 2)
        with self.assertRaises(ValueError):
            lv3.compute_anime_v3_losses(aux, batch_half, dists_fn=dists_fn, effective_denoms=bad_denoms)

    def test_10_rev7_teacher_exclude_clean_and_grad_tau(self) -> None:
        import math
        import torch
        import torch.nn.functional as F

        torch.manual_seed(71)
        dists_fn = lv3.build_dists_loss_fn(device="cpu", dry_run_mock=True)
        b, h, w = 4, 64, 64
        hh, ww = h // 2, w // 2

        pred = torch.rand(b, 3, h, w)
        gt = torch.zeros(b, 3, h, w)
        # Buat tepi tajam pada separuh kanan gt agar Sobel luminans half-res jelas > tau dan separuh kiri datar (0)
        gt[:, :, :, w // 2 :] = 1.0
        base_s10 = torch.rand(b, 3, h, w)

        # Flow akhir pada resolusi half-res agar pemetaan piksel 1:1 mudah diaudit, plus uji full-res terpisah
        flow_half = torch.zeros(b, 4, hh, ww, requires_grad=True)
        tf0 = torch.ones(b, 2, hh, ww) * 2.0  # EPE konstan sqrt(4 + 4 + 1e-6) di semua piksel
        tf1 = torch.ones(b, 2, hh, ww) * 3.0

        # Valid pada 10x10 = 100 piksel per sampel (total 400); clean_mask menutupi 6x10 = 60 piksel valid per sampel (60%)
        valid_ba = torch.zeros(b, 1, hh, ww)
        valid_ba[:, :, 4:14, 10:20] = 1.0
        valid_bc = torch.zeros(b, 1, hh, ww)
        valid_bc[:, :, 4:14, 10:20] = 1.0

        clean_half = torch.zeros(b, 1, hh, ww)
        clean_half[:, :, 4:10, 10:20] = 1.0  # 60 piksel overlap dgn valid_ba/bc; 40 piksel non-clean tersisa
        clean_full = F.interpolate(clean_half, size=(h, w), mode="nearest")

        batch = {
            "gt": gt,
            "base_s10": base_s10,
            "clean_mask": clean_full,
            "teacher_flow_t0": tf0,
            "teacher_flow_t1": tf1,
            "valid_ba": valid_ba,
            "valid_bc": valid_bc,
            "vis_target": torch.zeros(b, 2, hh, ww),
            "vis_valid": torch.zeros(b, 2, hh, ww),
        }
        aux = {"pred": pred, "flow_list": [flow_half]}
        denoms = lv3.compute_effective_batch_valid_denoms(batch)

        # Fail-closed teacher_grad_tau negatif / non-finite / bool
        for bad_tau in (-1e-6, -1.0, float("nan"), float("inf"), float("-inf"), True, False):
            with self.assertRaises(ValueError):
                lv3.compute_anime_v3_losses(aux, batch, dists_fn=dists_fn, teacher_grad_tau=bad_tau)

        # (a) Regresi bitwise default Rev 6 (omitted vs explicit False/0.0 + referensi analitis Rev 6)
        out_default = lv3.compute_anime_v3_losses(aux, batch, dists_fn=dists_fn, effective_denoms=denoms)
        out_explicit = lv3.compute_anime_v3_losses(
            aux,
            batch,
            dists_fn=dists_fn,
            effective_denoms=denoms,
            teacher_exclude_clean=False,
            teacher_grad_tau=0.0,
        )
        for k, v in out_default.items():
            if torch.is_tensor(v):
                self.assertTrue(torch.equal(v, out_explicit[k]), f"Default Rev 6 tidak bitwise identik pada {k}")
            else:
                self.assertEqual(v, out_explicit[k])
        self.assertEqual(out_default["teacher_kept_ratio_ba"], 1.0)
        self.assertEqual(out_default["teacher_kept_ratio_bc"], 1.0)
        expected_epe0 = math.sqrt(8.0 + 1e-6)
        self.assertAlmostEqual(float(out_default["loss_flow_ba"].item()), expected_epe0, places=5)

        # (b) Penyebut lama (pre-eksklusi) saat teacher_exclude_clean=True (baik dgn effective_denoms maupun None)
        out_excl_with_denoms = lv3.compute_anime_v3_losses(
            aux,
            batch,
            dists_fn=dists_fn,
            effective_denoms=denoms,
            teacher_exclude_clean=True,
            teacher_grad_tau=0.0,
        )
        out_excl_no_denoms = lv3.compute_anime_v3_losses(
            aux,
            batch,
            dists_fn=dists_fn,
            effective_denoms=None,
            teacher_exclude_clean=True,
            teacher_grad_tau=0.0,
        )
        # 40 dari 100 piksel tersisa -> loss HARUS tepat 0.4 * expected_epe0 (bukan 1.0 * expected_epe0!)
        for out_ex in (out_excl_with_denoms, out_excl_no_denoms):
            self.assertAlmostEqual(float(out_ex["loss_flow_ba"].item()), 0.4 * expected_epe0, places=5)
            self.assertAlmostEqual(out_ex["teacher_kept_ratio_ba"], 0.4, places=6)
            self.assertAlmostEqual(out_ex["teacher_kept_ratio_bc"], 0.4, places=6)

        # Pastikan clean_mask half-res memberi hasil identik dengan clean_mask full-res
        batch_half_cm = dict(batch)
        batch_half_cm["clean_mask"] = clean_half
        out_excl_half_cm = lv3.compute_anime_v3_losses(
            aux,
            batch_half_cm,
            dists_fn=dists_fn,
            effective_denoms=lv3.compute_effective_batch_valid_denoms(batch_half_cm),
            teacher_exclude_clean=True,
            teacher_grad_tau=0.0,
        )
        self.assertAlmostEqual(
            float(out_excl_half_cm["loss_flow_ba"].item()),
            float(out_excl_with_denoms["loss_flow_ba"].item()),
            places=6,
        )

        # (c) Gradien flow tepat 0.0 pada seluruh piksel clean_mask > 0.5 dan non-nol pada piksel valid non-clean
        flow_half_grad = torch.zeros(b, 4, hh, ww, requires_grad=True)
        out_grad = lv3.compute_anime_v3_losses(
            {"pred": pred, "flow_list": [flow_half_grad]},
            batch,
            dists_fn=dists_fn,
            effective_denoms=denoms,
            teacher_exclude_clean=True,
            teacher_grad_tau=0.0,
        )
        out_grad["loss_teacher_flow"].backward()
        self.assertIsNotNone(flow_half_grad.grad)
        clean_bool = (clean_half > 0.5).expand(-1, 4, -1, -1)
        non_clean_valid_bool = ((valid_ba > 0.5) & (clean_half <= 0.5)).expand(-1, 2, -1, -1)
        self.assertEqual(float(flow_half_grad.grad[clean_bool].abs().max().item()), 0.0)
        self.assertGreater(float(flow_half_grad.grad[:, 0:2][non_clean_valid_bool].abs().min().item()), 0.0)

        # (d) teacher_grad_tau > 0 + exclude_clean: finite, 0-denom, ekstrem tau, & paritas microbatch
        # Perluas valid_ba/bc agar melewati tepi x = ww//2 (kolom 15 & 16 punya Sobel gmag > 0.05)
        batch_edge = dict(batch)
        v_edge = torch.zeros(b, 1, hh, ww)
        v_edge[:2, :, 8:16, 12:20] = 1.0
        v_edge[2:, :, 8:20, 12:22] = 1.0
        batch_edge["valid_ba"] = v_edge
        batch_edge["valid_bc"] = v_edge
        denoms_edge = lv3.compute_effective_batch_valid_denoms(batch_edge)

        flow_full = torch.randn(b, 4, h, w, requires_grad=True)
        pred_req = pred.clone().requires_grad_(True)
        full_edge_losses = lv3.compute_anime_v3_losses(
            {"pred": pred_req, "flow_list": [flow_full]},
            batch_edge,
            dists_fn=dists_fn,
            effective_denoms=denoms_edge,
            teacher_exclude_clean=True,
            teacher_grad_tau=0.05,
        )
        self.assertGreater(full_edge_losses["teacher_kept_ratio_ba"], 0.0)
        self.assertLess(full_edge_losses["teacher_kept_ratio_ba"], 1.0)
        self.assertGreater(float(full_edge_losses["loss_flow_ba"].item()), 0.0)
        self.assertTrue(bool(torch.isfinite(full_edge_losses["total_loss"]).item()))

        # Paritas microbatch (0:2) + (2:4) dgn exclude_clean=True & teacher_grad_tau=0.05
        loss_keys_edge = [k for k, v in full_edge_losses.items() if torch.is_tensor(v)]
        accum_edge = {k: 0.0 for k in loss_keys_edge}
        for s, e in ((0, 2), (2, 4)):
            mb_out = lv3.compute_anime_v3_losses(
                {"pred": pred_req[s:e], "flow_list": [flow_full[s:e]]},
                {k: v[s:e] for k, v in batch_edge.items()},
                dists_fn=dists_fn,
                effective_denoms=denoms_edge,
                microbatch_weight=float(e - s) / float(b),
                teacher_exclude_clean=True,
                teacher_grad_tau=0.05,
            )
            for k in loss_keys_edge:
                accum_edge[k] += float(mb_out[k].item())
        for k in loss_keys_edge:
            self.assertAlmostEqual(
                accum_edge[k],
                float(full_edge_losses[k].item()),
                places=5,
                msg=f"Paritas microbatch Rev 7 gagal untuk {k}",
            )

        # Tau ekstrem (0 piksel tersisa, raw > 0) -> loss 0.0, kept_ratio 0.0, backward finite
        out_tau_high = lv3.compute_anime_v3_losses(
            {"pred": pred_req, "flow_list": [flow_full]},
            batch_edge,
            dists_fn=dists_fn,
            effective_denoms=denoms_edge,
            teacher_exclude_clean=True,
            teacher_grad_tau=5.0,
        )
        self.assertEqual(float(out_tau_high["loss_flow_ba"].item()), 0.0)
        self.assertEqual(float(out_tau_high["loss_flow_bc"].item()), 0.0)
        self.assertEqual(out_tau_high["teacher_kept_ratio_ba"], 0.0)
        self.assertEqual(out_tau_high["teacher_kept_ratio_bc"], 0.0)

        # Raw valid == 0 (0-denom) -> loss 0.0, kept_ratio 1.0, backward finite
        batch_zero_v = dict(batch_edge)
        batch_zero_v["valid_ba"] = torch.zeros_like(v_edge)
        batch_zero_v["valid_bc"] = torch.zeros_like(v_edge)
        denoms_zero_v = lv3.compute_effective_batch_valid_denoms(batch_zero_v)
        out_zero_v = lv3.compute_anime_v3_losses(
            {"pred": pred_req, "flow_list": [flow_full]},
            batch_zero_v,
            dists_fn=dists_fn,
            effective_denoms=denoms_zero_v,
            teacher_exclude_clean=True,
            teacher_grad_tau=0.05,
        )
        self.assertEqual(float(out_zero_v["loss_flow_ba"].item()), 0.0)
        self.assertEqual(float(out_zero_v["loss_flow_bc"].item()), 0.0)
        self.assertEqual(out_zero_v["teacher_kept_ratio_ba"], 1.0)
        self.assertEqual(out_zero_v["teacher_kept_ratio_bc"], 1.0)
        out_zero_v["total_loss"].backward()
        self.assertIsNotNone(flow_full.grad)
        self.assertTrue(bool(torch.isfinite(flow_full.grad).all().item()))

    def test_11_m4_fullframe_crop_window_warp_valid_parity_and_guards(self) -> None:
        import torch
        from model.warplayer import warp as warplayer_warp
        from scripts.anime_v3 import splits_and_teacher as st_v3

        # 1) compute_fullframe_crop_window: non-multiple-16, tepi, & fail-closed
        for (x0, y0) in ((1222, 427), (330, 180), (0, 0), (1344, 504)):
            cx0, cy0, cw, ch = m_v3.compute_fullframe_crop_window(
                x0, y0, 576, 576, margin=128, full_h_pad=1152, full_w_pad=1920
            )
            self.assertEqual((cw, ch), (848, 848))
            self.assertEqual((cx0 % 16, cy0 % 16, cw % 16, ch % 16), (0, 0, 0, 0))
            self.assertGreaterEqual(cx0, 0)
            self.assertGreaterEqual(cy0, 0)
            self.assertLessEqual(cx0 + cw, 1920)
            self.assertLessEqual(cy0 + ch, 1152)
            self.assertLessEqual(cx0, x0)
            self.assertLessEqual(cy0, y0)
            self.assertGreaterEqual(cx0 + cw, x0 + 576)
            self.assertGreaterEqual(cy0 + ch, y0 + 576)

        with self.assertRaises(ValueError):
            m_v3.compute_fullframe_crop_window(10, 10, 64, 64, margin=-1, full_h_pad=256, full_w_pad=256)
        with self.assertRaises(ValueError):
            m_v3.compute_fullframe_crop_window(10, 10, 64, 64, margin=16, full_h_pad=250, full_w_pad=256)
        with self.assertRaises(ValueError):
            m_v3.compute_fullframe_crop_window(200, 10, 64, 64, margin=16, full_h_pad=256, full_w_pad=256)
        with self.assertRaises(ValueError):
            m_v3.compute_fullframe_crop_window(True, 10, 64, 64, margin=16, full_h_pad=256, full_w_pad=256)  # type: ignore[arg-type]

        # 2) _fullframe_warp & _compute_in_bounds_valid_crop paritas bit-eksak vs full-frame (B=2, flow lintas-batas jendela)
        torch.manual_seed(83)
        b, fh, fw = 2, 256, 320
        orig_hw = (240, 320)
        src_full = torch.rand(b, 4, fh, fw, dtype=torch.float32)
        flow_full = torch.randn(b, 2, fh, fw, dtype=torch.float32) * 30.0
        # Paksa vektor flow menunjuk keluar jendela lokal tetapi masih di dalam global orig_hw
        flow_full[0, 0, :, :] = 45.0
        flow_full[1, 0, :, :] = -45.0
        cx0_list = [16, 176]
        cy0_list = [32, 128]
        cw_t, ch_t = 96, 128

        m_v3._sync_warplayer_device(src_full.device)
        warped_ref = warplayer_warp(src_full, flow_full)
        valid_ref = m_v3.IFNetAnimeV3._compute_in_bounds_valid(flow_full, orig_hw)

        flow_crop = torch.cat(
            [flow_full[i : i + 1, :, cy0_list[i] : cy0_list[i] + ch_t, cx0_list[i] : cx0_list[i] + cw_t] for i in range(b)],
            dim=0,
        )
        warped_ref_crop = torch.cat(
            [warped_ref[i : i + 1, :, cy0_list[i] : cy0_list[i] + ch_t, cx0_list[i] : cx0_list[i] + cw_t] for i in range(b)],
            dim=0,
        )
        valid_ref_crop = torch.cat(
            [valid_ref[i : i + 1, :, cy0_list[i] : cy0_list[i] + ch_t, cx0_list[i] : cx0_list[i] + cw_t] for i in range(b)],
            dim=0,
        )

        warped_got = m_v3._fullframe_warp(src_full, flow_crop, cx0_list, cy0_list)
        valid_got = m_v3._compute_in_bounds_valid_crop(flow_crop, orig_hw, cx0_list, cy0_list)
        self.assertLessEqual(float((warped_got - warped_ref_crop).abs().max().item()), 1e-6)
        self.assertTrue(torch.equal(valid_got, valid_ref_crop))
        # Cek khusus: sampel 1 di y>=240 (16 baris area padding bawah) wajib valid=0.0
        pad_slice = valid_got[1, :, 240 - 128 :, :]
        self.assertEqual(pad_slice.shape[-2], 16)
        self.assertEqual(float(pad_slice.abs().max().item()), 0.0)

        # 3) Paritas forward_fullframe_crop vs forward() penuh dengan alpha & inj aktif non-nol (B=2, non-kelipatan-16)
        torch.manual_seed(91)
        pretrained_p = REPO_ROOT / "06_CHECKPOINTS" / "pretrained" / "flownet.pkl"
        model = m_v3.build_ifnet_anime_v3(
            backbone_ckpt_path=pretrained_p if pretrained_p.is_file() else None,
            device="cpu",
        ).eval()
        with torch.no_grad():
            model.alpha_raw.fill_(0.08)  # alpha = 0.8 aktif
            model.inj_2to3.weight.normal_(mean=0.0, std=0.05)
            model.inj_2to3.bias.fill_(0.01)
            model.inj_3to4.weight.normal_(mean=0.0, std=0.05)
            model.inj_3to4.bias.fill_(-0.01)

        # Input non-kelipatan-128 (360x480 -> pad ke 384x512) dengan 2 inner_boxes non-kelipatan-16 berbeda
        x_full = torch.rand(2, 6, 360, 480, dtype=torch.float32)
        inner_boxes = [(37, 29, 96, 96), (341, 219, 96, 96)]
        with torch.no_grad():
            fl_full, _, _, aux_full = model(x_full, timestep=0.5, return_aux=True)
            fl_crop, _, _, aux_crop = model.forward_fullframe_crop(
                x_full,
                inner_boxes=inner_boxes,
                margin=128,
                timestep=0.5,
                return_aux=True,
            )

        def _slice_ref(t: torch.Tensor) -> torch.Tensor:
            return torch.cat(
                [t[i : i + 1, :, y0 : y0 + ih, x0 : x0 + iw] for i, (x0, y0, ih, iw) in enumerate(inner_boxes)],
                dim=0,
            )

        pred_ref = _slice_ref(aux_full["pred"])
        pred_diff_mean = float((aux_crop["pred"] - pred_ref).abs().mean().item())
        pred_diff_max = float((aux_crop["pred"] - pred_ref).abs().max().item())
        self.assertLessEqual(pred_diff_mean, 1e-4)
        self.assertLessEqual(pred_diff_max, 1e-2)

        for k in ("vis2", "vis3", "vis4"):
            v_ref = _slice_ref(aux_full["vis_logits"][k])
            self.assertEqual(tuple(aux_crop["vis_logits"][k].shape), (2, 2, 96, 96))
            self.assertLessEqual(float((aux_crop["vis_logits"][k] - v_ref).abs().mean().item()), 1e-3)

        self.assertEqual(len(fl_crop), 5)
        for s_idx in range(5):
            f_ref = _slice_ref(fl_full[s_idx])
            self.assertEqual(tuple(fl_crop[s_idx].shape), (2, 4, 96, 96))
            if s_idx in (0, 1):
                self.assertEqual(float((fl_crop[s_idx] - f_ref).abs().max().item()), 0.0)
            else:
                self.assertLessEqual(float((fl_crop[s_idx] - f_ref).abs().mean().item()), 1e-2)

        # Cek gradien hidup hanya pada block2..4 + vis + inj + alpha, dan 0/None pada encode/block0/block1
        model.train()
        model.zero_grad(set_to_none=True)
        _, _, _, aux_tr = model.forward_fullframe_crop(
            x_full,
            inner_boxes=inner_boxes,
            margin=64,
            timestep=0.5,
            return_aux=True,
        )
        loss_tr = (
            aux_tr["pred"].mean()
            + aux_tr["vis_logits"]["vis2"].mean()
            + aux_tr["vis_logits"]["vis3"].mean()
            + aux_tr["vis_logits"]["vis4"].mean()
        )
        loss_tr.backward()
        for frozen_name in ("encode", "block0", "block1"):
            for p in getattr(model.backbone, frozen_name).parameters():
                self.assertIsNone(p.grad, f"Blok beku {frozen_name} tidak boleh menerima gradien di M4.")
        for pname, param in (
            ("vis2.conv_out.weight", model.vis2.conv_out.weight),
            ("vis3.conv_out.weight", model.vis3.conv_out.weight),
            ("vis4.conv_out.weight", model.vis4.conv_out.weight),
            ("inj_2to3.weight", model.inj_2to3.weight),
            ("inj_3to4.weight", model.inj_3to4.weight),
            ("alpha_raw", model.alpha_raw),
        ):
            self.assertIsNotNone(param.grad, f"Gradien M4 {pname} tidak boleh None.")
            self.assertTrue(bool(torch.isfinite(param.grad).all().item()))
            self.assertGreater(float(param.grad.abs().max().item()), 0.0)

        # 4) Fail-closed guards: outer_boxes non-kelipatan-16, tidak melingkupi inner, dan kontrak WF #32 (block1 boleh trainable; encode/block0 tetap fail-closed)
        with self.assertRaises(ValueError):
            model.forward_fullframe_crop(
                x_full,
                inner_boxes=inner_boxes,
                outer_boxes=[(10, 16, 160, 160), (320, 192, 160, 160)],
            )
        with self.assertRaises(ValueError):
            model.forward_fullframe_crop(
                x_full,
                inner_boxes=inner_boxes,
                outer_boxes=[(64, 16, 160, 160), (320, 192, 160, 160)],
            )
        with self.assertRaises(ValueError):
            model.forward_fullframe_crop(
                x_full,
                inner_boxes=[(37, 29, 96, 96), (341, 219, 64, 96)],
            )

        model_unfrozen = m_v3.build_ifnet_anime_v3(
            unfrozen_blocks=("block1", "block2", "block3", "block4"),
            device="cpu",
        ).train()
        fl_b1, _, _, _ = model_unfrozen.forward_fullframe_crop(
            x_full[:1], inner_boxes=[(37, 29, 96, 96)], margin=64
        )
        self.assertFalse(fl_b1[0].requires_grad)
        self.assertTrue(fl_b1[1].requires_grad)

        for forbidden_block in ("encode", "block0"):
            mdl_bad = m_v3.build_ifnet_anime_v3(
                unfrozen_blocks=("block1", "block2", "block3", "block4"),
                device="cpu",
            )
            next(getattr(mdl_bad.backbone, forbidden_block).parameters()).requires_grad = True
            with self.assertRaises(RuntimeError):
                mdl_bad.forward_fullframe_crop(x_full[:1], inner_boxes=[(37, 29, 96, 96)], margin=64)

        # 5) compute_clean_mask_halfres paritas bitwise dgn compute_teacher_supervision_halfres + fail-closed
        rng = np.random.default_rng(123)
        img_a = rng.random((64, 80, 3), dtype=np.float32)
        img_b = rng.random((64, 80, 3), dtype=np.float32)
        img_c = rng.random((64, 80, 3), dtype=np.float32)
        base_out = st_v3._mock_base_rife_pred(img_a, img_c, 0.5)
        sup = st_v3.compute_teacher_supervision_halfres(
            img_a,
            img_b,
            img_c,
            raft_flow_fn=st_v3._mock_raft_flow_2hw,
            base_rife_fn=st_v3._mock_base_rife_pred,
        )
        cm_direct = st_v3.compute_clean_mask_halfres(base_out["pred"], img_b)
        self.assertEqual(cm_direct.dtype, np.uint8)
        self.assertEqual(cm_direct.shape, (1, 32, 40))
        self.assertTrue(np.array_equal(cm_direct, sup["clean_mask"]))

        with self.assertRaises(ValueError):
            st_v3.compute_clean_mask_halfres(base_out["pred"], img_b, err_thresh=-0.01)
        with self.assertRaises(ValueError):
            st_v3.compute_clean_mask_halfres(base_out["pred"], img_b, err_thresh=True)  # type: ignore[arg-type]
        bad_nan = base_out["pred"].copy()
        bad_nan[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            st_v3.compute_clean_mask_halfres(bad_nan, img_b)


if __name__ == "__main__":
    unittest.main()
