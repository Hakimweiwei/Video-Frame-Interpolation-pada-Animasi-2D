"""Unit test CPU-only WF #32 Paket A (#442): `model/IFNet_AnimeV3.py` (block1 trainable + grad ckpt)."""

from __future__ import annotations

import ast
import inspect
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Tuple
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model import IFNet_AnimeV3 as m_v3


class TestIFNetAnimeV3WF32(unittest.TestCase):
    def test_01_static_invariants_lazy_torch_zero_assert_and_api_defaults(self) -> None:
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

        self.assertEqual(m_v3.DEFAULT_UNFROZEN_BLOCKS, ("block2", "block3", "block4"))
        self.assertEqual(m_v3.ALLOWED_UNFROZEN_BLOCKS, ("block1", "block2", "block3", "block4"))
        self.assertIn("ALLOWED_UNFROZEN_BLOCKS", m_v3.__all__)
        self.assertIn("DEFAULT_UNFROZEN_BLOCKS", m_v3.__all__)

        sig = inspect.signature(m_v3.IFNetAnimeV3.forward_fullframe_crop)
        self.assertIn("block1_grad_ckpt", sig.parameters)
        p_ckpt = sig.parameters["block1_grad_ckpt"]
        self.assertEqual(p_ckpt.kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertIs(p_ckpt.default, False)

    def test_02_set_trainable_blocks_allowlist_lr_groups_and_negatives(self) -> None:
        model = m_v3.build_ifnet_anime_v3(device="cpu").train()
        self.assertEqual(model.unfrozen_blocks, ("block2", "block3", "block4"))
        for bname in ("encode", "block0", "block1"):
            mod = getattr(model.backbone, bname)
            self.assertFalse(mod.training)
            self.assertTrue(all(not p.requires_grad for p in mod.parameters()))
        for bname in ("block2", "block3", "block4"):
            mod = getattr(model.backbone, bname)
            self.assertTrue(mod.training)
            self.assertTrue(all(p.requires_grad for p in mod.parameters()))

        # Buka block1..4 saat model dalam mode train() -> block1 ikut train() & requires_grad=True
        model.set_trainable_blocks(("block1", "block2", "block3", "block4"))
        self.assertEqual(model.unfrozen_blocks, ("block1", "block2", "block3", "block4"))
        for bname in ("encode", "block0"):
            mod = getattr(model.backbone, bname)
            self.assertFalse(mod.training)
            self.assertTrue(all(not p.requires_grad for p in mod.parameters()))
        for bname in ("block1", "block2", "block3", "block4"):
            mod = getattr(model.backbone, bname)
            self.assertTrue(mod.training)
            self.assertTrue(all(p.requires_grad for p in mod.parameters()))

        # Verifikasi param groups: block1 -> backbone_coarse (7.5e-6), block2..4 -> backbone_fine (3e-5), baru -> 3e-4
        groups = {g["name"]: g for g in model.get_optimizer_param_groups()}
        self.assertIn("backbone_coarse", groups)
        self.assertIn("backbone_coarse_no_decay", groups)
        self.assertAlmostEqual(groups["backbone_coarse"]["lr"], 7.5e-6, places=12)
        self.assertAlmostEqual(groups["backbone_coarse"]["weight_decay"], 1e-4, places=12)
        self.assertAlmostEqual(groups["backbone_coarse_no_decay"]["lr"], 7.5e-6, places=12)
        self.assertEqual(groups["backbone_coarse_no_decay"]["weight_decay"], 0.0)
        self.assertAlmostEqual(groups["backbone_fine"]["lr"], 3e-5, places=12)
        self.assertAlmostEqual(groups["vis_and_injection"]["lr"], 3e-4, places=12)
        self.assertAlmostEqual(groups["fusion_alpha"]["lr"], 3e-4, places=12)
        self.assertEqual(groups["fusion_alpha"]["weight_decay"], 0.0)

        coarse_ids = {id(p) for p in groups["backbone_coarse"]["params"] + groups["backbone_coarse_no_decay"]["params"]}
        block1_ids = {id(p) for p in model.backbone.block1.parameters()}
        self.assertEqual(coarse_ids, block1_ids)

        # Subset valid lain & eval mode sinkron
        model.eval()
        model.set_trainable_blocks([" block1 ", "block4"])
        self.assertEqual(model.unfrozen_blocks, ("block1", "block4"))
        self.assertFalse(model.backbone.block1.training)
        self.assertTrue(all(p.requires_grad for p in model.backbone.block1.parameters()))
        self.assertTrue(all(not p.requires_grad for p in model.backbone.block2.parameters()))
        self.assertTrue(all(not p.requires_grad for p in model.backbone.block3.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.backbone.block4.parameters()))

        # Negatif fail-closed: encode, block0, duplikat, kosong, unknown, tipe salah
        bad_cases = (
            ("encode", "block2"),
            ("block0", "block2", "block3", "block4"),
            ("encode", "block0", "block1", "block2", "block3", "block4"),
            ("block1", "block1", "block2"),
            ("block2", " block2 "),
            (),
            [],
            ("block5",),
            ("",),
            "block1",
            b"block1",
            None,
            123,
            ("block1", None),
            ("block1", 2),
        )
        for bad in bad_cases:
            with self.assertRaises(ValueError, msg=f"Seharusnya menolak unfrozen_blocks={bad!r}"):
                model.set_trainable_blocks(bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError, msg=f"build_ifnet_anime_v3 seharusnya menolak {bad!r}"):
                m_v3.build_ifnet_anime_v3(unfrozen_blocks=bad, device="cpu")  # type: ignore[arg-type]

    def test_03_frozen_block1_bit_identical_wf31_and_optimizer_step(self) -> None:
        import torch

        torch.manual_seed(101)
        model_a = m_v3.build_ifnet_anime_v3(device="cpu").train()
        with torch.no_grad():
            model_a.alpha_raw.fill_(0.05)
            model_a.inj_2to3.weight.normal_(0.0, 0.02)
            model_a.inj_3to4.weight.normal_(0.0, 0.02)

        model_b = m_v3.build_ifnet_anime_v3(device="cpu").train()
        model_b.load_state_dict(model_a.state_dict(), strict=True)
        b1_orig = {k: v.detach().clone() for k, v in model_a.backbone.block1.state_dict().items()}

        x_full = torch.rand(2, 6, 256, 384, dtype=torch.float32)
        inner_boxes = [(33, 25, 64, 64), (241, 137, 64, 64)]

        # Saat block1 beku, block1_grad_ckpt=False vs True wajib bit-identik & block1 tetap no_grad
        fl_a, m_a, mg_a, aux_a = model_a.forward_fullframe_crop(
            x_full, inner_boxes=inner_boxes, margin=64, timestep=0.5, return_aux=True, block1_grad_ckpt=False
        )
        fl_b, m_b, mg_b, aux_b = model_b.forward_fullframe_crop(
            x_full, inner_boxes=inner_boxes, margin=64, timestep=0.5, return_aux=True, block1_grad_ckpt=True
        )

        self.assertFalse(fl_a[0].requires_grad)
        self.assertFalse(fl_a[1].requires_grad)
        self.assertTrue(fl_a[2].requires_grad)
        self.assertTrue(torch.equal(m_a, m_b))
        self.assertTrue(torch.equal(mg_a[4], mg_b[4]))
        for s_idx in range(5):
            self.assertTrue(torch.equal(fl_a[s_idx], fl_b[s_idx]))
        for vk in ("vis2", "vis3", "vis4"):
            self.assertTrue(torch.equal(aux_a["vis_logits"][vk], aux_b["vis_logits"][vk]))
            self.assertTrue(torch.equal(aux_a["vis_probs"][vk], aux_b["vis_probs"][vk]))

        opt_a = torch.optim.AdamW(model_a.get_optimizer_param_groups())
        opt_b = torch.optim.AdamW(model_b.get_optimizer_param_groups())

        loss_a = (
            aux_a["pred"].mean()
            + fl_a[4].mean()
            + aux_a["vis_logits"]["vis2"].mean()
            + aux_a["vis_logits"]["vis3"].mean()
            + aux_a["vis_logits"]["vis4"].mean()
        )
        loss_b = (
            aux_b["pred"].mean()
            + fl_b[4].mean()
            + aux_b["vis_logits"]["vis2"].mean()
            + aux_b["vis_logits"]["vis3"].mean()
            + aux_b["vis_logits"]["vis4"].mean()
        )
        loss_a.backward()
        loss_b.backward()

        for frozen_name in ("encode", "block0", "block1"):
            for p in getattr(model_a.backbone, frozen_name).parameters():
                self.assertIsNone(p.grad)
            for p in getattr(model_b.backbone, frozen_name).parameters():
                self.assertIsNone(p.grad)

        for (na, pa), (nb, pb) in zip(model_a.named_parameters(), model_b.named_parameters()):
            self.assertEqual(na, nb)
            if pa.grad is None:
                self.assertIsNone(pb.grad)
            else:
                self.assertIsNotNone(pb.grad)
                self.assertTrue(torch.equal(pa.grad, pb.grad), f"Gradien tidak bit-identik pada {na}")

        opt_a.step()
        opt_b.step()
        for k, va in model_a.state_dict().items():
            self.assertTrue(torch.equal(va, model_b.state_dict()[k]), f"Bobot pasca-1-step tidak identik: {k}")
        for k, v0 in b1_orig.items():
            self.assertTrue(torch.equal(v0, model_a.backbone.block1.state_dict()[k]), f"Bobot block1 beku berubah: {k}")

    def test_04_unfrozen_block1_forward_parity_vs_fullframe_forward(self) -> None:
        import torch

        torch.manual_seed(202)
        pretrained_p = REPO_ROOT / "06_CHECKPOINTS" / "pretrained" / "flownet.pkl"
        model = m_v3.build_ifnet_anime_v3(
            backbone_ckpt_path=pretrained_p if pretrained_p.is_file() else None,
            unfrozen_blocks=("block1", "block2", "block3", "block4"),
            device="cpu",
        ).train()
        with torch.no_grad():
            model.alpha_raw.fill_(0.08)
            model.inj_2to3.weight.normal_(0.0, 0.05)
            model.inj_2to3.bias.fill_(0.01)
            model.inj_3to4.weight.normal_(0.0, 0.05)
            model.inj_3to4.bias.fill_(-0.01)

        # Input non-kelipatan-128 (360x480 -> pad ke 384x512) dengan 2 inner_boxes non-kelipatan-16
        x_full = torch.rand(2, 6, 360, 480, dtype=torch.float32)
        inner_boxes = [(37, 29, 96, 96), (341, 219, 96, 96)]

        with torch.no_grad():
            fl_full, _, _, aux_full = model(x_full, timestep=0.5, return_aux=True)

        def _slice_ref(t: torch.Tensor) -> torch.Tensor:
            return torch.cat(
                [t[i : i + 1, :, y0 : y0 + ih, x0 : x0 + iw] for i, (x0, y0, ih, iw) in enumerate(inner_boxes)],
                dim=0,
            )

        pred_ref = _slice_ref(aux_full["pred"])
        for ckpt_flag in (False, True):
            fl_crop, _, _, aux_crop = model.forward_fullframe_crop(
                x_full,
                inner_boxes=inner_boxes,
                margin=128,
                timestep=0.5,
                return_aux=True,
                block1_grad_ckpt=ckpt_flag,
            )
            self.assertFalse(fl_crop[0].requires_grad)
            self.assertTrue(fl_crop[1].requires_grad)
            self.assertTrue(aux_crop["pred"].requires_grad)

            self.assertEqual(float((fl_crop[0] - _slice_ref(fl_full[0])).abs().max().item()), 0.0)
            self.assertLessEqual(float((fl_crop[1] - _slice_ref(fl_full[1])).abs().max().item()), 1e-6)
            self.assertLessEqual(float((aux_crop["pred"] - pred_ref).abs().mean().item()), 1e-4)
            self.assertLessEqual(float((aux_crop["pred"] - pred_ref).abs().max().item()), 1e-2)
            for vk in ("vis2", "vis3", "vis4"):
                v_ref = _slice_ref(aux_full["vis_logits"][vk])
                self.assertLessEqual(float((aux_crop["vis_logits"][vk] - v_ref).abs().mean().item()), 1e-3)
            for s_idx in (2, 3, 4):
                f_ref = _slice_ref(fl_full[s_idx])
                self.assertLessEqual(float((fl_crop[s_idx] - f_ref).abs().mean().item()), 1e-2)

    def test_05_unfrozen_block1_live_grads_ckpt_parity_1e6_and_saved_tensor_reduction(self) -> None:
        import torch
        import torch.utils.checkpoint as ckpt_mod

        torch.manual_seed(303)
        model_plain = m_v3.build_ifnet_anime_v3(
            unfrozen_blocks=("block1", "block2", "block3", "block4"),
            device="cpu",
        ).train()
        with torch.no_grad():
            model_plain.alpha_raw.fill_(0.06)
            model_plain.inj_2to3.weight.normal_(0.0, 0.03)
            model_plain.inj_3to4.weight.normal_(0.0, 0.03)

        model_ckpt = m_v3.build_ifnet_anime_v3(
            unfrozen_blocks=("block1", "block2", "block3", "block4"),
            device="cpu",
        ).train()
        model_ckpt.load_state_dict(model_plain.state_dict(), strict=True)

        x_full = torch.rand(2, 6, 256, 384, dtype=torch.float32)
        inner_boxes = [(35, 27, 64, 64), (243, 139, 64, 64)]

        # Uji 1: plain (block1_grad_ckpt=False) dengan penghitung saved tensors
        saved_plain_bytes: List[int] = []
        with torch.autograd.graph.saved_tensors_hooks(
            lambda t: (saved_plain_bytes.append(t.numel() * t.element_size()), t)[1],
            lambda t: t,
        ):
            fl_p, m_p, mg_p, aux_p = model_plain.forward_fullframe_crop(
                x_full,
                inner_boxes=inner_boxes,
                margin=64,
                timestep=0.5,
                return_aux=True,
                block1_grad_ckpt=False,
            )
            # Sengaja TIDAK memakai fl_p[1] langsung di loss -> gradien ke block1 wajib mengalir lewat flow1->slicing->warp->block2..4
            loss_p = (
                aux_p["pred"].mean()
                + 0.2 * fl_p[4].abs().mean()
                + 0.1 * aux_p["vis_logits"]["vis2"].mean()
                + 0.1 * aux_p["vis_logits"]["vis3"].mean()
                + 0.1 * aux_p["vis_logits"]["vis4"].mean()
            )
            loss_p.backward()

        # Uji 2: checkpoint (block1_grad_ckpt=True) + spy use_reentrant=False & penghitung saved tensors
        ckpt_calls: List[Dict[str, object]] = []
        orig_ckpt = ckpt_mod.checkpoint

        def _spy_ckpt(fn, *args, **kwargs):
            ckpt_calls.append({"use_reentrant": kwargs.get("use_reentrant")})
            return orig_ckpt(fn, *args, **kwargs)

        saved_ckpt_bytes: List[int] = []
        with mock.patch.object(ckpt_mod, "checkpoint", side_effect=_spy_ckpt):
            with torch.autograd.graph.saved_tensors_hooks(
                lambda t: (saved_ckpt_bytes.append(t.numel() * t.element_size()), t)[1],
                lambda t: t,
            ):
                fl_c, m_c, mg_c, aux_c = model_ckpt.forward_fullframe_crop(
                    x_full,
                    inner_boxes=inner_boxes,
                    margin=64,
                    timestep=0.5,
                    return_aux=True,
                    block1_grad_ckpt=True,
                )
                loss_c = (
                    aux_c["pred"].mean()
                    + 0.2 * fl_c[4].abs().mean()
                    + 0.1 * aux_c["vis_logits"]["vis2"].mean()
                    + 0.1 * aux_c["vis_logits"]["vis3"].mean()
                    + 0.1 * aux_c["vis_logits"]["vis4"].mean()
                )
                loss_c.backward()

        self.assertEqual(len(ckpt_calls), 1)
        self.assertIs(ckpt_calls[0]["use_reentrant"], False)
        # Checkpointing inti block1 wajib menurunkan total byte tensor yang disimpan untuk backward
        self.assertLess(sum(saved_ckpt_bytes), sum(saved_plain_bytes))

        # Verifikasi paritas output <= 1e-6
        self.assertLessEqual(float((m_p - m_c).abs().max().item()), 1e-6)
        self.assertLessEqual(float((mg_p[4] - mg_c[4]).abs().max().item()), 1e-6)
        for s_idx in range(5):
            self.assertLessEqual(float((fl_p[s_idx] - fl_c[s_idx]).abs().max().item()), 1e-6)
        for vk in ("vis2", "vis3", "vis4"):
            self.assertLessEqual(float((aux_p["vis_logits"][vk] - aux_c["vis_logits"][vk]).abs().max().item()), 1e-6)

        # Verifikasi encode & block0 tetap None/0; block1 & block2..4 & modul baru hidup, finite, non-nol, & paritas <= 1e-6
        for frozen_name in ("encode", "block0"):
            for p in getattr(model_plain.backbone, frozen_name).parameters():
                self.assertIsNone(p.grad, f"plain: {frozen_name} tidak boleh menerima gradien.")
            for p in getattr(model_ckpt.backbone, frozen_name).parameters():
                self.assertIsNone(p.grad, f"ckpt: {frozen_name} tidak boleh menerima gradien.")

        for bname in ("block1", "block2", "block3", "block4"):
            p_params = list(getattr(model_plain.backbone, bname).named_parameters())
            c_params = dict(getattr(model_ckpt.backbone, bname).named_parameters())
            self.assertGreater(len(p_params), 0)
            max_block_grad = 0.0
            for pname, pp in p_params:
                cp = c_params[pname]
                self.assertIsNotNone(pp.grad, f"plain: {bname}.{pname} grad None.")
                self.assertIsNotNone(cp.grad, f"ckpt: {bname}.{pname} grad None.")
                self.assertTrue(bool(torch.isfinite(pp.grad).all().item()))
                self.assertTrue(bool(torch.isfinite(cp.grad).all().item()))
                gdiff = float((pp.grad - cp.grad).abs().max().item())
                self.assertLessEqual(gdiff, 1e-6, f"Paritas gradien > 1e-6 pada {bname}.{pname}: {gdiff}")
                max_block_grad = max(max_block_grad, float(pp.grad.abs().max().item()))
            self.assertGreater(max_block_grad, 0.0, f"Gradien mati pada {bname}.")

        for mod_name in ("vis2", "vis3", "vis4", "inj_2to3", "inj_3to4"):
            for pname, pp in getattr(model_plain, mod_name).named_parameters():
                cp = dict(getattr(model_ckpt, mod_name).named_parameters())[pname]
                self.assertIsNotNone(pp.grad)
                self.assertIsNotNone(cp.grad)
                self.assertTrue(bool(torch.isfinite(pp.grad).all().item()))
                self.assertTrue(bool(torch.isfinite(cp.grad).all().item()))
                self.assertLessEqual(float((pp.grad - cp.grad).abs().max().item()), 1e-6)
        self.assertIsNotNone(model_plain.alpha_raw.grad)
        self.assertIsNotNone(model_ckpt.alpha_raw.grad)
        self.assertGreater(float(model_plain.alpha_raw.grad.abs().max().item()), 0.0)
        self.assertLessEqual(float((model_plain.alpha_raw.grad - model_ckpt.alpha_raw.grad).abs().max().item()), 1e-6)

        # Uji 3: cek kompatibilitas autocast (BF16 CPU) antara block1_grad_ckpt=False vs True
        model_plain.zero_grad(set_to_none=True)
        model_ckpt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
            _, _, mg_ap, aux_ap = model_plain.forward_fullframe_crop(
                x_full[:1], inner_boxes=inner_boxes[:1], margin=64, block1_grad_ckpt=False
            )
            _, _, mg_ac, aux_ac = model_ckpt.forward_fullframe_crop(
                x_full[:1], inner_boxes=inner_boxes[:1], margin=64, block1_grad_ckpt=True
            )
            (aux_ap["pred"].float().mean()).backward()
            (aux_ac["pred"].float().mean()).backward()
        self.assertLessEqual(float((mg_ap[4].float() - mg_ac[4].float()).abs().max().item()), 1e-6)
        for pname, pp in model_plain.backbone.block1.named_parameters():
            cp = dict(model_ckpt.backbone.block1.named_parameters())[pname]
            self.assertIsNotNone(pp.grad)
            self.assertIsNotNone(cp.grad)
            self.assertLessEqual(float((pp.grad.float() - cp.grad.float()).abs().max().item()), 1e-6)

    def test_06_fail_closed_forward_guards_and_checkpoint_roundtrip(self) -> None:
        import torch

        torch.manual_seed(404)
        x_full = torch.rand(1, 6, 256, 384, dtype=torch.float32)
        inner_boxes = [(33, 25, 64, 64)]

        # 1) Paksa requires_grad=True pada encode atau block0 -> wajib RuntimeError fail-closed
        for forbidden_block in ("encode", "block0"):
            mdl = m_v3.build_ifnet_anime_v3(
                unfrozen_blocks=("block1", "block2", "block3", "block4"),
                device="cpu",
            )
            first_param = next(mdl.backbone.__getattr__(forbidden_block).parameters())
            first_param.requires_grad = True
            for ckpt_flag in (False, True):
                with self.assertRaises(RuntimeError, msg=f"Seharusnya menolak {forbidden_block} requires_grad=True"):
                    mdl.forward_fullframe_crop(
                        x_full, inner_boxes=inner_boxes, margin=64, block1_grad_ckpt=ckpt_flag
                    )

        # 2) Nilai block1_grad_ckpt non-bool & scale_list invalid -> ValueError fail-closed
        mdl_ok = m_v3.build_ifnet_anime_v3(
            unfrozen_blocks=("block1", "block2", "block3", "block4"),
            device="cpu",
        )
        for bad_ckpt in (1, 0, "true", None):
            with self.assertRaises(ValueError):
                mdl_ok.forward_fullframe_crop(
                    x_full, inner_boxes=inner_boxes, margin=64, block1_grad_ckpt=bad_ckpt  # type: ignore[arg-type]
                )
        for bad_scales in ((16, 0, 4, 2, 1), (16, -8, 4, 2, 1), (16, True, 4, 2, 1)):
            with self.assertRaises(ValueError):
                mdl_ok.forward_fullframe_crop(
                    x_full, inner_boxes=inner_boxes, margin=64, scale_list=bad_scales  # type: ignore[arg-type]
                )

        # 3) Round-trip checkpoint weights_only=True dengan unfrozen_blocks=block1..4 + tolak tampered block0
        with tempfile.TemporaryDirectory() as td:
            ckpt_p = Path(td) / "wf32_b14.pt"
            m_v3.save_anime_v3_checkpoint(mdl_ok, ckpt_p, metadata={"wf": 32, "arm": "B"})
            loaded, meta = m_v3.load_anime_v3_checkpoint(ckpt_p, device="cpu")
            self.assertEqual(meta, {"wf": 32, "arm": "B"})
            self.assertEqual(loaded.unfrozen_blocks, ("block1", "block2", "block3", "block4"))
            self.assertTrue(all(p.requires_grad for p in loaded.backbone.block1.parameters()))
            self.assertTrue(all(not p.requires_grad for p in loaded.backbone.encode.parameters()))
            self.assertTrue(all(not p.requires_grad for p in loaded.backbone.block0.parameters()))

            with torch.no_grad():
                _, _, mg0, _ = mdl_ok.eval().forward_fullframe_crop(x_full, inner_boxes=inner_boxes, margin=64)
                _, _, mg1, _ = loaded.eval().forward_fullframe_crop(x_full, inner_boxes=inner_boxes, margin=64)
            self.assertTrue(torch.equal(mg0[4], mg1[4]))

            # Tamper unfrozen_blocks di checkpoint menjadi ["block0", "block2"] -> wajib ValueError saat load
            raw = torch.load(str(ckpt_p), map_location="cpu", weights_only=True)
            raw["unfrozen_blocks"] = ["block0", "block2"]
            bad_ckpt_p = Path(td) / "wf32_bad.pt"
            torch.save(raw, str(bad_ckpt_p))
            with self.assertRaises(ValueError):
                m_v3.load_anime_v3_checkpoint(bad_ckpt_p, device="cpu")

    def test_07_block1_padded_fullframe_internal_scale8_geometry(self) -> None:
        import torch

        # Verifikasi kontrak geometri 1080x1920 -> pad 1152x1920 (PAD_FACTOR_10=128) -> internal block1 scale=8 = 144x240
        pad_factor = m_v3.IFNetAnimeV3._resolve_pad_factor(m_v3.SCALE_10_LIST)
        self.assertEqual(pad_factor, 128)
        in_h, in_w = 1080, 1920
        ph = ((in_h - 1) // pad_factor + 1) * pad_factor
        pw = ((in_w - 1) // pad_factor + 1) * pad_factor
        self.assertEqual((ph, pw), (1152, 1920))
        self.assertEqual((ph // m_v3.SCALE_10_LIST[1], pw // m_v3.SCALE_10_LIST[1]), (144, 240))

        # Verifikasi hook aktual pada block1.conv0 menerima resolusi full-frame / scale_list[1] pada kedua mode ckpt
        torch.manual_seed(505)
        model = m_v3.build_ifnet_anime_v3(
            unfrozen_blocks=("block1", "block2", "block3", "block4"),
            device="cpu",
        ).train()
        x_full = torch.rand(1, 6, 200, 300, dtype=torch.float32)  # pad -> 256x384 -> scale=8 => 32x48
        inner_boxes = [(20, 20, 64, 64)]

        for ckpt_flag in (False, True):
            seen_shapes: List[Tuple[int, ...]] = []
            h = model.backbone.block1.conv0.register_forward_hook(
                lambda _m, inp, _out: seen_shapes.append(tuple(inp[0].shape))
            )
            try:
                _, _, _, aux = model.forward_fullframe_crop(
                    x_full, inner_boxes=inner_boxes, margin=64, block1_grad_ckpt=ckpt_flag
                )
                aux["pred"].mean().backward()
            finally:
                h.remove()
            model.zero_grad(set_to_none=True)
            # Plain: 1x forward; ckpt: 1x forward + 1x recompute saat backward (keduanya 32x48, 28 ch)
            expected_calls = 2 if ckpt_flag else 1
            self.assertEqual(len(seen_shapes), expected_calls)
            for shp in seen_shapes:
                self.assertEqual(shp, (1, 28, 32, 48))


if __name__ == "__main__":
    unittest.main()
