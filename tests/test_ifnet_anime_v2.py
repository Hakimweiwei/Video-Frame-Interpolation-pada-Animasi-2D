#!/usr/bin/env python3
"""Suite uji CPU offline untuk `model/IFNet_AnimeV2.py` (Paket 2A Rev 2 / #306, Workflow #22)."""

from __future__ import annotations

import ast
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class TestIFNetAnimeV2(unittest.TestCase):
    def test_01_no_torch_on_import_and_zero_prod_assert(self):
        # 1. Zero torch import pada impor modul & akses helper/konstanta publik
        code = (
            "import sys; "
            "import model.IFNet_AnimeV2 as m; "
            "_ = (m.SCHEMA_VERSION, m.DEFAULT_ARCH_CONFIG, m.build_eval_infer_fn, m.normalize_arch_config); "
            "print('TORCH_IN_SYS:', 'torch' in sys.modules); "
            "raise SystemExit(0 if 'torch' not in sys.modules else 1)"
        )
        res = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=f"stderr={res.stderr}\nstdout={res.stdout}")
        self.assertIn("TORCH_IN_SYS: False", res.stdout)

        # 2. Nol statement `assert` pada kode produksi
        src = (PROJECT_ROOT / "model" / "IFNet_AnimeV2.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        n_assert = sum(isinstance(n, ast.Assert) for n in ast.walk(tree))
        self.assertEqual(n_assert, 0)

    def test_02_param_budget_60k_to_180k_and_ablation_flags(self):
        import model.IFNet_AnimeV2 as m

        counts = {}
        for use_skip in (True, False):
            for use_geom in (True, False):
                cfg = {"use_fullres_skip": use_skip, "use_flow_geom": use_geom}
                net = m.IFNetAnimeV2(arch_config=cfg)
                n_params = net.count_refiner_parameters()
                counts[(use_skip, use_geom)] = n_params
                self.assertGreaterEqual(n_params, 60_000)
                self.assertLessEqual(n_params, 180_000)
                if use_skip:
                    self.assertIsNotNone(net.refiner.fullres_branch)
                else:
                    self.assertIsNone(net.refiner.fullres_branch)
                expected_in = 45 if use_geom else 41
                self.assertEqual(net.refiner.in_channels, expected_in)

        self.assertGreater(counts[(True, True)], counts[(False, True)])
        self.assertGreater(counts[(True, True)], counts[(True, False)])

    def test_03_step0_bit_parity_against_ifnet_multi_t_and_non_128(self):
        import torch
        import torch.nn.functional as F
        from model.IFNet_HDv3 import IFNet
        from model import warplayer
        import model.IFNet_AnimeV2 as m

        torch.manual_seed(42)
        base = IFNet().eval()
        v2 = m.IFNetAnimeV2(freeze_backbone=True).eval()
        v2.backbone.load_state_dict(base.state_dict(), strict=True)

        warplayer.device = torch.device("cpu")
        warplayer.backwarp_tenGrid.clear()

        # 1. Exact kelipatan 128 pada multi-t (0.25, 0.5, 0.75) & scale=1.0
        x_128 = torch.rand(1, 6, 128, 128)
        for t_val in (0.25, 0.5, 0.75):
            with torch.inference_mode():
                _, _, merged_base = base(x_128, timestep=t_val, scale_list=[16, 8, 4, 2, 1])
                aux = v2(x_128, timestep=t_val, scale_list=[16, 8, 4, 2, 1], return_aux=True)
            self.assertEqual(float(aux["delta_logit"].abs().max()), 0.0)
            diff = float((aux["merged"] - merged_base[4]).abs().max())
            self.assertLessEqual(diff, 1e-6)

        # 2. Dimensi non-128 (96x112): auto-pad internal identik dengan pad replicate manual ke 128x128
        x_non128 = torch.rand(1, 6, 96, 112)
        x_manual_pad = F.pad(x_non128, (0, 16, 0, 32), mode="replicate")
        with torch.inference_mode():
            _, _, merged_base_pad = base(x_manual_pad, timestep=0.33, scale_list=[16, 8, 4, 2, 1])
            _, _, merged_v2_auto = v2(x_non128, timestep=0.33, scale_list=[16, 8, 4, 2, 1])
        self.assertEqual(tuple(merged_v2_auto[4].shape), (1, 3, 96, 112))
        diff_non128 = float((merged_v2_auto[4] - merged_base_pad[4][:, :, :96, :112]).abs().max())
        self.assertLessEqual(diff_non128, 1e-6)

        # 3. scale=0.5 ([32, 16, 8, 4, 2])
        x_256 = torch.rand(1, 6, 256, 256)
        with torch.inference_mode():
            _, _, merged_base_05 = base(x_256, timestep=0.5, scale_list=[32, 16, 8, 4, 2])
            _, _, merged_v2_05 = v2(x_256, timestep=0.5, scale_list=[32, 16, 8, 4, 2])
        self.assertLessEqual(float((merged_v2_05[4] - merged_base_05[4]).abs().max()), 1e-6)

        # 4. bypass_head=True memaksa delta_logit == 0 bahkan saat bobot out_conv non-nol
        with torch.no_grad():
            v2.refiner.out_conv.bias.fill_(2.5)
        v2.bypass_head = True
        with torch.inference_mode():
            aux_bp = v2(x_128, timestep=0.5, return_aux=True)
        self.assertEqual(float(aux_bp["delta_logit"].abs().max()), 0.0)
        self.assertLessEqual(float((aux_bp["merged"] - aux_bp["merged_base"]).abs().max()), 1e-6)

    def test_04_orig_hw_padding_validity_and_both_invalid_fallback(self):
        import torch
        import model.IFNet_AnimeV2 as m

        # 1. Validitas koordinat warp wajib mengacu pada orig_hw=(96, 112), bukan (128, 128)
        flow_2 = torch.zeros(1, 2, 128, 128)
        # Di x=105, y=50: geser +10 px -> tx=115 masih < 128 tetapi >= 112 (zona replicate-pad kanan!) -> HARUS invalid (0.0)
        flow_2[0, 0, 50, 105] = 10.0
        # Di x=50, y=50: geser +5 px -> tx=55 dalam [0, 111] -> HARUS valid (1.0)
        flow_2[0, 0, 50, 50] = 5.0
        valid = m.IFNetAnimeV2._compute_in_bounds_valid(flow_2, orig_hw=(96, 112))
        self.assertEqual(float(valid[0, 0, 50, 105]), 0.0)
        self.assertEqual(float(valid[0, 0, 50, 50]), 1.0)
        # Seluruh zona margin pad kanan (x>=112) & bawah (y>=96) wajib 0.0
        self.assertEqual(float(valid[:, :, :, 112:].max()), 0.0)
        self.assertEqual(float(valid[:, :, 96:, :].max()), 0.0)

        # 2. Clamp delta_logit & fallback both_invalid -> delta_logit == 0.0 pada piksel keluar batas
        net = m.IFNetAnimeV2(arch_config={"delta_clamp": 4.5}).eval()
        with torch.no_grad():
            net.refiner.out_conv.weight.zero_()
            net.refiner.out_conv.bias.fill_(50.0)  # sengaja jauh melampaui clamp 4.5
        x = torch.rand(1, 6, 128, 128)
        with torch.inference_mode():
            aux = net(x, timestep=0.5, orig_hw=(96, 112), return_aux=True)

        # Pada zona margin pad (y>=96 atau x>=112), both_invalid=True -> delta_logit wajib tepat 0.0
        self.assertTrue(bool(aux["both_invalid"][:, :, 96:, :].all()))
        self.assertTrue(bool(aux["both_invalid"][:, :, :, 112:].all()))
        self.assertEqual(float(aux["delta_logit"][:, :, 96:, :].abs().max()), 0.0)
        self.assertEqual(float(aux["delta_logit"][:, :, :, 112:].abs().max()), 0.0)
        # Pada piksel valid, delta_logit terklem ketat ke <= 4.5
        self.assertLessEqual(float(aux["delta_logit"].abs().max()), 4.5 + 1e-6)
        valid_any = ~aux["both_invalid"]
        if bool(valid_any.any()):
            self.assertAlmostEqual(float(aux["delta_logit"][valid_any].max()), 4.5, places=5)

    def test_05_no_raw_timestep_channel_t_invariant_asymmetry_and_grad_isolation(self):
        import torch
        import model.IFNet_AnimeV2 as m

        ref = m.OccMaskRefiner({"use_flow_geom": True})
        h, w = 32, 32
        w0 = torch.rand(1, 3, h, w)
        w1 = torch.rand(1, 3, h, w)
        wf0 = torch.rand(1, 4, h, w)
        wf1 = torch.rand(1, 4, h, w)
        v0 = torch.ones(1, 1, h, w)
        v1 = torch.ones(1, 1, h, w)
        m4 = torch.zeros(1, 1, h, w)
        f4 = torch.zeros(1, 8, h, w)

        # Uji asimetri invarian-t |(1-t)*F0 + t*F1| == 0 pada gerak lurus sempurna untuk t=0.25, 0.5, 0.75
        # Sekaligus memastikan fitur tidak menyertakan kanal skalar t mentah
        vel_x, vel_y = 16.0, -8.0
        feats_by_t = {}
        for t_val in (0.25, 0.5, 0.75):
            flow = torch.zeros(1, 4, h, w)
            flow[:, 0] = -t_val * vel_x
            flow[:, 1] = -t_val * vel_y
            flow[:, 2] = (1.0 - t_val) * vel_x
            flow[:, 3] = (1.0 - t_val) * vel_y
            t_sc = torch.tensor([[[[t_val]]]])
            feats = ref.build_features(w0, w1, wf0, wf1, flow, v0, v1, m4, f4, t_sc)
            feats_by_t[t_val] = feats
            # Kanal asym berada pada indeks 30:32 (setelah 3+3+3+3+4+4+4+2+4 = 30)
            asym = feats[:, 30:32]
            self.assertLessEqual(float(asym.abs().max()), 1e-6)
            # Pastikan tidak ada kanal yang bernilai konstan sama dengan t_val untuk semua t
            const_ch = [
                ch
                for ch in range(feats.shape[1])
                if float((feats[:, ch] - t_val).abs().max()) < 1e-6
            ]
            self.assertEqual(const_ch, [])

        # Uji isolasi gradien: freeze_backbone=True -> hanya refiner yang menerima gradien
        net = m.IFNetAnimeV2(freeze_backbone=True)
        net.train()
        self.assertFalse(net.backbone.training)
        self.assertTrue(net.refiner.training)
        x = torch.rand(1, 6, 128, 128)
        gt = torch.rand(1, 3, 128, 128)
        _, _, merged = net(x, timestep=0.5)
        loss = torch.mean((merged[4] - gt) ** 2)
        loss.backward()

        for p in net.backbone.parameters():
            self.assertFalse(p.requires_grad)
            self.assertIsNone(p.grad)
        ref_grad_norm = sum(
            float(p.grad.abs().sum()) for p in net.refiner.parameters() if p.grad is not None
        )
        self.assertGreater(ref_grad_norm, 0.0)

        # Uji unfreeze_last_block=True -> hanya block4 + refiner trainable
        net.set_backbone_trainable(freeze_backbone=True, unfreeze_last_block=True)
        self.assertTrue(all(p.requires_grad for p in net.backbone.block4.parameters()))
        self.assertTrue(all(not p.requires_grad for p in net.backbone.block0.parameters()))
        self.assertTrue(all(not p.requires_grad for p in net.backbone.encode.parameters()))

    def test_06_checkpoint_roundtrip_weights_only_strict_and_real_backbone_load(self):
        import torch
        import model.IFNet_AnimeV2 as m

        torch.manual_seed(7)
        net = m.IFNetAnimeV2(arch_config={"use_fullres_skip": True, "use_flow_geom": True}).eval()
        with torch.no_grad():
            net.refiner.out_conv.weight.fill_(0.05)
            net.refiner.out_conv.bias.fill_(0.1)

        x = torch.rand(1, 6, 128, 128)
        with torch.inference_mode():
            _, _, merged_orig = net(x, timestep=0.5)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # 1. Full checkpoint round-trip via weights_only=True & strict=True
            full_ckpt = td_p / "anime_v2_full.pt"
            m.save_anime_v2_checkpoint(
                net,
                full_ckpt,
                base_ckpt_sha256="abc123",
                extra_meta={"stage": "stage_a", "epoch": 1},
                save_full_backbone=True,
            )
            loaded_full = m.load_anime_v2_checkpoint(full_ckpt, device="cpu").eval()
            with torch.inference_mode():
                _, _, merged_loaded = loaded_full(x, timestep=0.5)
            self.assertTrue(torch.allclose(merged_orig[4], merged_loaded[4], atol=1e-6))

            # 2. Refiner-only checkpoint + backbone_ckpt_path
            bb_ckpt = td_p / "backbone_only.pt"
            torch.save({"model": {f"module.{k}": v for k, v in net.backbone.state_dict().items()}}, str(bb_ckpt))
            ref_ckpt = td_p / "anime_v2_refiner_only.pt"
            m.save_anime_v2_checkpoint(net, ref_ckpt, save_full_backbone=False)
            with self.assertRaises(ValueError):
                m.load_anime_v2_checkpoint(ref_ckpt, device="cpu")
            loaded_ref = m.load_anime_v2_checkpoint(ref_ckpt, device="cpu", backbone_ckpt_path=bb_ckpt).eval()
            with torch.inference_mode():
                _, _, merged_ref = loaded_ref(x, timestep=0.5)
            self.assertTrue(torch.allclose(merged_orig[4], merged_ref[4], atol=1e-6))

            # 3. Metadata non-primitif (Path) wajib ditolak
            with self.assertRaises(TypeError):
                m.save_anime_v2_checkpoint(net, td_p / "bad_meta.pt", extra_meta={"bad": Path("foo")})

            # 4. Checkpoint korup / IFNet_HDv3 polos / key ekstra wajib ditolak
            with self.assertRaises(ValueError):
                m.load_anime_v2_checkpoint(bb_ckpt, device="cpu")
            raw = torch.load(str(full_ckpt), map_location="cpu", weights_only=True)
            raw["state_dict"]["unexpected_extra_key"] = torch.zeros(1)
            corrupt_ckpt = td_p / "corrupt.pt"
            torch.save(raw, str(corrupt_ckpt))
            with self.assertRaises(RuntimeError):
                m.load_anime_v2_checkpoint(corrupt_ckpt, device="cpu")

        # 5. Uji muat aset nyata `06_CHECKPOINTS/pretrained/flownet.pkl` (CPU read-only)
        pre_p = PROJECT_ROOT / "06_CHECKPOINTS" / "pretrained" / "flownet.pkl"
        if not pre_p.is_file():
            self.skipTest(f"Checkpoint pretrained tidak ditemukan: {pre_p}")
        net_real = m.IFNetAnimeV2(freeze_backbone=True).eval()
        m.load_backbone_weights_strict(net_real.backbone, pre_p)

    def test_07_direct_integration_with_1c_resolve_candidate_eval_factory(self):
        import torch
        import model.IFNet_AnimeV2 as m
        from scripts.rife_overfit_and_eval_harness import resolve_candidate_eval_factory

        torch.manual_seed(11)
        net = m.IFNetAnimeV2(freeze_backbone=True).eval()
        with tempfile.TemporaryDirectory() as td:
            ckpt_p = Path(td) / "candidate_v2.pt"
            m.save_anime_v2_checkpoint(net, ckpt_p, save_full_backbone=True)

            # Resolusi persis lewat 1C `resolve_candidate_eval_factory`
            infer_fn = resolve_candidate_eval_factory(
                "model.IFNet_AnimeV2:build_eval_infer_fn",
                device="cpu",
                ckpt_path=ckpt_p,
            )
            self.assertFalse(getattr(infer_fn, "_is_mock", True))
            self.assertEqual(getattr(infer_fn, "_arch", ""), "ifnet_anime_v2")

            rng = np.random.default_rng(99)
            fa = rng.integers(0, 256, size=(90, 110, 3), dtype=np.uint8)
            fc = rng.integers(0, 256, size=(90, 110, 3), dtype=np.uint8)
            for t_val in (0.25, 0.5, 0.75):
                pred = infer_fn(fa, fc, t_val)
                self.assertEqual(pred.shape, (90, 110, 3))
                self.assertEqual(pred.dtype, np.uint8)

            # Uji juga scale=0.5 via build_eval_infer_fn
            infer_05 = m.build_eval_infer_fn(ckpt_p, device="cpu", scale=0.5)
            pred_05 = infer_05(fa, fc, 0.5)
            self.assertEqual(pred_05.shape, (90, 110, 3))
            self.assertEqual(pred_05.dtype, np.uint8)

    def test_08_smooth_tanh_bound_nonzero_grad_outside_old_clamp(self):
        import torch
        import model.IFNet_AnimeV2 as m

        torch.manual_seed(17)
        net = m.IFNetAnimeV2(arch_config={"delta_clamp": 4.5}, freeze_backbone=True)
        net.train()
        x = torch.rand(1, 6, 128, 128)
        gt = torch.rand(1, 3, 128, 128)

        # Step-0 zero-init tetap menghasilkan delta_logit tepat 0.0
        with torch.inference_mode():
            aux0 = net(x, timestep=0.5, return_aux=True)
        self.assertEqual(float(aux0["delta_logit"].abs().max()), 0.0)

        # Raw logit jauh di luar batas lama ±4.5 (bias=6.0): tanh tetap halus & gradien non-nol
        with torch.no_grad():
            net.refiner.out_conv.weight.zero_()
            net.refiner.out_conv.bias.fill_(6.0)

        aux = net(x, timestep=0.5, return_aux=True)
        expected_val = float(4.5 * torch.tanh(torch.tensor(6.0 / 4.5)))
        valid_any = ~aux["both_invalid"]
        self.assertTrue(bool(valid_any.any()))
        self.assertLess(float(aux["delta_logit"].abs().max()), 4.5)
        self.assertAlmostEqual(float(aux["delta_logit"][valid_any].max()), expected_val, places=5)

        loss = torch.mean((aux["merged"] - gt) ** 2)
        loss.backward()
        self.assertIsNotNone(net.refiner.out_conv.bias.grad)
        bias_grad = float(net.refiner.out_conv.bias.grad.abs().item())
        self.assertTrue(np.isfinite(bias_grad))
        self.assertGreater(bias_grad, 0.0)

    def test_09_fp16_autocast_stage_b_flat_input_zero_nan_grad(self):
        import torch
        import model.IFNet_AnimeV2 as m

        torch.manual_seed(23)
        net = m.IFNetAnimeV2(freeze_backbone=True, unfreeze_last_block=True)
        net.train()
        with torch.no_grad():
            net.refiner.out_conv.weight.fill_(0.02)
            net.refiner.out_conv.bias.fill_(0.05)

        # Input cel datar homogen (zeros) yang sebelumnya memicu underflow 1e-8 -> 0.0 & NaN pada fp16 sqrt
        x_flat = torch.zeros(1, 6, 128, 128, dtype=torch.float32)
        gt = torch.full((1, 3, 128, 128), 0.25, dtype=torch.float32)

        with torch.amp.autocast("cpu", dtype=torch.float16):
            aux = net(x_flat, timestep=0.5, return_aux=True)
            loss = torch.mean((aux["merged"].float() - gt) ** 2)

        self.assertTrue(bool(torch.isfinite(aux["merged"]).all()))
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()

        non_finite = []
        trainable_with_grad = 0
        for name, p in net.named_parameters():
            if not p.requires_grad:
                continue
            if p.grad is not None:
                trainable_with_grad += 1
                if not bool(torch.isfinite(p.grad).all()):
                    non_finite.append(name)
        self.assertEqual(non_finite, [], msg=f"Gradien NaN/Inf ditemukan pada: {non_finite}")
        self.assertGreater(trainable_with_grad, 0)

    def test_10_build_eval_infer_fn_rejects_non_uint8_input(self):
        import torch
        import model.IFNet_AnimeV2 as m

        torch.manual_seed(31)
        net = m.IFNetAnimeV2(freeze_backbone=True).eval()
        with tempfile.TemporaryDirectory() as td:
            ckpt_p = Path(td) / "v2_dtype_guard.pt"
            m.save_anime_v2_checkpoint(net, ckpt_p, save_full_backbone=True)
            infer_fn = m.build_eval_infer_fn(ckpt_p, device="cpu")

            u8_img = np.zeros((64, 64, 3), dtype=np.uint8)
            f32_img = np.full((64, 64, 3), 0.5, dtype=np.float32)
            with self.assertRaises(TypeError):
                infer_fn(f32_img, f32_img, 0.5)
            with self.assertRaises(TypeError):
                infer_fn(u8_img, f32_img, 0.5)
            with self.assertRaises(TypeError):
                infer_fn(f32_img, u8_img, 0.5)

    def test_11_ema_state_dict_stage_roundtrip_and_canonical_warplayer_sync(self):
        import torch
        from model import warplayer
        import model.IFNet_AnimeV2 as m

        torch.manual_seed(37)
        net = m.IFNetAnimeV2(freeze_backbone=True).eval()
        with torch.no_grad():
            net.refiner.out_conv.weight.zero_()
            net.refiner.out_conv.bias.fill_(0.25)

        # Buat ema_state_dict berbeda secara terukur pada out_conv.bias
        ema_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        ema_sd["refiner.out_conv.bias"] = torch.full_like(ema_sd["refiner.out_conv.bias"], -1.5)

        x = torch.rand(1, 6, 128, 128)
        with tempfile.TemporaryDirectory() as td:
            ckpt_p = Path(td) / "v2_with_ema.pt"
            m.save_anime_v2_checkpoint(
                net,
                ckpt_p,
                base_ckpt_sha256="deadbeef",
                save_full_backbone=True,
                ema_state_dict=ema_sd,
                stage="stage_b",
            )
            raw = torch.load(str(ckpt_p), map_location="cpu", weights_only=True)
            self.assertEqual(raw["stage"], "stage_b")
            self.assertIn("ema_state_dict", raw)

            m_ema = m.load_anime_v2_checkpoint(ckpt_p, device="cpu", use_ema=True).eval()
            m_raw = m.load_anime_v2_checkpoint(ckpt_p, device="cpu", use_ema=False).eval()
            self.assertAlmostEqual(float(m_ema.refiner.out_conv.bias.item()), -1.5, places=6)
            self.assertAlmostEqual(float(m_raw.refiner.out_conv.bias.item()), 0.25, places=6)

            with torch.inference_mode():
                aux_ema = m_ema(x, timestep=0.5, return_aux=True)
                aux_raw = m_raw(x, timestep=0.5, return_aux=True)
            self.assertGreater(float((aux_ema["delta_logit"] - aux_raw["delta_logit"]).abs().max()), 1.0)

            # build_eval_infer_fn meneruskan use_ema=True/False
            fn_ema = m.build_eval_infer_fn(ckpt_p, device="cpu", use_ema=True)
            fn_raw = m.build_eval_infer_fn(ckpt_p, device="cpu", use_ema=False)
            self.assertTrue(getattr(fn_ema, "_use_ema", False))
            self.assertFalse(getattr(fn_raw, "_use_ema", True))

        # Uji kanonikalisasi _sync_warplayer_device: cuda (index=None) == cuda:0 tanpa clear cache
        prev_dev = warplayer.device
        try:
            warplayer.device = torch.device("cuda")
            warplayer.backwarp_tenGrid.clear()
            warplayer.backwarp_tenGrid["sentinel"] = torch.zeros(1)
            m._sync_warplayer_device(torch.device("cuda:0"))
            self.assertIn("sentinel", warplayer.backwarp_tenGrid)
            # Berpindah ke cpu wajib membersihkan cache
            m._sync_warplayer_device(torch.device("cpu"))
            self.assertEqual(len(warplayer.backwarp_tenGrid), 0)
            self.assertEqual(warplayer.device, torch.device("cpu"))
        finally:
            warplayer.device = prev_dev
            warplayer.backwarp_tenGrid.clear()


if __name__ == "__main__":
    unittest.main()
