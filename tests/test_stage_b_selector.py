"""
tests/test_stage_b_selector.py — Unit test CPU-only untuk Paket 27B/28B/29B (WF #29 Rev 4).
Memverifikasi seluruh kontrak Bagian 2 CONTRACT_WF27_R2.md & amandemen CONTRACT_WF29_R4.md:
  - torch_on_import == False & 0 AST assert produksi + konstanta diimpor (0.35 / 0.20 / 0.001).
  - Tes negatif anti-bocor GT pada build_zero_gt_selector_features (top-level & nested).
  - Arsitektur Arm 2 (`NoNorm + res_scale=0.1` + Kaiming): parameter tepat 242_581 (< 500_000),
    0 key `gn*`/`norm*`, penolakan `strict=True` terhadap state_dict WF #27 & WF #28.
  - `L_gate_aux` BCE-with-logits FP32 (C3 & C5), nonaktif saat warm-up, arah gradien tepat
    (sel_valid naik, clean turun, damaged_other nol), empty-mask safe, fail-closed `gate_logit`.
  - Stabilitas numerik & AMP pada NoNorm + res_scale=0.1, dan invariansi crop-vs-full margin 96 px.
  - set_gate_trainable(False), M_clean anti-bug ~uint8, empty-batch guard L_selector.
  - run_overfit_16_crops_sanity (default lr=3e-4 & warmup=60 non-mock, gate_selective_ok ketat
    `g_sel>=0.10 & >=3*g_clean`, max_abs_conv_act, payload metadata lengkap save_state_path).
"""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.precheck_v3.metrics_g1_v3 import DAMAGED_LPIPS_THRESH, RECOVERED_REL_DROP
from scripts.precheck_v4.oracle_and_stats import CLEAN_LPIPS_MAX
from scripts.stage_b_mhss import selector_and_loss as S


def _make_valid_inputs(h: int = 80, w: int = 80, seed: int = 0) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.2, 0.8, size=(h, w, 3)).astype(np.float32)
    img_a = np.clip(base + rng.normal(0.0, 0.05, size=(h, w, 3)), 0.0, 1.0).astype(np.float32)
    img_c = np.clip(base + rng.normal(0.0, 0.05, size=(h, w, 3)), 0.0, 1.0).astype(np.float32)
    w0_s10 = np.clip(base + rng.normal(0.0, 0.03, size=(h, w, 3)), 0.0, 1.0).astype(np.float32)
    w1_s10 = np.clip(base + rng.normal(0.0, 0.03, size=(h, w, 3)), 0.0, 1.0).astype(np.float32)
    w0_c4b = np.clip(base + rng.normal(0.0, 0.03, size=(h, w, 3)), 0.0, 1.0).astype(np.float32)
    w1_c4b = np.clip(base + rng.normal(0.0, 0.03, size=(h, w, 3)), 0.0, 1.0).astype(np.float32)
    w0_flip = np.clip(base + rng.normal(0.0, 0.03, size=(h, w, 3)), 0.0, 1.0).astype(np.float32)
    w1_flip = np.clip(base + rng.normal(0.0, 0.03, size=(h, w, 3)), 0.0, 1.0).astype(np.float32)
    mask_s10 = np.full((h, w), 0.5, dtype=np.float32)
    mask_c4b = np.full((h, w), 0.5, dtype=np.float32)
    mask_flip = np.full((h, w), 0.5, dtype=np.float32)
    flow_s10 = rng.normal(0.0, 4.0, size=(4, h, w)).astype(np.float32)
    flow_c4b = rng.normal(0.0, 6.0, size=(4, h, w)).astype(np.float32)
    flow_flip = rng.normal(0.0, 4.0, size=(4, h, w)).astype(np.float32)
    return {
        "img_a": img_a,
        "img_c": img_c,
        "base_s10": base,
        "w0_s10": w0_s10,
        "w1_s10": w1_s10,
        "w0_c4b": w0_c4b,
        "w1_c4b": w1_c4b,
        "w0_flip": w0_flip,
        "w1_flip": w1_flip,
        "mask_s10": mask_s10,
        "mask_c4b": mask_c4b,
        "mask_flip": mask_flip,
        "flow_s10": flow_s10,
        "flow_c4b": flow_c4b,
        "flow_flip": flow_flip,
    }


def _make_synthetic_overfit_item(h: int = 80, w: int = 80, seed: int = 0) -> Dict[str, Any]:
    """
    Buat item cache sintetis terstruktur (multi-sumber agar tidak degenerasi 1-kelas saat warm-up p):
      - Separuh kiri (x < w//2): area BERSIH (`base_s10 == gt`, `damaged_mask_u8 == 0`,
        kandidat non-base sengaja buruk agar head wajib menjaga `g` kecil di area bersih).
      - Kuadran kanan-atas (y < h//2, x >= w//2): area RUSAK, dipulihkan tepat oleh `w0_c4b == gt`
        dengan sinyal gerak 0-GT `flow_c4b = +24.0`.
      - Kuadran kanan-bawah (y >= h//2, x >= w//2): area RUSAK, dipulihkan tepat oleh `w1_c4b == gt`
        dengan sinyal gerak 0-GT `flow_c4b = -24.0`.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, h), np.linspace(0.0, 1.0, w), indexing="ij")
    gt = np.stack(
        [
            0.25 + 0.45 * yy,
            0.30 + 0.40 * xx,
            0.35 + 0.25 * np.sin(6.0 * yy),
        ],
        axis=-1,
    ).astype(np.float32)
    gt = np.clip(gt + rng.normal(0.0, 0.01, size=gt.shape).astype(np.float32), 0.05, 0.95)

    half_y = h // 2
    half_x = w // 2
    base = gt.copy()
    base[:, half_x:, :] = np.clip(1.0 - gt[:, half_x:, :], 0.0, 1.0)

    # Kandidat w0_c4b tepat sama dengan GT di kuadran kanan-atas, bergeser di area lain
    w0_c4b = np.clip(gt + 0.25, 0.0, 1.0)
    w0_c4b[:half_y, half_x:, :] = gt[:half_y, half_x:, :].copy()

    # Kandidat w1_c4b tepat sama dengan GT di kuadran kanan-bawah, bergeser di area lain
    w1_c4b = np.clip(gt - 0.25, 0.0, 1.0)
    w1_c4b[half_y:, half_x:, :] = gt[half_y:, half_x:, :].copy()

    w0_s10 = np.clip(base + 0.12, 0.0, 1.0)
    w1_s10 = np.clip(base - 0.12, 0.0, 1.0)
    w0_flip = w0_s10.copy()
    w1_flip = w1_s10.copy()

    flow_s10 = np.zeros((4, h, w), dtype=np.float32)
    flow_c4b = np.zeros((4, h, w), dtype=np.float32)
    flow_c4b[:, :half_y, half_x:] = 24.0   # sinyal gerak 0-GT kuadran kanan-atas -> w0_c4b
    flow_c4b[:, half_y:, half_x:] = -24.0  # sinyal gerak 0-GT kuadran kanan-bawah -> w1_c4b
    flow_flip = np.zeros((4, h, w), dtype=np.float32)

    inputs = {
        "img_a": np.clip(gt - 0.03, 0.0, 1.0).astype(np.float32),
        "img_c": np.clip(gt + 0.03, 0.0, 1.0).astype(np.float32),
        "base_s10": base,
        "w0_s10": w0_s10,
        "w1_s10": w1_s10,
        "w0_c4b": w0_c4b,
        "w1_c4b": w1_c4b,
        "w0_flip": w0_flip,
        "w1_flip": w1_flip,
        "mask_s10": np.full((h, w), 0.5, dtype=np.float32),
        "mask_c4b": np.full((h, w), 0.5, dtype=np.float32),
        "mask_flip": np.full((h, w), 0.5, dtype=np.float32),
        "flow_s10": flow_s10,
        "flow_c4b": flow_c4b,
        "flow_flip": flow_flip,
    }

    lp_base = np.full((h, w), 0.02, dtype=np.float32)
    lp_base[:, half_x:] = 0.65  # >= 0.35 (rusak)
    lp_w0_s10 = np.full((h, w), 0.25, dtype=np.float32)
    lp_w0_s10[:, half_x:] = 0.60
    lp_w1_s10 = np.full((h, w), 0.25, dtype=np.float32)
    lp_w1_s10[:, half_x:] = 0.62
    lp_w0_c4b = np.full((h, w), 0.30, dtype=np.float32)
    lp_w0_c4b[:half_y, half_x:] = 0.02  # jauh lebih baik dari 0.80 * 0.65 di kanan-atas
    lp_w0_c4b[half_y:, half_x:] = 0.40
    lp_w1_c4b = np.full((h, w), 0.30, dtype=np.float32)
    lp_w1_c4b[:half_y, half_x:] = 0.40
    lp_w1_c4b[half_y:, half_x:] = 0.02  # jauh lebih baik dari 0.80 * 0.65 di kanan-bawah
    lp_w0_flip = lp_w0_s10.copy()
    lp_w1_flip = lp_w1_s10.copy()

    damaged_u8 = (lp_base >= DAMAGED_LPIPS_THRESH).astype(np.uint8)
    min_c3 = np.minimum.reduce([lp_w0_s10, lp_w1_s10, lp_w0_c4b, lp_w1_c4b])
    sel_c3_u8 = ((lp_base >= DAMAGED_LPIPS_THRESH) & (min_c3 <= (1.0 - RECOVERED_REL_DROP) * lp_base)).astype(np.uint8)
    min_c5 = np.minimum.reduce([lp_w0_s10, lp_w1_s10, lp_w0_flip, lp_w1_flip])
    sel_c5_u8 = ((lp_base >= DAMAGED_LPIPS_THRESH) & (min_c5 <= (1.0 - RECOVERED_REL_DROP) * lp_base)).astype(np.uint8)

    supervision = {
        "gt": gt,
        "lpips_base": lp_base,
        "lpips_w0_s10": lp_w0_s10,
        "lpips_w1_s10": lp_w1_s10,
        "lpips_w0_c4b": lp_w0_c4b,
        "lpips_w1_c4b": lp_w1_c4b,
        "lpips_w0_flip": lp_w0_flip,
        "lpips_w1_flip": lp_w1_flip,
        "damaged_mask_u8": damaged_u8,
        "selector_valid_c3_u8": sel_c3_u8,
        "selector_valid_c5_u8": sel_c5_u8,
    }
    return {"inputs": inputs, "supervision": supervision}


class TestStageBSelectorAndLoss(unittest.TestCase):
    def test_01_static_invariants_lazy_torch_zero_assert_and_imported_constants(self) -> None:
        mod_path = PROJECT_ROOT / "scripts" / "stage_b_mhss" / "selector_and_loss.py"
        src = mod_path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        asserts = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        self.assertEqual(len(asserts), 0, f"Ditemukan assert produksi pada {mod_path}")

        cmd = [
            sys.executable,
            "-B",
            "-c",
            (
                "import sys; "
                f"sys.path.insert(0, {str(PROJECT_ROOT)!r}); "
                "import scripts.stage_b_mhss.selector_and_loss as s; "
                "print('TORCH_LOADED=' + str('torch' in sys.modules)); "
                "print('DIGEST=' + s.PLAN_DIGEST_LOCKED); "
                "print('ARCH=' + s.SELECTOR_ARCH_VERSION); "
                "print('NORM=' + s.SELECTOR_NORM_TYPE); "
                "print('RES_SCALE=' + str(s.RES_BLOCK_SCALE)); "
                "print('HAS_NORM_EPS=' + str(hasattr(s, 'SELECTOR_NORM_EPS'))); "
                "print('IN_CH=' + str(s.SELECTOR_IN_CHANNELS))"
            ),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        self.assertIn("TORCH_LOADED=False", res.stdout)
        self.assertIn("DIGEST=afa6d523b0bfabdf969a88cba2745f96d398f1a850b4a873e2b9720db67645f2", res.stdout)
        self.assertIn("ARCH=mhss_v4_nonorm_rs01", res.stdout)
        self.assertIn("NORM=none_res_scale_0p1", res.stdout)
        self.assertIn("RES_SCALE=0.1", res.stdout)
        self.assertIn("HAS_NORM_EPS=False", res.stdout)
        self.assertIn("IN_CH=55", res.stdout)

        # Konstanta diimpor langsung tanpa hardcode ulang + konstanta WF #29 Rev 4
        self.assertEqual(S.SELECTOR_ARCH_VERSION, "mhss_v4_nonorm_rs01")
        self.assertEqual(S.SELECTOR_NORM_TYPE, "none_res_scale_0p1")
        self.assertAlmostEqual(S.RES_BLOCK_SCALE, 0.1, places=12)
        self.assertAlmostEqual(S.AUX_GATE_BCE_W_POS, 0.05, places=12)
        self.assertAlmostEqual(S.AUX_GATE_BCE_W_NEG, 0.05, places=12)
        self.assertAlmostEqual(S.OVERFIT_16_LR, 3e-4, places=12)
        self.assertEqual(S.OVERFIT_16_WARMUP_STEPS, 60)
        self.assertAlmostEqual(S.GATE_SELECTIVE_MIN_G_SEL, 0.10, places=12)
        self.assertAlmostEqual(S.GATE_SELECTIVE_MIN_RATIO, 3.0, places=12)
        self.assertFalse(hasattr(S, "SELECTOR_NORM_EPS"))
        self.assertEqual(S.DAMAGED_LPIPS_THRESH, DAMAGED_LPIPS_THRESH)
        self.assertAlmostEqual(S.DAMAGED_LPIPS_THRESH, 0.35)
        self.assertEqual(S.RECOVERED_REL_DROP, RECOVERED_REL_DROP)
        self.assertAlmostEqual(S.RECOVERED_REL_DROP, 0.20)
        self.assertEqual(S.CLEAN_LPIPS_MAX, CLEAN_LPIPS_MAX)
        self.assertAlmostEqual(S.CLEAN_LPIPS_MAX, 0.001)
        self.assertEqual(S.MAX_SELECTOR_PARAMS, 500_000)
        self.assertAlmostEqual(S.SELECTOR_TEMP_T, 0.05)
        self.assertAlmostEqual(S.LAMBDA_SPARSE_CLEAN, 0.01)
        self.assertEqual(S.DEFAULT_LOSS_MARGIN_PX, 32)
        self.assertEqual(S.DEFAULT_LAMBDA_CLEAN_GRID, (1.0, 3.0))
        self.assertEqual(S.DEFAULT_TAU_GRID, (0.0, 0.02, 0.05, 0.10))
        self.assertEqual(S.WARMUP_EPOCHS, 1)
        self.assertEqual(S.MAIN_EPOCHS, 5)
        self.assertAlmostEqual(S.BIAS_G_PRIMARY, -3.0)
        self.assertAlmostEqual(S.BIAS_G_FALLBACK, -4.0)
        self.assertAlmostEqual(S.STEP0_CLEAN_FALLBACK_THRESH, 0.0005)
        self.assertEqual(S.SELECTOR_IN_CHANNELS, 55)

    def test_02_negative_gt_leakage_isolation_and_zero_gt_features_shape(self) -> None:
        base_inputs = _make_valid_inputs(64, 80, seed=1)

        # Tes negatif anti-bocor GT pada level atas maupun nested mapping
        leak_keys = [
            "gt",
            "lpips_base",
            "lpips_w0_c4b",
            "damaged_mask_u8",
            "selector_valid_c3_u8",
            "supervision",
            "clean_mask",
            "target",
            "custom_lpips_extra",
        ]
        for lk in leak_keys:
            bad = dict(base_inputs)
            bad[lk] = np.zeros((64, 80), dtype=np.float32)
            with self.assertRaises(ValueError, msg=f"Gagal menolak kunci bocor {lk!r}"):
                S.build_zero_gt_selector_features(bad, pool_name="C3")

        nested_bad = dict(base_inputs)
        nested_bad["aux_meta"] = {"inner": {"gt": np.zeros((2, 2), dtype=np.float32)}}
        with self.assertRaises(ValueError):
            S.build_zero_gt_selector_features(nested_bad, pool_name="C3")

        # Valid C3 dan C5 menghasilkan 55 kanal float32
        feats_c3, base_t, src_c3 = S.build_zero_gt_selector_features(base_inputs, pool_name="C3")
        feats_c5, _, src_c5 = S.build_zero_gt_selector_features(base_inputs, pool_name="C5")
        self.assertEqual(tuple(feats_c3.shape), (1, 55, 64, 80))
        self.assertEqual(tuple(feats_c5.shape), (1, 55, 64, 80))
        self.assertEqual(tuple(base_t.shape), (1, 3, 64, 80))
        self.assertEqual(tuple(src_c3.shape), (1, 4, 3, 64, 80))
        self.assertEqual(tuple(src_c5.shape), (1, 4, 3, 64, 80))
        self.assertTrue(bool(feats_c3.isfinite().all().item()))
        # Sumber kandidat ke-2 (w0_b) berbeda antara C3 dan C5
        self.assertFalse(bool((src_c3[:, 2] == src_c5[:, 2]).all().item()))

        # Cek peta validitas warp in-bounds (kanal 47..50)
        oob_inputs = dict(base_inputs)
        oob_inputs["flow_s10"] = np.full((4, 64, 80), 9999.0, dtype=np.float32)
        oob_inputs["flow_c4b"] = np.zeros((4, 64, 80), dtype=np.float32)
        feats_oob, _, _ = S.build_zero_gt_selector_features(oob_inputs, pool_name="C3")
        # 21 RGB + 2 mask + 12 diff + 12 flow_log = 47 -> kanal 47,48 = valid_s10 (0), kanal 49,50 = valid_c4b (1)
        self.assertAlmostEqual(float(feats_oob[:, 47:49].sum().item()), 0.0, places=6)
        self.assertAlmostEqual(float(feats_oob[:, 49:51].mean().item()), 1.0, places=6)

        with self.assertRaises(ValueError):
            S.build_zero_gt_selector_features(base_inputs, pool_name="C2")

    def test_03_selector_param_budget_init_zero_input_and_deadzone_guard(self) -> None:
        import torch

        model = S.build_mhss_selector(bias_g=S.BIAS_G_PRIMARY)
        n_params = S.count_selector_parameters(model)
        self.assertLess(n_params, S.MAX_SELECTOR_PARAMS)
        self.assertGreater(n_params, 50_000)

        # Inisialisasi output layer tepat nol & bias gate == -3.0
        self.assertEqual(float(model.source_head.weight.abs().max().item()), 0.0)
        self.assertEqual(float(model.source_head.bias.abs().max().item()), 0.0)
        self.assertEqual(float(model.gate_head.weight.abs().max().item()), 0.0)
        self.assertAlmostEqual(float(model.gate_head.bias.item()), -3.0, places=6)

        # Uji bentuk tak habis dibagi 2 (67x91) & zero-input sanity dekat base_s10
        h, w = 67, 91
        zero_feat = torch.zeros((2, S.SELECTOR_IN_CHANNELS, h, w), dtype=torch.float32)
        base = torch.full((2, 3, h, w), 0.45, dtype=torch.float32)
        sources_same = base.unsqueeze(1).repeat(1, 4, 1, 1, 1)

        model.eval()
        out0 = model(zero_feat, base, sources_same, tau=0.0)
        expected_g = 1.0 / (1.0 + math.exp(3.0))
        self.assertAlmostEqual(float(out0["g_raw"].mean().item()), expected_g, places=5)
        self.assertAlmostEqual(float((out0["p"] - 0.25).abs().max().item()), 0.0, places=6)
        self.assertAlmostEqual(float((out0["pred"] - base).abs().max().item()), 0.0, places=6)

        # Dead-zone tau > 0 WAJIB ditolak saat model.training == True
        model.train()
        with self.assertRaises(ValueError):
            model(zero_feat, base, sources_same, tau=0.02)
        # tau == 0.0 saat train diperbolehkan
        out_tr = model(zero_feat, base, sources_same, tau=0.0)
        self.assertEqual(tuple(out_tr["pred"].shape), (2, 3, h, w))

        # Dead-zone halus saat eval: g_raw (~0.018 dengan bias=-4) < tau=0.05 -> g_eff == 0 tepat!
        model_fb = S.build_mhss_selector(bias_g=S.BIAS_G_FALLBACK)
        model_fb.eval()
        sources_diff = torch.ones((2, 4, 3, h, w), dtype=torch.float32)
        out_dz = model_fb(zero_feat, base, sources_diff, tau=0.05)
        self.assertEqual(float(out_dz["g_eff"].abs().max().item()), 0.0)
        self.assertEqual(float((out_dz["pred"] - base).abs().max().item()), 0.0)

        # Saat g_raw = 0.5 (bias=0) dan tau = 0.10 -> g_eff = (0.5 - 0.1)/0.9
        model_half = S.build_mhss_selector(bias_g=0.0)
        model_half.eval()
        out_dz2 = model_half(zero_feat, base, sources_diff, tau=0.10)
        self.assertAlmostEqual(float(out_dz2["g_eff"].mean().item()), (0.5 - 0.10) / 0.90, places=5)

    def test_04_set_gate_trainable_freezes_only_gate_head(self) -> None:
        item = _make_synthetic_overfit_item(80, 80, seed=3)
        feats, base, srcs = S.build_zero_gt_selector_features(item["inputs"], pool_name="C3")
        lpips_fn = S.build_differentiable_lpips_spatial_fn("cpu", dry_run_mock=True)
        model = S.build_mhss_selector(bias_g=S.BIAS_G_PRIMARY)

        # Warm-up: bekukan gate_head saja
        model.train()
        model.set_gate_trainable(False)
        for p in model.gate_head.parameters():
            self.assertFalse(p.requires_grad)
        for p in model.source_head.parameters():
            self.assertTrue(p.requires_grad)

        out = model(feats, base, srcs, tau=0.0)
        ld = S.compute_stage_b_losses(
            out,
            base,
            item["supervision"],
            pool_name="C3",
            lpips_spatial_tensor_fn=lpips_fn,
            warmup_p_only=True,
            margin_px=16,
        )
        self.assertGreater(ld["n_selector_supervised_px"], 0)
        ld["total_loss"].backward()

        for p in model.gate_head.parameters():
            self.assertIsNone(p.grad)
        self.assertIsNotNone(model.source_head.weight.grad)
        self.assertIsNotNone(model.source_head.bias.grad)
        self.assertTrue(bool(model.source_head.bias.grad.isfinite().all().item()))
        self.assertGreater(float(model.source_head.bias.grad.abs().sum().item()), 0.0)

        # Utama: buka kembali gate_head -> mendapat gradien finite
        model.zero_grad(set_to_none=True)
        model.set_gate_trainable(True)
        for p in model.gate_head.parameters():
            self.assertTrue(p.requires_grad)
        out2 = model(feats, base, srcs, tau=0.0)
        ld2 = S.compute_stage_b_losses(
            out2,
            base,
            item["supervision"],
            pool_name="C3",
            lpips_spatial_tensor_fn=lpips_fn,
            warmup_p_only=False,
            margin_px=16,
        )
        ld2["total_loss"].backward()
        self.assertIsNotNone(model.gate_head.bias.grad)
        self.assertTrue(bool(model.gate_head.bias.grad.isfinite().all().item()))

    def test_05_m_clean_anti_uint8_invert_bug_and_loss_components(self) -> None:
        import torch

        h, w = 80, 80
        m = 16
        ch, cw = h - 2 * m, w - 2 * m
        lpips_fn = S.build_differentiable_lpips_spatial_fn("cpu", dry_run_mock=True)

        base = torch.full((1, 3, h, w), 0.50, dtype=torch.float32)
        gt = base.clone()
        source_logits = torch.zeros((1, 4, h, w), dtype=torch.float32, requires_grad=True)
        g_raw = torch.full((1, 1, h, w), 0.10, dtype=torch.float32, requires_grad=True)
        gate_logit = torch.full((1, 1, h, w), -2.20, dtype=torch.float32, requires_grad=True)

        def _make_sup(dmg_u8: np.ndarray) -> Dict[str, Any]:
            z = np.zeros((h, w), dtype=np.float32)
            return {
                "gt": gt[0].permute(1, 2, 0).numpy(),
                "lpips_base": z,
                "lpips_w0_s10": z,
                "lpips_w1_s10": z,
                "lpips_w0_c4b": z,
                "lpips_w1_c4b": z,
                "damaged_mask_u8": dmg_u8.astype(np.uint8),
                "selector_valid_c3_u8": np.zeros((h, w), dtype=np.uint8),
            }

        # (a) Semua piksel damaged_mask_u8 == 1 (TIDAK ada piksel bersih!) + pred bergeser 0.4 dari base.
        #     Jika ada bug ~uint8 (~1 == 254 != 0), clean_bool akan bernilai True dan loss_clean > 0!
        pred_shifted = torch.full((1, 3, h, w), 0.90, dtype=torch.float32, requires_grad=True)
        ld_all_dmg = S.compute_stage_b_losses(
            {"pred": pred_shifted, "source_logits": source_logits, "g_raw": g_raw, "gate_logit": gate_logit},
            base,
            _make_sup(np.ones((h, w), dtype=np.uint8)),
            pool_name="C3",
            lpips_spatial_tensor_fn=lpips_fn,
            margin_px=m,
        )
        self.assertEqual(ld_all_dmg["n_clean_px"], 0)
        self.assertEqual(float(ld_all_dmg["loss_clean"].item()), 0.0)
        self.assertEqual(float(ld_all_dmg["loss_sparse"].item()), 0.0)

        # (b) Separuh kiri clean (0), separuh kanan rusak (1):
        #     geser HANYA sisi rusak -> loss_clean == 0.0; geser HANYA sisi bersih -> loss_clean > 0.0
        half_mask = np.zeros((h, w), dtype=np.uint8)
        half_mask[:, w // 2 :] = 1

        pred_shift_dmg_only = base.clone()
        pred_shift_dmg_only[:, :, :, w // 2 :] = 0.85
        # Catatan: proxy LPIPS memiliki avg_pool2d 5x5 yang sedikit merembes di batas x=w//2;
        # jadi pakai lpips_spatial_tensor_fn nol untuk mengisolasi uji mask RGB & LPIPS tepat per piksel
        ld_dmg_shift = S.compute_stage_b_losses(
            {"pred": pred_shift_dmg_only, "source_logits": source_logits, "g_raw": g_raw, "gate_logit": gate_logit},
            base,
            _make_sup(half_mask),
            pool_name="C3",
            lpips_spatial_tensor_fn=lambda p, g: (p - g).abs().mean(dim=1, keepdim=True),
            margin_px=m,
        )
        self.assertEqual(ld_dmg_shift["n_clean_px"], ch * (cw // 2))
        self.assertEqual(float(ld_dmg_shift["loss_clean"].item()), 0.0)

        pred_shift_clean_only = base.clone()
        pred_shift_clean_only[:, :, :, : w // 2] = 0.70  # shift 0.20 di area bersih
        ld_clean_shift = S.compute_stage_b_losses(
            {"pred": pred_shift_clean_only, "source_logits": source_logits, "g_raw": g_raw, "gate_logit": gate_logit},
            base,
            _make_sup(half_mask),
            pool_name="C3",
            lpips_spatial_tensor_fn=lambda p, g: (p - g).abs().mean(dim=1, keepdim=True),
            margin_px=m,
        )
        # loss_clean = relu(0.20 - 0.0) + 0.5 * 0.20 = 0.30 persis (bukan meledak 255x!)
        self.assertAlmostEqual(float(ld_clean_shift["loss_clean"].item()), 0.30, places=5)

        # (c) Fail-closed NaN pada pred -> ValueError
        pred_nan = base.clone()
        pred_nan[0, 0, h // 2, w // 2] = float("nan")
        with self.assertRaises(ValueError):
            S.compute_stage_b_losses(
                {"pred": pred_nan, "source_logits": source_logits, "g_raw": g_raw, "gate_logit": gate_logit},
                base,
                _make_sup(half_mask),
                pool_name="C3",
                lpips_spatial_tensor_fn=lpips_fn,
                margin_px=m,
            )

    def test_06_empty_batch_guard_l_selector_autograd_safe(self) -> None:
        item = _make_synthetic_overfit_item(80, 80, seed=5)
        item["supervision"]["selector_valid_c3_u8"] = np.zeros((80, 80), dtype=np.uint8)
        feats, base, srcs = S.build_zero_gt_selector_features(item["inputs"], pool_name="C3")
        lpips_fn = S.build_differentiable_lpips_spatial_fn("cpu", dry_run_mock=True)

        for warmup_flag in (True, False):
            model = S.build_mhss_selector(bias_g=S.BIAS_G_PRIMARY)
            model.train()
            model.set_gate_trainable(not warmup_flag)
            out = model(feats, base, srcs, tau=0.0)
            ld = S.compute_stage_b_losses(
                out,
                base,
                item["supervision"],
                pool_name="C3",
                lpips_spatial_tensor_fn=lpips_fn,
                warmup_p_only=warmup_flag,
                margin_px=16,
            )
            self.assertEqual(ld["n_selector_supervised_px"], 0)
            self.assertEqual(float(ld["loss_selector"].item()), 0.0)
            self.assertTrue(bool(ld["loss_selector"].requires_grad))
            # .backward() wajib berjalan sukses tanpa RuntimeError maupun NaN!
            ld["total_loss"].backward()
            for p in model.parameters():
                if p.grad is not None:
                    self.assertTrue(bool(p.grad.isfinite().all().item()))

    def test_07_overfit_16_crops_sanity_mock_passes(self) -> None:
        items: List[Dict[str, Any]] = [_make_synthetic_overfit_item(80, 80, seed=10 + i) for i in range(4)]
        res = S.run_overfit_16_crops_sanity(
            items,
            pool_name="C3",
            device="cpu",
            dry_run_mock=True,
            bias_g=S.BIAS_G_PRIMARY,
            lambda_clean=2.0,
            margin_px=16,
            n_warmup_steps=10,
            n_main_steps=35,
            lr=3e-3,
            seed=42,
            microbatch_size=2,
        )
        self.assertTrue(res["passed"], f"Overfit sanity gagal: {res}")
        self.assertEqual(res["n_crops"], 4)
        self.assertLess(res["param_count"], S.MAX_SELECTOR_PARAMS)
        self.assertGreater(res["total_warmup_supervised_px"], 0)
        self.assertLess(res["main_loss_end"], res["main_loss_start"])
        self.assertLess(res["final_lpips_all"], res["base_lpips_all"])
        self.assertLessEqual(res["final_delta_clean"], 0.005)

    def test_08_b1_same_context_full_crop_lpips_zero_clean_loss_when_pred_equals_base(self) -> None:
        import torch

        h, w = 96, 96
        m = 16
        seen_shapes: List[tuple] = []

        # LPIPS tiruan yang sensitif terhadap konteks penuh (termasuk margin 16 px)
        lpips_proxy = S.build_differentiable_lpips_spatial_fn("cpu", dry_run_mock=True)

        def _tracking_lpips(p: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
            seen_shapes.append(tuple(int(d) for d in p.shape))
            return lpips_proxy(p, g)

        rng = np.random.default_rng(77)
        gt_np = rng.uniform(0.1, 0.9, size=(h, w, 3)).astype(np.float32)
        base_np = np.clip(gt_np + rng.normal(0.0, 0.08, size=(h, w, 3)).astype(np.float32), 0.0, 1.0)
        base_t = torch.as_tensor(base_np, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
        pred_eq = base_t.clone().detach().requires_grad_(True)
        source_logits = torch.zeros((1, 4, h, w), dtype=torch.float32, requires_grad=True)
        g_raw = torch.full((1, 1, h, w), 0.05, dtype=torch.float32, requires_grad=True)
        gate_logit = torch.full((1, 1, h, w), -2.94, dtype=torch.float32, requires_grad=True)

        # Sengaja geser lpips_base cache (-0.05 dan +0.05) untuk mensimulasikan bias konteks 1080p vs crop
        for cache_shift in (-0.05, 0.05):
            seen_shapes.clear()
            sup = {
                "gt": gt_np,
                "lpips_base": np.full((h, w), 0.10 + cache_shift, dtype=np.float32),
                "lpips_w0_s10": np.full((h, w), 0.12, dtype=np.float32),
                "lpips_w1_s10": np.full((h, w), 0.12, dtype=np.float32),
                "lpips_w0_c4b": np.full((h, w), 0.12, dtype=np.float32),
                "lpips_w1_c4b": np.full((h, w), 0.12, dtype=np.float32),
                "damaged_mask_u8": np.zeros((h, w), dtype=np.uint8),
                "selector_valid_c3_u8": np.zeros((h, w), dtype=np.uint8),
            }
            ld = S.compute_stage_b_losses(
                {"pred": pred_eq, "source_logits": source_logits, "g_raw": g_raw, "gate_logit": gate_logit},
                base_t,
                sup,
                pool_name="C3",
                lpips_spatial_tensor_fn=_tracking_lpips,
                margin_px=m,
            )
            # Wajib memanggil LPIPS pada crop utuh (1, 3, 96, 96) untuk pred & base (konteks identik!)
            self.assertEqual(seen_shapes, [(1, 3, h, w), (1, 3, h, w)])
            # Saat pred == base_s10, loss_clean wajib tepat 0.0 (< 1e-7) meski lpips_base cache digeser
            self.assertLess(float(ld["loss_clean"].item()), 1e-7)

        # Sebaliknya, bila pred merusak area bersih di pusat -> loss_clean > 0 dan gradien mengalir ke pred
        pred_worse = base_t.clone().detach()
        pred_worse[:, :, m : h - m, m : w - m] = (1.0 - pred_worse[:, :, m : h - m, m : w - m]).clamp(0.0, 1.0)
        pred_worse.requires_grad_(True)
        ld_worse = S.compute_stage_b_losses(
            {"pred": pred_worse, "source_logits": source_logits, "g_raw": g_raw, "gate_logit": gate_logit},
            base_t,
            sup,
            pool_name="C3",
            lpips_spatial_tensor_fn=_tracking_lpips,
            margin_px=m,
        )
        self.assertGreater(float(ld_worse["loss_clean"].item()), 0.05)
        ld_worse["loss_clean"].backward()
        self.assertIsNotNone(pred_worse.grad)
        self.assertGreater(float(pred_worse.grad.abs().sum().item()), 0.0)

    def test_09_crop_vs_full_frame_warp_validity_parity_and_bounds_guard(self) -> None:
        import torch

        full_h, full_w = 128, 160
        cs = 64
        y0, x0 = 24, 32
        full_in = _make_valid_inputs(full_h, full_w, seed=99)
        # Pasang flow besar dx=+40 (sah di frame penuh 160, tapi akan tampak OOB di crop 64 jika tanpa origin!)
        flow_big = np.zeros((4, full_h, full_w), dtype=np.float32)
        flow_big[0, :, :] = 40.0
        flow_big[1, :, :] = -12.0
        flow_big[2, :, :] = -35.0
        flow_big[3, :, :] = 20.0
        full_in["flow_s10"] = flow_big
        full_in["flow_c4b"] = flow_big * 1.1

        feats_full, _, _ = S.build_zero_gt_selector_features(full_in, pool_name="C3")

        def _slice_inputs(src: Dict[str, np.ndarray], sy: int, sx: int, sz: int) -> Dict[str, np.ndarray]:
            out: Dict[str, np.ndarray] = {}
            for k, arr in src.items():
                if arr.ndim == 2:
                    out[k] = arr[sy : sy + sz, sx : sx + sz].copy()
                elif arr.ndim == 3 and arr.shape[2] == 3:
                    out[k] = arr[sy : sy + sz, sx : sx + sz, :].copy()
                elif arr.ndim == 3 and arr.shape[0] == 4:
                    out[k] = arr[:, sy : sy + sz, sx : sx + sz].copy()
                else:
                    raise ValueError(f"Unexpected shape {arr.shape}")
            return out

        crop_in = _slice_inputs(full_in, y0, x0, cs)
        feats_crop, _, _ = S.build_zero_gt_selector_features(
            crop_in,
            pool_name="C3",
            crop_origin_yx=(y0, x0),
            full_frame_hw=(full_h, full_w),
        )
        # Seluruh 55 kanal pada kotak pusat (menghindari tepi 1 px replicate Sobel) identik < 1e-6
        full_slice = feats_full[:, :, y0 : y0 + cs, x0 : x0 + cs]
        max_interior_diff = float((feats_crop[:, :, 1:-1, 1:-1] - full_slice[:, :, 1:-1, 1:-1]).abs().max().item())
        self.assertLess(max_interior_diff, 1e-6)
        # Keempat kanal validitas warp (kanal 47..50) identik eksak di seluruh crop 64x64
        max_valid_diff = float((feats_crop[:, 47:51] - full_slice[:, 47:51]).abs().max().item())
        self.assertEqual(max_valid_diff, 0.0)

        # Bukti non-vakuus: tanpa origin/full_frame_hw, peta validitas akan berbeda karena dx=40 keluar batas 64
        feats_naive, _, _ = S.build_zero_gt_selector_features(crop_in, pool_name="C3")
        self.assertGreater(float((feats_naive[:, 47:51] - full_slice[:, 47:51]).abs().mean().item()), 0.25)

        # Uji batch B=2 dengan 2 origin berbeda
        y1, x1 = 10, 80
        crop_in_2 = _slice_inputs(full_in, y1, x1, cs)
        batch_in = {k: np.stack([crop_in[k], crop_in_2[k]], axis=0) for k in crop_in}
        feats_batch, _, _ = S.build_zero_gt_selector_features(
            batch_in,
            pool_name="C3",
            crop_origin_yx=[(y0, x0), (y1, x1)],
            full_frame_hw=[(full_h, full_w), (full_h, full_w)],
        )
        full_slice_2 = feats_full[:, :, y1 : y1 + cs, x1 : x1 + cs]
        self.assertEqual(float((feats_batch[0:1, 47:51] - full_slice[:, 47:51]).abs().max().item()), 0.0)
        self.assertEqual(float((feats_batch[1:2, 47:51] - full_slice_2[:, 47:51]).abs().max().item()), 0.0)

        # Uji fail-closed ValueError untuk geometri invalid
        for bad_origin, bad_hw in (
            ((-1, 0), (full_h, full_w)),
            ((0, -2), (full_h, full_w)),
            ((full_h - cs + 1, 0), (full_h, full_w)),
            ((0, full_w - cs + 1), (full_h, full_w)),
            ((10, 10), None),
        ):
            with self.assertRaises(ValueError):
                S.build_zero_gt_selector_features(
                    crop_in, pool_name="C3", crop_origin_yx=bad_origin, full_frame_hw=bad_hw
                )
        # Panjang batch tidak cocok (3 origin untuk batch B=2)
        with self.assertRaises(ValueError):
            S.build_zero_gt_selector_features(
                batch_in,
                pool_name="C3",
                crop_origin_yx=[(0, 0), (0, 0), (0, 0)],
                full_frame_hw=(full_h, full_w),
            )
        # Pastikan tidak ada tensor tak terduga
        self.assertEqual(tuple(feats_batch.shape), (2, S.SELECTOR_IN_CHANNELS, cs, cs))
        self.assertTrue(bool(torch.isfinite(feats_batch).all().item()))

    def test_10_overfit_sanity_center_crop_microbatch1_and_atomic_save_state(self) -> None:
        import torch

        items: List[Dict[str, Any]] = []
        for i in range(2):
            it = _make_synthetic_overfit_item(96, 96, seed=30 + i)
            it["meta"] = {"y0": 16, "x0": 24, "full_h": 160, "full_w": 192}
            items.append(it)

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = Path(tmpdir) / "overfit_trained_state.pt"
            res = S.run_overfit_16_crops_sanity(
                items,
                pool_name="C3",
                device="cpu",
                dry_run_mock=True,
                bias_g=S.BIAS_G_PRIMARY,
                lambda_clean=2.0,
                margin_px=16,
                n_warmup_steps=8,
                n_main_steps=30,
                lr=3e-3,
                seed=42,
                microbatch_size=1,
                crop_size=80,
                use_amp=False,
                save_state_path=save_path,
            )
            self.assertTrue(res["passed"], f"Overfit center-crop sanity gagal: {res}")
            self.assertEqual(res["effective_crop_size"], 80)
            self.assertEqual(res["microbatch_size"], 1)
            self.assertFalse(res["use_amp"])
            self.assertEqual(res["saved_state_path"], str(save_path))
            self.assertTrue(save_path.exists())

            # Return dict wajib 100% JSON-serializable tanpa tensor mentah
            self.assertEqual(res["selector_arch_version"], S.SELECTOR_ARCH_VERSION)
            self.assertEqual(res["selector_norm_type"], S.SELECTOR_NORM_TYPE)
            self.assertAlmostEqual(float(res["res_block_scale"]), S.RES_BLOCK_SCALE, places=9)
            self.assertEqual(res["aux_gate_bce_weights"], {"pos": S.AUX_GATE_BCE_W_POS, "neg": S.AUX_GATE_BCE_W_NEG})
            self.assertAlmostEqual(float(res["lr"]), 3e-3, places=9)
            self.assertEqual(int(res["n_warmup_steps_executed"]), 8)
            self.assertEqual(int(res["n_main_steps_executed"]), 30)
            self.assertEqual(int(res["actual_opt_steps_warmup"]), 8)
            self.assertEqual(int(res["actual_opt_steps_main"]), 30)
            self.assertEqual(int(res["amp_skipped_steps_warmup"]), 0)
            self.assertEqual(int(res["amp_skipped_steps_main"]), 0)
            self.assertEqual(int(res["amp_skipped_steps"]), 0)
            self.assertIsNotNone(res["max_abs_conv_act"])
            self.assertGreater(float(res["max_abs_conv_act"]), 0.0)
            self.assertTrue(math.isfinite(float(res["max_abs_conv_act"])))
            self.assertFalse(res["max_abs_conv_act_nonfinite"])
            self.assertTrue(res["checks"]["conv_act_finite_ok"])
            self.assertTrue(res["checks"]["opt_steps_ok"])
            self.assertAlmostEqual(float(res["gate_selective_min_g_sel"]), S.GATE_SELECTIVE_MIN_G_SEL, places=9)
            self.assertAlmostEqual(float(res["gate_selective_min_ratio"]), S.GATE_SELECTIVE_MIN_RATIO, places=9)
            serialized = json.dumps(res, allow_nan=False)
            self.assertIn("overfit_trained_state.pt", serialized)

            # Checkpoint terlatih wajib memuat payload metadata lengkap WF #29 Rev 4 + model_state_dict
            loaded = torch.load(str(save_path), map_location="cpu", weights_only=True)
            self.assertIsInstance(loaded, dict)
            self.assertEqual(loaded["plan_digest_locked"], S.PLAN_DIGEST_LOCKED)
            self.assertEqual(loaded["selector_arch_version"], S.SELECTOR_ARCH_VERSION)
            self.assertEqual(loaded["selector_norm_type"], S.SELECTOR_NORM_TYPE)
            self.assertAlmostEqual(float(loaded["res_block_scale"]), S.RES_BLOCK_SCALE, places=9)
            self.assertEqual(
                loaded["aux_gate_bce_weights"],
                {"pos": S.AUX_GATE_BCE_W_POS, "neg": S.AUX_GATE_BCE_W_NEG},
            )
            self.assertAlmostEqual(float(loaded["lr"]), 3e-3, places=9)
            self.assertEqual(int(loaded["n_warmup_steps"]), 8)
            self.assertEqual(int(loaded["n_main_steps"]), 30)
            self.assertEqual(int(loaded["actual_opt_steps_warmup"]), 8)
            self.assertEqual(int(loaded["actual_opt_steps_main"]), 30)
            self.assertEqual(int(loaded["amp_skipped_steps_warmup"]), 0)
            self.assertEqual(int(loaded["amp_skipped_steps_main"]), 0)
            self.assertEqual(int(loaded["amp_skipped_steps"]), 0)
            self.assertIsNotNone(loaded["max_abs_conv_act"])
            self.assertAlmostEqual(float(loaded["max_abs_conv_act"]), float(res["max_abs_conv_act"]), places=6)
            self.assertIs(loaded["max_abs_conv_act_nonfinite"], False)
            self.assertEqual(loaded["pool_name"], "C3")
            self.assertAlmostEqual(float(loaded["bias_g"]), float(S.BIAS_G_PRIMARY), places=6)
            self.assertEqual(int(loaded["crop_size"]), 80)
            self.assertIn("model_state_dict", loaded)
            self.assertIsInstance(loaded["model_state_dict"], dict)

            m_new = S.build_mhss_selector(bias_g=S.BIAS_G_PRIMARY)
            m_new.load_state_dict(loaded["model_state_dict"], strict=True)
            self.assertGreater(float(m_new.source_head.weight.abs().max().item()), 0.0)
            self.assertGreater(float(m_new.gate_head.weight.abs().max().item()), 0.0)

    def test_11_overfit_nonmock_recovery_and_gate_selective_gates(self) -> None:
        mock_lpips = S.build_differentiable_lpips_spatial_fn("cpu", dry_run_mock=True)

        # (a) Uji non-mock (dipatch LPIPS CPU ringan) LOLOS penuh saat recovery >= 0.03 & g_sel > g_clean
        items_good: List[Dict[str, Any]] = [_make_synthetic_overfit_item(80, 80, seed=50 + i) for i in range(2)]
        # Tambah sedikit piksel damaged_other (damaged=1, sel_valid=0) agar mean_g_damaged_other juga teruji non-None
        for it in items_good:
            it["supervision"]["selector_valid_c3_u8"][:, 40:44] = 0

        with mock.patch.object(S, "build_differentiable_lpips_spatial_fn", return_value=mock_lpips):
            res_pass = S.run_overfit_16_crops_sanity(
                items_good,
                pool_name="C3",
                device="cpu",
                dry_run_mock=False,
                bias_g=S.BIAS_G_PRIMARY,
                lambda_clean=2.0,
                margin_px=16,
                n_warmup_steps=10,
                n_main_steps=35,
                min_recovery_damaged=0.03,
                lr=3e-3,
                seed=42,
                microbatch_size=2,
            )
        self.assertTrue(res_pass["passed"], f"Non-mock positive case seharusnya lolos: {res_pass}")
        self.assertTrue(res_pass["checks"]["recovery_ok"])
        self.assertTrue(res_pass["checks"]["gate_selective_ok"])
        self.assertIsNotNone(res_pass["final_recovery_damaged"])
        self.assertGreaterEqual(float(res_pass["final_recovery_damaged"]), 0.03)
        self.assertIsNotNone(res_pass["mean_g_sel_valid"])
        self.assertIsNotNone(res_pass["mean_g_clean"])
        self.assertIsNotNone(res_pass["mean_g_damaged_other"])
        self.assertIsNotNone(res_pass["p_acc_sel_valid"])
        self.assertGreater(float(res_pass["mean_g_sel_valid"]), float(res_pass["mean_g_clean"]))
        self.assertGreater(float(res_pass["p_acc_sel_valid"]), 0.80)
        json.dumps(res_pass, allow_nan=False)

        # (b) Repro Blocker Veren: recovery gagal (< min_recovery_damaged) pada non-mock -> WAJIB passed=False
        #     walau loss_decreased & lpips_improved & clean_ok lolos!
        with mock.patch.object(S, "build_differentiable_lpips_spatial_fn", return_value=mock_lpips):
            res_fail_rec = S.run_overfit_16_crops_sanity(
                items_good,
                pool_name="C3",
                device="cpu",
                dry_run_mock=False,
                bias_g=S.BIAS_G_FALLBACK,
                lambda_clean=2.0,
                margin_px=16,
                n_warmup_steps=6,
                n_main_steps=3,
                min_recovery_damaged=0.03,
                lr=1e-4,
                seed=42,
                microbatch_size=2,
            )
        self.assertFalse(res_fail_rec["checks"]["recovery_ok"])
        self.assertFalse(res_fail_rec["passed"])
        json.dumps(res_fail_rec, allow_nan=False)

        # (c) gate_selective_ok gagal (mean_g_sel_valid <= mean_g_clean) saat recovery_ok=True -> WAJIB passed=False!
        #     Buat kasus terbalik: sisi kiri (clean) justru sangat diuntungkan oleh w0_c4b (lambda_clean=0.0),
        #     sedangkan sisi kanan (sel_valid) justru dirugikan oleh kandidat sehingga g_clean > g_sel_valid.
        items_unsel: List[Dict[str, Any]] = [_make_synthetic_overfit_item(80, 80, seed=70 + i) for i in range(2)]
        for it in items_unsel:
            gt = it["supervision"]["gt"]
            # Sisi kiri (clean): base salah jauh dari GT, w0_c4b == GT -> g_clean naik!
            it["inputs"]["base_s10"][:, :40, :] = np.clip(1.0 - gt[:, :40, :], 0.0, 1.0)
            it["inputs"]["w0_c4b"][:, :40, :] = gt[:, :40, :].copy()
            # Sisi kanan (sel_valid): base == GT, semua kandidat buruk -> g_sel turun!
            it["inputs"]["base_s10"][:, 40:, :] = gt[:, 40:, :].copy()
            bad_cand = np.clip(1.0 - gt[:, 40:, :], 0.0, 1.0)
            it["inputs"]["w0_c4b"][:, 40:, :] = bad_cand.copy()
            it["inputs"]["w1_c4b"][:, 40:, :] = bad_cand.copy()
            it["inputs"]["w0_s10"][:, 40:, :] = bad_cand.copy()
            it["inputs"]["w1_s10"][:, 40:, :] = bad_cand.copy()
            # Kosongkan damaged_other (semua damaged == sel_valid) untuk sekaligus menguji None saat 0 px
            it["supervision"]["selector_valid_c3_u8"] = it["supervision"]["damaged_mask_u8"].copy()

        with mock.patch.object(S, "build_differentiable_lpips_spatial_fn", return_value=mock_lpips):
            res_fail_gate = S.run_overfit_16_crops_sanity(
                items_unsel,
                pool_name="C3",
                device="cpu",
                dry_run_mock=False,
                bias_g=S.BIAS_G_PRIMARY,
                lambda_clean=0.0,
                margin_px=16,
                n_warmup_steps=4,
                n_main_steps=20,
                min_recovery_damaged=0.0,
                lr=3e-3,
                seed=42,
                microbatch_size=2,
                aux_gate_bce_w_pos=0.0,
                aux_gate_bce_w_neg=0.0,
            )
        self.assertTrue(res_fail_gate["checks"]["recovery_ok"])
        self.assertFalse(res_fail_gate["checks"]["gate_selective_ok"])
        self.assertFalse(res_fail_gate["passed"])
        self.assertIsNone(res_fail_gate["mean_g_damaged_other"])
        json.dumps(res_fail_gate, allow_nan=False)

        # (d) Default n_warmup_steps=None -> 10 & n_main_steps=None -> 40 pada dry_run_mock=True
        res_def_mock = S.run_overfit_16_crops_sanity(
            items_good[:1],
            pool_name="C3",
            device="cpu",
            dry_run_mock=True,
            margin_px=16,
            n_warmup_steps=None,
            n_main_steps=None,
            seed=42,
            microbatch_size=1,
        )
        self.assertEqual(res_def_mock["n_warmup_steps_executed"], 10)
        self.assertEqual(res_def_mock["n_main_steps_executed"], 40)
        self.assertAlmostEqual(float(res_def_mock["lr"]), S.OVERFIT_16_LR, places=9)
        json.dumps(res_def_mock, allow_nan=False)

    def test_12_wf29_arch_metadata_exact_param_count_and_reject_legacy_state_dicts(self) -> None:
        import torch
        import torch.nn as nn

        model = S.build_mhss_selector(bias_g=S.BIAS_G_PRIMARY)
        n_params = S.count_selector_parameters(model)
        self.assertEqual(n_params, 242_581)
        self.assertLess(n_params, S.MAX_SELECTOR_PARAMS)
        self.assertEqual(model.arch_version, "mhss_v4_nonorm_rs01")
        self.assertEqual(model.norm_type, "none_res_scale_0p1")
        self.assertAlmostEqual(float(model.res_scale), 0.1, places=12)

        # Tidak boleh ada nn.GroupNorm maupun nn.LayerNorm di seluruh graf modul
        norm_modules = [m for m in model.modules() if isinstance(m, (nn.GroupNorm, nn.LayerNorm))]
        self.assertEqual(len(norm_modules), 0)

        sd = model.state_dict()
        # 0 key mengandung segmen gn/gn1/gn2 MAUPUN norm/norm1/norm2
        legacy_keys = [
            k
            for k in sd.keys()
            if any(seg in {"gn", "gn1", "gn2", "norm", "norm1", "norm2"} for seg in k.split("."))
        ]
        self.assertEqual(legacy_keys, [])

        # Simulasi state_dict warisan WF #27 (`gn*`) -> wajib ditolak strict=True
        wf27_sd = {k: v.clone() for k, v in sd.items()}
        wf27_sd["full_branch.0.gn.weight"] = torch.ones(24, dtype=torch.float32)
        wf27_sd["full_branch.0.gn.bias"] = torch.zeros(24, dtype=torch.float32)
        wf27_sd["half_blocks.0.gn1.weight"] = torch.ones(48, dtype=torch.float32)
        with self.assertRaises(RuntimeError):
            model.load_state_dict(wf27_sd, strict=True)

        # Simulasi state_dict warisan WF #28 (`norm*`) -> wajib ditolak strict=True
        wf28_sd = {k: v.clone() for k, v in sd.items()}
        wf28_sd["full_branch.0.norm.weight"] = torch.ones(24, dtype=torch.float32)
        wf28_sd["full_branch.0.norm.bias"] = torch.zeros(24, dtype=torch.float32)
        wf28_sd["half_blocks.0.norm1.weight"] = torch.ones(48, dtype=torch.float32)
        with self.assertRaises(RuntimeError):
            model.load_state_dict(wf28_sd, strict=True)

        # Fail-closed res_scale <= 0 / non-finite / bool
        for bad_rs in (0.0, -0.1, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                S.build_mhss_selector(res_scale=bad_rs)  # type: ignore[arg-type]

    def test_13_wf29_nonorm_res_scale_numerical_stability_kaiming_init_and_amp(self) -> None:
        import torch
        import torch.nn as nn

        torch.manual_seed(29)
        model = S.build_mhss_selector(bias_g=S.BIAS_G_PRIMARY, res_scale=0.1)

        # Verifikasi Kaiming init (bobot conv non-nol, bias conv 0) & res_scale=0.1 di tiap blok residual
        for blk in model.half_blocks:
            self.assertAlmostEqual(float(blk.res_scale), 0.1, places=12)
        for name, mod in model.named_modules():
            if isinstance(mod, nn.Conv2d) and ("source_head" not in name) and ("gate_head" not in name):
                self.assertGreater(float(mod.weight.abs().max().item()), 0.0)
                self.assertEqual(float(mod.bias.abs().max().item()), 0.0)

        # Aktifkan head non-nol untuk memastikan gradien mengalir penuh dari gate & source ke backbone
        with torch.no_grad():
            model.source_head.weight.copy_(0.05 * torch.randn_like(model.source_head.weight))
            model.gate_head.weight.copy_(0.05 * torch.randn_like(model.gate_head.weight))

        base_c = torch.full((1, 3, 32, 32), 0.4, dtype=torch.float32)
        srcs_c = torch.full((1, 4, 3, 32, 32), 0.6, dtype=torch.float32)

        # (a) Input konstan, hampir konstan (jitter 1e-5), dan magnitudo besar (50.0) -> forward & backward finite
        test_inputs = [
            torch.full((1, S.SELECTOR_IN_CHANNELS, 32, 32), 5.0, dtype=torch.float32),
            (5.0 + 1e-5 * torch.randn((1, S.SELECTOR_IN_CHANNELS, 32, 32), dtype=torch.float32)),
            (50.0 + 2.0 * torch.randn((1, S.SELECTOR_IN_CHANNELS, 32, 32), dtype=torch.float32)),
        ]
        model.train()
        for feat_in in test_inputs:
            x = feat_in.detach().clone().requires_grad_(True)
            model.zero_grad(set_to_none=True)
            out = model(x, base_c, srcs_c, tau=0.0)
            for key in ("pred", "g_raw", "g_eff", "p", "source_logits", "gate_logit"):
                self.assertTrue(bool(out[key].isfinite().all().item()))
            loss = out["pred"].pow(2).mean() + out["source_logits"].pow(2).mean() + out["gate_logit"].pow(2).mean()
            loss.backward()
            self.assertTrue(bool(x.grad is not None and x.grad.isfinite().all().item()))
            for p in model.parameters():
                if p.grad is not None:
                    self.assertTrue(bool(p.grad.isfinite().all().item()))

        # (b) AMP autocast aktif (CPU bfloat16) pada input besar -> tetap 100% finite
        x_amp = (50.0 + 2.0 * torch.randn((1, S.SELECTOR_IN_CHANNELS, 32, 32), dtype=torch.float32)).detach()
        x_amp.requires_grad_(True)
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
            out_amp = model(x_amp, base_c, srcs_c, tau=0.0)
        for key in ("pred", "g_raw", "p", "source_logits", "gate_logit"):
            self.assertTrue(bool(out_amp[key].isfinite().all().item()))
        (out_amp["pred"].float().pow(2).mean() + out_amp["gate_logit"].float().pow(2).mean()).backward()
        self.assertTrue(bool(x_amp.grad is not None and x_amp.grad.isfinite().all().item()))
        for p in model.parameters():
            if p.grad is not None:
                self.assertTrue(bool(p.grad.isfinite().all().item()))

    def test_14_crop_vs_full_frame_invariance_with_random_nonzero_weights(self) -> None:
        import torch

        torch.manual_seed(2929)
        model = S.build_mhss_selector(bias_g=0.0, res_scale=0.1)
        # Isi bobot non-nol acak pada head output & bias conv agar uji non-vakuus
        with torch.no_grad():
            for name, param in model.named_parameters():
                if "source_head" in name or "gate_head" in name:
                    param.copy_(0.25 * torch.randn_like(param))
                elif name.endswith(".bias"):
                    param.copy_(0.05 * torch.randn_like(param))
        model.eval()

        full_h, full_w = 512, 576
        cs = 448
        y0, x0 = 32, 64  # origin genap pada frame genap
        margin = 96

        full_in = _make_valid_inputs(full_h, full_w, seed=2929)
        # Tambah pola spasial & gradien nyata agar g_raw bervariasi kuat lintas ruang
        yy, xx = np.meshgrid(np.linspace(0.0, 1.0, full_h), np.linspace(0.0, 1.0, full_w), indexing="ij")
        spatial_mod = (0.35 * np.sin(8.0 * yy) * np.cos(6.0 * xx)).astype(np.float32)
        full_in["w0_c4b"] = np.clip(full_in["base_s10"] + spatial_mod[:, :, None], 0.0, 1.0).astype(np.float32)
        full_in["flow_c4b"] = (
            full_in["flow_c4b"] + (15.0 * spatial_mod[None, :, :]).astype(np.float32)
        ).astype(np.float32)

        def _slice_inputs(src: Dict[str, np.ndarray], sy: int, sx: int, sz: int) -> Dict[str, np.ndarray]:
            out: Dict[str, np.ndarray] = {}
            for k, arr in src.items():
                if arr.ndim == 2:
                    out[k] = arr[sy : sy + sz, sx : sx + sz].copy()
                elif arr.ndim == 3 and arr.shape[2] == 3:
                    out[k] = arr[sy : sy + sz, sx : sx + sz, :].copy()
                elif arr.ndim == 3 and arr.shape[0] == 4:
                    out[k] = arr[:, sy : sy + sz, sx : sx + sz].copy()
                else:
                    raise ValueError(f"Unexpected shape {arr.shape}")
            return out

        crop_in = _slice_inputs(full_in, y0, x0, cs)
        feats_full, base_full, src_full = S.build_zero_gt_selector_features(full_in, pool_name="C3")
        feats_crop, base_crop, src_crop = S.build_zero_gt_selector_features(
            crop_in,
            pool_name="C3",
            crop_origin_yx=(y0, x0),
            full_frame_hw=(full_h, full_w),
        )

        with torch.no_grad():
            out_full = model(feats_full, base_full, src_full, tau=0.0)
            out_crop = model(feats_crop, base_crop, src_crop, tau=0.0)

        g_full_slice = out_full["g_raw"][:, :, y0 : y0 + cs, x0 : x0 + cs]
        g_crop = out_crop["g_raw"]
        p_full_slice = out_full["p"][:, :, y0 : y0 + cs, x0 : x0 + cs]
        p_crop = out_crop["p"]
        pred_full_slice = out_full["pred"][:, :, y0 : y0 + cs, x0 : x0 + cs]
        pred_crop = out_crop["pred"]

        g_full_int = g_full_slice[:, :, margin:-margin, margin:-margin]
        g_crop_int = g_crop[:, :, margin:-margin, margin:-margin]
        p_full_int = p_full_slice[:, :, margin:-margin, margin:-margin]
        p_crop_int = p_crop[:, :, margin:-margin, margin:-margin]
        pred_full_int = pred_full_slice[:, :, margin:-margin, margin:-margin]
        pred_crop_int = pred_crop[:, :, margin:-margin, margin:-margin]

        # Pastikan interior cukup luas (256x256 = 65536 px) & g_crop bervariasi nyata (non-vakuus)
        self.assertEqual(int(g_crop_int.numel()), 256 * 256)
        self.assertGreater(float(g_crop_int.std().item()), 1e-3)

        max_g_diff = float((g_full_int - g_crop_int).abs().max().item())
        max_p_diff = float((p_full_int - p_crop_int).abs().max().item())
        max_pred_diff = float((pred_full_int - pred_crop_int).abs().max().item())
        self.assertLessEqual(max_g_diff, 1e-5, f"Crop-vs-full g_raw drift terlalu besar: {max_g_diff}")
        self.assertLessEqual(max_p_diff, 1e-5, f"Crop-vs-full p drift terlalu besar: {max_p_diff}")
        self.assertLessEqual(max_pred_diff, 1e-5, f"Crop-vs-full pred drift terlalu besar: {max_pred_diff}")

    def test_15_wf29_aux_gate_bce_c3_c5_gradients_empty_masks_and_fail_closed(self) -> None:
        import torch

        h, w, m = 64, 64, 8
        lpips_fn = S.build_differentiable_lpips_spatial_fn("cpu", dry_run_mock=True)
        base = torch.full((1, 3, h, w), 0.5, dtype=torch.float32)
        gt = base.clone()
        pred = base.clone().detach().requires_grad_(True)
        source_logits = torch.zeros((1, 4, h, w), dtype=torch.float32, requires_grad=True)
        g_raw = torch.full((1, 1, h, w), 0.05, dtype=torch.float32, requires_grad=True)

        # Bagi kotak pusat menjadi 3 wilayah tegas:
        #   - x in [8..24): clean (damaged=0, sel=0)
        #   - x in [24..40): damaged_other (damaged=1, sel=0)
        #   - x in [40..56): sel_valid (damaged=1, sel=1)
        damaged_u8 = np.zeros((h, w), dtype=np.uint8)
        damaged_u8[:, 24:] = 1
        sel_c3_u8 = np.zeros((h, w), dtype=np.uint8)
        sel_c3_u8[:, 40:] = 1
        # C5 memiliki mask sel_valid berbeda (hanya separuh atas x>=40) untuk membuktikan C5 memakai mask C5
        sel_c5_u8 = np.zeros((h, w), dtype=np.uint8)
        sel_c5_u8[: h // 2, 40:] = 1

        z = np.zeros((h, w), dtype=np.float32)
        sup_base = {
            "gt": gt[0].permute(1, 2, 0).numpy(),
            "lpips_base": z,
            "lpips_w0_s10": z,
            "lpips_w1_s10": z,
            "lpips_w0_c4b": z,
            "lpips_w1_c4b": z,
            "lpips_w0_flip": z,
            "lpips_w1_flip": z,
            "damaged_mask_u8": damaged_u8,
            "selector_valid_c3_u8": sel_c3_u8,
            "selector_valid_c5_u8": sel_c5_u8,
        }

        # (a) Uji aktif pada C3 & C5, arah gradien tepat (sel_valid naik, clean turun, damaged_other == 0),
        #     serta tepat 0.0 pada warmup_p_only=True
        for pool in ("C3", "C5"):
            gl = torch.full((1, 1, h, w), -2.0, dtype=torch.float32, requires_grad=True)
            # Beri variasi y pada gate_logit agar hasil C3 vs C5 terpisah jelas
            gl_init = torch.full((1, 1, h, w), -2.0, dtype=torch.float32)
            gl_init[:, :, h // 2 :, 40:] = 1.5
            gl = gl_init.clone().detach().requires_grad_(True)
            out_d = {"pred": pred, "source_logits": source_logits, "g_raw": g_raw, "gate_logit": gl}

            # Warm-up: loss_gate_aux == 0.0 tepat
            ld_wu = S.compute_stage_b_losses(
                out_d, base, sup_base, pool_name=pool, lpips_spatial_tensor_fn=lpips_fn, warmup_p_only=True, margin_px=m
            )
            self.assertEqual(float(ld_wu["loss_gate_aux"].item()), 0.0)
            self.assertEqual(float(ld_wu["loss_gate_aux_pos"].item()), 0.0)
            self.assertEqual(float(ld_wu["loss_gate_aux_neg"].item()), 0.0)
            self.assertAlmostEqual(float(ld_wu["total_loss"].item()), float(ld_wu["loss_selector"].item()), places=7)

            # Fase utama: aktif & arah gradien persis
            ld_main = S.compute_stage_b_losses(
                out_d, base, sup_base, pool_name=pool, lpips_spatial_tensor_fn=lpips_fn, warmup_p_only=False, margin_px=m
            )
            self.assertGreater(float(ld_main["loss_gate_aux_pos"].item()), 0.0)
            self.assertGreater(float(ld_main["loss_gate_aux_neg"].item()), 0.0)
            expected_aux = (
                S.AUX_GATE_BCE_W_POS * float(ld_main["loss_gate_aux_pos"].item())
                + S.AUX_GATE_BCE_W_NEG * float(ld_main["loss_gate_aux_neg"].item())
            )
            self.assertAlmostEqual(float(ld_main["loss_gate_aux"].item()), expected_aux, places=6)

            ld_main["loss_gate_aux"].backward()
            self.assertIsNotNone(gl.grad)
            grad_c = gl.grad[0, 0]
            # Area clean [8:56, 8:24]: target=0 -> dL/dz > 0 (gradient descent menurunkan logit)
            self.assertGreater(float(grad_c[m : h - m, m:24].min().item()), 0.0)
            # Area damaged_other [8:56, 24:40]: diabaikan -> gradien TEPAT 0.0
            self.assertEqual(float(grad_c[m : h - m, 24:40].abs().max().item()), 0.0)
            # Area sel_valid: target=1 -> dL/dz < 0 (gradient descent menaikkan logit)
            if pool == "C3":
                self.assertLess(float(grad_c[m : h - m, 40 : w - m].max().item()), 0.0)
            else:
                self.assertLess(float(grad_c[m : h // 2, 40 : w - m].max().item()), 0.0)
                # Separuh bawah x>=40 bukan sel_valid di C5 (damaged_other) -> gradien TEPAT 0.0
                self.assertEqual(float(grad_c[h // 2 : h - m, 40 : w - m].abs().max().item()), 0.0)

        # (b) Pengaman mask kosong (n_sel==0, n_clean==0, dan keduanya==0) -> finite & .backward() sukses
        for dmg_case, sel_case, exp_sel, exp_cln in (
            (np.zeros((h, w), dtype=np.uint8), np.zeros((h, w), dtype=np.uint8), 0, (h - 2 * m) * (w - 2 * m)),
            (np.ones((h, w), dtype=np.uint8), np.ones((h, w), dtype=np.uint8), (h - 2 * m) * (w - 2 * m), 0),
            (np.ones((h, w), dtype=np.uint8), np.zeros((h, w), dtype=np.uint8), 0, 0),
        ):
            sup_e = dict(sup_base)
            sup_e["damaged_mask_u8"] = dmg_case
            sup_e["selector_valid_c3_u8"] = sel_case
            p_e = base.clone().detach().requires_grad_(True)
            sl_e = torch.zeros((1, 4, h, w), dtype=torch.float32, requires_grad=True)
            gr_e = torch.full((1, 1, h, w), 0.05, dtype=torch.float32, requires_grad=True)
            gl_e = torch.full((1, 1, h, w), -2.0, dtype=torch.float32, requires_grad=True)
            ld_e = S.compute_stage_b_losses(
                {"pred": p_e, "source_logits": sl_e, "g_raw": gr_e, "gate_logit": gl_e},
                base,
                sup_e,
                pool_name="C3",
                lpips_spatial_tensor_fn=lpips_fn,
                warmup_p_only=False,
                margin_px=m,
            )
            self.assertEqual(ld_e["n_selector_supervised_px"], exp_sel)
            self.assertEqual(ld_e["n_clean_px"], exp_cln)
            if exp_sel == 0:
                self.assertEqual(float(ld_e["loss_gate_aux_pos"].item()), 0.0)
                self.assertTrue(bool(ld_e["loss_gate_aux_pos"].requires_grad))
            if exp_cln == 0:
                self.assertEqual(float(ld_e["loss_gate_aux_neg"].item()), 0.0)
                self.assertTrue(bool(ld_e["loss_gate_aux_neg"].requires_grad))
            ld_e["total_loss"].backward()
            self.assertIsNotNone(gl_e.grad)
            self.assertTrue(bool(gl_e.grad.isfinite().all().item()))

        # (c) Fail-closed ValueError: gate_logit hilang / NaN / bobot negatif atau non-finite
        with self.assertRaises(ValueError):
            S.compute_stage_b_losses(
                {"pred": pred, "source_logits": source_logits, "g_raw": g_raw},
                base,
                sup_base,
                pool_name="C3",
                lpips_spatial_tensor_fn=lpips_fn,
                margin_px=m,
            )
        gl_nan = torch.full((1, 1, h, w), -2.0, dtype=torch.float32)
        gl_nan[0, 0, h // 2, w // 2] = float("nan")
        with self.assertRaises(ValueError):
            S.compute_stage_b_losses(
                {"pred": pred, "source_logits": source_logits, "g_raw": g_raw, "gate_logit": gl_nan},
                base,
                sup_base,
                pool_name="C3",
                lpips_spatial_tensor_fn=lpips_fn,
                margin_px=m,
            )
        gl_ok = torch.full((1, 1, h, w), -2.0, dtype=torch.float32)
        for bad_w in (-0.01, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                S.compute_stage_b_losses(
                    {"pred": pred, "source_logits": source_logits, "g_raw": g_raw, "gate_logit": gl_ok},
                    base,
                    sup_base,
                    pool_name="C3",
                    lpips_spatial_tensor_fn=lpips_fn,
                    margin_px=m,
                    aux_gate_bce_w_pos=bad_w,  # type: ignore[arg-type]
                )
            with self.assertRaises(ValueError):
                S.compute_stage_b_losses(
                    {"pred": pred, "source_logits": source_logits, "g_raw": g_raw, "gate_logit": gl_ok},
                    base,
                    sup_base,
                    pool_name="C3",
                    lpips_spatial_tensor_fn=lpips_fn,
                    margin_px=m,
                    aux_gate_bce_w_neg=bad_w,  # type: ignore[arg-type]
                )

    def test_16_wf29_strict_gate_selective_threshold_and_nonmock_warmup_default(self) -> None:
        import torch
        import torch.nn as nn

        mock_lpips = S.build_differentiable_lpips_spatial_fn("cpu", dry_run_mock=True)
        items = [_make_synthetic_overfit_item(64, 64, seed=91)]

        # (a) Uji batas ketat gate_selective_ok (`g_sel >= 0.10` DAN `g_sel >= 3.0 * g_clean`)
        #     pada 3 kasus kontrak persis: (0.0044 vs 0.0022 -> FAIL), (0.121 vs 0.051 -> FAIL),
        #     dan (0.861 vs 0.124 -> PASS).
        def _make_stub_selector(g_clean_val: float, g_sel_val: float) -> nn.Module:
            class _StubSel(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.arch_version = S.SELECTOR_ARCH_VERSION
                    self.norm_type = S.SELECTOR_NORM_TYPE
                    self.res_scale = S.RES_BLOCK_SCALE
                    self.conv = nn.Conv2d(S.SELECTOR_IN_CHANNELS, 4, kernel_size=1)
                    self.gate_head = nn.Conv2d(1, 1, kernel_size=1)
                    self._g_clean = float(g_clean_val)
                    self._g_sel = float(g_sel_val)

                def set_gate_trainable(self, trainable: bool) -> None:
                    for p in self.gate_head.parameters():
                        p.requires_grad = bool(trainable)

                def forward(
                    self,
                    features: torch.Tensor,
                    base_s10: torch.Tensor,
                    sources_4: torch.Tensor,
                    *,
                    tau: float = 0.0,
                ) -> Dict[str, torch.Tensor]:
                    b, _, hh, ww = features.shape
                    src_logits = self.conv(features)
                    p = torch.softmax(src_logits.float(), dim=1)
                    g_map = torch.full((b, 1, hh, ww), self._g_clean, dtype=torch.float32, device=features.device)
                    g_map[:, :, :, ww // 2 :] = self._g_sel
                    # Hubungkan tipis ke gate_head agar parameter memiliki graf saat backward
                    g_eff = (g_map + 0.0 * self.gate_head(g_map)).clamp(1e-6, 1.0 - 1e-6)
                    gate_logit = torch.logit(g_eff)
                    mixed = (p.unsqueeze(2) * sources_4.float()).sum(dim=1)
                    pred = (base_s10.float() + g_eff * (mixed - base_s10.float())).clamp(0.0, 1.0)
                    return {
                        "pred": pred,
                        "source_logits": src_logits,
                        "gate_logit": gate_logit,
                        "p": p,
                        "g_raw": g_eff,
                        "g_eff": g_eff,
                    }

            return _StubSel()

        cases = [
            (0.0044, 0.0022, False),  # WF #28 kolaps: < 0.10 & rasio 2.0x < 3.0x
            (0.1210, 0.0510, False),  # Arm 1 probe: >= 0.10 tetapi rasio 2.37x < 3.0x
            (0.8610, 0.1240, True),   # Arm 2 probe: >= 0.10 dan rasio 6.94x >= 3.0x
        ]
        for g_sel_v, g_cln_v, expected_ok in cases:
            stub = _make_stub_selector(g_cln_v, g_sel_v)
            with (
                mock.patch.object(S, "build_differentiable_lpips_spatial_fn", return_value=mock_lpips),
                mock.patch.object(S, "build_mhss_selector", return_value=stub),
            ):
                res_case = S.run_overfit_16_crops_sanity(
                    items,
                    pool_name="C3",
                    device="cpu",
                    dry_run_mock=False,
                    margin_px=8,
                    n_warmup_steps=1,
                    n_main_steps=1,
                    seed=42,
                    microbatch_size=1,
                )
            self.assertAlmostEqual(float(res_case["mean_g_sel_valid"]), g_sel_v, places=4)
            self.assertAlmostEqual(float(res_case["mean_g_clean"]), g_cln_v, places=4)
            self.assertEqual(
                res_case["checks"]["gate_selective_ok"],
                expected_ok,
                f"Kasus g_sel={g_sel_v}, g_clean={g_cln_v} tidak sesuai: {res_case['checks']}",
            )
            if not expected_ok:
                self.assertFalse(res_case["passed"])
            # Pastikan forward hook sementara tidak tertinggal di conv setelah selesai
            self.assertEqual(len(stub.conv._forward_hooks), 0)
            self.assertEqual(len(stub.gate_head._forward_hooks), 0)

        # (b) Verifikasi default non-mock: n_warmup_steps=None -> 60 dan lr -> 3e-4
        stub_def = _make_stub_selector(0.124, 0.861)
        with (
            mock.patch.object(S, "build_differentiable_lpips_spatial_fn", return_value=mock_lpips),
            mock.patch.object(S, "build_mhss_selector", return_value=stub_def),
        ):
            res_def_nm = S.run_overfit_16_crops_sanity(
                items,
                pool_name="C3",
                device="cpu",
                dry_run_mock=False,
                margin_px=8,
                n_warmup_steps=None,
                n_main_steps=1,
                seed=42,
                microbatch_size=1,
            )
        self.assertEqual(res_def_nm["n_warmup_steps_executed"], 60)
        self.assertAlmostEqual(float(res_def_nm["lr"]), 3e-4, places=12)
        json.dumps(res_def_nm, allow_nan=False)

    def test_17_wf29_rev2_conv_nonfinite_flag_and_amp_gradscaler_step_tracking(self) -> None:
        import torch
        import torch.nn as nn

        mock_lpips = S.build_differentiable_lpips_spatial_fn("cpu", dry_run_mock=True)
        items = [_make_synthetic_overfit_item(64, 64, seed=97)]

        # (a) Uji flag max_abs_conv_act_nonfinite pada injeksi Inf dan NaN saat eval final,
        #     dibedakan tegas dari kasus normal finite (False).
        def _make_conv_probe_stub(inject_val: Any) -> nn.Module:
            class _ConvProbeStub(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.arch_version = S.SELECTOR_ARCH_VERSION
                    self.norm_type = S.SELECTOR_NORM_TYPE
                    self.res_scale = S.RES_BLOCK_SCALE
                    self.conv = nn.Conv2d(S.SELECTOR_IN_CHANNELS, 4, kernel_size=1)
                    self.probe_conv = nn.Conv2d(4, 4, kernel_size=1)
                    self.gate_head = nn.Conv2d(4, 1, kernel_size=1)
                    self._inject_val = inject_val
                    self._eval_calls = 0

                def set_gate_trainable(self, trainable: bool) -> None:
                    for p in self.gate_head.parameters():
                        p.requires_grad = bool(trainable)

                def forward(
                    self,
                    features: torch.Tensor,
                    base_s10: torch.Tensor,
                    sources_4: torch.Tensor,
                    *,
                    tau: float = 0.0,
                ) -> Dict[str, torch.Tensor]:
                    src_logits = self.conv(features)
                    probe_in = src_logits
                    if (not self.training) and (self._inject_val is not None):
                        self._eval_calls += 1
                        # Eval ke-2 adalah snap_final (track_max_conv_act=True)
                        if self._eval_calls >= 2:
                            probe_in = src_logits.clone()
                            probe_in[0, 0, 0, 0] = float(self._inject_val)
                    _ = self.probe_conv(probe_in)  # memicu forward hook nn.Conv2d dengan Inf/NaN
                    gate_logit = self.gate_head(src_logits)
                    p = torch.softmax(src_logits.float(), dim=1)
                    g_eff = torch.sigmoid(gate_logit.float())
                    mixed = (p.unsqueeze(2) * sources_4.float()).sum(dim=1)
                    pred = (base_s10.float() + g_eff * (mixed - base_s10.float())).clamp(0.0, 1.0)
                    return {
                        "pred": pred,
                        "source_logits": src_logits,
                        "gate_logit": gate_logit,
                        "p": p,
                        "g_raw": g_eff,
                        "g_eff": g_eff,
                    }

            return _ConvProbeStub()

        for bad_val in (float("inf"), float("nan")):
            stub_nf = _make_conv_probe_stub(bad_val)
            with (
                mock.patch.object(S, "build_differentiable_lpips_spatial_fn", return_value=mock_lpips),
                mock.patch.object(S, "build_mhss_selector", return_value=stub_nf),
            ):
                res_nf = S.run_overfit_16_crops_sanity(
                    items,
                    pool_name="C3",
                    device="cpu",
                    dry_run_mock=True,
                    margin_px=8,
                    n_warmup_steps=1,
                    n_main_steps=1,
                    seed=42,
                    microbatch_size=1,
                )
            self.assertIsNone(res_nf["max_abs_conv_act"])
            self.assertTrue(res_nf["max_abs_conv_act_nonfinite"])
            self.assertFalse(res_nf["checks"]["conv_act_finite_ok"])
            self.assertFalse(res_nf["passed"])
            self.assertEqual(len(stub_nf.probe_conv._forward_hooks), 0)
            json.dumps(res_nf, allow_nan=False)

        stub_fin = _make_conv_probe_stub(None)
        with (
            mock.patch.object(S, "build_differentiable_lpips_spatial_fn", return_value=mock_lpips),
            mock.patch.object(S, "build_mhss_selector", return_value=stub_fin),
        ):
            res_fin = S.run_overfit_16_crops_sanity(
                items,
                pool_name="C3",
                device="cpu",
                dry_run_mock=True,
                margin_px=8,
                n_warmup_steps=1,
                n_main_steps=1,
                seed=42,
                microbatch_size=1,
            )
        self.assertFalse(res_fin["max_abs_conv_act_nonfinite"])
        self.assertIsNotNone(res_fin["max_abs_conv_act"])
        self.assertGreater(float(res_fin["max_abs_conv_act"]), 0.0)
        json.dumps(res_fin, allow_nan=False)

        # (b) Uji #662: simulasi AMP GradScaler yang melewati (skip) 2/4 langkah warm-up & 2/5 langkah main
        class _FakeGradScaler:
            def __init__(self, skip_step_indices: set) -> None:
                self._skip = set(skip_step_indices)
                self._call_idx = 0

            def scale(self, loss: torch.Tensor) -> torch.Tensor:
                return loss

            def unscale_(self, optimizer: Any) -> None:
                _ = optimizer

            def step(self, optimizer: Any) -> None:
                self._call_idx += 1
                if self._call_idx not in self._skip:
                    optimizer.step()

            def update(self) -> None:
                pass

        # Total 4 warm-up (panggilan 1..4 -> skip 1, 3 -> 2 aktual, 2 skip)
        # + 5 main (panggilan 5..9 -> skip 5, 8 -> 3 aktual, 2 skip)
        fake_scaler = _FakeGradScaler({1, 3, 5, 8})
        stub_sc = _make_conv_probe_stub(None)
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = Path(tmpdir) / "overfit_amp_skip.pt"
            with (
                mock.patch.object(S, "build_differentiable_lpips_spatial_fn", return_value=mock_lpips),
                mock.patch.object(S, "build_mhss_selector", return_value=stub_sc),
                mock.patch.object(S, "_build_amp_grad_scaler", return_value=fake_scaler),
            ):
                res_sc = S.run_overfit_16_crops_sanity(
                    items,
                    pool_name="C3",
                    device="cpu",
                    dry_run_mock=True,
                    margin_px=8,
                    n_warmup_steps=4,
                    n_main_steps=5,
                    seed=42,
                    microbatch_size=1,
                    save_state_path=save_path,
                )

            self.assertEqual(res_sc["n_warmup_steps_executed"], 4)
            self.assertEqual(res_sc["n_main_steps_executed"], 5)
            self.assertEqual(res_sc["actual_opt_steps_warmup"], 2)
            self.assertEqual(res_sc["actual_opt_steps_main"], 3)
            self.assertEqual(res_sc["amp_skipped_steps_warmup"], 2)
            self.assertEqual(res_sc["amp_skipped_steps_main"], 2)
            self.assertEqual(res_sc["amp_skipped_steps"], 4)
            json.dumps(res_sc, allow_nan=False)

            loaded_sc = torch.load(str(save_path), map_location="cpu", weights_only=True)
            self.assertEqual(int(loaded_sc["actual_opt_steps_warmup"]), 2)
            self.assertEqual(int(loaded_sc["actual_opt_steps_main"]), 3)
            self.assertEqual(int(loaded_sc["amp_skipped_steps_warmup"]), 2)
            self.assertEqual(int(loaded_sc["amp_skipped_steps_main"]), 2)
            self.assertEqual(int(loaded_sc["amp_skipped_steps"]), 4)
            self.assertIsNotNone(loaded_sc["max_abs_conv_act"])
            self.assertIs(loaded_sc["max_abs_conv_act_nonfinite"], False)
            self.assertTrue(res_sc["checks"]["conv_act_finite_ok"])
            self.assertTrue(res_sc["checks"]["opt_steps_ok"])

        # (c) Uji #663 Rev 3: jika semua langkah warm-up atau semua langkah main di-skip (actual_opt_steps == 0)
        #     -> opt_steps_ok=False DAN passed=False!
        for skip_set, exp_w, exp_m in (
            ({1, 2}, 0, 2),      # 0/2 warm-up aktual -> opt_steps_ok=False, passed=False
            ({3, 4}, 2, 0),      # 0/2 main aktual -> opt_steps_ok=False, passed=False
        ):
            fake_zero = _FakeGradScaler(skip_set)
            stub_z = _make_conv_probe_stub(None)
            with (
                mock.patch.object(S, "build_differentiable_lpips_spatial_fn", return_value=mock_lpips),
                mock.patch.object(S, "build_mhss_selector", return_value=stub_z),
                mock.patch.object(S, "_build_amp_grad_scaler", return_value=fake_zero),
            ):
                res_z = S.run_overfit_16_crops_sanity(
                    items,
                    pool_name="C3",
                    device="cpu",
                    dry_run_mock=True,
                    margin_px=8,
                    n_warmup_steps=2,
                    n_main_steps=2,
                    seed=42,
                    microbatch_size=1,
                )
            self.assertEqual(res_z["actual_opt_steps_warmup"], exp_w)
            self.assertEqual(res_z["actual_opt_steps_main"], exp_m)
            self.assertFalse(res_z["checks"]["opt_steps_ok"])
            self.assertFalse(res_z["passed"])
            json.dumps(res_z, allow_nan=False)

        # (d) Uji non-finite conv juga tersimpan eksplisit ke payload .pt (max_abs_conv_act=None, nonfinite=True)
        stub_nf_pt = _make_conv_probe_stub(float("inf"))
        with tempfile.TemporaryDirectory() as tmpdir:
            nf_path = Path(tmpdir) / "overfit_nonfinite.pt"
            with (
                mock.patch.object(S, "build_differentiable_lpips_spatial_fn", return_value=mock_lpips),
                mock.patch.object(S, "build_mhss_selector", return_value=stub_nf_pt),
            ):
                res_nf_pt = S.run_overfit_16_crops_sanity(
                    items,
                    pool_name="C3",
                    device="cpu",
                    dry_run_mock=False,
                    margin_px=8,
                    n_warmup_steps=1,
                    n_main_steps=1,
                    seed=42,
                    microbatch_size=1,
                    save_state_path=nf_path,
                )
            self.assertFalse(res_nf_pt["checks"]["conv_act_finite_ok"])
            self.assertFalse(res_nf_pt["passed"])
            loaded_nf = torch.load(str(nf_path), map_location="cpu", weights_only=True)
            self.assertIsNone(loaded_nf["max_abs_conv_act"])
            self.assertIs(loaded_nf["max_abs_conv_act_nonfinite"], True)


if __name__ == "__main__":
    unittest.main()
