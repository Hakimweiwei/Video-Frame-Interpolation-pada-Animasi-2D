"""
tests/test_losses_wf32.py — Unit test paket B (#443, WF #32) untuk `scripts/anime_v3/losses_v3.py`.

Cakupan wajib (CPU-only, 0 GPU, 0 LPIPS):
  1. Invarian modul: `torch_on_import == False`, `0` AST `assert` produksi, `0` LPIPS,
     `DEFAULT_W_CLEAN_FLOW_ANCHOR == 0.0` terdaftar di `__all__`.
  2. Default bit-identik WF #31 saat `w_clean_flow_anchor == 0.0`.
  3. Formula Charbonnier-EPE 2-arah FP32 (`sqrt(du^2 + dv^2 + eps^2) - eps`),
     `loss == 0.0` & `grad == 0.0` saat identik, dan akurasi terhadap input FP16.
  4. Gradien tepat `0.0` pada piksel damaged (`clean_mask <= 0.5`) dan non-nol pada clean
     (full-res & half-res nearest upsample).
  5. `clean_mask` kosong (`denom == 0`) menghasilkan loss finite `0.0` + gradien finite `0.0`.
  6. Kesetaraan akumulasi microbatch == batch efektif (`B=4` vs `2x2` & `4x1`, termasuk microbatch 0-clean).
  7. Seluruh kasus negatif fail-closed `ValueError` pada `compute_anime_v3_losses`
     dan `apply_anime_v3_augmentation`.
"""

from __future__ import annotations

import ast
import math
import os
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LOSSES_PATH = ROOT / "scripts" / "anime_v3" / "losses_v3.py"


def _make_synthetic_aux_and_batch(
    *,
    b: int = 2,
    h: int = 32,
    w: int = 32,
    half_res_clean: bool = False,
    seed: int = 42,
    include_base_flow: bool = True,
    base_flow_dtype: Any = None,
    identical_flow: bool = False,
    clean_mask_override: Optional[Any] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    import torch

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    pred = torch.rand((b, 3, h, w), generator=gen, dtype=torch.float32).requires_grad_(True)
    gt = torch.rand((b, 3, h, w), generator=gen, dtype=torch.float32)
    base_s10 = torch.rand((b, 3, h, w), generator=gen, dtype=torch.float32)

    flow_final = (torch.randn((b, 4, h, w), generator=gen, dtype=torch.float32) * 3.0).requires_grad_(True)

    if clean_mask_override is not None:
        cm = clean_mask_override.clone()
    else:
        cm_h, cm_w = (h // 2, w // 2) if half_res_clean else (h, w)
        cm = torch.zeros((b, 1, cm_h, cm_w), dtype=torch.float32)
        cm[:, :, : cm_h // 2, :] = 1.0

    tf0 = torch.randn((b, 2, h // 2, w // 2), generator=gen, dtype=torch.float32)
    tf1 = torch.randn((b, 2, h // 2, w // 2), generator=gen, dtype=torch.float32)
    vba = torch.ones((b, 1, h // 2, w // 2), dtype=torch.float32)
    vbc = torch.ones((b, 1, h // 2, w // 2), dtype=torch.float32)

    vis4 = torch.randn((b, 2, h, w), generator=gen, dtype=torch.float32).requires_grad_(True)
    vis_target = torch.randint(0, 2, (b, 2, h, w), generator=gen).float()
    vis_valid = torch.ones((b, 2, h, w), dtype=torch.float32)

    aux: Dict[str, Any] = {
        "pred": pred,
        "flow_list": [flow_final],
        "vis_logits": {"vis4": vis4},
    }
    batch: Dict[str, Any] = {
        "gt": gt,
        "base_s10": base_s10,
        "clean_mask": cm,
        "teacher_flow_t0": tf0,
        "teacher_flow_t1": tf1,
        "valid_ba": vba,
        "valid_bc": vbc,
        "vis_target": vis_target,
        "vis_valid": vis_valid,
    }
    if include_base_flow:
        dt = torch.float32 if base_flow_dtype is None else base_flow_dtype
        if identical_flow:
            bf0 = flow_final[:, 0:2].detach().to(dtype=dt).clone()
            bf1 = flow_final[:, 2:4].detach().to(dtype=dt).clone()
        else:
            bf0 = (torch.randn((b, 2, h, w), generator=gen, dtype=torch.float32) * 2.0).to(dtype=dt)
            bf1 = (torch.randn((b, 2, h, w), generator=gen, dtype=torch.float32) * 2.0).to(dtype=dt)
        batch["base_flow_t0"] = bf0
        batch["base_flow_t1"] = bf1

    return aux, batch


class TestLossesWF32(unittest.TestCase):
    def test_01_static_invariants_lazy_torch_zero_assert_zero_lpips_and_all(self) -> None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        code = (
            "import sys; "
            f"sys.path.insert(0, {str(ROOT)!r}); "
            "import scripts.anime_v3.losses_v3 as m; "
            "print('TORCH=' + str('torch' in sys.modules)); "
            "print('LPIPS=' + str('lpips' in sys.modules)); "
            "print('DEFAULT=' + repr(m.DEFAULT_W_CLEAN_FLOW_ANCHOR)); "
            "print('IN_ALL=' + str('DEFAULT_W_CLEAN_FLOW_ANCHOR' in m.__all__))"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        lines = dict(line.split("=", 1) for line in proc.stdout.strip().splitlines() if "=" in line)
        self.assertEqual(lines.get("TORCH"), "False")
        self.assertEqual(lines.get("LPIPS"), "False")
        self.assertEqual(lines.get("DEFAULT"), "0.0")
        self.assertEqual(lines.get("IN_ALL"), "True")

        src = LOSSES_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(LOSSES_PATH))
        assert_nodes = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        self.assertEqual(assert_nodes, [], f"Ditemukan AST assert di losses_v3.py: {assert_nodes}")

        lpips_imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "lpips" in alias.name.lower():
                        lpips_imports.append((node.lineno, alias.name))
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").lower()
                if "lpips" in mod or any("lpips" in a.name.lower() for a in node.names):
                    lpips_imports.append((node.lineno, node.module))
        self.assertEqual(lpips_imports, [], f"Ditemukan impor lpips terlarang: {lpips_imports}")

    def test_02_default_zero_bit_identical_to_wf31(self) -> None:
        import torch
        from scripts.anime_v3.losses_v3 import (
            DEFAULT_W_CHARB,
            DEFAULT_W_CLEAN_ANCHOR,
            DEFAULT_W_CLEAN_FLOW_ANCHOR,
            DEFAULT_W_DISTS,
            DEFAULT_W_LAP,
            DEFAULT_W_SOBEL,
            DEFAULT_W_TEACHER_FLOW,
            DEFAULT_W_VIS_BCE,
            build_dists_loss_fn,
            compute_anime_v3_losses,
            compute_effective_batch_valid_denoms,
        )

        self.assertEqual(DEFAULT_W_CLEAN_FLOW_ANCHOR, 0.0)
        dists_fn = build_dists_loss_fn(device="cpu", dry_run_mock=True)

        aux_a, batch_a = _make_synthetic_aux_and_batch(seed=101, include_base_flow=False)
        aux_b, batch_b = _make_synthetic_aux_and_batch(seed=101, include_base_flow=False)
        aux_c, batch_c = _make_synthetic_aux_and_batch(seed=101, include_base_flow=True)

        denoms_a = compute_effective_batch_valid_denoms(batch_a)
        denoms_b = compute_effective_batch_valid_denoms(batch_b)
        denoms_c = compute_effective_batch_valid_denoms(batch_c)

        out_default = compute_anime_v3_losses(aux_a, batch_a, dists_fn=dists_fn, effective_denoms=denoms_a)
        out_zero = compute_anime_v3_losses(
            aux_b,
            batch_b,
            dists_fn=dists_fn,
            effective_denoms=denoms_b,
            w_clean_flow_anchor=0.0,
            augment_enabled=True,
        )
        out_with_bf = compute_anime_v3_losses(
            aux_c,
            batch_c,
            dists_fn=dists_fn,
            effective_denoms=denoms_c,
            w_clean_flow_anchor=0.0,
            augment_enabled=True,
        )

        self.assertIn("loss_clean_flow_anchor", out_default)
        self.assertEqual(float(out_default["loss_clean_flow_anchor"].item()), 0.0)
        self.assertEqual(float(out_zero["loss_clean_flow_anchor"].item()), 0.0)
        self.assertTrue(torch.equal(out_default["total_loss"], out_zero["total_loss"]))
        self.assertTrue(torch.equal(out_default["total_loss"], out_with_bf["total_loss"]))

        expected_wf31 = (
            DEFAULT_W_CHARB * out_default["loss_charb"]
            + DEFAULT_W_LAP * out_default["loss_lap"]
            + DEFAULT_W_SOBEL * out_default["loss_sobel"]
            + DEFAULT_W_DISTS * out_default["loss_dists"]
            + DEFAULT_W_CLEAN_ANCHOR * out_default["loss_clean_anchor"]
            + DEFAULT_W_TEACHER_FLOW * out_default["loss_teacher_flow"]
            + DEFAULT_W_VIS_BCE * out_default["loss_vis_bce"]
        )
        self.assertTrue(torch.equal(out_default["total_loss"], expected_wf31))

        out_default["total_loss"].backward()
        out_zero["total_loss"].backward()
        out_with_bf["total_loss"].backward()
        self.assertTrue(torch.equal(aux_a["pred"].grad, aux_b["pred"].grad))
        self.assertTrue(torch.equal(aux_a["pred"].grad, aux_c["pred"].grad))
        self.assertTrue(torch.equal(aux_a["flow_list"][0].grad, aux_b["flow_list"][0].grad))
        self.assertTrue(torch.equal(aux_a["flow_list"][0].grad, aux_c["flow_list"][0].grad))

    def test_03_identical_flow_zero_loss_zero_grad_and_exact_charb_epe_formula(self) -> None:
        import torch
        from scripts.anime_v3.losses_v3 import (
            compute_anime_v3_losses,
            compute_effective_batch_valid_denoms,
        )

        # Case A: identical flow -> loss == 0.0 and grad == 0.0
        aux_id, batch_id = _make_synthetic_aux_and_batch(seed=202, identical_flow=True)
        denoms_id = compute_effective_batch_valid_denoms(batch_id)
        out_id = compute_anime_v3_losses(
            aux_id,
            batch_id,
            effective_denoms=denoms_id,
            w_charb=0.0,
            w_lap=0.0,
            w_sobel=0.0,
            w_dists=0.0,
            w_clean_anchor=0.0,
            w_clean_flow_anchor=0.05,
            w_teacher_flow=0.0,
            w_vis_bce=0.0,
        )
        self.assertEqual(float(out_id["loss_clean_flow_anchor"].item()), 0.0)
        self.assertEqual(float(out_id["total_loss"].item()), 0.0)
        out_id["total_loss"].backward()
        self.assertIsNotNone(aux_id["flow_list"][0].grad)
        self.assertEqual(float(aux_id["flow_list"][0].grad.abs().max().item()), 0.0)

        # Case B: known FP16 base_flow -> exact FP32 Charbonnier-EPE formula
        eps = 1e-3
        aux_f, batch_f = _make_synthetic_aux_and_batch(
            seed=203,
            base_flow_dtype=torch.float16,
            half_res_clean=True,
        )
        denoms_f = compute_effective_batch_valid_denoms(batch_f)
        out_f = compute_anime_v3_losses(
            aux_f,
            batch_f,
            effective_denoms=denoms_f,
            w_charb=0.0,
            w_lap=0.0,
            w_sobel=0.0,
            w_dists=0.0,
            w_clean_anchor=0.0,
            w_clean_flow_anchor=0.05,
            w_teacher_flow=0.0,
            w_vis_bce=0.0,
            charb_eps=eps,
        )
        self.assertEqual(out_f["loss_clean_flow_anchor"].dtype, torch.float32)

        pf = aux_f["flow_list"][0].detach().float()
        bf0 = batch_f["base_flow_t0"].detach().float()
        bf1 = batch_f["base_flow_t1"].detach().float()
        cm_full = torch.nn.functional.interpolate(batch_f["clean_mask"].float(), size=pf.shape[-2:], mode="nearest")
        m = (cm_full > 0.5).float()
        du0, dv0 = pf[:, 0:1] - bf0[:, 0:1], pf[:, 1:2] - bf0[:, 1:2]
        du1, dv1 = pf[:, 2:3] - bf1[:, 0:1], pf[:, 3:4] - bf1[:, 1:2]
        epe0 = torch.sqrt(du0 * du0 + dv0 * dv0 + eps * eps) - eps
        epe1 = torch.sqrt(du1 * du1 + dv1 * dv1 + eps * eps) - eps
        expected_val = float((0.5 * (epe0 + epe1) * m).sum().item() / denoms_f["clean_mask"])

        self.assertAlmostEqual(float(out_f["loss_clean_flow_anchor"].item()), expected_val, places=6)
        self.assertAlmostEqual(float(out_f["total_loss"].item()), 0.05 * expected_val, places=6)

    def test_04_zero_grad_on_damaged_and_nonzero_on_clean(self) -> None:
        import torch
        from scripts.anime_v3.losses_v3 import (
            compute_anime_v3_losses,
            compute_effective_batch_valid_denoms,
        )

        for half_res in (False, True):
            aux, batch = _make_synthetic_aux_and_batch(seed=303, half_res_clean=half_res)
            batch["base_flow_t0"] = batch["base_flow_t0"].clone().requires_grad_(True)
            batch["base_flow_t1"] = batch["base_flow_t1"].clone().requires_grad_(True)
            denoms = compute_effective_batch_valid_denoms(batch)

            out = compute_anime_v3_losses(
                aux,
                batch,
                effective_denoms=denoms,
                w_charb=0.0,
                w_lap=0.0,
                w_sobel=0.0,
                w_dists=0.0,
                w_clean_anchor=0.0,
                w_clean_flow_anchor=0.1,
                w_teacher_flow=0.0,
                w_vis_bce=0.0,
            )
            out["total_loss"].backward()

            grad = aux["flow_list"][0].grad
            self.assertIsNotNone(grad)
            self.assertTrue(bool(torch.isfinite(grad).all().item()))
            cm_full = torch.nn.functional.interpolate(
                batch["clean_mask"].float(),
                size=grad.shape[-2:],
                mode="nearest",
            )
            damaged_sel = (cm_full <= 0.5).expand_as(grad)
            clean_sel = (cm_full > 0.5).expand_as(grad)

            self.assertEqual(float(grad[damaged_sel].abs().max().item()), 0.0)
            self.assertGreater(float(grad[clean_sel].abs().max().item()), 0.0)
            # Target base_flow harus detached (tidak menerima gradien)
            self.assertIsNone(batch["base_flow_t0"].grad)
            self.assertIsNone(batch["base_flow_t1"].grad)

    def test_05_empty_clean_mask_returns_finite_zero_and_zero_grad(self) -> None:
        import torch
        from scripts.anime_v3.losses_v3 import (
            compute_anime_v3_losses,
            compute_effective_batch_valid_denoms,
        )

        empty_cm = torch.zeros((2, 1, 16, 16), dtype=torch.float32)
        aux, batch = _make_synthetic_aux_and_batch(seed=404, clean_mask_override=empty_cm)
        denoms = compute_effective_batch_valid_denoms(batch)
        self.assertEqual(denoms["clean_mask"], 0.0)

        out = compute_anime_v3_losses(
            aux,
            batch,
            effective_denoms=denoms,
            w_charb=0.0,
            w_lap=0.0,
            w_sobel=0.0,
            w_dists=0.0,
            w_clean_anchor=0.0,
            w_clean_flow_anchor=0.05,
            w_teacher_flow=0.0,
            w_vis_bce=0.0,
        )
        loss_cfa = out["loss_clean_flow_anchor"]
        self.assertTrue(math.isfinite(float(loss_cfa.item())))
        self.assertEqual(float(loss_cfa.item()), 0.0)
        self.assertTrue(loss_cfa.requires_grad)

        out["total_loss"].backward()
        grad = aux["flow_list"][0].grad
        self.assertIsNotNone(grad)
        self.assertTrue(bool(torch.isfinite(grad).all().item()))
        self.assertEqual(float(grad.abs().max().item()), 0.0)

    def test_06_microbatch_accumulation_equals_effective_batch(self) -> None:
        import torch
        from scripts.anime_v3.losses_v3 import (
            build_dists_loss_fn,
            compute_anime_v3_losses,
            compute_effective_batch_valid_denoms,
        )

        b_eff, h, w = 4, 32, 32
        # Half-res clean_mask dengan variasi piksel bersih per sampel (sampel 0 seluruhnya damaged)
        cm = torch.zeros((b_eff, 1, h // 2, w // 2), dtype=torch.float32)
        cm[1, :, :4, :8] = 1.0
        cm[2, :, 4:12, :] = 1.0
        cm[3, :, :, 6:] = 1.0

        aux_full, batch_full = _make_synthetic_aux_and_batch(
            b=b_eff,
            h=h,
            w=w,
            seed=505,
            clean_mask_override=cm,
            base_flow_dtype=torch.float16,
        )
        denoms = compute_effective_batch_valid_denoms(batch_full)
        dists_fn = build_dists_loss_fn(device="cpu", dry_run_mock=True)

        out_full = compute_anime_v3_losses(
            aux_full,
            batch_full,
            dists_fn=dists_fn,
            effective_denoms=denoms,
            microbatch_weight=1.0,
            w_clean_flow_anchor=0.05,
        )
        out_full["total_loss"].backward()
        ref_cfa = float(out_full["loss_clean_flow_anchor"].item())
        ref_total = float(out_full["total_loss"].item())
        ref_flow_grad = aux_full["flow_list"][0].grad.detach().clone()
        ref_pred_grad = aux_full["pred"].grad.detach().clone()

        for mb_size in (2, 1):
            acc_cfa = 0.0
            acc_total = 0.0
            flow_grads = []
            pred_grads = []
            for start in range(0, b_eff, mb_size):
                end = start + mb_size
                pred_mb = aux_full["pred"][start:end].detach().clone().requires_grad_(True)
                flow_mb = aux_full["flow_list"][0][start:end].detach().clone().requires_grad_(True)
                vis4_mb = aux_full["vis_logits"]["vis4"][start:end].detach().clone().requires_grad_(True)
                aux_mb = {"pred": pred_mb, "flow_list": [flow_mb], "vis_logits": {"vis4": vis4_mb}}
                batch_mb = {k: v[start:end].detach().clone() for k, v in batch_full.items()}
                out_mb = compute_anime_v3_losses(
                    aux_mb,
                    batch_mb,
                    dists_fn=dists_fn,
                    effective_denoms=denoms,
                    microbatch_weight=float(end - start) / float(b_eff),
                    w_clean_flow_anchor=0.05,
                )
                out_mb["total_loss"].backward()
                acc_cfa += float(out_mb["loss_clean_flow_anchor"].item())
                acc_total += float(out_mb["total_loss"].item())
                flow_grads.append(flow_mb.grad.detach().clone())
                pred_grads.append(pred_mb.grad.detach().clone())

            cat_flow_grad = torch.cat(flow_grads, dim=0)
            cat_pred_grad = torch.cat(pred_grads, dim=0)
            self.assertAlmostEqual(acc_cfa, ref_cfa, places=6)
            self.assertAlmostEqual(acc_total, ref_total, places=6)
            self.assertLessEqual(float((cat_flow_grad - ref_flow_grad).abs().max().item()), 1e-6)
            self.assertLessEqual(float((cat_pred_grad - ref_pred_grad).abs().max().item()), 1e-6)

    def test_07_fail_closed_negative_cases_compute_losses(self) -> None:
        import torch
        from scripts.anime_v3.losses_v3 import (
            compute_anime_v3_losses,
            compute_effective_batch_valid_denoms,
        )

        # 1) Invalid w_clean_flow_anchor (bool, <0, NaN, Inf, -Inf, string)
        for bad_w in (True, False, np.bool_(True), -1e-4, float("nan"), float("inf"), float("-inf"), "bad"):
            aux, batch = _make_synthetic_aux_and_batch(seed=601)
            with self.subTest(bad_w=bad_w):
                with self.assertRaises(ValueError):
                    compute_anime_v3_losses(aux, batch, w_clean_flow_anchor=bad_w)  # type: ignore[arg-type]

        # 2) Invalid augment_enabled type & conflict with w_clean_flow_anchor > 0
        aux, batch = _make_synthetic_aux_and_batch(seed=602)
        with self.assertRaises(ValueError):
            compute_anime_v3_losses(aux, batch, w_clean_flow_anchor=0.0, augment_enabled="false")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            compute_anime_v3_losses(aux, batch, w_clean_flow_anchor=0.05, augment_enabled=True)

        # 3) Invalid charb_eps when w_clean_flow_anchor > 0
        for bad_eps in (0.0, -1e-3, float("nan"), float("inf"), True):
            aux, batch = _make_synthetic_aux_and_batch(seed=603)
            with self.subTest(bad_eps=bad_eps):
                with self.assertRaises(ValueError):
                    compute_anime_v3_losses(aux, batch, w_clean_flow_anchor=0.05, charb_eps=bad_eps)  # type: ignore[arg-type]

        # 4) Missing base_flow_t0, base_flow_t1, clean_mask
        for missing_key in ("base_flow_t0", "base_flow_t1", "clean_mask"):
            aux, batch = _make_synthetic_aux_and_batch(seed=604)
            del batch[missing_key]
            with self.subTest(missing_key=missing_key):
                with self.assertRaises(ValueError):
                    compute_anime_v3_losses(aux, batch, w_clean_flow_anchor=0.05)

            aux2, batch2 = _make_synthetic_aux_and_batch(seed=604)
            batch2[missing_key] = None
            with self.subTest(none_key=missing_key):
                with self.assertRaises(ValueError):
                    compute_anime_v3_losses(aux2, batch2, w_clean_flow_anchor=0.05)

        # 5) Missing/empty/non-tensor/wrong-shape/non-finite flow_list[-1]
        for bad_fl in (None, [], [None], [np.zeros((2, 4, 32, 32), dtype=np.float32)]):
            aux, batch = _make_synthetic_aux_and_batch(seed=605)
            aux["flow_list"] = bad_fl
            with self.subTest(bad_fl=type(bad_fl).__name__):
                with self.assertRaises(ValueError):
                    compute_anime_v3_losses(aux, batch, w_clean_flow_anchor=0.05)

        for bad_flow_shape in ((2, 2, 32, 32), (1, 4, 32, 32), (2, 4, 16, 16), (4, 32, 32)):
            aux, batch = _make_synthetic_aux_and_batch(seed=606)
            aux["flow_list"] = [torch.zeros(bad_flow_shape, dtype=torch.float32)]
            with self.subTest(bad_flow_shape=bad_flow_shape):
                with self.assertRaises(ValueError):
                    compute_anime_v3_losses(aux, batch, w_clean_flow_anchor=0.05)

        for bad_val in (float("nan"), float("inf")):
            aux, batch = _make_synthetic_aux_and_batch(seed=607)
            fl = aux["flow_list"][0].detach().clone()
            fl[0, 0, 0, 0] = bad_val
            aux["flow_list"] = [fl]
            with self.subTest(flow_nonfinite=bad_val):
                with self.assertRaises(ValueError):
                    compute_anime_v3_losses(aux, batch, w_clean_flow_anchor=0.05)

        # 6) Wrong shape or non-finite base_flow_t0 / base_flow_t1 / clean_mask
        for key in ("base_flow_t0", "base_flow_t1"):
            for bad_shape in ((2, 4, 32, 32), (1, 2, 32, 32), (2, 2, 16, 16), (2, 32, 32)):
                aux, batch = _make_synthetic_aux_and_batch(seed=608)
                batch[key] = torch.zeros(bad_shape, dtype=torch.float32)
                with self.subTest(key=key, bad_shape=bad_shape):
                    with self.assertRaises(ValueError):
                        compute_anime_v3_losses(aux, batch, w_clean_flow_anchor=0.05)

            for bad_val in (float("nan"), float("inf")):
                aux, batch = _make_synthetic_aux_and_batch(seed=609)
                batch[key][0, 0, 1, 1] = bad_val
                with self.subTest(key=key, bad_val=bad_val):
                    with self.assertRaises(ValueError):
                        compute_anime_v3_losses(aux, batch, w_clean_flow_anchor=0.05)

            aux, batch = _make_synthetic_aux_and_batch(seed=610)
            batch[key] = np.zeros((2, 2, 32, 32), dtype=np.float32)
            with self.subTest(key=key, non_tensor=True):
                with self.assertRaises(ValueError):
                    compute_anime_v3_losses(aux, batch, w_clean_flow_anchor=0.05)

        for bad_cm in (
            torch.zeros((1, 1, 32, 32), dtype=torch.float32),
            torch.zeros((2, 2, 32, 32), dtype=torch.float32),
            torch.zeros((2, 32, 32), dtype=torch.float32),
            torch.full((2, 1, 32, 32), float("nan"), dtype=torch.float32),
            np.ones((2, 1, 32, 32), dtype=np.float32),
        ):
            aux, batch = _make_synthetic_aux_and_batch(seed=611)
            batch["clean_mask"] = bad_cm
            with self.subTest(bad_cm=getattr(bad_cm, "shape", type(bad_cm))):
                with self.assertRaises(ValueError):
                    compute_anime_v3_losses(aux, batch, w_clean_anchor=0.0, w_clean_flow_anchor=0.05)

        # 7) clean_mask_hw mismatch / invalid effective_denoms["clean_mask"]
        aux, batch = _make_synthetic_aux_and_batch(seed=612)
        denoms = compute_effective_batch_valid_denoms(batch)
        bad_denoms_hw = dict(denoms, clean_mask_hw=(16, 16))
        with self.assertRaises(ValueError):
            compute_anime_v3_losses(aux, batch, effective_denoms=bad_denoms_hw, w_clean_anchor=0.0, w_clean_flow_anchor=0.05)

        for bad_denom_val in (True, -1.0, float("nan"), float("inf")):
            bad_denoms = dict(denoms, clean_mask=bad_denom_val)
            with self.subTest(bad_denom_val=bad_denom_val):
                with self.assertRaises(ValueError):
                    compute_anime_v3_losses(
                        aux,
                        batch,
                        effective_denoms=bad_denoms,
                        w_clean_anchor=0.0,
                        w_clean_flow_anchor=0.05,
                    )

    def test_08_apply_augmentation_rejects_flags_with_base_flow(self) -> None:
        from scripts.anime_v3.losses_v3 import apply_anime_v3_augmentation

        base_sample = {
            "img0": np.zeros((3, 16, 16), dtype=np.float32),
            "img1": np.ones((3, 16, 16), dtype=np.float32),
            "gt": np.full((3, 16, 16), 0.5, dtype=np.float32),
            "teacher_flow_t0": np.ones((2, 8, 8), dtype=np.float32),
            "teacher_flow_t1": -np.ones((2, 8, 8), dtype=np.float32),
        }
        bf0 = np.full((2, 16, 16), 1.5, dtype=np.float32)
        bf1 = np.full((2, 16, 16), -2.5, dtype=np.float32)

        # Tanpa base_flow (atau None), augmentasi tetap bekerja normal
        res_ok_absent = apply_anime_v3_augmentation(base_sample, hflip=True, vflip=True, time_reverse=True)
        self.assertIn("img0", res_ok_absent)
        sample_none = dict(base_sample, base_flow_t0=None, base_flow_t1=None)
        res_ok_none = apply_anime_v3_augmentation(sample_none, hflip=True)
        self.assertIn("img0", res_ok_none)

        # Dengan base_flow tetapi semua flag False -> no-op aman
        sample_both = dict(base_sample, base_flow_t0=bf0, base_flow_t1=bf1)
        res_noop = apply_anime_v3_augmentation(sample_both, hflip=False, vflip=False, time_reverse=False)
        self.assertTrue(np.array_equal(res_noop["base_flow_t0"], bf0))
        self.assertTrue(np.array_equal(res_noop["base_flow_t1"], bf1))

        # Salah satu atau kedua base_flow ada + salah satu flag aktif -> ValueError
        variants = (
            ("both", dict(base_sample, base_flow_t0=bf0, base_flow_t1=bf1)),
            ("t0_only", dict(base_sample, base_flow_t0=bf0)),
            ("t1_only", dict(base_sample, base_flow_t1=bf1)),
        )
        flag_combos = (
            {"hflip": True, "vflip": False, "time_reverse": False},
            {"hflip": False, "vflip": True, "time_reverse": False},
            {"hflip": False, "vflip": False, "time_reverse": True},
            {"hflip": True, "vflip": True, "time_reverse": True},
        )
        for vname, s_dict in variants:
            for flags in flag_combos:
                with self.subTest(variant=vname, **flags):
                    with self.assertRaises(ValueError):
                        apply_anime_v3_augmentation(s_dict, **flags)


if __name__ == "__main__":
    unittest.main()
