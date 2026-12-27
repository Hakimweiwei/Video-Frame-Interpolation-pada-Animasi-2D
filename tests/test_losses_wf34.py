"""
tests/test_losses_wf34.py — Unit test Paket B (#465, WF #34) untuk:
  - `scripts/anime_v3/clean_mask_v2.py` (`use_dark_ridge`, kalibrasi `min_ref_dmg_recall` & `fail_on_infeasible`)
  - `scripts/anime_v3/losses_v3.py` (`compute_gate_loss` mode `region_balanced` + hinge + microbatch parity,
    `compute_anime_v3_losses(..., teacher_use_twin_flow=True)`)

Cakupan wajib (CPU-only, 0 GPU, 0 LPIPS, 0 dev_unseen).
"""

from __future__ import annotations

import ast
import math
import os
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Dict

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CLEAN_MASK_V2_PATH = ROOT / "scripts" / "anime_v3" / "clean_mask_v2.py"
LOSSES_PATH = ROOT / "scripts" / "anime_v3" / "losses_v3.py"


def _make_anime_cel_crop(seed: int = 3401, h: int = 64, w: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Buat crop cel anime sintetis (latar terang + garis tinta gelap 1-2px + blok rusak + ref_damaged)."""
    rng = np.random.default_rng(seed)
    gt = np.full((3, h, w), 0.85, dtype=np.float32)
    # Garis tinta gelap 1px & 2px (akan terdeteksi dark-ridge 11x11)
    gt[:, 14, 6 : w - 6] = 0.06
    gt[:, 6 : h - 6, 18:20] = 0.08
    gt[:, 30, 8 : w - 8] = 0.10
    # Area warna cel sedang
    gt[:, 40:58, 36:56] = 0.50

    pred = gt.copy()
    # Blok rusak nyata di (38:56, 36:54) + sedikit noise di area rusak
    pred[:, 38:56, 36:54] = np.clip(rng.uniform(0.0, 1.0, size=(3, 18, 18)), 0.0, 1.0).astype(np.float32)

    ref_damaged = np.zeros((1, h, w), dtype=np.float32)
    ref_damaged[:, 38:56, 36:54] = 1.0
    return pred, gt, ref_damaged


class TestLossesWF34(unittest.TestCase):
    def test_01_static_invariants_lazy_torch_zero_assert_zero_lpips(self) -> None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        code = (
            "import sys; "
            f"sys.path.insert(0, {str(ROOT)!r}); "
            "import scripts.anime_v3.clean_mask_v2 as cm; "
            "import scripts.anime_v3.losses_v3 as lv; "
            "print('TORCH=' + str('torch' in sys.modules)); "
            "print('LPIPS=' + str('lpips' in sys.modules)); "
            "print('MODES=' + repr(lv.VALID_GATE_LOSS_MODES))"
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
        self.assertEqual(lines.get("MODES"), "('pixel_weighted', 'region_balanced')")

        for path in (CLEAN_MASK_V2_PATH, LOSSES_PATH):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            self.assertEqual(asserts, [], f"AST assert di {path.name}: {asserts}")

    def test_02_clean_mask_v2_dark_ridge_parity_and_exact_eval_line_match(self) -> None:
        import torch
        from scripts.anime_v3.clean_mask_v2 import (
            compute_clean_mask_v2_numpy,
            compute_clean_mask_v2_torch,
        )
        from scripts.precheck_v3.metrics_g1_v3 import _extract_anime_line_mask

        pred_np, gt_np, _ = _make_anime_cel_crop(seed=3402)
        # Default use_dark_ridge=False: tepat 5 kunci (WF #33 bit-identik)
        res_v1 = compute_clean_mask_v2_numpy(pred_np, gt_np)
        self.assertEqual(set(res_v1.keys()), {"damaged_v2", "clean_mask_v2", "clean_line_v2", "gt_line", "ssim_map"})

        # Opt-in use_dark_ridge=True: 7 kunci, parity Torch <-> NumPy <= 1e-6
        res_np = compute_clean_mask_v2_numpy(pred_np, gt_np, use_dark_ridge=True)
        res_th = compute_clean_mask_v2_torch(torch.from_numpy(pred_np), torch.from_numpy(gt_np), use_dark_ridge=True)
        exp_keys = {
            "damaged_v2",
            "clean_mask_v2",
            "clean_line_v2",
            "gt_line",
            "ssim_map",
            "eval_line",
            "clean_eval_line_v2",
        }
        self.assertEqual(set(res_np.keys()), exp_keys)
        self.assertEqual(set(res_th.keys()), exp_keys)
        for k in exp_keys:
            diff = float(np.max(np.abs(res_th[k].detach().cpu().numpy() - res_np[k])))
            self.assertLessEqual(diff, 1e-6, f"Parity dark_ridge gagal untuk {k}: max_diff={diff}")

        # Exact match terhadap `_extract_anime_line_mask(float01)` (HWC)
        gt_hwc = np.transpose(gt_np, (1, 2, 0))
        ref_eval_line = _extract_anime_line_mask(gt_hwc).astype(np.float32)
        self.assertGreater(float(ref_eval_line.sum()), 0.0)
        self.assertTrue(np.array_equal(res_np["eval_line"][0], ref_eval_line))
        self.assertTrue(np.array_equal(res_th["eval_line"][0].numpy(), ref_eval_line))

        # gt_line = Sobel | eval_line, clean_eval_line_v2 = eval_line * clean_mask_v2
        self.assertTrue(np.all(res_np["gt_line"] >= res_np["eval_line"] - 1e-7))
        self.assertTrue(np.array_equal(res_np["clean_eval_line_v2"], res_np["eval_line"] * res_np["clean_mask_v2"]))

        # Fail-closed bool validation
        with self.assertRaises(ValueError):
            compute_clean_mask_v2_numpy(pred_np, gt_np, use_dark_ridge="true")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            compute_clean_mask_v2_torch(torch.from_numpy(pred_np), torch.from_numpy(gt_np), use_dark_ridge=1)  # type: ignore[arg-type]

    def test_03_calibrate_clean_mask_v2_ds_only_dark_ridge_and_fail_on_infeasible(self) -> None:
        from scripts.anime_v3.clean_mask_v2 import calibrate_clean_mask_v2_ds_only

        samples = []
        for i in range(3):
            pred, gt, ref_dmg = _make_anime_cel_crop(seed=3410 + i)
            samples.append(
                {
                    "pred_base": pred,
                    "gt": gt,
                    "ref_damaged": ref_dmg,
                    "Series_Group_ID": "DEMON_SLAYER",
                    "clip_id": f"CLIP_DS_34_{i}",
                }
            )

        res = calibrate_clean_mask_v2_ds_only(
            samples,
            sigmas=(2.5, 3.0),
            taus=(0.65, 0.72),
            min_cln_line_recall=0.75,
            max_dmg_frac=0.25,
            use_dark_ridge=True,
            min_ref_dmg_recall=0.50,
            fail_on_infeasible=True,
        )
        sel = res["selected"]
        self.assertTrue(sel["feasible"])
        for key in ("cln_eval_line_recall", "cln_union_line_recall", "dmg_eval_line_recall", "ref_dmg_recall"):
            self.assertIn(key, sel)
            self.assertGreaterEqual(sel[key], 0.0)
            self.assertLessEqual(sel[key], 1.0)
        self.assertGreaterEqual(sel["cln_eval_line_recall"], 0.75)
        self.assertGreaterEqual(sel["ref_dmg_recall"], 0.50)
        self.assertLessEqual(sel["dmg_frac"], 0.25)

        # fail_on_infeasible=True menolak saat tidak ada kandidat feasible
        with self.assertRaises(ValueError):
            calibrate_clean_mask_v2_ds_only(
                samples,
                sigmas=(3.0,),
                taus=(0.72,),
                min_cln_line_recall=0.99,
                max_dmg_frac=0.001,
                use_dark_ridge=True,
                min_ref_dmg_recall=0.99,
                fail_on_infeasible=True,
            )

        # min_ref_dmg_recall > 0 tanpa ref_damaged -> fail-closed ValueError
        samples_no_ref = [{k: v for k, v in s.items() if k != "ref_damaged"} for s in samples]
        with self.assertRaises(ValueError):
            calibrate_clean_mask_v2_ds_only(
                samples_no_ref,
                sigmas=(3.0,),
                taus=(0.72,),
                min_ref_dmg_recall=0.5,
            )

    def test_04_compute_gate_loss_region_balanced_hinge_skip_and_microbatch_parity(self) -> None:
        import torch
        from scripts.anime_v3.losses_v3 import compute_gate_loss

        b, h, w = 4, 32, 32
        gen = torch.Generator(device="cpu")
        gen.manual_seed(3404)

        # Variasi piksel per sampel (sampel 0: 0 damaged; sampel 1-3: beragam)
        dmg = torch.zeros((b, 1, h, w), dtype=torch.float32)
        dmg[1, :, 0:4, 0:8] = 1.0   # 32 px
        dmg[2, :, 10:18, 10:18] = 1.0  # 64 px
        dmg[3, :, 20:26, 20:26] = 1.0  # 36 px

        cln_line = torch.zeros((b, 1, h, w), dtype=torch.float32)
        cln_line[:, :, 28:30, 0:16] = 1.0  # 32 px per sampel di area clean

        logits_full = torch.randn((b, 1, h, w), generator=gen, dtype=torch.float32, requires_grad=True)
        prob_full = torch.sigmoid(logits_full)

        cln_all = 1.0 - dmg
        cln_ln_all = cln_line * cln_all
        cln_nl_all = cln_all - cln_ln_all
        denoms: Dict[str, float] = {
            "dmg_px": float(dmg.sum().item()),
            "cln_nl_px": float(cln_nl_all.sum().item()),
            "cln_ln_px": float(cln_ln_all.sum().item()),
        }

        out_full = compute_gate_loss(
            logits_full,
            prob_full,
            dmg,
            cln_line,
            w_dmg=2.5,
            w_clean=1.0,
            w_clean_line=1.5,
            w_dice=0.0,
            w_tv=0.02,
            loss_mode="region_balanced",
            w_hinge=1.0,
            hinge_tau=0.08,
            gate_region_denoms=denoms,
            min_region_px=16,
            microbatch_weight=1.0,
        )
        self.assertEqual(set(out_full.keys()), {"total", "bce", "dice", "tv", "hinge"})
        self.assertEqual(float(out_full["dice"].item()), 0.0)
        self.assertGreater(float(out_full["hinge"].item()), 0.0)
        out_full["total"].backward()
        ref_grad = logits_full.grad.detach().clone()
        ref_vals = {k: float(v.item()) for k, v in out_full.items()}

        # Akumulasi microbatch (mb=2 & mb=1) wajib identik dengan full batch
        for mb_size in (2, 1):
            acc = {k: 0.0 for k in ref_vals}
            grads = []
            for start in range(0, b, mb_size):
                end = start + mb_size
                lg_mb = logits_full.detach()[start:end].clone().requires_grad_(True)
                pr_mb = torch.sigmoid(lg_mb)
                out_mb = compute_gate_loss(
                    lg_mb,
                    pr_mb,
                    dmg[start:end],
                    cln_line[start:end],
                    w_dmg=2.5,
                    w_clean=1.0,
                    w_clean_line=1.5,
                    w_dice=0.0,
                    w_tv=0.02,
                    loss_mode="region_balanced",
                    w_hinge=1.0,
                    hinge_tau=0.08,
                    gate_region_denoms=denoms,
                    min_region_px=16,
                    microbatch_weight=float(end - start) / float(b),
                )
                out_mb["total"].backward()
                for k in acc:
                    acc[k] += float(out_mb[k].item())
                grads.append(lg_mb.grad.detach().clone())

            for k in acc:
                self.assertAlmostEqual(acc[k], ref_vals[k], places=6, msg=f"mb={mb_size} key={k}")
            cat_grad = torch.cat(grads, dim=0)
            self.assertLessEqual(float((cat_grad - ref_grad).abs().max().item()), 1e-6)

        # Skip region < min_region_px (mis. cln_line hanya 4 px < 16 -> hinge=0.0 & finite)
        tiny_line = torch.zeros((1, 1, 16, 16), dtype=torch.float32)
        tiny_line[0, 0, 0, 0:4] = 1.0
        tiny_dmg = torch.zeros((1, 1, 16, 16), dtype=torch.float32)
        tiny_dmg[0, 0, 8:10, 8:10] = 1.0  # 4 px < 16 -> juga di-skip
        lg_t = torch.full((1, 1, 16, 16), 2.0, dtype=torch.float32, requires_grad=True)
        pr_t = torch.sigmoid(lg_t)
        out_tiny = compute_gate_loss(
            lg_t,
            pr_t,
            tiny_dmg,
            tiny_line,
            w_dice=0.0,
            w_tv=0.0,
            loss_mode="region_balanced",
            w_hinge=1.0,
            hinge_tau=0.08,
            min_region_px=16,
        )
        self.assertEqual(float(out_tiny["hinge"].item()), 0.0)
        self.assertTrue(math.isfinite(float(out_tiny["total"].item())))
        out_tiny["total"].backward()
        self.assertTrue(bool(torch.isfinite(lg_t.grad).all().item()))
        # Gradien di tiny_dmg & tiny_line harus 0.0 karena keduanya di-skip (< 16 px)
        self.assertEqual(float(lg_t.grad[0, 0, 8:10, 8:10].abs().max().item()), 0.0)
        self.assertEqual(float(lg_t.grad[0, 0, 0, 0:4].abs().max().item()), 0.0)

        # Hinge == 0.0 saat prob <= hinge_tau
        lg_low = torch.full((1, 1, 16, 16), -5.0, dtype=torch.float32, requires_grad=True)  # sigmoid(-5) ~ 0.0067 < 0.08
        pr_low = torch.sigmoid(lg_low)
        big_line = torch.zeros((1, 1, 16, 16), dtype=torch.float32)
        big_line[0, 0, 0:4, 0:8] = 1.0  # 32 px >= 16
        out_low = compute_gate_loss(
            lg_low,
            pr_low,
            torch.zeros((1, 1, 16, 16)),
            big_line,
            w_dice=0.0,
            w_tv=0.0,
            loss_mode="region_balanced",
            w_hinge=1.0,
            hinge_tau=0.08,
            min_region_px=16,
        )
        self.assertEqual(float(out_low["hinge"].item()), 0.0)

        # Fail-closed validation
        with self.assertRaises(ValueError):
            compute_gate_loss(lg_low.detach(), pr_low.detach(), torch.zeros((1, 1, 16, 16)), big_line, loss_mode="bad")
        with self.assertRaises(ValueError):
            compute_gate_loss(
                lg_low.detach(),
                pr_low.detach(),
                torch.zeros((1, 1, 16, 16)),
                big_line,
                loss_mode="region_balanced",
                gate_region_denoms={"dmg_px": 10.0},
            )
        with self.assertRaises(ValueError):
            compute_gate_loss(lg_low.detach(), pr_low.detach(), torch.zeros((1, 1, 16, 16)), big_line, hinge_tau=1.5)
        with self.assertRaises(ValueError):
            compute_gate_loss(lg_low.detach(), pr_low.detach(), torch.zeros((1, 1, 16, 16)), big_line, min_region_px=0)

    def test_05_compute_anime_v3_losses_teacher_use_twin_flow(self) -> None:
        import torch
        from scripts.anime_v3.losses_v3 import compute_anime_v3_losses

        b, h, w = 2, 32, 32
        gen = torch.Generator(device="cpu")
        gen.manual_seed(3405)

        pred = torch.rand((b, 3, h, w), generator=gen, dtype=torch.float32).requires_grad_(True)
        flow_final = torch.randn((b, 4, h, w), generator=gen, dtype=torch.float32).requires_grad_(True)
        flow_twin = torch.randn((b, 4, h, w), generator=gen, dtype=torch.float32).requires_grad_(True)
        vis4 = torch.randn((b, 2, h, w), generator=gen, dtype=torch.float32).requires_grad_(True)

        batch = {
            "gt": torch.rand((b, 3, h, w), generator=gen, dtype=torch.float32),
            "clean_mask": torch.zeros((b, 1, h // 2, w // 2), dtype=torch.float32),
            "teacher_flow_t0": torch.randn((b, 2, h // 2, w // 2), generator=gen, dtype=torch.float32),
            "teacher_flow_t1": torch.randn((b, 2, h // 2, w // 2), generator=gen, dtype=torch.float32),
            "valid_ba": torch.ones((b, 1, h // 2, w // 2), dtype=torch.float32),
            "valid_bc": torch.ones((b, 1, h // 2, w // 2), dtype=torch.float32),
            "vis_target": torch.ones((b, 2, h, w), dtype=torch.float32),
            "vis_valid": torch.ones((b, 2, h, w), dtype=torch.float32),
        }
        aux = {
            "pred": pred,
            "flow_list": [flow_final],
            "flow_twin": flow_twin,
            "vis_logits": {"vis4": vis4},
        }

        # teacher_use_twin_flow=True -> teacher flow grad hanya ke flow_twin, 0 ke flow_final
        out_twin = compute_anime_v3_losses(
            aux,
            batch,
            w_charb=0.0,
            w_lap=0.0,
            w_sobel=0.0,
            w_dists=0.0,
            w_clean_anchor=0.0,
            w_teacher_flow=0.05,
            w_vis_bce=0.1,
            teacher_exclude_clean=True,
            teacher_use_twin_flow=True,
        )
        out_twin["total_loss"].backward()
        self.assertIsNone(flow_final.grad)
        self.assertIsNotNone(flow_twin.grad)
        self.assertGreater(float(flow_twin.grad.abs().max().item()), 0.0)
        self.assertIsNotNone(vis4.grad)
        self.assertGreater(float(vis4.grad.abs().max().item()), 0.0)

        # Default teacher_use_twin_flow=False -> grad hanya ke flow_final, bukan flow_twin
        flow_final2 = flow_final.detach().clone().requires_grad_(True)
        flow_twin2 = flow_twin.detach().clone().requires_grad_(True)
        aux2 = {"pred": pred.detach().clone().requires_grad_(True), "flow_list": [flow_final2], "flow_twin": flow_twin2}
        out_def = compute_anime_v3_losses(
            aux2,
            batch,
            w_charb=0.0,
            w_lap=0.0,
            w_sobel=0.0,
            w_dists=0.0,
            w_clean_anchor=0.0,
            w_teacher_flow=0.05,
            w_vis_bce=0.0,
            teacher_use_twin_flow=False,
        )
        out_def["total_loss"].backward()
        self.assertIsNotNone(flow_final2.grad)
        self.assertGreater(float(flow_final2.grad.abs().max().item()), 0.0)
        self.assertIsNone(flow_twin2.grad)

        # Fail-closed validation
        with self.assertRaises(ValueError):
            compute_anime_v3_losses(aux2, batch, teacher_use_twin_flow="true")  # type: ignore[arg-type]
        bad_aux = {"pred": pred.detach(), "flow_list": [flow_final.detach()], "flow_twin": torch.zeros((b, 2, h, w))}
        with self.assertRaises(ValueError):
            compute_anime_v3_losses(bad_aux, batch, w_teacher_flow=0.05, teacher_use_twin_flow=True)


if __name__ == "__main__":
    unittest.main()
