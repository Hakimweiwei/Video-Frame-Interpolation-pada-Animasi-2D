"""
tests/test_losses_wf33.py — Unit test Paket B (#455, WF #33) untuk:
  - `scripts/anime_v3/clean_mask_v2.py`
  - tambahan WF #33 di `scripts/anime_v3/losses_v3.py`

Cakupan wajib (CPU-only, 0 GPU, 0 LPIPS, 0 dev_unseen):
  1. Invarian statis (`torch_on_import == False`, `0` AST `assert`, `0` LPIPS, `__all__`).
  2. Parity `compute_clean_mask_v2_torch` vs `compute_clean_mask_v2_numpy` <= 1e-6 + properti bebas halo.
  3. SHA-256 deterministik pada 3 crop tetap (torch == numpy, berulang stabil).
  4. `calibrate_clean_mask_v2_ds_only` (seleksi deterministik & fail-closed sterilitas DS-only).
  5. Guard numerik `teacher_flow_loss` saat `valid.sum() == 0` -> `0.0` dengan gradien finite (0 NaN/Inf).
  6. Properti & fail-closed `compute_gate_loss`.
  7. Properti & fail-closed `compute_delta_flow_clean_reg`.
"""

from __future__ import annotations

import ast
import hashlib
import math
import os
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CLEAN_MASK_V2_PATH = ROOT / "scripts" / "anime_v3" / "clean_mask_v2.py"
LOSSES_PATH = ROOT / "scripts" / "anime_v3" / "losses_v3.py"


def _make_fixed_anime_crops() -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """3 crop sintetis tetap bergaya anime (garis tajam, blok rusak, latar halus)."""
    crops: List[Tuple[str, np.ndarray, np.ndarray]] = []

    # Crop 1: latar terang + garis tipis tajam (pred geser 1 px di beberapa garis) + blok rusak di kuadran kanan bawah
    gt1 = np.full((3, 64, 64), 0.85, dtype=np.float32)
    gt1[:, 16, 6:58] = 0.05  # garis horizontal tipis 1px
    gt1[:, 6:58, 20] = 0.08  # garis vertikal tipis 1px
    gt1[:, 36:56, 36:56] = 0.25  # blok objek
    pred1 = gt1.copy()
    # Garis horizontal identik; garis vertikal geser 1 px (harus tetap terlindungi line_tol_px=1)
    pred1[:, 6:58, 20] = 0.85
    pred1[:, 6:58, 21] = 0.08
    # Blok rusak nyata (warna hancur/kontras berlawanan)
    pred1[:, 38:54, 38:54] = 0.95
    crops.append(("crop_lines_and_damage", pred1, gt1))

    # Crop 2: tekstur terstruktur acak deterministik + patch blur/corrupted lokal
    rng2 = np.random.default_rng(3302)
    gt2 = np.clip(0.5 + 0.25 * rng2.standard_normal((3, 48, 48)), 0.0, 1.0).astype(np.float32)
    gt2[:, 10:12, :] = 0.02
    pred2 = gt2.copy()
    pred2[:, 24:40, 20:38] = np.clip(1.0 - gt2[:, 24:40, 20:38], 0.0, 1.0)
    crops.append(("crop_textured_local_damage", pred2, gt2))

    # Crop 3: identik sempurna (seluruhnya clean, 0 damaged) dengan garis diagonal
    gt3 = np.full((3, 40, 40), 0.7, dtype=np.float32)
    for idx in range(4, 36):
        gt3[:, idx, idx] = 0.05
    pred3 = gt3.copy()
    crops.append(("crop_perfect_clean", pred3, gt3))

    return crops


def _hash_mask_dict_np(res: Dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for key in ("damaged_v2", "clean_mask_v2", "clean_line_v2", "gt_line", "ssim_map"):
        arr = np.ascontiguousarray(res[key], dtype=np.float32)
        h.update(key.encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        # Kuantisasi 1e-6 untuk ssim_map agar toleran rounding minor FP32 lintas backend
        if key == "ssim_map":
            q = np.round(arr * 1e5).astype(np.int64)
            h.update(q.tobytes())
        else:
            b = (arr > 0.5).astype(np.uint8)
            h.update(b.tobytes())
    return h.hexdigest()


class TestLossesWF33(unittest.TestCase):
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
            "print('CM_ALL=' + str(all(k in cm.__all__ for k in ("
            "'compute_clean_mask_v2_torch','compute_clean_mask_v2_numpy','calibrate_clean_mask_v2_ds_only')))); "
            "print('LV_ALL=' + str(all(k in lv.__all__ for k in ("
            "'compute_gate_loss','compute_delta_flow_clean_reg'))))"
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
        self.assertEqual(lines.get("CM_ALL"), "True")
        self.assertEqual(lines.get("LV_ALL"), "True")

        for path in (CLEAN_MASK_V2_PATH, LOSSES_PATH):
            src = path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(path))
            assert_nodes = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            self.assertEqual(assert_nodes, [], f"Ditemukan AST assert di {path.name}: {assert_nodes}")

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
            self.assertEqual(lpips_imports, [], f"Ditemukan impor lpips terlarang di {path.name}: {lpips_imports}")

    def test_02_clean_mask_v2_torch_vs_numpy_parity_and_properties(self) -> None:
        import torch
        from scripts.anime_v3.clean_mask_v2 import (
            compute_clean_mask_v2_numpy,
            compute_clean_mask_v2_torch,
        )

        expected_keys = {"damaged_v2", "clean_mask_v2", "clean_line_v2", "gt_line", "ssim_map"}
        for name, pred_np, gt_np in _make_fixed_anime_crops():
            with self.subTest(crop=name):
                res_np_3d = compute_clean_mask_v2_numpy(pred_np, gt_np)
                res_th_3d = compute_clean_mask_v2_torch(torch.from_numpy(pred_np), torch.from_numpy(gt_np))

                self.assertEqual(set(res_np_3d.keys()), expected_keys)
                self.assertEqual(set(res_th_3d.keys()), expected_keys)

                for k in expected_keys:
                    th_arr = res_th_3d[k].detach().cpu().numpy()
                    np_arr = res_np_3d[k]
                    self.assertEqual(th_arr.shape, np_arr.shape)
                    max_diff = float(np.max(np.abs(th_arr - np_arr)))
                    self.assertLessEqual(max_diff, 1e-6, f"Parity gagal untuk {name}/{k}: max_diff={max_diff}")

                # Cek 4D batched + uint8 input
                pred_b = np.stack([pred_np, pred_np], axis=0)
                gt_b = np.stack([gt_np, gt_np], axis=0)
                res_np_4d = compute_clean_mask_v2_numpy(pred_b, gt_b)
                res_th_4d = compute_clean_mask_v2_torch(torch.from_numpy(pred_b), torch.from_numpy(gt_b))
                for k in expected_keys:
                    max_diff_4d = float(np.max(np.abs(res_th_4d[k].numpy() - res_np_4d[k])))
                    self.assertLessEqual(max_diff_4d, 1e-6)

                pred_u8 = np.round(pred_np * 255.0).astype(np.uint8)
                gt_u8 = np.round(gt_np * 255.0).astype(np.uint8)
                res_np_u8 = compute_clean_mask_v2_numpy(pred_u8, gt_u8)
                res_th_u8 = compute_clean_mask_v2_torch(torch.from_numpy(pred_u8), torch.from_numpy(gt_u8))
                for k in expected_keys:
                    self.assertLessEqual(float(np.max(np.abs(res_th_u8[k].numpy() - res_np_u8[k]))), 1e-6)

                # Invarian komplementer & subset garis bersih
                dmg = res_np_3d["damaged_v2"]
                cln = res_np_3d["clean_mask_v2"]
                cln_line = res_np_3d["clean_line_v2"]
                gt_line = res_np_3d["gt_line"]
                self.assertTrue(np.allclose(dmg + cln, 1.0, atol=0.0))
                self.assertTrue(np.all(cln_line <= cln + 1e-7))
                self.assertTrue(np.all(cln_line <= gt_line + 1e-7))
                self.assertEqual(float(np.max(cln_line * dmg)), 0.0)

        # Properti khusus: crop_perfect_clean -> 0 damaged, semua gt_line jadi clean_line_v2
        _, pred_ok, gt_ok = _make_fixed_anime_crops()[2]
        res_ok = compute_clean_mask_v2_numpy(pred_ok, gt_ok)
        self.assertEqual(float(res_ok["damaged_v2"].sum()), 0.0)
        self.assertTrue(np.array_equal(res_ok["clean_line_v2"], res_ok["gt_line"]))
        self.assertGreater(float(res_ok["gt_line"].sum()), 0.0)

        # Properti khusus: erosi halo mengurangi fraksi damaged dibanding erode_halo_px=0
        _, pred1, gt1 = _make_fixed_anime_crops()[0]
        res_no_erode = compute_clean_mask_v2_numpy(pred1, gt1, erode_halo_px=0)
        res_erode1 = compute_clean_mask_v2_numpy(pred1, gt1, erode_halo_px=1)
        self.assertGreater(float(res_erode1["damaged_v2"].sum()), 0.0)
        self.assertLess(float(res_erode1["damaged_v2"].sum()), float(res_no_erode["damaged_v2"].sum()))

    def test_03_clean_mask_v2_deterministic_sha_on_3_fixed_crops(self) -> None:
        import torch
        from scripts.anime_v3.clean_mask_v2 import (
            compute_clean_mask_v2_numpy,
            compute_clean_mask_v2_torch,
        )

        crops = _make_fixed_anime_crops()
        for name, pred_np, gt_np in crops:
            h_np_1 = _hash_mask_dict_np(compute_clean_mask_v2_numpy(pred_np, gt_np))
            h_np_2 = _hash_mask_dict_np(compute_clean_mask_v2_numpy(pred_np, gt_np))
            th_res = compute_clean_mask_v2_torch(torch.from_numpy(pred_np), torch.from_numpy(gt_np))
            h_th_1 = _hash_mask_dict_np({k: v.detach().cpu().numpy() for k, v in th_res.items()})
            self.assertEqual(h_np_1, h_np_2, f"NumPy tidak deterministik pada {name}")
            self.assertEqual(h_np_1, h_th_1, f"SHA torch != numpy pada {name}")

    def test_04_calibrate_clean_mask_v2_ds_only_and_sterility_guards(self) -> None:
        from scripts.anime_v3.clean_mask_v2 import calibrate_clean_mask_v2_ds_only

        crops = _make_fixed_anime_crops()
        ds_samples = [
            {
                "pred_base": pred,
                "gt": gt,
                "series": "DEMON_SLAYER",
                "split": "train_ds_80",
                "clip_id": f"CLIP_DS_{i:04d}",
            }
            for i, (_, pred, gt) in enumerate(crops)
        ]

        res_a = calibrate_clean_mask_v2_ds_only(ds_samples)
        res_b = calibrate_clean_mask_v2_ds_only(ds_samples)
        self.assertEqual(res_a["selected"], res_b["selected"])
        self.assertEqual(len(res_a["grid"]), 9)
        self.assertEqual(res_a["n_samples"], 3)
        self.assertEqual(res_a["n_unique_clips"], 3)
        self.assertTrue(res_a["selected"]["feasible"])
        self.assertGreaterEqual(res_a["selected"]["cln_line_recall"], 0.75)
        self.assertLessEqual(res_a["selected"]["dmg_frac"], 0.25)

        # Fail-closed: tolak seri non-DS pada keempat kunci (`series`, `Series_Group_ID`, `series_group_id`, `Series_ID`)
        for bad_series in ("JUJUTSU_KAISEN", "AKUDAMA_DRIVE", "KATSUGEKI_TOUKEN_RANBU", "", "   "):
            for s_key in ("series", "Series_Group_ID", "series_group_id", "Series_ID"):
                bad_item = {k: v for k, v in ds_samples[0].items() if k != "series"}
                bad_item[s_key] = bad_series
                with self.subTest(s_key=s_key, bad_series=bad_series):
                    with self.assertRaises(ValueError):
                        calibrate_clean_mask_v2_ds_only([bad_item])

        # Fail-closed (#789): tolak sampel tanpa label seri sama sekali atau semua None
        unlabeled_item = {k: v for k, v in ds_samples[0].items() if k != "series"}
        with self.assertRaises(ValueError):
            calibrate_clean_mask_v2_ds_only([unlabeled_item])
        all_none_item = dict(
            unlabeled_item,
            series=None,
            Series_Group_ID=None,
            series_group_id=None,
            Series_ID=None,
        )
        with self.assertRaises(ValueError):
            calibrate_clean_mask_v2_ds_only([all_none_item])

        # Konflik antara `series="DEMON_SLAYER"` dan `Series_Group_ID="JUJUTSU_KAISEN"` wajib ditolak
        conflict_item = dict(ds_samples[0], Series_Group_ID="JUJUTSU_KAISEN")
        with self.assertRaises(ValueError):
            calibrate_clean_mask_v2_ds_only([conflict_item])

        # `Series_Group_ID="DEMON_SLAYER"` saja (format manifest nyata) diterima
        manifest_ds_samples = [
            {
                "pred_base": pred,
                "gt": gt,
                "Series_Group_ID": "DEMON_SLAYER",
                "clip_id": f"CLIP_DS_M_{i:04d}",
            }
            for i, (_, pred, gt) in enumerate(crops)
        ]
        res_manifest = calibrate_clean_mask_v2_ds_only(manifest_ds_samples)
        self.assertEqual(res_manifest["selected"], res_a["selected"])

        for bad_split in ("dev_unseen", "ctrl_seen", "hold24", "val_v3", "test"):
            bad = [dict(ds_samples[0], split=bad_split)]
            with self.subTest(bad_split=bad_split):
                with self.assertRaises(ValueError):
                    calibrate_clean_mask_v2_ds_only(bad)

        with self.assertRaises(ValueError):
            calibrate_clean_mask_v2_ds_only([])

    def test_05_teacher_flow_loss_zero_valid_returns_finite_zero_and_finite_grad(self) -> None:
        import torch
        from scripts.anime_v3.losses_v3 import (
            compute_anime_v3_losses,
            compute_effective_batch_valid_denoms,
        )

        b, h, w = 2, 32, 32
        gen = torch.Generator(device="cpu")
        gen.manual_seed(3305)

        for denom_mode in ("none", "zero_denom", "nonzero_effective_denom"):
            with self.subTest(denom_mode=denom_mode):
                pred = torch.rand((b, 3, h, w), generator=gen, dtype=torch.float32).requires_grad_(True)
                flow_final = (torch.randn((b, 4, h, w), generator=gen, dtype=torch.float32) * 5.0).requires_grad_(True)
                gt = torch.rand((b, 3, h, w), generator=gen, dtype=torch.float32)
                tf0 = torch.randn((b, 2, h // 2, w // 2), generator=gen, dtype=torch.float32) * 10.0
                tf1 = torch.randn((b, 2, h // 2, w // 2), generator=gen, dtype=torch.float32) * 10.0
                vba = torch.zeros((b, 1, h // 2, w // 2), dtype=torch.float32)
                vbc = torch.zeros((b, 1, h // 2, w // 2), dtype=torch.float32)

                aux = {"pred": pred, "flow_list": [flow_final], "vis_logits": {}}
                batch = {
                    "gt": gt,
                    "teacher_flow_t0": tf0,
                    "teacher_flow_t1": tf1,
                    "valid_ba": vba,
                    "valid_bc": vbc,
                }
                if denom_mode == "none":
                    denoms = None
                elif denom_mode == "zero_denom":
                    denoms = compute_effective_batch_valid_denoms(batch)
                    self.assertEqual(denoms["valid_ba"], 0.0)
                    self.assertEqual(denoms["valid_bc"], 0.0)
                else:
                    denoms = {"valid_ba": 128.0, "valid_bc": 128.0, "vis_valid": 0.0, "clean_mask": 0.0}

                out = compute_anime_v3_losses(
                    aux,
                    batch,
                    effective_denoms=denoms,
                    w_charb=0.0,
                    w_lap=0.0,
                    w_sobel=0.0,
                    w_dists=0.0,
                    w_clean_anchor=0.0,
                    w_teacher_flow=0.05,
                    w_vis_bce=0.0,
                )
                for key in ("loss_flow_ba", "loss_flow_bc", "loss_teacher_flow", "total_loss"):
                    val = float(out[key].item())
                    self.assertTrue(math.isfinite(val))
                    self.assertEqual(val, 0.0)
                self.assertTrue(out["loss_teacher_flow"].requires_grad)

                out["total_loss"].backward()
                grad = flow_final.grad
                self.assertIsNotNone(grad)
                self.assertTrue(bool(torch.isfinite(grad).all().item()))
                self.assertEqual(float(grad.abs().max().item()), 0.0)

    def test_06_compute_gate_loss_properties_and_fail_closed(self) -> None:
        import torch
        from scripts.anime_v3.losses_v3 import compute_gate_loss

        b, h, w = 2, 32, 32
        dmg = torch.zeros((b, 1, h, w), dtype=torch.float32)
        dmg[:, :, 16:, :] = 1.0
        cln_line = torch.zeros((b, 1, h, w), dtype=torch.float32)
        cln_line[:, :, 4:6, :] = 1.0  # baris tipis di area clean

        # 1) Cek return keys, FP32, gradien lebih kuat pada clean_line vs non-line clean
        logits = torch.zeros((b, 1, h, w), dtype=torch.float32, requires_grad=True)
        prob = torch.sigmoid(logits)
        out = compute_gate_loss(logits, prob, dmg, cln_line, w_dmg=2.0, w_clean=1.0, w_clean_line=5.0, w_dice=0.0, w_tv=0.0)
        self.assertEqual(set(out.keys()), {"total", "bce", "dice", "tv"})
        self.assertTrue(torch.equal(out["total"], out["bce"]))
        self.assertEqual(float(out["tv"].item()), 0.0)  # prob konstan 0.5 -> TV = 0

        out["total"].backward()
        g = logits.grad
        self.assertIsNotNone(g)
        self.assertTrue(bool(torch.isfinite(g).all().item()))
        # Pada logits=0: grad di clean_line harus 5x lebih besar dari grad di clean non-line (sama-sama positif)
        grad_cln_line = float(g[0, 0, 4, 0].item())
        grad_cln_nonline = float(g[0, 0, 0, 0].item())
        grad_dmg = float(g[0, 0, 20, 0].item())
        self.assertGreater(grad_cln_nonline, 0.0)
        self.assertAlmostEqual(grad_cln_line / grad_cln_nonline, 5.0, places=5)
        self.assertAlmostEqual(-grad_dmg / grad_cln_nonline, 2.0, places=5)

        # 2) Dice == 0 saat prob == dmg, TV > 0 saat prob bervariasi secara spasial
        logits_exact = torch.where(dmg > 0.5, torch.full_like(dmg, 20.0), torch.full_like(dmg, -20.0))
        prob_exact = dmg.clone()
        out_exact = compute_gate_loss(logits_exact, prob_exact, dmg, cln_line)
        self.assertAlmostEqual(float(out_exact["dice"].item()), 0.0, places=6)
        self.assertGreater(float(out_exact["tv"].item()), 0.0)

        # 3) Semua-clean (damaged_v2 == 0) + half-res logits -> finite loss & finite grad
        logits_half = torch.zeros((b, 1, h // 2, w // 2), dtype=torch.float32, requires_grad=True)
        prob_half = torch.sigmoid(logits_half)
        all_clean_dmg = torch.zeros((b, 1, h, w), dtype=torch.float32)
        out_all_clean = compute_gate_loss(logits_half, prob_half, all_clean_dmg, cln_line)
        self.assertTrue(math.isfinite(float(out_all_clean["total"].item())))
        out_all_clean["total"].backward()
        self.assertTrue(bool(torch.isfinite(logits_half.grad).all().item()))
        self.assertGreater(float(logits_half.grad.abs().max().item()), 0.0)

        # 4) Fail-closed negative cases
        with self.assertRaises(ValueError):
            compute_gate_loss(logits.detach(), prob.detach(), dmg, cln_line, w_clean_line=-1.0)
        with self.assertRaises(ValueError):
            compute_gate_loss(logits.detach(), prob.detach(), dmg, cln_line, w_dice=True)  # type: ignore[arg-type]
        bad_logits = logits.detach().clone()
        bad_logits[0, 0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            compute_gate_loss(bad_logits, prob.detach(), dmg, cln_line)
        with self.assertRaises(ValueError):
            compute_gate_loss(logits.detach(), torch.zeros((b, 1, h // 2, w // 2)), dmg, cln_line)

    def test_07_compute_delta_flow_clean_reg_properties_and_fail_closed(self) -> None:
        import torch
        from scripts.anime_v3.losses_v3 import compute_delta_flow_clean_reg

        b, h, w = 2, 32, 32
        clean_v2 = torch.zeros((b, 1, h, w), dtype=torch.float32)
        clean_v2[:, :, :16, :] = 1.0  # separuh atas clean, separuh bawah damaged
        clean_line_v2 = torch.zeros((b, 1, h, w), dtype=torch.float32)
        clean_line_v2[:, :, 4:6, :] = 1.0

        # 1) Gradien 0 pada damaged, non-nol pada clean, dan tepat 2x pada clean_line_v2
        df = torch.ones((b, 4, h, w), dtype=torch.float32, requires_grad=True)
        reg = compute_delta_flow_clean_reg(df, clean_v2, clean_line_v2, w_line_mult=2.0)
        self.assertTrue(math.isfinite(float(reg.item())))
        self.assertGreater(float(reg.item()), 0.0)
        reg.backward()
        g = df.grad
        self.assertIsNotNone(g)
        self.assertEqual(float(g[:, :, 16:, :].abs().max().item()), 0.0)  # damaged = 0
        g_cln = float(g[0, 0, 0, 0].item())
        g_line = float(g[0, 0, 4, 0].item())
        self.assertGreater(g_cln, 0.0)
        self.assertAlmostEqual(g_line / g_cln, 2.0, places=5)

        # 2) delta_flow == 0 -> loss == 0 & grad == 0
        df_zero = torch.zeros((b, 4, h, w), dtype=torch.float32, requires_grad=True)
        reg_zero = compute_delta_flow_clean_reg(df_zero, clean_v2, clean_line_v2)
        self.assertEqual(float(reg_zero.item()), 0.0)
        reg_zero.backward()
        self.assertEqual(float(df_zero.grad.abs().max().item()), 0.0)

        # 3) clean_v2 kosong (semua damaged) -> finite 0.0 & finite grad 0.0
        df_nodmg = torch.ones((b, 2, h, w), dtype=torch.float32, requires_grad=True)
        empty_clean = torch.zeros((b, 1, h // 2, w // 2), dtype=torch.float32)
        reg_empty = compute_delta_flow_clean_reg(df_nodmg, empty_clean)
        self.assertEqual(float(reg_empty.item()), 0.0)
        reg_empty.backward()
        self.assertTrue(bool(torch.isfinite(df_nodmg.grad).all().item()))
        self.assertEqual(float(df_nodmg.grad.abs().max().item()), 0.0)

        # 4) Fail-closed negative cases
        with self.assertRaises(ValueError):
            compute_delta_flow_clean_reg(torch.zeros((b, 3, h, w)), clean_v2)
        with self.assertRaises(ValueError):
            compute_delta_flow_clean_reg(torch.zeros((b, 4, h, w)), clean_v2, w_line_mult=-0.5)
        bad_df = torch.zeros((b, 4, h, w))
        bad_df[0, 0, 0, 0] = float("inf")
        with self.assertRaises(ValueError):
            compute_delta_flow_clean_reg(bad_df, clean_v2)


if __name__ == "__main__":
    unittest.main()
