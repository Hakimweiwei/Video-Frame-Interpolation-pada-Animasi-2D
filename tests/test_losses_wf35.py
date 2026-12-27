"""
tests/test_losses_wf35.py — Unit test Paket B (#476, WF #35) untuk:
  - `scripts/anime_v3/clean_mask_v2.py` (opt-in `label_version="v3"` 3-kelas disjoint,
    `lm_bidir_strict`, parity NumPy/Torch <= 1e-6, `calibrate_clean_mask_v3_ds_only`,
    dan bit-identitas default `v2`)
  - `scripts/anime_v3/losses_v3.py` (`compute_gate_loss(..., clean_mask_override=...)`)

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
from typing import Dict, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CLEAN_MASK_V2_PATH = ROOT / "scripts" / "anime_v3" / "clean_mask_v2.py"
LOSSES_PATH = ROOT / "scripts" / "anime_v3" / "losses_v3.py"


def _make_anime_cel_crop_v3(seed: int = 3501, h: int = 64, w: int = 64) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Buat crop cel anime sintetis dengan garis bersih, blok rusak, dan sedikit zona ambang."""
    rng = np.random.default_rng(seed)
    gt = np.full((3, h, w), 0.85, dtype=np.float32)
    # Garis tinta gelap 1-2px (terdeteksi Sobel & dark-ridge 11x11)
    gt[:, 12, 6 : w - 6] = 0.05
    gt[:, 6 : h - 6, 16:18] = 0.07
    gt[:, 28, 8 : w - 8] = 0.08
    # Area warna cel sedang
    gt[:, 38:58, 34:58] = 0.50

    pred = gt.copy()
    # Blok rusak nyata di (40:56, 36:54)
    pred[:, 40:56, 36:54] = np.clip(rng.uniform(0.0, 1.0, size=(3, 16, 18)), 0.0, 1.0).astype(np.float32)
    # Sedikit gangguan moderat di zona non-line (4:10, 40:58) untuk memunculkan ignore
    pred[:, 4:10, 40:58] = np.clip(gt[:, 4:10, 40:58] - 0.045, 0.0, 1.0).astype(np.float32)

    ref_damaged = np.zeros((1, h, w), dtype=np.float32)
    ref_damaged[:, 40:56, 36:54] = 1.0
    return pred, gt, ref_damaged


class TestLossesWF35(unittest.TestCase):
    def test_01_static_invariants_lazy_torch_zero_assert_zero_lpips_and_exports(self) -> None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        code = (
            "import sys; "
            f"sys.path.insert(0, {str(ROOT)!r}); "
            "import scripts.anime_v3.clean_mask_v2 as cm; "
            "import scripts.anime_v3.losses_v3 as lv; "
            "print('TORCH=' + str('torch' in sys.modules)); "
            "print('LPIPS=' + str('lpips' in sys.modules)); "
            "req = ["
            "'VALID_CLEAN_LABEL_VERSIONS', 'DEFAULT_CLEAN_LABEL_VERSION', "
            "'DEFAULT_CLEAN_V3_SIGMA_FINE', 'DEFAULT_CLEAN_V3_SIGMA_COARSE', "
            "'DEFAULT_CLEAN_V3_SIGMA_L1', 'DEFAULT_CLEAN_V3_TAU_DMG', "
            "'DEFAULT_CLEAN_V3_TAU_CLEAN', 'DEFAULT_CLEAN_V3_L1_CLEAN_MAX', "
            "'DEFAULT_CLEAN_V3_L1_DMG_MIN', 'calibrate_clean_mask_v3_ds_only'"
            "]; "
            "missing = [k for k in req if k not in cm.__all__ or not hasattr(cm, k)]; "
            "print('MISSING=' + repr(missing)); "
            "print('VERSIONS=' + repr(cm.VALID_CLEAN_LABEL_VERSIONS)); "
            "print('DEFAULT_VER=' + repr(cm.DEFAULT_CLEAN_LABEL_VERSION))"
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
        self.assertEqual(lines.get("MISSING"), "[]")
        self.assertEqual(lines.get("VERSIONS"), "('v2', 'v3')")
        self.assertEqual(lines.get("DEFAULT_VER"), "'v2'")

        for path in (CLEAN_MASK_V2_PATH, LOSSES_PATH):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            self.assertEqual(asserts, [], f"AST assert di {path.name}: {asserts}")

    def test_02_v3_three_class_disjoint_partition_and_special_ignore_case(self) -> None:
        from scripts.anime_v3.clean_mask_v2 import compute_clean_mask_v2_numpy

        pred_np, gt_np, _ = _make_anime_cel_crop_v3(seed=3502)

        for use_dr in (False, True):
            res = compute_clean_mask_v2_numpy(pred_np, gt_np, use_dark_ridge=use_dr, label_version="v3")
            exp_keys = {
                "damaged_v2",
                "clean_mask_v2",
                "clean_line_v2",
                "gt_line",
                "ssim_map",
                "ignore_mask_v3",
            }
            if use_dr:
                exp_keys |= {"eval_line", "clean_eval_line_v2", "ignore_eval_line_v3"}
            self.assertEqual(set(res.keys()), exp_keys)

            dmg = res["damaged_v2"]
            cln = res["clean_mask_v2"]
            ign = res["ignore_mask_v3"]
            # Partisi 3-kelas disjoint penuh di setiap piksel
            self.assertTrue(np.allclose(dmg + cln + ign, 1.0, atol=0.0))
            self.assertEqual(float(np.max(dmg * cln)), 0.0)
            self.assertEqual(float(np.max(dmg * ign)), 0.0)
            self.assertEqual(float(np.max(cln * ign)), 0.0)
            # clean_line_v2 <= clean_mask_v2 & clean_line_v2 <= gt_line
            self.assertTrue(np.all(res["clean_line_v2"] <= cln))
            self.assertTrue(np.all(res["clean_line_v2"] <= res["gt_line"]))
            if use_dr:
                self.assertTrue(np.array_equal(res["clean_eval_line_v2"], res["eval_line"] * res["clean_line_v2"]))
                self.assertTrue(np.array_equal(res["ignore_eval_line_v3"], res["eval_line"] * ign))

        # Kasus khusus: lm_bidir_strict & d_raw -> ignore (bukan dmg dan bukan cln)
        # Buat garis identik pada GT dan pred di baris y=32, tetapi warna latar di sekitar garis berubah drastis
        # sehingga l1_blur > v3_l1_dmg_min (d_raw == True), sementara garis tetap cocok dua arah (lm_bidir_strict == True).
        h, w = 64, 64
        gt_sp = np.full((3, h, w), 0.90, dtype=np.float32)
        gt_sp[:, 32, 8 : w - 8] = 0.05  # garis tinta gelap tunggal
        pred_sp = np.full((3, h, w), 0.55, dtype=np.float32)  # delta L1 = 0.35 >> 0.07 -> d_raw = True di seluruh crop
        pred_sp[:, 32, 8 : w - 8] = 0.05  # garis tinta di lokasi persis sama (tanpa garis ekstra)

        res_sp = compute_clean_mask_v2_numpy(pred_sp, gt_sp, use_dark_ridge=True, label_version="v3")
        line_slice = res_sp["eval_line"][0, 32, 16 : w - 16] > 0.5
        self.assertTrue(bool(np.all(line_slice)), "Garis sintetis wajib terdeteksi oleh eval_line.")
        # Piksel garis tersebut wajib masuk ignore (bukan damaged_v2, bukan clean_mask_v2)
        self.assertTrue(np.all(res_sp["damaged_v2"][0, 32, 16 : w - 16] == 0.0))
        self.assertTrue(np.all(res_sp["clean_mask_v2"][0, 32, 16 : w - 16] == 0.0))
        self.assertTrue(np.all(res_sp["clean_line_v2"][0, 32, 16 : w - 16] == 0.0))
        self.assertTrue(np.all(res_sp["ignore_mask_v3"][0, 32, 16 : w - 16] == 1.0))
        self.assertTrue(np.all(res_sp["ignore_eval_line_v3"][0, 32, 16 : w - 16] == 1.0))

        # Uji extra_base (garis ganda/ghost di pred dalam tol=1 dari GT line) memutus lm_bidir_strict
        pred_ghost = gt_sp.copy()
        # Tambahkan garis ekstra 2px di bawah garis GT (di y=34): jarak dari dilate(gt_line,1) masih >0 di y=34,
        # lalu dilate(extra_base,1) menjangkau y=33 (tepi Sobel GT) sehingga piksel garis GT tertentu kehilangan lm_bidir_strict.
        pred_ghost[:, 34, 16 : w - 16] = 0.05
        res_clean = compute_clean_mask_v2_numpy(gt_sp, gt_sp, use_dark_ridge=True, label_version="v3")
        res_ghost = compute_clean_mask_v2_numpy(pred_ghost, gt_sp, use_dark_ridge=True, label_version="v3")
        self.assertLess(float(res_ghost["clean_line_v2"].sum()), float(res_clean["clean_line_v2"].sum()))

    def test_03_v3_numpy_torch_parity_and_default_v2_bit_identity(self) -> None:
        import torch
        from scripts.anime_v3.clean_mask_v2 import (
            compute_clean_mask_v2_numpy,
            compute_clean_mask_v2_torch,
        )

        # Default v2 bit-identik
        pred_np, gt_np, _ = _make_anime_cel_crop_v3(seed=3503)
        res_def_np = compute_clean_mask_v2_numpy(pred_np, gt_np)
        res_v2_np = compute_clean_mask_v2_numpy(pred_np, gt_np, label_version="v2")
        self.assertEqual(set(res_def_np.keys()), {"damaged_v2", "clean_mask_v2", "clean_line_v2", "gt_line", "ssim_map"})
        self.assertEqual(set(res_def_np.keys()), set(res_v2_np.keys()))
        for k in res_def_np:
            self.assertTrue(np.array_equal(res_def_np[k], res_v2_np[k]))

        res_def_th = compute_clean_mask_v2_torch(torch.from_numpy(pred_np), torch.from_numpy(gt_np))
        res_v2_th = compute_clean_mask_v2_torch(torch.from_numpy(pred_np), torch.from_numpy(gt_np), label_version="v2")
        self.assertEqual(set(res_def_th.keys()), set(res_v2_th.keys()))
        for k in res_def_th:
            self.assertTrue(torch.equal(res_def_th[k], res_v2_th[k]))

        # Parity NumPy <-> PyTorch <= 1e-6 untuk B=1, 2, 4 & 3D, use_dark_ridge False/True
        for batch_size in (None, 1, 2, 4):
            if batch_size is None:
                p_in, g_in = pred_np, gt_np
            else:
                ps, gs = [], []
                for bi in range(batch_size):
                    pi, gi, _ = _make_anime_cel_crop_v3(seed=3510 + bi)
                    ps.append(pi)
                    gs.append(gi)
                p_in = np.stack(ps, axis=0)
                g_in = np.stack(gs, axis=0)

            for use_dr in (False, True):
                r_np = compute_clean_mask_v2_numpy(p_in, g_in, use_dark_ridge=use_dr, label_version="v3")
                r_th = compute_clean_mask_v2_torch(
                    torch.from_numpy(p_in),
                    torch.from_numpy(g_in),
                    use_dark_ridge=use_dr,
                    label_version="v3",
                )
                self.assertEqual(set(r_np.keys()), set(r_th.keys()))
                for k in r_np:
                    diff = float(np.max(np.abs(r_th[k].detach().cpu().numpy() - r_np[k])))
                    self.assertLessEqual(
                        diff,
                        1e-6,
                        f"Parity v3 gagal (B={batch_size}, use_dr={use_dr}, key={k}): max_diff={diff}",
                    )

        # Uji 1-channel juga parity <= 1e-6
        p1 = pred_np[0:1]
        g1 = gt_np[0:1]
        r1_np = compute_clean_mask_v2_numpy(p1, g1, use_dark_ridge=True, label_version="v3")
        r1_th = compute_clean_mask_v2_torch(torch.from_numpy(p1), torch.from_numpy(g1), use_dark_ridge=True, label_version="v3")
        for k in r1_np:
            diff = float(np.max(np.abs(r1_th[k].detach().cpu().numpy() - r1_np[k])))
            self.assertLessEqual(diff, 1e-6)

    def test_04_v3_fail_closed_parameter_validation(self) -> None:
        import torch
        from scripts.anime_v3.clean_mask_v2 import (
            compute_clean_mask_v2_numpy,
            compute_clean_mask_v2_torch,
        )

        pred_np, gt_np, _ = _make_anime_cel_crop_v3(seed=3504)
        pred_th = torch.from_numpy(pred_np)
        gt_th = torch.from_numpy(gt_np)

        bad_kwargs_list = [
            {"label_version": "v1"},
            {"label_version": "v4"},
            {"label_version": True},
            {"label_version": "v3", "v3_sigma_fine": 0.0},
            {"label_version": "v3", "v3_sigma_coarse": -1.0},
            {"label_version": "v3", "v3_sigma_l1": float("nan")},
            {"label_version": "v3", "v3_sigma_l1": float("inf")},
            {"label_version": "v3", "v3_sigma_fine": True},
            {"label_version": "v3", "v3_tau_dmg": -0.1},
            {"label_version": "v3", "v3_tau_clean": 1.1},
            {"label_version": "v3", "v3_l1_clean_max": -0.01},
            {"label_version": "v3", "v3_l1_dmg_min": 1.2},
            {"label_version": "v3", "v3_tau_dmg": 0.90, "v3_tau_clean": 0.80},
            {"label_version": "v3", "v3_l1_clean_max": 0.08, "v3_l1_dmg_min": 0.05},
        ]
        for kw in bad_kwargs_list:
            with self.assertRaises(ValueError, msg=f"NumPy gagal menolak {kw}"):
                compute_clean_mask_v2_numpy(pred_np, gt_np, **kw)  # type: ignore[arg-type]
            with self.assertRaises(ValueError, msg=f"Torch gagal menolak {kw}"):
                compute_clean_mask_v2_torch(pred_th, gt_th, **kw)  # type: ignore[arg-type]

    def test_05_compute_gate_loss_clean_mask_override_zero_weight_on_ignore(self) -> None:
        import torch
        from scripts.anime_v3.losses_v3 import compute_gate_loss

        b, h, w = 2, 32, 32
        gen = torch.Generator(device="cpu")
        gen.manual_seed(3505)

        dmg = torch.zeros((b, 1, h, w), dtype=torch.float32)
        dmg[:, :, 0:8, 0:8] = 1.0  # 64 px/sample -> 128 px total

        cln_override = torch.zeros((b, 1, h, w), dtype=torch.float32)
        cln_override[:, :, 16:32, 0:32] = 1.0  # 512 px/sample clean
        # Zona ignore: y in [8, 16) dan (y in [0, 8), x in [8, 32)) -> ~448 px/sample
        ign_mask = (1.0 - dmg) * (1.0 - cln_override)
        self.assertGreater(float(ign_mask.sum().item()), 0.0)

        # Sengaja letakkan garis juga di zona ignore untuk memastikan cln_line terpotong oleh cln_override
        cln_line_raw = torch.zeros((b, 1, h, w), dtype=torch.float32)
        cln_line_raw[:, :, 20:22, 0:16] = 1.0  # 32 px/sample di clean
        cln_line_raw[:, :, 10:12, 0:16] = 1.0  # 32 px/sample di ignore (harus berbobot 0)

        logits_a = torch.randn((b, 1, h, w), generator=gen, dtype=torch.float32, requires_grad=True)
        prob_a = torch.sigmoid(logits_a)

        # Perturbasi besar HANYA pada piksel ignore
        logits_b_init = logits_a.detach().clone()
        logits_b_init = torch.where(ign_mask > 0.5, logits_b_init + 7.5, logits_b_init)
        logits_b = logits_b_init.clone().requires_grad_(True)
        prob_b = torch.sigmoid(logits_b)

        for mode in ("pixel_weighted", "region_balanced"):
            for w_dice in (0.0, 0.25):
                lg_a = logits_a.detach().clone().requires_grad_(True)
                pr_a = torch.sigmoid(lg_a)
                lg_b = logits_b_init.clone().requires_grad_(True)
                pr_b = torch.sigmoid(lg_b)

                out_a = compute_gate_loss(
                    lg_a,
                    pr_a,
                    dmg,
                    cln_line_raw,
                    w_dmg=2.0,
                    w_clean=1.0,
                    w_clean_line=3.0,
                    w_dice=w_dice,
                    w_tv=0.0,
                    loss_mode=mode,
                    w_hinge=1.0,
                    hinge_tau=0.08,
                    min_region_px=16,
                    clean_mask_override=cln_override,
                )
                out_b = compute_gate_loss(
                    lg_b,
                    pr_b,
                    dmg,
                    cln_line_raw,
                    w_dmg=2.0,
                    w_clean=1.0,
                    w_clean_line=3.0,
                    w_dice=w_dice,
                    w_tv=0.0,
                    loss_mode=mode,
                    w_hinge=1.0,
                    hinge_tau=0.08,
                    min_region_px=16,
                    clean_mask_override=cln_override,
                )

                for k in ("total", "bce", "hinge"):
                    self.assertAlmostEqual(
                        float(out_a[k].item()),
                        float(out_b[k].item()),
                        places=6,
                        msg=f"mode={mode} w_dice={w_dice} key={k} terpengaruh piksel ignore",
                    )
                if w_dice > 0.0:
                    self.assertAlmostEqual(
                        float(out_a["dice"].item()),
                        float(out_b["dice"].item()),
                        places=6,
                        msg=f"mode={mode} SoftDice terpengaruh piksel ignore",
                    )
                elif mode == "region_balanced":
                    self.assertEqual(float(out_a["dice"].item()), 0.0)

                out_a["total"].backward()
                out_b["total"].backward()
                # Gradien pada seluruh piksel ignore wajib tepat 0.0 (karena w_tv=0.0)
                self.assertEqual(float((lg_a.grad * ign_mask).abs().max().item()), 0.0)
                self.assertEqual(float((lg_b.grad * ign_mask).abs().max().item()), 0.0)
                # Gradien pada piksel valid identik
                valid_m = (dmg + cln_override).clamp(0.0, 1.0)
                self.assertLessEqual(float(((lg_a.grad - lg_b.grad) * valid_m).abs().max().item()), 1e-6)

        # Nearest resize clean_mask_override (half-res -> full-res)
        cln_half = cln_override[:, :, ::2, ::2]
        out_full_ov = compute_gate_loss(
            logits_a.detach(),
            prob_a.detach(),
            dmg,
            cln_line_raw,
            w_dice=0.25,
            w_tv=0.0,
            loss_mode="region_balanced",
            w_hinge=1.0,
            clean_mask_override=cln_override,
        )
        out_half_ov = compute_gate_loss(
            logits_a.detach(),
            prob_a.detach(),
            dmg,
            cln_line_raw,
            w_dice=0.25,
            w_tv=0.0,
            loss_mode="region_balanced",
            w_hinge=1.0,
            clean_mask_override=cln_half,
        )
        self.assertAlmostEqual(float(out_full_ov["total"].item()), float(out_half_ov["total"].item()), places=6)

        # Fail-closed validasi clean_mask_override
        with self.assertRaises(ValueError):
            compute_gate_loss(logits_a.detach(), prob_a.detach(), dmg, cln_line_raw, clean_mask_override="bad")
        with self.assertRaises(ValueError):
            compute_gate_loss(
                logits_a.detach(),
                prob_a.detach(),
                dmg,
                cln_line_raw,
                clean_mask_override=torch.zeros((b, 2, h, w)),
            )
        bad_nan = cln_override.clone()
        bad_nan[0, 0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            compute_gate_loss(logits_a.detach(), prob_a.detach(), dmg, cln_line_raw, clean_mask_override=bad_nan)

    def test_06_calibrate_clean_mask_v3_ds_only_sterility_stability_and_sensitivity(self) -> None:
        from scripts.anime_v3.clean_mask_v2 import calibrate_clean_mask_v3_ds_only

        def _make_sample(seed: int, cid: str, series: str = "DEMON_SLAYER", split: str = "train") -> Dict[str, object]:
            pred, gt, ref_dmg = _make_anime_cel_crop_v3(seed=seed)
            return {
                "pred_base": pred,
                "gt": gt,
                "ref_damaged": ref_dmg,
                "ref_damaged_25": ref_dmg,
                "ref_damaged_50": ref_dmg,
                "ref_damaged_er2": ref_dmg,
                "Series_Group_ID": series,
                "clip_id": cid,
                "split": split,
            }

        samples_select = [_make_sample(3520 + i, f"DS_SEL_{i}") for i in range(4)]
        samples_check = [_make_sample(3540 + i, f"DS_CHK_{i}") for i in range(2)]

        res = calibrate_clean_mask_v3_ds_only(
            samples_select,
            samples_check=samples_check,
            tau_dmgs=(0.72, 0.75),
            tau_cleans=(0.88, 0.90),
            l1_clean_maxs=(0.025, 0.03),
            l1_dmg_mins=(0.06, 0.08),
            use_dark_ridge=True,
            min_eln_prec=0.80,
            min_eln_rec=0.30,
            min_nl_prec=0.80,
            min_nl_rec=0.50,
            min_dmg_prec=0.70,
            min_dmg_rec=0.70,
            max_ign_frac=0.35,
            stability_slack=0.05,
            fail_on_infeasible=True,
        )
        self.assertEqual(res["schema_version"], "wf35_clean_mask_v3_v1")
        self.assertTrue(res["selected"]["feasible"])
        self.assertTrue(res["stability_passed"])
        self.assertIsNotNone(res["check_metrics"])
        self.assertEqual(res["n_samples_select"], 4)
        self.assertEqual(res["n_samples_check"], 2)

        # Cek breakdown true_cln_eln & true_dmg_eln berjumlah 1.0 serta sensitivitas opsional tersedia
        for container in (res["selected"], res["check_metrics"]):
            for bd_key in ("true_cln_eln_breakdown", "true_dmg_eln_breakdown"):
                bd = container[bd_key]
                self.assertAlmostEqual(bd["cln"] + bd["ign"] + bd["dmg"], 1.0, places=6)
            self.assertIn("sensitivity", container)
            for sk in ("ref_damaged_25", "ref_damaged_50", "ref_damaged_er2"):
                self.assertIn(sk, container["sensitivity"])

        # Fail-closed: seri non-DS ditolak
        bad_series = list(samples_select)
        bad_series[0] = _make_sample(3550, "JJK_0", series="JUJUTSU_KAISEN")
        with self.assertRaises(ValueError):
            calibrate_clean_mask_v3_ds_only(bad_series)

        # Fail-closed: split terlarang ditolak
        bad_split = list(samples_select)
        bad_split[0] = _make_sample(3551, "DS_DEV_0", split="dev_unseen")
        with self.assertRaises(ValueError):
            calibrate_clean_mask_v3_ds_only(bad_split)

        # Fail-closed: tanpa ref_damaged ditolak
        no_ref = [{k: v for k, v in s.items() if k != "ref_damaged"} for s in samples_select]
        with self.assertRaises(ValueError):
            calibrate_clean_mask_v3_ds_only(no_ref)

        # Fail-closed: overlap clip_id antara samples_select dan samples_check ditolak
        overlap_check = [_make_sample(3560, "DS_SEL_0")]
        with self.assertRaises(ValueError):
            calibrate_clean_mask_v3_ds_only(samples_select, samples_check=overlap_check)

        # Fail-closed: stabilitas samples_check gagal (sampel check rusak berat agar melanggar slack)
        bad_check_pred, bad_check_gt, _ = _make_anime_cel_crop_v3(seed=3570)
        bad_check_sample = {
            "pred_base": bad_check_pred,
            "gt": bad_check_gt,
            "ref_damaged": np.ones((1, 64, 64), dtype=np.float32),  # semua dianggap ref_damaged -> dmg_rec jauh turun
            "Series_Group_ID": "DEMON_SLAYER",
            "clip_id": "DS_CHK_FAIL_0",
        }
        with self.assertRaises(ValueError):
            calibrate_clean_mask_v3_ds_only(
                samples_select,
                samples_check=[bad_check_sample],
                tau_dmgs=(0.75,),
                tau_cleans=(0.90,),
                l1_clean_maxs=(0.03,),
                l1_dmg_mins=(0.07,),
                min_eln_prec=0.80,
                min_eln_rec=0.30,
                min_nl_prec=0.80,
                min_nl_rec=0.50,
                min_dmg_prec=0.70,
                min_dmg_rec=0.70,
                max_ign_frac=0.35,
                stability_slack=0.03,
                fail_on_infeasible=True,
            )

    def test_07_calibrate_v3_ref_mask_nan_and_shape_mismatch_fail_closed(self) -> None:
        from scripts.anime_v3.clean_mask_v2 import calibrate_clean_mask_v3_ds_only

        pred, gt, ref_dmg = _make_anime_cel_crop_v3(seed=3580)
        base_sample = {
            "pred_base": pred,
            "gt": gt,
            "ref_damaged": ref_dmg,
            "ref_damaged_25": ref_dmg,
            "ref_damaged_50": ref_dmg,
            "ref_damaged_er2": ref_dmg,
            "Series_Group_ID": "DEMON_SLAYER",
            "clip_id": "DS_SHAPE_0",
        }

        # (H, W) 2D diterima dan identik dengan (1, H, W)
        sample_2d = dict(base_sample)
        sample_2d["ref_damaged"] = ref_dmg[0]
        sample_2d["ref_damaged_25"] = ref_dmg[0]
        r3d = calibrate_clean_mask_v3_ds_only(
            [base_sample],
            tau_dmgs=(0.75,),
            tau_cleans=(0.90,),
            l1_clean_maxs=(0.03,),
            l1_dmg_mins=(0.07,),
            fail_on_infeasible=False,
        )
        r2d = calibrate_clean_mask_v3_ds_only(
            [sample_2d],
            tau_dmgs=(0.75,),
            tau_cleans=(0.90,),
            l1_clean_maxs=(0.03,),
            l1_dmg_mins=(0.07,),
            fail_on_infeasible=False,
        )
        self.assertAlmostEqual(r3d["selected"]["dmg_iou"], r2d["selected"]["dmg_iou"], places=6)

        # NaN / Inf pada ref_damaged maupun ref_damaged_* wajib ditolak fail-closed
        for key in ("ref_damaged", "ref_damaged_25", "ref_damaged_50", "ref_damaged_er2"):
            for bad_val in (float("nan"), float("inf")):
                bad_mask = ref_dmg.copy()
                bad_mask[0, 0, 0] = bad_val
                s_bad = dict(base_sample)
                s_bad[key] = bad_mask
                with self.assertRaises(ValueError, msg=f"{key} dengan {bad_val} harus ditolak"):
                    calibrate_clean_mask_v3_ds_only([s_bad], fail_on_infeasible=False)

        # Shape mismatch (termasuk 1D flat, reshapeable (32,128), & (2,64,64)) wajib ditolak fail-closed
        bad_shapes = [
            np.zeros((64 * 64,), dtype=np.float32),
            np.zeros((32, 128), dtype=np.float32),
            np.zeros((1, 32, 128), dtype=np.float32),
            np.zeros((2, 64, 64), dtype=np.float32),
            np.zeros((32, 32), dtype=np.float32),
        ]
        for key in ("ref_damaged", "ref_damaged_25", "ref_damaged_50", "ref_damaged_er2"):
            for bm in bad_shapes:
                s_bad = dict(base_sample)
                s_bad[key] = bm
                with self.assertRaises(ValueError, msg=f"{key} shape={bm.shape} harus ditolak"):
                    calibrate_clean_mask_v3_ds_only([s_bad], fail_on_infeasible=False)

    def test_08_calibrate_v3_require_stability_check_fail_closed(self) -> None:
        from scripts.anime_v3.clean_mask_v2 import calibrate_clean_mask_v3_ds_only

        pred_s, gt_s, ref_s = _make_anime_cel_crop_v3(seed=3590)
        pred_c, gt_c, ref_c = _make_anime_cel_crop_v3(seed=3591)
        sel = [
            {
                "pred_base": pred_s,
                "gt": gt_s,
                "ref_damaged": ref_s,
                "Series_Group_ID": "DEMON_SLAYER",
                "clip_id": "DS_REQ_SEL_0",
            }
        ]
        chk = [
            {
                "pred_base": pred_c,
                "gt": gt_c,
                "ref_damaged": ref_c,
                "Series_Group_ID": "DEMON_SLAYER",
                "clip_id": "DS_REQ_CHK_0",
            }
        ]

        # require_stability_check=True tanpa samples_check -> fail-closed ValueError
        with self.assertRaises(ValueError):
            calibrate_clean_mask_v3_ds_only(
                sel,
                samples_check=None,
                require_stability_check=True,
                fail_on_infeasible=False,
            )

        # Non-bool require_stability_check -> ValueError
        with self.assertRaises(ValueError):
            calibrate_clean_mask_v3_ds_only(
                sel,
                samples_check=chk,
                require_stability_check="true",  # type: ignore[arg-type]
                fail_on_infeasible=False,
            )

        # require_stability_check=True dengan samples_check valid -> lulus
        res = calibrate_clean_mask_v3_ds_only(
            sel,
            samples_check=chk,
            tau_dmgs=(0.75,),
            tau_cleans=(0.90,),
            l1_clean_maxs=(0.03,),
            l1_dmg_mins=(0.07,),
            min_eln_prec=0.80,
            min_eln_rec=0.30,
            min_nl_prec=0.80,
            min_nl_rec=0.50,
            min_dmg_prec=0.70,
            min_dmg_rec=0.70,
            max_ign_frac=0.35,
            stability_slack=0.05,
            fail_on_infeasible=True,
            require_stability_check=True,
        )
        self.assertTrue(res["stability_passed"])
        self.assertTrue(res["constraints"]["require_stability_check"])


if __name__ == "__main__":
    unittest.main()
