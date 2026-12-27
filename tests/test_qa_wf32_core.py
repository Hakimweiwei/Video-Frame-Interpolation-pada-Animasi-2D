"""Independent Adversarial QA Suite — WF #32 Rev 3 Paket #453 (CPU-only, 0 GPU, 0 dev_unseen).

Covers WF #32 Rev 3 (`plan_digest dafdd66e...`) and Rev 2/3 Blocker/Minor closures (#768-#772, #774-#780, M1-M4) across:
- Paket A (#442/#446/#450): `model/IFNet_AnimeV3.py`
- Paket B (#443/#447/#451): `scripts/anime_v3/losses_v3.py`
- Paket C (#444/#448/#452): `scripts/train_ifnet_anime_v3.py`
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.train_ifnet_anime_v3 as tr3


FROZEN_FILE_SHAS: Dict[str, str] = {
    "model/IFNet_HDv3.py": "655b4c772b037967b86c2dd31c8fa3b5323b79dd9a0e0088708d89149bbc8a32",
    "model/warplayer.py": "27a7155b686cfaf4a88bc946891fa9555af221ba7087bfa66009fa7c62842634",
    "scripts/anime_v3/splits_and_teacher.py": "316294845b4307b1725c14e24c329ae28f9ed094118184cbbf63c63a35fd5ba4",
    "scripts/anime_v3/train_fullframe.py": "24858e77eeb6fc0323052cb9e387788be108f27a5ea06aea5d9356c8c0da25fb",
    "scripts/diagnose_m4_train.py": "794bdd89799f5665a9e0162281348ea9f0fb01caaa0210b20a573cd6fd4742b7",
}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_mock_rows(n: int = 8) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for i in range(n):
        series = "DEMON_SLAYER" if i % 2 == 0 else "JUJUTSU_KAISEN"
        rows.append(
            {
                "triplet_id": f"qa_wf32_t{i:03d}",
                "clip_id": f"{series}_ep01_clip_{i:02d}",
                "Series_Group_ID": series,
                "x0": "20",
                "y0": "20",
                "crop_size": "64",
            }
        )
    return rows


def _make_dev_ctrl_rows() -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    dev_rows = [
        {
            "triplet_id": "qa_dev_0",
            "clip_id": "AKUDAMA_DRIVE_c0",
            "Series_Group_ID": "AKUDAMA_DRIVE",
            "x0": "16",
            "y0": "16",
            "crop_size": "64",
        }
    ]
    ctrl_rows = [
        {
            "triplet_id": "qa_ctrl_0",
            "clip_id": "DEMON_SLAYER_ctrl0",
            "Series_Group_ID": "DEMON_SLAYER",
            "x0": "16",
            "y0": "16",
            "crop_size": "64",
        }
    ]
    return dev_rows, ctrl_rows


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _make_passing_sterile_eval_json(ema_ckpt_sha256: str) -> Dict[str, Any]:
    return {
        "dry_run_mock": False,
        "dev_unseen_frames_decoded": 0,
        "dev_unseen_evaluated": False,
        "ema_ckpt_sha256": str(ema_ckpt_sha256),
        "train_rand64": {
            "flow_only_rec_all": 0.020,
            "full_rec_all": 0.045,
            "flow_only_clean_line_f1_ci95_lo": -0.025,
            "all_delta_line_f1": -0.005,
            "all_delta_line_f1_ci95_hi": -0.002,
            "full_dclean": 0.0004,
            "flow_only_dclean": 0.0003,
            "dclean_outside": 0.0005,
        },
        "ctrl_seen_14": {
            "flow_only_clean_line_f1_ci95_lo": -0.050,
            "all_delta_line_f1": -0.006,
            "all_delta_line_f1_ci95_hi": -0.003,
            "full_dclean": 0.0005,
            "flow_only_dclean": 0.0004,
            "dclean_outside": 0.0004,
        },
    }


class TestQAWF32Core(unittest.TestCase):
    def test_01_static_invariants_frozen_hashes_and_zero_lpips(self) -> None:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONDONTWRITEBYTECODE": "1"}
        for mod_name in ("model.IFNet_AnimeV3", "scripts.anime_v3.losses_v3", "scripts.train_ifnet_anime_v3"):
            proc = subprocess.run(
                [sys.executable, "-B", "-c", f"import sys, {mod_name}; print('torch' in sys.modules)"],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(proc.stdout.strip(), "False", f"{mod_name} imported torch eagerly")

        for rel in (
            "model/IFNet_AnimeV3.py",
            "scripts/anime_v3/losses_v3.py",
            "scripts/train_ifnet_anime_v3.py",
        ):
            src = (REPO_ROOT / rel).read_text(encoding="utf-8")
            tree = ast.parse(src, filename=rel)
            compile(tree, rel, "exec")
            asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            self.assertEqual(asserts, [], f"Production assert found in {rel}: {asserts}")

        losses_src = (REPO_ROOT / "scripts/anime_v3/losses_v3.py").read_text(encoding="utf-8")
        tree_l = ast.parse(losses_src)
        for node in ast.walk(tree_l):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn("lpips", alias.name.lower())
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn("lpips", node.module.lower())

        for rel, exp_sha in FROZEN_FILE_SHAS.items():
            p = REPO_ROOT / rel
            self.assertTrue(p.is_file(), f"Frozen file missing: {rel}")
            self.assertEqual(_sha256_file(p), exp_sha, f"Frozen file SHA modified: {rel}")

    def test_02_block1_unfreeze_freeze_and_grad_ckpt_parity_1e6(self) -> None:
        import torch
        from model.IFNet_AnimeV3 import build_ifnet_anime_v3

        torch.manual_seed(123)
        x = torch.rand(1, 6, 192, 224, dtype=torch.float32)
        ib = torch.tensor([[70, 62, 64, 64]], dtype=torch.int64)

        # 1) encode & block0 MUST fail-closed if requires_grad=True
        for forbidden in ("encode", "block0"):
            m_bad = build_ifnet_anime_v3(device="cpu")
            for p in getattr(m_bad.backbone, forbidden).parameters():
                p.requires_grad = True
            with self.assertRaises(RuntimeError):
                m_bad.forward_fullframe_crop(x, ib, margin=32, return_aux=True)

        # 2) Non-bool block1_grad_ckpt rejected fail-closed
        m_chk = build_ifnet_anime_v3(device="cpu")
        for bad_flag in (1, 0, "true", None):
            with self.assertRaises(ValueError):
                m_chk.forward_fullframe_crop(x, ib, margin=32, return_aux=True, block1_grad_ckpt=bad_flag)  # type: ignore[arg-type]

        # 3) Frozen block1 -> bit-identical regardless of block1_grad_ckpt, zero grad on encode/block0/block1
        m_frz = build_ifnet_anime_v3(device="cpu")
        m_frz.set_trainable_blocks(("block2", "block3", "block4"))
        _, _, _, aux_f0 = m_frz.forward_fullframe_crop(x, ib, margin=32, return_aux=True, block1_grad_ckpt=False)
        _, _, _, aux_f1 = m_frz.forward_fullframe_crop(x, ib, margin=32, return_aux=True, block1_grad_ckpt=True)
        self.assertTrue(torch.equal(aux_f0["pred"], aux_f1["pred"]))
        self.assertTrue(torch.equal(aux_f0["flow_list"][-1], aux_f1["flow_list"][-1]))
        aux_f0["pred"].mean().backward()
        for bname in ("encode", "block0", "block1"):
            for p in getattr(m_frz.backbone, bname).parameters():
                self.assertIsNone(p.grad)

        # 4) Unfrozen block1..4 -> output & gradient parity <= 1e-6 with block1_grad_ckpt=True vs False
        torch.manual_seed(777)
        m_no_ckpt = build_ifnet_anime_v3(device="cpu")
        m_no_ckpt.set_trainable_blocks(("block1", "block2", "block3", "block4"))
        m_with_ckpt = build_ifnet_anime_v3(device="cpu")
        m_with_ckpt.load_state_dict(m_no_ckpt.state_dict(), strict=True)
        m_with_ckpt.set_trainable_blocks(("block1", "block2", "block3", "block4"))

        _, _, _, aux_a = m_no_ckpt.forward_fullframe_crop(x, ib, margin=32, return_aux=True, block1_grad_ckpt=False)
        _, _, _, aux_b = m_with_ckpt.forward_fullframe_crop(x, ib, margin=32, return_aux=True, block1_grad_ckpt=True)
        out_diff = float((aux_a["pred"] - aux_b["pred"]).abs().max().item())
        flow_diff = float((aux_a["flow_list"][-1] - aux_b["flow_list"][-1]).abs().max().item())
        self.assertLessEqual(out_diff, 1e-6)
        self.assertLessEqual(flow_diff, 1e-6)

        loss_a = aux_a["pred"].square().mean() + aux_a["flow_list"][-1].square().mean()
        loss_b = aux_b["pred"].square().mean() + aux_b["flow_list"][-1].square().mean()
        loss_a.backward()
        loss_b.backward()

        b1_nonzero = 0
        for (na, pa), (nb, pb) in zip(m_no_ckpt.named_parameters(), m_with_ckpt.named_parameters()):
            self.assertEqual(na, nb)
            if na.startswith(("backbone.encode.", "backbone.block0.")):
                self.assertIsNone(pa.grad)
                self.assertIsNone(pb.grad)
                continue
            if pa.grad is None and pb.grad is None:
                continue
            self.assertIsNotNone(pa.grad, f"Missing grad no_ckpt on {na}")
            self.assertIsNotNone(pb.grad, f"Missing grad with_ckpt on {nb}")
            self.assertTrue(torch.isfinite(pa.grad).all().item())
            self.assertTrue(torch.isfinite(pb.grad).all().item())
            gdiff = float((pa.grad - pb.grad).abs().max().item())
            self.assertLessEqual(gdiff, 1e-6, f"Grad parity > 1e-6 on {na}: {gdiff}")
            if na.startswith("backbone.block1.") and float(pa.grad.abs().max().item()) > 0.0:
                b1_nonzero += 1
        self.assertGreater(b1_nonzero, 0, "Expected non-zero gradients in unfrozen block1")

    def test_03_losses_clean_flow_anchor_math_and_fail_closed(self) -> None:
        import torch
        from scripts.anime_v3.losses_v3 import (
            compute_anime_v3_losses,
            compute_effective_batch_valid_denoms,
        )

        torch.manual_seed(321)
        b, h, w = 4, 32, 32
        pred = torch.rand(b, 3, h, w, requires_grad=True)
        gt = torch.rand(b, 3, h, w)
        base_s10 = torch.rand(b, 3, h, w)
        flow_pred = torch.randn(b, 4, h, w, requires_grad=True)
        bf0 = flow_pred[:, 0:2].detach().clone()
        bf1 = flow_pred[:, 2:4].detach().clone()
        cm = torch.zeros(b, 1, h // 2, w // 2)
        cm[:, :, : h // 4, :] = 1.0

        aux = {"pred": pred, "flow_list": [flow_pred]}
        batch = {
            "gt": gt,
            "base_s10": base_s10,
            "clean_mask": cm,
            "base_flow_t0": bf0,
            "base_flow_t1": bf1,
        }
        denoms = compute_effective_batch_valid_denoms(batch)

        # 1) Exact match -> loss == 0.0 and zero gradient on flow_pred
        res_eq = compute_anime_v3_losses(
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
            augment_enabled=False,
        )
        self.assertEqual(float(res_eq["loss_clean_flow_anchor"].item()), 0.0)
        res_eq["total_loss"].backward()
        self.assertEqual(float(flow_pred.grad.abs().max().item()), 0.0)

        # 2) Drift ONLY on damaged pixels -> zero loss and zero grad on damaged
        flow_d = flow_pred.detach().clone().requires_grad_(True)
        bf0_d = flow_d[:, 0:2].detach().clone()
        bf1_d = flow_d[:, 2:4].detach().clone()
        bf0_d[:, :, h // 2 :, :] += 5.0
        bf1_d[:, :, h // 2 :, :] -= 3.0
        res_dmg = compute_anime_v3_losses(
            {"pred": pred.detach().clone().requires_grad_(True), "flow_list": [flow_d]},
            {**batch, "base_flow_t0": bf0_d, "base_flow_t1": bf1_d},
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
        self.assertEqual(float(res_dmg["loss_clean_flow_anchor"].item()), 0.0)
        res_dmg["total_loss"].backward()
        self.assertEqual(float(flow_d.grad.abs().max().item()), 0.0)

        # 3) Empty clean_mask -> finite 0.0 loss & grad
        cm_zero = torch.zeros_like(cm)
        batch_z = {**batch, "clean_mask": cm_zero, "base_flow_t0": bf0 + 2.0, "base_flow_t1": bf1 - 2.0}
        flow_z = flow_pred.detach().clone().requires_grad_(True)
        res_z = compute_anime_v3_losses(
            {"pred": pred.detach().clone().requires_grad_(True), "flow_list": [flow_z]},
            batch_z,
            effective_denoms=compute_effective_batch_valid_denoms(batch_z),
            w_charb=0.0,
            w_lap=0.0,
            w_sobel=0.0,
            w_dists=0.0,
            w_clean_anchor=0.0,
            w_clean_flow_anchor=0.05,
            w_teacher_flow=0.0,
            w_vis_bce=0.0,
        )
        self.assertEqual(float(res_z["loss_clean_flow_anchor"].item()), 0.0)
        res_z["total_loss"].backward()
        self.assertTrue(torch.isfinite(flow_z.grad).all().item())
        self.assertEqual(float(flow_z.grad.abs().max().item()), 0.0)

        # 4) Microbatch (mb=1 x 4) == effective batch (B=4) on loss AND gradients
        cm_var = torch.zeros(b, 1, h // 2, w // 2)
        cm_var[0, :, :2, :] = 1.0
        cm_var[1, :, :8, :] = 1.0
        cm_var[2, :, :, :] = 0.0
        cm_var[3, :, :5, :7] = 1.0
        bf0_v = bf0 + torch.randn_like(bf0) * 0.5
        bf1_v = bf1 + torch.randn_like(bf1) * 0.5
        batch_v = {"gt": gt, "base_s10": base_s10, "clean_mask": cm_var, "base_flow_t0": bf0_v, "base_flow_t1": bf1_v}
        denoms_v = compute_effective_batch_valid_denoms(batch_v)

        flow_full = flow_pred.detach().clone().requires_grad_(True)
        res_full = compute_anime_v3_losses(
            {"pred": pred.detach().clone().requires_grad_(True), "flow_list": [flow_full]},
            batch_v,
            effective_denoms=denoms_v,
            w_charb=0.0,
            w_lap=0.0,
            w_sobel=0.0,
            w_dists=0.0,
            w_clean_anchor=0.0,
            w_clean_flow_anchor=0.05,
            w_teacher_flow=0.0,
            w_vis_bce=0.0,
        )
        res_full["total_loss"].backward()

        mb_loss_sum = 0.0
        mb_grads: List[torch.Tensor] = []
        for i in range(b):
            fi = flow_pred[i : i + 1].detach().clone().requires_grad_(True)
            bi = {k: v[i : i + 1] for k, v in batch_v.items()}
            ri = compute_anime_v3_losses(
                {"pred": pred[i : i + 1].detach().clone().requires_grad_(True), "flow_list": [fi]},
                bi,
                effective_denoms=denoms_v,
                microbatch_weight=1.0 / float(b),
                w_charb=0.0,
                w_lap=0.0,
                w_sobel=0.0,
                w_dists=0.0,
                w_clean_anchor=0.0,
                w_clean_flow_anchor=0.05,
                w_teacher_flow=0.0,
                w_vis_bce=0.0,
            )
            ri["total_loss"].backward()
            mb_loss_sum += float(ri["loss_clean_flow_anchor"].item())
            mb_grads.append(fi.grad.detach().clone())

        self.assertAlmostEqual(float(res_full["loss_clean_flow_anchor"].item()), mb_loss_sum, places=6)
        mb_grad_cat = torch.cat(mb_grads, dim=0)
        self.assertLessEqual(float((flow_full.grad - mb_grad_cat).abs().max().item()), 1e-6)
        cm_full_res = torch.nn.functional.interpolate(cm_var, size=(h, w), mode="nearest")
        damaged_mask = (cm_full_res <= 0.5).expand_as(flow_full.grad)
        self.assertEqual(float(flow_full.grad[damaged_mask].abs().max().item()), 0.0)

        # 5) Fail-closed negative cases
        for bad_w in (-0.01, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                compute_anime_v3_losses(aux, batch, w_clean_flow_anchor=bad_w)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            compute_anime_v3_losses(aux, batch, w_clean_flow_anchor=0.05, augment_enabled=True)
        for drop_k in ("base_flow_t0", "base_flow_t1", "clean_mask"):
            b_miss = {k: v for k, v in batch.items() if k != drop_k}
            with self.assertRaises(ValueError):
                compute_anime_v3_losses(aux, b_miss, w_clean_flow_anchor=0.05)
        bf_nan = bf0.clone()
        bf_nan[0, 0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            compute_anime_v3_losses(aux, {**batch, "base_flow_t0": bf_nan}, w_clean_flow_anchor=0.05)

    def test_04_resume_bit_identical_equivalence_arm_a_and_arm_b_grad_ckpt(self) -> None:
        import torch
        from model.IFNet_AnimeV3 import build_ifnet_anime_v3

        rows = _make_mock_rows(4)
        for label, unfrozen, b1_ckpt in (
            ("arm_a", ("block2", "block3", "block4"), False),
            ("arm_b_ckpt", ("block1", "block2", "block3", "block4"), True),
        ):
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                shared_cache = td_p / "shared_v2_cache"
                # Rev 2 (#774): shared --fullframe-base-cache-dir is strict read-only; pre-build explicitly first
                tr3.build_or_verify_fullframe_base_cache(
                    rows,
                    cache_dir=shared_cache,
                    mode="g2_screen",
                    enforce_exact_counts=False,
                    backbone_ckpt=None,
                    crop_size=64,
                    device="cpu",
                    dry_run_mock=True,
                    seed=42,
                )
                common = dict(
                    mode="g2_screen",
                    arm="C",
                    train_rows=rows,
                    data_root=td_p,
                    patch_root=td_p,
                    teacher_manifest=None,
                    teacher_shards_root=None,
                    backbone_ckpt=None,
                    device="cpu",
                    dry_run_mock=True,
                    crop_size=64,
                    effective_batch=2,
                    microbatch=1,
                    total_steps=4,
                    augment=False,
                    seed=42,
                    num_workers=0,
                    prefetch_factor=1,
                    pin_memory=False,
                    save_every_steps=2,
                    w_teacher_flow=0.05,
                    w_clean_anchor=1.0,
                    w_clean_flow_anchor=0.05,
                    unfrozen_blocks=unfrozen,
                    lr_backbone=3e-5,
                    fullframe_base_cache_dir=shared_cache,
                    block1_grad_ckpt=b1_ckpt,
                    context_mode="fullframe",
                    context_margin=192,
                    enforce_exact_counts=False,
                )

                dir_cont = td_p / f"{label}_cont"
                res_cont = tr3._run_training_loop(out_dir=dir_cont, resume=False, max_steps_override=4, **common)
                self.assertEqual(res_cont["step"], 4)
                self.assertIsNotNone(res_cont["step0_anchor_residual"])
                self.assertTrue(res_cont["grad_norms_step0"])

                dir_split = td_p / f"{label}_split"
                res_part1 = tr3._run_training_loop(out_dir=dir_split, resume=False, max_steps_override=2, **common)
                self.assertEqual(res_part1["step"], 2)
                self.assertTrue((dir_split / "last_state.pt").is_file())
                # Perturb global Python & NumPy RNGs before resume to prove #776 restoration
                random.seed(99999)
                _ = random.random()
                np.random.seed(88888)
                _ = np.random.rand(17)
                res_part2 = tr3._run_training_loop(out_dir=dir_split, resume=True, max_steps_override=4, **common)
                self.assertEqual(res_part2["step"], 4)
                # Rev 2 (#770): resume at start_step=2 MUST NOT re-trigger step-0 diagnostics
                self.assertIsNone(res_part2["step0_anchor_residual"])
                self.assertEqual(res_part2["grad_norms_step0"], {})

                st_cont = torch.load(dir_cont / "last_state.pt", map_location="cpu", weights_only=True)
                st_split = torch.load(dir_split / "last_state.pt", map_location="cpu", weights_only=True)

                self.assertEqual(st_cont["step"], st_split["step"])
                self.assertEqual(st_cont["epoch"], st_split["epoch"])
                self.assertEqual(st_cont["sampler_cursor"], st_split["sampler_cursor"])
                self.assertEqual(st_cont["loss_history"], st_split["loss_history"])
                self.assertEqual(st_cont["scaler_state_dict"], st_split["scaler_state_dict"])
                self.assertTrue(torch.equal(st_cont["torch_cpu_rng"], st_split["torch_cpu_rng"]))
                # Rev 2 (#776): py_random_state & np_random_state saved & restored bit-identically
                self.assertIn("py_random_state", st_cont)
                self.assertIn("np_random_state", st_cont)
                self.assertEqual(st_cont["py_random_state"], st_split["py_random_state"])
                self.assertEqual(st_cont["np_random_state"], st_split["np_random_state"])

                for pg_c, pg_s in zip(
                    st_cont["optimizer_state_dict"]["param_groups"],
                    st_split["optimizer_state_dict"]["param_groups"],
                ):
                    self.assertEqual(pg_c["lr"], pg_s["lr"])

                for k in st_cont["model_state_dict"]:
                    self.assertTrue(
                        torch.equal(st_cont["model_state_dict"][k], st_split["model_state_dict"][k]),
                        f"[{label}] Raw weight drift after resume on {k}",
                    )
                for k in st_cont["ema_state_dict"]:
                    self.assertTrue(
                        torch.equal(st_cont["ema_state_dict"][k], st_split["ema_state_dict"][k]),
                        f"[{label}] EMA weight drift after resume on {k}",
                    )

                torch.manual_seed(42)
                init_sd = build_ifnet_anime_v3(device="cpu").state_dict()
                for k, v0 in init_sd.items():
                    if k.startswith(("backbone.encode.", "backbone.block0.")):
                        self.assertTrue(
                            torch.equal(v0, st_split["model_state_dict"][k]),
                            f"[{label}] Frozen {k} changed!",
                        )
                b1_max_delta = max(
                    float((st_split["model_state_dict"][k] - init_sd[k]).abs().max().item())
                    for k in init_sd
                    if k.startswith("backbone.block1.") and init_sd[k].is_floating_point()
                )
                if "block1" in unfrozen:
                    self.assertGreater(b1_max_delta, 0.0, f"[{label}] Expected block1 to update")
                else:
                    self.assertEqual(b1_max_delta, 0.0, f"[{label}] Expected block1 to stay bit-identical")

    def test_05_symmetric_resume_signature_rejection_all_axes(self) -> None:
        import torch

        rows = _make_mock_rows(4)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            base_kw = dict(
                mode="g2_screen",
                arm="C",
                train_rows=rows,
                data_root=td_p,
                patch_root=td_p,
                teacher_manifest=None,
                teacher_shards_root=None,
                backbone_ckpt=None,
                device="cpu",
                dry_run_mock=True,
                crop_size=64,
                effective_batch=2,
                microbatch=1,
                total_steps=4,
                augment=False,
                seed=42,
                num_workers=0,
                prefetch_factor=1,
                pin_memory=False,
                save_every_steps=1,
                w_teacher_flow=0.05,
                w_clean_anchor=1.0,
                context_mode="fullframe",
                context_margin=192,
                enforce_exact_counts=False,
            )

            dir_a = td_p / "sig_a"
            tr3._run_training_loop(
                out_dir=dir_a,
                resume=False,
                max_steps_override=1,
                w_clean_flow_anchor=0.05,
                unfrozen_blocks=("block2", "block3", "block4"),
                lr_backbone=3e-5,
                block1_grad_ckpt=False,
                **base_kw,
            )

            for overrides in (
                {"unfrozen_blocks": ("block1", "block2", "block3", "block4")},
                {"w_clean_flow_anchor": 0.0},
                {"lr_backbone": 6e-5},
                {"block1_grad_ckpt": True},
            ):
                kw = {
                    **base_kw,
                    "w_clean_flow_anchor": 0.05,
                    "unfrozen_blocks": ("block2", "block3", "block4"),
                    "lr_backbone": 3e-5,
                    "block1_grad_ckpt": False,
                    **overrides,
                }
                with self.assertRaises(ValueError, msg=f"Should reject resume for {overrides}"):
                    tr3._run_training_loop(out_dir=dir_a, resume=True, max_steps_override=2, **kw)

            dir_b = td_p / "sig_b"
            tr3._run_training_loop(
                out_dir=dir_b,
                resume=False,
                max_steps_override=1,
                w_clean_flow_anchor=0.05,
                unfrozen_blocks=("block1", "block2", "block3", "block4"),
                lr_backbone=3e-5,
                block1_grad_ckpt=False,
                **base_kw,
            )
            with self.assertRaises(ValueError):
                tr3._run_training_loop(
                    out_dir=dir_b,
                    resume=True,
                    max_steps_override=2,
                    w_clean_flow_anchor=0.05,
                    unfrozen_blocks=("block2", "block3", "block4"),
                    lr_backbone=3e-5,
                    block1_grad_ckpt=False,
                    **base_kw,
                )

            st_p = dir_a / "last_state.pt"
            st = torch.load(st_p, map_location="cpu", weights_only=True)
            exp_sig = dict(st["signature"])

            p_extra = td_p / "extra_key_state.pt"
            torch.save(dict(st, signature={**exp_sig, "unexpected_extra_key": 123}), p_extra)
            with self.assertRaisesRegex(ValueError, "simetris|ekstra"):
                tr3._load_and_validate_train_state(p_extra, expected_signature=exp_sig)

            sig_legacy = {
                k: v for k, v in exp_sig.items() if k not in ("unfrozen_blocks", "w_clean_flow_anchor", "block1_grad_ckpt")
            }
            p_legacy = td_p / "legacy_wf31_state.pt"
            torch.save(dict(st, signature=sig_legacy), p_legacy)
            with self.assertRaisesRegex(ValueError, "kunci hilang"):
                tr3._load_and_validate_train_state(p_legacy, expected_signature=exp_sig)

            p_schema = td_p / "bad_schema_state.pt"
            torch.save(dict(st, signature={**exp_sig, "fullframe_base_cache_schema": "wf30_old_v1"}), p_schema)
            with self.assertRaises(ValueError):
                tr3._load_and_validate_train_state(p_schema, expected_signature=exp_sig)

            p_digest = td_p / "bad_digest_state.pt"
            torch.save(dict(st, signature={**exp_sig, "code_digest": "0" * 64}), p_digest)
            with self.assertRaises(ValueError):
                tr3._load_and_validate_train_state(p_digest, expected_signature=exp_sig)

    def test_06_pregate_proof_fail_closed_in_eval_dev_and_wf31_compat(self) -> None:
        import torch
        from model.IFNet_AnimeV3 import build_ifnet_anime_v3, save_anime_v3_checkpoint

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            m = build_ifnet_anime_v3(device="cpu")
            ema_sd = {k: v.detach().clone() for k, v in m.state_dict().items()}

            wf32_ckpt = save_anime_v3_checkpoint(
                m,
                td_p / "ema_wf32_winner.pt",
                metadata={
                    "wf_version": "wf32",
                    "mode": "g2_train_sterile",
                    "arm": "C",
                    "step": 1528,
                    "epoch": 4,
                    "signature": {
                        "unfrozen_blocks": ["block2", "block3", "block4"],
                        "w_clean_flow_anchor": 0.05,
                        "total_steps": 1528,
                    },
                },
                ema_state_dict=ema_sd,
            )
            wf32_sha = _sha256_file(wf32_ckpt)

            wf31_ckpt = save_anime_v3_checkpoint(
                m,
                td_p / "ema_wf31_legacy.pt",
                metadata={"mode": "g2_screen", "arm": "C", "step": 1528, "epoch": 4},
                ema_state_dict=ema_sd,
            )

            # #771/#778: _is_wf32_checkpoint fail-closed on empty metadata, missing/blank mode, top-level meta WF32 keys, stripped metadata, or corrupt file
            top_unfrozen_ckpt = td_p / "top_unfrozen_only.pt"
            torch.save(
                {
                    "model_state_dict": m.state_dict(),
                    "ema_state_dict": ema_sd,
                    "unfrozen_blocks": ["block1", "block2", "block3", "block4"],
                    "metadata": {"mode": "g2_screen", "step": 1528},
                },
                top_unfrozen_ckpt,
            )
            self.assertTrue(tr3._is_wf32_checkpoint(top_unfrozen_ckpt))

            for cname, meta_payload in (
                ("empty_meta", {}),
                ("missing_mode", {"step": 1528}),
                ("blank_mode", {"mode": "   ", "step": 1528}),
                ("top_meta_cfa", {"mode": "g2_screen", "w_clean_flow_anchor": 0.05}),
                ("top_meta_unfrozen", {"mode": "g2_screen", "unfrozen_blocks": ["block1", "block2", "block3", "block4"]}),
                ("top_meta_b1ckpt", {"mode": "g2_screen", "block1_grad_ckpt": True}),
            ):
                p_bad_meta = td_p / f"ckpt_{cname}.pt"
                torch.save({"model_state_dict": m.state_dict(), "ema_state_dict": ema_sd, "metadata": meta_payload}, p_bad_meta)
                self.assertTrue(tr3._is_wf32_checkpoint(p_bad_meta), f"_is_wf32_checkpoint must fail-closed on {cname}")

            stripped_meta_ckpt = td_p / "stripped_meta.pt"
            torch.save({"model_state_dict": m.state_dict(), "ema_state_dict": ema_sd}, stripped_meta_ckpt)
            self.assertTrue(tr3._is_wf32_checkpoint(stripped_meta_ckpt))

            corrupt_ckpt = td_p / "corrupt_ckpt.pt"
            corrupt_ckpt.write_bytes(b"not-a-valid-torch-checkpoint")
            self.assertTrue(tr3._is_wf32_checkpoint(corrupt_ckpt))
            self.assertFalse(tr3._is_wf32_checkpoint(wf31_ckpt))

            eval_calls: List[str] = []

            def _stub_g2_eval(ckpt_p: Path) -> Dict[str, Any]:
                eval_calls.append(str(ckpt_p))
                return {
                    "recovery_all_damaged": 0.05,
                    "recovery_ci95": {"mean": 0.05, "ci95_lo": 0.02, "ci95_hi": 0.08, "n_clips": 16, "valid": True},
                    "net_flow_miss_recovery": 0.02,
                    "delta_lpips_clean": -0.005,
                    "delta_line_f1_1px": -0.002,
                    "delta_line_f1_1px_ci95": {"mean": -0.002, "ci95_lo": -0.004, "ci95_hi": 0.0, "n_clips": 16, "valid": True},
                    "delta_psnr_db": 0.1,
                }

            # 1) WF #32 checkpoint without --pregate-proof-json -> MUST fail BEFORE invoking g2_eval_fn
            with self.assertRaises(ValueError):
                tr3.run_anime_v3_pipeline(
                    mode="eval_dev",
                    data_root=td_p,
                    out_dir=td_p / "eval_dev_run0",
                    eval_ckpt=wf32_ckpt,
                    dry_run_mock=True,
                    g2_eval_fn=_stub_g2_eval,
                )
            self.assertEqual(eval_calls, [], "g2_eval_fn must NOT be invoked when pregate proof is missing")

            # 2) Hermetic proof generation (#775/#778/M1/M2) & fail-closed checks on ckpt/eval_json
            sterile_ev_data = _make_passing_sterile_eval_json(wf32_sha)
            sterile_ev_p = _write_json(td_p / "sterile_eval_rand64.json", sterile_ev_data)
            sterile_ev_sha = _sha256_file(sterile_ev_p)
            good_pj = td_p / "good_proof.json"
            built_proof = tr3.build_wf32_pregate_proof(sterile_ev_p, wf32_ckpt, good_pj)
            self.assertTrue(built_proof["passed"])
            self.assertEqual(built_proof["schema_version"], tr3.WF32_PREGATE_PROOF_SCHEMA_VERSION)
            self.assertEqual(built_proof["ema_ckpt_sha256"], wf32_sha)
            self.assertEqual(built_proof["eval_json_sha256"], sterile_ev_sha)
            self.assertEqual(built_proof["eval_json_path"], str(sterile_ev_p.resolve()))
            self.assertEqual(built_proof["ckpt_metadata_step"], 1528)

            # Reject checkpoint with empty/missing ema_state_dict, step != 1528, wrong mode, or wrong signature.total_steps (#771/M1/M2)
            no_ema_ckpt = td_p / "no_ema_wf32.pt"
            torch.save(
                {"model_state_dict": m.state_dict(), "ema_state_dict": {}, "metadata": {"wf_version": "wf32", "mode": "g2_train_sterile", "step": 1528}},
                no_ema_ckpt,
            )
            with self.assertRaises(ValueError):
                tr3.build_wf32_pregate_proof(sterile_ev_p, no_ema_ckpt, td_p / "no_ema_proof.json")
            with self.assertRaises(ValueError):
                tr3.verify_wf32_pregate_proof(good_pj, no_ema_ckpt)

            step764_ckpt = save_anime_v3_checkpoint(
                m,
                td_p / "ema_wf32_step764.pt",
                metadata={"wf_version": "wf32", "mode": "g2_train_sterile", "arm": "C", "step": 764, "epoch": 2},
                ema_state_dict=ema_sd,
            )
            with self.assertRaises(ValueError):
                tr3.build_wf32_pregate_proof(sterile_ev_p, step764_ckpt, td_p / "step764_proof.json")
            with self.assertRaises(ValueError):
                tr3.verify_wf32_pregate_proof(good_pj, step764_ckpt)

            wrong_mode_ckpt = save_anime_v3_checkpoint(
                m,
                td_p / "ema_wf32_wrong_mode.pt",
                metadata={
                    "wf_version": "wf32",
                    "mode": "g2_screen",
                    "arm": "C",
                    "step": 1528,
                    "epoch": 4,
                    "signature": {"total_steps": 1528, "w_clean_flow_anchor": 0.05},
                },
                ema_state_dict=ema_sd,
            )
            ev_wrong_mode_p = _write_json(
                td_p / "ev_wrong_mode.json", _make_passing_sterile_eval_json(_sha256_file(wrong_mode_ckpt))
            )
            with self.assertRaises(ValueError):
                tr3.build_wf32_pregate_proof(ev_wrong_mode_p, wrong_mode_ckpt, td_p / "wrong_mode_proof.json")

            wrong_total_ckpt = save_anime_v3_checkpoint(
                m,
                td_p / "ema_wf32_wrong_total_steps.pt",
                metadata={
                    "wf_version": "wf32",
                    "mode": "g2_train_sterile",
                    "arm": "C",
                    "step": 1528,
                    "epoch": 4,
                    "signature": {"total_steps": 764, "w_clean_flow_anchor": 0.05},
                },
                ema_state_dict=ema_sd,
            )
            ev_wrong_total_p = _write_json(
                td_p / "ev_wrong_total.json", _make_passing_sterile_eval_json(_sha256_file(wrong_total_ckpt))
            )
            with self.assertRaises(ValueError):
                tr3.build_wf32_pregate_proof(ev_wrong_total_p, wrong_total_ckpt, td_p / "wrong_total_proof.json")

            # Reject sterile eval JSON violating gates (1)-(4), #778 strict split/dclean_outside rules, or ema_ckpt_sha256 binding
            bad_eval_muts: List[tuple[str, Dict[str, Any]]] = [
                ("mock_true", {**sterile_ev_data, "dry_run_mock": True}),
                ("dev_decoded_1", {**sterile_ev_data, "dev_unseen_frames_decoded": 1}),
                ("dev_eval_true", {**sterile_ev_data, "dev_unseen_evaluated": True}),
                ("ev_ckpt_sha_missing", {k: v for k, v in sterile_ev_data.items() if k != "ema_ckpt_sha256"}),
                ("ev_ckpt_sha_wrong", {**sterile_ev_data, "ema_ckpt_sha256": "c" * 64}),
                ("flat_dict_no_rand64", {**sterile_ev_data["train_rand64"], "dry_run_mock": False, "dev_unseen_frames_decoded": 0, "dev_unseen_evaluated": False, "ema_ckpt_sha256": wf32_sha, "ctrl_seen_14": sterile_ev_data["ctrl_seen_14"]}),
                ("empty_train_rand64_with_alias", {**sterile_ev_data, "train_rand64": {}, "rand64": sterile_ev_data["train_rand64"]}),
                ("ctrl_missing", {k: v for k, v in sterile_ev_data.items() if k != "ctrl_seen_14"}),
                ("ctrl_empty_with_alias", {**sterile_ev_data, "ctrl_seen_14": {}, "ctrl_seen": sterile_ev_data["ctrl_seen_14"]}),
                ("r64_dclean_outside_missing", {**sterile_ev_data, "train_rand64": {k: v for k, v in sterile_ev_data["train_rand64"].items() if k != "dclean_outside"}}),
                ("ctrl_dclean_outside_missing", {**sterile_ev_data, "ctrl_seen_14": {k: v for k, v in sterile_ev_data["ctrl_seen_14"].items() if k != "dclean_outside"}}),
                ("ctrl_dclean_outside_fail", {**sterile_ev_data, "ctrl_seen_14": {**sterile_ev_data["ctrl_seen_14"], "dclean_outside": 0.0012}}),
                ("gate1_flow_rec", {**sterile_ev_data, "train_rand64": {**sterile_ev_data["train_rand64"], "flow_only_rec_all": 0.0149}}),
                ("gate1_full_rec", {**sterile_ev_data, "train_rand64": {**sterile_ev_data["train_rand64"], "full_rec_all": 0.0349}}),
                ("gate2_clean_lf1", {**sterile_ev_data, "train_rand64": {**sterile_ev_data["train_rand64"], "flow_only_clean_line_f1_ci95_lo": -0.038}}),
                ("gate3_all_lf1", {**sterile_ev_data, "train_rand64": {**sterile_ev_data["train_rand64"], "all_delta_line_f1": -0.011}}),
                ("gate3_all_hi", {**sterile_ev_data, "train_rand64": {**sterile_ev_data["train_rand64"], "all_delta_line_f1_ci95_hi": -0.0051}}),
                ("gate4_dclean", {**sterile_ev_data, "train_rand64": {**sterile_ev_data["train_rand64"], "full_dclean": 0.0011}}),
                ("ctrl_clean_lf1", {**sterile_ev_data, "ctrl_seen_14": {**sterile_ev_data["ctrl_seen_14"], "flow_only_clean_line_f1_ci95_lo": -0.090}}),
            ]
            for ename, epayload in bad_eval_muts:
                bad_ev_p = _write_json(td_p / f"bad_eval_{ename}.json", epayload)
                with self.assertRaises(ValueError, msg=f"build_wf32_pregate_proof should reject {ename}"):
                    tr3.build_wf32_pregate_proof(bad_ev_p, wf32_ckpt, td_p / f"bad_built_{ename}.json")
                # Even if a forged proof manually sets passed=True + matching eval_json_sha256, verifier MUST reject!
                forged_pj = _write_json(
                    td_p / f"forged_proof_{ename}.json",
                    {**built_proof, "eval_json_path": str(bad_ev_p), "eval_json_sha256": _sha256_file(bad_ev_p)},
                )
                with self.assertRaises(ValueError, msg=f"verify_wf32_pregate_proof should reject forged {ename}"):
                    tr3.verify_wf32_pregate_proof(forged_pj, wf32_ckpt)

            # 3) Forged / incomplete proof JSON variants -> all rejected fail-closed
            bad_cases: List[tuple[str, Any]] = [
                ("not_dict", [1, 2, 3]),
                ("schema_missing", {k: v for k, v in built_proof.items() if k != "schema_version"}),
                ("schema_wrong", {**built_proof, "schema_version": "wf32_pregate_proof_v0"}),
                ("passed_false", {**built_proof, "passed": False}),
                ("passed_int_1", {**built_proof, "passed": 1}),
                ("mock_true", {**built_proof, "dry_run_mock": True}),
                ("mock_none", {**built_proof, "dry_run_mock": None}),
                ("mock_int0", {**built_proof, "dry_run_mock": 0}),
                ("step_764", {**built_proof, "step": 764}),
                ("step_1527", {**built_proof, "step": 1527}),
                ("step_bool", {**built_proof, "step": True}),
                ("step_str", {**built_proof, "step": "1528"}),
                ("meta_step_missing", {k: v for k, v in built_proof.items() if k != "ckpt_metadata_step"}),
                ("meta_step_764", {**built_proof, "ckpt_metadata_step": 764}),
                ("dev_frames_1", {**built_proof, "dev_unseen_frames_decoded": 1}),
                ("dev_frames_bool", {**built_proof, "dev_unseen_frames_decoded": False}),
                ("dev_eval_true", {**built_proof, "dev_unseen_evaluated": True}),
                ("dev_eval_int0", {**built_proof, "dev_unseen_evaluated": 0}),
                ("sha_wrong", {**built_proof, "ema_ckpt_sha256": "a" * 64}),
                ("sha_nonhex", {**built_proof, "ema_ckpt_sha256": "z" * 64}),
                ("sha_short", {**built_proof, "ema_ckpt_sha256": wf32_sha[:32]}),
                ("eval_path_missing", {k: v for k, v in built_proof.items() if k != "eval_json_path"}),
                ("eval_sha_wrong", {**built_proof, "eval_json_sha256": "b" * 64}),
                ("eval_sha_nonhex", {**built_proof, "eval_json_sha256": "g" * 64}),
                ("eval_sha_short", {**built_proof, "eval_json_sha256": sterile_ev_sha[:32]}),
            ]
            for name, payload in bad_cases:
                pj = _write_json(td_p / f"bad_proof_{name}.json", payload)
                with self.assertRaises(ValueError, msg=f"Should reject bad proof: {name}"):
                    tr3.verify_wf32_pregate_proof(pj, wf32_ckpt)

            missing_ev_pj = _write_json(
                td_p / "missing_ev_path_proof.json",
                {**built_proof, "eval_json_path": str(td_p / "does_not_exist.json")},
            )
            with self.assertRaises(FileNotFoundError):
                tr3.verify_wf32_pregate_proof(missing_ev_pj, wf32_ckpt)

            with self.assertRaises(FileNotFoundError):
                tr3.verify_wf32_pregate_proof(td_p / "missing_proof.json", wf32_ckpt)

            bad_json_p = td_p / "corrupt.json"
            bad_json_p.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(ValueError):
                tr3.verify_wf32_pregate_proof(bad_json_p, wf32_ckpt)

            # 4) Valid hermetic proof passes & runs eval_dev (even with 'eval_dev' in --out-dir)
            verified = tr3.verify_wf32_pregate_proof(good_pj, wf32_ckpt)
            self.assertEqual(verified["ema_ckpt_sha256"], wf32_sha)
            self.assertEqual(verified["eval_json_sha256"], sterile_ev_sha)
            self.assertEqual(verified["step"], 1528)
            self.assertEqual(verified["ckpt_metadata_step"], 1528)
            self.assertEqual(verified["dev_unseen_frames_decoded"], 0)
            self.assertFalse(verified["dev_unseen_evaluated"])

            # 1-byte tamper on sterile_ev_p after proof build MUST invalidate proof immediately
            orig_ev_bytes = sterile_ev_p.read_bytes()
            sterile_ev_p.write_bytes(orig_ev_bytes + b" ")
            with self.assertRaisesRegex(ValueError, "eval_json_sha256"):
                tr3.verify_wf32_pregate_proof(good_pj, wf32_ckpt)
            sterile_ev_p.write_bytes(orig_ev_bytes)

            splits_d = td_p / "splits"
            splits_d.mkdir()
            dev_rows, ctrl_rows = _make_dev_ctrl_rows()
            train_rows = _make_mock_rows(4)

            def _write_csv(path: Path, rlist: List[Dict[str, Any]]) -> str:
                with path.open("w", newline="", encoding="utf-8") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(rlist[0].keys()))
                    w.writeheader()
                    w.writerows(rlist)
                return _sha256_file(path)

            sha_tr = _write_csv(splits_d / "wf30_train_1529_manifest.csv", train_rows)
            sha_dv = _write_csv(splits_d / "wf30_dev_unseen_16_manifest.csv", dev_rows)
            sha_ct = _write_csv(splits_d / "wf30_ctrl_seen_14_manifest.csv", ctrl_rows)
            _write_json(
                splits_d / "wf30_split_audit.json",
                {
                    "schema_version": "wf30_anime_v3_split_v2",
                    "counts": {"train_1529": len(train_rows), "dev_unseen": len(dev_rows), "ctrl_seen": len(ctrl_rows)},
                    "frame_hashes_checked": True,
                    "eval_manifests_checked": True,
                    "eval_manifest_files_found": True,
                    "overlaps": {
                        "train_vs_dev_series": [],
                        "train_vs_dev_episode": [],
                        "train_vs_dev_clip": [],
                        "train_vs_dev_frame_hash": [],
                        "train_vs_ctrl_clip": [],
                        "train_vs_ctrl_frame_hash": [],
                        "train_vs_ctrl_source_range": [],
                        "train_vs_val_test_clip": [],
                        "train_vs_val_test_series": [],
                        "train_vs_hold24_series": [],
                    },
                    "output_csv_sha256": {
                        "wf30_train_1529_manifest.csv": sha_tr,
                        "wf30_dev_unseen_16_manifest.csv": sha_dv,
                        "wf30_ctrl_seen_14_manifest.csv": sha_ct,
                    },
                },
            )

            out_wf32 = tr3.run_anime_v3_pipeline(
                mode="eval_dev",
                data_root=td_p,
                splits_dir=splits_d,
                use_prebuilt_splits=True,
                out_dir=td_p / "wf32_eval_dev_attempt2",
                eval_ckpt=wf32_ckpt,
                pregate_proof_json=good_pj,
                dry_run_mock=True,
                g2_eval_fn=_stub_g2_eval,
            )
            self.assertTrue(out_wf32["passed"])
            self.assertEqual(out_wf32["pregate_proof"]["ema_ckpt_sha256"], wf32_sha)
            self.assertEqual(len(eval_calls), 1)

            # 1-byte tamper on wf32_ckpt invalidates proof immediately
            tampered_ckpt = td_p / "ema_wf32_tampered.pt"
            raw_b = bytearray(wf32_ckpt.read_bytes())
            raw_b[-1] ^= 0x01
            tampered_ckpt.write_bytes(bytes(raw_b))
            with self.assertRaises(ValueError):
                tr3.verify_wf32_pregate_proof(good_pj, tampered_ckpt)

            # Legacy WF #31 checkpoint allowed without --pregate-proof-json
            out_wf31 = tr3.run_anime_v3_pipeline(
                mode="eval_dev",
                data_root=td_p,
                splits_dir=splits_d,
                use_prebuilt_splits=True,
                out_dir=td_p / "wf31_eval_dev_compat",
                eval_ckpt=wf31_ckpt,
                pregate_proof_json=None,
                dry_run_mock=True,
                g2_eval_fn=_stub_g2_eval,
            )
            self.assertTrue(out_wf31["passed"])
            self.assertNotIn("pregate_proof", out_wf31)

    def test_07_sterile_out_dir_guard_blocks_dev_ctrl_seen_allows_eval_dev(self) -> None:
        sterile_modes = ("g0_probe", "g1_overfit", "g1_overfit_ext", "g2_screen", "train_full", "custom_sterile_mode")
        forbidden_names = (
            "runs/my_dev_run",
            "runs/dev",
            "runs/dev0",
            "runs/dev1_probe",
            "runs/devunseen_check",
            "runs/evaldev_attempt",
            "runs/ctrl_seen_check",
            "runs/ctrl-seen-check",
            "runs/armA_ctrl_seen",
            "runs/check-dev-01",
        )
        for mode in sterile_modes:
            for bad in forbidden_names:
                with self.assertRaises(ValueError, msg=f"mode={mode} should reject {bad}"):
                    tr3.validate_sterile_out_dir(bad, mode=mode)
            self.assertEqual(
                tr3.validate_sterile_out_dir("runs/wf32_arm_a_sterile", mode=mode),
                Path("runs/wf32_arm_a_sterile"),
            )

        # #772: absolute ancestor directory named 'dev' MUST NOT trigger false-positive when tail path is sterile
        with tempfile.TemporaryDirectory() as td:
            ancestor_dev_safe = Path(td) / "dev" / "workspace" / "runs" / "wf32_arm_a_sterile"
            self.assertEqual(
                tr3.validate_sterile_out_dir(ancestor_dev_safe, mode="g0_probe"),
                ancestor_dev_safe,
            )
            tail_dev_bad = Path(td) / "workspace" / "dev0" / "wf32_arm_a_sterile"
            with self.assertRaises(ValueError):
                tr3.validate_sterile_out_dir(tail_dev_bad, mode="g0_probe")

        for ok_eval in ("runs/wf32_eval_dev", "runs/attempt2_dev_unseen", "runs/dev0"):
            self.assertEqual(tr3.validate_sterile_out_dir(ok_eval, mode="eval_dev"), Path(ok_eval))

    def test_08_online_anchor_step0_residual_augment_fail_closed_and_g0(self) -> None:
        rows = _make_mock_rows(4)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            with self.assertRaises(ValueError):
                tr3._run_training_loop(
                    mode="g2_screen",
                    arm="C",
                    train_rows=rows,
                    data_root=td_p,
                    patch_root=td_p,
                    out_dir=td_p / "aug_fail",
                    teacher_manifest=None,
                    teacher_shards_root=None,
                    backbone_ckpt=None,
                    device="cpu",
                    dry_run_mock=True,
                    crop_size=64,
                    effective_batch=2,
                    microbatch=1,
                    total_steps=2,
                    augment=True,
                    seed=42,
                    num_workers=0,
                    prefetch_factor=1,
                    pin_memory=False,
                    resume=False,
                    save_every_steps=1,
                    w_clean_flow_anchor=0.05,
                    context_mode="fullframe",
                    context_margin=192,
                    enforce_exact_counts=False,
                )

            g0_a = tr3.run_g0_probe(
                data_root=td_p,
                out_dir=td_p / "g0_arm_a",
                device="cpu",
                dry_run_mock=True,
                seed=42,
                w_teacher_flow=0.05,
                w_clean_anchor=1.0,
                w_clean_flow_anchor=0.05,
                unfrozen_blocks=("block2", "block3", "block4"),
                lr_backbone=3e-5,
                block1_grad_ckpt=False,
                context_mode="fullframe",
                context_margin=192,
            )
            self.assertTrue(g0_a["passed"])
            self.assertTrue(g0_a["step0_anchor_residual_passed"])
            self.assertLessEqual(g0_a["step0_anchor_residual"]["mean_px"], 1e-4)
            self.assertLessEqual(g0_a["step0_anchor_residual"]["max_px"], 1e-2)
            self.assertEqual(g0_a["block1_grad_norm"], 0.0)
            self.assertTrue(g0_a["frozen_early_blocks_zero_grad"])

            g0_b = tr3.run_g0_probe(
                data_root=td_p,
                out_dir=td_p / "g0_arm_b",
                device="cpu",
                dry_run_mock=True,
                seed=42,
                w_teacher_flow=0.05,
                w_clean_anchor=1.0,
                w_clean_flow_anchor=0.05,
                unfrozen_blocks=("block1", "block2", "block3", "block4"),
                lr_backbone=3e-5,
                block1_grad_ckpt=True,
                context_mode="fullframe",
                context_margin=192,
            )
            self.assertTrue(g0_b["passed"])
            self.assertTrue(g0_b["step0_anchor_residual_passed"])
            self.assertGreater(g0_b["block1_grad_norm"], 0.0)
            self.assertTrue(g0_b["frozen_early_blocks_zero_grad"])

            tr_res = tr3._run_training_loop(
                mode="g2_screen",
                arm="C",
                train_rows=rows,
                data_root=td_p,
                patch_root=td_p,
                out_dir=td_p / "arm_a_gradlog",
                teacher_manifest=None,
                teacher_shards_root=None,
                backbone_ckpt=None,
                device="cpu",
                dry_run_mock=True,
                crop_size=64,
                effective_batch=2,
                microbatch=1,
                total_steps=4,
                augment=False,
                seed=42,
                num_workers=0,
                prefetch_factor=1,
                pin_memory=False,
                resume=False,
                save_every_steps=2,
                w_teacher_flow=0.05,
                w_clean_anchor=1.0,
                w_clean_flow_anchor=0.05,
                unfrozen_blocks=("block2", "block3", "block4"),
                context_mode="fullframe",
                context_margin=192,
                enforce_exact_counts=False,
            )
            self.assertLessEqual(tr_res["step0_anchor_residual"]["mean_px"], 1e-4)
            self.assertIn("loss_clean_flow_anchor", tr_res["grad_norms_step0"])
            self.assertIn("loss_teacher_flow", tr_res["grad_norms_step0"])
            self.assertIn("loss_clean_anchor", tr_res["grad_norms_step0"])
            self.assertGreaterEqual(len(tr_res["grad_norms_periodic"]), 1)
            for rec in tr_res["grad_norms_periodic"]:
                self.assertIn("loss_clean_flow_anchor", rec)
                self.assertIn("loss_teacher_flow", rec)
                self.assertIn("loss_clean_anchor", rec)

    def test_09_shared_fullframe_base_cache_preserved_and_bit_equal_verifier(self) -> None:
        rows = _make_mock_rows(4)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            shared_dir = td_p / "shared_cache_v2"
            shared_dir_b = td_p / "shared_cache_v2_copy"

            tr3.build_or_verify_fullframe_base_cache(
                rows,
                cache_dir=shared_dir,
                mode="g2_screen",
                enforce_exact_counts=False,
                backbone_ckpt=None,
                crop_size=64,
                device="cpu",
                dry_run_mock=True,
                seed=42,
            )
            before_shas = {p.name: _sha256_file(p) for p in sorted(shared_dir.iterdir()) if p.is_file()}
            self.assertIn("fullframe_base_cache_manifest.json", before_shas)

            out_a = td_p / "arm_a_run"
            out_a.mkdir()
            stale_state = out_a / "last_state.pt"
            stale_state.write_bytes(b"stale")
            tr3._run_training_loop(
                mode="g2_screen",
                arm="C",
                train_rows=rows,
                data_root=td_p,
                patch_root=td_p,
                out_dir=out_a,
                teacher_manifest=None,
                teacher_shards_root=None,
                backbone_ckpt=None,
                device="cpu",
                dry_run_mock=True,
                crop_size=64,
                effective_batch=2,
                microbatch=1,
                total_steps=2,
                augment=False,
                seed=42,
                num_workers=0,
                prefetch_factor=1,
                pin_memory=False,
                resume=False,
                save_every_steps=2,
                w_clean_flow_anchor=0.05,
                fullframe_base_cache_dir=shared_dir,
                context_mode="fullframe",
                context_margin=192,
                enforce_exact_counts=False,
            )
            after_shas = {p.name: _sha256_file(p) for p in sorted(shared_dir.iterdir()) if p.is_file()}
            self.assertEqual(
                before_shas,
                after_shas,
                "Shared --fullframe-base-cache-dir must NEVER be touched by --no-resume",
            )
            self.assertNotEqual(stale_state.read_bytes(), b"stale")

            shutil.copytree(shared_dir, shared_dir_b)
            eq_res = tr3.verify_fullframe_base_cache_bit_equal(shared_dir, shared_dir_b)
            self.assertTrue(eq_res["passed"])
            self.assertEqual(eq_res["n_entries"], 4)

            # Mutate 1 pixel in base_s10_u8 AND update manifest SHA so only bit-equal check catches it
            man_b_p = shared_dir_b / "fullframe_base_cache_manifest.json"
            man_b = json.loads(man_b_p.read_text(encoding="utf-8"))
            first_tid = sorted(man_b["entries"].keys())[0]
            npz_p = shared_dir_b / man_b["entries"][first_tid]["rel_path"]
            with np.load(npz_p, allow_pickle=False) as z:
                b_arr = z["base_s10_u8"].copy()
                c_arr = z["clean_mask_u8"].copy()
                ib_arr = z["inner_box"].copy()
            b_arr[0, 0, 0] = np.uint8((int(b_arr[0, 0, 0]) + 1) % 256)
            np.savez(npz_p, base_s10_u8=b_arr, clean_mask_u8=c_arr, inner_box=ib_arr)
            man_b["entries"][first_tid]["sha256"] = _sha256_file(npz_p)
            man_b_p.write_text(json.dumps(man_b, indent=2), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "base_s10_u8"):
                tr3.verify_fullframe_base_cache_bit_equal(shared_dir, shared_dir_b)

            # Stale code_digest in shared cache MUST fail closed without overwriting
            stale_cache = td_p / "stale_run1_cache"
            shutil.copytree(shared_dir, stale_cache)
            sm_p = stale_cache / "fullframe_base_cache_manifest.json"
            sm = json.loads(sm_p.read_text(encoding="utf-8"))
            sm["code_digest"] = "deadbeef" * 8
            sm_p.write_text(json.dumps(sm, indent=2), encoding="utf-8")
            stale_sha_before = _sha256_file(sm_p)
            with self.assertRaisesRegex(ValueError, "code_digest"):
                tr3.build_or_verify_fullframe_base_cache(
                    rows,
                    cache_dir=stale_cache,
                    mode="g2_screen",
                    enforce_exact_counts=False,
                    backbone_ckpt=None,
                    crop_size=64,
                    device="cpu",
                    dry_run_mock=True,
                    seed=42,
                )
            self.assertEqual(
                _sha256_file(sm_p),
                stale_sha_before,
                "Stale cache must NOT be overwritten on digest mismatch",
            )

    def test_10_optimizer_lr_groups_block1_coarse_scale_and_new_modules_locked_3e4(self) -> None:
        from model.IFNet_AnimeV3 import build_ifnet_anime_v3

        for lr_bb in (3e-5, 6e-5):
            m = build_ifnet_anime_v3(device="cpu")
            arm_cfg = tr3.resolve_effective_loss_config("C")
            tr3._configure_arm_trainability(m, arm_cfg, unfrozen_blocks=("block1", "block2", "block3", "block4"))
            groups = tr3.build_locked_optimizer_param_groups(m, lr_backbone=lr_bb)
            summary = tr3._summarize_optimizer_group_lrs(groups)

            coarse_keys = [k for k in summary if "coarse" in k]
            fine_keys = [k for k in summary if "fine" in k]
            new_keys = [k for k in summary if ("vis" in k or "alpha" in k)]
            self.assertTrue(coarse_keys)
            self.assertTrue(fine_keys)
            self.assertTrue(new_keys)
            for k in coarse_keys:
                self.assertAlmostEqual(summary[k]["lr"], lr_bb * 0.25, places=12)
            for k in fine_keys:
                self.assertAlmostEqual(summary[k]["lr"], lr_bb, places=12)
            for k in new_keys:
                self.assertAlmostEqual(summary[k]["lr"], 3e-4, places=12)

            opt_param_ids = {id(p) for g in groups for p in g["params"]}
            for bname in ("encode", "block0"):
                for p in getattr(m.backbone, bname).parameters():
                    self.assertNotIn(id(p), opt_param_ids)

    def test_11_evaluator_g2_gate_locked_thresholds_and_nan_rejection(self) -> None:
        passing = {
            "recovery_all_damaged": 0.030,
            "recovery_ci95": {"mean": 0.030, "ci95_lo": 0.001, "ci95_hi": 0.060, "n_clips": 16, "valid": True},
            "net_flow_miss_recovery": 0.001,
            "delta_lpips_clean": 0.001,
            "delta_line_f1_1px": -0.010,
            "delta_line_f1_1px_ci95": {"mean": -0.010, "ci95_lo": -0.015, "ci95_hi": -0.005, "n_clips": 16, "valid": True},
            "delta_psnr_db": -0.05,
        }
        self.assertTrue(tr3.evaluate_g2_gate(passing)["passed"])

        for mut in (
            {"recovery_all_damaged": 0.0299},
            {"recovery_all_damaged": float("nan")},
            {"net_flow_miss_recovery": 0.0},
            {"delta_lpips_clean": 0.0011},
            {"delta_lpips_clean": float("nan")},
            {"delta_line_f1_1px": -0.0101},
            {"delta_psnr_db": -0.051},
        ):
            self.assertFalse(tr3.evaluate_g2_gate({**passing, **mut})["passed"], f"Gate should fail for {mut}")

    def test_12_g0_wf32_crop_lock_576_and_overhead_gate_blocker_768(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)

            # 1) WF #32 non-default: OOM at crop=576 MUST fail-closed with ZERO fallback to 512..320
            wf32_configs: List[tuple[str, Dict[str, Any]]] = [
                ("anchor_only", {"w_clean_flow_anchor": 0.05, "unfrozen_blocks": ("block2", "block3", "block4"), "block1_grad_ckpt": False, "lr_backbone": 3e-5}),
                ("arm_b_ckpt", {"w_clean_flow_anchor": 0.05, "unfrozen_blocks": ("block1", "block2", "block3", "block4"), "block1_grad_ckpt": True, "lr_backbone": 3e-5}),
                ("lr_6e5", {"w_clean_flow_anchor": 0.0, "unfrozen_blocks": ("block2", "block3", "block4"), "block1_grad_ckpt": False, "lr_backbone": 6e-5}),
            ]
            for label, cfg in wf32_configs:
                probed_crops: List[int] = []

                def _oom_at_576(csz: int, mb: int) -> tuple[bool, float, float, Any]:
                    probed_crops.append(int(csz))
                    if csz >= 576:
                        # Mirror exact CUDA OOM return tuple from _real_cuda_arm_c_vram_probe (L3271)
                        return False, float("inf"), float("nan"), None
                    return True, 5200.0, 1.0, 0.20

                out_oom = td_p / f"g0_oom_{label}"
                res_oom = tr3.run_g0_probe(
                    data_root=td_p,
                    out_dir=out_oom,
                    device="cpu",
                    dry_run_mock=True,
                    seed=42,
                    vram_probe_fn=_oom_at_576,
                    context_mode="fullframe",
                    context_margin=192,
                    **cfg,
                )
                self.assertTrue(res_oom["wf32_crop_locked_576"], f"[{label}] expected crop lock flag")
                self.assertEqual(set(probed_crops), {576}, f"[{label}] G0 must NEVER shrink crop below 576: {probed_crops}")
                self.assertIsNone(res_oom["selected_crop_size"])
                self.assertFalse(res_oom["passed"])
                # #779: OOM with explicit None overhead MUST clear anchor_online_overhead_ratio & fail overhead check when anchor > 0
                self.assertIsNone(res_oom["anchor_online_overhead_ratio"])
                if float(cfg["w_clean_flow_anchor"]) > 0.0:
                    self.assertFalse(res_oom["anchor_online_overhead_passed"])
                g0_disk = json.loads((out_oom / "g0_probe_result.json").read_text(encoding="utf-8"))
                self.assertFalse(g0_disk["passed"])
                self.assertIsNone(g0_disk["selected_crop_size"])
                self.assertIsNone(g0_disk["anchor_online_overhead_ratio"])

            # 2) Anchor overhead > 0.50 or non-finite MUST fail g0_passed; boundary == 0.50 passes
            for bad_oh in (0.5001, 0.75, float("nan"), float("inf")):
                res_oh_bad = tr3.run_g0_probe(
                    data_root=td_p,
                    out_dir=td_p / f"g0_oh_bad_{str(bad_oh).replace('.', '_')}",
                    device="cpu",
                    dry_run_mock=True,
                    seed=42,
                    w_clean_flow_anchor=0.05,
                    unfrozen_blocks=("block2", "block3", "block4"),
                    vram_probe_fn=lambda csz, mb, oh=bad_oh: (True, 5900.0, 1.2, oh),
                    context_mode="fullframe",
                    context_margin=192,
                )
                self.assertEqual(res_oh_bad["selected_crop_size"], 576)
                self.assertFalse(res_oh_bad["anchor_online_overhead_passed"], f"Should fail for overhead={bad_oh}")
                self.assertFalse(res_oh_bad["passed"], f"g0_passed must be False for overhead={bad_oh}")

            res_oh_ok = tr3.run_g0_probe(
                data_root=td_p,
                out_dir=td_p / "g0_oh_boundary_ok",
                device="cpu",
                dry_run_mock=True,
                seed=42,
                w_clean_flow_anchor=0.05,
                unfrozen_blocks=("block2", "block3", "block4"),
                vram_probe_fn=lambda csz, mb: (True, 5900.0, 1.2, 0.50),
                context_mode="fullframe",
                context_margin=192,
            )
            self.assertEqual(res_oh_ok["selected_crop_size"], 576)
            self.assertEqual(res_oh_ok["anchor_online_overhead_ratio"], 0.50)
            self.assertTrue(res_oh_ok["anchor_online_overhead_passed"])
            self.assertTrue(res_oh_ok["passed"])

            # 3) Legacy WF #30/31 default-OFF retains 576 -> 512 fallback compatibility
            legacy_crops: List[int] = []

            def _legacy_fallback(csz: int, mb: int) -> tuple[bool, float]:
                legacy_crops.append(int(csz))
                return (csz <= 512), (7100.0 if csz > 512 else 5500.0)

            res_leg = tr3.run_g0_probe(
                data_root=td_p,
                out_dir=td_p / "g0_legacy_fallback",
                device="cpu",
                dry_run_mock=True,
                seed=42,
                w_clean_flow_anchor=0.0,
                unfrozen_blocks=("block2", "block3", "block4"),
                lr_backbone=3e-5,
                block1_grad_ckpt=False,
                vram_probe_fn=_legacy_fallback,
                context_mode="fullframe",
                context_margin=192,
            )
            self.assertFalse(res_leg["wf32_crop_locked_576"])
            self.assertEqual(res_leg["selected_crop_size"], 512)
            self.assertIn(512, legacy_crops)
            self.assertTrue(res_leg["passed"])

    def test_13_cli_g2_train_full_zero_touch_dev_unseen_blocker_769_and_failfast_771(self) -> None:
        from model.IFNet_AnimeV3 import build_ifnet_anime_v3, save_anime_v3_checkpoint

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            m = build_ifnet_anime_v3(device="cpu")
            ema_sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
            wf32_ckpt = save_anime_v3_checkpoint(
                m,
                td_p / "ema_wf32_cli.pt",
                metadata={"wf_version": "wf32", "mode": "g2_screen", "arm": "C", "step": 1528, "epoch": 4},
                ema_state_dict=ema_sd,
            )

            cli_reject_cases: List[tuple[str, List[str]]] = [
                ("g2_anchor", ["--mode", "g2_screen", "--out-dir", str(td_p / "out_g2_a"), "--w-clean-flow-anchor", "0.05", "--dry-run-mock"]),
                ("g2_block1", ["--mode", "g2_screen", "--out-dir", str(td_p / "out_g2_b"), "--unfrozen-blocks", "block1,block2,block3,block4", "--dry-run-mock"]),
                ("g2_b1_ckpt", ["--mode", "g2_screen", "--out-dir", str(td_p / "out_g2_c"), "--block1-grad-ckpt", "--dry-run-mock"]),
                ("g2_lr6e5", ["--mode", "g2_screen", "--out-dir", str(td_p / "out_g2_d"), "--lr-backbone", "6e-5", "--dry-run-mock"]),
                ("g2_maxsteps_cli", ["--mode", "g2_screen", "--out-dir", str(td_p / "out_g2_e"), "--max-steps-override", "764", "--dry-run-mock"]),
                ("trainfull_anchor", ["--mode", "train_full", "--out-dir", str(td_p / "out_tf_a"), "--w-clean-flow-anchor", "0.05"]),
                ("trainfull_maxsteps_cli", ["--mode", "train_full", "--out-dir", str(td_p / "out_tf_b"), "--max-steps-override", "2", "--dry-run-mock"]),
                ("evaldev_no_proof_failfast", ["--mode", "eval_dev", "--out-dir", str(td_p / "out_eval_dev"), "--eval-ckpt", str(wf32_ckpt), "--dry-run-mock"]),
                ("sterile_outdir_bad_failfast", ["--mode", "g1_overfit", "--out-dir", str(td_p / "bad_dev0_out"), "--dry-run-mock"]),
            ]

            with (
                mock.patch.object(tr3, "build_g2_fullframe_evaluator") as mock_g2_ev,
                mock.patch.object(tr3, "build_and_audit_wf30_splits") as mock_splits_build,
                mock.patch.object(tr3, "load_and_verify_prebuilt_wf30_splits") as mock_splits_load,
            ):
                for cname, argv in cli_reject_cases:
                    with self.assertRaises(ValueError, msg=f"CLI main() must reject {cname}"):
                        tr3.main(argv)
                self.assertEqual(mock_g2_ev.call_count, 0, "build_g2_fullframe_evaluator MUST NEVER be called")
                self.assertEqual(mock_splits_build.call_count, 0, "splits builder MUST NOT run before fail-fast guards")
                self.assertEqual(mock_splits_load.call_count, 0, "prebuilt splits loader MUST NOT run before fail-fast guards")

                # Direct run_anime_v3_pipeline calls MUST also fail-closed with 0 evaluator/split calls
                for mode_name in ("g2_screen", "train_full"):
                    with self.assertRaises(ValueError):
                        tr3.run_anime_v3_pipeline(
                            mode=mode_name,
                            data_root=td_p,
                            out_dir=td_p / f"pipe_wf32_{mode_name}",
                            dry_run_mock=True,
                            w_clean_flow_anchor=0.05,
                        )
                    with self.assertRaises(ValueError):
                        tr3.run_anime_v3_pipeline(
                            mode=mode_name,
                            data_root=td_p,
                            out_dir=td_p / f"pipe_nonmock_maxsteps_{mode_name}",
                            dry_run_mock=False,
                            max_steps_override=764,
                        )
                self.assertEqual(mock_g2_ev.call_count, 0)
                self.assertEqual(mock_splits_build.call_count, 0)
                self.assertEqual(mock_splits_load.call_count, 0)

    def test_14_shared_cache_strict_readonly_empty_reject_and_verify_bit_equal_cli_774_771(self) -> None:
        rows = _make_mock_rows(4)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)

            # 1) CLI parser exposes --verify-cache-bit-equal-dir
            parsed = tr3.build_arg_parser().parse_args(
                ["--out-dir", str(td_p / "run_x"), "--verify-cache-bit-equal-dir", str(td_p / "ref_cache")]
            )
            self.assertEqual(parsed.verify_cache_bit_equal_dir, str(td_p / "ref_cache"))

            # 2) #774: empty/missing-manifest --fullframe-base-cache-dir MUST fail-closed (FileNotFoundError) & write 0 files
            empty_shared = td_p / "empty_shared_cache"
            empty_shared.mkdir()
            with self.assertRaises(FileNotFoundError):
                tr3._run_training_loop(
                    mode="g2_screen",
                    arm="C",
                    train_rows=rows,
                    data_root=td_p,
                    patch_root=td_p,
                    out_dir=td_p / "run_empty_shared",
                    teacher_manifest=None,
                    teacher_shards_root=None,
                    backbone_ckpt=None,
                    device="cpu",
                    dry_run_mock=True,
                    crop_size=64,
                    effective_batch=2,
                    microbatch=1,
                    total_steps=2,
                    augment=False,
                    seed=42,
                    num_workers=0,
                    prefetch_factor=1,
                    pin_memory=False,
                    resume=False,
                    save_every_steps=2,
                    fullframe_base_cache_dir=empty_shared,
                    context_mode="fullframe",
                    context_margin=192,
                    enforce_exact_counts=False,
                )
            self.assertEqual(list(empty_shared.iterdir()), [], "Strict read-only shared cache MUST NOT be written to")

            # 3) #771: verify_fullframe_base_cache_bit_equal MUST reject empty cache (n_entries == 0)
            empty_a = td_p / "empty_man_a"
            empty_b = td_p / "empty_man_b"
            empty_man = {
                "schema_version": tr3.FULLFRAME_BASE_CACHE_SCHEMA_VERSION,
                "n_entries": 0,
                "entries": {},
            }
            _write_json(empty_a / "fullframe_base_cache_manifest.json", empty_man)
            _write_json(empty_b / "fullframe_base_cache_manifest.json", empty_man)
            with self.assertRaisesRegex(ValueError, "kosong"):
                tr3.verify_fullframe_base_cache_bit_equal(empty_a, empty_b)

            # 4) #774: verify_cache_bit_equal_dir blocks training BEFORE step 0 on 1-pixel drift & passes when equal
            ref_cache = td_p / "run1_ref_cache"
            tr3.build_or_verify_fullframe_base_cache(
                rows,
                cache_dir=ref_cache,
                mode="g2_screen",
                enforce_exact_counts=False,
                backbone_ckpt=None,
                crop_size=64,
                device="cpu",
                dry_run_mock=True,
                seed=42,
            )
            ok_out = td_p / "run_verify_ok"
            res_ok = tr3._run_training_loop(
                mode="g2_screen",
                arm="C",
                train_rows=rows,
                data_root=td_p,
                patch_root=td_p,
                out_dir=ok_out,
                teacher_manifest=None,
                teacher_shards_root=None,
                backbone_ckpt=None,
                device="cpu",
                dry_run_mock=True,
                crop_size=64,
                effective_batch=2,
                microbatch=1,
                total_steps=2,
                augment=False,
                seed=42,
                num_workers=0,
                prefetch_factor=1,
                pin_memory=False,
                resume=False,
                save_every_steps=2,
                fullframe_base_cache_dir=ref_cache,
                verify_cache_bit_equal_dir=ref_cache,
                context_mode="fullframe",
                context_margin=192,
                enforce_exact_counts=False,
            )
            self.assertEqual(res_ok["step"], 2)

            drifted_ref = td_p / "run1_ref_drifted"
            shutil.copytree(ref_cache, drifted_ref)
            man_d_p = drifted_ref / "fullframe_base_cache_manifest.json"
            man_d = json.loads(man_d_p.read_text(encoding="utf-8"))
            first_tid = sorted(man_d["entries"].keys())[0]
            npz_p = drifted_ref / man_d["entries"][first_tid]["rel_path"]
            with np.load(npz_p, allow_pickle=False) as z:
                b_arr = z["base_s10_u8"].copy()
                c_arr = z["clean_mask_u8"].copy()
                ib_arr = z["inner_box"].copy()
            b_arr[0, 0, 0] = np.uint8((int(b_arr[0, 0, 0]) + 1) % 256)
            np.savez(npz_p, base_s10_u8=b_arr, clean_mask_u8=c_arr, inner_box=ib_arr)
            man_d["entries"][first_tid]["sha256"] = _sha256_file(npz_p)
            man_d_p.write_text(json.dumps(man_d, indent=2), encoding="utf-8")

            blocked_out = td_p / "run_verify_blocked"
            with self.assertRaisesRegex(ValueError, "base_s10_u8"):
                tr3._run_training_loop(
                    mode="g2_screen",
                    arm="C",
                    train_rows=rows,
                    data_root=td_p,
                    patch_root=td_p,
                    out_dir=blocked_out,
                    teacher_manifest=None,
                    teacher_shards_root=None,
                    backbone_ckpt=None,
                    device="cpu",
                    dry_run_mock=True,
                    crop_size=64,
                    effective_batch=2,
                    microbatch=1,
                    total_steps=2,
                    augment=False,
                    seed=42,
                    num_workers=0,
                    prefetch_factor=1,
                    pin_memory=False,
                    resume=False,
                    save_every_steps=2,
                    fullframe_base_cache_dir=ref_cache,
                    verify_cache_bit_equal_dir=drifted_ref,
                    context_mode="fullframe",
                    context_margin=192,
                    enforce_exact_counts=False,
                )
            self.assertFalse((blocked_out / "last_state.pt").exists(), "Training MUST stop before step 0 on cache mismatch")

    def test_15_g2_train_sterile_cli_zero_dev_touch_and_deterministic_resume(self) -> None:
        import torch

        rows = _make_mock_rows(4)
        dev_rows, ctrl_rows = _make_dev_ctrl_rows()
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            splits_d = td_p / "splits"
            splits_d.mkdir()

            def _write_csv(path: Path, rlist: List[Dict[str, Any]]) -> str:
                with path.open("w", newline="", encoding="utf-8") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(rlist[0].keys()))
                    w.writeheader()
                    w.writerows(rlist)
                return _sha256_file(path)

            sha_tr = _write_csv(splits_d / "wf30_train_1529_manifest.csv", rows)
            sha_dv = _write_csv(splits_d / "wf30_dev_unseen_16_manifest.csv", dev_rows)
            sha_ct = _write_csv(splits_d / "wf30_ctrl_seen_14_manifest.csv", ctrl_rows)
            _write_json(
                splits_d / "wf30_split_audit.json",
                {
                    "schema_version": "wf30_anime_v3_split_v2",
                    "counts": {"train_1529": len(rows), "dev_unseen": len(dev_rows), "ctrl_seen": len(ctrl_rows)},
                    "frame_hashes_checked": True,
                    "eval_manifests_checked": True,
                    "eval_manifest_files_found": True,
                    "overlaps": {
                        "train_vs_dev_series": [],
                        "train_vs_dev_episode": [],
                        "train_vs_dev_clip": [],
                        "train_vs_dev_frame_hash": [],
                        "train_vs_ctrl_clip": [],
                        "train_vs_ctrl_frame_hash": [],
                        "train_vs_ctrl_source_range": [],
                        "train_vs_val_test_clip": [],
                        "train_vs_val_test_series": [],
                        "train_vs_hold24_series": [],
                    },
                    "output_csv_sha256": {
                        "wf30_train_1529_manifest.csv": sha_tr,
                        "wf30_dev_unseen_16_manifest.csv": sha_dv,
                        "wf30_ctrl_seen_14_manifest.csv": sha_ct,
                    },
                },
            )

            shared_cache = td_p / "shared_v2_cache"
            tr3.build_or_verify_fullframe_base_cache(
                rows,
                cache_dir=shared_cache,
                mode="g2_train_sterile",
                enforce_exact_counts=False,
                backbone_ckpt=None,
                crop_size=64,
                device="cpu",
                dry_run_mock=True,
                seed=42,
            )

            # 1) Reject forbidden --out-dir fail-fast BEFORE loading splits or touching dev evaluator
            with (
                mock.patch.object(tr3, "build_g2_fullframe_evaluator") as mock_g2_ev,
                mock.patch.object(tr3, "load_and_verify_prebuilt_wf30_splits") as mock_load_splits,
            ):
                with self.assertRaises(ValueError):
                    tr3.main(
                        [
                            "--mode", "g2_train_sterile",
                            "--out-dir", str(td_p / "bad_dev0_sterile"),
                            "--data-root", str(td_p),
                            "--splits-dir", str(splits_d),
                            "--use-prebuilt-splits",
                            "--dry-run-mock",
                        ]
                    )
                self.assertEqual(mock_g2_ev.call_count, 0)
                self.assertEqual(mock_load_splits.call_count, 0)

            # 2) Verify split_res['dev_unseen_rows'] is popped, 0 evaluator calls, & deterministic resume step 2 -> 4
            observed_split_dicts: List[Dict[str, Any]] = []
            orig_load_prebuilt = tr3.load_and_verify_prebuilt_wf30_splits

            def _spy_load_prebuilt(*args: Any, **kwargs: Any) -> Dict[str, Any]:
                res = orig_load_prebuilt(*args, **kwargs)
                observed_split_dicts.append(res)
                return res

            out_cont = td_p / "sterile_cont"
            out_res = td_p / "sterile_resume"
            cli_base = [
                "--mode", "g2_train_sterile",
                "--arm", "C",
                "--data-root", str(td_p),
                "--splits-dir", str(splits_d),
                "--use-prebuilt-splits",
                "--fullframe-base-cache-dir", str(shared_cache),
                "--verify-cache-bit-equal-dir", str(shared_cache),
                "--device", "cpu",
                "--dry-run-mock",
                "--crop-size", "64",
                "--effective-batch", "2",
                "--microbatch", "1",
                "--g2-epochs", "2",
                "--save-every-steps", "2",
                "--seed", "42",
                "--num-workers", "0",
                "--prefetch-factor", "1",
                "--no-pin-memory",
                "--w-teacher-flow", "0.05",
                "--w-clean-anchor", "1.0",
                "--w-clean-flow-anchor", "0.05",
                "--unfrozen-blocks", "block1,block2,block3,block4",
                "--block1-grad-ckpt",
                "--context-mode", "fullframe",
                "--context-margin", "192",
            ]

            with (
                mock.patch.object(tr3, "build_g2_fullframe_evaluator") as mock_g2_ev,
                mock.patch.object(tr3, "load_and_verify_prebuilt_wf30_splits", side_effect=_spy_load_prebuilt),
            ):
                rc_cont = tr3.main(cli_base + ["--out-dir", str(out_cont), "--no-resume"])
                self.assertEqual(rc_cont, 0)

                rc_p1 = tr3.main(cli_base + ["--out-dir", str(out_res), "--no-resume", "--max-steps-override", "2"])
                self.assertEqual(rc_p1, 0)
                rc_p2 = tr3.main(cli_base + ["--out-dir", str(out_res), "--resume"])
                self.assertEqual(rc_p2, 0)

                self.assertEqual(mock_g2_ev.call_count, 0, "g2_train_sterile MUST NEVER construct/call dev evaluator")

            self.assertEqual(len(observed_split_dicts), 3)
            for sd in observed_split_dicts:
                self.assertNotIn("dev_unseen_rows", sd, "dev_unseen_rows MUST be popped from split_res")

            res_cont_json = json.loads((out_cont / "g2_train_sterile_result.json").read_text(encoding="utf-8"))
            res_p2_json = json.loads((out_res / "g2_train_sterile_result.json").read_text(encoding="utf-8"))
            for jdata in (res_cont_json, res_p2_json):
                self.assertEqual(jdata["mode"], "g2_train_sterile")
                self.assertTrue(jdata["passed"])
                self.assertIs(jdata["dev_unseen_evaluated"], False)
                self.assertEqual(jdata["dev_unseen_frames_decoded"], 0)
                self.assertEqual(jdata["step"], 4)
                self.assertEqual(jdata["total_steps"], 4)
                self.assertTrue(Path(jdata["ema_ckpt_path"]).is_file())
                self.assertTrue(Path(jdata["raw_ckpt_path"]).is_file())
                self.assertTrue(tr3._is_wf32_checkpoint(Path(jdata["ema_ckpt_path"])))
            self.assertTrue((out_res / "ema_ep001.pt").is_file())
            self.assertTrue((out_res / "ema_ep002.pt").is_file())

            # Bit-identical EMA and raw weights across uninterrupted vs resumed CLI g2_train_sterile
            for key_path, sd_key in (("ema_ckpt_path", "ema_state_dict"), ("raw_ckpt_path", "state_dict")):
                sd_c = torch.load(res_cont_json[key_path], map_location="cpu", weights_only=True)[sd_key]
                sd_r = torch.load(res_p2_json[key_path], map_location="cpu", weights_only=True)[sd_key]
                self.assertEqual(set(sd_c.keys()), set(sd_r.keys()))
                for k in sd_c:
                    self.assertTrue(
                        torch.equal(sd_c[k], sd_r[k]),
                        f"g2_train_sterile resume drift on {sd_key}:{k}",
                    )

            # Checkpoint produced by g2_train_sterile MUST still fail-closed on --mode eval_dev without proof
            with mock.patch.object(tr3, "build_g2_fullframe_evaluator") as mock_g2_ev_check:
                with self.assertRaises(ValueError):
                    tr3.main(
                        [
                            "--mode", "eval_dev",
                            "--out-dir", str(td_p / "eval_dev_blocked"),
                            "--eval-ckpt", str(res_p2_json["ema_ckpt_path"]),
                            "--dry-run-mock",
                        ]
                    )
                self.assertEqual(mock_g2_ev_check.call_count, 0)

    def test_16_rev3_hardening_guards_777_779_780_m3_m4(self) -> None:
        import scripts.anime_v3.splits_and_teacher as sat

        rows = _make_mock_rows(4)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)

            # 1) #777: g2_train_sterile non-mock WITHOUT --use-prebuilt-splits MUST fail-closed BEFORE split/hash-audit
            with (
                mock.patch.object(tr3, "build_and_audit_wf30_splits") as m_build_splits,
                mock.patch.object(sat, "_collect_frame_hashes_and_dhashes") as m_hash_frames,
            ):
                with self.assertRaisesRegex(ValueError, "use-prebuilt-splits"):
                    tr3.main(
                        [
                            "--mode", "g2_train_sterile",
                            "--out-dir", str(td_p / "sterile_no_prebuilt_cli"),
                            "--data-root", str(td_p),
                            "--device", "cpu",
                        ]
                    )
                with self.assertRaisesRegex(ValueError, "use-prebuilt-splits"):
                    tr3.run_anime_v3_pipeline(
                        mode="g2_train_sterile",
                        data_root=td_p,
                        out_dir=td_p / "sterile_no_prebuilt_pipe",
                        use_prebuilt_splits=False,
                        dry_run_mock=False,
                        device="cpu",
                    )
                self.assertEqual(m_build_splits.call_count, 0)
                self.assertEqual(m_hash_frames.call_count, 0)

            # 2) #780 / M3: expected_n_entries fail-closed in verify_fullframe_base_cache_bit_equal
            cache_a = td_p / "cache_a"
            cache_b = td_p / "cache_b"
            tr3.build_or_verify_fullframe_base_cache(
                rows,
                cache_dir=cache_a,
                mode="g2_train_sterile",
                enforce_exact_counts=False,
                backbone_ckpt=None,
                crop_size=64,
                device="cpu",
                dry_run_mock=True,
                seed=42,
            )
            shutil.copytree(cache_a, cache_b)
            ok_eq = tr3.verify_fullframe_base_cache_bit_equal(cache_a, cache_b, expected_n_entries=4)
            self.assertTrue(ok_eq["passed"])
            self.assertEqual(ok_eq["n_entries"], 4)
            with self.assertRaisesRegex(ValueError, "expected_n_entries"):
                tr3.verify_fullframe_base_cache_bit_equal(cache_a, cache_b, expected_n_entries=5)

            # 3) #780 / M3: context_mode="patch" MUST fail-closed on --fullframe-base-cache-dir & --verify-cache-bit-equal-dir
            for bad_kw in (
                {"fullframe_base_cache_dir": cache_a},
                {"verify_cache_bit_equal_dir": cache_b},
            ):
                with self.assertRaises(ValueError, msg=f"pipeline patch mode must reject {bad_kw}"):
                    tr3.run_anime_v3_pipeline(
                        mode="g0_probe",
                        data_root=td_p,
                        out_dir=td_p / "patch_reject_pipe",
                        device="cpu",
                        dry_run_mock=True,
                        context_mode="patch",
                        **bad_kw,
                    )
                with self.assertRaises(ValueError, msg=f"_run_training_loop patch mode must reject {bad_kw}"):
                    tr3._run_training_loop(
                        mode="g2_train_sterile",
                        arm="C",
                        train_rows=rows,
                        data_root=td_p,
                        patch_root=td_p,
                        out_dir=td_p / "patch_reject_loop",
                        teacher_manifest=None,
                        teacher_shards_root=None,
                        backbone_ckpt=None,
                        device="cpu",
                        dry_run_mock=True,
                        crop_size=64,
                        effective_batch=2,
                        microbatch=1,
                        total_steps=1,
                        augment=False,
                        seed=42,
                        num_workers=0,
                        prefetch_factor=1,
                        pin_memory=False,
                        resume=False,
                        save_every_steps=1,
                        context_mode="patch",
                        enforce_exact_counts=False,
                        **bad_kw,
                    )

            # 4) M4: _sanitize_json_payload handles np.floating/np.integer/np.bool_ cleanly for allow_nan=False JSON
            dirty = {
                "f_nan": np.float32(np.nan),
                "f_inf": np.float64(np.inf),
                "f_ok": np.float32(1.25),
                "i_ok": np.int64(7),
                "b_ok": np.bool_(True),
                "nested": [float("nan"), np.float64(-np.inf), (np.float32(0.5),)],
            }
            clean = tr3._sanitize_json_payload(dirty)
            dumped = json.dumps(clean, allow_nan=False)
            reloaded = json.loads(dumped)
            self.assertIsNone(reloaded["f_nan"])
            self.assertIsNone(reloaded["f_inf"])
            self.assertAlmostEqual(reloaded["f_ok"], 1.25, places=6)
            self.assertEqual(reloaded["i_ok"], 7)
            self.assertIs(reloaded["b_ok"], True)
            self.assertEqual(reloaded["nested"], [None, None, [0.5]])

            # 5) Dead constant WF32_STERILE_OUT_DIR_MODES removed
            self.assertFalse(hasattr(tr3, "WF32_STERILE_OUT_DIR_MODES"))


if __name__ == "__main__":
    unittest.main()
