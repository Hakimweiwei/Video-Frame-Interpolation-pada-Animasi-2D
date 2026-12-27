"""WF #32 Paket C (#444) — CPU-only unit & integration tests for scripts/train_ifnet_anime_v3.py."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.train_ifnet_anime_v3 as tr3


def _make_mock_rows(n: int = 4) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for i in range(n):
        series = "DEMON_SLAYER" if i % 2 == 0 else "JUJUTSU_KAISEN"
        rows.append(
            {
                "triplet_id": f"wf32_mock_t{i:03d}",
                "clip_id": f"{series}_ep01_clip_{i:02d}",
                "Series_Group_ID": series,
                "x0": "20",
                "y0": "20",
                "crop_size": "64",
            }
        )
    return rows


def _write_json(path: Path, payload: Dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestTrainWF32(unittest.TestCase):
    def test_01_static_invariants_and_cli_parsing(self) -> None:
        # 1) torch_on_import == False
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "import sys; import scripts.train_ifnet_anime_v3; print('torch' in sys.modules)",
            ],
            cwd=str(REPO_ROOT),
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"},
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc.stdout.strip(), "False")

        # 2) 0 AST assert statements in production trainer
        src_path = REPO_ROOT / "scripts" / "train_ifnet_anime_v3.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        self.assertEqual(asserts, [], f"Production trainer must have 0 asserts, found at lines: {asserts}")

        # 3) CLI defaults match WF #31 default-OFF contract
        args = tr3.build_arg_parser().parse_args(["--out-dir", "tmp_run_wf32"])
        self.assertEqual(args.w_clean_flow_anchor, 0.0)
        self.assertEqual(args.unfrozen_blocks, "block2,block3,block4")
        self.assertAlmostEqual(args.lr_backbone, 3e-5, places=12)
        self.assertIsNone(args.fullframe_base_cache_dir)
        self.assertIsNone(args.verify_cache_bit_equal_dir)
        self.assertFalse(args.block1_grad_ckpt)
        self.assertIsNone(args.max_steps_override)
        self.assertIsNone(args.pregate_proof_json)

        # 4) Validators: unfrozen_blocks allowlist, lr_backbone, max_steps_override
        self.assertEqual(tr3.parse_unfrozen_blocks(None), ("block2", "block3", "block4"))
        self.assertEqual(tr3.parse_unfrozen_blocks("block4,block1,block2,block3"), ("block1", "block2", "block3", "block4"))
        for bad_blocks in ("encode,block2", "block0,block2", "block2,block2", "", "block5", "block2,"):
            with self.assertRaises(ValueError):
                tr3.parse_unfrozen_blocks(bad_blocks)

        for bad_lr in (0.0, -1e-5, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                tr3.validate_lr_backbone(bad_lr)

        self.assertIsNone(tr3.validate_max_steps_override(None))
        self.assertEqual(tr3.validate_max_steps_override(764), 764)
        for bad_steps in (0, -5, True, 1.5):
            with self.assertRaises(ValueError):
                tr3.validate_max_steps_override(bad_steps)

    def test_02_default_off_bit_identical_to_wf31(self) -> None:
        import torch

        rows = _make_mock_rows(4)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            run_a = tr3._run_training_loop(
                mode="g2_screen",
                arm="C",
                train_rows=rows,
                data_root=td_p,
                patch_root=td_p,
                out_dir=td_p / "run_def_1",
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
                save_every_steps=1,
                context_mode="fullframe",
                context_margin=192,
            )
            run_b = tr3._run_training_loop(
                mode="g2_screen",
                arm="C",
                train_rows=rows,
                data_root=td_p,
                patch_root=td_p,
                out_dir=td_p / "run_def_2",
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
                save_every_steps=1,
                w_clean_flow_anchor=0.0,
                unfrozen_blocks=("block2", "block3", "block4"),
                lr_backbone=3e-5,
                block1_grad_ckpt=False,
                context_mode="fullframe",
                context_margin=192,
            )
            self.assertEqual(run_a["loss_history"], run_b["loss_history"])
            self.assertIsNone(run_a["step0_anchor_residual"])
            self.assertEqual(run_a["loss_component_history"][0]["loss_clean_flow_anchor"], 0.0)

            sd_a = torch.load(run_a["ema_ckpt_path"], map_location="cpu", weights_only=True)["ema_state_dict"]
            sd_b = torch.load(run_b["ema_ckpt_path"], map_location="cpu", weights_only=True)["ema_state_dict"]
            self.assertEqual(set(sd_a.keys()), set(sd_b.keys()))
            for k in sd_a:
                self.assertTrue(torch.equal(sd_a[k], sd_b[k]), f"Default-OFF mismatch on tensor {k}")

    def test_03_arm_a_vs_arm_b_trainability_lr_and_block1_grad_ckpt(self) -> None:
        import torch
        from model.IFNet_AnimeV3 import build_ifnet_anime_v3

        rows = _make_mock_rows(4)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # Capture initial pretrained mock weights at seed=42
            torch.manual_seed(42)
            init_model = build_ifnet_anime_v3(backbone_ckpt_path=None, device="cpu")
            init_sd = {k: v.detach().clone() for k, v in init_model.state_dict().items()}
            del init_model

            # Arm A: w_clean_flow_anchor=0.05, block2..4, lr_backbone=3e-5
            res_a = tr3._run_training_loop(
                mode="g2_screen",
                arm="C",
                train_rows=rows,
                data_root=td_p,
                patch_root=td_p,
                out_dir=td_p / "arm_a",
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
                w_teacher_flow=0.05,
                w_clean_flow_anchor=0.05,
                unfrozen_blocks=("block2", "block3", "block4"),
                lr_backbone=3e-5,
                context_mode="fullframe",
                context_margin=192,
            )
            # Step-0 residual == 0.0 on CPU identical model
            self.assertIsNotNone(res_a["step0_anchor_residual"])
            self.assertLessEqual(res_a["step0_anchor_residual"]["mean_px"], 1e-4)
            self.assertLessEqual(res_a["step0_anchor_residual"]["max_px"], 1e-2)
            self.assertIn("loss_clean_flow_anchor", res_a["grad_norms_step0"])
            self.assertGreaterEqual(len(res_a["grad_norms_periodic"]), 1)
            self.assertIn("loss_clean_flow_anchor", res_a["grad_norms_periodic"][0])
            self.assertIn("loss_teacher_flow", res_a["grad_norms_periodic"][0])
            self.assertIn("loss_clean_anchor", res_a["grad_norms_periodic"][0])

            raw_a = torch.load(res_a["raw_ckpt_path"], map_location="cpu", weights_only=True)["state_dict"]
            for k, v0 in init_sd.items():
                if k.startswith(("backbone.encode.", "backbone.block0.", "backbone.block1.")):
                    self.assertTrue(torch.equal(raw_a[k], v0), f"Arm A must freeze {k}")
            b2_moved = any(
                not torch.equal(raw_a[k], init_sd[k])
                for k in init_sd
                if k.startswith("backbone.block2.")
            )
            self.assertTrue(b2_moved, "Arm A must update block2")

            # Arm B: block1..4, lr_backbone=3e-5 -> block1 LR=7.5e-6, new modules=3e-4
            res_b = tr3._run_training_loop(
                mode="g2_screen",
                arm="C",
                train_rows=rows,
                data_root=td_p,
                patch_root=td_p,
                out_dir=td_p / "arm_b",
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
                w_teacher_flow=0.05,
                w_clean_flow_anchor=0.05,
                unfrozen_blocks=("block1", "block2", "block3", "block4"),
                lr_backbone=3e-5,
                block1_grad_ckpt=False,
                context_mode="fullframe",
                context_margin=192,
            )
            lrs_b = res_b["optimizer_group_lrs"]
            coarse_lrs = [v["lr"] for k, v in lrs_b.items() if "coarse" in k]
            fine_lrs = [v["lr"] for k, v in lrs_b.items() if "fine" in k]
            new_lrs = [v["lr"] for k, v in lrs_b.items() if ("vis_and_injection" in k or "alpha" in k)]
            self.assertTrue(coarse_lrs and all(abs(x - 7.5e-6) < 1e-12 for x in coarse_lrs), f"Bad block1 LR: {lrs_b}")
            self.assertTrue(fine_lrs and all(abs(x - 3e-5) < 1e-12 for x in fine_lrs), f"Bad block2..4 LR: {lrs_b}")
            self.assertTrue(new_lrs and all(abs(x - 3e-4) < 1e-12 for x in new_lrs), f"Bad new-module LR: {lrs_b}")

            raw_b = torch.load(res_b["raw_ckpt_path"], map_location="cpu", weights_only=True)["state_dict"]
            ema_b = torch.load(res_b["ema_ckpt_path"], map_location="cpu", weights_only=True)["ema_state_dict"]
            for k, v0 in init_sd.items():
                if k.startswith(("backbone.encode.", "backbone.block0.")):
                    self.assertTrue(torch.equal(raw_b[k], v0), f"Arm B must freeze {k}")
            b1_raw_moved = any(not torch.equal(raw_b[k], init_sd[k]) for k in init_sd if k.startswith("backbone.block1."))
            b1_ema_moved = any(not torch.equal(ema_b[k], init_sd[k]) for k in init_sd if k.startswith("backbone.block1."))
            self.assertTrue(b1_raw_moved, "Arm B raw block1 must move")
            self.assertTrue(b1_ema_moved, "Arm B EMA block1 must move")

            # Verify lr_backbone override keeps new modules locked at 3e-4
            torch.manual_seed(42)
            m_lr = build_ifnet_anime_v3(backbone_ckpt_path=None, device="cpu")
            tr3._configure_arm_trainability(m_lr, tr3.resolve_arm_config("C"), unfrozen_blocks=("block1", "block2", "block3", "block4"))
            lrs_9e5 = tr3._summarize_optimizer_group_lrs(tr3.build_locked_optimizer_param_groups(m_lr, lr_backbone=9e-5))
            self.assertTrue(all(abs(v["lr"] - 2.25e-5) < 1e-12 for k, v in lrs_9e5.items() if "coarse" in k))
            self.assertTrue(all(abs(v["lr"] - 9e-5) < 1e-12 for k, v in lrs_9e5.items() if "fine" in k))
            new_lrs_9e5 = [v["lr"] for k, v in lrs_9e5.items() if ("vis_and_injection" in k or "alpha" in k)]
            self.assertTrue(new_lrs_9e5 and all(abs(x - 3e-4) < 1e-12 for x in new_lrs_9e5))

            # Arm B with block1_grad_ckpt=True matches Arm B without grad_ckpt within 1e-6
            res_b_ckpt = tr3._run_training_loop(
                mode="g2_screen",
                arm="C",
                train_rows=rows,
                data_root=td_p,
                patch_root=td_p,
                out_dir=td_p / "arm_b_ckpt",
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
                w_teacher_flow=0.05,
                w_clean_flow_anchor=0.05,
                unfrozen_blocks=("block1", "block2", "block3", "block4"),
                lr_backbone=3e-5,
                block1_grad_ckpt=True,
                context_mode="fullframe",
                context_margin=192,
            )
            raw_b_ckpt = torch.load(res_b_ckpt["raw_ckpt_path"], map_location="cpu", weights_only=True)["state_dict"]
            max_diff = max(float((raw_b[k].float() - raw_b_ckpt[k].float()).abs().max().item()) for k in raw_b)
            self.assertLessEqual(max_diff, 1e-6, f"block1_grad_ckpt parity drift too large: {max_diff}")

    def test_04_g0_probe_wf32_anchor_residual_and_block1_grads(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            res = tr3.run_g0_probe(
                data_root=td_p,
                out_dir=td_p / "g0_wf32_b",
                device="cpu",
                dry_run_mock=True,
                seed=42,
                w_teacher_flow=0.05,
                w_clean_flow_anchor=0.05,
                unfrozen_blocks=("block1", "block2", "block3", "block4"),
                lr_backbone=3e-5,
                block1_grad_ckpt=True,
                context_mode="fullframe",
                context_margin=192,
            )
            self.assertTrue(res["passed"])
            self.assertTrue(res["wf32_crop_locked_576"])
            self.assertTrue(res["step0_anchor_residual_passed"])
            self.assertTrue(res["anchor_online_overhead_passed"])
            self.assertLessEqual(res["step0_anchor_residual"]["mean_px"], 1e-4)
            self.assertLessEqual(res["step0_anchor_residual"]["max_px"], 1e-2)
            self.assertGreaterEqual(res["anchor_online_overhead_ratio"], 0.0)
            self.assertGreater(res["block1_grad_norm"], 0.0)
            self.assertTrue(res["frozen_early_blocks_zero_grad"])
            self.assertEqual(res["unfrozen_blocks"], ["block1", "block2", "block3", "block4"])
            self.assertTrue(res["block1_grad_ckpt"])

            # #768 negative 1: VRAM > 6795 at 576 MUST fail-closed (no silent fallback to 512..320)
            probed_crops: List[int] = []

            def _oom_at_576(csz: int, mb: int):
                probed_crops.append(int(csz))
                if csz >= 576:
                    return (False, 7100.0, 1.5, 0.25)
                return (True, 5000.0, 1.0, 0.25)

            res_oom = tr3.run_g0_probe(
                data_root=td_p,
                out_dir=td_p / "g0_wf32_oom",
                device="cpu",
                dry_run_mock=True,
                seed=42,
                w_teacher_flow=0.05,
                w_clean_flow_anchor=0.05,
                unfrozen_blocks=("block1", "block2", "block3", "block4"),
                context_mode="fullframe",
                context_margin=192,
                vram_probe_fn=_oom_at_576,
            )
            self.assertEqual(probed_crops, [576])
            self.assertIsNone(res_oom["selected_crop_size"])
            self.assertFalse(res_oom["passed"])

            # #768 negative 2: overhead > 0.50 MUST fail-closed g0_passed
            res_slow = tr3.run_g0_probe(
                data_root=td_p,
                out_dir=td_p / "g0_wf32_slow",
                device="cpu",
                dry_run_mock=True,
                seed=42,
                w_teacher_flow=0.05,
                w_clean_flow_anchor=0.05,
                unfrozen_blocks=("block2", "block3", "block4"),
                context_mode="fullframe",
                context_margin=192,
                vram_probe_fn=lambda csz, mb: (True, 4200.0, 1.8, 0.62),
            )
            self.assertEqual(res_slow["selected_crop_size"], 576)
            self.assertFalse(res_slow["anchor_online_overhead_passed"])
            self.assertFalse(res_slow["passed"])

    def test_05_symmetric_resume_rejection_both_directions(self) -> None:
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
                total_steps=2,
                augment=False,
                seed=42,
                num_workers=0,
                prefetch_factor=1,
                pin_memory=False,
                save_every_steps=1,
                max_steps_override=1,
                context_mode="fullframe",
                context_margin=192,
            )
            # 1) Anchor=0.05 -> default=0.0 rejected, and default=0.0 -> anchor=0.05 rejected
            out_anc = td_p / "res_anc"
            tr3._run_training_loop(out_dir=out_anc, resume=False, w_clean_flow_anchor=0.05, **base_kw)
            with self.assertRaises(ValueError):
                tr3._run_training_loop(out_dir=out_anc, resume=True, w_clean_flow_anchor=0.0, **base_kw)

            out_def = td_p / "res_def"
            tr3._run_training_loop(out_dir=out_def, resume=False, w_clean_flow_anchor=0.0, **base_kw)
            with self.assertRaises(ValueError):
                tr3._run_training_loop(out_dir=out_def, resume=True, w_clean_flow_anchor=0.05, **base_kw)

            # 2) Arm A (block2..4) <-> Arm B (block1..4) rejected both ways
            with self.assertRaises(ValueError):
                tr3._run_training_loop(
                    out_dir=out_anc,
                    resume=True,
                    w_clean_flow_anchor=0.05,
                    unfrozen_blocks=("block1", "block2", "block3", "block4"),
                    **base_kw,
                )

            # 3) Symmetric key-set check: extra key in saved signature MUST be rejected
            st_p = out_def / "last_state.pt"
            st_raw = torch.load(str(st_p), map_location="cpu", weights_only=True)
            exp_sig = dict(st_raw["signature"])
            st_raw["signature"] = {**exp_sig, "unexpected_extra_key": 123}
            torch.save(st_raw, str(st_p))
            with self.assertRaises(ValueError):
                tr3._load_and_validate_train_state(st_p, expected_signature=exp_sig)

    def test_06_bit_identical_resume_equivalence(self) -> None:
        import torch

        rows = _make_mock_rows(4)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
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
                w_clean_flow_anchor=0.05,
                unfrozen_blocks=("block1", "block2", "block3", "block4"),
                lr_backbone=3e-5,
                context_mode="fullframe",
                context_margin=192,
            )
            # Uninterrupted N=4 steps
            res_full = tr3._run_training_loop(out_dir=td_p / "uninterrupted", resume=False, **common)

            # Split k=2 steps -> resume -> N-k=2 steps
            split_dir = td_p / "resumed"
            res_p1 = tr3._run_training_loop(out_dir=split_dir, resume=False, max_steps_override=2, **common)
            self.assertEqual(res_p1["step"], 2)
            # #776: last_state.pt saves py_random_state and np_random_state (weights_only=True safe)
            st_saved = torch.load(str(split_dir / "last_state.pt"), map_location="cpu", weights_only=True)
            self.assertIn("py_random_state", st_saved)
            self.assertIn("np_random_state", st_saved)
            res_p2 = tr3._run_training_loop(out_dir=split_dir, resume=True, max_steps_override=None, **common)
            self.assertEqual(res_p2["step"], 4)
            # #770: resumed run (start_step=2) must NOT mislabel step 2 as step0 diagnostics
            self.assertEqual(res_p2["grad_norms_step0"], {})
            self.assertIsNone(res_p2["step0_anchor_residual"])
            self.assertEqual(res_full["epoch"], res_p2["epoch"])
            self.assertEqual(res_full["loss_history"], res_p2["loss_history"])

            for kind, sd_key in (("raw_ckpt_path", "state_dict"), ("ema_ckpt_path", "ema_state_dict")):
                sd_full = torch.load(res_full[kind], map_location="cpu", weights_only=True)[sd_key]
                sd_res = torch.load(res_p2[kind], map_location="cpu", weights_only=True)[sd_key]
                self.assertEqual(set(sd_full.keys()), set(sd_res.keys()))
                for k in sd_full:
                    self.assertTrue(
                        torch.equal(sd_full[k], sd_res[k]),
                        f"Bit-identical resume mismatch on {kind}:{k}",
                    )

    def test_07_shared_cache_bit_equal_and_no_resume_safe(self) -> None:
        rows = _make_mock_rows(4)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            cache_a = td_p / "shared_cache_a"
            cache_b = td_p / "shared_cache_b"
            tr3.build_or_verify_fullframe_base_cache(
                rows, cache_dir=cache_a, crop_size=64, device="cpu", dry_run_mock=True, seed=42
            )
            tr3.build_or_verify_fullframe_base_cache(
                rows, cache_dir=cache_b, crop_size=64, device="cpu", dry_run_mock=True, seed=42
            )
            eq_res = tr3.verify_fullframe_base_cache_bit_equal(cache_a, cache_b)
            self.assertTrue(eq_res["passed"])
            self.assertEqual(eq_res["n_entries"], 4)

            # Shared cache MUST survive --no-resume
            sentinel = cache_a / "fullframe_base_cache_manifest.json"
            sentinel_sha = _sha256_file(sentinel)
            out_run = td_p / "run_with_shared_cache"
            out_run.mkdir(parents=True, exist_ok=True)
            (out_run / "last_state.pt").write_bytes(b"stale")
            tr3._run_training_loop(
                mode="g2_screen",
                arm="C",
                train_rows=rows,
                data_root=td_p,
                patch_root=td_p,
                out_dir=out_run,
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
                fullframe_base_cache_dir=cache_a,
                verify_cache_bit_equal_dir=cache_b,
                context_mode="fullframe",
                context_margin=192,
            )
            self.assertTrue(sentinel.is_file())
            self.assertEqual(_sha256_file(sentinel), sentinel_sha)

            # #774: shared --fullframe-base-cache-dir without manifest MUST fail-closed (strict read-only)
            empty_shared = td_p / "empty_shared_dir"
            empty_shared.mkdir(parents=True, exist_ok=True)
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
                    total_steps=1,
                    augment=False,
                    seed=42,
                    num_workers=0,
                    prefetch_factor=1,
                    pin_memory=False,
                    resume=False,
                    save_every_steps=1,
                    fullframe_base_cache_dir=empty_shared,
                    context_mode="fullframe",
                    context_margin=192,
                )
            self.assertEqual(list(empty_shared.iterdir()), [])

            # #771: verify_fullframe_base_cache_bit_equal rejects empty cache (n_entries == 0)
            zero_a = td_p / "zero_a"
            zero_b = td_p / "zero_b"
            empty_man = {"schema_version": tr3.FULLFRAME_BASE_CACHE_SCHEMA_VERSION, "n_entries": 0, "entries": {}}
            _write_json(zero_a / "fullframe_base_cache_manifest.json", empty_man)
            _write_json(zero_b / "fullframe_base_cache_manifest.json", empty_man)
            with self.assertRaises(ValueError):
                tr3.verify_fullframe_base_cache_bit_equal(zero_a, zero_b)

            # Tamper 1 pixel in cache_b -> verify_fullframe_base_cache_bit_equal MUST fail
            man_p = cache_b / "fullframe_base_cache_manifest.json"
            man = json.loads(man_p.read_text(encoding="utf-8"))
            first_tid = sorted(man["entries"].keys())[0]
            rel_p = man["entries"][first_tid]["rel_path"]
            npz_p = cache_b / rel_p
            with np.load(npz_p, allow_pickle=False) as z:
                b_arr = z["base_s10_u8"].copy()
                c_arr = z["clean_mask_u8"].copy()
                ib_arr = z["inner_box"].copy()
            b_arr[0, 0, 0] = np.uint8((int(b_arr[0, 0, 0]) + 1) % 256)
            tr3._atomic_save_npz_lossless(npz_p, base_s10_u8=b_arr, clean_mask_u8=c_arr, inner_box=ib_arr)
            man["entries"][first_tid]["sha256"] = _sha256_file(npz_p)
            _write_json(man_p, man)
            with self.assertRaises(ValueError):
                tr3.verify_fullframe_base_cache_bit_equal(cache_a, cache_b)

    def test_08_pregate_proof_and_eval_dev_fail_closed(self) -> None:
        import torch
        from unittest import mock

        rows = _make_mock_rows(4)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            tr_res = tr3._run_training_loop(
                mode="g2_screen",
                arm="C",
                train_rows=rows,
                data_root=td_p,
                patch_root=td_p,
                out_dir=td_p / "wf32_ckpt_src",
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
                w_clean_flow_anchor=0.05,
                context_mode="fullframe",
                context_margin=192,
            )
            # Create a 1528-step EMA checkpoint copy for hermetic pregate verification
            ema_ckpt = td_p / "ema_1528.pt"
            raw_ck = torch.load(tr_res["ema_ckpt_path"], map_location="cpu", weights_only=True)
            raw_ck["metadata"]["step"] = 1528
            raw_ck["metadata"]["mode"] = "g2_train_sterile"
            raw_ck["metadata"]["signature"]["total_steps"] = 1528
            torch.save(raw_ck, str(ema_ckpt))
            self.assertTrue(tr3._is_wf32_checkpoint(ema_ckpt))
            ckpt_sha = _sha256_file(ema_ckpt)

            # Sterile eval JSON passing gates (1)-(4) + bound ema_ckpt_sha256 & dclean_outside on both splits (#778, M1)
            sterile_eval = {
                "dry_run_mock": False,
                "dev_unseen_frames_decoded": 0,
                "dev_unseen_evaluated": False,
                "ema_ckpt_sha256": ckpt_sha,
                "train_rand64": {
                    "flow_only_rec_all": 0.032,
                    "full_rec_all": 0.058,
                    "flow_only_clean_line_f1_ci95_lo": -0.020,
                    "all_delta_line_f1": -0.004,
                    "all_delta_line_f1_ci95_hi": 0.001,
                    "full_dclean": -0.005,
                    "flow_only_dclean": 0.0002,
                    "dclean_outside": 0.0001,
                },
                "ctrl_seen_14": {
                    "flow_only_clean_line_f1_ci95_lo": -0.050,
                    "all_delta_line_f1": -0.006,
                    "all_delta_line_f1_ci95_hi": -0.001,
                    "full_dclean": -0.008,
                    "flow_only_dclean": 0.0003,
                    "dclean_outside": 0.0001,
                },
            }
            eval_json_p = _write_json(td_p / "sterile_eval_1528.json", sterile_eval)
            proof_p = td_p / "pregate_valid.json"
            built = tr3.build_wf32_pregate_proof(eval_json_p, ema_ckpt, proof_p)
            self.assertTrue(built["passed"])
            self.assertEqual(built["eval_json_sha256"], _sha256_file(eval_json_p))

            ok = tr3.verify_wf32_pregate_proof(proof_p, ema_ckpt)
            self.assertTrue(ok["passed"])
            self.assertEqual(ok["ema_ckpt_sha256"], ckpt_sha)
            self.assertEqual(ok["ckpt_metadata_step"], 1528)

            # build_wf32_pregate_proof MUST refuse if any gate fails
            bad_eval_p = _write_json(
                td_p / "sterile_eval_fail.json",
                {**sterile_eval, "train_rand64": {**sterile_eval["train_rand64"], "all_delta_line_f1": -0.015}},
            )
            with self.assertRaises(ValueError):
                tr3.build_wf32_pregate_proof(bad_eval_p, ema_ckpt, td_p / "should_not_exist.json")
            self.assertFalse((td_p / "should_not_exist.json").exists())

            # Negative cases for verify_wf32_pregate_proof
            with self.assertRaises(ValueError):
                tr3.verify_wf32_pregate_proof(None, ema_ckpt)
            with self.assertRaises(FileNotFoundError):
                tr3.verify_wf32_pregate_proof(td_p / "missing.json", ema_ckpt)

            valid_proof = json.loads(proof_p.read_text(encoding="utf-8"))
            bad_mutations = [
                {"passed": False},
                {"passed": 1},
                {"step": 764},
                {"step": True},
                {"ckpt_metadata_step": 764},
                {"ema_ckpt_sha256": "0" * 64},
                {"eval_json_sha256": "f" * 64},
                {"dev_unseen_frames_decoded": 1},
                {"dev_unseen_evaluated": True},
                {"dry_run_mock": True},
                {"dry_run_mock": None},
                {"schema_version": "wf32_pregate_proof_v999"},
            ]
            for idx, mut in enumerate(bad_mutations):
                bad_p = _write_json(td_p / f"bad_{idx}.json", {**valid_proof, **mut})
                with self.assertRaises(ValueError, msg=f"Mutation {mut} must fail"):
                    tr3.verify_wf32_pregate_proof(bad_p, ema_ckpt)

            # #778 & M1/M4: sterile_eval MUST fail closed on missing/empty ctrl_seen_14, missing dclean_outside,
            # flat eval_data, mismatched ema_ckpt_sha256, or wrong checkpoint schedule provenance
            for bad_name, bad_ev_dict in (
                ("empty_ctrl", {**sterile_eval, "ctrl_seen_14": {}}),
                ("missing_ctrl", {k: v for k, v in sterile_eval.items() if k != "ctrl_seen_14"}),
                ("missing_ctrl_dclean_out", {**sterile_eval, "ctrl_seen_14": {k: v for k, v in sterile_eval["ctrl_seen_14"].items() if k != "dclean_outside"}}),
                ("missing_r64_dclean_out", {**sterile_eval, "train_rand64": {k: v for k, v in sterile_eval["train_rand64"].items() if k != "dclean_outside"}}),
                ("flat_eval", {"dry_run_mock": False, "dev_unseen_frames_decoded": 0, "dev_unseen_evaluated": False, "ema_ckpt_sha256": ckpt_sha, **sterile_eval["train_rand64"]}),
                ("wrong_ev_ckpt_sha", {**sterile_eval, "ema_ckpt_sha256": "a" * 64}),
                ("missing_ev_ckpt_sha", {k: v for k, v in sterile_eval.items() if k != "ema_ckpt_sha256"}),
            ):
                bad_ev_p = _write_json(td_p / f"bad_ev_{bad_name}.json", bad_ev_dict)
                with self.assertRaises(ValueError, msg=f"sterile_eval case {bad_name} must fail"):
                    tr3.build_wf32_pregate_proof(bad_ev_p, ema_ckpt, td_p / f"proof_{bad_name}.json")

            wrong_mode_ckpt = td_p / "wrong_mode.pt"
            wm_ck = torch.load(str(ema_ckpt), map_location="cpu", weights_only=True)
            wm_ck["metadata"]["mode"] = "g1_overfit"
            torch.save(wm_ck, str(wrong_mode_ckpt))
            with self.assertRaises(ValueError):
                tr3._verify_ema_ckpt_for_pregate(wrong_mode_ckpt)

            wrong_total_ckpt = td_p / "wrong_total.pt"
            wt_ck = torch.load(str(ema_ckpt), map_location="cpu", weights_only=True)
            wt_ck["metadata"]["signature"]["total_steps"] = 764
            torch.save(wt_ck, str(wrong_total_ckpt))
            with self.assertRaises(ValueError):
                tr3._verify_ema_ckpt_for_pregate(wrong_total_ckpt)

            # #771: checkpoint with missing ema_state_dict or wrong metadata.step MUST fail
            no_ema_ckpt = td_p / "no_ema.pt"
            torch.save({"state_dict": raw_ck["state_dict"], "metadata": raw_ck["metadata"]}, str(no_ema_ckpt))
            with self.assertRaises(ValueError):
                tr3.verify_wf32_pregate_proof(proof_p, no_ema_ckpt)

            # #771 & #778: _is_wf32_checkpoint fail-closed on metadata-stripped, empty metadata, or top-level WF32 keys
            stripped_ckpt = td_p / "stripped.pt"
            torch.save({"state_dict": {}, "arch": "IFNetAnimeV3"}, str(stripped_ckpt))
            self.assertTrue(tr3._is_wf32_checkpoint(stripped_ckpt))
            empty_meta_ckpt = td_p / "empty_meta.pt"
            torch.save({"state_dict": {}, "metadata": {}}, str(empty_meta_ckpt))
            self.assertTrue(tr3._is_wf32_checkpoint(empty_meta_ckpt))
            meta_top_wf32_ckpt = td_p / "meta_top_wf32.pt"
            torch.save({"state_dict": {}, "metadata": {"mode": "g2_screen", "w_clean_flow_anchor": 0.05}}, str(meta_top_wf32_ckpt))
            self.assertTrue(tr3._is_wf32_checkpoint(meta_top_wf32_ckpt))
            b1_top_ckpt = td_p / "b1_top.pt"
            torch.save({"state_dict": {}, "unfrozen_blocks": ["block1", "block2", "block3", "block4"], "metadata": {"mode": "g2_screen"}}, str(b1_top_ckpt))
            self.assertTrue(tr3._is_wf32_checkpoint(b1_top_ckpt))

            # Pipeline & CLI main() --mode eval_dev reject WF32 ckpt without pregate proof BEFORE touching splits/evaluator
            eval_calls = {"count": 0}

            def _fake_g2_eval(_p: Path) -> Dict[str, Any]:
                eval_calls["count"] += 1
                return {
                    "recovery_all_damaged": 0.05,
                    "recovery_ci95": {"valid": True, "ci95_lo": 0.02, "ci95_hi": 0.08},
                    "net_flow_miss_recovery": 0.03,
                    "delta_lpips_clean": -0.005,
                    "delta_line_f1_1px": -0.002,
                    "delta_line_f1_1px_ci95": {"valid": True, "ci95_lo": -0.004, "ci95_hi": 0.001},
                    "delta_psnr_db": 0.05,
                }

            fake_splits = {
                "train_rows": rows,
                "dev_unseen_rows": [],
                "ctrl_seen_rows": [],
                "audit": {},
            }
            with mock.patch.object(tr3, "build_and_audit_wf30_splits", return_value=fake_splits) as m_spl, \
                 mock.patch.object(tr3, "build_g2_fullframe_evaluator", return_value=_fake_g2_eval) as m_ev:
                with self.assertRaises(ValueError):
                    tr3.main([
                        "--mode", "eval_dev",
                        "--data-root", str(td_p),
                        "--out-dir", str(td_p / "out_eval_dev"),
                        "--eval-ckpt", str(ema_ckpt),
                        "--device", "cpu",
                        "--dry-run-mock",
                    ])
                self.assertEqual(m_spl.call_count, 0)
                self.assertEqual(m_ev.call_count, 0)

                ev_ok = tr3.run_anime_v3_pipeline(
                    mode="eval_dev",
                    arm="C",
                    data_root=td_p,
                    out_dir=td_p / "out_eval_dev",
                    eval_ckpt=ema_ckpt,
                    pregate_proof_json=proof_p,
                    device="cpu",
                    dry_run_mock=True,
                    g2_eval_fn=_fake_g2_eval,
                )
            self.assertEqual(eval_calls["count"], 1)
            self.assertTrue(ev_ok["passed"])
            self.assertEqual(ev_ok["pregate_proof"]["ema_ckpt_sha256"], ckpt_sha)

            # Legacy non-WF32 checkpoint still works on eval_dev without pregate proof
            legacy_ckpt = td_p / "legacy_wf31.pt"
            torch.save({"state_dict": {}, "metadata": {"mode": "g2_screen"}}, str(legacy_ckpt))
            self.assertFalse(tr3._is_wf32_checkpoint(legacy_ckpt))

    def test_09_sterile_out_dir_cli_g2_guard_and_augment_guards(self) -> None:
        from unittest import mock

        rows = _make_mock_rows(4)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            for mode in ("g0_probe", "g1_overfit", "g2_screen", "train_full"):
                for bad_name in ("out_dev", "dev0", "dev1", "devunseen", "evaldev", "dev_unseen_run", "ctrl_seen_probe", "ctrl-seen"):
                    with self.assertRaises(ValueError, msg=f"mode={mode} must reject {bad_name}"):
                        tr3.validate_sterile_out_dir(td_p / bad_name, mode=mode)
                # Legitimate names containing 'device' & clean tail under ancestor 'dev' must NOT be falsely rejected (#772)
                tr3.validate_sterile_out_dir(td_p / "device_bench_arm_a", mode=mode)
                tr3.validate_sterile_out_dir(td_p / "dev" / "workspace" / "runs" / "arm_a", mode=mode)

            # eval_dev MUST allow 'dev' in out_dir
            tr3.validate_sterile_out_dir(td_p / "eval_dev_attempt2", mode="eval_dev")

            # #769: CLI main() & run_anime_v3_pipeline MUST reject g2_screen/train_full for WF #32 non-default or CLI --max-steps-override with 0 dev evaluator calls
            with mock.patch.object(tr3, "build_g2_fullframe_evaluator") as m_g2_ev, \
                 mock.patch.object(tr3, "build_and_audit_wf30_splits") as m_spl:
                for cli_args in (
                    ["--mode", "g2_screen", "--out-dir", str(td_p / "arm_a_cli"), "--w-clean-flow-anchor", "0.05", "--dry-run-mock", "--device", "cpu"],
                    ["--mode", "g2_screen", "--out-dir", str(td_p / "arm_b_cli"), "--unfrozen-blocks", "block1,block2,block3,block4", "--dry-run-mock", "--device", "cpu"],
                    ["--mode", "g2_screen", "--out-dir", str(td_p / "partial_cli"), "--max-steps-override", "764", "--dry-run-mock", "--device", "cpu"],
                    ["--mode", "train_full", "--out-dir", str(td_p / "full_cli"), "--block1-grad-ckpt", "--dry-run-mock", "--device", "cpu"],
                ):
                    with self.assertRaises(ValueError, msg=f"CLI args {cli_args} must fail-closed"):
                        tr3.main(cli_args)
                with self.assertRaises(ValueError):
                    tr3.run_anime_v3_pipeline(
                        mode="g2_screen",
                        arm="C",
                        data_root=td_p,
                        out_dir=td_p / "pipe_wf32",
                        w_clean_flow_anchor=0.05,
                        device="cpu",
                        dry_run_mock=True,
                    )
                self.assertEqual(m_g2_ev.call_count, 0)
                self.assertEqual(m_spl.call_count, 0)

            # w_clean_flow_anchor > 0 + augment=True MUST fail-closed
            with self.assertRaises(ValueError):
                tr3._run_training_loop(
                    mode="train_full",
                    arm="C",
                    train_rows=rows,
                    data_root=td_p,
                    patch_root=td_p,
                    out_dir=td_p / "out_aug_fail",
                    teacher_manifest=None,
                    teacher_shards_root=None,
                    backbone_ckpt=None,
                    device="cpu",
                    dry_run_mock=True,
                    crop_size=64,
                    effective_batch=2,
                    microbatch=1,
                    total_steps=1,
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
                )

    def test_10_g2_train_sterile_cli_resume_and_g0_oom_safe_json(self) -> None:
        from unittest import mock

        rows = _make_mock_rows(4)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # 1) G0 CUDA OOM (inf/nan) must write valid JSON without crashing
            res_oom = tr3.run_g0_probe(
                data_root=td_p,
                out_dir=td_p / "g0_oom_safe",
                device="cpu",
                dry_run_mock=True,
                seed=42,
                w_clean_flow_anchor=0.05,
                unfrozen_blocks=("block1", "block2", "block3", "block4"),
                context_mode="fullframe",
                context_margin=192,
                vram_probe_fn=lambda csz, mb: (False, float("inf"), float("nan"), None),
            )
            self.assertFalse(res_oom["passed"])
            self.assertIsNone(res_oom["selected_crop_size"])
            self.assertIsNone(res_oom["anchor_online_overhead_ratio"])
            self.assertFalse(res_oom["anchor_online_overhead_passed"])
            g0_json = json.loads((td_p / "g0_oom_safe" / "g0_probe_result.json").read_text(encoding="utf-8"))
            self.assertFalse(g0_json["passed"])
            self.assertIsNone(g0_json["anchor_online_overhead_ratio"])
            self.assertFalse(g0_json["anchor_online_overhead_passed"])

            # 2) CLI --mode g2_train_sterile: 0 dev_unseen evaluator calls + resume step 2 -> 4
            out_sterile = td_p / "run_arm_b_sterile"
            fake_splits = {
                "train_rows": rows,
                "dev_unseen_rows": [{"triplet_id": "should_never_be_used"}],
                "ctrl_seen_rows": [],
                "audit": {"sterile": True},
            }
            with mock.patch.object(tr3, "build_and_audit_wf30_splits", side_effect=lambda **kw: dict(fake_splits)), \
                 mock.patch.object(tr3, "build_g2_fullframe_evaluator") as m_g2_ev:
                # Forbidden out_dir still rejected
                with self.assertRaises(ValueError):
                    tr3.main([
                        "--mode", "g2_train_sterile",
                        "--out-dir", str(td_p / "out_dev_sterile"),
                        "--dry-run-mock", "--device", "cpu",
                    ])

                rc1 = tr3.main([
                    "--mode", "g2_train_sterile",
                    "--arm", "C",
                    "--data-root", str(td_p),
                    "--out-dir", str(out_sterile),
                    "--device", "cpu",
                    "--dry-run-mock",
                    "--crop-size", "64",
                    "--effective-batch", "2",
                    "--microbatch", "1",
                    "--g2-epochs", "2",
                    "--max-steps-override", "2",
                    "--save-every-steps", "2",
                    "--no-resume",
                    "--context-mode", "fullframe",
                    "--context-margin", "192",
                    "--w-teacher-flow", "0.05",
                    "--w-clean-flow-anchor", "0.05",
                    "--unfrozen-blocks", "block1,block2,block3,block4",
                ])
                self.assertEqual(rc1, 0)
                j1 = json.loads((out_sterile / "g2_train_sterile_result.json").read_text(encoding="utf-8"))
                self.assertEqual(j1["mode"], "g2_train_sterile")
                self.assertTrue(j1["passed"])
                self.assertFalse(j1["dev_unseen_evaluated"])
                self.assertEqual(j1["dev_unseen_frames_decoded"], 0)
                self.assertEqual(j1["step"], 2)
                self.assertEqual(j1["total_steps"], 4)

                # Resume step 2 -> 4 via CLI
                rc2 = tr3.main([
                    "--mode", "g2_train_sterile",
                    "--arm", "C",
                    "--data-root", str(td_p),
                    "--out-dir", str(out_sterile),
                    "--device", "cpu",
                    "--dry-run-mock",
                    "--crop-size", "64",
                    "--effective-batch", "2",
                    "--microbatch", "1",
                    "--g2-epochs", "2",
                    "--save-every-steps", "2",
                    "--resume",
                    "--context-mode", "fullframe",
                    "--context-margin", "192",
                    "--w-teacher-flow", "0.05",
                    "--w-clean-flow-anchor", "0.05",
                    "--unfrozen-blocks", "block1,block2,block3,block4",
                ])
                self.assertEqual(rc2, 0)
                j2 = json.loads((out_sterile / "g2_train_sterile_result.json").read_text(encoding="utf-8"))
                self.assertEqual(j2["step"], 4)
                self.assertFalse(j2["dev_unseen_evaluated"])
                self.assertEqual(j2["dev_unseen_frames_decoded"], 0)
                self.assertTrue((out_sterile / "ema_ep001.pt").is_file())
                self.assertTrue((out_sterile / "ema_ep002.pt").is_file())
                self.assertEqual(m_g2_ev.call_count, 0)

    def test_11_rev3_hardening_guards(self) -> None:
        from unittest import mock
        from scripts.anime_v3 import splits_and_teacher as sat

        rows = _make_mock_rows(4)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # 1) Blocker #777: g2_train_sterile non-mock without --use-prebuilt-splits MUST fail closed BEFORE split loader
            with mock.patch.object(tr3, "build_and_audit_wf30_splits") as m_build_spl, \
                 mock.patch.object(sat, "_collect_frame_hashes_and_dhashes") as m_hash:
                with self.assertRaises(ValueError):
                    tr3.main([
                        "--mode", "g2_train_sterile",
                        "--data-root", str(td_p),
                        "--out-dir", str(td_p / "sterile_no_prebuilt_cli"),
                        "--device", "cpu",
                    ])
                with self.assertRaises(ValueError):
                    tr3.run_anime_v3_pipeline(
                        mode="g2_train_sterile",
                        arm="C",
                        data_root=td_p,
                        out_dir=td_p / "sterile_no_prebuilt_pipe",
                        device="cpu",
                        dry_run_mock=False,
                        use_prebuilt_splits=False,
                    )
                self.assertEqual(m_build_spl.call_count, 0)
                self.assertEqual(m_hash.call_count, 0)

            # 2) Veren M3: context_mode='patch' MUST fail-closed when fullframe cache flags are set
            with self.assertRaises(ValueError):
                tr3.run_anime_v3_pipeline(
                    mode="g1_overfit",
                    arm="C",
                    data_root=td_p,
                    out_dir=td_p / "patch_with_ff_cache",
                    device="cpu",
                    dry_run_mock=True,
                    context_mode="patch",
                    fullframe_base_cache_dir=td_p / "some_cache",
                )
            with self.assertRaises(ValueError):
                tr3.run_anime_v3_pipeline(
                    mode="g1_overfit",
                    arm="C",
                    data_root=td_p,
                    out_dir=td_p / "patch_with_verify_cache",
                    device="cpu",
                    dry_run_mock=True,
                    context_mode="patch",
                    verify_cache_bit_equal_dir=td_p / "some_cache_b",
                )

            # 3) #780: verify_fullframe_base_cache_bit_equal rejects mismatched expected_n_entries
            cache_a = td_p / "cache_exp_a"
            cache_b = td_p / "cache_exp_b"
            for cdir in (cache_a, cache_b):
                tr3.build_or_verify_fullframe_base_cache(
                    rows,
                    cache_dir=cdir,
                    backbone_ckpt=None,
                    crop_size=64,
                    device="cpu",
                    dry_run_mock=True,
                    seed=42,
                    mode="g2_screen",
                    enforce_exact_counts=False,
                )
            tr3.verify_fullframe_base_cache_bit_equal(cache_a, cache_b, expected_n_entries=4)
            with self.assertRaises(ValueError):
                tr3.verify_fullframe_base_cache_bit_equal(cache_a, cache_b, expected_n_entries=1529)

            # 4) #780: _sanitize_json_payload handles numpy floating non-finite values cleanly
            sanitized = tr3._sanitize_json_payload({
                "nan32": np.float32(np.nan),
                "inf64": np.float64(np.inf),
                "ok32": np.float32(1.25),
                "int64": np.int64(7),
                "bool_": np.bool_(True),
            })
            self.assertIsNone(sanitized["nan32"])
            self.assertIsNone(sanitized["inf64"])
            self.assertAlmostEqual(sanitized["ok32"], 1.25, places=6)
            self.assertEqual(sanitized["int64"], 7)
            self.assertIs(sanitized["bool_"], True)
            json.dumps(sanitized, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
