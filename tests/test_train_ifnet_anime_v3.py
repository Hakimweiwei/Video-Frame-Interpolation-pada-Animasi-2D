"""CPU-only unit tests for WF #30 Package 30D (train_ifnet_anime_v3.py & colab_train_runner_v3.ipynb)."""

from __future__ import annotations

import ast
import csv
import json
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

from scripts import train_ifnet_anime_v3 as tr3
from scripts.anime_v3 import splits_and_teacher as st


def _write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _mk_synthetic_repo(root: Path, n_train: int = 8) -> None:
    fields = ["triplet_id", "clip_id", "Series_Group_ID", "idx_A", "idx_B", "idx_C", "rel_A", "rel_B", "rel_C", "dev_split"]
    train_rows = [
        {
            "triplet_id": f"C_TR_{i}_S2_F0_2_4",
            "clip_id": f"C_TR_{i}",
            "Series_Group_ID": "DEMON_SLAYER" if i % 2 == 0 else "JUJUTSU_KAISEN",
            "idx_A": 0,
            "idx_B": 2,
            "idx_C": 4,
            "rel_A": f"train/DS/C_TR_{i}/a.webp",
            "rel_B": f"train/DS/C_TR_{i}/b.webp",
            "rel_C": f"train/DS/C_TR_{i}/c.webp",
            "dev_split": "",
        }
        for i in range(n_train)
    ]
    dev_rows = [
        {
            "triplet_id": "C_AKU_0_S2_F0_2_4",
            "clip_id": "C_AKU_0",
            "Series_Group_ID": "AKUDAMA_DRIVE",
            "idx_A": 0,
            "idx_B": 2,
            "idx_C": 4,
            "rel_A": "train/AKU/C_AKU_0/a.webp",
            "rel_B": "train/AKU/C_AKU_0/b.webp",
            "rel_C": "train/AKU/C_AKU_0/c.webp",
            "dev_split": "cal32",
        },
        {
            "triplet_id": "C_CTRL_0_S2_F0_2_4",
            "clip_id": "C_CTRL_0",
            "Series_Group_ID": "DEMON_SLAYER",
            "idx_A": 0,
            "idx_B": 2,
            "idx_C": 4,
            "rel_A": "train/DS/C_CTRL_0/a.webp",
            "rel_B": "train/DS/C_CTRL_0/b.webp",
            "rel_C": "train/DS/C_CTRL_0/c.webp",
            "dev_split": "cal32",
        },
    ]
    _write_csv(root / st.DEFAULT_TRAIN_V3_MANIFEST_REL, train_rows, fields)
    _write_csv(root / st.DEFAULT_DEV56_MANIFEST_REL, dev_rows, fields)
    _write_csv(root / st.DEFAULT_ANAT80_MANIFEST_REL, [], fields)
    meta_rows = [{"clip_id": f"C_TR_{i}", "Series_ID": "DS_S1" if i % 2 == 0 else "JJK_S1", "Episode_ID": "EP01"} for i in range(n_train)]
    meta_rows += [
        {"clip_id": "C_AKU_0", "Series_ID": "AKU_S1", "Episode_ID": "EP01"},
        {"clip_id": "C_CTRL_0", "Series_ID": "DS_S1", "Episode_ID": "EP01"},
    ]
    _write_csv(root / st.DEFAULT_CLIP_META_REL, meta_rows, ["clip_id", "Series_ID", "Episode_ID"])


class TestTrainIFNetAnimeV3(unittest.TestCase):
    def test_01_static_invariants_lazy_torch_zero_assert_and_valid_colab_notebook(self) -> None:
        prod_p = REPO_ROOT / "scripts/train_ifnet_anime_v3.py"
        tree = ast.parse(prod_p.read_text(encoding="utf-8"))
        asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        self.assertEqual(asserts, [], f"train_ifnet_anime_v3.py MUST have 0 AST asserts, found {asserts}")

        proc = subprocess.run(
            [sys.executable, "-B", "-c", "import sys; import scripts.train_ifnet_anime_v3; print('TORCH_LOADED=', 'torch' in sys.modules)"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("TORCH_LOADED= False", proc.stdout)

        nb_p = REPO_ROOT / "colab_train_runner_v3.ipynb"
        nb = json.loads(nb_p.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        all_src = "\n".join("".join(c.get("source", [])) for c in nb.get("cells", []))
        self.assertIn("train_ifnet_anime_v3.py", all_src)
        self.assertIn("pack_colab_v3.py", all_src)
        self.assertIn("--resume", all_src)

    def test_02_locked_schedule_extension_rule_roc_auc_g2_gate_and_param_groups(self) -> None:
        # Cosine schedule: 5% warmup -> 1.0 -> 10% floor
        self.assertAlmostEqual(tr3.compute_cosine_lr_multiplier(0, 100), 0.2, places=6)
        self.assertAlmostEqual(tr3.compute_cosine_lr_multiplier(4, 100), 1.0, places=6)
        self.assertAlmostEqual(tr3.compute_cosine_lr_multiplier(100, 100), 0.10, places=6)

        # G1 extension rule: >= 2% drop between preceding 100 steps and last 100 steps
        self.assertTrue(tr3.should_extend_g1_from_step0([1.0] * 100 + [0.97] * 100))
        self.assertFalse(tr3.should_extend_g1_from_step0([1.0] * 100 + [0.99] * 100))
        self.assertFalse(tr3.should_extend_g1_from_step0([1.0] * 150))

        # Binary ROC-AUC
        self.assertAlmostEqual(tr3.compute_binary_roc_auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])), 1.0, places=6)
        self.assertAlmostEqual(tr3.compute_binary_roc_auc(np.array([0, 0, 1, 1]), np.array([0.5, 0.5, 0.5, 0.5])), 0.5, places=6)

        # G2 gate evaluation
        good_m = {
            "recovery_all_damaged": 0.05,
            "recovery_ci95": {"mean": 0.05, "ci95_lo": 0.01, "ci95_hi": 0.09, "n_clips": 16, "valid": True},
            "net_flow_miss_recovery": 0.02,
            "delta_lpips_clean": 0.0005,
            "delta_line_f1_1px": -0.002,
            "delta_line_f1_1px_ci95": {"mean": -0.002, "ci95_lo": -0.006, "ci95_hi": 0.002, "n_clips": 16, "valid": True},
            "delta_psnr_db": -0.02,
        }
        self.assertTrue(tr3.evaluate_g2_gate(good_m)["passed"])
        self.assertFalse(tr3.evaluate_g2_gate({**good_m, "delta_lpips_clean": 0.002})["passed"])
        self.assertFalse(tr3.evaluate_g2_gate({**good_m, "delta_psnr_db": -0.08})["passed"])
        self.assertFalse(
            tr3.evaluate_g2_gate({**good_m, "delta_line_f1_1px_ci95": {"mean": -0.01, "ci95_lo": -0.02, "ci95_hi": -0.006, "n_clips": 16, "valid": True}})["passed"]
        )

        # Locked AdamW param groups: block2..4 LR=3e-5, new=3e-4, wd=0 on alpha_raw & biases
        from model.IFNet_AnimeV3 import build_ifnet_anime_v3

        model = build_ifnet_anime_v3(device="cpu")
        tr3._configure_arm_trainability(model, tr3.resolve_arm_config("C"))
        groups = tr3.build_locked_optimizer_param_groups(model)
        alpha_groups = [g for g in groups if g["name"] == "fusion_alpha"]
        self.assertEqual(len(alpha_groups), 1)
        self.assertEqual(alpha_groups[0]["weight_decay"], 0.0)
        self.assertAlmostEqual(alpha_groups[0]["lr"], 3e-4, places=9)
        for g in groups:
            if "no_decay" in g["name"]:
                self.assertEqual(g["weight_decay"], 0.0)

    def test_03_g0_probe_parity_live_grads_and_vram_crop_fallback_order(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_d = Path(td) / "g0"
            probe_calls = []

            def _mock_vram_probe(csz: int, mb: int):
                probe_calls.append((csz, mb))
                if csz == 576:
                    return False, 7100.0
                if csz == 512 and mb == 2:
                    return False, 6900.0
                return True, 6100.0

            res = tr3.run_anime_v3_pipeline(
                mode="g0_probe",
                arm="C",
                data_root=REPO_ROOT,
                out_dir=out_d,
                device="cpu",
                dry_run_mock=True,
                vram_probe_fn=_mock_vram_probe,
            )
            self.assertTrue(res["passed"])
            self.assertTrue(res["parity_passed"])
            self.assertLessEqual(res["step0_fp32_max_abs_diff"], tr3.STEP0_FP32_PARITY_MAX_ABS)
            self.assertTrue(res["grads_ok"])
            self.assertEqual(res["selected_crop_size"], 512)
            self.assertEqual(res["selected_microbatch"], 1)
            self.assertEqual(res["selected_grad_accum"], 4)
            self.assertEqual(probe_calls, [(576, 2), (576, 1), (512, 2), (512, 1)])
            self.assertTrue((out_d / "g0_probe_result.json").is_file())

    def test_04_g1_overfit_and_restart_from_step0_extension(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _mk_synthetic_repo(root, n_train=8)
            out_g1 = root / "out_g1"
            eval_calls = {"n": 0}

            def _g1_eval_stub(ckpt_p: Path) -> Dict[str, Any]:
                eval_calls["n"] += 1
                if "ext_3000" not in str(ckpt_p):
                    return {"inside_crop_rec_all": 0.06, "inside_crop_dclean": 0.0002, "full_frame_diag": {}}
                return {"inside_crop_rec_all": 0.14, "inside_crop_dclean": 0.0002, "full_frame_diag": {}}

            with mock.patch.object(tr3, "should_extend_g1_from_step0", return_value=True):
                res = tr3.run_anime_v3_pipeline(
                    mode="g1_overfit",
                    arm="C",
                    data_root=root,
                    out_dir=out_g1,
                    device="cpu",
                    dry_run_mock=True,
                    crop_size=64,
                    effective_batch=4,
                    microbatch=2,
                    g1_steps=2,
                    g1_allow_extend=True,
                    save_every_steps=1,
                    enforce_exact_counts=False,
                    g1_eval_fn=_g1_eval_stub,
                )
            self.assertTrue(res["extended_from_step0"])
            self.assertTrue(res["passed"])
            self.assertEqual(res["steps_executed"], 4)
            self.assertEqual(eval_calls["n"], 4)  # EMA + raw on initial run & EMA + raw on ext_3000
            self.assertTrue((out_g1 / "ext_3000" / "ema_g1_overfit_ext_C.pt").is_file())
            self.assertTrue((out_g1 / "g1_overfit_result.json").is_file())

    def test_05_g2_screen_portable_cross_path_cross_microbatch_resume_and_fail_closed_digest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _mk_synthetic_repo(root, n_train=8)
            out_a = root / "machine_local"
            out_b = root / "machine_colab"

            def _g2_eval_stub(_ckpt: Path) -> Dict[str, Any]:
                return {
                    "recovery_all_damaged": 0.06,
                    "recovery_ci95": {"mean": 0.06, "ci95_lo": 0.02, "ci95_hi": 0.10, "n_clips": 2, "valid": True},
                    "net_flow_miss_recovery": 0.04,
                    "delta_lpips_clean": 0.0002,
                    "delta_line_f1_1px": 0.001,
                    "delta_line_f1_1px_ci95": {"mean": 0.001, "ci95_lo": -0.002, "ci95_hi": 0.004, "n_clips": 2, "valid": True},
                    "delta_psnr_db": 0.05,
                    "vis_auc_dev": 0.80,
                    "ctrl_seen_summary": {"n_clips": 2},
                }

            # Run 2 steps on "local" with microbatch=1 (total_steps = 2 epochs * 2 steps/ep = 4)
            res_part = tr3.run_anime_v3_pipeline(
                mode="g2_screen",
                arm="C",
                data_root=root,
                out_dir=out_a,
                device="cpu",
                dry_run_mock=True,
                crop_size=64,
                effective_batch=4,
                microbatch=1,
                g2_epochs=2,
                save_every_steps=1,
                max_steps_override=2,
                enforce_exact_counts=False,
                g2_eval_fn=_g2_eval_stub,
            )
            self.assertEqual(res_part["step"], 2)
            self.assertTrue((out_a / "last_state.pt").is_file())

            # Copy last_state.pt to a completely different path ("colab") and resume with microbatch=2!
            out_b.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out_a / "last_state.pt", out_b / "last_state.pt")
            res_resumed = tr3.run_anime_v3_pipeline(
                mode="g2_screen",
                arm="C",
                data_root=root,
                out_dir=out_b,
                device="cpu",
                dry_run_mock=True,
                crop_size=64,
                effective_batch=4,
                microbatch=2,
                g2_epochs=2,
                save_every_steps=1,
                enforce_exact_counts=False,
                g2_eval_fn=_g2_eval_stub,
            )
            self.assertEqual(res_resumed["step"], 4)
            self.assertTrue(res_resumed["passed"])
            self.assertTrue((out_b / "g2_screen_result.json").is_file())

            # Fail-closed digest mismatch: changing arm (C -> A) on --resume MUST raise ValueError!
            with self.assertRaises(ValueError):
                tr3.run_anime_v3_pipeline(
                    mode="g2_screen",
                    arm="A",
                    data_root=root,
                    out_dir=out_b,
                    device="cpu",
                    dry_run_mock=True,
                    crop_size=64,
                    effective_batch=4,
                    microbatch=2,
                    g2_epochs=2,
                    resume=True,
                    enforce_exact_counts=False,
                    g2_eval_fn=_g2_eval_stub,
                )

    def test_06_b1_b2_fail_closed_teacher_shards_and_b3_real_evaluators(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _mk_synthetic_repo(root, n_train=4)
            split_res = st.build_and_audit_wf30_splits(
                data_root=root, enforce_exact_counts=False, check_frame_hashes=False, require_eval_manifests=False
            )
            train_rows = split_res["train_rows"]
            patch_root = root / st.DEFAULT_PATCH_ROOT_REL

            # B1 + B2: non-mock dataset WITHOUT teacher shards MUST fail-closed (no 0.5*(A+C) or zero mask fallback)
            ds_bad = tr3._build_torch_dataset(
                train_rows,
                patch_root=patch_root,
                teacher_manifest=None,
                teacher_shards_root=None,
                crop_size=64,
                augment=False,
                seed=42,
                dry_run_mock=False,
            )
            with self.assertRaises(ValueError):
                _ = ds_bad[0]

            # B1: non-mock dataset WITH teacher shards loads real base_pred_u8 != 0.5*(img0+img1)
            import cv2

            for r_idx, row in enumerate(train_rows):
                for k_i, col in enumerate(("rel_A", "rel_B", "rel_C")):
                    fp = patch_root / row[col]
                    fp.parent.mkdir(parents=True, exist_ok=True)
                    val = np.uint8(30 + r_idx * 10 + k_i * 15)
                    cv2.imwrite(str(fp), np.full((64, 64, 3), val, dtype=np.uint8))

            shards_dir = root / "teacher_shards"
            def _zero_flow(s: np.ndarray, d: np.ndarray) -> np.ndarray:
                return np.zeros((2, s.shape[0], s.shape[1]), dtype=np.float32)

            def _const_base(a: np.ndarray, c: np.ndarray, t: float) -> Dict[str, np.ndarray]:
                arr = np.full_like(a, 0.91, dtype=np.float32)
                return {"pred": arr, "w0": arr, "w1": arr}

            t_man = st.build_teacher_shards(
                train_rows,
                shards_dir,
                data_root=root,
                shard_size=2,
                dry_run_mock=False,
                raft_flow_fn=_zero_flow,
                base_rife_fn=_const_base,
            )
            ds_ok = tr3._build_torch_dataset(
                train_rows,
                patch_root=patch_root,
                teacher_manifest=t_man,
                teacher_shards_root=shards_dir,
                crop_size=64,
                augment=False,
                seed=42,
                dry_run_mock=False,
            )
            item0 = ds_ok[0]
            lin_blend = 0.5 * (item0["img0"] + item0["img1"])
            diff = float((item0["base_s10"] - lin_blend).abs().max().item())
            self.assertGreater(diff, 0.05)

            # B3: real G1 inside-crop and G2 full-frame evaluators execute cleanly on saved EMA checkpoint
            out_eval = root / "out_b3"
            res_g1 = tr3.run_anime_v3_pipeline(
                mode="g1_overfit",
                arm="C",
                data_root=root,
                out_dir=out_eval,
                device="cpu",
                dry_run_mock=True,
                crop_size=64,
                effective_batch=4,
                microbatch=2,
                g1_steps=1,
                save_every_steps=1,
                enforce_exact_counts=False,
            )
            self.assertIn("inside_crop_rec_all", res_g1["eval"])
            self.assertIn("inside_crop_dclean", res_g1["eval"])
            g2_eval_fn = tr3.build_g2_fullframe_evaluator(
                split_res["dev_unseen_rows"],
                split_res["ctrl_seen_rows"],
                data_root=root,
                device="cpu",
                dry_run_mock=True,
                seed=42,
                n_bootstrap=50,
            )
            g2_ev = g2_eval_fn(Path(res_g1["ema_ckpt_path"]))
            for req_key in (
                "recovery_all_damaged",
                "recovery_ci95",
                "net_flow_miss_recovery",
                "delta_lpips_clean",
                "delta_line_f1_1px",
                "delta_line_f1_1px_ci95",
                "delta_psnr_db",
                "vis_auc_dev",
                "alpha",
                "ctrl_seen_summary",
            ):
                self.assertIn(req_key, g2_ev)

    def test_07_g2_vis4_head_sign_and_canonical_d0_fail_closed(self) -> None:
        import torch

        # 1) _run_anime_v3_inference_rgb MUST pick 'vis4' (NOT 'vis2'), pass orig_hw=(orig_h, orig_w), and fail-closed if 'vis4' missing
        class _DummyModel:
            def __init__(self, include_vis4: bool = True) -> None:
                self.include_vis4 = include_vis4
                self.seen_orig_hw = None

            def __call__(self, x_in, timestep=0.5, orig_hw=None, return_aux=True):
                self.seen_orig_hw = orig_hw
                b, _, h, w = x_in.shape
                pred = torch.zeros((b, 3, h, w), dtype=torch.float32)
                vis_dict = {"vis2": torch.full((b, 2, h, w), -5.0), "vis3": torch.zeros((b, 2, h, w))}
                if self.include_vis4:
                    vis_dict["vis4"] = torch.full((b, 2, h, w), +4.0)
                return [], None, [], {"pred": pred, "vis_logits": vis_dict}

        img = np.zeros((64, 64, 3), dtype=np.float32)
        dm_ok = _DummyModel(include_vis4=True)
        _, vl = tr3._run_anime_v3_inference_rgb(dm_ok, img, img, "cpu")
        self.assertEqual(dm_ok.seen_orig_hw, (64, 64))
        self.assertTrue(np.allclose(vl, 4.0))
        with self.assertRaises(KeyError):
            tr3._run_anime_v3_inference_rgb(_DummyModel(include_vis4=False), img, img, "cpu")

        # 2) G2 evaluator MUST fail-closed on RAFT error (NO silent fallback to flow_miss=damaged)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _mk_synthetic_repo(root, n_train=4)
            split_res = st.build_and_audit_wf30_splits(
                data_root=root, enforce_exact_counts=False, check_frame_hashes=False, require_eval_manifests=False
            )
            res_g1 = tr3.run_anime_v3_pipeline(
                mode="g1_overfit",
                arm="C",
                data_root=root,
                out_dir=root / "out_g1",
                device="cpu",
                dry_run_mock=True,
                crop_size=64,
                effective_batch=4,
                microbatch=2,
                g1_steps=1,
                save_every_steps=1,
                enforce_exact_counts=False,
            )
            ckpt_p = Path(res_g1["ema_ckpt_path"])
            g2_eval_fn = tr3.build_g2_fullframe_evaluator(
                split_res["dev_unseen_rows"],
                split_res["ctrl_seen_rows"],
                data_root=root,
                device="cpu",
                dry_run_mock=True,
                seed=42,
                n_bootstrap=20,
            )
            from scripts.precheck_v3 import data_and_models as _dm

            orig_builder = _dm.build_precheck_models

            def _broken_raft_builder(*args, **kwargs):
                b = orig_builder(*args, **kwargs)
                def _boom(_s, _d):
                    raise RuntimeError("RAFT failure must fail-closed")
                b["raft_flow_fn"] = _boom
                return b

            with mock.patch.object(_dm, "build_precheck_models", side_effect=_broken_raft_builder):
                with self.assertRaises(RuntimeError):
                    g2_eval_fn(ckpt_p)

            # 3) Vis AUC sign check with canonical neg=(~fb|~inb) & err>=NEG:
            # Inject RAFT mock with FB inconsistency on moving regions so both pos (visible) and neg (occluded) classes exist
            def _occluding_raft_builder(*args, **kwargs):
                b = orig_builder(*args, **kwargs)

                def _raft_with_occ(src, dst):
                    diff = np.mean(np.abs(src - dst), axis=-1)
                    flow = np.zeros((2, src.shape[0], src.shape[1]), dtype=np.float32)
                    # Asymmetric non-zero flow on moving region -> FB inconsistent (~fb) & high warp error -> neg=1!
                    flow[0] = np.where(diff > 0.05, 12.0, 0.0).astype(np.float32)
                    return flow

                b["raft_flow_fn"] = _raft_with_occ
                return b

            def _perfect_vis_infer(_model, img_a, img_c, _dev):
                diff_ac = np.mean(np.abs(img_a - img_c), axis=-1)
                is_static = diff_ac < 0.02
                vl_oracle = np.where(is_static, 5.0, -5.0).astype(np.float32)
                vis_2hw = np.stack([vl_oracle, vl_oracle], axis=0)
                return 0.5 * (img_a + img_c), vis_2hw

            with mock.patch.object(_dm, "build_precheck_models", side_effect=_occluding_raft_builder):
                with mock.patch.object(tr3, "_run_anime_v3_inference_rgb", side_effect=_perfect_vis_infer):
                    ev_ok = g2_eval_fn(ckpt_p)
                auc_pos = float(ev_ok["vis_auc_dev"])
                self.assertGreater(auc_pos, 0.75)
                # Flipping vis4 sign MUST invert AUC (proves P(visible) sign alignment, not 1 - AUC)
                with mock.patch.object(
                    tr3,
                    "_run_anime_v3_inference_rgb",
                    side_effect=lambda m, a, c, d: (_perfect_vis_infer(m, a, c, d)[0], -_perfect_vis_infer(m, a, c, d)[1]),
                ):
                    ev_inv = g2_eval_fn(ckpt_p)
                self.assertLess(float(ev_inv["vis_auc_dev"]), 0.25)

    def test_08_rev2_picklable_win_dataloader_ema_warmup_backbone_and_clean_colab_extract(self) -> None:
        import pickle
        import tarfile
        from torch.utils.data import DataLoader
        from scripts import pack_colab_v3 as pk

        # 1) EMA warmup curve
        self.assertAlmostEqual(tr3.compute_ema_decay(0), 0.1, places=5)
        self.assertLess(tr3.compute_ema_decay(50), 0.90)
        self.assertLessEqual(tr3.compute_ema_decay(100000), tr3.LOCKED_EMA_DECAY)

        # 2) Fail-closed backbone resolution (no silent random weights on non-mock)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with self.assertRaises(FileNotFoundError):
                tr3._resolve_and_verify_backbone_ckpt(data_root=root, backbone_ckpt=None, dry_run_mock=False)
            fake_fn = root / st.FLOWNET_CKPT_REL
            fake_fn.parent.mkdir(parents=True, exist_ok=True)
            fake_fn.write_bytes(b"dummy_flownet")
            with self.assertRaises(ValueError):
                tr3._resolve_and_verify_backbone_ckpt(
                    data_root=root,
                    backbone_ckpt=None,
                    dry_run_mock=False,
                    expected_flownet_sha256="0" * 64,
                )

            # 3) Top-level picklable AnimeV3TorchDataset + Windows DataLoader(num_workers=2) + epoch-varying aug seed
            _mk_synthetic_repo(root, n_train=4)
            split_res = st.build_and_audit_wf30_splits(
                data_root=root, enforce_exact_counts=False, check_frame_hashes=False, require_eval_manifests=False
            )
            ds = tr3._build_torch_dataset(
                split_res["train_rows"],
                patch_root=root / st.DEFAULT_PATCH_ROOT_REL,
                teacher_manifest=None,
                teacher_shards_root=None,
                crop_size=64,
                augment=True,
                seed=42,
                dry_run_mock=True,
            )
            ds_rt = pickle.loads(pickle.dumps(ds))
            self.assertEqual(len(ds_rt), 4)
            ds_rt.set_epoch(0)
            s_ep0 = ds_rt[0]["img0"]
            ds_rt.set_epoch(1)
            s_ep1 = ds_rt[0]["img0"]
            self.assertGreater(float((s_ep0 - s_ep1).abs().max().item()), 1e-4)

            dl = DataLoader(ds_rt, batch_size=2, shuffle=False, num_workers=2)
            batches = list(dl)
            self.assertEqual(len(batches), 2)
            self.assertEqual(tuple(batches[0]["img0"].shape), (2, 3, 64, 64))

            # 4) Clean Colab extraction outside source repo: prebuilt splits + lossless PNG eval frames + v3 teacher
            import cv2

            patches = root / st.DEFAULT_PATCH_ROOT_REL
            for r_idx, row in enumerate(split_res["train_rows"] + split_res["dev_unseen_rows"] + split_res["ctrl_seen_rows"]):
                for k_i, col in enumerate(("rel_A", "rel_B", "rel_C")):
                    fp = patches / row[col]
                    fp.parent.mkdir(parents=True, exist_ok=True)
                    rng = np.random.default_rng(5000 + r_idx * 10 + k_i)
                    arr = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
                    cv2.imwrite(str(fp), arr)

            splits_dir = root / "splits_out"
            split_built = st.build_and_audit_wf30_splits(
                data_root=root, enforce_exact_counts=False, check_frame_hashes=True, require_eval_manifests=False, out_dir=splits_dir
            )
            ef_dir = root / "eval_png_out"
            pk.build_eval_frames_png_cache(
                split_built["train_rows"][:2] + split_built["dev_unseen_rows"] + split_built["ctrl_seen_rows"],
                ef_dir,
                data_root=root,
                decode_fn=lambda _r, row: tr3._synthesize_eval_mock_triplet(str(row["triplet_id"]), mock_hw=64),
                expected_hw=None,
            )
            pack_out = root / "pack_out"
            pk.pack_colab_v3_bundle(
                pack_out,
                data_root=root,
                split_result=split_built,
                split_artifacts_dir=splits_dir,
                eval_frames_dir=ef_dir,
                include_flownet_pkl=False,
                include_patches=True,
                enforce_exact_counts=False,
                check_frame_hashes=True,
                expected_eval_hw=None,
            )
            # Extract into a brand-new clean directory with NO source manifests!
            clean_dir = root / "clean_colab_extract"
            clean_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(str(pack_out / pk.DEFAULT_TAR_NAME), "r") as tar:
                tar.extractall(str(clean_dir), filter="data")
            self.assertFalse((clean_dir / st.DEFAULT_DEV56_MANIFEST_REL).exists())
            res_colab = tr3.run_anime_v3_pipeline(
                mode="g1_overfit",
                arm="C",
                data_root=clean_dir,
                splits_dir=clean_dir / "splits",
                use_prebuilt_splits=True,
                eval_frames_dir=clean_dir / "eval_frames_png",
                out_dir=clean_dir / "out_g1",
                device="cpu",
                dry_run_mock=True,
                crop_size=64,
                effective_batch=4,
                microbatch=2,
                g1_steps=1,
                save_every_steps=1,
                enforce_exact_counts=False,
            )
            self.assertIn("raw_eval", res_colab)
            self.assertIn("teacher_flow_ceiling_rec_all", res_colab["eval"]["full_frame_diag"])

    def test_09_rev3_g1_x0_y0_all_arms_rows_digest_and_isolated_colab_subprocess(self) -> None:
        import os
        import subprocess
        import tarfile
        from scripts import pack_colab_v3 as pk

        # 1) _g1_train_crop_slices uses exact (x0, y0) + aligned offset (NOT frame center) & fails closed on non-mock if missing
        sy, sx = tr3._g1_train_crop_slices(
            {"triplet_id": "T1", "x0": "767", "y0": "213", "crop_size": "576"},
            (1080, 1920),
            512,
            dry_run_mock=False,
        )
        # (576-512)//2 = 32 -> even aligned offset = 32 -> y0=213+32=245, x0=767+32=799
        self.assertEqual((sy.start, sy.stop), (245, 245 + 512))
        self.assertEqual((sx.start, sx.stop), (799, 799 + 512))
        with self.assertRaises(ValueError):
            tr3._g1_train_crop_slices({"triplet_id": "T1"}, (1080, 1920), 512, dry_run_mock=False)

        # 2) _rows_digest hashes full row columns (changing x0 invalidates resume digest even with same triplet_id)
        d1 = tr3._rows_digest([{"triplet_id": "T1", "x0": "100", "y0": "200"}])
        d2 = tr3._rows_digest([{"triplet_id": "T1", "x0": "104", "y0": "200"}])
        self.assertNotEqual(d1, d2)

        # 3) g1_overfit --arm ALL runs A, B, C uniformly (no single-arm divergence)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _mk_synthetic_repo(root, n_train=4)
            res_all = tr3.run_anime_v3_pipeline(
                mode="g1_overfit",
                arm="ALL",
                data_root=root,
                out_dir=root / "out_all",
                device="cpu",
                dry_run_mock=True,
                crop_size=64,
                effective_batch=4,
                microbatch=2,
                g1_steps=1,
                save_every_steps=1,
                enforce_exact_counts=False,
                g1_eval_fn=lambda _p: {"inside_crop_rec_all": 0.15, "inside_crop_dclean": 0.0001, "full_frame_diag": {}},
            )
            self.assertEqual(sorted(res_all["arms"].keys()), ["A", "B", "C"])
            self.assertTrue(res_all["passed"])
            self.assertFalse(res_all["uniform_extended_from_step0"])

        # 4) Isolated subprocess clean-extract test (cwd=extract_dir, -I isolated mode, NO source repo on sys.path!)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "bundle_out"
            extract_dir = Path(td) / "clean_extract"
            extract_dir.mkdir(parents=True, exist_ok=True)
            # Pack real code closure from REPO_ROOT (without patches/weights for speed)
            split_real = st.build_and_audit_wf30_splits(
                data_root=REPO_ROOT, enforce_exact_counts=True, check_frame_hashes=False, out_dir=Path(td) / "splits"
            )
            pk.pack_colab_v3_bundle(
                out_dir,
                data_root=REPO_ROOT,
                split_result=split_real,
                split_artifacts_dir=Path(td) / "splits",
                include_flownet_pkl=False,
                include_raft_ckpt=False,
                include_patches=False,
                enforce_exact_counts=False,
                require_complete_bundle=False,
            )
            with tarfile.open(str(out_dir / pk.DEFAULT_TAR_NAME), "r") as tar:
                tar.extractall(str(extract_dir), filter="data")

            # Run python -B in isolated cwd=extract_dir with PYTHONPATH cleared so REPO_ROOT is NOT importable!
            env_clean = {k: v for k, v in os.environ.items() if k.upper() != "PYTHONPATH"}
            env_clean["CUDA_VISIBLE_DEVICES"] = "-1"
            probe_code = (
                "import sys; "
                "from pathlib import Path; "
                "assert all('VFI Animasi 2D' not in p for p in sys.path), sys.path; "
                "import scripts.train_ifnet_anime_v3 as tr; "
                "import scripts.vfi_v2.raft_splat_unet; "
                "import scripts.vfi_v2.metrics_and_stats_1080p; "
                "import scripts.precheck_v3.data_and_models; "
                "import scripts.precheck_v4.multiscale_arms; "
                "import scripts.diag_rife_anime_anatomy; "
                "import scripts.config; "
                "import model.RIFE_HDv3; "
                "print('ISOLATED_CLOSURE_OK')"
            )
            proc = subprocess.run(
                [sys.executable, "-B", "-c", probe_code],
                cwd=str(extract_dir),
                env=env_clean,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"Isolated closure failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}")
            self.assertIn("ISOLATED_CLOSURE_OK", proc.stdout)

        # 5) 1080p full-frame dimension guard MUST reject 576x576 patch PNGs on BOTH builder & non-mock loader
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sample_row = {
                "triplet_id": "CLIP_0001_S2_F0_2_4",
                "clip_id": "CLIP_0001",
                "Series_Group_ID": "DEMON_SLAYER",
            }
            patch_dec = lambda _r, _row: (np.zeros((576, 576, 3), dtype=np.float32),) * 3
            with self.assertRaises(ValueError):
                pk.build_eval_frames_png_cache([sample_row], td_p / "bad_default", decode_fn=patch_dec)
            # Even if a 576x576 cache is built with expected_hw=None, non-mock loader MUST still reject it!
            pk.build_eval_frames_png_cache([sample_row], td_p / "patch_cache", decode_fn=patch_dec, expected_hw=None)
            cache = tr3._load_eval_frames_png_manifest(td_p / "patch_cache")
            with self.assertRaises(ValueError):
                tr3._decode_eval_triplet_fullframe_or_mock(sample_row, REPO_ROOT, dry_run_mock=False, eval_png_cache=cache)
            # Also reject 576x576 returned from _default_decode_triplet_1080p on non-mock
            from scripts import diag_rife_anime_anatomy as _diag

            with mock.patch.object(_diag, "_default_decode_triplet_1080p", side_effect=patch_dec):
                with self.assertRaises(ValueError):
                    tr3._decode_eval_triplet_fullframe_or_mock(sample_row, REPO_ROOT, dry_run_mock=False)

        # 6) #712: _fb_consistency_fullres_3px uses max(fwd_mag, bwd_warped_mag) matching teacher half-res check
        f_fwd = np.zeros((2, 16, 16), dtype=np.float32)
        f_bwd = np.zeros((2, 16, 16), dtype=np.float32)
        f_fwd[0, 8, 8] = 20.0
        # Warped bwd at (8, 8) reads from x=min(15, 8+20)=15; set uniform bwd=-24.1 so bwd_warped_mag=24.1
        # fb_err = |20 - 24.1| = 4.1; old fwd_mag tol = 3.0 + 0.05*20 = 4.0 (False); new max tol = 3.0 + 0.05*24.1 = 4.205 (True)!
        f_bwd[0, :, :] = -24.1
        # Keep in_bounds by using smaller flow: fwd=2.0, bwd=-5.2 -> fb_err=3.2; old tol=3.1 (False), new tol=3.0+0.05*5.2=3.26 (True)
        f_fwd[0, 8, 8] = 2.0
        f_bwd[0, :, :] = -5.2
        ok_fb, _ = tr3._fb_consistency_fullres_3px(f_fwd, f_bwd, abs_px=3.0, rel=0.05)
        self.assertTrue(bool(ok_fb[8, 8]))

        # 7) Rev 6: G1 produces 0 epoch snapshots (disk/Drive guard), G2 produces ema_ep*.pt (provenance) + state_ep*.pt (resumable),
        #    and empty sha256_* rejected on non-mock eval PNG cache
        with tempfile.TemporaryDirectory() as td:
            import torch

            root = Path(td)
            _mk_synthetic_repo(root, n_train=4)
            out_g1 = root / "out_g1_no_ep_snap"
            tr3.run_anime_v3_pipeline(
                mode="g1_overfit",
                arm="C",
                data_root=root,
                out_dir=out_g1,
                device="cpu",
                dry_run_mock=True,
                crop_size=64,
                effective_batch=4,
                microbatch=2,
                g1_steps=2,
                save_every_steps=1,
                enforce_exact_counts=False,
                g1_eval_fn=lambda _p: {"inside_crop_rec_all": 0.15, "inside_crop_dclean": 0.0001, "full_frame_diag": {}},
            )
            self.assertEqual(list(out_g1.glob("ema_ep*.pt")), [])
            self.assertEqual(list(out_g1.glob("state_ep*.pt")), [])

            out_g2 = root / "out_g2_ep_snap"
            tr3.run_anime_v3_pipeline(
                mode="g2_screen",
                arm="C",
                data_root=root,
                out_dir=out_g2,
                device="cpu",
                dry_run_mock=True,
                crop_size=64,
                effective_batch=4,
                microbatch=2,
                g2_epochs=2,
                save_every_steps=1,
                enforce_exact_counts=False,
                g2_eval_fn=lambda _p: {
                    "dev_unseen_summary": {"rec_all_mean": 0.12, "lpips_mean": 0.05, "dclean_mean": 0.0001},
                    "vis_auc_dev": 0.80,
                    "ctrl_seen_summary": {"n_clips": 2, "rec_all_mean": 0.10, "dclean_mean": 0.0001},
                },
            )
            ema_ep1 = out_g2 / "ema_ep001.pt"
            state_ep1 = out_g2 / "state_ep001.pt"
            self.assertTrue(ema_ep1.is_file())
            self.assertTrue(state_ep1.is_file())
            ema_ep_ckpt = torch.load(str(ema_ep1), map_location="cpu", weights_only=True)
            ema_meta = ema_ep_ckpt["metadata"]
            for req_k in ("code_sha256", "manifest_sha256", "teacher_manifest_sha256", "recipe_config", "signature"):
                self.assertIn(req_k, ema_meta)
            self.assertTrue(bool(ema_meta["code_sha256"]))
            self.assertTrue(bool(ema_meta["manifest_sha256"]))
            loaded_ep_state = tr3._load_and_validate_train_state(state_ep1, expected_signature=ema_meta["signature"])
            for st_k in ("optimizer_state_dict", "scaler_state_dict", "torch_cpu_rng", "step", "epoch", "sampler_cursor", "loss_history"):
                self.assertIn(st_k, loaded_ep_state)
            final_ema_ckpt = torch.load(str(out_g2 / "ema_g2_screen_C.pt"), map_location="cpu", weights_only=True)
            for req_k in ("code_sha256", "manifest_sha256", "teacher_manifest_sha256", "recipe_config", "signature"):
                self.assertIn(req_k, final_ema_ckpt["metadata"])

            # Empty sha256_A in eval PNG manifest MUST fail-closed on non-mock
            ef_empty = root / "ef_empty_sha"
            ef_empty.mkdir(parents=True, exist_ok=True)
            import cv2
            for lt in ("A", "B", "C"):
                cv2.imwrite(str(ef_empty / f"T0_{lt}.png"), np.zeros((16, 16, 3), dtype=np.uint8))
            bad_cache = {
                "root": ef_empty,
                "manifest": {
                    "schema_version": "wf30_eval_frames_png_v1",
                    "triplets": {"T0": {"rel_A": "T0_A.png", "sha256_A": "", "rel_B": "T0_B.png", "sha256_B": "", "rel_C": "T0_C.png", "sha256_C": "", "hw": [16, 16]}},
                },
            }
            with self.assertRaisesRegex(ValueError, "sha256_A kosong"):
                tr3._decode_from_eval_png_cache("T0", bad_cache, expected_hw=(16, 16))

    def test_10_rev7_cli_loss_flags_g0_tf32_logging_outside_crop_and_minors(self):
        import math
        import torch

        # 1) CLI parser defaults match Rev 6 & parse overrides cleanly
        parser = tr3.build_arg_parser()
        a_def = parser.parse_args(["--out-dir", "tmp_out"])
        self.assertFalse(a_def.teacher_exclude_clean)
        self.assertIsNone(a_def.w_teacher_flow)
        self.assertEqual(a_def.teacher_grad_tau, 0.0)
        self.assertEqual(a_def.w_clean_anchor, 0.5)

        a_ov = parser.parse_args([
            "--out-dir", "tmp_out",
            "--teacher-exclude-clean",
            "--w-teacher-flow", "0.02",
            "--teacher-grad-tau", "0.015",
            "--w-clean-anchor", "1.0",
        ])
        self.assertTrue(a_ov.teacher_exclude_clean)
        self.assertAlmostEqual(a_ov.w_teacher_flow, 0.02)
        self.assertAlmostEqual(a_ov.teacher_grad_tau, 0.015)
        self.assertAlmostEqual(a_ov.w_clean_anchor, 1.0)
        a_no = parser.parse_args(["--out-dir", "tmp_out", "--no-teacher-exclude-clean"])
        self.assertFalse(a_no.teacher_exclude_clean)

        # Fail-closed validation on Arm A and invalid numbers
        with self.assertRaises(ValueError):
            tr3.resolve_effective_loss_config("A", w_teacher_flow=0.02)
        self.assertEqual(tr3.resolve_effective_loss_config("A", w_teacher_flow=0.0)["w_teacher_flow"], 0.0)
        for bad_kw in (
            {"w_teacher_flow": -0.01},
            {"w_teacher_flow": float("nan")},
            {"w_teacher_flow": float("inf")},
            {"teacher_grad_tau": -0.1},
            {"teacher_grad_tau": float("nan")},
            {"w_clean_anchor": -0.5},
            {"w_clean_anchor": float("inf")},
        ):
            with self.assertRaises(ValueError, msg=str(bad_kw)):
                tr3.resolve_effective_loss_config("C", **bad_kw)

        # 2) run_g0_probe disables TF32 + enables deterministic cuDNN inside parity block & restores in finally
        prev_c_tf32 = torch.backends.cudnn.allow_tf32
        prev_m_tf32 = torch.backends.cuda.matmul.allow_tf32
        prev_c_det = torch.backends.cudnn.deterministic
        observed_flags = {}
        try:
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.deterministic = False
            from model import IFNet_HDv3 as _hd

            orig_fwd = _hd.IFNet.forward

            def _spy_fwd(self_m, *args, **kwargs):
                observed_flags["cudnn_tf32"] = torch.backends.cudnn.allow_tf32
                observed_flags["matmul_tf32"] = torch.backends.cuda.matmul.allow_tf32
                observed_flags["cudnn_det"] = torch.backends.cudnn.deterministic
                return orig_fwd(self_m, *args, **kwargs)

            with tempfile.TemporaryDirectory() as td_g0:
                with mock.patch.object(_hd.IFNet, "forward", new=_spy_fwd):
                    g0_res = tr3.run_g0_probe(
                        data_root=Path(td_g0),
                        out_dir=Path(td_g0) / "g0",
                        device="cpu",
                        dry_run_mock=True,
                        teacher_exclude_clean=True,
                        w_teacher_flow=0.02,
                        teacher_grad_tau=0.01,
                        w_clean_anchor=1.0,
                    )
                self.assertTrue(g0_res["passed"])
                self.assertEqual(observed_flags, {"cudnn_tf32": False, "matmul_tf32": False, "cudnn_det": True})
                self.assertTrue(torch.backends.cudnn.allow_tf32)
                self.assertTrue(torch.backends.cuda.matmul.allow_tf32)
                self.assertFalse(torch.backends.cudnn.deterministic)
                self.assertEqual(g0_res["loss_config"]["teacher_exclude_clean"], True)
                self.assertAlmostEqual(g0_res["loss_config"]["w_teacher_flow"], 0.02)
                self.assertAlmostEqual(g0_res["loss_config"]["teacher_grad_tau"], 0.01)
                self.assertAlmostEqual(g0_res["loss_config"]["w_clean_anchor"], 1.0)
        finally:
            torch.backends.cudnn.allow_tf32 = prev_c_tf32
            torch.backends.cuda.matmul.allow_tf32 = prev_m_tf32
            torch.backends.cudnn.deterministic = prev_c_det

        # 3) End-to-end CLI main(): raw_eval.use_ema==False, loss_config, loss_component_history/summary,
        #    grad_norms_step0, outside_crop_dclean, and fail-closed resume when loss flags change
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _mk_synthetic_repo(root, n_train=4)
            out_cli = root / "out_cli_g1"
            rc = tr3.main([
                "--mode", "g1_overfit",
                "--arm", "C",
                "--data-root", str(root),
                "--out-dir", str(out_cli),
                "--device", "cpu",
                "--dry-run-mock",
                "--crop-size", "32",
                "--effective-batch", "4",
                "--microbatch", "2",
                "--g1-steps", "2",
                "--save-every-steps", "1",
                "--teacher-exclude-clean",
                "--w-teacher-flow", "0.02",
                "--teacher-grad-tau", "0.01",
                "--w-clean-anchor", "1.0",
            ])
            self.assertEqual(rc, 0)
            g1_json = json.loads((out_cli / "g1_overfit_result.json").read_text(encoding="utf-8"))
            self.assertIs(g1_json["eval"]["use_ema"], True)
            self.assertIs(g1_json["raw_eval"]["use_ema"], False)
            self.assertIn("outside_crop_dclean", g1_json["eval"]["full_frame_diag"])
            self.assertIn("n_clean_outside_px", g1_json["eval"]["full_frame_diag"])
            self.assertGreater(g1_json["eval"]["full_frame_diag"]["n_clean_outside_px"], 0)
            self.assertTrue(math.isfinite(float(g1_json["eval"]["full_frame_diag"]["outside_crop_dclean"])))
            self.assertEqual(g1_json["loss_config"], {
                "teacher_exclude_clean": True,
                "w_teacher_flow": 0.02,
                "teacher_grad_tau": 0.01,
                "w_clean_anchor": 1.0,
            })
            # Check loss_component_summary & grad_norms_step0 in JSON and loss_component_history in last_state.pt
            comp_sum = g1_json["loss_component_summary"]
            self.assertEqual(comp_sum["n_steps"], 2)
            for k in (
                "loss_charb", "loss_lap", "loss_sobel", "loss_dists",
                "loss_clean_anchor", "loss_teacher_flow", "loss_vis_bce",
                "teacher_kept_ratio_ba", "teacher_kept_ratio_bc",
            ):
                self.assertIn(k, comp_sum["first_step"])
                self.assertIn(k, comp_sum["last_step"])
                self.assertIn(k, comp_sum["start_window_mean"])
                self.assertIn(k, comp_sum["end_window_mean"])
            for gk in (
                "loss_charb", "loss_lap", "loss_sobel", "loss_dists",
                "loss_clean_anchor", "loss_teacher_flow", "loss_vis_bce", "total_loss",
            ):
                self.assertIn(gk, g1_json["grad_norms_step0"])
                self.assertTrue(math.isfinite(float(g1_json["grad_norms_step0"][gk])))

            st_disk = torch.load(str(out_cli / "last_state.pt"), map_location="cpu", weights_only=True)
            self.assertEqual(len(st_disk["loss_component_history"]), 2)
            self.assertTrue(st_disk["signature"]["teacher_exclude_clean"])
            self.assertAlmostEqual(st_disk["signature"]["w_clean_anchor"], 1.0)
            self.assertAlmostEqual(st_disk["signature"]["w_teacher_flow"], 0.02)
            self.assertAlmostEqual(st_disk["signature"]["teacher_grad_tau"], 0.01)

            # Fail-closed resume when a loss knob changes
            with self.assertRaisesRegex(ValueError, "w_clean_anchor"):
                tr3.run_anime_v3_pipeline(
                    mode="g1_overfit",
                    arm="C",
                    data_root=root,
                    out_dir=out_cli,
                    device="cpu",
                    dry_run_mock=True,
                    crop_size=32,
                    effective_batch=4,
                    microbatch=2,
                    g1_steps=2,
                    resume=True,
                    enforce_exact_counts=False,
                    teacher_exclude_clean=True,
                    w_teacher_flow=0.02,
                    teacher_grad_tau=0.01,
                    w_clean_anchor=1.5,
                    g1_eval_fn=lambda _p: {"inside_crop_rec_all": 0.15, "inside_crop_dclean": 0.0, "full_frame_diag": {}},
                )

            # 4) Minor #720 (save order: ema_ep -> state_ep -> last_state), #722 (EMA alpha from ema_sd), #723 (--no-resume cleanup)
            out_g2 = root / "out_g2_minors"
            out_g2.mkdir(parents=True, exist_ok=True)
            # Pre-seed stale epoch snapshots to test #723 cleanup on resume=False
            stale_ema = out_g2 / "ema_ep099.pt"
            stale_st = out_g2 / "state_ep099.pt"
            stale_last = out_g2 / "last_state.pt"
            stale_ema.write_bytes(b"stale")
            stale_st.write_bytes(b"stale")
            stale_last.write_bytes(b"stale")

            save_order: List[str] = []
            from model import IFNet_AnimeV3 as _av3

            orig_save_ckpt = _av3.save_anime_v3_checkpoint
            orig_save_state = tr3._atomic_save_train_state

            def _spy_ckpt(m, path, **kw):
                save_order.append(Path(path).name)
                return orig_save_ckpt(m, path, **kw)

            def _spy_state(path, **kw):
                save_order.append(Path(path).name)
                return orig_save_state(path, **kw)

            with mock.patch.object(_av3, "save_anime_v3_checkpoint", side_effect=_spy_ckpt), \
                 mock.patch.object(tr3, "_atomic_save_train_state", side_effect=_spy_state):
                tr3.run_anime_v3_pipeline(
                    mode="g2_screen",
                    arm="C",
                    data_root=root,
                    out_dir=out_g2,
                    device="cpu",
                    dry_run_mock=True,
                    crop_size=64,
                    effective_batch=4,
                    microbatch=2,
                    g2_epochs=1,
                    resume=False,
                    save_every_steps=1,
                    enforce_exact_counts=False,
                    teacher_exclude_clean=True,
                    w_teacher_flow=0.02,
                    w_clean_anchor=1.0,
                    g2_eval_fn=lambda _p: {
                        "dev_unseen_summary": {"rec_all_mean": 0.12, "lpips_mean": 0.05, "dclean_mean": 0.0},
                        "vis_auc_dev": 0.80,
                        "ctrl_seen_summary": {"n_clips": 2},
                    },
                )
            # #723: stale files deleted
            self.assertFalse(stale_ema.exists())
            self.assertFalse(stale_st.exists())
            # #720: ema_ep001.pt and state_ep001.pt saved BEFORE last_state.pt
            self.assertIn("ema_ep001.pt", save_order)
            self.assertIn("state_ep001.pt", save_order)
            self.assertIn("last_state.pt", save_order)
            self.assertLess(save_order.index("ema_ep001.pt"), save_order.index("last_state.pt"))
            self.assertLess(save_order.index("state_ep001.pt"), save_order.index("last_state.pt"))
            # #722: EMA checkpoint metadata 'alpha' matches ema_state_dict['alpha_raw'] * 10.0
            ema_ep_ck = torch.load(str(out_g2 / "ema_ep001.pt"), map_location="cpu", weights_only=True)
            exp_ema_alpha = float(ema_ep_ck["ema_state_dict"]["alpha_raw"].item()) * 10.0
            self.assertAlmostEqual(float(ema_ep_ck["metadata"]["alpha"]), exp_ema_alpha, places=6)
            self.assertEqual(ema_ep_ck["metadata"]["loss_config"]["w_clean_anchor"], 1.0)
            self.assertEqual(ema_ep_ck["metadata"]["loss_config"]["teacher_exclude_clean"], True)

    def test_11_rev8_m4_fullframe_mode_cache_aug_microbatch_and_g0(self):
        import math
        import torch

        # 1) CLI defaults: 'patch' -> margin 128, 'fullframe' -> explicit margin 192 & fail-closed validation
        parser = tr3.build_arg_parser()
        a_def = parser.parse_args(["--out-dir", "tmp_out"])
        self.assertEqual(a_def.context_mode, "patch")
        self.assertIsNone(a_def.context_margin)
        self.assertEqual(tr3.validate_context_config(a_def.context_mode, a_def.context_margin), ("patch", 128))
        self.assertEqual(tr3.validate_context_config("fullframe", None), ("fullframe", 192))
        a_ff = parser.parse_args(["--out-dir", "tmp_out", "--context-mode", "fullframe", "--context-margin", "64"])
        self.assertEqual(a_ff.context_mode, "fullframe")
        self.assertEqual(a_ff.context_margin, 64)
        self.assertEqual(tr3.validate_context_config(a_ff.context_mode, a_ff.context_margin), ("fullframe", 64))
        with self.assertRaises(ValueError):
            tr3.validate_context_config("invalid_mode", 128)
        with self.assertRaises(ValueError):
            tr3.validate_context_config("fullframe", -1)
        with self.assertRaises(ValueError):
            tr3.validate_context_config("fullframe", True)

        # 2) Augmentation invariance: augment-then-crop == crop-then-augment on inner box across all 8 combos
        rng = np.random.default_rng(123)
        h_f, w_f = 180, 240
        x0, y0, ch, cw = 53, 37, 64, 64  # intentionally non-multiple-of-16
        img0_full = rng.uniform(0.0, 1.0, size=(3, h_f, w_f)).astype(np.float32)
        img1_full = rng.uniform(0.0, 1.0, size=(3, h_f, w_f)).astype(np.float32)
        gt_full = rng.uniform(0.0, 1.0, size=(3, h_f, w_f)).astype(np.float32)
        base_crop = rng.uniform(0.0, 1.0, size=(3, ch, cw)).astype(np.float32)
        cm_crop = (rng.uniform(0.0, 1.0, size=(1, ch // 2, cw // 2)) > 0.5).astype(np.float32)
        tf0 = rng.normal(0.0, 2.0, size=(2, ch // 2, cw // 2)).astype(np.float32)
        tf1 = rng.normal(0.0, 2.0, size=(2, ch // 2, cw // 2)).astype(np.float32)
        vba = (rng.uniform(0.0, 1.0, size=(1, ch // 2, cw // 2)) > 0.4).astype(np.float32)
        vbc = (rng.uniform(0.0, 1.0, size=(1, ch // 2, cw // 2)) > 0.4).astype(np.float32)
        vt = (rng.uniform(0.0, 1.0, size=(2, ch // 2, cw // 2)) > 0.5).astype(np.float32)
        vv = (rng.uniform(0.0, 1.0, size=(2, ch // 2, cw // 2)) > 0.3).astype(np.float32)

        raw_inner = {
            "base_s10": base_crop,
            "clean_mask": cm_crop,
            "teacher_flow_t0": tf0,
            "teacher_flow_t1": tf1,
            "valid_ba": vba,
            "valid_bc": vbc,
            "vis_target": vt,
            "vis_valid": vv,
        }
        from scripts.anime_v3.losses_v3 import apply_anime_v3_augmentation

        for hf in (False, True):
            for vf in (False, True):
                for tr_rev in (False, True):
                    f0_aug, f1_aug, gt_aug_crop, (nx0, ny0, nch, ncw), inner_aug = tr3.apply_fullframe_crop_augmentation(
                        img0_full,
                        img1_full,
                        gt_full,
                        inner_box=(x0, y0, ch, cw),
                        inner_targets=raw_inner,
                        hflip=hf,
                        vflip=vf,
                        time_reverse=tr_rev,
                    )
                    self.assertEqual((nch, ncw), (ch, cw))
                    ref_crop = apply_anime_v3_augmentation(
                        {
                            "img0": img0_full[:, y0 : y0 + ch, x0 : x0 + cw],
                            "img1": img1_full[:, y0 : y0 + ch, x0 : x0 + cw],
                            "gt": gt_full[:, y0 : y0 + ch, x0 : x0 + cw],
                            **raw_inner,
                        },
                        hflip=hf,
                        vflip=vf,
                        time_reverse=tr_rev,
                    )
                    np.testing.assert_array_equal(f0_aug[:, ny0 : ny0 + ch, nx0 : nx0 + cw], ref_crop["img0"])
                    np.testing.assert_array_equal(f1_aug[:, ny0 : ny0 + ch, nx0 : nx0 + cw], ref_crop["img1"])
                    np.testing.assert_array_equal(gt_aug_crop, ref_crop["gt"])
                    for k in raw_inner:
                        np.testing.assert_array_equal(inner_aug[k], ref_crop[k])

        # 3) G0 probe in context_mode='fullframe' (TF32-off parity, live grads ONLY on block2..4+vis, 0 on encode/block0/1, mb=1, sec_per_step)
        with tempfile.TemporaryDirectory() as td_g0:
            g0_ff = tr3.run_g0_probe(
                data_root=Path(td_g0),
                out_dir=Path(td_g0) / "g0_ff",
                device="cpu",
                dry_run_mock=True,
                context_mode="fullframe",
                context_margin=128,
                teacher_exclude_clean=True,
                w_teacher_flow=0.01,
                w_clean_anchor=1.0,
            )
            self.assertTrue(g0_ff["passed"])
            self.assertTrue(g0_ff["parity_passed"])
            self.assertTrue(g0_ff["grads_ok"])
            self.assertTrue(g0_ff["frozen_early_blocks_zero_grad"])
            self.assertGreater(g0_ff["vis_grad_norm"], 0.0)
            self.assertGreater(g0_ff["bb_trainable_grad_norm"], 0.0)
            self.assertEqual(g0_ff["context_mode"], "fullframe")
            self.assertEqual(g0_ff["context_margin"], 128)
            self.assertEqual(g0_ff["selected_microbatch"], 1)
            self.assertTrue(math.isfinite(float(g0_ff["sec_per_step"])))
            self.assertTrue(math.isfinite(float(g0_ff["fullframe_crop_parity_mean_abs"])))

        # 4) Fullframe dry-run training, frozen cache SHA/immutability, RAM cache threshold (<=64 vs >64),
        #    cross-mode/cross-margin resume rejection, and microbatch parity (mb=1 vs mb=2)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _mk_synthetic_repo(root, n_train=4)

            # Build real lossless PNG eval_frames_dir for the 4 synthetic train triplets (144x160 > 64 crop)
            import cv2
            from scripts.anime_v3 import splits_and_teacher as st

            split_s = st.build_and_audit_wf30_splits(
                data_root=root, enforce_exact_counts=False, check_frame_hashes=False, require_eval_manifests=False
            )
            tr_rows = split_s["train_rows"]
            ef_dir = root / "eval_frames_png"
            ef_dir.mkdir(parents=True, exist_ok=True)
            triplets_map = {}
            for i, r in enumerate(tr_rows):
                tid = r["triplet_id"]
                rng_i = np.random.default_rng(500 + i)
                ent = {"hw": [144, 160]}
                for lt in ("A", "B", "C"):
                    im = rng_i.integers(0, 256, size=(144, 160, 3), dtype=np.uint8)
                    fn = f"{tid}_{lt}.png"
                    cv2.imwrite(str(ef_dir / fn), im)
                    ent[f"rel_{lt}"] = fn
                    ent[f"sha256_{lt}"] = st._sha256_file(ef_dir / fn)
                triplets_map[tid] = ent
            (ef_dir / "eval_frames_manifest.json").write_text(
                json.dumps({"schema_version": "wf30_eval_frames_png_v1", "triplets": triplets_map}),
                encoding="utf-8",
            )

            stub_g1 = lambda _p: {"inside_crop_rec_all": 0.15, "inside_crop_dclean": 0.0, "full_frame_diag": {}}

            # Run mb=1 vs mb=2 in fullframe mode (effective_batch=4) -> verify microbatch parity!
            out_mb1 = root / "out_ff_mb1"
            res_mb1 = tr3.run_anime_v3_pipeline(
                mode="g1_overfit",
                arm="C",
                data_root=root,
                eval_frames_dir=ef_dir,
                out_dir=out_mb1,
                device="cpu",
                dry_run_mock=True,
                crop_size=64,
                effective_batch=4,
                microbatch=1,
                g1_steps=2,
                save_every_steps=1,
                enforce_exact_counts=False,
                teacher_exclude_clean=True,
                w_teacher_flow=0.01,
                w_clean_anchor=1.0,
                context_mode="fullframe",
                context_margin=64,
                g1_eval_fn=stub_g1,
            )
            self.assertEqual(res_mb1["context_mode"], "fullframe")
            self.assertEqual(res_mb1["context_margin"], 64)
            self.assertTrue(math.isfinite(float(res_mb1["sec_per_step"])))

            # Cache SHA & immutability check across steps
            cache_dir = out_mb1 / "fullframe_base_cache"
            cache_man_p = cache_dir / "fullframe_base_cache_manifest.json"
            self.assertTrue(cache_man_p.is_file())
            cache_man = json.loads(cache_man_p.read_text(encoding="utf-8"))
            self.assertEqual(cache_man["schema_version"], tr3.FULLFRAME_BASE_CACHE_SCHEMA_VERSION)
            self.assertEqual(cache_man["n_entries"], len(tr_rows))
            sha_before = {tid: ent["sha256"] for tid, ent in cache_man["entries"].items()}

            out_mb2 = root / "out_ff_mb2"
            res_mb2 = tr3.run_anime_v3_pipeline(
                mode="g1_overfit",
                arm="C",
                data_root=root,
                eval_frames_dir=ef_dir,
                out_dir=out_mb2,
                device="cpu",
                dry_run_mock=True,
                crop_size=64,
                effective_batch=4,
                microbatch=2,
                g1_steps=2,
                save_every_steps=1,
                enforce_exact_counts=False,
                teacher_exclude_clean=True,
                w_teacher_flow=0.01,
                w_clean_anchor=1.0,
                context_mode="fullframe",
                context_margin=64,
                g1_eval_fn=stub_g1,
            )
            # Microbatch parity: mb=1 vs mb=2 must yield matching losses and EMA weights
            st1 = torch.load(str(out_mb1 / "last_state.pt"), map_location="cpu", weights_only=True)
            st2 = torch.load(str(out_mb2 / "last_state.pt"), map_location="cpu", weights_only=True)
            self.assertEqual(len(st1["loss_history"]), len(st2["loss_history"]))
            for l1, l2 in zip(st1["loss_history"], st2["loss_history"]):
                self.assertAlmostEqual(l1, l2, delta=1e-4)
            max_w_diff = max(
                float((st1["ema_state_dict"][k].float() - st2["ema_state_dict"][k].float()).abs().max().item())
                for k in st1["ema_state_dict"]
                if st1["ema_state_dict"][k].is_floating_point()
            )
            self.assertLessEqual(max_w_diff, 1e-4)

            # Verify cache SHAs unchanged on disk after training + verify tamper fails closed
            tr3.verify_fullframe_base_cache_manifest(
                cache_dir,
                tr_rows,
                expected_backbone_sha256=cache_man["backbone_sha256"],
                crop_size=64,
                dry_run_mock=True,
            )
            sha_after = {
                tid: st._sha256_file(cache_dir / ent["rel_path"]) for tid, ent in cache_man["entries"].items()
            }
            self.assertEqual(sha_before, sha_after)

            # Fail-closed cross-mode resume ('fullframe' -> 'patch') and cross-margin resume (64 -> 128)
            with self.assertRaisesRegex(ValueError, "context_mode"):
                tr3.run_anime_v3_pipeline(
                    mode="g1_overfit",
                    arm="C",
                    data_root=root,
                    eval_frames_dir=ef_dir,
                    out_dir=out_mb1,
                    device="cpu",
                    dry_run_mock=True,
                    crop_size=64,
                    effective_batch=4,
                    microbatch=1,
                    g1_steps=2,
                    resume=True,
                    enforce_exact_counts=False,
                    teacher_exclude_clean=True,
                    w_teacher_flow=0.01,
                    w_clean_anchor=1.0,
                    context_mode="patch",
                    context_margin=64,
                    g1_eval_fn=stub_g1,
                )
            with self.assertRaisesRegex(ValueError, "context_margin"):
                tr3.run_anime_v3_pipeline(
                    mode="g1_overfit",
                    arm="C",
                    data_root=root,
                    eval_frames_dir=ef_dir,
                    out_dir=out_mb1,
                    device="cpu",
                    dry_run_mock=True,
                    crop_size=64,
                    effective_batch=4,
                    microbatch=1,
                    g1_steps=2,
                    resume=True,
                    enforce_exact_counts=False,
                    teacher_exclude_clean=True,
                    w_teacher_flow=0.01,
                    w_clean_anchor=1.0,
                    context_mode="fullframe",
                    context_margin=128,
                    g1_eval_fn=stub_g1,
                )

            # Tamper 1 byte of cached npz -> fail-closed SHA mismatch
            first_ent = next(iter(cache_man["entries"].values()))
            tampered_p = cache_dir / first_ent["rel_path"]
            tampered_p.write_bytes(tampered_p.read_bytes() + b"\x00")
            with self.assertRaisesRegex(ValueError, "SHA-256 fullframe_base_cache mismatch"):
                tr3.verify_fullframe_base_cache_manifest(
                    cache_dir,
                    tr_rows,
                    expected_backbone_sha256=cache_man["backbone_sha256"],
                    crop_size=64,
                    dry_run_mock=True,
                )

            # RAM uint8 cache bounded strictly to len(rows) <= 64
            ds_small = tr3.AnimeV3FullframeCropDataset(
                tr_rows,
                eval_frames_dir=ef_dir,
                base_cache_dir=out_mb2 / "fullframe_base_cache",
                base_cache_manifest=json.loads((out_mb2 / "fullframe_base_cache" / "fullframe_base_cache_manifest.json").read_text(encoding="utf-8")),
                teacher_manifest=None,
                teacher_shards_root=None,
                crop_size=64,
                augment=True,
                seed=42,
                dry_run_mock=True,
            )
            self.assertTrue(ds_small._use_ram_cache)
            _ = ds_small[0]
            self.assertIn(0, ds_small._ram_frames_u8)
            self.assertEqual(ds_small._ram_frames_u8[0][0].dtype, np.uint8)

            ds_large = tr3.AnimeV3FullframeCropDataset(
                list(tr_rows) * 17,  # 68 rows > 64
                eval_frames_dir=ef_dir,
                base_cache_dir=out_mb2 / "fullframe_base_cache",
                base_cache_manifest=json.loads((out_mb2 / "fullframe_base_cache" / "fullframe_base_cache_manifest.json").read_text(encoding="utf-8")),
                teacher_manifest=None,
                teacher_shards_root=None,
                crop_size=64,
                augment=False,
                seed=42,
                dry_run_mock=True,
            )
            self.assertFalse(ds_large._use_ram_cache)
            _ = ds_large[0]
            self.assertEqual(len(ds_large._ram_frames_u8), 0)

    def test_12_wf31_r2_paket_b_augment_loader_cache_orig_hw_workers_y0_504_and_g0(self):
        import hashlib
        import inspect
        import math
        import cv2
        import torch
        from torch.utils.data import DataLoader
        from model.IFNet_AnimeV3 import build_ifnet_anime_v3, compute_fullframe_crop_window
        from scripts.anime_v3 import train_fullframe as tf

        # 1) Augment policy: ONLY g2_screen + fullframe uses augment=False; train_full & patch untouched
        self.assertFalse(tr3.resolve_mode_augment_policy("g2_screen", "fullframe"))
        self.assertTrue(tr3.resolve_mode_augment_policy("g2_screen", "patch"))
        self.assertTrue(tr3.resolve_mode_augment_policy("train_full", "fullframe"))
        self.assertTrue(tr3.resolve_mode_augment_policy("train_full", "patch"))
        self.assertFalse(tr3.resolve_mode_augment_policy("g1_overfit", "patch"))
        self.assertFalse(tr3.resolve_mode_augment_policy("g1_overfit", "fullframe"))

        # Verify actual `augment` argument passed to _run_training_loop across all 4 (mode, context_mode) combos
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _mk_synthetic_repo(root, n_train=4)
            observed_aug: Dict[str, Any] = {}
            orig_loop = tr3._run_training_loop
            stub_g2 = lambda _p: {
                "recovery_all_damaged": 0.06,
                "recovery_ci95": {"mean": 0.06, "ci95_lo": 0.02, "ci95_hi": 0.10, "n_clips": 2, "valid": True},
                "net_flow_miss_recovery": 0.04,
                "delta_lpips_clean": 0.0002,
                "delta_line_f1_1px": 0.001,
                "delta_line_f1_1px_ci95": {"mean": 0.001, "ci95_lo": -0.002, "ci95_hi": 0.004, "n_clips": 2, "valid": True},
                "delta_psnr_db": 0.05,
                "vis_auc_dev": 0.80,
                "ctrl_seen_summary": {"n_clips": 2},
            }

            def _spy_loop(**kw):
                observed_aug[f"{kw['mode']}:{kw['context_mode']}"] = (kw["augment"], kw["context_margin"])
                return orig_loop(**kw)

            with mock.patch.object(tr3, "_run_training_loop", side_effect=_spy_loop):
                for m_name in ("g2_screen", "train_full"):
                    for cm_name in ("patch", "fullframe"):
                        out_c = root / f"out_{m_name}_{cm_name}"
                        res_c = tr3.run_anime_v3_pipeline(
                            mode=m_name,
                            arm="C",
                            data_root=root,
                            out_dir=out_c,
                            device="cpu",
                            dry_run_mock=True,
                            crop_size=64,
                            effective_batch=4,
                            microbatch=2,
                            g2_epochs=1,
                            full_epochs=1,
                            save_every_steps=1,
                            enforce_exact_counts=False,
                            context_mode=cm_name,
                            g2_eval_fn=stub_g2,
                        )
                        exp_aug = not (m_name == "g2_screen" and cm_name == "fullframe")
                        exp_margin = 192 if cm_name == "fullframe" else 128
                        self.assertEqual(res_c["augment"], exp_aug, (m_name, cm_name))
                        self.assertEqual(res_c["context_margin"], exp_margin, (m_name, cm_name))
            self.assertEqual(
                observed_aug,
                {
                    "g2_screen:patch": (True, 128),
                    "g2_screen:fullframe": (False, 192),
                    "train_full:patch": (True, 128),
                    "train_full:fullframe": (True, 192),
                },
            )

            # Check augment bound to checkpoint metadata, result JSON, signature, and legacy G2 resume fails closed
            out_g2_ff = root / "out_g2_screen_fullframe"
            res_json = json.loads((out_g2_ff / "g2_screen_result.json").read_text(encoding="utf-8"))
            self.assertIs(res_json["augment"], False)
            self.assertEqual(res_json["context_margin"], 192)
            ema_ep1 = torch.load(str(out_g2_ff / "ema_ep001.pt"), map_location="cpu", weights_only=True)
            self.assertIs(ema_ep1["metadata"]["augment"], False)
            self.assertIs(ema_ep1["metadata"]["recipe_config"]["augment"], False)
            self.assertIs(ema_ep1["metadata"]["signature"]["augment"], False)
            st_raw = torch.load(str(out_g2_ff / "last_state.pt"), map_location="cpu", weights_only=True)
            self.assertIs(st_raw["signature"]["augment"], False)
            # Legacy G2 checkpoint missing 'augment' key in signature MUST fail closed
            legacy_st_path = root / "legacy_state.pt"
            legacy_payload = dict(st_raw)
            legacy_sig = dict(st_raw["signature"])
            legacy_sig.pop("augment")
            legacy_payload["signature"] = legacy_sig
            torch.save(legacy_payload, str(legacy_st_path))
            with self.assertRaisesRegex(ValueError, "augment"):
                tr3._load_and_validate_train_state(legacy_st_path, expected_signature=st_raw["signature"])
            # Mismatched augment (True vs False) MUST fail closed
            with self.assertRaisesRegex(ValueError, "augment"):
                tr3._load_and_validate_train_state(
                    out_g2_ff / "last_state.pt",
                    expected_signature=dict(st_raw["signature"], augment=True),
                )

        # 2) Paket A --train-fullframe-dir integration, G2 mandatory manifest, G1 compatibility, untransformed data,
        #    corrupt cache (SHA + content + schema + inner_box + source_manifest_sha), --no-resume rebuild without
        #    deleting unrelated artifacts, post-startup 1-byte PNG tamper, and Windows spawn DataLoader(num_workers=2)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            h_syn, w_syn, cs_syn = 144, 160, 64
            n_tr = 4
            fields = [
                "triplet_id", "clip_id", "Series_Group_ID", "original_path", "step",
                "idx_A", "idx_B", "idx_C", "x0", "y0", "crop_size", "rel_A", "rel_B", "rel_C", "dev_split",
            ]
            patch_root = root / st.DEFAULT_PATCH_ROOT_REL
            frames_by_clip: Dict[str, Dict[int, np.ndarray]] = {}
            tr_rows_syn: List[Dict[str, Any]] = []
            for i in range(n_tr):
                cid = f"C_FF_{i}"
                tid = f"{cid}_S2_F2_4_6"
                ser = "DEMON_SLAYER" if i % 2 == 0 else "JUJUTSU_KAISEN"
                x0, y0 = 24 + i * 8, 20 + i * 6
                rng_c = np.random.default_rng(700 + i)
                # Build textured distinct frames for indices 2..7 so Paket A spatial/temporal QA passes cleanly
                clip_f: Dict[int, np.ndarray] = {}
                yy, xx = np.meshgrid(np.arange(h_syn), np.arange(w_syn), indexing="ij")
                for fidx in (2, 3, 4, 5, 6):
                    img = np.stack([
                        ((xx * 3 + fidx * 29 + i * 17) % 256),
                        ((yy * 5 + fidx * 41 + i * 13) % 256),
                        (((xx + yy) * 2 + fidx * 53 + i * 7) % 256),
                    ], axis=-1).astype(np.uint8)
                    noise = rng_c.integers(0, 30, size=(h_syn, w_syn, 3), dtype=np.uint8)
                    clip_f[fidx] = np.clip(img.astype(np.int32) + noise.astype(np.int32), 0, 255).astype(np.uint8)
                frames_by_clip[cid] = clip_f
                rel_map: Dict[str, str] = {}
                for lt, fidx in (("A", 2), ("B", 4), ("C", 6)):
                    rel_p = f"train/{ser}/{cid}/{lt}.webp"
                    rel_map[lt] = rel_p
                    fp = patch_root / rel_p
                    fp.parent.mkdir(parents=True, exist_ok=True)
                    crop_rgb = clip_f[fidx][y0 : y0 + cs_syn, x0 : x0 + cs_syn]
                    cv2.imwrite(str(fp), cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_WEBP_QUALITY, 101])
                tr_rows_syn.append({
                    "triplet_id": tid,
                    "clip_id": cid,
                    "Series_Group_ID": ser,
                    "original_path": f"02_CLIPS_APPROVED/{ser}/{cid}.mp4",
                    "step": 2,
                    "idx_A": 2,
                    "idx_B": 4,
                    "idx_C": 6,
                    "x0": x0,
                    "y0": y0,
                    "crop_size": cs_syn,
                    "rel_A": rel_map["A"],
                    "rel_B": rel_map["B"],
                    "rel_C": rel_map["C"],
                    "dev_split": "",
                })
            # Extract via Paket A into --train-fullframe-dir
            tff_dir = root / "train_fullframe_png"

            def _syn_decode_clip(clip_path: Path, idxs):
                cid_stem = Path(clip_path).stem
                return {int(k): frames_by_clip[cid_stem][int(k)] for k in idxs if int(k) in frames_by_clip[cid_stem]}

            ext_res = tf.extract_train_fullframe_pngs(
                tr_rows_syn,
                tff_dir,
                data_root=root,
                patch_root=patch_root,
                expected_hw=(h_syn, w_syn),
                enforce_exact_counts=False,
                decode_clip_frames_fn=_syn_decode_clip,
            )
            self.assertTrue(ext_res["audit"]["passed"])
            # Also build a dummy eval_frames_dir to test G2 fail-closed without --train-fullframe-dir & G1 compatibility
            ef_dir = root / "eval_frames_png"
            ef_dir.mkdir(parents=True, exist_ok=True)
            ef_trips = {}
            for r in tr_rows_syn:
                tid = r["triplet_id"]
                t_ent = ext_res["manifest"]["triplets"][tid]
                ef_ent = {"hw": [h_syn, w_syn]}
                for lt in ("A", "B", "C"):
                    shutil.copy2(tff_dir / t_ent[f"rel_{lt}"], ef_dir / t_ent[f"rel_{lt}"])
                    ef_ent[f"rel_{lt}"] = t_ent[f"rel_{lt}"]
                    ef_ent[f"sha256_{lt}"] = t_ent[f"sha256_{lt}"]
                ef_trips[tid] = ef_ent
            (ef_dir / "eval_frames_manifest.json").write_text(
                json.dumps({"schema_version": "wf30_eval_frames_png_v1", "triplets": ef_trips}),
                encoding="utf-8",
            )

            # G2 non-mock WITHOUT --train-fullframe-dir MUST fail closed even when --eval-frames-dir is supplied!
            with self.assertRaisesRegex(ValueError, "--train-fullframe-dir"):
                tr3._load_fullframe_source_png_cache(
                    tr_rows_syn,
                    mode="g2_screen",
                    train_fullframe_dir=None,
                    eval_frames_dir=ef_dir,
                    dry_run_mock=False,
                    enforce_exact_counts=False,
                )
            # G1 and train_full non-mock WITH --eval-frames-dir (without --train-fullframe-dir) MUST stay compatible per R2!
            for compat_mode in ("g1_overfit", "train_full"):
                compat_ef_cache = tr3._load_fullframe_source_png_cache(
                    tr_rows_syn,
                    mode=compat_mode,
                    train_fullframe_dir=None,
                    eval_frames_dir=ef_dir,
                    dry_run_mock=False,
                    enforce_exact_counts=False,
                )
                self.assertIsNotNone(compat_ef_cache, compat_mode)
                self.assertEqual(compat_ef_cache["schema_version"], "wf30_eval_frames_png_v1", compat_mode)
            # train_full WITH --train-fullframe-dir also works cleanly via Paket A TrainFullframeLoader
            tf_tff_cache = tr3._load_fullframe_source_png_cache(
                tr_rows_syn,
                mode="train_full",
                train_fullframe_dir=tff_dir,
                eval_frames_dir=None,
                dry_run_mock=True,
                enforce_exact_counts=False,
            )
            self.assertIsNotNone(tf_tff_cache)
            self.assertIsInstance(tf_tff_cache["loader"], tf.TrainFullframeLoader)

            # Load Paket A TrainFullframeLoader via _load_fullframe_source_png_cache
            tff_cache = tr3._load_fullframe_source_png_cache(
                tr_rows_syn,
                mode="g2_screen",
                train_fullframe_dir=tff_dir,
                eval_frames_dir=None,
                dry_run_mock=True,
                enforce_exact_counts=False,
            )
            self.assertIsNotNone(tff_cache)
            self.assertIsInstance(tff_cache["loader"], tf.TrainFullframeLoader)

            # Build base cache & verify untransformed data with augment=False
            cache_dir = root / "run_ff" / "fullframe_base_cache"
            base_man = tr3.build_or_verify_fullframe_base_cache(
                tr_rows_syn,
                cache_dir=cache_dir,
                train_fullframe_dir=tff_dir,
                source_png_cache=tff_cache,
                mode="g2_screen",
                enforce_exact_counts=False,
                backbone_ckpt=None,
                crop_size=cs_syn,
                device="cpu",
                dry_run_mock=True,
                seed=42,
            )
            self.assertEqual(base_man["schema_version"], tr3.FULLFRAME_BASE_CACHE_SCHEMA_VERSION)
            self.assertEqual(base_man["source_manifest_sha256"], tff_cache["manifest_sha256"])

            ds_noaug = tr3.AnimeV3FullframeCropDataset(
                tr_rows_syn,
                source_png_cache=tff_cache,
                base_cache_dir=cache_dir,
                base_cache_manifest=base_man,
                teacher_manifest=None,
                teacher_shards_root=None,
                crop_size=cs_syn,
                augment=False,
                seed=42,
                dry_run_mock=True,
                mode="g2_screen",
            )
            item0 = ds_noaug[0]
            cid0 = tr_rows_syn[0]["clip_id"]
            x0_0, y0_0 = int(tr_rows_syn[0]["x0"]), int(tr_rows_syn[0]["y0"])
            exp_img0 = (frames_by_clip[cid0][2].astype(np.float32) / 255.0).transpose(2, 0, 1)
            exp_img1 = (frames_by_clip[cid0][6].astype(np.float32) / 255.0).transpose(2, 0, 1)
            exp_gt = (frames_by_clip[cid0][4][y0_0 : y0_0 + cs_syn, x0_0 : x0_0 + cs_syn].astype(np.float32) / 255.0).transpose(2, 0, 1)
            np.testing.assert_allclose(item0["img0"].numpy(), exp_img0, atol=1e-6)
            np.testing.assert_allclose(item0["img1"].numpy(), exp_img1, atol=1e-6)
            np.testing.assert_allclose(item0["gt"].numpy(), exp_gt, atol=1e-6)
            self.assertEqual(item0["inner_box"].tolist(), [x0_0, y0_0, cs_syn, cs_syn])

            # Windows spawn DataLoader(num_workers=2) on large (>64 rows) AnimeV3FullframeCropDataset backed by Paket A loader!
            large_rows = [dict(tr_rows_syn[i % n_tr]) for i in range(68)]
            ds_large = tr3.AnimeV3FullframeCropDataset(
                large_rows,
                source_png_cache=tff_cache,
                base_cache_dir=cache_dir,
                base_cache_manifest=base_man,
                teacher_manifest=None,
                teacher_shards_root=None,
                crop_size=cs_syn,
                augment=False,
                seed=42,
                dry_run_mock=True,
                mode="g2_screen",
            )
            self.assertFalse(ds_large._use_ram_cache)
            self.assertEqual(
                tr3._resolve_effective_num_workers(2, dry_run_mock=False, context_mode="fullframe", use_ram_cache=True),
                0,
            )
            self.assertEqual(
                tr3._resolve_effective_num_workers(2, dry_run_mock=False, context_mode="fullframe", use_ram_cache=False),
                2,
            )
            self.assertEqual(
                tr3._resolve_effective_num_workers(2, dry_run_mock=False, context_mode="patch", use_ram_cache=False),
                2,
            )
            dl_spawn = DataLoader(ds_large, batch_size=2, shuffle=False, num_workers=2)
            spawn_batches = []
            for b_idx, batch_s in enumerate(dl_spawn):
                spawn_batches.append(batch_s)
                if b_idx >= 3:
                    break
            self.assertEqual(len(spawn_batches), 4)
            self.assertEqual(tuple(spawn_batches[0]["img0"].shape), (2, 3, h_syn, w_syn))
            self.assertEqual(tuple(spawn_batches[0]["gt"].shape), (2, 3, cs_syn, cs_syn))
            np.testing.assert_allclose(spawn_batches[0]["img0"][0].numpy(), exp_img0, atol=1e-6)

            # Corrupt cache tests:
            # (a) bad clean_mask_u8 value (2) even with recomputed valid SHA -> fail closed!
            man_p = cache_dir / "fullframe_base_cache_manifest.json"
            orig_man_bytes = man_p.read_bytes()
            tid0 = tr_rows_syn[0]["triplet_id"]
            npz0_p = cache_dir / base_man["entries"][tid0]["rel_path"]
            orig_npz_bytes = npz0_p.read_bytes()
            with np.load(str(npz0_p), allow_pickle=False) as z:
                b_arr = z["base_s10_u8"].copy()
                cm_bad = z["clean_mask_u8"].copy()
                ib_arr = z["inner_box"].copy()
            cm_bad[0, 0, 0] = 2  # invalid mask value outside {0, 1}
            tr3._atomic_save_npz_lossless(npz0_p, base_s10_u8=b_arr, clean_mask_u8=cm_bad, inner_box=ib_arr)
            mod_man = json.loads(orig_man_bytes.decode("utf-8"))
            mod_man["entries"][tid0]["sha256"] = hashlib.sha256(npz0_p.read_bytes()).hexdigest()
            man_p.write_text(json.dumps(mod_man), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "clean_mask_u8"):
                tr3.verify_fullframe_base_cache_manifest(
                    cache_dir,
                    tr_rows_syn,
                    expected_backbone_sha256=base_man["backbone_sha256"],
                    crop_size=cs_syn,
                    dry_run_mock=True,
                    source_png_cache=tff_cache,
                )
            # Restore valid npz + manifest
            npz0_p.write_bytes(orig_npz_bytes)
            man_p.write_bytes(orig_man_bytes)
            # (b) row coordinate change (inner_box mismatch) -> fail closed!
            shifted_rows = [dict(r) for r in tr_rows_syn]
            shifted_rows[0]["x0"] = int(shifted_rows[0]["x0"]) + 2
            with self.assertRaisesRegex(ValueError, "inner_box"):
                tr3.verify_fullframe_base_cache_manifest(
                    cache_dir,
                    shifted_rows,
                    expected_backbone_sha256=base_man["backbone_sha256"],
                    crop_size=cs_syn,
                    dry_run_mock=True,
                    source_png_cache=tff_cache,
                )
            # (c) wrong source_manifest_sha256 -> fail closed!
            with self.assertRaisesRegex(ValueError, "source_manifest_sha256"):
                tr3.verify_fullframe_base_cache_manifest(
                    cache_dir,
                    tr_rows_syn,
                    expected_backbone_sha256=base_man["backbone_sha256"],
                    crop_size=cs_syn,
                    dry_run_mock=True,
                    expected_source_manifest_sha256="0" * 64,
                )

            # (d) --no-resume rebuilds corrupt fullframe_base_cache cleanly: deletes ONLY trainer-owned cache/snapshot
            #     artifacts (never blanket *.npz / .*.tmp), preserving foreign files in out_dir AND fullframe_base_cache!
            out_nr = root / "out_no_resume_ff"
            out_nr.mkdir(parents=True, exist_ok=True)
            keep_file = out_nr / "unrelated_note.txt"
            keep_sub = out_nr / "other_artifacts" / "keep.json"
            keep_foreign_pt = out_nr / "state_ep_foreign.pt"
            keep_outside_npz = out_nr / "outside_keep.npz"
            keep_sub.parent.mkdir(parents=True, exist_ok=True)
            keep_file.write_text("do_not_delete", encoding="utf-8")
            keep_sub.write_text('{"keep": true}', encoding="utf-8")
            keep_foreign_pt.write_bytes(b"foreign_pt")
            keep_outside_npz.write_bytes(b"outside_npz")
            (out_nr / "state_ep099.pt").write_bytes(b"stale")
            (out_nr / "ema_ep099.pt").write_bytes(b"stale")
            corrupt_cdir = out_nr / "fullframe_base_cache"
            corrupt_cdir.mkdir(parents=True, exist_ok=True)
            # Trainer-owned artifacts to be cleaned: manifest-referenced deterministic npz + deterministic row stem temp npz
            old_owned_rel = f"{tr3._safe_cache_stem('OLD_T0')}.npz"
            owned_stale_npz = corrupt_cdir / old_owned_rel
            owned_stale_npz.write_bytes(b"stale_owned")
            stem0 = tr3._safe_cache_stem(tid0)
            owned_partial_tmp = corrupt_cdir / f".{stem0}.partial.npz"
            owned_partial_tmp.write_bytes(b"stale_tmp")
            # Foreign files INSIDE fullframe_base_cache that MUST survive --no-resume untouched,
            # EVEN WHEN a corrupt/poisoned manifest explicitly points rel_path at them!
            foreign_cache_npz = corrupt_cdir / "foreign_custom.npz"
            foreign_cache_tmp = corrupt_cdir / ".foreign_other.tmp"
            foreign_cache_txt = corrupt_cdir / "foreign_readme.txt"
            foreign_cache_npz.write_bytes(b"foreign_npz_payload")
            foreign_cache_tmp.write_bytes(b"foreign_tmp_payload")
            foreign_cache_txt.write_text("keep_inside_cache_dir", encoding="utf-8")
            (corrupt_cdir / "fullframe_base_cache_manifest.json").write_text(
                json.dumps({
                    "schema_version": "wf30_fullframe_base_cache_v1",
                    "entries": {
                        "OLD_T0": {"rel_path": old_owned_rel},
                        "POISON_TXT": {"rel_path": "foreign_readme.txt"},
                        "POISON_NPZ": {"rel_path": "foreign_custom.npz"},
                        "POISON_TMP": {"rel_path": ".foreign_other.tmp"},
                        "ESCAPED": {"rel_path": "../outside_keep.npz"},
                    },
                }),
                encoding="utf-8",
            )
            _mk_synthetic_repo(root, n_train=4)
            # Replace synthetic train CSV with our tr_rows_syn so coordinates & tids match tff_dir
            _write_csv(root / st.DEFAULT_TRAIN_V3_MANIFEST_REL, tr_rows_syn, fields)
            meta_syn = [{"clip_id": r["clip_id"], "Series_ID": "DS_S1" if r["Series_Group_ID"] == "DEMON_SLAYER" else "JJK_S1", "Episode_ID": "EP01"} for r in tr_rows_syn]
            meta_syn += [
                {"clip_id": "C_AKU_0", "Series_ID": "AKU_S1", "Episode_ID": "EP01"},
                {"clip_id": "C_CTRL_0", "Series_ID": "DS_S1", "Episode_ID": "EP01"},
            ]
            _write_csv(root / st.DEFAULT_CLIP_META_REL, meta_syn, ["clip_id", "Series_ID", "Episode_ID"])
            res_nr = tr3.run_anime_v3_pipeline(
                mode="g2_screen",
                arm="C",
                data_root=root,
                train_fullframe_dir=tff_dir,
                out_dir=out_nr,
                device="cpu",
                dry_run_mock=True,
                crop_size=cs_syn,
                effective_batch=4,
                microbatch=2,
                g2_epochs=1,
                resume=False,
                save_every_steps=1,
                enforce_exact_counts=False,
                context_mode="fullframe",
                g2_eval_fn=lambda _p: {
                    "recovery_all_damaged": 0.05,
                    "recovery_ci95": {"mean": 0.05, "ci95_lo": 0.01, "ci95_hi": 0.09, "n_clips": 2, "valid": True},
                    "net_flow_miss_recovery": 0.02,
                    "delta_lpips_clean": 0.0002,
                    "delta_line_f1_1px": 0.0,
                    "delta_line_f1_1px_ci95": {"mean": 0.0, "ci95_lo": -0.002, "ci95_hi": 0.002, "n_clips": 2, "valid": True},
                    "delta_psnr_db": 0.01,
                    "vis_auc_dev": 0.8,
                    "ctrl_seen_summary": {"n_clips": 1},
                },
            )
            self.assertTrue(res_nr["passed"])
            # Trainer-owned stale artifacts removed
            self.assertFalse((out_nr / "state_ep099.pt").exists())
            self.assertFalse((out_nr / "ema_ep099.pt").exists())
            self.assertFalse(owned_stale_npz.exists())
            self.assertFalse(owned_partial_tmp.exists())
            # Foreign files in out_dir AND inside fullframe_base_cache untouched!
            self.assertTrue(keep_file.is_file())
            self.assertEqual(keep_file.read_text(encoding="utf-8"), "do_not_delete")
            self.assertTrue(keep_sub.is_file())
            self.assertTrue(keep_foreign_pt.is_file())
            self.assertEqual(keep_foreign_pt.read_bytes(), b"foreign_pt")
            self.assertTrue(keep_outside_npz.is_file())
            self.assertEqual(keep_outside_npz.read_bytes(), b"outside_npz")
            self.assertTrue(foreign_cache_npz.is_file())
            self.assertEqual(foreign_cache_npz.read_bytes(), b"foreign_npz_payload")
            self.assertTrue(foreign_cache_tmp.is_file())
            self.assertEqual(foreign_cache_tmp.read_bytes(), b"foreign_tmp_payload")
            self.assertTrue(foreign_cache_txt.is_file())
            self.assertEqual(foreign_cache_txt.read_text(encoding="utf-8"), "keep_inside_cache_dir")

            # (e) Post-startup 1-byte PNG tamper detected immediately on next __getitem__ (non-RAM-cached ds_large)
            png_a0 = tff_dir / ext_res["manifest"]["triplets"][tid0]["rel_A"]
            orig_png_a0 = png_a0.read_bytes()
            tampered_a0 = bytearray(orig_png_a0)
            tampered_a0[-1] ^= 0x01
            png_a0.write_bytes(bytes(tampered_a0))
            try:
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    _ = ds_large[0]
            finally:
                png_a0.write_bytes(orig_png_a0)

        # 3) orig_hw in evaluator & y0=504 bottom-edge boundary parity
        torch.manual_seed(17)
        m_v3 = build_ifnet_anime_v3(device="cpu").eval()
        with torch.no_grad():
            for mod in (m_v3.inj_2to3, m_v3.inj_3to4):
                torch.nn.init.normal_(mod.weight, mean=0.0, std=0.2)
                torch.nn.init.normal_(mod.bias, mean=0.0, std=0.1)
            m_v3.alpha_raw.fill_(0.5)
        rng_ev = np.random.default_rng(99)
        # Non-multiple-of-128 height (180x240 -> padded to 256x256, mirroring 1080->1152 bottom pad!)
        img_a_np = rng_ev.uniform(0.0, 1.0, size=(180, 240, 3)).astype(np.float32)
        img_c_np = rng_ev.uniform(0.0, 1.0, size=(180, 240, 3)).astype(np.float32)
        pred_ev, vl_ev = tr3._run_anime_v3_inference_rgb(m_v3, img_a_np, img_c_np, "cpu")
        x_unpad = torch.cat([
            torch.from_numpy(img_a_np.transpose(2, 0, 1)).unsqueeze(0),
            torch.from_numpy(img_c_np.transpose(2, 0, 1)).unsqueeze(0),
        ], dim=1)
        with torch.no_grad():
            _, _, _, aux_ref = m_v3(x_unpad, timestep=0.5, orig_hw=(180, 240), return_aux=True)
        pred_ref = aux_ref["pred"][0, :, :180, :240].clamp(0.0, 1.0).permute(1, 2, 0).numpy()
        vl_ref = aux_ref["vis_logits"]["vis4"][0, :, :180, :240].numpy()
        np.testing.assert_allclose(pred_ev, pred_ref, atol=1e-6)
        np.testing.assert_allclose(vl_ev, vl_ref, atol=1e-6)

        # Verify y0=504 (bottom edge of 1080p: 504 + 576 = 1080) coordinates & margin=192 outer window
        sy_504, sx_504 = tr3._g1_train_crop_slices(
            {"triplet_id": "EDGE_504", "x0": "672", "y0": "504", "crop_size": "576"},
            (1080, 1920),
            576,
            dry_run_mock=False,
        )
        self.assertEqual((sy_504.start, sy_504.stop), (504, 1080))
        self.assertEqual((sx_504.start, sx_504.stop), (672, 1248))
        cx0_504, cy0_504, cw_504, ch_504 = compute_fullframe_crop_window(
            672, 504, 576, 576, margin=192, full_h_pad=1152, full_w_pad=1920
        )
        self.assertEqual((cx0_504 % 16, cy0_504 % 16, cw_504 % 16, ch_504 % 16), (0, 0, 0, 0))
        self.assertLessEqual(cy0_504, 504)
        self.assertGreaterEqual(cy0_504 + ch_504, 1080)
        self.assertLessEqual(cy0_504 + ch_504, 1152)

        # 4) G0 probe: margin=192 default for fullframe, del dists_fn before VRAM probe, parity thresholds (pass/hold/fail)
        src_g0 = inspect.getsource(tr3.run_g0_probe)
        self.assertLess(src_g0.index("dists_fn"), src_g0.index("_real_cuda_arm_c_vram_probe"))
        self.assertIn("del model_v3, opt, losses, aux, batch_g0, dists_fn", src_g0)

        p_ok = tr3.evaluate_fullframe_crop_parity(1e-6, 5e-4)
        self.assertTrue(p_ok["passed"])
        self.assertFalse(p_ok["hold_for_24train_confirm"])
        self.assertEqual(p_ok["status"], "pass")

        p_hold = tr3.evaluate_fullframe_crop_parity(5e-6, 2.5e-3)
        self.assertFalse(p_hold["passed"])
        self.assertTrue(p_hold["hard_passed"])
        self.assertTrue(p_hold["hold_for_24train_confirm"])
        self.assertEqual(p_hold["status"], "hold_confirm_24train")

        p_mean_fail = tr3.evaluate_fullframe_crop_parity(2e-5, 5e-4)
        self.assertFalse(p_mean_fail["passed"])
        self.assertFalse(p_mean_fail["hard_passed"])
        self.assertEqual(p_mean_fail["status"], "fail")

        p_max_fail = tr3.evaluate_fullframe_crop_parity(1e-6, 2e-2)
        self.assertFalse(p_max_fail["passed"])
        self.assertFalse(p_max_fail["hard_passed"])
        self.assertEqual(p_max_fail["status"], "fail")

        p_nan = tr3.evaluate_fullframe_crop_parity(float("nan"), 0.0)
        self.assertFalse(p_nan["passed"])
        self.assertEqual(p_nan["status"], "fail")

        with tempfile.TemporaryDirectory() as td_g0:
            g0_def_ff = tr3.run_g0_probe(
                data_root=Path(td_g0),
                out_dir=Path(td_g0) / "g0_ff_192",
                device="cpu",
                dry_run_mock=True,
                context_mode="fullframe",
            )
            self.assertEqual(g0_def_ff["context_margin"], 192)
            self.assertTrue(g0_def_ff["passed"])
            self.assertEqual(g0_def_ff["fullframe_crop_parity_status"], "pass")
            self.assertFalse(g0_def_ff["fullframe_crop_parity_hold_for_24train_confirm"])

            # Simulate 1e-3 < max_abs <= 1e-2 -> G0 must hold (passed=False, hold_for_24train_confirm=True)
            with mock.patch.object(
                tr3,
                "evaluate_fullframe_crop_parity",
                return_value=tr3.evaluate_fullframe_crop_parity(5e-6, 3e-3),
            ):
                g0_hold = tr3.run_g0_probe(
                    data_root=Path(td_g0),
                    out_dir=Path(td_g0) / "g0_ff_hold",
                    device="cpu",
                    dry_run_mock=True,
                    context_mode="fullframe",
                )
            self.assertFalse(g0_hold["passed"])
            self.assertFalse(g0_hold["parity_passed"])
            self.assertTrue(g0_hold["fullframe_crop_parity_hold_for_24train_confirm"])
            self.assertEqual(g0_hold["fullframe_crop_parity_status"], "hold_confirm_24train")

        # 5) G2 evaluator per_series reporting + locked G2 gate checks
        with tempfile.TemporaryDirectory() as td_ev:
            root_ev = Path(td_ev)
            _mk_synthetic_repo(root_ev, n_train=4)
            sp_ev = st.build_and_audit_wf30_splits(
                data_root=root_ev, enforce_exact_counts=False, check_frame_hashes=False, require_eval_manifests=False
            )
            r_ck = tr3.run_anime_v3_pipeline(
                mode="g1_overfit",
                arm="C",
                data_root=root_ev,
                out_dir=root_ev / "g1_ck",
                device="cpu",
                dry_run_mock=True,
                crop_size=64,
                effective_batch=4,
                microbatch=2,
                g1_steps=1,
                save_every_steps=1,
                enforce_exact_counts=False,
                g1_eval_fn=lambda _p: {"inside_crop_rec_all": 0.15, "inside_crop_dclean": 0.0, "full_frame_diag": {}},
            )
            ev_fn = tr3.build_g2_fullframe_evaluator(
                sp_ev["dev_unseen_rows"],
                sp_ev["ctrl_seen_rows"],
                data_root=root_ev,
                device="cpu",
                dry_run_mock=True,
                seed=42,
                n_bootstrap=30,
            )
            ev_out = ev_fn(Path(r_ck["ema_ckpt_path"]))
            self.assertIn("per_series", ev_out)
            self.assertIn("AKUDAMA_DRIVE", ev_out["per_series"])
            self.assertIn("per_series", ev_out["ctrl_seen_summary"])
            self.assertIn("DEMON_SLAYER", ev_out["ctrl_seen_summary"]["per_series"])

    def test_13_wf31_rev2_757_g2_numeric_integrity_and_750_arm_all_pass2(self):
        import math
        from scripts.precheck_v3 import data_and_models as _dm
        from scripts.precheck_v3 import metrics_g1_v3 as _mg1

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _mk_synthetic_repo(root, n_train=4)
            out_g1 = root / "g1_ck"
            r_ck = tr3.run_anime_v3_pipeline(
                mode="g1_overfit",
                arm="C",
                data_root=root,
                out_dir=out_g1,
                device="cpu",
                dry_run_mock=True,
                crop_size=64,
                effective_batch=4,
                microbatch=2,
                g1_steps=1,
                save_every_steps=1,
                enforce_exact_counts=False,
                g1_eval_fn=lambda _p: {"inside_crop_rec_all": 0.15, "inside_crop_dclean": 0.0, "full_frame_diag": {}},
            )
            ema_ckpt = Path(r_ck["ema_ckpt_path"])
            raw_ckpt = Path(r_ck["raw_ckpt_path"])

            dev_rows = [
                {
                    "triplet_id": "C_AKU_1_S2_F0_2_4",
                    "clip_id": "C_AKU_1",
                    "Series_Group_ID": "AKUDAMA_DRIVE",
                    "idx_A": 0,
                    "idx_B": 2,
                    "idx_C": 4,
                    "rel_A": "train/AKU/C_AKU_1/a.webp",
                    "rel_B": "train/AKU/C_AKU_1/b.webp",
                    "rel_C": "train/AKU/C_AKU_1/c.webp",
                },
                {
                    "triplet_id": "C_KAT_1_S2_F0_2_4",
                    "clip_id": "C_KAT_1",
                    "Series_Group_ID": "KATSUGEKI_TOUKEN_RANBU",
                    "idx_A": 0,
                    "idx_B": 2,
                    "idx_C": 4,
                    "rel_A": "train/KAT/C_KAT_1/a.webp",
                    "rel_B": "train/KAT/C_KAT_1/b.webp",
                    "rel_C": "train/KAT/C_KAT_1/c.webp",
                },
            ]
            ctrl_rows = [
                {
                    "triplet_id": "C_DS_CTRL_1_S2_F0_2_4",
                    "clip_id": "C_DS_CTRL_1",
                    "Series_Group_ID": "DEMON_SLAYER",
                    "idx_A": 0,
                    "idx_B": 2,
                    "idx_C": 4,
                    "rel_A": "train/DS/C_DS_CTRL_1/a.webp",
                    "rel_B": "train/DS/C_DS_CTRL_1/b.webp",
                    "rel_C": "train/DS/C_DS_CTRL_1/c.webp",
                },
                {
                    "triplet_id": "C_JJK_CTRL_1_S2_F0_2_4",
                    "clip_id": "C_JJK_CTRL_1",
                    "Series_Group_ID": "JUJUTSU_KAISEN",
                    "idx_A": 0,
                    "idx_B": 2,
                    "idx_C": 4,
                    "rel_A": "train/JJK/C_JJK_CTRL_1/a.webp",
                    "rel_B": "train/JJK/C_JJK_CTRL_1/b.webp",
                    "rel_C": "train/JJK/C_JJK_CTRL_1/c.webp",
                },
            ]

            ema_ev = tr3.build_g2_fullframe_evaluator(
                dev_rows, ctrl_rows, data_root=root, device="cpu", dry_run_mock=True, seed=42, n_bootstrap=20, use_ema=True
            )
            raw_ev = tr3.build_g2_fullframe_evaluator(
                dev_rows, ctrl_rows, data_root=root, device="cpu", dry_run_mock=True, seed=42, n_bootstrap=20, use_ema=False
            )

            orig_lp = _mg1.compute_spatial_lpips_map

            # 1) Multi-clip 1-pixel NaN & +Inf in pred_lp (clip 2 of 2) -> EMA raises G2NumericEvaluationError; raw returns invalid
            for bad_val, label in ((float("nan"), "nan"), (float("inf"), "inf")):
                call_n = {"i": 0}

                def _lp_bad_second_pred(a, b, **kw):
                    call_n["i"] += 1
                    m = orig_lp(a, b, **kw).copy()
                    # calls 1,2 = clip1 (base, pred); calls 3,4 = clip2 (base, pred)
                    if call_n["i"] == 4:
                        m[0, 0] = bad_val
                    return m

                with mock.patch.object(_mg1, "compute_spatial_lpips_map", side_effect=_lp_bad_second_pred):
                    with self.assertRaises(tr3.G2NumericEvaluationError, msg=label) as cm:
                        ema_ev(ema_ckpt)
                err_msg = str(cm.exception)
                self.assertIn("dev_unseen", err_msg)
                self.assertIn("C_KAT_1", err_msg)
                self.assertIn("pred_lpips_map", err_msg)
                self.assertIn("ema", err_msg)
                self.assertIn(str(ema_ckpt), err_msg)

                call_n["i"] = 0
                with mock.patch.object(_mg1, "compute_spatial_lpips_map", side_effect=_lp_bad_second_pred):
                    raw_out = raw_ev(raw_ckpt)
                self.assertEqual(raw_out["status"], "invalid")
                self.assertIs(raw_out["invalid"], True)
                self.assertIs(raw_out["use_ema"], False)
                self.assertEqual(raw_out["numeric_error"]["subset"], "dev_unseen")
                self.assertEqual(raw_out["numeric_error"]["clip_id"], "C_KAT_1")
                self.assertEqual(raw_out["numeric_error"]["metric"], "pred_lpips_map")
                self.assertEqual(raw_out["numeric_error"]["ckpt_kind"], "raw")

            # Also verify base_lp NaN in ctrl_seen names subset='ctrl_seen' and clip_id='C_DS_CTRL_1'
            call_ctrl = {"i": 0}

            def _lp_bad_ctrl_base(a, b, **kw):
                call_ctrl["i"] += 1
                m = orig_lp(a, b, **kw).copy()
                # dev has 2 clips (4 calls); call 5 = ctrl clip1 base_lp
                if call_ctrl["i"] == 5:
                    m[1, 1] = float("nan")
                return m

            with mock.patch.object(_mg1, "compute_spatial_lpips_map", side_effect=_lp_bad_ctrl_base):
                with self.assertRaises(tr3.G2NumericEvaluationError) as cm_c:
                    ema_ev(ema_ckpt)
            self.assertEqual(cm_c.exception.subset, "ctrl_seen")
            self.assertEqual(cm_c.exception.clip_id, "C_DS_CTRL_1")
            self.assertEqual(cm_c.exception.metric, "base_lpips_map")

            # 2) Non-numeric error (RAFT RuntimeError) on raw eval MUST NOT be masked as invalid!
            orig_builder = _dm.build_precheck_models

            def _boom_raft(*args, **kwargs):
                b = orig_builder(*args, **kwargs)
                def _boom(_s, _d):
                    raise RuntimeError("raft_boom_must_propagate")
                b["raft_flow_fn"] = _boom
                return b

            with mock.patch.object(_dm, "build_precheck_models", side_effect=_boom_raft):
                with self.assertRaisesRegex(RuntimeError, "raft_boom_must_propagate"):
                    raw_ev(raw_ckpt)

            # 3) Non-finite delta_line_f1_1px & delta_psnr_db on clip 2 -> EMA raises G2NumericEvaluationError; raw returns invalid
            orig_sm = _mg1.compute_sample_metrics
            sm_calls = {"i": 0}

            def _sm_nan_line(*args, **kwargs):
                sm_calls["i"] += 1
                res = orig_sm(*args, **kwargs)
                # calls 1,2 = clip1 (pred, base); call 3 = clip2 pred
                if sm_calls["i"] == 3:
                    res = dict(res)
                    res["line_art"] = dict(res["line_art"], line_f1_1px=float("nan"))
                return res

            with mock.patch.object(_mg1, "compute_sample_metrics", side_effect=_sm_nan_line):
                with self.assertRaises(tr3.G2NumericEvaluationError) as cm_lf:
                    ema_ev(ema_ckpt)
            self.assertEqual(cm_lf.exception.clip_id, "C_KAT_1")
            self.assertEqual(cm_lf.exception.metric, "delta_line_f1_1px")

            # Test delta_psnr_db guard directly with NaN/Inf from _compute_psnr_db on clip 2
            psnr_calls = {"i": 0}
            orig_psnr = tr3._compute_psnr_db

            def _psnr_bad_second(p_arr, g_arr):
                psnr_calls["i"] += 1
                # calls 1,2 = clip1 (pred, base); call 3 = clip2 pred
                if psnr_calls["i"] == 3:
                    return float("inf")
                return orig_psnr(p_arr, g_arr)

            with mock.patch.object(tr3, "_compute_psnr_db", side_effect=_psnr_bad_second):
                with self.assertRaises(tr3.G2NumericEvaluationError) as cm_ps:
                    ema_ev(ema_ckpt)
            self.assertEqual(cm_ps.exception.clip_id, "C_KAT_1")
            self.assertEqual(cm_ps.exception.metric, "delta_psnr_db")
            psnr_calls["i"] = 0
            with mock.patch.object(tr3, "_compute_psnr_db", side_effect=_psnr_bad_second):
                raw_ps = raw_ev(raw_ckpt)
            self.assertEqual(raw_ps["status"], "invalid")
            self.assertIs(raw_ps["invalid"], True)
            self.assertEqual(raw_ps["numeric_error"]["metric"], "delta_psnr_db")

            # Also verify an Inf pixel in pred is caught fail-closed even when LPIPS is finite
            inf_calls = {"i": 0}
            orig_infer = tr3._run_anime_v3_inference_rgb

            def _infer_inf_second(model, a, c, dev):
                inf_calls["i"] += 1
                pred, vl = orig_infer(model, a, c, dev)
                if inf_calls["i"] == 2:
                    pred = pred.copy()
                    pred[0, 0, 0] = float("inf")
                return pred, vl

            const_lp = lambda a, b, **kw: np.full((a.shape[0], a.shape[1]), 0.10, dtype=np.float32)  # noqa: E731
            with mock.patch.object(tr3, "_run_anime_v3_inference_rgb", side_effect=_infer_inf_second), \
                 mock.patch.object(_mg1, "compute_spatial_lpips_map", side_effect=const_lp):
                with self.assertRaises(tr3.G2NumericEvaluationError) as cm_inf_p:
                    ema_ev(ema_ckpt)
            self.assertEqual(cm_inf_p.exception.clip_id, "C_KAT_1")
            self.assertIn(cm_inf_p.exception.metric, ("delta_line_f1_1px", "delta_psnr_db"))

            # 4) Zero-clean cases:
            # (a) One clip/series has 0 clean pixels (all base_lp=0.50, finite) while second series has clean pixels (base_lp=0.10, pred_lp=0.12)
            zc_calls = {"i": 0}

            def _lp_one_zero_clean(a, b, **kw):
                zc_calls["i"] += 1
                hw = (a.shape[0], a.shape[1])
                # clip 1 (AKUDAMA): base=0.50 (0 clean px), pred=0.45 -> valid with zero clean weight
                if zc_calls["i"] == 1:
                    return np.full(hw, 0.50, dtype=np.float32)
                if zc_calls["i"] == 2:
                    return np.full(hw, 0.45, dtype=np.float32)
                # clip 2 (KATSUGEKI) & ctrl clips: base=0.10 (all clean), pred=0.12 -> delta = +0.02
                if zc_calls["i"] % 2 == 1:
                    return np.full(hw, 0.10, dtype=np.float32)
                return np.full(hw, 0.12, dtype=np.float32)

            with mock.patch.object(_mg1, "compute_spatial_lpips_map", side_effect=_lp_one_zero_clean):
                out_zc = ema_ev(ema_ckpt)
            self.assertEqual(out_zc["n_clips"], 2)
            self.assertEqual(out_zc["n_clips_used"], 2)
            self.assertEqual(out_zc["n_clips_zero_clean"], 1)
            self.assertGreater(out_zc["n_clean_px"], 0)
            self.assertAlmostEqual(out_zc["delta_lpips_clean"], 0.02, places=5)
            aku_s = out_zc["per_series"]["AKUDAMA_DRIVE"]
            kat_s = out_zc["per_series"]["KATSUGEKI_TOUKEN_RANBU"]
            self.assertIs(aku_s["zero_clean_series"], True)
            self.assertEqual(aku_s["n_clean_px"], 0)
            self.assertEqual(aku_s["n_clips_zero_clean"], 1)
            self.assertTrue(math.isnan(aku_s["delta_lpips_clean"]))
            self.assertIs(kat_s["zero_clean_series"], False)
            self.assertAlmostEqual(kat_s["delta_lpips_clean"], 0.02, places=5)

            # (b) Entire dev_unseen subset has 0 clean pixels -> EMA raises G2NumericEvaluationError; raw returns invalid
            all_dmg_lp = lambda a, b, **kw: np.full((a.shape[0], a.shape[1]), 0.50, dtype=np.float32)  # noqa: E731
            with mock.patch.object(_mg1, "compute_spatial_lpips_map", side_effect=all_dmg_lp):
                with self.assertRaises(tr3.G2NumericEvaluationError) as cm_zc:
                    ema_ev(ema_ckpt)
            self.assertEqual(cm_zc.exception.subset, "dev_unseen")
            self.assertEqual(cm_zc.exception.metric, "delta_lpips_clean")
            with mock.patch.object(_mg1, "compute_spatial_lpips_map", side_effect=all_dmg_lp):
                raw_zc = raw_ev(raw_ckpt)
            self.assertEqual(raw_zc["status"], "invalid")
            self.assertIs(raw_zc["invalid"], True)

            # 5) Identical frames (both flat zero-edge & textured): finite PSNR (120 dB -> delta=0) and finite LineF1
            for flat_mode in (True, False):
                def _ident_decode(row, _root, **_kw):
                    if flat_mode:
                        f = np.full((64, 64, 3), 0.5, dtype=np.float32)
                    else:
                        f = tr3._synthesize_eval_mock_triplet(str(row["triplet_id"]), mock_hw=64)[1]
                    return f.copy(), f.copy(), f.copy()

                def _ident_infer(_model, a, _c, _dev):
                    return a.copy(), np.zeros((2, a.shape[0], a.shape[1]), dtype=np.float32)

                def _ident_builder(*args, **kwargs):
                    b = orig_builder(*args, **kwargs)
                    b["rife_s10_fn"] = lambda a, c: {"pred": a.copy()}
                    return b

                with mock.patch.object(tr3, "_decode_eval_triplet_fullframe_or_mock", side_effect=_ident_decode), \
                     mock.patch.object(tr3, "_run_anime_v3_inference_rgb", side_effect=_ident_infer), \
                     mock.patch.object(_dm, "build_precheck_models", side_effect=_ident_builder):
                    out_id = ema_ev(ema_ckpt)
                self.assertEqual(out_id["n_clips_used"], 2, flat_mode)
                self.assertEqual(out_id["n_clips_zero_clean"], 0, flat_mode)
                self.assertTrue(math.isfinite(out_id["delta_psnr_db"]), flat_mode)
                self.assertAlmostEqual(out_id["delta_psnr_db"], 0.0, places=6)
                self.assertTrue(math.isfinite(out_id["delta_line_f1_1px"]), flat_mode)
                self.assertAlmostEqual(out_id["delta_line_f1_1px"], 0.0, places=6)
                self.assertTrue(math.isfinite(out_id["delta_lpips_clean"]), flat_mode)
                self.assertAlmostEqual(out_id["delta_lpips_clean"], 0.0, places=6)

            # 6) End-to-end run_anime_v3_pipeline: raw G2NumericEvaluationError -> raw marked invalid without aborting EMA;
            #    raw RuntimeError -> propagates unmasked!
            good_ema_res = {
                "recovery_all_damaged": 0.06,
                "recovery_ci95": {"mean": 0.06, "ci95_lo": 0.02, "ci95_hi": 0.10, "n_clips": 2, "valid": True},
                "net_flow_miss_recovery": 0.03,
                "delta_lpips_clean": 0.0002,
                "delta_line_f1_1px": 0.001,
                "delta_line_f1_1px_ci95": {"mean": 0.001, "ci95_lo": -0.002, "ci95_hi": 0.004, "n_clips": 2, "valid": True},
                "delta_psnr_db": 0.02,
                "vis_auc_dev": 0.80,
                "n_clips": 2,
                "n_clips_used": 2,
                "n_clips_zero_clean": 0,
                "ctrl_seen_summary": {"n_clips": 2, "n_clips_used": 2, "n_clips_zero_clean": 0},
            }

            def _raw_num_err(p: Path):
                raise tr3.G2NumericEvaluationError(
                    "raw nan", subset="dev_unseen", clip_id="C_AKU_1", metric="pred_lpips_map", ckpt_path=str(p), ckpt_kind="raw"
                )

            out_raw_inv = root / "out_g2_raw_invalid"
            res_raw_inv = tr3.run_anime_v3_pipeline(
                mode="g2_screen",
                arm="C",
                data_root=root,
                out_dir=out_raw_inv,
                device="cpu",
                dry_run_mock=True,
                crop_size=64,
                effective_batch=4,
                microbatch=2,
                g2_epochs=1,
                save_every_steps=1,
                enforce_exact_counts=False,
                g2_eval_fn=lambda _p: dict(good_ema_res),
                raw_g2_eval_fn=_raw_num_err,
            )
            self.assertTrue(res_raw_inv["passed"])
            self.assertEqual(res_raw_inv["raw_dev_unseen_eval"]["status"], "invalid")
            self.assertIs(res_raw_inv["raw_dev_unseen_eval"]["invalid"], True)
            self.assertEqual(res_raw_inv["raw_dev_unseen_eval"]["numeric_error"]["clip_id"], "C_AKU_1")

            with self.assertRaisesRegex(RuntimeError, "raw_non_numeric_bug"):
                tr3.run_anime_v3_pipeline(
                    mode="g2_screen",
                    arm="C",
                    data_root=root,
                    out_dir=root / "out_g2_raw_runtime_err",
                    device="cpu",
                    dry_run_mock=True,
                    crop_size=64,
                    effective_batch=4,
                    microbatch=2,
                    g2_epochs=1,
                    save_every_steps=1,
                    enforce_exact_counts=False,
                    g2_eval_fn=lambda _p: dict(good_ema_res),
                    raw_g2_eval_fn=lambda _p: (_ for _ in ()).throw(RuntimeError("raw_non_numeric_bug")),
                )

            # 7) #750: g1_overfit --arm ALL pass 2 forwards train_fullframe_dir identically to pass 1
            seen_tff: List[Any] = []
            tff_sentinel = root / "sentinel_tff"
            orig_run_pipe = tr3.run_anime_v3_pipeline

            def _fake_child(**kw):
                seen_tff.append((kw["arm"], kw["g1_steps"], kw["g1_force_extended"], kw.get("train_fullframe_dir")))
                return {"passed": True, "extension_recommended": (not kw["g1_force_extended"]) and kw["arm"] == "B"}

            with mock.patch.object(tr3, "run_anime_v3_pipeline", side_effect=_fake_child):
                res_all_ext = orig_run_pipe(
                    mode="g1_overfit",
                    arm="ALL",
                    data_root=root,
                    train_fullframe_dir=tff_sentinel,
                    out_dir=root / "out_all_750",
                    device="cpu",
                    dry_run_mock=True,
                    g1_steps=1500,
                    context_mode="fullframe",
                )
            self.assertTrue(res_all_ext["uniform_extended_from_step0"])
            self.assertEqual(len(seen_tff), 6)
            self.assertTrue(all(x[3] == tff_sentinel for x in seen_tff), seen_tff)
            self.assertEqual([x[2] for x in seen_tff], [False, False, False, True, True, True])


if __name__ == "__main__":
    unittest.main()
