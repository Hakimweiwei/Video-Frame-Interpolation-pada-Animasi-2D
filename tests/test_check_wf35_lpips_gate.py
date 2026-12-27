"""CPU-only unit tests for WF #35 Paket D (`scripts/anime_v3/check_wf35_phase1_lpips_gate.py`)."""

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
from typing import Any, Dict, List, Mapping
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _canonical_manifest_sha256(body: Mapping[str, Any]) -> str:
    payload = {k: v for k, v in body.items() if k != "manifest_sha256"}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest().lower()


def _make_manifest(
    rows: List[Dict[str, Any]],
    *,
    seed: int = 1041,
    crop_size: int = 64,
    holdout_mode: str = "g1_ds_clip_disjoint",
    extra: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "schema_version": "wf35_phase1_holdout_manifest_v1",
        "step": 300,
        "holdout_mode": holdout_mode,
        "h2_holdout_slice": "fresh",
        "seed": int(seed),
        "crop_size": int(crop_size),
        "context_mode": "fullframe",
        "context_margin": 192,
        "n_rows": len(rows),
        "rows": rows,
    }
    if extra:
        body.update(dict(extra))
    body["manifest_sha256"] = _canonical_manifest_sha256(body)
    return body


def _make_line_gt_and_base(h: int = 64, w: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create bright cel canvas with a dark thin anime line across y=32 and damaged region on top-left."""
    gt = np.full((h, w, 3), 0.92, dtype=np.float32)
    gt[32, :, :] = 0.08  # dark-ridge eval line across full width
    pred_base = gt.copy()
    # Damage region: rows 0..24, cols 0..32 (disjoint from clean line on cols 32..64 at y=32)
    pred_base[:24, :32, :] = 0.15
    lp_map = np.zeros((h, w), dtype=np.float32)
    lp_map[:24, :32] = 0.65  # >= 0.35 DAMAGED_LPIPS_THRESH
    return pred_base, gt, lp_map


def _save_mock_ckpt(
    ckpt_path: Path,
    *,
    phase1_exit_gate_passed: Any = True,
    auto_stopped: Any = False,
    wf_version: str = "wf35",
    clean_label_version: str = "v3",
    mode: str = "g2_train_sterile",
    arm: str = "C",
    h2_holdout_slice: Any = "fresh",
    step: Any = 300,
    crop_size: Any = 64,
    context_mode: Any = "fullframe",
    context_margin: Any = 192,
    sig_seed: Any = 42,
    include_ema: bool = True,
    ema_state_dict: Any = "__default__",
    omit_auto_stopped: bool = False,
) -> None:
    import torch

    sig_dict: Dict[str, Any] = {}
    if sig_seed is not None:
        sig_dict["seed"] = sig_seed
    if h2_holdout_slice is not None:
        sig_dict["h2_holdout_slice"] = h2_holdout_slice

    meta: Dict[str, Any] = {
        "wf_version": wf_version,
        "mode": mode,
        "arm": arm,
        "step": step,
        "crop_size": crop_size,
        "context_mode": context_mode,
        "context_margin": context_margin,
        "phase1_exit_gate_passed": phase1_exit_gate_passed,
        "recipe_config": {
            "clean_label_version": clean_label_version,
            "clean_v2_sigma": 2.5,
            "clean_v3_tau_dmg": 0.75,
            "clean_v3_tau_clean": 0.90,
            "clean_v3_l1_clean_max": 0.03,
            "clean_v3_l1_dmg_min": 0.07,
            "use_dark_ridge_lines": True,
        },
        "signature": sig_dict,
    }
    if not omit_auto_stopped:
        meta["auto_stopped"] = auto_stopped

    raw: Dict[str, Any] = {
        "schema_version": "ifnet_anime_v3_h2_v2",
        "arch": "IFNetAnimeV3",
        "metadata": meta,
        "state_dict": {"alpha_raw": torch.tensor([0.0])},
    }
    if include_ema:
        raw["ema_state_dict"] = {"alpha_raw": torch.tensor([0.0])} if ema_state_dict == "__default__" else ema_state_dict
    torch.save(raw, str(ckpt_path))


class TestCheckWF35Phase1LPIPSGate(unittest.TestCase):
    def test_01_static_invariants_lazy_torch_lpips_and_zero_ast_assert(self) -> None:
        script_path = REPO_ROOT / "scripts" / "anime_v3" / "check_wf35_phase1_lpips_gate.py"
        self.assertTrue(script_path.is_file(), f"Missing {script_path}")

        src = script_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(script_path))
        assert_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        self.assertEqual(len(assert_nodes), 0, f"Forbidden AST assert in production code: {assert_nodes}")

        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                (
                    "import sys; "
                    "import scripts.anime_v3.check_wf35_phase1_lpips_gate as m; "
                    "print('TORCH=' + str('torch' in sys.modules)); "
                    "print('LPIPS=' + str('lpips' in sys.modules))"
                ),
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("TORCH=False", proc.stdout, proc.stdout)
        self.assertIn("LPIPS=False", proc.stdout, proc.stdout)

    def test_02_manifest_canonical_sha_validation_pass_and_tamper_fail_closed(self) -> None:
        from scripts.anime_v3.check_wf35_phase1_lpips_gate import (
            compute_canonical_manifest_sha256,
            load_and_verify_phase1_holdout_manifest,
        )

        rows = [
            {
                "index": 0,
                "triplet_id": "ds_t001",
                "clip_id": "CLIP_001",
                "crop_mode": "damage",
                "inner_box": [16, 24, 64, 64],
            }
        ]
        manifest = _make_manifest(rows)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            man_p = tdp / "phase1_holdout_manifest.json"
            man_p.write_text(json.dumps(manifest), encoding="utf-8")

            loaded = load_and_verify_phase1_holdout_manifest(man_p)
            self.assertEqual(loaded["manifest_sha256"], compute_canonical_manifest_sha256(loaded))

            # Tamper coordinate by 1 px without updating SHA -> fail-closed
            tampered = json.loads(json.dumps(manifest))
            tampered["rows"][0]["inner_box"][0] = 17
            bad_p = tdp / "tampered.json"
            bad_p.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_and_verify_phase1_holdout_manifest(bad_p)

            # Empty rows -> fail-closed
            empty_man = _make_manifest([])
            empty_p = tdp / "empty.json"
            empty_p.write_text(json.dumps(empty_man), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_and_verify_phase1_holdout_manifest(empty_p)

            # Wrong schema_version -> fail-closed
            bad_sv = dict(manifest)
            bad_sv["schema_version"] = "wrong_schema"
            bad_sv["manifest_sha256"] = _canonical_manifest_sha256(bad_sv)
            bad_sv_p = tdp / "bad_sv.json"
            bad_sv_p.write_text(json.dumps(bad_sv), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_and_verify_phase1_holdout_manifest(bad_sv_p)

    def test_03_checkpoint_metadata_fail_closed_auto_stopped_and_exit_gate(self) -> None:
        from scripts.anime_v3.check_wf35_phase1_lpips_gate import verify_wf35_phase1_lpips_gate

        rows = [
            {"index": 0, "triplet_id": "ds_t001", "clip_id": "CLIP_001", "crop_mode": "damage", "inner_box": [0, 0, 64, 64]}
        ]
        manifest = _make_manifest(rows)
        pred_b, gt, lp = _make_line_gt_and_base()
        g_good = np.full((64, 64), 0.05, dtype=np.float32)
        g_good[:24, :32] = 0.92
        mock_s = [{"triplet_id": "ds_t001", "pred_base": pred_b, "gt": gt, "lpips_map": lp, "gate_prob": g_good}]

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            man_p = tdp / "man.json"
            man_p.write_text(json.dumps(manifest), encoding="utf-8")

            for idx_bad, bad_kwargs in enumerate(
                [
                    {"phase1_exit_gate_passed": False, "auto_stopped": False},
                    {"phase1_exit_gate_passed": None, "auto_stopped": False},
                    {"phase1_exit_gate_passed": True, "auto_stopped": True},
                    {"phase1_exit_gate_passed": True, "auto_stopped": None},
                    {"phase1_exit_gate_passed": True, "omit_auto_stopped": True},
                    {"phase1_exit_gate_passed": True, "auto_stopped": False, "include_ema": False},
                    {"phase1_exit_gate_passed": True, "auto_stopped": False, "ema_state_dict": {}},
                    {"phase1_exit_gate_passed": True, "auto_stopped": False, "step": 299},
                    {"phase1_exit_gate_passed": True, "auto_stopped": False, "crop_size": 128},
                    {"phase1_exit_gate_passed": True, "auto_stopped": False, "context_mode": "crop_only"},
                    {"phase1_exit_gate_passed": True, "auto_stopped": False, "context_margin": 96},
                    {"phase1_exit_gate_passed": True, "auto_stopped": False, "sig_seed": 43},
                ]
            ):
                ckpt_p = tdp / f"bad_{idx_bad}.pt"
                _save_mock_ckpt(ckpt_p, **bad_kwargs)
                with self.assertRaises(ValueError):
                    verify_wf35_phase1_lpips_gate(
                        man_p,
                        ckpt_p,
                        tdp,
                        tdp / "out.json",
                        device="cpu",
                        dry_run_mock=True,
                        mock_samples=mock_s,
                    )

    def test_04_forbidden_series_dev_unseen_and_crop_box_mismatch_fail_closed(self) -> None:
        from scripts.anime_v3.check_wf35_phase1_lpips_gate import verify_wf35_phase1_lpips_gate

        pred_b, gt, lp = _make_line_gt_and_base()
        g_good = np.full((64, 64), 0.05, dtype=np.float32)
        g_good[:24, :32] = 0.92

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            ckpt_p = tdp / "good.pt"
            _save_mock_ckpt(ckpt_p, phase1_exit_gate_passed=True, auto_stopped=False)

            # 1) Reject forbidden split / non-DS / empty series token in manifest or mock sample
            for bad_mode, bad_tid, bad_series in (
                ("dev_unseen_holdout", "dev_01", "AKUDAMA_DRIVE"),
                ("hold24_eval", "h24_01", "NARUTO_GROUP"),
                ("val_v3", "val_01", "DEMON_SLAYER"),
                ("g1_ds_clip_disjoint", "jjk_01", "JUJUTSU_KAISEN"),
                ("g1_ds_clip_disjoint", "ds_empty_01", ""),
                ("g1_ds_clip_disjoint", "ds_ws_01", "   "),
            ):
                rows = [
                    {
                        "index": 0,
                        "triplet_id": bad_tid,
                        "clip_id": "CLIP_BAD",
                        "Series_Group_ID": bad_series,
                        "crop_mode": "damage",
                        "inner_box": [0, 0, 64, 64],
                    }
                ]
                man_p = tdp / f"bad_{bad_tid}.json"
                man_p.write_text(json.dumps(_make_manifest(rows, holdout_mode=bad_mode)), encoding="utf-8")
                with self.assertRaises(ValueError):
                    verify_wf35_phase1_lpips_gate(
                        man_p,
                        ckpt_p,
                        tdp,
                        tdp / "out.json",
                        device="cpu",
                        dry_run_mock=True,
                        mock_samples=[{"triplet_id": bad_tid, "pred_base": pred_b, "gt": gt, "lpips_map": lp, "gate_prob": g_good}],
                    )

            # 2) Non-mock reconstruction checks: dev_unseen pop, non-DS reject, & inner_box mismatch fail-closed
            import torch

            rows_ok = [
                {"index": 0, "triplet_id": "ds_t001", "clip_id": "CLIP_DS_1", "crop_mode": "damage", "inner_box": [8, 12, 64, 64]}
            ]
            man_ok_p = tdp / "man_ok.json"
            man_ok_p.write_text(json.dumps(_make_manifest(rows_ok)), encoding="utf-8")

            split_payload = {
                "train_rows": [{"triplet_id": "ds_t001", "clip_id": "CLIP_DS_1", "Series_Group_ID": "DEMON_SLAYER"}],
                "ctrl_seen_rows": [],
                "dev_unseen_rows": [{"triplet_id": "dev_forbidden_1", "clip_id": "CLIP_DEV"}],
            }

            class _FakeDS:
                def __init__(self, rows_in, **kwargs: Any) -> None:
                    self.rows_in = list(rows_in)
                    self.sched: Dict[int, bool] = {}

                def set_crop_mode_schedule(self, sched: Mapping[int, bool]) -> None:
                    self.sched = dict(sched)

                def __len__(self) -> int:
                    return len(self.rows_in)

                def __getitem__(self, idx: int) -> Dict[str, Any]:
                    return {
                        "img0": torch.zeros((3, 128, 128), dtype=torch.float32),
                        "img1": torch.zeros((3, 128, 128), dtype=torch.float32),
                        "gt": torch.zeros((3, 64, 64), dtype=torch.float32),
                        # Deliberately mismatch inner_box by 1 px ([9, 12, 64, 64] != [8, 12, 64, 64])
                        "inner_box": torch.tensor([9, 12, 64, 64], dtype=torch.int64),
                    }

            (tdp / "splits").mkdir()
            (tdp / "train_fullframe_png").mkdir()
            (tdp / "teacher").mkdir()
            (tdp / "teacher" / "teacher_shards_manifest.json").write_text("{}", encoding="utf-8")

            with (
                mock.patch("scripts.anime_v3.check_wf35_phase1_lpips_gate.load_and_verify_prebuilt_wf30_splits", return_value=dict(split_payload)),
                mock.patch("scripts.anime_v3.check_wf35_phase1_lpips_gate.verify_teacher_shards_manifest", return_value={"triplet_index": {"ds_t001": {}}}),
                mock.patch("scripts.train_ifnet_anime_v3.AnimeV3FullframeCropDataset", side_effect=lambda *a, **kw: _FakeDS(*a, **kw)),
                mock.patch("scripts.train_ifnet_anime_v3.build_stratified_mixed_crop_schedule", return_value={0: False}),
            ):
                with self.assertRaisesRegex(ValueError, "inner_box"):
                    verify_wf35_phase1_lpips_gate(
                        man_ok_p,
                        ckpt_p,
                        tdp,
                        tdp / "out_mismatch.json",
                        device="cpu",
                        dry_run_mock=False,
                    )

            # 3) Non-mock dev_unseen_rows pop & collision check (even if triplet_id matches dev_unseen)
            man_dev_hit_p = tdp / "man_dev_hit.json"
            man_dev_hit_p.write_text(
                json.dumps(
                    _make_manifest(
                        [{"index": 0, "triplet_id": "ds_collision_id", "clip_id": "CLIP_DEV", "crop_mode": "damage", "inner_box": [8, 12, 64, 64]}]
                    )
                ),
                encoding="utf-8",
            )
            split_dev_hit = {
                "train_rows": [{"triplet_id": "ds_collision_id", "clip_id": "CLIP_DEV", "Series_Group_ID": "DEMON_SLAYER"}],
                "ctrl_seen_rows": [],
                "dev_unseen_rows": [{"triplet_id": "ds_collision_id", "clip_id": "CLIP_DEV"}],
            }
            with mock.patch("scripts.anime_v3.check_wf35_phase1_lpips_gate.load_and_verify_prebuilt_wf30_splits", return_value=split_dev_hit):
                with self.assertRaisesRegex(ValueError, "dev_unseen"):
                    verify_wf35_phase1_lpips_gate(
                        man_dev_hit_p,
                        ckpt_p,
                        tdp,
                        tdp / "out_dev_hit.json",
                        device="cpu",
                        dry_run_mock=False,
                    )

            # 4) Non-mock end-to-end passing path (deterministic EMA inference + forward_fullframe_crop)
            import torch.nn as nn

            class _FakeCropDS(_FakeDS):
                def __getitem__(self, idx: int) -> Dict[str, Any]:
                    gt_chw = torch.from_numpy(gt.transpose(2, 0, 1).copy())
                    return {
                        "img0": torch.zeros((3, 128, 128), dtype=torch.float32),
                        "img1": torch.zeros((3, 128, 128), dtype=torch.float32),
                        "gt": gt_chw,
                        "inner_box": torch.tensor([8, 12, 64, 64], dtype=torch.int64),
                    }

            class _FakeEMAModel(nn.Module):
                def forward_fullframe_crop(self, x_full, inner_boxes, margin=192, timestep=0.5, return_aux=True):
                    pb = torch.from_numpy(pred_b.transpose(2, 0, 1)[None, ...].copy())
                    gp = torch.from_numpy(g_good[None, None, ...].copy())
                    return None, None, None, {"pred_base": pb, "gate_prob": gp}

            with (
                mock.patch("scripts.anime_v3.check_wf35_phase1_lpips_gate.load_and_verify_prebuilt_wf30_splits", return_value=dict(split_payload)),
                mock.patch("scripts.anime_v3.check_wf35_phase1_lpips_gate.verify_teacher_shards_manifest", return_value={"triplet_index": {"ds_t001": {}}}),
                mock.patch("scripts.train_ifnet_anime_v3.AnimeV3FullframeCropDataset", side_effect=lambda *a, **kw: _FakeCropDS(*a, **kw)),
                mock.patch("scripts.train_ifnet_anime_v3.build_stratified_mixed_crop_schedule", return_value={0: False}),
                mock.patch("model.IFNet_AnimeV3.load_anime_v3_checkpoint", return_value=(_FakeEMAModel().eval(), {})),
                mock.patch("scripts.precheck_v3.data_and_models.build_precheck_models", side_effect=AssertionError("build_precheck_models must not be called")),
                mock.patch("scripts.diag_rife_anime_anatomy._default_lpips_spatial_fn", return_value=(lambda _p, _g: lp, [])) as lpips_loader_mock,
            ):
                res_nm = verify_wf35_phase1_lpips_gate(
                    man_ok_p,
                    ckpt_p,
                    tdp,
                    tdp / "out_nm_pass.json",
                    device="cpu",
                    dry_run_mock=False,
                )
            lpips_loader_mock.assert_called_once()
            self.assertTrue(res_nm["passed"])
            self.assertEqual(res_nm["dev_unseen_frames_decoded"], 0)
            self.assertLessEqual(res_nm["mean_g_ref_cln_eval_ln"], 0.15)
            self.assertGreaterEqual(res_nm["auc_ref_dmg_vs_cln_eln"], 0.90)

    def test_05_thresholds_pass_vs_fail_and_output_schema_digests(self) -> None:
        from scripts.anime_v3.check_wf35_phase1_lpips_gate import (
            compute_canonical_manifest_sha256,
            verify_wf35_phase1_lpips_gate,
        )

        pred_b, gt, lp = _make_line_gt_and_base()
        rows = [
            {"index": 0, "triplet_id": "ds_t001", "clip_id": "CLIP_A", "crop_mode": "damage", "inner_box": [0, 0, 64, 64]},
            {"index": 1, "triplet_id": "ds_t002", "clip_id": "CLIP_A", "crop_mode": "damage", "inner_box": [0, 0, 64, 64]},
            {"index": 2, "triplet_id": "ds_t003", "clip_id": "CLIP_B", "crop_mode": "damage", "inner_box": [0, 0, 64, 64]},
        ]
        manifest = _make_manifest(rows)
        script_p = REPO_ROOT / "scripts" / "anime_v3" / "check_wf35_phase1_lpips_gate.py"
        expected_script_sha = hashlib.sha256(script_p.read_bytes()).hexdigest().lower()

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            man_p = tdp / "man.json"
            man_p.write_text(json.dumps(manifest), encoding="utf-8")
            ckpt_p = tdp / "ckpt_v3.pt"
            _save_mock_ckpt(ckpt_p, phase1_exit_gate_passed=True, auto_stopped=False, wf_version="wf35", clean_label_version="v3")
            expected_ckpt_sha = hashlib.sha256(ckpt_p.read_bytes()).hexdigest().lower()
            expected_man_sha = compute_canonical_manifest_sha256(manifest)

            # Case 1: Passing (dmg ~0.92, clean eval line ~0.06, ignore_eval_line_v3 ~0.33)
            g_pass = np.full((64, 64), 0.06, dtype=np.float32)
            g_pass[:24, :32] = 0.92
            ign = np.zeros((64, 64), dtype=bool)
            ign[32, 32:40] = True
            g_pass[ign] = 0.33
            mock_pass = [
                {
                    "triplet_id": r["triplet_id"],
                    "pred_base": pred_b,
                    "gt": gt,
                    "lpips_map": lp,
                    "gate_prob": g_pass,
                    "ignore_eval_line_v3": ign,
                }
                for r in rows
            ]
            out_pass = tdp / "gate_pass.json"
            res_pass = verify_wf35_phase1_lpips_gate(
                man_p,
                ckpt_p,
                tdp,
                out_pass,
                device="cpu",
                dry_run_mock=True,
                mock_samples=mock_pass,
            )
            disk_pass = json.loads(out_pass.read_text(encoding="utf-8"))
            self.assertEqual(res_pass, disk_pass)
            self.assertEqual(disk_pass["schema_version"], "wf35_phase1_lpips_gate_v1")
            self.assertTrue(disk_pass["passed"])
            self.assertEqual(disk_pass["ckpt_sha256"], expected_ckpt_sha)
            self.assertEqual(disk_pass["manifest_sha256"], expected_man_sha)
            self.assertEqual(disk_pass["script_sha256"], expected_script_sha)
            self.assertEqual(disk_pass["n_rows"], 3)
            self.assertEqual(disk_pass["n_unique_clips"], 2)
            self.assertEqual(disk_pass["dev_unseen_frames_decoded"], 0)
            self.assertTrue(disk_pass["dry_run_mock"])
            self.assertFalse(disk_pass["mock_auto_synthetic"])
            self.assertLessEqual(disk_pass["mean_g_ref_cln_eval_ln"], 0.15)
            self.assertGreaterEqual(disk_pass["auc_ref_dmg_vs_cln_eln"], 0.90)
            self.assertAlmostEqual(disk_pass["mean_g_ign_line"], 0.33, places=4)

            # Case 2: Fail on clean eval line > 0.15 (even if AUC == 1.0)
            g_fail_cln = np.full((64, 64), 0.35, dtype=np.float32)
            g_fail_cln[:24, :32] = 0.92
            mock_fail_cln = [
                {"triplet_id": r["triplet_id"], "pred_base": pred_b, "gt": gt, "lpips_map": lp, "gate_prob": g_fail_cln}
                for r in rows
            ]
            res_fail_cln = verify_wf35_phase1_lpips_gate(
                man_p, ckpt_p, tdp, tdp / "gate_fail_cln.json", device="cpu", dry_run_mock=True, mock_samples=mock_fail_cln
            )
            self.assertFalse(res_fail_cln["passed"])
            self.assertGreater(res_fail_cln["mean_g_ref_cln_eval_ln"], 0.15)

            # Case 3: Fail on AUC < 0.90 (low score on damaged vs clean line)
            g_fail_auc = np.full((64, 64), 0.10, dtype=np.float32)
            g_fail_auc[:24, :32] = 0.02
            mock_fail_auc = [
                {"triplet_id": r["triplet_id"], "pred_base": pred_b, "gt": gt, "lpips_map": lp, "gate_prob": g_fail_auc}
                for r in rows
            ]
            res_fail_auc = verify_wf35_phase1_lpips_gate(
                man_p, ckpt_p, tdp, tdp / "gate_fail_auc.json", device="cpu", dry_run_mock=True, mock_samples=mock_fail_auc
            )
            self.assertFalse(res_fail_auc["passed"])
            self.assertLess(res_fail_auc["auc_ref_dmg_vs_cln_eln"], 0.90)

    def test_06_cli_main_entrypoint_dry_run_mock(self) -> None:
        from scripts.anime_v3.check_wf35_phase1_lpips_gate import main, verify_wf35_phase1_lpips_gate

        rows = [
            {"index": 0, "triplet_id": "ds_t001", "clip_id": "CLIP_CLI", "crop_mode": "damage", "inner_box": [0, 0, 64, 64]}
        ]
        manifest = _make_manifest(rows)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            man_p = tdp / "man.json"
            man_p.write_text(json.dumps(manifest), encoding="utf-8")
            ckpt_p = tdp / "ckpt.pt"
            _save_mock_ckpt(ckpt_p, phase1_exit_gate_passed=True, auto_stopped=False, wf_version="wf35", clean_label_version="v2")
            out_p = tdp / "cli_out.json"
            rc = main(
                [
                    "--manifest-json",
                    str(man_p),
                    "--ckpt",
                    str(ckpt_p),
                    "--data-root",
                    str(tdp),
                    "--out-json",
                    str(out_p),
                    "--device",
                    "cpu",
                    "--dry-run-mock",
                ]
            )
            self.assertEqual(rc, 2)
            self.assertTrue(out_p.is_file())
            data = json.loads(out_p.read_text(encoding="utf-8"))
            self.assertEqual(data["schema_version"], "wf35_phase1_lpips_gate_v1")
            self.assertEqual(data["dev_unseen_frames_decoded"], 0)
            self.assertTrue(data["dry_run_mock"])
            self.assertTrue(data["mock_auto_synthetic"])
            self.assertFalse(data["passed"])
            self.assertFalse(data["v3_clean_mask_active"])

            # Non-auto-synthetic passing result -> CLI exit code 0
            pred_b, gt, lp = _make_line_gt_and_base()
            g_good = np.full((64, 64), 0.05, dtype=np.float32)
            g_good[:24, :32] = 0.92
            passing_ret = {
                "passed": True,
                "mean_g_ref_cln_eval_ln": 0.05,
                "auc_ref_dmg_vs_cln_eln": 0.99,
            }
            with mock.patch("scripts.anime_v3.check_wf35_phase1_lpips_gate.verify_wf35_phase1_lpips_gate", return_value=passing_ret):
                rc_ok = main(
                    [
                        "--manifest-json",
                        str(man_p),
                        "--ckpt",
                        str(ckpt_p),
                        "--data-root",
                        str(tdp),
                        "--out-json",
                        str(tdp / "cli_pass.json"),
                        "--device",
                        "cpu",
                    ]
                )
            self.assertEqual(rc_ok, 0)

            # Empty/whitespace series validation direct check
            from scripts.anime_v3.check_wf35_phase1_lpips_gate import _validate_g1_series_value
            for empty_s in ("", "   ", None):
                with self.assertRaises(ValueError):
                    _validate_g1_series_value(empty_s, context="unit_test")
            _ = verify_wf35_phase1_lpips_gate  # keep import verified

    def test_07_rev3_cross_check_wf35_fresh_and_nits(self) -> None:
        from scripts.anime_v3.clean_mask_v2 import DEFAULT_CLEAN_V3_L1_DMG_MIN
        from scripts.anime_v3.check_wf35_phase1_lpips_gate import (
            _extract_v3_clean_mask_cfg,
            _extract_v3_ignore_eval_line,
            load_and_verify_gate_checkpoint_metadata,
            main,
            verify_wf35_phase1_lpips_gate,
        )

        rows = [
            {"index": 0, "triplet_id": "ds_t001", "clip_id": "CLIP_R3", "crop_mode": "damage", "inner_box": [0, 0, 64, 64]}
        ]
        pred_b, gt, lp = _make_line_gt_and_base()
        g_good = np.full((64, 64), 0.05, dtype=np.float32)
        g_good[:24, :32] = 0.92
        mock_s = [{"triplet_id": "ds_t001", "pred_base": pred_b, "gt": gt, "lpips_map": lp, "gate_prob": g_good}]

        base_man = _make_manifest(
            rows,
            extra={
                "mode": "g2_train_sterile",
                "arm": "C",
                "wf_version": "wf35",
                "clean_label_version": "v3",
                "h2_holdout_slice": "fresh",
            },
        )

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            man_p = tdp / "man_r3.json"
            man_p.write_text(json.dumps(base_man), encoding="utf-8")

            # 1) signature without "seed" when manifest has "seed" -> fail-closed
            ckpt_no_seed = tdp / "ckpt_no_seed.pt"
            _save_mock_ckpt(ckpt_no_seed, sig_seed=None)
            with self.assertRaises(ValueError):
                load_and_verify_gate_checkpoint_metadata(ckpt_no_seed, manifest=base_man)

            # 2) Mismatch mode/arm/wf_version/clean_label_version/h2_holdout_slice -> fail-closed
            for bad_ckpt_kw in (
                {"mode": "g1_other"},
                {"arm": "B"},
                {"wf_version": "wf34"},
                {"clean_label_version": "v2"},
                {"h2_holdout_slice": "default"},
            ):
                bad_p = tdp / f"ckpt_bad_{list(bad_ckpt_kw.keys())[0]}.pt"
                _save_mock_ckpt(bad_p, **bad_ckpt_kw)
                with self.assertRaises(ValueError):
                    load_and_verify_gate_checkpoint_metadata(bad_p, manifest=base_man)

            # 3) --require-wf35-fresh: passes on wf35+v3+fresh, rejects v2 / default
            ckpt_good = tdp / "ckpt_wf35_fresh.pt"
            _save_mock_ckpt(ckpt_good, wf_version="wf35", clean_label_version="v3", h2_holdout_slice="fresh")
            res_fresh = verify_wf35_phase1_lpips_gate(
                man_p,
                ckpt_good,
                tdp,
                tdp / "out_fresh.json",
                device="cpu",
                dry_run_mock=True,
                mock_samples=mock_s,
                require_wf35_fresh=True,
            )
            self.assertTrue(res_fresh["passed"])

            for bad_extra, bad_ckpt in (
                ({"clean_label_version": "v2"}, {"clean_label_version": "v2"}),
                ({"h2_holdout_slice": "default"}, {"h2_holdout_slice": "default"}),
                ({"wf_version": "wf34"}, {"wf_version": "wf34"}),
                ({"wf_version": None, "clean_label_version": None}, {"h2_holdout_slice": None}),
            ):
                m_bad = _make_manifest(
                    rows,
                    extra={
                        "mode": "g2_train_sterile",
                        "arm": "C",
                        "wf_version": "wf35",
                        "clean_label_version": "v3",
                        "h2_holdout_slice": "fresh",
                        **bad_extra,
                    },
                )
                m_bad_p = tdp / f"man_bad_{len(bad_extra)}_{list(bad_extra.keys())[0]}.json"
                m_bad_p.write_text(json.dumps(m_bad), encoding="utf-8")
                c_bad_p = tdp / f"c_bad_{len(bad_extra)}_{list(bad_ckpt.keys())[0]}.pt"
                _save_mock_ckpt(c_bad_p, **bad_ckpt)
                with self.assertRaises(ValueError):
                    verify_wf35_phase1_lpips_gate(
                        m_bad_p,
                        c_bad_p,
                        tdp,
                        tdp / "out_fresh_bad.json",
                        device="cpu",
                        dry_run_mock=True,
                        mock_samples=mock_s,
                        require_wf35_fresh=True,
                    )

            # CLI flag --require-wf35-fresh (exit code 2 with --dry-run-mock auto-synthetic, but does not raise;
            # rejects non-fresh manifest/ckpt)
            rc_cli_fresh = main(
                [
                    "--manifest-json",
                    str(man_p),
                    "--ckpt",
                    str(ckpt_good),
                    "--data-root",
                    str(tdp),
                    "--out-json",
                    str(tdp / "cli_fresh.json"),
                    "--device",
                    "cpu",
                    "--dry-run-mock",
                    "--require-wf35-fresh",
                ]
            )
            self.assertEqual(rc_cli_fresh, 2)

            man_def_p = tdp / "man_def.json"
            man_def_p.write_text(
                json.dumps(
                    _make_manifest(
                        rows,
                        extra={"mode": "g2_train_sterile", "arm": "C", "wf_version": "wf35", "clean_label_version": "v3", "h2_holdout_slice": "default"},
                    )
                ),
                encoding="utf-8",
            )
            ckpt_def_p = tdp / "ckpt_def.pt"
            _save_mock_ckpt(ckpt_def_p, h2_holdout_slice="default")
            with self.assertRaises(ValueError):
                main(
                    [
                        "--manifest-json",
                        str(man_def_p),
                        "--ckpt",
                        str(ckpt_def_p),
                        "--data-root",
                        str(tdp),
                        "--out-json",
                        str(tdp / "cli_def_fail.json"),
                        "--device",
                        "cpu",
                        "--dry-run-mock",
                        "--require-wf35-fresh",
                    ]
                )

            # 4) Non-mock dataset uses manifest["mode"] rather than hardcoded "g2_train_sterile"
            import torch
            import torch.nn as nn

            captured_modes: List[Any] = []

            class _FakeModeDS:
                def __init__(self, rows_in, **kwargs: Any) -> None:
                    self.rows_in = list(rows_in)
                    captured_modes.append(kwargs.get("mode"))

                def set_crop_mode_schedule(self, sched: Mapping[int, bool]) -> None:
                    pass

                def __len__(self) -> int:
                    return len(self.rows_in)

                def __getitem__(self, idx: int) -> Dict[str, Any]:
                    gt_chw = torch.from_numpy(gt.transpose(2, 0, 1).copy())
                    return {
                        "img0": torch.zeros((3, 128, 128), dtype=torch.float32),
                        "img1": torch.zeros((3, 128, 128), dtype=torch.float32),
                        "gt": gt_chw,
                        "inner_box": torch.tensor([0, 0, 64, 64], dtype=torch.int64),
                    }

            class _FakeEMAModel(nn.Module):
                def forward_fullframe_crop(self, x_full, inner_boxes, margin=192, timestep=0.5, return_aux=True):
                    pb = torch.from_numpy(pred_b.transpose(2, 0, 1)[None, ...].copy())
                    gp = torch.from_numpy(g_good[None, None, ...].copy())
                    return None, None, None, {"pred_base": pb, "gate_prob": gp}

            man_custom = _make_manifest(
                rows,
                extra={"mode": "custom_sterile_mode", "arm": "C", "wf_version": "wf35", "clean_label_version": "v3", "h2_holdout_slice": "fresh"},
            )
            man_custom_p = tdp / "man_custom_mode.json"
            man_custom_p.write_text(json.dumps(man_custom), encoding="utf-8")
            ckpt_custom_p = tdp / "ckpt_custom_mode.pt"
            _save_mock_ckpt(ckpt_custom_p, mode="custom_sterile_mode")
            (tdp / "splits").mkdir()
            (tdp / "train_fullframe_png").mkdir()
            (tdp / "teacher").mkdir()
            (tdp / "teacher" / "teacher_shards_manifest.json").write_text("{}", encoding="utf-8")
            split_payload = {
                "train_rows": [{"triplet_id": "ds_t001", "clip_id": "CLIP_R3", "Series_Group_ID": "DEMON_SLAYER"}],
                "ctrl_seen_rows": [],
                "dev_unseen_rows": [],
            }
            with (
                mock.patch("scripts.anime_v3.check_wf35_phase1_lpips_gate.load_and_verify_prebuilt_wf30_splits", return_value=split_payload),
                mock.patch("scripts.anime_v3.check_wf35_phase1_lpips_gate.verify_teacher_shards_manifest", return_value={"triplet_index": {"ds_t001": {}}}),
                mock.patch("scripts.train_ifnet_anime_v3.AnimeV3FullframeCropDataset", side_effect=lambda *a, **kw: _FakeModeDS(*a, **kw)),
                mock.patch("scripts.train_ifnet_anime_v3.build_stratified_mixed_crop_schedule", return_value={0: False}),
                mock.patch("model.IFNet_AnimeV3.load_anime_v3_checkpoint", return_value=(_FakeEMAModel().eval(), {})),
                mock.patch("scripts.diag_rife_anime_anatomy._default_lpips_spatial_fn", return_value=(lambda _p, _g: lp, [])),
            ):
                verify_wf35_phase1_lpips_gate(
                    man_custom_p,
                    ckpt_custom_p,
                    tdp,
                    tdp / "out_custom_mode.json",
                    device="cpu",
                    dry_run_mock=False,
                )
            self.assertEqual(captured_modes, ["custom_sterile_mode"])

            # 5) DEFAULT_CLEAN_V3_L1_DMG_MIN & TypeError not swallowed in _extract_v3_ignore_eval_line
            with mock.patch("scripts.anime_v3.clean_mask_v2.DEFAULT_CLEAN_V3_L1_DMG_MIN", 0.1234):
                _, cfg_patched = _extract_v3_clean_mask_cfg({})
            self.assertAlmostEqual(cfg_patched["v3_l1_dmg_min"], 0.1234, places=6)
            _, cfg_default = _extract_v3_clean_mask_cfg({})
            self.assertAlmostEqual(cfg_default["v3_l1_dmg_min"], DEFAULT_CLEAN_V3_L1_DMG_MIN, places=6)

            eval_line = np.zeros((64, 64), dtype=bool)
            self.assertIsNone(_extract_v3_ignore_eval_line(pred_b, gt, eval_line, cfg_default, v3_active=False))
            with mock.patch("scripts.anime_v3.clean_mask_v2.compute_clean_mask_v2_numpy", side_effect=TypeError("boom")):
                with self.assertRaises(TypeError):
                    _extract_v3_ignore_eval_line(pred_b, gt, eval_line, cfg_default, v3_active=True)


if __name__ == "__main__":
    unittest.main()
