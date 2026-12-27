"""CPU-only tests for WF #36 Paket D (`#492`): #814/#816/wf36 gate & `scripts/eval_wf36_fresh_jjk.py`."""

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
from typing import Any, Dict, List, Mapping, Sequence, Tuple
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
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
    extra: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "schema_version": "wf35_phase1_holdout_manifest_v1",
        "step": 300,
        "holdout_mode": "g1_ds_clip_disjoint_fresh",
        "h2_holdout_slice": "fresh",
        "seed": int(seed),
        "crop_size": 64,
        "context_mode": "fullframe",
        "context_margin": 192,
        "mode": "g2_train_sterile",
        "arm": "C",
        "wf_version": "wf36",
        "clean_label_version": "v3",
        "n_rows": len(rows),
        "rows": rows,
    }
    if extra:
        body.update(dict(extra))
    body["manifest_sha256"] = _canonical_manifest_sha256(body)
    return body


def _save_gate_ckpt(
    ckpt_path: Path,
    *,
    wf_version: str = "wf36",
    clean_label_version: str = "v3",
    h2_holdout_slice: Any = "fresh",
    mode: Any = "g2_train_sterile",
    arm: Any = "C",
    sig_seed: Any = 42,
) -> None:
    import torch

    sig: Dict[str, Any] = {}
    if sig_seed is not None:
        sig["seed"] = sig_seed
    if h2_holdout_slice is not None:
        sig["h2_holdout_slice"] = h2_holdout_slice

    meta: Dict[str, Any] = {
        "wf_version": wf_version,
        "step": 300,
        "crop_size": 64,
        "context_mode": "fullframe",
        "context_margin": 192,
        "auto_stopped": False,
        "phase1_exit_gate_passed": True,
        "recipe_config": {"clean_label_version": clean_label_version},
        "signature": sig,
    }
    if mode is not None:
        meta["mode"] = mode
    if arm is not None:
        meta["arm"] = arm

    torch.save(
        {
            "schema_version": "ifnet_anime_v3_h2_v2",
            "arch": "IFNetAnimeV3",
            "metadata": meta,
            "state_dict": {"alpha_raw": torch.tensor([0.0])},
            "ema_state_dict": {"alpha_raw": torch.tensor([0.0])},
        },
        str(ckpt_path),
    )


def _make_synthetic_splits(n_ds: int = 350, n_jjk: int = 120) -> Dict[str, Any]:
    train_rows: List[Dict[str, Any]] = []
    # Keep distinct DS clips so 20% holdout > 64 clips for ho32_default + fresh_pool
    for i in range(n_ds):
        clip_idx = i
        train_rows.append(
            {
                "triplet_id": f"ds_t_{i:04d}",
                "clip_id": f"DS_CLIP_{clip_idx:03d}",
                "Series_Group_ID": "DEMON_SLAYER",
                "idx_A": 0,
                "idx_B": 1,
                "idx_C": 2,
                "x0": 0,
                "y0": 0,
                "crop_size": 32,
            }
        )
    for i in range(n_jjk):
        clip_idx = i % 100
        train_rows.append(
            {
                "triplet_id": f"jjk_t_{i:04d}",
                "clip_id": f"JJK_CLIP_{clip_idx:03d}",
                "Series_Group_ID": "JUJUTSU_KAISEN",
                "idx_A": 0,
                "idx_B": 1,
                "idx_C": 2,
                "x0": 0,
                "y0": 0,
                "crop_size": 32,
            }
        )
    dev_unseen_rows = [
        {"triplet_id": "dev_unseen_001", "clip_id": "DEV_CLIP_001", "Series_Group_ID": "AKUDAMA_DRIVE"},
        {"triplet_id": "dev_unseen_002", "clip_id": "DEV_CLIP_002", "Series_Group_ID": "SOLO_LEVELING"},
    ]
    return {
        "train_rows": train_rows,
        "ctrl_seen_rows": [],
        "dev_unseen_rows": dev_unseen_rows,
    }


def _arm_summary_dict(
    *,
    rec20_fl: float = 0.05,
    rec20_m: float = 0.02,
    rec20_full: float = 0.06,
    wrs20_fl: float = 0.01,
    wrs20_m: float = 0.005,
    wrs20_full: float = 0.01,
    mrel_fl: float = 0.02,
    mrel_m: float = 0.01,
    mrel_full: float = 0.03,
    dclean_fl: float = 0.0002,
    dclean_full: float = 0.0002,
    dclean_outside: float = 0.0001,
    mask_ext_base: float = 0.10,
    mask_ext_fin: float = 0.09,
) -> Dict[str, Any]:
    return {
        "flow_only": {
            "rec20": rec20_fl,
            "wrs20": wrs20_fl,
            "net_rec20": rec20_fl - wrs20_fl,
            "mean_rel_drop": mrel_fl,
            "dclean": dclean_fl,
        },
        "mask_only": {
            "rec20": rec20_m,
            "wrs20": wrs20_m,
            "net_rec20": rec20_m - wrs20_m,
            "mean_rel_drop": mrel_m,
            "dclean": dclean_full,
        },
        "full": {
            "rec20": rec20_full,
            "wrs20": wrs20_full,
            "net_rec20": rec20_full - wrs20_full,
            "mean_rel_drop": mrel_full,
            "dclean": dclean_full,
            "dclean_outside": dclean_outside,
            "mask_ext_dmg_base": mask_ext_base,
            "mask_ext_dmg_fin": mask_ext_fin,
        },
    }


class TestWF36GateAndFreshJJK(unittest.TestCase):
    def test_01_static_invariants_lazy_torch_and_zero_ast_assert(self) -> None:
        gate_p = REPO_ROOT / "scripts" / "anime_v3" / "check_wf35_phase1_lpips_gate.py"
        eval_p = REPO_ROOT / "scripts" / "eval_wf36_fresh_jjk.py"
        for p in (gate_p, eval_p):
            self.assertTrue(p.is_file(), f"Missing {p}")
            tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
            asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            self.assertEqual(len(asserts), 0, f"AST assert forbidden in {p}: {asserts}")

        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                (
                    "import sys; "
                    "import scripts.anime_v3.check_wf35_phase1_lpips_gate as g; "
                    "import scripts.eval_wf36_fresh_jjk as e; "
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

    def test_02_check_wf35_gate_minors_814_816_and_wf35_wf36_support(self) -> None:
        from scripts.anime_v3.check_wf35_phase1_lpips_gate import (
            load_and_verify_gate_checkpoint_metadata,
            verify_wf35_phase1_lpips_gate,
        )

        rows = [
            {"index": 0, "triplet_id": "ds_t001", "clip_id": "CLIP_001", "crop_mode": "damage", "inner_box": [0, 0, 64, 64]}
        ]
        gt = np.full((64, 64, 3), 0.92, dtype=np.float32)
        gt[32, :, :] = 0.08
        pred_b = gt.copy()
        pred_b[:24, :32, :] = 0.15
        lp = np.zeros((64, 64), dtype=np.float32)
        lp[:24, :32] = 0.65
        g_good = np.full((64, 64), 0.05, dtype=np.float32)
        g_good[:24, :32] = 0.92
        mock_s = [{"triplet_id": "ds_t001", "pred_base": pred_b, "gt": gt, "lpips_map": lp, "gate_prob": g_good}]

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # 1) wf35+wf35 & wf36+wf36 both pass require_wf35_fresh=True
            for wfv in ("wf35", "wf36"):
                man = _make_manifest(rows, extra={"wf_version": wfv})
                man_p = tdp / f"man_{wfv}.json"
                man_p.write_text(json.dumps(man), encoding="utf-8")
                ckpt_p = tdp / f"ckpt_{wfv}.pt"
                _save_gate_ckpt(ckpt_p, wf_version=wfv)
                res = verify_wf35_phase1_lpips_gate(
                    man_p,
                    ckpt_p,
                    tdp,
                    tdp / f"out_{wfv}.json",
                    device="cpu",
                    dry_run_mock=True,
                    mock_samples=mock_s,
                    require_wf35_fresh=True,
                )
                self.assertTrue(res["passed"])

            # Cross-mismatch wf35 vs wf36 -> fail-closed
            man35 = _make_manifest(rows, extra={"wf_version": "wf35"})
            ckpt36_p = tdp / "ckpt36.pt"
            _save_gate_ckpt(ckpt36_p, wf_version="wf36")
            with self.assertRaises(ValueError):
                load_and_verify_gate_checkpoint_metadata(ckpt36_p, manifest=man35, require_wf35_fresh=True)

            # Unsupported wf34 / wf37 -> fail-closed
            for bad_wf in ("wf34", "wf37"):
                m_bad = _make_manifest(rows, extra={"wf_version": bad_wf})
                c_bad_p = tdp / f"ckpt_{bad_wf}.pt"
                _save_gate_ckpt(c_bad_p, wf_version=bad_wf)
                with self.assertRaises(ValueError):
                    load_and_verify_gate_checkpoint_metadata(c_bad_p, manifest=m_bad, require_wf35_fresh=True)

            # 2) #814: require_wf35_fresh=True rejects missing/empty mode or arm in manifest OR ckpt
            for man_over, ckpt_over in (
                ({"mode": ""}, {}),
                ({"mode": None}, {}),
                ({"arm": ""}, {}),
                ({"arm": None}, {}),
                ({}, {"mode": ""}),
                ({}, {"mode": None}),
                ({}, {"arm": ""}),
                ({}, {"arm": None}),
            ):
                m_814 = _make_manifest(rows, extra=man_over)
                c_814_p = tdp / f"c814_{len(os.listdir(tdp))}.pt"
                _save_gate_ckpt(c_814_p, **ckpt_over)
                with self.assertRaises(ValueError):
                    load_and_verify_gate_checkpoint_metadata(c_814_p, manifest=m_814, require_wf35_fresh=True)

            # 3) #816: non-mock path fails closed when manifest lacks non-empty mode
            import torch
            import torch.nn as nn

            class _DummyDS:
                def __init__(self, rows_in, **kwargs: Any) -> None:
                    self.rows_in = list(rows_in)

                def set_crop_mode_schedule(self, s: Any) -> None:
                    pass

                def __len__(self) -> int:
                    return len(self.rows_in)

                def __getitem__(self, idx: int) -> Dict[str, Any]:
                    return {
                        "img0": torch.zeros((3, 128, 128), dtype=torch.float32),
                        "img1": torch.zeros((3, 128, 128), dtype=torch.float32),
                        "gt": torch.zeros((3, 64, 64), dtype=torch.float32),
                        "inner_box": torch.tensor([0, 0, 64, 64], dtype=torch.int64),
                    }

            (tdp / "splits").mkdir()
            (tdp / "train_fullframe_png").mkdir()
            (tdp / "teacher").mkdir()
            (tdp / "teacher" / "teacher_shards_manifest.json").write_text("{}", encoding="utf-8")

            for bad_mode in ("", "   ", None):
                man_816 = _make_manifest(rows, extra={"mode": bad_mode})
                man_816_p = tdp / f"man_816_{len(os.listdir(tdp))}.json"
                man_816_p.write_text(json.dumps(man_816), encoding="utf-8")
                ckpt_816_p = tdp / f"ckpt_816_{len(os.listdir(tdp))}.pt"
                _save_gate_ckpt(ckpt_816_p, mode="g2_train_sterile")
                split_payload = {
                    "train_rows": [{"triplet_id": "ds_t001", "clip_id": "CLIP_001", "Series_Group_ID": "DEMON_SLAYER"}],
                    "ctrl_seen_rows": [],
                    "dev_unseen_rows": [],
                }
                with (
                    mock.patch("scripts.anime_v3.check_wf35_phase1_lpips_gate.load_and_verify_prebuilt_wf30_splits", return_value=split_payload),
                    mock.patch("scripts.anime_v3.check_wf35_phase1_lpips_gate.verify_teacher_shards_manifest", return_value={"triplet_index": {"ds_t001": {}}}),
                    mock.patch("scripts.train_ifnet_anime_v3.AnimeV3FullframeCropDataset", side_effect=lambda *a, **kw: _DummyDS(*a, **kw)),
                    mock.patch("scripts.train_ifnet_anime_v3.build_stratified_mixed_crop_schedule", return_value={0: False}),
                    mock.patch("model.IFNet_AnimeV3.load_anime_v3_checkpoint", return_value=(nn.Module(), {})),
                ):
                    with self.assertRaisesRegex(ValueError, "mode"):
                        verify_wf35_phase1_lpips_gate(
                            man_816_p,
                            ckpt_816_p,
                            tdp,
                            tdp / "out_816.json",
                            device="cpu",
                            dry_run_mock=False,
                            lpips_spatial_fn=lambda _p, _g: lp,
                        )

    def test_03_deterministic_jjk_quarantine_and_zero_overlap(self) -> None:
        from scripts.eval_wf36_fresh_jjk import (
            PINNED_WF35_DIAG_JJK24_CLIPS,
            PINNED_WF35_DIAG_JJK24_SHA256,
            PINNED_WF36_QUARANTINE_JJK64_CLIPS,
            PINNED_WF36_QUARANTINE_JJK64_SHA256,
            _clips_list_sha256,
            compute_ds_ho_fresh32_rows,
            compute_quarantine_and_fresh_jjk_rows,
        )

        self.assertEqual(len(PINNED_WF35_DIAG_JJK24_CLIPS), 24)
        self.assertEqual(_clips_list_sha256(PINNED_WF35_DIAG_JJK24_CLIPS), PINNED_WF35_DIAG_JJK24_SHA256)
        self.assertEqual(len(PINNED_WF36_QUARANTINE_JJK64_CLIPS), 64)
        self.assertEqual(_clips_list_sha256(PINNED_WF36_QUARANTINE_JJK64_CLIPS), PINNED_WF36_QUARANTINE_JJK64_SHA256)

        splits = _make_synthetic_splits(n_ds=350, n_jjk=120)
        # Synthetic splits fail-closed when enforce_pinned_quarantine=True (default)
        with self.assertRaises(ValueError):
            compute_quarantine_and_fresh_jjk_rows(splits["train_rows"], seed=42, target_n=32)

        q1 = compute_quarantine_and_fresh_jjk_rows(
            splits["train_rows"], seed=42, target_n=32, enforce_pinned_quarantine=False
        )
        q2 = compute_quarantine_and_fresh_jjk_rows(
            splits["train_rows"], seed=42, target_n=32, enforce_pinned_quarantine=False
        )
        self.assertEqual([r["triplet_id"] for r in q1["selected_rows"]], [r["triplet_id"] for r in q2["selected_rows"]])
        self.assertEqual(q1["overlap_count"], 0)
        self.assertEqual(len(q1["selected_rows"]), 32)
        self.assertEqual(set(q1["selected_clips"]) & set(q1["quarantine_clips"]), set())
        self.assertTrue(set(PINNED_WF36_QUARANTINE_JJK64_CLIPS).issubset(set(q1["quarantine_clips"])))
        self.assertFalse(q1["quarantine_verified_pinned"])

        ds_res = compute_ds_ho_fresh32_rows(splits["train_rows"], seed=42, target_n=16)
        self.assertTrue(all(str(r["Series_Group_ID"]).upper() == "DEMON_SLAYER" for r in ds_res["selected_rows"]))

        # Verify exact counts & pinned SHA on real WF30 splits if present on disk (read-only)
        real_splits = REPO_ROOT / "09_WORK_WF30" / "data_v3"
        if (real_splits / "wf30_split_audit.json").is_file():
            from scripts.anime_v3.splits_and_teacher import load_and_verify_prebuilt_wf30_splits

            sp_real = load_and_verify_prebuilt_wf30_splits(real_splits, enforce_exact_counts=True, require_frame_hashes_checked=True)
            real_q = compute_quarantine_and_fresh_jjk_rows(
                sp_real["train_rows"], seed=42, target_n=32, enforce_pinned_quarantine=True
            )
            self.assertEqual(len(real_q["quarantine_clips"]), 64)
            self.assertEqual(real_q["quarantine_sha256"], PINNED_WF36_QUARANTINE_JJK64_SHA256)
            self.assertTrue(real_q["quarantine_verified_pinned"])
            self.assertEqual(len(real_q["clean_pool_rows"]), 621)
            self.assertEqual(len(real_q["clean_pool_clips"]), 286)
            self.assertEqual(len(real_q["selected_rows"]), 32)
            self.assertEqual(len(real_q["selected_clips"]), 32)
            self.assertEqual(real_q["overlap_count"], 0)

    def test_04_selection_rules_all_branches_including_m_sole_intrinsic_and_tie_and_wrs20(self) -> None:
        from scripts.eval_wf36_fresh_jjk import select_winner_arm_f_vs_m

        # 1) Both fail basic -> HARD_STOP
        f_bad = _arm_summary_dict(rec20_fl=0.010)
        m_bad = _arm_summary_dict(dclean_full=0.002)
        r1 = select_winner_arm_f_vs_m(f_bad, m_bad)
        self.assertEqual(r1["winner"], "HARD_STOP")

        # 2) M sole-qualifier passes basic BUT fails intrinsic -> HARD_STOP (critical WF36 invariant!)
        for bad_m_intrinsic in (
            {"rec20_m": 0.005, "wrs20_m": 0.005},  # net_rec20_mask_only == 0.0 <= 0
            {"mrel_m": 0.0},  # mean_rel_drop_mask_only == 0.0 <= 0
            {"mask_ext_base": 0.10, "mask_ext_fin": 0.1001},  # mask_ext_dmg_fin > base
        ):
            m_sole_bad = _arm_summary_dict(rec20_full=0.08, mrel_full=0.05, **bad_m_intrinsic)
            r2 = select_winner_arm_f_vs_m(f_bad, m_sole_bad)
            self.assertEqual(r2["winner"], "HARD_STOP", f"Expected HARD_STOP for {bad_m_intrinsic}, got {r2}")

        # 3) M sole-qualifier passes basic + intrinsic -> arm_m
        m_sole_good = _arm_summary_dict(rec20_full=0.04, mrel_full=0.02, rec20_m=0.02, wrs20_m=0.005, mrel_m=0.01, mask_ext_base=0.10, mask_ext_fin=0.095)
        self.assertEqual(select_winner_arm_f_vs_m(f_bad, m_sole_good)["winner"], "arm_m")

        # 4) F passes basic, M fails intrinsic -> arm_f
        f_good = _arm_summary_dict(rec20_full=0.05, wrs20_full=0.01, mrel_full=0.02)
        m_bad_intr = _arm_summary_dict(rec20_full=0.09, mrel_full=0.05, mask_ext_base=0.10, mask_ext_fin=0.12)
        self.assertEqual(select_winner_arm_f_vs_m(f_good, m_bad_intr)["winner"], "arm_f")

        # 5) Both pass, M strictly beats F within wrs20 <= F+0.01 -> arm_m
        m_wins = _arm_summary_dict(rec20_full=0.07, wrs20_full=0.02, mrel_full=0.03)  # net 0.05 > 0.04, wrs 0.02 <= 0.01+0.01
        self.assertEqual(select_winner_arm_f_vs_m(f_good, m_wins)["winner"], "arm_m")

        # 6) Both pass, exact tie -> arm_f
        m_tie_net = _arm_summary_dict(rec20_full=0.05, wrs20_full=0.01, mrel_full=0.03)  # net 0.04 == 0.04
        self.assertEqual(select_winner_arm_f_vs_m(f_good, m_tie_net)["winner"], "arm_f")
        m_tie_mrel = _arm_summary_dict(rec20_full=0.07, wrs20_full=0.01, mrel_full=0.02)  # mrel 0.02 == 0.02
        self.assertEqual(select_winner_arm_f_vs_m(f_good, m_tie_mrel)["winner"], "arm_f")

        # 7) Both pass, M exceeds wrs20 limit (> F + 0.01) -> arm_f
        m_wrs_over = _arm_summary_dict(rec20_full=0.08, wrs20_full=0.021, mrel_full=0.04)  # net 0.059 > 0.04, but 0.021 > 0.02
        self.assertEqual(select_winner_arm_f_vs_m(f_good, m_wrs_over)["winner"], "arm_f")

        # 8) NaN in M -> fail-closed
        m_nan = _arm_summary_dict(rec20_full=float("nan"))
        self.assertEqual(select_winner_arm_f_vs_m(f_good, m_nan)["winner"], "arm_f")
        self.assertEqual(select_winner_arm_f_vs_m(f_bad, m_nan)["winner"], "HARD_STOP")

    def test_05_mock_e2e_select_ds_and_eval_fresh_jjk_once_and_guards(self) -> None:
        import torch
        import torch.nn as nn
        from scripts.eval_wf36_fresh_jjk import main, run_eval_fresh_jjk_once, run_select_ds_ho_fresh32

        splits = _make_synthetic_splits(n_ds=350, n_jjk=120)

        class _MockRIFE(nn.Module):
            def __init__(
                self,
                shift_px: float,
                mask_val: float,
                rec_bias: float,
                *,
                enable_gated_twin_mask: bool = False,
            ) -> None:
                super().__init__()
                self.shift_px = float(shift_px)
                self.mask_val = float(mask_val)
                self.rec_bias = float(rec_bias)
                self.enable_gated_twin_mask = bool(enable_gated_twin_mask)

            def forward(self, x: torch.Tensor, timestep: float = 0.5, orig_hw: Tuple[int, int] | None = None, return_aux: bool = False):
                b, _, h, w = x.shape
                oh, ow = orig_hw if orig_hw is not None else (h, w)
                img0 = x[:, :3, :oh, :ow]
                img1 = x[:, 3:6, :oh, :ow]
                # Damaged zone: top half [0:oh//2, :]. Cleaner blend if rec_bias > 0
                w0 = img0.clone()
                w1 = img1.clone()
                if self.rec_bias > 0:
                    w0[:, :, : oh // 2, :] = 0.85
                    w1[:, :, : oh // 2, :] = 0.85
                mask = torch.full((b, 1, oh, ow), self.mask_val, dtype=torch.float32, device=x.device)
                pred = w0 * mask + w1 * (1.0 - mask)
                flow_final = torch.full((b, 4, oh, ow), self.shift_px, dtype=torch.float32, device=x.device)
                aux = {
                    "pred": pred,
                    "w0_final": w0,
                    "w1_final": w1,
                    "mask_final": mask,
                    "flow_final": flow_final,
                    "gate_prob": torch.full((b, 1, oh, ow), 0.8 if self.rec_bias > 0 else 0.0, dtype=torch.float32),
                }
                return None, None, None, aux

        def _mock_decode(tid: str, _cache: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            # Clean bottom half identical (0.90), damaged top half differs in img0/img1 vs gt (0.90)
            gt = np.full((32, 32, 3), 230, dtype=np.uint8)
            gt[18, :, :] = 20  # thin clean line
            a = gt.copy()
            c = gt.copy()
            a[:16, :, :] = 40
            c[:16, :, :] = 160
            return a, gt, c

        def _mock_lpips(pred_hwc: np.ndarray, gt_hwc: np.ndarray) -> np.ndarray:
            return np.mean(np.abs(pred_hwc - gt_hwc), axis=2).astype(np.float32) * 1.2

        base_m = _MockRIFE(0.0, 0.5, 0.0, enable_gated_twin_mask=False)
        arm_f_m = _MockRIFE(0.1, 0.5, 0.0, enable_gated_twin_mask=False)
        arm_m_m = _MockRIFE(0.1, 0.06, 1.0, enable_gated_twin_mask=True)

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            f_ckpt = tdp / "arm_f.pt"
            m_ckpt = tdp / "arm_m.pt"
            _save_gate_ckpt(f_ckpt, arm="F")
            _save_gate_ckpt(m_ckpt, arm="M")

            def _loader(ckpt_p: Path | str, **_kw: Any) -> Tuple[nn.Module, Dict[str, Any]]:
                name = Path(ckpt_p).name
                if "arm_m" in name:
                    return arm_m_m, {}
                return arm_f_m, {}

            sel_out = tdp / "select_ds.json"
            sel_res = run_select_ds_ho_fresh32(
                arm_f_ckpt=f_ckpt,
                arm_m_ckpt=m_ckpt,
                out_json=sel_out,
                device="cpu",
                dry_run_mock=True,
                n_boot=50,
                splits_data=splits,
                png_cache={},
                base_model=base_m,
                model_loader_fn=_loader,
                decode_fn=_mock_decode,
                lpips_spatial_fn=_mock_lpips,
            )
            self.assertEqual(sel_res["dev_unseen_frames_decoded"], 0)
            self.assertEqual(sel_res["jjk_frames_decoded"], 0)
            self.assertTrue(sel_res["dry_run_mock"])
            self.assertEqual(len(sel_res["script_sha256"]), 64)
            self.assertEqual(sel_res["winner"], "arm_m")
            self.assertIn("r08", sel_res["arms"]["arm_m"]["full"]["dclean_rings"])
            self.assertIn("r832", sel_res["arms"]["arm_m"]["full"]["dclean_rings"])
            self.assertIn("far32", sel_res["arms"]["arm_m"]["full"]["dclean_rings"])

            # eval_fresh_jjk_once passes with winner arm_m & matching selection_json
            jjk_dir = tdp / "run_ok"
            jjk_out = jjk_dir / "fresh_jjk.json"
            jjk_res = run_eval_fresh_jjk_once(
                winner_ckpt=m_ckpt,
                winner_arm="arm_m",
                out_json=jjk_out,
                selection_json=sel_out,
                device="cpu",
                dry_run_mock=True,
                enforce_pinned_quarantine=False,
                n_boot=50,
                splits_data=splits,
                png_cache={},
                base_model=base_m,
                model_loader_fn=_loader,
                decode_fn=_mock_decode,
                lpips_spatial_fn=_mock_lpips,
            )
            self.assertTrue((jjk_dir / ".wf36_fresh_jjk_once.sentinel").is_file())
            self.assertEqual(jjk_res["n_triplets"], 32)
            self.assertEqual(jjk_res["n_unique_clips"], 32)
            self.assertEqual(jjk_res["quarantine_overlap_count"], 0)
            self.assertEqual(len(jjk_res["quarantine_sha256"]), 64)
            self.assertFalse(jjk_res["quarantine_verified_pinned"])
            self.assertEqual(jjk_res["dev_unseen_frames_decoded"], 0)
            self.assertTrue(jjk_res["gates_1_to_4"]["passed"])
            self.assertTrue(jjk_res["anti_goodhart"]["passed"])
            self.assertIn("diag_rec20_ci95_lo", jjk_res["anti_goodhart"])
            self.assertNotIn("rec20_ci95_lo_gt_0", jjk_res["anti_goodhart"])
            self.assertIn("ci95_lo", jjk_res["metrics"]["full"]["rec20_ci95"])
            self.assertIn("r08", jjk_res["metrics"]["full"]["dclean_rings"])
            self.assertIn("r832", jjk_res["metrics"]["full"]["dclean_rings"])
            self.assertIn("far32", jjk_res["metrics"]["full"]["dclean_rings"])

            # Reject mismatched --winner-arm against --selection-json (no sentinel created)
            mis_dir = tdp / "run_mismatch"
            with self.assertRaises(ValueError):
                run_eval_fresh_jjk_once(
                    winner_ckpt=f_ckpt,
                    winner_arm="arm_f",
                    out_json=mis_dir / "bad_mismatch.json",
                    selection_json=sel_out,
                    device="cpu",
                    dry_run_mock=True,
                    enforce_pinned_quarantine=False,
                    n_boot=20,
                    splits_data=splits,
                    png_cache={},
                    base_model=base_m,
                    model_loader_fn=_loader,
                    decode_fn=_mock_decode,
                    lpips_spatial_fn=_mock_lpips,
                )
            self.assertFalse((mis_dir / ".wf36_fresh_jjk_once.sentinel").exists())

            # Reject HARD_STOP selection_json
            hs_json = tdp / "hs.json"
            hs_payload = dict(sel_res)
            hs_payload["winner"] = "HARD_STOP"
            hs_json.write_text(json.dumps(hs_payload), encoding="utf-8")
            hs_dir = tdp / "run_hs"
            with self.assertRaises(ValueError):
                run_eval_fresh_jjk_once(
                    winner_ckpt=m_ckpt,
                    winner_arm="arm_m",
                    out_json=hs_dir / "bad_hs.json",
                    selection_json=hs_json,
                    device="cpu",
                    dry_run_mock=True,
                    enforce_pinned_quarantine=False,
                    n_boot=20,
                    splits_data=splits,
                    png_cache={},
                    base_model=base_m,
                    model_loader_fn=_loader,
                    decode_fn=_mock_decode,
                    lpips_spatial_fn=_mock_lpips,
                )
            self.assertFalse((hs_dir / ".wf36_fresh_jjk_once.sentinel").exists())

            # CLI rejects missing --selection-json in eval_fresh_jjk_once
            with self.assertRaisesRegex(ValueError, "selection-json"):
                main(
                    [
                        "--mode",
                        "eval_fresh_jjk_once",
                        "--winner-ckpt",
                        str(m_ckpt),
                        "--winner-arm",
                        "arm_m",
                        "--out-json",
                        str(tdp / "cli_no_sel" / "out.json"),
                    ]
                )

            # CLI rejects dual checkpoints in eval_fresh_jjk_once
            with self.assertRaisesRegex(ValueError, "arm-f-ckpt"):
                main(
                    [
                        "--mode",
                        "eval_fresh_jjk_once",
                        "--winner-ckpt",
                        str(m_ckpt),
                        "--winner-arm",
                        "arm_m",
                        "--arm-f-ckpt",
                        str(f_ckpt),
                        "--selection-json",
                        str(sel_out),
                        "--out-json",
                        str(tdp / "cli_bad.json"),
                    ]
                )

            # SterileEvalGuard blocks dev_unseen row before decode
            from scripts.eval_wf32_sterile import SterileEvalGuard

            guard = SterileEvalGuard(
                forbidden_triplet_ids=["dev_unseen_001"],
                forbidden_clip_ids=["DEV_CLIP_001"],
            )
            with self.assertRaises(RuntimeError):
                guard.assert_row_allowed(splits["dev_unseen_rows"][0], context="unit_test")
            self.assertEqual(guard.allowed_frames_decoded, 0)

    def test_06_real_loader_path_gate2_fl_parity_and_lpips_only_cleanup(self) -> None:
        import torch
        from model.IFNet_AnimeV3 import build_ifnet_anime_v3, save_anime_v3_checkpoint
        from scripts.eval_wf36_fresh_jjk import (
            _load_real_models_and_cache,
            evaluate_fresh_jjk_gates_and_anti_goodhart,
            run_select_ds_ho_fresh32,
        )

        # 1) Gate 2 parity: uses flow_only ci95_lo (not full), while exposing full ci95_lo as diagnostic
        def _full_arm_for_gates(fl_cln_lo: float, fu_cln_lo: float) -> Dict[str, Any]:
            d = _arm_summary_dict()
            d["flow_only"]["clean_line_f1_delta"] = {"mean": fl_cln_lo, "ci95_lo": fl_cln_lo, "ci95_hi": fl_cln_lo}
            d["full"]["clean_line_f1_delta"] = {"mean": fu_cln_lo, "ci95_lo": fu_cln_lo, "ci95_hi": fu_cln_lo}
            d["full"]["all_line_f1_delta"] = {"mean": 0.01, "ci95_lo": 0.005, "ci95_hi": 0.015}
            d["full"]["rec20_ci95"] = {"mean": 0.06, "ci95_lo": 0.02, "ci95_hi": 0.10}
            return d

        g_a, _ = evaluate_fresh_jjk_gates_and_anti_goodhart(_full_arm_for_gates(0.001, -0.50), winner_arm="arm_f")
        self.assertTrue(g_a["gate2_clean_linef1"])
        self.assertAlmostEqual(g_a["gate2_diag_full_clean_linef1_ci95_lo"], -0.50, places=6)

        g_b, _ = evaluate_fresh_jjk_gates_and_anti_goodhart(_full_arm_for_gates(-0.50, 0.01), winner_arm="arm_f")
        self.assertFalse(g_b["gate2_clean_linef1"])
        self.assertAlmostEqual(g_b["gate2_diag_full_clean_linef1_ci95_lo"], 0.01, places=6)

        # 2) Real loader path (base_model=None, model_loader_fn=None) with real saved IFNetAnimeV3 checkpoints
        torch.manual_seed(3606)
        splits = _make_synthetic_splits(n_ds=80, n_jjk=40)
        m_f = build_ifnet_anime_v3(
            enable_gated_residual_flow=True,
            gate_base_ch=8,
            gate_arch_version="v2",
            enable_gated_twin_mask=False,
            device="cpu",
        ).eval()
        m_m = build_ifnet_anime_v3(
            enable_gated_residual_flow=True,
            gate_base_ch=8,
            gate_arch_version="v2",
            enable_gated_twin_mask=True,
            device="cpu",
        ).eval()
        m_m.load_state_dict(m_f.state_dict(), strict=True)

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            f_ckpt = tdp / "ema_arm_f.pt"
            m_ckpt = tdp / "ema_arm_m.pt"
            save_anime_v3_checkpoint(
                m_f,
                f_ckpt,
                metadata={"mode": "g2_train_sterile", "arm": "F", "wf_version": "wf36", "step": 1050},
                ema_state_dict=m_f.state_dict(),
            )
            save_anime_v3_checkpoint(
                m_m,
                m_ckpt,
                metadata={"mode": "g2_train_sterile", "arm": "M", "wf_version": "wf36", "step": 1050},
                ema_state_dict=m_m.state_dict(),
            )

            # Verify _load_real_models_and_cache non-mock LPIPS path uses _default_lpips_spatial_fn (not build_precheck_models)
            fake_refs: List[Any] = ["fake_vgg_ref"]
            fake_lp_fn = lambda p_hwc, g_hwc: np.mean(np.abs(p_hwc - g_hwc), axis=2).astype(np.float32)

            def _mock_decode_small(tid: str, _cache: Mapping[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
                h, w = 128, 128
                i0 = np.full((h, w, 3), 180, dtype=np.uint8)
                i1 = np.full((h, w, 3), 180, dtype=np.uint8)
                gt = np.full((h, w, 3), 180, dtype=np.uint8)
                gt[32:48, 32:48, :] = 30
                return i0, i1, gt

            # Run full select_ds_ho_fresh32 with base_model=None, model_loader_fn=None (real loader!)
            # Using 2 rows via compute_ds_ho_fresh32_rows patch to keep CPU test fast while exercising full real loader & cleanup
            small_ds_rows = splits["train_rows"][:2]
            with (
                mock.patch(
                    "scripts.eval_wf36_fresh_jjk.compute_ds_ho_fresh32_rows",
                    return_value={
                        "selected_rows": small_ds_rows,
                        "selected_clips": [r["clip_id"] for r in small_ds_rows],
                    },
                ),
                mock.patch(
                    "scripts.diag_rife_anime_anatomy._default_lpips_spatial_fn",
                    return_value=(fake_lp_fn, fake_refs),
                ) as mock_lp_loader,
                mock.patch(
                    "scripts.train_ifnet_anime_v3._resolve_and_verify_backbone_ckpt",
                    return_value=None,
                ),
            ):
                # dry_run_mock=True exercises real build_ifnet_anime_v3 + real load_anime_v3_checkpoint without needing flownet.pkl
                res = run_select_ds_ho_fresh32(
                    arm_f_ckpt=f_ckpt,
                    arm_m_ckpt=m_ckpt,
                    out_json=tdp / "real_loader_select.json",
                    device="cpu",
                    dry_run_mock=True,
                    n_boot=10,
                    splits_data=splits,
                    png_cache={},
                    base_model=None,
                    model_loader_fn=None,
                    decode_fn=_mock_decode_small,
                    lpips_spatial_fn=None,
                )
                self.assertEqual(res["n_triplets"], 2)
                self.assertEqual(res["dev_unseen_frames_decoded"], 0)
                self.assertEqual(res["jjk_frames_decoded"], 0)
                mock_lp_loader.assert_not_called()

            # Also test non-mock _load_real_models_and_cache invokes _default_lpips_spatial_fn & returns lpips_refs
            with (
                mock.patch(
                    "scripts.diag_rife_anime_anatomy._default_lpips_spatial_fn",
                    return_value=(fake_lp_fn, fake_refs),
                ) as mock_lp_loader2,
                mock.patch(
                    "scripts.train_ifnet_anime_v3._resolve_and_verify_backbone_ckpt",
                    return_value=REPO_ROOT / "06_CHECKPOINTS" / "pretrained" / "flownet.pkl"
                    if (REPO_ROOT / "06_CHECKPOINTS" / "pretrained" / "flownet.pkl").is_file()
                    else None,
                ),
            ):
                if (REPO_ROOT / "06_CHECKPOINTS" / "pretrained" / "flownet.pkl").is_file():
                    _, eff_b, cands, _, bb_sha, _, got_refs = _load_real_models_and_cache(
                        rows=small_ds_rows,
                        ckpt_map={"arm_f": f_ckpt},
                        device="cpu",
                        dry_run_mock=False,
                        data_root=None,
                        backbone_ckpt=None,
                        train_fullframe_dir=None,
                        png_cache={},
                        base_model=None,
                        model_loader_fn=None,
                        lpips_spatial_fn=None,
                    )
                    self.assertIsNotNone(bb_sha)
                    self.assertFalse(eff_b.training)
                    self.assertFalse(cands["arm_f"].training)
                    self.assertIs(got_refs, fake_refs)
                    mock_lp_loader2.assert_called_once()

    def test_07_rev2_hardening_817_818_819_824_825(self) -> None:
        import torch.nn as nn
        from scripts.eval_wf32_sterile import get_evaluator_sha256
        from scripts.eval_wf36_fresh_jjk import (
            EVAL_WF36_SCHEMA_VERSION,
            FRESH_JJK_ONCE_SENTINEL_NAME,
            _load_real_models_and_cache,
            _script_sha256,
            _sha256_file,
            evaluate_fresh_jjk_gates_and_anti_goodhart,
            run_eval_fresh_jjk_once,
            run_select_ds_ho_fresh32,
            select_winner_arm_f_vs_m,
        )

        # --- #825: plan §4 alignment ---
        # 1) rec20_ci95_lo <= 0 is diagnostic only, must NOT fail anti_goodhart["passed"]
        arm_neg_ci = _arm_summary_dict()
        arm_neg_ci["flow_only"]["clean_line_f1_delta"] = {"mean": 0.005, "ci95_lo": 0.001, "ci95_hi": 0.01}
        arm_neg_ci["full"]["clean_line_f1_delta"] = {"mean": 0.005, "ci95_lo": 0.001, "ci95_hi": 0.01}
        arm_neg_ci["full"]["all_line_f1_delta"] = {"mean": 0.01, "ci95_lo": 0.005, "ci95_hi": 0.015}
        arm_neg_ci["full"]["rec20_ci95"] = {"mean": 0.06, "ci95_lo": -0.05, "ci95_hi": 0.15}
        _, ag = evaluate_fresh_jjk_gates_and_anti_goodhart(arm_neg_ci, winner_arm="arm_f")
        self.assertTrue(ag["passed"])
        self.assertNotIn("rec20_ci95_lo_gt_0", ag)
        self.assertAlmostEqual(ag["diag_rec20_ci95_lo"], -0.05, places=6)

        # 2) dclean_flow_only / dclean_outside > 0.001 must NOT fail DS qualification,
        #    while Gate 4 on Fresh-JJK STILL fails them.
        f_hi_diag = _arm_summary_dict(dclean_fl=0.05, dclean_outside=0.05, dclean_full=0.0002)
        m_bad = _arm_summary_dict(dclean_full=0.05)
        sel_825 = select_winner_arm_f_vs_m(f_hi_diag, m_bad)
        self.assertTrue(sel_825["f_basic_ok"])
        self.assertEqual(sel_825["winner"], "arm_f")

        f_hi_diag["flow_only"]["clean_line_f1_delta"] = {"mean": 0.005, "ci95_lo": 0.001, "ci95_hi": 0.01}
        f_hi_diag["full"]["clean_line_f1_delta"] = {"mean": 0.005, "ci95_lo": 0.001, "ci95_hi": 0.01}
        f_hi_diag["full"]["all_line_f1_delta"] = {"mean": 0.01, "ci95_lo": 0.005, "ci95_hi": 0.015}
        f_hi_diag["full"]["rec20_ci95"] = {"mean": 0.06, "ci95_lo": 0.01, "ci95_hi": 0.10}
        g_825, _ = evaluate_fresh_jjk_gates_and_anti_goodhart(f_hi_diag, winner_arm="arm_f")
        self.assertFalse(g_825["gate4_dclean"])
        self.assertFalse(g_825["passed"])

        # --- #817, #818, #819, #824 ---
        class _DummyArmModel(nn.Module):
            def __init__(self, twin_val: Any = None, *, has_attr: bool = True) -> None:
                super().__init__()
                if has_attr:
                    self.enable_gated_twin_mask = twin_val

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            f_ckpt = tdp / "arm_f.pt"
            m_ckpt = tdp / "arm_m.pt"
            dup_ckpt = tdp / "arm_m_dup.pt"
            _save_gate_ckpt(f_ckpt, arm="F")
            _save_gate_ckpt(m_ckpt, arm="M")
            dup_ckpt.write_bytes(f_ckpt.read_bytes())

            # #824a: same path or identical SHA rejected in run_select_ds_ho_fresh32
            with self.assertRaisesRegex(ValueError, "path yang sama"):
                run_select_ds_ho_fresh32(
                    arm_f_ckpt=f_ckpt,
                    arm_m_ckpt=f_ckpt,
                    out_json=tdp / "same_path.json",
                    dry_run_mock=True,
                    splits_data=_make_synthetic_splits(n_ds=80, n_jjk=40),
                )
            with self.assertRaisesRegex(ValueError, "SHA-256 identik"):
                run_select_ds_ho_fresh32(
                    arm_f_ckpt=f_ckpt,
                    arm_m_ckpt=dup_ckpt,
                    out_json=tdp / "same_sha.json",
                    dry_run_mock=True,
                    splits_data=_make_synthetic_splits(n_ds=80, n_jjk=40),
                )

            # #824b: _load_real_models_and_cache enforces strict bool enable_gated_twin_mask == (arm == "arm_m")
            for arm_name, bad_mdl in (
                ("arm_f", _DummyArmModel(True)),
                ("arm_m", _DummyArmModel(False)),
                ("arm_f", _DummyArmModel(has_attr=False)),
                ("arm_m", _DummyArmModel(1)),
                ("arm_f", _DummyArmModel(0)),
            ):
                with self.assertRaisesRegex(ValueError, "enable_gated_twin_mask"):
                    _load_real_models_and_cache(
                        rows=[],
                        ckpt_map={arm_name: f_ckpt if arm_name == "arm_f" else m_ckpt},
                        device="cpu",
                        dry_run_mock=True,
                        data_root=None,
                        backbone_ckpt=None,
                        train_fullframe_dir=None,
                        png_cache={},
                        base_model=_DummyArmModel(False),
                        model_loader_fn=lambda _p, _m=bad_mdl, **_kw: (_m, {}),
                        lpips_spatial_fn=lambda p, g: np.zeros(p.shape[:2], dtype=np.float32),
                    )

            # Build valid selection_json base for #817/#818/#819/#826/#827 tests
            m_sha = _sha256_file(m_ckpt)
            f_sha = _sha256_file(f_ckpt)
            valid_arms = {
                "arm_f": _arm_summary_dict(rec20_full=0.05, wrs20_full=0.01, mrel_full=0.02),
                "arm_m": _arm_summary_dict(rec20_full=0.08, wrs20_full=0.01, mrel_full=0.04),
            }
            valid_selection = select_winner_arm_f_vs_m(valid_arms["arm_f"], valid_arms["arm_m"])
            self.assertEqual(valid_selection["winner"], "arm_m")
            valid_sel: Dict[str, Any] = {
                "schema_version": EVAL_WF36_SCHEMA_VERSION,
                "mode": "select_ds_ho_fresh32",
                "evaluator_sha256": get_evaluator_sha256(),
                "script_sha256": _script_sha256(),
                "dry_run_mock": False,
                "dev_unseen_frames_decoded": 0,
                "jjk_frames_decoded": 0,
                "arms": valid_arms,
                "selection": valid_selection,
                "winner": "arm_m",
                "winner_ckpt_sha256": m_sha,
                "checkpoints": {
                    "arm_f": {"path": str(f_ckpt), "sha256": f_sha},
                    "arm_m": {"path": str(m_ckpt), "sha256": m_sha},
                },
            }
            valid_sel_mock: Dict[str, Any] = {**valid_sel, "dry_run_mock": True}
            synth_splits = _make_synthetic_splits(n_ds=350, n_jjk=120)
            mock_fixtures: Dict[str, Any] = {
                "splits_data": synth_splits,
                "png_cache": {},
                "base_model": _DummyArmModel(False),
                "model_loader_fn": lambda _p, **_kw: (_DummyArmModel(True), {}),
                "decode_fn": lambda _tid, _c: (
                    np.zeros((32, 32, 3), dtype=np.uint8),
                    np.zeros((32, 32, 3), dtype=np.uint8),
                    np.zeros((32, 32, 3), dtype=np.uint8),
                ),
                "lpips_spatial_fn": lambda p, g: np.zeros(p.shape[:2], dtype=np.float32),
            }

            # #817: missing selection_json -> ValueError
            with self.assertRaisesRegex(ValueError, "selection-json"):
                run_eval_fresh_jjk_once(
                    winner_ckpt=m_ckpt,
                    winner_arm="arm_m",
                    out_json=tdp / "s_missing" / "out.json",
                    selection_json=None,
                    dry_run_mock=True,
                    **mock_fixtures,
                )

            # #817/#826/#833: every tampered field -> ValueError (and no sentinel created)
            tamper_cases: List[Tuple[str, Dict[str, Any], bool]] = [
                ("bad_schema", {**valid_sel_mock, "schema_version": "wrong_v0"}, True),
                ("bad_mode", {**valid_sel_mock, "mode": "eval_fresh_jjk_once"}, True),
                ("bad_eval_sha", {**valid_sel_mock, "evaluator_sha256": "0" * 64}, True),
                ("bad_script_sha", {**valid_sel_mock, "script_sha256": "f" * 64}, True),
                ("dev_nonzero", {**valid_sel_mock, "dev_unseen_frames_decoded": 1}, True),
                ("dev_bool", {**valid_sel_mock, "dev_unseen_frames_decoded": False}, True),
                ("jjk_nonzero", {**valid_sel_mock, "jjk_frames_decoded": 1}, True),
                ("jjk_bool", {**valid_sel_mock, "jjk_frames_decoded": False}, True),
                ("mock_nonbool", {**valid_sel_mock, "dry_run_mock": "false"}, True),
                ("mock_in_real", {**valid_sel, "dry_run_mock": True}, False),
                ("real_in_mock", {**valid_sel, "dry_run_mock": False}, True),
                ("empty_sha", {**valid_sel_mock, "winner_ckpt_sha256": ""}, True),
                ("none_sha", {**valid_sel_mock, "winner_ckpt_sha256": None}, True),
                ("wrong_sha", {**valid_sel_mock, "winner_ckpt_sha256": "a" * 64}, True),
                (
                    "ckpt_map_sha_mismatch",
                    {
                        **valid_sel_mock,
                        "checkpoints": {
                            "arm_f": {"path": str(f_ckpt), "sha256": f_sha},
                            "arm_m": {"path": str(m_ckpt), "sha256": "b" * 64},
                        },
                    },
                    True,
                ),
                # #826: checkpoints same SHA or missing one arm
                (
                    "ckpt_same_sha_f_m",
                    {
                        **valid_sel_mock,
                        "checkpoints": {
                            "arm_f": {"path": str(f_ckpt), "sha256": m_sha},
                            "arm_m": {"path": str(m_ckpt), "sha256": m_sha},
                        },
                    },
                    True,
                ),
                (
                    "ckpt_missing_arm_f",
                    {
                        **valid_sel_mock,
                        "checkpoints": {
                            "arm_m": {"path": str(m_ckpt), "sha256": m_sha},
                        },
                    },
                    True,
                ),
                # #826: arms recomputation contradicts winner (HARD_STOP forged as arm_m)
                (
                    "arms_hard_stop_forged_arm_m",
                    {
                        **valid_sel_mock,
                        "arms": {
                            "arm_f": _arm_summary_dict(rec20_fl=0.005),
                            "arm_m": _arm_summary_dict(dclean_full=0.05),
                        },
                    },
                    True,
                ),
                # #826: arms recomputation selects arm_f, but winner forged as arm_m
                (
                    "arms_arm_f_forged_arm_m",
                    {
                        **valid_sel_mock,
                        "arms": {
                            "arm_f": _arm_summary_dict(rec20_full=0.08, wrs20_full=0.01, mrel_full=0.04),
                            "arm_m": _arm_summary_dict(rec20_full=0.05, wrs20_full=0.01, mrel_full=0.02),
                        },
                    },
                    True,
                ),
                # #826: selection.decided_by tampered
                (
                    "selection_decided_by_tampered",
                    {
                        **valid_sel_mock,
                        "selection": {**valid_selection, "decided_by": "m_sole_qualifier"},
                    },
                    True,
                ),
                # #826: missing arms
                (
                    "arms_missing_arm_f",
                    {
                        **valid_sel_mock,
                        "arms": {"arm_m": valid_arms["arm_m"]},
                    },
                    True,
                ),
            ]
            for label, bad_payload, is_mock in tamper_cases:
                sel_p = tdp / f"sel_{label}.json"
                sel_p.write_text(json.dumps(bad_payload), encoding="utf-8")
                out_dir = tdp / f"out_{label}"
                extra_kw = mock_fixtures if is_mock else {}
                with self.assertRaises(ValueError, msg=f"Expected ValueError for tamper case {label}"):
                    run_eval_fresh_jjk_once(
                        winner_ckpt=m_ckpt,
                        winner_arm="arm_m",
                        out_json=out_dir / "out.json",
                        selection_json=sel_p,
                        dry_run_mock=is_mock,
                        **extra_kw,
                    )
                self.assertFalse((out_dir / FRESH_JJK_ONCE_SENTINEL_NAME).exists(), f"Sentinel leaked on {label}")
                sel_sha_i = _sha256_file(sel_p)
                self.assertFalse(
                    (sel_p.parent / f".wf36_fresh_jjk_once.sel_{sel_sha_i[:16]}.sentinel").exists(),
                    f"Selection sentinel leaked on {label}",
                )
                self.assertFalse(
                    (m_ckpt.parent / f".wf36_fresh_jjk_once.ckpt_{m_sha[:16]}.sentinel").exists(),
                    f"Ckpt sentinel leaked on {label}",
                )

            # #818: sentinel / existing out_json blocks BEFORE loading splits or models
            valid_sel_p = tdp / "sel_valid.json"
            valid_sel_p.write_text(json.dumps(valid_sel), encoding="utf-8")
            valid_sel_mock_p = tdp / "sel_valid_mock.json"
            valid_sel_mock_p.write_text(json.dumps(valid_sel_mock), encoding="utf-8")

            s_dir = tdp / "one_shot_sentinel"
            s_dir.mkdir()
            (s_dir / FRESH_JJK_ONCE_SENTINEL_NAME).write_text('{"locked":true}\n', encoding="utf-8")
            with (
                mock.patch("scripts.eval_wf36_fresh_jjk._resolve_splits_and_guard") as m_sp,
                mock.patch("scripts.eval_wf36_fresh_jjk._load_real_models_and_cache") as m_ld,
            ):
                with self.assertRaises(FileExistsError):
                    run_eval_fresh_jjk_once(
                        winner_ckpt=m_ckpt,
                        winner_arm="arm_m",
                        out_json=s_dir / "second_attempt.json",
                        selection_json=valid_sel_mock_p,
                        dry_run_mock=True,
                        **mock_fixtures,
                    )
                m_sp.assert_not_called()
                m_ld.assert_not_called()

            o_dir = tdp / "one_shot_out_exists"
            o_dir.mkdir()
            existing_out = o_dir / "fresh_jjk.json"
            existing_out.write_text('{"original":true}\n', encoding="utf-8")
            with (
                mock.patch("scripts.eval_wf36_fresh_jjk._resolve_splits_and_guard") as m_sp2,
                mock.patch("scripts.eval_wf36_fresh_jjk._load_real_models_and_cache") as m_ld2,
            ):
                with self.assertRaises(FileExistsError):
                    run_eval_fresh_jjk_once(
                        winner_ckpt=m_ckpt,
                        winner_arm="arm_m",
                        out_json=existing_out,
                        selection_json=valid_sel_mock_p,
                        dry_run_mock=True,
                        **mock_fixtures,
                    )
                m_sp2.assert_not_called()
                m_ld2.assert_not_called()
            self.assertEqual(existing_out.read_text(encoding="utf-8"), '{"original":true}\n')

            # #819: non-mock run_eval_fresh_jjk_once forces enforce_pinned_quarantine=True even if False passed
            # Patch GLOBAL_FRESH_JJK_SENTINEL_DIR into tempdir so real 09_WORK_WF30 registry is never touched!
            from scripts.eval_wf36_fresh_jjk import GLOBAL_FRESH_JJK_SENTINEL_DIR, build_arg_parser, main

            patched_reg = tdp / "patched_global_reg"
            p_dir = tdp / "force_pinned"
            with mock.patch("scripts.eval_wf36_fresh_jjk.GLOBAL_FRESH_JJK_SENTINEL_DIR", patched_reg):
                with self.assertRaisesRegex(ValueError, "PINNED_WF35_DIAG_JJK24_CLIPS"):
                    run_eval_fresh_jjk_once(
                        winner_ckpt=m_ckpt,
                        winner_arm="arm_m",
                        out_json=p_dir / "out.json",
                        selection_json=valid_sel_p,
                        dry_run_mock=False,
                        enforce_pinned_quarantine=False,
                        splits_data=synth_splits,
                        png_cache={},
                        base_model=_DummyArmModel(False),
                        model_loader_fn=lambda _p, **_kw: (_DummyArmModel(True), {}),
                    )

            # #827: triple-bound local + global sentinels claimed by run above
            valid_sel_sha = _sha256_file(valid_sel_p)
            self.assertTrue((patched_reg / "wf36_fresh_jjk_once.global.sentinel").is_file())
            self.assertTrue((patched_reg / f"wf36_fresh_jjk_once.sel_{valid_sel_sha[:16]}.sentinel").is_file())
            self.assertTrue((patched_reg / f"wf36_fresh_jjk_once.ckpt_{m_sha[:16]}.sentinel").is_file())
            self.assertTrue((p_dir / FRESH_JJK_ONCE_SENTINEL_NAME).is_file())
            self.assertTrue((valid_sel_p.parent / f".wf36_fresh_jjk_once.sel_{valid_sel_sha[:16]}.sentinel").is_file())
            self.assertTrue((m_ckpt.parent / f".wf36_fresh_jjk_once.ckpt_{m_sha[:16]}.sentinel").is_file())

            # (a) Same selection_json (mock), brand new out_dir -> FileExistsError before splits/model load
            new_out_dir_a = tdp / "replay_new_out_a"
            with (
                mock.patch("scripts.eval_wf36_fresh_jjk._resolve_splits_and_guard") as m_sp_a,
                mock.patch("scripts.eval_wf36_fresh_jjk._load_real_models_and_cache") as m_ld_a,
            ):
                with self.assertRaises(FileExistsError):
                    run_eval_fresh_jjk_once(
                        winner_ckpt=m_ckpt,
                        winner_arm="arm_m",
                        out_json=new_out_dir_a / "fresh_jjk.json",
                        selection_json=valid_sel_mock_p,
                        dry_run_mock=True,
                        _mock_sentinel_registry_dir=patched_reg,
                        **mock_fixtures,
                    )
                m_sp_a.assert_not_called()
                m_ld_a.assert_not_called()
            self.assertFalse((new_out_dir_a / FRESH_JJK_ONCE_SENTINEL_NAME).exists())

            # (b) New copy of selection_json (different file SHA) in a new dir, brand new out_dir,
            #     same winner_ckpt -> FileExistsError before splits/model load
            copied_sel_dir = tdp / "copied_sel_dir"
            copied_sel_dir.mkdir()
            copied_sel_p = copied_sel_dir / "sel_copy.json"
            copied_sel_p.write_text(json.dumps(valid_sel_mock, indent=2) + "\n\n", encoding="utf-8")
            copied_sel_sha = _sha256_file(copied_sel_p)
            self.assertNotEqual(copied_sel_sha, valid_sel_sha)
            new_out_dir_b = tdp / "replay_new_out_b"
            with (
                mock.patch("scripts.eval_wf36_fresh_jjk._resolve_splits_and_guard") as m_sp_b,
                mock.patch("scripts.eval_wf36_fresh_jjk._load_real_models_and_cache") as m_ld_b,
            ):
                with self.assertRaises(FileExistsError):
                    run_eval_fresh_jjk_once(
                        winner_ckpt=m_ckpt,
                        winner_arm="arm_m",
                        out_json=new_out_dir_b / "fresh_jjk.json",
                        selection_json=copied_sel_p,
                        dry_run_mock=True,
                        _mock_sentinel_registry_dir=patched_reg,
                        **mock_fixtures,
                    )
                m_sp_b.assert_not_called()
                m_ld_b.assert_not_called()
            self.assertFalse((new_out_dir_b / FRESH_JJK_ONCE_SENTINEL_NAME).exists())
            self.assertFalse(
                (copied_sel_dir / f".wf36_fresh_jjk_once.sel_{copied_sel_sha[:16]}.sentinel").exists()
            )

            # --- #831: global repo-anchored sentinel registry closes copy-both-files bypass ---
            # (a) Copy BOTH selection_json AND winner_ckpt to a brand new folder + brand new --out-json dir
            #     using the same _mock_sentinel_registry_dir -> blocked fail-closed (FileExistsError) before splits/model
            copy_both_dir = tdp / "copy_both_831"
            copy_both_dir.mkdir()
            copied_ckpt_p = copy_both_dir / "arm_m_copied.pt"
            copied_ckpt_p.write_bytes(m_ckpt.read_bytes())
            copied_both_sel_p = copy_both_dir / "sel_both_copy.json"
            copied_both_sel_p.write_text(json.dumps(valid_sel_mock, indent=2) + "\n\n\n", encoding="utf-8")
            copied_both_sel_sha = _sha256_file(copied_both_sel_p)
            out_831_a = tdp / "out_831_copy_both"
            with (
                mock.patch("scripts.eval_wf36_fresh_jjk._resolve_splits_and_guard") as m_sp_831a,
                mock.patch("scripts.eval_wf36_fresh_jjk._load_real_models_and_cache") as m_ld_831a,
            ):
                with self.assertRaises(FileExistsError):
                    run_eval_fresh_jjk_once(
                        winner_ckpt=copied_ckpt_p,
                        winner_arm="arm_m",
                        out_json=out_831_a / "fresh_jjk.json",
                        selection_json=copied_both_sel_p,
                        dry_run_mock=True,
                        _mock_sentinel_registry_dir=patched_reg,
                        **mock_fixtures,
                    )
                m_sp_831a.assert_not_called()
                m_ld_831a.assert_not_called()
            self.assertFalse((out_831_a / FRESH_JJK_ONCE_SENTINEL_NAME).exists())
            self.assertFalse(
                (copy_both_dir / f".wf36_fresh_jjk_once.sel_{copied_both_sel_sha[:16]}.sentinel").exists()
            )
            self.assertFalse(
                (copy_both_dir / f".wf36_fresh_jjk_once.ckpt_{m_sha[:16]}.sentinel").exists()
            )

            # (b) Completely DIFFERENT winner_ckpt AND DIFFERENT selection_json in a brand new dir
            #     with the same _mock_sentinel_registry_dir -> blocked by wf36_fresh_jjk_once.global.sentinel!
            other_dir = tdp / "other_run_831"
            other_dir.mkdir()
            other_m_ckpt = other_dir / "arm_m_other.pt"
            _save_gate_ckpt(other_m_ckpt, arm="M", sig_seed=999)
            other_m_sha = _sha256_file(other_m_ckpt)
            self.assertNotEqual(other_m_sha, m_sha)
            other_sel = {
                **valid_sel_mock,
                "winner_ckpt_sha256": other_m_sha,
                "checkpoints": {
                    "arm_f": {"path": str(f_ckpt), "sha256": f_sha},
                    "arm_m": {"path": str(other_m_ckpt), "sha256": other_m_sha},
                },
            }
            other_sel_p = other_dir / "sel_other.json"
            other_sel_p.write_text(json.dumps(other_sel), encoding="utf-8")
            out_831_b = tdp / "out_831_other"
            with (
                mock.patch("scripts.eval_wf36_fresh_jjk._resolve_splits_and_guard") as m_sp_831b,
                mock.patch("scripts.eval_wf36_fresh_jjk._load_real_models_and_cache") as m_ld_831b,
            ):
                with self.assertRaisesRegex(FileExistsError, "global.sentinel"):
                    run_eval_fresh_jjk_once(
                        winner_ckpt=other_m_ckpt,
                        winner_arm="arm_m",
                        out_json=out_831_b / "fresh_jjk.json",
                        selection_json=other_sel_p,
                        dry_run_mock=True,
                        _mock_sentinel_registry_dir=patched_reg,
                        **mock_fixtures,
                    )
                m_sp_831b.assert_not_called()
                m_ld_831b.assert_not_called()
            self.assertFalse((out_831_b / FRESH_JJK_ONCE_SENTINEL_NAME).exists())

            # (c) _mock_sentinel_registry_dir rejected fail-closed when dry_run_mock=False
            with self.assertRaisesRegex(ValueError, "_mock_sentinel_registry_dir"):
                run_eval_fresh_jjk_once(
                    winner_ckpt=m_ckpt,
                    winner_arm="arm_m",
                    out_json=tdp / "out_831_c" / "fresh_jjk.json",
                    selection_json=valid_sel_p,
                    dry_run_mock=False,
                    _mock_sentinel_registry_dir=tdp / "illegal_reg",
                )

            # (d) CLI build_arg_parser() must NOT expose any sentinel/registry flag
            parser = build_arg_parser()
            all_opt_strings = [opt for action in parser._actions for opt in action.option_strings]
            for opt in all_opt_strings:
                self.assertNotIn("sentinel", opt.lower(), f"Forbidden CLI option exposed: {opt}")
                self.assertNotIn("registry", opt.lower(), f"Forbidden CLI option exposed: {opt}")

            # --- #833: close CLI --dry-run-mock bypass, enforce 6 synthetic fixtures, strict dry_run_mock parity, & non-mock pre-flight ---
            # (a) CLI main(["--mode", "eval_fresh_jjk_once", "--dry-run-mock", ...]) rejected before splits/sentinel
            out_833_cli = tdp / "out_833_cli"
            with (
                mock.patch("scripts.eval_wf36_fresh_jjk._resolve_splits_and_guard") as m_sp_833a,
                mock.patch("scripts.eval_wf36_fresh_jjk._load_real_models_and_cache") as m_ld_833a,
            ):
                with self.assertRaisesRegex(ValueError, "--dry-run-mock"):
                    main(
                        [
                            "--mode",
                            "eval_fresh_jjk_once",
                            "--winner-ckpt",
                            str(other_m_ckpt),
                            "--winner-arm",
                            "arm_m",
                            "--selection-json",
                            str(other_sel_p),
                            "--out-json",
                            str(out_833_cli / "fresh_jjk.json"),
                            "--dry-run-mock",
                        ]
                    )
                m_sp_833a.assert_not_called()
                m_ld_833a.assert_not_called()
            self.assertFalse((out_833_cli / FRESH_JJK_ONCE_SENTINEL_NAME).exists())

            # (b) dry_run_mock=True without any of the 6 synthetic fixtures OR with any real disk path -> ValueError
            for miss_key in ("splits_data", "png_cache", "base_model", "model_loader_fn", "decode_fn", "lpips_spatial_fn"):
                bad_fix = {k: v for k, v in mock_fixtures.items() if k != miss_key}
                with self.assertRaisesRegex(ValueError, miss_key):
                    run_eval_fresh_jjk_once(
                        winner_ckpt=other_m_ckpt,
                        winner_arm="arm_m",
                        out_json=tdp / f"out_833_miss_{miss_key}" / "out.json",
                        selection_json=other_sel_p,
                        dry_run_mock=True,
                        **bad_fix,
                    )
            for real_path_key in ("splits_dir", "train_fullframe_dir", "data_root", "backbone_ckpt"):
                with self.assertRaisesRegex(ValueError, real_path_key):
                    run_eval_fresh_jjk_once(
                        winner_ckpt=other_m_ckpt,
                        winner_arm="arm_m",
                        out_json=tdp / f"out_833_real_{real_path_key}" / "out.json",
                        selection_json=other_sel_p,
                        dry_run_mock=True,
                        **{real_path_key: tdp, **mock_fixtures},
                    )

            # (c) dry_run_mock=True with selection_json dry_run_mock=False -> ValueError (no sentinel created)
            with self.assertRaisesRegex(ValueError, "Mismatch dry_run_mock"):
                run_eval_fresh_jjk_once(
                    winner_ckpt=m_ckpt,
                    winner_arm="arm_m",
                    out_json=tdp / "out_833_parity" / "out.json",
                    selection_json=valid_sel_p,
                    dry_run_mock=True,
                    **mock_fixtures,
                )

            # (d) Non-mock pre-flight: missing --splits-dir or --backbone-ckpt fails FileNotFoundError BEFORE burning sentinel!
            preflight_reg = tdp / "preflight_reg_833"
            preflight_dir_1 = tdp / "out_833_preflight_splits"
            with mock.patch("scripts.eval_wf36_fresh_jjk.GLOBAL_FRESH_JJK_SENTINEL_DIR", preflight_reg):
                with self.assertRaisesRegex(FileNotFoundError, "splits_dir"):
                    run_eval_fresh_jjk_once(
                        winner_ckpt=m_ckpt,
                        winner_arm="arm_m",
                        out_json=preflight_dir_1 / "out.json",
                        selection_json=valid_sel_p,
                        splits_dir=tdp / "nonexistent_splits_dir",
                        dry_run_mock=False,
                    )
            self.assertFalse(preflight_reg.exists())
            self.assertFalse((preflight_dir_1 / FRESH_JJK_ONCE_SENTINEL_NAME).exists())

            preflight_dir_2 = tdp / "out_833_preflight_bb"
            fake_splits_dir = tdp / "fake_splits_exists"
            fake_splits_dir.mkdir()
            fake_ff_dir = tdp / "fake_ff_exists"
            fake_ff_dir.mkdir()
            with mock.patch("scripts.eval_wf36_fresh_jjk.GLOBAL_FRESH_JJK_SENTINEL_DIR", preflight_reg):
                with self.assertRaises(FileNotFoundError):
                    run_eval_fresh_jjk_once(
                        winner_ckpt=m_ckpt,
                        winner_arm="arm_m",
                        out_json=preflight_dir_2 / "out.json",
                        selection_json=valid_sel_p,
                        splits_dir=fake_splits_dir,
                        train_fullframe_dir=fake_ff_dir,
                        backbone_ckpt=tdp / "nonexistent_flownet.pkl",
                        dry_run_mock=False,
                    )
            self.assertFalse(preflight_reg.exists())
            self.assertFalse((preflight_dir_2 / FRESH_JJK_ONCE_SENTINEL_NAME).exists())

            # (e) Real repo-anchored registry dir 09_WORK_WF30/.wf36_fresh_jjk_once_registry must NOT be created by tests
            self.assertEqual(
                GLOBAL_FRESH_JJK_SENTINEL_DIR.resolve(),
                (REPO_ROOT / "09_WORK_WF30" / ".wf36_fresh_jjk_once_registry").resolve(),
            )
            self.assertFalse(GLOBAL_FRESH_JJK_SENTINEL_DIR.exists())


if __name__ == "__main__":
    unittest.main()
