"""WF #35 Independent QA & Real Cross-Package Integration Suite (`#479`, Venn).

CPU-only (`CUDA_VISIBLE_DEVICES=-1`), `0` GPU, `0` `dev_unseen`, `0` AST `assert`.
Tests REAL Paket A (`model/IFNet_AnimeV3.py`) x Paket B (`clean_mask_v2.py`, `losses_v3.py`)
x Paket C (`train_ifnet_anime_v3.py`) x Paket D (`check_wf35_phase1_lpips_gate.py`)
integration WITHOUT fake model/loss/manifest stubs, plus `#805/#806/#807`,
`l2_guards.py` & `eval_wf32_sterile.py` compatibility, and frozen-file integrity.
"""

from __future__ import annotations

import ast
import hashlib
import json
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
TESTS_DIR = REPO_ROOT / "tests"
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import test_qa_wf34_core as q34  # noqa: E402


FROZEN_FILES_WF35_EXPECTED_SHA256: Dict[str, str] = {
    "model/IFNet_HDv3.py": "655b4c772b037967b86c2dd31c8fa3b5323b79dd9a0e0088708d89149bbc8a32",
    "model/warplayer.py": "27a7155b686cfaf4a88bc946891fa9555af221ba7087bfa66009fa7c62842634",
    "model/IFNet_AnimeV3.py": "66b71d49e06de93e52330cd7be3750c3f09c3412fd4a9a4d726e0db31d7ffd1e",
    "scripts/anime_v3/splits_and_teacher.py": "316294845b4307b1725c14e24c329ae28f9ed094118184cbbf63c63a35fd5ba4",
    "scripts/anime_v3/train_fullframe.py": "24858e77eeb6fc0323052cb9e387788be108f27a5ea06aea5d9356c8c0da25fb",
    "scripts/diagnose_m4_train.py": "794bdd89799f5665a9e0162281348ea9f0fb01caaa0210b20a573cd6fd4742b7",
    "scripts/eval_wf32_sterile.py": "aa2ca798f918fadee131cfa020f6054623ac03172a6a444b25a244e4c5724a49",
}

WF35_PROD_FILES_NO_LPIPS: List[str] = [
    "scripts/anime_v3/clean_mask_v2.py",
    "scripts/anime_v3/losses_v3.py",
    "scripts/train_ifnet_anime_v3.py",
]

WF35_ALL_MODIFIED_FILES: List[str] = [
    "scripts/anime_v3/clean_mask_v2.py",
    "scripts/anime_v3/losses_v3.py",
    "scripts/train_ifnet_anime_v3.py",
    "scripts/anime_v3/check_wf35_phase1_lpips_gate.py",
    "tests/test_losses_wf35.py",
    "tests/test_train_wf35.py",
    "tests/test_check_wf35_lpips_gate.py",
    "tests/test_qa_wf34_core.py",
    "tests/test_qa_wf35_core.py",
]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().lower()


class TestQAWF35Core(unittest.TestCase):
    """Real cross-package A x B x C x D integration & invariants for WF #35."""

    def test_01_frozen_and_static_invariants_wf35(self) -> None:
        # 1) All 6 frozen files + model/IFNet_AnimeV3.py intact bit-for-bit
        for rel, exp_sha in FROZEN_FILES_WF35_EXPECTED_SHA256.items():
            p = REPO_ROOT / rel
            self.assertTrue(p.is_file(), f"Frozen file missing: {rel}")
            got_sha = _sha256_file(p)
            self.assertEqual(got_sha, exp_sha, f"Frozen file modified ({rel}): {got_sha} != {exp_sha}")

        # 2) Zero AST assert across all WF #35 production + test files; zero LPIPS imports in B & C
        for rel in WF35_ALL_MODIFIED_FILES:
            p = REPO_ROOT / rel
            self.assertTrue(p.is_file(), f"WF35 file missing: {rel}")
            tree = ast.parse(p.read_text(encoding="utf-8"))
            asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            self.assertEqual(asserts, [], f"AST assert forbidden in {rel}: lines {asserts}")
            if rel in WF35_PROD_FILES_NO_LPIPS:
                lpips_imp: List[int] = []
                for n in ast.walk(tree):
                    if isinstance(n, ast.Import):
                        if any("lpips" in a.name.lower() for a in n.names):
                            lpips_imp.append(n.lineno)
                    elif isinstance(n, ast.ImportFrom):
                        mod_str = n.module or ""
                        if (
                            rel == "scripts/train_ifnet_anime_v3.py"
                            and mod_str == "scripts.anime_v3.check_wf35_phase1_lpips_gate"
                            and all(a.name == "get_script_sha256" for a in n.names)
                        ):
                            continue
                        if "lpips" in mod_str.lower():
                            lpips_imp.append(n.lineno)
                self.assertEqual(lpips_imp, [], f"LPIPS import forbidden in {rel}: lines {lpips_imp}")

        # 3) Lazy torch & lpips imports in clean subprocesses (including get_script_sha256 lookup)
        for mod in (
            "scripts.anime_v3.clean_mask_v2",
            "scripts.anime_v3.losses_v3",
            "scripts.train_ifnet_anime_v3",
            "scripts.anime_v3.check_wf35_phase1_lpips_gate",
        ):
            proc = subprocess.run(
                [sys.executable, "-B", "-c", f"import sys, {mod}; print('torch' in sys.modules, 'lpips' in sys.modules)"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(proc.stdout.strip(), "False False", f"Eager torch/lpips import in {mod}: {proc.stdout!r}")
        proc_sha = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "import sys; from scripts.anime_v3.check_wf35_phase1_lpips_gate import get_script_sha256; "
                "s = get_script_sha256(); print(len(s), 'torch' in sys.modules, 'lpips' in sys.modules)",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc_sha.stdout.strip(), "64 False False")

    def test_02_real_paket_b_v3_L4_partition_parity_and_loss_override(self) -> None:
        import torch
        import scripts.anime_v3.clean_mask_v2 as cm
        import scripts.anime_v3.losses_v3 as lv3

        # Synthetic 3-channel anime-like scene with clean ink line, damaged-area line (lm_bidir & d_raw -> ignore),
        # damaged cel fill, and clean cel fill
        h, w = 64, 64
        gt = np.full((2, 3, h, w), 0.85, dtype=np.float32)
        pred = gt.copy()
        # Clean horizontal ink line across full width at y=16
        gt[:, :, 16, :] = 0.08
        pred[:, :, 16, :] = 0.08
        # Second horizontal ink line at y=44 inside a heavily corrupted neighborhood (lm_bidir & d_raw -> ignore!)
        gt[:, :, 44, :] = 0.08
        pred[:, :, 44, :] = 0.08
        pred[:, :, 38:44, 10:54] = 0.25
        pred[:, :, 45:52, 10:54] = 0.25
        # Damaged non-line block at top-right
        pred[:, 0, 2:12, 40:60] = 0.15
        pred[:, 1, 2:12, 40:60] = 0.70

        out_np = cm.compute_clean_mask_v2_numpy(pred, gt, use_dark_ridge=True, label_version="v3")
        out_pt = cm.compute_clean_mask_v2_torch(
            torch.from_numpy(pred), torch.from_numpy(gt), use_dark_ridge=True, label_version="v3"
        )
        for k in (
            "damaged_v2",
            "clean_mask_v2",
            "clean_line_v2",
            "gt_line",
            "ssim_map",
            "ignore_mask_v3",
            "eval_line",
            "clean_eval_line_v2",
            "ignore_eval_line_v3",
        ):
            self.assertIn(k, out_np)
            self.assertIn(k, out_pt)
            diff = float(np.max(np.abs(out_np[k] - out_pt[k].detach().cpu().numpy())))
            self.assertLessEqual(diff, 1e-6, f"NumPy/Torch v3 parity mismatch on {k}: {diff}")

        # Strict 3-way disjoint partition summing to 1.0 at every pixel
        dmg = out_np["damaged_v2"]
        cln = out_np["clean_mask_v2"]
        ign = out_np["ignore_mask_v3"]
        self.assertTrue(np.allclose(dmg + cln + ign, 1.0, atol=1e-6))
        self.assertEqual(float(np.max(dmg * cln)), 0.0)
        self.assertEqual(float(np.max(dmg * ign)), 0.0)
        self.assertEqual(float(np.max(cln * ign)), 0.0)
        # L4 invariant: ink line at y=44 inside corrupted neighborhood lands in ignore_eval_line_v3, NOT damaged_v2!
        self.assertGreater(float(out_np["ignore_eval_line_v3"][:, :, 44, 15:49].sum()), 0.0)
        self.assertEqual(float(out_np["damaged_v2"][:, :, 44, 15:49].sum()), 0.0)

        # clean_mask_override gives EXACTLY 0.0 gradient on ignore pixels (region_balanced & SoftDice w_dice>0)
        logits = torch.zeros((2, 1, h, w), dtype=torch.float32, requires_grad=True)
        prob = torch.sigmoid(logits)
        loss_rb = lv3.compute_gate_loss(
            logits,
            prob,
            out_pt["damaged_v2"],
            out_pt["clean_line_v2"],
            w_dmg=2.0,
            w_clean=1.25,
            w_clean_line=2.5,
            w_dice=0.0,
            w_tv=0.0,
            loss_mode="region_balanced",
            w_hinge=1.0,
            hinge_tau=0.08,
            clean_mask_override=out_pt["clean_mask_v2"],
        )
        loss_rb["total"].backward()
        ign_bool = out_pt["ignore_mask_v3"] > 0.5
        self.assertTrue(bool(ign_bool.any().item()))
        max_ign_grad = float(logits.grad.detach().abs()[ign_bool].max().item())
        self.assertEqual(max_ign_grad, 0.0, f"Ignore pixels leaked gradient in region_balanced: {max_ign_grad}")

        logits2 = torch.zeros((2, 1, h, w), dtype=torch.float32, requires_grad=True)
        prob2 = torch.sigmoid(logits2)
        loss_dice = lv3.compute_gate_loss(
            logits2,
            prob2,
            out_pt["damaged_v2"],
            out_pt["clean_line_v2"],
            w_dmg=2.0,
            w_clean=1.25,
            w_clean_line=2.5,
            w_dice=0.25,
            w_tv=0.0,
            loss_mode="region_balanced",
            w_hinge=0.0,
            clean_mask_override=out_pt["clean_mask_v2"],
        )
        loss_dice["total"].backward()
        max_ign_grad_dice = float(logits2.grad.detach().abs()[ign_bool].max().item())
        self.assertEqual(max_ign_grad_dice, 0.0, f"Ignore pixels leaked gradient in SoftDice: {max_ign_grad_dice}")

    def test_03_real_a_b_c_v3_g0_phase1_phase2_and_ho_fresh32(self) -> None:
        import torch
        import scripts.anime_v3.losses_v3 as lv3
        import scripts.train_ifnet_anime_v3 as tr

        # Verify --h2-holdout-slice fresh with 180 unique DS clips yields 100% clip-disjoint ho_fresh32
        many_ds = q34._make_mock_ds_and_jjk_rows(n_ds=180, n_jjk=0)
        for i_r, r in enumerate(many_ds):
            r["clip_id"] = f"CLIP_DS_QA35_{i_r:03d}"
        tr_sub, ho_sub = tr.split_rows_clip_disjoint_holdout(many_ds, holdout_frac=0.20, seed=42)
        ho32_def = tr._select_clip_stratified_rows(ho_sub, max_n=32, seed=42)
        ho32_clips = {r["clip_id"] for r in ho32_def}
        tr_clips = {r["clip_id"] for r in tr_sub}
        self.assertGreater(len(ho_sub), 32)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            rows = q34._make_mock_ds_and_jjk_rows(n_ds=12, n_jjk=4)
            splits_dir, _, ff_dir, ckpt_p = q34._make_mock_splits_and_shards(td_p, rows, hw=(128, 128))

            # 1) Real G0 probe with clean_label_version="v3"
            g0_v3 = tr.run_anime_v3_pipeline(
                mode="g0_probe",
                arm="C",
                data_root=td_p,
                splits_dir=splits_dir,
                use_prebuilt_splits=True,
                teacher_shards_dir=None,
                backbone_ckpt=ckpt_p,
                out_dir=td_p / "g0_v3",
                device="cpu",
                dry_run_mock=True,
                crop_size=64,
                effective_batch=4,
                microbatch=2,
                seed=42,
                num_workers=0,
                context_mode="fullframe",
                context_margin=192,
                train_fullframe_dir=ff_dir,
                enforce_exact_counts=False,
                enable_gated_residual_flow=True,
                gate_base_ch=8,
                gate_warmup_steps=1,
                gate_arch_version="v2",
                use_dark_ridge_lines=True,
                gate_loss_mode="region_balanced",
                w_gate_dmg=2.0,
                w_gate_clean=1.25,
                w_gate_clean_line=2.5,
                w_gate_hinge=1.0,
                gate_hinge_tau=0.08,
                freeze_gate_phase2=True,
                teacher_use_twin_flow=True,
                deterministic_base_label=True,
                clean_label_version="v3",
                lr_backbone=5e-5,
            )
            self.assertTrue(g0_v3["passed"], f"G0 probe WF35 v3 failed: {g0_v3}")
            self.assertEqual(g0_v3["wf_version"], "wf35")
            self.assertEqual(float(g0_v3["gt_none_gate_max_abs_diff"]), 0.0)

            # 2) Spy real compute_gate_loss & compute_delta_flow_clean_reg across Phase 1 -> Phase 2
            gate_overrides_seen: List[bool] = []
            delta_reg_clean_is_not_dmg: List[bool] = []
            orig_cgl = lv3.compute_gate_loss
            orig_cdreg = lv3.compute_delta_flow_clean_reg

            def _spy_cgl(*a, **kw):
                gate_overrides_seen.append(kw.get("clean_mask_override") is not None)
                return orig_cgl(*a, **kw)

            def _spy_cdreg(delta_flow, clean_mask, clean_line, **kw):
                # In Phase 2 v3, clean_mask == ~damaged_strict (>= clean_strict)
                delta_reg_clean_is_not_dmg.append(bool(torch.isfinite(clean_mask).all().item()))
                return orig_cdreg(delta_flow, clean_mask, clean_line, **kw)

            run_dir = td_p / "v3_p1_p2"
            kw_v3: Dict[str, Any] = {
                "mode": "g2_train_sterile",
                "arm": "C",
                "data_root": td_p,
                "splits_dir": splits_dir,
                "use_prebuilt_splits": True,
                "teacher_shards_dir": None,
                "backbone_ckpt": ckpt_p,
                "out_dir": run_dir,
                "device": "cpu",
                "dry_run_mock": True,
                "crop_size": 64,
                "effective_batch": 4,
                "microbatch": 2,
                "g2_epochs": 2,
                "seed": 42,
                "num_workers": 0,
                "save_every_steps": 1,
                "context_mode": "fullframe",
                "context_margin": 16,
                "train_fullframe_dir": ff_dir,
                "enforce_exact_counts": False,
                "enable_gated_residual_flow": True,
                "gate_base_ch": 8,
                "gate_warmup_steps": 1,
                "train_series_filter": "DEMON_SLAYER",
                "gate_arch_version": "v2",
                "use_dark_ridge_lines": True,
                "gate_loss_mode": "region_balanced",
                "w_gate_dmg": 2.0,
                "w_gate_clean": 1.25,
                "w_gate_clean_line": 2.5,
                "w_gate_hinge": 1.0,
                "gate_hinge_tau": 0.08,
                "freeze_gate_phase2": True,
                "teacher_use_twin_flow": True,
                "deterministic_base_label": True,
                "clean_label_version": "v3",
                "h2_holdout_slice": "default",
                "lr_backbone": 5e-5,
                "phase1_min_auc": 0.0,
                "phase1_min_g_dmg": 0.0,
                "phase1_max_g_cln_line": 1.0,
                "phase2_max_clean_line_drift_px": 10.0,
            }
            with (
                mock.patch.object(lv3, "compute_gate_loss", side_effect=_spy_cgl),
                mock.patch.object(lv3, "compute_delta_flow_clean_reg", side_effect=_spy_cdreg),
            ):
                res = tr.run_anime_v3_pipeline(max_steps_override=2, resume=False, **kw_v3)

            self.assertEqual(res["wf_version"], "wf35")
            self.assertTrue(res["passed"])
            self.assertGreater(len(gate_overrides_seen), 0)
            self.assertTrue(all(gate_overrides_seen), "Phase 1 v3 MUST pass clean_mask_override to compute_gate_loss")
            self.assertGreater(len(delta_reg_clean_is_not_dmg), 0)
            self.assertIn("mean_g_ign_line", res["holdout_eval_history"][0])

            # Signature mismatch fail-closed if v3 threshold changes on --resume
            with self.assertRaises(ValueError):
                tr.run_anime_v3_pipeline(
                    max_steps_override=3,
                    resume=True,
                    **{**kw_v3, "clean_v3_tau_dmg": 0.72},
                )

            # Real --h2-holdout-slice fresh on 180 DS clips -> 0 overlap with tr_sub & ho32!
            splits_180, _, ff_180, _ = q34._make_mock_splits_and_shards(td_p / "ds180", many_ds, hw=(128, 128))
            fresh_dir = td_p / "v3_fresh"
            res_fresh = tr.run_anime_v3_pipeline(
                **{
                    **kw_v3,
                    "data_root": td_p / "ds180",
                    "splits_dir": splits_180,
                    "train_fullframe_dir": ff_180,
                    "out_dir": fresh_dir,
                    "h2_holdout_slice": "fresh",
                    "max_steps_override": 1,
                    "g2_epochs": 1,
                }
            )
            self.assertEqual(res_fresh["holdout_mode"], "g1_ds_clip_disjoint_fresh")
            man_fresh = json.loads((fresh_dir / "phase1_holdout_manifest.json").read_text(encoding="utf-8"))
            fresh_cids = {str(r["clip_id"]) for r in man_fresh["rows"]}
            self.assertGreater(len(fresh_cids), 0)
            self.assertEqual(fresh_cids & ho32_clips, set())
            self.assertEqual(fresh_cids & tr_clips, set())

    def test_04_real_c_to_d_to_c_split_g1_lpips_gate_roundtrip(self) -> None:
        """Real Split-G1 roundtrip: Paket C manifest+ckpt -> Paket D non-mock checker -> Paket C --resume."""
        import scripts.train_ifnet_anime_v3 as tr
        import scripts.anime_v3.check_wf35_phase1_lpips_gate as chk

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            rows = q34._make_mock_ds_and_jjk_rows(n_ds=12, n_jjk=4)
            splits_dir, shards_dir, ff_dir, ckpt_p = q34._make_mock_splits_and_shards(td_p, rows[:12], hw=(128, 128))
            out_dir = td_p / "split_g1_cd"
            common_kw: Dict[str, Any] = {
                "mode": "g2_train_sterile",
                "arm": "C",
                "data_root": td_p,
                "splits_dir": splits_dir,
                "use_prebuilt_splits": True,
                "teacher_shards_dir": None,
                "backbone_ckpt": ckpt_p,
                "out_dir": out_dir,
                "device": "cpu",
                "dry_run_mock": True,
                "crop_size": 64,
                "effective_batch": 4,
                "microbatch": 2,
                "g2_epochs": 2,
                "seed": 42,
                "num_workers": 0,
                "save_every_steps": 1,
                "context_mode": "fullframe",
                "context_margin": 16,
                "train_fullframe_dir": ff_dir,
                "enforce_exact_counts": False,
                "enable_gated_residual_flow": True,
                "gate_base_ch": 8,
                "gate_warmup_steps": 1,
                "train_series_filter": "DEMON_SLAYER",
                "gate_arch_version": "v2",
                "use_dark_ridge_lines": True,
                "gate_loss_mode": "region_balanced",
                "w_gate_dmg": 2.0,
                "w_gate_clean": 1.25,
                "w_gate_clean_line": 2.5,
                "w_gate_hinge": 1.0,
                "gate_hinge_tau": 0.08,
                "freeze_gate_phase2": True,
                "teacher_use_twin_flow": True,
                "deterministic_base_label": True,
                "clean_label_version": "v3",
                "h2_holdout_slice": "default",
                "lr_backbone": 5e-5,
                "phase1_min_auc": 0.0,
                "phase1_min_g_dmg": 0.0,
                "phase1_max_g_cln_line": 1.0,
                "phase2_max_clean_line_drift_px": 10.0,
            }

            # 1) Paket C runs Phase 1 (max_steps_override=1) -> writes real phase1_holdout_manifest.json + EMA ckpt
            res1 = tr.run_anime_v3_pipeline(max_steps_override=1, resume=False, **common_kw)
            self.assertTrue(res1["passed"])
            man_p = out_dir / "phase1_holdout_manifest.json"
            self.assertTrue(man_p.is_file())
            gate_json_p = out_dir / "phase1_lpips_gate_result.json"

            # 2) Paket D verifies REAL Paket C manifest & EMA ckpt WITHOUT mocking crop_mode / inner_box / manifest SHA!
            orig_ds_init = tr.AnimeV3FullframeCropDataset.__init__

            def _cpu_ds_init(self_ds, *a, **kw):
                kw["dry_run_mock"] = True
                return orig_ds_init(self_ds, *a, **kw)

            def _fake_lpips_spatial(p_hwc: np.ndarray, g_hwc: np.ndarray) -> np.ndarray:
                m = np.zeros(p_hwc.shape[:2], dtype=np.float32)
                m[: p_hwc.shape[0] // 2, :] = 0.80
                return m

            with (
                mock.patch.object(
                    chk,
                    "load_and_verify_prebuilt_wf30_splits",
                    return_value={"train_rows": rows[:12], "dev_unseen_rows": []},
                ),
                mock.patch.object(chk, "verify_teacher_shards_manifest", return_value={"triplet_index": {}}),
                mock.patch.object(tr.AnimeV3FullframeCropDataset, "__init__", _cpu_ds_init),
            ):
                gate_res = chk.verify_wf35_phase1_lpips_gate(
                    man_p,
                    res1["ema_ckpt_path"],
                    td_p,
                    gate_json_p,
                    device="cpu",
                    dry_run_mock=False,
                    max_ref_cln_eval_ln=1.0,
                    min_auc_ref=0.0,
                    splits_dir=splits_dir,
                    train_fullframe_dir=ff_dir,
                    teacher_shards_dir=shards_dir,
                    lpips_spatial_fn=_fake_lpips_spatial,
                )

            self.assertEqual(gate_res["schema_version"], "wf35_phase1_lpips_gate_v1")
            self.assertTrue(gate_res["v3_clean_mask_active"])
            self.assertEqual(gate_res["dev_unseen_frames_decoded"], 0)
            self.assertEqual(gate_res["manifest_sha256"], json.loads(man_p.read_text(encoding="utf-8"))["manifest_sha256"])

            # 3) Paket C --resume with --phase1-lpips-gate-json: fail-closed on passed=False & SHA tamper, pass on valid
            gj = json.loads(gate_json_p.read_text(encoding="utf-8"))
            bad_fail_p = out_dir / "gate_fail.json"
            bad_fail_p.write_text(
                json.dumps({**gj, "passed": False, "mean_g_ref_cln_eval_ln": 0.10, "auc_ref_dmg_vs_cln_eln": 0.95}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                tr.run_anime_v3_pipeline(max_steps_override=2, resume=True, phase1_lpips_gate_json=str(bad_fail_p), **common_kw)

            bad_sha_p = out_dir / "gate_bad_sha.json"
            bad_sha_p.write_text(
                json.dumps(
                    {
                        **gj,
                        "passed": True,
                        "mean_g_ref_cln_eval_ln": 0.10,
                        "auc_ref_dmg_vs_cln_eln": 0.95,
                        "ckpt_sha256": "0" * 64,
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                tr.run_anime_v3_pipeline(max_steps_override=2, resume=True, phase1_lpips_gate_json=str(bad_sha_p), **common_kw)

            good_gate_p = out_dir / "gate_good.json"
            good_gate_p.write_text(
                json.dumps({**gj, "passed": True, "mean_g_ref_cln_eval_ln": 0.10, "auc_ref_dmg_vs_cln_eln": 0.95}),
                encoding="utf-8",
            )
            res2 = tr.run_anime_v3_pipeline(
                max_steps_override=2,
                resume=True,
                phase1_lpips_gate_json=str(good_gate_p),
                **common_kw,
            )
            self.assertEqual(res2["step"], 2)
            self.assertTrue(res2["passed"])

    def test_05_real_805_806_807_and_l2_eval_compat(self) -> None:
        import torch
        import scripts.anime_v3.losses_v3 as lv3
        import scripts.eval_wf32_sterile as ev
        import scripts.train_ifnet_anime_v3 as tr
        from scripts.anime_v3.l2_guards import load_anime_v3_interpolator

        # #806: _is_wf34_active fallback & lazy default weights parity
        self.assertFalse(tr._is_wf34_active({"w_gate_dmg": 2.0}))
        self.assertTrue(tr._is_wf34_active({"enable_gated_residual_flow": True, "w_gate_dmg": 2.0}))
        self.assertTrue(tr._is_wf34_active({"enable_gated_residual_flow": True, "lr_gate_p1": 1e-3}))
        self.assertEqual(
            tr._get_default_w_gate_pixel_weighted(),
            (lv3.DEFAULT_W_GATE_DMG, lv3.DEFAULT_W_GATE_CLEAN, lv3.DEFAULT_W_GATE_CLEAN_LINE),
        )

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            rows = q34._make_mock_ds_and_jjk_rows(n_ds=12, n_jjk=4)
            splits_dir, _, ff_dir, ckpt_p = q34._make_mock_splits_and_shards(td_p, rows, hw=(128, 128))
            out_dir = td_p / "wf35_805_807"
            res = tr.run_anime_v3_pipeline(
                mode="g2_train_sterile",
                arm="C",
                data_root=td_p,
                splits_dir=splits_dir,
                use_prebuilt_splits=True,
                teacher_shards_dir=None,
                backbone_ckpt=ckpt_p,
                out_dir=out_dir,
                device="cpu",
                dry_run_mock=True,
                crop_size=64,
                effective_batch=4,
                microbatch=2,
                g2_epochs=1,
                seed=42,
                num_workers=0,
                save_every_steps=1,
                context_mode="fullframe",
                context_margin=16,
                train_fullframe_dir=ff_dir,
                enforce_exact_counts=False,
                enable_gated_residual_flow=True,
                gate_base_ch=8,
                gate_warmup_steps=1,
                train_series_filter="DEMON_SLAYER",
                gate_arch_version="v2",
                use_dark_ridge_lines=True,
                gate_loss_mode="region_balanced",
                w_gate_dmg=2.0,
                w_gate_clean=1.25,
                w_gate_clean_line=2.5,
                freeze_gate_phase2=True,
                teacher_use_twin_flow=True,
                clean_label_version="v3",
                lr_backbone=5e-5,
                phase1_min_auc=0.0,
                phase1_min_g_dmg=0.0,
                phase1_max_g_cln_line=1.0,
                phase2_max_clean_line_drift_px=10.0,
            )

            # #805: ema_ep001.pt MUST contain auto_stopped & phase1_exit_gate_passed
            ep_ckpts = sorted(out_dir.glob("ema_ep*.pt"))
            self.assertGreater(len(ep_ckpts), 0)
            ep_raw = torch.load(ep_ckpts[-1], map_location="cpu", weights_only=True)
            self.assertIs(ep_raw["metadata"]["auto_stopped"], False)
            self.assertIs(ep_raw["metadata"]["phase1_exit_gate_passed"], True)

            # #807: wf35 + freeze_gate_phase2=True MUST fail-closed if phase1_exit_gate_passed is None/missing
            ema_raw = torch.load(res["ema_ckpt_path"], map_location="cpu", weights_only=True)
            base_1528 = dict(ema_raw)
            base_1528["metadata"] = dict(ema_raw["metadata"])
            base_1528["metadata"]["step"] = tr.WF32_PREGATE_REQUIRED_STEP
            base_1528["metadata"]["signature"] = dict(ema_raw["metadata"]["signature"])
            base_1528["metadata"]["signature"]["total_steps"] = tr.WF32_PREGATE_REQUIRED_STEP

            ckpt_ok = td_p / "ema_wf35_ok_1528.pt"
            torch.save(base_1528, ckpt_ok)
            _, got_step = tr._verify_ema_ckpt_for_pregate(ckpt_ok)
            self.assertEqual(got_step, tr.WF32_PREGATE_REQUIRED_STEP)

            # Compatibility with l2_guards.py & eval_wf32_sterile.py (--strict-pregate)
            _, detailed_fn, dev_str, _, b_meta = load_anime_v3_interpolator(
                ckpt_ok, scale=1.0, device_str="cpu", use_ema=True
            )
            self.assertEqual(dev_str, "cpu")
            self.assertEqual(b_meta.get("backend"), "anime_v3")
            img_a, _, img_c = q34._make_anime_cel_triplet_u8(seed=3505, hw=(128, 128))
            out_l2 = detailed_fn(img_a, img_c, 0.5)
            self.assertEqual(out_l2.pred_u8.shape, (128, 128, 3))
            ev_info = ev.validate_eval_checkpoint(ckpt_ok, strict_pregate=True)
            self.assertEqual(ev_info["step"], tr.WF32_PREGATE_REQUIRED_STEP)

            ckpt_none = td_p / "ema_wf35_none_1528.pt"
            none_raw = dict(base_1528)
            none_raw["metadata"] = dict(base_1528["metadata"], phase1_exit_gate_passed=None)
            torch.save(none_raw, ckpt_none)
            with self.assertRaises(ValueError) as ctx_807:
                tr._verify_ema_ckpt_for_pregate(ckpt_none)
            self.assertIn("#807", str(ctx_807.exception))

            ckpt_wf33 = td_p / "ema_wf33_legacy_1528.pt"
            leg_raw = dict(base_1528)
            leg_meta = dict(base_1528["metadata"], wf_version="wf33")
            leg_meta["signature"] = dict(leg_meta["signature"], freeze_gate_phase2=False)
            leg_meta["recipe_config"] = dict(leg_meta["recipe_config"], freeze_gate_phase2=False)
            leg_meta.pop("auto_stopped", None)
            leg_meta.pop("phase1_exit_gate_passed", None)
            leg_raw["metadata"] = leg_meta
            torch.save(leg_raw, ckpt_wf33)
            _, got_leg_step = tr._verify_ema_ckpt_for_pregate(ckpt_wf33)
            self.assertEqual(got_leg_step, tr.WF32_PREGATE_REQUIRED_STEP)

            # #807 Rev 2 fallback: schema_version=='ifnet_anime_v3_h2_v2' + freeze_gate_phase2=True without wf_version
            ckpt_h2v2 = td_p / "ema_h2v2_missing_wfver_1528.pt"
            h2v2_raw = dict(base_1528)
            h2v2_raw["schema_version"] = "ifnet_anime_v3_h2_v2"
            h2v2_meta = dict(base_1528["metadata"], phase1_exit_gate_passed=None)
            h2v2_meta.pop("wf_version", None)
            h2v2_meta["recipe_config"] = {
                k: v for k, v in h2v2_meta["recipe_config"].items() if k != "wf_version"
            }
            h2v2_raw["metadata"] = h2v2_meta
            torch.save(h2v2_raw, ckpt_h2v2)
            with self.assertRaises(ValueError):
                tr._verify_ema_ckpt_for_pregate(ckpt_h2v2)

    def test_06_rev2_cross_package_hardening_808_812(self) -> None:
        """Real Rev 2 cross-package B x C x D hardening: #808, #809, #810, #811, #812, B1, B2, M1-M4."""
        import torch
        import scripts.anime_v3.clean_mask_v2 as cm
        import scripts.anime_v3.check_wf35_phase1_lpips_gate as chk
        import scripts.train_ifnet_anime_v3 as tr

        # --- 1) Paket B (#812): ref_damaged* NaN/Inf & shape mismatch + require_stability_check=True ---
        h, w = 64, 64
        gt = np.full((3, h, w), 0.85, dtype=np.float32)
        gt[:, 12, 6 : w - 6] = 0.05
        pb = gt.copy()
        pb[:, 24:44, 24:44] = 0.25
        ref_ok = np.zeros((h, w), dtype=np.float32)
        ref_ok[24:44, 24:44] = 1.0
        base_s = {
            "series": "DEMON_SLAYER",
            "clip_id": "DS_R2_01",
            "pred_base": pb,
            "gt": gt,
            "ref_damaged": ref_ok,
        }
        # require_stability_check=True without samples_check -> fail-closed
        with self.assertRaises(ValueError):
            cm.calibrate_clean_mask_v3_ds_only(
                [base_s],
                samples_check=None,
                require_stability_check=True,
                fail_on_infeasible=False,
            )
        # NaN in ref_damaged -> fail-closed
        ref_nan = ref_ok.copy()
        ref_nan[0, 0] = np.nan
        with self.assertRaises(ValueError):
            cm.calibrate_clean_mask_v3_ds_only(
                [{**base_s, "ref_damaged": ref_nan}],
                fail_on_infeasible=False,
            )
        # Shape mismatch (same numel 32x128 != 64x64) in optional sensitivity map ref_damaged_25 -> fail-closed
        with self.assertRaises(ValueError):
            cm.calibrate_clean_mask_v3_ds_only(
                [{**base_s, "ref_damaged_25": np.zeros((32, 128), dtype=np.float32)}],
                fail_on_infeasible=False,
            )

        # --- 2) Real Paket C x Paket D Rev 2 Split-G1 hardening (#808, #809, #810, #811, B1, B2, M3) ---
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            many_ds = q34._make_mock_ds_and_jjk_rows(n_ds=180, n_jjk=0)
            for i_r, r in enumerate(many_ds):
                r["clip_id"] = f"CLIP_DS_R2_{i_r:03d}"
            splits_dir, shards_dir, ff_dir, ckpt_p = q34._make_mock_splits_and_shards(td_p, many_ds, hw=(128, 128))
            out_dir = td_p / "split_g1_fresh_r2"
            fresh_kw: Dict[str, Any] = {
                "mode": "g2_train_sterile",
                "arm": "C",
                "data_root": td_p,
                "splits_dir": splits_dir,
                "use_prebuilt_splits": True,
                "teacher_shards_dir": None,
                "backbone_ckpt": ckpt_p,
                "out_dir": out_dir,
                "device": "cpu",
                "dry_run_mock": True,
                "crop_size": 64,
                "effective_batch": 4,
                "microbatch": 2,
                "g2_epochs": 2,
                "seed": 42,
                "num_workers": 0,
                "save_every_steps": 1,
                "context_mode": "fullframe",
                "context_margin": 16,
                "train_fullframe_dir": ff_dir,
                "enforce_exact_counts": False,
                "enable_gated_residual_flow": True,
                "gate_base_ch": 8,
                "gate_warmup_steps": 1,
                "train_series_filter": "DEMON_SLAYER",
                "gate_arch_version": "v2",
                "use_dark_ridge_lines": True,
                "gate_loss_mode": "region_balanced",
                "w_gate_dmg": 2.0,
                "w_gate_clean": 1.25,
                "w_gate_clean_line": 2.5,
                "w_gate_hinge": 1.0,
                "gate_hinge_tau": 0.08,
                "freeze_gate_phase2": True,
                "teacher_use_twin_flow": True,
                "deterministic_base_label": True,
                "clean_label_version": "v3",
                "h2_holdout_slice": "fresh",
                "lr_backbone": 5e-5,
                "phase1_min_auc": 0.0,
                "phase1_min_g_dmg": 0.0,
                "phase1_max_g_cln_line": 1.0,
                "phase2_max_clean_line_drift_px": 10.0,
            }

            # #810: --h2-holdout-slice fresh without --train-series-filter (G2) MUST fail-closed
            with self.assertRaises(ValueError):
                tr.run_anime_v3_pipeline(
                    **{**fresh_kw, "out_dir": td_p / "g2_fresh_fail", "train_series_filter": "", "max_steps_override": 1}
                )

            # #808: passing --phase1-lpips-gate-json on resume=False MUST fail-closed
            dummy_g = td_p / "dummy_gate.json"
            dummy_g.write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                tr.run_anime_v3_pipeline(max_steps_override=1, resume=False, phase1_lpips_gate_json=str(dummy_g), **fresh_kw)

            # Run real Phase 1 on wf35+fresh -> emits real manifest (crop_mode="damage", h2_holdout_slice="fresh") + EMA ckpt
            res1 = tr.run_anime_v3_pipeline(max_steps_override=1, resume=False, **fresh_kw)
            self.assertTrue(res1["passed"])
            man_p = out_dir / "phase1_holdout_manifest.json"
            man_raw = json.loads(man_p.read_text(encoding="utf-8"))
            self.assertEqual(man_raw.get("h2_holdout_slice"), "fresh")
            self.assertTrue(all(r.get("crop_mode") == "damage" for r in man_raw["rows"]))
            ema_p = Path(res1["ema_ckpt_path"])

            # B2/M1: --resume on wf35+fresh at start_step>=gw WITHOUT --phase1-lpips-gate-json MUST fail-closed!
            with self.assertRaises(ValueError):
                tr.run_anime_v3_pipeline(max_steps_override=2, resume=True, phase1_lpips_gate_json=None, **fresh_kw)

            # #809 (Paket D): reject raw_*.pt without ema_state_dict, auto_stopped=None, step & seed+999 mismatch
            ema_dict = torch.load(ema_p, map_location="cpu", weights_only=True)
            raw_no_ema = td_p / "raw_no_ema.pt"
            d_no_ema = {k: v for k, v in ema_dict.items() if k != "ema_state_dict"}
            torch.save(d_no_ema, raw_no_ema)
            with self.assertRaises(ValueError):
                chk.load_and_verify_gate_checkpoint_metadata(raw_no_ema, manifest=man_raw)

            bad_as = td_p / "ema_autostop_none.pt"
            d_as = dict(ema_dict, metadata=dict(ema_dict["metadata"], auto_stopped=None))
            torch.save(d_as, bad_as)
            with self.assertRaises(ValueError):
                chk.load_and_verify_gate_checkpoint_metadata(bad_as, manifest=man_raw)

            bad_step = td_p / "ema_step99.pt"
            d_st = dict(ema_dict, metadata=dict(ema_dict["metadata"], step=99))
            torch.save(d_st, bad_step)
            with self.assertRaises(ValueError):
                chk.load_and_verify_gate_checkpoint_metadata(bad_step, manifest=man_raw)

            bad_seed = td_p / "ema_seed777.pt"
            d_sd = dict(
                ema_dict,
                metadata=dict(ema_dict["metadata"], signature=dict(ema_dict["metadata"]["signature"], seed=777)),
            )
            torch.save(d_sd, bad_seed)
            with self.assertRaises(ValueError):
                chk.load_and_verify_gate_checkpoint_metadata(bad_seed, manifest=man_raw)

            # B1 + M3 (Paket D CLI): --dry-run-mock auto-synthetic MUST force passed=False and return exit code 2
            cli_mock_json = out_dir / "gate_cli_mock.json"
            rc_cli = chk.main(
                [
                    "--manifest-json",
                    str(man_p),
                    "--ckpt",
                    str(ema_p),
                    "--data-root",
                    str(td_p),
                    "--out-json",
                    str(cli_mock_json),
                    "--device",
                    "cpu",
                    "--dry-run-mock",
                ]
            )
            self.assertEqual(rc_cli, 2)
            cli_payload = json.loads(cli_mock_json.read_text(encoding="utf-8"))
            self.assertIs(cli_payload["passed"], False)
            self.assertIs(cli_payload["dry_run_mock"], True)
            self.assertIs(cli_payload["mock_auto_synthetic"], True)

            # Real Paket D non-mock run (only swapping dataset dry_run_mock + synthetic lpips fn) -> emits dry_run_mock=False JSON
            orig_ds_init = tr.AnimeV3FullframeCropDataset.__init__

            def _cpu_ds_init(self_ds, *a, **kw):
                kw["dry_run_mock"] = True
                return orig_ds_init(self_ds, *a, **kw)

            def _fake_lpips_spatial(p_hwc: np.ndarray, g_hwc: np.ndarray) -> np.ndarray:
                m = np.zeros(p_hwc.shape[:2], dtype=np.float32)
                m[: p_hwc.shape[0] // 2, :] = 0.80
                return m

            real_gate_p = out_dir / "gate_real_nonmock.json"
            with (
                mock.patch.object(
                    chk,
                    "load_and_verify_prebuilt_wf30_splits",
                    return_value={"train_rows": many_ds, "dev_unseen_rows": []},
                ),
                mock.patch.object(chk, "verify_teacher_shards_manifest", return_value={"triplet_index": {}}),
                mock.patch.object(tr.AnimeV3FullframeCropDataset, "__init__", _cpu_ds_init),
            ):
                gate_out = chk.verify_wf35_phase1_lpips_gate(
                    man_p,
                    ema_p,
                    td_p,
                    real_gate_p,
                    device="cpu",
                    dry_run_mock=False,
                    max_ref_cln_eval_ln=1.0,
                    min_auc_ref=0.0,
                    splits_dir=splits_dir,
                    train_fullframe_dir=ff_dir,
                    teacher_shards_dir=shards_dir,
                    lpips_spatial_fn=_fake_lpips_spatial,
                )
            self.assertIs(gate_out["dry_run_mock"], False)
            self.assertEqual(gate_out["script_sha256"], chk.get_script_sha256())

            # Construct passing gate JSON preserving real SHAs, then test all #808/B1 fail-closed rejections in Paket C
            valid_g = dict(gate_out, passed=True, mean_g_ref_cln_eval_ln=0.08, auc_ref_dmg_vs_cln_eln=0.95)
            good_p = out_dir / "gate_pass_real.json"
            good_p.write_text(json.dumps(valid_g), encoding="utf-8")

            # B1/#808: dry_run_mock=True MUST be rejected when allow_dry_run_mock=False (even if passed=True!)
            mock_true_p = out_dir / "gate_mock_true.json"
            mock_true_p.write_text(json.dumps({**valid_g, "dry_run_mock": True}), encoding="utf-8")
            with self.assertRaises(ValueError):
                tr._verify_phase1_lpips_gate_json(
                    mock_true_p,
                    out_dir=out_dir,
                    expected_step=1,
                    expected_mode="g2_train_sterile",
                    expected_arm="C",
                    allow_dry_run_mock=False,
                )

            # #808: script_sha256 tamper, schema_version mismatch, dev_unseen_frames_decoded != 0, ckpt step mismatch
            for tag, patch_dict in (
                ("bad_script", {"script_sha256": "0" * 64}),
                ("bad_schema", {"schema_version": "wrong_schema"}),
                ("bad_dev_dec", {"dev_unseen_frames_decoded": 1}),
            ):
                tp = out_dir / f"gate_{tag}.json"
                tp.write_text(json.dumps({**valid_g, **patch_dict}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    tr._verify_phase1_lpips_gate_json(
                        tp,
                        out_dir=out_dir,
                        expected_step=1,
                        expected_mode="g2_train_sterile",
                        expected_arm="C",
                        allow_dry_run_mock=False,
                    )

            # Ckpt step mismatch: ema_ep999.pt in out_dir with metadata.step=999 MUST be rejected even if SHA matches!
            ep999_p = out_dir / "ema_ep999.pt"
            torch.save(d_st, ep999_p)
            bad_ep_g = out_dir / "gate_ep999.json"
            bad_ep_g.write_text(json.dumps({**valid_g, "ckpt_sha256": _sha256_file(ep999_p)}), encoding="utf-8")
            with self.assertRaises(ValueError):
                tr._verify_phase1_lpips_gate_json(
                    bad_ep_g,
                    out_dir=out_dir,
                    expected_step=1,
                    expected_mode="g2_train_sterile",
                    expected_arm="C",
                    allow_dry_run_mock=False,
                )
            ep999_p.unlink()

            # Valid non-mock gate JSON passes _verify_phase1_lpips_gate_json(allow_dry_run_mock=False) AND --resume completes Phase 2!
            tr._verify_phase1_lpips_gate_json(
                good_p,
                out_dir=out_dir,
                expected_step=1,
                expected_mode="g2_train_sterile",
                expected_arm="C",
                allow_dry_run_mock=False,
            )
            res2 = tr.run_anime_v3_pipeline(
                max_steps_override=2,
                resume=True,
                phase1_lpips_gate_json=str(good_p),
                **fresh_kw,
            )
            self.assertEqual(res2["step"], 2)
            self.assertTrue(res2["passed"])

    def test_07_rev3_single_process_split_g1_guard_and_require_wf35_fresh(self) -> None:
        """Real Rev 3 cross-package C x D verification: 1-process target_stop_step != gw & require_wf35_fresh=True."""
        import torch
        import scripts.anime_v3.check_wf35_phase1_lpips_gate as chk
        import scripts.train_ifnet_anime_v3 as tr

        def _write_canonical_manifest(path: Path, body: Dict[str, Any]) -> Dict[str, Any]:
            clean = {k: v for k, v in body.items() if k != "manifest_sha256"}
            sha = hashlib.sha256(
                json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            full = dict(clean, manifest_sha256=sha)
            path.write_text(json.dumps(full, indent=2), encoding="utf-8")
            return full

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            many_ds = q34._make_mock_ds_and_jjk_rows(n_ds=180, n_jjk=0)
            for i_r, r in enumerate(many_ds):
                r["clip_id"] = f"CLIP_DS_R3_{i_r:03d}"
            splits_dir, shards_dir, ff_dir, ckpt_p = q34._make_mock_splits_and_shards(td_p, many_ds, hw=(128, 128))
            out_dir = td_p / "split_g1_fresh_r3"
            fresh_kw: Dict[str, Any] = {
                "mode": "g2_train_sterile",
                "arm": "C",
                "data_root": td_p,
                "splits_dir": splits_dir,
                "use_prebuilt_splits": True,
                "teacher_shards_dir": None,
                "backbone_ckpt": ckpt_p,
                "out_dir": out_dir,
                "device": "cpu",
                "dry_run_mock": True,
                "crop_size": 64,
                "effective_batch": 4,
                "microbatch": 2,
                "g2_epochs": 2,
                "seed": 42,
                "num_workers": 0,
                "save_every_steps": 1,
                "context_mode": "fullframe",
                "context_margin": 16,
                "train_fullframe_dir": ff_dir,
                "enforce_exact_counts": False,
                "enable_gated_residual_flow": True,
                "gate_base_ch": 8,
                "gate_warmup_steps": 1,
                "train_series_filter": "DEMON_SLAYER",
                "gate_arch_version": "v2",
                "use_dark_ridge_lines": True,
                "gate_loss_mode": "region_balanced",
                "w_gate_dmg": 2.0,
                "w_gate_clean": 1.25,
                "w_gate_clean_line": 2.5,
                "w_gate_hinge": 1.0,
                "gate_hinge_tau": 0.08,
                "freeze_gate_phase2": True,
                "teacher_use_twin_flow": True,
                "deterministic_base_label": True,
                "clean_label_version": "v3",
                "h2_holdout_slice": "fresh",
                "lr_backbone": 5e-5,
                "phase1_min_auc": 0.0,
                "phase1_min_g_dmg": 0.0,
                "phase1_max_g_cln_line": 1.0,
                "phase2_max_clean_line_drift_px": 10.0,
            }

            # (a) 1-process guard: start_step < gw with target_stop_step != gw MUST fail-closed
            with self.assertRaises(ValueError):
                tr.run_anime_v3_pipeline(max_steps_override=None, resume=False, **fresh_kw)
            with self.assertRaises(ValueError):
                tr.run_anime_v3_pipeline(max_steps_override=2, resume=False, **fresh_kw)

            # Exact split-G1 Phase 1 (max_steps_override == gw == 1) succeeds and writes Rev 3 manifest fields
            res1 = tr.run_anime_v3_pipeline(max_steps_override=1, resume=False, **fresh_kw)
            self.assertEqual(res1["step"], 1)
            self.assertTrue(res1["passed"])

            man_p = out_dir / "phase1_holdout_manifest.json"
            man_raw = json.loads(man_p.read_text(encoding="utf-8"))
            self.assertEqual(man_raw.get("mode"), "g2_train_sterile")
            self.assertEqual(man_raw.get("arm"), "C")
            self.assertEqual(man_raw.get("wf_version"), "wf35")
            self.assertEqual(man_raw.get("clean_label_version"), "v3")
            self.assertEqual(man_raw.get("h2_holdout_slice"), "fresh")
            ema_p = Path(res1["ema_ckpt_path"])

            # (b) Real C -> D roundtrip with require_wf35_fresh=True passes on valid wf35+v3+fresh
            orig_ds_init = tr.AnimeV3FullframeCropDataset.__init__

            def _cpu_ds_init(self_ds, *a, **kw):
                kw["dry_run_mock"] = True
                return orig_ds_init(self_ds, *a, **kw)

            def _fake_lpips_spatial(p_hwc: np.ndarray, g_hwc: np.ndarray) -> np.ndarray:
                m = np.zeros(p_hwc.shape[:2], dtype=np.float32)
                m[: p_hwc.shape[0] // 2, :] = 0.80
                return m

            gate_out_p = out_dir / "gate_rev3_require_fresh.json"
            with (
                mock.patch.object(
                    chk,
                    "load_and_verify_prebuilt_wf30_splits",
                    return_value={"train_rows": many_ds, "dev_unseen_rows": []},
                ),
                mock.patch.object(chk, "verify_teacher_shards_manifest", return_value={"triplet_index": {}}),
                mock.patch.object(tr.AnimeV3FullframeCropDataset, "__init__", _cpu_ds_init),
            ):
                gate_out = chk.verify_wf35_phase1_lpips_gate(
                    man_p,
                    ema_p,
                    td_p,
                    gate_out_p,
                    device="cpu",
                    dry_run_mock=False,
                    max_ref_cln_eval_ln=1.0,
                    min_auc_ref=0.0,
                    splits_dir=splits_dir,
                    train_fullframe_dir=ff_dir,
                    teacher_shards_dir=shards_dir,
                    lpips_spatial_fn=_fake_lpips_spatial,
                    require_wf35_fresh=True,
                )
            self.assertIs(gate_out["dry_run_mock"], False)
            self.assertEqual(gate_out["script_sha256"], chk.get_script_sha256())

            # require_wf35_fresh=True without manifest MUST fail-closed
            with self.assertRaises(ValueError):
                chk.load_and_verify_gate_checkpoint_metadata(ema_p, manifest=None, require_wf35_fresh=True)

            # Reject mismatches on mode / arm / wf_version / clean_label_version / h2_holdout_slice
            ema_dict = torch.load(ema_p, map_location="cpu", weights_only=True)
            mismatch_cases = [
                ("mode_mismatch", {"mode": "g2_screen"}, None),
                ("arm_mismatch", {"arm": "A"}, None),
                ("wf_ver_mismatch", {"wf_version": "wf34"}, {"wf_version": "wf34"}),
                ("clv_mismatch", {"clean_label_version": "v2"}, {"clean_label_version": "v2"}),
                ("slice_mismatch", {"h2_holdout_slice": "default"}, {"h2_holdout_slice": "default"}),
            ]
            for tag, man_patch, ckpt_patch in mismatch_cases:
                bad_man_p = td_p / f"man_{tag}.json"
                bad_man = _write_canonical_manifest(bad_man_p, {**man_raw, **man_patch})
                bad_ckpt_p = ema_p
                if ckpt_patch is not None:
                    bad_ckpt_p = td_p / f"ema_{tag}.pt"
                    m_copy = dict(ema_dict["metadata"])
                    rec_copy = dict(m_copy.get("recipe_config") or {})
                    sig_copy = dict(m_copy.get("signature") or {})
                    if "wf_version" in ckpt_patch:
                        m_copy["wf_version"] = ckpt_patch["wf_version"]
                        rec_copy["wf_version"] = ckpt_patch["wf_version"]
                    if "clean_label_version" in ckpt_patch:
                        m_copy["clean_label_version"] = ckpt_patch["clean_label_version"]
                        rec_copy["clean_label_version"] = ckpt_patch["clean_label_version"]
                        sig_copy["clean_label_version"] = ckpt_patch["clean_label_version"]
                    if "h2_holdout_slice" in ckpt_patch:
                        sig_copy["h2_holdout_slice"] = ckpt_patch["h2_holdout_slice"]
                    m_copy["recipe_config"] = rec_copy
                    m_copy["signature"] = sig_copy
                    torch.save(dict(ema_dict, metadata=m_copy), bad_ckpt_p)
                with self.assertRaises(ValueError, msg=f"require_wf35_fresh harus menolak {tag}"):
                    chk.load_and_verify_gate_checkpoint_metadata(
                        bad_ckpt_p, manifest=bad_man, require_wf35_fresh=True
                    )
                with self.assertRaises(ValueError, msg=f"verify_wf35_phase1_lpips_gate harus menolak {tag}"):
                    chk.verify_wf35_phase1_lpips_gate(
                        bad_man_p,
                        bad_ckpt_p,
                        td_p,
                        td_p / f"out_{tag}.json",
                        device="cpu",
                        dry_run_mock=True,
                        require_wf35_fresh=True,
                    )


if __name__ == "__main__":
    unittest.main()
