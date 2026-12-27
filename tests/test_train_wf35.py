"""WF #35 Paket C unit tests (Blok C1: v3 3-class plumbing, ho_fresh32, manifest & LPIPS gate; Blok C2: #805/#806/#807).

CPU-only (`CUDA_VISIBLE_DEVICES=-1`), zero LPIPS, zero dev_unseen, zero AST `assert` in trainer.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.train_ifnet_anime_v3 as tr


def _make_mock_ds_rows(n_clips: int = 60, rows_per_clip: int = 2) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    idx = 0
    for c in range(n_clips):
        clip_id = f"DS_CLIP_{c:03d}"
        for k in range(rows_per_clip):
            rows.append(
                {
                    "triplet_id": f"DS_T_{idx:04d}",
                    "clip_id": clip_id,
                    "Series_Group_ID": "DEMON_SLAYER",
                    "series": "DEMON_SLAYER",
                    "bucket": "high_motion",
                    "frame_idx": k,
                }
            )
            idx += 1
    return rows


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class TestTrainWF35(unittest.TestCase):
    # ------------------------------------------------------------------ C1: static, CLI, validation, signature
    def test_01_c1_static_invariants_cli_defaults_validation_and_signature(self) -> None:
        trainer_path = REPO_ROOT / "scripts" / "train_ifnet_anime_v3.py"
        src = trainer_path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        self.assertEqual(asserts, [], f"Trainer must have 0 AST assert, found lines: {asserts}")

        lpips_imports = [
            i + 1
            for i, line in enumerate(src.splitlines())
            if re.search(r"\bimport\s+lpips\b|\bfrom\s+lpips\b", line)
        ]
        self.assertEqual(lpips_imports, [], f"Trainer must have 0 LPIPS imports, found: {lpips_imports}")

        one_minus_dmg = [
            i + 1
            for i, line in enumerate(src.splitlines())
            if re.search(r"1\.0\s*-\s*dmg", line)
        ]
        self.assertEqual(one_minus_dmg, [], f"All 3 hardcoded '1.0 - dmg' spots must be fixed, found: {one_minus_dmg}")

        # Verify torch is NOT imported when importing train_ifnet_anime_v3 in a fresh interpreter
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r}); "
                "import scripts.train_ifnet_anime_v3; "
                "print('torch' in sys.modules)",
            ],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        self.assertEqual(proc.stdout.strip(), "False")

        # CLI defaults must preserve WF #30-34 bit-identically
        args = tr.build_arg_parser().parse_args(["--out-dir", "tmp_out"])
        self.assertEqual(args.clean_label_version, "v2")
        self.assertAlmostEqual(args.clean_v3_tau_dmg, 0.75, places=6)
        self.assertAlmostEqual(args.clean_v3_tau_clean, 0.90, places=6)
        self.assertAlmostEqual(args.clean_v3_l1_clean_max, 0.03, places=6)
        self.assertAlmostEqual(args.clean_v3_l1_dmg_min, 0.07, places=6)
        self.assertEqual(args.h2_holdout_slice, "default")
        self.assertIsNone(args.phase1_lpips_gate_json)

        # Fail-closed validation
        with self.assertRaises(ValueError):
            tr.validate_h2_config(enable_gated_residual_flow=True, clean_label_version="v4")
        with self.assertRaises(ValueError):
            tr.validate_h2_config(
                enable_gated_residual_flow=True,
                clean_label_version="v3",
                clean_v3_tau_dmg=0.92,
                clean_v3_tau_clean=0.80,
            )
        with self.assertRaises(ValueError):
            tr.validate_h2_config(
                enable_gated_residual_flow=True,
                clean_label_version="v3",
                clean_v3_l1_clean_max=0.09,
                clean_v3_l1_dmg_min=0.05,
            )
        with self.assertRaises(ValueError):
            tr.validate_h2_config(enable_gated_residual_flow=True, h2_holdout_slice="invalid")
        with self.assertRaises(ValueError):
            tr.validate_h2_config(enable_gated_residual_flow=False, clean_label_version="v3")
        with self.assertRaises(ValueError):
            tr.validate_h2_config(enable_gated_residual_flow=False, h2_holdout_slice="fresh")

        # Portable signature: default v2/default emits 0 WF35 keys; v3/fresh emits all 6 keys (and never phase1_lpips_gate_json)
        arm_cfg = tr.resolve_effective_loss_config("C")
        cfg_v2 = tr.validate_h2_config(enable_gated_residual_flow=True)
        cfg_v3 = tr.validate_h2_config(
            enable_gated_residual_flow=True,
            clean_label_version="v3",
            h2_holdout_slice="fresh",
        )
        self.assertFalse(tr._is_wf35_active(cfg_v2))
        self.assertTrue(tr._is_wf35_active(cfg_v3))

        sig_kw = dict(
            mode="g2_train_sterile",
            arm="C",
            crop_size=64,
            effective_batch=4,
            total_steps=2,
            seed=42,
            arm_cfg=arm_cfg,
            train_rows_digest="abc",
            code_digest="def",
            teacher_manifest_sha256="ghi",
            context_mode="patch",
            context_margin=128,
            augment=False,
            backbone_sha256="jkl",
        )
        sig_v2 = tr._build_portable_signature(**sig_kw, h2_cfg=cfg_v2)
        sig_v3 = tr._build_portable_signature(**sig_kw, h2_cfg=cfg_v3)
        wf35_sig_keys = (
            "clean_label_version",
            "clean_v3_tau_dmg",
            "clean_v3_tau_clean",
            "clean_v3_l1_clean_max",
            "clean_v3_l1_dmg_min",
            "h2_holdout_slice",
        )
        for k in wf35_sig_keys:
            self.assertNotIn(k, sig_v2)
            self.assertIn(k, sig_v3)
        self.assertNotIn("phase1_lpips_gate_json", sig_v3)

    # ------------------------------------------------------------------ C1: v3 3-class BCE, diagnostics, Phase 2 ~damaged_strict
    def test_02_c1_v3_3class_bce_diagnostics_and_phase2_not_damaged_strict(self) -> None:
        import torch
        from scripts.anime_v3.losses_v3 import compute_delta_flow_clean_reg, compute_gate_loss

        torch.manual_seed(7)
        h, w = 64, 64
        # Build synthetic gt with a dark line and pred_base with distinct damaged, ignore, and clean bands
        gt = torch.full((1, 3, h, w), 0.85, dtype=torch.float32)
        gt[:, :, :, 10:14] = 0.05  # clean dark line
        gt[:, :, :, 30:34] = 0.05  # middle-band dark line (ignore)
        gt[:, :, :, 50:54] = 0.05  # damaged dark line
        pred_base = gt.clone()
        pred_base[:, :, :, 28:36] = (gt[:, :, :, 28:36] - 0.05).clamp(0.0, 1.0)  # moderate shift -> ignore
        pred_base[:, :, :, 46:58] = (gt[:, :, :, 46:58] - 0.35).clamp(0.0, 1.0)  # strong shift -> damaged

        masks_v2 = tr._compute_h2_clean_mask_v2_on_the_fly(
            pred_base,
            gt,
            sigma=tr.WF33_DEFAULT_CLEAN_V2_SIGMA,
            tau=tr.WF33_DEFAULT_CLEAN_V2_TAU,
            use_dark_ridge=True,
            label_version="v2",
        )
        masks_v3 = tr._compute_h2_clean_mask_v2_on_the_fly(
            pred_base,
            gt,
            sigma=tr.WF33_DEFAULT_CLEAN_V2_SIGMA,
            tau=tr.WF33_DEFAULT_CLEAN_V2_TAU,
            use_dark_ridge=True,
            label_version="v3",
            v3_tau_dmg=0.75,
            v3_tau_clean=0.90,
            v3_l1_clean_max=0.03,
            v3_l1_dmg_min=0.07,
        )
        self.assertIn("ignore_mask_v3", masks_v3)
        self.assertIn("ignore_eval_line_v3", masks_v3)
        # Partition check: damaged + clean + ignore == 1
        part_sum = masks_v3["damaged_v2"] + masks_v3["clean_mask_v2"] + masks_v3["ignore_mask_v3"]
        self.assertAlmostEqual(float((part_sum - 1.0).abs().max().item()), 0.0, places=6)

        # Synthetic aux with distinct gate values on damaged / clean / ignore
        gate_logits_full = torch.zeros((1, 1, h, w), dtype=torch.float32, requires_grad=True)
        gate_prob = torch.sigmoid(gate_logits_full)
        delta_flow = torch.full((1, 4, h // 2, w // 2), 0.5, dtype=torch.float32, requires_grad=True)
        aux = {"gate_logits_full": gate_logits_full, "gate_prob": gate_prob, "delta_flow": delta_flow}

        # Verify _compute_h2_gate_diagnostics excludes ignore_mask_v3 from cln_nl_cnt and reports mean_g_ign_line
        diag_v3 = tr._compute_h2_gate_diagnostics(aux, masks_v3)
        expected_cln_nl_cnt = float(
            (masks_v3["clean_mask_v2"].float() * (1.0 - masks_v3["clean_line_v2"].float())).clamp(0.0, 1.0).sum().item()
        )
        self.assertAlmostEqual(diag_v3["cln_nl_cnt"], expected_cln_nl_cnt, places=3)
        self.assertIn("mean_g_ign_line", diag_v3)
        if float(masks_v3["ignore_eval_line_v3"].sum().item()) > 0.0:
            self.assertTrue(math.isfinite(diag_v3["mean_g_ign_line"]))

        # Verify _call_h2_gate_loss passes clean_mask_override on v3 and None on v2
        seen_override: List[Any] = []

        def _spy_gate_loss(*args: Any, **kwargs: Any) -> Dict[str, Any]:
            seen_override.append(kwargs.get("clean_mask_override"))
            return compute_gate_loss(*args, **kwargs)

        cfg_v2 = tr.validate_h2_config(enable_gated_residual_flow=True, clean_label_version="v2")
        cfg_v3 = tr.validate_h2_config(enable_gated_residual_flow=True, clean_label_version="v3")
        _ = tr._call_h2_gate_loss(_spy_gate_loss, aux, masks_v2, cfg_v2)
        _ = tr._call_h2_gate_loss(_spy_gate_loss, aux, masks_v3, cfg_v3)
        self.assertIsNone(seen_override[0])
        self.assertIsNotNone(seen_override[1])
        self.assertAlmostEqual(
            float((seen_override[1] - masks_v3["clean_mask_v2"]).abs().max().item()), 0.0, places=6
        )

        # Verify _call_h2_delta_reg uses ~damaged_strict on v3 (NOT clean_strict)
        seen_reg_clean: List[Any] = []
        seen_reg_line: List[Any] = []

        def _spy_delta_reg(df: Any, cm: Any, clm: Any = None, **kwargs: Any) -> Any:
            seen_reg_clean.append(cm.detach().clone())
            seen_reg_line.append(clm.detach().clone() if clm is not None else kwargs.get("clean_line_mask"))
            return compute_delta_flow_clean_reg(df, cm, clm, **kwargs)

        cfg_v3_lm = tr.validate_h2_config(
            enable_gated_residual_flow=True,
            clean_label_version="v3",
            w_delta_line_mult=3.0,
        )
        _ = tr._call_h2_delta_reg(_spy_delta_reg, aux, masks_v3, cfg_v3_lm)
        not_dmg = (1.0 - masks_v3["damaged_v2"].detach().float()).clamp(0.0, 1.0)
        self.assertAlmostEqual(float((seen_reg_clean[0] - not_dmg).abs().max().item()), 0.0, places=6)
        exp_line = (masks_v3["gt_line"].detach().float() * not_dmg).clamp(0.0, 1.0)
        self.assertAlmostEqual(float((seen_reg_line[0] - exp_line).abs().max().item()), 0.0, places=6)

    # ------------------------------------------------------------------ C1: ho_fresh32 clip-disjoint & fail-closed empty
    def test_03_c1_ho_fresh32_clip_disjoint_and_fail_closed_empty(self) -> None:
        # 200 unique clips -> 20% holdout = 40 unique clips -> default ho32 uses 32 clips, leaving 8 unique clips for fresh
        rows_large = _make_mock_ds_rows(n_clips=200, rows_per_clip=1)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            common_kw = dict(
                mode="g2_train_sterile",
                arm="C",
                train_rows=rows_large,
                data_root=td_p,
                patch_root=td_p,
                teacher_manifest=None,
                teacher_shards_root=None,
                backbone_ckpt=None,
                device="cpu",
                dry_run_mock=True,
                crop_size=64,
                effective_batch=2,
                microbatch=2,
                total_steps=2,
                augment=False,
                seed=42,
                num_workers=0,
                prefetch_factor=1,
                pin_memory=False,
                resume=False,
                save_every_steps=100,
                max_steps_override=1,
                context_mode="patch",
                enable_gated_residual_flow=True,
                gate_warmup_steps=1,
                train_series_filter="DEMON_SLAYER",
                freeze_gate_phase2=True,
                phase1_min_auc=0.0,
                phase1_min_g_dmg=0.0,
                phase1_max_g_cln_line=1.0,
            )
            out_def = td_p / "run_default"
            res_def = tr._run_training_loop(out_dir=out_def, h2_holdout_slice="default", **common_kw)
            self.assertEqual(res_def["holdout_mode"], "g1_ds_clip_disjoint")
            man_def = json.loads((out_def / "phase1_holdout_manifest.json").read_text(encoding="utf-8"))

            out_fresh = td_p / "run_fresh"
            res_fresh = tr._run_training_loop(out_dir=out_fresh, h2_holdout_slice="fresh", **common_kw)
            self.assertEqual(res_fresh["holdout_mode"], "g1_ds_clip_disjoint_fresh")
            self.assertEqual(res_fresh["wf_version"], "wf35")
            man_fresh = json.loads((out_fresh / "phase1_holdout_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(man_def["h2_holdout_slice"], "default")
            self.assertEqual(man_fresh["h2_holdout_slice"], "fresh")
            self.assertTrue(all(r["crop_mode"] == "damage" for r in man_def["rows"]))
            self.assertTrue(all(r["crop_mode"] == "damage" for r in man_fresh["rows"]))

            tr_sub, _ = tr.split_rows_clip_disjoint_holdout(rows_large, holdout_frac=0.20, seed=42)
            tr_clips = {r["clip_id"] for r in tr_sub}
            def_clips = {r["clip_id"] for r in man_def["rows"]}
            fresh_clips = {r["clip_id"] for r in man_fresh["rows"]}
            self.assertGreater(len(fresh_clips), 0)
            self.assertEqual(fresh_clips & def_clips, set())
            self.assertEqual(fresh_clips & tr_clips, set())

            # Fail-closed when too few clips leave fresh_pool empty
            rows_tiny = _make_mock_ds_rows(n_clips=10, rows_per_clip=1)
            small_kw = dict(common_kw)
            small_kw["train_rows"] = rows_tiny
            with self.assertRaises(ValueError):
                tr._run_training_loop(out_dir=td_p / "run_fresh_empty", h2_holdout_slice="fresh", **small_kw)

            # Fail-closed (#810/M4): --h2-holdout-slice fresh without --train-series-filter
            no_filter_kw = dict(common_kw)
            no_filter_kw["train_series_filter"] = ""
            with self.assertRaises(ValueError):
                tr._run_training_loop(out_dir=td_p / "run_fresh_no_filter", h2_holdout_slice="fresh", **no_filter_kw)

            # Fail-closed (B2/M1): resuming wf35 + freeze_gate_phase2 + h2_holdout_slice='fresh' at start_step>=gw WITHOUT gate JSON
            resume_fresh_kw = dict(common_kw)
            resume_fresh_kw["resume"] = True
            resume_fresh_kw["max_steps_override"] = 2
            with self.assertRaises(ValueError):
                tr._run_training_loop(out_dir=out_fresh, h2_holdout_slice="fresh", **resume_fresh_kw)

            # Fail-closed (Rev 3 Claude1 Blocker #1): single-process wf35+fresh+freeze_gate_phase2 with target_stop_step != gw
            # Case A: no --max-steps-override (target_stop_step=total_steps=2 > gw=1)
            no_ovr_kw = dict(common_kw)
            no_ovr_kw["max_steps_override"] = None
            with self.assertRaises(ValueError):
                tr._run_training_loop(out_dir=td_p / "run_fresh_no_ovr", h2_holdout_slice="fresh", **no_ovr_kw)
            # Case B: override > gw (target_stop_step=2 > gw=1)
            hi_ovr_kw = dict(common_kw)
            hi_ovr_kw["max_steps_override"] = 2
            with self.assertRaises(ValueError):
                tr._run_training_loop(out_dir=td_p / "run_fresh_hi_ovr", h2_holdout_slice="fresh", **hi_ovr_kw)
            # Case C: override < gw (target_stop_step=1 < gw=2)
            lo_ovr_kw = dict(common_kw)
            lo_ovr_kw["gate_warmup_steps"] = 2
            lo_ovr_kw["total_steps"] = 3
            lo_ovr_kw["max_steps_override"] = 1
            with self.assertRaises(ValueError):
                tr._run_training_loop(out_dir=td_p / "run_fresh_lo_ovr", h2_holdout_slice="fresh", **lo_ovr_kw)

    # ------------------------------------------------------------------ C1: manifest SHA-256 + split-G1 resume with LPIPS gate
    def test_04_c1_phase1_manifest_sha_and_split_g1_resume_lpips_gate(self) -> None:
        rows = _make_mock_ds_rows(n_clips=25, rows_per_clip=2)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            out_dir = td_p / "split_g1"
            base_kw = dict(
                mode="g2_train_sterile",
                arm="C",
                train_rows=rows,
                data_root=td_p,
                patch_root=td_p,
                out_dir=out_dir,
                teacher_manifest=None,
                teacher_shards_root=None,
                backbone_ckpt=None,
                device="cpu",
                dry_run_mock=True,
                crop_size=64,
                effective_batch=2,
                microbatch=2,
                total_steps=2,
                augment=False,
                seed=42,
                num_workers=0,
                prefetch_factor=1,
                pin_memory=False,
                save_every_steps=100,
                context_mode="patch",
                enable_gated_residual_flow=True,
                gate_arch_version="v2",
                use_dark_ridge_lines=True,
                gate_warmup_steps=1,
                train_series_filter="DEMON_SLAYER",
                freeze_gate_phase2=True,
                clean_label_version="v3",
                clean_v3_tau_dmg=0.0,
                clean_v3_tau_clean=0.0,
                clean_v3_l1_clean_max=0.35,
                clean_v3_l1_dmg_min=0.45,
                phase1_min_auc=0.0,
                phase1_min_g_dmg=0.0,
                phase1_max_g_cln_line=1.0,
            )
            # Step 1: Phase 1 stops at gw=1 via max_steps_override=1
            res1 = tr._run_training_loop(resume=False, max_steps_override=1, **base_kw)
            self.assertEqual(res1["step"], 1)
            self.assertEqual(res1["wf_version"], "wf35")
            self.assertFalse(res1["auto_stopped"])
            self.assertIn("mean_g_ign_line", res1["holdout_eval_history"][0])

            # Verify phase1_holdout_manifest.json schema & canonical SHA-256
            man_path = out_dir / "phase1_holdout_manifest.json"
            self.assertTrue(man_path.is_file())
            man_raw = json.loads(man_path.read_text(encoding="utf-8"))
            self.assertEqual(man_raw["schema_version"], tr.WF35_PHASE1_HOLDOUT_MANIFEST_SCHEMA)
            self.assertEqual(man_raw["seed"], 42 + 999)
            self.assertEqual(man_raw["mode"], "g2_train_sterile")
            self.assertEqual(man_raw["arm"], "C")
            self.assertEqual(man_raw["wf_version"], "wf35")
            self.assertEqual(man_raw["clean_label_version"], "v3")
            self.assertEqual(man_raw["train_series_filter"], "DEMON_SLAYER")
            self.assertEqual(man_raw["h2_holdout_slice"], "default")
            self.assertTrue(len(man_raw["rows"]) > 0 and all(r["crop_mode"] == "damage" for r in man_raw["rows"]))
            body = {k: v for k, v in man_raw.items() if k != "manifest_sha256"}
            expected_man_sha = hashlib.sha256(
                json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            self.assertEqual(man_raw["manifest_sha256"], expected_man_sha)

            import torch
            from scripts.anime_v3.check_wf35_phase1_lpips_gate import get_script_sha256

            ckpt_path = Path(res1["ema_ckpt_path"])
            ckpt_sha = _sha256_file(ckpt_path)
            real_script_sha = get_script_sha256()

            def _write_gate(name: str, **overrides: Any) -> Path:
                payload = {
                    "schema_version": tr.WF35_PHASE1_LPIPS_GATE_SCHEMA,
                    "dry_run_mock": False,
                    "dev_unseen_frames_decoded": 0,
                    "passed": True,
                    "mean_g_ref_cln_eval_ln": 0.08,
                    "auc_ref_dmg_vs_cln_eln": 0.94,
                    "ckpt_sha256": ckpt_sha,
                    "manifest_sha256": expected_man_sha,
                    "script_sha256": real_script_sha,
                }
                payload.update(overrides)
                gp = td_p / name
                gp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                return gp

            # Fail-closed rejections (#808/B1/M2) before valid resume
            for bad_name, bad_ov in (
                ("g_fail.json", {"passed": False}),
                ("g_hi_cln.json", {"mean_g_ref_cln_eval_ln": 0.20}),
                ("g_lo_auc.json", {"auc_ref_dmg_vs_cln_eln": 0.85}),
                ("g_bad_ckpt.json", {"ckpt_sha256": "f" * 64}),
                ("g_bad_man.json", {"manifest_sha256": "e" * 64}),
                ("g_bad_schema.json", {"schema_version": "wrong_schema_v0"}),
                ("g_bad_script.json", {"script_sha256": "0" * 64}),
                ("g_bad_dev_int.json", {"dev_unseen_frames_decoded": 1}),
                ("g_bad_dev_bool.json", {"dev_unseen_frames_decoded": False}),
                ("g_bad_mock_type.json", {"dry_run_mock": "false"}),
            ):
                with self.assertRaises(ValueError):
                    tr._run_training_loop(
                        resume=True,
                        max_steps_override=2,
                        phase1_lpips_gate_json=_write_gate(bad_name, **bad_ov),
                        **base_kw,
                    )

            # Fail-closed (B1): dry_run_mock=True gate JSON rejected when allow_dry_run_mock=False (non-mock resume)
            g_mock_true = _write_gate("g_mock_true.json", dry_run_mock=True)
            with self.assertRaises(ValueError):
                tr._verify_phase1_lpips_gate_json(
                    g_mock_true,
                    out_dir=out_dir,
                    expected_step=1,
                    expected_mode="g2_train_sterile",
                    expected_arm="C",
                    allow_dry_run_mock=False,
                )

            # Fail-closed (M2): ema_ep099.pt from wrong step (step=99 != manifest.step=1) rejected even if SHA matches
            wrong_ep_path = out_dir / "ema_ep099.pt"
            ckpt_obj = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            wrong_meta = dict(ckpt_obj["metadata"])
            wrong_meta["step"] = 99
            torch.save(
                {"ema_state_dict": ckpt_obj["ema_state_dict"], "metadata": wrong_meta},
                wrong_ep_path,
            )
            g_wrong_step = _write_gate("g_wrong_step.json", ckpt_sha256=_sha256_file(wrong_ep_path))
            with self.assertRaises(ValueError):
                tr._verify_phase1_lpips_gate_json(
                    g_wrong_step,
                    out_dir=out_dir,
                    expected_step=1,
                    expected_mode="g2_train_sterile",
                    expected_arm="C",
                    allow_dry_run_mock=False,
                )
            wrong_ep_path.unlink()

            # Fail-closed (#808): passing --phase1-lpips-gate-json on fresh run (resume=False) or start_step < gw
            g_valid = _write_gate("g_ok.json")
            fresh_no_res = dict(base_kw)
            fresh_no_res["out_dir"] = td_p / "split_g1_nores"
            with self.assertRaises(ValueError):
                tr._run_training_loop(resume=False, max_steps_override=1, phase1_lpips_gate_json=g_valid, **fresh_no_res)

            early_dir = td_p / "split_g1_early"
            early_kw = dict(base_kw)
            early_kw["out_dir"] = early_dir
            early_kw["gate_warmup_steps"] = 2
            early_kw["total_steps"] = 3
            tr._run_training_loop(resume=False, max_steps_override=1, **early_kw)
            with self.assertRaises(ValueError):
                tr._run_training_loop(resume=True, max_steps_override=2, phase1_lpips_gate_json=g_valid, **early_kw)

            # Fail-closed (Rev 3): expected_holdout_slice mismatch rejected
            with self.assertRaises(ValueError):
                tr._verify_phase1_lpips_gate_json(
                    g_valid,
                    out_dir=out_dir,
                    expected_step=1,
                    expected_mode="g2_train_sterile",
                    expected_arm="C",
                    expected_holdout_slice="fresh",
                    allow_dry_run_mock=False,
                )

            # Signature mismatch fail-closed when changing clean_v3_tau_clean on resume
            bad_sig_kw = dict(base_kw)
            bad_sig_kw["clean_v3_tau_clean"] = 0.25
            with self.assertRaises(ValueError):
                tr._run_training_loop(
                    resume=True, max_steps_override=2, phase1_lpips_gate_json=g_valid, **bad_sig_kw
                )

            # Valid LPIPS gate JSON allows Phase 2 resume to step 2
            res2 = tr._run_training_loop(
                resume=True, max_steps_override=2, phase1_lpips_gate_json=g_valid, **base_kw
            )
            self.assertEqual(res2["step"], 2)
            self.assertEqual(res2["wf_version"], "wf35")
            self.assertFalse(res2["auto_stopped"])

    # ------------------------------------------------------------------ C1: G0 probe with v3
    def test_05_c1_g0_probe_v3_freeze_gate_phase2(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            res = tr.run_g0_probe(
                data_root=td_p,
                out_dir=td_p / "g0_v3",
                device="cpu",
                dry_run_mock=True,
                enable_gated_residual_flow=True,
                gate_arch_version="v2",
                use_dark_ridge_lines=True,
                freeze_gate_phase2=True,
                clean_label_version="v3",
            )
            self.assertTrue(res["passed"])
            self.assertEqual(res["wf_version"], "wf35")

    # ------------------------------------------------------------------ C2: #805 & #807
    def test_06_c2_805_epoch_snapshot_metadata_and_807_pregate_phase1_guard(self) -> None:
        import torch

        rows = _make_mock_ds_rows(n_clips=10, rows_per_clip=1)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            out_dir = td_p / "ep_snap_run"
            # 10 rows -> 8 train rows / effective_batch=4 -> 2 steps per epoch -> triggers _save_epoch_snapshots(1, 2)
            res = tr._run_training_loop(
                mode="g2_train_sterile",
                arm="C",
                train_rows=rows,
                data_root=td_p,
                patch_root=td_p,
                out_dir=out_dir,
                teacher_manifest=None,
                teacher_shards_root=None,
                backbone_ckpt=None,
                device="cpu",
                dry_run_mock=True,
                crop_size=64,
                effective_batch=4,
                microbatch=4,
                total_steps=2,
                augment=False,
                seed=42,
                num_workers=0,
                prefetch_factor=1,
                pin_memory=False,
                resume=False,
                save_every_steps=100,
                context_mode="patch",
                enable_gated_residual_flow=True,
                gate_arch_version="v2",
                gate_warmup_steps=1,
                train_series_filter="DEMON_SLAYER",
                freeze_gate_phase2=True,
                clean_label_version="v3",
                clean_v3_tau_dmg=0.0,
                clean_v3_tau_clean=0.0,
                clean_v3_l1_clean_max=0.35,
                clean_v3_l1_dmg_min=0.45,
                phase1_min_auc=0.0,
                phase1_min_g_dmg=0.0,
                phase1_max_g_cln_line=1.0,
            )
            self.assertEqual(res["step"], 2)
            ep_ckpt = out_dir / "ema_ep001.pt"
            self.assertTrue(ep_ckpt.is_file(), "ema_ep001.pt must be written on epoch completion")
            ep_obj = torch.load(ep_ckpt, map_location="cpu", weights_only=False)
            ep_meta = ep_obj["metadata"]
            self.assertIn("auto_stopped", ep_meta)
            self.assertIn("phase1_exit_gate_passed", ep_meta)
            self.assertFalse(ep_meta["auto_stopped"])
            self.assertIs(ep_meta["phase1_exit_gate_passed"], True)

            # #807: _verify_ema_ckpt_for_pregate passes on epoch snapshot metadata once at required G2 step/epoch
            ep_obj_pregate = dict(ep_obj)
            ep_obj_pregate["metadata"] = dict(ep_meta)
            ep_obj_pregate["metadata"]["step"] = tr.WF32_PREGATE_REQUIRED_STEP
            ep_obj_pregate["metadata"]["epoch"] = tr.G2_EPOCHS
            ep_obj_pregate["metadata"]["signature"] = {
                **dict(ep_meta.get("signature", {})),
                "total_steps": tr.WF32_PREGATE_REQUIRED_STEP,
            }
            ep_ckpt_pregate = td_p / "ema_ep008_from_snap.pt"
            torch.save(ep_obj_pregate, ep_ckpt_pregate)
            sha_ok, step_ok = tr._verify_ema_ckpt_for_pregate(ep_ckpt_pregate)
            self.assertEqual(sha_ok, _sha256_file(ep_ckpt_pregate))
            self.assertEqual(step_ok, tr.WF32_PREGATE_REQUIRED_STEP)

            # #807: reject wf34/wf35 + freeze_gate_phase2=True when phase1_exit_gate_passed is None or False or auto_stopped!=False
            def _save_fake_ckpt(name: str, meta: Dict[str, Any]) -> Path:
                p = td_p / name
                torch.save(
                    {"ema_state_dict": {"alpha_raw": torch.tensor(0.0)}, "metadata": meta},
                    p,
                )
                return p

            for ver in ("wf34", "wf35"):
                base_meta = {
                    "wf_version": ver,
                    "mode": "g2_train_sterile",
                    "arm": "C",
                    "step": tr.WF32_PREGATE_REQUIRED_STEP,
                    "epoch": tr.G2_EPOCHS,
                    "signature": {
                        "freeze_gate_phase2": True,
                        "total_steps": tr.WF32_PREGATE_REQUIRED_STEP,
                    },
                    "auto_stopped": False,
                    "phase1_exit_gate_passed": True,
                }
                tr._verify_ema_ckpt_for_pregate(_save_fake_ckpt(f"{ver}_ok.pt", dict(base_meta)))
                for bad_field, bad_val in (
                    ("phase1_exit_gate_passed", None),
                    ("phase1_exit_gate_passed", False),
                    ("auto_stopped", True),
                    ("auto_stopped", None),
                ):
                    m_bad = dict(base_meta)
                    m_bad[bad_field] = bad_val
                    with self.assertRaises(ValueError):
                        tr._verify_ema_ckpt_for_pregate(_save_fake_ckpt(f"{ver}_bad_{bad_field}_{bad_val}.pt", m_bad))

            # #807 fallback: schema_version='ifnet_anime_v3_h2_v2' + freeze_gate_phase2=True without wf_version must still fail-closed
            h2_v2_no_wf = td_p / "h2_v2_no_wf.pt"
            torch.save(
                {
                    "schema_version": "ifnet_anime_v3_h2_v2",
                    "ema_state_dict": {"alpha_raw": torch.tensor(0.0)},
                    "metadata": {
                        "mode": "g2_train_sterile",
                        "arm": "C",
                        "step": tr.WF32_PREGATE_REQUIRED_STEP,
                        "epoch": tr.G2_EPOCHS,
                        "signature": {
                            "freeze_gate_phase2": True,
                            "total_steps": tr.WF32_PREGATE_REQUIRED_STEP,
                        },
                        "auto_stopped": False,
                        "phase1_exit_gate_passed": None,
                    },
                },
                h2_v2_no_wf,
            )
            with self.assertRaises(ValueError):
                tr._verify_ema_ckpt_for_pregate(h2_v2_no_wf)

            # Backward-compatible: legacy wf33 without those keys is still accepted
            legacy_meta = {
                "wf_version": "wf33",
                "mode": "g2_train_sterile",
                "arm": "C",
                "step": tr.WF32_PREGATE_REQUIRED_STEP,
                "epoch": tr.G2_EPOCHS,
                "signature": {"total_steps": tr.WF32_PREGATE_REQUIRED_STEP},
            }
            leg_path = _save_fake_ckpt("wf33_legacy.pt", legacy_meta)
            sha_leg, step_leg = tr._verify_ema_ckpt_for_pregate(leg_path)
            self.assertEqual(sha_leg, _sha256_file(leg_path))
            self.assertEqual(step_leg, tr.WF32_PREGATE_REQUIRED_STEP)

    # ------------------------------------------------------------------ C2: #806
    def test_07_c2_806_is_wf34_active_fallback_and_dynamic_w_gate_defaults(self) -> None:
        from scripts.anime_v3 import losses_v3

        self.assertEqual(
            tr._get_default_w_gate_pixel_weighted(),
            (
                float(losses_v3.DEFAULT_W_GATE_DMG),
                float(losses_v3.DEFAULT_W_GATE_CLEAN),
                float(losses_v3.DEFAULT_W_GATE_CLEAN_LINE),
            ),
        )

        # All defaults -> _is_wf34_active == False
        cfg_def = tr.validate_h2_config(enable_gated_residual_flow=True)
        self.assertFalse(tr._is_wf34_active(cfg_def))

        # Each WF34-only fallback parameter activates _is_wf34_active == True
        for overrides in (
            {"w_gate_dmg": 3.0},
            {"w_gate_clean": 1.5},
            {"w_gate_clean_line": 6.0},
            {"lr_gate_p1": 1e-4},
            {"wd_gate": 1e-3},
            {"gate_dropout": 0.1},
        ):
            cfg_x = tr.validate_h2_config(enable_gated_residual_flow=True, **overrides)
            self.assertTrue(tr._is_wf34_active(cfg_x), f"_is_wf34_active must be True for {overrides}")


if __name__ == "__main__":
    unittest.main()
