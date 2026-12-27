"""WF #36 Paket C unit tests (`scripts/train_ifnet_anime_v3.py`):
- WF #36 CLI/config, signature, & static invariants (0 AST assert, 0 LPIPS, torch_on_import == False)
- Immutable Phase-1 snapshot (`phase1_exit_ema_step{gw}.pt` & `phase1_exit_state_step{gw}.pt`)
- `--init-from-phase1-state` (whitelisted Phase-2 diffs pass; non-whitelisted diffs / damage_gate SHA mismatch / out_dir==phase1_dir / --resume fail-closed)
- Regular `--resume` remains strictly symmetric
- Phase-2 holdout `delta_l1_clean` logging & 2-strike abort on clean_nl drift / delta_l1_clean
- Minor #813 (mandatory manifest fields) & #815 (`require_wf35_fresh is True` on v3+fresh)
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.train_ifnet_anime_v3 as tr


def _make_mock_ds_rows(n_clips: int = 200, rows_per_clip: int = 1) -> List[Dict[str, Any]]:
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


class TestWF36TrainInitAndMinors(unittest.TestCase):
    def test_01_static_invariants_wf36_cli_defaults_validation_and_signature(self) -> None:
        trainer_path = REPO_ROOT / "scripts" / "train_ifnet_anime_v3.py"
        src = trainer_path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        self.assertEqual(asserts, [], f"Trainer must have 0 AST assert, found: {asserts}")

        lpips_imports = [
            i + 1
            for i, line in enumerate(src.splitlines())
            if re.search(r"\bimport\s+lpips\b|\bfrom\s+lpips\b", line)
        ]
        self.assertEqual(lpips_imports, [], f"Trainer must have 0 LPIPS imports, found: {lpips_imports}")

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

        # CLI defaults preserve WF #30-35 bit-identically
        args = tr.build_arg_parser().parse_args(["--out-dir", "tmp_out"])
        self.assertFalse(args.enable_gated_twin_mask)
        self.assertAlmostEqual(args.w_mask_clean_reg, 0.0, places=6)
        self.assertAlmostEqual(args.w_mask_tv, 0.0, places=6)
        self.assertIsNone(args.phase2_max_clean_nl_drift_px)
        self.assertIsNone(args.phase2_max_delta_l1_clean)
        self.assertIsNone(args.init_from_phase1_state)

        # Fail-closed validation
        with self.assertRaises(ValueError):
            tr.validate_h2_config(enable_gated_residual_flow=True, w_mask_clean_reg=0.02, enable_gated_twin_mask=False)
        with self.assertRaises(ValueError):
            tr.validate_h2_config(enable_gated_residual_flow=True, w_mask_tv=0.01, enable_gated_twin_mask=False)
        with self.assertRaises(ValueError):
            tr.validate_h2_config(enable_gated_residual_flow=True, phase2_max_clean_nl_drift_px=0.0)
        with self.assertRaises(ValueError):
            tr.validate_h2_config(enable_gated_residual_flow=True, phase2_max_delta_l1_clean=-0.01)
        with self.assertRaises(ValueError):
            tr.validate_h2_config(enable_gated_residual_flow=False, enable_gated_twin_mask=True)

        # Portable signature: default emits 0 WF36 keys; WF36 active binds all 5 WF36 keys
        arm_cfg = tr.resolve_effective_loss_config("C")
        cfg_35 = tr.validate_h2_config(enable_gated_residual_flow=True, clean_label_version="v3", h2_holdout_slice="fresh")
        cfg_36 = tr.validate_h2_config(
            enable_gated_residual_flow=True,
            clean_label_version="v3",
            h2_holdout_slice="fresh",
            enable_gated_twin_mask=True,
            w_mask_clean_reg=0.02,
            phase2_max_clean_nl_drift_px=0.30,
        )
        self.assertFalse(tr._is_wf36_active(cfg_35))
        self.assertTrue(tr._is_wf36_active(cfg_36))

        sig_kw = dict(
            mode="g2_train_sterile",
            arm="C",
            crop_size=64,
            effective_batch=4,
            total_steps=3,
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
        sig_35 = tr._build_portable_signature(**sig_kw, h2_cfg=cfg_35)
        sig_36 = tr._build_portable_signature(**sig_kw, h2_cfg=cfg_36)
        wf36_keys = (
            "enable_gated_twin_mask",
            "w_mask_clean_reg",
            "w_mask_tv",
            "phase2_max_clean_nl_drift_px",
            "phase2_max_delta_l1_clean",
        )
        for k in wf36_keys:
            self.assertNotIn(k, sig_35)
            self.assertIn(k, sig_36)
        self.assertNotIn("init_from_phase1_state", sig_36)

    def test_02_immutable_phase1_snapshot_and_init_from_phase1_state(self) -> None:
        import torch
        from scripts.anime_v3.check_wf35_phase1_lpips_gate import get_script_sha256

        rows = _make_mock_ds_rows(n_clips=200, rows_per_clip=1)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            p1_dir = td_p / "phase1_step1"
            base_kw = dict(
                mode="g2_train_sterile",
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
                effective_batch=4,
                microbatch=4,
                total_steps=3,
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
                h2_holdout_slice="fresh",
                phase1_min_auc=0.0,
                phase1_min_g_dmg=0.0,
                phase1_max_g_cln_line=1.0,
            )
            res_p1 = tr._run_training_loop(out_dir=p1_dir, resume=False, max_steps_override=1, **base_kw)
            self.assertEqual(res_p1["step"], 1)
            self.assertFalse(res_p1["auto_stopped"])

            p1_ema = p1_dir / "phase1_exit_ema_step1.pt"
            p1_state = p1_dir / "phase1_exit_state_step1.pt"
            self.assertTrue(p1_ema.is_file(), "Immutable phase1_exit_ema_step1.pt must be written")
            self.assertTrue(p1_state.is_file(), "Immutable phase1_exit_state_step1.pt must be written")
            p1_ema_sha = _sha256_file(p1_ema)
            p1_state_sha = _sha256_file(p1_state)

            man_raw = json.loads((p1_dir / "phase1_holdout_manifest.json").read_text(encoding="utf-8"))
            gate_json = td_p / "phase1_lpips_gate_ok.json"
            gate_json.write_text(
                json.dumps(
                    {
                        "schema_version": tr.WF35_PHASE1_LPIPS_GATE_SCHEMA,
                        "dry_run_mock": False,
                        "require_wf35_fresh": True,
                        "dev_unseen_frames_decoded": 0,
                        "passed": True,
                        "mean_g_ref_cln_eval_ln": 0.08,
                        "auc_ref_dmg_vs_cln_eln": 0.95,
                        "ckpt_sha256": p1_ema_sha,
                        "manifest_sha256": man_raw["manifest_sha256"],
                        "script_sha256": get_script_sha256(),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            # Fail-closed: out_dir == phase1_dir
            with self.assertRaises(ValueError):
                tr._run_training_loop(
                    out_dir=p1_dir,
                    resume=False,
                    init_from_phase1_state=p1_dir,
                    phase1_lpips_gate_json=gate_json,
                    **base_kw,
                )

            # Fail-closed: resume=True combined with init_from_phase1_state
            with self.assertRaises(ValueError):
                tr._run_training_loop(
                    out_dir=td_p / "bad_resume_combo",
                    resume=True,
                    init_from_phase1_state=p1_dir,
                    phase1_lpips_gate_json=gate_json,
                    **base_kw,
                )

            # Fail-closed: non-whitelisted diff (seed=99)
            bad_seed_kw = dict(base_kw)
            bad_seed_kw["seed"] = 99
            with self.assertRaises(ValueError):
                tr._run_training_loop(
                    out_dir=td_p / "bad_seed",
                    resume=False,
                    init_from_phase1_state=p1_dir,
                    phase1_lpips_gate_json=gate_json,
                    **bad_seed_kw,
                )

            # Fail-closed: non-whitelisted diff (w_gate=2.5)
            bad_wgate_kw = dict(base_kw)
            bad_wgate_kw["w_gate"] = 2.5
            with self.assertRaises(ValueError):
                tr._run_training_loop(
                    out_dir=td_p / "bad_wgate",
                    resume=False,
                    init_from_phase1_state=p1_dir,
                    phase1_lpips_gate_json=gate_json,
                    **bad_wgate_kw,
                )

            # Fail-closed: tampered damage_gate tensor in phase1_exit_state_step1.pt
            tamper_dir = td_p / "p1_tampered"
            shutil.copytree(p1_dir, tamper_dir)
            tamper_st_p = tamper_dir / "phase1_exit_state_step1.pt"
            st_obj = torch.load(str(tamper_st_p), map_location="cpu", weights_only=True)
            dg_key = next(k for k in st_obj["model_state_dict"].keys() if k.startswith("damage_gate."))
            st_obj["model_state_dict"][dg_key] = st_obj["model_state_dict"][dg_key] + 1.0
            torch.save(st_obj, tamper_st_p)
            with self.assertRaises(ValueError):
                tr._run_training_loop(
                    out_dir=td_p / "bad_dg_sha",
                    resume=False,
                    init_from_phase1_state=tamper_dir,
                    phase1_lpips_gate_json=gate_json,
                    **base_kw,
                )

            # Success: whitelisted Phase-2 diffs pass and advance step 1 -> 2, leaving phase1_dir immutable
            arm_f_dir = td_p / "arm_f"
            arm_f_kw = dict(base_kw)
            arm_f_kw.update(
                {
                    "lr_backbone": 2e-4,
                    "w_teacher_flow": 0.01,
                    "w_delta_clean_reg": 0.02,
                    "phase2_max_clean_line_drift_px": 0.15,
                    "phase2_max_clean_nl_drift_px": 0.30,
                    "phase2_max_delta_l1_clean": 0.50,
                }
            )
            res_f = tr._run_training_loop(
                out_dir=arm_f_dir,
                resume=False,
                max_steps_override=2,
                init_from_phase1_state=p1_dir,
                phase1_lpips_gate_json=gate_json,
                **arm_f_kw,
            )
            self.assertEqual(res_f["step"], 2)
            self.assertEqual(res_f["wf_version"], "wf36")
            self.assertFalse(res_f["auto_stopped"])
            self.assertEqual(_sha256_file(p1_ema), p1_ema_sha)
            self.assertEqual(_sha256_file(p1_state), p1_state_sha)

            # Regular --resume remains strictly symmetric (rejects even whitelisted Phase-2 diff!)
            bad_resume_kw = dict(arm_f_kw)
            bad_resume_kw["w_delta_clean_reg"] = 0.03
            with self.assertRaises(ValueError):
                tr._run_training_loop(
                    out_dir=arm_f_dir,
                    resume=True,
                    max_steps_override=3,
                    phase1_lpips_gate_json=gate_json,
                    **bad_resume_kw,
                )

    def test_03_holdout_delta_l1_clean_logging_and_phase2_nl_drift_abort(self) -> None:
        from scripts.anime_v3.check_wf35_phase1_lpips_gate import get_script_sha256

        rows = _make_mock_ds_rows(n_clips=16, rows_per_clip=1)
        # 16 rows -> 80% = 12 train rows / effective_batch=4 -> 3 steps/epoch -> Phase 2 evaluates on every 3 steps & final step
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            out_dir = td_p / "p2_abort"
            kw = dict(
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
                total_steps=7,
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
                use_dark_ridge_lines=True,
                gate_warmup_steps=1,
                train_series_filter="DEMON_SLAYER",
                freeze_gate_phase2=True,
                clean_label_version="v3",
                clean_v3_tau_dmg=0.0,
                clean_v3_tau_clean=0.0,
                clean_v3_l1_clean_max=0.35,
                clean_v3_l1_dmg_min=0.45,
                h2_holdout_slice="default",
                phase1_min_auc=0.0,
                phase1_min_g_dmg=0.0,
                phase1_max_g_cln_line=1.0,
                phase2_max_clean_line_drift_px=100.0,
                phase2_max_clean_nl_drift_px=1e-9,
                phase2_max_delta_l1_clean=100.0,
            )
            # Trigger 2 consecutive strikes on clean_nl drift (steps 4 & 7: steps_per_ep=3, gw=1 -> (step-1)%3==0 at 4, 7)
            res = tr._run_training_loop(**kw)
            self.assertEqual(res["wf_version"], "wf36")
            p2_recs = [r for r in res["holdout_eval_history"] if not r["is_warmup_diagnostic"]]
            self.assertGreaterEqual(len(p2_recs), 2)
            for rec in p2_recs:
                self.assertIn("delta_l1_clean", rec)
                self.assertTrue(math.isfinite(rec["delta_l1_clean"]))
            self.assertTrue(res["auto_stopped"], "2 consecutive strikes on clean_nl drift must trigger auto-stop")
            self.assertIn("mean_drift_cln_nl_px", str(res["auto_stop_reason"]))

    def test_04_minors_813_and_815_fail_closed(self) -> None:
        from scripts.anime_v3.check_wf35_phase1_lpips_gate import get_script_sha256

        rows = _make_mock_ds_rows(n_clips=200, rows_per_clip=1)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            p1_dir = td_p / "p1_813_815"
            kw = dict(
                mode="g2_train_sterile",
                arm="C",
                train_rows=rows,
                data_root=td_p,
                patch_root=td_p,
                out_dir=p1_dir,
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
                max_steps_override=1,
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
                h2_holdout_slice="fresh",
                phase1_min_auc=0.0,
                phase1_min_g_dmg=0.0,
                phase1_max_g_cln_line=1.0,
            )
            tr._run_training_loop(**kw)
            p1_ema = p1_dir / "phase1_exit_ema_step1.pt"
            p1_ema_sha = _sha256_file(p1_ema)
            man_p = p1_dir / "phase1_holdout_manifest.json"
            orig_man = json.loads(man_p.read_text(encoding="utf-8"))
            real_script_sha = get_script_sha256()

            def _write_gate(name: str, man_sha: str, **ov: Any) -> Path:
                payload = {
                    "schema_version": tr.WF35_PHASE1_LPIPS_GATE_SCHEMA,
                    "dry_run_mock": False,
                    "require_wf35_fresh": True,
                    "dev_unseen_frames_decoded": 0,
                    "passed": True,
                    "mean_g_ref_cln_eval_ln": 0.08,
                    "auc_ref_dmg_vs_cln_eln": 0.95,
                    "ckpt_sha256": p1_ema_sha,
                    "manifest_sha256": man_sha,
                    "script_sha256": real_script_sha,
                }
                payload.update(ov)
                gp = td_p / name
                gp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                return gp

            # #815: require_wf35_fresh=False or missing rejected on v3+fresh
            for bad_req in (False, None):
                gp_bad = _write_gate(f"g_815_{bad_req}.json", orig_man["manifest_sha256"], require_wf35_fresh=bad_req)
                with self.assertRaises(ValueError):
                    tr._verify_phase1_lpips_gate_json(
                        gp_bad,
                        out_dir=p1_dir,
                        expected_step=1,
                        expected_mode="g2_train_sterile",
                        expected_arm="C",
                        expected_holdout_slice="fresh",
                        expected_clean_label_version="v3",
                        require_wf35_fresh=True,
                        allow_dry_run_mock=False,
                    )

            # #813: deleting or emptying any mandatory manifest field (with recomputed SHA!) is rejected fail-closed
            for field in ("mode", "arm", "wf_version", "clean_label_version", "h2_holdout_slice"):
                for mode_mut in ("delete", "empty"):
                    mut_dir = td_p / f"mut_{field}_{mode_mut}"
                    shutil.copytree(p1_dir, mut_dir)
                    mut_man = dict(orig_man)
                    mut_man.pop("manifest_sha256", None)
                    if mode_mut == "delete":
                        mut_man.pop(field, None)
                    else:
                        mut_man[field] = "  "
                    new_sha = hashlib.sha256(
                        json.dumps(mut_man, sort_keys=True, separators=(",", ":")).encode("utf-8")
                    ).hexdigest()
                    mut_man["manifest_sha256"] = new_sha
                    (mut_dir / "phase1_holdout_manifest.json").write_text(json.dumps(mut_man), encoding="utf-8")
                    gp_mut = _write_gate(f"g_813_{field}_{mode_mut}.json", new_sha)
                    with self.assertRaises(ValueError):
                        tr._verify_phase1_lpips_gate_json(
                            gp_mut,
                            out_dir=mut_dir,
                            expected_step=1,
                            expected_mode="g2_train_sterile",
                            expected_arm="C",
                            expected_holdout_slice="fresh",
                            expected_clean_label_version="v3",
                            require_wf35_fresh=True,
                            allow_dry_run_mock=False,
                        )

            # Valid #813/#815 passes cleanly
            gp_ok = _write_gate("g_813_815_ok.json", orig_man["manifest_sha256"])
            out_ok = tr._verify_phase1_lpips_gate_json(
                gp_ok,
                out_dir=p1_dir,
                expected_step=1,
                expected_mode="g2_train_sterile",
                expected_arm="C",
                expected_holdout_slice="fresh",
                expected_clean_label_version="v3",
                require_wf35_fresh=True,
                allow_dry_run_mock=False,
            )
            self.assertTrue(out_ok["passed"])

    def test_05_g0_probe_wf36_and_gated_twin_mask_wiring(self) -> None:
        import torch

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            res = tr.run_g0_probe(
                data_root=td_p,
                out_dir=td_p / "g0_wf36",
                device="cpu",
                dry_run_mock=True,
                enable_gated_residual_flow=True,
                gate_arch_version="v2",
                use_dark_ridge_lines=True,
                freeze_gate_phase2=True,
                clean_label_version="v3",
                phase2_max_clean_nl_drift_px=0.30,
            )
            self.assertTrue(res["passed"])
            self.assertEqual(res["wf_version"], "wf36")

        # Verify _build_h2_model passes enable_gated_twin_mask ONLY when True
        seen_kw: List[Dict[str, Any]] = []

        def _spy_build(**kw: Any) -> str:
            seen_kw.append(dict(kw))
            return "ok"

        cfg_off = tr.validate_h2_config(enable_gated_residual_flow=True, enable_gated_twin_mask=False)
        cfg_on = tr.validate_h2_config(
            enable_gated_residual_flow=True, enable_gated_twin_mask=True, w_mask_clean_reg=0.02, w_mask_tv=0.01
        )
        tr._build_h2_model(_spy_build, backbone_ckpt_path=None, device="cpu", h2_cfg=cfg_off)
        tr._build_h2_model(_spy_build, backbone_ckpt_path=None, device="cpu", h2_cfg=cfg_on)
        self.assertNotIn("enable_gated_twin_mask", seen_kw[0])
        self.assertIs(seen_kw[1].get("enable_gated_twin_mask"), True)

        # Verify _call_h2_mask_reg returns None when disabled, and dispatches with ~damaged_strict on v3
        dm = torch.ones((1, 1, 8, 8), dtype=torch.float32) * 0.5
        dmg = torch.zeros((1, 1, 8, 8), dtype=torch.float32)
        dmg[:, :, :4, :] = 1.0
        cln_strict = torch.zeros((1, 1, 8, 8), dtype=torch.float32)
        cln_strict[:, :, 6:, :] = 1.0  # rows 4..5 are ignore
        self.assertIsNone(tr._call_h2_mask_reg({"delta_mask_logit": dm}, {"damaged_v2": dmg, "clean_mask_v2": cln_strict}, cfg_off))

        cfg_v3_on = tr.validate_h2_config(
            enable_gated_residual_flow=True,
            clean_label_version="v3",
            enable_gated_twin_mask=True,
            w_mask_clean_reg=0.02,
            w_mask_tv=0.05,
        )
        captured: List[Any] = []

        def _fake_mask_reg(d_in: Any, c_in: Any, *, w_tv: float = 0.0) -> Any:
            captured.append((d_in, c_in, w_tv))
            return (d_in ** 2 * c_in).mean()

        with mock.patch("scripts.anime_v3.losses_v3.compute_mask_clean_reg", side_effect=_fake_mask_reg, create=True):
            out_r = tr._call_h2_mask_reg(
                {"delta_mask_logit": dm},
                {"damaged_v2": dmg, "clean_mask_v2": cln_strict},
                cfg_v3_on,
            )
        self.assertIsNotNone(out_r)
        self.assertEqual(len(captured), 1)
        not_dmg = 1.0 - dmg
        self.assertAlmostEqual(float((captured[0][1] - not_dmg).abs().max().item()), 0.0, places=6)
        self.assertAlmostEqual(captured[0][2], 0.05, places=6)

    def test_06_rev2_hardening_820_821_822_823(self) -> None:
        import torch
        from scripts.anime_v3.check_wf35_phase1_lpips_gate import get_script_sha256

        rows = _make_mock_ds_rows(n_clips=12, rows_per_clip=1)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            p1_dir = td_p / "p1_rev2"
            base_kw = dict(
                mode="g2_train_sterile",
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
                effective_batch=4,
                microbatch=4,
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
                h2_holdout_slice="default",
                phase1_min_auc=0.0,
                phase1_min_g_dmg=0.0,
                phase1_max_g_cln_line=1.0,
                w_gate=1.0,
            )
            tr._run_training_loop(out_dir=p1_dir, resume=False, max_steps_override=1, **base_kw)
            p1_ema = p1_dir / "phase1_exit_ema_step1.pt"
            p1_state = p1_dir / "phase1_exit_state_step1.pt"
            main_ema = p1_dir / "ema_g2_train_sterile_C.pt"
            p1_ema_sha = _sha256_file(p1_ema)
            p1_state_sha = _sha256_file(p1_state)

            # Ensure main_ema has a distinct SHA from p1_ema while remaining a valid step=1 EMA checkpoint
            main_obj = torch.load(str(main_ema), map_location="cpu", weights_only=True)
            main_obj["metadata"]["rev2_distinct_tag"] = "main_ema_not_p1_exit"
            torch.save(main_obj, main_ema)
            main_ema_sha = _sha256_file(main_ema)
            self.assertNotEqual(main_ema_sha, p1_ema_sha)

            man = json.loads((p1_dir / "phase1_holdout_manifest.json").read_text(encoding="utf-8"))
            real_script_sha = get_script_sha256()

            def _mk_gate(name: str, ckpt_sha: str) -> Path:
                gp = td_p / name
                gp.write_text(
                    json.dumps(
                        {
                            "schema_version": tr.WF35_PHASE1_LPIPS_GATE_SCHEMA,
                            "dry_run_mock": True,
                            "require_wf35_fresh": False,
                            "dev_unseen_frames_decoded": 0,
                            "passed": True,
                            "mean_g_ref_cln_eval_ln": 0.08,
                            "auc_ref_dmg_vs_cln_eln": 0.95,
                            "ckpt_sha256": ckpt_sha,
                            "manifest_sha256": man["manifest_sha256"],
                            "script_sha256": real_script_sha,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                return gp

            gate_p1 = _mk_gate("gate_p1.json", p1_ema_sha)
            gate_main = _mk_gate("gate_main.json", main_ema_sha)

            # #820: gate pointing to ema_g2_train_sterile_C.pt passes legacy fallback (required_ckpt_path=None)
            # but is REJECTED fail-closed when required_ckpt_path=p1_ema or via --init-from-phase1-state.
            ok_legacy = tr._verify_phase1_lpips_gate_json(
                gate_main,
                out_dir=p1_dir,
                expected_step=1,
                expected_mode="g2_train_sterile",
                expected_arm="C",
                expected_holdout_slice="default",
                expected_clean_label_version="v3",
                require_wf35_fresh=False,
                allow_dry_run_mock=True,
            )
            self.assertTrue(ok_legacy["passed"])
            with self.assertRaises(ValueError):
                tr._verify_phase1_lpips_gate_json(
                    gate_main,
                    out_dir=p1_dir,
                    expected_step=1,
                    expected_mode="g2_train_sterile",
                    expected_arm="C",
                    expected_holdout_slice="default",
                    expected_clean_label_version="v3",
                    require_wf35_fresh=False,
                    allow_dry_run_mock=True,
                    required_ckpt_path=p1_ema,
                )
            with self.assertRaises(ValueError):
                tr._run_training_loop(
                    out_dir=td_p / "bad_820_fallback",
                    resume=False,
                    max_steps_override=2,
                    init_from_phase1_state=p1_dir,
                    phase1_lpips_gate_json=gate_main,
                    **base_kw,
                )

            # #821 (a): re-running Phase 1 into same p1_dir must fail-closed with FileExistsError (write-once snapshot)
            with self.assertRaises(FileExistsError):
                tr._run_training_loop(out_dir=p1_dir, resume=False, max_steps_override=1, **base_kw)
            self.assertEqual(_sha256_file(p1_ema), p1_ema_sha)
            self.assertEqual(_sha256_file(p1_state), p1_state_sha)

            # #821 (b): parent/child directory overlap between phase1_dir and out_dir rejected fail-closed
            for bad_out in (p1_dir / "nested_child", p1_dir.parent):
                with self.assertRaises(ValueError):
                    tr._run_training_loop(
                        out_dir=bad_out,
                        resume=False,
                        max_steps_override=2,
                        init_from_phase1_state=p1_dir,
                        phase1_lpips_gate_json=gate_p1,
                        **base_kw,
                    )

            # #822: missing/None/empty RNG state in phase1_exit_state_step1.pt rejected fail-closed
            for rng_key, bad_val in (
                ("torch_cpu_rng", None),
                ("py_random_state", None),
                ("np_random_state", None),
                ("np_random_state", {}),
            ):
                mut_dir = td_p / f"p1_bad_rng_{rng_key}_{type(bad_val).__name__}"
                shutil.copytree(p1_dir, mut_dir)
                st_p = mut_dir / "phase1_exit_state_step1.pt"
                st_obj = torch.load(str(st_p), map_location="cpu", weights_only=True)
                st_obj[rng_key] = bad_val
                torch.save(st_obj, st_p)
                with self.assertRaises(ValueError):
                    tr._run_training_loop(
                        out_dir=td_p / f"out_bad_rng_{rng_key}_{type(bad_val).__name__}",
                        resume=False,
                        max_steps_override=2,
                        init_from_phase1_state=mut_dir,
                        phase1_lpips_gate_json=gate_p1,
                        **base_kw,
                    )

            # #823: NaN / Inf in float signature field rejected fail-closed in both train_state & phase1_init_state
            orig_st = torch.load(str(p1_state), map_location="cpu", weights_only=True)
            orig_sig = dict(orig_st["signature"])
            for bad_f in (float("nan"), float("inf"), float("-inf")):
                nan_st_p = td_p / f"st_bad_float_{str(bad_f)}.pt"
                bad_st = dict(orig_st)
                bad_sig = dict(orig_sig)
                bad_sig["w_gate"] = bad_f
                bad_st["signature"] = bad_sig
                torch.save(bad_st, nan_st_p)
                with self.assertRaises(ValueError):
                    tr._load_and_validate_train_state(nan_st_p, expected_signature=orig_sig)
                with self.assertRaises(ValueError):
                    tr._load_and_validate_phase1_init_state(nan_st_p, expected_signature=orig_sig)

            exp_nan_sig = dict(orig_sig)
            exp_nan_sig["w_gate"] = float("nan")
            with self.assertRaises(ValueError):
                tr._load_and_validate_train_state(p1_state, expected_signature=exp_nan_sig)
            with self.assertRaises(ValueError):
                tr._load_and_validate_phase1_init_state(p1_state, expected_signature=exp_nan_sig)

    def test_07_rev3_preflight_828_and_atomic_write_once_829(self) -> None:
        import torch
        from scripts.anime_v3.check_wf35_phase1_lpips_gate import get_script_sha256

        rows = _make_mock_ds_rows(n_clips=12, rows_per_clip=1)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            p1_dir = td_p / "p1_rev3"
            base_kw = dict(
                mode="g2_train_sterile",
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
                effective_batch=4,
                microbatch=4,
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
                h2_holdout_slice="default",
                phase1_min_auc=0.0,
                phase1_min_g_dmg=0.0,
                phase1_max_g_cln_line=1.0,
                w_gate=1.0,
            )
            tr._run_training_loop(out_dir=p1_dir, resume=False, max_steps_override=1, **base_kw)

            p1_lock = p1_dir / ".phase1_exit_snapshot_step1.lock"
            p1_ema = p1_dir / "phase1_exit_ema_step1.pt"
            p1_state = p1_dir / "phase1_exit_state_step1.pt"
            self.assertTrue(p1_lock.is_file(), "#829 permanent snapshot lock must exist after Phase 1")

            # Seed legacy artifacts that _cleanup_no_resume_artifacts would delete if #828 failed to run pre-flight
            last_st = p1_dir / "last_state.pt"
            ep_st = p1_dir / "state_ep001.pt"
            ep_ema = p1_dir / "ema_ep001.pt"
            ep_st.write_bytes(b"ep_state_sentinel_828")
            ep_ema.write_bytes(b"ep_ema_sentinel_828")
            self.assertTrue(last_st.is_file())
            watched = {p: _sha256_file(p) for p in (last_st, ep_st, ep_ema, p1_ema, p1_state, p1_lock)}

            man = json.loads((p1_dir / "phase1_holdout_manifest.json").read_text(encoding="utf-8"))
            gate_p1 = td_p / "gate_p1_rev3.json"
            gate_p1.write_text(
                json.dumps(
                    {
                        "schema_version": tr.WF35_PHASE1_LPIPS_GATE_SCHEMA,
                        "dry_run_mock": True,
                        "require_wf35_fresh": False,
                        "dev_unseen_frames_decoded": 0,
                        "passed": True,
                        "mean_g_ref_cln_eval_ln": 0.08,
                        "auc_ref_dmg_vs_cln_eln": 0.95,
                        "ckpt_sha256": _sha256_file(p1_ema),
                        "manifest_sha256": man["manifest_sha256"],
                        "script_sha256": get_script_sha256(),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            # #828: overlap out_dir == p1_dir, child, and parent with resume=False MUST fail BEFORE cleanup/mkdir
            nested_child = p1_dir / "nested_child_828"
            for bad_out in (p1_dir, nested_child, p1_dir.parent):
                with self.assertRaises(ValueError):
                    tr._run_training_loop(
                        out_dir=bad_out,
                        resume=False,
                        max_steps_override=2,
                        init_from_phase1_state=p1_dir,
                        phase1_lpips_gate_json=gate_p1,
                        **base_kw,
                    )
            self.assertFalse(nested_child.exists(), "#828 nested child out_dir must NOT be created on pre-flight rejection")
            for wp, expected_sha in watched.items():
                self.assertTrue(wp.is_file(), f"#828 artifact deleted prematurely: {wp.name}")
                self.assertEqual(_sha256_file(wp), expected_sha, f"#828 artifact modified: {wp.name}")

            # #829 (a): permanent lock alone (even if .pt snapshots were removed) blocks re-creation atomically
            lock_only_dir = td_p / "p1_lock_only_829"
            lock_only_dir.mkdir(parents=True, exist_ok=True)
            (lock_only_dir / ".phase1_exit_snapshot_step1.lock").write_text("claimed\n", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                tr._run_training_loop(out_dir=lock_only_dir, resume=False, max_steps_override=1, **base_kw)
            self.assertFalse((lock_only_dir / "phase1_exit_ema_step1.pt").exists())
            self.assertFalse((lock_only_dir / "phase1_exit_state_step1.pt").exists())

            # #829 (b): _atomic_save_train_state(..., exclusive=True) uses atomic os.link and rejects overwrite
            tiny_mod = torch.nn.Linear(2, 2)
            tiny_ema = {k: v.detach().clone() for k, v in tiny_mod.state_dict().items()}
            tiny_opt = torch.optim.SGD(tiny_mod.parameters(), lr=0.01)
            ex_dir = td_p / "exclusive_state_829"
            ex_dest = ex_dir / "state_once.pt"
            tr._atomic_save_train_state(
                ex_dest,
                signature={"k": 1},
                model=tiny_mod,
                ema_sd=tiny_ema,
                optimizer=tiny_opt,
                scaler=None,
                step=1,
                epoch=0,
                sampler_cursor=0,
                loss_history=[0.5],
                exclusive=True,
            )
            orig_ex_sha = _sha256_file(ex_dest)
            with self.assertRaises(FileExistsError):
                tr._atomic_save_train_state(
                    ex_dest,
                    signature={"k": 2},
                    model=tiny_mod,
                    ema_sd=tiny_ema,
                    optimizer=tiny_opt,
                    scaler=None,
                    step=2,
                    epoch=0,
                    sampler_cursor=0,
                    loss_history=[0.25],
                    exclusive=True,
                )
            self.assertEqual(_sha256_file(ex_dest), orig_ex_sha)
            leftover_tmps = list(ex_dir.glob("*.tmp"))
            self.assertEqual(leftover_tmps, [])
            # Default exclusive=False still overwrites cleanly (for last_state.pt)
            tr._atomic_save_train_state(
                ex_dest,
                signature={"k": 2},
                model=tiny_mod,
                ema_sd=tiny_ema,
                optimizer=tiny_opt,
                scaler=None,
                step=2,
                epoch=0,
                sampler_cursor=0,
                loss_history=[0.25],
                exclusive=False,
            )
            self.assertNotEqual(_sha256_file(ex_dest), orig_ex_sha)


if __name__ == "__main__":
    unittest.main()
