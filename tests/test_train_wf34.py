"""Unit tests for WF #34 Paket C (scripts/train_ifnet_anime_v3.py — H2 v2 trainer, Phase 1 Exit Gate, frozen Phase 2 gate, #791/#792/#793)."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class _FakeH2V2Model:
    """Lightweight CPU-only H2 v2 mock model independent of Paket A edits."""

    def __init__(
        self,
        *,
        gate_arch_version: str = "v2",
        detach_gate_in_flow: bool = True,
        gate_dropout: float = 0.1,
        fixed_gate_bias: float = 0.0,
        delta_flow_scale: float = 0.0,
    ) -> None:
        import torch
        import torch.nn as nn

        class _Mod(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.backbone = nn.Sequential(nn.Conv2d(6, 3, kernel_size=1))
                for p in self.backbone.parameters():
                    p.requires_grad = False
                self.damage_gate = nn.Sequential(nn.Conv2d(6, 1, kernel_size=1))
                nn.init.normal_(self.damage_gate[0].weight, std=0.02)
                nn.init.constant_(self.damage_gate[0].bias, float(fixed_gate_bias))
                self.twin_conv = nn.Conv2d(6, 4, kernel_size=1)
                nn.init.zeros_(self.twin_conv.weight)
                nn.init.zeros_(self.twin_conv.bias)
                self.vis_conv = nn.Conv2d(6, 2, kernel_size=1)
                nn.init.zeros_(self.vis_conv.weight)
                nn.init.zeros_(self.vis_conv.bias)
                self.alpha_raw = nn.Parameter(torch.tensor(0.0))
                self.enable_gated_residual_flow = True
                self.gate_arch_version = str(gate_arch_version)
                self.detach_gate_in_flow = bool(detach_gate_in_flow)
                self.gate_dropout = float(gate_dropout)
                self.schema_version = "ifnet_anime_v3_h2_v2" if self.gate_arch_version == "v2" else "ifnet_anime_v3_h2_v1"
                self.delta_flow_scale = float(delta_flow_scale)

            @property
            def alpha(self) -> torch.Tensor:
                return torch.sigmoid(self.alpha_raw)

            def h2_param_groups(self):
                return {
                    "twin": list(self.twin_conv.parameters()),
                    "gate": list(self.damage_gate.parameters()),
                    "vis": list(self.vis_conv.parameters()) + [self.alpha_raw],
                }

            def predict_base_crop_no_grad(self, x, inner_boxes=None, margin=192, timestep=0.5):
                with torch.no_grad():
                    b, _, h, w = x.shape
                    if inner_boxes is not None:
                        cs = int(inner_boxes[0][2])
                        return x[:, :3, :cs, :cs].float() * 0.5 + x[:, 3:6, :cs, :cs].float() * 0.5
                    return x[:, :3].float() * 0.5 + x[:, 3:6].float() * 0.5

            def forward(self, x, timestep=0.5, orig_hw=None, return_aux=False):
                b, _, h, w = x.shape
                pred_base = (x[:, :3].float() * 0.5 + x[:, 3:6].float() * 0.5).detach()
                flow_base = torch.zeros(b, 4, h, w, device=x.device, dtype=torch.float32)
                gate_logits = self.damage_gate(x.float())
                gate_prob = torch.sigmoid(gate_logits)
                delta_flow = self.twin_conv(x.float()) + self.delta_flow_scale
                g_eff = gate_prob.detach() if self.detach_gate_in_flow else gate_prob
                flow_twin = flow_base + delta_flow
                flow_final = flow_base + g_eff * delta_flow
                vis_logits = self.vis_conv(x[:, :, ::2, ::2].float())
                pred = (pred_base + 0.01 * flow_final[:, :3] + 0.01 * self.alpha * vis_logits[:, :1].repeat_interleave(2, 2).repeat_interleave(2, 3)).clamp(0.0, 1.0)
                merged = [pred_base, pred_base, pred_base, pred_base, pred]
                flow_list = [flow_final]
                mask = torch.full((b, 1, h, w), 0.5, device=x.device, dtype=torch.float32)
                if not return_aux:
                    return flow_list, mask, merged
                aux = {
                    "pred": pred,
                    "pred_base": pred_base,
                    "flow_list": flow_list,
                    "flow_base": flow_base,
                    "flow_twin": flow_twin,
                    "delta_flow": delta_flow,
                    "gate_logits_full": gate_logits,
                    "gate_logits_half": gate_logits[:, :, ::2, ::2],
                    "gate_prob": gate_prob,
                    "vis_logits": vis_logits,
                }
                return flow_list, mask, merged, aux

            def forward_fullframe_crop(self, x, inner_boxes, margin=192, timestep=0.5, orig_hw=None, return_aux=False, **kw):
                cs = int(inner_boxes[0][2])
                sub = x[:, :, :cs, :cs]
                return self.forward(sub, timestep=timestep, orig_hw=orig_hw, return_aux=return_aux)

        self.mod = _Mod()


def _make_mock_rows(n_ds: int = 16, n_jjk: int = 8) -> list[dict]:
    rows = []
    for i in range(n_ds):
        rows.append(
            {
                "triplet_id": f"ds_t{i:03d}",
                "clip_id": f"ds_clip_{i // 4:02d}",
                "Series_Group_ID": "DEMON_SLAYER",
                "series": "DEMON_SLAYER",
            }
        )
    for i in range(n_jjk):
        rows.append(
            {
                "triplet_id": f"jjk_t{i:03d}",
                "clip_id": f"jjk_clip_{i // 4:02d}",
                "Series_Group_ID": "JUJUTSU_KAISEN",
                "series": "JUJUTSU_KAISEN",
            }
        )
    return rows


def _fake_clean_mask_v2_torch(pred_base, gt, *, sigma=3.0, tau=0.72, use_dark_ridge=False):
    import torch

    b, _, h, w = gt.shape
    dmg = torch.zeros((b, 1, h, w), device=gt.device, dtype=torch.float32)
    dmg[:, :, : h // 2, :] = 1.0
    cln = 1.0 - dmg
    cln_line = torch.zeros((b, 1, h, w), device=gt.device, dtype=torch.float32)
    cln_line[:, :, h // 2 : (3 * h) // 4, :] = 1.0
    out = {
        "clean_mask_v2": cln,
        "damaged_v2": dmg,
        "clean_line_v2": cln_line,
    }
    if use_dark_ridge:
        out["eval_line"] = cln_line
        out["clean_eval_line_v2"] = cln_line
    return out


class TestTrainWF34(unittest.TestCase):
    def test_01_static_invariants_and_wf34_cli_defaults_and_signature(self) -> None:
        src_path = REPO_ROOT / "scripts" / "train_ifnet_anime_v3.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        self.assertEqual(asserts, [], f"Production trainer must have 0 AST assert nodes, found lines: {asserts}")

        # Verify torch_on_import == False in fresh subprocess
        cmd = [
            sys.executable,
            "-B",
            "-c",
            "import sys, scripts.train_ifnet_anime_v3 as m; print('TORCH_LOADED=', 'torch' in sys.modules)",
        ]
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=True)
        self.assertIn("TORCH_LOADED= False", proc.stdout)

        import torch
        import scripts.train_ifnet_anime_v3 as tr

        # Check all 15 WF #34 CLI flags parse with exact default v1/OFF values
        parser = tr.build_arg_parser()
        args_def = parser.parse_args(["--out-dir", "tmp_out"])
        self.assertEqual(args_def.gate_arch_version, "v1")
        self.assertFalse(args_def.use_dark_ridge_lines)
        self.assertEqual(args_def.gate_loss_mode, "pixel_weighted")
        self.assertAlmostEqual(args_def.w_gate_hinge, 1.0)
        self.assertAlmostEqual(args_def.gate_hinge_tau, 0.08)
        self.assertIsNone(args_def.lr_gate_p1)
        self.assertIsNone(args_def.wd_gate)
        self.assertFalse(args_def.freeze_gate_phase2)
        self.assertFalse(args_def.teacher_use_twin_flow)
        self.assertIsNone(args_def.gate_dropout)
        self.assertAlmostEqual(args_def.w_delta_line_mult, 2.0)
        self.assertAlmostEqual(args_def.phase1_min_auc, 0.80)
        self.assertAlmostEqual(args_def.phase1_min_g_dmg, 0.50)
        self.assertAlmostEqual(args_def.phase1_max_g_cln_line, 0.15)
        self.assertAlmostEqual(args_def.phase2_max_clean_line_drift_px, 0.25)

        # v1 vs v2 resolved defaults
        cfg_v1 = tr.validate_h2_config(enable_gated_residual_flow=True)
        self.assertAlmostEqual(cfg_v1["lr_gate_p1"], 3e-4)
        self.assertAlmostEqual(cfg_v1["wd_gate"], 1e-4)
        self.assertAlmostEqual(cfg_v1["gate_dropout"], 0.0)
        self.assertFalse(cfg_v1["wf34_active"])

        cfg_v2 = tr.validate_h2_config(
            enable_gated_residual_flow=True,
            gate_arch_version="v2",
            use_dark_ridge_lines=True,
            gate_loss_mode="region_balanced",
            freeze_gate_phase2=True,
            teacher_use_twin_flow=True,
        )
        self.assertAlmostEqual(cfg_v2["lr_gate_p1"], 1e-3)
        self.assertAlmostEqual(cfg_v2["wd_gate"], 1e-3)
        self.assertAlmostEqual(cfg_v2["gate_dropout"], 0.1)
        self.assertTrue(cfg_v2["wf34_active"])

        # Fail-closed validation
        with self.assertRaises(ValueError):
            tr.validate_h2_config(enable_gated_residual_flow=True, gate_arch_version="v3")
        with self.assertRaises(ValueError):
            tr.validate_h2_config(enable_gated_residual_flow=True, gate_loss_mode="bad")
        with self.assertRaises(ValueError):
            tr.validate_h2_config(enable_gated_residual_flow=True, gate_dropout=1.0)
        with self.assertRaises(ValueError):
            tr.validate_h2_config(enable_gated_residual_flow=True, phase2_max_clean_line_drift_px=0.0)

        # Portable signature binds WF #34 fields when active, omits them when v1 default
        arm_cfg = tr.resolve_effective_loss_config("C")
        sig_v1 = tr._build_portable_signature(
            mode="g2_train_sterile",
            arm="C",
            crop_size=576,
            effective_batch=4,
            total_steps=1528,
            seed=42,
            arm_cfg=arm_cfg,
            train_rows_digest="a" * 64,
            code_digest="b" * 64,
            h2_cfg=cfg_v1,
        )
        self.assertNotIn("gate_arch_version", sig_v1)
        sig_v2 = tr._build_portable_signature(
            mode="g2_train_sterile",
            arm="C",
            crop_size=576,
            effective_batch=4,
            total_steps=1528,
            seed=42,
            arm_cfg=arm_cfg,
            train_rows_digest="a" * 64,
            code_digest="b" * 64,
            h2_cfg=cfg_v2,
        )
        for k in (
            "gate_arch_version",
            "use_dark_ridge_lines",
            "gate_loss_mode",
            "w_gate_hinge",
            "gate_hinge_tau",
            "lr_gate_p1",
            "wd_gate",
            "freeze_gate_phase2",
            "teacher_use_twin_flow",
            "gate_dropout",
            "w_delta_line_mult",
            "phase1_min_auc",
            "phase1_min_g_dmg",
            "phase1_max_g_cln_line",
            "phase2_max_clean_line_drift_px",
        ):
            self.assertIn(k, sig_v2)

        # Schema & wf_version detection for v1, v2, wf32, wf33, wf34
        with tempfile.TemporaryDirectory() as td:
            p_v2 = Path(td) / "h2_v2.pt"
            torch.save({"schema_version": "ifnet_anime_v3_h2_v2", "metadata": {"mode": "g2_train_sterile", "wf_version": "wf34"}}, str(p_v2))
            self.assertTrue(tr._is_wf32_checkpoint(p_v2))
            self.assertTrue(tr._is_h2_checkpoint(p_v2))

            p_wf34_meta = Path(td) / "wf34_meta.pt"
            torch.save({"schema_version": "ifnet_anime_v3_v1", "metadata": {"mode": "g2_screen", "wf_version": "wf34"}}, str(p_wf34_meta))
            self.assertTrue(tr._is_wf32_checkpoint(p_wf34_meta))
            self.assertTrue(tr._is_h2_checkpoint(p_wf34_meta))

    def test_02_phase1_prepass_denoms_microbatch_invariance(self) -> None:
        import torch
        import scripts.train_ifnet_anime_v3 as tr
        import model.IFNet_AnimeV3 as m_mod
        import scripts.anime_v3.clean_mask_v2 as cm_mod

        rows = _make_mock_rows(n_ds=12, n_jjk=0)
        captured_denoms: list[dict] = []
        orig_gate_loss = __import__("scripts.anime_v3.losses_v3", fromlist=["compute_gate_loss"]).compute_gate_loss

        def _spy_gate_loss(*args, **kwargs):
            if kwargs.get("gate_region_denoms") is not None:
                captured_denoms.append(dict(kwargs["gate_region_denoms"]))
            return orig_gate_loss(*args, **kwargs)

        def _run_one(mb: int, out_dir: Path) -> torch.Tensor:
            torch.manual_seed(123)
            fake = _FakeH2V2Model(gate_arch_version="v2")
            w_init = fake.mod.damage_gate[0].weight.detach().clone()
            with (
                mock.patch.object(m_mod, "build_ifnet_anime_v3", return_value=fake.mod),
                mock.patch.object(m_mod, "save_anime_v3_checkpoint", side_effect=lambda model, path, metadata=None, ema_state_dict=None: Path(path)),
                mock.patch.object(cm_mod, "compute_clean_mask_v2_torch", side_effect=_fake_clean_mask_v2_torch),
                mock.patch("scripts.anime_v3.losses_v3.compute_gate_loss", side_effect=_spy_gate_loss),
            ):
                tr._run_training_loop(
                    mode="g2_train_sterile",
                    arm="C",
                    train_rows=rows,
                    data_root=out_dir,
                    patch_root=out_dir,
                    out_dir=out_dir,
                    teacher_manifest=None,
                    teacher_shards_root=None,
                    backbone_ckpt=None,
                    device="cpu",
                    dry_run_mock=True,
                    crop_size=32,
                    effective_batch=4,
                    microbatch=mb,
                    total_steps=1,
                    augment=False,
                    seed=42,
                    num_workers=0,
                    prefetch_factor=2,
                    pin_memory=False,
                    resume=False,
                    save_every_steps=100,
                    enable_gated_residual_flow=True,
                    gate_warmup_steps=2,
                    train_series_filter="DEMON_SLAYER",
                    gate_arch_version="v2",
                    use_dark_ridge_lines=True,
                    gate_loss_mode="region_balanced",
                    freeze_gate_phase2=True,
                    teacher_use_twin_flow=True,
                )
            return (fake.mod.damage_gate[0].weight.detach() - w_init).clone()

        with tempfile.TemporaryDirectory() as td:
            d_mb1 = _run_one(1, Path(td) / "mb1")
            d_mb4 = _run_one(4, Path(td) / "mb4")
            self.assertGreaterEqual(len(captured_denoms), 5)
            # Effective-batch region denoms must match identically between microbatch=1 and microbatch=4
            self.assertEqual(captured_denoms[0], captured_denoms[-1])
            diff = float((d_mb1 - d_mb4).abs().max().item())
            self.assertLessEqual(diff, 1e-5, f"Microbatch=1 vs 4 Phase-1 gate update diverged: {diff}")

    def test_03_phase1_exit_gate_fail_closed_before_twin_opt_and_ema_snap(self) -> None:
        import torch
        import scripts.train_ifnet_anime_v3 as tr
        import model.IFNet_AnimeV3 as m_mod
        import scripts.anime_v3.clean_mask_v2 as cm_mod

        rows = _make_mock_rows(n_ds=12, n_jjk=0)
        fake = _FakeH2V2Model(gate_arch_version="v2", fixed_gate_bias=0.0)
        adamw_calls: list[list[str]] = []
        orig_adamw = torch.optim.AdamW

        def _spy_adamw(params, *args, **kwargs):
            names = [str(g.get("h2_group", "")) for g in params if isinstance(g, dict)]
            adamw_calls.append(names)
            return orig_adamw(params, *args, **kwargs)

        saved_ema: dict = {}

        def _spy_save(model, path, metadata=None, ema_state_dict=None):
            if ema_state_dict is not None and str(path).endswith("ema_g2_train_sterile_C.pt"):
                saved_ema.update({k: v.detach().clone() for k, v in ema_state_dict.items()})
            return Path(path)

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "exit_fail"
            with (
                mock.patch.object(m_mod, "build_ifnet_anime_v3", return_value=fake.mod),
                mock.patch.object(m_mod, "save_anime_v3_checkpoint", side_effect=_spy_save),
                mock.patch.object(cm_mod, "compute_clean_mask_v2_torch", side_effect=_fake_clean_mask_v2_torch),
                mock.patch.object(torch.optim, "AdamW", side_effect=_spy_adamw),
            ):
                res = tr._run_training_loop(
                    mode="g2_train_sterile",
                    arm="C",
                    train_rows=rows,
                    data_root=out_dir,
                    patch_root=out_dir,
                    out_dir=out_dir,
                    teacher_manifest=None,
                    teacher_shards_root=None,
                    backbone_ckpt=None,
                    device="cpu",
                    dry_run_mock=True,
                    crop_size=32,
                    effective_batch=4,
                    microbatch=2,
                    total_steps=6,
                    augment=False,
                    seed=42,
                    num_workers=0,
                    prefetch_factor=2,
                    pin_memory=False,
                    resume=False,
                    save_every_steps=100,
                    enable_gated_residual_flow=True,
                    gate_warmup_steps=2,
                    train_series_filter="DEMON_SLAYER",
                    gate_arch_version="v2",
                    use_dark_ridge_lines=True,
                    gate_loss_mode="region_balanced",
                    freeze_gate_phase2=True,
                    teacher_use_twin_flow=True,
                    phase1_min_auc=0.999,  # force fail-closed
                )
            self.assertTrue(res["auto_stopped"])
            self.assertEqual(res["step"], 2)
            self.assertIn("Phase 1 Exit Gate failed", str(res["auto_stop_reason"]))
            self.assertEqual(len(res["holdout_eval_history"]), 1)
            self.assertTrue(res["holdout_eval_history"][0]["is_phase1_exit_gate"])
            self.assertFalse(res["holdout_eval_history"][0]["phase1_exit_gate_passed"])
            # Veren 3b check #2: Phase 2 twin optimizer was NEVER constructed!
            self.assertEqual(len(adamw_calls), 1, f"Expected only Phase-1 gate AdamW, got: {adamw_calls}")
            self.assertTrue(all(g == "gate" for g in adamw_calls[0]))
            # EMA snap check: ema_sd["damage_gate.*"] must be bit-identical to model.damage_gate at step==gw!
            for k, v in fake.mod.state_dict().items():
                if k.startswith("damage_gate."):
                    self.assertTrue(torch.equal(saved_ema[k], v.detach()), f"EMA lag detected on {k}")

    def test_04_phase2_frozen_gate_ema_bit_exact_and_twin_autostop_792(self) -> None:
        import torch
        import scripts.train_ifnet_anime_v3 as tr
        import model.IFNet_AnimeV3 as m_mod
        import scripts.anime_v3.clean_mask_v2 as cm_mod

        rows = _make_mock_rows(n_ds=12, n_jjk=0)
        # fixed_gate_bias=0.0 -> gate_prob ~0.5; delta_flow_scale=1.0 -> |g*df| ~0.5 > 0.25 -> triggers 2-strike Phase 2 auto-stop!
        fake = _FakeH2V2Model(gate_arch_version="v2", fixed_gate_bias=0.0, delta_flow_scale=1.0)
        gate_after_p1: dict = {}
        saved_ema_final: dict = {}

        orig_snap = tr._snap_ema_prefixes

        def _spy_snap(ema_sd, model, *, prefixes=("damage_gate.",)):
            n = orig_snap(ema_sd, model, prefixes=prefixes)
            for k, v in ema_sd.items():
                if k.startswith("damage_gate."):
                    gate_after_p1[k] = v.detach().clone()
            return n

        def _spy_save(model, path, metadata=None, ema_state_dict=None):
            if ema_state_dict is not None and str(path).endswith("ema_g2_train_sterile_C.pt"):
                saved_ema_final.update({k: v.detach().clone() for k, v in ema_state_dict.items()})
            return Path(path)

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "p2_frozen"
            with (
                mock.patch.object(m_mod, "build_ifnet_anime_v3", return_value=fake.mod),
                mock.patch.object(m_mod, "save_anime_v3_checkpoint", side_effect=_spy_save),
                mock.patch.object(cm_mod, "compute_clean_mask_v2_torch", side_effect=_fake_clean_mask_v2_torch),
                mock.patch.object(tr, "_snap_ema_prefixes", side_effect=_spy_snap),
            ):
                res = tr._run_training_loop(
                    mode="g2_train_sterile",
                    arm="C",
                    train_rows=rows,
                    data_root=out_dir,
                    patch_root=out_dir,
                    out_dir=out_dir,
                    teacher_manifest=None,
                    teacher_shards_root=None,
                    backbone_ckpt=None,
                    device="cpu",
                    dry_run_mock=True,
                    crop_size=32,
                    effective_batch=4,
                    microbatch=2,
                    total_steps=10,
                    augment=False,
                    seed=42,
                    num_workers=0,
                    prefetch_factor=2,
                    pin_memory=False,
                    resume=False,
                    save_every_steps=100,
                    enable_gated_residual_flow=True,
                    gate_warmup_steps=2,
                    train_series_filter="DEMON_SLAYER",
                    gate_arch_version="v2",
                    use_dark_ridge_lines=True,
                    gate_loss_mode="region_balanced",
                    freeze_gate_phase2=True,
                    teacher_use_twin_flow=True,
                    phase1_min_auc=0.0,
                    phase1_min_g_dmg=0.0,
                    phase1_max_g_cln_line=1.0,
                    phase2_max_clean_line_drift_px=0.25,
                )
            # Phase 2 twin-side auto-stop should trigger on 2 consecutive strikes on #792 schedule
            self.assertTrue(res["auto_stopped"])
            self.assertIn("Phase 2 twin auto-stop", str(res["auto_stop_reason"]))
            self.assertEqual(res["h2_autostop_strikes"], 2)
            # Check #792 schedule: step==2 (exit gate), then (step-2) % steps_per_ep == 0 (steps_per_ep=2 -> steps 4, 6)
            eval_steps = [h["step"] for h in res["holdout_eval_history"]]
            self.assertEqual(eval_steps, [2, 4, 6])
            self.assertTrue(res["holdout_eval_history"][0]["phase1_exit_gate_passed"])
            # Veren 3b check #1: damage_gate.* in both model AND ema_sd bit-identical to post-Phase-1 snap!
            self.assertTrue(gate_after_p1)
            for k, v_snap in gate_after_p1.items():
                self.assertTrue(torch.equal(saved_ema_final[k], v_snap), f"EMA shifted during frozen Phase 2 on {k}")
                self.assertTrue(torch.equal(fake.mod.state_dict()[k].detach(), v_snap), f"Model gate shifted on {k}")
            # Verify h2_metrics.jsonl shows grad_norm_gate == 0.0 and grad_norm_twin > 0.0 in Phase 2
            jlines = [json.loads(ln) for ln in Path(res["h2_metrics_jsonl"]).read_text(encoding="utf-8").splitlines() if ln.strip()]
            p2_rows = [r for r in jlines if r["phase"] == 2]
            self.assertGreaterEqual(len(p2_rows), 2)
            for r in p2_rows:
                self.assertEqual(r["grad_norm_gate"], 0.0)
                self.assertGreater(r["grad_norm_twin"], 0.0)
            # Verify damage_gate is left in eval() mode
            self.assertFalse(fake.mod.damage_gate.training)

    def test_05_closing_791_full_step_tf32_and_793_veren_m3_holdout_in_sample(self) -> None:
        import torch
        import scripts.train_ifnet_anime_v3 as tr
        import model.IFNet_AnimeV3 as m_mod
        import scripts.anime_v3.clean_mask_v2 as cm_mod

        # #791: verify allow_tf32 stays False during compute_anime_v3_losses in H2 step
        tf32_seen_in_loss: list[bool] = []
        orig_losses = tr.compute_anime_v3_losses

        def _spy_losses(*args, **kwargs):
            tf32_seen_in_loss.append(bool(getattr(torch.backends.cudnn, "allow_tf32", False)))
            return orig_losses(*args, **kwargs)

        rows_g2 = _make_mock_rows(n_ds=8, n_jjk=8)
        fake = _FakeH2V2Model(gate_arch_version="v2")
        prev_cudnn_tf32 = getattr(torch.backends.cudnn, "allow_tf32", None)
        if prev_cudnn_tf32 is not None:
            torch.backends.cudnn.allow_tf32 = True
        try:
            with tempfile.TemporaryDirectory() as td:
                out_dir = Path(td) / "g2_in_sample"
                with (
                    mock.patch.object(m_mod, "build_ifnet_anime_v3", return_value=fake.mod),
                    mock.patch.object(m_mod, "save_anime_v3_checkpoint", side_effect=lambda model, path, metadata=None, ema_state_dict=None: Path(path)),
                    mock.patch.object(cm_mod, "compute_clean_mask_v2_torch", side_effect=_fake_clean_mask_v2_torch),
                    mock.patch.object(tr, "compute_anime_v3_losses", side_effect=_spy_losses),
                ):
                    res = tr._run_training_loop(
                        mode="g2_train_sterile",
                        arm="C",
                        train_rows=rows_g2,
                        data_root=out_dir,
                        patch_root=out_dir,
                        out_dir=out_dir,
                        teacher_manifest=None,
                        teacher_shards_root=None,
                        backbone_ckpt=None,
                        device="cpu",
                        dry_run_mock=True,
                        crop_size=32,
                        effective_batch=4,
                        microbatch=2,
                        total_steps=2,
                        augment=False,
                        seed=42,
                        num_workers=0,
                        prefetch_factor=2,
                        pin_memory=False,
                        resume=False,
                        save_every_steps=100,
                        enable_gated_residual_flow=True,
                        gate_warmup_steps=1,
                        train_series_filter="",
                        gate_arch_version="v2",
                        freeze_gate_phase2=True,
                        teacher_use_twin_flow=True,
                        phase1_min_auc=0.0,
                        phase1_min_g_dmg=0.0,
                        phase1_max_g_cln_line=1.0,
                    )
                self.assertTrue(tf32_seen_in_loss, "compute_anime_v3_losses was not called")
                self.assertTrue(all(v is False for v in tf32_seen_in_loss), f"#791 violated: allow_tf32 in loss={tf32_seen_in_loss}")
                # Restored after step
                if prev_cudnn_tf32 is not None:
                    self.assertTrue(torch.backends.cudnn.allow_tf32)
                # #793: holdout_in_sample == True on G2
                self.assertTrue(res["holdout_in_sample"])
                self.assertTrue(all(h["holdout_in_sample"] is True for h in res["holdout_eval_history"]))
        finally:
            if prev_cudnn_tf32 is not None:
                torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32

        # Veren M3: non-mock G2 with empty ds_diag_pool must raise ValueError fail-closed
        rows_no_ds = _make_mock_rows(n_ds=0, n_jjk=8)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "no_ds"
            fake_ckpt = Path(td) / "flownet.pkl"
            fake_ckpt.write_bytes(b"fake")
            with self.assertRaises(ValueError) as ctx:
                tr._run_training_loop(
                    mode="g2_train_sterile",
                    arm="C",
                    train_rows=rows_no_ds,
                    data_root=out_dir,
                    patch_root=out_dir,
                    out_dir=out_dir,
                    teacher_manifest=None,
                    teacher_shards_root=None,
                    backbone_ckpt=fake_ckpt,
                    expected_flownet_sha256=tr._sha256_file(fake_ckpt),
                    device="cpu",
                    dry_run_mock=False,
                    crop_size=32,
                    effective_batch=4,
                    microbatch=2,
                    total_steps=2,
                    augment=False,
                    seed=42,
                    num_workers=0,
                    prefetch_factor=2,
                    pin_memory=False,
                    resume=False,
                    save_every_steps=100,
                    enable_gated_residual_flow=True,
                    train_series_filter="",
                )
            self.assertIn("ds_diag_pool", str(ctx.exception))

    def test_06_g0_probe_v2_freeze_gate_phase2(self) -> None:
        import torch
        import scripts.train_ifnet_anime_v3 as tr
        import model.IFNet_AnimeV3 as m_mod
        import model.IFNet_HDv3 as hd_mod
        import scripts.anime_v3.clean_mask_v2 as cm_mod

        fake = _FakeH2V2Model(gate_arch_version="v2", detach_gate_in_flow=True, gate_dropout=0.1)

        class _FakeBaseIFNet(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.dummy = torch.nn.Conv2d(6, 3, kernel_size=1)

            def load_state_dict(self, sd, strict=True):
                return ([], [])

            def forward(self, x, timestep=0.5, scale_list=None):
                pred_base = x[:, :3].float() * 0.5 + x[:, 3:6].float() * 0.5
                return [None], None, [pred_base, pred_base, pred_base, pred_base, pred_base]

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "g0_v2"
            with (
                mock.patch.object(m_mod, "build_ifnet_anime_v3", return_value=fake.mod),
                mock.patch.object(hd_mod, "IFNet", _FakeBaseIFNet),
                mock.patch.object(cm_mod, "compute_clean_mask_v2_torch", side_effect=_fake_clean_mask_v2_torch),
            ):
                res = tr.run_g0_probe(
                    data_root=out_dir,
                    out_dir=out_dir,
                    device="cpu",
                    dry_run_mock=True,
                    seed=42,
                    enable_gated_residual_flow=True,
                    gate_arch_version="v2",
                    use_dark_ridge_lines=True,
                    gate_loss_mode="region_balanced",
                    freeze_gate_phase2=True,
                    teacher_use_twin_flow=True,
                )
            self.assertTrue(res["passed"], f"G0 v2 failed: {res}")
            self.assertEqual(res["wf_version"], "wf34")
            self.assertEqual(res["gate_arch_version"], "v2")
            self.assertTrue(res["freeze_gate_phase2"])
            self.assertTrue(res["parity_passed"])
            self.assertEqual(res["step0_delta_flow_max_abs"], 0.0)
            self.assertTrue(res["gt_none_bit_identical"])
            self.assertEqual(res["gt_none_gate_max_abs_diff"], 0.0)
            self.assertGreater(res["phase1_gate_grad_norm"], 0.0)
            self.assertEqual(res["phase2_gate_grad_norm"], 0.0)
            self.assertGreater(res["twin_grad_norm"], 0.0)
            self.assertGreater(res["vis_grad_norm"], 0.0)
            self.assertEqual(res["backbone_grad_norm"], 0.0)
            self.assertTrue(res["backbone_sha_unchanged"])

    def test_07_rev2_796_resume_fail_closed_after_exit_gate_fail_and_drift_autostop(self) -> None:
        import torch
        import scripts.train_ifnet_anime_v3 as tr
        import model.IFNet_AnimeV3 as m_mod
        import scripts.anime_v3.clean_mask_v2 as cm_mod

        rows = _make_mock_rows(n_ds=12, n_jjk=0)

        # (a1) Resume fail-closed after Phase 1 Exit Gate failure (before twin AdamW is created)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "resume_exit_fail"
            fake1 = _FakeH2V2Model(gate_arch_version="v2", fixed_gate_bias=0.0)
            with (
                mock.patch.object(m_mod, "build_ifnet_anime_v3", return_value=fake1.mod),
                mock.patch.object(m_mod, "save_anime_v3_checkpoint", side_effect=lambda model, path, metadata=None, ema_state_dict=None: Path(path)),
                mock.patch.object(cm_mod, "compute_clean_mask_v2_torch", side_effect=_fake_clean_mask_v2_torch),
            ):
                res1 = tr._run_training_loop(
                    mode="g2_train_sterile",
                    arm="C",
                    train_rows=rows,
                    data_root=out_dir,
                    patch_root=out_dir,
                    out_dir=out_dir,
                    teacher_manifest=None,
                    teacher_shards_root=None,
                    backbone_ckpt=None,
                    device="cpu",
                    dry_run_mock=True,
                    crop_size=32,
                    effective_batch=4,
                    microbatch=2,
                    total_steps=6,
                    augment=False,
                    seed=42,
                    num_workers=0,
                    prefetch_factor=2,
                    pin_memory=False,
                    resume=False,
                    save_every_steps=100,
                    enable_gated_residual_flow=True,
                    gate_warmup_steps=2,
                    train_series_filter="DEMON_SLAYER",
                    gate_arch_version="v2",
                    use_dark_ridge_lines=True,
                    gate_loss_mode="region_balanced",
                    freeze_gate_phase2=True,
                    teacher_use_twin_flow=True,
                    phase1_min_auc=0.999,
                )
            self.assertTrue(res1["auto_stopped"])
            self.assertTrue((out_dir / "last_state.pt").is_file())

            fake2 = _FakeH2V2Model(gate_arch_version="v2", fixed_gate_bias=0.0)
            adamw_calls: list[list[str]] = []
            orig_adamw = torch.optim.AdamW

            def _spy_adamw(params, *args, **kwargs):
                adamw_calls.append([str(g.get("h2_group", "")) for g in params if isinstance(g, dict)])
                return orig_adamw(params, *args, **kwargs)

            with (
                mock.patch.object(m_mod, "build_ifnet_anime_v3", return_value=fake2.mod),
                mock.patch.object(m_mod, "save_anime_v3_checkpoint", side_effect=lambda model, path, metadata=None, ema_state_dict=None: Path(path)),
                mock.patch.object(cm_mod, "compute_clean_mask_v2_torch", side_effect=_fake_clean_mask_v2_torch),
                mock.patch.object(torch.optim, "AdamW", side_effect=_spy_adamw),
            ):
                with self.assertRaises(ValueError) as ctx:
                    tr._run_training_loop(
                        mode="g2_train_sterile",
                        arm="C",
                        train_rows=rows,
                        data_root=out_dir,
                        patch_root=out_dir,
                        out_dir=out_dir,
                        teacher_manifest=None,
                        teacher_shards_root=None,
                        backbone_ckpt=None,
                        device="cpu",
                        dry_run_mock=True,
                        crop_size=32,
                        effective_batch=4,
                        microbatch=2,
                        total_steps=6,
                        augment=False,
                        seed=42,
                        num_workers=0,
                        prefetch_factor=2,
                        pin_memory=False,
                        resume=True,
                        save_every_steps=100,
                        enable_gated_residual_flow=True,
                        gate_warmup_steps=2,
                        train_series_filter="DEMON_SLAYER",
                        gate_arch_version="v2",
                        use_dark_ridge_lines=True,
                        gate_loss_mode="region_balanced",
                        freeze_gate_phase2=True,
                        teacher_use_twin_flow=True,
                        phase1_min_auc=0.999,
                    )
            self.assertIn("#796", str(ctx.exception))
            self.assertEqual(len(adamw_calls), 1, f"Twin AdamW must NOT be created on failed resume: {adamw_calls}")

        # (a2) Resume fail-closed after Phase 2 drift auto-stop
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "resume_drift_stop"
            fake_d1 = _FakeH2V2Model(gate_arch_version="v2", fixed_gate_bias=0.0, delta_flow_scale=1.0)
            with (
                mock.patch.object(m_mod, "build_ifnet_anime_v3", return_value=fake_d1.mod),
                mock.patch.object(m_mod, "save_anime_v3_checkpoint", side_effect=lambda model, path, metadata=None, ema_state_dict=None: Path(path)),
                mock.patch.object(cm_mod, "compute_clean_mask_v2_torch", side_effect=_fake_clean_mask_v2_torch),
            ):
                res_d = tr._run_training_loop(
                    mode="g2_train_sterile",
                    arm="C",
                    train_rows=rows,
                    data_root=out_dir,
                    patch_root=out_dir,
                    out_dir=out_dir,
                    teacher_manifest=None,
                    teacher_shards_root=None,
                    backbone_ckpt=None,
                    device="cpu",
                    dry_run_mock=True,
                    crop_size=32,
                    effective_batch=4,
                    microbatch=2,
                    total_steps=10,
                    augment=False,
                    seed=42,
                    num_workers=0,
                    prefetch_factor=2,
                    pin_memory=False,
                    resume=False,
                    save_every_steps=100,
                    enable_gated_residual_flow=True,
                    gate_warmup_steps=2,
                    train_series_filter="DEMON_SLAYER",
                    gate_arch_version="v2",
                    use_dark_ridge_lines=True,
                    gate_loss_mode="region_balanced",
                    freeze_gate_phase2=True,
                    teacher_use_twin_flow=True,
                    phase1_min_auc=0.0,
                    phase1_min_g_dmg=0.0,
                    phase1_max_g_cln_line=1.0,
                    phase2_max_clean_line_drift_px=0.25,
                )
            self.assertTrue(res_d["auto_stopped"])
            fake_d2 = _FakeH2V2Model(gate_arch_version="v2", fixed_gate_bias=0.0, delta_flow_scale=1.0)
            with (
                mock.patch.object(m_mod, "build_ifnet_anime_v3", return_value=fake_d2.mod),
                mock.patch.object(m_mod, "save_anime_v3_checkpoint", side_effect=lambda model, path, metadata=None, ema_state_dict=None: Path(path)),
                mock.patch.object(cm_mod, "compute_clean_mask_v2_torch", side_effect=_fake_clean_mask_v2_torch),
            ):
                with self.assertRaises(ValueError) as ctx_d:
                    tr._run_training_loop(
                        mode="g2_train_sterile",
                        arm="C",
                        train_rows=rows,
                        data_root=out_dir,
                        patch_root=out_dir,
                        out_dir=out_dir,
                        teacher_manifest=None,
                        teacher_shards_root=None,
                        backbone_ckpt=None,
                        device="cpu",
                        dry_run_mock=True,
                        crop_size=32,
                        effective_batch=4,
                        microbatch=2,
                        total_steps=10,
                        augment=False,
                        seed=42,
                        num_workers=0,
                        prefetch_factor=2,
                        pin_memory=False,
                        resume=True,
                        save_every_steps=100,
                        enable_gated_residual_flow=True,
                        gate_warmup_steps=2,
                        train_series_filter="DEMON_SLAYER",
                        gate_arch_version="v2",
                        use_dark_ridge_lines=True,
                        gate_loss_mode="region_balanced",
                        freeze_gate_phase2=True,
                        teacher_use_twin_flow=True,
                        phase1_min_auc=0.0,
                        phase1_min_g_dmg=0.0,
                        phase1_max_g_cln_line=1.0,
                        phase2_max_clean_line_drift_px=0.25,
                    )
            self.assertIn("#796", str(ctx_d.exception))

        # (b) Resume succeeds cleanly when Phase 1 Exit Gate PASSED
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "resume_pass"
            fake_p1 = _FakeH2V2Model(gate_arch_version="v2", fixed_gate_bias=0.0, delta_flow_scale=0.0)
            with (
                mock.patch.object(m_mod, "build_ifnet_anime_v3", return_value=fake_p1.mod),
                mock.patch.object(m_mod, "save_anime_v3_checkpoint", side_effect=lambda model, path, metadata=None, ema_state_dict=None: Path(path)),
                mock.patch.object(cm_mod, "compute_clean_mask_v2_torch", side_effect=_fake_clean_mask_v2_torch),
            ):
                res_p1 = tr._run_training_loop(
                    mode="g2_train_sterile",
                    arm="C",
                    train_rows=rows,
                    data_root=out_dir,
                    patch_root=out_dir,
                    out_dir=out_dir,
                    teacher_manifest=None,
                    teacher_shards_root=None,
                    backbone_ckpt=None,
                    device="cpu",
                    dry_run_mock=True,
                    crop_size=32,
                    effective_batch=4,
                    microbatch=2,
                    total_steps=4,
                    max_steps_override=2,
                    augment=False,
                    seed=42,
                    num_workers=0,
                    prefetch_factor=2,
                    pin_memory=False,
                    resume=False,
                    save_every_steps=2,
                    enable_gated_residual_flow=True,
                    gate_warmup_steps=2,
                    train_series_filter="DEMON_SLAYER",
                    gate_arch_version="v2",
                    use_dark_ridge_lines=True,
                    gate_loss_mode="region_balanced",
                    freeze_gate_phase2=True,
                    teacher_use_twin_flow=True,
                    phase1_min_auc=0.0,
                    phase1_min_g_dmg=0.0,
                    phase1_max_g_cln_line=1.0,
                )
            self.assertFalse(res_p1["auto_stopped"])
            self.assertEqual(res_p1["step"], 2)

            fake_p2 = _FakeH2V2Model(gate_arch_version="v2", fixed_gate_bias=0.0, delta_flow_scale=0.0)
            with (
                mock.patch.object(m_mod, "build_ifnet_anime_v3", return_value=fake_p2.mod),
                mock.patch.object(m_mod, "save_anime_v3_checkpoint", side_effect=lambda model, path, metadata=None, ema_state_dict=None: Path(path)),
                mock.patch.object(cm_mod, "compute_clean_mask_v2_torch", side_effect=_fake_clean_mask_v2_torch),
            ):
                res_p2 = tr._run_training_loop(
                    mode="g2_train_sterile",
                    arm="C",
                    train_rows=rows,
                    data_root=out_dir,
                    patch_root=out_dir,
                    out_dir=out_dir,
                    teacher_manifest=None,
                    teacher_shards_root=None,
                    backbone_ckpt=None,
                    device="cpu",
                    dry_run_mock=True,
                    crop_size=32,
                    effective_batch=4,
                    microbatch=2,
                    total_steps=4,
                    augment=False,
                    seed=42,
                    num_workers=0,
                    prefetch_factor=2,
                    pin_memory=False,
                    resume=True,
                    save_every_steps=2,
                    enable_gated_residual_flow=True,
                    gate_warmup_steps=2,
                    train_series_filter="DEMON_SLAYER",
                    gate_arch_version="v2",
                    use_dark_ridge_lines=True,
                    gate_loss_mode="region_balanced",
                    freeze_gate_phase2=True,
                    teacher_use_twin_flow=True,
                    phase1_min_auc=0.0,
                    phase1_min_g_dmg=0.0,
                    phase1_max_g_cln_line=1.0,
                )
            self.assertFalse(res_p2["auto_stopped"])
            self.assertEqual(res_p2["step"], 4)

    def test_08_rev2_797_vectorized_roc_auc_tie_parity_and_large_array(self) -> None:
        import time
        import scripts.train_ifnet_anime_v3 as tr

        def _ref_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
            yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
            ys = np.asarray(y_score, dtype=np.float64).reshape(-1)
            pos = yt > 0.5
            n_pos = int(np.sum(pos))
            n_neg = int(yt.size - n_pos)
            order = np.argsort(ys, kind="mergesort")
            ys_s = ys[order]
            pos_s = pos[order]
            ranks = np.empty(ys_s.size, dtype=np.float64)
            i = 0
            while i < ys_s.size:
                j = i + 1
                while j < ys_s.size and ys_s[j] == ys_s[i]:
                    j += 1
                ranks[i:j] = 0.5 * (float(i + 1) + float(j))
                i = j
            return float((float(np.sum(ranks[pos_s])) - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg))

        # Exact tie cases
        cases = [
            (np.array([0, 0, 1, 1]), np.array([0.2, 0.2, 0.2, 0.2])),
            (np.array([0, 1, 0, 1, 1, 0]), np.array([0.1, 0.2, 0.2, 0.2, 0.5, 0.5])),
            (np.array([1, 1, 0, 0]), np.array([0.9, 0.8, 0.1, 0.2])),
        ]
        rng = np.random.default_rng(797)
        for _ in range(5):
            yt = rng.integers(0, 2, size=200)
            ys = rng.integers(0, 10, size=200).astype(np.float64) / 10.0  # heavy ties
            cases.append((yt, ys))
        for yt, ys in cases:
            got = tr.compute_binary_roc_auc(yt, ys)
            exp = _ref_auc(yt, ys)
            self.assertAlmostEqual(got, exp, places=12)

        # Large array performance check (500k elements with ties)
        yt_big = rng.integers(0, 2, size=500_000)
        ys_big = (yt_big * 0.3 + rng.normal(0.0, 0.2, size=500_000)).round(2)
        t0 = time.perf_counter()
        auc_big = tr.compute_binary_roc_auc(yt_big, ys_big)
        dt = time.perf_counter() - t0
        self.assertGreater(auc_big, 0.8)
        self.assertLess(dt, 2.0, f"Vectorized ROC-AUC too slow on 500k elements: {dt:.3f}s")

    def test_09_rev2_m1_amp_consecutive_skipped_steps_autostop(self) -> None:
        import torch
        import scripts.train_ifnet_anime_v3 as tr
        import model.IFNet_AnimeV3 as m_mod
        import scripts.anime_v3.clean_mask_v2 as cm_mod

        class _AlwaysSkipScaler:
            def __init__(self) -> None:
                self._s = 65536.0

            def get_scale(self) -> float:
                return self._s

            def scale(self, loss):
                return loss

            def unscale_(self, opt) -> None:
                return None

            def step(self, opt) -> None:
                return None

            def update(self) -> None:
                self._s *= 0.5

            def state_dict(self) -> dict:
                return {"scale": self._s}

            def load_state_dict(self, sd) -> None:
                self._s = float(sd.get("scale", 65536.0))

        rows = _make_mock_rows(n_ds=12, n_jjk=0)
        fake = _FakeH2V2Model(gate_arch_version="v2")
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "amp_skip_stop"
            orig_to = torch.Tensor.to

            def _cpu_to(self_t, *args, **kwargs):
                if args and isinstance(args[0], str) and args[0].startswith("cuda"):
                    args = ("cpu",) + args[1:]
                if isinstance(kwargs.get("device"), str) and kwargs["device"].startswith("cuda"):
                    kwargs = dict(kwargs)
                    kwargs["device"] = "cpu"
                return orig_to(self_t, *args, **kwargs)

            fake_ckpt = Path(td) / "flownet.pkl"
            fake_ckpt.write_bytes(b"fake_bb")
            sha_ckpt = tr._sha256_file(fake_ckpt)

            with (
                mock.patch.object(m_mod, "build_ifnet_anime_v3", return_value=fake.mod),
                mock.patch.object(m_mod, "save_anime_v3_checkpoint", side_effect=lambda model, path, metadata=None, ema_state_dict=None: Path(path)),
                mock.patch.object(cm_mod, "compute_clean_mask_v2_torch", side_effect=_fake_clean_mask_v2_torch),
                mock.patch.object(tr, "_build_torch_dataset", side_effect=lambda *a, **kw: tr._build_torch_dataset_orig_mock(*a, **kw))
                if hasattr(tr, "_build_torch_dataset_orig_mock")
                else mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(torch.cuda, "synchronize", return_value=None),
                mock.patch.object(torch.cuda, "get_rng_state", return_value=torch.zeros(1, dtype=torch.uint8)),
                mock.patch.object(torch.amp, "GradScaler", return_value=_AlwaysSkipScaler()),
                mock.patch.object(torch.amp, "autocast", return_value=mock.MagicMock(__enter__=lambda s: None, __exit__=lambda s, *a: False)),
                mock.patch.object(torch.Tensor, "to", _cpu_to),
                mock.patch.object(tr, "build_dists_loss_fn", return_value=lambda a, b: (a - b).abs().mean()),
            ):
                orig_btd = tr._build_torch_dataset
                with mock.patch.object(
                    tr,
                    "_build_torch_dataset",
                    side_effect=lambda *a, **kw: orig_btd(*a, **{**kw, "dry_run_mock": True}),
                ):
                    res = tr._run_training_loop(
                        mode="g2_train_sterile",
                        arm="C",
                        train_rows=rows,
                        data_root=out_dir,
                        patch_root=out_dir,
                        out_dir=out_dir,
                        teacher_manifest=None,
                        teacher_shards_root=None,
                        backbone_ckpt=fake_ckpt,
                        expected_flownet_sha256=sha_ckpt,
                        device="cuda",
                        dry_run_mock=False,
                        crop_size=32,
                        effective_batch=4,
                        microbatch=2,
                        total_steps=20,
                        augment=False,
                        seed=42,
                        num_workers=0,
                        prefetch_factor=2,
                        pin_memory=False,
                        resume=False,
                        save_every_steps=100,
                        enable_gated_residual_flow=True,
                        gate_warmup_steps=2,
                        train_series_filter="DEMON_SLAYER",
                        gate_arch_version="v2",
                        use_dark_ridge_lines=True,
                        gate_loss_mode="region_balanced",
                        freeze_gate_phase2=True,
                        teacher_use_twin_flow=True,
                    )
            self.assertTrue(res["auto_stopped"])
            self.assertEqual(res["step"], 0)
            self.assertIn("consecutive_amp_skips=10", str(res["auto_stop_reason"]))
            self.assertTrue((out_dir / "last_state.pt").is_file())

    def test_10_rev3_gate_region_weight_cli_validation_dispatch_and_resume_mismatch(self) -> None:
        import torch
        import scripts.train_ifnet_anime_v3 as tr
        import model.IFNet_AnimeV3 as m_mod
        import scripts.anime_v3.clean_mask_v2 as cm_mod

        parser = tr.build_arg_parser()
        args_def = parser.parse_args(["--out-dir", "tmp_out"])
        self.assertIsNone(args_def.w_gate_dmg)
        self.assertIsNone(args_def.w_gate_clean)
        self.assertIsNone(args_def.w_gate_clean_line)

        args_ov = parser.parse_args(
            [
                "--out-dir",
                "tmp_out",
                "--w-gate-dmg",
                "2.0",
                "--w-gate-clean",
                "1.25",
                "--w-gate-clean-line",
                "2.5",
            ]
        )
        self.assertAlmostEqual(args_ov.w_gate_dmg, 2.0)
        self.assertAlmostEqual(args_ov.w_gate_clean, 1.25)
        self.assertAlmostEqual(args_ov.w_gate_clean_line, 2.5)

        # Fail-closed validation: negative, NaN, sum == 0
        with self.assertRaises(ValueError):
            tr.validate_h2_config(enable_gated_residual_flow=True, gate_loss_mode="region_balanced", w_gate_dmg=-0.1)
        with self.assertRaises(ValueError):
            tr.validate_h2_config(
                enable_gated_residual_flow=True, gate_loss_mode="region_balanced", w_gate_clean=float("nan")
            )
        with self.assertRaises(ValueError):
            tr.validate_h2_config(
                enable_gated_residual_flow=True,
                gate_loss_mode="region_balanced",
                w_gate_dmg=0.0,
                w_gate_clean=0.0,
                w_gate_clean_line=0.0,
            )

        # _call_h2_gate_loss receives exact overridden weights
        cfg_ov = tr.validate_h2_config(
            enable_gated_residual_flow=True,
            gate_arch_version="v2",
            gate_loss_mode="region_balanced",
            w_gate_dmg=2.0,
            w_gate_clean=1.25,
            w_gate_clean_line=2.5,
        )
        seen_kw: dict = {}

        def _spy_gl(*args, **kwargs):
            seen_kw.update(kwargs)
            return {"total": torch.tensor(0.0), "bce": torch.tensor(0.0)}

        dummy_t = torch.zeros(1, 1, 8, 8)
        tr._call_h2_gate_loss(
            _spy_gl,
            {"gate_logits_full": dummy_t, "gate_prob": dummy_t},
            {"damaged_v2": dummy_t, "clean_line_v2": dummy_t},
            cfg_ov,
        )
        self.assertAlmostEqual(seen_kw["w_dmg"], 2.0)
        self.assertAlmostEqual(seen_kw["w_clean"], 1.25)
        self.assertAlmostEqual(seen_kw["w_clean_line"], 2.5)

        # Resume signature mismatch fail-closed when changing --w-gate-dmg
        rows = _make_mock_rows(n_ds=12, n_jjk=0)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "sig_mismatch_wgate"
            fake1 = _FakeH2V2Model(gate_arch_version="v2")
            with (
                mock.patch.object(m_mod, "build_ifnet_anime_v3", return_value=fake1.mod),
                mock.patch.object(
                    m_mod, "save_anime_v3_checkpoint", side_effect=lambda model, path, metadata=None, ema_state_dict=None: Path(path)
                ),
                mock.patch.object(cm_mod, "compute_clean_mask_v2_torch", side_effect=_fake_clean_mask_v2_torch),
            ):
                tr._run_training_loop(
                    mode="g2_train_sterile",
                    arm="C",
                    train_rows=rows,
                    data_root=out_dir,
                    patch_root=out_dir,
                    out_dir=out_dir,
                    teacher_manifest=None,
                    teacher_shards_root=None,
                    backbone_ckpt=None,
                    device="cpu",
                    dry_run_mock=True,
                    crop_size=32,
                    effective_batch=4,
                    microbatch=2,
                    total_steps=4,
                    max_steps_override=1,
                    augment=False,
                    seed=42,
                    num_workers=0,
                    prefetch_factor=2,
                    pin_memory=False,
                    resume=False,
                    save_every_steps=1,
                    enable_gated_residual_flow=True,
                    gate_warmup_steps=2,
                    train_series_filter="DEMON_SLAYER",
                    gate_arch_version="v2",
                    gate_loss_mode="region_balanced",
                    w_gate_dmg=2.0,
                    w_gate_clean=1.25,
                    w_gate_clean_line=2.5,
                )
            fake2 = _FakeH2V2Model(gate_arch_version="v2")
            with (
                mock.patch.object(m_mod, "build_ifnet_anime_v3", return_value=fake2.mod),
                mock.patch.object(
                    m_mod, "save_anime_v3_checkpoint", side_effect=lambda model, path, metadata=None, ema_state_dict=None: Path(path)
                ),
                mock.patch.object(cm_mod, "compute_clean_mask_v2_torch", side_effect=_fake_clean_mask_v2_torch),
            ):
                with self.assertRaises(ValueError) as ctx_sig:
                    tr._run_training_loop(
                        mode="g2_train_sterile",
                        arm="C",
                        train_rows=rows,
                        data_root=out_dir,
                        patch_root=out_dir,
                        out_dir=out_dir,
                        teacher_manifest=None,
                        teacher_shards_root=None,
                        backbone_ckpt=None,
                        device="cpu",
                        dry_run_mock=True,
                        crop_size=32,
                        effective_batch=4,
                        microbatch=2,
                        total_steps=4,
                        augment=False,
                        seed=42,
                        num_workers=0,
                        prefetch_factor=2,
                        pin_memory=False,
                        resume=True,
                        save_every_steps=1,
                        enable_gated_residual_flow=True,
                        gate_warmup_steps=2,
                        train_series_filter="DEMON_SLAYER",
                        gate_arch_version="v2",
                        gate_loss_mode="region_balanced",
                        w_gate_dmg=2.5,  # changed on resume!
                        w_gate_clean=1.25,
                        w_gate_clean_line=2.5,
                    )
            self.assertIn("w_gate_dmg", str(ctx_sig.exception))

    def test_11_rev3_802_ckpt_autostop_metadata_and_pregate_proof_fail_closed(self) -> None:
        import torch
        import scripts.train_ifnet_anime_v3 as tr
        import scripts.eval_wf32_sterile as ev_mod
        import model.IFNet_AnimeV3 as m_mod
        import scripts.anime_v3.clean_mask_v2 as cm_mod

        # 1) meta_ckpt_common records auto_stopped & phase1_exit_gate_passed
        rows = _make_mock_rows(n_ds=12, n_jjk=0)
        saved_meta: dict = {}

        def _cap_save(model, path, metadata=None, ema_state_dict=None):
            if str(path).endswith("ema_g2_train_sterile_C.pt") and isinstance(metadata, dict):
                saved_meta.update(metadata)
            return Path(path)

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "meta_802"
            fake = _FakeH2V2Model(gate_arch_version="v2")
            with (
                mock.patch.object(m_mod, "build_ifnet_anime_v3", return_value=fake.mod),
                mock.patch.object(m_mod, "save_anime_v3_checkpoint", side_effect=_cap_save),
                mock.patch.object(cm_mod, "compute_clean_mask_v2_torch", side_effect=_fake_clean_mask_v2_torch),
            ):
                tr._run_training_loop(
                    mode="g2_train_sterile",
                    arm="C",
                    train_rows=rows,
                    data_root=out_dir,
                    patch_root=out_dir,
                    out_dir=out_dir,
                    teacher_manifest=None,
                    teacher_shards_root=None,
                    backbone_ckpt=None,
                    device="cpu",
                    dry_run_mock=True,
                    crop_size=32,
                    effective_batch=4,
                    microbatch=2,
                    total_steps=6,
                    augment=False,
                    seed=42,
                    num_workers=0,
                    prefetch_factor=2,
                    pin_memory=False,
                    resume=False,
                    save_every_steps=100,
                    enable_gated_residual_flow=True,
                    gate_warmup_steps=2,
                    train_series_filter="DEMON_SLAYER",
                    gate_arch_version="v2",
                    use_dark_ridge_lines=True,
                    gate_loss_mode="region_balanced",
                    freeze_gate_phase2=True,
                    phase1_min_auc=0.999,
                )
            self.assertIs(saved_meta.get("auto_stopped"), True)
            self.assertIs(saved_meta.get("phase1_exit_gate_passed"), False)

            # 2) build_wf32_pregate_proof & verify_wf32_pregate_proof fail-closed on #802 even if step==1528
            eval_json = Path(td) / "eval_pass.json"
            eval_payload = {
                "schema_version": ev_mod.EVALUATOR_SCHEMA_VERSION,
                "evaluator_schema_version": ev_mod.EVALUATOR_SCHEMA_VERSION,
                "evaluator_sha256": ev_mod.get_evaluator_sha256(),
                "dry_run_mock": False,
                "dev_unseen_evaluated": False,
                "dev_unseen_frames_decoded": 0,
                "max_sanity_diff": 0.0,
                "eval_series_filter": "",
                "ctrl_seen_eval_count": 14,
                "jjk_rand64_eval_count": 32,
                "cudnn_deterministic": True,
                "allow_tf32": False,
                "train_rand64": {
                    "flow_only_rec_all": 0.05,
                    "full_rec_all": 0.06,
                    "flow_only_clean_line_f1_ci95_lo": -0.001,
                    "all_delta_line_f1": 0.001,
                    "all_delta_line_f1_ci95_hi": 0.005,
                    "full_dclean": 0.0001,
                    "flow_only_dclean": 0.0001,
                    "dclean_outside": 0.0001,
                },
                "ctrl_seen_14": {
                    "flow_only_clean_line_f1_ci95_lo": -0.01,
                    "all_delta_line_f1": 0.001,
                    "all_delta_line_f1_ci95_hi": 0.005,
                    "full_dclean": 0.0001,
                    "flow_only_dclean": 0.0001,
                    "dclean_outside": 0.0001,
                },
            }
            eval_json.write_text(json.dumps(eval_payload), encoding="utf-8")

            def _make_ckpt(name: str, extra_meta: dict) -> Path:
                p = Path(td) / name
                meta = {
                    "wf_version": "wf34",
                    "mode": "g2_train_sterile",
                    "step": 1528,
                    "signature": {"total_steps": 1528, "enable_gated_residual_flow": True},
                    **extra_meta,
                }
                torch.save(
                    {
                        "schema_version": "ifnet_anime_v3_h2_v2",
                        "enable_gated_residual_flow": True,
                        "ema_state_dict": {"w": torch.zeros(1)},
                        "metadata": meta,
                    },
                    str(p),
                )
                return p

            ckpt_auto = _make_ckpt("ema_auto.pt", {"auto_stopped": True, "phase1_exit_gate_passed": True})
            with self.assertRaises(ValueError) as ctx_a:
                tr.build_wf32_pregate_proof(eval_json, ckpt_auto, Path(td) / "p1.json")
            self.assertIn("#802", str(ctx_a.exception))

            ckpt_p1f = _make_ckpt("ema_p1f.pt", {"auto_stopped": False, "phase1_exit_gate_passed": False})
            with self.assertRaises(ValueError) as ctx_b:
                tr.build_wf32_pregate_proof(eval_json, ckpt_p1f, Path(td) / "p2.json")
            self.assertIn("#802", str(ctx_b.exception))

            # Legacy checkpoint without auto_stopped/phase1_exit_gate_passed keys stays backward-compatible
            ckpt_legacy = _make_ckpt("ema_legacy.pt", {})
            eval_payload["ema_ckpt_sha256"] = tr._sha256_file(ckpt_legacy)
            eval_json.write_text(json.dumps(eval_payload), encoding="utf-8")
            proof_p = Path(td) / "proof_legacy.json"
            tr.build_wf32_pregate_proof(eval_json, ckpt_legacy, proof_p)
            verified = tr.verify_wf32_pregate_proof(proof_p, ckpt_legacy)
            self.assertTrue(verified["passed"])


if __name__ == "__main__":
    unittest.main()
