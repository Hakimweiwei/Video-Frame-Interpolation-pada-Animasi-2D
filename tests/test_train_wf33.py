"""WF #33 Paket C CPU unit tests for scripts/train_ifnet_anime_v3.py (#456)."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import py_compile
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.train_ifnet_anime_v3 as tr3


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().lower()


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _make_mock_rows(n: int = 12, *, series_cycle: Sequence[str] = ("DEMON_SLAYER",)) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for i in range(n):
        ser = series_cycle[i % len(series_cycle)]
        clip_id = f"{ser}_clip_{i // 2:02d}"
        rows.append(
            {
                "triplet_id": f"{clip_id}_t{i:03d}",
                "clip_id": clip_id,
                "series": ser,
                "Series_Group_ID": ser,
                "x0": 16,
                "y0": 16,
                "crop_size": 64,
            }
        )
    return rows


def _make_fake_paket_b_modules():
    """Create lightweight pure-PyTorch mock modules matching Paket B's exact WF #33 contract."""
    import torch
    import torch.nn.functional as F

    cm_mod = types.ModuleType("scripts.anime_v3.clean_mask_v2")

    def compute_clean_mask_v2_torch(
        pred_base,
        gt,
        *,
        sigma: float = 3.0,
        tau: float = 0.72,
        line_tol_px: int = 1,
        erode_halo_px: int = 1,
        line_edge_thresh: float = 0.12,
    ):
        b, _, h, w = gt.shape
        dev = gt.device
        dmg = torch.zeros((b, 1, h, w), device=dev, dtype=torch.float32)
        dmg[:, :, : h // 2, :] = 1.0
        clean = 1.0 - dmg
        clean_line = torch.zeros((b, 1, h, w), device=dev, dtype=torch.float32)
        clean_line[:, :, h // 2 :, ::2] = 1.0
        gt_line = clean_line.clone()
        ssim_map = clean.clone()
        return {
            "damaged_v2": dmg,
            "clean_mask_v2": clean,
            "clean_line_v2": clean_line,
            "gt_line": gt_line,
            "ssim_map": ssim_map,
        }

    cm_mod.compute_clean_mask_v2_torch = compute_clean_mask_v2_torch

    def compute_gate_loss(
        gate_logits,
        gate_prob,
        damaged_v2,
        clean_line_v2,
        *,
        w_dmg: float = 2.0,
        w_clean: float = 1.0,
        w_clean_line: float = 5.0,
        w_dice: float = 0.25,
        w_tv: float = 0.02,
    ):
        weights = w_dmg * damaged_v2 + w_clean * (1.0 - damaged_v2) + w_clean_line * clean_line_v2
        bce = (F.binary_cross_entropy_with_logits(gate_logits, damaged_v2, reduction="none") * weights).mean()
        inter = (gate_prob * damaged_v2).sum()
        dice = 1.0 - (2.0 * inter + 1e-4) / (gate_prob.sum() + damaged_v2.sum() + 1e-4)
        tv = (gate_prob[:, :, 1:, :] - gate_prob[:, :, :-1, :]).abs().mean()
        total = bce + w_dice * dice + w_tv * tv
        return {"total": total, "bce": bce, "dice": dice, "tv": tv}

    def compute_delta_flow_clean_reg(delta_flow, clean_v2, clean_line_v2=None, *, w_line_mult: float = 2.0):
        w = clean_v2
        if clean_line_v2 is not None:
            w = w + (float(w_line_mult) - 1.0) * clean_line_v2
        if w.shape[-2:] != delta_flow.shape[-2:]:
            w = F.interpolate(w, size=delta_flow.shape[-2:], mode="area")
        return ((delta_flow ** 2).mean(dim=1, keepdim=True) * w).mean()

    return cm_mod, compute_gate_loss, compute_delta_flow_clean_reg


def _make_fake_h2_model_class(*, force_collapse_gate: bool = False):
    """Create a lightweight nn.Module implementing Paket A's exact H2 contract for CPU trainer tests."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from model.IFNet_HDv3 import IFNet

    class FakeH2Model(nn.Module):
        def __init__(self, *, gate_base_ch: int = 24, twin_grad_ckpt: bool = False) -> None:
            super().__init__()
            self.backbone = IFNet()
            for p in self.backbone.parameters():
                p.requires_grad = False
            self.backbone.eval()
            self.twin_conv = nn.Conv2d(6, 4, kernel_size=3, padding=1)
            nn.init.zeros_(self.twin_conv.weight)
            nn.init.zeros_(self.twin_conv.bias)
            self.gate_conv = nn.Conv2d(6, 1, kernel_size=3, padding=1)
            nn.init.zeros_(self.gate_conv.weight)
            nn.init.constant_(self.gate_conv.bias, -6.0 if force_collapse_gate else 0.0)
            self.vis_conv = nn.Conv2d(6, 2, kernel_size=3, padding=1)
            self.alpha_raw = nn.Parameter(torch.tensor(0.0))
            self.gate_base_ch = int(gate_base_ch)
            self.twin_grad_ckpt = bool(twin_grad_ckpt)

        @property
        def alpha(self):
            return torch.tanh(self.alpha_raw) * 0.5

        def h2_param_groups(self) -> Dict[str, List[nn.Parameter]]:
            return {
                "twin": list(self.twin_conv.parameters()),
                "gate": list(self.gate_conv.parameters()),
                "vis": list(self.vis_conv.parameters()) + [self.alpha_raw],
            }

        def _forward_core(self, x_crop):
            _, _, h, w = x_crop.shape
            ph = (64 - (h % 64)) % 64
            pw = (64 - (w % 64)) % 64
            x_pad = F.pad(x_crop, (0, pw, 0, ph), mode="replicate") if (ph > 0 or pw > 0) else x_crop
            with torch.no_grad():
                flow_list_b, mask_b, merged_b = self.backbone(x_pad, timestep=0.5, scale_list=[16, 8, 4, 2, 1])
            flow_base = flow_list_b[-1][:, :, :h, :w].detach().float()
            pred_base = merged_b[4][:, :, :h, :w].detach().float()
            mask_base = mask_b[:, :, :h, :w].detach().float()
            delta_flow = self.twin_conv(x_crop.float())
            gate_logits_full = self.gate_conv(x_crop.float())
            gate_logits_half = F.avg_pool2d(gate_logits_full, kernel_size=2, stride=2)
            gate_prob = torch.sigmoid(gate_logits_full)
            flow_final = flow_base + gate_prob * delta_flow
            vis_logits = F.avg_pool2d(self.vis_conv(x_crop.float()), kernel_size=2, stride=2)
            pred_final = pred_base + 0.01 * (flow_final[:, :3] - flow_base[:, :3]) + 0.0 * self.alpha
            merged_out = list(merged_b[:4]) + [pred_final]
            flow_list_out = [f[:, :, :h, :w].detach() for f in flow_list_b[:4]] + [flow_final]
            aux = {
                "pred": pred_final,
                "flow_list": flow_list_out,
                "flow_base": flow_base,
                "flow_twin": flow_base + delta_flow,
                "delta_flow": delta_flow,
                "gate_logits_half": gate_logits_half,
                "gate_logits_full": gate_logits_full,
                "gate_prob": gate_prob,
                "pred_base": pred_base,
                "pred_final": pred_final,
                "mask_base": mask_base,
                "mask_final": mask_base,
                "merged": merged_out,
                "vis_logits": vis_logits,
                "vis_logits_list": [vis_logits],
                "warped_img0": x_crop[:, :3],
                "warped_img1": x_crop[:, 3:6],
            }
            return flow_list_out, mask_base, merged_out, aux

        def forward(self, x, timestep=0.5, orig_hw=None, return_aux=False):
            fl, mk, mg, aux = self._forward_core(x)
            if return_aux:
                return fl, mk, mg, aux
            return fl, mk, mg

        def forward_fullframe_crop(self, x, *, inner_boxes, margin=192, timestep=0.5, orig_hw=None, return_aux=True):
            fl_f, mk_f, mg_f, aux_f = self._forward_core(x)
            pred_crops = []
            pred_base_crops = []
            flow_crops = []
            delta_crops = []
            gl_full_crops = []
            gl_half_crops = []
            gp_crops = []
            vis_crops = []
            for i in range(x.shape[0]):
                x0, y0, ch, cw = [int(v) for v in inner_boxes[i].tolist()]
                pred_crops.append(mg_f[4][i : i + 1, :, y0 : y0 + ch, x0 : x0 + cw])
                pred_base_crops.append(aux_f["pred_base"][i : i + 1, :, y0 : y0 + ch, x0 : x0 + cw])
                flow_crops.append(fl_f[-1][i : i + 1, :, y0 : y0 + ch, x0 : x0 + cw])
                delta_crops.append(aux_f["delta_flow"][i : i + 1, :, y0 : y0 + ch, x0 : x0 + cw])
                gl_full_crops.append(aux_f["gate_logits_full"][i : i + 1, :, y0 : y0 + ch, x0 : x0 + cw])
                gl_half_crops.append(aux_f["gate_logits_half"][i : i + 1, :, y0 // 2 : (y0 + ch) // 2, x0 // 2 : (x0 + cw) // 2])
                gp_crops.append(aux_f["gate_prob"][i : i + 1, :, y0 : y0 + ch, x0 : x0 + cw])
                vis_crops.append(aux_f["vis_logits"][i : i + 1, :, y0 // 2 : (y0 + ch) // 2, x0 // 2 : (x0 + cw) // 2])
            pred_c = torch.cat(pred_crops, dim=0)
            flow_c = torch.cat(flow_crops, dim=0)
            vis_c = torch.cat(vis_crops, dim=0)
            mg_out = list(mg_f[:4]) + [pred_c]
            fl_out = list(fl_f[:4]) + [flow_c]
            aux_out = {
                **aux_f,
                "pred": pred_c,
                "pred_final": pred_c,
                "pred_base": torch.cat(pred_base_crops, dim=0),
                "flow_list": fl_out,
                "delta_flow": torch.cat(delta_crops, dim=0),
                "gate_logits_full": torch.cat(gl_full_crops, dim=0),
                "gate_logits_half": torch.cat(gl_half_crops, dim=0),
                "gate_prob": torch.cat(gp_crops, dim=0),
                "merged": mg_out,
                "vis_logits": vis_c,
                "vis_logits_list": [vis_c],
            }
            return fl_out, mk_f, mg_out, aux_out

    return FakeH2Model


class TestTrainWF33(unittest.TestCase):
    def test_01_static_invariants_and_h2_cli_parsing(self) -> None:
        py_compile.compile(str(REPO_ROOT / "scripts" / "train_ifnet_anime_v3.py"), doraise=True)
        src = (REPO_ROOT / "scripts" / "train_ifnet_anime_v3.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        self.assertEqual(asserts, [], f"Production script must have 0 AST asserts, found: {asserts}")

        # Lazy torch check in clean subprocess
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        proc = subprocess.run(
            [sys.executable, "-B", "-c", "import sys, scripts.train_ifnet_anime_v3; print('torch' in sys.modules)"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc.stdout.strip(), "False")

        # Frozen pre-gate constants
        self.assertEqual(tr3.WF32_PREGATE_FULL_REC_MIN, 0.035)
        self.assertEqual(tr3.WF32_PREGATE_FLOW_ONLY_REC_MIN, 0.015)

        # CLI defaults & explicit parsing
        parser = tr3.build_arg_parser()
        a_def = parser.parse_args(["--out-dir", "tmp_out"])
        self.assertFalse(a_def.enable_gated_residual_flow)
        self.assertEqual(a_def.gate_base_ch, 24)
        self.assertFalse(a_def.twin_grad_ckpt)
        self.assertEqual(a_def.gate_warmup_steps, 200)
        self.assertAlmostEqual(a_def.mixed_crop_ratio, 0.5)
        self.assertEqual(a_def.train_series_filter, "")
        self.assertAlmostEqual(a_def.clean_v2_sigma, 3.0)
        self.assertAlmostEqual(a_def.clean_v2_tau, 0.72)
        self.assertAlmostEqual(a_def.w_gate, 1.0)
        self.assertAlmostEqual(a_def.w_delta_clean_reg, 0.002)
        self.assertFalse(a_def.deterministic_base_label)

        a_h2 = parser.parse_args([
            "--out-dir", "tmp_out",
            "--enable-gated-residual-flow",
            "--gate-base-ch", "16",
            "--twin-grad-ckpt",
            "--gate-warmup-steps", "50",
            "--mixed-crop-ratio", "0.5",
            "--train-series-filter", "DEMON_SLAYER",
            "--clean-v2-sigma", "3.5",
            "--clean-v2-tau", "0.75",
            "--w-gate", "1.2",
            "--w-delta-clean-reg", "0.003",
            "--deterministic-base-label",
        ])
        self.assertTrue(a_h2.enable_gated_residual_flow)
        self.assertEqual(a_h2.gate_base_ch, 16)
        self.assertTrue(a_h2.twin_grad_ckpt)
        self.assertEqual(a_h2.gate_warmup_steps, 50)
        self.assertEqual(a_h2.train_series_filter, "DEMON_SLAYER")
        self.assertTrue(a_h2.deterministic_base_label)

        # Fail-closed validation
        for bad_kw in (
            {"gate_base_ch": 2},
            {"gate_warmup_steps": -1},
            {"mixed_crop_ratio": 1.5},
            {"clean_v2_sigma": 0.0},
            {"clean_v2_tau": 1.5},
            {"w_gate": -0.1},
            {"w_delta_clean_reg": float("nan")},
        ):
            with self.assertRaises(ValueError):
                tr3.validate_h2_config(**bad_kw)

    def test_02_series_filter_clip_holdout_and_stratified_2plus2(self) -> None:
        rows = _make_mock_rows(12, series_cycle=("DEMON_SLAYER", "JUJUTSU_KAISEN"))
        ds_only = tr3.filter_rows_by_series(rows, "DEMON_SLAYER")
        self.assertEqual(len(ds_only), 6)
        self.assertTrue(all(r["series"] == "DEMON_SLAYER" for r in ds_only))
        with self.assertRaises(ValueError):
            tr3.filter_rows_by_series(rows, "UNKNOWN_ANIME")

        tr_rows, ho_rows = tr3.split_rows_clip_disjoint_holdout(rows, holdout_frac=0.20, seed=42)
        tr_clips = {r["clip_id"] for r in tr_rows}
        ho_clips = {r["clip_id"] for r in ho_rows}
        self.assertTrue(len(tr_clips) > 0 and len(ho_clips) > 0)
        self.assertEqual(tr_clips & ho_clips, set())

        # Stratified 2+2 pairing: every B=4 batch has exact 2 random + 2 damaged
        perm = list(range(12))
        sched = tr3.build_stratified_mixed_crop_schedule(perm, effective_batch=4, mixed_crop_ratio=0.5, seed=42, epoch=0)
        for b0 in range(0, 12, 4):
            n_rand = sum(1 for idx in perm[b0 : b0 + 4] if sched[idx])
            self.assertEqual(n_rand, 2, f"Batch {b0} must have exact 2 random + 2 damaged crops")

        # Dataset random crop unconditionally zeroes teacher maps and sets has_teacher=0
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            cdir = td_p / "ff_cache"
            small_rows = _make_mock_rows(4)
            man = tr3.build_or_verify_fullframe_base_cache(
                small_rows,
                cache_dir=cdir,
                backbone_ckpt=None,
                crop_size=64,
                device="cpu",
                dry_run_mock=True,
                seed=42,
                mode="g2_train_sterile",
                enforce_exact_counts=False,
            )
            ds = tr3.AnimeV3FullframeCropDataset(
                small_rows,
                base_cache_dir=cdir,
                base_cache_manifest=man,
                teacher_manifest=None,
                teacher_shards_root=None,
                crop_size=64,
                augment=False,
                seed=42,
                dry_run_mock=True,
                epoch=0,
                mode="g2_train_sterile",
                enforce_exact_counts=False,
                mixed_crop_ratio=0.5,
            )
            ds.set_crop_mode_schedule({0: False, 1: True, 2: False, 3: True})
            s_dmg = ds[0]
            s_rnd = ds[1]
            self.assertEqual(int(s_dmg["has_teacher"].item()), 1)
            self.assertEqual(int(s_dmg["is_random_crop"].item()), 0)
            self.assertEqual(int(s_rnd["has_teacher"].item()), 0)
            self.assertEqual(int(s_rnd["is_random_crop"].item()), 1)
            self.assertEqual(float(s_rnd["valid_ba"].abs().sum().item()), 0.0)
            self.assertEqual(float(s_rnd["valid_bc"].abs().sum().item()), 0.0)
            self.assertEqual(float(s_rnd["teacher_flow_t0"].abs().sum().item()), 0.0)
            self.assertEqual(float(s_rnd["teacher_flow_t1"].abs().sum().item()), 0.0)

    def test_03_hardening_781_and_cd_contract_784(self) -> None:
        import torch

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            good_ckpt = td_p / "ema_1528.pt"
            base_payload = {
                "state_dict": {"w": torch.zeros(1)},
                "ema_state_dict": {"w": torch.zeros(1)},
                "metadata": {
                    "wf_version": "wf33",
                    "mode": "g2_train_sterile",
                    "step": 1528,
                    "signature": {"total_steps": 1528, "enable_gated_residual_flow": True},
                },
            }
            torch.save(base_payload, str(good_ckpt))
            ckpt_sha = _sha256_file(good_ckpt)
            self.assertTrue(tr3._is_wf32_checkpoint(good_ckpt))

            # #781: missing mode, wrong mode, missing total_steps, wrong total_steps MUST all fail-closed
            for name, bad_meta in (
                ("missing_mode", {"step": 1528, "signature": {"total_steps": 1528}}),
                ("none_mode", {"mode": None, "step": 1528, "signature": {"total_steps": 1528}}),
                ("wrong_mode", {"mode": "g1_overfit", "step": 1528, "signature": {"total_steps": 1528}}),
                ("missing_total", {"mode": "g2_train_sterile", "step": 1528, "signature": {}}),
                ("wrong_total", {"mode": "g2_train_sterile", "step": 1528, "signature": {"total_steps": 764}}),
            ):
                bad_p = td_p / f"bad_{name}.pt"
                torch.save({**base_payload, "metadata": bad_meta}, str(bad_p))
                with self.assertRaises(ValueError, msg=f"#781 case {name} must fail-closed"):
                    tr3._verify_ema_ckpt_for_pregate(bad_p)

            # #783: mode=='g2_train_sterile' alone triggers _is_wf32_checkpoint
            sterile_only_p = td_p / "sterile_only.pt"
            torch.save({"state_dict": {}, "metadata": {"mode": "g2_train_sterile"}}, str(sterile_only_p))
            self.assertTrue(tr3._is_wf32_checkpoint(sterile_only_p))

            # #784 & #786 C<->D contract in build_wf32_pregate_proof & verify_wf32_pregate_proof
            fake_eval_sha = "a" * 64
            sterile_eval_v33 = {
                "schema_version": tr3.WF33_EVALUATOR_SCHEMA_VERSION,
                "evaluator_sha256": fake_eval_sha,
                "max_sanity_diff": 1e-6,
                "eval_series_filter": "",
                "ctrl_seen_eval_count": 14,
                "jjk_rand64_eval_count": 32,
                "cudnn_deterministic": True,
                "allow_tf32": False,
                "dry_run_mock": False,
                "dev_unseen_frames_decoded": 0,
                "dev_unseen_evaluated": False,
                "ema_ckpt_sha256": ckpt_sha,
                "train_rand64": {
                    "flow_only_rec_all": 0.025,
                    "full_rec_all": 0.045,
                    "flow_only_clean_line_f1_ci95_lo": -0.020,
                    "all_delta_line_f1": -0.004,
                    "all_delta_line_f1_ci95_hi": 0.001,
                    "full_dclean": -0.002,
                    "flow_only_dclean": 0.0002,
                    "dclean_outside": 0.0001,
                },
                "ctrl_seen_14": {
                    "flow_only_clean_line_f1_ci95_lo": -0.040,
                    "all_delta_line_f1": -0.005,
                    "all_delta_line_f1_ci95_hi": -0.001,
                    "full_dclean": -0.003,
                    "flow_only_dclean": 0.0003,
                    "dclean_outside": 0.0001,
                },
            }
            ev_p = _write_json(td_p / "eval_wf33.json", sterile_eval_v33)
            proof_p = td_p / "proof_wf33.json"
            with mock.patch.object(tr3, "_get_expected_evaluator_sha256", return_value=fake_eval_sha):
                built = tr3.build_wf32_pregate_proof(ev_p, good_ckpt, proof_p)
                self.assertEqual(built["schema_version"], tr3.WF33_PREGATE_PROOF_SCHEMA_VERSION)
                self.assertEqual(built["evaluator_schema_version"], tr3.WF33_EVALUATOR_SCHEMA_VERSION)
                self.assertEqual(built["evaluator_sha256"], fake_eval_sha)
                self.assertEqual(built["eval_series_filter"], "")
                self.assertEqual(built["ctrl_seen_eval_count"], 14)
                self.assertEqual(built["jjk_rand64_eval_count"], 32)
                self.assertTrue(built["cudnn_deterministic"])
                self.assertFalse(built["allow_tf32"])

                verified = tr3.verify_wf32_pregate_proof(proof_p, good_ckpt)
                self.assertTrue(verified["passed"])
                self.assertEqual(verified["evaluator_sha256"], fake_eval_sha)

                # Tamper max_sanity_diff > 1e-5 -> fail-closed
                bad_msd_p = _write_json(td_p / "bad_msd.json", {**sterile_eval_v33, "max_sanity_diff": 2e-5})
                with self.assertRaises(ValueError):
                    tr3.build_wf32_pregate_proof(bad_msd_p, good_ckpt, td_p / "p_bad_msd.json")

                # Tamper evaluator_sha256 -> fail-closed
                bad_sha_p = _write_json(td_p / "bad_sha.json", {**sterile_eval_v33, "evaluator_sha256": "b" * 64})
                with self.assertRaises(ValueError):
                    tr3.build_wf32_pregate_proof(bad_sha_p, good_ckpt, td_p / "p_bad_sha.json")

                # #786: filtered series, wrong ctrl/jjk counts, or non-deterministic eval MUST fail-closed
                for bad_k, bad_v in (
                    ("eval_series_filter", "DEMON_SLAYER"),
                    ("ctrl_seen_eval_count", 6),
                    ("jjk_rand64_eval_count", 64),
                    ("cudnn_deterministic", False),
                    ("allow_tf32", True),
                ):
                    bad_786_p = _write_json(td_p / f"bad_786_{bad_k}.json", {**sterile_eval_v33, bad_k: bad_v})
                    with self.assertRaises(ValueError, msg=f"#786 {bad_k}={bad_v!r} must fail-closed"):
                        tr3.build_wf32_pregate_proof(bad_786_p, good_ckpt, td_p / f"p_786_{bad_k}.json")

                # Claude1 M1: H2 checkpoint MUST reject downgrade to legacy WF #32 eval JSON without WF #33 schema
                legacy_ev_for_h2 = {
                    k: v
                    for k, v in sterile_eval_v33.items()
                    if k not in ("schema_version", "evaluator_sha256", "max_sanity_diff")
                }
                legacy_ev_p = _write_json(td_p / "legacy_ev_for_h2.json", legacy_ev_for_h2)
                with self.assertRaises(ValueError):
                    tr3.build_wf32_pregate_proof(legacy_ev_p, good_ckpt, td_p / "p_downgrade.json")

            # Disk evaluator SHA drift at verify time -> fail-closed
            with mock.patch.object(tr3, "_get_expected_evaluator_sha256", return_value="c" * 64):
                with self.assertRaises(ValueError):
                    tr3.verify_wf32_pregate_proof(proof_p, good_ckpt)

    def test_04_h2_2phase_training_loop_jsonl_resume_and_autostop(self) -> None:
        import scripts.anime_v3.losses_v3 as lv3
        import model.IFNet_AnimeV3 as m_v3

        cm_mod, fake_gate_loss, fake_delta_reg = _make_fake_paket_b_modules()
        FakeH2 = _make_fake_h2_model_class(force_collapse_gate=False)
        FakeH2Collapse = _make_fake_h2_model_class(force_collapse_gate=True)

        def _fake_build(cls):
            def _fn(backbone_ckpt_path=None, device="cpu", **kw):
                return cls(gate_base_ch=kw.get("gate_base_ch", 24), twin_grad_ckpt=kw.get("twin_grad_ckpt", False)).to(device)
            return _fn

        rows = _make_mock_rows(12, series_cycle=("DEMON_SLAYER",))
        prev_cm_mod = sys.modules.get("scripts.anime_v3.clean_mask_v2")
        sys.modules["scripts.anime_v3.clean_mask_v2"] = cm_mod
        try:
            with tempfile.TemporaryDirectory() as td, \
                 mock.patch.object(lv3, "compute_gate_loss", fake_gate_loss, create=True), \
                 mock.patch.object(lv3, "compute_delta_flow_clean_reg", fake_delta_reg, create=True):
                td_p = Path(td)
                # 1) 2-phase schedule (warmup=2 -> joint=2) + resume step 2 -> 4
                out_h2 = td_p / "h2_run"
                with mock.patch.object(m_v3, "build_ifnet_anime_v3", side_effect=_fake_build(FakeH2)):
                    res1 = tr3._run_training_loop(
                        mode="g2_train_sterile",
                        arm="C",
                        train_rows=rows,
                        data_root=td_p,
                        patch_root=td_p,
                        out_dir=out_h2,
                        teacher_manifest=None,
                        teacher_shards_root=None,
                        backbone_ckpt=None,
                        device="cpu",
                        dry_run_mock=True,
                        crop_size=64,
                        effective_batch=4,
                        microbatch=2,
                        total_steps=4,
                        augment=False,
                        seed=42,
                        num_workers=0,
                        prefetch_factor=1,
                        pin_memory=False,
                        resume=False,
                        save_every_steps=2,
                        max_steps_override=2,
                        context_mode="fullframe",
                        context_margin=192,
                        enable_gated_residual_flow=True,
                        gate_warmup_steps=2,
                        mixed_crop_ratio=0.5,
                    )
                    self.assertEqual(res1["step"], 2)
                    self.assertTrue(res1["enable_gated_residual_flow"])
                    self.assertFalse(res1["auto_stopped"])
                    # Phase 1 end holdout check is diagnostic only (0 strike)
                    self.assertTrue(len(res1["holdout_eval_history"]) >= 1)
                    self.assertTrue(res1["holdout_eval_history"][0]["is_warmup_diagnostic"])
                    self.assertFalse(res1["holdout_eval_history"][0]["strike_counted"])

                    # Resume step 2 -> 4 (Phase 2 joint)
                    res2 = tr3._run_training_loop(
                        mode="g2_train_sterile",
                        arm="C",
                        train_rows=rows,
                        data_root=td_p,
                        patch_root=td_p,
                        out_dir=out_h2,
                        teacher_manifest=None,
                        teacher_shards_root=None,
                        backbone_ckpt=None,
                        device="cpu",
                        dry_run_mock=True,
                        crop_size=64,
                        effective_batch=4,
                        microbatch=2,
                        total_steps=4,
                        augment=False,
                        seed=42,
                        num_workers=0,
                        prefetch_factor=1,
                        pin_memory=False,
                        resume=True,
                        save_every_steps=2,
                        context_mode="fullframe",
                        context_margin=192,
                        enable_gated_residual_flow=True,
                        gate_warmup_steps=2,
                        mixed_crop_ratio=0.5,
                    )
                    self.assertEqual(res2["step"], 4)
                    jsonl_p = Path(res2["h2_metrics_jsonl"])
                    self.assertTrue(jsonl_p.is_file())
                    lines = [json.loads(ln) for ln in jsonl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
                    self.assertEqual(len(lines), 4)
                    # Phase 1 steps (1, 2): twin grad must be 0.0, gate grad > 0
                    self.assertEqual(lines[0]["phase"], 1)
                    self.assertEqual(lines[0]["grad_norm_twin"], 0.0)
                    self.assertGreater(lines[0]["grad_norm_gate"], 0.0)
                    # Phase 2 steps (3, 4): twin grad > 0 & required keys present
                    self.assertEqual(lines[2]["phase"], 2)
                    self.assertGreater(lines[2]["grad_norm_twin"], 0.0)
                    for req_k in (
                        "grad_norm_twin", "grad_norm_gate", "grad_norm_vis",
                        "cos_tf_reg", "cos_tf_bce", "train_dmg_frac",
                        "mean_g_dmg", "mean_g_cln_line_half", "mean_g_cln_line_full",
                    ):
                        self.assertIn(req_k, lines[2])

                # 2) Post-warmup 2-strike auto-stop when gate collapses (mean_g_dmg < 0.30)
                out_abort = td_p / "h2_abort"
                with mock.patch.object(m_v3, "build_ifnet_anime_v3", side_effect=_fake_build(FakeH2Collapse)):
                    res_ab = tr3._run_training_loop(
                        mode="g2_train_sterile",
                        arm="C",
                        train_rows=rows,
                        data_root=td_p,
                        patch_root=td_p,
                        out_dir=out_abort,
                        teacher_manifest=None,
                        teacher_shards_root=None,
                        backbone_ckpt=None,
                        device="cpu",
                        dry_run_mock=True,
                        crop_size=64,
                        effective_batch=4,
                        microbatch=2,
                        total_steps=8,
                        augment=False,
                        seed=42,
                        num_workers=0,
                        prefetch_factor=1,
                        pin_memory=False,
                        resume=False,
                        save_every_steps=8,
                        context_mode="fullframe",
                        context_margin=192,
                        enable_gated_residual_flow=True,
                        gate_warmup_steps=1,
                        mixed_crop_ratio=0.5,
                    )
                    self.assertTrue(res_ab["auto_stopped"])
                    self.assertGreaterEqual(res_ab["h2_autostop_strikes"], 2)
                    self.assertLess(res_ab["step"], 8)
        finally:
            if prev_cm_mod is None:
                sys.modules.pop("scripts.anime_v3.clean_mask_v2", None)
            else:
                sys.modules["scripts.anime_v3.clean_mask_v2"] = prev_cm_mod

    def test_05_h2_g0_probe_fail_closed_cpu_and_det_fallback(self) -> None:
        import scripts.anime_v3.losses_v3 as lv3
        import model.IFNet_AnimeV3 as m_v3

        cm_mod, fake_gate_loss, fake_delta_reg = _make_fake_paket_b_modules()
        FakeH2 = _make_fake_h2_model_class(force_collapse_gate=False)

        prev_cm_mod = sys.modules.get("scripts.anime_v3.clean_mask_v2")
        sys.modules["scripts.anime_v3.clean_mask_v2"] = cm_mod
        try:
            with tempfile.TemporaryDirectory() as td, \
                 mock.patch.object(lv3, "compute_gate_loss", fake_gate_loss, create=True), \
                 mock.patch.object(lv3, "compute_delta_flow_clean_reg", fake_delta_reg, create=True), \
                 mock.patch.object(m_v3, "build_ifnet_anime_v3", side_effect=lambda backbone_ckpt_path=None, device="cpu", **kw: FakeH2().to(device)):
                td_p = Path(td)
                # Non-mock H2 G0 on --device cpu MUST fail-closed (Veren M1)
                with self.assertRaises(ValueError):
                    tr3.run_g0_probe(
                        data_root=td_p,
                        out_dir=td_p / "g0_h2_cpu_fail",
                        device="cpu",
                        dry_run_mock=False,
                        enable_gated_residual_flow=True,
                        context_mode="fullframe",
                        context_margin=192,
                    )

                # Mock H2 G0 with det_overhead=0.35 > 0.25 records explicit fallback
                res = tr3.run_g0_probe(
                    data_root=td_p,
                    out_dir=td_p / "g0_h2_ok",
                    device="cpu",
                    dry_run_mock=True,
                    seed=42,
                    enable_gated_residual_flow=True,
                    context_mode="fullframe",
                    context_margin=192,
                    vram_probe_fn=lambda csz, mb: (True, 5200.0, 0.40, 0.35),
                )
                self.assertTrue(res["passed"])
                self.assertEqual(res["step0_delta_flow_max_abs"], 0.0)
                self.assertTrue(res["gt_none_bit_identical"])
                self.assertGreater(res["twin_grad_norm"], 0.0)
                self.assertGreater(res["gate_grad_norm"], 0.0)
                self.assertEqual(res["backbone_grad_norm"], 0.0)
                self.assertTrue(res["backbone_sha_unchanged"])
                self.assertIsNotNone(res["training_determinism_fallback"])
                self.assertFalse(res["training_determinism_fallback"]["cudnn_deterministic"])
                self.assertFalse(res["training_determinism_fallback"]["allow_tf32"])
        finally:
            if prev_cm_mod is None:
                sys.modules.pop("scripts.anime_v3.clean_mask_v2", None)
            else:
                sys.modules["scripts.anime_v3.clean_mask_v2"] = prev_cm_mod

    def test_06_hotfix_c1_c5_regressions(self) -> None:
        # C1: filter_rows_by_series reads Series_Group_ID & rejects forbidden series/splits
        manifest_rows = [
            {"triplet_id": "t0", "clip_id": "c0", "Series_Group_ID": "DEMON_SLAYER"},
            {"triplet_id": "t1", "clip_id": "c1", "Series_Group_ID": "JUJUTSU_KAISEN"},
        ]
        ds_only = tr3.filter_rows_by_series(manifest_rows, "DEMON_SLAYER")
        self.assertEqual(len(ds_only), 1)
        self.assertEqual(ds_only[0]["triplet_id"], "t0")
        for bad_ser in ("dev_unseen", "HOLD24", "val_split", "test_set"):
            with self.assertRaises(ValueError):
                tr3.filter_rows_by_series(manifest_rows, bad_ser)

        # C2: AnimeV3FullframeCropDataset works without fullframe_base_cache on H2 on-the-fly mode
        small_rows = _make_mock_rows(4)
        ds_nocache = tr3.AnimeV3FullframeCropDataset(
            small_rows,
            base_cache_dir=None,
            base_cache_manifest=None,
            teacher_manifest=None,
            teacher_shards_root=None,
            crop_size=64,
            augment=False,
            seed=42,
            dry_run_mock=True,
            epoch=0,
            mode="g2_train_sterile",
            enforce_exact_counts=False,
            mixed_crop_ratio=0.5,
        )
        sample = ds_nocache[0]
        self.assertEqual(tuple(sample["gt"].shape), (3, 64, 64))
        self.assertEqual(tuple(sample["inner_box"].shape), (4,))

    def test_07_rev2_blockers_785_787_and_m1_m3(self) -> None:
        import torch
        import scripts.anime_v3.losses_v3 as lv3
        import model.IFNet_AnimeV3 as m_v3

        # 1) #787(a): weight_decay=0.0 for alpha_raw, bias, and 1D norm params
        FakeH2 = _make_fake_h2_model_class(force_collapse_gate=False)
        m = FakeH2()
        gate_gs, joint_gs, _ = tr3._build_h2_optimizer_param_groups(m, lr_backbone=3e-5)
        name_by_id = {id(p): n for n, p in m.named_parameters()}
        for g in gate_gs + joint_gs:
            for p in g["params"]:
                pname = name_by_id[id(p)]
                if p.ndim < 2 or pname.endswith(".bias") or "alpha_raw" in pname:
                    self.assertEqual(g["weight_decay"], 0.0, f"{pname} must have weight_decay=0.0")
                else:
                    self.assertAlmostEqual(g["weight_decay"], tr3.LOCKED_WEIGHT_DECAY)

        # 2) #787(c): mean_g_cln_line_half uses 2x2 OR (preserves single 1px pixel in 2x2 block)
        cln_line = torch.zeros((1, 1, 8, 8), dtype=torch.float32)
        cln_line[0, 0, 0, 0] = 1.0  # 1/4 of 2x2 block -> area=0.25 would drop, 2x2 OR preserves!
        dmg = torch.zeros((1, 1, 8, 8), dtype=torch.float32)
        dmg[0, 0, 4:, :] = 1.0
        aux_diag = {
            "gate_prob": torch.full((1, 1, 8, 8), 0.75, dtype=torch.float32),
            "gate_logits_half": torch.zeros((1, 1, 4, 4), dtype=torch.float32),  # sigmoid == 0.5
        }
        diag = tr3._compute_h2_gate_diagnostics(aux_diag, {"damaged_v2": dmg, "clean_line_v2": cln_line})
        self.assertEqual(diag["cln_half_cnt"], 1.0)
        self.assertAlmostEqual(diag["mean_g_cln_line_half"], 0.5, places=6)

        # 3) M3: stratified 2+2 interleaves 1+1 per microbatch=2 inside B=4
        perm = list(range(12))
        sched = tr3.build_stratified_mixed_crop_schedule(perm, effective_batch=4, mixed_crop_ratio=0.5, seed=42, epoch=0)
        for s in range(0, 12, 2):
            self.assertEqual(sum(1 for idx in perm[s : s + 2] if sched[idx]), 1)

        # 4) #785: G2-Sterile (train_series_filter="") trains ALL rows; G1 DS-only splits 80/20
        cm_mod, fake_gate_loss, fake_delta_reg = _make_fake_paket_b_modules()
        rows_full = _make_mock_rows(12, series_cycle=("DEMON_SLAYER", "JUJUTSU_KAISEN"))
        rows_ds = _make_mock_rows(12, series_cycle=("DEMON_SLAYER",))
        prev_cm = sys.modules.get("scripts.anime_v3.clean_mask_v2")
        sys.modules["scripts.anime_v3.clean_mask_v2"] = cm_mod
        try:
            with tempfile.TemporaryDirectory() as td, \
                 mock.patch.object(lv3, "compute_gate_loss", fake_gate_loss, create=True), \
                 mock.patch.object(lv3, "compute_delta_flow_clean_reg", fake_delta_reg, create=True), \
                 mock.patch.object(m_v3, "build_ifnet_anime_v3", side_effect=lambda backbone_ckpt_path=None, device="cpu", **kw: FakeH2().to(device)):
                td_p = Path(td)
                r_g2 = tr3._run_training_loop(
                    mode="g2_train_sterile",
                    arm="C",
                    train_rows=rows_full,
                    data_root=td_p,
                    patch_root=td_p,
                    out_dir=td_p / "g2_full",
                    teacher_manifest=None,
                    teacher_shards_root=None,
                    backbone_ckpt=None,
                    device="cpu",
                    dry_run_mock=True,
                    crop_size=64,
                    effective_batch=4,
                    microbatch=2,
                    total_steps=2,
                    augment=False,
                    seed=42,
                    num_workers=0,
                    prefetch_factor=1,
                    pin_memory=False,
                    resume=False,
                    save_every_steps=2,
                    context_mode="fullframe",
                    context_margin=192,
                    enable_gated_residual_flow=True,
                    gate_warmup_steps=1,
                    train_series_filter="",
                )
                self.assertEqual(r_g2["n_eff_train_rows"], 12)
                self.assertEqual(r_g2["holdout_mode"], "g2_full_train_diagnostic")
                self.assertIsNone(r_g2["fullframe_base_cache_dir"])
                self.assertFalse(r_g2["allow_tf32"])

                r_g1 = tr3._run_training_loop(
                    mode="g2_train_sterile",
                    arm="C",
                    train_rows=rows_ds,
                    data_root=td_p,
                    patch_root=td_p,
                    out_dir=td_p / "g1_ds",
                    teacher_manifest=None,
                    teacher_shards_root=None,
                    backbone_ckpt=None,
                    device="cpu",
                    dry_run_mock=True,
                    crop_size=64,
                    effective_batch=4,
                    microbatch=2,
                    total_steps=2,
                    augment=False,
                    seed=42,
                    num_workers=0,
                    prefetch_factor=1,
                    pin_memory=False,
                    resume=False,
                    save_every_steps=2,
                    context_mode="fullframe",
                    context_margin=192,
                    enable_gated_residual_flow=True,
                    gate_warmup_steps=1,
                    train_series_filter="DEMON_SLAYER",
                )
                self.assertLess(r_g1["n_eff_train_rows"], 12)
                self.assertEqual(r_g1["holdout_mode"], "g1_ds_clip_disjoint")
                self.assertGreater(r_g1["n_holdout_rows"], 0)
        finally:
            if prev_cm is None:
                sys.modules.pop("scripts.anime_v3.clean_mask_v2", None)
            else:
                sys.modules["scripts.anime_v3.clean_mask_v2"] = prev_cm


if __name__ == "__main__":
    unittest.main()
