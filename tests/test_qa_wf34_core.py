"""WF #34 Independent QA & Real Cross-Package Integration Suite (`#467`, Venn).

CPU-only (`CUDA_VISIBLE_DEVICES=-1`), `0` GPU, `0` `dev_unseen`, `0` AST `assert`.
Tests REAL Paket A (`model/IFNet_AnimeV3.py`) x Paket B (`clean_mask_v2.py`, `losses_v3.py`)
x Paket C (`train_ifnet_anime_v3.py`) integration WITHOUT fake models or fake loss stubs,
plus `l2_guards.py` & `eval_wf32_sterile.py` C<->D compatibility and frozen-file integrity.
"""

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


FROZEN_FILES_EXPECTED_SHA256: Dict[str, str] = {
    "model/IFNet_HDv3.py": "655b4c772b037967b86c2dd31c8fa3b5323b79dd9a0e0088708d89149bbc8a32",
    "model/warplayer.py": "27a7155b686cfaf4a88bc946891fa9555af221ba7087bfa66009fa7c62842634",
    "scripts/anime_v3/splits_and_teacher.py": "316294845b4307b1725c14e24c329ae28f9ed094118184cbbf63c63a35fd5ba4",
    "scripts/anime_v3/train_fullframe.py": "24858e77eeb6fc0323052cb9e387788be108f27a5ea06aea5d9356c8c0da25fb",
    "scripts/diagnose_m4_train.py": "794bdd89799f5665a9e0162281348ea9f0fb01caaa0210b20a573cd6fd4742b7",
    "scripts/eval_wf32_sterile.py": "aa2ca798f918fadee131cfa020f6054623ac03172a6a444b25a244e4c5724a49",
}

WF34_PROD_FILES: List[str] = [
    "model/IFNet_AnimeV3.py",
    "scripts/anime_v3/clean_mask_v2.py",
    "scripts/anime_v3/losses_v3.py",
    "scripts/train_ifnet_anime_v3.py",
]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().lower()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _state_dict_sha256(sd: Mapping[str, Any], *, prefix: str = "") -> str:
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        if prefix and not str(k).startswith(prefix):
            continue
        h.update(str(k).encode("utf-8"))
        arr = sd[k].detach().cpu().contiguous().numpy()
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest().lower()


def _make_anime_cel_triplet_u8(seed: int, hw: tuple[int, int] = (128, 128)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic anime cel triplet (bright flat cel + dark ink lines + moving shape) for real dark-ridge & damage."""
    rng = np.random.default_rng(seed)
    h, w = hw
    base = np.full((h, w, 3), 218, dtype=np.uint8)
    # Dark 1-2px ink lines across frame so dark-ridge and Sobel lines exist in every crop
    for y in (16, 40, 68, 96, 112):
        if y < h - 1:
            base[y : y + 2, 8 : w - 8, :] = 16
    for x in (20, 52, 84, 108):
        if x < w - 1:
            base[8 : h - 8, x : x + 2, :] = 20
    # Colored region + moving object between A, B, C so pred_base != gt in local area
    img_a = base.copy()
    img_b = base.copy()
    img_c = base.copy()
    dx = int(rng.integers(4, 10))
    img_a[30:58, 28:56, :] = np.array([210, 70, 50], dtype=np.uint8)
    img_b[30:58, 28 + dx : 56 + dx, :] = np.array([210, 70, 50], dtype=np.uint8)
    img_c[30:58, 28 + 2 * dx : 56 + 2 * dx, :] = np.array([210, 70, 50], dtype=np.uint8)
    return img_a, img_b, img_c


def _make_mock_train_fullframe_dir(
    root_dir: Path,
    rows: List[Dict[str, Any]],
    *,
    hw: tuple[int, int] = (128, 128),
) -> Path:
    """Create a valid `train_fullframe_manifest.json` + lossless PNGs on CPU (0 real media)."""
    import cv2

    root_dir.mkdir(parents=True, exist_ok=True)
    h, w = hw
    triplets: Dict[str, Any] = {}
    clip_ids = set()
    for i, r in enumerate(rows):
        tid = str(r["triplet_id"])
        cid = str(r["clip_id"])
        clip_ids.add(cid)
        ent: Dict[str, Any] = {
            "triplet_id": tid,
            "clip_id": cid,
            "Series_Group_ID": str(r["Series_Group_ID"]),
            "idx_A": int(r.get("idx_A", 10)),
            "idx_B": int(r.get("idx_B", 11)),
            "idx_C": int(r.get("idx_C", 12)),
            "step": int(r.get("step", 1)),
            "x0": int(r.get("x0", 16)),
            "y0": int(r.get("y0", 16)),
            "crop_size": int(r.get("crop_size", 64)),
            "hw": [h, w],
            "original_path": str(r.get("original_path", f"clips/{cid}.mp4")),
        }
        img_a, img_b, img_c = _make_anime_cel_triplet_u8(seed=3400 + i, hw=hw)
        for lt, img in (("A", img_a), ("B", img_b), ("C", img_c)):
            rel = f"frames/{tid}_{lt}.png"
            fp = root_dir / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            ok, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            if not ok:
                raise RuntimeError("cv2.imencode failed")
            raw = buf.tobytes()
            fp.write_bytes(raw)
            ent[f"rel_{lt}"] = rel
            ent[f"sha256_{lt}"] = _sha256_bytes(raw)
            ent[f"bytes_{lt}"] = len(raw)
        triplets[tid] = ent

    manifest = {
        "schema_version": "wf31_train_fullframe_png_v1",
        "n_triplets": len(triplets),
        "n_clips": len(clip_ids),
        "triplets": triplets,
    }
    (root_dir / "train_fullframe_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return root_dir


def _make_mock_ds_and_jjk_rows(n_ds: int = 16, n_jjk: int = 8) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for i in range(n_ds):
        rows.append(
            {
                "triplet_id": f"ds_qa34_{i:03d}",
                "clip_id": f"CLIP_DS_QA34_{i // 2:02d}",
                "Series_Group_ID": "DEMON_SLAYER",
                "series": "DEMON_SLAYER",
                "x0": 16,
                "y0": 16,
                "crop_size": 64,
            }
        )
    for i in range(n_jjk):
        rows.append(
            {
                "triplet_id": f"jjk_qa34_{i:03d}",
                "clip_id": f"CLIP_JJK_QA34_{i // 2:02d}",
                "Series_Group_ID": "JUJUTSU_KAISEN",
                "series": "JUJUTSU_KAISEN",
                "x0": 16,
                "y0": 16,
                "crop_size": 64,
            }
        )
    return rows


def _make_mock_splits_and_shards(
    base_dir: Path,
    rows: List[Dict[str, Any]],
    *,
    hw: tuple[int, int] = (128, 128),
) -> tuple[Path, Path, Path, Path]:
    """Create minimal self-contained splits_dir, teacher_shards_dir, train_fullframe_dir, and backbone ckpt."""
    import csv
    import torch
    from model.IFNet_HDv3 import IFNet

    splits_dir = base_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = ["triplet_id", "clip_id", "Series_Group_ID", "series", "x0", "y0", "crop_size"]
    train_csv = splits_dir / "wf30_train_1529_manifest.csv"
    with train_csv.open("w", newline="", encoding="utf-8") as fh:
        w_csv = csv.DictWriter(fh, fieldnames=fieldnames)
        w_csv.writeheader()
        for r in rows:
            w_csv.writerow({k: r[k] for k in fieldnames})

    ctrl_csv = splits_dir / "wf30_ctrl_seen_14_manifest.csv"
    with ctrl_csv.open("w", newline="", encoding="utf-8") as fh:
        w_csv = csv.DictWriter(fh, fieldnames=fieldnames)
        w_csv.writeheader()
        w_csv.writerow(
            {
                "triplet_id": "ctrl_qa34_000",
                "clip_id": "CLIP_CTRL_QA34_00",
                "Series_Group_ID": "DEMON_SLAYER",
                "series": "DEMON_SLAYER",
                "x0": 16,
                "y0": 16,
                "crop_size": 64,
            }
        )

    dev_csv = splits_dir / "wf30_dev_unseen_16_manifest.csv"
    with dev_csv.open("w", newline="", encoding="utf-8") as fh:
        w_csv = csv.DictWriter(fh, fieldnames=fieldnames)
        w_csv.writeheader()

    from scripts.anime_v3.splits_and_teacher import WF30_SPLIT_SCHEMA_VERSION

    split_audit = {
        "schema_version": WF30_SPLIT_SCHEMA_VERSION,
        "sterility": {
            "train_vs_dev_unseen_clip_overlap": 0,
            "train_vs_ctrl_seen_clip_overlap": 0,
        },
        "output_csv_sha256": {
            "wf30_train_1529_manifest.csv": _sha256_file(train_csv),
            "wf30_dev_unseen_16_manifest.csv": _sha256_file(dev_csv),
            "wf30_ctrl_seen_14_manifest.csv": _sha256_file(ctrl_csv),
        },
    }
    (splits_dir / "wf30_split_audit.json").write_text(json.dumps(split_audit, indent=2), encoding="utf-8")

    # Teacher shards matching crop_size=64
    shards_dir = base_dir / "teacher_shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    entries: Dict[str, Any] = {}
    for i, r in enumerate(rows):
        tid = str(r["triplet_id"])
        rel = f"shards/{tid}.npz"
        sp = shards_dir / rel
        sp.parent.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(7000 + i)
        # Nonzero teacher flow (3-8 px) on damaged regions so twin gradient is live & measurable
        tf0 = rng.normal(loc=4.0, scale=1.0, size=(2, 64, 64)).astype(np.float16)
        tf1 = rng.normal(loc=-4.0, scale=1.0, size=(2, 64, 64)).astype(np.float16)
        vba = np.ones((1, 64, 64), dtype=np.uint8)
        vbc = np.ones((1, 64, 64), dtype=np.uint8)
        vis0 = np.ones((1, 64, 64), dtype=np.uint8)
        vis1 = np.ones((1, 64, 64), dtype=np.uint8)
        np.savez_compressed(
            str(sp),
            teacher_flow_t0=tf0,
            teacher_flow_t1=tf1,
            valid_ba=vba,
            valid_bc=vbc,
            vis_t0=vis0,
            vis_t1=vis1,
        )
        entries[tid] = {
            "rel_path": rel,
            "sha256": _sha256_file(sp),
        }
    t_man = {
        "schema_version": "wf30_teacher_shards_v1",
        "raft_ckpt_sha256": "0" * 64,
        "entries": entries,
    }
    (shards_dir / "teacher_shards_manifest.json").write_text(json.dumps(t_man, indent=2), encoding="utf-8")

    ff_dir = _make_mock_train_fullframe_dir(base_dir / "train_fullframe_png", rows, hw=hw)

    ckpt_p = base_dir / "flownet_mock.pkl"
    torch.manual_seed(3434)
    net = IFNet().eval()
    torch.save({f"module.{k}": v.detach().cpu() for k, v in net.state_dict().items()}, str(ckpt_p))

    return splits_dir, shards_dir, ff_dir, ckpt_p


class TestQAWF34Core(unittest.TestCase):
    def test_01_frozen_and_static_invariants_wf34(self) -> None:
        # 1) 5 frozen files + eval_wf32_sterile.py strictly untouched
        for rel, exp_sha in FROZEN_FILES_EXPECTED_SHA256.items():
            fp = REPO_ROOT / rel
            self.assertTrue(fp.is_file(), f"Missing frozen file: {rel}")
            got = _sha256_file(fp)
            self.assertEqual(got, exp_sha.lower(), f"Frozen/untouched file changed: {rel} ({got} != {exp_sha})")

        # 2) 0 AST assert & 0 LPIPS imports in all WF #34 production modules and this QA file
        for rel in WF34_PROD_FILES + ["tests/test_qa_wf34_core.py"]:
            fp = REPO_ROOT / rel
            tree = ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))
            asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            self.assertEqual(asserts, [], f"Forbidden AST assert in {rel}: lines {asserts}")
            if rel in WF34_PROD_FILES:
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            self.assertNotIn("lpips", alias.name.lower(), f"Forbidden lpips import in {rel}")
                    elif isinstance(node, ast.ImportFrom):
                        mod_str = node.module or ""
                        if mod_str == "scripts.anime_v3.check_wf35_phase1_lpips_gate" and all(
                            a.name == "get_script_sha256" for a in node.names
                        ):
                            continue
                        self.assertNotIn("lpips", mod_str.lower(), f"Forbidden lpips import in {rel}")

        # 3) torch_on_import == False in fresh python -B subprocesses
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        for mod in (
            "model.IFNet_AnimeV3",
            "scripts.anime_v3.clean_mask_v2",
            "scripts.anime_v3.losses_v3",
            "scripts.train_ifnet_anime_v3",
            "scripts.eval_wf32_sterile",
        ):
            proc = subprocess.run(
                [sys.executable, "-B", "-c", f"import sys, {mod}; print('TORCH=' + str('torch' in sys.modules))"],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("TORCH=False", proc.stdout, f"torch eagerly imported by {mod}: {proc.stdout}")

    def test_02_real_cross_contract_paket_a_times_paket_b(self) -> None:
        import torch
        from model.IFNet_AnimeV3 import (
            GATE_V2_INPUT_CHANNELS,
            GATE_V2_REFINE_CHANNELS,
            SCHEMA_VERSION_H2_V2,
            build_ifnet_anime_v3,
        )
        from scripts.anime_v3.clean_mask_v2 import (
            calibrate_clean_mask_v2_ds_only,
            compute_clean_mask_v2_numpy,
            compute_clean_mask_v2_torch,
        )
        from scripts.anime_v3.losses_v3 import (
            compute_anime_v3_losses,
            compute_delta_flow_clean_reg,
            compute_gate_loss,
        )
        from scripts.precheck_v3.metrics_g1_v3 import _extract_anime_line_mask

        torch.manual_seed(3402)
        mdl = build_ifnet_anime_v3(
            enable_gated_residual_flow=True,
            gate_base_ch=8,
            gate_arch_version="v2",
            gate_dropout=0.1,
            device="cpu",
        ).eval()
        self.assertEqual(mdl.schema_version, SCHEMA_VERSION_H2_V2)
        self.assertEqual(GATE_V2_INPUT_CHANNELS, 32)
        self.assertEqual(GATE_V2_REFINE_CHANNELS, 15)
        self.assertTrue(mdl.detach_gate_in_flow)

        # Real Paket A predict_base_crop_no_grad bit-identical to forward_fullframe_crop aux["pred_base"]
        img_a, img_b, img_c = _make_anime_cel_triplet_u8(seed=3402, hw=(128, 128))
        ta = torch.from_numpy(img_a.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        tb = torch.from_numpy(img_b.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        tc = torch.from_numpy(img_c.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        x_full = torch.cat([ta, tc], dim=1)
        ib = torch.tensor([[16, 16, 64, 64]], dtype=torch.int64)
        gt_crop = tb[:, :, 16:80, 16:80]

        with torch.no_grad():
            pred_b_pre = mdl.predict_base_crop_no_grad(x_full, inner_boxes=ib, margin=16, timestep=0.5)
            _, _, _, aux_ff = mdl.forward_fullframe_crop(x_full, inner_boxes=ib, margin=16, timestep=0.5, return_aux=True)
        self.assertTrue(torch.equal(pred_b_pre, aux_ff["pred_base"]))
        self.assertIn("flow_twin", aux_ff)
        self.assertEqual(aux_ff["flow_twin"].dtype, torch.float32)

        # Feed real pred_base into real Paket B clean_mask_v2 (use_dark_ridge=True)
        mv2_th = compute_clean_mask_v2_torch(pred_b_pre, gt_crop, sigma=2.5, tau=0.72, use_dark_ridge=True)
        mv2_np = compute_clean_mask_v2_numpy(pred_b_pre.numpy(), gt_crop.numpy(), sigma=2.5, tau=0.72, use_dark_ridge=True)
        for k in ("damaged_v2", "clean_mask_v2", "clean_line_v2", "gt_line", "ssim_map", "eval_line", "clean_eval_line_v2"):
            self.assertIn(k, mv2_th)
            max_diff = float(np.max(np.abs(mv2_th[k].numpy() - mv2_np[k])))
            self.assertLessEqual(max_diff, 1e-6, f"Parity failure on {k}: {max_diff}")

        # Exact match of eval_line against _extract_anime_line_mask(float01)
        ref_eval = _extract_anime_line_mask(gt_crop[0].permute(1, 2, 0).numpy()).astype(np.float32)
        self.assertGreater(float(ref_eval.sum()), 0.0)
        self.assertTrue(np.array_equal(mv2_np["eval_line"][0, 0], ref_eval))

        # S0 calibration fail-closed check (pass vs fail_on_infeasible=True)
        ref_dmg = mv2_np["damaged_v2"][0].copy()
        calib_samples = [
            {
                "pred_base": pred_b_pre[0].numpy(),
                "gt": gt_crop[0].numpy(),
                "ref_damaged": ref_dmg,
                "Series_Group_ID": "DEMON_SLAYER",
                "clip_id": "CLIP_DS_A",
            }
        ]
        cal_ok = calibrate_clean_mask_v2_ds_only(
            calib_samples,
            sigmas=(2.5,),
            taus=(0.72,),
            min_cln_line_recall=0.50,
            max_dmg_frac=0.95,
            use_dark_ridge=True,
            min_ref_dmg_recall=0.50,
            fail_on_infeasible=True,
        )
        self.assertTrue(cal_ok["selected"]["feasible"])
        with self.assertRaises(ValueError):
            calibrate_clean_mask_v2_ds_only(
                calib_samples,
                sigmas=(2.5,),
                taus=(0.72,),
                min_cln_line_recall=0.999999,
                max_dmg_frac=0.0001,
                use_dark_ridge=True,
                min_ref_dmg_recall=0.999999,
                fail_on_infeasible=True,
            )

        # Real A x B gradient decoupling: teacher_use_twin_flow + detach_gate_in_flow -> 0 grad on gate, >0 on twin
        mdl.train()
        mdl.backbone.eval()
        for p in mdl.backbone.parameters():
            p.requires_grad = False
        mdl.zero_grad(set_to_none=True)
        _, _, _, aux_tr = mdl.forward_fullframe_crop(x_full, inner_boxes=ib, margin=16, timestep=0.5, return_aux=True)
        batch_b = {
            "gt": gt_crop,
            "base_s10": aux_tr["pred_base"].detach(),
            "clean_mask": mv2_th["clean_mask_v2"].detach(),
            "teacher_flow_t0": torch.full((1, 2, 64, 64), 5.0, dtype=torch.float32),
            "teacher_flow_t1": torch.full((1, 2, 64, 64), -5.0, dtype=torch.float32),
            "valid_ba": torch.ones((1, 1, 64, 64), dtype=torch.float32),
            "valid_bc": torch.ones((1, 1, 64, 64), dtype=torch.float32),
            "vis_t0": torch.ones((1, 1, 64, 64), dtype=torch.float32),
            "vis_t1": torch.ones((1, 1, 64, 64), dtype=torch.float32),
        }
        losses_ab = compute_anime_v3_losses(
            aux_tr,
            batch_b,
            dists_fn=None,
            w_dists=0.0,
            w_teacher_flow=0.05,
            teacher_exclude_clean=True,
            teacher_use_twin_flow=True,
        )
        reg_ab = compute_delta_flow_clean_reg(
            aux_tr["delta_flow"],
            mv2_th["clean_mask_v2"],
            mv2_th["clean_line_v2"],
            w_line_mult=2.0,
        )
        (losses_ab["total_loss"] + 0.01 * reg_ab).backward()

        gate_grad_max = max(
            (float(p.grad.abs().max().item()) for p in mdl.damage_gate.parameters() if p.grad is not None),
            default=0.0,
        )
        bb_grad_max = max(
            (float(p.grad.abs().max().item()) for p in mdl.backbone.parameters() if p.grad is not None),
            default=0.0,
        )
        twin_params = list(mdl.res_block2.parameters()) + list(mdl.res_block3.parameters()) + list(mdl.res_block4.parameters())
        twin_grad_max = max(
            (float(p.grad.abs().max().item()) for p in twin_params if p.grad is not None),
            default=0.0,
        )
        self.assertEqual(gate_grad_max, 0.0, "detach_gate_in_flow=True leaked flow/photo gradient to damage_gate")
        self.assertEqual(bb_grad_max, 0.0, "Frozen backbone received gradient")
        self.assertGreater(twin_grad_max, 0.0, "Twin res_block2..4 received zero gradient under teacher_use_twin_flow=True")

        # Real A x B Phase 1 gate loss backward: nonzero on damage_gate, 0 on twin & backbone
        mdl.zero_grad(set_to_none=True)
        _, _, _, aux_p1 = mdl.forward_fullframe_crop(x_full, inner_boxes=ib, margin=16, timestep=0.5, return_aux=True)
        dmg_m = mv2_th["damaged_v2"].detach().float()
        cln_ln_m = mv2_th["clean_line_v2"].detach().float()
        cln_nl_m = ((1.0 - dmg_m) * (1.0 - cln_ln_m)).clamp(0.0, 1.0)
        denoms = {
            "dmg_px": float(dmg_m.sum().item()),
            "cln_nl_px": float(cln_nl_m.sum().item()),
            "cln_ln_px": float(cln_ln_m.sum().item()),
        }
        gl = compute_gate_loss(
            aux_p1["gate_logits_full"],
            aux_p1["gate_prob"],
            dmg_m,
            cln_ln_m,
            w_dmg=2.5,
            w_clean=1.0,
            w_clean_line=1.5,
            w_dice=0.0,
            w_tv=0.02,
            loss_mode="region_balanced",
            w_hinge=1.0,
            hinge_tau=0.08,
            gate_region_denoms=denoms,
            min_region_px=16,
            microbatch_weight=1.0,
        )
        gl["total"].backward()
        g_norm_p1 = max(
            (float(p.grad.abs().max().item()) for p in mdl.damage_gate.parameters() if p.grad is not None),
            default=0.0,
        )
        t_norm_p1 = max(
            (float(p.grad.abs().max().item()) for p in twin_params if p.grad is not None),
            default=0.0,
        )
        self.assertGreater(g_norm_p1, 0.0)
        self.assertEqual(t_norm_p1, 0.0)
        self.assertIn("hinge", gl)

    def test_03_e2e_real_pipeline_phase1_exit_gate_fail_stops_before_twin_opt(self) -> None:
        import torch
        from scripts import train_ifnet_anime_v3 as tr

        with tempfile.TemporaryDirectory(prefix="qa_wf34_p1fail_") as td:
            td_p = Path(td)
            rows = _make_mock_ds_and_jjk_rows(n_ds=16, n_jjk=4)
            splits_dir, shards_dir, ff_dir, ckpt_p = _make_mock_splits_and_shards(td_p, rows, hw=(128, 128))
            out_dir = td_p / "run_p1_fail"

            orig_adamw = torch.optim.AdamW
            adamw_calls: List[int] = []

            def _counting_adamw(*args: Any, **kwargs: Any) -> Any:
                adamw_calls.append(len(adamw_calls) + 1)
                return orig_adamw(*args, **kwargs)

            with mock.patch.object(torch.optim, "AdamW", side_effect=_counting_adamw):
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
                    g2_epochs=3,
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
                    w_gate_hinge=1.0,
                    gate_hinge_tau=0.08,
                    lr_gate_p1=1e-3,
                    wd_gate=1e-3,
                    freeze_gate_phase2=True,
                    teacher_use_twin_flow=True,
                    gate_dropout=0.1,
                    w_delta_clean_reg=0.01,
                    w_delta_line_mult=2.0,
                    lr_backbone=5e-5,
                    # Guaranteed fail-closed Phase 1 Exit Gate
                    phase1_min_auc=0.9999,
                    phase1_min_g_dmg=0.99,
                    phase1_max_g_cln_line=0.001,
                )

            # Only Phase 1 gate_optimizer was created; Phase 2 twin AdamW was NEVER instantiated!
            self.assertEqual(len(adamw_calls), 1, f"Expected only 1 AdamW (gate_optimizer), got {len(adamw_calls)}")
            self.assertTrue(res["auto_stopped"])
            self.assertFalse(res["passed"])
            self.assertEqual(res["step"], 1)
            self.assertIn("Phase 1 Exit Gate failed", str(res.get("auto_stop_reason", "")))
            self.assertFalse(res["holdout_in_sample"])

            hh = res["holdout_eval_history"]
            self.assertEqual(len(hh), 1)
            self.assertTrue(hh[0]["is_phase1_exit_gate"])
            self.assertFalse(hh[0]["phase1_exit_gate_passed"])

            # Verify EMA snap of damage_gate.* happened at step == gw even on fail-stop
            raw_ckpt = torch.load(res["ema_ckpt_path"], map_location="cpu", weights_only=True)
            self.assertEqual(raw_ckpt["schema_version"], "ifnet_anime_v3_h2_v2")
            self.assertEqual(
                _state_dict_sha256(raw_ckpt["state_dict"], prefix="damage_gate."),
                _state_dict_sha256(raw_ckpt["ema_state_dict"], prefix="damage_gate."),
            )

    def test_04_e2e_real_pipeline_pass_exit_gate_frozen_phase2_and_twin_autostop(self) -> None:
        import torch
        from scripts import train_ifnet_anime_v3 as tr

        with tempfile.TemporaryDirectory(prefix="qa_wf34_p2_") as td:
            td_p = Path(td)
            rows = _make_mock_ds_and_jjk_rows(n_ds=16, n_jjk=4)
            splits_dir, shards_dir, ff_dir, ckpt_p = _make_mock_splits_and_shards(td_p, rows, hw=(128, 128))
            out_dir = td_p / "run_p2_pass"

            # Record initial backbone SHA from mock ckpt
            from model.IFNet_AnimeV3 import build_ifnet_anime_v3

            init_mdl = build_ifnet_anime_v3(
                backbone_ckpt_path=ckpt_p,
                enable_gated_residual_flow=True,
                gate_base_ch=8,
                gate_arch_version="v2",
                gate_dropout=0.1,
                device="cpu",
            )
            init_bb_sha = _state_dict_sha256(init_mdl.backbone.state_dict())

            # 16 DS rows -> 80/20 clip-disjoint split -> ~12 train rows -> spe = 3 -> 2 epochs = 6 steps (gw=1 + 5 Phase 2 steps)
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
                g2_epochs=2,
                seed=42,
                num_workers=0,
                save_every_steps=2,
                context_mode="fullframe",
                context_margin=192,
                train_fullframe_dir=ff_dir,
                enforce_exact_counts=False,
                enable_gated_residual_flow=True,
                gate_base_ch=8,
                gate_warmup_steps=1,
                train_series_filter="DEMON_SLAYER",
                gate_arch_version="v2",
                use_dark_ridge_lines=True,
                gate_loss_mode="region_balanced",
                w_gate_hinge=1.0,
                gate_hinge_tau=0.08,
                lr_gate_p1=1e-3,
                wd_gate=1e-3,
                freeze_gate_phase2=True,
                teacher_use_twin_flow=True,
                gate_dropout=0.1,
                w_delta_clean_reg=0.01,
                w_delta_line_mult=2.0,
                lr_backbone=5e-5,
                phase1_min_auc=0.0,
                phase1_min_g_dmg=0.0,
                phase1_max_g_cln_line=1.0,
                phase2_max_clean_line_drift_px=10.0,
            )

            self.assertFalse(res["auto_stopped"])
            self.assertGreater(res["step"], 1)
            self.assertEqual(res["step"], res["total_steps"])

            # Verify h2_metrics.jsonl: Phase 1 has gate_grad>0 & twin_grad==0; Phase 2 has gate_grad==0 & twin_grad>0
            jsonl_p = Path(res["h2_metrics_jsonl"])
            self.assertTrue(jsonl_p.is_file())
            m_rows = [json.loads(ln) for ln in jsonl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            p1_rows = [r for r in m_rows if r["phase"] == 1]
            p2_rows = [r for r in m_rows if r["phase"] == 2]
            self.assertEqual(len(p1_rows), 1)
            self.assertGreaterEqual(len(p2_rows), 2)
            self.assertGreater(p1_rows[0]["grad_norm_gate"], 0.0)
            self.assertEqual(p1_rows[0]["grad_norm_twin"], 0.0)
            for r in p2_rows:
                self.assertEqual(r["grad_norm_gate"], 0.0, f"Frozen Phase 2 gate got nonzero grad at step {r['step']}")
                self.assertGreater(r["grad_norm_twin"], 0.0, f"Phase 2 twin got zero grad at step {r['step']}")

            # Verify Phase 1 Exit Gate passed & Phase 2 holdout follows #792 collision-free schedule
            hh = res["holdout_eval_history"]
            self.assertTrue(hh[0]["is_phase1_exit_gate"])
            self.assertTrue(hh[0]["phase1_exit_gate_passed"])
            p2_hh = [h for h in hh if not h["is_phase1_exit_gate"]]
            self.assertGreaterEqual(len(p2_hh), 1)
            for h_rec in p2_hh:
                self.assertIn("mean_drift_cln_line_px", h_rec)
                self.assertIn("mean_drift_cln_nl_px", h_rec)
                self.assertTrue(np.isfinite(h_rec["mean_drift_cln_line_px"]))

            # Verify frozen damage_gate.* in ema_state_dict == state_dict bit-for-bit, AND backbone untouched!
            ckpt_raw = torch.load(res["ema_ckpt_path"], map_location="cpu", weights_only=True)
            self.assertEqual(ckpt_raw["schema_version"], "ifnet_anime_v3_h2_v2")
            self.assertEqual(
                _state_dict_sha256(ckpt_raw["state_dict"], prefix="damage_gate."),
                _state_dict_sha256(ckpt_raw["ema_state_dict"], prefix="damage_gate."),
            )
            bb_only_sd = {
                k[len("backbone.") :]: v for k, v in ckpt_raw["state_dict"].items() if k.startswith("backbone.")
            }
            self.assertEqual(_state_dict_sha256(bb_only_sd), init_bb_sha)

            # Now verify Phase 2 twin auto-stop triggers after 2 consecutive strikes when threshold == 0.0 px
            out_stop = td_p / "run_p2_autostop"
            res_stop = tr.run_anime_v3_pipeline(
                mode="g2_train_sterile",
                arm="C",
                data_root=td_p,
                splits_dir=splits_dir,
                use_prebuilt_splits=True,
                teacher_shards_dir=None,
                backbone_ckpt=ckpt_p,
                out_dir=out_stop,
                device="cpu",
                dry_run_mock=True,
                crop_size=64,
                effective_batch=4,
                microbatch=2,
                g2_epochs=4,
                seed=42,
                num_workers=0,
                save_every_steps=1,
                context_mode="fullframe",
                context_margin=192,
                train_fullframe_dir=ff_dir,
                enforce_exact_counts=False,
                enable_gated_residual_flow=True,
                gate_base_ch=8,
                gate_warmup_steps=1,
                train_series_filter="DEMON_SLAYER",
                gate_arch_version="v2",
                use_dark_ridge_lines=True,
                gate_loss_mode="region_balanced",
                w_gate_hinge=1.0,
                gate_hinge_tau=0.08,
                lr_gate_p1=1e-3,
                wd_gate=1e-3,
                freeze_gate_phase2=True,
                teacher_use_twin_flow=True,
                gate_dropout=0.1,
                w_delta_clean_reg=0.01,
                w_delta_line_mult=2.0,
                lr_backbone=5e-5,
                phase1_min_auc=0.0,
                phase1_min_g_dmg=0.0,
                phase1_max_g_cln_line=1.0,
                phase2_max_clean_line_drift_px=1e-7,
            )
            self.assertTrue(res_stop["auto_stopped"], "Phase 2 twin auto-stop failed to trigger at threshold=0.0")
            self.assertIn("Phase 2 twin auto-stop", str(res_stop.get("auto_stop_reason", "")))
            self.assertLess(res_stop["step"], res_stop["total_steps"])

    def test_05_real_v2_checkpoint_l2_guards_eval_and_pregate_proof_contract(self) -> None:
        import torch
        from model.IFNet_AnimeV3 import (
            SCHEMA_VERSION_H2_V2,
            build_ifnet_anime_v3,
            load_anime_v3_checkpoint,
            save_anime_v3_checkpoint,
        )
        from scripts.anime_v3.l2_guards import load_anime_v3_interpolator
        from scripts import eval_wf32_sterile as ev
        from scripts import train_ifnet_anime_v3 as tr

        with tempfile.TemporaryDirectory(prefix="qa_wf34_ckpt_") as td:
            td_p = Path(td)
            torch.manual_seed(3405)
            m_v2 = build_ifnet_anime_v3(
                enable_gated_residual_flow=True,
                gate_base_ch=8,
                gate_arch_version="v2",
                gate_dropout=0.1,
                device="cpu",
            ).eval()
            ckpt_p = td_p / "ema_g2_train_sterile_C_v2.pt"
            save_anime_v3_checkpoint(
                m_v2,
                ckpt_p,
                metadata={
                    "wf_version": "wf34",
                    "mode": "g2_train_sterile",
                    "step": 1528,
                    "signature": {"total_steps": 1528},
                },
                ema_state_dict=m_v2.state_dict(),
            )

            # 1) load_anime_v3_checkpoint roundtrip
            loaded, meta = load_anime_v3_checkpoint(ckpt_p, device="cpu", use_ema=True)
            self.assertEqual(loaded.schema_version, SCHEMA_VERSION_H2_V2)
            self.assertEqual(loaded.gate_arch_version, "v2")
            self.assertTrue(loaded.detach_gate_in_flow)
            self.assertAlmostEqual(loaded.gate_dropout, 0.1)
            self.assertEqual(meta["wf_version"], "wf34")

            # 2) Real l2_guards.py compatibility & deterministic 0-GT inference
            _, detailed_fn, dev_str, _, b_meta = load_anime_v3_interpolator(ckpt_p, scale=1.0, device_str="cpu", use_ema=True)
            self.assertEqual(dev_str, "cpu")
            self.assertEqual(b_meta.get("backend"), "anime_v3")
            img_a, _, img_c = _make_anime_cel_triplet_u8(seed=3405, hw=(128, 128))
            out_1 = detailed_fn(img_a, img_c, 0.5)
            out_2 = detailed_fn(img_a, img_c, 0.5)
            self.assertEqual(out_1.pred_u8.shape, (128, 128, 3))
            self.assertEqual(out_1.pred_u8.dtype, np.uint8)
            self.assertTrue(np.array_equal(out_1.pred_u8, out_2.pred_u8))

            # 3) Trainer _is_wf32_checkpoint / _is_h2_checkpoint + evaluator strict_pregate + pregate proof contract
            self.assertTrue(tr._is_wf32_checkpoint(ckpt_p))
            self.assertTrue(tr._is_h2_checkpoint(ckpt_p))

            v_info = ev.validate_eval_checkpoint(ckpt_p, strict_pregate=True)
            self.assertEqual(v_info["mode"], "g2_train_sterile")
            self.assertEqual(v_info["step"], 1528)
            self.assertEqual(v_info["total_steps"], 1528)

            ev_sha = ev.get_evaluator_sha256()
            ckpt_sha = _sha256_file(ckpt_p)
            split_pass = {
                "flow_only_rec_all": 0.025,
                "mask_only_rec_all": 0.020,
                "full_rec_all": 0.045,
                "full_rec_all_ci95_lo": 0.015,
                "flow_only_clean_line_f1": -0.002,
                "flow_only_clean_line_f1_ci95_lo": -0.010,
                "flow_only_clean_line_f1_ci95_hi": 0.002,
                "all_delta_line_f1": -0.003,
                "all_delta_line_f1_ci95_lo": -0.008,
                "all_delta_line_f1_ci95_hi": 0.001,
                "full_dclean": 0.0002,
                "flow_only_dclean": 0.0001,
                "dclean_outside": 0.0001,
                "delta_psnr_db": 0.05,
                "net_flow_miss_recovery": 0.03,
            }
            eval_payload = {
                "schema_version": ev.EVALUATOR_SCHEMA_VERSION,
                "evaluator_sha256": ev_sha,
                "model_name": "wf34_h2_v2",
                "ema_ckpt_path": str(ckpt_p.resolve()),
                "ema_ckpt_sha256": ckpt_sha,
                "dry_run_mock": False,
                "dev_unseen_frames_decoded": 0,
                "dev_unseen_evaluated": False,
                "max_sanity_diff": 0.0,
                "eval_series_filter": "",
                "ctrl_seen_eval_count": 14,
                "jjk_rand64_eval_count": 32,
                "cudnn_deterministic": True,
                "allow_tf32": False,
                "train_rand64": dict(split_pass),
                "ctrl_seen_14": dict(split_pass),
            }
            ev_json = td_p / "sterile_eval_v2.json"
            ev_json.write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")
            proof_json = td_p / "pregate_proof_v2.json"

            proof = tr.build_wf32_pregate_proof(ev_json, ckpt_p, proof_json)
            self.assertEqual(proof["schema_version"], "wf33_pregate_proof_v1")
            self.assertEqual(proof["evaluator_sha256"], ev_sha)
            verified = tr.verify_wf32_pregate_proof(proof_json, ckpt_p)
            self.assertTrue(verified["passed"])

            # Fail-closed: reject downgrade of H2 v2 checkpoint to wf32_pregate_proof_v1
            downgraded = dict(proof, schema_version="wf32_pregate_proof_v1")
            dg_p = td_p / "downgraded_proof.json"
            dg_p.write_text(json.dumps(downgraded), encoding="utf-8")
            with self.assertRaises(ValueError):
                tr.verify_wf32_pregate_proof(dg_p, ckpt_p)

    def test_06_real_g0_probe_v2_resume_v2_and_hygiene_791_793(self) -> None:
        import torch
        from scripts import train_ifnet_anime_v3 as tr

        with tempfile.TemporaryDirectory(prefix="qa_wf34_g0res_") as td:
            td_p = Path(td)
            rows = _make_mock_ds_and_jjk_rows(n_ds=12, n_jjk=4)
            splits_dir, shards_dir, ff_dir, ckpt_p = _make_mock_splits_and_shards(td_p, rows, hw=(128, 128))

            # 1) Real G0 probe v2 (A + B + C, zero mocks)
            g0_res = tr.run_anime_v3_pipeline(
                mode="g0_probe",
                arm="C",
                data_root=td_p,
                splits_dir=splits_dir,
                use_prebuilt_splits=True,
                teacher_shards_dir=None,
                backbone_ckpt=ckpt_p,
                out_dir=td_p / "g0_v2",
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
                w_gate_hinge=1.0,
                gate_hinge_tau=0.08,
                lr_gate_p1=1e-3,
                wd_gate=1e-3,
                freeze_gate_phase2=True,
                teacher_use_twin_flow=True,
                gate_dropout=0.1,
                w_delta_clean_reg=0.01,
                w_delta_line_mult=2.0,
                lr_backbone=5e-5,
            )
            self.assertTrue(g0_res["passed"], f"G0 probe v2 failed: {g0_res}")
            self.assertLessEqual(float(g0_res["step0_fp32_max_abs_diff"]), 1e-5)
            self.assertLessEqual(float(g0_res["step0_delta_flow_max_abs"]), 1e-4)
            self.assertTrue(g0_res["backbone_sha_unchanged"])
            self.assertGreater(float(g0_res["phase1_gate_grad_norm"]), 0.0)
            self.assertEqual(float(g0_res["phase2_gate_grad_norm"]), 0.0)
            self.assertGreater(float(g0_res["twin_grad_norm"]), 0.0)

            # 2) Real resume across lazy-optimizer Phase 1 -> Phase 2 boundary + #793 holdout_in_sample=True on G2
            res_dir = td_p / "resume_v2"
            common_kw: Dict[str, Any] = {
                "mode": "g2_train_sterile",
                "arm": "C",
                "data_root": td_p,
                "splits_dir": splits_dir,
                "use_prebuilt_splits": True,
                "teacher_shards_dir": None,
                "backbone_ckpt": ckpt_p,
                "out_dir": res_dir,
                "device": "cpu",
                "dry_run_mock": True,
                "crop_size": 64,
                "effective_batch": 4,
                "microbatch": 2,
                "g2_epochs": 1,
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
                "train_series_filter": "",  # G2 full-train -> holdout_in_sample=True
                "gate_arch_version": "v2",
                "use_dark_ridge_lines": True,
                "gate_loss_mode": "region_balanced",
                "w_gate_hinge": 1.0,
                "gate_hinge_tau": 0.08,
                "lr_gate_p1": 1e-3,
                "wd_gate": 1e-3,
                "freeze_gate_phase2": True,
                "teacher_use_twin_flow": True,
                "gate_dropout": 0.1,
                "w_delta_clean_reg": 0.01,
                "w_delta_line_mult": 2.0,
                "lr_backbone": 5e-5,
                "phase1_min_auc": 0.0,
                "phase1_min_g_dmg": 0.0,
                "phase1_max_g_cln_line": 1.0,
                "phase2_max_clean_line_drift_px": 10.0,
            }
            part1 = tr.run_anime_v3_pipeline(max_steps_override=1, resume=False, **common_kw)
            self.assertEqual(part1["step"], 1)
            self.assertTrue(part1["holdout_in_sample"])
            st1 = torch.load(res_dir / "last_state.pt", map_location="cpu", weights_only=True)
            self.assertEqual(st1["optimizer_state_dict"], {})

            # Resume into Phase 2 (steps 2..4) succeeds cleanly
            part2 = tr.run_anime_v3_pipeline(max_steps_override=3, resume=True, **common_kw)
            self.assertEqual(part2["step"], 3)
            self.assertTrue(part2["holdout_in_sample"])
            self.assertEqual(
                _state_dict_sha256(st1["ema_state_dict"], prefix="damage_gate."),
                _state_dict_sha256(
                    torch.load(res_dir / "last_state.pt", map_location="cpu", weights_only=True)["ema_state_dict"],
                    prefix="damage_gate.",
                ),
            )

            # Fail-closed resume mismatch if WF #34 config changes
            bad_kw = dict(common_kw, freeze_gate_phase2=False)
            with self.assertRaises(ValueError):
                tr.run_anime_v3_pipeline(max_steps_override=4, resume=True, **bad_kw)

            # Veren M3: G2 non-mock with 0 DEMON_SLAYER rows must fail-closed ValueError
            jjk_only_rows = [r for r in rows if r["Series_Group_ID"] == "JUJUTSU_KAISEN"]
            jjk_splits, jjk_shards, jjk_ff, _ = _make_mock_splits_and_shards(td_p / "jjk_only", jjk_only_rows, hw=(128, 128))
            with self.assertRaises(ValueError):
                tr._run_training_loop(
                    mode="g2_train_sterile",
                    arm="C",
                    train_rows=jjk_only_rows,
                    data_root=td_p / "jjk_only",
                    patch_root=td_p / "jjk_only",
                    out_dir=td_p / "jjk_only_out",
                    teacher_manifest=json.loads((jjk_shards / "teacher_shards_manifest.json").read_text(encoding="utf-8")),
                    teacher_shards_root=jjk_shards,
                    backbone_ckpt=ckpt_p,
                    device="cpu",
                    dry_run_mock=False,
                    crop_size=64,
                    effective_batch=4,
                    microbatch=2,
                    total_steps=2,
                    augment=False,
                    seed=42,
                    num_workers=0,
                    prefetch_factor=2,
                    pin_memory=False,
                    resume=False,
                    save_every_steps=1,
                    context_mode="fullframe",
                    context_margin=16,
                    train_fullframe_dir=jjk_ff,
                    enforce_exact_counts=False,
                    enable_gated_residual_flow=True,
                    gate_base_ch=8,
                    gate_warmup_steps=1,
                    train_series_filter="",
                    gate_arch_version="v2",
                    freeze_gate_phase2=True,
                )

    def test_07_rev2_real_integration_796_797_798_m1_m3(self) -> None:
        """Real A+B+C Rev 2 verification for #796, #797, #798, Veren M1, and Veren M3 (zero model/loss mocks)."""
        import math
        import time
        import torch
        from model.IFNet_AnimeV3 import IFNetAnimeV3
        import scripts.train_ifnet_anime_v3 as tr

        # --- (1) #797: Vectorized NumPy tie-aware compute_binary_roc_auc vs independent O(P*N) Mann-Whitney U ---
        def _pairwise_exact_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
            yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
            ys = np.asarray(y_score, dtype=np.float64).reshape(-1)
            valid = np.isfinite(yt) & np.isfinite(ys)
            yt = yt[valid]
            ys = ys[valid]
            pos = ys[yt > 0.5]
            neg = ys[yt <= 0.5]
            if pos.size == 0 or neg.size == 0:
                return float("nan")
            diff = pos[:, None] - neg[None, :]
            wins = float(np.sum(diff > 0.0)) + 0.5 * float(np.sum(diff == 0.0))
            return float(wins / float(pos.size * neg.size))

        rng = np.random.default_rng(3402)
        tie_cases = [
            (np.array([0, 0, 1, 1]), np.array([0.4, 0.4, 0.4, 0.4])),
            (np.array([0, 1, 0, 1, 1, 0, 1]), np.array([0.1, 0.2, 0.2, 0.2, 0.5, 0.5, 0.9])),
            (np.array([1, 1, 0, 0, 1]), np.array([0.1, np.nan, 0.9, np.inf, 0.5])),
        ]
        for _ in range(4):
            yt_c = rng.integers(0, 2, size=120)
            ys_c = rng.integers(0, 6, size=120).astype(np.float64) / 5.0
            tie_cases.append((yt_c, ys_c))
        for yt_c, ys_c in tie_cases:
            got_auc = tr.compute_binary_roc_auc(yt_c, ys_c)
            exp_auc = _pairwise_exact_auc(yt_c, ys_c)
            self.assertAlmostEqual(got_auc, exp_auc, places=12)
        self.assertTrue(math.isnan(tr.compute_binary_roc_auc(np.ones(8), np.linspace(0, 1, 8))))

        yt_big = rng.integers(0, 2, size=200_000)
        ys_big = (yt_big * 0.25 + rng.normal(0.0, 0.2, size=200_000)).round(2)
        t0 = time.perf_counter()
        auc_big = tr.compute_binary_roc_auc(yt_big, ys_big)
        dt_big = time.perf_counter() - t0
        self.assertTrue(math.isfinite(auc_big) and auc_big > 0.75)
        self.assertLess(dt_big, 1.5, f"Vectorized compute_binary_roc_auc too slow on 200k elements: {dt_big:.3f}s")

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            rows = _make_mock_ds_and_jjk_rows(n_ds=12, n_jjk=4)
            splits_dir, _, ff_dir, ckpt_p = _make_mock_splits_and_shards(td_p, rows, hw=(128, 128))

            # --- (2) #798: Real g0_probe v2 gt_none_gate_max_abs_diff == 0.0 + cudnn.deterministic restore ---
            prev_det = torch.backends.cudnn.deterministic
            try:
                torch.backends.cudnn.deterministic = False
                g0_v2 = tr.run_anime_v3_pipeline(
                    mode="g0_probe",
                    arm="C",
                    data_root=td_p,
                    splits_dir=splits_dir,
                    use_prebuilt_splits=True,
                    teacher_shards_dir=None,
                    backbone_ckpt=ckpt_p,
                    out_dir=td_p / "g0_rev2",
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
                    freeze_gate_phase2=True,
                    teacher_use_twin_flow=True,
                    lr_backbone=5e-5,
                )
                self.assertTrue(g0_v2["passed"], f"G0 probe v2 Rev 2 failed: {g0_v2}")
                self.assertIn("gt_none_gate_max_abs_diff", g0_v2)
                self.assertEqual(float(g0_v2["gt_none_gate_max_abs_diff"]), 0.0)
                self.assertEqual(float(g0_v2["gt_none_max_abs_diff"]), 0.0)
                self.assertTrue(g0_v2["gt_none_bit_identical"])
                self.assertFalse(torch.backends.cudnn.deterministic)
            finally:
                torch.backends.cudnn.deterministic = prev_det

            base_kw: Dict[str, Any] = {
                "mode": "g2_train_sterile",
                "arm": "C",
                "data_root": td_p,
                "splits_dir": splits_dir,
                "use_prebuilt_splits": True,
                "teacher_shards_dir": None,
                "backbone_ckpt": ckpt_p,
                "device": "cpu",
                "dry_run_mock": True,
                "crop_size": 64,
                "effective_batch": 4,
                "microbatch": 2,
                "g2_epochs": 2,
                "seed": 42,
                "num_workers": 0,
                "save_every_steps": 99,  # force auto-stop persistence path, not periodic save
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
                "freeze_gate_phase2": True,
                "teacher_use_twin_flow": True,
                "deterministic_base_label": True,
                "lr_backbone": 5e-5,
            }

            # --- (3) Veren M3 + #796(a): Real Phase 1 Exit Gate fail + cudnn.deterministic inside _eval_h2_holdout ---
            p1_fail_dir = td_p / "p1_fail_real"
            eval_det_observed: List[bool] = []
            orig_ffc = IFNetAnimeV3.forward_fullframe_crop

            def _spy_ffc(self_m, *args, **kwargs):
                if not self_m.training:
                    eval_det_observed.append(bool(torch.backends.cudnn.deterministic))
                return orig_ffc(self_m, *args, **kwargs)

            prev_det_m3 = torch.backends.cudnn.deterministic
            try:
                torch.backends.cudnn.deterministic = False
                with mock.patch.object(IFNetAnimeV3, "forward_fullframe_crop", _spy_ffc):
                    res_p1_fail = tr.run_anime_v3_pipeline(
                        out_dir=p1_fail_dir,
                        max_steps_override=4,
                        resume=False,
                        phase1_min_auc=0.9999,
                        **base_kw,
                    )
                self.assertFalse(torch.backends.cudnn.deterministic)
            finally:
                torch.backends.cudnn.deterministic = prev_det_m3

            self.assertGreater(len(eval_det_observed), 0)
            self.assertTrue(all(eval_det_observed), f"Veren M3 violated in _eval_h2_holdout: {eval_det_observed}")
            self.assertTrue(res_p1_fail["auto_stopped"])
            self.assertEqual(res_p1_fail["step"], 1)
            st_p1 = torch.load(p1_fail_dir / "last_state.pt", map_location="cpu", weights_only=True)
            self.assertTrue(bool(st_p1.get("h2_auto_stopped", False)))
            self.assertIs(st_p1.get("phase1_exit_gate_passed"), False)
            self.assertEqual(st_p1["optimizer_state_dict"], {})

            # #796(a): --resume MUST fail-closed BEFORE twin AdamW creation
            adamw_groups_seen: List[List[str]] = []
            orig_adamw = torch.optim.AdamW

            def _spy_adamw(params, *args, **kwargs):
                adamw_groups_seen.append([str(g.get("h2_group", "")) for g in params if isinstance(g, dict)])
                return orig_adamw(params, *args, **kwargs)

            with mock.patch.object(torch.optim, "AdamW", side_effect=_spy_adamw):
                with self.assertRaises(ValueError) as ctx_796a:
                    tr.run_anime_v3_pipeline(
                        out_dir=p1_fail_dir,
                        max_steps_override=4,
                        resume=True,
                        phase1_min_auc=0.9999,
                        **base_kw,
                    )
            self.assertIn("#796", str(ctx_796a.exception))
            self.assertEqual(
                len(adamw_groups_seen),
                1,
                f"#796 violated: twin AdamW must NOT be instantiated before fail-closed guard ({adamw_groups_seen})",
            )

            # #796(b): Even if last_state.pt is tampered/legacy (h2_auto_stopped=False, phase1_exit_gate_passed=None),
            # resuming at step >= gate_warmup_steps MUST fail-closed!
            tampered_st = dict(st_p1)
            tampered_st["h2_auto_stopped"] = False
            tampered_st["phase1_exit_gate_passed"] = None
            tampered_st["h2_holdout_history"] = []
            torch.save(tampered_st, p1_fail_dir / "last_state.pt")
            with self.assertRaises(ValueError) as ctx_796b:
                tr.run_anime_v3_pipeline(
                    out_dir=p1_fail_dir,
                    max_steps_override=4,
                    resume=True,
                    phase1_min_auc=0.9999,
                    **base_kw,
                )
            self.assertIn("#796", str(ctx_796b.exception))

            # --- (4) #796(c): Real Phase 2 drift auto-stop -> last_state.pt saved -> --resume fail-closed ---
            p2_drift_dir = td_p / "p2_drift_real"
            p2_kw = dict(base_kw)
            p2_kw["g2_epochs"] = 3
            res_p2_drift = tr.run_anime_v3_pipeline(
                out_dir=p2_drift_dir,
                max_steps_override=9,
                resume=False,
                phase1_min_auc=0.0,
                phase1_min_g_dmg=0.0,
                phase1_max_g_cln_line=1.0,
                phase2_max_clean_line_drift_px=1e-9,
                **p2_kw,
            )
            self.assertTrue(res_p2_drift["auto_stopped"])
            self.assertTrue((p2_drift_dir / "last_state.pt").is_file())
            st_p2 = torch.load(p2_drift_dir / "last_state.pt", map_location="cpu", weights_only=True)
            self.assertTrue(bool(st_p2.get("h2_auto_stopped", False)))
            with self.assertRaises(ValueError) as ctx_796c:
                tr.run_anime_v3_pipeline(
                    out_dir=p2_drift_dir,
                    max_steps_override=9,
                    resume=True,
                    phase1_min_auc=0.0,
                    phase1_min_g_dmg=0.0,
                    phase1_max_g_cln_line=1.0,
                    phase2_max_clean_line_drift_px=1e-9,
                    **p2_kw,
                )
            self.assertIn("#796", str(ctx_796c.exception))

            # --- (5) Veren M1: Real IFNetAnimeV3 10 consecutive AMP skips -> auto-stop + last_state.pt -> #796 reject ---
            class _SkipScaler:
                def __init__(self) -> None:
                    self._scale = 65536.0

                def get_scale(self) -> float:
                    return self._scale

                def scale(self, loss):
                    return loss

                def unscale_(self, opt) -> None:
                    return None

                def step(self, opt) -> None:
                    return None

                def update(self) -> None:
                    self._scale *= 0.5

                def state_dict(self) -> Dict[str, Any]:
                    return {"scale": self._scale}

                def load_state_dict(self, sd: Mapping[str, Any]) -> None:
                    self._scale = float(sd.get("scale", 65536.0))

            m1_dir = td_p / "m1_amp_skip_real"
            orig_tensor_to = torch.Tensor.to
            orig_module_to = torch.nn.Module.to

            def _cpu_tensor_to(self_t, *args, **kwargs):
                if args and isinstance(args[0], (str, torch.device)) and str(args[0]).startswith("cuda"):
                    args = ("cpu",) + args[1:]
                if isinstance(kwargs.get("device"), (str, torch.device)) and str(kwargs["device"]).startswith("cuda"):
                    kwargs = dict(kwargs)
                    kwargs["device"] = "cpu"
                return orig_tensor_to(self_t, *args, **kwargs)

            def _cpu_module_to(self_m, *args, **kwargs):
                if args and isinstance(args[0], (str, torch.device)) and str(args[0]).startswith("cuda"):
                    args = ("cpu",) + args[1:]
                if isinstance(kwargs.get("device"), (str, torch.device)) and str(kwargs["device"]).startswith("cuda"):
                    kwargs = dict(kwargs)
                    kwargs["device"] = "cpu"
                return orig_module_to(self_m, *args, **kwargs)

            m1_loop_kw: Dict[str, Any] = {
                "mode": "g2_train_sterile",
                "arm": "C",
                "train_rows": [r for r in rows if r["Series_Group_ID"] == "DEMON_SLAYER"],
                "data_root": td_p,
                "patch_root": td_p,
                "teacher_manifest": None,
                "teacher_shards_root": None,
                "backbone_ckpt": ckpt_p,
                "expected_flownet_sha256": _sha256_file(ckpt_p),
                "device": "cuda",
                "dry_run_mock": False,
                "crop_size": 64,
                "effective_batch": 4,
                "microbatch": 4,
                "total_steps": 20,
                "augment": False,
                "seed": 42,
                "num_workers": 0,
                "prefetch_factor": 2,
                "pin_memory": False,
                "save_every_steps": 99,
                "context_mode": "patch",
                "context_margin": 0,
                "train_fullframe_dir": None,
                "enforce_exact_counts": False,
                "enable_gated_residual_flow": True,
                "gate_base_ch": 8,
                "gate_warmup_steps": 2,
                "train_series_filter": "DEMON_SLAYER",
                "gate_arch_version": "v2",
                "use_dark_ridge_lines": True,
                "gate_loss_mode": "region_balanced",
                "freeze_gate_phase2": True,
                "teacher_use_twin_flow": True,
                "deterministic_base_label": True,
                "lr_backbone": 5e-5,
            }

            orig_btd = tr._build_torch_dataset
            with (
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(torch.cuda, "current_device", return_value=0),
                mock.patch.object(torch.cuda, "synchronize", return_value=None),
                mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
                mock.patch.object(torch.cuda, "get_rng_state", return_value=torch.zeros(1, dtype=torch.uint8)),
                mock.patch.object(torch.amp, "GradScaler", return_value=_SkipScaler()),
                mock.patch.object(
                    torch.amp,
                    "autocast",
                    return_value=mock.MagicMock(__enter__=lambda s: None, __exit__=lambda s, *a: False),
                ),
                mock.patch.object(torch.Tensor, "to", _cpu_tensor_to),
                mock.patch.object(torch.nn.Module, "to", _cpu_module_to),
                mock.patch.object(tr, "build_dists_loss_fn", return_value=lambda a, b: (a - b).abs().mean()),
                mock.patch.object(
                    tr,
                    "_build_torch_dataset",
                    side_effect=lambda *a, **kw: orig_btd(*a, **{**kw, "dry_run_mock": True}),
                ),
            ):
                res_m1 = tr._run_training_loop(
                    out_dir=m1_dir,
                    resume=False,
                    **m1_loop_kw,
                )
            self.assertTrue(res_m1["auto_stopped"])
            self.assertEqual(res_m1["step"], 0)
            self.assertIn("consecutive_amp_skips=10", str(res_m1["auto_stop_reason"]))
            self.assertTrue((m1_dir / "last_state.pt").is_file())
            st_m1 = torch.load(m1_dir / "last_state.pt", map_location="cpu", weights_only=True)
            self.assertTrue(bool(st_m1.get("h2_auto_stopped", False)))

            # Verify --resume on the M1-stopped last_state.pt ALSO fails closed via #796
            with (
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(torch.cuda, "current_device", return_value=0),
                mock.patch.object(torch.cuda, "synchronize", return_value=None),
                mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
                mock.patch.object(torch.cuda, "get_rng_state", return_value=torch.zeros(1, dtype=torch.uint8)),
                mock.patch.object(torch.amp, "GradScaler", return_value=_SkipScaler()),
                mock.patch.object(
                    torch.amp,
                    "autocast",
                    return_value=mock.MagicMock(__enter__=lambda s: None, __exit__=lambda s, *a: False),
                ),
                mock.patch.object(torch.Tensor, "to", _cpu_tensor_to),
                mock.patch.object(torch.nn.Module, "to", _cpu_module_to),
                mock.patch.object(tr, "build_dists_loss_fn", return_value=lambda a, b: (a - b).abs().mean()),
                mock.patch.object(
                    tr,
                    "_build_torch_dataset",
                    side_effect=lambda *a, **kw: orig_btd(*a, **{**kw, "dry_run_mock": True}),
                ),
            ):
                with self.assertRaises(ValueError) as ctx_m1_resume:
                    tr._run_training_loop(
                        out_dir=m1_dir,
                        resume=True,
                        **m1_loop_kw,
                    )
            self.assertIn("#796", str(ctx_m1_resume.exception))

    def test_08_rev3_real_integration_gate_weights_and_802_pregate(self) -> None:
        """Real A+B+C Rev 3 integration: --w-gate-dmg/clean/clean-line dispatch & resume + #802 pregate fail-closed."""
        import torch
        import scripts.anime_v3.losses_v3 as lv3
        import scripts.train_ifnet_anime_v3 as tr

        # (1) Fail-closed validation for invalid/zero-sum gate weights
        with self.assertRaises(ValueError):
            tr.validate_h2_config(
                enable_gated_residual_flow=True,
                gate_loss_mode="region_balanced",
                w_gate_dmg=-0.1,
            )
        with self.assertRaises(ValueError):
            tr.validate_h2_config(
                enable_gated_residual_flow=True,
                gate_loss_mode="region_balanced",
                w_gate_clean=float("nan"),
            )
        with self.assertRaises(ValueError):
            tr.validate_h2_config(
                enable_gated_residual_flow=True,
                gate_loss_mode="region_balanced",
                w_gate_dmg=0.0,
                w_gate_clean=0.0,
                w_gate_clean_line=0.0,
            )

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            rows = _make_mock_ds_and_jjk_rows(n_ds=12, n_jjk=4)
            splits_dir, _, ff_dir, ckpt_p = _make_mock_splits_and_shards(td_p, rows, hw=(128, 128))

            # (2) Real A+B+C run with preregistered Rev 3 weights (2.0 / 1.25 / 2.5) + hinge 1.0 / tau 0.08
            observed_weights: List[tuple[float, float, float, float, float]] = []
            orig_cgl = lv3.compute_gate_loss

            def _spy_cgl(*args, **kwargs):
                observed_weights.append(
                    (
                        float(kwargs.get("w_dmg", -1.0)),
                        float(kwargs.get("w_clean", -1.0)),
                        float(kwargs.get("w_clean_line", -1.0)),
                        float(kwargs.get("w_hinge", -1.0)),
                        float(kwargs.get("hinge_tau", -1.0)),
                    )
                )
                return orig_cgl(*args, **kwargs)

            run_ok_dir = td_p / "rev3_weights_ok"
            common_kw: Dict[str, Any] = {
                "mode": "g2_train_sterile",
                "arm": "C",
                "data_root": td_p,
                "splits_dir": splits_dir,
                "use_prebuilt_splits": True,
                "teacher_shards_dir": None,
                "backbone_ckpt": ckpt_p,
                "device": "cpu",
                "dry_run_mock": True,
                "crop_size": 64,
                "effective_batch": 4,
                "microbatch": 2,
                "g2_epochs": 1,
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
                "lr_backbone": 5e-5,
                "phase1_min_auc": 0.0,
                "phase1_min_g_dmg": 0.0,
                "phase1_max_g_cln_line": 1.0,
                "phase2_max_clean_line_drift_px": 10.0,
            }
            with mock.patch.object(lv3, "compute_gate_loss", side_effect=_spy_cgl):
                res_ok = tr.run_anime_v3_pipeline(
                    out_dir=run_ok_dir,
                    max_steps_override=1,
                    resume=False,
                    **common_kw,
                )

            self.assertGreater(len(observed_weights), 0)
            for wd, wc, wcl, wh, ht in observed_weights:
                self.assertEqual((wd, wc, wcl, wh, ht), (2.0, 1.25, 2.5, 1.0, 0.08))
            self.assertFalse(res_ok["auto_stopped"])
            self.assertTrue(res_ok["passed"])

            ema_ok = torch.load(res_ok["ema_ckpt_path"], map_location="cpu", weights_only=True)
            meta_ok = ema_ok["metadata"]
            self.assertIs(meta_ok["auto_stopped"], False)
            self.assertIs(meta_ok["phase1_exit_gate_passed"], True)
            self.assertEqual(meta_ok["recipe_config"]["w_gate_dmg"], 2.0)
            self.assertEqual(meta_ok["recipe_config"]["w_gate_clean"], 1.25)
            self.assertEqual(meta_ok["recipe_config"]["w_gate_clean_line"], 2.5)
            self.assertEqual(meta_ok["signature"]["w_gate_dmg"], 2.0)
            self.assertEqual(meta_ok["signature"]["w_gate_clean"], 1.25)
            self.assertEqual(meta_ok["signature"]["w_gate_clean_line"], 2.5)

            # Fail-closed --resume if any gate weight changes
            bad_resume_kw = dict(common_kw, w_gate_clean_line=2.0)
            with self.assertRaises(ValueError):
                tr.run_anime_v3_pipeline(
                    out_dir=run_ok_dir,
                    max_steps_override=2,
                    resume=True,
                    **bad_resume_kw,
                )

            # (3) #802: Real Phase 1 Exit Gate fail writes auto_stopped=True, phase1_exit_gate_passed=False
            # and _verify_ema_ckpt_for_pregate / build_wf32_pregate_proof reject even when step==1528
            run_stop_dir = td_p / "rev3_802_stop"
            stop_kw = dict(common_kw, phase1_min_auc=0.9999)
            res_stop = tr.run_anime_v3_pipeline(
                out_dir=run_stop_dir,
                max_steps_override=2,
                resume=False,
                **stop_kw,
            )
            self.assertTrue(res_stop["auto_stopped"])
            self.assertFalse(res_stop["passed"])
            ema_stop = torch.load(res_stop["ema_ckpt_path"], map_location="cpu", weights_only=True)
            self.assertIs(ema_stop["metadata"]["auto_stopped"], True)
            self.assertIs(ema_stop["metadata"]["phase1_exit_gate_passed"], False)

            # Patch step & total_steps to 1528 to simulate strike on final step (#802 scenario)
            ckpt_auto = td_p / "ema_auto_1528.pt"
            ema_auto_1528 = dict(ema_stop)
            ema_auto_1528["metadata"] = dict(ema_stop["metadata"])
            ema_auto_1528["metadata"]["step"] = tr.WF32_PREGATE_REQUIRED_STEP
            ema_auto_1528["metadata"]["signature"] = dict(ema_stop["metadata"]["signature"])
            ema_auto_1528["metadata"]["signature"]["total_steps"] = tr.WF32_PREGATE_REQUIRED_STEP
            torch.save(ema_auto_1528, ckpt_auto)
            with self.assertRaises(ValueError) as ctx_802a:
                tr._verify_ema_ckpt_for_pregate(ckpt_auto)
            self.assertTrue(
                ("#802" in str(ctx_802a.exception)) or ("#807" in str(ctx_802a.exception)),
                str(ctx_802a.exception),
            )

            # Even if auto_stopped=False, phase1_exit_gate_passed=False MUST be rejected (#802/#807)
            ckpt_p1f = td_p / "ema_p1fail_1528.pt"
            ema_p1f = dict(ema_auto_1528)
            ema_p1f["metadata"] = dict(ema_auto_1528["metadata"], auto_stopped=False, phase1_exit_gate_passed=False)
            torch.save(ema_p1f, ckpt_p1f)
            with self.assertRaises(ValueError) as ctx_802b:
                tr._verify_ema_ckpt_for_pregate(ckpt_p1f)
            self.assertTrue(
                ("#802" in str(ctx_802b.exception)) or ("#807" in str(ctx_802b.exception)),
                str(ctx_802b.exception),
            )

            # Backward-compatible legacy WF #32/33 checkpoint without auto_stopped/phase1_exit_gate_passed keys passes
            ckpt_legacy = td_p / "ema_legacy_1528.pt"
            ema_leg = dict(ema_auto_1528)
            leg_meta = dict(ema_auto_1528["metadata"])
            leg_meta["wf_version"] = "wf33"
            leg_meta["signature"] = dict(leg_meta["signature"], freeze_gate_phase2=False)
            leg_meta["recipe_config"] = dict(leg_meta["recipe_config"], freeze_gate_phase2=False)
            leg_meta.pop("auto_stopped", None)
            leg_meta.pop("phase1_exit_gate_passed", None)
            ema_leg["metadata"] = leg_meta
            torch.save(ema_leg, ckpt_legacy)
            _, got_step = tr._verify_ema_ckpt_for_pregate(ckpt_legacy)
            self.assertEqual(got_step, tr.WF32_PREGATE_REQUIRED_STEP)


if __name__ == "__main__":
    unittest.main()
