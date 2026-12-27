"""WF #33 Independent QA & Cross-Package Integration Suite (`#458`, Venn).

CPU-only (`CUDA_VISIBLE_DEVICES=-1`), `0` GPU, `0` `dev_unseen` frame decode.
Verifies A+B+C+D cross-integration, adversarial bug traps, C<->D `#781`/`#784` contract,
frozen invariants, `l2_guards.py` H2 compatibility, and legacy WF #30-32 backward-compatibility.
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
    "model/warplayer.py": "27a7155b686c",
    "scripts/anime_v3/splits_and_teacher.py": "316294845b4307b1725c14e24c329ae28f9ed094118184cbbf63c63a35fd5ba4",
    "scripts/anime_v3/train_fullframe.py": "24858e77eeb6",
    "scripts/diagnose_m4_train.py": "794bdd89799f",
}

WF33_PROD_FILES: List[str] = [
    "model/IFNet_AnimeV3.py",
    "scripts/anime_v3/clean_mask_v2.py",
    "scripts/anime_v3/losses_v3.py",
    "scripts/train_ifnet_anime_v3.py",
    "scripts/eval_wf32_sterile.py",
]

ZERO_LPIPS_TRAIN_MODULES: List[str] = [
    "model/IFNet_AnimeV3.py",
    "scripts/anime_v3/clean_mask_v2.py",
    "scripts/anime_v3/losses_v3.py",
]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().lower()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _state_dict_sha256(sd: Mapping[str, Any]) -> str:
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        h.update(k.encode("utf-8"))
        arr = sd[k].detach().cpu().contiguous().numpy()
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest().lower()


def _make_mock_train_fullframe_dir(
    root_dir: Path,
    rows: List[Dict[str, Any]],
    *,
    hw: tuple[int, int] = (128, 128),
) -> Path:
    """Create a valid minimal `train_fullframe_manifest.json` + lossless PNGs on CPU (0 real media)."""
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
            "x0": int(r.get("x0", 0)),
            "y0": int(r.get("y0", 0)),
            "crop_size": int(r.get("crop_size", 64)),
            "hw": [h, w],
            "original_path": str(r.get("original_path", f"clips/{cid}.mp4")),
        }
        rng = np.random.default_rng(1000 + i)
        for lt in ("A", "B", "C"):
            img = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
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
        "hw": [h, w],
        "triplets": triplets,
    }
    (root_dir / "train_fullframe_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return root_dir


class TestQAWF33Core(unittest.TestCase):
    """Independent cross-package QA suite for WF #33 (`#458`)."""

    def test_01_frozen_files_static_invariants_zero_lpips_zero_assert_lazy_torch(self) -> None:
        # 1) Frozen files SHA-256 unchanged
        for rel, exp_prefix in FROZEN_FILES_EXPECTED_SHA256.items():
            p = REPO_ROOT / rel
            self.assertTrue(p.is_file(), f"Berkas beku hilang: {rel}")
            got = _sha256_file(p)
            self.assertTrue(
                got.startswith(exp_prefix),
                f"SHA-256 berkas beku berubah pada {rel}: got={got} expected_prefix={exp_prefix}",
            )

        # 2) 0 AST assert across all 5 WF #33 production modules
        for rel in WF33_PROD_FILES:
            p = REPO_ROOT / rel
            self.assertTrue(p.is_file(), f"Berkas produksi hilang: {rel}")
            tree = ast.parse(p.read_text(encoding="utf-8"))
            asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            self.assertEqual(asserts, [], f"Ditemukan AST assert di {rel} baris {asserts}")

        # 3) 0 LPIPS imports or function calls in training production modules (docstrings/comments ignored)
        for rel in ZERO_LPIPS_TRAIN_MODULES:
            p = REPO_ROOT / rel
            tree = ast.parse(p.read_text(encoding="utf-8"))
            lpips_nodes: List[int] = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if "lpips" in alias.name.lower():
                            lpips_nodes.append(node.lineno)
                elif isinstance(node, ast.ImportFrom):
                    mod = (node.module or "").lower()
                    if "lpips" in mod or any("lpips" in a.name.lower() for a in node.names):
                        lpips_nodes.append(node.lineno)
                elif isinstance(node, ast.Name) and "lpips" in node.id.lower():
                    lpips_nodes.append(node.lineno)
                elif isinstance(node, ast.Attribute) and "lpips" in node.attr.lower():
                    lpips_nodes.append(node.lineno)
            self.assertEqual(lpips_nodes, [], f"Ditemukan referensi kode LPIPS di {rel} baris {lpips_nodes}")

        # 4) torch_on_import == False for all 5 production modules in fresh subprocess
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        mod_names = [
            "model.IFNet_AnimeV3",
            "scripts.anime_v3.clean_mask_v2",
            "scripts.anime_v3.losses_v3",
            "scripts.train_ifnet_anime_v3",
            "scripts.eval_wf32_sterile",
        ]
        for mname in mod_names:
            code = (
                f"import sys, importlib; sys.path.insert(0, {str(REPO_ROOT)!r}); "
                f"importlib.import_module({mname!r}); "
                f"print('TORCH_LOADED=' + str('torch' in sys.modules))"
            )
            proc = subprocess.run(
                [sys.executable, "-B", "-c", code],
                capture_output=True,
                text=True,
                env=env,
            )
            self.assertEqual(proc.returncode, 0, f"Import {mname} gagal: {proc.stderr}")
            self.assertIn("TORCH_LOADED=False", proc.stdout, f"{mname} memuat torch saat import: {proc.stdout}")

        # 5) Locked 3-gate constants intact
        from scripts import train_ifnet_anime_v3 as tr

        self.assertEqual(tr.WF32_PREGATE_FLOW_ONLY_REC_MIN, 0.015)
        self.assertEqual(tr.WF32_PREGATE_FULL_REC_MIN, 0.035)
        self.assertEqual(tr.G2_REC_ALL_MIN, 0.03)
        self.assertEqual(tr.WF32_PREGATE_REQUIRED_STEP, 1528)

    def test_02_paket_a_h2_step0_parity_gt_none_live_grads_backbone_sha_and_l2_guards(self) -> None:
        import torch
        from model.IFNet_AnimeV3 import (
            SCHEMA_VERSION,
            SCHEMA_VERSION_H2,
            build_ifnet_anime_v3,
            load_anime_v3_checkpoint,
            save_anime_v3_checkpoint,
        )
        from model.IFNet_HDv3 import IFNet
        from scripts.anime_v3 import l2_guards

        torch.manual_seed(123)
        m_h2 = build_ifnet_anime_v3(enable_gated_residual_flow=True, gate_base_ch=16, device="cpu").eval()
        base = IFNet().to("cpu").eval()
        base.load_state_dict(m_h2.backbone.state_dict(), strict=True)

        # Full-frame parity + gt=None bit-identical + odd non-128 size
        x = torch.rand(1, 6, 128, 128, dtype=torch.float32)
        with torch.no_grad():
            _, _, m_out1, aux1 = m_h2(x, timestep=0.5, return_aux=True)
            _, _, m_out2, _ = m_h2(x, timestep=0.5, return_aux=True)
            _, _, b_out = base(x, timestep=0.5, scale_list=[16, 8, 4, 2, 1])

        self.assertEqual(float(aux1["delta_flow"].abs().max().item()), 0.0)
        self.assertEqual(float((aux1["gate_prob"] - 0.5).abs().max().item()), 0.0)
        self.assertEqual(float((aux1["pred"] - aux1["pred_base"]).abs().max().item()), 0.0)
        self.assertEqual(float((m_out1[4] - m_out2[4]).abs().max().item()), 0.0)
        self.assertLessEqual(float((m_out1[4] - b_out[4]).abs().max().item()), 1e-5)

        req_aux = (
            "flow_base",
            "flow_twin",
            "delta_flow",
            "gate_logits_half",
            "gate_logits_full",
            "gate_prob",
            "pred_base",
            "mask_base",
            "mask_final",
        )
        for k in req_aux:
            self.assertIn(k, aux1, f"Kunci aux wajib hilang: {k}")

        # Fullframe crop path with odd half-res outer box (e.g. 96x112)
        x_ff = torch.rand(1, 6, 192, 224, dtype=torch.float32)
        ib = torch.tensor([[64, 64, 64, 64]], dtype=torch.int64)
        with torch.no_grad():
            _, _, _, aux_ff = m_h2.forward_fullframe_crop(
                x_ff, inner_boxes=ib, margin=16, orig_hw=(192, 224), return_aux=True
            )
        self.assertEqual(tuple(aux_ff["pred"].shape), (1, 3, 64, 64))
        self.assertEqual(tuple(aux_ff["gate_logits_half"].shape), (1, 1, 32, 32))
        self.assertEqual(tuple(aux_ff["gate_logits_full"].shape), (1, 1, 64, 64))

        # Live grads at step 0 & step 1 + immutable backbone SHA across 3 optimizer steps
        m_h2.train()
        bb_sha_before = _state_dict_sha256(m_h2.backbone.state_dict())
        groups = m_h2.h2_param_groups()
        self.assertEqual(set(groups.keys()), {"twin", "gate", "vis"})
        opt = torch.optim.AdamW(groups["twin"] + groups["gate"] + groups["vis"], lr=1e-3)
        gt = torch.rand(1, 3, 64, 64, dtype=torch.float32)
        for st in range(3):
            opt.zero_grad(set_to_none=True)
            _, _, _, aux_t = m_h2.forward_fullframe_crop(x_ff, inner_boxes=ib, margin=16, return_aux=True)
            loss = (
                (aux_t["pred"] - gt).abs().mean()
                + (aux_t["gate_logits_full"] ** 2).mean()
                + (aux_t["gate_logits_half"] - 0.1).pow(2).mean()
            )
            loss.backward()
            twin_gn = sum(float(p.grad.abs().sum().item()) for p in groups["twin"] if p.grad is not None)
            gate_gn = sum(float(p.grad.abs().sum().item()) for p in groups["gate"] if p.grad is not None)
            unet_gn = sum(
                float(p.grad.abs().sum().item())
                for n, p in m_h2.damage_gate.named_parameters()
                if n.startswith(("enc", "bottleneck", "dec")) and p.grad is not None
            )
            bb_gn = sum(float(p.grad.abs().sum().item()) for p in m_h2.backbone.parameters() if p.grad is not None)
            self.assertGreater(twin_gn, 0.0, f"grad(twin) == 0 pada step {st}")
            self.assertGreater(gate_gn, 0.0, f"grad(gate) == 0 pada step {st}")
            if st >= 1:
                self.assertGreater(unet_gn, 0.0, f"grad(gate_unet) == 0 pada step {st}")
            self.assertEqual(bb_gn, 0.0, f"backbone menerima gradien pada step {st}")
            opt.step()
        self.assertEqual(_state_dict_sha256(m_h2.backbone.state_dict()), bb_sha_before)

        # Checkpoint roundtrip H2 + legacy + l2_guards.load_anime_v3_interpolator
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            h2_ckpt = td_p / "h2_ema.pt"
            save_anime_v3_checkpoint(
                m_h2.eval(),
                h2_ckpt,
                metadata={"mode": "g2_train_sterile", "step": 1528, "total_steps": 1528},
                ema_state_dict=m_h2.state_dict(),
            )
            raw_h2 = torch.load(str(h2_ckpt), map_location="cpu", weights_only=True)
            self.assertEqual(raw_h2["schema_version"], SCHEMA_VERSION_H2)
            m_loaded, _ = load_anime_v3_checkpoint(h2_ckpt, device="cpu", use_ema=True)
            self.assertTrue(bool(m_loaded.enable_gated_residual_flow))

            simple_fn, detail_fn, dev_used, alpha_fn, _ = l2_guards.load_anime_v3_interpolator(
                h2_ckpt, device_str="cpu", use_ema=True
            )
            self.assertEqual(dev_used, "cpu")
            self.assertTrue(np.isfinite(alpha_fn()))
            a_u8 = np.random.default_rng(7).integers(0, 255, size=(96, 112, 3), dtype=np.uint8)
            c_u8 = np.random.default_rng(8).integers(0, 255, size=(96, 112, 3), dtype=np.uint8)
            out_u8 = simple_fn(a_u8, c_u8, 0.5)
            self.assertEqual(out_u8.shape, (96, 112, 3))
            self.assertEqual(out_u8.dtype, np.uint8)
            det = detail_fn(a_u8, c_u8, 0.5)
            self.assertEqual(det.pred_u8.shape, (96, 112, 3))
            self.assertEqual(det.pred_u8.dtype, np.uint8)

            # Legacy checkpoint still loads cleanly with default enable_gated_residual_flow=False
            m_leg = build_ifnet_anime_v3(enable_gated_residual_flow=False, device="cpu").eval()
            leg_ckpt = td_p / "legacy.pt"
            save_anime_v3_checkpoint(m_leg, leg_ckpt, metadata={"step": 10}, ema_state_dict=m_leg.state_dict())
            raw_leg = torch.load(str(leg_ckpt), map_location="cpu", weights_only=True)
            self.assertEqual(raw_leg["schema_version"], SCHEMA_VERSION)
            m_leg_ld, _ = load_anime_v3_checkpoint(leg_ckpt, device="cpu", use_ema=True)
            self.assertFalse(bool(m_leg_ld.enable_gated_residual_flow))

    def test_03_paket_b_clean_mask_v2_parity_sha_losses_and_ds_sterility(self) -> None:
        import torch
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

        # 1) Torch vs NumPy parity <= 1e-6 + deterministic SHA on 3 fixed crops
        hashes_run1: List[str] = []
        hashes_run2: List[str] = []
        for s_idx in range(3):
            rng = np.random.default_rng(500 + s_idx)
            gt = np.full((3, 64, 64), 0.85, dtype=np.float32)
            gt[:, 20:22, 8:56] = 0.05  # thin dark line art
            gt[:, 8:56, 32:34] = 0.05
            pred = gt.copy()
            # Introduce localized damaged block
            pred[:, 40:54, 40:54] = rng.uniform(0.0, 1.0, size=(3, 14, 14)).astype(np.float32)

            out_np = compute_clean_mask_v2_numpy(pred, gt, sigma=3.0, tau=0.72)
            out_t1 = compute_clean_mask_v2_torch(torch.from_numpy(pred), torch.from_numpy(gt), sigma=3.0, tau=0.72)
            out_t2 = compute_clean_mask_v2_torch(torch.from_numpy(pred), torch.from_numpy(gt), sigma=3.0, tau=0.72)
            for k in ("damaged_v2", "clean_mask_v2", "clean_line_v2", "gt_line", "ssim_map"):
                t_arr = out_t1[k].detach().cpu().numpy()
                diff = float(np.max(np.abs(out_np[k] - t_arr)))
                self.assertLessEqual(diff, 1e-6, f"Parity torch vs numpy gagal pada crop {s_idx} key={k}: {diff}")
            h1 = hashlib.sha256(b"".join(out_t1[k].cpu().numpy().tobytes() for k in sorted(out_t1))).hexdigest()
            h2 = hashlib.sha256(b"".join(out_t2[k].cpu().numpy().tobytes() for k in sorted(out_t2))).hexdigest()
            hashes_run1.append(h1)
            hashes_run2.append(h2)
        self.assertEqual(hashes_run1, hashes_run2)

        # 2) compute_gate_loss & compute_delta_flow_clean_reg + valid.sum()==0 finite grad
        g_log = torch.zeros(2, 1, 32, 32, requires_grad=True)
        g_prob = torch.sigmoid(g_log)
        dmg = torch.zeros(2, 1, 32, 32)
        dmg[:, :, 8:16, 8:16] = 1.0
        cln = 1.0 - dmg
        cln_line = torch.zeros(2, 1, 32, 32)
        cln_line[:, :, 20:22, 4:28] = 1.0
        gl = compute_gate_loss(g_log, g_prob, dmg, cln_line)
        gl["total"].backward()
        self.assertTrue(bool(torch.isfinite(g_log.grad).all().item()))
        self.assertGreater(float(g_log.grad.abs().sum().item()), 0.0)

        df = torch.randn(2, 4, 32, 32, requires_grad=True)
        reg = compute_delta_flow_clean_reg(df, cln, cln_line)
        reg.backward()
        self.assertTrue(bool(torch.isfinite(df.grad).all().item()))
        self.assertEqual(float(df.grad[:, :, 8:16, 8:16].abs().max().item()), 0.0)
        self.assertGreater(float(df.grad[:, :, 20:22, 4:28].abs().mean().item()), 0.0)

        # teacher_flow_loss with valid_ba=valid_bc=0 returns finite 0.0 and finite grad
        fl_last = torch.randn(2, 4, 32, 32, requires_grad=True)
        pred_t = torch.rand(2, 3, 32, 32, requires_grad=True)
        aux_mock = {"pred": pred_t, "flow_list": [fl_last]}
        batch_zero = {
            "gt": torch.rand(2, 3, 32, 32),
            "base_s10": torch.rand(2, 3, 32, 32),
            "clean_mask": torch.ones(2, 1, 16, 16),
            "teacher_flow_t0": torch.zeros(2, 2, 16, 16),
            "teacher_flow_t1": torch.zeros(2, 2, 16, 16),
            "valid_ba": torch.zeros(2, 1, 16, 16),
            "valid_bc": torch.zeros(2, 1, 16, 16),
        }
        ls = compute_anime_v3_losses(aux_mock, batch_zero, w_dists=0.0, w_vis_bce=0.0, w_teacher_flow=0.05)
        self.assertEqual(float(ls["loss_teacher_flow"].item()), 0.0)
        ls["total_loss"].backward()
        self.assertTrue(bool(torch.isfinite(fl_last.grad).all().item()))

        # 3) Adversarial sterility check on calibrate_clean_mask_v2_ds_only with real manifest key `Series_Group_ID`
        gt_s = np.full((3, 32, 32), 0.5, dtype=np.float32)
        with self.assertRaises(ValueError, msg="calibrate_clean_mask_v2_ds_only gagal menolak Series_Group_ID=JUJUTSU_KAISEN"):
            calibrate_clean_mask_v2_ds_only(
                [{"Series_Group_ID": "JUJUTSU_KAISEN", "clip_id": "JJK_01", "pred_base": gt_s, "gt": gt_s}],
                sigmas=(3.0,),
                taus=(0.72,),
            )

    def test_04_paket_c_real_manifest_series_filter_and_subset_fullframe_loader(self) -> None:
        from scripts import train_ifnet_anime_v3 as tr
        from scripts.anime_v3.splits_and_teacher import load_and_verify_prebuilt_wf30_splits

        # 1) Real manifest Series_Group_ID filtering (0 dev_unseen touched)
        splits_dir = REPO_ROOT / "09_WORK_WF30" / "data_v3"
        if (splits_dir / "wf30_train_1529_manifest.csv").is_file():
            sp = load_and_verify_prebuilt_wf30_splits(
                splits_dir, enforce_exact_counts=True, require_frame_hashes_checked=True
            )
            sp.pop("dev_unseen_rows", None)
            ds_rows = tr.filter_rows_by_series(sp["train_rows"], "DEMON_SLAYER")
            self.assertEqual(len(ds_rows), 765, f"DS-only filter pada manifest nyata wajib 765 baris, dapat {len(ds_rows)}")
            self.assertTrue(all(str(r.get("Series_Group_ID")).upper() == "DEMON_SLAYER" for r in ds_rows))

        # 2) Subset full-frame PNG loader with filtered series on mode='g2_train_sterile' must NOT fail with extra rows
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            all_rows = [
                {
                    "triplet_id": f"ds_{i}",
                    "clip_id": f"DS_C{i}",
                    "Series_Group_ID": "DEMON_SLAYER",
                    "idx_A": 10,
                    "idx_B": 11,
                    "idx_C": 12,
                    "x0": 0,
                    "y0": 0,
                    "crop_size": 64,
                }
                for i in range(4)
            ] + [
                {
                    "triplet_id": f"jjk_{i}",
                    "clip_id": f"JJK_C{i}",
                    "Series_Group_ID": "JUJUTSU_KAISEN",
                    "idx_A": 10,
                    "idx_B": 11,
                    "idx_C": 12,
                    "x0": 0,
                    "y0": 0,
                    "crop_size": 64,
                }
                for i in range(4)
            ]
            ff_dir = _make_mock_train_fullframe_dir(td_p / "ff_png", all_rows, hw=(128, 128))
            ds_subset = [r for r in all_rows if r["Series_Group_ID"] == "DEMON_SLAYER"]
            # Must succeed for filtered subset of the manifest without throwing extra=4 mismatch
            cache = tr._load_fullframe_source_png_cache(
                ds_subset,
                mode="g2_train_sterile",
                train_fullframe_dir=ff_dir,
                eval_frames_dir=None,
                dry_run_mock=True,
                enforce_exact_counts=False,
            )
            self.assertIsNotNone(cache)
            self.assertEqual(len(cache["manifest"]["triplets"]), 8)

    def test_05_paket_c_h2_random_crop_base_s10_anchor_and_teacher_exclude_clean(self) -> None:
        import torch
        from scripts import train_ifnet_anime_v3 as tr
        from scripts.anime_v3 import losses_v3

        captured: List[Dict[str, Any]] = []
        real_compute_losses = tr.compute_anime_v3_losses

        def _spy_losses(aux: Mapping[str, Any], batch: Mapping[str, Any], *args: Any, **kwargs: Any) -> Dict[str, Any]:
            captured.append(
                {
                    "pred_base": aux["pred_base"].detach().cpu().clone(),
                    "base_s10": batch["base_s10"].detach().cpu().clone(),
                    "clean_mask": batch["clean_mask"].detach().cpu().clone(),
                    "is_random_crop": batch["is_random_crop"].detach().cpu().clone() if "is_random_crop" in batch else None,
                    "teacher_exclude_clean": kwargs.get("teacher_exclude_clean"),
                    "w_clean_flow_anchor": kwargs.get("w_clean_flow_anchor"),
                    "effective_denoms": dict(kwargs["effective_denoms"]) if kwargs.get("effective_denoms") is not None else None,
                    "microbatch_weight": kwargs.get("microbatch_weight"),
                }
            )
            return real_compute_losses(aux, batch, *args, **kwargs)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            rows = [
                {"triplet_id": f"ds_t{i}", "clip_id": f"DS_EP01_c{i % 5}", "Series_Group_ID": "DEMON_SLAYER", "x0": 0, "y0": 0, "crop_size": 64}
                for i in range(16)
            ]
            with mock.patch.object(tr, "compute_anime_v3_losses", side_effect=_spy_losses):
                res_h2 = tr._run_training_loop(
                    mode="g2_train_sterile",
                    arm="C",
                    train_rows=rows,
                    data_root=td_p,
                    patch_root=td_p,
                    out_dir=td_p / "out_h2",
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
                    prefetch_factor=2,
                    pin_memory=False,
                    resume=False,
                    save_every_steps=2,
                    context_mode="fullframe",
                    context_margin=16,
                    enforce_exact_counts=False,
                    enable_gated_residual_flow=True,
                    gate_base_ch=8,
                    gate_warmup_steps=1,
                    mixed_crop_ratio=0.5,
                    teacher_exclude_clean=False,  # default CLI; H2 MUST still exclude clean_mask_v2!
                )
            # C2b: H2 on-the-fly fullframe skips building legacy fullframe_base_cache & reports genuine None (#787e)
            self.assertFalse((td_p / "out_h2" / "fullframe_base_cache").exists())
            self.assertIsNone(res_h2.get("fullframe_base_cache_dir"))

        self.assertGreater(len(captured), 0, "Phase 2 compute_anime_v3_losses tidak terpanggil.")
        for idx, rec in enumerate(captured):
            # 1) H2 MUST set base_s10 == pred_base.detach() on EVERY crop (esp. 50% random crops!)
            diff_base = float((rec["base_s10"] - rec["pred_base"]).abs().max().item())
            self.assertLessEqual(
                diff_base,
                1e-6,
                f"BUG C3: mb['base_s10'] tidak sinkron dengan aux['pred_base'] pada H2 Phase 2 call #{idx} (diff={diff_base:.4f})!",
            )
            # 2) H2 MUST force w_clean_flow_anchor=0.0 AND teacher_exclude_clean=True per plan_text line 21
            self.assertEqual(float(rec["w_clean_flow_anchor"]), 0.0)
            self.assertTrue(
                bool(rec["teacher_exclude_clean"]),
                f"BUG C4a: teacher_exclude_clean={rec['teacher_exclude_clean']!r} pada mode H2 (wajib True memakai clean_mask_v2).",
            )
            # 3) effective_denoms['clean_mask'] must match on-the-fly clean_mask_v2 (not stale pre-v2 denom)
            if rec["effective_denoms"] is not None and "clean_mask" in rec["effective_denoms"]:
                cm_full = torch.nn.functional.interpolate(
                    rec["clean_mask"].float(), size=rec["pred_base"].shape[-2:], mode="nearest"
                )
                actual_cm_sum = float((cm_full > 0.5).sum().item())
                mb_w = float(rec["microbatch_weight"] or 1.0)
                exp_denom = max(1.0, actual_cm_sum) / mb_w
                got_denom = float(rec["effective_denoms"]["clean_mask"])
                rel_err = abs(got_denom - exp_denom) / max(1.0, exp_denom)
                self.assertLessEqual(
                    rel_err,
                    0.05,
                    f"BUG C4b: effective_denoms['clean_mask'] basi (got={got_denom:.1f} vs actual_v2={exp_denom:.1f}).",
                )

    def test_06_paket_c_h2_2phase_isolation_stratified_2plus2_resume_rng_and_autostop(self) -> None:
        import torch
        from scripts import train_ifnet_anime_v3 as tr

        # 1) Stratified 2+2 pairing check
        perm = list(range(20))
        sched = tr.build_stratified_mixed_crop_schedule(
            perm, effective_batch=4, mixed_crop_ratio=0.5, seed=42, epoch=0
        )
        for s in range(0, 20, 4):
            chunk = perm[s : s + 4]
            n_rand = sum(1 for i in chunk if sched[i])
            self.assertEqual(n_rand, 2, f"Batch {s//4} tidak stratified 2+2: n_rand={n_rand}")

        # 2) Phase 1 isolation + resume bit-identicality + NO double-strike on same step + NO zero-dilution
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            rows = [
                {"triplet_id": f"ds_t{i}", "clip_id": f"DS_EP01_c{i % 5}", "Series_Group_ID": "DEMON_SLAYER", "x0": 0, "y0": 0, "crop_size": 64}
                for i in range(16)
            ]
            kw = dict(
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
                microbatch=2,
                total_steps=4,
                augment=False,
                seed=42,
                num_workers=0,
                prefetch_factor=2,
                pin_memory=False,
                save_every_steps=2,
                context_mode="fullframe",
                context_margin=16,
                enforce_exact_counts=False,
                enable_gated_residual_flow=True,
                gate_base_ch=8,
                gate_warmup_steps=2,
                mixed_crop_ratio=0.5,
            )
            d_full = td_p / "full"
            d_res = td_p / "resumed"
            r_full = tr._run_training_loop(out_dir=d_full, resume=False, **kw)
            r_p1 = tr._run_training_loop(out_dir=d_res, resume=False, max_steps_override=2, **kw)

            # End of Phase 1: twin weights bit-exact == backbone, joint optimizer state empty
            ck_p1 = torch.load(str(r_p1["raw_ckpt_path"]), map_location="cpu", weights_only=True)["state_dict"]
            for k in ck_p1:
                if k.startswith("res_block"):
                    bb_k = "backbone." + k[len("res_") :]
                    self.assertEqual(
                        float((ck_p1[k].float() - ck_p1[bb_k].float()).abs().max().item()),
                        0.0,
                        f"Twin {k} berubah selama Fase 1 gate-only!",
                    )
            st_p1 = torch.load(str(d_res / "last_state.pt"), map_location="cpu", weights_only=True)
            self.assertEqual(len(st_p1["optimizer_state_dict"]["state"]), 0)
            self.assertGreater(len(st_p1["gate_optimizer_state_dict"]["state"]), 0)

            # Resume bit-identicality (#776)
            r_p2 = tr._run_training_loop(out_dir=d_res, resume=True, **kw)
            ck_full = torch.load(str(r_full["ema_ckpt_path"]), map_location="cpu", weights_only=True)["ema_state_dict"]
            ck_res = torch.load(str(r_p2["ema_ckpt_path"]), map_location="cpu", weights_only=True)["ema_state_dict"]
            max_diff = max(float((ck_full[k].float() - ck_res[k].float()).abs().max().item()) for k in ck_full)
            self.assertEqual(max_diff, 0.0, f"Resume H2 tidak bit-identik: max_diff={max_diff}")

            # BUG C5 check: holdout MUST NOT evaluate twice on the exact same step (double-strike in 1 step!)
            hist = r_full.get("holdout_eval_history", [])
            post_warmup_steps = [int(h["step"]) for h in hist if not bool(h.get("is_warmup_diagnostic", False))]
            self.assertEqual(
                len(post_warmup_steps),
                len(set(post_warmup_steps)),
                f"BUG C5a: _eval_h2_holdout dipanggil >1x pada step yang sama (double-strike palsu): {post_warmup_steps}",
            )

            # BUG C5b check: zero-damage samples must not dilute healthy g=0.5 down below 0.30!
            warm_recs = [h for h in hist if bool(h.get("is_warmup_diagnostic", False))]
            if warm_recs and r_full["step"] >= 2:
                # In healthy g~0.5 warmup with at least some damaged pixels across holdout, mean_g_dmg should not be diluted by all-clean samples
                self.assertGreaterEqual(
                    float(warm_recs[0]["mean_g_dmg"]),
                    0.35,
                    f"BUG C5b: mean_g_dmg holdout terencerkan menjadi {warm_recs[0]['mean_g_dmg']:.4f} oleh sampel 0-damage!",
                )

    def test_07_paket_cd_handshake_781_784_eval_h2_and_tamper_resistance(self) -> None:
        import torch
        from model.IFNet_AnimeV3 import build_ifnet_anime_v3, save_anime_v3_checkpoint
        from scripts import eval_wf32_sterile as ev
        from scripts import train_ifnet_anime_v3 as tr
        from scripts.anime_v3.splits_and_teacher import load_and_verify_prebuilt_wf30_splits

        # 1) C<->D evaluator SHA & schema constants
        ev_sha = ev.get_evaluator_sha256()
        self.assertEqual(ev_sha, ev.EVALUATOR_SHA256)
        self.assertEqual(ev.EVALUATOR_SCHEMA_VERSION, "wf33_sterile_eval_v1")
        self.assertEqual(ev_sha, _sha256_file(REPO_ROOT / "scripts" / "eval_wf32_sterile.py"))

        # 2) Real H2 forward inside eval_wf32_sterile.forward_extract_full
        m_h2 = build_ifnet_anime_v3(enable_gated_residual_flow=True, gate_base_ch=16, device="cpu").eval()
        rng = np.random.default_rng(77)
        a = rng.uniform(0.0, 1.0, size=(96, 112, 3)).astype(np.float32)
        c = rng.uniform(0.0, 1.0, size=(96, 112, 3)).astype(np.float32)
        out_f = ev.forward_extract_full(m_h2, a, c, "cpu")
        self.assertLessEqual(out_f["sanity_diff"], 1e-5)
        self.assertIsNotNone(out_f["gate_prob"])
        self.assertIsNotNone(out_f["gate_prob_half"])
        self.assertEqual(out_f["gate_prob"].shape, (96, 112))
        self.assertEqual(out_f["gate_prob_half"].shape, (48, 56))

        # 3) Real manifest filter JUJUTSU_KAISEN -> rand64=32, ctrl=6
        splits_dir = REPO_ROOT / "09_WORK_WF30" / "data_v3"
        if (splits_dir / "wf30_train_1529_manifest.csv").is_file():
            sp = load_and_verify_prebuilt_wf30_splits(
                splits_dir, enforce_exact_counts=True, require_frame_hashes_checked=True
            )
            sp.pop("dev_unseen_rows", None)
            g1 = ev.select_g1_stratified_rows(sp["train_rows"], n_total=24)
            r64 = ev.select_rand64_train_rows(sp["train_rows"], g1, seed=42, per_series=32)
            out_r, out_c, cnts = ev.filter_rows_by_series(r64, sp["ctrl_seen_rows"], eval_series_filter="JUJUTSU_KAISEN")
            self.assertEqual(len(out_r), 32)
            self.assertEqual(len(out_c), 6)
            self.assertEqual(cnts["jjk_rand64_eval_count"], 32)
            self.assertEqual(cnts["ctrl_seen_eval_count"], 6)

        # 4) SterileEvalGuard & max_sanity_diff fail-closed
        guard = ev.SterileEvalGuard(forbidden_triplet_ids=["dev_t001"])
        with self.assertRaises(RuntimeError):
            guard.assert_row_allowed({"triplet_id": "dev_t001", "Series_Group_ID": "ONE_PIECE"}, context="qa")
        self.assertEqual(guard.dev_unseen_frames_decoded, 1)
        self.assertTrue(guard.dev_unseen_evaluated)
        with self.assertRaises(RuntimeError):
            ev.enforce_max_sanity_diff({"m": 2e-5}, context="qa")

        # 5) End-to-end C<->D proof build + verify + tamper rejection (#781 & #784)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            valid_ckpt = td_p / "ema_g2_train_sterile_C.pt"
            save_anime_v3_checkpoint(
                m_h2,
                valid_ckpt,
                metadata={
                    "wf_version": "wf33",
                    "mode": "g2_train_sterile",
                    "step": 1528,
                    "signature": {"total_steps": 1528},
                },
                ema_state_dict=m_h2.state_dict(),
            )
            # Strict pregate validation passes on valid ckpt
            v_info = ev.validate_eval_checkpoint(valid_ckpt, strict_pregate=True)
            self.assertEqual(v_info["mode"], "g2_train_sterile")
            self.assertEqual(v_info["step"], 1528)
            self.assertEqual(v_info["total_steps"], 1528)

            # Passing eval JSON matching wf33_sterile_eval_v1 contract
            ckpt_sha = _sha256_file(valid_ckpt)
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
                "model_name": "wf33_h2",
                "ema_ckpt_path": str(valid_ckpt.resolve()),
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
            ev_json = td_p / "sterile_eval.json"
            ev_json.write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")
            proof_json = td_p / "pregate_proof.json"

            proof = tr.build_wf32_pregate_proof(ev_json, valid_ckpt, proof_json)
            self.assertEqual(proof["schema_version"], "wf33_pregate_proof_v1")
            self.assertEqual(proof["evaluator_schema_version"], "wf33_sterile_eval_v1")
            self.assertEqual(proof["evaluator_sha256"], ev_sha)

            verified = tr.verify_wf32_pregate_proof(proof_json, valid_ckpt)
            self.assertTrue(verified["passed"])
            self.assertEqual(verified["evaluator_sha256"], ev_sha)

            # Tamper 1: bad evaluator_sha256
            bad_proof = dict(proof)
            bad_proof["evaluator_sha256"] = "0" * 64
            bad_p = td_p / "bad_sha_proof.json"
            bad_p.write_text(json.dumps(bad_proof), encoding="utf-8")
            with self.assertRaises(ValueError):
                tr.verify_wf32_pregate_proof(bad_p, valid_ckpt)

            # Tamper 2: dev_unseen_frames_decoded != 0
            bad_dev = dict(eval_payload, dev_unseen_frames_decoded=1)
            bad_dev_p = td_p / "bad_dev_eval.json"
            bad_dev_p.write_text(json.dumps(bad_dev), encoding="utf-8")
            with self.assertRaises(ValueError):
                tr.build_wf32_pregate_proof(bad_dev_p, valid_ckpt, td_p / "p2.json")

            # Tamper 3: max_sanity_diff > 1e-5
            bad_san = dict(eval_payload, max_sanity_diff=5e-5)
            bad_san_p = td_p / "bad_san_eval.json"
            bad_san_p.write_text(json.dumps(bad_san), encoding="utf-8")
            with self.assertRaises(ValueError):
                tr.build_wf32_pregate_proof(bad_san_p, valid_ckpt, td_p / "p3.json")

            # Tamper 4 (#781): missing total_steps or wrong mode rejected by BOTH trainer & evaluator
            bad_ckpt_mode = td_p / "bad_mode.pt"
            save_anime_v3_checkpoint(
                m_h2,
                bad_ckpt_mode,
                metadata={"mode": "g2_screen", "step": 1528, "signature": {"total_steps": 1528}},
                ema_state_dict=m_h2.state_dict(),
            )
            with self.assertRaises(ValueError):
                tr._verify_ema_ckpt_for_pregate(bad_ckpt_mode)
            with self.assertRaises(ValueError):
                ev.validate_eval_checkpoint(bad_ckpt_mode, strict_pregate=True)

            bad_ckpt_ts = td_p / "bad_ts.pt"
            save_anime_v3_checkpoint(
                m_h2,
                bad_ckpt_ts,
                metadata={"mode": "g2_train_sterile", "step": 1528},
                ema_state_dict=m_h2.state_dict(),
            )
            with self.assertRaises(ValueError):
                tr._verify_ema_ckpt_for_pregate(bad_ckpt_ts)
            with self.assertRaises(ValueError):
                ev.validate_eval_checkpoint(bad_ckpt_ts, strict_pregate=True)

    def test_08_rev2_regressions_785_to_790_claude_m1_veren_m1_to_m3(self) -> None:
        import torch
        from model.IFNet_AnimeV3 import build_ifnet_anime_v3, save_anime_v3_checkpoint
        from scripts.anime_v3.clean_mask_v2 import calibrate_clean_mask_v2_ds_only
        from scripts import eval_wf32_sterile as ev
        from scripts import train_ifnet_anime_v3 as tr

        # 1) #788 (Paket A): _forward_h2 backbone requires_grad guard + FP32 flow_final under AMP
        m_h2 = build_ifnet_anime_v3(enable_gated_residual_flow=True, gate_base_ch=16, device="cpu").eval()
        x = torch.rand(1, 6, 128, 128, dtype=torch.float32)
        with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
            fl_amp, _, _, aux_amp = m_h2(x, timestep=0.5, return_aux=True)
        self.assertEqual(fl_amp[-1].dtype, torch.float32)
        self.assertEqual(aux_amp["delta_flow"].dtype, torch.float32)

        x_ff = torch.rand(1, 6, 192, 224, dtype=torch.float32)
        ib = torch.tensor([[64, 64, 64, 64]], dtype=torch.int64)
        with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
            fl_ff_amp, _, _, _ = m_h2.forward_fullframe_crop(x_ff, inner_boxes=ib, margin=16, return_aux=True)
        self.assertEqual(fl_ff_amp[-1].dtype, torch.float32)

        p_bb = next(m_h2.backbone.block4.parameters())
        p_bb.requires_grad = True
        try:
            with self.assertRaises(RuntimeError):
                m_h2(x, timestep=0.5, return_aux=False)
        finally:
            p_bb.requires_grad = False

        # 2) #789 (Paket B): calibrate_clean_mask_v2_ds_only fail-closed on missing/None/empty/non-DS series keys
        g_arr = np.full((3, 32, 32), 0.5, dtype=np.float32)
        for bad_sample in (
            {"clip_id": "c0", "pred_base": g_arr, "gt": g_arr},
            {"series": None, "Series_Group_ID": None, "series_group_id": None, "Series_ID": None, "pred_base": g_arr, "gt": g_arr},
            {"Series_Group_ID": "   ", "pred_base": g_arr, "gt": g_arr},
            {"Series_ID": "JUJUTSU_KAISEN", "pred_base": g_arr, "gt": g_arr},
        ):
            with self.assertRaises(ValueError):
                calibrate_clean_mask_v2_ds_only([bad_sample], sigmas=(3.0,), taus=(0.72,))

        # 3) #787a (Paket C): weight_decay == 0.0 on alpha_raw, bias, and 1D norm params
        gate_gs, joint_gs, _ = tr._build_h2_optimizer_param_groups(m_h2, lr_backbone=tr.LOCKED_LR_BACKBONE)
        name_by_id = {id(p): n for n, p in m_h2.named_parameters()}
        for g_list in (gate_gs, joint_gs):
            for pg in g_list:
                wd = float(pg["weight_decay"])
                for p in pg["params"]:
                    pn = name_by_id.get(id(p), "")
                    if (p.ndim < 2) or pn.endswith(".bias") or ("alpha_raw" in pn):
                        self.assertEqual(wd, 0.0, f"Param {pn} (ndim={p.ndim}) wajib weight_decay=0.0, dapat {wd}")
                    else:
                        self.assertEqual(wd, tr.LOCKED_WEIGHT_DECAY)

        # 4) #785 / Veren B1 & M1 (Paket C): G2 full 100% rows vs G1 DS-only 80/20 + NaN does NOT reset strike
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            rows_mix = [
                {
                    "triplet_id": f"ds_{i}",
                    "clip_id": f"DS_C{i % 6}",
                    "Series_Group_ID": "DEMON_SLAYER",
                    "x0": 0,
                    "y0": 0,
                    "crop_size": 64,
                }
                for i in range(12)
            ] + [
                {
                    "triplet_id": f"jjk_{i}",
                    "clip_id": f"JJK_C{i % 4}",
                    "Series_Group_ID": "JUJUTSU_KAISEN",
                    "x0": 0,
                    "y0": 0,
                    "crop_size": 64,
                }
                for i in range(8)
            ]
            common_kw = dict(
                mode="g2_train_sterile",
                arm="C",
                data_root=td_p,
                patch_root=td_p,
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
                prefetch_factor=2,
                pin_memory=False,
                resume=False,
                save_every_steps=2,
                context_mode="fullframe",
                context_margin=16,
                enforce_exact_counts=False,
                enable_gated_residual_flow=True,
                gate_base_ch=8,
                gate_warmup_steps=1,
                mixed_crop_ratio=0.5,
            )
            # G2-Sterile full (train_series_filter=""): trains on ALL 20 rows (0 dropped!)
            r_g2 = tr._run_training_loop(train_rows=rows_mix, out_dir=td_p / "g2_full", train_series_filter="", **common_kw)
            self.assertEqual(r_g2["holdout_mode"], "g2_full_train_diagnostic")
            self.assertEqual(r_g2["n_eff_train_rows"], len(rows_mix))
            self.assertGreater(r_g2["n_holdout_rows"], 0)
            self.assertIsNone(r_g2.get("fullframe_base_cache_dir"))

            # G1 DS-only (train_series_filter="DEMON_SLAYER"): 80/20 clip-disjoint holdout
            rows_ds = [r for r in rows_mix if r["Series_Group_ID"] == "DEMON_SLAYER"]
            r_g1 = tr._run_training_loop(
                train_rows=rows_ds, out_dir=td_p / "g1_ds", train_series_filter="DEMON_SLAYER", **common_kw
            )
            self.assertEqual(r_g1["holdout_mode"], "g1_ds_clip_disjoint")
            self.assertLess(r_g1["n_eff_train_rows"], len(rows_ds))
            self.assertGreater(r_g1["n_holdout_rows"], 0)

            # Veren M1: NaN holdout metric must set nan_skipped=True and NOT reset strike counter
            real_diag = tr._compute_h2_gate_diagnostics
            n_ho_samples = int(r_g1["n_holdout_rows"])
            sample_counter = {"c": 0}

            def _spy_diag_strikes(aux: Mapping[str, Any], masks_v2: Mapping[str, Any]) -> Dict[str, float]:
                if not aux["gate_prob"].requires_grad:
                    eval_round = sample_counter["c"] // max(1, n_ho_samples)
                    sample_counter["c"] += 1
                    if eval_round == 0:  # warmup diagnostic
                        return {"train_dmg_frac": 0.1, "mean_g_dmg": 0.5, "mean_g_cln_line_half": 0.1, "mean_g_cln_line_full": 0.1, "dmg_sum_val": 50.0, "dmg_cnt": 100.0, "cln_full_sum_val": 10.0, "cln_full_cnt": 100.0, "cln_half_sum_val": 10.0, "cln_half_cnt": 100.0}
                    if eval_round == 1:  # post-warmup eval #1: violated -> strike = 1
                        return {"train_dmg_frac": 0.1, "mean_g_dmg": 0.1, "mean_g_cln_line_half": 0.05, "mean_g_cln_line_full": 0.05, "dmg_sum_val": 10.0, "dmg_cnt": 100.0, "cln_full_sum_val": 5.0, "cln_full_cnt": 100.0, "cln_half_sum_val": 5.0, "cln_half_cnt": 100.0}
                    # post-warmup eval #2: 0 dmg px -> NaN -> strike MUST stay 1 (not reset to 0!)
                    return {"train_dmg_frac": 0.0, "mean_g_dmg": 0.0, "mean_g_cln_line_half": 0.05, "mean_g_cln_line_full": 0.05, "dmg_sum_val": 0.0, "dmg_cnt": 0.0, "cln_full_sum_val": 5.0, "cln_full_cnt": 100.0, "cln_half_sum_val": 5.0, "cln_half_cnt": 100.0}
                return real_diag(aux, masks_v2)

            kw_nan = dict(common_kw)
            kw_nan["total_steps"] = 4
            with mock.patch.object(tr, "_compute_h2_gate_diagnostics", side_effect=_spy_diag_strikes):
                r_nan = tr._run_training_loop(
                    train_rows=rows_ds, out_dir=td_p / "g1_nan", train_series_filter="DEMON_SLAYER", **kw_nan
                )
            h_hist = r_nan["holdout_eval_history"]
            post_h = [x for x in h_hist if not x["is_warmup_diagnostic"]]
            self.assertGreaterEqual(len(post_h), 2)
            self.assertEqual(post_h[0]["consecutive_strikes"], 1)
            self.assertTrue(post_h[1]["nan_skipped"])
            self.assertEqual(post_h[1]["consecutive_strikes"], 1, "NaN holdout metric me-reset strike counter ke 0!")

            # 5) #786 & Claude1 M1 (Paket C): H2 checkpoint rejects downgrade to wf32_pregate_proof_v1 & rejects filtered/non-det proof
            h2_ckpt = td_p / "ema_h2_1528.pt"
            save_anime_v3_checkpoint(
                m_h2,
                h2_ckpt,
                metadata={"wf_version": "wf33", "mode": "g2_train_sterile", "step": 1528, "signature": {"total_steps": 1528}},
                ema_state_dict=m_h2.state_dict(),
            )
            ckpt_sha = _sha256_file(h2_ckpt)
            ev_sha = ev.get_evaluator_sha256()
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
            base_eval = {
                "schema_version": ev.EVALUATOR_SCHEMA_VERSION,
                "evaluator_sha256": ev_sha,
                "model_name": "wf33_h2",
                "ema_ckpt_path": str(h2_ckpt.resolve()),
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
            # Reject filtered / wrong counts / non-deterministic
            for mut_k, mut_v in (
                ("eval_series_filter", "JUJUTSU_KAISEN"),
                ("ctrl_seen_eval_count", 6),
                ("jjk_rand64_eval_count", 64),
                ("cudnn_deterministic", False),
                ("allow_tf32", True),
            ):
                bad_ev = dict(base_eval)
                bad_ev[mut_k] = mut_v
                ep = td_p / f"bad_ev_{mut_k}.json"
                ep.write_text(json.dumps(bad_ev), encoding="utf-8")
                with self.assertRaises(ValueError, msg=f"#786 gagal menolak {mut_k}={mut_v!r}"):
                    tr.build_wf32_pregate_proof(ep, h2_ckpt, td_p / f"bad_pf_{mut_k}.json")

            # Reject legacy wf32_pregate_proof_v1 downgrade for H2 checkpoint (Claude1 M1)
            leg_ev = {
                "ema_ckpt_sha256": ckpt_sha,
                "dry_run_mock": False,
                "dev_unseen_frames_decoded": 0,
                "dev_unseen_evaluated": False,
                "train_rand64": dict(split_pass),
                "ctrl_seen_14": dict(split_pass),
            }
            leg_ev_p = td_p / "leg_ev.json"
            leg_ev_p.write_text(json.dumps(leg_ev), encoding="utf-8")
            with self.assertRaises(ValueError, msg="Claude1 M1: H2 ckpt tidak boleh menghasilkan wf32_pregate_proof_v1"):
                tr.build_wf32_pregate_proof(leg_ev_p, h2_ckpt, td_p / "leg_pf.json")

            # 6) #790 + M5 (Paket D): --strict-pregate rejects --eval-series-filter & jjk_rand64_eval_count uses jjk_count
            with self.assertRaises(ValueError):
                ev.validate_strict_pregate_cli_args(strict_pregate=True, eval_series_filter="JUJUTSU_KAISEN")
            ev.validate_strict_pregate_cli_args(strict_pregate=True, eval_series_filter="")

            mock_v = {
                "recovery_all_damaged": 0.04,
                "full_rec_all_ci95_lo": 0.01,
                "delta_lpips_clean": 0.0001,
                "delta_lpips_clean_inside": 0.0001,
                "delta_lpips_clean_outside": 0.0001,
                "delta_psnr_db": 0.02,
                "net_flow_miss_recovery": 0.01,
                "line_f1": {
                    rn: {"delta_f1_clip_clustered": {"mean": -0.001, "ci95_lo": -0.005, "ci95_hi": 0.002}}
                    for rn in ("all", "clean", "damaged")
                },
                "gate_diagnostics": {},
                "line_thickness_std_delta": 0.0,
            }
            mock_r64 = {
                "n_triplets": 64,
                "jjk_count": 32,
                "max_sanity_diff": {"m": 0.0},
                "variants": {"m_flow_only": mock_v, "m_mask_only": mock_v, "m_full": mock_v},
            }
            mock_ctrl = {
                "n_triplets": 14,
                "jjk_count": 6,
                "max_sanity_diff": {"m": 0.0},
                "variants": {"m_flow_only": mock_v, "m_mask_only": mock_v, "m_full": mock_v},
            }
            pl_d = ev.extract_pregate_payload("m", h2_ckpt, mock_r64, mock_ctrl, eval_series_filter="")
            self.assertEqual(pl_d["eval_series_filter"], "")
            self.assertEqual(pl_d["jjk_rand64_eval_count"], 32)
            self.assertEqual(pl_d["ctrl_seen_eval_count"], 14)

            b6_p = td_p / "battle6.json"
            b6_p.write_text(json.dumps({"selected_6": [{"triplet_id": "t1", "subset": "train_rand64"}]}), encoding="utf-8")
            sel6, tids6 = ev.load_battle6_config(b6_p)
            self.assertEqual(len(sel6), 1)
            self.assertEqual(tids6, {"t1"})


if __name__ == "__main__":
    unittest.main()
