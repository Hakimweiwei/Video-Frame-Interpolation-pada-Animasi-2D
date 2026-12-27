"""Unit test offline CPU-only untuk Paket 26A (`scripts/precheck_v4/multiscale_arms.py`)."""

from __future__ import annotations

import ast
import csv
import hashlib
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.precheck_v3 import data_and_models as dm_v3
from scripts.precheck_v4 import multiscale_arms as ma


class TestPrecheckV4MultiscaleArms(unittest.TestCase):
    def test_lazy_import_no_torch_and_zero_prod_assert(self) -> None:
        cmd = [
            sys.executable,
            "-B",
            "-c",
            (
                "import sys; "
                f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
                "import scripts.precheck_v4.multiscale_arms as m; "
                "print('TORCH_IN_MODULES=' + str('torch' in sys.modules))"
            ),
        ]
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=True)
        self.assertIn("TORCH_IN_MODULES=False", proc.stdout)

        src_path = REPO_ROOT / "scripts" / "precheck_v4" / "multiscale_arms.py"
        src_text = src_path.read_text(encoding="utf-8")
        tree = ast.parse(src_text)
        assert_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        self.assertEqual(len(assert_nodes), 0, f"Ditemukan {len(assert_nodes)} statement assert di produksi")
        inf_calls = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "inference_mode"
        ]
        self.assertEqual(len(inf_calls), 0, "Wrapper 26A wajib memakai torch.no_grad(), bukan inference_mode")

    def test_public_constants_match_contract(self) -> None:
        self.assertEqual(
            ma.PLAN_DIGEST_LOCKED,
            "81b0e155e423c74b6545b9b580edfdaf636a510738299f9721a934bb0190054f",
        )
        self.assertEqual(ma.EXPECTED_PILOT300_COUNT, 300)
        self.assertEqual(ma.RETRY48_TARGET_N, 48)
        self.assertEqual(ma.RETRY48_GOOD_CONTROLS_PER_SERIES, 2)
        self.assertEqual(ma.RETRY48_DIAG_CASES_PER_SERIES, 14)
        self.assertEqual(ma.SCALE_S10, (16, 8, 4, 2, 1))
        self.assertEqual(ma.PAD_S10, 128)
        self.assertEqual(ma.SCALE_S05, (32, 16, 8, 4, 2))
        self.assertEqual(ma.PAD_S05, 256)
        self.assertEqual(ma.SCALE_C4A, (32, 16, 8, 4, 2, 1))
        self.assertEqual(ma.BLOCK_IDX_C4A, (0, 1, 2, 3, 4, 4))
        self.assertEqual(ma.PAD_C4A, 256)
        self.assertEqual(ma.SCALE_C4B, (32, 8, 4, 2, 1))
        self.assertEqual(ma.BLOCK_IDX_C4B, (0, 1, 2, 3, 4))
        self.assertEqual(ma.PAD_C4B, 256)
        self.assertEqual(ma.BRANCH_B_NAMES, ("s05", "C4a", "C4b"))
        self.assertEqual(ma.C4_VARIANT_NAMES, ("C4a", "C4b"))
        self.assertEqual(ma.ONE_SIDED_D0_CODE, 2)

    def test_multiscale_ifnet_wrapper_parity_and_c4a_c4b_schedules(self) -> None:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from scripts.diag_rife_anime_anatomy import SpatialTimestepIFNetWrapper

        torch.manual_seed(42)

        class _DummyBlock(nn.Module):
            def __init__(self, idx: int, in_ch: int, call_log: list) -> None:
                super().__init__()
                self.idx = idx
                self.call_log = call_log
                self.conv = nn.Conv2d(in_ch, 13, kernel_size=3, padding=1)

            def forward(self, x: torch.Tensor, flow: torch.Tensor | None, scale: int = 1):
                self.call_log.append((self.idx, int(scale)))
                h, w = x.shape[-2], x.shape[-1]
                xs = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear", align_corners=False) if scale > 1 else x
                if flow is not None:
                    fs = (
                        F.interpolate(flow, scale_factor=1.0 / scale, mode="bilinear", align_corners=False) * (1.0 / scale)
                        if scale > 1
                        else flow
                    )
                    xs = torch.cat((xs, fs), dim=1)
                tmp = self.conv(xs)
                if scale > 1:
                    tmp = F.interpolate(tmp, size=(h, w), mode="bilinear", align_corners=False)
                flow_d = tmp[:, :4] * (0.05 * float(scale))
                mask = tmp[:, 4:5]
                feat = tmp[:, 5:13]
                return flow_d, mask, feat

        class _DummyIFNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.call_log: list = []
                self.enc = nn.Conv2d(3, 4, kernel_size=3, padding=1)
                # block0 input: 3+3+4+4+1 = 15; block1..4 input: 3+3+4+4+1+1+8+4(flow) = 28
                self.block0 = _DummyBlock(0, 15, self.call_log)
                self.block1 = _DummyBlock(1, 28, self.call_log)
                self.block2 = _DummyBlock(2, 28, self.call_log)
                self.block3 = _DummyBlock(3, 28, self.call_log)
                self.block4 = _DummyBlock(4, 28, self.call_log)

            def encode(self, x: torch.Tensor) -> torch.Tensor:
                return self.enc(x)

        net = _DummyIFNet().eval()
        img0 = torch.rand(1, 3, 40, 56, dtype=torch.float32)
        img1 = torch.rand(1, 3, 40, 56, dtype=torch.float32)

        # 1) Paritas s10 vs SpatialTimestepIFNetWrapper
        w_ref_s10 = SpatialTimestepIFNetWrapper(net, scale_list=ma.SCALE_S10, pad_factor=ma.PAD_S10)
        w_new_s10 = ma.MultiScaleIFNetWrapper(
            net, scale_list=ma.SCALE_S10, block_indices=(0, 1, 2, 3, 4), pad_factor=ma.PAD_S10
        )
        out_ref_s10 = w_ref_s10.forward_detailed(img0, img1, timestep=0.5)
        out_new_s10 = w_new_s10.forward_detailed(img0, img1, timestep=0.5)
        for key in ("pred", "w0", "w1", "mask", "flow"):
            diff = float(torch.max(torch.abs(out_ref_s10[key] - out_new_s10[key])).item())
            self.assertLessEqual(diff, 1e-5, f"Paritas s10 gagal pada {key}: diff={diff}")

        # 2) Paritas s05 vs SpatialTimestepIFNetWrapper
        w_ref_s05 = SpatialTimestepIFNetWrapper(net, scale_list=ma.SCALE_S05, pad_factor=ma.PAD_S05)
        w_new_s05 = ma.MultiScaleIFNetWrapper(
            net, scale_list=ma.SCALE_S05, block_indices=(0, 1, 2, 3, 4), pad_factor=ma.PAD_S05
        )
        out_ref_s05 = w_ref_s05.forward_detailed(img0, img1, timestep=0.5)
        out_new_s05 = w_new_s05.forward_detailed(img0, img1, timestep=0.5)
        for key in ("pred", "w0", "w1", "mask", "flow"):
            diff = float(torch.max(torch.abs(out_ref_s05[key] - out_new_s05[key])).item())
            self.assertLessEqual(diff, 1e-5, f"Paritas s05 gagal pada {key}: diff={diff}")

        # 3) Jadwal & bentuk C4a (6-level reuse block4 di scale=1)
        net.call_log.clear()
        w_c4a = ma.MultiScaleIFNetWrapper(
            net, scale_list=ma.SCALE_C4A, block_indices=ma.BLOCK_IDX_C4A, pad_factor=ma.PAD_C4A
        )
        out_c4a = w_c4a.forward_detailed(img0, img1, timestep=0.5)
        self.assertEqual(net.call_log, [(0, 32), (1, 16), (2, 8), (3, 4), (4, 2), (4, 1)])
        self.assertEqual(tuple(out_c4a["pred"].shape), (1, 3, 40, 56))
        self.assertTrue(bool(torch.all(torch.isfinite(out_c4a["pred"])).item()))

        # 4) Jadwal & bentuk C4b (32->8->4->2->1)
        net.call_log.clear()
        w_c4b = ma.MultiScaleIFNetWrapper(
            net, scale_list=ma.SCALE_C4B, block_indices=ma.BLOCK_IDX_C4B, pad_factor=ma.PAD_C4B
        )
        out_c4b = w_c4b.forward_detailed(img0, img1, timestep=0.5)
        self.assertEqual(net.call_log, [(0, 32), (1, 8), (2, 4), (3, 2), (4, 1)])
        self.assertEqual(tuple(out_c4b["pred"].shape), (1, 3, 40, 56))
        self.assertTrue(bool(torch.all(torch.isfinite(out_c4b["pred"])).item()))

        # 5) Validasi konstruktor fail-closed
        with self.assertRaises(ValueError):
            ma.MultiScaleIFNetWrapper(net, scale_list=(16, 8, 4, 2), block_indices=(0, 1, 2, 3), pad_factor=64)
        with self.assertRaises(ValueError):
            ma.MultiScaleIFNetWrapper(net, scale_list=ma.SCALE_S10, block_indices=(1, 1, 2, 3, 4), pad_factor=128)
        with self.assertRaises(ValueError):
            ma.MultiScaleIFNetWrapper(net, scale_list=ma.SCALE_S05, block_indices=(0, 1, 2, 3, 4), pad_factor=100)

    def test_run_hflip_rife_s10_equivariance_on_asymmetric_image(self) -> None:
        h, w = 32, 48
        img_a = np.zeros((h, w, 3), dtype=np.float32)
        img_c = np.zeros((h, w, 3), dtype=np.float32)
        # Pola asimetris kuat di sisi kiri
        img_a[4:16, 2:14, 0] = 0.9
        img_c[8:20, 6:18, 2] = 0.8

        seen_inputs: list = []

        def _equivariant_runner(a: np.ndarray, c: np.ndarray, t: float = 0.5):
            seen_inputs.append((a.copy(), c.copy()))
            mask = np.linspace(0.1, 0.9, w, dtype=np.float32)[None, :].repeat(h, axis=0)
            return {
                "pred": (0.5 * a + 0.5 * c).astype(np.float32),
                "w0": a.astype(np.float32),
                "w1": c.astype(np.float32),
                "mask": mask,
            }

        out = ma.run_hflip_rife_s10(_equivariant_runner, img_a, img_c, 0.5)
        # Input yang diterima runner wajib terbalik horizontal
        self.assertTrue(np.array_equal(seen_inputs[0][0], img_a[:, ::-1, :]))
        self.assertTrue(np.array_equal(seen_inputs[0][1], img_c[:, ::-1, :]))
        # Output pasca-unflip wajib tepat kembali ke koordinat asli
        self.assertTrue(np.array_equal(out["w0"], img_a))
        self.assertTrue(np.array_equal(out["w1"], img_c))
        self.assertTrue(np.allclose(out["pred"], 0.5 * img_a + 0.5 * img_c, atol=1e-6))
        self.assertTrue(out["pred"].flags["C_CONTIGUOUS"])
        self.assertTrue(out["mask"].flags["C_CONTIGUOUS"])
        # Mask juga ikut di-unflip (kiri menjadi 0.9, kanan menjadi 0.1)
        self.assertAlmostEqual(float(out["mask"][0, 0]), 0.9, places=5)
        self.assertAlmostEqual(float(out["mask"][0, -1]), 0.1, places=5)

    def test_compute_d_onesided_oracle_injects_only_valid_side_and_preserves_clean(self) -> None:
        h, w = 24, 32
        img_a = np.full((h, w, 3), 0.8, dtype=np.float32)
        img_c = np.full((h, w, 3), 0.2, dtype=np.float32)
        base_s10 = np.full((h, w, 3), 0.5, dtype=np.float32)
        flow_ba = np.zeros((2, h, w), dtype=np.float32)
        flow_bc = np.zeros((2, h, w), dtype=np.float32)

        d0_cat_map = np.zeros((h, w), dtype=np.uint8)
        d0_cat_map[2:10, 2:10] = ma.ONE_SIDED_D0_CODE  # only_a
        d0_cat_map[2:10, 12:20] = ma.ONE_SIDED_D0_CODE  # only_c
        d0_cat_map[14:20, 4:12] = 6  # straight_near_midpoint (bukan one_sided)

        valid_a = np.zeros((h, w), dtype=bool)
        valid_c = np.zeros((h, w), dtype=bool)
        valid_a[2:10, 2:10] = True
        valid_c[2:10, 12:20] = True

        res = ma.compute_d_onesided_oracle(img_a, img_c, base_s10, flow_ba, flow_bc, d0_cat_map, valid_a, valid_c)
        self.assertEqual(res["n_one_sided_px"], 128)
        self.assertEqual(res["n_only_a_px"], 64)
        self.assertEqual(res["n_only_c_px"], 64)
        self.assertTrue(np.allclose(res["pred"][2:10, 2:10], 0.8, atol=1e-6))
        self.assertTrue(np.allclose(res["pred"][2:10, 12:20], 0.2, atol=1e-6))

        outside = ~res["one_sided_mask"]
        self.assertTrue(np.array_equal(res["pred"][outside], base_s10[outside]))

    def test_build_and_lock_retry48_manifest_real_files(self) -> None:
        diag_csv = REPO_ROOT / dm_v3.DEFAULT_DIAG_MANIFEST_REL
        splits = dm_v3.load_dev56_and_locked_splits(diag_csv, filter_out_g2_from_source=True)
        hold24_cids = {r["clip_id"] for r in splits["hold24"]}
        cal32_cids = {r["clip_id"] for r in splits["cal32"]}

        with tempfile.TemporaryDirectory() as tmp:
            out_csv = Path(tmp) / "retry48_locked_manifest.csv"
            res = ma.build_and_lock_retry48_manifest(
                REPO_ROOT,
                splits["hold24"],
                out_csv,
                cal32_rows=splits["cal32"],
                seed=42,
            )
            self.assertTrue(out_csv.is_file())
            self.assertEqual(res["n_rows"], 48)
            self.assertEqual(res["n_unique_clips"], 48)
            self.assertEqual(res["pilot_alpha_count"], 300)
            self.assertGreater(res["n_with_pilot_alpha"], 0)

            disk_sha = hashlib.sha256(out_csv.read_bytes()).hexdigest()
            self.assertEqual(res["manifest_sha256"], disk_sha)

            sel_cids = {r["clip_id"] for r in res["rows"]}
            self.assertEqual(len(sel_cids), 48)
            self.assertEqual(len(sel_cids & hold24_cids), 0)
            self.assertEqual(len(sel_cids & cal32_cids), 0)

            for sg in dm_v3.DEV_HOLD_SERIES:
                self.assertEqual(res["per_series_counts"][sg]["total"], 16)
                self.assertEqual(res["per_series_counts"][sg]["good_control"], 2)
                self.assertEqual(res["per_series_counts"][sg]["diagnosis_case"], 14)
                self.assertTrue(math.isfinite(res["core_flow_summary"]["retry48_by_series_median"][sg]))
                self.assertTrue(math.isfinite(res["core_flow_summary"]["hold24_by_series_median"][sg]))

    def test_build_and_lock_retry48_manifest_bom_clip_exclusion_and_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            train_csv = tmp_p / "train_bom.csv"
            pilot_csv = tmp_p / "pilot300.csv"
            out_csv = tmp_p / "retry48.csv"

            fieldnames = [
                "triplet_id",
                "clip_id",
                "Series_Group_ID",
                "rel_A",
                "core_flow_p50_ab",
                "core_flow_p50_bc",
            ]
            # Buat 18 clip unik per seri + 2 triplet ganda per clip + 1 clip hold24 yang punya 2 triplet berbeda
            rows = []
            hold24_rows = []
            pilot_tids = []
            for sg in dm_v3.DEV_HOLD_SERIES:
                # Clip milik hold24 (triplet T_HOLD_0 di hold24, T_HOLD_1 di train tapi clip_id sama -> wajib dibuang!)
                hc = f"{sg}_CLIP_HOLD"
                hold24_rows.append(
                    {
                        "triplet_id": f"{hc}_T0",
                        "clip_id": hc,
                        "Series_Group_ID": sg,
                        "core_flow_p50_ab": "80.0",
                        "core_flow_p50_bc": "80.0",
                        "diag_role": "diagnosis_case",
                    }
                )
                rows.append(
                    {
                        "triplet_id": f"{hc}_T1",
                        "clip_id": hc,
                        "Series_Group_ID": sg,
                        "rel_A": f"train/{sg}/{hc}/a.webp",
                        "core_flow_p50_ab": "99.0",
                        "core_flow_p50_bc": "99.0",
                    }
                )
                for i in range(18):
                    cid = f"{sg}_C{i:02d}"
                    for dup in range(2):
                        tid = f"{cid}_T{dup}"
                        rows.append(
                            {
                                "triplet_id": tid,
                                "clip_id": cid,
                                "Series_Group_ID": sg,
                                "rel_A": f"train/{sg}/{cid}/a.webp",
                                "core_flow_p50_ab": str(10.0 + i * 3.0 + dup),
                                "core_flow_p50_bc": str(10.0 + i * 3.0 + dup),
                            }
                        )
                        if dup == 0 and i >= 4:
                            pilot_tids.append(tid)

            # Tulis dengan UTF-8 BOM (`utf-8-sig`)
            with train_csv.open("w", encoding="utf-8-sig", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=fieldnames)
                w.writeheader()
                w.writerows(rows)

            with pilot_csv.open("w", encoding="utf-8-sig", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["triplet_id"])
                w.writeheader()
                for tid in pilot_tids:
                    w.writerow({"triplet_id": tid})

            # Sukses dengan expected_pilot300_count sesuai fixture
            res = ma.build_and_lock_retry48_manifest(
                tmp_p,
                hold24_rows,
                out_csv,
                train_manifest_path=train_csv,
                pilot300_manifest_path=pilot_csv,
                seed=42,
                expected_pilot300_count=len(pilot_tids),
            )
            self.assertEqual(res["n_rows"], 48)
            self.assertEqual(res["n_unique_clips"], 48)
            # Pastikan clip_id hold24 (meski triplet_id berbeda _T1!) tidak pernah masuk
            sel_cids = {r["clip_id"] for r in res["rows"]}
            for sg in dm_v3.DEV_HOLD_SERIES:
                self.assertNotIn(f"{sg}_CLIP_HOLD", sel_cids)

            # Fail-closed: expected_pilot300_count tidak cocok (300 vs len(pilot_tids))
            with self.assertRaises(ValueError):
                ma.build_and_lock_retry48_manifest(
                    tmp_p,
                    hold24_rows,
                    out_csv,
                    train_manifest_path=train_csv,
                    pilot300_manifest_path=pilot_csv,
                    expected_pilot300_count=300,
                )

            # Fail-closed: pilot300 hilang
            with self.assertRaises(FileNotFoundError):
                ma.build_and_lock_retry48_manifest(
                    tmp_p,
                    hold24_rows,
                    out_csv,
                    train_manifest_path=train_csv,
                    pilot300_manifest_path=tmp_p / "missing_pilot.csv",
                )

            # Fail-closed: kontaminasi seri Val/Test
            bad_train = tmp_p / "bad_train.csv"
            bad_rows = list(rows) + [
                {
                    "triplet_id": "BAD_T0",
                    "clip_id": "BAD_C0",
                    "Series_Group_ID": "CHAINSAW_MAN",
                    "rel_A": "val_1080p/CHAINSAW_MAN/a.webp",
                    "core_flow_p50_ab": "20.0",
                    "core_flow_p50_bc": "20.0",
                }
            ]
            with bad_train.open("w", encoding="utf-8-sig", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=fieldnames)
                w.writeheader()
                w.writerows(bad_rows)
            with self.assertRaises(ValueError):
                ma.build_and_lock_retry48_manifest(
                    tmp_p,
                    hold24_rows,
                    out_csv,
                    train_manifest_path=bad_train,
                    pilot300_manifest_path=pilot_csv,
                    expected_pilot300_count=len(pilot_tids),
                )

    def test_build_v4_models_and_run_multiscale_arms_dry_run_mock(self) -> None:
        models = ma.build_precheck_v4_models(dry_run_mock=True)
        for k in ("rife_s10_fn", "rife_s05_fn", "rife_c4a_fn", "rife_c4b_fn", "raft_flow_fn", "lpips_spatial_fn"):
            self.assertIn(k, models)

        # Bungkus counter untuk memverifikasi tepat 5 pass RIFE dan tepat 5 pass RAFT
        counts = {"rife": 0, "raft": 0}
        wrapped = dict(models)
        for rk in ("rife_s10_fn", "rife_s05_fn", "rife_c4a_fn", "rife_c4b_fn"):
            orig_fn = models[rk]

            def _make_counted(fn):
                def _c(*args, **kwargs):
                    counts["rife"] += 1
                    return fn(*args, **kwargs)

                return _c

            wrapped[rk] = _make_counted(orig_fn)

        orig_raft = models["raft_flow_fn"]

        def _counted_raft(*args, **kwargs):
            counts["raft"] += 1
            return orig_raft(*args, **kwargs)

        wrapped["raft_flow_fn"] = _counted_raft

        sample = {
            "triplet_id": "CLIP_0017_S1_F0022_0023_0024",
            "clip_id": "CLIP_0017",
            "Series_Group_ID": "AKUDAMA_DRIVE",
            "dev_split": "cal32",
            "core_flow_p50_ab": "73.5",
            "core_flow_p50_bc": "114.1",
        }
        out = ma.run_multiscale_arms_on_sample(sample, wrapped, dry_run_mock=True)

        self.assertEqual(counts["rife"], 5)
        self.assertEqual(counts["raft"], 5)
        self.assertAlmostEqual(out["core_flow_ref"], 93.8, places=4)
        self.assertEqual(set(out["branches"].keys()), {"s10", "s05", "C4a", "C4b", "s10_hflip"})
        for bname, bdict in out["branches"].items():
            self.assertEqual(set(bdict.keys()), {"pred", "w0", "w1"})
            self.assertEqual(bdict["pred"].shape, out["gt"].shape)
            self.assertTrue(bool(np.all(np.isfinite(bdict["pred"]))), f"{bname} non-finite")

        # Pastikan cabang mock benar-benar berbeda nyata
        self.assertFalse(np.array_equal(out["branches"]["s10"]["pred"], out["branches"]["s05"]["pred"]))
        self.assertFalse(np.array_equal(out["branches"]["s05"]["pred"], out["branches"]["C4a"]["pred"]))
        self.assertFalse(np.array_equal(out["branches"]["C4a"]["pred"], out["branches"]["C4b"]["pred"]))

        self.assertIn("d_onesided", out)
        self.assertEqual(out["d_onesided"]["pred"].shape, out["gt"].shape)
        self.assertTrue(np.array_equal(out["flow_miss_mask"], np.isin(out["d0_cat_map"], dm_v3.FLOW_MISS_D0_CODES)))

        # Tolak keras baris G2
        with self.assertRaises(ValueError):
            ma.run_multiscale_arms_on_sample(dict(sample, Series_Group_ID="VIVY"), wrapped, dry_run_mock=True)

    def test_phase1_does_not_call_extra_branches(self) -> None:
        models = ma.build_precheck_v4_models(dry_run_mock=True)
        counts = {"s10": 0, "raft": 0}

        def _forbidden(name: str):
            def _fn(*args, **kwargs):
                raise AssertionError(f"Fase 1 dilarang memanggil {name}")

            return _fn

        orig_s10 = models["rife_s10_fn"]
        orig_raft = models["raft_flow_fn"]

        def _counted_s10(*args, **kwargs):
            counts["s10"] += 1
            return orig_s10(*args, **kwargs)

        def _counted_raft(*args, **kwargs):
            counts["raft"] += 1
            return orig_raft(*args, **kwargs)

        phase1_models = dict(models)
        phase1_models["rife_s10_fn"] = _counted_s10
        phase1_models["raft_flow_fn"] = _counted_raft
        phase1_models["rife_s05_fn"] = _forbidden("rife_s05_fn")
        phase1_models["rife_c4a_fn"] = _forbidden("rife_c4a_fn")
        phase1_models["rife_c4b_fn"] = _forbidden("rife_c4b_fn")

        sample = {
            "triplet_id": "CLIP_3934_S2_F0034_0036_0038",
            "clip_id": "CLIP_3934",
            "Series_Group_ID": "NARUTO_GROUP",
            "dev_split": "retry48",
            "core_flow_p50_ab": "42.0",
            "core_flow_p50_bc": "46.0",
        }
        p1 = ma.compute_frozen_d0_phase1_on_sample(sample, phase1_models, dry_run_mock=True)
        self.assertEqual(counts["s10"], 1)
        self.assertEqual(counts["raft"], 5)
        self.assertEqual(p1["triplet_id"], sample["triplet_id"])
        self.assertEqual(p1["clip_id"], sample["clip_id"])
        self.assertAlmostEqual(p1["core_flow_ref"], 44.0, places=5)
        self.assertEqual(set(p1["s10"].keys()), {"pred", "w0", "w1"})

    def test_save_and_load_frozen_d0_artifact_roundtrip_and_fail_closed(self) -> None:
        models = ma.build_precheck_v4_models(dry_run_mock=True)
        sample = {
            "triplet_id": "CLIP_3934_S2_F0034_0036_0038",
            "clip_id": "CLIP_3934",
            "Series_Group_ID": "NARUTO_GROUP",
            "dev_split": "retry48",
            "core_flow_p50_ab": "42.0",
            "core_flow_p50_bc": "46.0",
        }
        p1 = ma.compute_frozen_d0_phase1_on_sample(sample, models, dry_run_mock=True)

        with tempfile.TemporaryDirectory() as tmp:
            npz_path = Path(tmp) / "d0_cache" / "CLIP_3934_S2_F0034_0036_0038.npz"
            saved = ma.save_frozen_d0_artifact(p1, npz_path)
            self.assertTrue(npz_path.is_file())
            self.assertEqual(saved["artifact_path"], str(npz_path))
            self.assertEqual(saved["artifact_sha256"], hashlib.sha256(npz_path.read_bytes()).hexdigest())
            self.assertEqual(saved["triplet_id"], sample["triplet_id"])
            self.assertEqual(saved["clip_id"], sample["clip_id"])

            loaded = ma.load_frozen_d0_artifact(
                npz_path,
                expected_sha256=saved["artifact_sha256"],
                expected_triplet_id=sample["triplet_id"],
                expected_clip_id=sample["clip_id"],
            )
            self.assertTrue(np.array_equal(loaded["base_s10"], p1["base_s10"]))
            self.assertTrue(np.array_equal(loaded["w0_s10"], p1["s10"]["w0"]))
            self.assertTrue(np.array_equal(loaded["w1_s10"], p1["s10"]["w1"]))
            self.assertTrue(np.array_equal(loaded["base_lpips_map"], p1["base_lpips_map"]))
            self.assertTrue(np.array_equal(loaded["damaged_mask"], p1["damaged_mask"]))
            self.assertTrue(np.array_equal(loaded["flow_miss_mask"], p1["flow_miss_mask"]))
            self.assertTrue(np.array_equal(loaded["clean_mask"], p1["clean_mask"]))
            self.assertTrue(np.array_equal(loaded["d0_cat_map"], p1["d0_cat_map"]))
            self.assertTrue(np.array_equal(loaded["d_onesided"]["pred"], p1["d_onesided"]["pred"]))
            self.assertEqual(loaded["d_onesided"]["n_one_sided_px"], p1["d_onesided"]["n_one_sided_px"])
            self.assertAlmostEqual(loaded["motion_mag_px"], p1["motion_mag_px"], places=5)
            self.assertEqual(loaded["motion_bucket"], p1["motion_bucket"])

            # Fail-closed: SHA mismatch
            with self.assertRaises(ValueError):
                ma.load_frozen_d0_artifact(
                    npz_path,
                    expected_sha256="0" * 64,
                    expected_triplet_id=sample["triplet_id"],
                    expected_clip_id=sample["clip_id"],
                )
            # Fail-closed: triplet_id mismatch
            with self.assertRaises(ValueError):
                ma.load_frozen_d0_artifact(
                    npz_path,
                    expected_sha256=saved["artifact_sha256"],
                    expected_triplet_id="WRONG_TID",
                    expected_clip_id=sample["clip_id"],
                )
            # Fail-closed: clip_id mismatch
            with self.assertRaises(ValueError):
                ma.load_frozen_d0_artifact(
                    npz_path,
                    expected_sha256=saved["artifact_sha256"],
                    expected_triplet_id=sample["triplet_id"],
                    expected_clip_id="WRONG_CID",
                )
            # Fail-closed: berkas hilang
            with self.assertRaises(FileNotFoundError):
                ma.load_frozen_d0_artifact(
                    Path(tmp) / "missing.npz",
                    expected_sha256=saved["artifact_sha256"],
                    expected_triplet_id=sample["triplet_id"],
                )

    def test_run_multiscale_arms_from_frozen_d0_no_raft_and_exact_parity(self) -> None:
        models = ma.build_precheck_v4_models(dry_run_mock=True)
        sample = {
            "triplet_id": "CLIP_4230_S2_F0020_0022_0024",
            "clip_id": "CLIP_4230",
            "Series_Group_ID": "SOLO_LEVELING",
            "dev_split": "retry48",
            "core_flow_p50_ab": "30.0",
            "core_flow_p50_bc": "34.0",
        }
        ref_full = ma.run_multiscale_arms_on_sample(sample, models, dry_run_mock=True)
        p1 = ma.compute_frozen_d0_phase1_on_sample(sample, models, dry_run_mock=True)

        with tempfile.TemporaryDirectory() as tmp:
            npz_path = Path(tmp) / "p1.npz"
            saved = ma.save_frozen_d0_artifact(p1, npz_path)
            frozen_d0 = ma.load_frozen_d0_artifact(
                npz_path,
                expected_sha256=saved["artifact_sha256"],
                expected_triplet_id=sample["triplet_id"],
                expected_clip_id=sample["clip_id"],
            )

            phase2_counts = {"rife": 0}
            p2_models = dict(models)

            def _forbidden(name: str):
                def _fn(*args, **kwargs):
                    raise AssertionError(f"Fase 2 dilarang memanggil {name}")

                return _fn

            p2_models["raft_flow_fn"] = _forbidden("raft_flow_fn")
            p2_models["lpips_spatial_fn"] = _forbidden("lpips_spatial_fn")
            for rk in ("rife_s10_fn", "rife_s05_fn", "rife_c4a_fn", "rife_c4b_fn"):
                orig_fn = models[rk]

                def _make_c(fn):
                    def _c(*args, **kwargs):
                        phase2_counts["rife"] += 1
                        return fn(*args, **kwargs)

                    return _c

                p2_models[rk] = _make_c(orig_fn)

            out_p2 = ma.run_multiscale_arms_from_frozen_d0(sample, p2_models, frozen_d0, dry_run_mock=True)
            # Tepat 4 pass cabang tambahan (s05, C4a, C4b, s10_hflip), 0 RAFT, 0 recompute D0/LPIPS
            self.assertEqual(phase2_counts["rife"], 4)

            for key in ("base_s10", "base_lpips_map", "damaged_mask", "flow_miss_mask", "clean_mask", "d0_cat_map"):
                self.assertTrue(np.array_equal(out_p2[key], ref_full[key]), f"Mismatch pada {key}")
            for bname in ("s10", "s05", "C4a", "C4b", "s10_hflip"):
                for sub in ("pred", "w0", "w1"):
                    self.assertTrue(
                        np.array_equal(out_p2["branches"][bname][sub], ref_full["branches"][bname][sub]),
                        f"Mismatch pada branches[{bname}][{sub}]",
                    )
            self.assertTrue(np.array_equal(out_p2["d_onesided"]["pred"], ref_full["d_onesided"]["pred"]))

            # Fail-closed saat triplet_id / clip_id tidak cocok dengan frozen_d0
            with self.assertRaises(ValueError):
                ma.run_multiscale_arms_from_frozen_d0(
                    dict(sample, triplet_id="OTHER_TID"), p2_models, frozen_d0, dry_run_mock=True
                )
            with self.assertRaises(ValueError):
                ma.run_multiscale_arms_from_frozen_d0(
                    dict(sample, clip_id="OTHER_CID"), p2_models, frozen_d0, dry_run_mock=True
                )


if __name__ == "__main__":
    unittest.main()
