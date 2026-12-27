#!/usr/bin/env python3
"""Suite QA offline CPU untuk `scripts/diag_rife_anime_anatomy.py` (Paket #280 Rev 5, Workflow #21)."""

from __future__ import annotations

import ast
import csv
import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import scripts.diag_rife_anime_anatomy as diag


class TestGuardrailsAndSelection(unittest.TestCase):
    def test_no_torch_on_import_and_no_assert(self):
        # Cek AST bebas dari statement assert
        src = (PROJECT_ROOT / "scripts" / "diag_rife_anime_anatomy.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        n_assert = sum(isinstance(n, ast.Assert) for n in ast.walk(tree))
        self.assertEqual(n_assert, 0)
        # Cek konstanta terkunci hadir lengkap
        th = diag.locked_thresholds_dict()
        self.assertEqual(th["DAMAGED_LPIPS_THRESH"], 0.35)
        self.assertEqual(th["SEVERE_DAMAGED_LPIPS_THRESH"], 0.50)
        self.assertEqual(th["RECOVERED_REL_DROP"], 0.20)
        self.assertEqual(th["MATRIX_RECOVERY_MIN"], 0.10)
        self.assertEqual(th["MATRIX_CI95_LO_MIN"], 0.05)

    def test_train_only_guard_rejects_val_test_showcase(self):
        good = {
            "triplet_id": "CLIP_0001_S2_F0010_0012_0014",
            "clip_id": "CLIP_0001",
            "Series_Group_ID": "AKUDAMA_DRIVE",
            "rel_A": "train/AKUDAMA_DRIVE/CLIP_0001/a.png",
            "rel_B": "train/AKUDAMA_DRIVE/CLIP_0001/b.png",
            "rel_C": "train/AKUDAMA_DRIVE/CLIP_0001/c.png",
        }
        diag.validate_train_only_rows([good])

        # Seri Val ditolak
        for bad_sg in ("CHAINSAW_MAN", "FIRE_FORCE", "TOKYO_GHOUL", "BLACK_CLOVER", "UNKNOWN_ANIME"):
            with self.assertRaises(ValueError):
                diag.validate_train_only_rows([{**good, "Series_Group_ID": bad_sg}])

        # Path Val / showcase / CLIP demo Val / traversal ditolak meski Series_Group_ID dipalsukan (#459)
        for bad_rel in ("val_1080p_v3/a.png", "test_1080p_v3/a.png", "showcase/clip.png", "train/CLIP_0513_a.png", "../CHAINSAW_MAN/a.png"):
            with self.assertRaises(ValueError):
                diag.validate_train_only_rows([{**good, "rel_A": bad_rel}])

        # video_path Val / traversal ditolak di validate_train_only_rows & resolve_source_clip_path (#459)
        for bad_vp in (
            "02_CLIPS_APPROVED/clips/CHAINSAW_MAN/CLIP_0513.mp4",
            "02_CLIPS_APPROVED/clips/AKUDAMA_DRIVE/../../val_1080p/a.mp4",
            "../external/video.mp4",
        ):
            with self.assertRaises(ValueError):
                diag.validate_train_only_rows([{**good, "video_path": bad_vp}])

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "02_CLIPS_APPROVED" / "clips" / "AKUDAMA_DRIVE").mkdir(parents=True)
            (root / "02_CLIPS_APPROVED" / "clips" / "CHAINSAW_MAN").mkdir(parents=True)
            val_clip = root / "02_CLIPS_APPROVED" / "clips" / "CHAINSAW_MAN" / "CLIP_9999.mp4"
            val_clip.write_bytes(b"fake")
            ext_clip = root / "outside.mp4"
            ext_clip.write_bytes(b"fake")
            other_same_series = root / "02_CLIPS_APPROVED" / "clips" / "AKUDAMA_DRIVE" / "CLIP_0002.mp4"
            other_same_series.write_bytes(b"fake")
            with self.assertRaises(ValueError):
                diag.resolve_source_clip_path(
                    root,
                    {"Series_Group_ID": "AKUDAMA_DRIVE", "clip_id": "CLIP_0001", "video_path": str(val_clip)},
                )
            with self.assertRaises(ValueError):
                diag.resolve_source_clip_path(
                    root,
                    {"Series_Group_ID": "AKUDAMA_DRIVE", "clip_id": "CLIP_0001", "video_path": str(ext_clip)},
                )
            # #487: klip lain dalam seri Train yang sama wajib ditolak bila stem != clip_id
            with self.assertRaises(ValueError):
                diag.resolve_source_clip_path(
                    root,
                    {"Series_Group_ID": "AKUDAMA_DRIVE", "clip_id": "CLIP_0001", "video_path": str(other_same_series)},
                )
            with self.assertRaises(ValueError):
                diag.resolve_source_clip_path(
                    root,
                    {"Series_Group_ID": "AKUDAMA_DRIVE", "clip_id": "../CHAINSAW_MAN/CLIP_9999"},
                )

        # Alpha Val & path keluar dari _alpha root ditolak untuk D1 (#504)
        with self.assertRaises(ValueError):
            diag.assert_train_only_alpha_path(Path("08_VISUAL_COMPARISON/V3_PILOT_NOBG_FT/prep/val_alphas/a.png"))
        diag.assert_train_only_alpha_path(Path("05_PATCHES_V3_NOBG/_alpha/train/AKUDAMA_DRIVE/a.png"))
        with tempfile.TemporaryDirectory() as td_al:
            al_root = Path(td_al) / "05_PATCHES_V3_NOBG" / "_alpha"
            al_root.mkdir(parents=True)
            outside_al = Path(td_al) / "outside_alpha.png"
            outside_al.write_bytes(b"fake")
            with self.assertRaises(ValueError):
                diag.assert_train_only_alpha_path(outside_al, allowed_alpha_root=al_root)
            with self.assertRaises(ValueError):
                diag.expected_train_alpha_path(
                    Path(td_al) / "05_PATCHES_V3_NOBG",
                    {"Series_Group_ID": "..", "clip_id": "outside", "triplet_id": "T1"},
                )

    def test_balanced_deterministic_selection_10_series(self):
        rows = []
        for s_idx, sg in enumerate(sorted(diag.TRAIN_V3_SERIES)):
            for k in range(10):
                rows.append(
                    {
                        "triplet_id": f"T_{s_idx}_{k:02d}",
                        "clip_id": f"CLIP_{s_idx}_{k:02d}",
                        "Series_Group_ID": sg,
                        "core_flow_p50_ab": str(5.0 + k * 8.0),
                        "core_flow_p50_bc": str(5.0 + k * 8.0),
                        "rel_A": f"train/{sg}/a_{k}.png",
                        "rel_B": f"train/{sg}/b_{k}.png",
                        "rel_C": f"train/{sg}/c_{k}.png",
                    }
                )
        sel1 = diag.select_train_diagnosis_manifest(rows, target_n=60, n_good_controls=10, seed=42)
        sel2 = diag.select_train_diagnosis_manifest(rows, target_n=60, n_good_controls=10, seed=42)
        self.assertEqual([r["triplet_id"] for r in sel1], [r["triplet_id"] for r in sel2])
        self.assertEqual(len(sel1), 60)
        counts_by_series = {}
        for r in sel1:
            counts_by_series[r["Series_Group_ID"]] = counts_by_series.get(r["Series_Group_ID"], 0) + 1
        self.assertEqual(len(counts_by_series), 10)
        self.assertTrue(all(v == 6 for v in counts_by_series.values()))
        self.assertEqual(sum(1 for r in sel1 if r["diag_role"] == "good_control"), 10)


class TestD0PartitionAndD1Halo(unittest.TestCase):
    def test_d0_exclusive_100_percent_partition_and_denominator_exclusion(self):
        h, w = 12, 10
        damaged = np.zeros((h, w), dtype=bool)
        damaged[:10, :] = True  # 100 piksel rusak, 20 piksel bersih

        fb_inc = np.zeros((h, w), dtype=bool)
        fb_inc[0:2, :] = True  # 20 px -> unknown_fb_inconsistent

        flow_ac = np.zeros((2, h, w), dtype=np.float32)
        flow_ac[0, :, :] = 20.0  # gerak lurus 20 px ke kanan
        flow_ab = np.zeros((2, h, w), dtype=np.float32)
        flow_ab[0, 2:4, :] = 4.0   # alpha=0.2 -> straight_non_midpoint (20 px)
        flow_ab[0, 4:6, :] = 10.0  # alpha=0.5 -> straight_near_midpoint_rife_miss (20 px)
        flow_ab[0, 6:8, :] = 10.0
        flow_ab[1, 6:8, :] = 10.0  # perp=10 > 4 -> curved_or_pose (20 px)

        photo_err = np.full((h, w), 0.02, dtype=np.float32)
        photo_err[8:10, :] = 0.50  # > 0.12 -> no_matching_source (20 px)

        # Kasus normal (bukan hard cut / held): uji semua 8 kategori eksklusif (#472/#475)
        res = diag.classify_d0_exclusive(damaged, False, fb_inc, flow_ac, flow_ab, photo_err)
        self.assertEqual(res["n_damaged"], 100)
        self.assertEqual(res["n_interpolable_damaged"], 100)
        self.assertEqual(sum(res["counts"].values()), 100)
        self.assertAlmostEqual(sum(res["shares_all"].values()), 1.0, places=6)
        self.assertEqual(res["counts"]["hard_cut_or_held"], 0)
        self.assertEqual(res["counts"]["one_sided_valid_source"], 0)
        self.assertEqual(res["counts"]["both_sides_failed_no_raft_match"], 0)
        self.assertEqual(res["counts"]["unknown_fb_inconsistent"], 20)
        self.assertEqual(res["counts"]["straight_non_midpoint"], 20)
        self.assertEqual(res["counts"]["straight_near_midpoint_rife_miss"], 20)
        self.assertEqual(res["counts"]["curved_or_pose"], 20)
        self.assertEqual(res["counts"]["no_matching_source"], 20)

        # Uji split eksplisit 2a / 2b / 2c (#472/#475):
        # valid_a & ~valid_c dengan match_a=True -> 2a (one_sided_valid_source)
        # valid_a & ~valid_c dengan match_a=False & match_c=True (hanya sisi tak valid cocok!) -> 2c (bukan 2a!)
        # ~valid_a & ~valid_c dengan ~match_a & ~match_c -> 2b (both_sides_failed_no_raft_match)
        va = np.ones((h, w), dtype=bool)
        vc = np.ones((h, w), dtype=bool)
        eba = np.full((h, w), 0.02, dtype=np.float32)
        ebc = np.full((h, w), 0.02, dtype=np.float32)
        vc[0, :5] = False  # 5 px -> 2a (va=True & match_a=True)
        vc[0, 5:] = False
        eba[0, 5:] = 0.50  # 5 px -> va=True tapi match_a=False (ebc masih 0.02 pada sisi tak valid) -> wajib 2c!
        va[1, :] = False
        vc[1, :] = False
        eba[1, :] = 0.50
        ebc[1, :] = 0.50  # 10 px -> 2b (both_sides_failed_no_raft_match)
        eba[8:10, :] = 0.50
        ebc[8:10, :] = 0.50  # 20 px -> 5 (no_matching_source)
        res_split = diag.classify_d0_exclusive(
            damaged, False, ~(va & vc), flow_ac, flow_ab, np.minimum(eba, ebc),
            valid_a=va, valid_c=vc, err_ba=eba, err_bc=ebc,
        )
        self.assertEqual(sum(res_split["counts"].values()), 100)
        self.assertEqual(res_split["counts"]["one_sided_valid_source"], 5)
        self.assertEqual(res_split["counts"]["unknown_fb_inconsistent"], 5)
        self.assertEqual(res_split["counts"]["both_sides_failed_no_raft_match"], 10)
        self.assertEqual(res_split["counts"]["no_matching_source"], 20)

        # Kasus hard_cut_or_held=True -> seluruh piksel rusak masuk kategori (1) & keluar dari penyebut
        res_cut = diag.classify_d0_exclusive(damaged, True, fb_inc, flow_ac, flow_ab, photo_err)
        self.assertEqual(res_cut["counts"]["hard_cut_or_held"], 100)
        self.assertEqual(res_cut["n_interpolable_damaged"], 0)
        self.assertEqual(sum(res_cut["counts"].values()), 100)

    def test_in_bounds_oob_rejects_clamped_border_match_and_p0_hard_cut_detector(self):
        """Regresi #482 (out-of-bounds error = inf) & #477 (HardCutDetector P0 + telemetri legacy)."""
        h, w = 16, 16
        # Frame identik (tepi terklem akan punya error 0 bila tidak ada cek in_bounds!)
        img = np.full((h, w, 3), 0.4, dtype=np.float32)
        flow_ba = np.zeros((2, h, w), dtype=np.float32)
        flow_bc = np.zeros((2, h, w), dtype=np.float32)
        flow_ba[0, 0:4, 0:4] = -50.0  # keluar batas kiri di A
        flow_bc[0, 0:4, 0:4] = +50.0  # keluar batas kanan di C
        pe = diag.compute_grid_b_photo_errors(img, img, img, flow_ba, flow_bc)
        self.assertFalse(bool(np.any(pe["in_bounds_a"][0:4, 0:4])))
        self.assertFalse(bool(np.any(pe["in_bounds_c"][0:4, 0:4])))
        self.assertTrue(bool(np.all(np.isinf(pe["err_ba"][0:4, 0:4]))))
        self.assertTrue(bool(np.all(np.isinf(pe["err_bc"][0:4, 0:4]))))
        self.assertTrue(bool(np.all(np.isinf(pe["photo_err_min"][0:4, 0:4]))))

        # Pada D0: piksel oob kedua sisi -> both_sides_failed_no_raft_match (2b), t_map = 0.5
        dmg = np.zeros((h, w), dtype=bool)
        dmg[0:4, 0:4] = True
        zero_fl = np.zeros((2, h, w), dtype=np.float32)
        d0 = diag.compute_grid_b_d0_and_tmap(
            dmg, False, flow_ba, zero_fl, flow_bc, zero_fl, pe["photo_err_min"],
            err_ba=pe["err_ba"], err_bc=pe["err_bc"], in_bounds_a=pe["in_bounds_a"], in_bounds_c=pe["in_bounds_c"],
        )
        self.assertEqual(d0["counts"]["both_sides_failed_no_raft_match"], 16)
        self.assertTrue(np.allclose(d0["t_map"][0:4, 0:4], 0.5))

        # #477 & #486: HardCutDetector P0 aktif (triplet_3frame_context & contiguous_adjacent_window)
        fa = np.zeros((32, 32, 3), dtype=np.float32)
        fb = np.full((32, 32, 3), 0.5, dtype=np.float32)
        fc = np.ones((32, 32, 3), dtype=np.float32)
        cut = diag.detect_hard_cut_or_held(fa, fb, fc)
        self.assertIn("legacy_is_hard_cut", cut)
        self.assertIn("p0_cut_reason", cut)
        self.assertIn("hist_corr_ac", cut)
        self.assertEqual(cut["cut_check_mode"], "triplet_3frame_context")
        self.assertEqual(cut["n_adjacent_pairs_checked"], 2)
        self.assertTrue(cut["is_hard_cut"])
        self.assertTrue(cut["is_hard_cut_or_held"])

        # #486: mode contiguous_adjacent_window pada step=2 (idx 10..14) menangkap cut sela di batas 10->11
        dark = np.zeros((32, 32, 3), dtype=np.uint8)
        bright = np.full((32, 32, 3), 240, dtype=np.uint8)
        win = {9: dark, 10: dark, 11: bright, 12: bright, 13: bright, 14: bright, 15: bright}
        cut_win = diag.detect_hard_cut_or_held(
            dark.astype(np.float32) / 255.0,
            bright.astype(np.float32) / 255.0,
            bright.astype(np.float32) / 255.0,
            adjacent_frames_u8=win,
            idx_a=10,
            idx_c=14,
        )
        self.assertEqual(cut_win["cut_check_mode"], "contiguous_adjacent_window")
        self.assertEqual(cut_win["n_adjacent_pairs_checked"], 4)
        self.assertTrue(cut_win["is_hard_cut"])
        self.assertIn(10, cut_win["cut_boundary_indices"])

    def test_halo_ring_8_32_disjoint_and_mask_oracle(self):
        alpha = np.zeros((128, 128), dtype=np.float32)
        alpha[56:72, 56:72] = 1.0
        char_m, halo_m, far_m = diag.build_halo_and_far_bg_masks(alpha)
        self.assertTrue(np.any(char_m) and np.any(halo_m) and np.any(far_m))
        self.assertFalse(np.any(char_m & halo_m))
        self.assertFalse(np.any(halo_m & far_m))
        self.assertFalse(np.any(char_m & far_m))

        # Mask oracle harus memilih W0 sempurna saat GT == W0
        rng = np.random.default_rng(7)
        w0 = rng.random((32, 32, 3), dtype=np.float32)
        w1 = rng.random((32, 32, 3), dtype=np.float32)
        oracle = diag.compute_mask_oracle_pred(w0, w1, w0)
        self.assertLess(float(np.max(np.abs(oracle - w0))), 1e-5)


class TestSpatialTimestepWrapper(unittest.TestCase):
    def test_spatial_t_wrapper_matches_scalar_and_accepts_2d_map(self):
        import torch
        import torch.nn as nn

        class _DummyBlock(nn.Module):
            def __init__(self, in_c: int):
                super().__init__()
                self.conv0 = nn.Conv2d(in_c, 8, 3, 1, 1)
                self.convblock = nn.Identity()
                self.lastconv = nn.Conv2d(8, 13, 3, 1, 1)
                nn.init.zeros_(self.lastconv.weight)
                nn.init.zeros_(self.lastconv.bias)

            def forward(self, x, flow=None, scale=1):
                inp = torch.cat((x, flow), dim=1) if flow is not None else x
                tmp = self.lastconv(self.convblock(self.conv0(inp)))
                return tmp[:, :4], tmp[:, 4:5], tmp[:, 5:]

        class _DummyIFNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.encode = nn.Conv2d(3, 4, 3, 1, 1)
                self.block0 = _DummyBlock(3 + 3 + 4 + 4 + 1)
                self.block1 = _DummyBlock(3 + 3 + 4 + 4 + 1 + 1 + 8 + 4)
                self.block2 = _DummyBlock(3 + 3 + 4 + 4 + 1 + 1 + 8 + 4)
                self.block3 = _DummyBlock(3 + 3 + 4 + 4 + 1 + 1 + 8 + 4)
                self.block4 = _DummyBlock(3 + 3 + 4 + 4 + 1 + 1 + 8 + 4)

        torch.manual_seed(0)
        net = _DummyIFNet().eval()
        wrapper = diag.SpatialTimestepIFNetWrapper(net, scale_list=(1, 1, 1, 1, 1), pad_factor=16)
        a = torch.rand(1, 3, 24, 30)
        c = torch.rand(1, 3, 24, 30)

        out_scalar = wrapper.forward_detailed(a, c, timestep=0.5)
        t_map = torch.full((1, 1, 24, 30), 0.5)
        out_spatial = wrapper.forward_detailed(a, c, timestep=t_map)
        self.assertEqual(tuple(out_spatial["pred"].shape), (1, 3, 24, 30))
        self.assertTrue(torch.allclose(out_scalar["pred"], out_spatial["pred"], atol=1e-6))

        # Uji mode D1b edge_aware & D1c bicubic
        out_ea = wrapper.forward_detailed(a, c, timestep=0.5, flow_upsample_mode="edge_aware")
        out_bic = wrapper.forward_detailed(a, c, timestep=0.5, warp_sample_mode="bicubic")
        self.assertEqual(tuple(out_ea["pred"].shape), (1, 3, 24, 30))
        self.assertEqual(tuple(out_bic["pred"].shape), (1, 3, 24, 30))

    def test_d1c_bicubic_isolates_final_warp_only_and_d2_additive_flow_injection(self):
        """Regresi Blocker #263 (c) & (d): D1c tidak mengubah flow antarblok; D2 menyuntikkan flow ke block1..4."""
        import torch
        import torch.nn as nn

        class _ActiveBlock(nn.Module):
            def __init__(self, in_c: int, bias_flow: float = 0.0):
                super().__init__()
                self.conv0 = nn.Conv2d(in_c, 8, 3, 1, 1)
                self.convblock = nn.Identity()
                self.lastconv = nn.Conv2d(8, 13, 3, 1, 1)
                nn.init.normal_(self.conv0.weight, std=0.05)
                nn.init.zeros_(self.conv0.bias)
                nn.init.normal_(self.lastconv.weight, std=0.05)
                nn.init.constant_(self.lastconv.bias, bias_flow)

            def forward(self, x, flow=None, scale=1):
                inp = torch.cat((x, flow), dim=1) if flow is not None else x
                tmp = self.lastconv(self.convblock(self.conv0(inp)))
                return tmp[:, :4], tmp[:, 4:5], tmp[:, 5:]

        class _ActiveIFNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.encode = nn.Conv2d(3, 4, 3, 1, 1)
                self.block0 = _ActiveBlock(3 + 3 + 4 + 4 + 1, bias_flow=0.7)
                self.block1 = _ActiveBlock(3 + 3 + 4 + 4 + 1 + 1 + 8 + 4, bias_flow=0.1)
                self.block2 = _ActiveBlock(3 + 3 + 4 + 4 + 1 + 1 + 8 + 4, bias_flow=0.1)
                self.block3 = _ActiveBlock(3 + 3 + 4 + 4 + 1 + 1 + 8 + 4, bias_flow=0.1)
                self.block4 = _ActiveBlock(3 + 3 + 4 + 4 + 1 + 1 + 8 + 4, bias_flow=0.1)

        torch.manual_seed(7)
        net = _ActiveIFNet().eval()
        wrapper = diag.SpatialTimestepIFNetWrapper(net, scale_list=(1, 1, 1, 1, 1), pad_factor=16)
        a = torch.rand(1, 3, 24, 32)
        c = torch.rand(1, 3, 24, 32)

        # (b) D1c isolasi ketat: seluruh flow_list[0..4] dan mask HARUS 100% identik antara bilinear & bicubic
        out_bil = wrapper.forward_detailed(a, c, timestep=0.5, warp_sample_mode="bilinear")
        out_bic = wrapper.forward_detailed(a, c, timestep=0.5, warp_sample_mode="bicubic")
        for i in range(5):
            self.assertTrue(torch.equal(out_bil["flow_list"][i], out_bic["flow_list"][i]))
        self.assertTrue(torch.equal(out_bil["mask"], out_bic["mask"]))
        # Warp citra akhir benar-benar berubah karena bicubic vs bilinear pada flow non-nol
        self.assertFalse(torch.allclose(out_bil["w0"], out_bic["w0"], atol=1e-6))

        # (c) D2 injeksi flow aditif: saat conf=0 identik baseline; saat conf=1 mengubah flow_list[0..4] lewat block1..4
        ext_flow = torch.full((1, 4, 24, 32), 3.5)
        conf_zero = torch.zeros((1, 1, 24, 32))
        conf_one = torch.ones((1, 1, 24, 32))
        out_d2_zero = wrapper.forward_detailed(a, c, timestep=0.5, external_flow=ext_flow, external_flow_conf=conf_zero)
        out_d2_one = wrapper.forward_detailed(a, c, timestep=0.5, external_flow=ext_flow, external_flow_conf=conf_one)
        self.assertTrue(torch.allclose(out_bil["pred"], out_d2_zero["pred"], atol=1e-6))
        self.assertTrue(torch.allclose(out_d2_one["flow_list"][0], ext_flow, atol=1e-5))
        self.assertFalse(torch.allclose(out_bil["flow_list"][4], out_d2_one["flow_list"][4], atol=1e-4))

    def test_real_alpha_path_canvas_placement_and_utf8_sig_1080p_guard(self):
        """Regresi Blocker #263 (a) & (d): pola _alpha/<Seri>/<Klip>/<tid>_alpha_B.png, kanvas (x0,y0), BOM, & 1080p."""
        row = {
            "Series_Group_ID": "DEMON_SLAYER",
            "clip_id": "CLIP_0725",
            "triplet_id": "CLIP_0725_S1_F0034_0035_0036",
        }
        ap = diag.expected_train_alpha_path(Path("05_PATCHES_V3_NOBG"), row)
        self.assertEqual(
            ap.as_posix(),
            "05_PATCHES_V3_NOBG/_alpha/DEMON_SLAYER/CLIP_0725/CLIP_0725_S1_F0034_0035_0036_alpha_B.png",
        )

        # Penempatan crop 576x576 ke kanvas penuh 1080x1920 di (x0=757, y0=206)
        crop_al = np.zeros((576, 576), dtype=np.float32)
        crop_al[200:300, 200:300] = 1.0
        canvas = diag.place_crop_alpha_on_canvas(crop_al, (1080, 1920), x0=757, y0=206, crop_size=576)
        self.assertEqual(canvas.shape, (1080, 1920))
        self.assertEqual(float(canvas[206 + 250, 757 + 250]), 1.0)
        self.assertEqual(float(canvas[10, 10]), 0.0)
        char_m, halo_m, far_m = diag.build_halo_and_far_bg_masks(canvas)
        self.assertTrue(np.any(char_m) and np.any(halo_m) and np.any(far_m))

        # Uji pembacaan CSV ber-BOM (utf-8-sig) & default --source-mode full1080p
        self.assertEqual(diag.build_parser().parse_args([]).source_mode, "full1080p")
        with tempfile.TemporaryDirectory() as td:
            bom_csv = Path(td) / "bom.csv"
            bom_csv.write_text("\ufefftriplet_id,clip_id,Series_Group_ID\nT1,C1,AKUDAMA_DRIVE\n", encoding="utf-8")
            rows = diag._read_csv(bom_csv)
            self.assertIn("triplet_id", rows[0])
            self.assertEqual(rows[0]["triplet_id"], "T1")

        # Guard --out-dir terhadap folder beku
        with self.assertRaises(ValueError):
            diag.assert_not_frozen_diag_output(PROJECT_ROOT, PROJECT_ROOT / "08_VISUAL_COMPARISON" / "V3_PILOT_NOBG_FT")
        with self.assertRaises(ValueError):
            diag.assert_not_frozen_diag_output(PROJECT_ROOT, PROJECT_ROOT / "06_CHECKPOINTS" / "diag_tmp")

    def test_b1_real_decoder_import_and_optional_real_clip_decode(self):
        """Regresi B1 & #469: modul dekoder 08e_run_dospem_nobg_ft_pilot benar-benar ada; gunakan skipTest bila aset tak ada."""
        m08e = importlib.import_module("scripts.08e_run_dospem_nobg_ft_pilot")
        self.assertTrue(callable(getattr(m08e, "_decode_selected_frames_bt709", None)))
        real_clip = PROJECT_ROOT / "02_CLIPS_APPROVED" / "clips" / "DEMON_SLAYER" / "CLIP_0725.mp4"
        if not real_clip.is_file():
            self.skipTest(f"Aset video Train opsional tidak tersedia: {real_clip}")
        row = {
            "Series_Group_ID": "DEMON_SLAYER",
            "clip_id": "CLIP_0725",
            "idx_A": "34",
            "idx_B": "35",
            "idx_C": "36",
        }
        fa, fb, fc, win_u8 = diag._default_decode_window_1080p(PROJECT_ROOT, row)
        self.assertEqual(fa.shape, (1080, 1920, 3))
        self.assertEqual(fb.shape, (1080, 1920, 3))
        self.assertEqual(fc.shape, (1080, 1920, 3))
        self.assertEqual(sorted(win_u8.keys()), [33, 34, 35, 36, 37])

    def test_strict_ifnet_loader_real_pretrained_and_ft_ema_and_collision_rejection(self):
        """Regresi #470: muat strict=True pada flownet.pkl & ema_step750.pt (CPU read-only) + tolak kolisi/key asing."""
        import torch
        from model.IFNet_HDv3 import IFNet

        device = torch.device("cpu")

        # 1. Uji sintetis: kolisi key pasca-normalisasi & key asing wajib gagal; teacher.*/caltime.* diizinkan
        base_sd = IFNet().state_dict()
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # Valid dengan bungkus ema_state_dict + prefix module.flownet. + teacher.*
            ok_sd = {f"module.flownet.{k}": v for k, v in base_sd.items()}
            ok_sd["teacher.dummy.weight"] = torch.zeros(1)
            ok_sd["caltime.bias"] = torch.zeros(1)
            ok_p = td_p / "ok_ema.pt"
            torch.save({"ema_state_dict": ok_sd}, ok_p)
            net_ok = diag.load_ifnet_checkpoint_strict(ok_p, device)
            self.assertIsInstance(net_ok, IFNet)

            # Kolisi key pasca-normalisasi -> RuntimeError
            first_k = next(iter(base_sd.keys()))
            coll_sd = dict(base_sd)
            coll_sd[f"module.{first_k}"] = base_sd[first_k].clone()
            coll_p = td_p / "collision.pt"
            torch.save({"model": coll_sd}, coll_p)
            with self.assertRaises(RuntimeError):
                diag.load_ifnet_checkpoint_strict(coll_p, device)

            # Key asing di luar allowlist -> RuntimeError (strict=True)
            bad_sd = dict(base_sd)
            bad_sd["unexpected_module.weight"] = torch.zeros(1)
            bad_p = td_p / "unexpected.pt"
            torch.save(bad_sd, bad_p)
            with self.assertRaises(RuntimeError):
                diag.load_ifnet_checkpoint_strict(bad_p, device)

        # 2. Uji aset nyata (CPU read-only): flownet.pkl & ema_step750.pt
        pre_p = PROJECT_ROOT / "06_CHECKPOINTS" / "pretrained" / "flownet.pkl"
        ft_p = PROJECT_ROOT / "08_VISUAL_COMPARISON" / "V3_PILOT_NOBG_FT" / "checkpoints" / "ft_fullbg" / "seed_42" / "ema_step750.pt"
        if not pre_p.is_file() or not ft_p.is_file():
            self.skipTest(f"Checkpoint nyata tidak lengkap: pre={pre_p.is_file()}, ft={ft_p.is_file()}")
        net_pre = diag.load_ifnet_checkpoint_strict(pre_p, device)
        net_ft = diag.load_ifnet_checkpoint_strict(ft_p, device)
        self.assertIsInstance(net_pre, IFNet)
        self.assertIsInstance(net_ft, IFNet)

    def test_b2_grid_b_phase_0p2_inconsistent_t_and_d2_soft_splat(self):
        """Regresi B2: gerak lurus fase 0.2 -> straight_non_midpoint, inkonsisten -> t=0.5, D2 soft-splat non-nol & lubang rendah."""
        h, w = 48, 80
        # Objek bergerak 20 px dari A (x=10..30) -> B (x=14..34, fase 0.2) -> C (x=30..50)
        flow_ba = np.zeros((2, h, w), dtype=np.float32)
        flow_ab = np.zeros((2, h, w), dtype=np.float32)
        flow_bc = np.zeros((2, h, w), dtype=np.float32)
        flow_cb = np.zeros((2, h, w), dtype=np.float32)

        flow_ba[0, 10:30, 14:34] = -4.0   # di grid B: A ada di x-4
        flow_ab[0, 10:30, 10:30] = +4.0   # di grid A: B ada di x+4
        flow_bc[0, 10:30, 14:34] = +16.0  # di grid B: C ada di x+16
        flow_cb[0, 10:30, 30:50] = -16.0  # di grid C: B ada di x-16

        # Buat 1 baris piksel inkonsisten di y=10..12
        flow_ab[0, 10:12, 10:30] = -10.0  # merusak konsistensi ba/ab

        damaged = np.zeros((h, w), dtype=bool)
        damaged[10:30, 14:34] = True  # 400 px rusak di grid B (40 px inkonsisten + 360 px lurus fase 0.2)
        photo_err = np.full((h, w), 0.01, dtype=np.float32)

        d0 = diag.compute_grid_b_d0_and_tmap(damaged, False, flow_ba, flow_ab, flow_bc, flow_cb, photo_err)
        # Baris y=10..12 punya ba/ab inkonsisten tapi bc/cb konsisten & photo_err=0.01 -> masuk 2a (one_sided_valid_source)
        self.assertEqual(d0["counts"]["one_sided_valid_source"], 40)
        self.assertEqual(d0["counts"]["straight_non_midpoint"], 360)
        self.assertEqual(d0["counts"]["straight_near_midpoint_rife_miss"], 0)
        # Piksel satu-sisi / inkonsisten wajib terkunci t=0.5; konsisten lurus fase 0.2 wajib t≈0.2
        self.assertTrue(np.allclose(d0["t_map"][10:12, 14:34], 0.5, atol=1e-5))
        self.assertTrue(np.allclose(d0["t_map"][12:30, 14:34], 0.2, atol=1e-4))

        # D2 forward soft-splat tanpa GT: objek bergerak +20 px dari A (x=10..30) ke C (x=30..50) -> posisi t=0.5 di x=20..40
        fac = np.zeros((2, h, w), dtype=np.float32)
        fca = np.zeros((2, h, w), dtype=np.float32)
        fac[0, 10:30, 10:30] = +20.0
        fca[0, 10:30, 30:50] = -20.0
        ext_flow, conf_t = diag.prepare_global_matching_flow_candidate(fac, fca, t=0.5)
        # Di tengah objek pada grid t (y=20, x=30): f_t0 ≈ -10, f_t1 ≈ +10 (BUKAN 0!) & conf tinggi
        self.assertAlmostEqual(float(ext_flow[0, 20, 30]), -10.0, delta=0.5)
        self.assertAlmostEqual(float(ext_flow[2, 20, 30]), +10.0, delta=0.5)
        self.assertGreater(float(conf_t[20, 30]), 0.8)
        # Di lubang disoklusi (y=20, x=15, ditinggalkan objek A dan tidak diisi C): conf_t turun mendekati 0
        self.assertLess(float(conf_t[20, 15]), 0.1)

    def test_b3_raft_rescale_and_b4_edge_aware_coarse_to_fine_and_outer_seg(self):
        """Regresi B3 & B4: rescale flow 576x1024->1080x1920, D1b turunkan kebocoran halo nyata & scale=1 identik."""
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        # B3: rescale flow magnitudo tepat (1920/1024 = 1.875, 1080/576 = 1.875)
        fl_lr = np.zeros((2, 576, 1024), dtype=np.float32)
        fl_lr[0] = 8.0
        fl_lr[1] = -4.0
        fl_hr = diag.rescale_flow_2hw(fl_lr, (1080, 1920))
        self.assertEqual(fl_hr.shape, (2, 1080, 1920))
        self.assertAlmostEqual(float(fl_hr[0, 500, 900]), 15.0, places=3)
        self.assertAlmostEqual(float(fl_hr[1, 500, 900]), -7.5, places=3)

        # B4a: True coarse-to-fine D1b mengurangi kebocoran halo tajam di batas karakter/latar pada scale=16
        th, tw = 64, 64
        guide = torch.zeros((1, 3, th, tw), dtype=torch.float32)
        guide[:, :, :, :32] = 0.9  # karakter terang di kiri, latar gelap di kanan
        flow_lr = torch.zeros((1, 4, 4, 4), dtype=torch.float32)
        flow_lr[:, 0, :, :2] = 10.0  # karakter bergerak 10 px, latar diam 0 px

        bil = F.interpolate(flow_lr, size=(th, tw), mode="bilinear", align_corners=False)
        ea = diag._edge_aware_upsample_flow(flow_lr, guide, (th, tw), sigma_color=0.08)
        # Ukur kebocoran di sisi latar tepat sebelah batas (x=32..39)
        bil_bleed = float(bil[0, 0, :, 32:40].mean())
        ea_bleed = float(ea[0, 0, :, 32:40].mean())
        self.assertGreater(bil_bleed, 1.5)
        self.assertLess(ea_bleed, bil_bleed * 0.25)

        # B4b: fusi segmentasi penuh luar-crop + alpha pilot di dalam crop
        full_seg = np.zeros((128, 128), dtype=np.float32)
        full_seg[10:30, 10:30] = 1.0  # bagian tubuh di luar crop
        crop_al = np.zeros((64, 64), dtype=np.float32)
        crop_al[20:40, 20:40] = 1.0
        fused = diag.fuse_crop_alpha_with_full_seg(full_seg, crop_al, x0=40, y0=40, crop_size=64)
        self.assertEqual(float(fused[20, 20]), 1.0)      # luar crop tetap terdeteksi karakter
        self.assertEqual(float(fused[40 + 30, 40 + 30]), 1.0)  # dalam crop memakai alpha pilot


class TestMatrixAndBootstrap(unittest.TestCase):
    def test_matrix_pass_fail_clean_guard_stop_rule_eligibility_m3_range_and_oracle_labels(self):
        # 1. Smoke run (10 sampel) wajib ditandai NON_OFFICIAL_SMOKE_ONLY dengan raw_status terjaga (#461)
        recs_fail = [
            {
                "clip_id": f"C{i}",
                "Series_Group_ID": "AKUDAMA_DRIVE",
                "diag_role": "diagnosis_case",
                "n_interpolable_damaged": 100,
                "residual_no_source_after_flow_mask": 2,
                "residual_no_source_upper_after_flow_mask": 4,
                "M_flow_global_matching__n_recovered": 3,
                "M_flow_global_matching__clean_lpips_delta": 0.0,
            }
            for i in range(10)
        ]
        m_stop = diag.evaluate_diagnosis_matrix(
            recs_fail, proxy_modules=("M_flow_global_matching",), n_bootstrap=200, seed=42, source_mode="full1080p"
        )
        self.assertFalse(m_stop["decision_eligible"])
        self.assertEqual(m_stop["status"], "NON_OFFICIAL_SMOKE_ONLY")
        self.assertEqual(m_stop["raw_status"], "STOP_NO_MODULE_PASSED")
        self.assertEqual(m_stop["passed_modules"], [])
        self.assertEqual(m_stop["modules"]["M3_occlusion_gated_synthesis"]["m3_status"], "FAILED")

        # 2. Recovery tinggi tapi clean_lpips_delta > +0.001 -> modul gagal; M3 hanya upper_bound lolos -> AMBIGUOUS (#472/#475)
        series_list = sorted(diag.TRAIN_V3_SERIES)
        recs_ambig = []
        for i in range(60):
            recs_ambig.append(
                {
                    "clip_id": f"C{i}",
                    "Series_Group_ID": series_list[i % 10],
                    "diag_role": "good_control" if i < 10 else "diagnosis_case",
                    "n_interpolable_damaged": 100,
                    "residual_no_source_after_flow_mask": 4,        # lower_bound 4% -> gagal
                    "residual_no_source_upper_after_flow_mask": 18, # upper_bound 18% -> lolos
                    "M1_distance_indexing_oracle__n_recovered": 30,
                    "M1_distance_indexing_oracle__clean_lpips_delta": 0.0025,  # > 0.001 -> gagal
                    "M_occ_mask_oracle__n_recovered": 2,
                    "M_occ_mask_oracle__clean_lpips_delta": 0.0,
                    "M_flow_global_matching__n_recovered": 2,
                    "M_flow_global_matching__clean_lpips_delta": 0.0,
                }
            )
        m_ambig = diag.evaluate_diagnosis_matrix(
            recs_ambig,
            proxy_modules=("M1_distance_indexing_oracle", "M_occ_mask_oracle", "M_flow_global_matching"),
            n_bootstrap=200,
            seed=42,
            source_mode="full1080p",
        )
        self.assertTrue(m_ambig["decision_eligible"])
        self.assertEqual(m_ambig["ineligible_reasons"], [])
        self.assertFalse(m_ambig["modules"]["M1_distance_indexing_oracle"]["passed"])
        # #476: Label ORACLE vs NO_GT_PROXY eksplisit
        self.assertTrue(m_ambig["modules"]["M1_distance_indexing_oracle"]["proxy_uses_gt"])
        self.assertEqual(m_ambig["modules"]["M1_distance_indexing_oracle"]["label"], "ORACLE")
        self.assertTrue(m_ambig["modules"]["M_occ_mask_oracle"]["proxy_uses_gt"])
        self.assertEqual(m_ambig["modules"]["M_occ_mask_oracle"]["label"], "ORACLE")
        self.assertFalse(m_ambig["modules"]["M_flow_global_matching"]["proxy_uses_gt"])
        self.assertEqual(m_ambig["modules"]["M_flow_global_matching"]["label"], "NO_GT_PROXY")
        # M3 AMBIGUOUS_NEEDS_VISUAL_REVIEW -> passed=False
        m3 = m_ambig["modules"]["M3_occlusion_gated_synthesis"]
        self.assertFalse(m3["passed"])
        self.assertEqual(m3["m3_status"], "AMBIGUOUS_NEEDS_VISUAL_REVIEW")
        self.assertFalse(m3["lower_bound"]["passed"])
        self.assertTrue(m3["upper_bound"]["passed"])
        self.assertEqual(m_ambig["status"], "STOP_NO_MODULE_PASSED")

        # 3. patch576 meskipun 60 sampel 10 seri -> tetap NON_OFFICIAL_SMOKE_ONLY (#461)
        m_patch = diag.evaluate_diagnosis_matrix(
            recs_ambig,
            proxy_modules=("M_flow_global_matching",),
            n_bootstrap=100,
            seed=42,
            source_mode="patch576",
        )
        self.assertFalse(m_patch["decision_eligible"])
        self.assertEqual(m_patch["status"], "NON_OFFICIAL_SMOKE_ONLY")

        # 4. Bootstrap deterministik
        b1 = diag.clip_clustered_ratio_bootstrap(recs_ambig, "M1_distance_indexing_oracle__n_recovered", "n_interpolable_damaged", 300, seed=99)
        b2 = diag.clip_clustered_ratio_bootstrap(recs_ambig, "M1_distance_indexing_oracle__n_recovered", "n_interpolable_damaged", 300, seed=99)
        self.assertEqual(b1, b2)


class TestSyntheticEndToEnd(unittest.TestCase):
    def test_end_to_end_synthetic_dry_run(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            clean_dir = root / "05_PATCHES_576_V3_CLEAN"
            nobg_dir = root / "05_PATCHES_V3_NOBG"
            out_dir = root / "out_diag"
            clean_dir.mkdir(parents=True)

            rows = []
            rng = np.random.default_rng(123)
            frames_by_tid = {}
            for i in range(6):
                sg = "AKUDAMA_DRIVE" if i < 3 else "DEMON_SLAYER"
                cid = f"CLIP_{i}"
                tid = f"T_{i}"
                sub = clean_dir / "train" / sg
                sub.mkdir(parents=True, exist_ok=True)
                base = rng.integers(30, 220, size=(96, 128, 3), dtype=np.uint8)
                fa = base
                fb = np.roll(base, 4, axis=1)
                fc = np.roll(base, 8, axis=1)
                frames_by_tid[tid] = (
                    fa.astype(np.float32) / 255.0,
                    fb.astype(np.float32) / 255.0,
                    fc.astype(np.float32) / 255.0,
                )
                Image.fromarray(fa[:64, :64]).save(sub / f"t{i}_A.png")
                Image.fromarray(fb[:64, :64]).save(sub / f"t{i}_B.png")
                Image.fromarray(fc[:64, :64]).save(sub / f"t{i}_C.png")
                if sg == "AKUDAMA_DRIVE":
                    adir = nobg_dir / "_alpha" / sg / cid
                    adir.mkdir(parents=True, exist_ok=True)
                    al = np.zeros((64, 64), dtype=np.uint8)
                    al[20:44, 20:44] = 255
                    Image.fromarray(al).save(adir / f"{tid}_alpha_B.png")
                rows.append(
                    {
                        "triplet_id": tid,
                        "clip_id": cid,
                        "Series_Group_ID": sg,
                        "idx_A": "10",
                        "idx_B": "12",
                        "idx_C": "14",
                        "x0": "16",
                        "y0": "16",
                        "crop_size": "64",
                        "core_flow_p50_ab": str(10.0 + i * 10.0),
                        "core_flow_p50_bc": str(10.0 + i * 10.0),
                        "rel_A": f"train/{sg}/t{i}_A.png",
                        "rel_B": f"train/{sg}/t{i}_B.png",
                        "rel_C": f"train/{sg}/t{i}_C.png",
                    }
                )

            man_p = clean_dir / "train_v3_clean_manifest.csv"
            with man_p.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

            d2_calls = []

            def fake_rife_factory(device):
                def _run(
                    a,
                    c,
                    timestep=0.5,
                    flow_upsample_mode="bilinear",
                    warp_sample_mode="bilinear",
                    external_flow=None,
                    external_flow_conf=None,
                ):
                    h, w, _ = a.shape
                    if external_flow is not None:
                        d2_calls.append((tuple(external_flow.shape), tuple(external_flow_conf.shape)))
                    if isinstance(timestep, np.ndarray):
                        t3 = timestep[..., None]
                    else:
                        t3 = float(timestep)
                    pred = np.clip((1.0 - t3) * a + t3 * c, 0.0, 1.0).astype(np.float32)
                    return {
                        "pred": pred,
                        "w0": a.copy(),
                        "w1": c.copy(),
                        "mask": np.full((h, w), 0.5, dtype=np.float32),
                        "flow": np.zeros((4, h, w), dtype=np.float32),
                    }

                return _run, []

            def fake_teacher_factory(device):
                def _fl(i1, i2):
                    h, w, _ = i1.shape
                    fl = np.zeros((2, h, w), dtype=np.float32)
                    fl[0] = 4.0
                    return fl

                return _fl, []

            def fake_lpips_factory(device):
                def _lp(p, g):
                    return np.mean(np.abs(p - g), axis=-1).astype(np.float32) * 2.5

                return _lp, []

            def fake_frame_loader(_root, row):
                return frames_by_tid[row["triplet_id"]]

            def fake_seg_factory(_device):
                def _seg(img_f32):
                    al = np.zeros(img_f32.shape[:2], dtype=np.float32)
                    al[24:64, 24:64] = 1.0
                    return al

                return _seg, []

            # Mode full1080p tanpa allow_non_1080p wajib menolak frame 96x128
            with self.assertRaises(ValueError):
                diag.run_diagnosis_anatomy(
                    data_root=root,
                    out_dir=out_dir / "strict_fail",
                    target_n=6,
                    n_good_controls=2,
                    n_bootstrap=50,
                    source_mode="full1080p",
                    allow_non_1080p=False,
                    device_arg="cpu",
                    train_manifest_path=man_p,
                    pilot_nobg_root=nobg_dir,
                    frame_loader=fake_frame_loader,
                    rife_runner_factory=fake_rife_factory,
                    teacher_flow_factory=fake_teacher_factory,
                    lpips_spatial_factory=fake_lpips_factory,
                    segmenter_factory=fake_seg_factory,
                )

            summ = diag.run_diagnosis_anatomy(
                data_root=root,
                out_dir=out_dir,
                target_n=6,
                n_good_controls=2,
                max_panels=4,
                n_bootstrap=100,
                seed=42,
                source_mode="full1080p",
                allow_non_1080p=True,
                device_arg="cpu",
                train_manifest_path=man_p,
                pilot_nobg_root=nobg_dir,
                frame_loader=fake_frame_loader,
                rife_runner_factory=fake_rife_factory,
                ft_runner_factory=fake_rife_factory,
                teacher_flow_factory=fake_teacher_factory,
                lpips_spatial_factory=fake_lpips_factory,
                segmenter_factory=fake_seg_factory,
            )

            self.assertTrue((out_dir / "diagnosis_manifest_locked.csv").is_file())
            self.assertTrue((out_dir / "anatomy_diagnosis_summary.json").is_file())
            self.assertTrue((out_dir / "anatomy_per_sample.csv").is_file())
            self.assertTrue((out_dir / "LAPORAN_DIAGNOSIS_ANATOMI.md").is_file())
            self.assertTrue((out_dir / "anatomy_partial_meta.json").is_file())
            self.assertTrue((out_dir / "anatomy_partial_samples.jsonl").is_file())
            self.assertEqual(summ["source_mode"], "full1080p")
            self.assertEqual(summ["raft_teacher_hw"], [576, 1024])
            self.assertEqual(summ["n_samples"], 6)
            self.assertTrue(summ["d0_summary"]["partition_sum_check"])
            # #462: CI95 per kategori D0 lengkap untuk semua 8 kategori
            self.assertEqual(set(summ["d0_summary"]["d0_ci95_by_category"].keys()), set(diag.D0_CATEGORIES))
            # #460: D1b ea_out dual bleed & by_alpha_source & coverage breakdown
            self.assertEqual(summ["d1_halo_n_samples"], 6)
            self.assertIn("base_dual_warp_halo_bleed_frac", summ["d1_summary"])
            self.assertIn("d1b_edge_aware_dual_bleed_frac", summ["d1_summary"])
            self.assertIn("delta_dual_bleed", summ["d1_summary"])
            self.assertIn("by_alpha_source", summ["d1_summary"])
            self.assertIn("pilot_fused_full_seg", summ["d1_summary"]["by_alpha_source"])
            self.assertIn("full_seg_only", summ["d1_summary"]["by_alpha_source"])
            self.assertIn("coverage_by_series", summ["d1_summary"])
            self.assertIn("coverage_by_diag_role", summ["d1_summary"])
            self.assertEqual(len(d2_calls), 6)
            self.assertEqual(summ["d3_label"], "ORACLE")
            # #461: 6 sampel smoke run -> NON_OFFICIAL_SMOKE_ONLY
            self.assertFalse(summ["decision_matrix"]["decision_eligible"])
            self.assertEqual(summ["decision_matrix"]["status"], "NON_OFFICIAL_SMOKE_ONLY")
            self.assertIn(summ["decision_matrix"]["raw_status"], ("PROCEED_MILESTONE_2", "STOP_NO_MODULE_PASSED"))
            self.assertGreaterEqual(len(summ["panels"]), 1)
            self.assertTrue(Path(summ["panels"][0]).is_file())
            # Minor Veren #1: good_control dibatasi max min(2, max(1, max_panels//6))=1 sehingga diagnosis_case dapat >=3 slot
            locked_rows = diag._read_csv(out_dir / "diagnosis_manifest_locked.csv")
            role_by_tid = {r["triplet_id"]: r["diag_role"] for r in locked_rows}
            panel_roles = [
                next(role for tid_k, role in role_by_tid.items() if Path(pp).stem.endswith(f"_{tid_k}"))
                for pp in summ["panels"]
            ]
            self.assertLessEqual(panel_roles.count("good_control"), 1)
            self.assertGreaterEqual(panel_roles.count("diagnosis_case"), 3)

            # #483 & #488: Uji --resume dari checkpoint parsial (simulasi baru 3 sampel selesai -> hanya 3 sisa dijalankan)
            resume_dir = root / "out_diag_resume"
            resume_dir.mkdir(parents=True)
            partial_lines = (out_dir / "anatomy_partial_samples.jsonl").read_text(encoding="utf-8").splitlines()
            pmeta_orig = json.loads((out_dir / "anatomy_partial_meta.json").read_text(encoding="utf-8"))
            self.assertIn("run_fingerprint_sha256", pmeta_orig)
            self.assertIn("hard_cut_config_sha256", pmeta_orig)
            self.assertIn("thresholds_sha256", pmeta_orig)
            (resume_dir / "anatomy_partial_meta.json").write_text(
                (out_dir / "anatomy_partial_meta.json").read_text(encoding="utf-8"), encoding="utf-8"
            )
            (resume_dir / "anatomy_partial_samples.jsonl").write_text(
                "\n".join(partial_lines[:3]) + "\n", encoding="utf-8"
            )
            loaded_tids = []

            def counting_loader(_root, row):
                loaded_tids.append(row["triplet_id"])
                return frames_by_tid[row["triplet_id"]]

            summ_res = diag.run_diagnosis_anatomy(
                data_root=root,
                out_dir=resume_dir,
                target_n=6,
                n_good_controls=2,
                max_panels=4,
                n_bootstrap=50,
                seed=42,
                source_mode="full1080p",
                allow_non_1080p=True,
                resume=True,
                device_arg="cpu",
                train_manifest_path=man_p,
                pilot_nobg_root=nobg_dir,
                frame_loader=counting_loader,
                rife_runner_factory=fake_rife_factory,
                ft_runner_factory=fake_rife_factory,
                teacher_flow_factory=fake_teacher_factory,
                lpips_spatial_factory=fake_lpips_factory,
                segmenter_factory=fake_seg_factory,
            )
            self.assertEqual(len(loaded_tids), 3)
            self.assertEqual(summ_res["n_samples"], 6)

            # #488a: Ketidakcocokan fingerprint (mis. thresholds_sha256 / pretrained_sha256 berbeda) wajib ditolak
            bad_meta = dict(pmeta_orig)
            bad_meta["thresholds_sha256"] = "deadbeef"
            (resume_dir / "anatomy_partial_meta.json").write_text(json.dumps(bad_meta), encoding="utf-8")
            with self.assertRaises(ValueError):
                diag.run_diagnosis_anatomy(
                    data_root=root,
                    out_dir=resume_dir,
                    target_n=6,
                    n_good_controls=2,
                    n_bootstrap=50,
                    seed=42,
                    source_mode="full1080p",
                    allow_non_1080p=True,
                    resume=True,
                    device_arg="cpu",
                    train_manifest_path=man_p,
                    pilot_nobg_root=nobg_dir,
                    frame_loader=counting_loader,
                    rife_runner_factory=fake_rife_factory,
                    ft_runner_factory=fake_rife_factory,
                    teacher_flow_factory=fake_teacher_factory,
                    lpips_spatial_factory=fake_lpips_factory,
                    segmenter_factory=fake_seg_factory,
                )

            # #488b: triplet_id asing & duplikat di partial jsonl wajib ditolak
            (resume_dir / "anatomy_partial_meta.json").write_text(json.dumps(pmeta_orig), encoding="utf-8")
            foreign_entry = json.loads(partial_lines[0])
            foreign_entry["per_sample"]["triplet_id"] = "FOREIGN_TID_999"
            (resume_dir / "anatomy_partial_samples.jsonl").write_text(json.dumps(foreign_entry) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                diag.run_diagnosis_anatomy(
                    data_root=root,
                    out_dir=resume_dir,
                    target_n=6,
                    n_good_controls=2,
                    n_bootstrap=50,
                    seed=42,
                    source_mode="full1080p",
                    allow_non_1080p=True,
                    resume=True,
                    device_arg="cpu",
                    train_manifest_path=man_p,
                    pilot_nobg_root=nobg_dir,
                    frame_loader=counting_loader,
                    rife_runner_factory=fake_rife_factory,
                    ft_runner_factory=fake_rife_factory,
                    teacher_flow_factory=fake_teacher_factory,
                    lpips_spatial_factory=fake_lpips_factory,
                    segmenter_factory=fake_seg_factory,
                )

            (resume_dir / "anatomy_partial_samples.jsonl").write_text(
                partial_lines[0] + "\n" + partial_lines[0] + "\n", encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                diag.run_diagnosis_anatomy(
                    data_root=root,
                    out_dir=resume_dir,
                    target_n=6,
                    n_good_controls=2,
                    n_bootstrap=50,
                    seed=42,
                    source_mode="full1080p",
                    allow_non_1080p=True,
                    resume=True,
                    device_arg="cpu",
                    train_manifest_path=man_p,
                    pilot_nobg_root=nobg_dir,
                    frame_loader=counting_loader,
                    rife_runner_factory=fake_rife_factory,
                    ft_runner_factory=fake_rife_factory,
                    teacher_flow_factory=fake_teacher_factory,
                    lpips_spatial_factory=fake_lpips_factory,
                    segmenter_factory=fake_seg_factory,
                )

            # #503a: Baris sampel dengan run_fingerprint_sha256 lama/berbeda di bawah meta baru wajib ditolak
            (resume_dir / "anatomy_partial_meta.json").write_text(json.dumps(pmeta_orig), encoding="utf-8")
            stale_entry = json.loads(partial_lines[0])
            stale_entry["run_fingerprint_sha256"] = "0" * 64
            (resume_dir / "anatomy_partial_samples.jsonl").write_text(json.dumps(stale_entry) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                diag.run_diagnosis_anatomy(
                    data_root=root,
                    out_dir=resume_dir,
                    target_n=6,
                    n_good_controls=2,
                    n_bootstrap=50,
                    seed=42,
                    source_mode="full1080p",
                    allow_non_1080p=True,
                    resume=True,
                    device_arg="cpu",
                    train_manifest_path=man_p,
                    pilot_nobg_root=nobg_dir,
                    frame_loader=counting_loader,
                    rife_runner_factory=fake_rife_factory,
                    ft_runner_factory=fake_rife_factory,
                    teacher_flow_factory=fake_teacher_factory,
                    lpips_spatial_factory=fake_lpips_factory,
                    segmenter_factory=fake_seg_factory,
                )

            # #503b: Simulasi interupsi di antara reset JSONL dan tulis meta pada non-resume restart ->
            # JSONL sudah terhapus atomik sebelum meta ditulis, sehingga --resume berikutnya tak pernah memuat sampel lama
            interrupted_dir = root / "out_diag_interrupted"
            interrupted_dir.mkdir(parents=True)
            (interrupted_dir / "anatomy_partial_meta.json").write_text(json.dumps(pmeta_orig), encoding="utf-8")
            (interrupted_dir / "anatomy_partial_samples.jsonl").write_text(
                "\n".join(partial_lines[:3]) + "\n", encoding="utf-8"
            )
            orig_write_json = diag._write_json_atomic

            def _boom_on_partial_meta(obj, dest):
                if Path(dest).name == "anatomy_partial_meta.json":
                    raise RuntimeError("simulasi crash tepat sebelum menulis partial_meta")
                return orig_write_json(obj, dest)

            diag._write_json_atomic = _boom_on_partial_meta
            try:
                with self.assertRaises(RuntimeError):
                    diag.run_diagnosis_anatomy(
                        data_root=root,
                        out_dir=interrupted_dir,
                        target_n=6,
                        n_good_controls=2,
                        n_bootstrap=50,
                        seed=42,
                        source_mode="full1080p",
                        allow_non_1080p=True,
                        resume=False,
                        device_arg="cpu",
                        train_manifest_path=man_p,
                        pilot_nobg_root=nobg_dir,
                        frame_loader=counting_loader,
                        rife_runner_factory=fake_rife_factory,
                        ft_runner_factory=fake_rife_factory,
                        teacher_flow_factory=fake_teacher_factory,
                        lpips_spatial_factory=fake_lpips_factory,
                        segmenter_factory=fake_seg_factory,
                    )
            finally:
                diag._write_json_atomic = orig_write_json

            # Setelah crash tersebut, partial_samples.jsonl sudah kosong dan --resume menjalankan ulang seluruh 6 sampel
            self.assertEqual((interrupted_dir / "anatomy_partial_samples.jsonl").read_text(encoding="utf-8").strip(), "")
            loaded_after_crash = []

            def counting_loader_crash(_root, row):
                loaded_after_crash.append(row["triplet_id"])
                return frames_by_tid[row["triplet_id"]]

            summ_after_crash = diag.run_diagnosis_anatomy(
                data_root=root,
                out_dir=interrupted_dir,
                target_n=6,
                n_good_controls=2,
                n_bootstrap=50,
                seed=42,
                source_mode="full1080p",
                allow_non_1080p=True,
                resume=True,
                device_arg="cpu",
                train_manifest_path=man_p,
                pilot_nobg_root=nobg_dir,
                frame_loader=counting_loader_crash,
                rife_runner_factory=fake_rife_factory,
                ft_runner_factory=fake_rife_factory,
                teacher_flow_factory=fake_teacher_factory,
                lpips_spatial_factory=fake_lpips_factory,
                segmenter_factory=fake_seg_factory,
            )
            self.assertEqual(len(loaded_after_crash), 6)
            self.assertEqual(summ_after_crash["n_samples"], 6)


if __name__ == "__main__":
    unittest.main()
