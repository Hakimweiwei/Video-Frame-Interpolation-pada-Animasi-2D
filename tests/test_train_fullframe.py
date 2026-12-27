"""Unit test CPU-only WF #31 Paket A (#427): `scripts/anime_v3/train_fullframe.py`."""

from __future__ import annotations

import ast
import json
import os
import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.anime_v3 import train_fullframe as tf_mod


def _make_textured_frame_u8(seed: int, h: int = 128, w: int = 160) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(20, 235, size=(h, w, 3), dtype=np.uint8)
    # Tambahkan garis kontras tinggi agar self_shift_min jelas >> 2/255
    base[:, ::4, 0] = 250
    base[::4, :, 1] = 10
    return np.ascontiguousarray(base, dtype=np.uint8)


def _write_lossless_webp(dest: Path, rgb_u8: np.ndarray) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
    # Di OpenCV, IMWRITE_WEBP_QUALITY > 100 mengaktifkan mode lossless RGB WebP
    ok = cv2.imwrite(str(dest), bgr, [cv2.IMWRITE_WEBP_QUALITY, 101])
    if not ok:
        raise RuntimeError(f"Gagal menulis WebP sintetis: {dest}")


def _write_eval_png(dest: Path, rgb_u8: np.ndarray) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    raw = tf_mod._encode_rgb_u8_to_canonical_png_bytes(rgb_u8)
    dest.write_bytes(raw)
    return tf_mod._sha256_bytes(raw)


class TestTrainFullframePaketA(unittest.TestCase):
    def test_01_static_invariants_zero_assert_lazy_torch_and_cli_direct(self) -> None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "import sys; import scripts.anime_v3.train_fullframe; print('TORCH_LOADED=' + str('torch' in sys.modules))",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("TORCH_LOADED=False", proc.stdout)

        src = Path(tf_mod.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        self.assertEqual(len(asserts), 0, f"Statement assert produksi terlarang ditemukan di {tf_mod.__file__}")

        # Eksekusi CLI langsung tanpa -m (sys.path bootstrap)
        cli_proc = subprocess.run(
            [sys.executable, "-B", str(REPO_ROOT / "scripts" / "anime_v3" / "train_fullframe.py"), "--help"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("--train-fullframe-dir", cli_proc.stdout)

    def test_02_pre_decode_validation_real_wf30_1529_and_negative_guards(self) -> None:
        # 1) Read-only pre-decode check terhadap manifest prebuilt WF #30 & teacher shards nyata (0 decode frame)
        splits_dir = REPO_ROOT / "09_WORK_WF30" / "data_v3"
        teacher_dir = splits_dir / "teacher_shards"
        if (splits_dir / "wf30_train_1529_manifest.csv").is_file() and (
            teacher_dir / "teacher_shards_manifest.json"
        ).is_file():
            pre_splits = tf_mod.load_and_verify_prebuilt_wf30_splits(splits_dir)
            pre = tf_mod.validate_train_rows_pre_decode(
                pre_splits["train_rows"],
                data_root=REPO_ROOT,
                splits_dir=splits_dir,
                teacher_shards_dir=teacher_dir,
                expected_hw=(1080, 1920),
                enforce_exact_counts=True,
                require_patch_files_exist=True,
                require_source_clips_exist=False,
            )
            self.assertEqual(pre["n_triplets"], 1529)
            self.assertEqual(pre["n_clips"], 693)
            self.assertEqual(len(pre["source_splits_audit_sha256"]), 64)
            self.assertEqual(len(pre["teacher_manifest_sha256"]), 64)

        # 2) Kasus negatif pra-decode fail-closed (sintetis)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p_root = root / "patches"
            for lt in ("A", "B", "C"):
                _write_lossless_webp(p_root / f"train/DEMON_SLAYER/CLIP_0001/T1_{lt}.webp", _make_textured_frame_u8(1, 64, 64))

            good_row = {
                "triplet_id": "T1",
                "clip_id": "CLIP_0001",
                "Series_Group_ID": "DEMON_SLAYER",
                "step": "2",
                "idx_A": "2",
                "idx_B": "4",
                "idx_C": "6",
                "x0": "16",
                "y0": "16",
                "crop_size": "64",
                "rel_A": "train/DEMON_SLAYER/CLIP_0001/T1_A.webp",
                "rel_B": "train/DEMON_SLAYER/CLIP_0001/T1_B.webp",
                "rel_C": "train/DEMON_SLAYER/CLIP_0001/T1_C.webp",
                "original_path": "01_CLIPS_CANDIDATE/Demon_Slayer/clip_001.mp4",
            }
            ok = tf_mod.validate_train_rows_pre_decode(
                [good_row],
                data_root=root,
                patch_root=p_root,
                expected_hw=(128, 160),
                enforce_exact_counts=False,
            )
            self.assertEqual(ok["n_triplets"], 1)

            # Duplikat triplet_id
            with self.assertRaises(ValueError):
                tf_mod.validate_train_rows_pre_decode(
                    [good_row, dict(good_row)],
                    data_root=root,
                    patch_root=p_root,
                    expected_hw=(128, 160),
                    enforce_exact_counts=False,
                )

            # Seri terlarang (dev/holdout)
            for bad_ser in ("AKUDAMA_DRIVE", "KATSUGEKI_TOUKEN_RANBU", "NARUTO", "FATE_GROUP"):
                r_bad = dict(good_row, Series_Group_ID=bad_ser)
                with self.assertRaises(ValueError):
                    tf_mod.validate_train_rows_pre_decode(
                        [r_bad], data_root=root, patch_root=p_root, expected_hw=(128, 160), enforce_exact_counts=False
                    )

            # Path keluar root / absolut / token terlarang
            for bad_rel in ("../outside.webp", "C:/abs/patch.webp", "val_v3/T1_A.webp", "hold24/T1_A.webp"):
                r_bad = dict(good_row, rel_A=bad_rel)
                with self.assertRaises(ValueError):
                    tf_mod.validate_train_rows_pre_decode(
                        [r_bad], data_root=root, patch_root=p_root, expected_hw=(128, 160), enforce_exact_counts=False
                    )

            # original_path keluar root
            with self.assertRaises(ValueError):
                tf_mod.validate_train_rows_pre_decode(
                    [dict(good_row, original_path="../../escape.mp4")],
                    data_root=root,
                    patch_root=p_root,
                    expected_hw=(128, 160),
                    enforce_exact_counts=False,
                )

            # Indeks frame salah / step salah
            for bad_idx in ({"idx_B": "5"}, {"step": "3"}, {"idx_A": "-2", "idx_B": "0", "idx_C": "2"}):
                with self.assertRaises(ValueError):
                    tf_mod.validate_train_rows_pre_decode(
                        [dict(good_row, **bad_idx)],
                        data_root=root,
                        patch_root=p_root,
                        expected_hw=(128, 160),
                        enforce_exact_counts=False,
                    )

            # Koordinat crop keluar batas
            for bad_coord in ({"x0": "100"}, {"y0": "-1"}, {"crop_size": "0"}):
                with self.assertRaises(ValueError):
                    tf_mod.validate_train_rows_pre_decode(
                        [dict(good_row, **bad_coord)],
                        data_root=root,
                        patch_root=p_root,
                        expected_hw=(128, 160),
                        enforce_exact_counts=False,
                    )

            # Overlap dev/ctrl/tersegel via forbidden sets
            with self.assertRaises(ValueError):
                tf_mod.validate_train_rows_pre_decode(
                    [good_row],
                    data_root=root,
                    patch_root=p_root,
                    expected_hw=(128, 160),
                    enforce_exact_counts=False,
                    forbidden_triplet_ids={"T1"},
                )
            with self.assertRaises(ValueError):
                tf_mod.validate_train_rows_pre_decode(
                    [good_row],
                    data_root=root,
                    patch_root=p_root,
                    expected_hw=(128, 160),
                    enforce_exact_counts=False,
                    forbidden_clip_ids={"CLIP_0001"},
                )
            with self.assertRaises(ValueError):
                tf_mod.validate_train_rows_pre_decode(
                    [good_row],
                    data_root=root,
                    patch_root=p_root,
                    expected_hw=(128, 160),
                    enforce_exact_counts=False,
                    forbidden_original_paths={"01_CLIPS_CANDIDATE/Demon_Slayer/clip_001.mp4"},
                )

            # Guard out_dir tidak boleh menimpa eval_frames_dir atau direktori terlarang
            eval_d = root / "my_eval_cache"
            eval_d.mkdir()
            with self.assertRaises(ValueError):
                tf_mod._assert_safe_out_dir(eval_d, data_root=root, eval_frames_dir=eval_d)
            with self.assertRaises(ValueError):
                tf_mod._assert_safe_out_dir(root / "eval_frames_png", data_root=root)
            with self.assertRaises(ValueError):
                tf_mod._assert_safe_out_dir(root / "model", data_root=root)

    def test_03_spatial_qa_textured_flat_combined_and_shift_mismatch(self) -> None:
        h, w, cs = 128, 160, 64
        x0, y0 = 24, 20
        fa = _make_textured_frame_u8(10, h, w)
        fb = _make_textured_frame_u8(11, h, w)
        fc = _make_textured_frame_u8(12, h, w)
        wa = fa[y0 : y0 + cs, x0 : x0 + cs].astype(np.float32) / 255.0
        wb = fb[y0 : y0 + cs, x0 : x0 + cs].astype(np.float32) / 255.0
        wc = fc[y0 : y0 + cs, x0 : x0 + cs].astype(np.float32) / 255.0

        # 1) Normal bertekstur: lulus semua 4 arah
        res_ok = tf_mod.verify_spatial_alignment_triplet(
            (fa, fb, fc), (wa, wb, wc), x0=x0, y0=y0, crop_size=cs, triplet_id="SP_OK"
        )
        self.assertTrue(res_ok["passed"])
        self.assertEqual(len(res_ok["flat_frames"]), 0)
        self.assertLessEqual(res_ok["comb_mae_0"], 1e-7)

        # 2) Crop tepi (0, 0) hanya menguji arah valid (+1,0) & (0,+1)
        res_edge = tf_mod.verify_spatial_alignment_triplet(
            (fa, fb, fc),
            (
                fa[0:cs, 0:cs].astype(np.float32) / 255.0,
                fb[0:cs, 0:cs].astype(np.float32) / 255.0,
                fc[0:cs, 0:cs].astype(np.float32) / 255.0,
            ),
            x0=0,
            y0=0,
            crop_size=cs,
            triplet_id="SP_EDGE",
        )
        self.assertTrue(res_edge["passed"])

        # 3) Geser 1 px salah koordinat -> gagal fail-closed
        wa_shifted = fa[y0 : y0 + cs, x0 + 1 : x0 + 1 + cs].astype(np.float32) / 255.0
        res_shift_bad = tf_mod.verify_spatial_alignment_triplet(
            (fa, fb, fc), (wa_shifted, wb, wc), x0=x0, y0=y0, crop_size=cs, triplet_id="SP_SHIFT_BAD"
        )
        self.assertFalse(res_shift_bad["passed"])
        codes = {e["code"] for e in res_shift_bad["errors"]}
        self.assertTrue("spatial_mae_exceeded" in codes or "spatial_shift_not_worse" in codes)

        # 4) 1 frame datar + 2 frame bertekstur -> dicatat flat_frames, cek gabungan lulus
        fa_flat = np.full((h, w, 3), 120, dtype=np.uint8)
        wa_flat = fa_flat[y0 : y0 + cs, x0 : x0 + cs].astype(np.float32) / 255.0
        res_one_flat = tf_mod.verify_spatial_alignment_triplet(
            (fa_flat, fb, fc), (wa_flat, wb, wc), x0=x0, y0=y0, crop_size=cs, triplet_id="SP_1FLAT"
        )
        self.assertTrue(res_one_flat["passed"])
        self.assertEqual(len(res_one_flat["flat_frames"]), 1)
        self.assertEqual(res_one_flat["flat_frames"][0]["letter"], "A")

        # 5) Seluruh 3 frame datar (ambigu): tanpa verifikasi independen -> GAGAL; gagal verifikasi -> GAGAL; lolos verifikasi -> LULUS
        fb_flat = np.full((h, w, 3), 125, dtype=np.uint8)
        fc_flat = np.full((h, w, 3), 130, dtype=np.uint8)
        wb_flat = fb_flat[y0 : y0 + cs, x0 : x0 + cs].astype(np.float32) / 255.0
        wc_flat = fc_flat[y0 : y0 + cs, x0 : x0 + cs].astype(np.float32) / 255.0

        res_amb_no_ver = tf_mod.verify_spatial_alignment_triplet(
            (fa_flat, fb_flat, fc_flat),
            (wa_flat, wb_flat, wc_flat),
            x0=x0,
            y0=y0,
            crop_size=cs,
            triplet_id="SP_3FLAT_NOVER",
            independent_verify_fn=None,
        )
        self.assertFalse(res_amb_no_ver["passed"])
        self.assertEqual(res_amb_no_ver["errors"][0]["code"], "spatial_ambiguous_unverified")

        res_amb_fail = tf_mod.verify_spatial_alignment_triplet(
            (fa_flat, fb_flat, fc_flat),
            (wa_flat, wb_flat, wc_flat),
            x0=x0,
            y0=y0,
            crop_size=cs,
            triplet_id="SP_3FLAT_FAIL",
            independent_verify_fn=lambda: (False, "seq_mismatch"),
        )
        self.assertFalse(res_amb_fail["passed"])
        self.assertEqual(res_amb_fail["errors"][0]["code"], "spatial_ambiguous_verify_failed")

        res_amb_ok = tf_mod.verify_spatial_alignment_triplet(
            (fa_flat, fb_flat, fc_flat),
            (wa_flat, wb_flat, wc_flat),
            x0=x0,
            y0=y0,
            crop_size=cs,
            triplet_id="SP_3FLAT_OK",
            independent_verify_fn=lambda: (True, "seq_verified"),
        )
        self.assertTrue(res_amb_ok["passed"])
        self.assertEqual(len(res_amb_ok["flat_frames"]), 3)
        self.assertTrue(res_amb_ok["ambiguous_record"]["independent_verified"])

    def test_04_temporal_qa_clear_repeat_near_tie_seq_and_neighbor_better(self) -> None:
        h, w, cs = 128, 160, 64
        x0, y0 = 20, 20
        f_prev = _make_textured_frame_u8(20, h, w)
        f_b = _make_textured_frame_u8(21, h, w)
        f_next = _make_textured_frame_u8(22, h, w)
        webp_b = f_b[y0 : y0 + cs, x0 : x0 + cs].astype(np.float32) / 255.0

        # 1) Clear winner
        t_clear = tf_mod.verify_temporal_alignment_triplet(
            triplet_id="TP_CLEAR",
            idx_b=5,
            frame_b_u8=f_b,
            frame_prev_u8=f_prev,
            frame_next_u8=f_next,
            webp_b_01=webp_b,
            x0=x0,
            y0=y0,
            crop_size=cs,
        )
        self.assertTrue(t_clear["passed"])
        self.assertEqual(t_clear["neighbors"]["prev"]["status"], "clear")
        self.assertEqual(t_clear["neighbors"]["next"]["status"], "clear")

        # 2) Tetangga lebih cocok > 0.25/255 (simulasi salah seek 1 frame) -> GAGAL
        webp_from_prev = f_prev[y0 : y0 + cs, x0 : x0 + cs].astype(np.float32) / 255.0
        t_bad = tf_mod.verify_temporal_alignment_triplet(
            triplet_id="TP_SLIP",
            idx_b=5,
            frame_b_u8=f_b,
            frame_prev_u8=f_prev,
            frame_next_u8=f_next,
            webp_b_01=webp_from_prev,
            x0=x0,
            y0=y0,
            crop_size=cs,
        )
        self.assertFalse(t_bad["passed"])
        self.assertEqual(t_bad["errors"][0]["code"], "temporal_neighbor_better")

        # 3) Seri identik (on-twos: full frame prev == B) -> LULUS & dicatat ambiguous_repeat
        t_rep = tf_mod.verify_temporal_alignment_triplet(
            triplet_id="TP_REPEAT",
            idx_b=5,
            frame_b_u8=f_b,
            frame_prev_u8=f_b.copy(),
            frame_next_u8=f_next,
            webp_b_01=webp_b,
            x0=x0,
            y0=y0,
            crop_size=cs,
        )
        self.assertTrue(t_rep["passed"])
        self.assertEqual(len(t_rep["ambiguous_repeats"]), 1)
        self.assertEqual(t_rep["ambiguous_repeats"][0]["neighbor"], "prev")

        # 4) Crop seri/hampir seri tetapi full frame BERBEDA di luar crop -> wajib verifikasi decode sekuensial
        f_prev_diff_outer = f_b.copy()
        f_prev_diff_outer[0:8, 0:8, :] = 255 - f_prev_diff_outer[0:8, 0:8, :]  # beda di luar crop (x0=20,y0=20)
        t_nt_unver = tf_mod.verify_temporal_alignment_triplet(
            triplet_id="TP_NT_UNVER",
            idx_b=5,
            frame_b_u8=f_b,
            frame_prev_u8=f_prev_diff_outer,
            frame_next_u8=f_next,
            webp_b_01=webp_b,
            x0=x0,
            y0=y0,
            crop_size=cs,
            sequential_index_verify_fn=None,
        )
        self.assertFalse(t_nt_unver["passed"])
        self.assertEqual(t_nt_unver["errors"][0]["code"], "temporal_near_tie_unverified")

        t_nt_fail = tf_mod.verify_temporal_alignment_triplet(
            triplet_id="TP_NT_FAIL",
            idx_b=5,
            frame_b_u8=f_b,
            frame_prev_u8=f_prev_diff_outer,
            frame_next_u8=f_next,
            webp_b_01=webp_b,
            x0=x0,
            y0=y0,
            crop_size=cs,
            sequential_index_verify_fn=lambda ib, inb, fb, fnb: (False, "index_mismatch"),
        )
        self.assertFalse(t_nt_fail["passed"])
        self.assertEqual(t_nt_fail["errors"][0]["code"], "temporal_seq_verify_failed")

        seq_calls: List[Tuple[int, int]] = []
        t_nt_ok = tf_mod.verify_temporal_alignment_triplet(
            triplet_id="TP_NT_OK",
            idx_b=5,
            frame_b_u8=f_b,
            frame_prev_u8=f_prev_diff_outer,
            frame_next_u8=f_next,
            webp_b_01=webp_b,
            x0=x0,
            y0=y0,
            crop_size=cs,
            sequential_index_verify_fn=lambda ib, inb, fb, fnb: (seq_calls.append((ib, inb)) or True, "seq_ok"),
        )
        self.assertTrue(t_nt_ok["passed"])
        self.assertEqual(seq_calls, [(5, 4)])
        self.assertEqual(len(t_nt_ok["near_tie_verified"]), 1)

        # 5) Tetangga hilang -> gagal fail-closed (bukti tak tuntas)
        t_miss = tf_mod.verify_temporal_alignment_triplet(
            triplet_id="TP_MISS",
            idx_b=5,
            frame_b_u8=f_b,
            frame_prev_u8=None,
            frame_next_u8=f_next,
            webp_b_01=webp_b,
            x0=x0,
            y0=y0,
            crop_size=cs,
        )
        self.assertFalse(t_miss["passed"])
        self.assertEqual(t_miss["errors"][0]["code"], "temporal_missing_neighbor")

    def test_05_e2e_extraction_g1_bitwise_intersection_and_fail_closed_audit(self) -> None:
        h, w, cs = 128, 160, 64
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p_root = root / "patches"
            eval_dir = root / "eval_cache_54"
            out_dir = root / "train_ff_out"

            # Siapkan 2 klip:
            # CLIP_0001 (DS): T_S2 (step=2, idx 2,4,6; frame 3 identik dgn 4 -> on-twos repeat; masuk irisan G1!)
            # CLIP_0002 (JJK): T_S1 (step=1, idx 1,2,3; frame A datar -> flat_frames=1, gabungan bertekstur)
            clip1_frames = {
                0: _make_textured_frame_u8(100, h, w),
                1: _make_textured_frame_u8(101, h, w),
                2: _make_textured_frame_u8(102, h, w),
                4: _make_textured_frame_u8(104, h, w),
                5: _make_textured_frame_u8(105, h, w),
                6: _make_textured_frame_u8(106, h, w),
            }
            clip1_frames[3] = clip1_frames[4].copy()  # on-twos repeat pada idx_B-1

            clip2_frames = {
                0: _make_textured_frame_u8(200, h, w),
                1: np.full((h, w, 3), 90, dtype=np.uint8),  # frame A datar
                2: _make_textured_frame_u8(202, h, w),
                3: _make_textured_frame_u8(203, h, w),
            }

            rows = [
                {
                    "triplet_id": "CLIP_0001_S2_F0002_0004_0006",
                    "clip_id": "CLIP_0001",
                    "Series_Group_ID": "DEMON_SLAYER",
                    "step": "2",
                    "idx_A": "2",
                    "idx_B": "4",
                    "idx_C": "6",
                    "x0": "24",
                    "y0": "16",
                    "crop_size": str(cs),
                    "rel_A": "train/DEMON_SLAYER/CLIP_0001/T_S2_A.webp",
                    "rel_B": "train/DEMON_SLAYER/CLIP_0001/T_S2_B.webp",
                    "rel_C": "train/DEMON_SLAYER/CLIP_0001/T_S2_C.webp",
                    "original_path": "01_CLIPS_CANDIDATE/DS/clip1.mp4",
                },
                {
                    "triplet_id": "CLIP_0002_S1_F0001_0002_0003",
                    "clip_id": "CLIP_0002",
                    "Series_Group_ID": "JUJUTSU_KAISEN",
                    "step": "1",
                    "idx_A": "1",
                    "idx_B": "2",
                    "idx_C": "3",
                    "x0": "32",
                    "y0": "24",
                    "crop_size": str(cs),
                    "rel_A": "train/JUJUTSU_KAISEN/CLIP_0002/T_S1_A.webp",
                    "rel_B": "train/JUJUTSU_KAISEN/CLIP_0002/T_S1_B.webp",
                    "rel_C": "train/JUJUTSU_KAISEN/CLIP_0002/T_S1_C.webp",
                    "original_path": "01_CLIPS_CANDIDATE/JJK/clip2.mp4",
                },
            ]

            # Tulis patch WebP lossless dari frame sebenarnya
            for r, fdict in ((rows[0], clip1_frames), (rows[1], clip2_frames)):
                x0, y0 = int(r["x0"]), int(r["y0"])
                for lt, ik in (("A", "idx_A"), ("B", "idx_B"), ("C", "idx_C")):
                    crop = fdict[int(r[ik])][y0 : y0 + cs, x0 : x0 + cs]
                    _write_lossless_webp(p_root / r[f"rel_{lt}"], crop)

            # Bangun eval_frames_manifest.json sintetis dengan 1 triplet irisan G1 + 1 entri dev (tidak boleh dibuka!)
            g1_tid = rows[0]["triplet_id"]
            eval_entries: Dict[str, Any] = {
                g1_tid: {
                    "hw": [h, w],
                    "rel_A": f"{g1_tid}_A.png",
                    "rel_B": f"{g1_tid}_B.png",
                    "rel_C": f"{g1_tid}_C.png",
                    "sha256_A": _write_eval_png(eval_dir / f"{g1_tid}_A.png", clip1_frames[2]),
                    "sha256_B": _write_eval_png(eval_dir / f"{g1_tid}_B.png", clip1_frames[4]),
                    "sha256_C": _write_eval_png(eval_dir / f"{g1_tid}_C.png", clip1_frames[6]),
                },
                "DEV_UNTOUCHED_0001": {
                    "hw": [h, w],
                    "rel_A": "MISSING_DEV_A.png",
                    "rel_B": "MISSING_DEV_B.png",
                    "rel_C": "MISSING_DEV_C.png",
                    "sha256_A": "0" * 64,
                    "sha256_B": "0" * 64,
                    "sha256_C": "0" * 64,
                },
            }
            (eval_dir / "eval_frames_manifest.json").write_text(
                json.dumps({"schema_version": "wf30_eval_frames_png_v1", "n_triplets": 2, "triplets": eval_entries}),
                encoding="utf-8",
            )

            def _mock_decode(clip_p: Path, indices: Sequence[int]) -> Dict[int, np.ndarray]:
                src = clip1_frames if "clip1" in str(clip_p) or "CLIP_0001" in str(clip_p) else clip2_frames
                return {int(i): src[int(i)].copy() for i in indices}

            res = tf_mod.extract_train_fullframe_pngs(
                rows,
                out_dir,
                data_root=root,
                patch_root=p_root,
                eval_frames_dir=eval_dir,
                expected_hw=(h, w),
                enforce_exact_counts=False,
                expected_g1_intersection=1,
                decode_clip_frames_fn=_mock_decode,
            )
            self.assertTrue(res["audit"]["passed"])
            self.assertEqual(res["audit"]["n_triplets_extracted"], 2)
            self.assertEqual(res["audit"]["n_frames_checked"], 6)
            self.assertEqual(res["audit"]["n_temporal_ambiguous_repeat"], 1)
            self.assertEqual(res["audit"]["n_spatial_flat_frames"], 1)
            self.assertTrue(res["audit"]["g1_intersection"]["passed"])
            self.assertEqual(res["audit"]["g1_intersection"]["n_exact"], 1)
            self.assertTrue((out_dir / tf_mod.TRAIN_FULLFRAME_MANIFEST_FILENAME).is_file())
            self.assertTrue((out_dir / tf_mod.TRAIN_FULLFRAME_AUDIT_FILENAME).is_file())

            # Uji negatif G1 intersection: kompresi PNG berbeda (piksel sama tapi SHA PNG beda) -> gagal fail-closed
            bgr_b = cv2.cvtColor(clip1_frames[4], cv2.COLOR_RGB2BGR)
            ok_alt, buf_alt = cv2.imencode(".png", bgr_b, [cv2.IMWRITE_PNG_COMPRESSION, 9])
            self.assertTrue(ok_alt)
            alt_raw = bytes(buf_alt.tobytes())
            eval_dir_bad = root / "eval_cache_bad_sha"
            eval_dir_bad.mkdir()
            (eval_dir_bad / f"{g1_tid}_A.png").write_bytes((eval_dir / f"{g1_tid}_A.png").read_bytes())
            (eval_dir_bad / f"{g1_tid}_B.png").write_bytes(alt_raw)
            (eval_dir_bad / f"{g1_tid}_C.png").write_bytes((eval_dir / f"{g1_tid}_C.png").read_bytes())
            bad_ent = dict(eval_entries[g1_tid], sha256_B=tf_mod._sha256_bytes(alt_raw))
            (eval_dir_bad / "eval_frames_manifest.json").write_text(
                json.dumps({"schema_version": "wf30_eval_frames_png_v1", "n_triplets": 1, "triplets": {g1_tid: bad_ent}}),
                encoding="utf-8",
            )
            g1_bad = tf_mod.verify_g1_eval_intersection_bitwise(out_dir, eval_dir_bad, expected_intersection_count=1)
            if tf_mod._sha256_bytes(alt_raw) != eval_entries[g1_tid]["sha256_B"]:
                self.assertFalse(g1_bad["passed"])
                self.assertIn("g1_png_sha_mismatch", {e["code"] for e in g1_bad["errors"]})

            # Uji negatif ekstraksi gagal audit -> manifest TIDAK ditulis, audit JSON mencatat error, raise ValueError
            out_dir_fail = root / "train_ff_fail"
            def _mock_decode_swapped(clip_p: Path, indices: Sequence[int]) -> Dict[int, np.ndarray]:
                d = _mock_decode(clip_p, indices)
                if "CLIP_0002" in str(clip_p) or "clip2" in str(clip_p):
                    # Tukar frame 2 dan 3 -> melanggar spasial & temporal
                    if 2 in d and 3 in d:
                        d[2], d[3] = d[3], d[2]
                return d

            with self.assertRaises(ValueError):
                tf_mod.extract_train_fullframe_pngs(
                    rows,
                    out_dir_fail,
                    data_root=root,
                    patch_root=p_root,
                    expected_hw=(h, w),
                    enforce_exact_counts=False,
                    decode_clip_frames_fn=_mock_decode_swapped,
                )
            self.assertFalse((out_dir_fail / tf_mod.TRAIN_FULLFRAME_MANIFEST_FILENAME).exists())
            fail_audit = json.loads((out_dir_fail / tf_mod.TRAIN_FULLFRAME_AUDIT_FILENAME).read_text(encoding="utf-8"))
            self.assertFalse(fail_audit["passed"])
            self.assertGreater(fail_audit["n_errors"], 0)

    def test_06_loader_startup_verify_single_read_ram_sha_tamper_and_pickle(self) -> None:
        h, w, cs = 128, 160, 64
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p_root = root / "patches"
            out_dir = root / "train_ff_loader"

            frames = {i: _make_textured_frame_u8(300 + i, h, w) for i in range(7)}
            row = {
                "triplet_id": "CLIP_0100_S2_F0001_0003_0005",
                "clip_id": "CLIP_0100",
                "Series_Group_ID": "DEMON_SLAYER",
                "step": "2",
                "idx_A": "1",
                "idx_B": "3",
                "idx_C": "5",
                "x0": "24",
                "y0": "20",
                "crop_size": str(cs),
                "rel_A": "train/DEMON_SLAYER/CLIP_0100/T_A.webp",
                "rel_B": "train/DEMON_SLAYER/CLIP_0100/T_B.webp",
                "rel_C": "train/DEMON_SLAYER/CLIP_0100/T_C.webp",
                "original_path": "01_CLIPS_CANDIDATE/DS/clip100.mp4",
            }
            for lt, ik in (("A", "idx_A"), ("B", "idx_B"), ("C", "idx_C")):
                _write_lossless_webp(p_root / row[f"rel_{lt}"], frames[int(row[ik])][20 : 20 + cs, 24 : 24 + cs])

            tf_mod.extract_train_fullframe_pngs(
                [row],
                out_dir,
                data_root=root,
                patch_root=p_root,
                expected_hw=(h, w),
                enforce_exact_counts=False,
                decode_clip_frames_fn=lambda _cp, idxs: {int(i): frames[int(i)].copy() for i in idxs},
            )

            # 1) Startup verify lulus & expected_rows cocok; mismatch koordinat ditolak
            loader = tf_mod.TrainFullframeLoader(
                out_dir,
                expected_rows=[row],
                expected_hw=(h, w),
                enforce_exact_counts=False,
                verify_on_startup=True,
            )
            self.assertEqual(len(loader), 1)
            self.assertEqual(len(loader.manifest_sha256), 64)

            with self.assertRaises(ValueError):
                tf_mod.TrainFullframeLoader(
                    out_dir,
                    expected_rows=[dict(row, x0="25")],
                    expected_hw=(h, w),
                    enforce_exact_counts=False,
                )

            # 2) Uji hitung pembacaan per berkas PNG: WAJIB tepat 1 bacaan per file (3 total per triplet)
            read_counts: Dict[str, int] = {}

            def _counting_reader(fp: Path) -> bytes:
                k = fp.name
                read_counts[k] = read_counts.get(k, 0) + 1
                return fp.read_bytes()

            tid = row["triplet_id"]
            a_u8, b_u8, c_u8 = loader.load_triplet_u8(tid, read_bytes_fn=_counting_reader)
            self.assertEqual(read_counts, {f"{tid}_A.png": 1, f"{tid}_B.png": 1, f"{tid}_C.png": 1})
            self.assertTrue(np.array_equal(a_u8, frames[1]))
            self.assertTrue(np.array_equal(b_u8, frames[3]))
            self.assertTrue(np.array_equal(c_u8, frames[5]))

            # 3) Uji pickle round-trip (Windows DataLoader num_workers=2 safe)
            loader_unpickled = pickle.loads(pickle.dumps(loader))
            a2, b2, c2 = loader_unpickled.load_triplet_u8(tid)
            self.assertTrue(np.array_equal(a2, frames[1]))
            self.assertTrue(np.array_equal(b2, frames[3]))
            self.assertTrue(np.array_equal(c2, frames[5]))
            cache_dict = loader_unpickled.as_png_cache_dict()
            self.assertEqual(cache_dict["manifest_sha256"], loader.manifest_sha256)

            # 4) Uji tamper 1 byte SESUDAH startup -> akses berikutnya WAJIB ditolak fail-closed!
            target_b = out_dir / f"{tid}_B.png"
            orig_bytes = bytearray(target_b.read_bytes())
            orig_bytes[-1] ^= 0x01  # balik tepat 1 bit pada 1 byte
            target_b.write_bytes(bytes(orig_bytes))

            read_counts_tamper: Dict[str, int] = {}

            def _counting_reader_tamper(fp: Path) -> bytes:
                k = fp.name
                read_counts_tamper[k] = read_counts_tamper.get(k, 0) + 1
                return fp.read_bytes()

            with self.assertRaisesRegex(ValueError, "Tamper/SHA-256 mismatch"):
                loader.load_triplet_u8(tid, read_bytes_fn=_counting_reader_tamper)
            # Berhenti tepat saat membaca _B.png 1 kali
            self.assertEqual(read_counts_tamper.get(f"{tid}_B.png"), 1)

            # Startup ulang pada folder bertamper juga wajib ditolak
            with self.assertRaisesRegex(ValueError, "Startup SHA-256 mismatch"):
                tf_mod.verify_train_fullframe_manifest(
                    out_dir,
                    expected_hw=(h, w),
                    enforce_exact_counts=False,
                    verify_all_sha_on_startup=True,
                )

    def test_07_manifest_negative_guards_and_cli_verify_only(self) -> None:
        h, w, cs = 128, 160, 64
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p_root = root / "patches"
            out_dir = root / "train_ff_neg"
            frames = {i: _make_textured_frame_u8(500 + i, h, w) for i in range(6)}
            row = {
                "triplet_id": "CLIP_0200_S1_F0001_0002_0003",
                "clip_id": "CLIP_0200",
                "Series_Group_ID": "JUJUTSU_KAISEN",
                "step": "1",
                "idx_A": "1",
                "idx_B": "2",
                "idx_C": "3",
                "x0": "20",
                "y0": "16",
                "crop_size": str(cs),
                "rel_A": "train/JUJUTSU_KAISEN/CLIP_0200/T_A.webp",
                "rel_B": "train/JUJUTSU_KAISEN/CLIP_0200/T_B.webp",
                "rel_C": "train/JUJUTSU_KAISEN/CLIP_0200/T_C.webp",
                "original_path": "01_CLIPS_CANDIDATE/JJK/clip200.mp4",
            }
            for lt, ik in (("A", "idx_A"), ("B", "idx_B"), ("C", "idx_C")):
                _write_lossless_webp(p_root / row[f"rel_{lt}"], frames[int(row[ik])][16 : 16 + cs, 20 : 20 + cs])

            tf_mod.extract_train_fullframe_pngs(
                [row],
                out_dir,
                data_root=root,
                patch_root=p_root,
                expected_hw=(h, w),
                enforce_exact_counts=False,
                decode_clip_frames_fn=lambda _cp, idxs: {int(i): frames[int(i)].copy() for i in idxs},
            )
            man_p = out_dir / tf_mod.TRAIN_FULLFRAME_MANIFEST_FILENAME
            orig_man = json.loads(man_p.read_text(encoding="utf-8"))
            tid = row["triplet_id"]

            # 1) Alias/duplikat rel_B == rel_A pada manifest -> ditolak fail-closed
            bad_alias = json.loads(json.dumps(orig_man))
            bad_alias["triplets"][tid]["rel_B"] = bad_alias["triplets"][tid]["rel_A"]
            bad_alias["triplets"][tid]["sha256_B"] = bad_alias["triplets"][tid]["sha256_A"]
            man_p.write_text(json.dumps(bad_alias), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplikat rel_B"):
                tf_mod.verify_train_fullframe_manifest(out_dir, expected_hw=(h, w), enforce_exact_counts=False)

            # 2) original_path bertoken terlarang hold24 -> ditolak
            bad_orig = json.loads(json.dumps(orig_man))
            bad_orig["triplets"][tid]["original_path"] = "01_CLIPS_CANDIDATE/hold24/leak.mp4"
            man_p.write_text(json.dumps(bad_orig), encoding="utf-8")
            with self.assertRaises(ValueError):
                tf_mod.verify_train_fullframe_manifest(out_dir, expected_hw=(h, w), enforce_exact_counts=False)

            # 3) Series_Group_ID non-train pada manifest -> ditolak
            bad_ser = json.loads(json.dumps(orig_man))
            bad_ser["triplets"][tid]["Series_Group_ID"] = "AKUDAMA_DRIVE"
            man_p.write_text(json.dumps(bad_ser), encoding="utf-8")
            with self.assertRaises(ValueError):
                tf_mod.verify_train_fullframe_manifest(out_dir, expected_hw=(h, w), enforce_exact_counts=False)

            # Pulihkan manifest valid, uji original_path mismatch terhadap expected_rows
            man_p.write_text(json.dumps(orig_man), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "original_path"):
                tf_mod.verify_train_fullframe_manifest(
                    out_dir,
                    expected_rows=[dict(row, original_path="01_CLIPS_CANDIDATE/JJK/other.mp4")],
                    expected_hw=(h, w),
                    enforce_exact_counts=False,
                )

            # 4) Uji jalur CLI main(--verify-only) terhadap prebuilt splits nyata WF #30 (fail-closed pada dir kosong)
            splits_dir = REPO_ROOT / "09_WORK_WF30" / "data_v3"
            if (splits_dir / "wf30_train_1529_manifest.csv").is_file():
                empty_dir = root / "empty_ff"
                empty_dir.mkdir()
                with self.assertRaises(FileNotFoundError):
                    tf_mod.main(
                        [
                            "--train-fullframe-dir",
                            str(empty_dir),
                            "--splits-dir",
                            str(splits_dir),
                            "--teacher-shards-dir",
                            "",
                            "--verify-only",
                        ]
                    )


if __name__ == "__main__":
    unittest.main()
