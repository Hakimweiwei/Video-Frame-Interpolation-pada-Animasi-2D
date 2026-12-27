#!/usr/bin/env python3
"""Unit test CPU offline untuk Paket #265 (`scripts/rife_overfit_and_eval_harness.py`)."""

from __future__ import annotations

import csv
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import rife_overfit_and_eval_harness as harness  # noqa: E402


def _make_moving_box_frame(h: int, w: int, x_pos: int, y_pos: int, color=(210, 60, 45)) -> np.ndarray:
    arr = np.full((h, w, 3), 230, dtype=np.uint8)
    im = Image.fromarray(arr, mode="RGB")
    dr = ImageDraw.Draw(im)
    dr.rectangle([x_pos, y_pos, x_pos + 14, y_pos + 14], fill=color, outline=(15, 15, 20), width=2)
    return np.asarray(im, dtype=np.uint8)


def _write_synthetic_dataset(
    root: Path,
    series_list: List[str],
    n_triplets: int,
    h: int = 48,
    w: int = 48,
    include_multi_t: bool = False,
) -> Path:
    manifest = root / "manifest.csv"
    rows: List[Dict[str, object]] = []
    for i in range(n_triplets):
        ser = series_list[i % len(series_list)]
        clip_id = f"CLIP_{i // 2:04d}"
        is_mt = include_multi_t and (i % 4 == 3)
        step = 3 if is_mt else 2
        idx_a = 0
        idx_b = 1 if is_mt else 2
        idx_c = 3 if is_mt else 4
        t_true = (idx_b - idx_a) / float(idx_c - idx_a)
        tid = f"{clip_id}_S{step}_F{idx_a:04d}_{idx_b:04d}_{idx_c:04d}_{i:02d}"

        x_a = 4 + (i % 5) * 2
        dx = 6 + (i % 3) * 4  # 6, 10, 14 px -> variasi gerak LM/MM/HM
        x_c = min(w - 18, x_a + dx)
        # Buat separuh near_midpoint, separuh agak asimetris untuk menguji builder midpoint
        if i % 3 == 2:
            x_b = x_a + max(1, int(round(0.15 * (x_c - x_a))))
        else:
            x_b = x_a + int(round(t_true * (x_c - x_a)))
        y0 = 12 + (i % 4) * 3

        img_a = _make_moving_box_frame(h, w, x_a, y0)
        img_b = _make_moving_box_frame(h, w, x_b, y0)
        img_c = _make_moving_box_frame(h, w, x_c, y0)

        rel_a = f"frames/{ser}/{clip_id}/{tid}_A.png"
        rel_b = f"frames/{ser}/{clip_id}/{tid}_B.png"
        rel_c = f"frames/{ser}/{clip_id}/{tid}_C.png"
        harness.save_rgb_u8(img_a, root / rel_a)
        harness.save_rgb_u8(img_b, root / rel_b)
        harness.save_rgb_u8(img_c, root / rel_c)

        rows.append(
            {
                "triplet_id": tid,
                "clip_id": clip_id,
                "Series_Group_ID": ser,
                "step": step,
                "idx_A": idx_a,
                "idx_B": idx_b,
                "idx_C": idx_c,
                "t_pts": f"{t_true:.6f}",
                "rel_A": rel_a,
                "rel_B": rel_b,
                "rel_C": rel_c,
                "core_flow_p50_ab": float(dx * 2.0),
                "core_flow_p50_bc": float(dx * 2.0),
            }
        )

    with manifest.open("w", encoding="utf-8", newline="") as f:
        w_csv = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w_csv.writeheader()
        w_csv.writerows(rows)
    return manifest


class TestRifeOverfitAndEvalHarness(unittest.TestCase):
    def test_01_train_only_guard_and_overfit_selection(self) -> None:
        # 1a. Menolak Val dan Test pada overfit
        bad_val = [{"triplet_id": "T1", "clip_id": "C1", "Series_Group_ID": "CHAINSAW_MAN"}]
        bad_test = [{"triplet_id": "T2", "clip_id": "C2", "Series_Group_ID": "BLACK_CLOVER"}]
        bad_split = [{"triplet_id": "T3", "clip_id": "C3", "Series_Group_ID": "NARUTO_GROUP", "split": "val"}]
        with self.assertRaises(ValueError):
            harness.assert_train_only_rows(bad_val)
        with self.assertRaises(ValueError):
            harness.assert_train_only_rows(bad_test)
        with self.assertRaises(ValueError):
            harness.assert_train_only_rows(bad_split)

        # 1b. Menolak count di luar 16..32
        good_rows = [
            {
                "triplet_id": f"CLIP_{i:04d}_S2_F0000_0002_0004",
                "clip_id": f"CLIP_{i:04d}",
                "Series_Group_ID": harness.TRAIN_SERIES_GROUPS[i % len(harness.TRAIN_SERIES_GROUPS)],
                "core_flow_p50_ab": float(10 + (i % 9) * 5),
                "core_flow_p50_bc": float(10 + (i % 9) * 5),
            }
            for i in range(40)
        ]
        with self.assertRaises(ValueError):
            harness.select_overfit_triplets(good_rows, count=8)
        with self.assertRaises(ValueError):
            harness.select_overfit_triplets(good_rows, count=40)

        # 1c. Deterministik & seimbang
        s1 = harness.select_overfit_triplets(good_rows, count=24, seed=42)
        s2 = harness.select_overfit_triplets(good_rows, count=24, seed=42)
        self.assertEqual([r["triplet_id"] for r in s1], [r["triplet_id"] for r in s2])
        self.assertEqual(len({r["Series_Group_ID"] for r in s1}), len(harness.TRAIN_SERIES_GROUPS))

        # 1d. Cek read-only pada manifest Train v3 nyata (tanpa silent skip)
        real_train = harness.DEFAULT_DATA_ROOT / harness.DEFAULT_TRAIN_V3_MANIFEST_REL
        if not real_train.exists():
            self.skipTest(f"Manifest Train v3 nyata tidak tersedia: {real_train}")
        real_rows = harness.load_manifest_csv(real_train)
        picked = harness.select_overfit_triplets(real_rows, count=20, seed=42)
        self.assertEqual(len(picked), 20)
        self.assertTrue(all(r["Series_Group_ID"] in harness.TRAIN_SERIES_GROUPS for r in picked))

    def test_02_frozen_midpoint_subset_determinism_and_sha(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            man = _write_synthetic_dataset(root, list(harness.VAL_SERIES_GROUPS), n_triplets=9)
            rows = harness.load_manifest_csv(man)

            out1 = root / "mid1.json"
            out2 = root / "mid2.json"
            p1 = harness.build_frozen_midpoint_subset(rows, root, out_json=out1, data_root=root)
            p2 = harness.build_frozen_midpoint_subset(rows, root, out_json=out2, data_root=root)
            self.assertEqual(p1["subset_sha256"], p2["subset_sha256"])
            self.assertEqual(p1["near_midpoint_ids"], p2["near_midpoint_ids"])
            self.assertEqual(p1["computed_from"], "A_B_C_ONLY_NO_MODEL_OUTPUT")
            self.assertGreater(p1["near_midpoint_count"], 0)
            self.assertLess(p1["near_midpoint_count"], len(rows))

            # Guard overwrite=False menolak menimpa subset yang sudah ada
            with self.assertRaises(FileExistsError):
                harness.build_frozen_midpoint_subset(rows, root, out_json=out1, data_root=root, overwrite=False)

            verified = harness.verify_frozen_midpoint_subset(out1)
            self.assertEqual(verified["subset_sha256"], p1["subset_sha256"])

            # Mutasi near_midpoint_ids tanpa mengubah records harus gagal verifikasi
            tampered_ids = json.loads(out2.read_text(encoding="utf-8"))
            tampered_ids["near_midpoint_ids"] = []
            out2.write_text(json.dumps(tampered_ids), encoding="utf-8")
            with self.assertRaises(ValueError):
                harness.verify_frozen_midpoint_subset(out2)

            # Mutasi 1 bit di JSON harus gagal verifikasi SHA
            tampered = json.loads(out1.read_text(encoding="utf-8"))
            tampered["records"][0]["near_midpoint"] = not tampered["records"][0]["near_midpoint"]
            out1.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaises(ValueError):
                harness.verify_frozen_midpoint_subset(out1)

            # Kebocoran Test ke Val wajib ditolak
            test_leak = list(rows) + [{"triplet_id": "LEAK", "Series_Group_ID": "UNDEAD_UNLUCK"}]
            with self.assertRaises(ValueError):
                harness.assert_val_only_rows(test_leak)

    def test_03_official_ranking_sterile_from_oracle(self) -> None:
        clean = {
            "pretrained": {"lpips": 0.18, "psnr": 28.0, "edge_err": 0.08},
            "best_ft_b0": {"lpips": 0.15, "psnr": 29.0, "edge_err": 0.07},
            "candidate": {"lpips": 0.12, "psnr": 30.0, "edge_err": 0.05},
        }
        ranked = harness.rank_official_models(clean, primary_metric="lpips", lower_is_better=True)
        self.assertEqual([r["model"] for r in ranked], ["candidate", "best_ft_b0", "pretrained"])

        # Dilarang memakai metrik oracle sebagai primary_metric
        for bad_metric in ("best_of_t_lpips", "post_align_lpips", "oracle_score"):
            with self.assertRaises(ValueError):
                harness.rank_official_models(clean, primary_metric=bad_metric)

        # Dilarang memasukkan field oracle ke summary resmi
        contaminated = {
            **clean,
            "candidate": {**clean["candidate"], "best_of_t_lpips": 0.05},
        }
        with self.assertRaises(ValueError):
            harness.rank_official_models(contaminated, primary_metric="lpips")

    def test_04_blind_ab_key_outside_rater_dir_and_dual_references(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rater_dir = root / "rater_pack"
            img_p = _make_moving_box_frame(32, 32, 4, 4, color=(200, 50, 50))
            img_b = _make_moving_box_frame(32, 32, 6, 4, color=(50, 200, 50))
            img_c = _make_moving_box_frame(32, 32, 8, 4, color=(50, 50, 200))
            preds = {
                "pretrained": {"U1": img_p, "U2": img_p},
                "best_ft_b0": {"U1": img_b, "U2": img_b},
                "candidate": {"U1": img_c, "U2": img_c},
            }

            # key_path di dalam rater_dir WAJIB ditolak
            with self.assertRaises(ValueError):
                harness.package_blind_ab_comparisons(
                    "candidate",
                    "pretrained",
                    "best_ft_b0",
                    preds,
                    ["U1", "U2"],
                    rater_dir=rater_dir,
                    key_path=rater_dir / "key.json",
                )

            # key_path di luar rater_dir berhasil & membandingkan vs pretrained + best_ft_b0
            key_path = root / "sealed_key.json"
            info = harness.package_blind_ab_comparisons(
                "candidate",
                "pretrained",
                "best_ft_b0",
                preds,
                ["U1", "U2"],
                rater_dir=rater_dir,
                key_path=key_path,
                seed=77,
            )
            self.assertTrue(key_path.exists())
            self.assertTrue(key_path.with_suffix(".json.sha256").exists())
            self.assertEqual(info["comparisons"], ["vs_pretrained", "vs_best_ft_b0"])
            self.assertEqual(info["total_items"], 4)

            # Pastikan rater_sheet.csv 100% blind (tidak membocorkan nama model mana pun)
            sheet_txt = (rater_dir / "rater_sheet.csv").read_text(encoding="utf-8")
            self.assertNotIn("candidate", sheet_txt)
            self.assertNotIn("pretrained", sheet_txt)
            self.assertNotIn("best_ft_b0", sheet_txt)
            self.assertIn("pair_01", sheet_txt)
            self.assertIn("pair_02", sheet_txt)
            # Verifikasi kunci tersegel di luar rater_dir mencatat kedua referensi
            key_data = json.loads(key_path.read_text(encoding="utf-8"))
            self.assertEqual(
                {e["comparison"] for e in key_data["entries"]},
                {"vs_pretrained", "vs_best_ft_b0"},
            )

    def test_05_post_align_two_mandatory_controls(self) -> None:
        # 5a. Kontrol valid harus lulus (clean_shifted lolos & broken_lineart tetap terdeteksi rusak)
        res_ok = harness.validate_post_align_controls(harness.default_proxy_lpips_u8)
        self.assertEqual(res_ok["label"], harness.ORACLE_DIAGNOSTIC_LABEL)
        self.assertFalse(res_ok["allowed_for_official_ranking"])
        self.assertEqual(res_ok["status"], "CONTROLS_PASSED")
        self.assertTrue(res_ok["controls_passed"])
        self.assertTrue(res_ok["clean_shifted_frame"]["passed"])
        self.assertTrue(res_ok["broken_lineart"]["passed"])

        # 5b. Jika kontrol 1 gagal (aligner tidak meluruskan shift) -> INVALID_CONTROLS_FAILED
        def _broken_align_noop(pred_u8, gt_u8, lpips_fn, max_shift_px):
            raw = float(lpips_fn(pred_u8, gt_u8))
            return {"raw_lpips": raw, "post_align_lpips": raw, "shift_dx": 0.0, "shift_dy": 0.0}

        res_fail1 = harness.validate_post_align_controls(
            harness.default_proxy_lpips_u8, align_fn=_broken_align_noop
        )
        self.assertEqual(res_fail1["status"], harness.INVALID_CONTROLS_STATUS)
        self.assertFalse(res_fail1["controls_passed"])
        self.assertFalse(res_fail1["clean_shifted_frame"]["passed"])

        # 5c. Jika kontrol 2 gagal (aligner curang menutupi broken_lineart jadi 0.0) -> INVALID_CONTROLS_FAILED
        def _cheating_align(pred_u8, gt_u8, lpips_fn, max_shift_px):
            raw = float(lpips_fn(pred_u8, gt_u8))
            return {"raw_lpips": raw, "post_align_lpips": 0.0, "shift_dx": 0.0, "shift_dy": 0.0}

        res_fail2 = harness.validate_post_align_controls(
            harness.default_proxy_lpips_u8, align_fn=_cheating_align
        )
        self.assertEqual(res_fail2["status"], harness.INVALID_CONTROLS_STATUS)
        self.assertFalse(res_fail2["controls_passed"])
        self.assertFalse(res_fail2["broken_lineart"]["passed"])

    def test_06_synthetic_overfit_and_eval_dry_run_cpu(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 6a. Dry-run overfit 16 triplet Train sintetis
            train_dir = root / "train_ds"
            train_man = _write_synthetic_dataset(
                train_dir, list(harness.TRAIN_SERIES_GROUPS[:4]), n_triplets=16, h=32, w=32
            )
            ov_out = root / "overfit_out"
            ov_rep = harness.run_overfit(
                train_manifest_csv=train_man,
                patch_root=train_dir,
                out_dir=ov_out,
                data_root=root,
                count=16,
                steps=25,
                batch_size=8,
                seed=42,
                log_every=5,
                panel_count=2,
                device="cpu",
                model_factory="tiny_conv",
                lpips_fn=harness.default_proxy_lpips_u8,
            )
            self.assertEqual(ov_rep["count"], 16)
            self.assertEqual(ov_rep["lpips_metric_name"], "lpips_proxy_cpu")
            self.assertLess(ov_rep["end_metrics"]["loss"], ov_rep["start_metrics"]["loss"])
            self.assertGreater(ov_rep["end_metrics"]["psnr"], ov_rep["start_metrics"]["psnr"])
            self.assertTrue((ov_out / "overfit_selection.json").exists())
            self.assertTrue((ov_out / "overfit_curve.csv").exists())
            self.assertTrue((ov_out / "overfit_curve.png").exists())
            self.assertTrue((ov_out / "overfit_report.json").exists())
            self.assertEqual(len(ov_rep["panels"]), 2)

            # 6b. Dry-run eval Resmi + Diagnostik (ORACLE_DIAGNOSTIC_ONLY) + Blind A/B
            val_dir = root / "val_ds"
            val_man = _write_synthetic_dataset(
                val_dir,
                list(harness.VAL_SERIES_GROUPS),
                n_triplets=8,
                h=48,
                w=48,
                include_multi_t=True,
            )
            ev_out = root / "eval_out"

            def _blend(a: np.ndarray, c: np.ndarray, t: float) -> np.ndarray:
                return np.clip((1.0 - t) * a.astype(np.float32) + t * c.astype(np.float32), 0, 255).astype(np.uint8)

            def _noisy_blend(a: np.ndarray, c: np.ndarray, t: float) -> np.ndarray:
                b = _blend(a, c, t).astype(np.int32)
                return np.clip(b + 12, 0, 255).astype(np.uint8)

            res = harness.run_eval(
                val_manifest_csv=val_man,
                frame_root=val_dir,
                out_dir=ev_out,
                data_root=root,
                models={
                    "pretrained": _noisy_blend,
                    "best_ft_b0": _blend,
                    "candidate": _blend,
                },
                lpips_fn=harness.default_proxy_lpips_u8,
                ab_count=4,
                ab_format="png",
                dry_run_mock=True,
                seed=123,
            )
            off = res["official_report"]
            ora = res["oracle_diagnostics"]
            self.assertEqual(off["mode"], harness.DRY_RUN_MOCK_MODE)
            self.assertFalse(off["official_valid"])
            self.assertTrue(off["is_mock"])
            self.assertFalse(off["oracle_used"])
            self.assertIsNone(off["models"]["candidate"]["peak_vram_mib"])
            self.assertGreater(off["models"]["candidate"]["multi_t_3x4x_subset"]["n"], 0)
            self.assertEqual(off["official_ranking"][-1]["model"], "pretrained")
            self.assertIsNotNone(off["blind_ab"])
            self.assertEqual(ora["label"], harness.ORACLE_DIAGNOSTIC_LABEL)
            self.assertFalse(ora["allowed_for_official_ranking"])
            self.assertEqual(ora["post_align_controls"]["status"], "CONTROLS_PASSED")
            self.assertTrue((ev_out / "official_report.json").exists())
            self.assertTrue((ev_out / "oracle_diagnostics.json").exists())
            self.assertTrue((ev_out / "frozen_val_near_midpoint_subset.json").exists())
            self.assertTrue((ev_out / "sealed_blind_ab_key.json").exists())
            self.assertTrue((ev_out / "blind_ab_rater_pack" / "rater_sheet.csv").exists())
            self.assertTrue((ev_out / "blind_ab_rater_pack" / "clip_manifest.json").exists())

            # 6c. Guardrail direktori beku
            with self.assertRaises(ValueError):
                harness.assert_not_frozen_output(
                    harness.DEFAULT_DATA_ROOT,
                    harness.DEFAULT_DATA_ROOT / "06_CHECKPOINTS" / "bad_out",
                )

    def test_07_official_mode_rejects_mock_and_dry_run_stamps_not_official(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            val_dir = root / "val_ds"
            val_man = _write_synthetic_dataset(val_dir, list(harness.VAL_SERIES_GROUPS), n_triplets=6, h=32, w=32)

            # 7a. CLI eval tanpa --dry-run-mock dan tanpa checkpoint wajib gagal keras
            with self.assertRaises(ValueError):
                harness.main(
                    [
                        "eval",
                        "--data-root",
                        str(root),
                        "--val-manifest",
                        str(val_man),
                        "--frame-root",
                        str(val_dir),
                        "--out-dir",
                        str(root / "out_no_ckpt"),
                        "--ab-format",
                        "png",
                    ]
                )

            # 7b. run_eval mode resmi menolak fungsi inferensi berlabel _is_mock=True
            mock_fn = harness._make_mock_infer_fn(bias=0.0)
            with self.assertRaises(ValueError):
                harness.run_eval(
                    val_manifest_csv=val_man,
                    frame_root=val_dir,
                    out_dir=root / "out_reject_mock",
                    data_root=root,
                    models={"pretrained": mock_fn, "best_ft_b0": mock_fn, "candidate": mock_fn},
                    lpips_fn=harness.default_proxy_lpips_u8,
                    dry_run_mock=False,
                )

            # 7c. Mode resmi tanpa paket `lpips` wajib hard-fail (tidak boleh silent fallback ke proxy)
            def _real_like(a: np.ndarray, c: np.ndarray, t: float) -> np.ndarray:
                return a.copy()

            val_dir_80 = root / "val_ds_80_lpips"
            val_man_80 = _write_synthetic_dataset(
                val_dir_80, list(harness.VAL_SERIES_GROUPS), n_triplets=80, h=24, w=24, include_multi_t=False
            )
            val_rows_80 = harness.load_manifest_csv(val_man_80)
            for r in val_rows_80:
                r["t_pts"] = "0.5"
                r["t_source"] = "ffprobe_pts"
                r["video_path"] = f"02_CLIPS_APPROVED/clips/{r['Series_Group_ID']}/{r['clip_id']}.mp4"
            with val_man_80.open("w", encoding="utf-8", newline="") as f:
                w_csv = csv.DictWriter(f, fieldnames=list(val_rows_80[0].keys()))
                w_csv.writeheader()
                w_csv.writerows(val_rows_80)
            clip_by_ser_80: Dict[str, str] = {}
            for r in val_rows_80:
                clip_by_ser_80.setdefault(r["Series_Group_ID"], r["clip_id"])
            # Buat multi-t manifest sintetis mencakup 3x & 4x lintas 3 seri Val agar lolos gate sebelum cek LPIPS
            mt_dir = root / "mt_lpips"
            mt_rows_lp: List[Dict[str, object]] = []
            for idx, ser in enumerate(harness.VAL_SERIES_GROUPS):
                for fac, t_num, t_val, bk in (
                    (3, 1, 1.0 / 3.0, "3x"),
                    (4, 1, 0.25, "4x_non_midpoint"),
                    (4, 2, 0.5, "4x_midpoint"),
                ):
                    tid = f"MT_{idx}_{fac}_{bk}"
                    im = _make_moving_box_frame(24, 24, 4, 4)
                    for ch in ("A", "B", "C"):
                        harness.save_rgb_u8(im, mt_dir / f"{tid}_{ch}.png")
                    mt_rows_lp.append(
                        {
                            "triplet_id": tid,
                            "clip_id": clip_by_ser_80[ser],
                            "Series_Group_ID": ser,
                            "step": fac,
                            "multi_t_factor": fac,
                            "multi_t_bucket": bk,
                            "t_num": t_num,
                            "idx_A": 0,
                            "idx_B": t_num,
                            "idx_C": fac,
                            "t_pts": f"{t_val:.6f}",
                            "t_source": "ffprobe_pts",
                            "rel_A": f"{tid}_A.png",
                            "rel_B": f"{tid}_B.png",
                            "rel_C": f"{tid}_C.png",
                        }
                    )
            mt_man_lp = mt_dir / "mt.csv"
            with mt_man_lp.open("w", encoding="utf-8", newline="") as f:
                w_csv = csv.DictWriter(f, fieldnames=list(mt_rows_lp[0].keys()))
                w_csv.writeheader()
                w_csv.writerows(mt_rows_lp)

            def _cfr_probe_80(vp, max_frames=None):
                n = 10 if max_frames is None else min(int(max_frames), 10)
                return {
                    "frame_pts": [i / 24.0 for i in range(n)],
                    "n_frames": n,
                    "missing_pts_count": 0,
                    "monotonic": True,
                    "is_cfr": True,
                }

            with mock.patch.dict(sys.modules, {"lpips": None}):
                with self.assertRaises(RuntimeError):
                    harness.run_eval(
                        val_manifest_csv=val_man_80,
                        frame_root=val_dir_80,
                        out_dir=root / "out_no_lpips",
                        data_root=root,
                        models={"pretrained": _real_like, "best_ft_b0": _real_like, "candidate": _real_like},
                        multi_t_manifest_csv=mt_man_lp,
                        pts_probe_fn=_cfr_probe_80,
                        ab_format="video",
                        ab_video_frame_iter_fn=lambda *a, **kw: iter([]),
                        lpips_fn=None,
                        dry_run_mock=False,
                    )

            # 7d. CLI eval --dry-run-mock berjalan sukses & mencap DRY_RUN_MOCK_NOT_OFFICIAL
            dry_out = root / "out_dry_cli"
            rc = harness.main(
                [
                    "eval",
                    "--data-root",
                    str(root),
                    "--val-manifest",
                    str(val_man),
                    "--frame-root",
                    str(val_dir),
                    "--out-dir",
                    str(dry_out),
                    "--dry-run-mock",
                    "--ab-count",
                    "4",
                    "--ab-format",
                    "png",
                    "--skip-oracle",
                ]
            )
            self.assertEqual(rc, 0)
            rep = json.loads((dry_out / "official_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["mode"], harness.DRY_RUN_MOCK_MODE)
            self.assertFalse(rep["official_valid"])
            self.assertTrue(rep["is_mock"])

    def test_08_ifnet_checkpoint_loader_prefixes_strict_and_distinct_outputs(self) -> None:
        import torch
        from model.IFNet_HDv3 import IFNet

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            torch.manual_seed(7)
            net_a = IFNet().eval()
            sd_a = net_a.state_dict()

            # Format 1: 08f/08g (`{"model": {"flownet." + k: v}}`)
            ckpt_flownet = root / "ema_08f.pt"
            torch.save({"model": {f"flownet.{k}": v.clone() for k, v in sd_a.items()}}, ckpt_flownet)

            # Format 2: pretrained (`{"module." + k: v}`) dengan bobot berbeda (init seed berbeda, finite)
            ckpt_module = root / "pretrained_flownet.pkl"
            torch.manual_seed(99)
            net_b = IFNet().eval()
            sd_b = {f"module.{k}": v.clone() for k, v in net_b.state_dict().items()}
            torch.save(sd_b, ckpt_module)

            # Format 3: rusak (hilang 1 kunci) -> wajib RuntimeError (strict=True)
            ckpt_broken = root / "broken.pt"
            broken_sd = dict(sd_a)
            first_key = next(iter(broken_sd.keys()))
            del broken_sd[first_key]
            torch.save({"state_dict": broken_sd}, ckpt_broken)
            with self.assertRaises(RuntimeError):
                harness.load_ifnet_checkpoint(ckpt_broken, device="cpu")

            # Format 4: kunci tak dikenal -> wajib RuntimeError
            ckpt_extra = root / "extra.pt"
            extra_sd = dict(sd_a)
            extra_sd["bogus.weight"] = torch.zeros(1)
            torch.save(extra_sd, ckpt_extra)
            with self.assertRaises(RuntimeError):
                harness.load_ifnet_checkpoint(ckpt_extra, device="cpu")

            # Inferensi nyata kedua checkpoint valid menghasilkan output berbeda
            infer_a = harness.build_ifnet_infer_fn(ckpt_flownet, device="cpu")
            infer_b = harness.build_ifnet_infer_fn(ckpt_module, device="cpu")
            self.assertFalse(getattr(infer_a, "_is_mock", True))
            self.assertFalse(getattr(infer_b, "_is_mock", True))

            img_a = _make_moving_box_frame(64, 64, 8, 16)
            img_c = _make_moving_box_frame(64, 64, 24, 16)
            out_a = infer_a(img_a, img_c, 0.5)
            out_b = infer_b(img_a, img_c, 0.5)
            self.assertEqual(out_a.shape, (64, 64, 3))
            self.assertEqual(out_b.shape, (64, 64, 3))
            self.assertEqual(out_a.dtype, np.uint8)
            self.assertGreater(float(np.mean(np.abs(out_a.astype(np.float32) - out_b.astype(np.float32)))), 0.1)

    def test_09_streaming_eval_no_full_preload_and_cpu_peak_vram_none(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            val_dir = root / "val_ds"
            val_man = _write_synthetic_dataset(val_dir, list(harness.VAL_SERIES_GROUPS), n_triplets=9, h=32, w=32)

            # Lacak urutan pemanggilan load_rgb_u8 vs infer_fn untuk membuktikan streaming per triplet
            events: List[str] = []
            orig_load = harness.load_rgb_u8

            def _tracked_load(p: Path) -> np.ndarray:
                events.append("load")
                return orig_load(p)

            def _tracked_infer(a: np.ndarray, c: np.ndarray, t: float) -> np.ndarray:
                events.append("infer")
                return np.clip((1.0 - t) * a.astype(np.float32) + t * c.astype(np.float32), 0, 255).astype(np.uint8)

            # Bangun subset midpoint lebih dulu agar pengukuran events murni fase eval
            mid_json = root / "mid.json"
            harness.build_frozen_midpoint_subset(
                harness.load_manifest_csv(val_man),
                val_dir,
                out_json=mid_json,
                data_root=root,
                val_manifest_sha256=harness.sha256_file(val_man),
            )

            with mock.patch.object(harness, "load_rgb_u8", side_effect=_tracked_load):
                res = harness.run_eval(
                    val_manifest_csv=val_man,
                    frame_root=val_dir,
                    out_dir=root / "stream_out",
                    data_root=root,
                    models={"candidate": _tracked_infer},
                    frozen_midpoint_json=mid_json,
                    lpips_fn=harness.default_proxy_lpips_u8,
                    dry_run_mock=True,
                    run_oracle_diagnostics=False,
                )

            # Streaming: 3 load (A, B, C) langsung diikuti 1 infer sebelum load triplet berikutnya
            # (bukan 27 load berturut-turut di awal seperti preload!)
            self.assertEqual(events[:4], ["load", "load", "load", "infer"])
            self.assertTrue(res["official_report"]["streaming_eval"])
            self.assertIsNone(res["official_report"]["models"]["candidate"]["peak_vram_mib"])

    def test_10_val_v3_bom_csv_no_t_pts_and_multi_t_3x4x_on_twos_builder(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 10a. CSV utf-8-sig (BOM) tanpa kolom t_pts, step ∈ {1, 2} seperti Val v3 nyata
            bom_csv = root / "val_v3_bom.csv"
            with bom_csv.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(
                    f,
                    fieldnames=["triplet_id", "clip_id", "Series_Group_ID", "step", "idx_A", "idx_B", "idx_C"],
                )
                w.writeheader()
                w.writerow(
                    {
                        "triplet_id": "T_S1",
                        "clip_id": "C1",
                        "Series_Group_ID": "CHAINSAW_MAN",
                        "step": 1,
                        "idx_A": 10,
                        "idx_B": 11,
                        "idx_C": 12,
                    }
                )
                w.writerow(
                    {
                        "triplet_id": "T_S2",
                        "clip_id": "C1",
                        "Series_Group_ID": "FIRE_FORCE",
                        "step": 2,
                        "idx_A": 20,
                        "idx_B": 22,
                        "idx_C": 24,
                    }
                )
            rows = harness.load_manifest_csv(bom_csv)
            self.assertIn("triplet_id", rows[0])  # BOM terkelupas bersih
            self.assertAlmostEqual(harness.resolve_official_timestep(rows[0]), 0.5)
            self.assertAlmostEqual(harness.resolve_official_timestep(rows[1]), 0.5)
            self.assertAlmostEqual(
                harness.resolve_official_timestep(rows[0], pts_cache={"T_S1": 0.42}),
                0.42,
            )

            # 10b. Builder GT 3x/4x dengan urutan frame anime on-twos (tiap pose diulang 2x)
            unique_poses = [_make_moving_box_frame(48, 48, 4 + i * 6, 16) for i in range(5)]
            on_twos_frames: List[np.ndarray] = []
            for pose in unique_poses:
                on_twos_frames.append(pose.copy())
                on_twos_frames.append(pose.copy())  # duplikat on-twos

            dedup = harness.deduplicate_on_twos_frames(on_twos_frames, dup_mae_thresh=0.8)
            self.assertEqual(len(dedup), 5)

            samples = harness.extract_multi_t_3x4x_samples_from_frames(
                on_twos_frames,
                clip_id="CLIP_VAL_01",
                series_group_id="TOKYO_GHOUL",
                dup_mae_thresh=0.8,
            )
            ts = sorted(round(float(s["t_pts"]), 4) for s in samples)
            self.assertEqual(ts, [0.25, 0.3333, 0.5, 0.6667, 0.75])
            self.assertEqual(
                {s["multi_t_bucket"] for s in samples},
                {"3x", "4x_non_midpoint", "4x_midpoint"},
            )
            self.assertTrue(all(harness.is_multi_t_3x4x(s, float(s["t_pts"])) for s in samples))

    def test_11_blind_ab_default_40_stratified_random_and_dual_refs(self) -> None:
        self.assertEqual(harness.DEFAULT_BLIND_AB_COUNT, 40)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            val_dir = root / "val_ds_80"
            # 80 baris = 40 clip_id unik (2 triplet/clip) agar aturan maks 1 unit/clip_id terpenuhi tepat 40
            val_man = _write_synthetic_dataset(
                val_dir,
                list(harness.VAL_SERIES_GROUPS),
                n_triplets=80,
                h=24,
                w=24,
            )
            rows = harness.load_manifest_csv(val_man)
            seq_first_40 = [r["triplet_id"] for r in rows[:40]]
            picked1 = harness.select_blind_ab_units(rows, ab_count=40, seed=20261212, require_min_unique_clips=True)
            picked2 = harness.select_blind_ab_units(rows, ab_count=40, seed=20261212, require_min_unique_clips=True)

            # Deterministik, tepat 40 unik (40 clip_id unik), terstratifikasi di 3 seri Val, dan BUKAN 40 baris pertama berurutan
            self.assertEqual(len(picked1), 40)
            self.assertEqual(len(set(picked1)), 40)
            self.assertEqual(picked1, picked2)
            self.assertNotEqual(picked1, seq_first_40)
            self.assertNotEqual(set(picked1), set(seq_first_40))
            by_tid = {r["triplet_id"]: r["Series_Group_ID"] for r in rows}
            clip_by_tid = {r["triplet_id"]: r["clip_id"] for r in rows}
            self.assertEqual(len({clip_by_tid[t] for t in picked1}), 40)
            self.assertEqual({by_tid[t] for t in picked1}, set(harness.VAL_SERIES_GROUPS))

            # Jalankan run_eval dengan default ab_count=40 dan verifikasi 80 item (40 x 2 referensi)
            def _b(bias: float):
                def _f(a: np.ndarray, c: np.ndarray, t: float) -> np.ndarray:
                    return np.clip(0.5 * a.astype(np.float32) + 0.5 * c.astype(np.float32) + bias, 0, 255).astype(np.uint8)
                return _f

            out_dir = root / "eval_ab40"
            res = harness.run_eval(
                val_manifest_csv=val_man,
                frame_root=val_dir,
                out_dir=out_dir,
                data_root=root,
                models={"pretrained": _b(8.0), "best_ft_b0": _b(3.0), "candidate": _b(0.0)},
                lpips_fn=harness.default_proxy_lpips_u8,
                ab_format="png",
                dry_run_mock=True,
                run_oracle_diagnostics=False,
            )
            ab = res["official_report"]["blind_ab"]
            self.assertEqual(ab["unit_count"], 40)
            self.assertEqual(ab["total_items"], 80)
            self.assertEqual(ab["comparisons"], ["vs_pretrained", "vs_best_ft_b0"])
            key_p = Path(ab["key_path"])
            rater_p = Path(ab["rater_dir"])
            self.assertFalse(harness._is_subpath(key_p, rater_p))
            self.assertTrue(key_p.exists())
            self.assertTrue(key_p.with_suffix(".json.sha256").exists())
            sheet_txt = (rater_p / "rater_sheet.csv").read_text(encoding="utf-8")
            self.assertNotIn("pretrained", sheet_txt)
            self.assertNotIn("best_ft_b0", sheet_txt)
            self.assertNotIn("candidate", sheet_txt)

    def test_12_real_checkpoints_flownet_and_ema_step750_cpu_and_candidate_factory(self) -> None:
        import torch

        # 12a. Uji baca CPU read-only langsung pada checkpoint asli di disk (158/158 kunci cocok, strict=True; tanpa silent skip)
        real_pre = harness.DEFAULT_DATA_ROOT / "06_CHECKPOINTS/pretrained/flownet.pkl"
        real_ft = (
            harness.DEFAULT_DATA_ROOT
            / "08_VISUAL_COMPARISON/V3_PILOT_NOBG_FT/checkpoints/ft_fullbg/seed_42/ema_step750.pt"
        )
        if not real_pre.exists() or not real_ft.exists():
            self.skipTest(f"Checkpoint nyata tidak tersedia: {real_pre}, {real_ft}")
        net_pre = harness.load_ifnet_checkpoint(real_pre, device="cpu")
        self.assertEqual(len(net_pre.state_dict()), 158)
        net_ft = harness.load_ifnet_checkpoint(real_ft, device="cpu")
        self.assertEqual(len(net_ft.state_dict()), 158)

        # 12b. Tolak kolisi kunci pasca-normalisasi prefiks
        with self.assertRaises(RuntimeError):
            harness.normalize_ifnet_state_dict(
                {
                    "module.encode.cnn0.weight": torch.zeros(1),
                    "flownet.encode.cnn0.weight": torch.ones(1),
                }
            )

        # 12c. Pastikan hanya teacher.* & caltime.* yang dibuang; cabang asing tetap ditolak
        sd_with_teacher = {"module.teacher.conv0.weight": torch.zeros(1), "module.caltime.0.weight": torch.zeros(1), "module.encode.cnn0.weight": torch.zeros(1)}
        cleaned = harness.normalize_ifnet_state_dict(sd_with_teacher)
        self.assertEqual(list(cleaned.keys()), ["encode.cnn0.weight"])

        # 12d. Custom --candidate-factory (non-IFNet Milestone 2)
        def _custom_factory(ckpt_path, device):
            def _infer(a: np.ndarray, c: np.ndarray, t: float) -> np.ndarray:
                return a.copy()
            return _infer

        cand_fn = harness.resolve_candidate_eval_factory(_custom_factory, device="cpu", ckpt_path=None)
        img = _make_moving_box_frame(32, 32, 4, 4)
        self.assertTrue(np.array_equal(cand_fn(img, img, 0.5), img))

    def test_13_multi_t_exact_index_ratio_0_2_5_and_eval_wiring(self) -> None:
        # 13a. Ritme campur on-2s/on-3s: pose unik pada indeks asli (0, 2, 5, 7) -> (ib-ia)/(ic-ia) = (2-0)/(5-0) = 0.4!
        p0 = _make_moving_box_frame(48, 48, 4, 16)
        p1 = _make_moving_box_frame(48, 48, 12, 16)
        p2 = _make_moving_box_frame(48, 48, 20, 16)
        p3 = _make_moving_box_frame(48, 48, 28, 16)
        # Indeks: 0=p0, 1=p0(dup), 2=p1, 3=p1(dup), 4=p1(dup), 5=p2, 6=p2(dup), 7=p3
        mixed_frames = [p0, p0.copy(), p1, p1.copy(), p1.copy(), p2, p2.copy(), p3]
        samples = harness.extract_multi_t_3x4x_samples_from_frames(
            mixed_frames,
            clip_id="CLIP_MIXED",
            series_group_id="CHAINSAW_MAN",
            dup_mae_thresh=0.8,
        )
        # Jendela 3x pertama memakai indeks unik (0, 2, 5, 7) -> ia=0, ic=7; ib=2 -> 2/7; ib=5 -> 5/7
        self.assertEqual(len(samples), 2)
        self.assertEqual((samples[0]["idx_A"], samples[0]["idx_B"], samples[0]["idx_C"]), (0, 2, 7))
        self.assertAlmostEqual(samples[0]["t_pts"], 2.0 / 7.0, places=6)
        self.assertAlmostEqual(samples[1]["t_pts"], 5.0 / 7.0, places=6)
        self.assertAlmostEqual(samples[0]["t_nominal_ratio"], 1.0 / 3.0, places=6)

        # Kasus eksplisit indeks (0, 2, 4, 5) -> jendela (0, 2, 5) pada 4 frame unik (ia=0, ib=2, ic=5) => t = 0.4!
        mixed_025 = [p0, p0.copy(), p1, p1.copy(), p2, p3]  # unique at 0, 2, 4, 5 -> ia=0, ib=2, ic=5 => 2/5 = 0.4
        s025 = harness.extract_multi_t_3x4x_samples_from_frames(
            mixed_025,
            clip_id="CLIP_025",
            series_group_id="CHAINSAW_MAN",
            dup_mae_thresh=0.8,
        )
        self.assertEqual((s025[0]["idx_A"], s025[0]["idx_B"], s025[0]["idx_C"]), (0, 2, 5))
        self.assertAlmostEqual(s025[0]["t_pts"], 0.4, places=6)

        # 13b. Wiring --multi-t-manifest ke run_eval mengisi multi_t_3x4x_subset["n"] > 0
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            val_dir = root / "val_s12"
            val_man = _write_synthetic_dataset(
                val_dir, list(harness.VAL_SERIES_GROUPS), n_triplets=6, h=32, w=32, include_multi_t=False
            )
            mt_dir = root / "mt_ds"
            mt_man = _write_synthetic_dataset(
                mt_dir, list(harness.VAL_SERIES_GROUPS), n_triplets=4, h=32, w=32, include_multi_t=True
            )

            def _id_blend(a: np.ndarray, c: np.ndarray, t: float) -> np.ndarray:
                return np.clip((1.0 - t) * a.astype(np.float32) + t * c.astype(np.float32), 0, 255).astype(np.uint8)

            res = harness.run_eval(
                val_manifest_csv=val_man,
                frame_root=val_dir,
                out_dir=root / "eval_mt_wired",
                data_root=root,
                models={"candidate": _id_blend},
                lpips_fn=harness.default_proxy_lpips_u8,
                multi_t_manifest_csv=mt_man,
                dry_run_mock=True,
                run_oracle_diagnostics=False,
            )
            self.assertEqual(res["official_report"]["models"]["candidate"]["multi_t_3x4x_subset"]["n"], 4)

    def test_14_blind_ab_unique_clips_guard_and_real_val_v3_40_clips(self) -> None:
        # 14a. 60 baris tapi hanya 20 clip_id unik -> maks 1/clip_id, dan mode resmi wajib ValueError!
        dup_clip_rows = [
            {
                "triplet_id": f"C{i % 20:02d}_T{i:03d}",
                "clip_id": f"CLIP_{i % 20:02d}",
                "Series_Group_ID": harness.VAL_SERIES_GROUPS[i % 3],
                "motion_stratum": ("LM", "MM", "HM")[i % 3],
            }
            for i in range(60)
        ]
        loose = harness.select_blind_ab_units(dup_clip_rows, ab_count=40, seed=42, require_min_unique_clips=False)
        self.assertEqual(len(loose), 20)
        with self.assertRaises(ValueError):
            harness.select_blind_ab_units(dup_clip_rows, ab_count=40, seed=42, require_min_unique_clips=True)

        # 14b. Cek read-only pada val_v3_clean_manifest.csv asli: tepat 40 unit dari 40 clip_id unik lintas 3 seri Val
        real_val = harness.DEFAULT_DATA_ROOT / harness.DEFAULT_VAL_V3_MANIFEST_REL
        if not real_val.exists():
            self.skipTest(f"Manifest Val v3 nyata tidak tersedia: {real_val}")
        real_rows = harness.load_manifest_csv(real_val)
        picked = harness.select_blind_ab_units(real_rows, ab_count=40, seed=20261212, require_min_unique_clips=True)
        self.assertEqual(len(picked), 40)
        clip_map = {r["triplet_id"]: r["clip_id"] for r in real_rows}
        ser_map = {r["triplet_id"]: r["Series_Group_ID"] for r in real_rows}
        self.assertEqual(len({clip_map[t] for t in picked}), 40)
        self.assertEqual({ser_map[t] for t in picked}, set(harness.VAL_SERIES_GROUPS))

    def test_15_multi_t_stratified_3_val_series_and_4x_midpoint_split(self) -> None:
        # 15a. Seleksi 12 klip Val v3 nyata wajib terstratifikasi tepat 4 per seri (bukan 12 CHAINSAW_MAN!)
        real_val = harness.DEFAULT_DATA_ROOT / harness.DEFAULT_VAL_V3_MANIFEST_REL
        if not real_val.exists():
            self.skipTest(f"Manifest Val v3 nyata tidak tersedia: {real_val}")
        real_rows = harness.load_manifest_csv(real_val)
        chosen = harness.select_stratified_val_clips(
            real_rows,
            max_clips=12,
            seed=20261212,
            data_root=harness.DEFAULT_DATA_ROOT,
            require_existing_video=False,
        )
        self.assertEqual(len(chosen), 12)
        by_ser: Dict[str, int] = {}
        for r in chosen:
            by_ser[r["Series_Group_ID"]] = by_ser.get(r["Series_Group_ID"], 0) + 1
        self.assertEqual(by_ser, {"CHAINSAW_MAN": 4, "FIRE_FORCE": 4, "TOKYO_GHOUL": 4})

        # 15b. Builder 3x/4x memakai presentation-order PTS (mock) & menghasilkan 3x + 4x_non_midpoint + 4x_midpoint
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            syn_val_rows = [
                {
                    "triplet_id": f"T_{s}_{i}",
                    "clip_id": f"C_{s}_{i}",
                    "Series_Group_ID": s,
                    "video_path": f"vids/{s}/C_{s}_{i}.mp4",
                    "frame_width": 48,
                    "frame_height": 48,
                    "color_range": "tv",
                }
                for s in harness.VAL_SERIES_GROUPS
                for i in range(2)
            ]
            poses = [_make_moving_box_frame(48, 48, 4 + i * 6, 16) for i in range(5)]
            frames_on_twos = [p.copy() for p in poses for _ in range(2)]  # 10 frame

            def _mock_decode(vp, width, height, max_frames, color_range):
                return frames_on_twos

            def _mock_probe(vp, max_frames=None):
                n = len(frames_on_twos) if max_frames is None else min(int(max_frames), len(frames_on_twos))
                return {
                    "frame_pts": [i / 24.0 for i in range(n)],
                    "n_frames": n,
                    "monotonic": True,
                    "is_cfr": True,
                }

            mt_csv = harness.build_multi_t_3x4x_gt_from_val_videos(
                syn_val_rows,
                root / "mt_out",
                data_root=root,
                max_clips=6,
                decode_fn=_mock_decode,
                pts_probe_fn=_mock_probe,
            )
            mt_rows = harness.load_manifest_csv(mt_csv)
            self.assertEqual({r["Series_Group_ID"] for r in mt_rows}, set(harness.VAL_SERIES_GROUPS))
            self.assertEqual(
                {r["multi_t_bucket"] for r in mt_rows},
                {"3x", "4x_non_midpoint", "4x_midpoint"},
            )
            self.assertTrue(all(r["t_source"] == "ffprobe_pts" for r in mt_rows))

    def test_16_official_gates_fail_closed_vfr_missing_t_ab_lt_40_and_empty_multi_t(self) -> None:
        # 16a. Fail-closed pada metadata waktu hilang atau VFR tanpa PTS di mode ketat
        with self.assertRaises(ValueError):
            harness.resolve_official_timestep_with_source({"triplet_id": "X1"}, strict=True)
        with self.assertRaises(ValueError):
            harness.resolve_official_timestep_with_source(
                {"triplet_id": "X2", "clip_id": "VFR_C", "idx_A": 0, "idx_B": 2, "idx_C": 4},
                strict=True,
                clip_pts_info={"VFR_C": {"frame_pts": [], "monotonic": False, "is_cfr": False}},
            )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            val_dir = root / "val_80"
            val_man = _write_synthetic_dataset(
                val_dir, list(harness.VAL_SERIES_GROUPS), n_triplets=80, h=24, w=24, include_multi_t=False
            )

            def _id_fn(a: np.ndarray, c: np.ndarray, t: float) -> np.ndarray:
                return a.copy()

            # 16b. OFFICIAL_EVAL menolak ab_count < 40
            with self.assertRaises(ValueError):
                harness.run_eval(
                    val_manifest_csv=val_man,
                    frame_root=val_dir,
                    out_dir=root / "o_ab",
                    data_root=root,
                    models={"pretrained": _id_fn, "best_ft_b0": _id_fn, "candidate": _id_fn},
                    lpips_fn=harness.default_proxy_lpips_u8,
                    ab_count=20,
                    dry_run_mock=False,
                )

            # 16c. OFFICIAL_EVAL menolak bila kurang dari 3 arm Blind A/B
            with self.assertRaises(ValueError):
                harness.run_eval(
                    val_manifest_csv=val_man,
                    frame_root=val_dir,
                    out_dir=root / "o_arms",
                    data_root=root,
                    models={"candidate": _id_fn},
                    lpips_fn=harness.default_proxy_lpips_u8,
                    ab_count=40,
                    dry_run_mock=False,
                )

            # 16d. OFFICIAL_EVAL menolak bila subset 3x/4x kosong
            with self.assertRaises(ValueError):
                harness.run_eval(
                    val_manifest_csv=val_man,
                    frame_root=val_dir,
                    out_dir=root / "o_empty_mt",
                    data_root=root,
                    models={"pretrained": _id_fn, "best_ft_b0": _id_fn, "candidate": _id_fn},
                    lpips_fn=harness.default_proxy_lpips_u8,
                    ab_count=40,
                    dry_run_mock=False,
                )

    def test_17_frozen_midpoint_bound_to_val_manifest_and_overwrite_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            val_dir = root / "val_9"
            val_man = _write_synthetic_dataset(val_dir, list(harness.VAL_SERIES_GROUPS), n_triplets=9, h=24, w=24)
            rows = harness.load_manifest_csv(val_man)
            sha = harness.sha256_file(val_man)
            mid_p = root / "frozen_mid.json"
            harness.build_frozen_midpoint_subset(rows, val_dir, out_json=mid_p, data_root=root, val_manifest_sha256=sha)

            # Verifikasi cocok lulus; SHA atau set ID beda wajib ValueError
            harness.verify_frozen_midpoint_subset(
                mid_p, expected_val_manifest_sha256=sha, expected_triplet_ids=[r["triplet_id"] for r in rows]
            )
            with self.assertRaises(ValueError):
                harness.verify_frozen_midpoint_subset(mid_p, expected_val_manifest_sha256="deadbeef")
            with self.assertRaises(ValueError):
                harness.verify_frozen_midpoint_subset(
                    mid_p, expected_val_manifest_sha256=sha, expected_triplet_ids=[r["triplet_id"] for r in rows[:-1]]
                )

            # overwrite=True TIDAK menimpa frozen_midpoint_json (butuh rebuild_frozen_midpoint=True)
            mtime_before = mid_p.stat().st_mtime_ns
            def _id_fn(a: np.ndarray, c: np.ndarray, t: float) -> np.ndarray:
                return a.copy()

            harness.run_eval(
                val_manifest_csv=val_man,
                frame_root=val_dir,
                out_dir=root / "ev_mid_guard",
                data_root=root,
                models={"candidate": _id_fn},
                frozen_midpoint_json=mid_p,
                overwrite=True,
                rebuild_frozen_midpoint=False,
                lpips_fn=harness.default_proxy_lpips_u8,
                dry_run_mock=True,
                run_oracle_diagnostics=False,
            )
            self.assertEqual(mid_p.stat().st_mtime_ns, mtime_before)

    def test_18_halo_mask_source_and_oracle_max_triplets_cap(self) -> None:
        img = _make_moving_box_frame(32, 32, 6, 6)
        h_fallback = harness.compute_halo_ring_error(img, img, alpha_f01=None)
        self.assertEqual(h_fallback["halo_mask_source"], "sobel_edge_fallback")
        alpha = np.zeros((32, 32), dtype=np.float32)
        alpha[6:20, 6:20] = 1.0
        h_alpha = harness.compute_halo_ring_error(img, img, alpha_f01=alpha)
        self.assertEqual(h_alpha["halo_mask_source"], "alpha_mask")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            val_dir = root / "val_12"
            val_man = _write_synthetic_dataset(val_dir, list(harness.VAL_SERIES_GROUPS), n_triplets=12, h=24, w=24)

            def _id_fn(a: np.ndarray, c: np.ndarray, t: float) -> np.ndarray:
                return a.copy()

            res = harness.run_eval(
                val_manifest_csv=val_man,
                frame_root=val_dir,
                out_dir=root / "ev_oracle_cap",
                data_root=root,
                models={"candidate": _id_fn},
                lpips_fn=harness.default_proxy_lpips_u8,
                oracle_max_triplets=3,
                dry_run_mock=True,
                run_oracle_diagnostics=True,
            )
            self.assertEqual(res["oracle_diagnostics"]["models"]["candidate"]["oracle_triplets_evaluated"], 3)
            self.assertEqual(
                res["official_report"]["models"]["candidate"]["halo_mask_sources"],
                {"sobel_edge_fallback": 12},
            )

    def test_19_pts_1to1_missing_alignment_t_source_allowlist_and_fail_closed_cfr(self) -> None:
        from unittest import mock

        # 19a. probe_video_presentation_pts_ffprobe menjaga indeks 1:1 (None saat PTS kosong, bukan continue!)
        fake_ffprobe_json = json.dumps(
            {
                "frames": [
                    {"best_effort_timestamp_time": "0.000000"},
                    {"best_effort_timestamp_time": ""},
                    {"best_effort_timestamp_time": "0.083333"},
                    {"best_effort_timestamp_time": "0.125000"},
                ],
                "streams": [{"r_frame_rate": "24/1", "avg_frame_rate": "24/1"}],
            }
        )
        fake_proc = mock.Mock(returncode=0, stdout=fake_ffprobe_json, stderr="")
        with mock.patch.object(harness, "_resolve_media_exe", return_value="ffprobe"):
            with mock.patch.object(harness.subprocess, "run", return_value=fake_proc):
                info = harness.probe_video_presentation_pts_ffprobe(Path("dummy.mp4"))
        self.assertEqual(info["n_frames"], 4)
        self.assertEqual(info["missing_pts_count"], 1)
        self.assertIsNone(info["frame_pts"][1])
        self.assertAlmostEqual(info["frame_pts"][2], 0.083333, places=5)
        self.assertFalse(info["monotonic"])
        self.assertFalse(info["is_cfr"])

        # 19b. strict=True menolak t_source="oracle" / asing
        with self.assertRaises(ValueError):
            harness.resolve_official_timestep_with_source(
                {"triplet_id": "T1", "t_pts": 0.5, "t_source": "oracle"},
                strict=True,
            )
        with self.assertRaises(ValueError):
            harness.resolve_official_timestep_with_source(
                {"triplet_id": "T2", "t_pts": 0.5, "t_source": "unverified_index_ratio"},
                strict=True,
            )

        # 19c. strict=True menolak clip_pts_info=None (tidak pernah klaim cfr_verified_index_ratio palsu)
        row_idx = {"triplet_id": "T3", "clip_id": "C1", "idx_A": 0, "idx_B": 1, "idx_C": 2}
        with self.assertRaises(ValueError):
            harness.resolve_official_timestep_with_source(row_idx, strict=True, clip_pts_info=None)
        t_loose, src_loose = harness.resolve_official_timestep_with_source(row_idx, strict=False, clip_pts_info=None)
        self.assertAlmostEqual(t_loose, 0.5, places=6)
        self.assertEqual(src_loose, "unverified_index_ratio")

    def test_20_multi_t_bucket_strict_step2_and_full_series_x_bucket_matrix_gate(self) -> None:
        # 20a. step=2 dengan t=0.4 TIDAK boleh jadi "3x"
        row_s2 = {"triplet_id": "S2_T1", "step": 2, "idx_A": 0, "idx_B": 1, "idx_C": 2}
        self.assertEqual(harness._infer_multi_t_bucket(row_s2, 0.4, strict=True), "2x")
        self.assertFalse(harness.is_multi_t_3x4x(row_s2, 0.4))
        with self.assertRaises(ValueError):
            harness._infer_multi_t_bucket({**row_s2, "multi_t_bucket": "3x"}, 0.4, strict=True)

        # 20b. OFFICIAL_EVAL menolak matriks series x bucket yang bolong satu sel (mis. TOKYO_GHOUL:4x_midpoint == 0)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            val_dir = root / "val_45"
            val_man = _write_synthetic_dataset(
                val_dir, list(harness.VAL_SERIES_GROUPS), n_triplets=45, h=24, w=24, include_multi_t=False
            )
            val_rows = harness.load_manifest_csv(val_man)
            # Tambahkan t_pts resmi & video_path ke val_rows agar lolos PTS check (#502)
            for r in val_rows:
                r["t_pts"] = "0.5"
                r["t_source"] = "ffprobe_pts"
                r["video_path"] = f"02_CLIPS_APPROVED/clips/{r['Series_Group_ID']}/{r['clip_id']}.mp4"
            with val_man.open("w", encoding="utf-8", newline="") as f:
                w_csv = csv.DictWriter(f, fieldnames=list(val_rows[0].keys()))
                w_csv.writeheader()
                w_csv.writerows(val_rows)

            # Buat manifest multi-t yang punya 3x & 4x_all & semua 3 seri, tetapi sengaja kosongkan TOKYO_GHOUL:4x_midpoint
            mt_dir = root / "mt_partial"
            mt_dir.mkdir(parents=True, exist_ok=True)
            img = _make_moving_box_frame(24, 24, 4, 4)
            first_clip_by_ser = {}
            for r in val_rows:
                first_clip_by_ser.setdefault(r["Series_Group_ID"], r["clip_id"])
            mt_rows = []
            for ser in harness.VAL_SERIES_GROUPS:
                cid = first_clip_by_ser[ser]
                for bk, fac, t_num, t_val in (
                    ("3x", 3, 1, 1.0 / 3.0),
                    ("4x_non_midpoint", 4, 1, 0.25),
                    ("4x_midpoint", 4, 2, 0.5),
                ):
                    if ser == "TOKYO_GHOUL" and bk == "4x_midpoint":
                        continue
                    mt_tid = f"MT_{ser}_{bk}"
                    for role in ("A", "B", "C"):
                        harness.save_rgb_u8(img, mt_dir / f"{mt_tid}_{role}.png")
                    mt_rows.append(
                        {
                            "triplet_id": mt_tid,
                            "clip_id": cid,
                            "Series_Group_ID": ser,
                            "step": fac,
                            "multi_t_factor": fac,
                            "multi_t_bucket": bk,
                            "t_num": t_num,
                            "t_pts": f"{t_val:.6f}",
                            "t_source": "ffprobe_pts",
                            "idx_A": 0,
                            "idx_B": t_num,
                            "idx_C": fac,
                            "rel_A": f"{mt_tid}_A.png",
                            "rel_B": f"{mt_tid}_B.png",
                            "rel_C": f"{mt_tid}_C.png",
                        }
                    )
            mt_man = mt_dir / "mt.csv"
            with mt_man.open("w", encoding="utf-8", newline="") as f:
                w_csv = csv.DictWriter(f, fieldnames=list(mt_rows[0].keys()))
                w_csv.writeheader()
                w_csv.writerows(mt_rows)

            def _id_fn(a: np.ndarray, c: np.ndarray, t: float) -> np.ndarray:
                return a.copy()

            def _cfr_probe_20(vp, max_frames=None):
                n = 10 if max_frames is None else min(int(max_frames), 10)
                return {
                    "frame_pts": [i / 24.0 for i in range(n)],
                    "n_frames": n,
                    "missing_pts_count": 0,
                    "monotonic": True,
                    "is_cfr": True,
                }

            with self.assertRaises(ValueError) as ctx:
                harness.run_eval(
                    val_manifest_csv=val_man,
                    frame_root=val_dir,
                    out_dir=root / "ev_partial_mt",
                    data_root=root,
                    models={"pretrained": _id_fn, "best_ft_b0": _id_fn, "candidate": _id_fn},
                    lpips_fn=harness.default_proxy_lpips_u8,
                    multi_t_manifest_csv=mt_man,
                    pts_probe_fn=_cfr_probe_20,
                    ab_count=40,
                    ab_format="video",
                    ab_video_frame_iter_fn=lambda *a, **kw: iter([]),
                    dry_run_mock=False,
                    run_oracle_diagnostics=False,
                )
            self.assertIn("TOKYO_GHOUL:4x_midpoint", str(ctx.exception))

    def test_21_full_clip_even_to_odd_ab_streaming_gt_flicker_and_reject_pingpong(self) -> None:
        # 21a. OFFICIAL_EVAL menolak ping-pong 1 triplet di package_blind_ab_comparisons
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img = _make_moving_box_frame(32, 32, 6, 6)
            preds = {m: {"U1": img} for m in ("candidate", "pretrained", "best_ft_b0")}
            with self.assertRaises(ValueError):
                harness.package_blind_ab_comparisons(
                    "candidate",
                    "pretrained",
                    "best_ft_b0",
                    preds,
                    ["U1"],
                    root / "rater",
                    root / "key.json",
                    ab_format="video",
                    allow_pingpong_fallback=False,
                )

            # 21b. Streaming full-clip even->odd + flicker terkalibrasi GT pada ffmpeg nyata
            if not harness._resolve_media_exe("ffmpeg"):
                self.skipTest("ffmpeg tidak ditemukan untuk uji StreamingClipWriter")
            frames = [_make_moving_box_frame(32, 32, 2 + i * 2, 10) for i in range(9)]  # 9 frame -> 4 odd frames
            pts = [i / 24.0 for i in range(len(frames))]
            # Model oracle (sempurna pada linear motion): blend yang mendekati GT
            gt_by_pair = {(frames[i].tobytes(), frames[i + 2].tobytes()): frames[i + 1] for i in range(0, 7, 2)}

            def _perfect_fn(a: np.ndarray, c: np.ndarray, t: float) -> np.ndarray:
                return gt_by_pair[(a.tobytes(), c.tobytes())].copy()

            def _flickery_fn(a: np.ndarray, c: np.ndarray, t: float) -> np.ndarray:
                # Tambah pola checkerboard kuat agar flicker tepi jauh di atas GT
                out = a.copy()
                out[::2, ::2] = 255
                out[1::2, 1::2] = 0
                return out

            res_perf = harness.render_full_clip_even_to_odd_and_flicker(
                _perfect_fn,
                root / "perf.mp4",
                iter(frames),
                frame_pts=pts,
                is_cfr=True,
                fps=24.0,
                strict=True,
            )
            res_flk = harness.render_full_clip_even_to_odd_and_flicker(
                _flickery_fn,
                root / "flk.mp4",
                iter(frames),
                frame_pts=pts,
                is_cfr=True,
                fps=24.0,
                strict=True,
            )
            self.assertTrue((root / "perf.mp4").exists() and (root / "perf.mp4").stat().st_size > 0)
            self.assertEqual(res_perf["predicted_odd_frames"], 4)
            self.assertAlmostEqual(res_perf["flicker_excess"], 0.0, places=6)
            self.assertAlmostEqual(res_perf["flicker_ratio"], 1.0, places=5)
            self.assertGreater(res_flk["flicker_excess"], 0.05)
            self.assertGreater(res_flk["flicker_ratio"], 1.2)

        # 21c. Cek streaming decoder + ffprobe PTS 1:1 pada 1 klip Val nyata jika tersedia
        real_clip = harness.DEFAULT_DATA_ROOT / "02_CLIPS_APPROVED/clips/CHAINSAW_MAN/CLIP_0513.mp4"
        if not real_clip.exists():
            self.skipTest(f"Klip Val nyata tidak tersedia: {real_clip}")
        pts_real = harness.probe_video_presentation_pts_ffprobe(real_clip, max_frames=5)
        self.assertEqual(pts_real["missing_pts_count"], 0)
        self.assertTrue(pts_real["monotonic"])
        self.assertTrue(pts_real["is_cfr"])
        dec_frames = list(harness.iter_video_frames_ffmpeg_passthrough(real_clip, width=64, height=36, max_frames=5))
        self.assertEqual(len(dec_frames), 5)

    def test_22_val_split_guard_path_containment_and_multi_t_cache_binding(self) -> None:
        # 22a. assert_val_only_rows menolak split="train" dan split asing
        with self.assertRaises(ValueError):
            harness.assert_val_only_rows([{"triplet_id": "X1", "Series_Group_ID": "CHAINSAW_MAN", "split": "train"}])
        with self.assertRaises(ValueError):
            harness.assert_val_only_rows([{"triplet_id": "X2", "Series_Group_ID": "CHAINSAW_MAN", "split": "weird"}])
        harness.assert_val_only_rows([{"triplet_id": "X3", "Series_Group_ID": "CHAINSAW_MAN", "split": "val"}])

        # 22b. resolve_contained_path menolak path keluar data_root
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "workspace"
            root.mkdir()
            outside = Path(td) / "outside.mp4"
            outside.write_bytes(b"0")
            with self.assertRaises(ValueError):
                harness.resolve_contained_path(root, outside)
            with self.assertRaises(ValueError):
                harness.resolve_contained_path(root, "../outside.mp4")

            # 22c. Sidecar cache multi_t_3x4x_gt_meta.json otomatis rebuild saat multi_t_max_clips berubah (#500)
            from unittest import mock

            val_dir = root / "val_6"
            val_man = _write_synthetic_dataset(val_dir, list(harness.VAL_SERIES_GROUPS), n_triplets=6, h=24, w=24)
            rows = harness.load_manifest_csv(val_man)
            vids_dir = root / "vids"
            vids_dir.mkdir()
            for r in rows:
                vp = vids_dir / f"{r['clip_id']}.mp4"
                vp.write_bytes(b"fake")
                r["video_path"] = f"vids/{r['clip_id']}.mp4"
            with val_man.open("w", encoding="utf-8", newline="") as f:
                w_csv = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w_csv.writeheader()
                w_csv.writerows(rows)

            build_calls = {"n": 0}

            def _fake_build(v_rows, out_d, **kwargs):
                build_calls["n"] += 1
                out_d.mkdir(parents=True, exist_ok=True)
                p = out_d / "multi_t_3x4x_gt_manifest.csv"
                p.write_text("triplet_id,clip_id,Series_Group_ID,rel_A,rel_B,rel_C\n", encoding="utf-8")
                return p

            def _id_fn(a: np.ndarray, c: np.ndarray, t: float) -> np.ndarray:
                return a.copy()

            out_eval = root / "ev_cache"
            with mock.patch.object(harness, "build_multi_t_3x4x_gt_from_val_videos", side_effect=_fake_build):
                harness.run_eval(
                    val_manifest_csv=val_man,
                    frame_root=val_dir,
                    out_dir=out_eval,
                    data_root=root,
                    models={"candidate": _id_fn},
                    lpips_fn=harness.default_proxy_lpips_u8,
                    auto_build_multi_t=True,
                    multi_t_max_clips=3,
                    dry_run_mock=True,
                    run_oracle_diagnostics=False,
                )
                self.assertEqual(build_calls["n"], 1)
                self.assertTrue((out_eval / "multi_t_3x4x_gt" / "multi_t_3x4x_gt_meta.json").exists())
                # Parameter sama -> cache dipakai ulang (tetap 1)
                harness.run_eval(
                    val_manifest_csv=val_man,
                    frame_root=val_dir,
                    out_dir=out_eval,
                    data_root=root,
                    models={"candidate": _id_fn},
                    lpips_fn=harness.default_proxy_lpips_u8,
                    auto_build_multi_t=True,
                    multi_t_max_clips=3,
                    dry_run_mock=True,
                    run_oracle_diagnostics=False,
                )
                self.assertEqual(build_calls["n"], 1)
                # Ubah multi_t_max_clips -> wajib rebuild otomatis tanpa --overwrite!
                harness.run_eval(
                    val_manifest_csv=val_man,
                    frame_root=val_dir,
                    out_dir=out_eval,
                    data_root=root,
                    models={"candidate": _id_fn},
                    lpips_fn=harness.default_proxy_lpips_u8,
                    auto_build_multi_t=True,
                    multi_t_max_clips=6,
                    dry_run_mock=True,
                    run_oracle_diagnostics=False,
                )
                self.assertEqual(build_calls["n"], 2)

    def test_23_cli_overfit_uses_torch_lpips_by_default_and_supports_dry_run_mock(self) -> None:
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tr_dir = root / "tr_16"
            tr_man = _write_synthetic_dataset(tr_dir, list(harness.TRAIN_SERIES_GROUPS[:4]), n_triplets=16, h=24, w=24)

            # 23a. Tanpa --dry-run-mock, CLI overfit wajib memanggil build_torch_lpips_fn
            called = {"torch_lpips": 0}

            def _fake_build_lpips(device="cpu"):
                called["torch_lpips"] += 1
                return harness.default_proxy_lpips_u8

            with mock.patch.object(harness, "build_torch_lpips_fn", side_effect=_fake_build_lpips):
                rc = harness.main(
                    [
                        "overfit",
                        "--data-root",
                        str(root),
                        "--train-manifest",
                        str(tr_man),
                        "--patch-root",
                        str(tr_dir),
                        "--out-dir",
                        str(root / "ov_real_cli"),
                        "--count",
                        "16",
                        "--steps",
                        "2",
                        "--batch-size",
                        "4",
                    ]
                )
            self.assertIn(rc, (0, 1))
            self.assertEqual(called["torch_lpips"], 1)

            # 23b. Dengan --dry-run-mock, CLI overfit tidak memanggil build_torch_lpips_fn
            with mock.patch.object(harness, "build_torch_lpips_fn", side_effect=AssertionError("seharusnya tidak dipanggil")):
                rc_mock = harness.main(
                    [
                        "overfit",
                        "--data-root",
                        str(root),
                        "--train-manifest",
                        str(tr_man),
                        "--patch-root",
                        str(tr_dir),
                        "--out-dir",
                        str(root / "ov_mock_cli"),
                        "--count",
                        "16",
                        "--steps",
                        "2",
                        "--batch-size",
                        "4",
                        "--dry-run-mock",
                    ]
                )
            self.assertIn(rc_mock, (0, 1))

    def test_24_strict_pts_cross_verification_and_official_requires_video_ab(self) -> None:
        # 24a. #502: strict=True menolak t_pts / pts_cache tanpa clip_pts_info atau beda > 1e-3 dari verifikasi PTS/CFR
        cfr_info = {
            "C_VAL": {
                "frame_pts": [0.0, 0.04, 0.08, 0.12, 0.16],
                "n_frames": 5,
                "missing_pts_count": 0,
                "monotonic": True,
                "is_cfr": True,
            }
        }
        row_ok = {"triplet_id": "T1", "clip_id": "C_VAL", "idx_A": 0, "idx_B": 2, "idx_C": 4, "t_pts": 0.5}
        # Tanpa clip_pts_info -> wajib ValueError
        with self.assertRaises(ValueError):
            harness.resolve_official_timestep_with_source(row_ok, strict=True, clip_pts_info=None)
        # Cocok dengan verifikasi PTS -> lulus
        t_ok, src_ok = harness.resolve_official_timestep_with_source(row_ok, strict=True, clip_pts_info=cfr_info)
        self.assertAlmostEqual(t_ok, 0.5, places=6)
        self.assertEqual(src_ok, "ffprobe_pts")
        # row['t_pts'] beda > 1e-3 dari hasil verifikasi -> wajib ValueError
        with self.assertRaises(ValueError):
            harness.resolve_official_timestep_with_source(
                {**row_ok, "t_pts": 0.35}, strict=True, clip_pts_info=cfr_info
            )
        # pts_cache beda > 1e-3 dari hasil verifikasi -> wajib ValueError
        with self.assertRaises(ValueError):
            harness.resolve_official_timestep_with_source(
                row_ok, pts_cache={"T1": 0.75}, strict=True, clip_pts_info=cfr_info
            )

        # 24b. #508: OFFICIAL_EVAL menolak ab_format="png"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            val_dir = root / "val_40"
            val_man = _write_synthetic_dataset(val_dir, list(harness.VAL_SERIES_GROUPS), n_triplets=40, h=24, w=24)

            def _id_fn(a: np.ndarray, c: np.ndarray, t: float) -> np.ndarray:
                return a.copy()

            with self.assertRaises(ValueError) as ctx:
                harness.run_eval(
                    val_manifest_csv=val_man,
                    frame_root=val_dir,
                    out_dir=root / "ev_png_reject",
                    data_root=root,
                    models={"pretrained": _id_fn, "best_ft_b0": _id_fn, "candidate": _id_fn},
                    lpips_fn=harness.default_proxy_lpips_u8,
                    ab_count=40,
                    ab_format="png",
                    dry_run_mock=False,
                )
            self.assertIn("--ab-format video", str(ctx.exception))

    def test_25_val_asset_identity_rejects_train_and_wrong_clip_and_passes_real_val(self) -> None:
        # 25a. #507: path Train atau clip_id berbeda di dalam data_root wajib ditolak keras
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Video Train di dalam data_root
            with self.assertRaises(ValueError):
                harness.validate_val_asset_identity(
                    root,
                    "02_CLIPS_APPROVED/clips/SOLO_LEVELING/CLIP_4169.mp4",
                    series_group_id="CHAINSAW_MAN",
                    clip_id="CLIP_4169",
                    is_video=True,
                )
            # Video Val seri sama tetapi clip_id berbeda
            with self.assertRaises(ValueError):
                harness.validate_val_asset_identity(
                    root,
                    "02_CLIPS_APPROVED/clips/CHAINSAW_MAN/CLIP_9999.mp4",
                    series_group_id="CHAINSAW_MAN",
                    clip_id="CLIP_0391",
                    is_video=True,
                )
            # Frame GT menunjuk ke clip_id berbeda
            with self.assertRaises(ValueError):
                harness.validate_val_asset_identity(
                    root,
                    "frames/CHAINSAW_MAN/CLIP_9999/CLIP_9999_A.webp",
                    series_group_id="CHAINSAW_MAN",
                    clip_id="CLIP_0391",
                    is_video=False,
                )
            # Video & frame Val resmi cocok -> lulus
            harness.validate_val_asset_identity(
                root,
                "02_CLIPS_APPROVED/clips/CHAINSAW_MAN/CLIP_0391.mp4",
                series_group_id="CHAINSAW_MAN",
                clip_id="CLIP_0391",
                is_video=True,
            )

        # 25b. Seluruh 890 baris val_v3_clean_manifest.csv nyata lolos validate_val_asset_identity
        real_val = harness.DEFAULT_DATA_ROOT / harness.DEFAULT_VAL_V3_MANIFEST_REL
        if not real_val.exists():
            self.skipTest(f"Manifest Val v3 nyata tidak tersedia: {real_val}")
        real_rows = harness.load_manifest_csv(real_val)
        frame_root = real_val.parent
        for r in real_rows:
            harness.validate_val_asset_identity(
                harness.DEFAULT_DATA_ROOT,
                r["video_path"],
                series_group_id=r["Series_Group_ID"],
                clip_id=r["clip_id"],
                is_video=True,
            )
            for col in ("rel_A", "rel_B", "rel_C"):
                harness.validate_val_asset_identity(
                    frame_root,
                    r[col],
                    series_group_id=r["Series_Group_ID"],
                    clip_id=r["clip_id"],
                    is_video=False,
                    extra_allowed_roots=(harness.DEFAULT_DATA_ROOT,),
                )

    def test_26_uneven_held_frame_4x_midpoint_3_7_invalid_factor_read_intervals_and_png_cache(self) -> None:
        from unittest import mock

        # 26a. #510: held-frame tak merata menghasilkan 5 pose unik pada indeks (0, 1, 3, 5, 7)
        # -> 4x slot nominal t_num=2 punya (ia=0, ib=3, ic=7) => t_pts = 3/7 (~0.428571) & bucket="4x_midpoint"!
        poses = [_make_moving_box_frame(48, 48, 4 + i * 7, 16) for i in range(5)]
        # Indeks: 0=p0, 1=p1, 2=p1(dup), 3=p2, 4=p2(dup), 5=p3, 6=p3(dup), 7=p4
        frames_uneven = [poses[0], poses[1], poses[1].copy(), poses[2], poses[2].copy(), poses[3], poses[3].copy(), poses[4]]
        pts_uneven = [i / 24.0 for i in range(len(frames_uneven))]
        samples = harness.extract_multi_t_3x4x_samples_from_frames(
            frames_uneven,
            clip_id="CLIP_UNEVEN",
            series_group_id="CHAINSAW_MAN",
            dup_mae_thresh=0.8,
            frame_pts=pts_uneven,
        )
        mid_4x = [s for s in samples if s["multi_t_factor"] == 4 and s["t_num"] == 2]
        self.assertEqual(len(mid_4x), 1)
        s_mid = mid_4x[0]
        self.assertEqual((s_mid["idx_A"], s_mid["idx_B"], s_mid["idx_C"]), (0, 3, 7))
        self.assertAlmostEqual(s_mid["t_pts"], 3.0 / 7.0, places=6)
        self.assertEqual(s_mid["multi_t_bucket"], "4x_midpoint")
        # Validator ketat WAJIB menerima keluaran builder ini sambil mempertahankan t=3/7!
        self.assertEqual(harness._infer_multi_t_bucket(s_mid, s_mid["t_pts"], strict=True), "4x_midpoint")

        # 26b. #510: menolak multi_t_factor="oops" dan indeks hilang di strict=True
        with self.assertRaises(ValueError):
            harness._infer_multi_t_bucket(
                {"triplet_id": "BAD_F", "multi_t_factor": "oops", "idx_A": 0, "idx_B": 1, "idx_C": 3},
                0.333333,
                strict=True,
            )
        with self.assertRaises(ValueError):
            harness._infer_multi_t_bucket(
                {"triplet_id": "NO_IDX", "multi_t_factor": 4, "multi_t_bucket": "4x_midpoint", "t_num": 2},
                0.5,
                strict=True,
            )

        # 26c. #511: ffprobe memakai -read_intervals %+#<max_frames> dan timeout=60 saat max_frames diberikan
        captured_cmd: Dict[str, object] = {}

        def _fake_run(cmd, **kwargs):
            captured_cmd["cmd"] = list(cmd)
            captured_cmd["timeout"] = kwargs.get("timeout")
            return mock.Mock(
                returncode=0,
                stdout=json.dumps({"frames": [{"best_effort_timestamp_time": "0.0"}, {"best_effort_timestamp_time": "0.04"}], "streams": []}),
                stderr="",
            )

        with mock.patch.object(harness, "_resolve_media_exe", return_value="ffprobe"):
            with mock.patch.object(harness.subprocess, "run", side_effect=_fake_run):
                harness.probe_video_presentation_pts_ffprobe(Path("dummy.mp4"), max_frames=12)
        self.assertIn("-read_intervals", captured_cmd["cmd"])
        self.assertIn("%+#12", captured_cmd["cmd"])
        self.assertEqual(captured_cmd["timeout"], 60)

        # 26d. #509: mutasi PNG GT memicu rebuild otomatis sidecar multi_t_3x4x_gt_meta.json
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            val_dir = root / "val_6_png"
            val_man = _write_synthetic_dataset(val_dir, list(harness.VAL_SERIES_GROUPS), n_triplets=6, h=24, w=24)
            rows = harness.load_manifest_csv(val_man)
            for r in rows:
                vp = root / "vids" / r["Series_Group_ID"] / f"{r['clip_id']}.mp4"
                vp.parent.mkdir(parents=True, exist_ok=True)
                vp.write_bytes(b"fake_vid")
                r["video_path"] = f"02_CLIPS_APPROVED/clips/{r['Series_Group_ID']}/{r['clip_id']}.mp4"
            with val_man.open("w", encoding="utf-8", newline="") as f:
                w_csv = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w_csv.writeheader()
                w_csv.writerows(rows)

            calls = {"n": 0}

            def _fake_build_png(v_rows, out_d, **kwargs):
                calls["n"] += 1
                out_d.mkdir(parents=True, exist_ok=True)
                im = _make_moving_box_frame(24, 24, 4, 4)
                harness.save_rgb_u8(im, out_d / "gt_a.png")
                p = out_d / "multi_t_3x4x_gt_manifest.csv"
                p.write_text(
                    "triplet_id,clip_id,Series_Group_ID,rel_A,rel_B,rel_C\n"
                    f"MT1,{rows[0]['clip_id']},{rows[0]['Series_Group_ID']},gt_a.png,gt_a.png,gt_a.png\n",
                    encoding="utf-8",
                )
                return p

            def _id_fn(a: np.ndarray, c: np.ndarray, t: float) -> np.ndarray:
                return a.copy()

            out_ev = root / "ev_png_cache"
            with mock.patch.object(harness, "build_multi_t_3x4x_gt_from_val_videos", side_effect=_fake_build_png):
                harness.run_eval(
                    val_manifest_csv=val_man,
                    frame_root=val_dir,
                    out_dir=out_ev,
                    data_root=root,
                    models={"candidate": _id_fn},
                    lpips_fn=harness.default_proxy_lpips_u8,
                    auto_build_multi_t=True,
                    multi_t_max_clips=3,
                    dry_run_mock=True,
                    run_oracle_diagnostics=False,
                )
                self.assertEqual(calls["n"], 1)
                # Ubah isi gt_a.png -> hash PNG GT mismatch -> wajib rebuild otomatis!
                harness.save_rgb_u8(_make_moving_box_frame(24, 24, 10, 10), out_ev / "multi_t_3x4x_gt" / "gt_a.png")
                harness.run_eval(
                    val_manifest_csv=val_man,
                    frame_root=val_dir,
                    out_dir=out_ev,
                    data_root=root,
                    models={"candidate": _id_fn},
                    lpips_fn=harness.default_proxy_lpips_u8,
                    auto_build_multi_t=True,
                    multi_t_max_clips=3,
                    dry_run_mock=True,
                    run_oracle_diagnostics=False,
                )
                self.assertEqual(calls["n"], 2)

    def test_27_rev6_step1_real_890_cfr_bounds_canonical_identity_and_strict_4x_nominal(self) -> None:
        # 27a. #512: step=1 & step=2 diklasifikasi "2x" (tolak step < 1), dan uji 890/890 baris Val nyata
        self.assertEqual(
            harness._infer_multi_t_bucket({"triplet_id": "S1", "step": 1, "idx_A": 71, "idx_B": 72, "idx_C": 73}, 0.5, strict=True),
            "2x",
        )
        with self.assertRaises(ValueError):
            harness._infer_multi_t_bucket({"triplet_id": "S0", "step": 0, "idx_A": 0, "idx_B": 1, "idx_C": 2}, 0.5, strict=True)

        real_val = harness.DEFAULT_DATA_ROOT / harness.DEFAULT_VAL_V3_MANIFEST_REL
        if not real_val.exists():
            self.skipTest(f"Manifest Val v3 nyata tidak tersedia: {real_val}")
        real_rows = harness.load_manifest_csv(real_val)
        self.assertEqual(len(real_rows), 890)
        step1_count = sum(int(r["step"]) == 1 for r in real_rows)
        self.assertEqual(step1_count, 77)
        for r in real_rows:
            self.assertEqual(harness._infer_multi_t_bucket(r, 0.5, strict=True), "2x")
            harness.validate_val_asset_identity(
                harness.DEFAULT_DATA_ROOT,
                r["video_path"],
                series_group_id=r["Series_Group_ID"],
                clip_id=r["clip_id"],
                strict=True,
                is_video=True,
            )
            for col, role in (("rel_A", "A"), ("rel_B", "B"), ("rel_C", "C")):
                harness.validate_val_asset_identity(
                    real_val.parent,
                    r[col],
                    series_group_id=r["Series_Group_ID"],
                    clip_id=r["clip_id"],
                    triplet_id=r["triplet_id"],
                    role=role,
                    strict=True,
                    is_video=False,
                    extra_allowed_roots=(harness.DEFAULT_DATA_ROOT,),
                )

        # 27b. #513: fallback CFR ditolak saat idx_C == n_frames (atau > n_frames)
        cfr_bounds_info = {
            "C_BOUND": {
                "frame_pts": [],
                "n_frames": 10,
                "missing_pts_count": 0,
                "monotonic": False,
                "is_cfr": True,
            }
        }
        # idx_C = 9 < 10 -> diterima
        t_ok, src_ok = harness.resolve_official_timestep_with_source(
            {"triplet_id": "OK_B", "clip_id": "C_BOUND", "idx_A": 5, "idx_B": 7, "idx_C": 9},
            strict=True,
            clip_pts_info=cfr_bounds_info,
        )
        self.assertAlmostEqual(t_ok, 0.5, places=6)
        self.assertEqual(src_ok, "cfr_verified_index_ratio")
        # idx_C == n_frames (10) -> wajib ValueError!
        with self.assertRaises(ValueError):
            harness.resolve_official_timestep_with_source(
                {"triplet_id": "OOB_EQ", "clip_id": "C_BOUND", "idx_A": 6, "idx_B": 8, "idx_C": 10},
                strict=True,
                clip_pts_info=cfr_bounds_info,
            )

        # 27c. #514: tolak video nonkanonis, frame dari triplet lain dalam klip sama, & peran A/B/C tertukar
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # (a) Video nonkanonis (di dalam data_root tapi bukan 02_CLIPS_APPROVED/clips/<SER>/<CID>.mp4)
            with self.assertRaises(ValueError):
                harness.validate_val_asset_identity(
                    root,
                    "alt_videos/CHAINSAW_MAN/CLIP_0391.mp4",
                    series_group_id="CHAINSAW_MAN",
                    clip_id="CLIP_0391",
                    strict=True,
                    is_video=True,
                )
            # (b) Frame dari triplet lain dalam klip yang sama
            with self.assertRaises(ValueError):
                harness.validate_val_asset_identity(
                    root,
                    "frames/CHAINSAW_MAN/CLIP_0391/CLIP_0391_S2_F0008_0010_0012_A.webp",
                    series_group_id="CHAINSAW_MAN",
                    clip_id="CLIP_0391",
                    triplet_id="CLIP_0391_S2_F0000_0002_0004",
                    role="A",
                    strict=True,
                    is_video=False,
                )
            # (c) Peran A/B/C tertukar (rel_B menunjuk ke _A.png) termasuk di dalam build_frozen_midpoint_subset!
            val_dir = root / "val_swap"
            val_man = _write_synthetic_dataset(val_dir, list(harness.VAL_SERIES_GROUPS), n_triplets=3, h=24, w=24)
            swapped_rows = harness.load_manifest_csv(val_man)
            swapped_rows[0]["rel_B"] = swapped_rows[0]["rel_A"]
            with self.assertRaises(ValueError):
                harness.build_frozen_midpoint_subset(
                    swapped_rows, val_dir, out_json=root / "mid_swap.json", data_root=root
                )

        # 27d. #515: tolak baris 4x tanpa t_num maupun bucket nominal di strict=True; baris 4x valid pertahankan t PTS
        with self.assertRaises(ValueError):
            harness._infer_multi_t_bucket(
                {"triplet_id": "M4_NO_SLOT", "multi_t_factor": 4, "idx_A": 0, "idx_B": 2, "idx_C": 4},
                0.5,
                strict=True,
            )
        self.assertEqual(
            harness._infer_multi_t_bucket(
                {"triplet_id": "M4_OK", "multi_t_factor": 4, "t_num": 2, "idx_A": 0, "idx_B": 3, "idx_C": 7},
                3.0 / 7.0,
                strict=True,
            ),
            "4x_midpoint",
        )

    def test_28_rev7_preflight_rejects_noncanonical_video_before_midpoint_io(self) -> None:
        # #517: preflight seluruh baris Val berjalan SEBELUM membuka gambar GT atau menulis/mengganti mid_out
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            val_dir = root / "val_40_pf"
            val_man = _write_synthetic_dataset(val_dir, list(harness.VAL_SERIES_GROUPS), n_triplets=40, h=24, w=24)
            rows_base = harness.load_manifest_csv(val_man)
            for r in rows_base:
                r["video_path"] = f"02_CLIPS_APPROVED/clips/{r['Series_Group_ID']}/{r['clip_id']}.mp4"

            # Buat manifest dengan video_path nonkanonis pada baris KEDUA untuk clip_id yang sama (baris 0 & 1 berbagi CLIP_0000!)
            rows_bad_vid = [dict(r) for r in rows_base]
            rows_bad_vid[1]["video_path"] = f"alt_videos/{rows_bad_vid[1]['Series_Group_ID']}/{rows_bad_vid[1]['clip_id']}.mp4"
            bad_vid_man = val_dir / "manifest_bad_vid.csv"
            with bad_vid_man.open("w", encoding="utf-8", newline="") as f:
                w_csv = csv.DictWriter(f, fieldnames=list(rows_bad_vid[0].keys()))
                w_csv.writeheader()
                w_csv.writerows(rows_bad_vid)

            # Buat manifest dengan peran GT tertukar (rel_B == rel_A) pada baris kedua
            rows_bad_gt = [dict(r) for r in rows_base]
            rows_bad_gt[1]["rel_B"] = rows_bad_gt[1]["rel_A"]
            bad_gt_man = val_dir / "manifest_bad_gt.csv"
            with bad_gt_man.open("w", encoding="utf-8", newline="") as f:
                w_csv = csv.DictWriter(f, fieldnames=list(rows_bad_gt[0].keys()))
                w_csv.writeheader()
                w_csv.writerows(rows_bad_gt)

            def _id_fn(a: np.ndarray, c: np.ndarray, t: float) -> np.ndarray:
                return a.copy()

            # Kasus 1: mid_out belum ada -> ValueError, 0 panggilan load_rgb_u8, mid_out TIDAK tercipta
            out_1 = root / "ev_pf_new"
            mid_1 = out_1 / "frozen_val_near_midpoint_subset.json"
            with mock.patch.object(harness, "load_rgb_u8", wraps=harness.load_rgb_u8) as spy_load:
                with self.assertRaises(ValueError):
                    harness.run_eval(
                        val_manifest_csv=bad_vid_man,
                        frame_root=val_dir,
                        out_dir=out_1,
                        data_root=root,
                        models={"pretrained": _id_fn, "best_ft_b0": _id_fn, "candidate": _id_fn},
                        lpips_fn=harness.default_proxy_lpips_u8,
                        ab_count=40,
                        ab_format="video",
                        dry_run_mock=False,
                    )
                self.assertEqual(spy_load.call_count, 0)
            self.assertFalse(mid_1.exists())

            # Kasus 2: mid_out SUDAH ada & rebuild_frozen_midpoint=True -> ValueError, isi/SHA mid_out TIDAK berubah
            mid_2 = root / "existing_mid.json"
            harness.build_frozen_midpoint_subset(
                rows_base, val_dir, out_json=mid_2, data_root=root, val_manifest_sha256="valid_sha"
            )
            sha_before = harness.sha256_file(mid_2)
            for bad_man in (bad_vid_man, bad_gt_man):
                with mock.patch.object(harness, "load_rgb_u8", wraps=harness.load_rgb_u8) as spy_load:
                    with self.assertRaises(ValueError):
                        harness.run_eval(
                            val_manifest_csv=bad_man,
                            frame_root=val_dir,
                            out_dir=root / f"ev_pf_exist_{bad_man.stem}",
                            data_root=root,
                            models={"pretrained": _id_fn, "best_ft_b0": _id_fn, "candidate": _id_fn},
                            frozen_midpoint_json=mid_2,
                            rebuild_frozen_midpoint=True,
                            lpips_fn=harness.default_proxy_lpips_u8,
                            ab_count=40,
                            ab_format="video",
                            dry_run_mock=False,
                        )
                    self.assertEqual(spy_load.call_count, 0)
                self.assertEqual(harness.sha256_file(mid_2), sha_before)

            # Kasus 3: build_frozen_midpoint_subset 2-pass menolak baris ke-2 sebelum membuka gambar baris ke-1
            with mock.patch.object(harness, "load_rgb_u8", wraps=harness.load_rgb_u8) as spy_load:
                with self.assertRaises(ValueError):
                    harness.build_frozen_midpoint_subset(
                        rows_bad_gt, val_dir, out_json=root / "mid_2pass.json", data_root=root
                    )
                self.assertEqual(spy_load.call_count, 0)
            self.assertFalse((root / "mid_2pass.json").exists())


if __name__ == "__main__":
    unittest.main()
