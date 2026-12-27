#!/usr/bin/env python3
"""
Unit test CPU offline untuk Paket 2B Rev 2 (`scripts/precheck_mocc_oracle.py`).

Jalankan dengan:
  $env:CUDA_VISIBLE_DEVICES="-1"
  python -B -m unittest discover -s tests -p "test_precheck_mocc_oracle.py" -v
"""

from __future__ import annotations

import ast
import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import precheck_mocc_oracle as mod


def _make_synthetic_record(
    triplet_id: str,
    clip_id: str,
    series: str,
    *,
    n_damaged: int = 1000,
    n_clean: int = 4000,
    cand_overrides: Optional[Mapping[str, Tuple[int, float]]] = None,
) -> Dict[str, Any]:
    """Bangun 1 record evaluasi sintetis untuk menguji agregasi & keputusan secara deterministik."""
    split = "dev" if series in mod.LOCKED_DEV_SERIES_SET else "holdout"
    rec: Dict[str, Any] = {
        "fingerprint": "synthetic_fp",
        "triplet_id": triplet_id,
        "clip_id": clip_id,
        "Series_Group_ID": series,
        "split": split,
        "diag_role": "diagnosis_case",
        "frame_h": 32,
        "frame_w": 32,
        "n_damaged": int(n_damaged),
        "n_clean": int(n_clean),
        "base_damaged_lpips_mean": 0.45,
        "base_clean_lpips_mean": 0.12,
    }
    overrides = cand_overrides or {}
    for cname in mod.ALL_CANDIDATE_NAMES:
        n_rec, c_delta = overrides.get(cname, (200, 0.0002))
        rec[f"cand__{cname}__n_recovered"] = int(n_rec)
        rec[f"cand__{cname}__recovery_rate"] = float(n_rec) / float(max(n_damaged, 1))
        rec[f"cand__{cname}__clean_delta_sum"] = float(c_delta) * float(n_clean)
        rec[f"cand__{cname}__clean_lpips_delta"] = float(c_delta)
    return rec


def _make_full_80_records(
    dev_overrides: Optional[Mapping[str, Tuple[int, float]]] = None,
    holdout_overrides: Optional[Mapping[str, Tuple[int, float]]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Bangun 56 record dev (7 seri x 8 klip) + 24 record holdout (3 seri x 8 klip)."""
    dev_records: List[Dict[str, Any]] = []
    for s_idx, sg in enumerate(mod.LOCKED_DEV_SERIES):
        for k in range(8):
            tid = f"DEV_S{s_idx}_K{k}"
            cid = f"DEV_CLIP_{s_idx}_{k}"
            dev_records.append(_make_synthetic_record(tid, cid, sg, cand_overrides=dev_overrides))

    holdout_records: List[Dict[str, Any]] = []
    for s_idx, sg in enumerate(mod.LOCKED_HOLDOUT_SERIES):
        for k in range(8):
            tid = f"HO_S{s_idx}_K{k}"
            cid = f"HO_CLIP_{s_idx}_{k}"
            holdout_records.append(_make_synthetic_record(tid, cid, sg, cand_overrides=holdout_overrides))
    return dev_records, holdout_records


class TestPrecheckMoccOracleRev2(unittest.TestCase):
    """Suite uji CPU offline Rev 2 untuk `scripts/precheck_mocc_oracle.py`."""

    def test_01_torch_on_import_false_and_no_production_asserts(self) -> None:
        """Import modul wajib bebas torch/lpips dan 0 statement assert di kode produksi."""
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        code = (
            "import sys; "
            f"sys.path.insert(0, {str(PROJECT_ROOT)!r}); "
            "import scripts.precheck_mocc_oracle; "
            "assert 'torch' not in sys.modules, 'torch imported at module load'; "
            "assert 'lpips' not in sys.modules, 'lpips imported at module load'; "
            "print('OK_NO_TORCH')"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}\nstdout={proc.stdout}")
        self.assertIn("OK_NO_TORCH", proc.stdout)

        src_path = PROJECT_ROOT / "scripts" / "precheck_mocc_oracle.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        assert_lines = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        self.assertEqual(assert_lines, [], msg=f"Ditemukan assert di kode produksi pada baris: {assert_lines}")

    def test_02_locked_manifest_partition_56_dev_24_holdout(self) -> None:
        """Manifest terkunci 1A harus terpisah presisi menjadi 56 klip dev (7 seri) dan 24 klip holdout (3 seri)."""
        manifest_path = PROJECT_ROOT / mod.DEFAULT_MANIFEST_REL
        if not manifest_path.is_file():
            self.skipTest(f"Manifest 1A tidak tersedia di disk: {manifest_path}")

        all_rows, dev_rows, holdout_rows = mod.load_and_partition_manifest(manifest_path)
        self.assertEqual(len(all_rows), 80)
        self.assertEqual(len(dev_rows), 56)
        self.assertEqual(len(holdout_rows), 24)

        dev_series = {r["Series_Group_ID"] for r in dev_rows}
        holdout_series = {r["Series_Group_ID"] for r in holdout_rows}
        self.assertEqual(dev_series, mod.LOCKED_DEV_SERIES_SET)
        self.assertEqual(holdout_series, mod.LOCKED_HOLDOUT_SERIES_SET)
        self.assertTrue(dev_series.isdisjoint(holdout_series))

    def test_03_extreme_holdout_mutation_never_changes_dev_decision(self) -> None:
        """Mutasi ekstrem metrik holdout wajib 0 pengaruh terhadap selected_target, l_occ_enabled, G1 ref, dan candidates_dev."""
        dev_overrides = {
            "hard_double_gated_1px": (390, 0.0040),  # gagal clean gate
            "soft_double_gated_1px": (310, 0.0004),
            "soft_smooth_5px": (290, 0.0002),
            "soft_binary_smooth_5px": (335, 0.0003),  # pemenang dev
            "oracle_1px_soft_raw": (420, -0.0050),
        }
        holdout_orig = {
            "hard_double_gated_1px": (350, 0.0080),
            "soft_double_gated_1px": (250, 0.0005),
            "soft_smooth_5px": (240, 0.0004),
            "soft_binary_smooth_5px": (260, 0.0004),
        }
        dev_records, holdout_a = _make_full_80_records(dev_overrides, holdout_orig)

        holdout_mutated_overrides = {
            "hard_double_gated_1px": (1_000_000, -0.99),
            "soft_double_gated_1px": (0, 99.0),
            "soft_smooth_5px": (1_000_000, -0.99),
            "soft_binary_smooth_5px": (0, 99.0),
            "oracle_1px_soft_raw": (0, 99.0),
        }
        holdout_b = [
            _make_synthetic_record(
                r["triplet_id"],
                r["clip_id"],
                r["Series_Group_ID"],
                n_damaged=1_000_000,
                n_clean=4_000_000,
                cand_overrides=holdout_mutated_overrides,
            )
            for r in holdout_a
        ]

        dec_a = mod.select_l_occ_decision(dev_records, holdout_a, n_bootstrap=200, bootstrap_seed=123)
        dec_b = mod.select_l_occ_decision(dev_records, holdout_b, n_bootstrap=200, bootstrap_seed=123)

        self.assertEqual(dec_a["selected_target"], "soft_binary_smooth_5px")
        self.assertTrue(dec_a["l_occ_enabled"])
        self.assertTrue(dec_a["precheck_official"])

        # Invarian mutlak anti-kebocoran
        self.assertEqual(dec_a["selected_target"], dec_b["selected_target"])
        self.assertEqual(dec_a["l_occ_enabled"], dec_b["l_occ_enabled"])
        self.assertEqual(dec_a["selected_target_params"], dec_b["selected_target_params"])
        self.assertEqual(dec_a["g1_reference_target"], dec_b["g1_reference_target"])
        self.assertEqual(dec_a["g1_reference_recovery_pct"], dec_b["g1_reference_recovery_pct"])
        self.assertEqual(dec_a["candidates_dev"], dec_b["candidates_dev"])

        # Mutasi holdout tetap terlihat pada blok diagnostik terpisah
        ho_a = dec_a["holdout_diagnostic_only"]["candidates"]["soft_smooth_5px"]["holdout_recovery_pct"]
        ho_b = dec_b["holdout_diagnostic_only"]["candidates"]["soft_smooth_5px"]["holdout_recovery_pct"]
        self.assertNotAlmostEqual(ho_a, ho_b, places=3)
        self.assertAlmostEqual(ho_b, 100.0, places=3)

    def test_04_fallback_no_l_occ_uses_soft_smooth_5px_g1_ref(self) -> None:
        """Saat seluruh 4 kandidat trainable melanggar ΔLPIPS_clean > +0.001, wajib fallback no_l_occ dengan g1_reference_target='soft_smooth_5px'."""
        overrides = {
            "hard_double_gated_1px": (360, 0.0040),
            "soft_double_gated_1px": (340, 0.0020),
            "soft_smooth_5px": (295, 0.0015),  # acuan G1 saat no_l_occ = 29.5%
            "soft_binary_smooth_5px": (310, 0.0011),
            # Diagnostik punya skor sempurna tetapi TIDAK boleh terpilih
            "oracle_1px_soft_raw": (450, -0.0200),
            "oracle_binary_w0_w1": (440, -0.0150),
            "soft_smooth_17px": (400, -0.0100),
            "soft_smooth_33px": (390, -0.0100),
            "g0_heuristic_no_train": (380, -0.0100),
        }
        dev_records, holdout_records = _make_full_80_records(overrides, overrides)
        dec = mod.select_l_occ_decision(dev_records, holdout_records, n_bootstrap=100, bootstrap_seed=7)

        self.assertEqual(dec["selected_target"], "no_l_occ")
        self.assertFalse(dec["l_occ_enabled"])
        self.assertEqual(dec["selected_target_params"], {})
        self.assertEqual(dec["g1_reference_target"], "soft_smooth_5px")
        self.assertAlmostEqual(dec["g1_reference_recovery_pct"], 29.5, places=4)

    def test_05_only_four_rev2_candidates_trainable_and_tie_break(self) -> None:
        """Hanya 4 kandidat Rev 2 yang boleh menang seleksi; kandidat diagnostik tidak pernah menang; tie-break deterministik."""
        self.assertEqual(
            mod.TRAINABLE_CANDIDATE_NAMES,
            (
                "hard_double_gated_1px",
                "soft_double_gated_1px",
                "soft_smooth_5px",
                "soft_binary_smooth_5px",
            ),
        )
        # Semua diagnostik 100% recovery & -0.05 clean delta, tetap kalah oleh kandidat trainable yang lolos
        overrides_tie1 = {
            "hard_double_gated_1px": (400, 0.0025),  # gagal clean gate
            "soft_double_gated_1px": (300, 0.0008),
            "soft_smooth_5px": (300, 0.0002),  # seri recovery 30%, lebih bersih -> harus menang
            "soft_binary_smooth_5px": (250, 0.0001),
            "oracle_1px_soft_raw": (1000, -0.05),
            "oracle_binary_w0_w1": (1000, -0.05),
            "soft_smooth_17px": (1000, -0.05),
            "soft_smooth_33px": (1000, -0.05),
            "g0_heuristic_no_train": (1000, -0.05),
            "scale_curve_1_1": (1000, -0.05),
        }
        dev_rec1, ho_rec1 = _make_full_80_records(overrides_tie1, overrides_tie1)
        dec1 = mod.select_l_occ_decision(dev_rec1, ho_rec1, n_bootstrap=100)
        self.assertEqual(dec1["selected_target"], "soft_smooth_5px")
        self.assertTrue(dec1["l_occ_enabled"])
        self.assertEqual(dec1["selected_target_params"]["kernel_size"], 5)

        # Tie-break 2: recovery & clean_delta identik pada 4 trainable -> urutan kanonik Rev 2
        overrides_tie2 = {
            "hard_double_gated_1px": (300, 0.0003),
            "soft_double_gated_1px": (300, 0.0003),
            "soft_smooth_5px": (300, 0.0003),
            "soft_binary_smooth_5px": (300, 0.0003),
            "oracle_1px_soft_raw": (1000, -0.05),
        }
        dev_rec2, ho_rec2 = _make_full_80_records(overrides_tie2, overrides_tie2)
        dec2 = mod.select_l_occ_decision(dev_rec2, ho_rec2, n_bootstrap=100)
        self.assertEqual(dec2["selected_target"], "hard_double_gated_1px")

    def test_06_compute_l_occ_target_tensor_all_candidates_and_g0_gt_free(self) -> None:
        """Uji compute_l_occ_target_tensor untuk seluruh kandidat Rev 2 & diagnostik + bukti G0 bebas GT."""
        import torch
        from scripts.diag_rife_anime_anatomy import compute_mask_oracle_pred

        torch.manual_seed(42)
        b, c, h, w = 2, 3, 19, 25
        w0 = torch.rand(b, c, h, w, dtype=torch.float32)
        w1 = torch.rand(b, c, h, w, dtype=torch.float32)
        gt = torch.rand(b, c, h, w, dtype=torch.float32)
        m0_logit = torch.randn(b, 1, h, w, dtype=torch.float32)

        for cname in mod.ALL_CANDIDATE_NAMES:
            out = mod.compute_l_occ_target_tensor(w0, w1, gt, m0_logit, cname)
            self.assertEqual(tuple(out.shape), (b, 1, h, w), msg=f"Shape salah untuk {cname}")
            self.assertEqual(out.dtype, torch.float32)
            self.assertTrue(torch.isfinite(out).all().item(), msg=f"NaN/Inf pada {cname}")
            self.assertGreaterEqual(float(out.min().item()), 0.0, msg=f"Min < 0 pada {cname}")
            self.assertLessEqual(float(out.max().item()), 1.0, msg=f"Max > 1 pada {cname}")

            # Edge case W0 == W1 (penyebut nol) harus tetap finite dan dalam [0, 1]
            out_eq = mod.compute_l_occ_target_tensor(w0, w0.clone(), gt, m0_logit, cname)
            self.assertTrue(torch.isfinite(out_eq).all().item(), msg=f"NaN/Inf saat W0==W1 pada {cname}")
            self.assertGreaterEqual(float(out_eq.min().item()), 0.0)
            self.assertLessEqual(float(out_eq.max().item()), 1.0)

        # Bukti G0 heuristic 100% bebas GT (mutasi GT tidak mengubah output sedikit pun)
        g0_a = mod.compute_l_occ_target_tensor(w0, w1, gt, m0_logit, "g0_heuristic_no_train")
        g0_b = mod.compute_l_occ_target_tensor(w0, w1, torch.zeros_like(gt), m0_logit, "g0_heuristic_no_train")
        torch.testing.assert_close(g0_a, g0_b, atol=0.0, rtol=0.0)

        # Paritas numerik oracle_1px_soft_raw terhadap 1A compute_mask_oracle_pred
        m_oracle = mod.compute_l_occ_target_tensor(w0[:1], w1[:1], gt[:1], m0_logit[:1], "oracle_1px_soft_raw")
        pred_t = (m_oracle * w0[:1] + (1.0 - m_oracle) * w1[:1]).clamp(0.0, 1.0)[0].permute(1, 2, 0).numpy()
        pred_1a = compute_mask_oracle_pred(
            w0[0].permute(1, 2, 0).numpy(),
            w1[0].permute(1, 2, 0).numpy(),
            gt[0].permute(1, 2, 0).numpy(),
        )
        np.testing.assert_allclose(pred_t, pred_1a, atol=1e-5)

        # Tolak no_l_occ, nama asing, dan dimensi salah
        with self.assertRaises(ValueError):
            mod.compute_l_occ_target_tensor(w0, w1, gt, m0_logit, "no_l_occ")
        with self.assertRaises(ValueError):
            mod.compute_l_occ_target_tensor(w0, w1, gt, m0_logit, "kandidat_khayalan")
        with self.assertRaises(ValueError):
            mod.compute_l_occ_target_tensor(w0, w1[:, :, :-1, :], gt, m0_logit, "soft_smooth_5px")

    def test_07_precheck_official_false_on_partial_overlap_mismatch_and_empty_dev(self) -> None:
        """Uji fail-closed dev_records kosong + precheck_official=False pada parsial, irisan clip_id, dan mismatch manifest."""
        # 1. dev_records kosong -> ValueError
        with self.assertRaises(ValueError):
            mod.select_l_occ_decision([], [])

        dev_full, ho_full = _make_full_80_records()
        all_tids = [r["triplet_id"] for r in dev_full] + [r["triplet_id"] for r in ho_full]

        # 2. Resmi penuh (56 dev + 24 holdout + ID cocok + 0 irisan) -> precheck_official=True
        dec_ok = mod.select_l_occ_decision(
            dev_full, ho_full, n_bootstrap=50, locked_manifest_triplet_ids=all_tids
        )
        self.assertTrue(dec_ok["precheck_official"])
        self.assertEqual(dec_ok["decision_basis"], "dev_only_56_clips")
        self.assertEqual(dec_ok["selection_clip_count"], 56)
        self.assertEqual(set(dec_ok["selection_series"]), mod.LOCKED_DEV_SERIES_SET)

        # 3. Parsial (<56 klip dev) -> precheck_official=False, decision_basis="partial_dev_non_official"
        dec_partial = mod.select_l_occ_decision(dev_full[:20], ho_full, n_bootstrap=50)
        self.assertFalse(dec_partial["precheck_official"])
        self.assertEqual(dec_partial["decision_basis"], "partial_dev_non_official")

        # 4. Terpotong max_samples -> precheck_official=False
        dec_trunc = mod.select_l_occ_decision(
            dev_full, ho_full, n_bootstrap=50, truncated_by_max_samples=True
        )
        self.assertFalse(dec_trunc["precheck_official"])
        self.assertIn("truncated_by_max_samples", dec_trunc["official_ineligible_reasons"])

        # 5. Irisan clip_id antara dev dan holdout -> precheck_official=False
        ho_overlap = [dict(r) for r in ho_full]
        ho_overlap[0]["clip_id"] = dev_full[0]["clip_id"]
        dec_overlap = mod.select_l_occ_decision(dev_full, ho_overlap, n_bootstrap=50)
        self.assertFalse(dec_overlap["precheck_official"])
        self.assertTrue(
            any("clip_id_overlap" in r for r in dec_overlap["official_ineligible_reasons"])
        )

        # 6. Mismatch triplet_id terhadap manifest terkunci -> precheck_official=False
        dec_mismatch = mod.select_l_occ_decision(
            dev_full,
            ho_full,
            n_bootstrap=50,
            locked_manifest_triplet_ids=all_tids[:-1] + ["TID_LAIN_999"],
        )
        self.assertFalse(dec_mismatch["precheck_official"])
        self.assertIn("manifest_triplet_id_mismatch", dec_mismatch["official_ineligible_reasons"])

        # 7. locked_manifest_missing=True -> fail-closed precheck_official=False (#557)
        dec_missing_ref = mod.select_l_occ_decision(
            dev_full, ho_full, n_bootstrap=50, locked_manifest_missing=True
        )
        self.assertFalse(dec_missing_ref["precheck_official"])
        self.assertIn("locked_manifest_missing", dec_missing_ref["official_ineligible_reasons"])

        # 8. Manipulasi clip_id / Series_Group_ID dengan triplet_id sama -> manifest_identity_mismatch (#557)
        locked_ids = [
            (r["triplet_id"], r["clip_id"], r["Series_Group_ID"]) for r in (dev_full + ho_full)
        ]
        dec_id_ok = mod.select_l_occ_decision(
            dev_full, ho_full, n_bootstrap=50, locked_manifest_identities=locked_ids
        )
        self.assertTrue(dec_id_ok["precheck_official"])

        dev_tampered_clip = [dict(r) for r in dev_full]
        dev_tampered_clip[0]["clip_id"] = "CLIP_TERMANIPULASI_999"
        dec_id_bad_clip = mod.select_l_occ_decision(
            dev_tampered_clip, ho_full, n_bootstrap=50, locked_manifest_identities=locked_ids
        )
        self.assertFalse(dec_id_bad_clip["precheck_official"])
        self.assertIn("manifest_identity_mismatch", dec_id_bad_clip["official_ineligible_reasons"])

        dev_tampered_series = [dict(r) for r in dev_full]
        dev_tampered_series[0]["Series_Group_ID"] = "WIND_BREAKER"
        dec_id_bad_series = mod.select_l_occ_decision(
            dev_tampered_series, ho_full, n_bootstrap=50, locked_manifest_identities=locked_ids
        )
        self.assertFalse(dec_id_bad_series["precheck_official"])
        self.assertIn("manifest_identity_mismatch", dec_id_bad_series["official_ineligible_reasons"])

    def test_08_binary_by_d0_default_null_and_optional_with_d0(self) -> None:
        """Default binary_by_d0=None ('no_pixel_map'); flag --with-d0 mengisi diagnostik tanpa mengubah seleksi."""
        dev_full, ho_full = _make_full_80_records()
        dec_default = mod.select_l_occ_decision(dev_full, ho_full, n_bootstrap=50)
        self.assertIsNone(dec_default["binary_by_d0"])
        self.assertEqual(dec_default["binary_by_d0_reason"], "no_pixel_map")

        # Dengan d0 counts (simulasi --with-d0) -> terisi diagnostik, seleksi tidak berubah
        dev_with_d0 = [dict(r) for r in dev_full]
        for r in dev_with_d0:
            r["binary_by_d0_counts"] = {
                "one_sided_valid_source": {"n_damaged": 100, "n_recovered": 45},
                "curved_or_pose": {"n_damaged": 100, "n_recovered": 10},
            }
        dec_d0 = mod.select_l_occ_decision(dev_with_d0, ho_full, n_bootstrap=50)
        self.assertIsNotNone(dec_d0["binary_by_d0"])
        self.assertEqual(dec_d0["binary_by_d0_reason"], "computed_with_d0_pixel_map")
        self.assertAlmostEqual(dec_d0["binary_by_d0"]["one_sided_valid_source"]["recovery_pct"], 45.0, places=4)
        self.assertEqual(dec_d0["selected_target"], dec_default["selected_target"])

    def test_09_reject_foreign_series_and_frozen_paths(self) -> None:
        """Tolak keras seri asing (Val/Test/tidak dikenal), kebocoran seri, dan direktori output beku."""
        bad_rows = [{"triplet_id": "T_BAD", "clip_id": "C_BAD", "Series_Group_ID": "CHAINSAW_MAN"}]
        with self.assertRaises(ValueError):
            mod.partition_manifest_rows(bad_rows)

        leaked_dev = [_make_synthetic_record("T_LEAK", "C_LEAK", "VIVY")]
        with self.assertRaises(ValueError):
            mod.select_l_occ_decision(leaked_dev, [])

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            forbidden_dirs = [
                root / "06_CHECKPOINTS" / "pretrained",
                root / "06_CHECKPOINTS" / "pretrained" / "sub",
                root / "07_EVAL_RESULTS" / "m1_diag_anatomy_80",
                root / "07_EVAL_RESULTS" / "m1_diag_anatomy_80" / "nested",
                root / "Val",
                root / "Test" / "run1",
                root / "05_PATCHES_V3_EVAL" / "val_v3_clean",
                root / "model",
            ]
            for fdir in forbidden_dirs:
                with self.assertRaises(ValueError, msg=f"Seharusnya menolak {fdir}"):
                    mod.validate_output_dir(fdir, data_root=root)

            ok_dir = root / "07_EVAL_RESULTS" / "m2_precheck_mocc_oracle"
            resolved = mod.validate_output_dir(ok_dir, data_root=root)
            self.assertEqual(resolved, ok_dir.resolve())

    def test_10_end_to_end_cpu_resume_reset_order_sha256_and_identity_checks(self) -> None:
        """Uji crash + baris JSONL ujung terpotong + reset --no-resume sebelum meta + SHA-256 checkpoint + verifikasi identitas record."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            manifest_path = root / "mini_manifest.csv"
            out_dir = root / "07_EVAL_RESULTS" / "m2_precheck_unit"
            pretrained_dummy = root / "dummy_flownet.pkl"
            pretrained_dummy.write_bytes(b"weights_v1")

            rows = []
            for idx, sg in enumerate(mod.LOCKED_DEV_SERIES + mod.LOCKED_HOLDOUT_SERIES):
                rows.append(
                    {
                        "triplet_id": f"TRIP_{idx:03d}",
                        "clip_id": f"CLIP_{idx:03d}",
                        "Series_Group_ID": sg,
                        "idx_A": "0",
                        "idx_B": "2",
                        "idx_C": "4",
                        "diag_role": "diagnosis_case",
                    }
                )
            with manifest_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

            rng = np.random.default_rng(77)
            h, w_img = 24, 32
            frame_bank: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
            for r in rows:
                a = rng.uniform(0.0, 1.0, size=(h, w_img, 3)).astype(np.float32)
                c = rng.uniform(0.0, 1.0, size=(h, w_img, 3)).astype(np.float32)
                gt = a.copy()
                gt[:, w_img // 2 :, :] = c[:, w_img // 2 :, :]
                frame_bank[r["triplet_id"]] = (a, gt, c)

            def mock_rife_runner(img_a: np.ndarray, img_c: np.ndarray) -> Dict[str, np.ndarray]:
                m_logit = np.zeros((h, w_img), dtype=np.float32)
                pred = 0.5 * img_a + 0.5 * img_c
                return {
                    "pred": pred,
                    "w0": img_a,
                    "w1": img_c,
                    "mask": np.full((h, w_img), 0.5, np.float32),
                    "mask_logit": m_logit,
                }

            def mock_lpips_spatial(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
                return np.mean(np.abs(pred - gt), axis=-1).astype(np.float32) * 1.5

            # 1. Run 1 crash di sampel ke-5 -> 4 baris valid tersimpan
            calls_run1: List[str] = []

            def crash_on_5th(_root: Path, row: Mapping[str, Any]):
                tid = str(row["triplet_id"])
                if len(calls_run1) == 4:
                    raise RuntimeError("Simulated mid-run crash")
                calls_run1.append(tid)
                return frame_bank[tid]

            with self.assertRaises(RuntimeError):
                mod.run_precheck_mocc_oracle(
                    data_root=root,
                    manifest_path=manifest_path,
                    pretrained_path=pretrained_dummy,
                    out_dir=out_dir,
                    device="cpu",
                    resume=True,
                    n_bootstrap=50,
                    decode_fn=crash_on_5th,
                    rife_runner=mock_rife_runner,
                    lpips_spatial_fn=mock_lpips_spatial,
                )

            jsonl_path = out_dir / "precheck_progress.jsonl"
            # Tambahkan baris ujung terpotong (simulasi crash tengah tulis) -> harus diabaikan aman saat resume
            with jsonl_path.open("a", encoding="utf-8") as f:
                f.write('{"triplet_id": "TRUNCATED_PARTIAL')

            # 2. Run 2 resume=True -> hanya 6 sampel sisa dijalankan, binary_by_d0=None, precheck_official=False (10<80)
            calls_run2: List[str] = []

            def resume_decode(_root: Path, row: Mapping[str, Any]):
                tid = str(row["triplet_id"])
                calls_run2.append(tid)
                return frame_bank[tid]

            result = mod.run_precheck_mocc_oracle(
                data_root=root,
                manifest_path=manifest_path,
                pretrained_path=pretrained_dummy,
                out_dir=out_dir,
                device="cpu",
                resume=True,
                n_bootstrap=50,
                decode_fn=resume_decode,
                rife_runner=mock_rife_runner,
                lpips_spatial_fn=mock_lpips_spatial,
            )
            self.assertEqual(len(calls_run1), 4)
            self.assertEqual(len(calls_run2), 6)

            dec_json = json.loads(Path(result["decision_path"]).read_text(encoding="utf-8"))
            self.assertEqual(dec_json["schema_version"], "mocc_precheck_v1")
            self.assertFalse(dec_json["precheck_official"])
            self.assertEqual(dec_json["decision_basis"], "partial_dev_non_official")
            self.assertIsNone(dec_json["binary_by_d0"])
            self.assertEqual(dec_json["binary_by_d0_reason"], "no_pixel_map")
            self.assertEqual(dec_json["selection_clip_count"], 7)

            # 3. Verifikasi identitas record resume: ubah clip_id pada 1 baris JSONL -> wajib raise ValueError
            lines = jsonl_path.read_text(encoding="utf-8").splitlines()
            tampered = json.loads(lines[0])
            tampered["clip_id"] = "CLIP_PALSU_999"
            lines[0] = json.dumps(tampered)
            jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                mod.run_precheck_mocc_oracle(
                    data_root=root,
                    manifest_path=manifest_path,
                    pretrained_path=pretrained_dummy,
                    out_dir=out_dir,
                    device="cpu",
                    resume=True,
                    n_bootstrap=50,
                    decode_fn=resume_decode,
                    rife_runner=mock_rife_runner,
                    lpips_spatial_fn=mock_lpips_spatial,
                )

            # 4. Verifikasi --no-resume (resume=False) menghapus JSONL lama SEBELUM evaluasi baru
            #    (bahkan bila crash di sampel ke-1, JSONL lama tidak tersisa!)
            def crash_immediately(_root: Path, _row: Mapping[str, Any]):
                raise RuntimeError("Immediate crash after reset")

            with self.assertRaises(RuntimeError):
                mod.run_precheck_mocc_oracle(
                    data_root=root,
                    manifest_path=manifest_path,
                    pretrained_path=pretrained_dummy,
                    out_dir=out_dir,
                    device="cpu",
                    resume=False,
                    n_bootstrap=50,
                    decode_fn=crash_immediately,
                    rife_runner=mock_rife_runner,
                    lpips_spatial_fn=mock_lpips_spatial,
                )
            self.assertFalse(jsonl_path.exists(), msg="JSONL lama seharusnya sudah dihapus sebelum run baru dimulai.")

            # 5. Verifikasi SHA-256 pretrained mengikat fingerprint (ubah isi dummy_flownet.pkl -> fingerprint berubah)
            fp1 = mod.build_resume_fingerprint("msha", mod.ALL_CANDIDATE_NAMES, pretrained_path=pretrained_dummy)
            pretrained_dummy.write_bytes(b"weights_v2_modified")
            fp2 = mod.build_resume_fingerprint("msha", mod.ALL_CANDIDATE_NAMES, pretrained_path=pretrained_dummy)
            self.assertNotEqual(fp1, fp2)

    def test_11_default_d0_factory_real_1a_api_and_custom_candidates(self) -> None:
        """Uji langsung `_default_d0_cat_map_fn_factory` terhadap API asli 1A (mock flow_fn) + candidate_names kustom tanpa oracle_binary_w0_w1 (#567/#569/#559)."""
        rng = np.random.default_rng(2026)
        h, w_img = 24, 32
        img_a = rng.uniform(0.0, 1.0, size=(h, w_img, 3)).astype(np.float32)
        img_c = rng.uniform(0.0, 1.0, size=(h, w_img, 3)).astype(np.float32)
        img_b = img_a.copy()
        img_b[:, w_img // 2 :, :] = img_c[:, w_img // 2 :, :]

        def mock_flow_fn(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
            return np.zeros((2, src.shape[0], src.shape[1]), dtype=np.float32)

        d0_fn = mod._default_d0_cat_map_fn_factory(
            PROJECT_ROOT, device="cpu", flow_fn_override=mock_flow_fn
        )

        def mock_rife_runner(a: np.ndarray, c: np.ndarray) -> Dict[str, np.ndarray]:
            return {
                "pred": 0.5 * a + 0.5 * c,
                "w0": a,
                "w1": c,
                "mask": np.full((h, w_img), 0.5, dtype=np.float32),
                "mask_logit": np.zeros((h, w_img), dtype=np.float32),
            }

        def mock_lpips_spatial(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
            return np.mean(np.abs(pred - gt), axis=-1).astype(np.float32) * 1.6

        row = {
            "triplet_id": "TRIP_D0_REAL_1A",
            "clip_id": "CLIP_D0_001",
            "Series_Group_ID": "AKUDAMA_DRIVE",
            "diag_role": "diagnosis_case",
        }
        # Uji dengan candidate_names kustom TANPA "oracle_binary_w0_w1": binary_by_d0_counts tetap terisi!
        rec = mod.evaluate_single_triplet(
            row=row,
            img_a=img_a,
            img_b_gt=img_b,
            img_c=img_c,
            rife_runner=mock_rife_runner,
            lpips_spatial_fn=mock_lpips_spatial,
            candidate_names=("soft_smooth_5px",),
            device="cpu",
            fingerprint="fp_d0_test",
            d0_cat_map_fn=d0_fn,
        )
        self.assertIn("binary_by_d0_counts", rec)
        self.assertIsInstance(rec["binary_by_d0_counts"], dict)
        self.assertEqual(len(rec["binary_by_d0_counts"]), 8)
        total_d0_dmg = sum(v["n_damaged"] for v in rec["binary_by_d0_counts"].values())
        self.assertEqual(total_d0_dmg, rec["n_damaged"])
        self.assertGreater(total_d0_dmg, 0)

    def test_12_run_precheck_fail_closed_when_locked_manifest_missing(self) -> None:
        """run_precheck_mocc_oracle wajib precheck_official=False ('locked_manifest_missing') bila rujukan manifest terkunci tidak ada di data_root (#557)."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Sengaja TIDAK membuat root / 07_EVAL_RESULTS/m1_diag_anatomy_80/diagnosis_manifest_locked.csv
            custom_manifest = root / "custom_80_manifest.csv"
            out_dir = root / "07_EVAL_RESULTS" / "m2_precheck_no_ref"
            pretrained_dummy = root / "flownet.pkl"
            pretrained_dummy.write_bytes(b"weights")

            dev_rows, ho_rows = _make_full_80_records()
            all_rows = dev_rows + ho_rows
            with custom_manifest.open("w", encoding="utf-8", newline="") as f:
                fields = ["triplet_id", "clip_id", "Series_Group_ID", "diag_role"]
                w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
                w.writeheader()
                w.writerows(all_rows)

            h, w_img = 16, 16
            img_a = np.zeros((h, w_img, 3), dtype=np.float32)
            img_c = np.ones((h, w_img, 3), dtype=np.float32)
            img_b = img_a.copy()

            def decode_stub(_root: Path, _row: Mapping[str, Any]):
                return img_a, img_b, img_c

            def rife_stub(a: np.ndarray, c: np.ndarray) -> Dict[str, np.ndarray]:
                return {
                    "pred": 0.5 * a + 0.5 * c,
                    "w0": a,
                    "w1": c,
                    "mask": np.full((h, w_img), 0.5, dtype=np.float32),
                    "mask_logit": np.zeros((h, w_img), dtype=np.float32),
                }

            def lpips_stub(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
                return np.mean(np.abs(pred - gt), axis=-1).astype(np.float32)

            res = mod.run_precheck_mocc_oracle(
                data_root=root,
                manifest_path=custom_manifest,
                pretrained_path=pretrained_dummy,
                out_dir=out_dir,
                device="cpu",
                resume=False,
                n_bootstrap=20,
                candidate_names=("soft_smooth_5px",),
                decode_fn=decode_stub,
                rife_runner=rife_stub,
                lpips_spatial_fn=lpips_stub,
            )
            dec = res["decision"]
            self.assertFalse(dec["precheck_official"])
            self.assertEqual(dec["decision_basis"], "partial_dev_non_official")
            self.assertIn("locked_manifest_missing", dec["official_ineligible_reasons"])


if __name__ == "__main__":
    unittest.main()
