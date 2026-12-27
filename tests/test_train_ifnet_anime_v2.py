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
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SCRIPT_PATH = REPO_ROOT / "scripts" / "train_ifnet_anime_v2.py"
REAL_TRAIN_MANIFEST = REPO_ROOT / "05_PATCHES_576_V3_CLEAN" / "train_v3_clean_manifest.csv"


def _write_png_rgb(path: Path, arr_u8: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr_u8, mode="RGB").save(path)


def _make_synthetic_backbone_ckpt(path: Path, seed: int = 7) -> Path:
    import torch
    from model.IFNet_HDv3 import IFNet

    torch.manual_seed(int(seed))
    net = IFNet()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, str(path))
    return path


def _make_synthetic_manifest_and_patches(
    root: Path,
    *,
    n_dev_per_series: int = 2,
    n_holdout_per_series: int = 2,
    hw: Tuple[int, int] = (64, 64),
) -> Tuple[Path, Path]:
    from scripts.train_ifnet_anime_v2 import LOCKED_DEV_SERIES, LOCKED_HOLDOUT_SERIES

    patch_root = root / "patches"
    manifest_csv = root / "train_manifest.csv"
    h, w = hw
    rng = np.random.default_rng(12345)

    rows: List[Dict[str, Any]] = []
    idx = 0
    for ser in list(LOCKED_DEV_SERIES) + list(LOCKED_HOLDOUT_SERIES):
        n_items = n_dev_per_series if ser in LOCKED_DEV_SERIES else n_holdout_per_series
        for k in range(n_items):
            idx += 1
            tid = f"T{idx:04d}"
            cid = f"{ser}_clip_{k:02d}"
            base_a = rng.integers(30, 220, size=(h, w, 3), dtype=np.uint8)
            base_c = np.roll(base_a, shift=3, axis=1)
            base_b = ((base_a.astype(np.float32) + base_c.astype(np.float32)) * 0.5).astype(np.uint8)
            base_b[h // 4 : h // 2, w // 4 : w // 2, 0] = 245
            base_b[h // 4 : h // 2, w // 4 : w // 2, 1] = 20

            rel_a = f"{ser}/{tid}_A.png"
            rel_b = f"{ser}/{tid}_B.png"
            rel_c = f"{ser}/{tid}_C.png"
            _write_png_rgb(patch_root / rel_a, base_a)
            _write_png_rgb(patch_root / rel_b, base_b)
            _write_png_rgb(patch_root / rel_c, base_c)

            rows.append(
                {
                    "split": "train",
                    "triplet_id": tid,
                    "clip_id": cid,
                    "Series_Group_ID": ser,
                    "rel_A": rel_a,
                    "rel_B": rel_b,
                    "rel_C": rel_c,
                    "t": "0.5",
                }
            )

    fieldnames = ["split", "triplet_id", "clip_id", "Series_Group_ID", "rel_A", "rel_B", "rel_C", "t"]
    with manifest_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return manifest_csv, patch_root


def _write_precheck_json(
    path: Path,
    *,
    l_occ_enabled: bool = True,
    selected_target: str = "soft_smooth_5px",
    precheck_official: Any = True,
    decision_basis: str = "dev_only_56_clips",
    selection_clip_count: int = 56,
    selection_series: Optional[List[str]] = None,
    g1_reference_target: Optional[str] = None,
    g1_reference_recovery_pct: float = 25.0,
    candidates_dev: Optional[Dict[str, Any]] = None,
    schema_version: str = "mocc_precheck_v1",
) -> Path:
    from scripts.train_ifnet_anime_v2 import LOCKED_DEV_SERIES

    sel_ser = list(LOCKED_DEV_SERIES) if selection_series is None else list(selection_series)
    ref_t = g1_reference_target if g1_reference_target is not None else (
        selected_target if l_occ_enabled else "soft_smooth_5px"
    )
    default_cands = {
        "soft_smooth_5px": {
            "dev_clean_gate_pass": True,
            "dev_delta_lpips_clean": 0.0002,
            "dev_recovery_pct": 25.0,
            "params": {"kernel_size": 5, "eps": 1e-6, "base_prior_weight": 1e-4},
        },
        "soft_binary_smooth_5px": {
            "dev_clean_gate_pass": True,
            "dev_delta_lpips_clean": 0.0004,
            "dev_recovery_pct": 22.0,
            "params": {"kernel_size": 5, "temp": 0.02, "eps": 1e-6, "base_prior_weight": 1e-4},
        },
        "hard_double_gated_1px": {
            "dev_clean_gate_pass": False,
            "dev_delta_lpips_clean": 0.0045,
            "dev_recovery_pct": 30.0,
            "params": {"margin": 0.03, "min_diff": 0.04},
        },
    }
    payload = {
        "schema_version": schema_version,
        "precheck_official": precheck_official,
        "decision_basis": decision_basis,
        "selection_series": sel_ser,
        "selection_clip_count": selection_clip_count,
        "dev_series": sel_ser,
        "dev_clip_count": selection_clip_count,
        "l_occ_enabled": l_occ_enabled,
        "selected_target": selected_target,
        "selected_target_params": {"kernel_size": 5, "eps": 1e-6, "base_prior_weight": 1e-4} if l_occ_enabled else {},
        "g1_reference_target": ref_t,
        "g1_reference_recovery_pct": g1_reference_recovery_pct,
        "candidates_dev": default_cands if candidates_dev is None else candidates_dev,
        "decision": "USE_L_OCC_SOFT_SMOOTH_5PX" if l_occ_enabled else "FALLBACK_NO_L_OCC",
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _make_full_multi_t_pass_matrix(delta_val: float = 0.0002) -> Dict[str, Any]:
    from scripts.train_ifnet_anime_v2 import LOCKED_HOLDOUT_SERIES, MULTI_T_BUCKETS, summarize_multi_t_matrix

    cell_deltas = {
        ser: {bkt: [delta_val, delta_val] for bkt in MULTI_T_BUCKETS} for ser in LOCKED_HOLDOUT_SERIES
    }
    return summarize_multi_t_matrix(cell_deltas)


def _make_official_seed_result(
    *,
    seed_index: int,
    seed_val: int,
    ckpt_sha: str,
    base_sha: str,
    precheck_sha: str,
    arch_config: Mapping[str, Any],
    train_manifest_sha: str = "m" * 64,
    multi_t_manifest_sha: str = "",
    prior_g2_decision_sha: str = "",
    remediation_round: int = 0,
    recovery_pct: float = 14.0,
    ci95_lo_pct: float = 8.2,
    delta_lpips_clean: float = 0.0002,
    mt_matrix: Optional[Mapping[str, Any]] = None,
    bootstrap_valid: bool = True,
    n_valid_replicates: int = 2000,
    eval_resolution: Optional[List[str]] = None,
    n_triplets: int = 1108,
    n_clips: int = 429,
    unfreeze_last_block: bool = False,
    epochs: int = 2,
    batch_size: int = 4,
    lr: float = 5e-4,
    ema_decay: float = 0.995,
    max_steps: Optional[int] = None,
    global_step: int = 1796,
    loss_formulation: Optional[str] = None,
) -> Dict[str, Any]:
    from scripts.train_ifnet_anime_v2 import LOCKED_HOLDOUT_SERIES, LOSS_FORMULATION_VERSION

    eff_loss_form = LOSS_FORMULATION_VERSION if loss_formulation is None else str(loss_formulation)
    mt = dict(mt_matrix) if mt_matrix is not None else _make_full_multi_t_pass_matrix()
    return {
        "seed_index": seed_index,
        "ckpt_path": f"/tmp/seed_{seed_val}.pt",
        "ckpt_sha256": ckpt_sha,
        "ckpt_meta": {
            "stage": f"train_g2_r{remediation_round}",
            "split": "dev_7_series",
            "seed": seed_val,
            "remediation_round": remediation_round,
            "base_ckpt_sha256": base_sha,
            "precheck_sha256": precheck_sha,
            "selected_target": "soft_smooth_5px",
            "target_mode": "auto",
            "l_occ_enabled": True,
            "arch_config": dict(arch_config),
            "lambda_occ": 0.5,
            "lambda_clean_anchor": 0.25,
            "lambda_dists": 0.0,
            "unfreeze_last_block": unfreeze_last_block,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "ema_decay": ema_decay,
            "max_steps": max_steps,
            "global_step": global_step,
            "train_manifest_sha256": train_manifest_sha,
            "loss_formulation": eff_loss_form,
            "multi_t_manifest_sha256": multi_t_manifest_sha,
            "prior_g2_decision_sha256": prior_g2_decision_sha,
        },
        "n_triplets": n_triplets,
        "n_clips": n_clips,
        "eval_resolution": ["1080x1920"] if eval_resolution is None else list(eval_resolution),
        "recovery_pct": recovery_pct,
        "ci95_lo_pct": ci95_lo_pct,
        "ci95_hi_pct": recovery_pct + 4.0,
        "bootstrap_valid": bootstrap_valid,
        "n_valid_bootstrap_replicates": n_valid_replicates,
        "n_bootstrap_clusters": n_clips,
        "delta_lpips_clean": delta_lpips_clean,
        "delta_lpips_multi_t": mt.get("global_delta_lpips"),
        "multi_t_by_series_bucket": mt,
        "by_series": {
            ser: {"n_triplets": 100, "n_clips": 40, "recovery_pct": recovery_pct, "delta_lpips_clean": delta_lpips_clean}
            for ser in LOCKED_HOLDOUT_SERIES
        },
    }


class TestTrainIFNetAnimeV2(unittest.TestCase):
    def test_01_torch_on_import_false_zero_assert_and_cli_flags(self) -> None:
        tree = ast.parse(SCRIPT_PATH.read_text(encoding="utf-8"))
        asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        self.assertEqual(len(asserts), 0, f"Ditemukan {len(asserts)} assert pada {SCRIPT_PATH}")

        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        code = (
            "import sys; "
            f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
            "import scripts.train_ifnet_anime_v2 as m; "
            "bad = [k for k in ('torch', 'lpips', 'DISTS_pytorch') if k in sys.modules]; "
            "print('BAD=' + ','.join(bad))"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        self.assertEqual(proc.stdout.strip(), "BAD=", f"Modul berat ikut terimpor: {proc.stdout}")

        for sub, required_flags in (
            ("overfit-g1", ("--no-fullres-skip", "--no-flow-geom", "--target-mode", "--anatomy-csv", "--baseline-ckpt")),
            ("train-g2", ("--g1-report", "--stage-a-g2-decision", "--prior-g2-decision", "--save-every-steps", "--baseline-ckpt")),
            ("eval-g2", ("--baseline-ckpt", "--bootstrap-b", "--multi-t-clips-per-series", "--prior-g2-decision")),
            ("train-full", ("--g2-decision", "--save-every-steps", "--multi-t-dev-manifest")),
        ):
            hp = subprocess.run(
                [sys.executable, "-B", str(SCRIPT_PATH), sub, "--help"],
                capture_output=True,
                text=True,
                env=env,
                check=True,
            )
            for fl in required_flags:
                self.assertIn(fl, hp.stdout, f"Flag {fl} hilang di subcommand {sub}")

    def test_02_real_manifest_locked_split_and_strict_precheck_target_override(self) -> None:
        from scripts.train_ifnet_anime_v2 import (
            LOCKED_DEV_SERIES_SET,
            LOCKED_HOLDOUT_SERIES_SET,
            load_and_split_train_manifest,
            load_precheck_decision,
        )

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            p_unoff = _write_precheck_json(td_p / "unoff.json", precheck_official=False)
            with self.assertRaises(ValueError):
                load_precheck_decision(p_unoff)

            p_ok = _write_precheck_json(td_p / "ok.json", l_occ_enabled=True, selected_target="soft_smooth_5px")
            # #560: override ke target yang gagal clean gate (`hard_double_gated_1px`) wajib ditolak
            with self.assertRaises(ValueError):
                load_precheck_decision(p_ok, target_mode_override="hard_double_gated_1px")

            # Override ke target yang lolos clean gate (`soft_binary_smooth_5px`) diizinkan
            dec_ov = load_precheck_decision(p_ok, target_mode_override="soft_binary_smooth_5px")
            self.assertEqual(dec_ov["selected_target"], "soft_binary_smooth_5px")
            self.assertEqual(dec_ov["target_mode"], "soft_binary_smooth_5px")

            # #582-#584: integrasi NYATA dengan keluaran select_l_occ_decision milik 2B (`dev_clean_gate_pass`)
            import scripts.precheck_mocc_oracle as precheck_2b

            dev_recs: List[Dict[str, Any]] = []
            ho_recs: List[Dict[str, Any]] = []
            all_ids: List[Tuple[str, str, str]] = []
            cand_ov = {
                "soft_smooth_5px": (250, 0.0002),
                "soft_binary_smooth_5px": (220, 0.0003),
                "hard_double_gated_1px": (300, 0.0050),  # gagal clean gate (> 0.001)
            }
            for s_idx, sg in enumerate(precheck_2b.LOCKED_DEV_SERIES):
                for k in range(8):
                    tid = f"DEV_S{s_idx}_K{k}"
                    cid = f"DEV_CLIP_{s_idx}_{k}"
                    all_ids.append((tid, cid, sg))
                    rec: Dict[str, Any] = {
                        "triplet_id": tid,
                        "clip_id": cid,
                        "Series_Group_ID": sg,
                        "split": "dev",
                        "n_damaged": 1000,
                        "n_clean": 5000,
                    }
                    for cname in precheck_2b.ALL_CANDIDATE_NAMES:
                        n_rec, c_delta = cand_ov.get(cname, (200, 0.0002))
                        rec[f"cand__{cname}__n_recovered"] = int(n_rec)
                        rec[f"cand__{cname}__recovery_rate"] = float(n_rec) / 1000.0
                        rec[f"cand__{cname}__clean_delta_sum"] = float(c_delta) * 5000.0
                        rec[f"cand__{cname}__clean_lpips_delta"] = float(c_delta)
                    dev_recs.append(rec)
            for s_idx, sg in enumerate(precheck_2b.LOCKED_HOLDOUT_SERIES):
                for k in range(8):
                    tid = f"HO_S{s_idx}_K{k}"
                    cid = f"HO_CLIP_{s_idx}_{k}"
                    all_ids.append((tid, cid, sg))
                    rec = {
                        "triplet_id": tid,
                        "clip_id": cid,
                        "Series_Group_ID": sg,
                        "split": "holdout",
                        "n_damaged": 1000,
                        "n_clean": 5000,
                    }
                    for cname in precheck_2b.ALL_CANDIDATE_NAMES:
                        n_rec, c_delta = cand_ov.get(cname, (200, 0.0002))
                        rec[f"cand__{cname}__n_recovered"] = int(n_rec)
                        rec[f"cand__{cname}__recovery_rate"] = float(n_rec) / 1000.0
                        rec[f"cand__{cname}__clean_delta_sum"] = float(c_delta) * 5000.0
                        rec[f"cand__{cname}__clean_lpips_delta"] = float(c_delta)
                    ho_recs.append(rec)
            real_2b_dec = precheck_2b.select_l_occ_decision(
                dev_recs,
                ho_recs,
                n_bootstrap=100,
                locked_manifest_identities=all_ids,
            )
            self.assertTrue(real_2b_dec["precheck_official"])
            self.assertIn("dev_clean_gate_pass", real_2b_dec["candidates_dev"]["soft_binary_smooth_5px"])
            self.assertNotIn("clean_eligible", real_2b_dec["candidates_dev"]["soft_binary_smooth_5px"])
            p_real_2b = td_p / "real_2b_precheck.json"
            p_real_2b.write_text(json.dumps(real_2b_dec, indent=2), encoding="utf-8")
            dec_2b_ov = load_precheck_decision(p_real_2b, target_mode_override="soft_binary_smooth_5px")
            self.assertEqual(dec_2b_ov["selected_target"], "soft_binary_smooth_5px")
            # #596: g1_reference_recovery_pct wajib mengikuti g1_ref_target hasil override (22.0 != pemenang auto 25.0)
            self.assertAlmostEqual(
                dec_2b_ov["g1_reference_recovery_pct"],
                real_2b_dec["candidates_dev"]["soft_binary_smooth_5px"]["dev_recovery_pct"],
                places=6,
            )
            self.assertNotAlmostEqual(
                dec_2b_ov["g1_reference_recovery_pct"],
                real_2b_dec["g1_reference_recovery_pct"],
                places=3,
            )
            dec_2b_nol = load_precheck_decision(p_real_2b, target_mode_override="no_l_occ")
            self.assertEqual(dec_2b_nol["g1_reference_target"], "soft_smooth_5px")
            self.assertAlmostEqual(
                dec_2b_nol["g1_reference_recovery_pct"],
                real_2b_dec["candidates_dev"]["soft_smooth_5px"]["dev_recovery_pct"],
                places=6,
            )
            with self.assertRaises(ValueError):
                load_precheck_decision(p_real_2b, target_mode_override="hard_double_gated_1px")

            # no_l_occ dengan g1_reference_target bukan soft_smooth_5px wajib ditolak
            p_bad_ref = _write_precheck_json(
                td_p / "bad_ref.json",
                l_occ_enabled=False,
                selected_target="no_l_occ",
                g1_reference_target="oracle_1px_soft_raw",
            )
            with self.assertRaises(ValueError):
                load_precheck_decision(p_bad_ref)

        if not REAL_TRAIN_MANIFEST.is_file():
            self.skipTest(f"Manifest Train asli tidak ditemukan: {REAL_TRAIN_MANIFEST}")

        all_rows, dev_rows, holdout_rows = load_and_split_train_manifest(REAL_TRAIN_MANIFEST)
        self.assertEqual(len(dev_rows), 3589)
        self.assertEqual(len(holdout_rows), 1108)
        self.assertEqual(len(all_rows), 4697)
        dev_clips = {str(r["clip_id"]) for r in dev_rows}
        holdout_clips = {str(r["clip_id"]) for r in holdout_rows}
        self.assertEqual(len(dev_clips), 1451)
        self.assertEqual(len(holdout_clips), 429)
        self.assertEqual(len(dev_clips & holdout_clips), 0)
        self.assertEqual({str(r["Series_Group_ID"]) for r in dev_rows}, LOCKED_DEV_SERIES_SET)
        self.assertEqual({str(r["Series_Group_ID"]) for r in holdout_rows}, LOCKED_HOLDOUT_SERIES_SET)

    def test_03_overfit_g1_strict_cohort_local_gap_574_flicker_and_uint8_roundtrip(self) -> None:
        import torch
        from model.IFNet_AnimeV2 import IFNetAnimeV2
        from scripts.rife_overfit_and_eval_harness import resolve_candidate_eval_factory
        from scripts.train_ifnet_anime_v2 import (
            _proxy_spatial_lpips_np,
            _verify_gradient_isolation,
            compute_mocc_training_loss,
            run_overfit_g1,
        )

        # Gradien nol wajib gagal isolasi
        m_zero = IFNetAnimeV2(arch_config={"mid_channels": 16, "fullres_channels": 8}, freeze_backbone=True)
        for n, p in m_zero.named_parameters():
            if n.startswith("refiner.") and p.requires_grad:
                p.grad = torch.zeros_like(p)
        self.assertFalse(_verify_gradient_isolation(m_zero, expect_backbone_frozen=True))

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            manifest_csv, patch_root = _make_synthetic_manifest_and_patches(
                td_p, n_dev_per_series=2, n_holdout_per_series=1, hw=(64, 64)
            )
            init_ckpt = _make_synthetic_backbone_ckpt(td_p / "synthetic_flownet.pt")
            arch_cfg = {"mid_channels": 16, "fullres_channels": 8}
            precheck_a = _write_precheck_json(
                td_p / "precheck_a.json", l_occ_enabled=True, selected_target="soft_smooth_5px", g1_reference_recovery_pct=1.0
            )
            precheck_b = _write_precheck_json(
                td_p / "precheck_b.json", l_occ_enabled=True, selected_target="soft_smooth_5px", g1_reference_recovery_pct=99.0
            )

            # #563/#579: count < 24 atau control_count == 0 wajib ditolak pada mode resmi
            with self.assertRaises(ValueError):
                run_overfit_g1(
                    train_manifest_csv=manifest_csv,
                    patch_root=patch_root,
                    precheck_decision_json=precheck_a,
                    out_dir=td_p / "out_bad_count",
                    data_root=td_p,
                    init_ckpt=init_ckpt,
                    arch_config=arch_cfg,
                    count=4,
                    control_count=2,
                    steps=1,
                    device="cpu",
                    use_amp=False,
                    lpips_spatial_fn=_proxy_spatial_lpips_np,
                    probe_hw=(64, 64),
                )
            with self.assertRaises(ValueError):
                run_overfit_g1(
                    train_manifest_csv=manifest_csv,
                    patch_root=patch_root,
                    precheck_decision_json=precheck_a,
                    out_dir=td_p / "out_bad_ctrl",
                    data_root=td_p,
                    init_ckpt=init_ckpt,
                    arch_config=arch_cfg,
                    count=24,
                    control_count=0,
                    steps=1,
                    device="cpu",
                    use_amp=False,
                    lpips_spatial_fn=_proxy_spatial_lpips_np,
                    probe_hw=(64, 64),
                )

            # #574: mengubah g1_reference_recovery_pct (1.0 vs 99.0) TIDAK boleh mengubah gap_closure_pct maupun pass_g1
            rep_a = run_overfit_g1(
                train_manifest_csv=manifest_csv,
                patch_root=patch_root,
                precheck_decision_json=precheck_a,
                out_dir=td_p / "out_g1_a",
                data_root=td_p,
                init_ckpt=init_ckpt,
                arch_config=arch_cfg,
                count=6,
                control_count=4,
                steps=2,
                batch_size=2,
                seed=42,
                device="cpu",
                use_amp=False,
                lpips_spatial_fn=_proxy_spatial_lpips_np,
                probe_hw=(64, 64),
                allow_small_g1_for_test=True,
            )
            rep_b = run_overfit_g1(
                train_manifest_csv=manifest_csv,
                patch_root=patch_root,
                precheck_decision_json=precheck_b,
                out_dir=td_p / "out_g1_b",
                data_root=td_p,
                init_ckpt=init_ckpt,
                arch_config=arch_cfg,
                count=6,
                control_count=4,
                steps=2,
                batch_size=2,
                seed=42,
                device="cpu",
                use_amp=False,
                lpips_spatial_fn=_proxy_spatial_lpips_np,
                probe_hw=(64, 64),
                allow_small_g1_for_test=True,
            )
            self.assertAlmostEqual(
                rep_a["train_eval"]["gap_closure_pct"], rep_b["train_eval"]["gap_closure_pct"], places=6
            )
            self.assertEqual(rep_a["pass_g1"], rep_b["pass_g1"])
            self.assertIn("delta_flicker", rep_a["control_eval"])
            self.assertIn("delta_saturation_frac", rep_a["control_eval"])

            # #574: gap lokal 0 (zero damaged) wajib gagal pass_g1=False
            rep_zero_gap = run_overfit_g1(
                train_manifest_csv=manifest_csv,
                patch_root=patch_root,
                precheck_decision_json=precheck_a,
                out_dir=td_p / "out_g1_zero_gap",
                data_root=td_p,
                init_ckpt=init_ckpt,
                arch_config=arch_cfg,
                count=6,
                control_count=4,
                steps=1,
                batch_size=2,
                seed=42,
                device="cpu",
                use_amp=False,
                lpips_spatial_fn=lambda p, g: np.zeros(p.shape[:2], dtype=np.float32),
                probe_hw=(64, 64),
                allow_small_g1_for_test=True,
            )
            self.assertFalse(rep_zero_gap["train_eval"]["local_gap_valid"])
            self.assertFalse(rep_zero_gap["pass_g1"])

            # Round-trip uint8 via 1C + 2A Rev 2 (dan penolakan float32)
            infer_fn = resolve_candidate_eval_factory(
                "model.IFNet_AnimeV2:build_eval_infer_fn",
                ckpt_path=Path(rep_a["checkpoint_path"]),
                device="cpu",
            )
            rng = np.random.default_rng(7)
            a_u8 = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
            c_u8 = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
            pred = infer_fn(a_u8, c_u8, 0.5)
            self.assertEqual(pred.dtype, np.uint8)
            with self.assertRaises(TypeError):
                infer_fn(a_u8.astype(np.float32) / 255.0, c_u8.astype(np.float32) / 255.0, 0.5)

            # lambda_dists > 0 tanpa dists_fn wajib fail-closed
            dummy_t = torch.zeros((1, 3, 16, 16), dtype=torch.float32)
            dummy_m = torch.full((1, 1, 16, 16), 0.5, dtype=torch.float32, requires_grad=True)
            with self.assertRaises(ValueError):
                compute_mocc_training_loss(
                    {
                        "merged": dummy_t + dummy_m * 0.0,
                        "merged_base": dummy_t,
                        "W0": dummy_t,
                        "W1": dummy_t,
                        "mask": dummy_m,
                        "mask_logit_base": torch.zeros((1, 1, 16, 16)),
                        "delta_logit": torch.zeros((1, 1, 16, 16)),
                    },
                    dummy_t,
                    l_occ_enabled=False,
                    target_name="no_l_occ",
                    lambda_dists=0.1,
                    dists_fn=None,
                )

    def test_04_train_g2_stage_b_frozen_baseline_resume_and_remediation_binding(self) -> None:
        from model.IFNet_AnimeV2 import normalize_arch_config
        from scripts.train_ifnet_anime_v2 import (
            build_recipe_fingerprint,
            evaluate_g2_decision,
            run_train_g2,
            sha256_file,
        )

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            manifest_csv, patch_root = _make_synthetic_manifest_and_patches(
                td_p, n_dev_per_series=1, n_holdout_per_series=1, hw=(64, 64)
            )
            man_sha = sha256_file(manifest_csv)
            init_ckpt = _make_synthetic_backbone_ckpt(td_p / "init_flownet.pt")
            base_sha = sha256_file(init_ckpt)
            precheck_on = _write_precheck_json(
                td_p / "precheck.json", l_occ_enabled=True, selected_target="soft_smooth_5px"
            )
            pre_sha = sha256_file(precheck_on)
            arch_cfg = normalize_arch_config({"mid_channels": 16, "fullres_channels": 8})
            stage_a_fp = build_recipe_fingerprint(
                base_ckpt_sha256=base_sha,
                precheck_sha256=pre_sha,
                selected_target="soft_smooth_5px",
                l_occ_enabled=True,
                arch_config=arch_cfg,
                lambda_occ=0.5,
                lambda_clean_anchor=0.25,
                lambda_dists=0.0,
                unfreeze_last_block=False,
            )

            from scripts.train_ifnet_anime_v2 import LOSS_FORMULATION_VERSION

            g1_ok = td_p / "g1_ok.json"
            g1_ok.write_text(
                json.dumps(
                    {
                        "schema_version": "ifnet_anime_v2_g1_report_v1",
                        "loss_formulation": LOSS_FORMULATION_VERSION,
                        "pass_g1": True,
                        "grad_isolation_ok": True,
                        "n_train_triplets": 24,
                        "n_control_triplets": 8,
                        "base_ckpt_sha256": base_sha,
                        "precheck_sha256": pre_sha,
                        "recipe_fingerprint_sha256": stage_a_fp,
                    }
                ),
                encoding="utf-8",
            )

            # 1) Tahap A + crash-safe resume tidak melatih ulang epoch selesai
            out_a = td_p / "out_g2_a"
            rep_a1 = run_train_g2(
                train_manifest_csv=manifest_csv,
                patch_root=patch_root,
                precheck_decision_json=precheck_on,
                g1_report_json=g1_ok,
                out_dir=out_a,
                data_root=td_p,
                init_ckpt=init_ckpt,
                arch_config=arch_cfg,
                epochs=1,
                batch_size=4,
                lr=1e-3,
                seed=42,
                save_every_steps=1,
                device="cpu",
                use_amp=False,
            )
            self.assertEqual(rep_a1["completed_epochs"], 1)
            rep_a2 = run_train_g2(
                train_manifest_csv=manifest_csv,
                patch_root=patch_root,
                precheck_decision_json=precheck_on,
                g1_report_json=g1_ok,
                out_dir=out_a,
                data_root=td_p,
                init_ckpt=init_ckpt,
                arch_config=arch_cfg,
                epochs=1,
                batch_size=4,
                lr=1e-3,
                seed=42,
                resume=True,
                save_every_steps=1,
                device="cpu",
                use_amp=False,
            )
            self.assertEqual(rep_a2["steps_executed_this_run"], 0)
            # #599: perubahan ema_decay atau patch_root (dengan manifest sama) saat --resume wajib ditolak ValueError
            with self.assertRaisesRegex(ValueError, "Fingerprint resume"):
                run_train_g2(
                    train_manifest_csv=manifest_csv,
                    patch_root=patch_root,
                    precheck_decision_json=precheck_on,
                    g1_report_json=g1_ok,
                    out_dir=out_a,
                    data_root=td_p,
                    init_ckpt=init_ckpt,
                    arch_config=arch_cfg,
                    epochs=1,
                    batch_size=4,
                    lr=1e-3,
                    ema_decay=0.9,
                    seed=42,
                    resume=True,
                    save_every_steps=1,
                    device="cpu",
                    use_amp=False,
                )
            alt_patch_root = td_p / "alt_patches"
            alt_patch_root.mkdir(parents=True, exist_ok=True)
            with self.assertRaisesRegex(ValueError, "Fingerprint resume"):
                run_train_g2(
                    train_manifest_csv=manifest_csv,
                    patch_root=alt_patch_root,
                    precheck_decision_json=precheck_on,
                    g1_report_json=g1_ok,
                    out_dir=out_a,
                    data_root=td_p,
                    init_ckpt=init_ckpt,
                    arch_config=arch_cfg,
                    epochs=1,
                    batch_size=4,
                    lr=1e-3,
                    seed=42,
                    resume=True,
                    save_every_steps=1,
                    device="cpu",
                    use_amp=False,
                )

            # 2) Tahap B (--unfreeze-last-block) tanpa --stage-a-g2-decision wajib ditolak (#561)
            with self.assertRaises(ValueError):
                run_train_g2(
                    train_manifest_csv=manifest_csv,
                    patch_root=patch_root,
                    precheck_decision_json=precheck_on,
                    g1_report_json=g1_ok,
                    out_dir=td_p / "out_g2_b_fail",
                    data_root=td_p,
                    init_ckpt=init_ckpt,
                    arch_config=arch_cfg,
                    unfreeze_last_block=True,
                    epochs=1,
                    max_steps=1,
                    device="cpu",
                    use_amp=False,
                )

            # Tahap B dengan --stage-a-g2-decision lulus -> eksekusi NYATA jalur frozen_baseline_model (2C-1)
            s0_a = _make_official_seed_result(
                seed_index=0, seed_val=42, ckpt_sha="a" * 64, base_sha=base_sha, precheck_sha=pre_sha,
                arch_config=arch_cfg, train_manifest_sha=man_sha, unfreeze_last_block=False,
            )
            s1_a = _make_official_seed_result(
                seed_index=1, seed_val=43, ckpt_sha="c" * 64, base_sha=base_sha, precheck_sha=pre_sha,
                arch_config=arch_cfg, train_manifest_sha=man_sha, unfreeze_last_block=False,
            )
            st_a_dec = evaluate_g2_decision(
                [s0_a, s1_a],
                source_mode="full1080p",
                baseline_ckpt_sha256=base_sha,
                actual_train_manifest_sha256=man_sha,
            )
            st_a_p = td_p / "stage_a_g2_pass.json"
            st_a_p.write_text(json.dumps(st_a_dec, indent=2), encoding="utf-8")

            # #586/#590/#591/M1: matriks mutasi lintas 3 konsumen G2 (verify_g2_decision_for_train_full, verify_stage_a_g2_for_stage_b, verify_prior_g2_for_remediation)
            from scripts.train_ifnet_anime_v2 import (
                LOCKED_HOLDOUT_SERIES,
                MULTI_T_BUCKETS,
                summarize_multi_t_matrix,
                verify_g2_decision_for_train_full,
                verify_prior_g2_for_remediation,
                verify_stage_a_g2_for_stage_b,
            )

            for label, mutator in (
                ("patch576", lambda d: d.update({"source_mode": "patch576"})),
                ("used_test_hooks", lambda d: d.update({"used_test_hooks": True})),
                ("hook_provenance", lambda d: d.update({"score_provenance": "injected_test_hook"})),
                ("low_bootstrap", lambda d: d["seeds"][0].update({"n_valid_bootstrap_replicates": 500})),
                ("incomplete_mt", lambda d: d["seeds"][0]["multi_t_by_series_bucket"]["matrix"]["VIVY"]["3x"].update({"n_samples": 0})),
                ("bad_base_sha", lambda d: d.update({"baseline_ckpt_sha256": "f" * 64})),
                ("bad_manifest_sha", lambda d: d.update({"train_manifest_sha256": "e" * 64})),
                ("seed0_base_mismatch", lambda d: d["seeds"][0]["ckpt_meta"].update({"base_ckpt_sha256": "f" * 64})),
                ("seed1_manifest_mismatch", lambda d: d["seeds"][1]["ckpt_meta"].update({"train_manifest_sha256": "e" * 64})),
                ("seed1_unfreeze_true", lambda d: d["seeds"][1]["ckpt_meta"].update({"unfreeze_last_block": True})),
                ("seed0_lr_mismatch", lambda d: d["seeds"][0]["ckpt_meta"].update({"lr": 1e-2})),
            ):
                bad_d = json.loads(json.dumps(st_a_dec))
                mutator(bad_d)
                bad_p = td_p / f"stage_a_bad_{label}.json"
                bad_p.write_text(json.dumps(bad_d, indent=2), encoding="utf-8")
                with self.assertRaises(ValueError, msg=f"Harus menolak stage-a G2 cacat: {label}"):
                    verify_stage_a_g2_for_stage_b(
                        bad_p,
                        expected_base_sha=base_sha,
                        expected_precheck_sha=pre_sha,
                        expected_target="soft_smooth_5px",
                        expected_arch_config=arch_cfg,
                        expected_train_manifest_sha=man_sha,
                    )
                with self.assertRaises(ValueError, msg=f"Harus menolak train-full G2 cacat: {label}"):
                    verify_g2_decision_for_train_full(bad_p)

            # #590 (Veren #2): pemenang Tahap B yang sah (unfreeze_last_block=True di recipe & kedua seed)
            # WAJIB DITERIMA oleh verify_g2_decision_for_train_full, tetapi DITOLAK oleh verify_stage_a_g2_for_stage_b
            s0_b_win = _make_official_seed_result(
                seed_index=0, seed_val=42, ckpt_sha="d" * 64, base_sha=base_sha, precheck_sha=pre_sha,
                arch_config=arch_cfg, train_manifest_sha=man_sha, unfreeze_last_block=True,
            )
            s1_b_win = _make_official_seed_result(
                seed_index=1, seed_val=43, ckpt_sha="e" * 64, base_sha=base_sha, precheck_sha=pre_sha,
                arch_config=arch_cfg, train_manifest_sha=man_sha, unfreeze_last_block=True,
            )
            st_b_dec = evaluate_g2_decision(
                [s0_b_win, s1_b_win],
                source_mode="full1080p",
                baseline_ckpt_sha256=base_sha,
                actual_train_manifest_sha256=man_sha,
            )
            st_b_p = td_p / "stage_b_g2_pass.json"
            st_b_p.write_text(json.dumps(st_b_dec, indent=2), encoding="utf-8")
            self.assertTrue(verify_g2_decision_for_train_full(st_b_p)["pass_g2"])
            with self.assertRaises(ValueError):
                verify_stage_a_g2_for_stage_b(
                    st_b_p,
                    expected_base_sha=base_sha,
                    expected_precheck_sha=pre_sha,
                    expected_target="soft_smooth_5px",
                    expected_arch_config=arch_cfg,
                    expected_train_manifest_sha=man_sha,
                )

            # #591: prior ronde 0 (1 seed lulus + 1 seed regresi) WAJIB DITERIMA; 2 seed lulus semua / patch576 / hook DITOLAK
            mt_reg_r0 = summarize_multi_t_matrix(
                {
                    ser: {bkt: ([0.005] if (ser == "FATE_GROUP" and bkt == "4x_non_midpoint") else [0.0]) for bkt in MULTI_T_BUCKETS}
                    for ser in LOCKED_HOLDOUT_SERIES
                }
            )
            s0_r0_ok = _make_official_seed_result(
                seed_index=0, seed_val=42, ckpt_sha="a" * 64, base_sha=base_sha, precheck_sha=pre_sha,
                arch_config=arch_cfg, train_manifest_sha=man_sha, epochs=1, batch_size=4, lr=5e-4, ema_decay=0.995,
            )
            s1_r0_reg = _make_official_seed_result(
                seed_index=1, seed_val=43, ckpt_sha="c" * 64, base_sha=base_sha, precheck_sha=pre_sha,
                arch_config=arch_cfg, train_manifest_sha=man_sha, mt_matrix=mt_reg_r0,
                epochs=1, batch_size=4, lr=5e-4, ema_decay=0.995,
            )
            valid_r0_dec = evaluate_g2_decision(
                [s0_r0_ok, s1_r0_reg],
                source_mode="full1080p",
                remediation_round=0,
                baseline_ckpt_sha256=base_sha,
                actual_train_manifest_sha256=man_sha,
            )
            self.assertEqual(valid_r0_dec["decision"], "REMEDIATE_MULTI_T_ONCE")
            valid_r0_p = td_p / "valid_r0_1pass_1reg.json"
            valid_r0_p.write_text(json.dumps(valid_r0_dec, indent=2), encoding="utf-8")
            self.assertEqual(verify_prior_g2_for_remediation(valid_r0_p)["decision"], "REMEDIATE_MULTI_T_ONCE")

            # Kedua seed lulus semua dengan decision dipalsukan menjadi REMEDIATE_MULTI_T_ONCE -> DITOLAK
            forged_all_pass = json.loads(json.dumps(st_a_dec))
            forged_all_pass["decision"] = "REMEDIATE_MULTI_T_ONCE"
            forged_all_pass["pass_g2"] = False
            forged_all_pass_p = td_p / "forged_r0_all_pass.json"
            forged_all_pass_p.write_text(json.dumps(forged_all_pass, indent=2), encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_prior_g2_for_remediation(forged_all_pass_p)

            # Prior ronde 0 bertanda patch576 / hook / seed mismatch / t05_fail / incomplete_mt / low_bootstrap (#600) -> DITOLAK
            for bad_r0_lbl, bad_r0_mut in (
                ("patch576", lambda d: d.update({"source_mode": "patch576"})),
                ("hook", lambda d: d.update({"used_test_hooks": True, "score_provenance": "injected_test_hook"})),
                ("seed0_base", lambda d: d["seeds"][0]["ckpt_meta"].update({"base_ckpt_sha256": "9" * 64})),
                ("t05_fail", lambda d: d["seeds"][0].update({"t05_passed": False})),
                ("incomplete_mt", lambda d: d["seeds"][0]["multi_t_by_series_bucket"]["matrix"]["VIVY"]["3x"].update({"n_samples": 0})),
                ("low_bootstrap", lambda d: d["seeds"][0].update({"n_valid_bootstrap_replicates": 500})),
            ):
                bd = json.loads(json.dumps(valid_r0_dec))
                bad_r0_mut(bd)
                bp = td_p / f"bad_r0_{bad_r0_lbl}.json"
                bp.write_text(json.dumps(bd, indent=2), encoding="utf-8")
                with self.assertRaises(ValueError, msg=f"Harus menolak prior r0 cacat: {bad_r0_lbl}"):
                    verify_prior_g2_for_remediation(bp)

            rep_b = run_train_g2(
                train_manifest_csv=manifest_csv,
                patch_root=patch_root,
                precheck_decision_json=precheck_on,
                g1_report_json=g1_ok,
                stage_a_g2_decision_json=st_a_p,
                out_dir=td_p / "out_g2_b_ok",
                data_root=td_p,
                init_ckpt=init_ckpt,
                baseline_ckpt=init_ckpt,
                arch_config=arch_cfg,
                unfreeze_last_block=True,
                epochs=1,
                max_steps=1,
                batch_size=2,
                device="cpu",
                use_amp=False,
            )
            self.assertEqual(rep_b["global_step"], 1)

            # 3) remediation_round=True (bool) ditolak (#577); multi-t t=0.5 saja ditolak (#565)
            with self.assertRaises(ValueError):
                run_train_g2(
                    train_manifest_csv=manifest_csv,
                    patch_root=patch_root,
                    precheck_decision_json=precheck_on,
                    g1_report_json=g1_ok,
                    out_dir=td_p / "out_bool_rr",
                    data_root=td_p,
                    init_ckpt=init_ckpt,
                    arch_config=arch_cfg,
                    remediation_round=True,  # type: ignore[arg-type]
                    epochs=1,
                    device="cpu",
                    use_amp=False,
                )

            mt_dir = td_p / "mt_frames"
            _write_png_rgb(mt_dir / "a.png", np.full((64, 64, 3), 100, dtype=np.uint8))
            _write_png_rgb(mt_dir / "b.png", np.full((64, 64, 3), 120, dtype=np.uint8))
            _write_png_rgb(mt_dir / "c.png", np.full((64, 64, 3), 140, dtype=np.uint8))
            mt_only_05 = td_p / "mt_only_05.csv"
            mt_only_05.write_text(
                "split,triplet_id,clip_id,Series_Group_ID,rel_A,rel_B,rel_C,t_pts\n"
                "train,MT0,CMT0,AKUDAMA_DRIVE,a.png,b.png,c.png,0.5\n",
                encoding="utf-8",
            )
            prior_r0 = valid_r0_p
            with self.assertRaises(ValueError):
                run_train_g2(
                    train_manifest_csv=manifest_csv,
                    patch_root=patch_root,
                    precheck_decision_json=precheck_on,
                    g1_report_json=g1_ok,
                    out_dir=td_p / "out_r1_bad_mt05",
                    data_root=td_p,
                    init_ckpt=init_ckpt,
                    arch_config=arch_cfg,
                    epochs=1,
                    lr=5e-4,
                    batch_size=4,
                    ema_decay=0.995,
                    remediation_round=1,
                    prior_g2_decision_json=prior_r0,
                    multi_t_dev_manifest_csv=mt_only_05,
                    multi_t_frame_root=mt_dir,
                    device="cpu",
                    use_amp=False,
                )

    def test_05_eval_g2_baseline_merged_base_bucket_1c_incomplete_3x3_and_schedule(self) -> None:
        import torch
        from model.IFNet_AnimeV2 import IFNetAnimeV2, normalize_arch_config, save_anime_v2_checkpoint
        from scripts.train_ifnet_anime_v2 import (
            LOCKED_HOLDOUT_SERIES,
            MULTI_T_BUCKETS,
            _classify_multi_t_bucket,
            _decode_holdout_patch576,
            _proxy_spatial_lpips_np,
            clip_clustered_ratio_bootstrap_strict,
            evaluate_g2_decision,
            run_eval_g2,
            summarize_multi_t_matrix,
        )

        # 1) 2C-1 (koreksi Claude1): bobot refiner non-nol pada model baseline TIDAK boleh mengubah `merged_base`
        arch_cfg = normalize_arch_config({"mid_channels": 16, "fullres_channels": 8})
        m_clean = IFNetAnimeV2(arch_config=arch_cfg, freeze_backbone=True, bypass_head=False).eval()
        m_dirty = IFNetAnimeV2(arch_config=arch_cfg, freeze_backbone=True, bypass_head=False).eval()
        m_dirty.load_state_dict(m_clean.state_dict(), strict=True)
        with torch.no_grad():
            for n, p in m_dirty.named_parameters():
                if n.startswith("refiner."):
                    p.fill_(2.5)
        inp = torch.rand((1, 6, 64, 64), dtype=torch.float32)
        with torch.inference_mode():
            out_clean = m_clean(inp, timestep=0.5, orig_hw=(64, 64), return_aux=True)
            out_dirty = m_dirty(inp, timestep=0.5, orig_hw=(64, 64), return_aux=True)
        self.assertLessEqual(float((out_clean["merged_base"] - out_dirty["merged_base"]).abs().max().item()), 1e-6)

        # 2) 2C-2 (#562/#568/#576): _classify_multi_t_bucket wajib baca multi_t_bucket dan tolak hilang/asing
        self.assertEqual(_classify_multi_t_bucket({"multi_t_bucket": "3x", "t_pts": 0.503}), "3x")
        self.assertEqual(_classify_multi_t_bucket({"multi_t_bucket": "4x_midpoint", "t_pts": 0.5}), "4x_midpoint")
        with self.assertRaises(ValueError):
            _classify_multi_t_bucket({"t_pts": 0.333})
        with self.assertRaises(ValueError):
            _classify_multi_t_bucket({"multi_t_bucket": "unknown_bucket", "t_pts": 0.5})

        # 3) Bootstrap ketat (--bootstrap-b 0 & klaster 0 rusak)
        b0 = clip_clustered_ratio_bootstrap_strict(
            [{"clip_id": "c1", "n_recovered": 10, "n_damaged": 20}], num_key="n_recovered", den_key="n_damaged", n_bootstrap=0
        )
        self.assertFalse(b0["bootstrap_valid"])

        # 4) 2C-2 (#564): sel multi-t kosong -> G2_INCOMPLETE_MULTI_T (BUKAN REMEDIATE_MULTI_T_ONCE!)
        mt_empty = summarize_multi_t_matrix(
            {
                ser: {bkt: ([] if (ser == "VIVY" and bkt == "3x") else [0.0]) for bkt in MULTI_T_BUCKETS}
                for ser in LOCKED_HOLDOUT_SERIES
            }
        )
        s0 = _make_official_seed_result(
            seed_index=0, seed_val=42, ckpt_sha="a" * 64, base_sha="b" * 64, precheck_sha="p" * 64, arch_config=arch_cfg
        )
        s1_empty = _make_official_seed_result(
            seed_index=1, seed_val=43, ckpt_sha="c" * 64, base_sha="b" * 64, precheck_sha="p" * 64,
            arch_config=arch_cfg, mt_matrix=mt_empty,
        )
        d_inc = evaluate_g2_decision(
            [s0, s1_empty],
            source_mode="full1080p",
            remediation_round=0,
            baseline_ckpt_sha256="b" * 64,
            actual_train_manifest_sha256="m" * 64,
        )
        self.assertFalse(d_inc["decision_eligible"])
        self.assertEqual(d_inc["decision"], "G2_INCOMPLETE_MULTI_T")

        # Regresi nyata pada matriks 3x3 lengkap -> REMEDIATE_MULTI_T_ONCE
        mt_reg = summarize_multi_t_matrix(
            {
                ser: {bkt: ([0.005] if (ser == "FATE_GROUP" and bkt == "4x_non_midpoint") else [0.0]) for bkt in MULTI_T_BUCKETS}
                for ser in LOCKED_HOLDOUT_SERIES
            }
        )
        s1_reg = _make_official_seed_result(
            seed_index=1, seed_val=43, ckpt_sha="c" * 64, base_sha="b" * 64, precheck_sha="p" * 64,
            arch_config=arch_cfg, mt_matrix=mt_reg,
        )
        d_rem = evaluate_g2_decision(
            [s0, s1_reg],
            source_mode="full1080p",
            remediation_round=0,
            baseline_ckpt_sha256="b" * 64,
            actual_train_manifest_sha256="m" * 64,
        )
        self.assertTrue(d_rem["decision_eligible"])
        self.assertEqual(d_rem["decision"], "REMEDIATE_MULTI_T_ONCE")

        # global_step berbeda antar-seed G2 -> non-resmi (#580)
        s1_diff_step = _make_official_seed_result(
            seed_index=1, seed_val=43, ckpt_sha="c" * 64, base_sha="b" * 64, precheck_sha="p" * 64,
            arch_config=arch_cfg, global_step=999,
        )
        d_diff_step = evaluate_g2_decision(
            [s0, s1_diff_step],
            source_mode="full1080p",
            baseline_ckpt_sha256="b" * 64,
            actual_train_manifest_sha256="m" * 64,
        )
        self.assertFalse(d_diff_step["decision_eligible"])

        # #587: baseline_ckpt_sha256 kosong TIDAK boleh fail-open
        s1_ok = _make_official_seed_result(
            seed_index=1, seed_val=43, ckpt_sha="c" * 64, base_sha="b" * 64, precheck_sha="p" * 64, arch_config=arch_cfg
        )
        d_no_base = evaluate_g2_decision(
            [s0, s1_ok],
            source_mode="full1080p",
            baseline_ckpt_sha256="",
            actual_train_manifest_sha256="m" * 64,
        )
        self.assertFalse(d_no_base["decision_eligible"])
        self.assertIn("missing_baseline_ckpt_sha256_verification", d_no_base["ineligible_reasons"])

        # #587: remediation_round=1 dengan prior_g2_decision_sha256 / multi_t_manifest_sha256 kosong atau tanpa prior_g2_decision_json wajib non-resmi
        s0_r1_empty = _make_official_seed_result(
            seed_index=0, seed_val=42, ckpt_sha="a" * 64, base_sha="b" * 64, precheck_sha="p" * 64,
            arch_config=arch_cfg, remediation_round=1, multi_t_manifest_sha="", prior_g2_decision_sha="",
        )
        s1_r1_empty = _make_official_seed_result(
            seed_index=1, seed_val=43, ckpt_sha="c" * 64, base_sha="b" * 64, precheck_sha="p" * 64,
            arch_config=arch_cfg, remediation_round=1, multi_t_manifest_sha="", prior_g2_decision_sha="",
        )
        d_r1_empty = evaluate_g2_decision(
            [s0_r1_empty, s1_r1_empty],
            source_mode="full1080p",
            remediation_round=1,
            baseline_ckpt_sha256="b" * 64,
            actual_train_manifest_sha256="m" * 64,
        )
        self.assertFalse(d_r1_empty["decision_eligible"])
        self.assertIn("seed0_r1_empty_multi_t_manifest_sha256", d_r1_empty["ineligible_reasons"])
        self.assertIn("seed0_r1_empty_prior_g2_decision_sha256", d_r1_empty["ineligible_reasons"])
        self.assertIn("r1_missing_prior_g2_decision_json", d_r1_empty["ineligible_reasons"])

        # #588: manifest A vs manifest B dengan (triplet_id, clip_id, Series_Group_ID) identik tetapi frame index beda -> ditolak!
        with tempfile.TemporaryDirectory() as td_m:
            td_mp = Path(td_m)
            from scripts.train_ifnet_anime_v2 import sha256_file

            man_a = td_mp / "manifest_a.csv"
            man_b = td_mp / "manifest_b.csv"
            man_a.write_text(
                "split,triplet_id,clip_id,Series_Group_ID,rel_A,rel_B,rel_C,idx_A,idx_B,idx_C\n"
                "train,T1,C1,VIVY,a.png,b.png,c.png,10,11,12\n",
                encoding="utf-8",
            )
            man_b.write_text(
                "split,triplet_id,clip_id,Series_Group_ID,rel_A,rel_B,rel_C,idx_A,idx_B,idx_C\n"
                "train,T1,C1,VIVY,a.png,b.png,c.png,20,21,22\n",
                encoding="utf-8",
            )
            sha_a = sha256_file(man_a)
            sha_b = sha256_file(man_b)
            self.assertNotEqual(sha_a, sha_b)
            s0_ma = _make_official_seed_result(
                seed_index=0, seed_val=42, ckpt_sha="a" * 64, base_sha="b" * 64, precheck_sha="p" * 64,
                arch_config=arch_cfg, train_manifest_sha=sha_a,
            )
            s1_ma = _make_official_seed_result(
                seed_index=1, seed_val=43, ckpt_sha="c" * 64, base_sha="b" * 64, precheck_sha="p" * 64,
                arch_config=arch_cfg, train_manifest_sha=sha_a,
            )
            d_mismatch_man = evaluate_g2_decision(
                [s0_ma, s1_ma],
                source_mode="full1080p",
                baseline_ckpt_sha256="b" * 64,
                actual_train_manifest_sha256=sha_b,
            )
            self.assertFalse(d_mismatch_man["decision_eligible"])
            self.assertIn("seed0_train_manifest_sha_mismatch_with_eval", d_mismatch_man["ineligible_reasons"])

            # #597: _verify_holdout_identity_against_locked_manifest mencocokkan SHA berkas manifest terkunci
            from scripts.train_ifnet_anime_v2 import DEFAULT_TRAIN_MANIFEST_REL, _verify_holdout_identity_against_locked_manifest

            locked_p = td_mp / DEFAULT_TRAIN_MANIFEST_REL
            locked_p.parent.mkdir(parents=True, exist_ok=True)
            locked_p.write_text(man_a.read_text(encoding="utf-8"), encoding="utf-8")
            man_a_copy = td_mp / "manifest_a_copy.csv"
            man_a_copy.write_text(man_a.read_text(encoding="utf-8"), encoding="utf-8")
            self.assertTrue(_verify_holdout_identity_against_locked_manifest(man_a_copy, td_mp))
            self.assertFalse(_verify_holdout_identity_against_locked_manifest(man_b, td_mp))
            # Walau checkpoint dan eval sama-sama memakai man_b (idx_A/B/C digeser), decision_eligible tetap False
            s0_mb = _make_official_seed_result(
                seed_index=0, seed_val=42, ckpt_sha="a" * 64, base_sha="b" * 64, precheck_sha="p" * 64,
                arch_config=arch_cfg, train_manifest_sha=sha_b,
            )
            s1_mb = _make_official_seed_result(
                seed_index=1, seed_val=43, ckpt_sha="c" * 64, base_sha="b" * 64, precheck_sha="p" * 64,
                arch_config=arch_cfg, train_manifest_sha=sha_b,
            )
            d_shifted_both = evaluate_g2_decision(
                [s0_mb, s1_mb],
                source_mode="full1080p",
                baseline_ckpt_sha256="b" * 64,
                actual_train_manifest_sha256=sha_b,
                manifest_identity_verified=_verify_holdout_identity_against_locked_manifest(man_b, td_mp),
            )
            self.assertFalse(d_shifted_both["decision_eligible"])
            self.assertIn("holdout_manifest_identity_unverified", d_shifted_both["ineligible_reasons"])

        # #598: nilai NaN/Inf pada sel multi-t wajib delta_lpips=None, complete_3x3=False -> G2_INCOMPLETE_MULTI_T (bukan REMEDIATE)
        for bad_num in (float("nan"), float("inf")):
            mt_nan = summarize_multi_t_matrix(
                {
                    ser: {
                        bkt: ([0.0, bad_num, 0.0] if (ser == "VIVY" and bkt == "3x") else [0.0, 0.0])
                        for bkt in MULTI_T_BUCKETS
                    }
                    for ser in LOCKED_HOLDOUT_SERIES
                }
            )
            self.assertFalse(mt_nan["complete_3x3"])
            self.assertIsNone(mt_nan["matrix"]["VIVY"]["3x"]["delta_lpips"])
            self.assertFalse(mt_nan["matrix"]["VIVY"]["3x"]["passed"])
            self.assertEqual(mt_nan["matrix"]["VIVY"]["3x"]["n_non_finite"], 1)
            s1_nan = _make_official_seed_result(
                seed_index=1, seed_val=43, ckpt_sha="c" * 64, base_sha="b" * 64, precheck_sha="p" * 64,
                arch_config=arch_cfg, mt_matrix=mt_nan,
            )
            d_nan = evaluate_g2_decision(
                [s0, s1_nan],
                source_mode="full1080p",
                remediation_round=0,
                baseline_ckpt_sha256="b" * 64,
                actual_train_manifest_sha256="m" * 64,
            )
            self.assertFalse(d_nan["decision_eligible"])
            self.assertEqual(d_nan["decision"], "G2_INCOMPLETE_MULTI_T")

        # 5) 2C-1: eksekusi NYATA run_eval_g2(..., baseline_ckpt=...) di CPU tanpa crash tuple/list
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            manifest_csv, patch_root = _make_synthetic_manifest_and_patches(
                td_p, n_dev_per_series=1, n_holdout_per_series=1, hw=(64, 64)
            )
            bl_ckpt = _make_synthetic_backbone_ckpt(td_p / "bl_flownet.pt")
            ckpt0 = td_p / "s0.pt"
            save_anime_v2_checkpoint(
                IFNetAnimeV2(arch_config=arch_cfg),
                ckpt0,
                base_ckpt_sha256="b" * 64,
                stage="train_g2_r0",
                extra_meta={
                    "seed": 42,
                    "split": "dev_7_series",
                    "remediation_round": 0,
                    "train_manifest_sha256": "1" * 64,
                },
            )
            rep_ev = run_eval_g2(
                train_manifest_csv=manifest_csv,
                seed_ckpts=[ckpt0],
                out_dir=td_p / "out_ev_bl",
                data_root=td_p,
                baseline_ckpt=bl_ckpt,
                source_mode="full1080p",
                allow_non_1080p_for_test=True,
                device="cpu",
                n_bootstrap=100,
                decode_fn=lambda _dr, r: _decode_holdout_patch576(patch_root, r),
                lpips_spatial_fn=_proxy_spatial_lpips_np,
                multi_t_eval_fn=lambda _m, _r: _make_full_multi_t_pass_matrix(),
            )
            self.assertEqual(rep_ev["seeds"][0]["n_triplets"], 3)
            self.assertFalse(rep_ev["decision_eligible"])  # used_test_hooks + non-1080p memaksa non-resmi
            self.assertTrue(rep_ev["used_test_hooks"])
            self.assertEqual(rep_ev["score_provenance"], "injected_test_hook")
            # #592: uji end-to-end penerusan actual_train_manifest_sha256 dari run_eval_g2
            from scripts.train_ifnet_anime_v2 import sha256_file as _sha256_f

            self.assertEqual(rep_ev["train_manifest_sha256"], _sha256_f(manifest_csv))
            self.assertIn("seed0_train_manifest_sha_mismatch_with_eval", rep_ev["ineligible_reasons"])

            # #585/#589: cache progress yang ditulis dengan test hook TIDAK boleh diwariskan ke --resume resmi
            from scripts.train_ifnet_anime_v2 import _load_g2_resume_records

            meta_p = td_p / "out_ev_bl" / "g2_eval_s0_progress.meta.json"
            jsonl_p = td_p / "out_ev_bl" / "g2_eval_s0_progress.jsonl"
            meta_obj = json.loads(meta_p.read_text(encoding="utf-8"))
            self.assertEqual(meta_obj["score_provenance"], "injected_test_hook")
            self.assertTrue(meta_obj["used_test_hooks"])
            run_fp = str(meta_obj["run_fingerprint_sha256"])
            raw_jsonl_lines = [ln for ln in jsonl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            allowed_tids = frozenset(str(json.loads(ln)["triplet_id"]) for ln in raw_jsonl_lines)
            # Urutan argumen BENAR: (meta_path, jsonl_path, expected_fp, allowed_tids, ...) + assertRaisesRegex
            with self.assertRaisesRegex(ValueError, "score_provenance"):
                _load_g2_resume_records(
                    meta_p,
                    jsonl_p,
                    run_fp,
                    allowed_tids,
                    expected_score_provenance="official_runtime",
                )
            # Bahkan jika meta dipalsukan penuh menjadi official_runtime, baris JSONL bertanda injected_test_hook tetap ditolak
            fake_meta_p = td_p / "out_ev_bl" / "fake_official.meta.json"
            fake_meta = dict(meta_obj)
            fake_meta["score_provenance"] = "official_runtime"
            fake_meta["used_test_hooks"] = False
            fake_meta["hook_flags"] = {"decode_hook": False, "lpips_hook": False, "multi_t_hook": False}
            fake_meta_p.write_text(json.dumps(fake_meta, indent=2), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "score_provenance"):
                _load_g2_resume_records(
                    fake_meta_p,
                    jsonl_p,
                    run_fp,
                    allowed_tids,
                    expected_score_provenance="official_runtime",
                )
            # Konflik hook_flags (used_test_hooks=False tetapi lpips_hook=True) wajib ditolak
            bad_hf_meta_p = td_p / "out_ev_bl" / "bad_hf.meta.json"
            bad_hf_meta = dict(fake_meta)
            bad_hf_meta["hook_flags"] = {"decode_hook": False, "lpips_hook": True, "multi_t_hook": False}
            bad_hf_meta_p.write_text(json.dumps(bad_hf_meta, indent=2), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hook_flags"):
                _load_g2_resume_records(
                    bad_hf_meta_p,
                    jsonl_p,
                    run_fp,
                    allowed_tids,
                    expected_score_provenance="official_runtime",
                )
            # Kontrol positif (#589): cache official_runtime yang valid HARUS berhasil dimuat utuh
            off_jsonl_p = td_p / "out_ev_bl" / "official_valid.jsonl"
            off_lines = []
            for ln in raw_jsonl_lines:
                obj = json.loads(ln)
                obj["score_provenance"] = "official_runtime"
                obj["used_test_hooks"] = False
                obj["hook_flags"] = {"decode_hook": False, "lpips_hook": False, "multi_t_hook": False}
                off_lines.append(json.dumps(obj))
            off_jsonl_p.write_text("\n".join(off_lines) + "\n", encoding="utf-8")
            loaded_off = _load_g2_resume_records(
                fake_meta_p,
                off_jsonl_p,
                run_fp,
                allowed_tids,
                expected_score_provenance="official_runtime",
            )
            self.assertEqual(len(loaded_off), 3)

    def test_06_train_full_schedule_binding_no_global_step_match_and_g3_command(self) -> None:
        from model.IFNet_AnimeV2 import normalize_arch_config
        from scripts.train_ifnet_anime_v2 import (
            DEFAULT_PRETRAINED_REL,
            evaluate_g2_decision,
            run_train_full,
            sha256_file,
            validate_output_dir,
            verify_g2_decision_for_train_full,
        )

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            manifest_csv, patch_root = _make_synthetic_manifest_and_patches(
                td_p, n_dev_per_series=1, n_holdout_per_series=1, hw=(64, 64)
            )
            man_sha = sha256_file(manifest_csv)
            init_ckpt_08g = _make_synthetic_backbone_ckpt(td_p / "best_08g_init.pt")
            base_sha = sha256_file(init_ckpt_08g)
            precheck_on = _write_precheck_json(
                td_p / "precheck.json", l_occ_enabled=True, selected_target="soft_smooth_5px"
            )
            pre_sha = sha256_file(precheck_on)
            arch_cfg = normalize_arch_config({"mid_channels": 16, "fullres_channels": 8})

            for bad_sub, droot in (
                (REPO_ROOT / "06_CHECKPOINTS" / "pretrained", REPO_ROOT),
                (REPO_ROOT / "06_CHECKPOINTS" / "m1_diag_anatomy_80", REPO_ROOT),
                (td_p / "Val", td_p),
                (td_p / "Test", td_p),
            ):
                with self.assertRaises(ValueError):
                    validate_output_dir(bad_sub, data_root=droot)

            # String "false" wajib ditolak
            g2_str_false = td_p / "g2_str_false.json"
            g2_str_false.write_text(
                json.dumps(
                    {
                        "schema_version": "ifnet_anime_v2_g2_decision_v1",
                        "source_mode": "patch576",
                        "decision_eligible": "false",
                        "pass_g2": "false",
                        "decision": "PROCEED_TRAIN_FULL_AND_G3",
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                verify_g2_decision_for_train_full(g2_str_false)

            mt_dir = td_p / "mt_full"
            _write_png_rgb(mt_dir / "a.png", np.full((64, 64, 3), 80, dtype=np.uint8))
            _write_png_rgb(mt_dir / "b.png", np.full((64, 64, 3), 100, dtype=np.uint8))
            _write_png_rgb(mt_dir / "c.png", np.full((64, 64, 3), 120, dtype=np.uint8))
            mt_csv = td_p / "mt_full.csv"
            mt_csv.write_text(
                "split,triplet_id,clip_id,Series_Group_ID,rel_A,rel_B,rel_C,t_pts\n"
                "train,MTF1,CMTF1,AKUDAMA_DRIVE,a.png,b.png,c.png,0.333\n",
                encoding="utf-8",
            )
            mt_sha = sha256_file(mt_csv)

            # Prior G2 round-0 decision resmi (REMEDIATE_MULTI_T_ONCE, 1 seed lulus + 1 seed regresi) untuk mengikat round-1 (#587/#591)
            from scripts.train_ifnet_anime_v2 import LOCKED_HOLDOUT_SERIES, MULTI_T_BUCKETS, summarize_multi_t_matrix

            mt_reg_full = summarize_multi_t_matrix(
                {
                    ser: {bkt: ([0.005] if (ser == "FATE_GROUP" and bkt == "4x_non_midpoint") else [0.0]) for bkt in MULTI_T_BUCKETS}
                    for ser in LOCKED_HOLDOUT_SERIES
                }
            )
            s0_r0 = _make_official_seed_result(
                seed_index=0, seed_val=42, ckpt_sha="1" * 64, base_sha=base_sha, precheck_sha=pre_sha,
                arch_config=arch_cfg, train_manifest_sha=man_sha,
                remediation_round=0, epochs=1, batch_size=4, lr=5e-4, ema_decay=0.995, global_step=1796,
            )
            s1_r0 = _make_official_seed_result(
                seed_index=1, seed_val=43, ckpt_sha="2" * 64, base_sha=base_sha, precheck_sha=pre_sha,
                arch_config=arch_cfg, train_manifest_sha=man_sha, mt_matrix=mt_reg_full,
                remediation_round=0, epochs=1, batch_size=4, lr=5e-4, ema_decay=0.995, global_step=1796,
            )
            prior_r0_dec = evaluate_g2_decision(
                [s0_r0, s1_r0],
                source_mode="full1080p",
                remediation_round=0,
                baseline_ckpt_sha256=base_sha,
                actual_train_manifest_sha256=man_sha,
            )
            self.assertEqual(prior_r0_dec["decision"], "REMEDIATE_MULTI_T_ONCE")
            prior_r0_p = td_p / "prior_r0_for_full.json"
            prior_r0_p.write_text(json.dumps(prior_r0_dec, indent=2), encoding="utf-8")
            prior_r0_sha = sha256_file(prior_r0_p)

            # G2 lulus pada remediation_round=1 dengan global_step=1796 (kohor dev 3.589)
            s0 = _make_official_seed_result(
                seed_index=0, seed_val=42, ckpt_sha="a" * 64, base_sha=base_sha, precheck_sha=pre_sha,
                arch_config=arch_cfg, train_manifest_sha=man_sha, multi_t_manifest_sha=mt_sha,
                prior_g2_decision_sha=prior_r0_sha,
                remediation_round=1, epochs=1, batch_size=4, lr=5e-4, ema_decay=0.995, global_step=1796,
            )
            s1 = _make_official_seed_result(
                seed_index=1, seed_val=43, ckpt_sha="c" * 64, base_sha=base_sha, precheck_sha=pre_sha,
                arch_config=arch_cfg, train_manifest_sha=man_sha, multi_t_manifest_sha=mt_sha,
                prior_g2_decision_sha=prior_r0_sha,
                remediation_round=1, epochs=1, batch_size=4, lr=5e-4, ema_decay=0.995, global_step=1796,
            )
            g2_dec = evaluate_g2_decision(
                [s0, s1],
                source_mode="full1080p",
                remediation_round=1,
                baseline_ckpt_sha256=base_sha,
                actual_train_manifest_sha256=man_sha,
                prior_g2_decision_json=prior_r0_p,
            )
            self.assertTrue(g2_dec["pass_g2"])
            g2_pass_p = td_p / "g2_pass_r1.json"
            g2_pass_p.write_text(json.dumps(g2_dec, indent=2), encoding="utf-8")

            # #580: max_steps != None pada train-full resmi wajib ditolak
            with self.assertRaises(ValueError):
                run_train_full(
                    train_manifest_csv=manifest_csv,
                    patch_root=patch_root,
                    precheck_decision_json=precheck_on,
                    g2_decision_json=g2_pass_p,
                    out_dir=td_p / "out_full_bad_maxsteps",
                    data_root=td_p,
                    init_ckpt=init_ckpt_08g,
                    arch_config=arch_cfg,
                    epochs=1,
                    max_steps=1,
                    batch_size=4,
                    lr=5e-4,
                    ema_decay=0.995,
                    multi_t_dev_manifest_csv=mt_csv,
                    multi_t_frame_root=mt_dir,
                    device="cpu",
                    use_amp=False,
                )

            # #580: epochs berbeda dari pemenang G2 wajib ditolak
            with self.assertRaises(ValueError):
                run_train_full(
                    train_manifest_csv=manifest_csv,
                    patch_root=patch_root,
                    precheck_decision_json=precheck_on,
                    g2_decision_json=g2_pass_p,
                    out_dir=td_p / "out_full_bad_ep",
                    data_root=td_p,
                    init_ckpt=init_ckpt_08g,
                    arch_config=arch_cfg,
                    epochs=5,
                    batch_size=4,
                    lr=5e-4,
                    ema_decay=0.995,
                    multi_t_dev_manifest_csv=mt_csv,
                    multi_t_frame_root=mt_dir,
                    device="cpu",
                    use_amp=False,
                )

            # Veren #1: epochs/lr/batch_size/ema_decay/manifest cocok -> LULUS walau global_step (3) != G2 (1796)!
            rep_full = run_train_full(
                train_manifest_csv=manifest_csv,
                patch_root=patch_root,
                precheck_decision_json=precheck_on,
                g2_decision_json=g2_pass_p,
                out_dir=td_p / "out_full_ok",
                data_root=td_p,
                init_ckpt=init_ckpt_08g,
                arch_config=arch_cfg,
                epochs=1,
                batch_size=4,
                lr=5e-4,
                ema_decay=0.995,
                seed=42,
                multi_t_dev_manifest_csv=mt_csv,
                multi_t_frame_root=mt_dir,
                device="cpu",
                use_amp=False,
            )
            self.assertEqual(rep_full["n_multi_t_rows"], 1)
            self.assertNotEqual(rep_full["global_step"], 1796)
            self.assertIn("--data-root", rep_full["g3_eval_command"])
            self.assertIn(str(td_p / DEFAULT_PRETRAINED_REL), rep_full["g3_eval_command"])
            self.assertNotIn("best_08g_init.pt", rep_full["g3_eval_command"])

    def test_07_l2_clean_anchor_fp32_anti_deadzone_and_loss_formulation_binding(self) -> None:
        import torch
        from model.IFNet_AnimeV2 import IFNetAnimeV2, normalize_arch_config
        from scripts.train_ifnet_anime_v2 import (
            LOSS_FORMULATION_VERSION,
            build_recipe_fingerprint,
            compute_mocc_training_loss,
            evaluate_g2_decision,
            run_train_g2,
            sha256_file,
            verify_g1_report_for_train_g2,
            verify_g2_decision_for_train_full,
            verify_stage_a_g2_for_stage_b,
        )

        # 1) Uji gradien L2 FP32 pada W0 == W1 (lambda_occ=0, lambda_clean_anchor=0.25):
        #    - delta_logit == 0 -> gradien tepat 0.0 (bebas dead-zone L1)
        #    - delta_logit == +-1e-4 (baik FP32 maupun FP16) -> finite, non-nol, skala O(1e-4) (bukan lonjakan L1 0.025/N)
        #    - |delta_logit| == 2.0 -> penalti 0.40 > L1 lama 0.20 (menahan drift besar lebih kuat)
        n_pix = 16 * 16
        for dtype in (torch.float32, torch.float16):
            w_same = torch.full((1, 3, 16, 16), 0.4, dtype=dtype)
            m0_logit = torch.zeros((1, 1, 16, 16), dtype=dtype)
            d_zero = torch.zeros((1, 1, 16, 16), dtype=dtype, requires_grad=True)
            mask_z = torch.sigmoid(m0_logit + d_zero)
            merged_z = w_same * mask_z + w_same * (1.0 - mask_z)
            loss_z, _ = compute_mocc_training_loss(
                {
                    "merged": merged_z,
                    "merged_base": w_same,
                    "W0": w_same,
                    "W1": w_same,
                    "mask": mask_z,
                    "mask_logit_base": m0_logit,
                    "delta_logit": d_zero,
                },
                w_same,
                l_occ_enabled=False,
                target_name="no_l_occ",
                lambda_occ=0.0,
                lambda_clean_anchor=0.25,
                lambda_dists=0.0,
            )
            self.assertEqual(loss_z.dtype, torch.float32)
            loss_z.backward()
            self.assertIsNotNone(d_zero.grad)
            self.assertEqual(float(d_zero.grad.abs().max().item()), 0.0)

            for sign in (1.0, -1.0):
                # Leaf FP32 (seperti bobot model di AMP) di-cast ke aktivasi `dtype` (FP32 / FP16)
                d_leaf = torch.full((1, 1, 16, 16), sign * 1e-4, dtype=torch.float32, requires_grad=True)
                d_eps = d_leaf.to(dtype)
                mask_e = torch.sigmoid(m0_logit + d_eps)
                merged_e = w_same * mask_e + w_same * (1.0 - mask_e)
                loss_e, st_e = compute_mocc_training_loss(
                    {
                        "merged": merged_e,
                        "merged_base": w_same,
                        "W0": w_same,
                        "W1": w_same,
                        "mask": mask_e,
                        "mask_logit_base": m0_logit,
                        "delta_logit": d_eps,
                    },
                    w_same,
                    l_occ_enabled=False,
                    target_name="no_l_occ",
                    lambda_occ=0.0,
                    lambda_clean_anchor=0.25,
                    lambda_dists=0.0,
                )
                self.assertEqual(loss_e.dtype, torch.float32)
                # #606: nilai forward loss_clean_anchor wajib > 0 (~0.10 * (1e-4)^2 = 1e-9), menangkap underflow FP16 .square().float()
                self.assertGreater(st_e["loss_clean_anchor"], 0.0)
                self.assertAlmostEqual(st_e["loss_clean_anchor"], 1e-9, delta=5e-10)
                # Simulasikan GradScaler AMP (scale=1024 pada FP16 agar gradien 1.95e-8 -> ~2e-5, di atas min subnormal FP16 5.96e-8)
                grad_scale = 1024.0 if dtype == torch.float16 else 1.0
                (loss_e * grad_scale).backward()
                g_e = d_leaf.grad
                self.assertIsNotNone(g_e)
                self.assertTrue(bool(torch.isfinite(g_e).all().item()))
                mean_g = float(g_e.float().mean().item()) / grad_scale
                # Ekspektasi L2: 0.25 * 0.20 * (sign * 1e-4) / n_pix = sign * 5e-6 / 256 ≈ sign * 1.95e-8
                # Sedangkan L1 lama akan memberi sign * 0.025 / 256 ≈ sign * 9.77e-5 (5000x lebih besar!)
                expected_l2_g = sign * (0.25 * 0.20 * 1e-4) / float(n_pix)
                self.assertGreater(mean_g * sign, 0.0)
                self.assertAlmostEqual(mean_g, expected_l2_g, delta=abs(expected_l2_g) * 0.25)
                self.assertLess(abs(mean_g), (0.25 * 0.10) / float(n_pix) * 0.01)

        # Drift besar |delta_logit| = 2.0 -> loss_clean_anchor = 0.10 * 4.0 = 0.40 > L1 lama (0.20)
        w_same_f = torch.full((1, 3, 16, 16), 0.4, dtype=torch.float32)
        d_big = torch.full((1, 1, 16, 16), 2.0, dtype=torch.float32, requires_grad=True)
        m_big = torch.sigmoid(d_big)
        _, st_big = compute_mocc_training_loss(
            {
                "merged": w_same_f,
                "merged_base": w_same_f,
                "W0": w_same_f,
                "W1": w_same_f,
                "mask": m_big,
                "mask_logit_base": torch.zeros((1, 1, 16, 16)),
                "delta_logit": d_big,
            },
            w_same_f,
            l_occ_enabled=False,
            target_name="no_l_occ",
            lambda_occ=0.0,
            lambda_clean_anchor=0.25,
            lambda_dists=0.0,
        )
        self.assertGreater(st_big["loss_clean_anchor"], 0.39)
        self.assertAlmostEqual(st_big["loss_clean_anchor"], 0.40, places=4)

        # #606: uji FP16 256x300 (76.800 > 65.504 batas maks FP16) mengunci reduksi penyebut w_clean.float().sum()
        w_large_fp16 = torch.full((1, 3, 256, 300), 0.5, dtype=torch.float16)
        d_large_fp16 = torch.ones((1, 1, 256, 300), dtype=torch.float16)
        loss_large, st_large = compute_mocc_training_loss(
            {
                "merged": w_large_fp16,
                "merged_base": w_large_fp16,
                "W0": w_large_fp16,
                "W1": w_large_fp16,
                "mask": torch.sigmoid(d_large_fp16),
                "mask_logit_base": torch.zeros((1, 1, 256, 300), dtype=torch.float16),
                "delta_logit": d_large_fp16,
            },
            w_large_fp16,
            l_occ_enabled=False,
            target_name="no_l_occ",
            lambda_occ=0.0,
            lambda_clean_anchor=0.25,
            lambda_dists=0.0,
        )
        self.assertEqual(loss_large.dtype, torch.float32)
        self.assertTrue(bool(torch.isfinite(loss_large).item()))
        self.assertAlmostEqual(st_large["loss_clean_anchor"], 0.10, places=4)

        # #606: uji pred != pred_base pada delta_logit=0 membedakan clean_out_diff L1 (0.25) vs L2 (0.0625)
        w_clean_base = torch.full((1, 3, 16, 16), 0.25, dtype=torch.float32)
        pred_shifted = torch.full((1, 3, 16, 16), 0.50, dtype=torch.float32)
        _, st_l1_out = compute_mocc_training_loss(
            {
                "merged": pred_shifted,
                "merged_base": w_clean_base,
                "W0": w_clean_base,
                "W1": w_clean_base,
                "mask": torch.full((1, 1, 16, 16), 0.5, dtype=torch.float32),
                "mask_logit_base": torch.zeros((1, 1, 16, 16), dtype=torch.float32),
                "delta_logit": torch.zeros((1, 1, 16, 16), dtype=torch.float32),
            },
            w_clean_base,
            l_occ_enabled=False,
            target_name="no_l_occ",
            lambda_occ=0.0,
            lambda_clean_anchor=0.25,
            lambda_dists=0.0,
        )
        self.assertAlmostEqual(st_l1_out["loss_clean_anchor"], 0.25, places=4)

        # 2) Zero-init convergence smoke test (16 step CPU) pada IFNetAnimeV2
        #    (pembeda L1 vs L2 dikunci ketat oleh uji gradien/forward +-1e-4 di atas)
        torch.manual_seed(123)
        arch_mini = normalize_arch_config({"mid_channels": 16, "fullres_channels": 8})
        model = IFNetAnimeV2(arch_config=arch_mini, freeze_backbone=True, unfreeze_last_block=False)
        ta = torch.full((2, 3, 64, 64), 0.35, dtype=torch.float32)
        tc = ta.clone()
        # Buat blok disocclusion kuat (kiri vs kanan berbeda), sementara mayoritas frame tetap clean (A == C)
        ta[:, :, 16:40, 16:40] = 0.90
        tc[:, :, 16:40, 16:40] = 0.10
        tb = ta.clone()  # GT memilih sisi A (w0) pada regio disocclusion
        inp = torch.cat([ta, tc], dim=1)
        tt = torch.tensor([0.5, 0.5], dtype=torch.float32)

        with torch.inference_mode():
            aux0 = model(inp, timestep=tt, orig_hw=(64, 64), return_aux=True)
            self.assertEqual(float(aux0["delta_logit"].abs().mean().item()), 0.0)

        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4)
        loss_occ_hist: List[float] = []
        last_dlogit = 0.0
        for _ in range(16):
            model.train()
            opt.zero_grad(set_to_none=True)
            aux = model(inp, timestep=tt, orig_hw=(64, 64), return_aux=True)
            loss, st = compute_mocc_training_loss(
                aux,
                tb,
                l_occ_enabled=True,
                target_name="soft_smooth_5px",
                target_params={"kernel_size": 5, "eps": 1e-6, "base_prior_weight": 1e-4},
                lambda_occ=0.5,
                lambda_clean_anchor=0.25,
                lambda_dists=0.0,
            )
            loss.backward()
            for name, p in model.named_parameters():
                if name.startswith("backbone."):
                    self.assertFalse(p.requires_grad)
                    self.assertIsNone(p.grad)
                elif p.requires_grad and p.grad is not None:
                    self.assertTrue(bool(torch.isfinite(p.grad).all().item()))
            opt.step()
            loss_occ_hist.append(st["loss_occ"])
            last_dlogit = st["mean_abs_delta_logit"]

        self.assertGreater(last_dlogit, 1e-2, f"delta_logit masih terjebak dead-zone: {last_dlogit}")
        self.assertLess(loss_occ_hist[-1], loss_occ_hist[0], f"loss_occ tidak turun: {loss_occ_hist[0]} -> {loss_occ_hist[-1]}")

        # 3) Penolakan fail-closed artefak resep lama (G1, resume state, g2_decision) + penerimaan resep baru
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            manifest_csv, patch_root = _make_synthetic_manifest_and_patches(
                td_p, n_dev_per_series=1, n_holdout_per_series=1, hw=(64, 64)
            )
            man_sha = sha256_file(manifest_csv)
            init_ckpt = _make_synthetic_backbone_ckpt(td_p / "init_v2.pt")
            base_sha = sha256_file(init_ckpt)
            precheck_on = _write_precheck_json(
                td_p / "precheck_v2.json", l_occ_enabled=True, selected_target="soft_smooth_5px"
            )
            pre_sha = sha256_file(precheck_on)

            fp_v2 = build_recipe_fingerprint(
                base_ckpt_sha256=base_sha,
                precheck_sha256=pre_sha,
                selected_target="soft_smooth_5px",
                l_occ_enabled=True,
                arch_config=arch_mini,
                lambda_occ=0.5,
                lambda_clean_anchor=0.25,
                lambda_dists=0.0,
                unfreeze_last_block=False,
            )
            fp_v1 = build_recipe_fingerprint(
                base_ckpt_sha256=base_sha,
                precheck_sha256=pre_sha,
                selected_target="soft_smooth_5px",
                l_occ_enabled=True,
                arch_config=arch_mini,
                lambda_occ=0.5,
                lambda_clean_anchor=0.25,
                lambda_dists=0.0,
                unfreeze_last_block=False,
                loss_formulation="mocc_loss_v1_l1_clean_logit",
            )
            self.assertNotEqual(fp_v2, fp_v1)

            # G1 report tanpa loss_formulation / formula lama -> ditolak; G1 v2 -> diterima
            g1_base = {
                "schema_version": "ifnet_anime_v2_g1_report_v1",
                "pass_g1": True,
                "grad_isolation_ok": True,
                "n_train_triplets": 24,
                "n_control_triplets": 8,
                "base_ckpt_sha256": base_sha,
                "precheck_sha256": pre_sha,
                "recipe_fingerprint_sha256": fp_v2,
            }
            g1_missing_p = td_p / "g1_missing_lf.json"
            g1_missing_p.write_text(json.dumps(g1_base), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "loss_formulation"):
                verify_g1_report_for_train_g2(
                    g1_missing_p,
                    expected_stage_a_recipe_fp=fp_v2,
                    expected_base_sha=base_sha,
                    expected_precheck_sha=pre_sha,
                )
            # #605: isolasi penolakan G1 dengan loss_formulation v2 tetapi digest recipe_fingerprint_sha256 == fp_v1
            g1_v1_fp_p = td_p / "g1_v1_fp_only.json"
            g1_v1_fp_p.write_text(
                json.dumps({**g1_base, "loss_formulation": LOSS_FORMULATION_VERSION, "recipe_fingerprint_sha256": fp_v1}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "recipe_fingerprint_sha256"):
                verify_g1_report_for_train_g2(
                    g1_v1_fp_p,
                    expected_stage_a_recipe_fp=fp_v2,
                    expected_base_sha=base_sha,
                    expected_precheck_sha=pre_sha,
                )

            g1_v2_p = td_p / "g1_v2_ok.json"
            g1_v2_p.write_text(json.dumps({**g1_base, "loss_formulation": LOSS_FORMULATION_VERSION}), encoding="utf-8")
            self.assertEqual(
                verify_g1_report_for_train_g2(
                    g1_v2_p,
                    expected_stage_a_recipe_fp=fp_v2,
                    expected_base_sha=base_sha,
                    expected_precheck_sha=pre_sha,
                )["loss_formulation"],
                LOSS_FORMULATION_VERSION,
            )

            # #604 (koreksi Claude1): uji resume v1->v2 lewat pembungkus _build_train_run_fingerprint
            # yang mengubah payload["loss_formulation"] ke v1 HANYA bila kunci itu ada di payload
            from unittest import mock
            import scripts.train_ifnet_anime_v2 as train_mod

            orig_build_fp = train_mod._build_train_run_fingerprint

            def _fp_as_v1(payload: Mapping[str, Any]) -> str:
                p_copy = dict(payload)
                if "loss_formulation" in p_copy:
                    p_copy["loss_formulation"] = "mocc_loss_v1_l1_clean_logit"
                return orig_build_fp(p_copy)

            out_res_v1 = td_p / "out_res_v1_to_v2"
            with mock.patch.object(train_mod, "_build_train_run_fingerprint", side_effect=_fp_as_v1):
                run_train_g2(
                    train_manifest_csv=manifest_csv,
                    patch_root=patch_root,
                    precheck_decision_json=precheck_on,
                    g1_report_json=g1_v2_p,
                    out_dir=out_res_v1,
                    data_root=td_p,
                    init_ckpt=init_ckpt,
                    arch_config=arch_mini,
                    epochs=1,
                    batch_size=4,
                    lr=5e-4,
                    seed=42,
                    save_every_steps=1,
                    device="cpu",
                    use_amp=False,
                )
            # Resume v1->v2 tanpa patch wajib ditolak (bila loss_formulation dihapus dari fp, hash sama dan tes ini gagal)
            with self.assertRaisesRegex(ValueError, "Fingerprint resume"):
                run_train_g2(
                    train_manifest_csv=manifest_csv,
                    patch_root=patch_root,
                    precheck_decision_json=precheck_on,
                    g1_report_json=g1_v2_p,
                    out_dir=out_res_v1,
                    data_root=td_p,
                    init_ckpt=init_ckpt,
                    arch_config=arch_mini,
                    epochs=1,
                    batch_size=4,
                    lr=5e-4,
                    seed=42,
                    resume=True,
                    save_every_steps=1,
                    device="cpu",
                    use_amp=False,
                )

            # Kontrol positif resume v2->v2 tanpa patch + #605 verifikasi extra_meta & _extract_ckpt_meta_for_g2 aktual
            out_res = td_p / "out_res_v2"
            rep_v2_first = run_train_g2(
                train_manifest_csv=manifest_csv,
                patch_root=patch_root,
                precheck_decision_json=precheck_on,
                g1_report_json=g1_v2_p,
                out_dir=out_res,
                data_root=td_p,
                init_ckpt=init_ckpt,
                arch_config=arch_mini,
                epochs=1,
                batch_size=4,
                lr=5e-4,
                seed=42,
                save_every_steps=1,
                device="cpu",
                use_amp=False,
            )
            ckpt_actual = Path(rep_v2_first["checkpoint_path"])
            raw_ckpt = torch.load(str(ckpt_actual), map_location="cpu", weights_only=True)
            self.assertEqual(raw_ckpt["extra_meta"]["loss_formulation"], LOSS_FORMULATION_VERSION)
            extracted_meta = train_mod._extract_ckpt_meta_for_g2(ckpt_actual)
            self.assertEqual(extracted_meta["loss_formulation"], LOSS_FORMULATION_VERSION)

            rep_res_ok = run_train_g2(
                train_manifest_csv=manifest_csv,
                patch_root=patch_root,
                precheck_decision_json=precheck_on,
                g1_report_json=g1_v2_p,
                out_dir=out_res,
                data_root=td_p,
                init_ckpt=init_ckpt,
                arch_config=arch_mini,
                epochs=1,
                batch_size=4,
                lr=5e-4,
                seed=42,
                resume=True,
                save_every_steps=1,
                device="cpu",
                use_amp=False,
            )
            self.assertEqual(rep_res_ok["steps_executed_this_run"], 0)

            # g2_decision tanpa/beda loss_formulation -> ditolak oleh evaluate_g2_decision, train-full, dan Tahap B; v2 -> diterima
            s0_old = _make_official_seed_result(
                seed_index=0, seed_val=42, ckpt_sha="a" * 64, base_sha=base_sha, precheck_sha=pre_sha,
                arch_config=arch_mini, train_manifest_sha=man_sha, loss_formulation="",
            )
            s1_old = _make_official_seed_result(
                seed_index=1, seed_val=43, ckpt_sha="c" * 64, base_sha=base_sha, precheck_sha=pre_sha,
                arch_config=arch_mini, train_manifest_sha=man_sha, loss_formulation="",
            )
            d_old = evaluate_g2_decision(
                [s0_old, s1_old],
                source_mode="full1080p",
                baseline_ckpt_sha256=base_sha,
                actual_train_manifest_sha256=man_sha,
            )
            self.assertFalse(d_old["decision_eligible"])
            self.assertIn("seed0_loss_formulation_mismatch:missing", d_old["ineligible_reasons"])

            s0_v2 = _make_official_seed_result(
                seed_index=0, seed_val=42, ckpt_sha="a" * 64, base_sha=base_sha, precheck_sha=pre_sha,
                arch_config=arch_mini, train_manifest_sha=man_sha, loss_formulation=LOSS_FORMULATION_VERSION,
            )
            s1_v2 = _make_official_seed_result(
                seed_index=1, seed_val=43, ckpt_sha="c" * 64, base_sha=base_sha, precheck_sha=pre_sha,
                arch_config=arch_mini, train_manifest_sha=man_sha, loss_formulation=LOSS_FORMULATION_VERSION,
            )
            d_v2 = evaluate_g2_decision(
                [s0_v2, s1_v2],
                source_mode="full1080p",
                baseline_ckpt_sha256=base_sha,
                actual_train_manifest_sha256=man_sha,
            )
            self.assertTrue(d_v2["pass_g2"])
            g2_v2_p = td_p / "g2_v2_ok.json"
            g2_v2_p.write_text(json.dumps(d_v2, indent=2), encoding="utf-8")
            self.assertTrue(verify_g2_decision_for_train_full(g2_v2_p)["pass_g2"])
            self.assertTrue(
                verify_stage_a_g2_for_stage_b(
                    g2_v2_p,
                    expected_base_sha=base_sha,
                    expected_precheck_sha=pre_sha,
                    expected_target="soft_smooth_5px",
                    expected_arch_config=arch_mini,
                    expected_train_manifest_sha=man_sha,
                )["pass_g2"]
            )
            d_tampered = json.loads(json.dumps(d_v2))
            d_tampered["recipe_summary"]["loss_formulation"] = "mocc_loss_v1_l1_clean_logit"
            d_tampered["seeds"][0]["ckpt_meta"]["loss_formulation"] = "mocc_loss_v1_l1_clean_logit"
            d_tampered["seeds"][1]["ckpt_meta"]["loss_formulation"] = "mocc_loss_v1_l1_clean_logit"
            g2_old_p = td_p / "g2_v1_old.json"
            g2_old_p.write_text(json.dumps(d_tampered, indent=2), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "loss_formulation"):
                verify_g2_decision_for_train_full(g2_old_p)
            with self.assertRaisesRegex(ValueError, "loss_formulation"):
                verify_stage_a_g2_for_stage_b(
                    g2_old_p,
                    expected_base_sha=base_sha,
                    expected_precheck_sha=pre_sha,
                    expected_target="soft_smooth_5px",
                    expected_arch_config=arch_mini,
                    expected_train_manifest_sha=man_sha,
                )
            # #605: isolasi per-seed — recipe_summary tetap v2, hanya 1 seed diubah loss_formulation-nya -> ditolak!
            d_one_seed = json.loads(json.dumps(d_v2))
            d_one_seed["seeds"][1]["ckpt_meta"]["loss_formulation"] = "mocc_loss_v1_l1_clean_logit"
            g2_one_seed_p = td_p / "g2_one_seed_old_lf.json"
            g2_one_seed_p.write_text(json.dumps(d_one_seed, indent=2), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "seed #1 ckpt_meta.loss_formulation"):
                verify_g2_decision_for_train_full(g2_one_seed_p)
            with self.assertRaisesRegex(ValueError, "seed #1 ckpt_meta.loss_formulation"):
                verify_stage_a_g2_for_stage_b(
                    g2_one_seed_p,
                    expected_base_sha=base_sha,
                    expected_precheck_sha=pre_sha,
                    expected_target="soft_smooth_5px",
                    expected_arch_config=arch_mini,
                    expected_train_manifest_sha=man_sha,
                )


if __name__ == "__main__":
    unittest.main()
