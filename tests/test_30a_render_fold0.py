"""
tests/test_30a_render_fold0.py — Unit test CPU-only untuk Paket 30A (#394, WF #30, Leticia):
Memverifikasi `scripts/30a_render_fold0.py`:
  - torch_on_import == False & 0 AST assert produksi.
  - Guard direktori output & sterilitas manifest (tolak hold24/G2/Val/Test/non-AKUDAMA).
  - Verifikasi fail-closed checkpoint Fold 0 (SHA-256, plan_digest, arch/norm, res_scale, aux_w, pool, lam, strict load).
  - Loader referensi `stage1_loso_c3_fold0.json` & validator paritas metrik (lulus & tolak penyimpangan).
  - Panel 3-kolom tepat `5760x1080` pada input 1080p & verifikasi baca-ulang MP4 (0 frame hilang, durasi, urutan warna RGB).
  - E2E CLI `--dry-run-mock` pada CPU untuk `CLIP_0026`, `CLIP_0055`, `CLIP_0025` (PNG, zoom, gate/diff map,
    MP4 rekonstruksi ber-GT `1x`/`0.25x` vs Demo 2x sintetis tanpa GT `1x`/`0.25x`).
  - Jalur non-mock `strict_parity=True` meloloskan angka identik dan menolak drift metrik terhadap JSON Fold 0.
"""

from __future__ import annotations

import ast
import csv
import importlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

R30A = importlib.import_module("scripts.30a_render_fold0")
from scripts.stage_b_mhss import selector_and_loss as S


def _make_valid_ckpt_payload(model: Any, *, dry_run_mock: bool = False) -> Dict[str, Any]:
    return {
        "plan_digest_locked": S.PLAN_DIGEST_LOCKED,
        "selector_arch_version": S.SELECTOR_ARCH_VERSION,
        "selector_norm_type": S.SELECTOR_NORM_TYPE,
        "res_block_scale": float(S.RES_BLOCK_SCALE),
        "aux_gate_bce_weights": {
            "pos": float(S.AUX_GATE_BCE_W_POS),
            "neg": float(S.AUX_GATE_BCE_W_NEG),
        },
        "pool_name": "C3",
        "lambda_clean": 3.0,
        "bias_g": -4.0,
        "dry_run_mock": bool(dry_run_mock),
        "model_state_dict": {str(k): v.detach().cpu() for k, v in model.state_dict().items()},
    }


class Test30ARenderFold0(unittest.TestCase):
    def test_01_static_invariants_lazy_torch_zero_assert_and_constants(self) -> None:
        mod_path = PROJECT_ROOT / "scripts" / "30a_render_fold0.py"
        src = mod_path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        asserts = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        self.assertEqual(len(asserts), 0, f"Ditemukan assert produksi pada {mod_path}")

        cmd = [
            sys.executable,
            "-B",
            "-c",
            (
                "import importlib, sys; "
                f"sys.path.insert(0, {str(PROJECT_ROOT)!r}); "
                "m = importlib.import_module('scripts.30a_render_fold0'); "
                "print('TORCH_LOADED=' + str('torch' in sys.modules)); "
                "print('CKPT_SHA=' + m.EXPECTED_FOLD0_CKPT_SHA256); "
                "print('BANNER=' + m.DIAGNOSTIC_BANNER_LABEL); "
                "print('CLIPS=' + ','.join(m.DEFAULT_CLIPS))"
            ),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        self.assertIn("TORCH_LOADED=False", res.stdout)
        self.assertIn(
            "CKPT_SHA=f2df7eaea4d551d5da1667e2cd6d32bd7451862b9f9734971706e91c48a44522",
            res.stdout,
        )
        self.assertIn("BANNER=EKSPERIMEN NEGATIF — BUKAN CALON FINAL", res.stdout)
        self.assertIn("CLIPS=CLIP_0026,CLIP_0055,CLIP_0025", res.stdout)

        self.assertEqual(R30A.EXPECTED_POOL_NAME, "C3")
        self.assertAlmostEqual(R30A.EXPECTED_LAMBDA_CLEAN, 3.0, places=9)
        self.assertAlmostEqual(R30A.EXPECTED_TAU, 0.1, places=9)
        self.assertEqual(R30A.EXPECTED_WF29_PLAN_DIGEST, S.PLAN_DIGEST_LOCKED)

    def test_02_safety_guards_reject_forbidden_dirs_and_non_fold0_or_holdout_clips(self) -> None:
        for bad_out in (
            Path("../escape"),
            PROJECT_ROOT,
            PROJECT_ROOT / "model",
            PROJECT_ROOT / "scripts",
            PROJECT_ROOT / "tests",
            PROJECT_ROOT / "val_1080p",
            PROJECT_ROOT / "test_1080p",
            PROJECT_ROOT / "07_EVAL_RESULTS" / "wf27_stage_b_mhss",
            PROJECT_ROOT / "07_EVAL_RESULTS" / "wf26_precheck_multiscale_v4",
            PROJECT_ROOT / "08_VISUAL_COMPARISON" / "hold24",
        ):
            with self.assertRaises(ValueError, msg=f"Gagal menolak out_dir terlarang: {bad_out}"):
                R30A.assert_safe_output_dir(bad_out, data_root=PROJECT_ROOT)

        safe_p = R30A.assert_safe_output_dir(
            PROJECT_ROOT / "08_VISUAL_COMPARISON" / "WF29_FOLD0_DIAG", data_root=PROJECT_ROOT
        )
        self.assertEqual(safe_p.name, "WF29_FOLD0_DIAG")

        # Uji sterilitas manifest pada dev56_locked_manifest.csv nyata:
        # tolak klip hold24 (G2) dan tolak klip cal32 dari seri selain AKUDAMA_DRIVE
        manifest_p = PROJECT_ROOT / R30A.DEFAULT_MANIFEST_REL
        with manifest_p.open("r", encoding="utf-8-sig", newline="") as fh:
            all_rows = list(csv.DictReader(fh))
        hold24_clip = next(r["clip_id"] for r in all_rows if r.get("dev_split") == "hold24")
        other_cal32_clip = next(
            r["clip_id"]
            for r in all_rows
            if r.get("dev_split") == "cal32" and r.get("Series_Group_ID") != "AKUDAMA_DRIVE"
        )
        with self.assertRaises(ValueError):
            R30A.load_sterile_fold0_manifest_rows(manifest_p, [hold24_clip])
        with self.assertRaises(ValueError):
            R30A.load_sterile_fold0_manifest_rows(manifest_p, [other_cal32_clip])
        with self.assertRaises(ValueError):
            R30A.load_sterile_fold0_manifest_rows(
                manifest_p, ["CLIP_0026"], allowed_clip_ids=["CLIP_0025"]
            )

        # Klip Fold 0 AKUDAMA_DRIVE cal32 sah diterima
        ok_rows = R30A.load_sterile_fold0_manifest_rows(manifest_p, R30A.DEFAULT_CLIPS)
        self.assertEqual([r["clip_id"] for r in ok_rows], ["CLIP_0026", "CLIP_0055", "CLIP_0025"])

    def test_03_strict_checkpoint_verification_real_ckpt_and_negative_tamper_cases(self) -> None:
        import torch

        # (a) Checkpoint nyata Fold 0 lulus verifikasi penuh di CPU
        real_ckpt = PROJECT_ROOT / R30A.EXPECTED_FOLD0_CKPT_REL
        model, meta = R30A.verify_and_load_fold0_checkpoint(real_ckpt, device="cpu")
        self.assertEqual(meta["checkpoint_sha256"], R30A.EXPECTED_FOLD0_CKPT_SHA256)
        self.assertEqual(meta["param_count"], 242_581)
        self.assertEqual(meta["pool_name"], "C3")
        self.assertAlmostEqual(meta["lambda_clean"], 3.0, places=9)
        self.assertFalse(meta["dry_run_mock"])
        self.assertFalse(model.training)

        # (b) Tolak SHA-256 tidak cocok
        with self.assertRaises(ValueError):
            R30A.verify_and_load_fold0_checkpoint(real_ckpt, expected_sha256="0" * 64, device="cpu")

        # (c) Uji mutasi metadata & state_dict pada salinan sementara -> semua ditolak fail-closed
        base_model = S.build_mhss_selector(bias_g=-4.0)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_p = Path(tmpdir)
            bad_cases = [
                ("plan_digest_locked", "0" * 64),
                ("selector_arch_version", "mhss_v3_cln"),
                ("selector_norm_type", "channel_layernorm_fp32_eps1e4"),
                ("res_block_scale", 0.2),
                ("aux_gate_bce_weights", {"pos": 0.1, "neg": 0.05}),
                ("pool_name", "C5"),
                ("lambda_clean", 1.0),
                ("dry_run_mock", True),
            ]
            for idx, (k_bad, v_bad) in enumerate(bad_cases):
                payload = _make_valid_ckpt_payload(base_model, dry_run_mock=False)
                payload[k_bad] = v_bad
                cp = tmp_p / f"bad_{idx}.pt"
                torch.save(payload, str(cp))
                sha = R30A.compute_file_sha256(cp)
                with self.assertRaises(ValueError, msg=f"Gagal menolak mutasi {k_bad}={v_bad!r}"):
                    R30A.verify_and_load_fold0_checkpoint(cp, expected_sha256=sha, device="cpu")

            # State dict warisan (key gn ekstra) -> ditolak strict=True (RuntimeError)
            payload_sd = _make_valid_ckpt_payload(base_model, dry_run_mock=False)
            payload_sd["model_state_dict"]["full_branch.0.gn.weight"] = torch.ones(24)
            cp_sd = tmp_p / "bad_sd.pt"
            torch.save(payload_sd, str(cp_sd))
            sha_sd = R30A.compute_file_sha256(cp_sd)
            with self.assertRaises(RuntimeError):
                R30A.verify_and_load_fold0_checkpoint(cp_sd, expected_sha256=sha_sd, device="cpu")

    def test_04_fold0_json_reference_loader_and_metric_parity_verifier(self) -> None:
        ref = R30A.load_and_verify_fold0_reference(PROJECT_ROOT / R30A.DEFAULT_FOLD0_JSON_REL)
        self.assertEqual(ref["grid_key"], "lam=3.0|tau=0.1")
        self.assertEqual(ref["checkpoint_sha256_in_json"], R30A.EXPECTED_FOLD0_CKPT_SHA256)
        for cid in R30A.DEFAULT_CLIPS:
            self.assertIn(cid, ref["base_by_clip"])
            self.assertIn(cid, ref["fold0_by_clip"])

        # Paritas identik lulus
        rb = ref["base_by_clip"]["CLIP_0026"]
        rf = ref["fold0_by_clip"]["CLIP_0026"]
        par_ok = R30A.verify_clip_metric_parity(rb, rf, rb, rf, tol=1e-4)
        self.assertTrue(par_ok["passed"])
        self.assertEqual(par_ok["max_abs_diff"], 0.0)

        # Drift delta_lpips_clean > tol gagal
        rf_drift = dict(rf)
        rf_drift["delta_lpips_clean"] = float(rf["delta_lpips_clean"]) + 5e-4
        par_bad = R30A.verify_clip_metric_parity(rb, rf_drift, rb, rf, tol=1e-4)
        self.assertFalse(par_bad["passed"])
        self.assertTrue(any("delta_lpips_clean" in f for f in par_bad["failures"]))

        # Mismatch n_damaged gagal
        rf_nd = dict(rf)
        rf_nd["n_damaged"] = int(rf["n_damaged"]) + 1
        par_nd = R30A.verify_clip_metric_parity(rb, rf_nd, rb, rf, tol=1e-4)
        self.assertFalse(par_nd["passed"])
        self.assertTrue(any("n_damaged" in f for f in par_nd["failures"]))

    def test_05_panel_5760x1080_dimensions_and_mp4_integrity_color_order_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_p = Path(tmpdir)
            # (a) Panel 3-kolom 1080p wajib tepat 5760x1080 PNG lossless
            h, w = 1080, 1920
            img_b = np.full((h, w, 3), 0.25, dtype=np.float32)
            img_f = np.full((h, w, 3), 0.50, dtype=np.float32)
            img_g = np.full((h, w, 3), 0.75, dtype=np.float32)
            rec_b = {"line_f1_1px": 0.118}
            rec_f = {
                "recovery_all_damaged": 0.033,
                "delta_lpips_clean": 0.02698,
                "delta_lpips_all": 0.00015,
                "line_f1_1px": 0.006,
                "g_mean": 0.602,
                "n_damaged": 1000,
                "n_clean": 2000,
            }
            p_out, wh = R30A.render_panel_3col_5760x1080(
                img_b,
                img_f,
                img_g,
                clip_id="CLIP_0026",
                triplet_id="CLIP_0026_S2_F0049_0051_0053",
                step=2,
                base_rec=rec_b,
                fold0_rec=rec_f,
                out_path=tmp_p / "panel_3col_CLIP_0026.png",
            )
            self.assertEqual(wh, (5760, 1080))
            with Image.open(p_out) as pil_img:
                self.assertEqual(pil_img.format, "PNG")
                self.assertEqual(pil_img.size, (5760, 1080))

            # (b) Verifikasi tulis & baca-ulang MP4: 0 frame hilang, durasi, urutan warna RGB
            frames: List[np.ndarray] = []
            for k in range(12):
                fr = np.zeros((128, 192, 3), dtype=np.uint8)
                fr[:, :, 0] = np.uint8(210 - 5 * k)  # kanal R kuat
                fr[:, :, 1] = np.uint8(60 + 4 * k)
                fr[:, :, 2] = np.uint8(30 + 3 * k)   # kanal B rendah -> sensitif terhadap swap RGB/BGR
                frames.append(fr)

            mp4_p = tmp_p / "color_test.mp4"
            ver = R30A.write_mp4_and_verify(frames, mp4_p, fps=24.0, prefer_ffmpeg=False)
            self.assertEqual(ver["n_frames"], 12)
            self.assertEqual((ver["width"], ver["height"]), (192, 128))
            self.assertAlmostEqual(ver["duration_sec"], 0.5, places=4)
            self.assertTrue(ver["color_order_ok"])

            # Fail-closed bila expected_frames salah atau referensi dibalik RGB<->BGR
            with self.assertRaises(RuntimeError):
                R30A.verify_mp4_integrity(
                    mp4_p,
                    expected_frames=13,
                    expected_wh=(192, 128),
                    expected_fps=24.0,
                    reference_first_frame_rgb=frames[0],
                )
            with self.assertRaises(RuntimeError):
                R30A.verify_mp4_integrity(
                    mp4_p,
                    expected_frames=12,
                    expected_wh=(192, 128),
                    expected_fps=24.0,
                    reference_first_frame_rgb=frames[0][:, :, ::-1],
                )

    def test_06_e2e_dry_run_mock_cpu_renders_all_3_clips_png_zoom_heatmaps_and_dual_mp4s(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "WF29_FOLD0_DIAG"
            rc = R30A.main(
                [
                    "--data-root",
                    str(PROJECT_ROOT),
                    "--out-dir",
                    str(out_dir),
                    "--clips",
                    "CLIP_0026,CLIP_0055,CLIP_0025",
                    "--device",
                    "cpu",
                    "--dry-run-mock",
                ]
            )
            self.assertEqual(rc, 0)

            summary_p = out_dir / "render_summary.json"
            readme_p = out_dir / "README_WF29_FOLD0_DIAG.md"
            self.assertTrue(summary_p.is_file())
            self.assertTrue(readme_p.is_file())

            summary = json.loads(summary_p.read_text(encoding="utf-8"))
            # Pastikan 100% JSON valid tanpa NaN/Inf
            json.dumps(summary, allow_nan=False)
            self.assertEqual(summary["banner_label"], R30A.DIAGNOSTIC_BANNER_LABEL)
            self.assertTrue(summary["is_negative_experiment"])
            self.assertEqual(summary["n_clips_rendered"], 3)
            self.assertEqual(summary["lambda_clean"], 3.0)
            self.assertAlmostEqual(summary["tau"], 0.1, places=9)

            expected_steps = {"CLIP_0026": 2, "CLIP_0055": 2, "CLIP_0025": 1}
            for clip in summary["clips"]:
                cid = clip["clip_id"]
                self.assertEqual(clip["step"], expected_steps[cid])
                outs = clip["outputs"]
                nw, nh = clip["native_wh"]

                # 5 PNG mentah lossless
                for k_raw in ("img_a", "img_c", "gt", "base_s10", "fold0_wf29"):
                    rp = Path(outs["raw_pngs"][k_raw])
                    self.assertTrue(rp.is_file(), f"Raw PNG hilang: {rp}")
                    with Image.open(rp) as im:
                        self.assertEqual(im.format, "PNG")
                        self.assertEqual(im.size, (nw, nh))

                # Panel 3-kolom, peta gate, peta selisih, zoom 512
                with Image.open(outs["panel_3col_png"]) as im_p:
                    self.assertEqual(im_p.size, (nw * 3, nh))
                for k_diag in ("gate_map_png", "diff_map_png", "zoom512_png"):
                    self.assertTrue(Path(outs[k_diag]).is_file(), f"Diag PNG hilang: {k_diag}")

                # MP4 Set A: Rekonstruksi triplet ber-GT (1x & 0.25x, tepat rasio 4x durasi)
                rec_mp4 = outs["mp4_triplet_recon_gt"]
                self.assertEqual(rec_mp4["video_kind"], "triplet_reconstruction_with_gt")
                self.assertTrue(rec_mp4["has_gt"])
                self.assertTrue(rec_mp4["has_metric_overlay"])
                s1 = rec_mp4["speed_1x"]
                s025 = rec_mp4["speed_0p25x"]
                self.assertTrue(Path(s1["path"]).is_file())
                self.assertTrue(Path(s025["path"]).is_file())
                self.assertEqual(s1["n_frames"], s025["n_frames"])
                self.assertAlmostEqual(s025["duration_sec"] / s1["duration_sec"], 4.0, places=5)
                self.assertTrue(s1["color_order_ok"])
                self.assertTrue(s025["color_order_ok"])

                # MP4 Set B: Demo 2x sintetis TANPA GT (1x & 0.25x, tanpa overlay metrik GT)
                demo_mp4 = outs["mp4_demo_2x_nogt"]
                self.assertEqual(demo_mp4["video_kind"], "demo_2x_synthetic_no_gt")
                self.assertFalse(demo_mp4["has_gt"])
                self.assertFalse(demo_mp4["has_metric_overlay"])
                d1 = demo_mp4["speed_1x"]
                d025 = demo_mp4["speed_0p25x"]
                self.assertEqual(d1["n_frames"], 2 * demo_mp4["n_source_frames"] - 1)
                self.assertEqual(d1["n_frames"], d025["n_frames"])
                self.assertAlmostEqual(d025["duration_sec"] / d1["duration_sec"], 4.0, places=5)
                self.assertTrue(d1["color_order_ok"])
                self.assertTrue(d025["color_order_ok"])

    def test_07_nonmock_strict_parity_enforcement_and_identical_inference_path(self) -> None:
        import torch
        from scripts.precheck_v4 import multiscale_arms as arms_mod

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_p = Path(tmpdir)
            out_ok = tmp_p / "out_ok"
            out_fail = tmp_p / "out_fail"

            # Buat checkpoint sintetis valid (non-mock flag=False untuk uji alur strict non-mock di CPU)
            torch.manual_seed(3030)
            sel_model = S.build_mhss_selector(bias_g=-4.0)
            ckpt_p = tmp_p / "C3_lam3.0_fold0_AKUDAMA_DRIVE.pt"
            torch.save(_make_valid_ckpt_payload(sel_model, dry_run_mock=False), str(ckpt_p))
            ckpt_sha = R30A.compute_file_sha256(ckpt_p)

            # Bangun mock arms CPU deterministik untuk mensimulasikan inferensi identik
            mock_models = arms_mod.build_precheck_v4_models(device="cpu", dry_run_mock=True)
            manifest_p = PROJECT_ROOT / R30A.DEFAULT_MANIFEST_REL
            row0 = R30A.load_sterile_fold0_manifest_rows(manifest_p, ["CLIP_0026"])[0]

            def _stub_build_models(**_kwargs: Any) -> Dict[str, Any]:
                return mock_models

            def _stub_run_arms(row: Dict[str, Any], models: Dict[str, Any], **kwargs: Any) -> Dict[str, Any]:
                return arms_mod.run_multiscale_arms_on_sample(
                    row, models, data_root=kwargs.get("data_root", PROJECT_ROOT), dry_run_mock=True
                )

            # Jalankan 1x evaluator untuk merekam nilai referensi identik yang seharusnya ada di fold0.json
            sel_loaded, _ = R30A.verify_and_load_fold0_checkpoint(
                ckpt_p, expected_sha256=ckpt_sha, device="cpu", require_non_mock=True
            )
            eval_ref = R30A.evaluate_fold0_triplet_identical(
                row0,
                models=mock_models,
                selector_model=sel_loaded,
                data_root=PROJECT_ROOT,
                device="cpu",
                tau=0.1,
                dry_run_mock=True,
            )

            fold0_json_p = tmp_p / "stage1_loso_c3_fold0.json"
            fold0_payload = {
                "pool_name": "C3",
                "val_series": "AKUDAMA_DRIVE",
                "dry_run_mock": False,
                "plan_digest_locked": S.PLAN_DIGEST_LOCKED,
                "selector_arch_version": S.SELECTOR_ARCH_VERSION,
                "selector_norm_type": S.SELECTOR_NORM_TYPE,
                "res_block_scale": float(S.RES_BLOCK_SCALE),
                "aux_gate_bce_weights": {"pos": 0.05, "neg": 0.05},
                "fold_idx": 0,
                "expected_val_clip_ids": ["CLIP_0026"],
                "checkpoints": [{"lambda_clean": 3.0, "path": str(ckpt_p), "sha256": ckpt_sha}],
                "base_records": [eval_ref["base_record"]],
                "per_lam_tau_records": {"lam=3.0|tau=0.1": [eval_ref["fold0_record"]]},
            }
            fold0_json_p.write_text(json.dumps(fold0_payload), encoding="utf-8")

            fake_win_frames = [eval_ref["img_a"], eval_ref["gt"], eval_ref["img_c"]]

            # (a) Paritas identik -> LULUS strict_parity=True
            with mock.patch.object(
                R30A,
                "decode_contiguous_window_frames",
                return_value=([49, 50, 51], fake_win_frames, "stub_bt709"),
            ):
                res_ok = R30A.render_fold0_diagnostics(
                    data_root=PROJECT_ROOT,
                    ckpt_path=ckpt_p,
                    expected_ckpt_sha256=ckpt_sha,
                    fold0_json_path=fold0_json_p,
                    manifest_csv=manifest_p,
                    clip_ids=["CLIP_0026"],
                    out_dir=out_ok,
                    tau=0.1,
                    device="cpu",
                    dry_run_mock=False,
                    strict_parity=True,
                    build_models_fn=_stub_build_models,
                    run_arms_fn=_stub_run_arms,
                )
            self.assertTrue(res_ok["all_parity_passed"])
            self.assertLessEqual(float(res_ok["clips"][0]["parity"]["max_abs_diff"]), 1e-6)

            # (b) Mutasi delta_lpips_clean pada JSON referensi -> strict_parity=True WAJIB gagal fail-closed
            bad_fold0_rec = dict(eval_ref["fold0_record"])
            bad_fold0_rec["delta_lpips_clean"] = float(bad_fold0_rec["delta_lpips_clean"]) + 0.01
            fold0_payload["per_lam_tau_records"]["lam=3.0|tau=0.1"] = [bad_fold0_rec]
            fold0_json_p.write_text(json.dumps(fold0_payload), encoding="utf-8")

            with mock.patch.object(
                R30A,
                "decode_contiguous_window_frames",
                return_value=([49, 50, 51], fake_win_frames, "stub_bt709"),
            ):
                with self.assertRaises(RuntimeError):
                    R30A.render_fold0_diagnostics(
                        data_root=PROJECT_ROOT,
                        ckpt_path=ckpt_p,
                        expected_ckpt_sha256=ckpt_sha,
                        fold0_json_path=fold0_json_p,
                        manifest_csv=manifest_p,
                        clip_ids=["CLIP_0026"],
                        out_dir=out_fail,
                        tau=0.1,
                        device="cpu",
                        dry_run_mock=False,
                        strict_parity=True,
                        build_models_fn=_stub_build_models,
                        run_arms_fn=_stub_run_arms,
                    )


if __name__ == "__main__":
    unittest.main()
