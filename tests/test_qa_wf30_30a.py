"""QA independen Claude1 untuk WF #30 paket 30A (`scripts/30a_render_fold0.py`).

CPU-only, tanpa render riil/GPU, tanpa akses hold24/Val v3/Test (hanya metadata manifest dev56).
"""

from __future__ import annotations

import ast
import csv
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

SCRIPT = REPO / "scripts" / "30a_render_fold0.py"
CKPT = REPO / "07_EVAL_RESULTS/wf27_stage_b_mhss/checkpoints/C3_lam3.0_fold0_AKUDAMA_DRIVE.pt"
FOLD0_JSON = REPO / "07_EVAL_RESULTS/wf27_stage_b_mhss/stage1_loso_c3_fold0.json"
MANIFEST = REPO / "07_EVAL_RESULTS/wf26_precheck_multiscale_v4/dev56_locked_manifest.csv"
CKPT_SHA = "f2df7eaea4d551d5da1667e2cd6d32bd7451862b9f9734971706e91c48a44522"

FROZEN_SHA_PREFIX = {
    "model/IFNet_HDv3.py": "655b4c77",
    "scripts/train_eval_stage_b_mhss.py": "85ca83bd",
    "scripts/stage_b_mhss/selector_and_loss.py": "21958691",
    "scripts/stage_b_mhss/cache_and_data.py": "a725f963",
}


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_mod():
    import importlib.util

    spec = importlib.util.spec_from_file_location("qa30a_mod", str(SCRIPT))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestQA30AStatic(unittest.TestCase):
    def test_01_frozen_files_unchanged_and_no_asserts(self):
        for rel, pref in FROZEN_SHA_PREFIX.items():
            self.assertTrue(_sha(REPO / rel).startswith(pref), f"berkas beku berubah: {rel}")
        tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
        self.assertEqual([n for n in ast.walk(tree) if isinstance(n, ast.Assert)], [])
        # Skrip tidak boleh memakai sentinel/jalur buka hold24 milik WF #29
        self.assertNotIn("hold24_opened", SCRIPT.read_text(encoding="utf-8"))

    def test_02_import_does_not_load_torch(self):
        code = (
            "import sys, importlib.util; sys.path.insert(0, r'%s');"
            "spec=importlib.util.spec_from_file_location('m', r'%s');"
            "m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m);"
            "print('TORCH_LOADED=' + str('torch' in sys.modules))" % (REPO, SCRIPT)
        )
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
        out = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, env=env, timeout=300)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        self.assertIn("TORCH_LOADED=False", out.stdout)


class TestQA30AGuards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = _load_mod()

    def test_03_constants_locked(self):
        m = self.m
        self.assertEqual(m.EXPECTED_FOLD0_CKPT_SHA256, CKPT_SHA)
        self.assertEqual(tuple(m.DEFAULT_CLIPS), ("CLIP_0026", "CLIP_0055", "CLIP_0025"))
        self.assertEqual(m.EXPECTED_LAMBDA_CLEAN, 3.0)
        self.assertAlmostEqual(m.EXPECTED_TAU, 0.1)
        self.assertEqual(m.DIAGNOSTIC_BANNER_LABEL, "EKSPERIMEN NEGATIF — BUKAN CALON FINAL")
        self.assertEqual(m.DEMO_2X_FPS_1X / m.DEMO_2X_FPS_0P25X, 4.0)
        self.assertEqual(m.RECON_GT_FPS_1X / m.RECON_GT_FPS_0P25X, 4.0)

    def test_04_output_dir_guard(self):
        m = self.m
        ok = m.assert_safe_output_dir(Path("08_VISUAL_COMPARISON/WF29_FOLD0_DIAG"), data_root=REPO)
        self.assertTrue(str(ok).endswith("WF29_FOLD0_DIAG"))
        for bad in (
            "../escape",
            "model/x",
            "scripts",
            "tests/out",
            "07_EVAL_RESULTS/wf27_stage_b_mhss/x",
            "07_EVAL_RESULTS/wf26_precheck_multiscale_v4",
            "hold24",
            "val_v3_clean/x",
            ".",
        ):
            with self.assertRaises(ValueError, msg=bad):
                m.assert_safe_output_dir(Path(bad), data_root=REPO)

    def test_05_manifest_sterility(self):
        m = self.m
        rows = m.load_sterile_fold0_manifest_rows(MANIFEST, ["CLIP_0026", "CLIP_0055", "CLIP_0025"])
        self.assertEqual({r["dev_split"] for r in rows}, {"cal32"})
        self.assertEqual({r["Series_Group_ID"] for r in rows}, {"AKUDAMA_DRIVE"})
        steps = {r["clip_id"]: int(r["step"]) for r in rows}
        self.assertEqual(steps, {"CLIP_0026": 2, "CLIP_0055": 2, "CLIP_0025": 1})
        with open(MANIFEST, encoding="utf-8-sig") as fh:
            all_rows = list(csv.DictReader(fh))
        hold = next(r["clip_id"] for r in all_rows if r["dev_split"] == "hold24")
        ds = next(r["clip_id"] for r in all_rows if r["Series_Group_ID"] == "DEMON_SLAYER")
        with self.assertRaisesRegex(ValueError, "hold24|cal32"):
            m.load_sterile_fold0_manifest_rows(MANIFEST, [hold])
        with self.assertRaisesRegex(ValueError, "AKUDAMA_DRIVE"):
            m.load_sterile_fold0_manifest_rows(MANIFEST, [ds])
        with self.assertRaises(ValueError):
            m.load_sterile_fold0_manifest_rows(MANIFEST, ["CLIP_0026"], allowed_clip_ids=["CLIP_0055"])
        # Baris G2 sintetis (FATE_GROUP) harus ditolak sebelum decode
        with tempfile.TemporaryDirectory() as td:
            fake = Path(td) / "m.csv"
            src = [r for r in all_rows if r["clip_id"] == "CLIP_0026"][0]
            g2 = dict(src, clip_id="CLIP_9999", Series_Group_ID="FATE_GROUP")
            with open(fake, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(src.keys()))
                w.writeheader()
                w.writerow(g2)
            with self.assertRaises(ValueError):
                m.load_sterile_fold0_manifest_rows(fake, ["CLIP_9999"])

    def test_06_reference_json_and_parity(self):
        m = self.m
        ref = m.load_and_verify_fold0_reference(FOLD0_JSON)
        self.assertEqual(ref["grid_key"], "lam=3.0|tau=0.1")
        self.assertEqual(ref["checkpoint_sha256_in_json"], CKPT_SHA)
        for cid in ("CLIP_0026", "CLIP_0055", "CLIP_0025"):
            self.assertIn(cid, ref["fold0_by_clip"])
            self.assertIn(cid, ref["base_by_clip"])
        # Angka diagnosis Fold 0 yang dibahas tim harus tetap cocok
        f26 = ref["fold0_by_clip"]["CLIP_0026"]
        self.assertAlmostEqual(f26["delta_lpips_clean"], 0.02698, places=4)
        self.assertAlmostEqual(f26["g_mean"], 0.602, places=3)
        b55, f55 = ref["base_by_clip"]["CLIP_0055"], ref["fold0_by_clip"]["CLIP_0055"]
        self.assertGreater(b55["line_f1_1px"], f55["line_f1_1px"])

        comp_b, comp_f = dict(ref["base_by_clip"]["CLIP_0026"]), dict(f26)
        self.assertTrue(m.verify_clip_metric_parity(comp_b, comp_f, comp_b, f26)["passed"])
        drift = dict(comp_f, g_mean=comp_f["g_mean"] + 2e-4)
        self.assertFalse(m.verify_clip_metric_parity(comp_b, drift, comp_b, f26)["passed"])
        cnt = dict(comp_f, n_damaged=int(comp_f["n_damaged"]) + 1)
        self.assertFalse(m.verify_clip_metric_parity(comp_b, cnt, comp_b, f26)["passed"])
        nanr = dict(comp_f, delta_lpips_clean=float("nan"))
        self.assertFalse(m.verify_clip_metric_parity(comp_b, nanr, comp_b, f26)["passed"])
        self.assertFalse(m.verify_clip_metric_parity(comp_b, comp_f, None, None)["passed"])

    def test_07_checkpoint_sha_and_tamper(self):
        m = self.m
        self.assertEqual(_sha(CKPT), CKPT_SHA)
        model, meta = m.verify_and_load_fold0_checkpoint(CKPT, device="cpu")
        self.assertEqual(meta["checkpoint_sha256"], CKPT_SHA)
        self.assertEqual(meta["pool_name"], "C3")
        self.assertEqual(meta["lambda_clean"], 3.0)
        self.assertFalse(meta["dry_run_mock"])
        self.assertFalse(model.training)
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / CKPT.name
            shutil.copyfile(CKPT, bad)
            with open(bad, "ab") as fh:
                fh.write(b"\x00")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                m.verify_and_load_fold0_checkpoint(bad, device="cpu")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            m.verify_and_load_fold0_checkpoint(CKPT, expected_sha256="0" * 64, device="cpu")


class TestQA30AOutputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = _load_mod()
        rng = np.random.default_rng(30)
        cls.h, cls.w = 1080, 1920
        cls.base = rng.random((cls.h, cls.w, 3), dtype=np.float32)
        cls.pred = rng.random((cls.h, cls.w, 3), dtype=np.float32)
        cls.gt = rng.random((cls.h, cls.w, 3), dtype=np.float32)
        cls.rec_b = {"line_f1_1px": 0.12}
        cls.rec_f = {
            "recovery_all_damaged": 0.01,
            "delta_lpips_clean": 0.0015,
            "delta_lpips_all": -0.0001,
            "line_f1_1px": 0.11,
            "g_mean": 0.18,
            "n_damaged": 10,
            "n_clean": 20,
        }

    def test_08_panel_5760x1080_overlay_confined_and_inputs_untouched(self):
        m = self.m
        b0, p0, g0 = self.base.copy(), self.pred.copy(), self.gt.copy()
        with tempfile.TemporaryDirectory() as td:
            out, wh = m.render_panel_3col_5760x1080(
                self.base, self.pred, self.gt,
                clip_id="CLIP_0026", triplet_id="T", step=2,
                base_rec=self.rec_b, fold0_rec=self.rec_f,
                out_path=Path(td) / "panel.png",
            )
            self.assertEqual(wh, (5760, 1080))
            from PIL import Image

            arr = np.asarray(Image.open(out).convert("RGB"))
            self.assertEqual(arr.shape, (1080, 5760, 3))
            # Overlay hanya di header (<= 38 px); badan gambar identik byte dengan input u8
            for k, src in enumerate((self.base, self.pred, self.gt)):
                body = arr[40:, k * 1920:(k + 1) * 1920]
                np.testing.assert_array_equal(body, m._f32_to_u8(src)[40:])
        # Frame mentah tidak dimutasi
        np.testing.assert_array_equal(self.base, b0)
        np.testing.assert_array_equal(self.pred, p0)
        np.testing.assert_array_equal(self.gt, g0)

    def test_09_recon_gt_vs_demo_2x_nogt_mp4(self):
        m = self.m
        small = lambda a: a[:64, :64]  # noqa: E731
        a, c = small(self.base), small(self.gt)
        with tempfile.TemporaryDirectory() as td:
            rec = m.render_triplet_recon_gt_mp4_pair(
                a, c, small(self.gt), small(self.base), small(self.pred),
                clip_id="CLIP_0026", idx_a=10, idx_b=12, idx_c=14, step=2,
                base_rec=self.rec_b, fold0_rec=self.rec_f,
                out_dir=Path(td), tile_wh=(64, 64), n_cycles=2,
            )
            self.assertTrue(rec["has_gt"])
            self.assertTrue(rec["has_metric_overlay"])
            self.assertEqual(rec["speed_1x"]["n_frames"], 4 * 2 * 2)
            self.assertEqual(rec["speed_1x"]["n_frames"], rec["speed_0p25x"]["n_frames"])
            self.assertAlmostEqual(rec["speed_0p25x"]["duration_sec"] / rec["speed_1x"]["duration_sec"], 4.0)
            self.assertEqual(rec["speed_1x"]["width"], 3 * 64)

            frames = [np.full((64, 64, 3), v, dtype=np.float32) for v in (0.1, 0.4, 0.7, 0.9)]
            calls = []

            def fake_infer(fa, fc, **kw):
                calls.append(kw)
                mid = 0.5 * (fa + fc)
                return mid, mid, np.zeros(fa.shape[:2], np.float32)

            demo = m.render_demo_2x_nogt_mp4_pair(
                [5, 6, 7, 8], frames, clip_id="CLIP_0026", models={}, selector_model=None,
                tau=0.1, device="cpu", out_dir=Path(td), tile_wh=(64, 64),
                decode_backend="test", pair_infer_fn=fake_infer,
            )
            self.assertFalse(demo["has_gt"])
            self.assertFalse(demo["has_metric_overlay"])
            self.assertEqual(demo["n_synthetic_midpoints"], 3)
            self.assertEqual(demo["speed_1x"]["n_frames"], 2 * 4 - 1)
            self.assertEqual(demo["speed_1x"]["width"], 2 * 64)  # tanpa kolom GT
            self.assertEqual(demo["speed_1x"]["fps"], 48.0)
            self.assertEqual(demo["speed_0p25x"]["fps"], 12.0)
            self.assertTrue(all(abs(k["tau"] - 0.1) < 1e-12 for k in calls))
            # Berkas Set A dan Set B terpisah
            names = sorted(p.name for p in Path(td).glob("*.mp4"))
            self.assertEqual(
                names,
                sorted([
                    "triplet_recon_gt_CLIP_0026_1x.mp4", "triplet_recon_gt_CLIP_0026_0p25x.mp4",
                    "demo_2x_nogt_CLIP_0026_1x.mp4", "demo_2x_nogt_CLIP_0026_0p25x.mp4",
                ]),
            )


if __name__ == "__main__":
    unittest.main()
