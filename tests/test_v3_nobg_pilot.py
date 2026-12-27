"""
QA independen (Claude1) untuk scripts/08f_run_v3_nobg_pilot.py (pilot fine-tuning 3-arm v3).
100% CPU & offline: model/DISTS/LPIPS/segmenter/ffprobe di-mock, data sintetis di TemporaryDirectory.
Data riil hanya DIBACA (SHA terkunci + bijeksi _alpha/). Tidak membuka gambar ke konteks LLM.
Jalankan: python -B -m unittest discover -s tests -p "test_v3_nobg_pilot.py" -v
"""

from __future__ import annotations

import ast
import csv
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "08f_run_v3_nobg_pilot.py"
REAL_FILES = {
    "flownet": ROOT / "06_CHECKPOINTS" / "pretrained" / "flownet.pkl",
    "pilot": ROOT / "05_PATCHES_V3_NOBG" / "pilot300_manifest_final.csv",
    "val": ROOT / "05_PATCHES_V3_EVAL" / "val_1080p_v3" / "val_v3_clean_manifest.csv",
}
_BEFORE: dict = {}

_spec = importlib.util.spec_from_file_location("qa_08f_v3_nobg_pilot", SCRIPT)
m = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = m
_spec.loader.exec_module(m)

ANIME = "DEMON_SLAYER"
S = m.PATCH_SIZE


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _dir_state(d: Path):
    if not d.exists():
        return (False, ())
    return (True, tuple(sorted((p.relative_to(d).as_posix(), p.stat().st_size, p.stat().st_mtime_ns)
                               for p in d.rglob("*") if p.is_file())))


def setUpModule():
    _BEFORE["script"] = _sha(SCRIPT)
    _BEFORE["out"] = _dir_state(m.DEFAULT_OUT_DIR)
    _BEFORE["pilot"] = _sha(REAL_FILES["pilot"])


def tearDownModule():
    bad = []
    if _sha(SCRIPT) != _BEFORE["script"]:
        bad.append(str(SCRIPT))
    if _sha(REAL_FILES["pilot"]) != _BEFORE["pilot"]:
        bad.append(str(REAL_FILES["pilot"]))
    if _dir_state(m.DEFAULT_OUT_DIR) != _BEFORE["out"]:
        bad.append(str(m.DEFAULT_OUT_DIR))
    if bad:
        raise AssertionError(f"QA suite memutasi path yang diawasi: {bad}")


# --------------------------------------------------------------------------- fixture sintetis
def _rect_alpha(y0, x0, h=200, w=160, size=S):
    a = np.zeros((size, size), np.uint8)
    a[y0:y0 + h, x0:x0 + w] = 255
    a[y0, x0:x0 + w] = 128  # tepi lembut
    return a


def _write_csv(path: Path, rows, cols=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = cols or list(rows[0])
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def build_root(td: Path, n_trip=4, n_val=6):
    """ROOT sintetis: Train v3 WebP 576, _alpha/ per-frame, _logs, pilot manifest, Val v3 kecil, flownet dummy."""
    rng = np.random.default_rng(0)
    clean = td / m.DEFAULT_CLEAN_V3_REL
    nobg = td / m.DEFAULT_NOBG_V3_REL
    rows = []
    for i in range(n_trip):
        clip = f"CLIP_90{i // 2:02d}"
        tid = f"{clip}_S2_F{i:04d}"
        row = {"triplet_id": tid, "clip_id": clip, "Series_Group_ID": ANIME}
        for j, k in enumerate("ABC"):
            rel = f"train/{ANIME}/{clip}/{tid}_{k}.webp"
            p = clean / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rng.integers(0, 256, (S, S, 3), dtype=np.uint8)).save(p, "WEBP", lossless=True,
                                                                                   quality=0, method=0)
            row[f"rel_{k}"] = rel
            ap = nobg / m.expected_alpha_relpath(row, k)
            ap.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(_rect_alpha(100 + 40 * j, 120 + 30 * j), mode="L").save(ap)  # alpha beda per frame
        params = {"fg": 0.8}
        log = {"per_frame": {"A": {"params": params}, "B": {"params": params},
                             "C": {"params": {"fg": 0.3} if i == 0 else params}}}
        lp = nobg / "_logs" / f"{tid}_cutlog.json"
        lp.parent.mkdir(parents=True, exist_ok=True)
        lp.write_text(json.dumps(log), encoding="utf-8")
        rows.append(row)
    pilot = nobg / "pilot300_manifest_final.csv"
    _write_csv(pilot, rows)

    val_dir = td / m.DEFAULT_VAL_V3_DIR_REL
    vrows = []
    clips_dir = td / "02_CLIPS_APPROVED" / "clips"
    clips_dir.mkdir(parents=True)
    for i in range(n_val):
        clip = ["CLIP_0513", "CLIP_2037", "CLIP_4489"][i % 3]
        tid = f"V{i:03d}"
        r = {"triplet_id": tid, "clip_id": clip, "Series_Group_ID": "CHAINSAW_MAN",
             "core_flow_p50_ab": str(20 + 10 * i), "core_flow_p50_bc": str(20 + 10 * i),
             "step": "1" if i == 0 else "2", "video_path": f"02_CLIPS_APPROVED/clips/{clip}.mp4",
             "idx_A": "10", "idx_B": "11" if i == 0 else "12", "idx_C": "12" if i == 0 else "14"}
        for k in "ABC":
            rel = f"frames/{tid}_{k}.png"
            (val_dir / rel).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rng.integers(0, 256, (64, 96, 3), dtype=np.uint8)).save(val_dir / rel)
            r[f"rel_{k}"] = rel
        (clips_dir / f"{clip}.mp4").write_bytes(b"\0")
        vrows.append(r)
    val = val_dir / "val_v3_clean_manifest.csv"
    _write_csv(val, vrows)
    flow = td / m.DEFAULT_PRETRAINED_REL
    flow.parent.mkdir(parents=True, exist_ok=True)
    flow.write_bytes(b"dummy")
    return {"root": td, "clean": clean, "nobg": nobg, "rows": rows, "pilot": pilot, "val": val,
            "val_rows": vrows, "out": td / "out_pilot"}


class TinyNet(nn.Module):
    def __init__(self, log=None):
        super().__init__()
        torch.manual_seed(0)
        self.conv = nn.Conv2d(6, 3, 1)
        self.log = log

    def forward(self, a, c, t=0.5):
        if self.log is not None:
            self.log.append(round(float(a.double().sum()), 3))
        return torch.sigmoid(self.conv(torch.cat([a, c], 1)))


class FakeDists(nn.Module):
    def forward(self, pred, target, require_grad=True):
        return (pred - target).abs().mean()


def fake_lpips_factory(device):
    return (lambda p, g: (p - g).abs().mean(1, keepdim=True)), []


def fake_dists_eval_factory(device):
    return (lambda p, g: float((p - g).abs().mean())), []


EVEN_PTS = [round(i * 0.04, 6) for i in range(20)]


def pts_probe(p):
    return {"ok": True, "is_cfr": True, "frame_pts": list(EVEN_PTS)}


class FakeSeg:
    def predict_alpha(self, rgb):
        a = np.zeros(rgb.shape[:2], np.float32)
        if int(rgb[0, 0, 0]) % 5:  # sebagian frame tanpa karakter -> Char-ROI NaN
            a[10:40, 20:60] = 1.0
        return a


# --------------------------------------------------------------------------- 1. guardrail & import
class TestGuardrails(unittest.TestCase):
    def test_import_has_no_torch_side_effect_and_no_assert(self):
        code = ("import sys, importlib.util\n"
                f"s = importlib.util.spec_from_file_location('x', r'{SCRIPT}')\n"
                "mod = importlib.util.module_from_spec(s); sys.modules['x'] = mod; s.loader.exec_module(mod)\n"
                "print('HEAVY=' + ','.join(k for k in ('torch', 'lpips', 'onnxruntime') if k in sys.modules))\n")
        r = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        self.assertIn("HEAVY=\n", r.stdout + "\n")
        tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
        self.assertEqual(sum(isinstance(n, ast.Assert) for n in ast.walk(tree)), 0)

    def test_frozen_output_dirs_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            r = Path(td)
            with self.assertRaises(ValueError):
                m.assert_not_frozen_output(r, r)
            for name in m.FROZEN_TOP_DIRS:
                for p in (r / name, r / name / "sub" / "x"):
                    with self.assertRaises(ValueError, msg=str(p)):
                        m.assert_not_frozen_output(r, p)
            ok = m.assert_not_frozen_output(r, r / "08_VISUAL_COMPARISON" / "V3_PILOT_NOBG_FT")
            self.assertEqual(ok.name, "V3_PILOT_NOBG_FT")
        self.assertEqual(m.DEFAULT_OUT_DIR, ROOT / "08_VISUAL_COMPARISON" / "V3_PILOT_NOBG_FT")

    def test_safe_relpath(self):
        for bad in ("", "../x.png", "a/../../x", "/abs/x", "C:/x", "c:\\x", "~/x"):
            with self.assertRaises(ValueError, msg=bad):
                m.resolve_safe_relpath(Path("base"), bad)
        self.assertEqual(m.resolve_safe_relpath(Path("base"), "a\\b.png"), Path("base") / "a" / "b.png")

    def test_verify_sha256(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "f.bin"
            p.write_bytes(b"abc")
            good = hashlib.sha256(b"abc").hexdigest()
            self.assertEqual(m.verify_sha256(p, good.upper(), "f"), good)
            with self.assertRaises(RuntimeError):
                m.verify_sha256(p, "0" * 64, "f")
            self.assertEqual(m.verify_sha256(p, "0" * 64, "f", skip=True), good)
            with self.assertRaises(FileNotFoundError):
                m.verify_sha256(Path(td) / "none", good, "f", skip=True)

    def test_locked_sha_match_real_files_readonly(self):
        self.assertEqual(_sha(REAL_FILES["flownet"]), m.LOCKED_FLOWNET_SHA256)
        self.assertEqual(_sha(REAL_FILES["pilot"]), m.LOCKED_PILOT300_SHA256)
        self.assertEqual(_sha(REAL_FILES["val"]), m.LOCKED_VAL_V3_SHA256)

    def test_real_alpha_bijection_readonly(self):
        rows = m._read_csv(REAL_FILES["pilot"])
        self.assertEqual(len(rows), 300)
        res = m.validate_pilot300_alpha_bijection(rows, ROOT / m.DEFAULT_CLEAN_V3_REL, ROOT / m.DEFAULT_NOBG_V3_REL)
        self.assertEqual((res["n_alpha_files"], res["n_webp_files"], res["bijection_ok"]), (900, 900, True))
        asym = m.detect_asymmetric_edit_triplets(rows, ROOT / m.DEFAULT_NOBG_V3_REL)
        self.assertTrue(0 < len(asym) < 300, len(asym))


# --------------------------------------------------------------------------- 2. bijeksi & data
class TestBijectionAndDataset(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.fx = build_root(Path(self._td.name))

    def tearDown(self):
        self._td.cleanup()

    def _validate(self, rows=None):
        return m.validate_pilot300_alpha_bijection(rows or self.fx["rows"], self.fx["clean"], self.fx["nobg"])

    def test_bijection_ok_and_failures(self):
        self.assertTrue(self._validate()["bijection_ok"])
        with self.assertRaises(ValueError):
            self._validate(self.fx["rows"] + [self.fx["rows"][0]])
        row = self.fx["rows"][1]
        orphan = self.fx["nobg"] / "_alpha" / ANIME / "CLIP_X" / "orphan_alpha_A.png"
        orphan.parent.mkdir(parents=True)
        Image.fromarray(_rect_alpha(0, 0), mode="L").save(orphan)
        with self.assertRaisesRegex(RuntimeError, "orphan"):
            self._validate()
        orphan.unlink()
        ap = self.fx["nobg"] / m.expected_alpha_relpath(row, "B")
        Image.fromarray(np.zeros((S, S), np.uint8), mode="L").save(ap)
        with self.assertRaisesRegex(RuntimeError, "kosong"):
            self._validate()
        Image.fromarray(_rect_alpha(0, 0, size=512), mode="L").save(ap)
        with self.assertRaisesRegex(RuntimeError, "dimensi"):
            self._validate()
        ap.unlink()
        with self.assertRaisesRegex(RuntimeError, "alpha hilang"):
            self._validate()
        Image.fromarray(_rect_alpha(0, 0), mode="L").save(ap)
        (self.fx["clean"] / row["rel_C"]).unlink()
        with self.assertRaisesRegex(RuntimeError, "WebP hilang"):
            self._validate()

    def test_asymmetric_detection(self):
        self.assertEqual(m.detect_asymmetric_edit_triplets(self.fx["rows"], self.fx["nobg"]),
                         {self.fx["rows"][0]["triplet_id"]})

    def test_composite_formula_numpy_and_torch(self):
        rgb = np.full((2, 2, 3), 0.8, np.float32)
        al = np.array([[1.0, 0.0], [0.5, 0.25]], np.float32)[..., None]
        out = m.composite_neutral_gray(rgb, al)
        np.testing.assert_allclose(out[0, 0], 0.8)
        np.testing.assert_allclose(out[0, 1], 127 / 255)
        np.testing.assert_allclose(out[1, 0], 0.5 * 0.8 + 0.5 * 127 / 255, rtol=1e-6)
        t = m.composite_neutral_gray(torch.full((3, 2, 2), 0.8), torch.tensor(al[..., 0])[None])
        np.testing.assert_allclose(t.permute(1, 2, 0).numpy(), out, rtol=1e-6)

    def _items(self, arm, seed=42, epoch=0):
        ds = m.make_v3_pilot_dataset(self.fx["clean"], self.fx["nobg"], self.fx["rows"], arm=arm, seed=seed)
        ds.epoch = epoch
        return [ds[i] for i in range(len(ds))]

    def test_per_frame_alpha_no_double_premul_and_paired_aug(self):
        for epoch in (0, 1, 2):
            full = self._items("ft_fullbg", epoch=epoch)
            cw = self._items("ft_char_weighted", epoch=epoch)
            nobg = self._items("ft_nobg", epoch=epoch)
            for idx, (f, w, n) in enumerate(zip(full, cw, nobg)):
                row = self.fx["rows"][idx]
                aug = m.deterministic_aug_params(42, epoch, idx)
                keys = "CBA" if aug["reverse"] else "ABC"
                for pos in range(3):
                    self.assertTrue(torch.equal(f[pos], w[pos]))  # RGB identik lintas arm
                    raw = np.array(Image.open(self.fx["clean"] / row[f"rel_{keys[pos]}"]).convert("RGB"))
                    al = np.array(Image.open(self.fx["nobg"] / m.expected_alpha_relpath(row, keys[pos])))
                    if aug["vflip"]:
                        raw, al = raw[::-1], al[::-1]
                    if aug["hflip"]:
                        raw, al = raw[:, ::-1], al[:, ::-1]
                    exp_full = torch.from_numpy(raw.copy()).permute(2, 0, 1).float() / 255.0
                    self.assertTrue(torch.allclose(f[pos], exp_full, atol=1e-6))
                    a01 = torch.from_numpy(al.astype(np.float32) / 255.0)[None]
                    exp_nobg = exp_full * a01 + (127 / 255) * (1 - a01)  # alpha frame itu sendiri, tepat 1x
                    self.assertTrue(torch.allclose(n[pos], exp_nobg, atol=1e-6), (idx, pos))
                    if pos == 1:
                        self.assertTrue(torch.allclose(w[3], 1 + 2 * a01, atol=1e-6))  # bobot dari alpha_B
                self.assertTrue(torch.equal(f[3], torch.ones_like(f[3])))
                self.assertTrue(torch.equal(n[3], torch.ones_like(n[3])))
                self.assertEqual(float(f[4]), 0.5)

    def test_aug_params_deterministic(self):
        self.assertEqual(m.deterministic_aug_params(42, 3, 7), m.deterministic_aug_params(42, 3, 7))
        seen = {tuple(m.deterministic_aug_params(42, 0, i).values()) for i in range(64)}
        self.assertGreater(len(seen), 4)
        with self.assertRaises(ValueError):
            m.make_v3_pilot_dataset(self.fx["clean"], self.fx["nobg"], self.fx["rows"], arm="ft_black")


# --------------------------------------------------------------------------- 3. metrik & statistik
class TestMetricsAndStats(unittest.TestCase):
    def _lp(self, p, g):
        return (p - g).abs().mean(1, keepdim=True)

    def test_roi_metrics(self):
        rng = np.random.default_rng(1)
        gt = rng.integers(20, 200, (64, 96, 3), dtype=np.uint8)
        pred = gt.copy()
        pred[:32] += 10  # error hanya di area karakter
        alpha = np.zeros((64, 96), np.float32)
        alpha[:32] = 1.0
        s = m.score_triplet_metrics(pred, gt, alpha, lambda p, g: 0.0, self._lp, torch.device("cpu"))
        self.assertAlmostEqual(s["char_roi_psnr"], 10 * math.log10(255 ** 2 / 100), places=6)
        self.assertEqual(s["bg_roi_psnr"], 100.0)
        self.assertAlmostEqual(s["char_roi_lpips"], 2 * 10 / 255, places=5)  # LPIPS input di [-1,1]
        self.assertAlmostEqual(s["bg_roi_lpips"], 0.0, places=6)
        self.assertAlmostEqual(s["whole_lpips"], 10 / 255, places=5)
        self.assertGreater(s["bg_roi_ssim"], s["char_roi_ssim"])
        same = m.compute_ssim_map_11x11(torch.rand(1, 3, 40, 40), torch.ones(1, 3, 40, 40) * 0.5)
        self.assertEqual(tuple(same.shape), (40, 40))
        x = torch.rand(1, 3, 40, 40)
        self.assertTrue(torch.allclose(m.compute_ssim_map_11x11(x, x), torch.ones(40, 40), atol=1e-4))

    def test_roi_validity_thresholds_give_nan(self):
        gt = np.full((100, 100, 3), 100, np.uint8)
        pred = gt + 5
        tiny = np.zeros((100, 100), np.float32)
        tiny[0, :99] = 1.0  # 0,99% < 1% -> Char-ROI tidak valid
        s = m.score_triplet_metrics(pred, gt, tiny, lambda p, g: 0.1, self._lp, torch.device("cpu"))
        for k in ("char_roi_psnr", "char_roi_ssim", "char_roi_lpips"):
            self.assertTrue(math.isnan(s[k]), k)
        self.assertTrue(math.isfinite(s["whole_psnr"]) and math.isfinite(s["bg_roi_lpips"]))
        full = np.ones((100, 100), np.float32)
        full[:4, :] = 0.0  # BG 4% < 5% -> BG-ROI tidak valid
        s = m.score_triplet_metrics(pred, gt, full, lambda p, g: 0.1, self._lp, torch.device("cpu"))
        for k in ("bg_roi_psnr", "bg_roi_ssim", "bg_roi_lpips"):
            self.assertTrue(math.isnan(s[k]), k)
        self.assertAlmostEqual(s["whole_dists"], 0.1)

    def test_strata_boundaries(self):
        self.assertEqual([m.classify_val_stratum(v) for v in (30.83, 30.84, 45.61, 45.62, float("nan"))],
                         ["LM", "MM", "MM", "HM", "UNKNOWN"])

    def _rows(self, vals, clips):
        return [{"triplet_id": f"t{i}", "clip_id": c, "x": v} for i, (v, c) in enumerate(zip(vals, clips))]

    def test_clip_clustered_bootstrap(self):
        clips = ["c0", "c0", "c0", "c1", "c2", "c2"]
        a = self._rows([1.0, 1.0, 1.0, 1.0, 1.0, float("nan")], clips)
        b = self._rows([0.5] * 6, clips)
        r = m.compute_clip_clustered_paired_bootstrap(a, b, "x", n_bootstrap=200)
        self.assertEqual((r["n_clusters"], r["n_triplets"]), (3, 5))
        self.assertAlmostEqual(r["mean_diff"], 0.5)
        self.assertAlmostEqual(r["ci_lo"], 0.5)
        self.assertTrue(r["significant_95"])
        empty = m.compute_clip_clustered_paired_bootstrap(self._rows([float("nan")], ["c"]),
                                                          self._rows([1.0], ["c"]), "x")
        self.assertEqual(empty["n_clusters"], 0)
        self.assertFalse(empty["significant_95"])

    def test_average_across_seeds_keeps_cluster_count(self):
        clips = ["c0", "c0", "c1"]
        s1 = [dict(r, **{k: 1.0 for k in m.EVAL_METRICS}) for r in self._rows([0, 0, 0], clips)]
        s2 = [dict(r, **{k: 3.0 for k in m.EVAL_METRICS}) for r in self._rows([0, 0, 0], clips)]
        s2[0]["whole_lpips"] = float("nan")
        avg = m.average_rows_across_seeds({42: s1, 1337: s2})
        self.assertEqual(len(avg), 3)
        self.assertEqual(avg[0]["whole_lpips"], 1.0)  # NaN diabaikan, bukan menurunkan rata-rata
        self.assertEqual(avg[1]["whole_lpips"], 2.0)
        base = [dict(r, **{k: 0.0 for k in m.EVAL_METRICS}) for r in self._rows([0, 0, 0], clips)]
        r = m.compute_clip_clustered_paired_bootstrap(avg, base, "whole_psnr", n_bootstrap=50)
        self.assertEqual(r["n_clusters"], 2)  # = jumlah klip unik, bukan n_seed x n_klip

    @staticmethod
    def _paired(seed, char_hi, whole_hi):
        common = {"seed": str(seed), "comparison": "ft_nobg - ft_fullbg", "split": "ALL", "ci_lo": -1.0,
                  "mean_diff": -0.01}
        return [dict(common, metric="char_roi_lpips", ci_hi=char_hi),
                dict(common, metric="whole_lpips", ci_hi=whole_hi)]

    @staticmethod
    def _summary(pre, full):
        rows = [{"arm": "pretrained", "seed": "shared", "split": "ALL", "whole_lpips_mean": pre}]
        rows += [{"arm": "ft_fullbg", "seed": str(s), "split": "ALL", "whole_lpips_mean": full} for s in (42, 1337)]
        return rows

    def test_locked_decision_rule(self):
        d = m.evaluate_locked_decision_rule(self._paired(42, -0.01, 0.001) + self._paired(1337, -0.002, 0.002),
                                            self._summary(0.20, 0.18), [42, 1337])
        self.assertEqual(d["verdict"], "NOBG_WINS_CLEAN")
        # guard absolut gagal (ci_hi > +0.005)
        d = m.evaluate_locked_decision_rule(self._paired(42, -0.01, 0.006) + self._paired(1337, -0.01, 0.0),
                                            self._summary(0.20, 0.18), [42, 1337])
        self.assertEqual(d["verdict"], "NOBG_CHAR_BETTER_BUT_WHOLE_GUARD_FAILED")
        # guard relatif gagal: gain 0.004 -> batas 0.002 < ci_hi 0.003 <= 0.005
        d = m.evaluate_locked_decision_rule(self._paired(42, -0.01, 0.003) + self._paired(1337, -0.01, 0.003),
                                            self._summary(0.184, 0.180), [42, 1337])
        self.assertTrue(d["all_seeds_guard_abs_pass"])
        self.assertFalse(d["all_seeds_guard_rel_pass"])
        self.assertEqual(d["verdict"], "NOBG_CHAR_BETTER_BUT_WHOLE_GUARD_FAILED")
        # fullbg tidak lebih baik dari pretrained -> pass_rel None, hanya guard absolut
        d = m.evaluate_locked_decision_rule(self._paired(42, -0.01, 0.003) + self._paired(1337, -0.01, 0.003),
                                            self._summary(0.18, 0.19), [42, 1337])
        self.assertIsNone(d["all_seeds_guard_rel_pass"])
        self.assertEqual(d["verdict"], "NOBG_WINS_CLEAN")
        # arah tidak konsisten antar seed -> tidak menang
        d = m.evaluate_locked_decision_rule(self._paired(42, -0.01, 0.0) + self._paired(1337, 0.001, 0.0),
                                            self._summary(0.20, 0.18), [42, 1337])
        self.assertEqual(d["verdict"], "NO_CONSISTENT_NOBG_WIN")
        # seed hilang dari tabel paired -> tidak boleh dianggap menang
        d = m.evaluate_locked_decision_rule(self._paired(42, -0.01, 0.0), self._summary(0.2, 0.18), [42, 1337])
        self.assertEqual(d["verdict"], "NO_CONSISTENT_NOBG_WIN")


# --------------------------------------------------------------------------- 4. smoke train -> eval -> resume
class TestSmokePipeline(unittest.TestCase):
    SEEDS = (42, 7)
    KW = dict(epochs=2, batch_size=2)

    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory()
        cls.fx = build_root(Path(cls._td.name))
        cls.logs = {}

        def factory_for(arm_seed_log):
            def model_factory(device):
                log = []
                arm_seed_log.append(log)
                return TinyNet(log)
            return model_factory

        cls.created = []
        cls.train_res = m.run_train(cls.fx["root"], cls.fx["out"], seeds=cls.SEEDS, micro_batch_size=1,
                                    device_arg="cpu", skip_sha_check=True, model_factory=factory_for(cls.created),
                                    dists_factory=lambda d: FakeDists(), **cls.KW)

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def _train(self, **kw):
        args = dict(seeds=self.SEEDS, micro_batch_size=1, device_arg="cpu", skip_sha_check=True,
                    model_factory=lambda d: TinyNet(), dists_factory=lambda d: FakeDists(), **self.KW)
        args.update(kw)
        return m.run_train(self.fx["root"], self.fx["out"], **args)

    def test_1_train_outputs_and_ema_counts(self):
        total = 2 * math.ceil(4 / 2)
        self.assertEqual(len(self.train_res), 6)
        for key, r in self.train_res.items():
            self.assertEqual(r["status"], "trained", key)
            self.assertEqual((r["total_steps"], r["ema_updates"]), (total, total))
            blob = torch.load(r["checkpoint"], map_location="cpu", weights_only=True)
            self.assertTrue(r["checkpoint"].endswith(f"ema_step{total}.pt"))
            self.assertEqual(blob["signature"]["arch"], "IFNet_HDv3_pure_scale1.0_block2to4")
            self.assertEqual((blob["signature"]["patch_size"], blob["signature"]["ema_decay"],
                              blob["signature"]["ema_tau"]), (576, 0.99, 0.0))
            self.assertEqual(len(blob["history"]), 2)
            for h in blob["history"]:
                self.assertTrue(all(math.isfinite(float(h[k])) for k in ("loss_charb", "loss_lap", "loss_dists")))

    def test_2_paired_inputs_identical_across_arms(self):
        # urutan run: seed -> arm (TRAIN_ARMS); 4 forward/epoch x 2 epoch per run (micro-batch 1)
        logs = {(s, a): self.created[i * 3 + j] for i, s in enumerate(self.SEEDS) for j, a in enumerate(m.TRAIN_ARMS)}
        for s in self.SEEDS:
            self.assertEqual(len(logs[(s, "ft_fullbg")]), 8)
            self.assertEqual(logs[(s, "ft_fullbg")], logs[(s, "ft_char_weighted")])
            self.assertNotEqual(logs[(s, "ft_fullbg")], logs[(s, "ft_nobg")])  # nobg memang dikomposit
        self.assertNotEqual(logs[(42, "ft_fullbg")], logs[(7, "ft_fullbg")])

    def test_3_resume_skip_and_signature_mismatch(self):
        res = self._train()
        self.assertTrue(all(r["status"] == "skipped_resume" for r in res.values()))
        with self.assertRaises(ValueError):
            self._train(lr_flow=1e-4)

    def test_4_resume_from_last_state_preserves_ema_updates(self):
        out = Path(self._td.name) / "out_resume"
        kw = dict(arms=("ft_fullbg",), seeds=(42,))
        first = m.run_train(self.fx["root"], out, micro_batch_size=2, device_arg="cpu", skip_sha_check=True,
                            model_factory=lambda d: TinyNet(), dists_factory=lambda d: FakeDists(), **kw, **self.KW)
        ck = Path(first["ft_fullbg/seed_42"]["checkpoint"])
        sha_first = _sha(ck)
        ck.unlink()
        again = m.run_train(self.fx["root"], out, micro_batch_size=2, device_arg="cpu", skip_sha_check=True,
                            model_factory=lambda d: TinyNet(), dists_factory=lambda d: FakeDists(), **kw, **self.KW)
        r = again["ft_fullbg/seed_42"]
        self.assertEqual((r["status"], r["ema_updates"]), ("trained", 4))
        b0 = torch.load(ck, map_location="cpu", weights_only=True)
        self.assertEqual(b0["ema_updates"], 4)
        self.assertTrue(sha_first)

    def test_4a_resume_rejects_final_ckpt_with_wrong_step_count(self):
        out = Path(self._td.name) / "out_badfinal"
        kw = dict(arms=("ft_fullbg",), seeds=(42,), micro_batch_size=2, device_arg="cpu", skip_sha_check=True,
                  model_factory=lambda d: TinyNet(), dists_factory=lambda d: FakeDists(), **self.KW)
        r = m.run_train(self.fx["root"], out, **kw)["ft_fullbg/seed_42"]
        ck = Path(r["checkpoint"])
        for key in ("optimizer_steps", "ema_updates"):
            blob = torch.load(ck, map_location="cpu", weights_only=True)
            good = blob[key]
            blob[key] = good - 1
            torch.save(blob, ck)
            with self.assertRaises(ValueError, msg=key):
                m.run_train(self.fx["root"], out, **kw)
            blob[key] = good
            torch.save(blob, ck)
        self.assertEqual(m.run_train(self.fx["root"], out, **kw)["ft_fullbg/seed_42"]["status"], "skipped_resume")

    def test_4c_sensitivity_run_isolated_same_budget_and_resolved(self):
        out = Path(self._td.name) / "out_sym"
        main_state = _dir_state(self.fx["out"] / "checkpoints")
        kw = dict(seeds=(42,), micro_batch_size=2, device_arg="cpu", skip_sha_check=True,
                  model_factory=lambda d: TinyNet(), dists_factory=lambda d: FakeDists(), **self.KW)
        res = m.run_train(self.fx["root"], out, exclude_asymmetric_edits=True, **kw)
        self.assertEqual(set(res), {f"{a}/seed_42" for a in m.TRAIN_ARMS})
        for key, r in res.items():
            # anggaran update sama dengan run penuh (4 = 2 epoch x ceil(4/2)) walau subset 3 triplet
            self.assertEqual((r["total_steps"], r["ema_updates"]), (4, 4), key)
            self.assertIn("checkpoints_sym", Path(r["checkpoint"]).parts)
            sig = torch.load(r["checkpoint"], map_location="cpu", weights_only=True)["signature"]
            self.assertEqual((sig["n_train"], sig["exclude_asymmetric_edits"]), (3, True))  # A & B di subset sama
        self.assertFalse((out / "checkpoints").exists())
        self.assertEqual(_dir_state(self.fx["out"] / "checkpoints"), main_state)
        # resolusi checkpoint lewat train_summary.json, bukan menebak nama dari jumlah baris
        ts = json.loads((out / "checkpoints_sym" / "train_summary.json").read_text(encoding="utf-8"))
        alt = out / "checkpoints_sym" / "ft_nobg" / "seed_42" / "renamed.pt"
        Path(ts["ft_nobg/seed_42"]["checkpoint"]).replace(alt)
        ts["ft_nobg/seed_42"]["checkpoint"] = str(alt)
        (out / "checkpoints_sym" / "train_summary.json").write_text(json.dumps(ts), encoding="utf-8")
        self.assertEqual(m._resolve_checkpoint_path(out / "checkpoints_sym", "ft_nobg", 42, 999), alt)
        self.assertEqual(m._resolve_checkpoint_path(out / "checkpoints_sym", "ft_fullbg", 7, 750),
                         out / "checkpoints_sym" / "ft_fullbg" / "seed_7" / "ema_step750.pt")
        m.run_prep_val_alpha(self.fx["root"], out, skip_sha_check=True, segmenter_factory=FakeSeg,
                             ffprobe_fn=pts_probe)
        seen = []

        def infer_factory(arm, ckpt, device):
            seen.append((arm, None if ckpt is None else Path(ckpt)))
            if ckpt is not None and not Path(ckpt).is_file():
                raise FileNotFoundError(ckpt)
            return (lambda a, c, t: ((a.astype(np.int16) + c) // 2).astype(np.uint8)), []

        m.run_eval(self.fx["root"], out, seeds=(42,), n_bootstrap=20, device_arg="cpu", skip_sha_check=True,
                   exclude_asymmetric_edits=True, infer_factory=infer_factory,
                   dists_factory=fake_dists_eval_factory, lpips_factory=fake_lpips_factory, **self.KW)
        ck = dict(seen)
        self.assertEqual(ck["ft_nobg"], alt)
        self.assertTrue(all("checkpoints_sym" in p.parts for a, p in seen if a != "pretrained"))
        self.assertTrue((out / "eval_sym" / "eval_summary.json").is_file())
        self.assertFalse((out / "eval").exists())
        self.assertTrue(any(out.rglob("LAPORAN_PILOT_V3_NOBG_SYM.md")))
        self.assertFalse(any(out.rglob("LAPORAN_PILOT_V3_NOBG.md")))

    def test_4b_fp16_overflow_skips_do_not_count(self):
        """Regresi Codex #1: GradScaler palsu melewatkan tiap batch ke-3 (overflow) -> step aktual tetap = total."""
        from unittest import mock

        def make_scaler(skip_every):
            class FakeScaler:
                def __init__(self, *a, **k):
                    self.scale_v, self.n = 1024.0, 0

                def is_enabled(self):
                    return True

                def scale(self, loss):
                    return loss

                def unscale_(self, opt):
                    pass

                def get_scale(self):
                    return self.scale_v

                def step(self, opt):
                    self.n += 1
                    self.skip = skip_every and (self.n % skip_every == 0 or skip_every == 1)
                    if not self.skip:
                        opt.step()

                def update(self):
                    if self.skip:
                        self.scale_v *= 0.5

                def state_dict(self):
                    return {"scale": self.scale_v}

                def load_state_dict(self, sd):
                    self.scale_v = sd["scale"]
            return FakeScaler

        kw = dict(arms=("ft_fullbg",), seeds=(42,), micro_batch_size=2, device_arg="cpu", skip_sha_check=True,
                  model_factory=lambda d: TinyNet(), dists_factory=lambda d: FakeDists(), **self.KW)
        with mock.patch.object(torch.amp, "GradScaler", make_scaler(3)):
            r = m.run_train(self.fx["root"], Path(self._td.name) / "out_fp16", **kw)["ft_fullbg/seed_42"]
        self.assertEqual((r["status"], r["total_steps"], r["ema_updates"]), ("trained", 4, 4))
        blob = torch.load(r["checkpoint"], map_location="cpu", weights_only=True)
        self.assertEqual(blob["optimizer_steps"] if "optimizer_steps" in blob else blob["ema_updates"], 4)
        hist = blob["history"]
        self.assertGreater(sum(int(h.get("skipped_overflow_steps", h.get("skip_ovf", 0)) or 0) for h in hist), 0,
                           hist)
        with mock.patch.object(torch.amp, "GradScaler", make_scaler(1)):  # overflow terus -> batas aman
            with self.assertRaises(RuntimeError):
                m.run_train(self.fx["root"], Path(self._td.name) / "out_fp16_inf", **kw)

    def test_5_prep_eval_and_resume(self):
        summ = m.run_prep_val_alpha(self.fx["root"], self.fx["out"], skip_sha_check=True,
                                    segmenter_factory=FakeSeg, ffprobe_fn=pts_probe)
        self.assertEqual((summ["val_n_triplets"], summ["cfr_summary"]["n_cfr"]), (6, 3))
        self.assertLessEqual(summ["n_char_valid"], 6)
        am = m._read_csv(self.fx["out"] / "prep" / "val_alpha_manifest.csv")
        self.assertEqual({r["t_source"] for r in am}, {"pts"})
        self.assertTrue(all(abs(float(r["t_pts"]) - 0.5) < 1e-9 for r in am))
        calls, t_seen = [], []

        def infer_factory(arm, ckpt, device):
            calls.append((arm, ckpt))
            if arm != "pretrained" and not Path(ckpt).is_file():
                raise FileNotFoundError(ckpt)
            off = {"pretrained": 0, "ft_nobg": 3, "ft_fullbg": 6, "ft_char_weighted": 9}[arm]

            def fn(a, c, t):
                t_seen.append(t)
                return np.clip((a.astype(np.int16) + c) // 2 + off, 0, 255).astype(np.uint8)
            return fn, []

        kw = dict(seeds=self.SEEDS, n_bootstrap=100, device_arg="cpu", skip_sha_check=True,
                  infer_factory=infer_factory, dists_factory=fake_dists_eval_factory,
                  lpips_factory=fake_lpips_factory, **self.KW)
        ev = m.run_eval(self.fx["root"], self.fx["out"], **kw)
        self.assertTrue(t_seen and all(abs(t - 0.5) < 1e-9 for t in t_seen))
        self.assertEqual(sum(a == "pretrained" for a, _ in calls), 1)  # pretrained dievaluasi 1x
        self.assertEqual(len(calls), 1 + 3 * len(self.SEEDS))
        self.assertEqual((ev["n_val_triplets"], ev["n_val_unique_clips"]), (6, 3))
        self.assertIn(ev["decision_rule"]["verdict"],
                      {"NOBG_WINS_CLEAN", "NOBG_CHAR_BETTER_BUT_WHOLE_GUARD_FAILED", "NO_CONSISTENT_NOBG_WIN"})
        ed = self.fx["out"] / "eval"
        for name in ("eval_per_triplet.csv", "eval_summary.csv", "paired_bootstrap_ci.csv", "eval_summary.json"):
            self.assertTrue((ed / name).is_file(), name)
        self.assertTrue((self.fx["out"] / "LAPORAN_PILOT_V3_NOBG.md").is_file()
                        or any(self.fx["out"].rglob("LAPORAN_PILOT_V3_NOBG.md")))
        paired = m._read_csv(ed / "paired_bootstrap_ci.csv")
        self.assertTrue({r["seed"] for r in paired} >= {"42", "7", "mean_across_seeds"})
        self.assertTrue(all(int(r["n_clusters"]) <= 3 for r in paired))
        self.assertTrue(all(int(r["n_triplets"]) <= 6 for r in paired))
        nobg_vs_full = [r for r in paired if r["comparison"] == "ft_nobg - ft_fullbg" and r["split"] == "ALL"
                        and r["metric"] == "whole_psnr"]
        self.assertEqual(len(nobg_vs_full), 3)
        summary = m._read_csv(ed / "eval_summary.csv")
        self.assertEqual(sum(r["arm"] == "pretrained" and r["split"] == "ALL" for r in summary), 1)
        n_before = len(calls)
        m.run_eval(self.fx["root"], self.fx["out"], **kw)
        self.assertEqual(len(calls), n_before)  # --resume memakai cache per (arm, seed)

        # Regresi Codex #2a: checkpoint berubah -> hanya (arm, seed) itu yang dihitung ulang
        ck = self.fx["out"] / "checkpoints" / "ft_nobg" / "seed_42" / "ema_step4.pt"
        blob = torch.load(ck, map_location="cpu", weights_only=True)
        blob["qa_tamper"] = 1
        torch.save(blob, ck)
        m.run_eval(self.fx["root"], self.fx["out"], **kw)
        new = calls[n_before:]
        self.assertEqual([(a, Path(c).parent.name) for a, c in new], [("ft_nobg", "seed_42")])
        # Regresi Codex (audit ulang #1): isi PNG alpha_B berubah, CSV tetap -> semua dihitung ulang
        amp = self.fx["out"] / "prep" / "val_alpha_manifest.csv"
        csv_sha = _sha(amp)
        first = m._read_csv(amp)[0]
        png = self.fx["out"] / "prep" / first["alpha_B_rel"]
        arr = np.array(Image.open(png))
        arr[0, 0] = 255 - arr[0, 0]
        Image.fromarray(arr, mode="L").save(png)
        self.assertEqual(_sha(amp), csv_sha)
        n_png = len(calls)
        m.run_eval(self.fx["root"], self.fx["out"], **kw)
        self.assertEqual(len(calls) - n_png, 1 + 3 * len(self.SEEDS))
        ovf = json.loads((self.fx["out"] / "eval" / "eval_summary.json").read_text(encoding="utf-8"))
        ovf = ovf["train_overflow_summary"]
        self.assertEqual(len(ovf), 3 * len(self.SEEDS))
        self.assertTrue(all(r["skipped_overflow_steps"] == 0 and r["optimizer_steps"] == 4 for r in ovf), ovf)
        # Regresi Codex #2b: cache alpha Val berubah -> semua (arm, seed) dihitung ulang
        amp = self.fx["out"] / "prep" / "val_alpha_manifest.csv"
        rows = m._read_csv(amp)
        rows[0]["char_frac"] = "0.123456"
        _write_csv(amp, rows)
        n_mid = len(calls)
        m.run_eval(self.fx["root"], self.fx["out"], **kw)
        self.assertEqual(len(calls) - n_mid, 1 + 3 * len(self.SEEDS))

    def test_5b_t_from_pts_and_nonCFR_hard_fail(self):
        out = Path(self._td.name) / "out_pts"
        uneven = [i * 0.04 for i in range(20)]
        uneven[11] = 0.43  # B lebih dekat ke C pada triplet step-1 (V000: idx 10,11,12)
        m.run_prep_val_alpha(self.fx["root"], out, skip_sha_check=True, segmenter_factory=FakeSeg,
                             ffprobe_fn=lambda p: {"ok": True, "is_cfr": False, "frame_pts": uneven})
        am = {r["triplet_id"]: r for r in m._read_csv(out / "prep" / "val_alpha_manifest.csv")}
        self.assertEqual(am["V000"]["t_source"], "pts")
        self.assertAlmostEqual(float(am["V000"]["t_pts"]), (0.43 - 0.40) / (0.48 - 0.40), places=8)
        # Regresi Codex #3: t_pts non-0.5 diteruskan apa adanya ke infer_fn
        t_by_call = []

        def infer_factory(arm, ckpt, device):
            return (lambda a, c, t: (t_by_call.append(t), ((a.astype(np.int16) + c) // 2).astype(np.uint8))[1]), []

        m.run_eval(self.fx["root"], out, arms=("pretrained",), seeds=(42,), n_bootstrap=20, device_arg="cpu",
                   skip_sha_check=True, infer_factory=infer_factory, dists_factory=fake_dists_eval_factory,
                   lpips_factory=fake_lpips_factory, **self.KW)
        self.assertEqual(len(t_by_call), 6)
        self.assertAlmostEqual(t_by_call[0], 0.375, places=8)
        self.assertTrue(all(0.0 < t < 1.0 for t in t_by_call))
        # t_pts rusak di cache alpha -> eval gagal keras, tidak jatuh diam-diam ke 0.5
        amp = out / "prep" / "val_alpha_manifest.csv"
        rows = m._read_csv(amp)
        rows[2]["t_pts"] = "1.5"
        _write_csv(amp, rows)
        with self.assertRaises(RuntimeError):
            m.run_eval(self.fx["root"], out, arms=("pretrained",), seeds=(42,), n_bootstrap=20, device_arg="cpu",
                       skip_sha_check=True, infer_factory=infer_factory, dists_factory=fake_dists_eval_factory,
                       lpips_factory=fake_lpips_factory, resume=False, **self.KW)
        with self.assertRaises(RuntimeError):
            m.run_prep_val_alpha(self.fx["root"], Path(self._td.name) / "out_vfr", skip_sha_check=True,
                                 segmenter_factory=FakeSeg, ffprobe_fn=lambda p: {"ok": True, "is_cfr": False})
        # Regresi Codex (audit ulang #3): r_frame_rate==avg_frame_rate (is_cfr=True) tanpa PTS bukan bukti -> gagal
        with self.assertRaises(RuntimeError):
            m.run_prep_val_alpha(self.fx["root"], Path(self._td.name) / "out_cfr_nopts", skip_sha_check=True,
                                 segmenter_factory=FakeSeg, ffprobe_fn=lambda p: {"ok": True, "is_cfr": True})
        # PTS tidak monoton di A/B/C -> gagal
        bad = list(EVEN_PTS)
        bad[12] = bad[10]
        with self.assertRaises(RuntimeError):
            m.run_prep_val_alpha(self.fx["root"], Path(self._td.name) / "out_badpts", skip_sha_check=True,
                                 segmenter_factory=FakeSeg,
                                 ffprobe_fn=lambda p: {"ok": True, "is_cfr": True, "frame_pts": bad})

    def test_6_eval_requires_prep(self):
        with self.assertRaises(FileNotFoundError):
            m.run_eval(self.fx["root"], Path(self._td.name) / "out_noprep", seeds=(42,), device_arg="cpu",
                       skip_sha_check=True, infer_factory=lambda *a: (None, []),
                       dists_factory=fake_dists_eval_factory, lpips_factory=fake_lpips_factory, **self.KW)

    def test_7_train_rejects_frozen_out_and_unknown_arm(self):
        with self.assertRaises(ValueError):
            self._train(arms=("ft_black",), seeds=(42,))
        with self.assertRaises(ValueError):
            m.run_train(self.fx["root"], self.fx["root"] / m.DEFAULT_NOBG_V3_REL / "x", skip_sha_check=True)

    def test_8_render_5panel_extra_video_and_resume(self):
        """Render 5-panel (Original 24 fps hold + 4 arm) + --extra-video + --only-extra-videos + --resume."""
        self._train(seeds=(42,))
        extra_mp4 = self.fx["root"] / "custom_demo.mp4"
        extra_mp4.write_bytes(b"fake-mp4-bytes")

        encoded_calls = []

        def fake_decode(vpath, n_src):
            return [np.full((64, 96, 3), 20 * (i + 1), dtype=np.uint8) for i in range(4)]

        def fake_infer_factory(arm, ckpt, device):
            val = {"pretrained": 40, "ft_nobg": 90, "ft_fullbg": 140, "ft_char_weighted": 190}[arm]
            return (lambda a, c, t, v=val: np.full_like(a, v)), []

        def fake_encode(frames, out_mp4, fps_v, crf_v):
            encoded_calls.append((len(frames), frames[0].shape, out_mp4.name, fps_v))
            out_mp4.write_bytes(b"encoded")
            return out_mp4

        res = m.run_render(
            self.fx["root"],
            self.fx["out"],
            demo_seed=42,
            epochs=2,
            batch_size=2,
            max_frames=0,
            include_original=True,
            extra_videos=[extra_mp4],
            only_extra_videos=True,
            resume=True,
            device_arg="cpu",
            skip_sha_check=True,
            infer_factory=fake_infer_factory,
            encode_fn=fake_encode,
            decode_fn=fake_decode,
        )
        self.assertEqual(res["layout"], "5panel")
        self.assertEqual(len(res["clips"]), 1)
        self.assertEqual(len(encoded_calls), 1)
        n_frames, shape, fname, fps_v = encoded_calls[0]
        self.assertEqual(n_frames, 7)  # 4 src frames -> 2*4 - 1 = 7 output frames
        self.assertEqual(shape, (720, 1920, 3))  # 3x2 grid of 640x360 equal tiles
        self.assertIn("5panel", fname)
        self.assertTrue(Path(res["clips"][0]["panel_png"]).is_file())

        # --resume skips already rendered 5panel mp4+png
        res2 = m.run_render(
            self.fx["root"],
            self.fx["out"],
            demo_seed=42,
            epochs=2,
            batch_size=2,
            max_frames=0,
            include_original=True,
            extra_videos=[extra_mp4],
            only_extra_videos=True,
            resume=True,
            device_arg="cpu",
            skip_sha_check=True,
            infer_factory=fake_infer_factory,
            encode_fn=fake_encode,
            decode_fn=fake_decode,
        )
        self.assertEqual(len(encoded_calls), 1)
        self.assertEqual(res2["clips"][0]["mp4"], res["clips"][0]["mp4"])

    def test_9_render_3x_slowmo_and_resume(self):
        """Render 3x VFI (t=1/3, 2/3) + --slow-fps dalam 1x inferensi + validasi argumen & --resume."""
        self._train(seeds=(42,))
        extra_mp4 = self.fx["root"] / "custom_3x.mp4"
        extra_mp4.write_bytes(b"fake-mp4-bytes")

        encoded_calls = []
        t_seen = []

        def fake_decode(vpath, n_src):
            return [np.full((64, 96, 3), 25 * (i + 1), dtype=np.uint8) for i in range(4)]

        def fake_infer_factory(arm, ckpt, device):
            val = {"pretrained": 40, "ft_nobg": 90, "ft_fullbg": 140, "ft_char_weighted": 190}[arm]

            def fn(a, c, t, v=val):
                t_seen.append(float(t))
                return np.full_like(a, v)

            return fn, []

        def fake_encode(frames, out_mp4, fps_v, crf_v):
            encoded_calls.append((len(frames), frames[0].shape, out_mp4.name, int(fps_v)))
            out_mp4.write_bytes(b"encoded")
            return out_mp4

        kw = dict(
            demo_seed=42,
            epochs=2,
            batch_size=2,
            max_frames=0,
            fps=72,
            multi=3,
            slow_fps=24,
            include_original=True,
            extra_videos=[extra_mp4],
            only_extra_videos=True,
            resume=True,
            device_arg="cpu",
            skip_sha_check=True,
            infer_factory=fake_infer_factory,
            encode_fn=fake_encode,
            decode_fn=fake_decode,
        )
        res = m.run_render(self.fx["root"], self.fx["out"], **kw)
        self.assertEqual((res["layout"], res["multi"], res["fps"], res["slow_fps"]), ("5panel", 3, 72, 24))
        self.assertEqual(len(t_seen), 4 * 3 * 2)  # 4 arm * (4-1) pasangan * 2 frame tengah
        self.assertEqual({round(t, 6) for t in t_seen}, {round(1.0 / 3.0, 6), round(2.0 / 3.0, 6)})
        self.assertEqual(len(encoded_calls), 2)
        self.assertEqual(encoded_calls[0][0], 10)  # 3*(4-1)+1 = 10 frame
        self.assertEqual(encoded_calls[0][1], (720, 1920, 3))
        self.assertEqual((encoded_calls[0][3], encoded_calls[1][3]), (72, 24))
        self.assertIn("_3x_5panel_72fps.mp4", encoded_calls[0][2])
        self.assertIn("_3x_5panel_slow24fps.mp4", encoded_calls[1][2])
        self.assertTrue(Path(res["clips"][0]["panel_png"]).is_file())
        self.assertIn("_3x_", Path(res["clips"][0]["panel_png"]).name)
        self.assertTrue((self.fx["out"] / "render" / "render_manifest_3x_5panel.json").is_file())

        # --resume melewati bila kedua MP4 + PNG sudah lengkap
        n_t_before = len(t_seen)
        m.run_render(self.fx["root"], self.fx["out"], **kw)
        self.assertEqual((len(encoded_calls), len(t_seen)), (2, n_t_before))

        # Jika slow_mp4 terhapus, --resume tidak boleh melewatkan klip
        Path(res["clips"][0]["slow_mp4"]).unlink()
        m.run_render(self.fx["root"], self.fx["out"], **kw)
        self.assertEqual(len(encoded_calls), 4)
        self.assertTrue(Path(res["clips"][0]["slow_mp4"]).is_file())

        # Validasi argumen tidak valid
        with self.assertRaises(ValueError):
            m.run_render(self.fx["root"], self.fx["out"], **{**kw, "multi": 1})
        with self.assertRaises(ValueError):
            m.run_render(self.fx["root"], self.fx["out"], **{**kw, "slow_fps": -1})


if __name__ == "__main__":
    unittest.main()
