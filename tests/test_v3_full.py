"""QA independen untuk `scripts/08g_train_v3_full.py` (Train v3 penuh + screening lambda_dists).

CPU-only, semua model berat di-mock (TinyNet/FakeDists/fake LPIPS), fixture sintetis di TemporaryDirectory.
Tidak menulis ke data nyata; guard modul memastikan 08f/08g/manifest nyata/folder pilot tidak berubah.
Jalankan:  python -B -m unittest discover -s tests -p "test_v3_full.py" -v
"""
from __future__ import annotations

import ast
import csv
import hashlib
import importlib.util
import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "08g_train_v3_full.py"
SCRIPT_08F = ROOT / "scripts" / "08f_run_v3_nobg_pilot.py"
PILOT_DIR = ROOT / "08_VISUAL_COMPARISON" / "V3_PILOT_NOBG_FT"
REAL_OUT = ROOT / "08_VISUAL_COMPARISON" / "V3_FULL_LAMBDA_ABLATION"

sys.dont_write_bytecode = True
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("qa_08g_v3_full", SCRIPT)
g = importlib.util.module_from_spec(_spec)
sys.modules["qa_08g_v3_full"] = g
_spec.loader.exec_module(g)
m = g._lib08f()

REAL_FILES = {
    "08f": SCRIPT_08F,
    "08g": SCRIPT,
    "train_manifest": ROOT / g.DEFAULT_TRAIN_V3_MANIFEST_REL,
    "val_manifest": ROOT / g.DEFAULT_VAL_V3_MANIFEST_REL,
}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "MISSING"


def _dir_state(d: Path):
    if not d.exists():
        return None
    return sorted((str(p.relative_to(d)), p.stat().st_size, p.stat().st_mtime_ns) for p in d.rglob("*") if p.is_file())


_SNAP = {}


def setUpModule():
    _SNAP["files"] = {k: _sha(p) for k, p in REAL_FILES.items()}
    _SNAP["pilot"] = _dir_state(PILOT_DIR)
    _SNAP["real_out_exists"] = REAL_OUT.exists()


def tearDownModule():
    now = {k: _sha(p) for k, p in REAL_FILES.items()}
    problems = [k for k in now if now[k] != _SNAP["files"][k]]
    if _dir_state(PILOT_DIR) != _SNAP["pilot"]:
        problems.append("V3_PILOT_NOBG_FT berubah")
    if REAL_OUT.exists() != _SNAP["real_out_exists"]:
        problems.append("V3_FULL_LAMBDA_ABLATION nyata dibuat/dihapus oleh test")
    if problems:
        raise AssertionError(f"QA memutasi file nyata: {problems}")


# --------------------------------------------------------------------------- fixture & mock
def _write_csv(path: Path, rows, cols=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = cols or list(rows[0])
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _read_csv(path: Path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


T_PTS = [0.5, 0.375, 0.5, 0.5, 0.625, 0.5]


def build_full_root(td: Path, n_train=6, n_val=6):
    rng = np.random.default_rng(0)
    train_p = td / g.DEFAULT_TRAIN_V3_MANIFEST_REL
    rows = []
    for i in range(n_train):
        clip = f"CLIP_80{i // 2:02d}"
        tid = f"{clip}_S2_F{i:04d}"
        r = {"triplet_id": tid, "clip_id": clip, "Series_Group_ID": "DEMON_SLAYER"}
        for k in "ABC":
            rel = f"train/DEMON_SLAYER/{clip}/{tid}_{k}.png"
            (train_p.parent / rel).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)).save(train_p.parent / rel)
            r[f"rel_{k}"] = rel
        rows.append(r)
    _write_csv(train_p, rows)

    val_p = td / g.DEFAULT_VAL_V3_MANIFEST_REL
    prep = td / "prep_sintetis"
    vrows, arows = [], []
    for i in range(n_val):
        clip = ["CLIP_0513", "CLIP_2037", "CLIP_4489"][i % 3]
        tid = f"V{i:03d}"
        r = {"triplet_id": tid, "clip_id": clip, "Series_Group_ID": "CHAINSAW_MAN",
             "core_flow_p50_ab": str(1 + 10 * i), "core_flow_p50_bc": str(1 + 10 * i),
             "step": "1" if i == 0 else "2"}
        for k in "ABC":
            rel = f"frames/{tid}_{k}.png"
            (val_p.parent / rel).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rng.integers(0, 256, (64, 96, 3), dtype=np.uint8)).save(val_p.parent / rel)
            r[f"rel_{k}"] = rel
        vrows.append(r)
        a = np.zeros((64, 96), np.uint8)
        if i % 2 == 0:
            a[10:50, 20:70] = 255
        arel = f"alpha_B/{tid}.png"
        (prep / arel).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(a, mode="L").save(prep / arel)
        arows.append({"triplet_id": tid, "alpha_B_rel": arel, "t_pts": str(T_PTS[i]), "t_source": "pts"})
    _write_csv(val_p, vrows)
    _write_csv(prep / "val_alpha_manifest.csv", arows)

    flow = td / g.DEFAULT_PRETRAINED_REL
    flow.parent.mkdir(parents=True, exist_ok=True)
    flow.write_bytes(b"dummy-flownet")
    return {"root": td, "train": train_p, "val": val_p, "prep": prep, "flow": flow,
            "out": td / g.DEFAULT_OUT_DIR_REL, "rows": rows}


class TinyNet(nn.Module):
    def __init__(self, log=None):
        super().__init__()
        torch.manual_seed(0)
        self.conv = nn.Conv2d(6, 3, 1)
        self.log = log

    def forward(self, a, c, t=0.5):
        if self.log is not None:
            self.log.append(round(float(a.double().sum() + 7 * c.double().sum()), 3))
        return torch.sigmoid(self.conv(torch.cat([a, c], 1)))


class FakeDists(nn.Module):
    def forward(self, pred, target, require_grad=True):
        return (pred - target).abs().mean()


def fake_lpips_factory(device):
    return (lambda p, q: (p - q).abs().mean(1, keepdim=True)), []


def fake_dists_eval_factory(device):
    return (lambda p, q: float((p - q).abs().mean())), []


OFFSETS = {"pretrained": 0, "lam0p5": 3, "lam0p1": 5, "lam0p0": 6}


def make_infer_factory(calls, t_seen=None):
    def factory(arm, ckpt, device):
        calls.append((arm, None if ckpt is None else Path(ckpt)))
        if arm != "pretrained" and not Path(ckpt).is_file():
            raise FileNotFoundError(ckpt)
        off = OFFSETS.get(arm.split("_ep")[0], 1)

        def fn(a, c, t):
            if t_seen is not None:
                t_seen.append(float(t))
            return np.clip((a.astype(np.int16) + c) // 2 + off, 0, 255).astype(np.uint8)

        return fn, []

    return factory


def train_kw(fx, **extra):
    kw = dict(skip_sha_check=True, device_arg="cpu", pretrained_path=fx["flow"], train_manifest_path=fx["train"],
              model_factory=lambda d: TinyNet(), dists_factory=lambda d: FakeDists(), epochs=2, batch_size=4,
              micro_batch_size=2)
    kw.update(extra)
    return kw


def eval_kw(fx, calls, **extra):
    kw = dict(skip_sha_check=True, device_arg="cpu", pretrained_path=fx["flow"], train_manifest_path=fx["train"],
              val_manifest_path=fx["val"], val_prep_dir=fx["prep"], pretrained_cache_dir=fx["root"] / "no_ext_cache",
              epochs=2, batch_size=4, n_bootstrap=20, infer_factory=make_infer_factory(calls),
              dists_factory=fake_dists_eval_factory, lpips_factory=fake_lpips_factory)
    kw.update(extra)
    return kw


def screening_rows(pre, cands, seed_lbl="42"):
    def row(arm, seed, psnr, lp, di):
        return {"arm": arm, "seed": seed, "split": "ALL", "whole_psnr_mean": psnr, "whole_lpips_mean": lp,
                "whole_dists_mean": di, "whole_ssim_mean": 0.9, "char_roi_lpips_mean": 0.43,
                "bg_roi_lpips_mean": 0.22}

    out = [row("pretrained", "shared", *pre)]
    out += [row(tag, seed_lbl, *v) for tag, v in cands.items()]
    return out


# --------------------------------------------------------------------------- 1. guardrail & kontrak
class TestGuardrails(unittest.TestCase):
    def test_import_no_torch_and_no_assert(self):
        code = ("import sys, importlib.util\n"
                f"s = importlib.util.spec_from_file_location('x', r'{SCRIPT}')\n"
                "mod = importlib.util.module_from_spec(s); sys.modules['x'] = mod; s.loader.exec_module(mod)\n"
                "print('HEAVY=' + ','.join(k for k in ('torch', 'lpips', 'onnxruntime') if k in sys.modules))\n")
        r = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        self.assertIn("HEAVY=\n", r.stdout + "\n")
        tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
        self.assertEqual(sum(isinstance(n, ast.Assert) for n in ast.walk(tree)), 0)

    def test_every_08f_attribute_used_by_08g_exists(self):
        """Semua `m.<nama>` di 08g harus benar-benar ada di modul 08f (cegah AttributeError saat run GPU)."""
        tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
        used = {n.attr for n in ast.walk(tree)
                if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "m"}
        missing = sorted(a for a in used if not hasattr(m, a))
        self.assertEqual(missing, [], f"08g memanggil atribut 08f yang tidak ada: {missing}")

    def test_frozen_outputs_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            r = Path(td)
            for p in (r / "08_VISUAL_COMPARISON" / "V3_PILOT_NOBG_FT",
                      r / "08_VISUAL_COMPARISON" / "V3_PILOT_NOBG_FT" / "eval",
                      r / "08_VISUAL_COMPARISON" / "V3_PILOT_NOBG_FT" / "checkpoints" / "x"):
                with self.assertRaises(ValueError, msg=str(p)):
                    g.assert_not_frozen_full_output(r, p)
            for name in m.FROZEN_TOP_DIRS:
                with self.assertRaises(ValueError, msg=name):
                    g.assert_not_frozen_full_output(r, r / name / "x")
            ok = g.assert_not_frozen_full_output(r, r / g.DEFAULT_OUT_DIR_REL)
            self.assertEqual(ok.name, "V3_FULL_LAMBDA_ABLATION")
            # nama mirip tapi bukan subfolder pilot tetap boleh
            g.assert_not_frozen_full_output(r, r / "08_VISUAL_COMPARISON" / "V3_PILOT_NOBG_FT_v2")

    def test_locked_sha_match_real_files_readonly(self):
        self.assertEqual(_sha(ROOT / g.DEFAULT_TRAIN_V3_MANIFEST_REL), g.LOCKED_TRAIN_V3_SHA256)
        self.assertEqual(_sha(ROOT / g.DEFAULT_VAL_V3_MANIFEST_REL), g.LOCKED_VAL_V3_SHA256)
        self.assertEqual(_sha(ROOT / g.DEFAULT_PRETRAINED_REL), g.LOCKED_FLOWNET_SHA256)
        n = len(_read_csv(ROOT / g.DEFAULT_TRAIN_V3_MANIFEST_REL))
        self.assertEqual(n, 4697)
        self.assertEqual(math.ceil(n / g.DEFAULT_BATCH_SIZE) * g.DEFAULT_EPOCHS, 2350)

    def test_screening_constants(self):
        self.assertEqual(tuple(g.DEFAULT_LAMBDAS), (0.5, 0.1, 0.0))
        self.assertEqual(g.SCREENING_PSNR_DROP_LIMIT, 0.10)
        self.assertEqual(g.SCREENING_LPIPS_MARGIN, 0.0015)
        self.assertNotIn("whole_dists", g.OBJECTIVE_EVAL_METRICS)
        self.assertEqual(tuple(g.IN_OBJECTIVE_METRICS), ("whole_dists",))


# --------------------------------------------------------------------------- 2. parser & helper
class TestParsersHelpers(unittest.TestCase):
    def test_lambda_tag(self):
        self.assertEqual(g.lambda_tag(0.5), "lam0p5")
        self.assertEqual(g.lambda_tag(0.1), "lam0p1")
        self.assertEqual(g.lambda_tag(0), "lam0p0")
        self.assertEqual(g.lambda_tag(-0.0), "lam0p0")
        self.assertEqual(g.lambda_tag(1), "lam1p0")
        for bad in (-0.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError, msg=repr(bad)):
                g.lambda_tag(bad)
        tags = {g.lambda_tag(x) for x in (0.5, 0.1, 0.0, 0.05, 1e-7, 2.5)}
        self.assertEqual(len(tags), 6)
        self.assertTrue(all(t.replace("lam", "").replace("p", "").replace("em", "").isalnum() for t in tags))

    def test_parse_lambdas_seeds(self):
        self.assertEqual(g.parse_lambdas(" 0.5 , 0.1 ,0"), [0.5, 0.1, 0.0])
        for bad in ("0.5,0.50", "0,-0.0", "", " , ", "0.5,-1"):
            with self.assertRaises(ValueError, msg=bad):
                g.parse_lambdas(bad)
        self.assertEqual(g.parse_seeds("42, 1337"), [42, 1337])
        for bad in ("", "42,42"):
            with self.assertRaises(ValueError, msg=bad):
                g.parse_seeds(bad)

    def test_run_subdirs(self):
        o = Path("o")
        self.assertEqual(g._run_subdirs(o, False), (o / "checkpoints", o / "eval", "LAPORAN_V3_FULL_SCREENING.md"))
        self.assertEqual(g._run_subdirs(o, True), (o / "checkpoints_unfrozen_coarse", o / "eval_unfrozen_coarse",
                                                   "LAPORAN_V3_FULL_UNFROZEN_COARSE.md"))

    def test_warmup_steps(self):
        self.assertEqual(g._compute_warmup_steps(1175, 2350), 235)
        self.assertEqual(g._compute_warmup_steps(1175, 11750), 1175)  # dibatasi 1 epoch
        self.assertEqual(g._compute_warmup_steps(2, 4), 1)
        self.assertEqual(g._compute_warmup_steps(2, 4, 0), 0)
        for bad in (-1, 4, 10):
            with self.assertRaises(ValueError, msg=bad):
                g._compute_warmup_steps(2, 4, bad)

    def test_cli_parser_defaults(self):
        p = g.build_parser()
        a = p.parse_args(["train"])
        self.assertEqual((a.lambdas, a.seeds, a.epochs, a.batch_size, a.micro_batch_size), ("0.5,0.1,0.0", "42", 2, 4, 2))
        self.assertFalse(a.unfreeze_coarse)
        e = p.parse_args(["eval", "--eval-all-epochs"])
        self.assertTrue(e.eval_all_epochs)
        self.assertEqual(e.n_bootstrap, g.DEFAULT_BOOTSTRAP_B)

    def test_cli_rejects_pilot_out_dir_without_writing(self):
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "08_VISUAL_COMPARISON" / "V3_PILOT_NOBG_FT"
            for cmd in ("train", "eval"):
                with self.assertRaises(ValueError):
                    g.main([cmd, "--data-root", td, "--out-dir", str(bad), "--skip-sha-check", "--device", "cpu"])
            self.assertFalse(bad.exists())


# --------------------------------------------------------------------------- 3. aturan eliminasi screening
class TestScreeningRule(unittest.TestCase):
    PRE = (20.40, 0.2690, 0.3702)
    LAMS = (0.5, 0.1, 0.0)

    def test_psnr_guard_and_lpips_margin(self):
        rows = screening_rows(self.PRE, {"lam0p5": (20.25, 0.2600, 0.33),   # LPIPS terbaik tapi PSNR gagal
                                         "lam0p1": (20.35, 0.2670, 0.35),
                                         "lam0p0": (20.45, 0.2684, 0.40)})
        r = g.evaluate_lambda_screening_rule(rows, self.LAMS, seeds=(42,))
        self.assertAlmostEqual(r["guard_psnr"], 20.30, places=9)
        self.assertFalse(r["all_failed_psnr_guard"])
        self.assertEqual(r["finding"], "PSNR_GUARD_ACTIVE")
        self.assertAlmostEqual(r["best_reference_lpips"], 0.2670)  # referensi dari pool lulus PSNR
        self.assertEqual(r["surviving_lambdas"], ["lam0p1", "lam0p0"])
        self.assertEqual(r["eliminated_lambdas"], ["lam0p5"])
        by = {c["lam_tag"]: c for c in r["candidates"]}
        self.assertTrue(by["lam0p5"]["elimination_reasons"][0].startswith("whole_psnr<"))
        self.assertEqual([c["lam_tag"] for c in r["candidates"]], ["lam0p1", "lam0p0", "lam0p5"])
        self.assertEqual([c["rank"] for c in r["candidates"]], [1, 2, 3])
        self.assertEqual(r["seed_scope"], "42")

    def test_lpips_margin_eliminates(self):
        rows = screening_rows(self.PRE, {"lam0p5": (20.35, 0.2670, 0.3), "lam0p1": (20.36, 0.2686, 0.3),
                                         "lam0p0": (20.40, 0.2684, 0.3)})
        r = g.evaluate_lambda_screening_rule(rows, self.LAMS, seeds=(42,))
        self.assertEqual(r["eliminated_lambdas"], ["lam0p1"])
        self.assertTrue(any(s.startswith("whole_lpips>") for s in
                            {c["lam_tag"]: c for c in r["candidates"]}["lam0p1"]["elimination_reasons"]))

    def test_all_fail_psnr_safeguard(self):
        rows = screening_rows(self.PRE, {"lam0p5": (20.15, 0.2670, 0.35), "lam0p1": (20.20, 0.2690, 0.36),
                                         "lam0p0": (20.25, 0.2684, 0.40)})
        r = g.evaluate_lambda_screening_rule(rows, self.LAMS, seeds=(42,))
        self.assertTrue(r["all_failed_psnr_guard"])
        self.assertTrue(r["finding"].startswith("ALL_FAILED_PSNR_GUARD"))
        self.assertEqual(r["surviving_lambdas"], ["lam0p5", "lam0p0"])
        self.assertEqual(r["eliminated_lambdas"], ["lam0p1"])
        for c in r["candidates"]:
            self.assertFalse(any(s.startswith("whole_psnr") for s in c["elimination_reasons"]))

    def test_dists_never_affects_decision(self):
        base = {"lam0p5": (20.35, 0.2670, 0.35), "lam0p1": (20.36, 0.2690, 0.36), "lam0p0": (20.20, 0.2660, 0.40)}
        r1 = g.evaluate_lambda_screening_rule(screening_rows(self.PRE, base), self.LAMS, seeds=(42,))
        alt = {k: (v[0], v[1], 9.0 - i) for i, (k, v) in enumerate(base.items())}
        r2 = g.evaluate_lambda_screening_rule(screening_rows((20.40, 0.2690, -5.0), alt), self.LAMS, seeds=(42,))
        for key in ("surviving_lambdas", "eliminated_lambdas"):
            self.assertEqual(r1[key], r2[key])
        self.assertEqual([c["lam_tag"] for c in r1["candidates"]], [c["lam_tag"] for c in r2["candidates"]])

    def test_nan_psnr_fails_guard(self):
        rows = screening_rows(self.PRE, {"lam0p5": (float("nan"), 0.2670, 0.3), "lam0p1": (20.35, 0.2675, 0.3),
                                         "lam0p0": (20.40, 0.2680, 0.3)})
        r = g.evaluate_lambda_screening_rule(rows, self.LAMS, seeds=(42,))
        self.assertIn("lam0p5", r["eliminated_lambdas"])

    def test_missing_rows_and_seed_scope(self):
        cands = {"lam0p5": (20.35, 0.2670, 0.3), "lam0p1": (20.35, 0.2675, 0.3), "lam0p0": (20.4, 0.268, 0.3)}
        with self.assertRaises(KeyError):
            g.evaluate_lambda_screening_rule(screening_rows(self.PRE, cands)[1:], self.LAMS, seeds=(42,))
        with self.assertRaises(KeyError):  # multi-seed wajib memakai mean_across_seeds
            g.evaluate_lambda_screening_rule(screening_rows(self.PRE, cands), self.LAMS, seeds=(42, 1337))
        r = g.evaluate_lambda_screening_rule(screening_rows(self.PRE, cands, "mean_across_seeds"), self.LAMS,
                                             seeds=(42, 1337))
        self.assertEqual(r["seed_scope"], "mean_across_seeds")


# --------------------------------------------------------------------------- 4. dataset, model, optimizer
class FakeFlow(nn.Module):
    def __init__(self):
        super().__init__()
        for n in ("encode", "block0", "block1", "block2", "block3", "block4"):
            setattr(self, n, nn.Conv2d(3, 3, 1))


class FakePure(nn.Module):
    def __init__(self):
        super().__init__()
        self.flownet = FakeFlow()
        self.allow_train = True
        for n in ("encode", "block0", "block1"):
            for p in getattr(self.flownet, n).parameters():
                p.requires_grad_(False)


class TestDatasetModelOptimizer(unittest.TestCase):
    def test_dataset_paired_aug_and_t(self):
        with tempfile.TemporaryDirectory() as td:
            fx = build_full_root(Path(td))
            clean = fx["train"].parent
            ds1 = g.make_v3_full_dataset(clean, fx["rows"], seed=42)
            ds2 = g.make_v3_full_dataset(clean, fx["rows"], seed=42)
            self.assertEqual(len(ds1), 6)
            for ep in (0, 1):
                ds1.epoch = ds2.epoch = ep
                for i in range(len(ds1)):
                    a, b, c, t, tid = ds1[i]
                    a2, b2, c2, _, _ = ds2[i]
                    self.assertTrue(torch.equal(a, a2) and torch.equal(c, c2))
                    self.assertEqual(float(t), 0.5)
                    self.assertEqual(tid, fx["rows"][i]["triplet_id"])
                    self.assertEqual(tuple(a.shape), (3, 64, 64))
                    raw = [m._load_rgb_u8(clean / fx["rows"][i][f"rel_{k}"]) for k in "ABC"]
                    aug = m.deterministic_aug_params(42, ep, i)
                    if aug["vflip"]:
                        raw = [x[::-1] for x in raw]
                    if aug["hflip"]:
                        raw = [x[:, ::-1] for x in raw]
                    if aug["reverse"]:
                        raw = raw[::-1]
                    exp = torch.from_numpy(np.ascontiguousarray(raw[0])).permute(2, 0, 1).float() / 255.0
                    self.assertTrue(torch.allclose(a, exp), f"aug mismatch ep={ep} i={i}")
                    self.assertTrue(torch.equal(b, torch.from_numpy(np.ascontiguousarray(raw[1])).permute(2, 0, 1)
                                                .float() / 255.0))

    def test_frozen_optimizer_only_fine_blocks(self):
        model = FakePure()
        opt = g.build_full_optimizer(model, lr_flow=3e-5, weight_decay=1e-4, unfreeze_coarse=False)
        ids = {id(p) for grp in opt.param_groups for p in grp["params"]}
        want = {id(p) for n in ("block2", "block3", "block4") for p in getattr(model.flownet, n).parameters()}
        self.assertEqual(ids, want)
        for grp in opt.param_groups:
            self.assertEqual(grp["initial_lr"], grp["lr"])

    def test_unfrozen_model_and_optimizer(self):
        with mock.patch.object(m, "build_pure_ifnet_model", lambda *a, **k: FakePure()):
            model = g.build_full_ifnet_model(Path("x"), device="cpu", trainable=True, unfreeze_coarse=True)
        fl = model.flownet
        self.assertTrue(all(p.requires_grad for n in ("block0", "block1") for p in getattr(fl, n).parameters()))
        self.assertFalse(any(p.requires_grad for p in fl.encode.parameters()))
        model.train()
        self.assertFalse(fl.encode.training)
        self.assertTrue(fl.block0.training and fl.block4.training)
        opt = g.build_full_optimizer(model, lr_flow=3e-5, weight_decay=1e-4, unfreeze_coarse=True,
                                     coarse_lr_scale=0.3)
        enc_ids = {id(p) for p in fl.encode.parameters()}
        for grp in opt.param_groups:
            self.assertFalse(enc_ids & {id(p) for p in grp["params"]})
            exp_lr = 9e-6 if grp["tier"] == "coarse" else 3e-5
            self.assertAlmostEqual(grp["lr"], exp_lr, places=12)
            self.assertEqual(grp["initial_lr"], grp["lr"])
            if any(p.ndim < 2 for p in grp["params"]):
                self.assertEqual(grp["weight_decay"], 0.0)
        coarse = {id(p) for grp in opt.param_groups if grp["tier"] == "coarse" for p in grp["params"]}
        self.assertEqual(coarse, {id(p) for n in ("block0", "block1") for p in getattr(fl, n).parameters()})
        for bad in (0.0, float("nan")):
            with self.assertRaises(ValueError):
                g.build_full_optimizer(model, unfreeze_coarse=True, coarse_lr_scale=bad)
        with mock.patch.object(m, "build_pure_ifnet_model", lambda *a, **k: FakePure()):
            frozen = g.build_full_ifnet_model(Path("x"), device="cpu", trainable=True, unfreeze_coarse=False)
        self.assertFalse(any(p.requires_grad for p in frozen.flownet.block0.parameters()))


# --------------------------------------------------------------------------- 5. smoke train
class TestSmokeTrain(unittest.TestCase):
    def test_train_two_lambdas_checkpoints_and_paired_inputs(self):
        with tempfile.TemporaryDirectory() as td:
            fx = build_full_root(Path(td))
            logs = []

            def mf(device):
                logs.append([])
                return TinyNet(log=logs[-1])

            res = g.run_train(fx["root"], fx["out"], lambdas=(0.5, 0.0), seeds=(42,),
                              **train_kw(fx, model_factory=mf))
            self.assertEqual(set(res), {"lam0p5/seed_42", "lam0p0/seed_42"})
            self.assertEqual(len(logs), 2)
            self.assertEqual(logs[0], logs[1], "urutan/augmentasi data harus identik lintas lambda")
            self.assertEqual(len(logs[0]), 2 * 3)  # 2 epoch x (batch 4 -> 2 micro + batch 2 -> 1 micro)
            ck = fx["out"] / "checkpoints"
            weights = {}
            for tag in ("lam0p5", "lam0p0"):
                rd = ck / tag / "seed_42"
                self.assertEqual(sorted(p.name for p in rd.glob("*.pt")),
                                 ["ema_ep1_step2.pt", "ema_ep2_step4.pt", "ema_step4.pt", "last_state.pt"])
                r = res[f"{tag}/seed_42"]
                self.assertEqual((r["status"], r["optimizer_steps"], r["ema_updates"], r["total_steps"]),
                                 ("trained", 4, 4, 4))
                self.assertEqual(len(r["epoch_checkpoints"]), 2)
                blob = torch.load(rd / "ema_step4.pt", map_location="cpu", weights_only=True)
                sig = blob["signature"]
                self.assertEqual(sig["lambda_dists"], 0.5 if tag == "lam0p5" else 0.0)
                self.assertEqual((sig["total_steps"], sig["warmup_steps"], sig["epochs"]), (4, 1, 2))
                for k in ("lap_levels", "ema_decay", "ema_tau", "unfreeze_coarse", "train_manifest_sha256"):
                    self.assertIn(k, sig)
                self.assertFalse(sig["unfreeze_coarse"])
                weights[tag] = blob["model"]
                self.assertEqual(len(_read_csv(rd / "train_history.csv")), 2)
            self.assertFalse(all(torch.equal(weights["lam0p5"][k], weights["lam0p0"][k]) for k in weights["lam0p5"]),
                             "lambda tidak berpengaruh pada bobot")
            summ = json.loads((ck / "train_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(set(summ), {"config", "runs"})
            self.assertEqual(set(summ["runs"]), set(res))
            self.assertEqual(summ["config"]["total_steps"], 4)

    def test_resume_skip_mismatch_and_last_state(self):
        with tempfile.TemporaryDirectory() as td:
            fx = build_full_root(Path(td))
            g.run_train(fx["root"], fx["out"], lambdas=(0.5,), seeds=(42,), **train_kw(fx))
            built = []

            def mf(device):
                built.append(1)
                return TinyNet()

            res = g.run_train(fx["root"], fx["out"], lambdas=(0.5,), seeds=(42,), resume=True,
                              **train_kw(fx, model_factory=mf))
            self.assertEqual(res["lam0p5/seed_42"]["status"], "skipped_resume")
            self.assertEqual(built, [])
            with self.assertRaises(ValueError):
                g.run_train(fx["root"], fx["out"], lambdas=(0.5,), seeds=(42,), resume=True,
                            **train_kw(fx, lr_flow=1e-4))
            rd = fx["out"] / "checkpoints" / "lam0p5" / "seed_42"
            (rd / "ema_step4.pt").unlink()
            res = g.run_train(fx["root"], fx["out"], lambdas=(0.5,), seeds=(42,), resume=True, **train_kw(fx))
            r = res["lam0p5/seed_42"]
            self.assertEqual((r["status"], r["optimizer_steps"], r["ema_updates"]), ("trained", 4, 4))
            self.assertEqual(len(_read_csv(rd / "train_history.csv")), 2)

    def test_target_steps_and_unfrozen_isolation(self):
        with tempfile.TemporaryDirectory() as td:
            fx = build_full_root(Path(td))
            res = g.run_train(fx["root"], fx["out"], lambdas=(0.1,), seeds=(7,), unfreeze_coarse=True,
                              **train_kw(fx, target_steps=3))
            self.assertFalse((fx["out"] / "checkpoints").exists())
            rd = fx["out"] / "checkpoints_unfrozen_coarse" / "lam0p1" / "seed_7"
            self.assertEqual(sorted(p.name for p in rd.glob("ema_*.pt")),
                             ["ema_ep1_step2.pt", "ema_ep2_step3.pt", "ema_step3.pt"])
            sig = torch.load(rd / "ema_step3.pt", map_location="cpu", weights_only=True)["signature"]
            self.assertTrue(sig["unfreeze_coarse"])
            self.assertEqual(sig["coarse_lr_scale"], 0.3)
            self.assertEqual(res["lam0p1/seed_7"]["optimizer_steps"], 3)

    def test_train_rejects_pilot_out_dir(self):
        with tempfile.TemporaryDirectory() as td:
            fx = build_full_root(Path(td))
            bad = fx["root"] / "08_VISUAL_COMPARISON" / "V3_PILOT_NOBG_FT" / "full"
            with self.assertRaises(ValueError):
                g.run_train(fx["root"], bad, lambdas=(0.5,), seeds=(42,), **train_kw(fx))
            self.assertFalse(bad.exists())


# --------------------------------------------------------------------------- 6. smoke eval
class TestSmokeEval(unittest.TestCase):
    def _trained(self, td, lambdas=(0.5, 0.0), seeds=(42,), **kw):
        fx = build_full_root(Path(td))
        g.run_train(fx["root"], fx["out"], lambdas=lambdas, seeds=seeds, **train_kw(fx, **kw))
        return fx

    def test_eval_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            fx = self._trained(td)
            calls, t_seen = [], []
            kw = eval_kw(fx, calls, infer_factory=make_infer_factory(calls, t_seen))
            ev = g.run_eval(fx["root"], fx["out"], lambdas=(0.5, 0.0), seeds=(42,), **kw)
            ck = fx["out"] / "checkpoints"
            self.assertEqual(dict(calls), {"pretrained": None,
                                           "lam0p5": ck / "lam0p5" / "seed_42" / "ema_step4.pt",
                                           "lam0p0": ck / "lam0p0" / "seed_42" / "ema_step4.pt"})
            self.assertEqual(t_seen, T_PTS * 3)  # t_pts PTS diteruskan apa adanya
            ed = fx["out"] / "eval"
            summ = _read_csv(ed / "eval_summary.csv")
            self.assertEqual(len(summ), 3 * 6)
            s1 = [r for r in summ if r["split"] == "S1"]
            self.assertTrue(s1 and all(r["n_triplets"] == "1" for r in s1))
            comps = {r["comparison"] for r in _read_csv(ed / "paired_bootstrap_ci.csv")}
            self.assertEqual(comps, {"lam0p5 - pretrained", "lam0p0 - pretrained", "lam0p5 - lam0p0"})
            scr = ev["screening_rule"]
            self.assertEqual(scr["seed_scope"], "42")
            self.assertEqual(sorted(scr["surviving_lambdas"] + scr["eliminated_lambdas"]), ["lam0p0", "lam0p5"])
            ovf = {o["lam_tag"]: o for o in ev["train_overflow_summary"]}
            self.assertEqual({o["source"] for o in ovf.values()}, {"train_summary.json"})
            self.assertEqual({o["optimizer_steps"] for o in ovf.values()}, {4})
            self.assertFalse(ev["pretrained_cache_reused"])
            rep = (fx["out"] / "LAPORAN_V3_FULL_SCREENING.md").read_text(encoding="utf-8")
            self.assertIn("BUKAN Kriteria Seleksi", rep)
            self.assertIn("in-objective", rep)

    def test_eval_resume_cache_and_ckpt_tamper(self):
        with tempfile.TemporaryDirectory() as td:
            fx = self._trained(td)
            calls = []
            g.run_eval(fx["root"], fx["out"], lambdas=(0.5, 0.0), seeds=(42,), **eval_kw(fx, calls))
            calls2 = []
            g.run_eval(fx["root"], fx["out"], lambdas=(0.5, 0.0), seeds=(42,), **eval_kw(fx, calls2))
            self.assertEqual(calls2, [])
            p = fx["out"] / "checkpoints" / "lam0p0" / "seed_42" / "ema_step4.pt"
            with open(p, "ab") as f:
                f.write(b"tamper")
            calls3 = []
            g.run_eval(fx["root"], fx["out"], lambdas=(0.5, 0.0), seeds=(42,), **eval_kw(fx, calls3))
            self.assertEqual([a for a, _ in calls3], ["lam0p0"])

    def test_eval_all_epochs_rank_consistency(self):
        with tempfile.TemporaryDirectory() as td:
            fx = self._trained(td)
            calls = []
            ev = g.run_eval(fx["root"], fx["out"], lambdas=(0.5, 0.0), seeds=(42,), eval_all_epochs=True,
                            **eval_kw(fx, calls))
            ep_calls = {a: c.name for a, c in calls if "_ep" in a}
            self.assertEqual(ep_calls, {"lam0p5_ep1": "ema_ep1_step2.pt", "lam0p5_ep2": "ema_ep2_step4.pt",
                                        "lam0p0_ep1": "ema_ep1_step2.pt", "lam0p0_ep2": "ema_ep2_step4.pt"})
            self.assertEqual(len(ev["epoch_eval_rows"]), 4)
            cons = ev["epoch_rank_consistency"]["seed_42"]
            self.assertEqual(set(cons["lpips_order_by_epoch"]), {"ep1", "ep2"})
            self.assertIsInstance(cons["consistent_across_epochs"], bool)
            rep = (fx["out"] / "LAPORAN_V3_FULL_SCREENING.md").read_text(encoding="utf-8")
            self.assertIn("Per-Epoch", rep)

    def test_two_seeds_use_mean_across_seeds(self):
        with tempfile.TemporaryDirectory() as td:
            fx = self._trained(td, lambdas=(0.5, 0.0), seeds=(42, 1337))
            calls = []
            ev = g.run_eval(fx["root"], fx["out"], lambdas=(0.5, 0.0), seeds=(42, 1337), **eval_kw(fx, calls))
            self.assertEqual(ev["screening_rule"]["seed_scope"], "mean_across_seeds")
            self.assertEqual(sum(a == "pretrained" for a, _ in calls), 1)
            seeds_in_ci = {r["seed"] for r in _read_csv(fx["out"] / "eval" / "paired_bootstrap_ci.csv")}
            self.assertEqual(seeds_in_ci, {"42", "1337", "mean_across_seeds"})

    def test_reuse_external_pretrained_cache_in_08f_format(self):
        """Cache pretrained pilot (08f) menyimpan step sebagai 'S1'/'S2'; 08g harus bisa memakainya."""
        with tempfile.TemporaryDirectory() as td:
            fx = self._trained(td)
            calls = []
            # Hasilkan cache pretrained via run_eval biasa, lalu konversi ke format 08f.
            g.run_eval(fx["root"], fx["out"], lambdas=(0.5, 0.0), seeds=(42,), **eval_kw(fx, calls))
            ext = fx["root"] / "ext_pilot_eval"
            ext.mkdir()
            src_csv = fx["out"] / "eval" / "per_triplet_pretrained_seed_shared.csv"
            rows = _read_csv(src_csv)
            for r in rows:
                r["step"] = f"S{int(float(r['step'].lstrip('S')))}"
            _write_csv(ext / "per_triplet_pretrained_seed_shared.csv", rows)
            shutil.copy(fx["out"] / "eval" / "per_triplet_pretrained_seed_shared.meta.json",
                        ext / "per_triplet_pretrained_seed_shared.meta.json")
            shutil.rmtree(fx["out"] / "eval")
            calls2 = []
            ev = g.run_eval(fx["root"], fx["out"], lambdas=(0.5, 0.0), seeds=(42,),
                            **eval_kw(fx, calls2, pretrained_cache_dir=ext))
            self.assertTrue(ev["pretrained_cache_reused"])
            self.assertNotIn("pretrained", [a for a, _ in calls2])
            pre_s1 = [r for r in _read_csv(fx["out"] / "eval" / "eval_summary.csv")
                      if r["arm"] == "pretrained" and r["split"] in ("S1", "S2")]
            self.assertEqual(sorted(int(r["n_triplets"]) for r in pre_s1), [1, 5])
            # meta tidak cocok -> dihitung ulang, tidak dipakai
            meta = json.loads((ext / "per_triplet_pretrained_seed_shared.meta.json").read_text(encoding="utf-8"))
            meta["signature"]["val_manifest_sha256"] = "x" * 64
            (ext / "per_triplet_pretrained_seed_shared.meta.json").write_text(json.dumps(meta), encoding="utf-8")
            shutil.rmtree(fx["out"] / "eval")
            calls3 = []
            ev3 = g.run_eval(fx["root"], fx["out"], lambdas=(0.5, 0.0), seeds=(42,),
                             **eval_kw(fx, calls3, pretrained_cache_dir=ext))
            self.assertFalse(ev3["pretrained_cache_reused"])
            self.assertIn("pretrained", [a for a, _ in calls3])

    def test_eval_input_validation(self):
        with tempfile.TemporaryDirectory() as td:
            fx = self._trained(td, lambdas=(0.5,))
            calls = []
            with self.assertRaises(FileNotFoundError):
                g.run_eval(fx["root"], fx["out"], lambdas=(0.5,), seeds=(42,),
                           **eval_kw(fx, calls, val_prep_dir=fx["root"] / "tidak_ada"))
            am = fx["prep"] / "val_alpha_manifest.csv"
            rows = _read_csv(am)
            rows[1]["t_pts"] = "1.5"
            _write_csv(am, rows)
            with self.assertRaises(RuntimeError):
                g.run_eval(fx["root"], fx["out"], lambdas=(0.5,), seeds=(42,), **eval_kw(fx, calls))
            self.assertEqual(calls, [])

    def test_unfrozen_eval_isolated(self):
        with tempfile.TemporaryDirectory() as td:
            fx = self._trained(td, lambdas=(0.5,), unfreeze_coarse=True)
            calls = []
            g.run_eval(fx["root"], fx["out"], lambdas=(0.5,), seeds=(42,), unfreeze_coarse=True,
                       **eval_kw(fx, calls))
            self.assertTrue((fx["out"] / "eval_unfrozen_coarse" / "eval_summary.json").is_file())
            self.assertTrue((fx["out"] / "LAPORAN_V3_FULL_UNFROZEN_COARSE.md").is_file())
            self.assertFalse((fx["out"] / "eval").exists())
            self.assertIn("checkpoints_unfrozen_coarse", dict(calls)["lam0p5"].parts)

    def test_strict_checkpoint_budget_requires_all_step_metadata(self):
        """Regresi audit Codex: mode ketat wajib menolak checkpoint tanpa metadata step lengkap atau beda budget."""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            p_empty = td_p / "ema_step11750.pt"
            torch.save({"model": {}}, p_empty)
            with self.assertRaises(ValueError):
                g._validate_checkpoint_step_budget(p_empty, expected_steps=11750, run_key="lam0p5/seed_42", strict_load=True)

            p_mismatch = td_p / "ema_step11750_wrong.pt"
            torch.save({"model": {}, "total_steps": 2350, "optimizer_steps": 2350, "ema_updates": 2350}, p_mismatch)
            with self.assertRaises(ValueError):
                g._validate_checkpoint_step_budget(p_mismatch, expected_steps=11750, run_key="lam0p5/seed_42", strict_load=True)

            p_ok = td_p / "ema_step11750_ok.pt"
            torch.save({"model": {}, "total_steps": 11750, "optimizer_steps": 11750, "ema_updates": 11750}, p_ok)
            g._validate_checkpoint_step_budget(p_ok, expected_steps=11750, run_key="lam0p5/seed_42", strict_load=True)


if __name__ == "__main__":
    unittest.main()
