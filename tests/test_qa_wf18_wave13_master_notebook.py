"""
QA #248 wave 13b (wf#18) - read-only checks for Pipeline_VFI Animasi 2D.ipynb, the 04d dual tar bundles and the
dynamic epoch gate of Stage 06. Written by Claude1. Tar files are scanned by header only (the 117 MB code tar is
hashed and compared member-by-member with disk); no image or video is decoded or viewed.
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import json
import os
import re
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "Pipeline_VFI Animasi 2D.ipynb"
CK = ROOT / "06_CHECKPOINTS" / "colab_v2_r3"
CODE_TAR, CODE_MAN = CK / "vfi_colab_v2_code_and_eda.tar", CK / "colab_v2_code_and_eda_manifest.json"
EVAL_TAR, EVAL_MAN = CK / "vfi_colab_v2_test_eval.tar", CK / "colab_v2_test_eval_bundle_manifest.json"
TRAIN_TAR = CK / "vfi_colab_v2_r3.tar"
TEST_V2 = ROOT / "04_TRIPLETS" / "v2" / "test_triplets_v2.csv"
TEST_SHA = "adb481e377127d7fb824596a7efd4b04303f95010fbf07dc4a39b37290133108"
DESTRUCTIVE = ("02_preprocessing", "03_split_dataset", "04_make_patches")
WATCHED = [NB, CODE_MAN, EVAL_MAN, CODE_TAR, TEST_V2, ROOT / "scripts" / "06_evaluate_v2_r3.py"]
_BEFORE: dict = {}
_STAT: dict = {}


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


def setUpModule():
    for p in WATCHED:
        _BEFORE[p] = _sha(p)
    for p in (EVAL_TAR, TRAIN_TAR):
        st = p.stat()
        _STAT[p] = (st.st_size, st.st_mtime_ns)


def tearDownModule():
    changed = [str(p) for p in WATCHED if _sha(p) != _BEFORE[p]]
    changed += [str(p) for p, v in _STAT.items() if (p.stat().st_size, p.stat().st_mtime_ns) != v]
    if changed:
        raise AssertionError(f"QA wave13b suite mutated files: {changed}")


def _cells():
    nb = json.loads(NB.read_text(encoding="utf-8"))
    return nb, {c.get("id"): c for c in nb["cells"]}


def _src(cell) -> str:
    return "".join(cell["source"])


class TestMasterNotebook(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nb, cls.cells = _cells()

    def test_structure_and_epochs(self):
        self.assertEqual((self.nb["nbformat"], self.nb["nbformat_minor"]), (4, 5))
        ids = [c.get("id") for c in self.nb["cells"]]
        self.assertEqual(len(ids), len(set(ids)))
        for b in range(1, 8):
            self.assertIn(f"bab{b}-md", ids)
        ctl = _src(self.cells["nb-control"])
        self.assertRegex(ctl, r"(?m)^EPOCHS = 50$")
        self.assertRegex(ctl, r"(?m)^RUN_TEST_EVAL_AND_STATS = False$")
        self.assertNotIn("cuda.is_available", ctl)  # control cell must run on CPU
        self.assertIn(TEST_SHA, ctl)

    def test_code_cells_parse_and_no_legacy_or_destructive_calls(self):
        for c in self.nb["cells"]:
            if c["cell_type"] != "code":
                continue
            s = _src(c)
            body = "\n".join(l for l in s.splitlines() if not l.lstrip().startswith(("!", "%")))
            ast.parse(body)
            self.assertNotIn("_legacy", s, c.get("id"))
            for d in DESTRUCTIVE:
                self.assertNotIn(d, s, f"{c.get('id')} references {d}")

    def test_no_secrets_in_notebook(self):
        raw = NB.read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"(?i)(dagshub_token|mlflow_tracking_password)\s*=\s*['\"][^'\"]{8,}", raw))
        ctl = _src(self.cells["nb-control"])
        self.assertRegex(ctl, r'(?m)^DAGSHUB_REPO = ""')

    def test_gpu_checks_only_inside_run_blocks_and_gate_wired(self):
        tr, ev = _src(self.cells["bab5-train"]), _src(self.cells["bab6-eval-run"])
        self.assertLess(tr.index("if RUN_TRAINING:"), tr.index("cuda.is_available"))
        self.assertLess(ev.index("if RUN_TEST_EVAL_AND_STATS:"), ev.index("cuda.is_available"))
        self.assertIn("forbid_test_triplets=True", tr)
        self.assertIn('"--resume"', tr) if '"--resume"' in tr else self.assertIn("--resume", tr)
        self.assertIn('"--required-epochs", str(int(EPOCHS))', ev)
        self.assertIn('"--data-root", str(eval_root)', ev)
        ctl = _src(self.cells["nb-control"])
        self.assertIn("def run_live(", ctl)
        self.assertIn("subprocess.Popen(", ctl)
        self.assertRegex(ctl, r'(?m)^\s+CKPT_DIR = DRIVE / "checkpoints_v2_r3_clean"$')
        self.assertIn('"--workers", "4"', tr)
        for cid in ("bab5-train", "bab6-eval-run", "bab7-run-showcase-and-figs"):
            self.assertIn("run_live(", _src(self.cells[cid]), cid)
        off = _src(self.cells["bab7-autodisconnect"])
        self.assertLess(off.index("flush_and_unmount"), off.index("unassign"))

    def test_prepopulated_outputs_bab1_to_4(self):
        for cid in ("bab1-audit", "bab2-audit", "bab3-audit", "bab4-eda"):
            outs = self.cells[cid].get("outputs", [])
            self.assertTrue(outs, cid)
            self.assertFalse([o for o in outs if o.get("output_type") == "error"], cid)
        text = "".join("".join(o.get("text", "")) for o in self.cells["bab2-audit"]["outputs"])
        self.assertTrue(re.search(r"45[.,]?103", text) and re.search(r"8[.,]?938", text), text[:300])


class TestDualTarBundles(unittest.TestCase):
    def test_code_tar_manifest_and_fresh_members(self):
        man = json.loads(CODE_MAN.read_text(encoding="utf-8"))
        self.assertEqual(man["test_triplets_v2_sha256"], TEST_SHA)
        self.assertEqual(CODE_TAR.stat().st_size, man["bytes"])
        self.assertEqual(_sha(CODE_TAR), man["sha256"])
        stale, names = [], []
        with tarfile.open(CODE_TAR) as t:
            for m in t.getmembers():
                if not m.isfile():
                    continue
                names.append(m.name)
                self.assertFalse(m.name.startswith("/") or ".." in Path(m.name).parts, m.name)
                disk = ROOT / m.name
                if m.name == "scripts/__init__.py" and not disk.exists():
                    continue  # synthesized package marker
                data = t.extractfile(m).read()
                if not disk.is_file() or hashlib.sha256(data).digest() != hashlib.sha256(disk.read_bytes()).digest():
                    stale.append(m.name)
        self.assertEqual(len(names), man["member_count"])
        self.assertEqual(stale, [], "code tar is stale vs disk; rerun 04d --code-only")
        for bad in ("_legacy", "__pycache__", ".env", "test_triplets.csv"):
            self.assertFalse([n for n in names if bad in n and not n.endswith("test_triplets_v2.csv")], bad)
        self.assertIn("04_TRIPLETS/v2/test_triplets_v2.csv", names)
        self.assertIn("06_CHECKPOINTS/pretrained/flownet.pkl", names)
        self.assertIn("scripts/04e_export_val1200_and_crop_audit.py", names)
        for s in ("05_train_rife_v2_r3", "06_evaluate_v2_r3", "07_statistics_v2_r3", "08_test_inference_v2_r3",
                  "08b_build_all_methods_video_showcase", "08c_extract_best_comparison_frame_by_method",
                  "09_make_figures_v2_r3"):
            self.assertIn(f"scripts/{s}.py", names)

    def test_eval_tar_header_exact_test_clips(self):
        man = json.loads(EVAL_MAN.read_text(encoding="utf-8"))
        self.assertEqual(man["test_triplets_v2_sha256"], TEST_SHA)
        self.assertEqual(EVAL_TAR.stat().st_size, man["bytes"])
        with tarfile.open(EVAL_TAR) as t:
            names = [m.name for m in t.getmembers() if m.isfile()]
        self.assertEqual(len(names), man["member_count"])
        self.assertTrue(all(not n.startswith("/") and ".." not in Path(n).parts for n in names))
        test = pd.read_csv(TEST_V2)
        want = set(test.video_path.str.replace("\\", "/"))
        mp4 = {n for n in names if n.startswith("02_CLIPS_APPROVED/")}
        self.assertEqual(len(want), 657)
        self.assertTrue(want <= mp4)
        extra = mp4 - want
        self.assertEqual(len(extra), 4)
        self.assertEqual(sorted(Path(n).stem for n in extra), ["CLIP_0400", "CLIP_1993", "CLIP_4514", "CLIP_4613"])
        groups = {n.split("/")[2] for n in want}
        self.assertEqual(sorted(groups), sorted(man["test_franchises"]))
        self.assertFalse([n for n in names if "/BY_METHOD/" in n or n.endswith(".env") or "04_TRIPLETS" in n])

    def test_train_tar_matches_clean_manifest(self):
        man = json.loads((CK / "colab_v2_r3_bundle_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(TRAIN_TAR.stat().st_size, man["bytes"])
        self.assertEqual(man["bytes"], 9_199_329_280)
        self.assertEqual((man["train_triplets"], man["val_triplets"]), (24701, 1200))
        self.assertEqual((man["test_leakage"], man["hdr_clips"]), (0, 0))

    def test_upload_folder_hardlinks(self):
        up = ROOT / "12_UPLOAD_KE_GOOGLE_DRIVE" / "VFI_Animasi_2D"
        files = sorted(p.name for p in up.iterdir() if p.is_file())
        want = sorted([NB.name, CODE_TAR.name, CODE_MAN.name, EVAL_TAR.name, EVAL_MAN.name, TRAIN_TAR.name,
                       "colab_v2_r3_bundle_manifest.json"])
        self.assertEqual(files, want)
        for n in want:
            src = NB if n == NB.name else CK / n
            self.assertTrue(os.path.samefile(up / n, src), n)


class TestStage06EpochGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        sys.path.insert(0, str(ROOT))
        cls.mod = importlib.import_module("scripts.06_evaluate_v2_r3")

    def _ck(self, d: Path, epoch: int, sig_epochs: int) -> Path:
        self.torch.save({"progress": {"epoch": epoch}, "signature": {"epochs": sig_epochs}}, d / "last_state.pt")
        ck = d / "best_hm_lpips.pt"
        ck.write_bytes(b"")
        return ck

    def test_gate_follows_saved_target_and_explicit_requirement(self):
        tc = self.mod.training_complete
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            ck = self._ck(d, 20, 50)
            self.assertFalse(tc(ck))           # 50-epoch run stopped at 20 stays locked
            self.assertFalse(tc(ck, 50))
            ck = self._ck(d, 50, 50)
            self.assertTrue(tc(ck))
            self.assertTrue(tc(ck, 50))
            ck = self._ck(d, 20, 20)
            self.assertTrue(tc(ck))            # legacy 20-epoch contract unchanged
            self.assertFalse(tc(ck, 50))       # notebook passes --required-epochs 50
            with self.assertRaises(ValueError):
                tc(ck, 0)

    def test_gate_history_fallback(self):
        tc = self.mod.training_complete
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            ck = d / "best_hm_lpips.pt"
            ck.write_bytes(b"")
            pd.DataFrame({"model": ["r3_ema"] * 3, "epoch": [18, 19, 20]}).to_csv(
                d / "training_history_v2_r3.csv", index=False)
            self.assertTrue(tc(ck))
            self.assertFalse(tc(ck, 50))
            self.assertFalse(tc(d / "missing" / "best_hm_lpips.pt"))


if __name__ == "__main__":
    unittest.main()
