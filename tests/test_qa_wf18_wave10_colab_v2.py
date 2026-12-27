"""
QA #248 wave 10 (wf#18) - read-only checks of the Colab v2 R3 bundle (pkg#247). Written by Claude1.
The 6 GB tar is only header-scanned (no full hash, no lock) so the owner's browser upload is not disturbed;
its size and mtime must be unchanged after the run.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import tarfile
import unittest
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "06_CHECKPOINTS" / "colab_v2_r3"
TAR = BUNDLE / "vfi_colab_v2_r3.tar"
TRAIN_SCRIPT = ROOT / "scripts" / "05_train_rife_v2_r3.py"
NOTEBOOK = ROOT / "colab_train_runner_v2_r3.ipynb"
V2 = ROOT / "04_TRIPLETS" / "v2"
SMALL = [BUNDLE / "colab_v2_r3_bundle_manifest.json", BUNDLE / "train_v2_r3_crops_manifest.csv",
         TRAIN_SCRIPT, NOTEBOOK, ROOT / "scripts" / "04c_pack_colab_v2_r3.py"]
_BEFORE: dict = {}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def setUpModule():
    st = TAR.stat()
    _BEFORE["tar"] = (st.st_size, st.st_mtime_ns)
    for p in SMALL:
        _BEFORE[p] = _sha(p)


def tearDownModule():
    st = TAR.stat()
    changed = [str(p) for p in SMALL if _sha(p) != _BEFORE[p]]
    if (st.st_size, st.st_mtime_ns) != _BEFORE["tar"]:
        changed.append(str(TAR))
    if changed:
        raise AssertionError(f"QA wave10 suite mutated files: {changed}")


class TestBundle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.man = json.loads((BUNDLE / "colab_v2_r3_bundle_manifest.json").read_text(encoding="utf-8"))
        with tarfile.open(TAR, "r:") as tf:
            cls.names = [m.name for m in tf]  # header scan only
        tr = pd.read_csv(V2 / "train_triplets_v2.csv", low_memory=False)
        keep = ~tr["rejection_reason"].astype(str).str.contains("MotionAsymmetry", na=False)
        cls.expected_train = set(tr.loc[keep, "triplet_id"].astype(str))

    def test_size_matches_manifest(self):
        self.assertEqual(TAR.stat().st_size, self.man["bytes"])
        self.assertEqual(self.man["test_leakage"], 0)
        self.assertEqual(self.man["hdr_clips"], 0)

    def test_train_members_exact(self):
        # clean-crop bundle (wave 22): strict subset of the non-MotionAsymmetry Train pool
        rx = re.compile(r"05_PATCHES_576_V2/train/(.+)_([ABC])\.webp$")
        per = Counter()
        for n in self.names:
            m = rx.search(n)
            if m:
                per[m.group(1)] += 1
        crops = pd.read_csv(BUNDLE / "train_v2_r3_crops_manifest.csv")
        self.assertEqual(self.man["train_triplets"], 24701)
        self.assertEqual(self.man["train_candidates"], len(self.expected_train))
        self.assertEqual(self.man["train_rejected"], len(self.expected_train) - self.man["train_triplets"])
        self.assertEqual(len(per), self.man["train_triplets"])
        self.assertTrue(all(v == 3 for v in per.values()))
        self.assertEqual(set(per), set(crops["triplet_id"].astype(str)))
        self.assertTrue(set(per) <= self.expected_train)

    def test_val_members_exact(self):
        vm = pd.read_csv(ROOT / "05_PATCHES_576_V2" / "val_1080p" / "val_manifest_v2.csv")
        vt = pd.read_csv(V2 / "val_triplets_v2.csv", usecols=["triplet_id", "clip_id"])
        self.assertEqual(self.man["val_manifest"], "05_PATCHES_576_V2/val_1080p/val_manifest_v2.csv")
        self.assertEqual((len(vm), vm["clip_id"].nunique()), (1200, 775))
        self.assertEqual(self.man["val_triplets"], 1200)
        self.assertTrue(set(vm["triplet_id"]) <= set(vt["triplet_id"]))
        self.assertEqual(vm["clip_id"].nunique(), vt["clip_id"].nunique())  # every Val clip represented
        val_webp = {n for n in self.names if "/val_1080p/" in n and n.endswith(".webp")}
        want = {r for col in ("frame_A_rel", "frame_B_rel", "frame_C_rel") for r in vm[col]}
        self.assertEqual(len(val_webp), 3600)
        self.assertEqual({n.split("05_PATCHES_576_V2/", 1)[-1] for n in val_webp},
                         {r.split("05_PATCHES_576_V2/", 1)[-1] for r in want})
        legacy = pd.read_csv(ROOT / "05_PATCHES_384" / "val_1080p" / "val_manifest.csv")
        self.assertEqual(len(legacy), 600)  # frozen Stage A/C reference set stays intact

    def test_no_test_or_source_video_leakage(self):
        test_ids = set(pd.read_csv(V2 / "test_triplets_v2.csv", usecols=["triplet_id"])["triplet_id"].astype(str))
        for n in self.names:
            low = n.lower()
            self.assertNotIn("test_triplets", low, n)
            self.assertFalse(low.endswith((".mp4", ".mkv", ".env")), n)
            self.assertNotIn("02_clips", low, n)
        stems = {Path(n).name.rsplit("_", 1)[0] for n in self.names if n.endswith(".webp")}
        self.assertEqual(stems & test_ids, set())

    def test_no_hdr_clip_in_train(self):
        cen = pd.read_csv(ROOT / "09_FIGURES" / "eda_v2_calib" / "corpus_color_hdr_census.csv")
        hdr = set(cen.loc[cen["color_policy"] == "quarantine_hdr_pq", "clip_id"].astype(str))
        crops = pd.read_csv(BUNDLE / "train_v2_r3_crops_manifest.csv")
        self.assertEqual(len(crops), self.man["train_triplets"])
        self.assertEqual(set(crops["clip_id"].astype(str)) & hdr, set())
        self.assertTrue(((crops["x0"] >= 0) & (crops["y0"] >= 0)
                         & (crops["x0"] + crops["crop_size"] <= 1920)
                         & (crops["y0"] + crops["crop_size"] <= 1080)).all())


class TestTrainScriptContract(unittest.TestCase):
    def test_r3_contract(self):
        src = TRAIN_SCRIPT.read_text(encoding="utf-8")
        tree = ast.parse(src)
        consts = {t.id: ast.literal_eval(n.value) for n in ast.walk(tree) if isinstance(n, ast.Assign)
                  for t in n.targets if isinstance(t, ast.Name) and t.id.startswith("R3_")}
        self.assertEqual(consts["R3_FROZEN_IFNET_MODULES"], ("encode", "block0", "block1"))
        self.assertEqual(consts["R3_TRAINABLE_IFNET_MODULES"], ("block2", "block3", "block4"))
        for flag, default in (("--tau-route", "130.512"), ("--lr-flow", "3e-5"), ("--lr-head", "3e-4")):
            self.assertRegex(src, re.escape(flag) + r".*default=" + re.escape(default))
        self.assertIn('"--resume"', src)
        self.assertIn("clip_grad_norm_", src)
        # epoch-0 baseline used by the LM guard must be pre_s10
        self.assertRegex(src, r'\("pre_s10",\s*"pre_adaptive_nohead"\)')
        self.assertIn(".003", src)
        self.assertIn("-.15", src)
        self.assertNotIn("test_triplets", src)
        self.assertRegex(src, r'"--ckpt-dir".*checkpoints_v2_r3_clean')

    def test_notebook_structure(self):
        nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        self.assertGreaterEqual(nb["nbformat"], 4)
        code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        for s in ("vfi_colab_v2_r3.tar", "sha256", "--resume", "checkpoints_v2_r3", "REQUIRE_DAGSHUB"):
            self.assertIn(s, code)
        self.assertIsNone(re.search(r"(?i)(token|password)\s*=\s*['\"][A-Za-z0-9_\-]{12,}", code))
        for c in nb["cells"]:
            if c["cell_type"] == "code":
                ast.parse("\n".join(l for l in "".join(c["source"]).splitlines()
                                    if not l.lstrip().startswith(("!", "%"))))


if __name__ == "__main__":
    unittest.main(verbosity=2)
