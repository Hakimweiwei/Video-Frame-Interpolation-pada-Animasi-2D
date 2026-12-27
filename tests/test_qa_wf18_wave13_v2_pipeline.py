"""
QA #248 wave 13 (wf#18) - read-only seal of the Stage 06-09 v2 chain after audit fixes (pkg#246/#247).
Written by Claude1. Images are checked via PIL/hash/numpy only; MP4s are decoded to numpy in-process, never viewed.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "scripts"
SHOW = ROOT / "08_VISUAL_COMPARISON" / "ALL_METHODS_VIDEO_SHOWCASE"
FGM = SHOW / "Frame generate by methode"
SCENE = SHOW / "BY_CLIP_SAME_SCENE" / "SCENE_04_TokyoGhoul_CLIP4514_HeldInfill_24fps"
TAR = ROOT / "06_CHECKPOINTS" / "colab_v2_r3" / "vfi_colab_v2_r3.tar"
PROTECTED = {
    ROOT / "04_TRIPLETS" / "test_triplets.csv": "7db0d234535c1ebc1d8284c45401d04c53ff66394e36f95594f6aaede2085a3b",
    ROOT / "04_TRIPLETS" / "v2" / "test_triplets_v2.csv": "adb481e377127d7fb824596a7efd4b04303f95010fbf07dc4a39b37290133108",
    ROOT / "model" / "IFNet_HDv3.py": "655b4c772b037967b86c2dd31c8fa3b5323b79dd9a0e0088708d89149bbc8a32",
    ROOT / "model" / "refine.py": "0c5698b4a05b9f6ab551740575c1c35e248e5b1829bab6445186081ebe15f032",
}
TAR_SHA = "9fa0ebc954c6d75b21d1958734e6140a91cc8e357f78cf133067d36976baa2b7"
WATCHED = sorted([p for p in FGM.iterdir() if p.is_file()] + list((ROOT / "09_FIGURES" / "v2_r3").glob("*"))
                 + list(PROTECTED) + [S / n for n in ("06_evaluate_v2_r3.py", "07_statistics_v2_r3.py",
                 "08_test_inference_v2_r3.py", "08c_extract_best_comparison_frame_by_method.py",
                 "09_make_figures_v2_r3.py", "README_URUTAN_RUN_V2.md")])
_BEFORE: dict = {}
VF = ("zscale=matrix=709:matrixin=709:rangein=limited:range=full:dither=error_diffusion,"
      "format=yuv444p,scale=in_color_matrix=bt709:in_range=full:out_range=full,format=rgb24")


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


def _src(name: str) -> str:
    return (S / name).read_text(encoding="utf-8")


def _ffmpeg() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    for c in Path.home().glob("AppData/Local/Microsoft/WinGet/Packages/*/*/bin/ffmpeg.exe"):
        return str(c)
    c = Path(r"C:\ffmpeg\bin\ffmpeg.exe")
    return str(c) if c.exists() else None


def _decode(mp4: Path, n: int) -> np.ndarray:
    # Mirrors 08c exactly (select + 2 filter threads): zscale error-diffusion dither is slice-threaded,
    # so a different thread count shifts pixels by up to 3 levels.
    sel = "+".join(f"eq(n\\,{i})" for i in range(n))
    out = subprocess.run([_ffmpeg(), "-nostdin", "-v", "error", "-threads", "2", "-filter_threads", "2",
                          "-i", str(mp4), "-map", "0:v:0", "-vf", f"select={sel}," + VF, "-fps_mode", "passthrough",
                          "-frames:v", str(n), "-an", "-sn", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
                         stdin=subprocess.DEVNULL, capture_output=True, check=True).stdout
    return np.frombuffer(out, np.uint8).reshape(n, 1080, 1920, 3)


def setUpModule():
    for p in WATCHED:
        _BEFORE[p] = _sha(p)


def tearDownModule():
    changed = [str(p) for p in WATCHED if _sha(p) != _BEFORE[p]]
    if changed:
        raise AssertionError(f"QA wave13 suite mutated files: {changed}")


class TestAuditFixesInCode(unittest.TestCase):
    def test_06_ffmpeg_fallback_and_timestep(self):
        src = _src("06_evaluate_v2_r3.py")
        self.assertIn('shutil.which("ffmpeg")', src)
        self.assertIn(r'C:\ffmpeg\bin\ffmpeg.exe', src)
        self.assertNotIn('run([\"ffmpeg\"', src)
        self.assertIn('weights_only=True', src)
        # Minor #5 closed by evidence: frame_index and t_pts agree within PTS tick jitter on all test rows.
        t = pd.read_csv(ROOT / "04_TRIPLETS" / "v2" / "test_triplets_v2.csv")
        fi = (t.idx_B - t.idx_A) / (t.idx_C - t.idx_A)
        self.assertLess((t.t_pts - fi).abs().max(), 0.0061)
        self.assertEqual(int(((fi - 0.5).abs() > 0.02).sum()), 57)

    def test_07_holm_family_and_legacy_c3(self):
        src = _src("07_statistics_v2_r3.py")
        self.assertIn('groupby(["subset", "comparison"]', src)
        self.assertIn('legacy_motion_category_c3_reference', src)
        self.assertIn('legacy_retained_clean_High', src)
        self.assertIn('IFNet.block0(scale=8)', src)
        t = pd.read_csv(ROOT / "04_TRIPLETS" / "v2" / "test_triplets_v2.csv")
        clean = t[t.route_v2 == "retained_clean"]
        self.assertEqual(len(clean), 8786)
        self.assertEqual(clean.motion_category.value_counts().to_dict(), {"Low": 5252, "High": 3534})
        # legacy split is definitionally the val HM split used for checkpoint selection
        v = pd.read_csv(ROOT / "05_PATCHES_384" / "val_1080p" / "val_manifest.csv")
        self.assertTrue((v.is_high_motion == v.motion_category.eq("High")).all())
        self.assertEqual(int(v.is_high_motion.sum()), 211)

    def test_08_r3_branch_safe_load_and_single_probe(self):
        src = _src("08_test_inference_v2_r3.py")
        i = src.index("r3_colab_20ep")
        self.assertIn("weights_only=True", src)
        self.assertIn("load_state_dict(sd, strict=True)", src)
        self.assertIn("_run_fixed_scale(a, c, t_tensor, routed)", src)
        self.assertGreater(i, 0)

    def test_09_labels_and_notes(self):
        src = _src("09_make_figures_v2_r3.py")
        self.assertIn("Probe Kasar IFNet.block0 (<400 px vs >=400 px", src)
        self.assertIn("OpenCV", src)
        self.assertIn("legacy_motion_category_c3_reference", src)

    def test_readme_blockers_closed(self):
        md = _src("README_URUTAN_RUN_V2.md")
        self.assertIn("45.103 / 8.935 / 8.938", md)
        self.assertNotIn("44.590 / 8.875", md)
        self.assertIn("HISTORIS BEKU", md)
        self.assertIn("cv2.VideoCapture", md)
        self.assertIn("08c_extract_best_comparison_frame_by_method.py", md)
        # no runnable command line invokes the destructive v1 scripts
        for line in md.splitlines():
            if line.strip().startswith("python"):
                for bad in ("02_preprocessing.py", "03_split_dataset.py", "04_make_patches.py"):
                    self.assertNotIn(bad, line)


class TestFrameByMethod(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.man = json.loads((FGM / "selected_frame_manifest.json").read_text(encoding="utf-8"))

    def test_inventory_and_headers(self):
        from PIL import Image
        files = sorted(p.name for p in FGM.iterdir() if p.is_file())
        self.assertEqual(len(files), 23)
        pngs = [f for f in files if f.endswith(".png") and not f.startswith("99_")]
        self.assertEqual(len(pngs), 20)
        for f in pngs:
            with Image.open(FGM / f) as im:
                self.assertEqual((im.size, im.mode), ((1920, 1080), "RGB"), f)
        self.assertEqual(self.man["frame_idx"], 15)
        self.assertEqual((self.man["frame_a_idx"], self.man["frame_c_idx"]), (14, 16))
        self.assertEqual(len(self.man["methods"]), 18)
        for k, m in self.man["methods"].items():
            self.assertEqual(_sha(FGM / m["filename"]), m["sha256"], k)

    @unittest.skipUnless(_ffmpeg(), "ffmpeg not found")
    def test_pngs_are_synthesized_idx15(self):
        from PIL import Image
        mp4s = sorted(SCENE.glob("*.mp4"))
        self.assertEqual(len(mp4s), 18)
        a_ref = np.asarray(Image.open(FGM / "00_REFERENSI_FrameA_Sebelum.png").convert("RGB"))
        c_ref = np.asarray(Image.open(FGM / "00_REFERENSI_FrameC_Sesudah.png").convert("RGB"))
        mids = {}
        for mp4 in mp4s:
            fr = _decode(mp4, 17).astype(int)
            if mp4.name.startswith("01_"):  # references were cut from method 01's stream
                self.assertEqual(np.abs(fr[14] - a_ref).max(), 0)
                self.assertEqual(np.abs(fr[16] - c_ref).max(), 0)
            # other streams carry the same anchors up to per-video x264 noise
            enc = max(np.abs(fr[14] - a_ref).mean(), np.abs(fr[16] - c_ref).mean())
            self.assertLess(enc, 1.5, mp4.name)
            png = np.asarray(Image.open(FGM / f"{mp4.stem}.png").convert("RGB")).astype(int)
            self.assertEqual(np.abs(fr[15] - png).max(), 0, mp4.name)
            # idx15 is not a copy of A or C: distance is several times the encode noise
            self.assertGreater(min(np.abs(png - fr[14]).mean(), np.abs(png - fr[16]).mean()), 4 * max(enc, 1.0),
                               mp4.name)
            mids[mp4.stem] = hashlib.sha256(png.astype(np.uint8).tobytes()).hexdigest()
        dup = {}
        for k, h in mids.items():
            dup.setdefault(h, []).append(k[:2])
        groups = sorted(sorted(g) for g in dup.values() if len(g) > 1)
        # only known identity: 01==03 (scene not routed by tau, adaptive falls back to s=1.0)
        self.assertEqual(groups, [["01", "03"]])

    def test_showcase_mp4_count_intact(self):
        for sub in ("BY_CLIP_SAME_SCENE", "BY_METHOD"):
            self.assertEqual(len(list((SHOW / sub).rglob("*.mp4"))), 72, sub)


class TestProtected(unittest.TestCase):
    def test_protected_hashes(self):
        for p, h in PROTECTED.items():
            self.assertEqual(_sha(p), h, str(p))

    def test_colab_tar_hash(self):
        # bundle was intentionally rebuilt with clean crops + Val-1200 (wave 22); hash must match its manifest
        man = json.loads((TAR.parent / "colab_v2_r3_bundle_manifest.json").read_text(encoding="utf-8"))
        self.assertNotEqual(man["sha256"], TAR_SHA)
        self.assertEqual(_sha(TAR), man["sha256"])

    def test_figures_v2_r3_only_pretrain(self):
        from PIL import Image
        names = sorted(p.name for p in (ROOT / "09_FIGURES" / "v2_r3").iterdir())
        self.assertEqual(names, ["fig01_v2_dataset_split_and_hdr_curation.png",
                                 "fig02_v2_stage_a_c1_c2_ablation_progression.png"])
        with Image.open(ROOT / "09_FIGURES" / "v2_r3" / names[1]) as im:
            self.assertEqual(im.size, (4590, 1789))


if __name__ == "__main__":
    unittest.main()
