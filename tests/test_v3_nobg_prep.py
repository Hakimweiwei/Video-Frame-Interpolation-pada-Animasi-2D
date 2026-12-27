"""
QA #248 wave#337+#339 (wf#18, rev-2: out dir 05_PATCHES_V3_NOBG + 6 safeguards) - independent offline tests for scripts/04i_v3_nobg_prep.py (package #246, Venn).
Written by Claude1. Synthetic data only, in TemporaryDirectory: no GPU, no ONNX, no ffmpeg/video decode,
no image opened by an LLM. The real Train v3 manifest is only read (CSV) for the `select` determinism check.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import importlib.util
import json
import os
import random
import subprocess
import sys
import tempfile
import time
import unittest
import contextlib
import io
from unittest import mock
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "04i_v3_nobg_prep.py"
REAL_TRAIN_MANIFEST = ROOT / "05_PATCHES_576_V3_CLEAN" / "train_v3_clean_manifest.csv"
REAL_OUT = ROOT / "05_PATCHES_V3_NOBG"
REAL_OLD_OUT = ROOT / "05_PATCHES_576_V3_CLEAN" / "train tanpa BG"
WATCHED = [SCRIPT, REAL_TRAIN_MANIFEST]
_BEFORE: dict = {}

_spec = importlib.util.spec_from_file_location("qa_04i_v3_nobg_prep", SCRIPT)
m = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = m  # 04i uses @dataclass + postponed annotations -> module must be registered
_spec.loader.exec_module(m)

ANIME = "DEMON_SLAYER"
CLIP = "CLIP_9001"
H, W, X0, Y0 = 600, 700, 10, 10
IDX = (10, 11, 12)


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _dir_state(d: Path):
    if not d.exists():
        return (False, ())
    return (True, tuple(sorted((p.relative_to(d).as_posix(), p.stat().st_size, p.stat().st_mtime_ns)
                               for p in d.rglob("*") if p.is_file())))


def setUpModule():
    for p in WATCHED:
        _BEFORE[p] = _sha(p)
    _BEFORE["out"] = _dir_state(REAL_OUT)
    _BEFORE["old_out"] = _dir_state(REAL_OLD_OUT)


def tearDownModule():
    changed = [str(p) for p in WATCHED if _sha(p) != _BEFORE[p]]
    if _dir_state(REAL_OUT) != _BEFORE["out"]:
        changed.append(str(REAL_OUT))
    if _dir_state(REAL_OLD_OUT) != _BEFORE["old_out"]:
        changed.append(str(REAL_OLD_OUT))
    if changed:
        raise AssertionError(f"QA suite mutated watched paths: {changed}")


# --------------------------------------------------------------------------- synthetic fixtures
def _background(seed: int, h: int, w: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    bg = cv2.GaussianBlur(rng.integers(0, 255, (h, w, 3), dtype=np.uint8), (0, 0), 3)
    return np.clip(bg.astype(np.int16) * 2 - 128, 30, 220).astype(np.uint8)  # never pure red


def make_clip(n=24, moving=False, cut_at=None, seed=0, local_pan=None):
    """Pure-red 120x120 'character' walking right over a textured background (static or panning)."""
    big = _background(seed, H, W + 6 * n)
    other = _background(seed + 99, H, W)[..., ::-1].copy()
    other[..., 2] = 250  # very different hue for a hard scene cut
    frames = []
    for i in range(n):
        off = 5 * i if moving else 0
        if local_pan and i in local_pan:  # pan only on selected frames (e.g. A and C), distant frames static
            off = local_pan[i]
        f = big[:, off:off + W].copy() if not (cut_at is not None and i >= cut_at) else other.copy()
        x = 200 + 8 * i
        f[220:340, x:x + 120] = (255, 0, 0)
        frames.append(f)
    return frames


def red_alpha(frame: np.ndarray) -> np.ndarray:
    return ((frame[..., 0] == 255) & (frame[..., 1] == 0) & (frame[..., 2] == 0)).astype(np.float32)


class FakeSeg:
    def __init__(self):
        self.calls = 0

    def predict_alpha(self, frame):
        self.calls += 1
        return red_alpha(frame)


def build_fixture(td: Path, frames, tid="CLIP_9001_S1_F0010_0011_0012", webp_override=None):
    """Lay out ROOT-like dirs: clips/, Train v3 crops (lossless WebP) and a one-row pilot manifest."""
    train_root = td / "05_PATCHES_576_V3_CLEAN"
    out_dir = td / "05_PATCHES_V3_NOBG"  # rev-2: sibling folder, never inside V3_CLEAN
    clips = td / "02_CLIPS_APPROVED" / "clips"
    clips.mkdir(parents=True)
    (clips / f"{CLIP}.mp4").write_bytes(b"\0")
    crop_dir = train_root / "train" / ANIME / CLIP
    crop_dir.mkdir(parents=True)
    row = {"selection_order": 1, "batch": "calib10", "agent": "Venn", "motion_stratum": "LM",
           "core_flow_p50_mean": "20.0", "triplet_id": tid, "clip_id": CLIP, "Series_Group_ID": ANIME,
           "step": 1, "idx_A": IDX[0], "idx_B": IDX[1], "idx_C": IDX[2], "x0": X0, "y0": Y0, "crop_size": 576,
           "core_flow_p50_ab": "20", "core_flow_p50_bc": "20", "seg_status": "isnet_valid"}
    for k, i in zip("ABC", IDX):
        crop = frames[i][Y0:Y0 + 576, X0:X0 + 576]
        if webp_override and k in webp_override:
            crop = webp_override[k](crop.copy())
        Image.fromarray(crop).save(crop_dir / f"{tid}_{k}.webp", "WEBP", lossless=True, quality=0, method=0)
        row[f"rel_{k}"] = f"train/{ANIME}/{CLIP}/{tid}_{k}.webp"
    out_dir.mkdir(parents=True)
    mpath = out_dir / m.PILOT_MANIFEST_NAME
    with open(mpath, "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=m.MANIFEST_COLUMNS)
        wr.writeheader()
        wr.writerow({k: row.get(k, "") for k in m.MANIFEST_COLUMNS})
    census = {CLIP: {"clip_id": CLIP, "path": f"02_CLIPS_APPROVED/clips/{CLIP}.mp4", "color_range": "tv",
                     "width": str(W), "height": str(H)}}
    return {"root": td, "train_root": train_root, "out": out_dir, "clips": clips, "manifest": mpath,
            "row": row, "census": census, "tid": tid}


def run_prepass(fx, frames, seg=None, **kw):
    return m.run_prepass(out_dir=fx["out"], manifest_path=fx["manifest"], train_root=fx["train_root"],
                         segmenter=seg or FakeSeg(), video_loader=lambda spec: frames,
                         census_map=fx["census"], root=fx["root"], clips_dir=fx["clips"], **kw)


def load_rgba(fx, k):
    return np.array(Image.open(m.rgba_out_path(fx["out"], ANIME, CLIP, fx["tid"], k)))


def load_webp(fx, k):
    return np.array(Image.open(fx["train_root"] / fx["row"][f"rel_{k}"]).convert("RGB"))


def iou(a, b):
    return float((a & b).sum()) / max(1, int((a | b).sum()))


# --------------------------------------------------------------------------- 1. path safety & isolation
class TestPathSafety(unittest.TestCase):
    def test_validate_out_dir_rejects_protected_and_accepts_space_name(self):
        self.assertEqual(m.DEFAULT_OUT_DIR, ROOT / "05_PATCHES_V3_NOBG")
        with tempfile.TemporaryDirectory() as td:
            r = Path(td)
            for good in ("05_PATCHES_V3_NOBG", "05_PATCHES_V3_NOBG test", "train tanpa BG"):
                self.assertEqual(m.validate_out_dir(r / good, root=r).name, good)
            v3 = r / "05_PATCHES_576_V3_CLEAN"
            bad = [r, r.parent, v3, v3 / "train",
                   v3 / "train tanpa BG", v3 / "train tanpa BG" / "x", v3 / "anything",
                   Path(td + "_other") / "05_PATCHES_576_V3_CLEAN" / "train tanpa BG",
                   r / "05_PATCHES_576_V3_CLEAN" / "train" / "x",
                   r / "05_PATCHES_576_V3_CLEAN" / "train tanpa BG" / ".." / "train",
                   r / "05_PATCHES_V3_EVAL" / "a", r / "04_TRIPLETS" / "v2", r / "02_CLIPS_APPROVED" / "clips",
                   r / "05_PATCHES_576_V2" / "x", Path(td + "_other") / "04_TRIPLETS" / "z",
                   Path(td + "_other") / "train"]
            for b in bad:
                with self.assertRaises(ValueError, msg=str(b)):
                    m.validate_out_dir(b, root=r)
            f = r / "afile"
            f.write_text("x")
            with self.assertRaises(ValueError):
                m.validate_out_dir(f, root=r)

    def test_validate_out_dir_rejects_symlink(self):
        with tempfile.TemporaryDirectory() as td:
            r = Path(td)
            (r / "real").mkdir()
            link = r / "linkdir"
            try:
                os.symlink(r / "real", link, target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest("symlink tidak diizinkan di lingkungan ini")
            with self.assertRaises(ValueError):
                m.validate_out_dir(link, root=r)

    def test_safe_rel_path_blocks_traversal(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                m._safe_rel_path(Path(td), "../outside.webp")
            self.assertEqual(m._safe_rel_path(Path(td), "a/b.webp"), (Path(td) / "a" / "b.webp").resolve())

    def test_no_rmtree_and_atomic_writers(self):
        tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
        names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        self.assertNotIn("rmtree", names)
        self.assertNotIn("shutil", names)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sub" / "x.csv"
            m._atomic_write_csv(p, ["a"], [{"a": 1}])
            self.assertEqual(sorted(x.name for x in p.parent.iterdir()), ["x.csv"])  # no tmp leftovers

    def test_no_assert_statements_in_04i(self):
        tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
        self.assertEqual(sum(isinstance(n, ast.Assert) for n in ast.walk(tree)), 0)

    def test_cli_guards_overwrite_and_poly_without_frames(self):
        cases = [["cut", "--overwrite"], ["cut", "--overwrite", "--batch", "calib10"],
                 ["cut", "--poly-add", "0,0;9,0;9,9", "--triplet-id", "T"],
                 ["cut", "--poly-del", "0,0;9,0;9,9", "--agent", "Venn"]]
        for argv in cases:
            err = io.StringIO()
            with contextlib.redirect_stderr(err), self.assertRaises(SystemExit, msg=argv) as cm:
                m.main(argv)
            self.assertEqual(cm.exception.code, 2, argv)
            self.assertIn("wajib", err.getvalue(), argv)


# --------------------------------------------------------------------------- 2. select
def _synthetic_train_manifest(path: Path, seed=1):
    rng = random.Random(seed)
    rows = []
    for _, quotas in m.AGENT_ANIME_QUOTAS:
        for anime, _q in quotas:
            for i in range(90):
                p50 = [20.0, 38.0, 60.0][i % 3] + rng.random()
                rows.append({"triplet_id": f"{anime}_T{i:03d}", "clip_id": f"{anime}_C{i // 2:03d}",
                             "Series_Group_ID": anime, "step": 2, "idx_A": 0, "idx_B": 2, "idx_C": 4,
                             "x0": 0, "y0": 0, "crop_size": 576, "rel_A": "a", "rel_B": "b", "rel_C": "c",
                             "core_flow_p50_ab": p50, "core_flow_p50_bc": p50,
                             "seg_status": "isnet_valid" if i % 9 else "fallback_box"})
    rng.shuffle(rows)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    return rows


class TestSelect(unittest.TestCase):
    def _check(self, sel, bak, source_rows):
        valid = {r["triplet_id"] for r in source_rows if r["seg_status"] == "isnet_valid"}
        self.assertEqual(len(sel), 300)
        self.assertEqual(len({r["triplet_id"] for r in sel}), 300)
        self.assertTrue({r["triplet_id"] for r in sel} <= valid)
        self.assertTrue({r["triplet_id"] for r in bak} <= valid)
        self.assertFalse({r["triplet_id"] for r in sel} & {r["triplet_id"] for r in bak})
        quotas = {(a, an): q for a, qs in m.AGENT_ANIME_QUOTAS for an, q in qs}
        got = {}
        for r in sel:
            got[(r["agent"], r["Series_Group_ID"])] = got.get((r["agent"], r["Series_Group_ID"]), 0) + 1
        self.assertEqual(got, quotas)
        calib = [r for r in sel if r["batch"] == "calib10"]
        self.assertEqual(len(calib), 10)
        self.assertEqual(sorted(r["Series_Group_ID"] for r in calib), sorted(m.CALIB10_TARGET_STRATA))
        per_agent = {}
        for r in calib:
            per_agent.setdefault(r["agent"], []).append(r)
        self.assertEqual({a: len(v) for a, v in per_agent.items()}, {a: 2 for a, _ in m.AGENT_ANIME_QUOTAS})
        for r in calib:
            self.assertEqual(r["motion_stratum"], m.CALIB10_TARGET_STRATA[r["Series_Group_ID"]])
        self.assertEqual({r["motion_stratum"] for r in calib}, {"LM", "MM", "HM"})
        self.assertEqual(sum(r["batch"] == "pilot290" for r in sel), 290)

    def test_synthetic_quotas_strata_and_order_invariance(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            src = _synthetic_train_manifest(td / "t1.csv", seed=1)
            rows2 = list(src)
            random.Random(7).shuffle(rows2)
            with open(td / "t2.csv", "w", encoding="utf-8-sig", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(rows2[0]))
                wr.writeheader()
                wr.writerows(rows2)
            sel, bak = m.select_pilot300(td / "t1.csv", td / "o1", root=td)
            m.select_pilot300(td / "t2.csv", td / "o2", root=td)
            self._check(sel, bak, src)
            for name in (m.PILOT_MANIFEST_NAME, m.PILOT_BACKUPS_NAME):
                self.assertEqual(_sha(td / "o1" / name), _sha(td / "o2" / name), name)
            meta = json.loads((td / "o1" / m.PILOT_META_NAME).read_text(encoding="utf-8"))
            self.assertEqual(meta["train_manifest_sha256"], _sha(td / "t1.csv"))
            self.assertRegex(meta["train_manifest_sha256"], r"^[0-9a-f]{64}$")
            with self.assertRaises(FileExistsError):
                m.select_pilot300(td / "t1.csv", td / "o1", root=td)

    def test_real_train_v3_manifest_readonly(self):
        with tempfile.TemporaryDirectory() as td:
            src = m.read_csv_rows(REAL_TRAIN_MANIFEST)
            sel, bak = m.select_pilot300(REAL_TRAIN_MANIFEST, Path(td) / "o", root=ROOT)
            self._check(sel, bak, src)
            self.assertEqual(len({r["clip_id"] for r in sel}), 300)


# --------------------------------------------------------------------------- 3. prepass
class TestPrepass(unittest.TestCase):
    def test_static_camera_builds_cleanplate_and_logs_exact_crop(self):
        frames = make_clip(moving=False)
        with tempfile.TemporaryDirectory() as td:
            fx = build_fixture(Path(td), frames)
            seg = FakeSeg()
            res = run_prepass(fx, frames, seg=seg)
            meta = res[0]
            self.assertEqual(meta["camera_mode"], "static")
            self.assertLessEqual(meta["cam_shift_px"], 1.0)
            self.assertTrue(meta["has_cleanplate"])
            self.assertEqual(meta["crop_rgb_max_diff"], 0.0)
            self.assertEqual(meta["color_range"], "tv")
            self.assertTrue(m.prepass_cleanplate_path(fx["out"], ANIME, CLIP, fx["tid"]).is_file())
            # each 1080 frame segmented at most once (alpha cache)
            self.assertLessEqual(seg.calls, len(set(meta["plate_frame_indices"]) | set(IDX)))
            # initial cut ran: RGBA written, RGB on alpha>0 bit-identical to the Train v3 WebP
            for k, i in zip("ABC", IDX):
                rgba = load_rgba(fx, k)
                webp = load_webp(fx, k)
                kept = rgba[..., 3] > 0
                self.assertTrue(np.array_equal(rgba[..., :3][kept], webp[kept]))
                self.assertEqual(int(rgba[..., :3][~kept].max(initial=0)), 0)
                truth = red_alpha(frames[i])[Y0:Y0 + 576, X0:X0 + 576] > 0
                self.assertGreater(iou(rgba[..., 3] >= 128, truth), 0.95, k)

    def test_moving_camera_never_uses_cleanplate(self):
        frames = make_clip(moving=True)
        with tempfile.TemporaryDirectory() as td:
            fx = build_fixture(Path(td), frames)
            meta = run_prepass(fx, frames)[0]
            self.assertEqual(meta["camera_mode"], "moving")
            self.assertGreater(meta["cam_shift_px"], 1.0)
            self.assertFalse(meta["has_cleanplate"])
            self.assertFalse(m.prepass_cleanplate_path(fx["out"], ANIME, CLIP, fx["tid"]).exists())
            log = json.loads(m.cutlog_out_path(fx["out"], fx["tid"]).read_text(encoding="utf-8"))
            self.assertFalse(log["cleanplate_used"])

    def test_scene_cut_frames_excluded_from_plate(self):
        frames = make_clip(moving=False, cut_at=18)
        picks = m.select_non_target_plate_indices(frames, *IDX)
        self.assertTrue(picks)
        self.assertTrue(all(i < 18 for i in picks), picks)
        self.assertTrue(all(abs(i - IDX[1]) >= m.DEFAULT_NON_TARGET_MIN_DIST for i in picks))

    def test_crop_mismatch_is_recorded(self):
        frames = make_clip(moving=False)

        def bump(c):
            c[0, 0] = (c[0, 0].astype(np.int16) + 7).clip(0, 255).astype(np.uint8)
            return c

        with tempfile.TemporaryDirectory() as td:
            fx = build_fixture(Path(td), frames, webp_override={"B": bump})
            meta = run_prepass(fx, frames, skip_initial_cut=True)[0]
            self.assertGreater(meta["crop_rgb_max_diff_B"], 0.0)
            self.assertEqual(meta["crop_rgb_max_diff_A"], 0.0)
            # (f) rev-2: mismatch must disable the clean-plate even though the camera is static
            self.assertEqual(meta["camera_mode"], "static")
            self.assertTrue(meta["crop_rgb_mismatch"])
            self.assertFalse(meta["has_cleanplate"])
            self.assertFalse(m.prepass_cleanplate_path(fx["out"], ANIME, CLIP, fx["tid"]).exists())
            out = m.run_cut(out_dir=fx["out"], train_root=fx["train_root"], root=fx["root"],
                            params=m.CutParams(grabcut_iters=1))[0]
            self.assertFalse(out["cleanplate_used"])

    def test_local_abc_pan_is_moving_even_if_distant_frames_static(self):
        frames = make_clip(moving=False, local_pan={IDX[0]: 6, IDX[2]: 12})
        with tempfile.TemporaryDirectory() as td:
            fx = build_fixture(Path(td), frames)
            meta = run_prepass(fx, frames, skip_initial_cut=True)[0]
            self.assertEqual(meta["camera_mode"], "moving")
            self.assertGreater(meta["cam_shift_abc_px"], 1.0)
            self.assertGreater(meta["cam_shift_px"], 1.0)
            self.assertFalse(meta["has_cleanplate"])
            for k in ("cam_shift_ba_px", "cam_shift_bc_px"):
                self.assertIn(k, meta)

    def test_camera_shift_flat_and_low_response_fallbacks(self):
        a0 = np.zeros((200, 200), np.float32)
        flat = np.full((200, 200, 3), 100, np.uint8)
        self.assertEqual(m.estimate_camera_shift_px(flat, a0, flat.copy(), (0, 0), 128), 0.0)
        self.assertEqual(m.estimate_camera_shift_px(flat, a0, flat + 40, (0, 0), 128), float("inf"))
        tex = _background(3, 200, 200)
        with mock.patch.object(m.cv2, "goodFeaturesToTrack", return_value=None):
            with mock.patch.object(m.cv2, "phaseCorrelate", return_value=((3.0, 4.0), 0.01)):
                self.assertEqual(m.estimate_camera_shift_px(tex, a0, tex, (0, 0), 128), float("inf"))
            with mock.patch.object(m.cv2, "phaseCorrelate", return_value=((3.0, 4.0), 0.5)):
                self.assertAlmostEqual(m.estimate_camera_shift_px(tex, a0, tex, (0, 0), 128), 5.0)

    def test_resume_overwrite_and_skip_initial_cut(self):
        static, moving = make_clip(moving=False), make_clip(moving=True)
        with tempfile.TemporaryDirectory() as td:
            fx = build_fixture(Path(td), static)
            run_prepass(fx, static, skip_initial_cut=True)
            self.assertFalse(m.rgba_out_path(fx["out"], ANIME, CLIP, fx["tid"], "A").exists())
            with self.assertRaises(FileExistsError):
                run_prepass(fx, static, skip_initial_cut=True)
            seg = FakeSeg()
            res = run_prepass(fx, static, seg=seg, resume=True, skip_initial_cut=True)
            self.assertEqual(res, [{"triplet_id": fx["tid"], "skipped": True}])
            self.assertEqual(seg.calls, 0)
            with self.assertRaises(ValueError):
                run_prepass(fx, static, resume=True, overwrite=True)
            # overwrite static -> moving must delete the stale clean-plate
            self.assertTrue(m.prepass_cleanplate_path(fx["out"], ANIME, CLIP, fx["tid"]).exists())
            meta = run_prepass(fx, moving, overwrite=True, skip_initial_cut=True)[0]
            self.assertEqual(meta["camera_mode"], "moving")
            self.assertFalse(m.prepass_cleanplate_path(fx["out"], ANIME, CLIP, fx["tid"]).exists())
            self.assertFalse(m.prepass_cleanplate_mask_path(fx["out"], ANIME, CLIP, fx["tid"]).exists())

    def test_cuda_fail_fast_and_device_validation(self):
        class Seg:
            def __init__(self, prefer_cuda, require_cuda):
                self.require_cuda = require_cuda

            def _session(self):
                if self.require_cuda:
                    raise RuntimeError("CUDAExecutionProvider tidak tersedia")

        class Roi:
            AnimeCharacterSegmenter = Seg

        orig = m.load_roi_module
        try:
            m.load_roi_module = lambda root=m.ROOT: Roi()
            with self.assertRaises(RuntimeError):
                m.load_segmenter("cuda")
            self.assertIsInstance(m.load_segmenter("auto"), Seg)
            with self.assertRaises(ValueError):
                m.load_segmenter("gpu")
        finally:
            m.load_roi_module = orig

    def test_clip_spec_color_range_and_path_guard(self):
        with tempfile.TemporaryDirectory() as td:
            r = Path(td)
            clips = r / "02_CLIPS_APPROVED" / "clips"
            clips.mkdir(parents=True)
            (clips / "C1.mp4").write_bytes(b"\0")
            (r / "outside.mp4").write_bytes(b"\0")
            spec = m.resolve_clip_spec("C1", ANIME, {"C1": {"path": "02_CLIPS_APPROVED/clips/C1.mp4",
                                                          "color_range": "pc", "width": "1920", "height": "1080"}},
                                       root=r, clips_dir=clips)
            self.assertEqual((spec["color_range"], spec["width"]), ("pc", 1920))
            with self.assertRaises(FileNotFoundError):
                m.resolve_clip_spec("C2", ANIME, {"C2": {"path": "outside.mp4"}}, root=r, clips_dir=clips)
        src = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("decode_clip_bt709(spec, ffmpeg=ffmpeg_bin, root=root)", src)


# --------------------------------------------------------------------------- 4. cut
class TestCut(unittest.TestCase):
    def test_cut_imports_no_torch_or_onnxruntime(self):
        frames = make_clip(moving=False)
        with tempfile.TemporaryDirectory() as td:
            fx = build_fixture(Path(td), frames)
            run_prepass(fx, frames, skip_initial_cut=True)
            code = (
                "import sys, importlib.util\n"
                f"s = importlib.util.spec_from_file_location('x', r'{SCRIPT}')\n"
                "mod = importlib.util.module_from_spec(s); sys.modules['x'] = mod; s.loader.exec_module(mod)\n"
                f"mod.run_cut(out_dir=r'{fx['out']}', train_root=r'{fx['train_root']}', root=r'{fx['root']}')\n"
                "print('HEAVY=' + ','.join(k for k in ('torch', 'onnxruntime') if k in sys.modules))\n"
            )
            r = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=300)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            self.assertIn("HEAVY=\n", r.stdout + "\n")
            self.assertTrue(m.rgba_out_path(fx["out"], ANIME, CLIP, fx["tid"], "C").is_file())

    def test_static_path_vs_disable_cleanplate_and_invariants(self):
        frames = make_clip(moving=False)
        with tempfile.TemporaryDirectory() as td:
            fx = build_fixture(Path(td), frames)
            run_prepass(fx, frames, skip_initial_cut=True)
            on = m.run_cut(out_dir=fx["out"], train_root=fx["train_root"], root=fx["root"])[0]
            self.assertTrue(on["cleanplate_used"])
            for k in "ABC":
                pf = on["per_frame"][k]
                self.assertEqual((pf["kept_max_rgb_diff"], pf["solid_fg_max_rgb_diff"], pf["bg_max_rgb"]),
                                 (0.0, 0.0, 0))
            off = m.run_cut(out_dir=fx["out"], train_root=fx["train_root"], root=fx["root"], overwrite=True,
                            params=m.CutParams(disable_cleanplate=True))[0]
            self.assertFalse(off["cleanplate_used"])
            self.assertTrue(off["params"]["disable_cleanplate"])
            with self.assertRaises(FileExistsError):
                m.run_cut(out_dir=fx["out"], train_root=fx["train_root"], root=fx["root"])
            skipped = m.run_cut(out_dir=fx["out"], train_root=fx["train_root"], root=fx["root"], resume=True)
            self.assertTrue(skipped[0]["skipped"])

    def test_partial_frames_keep_other_outputs(self):
        frames = make_clip(moving=False)
        with tempfile.TemporaryDirectory() as td:
            fx = build_fixture(Path(td), frames)
            run_prepass(fx, frames)
            paths = {k: m.rgba_out_path(fx["out"], ANIME, CLIP, fx["tid"], k) for k in "ABC"}
            alphas = {k: m.alpha_out_path(fx["out"], ANIME, CLIP, fx["tid"], k) for k in "ABC"}
            before = {k: (paths[k].stat().st_mtime_ns, _sha(paths[k]), _sha(alphas[k])) for k in "BC"}
            prev = m.preview_out_path(fx["out"], ANIME, fx["tid"])
            log = m.cutlog_out_path(fx["out"], fx["tid"])
            prev_t, log_t = prev.stat().st_mtime_ns, log.stat().st_mtime_ns
            time.sleep(0.05)
            res = m.run_cut(out_dir=fx["out"], train_root=fx["train_root"], root=fx["root"],
                            triplet_id=fx["tid"], frames_to_cut=m._parse_frames_arg("a"), overwrite=True,
                            params=m.CutParams(poly_del=m.parse_polygons(["0,0;50,0;50,50;0,50"])))[0]
            for k in "BC":
                self.assertEqual((paths[k].stat().st_mtime_ns, _sha(paths[k]), _sha(alphas[k])), before[k])
            self.assertGreater(prev.stat().st_mtime_ns, prev_t)
            self.assertGreater(log.stat().st_mtime_ns, log_t)
            self.assertEqual(res["frames_processed"], ["A"])
            self.assertEqual(set(res["per_frame"]), {"A", "B", "C"})
            # (b) sequential --frames A then --frames B with different params: both kept per frame
            pa, pb = m.CutParams(grabcut_iters=1, dilate_px=1), m.CutParams(grabcut_iters=1, erode_px=1)
            m.run_cut(out_dir=fx["out"], train_root=fx["train_root"], root=fx["root"], triplet_id=fx["tid"],
                      frames_to_cut=["A"], overwrite=True, params=pa)
            res2 = m.run_cut(out_dir=fx["out"], train_root=fx["train_root"], root=fx["root"],
                             triplet_id=fx["tid"], frames_to_cut=["B"], overwrite=True, params=pb)[0]
            disk = json.loads(log.read_text(encoding="utf-8"))
            for r in (res2, disk):
                self.assertEqual(r["per_frame"]["A"]["params"], pa.to_log_dict())
                self.assertEqual(r["per_frame"]["B"]["params"], pb.to_log_dict())
                self.assertEqual(r["per_frame"]["C"]["params"], m.CutParams().to_log_dict())
                self.assertTrue(all(r["per_frame"][k]["disk_verified"] is True for k in "ABC"))
            # (a) preview strip written at full 576 tiles: 4x576 wide, 26 header + 3x576 tall
            with Image.open(prev) as im:
                self.assertEqual(im.size, (2304, 1754))
            with self.assertRaises(ValueError):
                m._parse_frames_arg("A,D")

    def test_disk_verify_fails_on_corrupted_png(self):
        frames = make_clip(moving=False)
        orig_save = m._atomic_save_png

        def corrupt_save(path, image):
            if image.mode == "RGBA":
                arr = np.array(image)
                ys, xs = np.nonzero(arr[..., 3])
                arr[ys[0], xs[0], 0] ^= 1  # flip one kept RGB bit -> on-disk PNG != WebP
                image = Image.fromarray(arr, mode="RGBA")
            return orig_save(path, image)

        with tempfile.TemporaryDirectory() as td:
            fx = build_fixture(Path(td), frames)
            run_prepass(fx, frames, skip_initial_cut=True)
            with mock.patch.object(m, "_atomic_save_png", corrupt_save):
                with self.assertRaises(RuntimeError) as cm:
                    m.run_cut(out_dir=fx["out"], train_root=fx["train_root"], root=fx["root"],
                              params=m.CutParams(grabcut_iters=1))
            self.assertIn("Verifikasi disk", str(cm.exception))
            self.assertFalse(m.cutlog_out_path(fx["out"], fx["tid"]).exists())

    def test_preview_default_tile_is_576(self):
        rgb = {k: np.zeros((64, 64, 3), np.uint8) for k in "ABC"}
        img = m.render_preview_strip("T", "static", rgb, {"A": None, "B": None, "C": None})
        self.assertEqual(img.size, (2304, 1754))

    def test_poly_del_beats_poly_add_and_malformed_polygons(self):
        rgb = np.full((64, 64, 3), 120, np.uint8)
        a = np.zeros((64, 64), np.float32)
        p = m.CutParams(grabcut_iters=0, feather_px=0, min_component_area=1,
                        poly_add=m.parse_polygons(["0,0;40,0;40,40;0,40"]),
                        poly_del=m.parse_polygons(["[[20,20],[63,20],[63,63],[20,63]]"]))
        _, alpha, _ = m.cut_frame_cpu(rgb, a, p)
        self.assertEqual(int(alpha[30, 30]), 0)   # overlap -> deleted
        self.assertEqual(int(alpha[5, 5]), 255)   # add-only region kept
        for bad in ("1,2;3,4", "1,2;3", "a,b;1,1;2,2", "[[1,2],[3,4]]", "[1,2,3]"):
            with self.assertRaises((ValueError, TypeError), msg=bad):
                m.parse_polygons([bad])
        clipped = m.parse_polygons(["-5,-5;9999,0;0,9999"])[0]
        self.assertTrue(all(0 <= x <= 575 and 0 <= y <= 575 for x, y in clipped))

    def test_degenerate_masks_do_not_crash(self):
        rng = np.random.default_rng(0)
        rgb = rng.integers(0, 255, (96, 96, 3), dtype=np.uint8)
        plate = rgb.copy()
        for a in (np.zeros((96, 96), np.float32), np.ones((96, 96), np.float32)):
            for cp in (None, plate):
                rgba, alpha, met = m.cut_frame_cpu(rgb, a, m.CutParams(), cleanplate=cp)
                self.assertEqual(rgba.shape, (96, 96, 4))
                self.assertEqual(met["bg_max_rgb"], 0)
        _, a0, _ = m.cut_frame_cpu(rgb, np.zeros((96, 96), np.float32), m.CutParams())
        self.assertEqual(int(a0.max()), 0)
        _, a1, _ = m.cut_frame_cpu(rgb, np.ones((96, 96), np.float32), m.CutParams())
        self.assertEqual(int(a1.min()), 255)
        with self.assertRaises(ValueError):
            m.cut_frame_cpu(rgb, np.zeros((10, 10), np.float32), m.CutParams())

    def test_shadow_and_bloom_guards_toggle_on_static_plate(self):
        h = w = 96
        plate = np.full((h, w, 3), 180, np.uint8)
        rgb = plate.copy()
        rgb[30:50, 30:50] = (255, 0, 0)                 # character
        rgb[70:90, 10:60] = (plate[70:90, 10:60] * 0.7).astype(np.uint8)  # floor cast shadow
        a = np.zeros((h, w), np.float32)
        a[30:50, 30:50] = 1.0
        mask = np.full((h, w), 255, np.uint8)
        _, a_on, _ = m.cut_frame_cpu(rgb, a, m.CutParams(min_component_area=50), plate, mask)
        _, a_off, _ = m.cut_frame_cpu(rgb, a, m.CutParams(min_component_area=50, shadow_guard=False), plate, mask)
        self.assertEqual(int(a_on[80, 30]), 0)          # shadow treated as background with the guard
        self.assertEqual(int(a_on[40, 40]), 255)
        self.assertGreaterEqual(int(a_off[80, 30]), int(a_on[80, 30]))
        self.assertTrue(m.is_cast_shadow(rgb, plate)[80, 30])


if __name__ == "__main__":
    unittest.main()
