import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import zlib

import numpy as np
from PIL import Image


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "04h_build_clean_val_test_v3.py"
SPEC = importlib.util.spec_from_file_location("build_clean_val_test_v3", SCRIPT)
vt = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(vt)

H, W = 1080, 1920
ROI = (100, 50)


def quiet(*args, **kwargs):
    pass


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_root(root, clips):
    """clips: {clip_id: dict(split=..., franchise=..., csv_split=[splits whose v2 CSV lists it], ...)}."""
    per_csv = {s: [] for s in ("train", "val", "test")}
    census = []
    for clip_id, spec in clips.items():
        franchise = spec.get("franchise", "ANIME")
        path = spec.get("path", f"02_CLIPS_APPROVED/clips/{franchise}/{clip_id}.mp4")
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(b"mp4")
        for s in spec.get("csv_split", [spec["split"]]):
            for t, (a, b, c) in enumerate(spec.get("v2", [(0, 1, 2)])):
                per_csv[s].append({"triplet_id": f"{clip_id}_T{t:04d}", "clip_id": clip_id,
                                   "Series_Group_ID": franchise, "video_path": path, "idx_A": a, "idx_B": b,
                                   "idx_C": c, "split": s, "color_policy_v2": "sdr_bt709_explicit"})
        census.append({"clip_id": clip_id, "path": path, "franchise": franchise, "split": spec["split"],
                       "color_range": "tv", "width": spec.get("width", "1920"), "height": spec.get("height", "1080"),
                       "status": "ok", "color_policy": spec.get("policy", "sdr_bt709_explicit")})
    dummy = {"triplet_id": "X", "clip_id": "NONE", "Series_Group_ID": "N", "video_path": "n", "idx_A": 0,
             "idx_B": 1, "idx_C": 2, "split": "x", "color_policy_v2": "x"}
    for s, rows in per_csv.items():
        write_csv(root / vt.SPLIT_CSVS[s], rows or [dummy])
    write_csv(root / vt.CENSUS_CSV, census)
    manifest = {"files_sha256": {vt.SPLIT_CSVS[s].name: sha(root / vt.SPLIT_CSVS[s]) for s in per_csv},
                "source_sha256": {vt.CENSUS_CSV.as_posix(): sha(root / vt.CENSUS_CSV)}}
    (root / vt.SPLIT_MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")


class SourceValidationTests(unittest.TestCase):
    def test_zero_leakage_val_and_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_root(root, {
                "CLIP_0001": {"split": "val", "v2": [(0, 1, 2), (4, 5, 6)]},
                "CLIP_0002": {"split": "val", "policy": "hdr_pq_quarantine"},
                "CLIP_0003": {"split": "val", "width": "1280", "height": "720"},
                "CLIP_0004": {"split": "val", "csv_split": ["val", "test"]},  # listed in two splits
                "CLIP_0005": {"split": "train", "csv_split": ["val"]},  # census says train
                "CLIP_0006": {"split": "test", "franchise": "OTHER"},
                "CLIP_0007": {"split": "test", "path": "02_CLIPS_APPROVED/outside/CLIP_0007.mp4"},
                "CLIP_0008": {"split": "train"},
            })
            clips, rejected, v2 = vt.load_eligible_split_clips("val", root)
            self.assertEqual([c["clip_id"] for c in clips], ["CLIP_0001"])
            self.assertEqual(rejected, {"CLIP_0002": "not_sdr", "CLIP_0003": "not_1080p",
                                        "CLIP_0004": "leak_other_split", "CLIP_0005": "census_wrong_split"})
            self.assertEqual(v2, {("CLIP_0001", 0, 1, 2), ("CLIP_0001", 4, 5, 6)})
            clips, rejected, _ = vt.load_eligible_split_clips("test", root)
            self.assertEqual([c["clip_id"] for c in clips], ["CLIP_0006"])
            self.assertEqual(rejected, {"CLIP_0004": "leak_other_split", "CLIP_0007": "path_outside_clips"})
            with self.assertRaises(ValueError):
                vt.load_eligible_split_clips("train", root)

    def test_sha256_of_split_csvs_and_census(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_root(root, {"CLIP_0001": {"split": "val"}, "CLIP_0002": {"split": "test"}})
            for rel in (vt.SPLIT_CSVS["val"], vt.SPLIT_CSVS["train"], vt.CENSUS_CSV):
                with self.subTest(rel=str(rel)):
                    original = (root / rel).read_bytes()
                    (root / rel).write_bytes(original + b"\n")
                    with self.assertRaisesRegex(ValueError, "SHA-256"):
                        vt.load_eligible_split_clips("val", root)
                    (root / rel).write_bytes(original)
            self.assertEqual(len(vt.load_eligible_split_clips("val", root)[0]), 1)


class FakeClip:
    """Distinct 1080p frames (no holds) with a fake detector and a fake v5 assessment."""

    def __init__(self, clip_id, n=7):
        rng = np.random.default_rng(zlib.crc32(clip_id.encode()))
        coarse = rng.integers(0, 256, (H // 8, W // 8, 3), dtype=np.uint8)
        base = np.repeat(np.repeat(coarse, 8, axis=0), 8, axis=1)  # blocky texture: cheap lossless WebP
        # each frame slides the texture: same colour histogram (no scene cut), large thumbnail change
        self.frames = [np.ascontiguousarray(np.roll(base, 24 * i, axis=1)) for i in range(n)]
        self.ids = {id(f): i for i, f in enumerate(self.frames)}


class Harness:
    def __init__(self, clips):
        self.fakes = {c["clip_id"]: FakeClip(c["clip_id"]) for c in clips}
        self.decoded = []

    def decode(self, clip):
        self.decoded.append(clip["clip_id"])
        return self.fakes[clip["clip_id"]].frames

    def assess(self, triple, detections, segmenter):
        return {"reason": "accepted", "crop": ROI, "tracks_considered": 1, "box_bridge": "strong",
                "deform_mae_ab": 10.0, "deform_mae_bc": 11.0, "seg_status": "disabled"}


def fake_clips(split="val", n=2, groups=("ANIME_X",)):
    return [{"clip_id": f"CLIP_{i:04d}", "Series_Group_ID": groups[i % len(groups)],
             "video_path": f"02_CLIPS_APPROVED/clips/A/CLIP_{i:04d}.mp4", "path": "p", "abs_path": "p",
             "color_range": "tv", "width": W, "height": H} for i in range(1, n + 1)]


class RunSplitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name) / "out"

    def tearDown(self):
        self.tmp.cleanup()

    def run_split(self, split, clips, harness, resume=False, **kw):
        if not resume:
            vt.prepare_split_output(self.out, split, overwrite=self.out.exists())
        return vt.run_split(clips, self.out, split, detector=lambda f: [(0, 0, 10, 10, 0.9)],
                            v2_triplets=kw.pop("v2", frozenset()), decode_fn=harness.decode,
                            assess_fn=harness.assess, resume=resume, log=quiet, **kw)

    def read_manifest(self, name):
        with open(self.out / name, encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            return reader.fieldnames, list(reader)

    def test_val_saves_full_1080p_frames_pixel_exact(self):
        clips = fake_clips("val", 1)
        harness = Harness(clips)
        records = self.run_split("val", clips, harness, v2={("CLIP_0001", 0, 1, 2)})
        fields, rows = self.read_manifest("val_v3_clean_manifest.csv")
        self.assertEqual(fields, vt.MANIFEST_COLUMNS)
        self.assertEqual([(r["idx_A"], r["idx_C"]) for r in rows], [("0", "2"), ("6", "8")][:len(rows)])
        self.assertEqual(rows[0]["in_v2_manifest"], "True")
        self.assertTrue(all(r["in_v2_manifest"] == "False" for r in rows[1:]))
        frames = harness.fakes["CLIP_0001"].frames
        for row in rows:
            self.assertEqual((row["x0"], row["y0"], row["crop_size"]), (str(ROI[0]), str(ROI[1]), "576"))
            self.assertEqual((row["frame_width"], row["frame_height"]), ("1920", "1080"))
            self.assertTrue(row["rel_A"].startswith("frames/ANIME_X/CLIP_0001/"))
            for k, i in zip("ABC", (row["idx_A"], row["idx_B"], row["idx_C"])):
                with Image.open(self.out / row[f"rel_{k}"]) as image:
                    np.testing.assert_array_equal(np.asarray(image.convert("RGB")), frames[int(i)])
        self.assertEqual(list(self.out.rglob("*.tmp.webp")), [])
        sheets = sorted(p.name for p in (self.out / "audit_sheets").iterdir())
        self.assertEqual(sheets, ["00_AUDIT_VAL_ALL_SUMMARY.png", "00_AUDIT_VAL_ANIME_X.png"])
        self.assertEqual(harness.decoded, ["CLIP_0001"])  # audit read saved frames, no re-decode
        self.assertEqual(records["CLIP_0001"]["config"]["split"], "val")

    def test_test_manifest_only_writes_no_frames(self):
        clips = fake_clips("test", 3, groups=("ANIME_X", "ANIME_Y"))
        harness = Harness(clips)
        self.run_split("test", clips, harness)
        self.assertEqual(list(self.out.rglob("*.webp")), [])
        self.assertFalse((self.out / vt.FRAMES_DIR).exists())
        _, rows = self.read_manifest("test_v3_clean_manifest.csv")
        self.assertTrue(rows)
        self.assertTrue(all(r["rel_A"] == r["rel_B"] == r["rel_C"] == "" for r in rows))
        sheets = sorted(p.name for p in (self.out / "audit_sheets").iterdir())
        self.assertEqual(sheets, ["00_AUDIT_TEST_ALL_SUMMARY.png", "00_AUDIT_TEST_ANIME_X.png",
                                  "00_AUDIT_TEST_ANIME_Y.png"])
        # mining decodes each clip once; audit re-decodes only sampled clips, once each
        self.assertEqual(harness.decoded[:3], ["CLIP_0001", "CLIP_0002", "CLIP_0003"])
        self.assertEqual(sorted(harness.decoded[3:]), ["CLIP_0001", "CLIP_0002", "CLIP_0003"])
        harness.decoded.clear()
        self.run_split("test", clips, harness, resume=True)
        self.assertEqual(sorted(harness.decoded), ["CLIP_0001", "CLIP_0002", "CLIP_0003"])  # audit only
        self.assertEqual(len(self.read_manifest("test_v3_clean_manifest.csv")[1]), len(rows))

    def test_resume_across_config_redoes_and_cleans_frames(self):
        clips = fake_clips("val", 2)
        harness = Harness(clips)
        old = self.run_split("val", clips, harness, min_gap=0)
        old_rels = {r["rel_A"] for rec in old.values() for r in rec["rows"]}
        harness.decoded.clear()
        new = self.run_split("val", clips, harness, resume=True)  # default min_gap 4
        self.assertEqual(harness.decoded, ["CLIP_0001", "CLIP_0002"])
        new_rels = {r["rel_A"] for rec in new.values() for r in rec["rows"]}
        self.assertTrue(old_rels - new_rels)
        for rel in old_rels - new_rels:
            self.assertFalse((self.out / rel).exists())
        harness.decoded.clear()
        self.run_split("val", clips, harness, resume=True)
        self.assertEqual(harness.decoded, [])
        with mock.patch.object(vt.build, "HOLD_THUMB", 9.9):  # 04g pre-filter constant is fingerprinted
            self.run_split("val", clips, harness, resume=True)
        self.assertEqual(harness.decoded, ["CLIP_0001", "CLIP_0002"])
        harness.decoded.clear()
        self.run_split("val", clips, harness, resume=True, save_frames=False)  # mode switch also redoes
        self.assertEqual(harness.decoded[:2], ["CLIP_0001", "CLIP_0002"])
        self.assertFalse(any((self.out / vt.FRAMES_DIR).rglob("*.webp")))

    def test_mining_failure_keeps_previous_frames(self):
        clips = fake_clips("val", 1)
        harness = Harness(clips)
        self.run_split("val", clips, harness, min_gap=0)
        before = sorted(p.name for p in (self.out / vt.FRAMES_DIR).rglob("*.webp"))
        self.assertTrue(before)

        def boom(*args, **kwargs):
            raise RuntimeError("mining crashed")

        with mock.patch.object(vt.build, "mine_clip_triplets", side_effect=boom), \
                self.assertRaisesRegex(RuntimeError, "mining crashed"):
            self.run_split("val", clips, harness, resume=True)
        self.assertEqual(sorted(p.name for p in (self.out / vt.FRAMES_DIR).rglob("*.webp")), before)

    def test_min_gap_default_is_four(self):
        clips = fake_clips("val", 1)
        records = self.run_split("val", clips, Harness(clips))
        idx = [(r["idx_A"], r["idx_C"]) for r in records["CLIP_0001"]["rows"]]
        self.assertEqual(idx, [(0, 2)])  # next candidate would start at 2 + 4 = 6, needs frames 6..8 (n=7)
        self.assertEqual(records["CLIP_0001"]["config"]["min_gap"], 4)


class RemoveGuardTests(unittest.TestCase):
    def test_refuses_unsafe_names_and_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            (out / vt.FRAMES_DIR).mkdir(parents=True)
            for bad in ({"Series_Group_ID": "..", "clip_id": "C"}, {"Series_Group_ID": "A", "clip_id": "../x"},
                        {"Series_Group_ID": "A", "clip_id": ""}):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    vt.remove_clip_frames(out, bad)
            self.assertFalse(vt.remove_clip_frames(out, {"Series_Group_ID": "A", "clip_id": "CLIP_1"}))
            real_dir = out / vt.FRAMES_DIR / "A" / "CLIP_3"
            real_dir.mkdir(parents=True)
            with mock.patch.object(Path, "is_symlink", return_value=True), \
                    self.assertRaisesRegex(ValueError, "symlink"):  # guard checked even without OS symlinks
                vt.remove_clip_frames(out, {"Series_Group_ID": "A", "clip_id": "CLIP_3"})
            self.assertTrue(real_dir.is_dir())
            self.assertTrue(vt.remove_clip_frames(out, {"Series_Group_ID": "A", "clip_id": "CLIP_3"}))
            self.assertFalse(real_dir.exists())
            victim = Path(tmp) / "victim"
            victim.mkdir()
            (victim / "keep.txt").write_text("x", encoding="utf-8")
            link = out / vt.FRAMES_DIR / "A" / "CLIP_2"
            link.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.symlink(victim, link, target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest("symlink tidak diizinkan di lingkungan ini")
            with self.assertRaisesRegex(ValueError, "symlink"):
                vt.remove_clip_frames(out, {"Series_Group_ID": "A", "clip_id": "CLIP_2"})
            self.assertTrue((victim / "keep.txt").is_file())


class SplitOutputGuardTests(unittest.TestCase):
    def test_refuses_04g_train_output_and_train_manifest(self):
        train = vt.build.DEFAULT_OUTPUT
        for bad in (train, train / "val_1080p_v3", train.parent):
            with self.subTest(bad=str(bad)), self.assertRaisesRegex(ValueError, "Train 04g"):
                vt.prepare_split_output(bad, "val", overwrite=True)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "o"
            out.mkdir()
            (out / vt.build.MANIFEST_NAME).write_text("x", encoding="utf-8")
            (out / vt.MARKER_NAME).write_text(json.dumps({"tool": "04h", "split": "val"}), encoding="utf-8")
            for kw in ({"overwrite": True}, {"resume": True}):
                with self.subTest(kw=kw), self.assertRaisesRegex(ValueError, "manifest Train"):
                    vt.prepare_split_output(out, "val", **kw)
            self.assertTrue((out / vt.build.MANIFEST_NAME).is_file())

    def test_marker_separates_splits_and_foreign_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "val"
            vt.prepare_split_output(out, "val")
            self.assertEqual(json.loads((out / vt.MARKER_NAME).read_text(encoding="utf-8")),
                             {"tool": "04h", "split": "val"})
            (out / vt.PROGRESS_NAME).write_text("", encoding="utf-8")
            self.assertEqual(vt.prepare_split_output(out, "val", resume=True), out)
            with self.assertRaisesRegex(FileExistsError, "--resume"):
                vt.prepare_split_output(out, "val")
            for kw in ({"overwrite": True}, {"resume": True}):
                with self.subTest(kw=kw), self.assertRaisesRegex(FileExistsError, "bukan keluaran 04h split test"):
                    vt.prepare_split_output(out, "test", **kw)  # val folder is never reused for test
            self.assertTrue((out / vt.PROGRESS_NAME).is_file())
            foreign = Path(tmp) / "foreign"
            foreign.mkdir()
            (foreign / vt.PROGRESS_NAME).write_text("", encoding="utf-8")  # e.g. a 04g-style folder
            for kw in ({"overwrite": True}, {"resume": True}):
                with self.subTest(kw=kw), self.assertRaisesRegex(FileExistsError, "bukan keluaran 04h"):
                    vt.prepare_split_output(foreign, "val", **kw)
            self.assertTrue((foreign / vt.PROGRESS_NAME).is_file())
            vt.prepare_split_output(out, "val", overwrite=True)
            self.assertEqual(sorted(p.name for p in out.iterdir()), [vt.MARKER_NAME])
            with self.assertRaises(ValueError):
                vt.prepare_split_output(out, "val", resume=True, overwrite=True)

    def test_default_output_for_test_with_frames(self):
        rel = lambda p: p.relative_to(vt.ROOT).as_posix()
        self.assertEqual(rel(vt.default_output("test", False)), "04_TRIPLETS/v3_eval/test_v3_clean")
        self.assertEqual(rel(vt.default_output("test", True)), "05_PATCHES_V3_EVAL/test_1080p_v3")
        self.assertEqual(rel(vt.default_output("val", True)), "05_PATCHES_V3_EVAL/val_1080p_v3")
        self.assertEqual(rel(vt.default_output("val", False)), "05_PATCHES_V3_EVAL/val_1080p_v3")
        captured = {}
        with mock.patch.object(vt, "load_eligible_split_clips", return_value=([], {}, set())), \
                mock.patch.object(vt.pilot, "PersonDetector"), \
                mock.patch.object(vt, "prepare_split_output", side_effect=lambda o, *a: captured.setdefault("o", o)), \
                mock.patch.object(vt, "run_split"), mock.patch("builtins.print"):
            vt.main(["--split", "test", "--save-frames", "--no-seg"])
        self.assertEqual(rel(captured["o"]), "05_PATCHES_V3_EVAL/test_1080p_v3")
        self.assertFalse(Path(captured["o"]).resolve().is_relative_to((vt.ROOT / "04_TRIPLETS").resolve()))


class ConfigAndCliTests(unittest.TestCase):
    def test_config_contents_are_json_stable(self):
        config = vt.build_config("test", False, None, 6, 4, True, 0)
        self.assertEqual(config, json.loads(json.dumps(config)))
        self.assertEqual((config["split"], config["save_frames"], config["seg"], config["min_gap"]),
                         ("test", False, False, 4))
        self.assertEqual(config["filter"], vt.build.filter_fingerprint())
        self.assertEqual(config["prefilter"]["THUMB_SIZE"], list(vt.build.THUMB_SIZE))
        self.assertIn("STEP2_REASONS", config["prefilter"])

    def test_parser_defaults_and_exclusive_frame_flags(self):
        parser = vt.build_parser()
        args = parser.parse_args(["--split", "val"])
        self.assertEqual((args.save_frames, args.min_gap, args.max_per_clip, args.sample_per_anime,
                          args.cv_threads, args.webp_quality), (None, 4, 6, 0, 0, 0))
        self.assertTrue(parser.parse_args(["--split", "test", "--save-frames"]).save_frames)
        self.assertFalse(parser.parse_args(["--split", "val", "--manifest-only"]).save_frames)
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            parser.parse_args(["--split", "val", "--save-frames", "--manifest-only"])
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            parser.parse_args([])
        self.assertTrue(vt.SPLITS["val"]["save_frames"])
        self.assertFalse(vt.SPLITS["test"]["save_frames"])
        self.assertEqual(vt.SPLITS["test"]["output"].relative_to(vt.ROOT).as_posix(), "04_TRIPLETS/v3_eval/test_v3_clean")
        val_out = vt.SPLITS["val"]["output"]
        self.assertEqual(val_out.relative_to(vt.ROOT).as_posix(), "05_PATCHES_V3_EVAL/val_1080p_v3")
        train_out = vt.build.DEFAULT_OUTPUT.resolve()
        for out in (val_out, vt.SPLITS["test"]["output"]):  # never inside the 04g output (04g --overwrite)
            self.assertFalse(out.resolve().is_relative_to(train_out))

    def test_main_sampling_order_defaults_and_fail_fast(self):
        clips = [{"clip_id": f"CLIP_{i:04d}", "Series_Group_ID": g} for i, g in enumerate("AAAABBBBCCCC")]
        captured = {}

        def fake_run(clips_, output, split, detector, segmenter, v2, save_frames, **kw):
            captured.update(clips=clips_, split=split, save_frames=save_frames, output=output, **kw)

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(vt, "load_eligible_split_clips", return_value=(clips, {}, set())), \
                mock.patch.object(vt.pilot, "PersonDetector"), \
                mock.patch.object(vt, "run_split", side_effect=fake_run), \
                mock.patch.object(vt.cv2, "setNumThreads") as threads, mock.patch("builtins.print"):
            out = Path(tmp) / "o"
            vt.main(["--split", "test", "--output", str(out), "--no-seg", "--sample-per-anime", "2",
                     "--limit-clips", "3"])
            self.assertEqual([c["Series_Group_ID"] for c in captured["clips"]], ["A", "B", "C"])
            self.assertEqual((captured["split"], captured["save_frames"], captured["min_gap"]), ("test", False, 4))
            threads.assert_not_called()
            fresh = Path(tmp) / "never"
            with mock.patch.object(vt.pilot, "PersonDetector", side_effect=RuntimeError("no cuda")), \
                    self.assertRaisesRegex(RuntimeError, "no cuda"):
                vt.main(["--split", "val", "--output", str(fresh), "--device", "cuda", "--no-seg"])
            self.assertFalse(fresh.exists())  # model failure never creates the output folder


if __name__ == "__main__":
    unittest.main()
