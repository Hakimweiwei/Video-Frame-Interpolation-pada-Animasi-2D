import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock
import zlib

import cv2

import numpy as np
from PIL import Image


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "04g_build_clean_train_dataset_v3.py"
SPEC = importlib.util.spec_from_file_location("build_clean_v3", SCRIPT)
build = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(build)

CUT = "CUT"


def find_ffmpeg():
    """Same lookup as 04g (C:\\FFmpeg\\bin etc. via 04e), falling back to PATH."""
    try:
        found = build.resolve_ffmpeg()
    except Exception:
        found = None
    return str(found) if found else shutil.which("ffmpeg")


FFMPEG = find_ffmpeg()


def quiet(*args, **kwargs):
    pass


class SyntheticClip:
    """Frames identified by label: equal labels are identical drawings (holds), CUT is a hard scene change."""

    def __init__(self, labels, size=(90, 160)):
        self.labels = list(labels)
        self.frames, self.by_id = [], {}
        cache = {}
        for label in self.labels:
            if label not in cache:
                if label == CUT:
                    frame = np.zeros(size + (3,), np.uint8)
                    frame[..., 0] = 255  # solid red: a different shot
                else:
                    rng = np.random.default_rng(zlib.crc32(str(label).encode()))
                    frame = rng.integers(0, 256, size + (3,), dtype=np.uint8)
                cache[label] = frame
            frame = cache[label].copy()
            self.by_id[id(frame)] = label
            self.frames.append(frame)
        self.detector_calls = {}
        self.assess_calls = []

    def detector(self, frame):
        key = id(frame)
        self.detector_calls[key] = self.detector_calls.get(key, 0) + 1
        return [(0, 0, 10, 10, 0.9)]

    def assess(self, triple, detections, segmenter):
        labels = [self.by_id[id(f)] for f in triple]
        idx = tuple(next(i for i, f in enumerate(self.frames) if f is t) for t in triple)
        self.assess_calls.append(idx)
        if CUT in labels:
            return {"reason": "scene_jump"}
        if labels[0] == labels[1]:
            return {"reason": "hold_ab"}
        if labels[1] == labels[2]:
            return {"reason": "hold_bc"}
        return {"reason": "accepted", "crop": (0, 0), "tracks_considered": 1, "box_bridge": "strong",
                "deform_mae_ab": 10.0, "deform_mae_bc": 11.0, "seg_status": "disabled"}


def mine(clip, **kwargs):
    return build.mine_clip_triplets(clip.frames, clip.detector, None, assess_fn=clip.assess, **kwargs)


class MiningTests(unittest.TestCase):
    def test_1_step1_non_overlap_and_detector_cache(self):
        clip = SyntheticClip(range(10))  # on-1s, every frame a new drawing
        accepted, stats = mine(clip)
        self.assertEqual([a["idx"] for a in accepted], [(0, 1, 2), (2, 3, 4), (4, 5, 6), (6, 7, 8)])
        self.assertTrue(all(a["step"] == 1 for a in accepted))
        self.assertTrue(all(count == 1 for count in clip.detector_calls.values()))
        self.assertEqual(stats["detector_calls"], len(clip.detector_calls))
        self.assertEqual(stats["assessed_step2"], 0)

    def test_2_step2_rescues_on_twos(self):
        clip = SyntheticClip(["F0", "F0", "F1", "F1", "F2", "F2"])
        accepted, stats = mine(clip)
        self.assertEqual([(a["step"], a["idx"]) for a in accepted], [(2, (0, 2, 4))])
        self.assertEqual(stats["accepted_step2"], 1)
        self.assertNotIn((0, 1, 2), clip.assess_calls)  # thumbnail pre-filter skips the held step-1 triplet

    def test_3_hidden_cut_blocks_step2(self):
        for labels in (["F0", CUT, "F1", "F1", "F2", "F2"], ["F0", "F0", "F1", CUT, "F2", "F2"]):
            with self.subTest(labels=labels):
                clip = SyntheticClip(labels)
                accepted, stats = mine(clip)
                self.assertEqual(accepted, [])
                self.assertNotIn((0, 2, 4), clip.assess_calls)

    def test_4_on_ones_without_hold_not_forced_to_step2(self):
        clip = SyntheticClip(range(8))

        def reject_all(triple, detections, segmenter):
            clip.assess(triple, detections, segmenter)
            return {"reason": "no_character"}

        accepted, stats = build.mine_clip_triplets(clip.frames, clip.detector, None, assess_fn=reject_all)
        self.assertEqual(accepted, [])
        self.assertEqual(stats["assessed_step2"], 0)
        self.assertTrue(all(c - a == 2 for a, _, c in clip.assess_calls))

    def test_4b_holdlike_step1_rejection_enables_step2(self):
        clip = SyntheticClip(range(8))

        def rigid_step1(triple, detections, segmenter):
            result = clip.assess(triple, detections, segmenter)
            a, _, c = clip.assess_calls[-1]
            return {"reason": "rigid_pan_ab"} if c - a == 2 else result

        accepted, stats = build.mine_clip_triplets(clip.frames, clip.detector, None, assess_fn=rigid_step1)
        self.assertEqual([(a["step"], a["idx"]) for a in accepted], [(2, (0, 2, 4))])
        self.assertGreater(stats["assessed_step2"], 0)

    def test_5_max_per_clip(self):
        clip = SyntheticClip(range(20))
        accepted, _ = mine(clip, max_per_clip=2)
        self.assertEqual(len(accepted), 2)
        accepted, _ = mine(SyntheticClip(range(20)), max_per_clip=3, min_gap=1)
        self.assertEqual([a["idx"] for a in accepted], [(0, 1, 2), (3, 4, 5), (6, 7, 8)])


class V5MiningCacheTests(unittest.TestCase):
    def test_default_assess_gets_exact_per_frame_cache(self):
        clip = SyntheticClip(range(7))
        seen = []

        def fake_assess(triple, detections, segmenter, precomputed=None):
            seen.append((triple, precomputed))
            return clip.assess(triple, detections, segmenter)

        with mock.patch.object(build.pilot, "assess", side_effect=fake_assess):
            build.mine_clip_triplets(clip.frames, clip.detector, None, min_gap=0)
        self.assertTrue(seen)
        for triple, pre in seen:
            self.assertEqual(pre["hsv"], build.pilot.histogram_distances(triple))
            gray, med = pre["gray"](), pre["med"]()
            for frame, g, m in zip(triple, gray, med):
                expected = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
                np.testing.assert_array_equal(g, expected)
                np.testing.assert_array_equal(m, cv2.medianBlur(expected, 5))

    def test_lazy_caches_convert_each_frame_once(self):
        clip = SyntheticClip(range(5))
        feats = build.ClipFeatures(clip.frames, clip.detector)
        self.assertEqual((feats._gray, feats._med, feats._hsv320), ({}, {}, {}))
        first = feats.precomputed((0, 1, 2))
        second = feats.precomputed((1, 2, 3))
        self.assertIs(first["gray"]()[1], second["gray"]()[0])
        self.assertIs(first["med"]()[2], second["med"]()[1])
        self.assertIs(feats.hsv320(2), feats.hsv320(2))
        self.assertEqual(sorted(feats._gray), [0, 1, 2, 3])

    def test_custom_assess_fn_keeps_three_argument_call(self):
        clip = SyntheticClip(range(5))
        accepted, _ = build.mine_clip_triplets(clip.frames, clip.detector, None, assess_fn=clip.assess)
        self.assertTrue(accepted)


class V5OutputAndCliTests(unittest.TestCase):
    def test_lossless_webp_roundtrip_is_pixel_exact(self):
        rng = np.random.default_rng(0)
        frames = [rng.integers(0, 256, (90, 160, 3), dtype=np.uint8) for _ in range(3)]
        clip = {"clip_id": "CLIP_0001", "Series_Group_ID": "ANIME_X"}
        item = {"step": 1, "idx": (0, 1, 2), "result": {"reason": "accepted", "crop": (0, 0)}}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            calls = []
            real_save = Image.Image.save

            def spy(img, fp, fmt=None, **params):
                calls.append(params)
                return real_save(img, fp, fmt, **params)

            with mock.patch.object(Image.Image, "save", spy):
                rows = build.write_clip_crops(out, clip, frames, [item], webp_quality=0)
            self.assertEqual(calls[0], {"lossless": True, "quality": 0, "method": 0})
            expected = build.pilot.display_crops(frames, item["result"])
            for k, crop in zip("ABC", expected):
                with Image.open(out / rows[0][f"rel_{k}"]) as image:
                    np.testing.assert_array_equal(np.asarray(image.convert("RGB")), crop)
            self.assertEqual(list(out.rglob("*.tmp.webp")), [])
            calls.clear()
            with mock.patch.object(Image.Image, "save", spy):
                build.write_clip_crops(out, clip, frames, [item], webp_quality=80)
            self.assertEqual(calls[0], {"quality": 80, "method": 1})

    def test_min_gap_and_new_flag_defaults(self):
        args = build.build_parser().parse_args([])
        self.assertEqual((args.min_gap, args.sample_per_anime, args.cv_threads), (4, 0, 0))
        import inspect
        self.assertEqual(inspect.signature(build.run_build).parameters["min_gap"].default, 4)

    def test_sample_per_anime_is_balanced_and_deterministic(self):
        clips = [{"clip_id": f"CLIP_{i:04d}", "Series_Group_ID": g} for g, n in (("A", 10), ("B", 3), ("C", 6))
                 for i in range(n) for i in [i + {"A": 0, "B": 100, "C": 200}[g]]]
        picked = build.sample_clips_per_anime(clips, 4, seed=7)
        self.assertEqual(picked, build.sample_clips_per_anime(list(reversed(clips)), 4, seed=7))
        counts = {g: sum(c["Series_Group_ID"] == g for c in picked) for g in "ABC"}
        self.assertEqual(counts, {"A": 4, "B": 3, "C": 4})
        self.assertEqual([c["Series_Group_ID"] for c in picked[:3]], ["A", "B", "C"])  # round-robin
        self.assertNotEqual(picked, build.sample_clips_per_anime(clips, 4, seed=8))
        self.assertEqual(len({c["clip_id"] for c in picked}), len(picked))

    def test_main_samples_before_limit_and_leaves_cv_threads_alone(self):
        clips = [{"clip_id": f"CLIP_{i:04d}", "Series_Group_ID": g} for i, g in enumerate("AAAABBBBCCCC")]
        captured = {}

        def fake_run(clips_, output, detector, segmenter, **kw):
            captured.update(clips=clips_, **kw)

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(build, "load_eligible_train_clips", return_value=(clips, {})), \
                mock.patch.object(build.pilot, "PersonDetector"), \
                mock.patch.object(build, "run_build", side_effect=fake_run), \
                mock.patch.object(build.cv2, "setNumThreads") as threads, \
                mock.patch("builtins.print"):
            out = Path(tmp) / "o"
            build.main(["--output", str(out), "--no-seg", "--sample-per-anime", "2", "--limit-clips", "3"])
            threads.assert_not_called()
            self.assertEqual([c["Series_Group_ID"] for c in captured["clips"]], ["A", "B", "C"])
            self.assertEqual(captured["min_gap"], 4)
            build.main(["--output", str(out), "--no-seg", "--resume", "--cv-threads", "6"])
            threads.assert_called_once_with(6)


def fake_clips(n=3):
    return [{"clip_id": f"CLIP_{i:04d}", "Series_Group_ID": "ANIME_X" if i % 2 else "ANIME_Y",
             "path": f"x/{i}.mp4", "abs_path": f"x/{i}.mp4", "color_range": "tv", "width": 160, "height": 90}
            for i in range(1, n + 1)]


class BuildRunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name) / "out"
        self.decoded = []
        self.synth = {}

    def tearDown(self):
        self.tmp.cleanup()

    def decode(self, clip):
        self.decoded.append(clip["clip_id"])
        synth = SyntheticClip(range(7))
        self.synth[clip["clip_id"]] = synth
        return synth.frames

    def assess(self, triple, detections, segmenter):
        for synth in self.synth.values():
            if any(id(f) in synth.by_id for f in triple):
                return synth.assess(triple, detections, segmenter)
        raise AssertionError("unknown frames")

    def build_run(self, clips, resume=False, **kw):
        return build.run_build(clips, self.out, detector=lambda f: [(0, 0, 10, 10, 0.9)], decode_fn=self.decode,
                               assess_fn=self.assess, resume=resume, log=quiet, **kw)

    def test_resume_redoes_clips_built_with_other_settings_or_filter(self):
        clips = fake_clips(2)
        build.prepare_output(self.out)
        old = self.build_run(clips, min_gap=0)
        old_rels = {r["rel_A"] for rec in old.values() for r in rec["rows"]}
        self.decoded.clear()
        new = self.build_run(clips, resume=True, min_gap=4)
        self.assertEqual(self.decoded, ["CLIP_0001", "CLIP_0002"])  # min_gap changed: nothing reused
        new_rels = {r["rel_A"] for rec in new.values() for r in rec["rows"]}
        self.assertTrue(old_rels - new_rels)
        for rel in old_rels - new_rels:
            self.assertFalse((self.out / rel).exists())  # stale crops of the old run are removed
        self.decoded.clear()
        self.build_run(clips, resume=True, min_gap=4)
        self.assertEqual(self.decoded, [])
        self.decoded.clear()
        with mock.patch.object(build.pilot, "MIN_CORE_FLOW_P50", 99.0):  # retuned gate -> new fingerprint
            self.build_run(clips, resume=True, min_gap=4)
        self.assertEqual(self.decoded, ["CLIP_0001", "CLIP_0002"])

    def test_6_resume_and_overwrite_rules(self):
        clips = fake_clips(3)
        build.prepare_output(self.out)
        records = self.build_run(clips)
        self.assertEqual(len(records), 3)
        self.assertEqual(self.decoded, [c["clip_id"] for c in clips])
        missing = self.out / records["CLIP_0002"]["rows"][0]["rel_B"]
        missing.unlink()
        self.decoded.clear()
        build.prepare_output(self.out, resume=True)
        records = self.build_run(clips, resume=True)
        self.assertEqual(self.decoded, ["CLIP_0002"])  # only the clip with a missing crop is redone
        self.assertTrue(missing.is_file())
        self.decoded.clear()
        self.build_run(clips, resume=True)
        self.assertEqual(self.decoded, [])
        with self.assertRaises(ValueError):
            build.prepare_output(self.out, resume=True, overwrite=True)
        with self.assertRaisesRegex(FileExistsError, "--resume"):
            build.prepare_output(self.out)
        foreign = Path(self.tmp.name) / "foreign"
        foreign.mkdir()
        (foreign / "keep.txt").write_text("x", encoding="utf-8")
        with self.assertRaisesRegex(FileExistsError, "bukan keluaran 04g"):
            build.prepare_output(foreign, overwrite=True)
        with self.assertRaisesRegex(FileExistsError, "bukan keluaran 04g"):
            build.prepare_output(foreign, resume=True)
        self.assertTrue((foreign / "keep.txt").is_file())
        build.prepare_output(self.out, overwrite=True)
        self.assertEqual(list(self.out.iterdir()), [])

    def test_progress_ignores_torn_last_line(self):
        build.prepare_output(self.out)
        self.build_run(fake_clips(1))
        with open(self.out / build.PROGRESS_NAME, "a", encoding="utf-8") as file:
            file.write('{"clip_id": "CLIP_9')
        self.assertEqual(list(build.load_progress(self.out)), ["CLIP_0001"])

    def test_resume_after_torn_line_without_newline_keeps_next_clip(self):
        build.prepare_output(self.out)
        self.build_run(fake_clips(1))
        with open(self.out / build.PROGRESS_NAME, "ab") as file:
            file.write(b'{"clip_id": "CLIP_9')  # power cut mid-record: no trailing newline
        build.prepare_output(self.out, resume=True)
        self.decoded.clear()
        records = self.build_run(fake_clips(2), resume=True)
        self.assertEqual(self.decoded, ["CLIP_0002"])
        self.assertEqual(sorted(records), ["CLIP_0001", "CLIP_0002"])
        self.assertEqual(sorted(build.load_progress(self.out)), ["CLIP_0001", "CLIP_0002"])
        lines = (self.out / build.PROGRESS_NAME).read_bytes().split(b"\n")
        self.assertEqual(lines[1], b'{"clip_id": "CLIP_9')
        self.assertTrue(lines[2].startswith(b'{"clip_id": "CLIP_0002"'))

    def test_8_manifest_and_audit_sheets(self):
        build.prepare_output(self.out)
        records = self.build_run(fake_clips(3))
        with open(self.out / build.MANIFEST_NAME, encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            rows = list(reader)
        self.assertEqual(reader.fieldnames, build.MANIFEST_COLUMNS)
        self.assertEqual(len(rows), sum(len(r["rows"]) for r in records.values()))
        first = rows[0]
        self.assertEqual(first["triplet_id"], f"{first['clip_id']}_S1_F0000_0001_0002")
        self.assertTrue(first["rel_A"].startswith(f"train/{first['Series_Group_ID']}/{first['clip_id']}/"))
        for row in rows:
            for k in "ABC":
                self.assertTrue((self.out / row[f"rel_{k}"]).is_file())
        sheets = sorted(p.name for p in (self.out / "audit_sheets").iterdir())
        self.assertEqual(sheets, ["00_AUDIT_ALL_SUMMARY.png", "00_AUDIT_ANIME_X.png", "00_AUDIT_ANIME_Y.png"])


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class SourceValidationTests(unittest.TestCase):
    def make_root(self, root, census_overrides):
        clips = root / "02_CLIPS_APPROVED/clips"
        rows, census = [], []
        for clip_id, override in census_overrides.items():
            franchise = override.get("franchise", "ANIME")
            path = override.get("path", f"02_CLIPS_APPROVED/clips/{franchise}/{clip_id}.mp4")
            target = (root / path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"mp4")
            rows.append({"triplet_id": f"{clip_id}_T0001", "clip_id": clip_id, "Series_Group_ID": "ANIME",
                         "video_path": override.get("video_path", path), "split": override.get("row_split", "train"),
                         "color_policy_v2": "sdr_bt709_explicit"})
            census.append({"clip_id": clip_id, "path": path, "franchise": franchise,
                           "split": override.get("split", "train"), "color_range": "tv",
                           "width": override.get("width", "1920"), "height": override.get("height", "1080"),
                           "status": "ok", "color_policy": override.get("policy", "sdr_bt709_explicit")})
        clips.mkdir(parents=True, exist_ok=True)
        for rel, data in ((build.TRAIN_CSV, rows), (build.CENSUS_CSV, census)):
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            with open(root / rel, "w", encoding="utf-8-sig", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)
        (root / build.SPLIT_MANIFEST).write_text(
            json.dumps({"files_sha256": {"train_triplets_v2.csv": sha(root / build.TRAIN_CSV)},
                        "source_sha256": {build.CENSUS_CSV.as_posix(): sha(root / build.CENSUS_CSV)}}),
            encoding="utf-8")

    def test_census_sha256_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_root(root, {"CLIP_0001": {}})
            self.assertEqual(len(build.load_eligible_train_clips(root)[0]), 1)
            with open(root / build.CENSUS_CSV, "a", encoding="utf-8") as file:
                file.write("\n")
            with self.assertRaisesRegex(ValueError, "SHA-256 corpus_color_hdr_census.csv"):
                build.load_eligible_train_clips(root)
            manifest = json.loads((root / build.SPLIT_MANIFEST).read_text(encoding="utf-8"))
            del manifest["source_sha256"]  # older manifests without the census hash still load
            (root / build.SPLIT_MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(len(build.load_eligible_train_clips(root)[0]), 1)

    def test_7_zero_leakage_source_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_root(root, {
                "CLIP_0001": {},
                "CLIP_0002": {"split": "val"},
                "CLIP_0003": {"policy": "hdr_pq_quarantine"},
                "CLIP_0004": {"width": "1280", "height": "720"},
                "CLIP_0005": {"path": "02_CLIPS_APPROVED/outside/CLIP_0005.mp4"},
                "CLIP_0006": {"franchise": "OTHER"},
                "CLIP_0007": {"row_split": "test"},
                "CLIP_0008": {"policy": "sdr_unknown_primaries"},
            })
            clips, rejected = build.load_eligible_train_clips(root)
            self.assertEqual([c["clip_id"] for c in clips], ["CLIP_0001"])
            self.assertEqual(rejected, {"CLIP_0002": "census_not_train", "CLIP_0003": "not_sdr",
                                        "CLIP_0004": "not_1080p", "CLIP_0005": "path_outside_clips",
                                        "CLIP_0006": "franchise_mismatch", "CLIP_0007": "manifest_not_train_sdr",
                                        "CLIP_0008": "not_sdr"})
            with open(root / build.TRAIN_CSV, "a", encoding="utf-8") as file:
                file.write("tampered\n")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                build.load_eligible_train_clips(root)


@unittest.skipUnless(FFMPEG, "ffmpeg tidak tersedia (04g.resolve_ffmpeg maupun PATH)")
class DecodeTests(unittest.TestCase):
    def test_decode_full_clip_and_reject_outside_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "02_CLIPS_APPROVED/clips/ANIME/CLIP_0001.mp4"
            path.parent.mkdir(parents=True)
            subprocess.run([FFMPEG, "-v", "error", "-f", "lavfi", "-i",
                            "testsrc=size=64x36:rate=24", "-frames:v", "5", "-pix_fmt", "yuv420p", str(path)],
                           check=True, stdin=subprocess.DEVNULL)
            clip = {"clip_id": "CLIP_0001", "abs_path": str(path), "color_range": "tv", "width": 64, "height": 36}
            frames = build.decode_clip_bt709(clip, ffmpeg=FFMPEG, root=root)
            self.assertEqual(len(frames), 5)
            self.assertEqual(frames[0].shape, (36, 64, 3))
            outside = dict(clip, abs_path=str(root / "elsewhere.mp4"))
            with self.assertRaisesRegex(ValueError, "Invalid approved clip path"):
                build.decode_clip_bt709(outside, ffmpeg=FFMPEG, root=root)
            wrong_size = dict(clip, width=64, height=40)
            with self.assertRaises(ValueError):
                build.decode_clip_bt709(wrong_size, ffmpeg=FFMPEG, root=root)


if __name__ == "__main__":
    unittest.main()
