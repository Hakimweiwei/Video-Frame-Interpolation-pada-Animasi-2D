import importlib
import unittest

import numpy as np

pack = importlib.import_module("scripts.04c_pack_colab_v2_r3")


class CropTest(unittest.TestCase):
    def test_active_window_rejects_a_repeated_frame(self):
        a = np.zeros((720, 960, 3), dtype=np.uint8)
        b, c = a.copy(), a.copy()
        c[600:660, 810:900] = 255
        self.assertIsNone(pack.active_window(a, b, c))

    def test_active_window_accepts_distinct_textured_content(self):
        rng = np.random.default_rng(8)
        images = [rng.integers(0, 256, (576, 576, 3), dtype=np.uint8) for _ in range(3)]
        self.assertEqual(pack.active_window(*images), (0, 0))

    def test_active_window_rejects_repeated_pose_with_camera_shift(self):
        rng = np.random.default_rng(9)
        a = rng.integers(0, 256, (576, 576, 3), dtype=np.uint8)
        b = np.roll(a, 12, axis=1)
        c = rng.integers(0, 256, (576, 576, 3), dtype=np.uint8)
        self.assertFalse(np.array_equal(a, b))
        self.assertIsNone(pack.active_window(a, b, c))

    def test_active_window_rejects_repeated_endpoints(self):
        rng = np.random.default_rng(10)
        a, b = [rng.integers(0, 256, (576, 576, 3), dtype=np.uint8) for _ in range(2)]
        self.assertIsNone(pack.active_window(a, b, a))

    def test_encoded_triplet_rejects_repeated_pixels(self):
        rng = np.random.default_rng(11)
        frames = rng.integers(0, 256, (3, 576, 576, 3), dtype=np.uint8)
        payload = [(letter, pack.cv2.imencode(".webp", frame)[1].tobytes())
                   for letter, frame in zip("ABC", frames)]
        self.assertTrue(pack.encoded_core_valid(payload, .5))
        self.assertFalse(pack.encoded_core_valid([payload[0], payload[0], payload[2]], .5))

    def test_train_membership(self):
        rows, _, _ = pack.inputs()
        self.assertEqual(len(rows), 44590)
        self.assertEqual(len({r["clip_id"] for r in rows}), 3592)
        self.assertTrue(all("MotionAsymmetry" not in r["rejection_reason"] for r in rows))


class RunnerTest(unittest.TestCase):
    def test_cpu_smoke_resume(self):
        import os
        import subprocess
        import sys

        result = subprocess.run(
            [sys.executable, "-B", "-m", "scripts.05_train_rife_v2_r3", "--smoke"],
            cwd=pack.ROOT, env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"},
            capture_output=True, text=True, timeout=180,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Resumed epoch 2, batch 1", result.stdout)
        self.assertIn("R3 training + evaluation + resume smoke passed.", result.stdout)

    def test_colab_notebook_structure(self):
        import json

        notebook = json.loads((pack.ROOT / "colab_train_runner_v2_r3.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(notebook["nbformat"], 4)
        self.assertEqual(notebook["metadata"]["accelerator"], "GPU")
        code = []
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                self.assertIsNone(cell["execution_count"])
                source = "".join(cell["source"])
                compile(source, cell["id"], "exec")
                code.append(source)
        self.assertEqual(len(code), 3)
        self.assertIn("REQUIRE_DAGSHUB = False", code[0])
        self.assertIn("checkpoints_v2_r3_clean", code[0])
        self.assertIn("EPOCHS = 50", code[0])
        self.assertIn("vfi_work", code[0])
        self.assertIn(".part_*", code[1])
        self.assertIn("filter='data'", code[1])
        self.assertIn("--resume", code[2])
        self.assertIn("--auto-disconnect-colab", code[2])


class BundleTest(unittest.TestCase):
    def test_complete_archive_header_and_provenance(self):
        import json
        from pathlib import PurePosixPath
        import tarfile

        manifest_path = pack.OUT / "colab_v2_r3_bundle_manifest.json"
        if not manifest_path.is_file():
            self.skipTest("Full packing is still pending")
        archive_path = pack.OUT / pack.TAR_NAME
        csv_path = pack.OUT / pack.TRAIN_CSV
        self.assertTrue(all((pack.ROOT / path).is_file() for path in (
            "scripts/04c_pack_colab_v2_r3.py", "scripts/05_train_rife_v2_r3.py",
            "colab_train_runner_v2_r3.ipynb", "tests/test_colab_v2_r3_pipeline.py",
        )))
        summary = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertTrue(summary["encoded_pan_checked"])
        self.assertEqual(summary["bytes"], archive_path.stat().st_size)
        self.assertEqual(summary["train_crop_manifest_sha256"], pack.sha(csv_path))
        self.assertEqual((summary["hdr_clips"], summary["test_leakage"]), (0, 0))
        self.assertRegex(summary["sha256"], r"^[a-f0-9]{64}$")
        source_train, source_val, colors = pack.inputs()
        rows = pack.read(csv_path)
        self.assertEqual(len(rows), summary["train_triplets"])
        self.assertGreater(len(rows), 0)
        self.assertEqual(len({r["triplet_id"] for r in rows}), len(rows))
        self.assertLessEqual({r["triplet_id"] for r in rows}, {r["triplet_id"] for r in source_train})
        self.assertEqual(len({r["clip_id"] for r in rows}), summary["train_clips"])
        self.assertEqual(len(source_train) - len(rows), summary["train_rejected"])
        self.assertEqual(sum(abs(float(r["t_pts"]) - .5) > .02 for r in rows), summary["train_multi_t"])
        self.assertEqual(len(source_val), summary["val_triplets"])
        self.assertEqual(len({r["clip_id"] for r in source_val}), 775)
        trainer = importlib.import_module("scripts.05_train_rife_v2_r3")
        train_data, val_data, _ = trainer.load_data(pack.ROOT)
        self.assertEqual((len(train_data), len(val_data)), (len(rows), len(source_val)))
        self.assertEqual({r["shared_core"] for r in train_data}, {"456"})
        self.assertTrue(all(colors[r["clip_id"]]["color_policy"].startswith("sdr_") for r in rows))
        expected_train = {r[f"rel_{letter}"] for r in rows for letter in "ABC"}
        expected_val = {r[f"frame_{letter}_rel"] for r in source_val for letter in "ABC"}
        test_ids = {r["triplet_id"] for r in pack.read(pack.V2 / "test_triplets_v2.csv")}
        self.assertFalse(test_ids.intersection(r["triplet_id"] for r in rows + source_val))
        seen = set()
        with tarfile.open(archive_path, mode="r:") as archive:
            for member in archive:
                path = PurePosixPath(member.name)
                self.assertTrue(member.isfile() and not path.is_absolute() and ".." not in path.parts)
                self.assertNotIn(member.name, seen)
                self.assertNotIn("test_triplets", member.name.lower())
                self.assertIn(path.suffix, {".webp", ".csv", ".py", ".pkl"})
                self.assertGreater(member.size, 0)
                seen.add(member.name)
            self.assertEqual({p for p in seen if p.startswith("05_PATCHES_576_V2/train/")}, expected_train)
            self.assertEqual({p for p in seen if p.startswith("05_PATCHES_576_V2/val_1080p/") and p.endswith(".webp")}, expected_val)
            for spec in (csv_path, pack.ROOT / "scripts/05_train_rife_v2_r3.py", pack.VAL / pack.VAL_CSV):
                with archive.extractfile(spec.relative_to(pack.ROOT).as_posix()) as handle:
                    self.assertEqual(handle.read(), spec.read_bytes())
            for record in (source_val[0], source_val[299], source_val[-1]):
                for letter in "ABC":
                    rel = record[f"frame_{letter}_rel"]
                    with archive.extractfile(rel) as handle:
                        self.assertEqual(handle.read(), (pack.ROOT / rel).read_bytes())
