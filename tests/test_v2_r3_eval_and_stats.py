import importlib
import os
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


class EvalAndStatsTest(unittest.TestCase):
    def test_timestep_modes_and_boundary(self):
        evaluation = importlib.import_module("scripts.06_evaluate_v2_r3")
        row = dict(idx_A="10", idx_B="11", idx_C="13", t_pts="0.34")
        self.assertAlmostEqual(evaluation.choose_t(row, "frame_index"), 1/3)
        self.assertEqual(evaluation.choose_t(row, "t_pts"), 0.34)
        self.assertEqual(evaluation.flow_regime(400), "ge_400px")
        self.assertEqual(evaluation.flow_regime(399.99), "lt_400px")

    def test_one_shot_schema_in_synthetic_pipeline(self):
        env = os.environ.copy()
        fallbacks = (
            Path.home() / "AppData/Local/Microsoft/WinGet/Links/ffmpeg.exe",
            Path(r"C:\ffmpeg\bin\ffmpeg.exe"),
        )
        if os.name == "nt" and any(path.is_file() for path in fallbacks):
            env["PATH"] = os.pathsep.join(
                entry for entry in env["PATH"].split(os.pathsep)
                if not (Path(entry.strip('"')) / "ffmpeg.exe").is_file()
            )
            self.assertIsNone(shutil.which("ffmpeg", path=env["PATH"]))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for module, args in [
                ("scripts.06_evaluate_v2_r3", ["--smoke", "--out-dir", directory]),
                ("scripts.07_statistics_v2_r3", ["--smoke", "--eval-dir", directory]),
            ]:
                run = subprocess.run([sys.executable, "-B", "-m", module, *args], cwd=ROOT,
                                     capture_output=True, text=True, timeout=180, env=env)
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertTrue((root / "eval_v2_r3_manifest.json").is_file())
            gate = json.loads((root / "locked_c3_gate_verdict_v2.json").read_text(encoding="utf-8"))
            self.assertEqual(gate["status"], "test_reference_only")
            legacy = gate["legacy_motion_category_c3_reference"]
            self.assertEqual(legacy["status"], gate["status"])
            self.assertEqual(
                [check["name"] for check in legacy["checks"]],
                [check["name"] for check in gate["checks"]],
            )
            self.assertTrue(gate["checks"])
            self.assertEqual(legacy["n_triplets"], 7)
            source = pd.read_csv(root / "smoke_test_manifest.csv").set_index("triplet_id")
            candidate = pd.read_csv(root / "per_triplet_metrics_r3_colab_20ep.csv").set_index("triplet_id")
            baseline = pd.read_csv(root / "per_triplet_metrics_pre_s10.csv").set_index("triplet_id")
            hm = source.index[source["motion_tercile_v2"].eq("high")]
            legacy_hm = source.index[source["route_v2"].eq("retained_clean") & source["motion_category"].eq("High")]
            self.assertEqual((len(hm), len(legacy_hm)), (4, 3))
            for reference, ids in ((gate, hm), (legacy, legacy_hm)):
                expected = (candidate.loc[ids, "lpips"] - baseline.loc[ids, "lpips"]).mean()
                self.assertAlmostEqual(reference["inputs"]["delta_hm_lpips_mean"], expected)
            self.assertTrue((root / "summary_metrics_all_methods_v2.csv").is_file())
            report = (root / "STAGE_06_07_V2_REPORT.md").read_text(encoding="utf-8")
            for detail in (
                "Uji konfirmatori utama RQ1", "`all_8938`", "`lpips`",
                "`val_1080p`", "OpenCV", "Test v2", "zscale", "BT.709",
                "angka absolut Val dan Test tidak dibandingkan langsung",
                "`tercile`", "`legacy_retained_clean`", "`is_high_motion`",
                "`flow_lt_400px`", "`flow_ge_400px`", "`IFNet.block0(scale=8)`", "`(A, C)`",
                "`frame_index`", "`t_pts`", "0,00602",
                "per pasangan subset dan perbandingan metode",
            ):
                with self.subTest(detail=detail):
                    self.assertIn(detail, report)

    def test_holm_families_are_independent_across_subsets_and_comparisons(self):
        statistics = importlib.import_module("scripts.07_statistics_v2_r3")
        methods = (statistics.CANDIDATE, statistics.PRE, "pre_adaptive_nohead")
        frame = pd.DataFrame([
            {"clip_id": "clip1", "method": method, **dict.fromkeys(statistics.METRICS, 0.5)}
            for method in methods
        ])
        raw = (
            [0.01, 0.04, 0.02, 0.20, 0.03],
            [0.002, 0.20, 0.20, 0.20, 0.20],
            [0.03, 0.04, 0.20, 0.20, 0.20],
            [0.05, 0.20, 0.20, 0.20, 0.20],
        )
        wilcoxon = [{"p": p, "stat": 0, "r_rb": 0} for family in raw for p in family]
        with patch.object(statistics, "paired_wilcoxon", side_effect=wilcoxon):
            result = statistics.paired_metrics({"all_8938": frame, "diagnostic": frame}, methods)
        families = list(result.groupby(["subset", "comparison"], sort=False))
        self.assertEqual(len(families), 4)
        expected = (
            [0.05, 0.09, 0.08, 0.20, 0.09],
            [0.01, 0.80, 0.80, 0.80, 0.80],
            [0.15, 0.16, 0.60, 0.60, 0.60],
            [0.25, 0.80, 0.80, 0.80, 0.80],
        )
        for (key, family), values in zip(families, expected):
            with self.subTest(family=key):
                self.assertEqual(list(family["metric"]), list(statistics.METRICS))
                for actual, adjusted in zip(family["p_holm"], values):
                    self.assertAlmostEqual(actual, adjusted)

    def test_progress_requires_matching_provenance_on_resume(self):
        evaluation = importlib.import_module("scripts.06_evaluate_v2_r3")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "progress.sqlite"
            with evaluation.closing(evaluation.open_progress(path, {"model": "R3"}, False)) as db:
                with db:
                    db.execute("INSERT INTO clips VALUES (?,?,?)", ("CLIP_0001", "[]", "[]"))
            with self.assertRaises(FileExistsError):
                evaluation.open_progress(path, {"model": "R3"}, False)
            with self.assertRaises(ValueError):
                evaluation.open_progress(path, {"model": "other"}, True)
            with evaluation.closing(evaluation.open_progress(path, {"model": "R3"}, True)) as db:
                self.assertEqual(db.execute("SELECT clip FROM clips").fetchone(), ("CLIP_0001",))

    def test_production_gate_uses_training_completion_not_best_checkpoint_epoch(self):
        evaluation = importlib.import_module("scripts.06_evaluate_v2_r3")
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "best_hm_lpips.pt"
            history = checkpoint.with_name("training_history_v2_r3.csv")
            self.assertFalse(evaluation.training_complete(checkpoint))
            history.write_text("epoch,model\n0,pre_s10\n19,r3_ema\n", encoding="utf-8")
            self.assertFalse(evaluation.training_complete(checkpoint))
            history.write_text("epoch,model\n0,pre_s10\n20,r3_ema\n", encoding="utf-8")
            self.assertTrue(evaluation.training_complete(checkpoint))

    def test_production_gate_uses_planned_epoch_count(self):
        evaluation = importlib.import_module("scripts.06_evaluate_v2_r3")
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "best_hm_lpips.pt"
            last = checkpoint.with_name("last_state.pt")
            history = checkpoint.with_name("training_history_v2_r3.csv")
            history.write_text("epoch,model\n20,r3_ema\n", encoding="utf-8")
            self.assertFalse(evaluation.training_complete(checkpoint, required_epochs=50))
            for epoch, complete in ((20, False), (49, False), (50, True)):
                evaluation.torch.save({"signature": {"epochs": 50}, "progress": {"epoch": epoch}}, last)
                self.assertEqual(evaluation.training_complete(checkpoint), complete)
            self.assertFalse(evaluation.training_complete(checkpoint, required_epochs=51))
            self.assertTrue(evaluation.training_complete(checkpoint, required_epochs=50))

    def test_test_eval_packager_smoke_separates_code_and_media(self):
        packager = importlib.import_module("scripts.04d_pack_colab_v2_test_eval")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "out"
            packager.smoke(root, output)
            for archive, manifest in (
                (packager.CODE_TAR, packager.CODE_MANIFEST),
                (packager.MEDIA_TAR, packager.MEDIA_MANIFEST),
            ):
                meta = json.loads((output / manifest).read_text(encoding="utf-8"))
                with tarfile.open(output / archive) as members:
                    names = members.getnames()
                self.assertEqual(meta["member_count"], len(names))
                self.assertEqual(meta["bytes"], (output / archive).stat().st_size)
                self.assertEqual(meta["sha256"], packager.sha256(output / archive))
                self.assertEqual(meta["test_triplets_v2_sha256"], packager.sha256(root / packager.TEST))
                self.assertFalse(any("/BY_METHOD/" in name or "/_legacy" in name for name in names))
                if archive == packager.CODE_TAR:
                    self.assertIn("scripts/__init__.py", names)
                    self.assertIn(packager.TEST, names)
                    self.assertFalse(any(name.endswith(".mp4") for name in names))
                else:
                    self.assertNotIn(packager.TEST, names)
                    self.assertEqual(meta["test_clips_count"], 4)
                    self.assertEqual(meta["val_showcase_clips_count"], 4)
                    self.assertEqual(meta["total_approved_clips_count"], 8)
                    self.assertEqual(sum(n.startswith("02_CLIPS_APPROVED/clips/") for n in names), 8)
