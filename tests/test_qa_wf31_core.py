"""Independent QA (Claude1) for WF #31 R2 packages A (#427), B (#428), C (#429).

CPU-only, temp-dir fixtures, no production extraction, no dev/ctrl/holdout access.
Run: python -B -m unittest discover -s tests -p "test_qa_wf31_core.py" -v
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

import scripts.anime_v3.train_fullframe as tff  # noqa: E402
import scripts.train_ifnet_anime_v3 as tr  # noqa: E402
import scripts.diagnose_m4_train as dg  # noqa: E402


def _png_bytes(seed: int, h: int = 24, w: int = 32) -> bytes:
    rng = np.random.default_rng(seed)
    return tff._encode_rgb_u8_to_canonical_png_bytes(rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8))


def _build_manifest(root: Path, n: int = 2, h: int = 24, w: int = 32, mutate=None) -> dict:
    trip = {}
    for i in range(n):
        tid = f"DS_T{i:03d}"
        ent = {
            "Series_Group_ID": "DEMON_SLAYER",
            "clip_id": f"DS_CLIP_{i:03d}",
            "original_path": f"src/clip_{i:03d}.mp4",
            "hw": [h, w],
            "idx_A": 10, "idx_B": 11, "idx_C": 12, "step": 1,
            "x0": 0, "y0": 0, "crop_size": 16,
        }
        for j, lt in enumerate("ABC"):
            raw = _png_bytes(100 * i + j, h, w)
            rel = f"frames/{tid}_{lt}.png"
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_bytes(raw)
            ent[f"rel_{lt}"] = rel
            ent[f"sha256_{lt}"] = hashlib.sha256(raw).hexdigest()
            ent[f"bytes_{lt}"] = len(raw)
        trip[tid] = ent
    man = {"schema_version": tff.TRAIN_FULLFRAME_SCHEMA_VERSION, "n_triplets": n, "triplets": trip}
    if mutate is not None:
        mutate(man)
    (root / tff.TRAIN_FULLFRAME_MANIFEST_FILENAME).write_text(json.dumps(man), encoding="utf-8")
    return man


def _verify(root: Path, **kw):
    return tff.verify_train_fullframe_manifest(root, expected_hw=None, enforce_exact_counts=False, **kw)


class TestQAWF31PackageA(unittest.TestCase):
    def test_a01_manifest_negative_cases_fail_closed(self):
        cases = {
            "traversal": lambda m: m["triplets"]["DS_T000"].__setitem__("rel_A", "../outside.png"),
            "absolute": lambda m: m["triplets"]["DS_T000"].__setitem__("rel_B", "C:/x.png"),
            "forbidden_series": lambda m: m["triplets"]["DS_T000"].__setitem__("Series_Group_ID", "AKUDAMA_DRIVE"),
            "dup_rel": lambda m: m["triplets"]["DS_T001"].__setitem__("rel_A", m["triplets"]["DS_T000"]["rel_A"]),
            "bad_step": lambda m: m["triplets"]["DS_T000"].__setitem__("idx_C", 14),
            "crop_oob": lambda m: m["triplets"]["DS_T000"].__setitem__("y0", 20),
            "bool_int": lambda m: m["triplets"]["DS_T000"].__setitem__("x0", True),
            "bad_sha": lambda m: m["triplets"]["DS_T000"].__setitem__("sha256_C", "0" * 64),
            "n_mismatch": lambda m: m.__setitem__("n_triplets", 3),
            "schema": lambda m: m.__setitem__("schema_version", "wf31_train_fullframe_png_v0"),
        }
        for name, mut in cases.items():
            with self.subTest(case=name), tempfile.TemporaryDirectory() as td:
                _build_manifest(Path(td), mutate=mut)
                with self.assertRaises((ValueError, FileNotFoundError)):
                    _verify(Path(td))
        with tempfile.TemporaryDirectory() as td:  # positive control
            _build_manifest(Path(td))
            info = _verify(Path(td))
            self.assertEqual(info["n_triplets"], 2)

    def test_a02_expected_rows_membership_and_field_drift(self):
        with tempfile.TemporaryDirectory() as td:
            man = _build_manifest(Path(td))
            rows = [dict(triplet_id=t, **{k: e[k] for k in ("clip_id", "Series_Group_ID", "idx_A", "idx_B", "idx_C", "x0", "y0", "crop_size", "original_path")}) for t, e in man["triplets"].items()]
            _verify(Path(td), expected_rows=rows)
            with self.assertRaisesRegex(ValueError, "Keanggotaan"):
                _verify(Path(td), expected_rows=rows[:1])
            extra = rows + [dict(rows[0], triplet_id="DS_EXTRA")]
            with self.assertRaisesRegex(ValueError, "Keanggotaan"):
                _verify(Path(td), expected_rows=extra)
            drift = [dict(rows[0], y0=1), rows[1]]
            with self.assertRaisesRegex(ValueError, "y0"):
                _verify(Path(td), expected_rows=drift)

    def test_a03_single_read_sha_from_same_bytes_and_tamper_after_startup(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            man = _build_manifest(root)
            loader = tff.TrainFullframeLoader(root, expected_hw=None, enforce_exact_counts=False)
            calls = []

            def reader(p):
                calls.append(Path(p).name)
                return Path(p).read_bytes()

            a, b, c = loader.load_triplet_u8("DS_T000", read_bytes_fn=reader)
            self.assertEqual(sorted(calls), sorted(["DS_T000_A.png", "DS_T000_B.png", "DS_T000_C.png"]))
            self.assertEqual(a.dtype, np.uint8)
            # tamper one byte after startup -> per-access verification must fail
            fp = root / man["triplets"]["DS_T000"]["rel_B"]
            raw = bytearray(fp.read_bytes()); raw[-5] ^= 0x01; fp.write_bytes(bytes(raw))
            with self.assertRaisesRegex(ValueError, "Tamper"):
                loader.load_triplet_u8("DS_T000")
            # bytes handed to imdecode are the hashed bytes: a reader returning different bytes than disk is caught
            with self.assertRaisesRegex(ValueError, "Tamper"):
                tff.read_verified_png_rgb_u8(root / man["triplets"]["DS_T001"]["rel_A"], man["triplets"]["DS_T001"]["sha256_A"], read_bytes_fn=lambda p: _png_bytes(999))
            with self.assertRaisesRegex(ValueError, "expected_hw"):
                tff.read_verified_png_rgb_u8(root / man["triplets"]["DS_T001"]["rel_A"], man["triplets"]["DS_T001"]["sha256_A"], expected_hw=(1080, 1920))

    def test_a04_loader_pickle_roundtrip_for_spawn_workers(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _build_manifest(root)
            loader = tff.TrainFullframeLoader(root, expected_hw=None, enforce_exact_counts=False)
            clone = pickle.loads(pickle.dumps(loader))
            for x, y in zip(loader.load_triplet_u8("DS_T001"), clone.load_triplet_u8("DS_T001")):
                np.testing.assert_array_equal(x, y)
            self.assertEqual(clone.manifest_sha256, loader.manifest_sha256)
            with self.assertRaises(KeyError):
                clone.load_triplet_u8("NOT_IN_MANIFEST")


class TestQAWF31PackageB(unittest.TestCase):
    def test_b01_augment_policy_table(self):
        exp = {
            ("g1_overfit", "patch"): False, ("g1_overfit", "fullframe"): False,
            ("g1_overfit_ext", "fullframe"): False,
            ("g2_screen", "fullframe"): False, ("g2_screen", "patch"): True,
            ("train_full", "fullframe"): True, ("train_full", "patch"): True,
        }
        for (m, cm), v in exp.items():
            with self.subTest(mode=m, cm=cm):
                self.assertIs(tr.resolve_mode_augment_policy(m, cm), v)
        with self.assertRaises(ValueError):
            tr.resolve_mode_augment_policy("g2_screen", "full")

    def test_b02_signature_binds_augment_and_rejects_legacy_or_drift(self):
        import torch
        base = dict(mode="g2_screen", arm="C", crop_size=576, effective_batch=4, total_steps=1528, seed=42,
                    arm_cfg=tr.resolve_effective_loss_config("C", teacher_exclude_clean=True, w_teacher_flow=0.01),
                    train_rows_digest="r" * 64, code_digest="c" * 64, context_mode="fullframe")
        sig = tr._build_portable_signature(**base)
        self.assertIs(sig["augment"], False)
        self.assertEqual(sig["context_margin"], 192)
        self.assertEqual(sig["fullframe_base_cache_schema"], tr.FULLFRAME_BASE_CACHE_SCHEMA_VERSION)
        self.assertIs(tr._build_portable_signature(**dict(base, context_mode="patch"))["augment"], True)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "last_state.pt"
            legacy = {k: v for k, v in sig.items() if k != "augment"}
            torch.save({"signature": legacy}, str(p))
            with self.assertRaisesRegex(ValueError, "signature mismatch pada 'augment'"):
                tr._load_and_validate_train_state(p, expected_signature=sig)
            torch.save({"signature": dict(sig, augment=True)}, str(p))
            with self.assertRaisesRegex(ValueError, "signature mismatch pada 'augment'"):
                tr._load_and_validate_train_state(p, expected_signature=sig)
            for key in ("fullframe_manifest_sha256", "fullframe_png_digest", "backbone_sha256", "code_digest"):
                torch.save({"signature": dict(sig, **{key: "x"})}, str(p))
                with self.assertRaisesRegex(ValueError, f"signature mismatch pada '{key}'"):
                    tr._load_and_validate_train_state(p, expected_signature=sig)
            torch.save({"signature": dict(sig)}, str(p))
            tr._load_and_validate_train_state(p, expected_signature=sig)

    def test_b03_context_margin_and_parity_zones(self):
        self.assertEqual(tr.validate_context_config("fullframe"), ("fullframe", 192))
        self.assertEqual(tr.validate_context_config("patch"), ("patch", 128))
        for bad in (True, -1, 192.0, "192"):
            with self.subTest(margin=bad), self.assertRaises(ValueError):
                tr.validate_context_config("fullframe", bad)
        z = tr.evaluate_fullframe_crop_parity
        self.assertEqual(z(5.6e-7, 1.04e-3)["status"], "hold_confirm_24train")  # Rev 8 m192 real worst case
        self.assertEqual(z(1e-5, 1e-3)["status"], "pass")
        self.assertEqual(z(1e-5, 1e-2)["status"], "hold_confirm_24train")
        self.assertFalse(z(1e-5, 1e-2)["passed"])
        for mean, mx in ((1.1e-5, 1e-4), (1e-6, 1.01e-2), (float("nan"), 0.0), (0.0, float("inf")), (0.0, float("nan"))):
            with self.subTest(mean=mean, mx=mx):
                self.assertEqual(z(mean, mx)["status"], "fail")

    def test_b04_workers_auto_zero_only_with_ram_cache(self):
        f = tr._resolve_effective_num_workers
        self.assertEqual(f(2, dry_run_mock=False, context_mode="fullframe", use_ram_cache=True), 0)
        self.assertEqual(f(2, dry_run_mock=False, context_mode="fullframe", use_ram_cache=False), 2)
        self.assertEqual(f(2, dry_run_mock=False, context_mode="patch", use_ram_cache=True), 2)
        self.assertEqual(f(2, dry_run_mock=True, context_mode="fullframe", use_ram_cache=False), 0)

    def test_b05_g2_requires_train_manifest_and_binds_rows(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            man = _build_manifest(root)
            rows = [dict(triplet_id=t, clip_id=e["clip_id"], Series_Group_ID=e["Series_Group_ID"]) for t, e in man["triplets"].items()]
            with self.assertRaisesRegex(ValueError, "train-fullframe-dir"):
                tr._load_fullframe_source_png_cache(rows, mode="g2_screen", train_fullframe_dir=None,
                                                    eval_frames_dir=root, dry_run_mock=False)
            # g2 with a manifest missing a requested row must fail (membership), never silently subset
            with self.assertRaises((ValueError, KeyError)):
                tr._load_fullframe_source_png_cache(rows + [dict(rows[0], triplet_id="DS_GHOST")], mode="g2_screen",
                                                    train_fullframe_dir=root, eval_frames_dir=None,
                                                    dry_run_mock=True)
            # non-G2: requested row absent -> KeyError; metadata drift -> ValueError
            with self.assertRaises(KeyError):
                tr._load_fullframe_source_png_cache([dict(rows[0], triplet_id="DS_GHOST")], mode="train_full",
                                                    train_fullframe_dir=root, eval_frames_dir=None, dry_run_mock=True)
            with self.assertRaisesRegex(ValueError, "clip_id"):
                tr._load_fullframe_source_png_cache([dict(rows[0], clip_id="OTHER")], mode="g1_overfit",
                                                    train_fullframe_dir=root, eval_frames_dir=None, dry_run_mock=True)

    def test_b06_no_resume_cleanup_never_touches_foreign_files(self):
        with tempfile.TemporaryDirectory() as td:
            od = Path(td)
            cdir = od / "fullframe_base_cache"
            cdir.mkdir()
            rows = [{"triplet_id": "DS_T000"}]
            own = cdir / f"{tr._safe_cache_stem('DS_T000')}.npz"
            own_tmp = cdir / f".{tr._safe_cache_stem('DS_T000')}.abc.npz"
            stale = cdir / f"{tr._safe_cache_stem('OLD')}.npz"
            foreign = {
                od / "keep.npz", od / "state_epX.pt", od / "ema_ep.pt", od / "notes.txt",
                cdir / "foreign.npz", cdir / ".foreign.tmp", cdir / "DS_T000.npz",
                cdir / f".{tr._safe_cache_stem('OTHER')}.x.npz", od.parent / f"outside_{od.name}.npz",
            }
            for p in [own, own_tmp, stale, od / "last_state.pt", od / "state_ep003.pt", od / "ema_ep003.pt", *foreign]:
                p.write_bytes(b"x")
            entries = {
                "OLD": {"rel_path": stale.name},
                "DS_T000": {"rel_path": own.name},
                "evil1": {"rel_path": "foreign.npz"},
                "evil2": {"rel_path": f"../../outside_{od.name}.npz"},
                "../../evil3": {"rel_path": "DS_T000.npz"},
                "OTHER": {"rel_path": "../keep.npz"},
            }
            (cdir / "fullframe_base_cache_manifest.json").write_text(json.dumps({"entries": entries}), encoding="utf-8")
            tr._cleanup_no_resume_artifacts(od, clean_fullframe_base_cache=True, rows=rows)
            for p in (own, own_tmp, stale, od / "last_state.pt", od / "state_ep003.pt", od / "ema_ep003.pt",
                      cdir / "fullframe_base_cache_manifest.json"):
                self.assertFalse(p.exists(), p.name)
            for p in foreign:
                self.assertTrue(p.exists(), f"foreign file deleted: {p}")
                p.unlink()

    def test_b07_code_digest_covers_package_a(self):
        with tempfile.TemporaryDirectory() as td:
            fake = Path(td)
            for rel in ("scripts/train_ifnet_anime_v3.py", "model/IFNet_AnimeV3.py", "scripts/anime_v3/losses_v3.py",
                        "scripts/anime_v3/splits_and_teacher.py", "scripts/anime_v3/train_fullframe.py"):
                (fake / rel).parent.mkdir(parents=True, exist_ok=True)
                (fake / rel).write_bytes(b"v1")
            orig = tr.REPO_ROOT
            try:
                tr.REPO_ROOT = fake
                d1 = tr._code_digest()
                (fake / "scripts/anime_v3/train_fullframe.py").write_bytes(b"v2")
                self.assertNotEqual(d1, tr._code_digest())
            finally:
                tr.REPO_ROOT = orig


class TestQAWF31PackageC(unittest.TestCase):
    def test_c01_distance_bins_partition_and_boundaries(self):
        hw = (1080, 1920)
        sy, sx = slice(504, 1080), slice(600, 1176)  # y0=504 bottom-edge crop
        in_c, d = dg.compute_distance_to_crop_px(hw, sy, sx)
        self.assertEqual(int(in_c.sum()), 576 * 576)
        masks = dg.build_distance_bin_masks(in_c, d)
        cov = sum(m.astype(np.int32) for m in masks.values())
        self.assertTrue(np.all(cov == 1))
        # exact boundary pixels: row y0-96 has distance 96 -> 0_96; y0-97 -> 96_192; x1-1+400 -> 192_400; +401 -> gt_400
        self.assertTrue(masks["outside_0_96"][504 - 96, 700])
        self.assertTrue(masks["outside_96_192"][504 - 97, 700])
        self.assertTrue(masks["outside_192_400"][800, 1175 + 400])
        self.assertTrue(masks["outside_gt_400"][800, 1175 + 401])
        self.assertAlmostEqual(float(d[503, 599]), math.sqrt(2.0))
        with self.assertRaises(ValueError):
            dg.build_distance_bin_masks(in_c, np.where(in_c, np.nan, d))

    def test_c02_sterility_rejects_dev_ctrl_holdout_rows(self):
        rows = dg.synthesize_sterile_mock_g1_rows() if dg.synthesize_sterile_mock_g1_rows.__code__.co_argcount == 0 else None
        if rows is None:
            rows = dg.synthesize_sterile_mock_g1_rows(24)
        dg.validate_sterile_g1_train_rows(rows)
        for name, mut in {
            "split_ctrl": lambda r: r.__setitem__("split", "ctrl_seen"),
            "split_dev": lambda r: r.__setitem__("split", "dev_unseen"),
            "series_dev": lambda r: r.__setitem__("Series_Group_ID", "AKUDAMA_DRIVE"),
            "dup": lambda r: r.__setitem__("triplet_id", rows[1]["triplet_id"]),
            "neg_y0": lambda r: r.__setitem__("y0", "-1"),
        }.items():
            with self.subTest(case=name):
                bad = [dict(r) for r in rows]
                mut(bad[0])
                with self.assertRaises(ValueError):
                    dg.validate_sterile_g1_train_rows(bad)
        with self.assertRaises(ValueError):
            dg.validate_sterile_g1_train_rows(rows[:23])

    def test_c03_forbidden_out_dirs(self):
        for bad in ("hold24", "eval_frames_png", "dev_unseen"):
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as td:
                with self.assertRaises(ValueError):
                    dg._assert_safe_out_dir(Path(td) / bad / "out", data_root=Path(td))


if __name__ == "__main__":
    unittest.main()
