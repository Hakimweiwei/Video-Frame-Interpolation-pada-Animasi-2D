"""CPU-only unit tests for WF #30 Package 30B (splits_and_teacher.py & pack_colab_v3.py)."""

from __future__ import annotations

import ast
import csv
import json
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.anime_v3 import splits_and_teacher as st
from scripts import pack_colab_v3 as packer


def _write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _write_webp_patch(path: Path, seed_val: int, hw: int = 32) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed_val)
    img = rng.integers(0, 256, size=(hw, hw, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".webp", img, [int(cv2.IMWRITE_WEBP_QUALITY), 95])
    if not ok:
        raise RuntimeError("Failed to encode synthetic webp")
    path.write_bytes(buf.tobytes())


class TestAnimeV3DataAndPack(unittest.TestCase):
    def test_01_static_invariants_zero_ast_assert_and_lazy_torch_import(self) -> None:
        prod_files = [
            REPO_ROOT / "scripts/anime_v3/splits_and_teacher.py",
            REPO_ROOT / "scripts/pack_colab_v3.py",
        ]
        for p in prod_files:
            tree = ast.parse(p.read_text(encoding="utf-8"))
            asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            self.assertEqual(asserts, [], f"Production file {p.name} MUST have 0 AST asserts, found {asserts}")

        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                (
                    "import sys; "
                    "import scripts.anime_v3.splits_and_teacher; "
                    "import scripts.pack_colab_v3; "
                    "print('TORCH_LOADED=', 'torch' in sys.modules)"
                ),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("TORCH_LOADED= False", proc.stdout)

    def test_02_real_repo_manifests_exact_1529_sterile_split_and_903_episode_disclosure(self) -> None:
        """Read-only metadata audit against real repo manifests (0 frame decode of Val/Test/hold24)."""
        train_csv = REPO_ROOT / st.DEFAULT_TRAIN_V3_MANIFEST_REL
        if not train_csv.is_file():
            self.skipTest("Real repo train_v3_clean_manifest.csv not present")

        with tempfile.TemporaryDirectory() as td:
            res = st.build_and_audit_wf30_splits(
                data_root=REPO_ROOT,
                enforce_exact_counts=True,
                check_frame_hashes=False,
                out_dir=Path(td),
            )
            audit = res["audit"]
            self.assertEqual(audit["counts"]["train_triplets"], 1529)
            self.assertEqual(audit["counts"]["dev_unseen_clips"], 16)
            self.assertEqual(audit["counts"]["ctrl_seen_clips"], 14)
            self.assertEqual(audit["sterility"]["train_vs_dev_unseen_series_overlap"], 0)
            self.assertEqual(audit["sterility"]["train_vs_dev_unseen_episode_overlap"], 0)
            self.assertEqual(audit["sterility"]["train_vs_dev_unseen_clip_overlap"], 0)
            self.assertEqual(audit["sterility"]["train_vs_locked_series_overlap"], 0)
            self.assertEqual(audit["sterility"]["train_vs_locked_episode_overlap"], 0)
            self.assertEqual(audit["sterility"]["train_vs_locked_clip_overlap"], 0)
            self.assertEqual(audit["sterility"]["train_vs_ctrl_seen_clip_overlap"], 0)
            self.assertEqual(audit["sterility"]["train_vs_ctrl_seen_source_frame_overlap"], 0)
            self.assertEqual(audit["sterility"]["excluded_duplicate_ctrl_clips"], ["CLIP_2724", "CLIP_2793"])
            # Explicit disclosure of DS+JJK control episode overlap (recomputed after removing 2 dup clips)
            disc = audit["ctrl_seen_episode_overlap_disclosure"]
            self.assertEqual(disc["n_train_triplets_sharing_ctrl_episode"], 752)
            self.assertEqual(disc["n_ctrl_episodes_shared"], 10)
            self.assertEqual(disc["n_ctrl_episodes_total"], 10)
            self.assertTrue((Path(td) / "wf30_split_audit.json").is_file())
            self.assertTrue((Path(td) / "wf30_train_1529_manifest.csv").is_file())
            self.assertTrue((Path(td) / "wf30_ctrl_seen_14_manifest.csv").is_file())
            # Verify prebuilt split loader rejects unchecked hash audit by default (require_frame_hashes_checked=True)
            with self.assertRaises(ValueError):
                st.load_and_verify_prebuilt_wf30_splits(Path(td), enforce_exact_counts=True, require_frame_hashes_checked=True)
            pre = st.load_and_verify_prebuilt_wf30_splits(Path(td), enforce_exact_counts=True, require_frame_hashes_checked=False)
            self.assertEqual(len(pre["ctrl_seen_rows"]), 14)
            # Verify stratified 24 G1 selection on real 1,529 train split = 12 DS + 12 JJK
            g1_24 = st.select_g1_stratified_rows(res["train_rows"], n_total=24)
            self.assertEqual(len(g1_24), 24)
            self.assertEqual(sum(1 for r in g1_24 if r["Series_Group_ID"] == "DEMON_SLAYER"), 12)
            self.assertEqual(sum(1 for r in g1_24 if r["Series_Group_ID"] == "JUJUTSU_KAISEN"), 12)
            ctrl_csv = Path(td) / "wf30_ctrl_seen_14_manifest.csv"
            ctrl_csv.write_bytes(ctrl_csv.read_bytes() + b"\n")
            with self.assertRaises(ValueError):
                st.load_and_verify_prebuilt_wf30_splits(Path(td), enforce_exact_counts=True, require_frame_hashes_checked=False)

    def test_03_pre_decode_sterility_guard_and_frame_hash_duplication_rejection(self) -> None:
        for bad_row in (
            {"triplet_id": "T1", "clip_id": "C1", "Series_Group_ID": "NARUTO_GROUP"},
            {"triplet_id": "T2", "clip_id": "C2", "Series_Group_ID": "FATE_GROUP"},
            {"triplet_id": "T3", "clip_id": "C3", "Series_Group_ID": "VIVY"},
            {"triplet_id": "T4", "clip_id": "C4", "Series_Group_ID": "DEMON_SLAYER", "dev_split": "hold24"},
            {"triplet_id": "T5", "clip_id": "C5", "Series_Group_ID": "DEMON_SLAYER", "split": "val_v3"},
            {"triplet_id": "T6", "clip_id": "C6", "Series_Group_ID": "DEMON_SLAYER", "rel_A": "val_1080p_v3/foo.webp"},
            {"triplet_id": "T7", "clip_id": "C7", "Series_Group_ID": "DEMON_SLAYER", "rel_B": "test_1080p_v3/bar.webp"},
        ):
            with self.assertRaises(ValueError, msg=f"Failed to reject {bad_row}"):
                st.assert_sterile_wf30_rows([bad_row])

        # Frame-hash duplication between train and ctrl_seen MUST fail-closed when check_frame_hashes=True
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            patches = root / "05_PATCHES_576_V3_CLEAN"
            _write_webp_patch(patches / "train/DS/C_TR/t0_A.webp", seed_val=101)
            _write_webp_patch(patches / "train/DS/C_TR/t0_B.webp", seed_val=102)
            _write_webp_patch(patches / "train/DS/C_TR/t0_C.webp", seed_val=103)
            # Duplicate exact bytes of t0_A into ctrl_seen!
            (patches / "train/DS/C_CTRL").mkdir(parents=True, exist_ok=True)
            (patches / "train/DS/C_CTRL/c0_A.webp").write_bytes((patches / "train/DS/C_TR/t0_A.webp").read_bytes())
            _write_webp_patch(patches / "train/DS/C_CTRL/c0_B.webp", seed_val=202)
            _write_webp_patch(patches / "train/DS/C_CTRL/c0_C.webp", seed_val=203)
            _write_webp_patch(patches / "train/AKU/C_DEV/d0_A.webp", seed_val=301)
            _write_webp_patch(patches / "train/AKU/C_DEV/d0_B.webp", seed_val=302)
            _write_webp_patch(patches / "train/AKU/C_DEV/d0_C.webp", seed_val=303)

            fields = ["triplet_id", "clip_id", "Series_Group_ID", "idx_A", "idx_B", "idx_C", "rel_A", "rel_B", "rel_C", "dev_split"]
            _write_csv(
                root / st.DEFAULT_TRAIN_V3_MANIFEST_REL,
                [{"triplet_id": "t0", "clip_id": "C_TR", "Series_Group_ID": "DEMON_SLAYER", "idx_A": 0, "idx_B": 1, "idx_C": 2,
                  "rel_A": "train/DS/C_TR/t0_A.webp", "rel_B": "train/DS/C_TR/t0_B.webp", "rel_C": "train/DS/C_TR/t0_C.webp", "dev_split": ""}],
                fields,
            )
            _write_csv(
                root / st.DEFAULT_DEV56_MANIFEST_REL,
                [
                    {"triplet_id": "d0", "clip_id": "C_DEV", "Series_Group_ID": "AKUDAMA_DRIVE", "idx_A": 0, "idx_B": 1, "idx_C": 2,
                     "rel_A": "train/AKU/C_DEV/d0_A.webp", "rel_B": "train/AKU/C_DEV/d0_B.webp", "rel_C": "train/AKU/C_DEV/d0_C.webp", "dev_split": "cal32"},
                    {"triplet_id": "c0", "clip_id": "C_CTRL", "Series_Group_ID": "DEMON_SLAYER", "idx_A": 0, "idx_B": 1, "idx_C": 2,
                     "rel_A": "train/DS/C_CTRL/c0_A.webp", "rel_B": "train/DS/C_CTRL/c0_B.webp", "rel_C": "train/DS/C_CTRL/c0_C.webp", "dev_split": "cal32"},
                ],
                fields,
            )
            _write_csv(root / st.DEFAULT_ANAT80_MANIFEST_REL, [], fields)
            _write_csv(
                root / st.DEFAULT_CLIP_META_REL,
                [
                    {"clip_id": "C_TR", "Series_ID": "DS_S1", "Episode_ID": "EP01"},
                    {"clip_id": "C_CTRL", "Series_ID": "DS_S1", "Episode_ID": "EP01"},
                    {"clip_id": "C_DEV", "Series_ID": "AKU_S1", "Episode_ID": "EP01"},
                ],
                ["clip_id", "Series_ID", "Episode_ID"],
            )
            with self.assertRaises(ValueError, msg="Duplicate frame_hash train vs ctrl_seen MUST fail-closed"):
                st.build_and_audit_wf30_splits(
                    data_root=root,
                    enforce_exact_counts=False,
                    check_frame_hashes=True,
                    require_eval_manifests=False,
                )

    def test_04_teacher_supervision_separate_masks_ignore_zone_and_nonfinite_rejection(self) -> None:
        h, w = 32, 32
        img_a = np.zeros((h, w, 3), dtype=np.float32)
        img_b = np.zeros((h, w, 3), dtype=np.float32)
        img_c = np.zeros((h, w, 3), dtype=np.float32)
        # Left half: A matches B perfectly (err_ba=0), base has error 0.5 -> valid_ba=1, vis_target[0]=1, vis_valid[0]=1, clean_mask=0
        img_a[:, :16, :] = 0.8
        img_b[:, :16, :] = 0.8
        img_c[:, :16, :] = 0.2
        # Right half: A != B (err_ba=0.5), base == B (err_base=0.0) -> valid_ba=0, clean_mask=1
        img_a[:, 16:, :] = 0.9
        img_b[:, 16:, :] = 0.4
        img_c[:, 16:, :] = 0.4

        def _zero_flow(s: np.ndarray, d: np.ndarray) -> np.ndarray:
            return np.zeros((2, s.shape[0], s.shape[1]), dtype=np.float32)

        def _custom_base(a: np.ndarray, c: np.ndarray, t: float) -> Dict[str, np.ndarray]:
            out = np.zeros_like(a)
            out[:, :16, :] = 0.3  # err_base = 0.5 > err_ba=0.0
            out[:, 16:, :] = 0.4  # err_base = 0.0 <= CLEAN_ANCHOR_ERR_THRESH
            return {"pred": out, "w0": out, "w1": out}

        # Non-dict / missing w0,w1 MUST fail-closed when require_per_side_warps=True
        with self.assertRaises(ValueError):
            st.compute_teacher_supervision_halfres(
                img_a, img_b, img_c, raft_flow_fn=_zero_flow, base_rife_fn=lambda a, c, t: a, require_per_side_warps=True
            )
        with self.assertRaises(ValueError):
            st.compute_teacher_supervision_halfres(
                img_a, img_b, img_c, raft_flow_fn=_zero_flow, base_rife_fn=lambda a, c, t: {"pred": a}, require_per_side_warps=True
            )

        sup = st.compute_teacher_supervision_halfres(
            img_a, img_b, img_c, raft_flow_fn=_zero_flow, base_rife_fn=_custom_base
        )
        self.assertEqual(sup["teacher_flow_t0"].dtype, np.float16)
        self.assertEqual(sup["teacher_flow_t0"].shape, (2, 16, 16))
        self.assertEqual(sup["valid_ba"].shape, (1, 16, 16))
        self.assertEqual(sup["vis_target"].shape, (2, 16, 16))
        self.assertEqual(sup["vis_valid"].shape, (2, 16, 16))
        self.assertEqual(sup["clean_mask"].shape, (1, 16, 16))
        self.assertEqual(sup["base_pred_u8"].shape, (3, 32, 32))
        self.assertEqual(sup["base_pred_u8"].dtype, np.uint8)

        # Left half (cols 0..7 in half-res): teacher beats base -> valid_ba=1, vis_target[0]=1, clean_mask=0
        self.assertTrue(np.all(sup["valid_ba"][0, :, :7] == 1))
        self.assertTrue(np.all(sup["vis_target"][0, :, :7] == 1))
        self.assertTrue(np.all(sup["vis_valid"][0, :, :7] == 1))
        self.assertTrue(np.all(sup["clean_mask"][0, :, :7] == 0))

        # Right half (cols 9..15 in half-res): base is clean, teacher A->B is worse -> valid_ba=0, clean_mask=1
        self.assertTrue(np.all(sup["valid_ba"][0, :, 9:] == 0))
        self.assertTrue(np.all(sup["clean_mask"][0, :, 9:] == 1))
        # On right half, flow is FB-consistent (0+0=0) but err_ba=0.5 > VIS_POS_ERR_THRESH -> ignore zone (vis_valid[0]=0)!
        self.assertTrue(np.all(sup["vis_valid"][0, :, 9:] == 0))

        # Verify per-side RIFE warp comparison (w0/w1 dict) differs from blended pred
        def _dict_base(a: np.ndarray, c: np.ndarray, t: float) -> Dict[str, np.ndarray]:
            pred = np.full_like(a, 0.8)  # pred matches B on left half (err_base=0)
            w0 = np.full_like(a, 0.1)    # w0 is bad on left half (err_w0=0.7 > err_ba=0) -> valid_ba=1!
            w1 = np.full_like(a, 0.8)    # w1 matches B on left half (err_w1=0 <= err_bc=0.6) -> valid_bc=0!
            return {"pred": pred, "w0": w0, "w1": w1}

        sup_dict = st.compute_teacher_supervision_halfres(
            img_a, img_b, img_c, raft_flow_fn=_zero_flow, base_rife_fn=_dict_base
        )
        self.assertTrue(np.all(sup_dict["valid_ba"][0, :, :7] == 1))
        self.assertTrue(np.all(sup_dict["valid_bc"][0, :, :7] == 0))

        # Non-finite flow rejected fail-closed
        def _nan_flow(s: np.ndarray, d: np.ndarray) -> np.ndarray:
            arr = np.zeros((2, s.shape[0], s.shape[1]), dtype=np.float32)
            arr[0, 0, 0] = float("nan")
            return arr

        with self.assertRaises(ValueError):
            st.compute_teacher_supervision_halfres(img_a, img_b, img_c, raft_flow_fn=_nan_flow, base_rife_fn=_custom_base)

    def test_05_teacher_shards_and_allowlist_colab_v3_packer_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            patches = root / "05_PATCHES_576_V3_CLEAN"
            # Minimal allowlisted code file in fake repo root
            (root / "scripts/anime_v3").mkdir(parents=True, exist_ok=True)
            (root / "scripts/anime_v3/splits_and_teacher.py").write_text("# stub\n", encoding="utf-8")
            (root / "model").mkdir(parents=True, exist_ok=True)
            (root / "model/IFNet_HDv3.py").write_text("# stub\n", encoding="utf-8")

            fields = ["triplet_id", "clip_id", "Series_Group_ID", "idx_A", "idx_B", "idx_C", "rel_A", "rel_B", "rel_C", "dev_split"]
            train_rows = []
            for i in range(5):
                ser = "DEMON_SLAYER" if i < 3 else "JUJUTSU_KAISEN"
                cid = f"C_TR_{i}"
                tid = f"{cid}_S2_F0_2_4"
                for k_i, lt in enumerate("ABC"):
                    _write_webp_patch(patches / f"train/{ser}/{cid}/{tid}_{lt}.webp", seed_val=1000 + i * 10 + k_i)
                train_rows.append(
                    {"triplet_id": tid, "clip_id": cid, "Series_Group_ID": ser, "idx_A": 0, "idx_B": 2, "idx_C": 4,
                     "rel_A": f"train/{ser}/{cid}/{tid}_A.webp", "rel_B": f"train/{ser}/{cid}/{tid}_B.webp", "rel_C": f"train/{ser}/{cid}/{tid}_C.webp", "dev_split": ""}
                )

            dev_rows = []
            for j, (ser, cid) in enumerate([("AKUDAMA_DRIVE", "C_AKU_0"), ("DEMON_SLAYER", "C_CTRL_0")]):
                tid = f"{cid}_S2_F0_2_4"
                for k_i, lt in enumerate("ABC"):
                    _write_webp_patch(patches / f"train/{ser}/{cid}/{tid}_{lt}.webp", seed_val=2000 + j * 10 + k_i)
                dev_rows.append(
                    {"triplet_id": tid, "clip_id": cid, "Series_Group_ID": ser, "idx_A": 0, "idx_B": 2, "idx_C": 4,
                     "rel_A": f"train/{ser}/{cid}/{tid}_A.webp", "rel_B": f"train/{ser}/{cid}/{tid}_B.webp", "rel_C": f"train/{ser}/{cid}/{tid}_C.webp", "dev_split": "cal32"}
                )
            # Also add a hold24 row to dev56 to ensure packer NEVER includes it!
            dev_rows.append(
                {"triplet_id": "C_NAR_0_S2_F0_2_4", "clip_id": "C_NAR_0", "Series_Group_ID": "NARUTO_GROUP", "idx_A": 0, "idx_B": 2, "idx_C": 4,
                 "rel_A": "train/NARUTO_GROUP/C_NAR_0/x_A.webp", "rel_B": "train/NARUTO_GROUP/C_NAR_0/x_B.webp", "rel_C": "train/NARUTO_GROUP/C_NAR_0/x_C.webp", "dev_split": "hold24"}
            )

            _write_csv(root / st.DEFAULT_TRAIN_V3_MANIFEST_REL, train_rows, fields)
            _write_csv(root / st.DEFAULT_DEV56_MANIFEST_REL, dev_rows, fields)
            _write_csv(root / st.DEFAULT_ANAT80_MANIFEST_REL, [], fields)
            _write_csv(
                root / st.DEFAULT_CLIP_META_REL,
                [
                    {"clip_id": f"C_TR_{i}", "Series_ID": "DS_S1" if i < 3 else "JJK_S1", "Episode_ID": "EP01"} for i in range(5)
                ] + [
                    {"clip_id": "C_AKU_0", "Series_ID": "AKU_S1", "Episode_ID": "EP01"},
                    {"clip_id": "C_CTRL_0", "Series_ID": "DS_S1", "Episode_ID": "EP01"},
                    {"clip_id": "C_NAR_0", "Series_ID": "NAR_S1", "Episode_ID": "EP01"},
                ],
                ["clip_id", "Series_ID", "Episode_ID"],
            )

            splits_out = root / "out_splits"
            split_res = st.build_and_audit_wf30_splits(
                data_root=root,
                enforce_exact_counts=False,
                check_frame_hashes=True,
                require_eval_manifests=False,
                out_dir=splits_out,
            )
            self.assertEqual(len(split_res["train_rows"]), 5)
            self.assertEqual(len(split_res["dev_unseen_rows"]), 1)
            self.assertEqual(len(split_res["ctrl_seen_rows"]), 1)

            # Build teacher shards (shard_size=2 -> 3 shards)
            shards_out = root / "out_shards"
            t_man = st.build_teacher_shards(
                split_res["train_rows"],
                shards_out,
                data_root=root,
                shard_size=2,
                dry_run_mock=True,
            )
            self.assertEqual(t_man["n_triplets"], 5)
            self.assertEqual(t_man["n_shards"], 3)
            # Mock teacher manifest MUST be rejected by default (allow_dry_run_mock=False)
            with self.assertRaises(ValueError):
                st.verify_teacher_shards_manifest(shards_out / "teacher_shards_manifest.json", shards_root=shards_out)
            verified_t = st.verify_teacher_shards_manifest(
                shards_out / "teacher_shards_manifest.json", shards_root=shards_out, allow_dry_run_mock=True
            )
            self.assertEqual(st.TEACHER_CACHE_SCHEMA_VERSION, "wf30_raft_teacher_halfres_fp16_v3")
            self.assertEqual(verified_t["schema_version"], "wf30_raft_teacher_halfres_fp16_v3")
            # Old v1/v2 schema manifest MUST be rejected fail-closed
            v1_path = shards_out / "teacher_shards_manifest_v2.json"
            v1_payload = dict(verified_t)
            v1_payload["schema_version"] = "wf30_raft_teacher_halfres_fp16_v2"
            v1_path.write_text(json.dumps(v1_payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                st.verify_teacher_shards_manifest(v1_path, shards_root=shards_out, allow_dry_run_mock=True)
            v1_path.unlink()
            sample0 = st.load_teacher_shard_sample(verified_t, train_rows[0]["triplet_id"], shards_root=shards_out)
            self.assertEqual(sample0["teacher_flow_t0"].dtype, np.float16)
            self.assertIn("base_pred_u8", sample0)
            self.assertEqual(sample0["base_pred_u8"].dtype, np.uint8)
            self.assertEqual(sample0["base_pred_u8"].ndim, 3)
            self.assertEqual(sample0["base_pred_u8"].shape[0], 3)

            # Tampered shard SHA rejected fail-closed
            s0_p = shards_out / "shards/shard_0000.npz"
            s0_orig = s0_p.read_bytes()
            s0_p.write_bytes(b"CORRUPTED")
            with self.assertRaises(ValueError):
                st.verify_teacher_shards_manifest(
                    shards_out / "teacher_shards_manifest.json", shards_root=shards_out, allow_dry_run_mock=True
                )
            s0_p.write_bytes(s0_orig)

            # Pack Colab V3 bundle & verify 0 forbidden entries
            pack_out = root / "out_colab"
            b_man = packer.pack_colab_v3_bundle(
                pack_out,
                data_root=root,
                split_result=split_res,
                split_artifacts_dir=splits_out,
                teacher_shards_dir=shards_out,
                include_flownet_pkl=False,
                include_patches=True,
                enforce_exact_counts=False,
                allow_mock_teacher=True,
            )
            self.assertTrue(b_man["teacher_shards_included"])
            self.assertEqual(b_man["n_teacher_triplets"], 5)
            self.assertFalse(any("naruto" in m.lower() or "val_" in m.lower() or "test_" in m.lower() for m in b_man["members"]))
            packer.verify_colab_v3_bundle(pack_out / packer.DEFAULT_TAR_NAME, pack_out / "colab_v3_bundle_manifest.json")

            # Denylist arcname checks
            for bad_arc in (
                "05_PATCHES_V3_EVAL/val_1080p_v3/foo.webp",
                "05_PATCHES_V3_EVAL/test_1080p_v3/bar.webp",
                "05_PATCHES_576_V3_CLEAN/train/NARUTO_GROUP/x.webp",
                "05_PATCHES_576_V3_CLEAN/train/FATE_GROUP/x.webp",
                "05_PATCHES_576_V3_CLEAN/train/VIVY/x.webp",
                "../escape.py",
                "/abs/path.py",
                "scripts/evil.exe",
            ):
                with self.assertRaises(ValueError, msg=f"arcname guard failed to reject {bad_arc}"):
                    packer.assert_safe_colab_v3_arcname(bad_arc)

            # Verify CLI --check-frame-hashes defaults to True
            self.assertTrue(st.build_arg_parser().parse_args(["--out-dir", str(pack_out)]).check_frame_hashes)
            self.assertTrue(packer.build_arg_parser().parse_args(["--out-dir", str(pack_out)]).build_eval_frames_png)

            # Complete bundle guard MUST reject missing eval_frames_png when require_complete_bundle=True
            with self.assertRaises(ValueError):
                packer.pack_colab_v3_bundle(
                    pack_out / "incomplete",
                    data_root=root,
                    split_result=split_res,
                    split_artifacts_dir=splits_out,
                    teacher_shards_dir=shards_out,
                    include_flownet_pkl=False,
                    include_patches=True,
                    enforce_exact_counts=False,
                    allow_mock_teacher=True,
                    require_complete_bundle=True,
                )

            # Tampered tar fails verify_colab_v3_bundle
            tar_p = pack_out / packer.DEFAULT_TAR_NAME
            tar_p.write_bytes(tar_p.read_bytes() + b"\x00")
            with self.assertRaises(ValueError):
                packer.verify_colab_v3_bundle(tar_p, pack_out / "colab_v3_bundle_manifest.json")

    def test_06_rev4_polish_707_708_709_711_and_shard_size_4(self) -> None:
        self.assertEqual(st.DEFAULT_SHARD_SIZE, 4)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            patches = root / "05_PATCHES_576_V3_CLEAN"
            fields = ["triplet_id", "clip_id", "Series_Group_ID", "idx_A", "idx_B", "idx_C", "rel_A", "rel_B", "rel_C", "dev_split"]
            for ser, cid, tid, sv in [
                ("DEMON_SLAYER", "C_TR_0", "C_TR_0_S2_F0_2_4", 10),
                ("AKUDAMA_DRIVE", "C_AKU_0", "C_AKU_0_S2_F0_2_4", 20),
                ("DEMON_SLAYER", "C_CTRL_0", "C_CTRL_0_S2_F0_2_4", 30),
            ]:
                for k_i, lt in enumerate("ABC"):
                    _write_webp_patch(patches / f"train/{ser}/{cid}/{tid}_{lt}.webp", seed_val=sv + k_i)

            train_rows = [{
                "triplet_id": "C_TR_0_S2_F0_2_4", "clip_id": "C_TR_0", "Series_Group_ID": "DEMON_SLAYER",
                "idx_A": 0, "idx_B": 2, "idx_C": 4,
                "rel_A": "train/DEMON_SLAYER/C_TR_0/C_TR_0_S2_F0_2_4_A.webp",
                "rel_B": "train/DEMON_SLAYER/C_TR_0/C_TR_0_S2_F0_2_4_B.webp",
                "rel_C": "train/DEMON_SLAYER/C_TR_0/C_TR_0_S2_F0_2_4_C.webp",
                "dev_split": "",
            }]
            dev_rows = [
                {
                    "triplet_id": "C_AKU_0_S2_F0_2_4", "clip_id": "C_AKU_0", "Series_Group_ID": "AKUDAMA_DRIVE",
                    "idx_A": 0, "idx_B": 2, "idx_C": 4,
                    "rel_A": "train/AKUDAMA_DRIVE/C_AKU_0/C_AKU_0_S2_F0_2_4_A.webp",
                    "rel_B": "train/AKUDAMA_DRIVE/C_AKU_0/C_AKU_0_S2_F0_2_4_B.webp",
                    "rel_C": "train/AKUDAMA_DRIVE/C_AKU_0/C_AKU_0_S2_F0_2_4_C.webp",
                    "dev_split": "cal32",
                },
                {
                    "triplet_id": "C_CTRL_0_S2_F0_2_4", "clip_id": "C_CTRL_0", "Series_Group_ID": "DEMON_SLAYER",
                    "idx_A": 0, "idx_B": 2, "idx_C": 4,
                    "rel_A": "train/DEMON_SLAYER/C_CTRL_0/C_CTRL_0_S2_F0_2_4_A.webp",
                    "rel_B": "train/DEMON_SLAYER/C_CTRL_0/C_CTRL_0_S2_F0_2_4_B.webp",
                    "rel_C": "train/DEMON_SLAYER/C_CTRL_0/C_CTRL_0_S2_F0_2_4_C.webp",
                    "dev_split": "cal32",
                },
            ]
            _write_csv(root / st.DEFAULT_TRAIN_V3_MANIFEST_REL, train_rows, fields)
            _write_csv(root / st.DEFAULT_DEV56_MANIFEST_REL, dev_rows, fields)
            _write_csv(root / st.DEFAULT_ANAT80_MANIFEST_REL, [], fields)
            _write_csv(
                root / st.DEFAULT_CLIP_META_REL,
                [
                    {"clip_id": "C_TR_0", "Series_ID": "DS_S1", "Episode_ID": "EP01", "original_path": "raw/ds_0.mp4"},
                    {"clip_id": "C_AKU_0", "Series_ID": "AKU_S1", "Episode_ID": "EP01", "original_path": "raw/aku_0.mp4"},
                    {"clip_id": "C_CTRL_0", "Series_ID": "DS_S1", "Episode_ID": "EP02", "original_path": "raw/ds_ctrl.mp4"},
                    {"clip_id": "C_VAL_0", "Series_ID": "CSM_S1", "Episode_ID": "EP01", "original_path": "raw/csm_0.mp4"},
                    {"clip_id": "C_TST_0", "Series_ID": "BC_S1", "Episode_ID": "EP01", "original_path": "raw/bc_0.mp4"},
                ],
                ["clip_id", "Series_ID", "Episode_ID", "original_path"],
            )

            # #711: missing val_v3/test_v3 manifests MUST fail-closed by default
            with self.assertRaises(FileNotFoundError):
                st.build_and_audit_wf30_splits(data_root=root, enforce_exact_counts=False, check_frame_hashes=True)

            # Write clean Val & Test manifests -> passes & records metadata_checked=True, frame_hash_checked=False
            val_ok = [{
                "triplet_id": "C_VAL_0_S2_F0_2_4", "clip_id": "C_VAL_0", "Series_Group_ID": "CHAINSAW_MAN",
                "idx_A": 0, "idx_B": 2, "idx_C": 4,
                "rel_A": "val/csm_a.webp", "rel_B": "val/csm_b.webp", "rel_C": "val/csm_c.webp", "dev_split": "",
            }]
            tst_ok = [{
                "triplet_id": "C_TST_0_S2_F0_2_4", "clip_id": "C_TST_0", "Series_Group_ID": "BLACK_CLOVER",
                "idx_A": 0, "idx_B": 2, "idx_C": 4,
                "rel_A": "test/bc_a.webp", "rel_B": "test/bc_b.webp", "rel_C": "test/bc_c.webp", "dev_split": "",
            }]
            _write_csv(root / st.DEFAULT_VAL_V3_MANIFEST_REL, val_ok, fields)
            _write_csv(root / st.DEFAULT_TEST_V3_MANIFEST_REL, tst_ok, fields)
            res_ok = st.build_and_audit_wf30_splits(
                data_root=root, enforce_exact_counts=False, check_frame_hashes=True, out_dir=root / "splits_ok"
            )
            lma = res_ok["audit"]["sterility"]["locked_splits_metadata_audit"]
            self.assertTrue(lma["metadata_checked"])
            self.assertFalse(lma["frame_hash_checked"])
            self.assertTrue(lma["val_manifest_checked"])
            self.assertTrue(lma["test_manifest_checked"])

            # #708: cross-role rel_A/B/C overlap with Val MUST fail-closed
            val_bad_rel = [dict(val_ok[0], rel_A=train_rows[0]["rel_B"])]
            _write_csv(root / st.DEFAULT_VAL_V3_MANIFEST_REL, val_bad_rel, fields)
            with self.assertRaisesRegex(ValueError, "rel_A/B/C"):
                st.build_and_audit_wf30_splits(data_root=root, enforce_exact_counts=False, check_frame_hashes=False)
            _write_csv(root / st.DEFAULT_VAL_V3_MANIFEST_REL, val_ok, fields)

            # #708: original_path overlap with Val MUST fail-closed
            _write_csv(
                root / st.DEFAULT_CLIP_META_REL,
                [
                    {"clip_id": "C_TR_0", "Series_ID": "DS_S1", "Episode_ID": "EP01", "original_path": "raw/shared.mp4"},
                    {"clip_id": "C_AKU_0", "Series_ID": "AKU_S1", "Episode_ID": "EP01", "original_path": "raw/aku_0.mp4"},
                    {"clip_id": "C_CTRL_0", "Series_ID": "DS_S1", "Episode_ID": "EP02", "original_path": "raw/ds_ctrl.mp4"},
                    {"clip_id": "C_VAL_0", "Series_ID": "CSM_S1", "Episode_ID": "EP01", "original_path": "raw/shared.mp4"},
                    {"clip_id": "C_TST_0", "Series_ID": "BC_S1", "Episode_ID": "EP01", "original_path": "raw/bc_0.mp4"},
                ],
                ["clip_id", "Series_ID", "Episode_ID", "original_path"],
            )
            with self.assertRaisesRegex(ValueError, "original_path"):
                st.build_and_audit_wf30_splits(data_root=root, enforce_exact_counts=False, check_frame_hashes=False)

            # #707: external eval_frames_dir with extra ID MUST be rejected even when require_complete_bundle=False
            ef_dir = root / "ef_extra"
            ef_dir.mkdir(parents=True, exist_ok=True)
            (ef_dir / "eval_frames_manifest.json").write_text(
                json.dumps({"schema_version": "wf30_eval_frames_png_v1", "triplets": {"EXTRA_SYNTH_ID": {"hw": [1080, 1920]}}}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "ekstra"):
                packer.pack_colab_v3_bundle(
                    root / "pack_707",
                    data_root=root,
                    split_result=res_ok,
                    eval_frames_dir=ef_dir,
                    include_patches=False,
                    enforce_exact_counts=False,
                    require_complete_bundle=False,
                )

            # #709: hidden triplet_id inside teacher .npz shard MUST be rejected
            sh_dir = root / "sh_709"
            t_man = st.build_teacher_shards(res_ok["train_rows"], sh_dir, data_root=root, shard_size=4, dry_run_mock=True)
            npz_p = sh_dir / "shards/shard_0000.npz"
            with np.load(str(npz_p), allow_pickle=False) as z:
                arrs = {k: np.concatenate([z[k], z[k]], axis=0) for k in z.files if k != "triplet_ids"}
            arrs["triplet_ids"] = np.asarray(["C_TR_0_S2_F0_2_4", "HIDDEN_EXTRA_TID"], dtype=str)
            np.savez(str(npz_p), **arrs)
            t_man["shards"][0]["sha256"] = st._sha256_file(npz_p)
            (sh_dir / "teacher_shards_manifest.json").write_text(json.dumps(t_man), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "tersembunyi"):
                packer.pack_colab_v3_bundle(
                    root / "pack_709",
                    data_root=root,
                    split_result=res_ok,
                    teacher_shards_dir=sh_dir,
                    include_patches=False,
                    enforce_exact_counts=False,
                    allow_mock_teacher=True,
                    require_complete_bundle=False,
                )

            # Rev 5 #713: empty val_v3 CSV MUST fail-closed when require_eval_manifests=True
            _write_csv(root / st.DEFAULT_VAL_V3_MANIFEST_REL, [], fields)
            with self.assertRaisesRegex(ValueError, "kosong"):
                st.build_and_audit_wf30_splits(data_root=root, enforce_exact_counts=False, check_frame_hashes=False)
            _write_csv(root / st.DEFAULT_VAL_V3_MANIFEST_REL, val_ok, fields)

            # Rev 5 #714: Val containing AKUDAMA_DRIVE (dev_unseen series) MUST fail-closed
            _write_csv(
                root / st.DEFAULT_CLIP_META_REL,
                [
                    {"clip_id": "C_TR_0", "Series_ID": "DS_S1", "Episode_ID": "EP01", "original_path": "raw/ds_0.mp4"},
                    {"clip_id": "C_AKU_0", "Series_ID": "AKU_S1", "Episode_ID": "EP01", "original_path": "raw/aku_0.mp4"},
                    {"clip_id": "C_CTRL_0", "Series_ID": "DS_S1", "Episode_ID": "EP02", "original_path": "raw/ds_ctrl.mp4"},
                    {"clip_id": "C_VAL_0", "Series_ID": "AKU_S2", "Episode_ID": "EP09", "original_path": "raw/aku_val.mp4"},
                    {"clip_id": "C_TST_0", "Series_ID": "BC_S1", "Episode_ID": "EP01", "original_path": "raw/bc_0.mp4"},
                ],
                ["clip_id", "Series_ID", "Episode_ID", "original_path"],
            )
            val_aku = [dict(val_ok[0], Series_Group_ID="AKUDAMA_DRIVE")]
            _write_csv(root / st.DEFAULT_VAL_V3_MANIFEST_REL, val_aku, fields)
            with self.assertRaisesRegex(ValueError, "#714"):
                st.build_and_audit_wf30_splits(data_root=root, enforce_exact_counts=False, check_frame_hashes=False)
            _write_csv(root / st.DEFAULT_VAL_V3_MANIFEST_REL, val_ok, fields)

            # Rev 5 Minor prebuilt: missing locked_splits_metadata_audit.metadata_checked MUST fail-closed
            bad_pre_dir = root / "splits_ok"
            audit_p = bad_pre_dir / "wf30_split_audit.json"
            aud_obj = json.loads(audit_p.read_text(encoding="utf-8"))
            aud_obj["sterility"]["locked_splits_metadata_audit"] = {"metadata_checked": False}
            audit_p.write_text(json.dumps(aud_obj), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "metadata_checked"):
                st.load_and_verify_prebuilt_wf30_splits(bad_pre_dir, enforce_exact_counts=False)

            # Rev 5 Minor NPZ rows: extra row in base_pred_u8 vs len(triplet_ids) MUST fail-closed
            sh_row = root / "sh_rows"
            t_row = st.build_teacher_shards(res_ok["train_rows"], sh_row, data_root=root, shard_size=4, dry_run_mock=True)
            npz_r = sh_row / "shards/shard_0000.npz"
            with np.load(str(npz_r), allow_pickle=False) as z:
                arrs_r = {k: z[k] for k in z.files}
            arrs_r["base_pred_u8"] = np.concatenate([arrs_r["base_pred_u8"], arrs_r["base_pred_u8"]], axis=0)
            np.savez(str(npz_r), **arrs_r)
            t_row["shards"][0]["sha256"] = st._sha256_file(npz_r)
            (sh_row / "teacher_shards_manifest.json").write_text(json.dumps(t_row), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "baris != len\\(triplet_ids\\)"):
                packer.pack_colab_v3_bundle(
                    root / "pack_rows",
                    data_root=root,
                    split_result=res_ok,
                    teacher_shards_dir=sh_row,
                    include_patches=False,
                    enforce_exact_counts=False,
                    allow_mock_teacher=True,
                    require_complete_bundle=False,
                )

            # Rev 5 Minor PNG schema/SHA: wrong schema_version or mismatched/empty sha256_A MUST fail-closed
            ef_bad = root / "ef_bad_sha"
            ef_bad.mkdir(parents=True, exist_ok=True)
            tid_valid = res_ok["train_rows"][0]["triplet_id"]
            for lt in ("A", "B", "C"):
                _write_webp_patch(ef_bad / f"{tid_valid}_{lt}.png", seed_val=99)
            (ef_bad / "eval_frames_manifest.json").write_text(
                json.dumps({
                    "schema_version": "wf30_eval_frames_png_v1",
                    "triplets": {
                        tid_valid: {
                            "rel_A": f"{tid_valid}_A.png", "sha256_A": "0" * 64,
                            "rel_B": f"{tid_valid}_B.png", "sha256_B": "0" * 64,
                            "rel_C": f"{tid_valid}_C.png", "sha256_C": "0" * 64,
                            "hw": [32, 32],
                        }
                    },
                }),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "SHA-256 PNG eval"):
                packer.pack_colab_v3_bundle(
                    root / "pack_bad_sha",
                    data_root=root,
                    split_result=res_ok,
                    eval_frames_dir=ef_bad,
                    include_patches=False,
                    enforce_exact_counts=False,
                    require_complete_bundle=False,
                    expected_eval_hw=None,
                )

            # Rev 6 #716: actual hold24 series MUST be in locked_series (e.g. hold24 row in dev56 leaking AKUDAMA_DRIVE)
            _write_csv(root / st.DEFAULT_VAL_V3_MANIFEST_REL, val_ok, fields)
            _write_csv(root / st.DEFAULT_TEST_V3_MANIFEST_REL, tst_ok, fields)
            orig_dev56 = st._read_csv_rows(root / st.DEFAULT_DEV56_MANIFEST_REL)
            bad_dev56 = root / "dev56_hold24_leak.csv"
            _write_csv(
                bad_dev56,
                list(orig_dev56) + [
                    {
                        "triplet_id": "HOLD24_LEAK__t0",
                        "clip_id": "CLIP_HOLD24_LEAK",
                        "Series_Group_ID": "AKUDAMA_DRIVE",
                        "idx_A": 0, "idx_B": 2, "idx_C": 4,
                        "rel_A": "h24/a.webp", "rel_B": "h24/b.webp", "rel_C": "h24/c.webp", "dev_split": "hold24",
                    }
                ],
                fields,
            )
            with self.assertRaisesRegex(ValueError, "#714"):
                st.build_and_audit_wf30_splits(
                    data_root=root,
                    dev56_manifest_path=bad_dev56,
                    enforce_exact_counts=False,
                    check_frame_hashes=False,
                    require_eval_manifests=False,
                )

            # Rev 6 #718: strict `is True` bool check on prebuilt audit flags (reject "false" and 1)
            splits_ok_dir = root / "splits_ok"
            orig_aud_bytes = (splits_ok_dir / "wf30_split_audit.json").read_bytes()
            try:
                for field_path, bad_val in (
                    (("frame_hash_audit", "checked"), "false"),
                    (("frame_hash_audit", "checked"), 1),
                    (("val_manifest_checked",), "false"),
                    (("test_manifest_checked",), 1),
                    (("locked_splits_metadata_audit", "metadata_checked"), "false"),
                    (("locked_splits_metadata_audit", "metadata_checked"), 1),
                ):
                    aud = json.loads(orig_aud_bytes.decode("utf-8"))
                    cur = aud["sterility"]
                    for k in field_path[:-1]:
                        cur = cur[k]
                    cur[field_path[-1]] = bad_val
                    (splits_ok_dir / "wf30_split_audit.json").write_text(json.dumps(aud), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "#718"):
                        st.load_and_verify_prebuilt_wf30_splits(
                            splits_ok_dir,
                            require_frame_hashes_checked=True,
                            require_eval_manifests_checked=True,
                        )
            finally:
                (splits_ok_dir / "wf30_split_audit.json").write_bytes(orig_aud_bytes)

            # Rev 7: direct execution of splits_and_teacher.py without `-m` bootstraps REPO_ROOT to sys.path
            # and keeps torch_on_import == False
            import os
            import subprocess

            env_clean = os.environ.copy()
            env_clean.pop("PYTHONPATH", None)
            env_clean["CUDA_VISIBLE_DEVICES"] = "-1"
            p_help = subprocess.run(
                [sys.executable, "-B", str(REPO_ROOT / "scripts" / "anime_v3" / "splits_and_teacher.py"), "--help"],
                cwd=str(REPO_ROOT),
                env=env_clean,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_help.returncode, 0, msg=p_help.stderr)
            p_imp = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-c",
                    (
                        "import importlib.util, sys; "
                        f"spec=importlib.util.spec_from_file_location('st_direct', r'{REPO_ROOT / 'scripts' / 'anime_v3' / 'splits_and_teacher.py'}'); "
                        "mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); "
                        "assert 'torch' not in sys.modules; "
                        "from scripts.precheck_v4.multiscale_arms import build_precheck_v4_models; "
                        "print('DIRECT_IMPORT_OK')"
                    ),
                ],
                cwd=str(REPO_ROOT / "scripts" / "anime_v3"),
                env=env_clean,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_imp.returncode, 0, msg=p_imp.stderr)
            self.assertIn("DIRECT_IMPORT_OK", p_imp.stdout)


if __name__ == "__main__":
    unittest.main()
