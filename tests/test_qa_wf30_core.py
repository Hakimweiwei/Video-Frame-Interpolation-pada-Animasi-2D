"""QA independen Claude1 — kontrak inti WF #30 (30B, 30D, 30E). CPU-only, 0 GPU, 0 decode hold24/Val/Test."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402


class TestQA30BSplits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.anime_v3 import splits_and_teacher as st

        cls.st = st
        cls.res = st.build_and_audit_wf30_splits(data_root=REPO, check_frame_hashes=False)

    def _ep(self, r):
        return (str(r.get("Series_ID", r.get("Series_Group_ID"))), str(r.get("Episode_ID", "")))

    def test_01_counts_and_series(self):
        tr, dv, cs = self.res["train_rows"], self.res["dev_unseen_rows"], self.res["ctrl_seen_rows"]
        self.assertEqual(len(tr), 1529)
        self.assertEqual(len(dv), 16)
        self.assertEqual(len(cs), 14)  # Rev 2: 2 klip duplikat byte-identik dibuang
        self.assertFalse({r["clip_id"] for r in cs} & {"CLIP_2724", "CLIP_2793"})
        self.assertEqual({r["Series_Group_ID"] for r in tr}, {"DEMON_SLAYER", "JUJUTSU_KAISEN"})
        self.assertEqual({r["Series_Group_ID"] for r in dv}, {"AKUDAMA_DRIVE", "KATSUGEKI_TOUKEN_RANBU"})
        self.assertEqual({r["Series_Group_ID"] for r in cs}, {"DEMON_SLAYER", "JUJUTSU_KAISEN"})

    def test_02_independent_overlap_recompute(self):
        tr, dv, cs = self.res["train_rows"], self.res["dev_unseen_rows"], self.res["ctrl_seen_rows"]
        tr_c = {r["clip_id"] for r in tr}
        self.assertFalse(tr_c & {r["clip_id"] for r in dv})
        self.assertFalse(tr_c & {r["clip_id"] for r in cs})
        self.assertFalse({self._ep(r) for r in tr} & {self._ep(r) for r in dv})
        import csv

        def _cids(rel):
            with open(REPO / rel, encoding="utf-8-sig") as fh:
                return [row for row in csv.DictReader(fh)]

        dev56 = _cids("07_EVAL_RESULTS/wf26_precheck_multiscale_v4/dev56_locked_manifest.csv")
        anat80 = _cids("07_EVAL_RESULTS/m1_diag_anatomy_80/diagnosis_manifest_locked.csv")
        locked = {r["clip_id"] for r in dev56 + anat80}
        self.assertFalse(tr_c & locked, "train bocor ke dev56/anat80 (termasuk hold24 & G2 holdout)")
        forb = {"NARUTO_GROUP", "SOLO_LEVELING", "WIND_BREAKER", "FATE_GROUP", "GOD_OF_HIGH_SCHOOL", "VIVY"}
        self.assertFalse({r["Series_Group_ID"] for r in tr + dv + cs} & forb)

    def test_03_episode_overlap_disclosure(self):
        d = self.res["audit"]["ctrl_seen_episode_overlap_disclosure"]
        self.assertEqual(d["n_train_triplets_sharing_ctrl_episode"], 752)
        self.assertEqual(d["n_train_triplets_total"], 1529)
        self.assertEqual(d["n_ctrl_episodes_shared"], 10)

    def test_04_sterile_guard_rejects_forbidden_rows(self):
        st = self.st
        base = dict(self.res["train_rows"][0])
        for bad in ({"Series_Group_ID": "NARUTO_GROUP"}, {"Series_Group_ID": "FATE_GROUP"}):
            with self.assertRaises(ValueError):
                st.assert_sterile_wf30_rows([dict(base, **bad)], allowed_series=st.TRAIN_SERIES_G1_G2, context="qa")

    def test_05_colab_pack_arcname_denylist(self):
        from scripts import pack_colab_v3 as pk

        for bad in (
            "05_PATCHES_V3_EVAL/val_1080p_v3/x.webp",
            "05_PATCHES_V3_EVAL/test_1080p_v3/x.webp",
            "train/FATE_GROUP/CLIP_1/a.webp",
            "train/NARUTO_GROUP/CLIP_1/a.webp",
            "../escape.py",
            "/abs/x.py",
        ):
            with self.assertRaises(ValueError, msg=bad):
                pk.assert_safe_colab_v3_arcname(bad)


class TestQA30DTrainer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts import train_ifnet_anime_v3 as tr

        cls.tr = tr

    def test_06_locked_recipe(self):
        t = self.tr
        self.assertEqual(t.G0_CROP_PROBE_ORDER[:3], (576, 512, 448))
        self.assertLessEqual(t.G0_MAX_VRAM_MIB, 6795.0)
        self.assertEqual((t.G1_BASE_STEPS, t.G1_EXTENDED_STEPS, t.G2_EPOCHS), (1500, 3000, 4))
        self.assertEqual(t.LOCKED_EFFECTIVE_BATCH, 4)
        self.assertEqual(4 * (1529 // 4), 1528)
        self.assertEqual((t.LOCKED_LR_BACKBONE, t.LOCKED_LR_NEW_MODULES), (3e-5, 3e-4))
        self.assertAlmostEqual(t.compute_cosine_lr_multiplier(10**6, 1500), 0.10)
        self.assertLess(t.compute_cosine_lr_multiplier(0, 1500), 0.05)
        self.assertAlmostEqual(t.compute_cosine_lr_multiplier(75, 1500), 1.0, places=3)
        arms = {a: t.resolve_arm_config(a) for a in ("A", "B", "C", "C_bce0")}
        self.assertEqual({c["w_dists"] for c in arms.values()}, {0.1})
        self.assertEqual(arms["A"]["w_teacher_flow"], 0.0)
        self.assertGreater(arms["B"]["w_teacher_flow"], 0.0)
        self.assertGreater(arms["C"]["w_vis_bce"], 0.0)
        self.assertEqual(arms["C_bce0"]["w_vis_bce"], 0.0)
        self.assertTrue(arms["C_bce0"]["train_vis_modules"])

    def test_07_g1_extension_rule(self):
        t = self.tr
        self.assertTrue(t.should_extend_g1_from_step0([1.0] * 100 + [0.97] * 100))
        self.assertFalse(t.should_extend_g1_from_step0([1.0] * 100 + [0.99] * 100))
        self.assertFalse(t.should_extend_g1_from_step0([1.0] * 150))
        src = inspect.getsource(t.run_anime_v3_pipeline)
        self.assertIn("resume=False", src)  # perpanjangan wajib ulang dari step 0

    def test_08_g2_gate_and_auc(self):
        t = self.tr
        good = {
            "recovery_all_damaged": 0.04,
            "recovery_ci95": {"valid": True, "ci95_lo": 0.01},
            "net_flow_miss_recovery": 0.01,
            "delta_lpips_clean": 0.0005,
            "delta_line_f1_1px": -0.002,
            "delta_line_f1_1px_ci95": {"valid": True, "ci95_hi": 0.0},
            "delta_psnr_db": -0.01,
        }
        self.assertTrue(t.evaluate_g2_gate(good)["passed"])
        for k, v in (
            ("recovery_all_damaged", 0.029),
            ("recovery_ci95", {"valid": True, "ci95_lo": 0.0}),
            ("net_flow_miss_recovery", 0.0),
            ("delta_lpips_clean", 0.0011),
            ("delta_line_f1_1px", -0.011),
            ("delta_line_f1_1px_ci95", {"valid": True, "ci95_hi": -0.006}),
            ("delta_psnr_db", -0.06),
            ("delta_lpips_clean", float("nan")),
        ):
            self.assertFalse(t.evaluate_g2_gate(dict(good, **{k: v}))["passed"], k)
        self.assertAlmostEqual(t.compute_binary_roc_auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])), 1.0)
        self.assertTrue(np.isnan(t.compute_binary_roc_auc(np.array([1, 1]), np.array([0.1, 0.2]))))

    def test_09_portable_signature_excludes_host_bits(self):
        t = self.tr
        sig = t._build_portable_signature(
            mode="g2_screen", arm="C", crop_size=576, effective_batch=4, total_steps=1528, seed=42,
            arm_cfg=t.resolve_arm_config("C"), train_rows_digest="x", code_digest="y",
        )
        for k in ("microbatch", "device", "gpu", "data_root", "out_dir", "path"):
            self.assertNotIn(k, sig)
        for k in ("crop_size", "effective_batch", "arm", "train_rows_digest", "code_digest", "w_dists"):
            self.assertIn(k, sig)

    def test_10_notebook_thin_and_sterile(self):
        nb = json.loads((REPO / "colab_train_runner_v3.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        self.assertIn("train_ifnet_anime_v3.py", src)
        self.assertIn("--resume", src)
        self.assertIn("verify", src)
        low = src.lower()
        for bad in ("val_1080p_v3", "test_1080p_v3", "hold24_opened"):
            self.assertNotIn(bad, low)

    # ---- Kontrak yang wajib dipenuhi sebelum G1/G2 dijalankan Weiwei ----

    def test_11_clean_anchor_target_is_not_linear_blend(self):
        """Clean-anchor wajib ke output RIFE asli (base_s10), BUKAN blend linear 0.5*(A+C)."""
        t = self.tr
        row = self.__class__._first_train_row()
        ds = t._build_torch_dataset(
            [row], patch_root=REPO / "05_PATCHES_576_V3_CLEAN", teacher_manifest=None,
            teacher_shards_root=None, crop_size=576, augment=False, seed=0, dry_run_mock=False,
        )
        try:
            s = ds[0]
        except Exception:  # fail-closed (mis. menolak tanpa shard guru/base) juga diterima
            return
        blend = 0.5 * (s["img0"] + s["img1"])
        self.assertGreater(
            float((s["base_s10"] - blend).abs().max()), 1e-4,
            "base_s10 untuk clean-anchor = blend linear -> anchor menarik area bersih ke ghosting",
        )

    def test_12_real_g1_g2_eval_wired_in_cli(self):
        """Mode non-mock wajib punya evaluasi G1 inside-crop & G2 full-frame 1080p nyata, bukan NaN default."""
        src = inspect.getsource(self.tr.main)
        self.assertTrue(
            ("g1_eval_fn" in src) and ("g2_eval_fn" in src),
            "CLI tidak meneruskan evaluator G1/G2 -> gerbang selalu NaN/gagal tanpa evaluasi",
        )

    @staticmethod
    def _first_train_row():
        from scripts.anime_v3 import splits_and_teacher as st

        return st.build_and_audit_wf30_splits(data_root=REPO, check_frame_hashes=False)["train_rows"][0]


class TestQA30EGuards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.anime_v3 import l2_guards as lg

        cls.lg = lg

    def test_13_cut_calib_series_disjoint_and_sterile(self):
        lg = self.lg
        ok = [
            {"pair_id": "a", "split": "calib", "series": "DEMON_SLAYER"},
            {"pair_id": "b", "split": "test", "series": "JUJUTSU_KAISEN"},
        ]
        self.assertTrue(lg.assert_sterile_cut_calib_pairs(ok)["series_disjoint_ok"])
        with self.assertRaises(ValueError):
            lg.assert_sterile_cut_calib_pairs(ok + [{"pair_id": "c", "split": "test", "series": "DEMON_SLAYER"}])
        with self.assertRaises(ValueError):
            lg.assert_sterile_cut_calib_pairs([{"pair_id": "d", "split": "calib", "series": "FATE_GROUP"}])
        with self.assertRaises(ValueError):
            lg.assert_sterile_cut_calib_pairs([{"pair_id": "e", "split": "calib", "series": "DEMON_SLAYER",
                                               "frame0_path": "05_PATCHES_V3_EVAL/val_1080p_v3/x.png"}])
        self.assertIn("anime_v3", lg.SUPPORTED_BACKENDS)

    def test_14_confidence_fallback_frame_level(self):
        lg = self.lg
        rng = np.random.default_rng(0)
        fa = (rng.random((32, 48, 3)) * 255).astype(np.uint8)
        fc = fa.copy()
        sym = lambda a, c, t: a  # noqa: E731  — flip-ekuivarian -> tidak ada fallback
        ev = lg.evaluate_frame_confidence(fa, fc, 0.5, pred_u8=fa, interpolator=sym)
        self.assertFalse(ev.should_fallback)
        noisy = lambda a, c, t: (rng.random(a.shape) * 255).astype(np.uint8)  # noqa: E731
        ev2 = lg.evaluate_frame_confidence(fa, fc, 0.5, pred_u8=fa, interpolator=noisy, w0_u8=fa, w1_u8=255 - fa)
        self.assertTrue(ev2.should_fallback)
        self.assertTrue(ev2.trigger_reason.startswith("confidence_fallback:"))

    def test_15_telemetry_streak(self):
        trk = self.lg.FallbackTelemetryTracker()
        for r in ("interpolated", "hard_cut", "hard_cut", "interpolated", "confidence_fallback", "interpolated"):
            trk.record_slot(r)
        out = trk.finalize()
        self.assertEqual(out["total_synthetic_slots"], 6)
        self.assertEqual(out["total_held_slots"], 3)
        self.assertEqual(out["max_hold_streak"], 2)
        self.assertAlmostEqual(out["held_slot_pct"], 50.0)

    def test_16_p0_flags_opt_in(self):
        from scripts import rife_anime_pipeline_p0 as p0

        p = p0.build_arg_parser()
        sub = next(a for a in p._actions if a.__class__.__name__ == "_SubParsersAction")
        ren = next(v for k, v in sub.choices.items() if any(o.dest == "backend" for o in v._actions))
        d = {a.dest: a.default for a in ren._actions}
        self.assertEqual(d.get("enable_on_twos_dedup"), False)
        self.assertEqual(d.get("enable_confidence_fallback"), False)
        self.assertEqual(d.get("backend"), "rife426")



class TestQARev2Blockers(unittest.TestCase):
    """Asersi independen untuk Blocker Rev 1 (#398/#399/#400)."""

    # ---------------- #400 (30B+30D)
    def test_r2_01_frame_hash_default_on_and_dup_ctrl_excluded(self):
        from scripts.anime_v3 import splits_and_teacher as st

        sig = inspect.signature(st.build_and_audit_wf30_splits)
        self.assertIs(sig.parameters["check_frame_hashes"].default, True)
        self.assertEqual(set(st.EXCLUDED_DUPLICATE_CTRL_CLIPS), {"CLIP_2724", "CLIP_2793"})
        self.assertTrue(st.TEACHER_CACHE_SCHEMA_VERSION.endswith("_v3"))

    def test_r2_02_visibility_helper_truth_table(self):
        from scripts.anime_v3 import splits_and_teacher as st

        fb = np.array([True, True, False, True, True])
        inb = np.array([True, True, True, False, True])
        err = np.array([0.0, 1.0, 1.0, 1.0, 0.5 * (st.VIS_POS_ERR_THRESH + st.VIS_NEG_ERR_THRESH)])
        pos, valid = st.compute_visibility_labels(fb, inb, err)
        np.testing.assert_array_equal(pos, [True, False, False, False, False])
        # idx1: fb&inb tapi err besar -> bukan neg (neg butuh ~fb|~inb) -> ignore; idx2/3 -> neg; idx4 -> ignore
        np.testing.assert_array_equal(valid, [True, False, True, True, False])
        src = inspect.getsource(sys.modules["scripts.train_ifnet_anime_v3"] if "scripts.train_ifnet_anime_v3" in sys.modules
                                else __import__("scripts.train_ifnet_anime_v3", fromlist=["x"]))
        self.assertIn("compute_visibility_labels", src, "Vis AUC G2 wajib memakai helper label yang sama dgn teacher")

    def test_r2_03_teacher_mask_uses_per_side_rife_warp_not_final_pred(self):
        from scripts.anime_v3 import splits_and_teacher as st

        rng = np.random.default_rng(1)
        h = w = 32
        a = rng.random((h, w, 3)).astype(np.float32)
        b = rng.random((h, w, 3)).astype(np.float32)
        c = rng.random((h, w, 3)).astype(np.float32)
        zero_flow = lambda x, y: np.zeros((2, x.shape[0], x.shape[1]), np.float32)  # noqa: E731
        # Prediksi akhir RIFE sempurna (=GT) tapi warp per sisi buruk -> versi lama (vs pred) memberi valid=0 semua
        rife_bad_warps = lambda x, y, t: {"pred": b.copy(), "w0": 1.0 - b, "w1": 1.0 - b}  # noqa: E731
        out = st.compute_teacher_supervision_halfres(a, b, c, raft_flow_fn=zero_flow, base_rife_fn=rife_bad_warps)
        self.assertGreater(int(out["valid_ba"].sum()), 0)
        self.assertGreater(int(out["valid_bc"].sum()), 0)
        rife_good_warps = lambda x, y, t: {"pred": 1.0 - b, "w0": b.copy(), "w1": b.copy()}  # noqa: E731
        out2 = st.compute_teacher_supervision_halfres(a, b, c, raft_flow_fn=zero_flow, base_rife_fn=rife_good_warps)
        self.assertEqual(int(out2["valid_ba"].sum()), 0)
        self.assertEqual(int(out2["valid_bc"].sum()), 0)

    def test_r2_04_teacher_manifest_rejects_mock_and_old_schema(self):
        from scripts.anime_v3 import splits_and_teacher as st

        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / "teacher_shards_manifest.json"
            for man in (
                {"schema_version": st.TEACHER_CACHE_SCHEMA_VERSION, "dry_run_mock": True, "shards": [{}]},
                {"schema_version": "wf30_raft_teacher_halfres_fp16_v2", "dry_run_mock": False, "shards": [{}]},
            ):
                mp.write_text(json.dumps(man), encoding="utf-8")
                with self.assertRaises(ValueError):
                    st.verify_teacher_shards_manifest(mp)

    def test_r2_05_resume_signature_binds_teacher_sha(self):
        t = __import__("scripts.train_ifnet_anime_v3", fromlist=["x"])
        kw = dict(mode="g2_screen", arm="C", crop_size=576, effective_batch=4, total_steps=1528, seed=42,
                  arm_cfg=t.resolve_arm_config("C"), train_rows_digest="x", code_digest="y")
        s1 = t._build_portable_signature(teacher_manifest_sha256="aaa", **kw)
        s2 = t._build_portable_signature(teacher_manifest_sha256="bbb", **kw)
        self.assertNotEqual(s1, s2)

    def test_r2_06_backbone_fail_closed(self):
        t = __import__("scripts.train_ifnet_anime_v3", fromlist=["x"])
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                t._resolve_and_verify_backbone_ckpt(data_root=Path(td), backbone_ckpt=None, dry_run_mock=False)
            fake = Path(td) / "flownet.pkl"
            fake.write_bytes(b"x")
            with self.assertRaises(ValueError):
                t._resolve_and_verify_backbone_ckpt(data_root=Path(td), backbone_ckpt=fake, dry_run_mock=False,
                                                    expected_flownet_sha256="0" * 64)

    def test_r2_07_ema_warmup_and_g1_cap(self):
        t = __import__("scripts.train_ifnet_anime_v3", fromlist=["x"])
        self.assertAlmostEqual(t.compute_ema_decay(0), 0.1)
        self.assertAlmostEqual(t.compute_ema_decay(90), 0.91)
        self.assertAlmostEqual(t.compute_ema_decay(10**6), 0.999)
        # bobot step-0 tersisa setelah 1500 step jauh < 0.223 (tanpa warmup)
        resid = float(np.prod([t.compute_ema_decay(s) for s in range(1500)]))
        self.assertLess(resid, 1e-3)
        self.assertEqual(t.G1_EXTENDED_STEPS, 3000)
        src = inspect.getsource(t.run_anime_v3_pipeline)
        self.assertNotIn("6000", src)

    def test_r2_08_dataset_picklable_and_epoch_varying_aug(self):
        import pickle

        t = __import__("scripts.train_ifnet_anime_v3", fromlist=["x"])
        rows = [{"triplet_id": "mock_0", "rel_A": "__missing__"}]
        mk = lambda e: t.AnimeV3TorchDataset(rows, patch_root=REPO / "__nope__", teacher_manifest=None,  # noqa: E731
                                             teacher_shards_root=None, crop_size=32, augment=True, seed=7,
                                             dry_run_mock=True, epoch=e)
        ds0 = pickle.loads(pickle.dumps(mk(0)))
        a0, a0b, a1 = ds0[0]["img0"], mk(0)[0]["img0"], mk(1)[0]["img0"]
        self.assertTrue(bool((a0 == a0b).all()), "deterministik per (seed,epoch,idx)")
        self.assertFalse(bool((a0 == a1).all()), "epoch berbeda wajib menghasilkan sampel/augmentasi berbeda")

    def test_r2_09_decode_arg_order(self):
        t = __import__("scripts.train_ifnet_anime_v3", fromlist=["x"])
        src = inspect.getsource(t._decode_eval_triplet_fullframe_or_mock)
        self.assertIn("_default_decode_triplet_1080p(data_root, row)", src)
        from scripts import diag_rife_anime_anatomy as dg

        self.assertEqual(list(inspect.signature(dg._default_decode_triplet_1080p).parameters)[:2], ["data_root", "row"])

    def test_r2_10_colab_bundle_contents_and_runner(self):
        src = (REPO / "scripts" / "pack_colab_v3.py").read_text(encoding="utf-8")
        for need in ("metrics_and_stats_1080p.py", "raft_splat_unet.py", "precheck_v3", "diag_rife_anime_anatomy.py",
                     "wf30_split_audit.json", "pinned_weights_sha256"):
            self.assertIn(need, src, need)
        nb = (REPO / "colab_train_runner_v3.ipynb").read_text(encoding="utf-8")
        for need in ("--use-prebuilt-splits", "--expected-flownet-sha256", "--expected-raft-sha256"):
            self.assertIn(need, nb, need)

    # ---------------- #399 (30C)
    def test_r2_11_clean_anchor_denom_fullres_and_hw_guard(self):
        import torch
        from scripts.anime_v3 import losses_v3 as lv

        g = torch.Generator().manual_seed(0)
        half = (torch.rand(2, 1, 8, 8, generator=g) > 0.5).float()
        full = torch.nn.functional.interpolate(half, size=(16, 16), mode="nearest")
        gt = torch.rand(2, 3, 16, 16, generator=g)
        d_half = lv.compute_effective_batch_valid_denoms({"clean_mask": half, "gt": gt})
        d_full = lv.compute_effective_batch_valid_denoms({"clean_mask": full, "gt": gt})
        self.assertEqual(tuple(d_half["clean_mask_hw"]), (16, 16))
        self.assertAlmostEqual(float(d_half["clean_mask"]), float(full.sum()), delta=1e-5)
        self.assertAlmostEqual(float(d_half["clean_mask"]), float(d_full["clean_mask"]), delta=1e-5)

    def test_r2_12_default_param_groups_match_locked_recipe(self):
        from model.IFNet_AnimeV3 import IFNetAnimeV3

        m = IFNetAnimeV3()
        groups = m.get_optimizer_param_groups()
        alpha_id = id(m.alpha_raw)
        lrs = set()
        for gr in groups:
            lrs.add(round(float(gr["lr"]), 8))
            for p in gr["params"]:
                if id(p) == alpha_id or p.ndim <= 1:
                    self.assertEqual(float(gr.get("weight_decay", 0.0)), 0.0)
        self.assertTrue(lrs <= {3e-5, 3e-4}, lrs)

    # ---------------- #398 (30E)
    def test_r2_13_zero_flash_fail_closed_and_calib_ban(self):
        from scripts.anime_v3 import l2_guards as lg

        rows = [{"multicat_category": "cut", "is_hard_cut": True}] * 5 + [{"multicat_category": "normal", "is_hard_cut": False}] * 5
        out = lg.summarize_multicat_cut_rows(rows)
        self.assertFalse(out["meets_targets"], "0 sampel flash tidak boleh lolos target FPR")
        for s in ("AKUDAMA_DRIVE", "KATSUGEKI_TOUKEN_RANBU"):
            self.assertIn(s, lg.FORBIDDEN_CALIB_SERIES)
            with self.assertRaises(ValueError):
                lg.assert_sterile_cut_calib_pairs([{"pair_id": "x", "split": "calib", "series": s}])

    def test_r2_14_eval_cuts_sterile_by_default(self):
        from scripts import rife_anime_pipeline_p0 as p0

        p = p0.build_arg_parser()
        sub = next(a for a in p._actions if a.__class__.__name__ == "_SubParsersAction")
        ec = sub.choices["eval-cuts"]
        d = {a.dest: a.default for a in ec._actions}
        self.assertIs(d.get("strict_sterile"), True)
        self.assertIs(inspect.signature(p0.evaluate_cut_pairs).parameters["strict_sterile"].default, True)


class TestQARev3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts import train_ifnet_anime_v3, pack_colab_v3
        from scripts.anime_v3 import splits_and_teacher

        cls.t, cls.p, cls.s = train_ifnet_anime_v3, pack_colab_v3, splits_and_teacher
        cls.split = cls.s.build_and_audit_wf30_splits(data_root=REPO, check_frame_hashes=False)
        cls.g1 = cls.s.select_g1_stratified_rows(cls.split["train_rows"])

    def test_g1_real_coordinates_and_membership(self):
        from collections import Counter
        self.assertEqual(Counter(r["Series_Group_ID"] for r in self.g1),
                         {"DEMON_SLAYER": 12, "JUJUTSU_KAISEN": 12})
        rows = self.g1 + self.split["dev_unseen_rows"] + self.split["ctrl_seen_rows"]
        self.assertEqual(len({r["triplet_id"] for r in rows}), 54)
        for r in self.g1:
            for size in (576, 512, 448, 384, 320):
                y, x = self.t._g1_train_crop_slices(r, (1080, 1920), size)
                off = (576 - size) // 2
                self.assertEqual((y.start, x.start, y.stop-y.start, x.stop-x.start),
                                 (int(r["y0"])+off, int(r["x0"])+off, size, size))
        with self.assertRaises(ValueError):
            self.t._g1_train_crop_slices({}, (1080, 1920), 512)

    def test_real_g1_no_patch_fallback(self):
        from unittest.mock import patch
        from scripts import diag_rife_anime_anatomy as diag
        decode = self.t._decode_eval_triplet_fullframe_or_mock
        with patch.object(diag, "_default_decode_triplet_1080p", side_effect=FileNotFoundError) as reader:
            with self.assertRaises(FileNotFoundError):
                decode(self.g1[0], REPO, dry_run_mock=False)
            reader.assert_called_once_with(REPO, self.g1[0])
        with self.assertRaises(KeyError):
            decode(self.g1[0], REPO, dry_run_mock=False, eval_png_cache={"manifest": {}})

    def test_nonmock_cache_rejects_patch_with_valid_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            def patch_decode(*_):
                return (np.zeros((576, 576, 3), np.float32),) * 3

            with self.assertRaises(ValueError, msg="Non-mock eval accepted 576x576 PNG as full-frame"):
                self.p.build_eval_frames_png_cache(self.g1[:1], tmp, decode_fn=patch_decode)
                cache = self.t._load_eval_frames_png_manifest(tmp)
                self.t._decode_eval_triplet_fullframe_or_mock(
                    self.g1[0], REPO, dry_run_mock=False, eval_png_cache=cache)

    def test_colab_code_and_preflight(self):
        from unittest.mock import patch
        from scripts.precheck_v3 import data_and_models
        paths = set(self.p.ALLOWLISTED_STATIC_CODE_RELS)
        root = "08_VISUAL_COMPARISON/gate0_flow_teacher_audit/"
        required = {root + "audit_gate0_flow_teachers.py", "scripts/config.py", "model/RIFE_HDv3.py",
                    "model/loss.py", "scripts/rife_anime_pipeline_p0.py", "scripts/vfi_v2/character_bg_roi.py"}
        gm = {p.relative_to(REPO).as_posix() for p in (REPO/root/"gmflow").glob("*.py")}
        self.assertEqual(len(gm), 9)
        self.assertFalse((required | gm) - paths)
        for rel in required | gm:
            self.assertTrue((REPO/rel).is_file(), rel)
        nb = json.loads((REPO/"colab_train_runner_v3.ipynb").read_text(encoding="utf-8"))
        code = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        self.assertIn("'pip', 'install', '-q', 'lpips', 'safetensors'", code)
        self.assertIn("fh_tar.read(4 * 1024 * 1024)", code)
        src = inspect.getsource(self.t.run_anime_v3_pipeline)
        self.assertLess(src.index("_preflight_eval_dependencies("), src.index("_run_training_loop("))
        with patch.object(data_and_models, "build_precheck_models",
                          return_value={"rife_s10_fn": object(), "lpips_spatial_fn": object()}):
            with self.assertRaisesRegex(RuntimeError, "raft_flow_fn"):
                self.t._preflight_eval_dependencies(data_root=REPO, device="cpu", dry_run_mock=False)

    def test_cli_and_prebuilt_audit(self):
        self.assertTrue(self.p.build_arg_parser().parse_args(["--out-dir", "."]).build_eval_frames_png)
        self.assertTrue(self.s.build_arg_parser().parse_args(["--out-dir", "."]).check_frame_hashes)
        with tempfile.TemporaryDirectory() as tmp:
            audit = Path(tmp)/"wf30_split_audit.json"
            for checked, msg in [(False, "checked"), (True, "dhash")]:
                audit.write_text(json.dumps({"schema_version": self.s.WF30_SPLIT_SCHEMA_VERSION,
                                             "sterility": {"frame_hash_audit": {"checked": checked}}}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, msg):
                    self.s.load_and_verify_prebuilt_wf30_splits(tmp)

    def test_teacher_pin_and_per_side_warps(self):
        s = self.s
        self.assertEqual(s.PINNED_FLOWNET_SHA256, "45c7f74156704769dc9f85cfcaf8552e1e926f9399dcfa3a553dee88fac6f53f")
        self.assertEqual(s.PINNED_RAFT_SHA256, "77a52e9178afda73c44860ca996774780496341b84e588a15cd6c14d5fb2a81a")
        self.assertTrue(s.TEACHER_CACHE_SCHEMA_VERSION.endswith("_v3"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"manifest.json"
            for key in ("flownet_sha256", "raft_ckpt_sha256"):
                for bad in ("missing", "0"*64):
                    data = dict(schema_version=s.TEACHER_CACHE_SCHEMA_VERSION, flownet_sha256=s.PINNED_FLOWNET_SHA256,
                                raft_ckpt_sha256=s.PINNED_RAFT_SHA256)
                    data[key] = bad
                    path.write_text(json.dumps(data), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, key):
                        s.verify_teacher_shards_manifest(path)
        img = np.zeros((32, 32, 3), np.float32)
        for side in ("w0", "w1"):
            with self.assertRaisesRegex(ValueError, "w0"):
                s.compute_teacher_supervision_halfres(img, img, img,
                    raft_flow_fn=lambda *_: np.zeros((2, 32, 32), np.float32),
                    base_rife_fn=lambda *_: {"pred": img, side: img})

    def test_all_arms_uniform_extension(self):
        from unittest.mock import patch
        run = self.t.run_anime_v3_pipeline
        for trigger in (None, "B"):
            def fake(**kw):
                return {"passed": True, "extension_recommended": kw["arm"] == trigger}
            with tempfile.TemporaryDirectory() as tmp, patch.object(self.t, "run_anime_v3_pipeline", side_effect=fake) as child:
                run(mode="g1_overfit", arm="ALL", out_dir=tmp, device="cpu")
                actual = [(c.kwargs["arm"], c.kwargs["g1_steps"], c.kwargs["g1_force_extended"])
                          for c in child.call_args_list]
                budgets = [1500, 3000] if trigger else [1500]
                self.assertEqual(actual, [(a, n, n == 3000) for n in budgets for a in "ABC"])

    def test_digest_batch_amp_and_fb(self):
        t = self.t
        r = self.g1[0]
        for key in r:
            self.assertNotEqual(t._rows_digest([r]), t._rows_digest([{**r, key: "changed"}]), key)
        self.assertEqual(t.LOCKED_EFFECTIVE_BATCH, 4)
        args = {k: None for k in inspect.signature(t._run_training_loop).parameters}
        args.update(effective_batch=2, microbatch=1, dry_run_mock=False)
        with self.assertRaisesRegex(ValueError, "effective_batch"):
            t._run_training_loop(**args)
        src = inspect.getsource(t._run_training_loop)
        self.assertRegex(src, r"if scale_after < scale_before:\s+step_applied = False")
        self.assertRegex(src, r"if step_applied:\s+_update_ema\([^\n]+\n\s+step \+= 1")
        f = np.zeros((2, 16, 16), np.float32)
        b = f.copy()
        # Rev 4 (#712): tol = 3.0 + 0.05*max(|fwd|, |bwd_warped|): 3.1 <= 3.155 lolos, 3.2 > 3.16 gagal
        b[0, 5, 5:7] = (3.1, 3.2)
        ok, _ = t._fb_consistency_fullres_3px(f, b)
        self.assertEqual(ok[5, 5:7].tolist(), [True, False])

    def test_complete_bundle_rejects_missing_teacher_and_53_png(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            opts = dict(split_result=self.split, include_patches=False, eval_frames_dir=root)
            with self.assertRaisesRegex(ValueError, "teacher-shards-dir"):
                self.p.pack_colab_v3_bundle(root, **opts)
            rows = self.g1 + self.split["dev_unseen_rows"] + self.split["ctrl_seen_rows"]
            (root/"eval_frames_manifest.json").write_text(
                json.dumps({"triplets": {r["triplet_id"]: {} for r in rows[:-1]}}), encoding="utf-8")
            (root/"teacher_shards_manifest.json").write_text("{}", encoding="utf-8")
            teacher = {"triplet_index": {}, "shards": []}
            with patch.object(self.p, "verify_teacher_shards_manifest", return_value=teacher):
                with self.assertRaisesRegex(ValueError, "Teacher shards tidak lengkap"):
                    self.p.pack_colab_v3_bundle(root, teacher_shards_dir=root, **opts)
                teacher["triplet_index"] = {r["triplet_id"]: {} for r in self.split["train_rows"]}
                with self.assertRaisesRegex(ValueError, "1/54"):
                    self.p.pack_colab_v3_bundle(root, teacher_shards_dir=root, **opts)



class TestQARev4(unittest.TestCase):
    """Asersi independen Rev 4 (#707, #708, #709, #711, #712, shard size)."""

    @classmethod
    def setUpClass(cls):
        from scripts import pack_colab_v3, train_ifnet_anime_v3
        from scripts.anime_v3 import splits_and_teacher

        cls.t, cls.p, cls.s = train_ifnet_anime_v3, pack_colab_v3, splits_and_teacher
        cls.split = cls.s.build_and_audit_wf30_splits(data_root=REPO, check_frame_hashes=False)
        cls.g1 = cls.s.select_g1_stratified_rows(cls.split["train_rows"])
        cls.eval_ids = [r["triplet_id"] for r in cls.g1 + cls.split["dev_unseen_rows"] + cls.split["ctrl_seen_rows"]]
        cls.train_ids = [r["triplet_id"] for r in cls.split["train_rows"]]

    def _find(self, obj, key):
        if isinstance(obj, dict):
            if key in obj:
                return obj[key]
            for v in obj.values():
                got = self._find(v, key)
                if got is not None:
                    return got
        return None

    def test_r4_01_shard_size_and_cache(self):
        self.assertEqual(self.s.DEFAULT_SHARD_SIZE, 4)
        self.assertEqual(self.s._load_teacher_shard_npz_cached.cache_info().maxsize, 32)

    def test_r4_02_eval_manifests_required(self):
        self.assertIs(inspect.signature(self.s.build_and_audit_wf30_splits).parameters["require_eval_manifests"].default, True)
        with tempfile.TemporaryDirectory() as td:
            for kw in ("val_v3_manifest_path", "test_v3_manifest_path"):
                with self.assertRaises(FileNotFoundError, msg=kw):
                    self.s.build_and_audit_wf30_splits(data_root=REPO, check_frame_hashes=False,
                                                       **{kw: Path(td) / "missing.csv"})
        self.assertIs(self._find(self.split["audit"], "val_manifest_checked"), True)
        self.assertIs(self._find(self.split["audit"], "test_manifest_checked"), True)

    def test_r4_03_locked_metadata_audit_distinguishes_hash(self):
        m = self._find(self.split["audit"], "locked_splits_metadata_audit")
        self.assertIsInstance(m, dict)
        self.assertIs(m["metadata_checked"], True)
        self.assertIs(m["frame_hash_checked"], False, "metadata audit tidak boleh mengklaim hash frame tersegel")
        for k, v in m.items():
            if k.startswith("overlap_"):
                self.assertEqual(v, 0, k)
        self.assertIn("overlap_original_path", m)

    def test_r4_04_prebuilt_loader_rejects_unchecked_eval_manifests(self):
        with tempfile.TemporaryDirectory() as td:
            audit = {"schema_version": self.s.WF30_SPLIT_SCHEMA_VERSION,
                     "sterility": {"frame_hash_audit": {"checked": True, "frame_dhash_audit_sha256": "ab" * 32},
                                   "val_manifest_checked": False, "test_manifest_checked": True},
                     "output_csv_sha256": {}}
            (Path(td) / "wf30_split_audit.json").write_text(json.dumps(audit), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "#711"):
                self.s.load_and_verify_prebuilt_wf30_splits(td)

    def _pack(self, root, **kw):
        opts = dict(split_result=self.split, include_patches=False, require_complete_bundle=False)
        opts.update(kw)
        return self.p.pack_colab_v3_bundle(root / "out", **opts)

    def test_r4_05_eval_png_extra_id_and_hw_rejected(self):
        import cv2

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ef = root / "ef"
            ef.mkdir()
            png = np.zeros((576, 576, 3), np.uint8)
            cv2.imwrite(str(ef / "x.png"), png)
            meta = {"hw": [1080, 1920], "rel_A": "x.png", "rel_B": "x.png", "rel_C": "x.png"}
            man = {"triplets": {self.eval_ids[0]: meta, "NARUTO_GROUP__CLIP_9999__t0": meta}}
            (ef / "eval_frames_manifest.json").write_text(json.dumps(man), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "ekstra"):
                self._pack(root, eval_frames_dir=ef)
            man = {"triplets": {self.eval_ids[0]: meta}}  # meta bilang 1080p, PNG aktual 576
            (ef / "eval_frames_manifest.json").write_text(json.dumps(man), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Dimensi aktual"):
                self._pack(root, eval_frames_dir=ef)
            man = {"triplets": {self.eval_ids[0]: dict(meta, hw=[576, 576])}}
            (ef / "eval_frames_manifest.json").write_text(json.dumps(man), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hw"):
                self._pack(root, eval_frames_dir=ef)

    def test_r4_06_teacher_extra_id_and_hidden_npz_triplet_rejected(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            td_dir = root / "teach"
            td_dir.mkdir()
            (td_dir / "teacher_shards_manifest.json").write_text("{}", encoding="utf-8")
            idx = {tid: {"rel_path": "s.npz", "local_idx": i} for i, tid in enumerate(self.train_ids)}
            extra = dict(idx, EXTRA__t0={"rel_path": "s.npz", "local_idx": len(idx)})
            man = {"triplet_index": extra, "shards": [{"rel_path": "s.npz"}]}
            with patch.object(self.p, "verify_teacher_shards_manifest", return_value=man):
                with self.assertRaisesRegex(ValueError, "ekstra"):
                    self._pack(root, teacher_shards_dir=td_dir)
            hidden = list(self.train_ids)
            hidden[5] = "HIDDEN__t0"
            np.savez(td_dir / "s.npz", triplet_ids=np.array(hidden))
            man = {"triplet_index": idx, "shards": [{"rel_path": "s.npz"}]}
            with patch.object(self.p, "verify_teacher_shards_manifest", return_value=man):
                with self.assertRaisesRegex(ValueError, "tersembunyi"):
                    self._pack(root, teacher_shards_dir=td_dir)

    def test_r4_07_fb_tolerance_matches_teacher_rule(self):
        f = np.zeros((2, 16, 16), np.float32)
        f[0] = 10.0  # fwd 10 px; bwd ter-warp -12.05 px -> err 2.05 (abs) ... uji bahwa max(fwd,bwd) dipakai
        b = np.zeros((2, 16, 16), np.float32)
        b[0] = -13.6  # err 3.6 ; tol fwd-only = 3.5 (gagal), tol max = 3.0+0.05*13.6 = 3.68 (lolos)
        ok, inb = self.t._fb_consistency_fullres_3px(f, b)
        self.assertTrue(bool(ok[inb].all()), "toleransi harus memakai max(|fwd|, |bwd_warped|) seperti teacher")



class TestQARev5(TestQARev4):
    """Asersi independen Rev 5 (#713, #714, prebuilt metadata, PNG schema/SHA, NPZ rows, #715).

    Manifest Val/Test sintetis (0 akses isi manifest tersegel)."""

    def _write_csv(self, path, rows, header=("Series_Group_ID", "clip_id", "triplet_id", "rel_A", "rel_B", "rel_C")):
        import csv

        with open(path, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(header))
            w.writeheader()
            for r in rows:
                w.writerow(r)

    def _synthetic_row(self, series, n):
        return {"Series_Group_ID": series, "clip_id": f"CLIP_SYN{n}", "triplet_id": f"{series}__CLIP_SYN{n}__t0",
                "rel_A": f"frames/syn{n}_a.png", "rel_B": f"frames/syn{n}_b.png", "rel_C": f"frames/syn{n}_c.png"}

    def test_r5_01_empty_eval_manifest_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            empty = Path(td) / "empty.csv"
            good = Path(td) / "good.csv"
            self._write_csv(empty, [])
            self._write_csv(good, [self._synthetic_row("BLACK_CLOVER", 1)])
            for kw in ({"val_v3_manifest_path": empty, "test_v3_manifest_path": good},
                       {"val_v3_manifest_path": good, "test_v3_manifest_path": empty}):
                with self.assertRaisesRegex(ValueError, "#713"):
                    self.s.build_and_audit_wf30_splits(data_root=REPO, check_frame_hashes=False, **kw)

    def test_r5_02_active_series_in_locked_split_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            good = Path(td) / "good.csv"
            self._write_csv(good, [self._synthetic_row("BLACK_CLOVER", 1)])
            for i, series in enumerate(("AKUDAMA_DRIVE", "KATSUGEKI_TOUKEN_RANBU", "DEMON_SLAYER", "JUJUTSU_KAISEN")):
                bad = Path(td) / f"bad{i}.csv"
                self._write_csv(bad, [self._synthetic_row(series, 10 + i)])
                with self.assertRaises(ValueError, msg=series):
                    self.s.build_and_audit_wf30_splits(data_root=REPO, check_frame_hashes=False,
                                                       val_v3_manifest_path=bad, test_v3_manifest_path=good)

    def test_r5_03_prebuilt_rejects_metadata_unchecked(self):
        with tempfile.TemporaryDirectory() as td:
            audit = {"schema_version": self.s.WF30_SPLIT_SCHEMA_VERSION,
                     "sterility": {"frame_hash_audit": {"checked": True, "frame_dhash_audit_sha256": "ab" * 32},
                                   "val_manifest_checked": True, "test_manifest_checked": True,
                                   "locked_splits_metadata_audit": {"metadata_checked": False}},
                     "locked_splits_metadata_audit": {"metadata_checked": False},
                     "output_csv_sha256": {}}
            (Path(td) / "wf30_split_audit.json").write_text(json.dumps(audit), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "metadata_checked"):
                self.s.load_and_verify_prebuilt_wf30_splits(td)

    def _png_dir(self, root, **meta_over):
        import cv2

        ef = root / "ef"
        ef.mkdir(exist_ok=True)
        cv2.imwrite(str(ef / "x.png"), np.zeros((1080, 1920, 3), np.uint8))
        sha = hashlib.sha256((ef / "x.png").read_bytes()).hexdigest()
        meta = {"hw": [1080, 1920], "rel_A": "x.png", "rel_B": "x.png", "rel_C": "x.png",
                "sha256_A": sha, "sha256_B": sha, "sha256_C": sha}
        man = {"schema_version": "wf30_eval_frames_png_v1", "triplets": {self.eval_ids[0]: meta}}
        man.update(meta_over.pop("_man", {}))
        meta.update(meta_over)
        (ef / "eval_frames_manifest.json").write_text(json.dumps(man), encoding="utf-8")
        return ef

    def test_r5_04_packer_png_schema_and_sha(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._pack(root, eval_frames_dir=self._png_dir(root))  # kontrol positif: valid lolos
            for over in ({"_man": {"schema_version": "wf30_eval_frames_png_v0"}}, {"sha256_B": "0" * 64}, {"sha256_C": ""}):
                with self.assertRaises(ValueError, msg=str(over)):
                    self._pack(root, eval_frames_dir=self._png_dir(root, **over))

    def test_r5_05_npz_extra_rows_rejected(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tdir = root / "teach"
            tdir.mkdir()
            (tdir / "teacher_shards_manifest.json").write_text("{}", encoding="utf-8")
            idx = {tid: {"rel_path": "s.npz", "local_idx": i} for i, tid in enumerate(self.train_ids)}
            n = len(self.train_ids)
            np.savez(tdir / "s.npz", triplet_ids=np.array(self.train_ids), base_pred_u8=np.zeros((n + 1, 1), np.uint8))
            man = {"triplet_index": idx, "shards": [{"rel_path": "s.npz"}], "n_triplets": n}
            with patch.object(self.p, "verify_teacher_shards_manifest", return_value=man):
                with self.assertRaises(ValueError):
                    self._pack(root, teacher_shards_dir=tdir)
                np.savez(tdir / "s.npz", triplet_ids=np.array(self.train_ids), base_pred_u8=np.zeros((n, 1), np.uint8))
                self._pack(root, teacher_shards_dir=tdir)  # kontrol positif: jumlah baris cocok lolos

    def test_r5_06_decoder_rejects_empty_sha_nonmock(self):
        with tempfile.TemporaryDirectory() as td:
            ef = self._png_dir(Path(td), sha256_A="")
            cache = {"root": ef, "manifest": json.loads((ef / "eval_frames_manifest.json").read_text(encoding="utf-8"))}
            with self.assertRaisesRegex(ValueError, "sha256_A"):
                self.t._decode_from_eval_png_cache(self.eval_ids[0], cache, expected_hw=(1080, 1920))
            ef = self._png_dir(Path(td))
            cache = {"root": ef, "manifest": json.loads((ef / "eval_frames_manifest.json").read_text(encoding="utf-8"))}
            a, b, c = self.t._decode_from_eval_png_cache(self.eval_ids[0], cache, expected_hw=(1080, 1920))
            self.assertEqual(a.shape[:2], (1080, 1920))

    def test_r5_07_ema_epoch_snapshot(self):
        # Rev 6: diganti uji perilaku (lihat TestQARev6.test_r6_01)
        self.assertTrue(hasattr(self.t, "_load_and_validate_train_state"))



class TestQARev6(unittest.TestCase):
    """Uji perilaku Rev 6: snapshot per-epoch (disk G1, #717, digest EMA), #716, #718."""

    @classmethod
    def setUpClass(cls):
        from scripts import train_ifnet_anime_v3
        from scripts.anime_v3 import splits_and_teacher

        cls.t, cls.s = train_ifnet_anime_v3, splits_and_teacher

    def _run(self, root, mode, out, **kw):
        base = dict(arm="C", data_root=root, out_dir=out, device="cpu", dry_run_mock=True, crop_size=64,
                    effective_batch=4, microbatch=2, save_every_steps=1, enforce_exact_counts=False)
        base.update(kw)
        return self.t.run_anime_v3_pipeline(mode=mode, **base)

    def test_r6_01_snapshots_only_in_g2_and_resumable(self):
        import torch
        from test_train_ifnet_anime_v3 import _mk_synthetic_repo

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _mk_synthetic_repo(root, n_train=4)
            # G1 melewati beberapa batas epoch (12 step) -> tetap 0 snapshot per-epoch
            out_g1 = root / "g1"
            self._run(root, "g1_overfit", out_g1, g1_steps=12,
                      g1_eval_fn=lambda _p: {"inside_crop_rec_all": 0.15, "inside_crop_dclean": 0.0001, "full_frame_diag": {}})
            self.assertEqual(sorted(x.name for x in out_g1.rglob("*_ep*.pt")), [])
            # G2 dua epoch -> tepat satu ema_ep & state_ep per epoch
            out_g2 = root / "g2"
            self._run(root, "g2_screen", out_g2, g2_epochs=2,
                      g2_eval_fn=lambda _p: {"dev_unseen_summary": {}, "vis_auc_dev": 0.8, "ctrl_seen_summary": {}})
            self.assertEqual(sorted(x.name for x in out_g2.glob("ema_ep*.pt")), ["ema_ep001.pt", "ema_ep002.pt"])
            self.assertEqual(sorted(x.name for x in out_g2.glob("state_ep*.pt")), ["state_ep001.pt", "state_ep002.pt"])
            for ep in (1, 2):
                meta = torch.load(str(out_g2 / f"ema_ep{ep:03d}.pt"), map_location="cpu", weights_only=True)["metadata"]
                for k in ("code_sha256", "manifest_sha256", "teacher_manifest_sha256", "recipe_config", "signature"):
                    self.assertIn(k, meta)
                self.assertRegex(str(meta["code_sha256"]), r"^[0-9a-f]{64}$")
                self.assertTrue(str(meta["manifest_sha256"]).strip())
                st = self.t._load_and_validate_train_state(out_g2 / f"state_ep{ep:03d}.pt", expected_signature=meta["signature"])
                self.assertEqual(int(st["epoch"]), ep)
                self.assertEqual(int(st["sampler_cursor"]), 0)
                for k in ("optimizer_state_dict", "scaler_state_dict", "torch_cpu_rng", "step", "loss_history"):
                    self.assertIn(k, st)
            # signature yang berbeda wajib ditolak (snapshot tidak bisa dipakai lintas resep)
            bad_sig = dict(meta["signature"], arm="A")
            with self.assertRaises(Exception):
                self.t._load_and_validate_train_state(out_g2 / "state_ep002.pt", expected_signature=bad_sig)

    def test_r6_02_hold24_series_leak_rejected(self):
        import csv

        src = REPO / self.s.DEFAULT_DEV56_MANIFEST_REL
        with open(src, encoding="utf-8-sig") as fh:
            rd = csv.DictReader(fh)
            fields, rows = rd.fieldnames, list(rd)
        hold = [r for r in rows if str(r.get("dev_split", "")).strip().lower() == "hold24"]
        self.assertEqual(len(hold), 24)
        with tempfile.TemporaryDirectory() as td:
            for leak in ("AKUDAMA_DRIVE", "DEMON_SLAYER"):
                mod = [dict(r) for r in rows]
                for r in mod:
                    if r["clip_id"] == hold[0]["clip_id"]:
                        r["Series_Group_ID"] = leak
                p = Path(td) / f"dev56_{leak}.csv"
                with open(p, "w", encoding="utf-8", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=fields)
                    w.writeheader()
                    w.writerows(mod)
                with self.assertRaises(ValueError, msg=leak):
                    self.s.build_and_audit_wf30_splits(data_root=REPO, check_frame_hashes=False, dev56_manifest_path=p)

    def test_r6_03_prebuilt_flags_strict_is_true(self):
        def audit(**over):
            ster = {"frame_hash_audit": {"checked": True, "frame_dhash_audit_sha256": "ab" * 32},
                    "val_manifest_checked": True, "test_manifest_checked": True,
                    "locked_splits_metadata_audit": {"metadata_checked": True}}
            for k, v in over.items():
                if k == "checked":
                    ster["frame_hash_audit"]["checked"] = v
                elif k == "metadata_checked":
                    ster["locked_splits_metadata_audit"]["metadata_checked"] = v
                else:
                    ster[k] = v
            return {"schema_version": self.s.WF30_SPLIT_SCHEMA_VERSION, "sterility": ster,
                    "locked_splits_metadata_audit": ster["locked_splits_metadata_audit"], "output_csv_sha256": {}}

        with tempfile.TemporaryDirectory() as td:
            for flag in ("checked", "val_manifest_checked", "test_manifest_checked", "metadata_checked"):
                for bad in ("false", "true", 1, None):
                    (Path(td) / "wf30_split_audit.json").write_text(json.dumps(audit(**{flag: bad})), encoding="utf-8")
                    with self.assertRaises(ValueError, msg=f"{flag}={bad!r}"):
                        self.s.load_and_verify_prebuilt_wf30_splits(td)
            # kontrol: semua flag True melewati gerbang flag dan baru gagal di tahap CSV (bukan karena flag)
            (Path(td) / "wf30_split_audit.json").write_text(json.dumps(audit()), encoding="utf-8")
            with self.assertRaises(Exception) as cm:
                self.s.load_and_verify_prebuilt_wf30_splits(td)
            self.assertNotRegex(str(cm.exception), r"checked")



class TestQARev7(unittest.TestCase):
    """Uji Rev 7: flag teacher (eksklusi clean, tau), penyebut pre-eksklusi, fail-closed, signature/resume, log."""

    @classmethod
    def setUpClass(cls):
        from scripts import train_ifnet_anime_v3
        from scripts.anime_v3 import losses_v3

        cls.t, cls.L = train_ifnet_anime_v3, losses_v3

    def _batch(self, seed=0, b=2, h=16, w=16):
        import torch

        g = torch.Generator().manual_seed(seed)
        r = lambda *s: torch.rand(*s, generator=g)
        return {
            "gt": r(b, 3, h, w), "base_s10": r(b, 3, h, w),
            "clean_mask": (r(b, 1, h, w) > 0.5).float(),
            "teacher_flow_t0": r(b, 2, h, w) * 4 - 2, "teacher_flow_t1": r(b, 2, h, w) * 4 - 2,
            "valid_ba": (r(b, 1, h, w) > 0.3).float(), "valid_bc": (r(b, 1, h, w) > 0.3).float(),
        }

    def _aux(self, batch, seed=1):
        import torch

        b, _, h, w = batch["gt"].shape
        g = torch.Generator().manual_seed(seed)
        flow = (torch.rand(b, 4, h, w, generator=g) * 4 - 2).requires_grad_(True)
        pred = (batch["gt"] * 0.9).clone().requires_grad_(True)
        return {"pred": pred, "flow_list": [flow]}, flow

    def _loss(self, aux, batch, **kw):
        return self.L.compute_anime_v3_losses(aux, batch, dists_fn=None, w_dists=0.0, w_vis_bce=0.0, **kw)

    def _epe(self, flow, tf):
        return ((flow - tf) ** 2).sum(dim=1, keepdim=True).add(1e-6).sqrt()

    def test_r7_01_default_bitwise_rev6_and_explicit_defaults(self):
        bt = self._batch()
        aux, flow = self._aux(bt)
        d = self._loss(aux, bt)
        e = self._loss(aux, bt, teacher_exclude_clean=False, teacher_grad_tau=0.0)
        for k in ("total_loss", "loss_teacher_flow", "loss_flow_ba", "loss_flow_bc", "loss_clean_anchor"):
            self.assertTrue(bool((d[k] == e[k]).all()), k)
        # formula Rev 6 independen: sum(epe*v)/sum(v)
        ref = (self._epe(flow[:, 0:2], bt["teacher_flow_t0"]) * bt["valid_ba"]).sum() / bt["valid_ba"].sum()
        self.assertAlmostEqual(float(d["loss_flow_ba"]), float(ref), places=6)
        self.assertEqual((d["teacher_kept_ratio_ba"], d["teacher_kept_ratio_bc"]), (1.0, 1.0))

    def test_r7_02_exclude_clean_old_denominator_and_zero_grad(self):
        import torch

        bt = self._batch(seed=3)
        for denoms in (None, self.L.compute_effective_batch_valid_denoms(bt)):
            aux, flow = self._aux(bt)
            out = self._loss(aux, bt, teacher_exclude_clean=True, effective_denoms=denoms, w_clean_anchor=0.0)
            keep = bt["valid_ba"] * (bt["clean_mask"] <= 0.5).float()
            ref = (self._epe(flow[:, 0:2], bt["teacher_flow_t0"]) * keep).sum() / bt["valid_ba"].sum()
            self.assertAlmostEqual(float(out["loss_flow_ba"]), float(ref), places=6)
            self.assertAlmostEqual(out["teacher_kept_ratio_ba"], float(keep.sum() / bt["valid_ba"].sum()), places=9)
            self.assertLess(out["teacher_kept_ratio_ba"], 1.0)
            out["loss_teacher_flow"].backward()
            cm = bt["clean_mask"][:, 0] > 0.5
            self.assertEqual(float(flow.grad.permute(0, 2, 3, 1)[cm].abs().max()), 0.0)
            self.assertGreater(float(flow.grad.abs().sum()), 0.0)

    def test_r7_03_microbatch_parity_with_exclusion_and_tau(self):
        import torch

        bt = self._batch(seed=5, b=4)
        den = self.L.compute_effective_batch_valid_denoms(bt)
        kw = dict(teacher_exclude_clean=True, teacher_grad_tau=0.05, effective_denoms=den, w_clean_anchor=0.0)
        aux, flow = self._aux(bt)
        full = self._loss(aux, bt, **kw)["loss_teacher_flow"]
        parts = 0.0
        for sl in (slice(0, 2), slice(2, 4)):
            sub = {k: v[sl] for k, v in bt.items()}
            parts = parts + self._loss({"pred": aux["pred"][sl], "flow_list": [flow[sl]]}, sub, microbatch_weight=0.5, **kw)["loss_teacher_flow"]
        self.assertTrue(torch.allclose(full, parts, atol=1e-6), (float(full), float(parts)))

    def test_r7_04_degenerate_masks_finite(self):
        import torch

        bt = self._batch(seed=7)
        cases = [dict(clean_mask=torch.ones_like(bt["clean_mask"])), dict(valid_ba=torch.zeros_like(bt["valid_ba"]), valid_bc=torch.zeros_like(bt["valid_bc"]))]
        for over in cases:
            for tau in (0.0, 1e-4, 10.0):
                b2 = dict(bt, **over)
                aux, flow = self._aux(b2)
                out = self._loss(aux, b2, teacher_exclude_clean=True, teacher_grad_tau=tau,
                                 effective_denoms=self.L.compute_effective_batch_valid_denoms(b2))
                self.assertTrue(bool(torch.isfinite(out["total_loss"])), (over.keys(), tau))
                out["total_loss"].backward()
                self.assertTrue(bool(torch.isfinite(flow.grad).all()))
                self.assertEqual(float(out["loss_teacher_flow"]), 0.0)
        # tau besar tanpa eksklusi -> 0 supervisi, rasio 0
        aux, _ = self._aux(bt)
        out = self._loss(aux, bt, teacher_grad_tau=10.0)
        self.assertEqual(out["teacher_kept_ratio_ba"], 0.0)

    def test_r7_05_fail_closed_validation(self):
        r = self.t.resolve_effective_loss_config
        d = r("C")
        base = self.t.resolve_arm_config("C")
        self.assertEqual(d["w_teacher_flow"], base["w_teacher_flow"])
        self.assertEqual((d["w_clean_anchor"], d["teacher_exclude_clean"], d["teacher_grad_tau"]), (0.5, False, 0.0))
        self.assertEqual(r("A", w_teacher_flow=0.0)["w_teacher_flow"], 0.0)
        bad = [dict(arm="A", w_teacher_flow=0.01), dict(arm="C", w_teacher_flow=-0.1), dict(arm="C", w_teacher_flow=float("nan")),
               dict(arm="C", w_teacher_flow=True), dict(arm="C", teacher_grad_tau=float("inf")), dict(arm="C", teacher_grad_tau=-1e-3),
               dict(arm="C", w_clean_anchor=-1.0), dict(arm="C", w_clean_anchor=False)]
        for kw in bad:
            arm = kw.pop("arm")
            with self.assertRaises(ValueError, msg=str(kw)):
                r(arm, **kw)
        bt = self._batch()
        for tau in (True, -1.0, float("nan")):
            aux, _ = self._aux(bt)
            with self.assertRaises(ValueError, msg=repr(tau)):
                self._loss(aux, bt, teacher_grad_tau=tau)

    def test_r7_06_cli_defaults_equal_rev6(self):
        p = self.t.build_arg_parser()
        a = p.parse_args(["--mode", "g1_overfit", "--arm", "C", "--out-dir", "x"])
        self.assertEqual((a.teacher_exclude_clean, a.w_teacher_flow, a.teacher_grad_tau, a.w_clean_anchor), (False, None, 0.0, 0.5))
        a = p.parse_args(["--mode", "g1_overfit", "--arm", "C", "--out-dir", "x", "--teacher-exclude-clean", "--w-teacher-flow", "0.02", "--w-clean-anchor", "1.0"])
        self.assertEqual((a.teacher_exclude_clean, a.w_teacher_flow, a.w_clean_anchor), (True, 0.02, 1.0))

    def _run(self, root, out, **kw):
        base = dict(arm="C", data_root=root, out_dir=out, device="cpu", dry_run_mock=True, crop_size=64,
                    effective_batch=4, microbatch=2, save_every_steps=1, enforce_exact_counts=False, g1_steps=4,
                    g1_eval_fn=lambda _p: {"inside_crop_rec_all": 0.15, "inside_crop_dclean": 0.0001, "full_frame_diag": {}})
        base.update(kw)
        return self.t.run_anime_v3_pipeline(mode="g1_overfit", **base)

    def test_r7_07_flags_reach_signature_state_and_resume_rejects_drift(self):
        import torch
        from test_train_ifnet_anime_v3 import _mk_synthetic_repo

        flags = dict(teacher_exclude_clean=True, w_teacher_flow=0.02, w_clean_anchor=1.0, teacher_grad_tau=0.0)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _mk_synthetic_repo(root, n_train=4)
            out = root / "g1"
            res = self._run(root, out, **flags)
            st = torch.load(str(out / "last_state.pt"), map_location="cpu", weights_only=True)
            sig = st["signature"]
            for k, v in flags.items():
                self.assertEqual(sig[k], v, k)
            hist = st["loss_component_history"]
            self.assertEqual(len(hist), 4)
            for k in ("loss_charb", "loss_clean_anchor", "loss_teacher_flow", "teacher_kept_ratio_ba", "teacher_kept_ratio_bc"):
                self.assertIn(k, hist[0])
            self.assertTrue(all(row["teacher_kept_ratio_ba"] <= 1.0 for row in hist))
            ema = next(out.glob("ema_g1_overfit_*.pt"))
            meta = torch.load(str(ema), map_location="cpu", weights_only=True)["metadata"]
            self.assertEqual(meta["signature"]["w_clean_anchor"], 1.0)
            blob = json.dumps(res, default=str)
            for k in ("teacher_exclude_clean", "w_clean_anchor", "grad_norms_step0", "loss_component_summary"):
                self.assertIn(k, blob, k)
            # resume ke folder sama dengan flag berbeda wajib ditolak (tidak boleh mencampur resep)
            for drift in (dict(w_clean_anchor=1.5), dict(teacher_exclude_clean=False), dict(w_teacher_flow=0.01), dict(teacher_grad_tau=0.02)):
                key = next(iter(drift))
                with self.assertRaisesRegex(ValueError, rf"signature mismatch pada '{key}'", msg=str(drift)):
                    self._run(root, out, **dict(flags, **drift))

    def test_r7_08_raw_eval_use_ema_false_and_no_resume_cleanup(self):
        from test_train_ifnet_anime_v3 import _mk_synthetic_repo

        calls = []

        def ev(p):
            calls.append(str(p))
            return {"inside_crop_rec_all": 0.15, "inside_crop_dclean": 0.0001, "full_frame_diag": {}}

        src = inspect.getsource(self.t)
        self.assertIn("raw_g1_eval_fn", src)
        self.assertRegex(src, r"use_ema\s*=\s*False")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _mk_synthetic_repo(root, n_train=4)
            out = root / "g1"
            out.mkdir()
            for n in ("state_ep001.pt", "ema_ep001.pt"):
                (out / n).write_bytes(b"stale")
            self._run(root, out, resume=False, g1_eval_fn=ev)
            self.assertEqual(sorted(x.name for x in out.glob("*_ep*.pt")), [])

    def test_r7_09_static_g0_restore_alpha_and_direct_exec(self):
        import subprocess

        src = inspect.getsource(self.t.run_g0_probe)
        i_try, i_fin = src.index("try:"), src.index("finally:")
        self.assertLess(src.index("allow_tf32 = False"), i_fin)
        self.assertGreater(src.index("allow_tf32 = prev_cudnn_tf32"), i_fin)
        self.assertGreater(src.index("deterministic = prev_cudnn_det"), i_fin)
        self.assertLess(i_try, i_fin)
        import torch

        class _M:
            alpha = torch.tensor(9.0)

        self.assertAlmostEqual(self.t._ema_alpha_value({"alpha_raw": torch.tensor(0.0634)}, _M()), 0.634, places=5)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
        r = subprocess.run([sys.executable, "-B", str(REPO / "scripts/anime_v3/splits_and_teacher.py"), "--help"],
                           cwd=str(REPO / "scripts"), env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
