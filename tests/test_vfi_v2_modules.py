"""
Suite CPU untuk scripts/vfi_v2 (Stage 05–07 v2). Read-only terhadap repo: tulis sementara
hanya di tempfile.TemporaryDirectory. Tidak memakai GPU.

Catatan: model/IFNet_HDv3 memakai model/warplayer dengan device global. Modul ini TIDAK
mengubah environment proses (discover mengimpor semua berkas tes bersama). Bila CUDA
terlihat, tes RIFE CPU dijalankan di subprocess terpisah dengan CUDA_VISIBLE_DEVICES=-1.
"""

import inspect
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from scripts.vfi_v2 import blind_ab_packager as bp  # noqa: E402
from scripts.vfi_v2 import character_bg_roi as cbr  # noqa: E402
from scripts.vfi_v2 import losses_and_ema as le  # noqa: E402
from scripts.vfi_v2 import metrics_and_stats_1080p as ms  # noqa: E402
from scripts.vfi_v2 import raft_splat_unet as rs  # noqa: E402

GPU_VISIBLE = torch.cuda.is_available()
FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")


class _CountingRaft(nn.Module):
    """Stub RAFT: flow konstan (1.5, -0.5) piksel; mencatat pemanggilan dan ukuran masukan."""

    def __init__(self):
        super().__init__()
        self.calls = 0
        self.shapes = []

    def forward(self, x0, x1, num_flow_updates=20):
        self.calls += 1
        self.shapes.append(tuple(x0.shape[-2:]))
        b, _, h, w = x0.shape
        f = torch.zeros(b, 2, h, w)
        f[:, 0] = 1.5
        f[:, 1] = -0.5
        return [f]


class _DummyDists(nn.Module):
    def forward(self, pred, target, require_grad=False, batch_average=True):
        return (pred - target).abs().mean()


class SplatAndRaftTests(unittest.TestCase):
    def test_forward_signature_is_blind(self):
        params = list(inspect.signature(rs.RaftSplatSynthesisNet.forward).parameters)
        self.assertEqual(params, ["self", "img_a", "img_c", "t", "precomputed_flow"])
        for p in params:
            self.assertNotIn("gt", p.lower())
            self.assertNotIn("target", p.lower())

    def test_zero_flow_equal_weight_splat_is_mean(self):
        torch.manual_seed(0)
        a = torch.rand(1, 3, 16, 16)
        c = torch.rand(1, 3, 16, 16)
        zf = torch.zeros(1, 2, 16, 16)
        zz = torch.zeros(1, 1, 16, 16)
        out, den = rs.softmax_splat_bidir(a, c, zf, zf, zz, zz, 0.5)
        self.assertTrue(torch.allclose(out, 0.5 * (a + c), atol=1e-5))
        self.assertTrue(torch.allclose(den, torch.ones_like(den), atol=1e-5))

    def test_per_sample_t_matches_scalar_runs(self):
        torch.manual_seed(1)
        raft = _CountingRaft()
        net = rs.RaftSplatSynthesisNet(raft, splat_mode="flow", base=8).eval()
        a = torch.rand(2, 3, 32, 48)
        c = torch.rand(2, 3, 32, 48)
        with torch.no_grad():
            batched = net(a, c, t=torch.tensor([0.3, 0.7]))
            s0 = net(a[:1], c[:1], t=0.3)
            s1 = net(a[1:], c[1:], t=0.7)
        self.assertTrue(torch.allclose(batched[:1], s0, atol=1e-5))
        self.assertTrue(torch.allclose(batched[1:], s1, atol=1e-5))

    def test_t_out_of_range_rejected(self):
        net = rs.RaftSplatSynthesisNet(_CountingRaft(), base=8)
        a = torch.rand(1, 3, 16, 16)
        for bad in (0.0, 1.0, 1.5):
            with self.assertRaises(ValueError):
                net(a, a, t=bad)

    def test_precomputed_flow_bypasses_raft(self):
        raft = _CountingRaft()
        net = rs.RaftSplatSynthesisNet(raft, base=8).eval()
        a = torch.rand(1, 3, 32, 48)
        c = torch.rand(1, 3, 32, 48)
        f = torch.zeros(1, 2, 32, 48)
        with torch.no_grad():
            out = net(a, c, t=0.5, precomputed_flow=(f, f))
        self.assertEqual(raft.calls, 0)
        self.assertEqual(tuple(out.shape), (1, 3, 32, 48))
        with self.assertRaises(ValueError):
            net(a, c, t=0.5, precomputed_flow=(torch.zeros(1, 2, 16, 16), f))

    def test_square_input_keeps_square_flow_resolution(self):
        raft = _CountingRaft()
        net = rs.RaftSplatSynthesisNet(raft, base=8).eval()
        a = torch.rand(1, 3, 512, 512) * 0 + 0.5
        with torch.no_grad():
            net(a, a, t=0.5)
        self.assertEqual(raft.shapes[0], (512, 512))

    def test_non_square_input_uses_default_flow_hw(self):
        raft = _CountingRaft()
        net = rs.RaftSplatSynthesisNet(raft, base=8).eval()
        a = torch.rand(1, 3, 64, 96)
        with torch.no_grad():
            net(a, a, t=0.5)
        self.assertEqual(raft.shapes[0], rs.FLOW_HW)

    def test_raft_is_frozen(self):
        raft = _CountingRaft()
        net = rs.RaftSplatSynthesisNet(raft, base=8)
        self.assertTrue(all(not p.requires_grad for p in net.raft.parameters()))
        net.train()
        self.assertFalse(net.raft.training)

    def test_feature_encoder_gradient_after_one_update(self):
        """Dua langkah sintetis: langkah 1 menggerakkan out.weight; langkah 2 harus memberi gradien ke FeatureEncoder."""
        torch.manual_seed(2)
        net = rs.RaftSplatSynthesisNet(_CountingRaft(), splat_mode="feature_rgb", flow_hw=(32, 48), base=8)
        opt = torch.optim.SGD([p for p in net.parameters() if p.requires_grad], lr=1.0)
        a = torch.rand(1, 3, 64, 96)
        c = torch.rand(1, 3, 64, 96)

        net(a, c, 0.5).mean().backward()
        self.assertIsNotNone(net.synth.out.weight.grad)
        self.assertGreater(float(net.synth.out.weight.grad.abs().sum()), 0.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        self.assertGreater(float(net.synth.out.weight.abs().sum()), 0.0)

        net(a, c, 0.5).mean().backward()
        grads = [p.grad for p in net.feat_enc.parameters()]
        self.assertTrue(all(g is not None for g in grads))
        self.assertTrue(any(float(g.abs().sum()) > 0.0 for g in grads))

    @unittest.skipIf(GPU_VISIBLE, "warplayer memakai device global; bandingkan di proses CPU")
    def test_local_warp_matches_warplayer(self):
        from model.warplayer import warp as ref_warp

        torch.manual_seed(4)
        x = torch.rand(2, 3, 24, 40)
        flow = torch.randn(2, 2, 24, 40) * 3.0
        self.assertTrue(torch.allclose(rs._warp(x, flow), ref_warp(x, flow), atol=1e-5))

    def test_flow_mode_has_no_feature_encoder(self):
        net = rs.RaftSplatSynthesisNet(_CountingRaft(), splat_mode="flow", base=8)
        self.assertIsNone(net.feat_enc)
        with self.assertRaises(ValueError):
            rs.RaftSplatSynthesisNet(_CountingRaft(), splat_mode="bogus")


@unittest.skipIf(GPU_VISIBLE, "CUDA terlihat di proses: IFNet memakai warplayer dengan device global; jalankan dengan CUDA_VISIBLE_DEVICES=-1")
class RifeRefineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from model.IFNet_HDv3 import IFNet
        from scripts.vfi_v2 import rife_refine_models as rr

        cls.rr = rr
        cls.IFNet = IFNet

    def test_step0_identical_to_base_both_scales(self):
        torch.manual_seed(0)
        for scale in ("0.5", "1.0"):
            m = self.rr.RifeFrozenWithRefineNet(self.IFNet(), scale=scale).eval()
            a = torch.rand(1, 3, 96, 120)
            c = torch.rand(1, 3, 96, 120)
            with torch.no_grad():
                out = m(a, c, timestep=0.5)
                base = m.base_only(a, c, timestep=0.5)
            self.assertTrue(torch.equal(out, base), scale)
            self.assertEqual(tuple(out.shape), (1, 3, 96, 120))
            self.assertTrue(self.rr.unet_zero_init_ok(m))

    def test_flownet_receives_no_gradient(self):
        m = self.rr.RifeFrozenWithRefineNet(self.IFNet(), scale="0.5").train()
        a = torch.rand(1, 3, 64, 64)
        out = m(a, a, timestep=torch.tensor([0.2]))
        out.mean().backward()
        tele = self.rr.check_flownet_frozen(m)
        self.assertTrue(tele["ifnet_all_grads_none"])
        self.assertEqual(tele["flownet_trainable_params"], 0)
        self.assertTrue(tele["flownet_mode_eval"])

    def test_bad_scale_rejected(self):
        with self.assertRaises(ValueError):
            self.rr.RifeFrozenWithRefineNet(self.IFNet(), scale="2.0")


@unittest.skipUnless(GPU_VISIBLE, "CUDA tidak terlihat: RifeRefineTests berjalan langsung di proses ini")
class RifeCpuSubprocessTests(unittest.TestCase):
    def test_rife_refine_tests_pass_in_cpu_subprocess(self):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "unittest", "test_vfi_v2_modules.RifeRefineTests", "-v"],
            cwd=str(Path(__file__).resolve().parent), env=env, capture_output=True, text=True,
        )
        out = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, out[-3000:])
        self.assertNotIn("skipped", out.split("Ran ")[-1])


class LossAndEmaTests(unittest.TestCase):
    def test_vfi_loss_finite_and_backward(self):
        loss_fn = le.VFILoss(_DummyDists(), lambda_dists=0.1)
        p = torch.rand(1, 3, 64, 64, requires_grad=True)
        t = torch.rand(1, 3, 64, 64)
        total, parts = loss_fn(p, t)
        total.backward()
        self.assertTrue(math.isfinite(float(total)))
        self.assertIsNotNone(p.grad)
        self.assertEqual(set(parts), {"charb", "lap", "dists", "total"})

    def test_lambda_dists_required(self):
        with self.assertRaises(ValueError):
            le.VFILoss(_DummyDists(), lambda_dists=None)

    def test_spatial_weight_none_and_uniform_match_unweighted(self):
        torch.manual_seed(0)
        loss_fn = le.VFILoss(_DummyDists(), lambda_dists=0.1, lap_weight=0.25)
        p, t = torch.rand(2, 3, 32, 48), torch.rand(2, 3, 32, 48)
        base, parts0 = loss_fn(p, t)
        none, _ = loss_fn(p, t, spatial_weight=None)
        self.assertEqual(float(base), float(none))
        # bobot konstan (berbeda per sampel, dua bentuk) = tanpa bobot setelah normalisasi
        for w in (torch.tensor([3.0, 0.5]).view(2, 1, 1, 1).expand(2, 1, 32, 48),
                  torch.full((2, 32, 48), 7.0)):
            tot, parts = loss_fn(p, t, spatial_weight=w)
            self.assertAlmostEqual(float(tot), float(base), places=5)
            self.assertAlmostEqual(parts["charb"], parts0["charb"], places=5)
            self.assertAlmostEqual(parts["lap"], parts0["lap"], places=5)

    def test_spatial_weight_focuses_error_region(self):
        loss_fn = le.VFILoss(_DummyDists(), lambda_dists=0.0, lap_weight=0.25)
        t = torch.zeros(1, 3, 32, 32)
        p = t.clone()
        p[..., :, :16] = 0.5  # galat hanya di kiri
        w_left = torch.zeros(1, 1, 32, 32)
        w_left[..., :, :16] = 1.0
        w_right = 1.0 - w_left
        _, pl = loss_fn(p, t, spatial_weight=1.0 + 2.0 * w_left)
        _, pu = loss_fn(p, t)
        _, pr = loss_fn(p, t, spatial_weight=1.0 + 2.0 * w_right)
        self.assertGreater(pl["charb"], pu["charb"])
        self.assertLess(pr["charb"], pu["charb"])
        self.assertGreater(pl["lap"], pr["lap"])

    def test_spatial_weight_backward_and_validation(self):
        loss_fn = le.VFILoss(_DummyDists(), lambda_dists=0.1)
        p = torch.rand(2, 3, 16, 16, requires_grad=True)
        t = torch.rand(2, 3, 16, 16)
        w = torch.rand(2, 1, 16, 16)
        total, _ = loss_fn(p, t, spatial_weight=w)
        total.backward()
        self.assertTrue(bool(torch.isfinite(p.grad).all()))
        bad = {
            "negatif": -torch.ones(2, 1, 16, 16),
            "nan": torch.full((2, 1, 16, 16), float("nan")),
            "batch": torch.ones(1, 1, 16, 16),
            "hw": torch.ones(2, 1, 8, 16),
            "kanal": torch.ones(2, 3, 16, 16),
        }
        for name, w_bad in bad.items():
            with self.subTest(name), self.assertRaises(ValueError):
                loss_fn(p.detach(), t, spatial_weight=w_bad)
        n = le.prepare_spatial_weight(torch.rand(2, 16, 16) + 0.1, p)
        self.assertEqual(tuple(n.shape), (2, 1, 16, 16))
        self.assertTrue(torch.allclose(n.mean(dim=(-2, -1)), torch.ones(2, 1), atol=1e-5))

    def test_laplacian_bands_shape(self):
        bands = le.laplacian_bands(torch.rand(1, 3, 64, 64), 3)
        self.assertEqual(len(bands), 4)
        self.assertEqual(bands[1].shape[-1], 32)
        self.assertEqual(bands[3].shape[-1], 8)

    def test_adamw_no_decay_on_1d_params(self):
        toy = nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4))
        opt = le.build_adamw_no_decay_1d(toy, lr=1e-3, weight_decay=1e-2)
        wd = {id(p): g["weight_decay"] for g in opt.param_groups for p in g["params"]}
        self.assertEqual(wd[id(toy[0].bias)], 0.0)
        self.assertEqual(wd[id(toy[1].weight)], 0.0)
        self.assertEqual(wd[id(toy[0].weight)], 1e-2)

    def test_ema_decay_zero_copies_model(self):
        src = nn.Linear(4, 4)
        ema = le.ModelEMA(src, decay=0.0, tau=0)
        with torch.no_grad():
            src.weight.add_(1.0)
        ema.update(src)
        self.assertTrue(torch.allclose(ema.ema.weight, src.weight))


class MetricsStatsTests(unittest.TestCase):
    def test_bijection(self):
        man = pd.DataFrame({"triplet_id": ["T1", "T2"], "clip_id": ["C1", "C1"]})
        self.assertEqual(ms.verify_manifest_bijection(man, ["T2", "T1"]), ["T1", "T2"])
        for bad in (["T1"], ["T1", "T2", "T3"], ["T1", "T1"]):
            with self.assertRaises(ValueError):
                ms.verify_manifest_bijection(man, bad)

    def test_quantize_and_psnr(self):
        x = torch.rand(1, 3, 16, 16)
        q = ms.quantize_u8_01(x) * 255.0
        self.assertTrue(torch.allclose(q, q.round(), atol=1e-4))
        self.assertEqual(ms.psnr_01(x, x), 100.0)

    def test_holm_known_values(self):
        adj = ms.holm_bonferroni([0.01, 0.04, 0.03])
        self.assertTrue(np.allclose(adj, [0.03, 0.06, 0.06]))

    def test_bootstrap_constant(self):
        ci = ms.bootstrap_ci_mean([1.0] * 10, B=200)
        self.assertEqual((ci["ci_lo"], ci["ci_hi"]), (1.0, 1.0))

    def test_rank_biserial_orientation(self):
        d = np.array([1.0, 2.0, 3.0])
        self.assertEqual(ms.rank_biserial(d, lower_is_better=False), 1.0)
        self.assertEqual(ms.rank_biserial(d, lower_is_better=True), -1.0)

    def test_wilcoxon_detects_consistent_gain(self):
        res = ms.paired_wilcoxon(np.arange(1, 11, dtype=float), np.zeros(10), lower_is_better=False)
        self.assertGreater(res["r_rb"], 0.9)
        self.assertLess(res["p"], 0.05)

    def test_aggregate_mixed_clip_raises_and_split_keeps_labels(self):
        df = pd.DataFrame({
            "clip_id": ["C1", "C1", "C2"],
            "motion_category": ["HM", "LM", "HM"],
            "psnr": [30.0, 31.0, 25.0],
        })
        with self.assertRaises(ValueError):
            ms.aggregate_clip_units(df, ["psnr"])
        split = ms.aggregate_clip_units(df, ["psnr"], group_cols=("clip_id", "motion_category"))
        self.assertEqual(len(split), 3)
        self.assertEqual(sorted(split["motion_category"]), ["HM", "HM", "LM"])

    def test_aggregate_single_category_clip(self):
        df = pd.DataFrame({"clip_id": ["C1", "C1", "C2", "C2"],
                           "motion_category": ["HM", "HM", "LM", "LM"],
                           "psnr": [30.0, 32.0, 20.0, 22.0]})
        agg = ms.aggregate_clip_units(df, ["psnr"])
        self.assertEqual(set(agg["clip_id"]), {"C1", "C2"})
        self.assertAlmostEqual(float(agg.loc[agg.clip_id == "C1", "psnr"].iloc[0]), 31.0)
        self.assertEqual(agg.loc[agg.clip_id == "C2", "motion_category"].iloc[0], "LM")

    def _long(self, rows):
        return pd.DataFrame(rows, columns=["clip_id", "motion_category", "method", "psnr", "score"])

    def test_rq2_k2_mannwhitney_and_paired_within_clip(self):
        rows = []
        for cid in ("C1", "C2", "C3", "C4"):
            for strat, base_a in (("HM", 3.0), ("LM", 1.0)):
                rows.append((cid, strat, "A", base_a + 0.1 * int(cid[1]), float(int(cid[1]))))
                rows.append((cid, strat, "B", 1.0 + 0.0, float(int(cid[1]))))
        res = ms.rq2_interaction(self._long(rows), "A", "B", "psnr", lower_is_better=False)
        self.assertEqual(res["K"], 2)
        self.assertEqual(res["test"], "mannwhitney_u")
        self.assertEqual(res["paired_within_clip"]["n"], 4)

    def test_rq2_k3_kruskal_and_spearman(self):
        rows = []
        for i, cid in enumerate(["C1", "C2", "C3", "C4", "C5", "C6"]):
            for strat in ("strict_clean", "hard_nonlinear", "extreme_motion"):
                k = {"strict_clean": 0.0, "hard_nonlinear": 1.0, "extreme_motion": 2.0}[strat]
                rows.append((cid, strat, "A", 2.0 + k + 0.01 * i, float(i)))
                rows.append((cid, strat, "B", 2.0, float(i)))
        res = ms.rq2_interaction(self._long(rows), "A", "B", "psnr", stratum_col="motion_category",
                                 score_col="score", lower_is_better=False)
        self.assertEqual(res["K"], 3)
        self.assertEqual(res["test"], "kruskal_wallis")
        self.assertIn("spearman_score_vs_contrast", res)
        self.assertIn("rho", res["spearman_score_vs_contrast"])

    def test_c3_locked_rules_exact(self):
        rules = {r["key"]: (r["op"], r["threshold"]) for r in ms.LOCKED_C3_GATE_RULES}
        self.assertEqual(rules["delta_hm_lpips_mean"], ("<=", -0.010))
        self.assertEqual(rules["delta_hm_lpips_ci95_hi_vs_min_pre"], ("<", 0.0))
        self.assertEqual(rules["delta_hm_lpips_ci95_hi_vs_nohead"], ("<", 0.0))
        self.assertEqual(rules["delta_lm_lpips_mean"], ("<=", 0.003))
        self.assertEqual(rules["delta_lm_psnr_mean"], (">=", -0.15))

    def test_c3_locked_gate_pass_and_fail(self):
        ok = {"delta_hm_lpips_mean": -0.02, "delta_hm_lpips_ci95_hi_vs_min_pre": -0.001,
              "delta_hm_lpips_ci95_hi_vs_nohead": -0.002, "delta_lm_lpips_mean": 0.0, "delta_lm_psnr_mean": -0.05}
        self.assertTrue(ms.evaluate_locked_c3_gate(ok)["pass"])
        bad = dict(ok, delta_lm_psnr_mean=-0.20)
        self.assertFalse(ms.evaluate_locked_c3_gate(bad)["pass"])
        missing = {k: v for k, v in ok.items() if k != "delta_lm_psnr_mean"}
        self.assertFalse(ms.evaluate_locked_c3_gate(missing)["pass"])

    def test_c3_rejects_empty_rules(self):
        with self.assertRaises(ValueError):
            ms.gate_c3({"x": 1.0}, [])

    def test_temporal_tof_identical_is_zero(self):
        seq = [torch.rand(1, 3, 16, 16) for _ in range(3)]

        def flow_fn(x0, x1):
            return torch.ones(1, 2, x0.shape[-2], x0.shape[-1])

        self.assertEqual(ms.compute_temporal_tof(seq, seq, flow_fn), 0.0)


class EvaluatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ev = ms.Evaluator1080p(device="cpu")

    def test_identical_frames(self):
        x = torch.rand(1, 3, 96, 96)
        m = self.ev.score_frame(x, x)
        self.assertGreater(m["psnr"], 90.0)
        self.assertAlmostEqual(m["ssim"], 1.0, places=5)
        self.assertLess(m["dists"], 1e-5)
        self.assertLess(abs(m["lpips720"]), 1e-5)
        self.assertEqual(m["edge"], 0.0)

    def test_differing_frames_finite(self):
        torch.manual_seed(3)
        p = torch.rand(1, 3, 96, 96)
        g = (p + 0.05 * torch.randn_like(p)).clamp(0, 1)
        m = self.ev.score_frame(p, g)
        self.assertTrue(all(math.isfinite(v) for v in m.values()))
        self.assertLess(m["psnr"], 100.0)


@unittest.skipIf(FFMPEG is None or FFPROBE is None, "ffmpeg/ffprobe tidak ditemukan di PATH")
class BlindPackagerTests(unittest.TestCase):
    def _frames(self, t, h=48, w=64, seed=0):
        rng = np.random.default_rng(seed)
        return rng.integers(0, 255, size=(t, h, w, 3), dtype=np.uint8)

    def _on2_source(self, n_unique, seed=0):
        """Sumber 24 fps on-2s: setiap drawing unik diulang dua kali."""
        return np.repeat(self._frames(n_unique, seed=seed), 2, axis=0)

    def _fill_sheet(self, rater, out, ratings):
        lines = (rater / "rating_sheet.csv").read_text(encoding="utf-8").splitlines()
        rows = [lines[0]] + [ln.rsplit(",", 2)[0] + f",{r}," for ln, r in zip(lines[1:], ratings)]
        out.write_text("\n".join(rows) + "\n", encoding="utf-8")
        return out

    def test_select_best_pretrained_baseline(self):
        self.assertEqual(bp.select_best_pretrained_baseline({"pre_s10": 0.21, "pre_s05": 0.19}), "pre_s05")
        self.assertEqual(bp.select_best_pretrained_baseline({"pre_s10": 0.19, "pre_s05": 0.19}), "pre_s10")
        with self.assertRaises(ValueError):
            bp.select_best_pretrained_baseline({"pre_s10": 0.2})

    def test_held_slot_plan_on2_and_on3(self):
        src = self._on2_source(3, seed=1)  # 6 frame: unik 0,2,4; held 1,3,5
        uniq = bp.unique_frame_indices(src)
        self.assertEqual(uniq.tolist(), [0, 2, 4])
        plan = bp.held_slot_plan(len(src), uniq)
        self.assertEqual([p["slot"] for p in plan], [1, 3])  # slot 5 tak punya frame unik berikutnya
        self.assertTrue(all(abs(p["t"] - 0.5) < 1e-12 for p in plan))
        on3 = bp.held_slot_plan(7, [0, 3, 6])
        self.assertEqual([(p["slot"], round(p["t"], 6)) for p in on3],
                         [(1, 0.333333), (2, 0.666667), (4, 0.333333), (5, 0.666667)])
        with self.assertRaises(ValueError):
            bp.held_slot_plan(5, [0, 0, 3])

    def test_fill_held_slots_and_make_fills(self):
        src = self._on2_source(3, seed=2)
        plan = bp.held_slot_plan(len(src), bp.unique_frame_indices(src))
        fills = bp.make_held_fills(src, plan, lambda a, c, t: ((a.astype(np.uint16) + c) // 2).astype(np.uint8))
        out = bp.fill_held_slots(src, plan, fills)
        self.assertTrue(np.array_equal(out[[0, 2, 4, 5]], src[[0, 2, 4, 5]]))
        self.assertTrue(np.array_equal(out[1], fills[0]))
        self.assertFalse(np.array_equal(out[1], src[1]))
        with self.assertRaises(ValueError):
            bp.fill_held_slots(src, plan, fills[:1])

    def test_key_inside_rater_dir_rejected(self):
        with tempfile.TemporaryDirectory(prefix="vfi_ab_t_") as td:
            rater = Path(td) / "rater"
            with self.assertRaises(ValueError):
                bp.build_blind_ab_package([], rater_dir=rater, key_path=rater / "key.json", seed=1)

    def test_legacy_model_held_units_rejected(self):
        with tempfile.TemporaryDirectory(prefix="vfi_ab_t_") as td:
            td = Path(td)
            units = [{"unit_id": "X", "model": self._frames(4), "held": self._frames(4, seed=1)}]
            with self.assertRaises((ValueError, KeyError)):
                bp.build_blind_ab_package(units, rater_dir=td / "r", key_path=td / "k" / "key.json", seed=1)

    @unittest.skipUnless(FFMPEG and FFPROBE, "ffmpeg/ffprobe tidak ada")
    def test_native_candidate_vs_baseline_and_unblind_summary(self):
        with tempfile.TemporaryDirectory(prefix="vfi_ab_t_") as td:
            td = Path(td)
            units = [{"unit_id": f"U{i}", "candidate": self._frames(6, seed=10 + i),
                      "baseline": self._frames(6, seed=20 + i)} for i in range(3)]
            res = bp.build_blind_ab_package(units, rater_dir=td / "rater", key_path=td / "sealed" / "key.json",
                                            seed=7, scenario="native_24_to_48", baseline_name="pre_s05")
            self.assertEqual((res["units"], res["fps_out"], res["identical_units"]), (3, 48, 0))
            vids = sorted(p.name for p in (td / "rater" / "videos").glob("*.mp4"))
            self.assertEqual(len(vids), 6)
            self.assertFalse(any(w in v for v in vids for w in ("candidate", "baseline", "held", "model")))
            key = json.loads((td / "sealed" / "key.json").read_text(encoding="utf-8"))
            self.assertEqual(key["baseline_name"], "pre_s05")
            for info in key["units"].values():
                self.assertEqual({info["Option_1"], info["Option_2"]}, {"candidate", "baseline"})
            # Rater selalu memilih opsi candidate pada U0,U1 dan Tie pada U2.
            cand_opt = {uid: ("Option_1" if info["Option_1"] == "candidate" else "Option_2")
                        for uid, info in key["units"].items()}
            filled = self._fill_sheet(td / "rater", td / "filled.csv", [cand_opt["U0"], cand_opt["U1"], "Tie"])
            un = bp.unblind_ratings(filled, td / "sealed" / "key.json")
            self.assertEqual([x["winner"] for x in un["per_unit"]], ["candidate", "candidate", "tie"])
            self.assertEqual((un["wins_candidate"], un["wins_baseline"], un["ties"], un["n_rated"]), (2, 0, 1, 3))
            self.assertTrue(un["net_preference_positive"])
            other = {"Option_1": "Option_2", "Option_2": "Option_1"}
            filled2 = self._fill_sheet(td / "rater", td / "filled2.csv",
                                       [other[cand_opt["U0"]], cand_opt["U1"], ""])
            un2 = bp.unblind_ratings(filled2, td / "sealed" / "key.json")
            self.assertEqual((un2["wins_candidate"], un2["wins_baseline"], un2["ties"]), (1, 1, 0))
            self.assertFalse(un2["net_preference_positive"])

    @unittest.skipUnless(FFMPEG and FFPROBE, "ffmpeg/ffprobe tidak ada")
    def test_held_infill_fills_slots_with_candidate_and_baseline(self):
        with tempfile.TemporaryDirectory(prefix="vfi_ab_t_") as td:
            td = Path(td)
            src = self._on2_source(4, seed=5)  # 8 frame, slot terisi 1,3,5
            plan = bp.held_slot_plan(len(src), bp.unique_frame_indices(src))
            cfill, bfill = self._frames(len(plan), seed=6), self._frames(len(plan), seed=7)
            units = [{"unit_id": "H1", "source": src, "candidate_fill": cfill, "baseline_fill": bfill}]
            res = bp.build_blind_ab_package(units, rater_dir=td / "r", key_path=td / "k" / "key.json", seed=3,
                                            scenario="held_frame_infill", crf=0)
            self.assertEqual(res["fps_out"], 24)
            key = json.loads((td / "k" / "key.json").read_text(encoding="utf-8"))
            info = key["units"]["H1"]
            self.assertEqual((info["filled_slots"], info["unfillable_held_slots"]), ([1, 3, 5], 1))
            opt_b = "Option_1" if info["Option_1"] == "baseline" else "Option_2"
            proc = subprocess.run([FFMPEG, "-v", "error", "-i", str(td / "r" / "videos" / f"H1_{opt_b}.mp4"),
                                   "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True)
            dec = np.frombuffer(proc.stdout, dtype=np.uint8).reshape(src.shape)
            self.assertTrue(np.array_equal(dec, bp.fill_held_slots(src, plan, bfill)))
            self.assertFalse(any(np.array_equal(dec[s], dec[s - 1]) for s in (1, 3, 5)))
            with self.assertRaises(ValueError):
                bp.build_blind_ab_package([{**units[0], "unit_id": "H2", "baseline_fill": bfill[:2]}],
                                          rater_dir=td / "r2", key_path=td / "k2" / "key.json", seed=3,
                                          scenario="held_frame_infill")
            with self.assertRaises(ValueError):
                bp.build_blind_ab_package(units, rater_dir=td / "r3", key_path=td / "k3" / "key.json", seed=3,
                                          scenario="bogus")

    @unittest.skipUnless(FFMPEG and FFPROBE, "ffmpeg/ffprobe tidak ada")
    def test_crf0_candidate_is_lossless_and_tamper_detected(self):
        with tempfile.TemporaryDirectory(prefix="vfi_ab_t_") as td:
            td = Path(td)
            cand = self._frames(4, seed=8)
            units = [{"unit_id": "L1", "candidate": cand, "baseline": self._frames(4, seed=9)}]
            bp.build_blind_ab_package(units, rater_dir=td / "r", key_path=td / "k" / "key.json", seed=1, crf=0)
            kp = td / "k" / "key.json"
            key = json.loads(kp.read_text(encoding="utf-8"))
            opt = "Option_1" if key["units"]["L1"]["Option_1"] == "candidate" else "Option_2"
            proc = subprocess.run([FFMPEG, "-v", "error", "-i", str(td / "r" / "videos" / f"L1_{opt}.mp4"),
                                   "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True)
            self.assertTrue(np.array_equal(np.frombuffer(proc.stdout, dtype=np.uint8).reshape(cand.shape), cand))
            filled = self._fill_sheet(td / "r", td / "f.csv", ["Option_1"])
            kp.write_text(kp.read_text(encoding="utf-8").replace('"candidate"', '"CANDIDATE"', 1), encoding="utf-8")
            with self.assertRaises(ValueError):
                bp.unblind_ratings(filled, kp)


class CharacterBgRoiTests(unittest.TestCase):
    """Sintetis dan offline: tanpa unduhan ONNX, tanpa onnxruntime, tanpa berkas gambar."""

    def _scene(self, h=40, w=56, x0=10, seed=0):
        rng = np.random.default_rng(seed)
        bg = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
        alpha = np.zeros((h, w), np.float32)
        alpha[12:28, x0:x0 + 14] = 1.0
        fg = np.zeros((h, w, 3), np.uint8)
        fg[..., 0], fg[..., 1], fg[..., 2] = 220, 40, 90
        frame = (alpha[..., None] * fg + (1 - alpha[..., None]) * bg).astype(np.uint8)
        return bg, fg, alpha, frame

    def test_onnx_session_options_and_providers(self):
        sel = cbr.AnimeCharacterSegmenter._select_providers
        self.assertEqual(sel(["CUDAExecutionProvider", "CPUExecutionProvider"], True),
                         ["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.assertEqual(sel(["CUDAExecutionProvider", "CPUExecutionProvider"], False), ["CPUExecutionProvider"])
        self.assertEqual(sel(["CPUExecutionProvider"], True), ["CPUExecutionProvider"])
        thr = cbr.AnimeCharacterSegmenter._resolve_intra_op_threads
        self.assertEqual(thr(3), 3)
        self.assertEqual(thr(0), max(1, (os.cpu_count() or 4) // 2))
        seg = cbr.AnimeCharacterSegmenter(prefer_cuda=False, intra_op_threads=2)
        self.assertEqual((seg.prefer_cuda, seg.intra_op_threads, seg._sess), (False, 2, None))

    def test_ensure_cuda_dll_dirs_registers_torch_lib_once(self):
        import types
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(cbr, "_CUDA_DLL_DIRS", []), mock.patch.object(cbr, "_CUDA_DLL_HANDLES", []):
            pkg = Path(tmp) / "torch"
            (pkg / "lib").mkdir(parents=True)
            spec = types.SimpleNamespace(submodule_search_locations=[str(pkg)], origin=str(pkg / "__init__.py"))
            added = []
            env = {"PATH": os.pathsep.join(["C:/x", "C:/y"])}
            kw = dict(find_spec=lambda name: spec if name == "torch" else None,
                      add_dll_directory=lambda d: added.append(d) or ("handle", d), environ=env)
            lib = os.path.abspath(str(pkg / "lib"))
            self.assertEqual(cbr.ensure_cuda_dll_dirs(**kw), [lib])
            self.assertEqual(cbr.ensure_cuda_dll_dirs(**kw), [lib])  # idempoten
            self.assertEqual(added, [lib])
            self.assertEqual(cbr._CUDA_DLL_HANDLES, [("handle", lib)])  # handle ditahan, tidak di-GC
            self.assertEqual(env["PATH"].split(os.pathsep), [lib, "C:/x", "C:/y"])

    def test_ensure_cuda_dll_dirs_without_torch_is_noop(self):
        from unittest import mock
        with mock.patch.object(cbr, "_CUDA_DLL_DIRS", []), mock.patch.object(cbr, "_CUDA_DLL_HANDLES", []):
            env = {"PATH": "C:/x"}
            calls = []
            out = cbr.ensure_cuda_dll_dirs(find_spec=lambda name: None, add_dll_directory=calls.append, environ=env)
            self.assertEqual((out, calls, env), ([], [], {"PATH": "C:/x"}))
            def broken(name):
                raise ImportError("rusak")
            self.assertEqual(cbr.ensure_cuda_dll_dirs(find_spec=broken, environ=env), [])
            self.assertIsNone(cbr.torch_lib_dir(lambda name: None))

    def test_require_cuda_never_falls_back_to_cpu(self):
        import contextlib
        import io
        import types
        from unittest import mock

        def fake_ort(available, active):
            class Sess:
                def __init__(self, path, sess_options=None, providers=None):
                    self.requested = providers

                def get_providers(self):
                    return list(active)
            return types.SimpleNamespace(
                get_available_providers=lambda: list(available), SessionOptions=types.SimpleNamespace,
                GraphOptimizationLevel=types.SimpleNamespace(ORT_ENABLE_ALL=99), InferenceSession=Sess)

        cuda = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        cpu = ["CPUExecutionProvider"]
        cases = ((cpu, cpu, "tidak tersedia"), (cuda, cpu, "jatuh ke CPU"))
        for available, active, msg in cases:
            with self.subTest(available=available, active=active), \
                    mock.patch.object(cbr, "ensure_cuda_dll_dirs") as dll, \
                    mock.patch.dict(sys.modules, {"onnxruntime": fake_ort(available, active)}), \
                    contextlib.redirect_stdout(io.StringIO()):
                seg = cbr.AnimeCharacterSegmenter(onnx_path="x.onnx", prefer_cuda=False, require_cuda=True)
                self.assertTrue(seg.prefer_cuda)
                with self.assertRaisesRegex(RuntimeError, msg):
                    seg._session()
                self.assertIsNone(seg._sess)
                dll.assert_called_once_with()
        out = io.StringIO()
        with mock.patch.object(cbr, "ensure_cuda_dll_dirs") as dll, \
                mock.patch.dict(sys.modules, {"onnxruntime": fake_ort(cuda, cuda)}), contextlib.redirect_stdout(out):
            sess = cbr.AnimeCharacterSegmenter(onnx_path="x.onnx", require_cuda=True)._session()
        self.assertEqual(sess.requested, cuda)
        self.assertIn(f"active_providers={cuda}", out.getvalue())
        with mock.patch.object(cbr, "ensure_cuda_dll_dirs") as dll, \
                mock.patch.dict(sys.modules, {"onnxruntime": fake_ort(cpu, cpu)}), \
                contextlib.redirect_stdout(io.StringIO()):
            sess = cbr.AnimeCharacterSegmenter(onnx_path="x.onnx", prefer_cuda=False)._session()
        dll.assert_not_called()  # CPU murni tidak menyentuh DLL/PATH
        self.assertEqual(sess.requested, cpu)

    def test_import_does_not_load_onnx_or_hub(self):
        src = inspect.getsource(cbr)
        head = src.split("class AnimeCharacterSegmenter")[0]
        self.assertNotIn("import onnxruntime", head)
        self.assertNotIn("hf_hub_download", head)
        seg = cbr.AnimeCharacterSegmenter()
        self.assertIsNone(seg._sess)

    def test_predict_fn_injection_and_validation(self):
        img = np.zeros((20, 30, 3), np.uint8)
        seg = cbr.AnimeCharacterSegmenter(predict_fn=lambda x: np.full(x.shape[:2], 1.7))
        a = seg.predict_alpha(img)
        self.assertEqual((a.shape, a.dtype), ((20, 30), np.float32))
        self.assertEqual(float(a.max()), 1.0)
        with self.assertRaises(ValueError):
            cbr.AnimeCharacterSegmenter(predict_fn=lambda x: np.zeros((5, 5))).predict_alpha(img)
        with self.assertRaises(ValueError):
            seg.predict_alpha(img.astype(np.float32))

    def test_onnx_path_letterbox_contract_with_fake_session(self):
        class FakeSess:
            def run(self, names, feeds):
                self.names, x = names, feeds["img"]
                self.shape, self.dtype, self.vmax = x.shape, x.dtype, float(x.max())
                m = (x[:, :1].sum(axis=1, keepdims=True) > 0).astype(np.float32)  # 1 di area gambar
                return [m]
        img = np.full((300, 600, 3), 255, np.uint8)  # lebar > tinggi -> pad atas/bawah
        seg = cbr.AnimeCharacterSegmenter(onnx_path="tidak_dipakai.onnx")
        seg._sess = FakeSess()
        a = seg.predict_alpha(img)
        self.assertEqual(seg._sess.names, ["mask"])
        self.assertEqual((seg._sess.shape, seg._sess.dtype), ((1, 3, 1024, 1024), np.float32))
        self.assertAlmostEqual(seg._sess.vmax, 1.0, places=6)
        self.assertEqual(a.shape, (300, 600))
        self.assertGreater(float(a.min()), 0.99)  # padding terbuang sebelum resize balik
        _, (top, left, h, w) = cbr.AnimeCharacterSegmenter.letterbox(img)
        self.assertEqual((top, left, h, w), (256, 0, 512, 1024))

    def test_composite_on_canvas(self):
        rgb = np.full((4, 4, 3), 200, np.uint8)
        a = np.full((4, 4), 0.5, np.float32)
        self.assertTrue(np.all(cbr.composite_on_canvas(rgb, a, (0, 0, 0)) == 100))
        self.assertTrue(np.all(cbr.composite_on_canvas(rgb, a, (255, 255, 255)) == 228))
        with self.assertRaises(ValueError):
            cbr.composite_on_canvas(rgb, a, (0, 0, 300))

    def test_triangulated_matte_recovers_fg_and_alpha(self):
        rng = np.random.default_rng(3)
        fg = rng.integers(0, 255, size=(16, 16, 3), dtype=np.uint8)
        alpha = np.zeros((16, 16), np.float32)
        alpha[:, 4:12] = 1.0
        alpha[:, 12:] = 0.5
        f_hat, a_hat = cbr.extract_triangulated_matte(cbr.composite_on_canvas(fg, alpha, (0, 0, 0)),
                                                      cbr.composite_on_canvas(fg, alpha, (255, 255, 255)))
        self.assertEqual(a_hat.dtype, np.float32)
        self.assertLess(float(np.abs(a_hat - alpha).max()), 0.01)
        self.assertTrue(np.array_equal(f_hat[:, 4:12], fg[:, 4:12]))
        self.assertLessEqual(int(np.abs(f_hat[:, 12:].astype(int) - fg[:, 12:]).max()), 3)
        self.assertTrue(np.all(f_hat[:, :4] == 0))

    def test_recomposite_modes_and_hole(self):
        bg, fg, alpha_a, frame_a = self._scene(x0=6)
        _, _, alpha_c, frame_c = self._scene(x0=34)
        _, _, alpha_b, gt = self._scene(x0=20)
        naive = cbr.recomposite_two_stage(fg, alpha_b, frame_a, frame_c, alpha_a, alpha_c, mode="naive_hold_bg")
        inp = cbr.recomposite_two_stage(fg, alpha_b, frame_a, frame_c, alpha_a, alpha_c, mode="inpaint_bg")
        self.assertEqual(set(inp), {"composited_u8", "hole_mask_u8", "bg_mid_u8"})
        self.assertTrue(np.array_equal(naive["hole_mask_u8"] > 0, np.maximum(alpha_a, alpha_c) > 0.25))
        self.assertGreater(int((inp["hole_mask_u8"] > 0).sum()), int((naive["hole_mask_u8"] > 0).sum()))  # dilasi 5x5
        self.assertTrue(np.array_equal(naive["bg_mid_u8"], frame_a))  # tahan latar A
        self.assertFalse(np.array_equal(inp["bg_mid_u8"][alpha_a > 0], frame_a[alpha_a > 0]))  # lubang diisi
        outside = inp["hole_mask_u8"] == 0
        self.assertTrue(np.array_equal(inp["bg_mid_u8"][outside], frame_a[outside]))
        for out in (naive, inp):  # area karakter B = foreground persis
            self.assertTrue(np.array_equal(out["composited_u8"][alpha_b == 1], fg[alpha_b == 1]))
        # bg_interp_fn dipakai bila ada; bentuk salah ditolak
        oracle = cbr.recomposite_two_stage(fg, alpha_b, frame_a, frame_c, alpha_a, alpha_c,
                                           bg_interp_fn=lambda a, c: bg, mode="naive_hold_bg")
        self.assertTrue(np.array_equal(oracle["composited_u8"], gt))
        with self.assertRaises(ValueError):
            cbr.recomposite_two_stage(fg, alpha_b, frame_a, frame_c, alpha_a, alpha_c, mode="bogus")
        with self.assertRaises(ValueError):
            cbr.recomposite_two_stage(fg, alpha_b, frame_a, frame_c, alpha_a, alpha_c,
                                      bg_interp_fn=lambda a, c: bg[:10])

    def test_whole_and_roi_metrics(self):
        _, _, alpha_a, frame_a = self._scene(x0=6)
        _, _, alpha_c, frame_c = self._scene(x0=34)
        _, _, alpha_b, gt = self._scene(x0=20)
        keys = ["whole_psnr", "whole_mae", "char_roi_psnr", "char_roi_mae", "char_roi_frac",
                "motion_roi_psnr", "motion_roi_mae", "motion_roi_frac",
                "bg_roi_psnr", "bg_roi_mae", "bg_roi_frac"]
        perfect = cbr.compute_whole_and_roi_metrics(gt, gt, frame_a, frame_c, char_alpha_gt=alpha_b)
        self.assertEqual(list(perfect), keys)
        self.assertAlmostEqual(perfect["bg_roi_frac"], float((alpha_b < 0.1).mean()))
        self.assertTrue(math.isinf(perfect["bg_roi_psnr"]))
        self.assertTrue(math.isinf(perfect["whole_psnr"]) and perfect["whole_mae"] == 0.0)
        self.assertAlmostEqual(perfect["char_roi_frac"], float((alpha_b > 0.5).mean()))
        pred = gt.copy()
        pred[alpha_b > 0.5] = 0  # rusak hanya di karakter
        m = cbr.compute_whole_and_roi_metrics(pred, gt, frame_a, frame_c, char_alpha_gt=alpha_b)
        self.assertLess(m["char_roi_psnr"], m["whole_psnr"])
        self.assertGreater(m["char_roi_mae"], m["whole_mae"])
        self.assertGreater(m["motion_roi_frac"], m["char_roi_frac"])  # bekas karakter A/C juga berubah
        self.assertTrue(math.isinf(m["bg_roi_psnr"]) and m["bg_roi_mae"] == 0.0)  # latar tidak dirusak
        pred_bg = gt.copy()
        pred_bg[alpha_b < 0.1] = 0  # rusak hanya di latar
        mb = cbr.compute_whole_and_roi_metrics(pred_bg, gt, frame_a, frame_c, char_alpha_gt=alpha_b)
        self.assertTrue(math.isinf(mb["char_roi_psnr"]))
        self.assertGreater(mb["bg_roi_mae"], mb["whole_mae"])
        soft = np.full_like(alpha_b, 0.3)  # semi-transparan: bukan char, bukan bg
        ms_ = cbr.compute_whole_and_roi_metrics(gt, gt, frame_a, frame_c, char_alpha_gt=soft)
        self.assertEqual((ms_["char_roi_frac"], ms_["bg_roi_frac"]), (0.0, 0.0))
        self.assertTrue(math.isnan(ms_["bg_roi_psnr"]))  # < min_roi_px
        no_char = cbr.compute_whole_and_roi_metrics(pred, gt, frame_a, frame_c)
        self.assertTrue(all(math.isnan(no_char[k]) for k in ("char_roi_psnr", "char_roi_mae", "char_roi_frac",
                                                             "bg_roi_psnr", "bg_roi_mae", "bg_roi_frac")))
        static = cbr.compute_whole_and_roi_metrics(gt, gt, gt, gt)
        self.assertEqual(static["motion_roi_frac"], 0.0)
        self.assertTrue(math.isnan(static["motion_roi_psnr"]))  # < min_roi_px

    def test_mask_temporal_flicker(self):
        a = np.zeros((10, 10), np.float32)
        a[2:6, 2:6] = 1.0
        stable = cbr.compute_mask_temporal_flicker([a, a, a])
        self.assertEqual(stable, {"adj_iou_median": 1.0, "adj_iou_min": 1.0,
                                  "area_jump_p95_pct": 0.0, "boundary_xor_mean": 0.0,
                                  "empty_mask_frames": 0})
        b = np.zeros_like(a)
        b[2:6, 2:4] = 1.0  # separuh area
        f = cbr.compute_mask_temporal_flicker([a, b])
        self.assertAlmostEqual(f["adj_iou_min"], 0.5)
        self.assertAlmostEqual(f["area_jump_p95_pct"], 8.0)  # 8 piksel dari 100 = % luas layar
        self.assertAlmostEqual(f["boundary_xor_mean"], 8 / 100)
        empty = np.zeros_like(a)
        both_empty = cbr.compute_mask_temporal_flicker([empty, empty])
        self.assertEqual((both_empty["adj_iou_min"], both_empty["empty_mask_frames"]), (1.0, 2))
        full = np.ones_like(a)
        drop = cbr.compute_mask_temporal_flicker([empty, full, empty])  # dropout 0 -> penuh -> 0
        self.assertEqual(drop["empty_mask_frames"], 2)
        self.assertLessEqual(drop["area_jump_p95_pct"], 100.0)  # tak lagi meledak saat area 0
        self.assertAlmostEqual(drop["area_jump_p95_pct"], 100.0)
        with self.assertRaises(ValueError):
            cbr.compute_mask_temporal_flicker([a])
        with self.assertRaises(ValueError):
            cbr.compute_mask_temporal_flicker([a, a[:5]])


if __name__ == "__main__":
    unittest.main()
