"""Independent QA for WF #37 A+B+C integration (Claude1: #522/#526; Veren: #531 Rev 3).

CPU-only synthetic tests. No GPU, no real video/checkpoint inference, no access to
hold24 / Val v3 / Test / dev_unseen / fresh-JJK. Uses only unittest assertion methods.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

FROZEN_PREFIXES = {
    "model/IFNet_HDv3.py": "655b4c772b03",
    "model/warplayer.py": "27a7155b686c",
    "scripts/anime_v3/clean_mask_v2.py": "7047a13a6e92",
}
# SHA-256 audited for QA #522 (Claude1, A), #526 (Claude1, C Rev 2) and #531 (Veren, B #528 + C #529 Rev 3);
# any change after QA invalidates this report.
WF37_PACKAGE_PREFIXES = {
    "scripts/anime_v3/wf37_flow.py": "a9bbe8c7e570",
    "tests/test_wf37_flow.py": "0a2389573cc9",
    "scripts/anime_v3/wf37_rife.py": "4a842924ea11",
    "tests/test_wf37_rife.py": "a0d4805d9839",
    "scripts/anime_v3/wf37_metrics.py": "a90564ec4fab",
    "scripts/eval_wf37_raft_rife_jjk.py": "bda5992c8428",
    "tests/test_wf37_eval.py": "9950bd971a1f",
}


def _sha12(rel: str) -> str:
    return hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest()[:12]


def _flat_rgb(h: int, w: int, v: float = 0.8) -> np.ndarray:
    return np.full((h, w, 3), v, dtype=np.float32)


def _col_selector(h: int, w: int, x0: int, x1: int) -> np.ndarray:
    s = np.zeros((h, w), dtype=bool)
    s[:, x0:x1] = True
    return s


def _good_guard(denom: int = 100) -> Dict[str, Any]:
    return {"clean_denom": denom, "measured": True, "passed": True, "regression": False,
            "d_clean": 0.0, "delta_line_f1": 0.0, "line_f1_na": False, "delta_double_edge_count": 0}


def _clip_report(cid: str, guards: Dict[str, Any], inj: bool = True, net: float = 0.1,
                 p99: float = 0.0) -> Dict[str, Any]:
    return {"clip_id": cid, "evaluable_gt_count": 2, "nonzero_damaged_strict_inj": inj,
            "guards": guards, "damaged_strict": {"denom": 50, "cov": 0.5, "net_rec20": net},
            "leakage": {"p99_gt16": p99}}


def _all_good() -> Dict[str, Any]:
    return {g: _good_guard() for g in ("total_clean", "ring_0_8", "ring_8_32")}


class TestQAWF37(unittest.TestCase):
    # ------------------------------------------------------------------ hashes
    def test_01_frozen_and_package_hashes(self) -> None:
        for rel, pref in {**FROZEN_PREFIXES, **WF37_PACKAGE_PREFIXES}.items():
            self.assertEqual(_sha12(rel), pref, f"hash berubah: {rel}")

    # ---------------------------------------------- ring geometry (8/32 exact)
    def test_02_ring_boundaries_exact_and_disjoint(self) -> None:
        from scripts.anime_v3.wf37_metrics import compute_selector_distance_bands_np

        sel = _col_selector(5, 80, 10, 11)
        b = compute_selector_distance_bands_np(sel)
        r = 2
        self.assertFalse(b["ring_0_8"][r, 10])  # selector itself is not a ring
        self.assertTrue(b["ring_0_8"][r, 18])   # d == 8 -> 0-8
        self.assertTrue(b["ring_8_32"][r, 19])  # d == 9 -> 8-32
        self.assertTrue(b["ring_8_32"][r, 42])  # d == 32 -> 8-32
        self.assertTrue(b["ring_gt32"][r, 43])  # d == 33 -> >32
        stack = b["ring_0_8"].astype(int) + b["ring_8_32"] + b["ring_gt32"] + sel
        self.assertTrue(np.all(stack == 1), "cincin + selektor harus partisi tepat")
        empty = compute_selector_distance_bands_np(np.zeros((5, 80), dtype=bool))
        self.assertTrue(empty["selector_empty"])
        self.assertEqual(int(empty["ring_0_8"].sum()), 0)
        self.assertEqual(int(empty["ring_8_32"].sum()), 0)

    # ------------------------- dClean regression hidden in total -> ring STOP
    def test_03_local_dclean_regression_hidden_in_total_triggers_stop(self) -> None:
        from scripts.anime_v3.wf37_metrics import (
            aggregate_clip_gt_metrics, compute_selector_distance_bands_np,
            evaluate_region_clean_guard, evaluate_wf37_screening)

        h, w = 64, 96
        img = _flat_rgb(h, w)
        sel = _col_selector(h, w, 40, 48)
        bands = compute_selector_distance_bands_np(sel)
        clean = np.ones((h, w), dtype=bool)
        l0_lp = np.zeros((h, w), dtype=np.float32)
        p_lp = np.zeros((h, w), dtype=np.float32)
        p_lp[bands["ring_0_8"]] = 0.004  # > +0.001 inside the ring only

        def g(name: str, region: np.ndarray, req: bool) -> Dict[str, Any]:
            return evaluate_region_clean_guard(img, img, img, l0_lp, p_lp, region, clean,
                                               region_name=name, require_measure=req)

        trip = {
            "damaged_strict": {"denom": 10, "inj_count": 5, "n_rec20": 3, "n_wrs20": 0, "rel_drop_sum": 1.0},
            "guards": {"total_clean": g("total_clean", np.ones((h, w), bool), True),
                       "ring_0_8": g("ring_0_8", bands["ring_0_8"], True),
                       "ring_8_32": g("ring_8_32", bands["ring_8_32"], True),
                       "ring_gt32": g("ring_gt32", bands["ring_gt32"], False)},
        }
        self.assertTrue(trip["guards"]["total_clean"]["passed"], "prasyarat: total harus lolos")
        self.assertLessEqual(trip["guards"]["total_clean"]["d_clean"], 0.001)
        self.assertFalse(trip["guards"]["ring_0_8"]["passed"])
        agg = aggregate_clip_gt_metrics([trip])
        self.assertTrue(agg["guards"]["total_clean"]["passed"])
        self.assertFalse(agg["guards"]["ring_0_8"]["passed"])
        rep = {"clip_id": "CLIP_2646", **agg, "leakage": {"p99_gt16": 0.0}}
        dec = evaluate_wf37_screening(
            [rep, _clip_report("CLIP_2834", _all_good()), _clip_report("CLIP_2901", _all_good())],
            parity_ok=True)
        self.assertEqual(dec["decision"], "STOP")
        self.assertIn("CLIP_2646:ring_0_8_regression", dec["reasons"])

    # ----------- double-edge moved into ring_8_32 while total count unchanged
    def test_04_double_edge_increase_in_ring_while_total_flat_triggers_stop(self) -> None:
        from scripts.anime_v3.wf37_metrics import (
            compute_selector_distance_bands_np, evaluate_region_clean_guard)

        h, w = 64, 128
        gt = _flat_rgb(h, w)
        l0 = gt.copy(); l0[:, 90:92, :] = 0.1    # ghost line in >32 ring
        pr = gt.copy(); pr[:, 30:32, :] = 0.1    # same ghost line moved into 8-32 ring
        sel = _col_selector(h, w, 8, 12)
        bands = compute_selector_distance_bands_np(sel)
        self.assertTrue(bands["ring_8_32"][0, 30] and bands["ring_gt32"][0, 90])
        clean = np.ones((h, w), dtype=bool)
        z = np.zeros((h, w), dtype=np.float32)
        tot = evaluate_region_clean_guard(l0, pr, gt, z, z, np.ones((h, w), bool), clean, region_name="total_clean")
        r832 = evaluate_region_clean_guard(l0, pr, gt, z, z, bands["ring_8_32"], clean, region_name="ring_8_32")
        self.assertEqual(tot["delta_double_edge_count"], 0, "prasyarat: total tepi ganda sama")
        self.assertTrue(tot["passed"])
        self.assertGreater(r832["delta_double_edge_count"], 0)
        self.assertFalse(r832["passed"])
        # GT flat -> no GT line pixels: LineF1 NA only, other guards still measured
        self.assertTrue(r832["line_f1_na"])
        self.assertTrue(r832["measured"])

    # ----------------------------------------------------- NA / decision rules
    def test_05_na_is_never_pass_and_regression_dominates(self) -> None:
        from scripts.anime_v3.wf37_metrics import (
            aggregate_clip_gt_metrics, evaluate_region_clean_guard, evaluate_wf37_screening)

        img = _flat_rgb(16, 16)
        z = np.zeros((16, 16), np.float32)
        empty = evaluate_region_clean_guard(img, img, img, z, z, np.zeros((16, 16), bool),
                                            np.ones((16, 16), bool), region_name="ring_0_8")
        self.assertIsNone(empty["passed"])
        self.assertIsNone(empty["d_clean"])
        self.assertFalse(empty["measured"])

        na_guards = _all_good(); na_guards["ring_8_32"] = {"clean_denom": 0, "measured": False, "passed": None}
        good2 = _clip_report("CLIP_2834", _all_good())
        good3 = _clip_report("CLIP_2901", _all_good())
        d_na = evaluate_wf37_screening([_clip_report("CLIP_2646", na_guards), good2, good3], parity_ok=True)
        self.assertEqual(d_na["decision"], "INCONCLUSIVE")
        bad = _all_good(); bad["ring_0_8"] = {**_good_guard(), "passed": False, "regression": True}
        d_mix = evaluate_wf37_screening(
            [_clip_report("CLIP_2646", na_guards), _clip_report("CLIP_2834", bad), good3], parity_ok=True)
        self.assertEqual(d_mix["decision"], "STOP", "regresi terukur tetap STOP walau ada NA")
        # LineF1 NA but dClean violated -> still regression
        lf_na_bad = {**_good_guard(), "line_f1_na": True, "delta_line_f1": None, "passed": False, "regression": True}
        g = _all_good(); g["ring_8_32"] = lf_na_bad
        self.assertEqual(evaluate_wf37_screening(
            [_clip_report("CLIP_2646", g), good2, good3], parity_ok=True)["decision"], "STOP")
        # empty aggregate -> required guards NA (None), not pass
        agg0 = aggregate_clip_gt_metrics([])
        for gname in ("total_clean", "ring_0_8", "ring_8_32"):
            self.assertIsNone(agg0["guards"][gname]["passed"])
        # damaged_strict net_rec20 < 0 with adequate coverage -> STOP
        self.assertEqual(evaluate_wf37_screening(
            [_clip_report("CLIP_2646", _all_good(), net=-0.01), good2, good3], parity_ok=True)["decision"], "STOP")
        # parity failure always TECHNICAL_INVALID
        self.assertEqual(evaluate_wf37_screening([good2], parity_ok=False)["decision"], "TECHNICAL_INVALID")

    # ------------------------------- p99 diagnostic: warns, never decides alone
    def test_06_raw_p99_warning_is_diagnostic_only(self) -> None:
        from scripts.anime_v3.wf37_metrics import (
            compute_clip_leakage_p99, compute_selector_distance_bands_np, evaluate_wf37_screening)

        h, w = 32, 128
        bands = compute_selector_distance_bands_np(_col_selector(h, w, 0, 4))
        diff = np.zeros((h, w), np.float32); diff[:, 100:] = 0.02  # > 1/255 far outside (>64 px)
        lk = compute_clip_leakage_p99([{"midpoint_idx": 3, "diff_max_ch_hw": diff, "bands": bands}])
        self.assertTrue(lk["raw_p99_gt16_alert"])
        self.assertIsNotNone(lk["max_diff_gt16_crop"])
        self.assertIsNotNone(lk["p99"]["cum_gt64"])
        d = evaluate_wf37_screening([_clip_report("CLIP_2646", _all_good(), p99=0.02),
                                     _clip_report("CLIP_2834", _all_good()),
                                     _clip_report("CLIP_2901", _all_good())], parity_ok=True)
        self.assertEqual(d["decision"], "AWAITING_WEIWEI_BLIND_REVIEW")
        self.assertEqual(d["raw_p99_alerts"], ["CLIP_2646"])
        lk0 = compute_clip_leakage_p99([])
        self.assertIsNone(lk0["p99_gt16"])
        self.assertFalse(lk0["raw_p99_gt16_alert"])

    # -------------------------------------------- pure pan + heatmap fixed scale
    def test_07_pure_pan_na_and_heatmap_fixed_scale(self) -> None:
        from scripts.anime_v3.wf37_metrics import (
            compute_residual_motion_coverage, render_fixed_scale_diff_heatmap_u8)

        flow = np.zeros((4, 32, 48), np.float32); flow[0] = 20.0; flow[2] = -20.0
        cov = compute_residual_motion_coverage(flow, np.ones((32, 48), bool))
        self.assertTrue(cov["na"]); self.assertIsNone(cov["coverage"]); self.assertEqual(cov["denom"], 0)
        with self.assertRaises(ValueError):
            bad = flow.copy(); bad[0, 0, 0] = np.nan
            compute_residual_motion_coverage(bad, np.ones((32, 48), bool))

        base = _flat_rgb(4, 4, 0.5)
        self.assertEqual(int(render_fixed_scale_diff_heatmap_u8(base, base).max()), 0)
        a = base.copy(); a[0, 0] += 0.1; a[1, 1] += 0.05
        b = base.copy(); b[0, 0] += 0.1; b[1, 1] += 0.25
        ha, hb = render_fixed_scale_diff_heatmap_u8(a, base), render_fixed_scale_diff_heatmap_u8(b, base)
        self.assertTrue(np.array_equal(ha[0, 0], hb[0, 0]), "skala harus tetap, bukan dinormalisasi per gambar")
        c = base.copy(); c[1, 1] += 0.45
        self.assertTrue(np.array_equal(render_fixed_scale_diff_heatmap_u8(c, base)[1, 1], hb[1, 1]))  # saturasi

    # ------------------------------------------------ clamp feather band 12-16
    def test_08_clamp_feather_band_and_outer_identity(self) -> None:
        import torch
        from scripts.anime_v3.wf37_rife import apply_l3_diagnostic_clamp

        h, w = 4, 64
        sel = torch.zeros(1, 1, h, w, dtype=torch.bool); sel[..., 5] = True
        l3 = torch.ones(1, 3, h, w); l0 = torch.zeros(1, 3, h, w)
        out = apply_l3_diagnostic_clamp(l3, l0, sel)
        row = out["rgb_clamp"][0, 0, 1]
        self.assertEqual(float(row[5]), 1.0)          # selector -> L3
        self.assertEqual(float(row[5 + 12]), 1.0)     # d=12 -> still L3
        self.assertAlmostEqual(float(row[5 + 14]), 0.5, places=6)  # mid feather
        self.assertTrue(torch.equal(row[5 + 16:], torch.zeros_like(row[5 + 16:])))  # d>=16 exact L0
        band = row[5 + 12:5 + 17]
        self.assertTrue(bool((band[1:] <= band[:-1]).all()), "feather harus monoton")

    # ------------------- translation sign + selector only where diff >= 6 px
    def test_09_translation_sign_and_selector_threshold(self) -> None:
        import torch
        from scripts.anime_v3.wf37_flow import prepare_wf37_raft_init

        h, w, sx = 64, 128, 16
        rng = np.random.default_rng(7)
        a = rng.random((h, w, 3), dtype=np.float32)
        c = np.roll(a, sx, axis=1)
        t0 = torch.from_numpy(a).permute(2, 0, 1)[None]
        t1 = torch.from_numpy(c).permute(2, 0, 1)[None]
        f01 = torch.zeros(1, 2, h, w); f01[:, 0] = float(sx)
        f10 = torch.zeros(1, 2, h, w); f10[:, 0] = -float(sx)
        ph, pw = 128, 128
        zero_b0 = torch.zeros(1, 4, ph, pw); mask_b0 = torch.zeros(1, 1, ph, pw)
        res = prepare_wf37_raft_init(t0, t1, zero_b0, mask_b0, f_01_native=f01, f_10_native=f10)
        sel = res["selector_native"][0, 0]
        fl = res["flow_l3_padded"][0, :, :h, :w]
        self.assertGreater(float(sel.float().mean()), 0.3)
        self.assertTrue(bool((res["selector_padded"][0, 0, h:, :] == 0).all()), "selektor harus nol di padding")
        self.assertTrue(torch.allclose(fl[0][sel], torch.full_like(fl[0][sel], -sx / 2), atol=1e-3))
        self.assertTrue(torch.allclose(fl[2][sel], torch.full_like(fl[2][sel], sx / 2), atol=1e-3))
        # block0 already within 6 px of truth -> selector must be empty, L3 init == block0
        near_b0 = torch.zeros(1, 4, ph, pw); near_b0[:, 0] = -sx / 2 + 2.0; near_b0[:, 2] = sx / 2 - 2.0
        res2 = prepare_wf37_raft_init(t0, t1, near_b0, mask_b0, f_01_native=f01, f_10_native=f10)
        self.assertEqual(int(res2["selector_native"].sum()), 0)
        self.assertTrue(torch.equal(res2["flow_l3_padded"], near_b0))
        self.assertTrue(torch.equal(res2["mask_l3_padded"], mask_b0))
        with self.assertRaises(ValueError):
            bad = f01.clone(); bad[0, 0, 0, 0] = float("inf")
            prepare_wf37_raft_init(t0, t1, zero_b0, mask_b0, f_01_native=bad, f_10_native=f10)

    # ---- production path: real IFNet, empty selector -> L3 == L0 == backbone
    def test_10_production_path_empty_selector_parity_real_ifnet(self) -> None:
        import torch
        from model.IFNet_HDv3 import IFNet
        from scripts.anime_v3.wf37_flow import WF37FlowConfig
        from scripts.anime_v3.wf37_rife import pad_rife_pair, run_wf37_pair, verify_zero_selector_parity

        torch.manual_seed(522)
        bb = IFNet().float().eval()
        h, w = 70, 110
        i0 = torch.rand(1, 3, h, w); i1 = torch.roll(i0, 5, dims=3)
        par = verify_zero_selector_parity(bb, i0, i1, raise_on_fail=False)
        self.assertTrue(par["passed"]); self.assertLessEqual(par["max_abs"], 1e-6)
        f01 = torch.full((1, 2, h, w), 40.0); f10 = -f01
        cfg = WF37FlowConfig(diff_thresh_px=1e6)  # forces empty selector through the REAL selector path
        with torch.no_grad():
            out = run_wf37_pair(bb, i0, i1, f_01_native=f01, f_10_native=f10, flow_config=cfg)
            pad = pad_rife_pair(i0, i1)
            _, _, merged = bb(torch.cat((pad["img0_pad"], pad["img1_pad"]), 1), timestep=0.5,
                              scale_list=[16, 8, 4, 2, 1])
        self.assertEqual(int(out["raft_init"]["selector_native"].sum()), 0)
        l0 = out["arms"]["L0"]["merged_raw"]; l3 = out["arms"]["L3"]["merged_raw"]
        self.assertTrue(torch.equal(l0, l3), "selektor kosong: L3 harus bit-identik L0")
        ref = merged[4][:, :, :h, :w]
        self.assertLessEqual(float((ref - l0).abs().max()), 1e-6)
        # active selector must actually change L3 (guards against silent no-op injection)
        out_on = run_wf37_pair(bb, i0, i1, f_01_native=f01, f_10_native=f10)
        self.assertGreater(int(out_on["raft_init"]["selector_native"].sum()), 0)
        self.assertFalse(torch.equal(out_on["arms"]["L3"]["merged_raw"], out_on["arms"]["L0"]["merged_raw"]))
        with self.assertRaises(ValueError):
            run_wf37_pair(bb, i0, i1, f_01_native=f01, f_10_native=f10, arms=("L0", "L3_post_block1"))

    # ------------------- E2E mock: blind isolation, key consistency, cut, allowlist
    def test_11_e2e_blind_isolation_key_consistency_and_cut(self) -> None:
        import torch
        import scripts.anime_v3.wf37_rife as rife_mod
        import scripts.eval_wf37_raft_rife_jjk as ev

        def decode(cid: str, **_k: Any) -> Dict[str, Any]:
            d = ev._build_synthetic_mock_clip(cid)
            return d

        rec_out: List[Dict[str, Any]] = []
        real_pair = rife_mod.run_wf37_pair

        def spy_pair(*a: Any, **k: Any) -> Dict[str, Any]:
            o = real_pair(*a, **k)
            if "L2" in o["arms"]:  # skip pre-render production-parity call (arms L0/L3 only)
                rec_out.append(o)
            return o

        captured: Dict[str, Any] = {}
        real_render = ev._render_blind_ab_assets

        def spy_render(**k: Any) -> Dict[str, Any]:
            captured[k["clip_id"]] = k
            return real_render(**k)

        lp = lambda p, g: (np.mean(np.abs(p - g), axis=2)).astype(np.float32)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "wf37"
            with mock.patch.object(rife_mod, "run_wf37_pair", side_effect=spy_pair), \
                 mock.patch.object(ev, "_render_blind_ab_assets", side_effect=spy_render):
                summ = ev.run_wf37_eval_and_render(clips=["CLIP_2646"], out_dir=out, dry_run_mock=True,
                                                   decode_clip_fn=decode, lpips_spatial_fn=lp, seed=3)
            key = json.loads((out / "keys" / "blind_ab_key.json").read_text(encoding="utf-8"))["clips"]["CLIP_2646"]
            # 1) mapping never leaks outside keys/
            for p in out.rglob("*"):
                if p.is_file() and "keys" not in p.parts and p.suffix in (".json", ".md", ".txt"):
                    txt = p.read_text(encoding="utf-8")
                    self.assertNotIn('"Side A": "L', txt, f"bocor kunci di {p}")
                    self.assertNotIn('"Side B": "L', txt, f"bocor kunci di {p}")
            for p in (out / "blind_ab").glob("*"):
                for tag in ("L0", "L3", "raft", "rife"):
                    self.assertNotIn(tag, p.name, f"nama berkas A/B membocorkan lengan: {p.name}")
            self.assertFalse(any((out / "blind_ab").glob("*heatmap*")), "heatmap tidak boleh di folder A/B")
            # 2) side content matches the key
            cap = captured["CLIP_2646"]
            cuts = ev._detect_hard_cuts_for_frames([ev._f32_to_u8(f) for f in decode("CLIP_2646")["frames_f32"]])[0]
            non_cut = [k for k, c in enumerate(cuts) if not c]
            self.assertEqual(sorted(cap["side_a_mid_map"].keys()), non_cut)
            l3_side = "side_a_mid_map" if key["Side A"] == "L3" else "side_b_mid_map"
            l0_side = "side_b_mid_map" if l3_side == "side_a_mid_map" else "side_a_mid_map"
            for j, k in enumerate(non_cut):
                o = rec_out[j]
                l3u8 = ev._f32_to_u8(ev._tensor_to_hw3_f32(o["arms"]["L3"]["rgb"]))
                l0u8 = ev._f32_to_u8(ev._tensor_to_hw3_f32(o["arms"]["L0"]["rgb"]))
                self.assertTrue(np.array_equal(cap[l3_side][k], l3u8))
                self.assertTrue(np.array_equal(cap[l0_side][k], l0u8))
            # 3) hard cut: no inference, identical duplicate on both sides
            self.assertTrue(any(cuts), "prasyarat: klip mock memuat cut")
            sa, sb = cap["side_a_frames_u8"], cap["side_b_frames_u8"]
            self.assertEqual(len(sa), len(sb))
            n_gt_calls = len(rec_out) - len(non_cut)
            self.assertGreaterEqual(n_gt_calls, 0)
            for k, is_cut in enumerate(cuts):
                if is_cut:
                    self.assertTrue(np.array_equal(sa[2 * k + 1], sb[2 * k + 1]))
            self.assertEqual(summ["parity_status"], "VALID")
            self.assertIn(summ["status"], ("STOP", "INCONCLUSIVE", "AWAITING_WEIWEI_BLIND_REVIEW"))

    def test_12_allowlist_rejects_before_decode_and_parity_fail_writes_no_key(self) -> None:
        import scripts.eval_wf37_raft_rife_jjk as ev

        calls: List[str] = []
        with tempfile.TemporaryDirectory() as td:
            for bad in ("CLIP_0810", "FRESH_JJK_01", "dev_unseen_001", "hold24_00"):
                with self.assertRaises(ValueError):
                    ev.run_wf37_eval_and_render(clips=[bad], out_dir=Path(td) / "x", dry_run_mock=True,
                                                decode_clip_fn=lambda c, **k: calls.append(c))
            self.assertEqual(calls, [])
            with self.assertRaises(ValueError):
                ev.run_wf37_eval_and_render(clips=["CLIP_2646"], out_dir=REPO_ROOT / "09_WORK_WF30" / "qa",
                                            dry_run_mock=True)
            out = Path(td) / "pf"
            with mock.patch("scripts.anime_v3.wf37_rife.verify_zero_selector_parity",
                            return_value={"passed": False, "status": "TECHNICAL_INVALID", "max_abs": 2e-6}):
                r = ev.run_wf37_eval_and_render(clips=["CLIP_2646"], out_dir=out, dry_run_mock=True,
                                                decode_clip_fn=ev._build_synthetic_mock_clip,
                                                raise_on_technical_invalid=False)
                self.assertEqual(r["status"], "TECHNICAL_INVALID")
                with self.assertRaises(RuntimeError):
                    ev.run_wf37_eval_and_render(clips=["CLIP_2646"], out_dir=Path(td) / "pf2", dry_run_mock=True,
                                                decode_clip_fn=ev._build_synthetic_mock_clip)
            self.assertFalse((out / "keys").exists())
            self.assertFalse((out / "blind_ab").exists())
            self.assertFalse((out / "diagnostics").exists())

    # ======================= Rev 2 (#525) QA #526 =======================
    def test_13_rev2_json_fb_state_pullback_and_selector_state_exact(self) -> None:
        import scripts.anime_v3.wf37_rife as rife_mod
        import scripts.eval_wf37_raft_rife_jjk as ev

        rec: List[Dict[str, Any]] = []
        real_pair = rife_mod.run_wf37_pair

        def spy(*a: Any, **k: Any) -> Dict[str, Any]:
            o = real_pair(*a, **k)
            if "L2" in o["arms"]:
                rec.append(o)
            return o

        lp = lambda p, g: (np.mean(np.abs(p - g), axis=2)).astype(np.float32)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "r2"
            with mock.patch.object(rife_mod, "run_wf37_pair", side_effect=spy):
                ev.run_wf37_eval_and_render(clips=["CLIP_2646"], out_dir=out, dry_run_mock=True,
                                            decode_clip_fn=ev._build_synthetic_mock_clip, lpips_spatial_fn=lp)
            cj = json.loads((out / "clip_CLIP_2646.json").read_text(encoding="utf-8"))
            fb = cj["fb_raft_summary"]
            for k in ("mean_fb_valid_0_frac", "mean_fb_valid_1_frac", "state_fracs_whole_frame",
                      "state_fracs_selector_active"):
                self.assertIn(k, fb)
            self.assertIsNotNone(fb["mean_fb_valid_0_frac"])
            for arm in ("L2", "L3"):
                self.assertIn(arm, cj["pullback"]); self.assertIn("pullback_proj_denom", cj["pullback"][arm])
                self.assertIn(arm, cj["gt_pullback"])
            # recompute FB per source and state fractions with plain NumPy counting (independent of
            # compute_state_fracs_from_map / aggregate_state_fracs) from recorded midpoint outputs
            cuts = ev._detect_hard_cuts_for_frames(
                [ev._f32_to_u8(f) for f in ev._build_synthetic_mock_clip("CLIP_2646")["frames_f32"]])[0]
            n_mid = sum(1 for c in cuts if not c)
            self.assertGreater(n_mid, 0)
            names = {0: "hole_or_invalid", 1: "both_consistent", 2: "only_a", 3: "only_c"}
            cnt_sel = {n: 0 for n in names.values()}; cnt_all = {n: 0 for n in names.values()}
            den_sel = 0; den_all = 0; fb0: List[float] = []; fb1: List[float] = []
            for o in rec[:n_mid]:
                ri = o["raft_init"]
                st = ri["state_map_native"][0, 0].numpy()
                sel = ri["selector_native"][0, 0].numpy().astype(bool)
                fb0.append(float(ri["fb_valid_0_native"].float().mean().item()))
                fb1.append(float(ri["fb_valid_1_native"].float().mean().item()))
                den_sel += int(sel.sum()); den_all += int(st.size)
                for code, nm in names.items():
                    cnt_sel[nm] += int(np.sum(st[sel] == code)); cnt_all[nm] += int(np.sum(st == code))
            self.assertAlmostEqual(fb["mean_fb_valid_0_frac"], float(np.mean(fb0)), places=9)
            self.assertAlmostEqual(fb["mean_fb_valid_1_frac"], float(np.mean(fb1)), places=9)
            ssa = fb["state_fracs_selector_active"]; swf = fb["state_fracs_whole_frame"]
            self.assertGreater(den_sel, 0, "prasyarat: selektor aktif di mock")
            self.assertEqual(ssa["denom"], den_sel); self.assertEqual(swf["denom"], den_all)
            for nm in names.values():
                self.assertAlmostEqual(ssa[nm], cnt_sel[nm] / den_sel, places=9)
                self.assertAlmostEqual(swf[nm], cnt_all[nm] / den_all, places=9)
            self.assertNotEqual(swf["denom"], den_sel)
            # GT pull-back carries both denominators (NA-safe)
            for arm in ("L2", "L3"):
                self.assertIn("denom", cj["gt_pullback"][arm]); self.assertIn("pullback_proj_denom", cj["gt_pullback"][arm])
            # seed: OS-random by default, stored only in keys/
            key = json.loads((out / "keys" / "blind_ab_key.json").read_text(encoding="utf-8"))
            self.assertEqual(key["seed_source"], "os_urandom")
            seed_txt = str(key["seed"])
            for p in out.rglob("*"):
                if p.is_file() and "keys" not in p.parts and p.suffix in (".json", ".md"):
                    txt = p.read_text(encoding="utf-8")
                    self.assertNotIn('"seed"', txt, f"seed bocor di {p}")
                    self.assertNotIn(seed_txt, txt, f"nilai seed bocor di {p}")

    def test_14_rev2_production_parity_catches_wiring_bug_and_no_partial_artifacts(self) -> None:
        import scripts.anime_v3.wf37_rife as rife_mod
        import scripts.eval_wf37_raft_rife_jjk as ev

        real_prep = rife_mod.prepare_wf37_raft_init
        calls = {"n": 0}

        def buggy_prep(*a: Any, **k: Any) -> Dict[str, Any]:
            o = real_prep(*a, **k)
            calls["n"] += 1
            if calls["n"] == 2:  # second clip's parity check: L3 init drifts although selector is empty
                o = dict(o); o["flow_l3_padded"] = o["flow_l3_padded"] + 0.5
            return o

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "pf"
            with mock.patch.object(rife_mod, "prepare_wf37_raft_init", side_effect=buggy_prep):
                r = ev.run_wf37_eval_and_render(clips=["CLIP_2646", "CLIP_2834"], out_dir=out, dry_run_mock=True,
                                                decode_clip_fn=ev._build_synthetic_mock_clip,
                                                raise_on_technical_invalid=False)
            self.assertEqual(r["status"], "TECHNICAL_INVALID")
            self.assertEqual(r["failed_clip_id"], "CLIP_2834")
            rec1 = r["parity_records"]["CLIP_2646"]; rec2 = r["parity_records"]["CLIP_2834"]
            self.assertTrue(rec1["passed"])
            self.assertTrue(rec2["wrapper_max_abs"] <= 1e-6, "cek lama lolos -> hanya cek produksi yang menangkap")
            self.assertFalse(rec2["prod_path_parity"]["passed"])
            self.assertEqual(rec2["prod_path_parity"]["selector_count"], 0)
            for sub in ("keys", "blind_ab", "diagnostics"):
                self.assertFalse((out / sub).exists(), f"artefak parsial: {sub}")
            self.assertEqual(list(out.glob("clip_*.json")), [])

    # ======================= Rev 3 (#528 B, #529 C) QA #531 (Veren) =======================
    def test_15_rev3_leakage_p99_matches_independent_numpy_oracle(self) -> None:
        """Oracle is plain np.percentile over concatenated band masks; it never calls the accumulator."""
        from scripts.anime_v3.wf37_metrics import (
            WF37_LEAKAGE_P99_ALERT_THRESH, WF37LeakageAccumulator, compute_selector_distance_bands_np)

        keys = ("ring_0_8", "ring_8_32", "ring_gt32", "cum_gt16", "cum_gt32", "cum_gt64")
        h, w = 48, 200
        sels = [_col_selector(h, w, 20, 28), np.zeros((h, w), bool), _col_selector(h, w, 120, 121)]

        def oracle(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
            p99: Dict[str, Any] = {}; den: Dict[str, int] = {}
            for k in keys:
                vals = [r["diff_max_ch_hw"][r["bands"][k]] for r in recs if r["bands"][k].any()]
                den[k] = int(sum(v.size for v in vals))
                p99[k] = float(np.percentile(np.concatenate(vals), 99.0)) if den[k] else None
            best = (-1.0, None, None, None)
            for r in recs:
                m = r["bands"]["cum_gt16"]
                if m.any():
                    d = np.where(m, r["diff_max_ch_hw"], -1.0)
                    i = int(np.argmax(d)); v = float(d.reshape(-1)[i])
                    if v > best[0]:
                        best = (v, r["midpoint_idx"], i // w, i % w)
            return {"p99": p99, "denoms": den, "best": best}

        for scale, expect_alert in ((0.05, True), (0.5 / 255.0, False)):
            rng = np.random.default_rng(531)
            recs = [{"midpoint_idx": i, "diff_max_ch_hw": (rng.random((h, w), dtype=np.float32) * scale),
                     "bands": compute_selector_distance_bands_np(s)} for i, s in enumerate(sels)]
            ref = oracle(recs)
            acc = WF37LeakageAccumulator()
            for r in recs:
                acc.update(r["midpoint_idx"], r["diff_max_ch_hw"], r["bands"])
            got = acc.finalize()
            for k in keys:
                self.assertEqual(got["denoms"][k], ref["denoms"][k], k)
                self.assertAlmostEqual(got["p99"][k], ref["p99"][k], places=7, msg=k)
            crop = got["max_diff_gt16_crop"]
            self.assertEqual((crop["midpoint_idx"], crop["peak_y"], crop["peak_x"]), ref["best"][1:])
            self.assertAlmostEqual(crop["max_abs_diff"], ref["best"][0], places=7)
            self.assertEqual(got["raw_p99_gt16_alert"], expect_alert)
            self.assertEqual(got["raw_p99_gt16_alert"], ref["p99"]["cum_gt16"] > WF37_LEAKAGE_P99_ALERT_THRESH)
        # empty bands -> NA (None), never 0
        acc = WF37LeakageAccumulator()
        acc.update(0, np.zeros((h, w), np.float32), compute_selector_distance_bands_np(np.ones((h, w), bool)))
        e = acc.finalize()
        for k in keys:
            self.assertEqual(e["denoms"][k], 0); self.assertIsNone(e["p99"][k])

    def test_16_rev3_state_and_pullback_weights_are_not_plain_means(self) -> None:
        from scripts.anime_v3.wf37_metrics import (
            aggregate_pullback_records, aggregate_state_fracs, compute_state_fracs_from_map)

        a = compute_state_fracs_from_map(np.array([[1, 2], [3, 0]]))          # denom 4: 0.25 each
        b = compute_state_fracs_from_map(np.full((3, 4), 2))                   # denom 12: only_a = 1.0
        empty = compute_state_fracs_from_map(np.array([[1, 2], [3, 0]]), region_mask_hw=np.zeros((2, 2), bool))
        self.assertEqual(empty["denom"], 0)
        self.assertTrue(all(v is None for k, v in empty.items() if k != "denom"))
        agg = aggregate_state_fracs([a, b, empty])
        self.assertEqual(agg["denom"], 16)
        self.assertAlmostEqual(agg["only_a"], 13 / 16, places=12)             # plain mean would give 0.625
        for nm in ("hole_or_invalid", "both_consistent", "only_c"):
            self.assertAlmostEqual(agg[nm], 1 / 16, places=12)                # plain mean would give 0.125
        self.assertTrue(all(v is None for k, v in aggregate_state_fracs([empty]).items() if k != "denom"))
        pb = aggregate_pullback_records([
            {"denom": 10, "pulled_toward_l0_frac": 0.2, "shift_l2_mean_px": 1.0,
             "pullback_proj_denom": 1, "pullback_proj_mean": 0.0},
            {"denom": 30, "pulled_toward_l0_frac": 0.6, "shift_l2_mean_px": 3.0,
             "pullback_proj_denom": 3, "pullback_proj_mean": 1.0},
            {"denom": 0, "pulled_toward_l0_frac": None, "shift_l2_mean_px": None,
             "pullback_proj_denom": 0, "pullback_proj_mean": None},
        ])
        self.assertEqual(pb["denom"], 40); self.assertEqual(pb["pullback_proj_denom"], 4)
        self.assertAlmostEqual(pb["pulled_toward_l0_frac"], 0.5, places=12)   # plain mean 0.4
        self.assertAlmostEqual(pb["shift_l2_mean_px"], 2.5, places=12)        # plain mean 2.0
        self.assertAlmostEqual(pb["pullback_proj_mean"], 0.75, places=12)     # plain mean 0.5
        # proj weighting must use pullback_proj_denom, not denom (equal denoms isolate the two weights)
        pb2 = aggregate_pullback_records([
            {"denom": 10, "pullback_proj_denom": 1, "pullback_proj_mean": 0.0},
            {"denom": 10, "pullback_proj_denom": 3, "pullback_proj_mean": 1.0},
        ])
        self.assertAlmostEqual(pb2["pullback_proj_mean"], 0.75, places=12)
        z = aggregate_pullback_records([{"denom": 0, "pullback_proj_denom": 0}])
        self.assertIsNone(z["pulled_toward_l0_frac"]); self.assertIsNone(z["pullback_proj_mean"])
        json.dumps({"agg": agg, "pb": pb, "z": z}, allow_nan=False)

    def test_17_rev3_runtime_model_loading_once_without_precheck_bundle(self) -> None:
        """Non-mock code path with mocked loaders: each model loaded exactly once, LPIPS via direct helper."""
        import torch
        import scripts.anime_v3.wf37_flow as flow_mod
        import scripts.anime_v3.wf37_rife as rife_mod
        import scripts.diag_rife_anime_anatomy as diag_mod
        import scripts.eval_wf37_raft_rife_jjk as ev

        src = (REPO_ROOT / "scripts" / "eval_wf37_raft_rife_jjk.py").read_text(encoding="utf-8")
        self.assertNotIn("build_precheck_models", src)

        class _ZeroRaft:
            def __call__(self, a: Any, c: Any, num_flow_updates: int = 20) -> List[Any]:
                b, _, hh, ww = a.shape
                return [torch.zeros((b, 2, hh, ww), dtype=torch.float32)]

        calls = {"rife": 0, "raft": 0, "lpips": 0}
        sentinel = object()

        def fake_rife(*_a: Any, **_k: Any) -> Any:
            calls["rife"] += 1
            return ev._MockIFNet(), "sha_mock"

        def fake_raft(*_a: Any, **_k: Any) -> Any:
            calls["raft"] += 1
            return _ZeroRaft()

        def fake_lpips(_dev: Any) -> Any:
            calls["lpips"] += 1
            return (lambda p, g: np.mean(np.abs(p - g), axis=2).astype(np.float32)), [sentinel]

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "rt"
            with mock.patch.object(rife_mod, "load_frozen_rife_v426", side_effect=fake_rife), \
                 mock.patch.object(flow_mod, "load_raft_animerun_fp32", side_effect=fake_raft), \
                 mock.patch.object(diag_mod, "_default_lpips_spatial_fn", side_effect=fake_lpips):
                # real metadata-only source verification (0 frame decode); frames come from the synthetic decoder
                r = ev.run_wf37_eval_and_render(clips=["CLIP_2646", "CLIP_2834"], out_dir=out, dry_run_mock=False,
                                                device="cpu", decode_clip_fn=ev._build_synthetic_mock_clip,
                                                raise_on_technical_invalid=False)
            self.assertEqual(calls, {"rife": 1, "raft": 1, "lpips": 1}, "model wajib dimuat tepat sekali per run")
            self.assertNotEqual(r.get("status"), "TECHNICAL_INVALID")
            self.assertTrue((out / "clip_CLIP_2834.json").exists())

    def test_18_rev3_nonfinite_reference_each_call_and_other_errors_propagate(self) -> None:
        import torch
        from model.IFNet_HDv3 import IFNet
        from scripts.anime_v3.wf37_flow import WF37FlowConfig
        import scripts.anime_v3.wf37_rife as rife_mod
        import scripts.eval_wf37_raft_rife_jjk as ev

        torch.manual_seed(531)
        real = IFNet().float().eval()

        class _RefProxy:
            """Delegates blocks/encode to the real IFNet; only top-level __call__ (reference) is perturbed."""

            def __init__(self, bb: Any, at: int, what: str) -> None:
                self._bb, self._at, self._what, self.n = bb, at, what, 0

            def __getattr__(self, name: str) -> Any:
                return getattr(self._bb, name)

            def __call__(self, *a: Any, **k: Any) -> Any:
                self.n += 1
                fl, m, merged = self._bb(*a, **k)
                if self.n == self._at:
                    if self._what == "flow":
                        fl = list(fl); f = fl[-1].clone(); f[:, :, :2, :2] = float("nan"); fl[-1] = f
                    elif self._what == "mask":
                        m = m.clone(); m[:, :, :2, :2] = float("nan")
                    elif self._what == "rgb":
                        merged = list(merged); g = merged[4].clone(); g[:, :, :2, :2] = float("nan"); merged[4] = g
                    elif self._what == "raise":
                        raise ValueError("qa: shape contract broken")
                return fl, m, merged

        i0 = torch.full((1, 3, 70, 110), 0.5); i1 = i0.clone()   # constant image: NaN flow is masked by warp

        def run(proxy: Any) -> Dict[str, Any]:
            return ev._run_clip_prerender_parity(proxy, i0, i1, wf37_rife=rife_mod, wf37_flow_cfg_cls=WF37FlowConfig)

        ok = run(_RefProxy(real, at=-1, what="none"))
        self.assertTrue(ok["passed"]); self.assertEqual(ok["status"], "VALID"); self.assertLessEqual(ok["max_abs"], 1e-6)
        for at, what in ((1, "flow"), (1, "mask"), (2, "flow"), (2, "mask"), (2, "rgb")):
            r = run(_RefProxy(real, at=at, what=what))
            self.assertFalse(r["passed"], f"call {at} {what}")
            self.assertEqual(r["status"], "TECHNICAL_INVALID")
            self.assertEqual(r["reason"], "nonfinite_output")
            self.assertIsNone(r["max_abs"])
            json.dumps(r, allow_nan=False)
            if at == 2:
                self.assertTrue(r["wrapper_max_abs"] is not None and r["wrapper_max_abs"] <= 1e-6,
                                "referensi B bersih; hanya referensi C yang rusak")
                self.assertFalse(r["prod_path_parity"]["passed"])
        for at in (1, 2):
            with self.assertRaises(ValueError):
                run(_RefProxy(real, at=at, what="raise"))
        # end-to-end: failure on the second reference writes strict-JSON TECHNICAL_INVALID, no blind artefacts
        def _no_const(x: str) -> Any:
            raise ValueError(f"JSON tidak ketat: {x}")

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "nf"
            res = ev.run_wf37_eval_and_render(clips=["CLIP_2646"], out_dir=out, dry_run_mock=True,
                                              backbone=_RefProxy(real, at=2, what="flow"),
                                              decode_clip_fn=ev._build_synthetic_mock_clip,
                                              raise_on_technical_invalid=False)
            self.assertEqual(res["status"], "TECHNICAL_INVALID")
            summ = json.loads((out / "wf37_screening_summary.json").read_text(encoding="utf-8"), parse_constant=_no_const)
            self.assertEqual(summ["status"], "TECHNICAL_INVALID")
            for sub in ("keys", "blind_ab", "diagnostics", "diagnostics_after_review"):
                self.assertFalse((out / sub).exists(), sub)
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                ev._atomic_write_json(Path(td) / "x.json", {"v": float("inf")})

    def test_19_rev3_na_low_coverage_finite_diff_and_linef1_weighting(self) -> None:
        from scripts.anime_v3.wf37_metrics import (
            WF37_LINE_F1_AGGREGATION, WF37LeakageAccumulator, aggregate_clip_gt_metrics,
            compute_selector_distance_bands_np, evaluate_region_clean_guard)

        img = _flat_rgb(16, 16); z = np.zeros((16, 16), np.float32)
        for req in (True, False):
            g = evaluate_region_clean_guard(img, img, img, z, z, np.zeros((16, 16), bool), np.ones((16, 16), bool),
                                            region_name="belt_16_24", require_measure=req)
            self.assertIsNone(g["passed"], f"NA tidak boleh lulus (require_measure={req})")

        def guard(cd: int, lpx: int, dlf1: Any) -> Dict[str, Any]:
            return {"clean_denom": cd, "d_clean_sum": 0.0, "double_edge_l0_count": 0, "double_edge_pred_count": 0,
                    "line_f1_na": lpx == 0, "gt_line_px": lpx, "delta_line_f1": dlf1}

        def trip(lpx: int, dlf1: float) -> Dict[str, Any]:
            return {"damaged_strict": {"denom": 10, "inj_count": 0, "n_rec20": 0, "n_wrs20": 0, "rel_drop_sum": 0.0},
                    "guards": {"total_clean": guard(100, lpx, dlf1), "ring_0_8": guard(50, lpx, dlf1),
                               "ring_8_32": guard(50, lpx, dlf1), "ring_gt32": guard(0, 0, None)}}

        agg = aggregate_clip_gt_metrics([trip(10, -0.012), trip(30, 0.0)])
        self.assertEqual(WF37_LINE_F1_AGGREGATION, "gt_line_px_weighted_mean")
        r08 = agg["guards"]["ring_0_8"]
        self.assertAlmostEqual(r08["delta_line_f1"], -0.003, places=12)   # plain mean -0.006 would fail the guard
        self.assertTrue(r08["passed"])
        self.assertIsNone(agg["guards"]["ring_gt32"]["passed"])
        self.assertTrue(agg["damaged_strict"]["low_coverage"], "cov == 0 dengan denom > 0 wajib low_coverage")
        self.assertFalse(agg["nonzero_damaged_strict_inj"])
        bands = compute_selector_distance_bands_np(_col_selector(16, 16, 4, 6))
        for bad in (float("nan"), float("inf")):
            d = np.zeros((16, 16), np.float32); d[3, 3] = bad
            with self.assertRaises(ValueError):
                WF37LeakageAccumulator().update(0, d, bands)

    def test_20_rev3_output_isolation_atomic_key_on_crash_and_after_review_panel(self) -> None:
        import scripts.eval_wf37_raft_rife_jjk as ev

        lp = lambda p, g: (np.mean(np.abs(p - g), axis=2)).astype(np.float32)
        with tempfile.TemporaryDirectory() as td:
            # (a) only wf37_sources_check.json present -> allowed
            out = Path(td) / "ok"; out.mkdir()
            (out / "wf37_sources_check.json").write_text("{}", encoding="utf-8")
            ev.run_wf37_eval_and_render(clips=["CLIP_2646"], out_dir=out, dry_run_mock=True,
                                        decode_clip_fn=ev._build_synthetic_mock_clip, lpips_spatial_fn=lp)
            self.assertTrue((out / "keys" / "blind_ab_key.json").exists())
            # (b) stale WF37 artefact -> refused before writing anything
            for stale in ("blind_ab", "keys", "clip_CLIP_2646.json", "wf37_screening_summary.json"):
                o2 = Path(td) / f"stale_{stale.replace('.', '_')}"; o2.mkdir()
                tgt = o2 / stale
                (tgt.mkdir() if "." not in stale else tgt.write_text("{}", encoding="utf-8"))
                before = sorted(p.relative_to(o2).as_posix() for p in o2.rglob("*"))
                with self.assertRaises(FileExistsError):
                    ev.run_wf37_eval_and_render(clips=["CLIP_2646"], out_dir=o2, dry_run_mock=True,
                                                decode_clip_fn=ev._build_synthetic_mock_clip, lpips_spatial_fn=lp)
                self.assertEqual(sorted(p.relative_to(o2).as_posix() for p in o2.rglob("*")), before)
            # (c) crash while rendering clip 2 -> key already on disk and consistent for clip 1
            o3 = Path(td) / "crash"
            real_render = ev._render_blind_ab_assets

            def crash_second(**k: Any) -> Any:
                if k["clip_id"] == "CLIP_2834":
                    raise RuntimeError("qa: simulated crash")
                return real_render(**k)

            with mock.patch.object(ev, "_render_blind_ab_assets", side_effect=crash_second):
                with self.assertRaises(RuntimeError):
                    ev.run_wf37_eval_and_render(clips=["CLIP_2646", "CLIP_2834"], out_dir=o3, dry_run_mock=True,
                                                decode_clip_fn=ev._build_synthetic_mock_clip, lpips_spatial_fn=lp)
            key = json.loads((o3 / "keys" / "blind_ab_key.json").read_text(encoding="utf-8"))
            self.assertEqual(set(key["clips"]), {"CLIP_2646", "CLIP_2834"})
            self.assertEqual(set(key["clips"]["CLIP_2646"].values()), {"L0", "L3"})
            self.assertTrue(any((o3 / "blind_ab").glob("*CLIP_2646*")), "video A/B klip 1 harus ada bersama kuncinya")
            # (d) no evaluable GT triplet -> fallback midpoint panel only in diagnostics_after_review/
            o4 = Path(td) / "fallback"

            def no_gt(cid: str, **_k: Any) -> Dict[str, Any]:
                d = ev._build_synthetic_mock_clip(cid); d["gt_rows"] = []
                return d

            ev.run_wf37_eval_and_render(clips=["CLIP_2646"], out_dir=o4, dry_run_mock=True,
                                        decode_clip_fn=no_gt, lpips_spatial_fn=lp)
            self.assertTrue(any((o4 / "diagnostics_after_review").rglob("*mid*")), "panel cadangan wajib terpisah")
            diag = o4 / "diagnostics"
            self.assertFalse(diag.exists() and any(diag.rglob("*mid*")), "panel midpoint A/B bocor ke diagnostics/")
            self.assertFalse(any((o4 / "blind_ab").rglob("*mid*")))


if __name__ == "__main__":
    unittest.main()
