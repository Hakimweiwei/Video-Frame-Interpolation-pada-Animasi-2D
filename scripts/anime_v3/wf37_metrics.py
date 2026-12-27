"""WF #37 Paket C (#521 / Rev 2 #525): GT & non-GT metrics, distance bands, locked double-edge
detector, per-ring clean guards, streaming leakage p99, state/pull-back aggregators,
fixed-scale heatmap, and screening decision logic.

Zero torch/lpips imported at module import time; zero AST asserts.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from scripts.anime_v3.clean_mask_v2 import compute_clean_mask_v2_numpy
from scripts.precheck_v3.metrics_g1_v3 import (
    RECOVERED_REL_DROP,
    _distance_transform_edt,
    _extract_anime_line_mask,
    _rgb_to_luma,
    _sobel_mag_from_luma,
    compute_spatial_lpips_map,
)

ALLOWED_WF37_CLIPS: Tuple[str, ...] = ("CLIP_2646", "CLIP_2834", "CLIP_2901")

WF37_RESIDUAL_MOTION_THRESH_PX: float = 16.0
WF37_LOW_COVERAGE_THRESH: float = 0.05
WF37_DCLEAN_MAX: float = 0.001
WF37_DELTA_LINEF1_MIN: float = -0.005
WF37_LEAKAGE_P99_ALERT_THRESH: float = 1.0 / 255.0
WF37_HEATMAP_VMAX: float = 0.25
WF37_LINE_MATCH_TOL_PX: float = 1.0

WF37_OUTER_RING_0_8_MAX: float = 8.0
WF37_OUTER_RING_8_32_MAX: float = 32.0
WF37_CLAMP_DILATE_PX: float = 16.0
WF37_CLAMP_FEATHER_PX: float = 4.0
WF37_CLAMP_BELT_MIN_PX: float = 16.0
WF37_CLAMP_BELT_MAX_PX: float = 24.0
WF37_FEATHER_BAND_MIN_PX: float = 12.0
WF37_FEATHER_BAND_MAX_PX: float = 16.0
WF37_CUM_OUTER_THRESHOLDS: Tuple[float, ...] = (16.0, 32.0, 64.0)

WF37_CAM_LIMITATION_NOTE: str = (
    "Proksi gerak residual >=16 px memakai median spasial vektor per arah dari flow tengah L0; "
    "proksi ini rentan terhadap zoom kamera atau paralaks latar/karakter sehingga cakupan <5% atau >16 px "
    "tidak boleh dijadikan ukuran tunggal tanpa evaluasi visual & damaged_strict GT."
)

WF37_STATE_MAP_CODES: Tuple[Tuple[int, str], ...] = (
    (0, "hole_or_invalid"),
    (1, "both_consistent"),
    (2, "only_a"),
    (3, "only_c"),
)

_WF37_PULLBACK_DENOM_MEAN_KEYS: Tuple[str, ...] = (
    "shift_l2_mean_px",
    "shift_max_dir_mean_px",
    "dist_init_to_l0_mean_px",
    "dist_final_to_l0_mean_px",
    "delta_dist_to_l0_mean_px",
    "pulled_toward_l0_frac",
)


WF37_LINE_F1_AGGREGATION: str = "gt_line_px_weighted_mean"


@dataclass(frozen=True)
class WF37DoubleEdgeConfig:
    """Locked deterministic double-edge / seam-edge detector parameters (locked BEFORE run).

    Rationale:
    - edge_sobel_thresh=0.08: matches repo clean_mask_v2 normalized Sobel (/4.0) edge threshold.
    - use_dark_ridge_line=True: includes `_extract_anime_line_mask` dark-ridge anime ink detector.
    - min_dist_from_ref_px=2.0: Euclidean distance >= 2.0 px from reference edges separates genuine
      parallel ghost / duplicate lines or clamp seam steps from 1-px discretization jitter.
    - aggregation="sum_per_clip": sum detected double-edge pixel counts across evaluable non-cut
      triplets per clip within identical clean region mask; L3 count > L0 count triggers STOP.
    - LineF1 clip aggregation (`WF37_LINE_F1_AGGREGATION="gt_line_px_weighted_mean"`): aggregate
      `delta_line_f1` across evaluable triplets where `line_f1_na` is False via weighted mean
      using `gt_line_px` as exact pixel-count weight (`NA` if total `gt_line_px == 0`).
    """

    edge_sobel_thresh: float = 0.08
    use_dark_ridge_line: bool = True
    min_dist_from_ref_px: float = 2.0
    aggregation: str = "sum_per_clip"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


WF37_DOUBLE_EDGE_CONFIG = WF37DoubleEdgeConfig()


def validate_allowed_clip_id(clip_id: str) -> str:
    """Fail-closed allowlist validation for WF #37 clips before any frame/GT decode."""
    cid = str(clip_id or "").strip()
    if cid not in ALLOWED_WF37_CLIPS:
        raise ValueError(
            f"Clip {clip_id!r} ditolak fail-closed oleh allowlist WF #37; "
            f"hanya diizinkan {ALLOWED_WF37_CLIPS!r}."
        )
    return cid


def _validate_rgb_f32_hw3(arr: np.ndarray, name: str) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim != 3 or x.shape[2] != 3:
        raise ValueError(f"{name} wajib shape [H, W, 3], diterima: {x.shape}")
    if not bool(np.all(np.isfinite(x))):
        raise ValueError(f"{name} mengandung nilai non-finite (NaN/Inf); ditolak fail-closed.")
    return x


def _as_bool_hw(mask: np.ndarray, name: str, expected_hw: Optional[Tuple[int, int]] = None) -> np.ndarray:
    m = np.asarray(mask)
    if m.ndim == 4 and m.shape[0] == 1 and m.shape[1] == 1:
        m = m[0, 0]
    elif m.ndim == 3 and m.shape[0] == 1:
        m = m[0]
    elif m.ndim == 3 and m.shape[2] == 1:
        m = m[:, :, 0]
    if m.ndim != 2:
        raise ValueError(f"{name} wajib dapat direduksi ke 2D [H, W], diterima shape={np.asarray(mask).shape}")
    mb = m.astype(bool)
    if expected_hw is not None and mb.shape != expected_hw:
        raise ValueError(f"Mismatch shape {name}={mb.shape} vs {expected_hw}")
    return mb


def compute_selector_distance_bands_np(selector_hw: np.ndarray) -> Dict[str, Any]:
    """Compute exact native-resolution Euclidean distance rings from un-dilated active selector."""
    sel = _as_bool_hw(selector_hw, "selector_hw")
    h, w = sel.shape
    selector_empty = not bool(np.any(sel))
    if selector_empty:
        dist_px = np.full((h, w), np.inf, dtype=np.float32)
    else:
        dist_px = np.asarray(_distance_transform_edt(~sel), dtype=np.float32)

    ring_0_8 = (dist_px > 0.0) & (dist_px <= WF37_OUTER_RING_0_8_MAX)
    ring_8_32 = (dist_px > WF37_OUTER_RING_0_8_MAX) & (dist_px <= WF37_OUTER_RING_8_32_MAX)
    ring_gt32 = dist_px > WF37_OUTER_RING_8_32_MAX
    cum_gt16 = dist_px > 16.0
    cum_gt32 = dist_px > 32.0
    cum_gt64 = dist_px > 64.0
    belt_16_24 = (dist_px >= WF37_CLAMP_BELT_MIN_PX) & (dist_px <= WF37_CLAMP_BELT_MAX_PX)
    feather_12_16 = (dist_px > WF37_FEATHER_BAND_MIN_PX) & (dist_px < WF37_FEATHER_BAND_MAX_PX)

    return {
        "dist_px": dist_px,
        "selector": sel,
        "selector_empty": selector_empty,
        "ring_0_8": ring_0_8,
        "ring_8_32": ring_8_32,
        "ring_gt32": ring_gt32,
        "cum_gt16": cum_gt16,
        "cum_gt32": cum_gt32,
        "cum_gt64": cum_gt64,
        "belt_16_24": belt_16_24,
        "feather_12_16": feather_12_16,
    }


def compute_residual_motion_coverage(
    flow_l0_4hw: np.ndarray,
    selector_hw: np.ndarray,
    thresh_px: float = WF37_RESIDUAL_MOTION_THRESH_PX,
) -> Dict[str, Any]:
    """Compute selector coverage over L0 residual motion >= thresh_px after spatial per-component median."""
    if isinstance(thresh_px, bool) or not math.isfinite(float(thresh_px)) or float(thresh_px) <= 0.0:
        raise ValueError(f"thresh_px wajib finite > 0, diterima: {thresh_px!r}")
    fl = np.asarray(flow_l0_4hw, dtype=np.float32)
    if fl.ndim == 4 and fl.shape[0] == 1 and fl.shape[1] == 4:
        fl = fl[0]
    if fl.ndim != 3 or fl.shape[0] != 4:
        raise ValueError(f"flow_l0_4hw wajib shape [4, H, W] atau [1, 4, H, W], diterima: {np.asarray(flow_l0_4hw).shape}")
    if not bool(np.all(np.isfinite(fl))):
        raise ValueError("flow_l0_4hw mengandung NaN/Inf.")

    sel = _as_bool_hw(selector_hw, "selector_hw", expected_hw=(fl.shape[1], fl.shape[2]))
    med = np.median(fl.reshape(4, -1), axis=1).astype(np.float32)
    res0_x = fl[0] - med[0]
    res0_y = fl[1] - med[1]
    res1_x = fl[2] - med[2]
    res1_y = fl[3] - med[3]
    norm0 = np.sqrt(res0_x * res0_x + res0_y * res0_y, dtype=np.float32)
    norm1 = np.sqrt(res1_x * res1_x + res1_y * res1_y, dtype=np.float32)
    max_res = np.maximum(norm0, norm1)

    target_mask = max_res >= float(thresh_px)
    denom = int(target_mask.sum())
    if denom == 0:
        cov: Optional[float] = None
        numer = 0
        low_cov = False
    else:
        numer = int((sel & target_mask).sum())
        cov = float(numer / denom)
        low_cov = bool(cov < WF37_LOW_COVERAGE_THRESH)

    return {
        "thresh_px": float(thresh_px),
        "median_xy_xy": [float(v) for v in med],
        "numer": numer,
        "denom": denom,
        "coverage": cov,
        "low_coverage": low_cov,
        "na": denom == 0,
        "limitation_note": WF37_CAM_LIMITATION_NOTE,
    }


def _extract_edge_map(rgb_hw3: np.ndarray, cfg: WF37DoubleEdgeConfig) -> np.ndarray:
    gray = _rgb_to_luma(rgb_hw3)
    sobel = _sobel_mag_from_luma(gray)
    edge = sobel > np.float32(cfg.edge_sobel_thresh)
    if bool(cfg.use_dark_ridge_line):
        edge = edge | _extract_anime_line_mask(rgb_hw3)
    return edge


def compute_double_edge_map(
    pred_rgb: np.ndarray,
    ref_rgb: np.ndarray,
    cfg: WF37DoubleEdgeConfig = WF37_DOUBLE_EDGE_CONFIG,
) -> np.ndarray:
    """Detect spurious / duplicated edges in `pred_rgb` at Euclidean distance >= cfg.min_dist_from_ref_px
    away from any edge in `ref_rgb`. Guarantees zero map when `pred_rgb == ref_rgb`.
    """
    p = _validate_rgb_f32_hw3(pred_rgb, "pred_rgb")
    r = _validate_rgb_f32_hw3(ref_rgb, "ref_rgb")
    if p.shape != r.shape:
        raise ValueError(f"Mismatch shape pred_rgb={p.shape} vs ref_rgb={r.shape}")
    if np.array_equal(p, r):
        return np.zeros((p.shape[0], p.shape[1]), dtype=bool)

    edge_pred = _extract_edge_map(p, cfg)
    edge_ref = _extract_edge_map(r, cfg)
    if not bool(np.any(edge_pred)):
        return np.zeros((p.shape[0], p.shape[1]), dtype=bool)
    if not bool(np.any(edge_ref)):
        return edge_pred

    dist_to_ref = np.asarray(_distance_transform_edt(~edge_ref), dtype=np.float32)
    return edge_pred & (dist_to_ref >= np.float32(cfg.min_dist_from_ref_px))


def compute_masked_line_f1_delta(
    l0_rgb: np.ndarray,
    pred_rgb: np.ndarray,
    gt_rgb: np.ndarray,
    region_mask: np.ndarray,
    tol_px: float = WF37_LINE_MATCH_TOL_PX,
) -> Dict[str, Any]:
    """Compute regional 1-px LineF1 delta (pred - L0) inside `region_mask`.

    When `gt_line & region_mask` has 0 pixels, excludes LineF1 ONLY (`line_f1_na=True`, `delta_line_f1=None`)
    without treating NA as 0 or pass.
    """
    l0 = _validate_rgb_f32_hw3(l0_rgb, "l0_rgb")
    p3 = _validate_rgb_f32_hw3(pred_rgb, "pred_rgb")
    gt = _validate_rgb_f32_hw3(gt_rgb, "gt_rgb")
    if not (l0.shape == p3.shape == gt.shape):
        raise ValueError("Mismatch shape antara l0_rgb, pred_rgb, dan gt_rgb.")
    rmask = _as_bool_hw(region_mask, "region_mask", expected_hw=(gt.shape[0], gt.shape[1]))

    gt_line = _extract_anime_line_mask(gt)
    g_m = gt_line & rmask
    gt_px = int(g_m.sum())
    if gt_px == 0:
        return {
            "gt_line_px": 0,
            "line_f1_l0": None,
            "line_f1_pred": None,
            "delta_line_f1": None,
            "line_f1_na": True,
        }

    l0_line = _extract_anime_line_mask(l0)
    p3_line = _extract_anime_line_mask(p3)
    dist_gt = np.asarray(_distance_transform_edt(~gt_line), dtype=np.float32)

    def _f1_for(pred_line: np.ndarray) -> float:
        p_m = pred_line & rmask
        p_cnt = int(p_m.sum())
        if p_cnt == 0:
            return 0.0
        dist_p = np.asarray(_distance_transform_edt(~pred_line), dtype=np.float32)
        rec = float(np.mean(dist_p[g_m] <= float(tol_px), dtype=np.float64))
        prec = float(np.mean(dist_gt[p_m] <= float(tol_px), dtype=np.float64))
        return float(2.0 * rec * prec / (rec + prec)) if (rec + prec) > 0.0 else 0.0

    f1_l0 = _f1_for(l0_line)
    f1_p3 = _f1_for(p3_line)
    return {
        "gt_line_px": gt_px,
        "line_f1_l0": f1_l0,
        "line_f1_pred": f1_p3,
        "delta_line_f1": float(f1_p3 - f1_l0),
        "line_f1_na": False,
    }


def evaluate_region_clean_guard(
    l0_rgb: np.ndarray,
    pred_rgb: np.ndarray,
    gt_rgb: np.ndarray,
    l0_lp: np.ndarray,
    pred_lp: np.ndarray,
    region_mask: np.ndarray,
    clean_strict: np.ndarray,
    *,
    region_name: str,
    require_measure: bool = True,
    cfg: WF37DoubleEdgeConfig = WF37_DOUBLE_EDGE_CONFIG,
) -> Dict[str, Any]:
    """Evaluate independent clean guard on `region_mask & clean_strict`."""
    hw = (gt_rgb.shape[0], gt_rgb.shape[1])
    rm = _as_bool_hw(region_mask, f"{region_name}_mask", expected_hw=hw)
    cs = _as_bool_hw(clean_strict, "clean_strict", expected_hw=hw)
    target = rm & cs
    denom = int(target.sum())
    region_denom = int(rm.sum())

    if denom == 0:
        return {
            "region": region_name,
            "region_denom": region_denom,
            "clean_denom": 0,
            "d_clean_sum": 0.0,
            "d_clean": None,
            "gt_line_px": 0,
            "line_f1_na": True,
            "line_f1_l0": None,
            "line_f1_pred": None,
            "delta_line_f1": None,
            "double_edge_l0_count": None,
            "double_edge_pred_count": None,
            "delta_double_edge_count": None,
            "measured": False,
            "passed": None,
            "regression": False,
            "require_measure": bool(require_measure),
        }

    diff_lp = (np.asarray(pred_lp, dtype=np.float64) - np.asarray(l0_lp, dtype=np.float64))[target]
    d_clean_sum = float(np.sum(diff_lp, dtype=np.float64))
    d_clean = float(d_clean_sum / denom)

    lf1 = compute_masked_line_f1_delta(l0_rgb, pred_rgb, gt_rgb, target)
    de_l0 = compute_double_edge_map(l0_rgb, gt_rgb, cfg=cfg)
    de_pred = compute_double_edge_map(pred_rgb, gt_rgb, cfg=cfg)
    de_l0_cnt = int((de_l0 & target).sum())
    de_pred_cnt = int((de_pred & target).sum())
    de_delta = de_pred_cnt - de_l0_cnt

    dclean_ok = bool(d_clean <= WF37_DCLEAN_MAX)
    de_ok = bool(de_delta <= 0)
    lf1_ok = True if lf1["line_f1_na"] else bool(float(lf1["delta_line_f1"]) >= WF37_DELTA_LINEF1_MIN)
    passed = bool(dclean_ok and de_ok and lf1_ok)

    return {
        "region": region_name,
        "region_denom": region_denom,
        "clean_denom": denom,
        "d_clean_sum": d_clean_sum,
        "d_clean": d_clean,
        "gt_line_px": lf1["gt_line_px"],
        "line_f1_na": lf1["line_f1_na"],
        "line_f1_l0": lf1["line_f1_l0"],
        "line_f1_pred": lf1["line_f1_pred"],
        "delta_line_f1": lf1["delta_line_f1"],
        "double_edge_l0_count": de_l0_cnt,
        "double_edge_pred_count": de_pred_cnt,
        "delta_double_edge_count": de_delta,
        "measured": True,
        "passed": passed,
        "regression": not passed,
        "require_measure": bool(require_measure),
    }


def evaluate_gt_triplet_metrics(
    l0_rgb: np.ndarray,
    pred_rgb: np.ndarray,
    gt_rgb: np.ndarray,
    selector_hw: np.ndarray,
    lpips_spatial_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    *,
    cfg: WF37DoubleEdgeConfig = WF37_DOUBLE_EDGE_CONFIG,
) -> Dict[str, Any]:
    """Compute per-triplet WF #37 GT metrics (damaged_strict + total/ring_0_8/ring_8_32 clean guards)."""
    l0 = _validate_rgb_f32_hw3(l0_rgb, "l0_rgb")
    p3 = _validate_rgb_f32_hw3(pred_rgb, "pred_rgb")
    gt = _validate_rgb_f32_hw3(gt_rgb, "gt_rgb")
    if not (l0.shape == p3.shape == gt.shape):
        raise ValueError(f"Mismatch shape L0={l0.shape}, pred={p3.shape}, GT={gt.shape}")
    h, w, _ = gt.shape

    bands = compute_selector_distance_bands_np(selector_hw)
    sel = bands["selector"]
    if sel.shape != (h, w):
        raise ValueError(f"Mismatch shape selector={sel.shape} vs frame={(h, w)}")

    cmask = compute_clean_mask_v2_numpy(
        np.ascontiguousarray(l0.transpose(2, 0, 1)),
        np.ascontiguousarray(gt.transpose(2, 0, 1)),
        label_version="v3",
        use_dark_ridge=True,
    )
    damaged_strict = _as_bool_hw(cmask["damaged_v2"] > 0.5, "damaged_strict", expected_hw=(h, w))
    clean_strict = _as_bool_hw(cmask["clean_mask_v2"] > 0.5, "clean_strict", expected_hw=(h, w))

    l0_lp = np.asarray(compute_spatial_lpips_map(l0, gt, lpips_spatial_fn=lpips_spatial_fn), dtype=np.float32)
    p3_lp = np.asarray(compute_spatial_lpips_map(p3, gt, lpips_spatial_fn=lpips_spatial_fn), dtype=np.float32)

    dmg_denom = int(damaged_strict.sum())
    if dmg_denom == 0:
        damaged_out: Dict[str, Any] = {
            "denom": 0,
            "inj_count": 0,
            "cov": None,
            "low_coverage": False,
            "nonzero_inj": False,
            "n_rec20": 0,
            "n_wrs20": 0,
            "rec20": None,
            "wrs20": None,
            "net_rec20": None,
            "mean_rel_drop": None,
            "rel_drop_sum": 0.0,
        }
    else:
        inj_cnt = int((sel & damaged_strict).sum())
        cov = float(inj_cnt / dmg_denom)
        b_d = l0_lp[damaged_strict]
        p_d = p3_lp[damaged_strict]
        thresh = float(RECOVERED_REL_DROP) * b_d
        n_rec = int(((b_d - p_d) >= thresh).sum())
        n_wrs = int(((p_d - b_d) >= thresh).sum())
        rel_drop_sum = float(np.sum((b_d - p_d) / np.maximum(b_d, 1e-8), dtype=np.float64))
        damaged_out = {
            "denom": dmg_denom,
            "inj_count": inj_cnt,
            "cov": cov,
            "low_coverage": bool(cov < WF37_LOW_COVERAGE_THRESH),
            "nonzero_inj": bool(inj_cnt > 0),
            "n_rec20": n_rec,
            "n_wrs20": n_wrs,
            "rec20": float(n_rec / dmg_denom),
            "wrs20": float(n_wrs / dmg_denom),
            "net_rec20": float((n_rec - n_wrs) / dmg_denom),
            "mean_rel_drop": float(rel_drop_sum / dmg_denom),
            "rel_drop_sum": rel_drop_sum,
        }

    all_true = np.ones((h, w), dtype=bool)
    guards = {
        "total_clean": evaluate_region_clean_guard(
            l0, p3, gt, l0_lp, p3_lp, all_true, clean_strict, region_name="total_clean", require_measure=True, cfg=cfg
        ),
        "ring_0_8": evaluate_region_clean_guard(
            l0, p3, gt, l0_lp, p3_lp, bands["ring_0_8"], clean_strict, region_name="ring_0_8", require_measure=True, cfg=cfg
        ),
        "ring_8_32": evaluate_region_clean_guard(
            l0, p3, gt, l0_lp, p3_lp, bands["ring_8_32"], clean_strict, region_name="ring_8_32", require_measure=True, cfg=cfg
        ),
        "ring_gt32": evaluate_region_clean_guard(
            l0, p3, gt, l0_lp, p3_lp, bands["ring_gt32"], clean_strict, region_name="ring_gt32", require_measure=False, cfg=cfg
        ),
    }

    return {
        "damaged_strict": damaged_out,
        "guards": guards,
        "selector_empty": bands["selector_empty"],
    }


def evaluate_clamp_belts_metrics(
    l0_rgb: np.ndarray,
    l3_raw_rgb: np.ndarray,
    l3_clamp_rgb: np.ndarray,
    gt_rgb: np.ndarray,
    selector_hw: np.ndarray,
    lpips_spatial_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    *,
    dilate_px: float = WF37_CLAMP_DILATE_PX,
    cfg: WF37DoubleEdgeConfig = WF37_DOUBLE_EDGE_CONFIG,
) -> Dict[str, Any]:
    """Diagnostic evaluation for L3 raw vs L3_clamp over 16-24px outer belt, 12-16px feather band,
    and outer identity test outside `dilate_px`.
    """
    l0 = _validate_rgb_f32_hw3(l0_rgb, "l0_rgb")
    raw = _validate_rgb_f32_hw3(l3_raw_rgb, "l3_raw_rgb")
    clmp = _validate_rgb_f32_hw3(l3_clamp_rgb, "l3_clamp_rgb")
    gt = _validate_rgb_f32_hw3(gt_rgb, "gt_rgb")
    bands = compute_selector_distance_bands_np(selector_hw)
    outside = bands["dist_px"] >= float(dilate_px)
    outside_denom = int(outside.sum())
    clamp_outside_max = float(np.max(np.abs(clmp[outside] - l0[outside]))) if outside_denom > 0 else 0.0

    cmask = compute_clean_mask_v2_numpy(
        np.ascontiguousarray(l0.transpose(2, 0, 1)),
        np.ascontiguousarray(gt.transpose(2, 0, 1)),
        label_version="v3",
        use_dark_ridge=True,
    )
    clean_strict = _as_bool_hw(cmask["clean_mask_v2"] > 0.5, "clean_strict", expected_hw=(gt.shape[0], gt.shape[1]))
    l0_lp = np.asarray(compute_spatial_lpips_map(l0, gt, lpips_spatial_fn=lpips_spatial_fn), dtype=np.float32)

    variants: Dict[str, Any] = {}
    for vname, vimg in (("L3_raw", raw), ("L3_clamp", clmp)):
        vlp = np.asarray(compute_spatial_lpips_map(vimg, gt, lpips_spatial_fn=lpips_spatial_fn), dtype=np.float32)
        variants[vname] = {
            "belt_16_24": evaluate_region_clean_guard(
                l0, vimg, gt, l0_lp, vlp, bands["belt_16_24"], clean_strict, region_name="belt_16_24", require_measure=False, cfg=cfg
            ),
            "feather_12_16": evaluate_region_clean_guard(
                l0, vimg, gt, l0_lp, vlp, bands["feather_12_16"], clean_strict, region_name="feather_12_16", require_measure=False, cfg=cfg
            ),
        }

    return {
        "clamp_outside_denom": outside_denom,
        "clamp_outside_max_abs_diff": clamp_outside_max,
        "clamp_outside_identity_ok": bool(clamp_outside_max <= 1e-6),
        "variants": variants,
    }


def aggregate_clip_gt_metrics(triplet_results: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Aggregate evaluable non-cut GT triplets for a single clip.

    - `d_clean` and `damaged_strict`: sum-based exact pixel-count denominators.
    - `double_edge`: summed L0/pred counts (`WF37_DOUBLE_EDGE_CONFIG.aggregation == "sum_per_clip"`).
    - `delta_line_f1`: `gt_line_px`-weighted mean (`WF37_LINE_F1_AGGREGATION == "gt_line_px_weighted_mean"`).
    """
    if not triplet_results:
        return {
            "evaluable_gt_count": 0,
            "nonzero_damaged_strict_inj": False,
            "damaged_strict": {"denom": 0, "inj_count": 0, "cov": None, "low_coverage": False, "rec20": None, "wrs20": None, "net_rec20": None, "mean_rel_drop": None},
            "guards": {
                gname: {"clean_denom": 0, "measured": False, "passed": None, "regression": False, "d_clean": None, "delta_line_f1": None, "line_f1_na": True, "delta_double_edge_count": None}
                for gname in ("total_clean", "ring_0_8", "ring_8_32", "ring_gt32")
            },
        }

    tot_dmg = sum(int(t["damaged_strict"]["denom"]) for t in triplet_results)
    tot_inj = sum(int(t["damaged_strict"]["inj_count"]) for t in triplet_results)
    tot_rec = sum(int(t["damaged_strict"]["n_rec20"]) for t in triplet_results)
    tot_wrs = sum(int(t["damaged_strict"]["n_wrs20"]) for t in triplet_results)
    tot_rel = sum(float(t["damaged_strict"]["rel_drop_sum"]) for t in triplet_results)

    if tot_dmg == 0:
        dmg_agg: Dict[str, Any] = {
            "denom": 0,
            "inj_count": 0,
            "cov": None,
            "low_coverage": False,
            "rec20": None,
            "wrs20": None,
            "net_rec20": None,
            "mean_rel_drop": None,
        }
    else:
        cov = float(tot_inj / tot_dmg)
        dmg_agg = {
            "denom": tot_dmg,
            "inj_count": tot_inj,
            "cov": cov,
            "low_coverage": bool(cov < WF37_LOW_COVERAGE_THRESH),
            "rec20": float(tot_rec / tot_dmg),
            "wrs20": float(tot_wrs / tot_dmg),
            "net_rec20": float((tot_rec - tot_wrs) / tot_dmg),
            "mean_rel_drop": float(tot_rel / tot_dmg),
        }

    guards_agg: Dict[str, Any] = {}
    for gname in ("total_clean", "ring_0_8", "ring_8_32", "ring_gt32"):
        req = gname in ("total_clean", "ring_0_8", "ring_8_32")
        sub = [t["guards"][gname] for t in triplet_results if t["guards"][gname]["clean_denom"] > 0]
        c_denom = sum(int(g["clean_denom"]) for g in sub)
        if c_denom == 0:
            guards_agg[gname] = {
                "clean_denom": 0,
                "measured": False,
                "passed": None,
                "regression": False,
                "d_clean": None,
                "delta_line_f1": None,
                "line_f1_na": True,
                "delta_double_edge_count": None,
                "gt_line_px": 0,
            }
            continue
        dc_sum = sum(float(g["d_clean_sum"]) for g in sub)
        dc = float(dc_sum / c_denom)
        de_l0 = sum(int(g["double_edge_l0_count"]) for g in sub)
        de_p3 = sum(int(g["double_edge_pred_count"]) for g in sub)
        de_delta = de_p3 - de_l0

        lf_sub = [g for g in sub if not g["line_f1_na"]]
        gt_lpx = sum(int(g["gt_line_px"]) for g in lf_sub)
        if gt_lpx == 0:
            dlf1: Optional[float] = None
            lf1_na = True
        else:
            dlf1 = float(sum(float(g["delta_line_f1"]) * int(g["gt_line_px"]) for g in lf_sub) / gt_lpx)
            lf1_na = False

        passed = bool((dc <= WF37_DCLEAN_MAX) and (de_delta <= 0) and (True if lf1_na else dlf1 >= WF37_DELTA_LINEF1_MIN))
        guards_agg[gname] = {
            "clean_denom": c_denom,
            "measured": True,
            "passed": passed,
            "regression": not passed,
            "d_clean": dc,
            "delta_line_f1": dlf1,
            "line_f1_na": lf1_na,
            "double_edge_l0_count": de_l0,
            "double_edge_pred_count": de_p3,
            "delta_double_edge_count": de_delta,
            "gt_line_px": gt_lpx,
        }

    return {
        "evaluable_gt_count": len(triplet_results),
        "nonzero_damaged_strict_inj": bool(tot_inj > 0),
        "damaged_strict": dmg_agg,
        "guards": guards_agg,
    }


def compute_state_fracs_from_map(
    state_map_hw: np.ndarray,
    region_mask_hw: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute exact 4-state pixel fractions on whole frame or within `region_mask_hw`.

    When denominator == 0, all state fractions are `None` (NA), never coerced to 0.
    """
    st = np.asarray(state_map_hw)
    if st.ndim == 4 and st.shape[0] == 1 and st.shape[1] == 1:
        st = st[0, 0]
    elif st.ndim == 3 and st.shape[0] == 1:
        st = st[0]
    elif st.ndim == 3 and st.shape[2] == 1:
        st = st[:, :, 0]
    if st.ndim != 2:
        raise ValueError(f"state_map_hw wajib dapat direduksi ke 2D [H, W], diterima shape={np.asarray(state_map_hw).shape}")

    if region_mask_hw is not None:
        mask = _as_bool_hw(region_mask_hw, "region_mask_hw", expected_hw=st.shape)
        vals = st[mask]
        denom = int(mask.sum())
    else:
        vals = st.reshape(-1)
        denom = int(vals.size)

    if denom == 0:
        out: Dict[str, Any] = {"denom": 0}
        for _, name in WF37_STATE_MAP_CODES:
            out[name] = None
        return out

    out = {"denom": denom}
    for code, name in WF37_STATE_MAP_CODES:
        out[name] = float(int(np.sum(vals == code)) / denom)
    return out


def aggregate_state_fracs(state_records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Aggregate 4-state fractions across midpoints using exact pixel-count denominators."""
    tot_denom = sum(int(rec.get("denom", 0)) for rec in state_records)
    if tot_denom <= 0:
        out: Dict[str, Any] = {"denom": 0}
        for _, name in WF37_STATE_MAP_CODES:
            out[name] = None
        return out

    out = {"denom": tot_denom}
    for _, name in WF37_STATE_MAP_CODES:
        weighted = sum(
            float(rec[name]) * int(rec.get("denom", 0))
            for rec in state_records
            if int(rec.get("denom", 0)) > 0 and rec.get(name) is not None
        )
        out[name] = float(weighted / tot_denom)
    return out


def aggregate_pullback_records(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Aggregate L2/L3 pull-back diagnostics weighted by `denom` and `pullback_proj_denom`."""
    tot_denom = sum(int(rec.get("denom", 0)) for rec in records)
    tot_proj_denom = sum(int(rec.get("pullback_proj_denom", 0)) for rec in records)

    out: Dict[str, Any] = {
        "denom": tot_denom,
        "pullback_proj_denom": tot_proj_denom,
    }
    if tot_denom <= 0:
        for k in _WF37_PULLBACK_DENOM_MEAN_KEYS:
            out[k] = None
    else:
        for k in _WF37_PULLBACK_DENOM_MEAN_KEYS:
            valid_recs = [
                r for r in records if int(r.get("denom", 0)) > 0 and r.get(k) is not None
            ]
            d_sum = sum(int(r["denom"]) for r in valid_recs)
            if d_sum <= 0:
                out[k] = None
            else:
                out[k] = float(sum(float(r[k]) * int(r["denom"]) for r in valid_recs) / d_sum)

    if tot_proj_denom <= 0:
        out["pullback_proj_mean"] = None
    else:
        valid_proj = [
            r
            for r in records
            if int(r.get("pullback_proj_denom", 0)) > 0 and r.get("pullback_proj_mean") is not None
        ]
        pd_sum = sum(int(r["pullback_proj_denom"]) for r in valid_proj)
        if pd_sum <= 0:
            out["pullback_proj_mean"] = None
        else:
            out["pullback_proj_mean"] = float(
                sum(float(r["pullback_proj_mean"]) * int(r["pullback_proj_denom"]) for r in valid_proj) / pd_sum
            )
    return out


class WF37LeakageAccumulator:
    """Streaming accumulator for clip-wide exact leakage p99 and max-diff >16px crop.

    Avoids retaining full `bands` dicts (`dist_px` + boolean masks) and `[H, W]` float arrays across
    midpoints, storing disjoint 1D float32 ring vectors whenever standard distance-band partitioning
    holds so memory stays minimal while producing exact `np.percentile(..., 99.0)` outputs.
    """

    _KEYS: Tuple[str, ...] = ("ring_0_8", "ring_8_32", "ring_gt32", "cum_gt16", "cum_gt32", "cum_gt64")
    _SUB_KEYS: Tuple[str, ...] = ("sub_0_8", "sub_8_16", "sub_16_32", "sub_32_64", "sub_gt64")

    def __init__(self) -> None:
        self._n_midpoints: int = 0
        self._partition_mode: Optional[bool] = None
        self._sub_buckets: Dict[str, List[np.ndarray]] = {k: [] for k in self._SUB_KEYS}
        self._sub_denoms: Dict[str, int] = {k: 0 for k in self._SUB_KEYS}
        self._raw_buckets: Dict[str, List[np.ndarray]] = {k: [] for k in self._KEYS}
        self._raw_denoms: Dict[str, int] = {k: 0 for k in self._KEYS}
        self._max_crop: Optional[Dict[str, Any]] = None
        self._best_diff: float = -1.0

    def _switch_to_raw_mode(self) -> None:
        if self._partition_mode is False:
            return
        if self._n_midpoints > 0:
            if self._sub_denoms["sub_0_8"] > 0:
                self._raw_buckets["ring_0_8"].extend(self._sub_buckets["sub_0_8"])
                self._raw_denoms["ring_0_8"] += self._sub_denoms["sub_0_8"]
            for sk in ("sub_8_16", "sub_16_32"):
                if self._sub_denoms[sk] > 0:
                    self._raw_buckets["ring_8_32"].extend(self._sub_buckets[sk])
                    self._raw_denoms["ring_8_32"] += self._sub_denoms[sk]
            for sk in ("sub_32_64", "sub_gt64"):
                if self._sub_denoms[sk] > 0:
                    self._raw_buckets["ring_gt32"].extend(self._sub_buckets[sk])
                    self._raw_denoms["ring_gt32"] += self._sub_denoms[sk]
                    self._raw_buckets["cum_gt32"].extend(self._sub_buckets[sk])
                    self._raw_denoms["cum_gt32"] += self._sub_denoms[sk]
            for sk in ("sub_16_32", "sub_32_64", "sub_gt64"):
                if self._sub_denoms[sk] > 0:
                    self._raw_buckets["cum_gt16"].extend(self._sub_buckets[sk])
                    self._raw_denoms["cum_gt16"] += self._sub_denoms[sk]
            if self._sub_denoms["sub_gt64"] > 0:
                self._raw_buckets["cum_gt64"].extend(self._sub_buckets["sub_gt64"])
                self._raw_denoms["cum_gt64"] += self._sub_denoms["sub_gt64"]
        for sk in self._SUB_KEYS:
            self._sub_buckets[sk].clear()
            self._sub_denoms[sk] = 0
        self._partition_mode = False

    def update(self, midpoint_idx: int, diff_max_ch_hw: np.ndarray, bands: Mapping[str, Any]) -> None:
        diff = np.asarray(diff_max_ch_hw, dtype=np.float32)
        if diff.ndim != 2:
            raise ValueError(f"diff_max_ch_hw wajib [H, W], diterima {diff.shape}")
        if not bool(np.all(np.isfinite(diff))):
            raise ValueError("diff_max_ch_hw mengandung nilai non-finite (NaN/Inf); ditolak fail-closed.")
        mid_idx = int(midpoint_idx)
        h, w = diff.shape

        can_partition = (
            "dist_px" in bands
            and self._partition_mode is not False
        )
        if can_partition:
            self._partition_mode = True
            r08 = bands["ring_0_8"]
            r832 = bands["ring_8_32"]
            r32 = bands["ring_gt32"]
            c16 = bands["cum_gt16"]
            c64 = bands["cum_gt64"]
            sub_masks = (
                ("sub_0_8", r08),
                ("sub_8_16", r832 & (~c16)),
                ("sub_16_32", r832 & c16),
                ("sub_32_64", r32 & (~c64)),
                ("sub_gt64", c64),
            )
            for sk, sm in sub_masks:
                cnt = int(sm.sum())
                if cnt > 0:
                    self._sub_denoms[sk] += cnt
                    self._sub_buckets[sk].append(np.ascontiguousarray(diff[sm], dtype=np.float32))
        else:
            self._switch_to_raw_mode()
            for k in self._KEYS:
                m = bands[k]
                cnt = int(m.sum())
                if cnt > 0:
                    self._raw_denoms[k] += cnt
                    self._raw_buckets[k].append(np.ascontiguousarray(diff[m], dtype=np.float32))

        m16 = bands["cum_gt16"]
        if bool(np.any(m16)):
            masked_d = np.where(m16, diff, -1.0)
            flat_idx = int(np.argmax(masked_d))
            local_max = float(masked_d.reshape(-1)[flat_idx])
            if local_max > self._best_diff:
                self._best_diff = local_max
                cy, cx = divmod(flat_idx, w)
                crop_s = min(256, h, w)
                y0 = max(0, min(h - crop_s, cy - crop_s // 2))
                x0 = max(0, min(w - crop_s, cx - crop_s // 2))
                self._max_crop = {
                    "midpoint_idx": mid_idx,
                    "peak_y": int(cy),
                    "peak_x": int(cx),
                    "y0": int(y0),
                    "x0": int(x0),
                    "crop_h": int(crop_s),
                    "crop_w": int(crop_s),
                    "max_abs_diff": local_max,
                }
        self._n_midpoints += 1

    def finalize(self, *, clear: bool = True) -> Dict[str, Any]:
        p99: Dict[str, Optional[float]] = {}
        denoms: Dict[str, int] = {}

        if self._partition_mode is not False:
            key_to_subs: Mapping[str, Tuple[str, ...]] = {
                "ring_0_8": ("sub_0_8",),
                "ring_8_32": ("sub_8_16", "sub_16_32"),
                "ring_gt32": ("sub_32_64", "sub_gt64"),
                "cum_gt16": ("sub_16_32", "sub_32_64", "sub_gt64"),
                "cum_gt32": ("sub_32_64", "sub_gt64"),
                "cum_gt64": ("sub_gt64",),
            }
            for k in self._KEYS:
                subs = key_to_subs[k]
                d_tot = sum(self._sub_denoms[sk] for sk in subs)
                denoms[k] = int(d_tot)
                if d_tot == 0:
                    p99[k] = None
                else:
                    parts = [arr for sk in subs for arr in self._sub_buckets[sk]]
                    vals = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)
                    p99[k] = float(np.percentile(vals, 99.0))
                    del vals
            if clear:
                for sk in self._SUB_KEYS:
                    self._sub_buckets[sk].clear()
                    self._sub_denoms[sk] = 0
        else:
            for k in self._KEYS:
                d_tot = int(self._raw_denoms[k])
                denoms[k] = d_tot
                if d_tot == 0:
                    p99[k] = None
                else:
                    parts = self._raw_buckets[k]
                    vals = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)
                    p99[k] = float(np.percentile(vals, 99.0))
                    del vals
                if clear:
                    self._raw_buckets[k].clear()
                    self._raw_denoms[k] = 0

        p99_gt16 = p99["cum_gt16"]
        alert = bool(p99_gt16 is not None and p99_gt16 > WF37_LEAKAGE_P99_ALERT_THRESH)
        return {
            "n_midpoints": self._n_midpoints,
            "p99": p99,
            "denoms": denoms,
            "p99_gt16": p99_gt16,
            "denom_gt16": denoms["cum_gt16"],
            "raw_p99_gt16_alert": alert,
            "max_diff_gt16_crop": self._max_crop,
        }


def compute_clip_leakage_p99(diff_records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Compute pre-encoding RGB [0,1] max-channel diff p99 across all non-cut midpoints of a clip,
    per outer ring (0-8, 8-32, >32) and cumulative (>16, >32, >64), plus max-diff >16px crop info.
    """
    acc = WF37LeakageAccumulator()
    for rec in diff_records:
        acc.update(int(rec["midpoint_idx"]), rec["diff_max_ch_hw"], rec["bands"])
    return acc.finalize(clear=True)


def render_fixed_scale_diff_heatmap_u8(
    pred_rgb: np.ndarray,
    l0_rgb: np.ndarray,
    vmax: float = WF37_HEATMAP_VMAX,
) -> np.ndarray:
    """Render deterministic fixed-scale RGB [0, 255] uint8 heatmap of max-channel |pred - L0|."""
    if isinstance(vmax, bool) or not math.isfinite(float(vmax)) or float(vmax) <= 0.0:
        raise ValueError(f"vmax wajib finite > 0, diterima: {vmax!r}")
    p = _validate_rgb_f32_hw3(pred_rgb, "pred_rgb")
    l0 = _validate_rgb_f32_hw3(l0_rgb, "l0_rgb")
    if p.shape != l0.shape:
        raise ValueError(f"Mismatch shape pred={p.shape} vs l0={l0.shape}")

    mag = np.max(np.abs(p - l0), axis=2).astype(np.float32)
    t = np.clip(mag / float(vmax), 0.0, 1.0)
    # Piecewise-linear Inferno-inspired fixed RGB LUT (0 -> black, 0.33 -> purple/red, 0.67 -> orange, 1.0 -> bright yellow)
    r = np.clip(t * 2.2, 0.0, 1.0)
    g = np.clip((t - 0.35) * 1.8, 0.0, 1.0)
    b = np.where(t < 0.45, np.clip(t * 1.6, 0.0, 0.72), np.clip((0.85 - t) * 1.8, 0.0, 0.72))
    hm = np.stack([r, g, b], axis=2)
    return np.clip(np.rint(hm * 255.0), 0.0, 255.0).astype(np.uint8)


def evaluate_wf37_screening(
    clip_reports: Sequence[Mapping[str, Any]],
    *,
    parity_ok: bool,
) -> Dict[str, Any]:
    """Evaluate aggregate WF #37 L3 raw screening decision (TECHNICAL_INVALID / STOP / INCONCLUSIVE / AWAITING_WEIWEI_BLIND_REVIEW)."""
    if not bool(parity_ok):
        return {
            "decision": "TECHNICAL_INVALID",
            "reasons": ["pre_render_zero_selector_parity_failed"],
            "n_clips": len(clip_reports),
            "n_nonzero_damaged_strict": 0,
            "raw_p99_alerts": [],
        }

    reasons: List[str] = []
    has_regression = False
    has_missing_mandatory_guard = False
    n_nonzero_dmg = 0
    raw_p99_alerts: List[str] = []

    for rep in clip_reports:
        cid = str(rep.get("clip_id", "unknown"))
        if int(rep.get("evaluable_gt_count", 0)) <= 0:
            has_missing_mandatory_guard = True
            reasons.append(f"{cid}:no_evaluable_gt_triplet")
        else:
            if bool(rep.get("nonzero_damaged_strict_inj", False)):
                n_nonzero_dmg += 1
            guards = rep.get("guards", {})
            for gname in ("total_clean", "ring_0_8", "ring_8_32"):
                g = guards.get(gname, {})
                measured = bool(g.get("measured", int(g.get("clean_denom", 0)) > 0))
                if not measured or int(g.get("clean_denom", 0)) == 0:
                    has_missing_mandatory_guard = True
                    reasons.append(f"{cid}:{gname}_empty_denom_NA")
                elif g.get("passed") is False or bool(g.get("regression", False)):
                    has_regression = True
                    reasons.append(f"{cid}:{gname}_regression")
            dmg = rep.get("damaged_strict", {})
            if dmg.get("denom", 0) > 0 and (dmg.get("cov") is not None) and float(dmg["cov"]) >= WF37_LOW_COVERAGE_THRESH:
                nrec = dmg.get("net_rec20")
                if nrec is not None and float(nrec) < 0.0:
                    has_regression = True
                    reasons.append(f"{cid}:damaged_strict_net_rec20_negative")

        lk = rep.get("leakage", {})
        if lk.get("p99_gt16") is not None and float(lk["p99_gt16"]) > WF37_LEAKAGE_P99_ALERT_THRESH:
            raw_p99_alerts.append(cid)

    if has_regression:
        decision = "STOP"
    elif n_nonzero_dmg < 2 or has_missing_mandatory_guard:
        decision = "INCONCLUSIVE"
        if n_nonzero_dmg < 2:
            reasons.append(f"nonzero_damaged_strict_clips={n_nonzero_dmg}<2")
    else:
        decision = "AWAITING_WEIWEI_BLIND_REVIEW"

    return {
        "decision": decision,
        "reasons": reasons,
        "n_clips": len(clip_reports),
        "n_nonzero_damaged_strict": n_nonzero_dmg,
        "raw_p99_alerts": raw_p99_alerts,
    }
