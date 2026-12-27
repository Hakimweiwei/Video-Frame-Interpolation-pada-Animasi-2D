"""
scripts/precheck_v3/metrics_g1_v3.py — Paket 25B (WF #25 Rev 2, Leticia):
Metrik Pra-Uji #0 & Kalibrasi Gerbang G1 Baru tanpa formula lama yang cacat
(tanpa formula titik-tengah linier dan tanpa ambang saturasi absolut).

Invarian kunci:
  - `torch_on_import=False`: tidak mengimpor `torch` saat modul diimpor.
  - `0` statement `assert` produksi (memakai `ValueError`/`TypeError` eksplisit).
  - Fail-closed terhadap `NaN`/`Inf` pada metrik sampel, agregasi bootstrap klaster
    level `clip_id`, maupun evaluasi kelulusan G1.
  - `pred == gt` menjamin `compute_spatial_lpips_map == 0.0`,
    `compute_temporal_edge_err_vs_gt == 0.0`, `line_f1_1px == 1.0`,
    `line_f1_2px == 1.0`, dan `line_thickness_err_px == 0.0`.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

try:
    from scipy.ndimage import distance_transform_edt as _scipy_edt  # type: ignore[import-not-found]
except Exception:
    _scipy_edt = None

try:
    from scripts.diag_rife_anime_anatomy import (
        D0_CATEGORIES as _DIAG_D0_CATEGORIES,
        build_halo_and_far_bg_masks as _diag_build_halo_and_far_bg_masks,
    )
except Exception:
    _DIAG_D0_CATEGORIES = (
        "hard_cut_or_held",
        "one_sided_valid_source",
        "both_sides_failed_no_raft_match",
        "unknown_fb_inconsistent",
        "straight_non_midpoint",
        "straight_near_midpoint_rife_miss",
        "curved_or_pose",
        "no_matching_source",
    )
    _diag_build_halo_and_far_bg_masks = None


# ----------------------------------------------------------------------------- Konstanta Terkunci

DAMAGED_LPIPS_THRESH: float = 0.35
RECOVERED_REL_DROP: float = 0.20
HALO_RING_MIN_PX: int = 8
HALO_RING_MAX_PX: int = 32
CHAR_ALPHA_THRESH: float = 0.5
DEFAULT_BOOTSTRAP_B: int = 2000

D0_CATEGORY_NAMES: Tuple[str, ...] = tuple(_DIAG_D0_CATEGORIES)

DEFAULT_G1_CALIBRATION_THRESHOLDS: Dict[str, float] = {
    "max_temporal_edge_err_vs_gt": 0.035,
    "min_line_f1_1px": 0.80,
    "max_line_thickness_err_px": 0.65,
    "max_halo_ring_8_32px_lpips": 0.12,
    "max_lpips_all_pred": 0.12,
}


# ----------------------------------------------------------------------------- Validasi & Primitif NumPy

def _as_rgb_f32(img: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"{name} wajib berbentuk (H, W, 3), diterima: {tuple(arr.shape)}")
    if arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"{name} tidak boleh kosong: {tuple(arr.shape)}")
    return arr


def _assert_same_hw(arrays: Sequence[Tuple[str, np.ndarray]]) -> Tuple[int, int]:
    if not arrays:
        raise ValueError("Daftar array tidak boleh kosong.")
    first_name, first_arr = arrays[0]
    ref_hw = (int(first_arr.shape[0]), int(first_arr.shape[1]))
    for nm, arr in arrays[1:]:
        hw = (int(arr.shape[0]), int(arr.shape[1]))
        if hw != ref_hw:
            raise ValueError(
                f"Dimensi spasial {nm}={hw} tidak cocok dengan {first_name}={ref_hw}."
            )
    return ref_hw


def _as_bool_mask_2d(mask: np.ndarray, name: str, expected_hw: Tuple[int, int]) -> np.ndarray:
    arr = np.asarray(mask, dtype=bool)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    if arr.ndim != 2:
        raise ValueError(f"{name} wajib berbentuk (H, W), diterima: {tuple(arr.shape)}")
    if (int(arr.shape[0]), int(arr.shape[1])) != expected_hw:
        raise ValueError(
            f"Dimensi {name}={tuple(arr.shape)} tidak cocok dengan expected_hw={expected_hw}."
        )
    return arr


def _as_scalar_map_2d(arr: np.ndarray, name: str, expected_hw: Tuple[int, int]) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 4 and a.shape[0] == 1 and a.shape[1] == 1:
        a = a[0, 0]
    elif a.ndim == 3 and a.shape[0] == 1:
        a = a[0]
    elif a.ndim == 3 and a.shape[2] == 1:
        a = a[:, :, 0]
    if a.ndim != 2:
        raise ValueError(f"{name} wajib berbentuk (H, W), diterima: {tuple(a.shape)}")
    if (int(a.shape[0]), int(a.shape[1])) != expected_hw:
        raise ValueError(
            f"Dimensi {name}={tuple(a.shape)} tidak cocok dengan expected_hw={expected_hw}."
        )
    return a


def _rgb_to_luma(rgb: np.ndarray) -> np.ndarray:
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)


def _sobel_mag_from_luma(gray: np.ndarray) -> np.ndarray:
    """Magnitudo gradien Sobel ternormalisasi (/4.0) pada citra luma float32."""
    p = np.pad(gray.astype(np.float64), 1, mode="edge")
    gx = (p[:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:]) - (
        p[:-2, :-2] + 2.0 * p[1:-1, :-2] + p[2:, :-2]
    )
    gy = (p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]) - (
        p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:]
    )
    mag = np.sqrt(gx * gx + gy * gy) * 0.25
    return mag.astype(np.float32)


def _box_mean_2d(arr: np.ndarray, radius: int) -> np.ndarray:
    """Rata-rata box filter O(H*W) murni NumPy dengan edge padding."""
    r = int(radius)
    if r <= 0:
        return np.asarray(arr, dtype=np.float32)
    a64 = np.asarray(arr, dtype=np.float64)
    h, w = a64.shape
    pad = np.pad(a64, ((r, r), (r, r)), mode="edge")
    ii = np.pad(pad, ((1, 0), (1, 0)), mode="constant", constant_values=0.0).cumsum(axis=0).cumsum(axis=1)
    win = 2 * r + 1
    s = ii[win : win + h, win : win + w] - ii[:h, win : win + w] - ii[win : win + h, :w] + ii[:h, :w]
    return (s / float(win * win)).astype(np.float32)


def _binary_dilate_box(mask: np.ndarray, radius: int) -> np.ndarray:
    """Dilasi biner O(H*W) murni NumPy memakai integral image."""
    m = np.asarray(mask, dtype=np.int32)
    r = int(radius)
    if r <= 0:
        return m.astype(bool)
    h, w = m.shape
    pad = np.pad(m, ((r, r), (r, r)), mode="constant", constant_values=0)
    ii = np.pad(pad, ((1, 0), (1, 0)), mode="constant", constant_values=0).cumsum(axis=0).cumsum(axis=1)
    win = 2 * r + 1
    s = ii[win : win + h, win : win + w] - ii[:h, win : win + w] - ii[win : win + h, :w] + ii[:h, :w]
    return s > 0


def _edt_1d_parabola(f: np.ndarray) -> np.ndarray:
    """Transformasi jarak kuadrat 1D eksak Felzenszwalb-Huttenlocher (vektor sepanjang sumbu 0)."""
    n, m = f.shape
    out = np.empty_like(f, dtype=np.float64)
    idx = np.arange(n, dtype=np.float64)
    # Untuk setiap kolom (digunakan hanya sebagai fallback bila SciPy tidak tersedia)
    for col in range(m):
        fc = f[:, col]
        v = np.empty(n, dtype=np.int32)
        z = np.empty(n + 1, dtype=np.float64)
        k = 0
        v[0] = 0
        z[0] = -math.inf
        z[1] = math.inf
        for q in range(1, n):
            fq = fc[q]
            if math.isinf(fq):
                continue
            while True:
                vk = v[k]
                fvk = fc[vk]
                if math.isinf(fvk):
                    s = -math.inf
                else:
                    s = ((fq + q * q) - (fvk + vk * vk)) / (2.0 * (q - vk))
                if s <= z[k]:
                    k -= 1
                    if k < 0:
                        k = 0
                        break
                else:
                    break
            if k == 0 and math.isinf(fc[v[0]]):
                v[0] = q
                z[0] = -math.inf
                z[1] = math.inf
            else:
                k += 1
                v[k] = q
                z[k] = s
                z[k + 1] = math.inf
        k = 0
        for q in range(n):
            while z[k + 1] < q:
                k += 1
            vk = v[k]
            if math.isinf(fc[vk]):
                out[q, col] = math.inf
            else:
                dq = float(q - vk)
                out[q, col] = dq * dq + fc[vk]
    return out


def _distance_transform_edt_numpy(mask_nonzero: np.ndarray) -> np.ndarray:
    """Fallback Euclidean Distance Transform eksak murni NumPy (jarak dari True ke False terdekat)."""
    m = np.asarray(mask_nonzero, dtype=bool)
    if not np.any(~m):
        return np.full(m.shape, np.inf, dtype=np.float32)
    if not np.any(m):
        return np.zeros(m.shape, dtype=np.float32)
    f = np.where(m, np.inf, 0.0).astype(np.float64)
    d1 = _edt_1d_parabola(f)
    d2 = _edt_1d_parabola(d1.T).T
    return np.sqrt(np.maximum(d2, 0.0)).astype(np.float32)


def _distance_transform_edt(mask_nonzero: np.ndarray, *, force_numpy: bool = False) -> np.ndarray:
    """Hitung jarak Euclidean dari setiap piksel True ke piksel False terdekat."""
    m = np.asarray(mask_nonzero, dtype=bool)
    if not np.any(~m):
        return np.full(m.shape, np.inf, dtype=np.float32)
    if not np.any(m):
        return np.zeros(m.shape, dtype=np.float32)
    if (not force_numpy) and (_scipy_edt is not None):
        return np.asarray(_scipy_edt(m), dtype=np.float32)
    return _distance_transform_edt_numpy(m)


# ----------------------------------------------------------------------------- 1. Peta LPIPS Spasial

def compute_spatial_lpips_map(
    pred: np.ndarray,
    gt: np.ndarray,
    lpips_spatial_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
) -> np.ndarray:
    """
    Hitung peta LPIPS spasial `(H, W)` float32.
    - Jika `lpips_spatial_fn` diberikan, panggil langsung dan validasi shape `(H, W)` float32.
    - Jika `None` (CPU/mock), hitung proksi perseptual multi-skala deterministik (L1 RGB + L1 Sobel)
      dengan invarian ketat `pred == gt => seluruh piksel == 0.0`.
    """
    p = _as_rgb_f32(pred, "pred")
    g = _as_rgb_f32(gt, "gt")
    hw = _assert_same_hw([("pred", p), ("gt", g)])

    if lpips_spatial_fn is not None:
        raw = lpips_spatial_fn(p, g)
        return _as_scalar_map_2d(raw, "lpips_spatial_fn(pred, gt)", hw)

    if (not np.all(np.isfinite(p))) or (not np.all(np.isfinite(g))):
        return np.full(hw, np.nan, dtype=np.float32)

    if np.array_equal(p, g):
        return np.zeros(hw, dtype=np.float32)

    diff_rgb = np.mean(np.abs(p - g), axis=-1).astype(np.float32)
    e_p = _sobel_mag_from_luma(_rgb_to_luma(p))
    e_g = _sobel_mag_from_luma(_rgb_to_luma(g))
    diff_edge = np.abs(e_p - e_g).astype(np.float32)

    ms_rgb = (
        0.45 * _box_mean_2d(diff_rgb, 1)
        + 0.35 * _box_mean_2d(diff_rgb, 3)
        + 0.20 * _box_mean_2d(diff_rgb, 7)
    )
    ms_edge = (
        0.45 * _box_mean_2d(diff_edge, 1)
        + 0.35 * _box_mean_2d(diff_edge, 3)
        + 0.20 * _box_mean_2d(diff_edge, 7)
    )
    proxy = 1.15 * ms_rgb + 1.35 * ms_edge
    return np.maximum(proxy, 0.0).astype(np.float32)


# ----------------------------------------------------------------------------- 2. Galat Tepi Temporal vs GT

def compute_temporal_edge_err_vs_gt(
    pred: np.ndarray,
    gt: np.ndarray,
    img_a: np.ndarray,
    img_c: np.ndarray,
) -> float:
    """
    Mengukur konsistensi tepi & perubahan temporal terhadap GT sebenarnya (bukan titik tengah linier).
    Kombinasi:
      1. L1 langsung magnitudo tepi Sobel: `|E(pred) - E(gt)|`
      2. L1 perbedaan magnitudo perubahan tepi antarframe `A->B` dan `B->C` terhadap GT:
         `||E(pred) - E(A)| - |E(gt) - E(A)||` dan `||E(C) - E(pred)| - |E(C) - E(gt)||`
      3. L1 perbedaan magnitudo perubahan luma antarframe `A->B` dan `B->C` terhadap GT
         (menangkap kedipan luminansi/kontras bahkan pada area cel datar).
    Invarian keras: `pred == gt => 0.0` persis untuk segala gerak non-linear.
    """
    p = _as_rgb_f32(pred, "pred")
    g = _as_rgb_f32(gt, "gt")
    a = _as_rgb_f32(img_a, "img_a")
    c = _as_rgb_f32(img_c, "img_c")
    _assert_same_hw([("pred", p), ("gt", g), ("img_a", a), ("img_c", c)])

    if not (
        np.all(np.isfinite(p))
        and np.all(np.isfinite(g))
        and np.all(np.isfinite(a))
        and np.all(np.isfinite(c))
    ):
        return float("nan")

    if np.array_equal(p, g):
        return 0.0

    y_p = _rgb_to_luma(p)
    y_g = _rgb_to_luma(g)
    y_a = _rgb_to_luma(a)
    y_c = _rgb_to_luma(c)

    e_p = _sobel_mag_from_luma(y_p)
    e_g = _sobel_mag_from_luma(y_g)
    e_a = _sobel_mag_from_luma(y_a)
    e_c = _sobel_mag_from_luma(y_c)

    direct_edge = np.abs(e_p - e_g)
    temp_edge_ab = np.abs(np.abs(e_p - e_a) - np.abs(e_g - e_a))
    temp_edge_bc = np.abs(np.abs(e_c - e_p) - np.abs(e_c - e_g))
    temp_luma_ab = np.abs(np.abs(y_p - y_a) - np.abs(y_g - y_a))
    temp_luma_bc = np.abs(np.abs(y_c - y_p) - np.abs(y_c - y_g))

    score_map = (
        0.45 * direct_edge
        + 0.25 * (0.5 * (temp_edge_ab + temp_edge_bc))
        + 0.30 * (0.5 * (temp_luma_ab + temp_luma_bc))
    )
    return float(np.mean(score_map, dtype=np.float64))


# ----------------------------------------------------------------------------- 3. Metrik Line-Art & Ketebalan Garis

def _extract_anime_line_mask(rgb: np.ndarray) -> np.ndarray:
    """
    Ekstraksi peta garis tipis anime deterministik berbasis dark-ridge lokal:
    piksel yang nyata lebih gelap daripada rata-rata lingkungan 11x11 (garis tinta gelap
    pada cel anime) tanpa merembes ke piksel cel terang di sampingnya.
    """
    gray = _rgb_to_luma(rgb)
    local_bg = _box_mean_2d(gray, radius=5)
    dark_ridge = local_bg - gray
    return (dark_ridge >= 0.14) & (gray <= 0.72)


def _estimate_local_line_width_map(line_mask: np.ndarray, max_width: int = 15) -> np.ndarray:
    """
    Estimasi ketebalan garis lokal (satuan piksel) pada setiap piksel garis `True`
    menggunakan panjang lintasan (*run-length*) minimum pada 4 arah (H, V, diag1, diag2).
    Membedakan tepat garis 1 px, 2 px, 3 px, 4 px, dst. (mengatasi batas grid EDT 1px vs 2px).
    """
    m = np.asarray(line_mask, dtype=bool)
    h, w = m.shape
    if not np.any(m):
        return np.zeros((h, w), dtype=np.float32)

    cap = max(1, int(max_width))
    dirs: Tuple[Tuple[int, int, float], ...] = (
        (0, 1, 1.0),
        (1, 0, 1.0),
        (1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)),
    )
    min_run = np.full((h, w), float(cap), dtype=np.float32)

    for dy, dx, step_scale in dirs:
        pos_steps = np.zeros((h, w), dtype=np.int32)
        neg_steps = np.zeros((h, w), dtype=np.int32)
        alive_p = m.copy()
        alive_n = m.copy()

        for k in range(1, cap):
            # Arah + (dy, dx)
            if np.any(alive_p):
                shifted_p = np.zeros((h, w), dtype=bool)
                sy = dy * k
                sx = dx * k
                src_y0 = max(0, sy)
                src_y1 = min(h, h + sy)
                dst_y0 = max(0, -sy)
                dst_y1 = min(h, h - sy)
                src_x0 = max(0, sx)
                src_x1 = min(w, w + sx)
                dst_x0 = max(0, -sx)
                dst_x1 = min(w, w - sx)
                if src_y1 > src_y0 and src_x1 > src_x0:
                    shifted_p[dst_y0:dst_y1, dst_x0:dst_x1] = m[src_y0:src_y1, src_x0:src_x1]
                alive_p &= shifted_p
                pos_steps += alive_p.astype(np.int32)

            # Arah - (dy, dx)
            if np.any(alive_n):
                shifted_n = np.zeros((h, w), dtype=bool)
                sy = -dy * k
                sx = -dx * k
                src_y0 = max(0, sy)
                src_y1 = min(h, h + sy)
                dst_y0 = max(0, -sy)
                dst_y1 = min(h, h - sy)
                src_x0 = max(0, sx)
                src_x1 = min(w, w + sx)
                dst_x0 = max(0, -sx)
                dst_x1 = min(w, w - sx)
                if src_y1 > src_y0 and src_x1 > src_x0:
                    shifted_n[dst_y0:dst_y1, dst_x0:dst_x1] = m[src_y0:src_y1, src_x0:src_x1]
                alive_n &= shifted_n
                neg_steps += alive_n.astype(np.int32)

            if (not np.any(alive_p)) and (not np.any(alive_n)):
                break

        run_len = (1.0 + (pos_steps + neg_steps).astype(np.float32)) * float(step_scale)
        min_run = np.minimum(min_run, run_len)

    return np.where(m, min_run, 0.0).astype(np.float32)


def compute_line_art_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    *,
    tol_px: Tuple[int, ...] = (1, 2),
) -> Dict[str, float]:
    """
    Hitung recall, precision, F1 line-art pada toleransi `tol_px` (wajib mencakup 1 & 2 px)
    serta `line_thickness_err_px` dan `gt_line_px_count`.
    Invarian keras: `pred == gt => recall=1.0, precision=1.0, f1=1.0, line_thickness_err_px=0.0`.
    """
    p = _as_rgb_f32(pred, "pred")
    g = _as_rgb_f32(gt, "gt")
    _assert_same_hw([("pred", p), ("gt", g)])

    tols = tuple(sorted(set([int(t) for t in tol_px] + [1, 2])))
    if any(t < 0 for t in tols):
        raise ValueError(f"tol_px wajib bilangan bulat >= 0, diterima: {tol_px}")

    if (not np.all(np.isfinite(p))) or (not np.all(np.isfinite(g))):
        out_nan: Dict[str, float] = {}
        for t in tols:
            out_nan[f"line_recall_{t}px"] = float("nan")
            out_nan[f"line_precision_{t}px"] = float("nan")
            out_nan[f"line_f1_{t}px"] = float("nan")
        out_nan["line_thickness_err_px"] = float("nan")
        out_nan["gt_line_px_count"] = 0
        return out_nan

    gt_line = _extract_anime_line_mask(g)
    pred_line = _extract_anime_line_mask(p)
    gt_cnt = int(gt_line.sum())
    pred_cnt = int(pred_line.sum())

    if np.array_equal(p, g):
        out_id: Dict[str, float] = {}
        for t in tols:
            out_id[f"line_recall_{t}px"] = 1.0
            out_id[f"line_precision_{t}px"] = 1.0
            out_id[f"line_f1_{t}px"] = 1.0
        out_id["line_thickness_err_px"] = 0.0
        out_id["gt_line_px_count"] = gt_cnt
        return out_id

    out: Dict[str, float] = {}
    if gt_cnt == 0 and pred_cnt == 0:
        for t in tols:
            out[f"line_recall_{t}px"] = 1.0
            out[f"line_precision_{t}px"] = 1.0
            out[f"line_f1_{t}px"] = 1.0
        out["line_thickness_err_px"] = 0.0
        out["gt_line_px_count"] = 0
        return out

    if gt_cnt == 0 and pred_cnt > 0:
        w_pred = _estimate_local_line_width_map(pred_line)
        for t in tols:
            out[f"line_recall_{t}px"] = 1.0
            out[f"line_precision_{t}px"] = 0.0
            out[f"line_f1_{t}px"] = 0.0
        out["line_thickness_err_px"] = float(np.mean(w_pred[pred_line], dtype=np.float64))
        out["gt_line_px_count"] = 0
        return out

    if gt_cnt > 0 and pred_cnt == 0:
        w_gt = _estimate_local_line_width_map(gt_line)
        for t in tols:
            out[f"line_recall_{t}px"] = 0.0
            out[f"line_precision_{t}px"] = 0.0
            out[f"line_f1_{t}px"] = 0.0
        out["line_thickness_err_px"] = float(np.mean(w_gt[gt_line], dtype=np.float64))
        out["gt_line_px_count"] = gt_cnt
        return out

    dist_to_pred = _distance_transform_edt(~pred_line)
    dist_to_gt = _distance_transform_edt(~gt_line)

    d_gt_to_pred = dist_to_pred[gt_line]
    d_pred_to_gt = dist_to_gt[pred_line]

    for t in tols:
        tf = float(t)
        rec = float(np.mean(d_gt_to_pred <= tf, dtype=np.float64))
        prec = float(np.mean(d_pred_to_gt <= tf, dtype=np.float64))
        f1 = (2.0 * rec * prec / (rec + prec)) if (rec + prec) > 0.0 else 0.0
        out[f"line_recall_{t}px"] = rec
        out[f"line_precision_{t}px"] = prec
        out[f"line_f1_{t}px"] = float(f1)

    w_gt = _estimate_local_line_width_map(gt_line)
    w_pred = _estimate_local_line_width_map(pred_line)

    gt_mean_w = float(np.mean(w_gt[gt_line], dtype=np.float64))
    pred_mean_w = float(np.mean(w_pred[pred_line], dtype=np.float64))
    mean_diff = abs(pred_mean_w - gt_mean_w)

    # Galat ketebalan lokal pada piksel garis yang tumpang tindih / dekat (<=2px)
    overlap = gt_line & pred_line
    if np.any(overlap):
        local_diff = float(np.mean(np.abs(w_pred[overlap] - w_gt[overlap]), dtype=np.float64))
        thickness_err = 0.5 * mean_diff + 0.5 * local_diff
    else:
        # Tidak ada piksel garis tumpang tindih sama sekali -> penalti minimal sebesar ketebalan GT
        thickness_err = max(mean_diff, gt_mean_w)

    out["line_thickness_err_px"] = float(thickness_err)
    out["gt_line_px_count"] = gt_cnt
    return out


# ----------------------------------------------------------------------------- 4. Cincin Halo 8-32 px LPIPS

def build_halo_ring_mask(
    alpha_mask: np.ndarray,
    *,
    min_px: int = HALO_RING_MIN_PX,
    max_px: int = HALO_RING_MAX_PX,
    char_thresh: float = CHAR_ALPHA_THRESH,
    valid_region_mask: Optional[np.ndarray] = None,
    has_alpha: bool = True,
) -> np.ndarray:
    """
    Bangun masker biner cincin halo `min_px..max_px` di luar `alpha_mask`.
    - Jika `not has_alpha`: kembalikan masker kosong (seluruhnya `False`).
    - Jika `valid_region_mask` diberikan: iris cincin halo dengan `valid_region_mask`
      agar halo hanya dihitung di dalam area crop yang alpha-nya diketahui.
    """
    arr = np.asarray(alpha_mask, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    if arr.ndim != 2:
        raise ValueError(f"alpha_mask wajib berbentuk (H, W), diterima: {tuple(arr.shape)}")
    hw = (int(arr.shape[0]), int(arr.shape[1]))
    if int(min_px) < 0 or int(max_px) <= int(min_px):
        raise ValueError(f"Syarat 0 <= min_px < max_px dilanggar: min_px={min_px}, max_px={max_px}")

    vrm: Optional[np.ndarray] = None
    if valid_region_mask is not None:
        vrm = _as_bool_mask_2d(valid_region_mask, "valid_region_mask", hw)

    if not bool(has_alpha):
        return np.zeros(hw, dtype=bool)

    if _diag_build_halo_and_far_bg_masks is not None:
        _, halo_ring, _ = _diag_build_halo_and_far_bg_masks(
            arr,
            char_thresh=float(char_thresh),
            ring_min_px=int(min_px),
            ring_max_px=int(max_px),
        )
        ring = np.asarray(halo_ring, dtype=bool)
    else:
        char_mask = arr >= float(char_thresh)
        inner = _binary_dilate_box(char_mask, int(min_px))
        outer = _binary_dilate_box(char_mask, int(max_px))
        ring = (outer & (~inner)).astype(bool)

    if vrm is not None:
        ring = (ring & vrm).astype(bool)
    return ring


def compute_halo_ring_lpips(
    pred: np.ndarray,
    gt: np.ndarray,
    alpha_mask: np.ndarray,
    *,
    lpips_spatial_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    lpips_map: Optional[np.ndarray] = None,
    min_px: int = HALO_RING_MIN_PX,
    max_px: int = HALO_RING_MAX_PX,
    strict_empty_nan: bool = True,
    valid_region_mask: Optional[np.ndarray] = None,
    has_alpha: bool = True,
) -> float:
    """
    Hitung rata-rata LPIPS spasial pada cincin halo `min_px..max_px` di luar `alpha_mask`.
    - Jika `not has_alpha`: selalu mengembalikan `nan`.
    - Jika `valid_region_mask` diberikan: cincin diiris ke dalam area valid tersebut.
    - Jika cincin kosong: mengembalikan `nan` saat `strict_empty_nan=True`, atau `0.0` saat `False`.
    """
    p = _as_rgb_f32(pred, "pred")
    g = _as_rgb_f32(gt, "gt")
    hw = _assert_same_hw([("pred", p), ("gt", g)])
    halo_ring = build_halo_ring_mask(
        alpha_mask,
        min_px=int(min_px),
        max_px=int(max_px),
        valid_region_mask=valid_region_mask,
        has_alpha=bool(has_alpha),
    )
    if halo_ring.shape != hw:
        raise ValueError(f"Dimensi alpha_mask={halo_ring.shape} tidak cocok dengan citra={hw}.")

    if not bool(has_alpha):
        return float("nan")

    if not np.any(halo_ring):
        return float("nan") if strict_empty_nan else 0.0

    lmap = (
        _as_scalar_map_2d(lpips_map, "lpips_map", hw)
        if lpips_map is not None
        else compute_spatial_lpips_map(p, g, lpips_spatial_fn=lpips_spatial_fn)
    )
    vals = lmap[halo_ring]
    if not np.all(np.isfinite(vals)):
        return float("nan")
    return float(np.mean(vals, dtype=np.float64))


# ----------------------------------------------------------------------------- 5. Metrik Sampel Lengkap

def compute_sample_metrics(
    pred: np.ndarray,
    base: np.ndarray,
    gt: np.ndarray,
    img_a: np.ndarray,
    img_c: np.ndarray,
    damaged_mask: np.ndarray,
    flow_miss_mask: np.ndarray,
    alpha_mask: np.ndarray,
    *,
    d0_cat_map: Optional[np.ndarray] = None,
    lpips_spatial_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    base_lpips_map: Optional[np.ndarray] = None,
    pred_lpips_map: Optional[np.ndarray] = None,
    valid_region_mask: Optional[np.ndarray] = None,
    has_alpha: bool = True,
) -> Dict[str, Any]:
    """
    Hitung seluruh metrik sampel Pra-Uji #0 & G1 baru.
    - Penyebut utama terkunci `recovery_all_damaged` = seluruh `damaged_mask`.
    - `d0_cat_map` mengikuti konvensi `diag_rife_anime_anatomy.classify_d0_exclusive`:
      `0` = clean, `1..8` = `D0_CATEGORY_NAMES[0..7]`.
    - Fail-closed: nilai `NaN`/`Inf` pada peta LPIPS di area terkait dipropagasi sebagai `nan`.
    """
    p = _as_rgb_f32(pred, "pred")
    b = _as_rgb_f32(base, "base")
    g = _as_rgb_f32(gt, "gt")
    a = _as_rgb_f32(img_a, "img_a")
    c = _as_rgb_f32(img_c, "img_c")
    hw = _assert_same_hw([("pred", p), ("base", b), ("gt", g), ("img_a", a), ("img_c", c)])

    damaged = _as_bool_mask_2d(damaged_mask, "damaged_mask", hw)
    flow_miss = _as_bool_mask_2d(flow_miss_mask, "flow_miss_mask", hw)
    clean = ~damaged

    base_lp = (
        _as_scalar_map_2d(base_lpips_map, "base_lpips_map", hw)
        if base_lpips_map is not None
        else compute_spatial_lpips_map(b, g, lpips_spatial_fn=lpips_spatial_fn)
    )
    pred_lp = (
        _as_scalar_map_2d(pred_lpips_map, "pred_lpips_map", hw)
        if pred_lpips_map is not None
        else compute_spatial_lpips_map(p, g, lpips_spatial_fn=lpips_spatial_fn)
    )

    denom = np.maximum(base_lp, 1e-6)
    rel_drop = (base_lp - pred_lp) / denom
    rel_inc = (pred_lp - base_lp) / denom

    # 1) Recovery pada seluruh damaged_mask (penyebut utama terkunci)
    n_damaged = int(damaged.sum())
    if n_damaged == 0:
        n_recovered_damaged = 0
        recovery_all_damaged = float("nan")
        rec_mask = np.zeros(hw, dtype=bool)
    elif (not np.all(np.isfinite(base_lp[damaged]))) or (not np.all(np.isfinite(pred_lp[damaged]))):
        n_recovered_damaged = 0
        recovery_all_damaged = float("nan")
        rec_mask = np.zeros(hw, dtype=bool)
    else:
        rec_mask = damaged & (rel_drop >= RECOVERED_REL_DROP)
        n_recovered_damaged = int(rec_mask.sum())
        recovery_all_damaged = float(n_recovered_damaged / float(n_damaged))

    # 2) Net flow-miss recovery (improved - worsened) / n_flow_miss
    n_flow_miss = int(flow_miss.sum())
    if n_flow_miss == 0:
        n_improved_fm = 0
        n_worsened_fm = 0
        net_flow_miss_recovery = float("nan")
    elif (not np.all(np.isfinite(base_lp[flow_miss]))) or (not np.all(np.isfinite(pred_lp[flow_miss]))):
        n_improved_fm = 0
        n_worsened_fm = 0
        net_flow_miss_recovery = float("nan")
    else:
        n_improved_fm = int((flow_miss & (rel_drop >= RECOVERED_REL_DROP)).sum())
        n_worsened_fm = int((flow_miss & (rel_inc >= RECOVERED_REL_DROP)).sum())
        net_flow_miss_recovery = float((n_improved_fm - n_worsened_fm) / float(n_flow_miss))

    # 3) Area bersih (~damaged_mask)
    n_clean = int(clean.sum())
    if n_clean == 0 or (not np.all(np.isfinite(base_lp[clean]))) or (not np.all(np.isfinite(pred_lp[clean]))):
        delta_lpips_clean = float("nan")
    else:
        delta_lpips_clean = float(np.mean(pred_lp[clean] - base_lp[clean], dtype=np.float64))

    # 4) Keseluruhan citra
    if np.all(np.isfinite(pred_lp)) and np.all(np.isfinite(base_lp)):
        lpips_all_pred = float(np.mean(pred_lp, dtype=np.float64))
        lpips_all_base = float(np.mean(base_lp, dtype=np.float64))
        delta_lpips_all = float(lpips_all_pred - lpips_all_base)
    else:
        lpips_all_pred = float("nan") if not np.all(np.isfinite(pred_lp)) else float(np.mean(pred_lp, dtype=np.float64))
        lpips_all_base = float("nan") if not np.all(np.isfinite(base_lp)) else float(np.mean(base_lp, dtype=np.float64))
        delta_lpips_all = float("nan")

    # 5) Temporal edge error vs GT & Line-art metrics
    temporal_edge_err = compute_temporal_edge_err_vs_gt(p, g, a, c)
    line_art = compute_line_art_metrics(p, g)

    # 6) Cincin halo 8-32 px (mendukung valid_region_mask & has_alpha=False)
    halo_ring = build_halo_ring_mask(
        alpha_mask,
        min_px=HALO_RING_MIN_PX,
        max_px=HALO_RING_MAX_PX,
        valid_region_mask=valid_region_mask,
        has_alpha=bool(has_alpha),
    )
    if halo_ring.shape != hw:
        raise ValueError(f"Dimensi alpha_mask={halo_ring.shape} tidak cocok dengan citra={hw}.")
    if not bool(has_alpha):
        halo_ring_px_count = 0
        halo_available = False
        halo_ring_lpips = float("nan")
    else:
        halo_ring_px_count = int(halo_ring.sum())
        halo_available = bool(halo_ring_px_count > 0)
        halo_ring_lpips = compute_halo_ring_lpips(
            p,
            g,
            alpha_mask,
            lpips_map=pred_lp,
            min_px=HALO_RING_MIN_PX,
            max_px=HALO_RING_MAX_PX,
            strict_empty_nan=True,
            valid_region_mask=valid_region_mask,
            has_alpha=True,
        )

    # 7) Breakdown kategori D0 (kode 1..8 -> D0_CATEGORY_NAMES[0..7])
    d0_breakdown: Dict[str, Dict[str, Any]] = {}
    d0_arr: Optional[np.ndarray] = None
    if d0_cat_map is not None:
        d0_arr = np.asarray(d0_cat_map, dtype=np.int32)
        if d0_arr.ndim == 3 and d0_arr.shape[2] == 1:
            d0_arr = d0_arr[:, :, 0]
        if d0_arr.shape != hw:
            raise ValueError(f"Dimensi d0_cat_map={tuple(d0_arr.shape)} tidak cocok dengan citra={hw}.")

    for idx, cat_name in enumerate(D0_CATEGORY_NAMES):
        if d0_arr is None:
            d0_breakdown[cat_name] = {
                "n_px": 0,
                "n_damaged": 0,
                "n_recovered": 0,
                "recovery_rate": float("nan"),
                "delta_lpips": float("nan"),
            }
            continue
        code = idx + 1
        cm = d0_arr == code
        c_n_px = int(cm.sum())
        c_dmg_mask = cm & damaged
        c_n_dmg = int(c_dmg_mask.sum())
        if c_n_dmg > 0 and np.all(np.isfinite(base_lp[c_dmg_mask])) and np.all(np.isfinite(pred_lp[c_dmg_mask])):
            c_n_rec = int((c_dmg_mask & rec_mask).sum())
            c_rec_rate = float(c_n_rec / float(c_n_dmg))
        else:
            c_n_rec = 0
            c_rec_rate = float("nan")
        if c_n_px > 0 and np.all(np.isfinite(base_lp[cm])) and np.all(np.isfinite(pred_lp[cm])):
            c_delta = float(np.mean(pred_lp[cm] - base_lp[cm], dtype=np.float64))
        else:
            c_delta = float("nan")
        d0_breakdown[cat_name] = {
            "n_px": c_n_px,
            "n_damaged": c_n_dmg,
            "n_recovered": c_n_rec,
            "recovery_rate": c_rec_rate,
            "delta_lpips": c_delta,
        }

    return {
        "recovery_all_damaged": recovery_all_damaged,
        "n_recovered_damaged": n_recovered_damaged,
        "n_damaged": n_damaged,
        "net_flow_miss_recovery": net_flow_miss_recovery,
        "n_improved_fm": n_improved_fm,
        "n_worsened_fm": n_worsened_fm,
        "n_flow_miss": n_flow_miss,
        "delta_lpips_clean": delta_lpips_clean,
        "n_clean": n_clean,
        "lpips_all_pred": lpips_all_pred,
        "lpips_all_base": lpips_all_base,
        "delta_lpips_all": delta_lpips_all,
        "temporal_edge_err_vs_gt": temporal_edge_err,
        "line_art": line_art,
        "halo_ring_8_32px_lpips": halo_ring_lpips,
        "halo_ring_px_count": halo_ring_px_count,
        "halo_available": halo_available,
        "d0_breakdown": d0_breakdown,
    }


# ----------------------------------------------------------------------------- 6. Bootstrap Klaster Level clip_id

def _invalid_ci_result() -> Dict[str, Any]:
    return {
        "mean": float("nan"),
        "ci95_lo": float("nan"),
        "ci95_hi": float("nan"),
        "n_clips": 0,
        "valid": False,
    }


def compute_clip_clustered_ci95(
    per_clip_values: Union[Mapping[str, float], Sequence[Tuple[str, float]]],
    *,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_B,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Bootstrap klaster deterministik level `clip_id` (B=2000, seed=42).
    - Jika ada duplikat `clip_id`, di-agregasi rata-rata per `clip_id` dulu.
    - Fail-closed: bila input kosong atau terdapat nilai `None`/`NaN`/`Inf` -> `valid=False`,
      `mean/ci95_lo/ci95_hi = nan`, `n_clips = 0`.
    """
    b_iters = int(n_bootstrap)
    if b_iters < 1:
        raise ValueError(f"n_bootstrap wajib >= 1, diterima: {n_bootstrap}")

    if isinstance(per_clip_values, Mapping):
        items = list(per_clip_values.items())
    else:
        items = list(per_clip_values)

    if not items:
        return _invalid_ci_result()

    grouped: Dict[str, List[float]] = {}
    for cid_raw, val_raw in items:
        cid = str(cid_raw).strip()
        if not cid or val_raw is None:
            return _invalid_ci_result()
        try:
            v = float(val_raw)
        except (TypeError, ValueError):
            return _invalid_ci_result()
        if not math.isfinite(v):
            return _invalid_ci_result()
        grouped.setdefault(cid, []).append(v)

    sorted_cids = sorted(grouped.keys())
    n_clips = len(sorted_cids)
    if n_clips == 0:
        return _invalid_ci_result()

    clip_means = np.array([float(np.mean(grouped[c], dtype=np.float64)) for c in sorted_cids], dtype=np.float64)
    if not np.all(np.isfinite(clip_means)):
        return _invalid_ci_result()

    point_mean = float(np.mean(clip_means))
    if n_clips == 1:
        return {
            "mean": point_mean,
            "ci95_lo": point_mean,
            "ci95_hi": point_mean,
            "n_clips": 1,
            "valid": True,
        }

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n_clips, size=(b_iters, n_clips))
    boot_means = np.mean(clip_means[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean": point_mean,
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "n_clips": n_clips,
        "valid": True,
    }


def compute_clip_clustered_ratio_ci95(
    records: Sequence[Mapping[str, Any]],
    num_key: str,
    den_key: str,
    *,
    clip_key: str = "clip_id",
    n_bootstrap: int = DEFAULT_BOOTSTRAP_B,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Bootstrap klaster rasio (`sum(num) / sum(den)`) pada level `clip_id` (deterministik, fail-closed).
    - Membuang klip dengan `den <= 0` sebelum resampling khusus untuk metrik tersebut agar
      klip tunggal dengan mask kosong tidak membatalkan CI.
    - Tetap fail-closed (`valid=False`, `nan`) bila seluruh klip berpenyebut 0 (`sum(den) <= 0`),
      ada penyebut negatif/non-finite, atau ada record dengan `den > 0` yang memiliki `num` `None`/`NaN`/`Inf`.
    """
    b_iters = int(n_bootstrap)
    if b_iters < 1:
        raise ValueError(f"n_bootstrap wajib >= 1, diterima: {n_bootstrap}")
    if not records:
        return _invalid_ci_result()

    grouped_num: Dict[str, float] = {}
    grouped_den: Dict[str, float] = {}
    for rec in records:
        cid_raw = rec.get(clip_key)
        num_raw = rec.get(num_key)
        den_raw = rec.get(den_key)
        cid = str(cid_raw).strip() if cid_raw is not None else ""
        if not cid or den_raw is None:
            return _invalid_ci_result()
        try:
            dv = float(den_raw)
        except (TypeError, ValueError):
            return _invalid_ci_result()
        if (not math.isfinite(dv)) or dv < 0.0:
            return _invalid_ci_result()

        if dv > 0.0:
            if num_raw is None:
                return _invalid_ci_result()
            try:
                nv = float(num_raw)
            except (TypeError, ValueError):
                return _invalid_ci_result()
            if not math.isfinite(nv):
                return _invalid_ci_result()
        else:
            # Record berpenyebut nol tidak menyumbang ke rasio; abaikan num non-finite bila den==0
            nv = 0.0
            if num_raw is not None:
                try:
                    nv_try = float(num_raw)
                    if math.isfinite(nv_try):
                        nv = nv_try
                except (TypeError, ValueError):
                    nv = 0.0

        grouped_num[cid] = grouped_num.get(cid, 0.0) + nv
        grouped_den[cid] = grouped_den.get(cid, 0.0) + dv

    # Filter klip berpenyebut <= 0 SEBELUM resampling
    valid_cids = [c for c in sorted(grouped_den.keys()) if grouped_den[c] > 0.0]
    n_clips = len(valid_cids)
    if n_clips == 0:
        return _invalid_ci_result()

    nums = np.array([grouped_num[c] for c in valid_cids], dtype=np.float64)
    dens = np.array([grouped_den[c] for c in valid_cids], dtype=np.float64)
    if (not np.all(np.isfinite(nums))) or (not np.all(np.isfinite(dens))):
        return _invalid_ci_result()

    tot_den = float(np.sum(dens))
    if (not math.isfinite(tot_den)) or tot_den <= 0.0:
        return _invalid_ci_result()

    point_ratio = float(np.sum(nums) / tot_den)
    if not math.isfinite(point_ratio):
        return _invalid_ci_result()

    if n_clips == 1:
        return {
            "mean": point_ratio,
            "ci95_lo": point_ratio,
            "ci95_hi": point_ratio,
            "n_clips": 1,
            "valid": True,
        }

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n_clips, size=(b_iters, n_clips))
    boot_num = np.sum(nums[idx], axis=1)
    boot_den = np.sum(dens[idx], axis=1)
    if np.any(boot_den <= 0.0):
        return _invalid_ci_result()
    boot_ratios = boot_num / boot_den
    if not np.all(np.isfinite(boot_ratios)):
        return _invalid_ci_result()
    lo, hi = np.percentile(boot_ratios, [2.5, 97.5])
    return {
        "mean": point_ratio,
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "n_clips": n_clips,
        "valid": True,
    }


# ----------------------------------------------------------------------------- 7. Evaluasi Gerbang Kalibrasi G1

def _extract_finite_metric(metrics: Mapping[str, Any], key: str, nested_parent: Optional[str] = None) -> Optional[float]:
    val = metrics.get(key)
    if val is None and nested_parent is not None:
        sub = metrics.get(nested_parent)
        if isinstance(sub, Mapping):
            val = sub.get(key)
    if val is None:
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fv):
        return None
    return fv


def evaluate_g1_single_sample_pass(
    metrics: Mapping[str, Any],
    thresholds: Optional[Mapping[str, float]] = None,
) -> Dict[str, Any]:
    """
    Evaluasi kelulusan satu sampel terhadap gerbang kalibrasi G1 baru (fail-closed pada NaN/Inf/hilang).
    Mengembalikan `{"passed": bool, "failed_checks": List[str]}`.
    """
    th = dict(DEFAULT_G1_CALIBRATION_THRESHOLDS)
    if thresholds is not None:
        for k, v in thresholds.items():
            th[str(k)] = float(v)

    failed: List[str] = []

    temp_err = _extract_finite_metric(metrics, "temporal_edge_err_vs_gt")
    if temp_err is None or temp_err > th["max_temporal_edge_err_vs_gt"]:
        failed.append("temporal_edge_err_vs_gt")

    line_f1_1 = _extract_finite_metric(metrics, "line_f1_1px", nested_parent="line_art")
    if line_f1_1 is None or line_f1_1 < th["min_line_f1_1px"]:
        failed.append("line_f1_1px")

    line_thick = _extract_finite_metric(metrics, "line_thickness_err_px", nested_parent="line_art")
    if line_thick is None or line_thick > th["max_line_thickness_err_px"]:
        failed.append("line_thickness_err_px")

    halo_avail = metrics.get("halo_available", True)
    if halo_avail is not False:
        halo_lp = _extract_finite_metric(metrics, "halo_ring_8_32px_lpips")
        if halo_lp is None or halo_lp > th["max_halo_ring_8_32px_lpips"]:
            failed.append("halo_ring_8_32px_lpips")

    lp_all = _extract_finite_metric(metrics, "lpips_all_pred")
    if lp_all is None or lp_all > th["max_lpips_all_pred"]:
        failed.append("lpips_all_pred")

    if "max_delta_lpips_clean" in th and ("delta_lpips_clean" in metrics):
        d_clean = _extract_finite_metric(metrics, "delta_lpips_clean")
        if d_clean is None or d_clean > th["max_delta_lpips_clean"]:
            failed.append("delta_lpips_clean")

    return {"passed": len(failed) == 0, "failed_checks": failed}


# ----------------------------------------------------------------------------- 8. Kontrol Kalibrasi G1 Sintetis

def _render_synthetic_anime_frame(
    hw: Tuple[int, int],
    cx: float,
    cy: float,
    radius: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Bangun frame cel-anime sintetis deterministik dengan latar berwarna halus, karakter bulat+detail
    berwarna datar, serta garis tinta gelap tipis 1-2 px pada tepi & detail internal.
    """
    h, w = int(hw[0]), int(hw[1])
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Latar cel halus bergaris latar tipis
    bg = np.empty((h, w, 3), dtype=np.float32)
    bg[..., 0] = 0.84 + 0.05 * (yy / max(1.0, float(h - 1)))
    bg[..., 1] = 0.88 - 0.04 * (xx / max(1.0, float(w - 1)))
    bg[..., 2] = 0.93
    # Garis latar tipis 1 px di bagian bawah/atas (di dalam cincin halo / latar)
    bg_line = (np.abs(yy - float(int(h * 0.22))) < 0.75) | (np.abs(yy - float(int(h * 0.82))) < 0.75)
    bg[bg_line] = np.array([0.10, 0.10, 0.14], dtype=np.float32)

    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    alpha = (dist <= radius).astype(np.float32)

    img = bg.copy()
    # Isi cel karakter (warna hangat cerah)
    body = dist <= radius
    img[body] = np.array([0.92, 0.76, 0.64], dtype=np.float32)

    # Pita warna internal cel-shading
    sash = body & (yy > cy + 0.15 * radius)
    img[sash] = np.array([0.48, 0.62, 0.86], dtype=np.float32)

    # Outline karakter tipis 2 px (tinta gelap)
    outline = (dist >= (radius - 1.6)) & (dist <= (radius + 0.4))
    # Garis detail internal tipis 1-2 px (sabuk horizontal & lipatan vertikal)
    belt = body & (np.abs(yy - (cy + 0.15 * radius)) <= 0.85)
    crease = body & (np.abs(xx - (cx - 0.22 * radius)) <= 0.85) & (yy >= cy - 0.55 * radius) & (yy <= cy + 0.55 * radius)
    eye_l = ((xx - (cx - 0.25 * radius)) ** 2 + (yy - (cy - 0.25 * radius)) ** 2) <= 2.4 ** 2
    eye_r = ((xx - (cx + 0.25 * radius)) ** 2 + (yy - (cy - 0.25 * radius)) ** 2) <= 2.4 ** 2

    ink = outline | belt | crease | eye_l | eye_r
    img[ink] = np.array([0.05, 0.05, 0.07], dtype=np.float32)
    return np.clip(img, 0.0, 1.0).astype(np.float32), alpha


def _shift_rgb_edge(img: np.ndarray, dy: int, dx: int) -> np.ndarray:
    h, w, _ = img.shape
    py = abs(int(dy))
    px = abs(int(dx))
    pad = np.pad(img, ((py, py), (px, px), (0, 0)), mode="edge")
    y0 = py - int(dy)
    x0 = px - int(dx)
    return pad[y0 : y0 + h, x0 : x0 + w, :].astype(np.float32)


def _blur_rgb(img: np.ndarray, radius: int, passes: int = 2) -> np.ndarray:
    out = img.copy()
    for _ in range(int(passes)):
        ch = [_box_mean_2d(out[..., c], radius=int(radius)) for c in range(3)]
        out = np.stack(ch, axis=-1)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def run_g1_calibration_controls(
    lpips_spatial_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    *,
    size_hw: Tuple[int, int] = (128, 128),
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Jalankan 6 kontrol kalibrasi G1 baru pada triplet cel-anime sintetis dengan gerak non-linear:
      - `gt_exact`: WAJIB lulus 100% (`temporal_edge_err_vs_gt == 0.0`, `line_f1_1px == 1.0`,
        `line_thickness_err_px == 0.0`, `passed == True`).
      - `synthetic_near_gt`: campuran sintetis dekat GT (bukan keluaran RIFE pretrained nyata).
      - `synthetic_blur`, `synthetic_double_edge`, `synthetic_hold`, `synthetic_flicker`:
        KEEMPATNYA WAJIB terdeteksi GAGAL (`passed == False`).
    Catatan: ambang absolut (termasuk `line_f1_1px >= 0.80`) hanya berlaku untuk invarian
    kontrol sintetis G1; kriteria garis Kasus C pada klip nyata memakai pembanding relatif
    terhadap baseline `pre_s10`.
    """
    h, w = int(size_hw[0]), int(size_hw[1])
    if h < 48 or w < 48:
        raise ValueError(f"size_hw minimal (48, 48) agar cincin halo 8-32 px valid, diterima: {size_hw}")

    rng = np.random.default_rng(int(seed))
    rad = float(min(h, w)) * 0.18
    # Gerak non-linear nyata (B bukan titik tengah linier antara A dan C)
    cx_b, cy_b = w * 0.50, h * 0.48
    cx_a, cy_a = cx_b - 11.0, cy_b + 5.0
    cx_c, cy_c = cx_b + 5.0, cy_b + 9.0

    img_a, _ = _render_synthetic_anime_frame((h, w), cx_a, cy_a, rad)
    gt, alpha_b = _render_synthetic_anime_frame((h, w), cx_b, cy_b, rad)
    img_c, _ = _render_synthetic_anime_frame((h, w), cx_c, cy_c, rad)

    # Kontrol `synthetic_near_gt`: campuran sintetis dekat GT (bukan keluaran RIFE pretrained)
    synthetic_near_gt = np.clip(0.88 * gt + 0.12 * _shift_rgb_edge(gt, 0, 1), 0.0, 1.0).astype(np.float32)

    # 4 kontrol degradasi sintetis wajib GAGAL:
    # 1) Blur berat -> garis tipis buram/hilang & LPIPS naik
    synthetic_blur = _blur_rgb(gt, radius=2, passes=3)
    # 2) Double-edge (ghosting) -> garis vertikal & horizontal terbelah dua sejauh ~7 px
    synthetic_double_edge = np.clip(
        0.5 * _shift_rgb_edge(gt, -2, -3) + 0.5 * _shift_rgb_edge(gt, 2, 3), 0.0, 1.0
    ).astype(np.float32)
    # 3) Hold -> frame A diduplikasi pada posisi B
    synthetic_hold = img_a.copy()
    # 4) Flicker -> lonjakan luminansi + modulasi kontras tepi lokal yang merusak konsistensi temporal
    flicker_noise = rng.normal(loc=0.0, scale=0.04, size=(h, w, 1)).astype(np.float32)
    synthetic_flicker = np.clip(gt * 0.72 + 0.22 + flicker_noise, 0.0, 1.0).astype(np.float32)

    # Masker bantu untuk `compute_sample_metrics`
    base_lp = compute_spatial_lpips_map(synthetic_near_gt, gt, lpips_spatial_fn=lpips_spatial_fn)
    damaged_mask = base_lp >= DAMAGED_LPIPS_THRESH
    if not np.any(damaged_mask):
        # Jamin damaged_mask & flow_miss_mask non-kosong pada sampel sintetis
        damaged_mask = _binary_dilate_box(alpha_b >= CHAR_ALPHA_THRESH, 2) & (alpha_b < CHAR_ALPHA_THRESH)
    flow_miss_mask = damaged_mask.copy()

    candidates: Dict[str, np.ndarray] = {
        "gt_exact": gt,
        "synthetic_near_gt": synthetic_near_gt,
        "synthetic_blur": synthetic_blur,
        "synthetic_double_edge": synthetic_double_edge,
        "synthetic_hold": synthetic_hold,
        "synthetic_flicker": synthetic_flicker,
    }

    thresholds = dict(DEFAULT_G1_CALIBRATION_THRESHOLDS)
    controls: Dict[str, Dict[str, Any]] = {}
    for name, cand_img in candidates.items():
        m = compute_sample_metrics(
            pred=cand_img,
            base=synthetic_near_gt,
            gt=gt,
            img_a=img_a,
            img_c=img_c,
            damaged_mask=damaged_mask,
            flow_miss_mask=flow_miss_mask,
            alpha_mask=alpha_b,
            lpips_spatial_fn=lpips_spatial_fn,
            base_lpips_map=base_lp,
        )
        verdict = evaluate_g1_single_sample_pass(m, thresholds=thresholds)
        controls[name] = {
            "passed": bool(verdict["passed"]),
            "failed_checks": list(verdict["failed_checks"]),
            "temporal_edge_err_vs_gt": float(m["temporal_edge_err_vs_gt"]),
            "line_f1_1px": float(m["line_art"]["line_f1_1px"]),
            "line_f1_2px": float(m["line_art"]["line_f1_2px"]),
            "line_thickness_err_px": float(m["line_art"]["line_thickness_err_px"]),
            "halo_ring_8_32px_lpips": float(m["halo_ring_8_32px_lpips"]),
            "lpips_all_pred": float(m["lpips_all_pred"]),
            "gt_line_px_count": int(m["line_art"]["gt_line_px_count"]),
        }

    gt_ctrl = controls["gt_exact"]
    gt_ok = (
        gt_ctrl["passed"] is True
        and gt_ctrl["temporal_edge_err_vs_gt"] == 0.0
        and gt_ctrl["line_f1_1px"] == 1.0
        and gt_ctrl["line_f1_2px"] == 1.0
        and gt_ctrl["line_thickness_err_px"] == 0.0
        and gt_ctrl["gt_line_px_count"] > 0
    )
    degradations_caught = all(
        controls[k]["passed"] is False
        for k in ("synthetic_blur", "synthetic_double_edge", "synthetic_hold", "synthetic_flicker")
    )
    return {
        "all_invariants_passed": bool(gt_ok and degradations_caught),
        "controls": controls,
        "thresholds": thresholds,
        "metadata": {
            "synthetic_only_thresholds": True,
            "line_f1_absolute_scope": "synthetic_g1_controls_only",
            "case_c_real_clip_line_rule": "relative_vs_baseline_pre_s10",
            "note": (
                "Ambang absolut (termasuk line_f1_1px >= 0.80) hanya berlaku untuk invarian "
                "kontrol kalibrasi G1 sintetis; synthetic_near_gt adalah campuran sintetis dekat GT "
                "(bukan keluaran RIFE pretrained nyata). Kriteria garis Kasus C pada klip nyata "
                "wajib memakai pembanding relatif terhadap baseline pre_s10."
            ),
        },
    }
