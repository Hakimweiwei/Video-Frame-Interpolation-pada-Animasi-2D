"""
scripts/anime_v3/clean_mask_v2.py — Paket WF #33 (`#455` / Paket B):
Label training 0-LPIPS `clean_mask_v2` bebas halo untuk supervisi gate & clean-anchor
(evaluasi Gate 1-4 tetap memakai definisi LPIPS terkunci di luar berkas ini).

Menyediakan 2 implementasi setara (parity <= 1e-6) dalam 1 berkas:
  - `compute_clean_mask_v2_torch(pred_base, gt, ...)`
  - `compute_clean_mask_v2_numpy(pred_base, gt, ...)`
dan helper kalibrasi split-steril DS-only:
  - `calibrate_clean_mask_v2_ds_only(samples, ...)`

Invarian wajib:
  - `torch_on_import == False` (lazy import penuh untuk `torch`).
  - `0` statement `assert` produksi.
  - `0` LPIPS.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

CLEAN_MASK_V2_SCHEMA_VERSION: str = "wf33_clean_mask_v2_v1"
CLEAN_MASK_V3_SCHEMA_VERSION: str = "wf35_clean_mask_v3_v1"

VALID_CLEAN_LABEL_VERSIONS: Tuple[str, ...] = ("v2", "v3")
DEFAULT_CLEAN_LABEL_VERSION: str = "v2"

DEFAULT_CLEAN_V2_SIGMA: float = 3.0
DEFAULT_CLEAN_V2_TAU: float = 0.72
DEFAULT_CLEAN_V3_SIGMA_FINE: float = 2.5
DEFAULT_CLEAN_V3_SIGMA_COARSE: float = 6.0
DEFAULT_CLEAN_V3_SIGMA_L1: float = 3.0
DEFAULT_CLEAN_V3_TAU_DMG: float = 0.75
DEFAULT_CLEAN_V3_TAU_CLEAN: float = 0.90
DEFAULT_CLEAN_V3_L1_CLEAN_MAX: float = 0.03
DEFAULT_CLEAN_V3_L1_DMG_MIN: float = 0.07
DEFAULT_LINE_TOL_PX: int = 1
DEFAULT_ERODE_HALO_PX: int = 1
DEFAULT_LINE_EDGE_THRESH: float = 0.12
DARK_RIDGE_BOX_RADIUS: int = 5
DARK_RIDGE_DIFF_THRESH: float = 0.14
DARK_RIDGE_LUMA_MAX: float = 0.72

_SSIM_C1: float = 0.01 * 0.01
_SSIM_C2: float = 0.03 * 0.03

_ALLOWED_DS_SERIES: frozenset[str] = frozenset({"DEMON_SLAYER"})
_FORBIDDEN_CALIB_SPLITS: frozenset[str] = frozenset(
    {
        "dev_unseen",
        "ctrl_seen",
        "hold24",
        "holdout_g2",
        "val",
        "val_v3",
        "val_1080p",
        "val_1080p_v3",
        "test",
        "test_v3",
        "test_1080p",
        "test_1080p_v3",
    }
)


# --------------------------------------------------------------------------- Validasi & Kernel Bersama


def _validate_clean_v2_params(
    *,
    sigma: float,
    tau: float,
    line_tol_px: int,
    erode_halo_px: int,
    line_edge_thresh: float,
) -> Tuple[float, float, int, int, float]:
    if isinstance(sigma, (bool, np.bool_)):
        raise ValueError(f"sigma wajib float finite > 0, bukan bool: {sigma!r}")
    sigma_f = float(sigma)
    if not math.isfinite(sigma_f) or sigma_f <= 0.0:
        raise ValueError(f"sigma wajib float finite > 0, diterima: {sigma!r}")

    if isinstance(tau, (bool, np.bool_)):
        raise ValueError(f"tau wajib float finite dalam [-1, 1], bukan bool: {tau!r}")
    tau_f = float(tau)
    if not math.isfinite(tau_f) or tau_f < -1.0 or tau_f > 1.0:
        raise ValueError(f"tau wajib float finite dalam [-1, 1], diterima: {tau!r}")

    if isinstance(line_tol_px, (bool, np.bool_)) or not isinstance(line_tol_px, (int, np.integer)):
        raise ValueError(f"line_tol_px wajib int >= 0, diterima: {line_tol_px!r}")
    tol_i = int(line_tol_px)
    if tol_i < 0:
        raise ValueError(f"line_tol_px wajib >= 0, diterima: {line_tol_px!r}")

    if isinstance(erode_halo_px, (bool, np.bool_)) or not isinstance(erode_halo_px, (int, np.integer)):
        raise ValueError(f"erode_halo_px wajib int >= 0, diterima: {erode_halo_px!r}")
    erode_i = int(erode_halo_px)
    if erode_i < 0:
        raise ValueError(f"erode_halo_px wajib >= 0, diterima: {erode_halo_px!r}")

    if isinstance(line_edge_thresh, (bool, np.bool_)):
        raise ValueError(f"line_edge_thresh wajib float finite >= 0, bukan bool: {line_edge_thresh!r}")
    thresh_f = float(line_edge_thresh)
    if not math.isfinite(thresh_f) or thresh_f < 0.0:
        raise ValueError(f"line_edge_thresh wajib float finite >= 0, diterima: {line_edge_thresh!r}")

    return sigma_f, tau_f, tol_i, erode_i, thresh_f


def _validate_clean_v3_params(
    *,
    label_version: str,
    v3_sigma_fine: float,
    v3_sigma_coarse: float,
    v3_sigma_l1: float,
    v3_tau_dmg: float,
    v3_tau_clean: float,
    v3_l1_clean_max: float,
    v3_l1_dmg_min: float,
) -> Tuple[str, float, float, float, float, float, float, float]:
    if not isinstance(label_version, str):
        raise ValueError(
            f"label_version wajib str dalam {VALID_CLEAN_LABEL_VERSIONS}, diterima: {label_version!r}"
        )
    lv_norm = label_version.strip().lower()
    if lv_norm not in VALID_CLEAN_LABEL_VERSIONS:
        raise ValueError(
            f"label_version tidak valid: {label_version!r}. Pilihan valid: {VALID_CLEAN_LABEL_VERSIONS}"
        )

    def _chk_pos_sigma(val: Any, name: str) -> float:
        if isinstance(val, (bool, np.bool_)):
            raise ValueError(f"{name} wajib float finite > 0, bukan bool: {val!r}")
        try:
            f = float(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} wajib float finite > 0, diterima: {val!r}") from exc
        if not math.isfinite(f) or f <= 0.0:
            raise ValueError(f"{name} wajib float finite > 0, diterima: {val!r}")
        return f

    def _chk_unit_float(val: Any, name: str) -> float:
        if isinstance(val, (bool, np.bool_)):
            raise ValueError(f"{name} wajib float finite dalam [0, 1], bukan bool: {val!r}")
        try:
            f = float(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} wajib float finite dalam [0, 1], diterima: {val!r}") from exc
        if not math.isfinite(f) or f < 0.0 or f > 1.0:
            raise ValueError(f"{name} wajib float finite dalam [0, 1], diterima: {val!r}")
        return f

    sf = _chk_pos_sigma(v3_sigma_fine, "v3_sigma_fine")
    sc = _chk_pos_sigma(v3_sigma_coarse, "v3_sigma_coarse")
    sl1 = _chk_pos_sigma(v3_sigma_l1, "v3_sigma_l1")
    td = _chk_unit_float(v3_tau_dmg, "v3_tau_dmg")
    tc = _chk_unit_float(v3_tau_clean, "v3_tau_clean")
    l1c = _chk_unit_float(v3_l1_clean_max, "v3_l1_clean_max")
    l1d = _chk_unit_float(v3_l1_dmg_min, "v3_l1_dmg_min")

    if tc < td:
        raise ValueError(f"v3_tau_clean ({tc}) wajib >= v3_tau_dmg ({td}) (fail-closed).")
    if l1c > l1d:
        raise ValueError(f"v3_l1_clean_max ({l1c}) wajib <= v3_l1_dmg_min ({l1d}) (fail-closed).")

    return lv_norm, sf, sc, sl1, td, tc, l1c, l1d


def _gaussian_1d_kernel_np(sigma: float) -> Tuple[np.ndarray, int]:
    """Kernel Gaussian 1D simetris deterministik (radius = max(1, ceil(3*sigma))), FP64 ternormalisasi."""
    rad = max(1, int(math.ceil(3.0 * float(sigma))))
    coords = np.arange(-rad, rad + 1, dtype=np.float64)
    w64 = np.exp(-0.5 * (coords / float(sigma)) ** 2)
    w64 = w64 / np.sum(w64)
    return w64, rad


# --------------------------------------------------------------------------- Implementasi NumPy


def _to_bchw_f32_np(arr: Any, name: str) -> Tuple[np.ndarray, int]:
    if not isinstance(arr, np.ndarray):
        arr = np.asarray(arr)
    if arr.dtype == np.uint8:
        x = arr.astype(np.float32) / np.float32(255.0)
    else:
        x = arr.astype(np.float32, copy=False)
    if not bool(np.all(np.isfinite(x))):
        raise ValueError(f"Input {name!r} mengandung NaN/Inf pada compute_clean_mask_v2_numpy.")

    orig_ndim = int(x.ndim)
    if orig_ndim == 3:
        if x.shape[0] not in (1, 3):
            raise ValueError(
                f"Input 3D {name!r} wajib layout CHW dengan C in (1, 3), diterima shape={x.shape}"
            )
        x = x[None, ...]
    elif orig_ndim == 4:
        if x.shape[1] not in (1, 3):
            raise ValueError(
                f"Input 4D {name!r} wajib layout BCHW dengan C in (1, 3), diterima shape={x.shape}"
            )
    else:
        raise ValueError(f"Input {name!r} wajib 3D (C,H,W) atau 4D (B,C,H,W), diterima ndim={orig_ndim}")

    if int(x.shape[-2]) < 1 or int(x.shape[-1]) < 1:
        raise ValueError(f"Dimensi spasial {name!r} wajib >= 1, diterima shape={x.shape}")
    return np.clip(x, 0.0, 1.0).astype(np.float32, copy=False), orig_ndim


def _to_luma_np(x: np.ndarray) -> np.ndarray:
    if int(x.shape[1]) == 1:
        return x.astype(np.float32, copy=False)
    return (
        np.float32(0.299) * x[:, 0:1]
        + np.float32(0.587) * x[:, 1:2]
        + np.float32(0.114) * x[:, 2:3]
    ).astype(np.float32, copy=False)


def _gauss_blur_separable_np(x: np.ndarray, kernel_1d: np.ndarray, rad: int) -> np.ndarray:
    """Konvolusi Gaussian 2D terpisah (H lalu W) FP64 dengan padding `edge` (= PyTorch `replicate`)."""
    k = int(kernel_1d.shape[0])
    h = int(x.shape[-2])
    w = int(x.shape[-1])
    x64 = x.astype(np.float64, copy=False)

    pad_h = np.pad(x64, ((0, 0), (0, 0), (rad, rad), (0, 0)), mode="edge")
    tmp = np.zeros_like(x64, dtype=np.float64)
    for i in range(k):
        tmp += kernel_1d[i] * pad_h[:, :, i : i + h, :]

    pad_w = np.pad(tmp, ((0, 0), (0, 0), (0, 0), (rad, rad)), mode="edge")
    out = np.zeros_like(x64, dtype=np.float64)
    for j in range(k):
        out += kernel_1d[j] * pad_w[:, :, :, j : j + w]
    return out


def _sobel_mag_np(gray: np.ndarray) -> np.ndarray:
    """Magnitudo Sobel luminans (skala `/4.0` pada `[0, 1]`, padding `edge`), identik dengan `losses_v3`."""
    h = int(gray.shape[-2])
    w = int(gray.shape[-1])
    p = np.pad(gray, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge")
    tl = p[:, :, 0:h, 0:w]
    tc = p[:, :, 0:h, 1 : w + 1]
    tr = p[:, :, 0:h, 2 : w + 2]
    ml = p[:, :, 1 : h + 1, 0:w]
    mr = p[:, :, 1 : h + 1, 2 : w + 2]
    bl = p[:, :, 2 : h + 2, 0:w]
    bc = p[:, :, 2 : h + 2, 1 : w + 1]
    br = p[:, :, 2 : h + 2, 2 : w + 2]

    gx = ((-tl + tr) + np.float32(2.0) * (-ml + mr) + (-bl + br)) * np.float32(0.25)
    gy = ((-tl - np.float32(2.0) * tc - tr) + (bl + np.float32(2.0) * bc + br)) * np.float32(0.25)
    return np.sqrt(gx * gx + gy * gy).astype(np.float32, copy=False)


def _dilate_binary_np(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    h = int(mask.shape[-2])
    w = int(mask.shape[-1])
    k = 2 * radius + 1
    p_h = np.pad(mask, ((0, 0), (0, 0), (radius, radius), (0, 0)), mode="constant", constant_values=0.0)
    tmp = p_h[:, :, 0:h, :].copy()
    for i in range(1, k):
        np.maximum(tmp, p_h[:, :, i : i + h, :], out=tmp)

    p_w = np.pad(tmp, ((0, 0), (0, 0), (0, 0), (radius, radius)), mode="constant", constant_values=0.0)
    out = p_w[:, :, :, 0:w].copy()
    for j in range(1, k):
        np.maximum(out, p_w[:, :, :, j : j + w], out=out)
    return out


def _erode_binary_np(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    h = int(mask.shape[-2])
    w = int(mask.shape[-1])
    k = 2 * radius + 1
    p_h = np.pad(mask, ((0, 0), (0, 0), (radius, radius), (0, 0)), mode="edge")
    tmp = p_h[:, :, 0:h, :].copy()
    for i in range(1, k):
        np.minimum(tmp, p_h[:, :, i : i + h, :], out=tmp)

    p_w = np.pad(tmp, ((0, 0), (0, 0), (0, 0), (radius, radius)), mode="edge")
    out = p_w[:, :, :, 0:w].copy()
    for j in range(1, k):
        np.minimum(out, p_w[:, :, :, j : j + w], out=out)
    return out


def _box_mean_11x11_np(gray: np.ndarray) -> np.ndarray:
    """Rata-rata box 11x11 (radius=5) FP64 dengan padding `edge`, cast FP32 (identik `_box_mean_2d`)."""
    r = DARK_RIDGE_BOX_RADIUS
    win = 2 * r + 1
    h = int(gray.shape[-2])
    w = int(gray.shape[-1])
    a64 = gray.astype(np.float64, copy=False)
    pad = np.pad(a64, ((0, 0), (0, 0), (r, r), (r, r)), mode="edge")
    ii = np.pad(pad, ((0, 0), (0, 0), (1, 0), (1, 0)), mode="constant", constant_values=0.0)
    ii = ii.cumsum(axis=-2).cumsum(axis=-1)
    s = (
        ii[:, :, win : win + h, win : win + w]
        - ii[:, :, :h, win : win + w]
        - ii[:, :, win : win + h, :w]
        + ii[:, :, :h, :w]
    )
    return (s / float(win * win)).astype(np.float32)


def _dark_ridge_mask_np(gray: np.ndarray) -> np.ndarray:
    """Mask dark-ridge anime (`box_mean_11x11_replicate(y) - y >= 0.14 & y <= 0.72`), identik `_extract_anime_line_mask`."""
    local_bg = _box_mean_11x11_np(gray)
    dark_ridge = local_bg - gray
    return ((dark_ridge >= np.float32(DARK_RIDGE_DIFF_THRESH)) & (gray <= np.float32(DARK_RIDGE_LUMA_MAX))).astype(
        np.float32
    )


def _rgb_ssim_np(p64: np.ndarray, g64: np.ndarray, sigma: float) -> np.ndarray:
    """Local SSIM per kanal RGB pada FP64 dirata-ratakan lintas kanal -> (B, 1, H, W) FP32."""
    k1d, rad = _gaussian_1d_kernel_np(sigma)
    mu_p = _gauss_blur_separable_np(p64, k1d, rad)
    mu_g = _gauss_blur_separable_np(g64, k1d, rad)
    mu_p2 = mu_p * mu_p
    mu_g2 = mu_g * mu_g
    mu_pg = mu_p * mu_g

    sig_p2 = np.maximum(0.0, _gauss_blur_separable_np(p64 * p64, k1d, rad) - mu_p2)
    sig_g2 = np.maximum(0.0, _gauss_blur_separable_np(g64 * g64, k1d, rad) - mu_g2)
    sig_pg = _gauss_blur_separable_np(p64 * g64, k1d, rad) - mu_pg

    num = (2.0 * mu_pg + _SSIM_C1) * (2.0 * sig_pg + _SSIM_C2)
    den = (mu_p2 + mu_g2 + _SSIM_C1) * (sig_p2 + sig_g2 + _SSIM_C2)
    ssim_c = np.clip(num / den, -1.0, 1.0)
    return np.mean(ssim_c, axis=1, keepdims=True).astype(np.float32)


def compute_clean_mask_v2_numpy(
    pred_base: Any,
    gt: Any,
    *,
    sigma: float = DEFAULT_CLEAN_V2_SIGMA,
    tau: float = DEFAULT_CLEAN_V2_TAU,
    line_tol_px: int = DEFAULT_LINE_TOL_PX,
    erode_halo_px: int = DEFAULT_ERODE_HALO_PX,
    line_edge_thresh: float = DEFAULT_LINE_EDGE_THRESH,
    use_dark_ridge: bool = False,
    label_version: str = DEFAULT_CLEAN_LABEL_VERSION,
    v3_sigma_fine: float = DEFAULT_CLEAN_V3_SIGMA_FINE,
    v3_sigma_coarse: float = DEFAULT_CLEAN_V3_SIGMA_COARSE,
    v3_sigma_l1: float = DEFAULT_CLEAN_V3_SIGMA_L1,
    v3_tau_dmg: float = DEFAULT_CLEAN_V3_TAU_DMG,
    v3_tau_clean: float = DEFAULT_CLEAN_V3_TAU_CLEAN,
    v3_l1_clean_max: float = DEFAULT_CLEAN_V3_L1_CLEAN_MAX,
    v3_l1_dmg_min: float = DEFAULT_CLEAN_V3_L1_DMG_MIN,
) -> Dict[str, np.ndarray]:
    """Hitung label training 0-LPIPS `clean_mask_v2` / `v3` versi NumPy (setara `compute_clean_mask_v2_torch`).

    - `label_version="v2"` (default, 100% bit-identik WF #33/34):
      `local_ssim(sigma)` pada luminans + `line_match_1px` + erosi halo `erode_halo_px`.
    - `label_version="v3"` (WF #35 opt-in, partisi 3-kelas disjoint `damaged + clean + ignore == 1`):
      `sim_ms = min(rgb_ssim(v3_sigma_fine), rgb_ssim(v3_sigma_coarse))`,
      `l1_blur = gauss_blur(mean_rgb(|pred_b - gt|), v3_sigma_l1)`,
      `d_raw = (sim_ms < v3_tau_dmg) | (l1_blur > v3_l1_dmg_min)` (tanpa erosi),
      `lm_bidir_strict` dua arah, `damaged_strict = d_raw & (~lm_bidir_strict)`,
      `clean_line_strict = lm_bidir_strict & (~d_raw)`,
      `clean_nl_strict = (~gt_line) & (sim_ms >= v3_tau_clean) & (l1_blur <= v3_l1_clean_max) & (~d_raw)`,
      `ignore_mask_v3 = (~damaged_strict) & (~clean_strict)`.
    """
    if not isinstance(use_dark_ridge, (bool, np.bool_)):
        raise ValueError(f"use_dark_ridge wajib bool, diterima: {use_dark_ridge!r}")
    use_dr = bool(use_dark_ridge)
    sigma_f, tau_f, tol_i, erode_i, thresh_f = _validate_clean_v2_params(
        sigma=sigma,
        tau=tau,
        line_tol_px=line_tol_px,
        erode_halo_px=erode_halo_px,
        line_edge_thresh=line_edge_thresh,
    )
    lv_norm, sf_f, sc_f, sl1_f, td_f, tc_f, l1c_f, l1d_f = _validate_clean_v3_params(
        label_version=label_version,
        v3_sigma_fine=v3_sigma_fine,
        v3_sigma_coarse=v3_sigma_coarse,
        v3_sigma_l1=v3_sigma_l1,
        v3_tau_dmg=v3_tau_dmg,
        v3_tau_clean=v3_tau_clean,
        v3_l1_clean_max=v3_l1_clean_max,
        v3_l1_dmg_min=v3_l1_dmg_min,
    )
    p_np, p_ndim = _to_bchw_f32_np(pred_base, "pred_base")
    g_np, g_ndim = _to_bchw_f32_np(gt, "gt")
    if p_ndim != g_ndim or p_np.shape != g_np.shape:
        raise ValueError(
            f"Shape pred_base ({p_np.shape}, ndim={p_ndim}) tidak cocok dengan gt ({g_np.shape}, ndim={g_ndim})."
        )

    y_p = _to_luma_np(p_np)
    y_g = _to_luma_np(g_np)

    sobel_g = _sobel_mag_np(y_g)
    sobel_p = _sobel_mag_np(y_p)
    gt_line_b = sobel_g > np.float32(thresh_f)
    base_line_b = sobel_p > np.float32(thresh_f)
    gt_dr = None
    if use_dr:
        gt_dr = _dark_ridge_mask_np(y_g)
        base_dr = _dark_ridge_mask_np(y_p)
        gt_line_b = gt_line_b | (gt_dr > 0.5)
        base_line_b = base_line_b | (base_dr > 0.5)
    gt_line = gt_line_b.astype(np.float32)
    base_line = base_line_b.astype(np.float32)

    if lv_norm == "v3":
        p64 = p_np.astype(np.float64)
        g64 = g_np.astype(np.float64)
        sim_fine = _rgb_ssim_np(p64, g64, sf_f)
        sim_coarse = _rgb_ssim_np(p64, g64, sc_f)
        sim_ms = np.minimum(sim_fine, sim_coarse).astype(np.float32, copy=False)

        k1d_l1, rad_l1 = _gaussian_1d_kernel_np(sl1_f)
        l1_map = np.mean(np.abs(p64 - g64), axis=1, keepdims=True)
        l1_blur = _gauss_blur_separable_np(l1_map, k1d_l1, rad_l1).astype(np.float32)

        d_raw = (sim_ms < np.float32(td_f)) | (l1_blur > np.float32(l1d_f))

        base_line_dil = _dilate_binary_np(base_line, tol_i)
        gt_line_dil = _dilate_binary_np(gt_line, tol_i)
        gt_line_bool = gt_line > 0.5
        lm_fwd = gt_line_bool & (base_line_dil > 0.5)
        extra_base = ((base_line > 0.5) & (~(gt_line_dil > 0.5))).astype(np.float32)
        extra_base_dil = _dilate_binary_np(extra_base, tol_i)
        lm_bidir_strict = lm_fwd & (~(extra_base_dil > 0.5))

        damaged_strict_b = d_raw & (~lm_bidir_strict)
        clean_line_strict_b = lm_bidir_strict & (~d_raw)
        clean_nl_strict_b = (
            (~gt_line_bool)
            & (sim_ms >= np.float32(tc_f))
            & (l1_blur <= np.float32(l1c_f))
            & (~d_raw)
        )
        clean_strict_b = clean_line_strict_b | clean_nl_strict_b
        ignore_b = (~damaged_strict_b) & (~clean_strict_b)

        damaged_strict = damaged_strict_b.astype(np.float32)
        clean_strict = clean_strict_b.astype(np.float32)
        clean_line_strict = clean_line_strict_b.astype(np.float32)
        ignore_mask_v3 = ignore_b.astype(np.float32)

        out: Dict[str, np.ndarray] = {
            "damaged_v2": damaged_strict,
            "clean_mask_v2": clean_strict,
            "clean_line_v2": clean_line_strict,
            "gt_line": gt_line,
            "ssim_map": sim_ms,
            "ignore_mask_v3": ignore_mask_v3,
        }
        if use_dr and gt_dr is not None:
            out["eval_line"] = gt_dr
            out["clean_eval_line_v2"] = (gt_dr * clean_line_strict).astype(np.float32, copy=False)
            out["ignore_eval_line_v3"] = (gt_dr * ignore_mask_v3).astype(np.float32, copy=False)
        if p_ndim == 3:
            out = {k: v[0] for k, v in out.items()}
        return out

    y_p64 = y_p.astype(np.float64)
    y_g64 = y_g.astype(np.float64)

    k1d, rad = _gaussian_1d_kernel_np(sigma_f)
    mu_p = _gauss_blur_separable_np(y_p64, k1d, rad)
    mu_g = _gauss_blur_separable_np(y_g64, k1d, rad)
    mu_p2 = mu_p * mu_p
    mu_g2 = mu_g * mu_g
    mu_pg = mu_p * mu_g

    sig_p2 = np.maximum(0.0, _gauss_blur_separable_np(y_p64 * y_p64, k1d, rad) - mu_p2)
    sig_g2 = np.maximum(0.0, _gauss_blur_separable_np(y_g64 * y_g64, k1d, rad) - mu_g2)
    sig_pg = _gauss_blur_separable_np(y_p64 * y_g64, k1d, rad) - mu_pg

    num = (2.0 * mu_pg + _SSIM_C1) * (2.0 * sig_pg + _SSIM_C2)
    den = (mu_p2 + mu_g2 + _SSIM_C1) * (sig_p2 + sig_g2 + _SSIM_C2)
    ssim_map = np.clip(num / den, -1.0, 1.0).astype(np.float32)

    base_line_dil = _dilate_binary_np(base_line, tol_i)
    line_match = (gt_line > 0.5) & (base_line_dil > 0.5)

    clean_raw = (ssim_map >= np.float32(tau_f)) | line_match
    damaged_raw = (~clean_raw).astype(np.float32)
    damaged_v2 = _erode_binary_np(damaged_raw, erode_i).astype(np.float32, copy=False)
    clean_mask_v2 = (np.float32(1.0) - damaged_v2).astype(np.float32, copy=False)
    clean_line_v2 = (gt_line * clean_mask_v2).astype(np.float32, copy=False)

    out = {
        "damaged_v2": damaged_v2,
        "clean_mask_v2": clean_mask_v2,
        "clean_line_v2": clean_line_v2,
        "gt_line": gt_line,
        "ssim_map": ssim_map,
    }
    if use_dr and gt_dr is not None:
        out["eval_line"] = gt_dr
        out["clean_eval_line_v2"] = (gt_dr * clean_mask_v2).astype(np.float32, copy=False)
    if p_ndim == 3:
        out = {k: v[0] for k, v in out.items()}
    return out


# --------------------------------------------------------------------------- Implementasi PyTorch (Lazy)


def compute_clean_mask_v2_torch(
    pred_base: Any,
    gt: Any,
    *,
    sigma: float = DEFAULT_CLEAN_V2_SIGMA,
    tau: float = DEFAULT_CLEAN_V2_TAU,
    line_tol_px: int = DEFAULT_LINE_TOL_PX,
    erode_halo_px: int = DEFAULT_ERODE_HALO_PX,
    line_edge_thresh: float = DEFAULT_LINE_EDGE_THRESH,
    use_dark_ridge: bool = False,
    label_version: str = DEFAULT_CLEAN_LABEL_VERSION,
    v3_sigma_fine: float = DEFAULT_CLEAN_V3_SIGMA_FINE,
    v3_sigma_coarse: float = DEFAULT_CLEAN_V3_SIGMA_COARSE,
    v3_sigma_l1: float = DEFAULT_CLEAN_V3_SIGMA_L1,
    v3_tau_dmg: float = DEFAULT_CLEAN_V3_TAU_DMG,
    v3_tau_clean: float = DEFAULT_CLEAN_V3_TAU_CLEAN,
    v3_l1_clean_max: float = DEFAULT_CLEAN_V3_L1_CLEAN_MAX,
    v3_l1_dmg_min: float = DEFAULT_CLEAN_V3_L1_DMG_MIN,
) -> Dict[str, Any]:
    """Hitung label training 0-LPIPS `clean_mask_v2` / `v3` versi PyTorch FP32 (parity <= 1e-6 vs NumPy)."""
    import torch
    import torch.nn.functional as F

    if not isinstance(use_dark_ridge, (bool, np.bool_)):
        raise ValueError(f"use_dark_ridge wajib bool, diterima: {use_dark_ridge!r}")
    use_dr = bool(use_dark_ridge)
    sigma_f, tau_f, tol_i, erode_i, thresh_f = _validate_clean_v2_params(
        sigma=sigma,
        tau=tau,
        line_tol_px=line_tol_px,
        erode_halo_px=erode_halo_px,
        line_edge_thresh=line_edge_thresh,
    )
    lv_norm, sf_f, sc_f, sl1_f, td_f, tc_f, l1c_f, l1d_f = _validate_clean_v3_params(
        label_version=label_version,
        v3_sigma_fine=v3_sigma_fine,
        v3_sigma_coarse=v3_sigma_coarse,
        v3_sigma_l1=v3_sigma_l1,
        v3_tau_dmg=v3_tau_dmg,
        v3_tau_clean=v3_tau_clean,
        v3_l1_clean_max=v3_l1_clean_max,
        v3_l1_dmg_min=v3_l1_dmg_min,
    )
    if not isinstance(pred_base, torch.Tensor) or not isinstance(gt, torch.Tensor):
        raise ValueError("pred_base dan gt wajib torch.Tensor pada compute_clean_mask_v2_torch.")

    p_ndim = int(pred_base.ndim)
    g_ndim = int(gt.ndim)
    if p_ndim not in (3, 4) or p_ndim != g_ndim or tuple(pred_base.shape) != tuple(gt.shape):
        raise ValueError(
            f"pred_base ({tuple(pred_base.shape)}) dan gt ({tuple(gt.shape)}) wajib 3D/4D dengan shape identik."
        )

    dev = pred_base.device
    with torch.no_grad():
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            p_t = pred_base.detach()
            g_t = gt.detach().to(device=dev)
            p_t = (p_t.float() / 255.0) if p_t.dtype == torch.uint8 else p_t.float()
            g_t = (g_t.float() / 255.0) if g_t.dtype == torch.uint8 else g_t.float()
            if not bool(torch.isfinite(p_t).all().item()):
                raise ValueError("pred_base mengandung NaN/Inf pada compute_clean_mask_v2_torch.")
            if not bool(torch.isfinite(g_t).all().item()):
                raise ValueError("gt mengandung NaN/Inf pada compute_clean_mask_v2_torch.")

            if p_ndim == 3:
                if int(p_t.shape[0]) not in (1, 3):
                    raise ValueError(f"Input 3D wajib C in (1, 3), diterima shape={tuple(p_t.shape)}")
                p_t = p_t.unsqueeze(0)
                g_t = g_t.unsqueeze(0)
            else:
                if int(p_t.shape[1]) not in (1, 3):
                    raise ValueError(f"Input 4D wajib C in (1, 3), diterima shape={tuple(p_t.shape)}")

            if int(p_t.shape[-2]) < 1 or int(p_t.shape[-1]) < 1:
                raise ValueError(f"Dimensi spasial wajib >= 1, diterima shape={tuple(p_t.shape)}")

            p_t = p_t.clamp(0.0, 1.0)
            g_t = g_t.clamp(0.0, 1.0)

            if int(p_t.shape[1]) == 1:
                y_p = p_t
                y_g = g_t
            else:
                y_p = 0.299 * p_t[:, 0:1] + 0.587 * p_t[:, 1:2] + 0.114 * p_t[:, 2:3]
                y_g = 0.299 * g_t[:, 0:1] + 0.587 * g_t[:, 1:2] + 0.114 * g_t[:, 2:3]

            kx = torch.tensor(
                [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
                device=dev,
                dtype=torch.float32,
            ).view(1, 1, 3, 3)
            ky = kx.transpose(-1, -2).contiguous()

            def _sobel_mag(gray: torch.Tensor) -> torch.Tensor:
                gp = F.pad(gray, (1, 1, 1, 1), mode="replicate")
                gx = F.conv2d(gp, kx) * 0.25
                gy = F.conv2d(gp, ky) * 0.25
                return torch.sqrt(gx * gx + gy * gy)

            gt_line_b = _sobel_mag(y_g) > thresh_f
            base_line_b = _sobel_mag(y_p) > thresh_f
            gt_dr = None
            if use_dr:
                r_dr = DARK_RIDGE_BOX_RADIUS
                win_dr = 2 * r_dr + 1

                def _dark_ridge_t(gray: torch.Tensor) -> torch.Tensor:
                    local_bg = F.avg_pool2d(
                        F.pad(gray.to(dtype=torch.float64), (r_dr, r_dr, r_dr, r_dr), mode="replicate"),
                        kernel_size=win_dr,
                        stride=1,
                    ).to(dtype=torch.float32)
                    return (((local_bg - gray) >= DARK_RIDGE_DIFF_THRESH) & (gray <= DARK_RIDGE_LUMA_MAX)).to(
                        dtype=torch.float32
                    )

                gt_dr = _dark_ridge_t(y_g)
                base_dr = _dark_ridge_t(y_p)
                gt_line_b = gt_line_b | (gt_dr > 0.5)
                base_line_b = base_line_b | (base_dr > 0.5)

            gt_line = gt_line_b.to(dtype=torch.float32)
            base_line = base_line_b.to(dtype=torch.float32)

            def _dilate_t(mask: torch.Tensor, radius: int) -> torch.Tensor:
                if radius <= 0:
                    return mask
                return F.max_pool2d(
                    F.pad(mask, (radius, radius, radius, radius), mode="constant", value=0.0),
                    kernel_size=2 * radius + 1,
                    stride=1,
                )

            if lv_norm == "v3":
                c_in = int(p_t.shape[1])

                def _blur64_multi(x: torch.Tensor, sig: float) -> torch.Tensor:
                    k1d_np, rad_s = _gaussian_1d_kernel_np(sig)
                    k1d_s = torch.from_numpy(k1d_np).to(device=dev, dtype=torch.float64)
                    ch = int(x.shape[1])
                    kh_s = k1d_s.view(1, 1, -1, 1).expand(ch, 1, -1, 1).contiguous()
                    kw_s = k1d_s.view(1, 1, 1, -1).expand(ch, 1, 1, -1).contiguous()
                    xh = F.conv2d(F.pad(x, (0, 0, rad_s, rad_s), mode="replicate"), kh_s, groups=ch)
                    return F.conv2d(F.pad(xh, (rad_s, rad_s, 0, 0), mode="replicate"), kw_s, groups=ch)

                def _rgb_ssim_t(p64_in: torch.Tensor, g64_in: torch.Tensor, sig: float) -> torch.Tensor:
                    mu_p = _blur64_multi(p64_in, sig)
                    mu_g = _blur64_multi(g64_in, sig)
                    mu_p2 = mu_p * mu_p
                    mu_g2 = mu_g * mu_g
                    mu_pg = mu_p * mu_g
                    sig_p2 = torch.clamp(_blur64_multi(p64_in * p64_in, sig) - mu_p2, min=0.0)
                    sig_g2 = torch.clamp(_blur64_multi(g64_in * g64_in, sig) - mu_g2, min=0.0)
                    sig_pg = _blur64_multi(p64_in * g64_in, sig) - mu_pg
                    num = (2.0 * mu_pg + _SSIM_C1) * (2.0 * sig_pg + _SSIM_C2)
                    den = (mu_p2 + mu_g2 + _SSIM_C1) * (sig_p2 + sig_g2 + _SSIM_C2)
                    ssim_c = (num / den).clamp(-1.0, 1.0)
                    return ssim_c.mean(dim=1, keepdim=True).to(dtype=torch.float32)

                _ = c_in
                p64 = p_t.to(dtype=torch.float64)
                g64 = g_t.to(dtype=torch.float64)
                sim_fine = _rgb_ssim_t(p64, g64, sf_f)
                sim_coarse = _rgb_ssim_t(p64, g64, sc_f)
                sim_ms = torch.minimum(sim_fine, sim_coarse)

                l1_map = torch.abs(p64 - g64).mean(dim=1, keepdim=True)
                l1_blur = _blur64_multi(l1_map, sl1_f).to(dtype=torch.float32)

                d_raw = (sim_ms < td_f) | (l1_blur > l1d_f)

                base_line_dil = _dilate_t(base_line, tol_i)
                gt_line_dil = _dilate_t(gt_line, tol_i)
                gt_line_bool = gt_line > 0.5
                lm_fwd = gt_line_bool & (base_line_dil > 0.5)
                extra_base = ((base_line > 0.5) & (~(gt_line_dil > 0.5))).to(dtype=torch.float32)
                extra_base_dil = _dilate_t(extra_base, tol_i)
                lm_bidir_strict = lm_fwd & (~(extra_base_dil > 0.5))

                damaged_strict_b = d_raw & (~lm_bidir_strict)
                clean_line_strict_b = lm_bidir_strict & (~d_raw)
                clean_nl_strict_b = (
                    (~gt_line_bool)
                    & (sim_ms >= tc_f)
                    & (l1_blur <= l1c_f)
                    & (~d_raw)
                )
                clean_strict_b = clean_line_strict_b | clean_nl_strict_b
                ignore_b = (~damaged_strict_b) & (~clean_strict_b)

                damaged_strict = damaged_strict_b.to(dtype=torch.float32)
                clean_strict = clean_strict_b.to(dtype=torch.float32)
                clean_line_strict = clean_line_strict_b.to(dtype=torch.float32)
                ignore_mask_v3 = ignore_b.to(dtype=torch.float32)

                out: Dict[str, Any] = {
                    "damaged_v2": damaged_strict,
                    "clean_mask_v2": clean_strict,
                    "clean_line_v2": clean_line_strict,
                    "gt_line": gt_line,
                    "ssim_map": sim_ms,
                    "ignore_mask_v3": ignore_mask_v3,
                }
                if use_dr and gt_dr is not None:
                    out["eval_line"] = gt_dr
                    out["clean_eval_line_v2"] = gt_dr * clean_line_strict
                    out["ignore_eval_line_v3"] = gt_dr * ignore_mask_v3
                if p_ndim == 3:
                    out = {k: v.squeeze(0) for k, v in out.items()}
                return out

            k1d_np, rad = _gaussian_1d_kernel_np(sigma_f)
            k1d = torch.from_numpy(k1d_np).to(device=dev, dtype=torch.float64)
            kh = k1d.view(1, 1, -1, 1)
            kw = k1d.view(1, 1, 1, -1)

            def _blur64(x: torch.Tensor) -> torch.Tensor:
                xh = F.conv2d(F.pad(x, (0, 0, rad, rad), mode="replicate"), kh)
                return F.conv2d(F.pad(xh, (rad, rad, 0, 0), mode="replicate"), kw)

            y_p64 = y_p.to(dtype=torch.float64)
            y_g64 = y_g.to(dtype=torch.float64)
            mu_p = _blur64(y_p64)
            mu_g = _blur64(y_g64)
            mu_p2 = mu_p * mu_p
            mu_g2 = mu_g * mu_g
            mu_pg = mu_p * mu_g

            sig_p2 = torch.clamp(_blur64(y_p64 * y_p64) - mu_p2, min=0.0)
            sig_g2 = torch.clamp(_blur64(y_g64 * y_g64) - mu_g2, min=0.0)
            sig_pg = _blur64(y_p64 * y_g64) - mu_pg

            num = (2.0 * mu_pg + _SSIM_C1) * (2.0 * sig_pg + _SSIM_C2)
            den = (mu_p2 + mu_g2 + _SSIM_C1) * (sig_p2 + sig_g2 + _SSIM_C2)
            ssim_map = (num / den).clamp(-1.0, 1.0).to(dtype=torch.float32)

            base_line_dil = _dilate_t(base_line, tol_i)
            line_match = (gt_line > 0.5) & (base_line_dil > 0.5)
            clean_raw = (ssim_map >= tau_f) | line_match
            damaged_raw = (~clean_raw).to(dtype=torch.float32)

            if erode_i > 0:
                damaged_v2 = -F.max_pool2d(
                    F.pad(-damaged_raw, (erode_i, erode_i, erode_i, erode_i), mode="replicate"),
                    kernel_size=2 * erode_i + 1,
                    stride=1,
                )
            else:
                damaged_v2 = damaged_raw

            clean_mask_v2 = 1.0 - damaged_v2
            clean_line_v2 = gt_line * clean_mask_v2

            out = {
                "damaged_v2": damaged_v2,
                "clean_mask_v2": clean_mask_v2,
                "clean_line_v2": clean_line_v2,
                "gt_line": gt_line,
                "ssim_map": ssim_map,
            }
            if use_dr and gt_dr is not None:
                out["eval_line"] = gt_dr
                out["clean_eval_line_v2"] = gt_dr * clean_mask_v2
            if p_ndim == 3:
                out = {k: v.squeeze(0) for k, v in out.items()}
            return out


# --------------------------------------------------------------------------- Kalibrasi Split-Steril DS-Only


def _coerce_sample_to_numpy(val: Any) -> np.ndarray:
    if isinstance(val, np.ndarray):
        return val
    if hasattr(val, "detach") and hasattr(val, "cpu") and hasattr(val, "numpy"):
        return val.detach().cpu().numpy()
    return np.asarray(val)


def calibrate_clean_mask_v2_ds_only(
    samples: Sequence[Mapping[str, Any]],
    *,
    sigmas: Sequence[float] = (2.5, 3.0, 4.0),
    taus: Sequence[float] = (0.65, 0.72, 0.78),
    min_cln_line_recall: float = 0.75,
    max_dmg_frac: float = 0.25,
    line_tol_px: int = DEFAULT_LINE_TOL_PX,
    erode_halo_px: int = DEFAULT_ERODE_HALO_PX,
    line_edge_thresh: float = DEFAULT_LINE_EDGE_THRESH,
    use_dark_ridge: bool = False,
    min_ref_dmg_recall: float = 0.0,
    fail_on_infeasible: bool = False,
) -> Dict[str, Any]:
    """Kalibrasi split-steril (DS-only) untuk memilih `(sigma, tau)` pada 80/20 clip-disjoint DS.

    Fail-closed:
      - Menolak `samples`, `sigmas`, atau `taus` kosong.
      - Menolak jika ada sampel tanpa label seri atau dengan `series`/`Series_Group_ID`/`Series_ID` bukan `DEMON_SLAYER`
        atau `split` terlarang (`dev_unseen`, `ctrl_seen`, `hold24`, `val`, `test`, dsb.).
      - Jika `fail_on_infeasible=True` dan tidak ada kandidat feasible -> `ValueError`.
    """
    if not samples:
        raise ValueError("samples tidak boleh kosong pada calibrate_clean_mask_v2_ds_only.")
    if not sigmas:
        raise ValueError("sigmas tidak boleh kosong pada calibrate_clean_mask_v2_ds_only.")
    if not taus:
        raise ValueError("taus tidak boleh kosong pada calibrate_clean_mask_v2_ds_only.")
    if not isinstance(use_dark_ridge, (bool, np.bool_)):
        raise ValueError(f"use_dark_ridge wajib bool, diterima: {use_dark_ridge!r}")
    use_dr = bool(use_dark_ridge)
    if not isinstance(fail_on_infeasible, (bool, np.bool_)):
        raise ValueError(f"fail_on_infeasible wajib bool, diterima: {fail_on_infeasible!r}")
    fail_inf = bool(fail_on_infeasible)
    if isinstance(min_cln_line_recall, (bool, np.bool_)) or not math.isfinite(float(min_cln_line_recall)):
        raise ValueError(f"min_cln_line_recall tidak valid: {min_cln_line_recall!r}")
    min_rec_f = float(min_cln_line_recall)
    if min_rec_f < 0.0 or min_rec_f > 1.0:
        raise ValueError(f"min_cln_line_recall wajib dalam [0, 1], diterima: {min_cln_line_recall!r}")
    if isinstance(max_dmg_frac, (bool, np.bool_)) or not math.isfinite(float(max_dmg_frac)):
        raise ValueError(f"max_dmg_frac tidak valid: {max_dmg_frac!r}")
    max_dmg_f = float(max_dmg_frac)
    if max_dmg_f <= 0.0 or max_dmg_f > 1.0:
        raise ValueError(f"max_dmg_frac wajib dalam (0, 1], diterima: {max_dmg_frac!r}")
    if isinstance(min_ref_dmg_recall, (bool, np.bool_)) or not math.isfinite(float(min_ref_dmg_recall)):
        raise ValueError(f"min_ref_dmg_recall tidak valid: {min_ref_dmg_recall!r}")
    min_ref_rec_f = float(min_ref_dmg_recall)
    if min_ref_rec_f < 0.0 or min_ref_rec_f > 1.0:
        raise ValueError(f"min_ref_dmg_recall wajib dalam [0, 1], diterima: {min_ref_dmg_recall!r}")

    prepared = []
    clip_ids = set()
    has_all_ref_dmg = True
    for idx, sample in enumerate(samples):
        if not isinstance(sample, Mapping):
            raise ValueError(f"samples[{idx}] wajib Mapping, diterima: {type(sample).__name__}")
        seen_series: Dict[str, str] = {}
        for s_key in ("series", "Series_Group_ID", "series_group_id", "Series_ID"):
            raw_s = sample.get(s_key)
            if raw_s is not None:
                s_norm = str(raw_s).strip().upper()
                if not s_norm or s_norm not in _ALLOWED_DS_SERIES:
                    raise ValueError(
                        f"Pelanggaran sterilitas DS-only pada samples[{idx}]: {s_key}={raw_s!r} (hanya DEMON_SLAYER)."
                    )
                seen_series[s_key] = s_norm
        if not seen_series:
            raise ValueError(
                f"Pelanggaran sterilitas DS-only pada samples[{idx}]: metadata seri wajib ada "
                "(series / Series_Group_ID / series_group_id / Series_ID = 'DEMON_SLAYER', fail-closed)."
            )
        if len(set(seen_series.values())) > 1:
            raise ValueError(
                f"Konflik metadata seri pada samples[{idx}]: {seen_series!r}."
            )
        split_name = sample.get("split")
        if split_name is not None:
            sp_norm = str(split_name).strip().lower()
            if sp_norm in _FORBIDDEN_CALIB_SPLITS:
                raise ValueError(
                    f"Pelanggaran sterilitas split pada samples[{idx}]: split={split_name!r} dilarang untuk kalibrasi."
                )
        if "pred_base" not in sample or "gt" not in sample:
            raise ValueError(f"samples[{idx}] wajib memiliki kunci 'pred_base' dan 'gt'.")
        cid = sample.get("clip_id")
        if cid is not None:
            clip_ids.add(str(cid))
        pb_np = _coerce_sample_to_numpy(sample["pred_base"])
        gt_np = _coerce_sample_to_numpy(sample["gt"])
        ref_raw = sample.get("ref_damaged")
        ref_np = None
        if ref_raw is not None:
            ref_np = (_coerce_sample_to_numpy(ref_raw).astype(np.float32) > 0.5)
        else:
            has_all_ref_dmg = False
        prepared.append((pb_np, gt_np, ref_np))

    if min_ref_rec_f > 0.0 and not has_all_ref_dmg:
        raise ValueError(
            "min_ref_dmg_recall > 0.0 mewajibkan kunci 'ref_damaged' tersedia pada seluruh sampel (fail-closed)."
        )

    grid_results = []
    for s in sigmas:
        for t in taus:
            s_f, t_f, _, _, _ = _validate_clean_v2_params(
                sigma=float(s),
                tau=float(t),
                line_tol_px=line_tol_px,
                erode_halo_px=erode_halo_px,
                line_edge_thresh=line_edge_thresh,
            )
            total_px = 0
            dmg_px = 0
            gt_line_px = 0
            cln_line_px = 0
            ref_tp = 0
            ref_pos = 0
            ref_union = 0
            # Metrik dark-ridge WF #34 saat use_dark_ridge=True & ref_damaged tersedia
            cln_eval_line_num = 0
            cln_eval_line_den = 0
            cln_union_line_num = 0
            cln_union_line_den = 0
            dmg_eval_line_num = 0
            dmg_eval_line_den = 0

            for pb_np, gt_np, ref_np in prepared:
                res = compute_clean_mask_v2_numpy(
                    pb_np,
                    gt_np,
                    sigma=s_f,
                    tau=t_f,
                    line_tol_px=line_tol_px,
                    erode_halo_px=erode_halo_px,
                    line_edge_thresh=line_edge_thresh,
                    use_dark_ridge=use_dr,
                )
                dmg_b = res["damaged_v2"] > 0.5
                cln_b = res["clean_mask_v2"] > 0.5
                gtl_b = res["gt_line"] > 0.5
                clnl_b = res["clean_line_v2"] > 0.5

                total_px += int(dmg_b.size)
                dmg_px += int(np.sum(dmg_b))
                gt_line_px += int(np.sum(gtl_b))
                cln_line_px += int(np.sum(clnl_b))

                if has_all_ref_dmg and ref_np is not None:
                    ref_b = ref_np.reshape(dmg_b.shape)
                    not_ref_b = ~ref_b
                    ref_tp += int(np.sum(dmg_b & ref_b))
                    ref_pos += int(np.sum(ref_b))
                    ref_union += int(np.sum(dmg_b | ref_b))
                    if use_dr and "eval_line" in res:
                        evl_b = res["eval_line"] > 0.5
                        evl_cln_ref = evl_b & not_ref_b
                        cln_eval_line_den += int(np.sum(evl_cln_ref))
                        cln_eval_line_num += int(np.sum(evl_cln_ref & cln_b))
                        union_cln_ref = gtl_b & not_ref_b
                        cln_union_line_den += int(np.sum(union_cln_ref))
                        cln_union_line_num += int(np.sum(union_cln_ref & cln_b))
                        evl_dmg_ref = evl_b & ref_b
                        dmg_eval_line_den += int(np.sum(evl_dmg_ref))
                        dmg_eval_line_num += int(np.sum(evl_dmg_ref & dmg_b))

            dmg_frac = float(dmg_px) / float(max(1, total_px))
            cln_line_recall = (float(cln_line_px) / float(gt_line_px)) if gt_line_px > 0 else 1.0
            entry: Dict[str, Any] = {
                "sigma": float(s_f),
                "tau": float(t_f),
                "cln_line_recall": float(cln_line_recall),
                "dmg_frac": float(dmg_frac),
            }
            if has_all_ref_dmg:
                ref_dmg_recall = (float(ref_tp) / float(ref_pos)) if ref_pos > 0 else 1.0
                ref_dmg_iou = (float(ref_tp) / float(ref_union)) if ref_union > 0 else 1.0
                entry["ref_dmg_recall"] = float(ref_dmg_recall)
                entry["ref_dmg_iou"] = float(ref_dmg_iou)
                if use_dr:
                    cln_eval_line_recall = (
                        (float(cln_eval_line_num) / float(cln_eval_line_den)) if cln_eval_line_den > 0 else 1.0
                    )
                    cln_union_line_recall = (
                        (float(cln_union_line_num) / float(cln_union_line_den)) if cln_union_line_den > 0 else 1.0
                    )
                    dmg_eval_line_recall = (
                        (float(dmg_eval_line_num) / float(dmg_eval_line_den)) if dmg_eval_line_den > 0 else 1.0
                    )
                    entry["cln_eval_line_recall"] = float(cln_eval_line_recall)
                    entry["cln_union_line_recall"] = float(cln_union_line_recall)
                    entry["dmg_eval_line_recall"] = float(dmg_eval_line_recall)
                    primary_line_rec = cln_eval_line_recall
                else:
                    primary_line_rec = cln_line_recall
                feasible = bool(
                    (primary_line_rec >= min_rec_f)
                    and (dmg_frac <= max_dmg_f)
                    and (ref_dmg_recall >= min_ref_rec_f)
                )
                violation = (
                    max(0.0, min_rec_f - primary_line_rec)
                    + max(0.0, dmg_frac - max_dmg_f)
                    + max(0.0, min_ref_rec_f - ref_dmg_recall)
                )
            else:
                feasible = bool((cln_line_recall >= min_rec_f) and (dmg_frac <= max_dmg_f))
                violation = max(0.0, min_rec_f - cln_line_recall) + max(0.0, dmg_frac - max_dmg_f)
            entry["feasible"] = feasible
            entry["violation"] = float(violation)
            grid_results.append(entry)

    feasible_entries = [e for e in grid_results if e["feasible"]]
    if not feasible_entries and fail_inf:
        raise ValueError(
            "Tidak ada kandidat (sigma, tau) yang memenuhi syarat kalibrasi pada calibrate_clean_mask_v2_ds_only "
            "(fail_on_infeasible=True)."
        )
    if feasible_entries:
        if has_all_ref_dmg:
            selected = max(
                feasible_entries,
                key=lambda e: (
                    e["ref_dmg_iou"],
                    e.get("cln_eval_line_recall", e["cln_line_recall"]),
                    -e["sigma"],
                    -e["tau"],
                ),
            )
        else:
            selected = max(
                feasible_entries,
                key=lambda e: (e["dmg_frac"], e["cln_line_recall"], -e["sigma"], -e["tau"]),
            )
    else:
        selected = min(
            grid_results,
            key=lambda e: (
                e["violation"],
                -e.get("cln_eval_line_recall", e["cln_line_recall"]),
                e["dmg_frac"],
                e["sigma"],
                e["tau"],
            ),
        )

    return {
        "schema_version": CLEAN_MASK_V2_SCHEMA_VERSION,
        "selected": dict(selected),
        "grid": grid_results,
        "n_samples": len(prepared),
        "n_unique_clips": len(clip_ids),
        "constraints": {
            "min_cln_line_recall": float(min_rec_f),
            "max_dmg_frac": float(max_dmg_f),
            "use_dark_ridge": bool(use_dr),
            "min_ref_dmg_recall": float(min_ref_rec_f),
            "fail_on_infeasible": bool(fail_inf),
        },
    }


_V3_SENSITIVITY_REF_KEYS: Tuple[str, ...] = ("ref_damaged_25", "ref_damaged_50", "ref_damaged_er2")


def _validate_v3_ref_mask_np(
    raw_val: Any,
    *,
    key: str,
    pb_shape: Tuple[int, ...],
    tag: str,
    idx: int,
) -> np.ndarray:
    """Validasi `ref_damaged*` fail-closed: finite dan shape `(H, W)` atau `(1, H, W)` (atau `(B, 1, H, W)` untuk 4D)."""
    arr = _coerce_sample_to_numpy(raw_val)
    arr_f = arr.astype(np.float32, copy=False)
    if not bool(np.all(np.isfinite(arr_f))):
        raise ValueError(
            f"Mask referensi {key!r} pada {tag}[{idx}] mengandung NaN/Inf (fail-closed)."
        )
    if len(pb_shape) not in (3, 4):
        raise ValueError(
            f"pred_base pada {tag}[{idx}] wajib 3D/4D, diterima shape={pb_shape}."
        )
    h_exp, w_exp = int(pb_shape[-2]), int(pb_shape[-1])
    if len(pb_shape) == 3:
        valid_shapes = ((h_exp, w_exp), (1, h_exp, w_exp))
    else:
        b_exp = int(pb_shape[0])
        if b_exp == 1:
            valid_shapes = ((h_exp, w_exp), (1, h_exp, w_exp), (1, 1, h_exp, w_exp))
        else:
            valid_shapes = ((b_exp, 1, h_exp, w_exp),)
    if tuple(arr_f.shape) not in valid_shapes:
        raise ValueError(
            f"Shape mask referensi {key!r} ({tuple(arr_f.shape)}) pada {tag}[{idx}] tidak cocok "
            f"dengan dimensi spasial yang diizinkan {valid_shapes} (fail-closed)."
        )
    return arr_f > 0.5


def _prepare_v3_ds_only_samples(
    samples: Sequence[Mapping[str, Any]],
    *,
    tag: str,
    require_clip_id: bool,
) -> Tuple[list[Dict[str, Any]], set[str], Tuple[str, ...]]:
    if not samples:
        raise ValueError(f"{tag} tidak boleh kosong pada calibrate_clean_mask_v3_ds_only.")
    prepared: list[Dict[str, Any]] = []
    clip_ids: set[str] = set()
    sens_present = {k: True for k in _V3_SENSITIVITY_REF_KEYS}

    for idx, sample in enumerate(samples):
        if not isinstance(sample, Mapping):
            raise ValueError(f"{tag}[{idx}] wajib Mapping, diterima: {type(sample).__name__}")
        seen_series: Dict[str, str] = {}
        for s_key in ("series", "Series_Group_ID", "series_group_id", "Series_ID"):
            raw_s = sample.get(s_key)
            if raw_s is not None:
                s_norm = str(raw_s).strip().upper()
                if not s_norm or s_norm not in _ALLOWED_DS_SERIES:
                    raise ValueError(
                        f"Pelanggaran sterilitas DS-only pada {tag}[{idx}]: {s_key}={raw_s!r} (hanya DEMON_SLAYER)."
                    )
                seen_series[s_key] = s_norm
        if not seen_series:
            raise ValueError(
                f"Pelanggaran sterilitas DS-only pada {tag}[{idx}]: metadata seri wajib ada "
                "(series / Series_Group_ID / series_group_id / Series_ID = 'DEMON_SLAYER', fail-closed)."
            )
        if len(set(seen_series.values())) > 1:
            raise ValueError(f"Konflik metadata seri pada {tag}[{idx}]: {seen_series!r}.")

        split_name = sample.get("split")
        if split_name is not None:
            sp_norm = str(split_name).strip().lower()
            if sp_norm in _FORBIDDEN_CALIB_SPLITS:
                raise ValueError(
                    f"Pelanggaran sterilitas split pada {tag}[{idx}]: split={split_name!r} dilarang untuk kalibrasi."
                )

        if "pred_base" not in sample or "gt" not in sample:
            raise ValueError(f"{tag}[{idx}] wajib memiliki kunci 'pred_base' dan 'gt'.")
        if "ref_damaged" not in sample or sample.get("ref_damaged") is None:
            raise ValueError(
                f"{tag}[{idx}] wajib memiliki kunci 'ref_damaged' pada calibrate_clean_mask_v3_ds_only (fail-closed)."
            )

        cid_raw = sample.get("clip_id")
        if cid_raw is not None and str(cid_raw).strip():
            clip_ids.add(str(cid_raw).strip())
        elif require_clip_id:
            raise ValueError(
                f"{tag}[{idx}] wajib memiliki 'clip_id' non-kosong saat samples_check diberikan (fail-closed)."
            )

        pb_np = _coerce_sample_to_numpy(sample["pred_base"])
        gt_np = _coerce_sample_to_numpy(sample["gt"])
        ref_np = _validate_v3_ref_mask_np(
            sample["ref_damaged"], key="ref_damaged", pb_shape=tuple(pb_np.shape), tag=tag, idx=idx
        )

        sens_maps: Dict[str, np.ndarray] = {}
        for sk in _V3_SENSITIVITY_REF_KEYS:
            sv = sample.get(sk)
            if sv is not None:
                sens_maps[sk] = _validate_v3_ref_mask_np(
                    sv, key=sk, pb_shape=tuple(pb_np.shape), tag=tag, idx=idx
                )
            else:
                sens_present[sk] = False

        prepared.append(
            {
                "pred_base": pb_np,
                "gt": gt_np,
                "ref_damaged": ref_np,
                "sens": sens_maps,
            }
        )

    active_sens = tuple(k for k in _V3_SENSITIVITY_REF_KEYS if sens_present[k])
    return prepared, clip_ids, active_sens


def _eval_v3_candidate_metrics(
    prepared: Sequence[Dict[str, Any]],
    *,
    tau_dmg: float,
    tau_clean: float,
    l1_clean_max: float,
    l1_dmg_min: float,
    v3_sigma_fine: float,
    v3_sigma_coarse: float,
    v3_sigma_l1: float,
    line_tol_px: int,
    line_edge_thresh: float,
    use_dark_ridge: bool,
    active_sens: Tuple[str, ...],
) -> Dict[str, Any]:
    def _init_acc() -> Dict[str, int]:
        return {
            "total_px": 0,
            "dmg_px": 0,
            "cln_px": 0,
            "ign_px": 0,
            "cln_evl_pred": 0,
            "cln_evl_tp": 0,
            "true_cln_eln": 0,
            "true_cln_eln_cln": 0,
            "true_cln_eln_ign": 0,
            "true_cln_eln_dmg": 0,
            "true_dmg_eln": 0,
            "true_dmg_eln_cln": 0,
            "true_dmg_eln_ign": 0,
            "true_dmg_eln_dmg": 0,
            "cln_nl_pred": 0,
            "cln_nl_tp": 0,
            "true_cln_nl": 0,
            "dmg_tp": 0,
            "ref_dmg_pos": 0,
            "dmg_union": 0,
        }

    def _accumulate(acc: Dict[str, int], dmg_b: np.ndarray, cln_b: np.ndarray, clnl_b: np.ndarray, ign_b: np.ndarray, gtl_b: np.ndarray, evl_b: np.ndarray, cln_evl_b: np.ndarray, ref_b: np.ndarray) -> None:
        not_ref_b = ~ref_b
        cln_nl_b = cln_b & (~clnl_b)

        acc["total_px"] += int(dmg_b.size)
        acc["dmg_px"] += int(np.sum(dmg_b))
        acc["cln_px"] += int(np.sum(cln_b))
        acc["ign_px"] += int(np.sum(ign_b))

        acc["cln_evl_pred"] += int(np.sum(cln_evl_b))
        acc["cln_evl_tp"] += int(np.sum(cln_evl_b & not_ref_b))

        true_cln_eln = evl_b & not_ref_b
        acc["true_cln_eln"] += int(np.sum(true_cln_eln))
        acc["true_cln_eln_cln"] += int(np.sum(true_cln_eln & cln_b))
        acc["true_cln_eln_ign"] += int(np.sum(true_cln_eln & ign_b))
        acc["true_cln_eln_dmg"] += int(np.sum(true_cln_eln & dmg_b))

        true_dmg_eln = evl_b & ref_b
        acc["true_dmg_eln"] += int(np.sum(true_dmg_eln))
        acc["true_dmg_eln_cln"] += int(np.sum(true_dmg_eln & cln_b))
        acc["true_dmg_eln_ign"] += int(np.sum(true_dmg_eln & ign_b))
        acc["true_dmg_eln_dmg"] += int(np.sum(true_dmg_eln & dmg_b))

        true_cln_nl = (~gtl_b) & not_ref_b
        acc["cln_nl_pred"] += int(np.sum(cln_nl_b))
        acc["cln_nl_tp"] += int(np.sum(cln_nl_b & not_ref_b))
        acc["true_cln_nl"] += int(np.sum(true_cln_nl))

        acc["dmg_tp"] += int(np.sum(dmg_b & ref_b))
        acc["ref_dmg_pos"] += int(np.sum(ref_b))
        acc["dmg_union"] += int(np.sum(dmg_b | ref_b))

    def _finalize(acc: Dict[str, int]) -> Dict[str, Any]:
        tot = max(1, acc["total_px"])
        eln_prec = (float(acc["cln_evl_tp"]) / float(acc["cln_evl_pred"])) if acc["cln_evl_pred"] > 0 else 0.0
        eln_rec = (float(acc["true_cln_eln_cln"]) / float(acc["true_cln_eln"])) if acc["true_cln_eln"] > 0 else 1.0
        nl_prec = (float(acc["cln_nl_tp"]) / float(acc["cln_nl_pred"])) if acc["cln_nl_pred"] > 0 else 0.0
        nl_rec = (float(acc["cln_nl_tp"]) / float(acc["true_cln_nl"])) if acc["true_cln_nl"] > 0 else 1.0
        dmg_prec = (float(acc["dmg_tp"]) / float(acc["dmg_px"])) if acc["dmg_px"] > 0 else 0.0
        dmg_rec = (float(acc["dmg_tp"]) / float(acc["ref_dmg_pos"])) if acc["ref_dmg_pos"] > 0 else 1.0
        dmg_iou = (float(acc["dmg_tp"]) / float(acc["dmg_union"])) if acc["dmg_union"] > 0 else 1.0

        tce = acc["true_cln_eln"]
        tde = acc["true_dmg_eln"]
        true_cln_eln_bd = {
            "cln": (float(acc["true_cln_eln_cln"]) / float(tce)) if tce > 0 else 1.0,
            "ign": (float(acc["true_cln_eln_ign"]) / float(tce)) if tce > 0 else 0.0,
            "dmg": (float(acc["true_cln_eln_dmg"]) / float(tce)) if tce > 0 else 0.0,
        }
        true_dmg_eln_bd = {
            "cln": (float(acc["true_dmg_eln_cln"]) / float(tde)) if tde > 0 else 0.0,
            "ign": (float(acc["true_dmg_eln_ign"]) / float(tde)) if tde > 0 else 0.0,
            "dmg": (float(acc["true_dmg_eln_dmg"]) / float(tde)) if tde > 0 else 1.0,
        }
        return {
            "eln_prec": float(eln_prec),
            "eln_rec": float(eln_rec),
            "nl_prec": float(nl_prec),
            "nl_rec": float(nl_rec),
            "dmg_prec": float(dmg_prec),
            "dmg_rec": float(dmg_rec),
            "dmg_iou": float(dmg_iou),
            "dmg_frac": float(acc["dmg_px"]) / float(tot),
            "cln_frac": float(acc["cln_px"]) / float(tot),
            "ign_frac": float(acc["ign_px"]) / float(tot),
            "true_cln_eln_poison_dmg": float(true_cln_eln_bd["dmg"]),
            "true_cln_eln_breakdown": true_cln_eln_bd,
            "true_dmg_eln_breakdown": true_dmg_eln_bd,
        }

    main_acc = _init_acc()
    sens_accs = {k: _init_acc() for k in active_sens}

    for item in prepared:
        res = compute_clean_mask_v2_numpy(
            item["pred_base"],
            item["gt"],
            line_tol_px=line_tol_px,
            line_edge_thresh=line_edge_thresh,
            use_dark_ridge=use_dark_ridge,
            label_version="v3",
            v3_sigma_fine=v3_sigma_fine,
            v3_sigma_coarse=v3_sigma_coarse,
            v3_sigma_l1=v3_sigma_l1,
            v3_tau_dmg=tau_dmg,
            v3_tau_clean=tau_clean,
            v3_l1_clean_max=l1_clean_max,
            v3_l1_dmg_min=l1_dmg_min,
        )
        dmg_b = res["damaged_v2"] > 0.5
        cln_b = res["clean_mask_v2"] > 0.5
        clnl_b = res["clean_line_v2"] > 0.5
        ign_b = res["ignore_mask_v3"] > 0.5
        gtl_b = res["gt_line"] > 0.5
        evl_b = (res["eval_line"] > 0.5) if ("eval_line" in res) else gtl_b
        cln_evl_b = (res["clean_eval_line_v2"] > 0.5) if ("clean_eval_line_v2" in res) else (evl_b & clnl_b)

        def _align_ref_to_dmg(mask_b: np.ndarray, key_name: str) -> np.ndarray:
            if tuple(mask_b.shape) == tuple(dmg_b.shape):
                return mask_b
            if (
                dmg_b.ndim == 3
                and int(dmg_b.shape[0]) == 1
                and tuple(mask_b.shape) == (int(dmg_b.shape[1]), int(dmg_b.shape[2]))
            ):
                return mask_b[None, ...]
            if (
                dmg_b.ndim == 4
                and int(dmg_b.shape[0]) == 1
                and int(dmg_b.shape[1]) == 1
                and tuple(mask_b.shape)
                in (
                    (int(dmg_b.shape[2]), int(dmg_b.shape[3])),
                    (1, int(dmg_b.shape[2]), int(dmg_b.shape[3])),
                )
            ):
                return mask_b.reshape(dmg_b.shape)
            raise ValueError(
                f"Shape {key_name!r} ({tuple(mask_b.shape)}) tidak cocok dengan dmg_b ({tuple(dmg_b.shape)})."
            )

        ref_b = _align_ref_to_dmg(item["ref_damaged"], "ref_damaged")
        _accumulate(main_acc, dmg_b, cln_b, clnl_b, ign_b, gtl_b, evl_b, cln_evl_b, ref_b)
        for sk in active_sens:
            sref_b = _align_ref_to_dmg(item["sens"][sk], sk)
            _accumulate(sens_accs[sk], dmg_b, cln_b, clnl_b, ign_b, gtl_b, evl_b, cln_evl_b, sref_b)

    out = _finalize(main_acc)
    if active_sens:
        out["sensitivity"] = {sk: _finalize(sens_accs[sk]) for sk in active_sens}
    return out


def calibrate_clean_mask_v3_ds_only(
    samples_select: Sequence[Mapping[str, Any]],
    *,
    samples_check: Optional[Sequence[Mapping[str, Any]]] = None,
    tau_dmgs: Sequence[float] = (0.72, 0.75),
    tau_cleans: Sequence[float] = (0.88, 0.90),
    l1_clean_maxs: Sequence[float] = (0.025, 0.03),
    l1_dmg_mins: Sequence[float] = (0.06, 0.08),
    v3_sigma_fine: float = DEFAULT_CLEAN_V3_SIGMA_FINE,
    v3_sigma_coarse: float = DEFAULT_CLEAN_V3_SIGMA_COARSE,
    v3_sigma_l1: float = DEFAULT_CLEAN_V3_SIGMA_L1,
    line_tol_px: int = DEFAULT_LINE_TOL_PX,
    line_edge_thresh: float = DEFAULT_LINE_EDGE_THRESH,
    use_dark_ridge: bool = True,
    min_eln_prec: float = 0.90,
    min_eln_rec: float = 0.30,
    min_nl_prec: float = 0.80,
    min_nl_rec: float = 0.50,
    min_dmg_prec: float = 0.85,
    min_dmg_rec: float = 0.70,
    max_ign_frac: float = 0.35,
    stability_slack: float = 0.03,
    fail_on_infeasible: bool = True,
    require_stability_check: bool = False,
) -> Dict[str, Any]:
    """Kalibrasi split-steril (DS-only, 3-kelas v3) dengan validasi stabilitas clip-disjoint `samples_check`.

    Fail-closed:
      - Menolak seri non-DEMON_SLAYER, tanpa metadata seri, split terlarang, tanpa `ref_damaged`,
        `ref_damaged*` non-finite/shape tak cocok, atau overlap `clip_id` antara `samples_select` dan `samples_check`.
      - Jika `require_stability_check=True` dan `samples_check is None` -> `ValueError` fail-closed.
      - Memilih kandidat feasible dengan `dmg_iou` tertinggi (tie-break `eln_rec`, lalu `true_cln_eln_poison_dmg` terendah).
      - Memeriksa stabilitas kandidat terpilih pada `samples_check` dengan kelonggaran `stability_slack`.
    """
    if not tau_dmgs or not tau_cleans or not l1_clean_maxs or not l1_dmg_mins:
        raise ValueError("Grid tau_dmgs/tau_cleans/l1_clean_maxs/l1_dmg_mins tidak boleh kosong.")
    if not isinstance(use_dark_ridge, (bool, np.bool_)):
        raise ValueError(f"use_dark_ridge wajib bool, diterima: {use_dark_ridge!r}")
    if not isinstance(fail_on_infeasible, (bool, np.bool_)):
        raise ValueError(f"fail_on_infeasible wajib bool, diterima: {fail_on_infeasible!r}")
    if not isinstance(require_stability_check, (bool, np.bool_)):
        raise ValueError(f"require_stability_check wajib bool, diterima: {require_stability_check!r}")
    use_dr = bool(use_dark_ridge)
    fail_inf = bool(fail_on_infeasible)
    req_stab = bool(require_stability_check)
    if req_stab and samples_check is None:
        raise ValueError(
            "require_stability_check=True mewajibkan samples_check tidak None pada calibrate_clean_mask_v3_ds_only "
            "(fail-closed)."
        )

    def _chk_01(val: Any, name: str) -> float:
        if isinstance(val, (bool, np.bool_)):
            raise ValueError(f"{name} wajib float finite dalam [0, 1], bukan bool: {val!r}")
        f = float(val)
        if not math.isfinite(f) or f < 0.0 or f > 1.0:
            raise ValueError(f"{name} wajib float finite dalam [0, 1], diterima: {val!r}")
        return f

    m_ep = _chk_01(min_eln_prec, "min_eln_prec")
    m_er = _chk_01(min_eln_rec, "min_eln_rec")
    m_np = _chk_01(min_nl_prec, "min_nl_prec")
    m_nr = _chk_01(min_nl_rec, "min_nl_rec")
    m_dp = _chk_01(min_dmg_prec, "min_dmg_prec")
    m_dr = _chk_01(min_dmg_rec, "min_dmg_rec")
    m_ig = _chk_01(max_ign_frac, "max_ign_frac")
    slack = _chk_01(stability_slack, "stability_slack")

    has_check = samples_check is not None
    prep_sel, sel_cids, sel_sens = _prepare_v3_ds_only_samples(
        samples_select, tag="samples_select", require_clip_id=has_check
    )
    prep_chk: Optional[list[Dict[str, Any]]] = None
    chk_cids: set[str] = set()
    chk_sens: Tuple[str, ...] = ()
    if has_check and samples_check is not None:
        prep_chk, chk_cids, chk_sens = _prepare_v3_ds_only_samples(
            samples_check, tag="samples_check", require_clip_id=True
        )
        overlap = sel_cids & chk_cids
        if overlap:
            raise ValueError(
                f"Pelanggaran sterilitas clip-disjoint antara samples_select dan samples_check: "
                f"overlap clip_id={sorted(overlap)[:5]} (total={len(overlap)})."
            )

    grid_results: list[Dict[str, Any]] = []
    for td_raw in tau_dmgs:
        for tc_raw in tau_cleans:
            for l1c_raw in l1_clean_maxs:
                for l1d_raw in l1_dmg_mins:
                    td_f = float(td_raw)
                    tc_f = float(tc_raw)
                    l1c_f = float(l1c_raw)
                    l1d_f = float(l1d_raw)
                    if tc_f < td_f or l1c_f > l1d_f:
                        continue
                    _validate_clean_v3_params(
                        label_version="v3",
                        v3_sigma_fine=v3_sigma_fine,
                        v3_sigma_coarse=v3_sigma_coarse,
                        v3_sigma_l1=v3_sigma_l1,
                        v3_tau_dmg=td_f,
                        v3_tau_clean=tc_f,
                        v3_l1_clean_max=l1c_f,
                        v3_l1_dmg_min=l1d_f,
                    )
                    metrics = _eval_v3_candidate_metrics(
                        prep_sel,
                        tau_dmg=td_f,
                        tau_clean=tc_f,
                        l1_clean_max=l1c_f,
                        l1_dmg_min=l1d_f,
                        v3_sigma_fine=float(v3_sigma_fine),
                        v3_sigma_coarse=float(v3_sigma_coarse),
                        v3_sigma_l1=float(v3_sigma_l1),
                        line_tol_px=line_tol_px,
                        line_edge_thresh=line_edge_thresh,
                        use_dark_ridge=use_dr,
                        active_sens=sel_sens,
                    )
                    feasible = bool(
                        (metrics["eln_prec"] >= m_ep)
                        and (metrics["eln_rec"] >= m_er)
                        and (metrics["nl_prec"] >= m_np)
                        and (metrics["nl_rec"] >= m_nr)
                        and (metrics["dmg_prec"] >= m_dp)
                        and (metrics["dmg_rec"] >= m_dr)
                        and (metrics["ign_frac"] <= m_ig)
                    )
                    violation = (
                        max(0.0, m_ep - metrics["eln_prec"])
                        + max(0.0, m_er - metrics["eln_rec"])
                        + max(0.0, m_np - metrics["nl_prec"])
                        + max(0.0, m_nr - metrics["nl_rec"])
                        + max(0.0, m_dp - metrics["dmg_prec"])
                        + max(0.0, m_dr - metrics["dmg_rec"])
                        + max(0.0, metrics["ign_frac"] - m_ig)
                    )
                    entry: Dict[str, Any] = {
                        "tau_dmg": td_f,
                        "tau_clean": tc_f,
                        "l1_clean_max": l1c_f,
                        "l1_dmg_min": l1d_f,
                        "v3_sigma_fine": float(v3_sigma_fine),
                        "v3_sigma_coarse": float(v3_sigma_coarse),
                        "v3_sigma_l1": float(v3_sigma_l1),
                        **metrics,
                        "feasible": feasible,
                        "violation": float(violation),
                    }
                    grid_results.append(entry)

    if not grid_results:
        raise ValueError("Tidak ada kombinasi grid v3 yang valid (tau_clean >= tau_dmg & l1_clean_max <= l1_dmg_min).")

    feasible_entries = [e for e in grid_results if e["feasible"]]
    if not feasible_entries and fail_inf:
        raise ValueError(
            "Tidak ada kandidat v3 yang memenuhi syarat kalibrasi pada calibrate_clean_mask_v3_ds_only "
            "(fail_on_infeasible=True)."
        )

    if feasible_entries:
        selected = max(
            feasible_entries,
            key=lambda e: (
                e["dmg_iou"],
                e["eln_rec"],
                -e["true_cln_eln_poison_dmg"],
                -e["tau_dmg"],
                -e["tau_clean"],
                -e["l1_clean_max"],
                -e["l1_dmg_min"],
            ),
        )
    else:
        selected = min(
            grid_results,
            key=lambda e: (
                e["violation"],
                -e["dmg_iou"],
                -e["eln_rec"],
                e["true_cln_eln_poison_dmg"],
            ),
        )

    check_metrics: Optional[Dict[str, Any]] = None
    stability_passed: Optional[bool] = None
    if prep_chk is not None:
        check_metrics = _eval_v3_candidate_metrics(
            prep_chk,
            tau_dmg=selected["tau_dmg"],
            tau_clean=selected["tau_clean"],
            l1_clean_max=selected["l1_clean_max"],
            l1_dmg_min=selected["l1_dmg_min"],
            v3_sigma_fine=float(v3_sigma_fine),
            v3_sigma_coarse=float(v3_sigma_coarse),
            v3_sigma_l1=float(v3_sigma_l1),
            line_tol_px=line_tol_px,
            line_edge_thresh=line_edge_thresh,
            use_dark_ridge=use_dr,
            active_sens=chk_sens,
        )
        stability_passed = bool(
            (check_metrics["eln_prec"] >= m_ep - slack)
            and (check_metrics["eln_rec"] >= m_er - slack)
            and (check_metrics["nl_prec"] >= m_np - slack)
            and (check_metrics["nl_rec"] >= m_nr - slack)
            and (check_metrics["dmg_prec"] >= m_dp - slack)
            and (check_metrics["dmg_rec"] >= m_dr - slack)
            and (check_metrics["ign_frac"] <= m_ig + slack)
        )
        if not stability_passed and fail_inf:
            raise ValueError(
                "Kandidat v3 terpilih gagal cek stabilitas pada samples_check "
                f"(stability_slack={slack}, fail_on_infeasible=True): {check_metrics!r}"
            )

    return {
        "schema_version": CLEAN_MASK_V3_SCHEMA_VERSION,
        "selected": dict(selected),
        "grid": grid_results,
        "check_metrics": check_metrics,
        "stability_passed": stability_passed,
        "n_samples_select": len(prep_sel),
        "n_unique_clips_select": len(sel_cids),
        "n_samples_check": len(prep_chk) if prep_chk is not None else 0,
        "n_unique_clips_check": len(chk_cids),
        "constraints": {
            "min_eln_prec": m_ep,
            "min_eln_rec": m_er,
            "min_nl_prec": m_np,
            "min_nl_rec": m_nr,
            "min_dmg_prec": m_dp,
            "min_dmg_rec": m_dr,
            "max_ign_frac": m_ig,
            "stability_slack": slack,
            "use_dark_ridge": use_dr,
            "fail_on_infeasible": fail_inf,
            "require_stability_check": req_stab,
        },
    }


__all__ = [
    "CLEAN_MASK_V2_SCHEMA_VERSION",
    "CLEAN_MASK_V3_SCHEMA_VERSION",
    "VALID_CLEAN_LABEL_VERSIONS",
    "DEFAULT_CLEAN_LABEL_VERSION",
    "DEFAULT_CLEAN_V2_SIGMA",
    "DEFAULT_CLEAN_V2_TAU",
    "DEFAULT_CLEAN_V3_SIGMA_FINE",
    "DEFAULT_CLEAN_V3_SIGMA_COARSE",
    "DEFAULT_CLEAN_V3_SIGMA_L1",
    "DEFAULT_CLEAN_V3_TAU_DMG",
    "DEFAULT_CLEAN_V3_TAU_CLEAN",
    "DEFAULT_CLEAN_V3_L1_CLEAN_MAX",
    "DEFAULT_CLEAN_V3_L1_DMG_MIN",
    "DEFAULT_LINE_TOL_PX",
    "DEFAULT_ERODE_HALO_PX",
    "DEFAULT_LINE_EDGE_THRESH",
    "compute_clean_mask_v2_numpy",
    "compute_clean_mask_v2_torch",
    "calibrate_clean_mask_v2_ds_only",
    "calibrate_clean_mask_v3_ds_only",
]
