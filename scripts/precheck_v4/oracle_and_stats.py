"""
scripts/precheck_v4/oracle_and_stats.py — Paket 26B Rev 3 (WF #26 Rev 3, Leticia):
Oracle multi-pilihan (17 px penentu / 65 px diagnostik) dengan recompute LPIPS
spasial pasca-komposit penuh dan rollback simultan maksimal 2 putaran tanpa
`clean_mask`/`damaged_mask`, bootstrap klaster berpasangan level `clip_id`
berpenyebut bersama eksak, seleksi & fallback deterministik pada `cal32`,
serta mesin putusan Tahap A (fail-closed global B1).

Invarian kunci:
  - `0` edit berkas eksisting/beku (hanya impor read-only dari `precheck_v3`).
  - `torch_on_import=False`: tidak mengimpor `torch` pada level modul.
  - `0` statement `assert` produksi (memakai `ValueError`/`TypeError` eksplisit).
  - Fail-closed ketat terhadap `NaN`/`Inf` pada gambar mentah, peta LPIPS,
    pasca-komposit tiap putaran, maupun metrik/CI penentu -> `HOLD_UNDEFINED`.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from scripts.precheck_v3.metrics_g1_v3 import (
    D0_CATEGORY_NAMES,
    compute_clip_clustered_ci95,
    compute_clip_clustered_ratio_ci95,
    compute_spatial_lpips_map,
)


# ----------------------------------------------------------------------------- Konstanta Publik Terkunci

PLAN_DIGEST_LOCKED: str = "81b0e155e423c74b6545b9b580edfdaf636a510738299f9721a934bb0190054f"

ORACLE_DECISION_BLOCK_SIZE: int = 17
ORACLE_DIAGNOSTIC_BLOCK_SIZE: int = 65
ORACLE_ROLLBACK_MAX_ROUNDS: int = 2
DEFAULT_BOOTSTRAP_B: int = 2000
DEFAULT_SEED: int = 42

C4_TIEBREAK_ORDER: Tuple[str, ...] = ("C4a", "C4b")
BRANCH_B_TIEBREAK_ORDER: Tuple[str, ...] = ("s05", "C4a", "C4b")

C4_DIRECT_RECOVERY_MIN: float = 0.10
C3_RECOVERY_MIN: float = 0.15
C3_CI95_LO_MIN: float = 0.10
C3_MINUS_C2_MIN: float = 0.05
CLEAN_LPIPS_MAX: float = 0.001

STANDARD_MOTION_BUCKETS: Tuple[str, ...] = (
    "small_<20px",
    "med_20_60px",
    "large_60_130px",
    "extreme_>=130px",
)


# ----------------------------------------------------------------------------- Helper Validasi & Ekstraksi

def _as_rgb_f32(img: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"{name} wajib berbentuk (H, W, 3), diterima: {tuple(arr.shape)}")
    if arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"{name} tidak boleh kosong: {tuple(arr.shape)}")
    return arr


def _as_lpips_map_f32(arr: np.ndarray, name: str, expected_hw: Tuple[int, int]) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 4 and a.shape[0] == 1 and a.shape[1] == 1:
        a = a[0, 0]
    elif a.ndim == 3 and a.shape[0] == 1:
        a = a[0]
    elif a.ndim == 3 and a.shape[2] == 1:
        a = a[:, :, 0]
    if a.ndim != 2 or (int(a.shape[0]), int(a.shape[1])) != expected_hw:
        raise ValueError(f"{name} wajib berbentuk {expected_hw}, diterima: {tuple(a.shape)}")
    return a


def _is_finite_number(val: Any) -> bool:
    if val is None or isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _extract_record_scalar(rec: Mapping[str, Any], key: str) -> Any:
    if key in rec:
        return rec[key]
    line_art = rec.get("line_art")
    if isinstance(line_art, Mapping) and key in line_art:
        return line_art[key]
    return None


def _build_composite_cache_key(names: Sequence[str], hw: Tuple[int, int], choice_map: np.ndarray) -> bytes:
    h = hashlib.blake2b(digest_size=24)
    h.update(f"{len(names)}|{hw[0]}x{hw[1]}|".encode("utf-8"))
    for nm in names:
        nb = nm.encode("utf-8")
        h.update(f"{len(nb)}:".encode("utf-8"))
        h.update(nb)
        h.update(b"|")
    h.update(np.ascontiguousarray(choice_map, dtype=np.uint8).tobytes())
    return h.digest()


# ----------------------------------------------------------------------------- 1. Multi-Way Oracle Proxy

def evaluate_multiway_oracle_proxy(
    candidates: Sequence[Tuple[str, np.ndarray]],
    gt: np.ndarray,
    *,
    block_size: int = ORACLE_DECISION_BLOCK_SIZE,
    lpips_spatial_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    precomputed_lpips_maps: Optional[Mapping[str, np.ndarray]] = None,
    composite_lpips_cache: Optional[Dict[bytes, np.ndarray]] = None,
    max_rollback_rounds: int = ORACLE_ROLLBACK_MAX_ROUNDS,
    return_pass_diagnostics: bool = True,
) -> Dict[str, Any]:
    """
    Seleksi oracle per blok `block_size x block_size` atas `K >= 2` kandidat (`candidates[0][0] == "base_s10"`)
    dengan Amandemen Rev 3: rollback simultan maksimal `max_rollback_rounds` putaran (default `2`) berbasis
    rata-rata LPIPS **seluruh blok** terhadap `base_s10` asli (TIDAK BOLEH memakai `clean_mask`/`damaged_mask`).
    - Fail-closed SEBELUM seleksi & pada SETIAP putaran: jika `gt`, kandidat mana pun, peta LPIPS mentah,
      atau peta LPIPS pasca-komposit di putaran mana pun non-finite -> `raw_nonfinite=True`.
    - Tie-break indeks terkecil (`base_s10` di indeks 0 otomatis menang saat seri tepat).
    - Rollback satu arah permanen (`comp_block_means > base_block_means`, strictly greater `>`), berhenti
      lebih awal bila `0` blok berubah.
    """
    bs = int(block_size)
    if bs <= 0:
        raise ValueError(f"block_size wajib > 0, diterima: {block_size}")
    max_rb = int(max_rollback_rounds)
    if max_rb < 0:
        raise ValueError(f"max_rollback_rounds wajib >= 0, diterima: {max_rollback_rounds}")
    if len(candidates) < 2:
        raise ValueError(f"candidates wajib minimal 2 entri, diterima: {len(candidates)}")
    if len(candidates) > 255:
        raise ValueError(f"Jumlah candidates maksimal 255 untuk uint8 choice_map, diterima: {len(candidates)}")

    names: List[str] = []
    seen_names: set[str] = set()
    for nm_raw, _ in candidates:
        nm = str(nm_raw).strip()
        if not nm:
            raise ValueError("Nama kandidat tidak boleh kosong.")
        if nm in seen_names:
            raise ValueError(f"Nama kandidat duplikat tidak diperbolehkan: {nm!r}")
        seen_names.add(nm)
        names.append(nm)

    if names[0] != "base_s10":
        raise ValueError(f"candidates[0][0] wajib 'base_s10' sebagai fallback tie-break, diterima: {names[0]!r}")

    gt_f = _as_rgb_f32(gt, "gt")
    h, w, _ = gt_f.shape
    hw = (int(h), int(w))

    imgs: List[np.ndarray] = []
    for nm, img_raw in candidates:
        im = _as_rgb_f32(img_raw, f"candidate[{nm}]")
        if (int(im.shape[0]), int(im.shape[1])) != hw:
            raise ValueError(
                f"Dimensi candidate[{nm}]={(int(im.shape[0]), int(im.shape[1]))} tidak cocok dengan gt={hw}."
            )
        imgs.append(im)

    ys = np.arange(0, h, bs, dtype=np.int64)
    xs = np.arange(0, w, bs, dtype=np.int64)
    bh = np.diff(np.append(ys, h))
    bw = np.diff(np.append(xs, w))
    n_blocks = int(len(ys) * len(xs))
    areas = (bh[:, None] * bw[None, :]).astype(np.float64)

    def _corrupted_out(
        *,
        rounds_executed: int = 0,
        n_init_nonbase: int = 0,
        n_reverted: int = 0,
    ) -> Dict[str, Any]:
        nan_pred = np.full((h, w, 3), np.nan, dtype=np.float32)
        nan_lmap = np.full((h, w), np.nan, dtype=np.float32)
        out_bad: Dict[str, Any] = {
            "pred": nan_pred,
            "lpips_map": nan_lmap,
            "choice_map": np.zeros((h, w), dtype=np.uint8),
            "candidate_names": list(names),
            "block_size": bs,
            "n_blocks": n_blocks,
            "selected_fraction_by_candidate": {nm: 0.0 for nm in names},
            "raw_nonfinite": True,
            "recomputed_post_composite": False,
            "rollback_rounds_max": max_rb,
            "rollback_rounds_executed": int(rounds_executed),
            "n_initial_nonbase_blocks": int(n_init_nonbase),
            "n_reverted_blocks": int(n_reverted),
            "rollback_rate_of_nonbase": 0.0,
            "rollback_rate_of_all_blocks": 0.0,
        }
        if return_pass_diagnostics:
            out_bad["pass_diagnostics"] = {
                "pass0": {
                    "pred": nan_pred.copy(),
                    "lpips_map": nan_lmap.copy(),
                    "n_reverted": 0,
                    "rollback_rate_of_nonbase": 0.0,
                },
                "pass1": {
                    "pred": nan_pred.copy(),
                    "lpips_map": nan_lmap.copy(),
                    "n_reverted": 0,
                    "rollback_rate_of_nonbase": 0.0,
                },
            }
        return out_bad

    # Cek finiteness mentah seluruh citra SEBELUM seleksi
    if not np.all(np.isfinite(gt_f)):
        return _corrupted_out()
    for im in imgs:
        if not np.all(np.isfinite(im)):
            return _corrupted_out()

    # Ambil/hitung peta LPIPS mentah untuk setiap kandidat & validasi finitenessnya
    lmaps: List[np.ndarray] = []
    for nm, im in zip(names, imgs):
        if precomputed_lpips_maps is not None and nm in precomputed_lpips_maps:
            lm = _as_lpips_map_f32(precomputed_lpips_maps[nm], f"precomputed_lpips_maps[{nm}]", hw)
        else:
            lm = compute_spatial_lpips_map(im, gt_f, lpips_spatial_fn=lpips_spatial_fn)
        if not np.all(np.isfinite(lm)):
            return _corrupted_out()
        lmaps.append(lm)

    def _compute_block_means(lm: np.ndarray) -> np.ndarray:
        lm64 = lm.astype(np.float64, copy=False)
        blk_sum = np.add.reduceat(np.add.reduceat(lm64, ys, axis=0), xs, axis=1)
        return blk_sum / areas

    def _compose_and_eval(
        blk_choices: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool, bool]:
        cmap = np.repeat(np.repeat(blk_choices, bh, axis=0), bw, axis=1).astype(np.uint8, copy=False)
        pcomp = imgs[0].copy()
        uniq = np.unique(cmap)
        for k_raw in uniq:
            k_i = int(k_raw)
            if k_i == 0:
                continue
            mask_k = cmap == k_i
            pcomp[mask_k] = imgs[k_i][mask_k]

        if len(uniq) == 1:
            k_only = int(uniq[0])
            lcomp = lmaps[k_only].copy()
            rec_flag = False
        else:
            cache_key = _build_composite_cache_key(names, hw, cmap)
            if composite_lpips_cache is not None and cache_key in composite_lpips_cache:
                lcomp = _as_lpips_map_f32(
                    composite_lpips_cache[cache_key], "composite_lpips_cache", hw
                ).copy()
            else:
                lcomp = compute_spatial_lpips_map(
                    pcomp, gt_f, lpips_spatial_fn=lpips_spatial_fn
                )
                if composite_lpips_cache is not None and np.all(np.isfinite(lcomp)):
                    composite_lpips_cache[cache_key] = lcomp.copy()
            rec_flag = True

        finite_ok = bool(np.all(np.isfinite(lcomp)))
        return pcomp, lcomp, cmap, rec_flag, finite_ok

    # Putaran 0 (1-pass asli): seleksi blok bs x bs dengan tie-break indeks terkecil (base_s10 di indeks 0)
    block_means = np.empty((len(names), len(ys), len(xs)), dtype=np.float64)
    for k, lm in enumerate(lmaps):
        block_means[k] = _compute_block_means(lm)

    base_block_means = block_means[0].copy()
    block_choices = np.argmin(block_means, axis=0).astype(np.uint8)
    n_initial_nonbase_blocks = int(np.sum(block_choices != 0))

    pred_composite, composite_lpips_map, choice_map, recomputed_any, ok_r0 = _compose_and_eval(block_choices)
    if not ok_r0:
        return _corrupted_out(rounds_executed=0, n_init_nonbase=n_initial_nonbase_blocks, n_reverted=0)

    pass0_diag: Optional[Dict[str, Any]] = None
    pass1_diag: Optional[Dict[str, Any]] = None
    if return_pass_diagnostics:
        pass0_diag = {
            "pred": pred_composite.copy(),
            "lpips_map": composite_lpips_map.copy(),
            "n_reverted": 0,
            "rollback_rate_of_nonbase": 0.0,
        }

    # Putaran 1 .. max_rb: rollback serentak satu arah (seluruh blok, tanpa clean_mask/damaged_mask)
    rounds_executed = 0
    n_reverted_blocks = 0
    for r_idx in range(1, max_rb + 1):
        if not np.any(block_choices != 0):
            break
        comp_block_means = _compute_block_means(composite_lpips_map)
        revert_mask = (block_choices != 0) & (comp_block_means > base_block_means)
        if not np.any(revert_mask):
            break

        block_choices = block_choices.copy()
        block_choices[revert_mask] = 0
        n_reverted_blocks += int(np.sum(revert_mask))
        rounds_executed = r_idx

        pred_composite, composite_lpips_map, choice_map, rec_r, ok_r = _compose_and_eval(block_choices)
        recomputed_any = recomputed_any or rec_r
        if not ok_r:
            return _corrupted_out(
                rounds_executed=rounds_executed,
                n_init_nonbase=n_initial_nonbase_blocks,
                n_reverted=n_reverted_blocks,
            )

        if return_pass_diagnostics and r_idx == 1:
            r1_rate = (
                float(n_reverted_blocks / float(n_initial_nonbase_blocks))
                if n_initial_nonbase_blocks > 0
                else 0.0
            )
            pass1_diag = {
                "pred": pred_composite.copy(),
                "lpips_map": composite_lpips_map.copy(),
                "n_reverted": int(n_reverted_blocks),
                "rollback_rate_of_nonbase": r1_rate,
            }

    if return_pass_diagnostics and pass1_diag is None:
        pass1_diag = {
            "pred": pred_composite.copy(),
            "lpips_map": composite_lpips_map.copy(),
            "n_reverted": int(n_reverted_blocks),
            "rollback_rate_of_nonbase": (
                float(n_reverted_blocks / float(n_initial_nonbase_blocks))
                if n_initial_nonbase_blocks > 0
                else 0.0
            ),
        }

    selected_frac: Dict[str, float] = {
        nm: float(np.mean(choice_map == k, dtype=np.float64)) for k, nm in enumerate(names)
    }
    rollback_rate_of_nonbase = (
        float(n_reverted_blocks / float(n_initial_nonbase_blocks))
        if n_initial_nonbase_blocks > 0
        else 0.0
    )
    rollback_rate_of_all_blocks = (
        float(n_reverted_blocks / float(n_blocks))
        if n_blocks > 0
        else 0.0
    )

    out: Dict[str, Any] = {
        "pred": pred_composite,
        "lpips_map": composite_lpips_map,
        "choice_map": choice_map,
        "candidate_names": list(names),
        "block_size": bs,
        "n_blocks": n_blocks,
        "selected_fraction_by_candidate": selected_frac,
        "raw_nonfinite": False,
        "recomputed_post_composite": bool(recomputed_any),
        "rollback_rounds_max": max_rb,
        "rollback_rounds_executed": int(rounds_executed),
        "n_initial_nonbase_blocks": int(n_initial_nonbase_blocks),
        "n_reverted_blocks": int(n_reverted_blocks),
        "rollback_rate_of_nonbase": rollback_rate_of_nonbase,
        "rollback_rate_of_all_blocks": rollback_rate_of_all_blocks,
    }
    if return_pass_diagnostics:
        out["pass_diagnostics"] = {
            "pass0": pass0_diag,
            "pass1": pass1_diag,
        }
    return out


# ----------------------------------------------------------------------------- 2. Pembangun Pool Standar Rev 2

def build_standard_oracle_pools(sample_out: Mapping[str, Any]) -> Dict[str, List[Tuple[str, np.ndarray]]]:
    """
    Bentuk 6 himpunan kandidat standar sesuai Rev 2 (seluruhnya diawali `("base_s10", s10.pred)`):
      - `C2` (3-pilihan), `C3_s05` (5-pilihan), `C3_C4a` (5-pilihan), `C3_C4b` (5-pilihan),
      - `C5` (5-pilihan flip setara), `C1` (2-pilihan diagnostik RGB).
    """
    branches = sample_out.get("branches")
    if not isinstance(branches, Mapping):
        raise ValueError("sample_out wajib memiliki kamus 'branches'.")

    req_branches = ("s10", "s05", "C4a", "C4b", "s10_hflip")
    for br in req_branches:
        bdict = branches.get(br)
        if not isinstance(bdict, Mapping):
            raise ValueError(f"sample_out['branches'] wajib memuat cabang {br!r}.")
        for k in ("pred", "w0", "w1"):
            if k not in bdict:
                raise ValueError(f"Cabang {br!r} wajib memuat kunci {k!r}.")

    s10 = branches["s10"]
    s05 = branches["s05"]
    c4a = branches["C4a"]
    c4b = branches["C4b"]
    flip = branches["s10_hflip"]

    base_s10 = s10["pred"]
    w0_s10 = s10["w0"]
    w1_s10 = s10["w1"]

    return {
        "C2": [
            ("base_s10", base_s10),
            ("W0_s10", w0_s10),
            ("W1_s10", w1_s10),
        ],
        "C3_s05": [
            ("base_s10", base_s10),
            ("W0_s10", w0_s10),
            ("W1_s10", w1_s10),
            ("W0_s05", s05["w0"]),
            ("W1_s05", s05["w1"]),
        ],
        "C3_C4a": [
            ("base_s10", base_s10),
            ("W0_s10", w0_s10),
            ("W1_s10", w1_s10),
            ("W0_C4a", c4a["w0"]),
            ("W1_C4a", c4a["w1"]),
        ],
        "C3_C4b": [
            ("base_s10", base_s10),
            ("W0_s10", w0_s10),
            ("W1_s10", w1_s10),
            ("W0_C4b", c4b["w0"]),
            ("W1_C4b", c4b["w1"]),
        ],
        "C5": [
            ("base_s10", base_s10),
            ("W0_s10", w0_s10),
            ("W1_s10", w1_s10),
            ("W0_flip", flip["w0"]),
            ("W1_flip", flip["w1"]),
        ],
        "C1": [
            ("base_s10", base_s10),
            ("pre_s05", s05["pred"]),
        ],
    }


# ----------------------------------------------------------------------------- 3 & 4. Paired Bootstrap Klaster clip_id

def _invalid_paired_ratio_result() -> Dict[str, Any]:
    return {
        "mean": float("nan"),
        "ci95_lo": float("nan"),
        "ci95_hi": float("nan"),
        "n_clips": 0,
        "valid": False,
        "point_a": float("nan"),
        "point_b": float("nan"),
    }


def _invalid_paired_mean_result() -> Dict[str, Any]:
    return {
        "mean": float("nan"),
        "ci95_lo": float("nan"),
        "ci95_hi": float("nan"),
        "n_clips": 0,
        "valid": False,
    }


def _group_ratio_by_clip(
    records: Sequence[Mapping[str, Any]],
    num_key: str,
    den_key: str,
    clip_key: str,
) -> Optional[Tuple[Dict[str, float], Dict[str, float]]]:
    if not records:
        return None
    grouped_num: Dict[str, float] = {}
    grouped_den: Dict[str, float] = {}
    for rec in records:
        if bool(rec.get("raw_nonfinite", False)) or bool(rec.get("nonfinite_corrupted", False)):
            return None
        cid_raw = rec.get(clip_key)
        den_raw = rec.get(den_key)
        num_raw = rec.get(num_key)
        cid = str(cid_raw).strip() if cid_raw is not None else ""
        if not cid or not _is_finite_number(den_raw):
            return None
        dv = float(den_raw)
        if dv < 0.0:
            return None
        if dv > 0.0:
            if num_key == "n_recovered_damaged" and ("recovery_all_damaged" in rec) and (not _is_finite_number(rec.get("recovery_all_damaged"))):
                return None
            if not _is_finite_number(num_raw):
                return None
            nv = float(num_raw)
        else:
            nv = float(num_raw) if _is_finite_number(num_raw) else 0.0
        grouped_num[cid] = grouped_num.get(cid, 0.0) + nv
        grouped_den[cid] = grouped_den.get(cid, 0.0) + dv
    return grouped_num, grouped_den


def compute_paired_clip_ratio_diff_ci95(
    records_a: Sequence[Mapping[str, Any]],
    records_b: Sequence[Mapping[str, Any]],
    num_key: str,
    den_key: str,
    *,
    clip_key: str = "clip_id",
    n_bootstrap: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """
    Hitung selisih berpasangan `ratio(A) - ratio(B)` berbobot piksel pada level `clip_id`
    memakai 1 matriks indeks bootstrap bersama (`B=2000`, `seed=42`).
    Fail-closed jika set `clip_id` berbeda, `|den_a[c] - den_b[c]| > 1e-6`, ada nilai non-finite
    pada `den > 0`, atau seluruh klip berpenyebut `<= 0`.
    """
    b_iters = int(n_bootstrap)
    if b_iters < 1:
        raise ValueError(f"n_bootstrap wajib >= 1, diterima: {n_bootstrap}")

    ga = _group_ratio_by_clip(records_a, num_key, den_key, clip_key)
    gb = _group_ratio_by_clip(records_b, num_key, den_key, clip_key)
    if ga is None or gb is None:
        return _invalid_paired_ratio_result()

    num_a_map, den_a_map = ga
    num_b_map, den_b_map = gb
    if set(den_a_map.keys()) != set(den_b_map.keys()):
        return _invalid_paired_ratio_result()

    sorted_cids = sorted(den_a_map.keys())
    for cid in sorted_cids:
        if abs(den_a_map[cid] - den_b_map[cid]) > 1e-6:
            return _invalid_paired_ratio_result()

    # Buang klip berpenyebut <= 0 sebelum resampling
    valid_cids = [c for c in sorted_cids if den_a_map[c] > 0.0]
    n_clips = len(valid_cids)
    if n_clips == 0:
        return _invalid_paired_ratio_result()

    nums_a = np.array([num_a_map[c] for c in valid_cids], dtype=np.float64)
    dens_a = np.array([den_a_map[c] for c in valid_cids], dtype=np.float64)
    nums_b = np.array([num_b_map[c] for c in valid_cids], dtype=np.float64)
    dens_b = np.array([den_b_map[c] for c in valid_cids], dtype=np.float64)

    if not (
        np.all(np.isfinite(nums_a))
        and np.all(np.isfinite(dens_a))
        and np.all(np.isfinite(nums_b))
        and np.all(np.isfinite(dens_b))
    ):
        return _invalid_paired_ratio_result()

    tot_den_a = float(np.sum(dens_a))
    tot_den_b = float(np.sum(dens_b))
    if tot_den_a <= 0.0 or tot_den_b <= 0.0:
        return _invalid_paired_ratio_result()

    shared_exact_den = bool(np.all(dens_a == dens_b))
    point_a = float(np.sum(nums_a) / tot_den_a)
    point_b = float(np.sum(nums_b) / tot_den_b)
    if shared_exact_den:
        diffs_num = nums_a - nums_b
        point_diff = float(np.sum(diffs_num) / tot_den_a)
    else:
        diffs_num = None
        point_diff = float(point_a - point_b)
    if not (math.isfinite(point_a) and math.isfinite(point_b) and math.isfinite(point_diff)):
        return _invalid_paired_ratio_result()

    if n_clips == 1:
        return {
            "mean": point_diff,
            "ci95_lo": point_diff,
            "ci95_hi": point_diff,
            "n_clips": 1,
            "valid": True,
            "point_a": point_a,
            "point_b": point_b,
        }

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n_clips, size=(b_iters, n_clips))
    boot_den_a = np.sum(dens_a[idx], axis=1)
    boot_den_b = np.sum(dens_b[idx], axis=1)
    if np.any(boot_den_a <= 0.0) or np.any(boot_den_b <= 0.0):
        return _invalid_paired_ratio_result()

    if shared_exact_den and diffs_num is not None:
        boot_diff = np.sum(diffs_num[idx], axis=1) / boot_den_a
    else:
        boot_a = np.sum(nums_a[idx], axis=1) / boot_den_a
        boot_b = np.sum(nums_b[idx], axis=1) / boot_den_b
        boot_diff = boot_a - boot_b
    if not np.all(np.isfinite(boot_diff)):
        return _invalid_paired_ratio_result()

    lo, hi = np.percentile(boot_diff, [2.5, 97.5])
    return {
        "mean": point_diff,
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "n_clips": n_clips,
        "valid": True,
        "point_a": point_a,
        "point_b": point_b,
    }


def compute_paired_clip_mean_diff_ci95(
    records_cand: Sequence[Mapping[str, Any]],
    records_base: Sequence[Mapping[str, Any]],
    value_key: str,
    *,
    clip_key: str = "clip_id",
    n_bootstrap: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """
    Hitung selisih berpasangan per `clip_id`: `d_c = mean_c(cand) - mean_c(base)` lalu
    bootstrap klaster lewat `compute_clip_clustered_ci95` (`B=2000`, `seed=42`).
    Fail-closed jika set `clip_id` berbeda atau terdapat nilai `None`/`NaN`/`Inf`.
    """
    b_iters = int(n_bootstrap)
    if b_iters < 1:
        raise ValueError(f"n_bootstrap wajib >= 1, diterima: {n_bootstrap}")
    if (not records_cand) or (not records_base):
        return _invalid_paired_mean_result()

    def _group_vals(recs: Sequence[Mapping[str, Any]]) -> Optional[Dict[str, List[float]]]:
        out: Dict[str, List[float]] = {}
        for r in recs:
            if bool(r.get("raw_nonfinite", False)) or bool(r.get("nonfinite_corrupted", False)):
                return None
            cid_raw = r.get(clip_key)
            cid = str(cid_raw).strip() if cid_raw is not None else ""
            val_raw = _extract_record_scalar(r, value_key)
            if not cid or not _is_finite_number(val_raw):
                return None
            out.setdefault(cid, []).append(float(val_raw))
        return out

    gc = _group_vals(records_cand)
    gb = _group_vals(records_base)
    if gc is None or gb is None:
        return _invalid_paired_mean_result()
    if set(gc.keys()) != set(gb.keys()):
        return _invalid_paired_mean_result()

    diffs: Dict[str, float] = {}
    for cid in sorted(gc.keys()):
        mc = float(np.mean(gc[cid], dtype=np.float64))
        mb = float(np.mean(gb[cid], dtype=np.float64))
        if not (math.isfinite(mc) and math.isfinite(mb)):
            return _invalid_paired_mean_result()
        diffs[cid] = mc - mb

    return compute_clip_clustered_ci95(diffs, n_bootstrap=b_iters, seed=int(seed))


# ----------------------------------------------------------------------------- 5. Non-Regresi Garis & Tepi vs Baseline

def evaluate_non_regression_vs_base(
    cand_records: Sequence[Mapping[str, Any]],
    base_records: Sequence[Mapping[str, Any]],
    *,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """
    Uji non-regresi berpasangan (Rev 2) terhadap `base_s10`:
      - `line_f1_1px` (lebih tinggi lebih baik): gagal bila seluruh CI95 di sisi buruk (`ci95_hi < 0.0`).
      - `temporal_edge_err_vs_gt` (lebih rendah lebih baik): gagal bila seluruh CI95 di sisi buruk (`ci95_lo > 0.0`).
    """
    line_f1_diff_ci = compute_paired_clip_mean_diff_ci95(
        cand_records, base_records, "line_f1_1px", n_bootstrap=n_bootstrap, seed=seed
    )
    temp_edge_diff_ci = compute_paired_clip_mean_diff_ci95(
        cand_records, base_records, "temporal_edge_err_vs_gt", n_bootstrap=n_bootstrap, seed=seed
    )

    line_f1_valid = bool(line_f1_diff_ci["valid"]) and _is_finite_number(line_f1_diff_ci["ci95_hi"])
    temp_edge_valid = bool(temp_edge_diff_ci["valid"]) and _is_finite_number(temp_edge_diff_ci["ci95_lo"])

    line_f1_non_regressed = bool(line_f1_valid and (not (float(line_f1_diff_ci["ci95_hi"]) < 0.0)))
    temp_edge_non_regressed = bool(temp_edge_valid and (not (float(temp_edge_diff_ci["ci95_lo"]) > 0.0)))
    any_invalid = (not line_f1_valid) or (not temp_edge_valid)
    passed = (not any_invalid) and line_f1_non_regressed and temp_edge_non_regressed

    return {
        "line_f1_diff_ci": line_f1_diff_ci,
        "temp_edge_diff_ci": temp_edge_diff_ci,
        "line_f1_valid": line_f1_valid,
        "temp_edge_valid": temp_edge_valid,
        "line_f1_non_regressed": line_f1_non_regressed,
        "temp_edge_non_regressed": temp_edge_non_regressed,
        "any_invalid": any_invalid,
        "passed": passed,
    }


# ----------------------------------------------------------------------------- 6. Agregasi Metrik Varian v4

def _clip_mean_scalar(records: Sequence[Mapping[str, Any]], key: str, clip_key: str = "clip_id") -> float:
    grouped: Dict[str, List[float]] = {}
    for r in records:
        cid_raw = r.get(clip_key)
        cid = str(cid_raw).strip() if cid_raw is not None else ""
        val = _extract_record_scalar(r, key)
        if not cid or not _is_finite_number(val):
            return float("nan")
        grouped.setdefault(cid, []).append(float(val))
    if not grouped:
        return float("nan")
    means = [float(np.mean(grouped[c], dtype=np.float64)) for c in sorted(grouped.keys())]
    return float(np.mean(means, dtype=np.float64))


def aggregate_variant_metrics_v4(
    records: Sequence[Mapping[str, Any]],
    base_records: Optional[Sequence[Mapping[str, Any]]] = None,
    *,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """
    Agregasi 1 varian pada 1 split (`cal32`, `hold24`, atau `retry48`) secara konsisten dengan `precheck_v3`
    memakai bootstrap rasio klaster berbobot piksel dan validasi fail-closed ketat.
    """
    if not records:
        empty_d0 = {
            cat: {"n_px": 0, "n_damaged": 0, "n_recovered": 0, "recovery_rate": float("nan"), "delta_lpips": float("nan")}
            for cat in D0_CATEGORY_NAMES
        }
        empty_mb = {
            bk: {"n_samples": 0, "n_damaged": 0, "n_recovered": 0, "recovery_rate": float("nan")}
            for bk in STANDARD_MOTION_BUCKETS
        }
        return {
            "n_samples": 0,
            "n_clips": 0,
            "n_total_clips": 0,
            "any_raw_nonfinite": False,
            "recovery_all_damaged": float("nan"),
            "recovery_ci95": {"mean": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan"), "n_clips": 0, "valid": False},
            "net_flow_miss_recovery": float("nan"),
            "net_flow_miss_ci95": {"mean": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan"), "n_clips": 0, "valid": False},
            "delta_lpips_clean": float("nan"),
            "delta_lpips_clean_ci95": {"mean": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan"), "n_clips": 0, "valid": False},
            "delta_lpips_all": float("nan"),
            "temporal_edge_err_vs_gt": float("nan"),
            "line_f1_1px": float("nan"),
            "line_f1_2px": float("nan"),
            "line_thickness_err_px": float("nan"),
            "halo_ring_8_32px_lpips": float("nan"),
            "n_halo_valid": 0,
            "d0_breakdown": empty_d0,
            "motion_bin_recovery": empty_mb,
            "rollback_stats": None,
            "pass0_diag": None,
            "pass1_diag": None,
            "non_regression_vs_base": None,
            "decisive_valid": False,
        }

    any_raw_nonfinite = any(
        bool(r.get("raw_nonfinite", False)) or bool(r.get("nonfinite_corrupted", False))
        for r in records
    )

    clip_ids = sorted({str(r.get("clip_id", "")).strip() for r in records if str(r.get("clip_id", "")).strip()})
    n_total_clips = len(clip_ids)

    # 1) Recovery all damaged (berbobot piksel)
    rec_rows: List[Dict[str, Any]] = []
    for r in records:
        nd = r.get("n_damaged")
        nr = r.get("n_recovered_damaged")
        rad = r.get("recovery_all_damaged")
        # Propagasi korupsi bila record sudah menandai recovery_all_damaged non-finite saat n_damaged > 0
        if _is_finite_number(nd) and float(nd) > 0.0 and ("recovery_all_damaged" in r) and (not _is_finite_number(rad)):
            nr = float("nan")
        rec_rows.append({"clip_id": r.get("clip_id"), "n_recovered_damaged": nr, "n_damaged": nd})

    recovery_ci95 = compute_clip_clustered_ratio_ci95(
        rec_rows, "n_recovered_damaged", "n_damaged", n_bootstrap=n_bootstrap, seed=seed
    )
    recovery_all_damaged = float(recovery_ci95["mean"])

    # 2) Net flow-miss recovery (berbobot piksel)
    fm_rows: List[Dict[str, Any]] = []
    for r in records:
        nfm = r.get("n_flow_miss")
        if "net_flow_miss_num" in r:
            fm_num = r.get("net_flow_miss_num")
        else:
            n_imp = r.get("n_improved_fm")
            n_wor = r.get("n_worsened_fm")
            if _is_finite_number(n_imp) and _is_finite_number(n_wor):
                fm_num = float(n_imp) - float(n_wor)
            else:
                fm_num = float("nan")
        nfm_val = r.get("net_flow_miss_recovery")
        if _is_finite_number(nfm) and float(nfm) > 0.0 and ("net_flow_miss_recovery" in r) and (not _is_finite_number(nfm_val)):
            fm_num = float("nan")
        fm_rows.append({"clip_id": r.get("clip_id"), "_fm_num": fm_num, "n_flow_miss": nfm})

    net_flow_miss_ci95 = compute_clip_clustered_ratio_ci95(
        fm_rows, "_fm_num", "n_flow_miss", n_bootstrap=n_bootstrap, seed=seed
    )
    net_flow_miss_recovery = float(net_flow_miss_ci95["mean"])

    # 3) Delta LPIPS clean (berbobot piksel: delta_lpips_clean_sum / n_clean)
    clean_rows: List[Dict[str, Any]] = []
    for r in records:
        nc = r.get("n_clean")
        if "delta_lpips_clean_sum" in r:
            csum = r.get("delta_lpips_clean_sum")
        else:
            dc = r.get("delta_lpips_clean")
            if _is_finite_number(nc) and float(nc) == 0.0:
                csum = 0.0
            elif _is_finite_number(nc) and _is_finite_number(dc):
                csum = float(dc) * float(nc)
            else:
                csum = float("nan")
        clean_rows.append({"clip_id": r.get("clip_id"), "_clean_sum": csum, "n_clean": nc})

    delta_lpips_clean_ci95 = compute_clip_clustered_ratio_ci95(
        clean_rows, "_clean_sum", "n_clean", n_bootstrap=n_bootstrap, seed=seed
    )
    delta_lpips_clean = float(delta_lpips_clean_ci95["mean"])

    # 4) Metrik skalar rata-rata per klip
    delta_lpips_all = _clip_mean_scalar(records, "delta_lpips_all")
    temporal_edge_err_vs_gt = _clip_mean_scalar(records, "temporal_edge_err_vs_gt")
    line_f1_1px = _clip_mean_scalar(records, "line_f1_1px")
    line_f1_2px = _clip_mean_scalar(records, "line_f1_2px")
    line_thickness_err_px = _clip_mean_scalar(records, "line_thickness_err_px")

    # 5) Halo 8-32 px hanya pada record dengan halo_available=True (non-penentu bila has_alpha=False)
    halo_by_clip: Dict[str, List[float]] = {}
    for r in records:
        if "halo_available" in r:
            avail = bool(r["halo_available"])
        else:
            avail = bool(r.get("has_alpha", True)) and int(r.get("halo_ring_px_count", 0)) > 0
        if not avail:
            continue
        cid = str(r.get("clip_id", "")).strip()
        hv = r.get("halo_ring_8_32px_lpips")
        if cid and _is_finite_number(hv):
            halo_by_clip.setdefault(cid, []).append(float(hv))
    n_halo_valid = len(halo_by_clip)
    if n_halo_valid > 0:
        halo_ring_8_32px_lpips = float(
            np.mean([float(np.mean(halo_by_clip[c], dtype=np.float64)) for c in sorted(halo_by_clip.keys())], dtype=np.float64)
        )
    else:
        halo_ring_8_32px_lpips = float("nan")

    # 6) Agregasi breakdown D0 berbobot piksel
    d0_acc: Dict[str, Dict[str, Any]] = {
        cat: {"n_px": 0, "n_damaged": 0, "n_recovered": 0, "delta_weighted_sum": 0.0, "delta_px_valid": 0}
        for cat in D0_CATEGORY_NAMES
    }
    for r in records:
        bd = r.get("d0_breakdown")
        if not isinstance(bd, Mapping):
            continue
        for cat in D0_CATEGORY_NAMES:
            entry = bd.get(cat)
            if not isinstance(entry, Mapping):
                continue
            npx = int(entry.get("n_px", 0))
            ndmg = int(entry.get("n_damaged", 0))
            nrec = int(entry.get("n_recovered", 0))
            d0_acc[cat]["n_px"] += npx
            d0_acc[cat]["n_damaged"] += ndmg
            d0_acc[cat]["n_recovered"] += nrec
            dl = entry.get("delta_lpips")
            if npx > 0 and _is_finite_number(dl):
                d0_acc[cat]["delta_weighted_sum"] += float(dl) * float(npx)
                d0_acc[cat]["delta_px_valid"] += npx

    d0_breakdown: Dict[str, Dict[str, Any]] = {}
    for cat in D0_CATEGORY_NAMES:
        st = d0_acc[cat]
        rec_rate = float(st["n_recovered"] / float(st["n_damaged"])) if st["n_damaged"] > 0 else float("nan")
        dlp = float(st["delta_weighted_sum"] / float(st["delta_px_valid"])) if st["delta_px_valid"] > 0 else float("nan")
        d0_breakdown[cat] = {
            "n_px": int(st["n_px"]),
            "n_damaged": int(st["n_damaged"]),
            "n_recovered": int(st["n_recovered"]),
            "recovery_rate": rec_rate,
            "delta_lpips": dlp,
        }

    # 7) Agregasi recovery per motion_bucket
    mb_acc: Dict[str, Dict[str, int]] = {
        bk: {"n_samples": 0, "n_damaged": 0, "n_recovered": 0}
        for bk in STANDARD_MOTION_BUCKETS
    }
    for r in records:
        bk = str(r.get("motion_bucket", "")).strip()
        if not bk:
            continue
        if bk not in mb_acc:
            mb_acc[bk] = {"n_samples": 0, "n_damaged": 0, "n_recovered": 0}
        mb_acc[bk]["n_samples"] += 1
        nd = r.get("n_damaged")
        nr = r.get("n_recovered_damaged")
        if _is_finite_number(nd) and _is_finite_number(nr):
            mb_acc[bk]["n_damaged"] += int(nd)
            mb_acc[bk]["n_recovered"] += int(nr)

    motion_bin_recovery: Dict[str, Dict[str, Any]] = {}
    for bk, st in mb_acc.items():
        rr = float(st["n_recovered"] / float(st["n_damaged"])) if st["n_damaged"] > 0 else float("nan")
        motion_bin_recovery[bk] = {
            "n_samples": int(st["n_samples"]),
            "n_damaged": int(st["n_damaged"]),
            "n_recovered": int(st["n_recovered"]),
            "recovery_rate": rr,
        }

    # 7b) Agregasi statistik rollback & diagnostik pass0/pass1 (hanya diagnostik, tidak memengaruhi decisive_valid)
    rollback_stats: Optional[Dict[str, Any]] = None
    if any(
        ("n_initial_nonbase_blocks" in r) or ("n_reverted_blocks" in r) or ("n_blocks" in r)
        for r in records
    ):
        total_blocks = 0
        total_initial_nonbase = 0
        total_reverted = 0
        all_block_rates: List[float] = []
        for r in records:
            nb = r.get("n_blocks")
            ni = r.get("n_initial_nonbase_blocks")
            nr_b = r.get("n_reverted_blocks")
            if _is_finite_number(nb):
                total_blocks += int(nb)
            if _is_finite_number(ni):
                total_initial_nonbase += int(ni)
            if _is_finite_number(nr_b):
                total_reverted += int(nr_b)
            r_all = r.get("rollback_rate_of_all_blocks")
            if _is_finite_number(r_all):
                all_block_rates.append(float(r_all))
        rb_rate_nonbase = (
            float(total_reverted / float(total_initial_nonbase))
            if total_initial_nonbase > 0
            else 0.0
        )
        if total_blocks > 0:
            rb_rate_all = float(total_reverted / float(total_blocks))
        elif all_block_rates:
            rb_rate_all = float(np.mean(all_block_rates, dtype=np.float64))
        else:
            rb_rate_all = 0.0
        rollback_stats = {
            "available": True,
            "total_blocks": int(total_blocks),
            "total_initial_nonbase_blocks": int(total_initial_nonbase),
            "total_reverted_blocks": int(total_reverted),
            "rollback_rate_of_nonbase": rb_rate_nonbase,
            "rollback_rate_of_all_blocks": rb_rate_all,
        }

    def _agg_pass_diag(prefix: str) -> Optional[Dict[str, Any]]:
        rec_k = f"{prefix}_n_recovered_damaged"
        csum_k = f"{prefix}_delta_lpips_clean_sum"
        dc_k = f"{prefix}_delta_lpips_clean"
        if not any((rec_k in r) or (csum_k in r) or (dc_k in r) for r in records):
            return None
        tot_dmg = 0.0
        tot_rec = 0.0
        rec_ok = True
        tot_clean = 0.0
        tot_csum = 0.0
        clean_ok = True
        for r in records:
            nd = r.get("n_damaged")
            if _is_finite_number(nd) and float(nd) > 0.0:
                rv = r.get(rec_k)
                if _is_finite_number(rv):
                    tot_dmg += float(nd)
                    tot_rec += float(rv)
                else:
                    rec_ok = False
            nc = r.get("n_clean")
            if _is_finite_number(nc) and float(nc) > 0.0:
                if csum_k in r:
                    cv = r.get(csum_k)
                    if _is_finite_number(cv):
                        tot_clean += float(nc)
                        tot_csum += float(cv)
                    else:
                        clean_ok = False
                elif dc_k in r:
                    dv = r.get(dc_k)
                    if _is_finite_number(dv):
                        tot_clean += float(nc)
                        tot_csum += float(dv) * float(nc)
                    else:
                        clean_ok = False
                else:
                    clean_ok = False
        rec_rate = float(tot_rec / tot_dmg) if (rec_ok and tot_dmg > 0.0) else float("nan")
        clean_delta = float(tot_csum / tot_clean) if (clean_ok and tot_clean > 0.0) else float("nan")
        return {
            "available": True,
            "recovery_all_damaged": rec_rate,
            "delta_lpips_clean": clean_delta,
            "n_damaged": int(round(tot_dmg)),
            "n_recovered_damaged": int(round(tot_rec)),
            "n_clean": int(round(tot_clean)),
        }

    pass0_diag = _agg_pass_diag("pass0")
    pass1_diag = _agg_pass_diag("pass1")

    # 8) Non-regresi terhadap base_records
    non_regression_vs_base: Optional[Dict[str, Any]] = None
    if base_records is not None:
        non_regression_vs_base = evaluate_non_regression_vs_base(
            records, base_records, n_bootstrap=n_bootstrap, seed=seed
        )

    # 9) Flag kelayakan penentu (fail-closed)
    decisive_valid = bool(
        (not any_raw_nonfinite)
        and bool(recovery_ci95["valid"])
        and bool(delta_lpips_clean_ci95["valid"])
        and math.isfinite(temporal_edge_err_vs_gt)
        and math.isfinite(line_f1_1px)
        and (non_regression_vs_base is None or (not bool(non_regression_vs_base["any_invalid"])))
    )

    return {
        "n_samples": len(records),
        "n_clips": n_total_clips,
        "n_total_clips": n_total_clips,
        "any_raw_nonfinite": any_raw_nonfinite,
        "recovery_all_damaged": recovery_all_damaged,
        "recovery_ci95": recovery_ci95,
        "net_flow_miss_recovery": net_flow_miss_recovery,
        "net_flow_miss_ci95": net_flow_miss_ci95,
        "delta_lpips_clean": delta_lpips_clean,
        "delta_lpips_clean_ci95": delta_lpips_clean_ci95,
        "delta_lpips_all": delta_lpips_all,
        "temporal_edge_err_vs_gt": temporal_edge_err_vs_gt,
        "line_f1_1px": line_f1_1px,
        "line_f1_2px": line_f1_2px,
        "line_thickness_err_px": line_thickness_err_px,
        "halo_ring_8_32px_lpips": halo_ring_8_32px_lpips,
        "n_halo_valid": n_halo_valid,
        "d0_breakdown": d0_breakdown,
        "motion_bin_recovery": motion_bin_recovery,
        "rollback_stats": rollback_stats,
        "pass0_diag": pass0_diag,
        "pass1_diag": pass1_diag,
        "non_regression_vs_base": non_regression_vs_base,
        "decisive_valid": decisive_valid,
    }


# ----------------------------------------------------------------------------- 7. Seleksi & Pembekuan di cal32

def select_and_freeze_on_cal32(
    cal32_variant_summaries: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    """
    Memilih dan membekukan tepat 1 varian `C4` (`"C4a"`/`"C4b"`) dan 1 Cabang B untuk `C3`
    (`"s05"`/`"C4a"`/`"C4b"` pada `"C3_<branch>_b17"`) eksklusif dari `cal32`.
    - Fail-closed bila salah satu dari 5 kandidat penentu tidak valid atau non-finite.
    - Fallback deterministik berlabel eksplisit (`is_fallback=True`) bila seluruh kandidat
      gagal syarat aman `delta_lpips_clean <= +0.001` (dan non-regresi untuk `C4`).
    """
    c4_keys = list(C4_TIEBREAK_ORDER)
    c3_keys = [f"C3_{br}_b17" for br in BRANCH_B_TIEBREAK_ORDER]
    required_keys = c4_keys + c3_keys

    invalid_reasons: List[str] = []
    for k in required_keys:
        s = cal32_variant_summaries.get(k)
        if not isinstance(s, Mapping):
            invalid_reasons.append(f"missing_summary:{k}")
            continue
        if s.get("decisive_valid") is not True:
            invalid_reasons.append(f"decisive_invalid:{k}")
        if not _is_finite_number(s.get("recovery_all_damaged")):
            invalid_reasons.append(f"nonfinite_recovery:{k}")
        if not _is_finite_number(s.get("delta_lpips_clean")):
            invalid_reasons.append(f"nonfinite_clean:{k}")
        if k in c4_keys:
            nr = s.get("non_regression_vs_base")
            if (not isinstance(nr, Mapping)) or bool(nr.get("any_invalid", True)) or (not isinstance(nr.get("passed"), bool)):
                invalid_reasons.append(f"invalid_non_regression:{k}")

    if invalid_reasons:
        return {
            "valid": False,
            "invalid_reasons": invalid_reasons,
            "frozen_c4_variant": None,
            "c4_is_fallback": False,
            "c4_selection_reason": "fail_closed_invalid_cal32",
            "frozen_branch_b": None,
            "frozen_c3_key": None,
            "c3_is_fallback": False,
            "c3_selection_reason": "fail_closed_invalid_cal32",
        }

    # --- Seleksi C4 ---
    c4_safe = [
        nm
        for nm in C4_TIEBREAK_ORDER
        if float(cal32_variant_summaries[nm]["delta_lpips_clean"]) <= CLEAN_LPIPS_MAX
        and bool(cal32_variant_summaries[nm]["non_regression_vs_base"]["passed"])
    ]
    if c4_safe:
        frozen_c4 = min(
            c4_safe,
            key=lambda nm: (
                -float(cal32_variant_summaries[nm]["recovery_all_damaged"]),
                float(cal32_variant_summaries[nm]["delta_lpips_clean"]),
                C4_TIEBREAK_ORDER.index(nm),
            ),
        )
        c4_is_fallback = False
        c4_reason = "safe_clean_and_nonreg_max_recovery"
    else:
        frozen_c4 = min(
            C4_TIEBREAK_ORDER,
            key=lambda nm: (
                float(cal32_variant_summaries[nm]["delta_lpips_clean"]),
                -float(cal32_variant_summaries[nm]["recovery_all_damaged"]),
                C4_TIEBREAK_ORDER.index(nm),
            ),
        )
        c4_is_fallback = True
        c4_reason = "fallback_min_clean_degrade_no_safe_c4"

    # --- Seleksi Branch B untuk C3 ---
    c3_safe = [
        br
        for br in BRANCH_B_TIEBREAK_ORDER
        if float(cal32_variant_summaries[f"C3_{br}_b17"]["delta_lpips_clean"]) <= CLEAN_LPIPS_MAX
    ]
    if c3_safe:
        frozen_branch_b = min(
            c3_safe,
            key=lambda br: (
                -float(cal32_variant_summaries[f"C3_{br}_b17"]["recovery_all_damaged"]),
                float(cal32_variant_summaries[f"C3_{br}_b17"]["delta_lpips_clean"]),
                BRANCH_B_TIEBREAK_ORDER.index(br),
            ),
        )
        c3_is_fallback = False
        c3_reason = "safe_clean_max_recovery"
    else:
        frozen_branch_b = min(
            BRANCH_B_TIEBREAK_ORDER,
            key=lambda br: (
                float(cal32_variant_summaries[f"C3_{br}_b17"]["delta_lpips_clean"]),
                -float(cal32_variant_summaries[f"C3_{br}_b17"]["recovery_all_damaged"]),
                BRANCH_B_TIEBREAK_ORDER.index(br),
            ),
        )
        c3_is_fallback = True
        c3_reason = "fallback_min_clean_degrade_no_safe_c3"

    return {
        "valid": True,
        "invalid_reasons": [],
        "frozen_c4_variant": frozen_c4,
        "c4_is_fallback": c4_is_fallback,
        "c4_selection_reason": c4_reason,
        "frozen_branch_b": frozen_branch_b,
        "frozen_c3_key": f"C3_{frozen_branch_b}_b17",
        "c3_is_fallback": c3_is_fallback,
        "c3_selection_reason": c3_reason,
    }


# ----------------------------------------------------------------------------- 8. Mesin Putusan Tahap A Rev 2

def _build_d_onesided_guidance(eval_variant_summaries: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    d1 = eval_variant_summaries.get("D_onesided")
    if not isinstance(d1, Mapping):
        return {
            "available": False,
            "non_binding_diagnostic_only": True,
            "recovery_all_damaged": float("nan"),
            "one_sided_recovery_rate": float("nan"),
            "one_sided_n_damaged": 0,
            "recommendation": (
                "Saran diagnostik non-mengikat (bukan bagian tabel keputusan beku): "
                "D_onesided tidak tersedia pada ringkasan evaluasi."
            ),
        }
    rec_all = float(d1["recovery_all_damaged"]) if _is_finite_number(d1.get("recovery_all_damaged")) else float("nan")
    bd = d1.get("d0_breakdown")
    os_entry = bd.get("one_sided_valid_source") if isinstance(bd, Mapping) else None
    os_rec = (
        float(os_entry["recovery_rate"])
        if isinstance(os_entry, Mapping) and _is_finite_number(os_entry.get("recovery_rate"))
        else float("nan")
    )
    os_ndmg = int(os_entry.get("n_damaged", 0)) if isinstance(os_entry, Mapping) else 0

    if math.isfinite(rec_all) and rec_all >= 0.15:
        rec_note = (
            "Saran diagnostik non-mengikat (bukan bagian tabel keputusan beku; angka 15% hanya acuan "
            "diagnostik): plafon D_onesided tinggi (>=15%) -> bila dual-scale batal, arah cadangan "
            "prioritas adalah modul flow+oklusi satu-sisi sadar-visibilitas."
        )
    elif math.isfinite(rec_all):
        rec_note = (
            "Saran diagnostik non-mengikat (bukan bagian tabel keputusan beku; angka 15% hanya acuan "
            "diagnostik): plafon D_onesided rendah (<15%) -> bila dual-scale batal, arah cadangan "
            "prioritas adalah decoder sintesis/inpainting ringan khusus area tanpa sumber."
        )
    else:
        rec_note = (
            "Saran diagnostik non-mengikat (bukan bagian tabel keputusan beku): "
            "plafon D_onesided non-finite; perlu audit diagnostik."
        )

    return {
        "available": True,
        "non_binding_diagnostic_only": True,
        "recovery_all_damaged": rec_all,
        "one_sided_recovery_rate": os_rec,
        "one_sided_n_damaged": os_ndmg,
        "recommendation": rec_note,
    }


def evaluate_stage_a_decision(
    *,
    g1_calibration_passed: bool,
    cal32_selection: Mapping[str, Any],
    eval_variant_summaries: Mapping[str, Mapping[str, Any]],
    eval_variant_records: Mapping[str, Sequence[Mapping[str, Any]]],
    is_retry48: bool = False,
    global_any_raw_nonfinite: bool = False,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """
    Mesin putusan saling eksklusif Tahap A (WF #26 Rev 3):
      - Fail-closed global (termasuk `global_any_raw_nonfinite` & `any_raw_nonfinite` varian mana pun
        SEBELUM Prioritas 1 maupun Prioritas 2) -> `HOLD_UNDEFINED`
      - Prioritas 1 (`not is_retry48`): `C4` tanpa GT -> `PASS_C4_DIRECT`
      - Prioritas 2: `C3` (6 syarat eksak) -> `PASS_C3_TO_STAGE_B`, `RETRY_48_ONCE` (hanya `hold24`),
        `REDESIGN_HYPOTHESIS_SOURCE` (hanya `hold24`), atau `CANCEL_DUAL_SCALE`.
      - Saat `is_retry48=True`: putusan yang mungkin HANYA `PASS_C3_TO_STAGE_B`,
        `CANCEL_DUAL_SCALE`, atau `HOLD_UNDEFINED` (dilarang uji ulang kedua!).
    """
    d_onesided_guidance = _build_d_onesided_guidance(eval_variant_summaries)
    hold_reasons: List[str] = []

    eval_summary_raw_nonfinite = any(
        bool(s.get("any_raw_nonfinite", False))
        for s in eval_variant_summaries.values()
        if isinstance(s, Mapping)
    )
    eval_records_raw_nonfinite = any(
        bool(r.get("raw_nonfinite", False)) or bool(r.get("nonfinite_corrupted", False))
        for recs in eval_variant_records.values()
        if isinstance(recs, Sequence) and not isinstance(recs, (str, bytes))
        for r in recs
        if isinstance(r, Mapping)
    )
    if bool(global_any_raw_nonfinite) or eval_summary_raw_nonfinite or eval_records_raw_nonfinite:
        hold_reasons.append("global_raw_nonfinite_detected")

    if not bool(g1_calibration_passed):
        hold_reasons.append("g1_calibration_failed")
    if not bool(cal32_selection.get("valid")):
        hold_reasons.append("cal32_selection_invalid")
        for r in cal32_selection.get("invalid_reasons", []):
            hold_reasons.append(f"cal32:{r}")

    if hold_reasons:
        return {
            "verdict": "HOLD_UNDEFINED",
            "reason": f"Fail-closed HOLD_UNDEFINED sebelum evaluasi: {', '.join(hold_reasons)}",
            "is_retry48": bool(is_retry48),
            "priority1_c4": None,
            "priority2_c3_gates": None,
            "paired_ci": {"c3_minus_c2": _invalid_paired_ratio_result(), "c3_minus_c5": _invalid_paired_ratio_result()},
            "hold_reasons": hold_reasons,
            "d_onesided_guidance": d_onesided_guidance,
        }

    c4_key = str(cal32_selection.get("frozen_c4_variant") or "")
    c3_key = str(cal32_selection.get("frozen_c3_key") or "")
    c2_key = "C2_b17"
    c5_key = "C5_b17"

    req_summary_keys = [c3_key, c2_key, c5_key]
    if not bool(is_retry48):
        req_summary_keys.insert(0, c4_key)

    for k in req_summary_keys:
        if not k:
            hold_reasons.append("empty_frozen_key")
            continue
        s = eval_variant_summaries.get(k)
        if not isinstance(s, Mapping):
            hold_reasons.append(f"missing_eval_summary:{k}")
            continue
        if s.get("decisive_valid") is not True:
            hold_reasons.append(f"decisive_invalid:{k}")
        if not _is_finite_number(s.get("recovery_all_damaged")):
            hold_reasons.append(f"nonfinite_recovery:{k}")
        if not _is_finite_number(s.get("delta_lpips_clean")):
            hold_reasons.append(f"nonfinite_clean:{k}")
        rci = s.get("recovery_ci95")
        if (not isinstance(rci, Mapping)) or (not bool(rci.get("valid"))) or (not _is_finite_number(rci.get("ci95_lo"))):
            hold_reasons.append(f"invalid_recovery_ci95:{k}")
        if k in (c3_key, c4_key):
            nr = s.get("non_regression_vs_base")
            if (not isinstance(nr, Mapping)) or bool(nr.get("any_invalid", True)) or (not isinstance(nr.get("passed"), bool)):
                hold_reasons.append(f"invalid_non_regression:{k}")

    for k in (c3_key, c2_key, c5_key):
        if k not in eval_variant_records or not eval_variant_records[k]:
            hold_reasons.append(f"missing_eval_records:{k}")

    c3_minus_c2_ci = _invalid_paired_ratio_result()
    c3_minus_c5_ci = _invalid_paired_ratio_result()
    if (c3_key in eval_variant_records) and (c2_key in eval_variant_records):
        c3_minus_c2_ci = compute_paired_clip_ratio_diff_ci95(
            eval_variant_records[c3_key],
            eval_variant_records[c2_key],
            "n_recovered_damaged",
            "n_damaged",
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
    if (c3_key in eval_variant_records) and (c5_key in eval_variant_records):
        c3_minus_c5_ci = compute_paired_clip_ratio_diff_ci95(
            eval_variant_records[c3_key],
            eval_variant_records[c5_key],
            "n_recovered_damaged",
            "n_damaged",
            n_bootstrap=n_bootstrap,
            seed=seed,
        )

    if (not bool(c3_minus_c2_ci["valid"])) or (not _is_finite_number(c3_minus_c2_ci["mean"])) or (not _is_finite_number(c3_minus_c2_ci["ci95_lo"])):
        hold_reasons.append("invalid_paired_ci:c3_minus_c2")
    if (not bool(c3_minus_c5_ci["valid"])) or (not _is_finite_number(c3_minus_c5_ci["mean"])) or (not _is_finite_number(c3_minus_c5_ci["ci95_lo"])):
        hold_reasons.append("invalid_paired_ci:c3_minus_c5")

    if hold_reasons:
        return {
            "verdict": "HOLD_UNDEFINED",
            "reason": f"Fail-closed HOLD_UNDEFINED pada metrik/CI penentu: {', '.join(hold_reasons)}",
            "is_retry48": bool(is_retry48),
            "priority1_c4": None,
            "priority2_c3_gates": None,
            "paired_ci": {"c3_minus_c2": c3_minus_c2_ci, "c3_minus_c5": c3_minus_c5_ci},
            "hold_reasons": hold_reasons,
            "d_onesided_guidance": d_onesided_guidance,
        }

    # --- Prioritas 1: C4 Tanpa GT (hanya pada evaluasi utama hold24) ---
    priority1_c4: Optional[Dict[str, Any]] = None
    c4_passed = False
    if not bool(is_retry48):
        c4_s = eval_variant_summaries[c4_key]
        c4_rec_ok = float(c4_s["recovery_all_damaged"]) >= C4_DIRECT_RECOVERY_MIN
        c4_clean_ok = float(c4_s["delta_lpips_clean"]) <= CLEAN_LPIPS_MAX
        c4_nonreg_ok = bool(c4_s["non_regression_vs_base"]["passed"])
        c4_passed = bool(c4_rec_ok and c4_clean_ok and c4_nonreg_ok)
        priority1_c4 = {
            "variant": c4_key,
            "recovery_all_damaged": float(c4_s["recovery_all_damaged"]),
            "delta_lpips_clean": float(c4_s["delta_lpips_clean"]),
            "gate_rec_ge_10pct": c4_rec_ok,
            "gate_clean_le_0p001": c4_clean_ok,
            "gate_non_regression": c4_nonreg_ok,
            "passed": c4_passed,
        }

    # --- Prioritas 2: C3 Oracle 5-Pilihan (6 Syarat Eksak Rev 2) ---
    c3_s = eval_variant_summaries[c3_key]
    gate1_rec = float(c3_s["recovery_all_damaged"]) >= C3_RECOVERY_MIN
    gate2_ci_lo = float(c3_s["recovery_ci95"]["ci95_lo"]) > C3_CI95_LO_MIN
    gate3_clean = float(c3_s["delta_lpips_clean"]) <= CLEAN_LPIPS_MAX
    gate4_vs_c2 = (float(c3_minus_c2_ci["mean"]) >= C3_MINUS_C2_MIN) and (float(c3_minus_c2_ci["ci95_lo"]) > 0.0)
    gate5_vs_c5 = float(c3_minus_c5_ci["ci95_lo"]) > 0.0
    gate6_non_reg = bool(c3_s["non_regression_vs_base"]["passed"])

    gates = {
        "variant": c3_key,
        "gate1_rec": gate1_rec,
        "gate2_ci_lo": gate2_ci_lo,
        "gate3_clean": gate3_clean,
        "gate4_vs_c2": gate4_vs_c2,
        "gate5_vs_c5": gate5_vs_c5,
        "gate6_non_reg": gate6_non_reg,
        "all_6_passed": bool(gate1_rec and gate2_ci_lo and gate3_clean and gate4_vs_c2 and gate5_vs_c5 and gate6_non_reg),
    }

    if (not bool(is_retry48)) and c4_passed:
        verdict = "PASS_C4_DIRECT"
        reason = (
            f"Prioritas 1 terpenuhi: jalur tanpa-GT {c4_key} lulus seluruh syarat "
            f"(recovery={priority1_c4['recovery_all_damaged']:.4f} >= {C4_DIRECT_RECOVERY_MIN}, "
            f"delta_clean={priority1_c4['delta_lpips_clean']:.6f} <= {CLEAN_LPIPS_MAX}, non-regresi lulus)."
        )
    elif gates["all_6_passed"]:
        verdict = "PASS_C3_TO_STAGE_B"
        reason = f"Seluruh 6 syarat C3 ({c3_key}) terpenuhi{' pada retry48' if is_retry48 else ''}; lanjut ke Tahap B."
    elif (not bool(is_retry48)) and (not gate2_ci_lo) and (gate1_rec and gate3_clean and gate4_vs_c2 and gate5_vs_c5 and gate6_non_reg):
        verdict = "RETRY_48_ONCE"
        reason = (
            f"HANYA gate2_ci_lo ({float(c3_s['recovery_ci95']['ci95_lo']):.4f} <= {C3_CI95_LO_MIN}) yang gagal "
            f"pada {c3_key} sementara 5 syarat lain lolos; picu satu kali uji ulang terkunci pada retry48."
        )
    elif (not bool(is_retry48)) and (not gate5_vs_c5) and (gate1_rec and gate2_ci_lo and gate3_clean and gate4_vs_c2 and gate6_non_reg):
        verdict = "REDESIGN_HYPOTHESIS_SOURCE"
        reason = (
            f"HANYA gate5_vs_c5 yang gagal pada {c3_key}: manfaat khusus skala kasar belum terbukti "
            "(perlu rancang ulang sumber hipotesis kedua)."
        )
    else:
        failed_list = [k for k in ("gate1_rec", "gate2_ci_lo", "gate3_clean", "gate4_vs_c2", "gate5_vs_c5", "gate6_non_reg") if not gates[k]]
        verdict = "CANCEL_DUAL_SCALE"
        if is_retry48:
            reason = (
                f"Gagal pada uji ulang terkunci retry48 ({', '.join(failed_list)}); "
                "dilarang uji ulang kedua -> cabang dual-scale dibatalkan."
            )
        else:
            reason = f"Syarat C3 gagal ({', '.join(failed_list)}) di luar pengecualian tunggal -> cabang dual-scale dibatalkan."

    return {
        "verdict": verdict,
        "reason": reason,
        "is_retry48": bool(is_retry48),
        "priority1_c4": priority1_c4,
        "priority2_c3_gates": gates,
        "paired_ci": {"c3_minus_c2": c3_minus_c2_ci, "c3_minus_c5": c3_minus_c5_ci},
        "hold_reasons": [],
        "d_onesided_guidance": d_onesided_guidance,
    }
