"""
scripts/anime_v3/l2_guards.py — WF #30 Paket 30E (#394, Lapisan 2 Pengaman Inferensi):
Modul pengaman inferensi tanpa training, kalibrasi multi-kategori `eval-cuts`
(seri kalibrasi != seri uji), loader backend `anime_v3` 0-GT (`load_anime_v3_checkpoint`),
`confidence_fallback` frame-level (`|pred - unflip(pred_flip)|` + residual antar-warp `|w0 - w1|`,
bukan FB-invers IFNet), serta telemetri fallback & analisis A/B stutter.

Invarian wajib:
  - `torch_on_import == False` (seluruh `import torch` & loader model bersifat lazy).
  - `0` statement `assert` produksi (memakai `ValueError`/`RuntimeError`/`FileNotFoundError`).
  - 0 akses `hold24`, `Val v3`, `Test`, atau seri holdout `FATE_GROUP`/`GOD_OF_HIGH_SCHOOL`/`VIVY`
    pada kalibrasi L2.
  - Tidak mengubah `model/IFNet_HDv3.py`, `scripts/30a_render_fold0.py`, maupun berkas beku lain.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np


# --------------------------------------------------------------------------- Konstanta Publik Terkunci

SUPPORTED_BACKENDS: Tuple[str, ...] = ("rife426", "anime_v3")
CUT_EVAL_MULTICAT_CATEGORIES: Tuple[str, ...] = (
    "cut",
    "flash",
    "fast_pan",
    "explosion",
    "smear",
)
NON_CUT_EVAL_CATEGORIES: Tuple[str, ...] = (
    "flash",
    "fast_pan",
    "explosion",
    "smear",
    "normal",
)
TARGET_CUT_RECALL: float = 0.98
TARGET_FLASH_FPR: float = 0.02

FORBIDDEN_CALIB_SERIES: Tuple[str, ...] = (
    "NARUTO_GROUP",
    "SOLO_LEVELING",
    "WIND_BREAKER",
    "FATE_GROUP",
    "GOD_OF_HIGH_SCHOOL",
    "VIVY",
    "AKUDAMA_DRIVE",
    "KATSUGEKI_TOUKEN_RANBU",
)
FORBIDDEN_SPLIT_TOKENS: Tuple[str, ...] = (
    "hold24",
    "val_v3",
    "test_v3",
    "val_1080p",
    "test_1080p",
    "val_v3_clean",
    "test_v3_clean",
)

FALLBACK_REASON_KEYS: Tuple[str, ...] = (
    "interpolated",
    "hard_cut",
    "held_frame",
    "flash",
    "smear",
    "confidence_fallback",
)


# --------------------------------------------------------------------------- Kontrak Backend 0-GT (rife426 / anime_v3)


@dataclass(frozen=True)
class DetailedInterpolationResult:
    """Hasil inferensi 1 pasangan frame 0-GT dengan opsional peta warp `(w0_u8, w1_u8)` untuk residual fotometrik."""

    pred_u8: np.ndarray
    w0_u8: Optional[np.ndarray] = None
    w1_u8: Optional[np.ndarray] = None
    backend: str = "rife426"
    alpha: Optional[float] = None


DetailedInterpolatorFn = Callable[[np.ndarray, np.ndarray, float], DetailedInterpolationResult]
SimpleInterpolatorFn = Callable[[np.ndarray, np.ndarray, float], np.ndarray]


def _tensor_chw_to_u8_hwc(t_chw: Any) -> np.ndarray:
    import torch

    clamped = t_chw.clamp(0.0, 1.0)
    return (clamped * 255.0).round().to(torch.uint8).permute(1, 2, 0).detach().cpu().numpy()


def load_anime_v3_interpolator(
    ckpt_path: Path,
    *,
    scale: float = 1.0,
    device_str: str = "auto",
    use_ema: bool = True,
) -> Tuple[SimpleInterpolatorFn, DetailedInterpolatorFn, str, Callable[[], float], Dict[str, Any]]:
    """
    Muat `IFNetAnimeV3` 0-GT melalui `model.IFNet_AnimeV3.load_anime_v3_checkpoint`
    (`weights_only=True`, `strict=True`).

    Mengembalikan:
      `(interp_fn, detailed_fn, device_str, peak_vram_fn, backend_meta)`
    """
    if ckpt_path is None:
        raise ValueError("Backend 'anime_v3' wajib menyertakan --ckpt menuju checkpoint IFNetAnimeV3 (.pt).")
    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint backend anime_v3 tidak ditemukan: {p}")

    scale_f = float(scale)
    if (not math.isfinite(scale_f)) or scale_f <= 0.0:
        raise ValueError(f"scale harus finite dan > 0, diterima: {scale}")

    import torch
    from model.IFNet_AnimeV3 import (
        SCALE_10_LIST,
        load_anime_v3_checkpoint,
        sha256_file,
    )

    if device_str == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(str(device_str))

    model, meta = load_anime_v3_checkpoint(p, device=str(dev), use_ema=bool(use_ema))
    model.eval()

    scale_list = (32, 16, 8, 4, 2) if scale_f <= 0.5 else tuple(SCALE_10_LIST)
    alpha_val = float(model.alpha.detach().cpu().item())

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    @torch.inference_mode()
    def _detailed_interp(fa_u8: np.ndarray, fc_u8: np.ndarray, t_val: float) -> DetailedInterpolationResult:
        h, w = int(fa_u8.shape[0]), int(fa_u8.shape[1])
        ta = torch.from_numpy(np.ascontiguousarray(fa_u8)).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(dev)
        tc = torch.from_numpy(np.ascontiguousarray(fc_u8)).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(dev)
        # Forward 100% 0-GT: hanya menerima pasangan frame (ta, tc) dan timestep
        _, _, _, aux = model(
            torch.cat([ta, tc], dim=1),
            timestep=float(t_val),
            scale_list=scale_list,
            orig_hw=(h, w),
            return_aux=True,
        )
        pred_u8 = _tensor_chw_to_u8_hwc(aux["pred"][0, :, :h, :w])
        w0_u8 = _tensor_chw_to_u8_hwc(aux["warped_img0"][0, :, :h, :w])
        w1_u8 = _tensor_chw_to_u8_hwc(aux["warped_img1"][0, :, :h, :w])
        return DetailedInterpolationResult(
            pred_u8=pred_u8,
            w0_u8=w0_u8,
            w1_u8=w1_u8,
            backend="anime_v3",
            alpha=float(aux["alpha"].detach().cpu().item()),
        )

    def _simple_interp(fa_u8: np.ndarray, fc_u8: np.ndarray, t_val: float) -> np.ndarray:
        return _detailed_interp(fa_u8, fc_u8, t_val).pred_u8

    def _peak_vram_mib() -> float:
        if dev.type == "cuda":
            return float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0)
        return 0.0

    backend_meta: Dict[str, Any] = {
        "backend": "anime_v3",
        "ckpt_path": str(p),
        "ckpt_sha256": sha256_file(p),
        "use_ema": bool(use_ema),
        "alpha": round(alpha_val, 6),
        "scale_list": list(scale_list),
        "checkpoint_metadata": meta,
    }
    return _simple_interp, _detailed_interp, str(dev), _peak_vram_mib, backend_meta


# --------------------------------------------------------------------------- Confidence Fallback Frame-Level (Tanpa Training)


@dataclass(frozen=True)
class ConfidenceFallbackConfig:
    """
    Konfigurasi fallback berbasis keyakinan frame-level TANPA training.
    Sinyal yang dipakai:
      1. Inkonsistensi hflip: `|pred - unflip(pred_flip)|` (MAE & P95 dalam `[0, 1]`).
      2. Residual fotometrik antar-warp: `|w0 - w1|` bila tersedia dari backend
         (TIDAK mengasumsikan `flow_t0` & `flow_t1` IFNet sebagai pasangan FB-invers).
    """

    flip_mae_thr: float = 0.045
    flip_p95_thr: float = 0.160
    warp_res_mae_thr: float = 0.090
    combined_risk_thr: float = 0.055
    flip_weight: float = 0.65
    warp_weight: float = 0.35

    def validate(self) -> None:
        for name, val in (
            ("flip_mae_thr", self.flip_mae_thr),
            ("flip_p95_thr", self.flip_p95_thr),
            ("warp_res_mae_thr", self.warp_res_mae_thr),
            ("combined_risk_thr", self.combined_risk_thr),
            ("flip_weight", self.flip_weight),
            ("warp_weight", self.warp_weight),
        ):
            vf = float(val)
            if (not math.isfinite(vf)) or vf < 0.0:
                raise ValueError(f"{name} wajib finite >= 0.0, diterima: {val}")
        if (float(self.flip_weight) + float(self.warp_weight)) <= 0.0:
            raise ValueError("Jumlah flip_weight + warp_weight harus > 0.0.")


@dataclass(frozen=True)
class ConfidenceEvaluation:
    """Hasil evaluasi keyakinan 1 frame sintetis (keputusan frame-level, tanpa jahitan per-piksel)."""

    should_fallback: bool
    flip_mae_01: float
    flip_p95_01: float
    warp_res_mae_01: Optional[float]
    warp_res_p95_01: Optional[float]
    risk_score: float
    trigger_reason: str
    eval_latency_ms: float


def compute_hflip_inconsistency_metrics(pred_u8: np.ndarray, pred_flip_u8: np.ndarray) -> Tuple[float, float]:
    """
    Hitung `|pred - unflip(pred_flip)|` pada skala `[0, 1]`.
    `pred_flip_u8` adalah prediksi dari `(hflip(fa), hflip(fc), t)`.
    """
    p = np.asarray(pred_u8, dtype=np.float32)
    pf_unflipped = np.asarray(pred_flip_u8, dtype=np.float32)[:, ::-1, :]
    if p.shape != pf_unflipped.shape:
        raise ValueError(f"Dimensi pred ({p.shape}) != pred_flip ({pf_unflipped.shape}).")
    diff_px = np.mean(np.abs(p - pf_unflipped), axis=-1) / 255.0
    return float(np.mean(diff_px)), float(np.percentile(diff_px, 95.0))


def compute_warp_residual_metrics(w0_u8: np.ndarray, w1_u8: np.ndarray) -> Tuple[float, float]:
    """
    Hitung residual fotometrik antar-warp `|w0 - w1|` pada skala `[0, 1]`.
    Ini mengukur ketidakcocokan dua warp titik ujung secara langsung (bukan FB-invers flow IFNet).
    """
    a = np.asarray(w0_u8, dtype=np.float32)
    b = np.asarray(w1_u8, dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError(f"Dimensi w0 ({a.shape}) != w1 ({b.shape}).")
    diff_px = np.mean(np.abs(a - b), axis=-1) / 255.0
    return float(np.mean(diff_px)), float(np.percentile(diff_px, 95.0))


def evaluate_frame_confidence(
    fa_u8: np.ndarray,
    fc_u8: np.ndarray,
    t_val: float,
    *,
    pred_u8: np.ndarray,
    interpolator: SimpleInterpolatorFn,
    w0_u8: Optional[np.ndarray] = None,
    w1_u8: Optional[np.ndarray] = None,
    config: Optional[ConfidenceFallbackConfig] = None,
) -> ConfidenceEvaluation:
    """
    Evaluasi keyakinan frame-level tanpa training untuk 1 frame sintetis pada `(fa, fc, t_val)`.
    Menjalankan 1 forward tambahan pada pasangan horizontal-flip `(hflip(fa), hflip(fc), t_val)`,
    lalu menggabungkan `|pred - unflip(pred_flip)|` dengan residual antar-warp `|w0 - w1|` (bila ada).
    """
    cfg = config or ConfidenceFallbackConfig()
    cfg.validate()
    t0 = time.perf_counter()

    fa_flip = np.ascontiguousarray(fa_u8[:, ::-1, :])
    fc_flip = np.ascontiguousarray(fc_u8[:, ::-1, :])
    pred_flip_u8 = np.asarray(interpolator(fa_flip, fc_flip, float(t_val)), dtype=np.uint8)

    flip_mae, flip_p95 = compute_hflip_inconsistency_metrics(pred_u8, pred_flip_u8)

    warp_mae: Optional[float] = None
    warp_p95: Optional[float] = None
    if w0_u8 is not None and w1_u8 is not None:
        warp_mae, warp_p95 = compute_warp_residual_metrics(w0_u8, w1_u8)
        w_sum = float(cfg.flip_weight) + float(cfg.warp_weight)
        risk_score = (float(cfg.flip_weight) * flip_mae + float(cfg.warp_weight) * warp_mae) / w_sum
    else:
        risk_score = flip_mae

    triggers: List[str] = []
    if flip_mae >= float(cfg.flip_mae_thr):
        triggers.append("flip_mae")
    if flip_p95 >= float(cfg.flip_p95_thr):
        triggers.append("flip_p95")
    if warp_mae is not None and warp_mae >= float(cfg.warp_res_mae_thr):
        triggers.append("warp_residual")
    if risk_score >= float(cfg.combined_risk_thr):
        triggers.append("combined_risk")

    dt_ms = (time.perf_counter() - t0) * 1000.0
    should_fb = len(triggers) > 0
    reason = ("confidence_fallback:" + "+".join(triggers)) if should_fb else "confidence_ok"
    return ConfidenceEvaluation(
        should_fallback=should_fb,
        flip_mae_01=round(flip_mae, 6),
        flip_p95_01=round(flip_p95, 6),
        warp_res_mae_01=round(warp_mae, 6) if warp_mae is not None else None,
        warp_res_p95_01=round(warp_p95, 6) if warp_p95 is not None else None,
        risk_score=round(risk_score, 6),
        trigger_reason=reason,
        eval_latency_ms=round(dt_ms, 4),
    )


def _compute_roc_auc_binary(scores: Sequence[float], labels: Sequence[int]) -> Optional[float]:
    """Hitung ROC-AUC eksak (ranking Mann-Whitney U, tahan nilai seri) tanpa sklearn."""
    if len(scores) != len(labels) or len(scores) == 0:
        return None
    n_pos = sum(1 for y in labels if int(y) == 1)
    n_neg = sum(1 for y in labels if int(y) == 0)
    if n_pos == 0 or n_neg == 0:
        return None

    order = sorted(range(len(scores)), key=lambda i: float(scores[i]))
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        val = float(scores[order[i]])
        while j + 1 < len(order) and float(scores[order[j + 1]]) == val:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1

    sum_pos_ranks = sum(ranks[idx] for idx, y in enumerate(labels) if int(y) == 1)
    u_stat = sum_pos_ranks - (float(n_pos) * float(n_pos + 1) * 0.5)
    return float(u_stat / (float(n_pos) * float(n_neg)))


def calibrate_confidence_thresholds(
    scored_samples: Sequence[Mapping[str, Any]],
    *,
    max_clean_fpr: float = 0.05,
    score_key: str = "risk_score",
) -> Dict[str, Any]:
    """
    Kalibrasi ambang confidence fallback pada sampel frame penuh dev berlabel (`is_damaged`: 0/1).
    Memilih ambang terendah (recall tertinggi) dengan FPR pada sampel bersih <= `max_clean_fpr`.
    """
    if not scored_samples:
        raise ValueError("scored_samples tidak boleh kosong untuk kalibrasi confidence fallback.")
    scores = [float(s[score_key]) for s in scored_samples]
    labels = [1 if bool(s["is_damaged"]) else 0 for s in scored_samples]
    auc = _compute_roc_auc_binary(scores, labels)

    neg_scores = sorted(sc for sc, lb in zip(scores, labels) if lb == 0)
    pos_scores = [sc for sc, lb in zip(scores, labels) if lb == 1]
    if not neg_scores or not pos_scores:
        raise ValueError("Kalibrasi confidence membutuhkan minimal 1 sampel bersih dan 1 sampel rusak.")

    unique_thrs = sorted(set(scores), reverse=True)
    best_thr = max(scores) + 1e-6
    best_tpr = 0.0
    best_fpr = 0.0
    for thr in unique_thrs:
        fpr = sum(1 for sc in neg_scores if sc >= thr) / float(len(neg_scores))
        tpr = sum(1 for sc in pos_scores if sc >= thr) / float(len(pos_scores))
        if fpr <= float(max_clean_fpr) + 1e-12:
            if (tpr > best_tpr) or (tpr == best_tpr and fpr < best_fpr):
                best_tpr = tpr
                best_fpr = fpr
                best_thr = float(thr)

    return {
        "score_key": str(score_key),
        "n_samples": len(scored_samples),
        "n_damaged": len(pos_scores),
        "n_clean": len(neg_scores),
        "max_clean_fpr_budget": float(max_clean_fpr),
        "roc_auc": round(auc, 6) if auc is not None else None,
        "selected_threshold": round(best_thr, 6),
        "tpr_at_selected": round(best_tpr, 6),
        "fpr_at_selected": round(best_fpr, 6),
    }


# --------------------------------------------------------------------------- Multi-Kategori `eval-cuts` & Kalibrasi Seri Disjoint


def normalize_multicat_category(raw_category: Optional[str], raw_label: Optional[str] = None) -> str:
    """
    Normalisasi kategori multi-kelas `eval-cuts`:
    `cut`, `flash`, `fast_pan`, `explosion`, `smear`, `normal`, `unlabeled`.
    """
    cat_s = str(raw_category or "").strip().lower()
    lbl_s = str(raw_label or "").strip().lower()
    for token in (cat_s, lbl_s):
        if not token:
            continue
        if token in ("cut", "hard_cut", "scene_cut", "same_series_cut", "cross_series_cut", "low_contrast_cut", "1", "true"):
            return "cut"
        if token in ("explosion", "local_explosion", "blast"):
            return "explosion"
        if token in ("flash", "in_shot_flash", "flash_control", "flash_explosion", "global_flash"):
            return "flash"
        if token in ("fast_pan", "pan", "camera_pan", "whip_pan"):
            return "fast_pan"
        if token in ("smear", "motion_smear", "smear_frame", "speed_line"):
            return "smear"
        if token in ("normal", "continuous", "motion", "adj_noncut", "ac_noncut", "0", "false"):
            return "normal"
        if token in ("unlabeled", "unlabeled_junction", "unknown"):
            return "unlabeled"
    raise ValueError(
        f"Kategori/label eval-cuts tidak dikenal: category={raw_category!r}, label={raw_label!r}"
    )


def _extract_series_name(item: Mapping[str, Any]) -> Optional[str]:
    for key in ("series", "series_id", "Series_Group_ID", "Series_ID"):
        val = item.get(key)
        if val is not None and str(val).strip():
            return str(val).strip().upper()
    return None


def assert_sterile_cut_calib_pairs(
    pairs: Sequence[Mapping[str, Any]],
    *,
    require_series_disjoint: bool = True,
    strict_sterile: bool = True,
) -> Dict[str, Any]:
    """
    Audit fail-closed manifest kalibrasi `eval-cuts`:
      1. Jika `strict_sterile=True`, tolak seri holdout/dev terlarang (`hold24`, `FATE/GOHS/VIVY`,
         `AKUDAMA_DRIVE`, `KATSUGEKI_TOUKEN_RANBU`) dan token `Val`/`Test` pada field `series`,
         `split`, atau path frame.
      2. Jika `require_series_disjoint=True` dan terdapat split `calib` serta `test`/`eval`,
         wajib memiliki metadata `series` yang TIDAK tumpang tindih (`calib_series ∩ test_series == ∅`).
    """
    calib_series: set[str] = set()
    test_series: set[str] = set()
    all_series: set[str] = set()
    missing_series_splits: List[str] = []

    forbidden_series_set = {s.upper() for s in FORBIDDEN_CALIB_SERIES}

    for idx, item in enumerate(pairs):
        pid = str(item.get("pair_id", f"pair_{idx:04d}"))
        sp = str(item.get("split", "unspecified") or "unspecified").strip().lower()
        ser = _extract_series_name(item)

        if strict_sterile:
            if ser is not None and ser in forbidden_series_set:
                raise ValueError(
                    f"Pair {pid!r} berasal dari seri terlarang {ser!r} (dilarang untuk kalibrasi/eval WF #30)."
                )
            for check_key in ("split", "frame0_path", "frame1_path", "prev_frame_path", "next_frame_path"):
                raw_v = str(item.get(check_key, "") or "").lower()
                for tok in FORBIDDEN_SPLIT_TOKENS:
                    if tok in raw_v:
                        raise ValueError(
                            f"Pair {pid!r} field {check_key!r} menyentuh split terlarang ({tok!r}): {raw_v!r}"
                        )
                if check_key.endswith("_path") and raw_v:
                    raw_up = raw_v.upper()
                    path_parts_up = {part.upper() for part in Path(raw_v).parts}
                    for fs in forbidden_series_set:
                        if (fs in path_parts_up) or (len(fs) >= 6 and fs in raw_up):
                            raise ValueError(
                                f"Pair {pid!r} path {check_key!r} mengarah ke seri terlarang {fs!r}: {raw_v!r}"
                            )

        if ser is not None:
            all_series.add(ser)
        if sp in ("calib", "calibration", "train"):
            if ser is None:
                missing_series_splits.append(f"{pid}({sp})")
            else:
                calib_series.add(ser)
        elif sp in ("test", "eval", "val_dev", "dev_test"):
            if ser is None:
                missing_series_splits.append(f"{pid}({sp})")
            else:
                test_series.add(ser)

    overlap = sorted(calib_series & test_series)
    has_both_splits = (len(calib_series) > 0 or any(str(p.get("split", "")).lower() in ("calib", "calibration", "train") for p in pairs)) and (
        len(test_series) > 0 or any(str(p.get("split", "")).lower() in ("test", "eval", "val_dev", "dev_test") for p in pairs)
    )

    if require_series_disjoint and has_both_splits:
        if missing_series_splits:
            raise ValueError(
                f"Kalibrasi seri-disjoint wajib menyertakan metadata 'series' pada semua pair calib/test "
                f"(hilang pada: {missing_series_splits[:5]})."
            )
        if overlap:
            raise ValueError(
                f"Kebocoran seri antara split kalibrasi dan uji (seri kalibrasi wajib != uji): overlap={overlap}"
            )

    return {
        "strict_sterile": bool(strict_sterile),
        "require_series_disjoint": bool(require_series_disjoint),
        "calib_series": sorted(calib_series),
        "test_series": sorted(test_series),
        "all_series": sorted(all_series),
        "series_overlap": overlap,
        "series_disjoint_ok": (len(overlap) == 0) and (not (has_both_splits and len(missing_series_splits) > 0)),
    }


def summarize_multicat_cut_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    target_cut_recall: float = TARGET_CUT_RECALL,
    target_flash_fpr: float = TARGET_FLASH_FPR,
) -> Dict[str, Any]:
    """
    Ringkas performa detektor cut secara rinci untuk seluruh kategori:
    `cut`, `flash`, `fast_pan`, `explosion`, `smear`, `normal`, `unlabeled`.
    """
    per_cat_counts: Dict[str, Dict[str, int]] = {}
    cut_tp = cut_fn = 0
    noncut_fp = noncut_tn = 0
    flash_fp = flash_tn = 0
    unlabeled_n = unlabeled_flagged = 0

    for r in rows:
        cat = normalize_multicat_category(r.get("multicat_category") or r.get("category"), r.get("label"))
        hc = bool(r["is_hard_cut"])
        bucket = per_cat_counts.setdefault(cat, {"n": 0, "flagged_cut": 0, "not_flagged": 0})
        bucket["n"] += 1
        if hc:
            bucket["flagged_cut"] += 1
        else:
            bucket["not_flagged"] += 1

        if cat == "cut":
            if hc:
                cut_tp += 1
            else:
                cut_fn += 1
        elif cat == "unlabeled":
            unlabeled_n += 1
            if hc:
                unlabeled_flagged += 1
        else:
            if hc:
                noncut_fp += 1
            else:
                noncut_tn += 1
            if cat == "flash":
                if hc:
                    flash_fp += 1
                else:
                    flash_tn += 1

    n_cut = cut_tp + cut_fn
    n_flash = flash_fp + flash_tn
    n_noncut = noncut_fp + noncut_tn

    cut_recall = (float(cut_tp) / float(n_cut)) if n_cut > 0 else None
    flash_fpr = (float(flash_fp) / float(n_flash)) if n_flash > 0 else None
    noncut_fpr = (float(noncut_fp) / float(n_noncut)) if n_noncut > 0 else None
    precision = (float(cut_tp) / float(cut_tp + noncut_fp)) if (cut_tp + noncut_fp) > 0 else None
    if precision is not None and cut_recall is not None and (precision + cut_recall) > 0.0:
        f1 = 2.0 * precision * cut_recall / (precision + cut_recall)
    else:
        f1 = 0.0 if n_cut > 0 else None

    per_category_metrics: Dict[str, Dict[str, Any]] = {}
    for cat in sorted(per_cat_counts.keys()):
        b = per_cat_counts[cat]
        n = b["n"]
        if cat == "cut":
            per_category_metrics[cat] = {
                "n": n,
                "tp": b["flagged_cut"],
                "fn": b["not_flagged"],
                "recall": round(float(b["flagged_cut"]) / float(n), 6) if n > 0 else None,
            }
        elif cat == "unlabeled":
            per_category_metrics[cat] = {
                "n": n,
                "flagged_cut": b["flagged_cut"],
            }
        else:
            per_category_metrics[cat] = {
                "n": n,
                "fp": b["flagged_cut"],
                "tn": b["not_flagged"],
                "false_positive_rate": round(float(b["flagged_cut"]) / float(n), 6) if n > 0 else None,
            }

    recall_ok = (cut_recall is not None) and (cut_recall >= float(target_cut_recall) - 1e-12)
    flash_ok = (flash_fpr is not None) and (flash_fpr <= float(target_flash_fpr) + 1e-12)
    meets_targets = bool(recall_ok and flash_ok)

    return {
        "total_pairs": len(rows),
        "n_cut": n_cut,
        "n_non_cut": n_noncut,
        "n_flash": n_flash,
        "n_unlabeled": unlabeled_n,
        "unlabeled_flagged_cut": unlabeled_flagged,
        "cut_recall": round(cut_recall, 6) if cut_recall is not None else None,
        "flash_false_positive_rate": round(flash_fpr, 6) if flash_fpr is not None else None,
        "non_cut_false_positive_rate": round(noncut_fpr, 6) if noncut_fpr is not None else None,
        "overall_precision": round(precision, 6) if precision is not None else None,
        "overall_f1": round(f1, 6) if f1 is not None else None,
        "target_cut_recall": float(target_cut_recall),
        "target_flash_fpr": float(target_flash_fpr),
        "meets_cut_recall_target": bool(recall_ok),
        "meets_flash_fpr_target": bool(flash_ok),
        "meets_targets": bool(meets_targets),
        "per_category_metrics": per_category_metrics,
    }


def build_default_cut_calibration_grid(base_config: Any) -> List[Tuple[str, Any]]:
    """Susun grid kandidat kecil & terarah di sekitar `HardCutDetectorConfig` default (tanpa overfit berlebihan)."""
    return [
        ("default_p0", base_config),
        (
            "sensitive_recall_plus",
            replace(
                base_config,
                struct_mad_thr=max(0.06, float(base_config.struct_mad_thr) - 0.015),
                extreme_mad_thr=max(0.10, float(base_config.extreme_mad_thr) - 0.02),
                struct_mid_quad_thr=min(0.84, float(base_config.struct_mid_quad_thr) + 0.03),
            ),
        ),
        (
            "flash_guard_plus",
            replace(
                base_config,
                flash_luma_shift_thr=max(0.10, float(base_config.flash_luma_shift_thr) - 0.02),
                flash_bright_delta_thr=max(0.07, float(base_config.flash_bright_delta_thr) - 0.02),
                flash_lp_luma_thr=max(0.40, float(base_config.flash_lp_luma_thr) - 0.04),
            ),
        ),
        (
            "pan_smear_guard_plus",
            replace(
                base_config,
                strong_layout_lp_rgb_thr=max(0.62, float(base_config.strong_layout_lp_rgb_thr) - 0.04),
                strong_layout_quad_thr=max(0.82, float(base_config.strong_layout_quad_thr) - 0.04),
            ),
        ),
    ]


def calibrate_and_eval_multicat_cuts(
    labeled_pairs: Sequence[Mapping[str, Any]],
    *,
    evaluate_fn: Callable[[Sequence[Mapping[str, Any]], Any], Dict[str, Any]],
    detector_factory: Callable[[Any], Any],
    base_config: Any,
    candidate_configs: Optional[Sequence[Tuple[str, Any]]] = None,
    strict_sterile: bool = True,
    target_cut_recall: float = TARGET_CUT_RECALL,
    target_flash_fpr: float = TARGET_FLASH_FPR,
) -> Dict[str, Any]:
    """
    Kalibrasi multi-kategori (`cut`/`flash`/`fast_pan`/`explosion`/`smear`) dengan pemisahan ketat
    `seri kalibrasi != seri uji`:
      - Hanya split `calib` dipakai untuk memilih konfigurasi terbaik.
      - Split `test`/`eval` dievaluasi SEKALI pada konfigurasi pemenang terkunci.
    """
    audit = assert_sterile_cut_calib_pairs(
        labeled_pairs,
        require_series_disjoint=True,
        strict_sterile=bool(strict_sterile),
    )

    calib_pairs = [
        p for p in labeled_pairs if str(p.get("split", "")).strip().lower() in ("calib", "calibration", "train")
    ]
    test_pairs = [
        p for p in labeled_pairs if str(p.get("split", "")).strip().lower() in ("test", "eval", "val_dev", "dev_test")
    ]
    if not calib_pairs:
        raise ValueError("Kalibrasi eval-cuts membutuhkan minimal 1 pair pada split 'calib'.")
    if not test_pairs:
        raise ValueError("Kalibrasi eval-cuts membutuhkan minimal 1 pair pada split 'test'/'eval' (seri terpisah).")

    grid = list(candidate_configs) if candidate_configs is not None else build_default_cut_calibration_grid(base_config)
    if not grid:
        raise ValueError("candidate_configs tidak boleh kosong.")

    calib_trials: List[Dict[str, Any]] = []
    best_key: Optional[Tuple[int, float, float, float]] = None
    best_name = ""
    best_cfg = base_config
    best_calib_summary: Dict[str, Any] = {}

    for cand_name, cand_cfg in grid:
        det = detector_factory(cand_cfg)
        rep = evaluate_fn(calib_pairs, det)
        mc = summarize_multicat_cut_rows(
            rep["per_pair"],
            target_cut_recall=target_cut_recall,
            target_flash_fpr=target_flash_fpr,
        )
        recall_v = float(mc["cut_recall"]) if mc["cut_recall"] is not None else 0.0
        flash_fpr_v = float(mc["flash_false_positive_rate"]) if mc["flash_false_positive_rate"] is not None else 1.0
        noncut_fpr_v = float(mc["non_cut_false_positive_rate"]) if mc["non_cut_false_positive_rate"] is not None else 1.0
        flash_ok_int = 1 if bool(mc["meets_flash_fpr_target"]) else 0
        # Maksimalkan (flash_ok, cut_recall, -noncut_fpr, -flash_fpr)
        score_tuple = (flash_ok_int, recall_v, -noncut_fpr_v, -flash_fpr_v)
        calib_trials.append(
            {
                "candidate": str(cand_name),
                "cut_recall": mc["cut_recall"],
                "flash_false_positive_rate": mc["flash_false_positive_rate"],
                "non_cut_false_positive_rate": mc["non_cut_false_positive_rate"],
                "meets_targets": mc["meets_targets"],
            }
        )
        if best_key is None or score_tuple > best_key:
            best_key = score_tuple
            best_name = str(cand_name)
            best_cfg = cand_cfg
            best_calib_summary = mc

    # Evaluasi SEKALI pada split uji (seri disjoint) dengan konfigurasi pemenang terkunci
    winner_det = detector_factory(best_cfg)
    test_rep = evaluate_fn(test_pairs, winner_det)
    test_mc = summarize_multicat_cut_rows(
        test_rep["per_pair"],
        target_cut_recall=target_cut_recall,
        target_flash_fpr=target_flash_fpr,
    )

    return {
        "series_audit": audit,
        "selected_candidate": best_name,
        "selected_config": asdict(best_cfg),
        "calibration_trials": calib_trials,
        "calibration_summary": best_calib_summary,
        "test_summary": test_mc,
        "test_by_category": test_rep.get("by_category", {}),
        "test_per_pair": test_rep.get("per_pair", []),
    }


# --------------------------------------------------------------------------- Telemetri Fallback & Analisis A/B Stutter


class FallbackTelemetryTracker:
    """
    Pelacak O(1) RAM untuk setiap slot frame sintetis pada render streaming:
    mencatat alasan fallback, `% frame ditahan`, panjang rantai penahanan (`max_streak`, histogram),
    dan latensi evaluasi confidence fallback.
    """

    def __init__(self) -> None:
        self.reason_counts: Dict[str, int] = {k: 0 for k in FALLBACK_REASON_KEYS}
        self.total_synthetic_slots: int = 0
        self.total_held_slots: int = 0
        self._current_hold_streak: int = 0
        self.max_hold_streak: int = 0
        self._completed_streaks: List[int] = []
        self._streak_hist: Dict[int, int] = {}
        self.confidence_eval_latencies_ms: List[float] = []
        self.confidence_eval_count: int = 0
        self.confidence_total_latency_ms: float = 0.0

    def record_slot(self, reason: str, *, confidence_eval_ms: Optional[float] = None) -> None:
        key = str(reason)
        if key not in self.reason_counts:
            self.reason_counts[key] = 0
        self.reason_counts[key] += 1
        self.total_synthetic_slots += 1

        if confidence_eval_ms is not None:
            ms_f = float(confidence_eval_ms)
            self.confidence_eval_count += 1
            self.confidence_total_latency_ms += ms_f
            if len(self.confidence_eval_latencies_ms) < 4096:
                self.confidence_eval_latencies_ms.append(ms_f)

        is_held = key != "interpolated"
        if is_held:
            self.total_held_slots += 1
            self._current_hold_streak += 1
            if self._current_hold_streak > self.max_hold_streak:
                self.max_hold_streak = self._current_hold_streak
        else:
            self._flush_streak()

    def _flush_streak(self) -> None:
        if self._current_hold_streak > 0:
            s = self._current_hold_streak
            self._completed_streaks.append(s)
            self._streak_hist[s] = self._streak_hist.get(s, 0) + 1
            self._current_hold_streak = 0

    def finalize(self, *, total_render_latency_ms: float = 0.0) -> Dict[str, Any]:
        self._flush_streak()
        held_pct = (
            (100.0 * float(self.total_held_slots) / float(self.total_synthetic_slots))
            if self.total_synthetic_slots > 0
            else 0.0
        )
        mean_streak = (
            (float(sum(self._completed_streaks)) / float(len(self._completed_streaks)))
            if self._completed_streaks
            else 0.0
        )
        conf_p95 = (
            float(np.percentile(self.confidence_eval_latencies_ms, 95.0))
            if self.confidence_eval_latencies_ms
            else 0.0
        )
        return {
            "fallback_reason_counts": dict(self.reason_counts),
            "total_synthetic_slots": int(self.total_synthetic_slots),
            "total_held_slots": int(self.total_held_slots),
            "held_slot_pct": round(held_pct, 4),
            "max_hold_streak": int(self.max_hold_streak),
            "mean_hold_streak": round(mean_streak, 4),
            "hold_streak_histogram": {str(k): int(v) for k, v in sorted(self._streak_hist.items())},
            "confidence_eval_count": int(self.confidence_eval_count),
            "confidence_eval_total_ms": round(self.confidence_total_latency_ms, 4),
            "confidence_eval_p95_ms": round(conf_p95, 4),
            "total_render_latency_ms": round(float(total_render_latency_ms), 4),
        }


def compare_ab_stutter(
    frames_u8: Iterable[np.ndarray],
    interpolator: SimpleInterpolatorFn,
    *,
    render_fn: Callable[..., Tuple[np.ndarray, Dict[str, Any]]],
    config_factory: Callable[..., Any],
    input_fps: float = 24.0,
    multiplier: int = 2,
    detector: Optional[Any] = None,
    detailed_interpolator: Optional[DetailedInterpolatorFn] = None,
    confidence_config: Optional[ConfidenceFallbackConfig] = None,
    held_frame_pool8_mae_thr: float = 0.008,
    max_acceptable_streak: int = 2,
    max_acceptable_held_pct: float = 15.0,
) -> Dict[str, Any]:
    """
    Uji A/B/C stutter terstruktur pada urutan frame yang sama:
      1. `no_guard`: tanpa hard-cut guard, tanpa held-frame guard, tanpa confidence fallback.
      2. `cut_and_held`: hard-cut guard + held-frame guard (tanpa confidence fallback).
      3. `full_l2_confidence`: hard-cut guard + held-frame guard + confidence fallback.

    Gerakan tersendat akibat penahanan beruntun (`max_hold_streak > max_acceptable_streak`
    atau `held_slot_pct > max_acceptable_held_pct`) ditandai eksplisit sebagai `stutter_regression=True`.
    """
    seq_arr = np.stack([np.asarray(fr, dtype=np.uint8) for fr in frames_u8], axis=0)
    cc = confidence_config or ConfidenceFallbackConfig()
    cc.validate()

    modes = (
        (
            "no_guard",
            config_factory(
                multiplier=int(multiplier),
                hard_cut_guard=False,
                enable_held_frame_guard=False,
                enable_on_twos_dedup=False,
                enable_flash_fallback=False,
                enable_smear_fallback=False,
                enable_confidence_fallback=False,
            ),
        ),
        (
            "cut_and_held",
            config_factory(
                multiplier=int(multiplier),
                hard_cut_guard=True,
                enable_held_frame_guard=True,
                held_frame_pool8_mae_thr=float(held_frame_pool8_mae_thr),
                enable_on_twos_dedup=False,
                enable_flash_fallback=False,
                enable_smear_fallback=False,
                enable_confidence_fallback=False,
            ),
        ),
        (
            "full_l2_confidence",
            config_factory(
                multiplier=int(multiplier),
                hard_cut_guard=True,
                enable_held_frame_guard=True,
                held_frame_pool8_mae_thr=float(held_frame_pool8_mae_thr),
                enable_on_twos_dedup=False,
                enable_flash_fallback=False,
                enable_smear_fallback=False,
                enable_confidence_fallback=True,
                conf_flip_mae_thr=float(cc.flip_mae_thr),
                conf_flip_p95_thr=float(cc.flip_p95_thr),
                conf_warp_res_mae_thr=float(cc.warp_res_mae_thr),
                conf_combined_risk_thr=float(cc.combined_risk_thr),
                conf_flip_weight=float(cc.flip_weight),
                conf_warp_weight=float(cc.warp_weight),
            ),
        ),
    )

    results: Dict[str, Dict[str, Any]] = {}
    for mode_name, cfg in modes:
        _, tel = render_fn(
            seq_arr,
            interpolator=interpolator,
            input_fps=float(input_fps),
            config=cfg,
            detector=detector,
            detailed_interpolator=detailed_interpolator,
        )
        max_st = int(tel.get("max_hold_streak", 0))
        held_pct = float(tel.get("held_slot_pct", 0.0))
        stutter_reg = bool(
            (max_st > int(max_acceptable_streak)) or (held_pct > float(max_acceptable_held_pct))
        )
        results[mode_name] = {
            "total_synthetic_slots": int(tel.get("total_synthetic_slots", 0)),
            "total_held_slots": int(tel.get("total_held_slots", 0)),
            "held_slot_pct": round(held_pct, 4),
            "max_hold_streak": max_st,
            "mean_hold_streak": float(tel.get("mean_hold_streak", 0.0)),
            "hold_streak_histogram": dict(tel.get("hold_streak_histogram", {})),
            "fallback_reason_counts": dict(tel.get("fallback_reason_counts", {})),
            "p95_pair_latency_ms": float(tel.get("p95_pair_latency_ms", 0.0)),
            "confidence_eval_p95_ms": float(tel.get("confidence_eval_p95_ms", 0.0)),
            "total_render_latency_ms": float(tel.get("total_render_latency_ms", 0.0)),
            "stutter_regression": stutter_reg,
        }

    base_r = results["no_guard"]
    ch_r = results["cut_and_held"]
    full_r = results["full_l2_confidence"]
    delta_held_pct = round(full_r["held_slot_pct"] - ch_r["held_slot_pct"], 4)
    delta_max_streak = int(full_r["max_hold_streak"] - ch_r["max_hold_streak"])
    conf_slots = int(full_r["fallback_reason_counts"].get("confidence_fallback", 0))
    conf_pct = (
        (100.0 * float(conf_slots) / float(full_r["total_synthetic_slots"]))
        if full_r["total_synthetic_slots"] > 0
        else 0.0
    )
    stutter_regression_introduced = bool(
        (full_r["stutter_regression"] and (not ch_r["stutter_regression"]))
        or (
            conf_slots > 0
            and (
                (full_r["max_hold_streak"] > int(max_acceptable_streak) and delta_max_streak > 0)
                or (delta_held_pct > float(max_acceptable_held_pct))
                or (conf_pct > float(max_acceptable_held_pct))
            )
        )
    )
    return {
        "input_frames": int(seq_arr.shape[0]),
        "multiplier": int(multiplier),
        "input_fps": float(input_fps),
        "max_acceptable_streak": int(max_acceptable_streak),
        "max_acceptable_held_pct": float(max_acceptable_held_pct),
        "modes": results,
        "deltas_full_vs_cut_and_held": {
            "delta_held_slot_pct": delta_held_pct,
            "delta_max_hold_streak": delta_max_streak,
            "confidence_fallback_pct": round(conf_pct, 4),
            "delta_total_render_latency_ms": round(
                full_r["total_render_latency_ms"] - ch_r["total_render_latency_ms"], 4
            ),
            "stutter_regression_introduced": stutter_regression_introduced,
        },
        "deltas_full_vs_no_guard": {
            "delta_held_slot_pct": round(full_r["held_slot_pct"] - base_r["held_slot_pct"], 4),
            "delta_max_hold_streak": int(full_r["max_hold_streak"] - base_r["max_hold_streak"]),
            "delta_total_render_latency_ms": round(
                full_r["total_render_latency_ms"] - base_r["total_render_latency_ms"], 4
            ),
        },
    }


__all__ = [
    "SUPPORTED_BACKENDS",
    "CUT_EVAL_MULTICAT_CATEGORIES",
    "NON_CUT_EVAL_CATEGORIES",
    "TARGET_CUT_RECALL",
    "TARGET_FLASH_FPR",
    "FORBIDDEN_CALIB_SERIES",
    "FORBIDDEN_SPLIT_TOKENS",
    "FALLBACK_REASON_KEYS",
    "DetailedInterpolationResult",
    "DetailedInterpolatorFn",
    "SimpleInterpolatorFn",
    "load_anime_v3_interpolator",
    "ConfidenceFallbackConfig",
    "ConfidenceEvaluation",
    "compute_hflip_inconsistency_metrics",
    "compute_warp_residual_metrics",
    "evaluate_frame_confidence",
    "calibrate_confidence_thresholds",
    "normalize_multicat_category",
    "assert_sterile_cut_calib_pairs",
    "summarize_multicat_cut_rows",
    "build_default_cut_calibration_grid",
    "calibrate_and_eval_multicat_cuts",
    "FallbackTelemetryTracker",
    "compare_ab_stutter",
]
