"""WF #33 / WF #32 Sterile Evaluator (ZERO dev_unseen frame decode/eval).

Supports two modes:
  1. --mode compare_2ep: Evaluates candidate checkpoints vs pretrained on
     train_rand64 (primary, up to 64 triplets; 32 JJK under --eval-series-filter JUJUTSU_KAISEN)
     & ctrl_seen_14 (secondary/gate-analog, up to 14 triplets; 6 JJK under JUJUTSU_KAISEN filter).
  2. --mode eval_4ep_pregate --ckpt <ema.pt> --out-json <eval.json>:
     Evaluates one EMA checkpoint (legacy WF #32 or H2 gated residual flow) and emits the locked
     `wf33_sterile_eval_v1` JSON schema with evaluator SHA-256, real `dev_unseen_frames_decoded`
     guard counter, fail-closed `max_sanity_diff <= 1e-5`, deterministic CUDA flags, split metrics,
     and H2 gate + line-thickness diagnostics.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.anime_v3.splits_and_teacher import (
    CTRL_SEEN_SERIES,
    DEV_UNSEEN_SERIES,
    FORBIDDEN_EVAL_SERIES,
    PINNED_FLOWNET_SHA256,
    PINNED_RAFT_SHA256,
    TRAIN_SERIES_G1_G2,
    assert_sterile_wf30_rows,
    load_and_verify_prebuilt_wf30_splits,
    load_teacher_shard_sample,
    select_g1_stratified_rows,
    verify_teacher_shards_manifest,
)
from scripts.diag_rife_anime_anatomy import compute_grid_b_d0_and_tmap, compute_grid_b_photo_errors
from scripts.precheck_v3.data_and_models import (
    DAMAGED_LPIPS_THRESH,
    FLOW_MISS_D0_CODES,
    _rescale_flow_2hw_numpy,
    build_precheck_models,
)
from scripts.precheck_v3.metrics_g1_v3 import (
    RECOVERED_REL_DROP,
    _distance_transform_edt,
    _extract_anime_line_mask,
    compute_spatial_lpips_map,
)
from scripts.train_ifnet_anime_v3 import (
    _align_halfres_teacher_maps,
    _atomic_write_json_safe,
    _compute_psnr_db,
    _decode_from_eval_png_cache_u8,
    _g1_train_crop_slices,
    _load_eval_frames_png_manifest,
    _load_fullframe_source_png_cache,
    _pad_hw_to_multiple,
    _resolve_and_verify_backbone_ckpt,
    _safe_cache_stem,
    evaluate_wf32_pregate_metrics,
)

# --------------------------------------------------------------------------- Locked C<->D Contract Constants

EVALUATOR_SCHEMA_VERSION: str = "wf33_sterile_eval_v1"
COMPARE_2EP_SCHEMA_VERSION: str = "wf32_compare_2ep_sterile_v1"
MAX_SANITY_DIFF_TOL: float = 1e-5
PREGATE_REQUIRED_STEP: int = 1528
PREGATE_REQUIRED_MODE: str = "g2_train_sterile"

SPLITS_DIR: Path = REPO_ROOT / "09_WORK_WF30/data_v3"
TEACHER_DIR: Path = SPLITS_DIR / "teacher_shards"
TRAIN_FF_DIR: Path = SPLITS_DIR / "train_fullframe_png"
EVAL_FF_DIR: Path = REPO_ROOT / "09_WORK_WF30/colab_bundle/eval_frames_png"
OUT_ROOT: Path = REPO_ROOT / "09_WORK_WF30/runs/wf32_clean_flow_anchor"
SHARED_CACHE_DIR: Path = OUT_ROOT / "shared_base_cache_v2"
RUN1_EP2_CKPT: Path = REPO_ROOT / "09_WORK_WF30/runs/g2_screen_C_wf31_m192/ema_ep002.pt"
P2_EP2_CKPT: Path = REPO_ROOT / "09_WORK_WF30/runs/wf31_probe_wtf005_and_oracle_seam/train_wtf005_2ep/ema_g2_screen_C.pt"


def get_evaluator_sha256() -> str:
    """Return lowercase SHA-256 hex digest of this evaluator script file on disk."""
    return hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest().lower()


EVALUATOR_SHA256: str = get_evaluator_sha256()


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest().lower()


# --------------------------------------------------------------------------- Fail-Closed Guards (#784)


class SterileEvalGuard:
    """Fail-closed pre-decode sterility guard checked before decoding frames and tracking actual decodes."""

    def __init__(
        self,
        *,
        forbidden_triplet_ids: Iterable[str] = (),
        forbidden_clip_ids: Iterable[str] = (),
        forbidden_series: Iterable[str] = tuple(DEV_UNSEEN_SERIES) + tuple(FORBIDDEN_EVAL_SERIES),
    ) -> None:
        self.forbidden_triplet_ids = {str(x).strip() for x in forbidden_triplet_ids if str(x).strip()}
        self.forbidden_clip_ids = {str(x).strip() for x in forbidden_clip_ids if str(x).strip()}
        self.forbidden_series = {str(x).strip().upper() for x in forbidden_series if str(x).strip()}
        self.dev_unseen_frames_decoded: int = 0
        self.dev_unseen_evaluated: bool = False
        self.allowed_frames_decoded: int = 0

    def assert_row_allowed(self, row: Mapping[str, Any], *, context: str = "") -> str:
        tid = str(row.get("triplet_id") or row.get("clip_id") or "").strip()
        cid = str(row.get("clip_id") or "").strip()
        ser = str(row.get("Series_Group_ID") or "").strip().upper()
        hit_tid = bool(tid and tid in self.forbidden_triplet_ids)
        hit_cid = bool(cid and cid in self.forbidden_clip_ids)
        hit_ser = bool(ser and ser in self.forbidden_series)
        if hit_tid or hit_cid or hit_ser:
            self.dev_unseen_frames_decoded += 1
            self.dev_unseen_evaluated = True
            raise RuntimeError(
                f"Sterility violation (#784) di {context or 'eval'}: baris dev_unseen/terlarang tersentuh "
                f"(triplet_id={tid!r}, clip_id={cid!r}, series={ser!r})."
            )
        return tid

    def record_allowed_decode(self) -> None:
        self.allowed_frames_decoded += 1


def enforce_max_sanity_diff(
    max_sanity: Mapping[str, float] | float,
    *,
    tol: float = MAX_SANITY_DIFF_TOL,
    context: str = "eval",
) -> float:
    """Fail-closed sanity diff check: every value must be finite and <= tol (1e-5)."""
    if isinstance(max_sanity, Mapping):
        if not max_sanity:
            raise RuntimeError(f"max_sanity_diff kosong pada {context}.")
        worst = 0.0
        for name, raw_v in max_sanity.items():
            v = float(raw_v)
            if (not math.isfinite(v)) or v > float(tol):
                raise RuntimeError(
                    f"Fail-closed sanity check ({context}): max_sanity_diff[{name!r}]={v!r} > {tol!r}."
                )
            if v > worst:
                worst = v
        return float(worst)

    v = float(max_sanity)
    if (not math.isfinite(v)) or v > float(tol):
        raise RuntimeError(f"Fail-closed sanity check ({context}): max_sanity_diff={v!r} > {tol!r}.")
    return float(v)


def validate_eval_checkpoint(
    ckpt_path: Path | str,
    *,
    strict_pregate: bool = False,
) -> Dict[str, Any]:
    """Validate checkpoint has non-empty ema_state_dict and, when strict_pregate=True, WF32/33 provenance."""
    import torch

    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint tidak ditemukan: {p}")
    raw = torch.load(str(p), map_location="cpu", weights_only=True)
    if not isinstance(raw, Mapping):
        raise ValueError(f"Format checkpoint tidak valid (bukan mapping): {p}")

    ema_sd = raw.get("ema_state_dict")
    if not isinstance(ema_sd, Mapping) or len(ema_sd) == 0:
        raise ValueError(
            f"Checkpoint ditolak (#784): ema_state_dict kosong atau hilang ({p})."
        )

    meta = raw.get("metadata")
    mode_val: Optional[str] = None
    step_val: Optional[int] = None
    total_steps_val: Optional[int] = None

    if isinstance(meta, Mapping):
        if "mode" in meta and meta["mode"] is not None:
            mode_val = str(meta["mode"]).strip()
        if "step" in meta and meta["step"] is not None and (not isinstance(meta["step"], bool)):
            if isinstance(meta["step"], int):
                step_val = int(meta["step"])
        sig = meta.get("signature")
        sig_ts = sig.get("total_steps") if isinstance(sig, Mapping) else None
        meta_ts = meta.get("total_steps")
        if sig_ts is not None:
            if isinstance(sig_ts, bool) or (not isinstance(sig_ts, int)):
                raise ValueError(f"metadata.signature.total_steps tidak valid: {sig_ts!r}")
            total_steps_val = int(sig_ts)
        if meta_ts is not None:
            if isinstance(meta_ts, bool) or (not isinstance(meta_ts, int)):
                raise ValueError(f"metadata.total_steps tidak valid: {meta_ts!r}")
            if total_steps_val is not None and int(meta_ts) != total_steps_val:
                raise ValueError(
                    f"total_steps tidak konsisten antara metadata ({meta_ts}) dan signature ({total_steps_val})."
                )
            total_steps_val = int(meta_ts)

    if strict_pregate:
        if not isinstance(meta, Mapping) or len(meta) == 0:
            raise ValueError(f"Checkpoint ditolak (--strict-pregate): metadata hilang/kosong ({p}).")
        if mode_val != PREGATE_REQUIRED_MODE:
            raise ValueError(
                f"Checkpoint ditolak (--strict-pregate): metadata.mode={mode_val!r} wajib {PREGATE_REQUIRED_MODE!r}."
            )
        if step_val != PREGATE_REQUIRED_STEP:
            raise ValueError(
                f"Checkpoint ditolak (--strict-pregate): metadata.step={meta.get('step')!r} wajib {PREGATE_REQUIRED_STEP}."
            )
        if total_steps_val != PREGATE_REQUIRED_STEP:
            raise ValueError(
                f"Checkpoint ditolak (--strict-pregate): total_steps={total_steps_val!r} wajib {PREGATE_REQUIRED_STEP}."
            )

    return {
        "ckpt_path": str(p.resolve()),
        "ckpt_sha256": _sha256_file(p),
        "schema_version": raw.get("schema_version"),
        "arch": raw.get("arch"),
        "mode": mode_val,
        "step": step_val,
        "total_steps": total_steps_val,
    }


def configure_deterministic_torch(device: str) -> Dict[str, bool]:
    """Configure cudnn.deterministic=True & allow_tf32=False and read back effective flags."""
    import torch

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
            torch.backends.cuda.matmul.allow_tf32 = False

    cudnn_det = bool(getattr(getattr(torch.backends, "cudnn", None), "deterministic", False))
    cudnn_tf32 = bool(getattr(getattr(torch.backends, "cudnn", None), "allow_tf32", False))
    matmul_tf32 = bool(getattr(getattr(getattr(torch.backends, "cuda", None), "matmul", None), "allow_tf32", False))
    allow_tf32 = bool(cudnn_tf32 or matmul_tf32)
    if (not cudnn_det) or allow_tf32:
        raise RuntimeError(
            f"Gagal mengunci mode deterministik pada {device}: cudnn_deterministic={cudnn_det}, allow_tf32={allow_tf32}"
        )
    return {"cudnn_deterministic": cudnn_det, "allow_tf32": allow_tf32}


# --------------------------------------------------------------------------- Filtering & Selection


def parse_eval_series_filter(eval_series_filter: Optional[str]) -> Tuple[str, ...]:
    """Parse and validate --eval-series-filter against allowed seen train/ctrl series only."""
    if eval_series_filter is None or (not str(eval_series_filter).strip()):
        return ()
    tokens = [tok.strip().upper() for tok in str(eval_series_filter).split(",") if tok.strip()]
    if not tokens:
        return ()
    allowed = set(TRAIN_SERIES_G1_G2) | set(CTRL_SEEN_SERIES)
    disallowed = [t for t in tokens if t not in allowed]
    if disallowed:
        raise ValueError(
            f"--eval-series-filter ditolak (sterilitas #784): seri tidak diizinkan {disallowed}; "
            f"hanya {sorted(allowed)} yang diizinkan."
        )
    seen: List[str] = []
    for t in tokens:
        if t not in seen:
            seen.append(t)
    return tuple(seen)


def filter_rows_by_series(
    rand64_rows: Sequence[Mapping[str, Any]],
    ctrl_rows: Sequence[Mapping[str, Any]],
    *,
    eval_series_filter: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Filter rand64 & ctrl_seen rows when --eval-series-filter is set and return exact counts."""
    parsed = parse_eval_series_filter(eval_series_filter)
    if parsed:
        allowed_set = set(parsed)
        out_rand = [dict(r) for r in rand64_rows if str(r.get("Series_Group_ID", "")).strip().upper() in allowed_set]
        out_ctrl = [dict(r) for r in ctrl_rows if str(r.get("Series_Group_ID", "")).strip().upper() in allowed_set]
    else:
        out_rand = [dict(r) for r in rand64_rows]
        out_ctrl = [dict(r) for r in ctrl_rows]

    if not out_rand:
        raise ValueError(f"Filter seri {parsed!r} menyisakan 0 baris rand64.")
    if not out_ctrl:
        raise ValueError(f"Filter seri {parsed!r} menyisakan 0 baris ctrl_seen.")

    jjk_cnt = sum(1 for r in out_rand if str(r.get("Series_Group_ID", "")).strip().upper() == "JUJUTSU_KAISEN")
    return out_rand, out_ctrl, {
        "eval_series_filter": ",".join(parsed),
        "rand64_eval_count": len(out_rand),
        "jjk_rand64_eval_count": int(jjk_cnt),
        "ctrl_seen_eval_count": len(out_ctrl),
    }


def validate_strict_pregate_cli_args(
    *,
    strict_pregate: bool,
    eval_series_filter: Optional[str],
) -> None:
    """Fail-closed CLI guard: --strict-pregate forbids any non-empty --eval-series-filter."""
    raw = "" if eval_series_filter is None else str(eval_series_filter).strip()
    parsed = parse_eval_series_filter(eval_series_filter)
    if strict_pregate and (parsed or raw):
        raise ValueError(
            f"--strict-pregate menolak --eval-series-filter={raw!r}: "
            "validasi pregate ketat wajib mengevaluasi seluruh cohort (tanpa filter seri)."
        )


def load_battle6_config(battle6_json_path: Path | str) -> Tuple[List[Dict[str, Any]], set[str]]:
    """Load and validate a battle6 selected_6 triplet manifest."""
    p = Path(battle6_json_path)
    if not p.is_file():
        raise FileNotFoundError(f"Manifest battle6 tidak ditemukan: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Format battle6 JSON tidak valid (bukan objek): {p}")
    sel = raw.get("selected_6")
    if not isinstance(sel, list) or not sel:
        raise ValueError(f"battle6 JSON wajib memiliki daftar non-kosong 'selected_6': {p}")
    selected_6: List[Dict[str, Any]] = []
    battle_tids: set[str] = set()
    for item in sel:
        if not isinstance(item, Mapping) or (not str(item.get("triplet_id") or "").strip()):
            raise ValueError(f"Entri battle6 selected_6 tidak valid di {p}: {item!r}")
        entry = dict(item)
        tid = str(entry["triplet_id"]).strip()
        entry["triplet_id"] = tid
        selected_6.append(entry)
        battle_tids.add(tid)
    return selected_6, battle_tids


def select_rand64_train_rows(
    train_rows: Sequence[Mapping[str, Any]],
    g1_rows: Sequence[Mapping[str, Any]],
    *,
    seed: int = 42,
    per_series: int = 32,
) -> List[Dict[str, Any]]:
    """Deterministically select up to `per_series` triplets per series from train_rows excluding g1_rows."""
    g1_ids = {str(r["triplet_id"]) for r in g1_rows}
    rng = np.random.default_rng(seed)
    out: List[Dict[str, Any]] = []
    for ser in sorted(TRAIN_SERIES_G1_G2):
        pool = [
            dict(r)
            for r in train_rows
            if str(r.get("Series_Group_ID", "")).strip().upper() == ser
            and str(r["triplet_id"]) not in g1_ids
        ]
        pool.sort(key=lambda r: str(r["triplet_id"]))
        if len(pool) < per_series:
            raise ValueError(f"Pool {ser} hanya punya {len(pool)} < {per_series} kandidat.")
        idx = rng.choice(len(pool), size=per_series, replace=False)
        for i in sorted(idx.tolist()):
            out.append(pool[i])
    return out


# --------------------------------------------------------------------------- Metrics & H2 Diagnostics


def compute_line_f1_regions(pred: np.ndarray, gt: np.ndarray, clean_mask: np.ndarray) -> Dict[str, Dict[str, float]]:
    gt_line = _extract_anime_line_mask(gt)
    pred_line = _extract_anime_line_mask(pred)
    dist_to_pred = _distance_transform_edt(~pred_line) if np.any(pred_line) else np.full(gt_line.shape, np.inf, dtype=np.float32)
    dist_to_gt = _distance_transform_edt(~gt_line) if np.any(gt_line) else np.full(gt_line.shape, np.inf, dtype=np.float32)
    res: Dict[str, Dict[str, float]] = {}
    for rname, rmask in [
        ("all", np.ones(gt_line.shape, dtype=bool)),
        ("clean", clean_mask.astype(bool)),
        ("damaged", (~clean_mask).astype(bool)),
    ]:
        g_m = gt_line & rmask
        p_m = pred_line & rmask
        g_cnt = int(g_m.sum())
        p_cnt = int(p_m.sum())
        if g_cnt == 0 and p_cnt == 0:
            rec, prec, f1 = 1.0, 1.0, 1.0
        elif g_cnt == 0:
            rec, prec, f1 = 1.0, 0.0, 0.0
        elif p_cnt == 0:
            rec, prec, f1 = 0.0, 0.0, 0.0
        else:
            rec = float(np.mean(dist_to_pred[g_m] <= 1.0, dtype=np.float64))
            prec = float(np.mean(dist_to_gt[p_m] <= 1.0, dtype=np.float64))
            f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        res[rname] = {"f1": f1, "precision": prec, "recall": rec, "gt_px": g_cnt, "pred_px": p_cnt}
    return res


def compute_line_thickness_std_delta(pred: np.ndarray, gt: np.ndarray) -> float:
    """Measure `std(thickness(pred)[gt_line]) - std(thickness(gt)[gt_line])` via distance transform on GT-line."""
    p = np.asarray(pred, dtype=np.float32)
    g = np.asarray(gt, dtype=np.float32)
    if np.array_equal(p, g):
        return 0.0
    gt_line = _extract_anime_line_mask(g)
    if not np.any(gt_line):
        return 0.0
    pred_line = _extract_anime_line_mask(p)
    edt_gt = _distance_transform_edt(gt_line)
    edt_pred = _distance_transform_edt(pred_line)
    thick_gt = 2.0 * edt_gt[gt_line].astype(np.float64)
    thick_pred = 2.0 * edt_pred[gt_line].astype(np.float64)
    return float(np.std(thick_pred) - np.std(thick_gt))


def _downsample_mask_2x2_any(mask: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    th, tw = int(target_hw[0]), int(target_hw[1])
    if m.shape == (th, tw):
        return m
    h, w = m.shape
    if h == th * 2 and w == tw * 2:
        return m[0::2, 0::2] | m[0::2, 1::2] | m[1::2, 0::2] | m[1::2, 1::2]
    # Arbitrary resize fallback
    import torch
    import torch.nn.functional as F

    t = torch.from_numpy(m.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    out = F.interpolate(t, size=(th, tw), mode="area")
    return out[0, 0].numpy() > 0.25


def _compute_roc_auc_exact(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Pure-NumPy exact ROC-AUC via Mann-Whitney U / average rank sum (NaN if single class)."""
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    ys = np.asarray(y_score, dtype=np.float64).reshape(-1)
    if yt.size == 0 or yt.size != ys.size:
        return float("nan")
    finite = np.isfinite(yt) & np.isfinite(ys)
    yt = yt[finite]
    ys = ys[finite]
    pos = yt > 0.5
    n_pos = int(np.sum(pos))
    n_neg = int(yt.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(ys, kind="mergesort")
    ys_s = ys[order]
    pos_s = pos[order]
    ranks = np.empty(ys_s.size, dtype=np.float64)
    i = 0
    while i < ys_s.size:
        j = i + 1
        while j < ys_s.size and ys_s[j] == ys_s[i]:
            j += 1
        avg_r = 0.5 * (float(i + 1) + float(j))
        ranks[i:j] = avg_r
        i = j
    sum_pos_ranks = float(np.sum(ranks[pos_s]))
    auc = (sum_pos_ranks - 0.5 * float(n_pos) * float(n_pos + 1)) / float(n_pos * n_neg)
    return float(max(0.0, min(1.0, auc)))


def _subsample_1d_deterministic(arr: np.ndarray, max_items: int) -> np.ndarray:
    flat = np.asarray(arr, dtype=np.float64).reshape(-1)
    if flat.size <= max_items:
        return flat
    step = max(1, flat.size // max_items)
    return flat[::step][:max_items]


def compute_gate_diagnostics_summary(
    gate_records: Sequence[Mapping[str, Any]],
    *,
    max_px_per_triplet: int = 8192,
) -> Dict[str, Optional[float]]:
    """Aggregate H2 gate AUROCs & means over damaged, clean, clean_line_half, and clean_line_full."""
    if not gate_records:
        return {
            "gate_auroc_dmg_vs_cln_line": None,
            "gate_auroc_dmg_vs_clean": None,
            "gate_mean_dmg": None,
            "gate_mean_cln_line_half": None,
            "gate_mean_cln_line_full": None,
        }

    dmg_scores: List[np.ndarray] = []
    cln_scores: List[np.ndarray] = []
    cln_line_scores: List[np.ndarray] = []

    dmg_sum, dmg_cnt = 0.0, 0
    cln_full_sum, cln_full_cnt = 0.0, 0
    cln_half_sum, cln_half_cnt = 0.0, 0

    for rec in gate_records:
        gp = rec.get("gate_prob")
        if gp is None:
            continue
        gp_arr = np.asarray(gp, dtype=np.float32)
        dmg = np.asarray(rec["damaged"], dtype=bool)
        cln = np.asarray(rec["clean_mask"], dtype=bool)
        cln_line = np.asarray(rec["clean_line_mask"], dtype=bool)

        if np.any(dmg):
            dv = gp_arr[dmg]
            dmg_sum += float(np.sum(dv, dtype=np.float64))
            dmg_cnt += int(dv.size)
            dmg_scores.append(_subsample_1d_deterministic(dv, max_px_per_triplet))
        if np.any(cln):
            cv = gp_arr[cln]
            cln_scores.append(_subsample_1d_deterministic(cv, max_px_per_triplet))
        if np.any(cln_line):
            lv = gp_arr[cln_line]
            cln_full_sum += float(np.sum(lv, dtype=np.float64))
            cln_full_cnt += int(lv.size)
            cln_line_scores.append(_subsample_1d_deterministic(lv, max_px_per_triplet))

        gh = rec.get("gate_prob_half")
        if gh is not None:
            gh_arr = np.asarray(gh, dtype=np.float32)
            cln_line_h = _downsample_mask_2x2_any(cln_line, (int(gh_arr.shape[0]), int(gh_arr.shape[1])))
            if np.any(cln_line_h):
                lhv = gh_arr[cln_line_h]
                cln_half_sum += float(np.sum(lhv, dtype=np.float64))
                cln_half_cnt += int(lhv.size)

    if dmg_cnt == 0 and cln_full_cnt == 0 and cln_half_cnt == 0 and not dmg_scores:
        return {
            "gate_auroc_dmg_vs_cln_line": None,
            "gate_auroc_dmg_vs_clean": None,
            "gate_mean_dmg": None,
            "gate_mean_cln_line_half": None,
            "gate_mean_cln_line_full": None,
        }

    def _auroc(pos_list: List[np.ndarray], neg_list: List[np.ndarray]) -> Optional[float]:
        if (not pos_list) or (not neg_list):
            return None
        pos_v = np.concatenate(pos_list, axis=0)
        neg_v = np.concatenate(neg_list, axis=0)
        if pos_v.size == 0 or neg_v.size == 0:
            return None
        y_true = np.concatenate([np.ones(pos_v.size, dtype=np.float64), np.zeros(neg_v.size, dtype=np.float64)])
        y_score = np.concatenate([pos_v, neg_v])
        val = float(_compute_roc_auc_exact(y_true, y_score))
        return val if math.isfinite(val) else None

    return {
        "gate_auroc_dmg_vs_cln_line": _auroc(dmg_scores, cln_line_scores),
        "gate_auroc_dmg_vs_clean": _auroc(dmg_scores, cln_scores),
        "gate_mean_dmg": (float(dmg_sum / float(dmg_cnt)) if dmg_cnt > 0 else None),
        "gate_mean_cln_line_half": (float(cln_half_sum / float(cln_half_cnt)) if cln_half_cnt > 0 else None),
        "gate_mean_cln_line_full": (float(cln_full_sum / float(cln_full_cnt)) if cln_full_cnt > 0 else None),
    }


def bootstrap_ci95_clip_clustered(
    clip_val_pairs: Sequence[Tuple[str, float]], *, seed: int = 42, n_boot: int = 2000
) -> Dict[str, Any]:
    by_clip: Dict[str, List[float]] = defaultdict(list)
    for cid, v in clip_val_pairs:
        by_clip[str(cid)].append(float(v))
    clip_means = np.asarray([float(np.mean(vs)) for _, vs in sorted(by_clip.items())], dtype=np.float64)
    n_clips = int(clip_means.size)
    if n_clips == 0:
        return {"n_unique_clips": 0, "mean": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan")}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_clips, size=(n_boot, n_clips))
    boot_means = clip_means[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n_unique_clips": n_clips,
        "n_triplets": len(clip_val_pairs),
        "mean": float(clip_means.mean()),
        "median": float(np.median(clip_means)),
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "frac_neg": float(np.mean(clip_means < 0.0)),
    }


def _first_present(mapping: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for k in keys:
        if k in mapping and mapping[k] is not None:
            return mapping[k]
    raise KeyError(f"Tidak ada satu pun kunci wajib {keys} di aux.")


def forward_extract_full(model: Any, img_a: np.ndarray, img_c: np.ndarray, device: str) -> Dict[str, Any]:
    """Run forward(..., return_aux=True) on full-res RGB [0,1] inputs and extract H2/WF32 outputs."""
    import torch

    a_t = torch.from_numpy(np.ascontiguousarray(img_a.transpose(2, 0, 1), dtype=np.float32)).unsqueeze(0).to(device)
    c_t = torch.from_numpy(np.ascontiguousarray(img_c.transpose(2, 0, 1), dtype=np.float32)).unsqueeze(0).to(device)
    a_pad, oh, ow = _pad_hw_to_multiple(a_t, mult=128)
    c_pad, _, _ = _pad_hw_to_multiple(c_t, mult=128)
    with torch.no_grad():
        _, _, _, aux = model(torch.cat([a_pad, c_pad], dim=1), timestep=0.5, orig_hw=(oh, ow), return_aux=True)

    pred_t = _first_present(aux, ("pred",))
    w0_t = _first_present(aux, ("warped_img0", "w0_final", "w0"))
    w1_t = _first_present(aux, ("warped_img1", "w1_final", "w1"))
    mask_t = _first_present(aux, ("mask", "mask_final"))

    pred = pred_t[0, :, :oh, :ow].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy().astype(np.float32)
    w0 = w0_t[0, :, :oh, :ow].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy().astype(np.float32)
    w1 = w1_t[0, :, :oh, :ow].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy().astype(np.float32)
    mask = mask_t[0, 0, :oh, :ow].clamp(0.0, 1.0).cpu().numpy().astype(np.float32)

    flow_list = aux.get("flow_list")
    if "flow_final" in aux and aux["flow_final"] is not None:
        flow_last = aux["flow_final"][0, :, :oh, :ow].float().cpu().numpy()
    elif isinstance(flow_list, (list, tuple)) and len(flow_list) >= 1:
        flow_last = flow_list[-1][0, :, :oh, :ow].float().cpu().numpy()
    else:
        flow_last = np.zeros((4, oh, ow), dtype=np.float32)

    if isinstance(flow_list, (list, tuple)) and len(flow_list) >= 2:
        flow_b1 = flow_list[1][0, :, :oh, :ow].float().cpu().numpy()
    else:
        flow_b1 = flow_last

    gate_prob = None
    gate_prob_half = None
    if aux.get("gate_prob") is not None:
        gp_t = aux["gate_prob"]
        gate_prob = gp_t[0, 0, :oh, :ow].clamp(0.0, 1.0).float().cpu().numpy().astype(np.float32)
    elif aux.get("gate_logits_full") is not None:
        gl_t = torch.sigmoid(aux["gate_logits_full"].float())
        gate_prob = gl_t[0, 0, :oh, :ow].cpu().numpy().astype(np.float32)

    if aux.get("gate_logits_half") is not None:
        gh_t = torch.sigmoid(aux["gate_logits_half"].float())
        hh, hw_half = max(1, oh // 2), max(1, ow // 2)
        gate_prob_half = gh_t[0, 0, :hh, :hw_half].cpu().numpy().astype(np.float32)

    recomp = np.clip(w0 * mask[:, :, None] + w1 * (1.0 - mask[:, :, None]), 0.0, 1.0).astype(np.float32)
    sanity_diff = float(np.max(np.abs(pred - recomp)))
    return {
        "pred": pred,
        "w0": w0,
        "w1": w1,
        "mask": mask,
        "flow_last": flow_last,
        "flow_b1": flow_b1,
        "gate_prob": gate_prob,
        "gate_prob_half": gate_prob_half,
        "sanity_diff": sanity_diff,
    }


def eval_models_2x2_and_drift(
    subset_name: str,
    rows: Sequence[Mapping[str, Any]],
    allowed_ids: set[str],
    png_cache: Mapping[str, Any],
    mdl_base: Any,
    cand_models: Mapping[str, Any],
    lpips_spatial_fn: Any,
    raft_flow_fn: Optional[Any],
    device: str,
    battle_tids: Optional[set[str]] = None,
    *,
    guard: Optional[SterileEvalGuard] = None,
    decode_fn: Optional[Callable[[str, Mapping[str, Any]], Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, np.ndarray]]]:
    eff_guard = guard if guard is not None else SterileEvalGuard()
    eff_decode = decode_fn if decode_fn is not None else (lambda tid, cache: _decode_from_eval_png_cache_u8(tid, cache, verify_sha=True))

    variant_keys: List[str] = []
    for mname in cand_models:
        variant_keys.extend([f"{mname}_flow_only", f"{mname}_mask_only", f"{mname}_full"])
    recs: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {k: [] for k in variant_keys}
    drift_acc: Dict[str, Dict[str, List[np.ndarray]]] = {
        mname: {"clean_px": [], "clean_lines": []} for mname in cand_models
    }
    gate_records: Dict[str, List[Dict[str, Any]]] = {mname: [] for mname in cand_models}
    max_sanity: Dict[str, float] = {"base": 0.0, **{m: 0.0 for m in cand_models}}
    saved_panels: Dict[str, Dict[str, np.ndarray]] = {}
    jjk_count = sum(1 for r in rows if str(r.get("Series_Group_ID", "")).strip().upper() == "JUJUTSU_KAISEN")

    for idx, row in enumerate(rows):
        eff_guard.assert_row_allowed(row, context=subset_name)
        cid = str(row.get("clip_id") or row.get("triplet_id") or f"s_{idx}")
        tid = str(row.get("triplet_id") or row.get("clip_id"))
        if tid not in allowed_ids:
            raise ValueError(f"Sterility guard failed: {tid!r} not in {subset_name}")
        a_u8, b_u8, c_u8 = eff_decode(tid, png_cache)
        eff_guard.record_allowed_decode()

        img_a = a_u8.astype(np.float32) / 255.0
        gt = b_u8.astype(np.float32) / 255.0
        img_c = c_u8.astype(np.float32) / 255.0
        hw = (int(gt.shape[0]), int(gt.shape[1]))

        sy, sx = _g1_train_crop_slices(row, hw, 576, dry_run_mock=False)
        inside_mask = np.zeros(hw, dtype=bool)
        inside_mask[sy, sx] = True
        outside_mask = ~inside_mask

        cb = forward_extract_full(mdl_base, img_a, img_c, device)
        max_sanity["base"] = max(max_sanity["base"], cb["sanity_diff"])
        enforce_max_sanity_diff({"base": cb["sanity_diff"]}, context=f"{subset_name}:{tid}:base")

        base_pred = cb["pred"]
        base_lp = np.asarray(compute_spatial_lpips_map(base_pred, gt, lpips_spatial_fn=lpips_spatial_fn), dtype=np.float32)
        clean_mask = base_lp < float(DAMAGED_LPIPS_THRESH)
        damaged = ~clean_mask
        cln_in = clean_mask & inside_mask
        cln_out = clean_mask & outside_mask
        base_psnr = float(_compute_psnr_db(base_pred, gt))
        base_line = compute_line_f1_regions(base_pred, gt, clean_mask)
        gt_line = _extract_anime_line_mask(gt)
        clean_line_mask = gt_line & clean_mask

        if battle_tids is not None and tid in battle_tids:
            saved_panels[tid] = {
                "gt": (gt * 255.0).clip(0, 255).astype(np.uint8),
                "pretrained": (base_pred * 255.0).clip(0, 255).astype(np.uint8),
                "base_lp": base_lp.copy(),
                "crop_box": np.asarray([int(sy.start), int(sy.stop), int(sx.start), int(sx.stop)], dtype=np.int32),
            }

        fm_mask = None
        if raft_flow_fn is not None:
            fba = np.asarray(raft_flow_fn(gt, img_a), dtype=np.float32)
            fab = np.asarray(raft_flow_fn(img_a, gt), dtype=np.float32)
            fbc = np.asarray(raft_flow_fn(gt, img_c), dtype=np.float32)
            fcb = np.asarray(raft_flow_fn(img_c, gt), dtype=np.float32)
            if fba.shape[1:] != hw:
                fba = _rescale_flow_2hw_numpy(fba, hw)
            if fab.shape[1:] != hw:
                fab = _rescale_flow_2hw_numpy(fab, hw)
            if fbc.shape[1:] != hw:
                fbc = _rescale_flow_2hw_numpy(fbc, hw)
            if fcb.shape[1:] != hw:
                fcb = _rescale_flow_2hw_numpy(fcb, hw)
            photo = compute_grid_b_photo_errors(img_a, gt, img_c, fba, fbc)
            d0 = compute_grid_b_d0_and_tmap(
                damaged_mask=damaged,
                is_hard_cut_or_held=False,
                flow_ba=fba,
                flow_ab=fab,
                flow_bc=fbc,
                flow_cb=fcb,
                photo_err_min=photo["photo_err_min"],
                err_ba=photo["err_ba"],
                err_bc=photo["err_bc"],
                in_bounds_a=photo["in_bounds_a"],
                in_bounds_c=photo["in_bounds_c"],
            )
            fm_mask = np.isin(d0["cat_map"].astype(np.uint8), FLOW_MISS_D0_CODES).astype(bool)

        mb3 = cb["mask"][:, :, None]
        bf = cb["flow_last"]
        for mname, mdl in cand_models.items():
            cm = forward_extract_full(mdl, img_a, img_c, device)
            max_sanity[mname] = max(max_sanity[mname], cm["sanity_diff"])
            enforce_max_sanity_diff({mname: cm["sanity_diff"]}, context=f"{subset_name}:{tid}:{mname}")
            if tid in saved_panels:
                saved_panels[tid][mname] = (cm["pred"] * 255.0).clip(0, 255).astype(np.uint8)

            if cm["gate_prob"] is not None:
                gate_records[mname].append(
                    {
                        "damaged": damaged,
                        "clean_mask": clean_mask,
                        "clean_line_mask": clean_line_mask,
                        "gate_prob": cm["gate_prob"],
                        "gate_prob_half": cm["gate_prob_half"],
                    }
                )

            cf = cm["flow_last"]
            df0 = np.sqrt((cf[0] - bf[0]) ** 2 + (cf[1] - bf[1]) ** 2)
            df1 = np.sqrt((cf[2] - bf[2]) ** 2 + (cf[3] - bf[3]) ** 2)
            df_avg = (0.5 * (df0 + df1)).astype(np.float32)
            if np.any(clean_mask):
                c_vals = df_avg[clean_mask]
                if c_vals.size > 32768:
                    c_vals = c_vals[:: max(1, c_vals.size // 32768)]
                drift_acc[mname]["clean_px"].append(c_vals)
            if np.any(clean_line_mask):
                drift_acc[mname]["clean_lines"].append(df_avg[clean_line_mask])

            mm3 = cm["mask"][:, :, None]
            vpreds = {
                f"{mname}_flow_only": np.clip(cm["w0"] * mb3 + cm["w1"] * (1.0 - mb3), 0.0, 1.0).astype(np.float32),
                f"{mname}_mask_only": np.clip(cb["w0"] * mm3 + cb["w1"] * (1.0 - mm3), 0.0, 1.0).astype(np.float32),
                f"{mname}_full": cm["pred"],
            }
            for vk, p_img in vpreds.items():
                pred_lp = np.asarray(compute_spatial_lpips_map(p_img, gt, lpips_spatial_fn=lpips_spatial_fn), dtype=np.float32)
                n_dmg = int(damaged.sum())
                n_rec = int((damaged & ((base_lp - pred_lp) >= (float(RECOVERED_REL_DROP) * base_lp))).sum()) if n_dmg > 0 else 0
                n_cln = int(clean_mask.sum())
                cln_sum = float(np.sum(pred_lp[clean_mask] - base_lp[clean_mask], dtype=np.float64)) if n_cln > 0 else 0.0
                n_cln_in = int(cln_in.sum())
                cln_in_sum = float(np.sum(pred_lp[cln_in] - base_lp[cln_in], dtype=np.float64)) if n_cln_in > 0 else 0.0
                n_cln_out = int(cln_out.sum())
                cln_out_sum = float(np.sum(pred_lp[cln_out] - base_lp[cln_out], dtype=np.float64)) if n_cln_out > 0 else 0.0
                imp_fm, wrs_fm, n_fm = 0, 0, 0
                if fm_mask is not None:
                    n_fm = int(fm_mask.sum())
                    if n_fm > 0:
                        imp_fm = int((fm_mask & ((base_lp - pred_lp) >= (float(RECOVERED_REL_DROP) * base_lp))).sum())
                        wrs_fm = int((fm_mask & ((pred_lp - base_lp) >= (float(RECOVERED_REL_DROP) * base_lp))).sum())
                thick_delta = compute_line_thickness_std_delta(p_img, gt) if vk.endswith("_full") else None
                recs[vk].append(
                    (
                        cid,
                        {
                            "n_rec": n_rec,
                            "n_dmg": n_dmg,
                            "cln_sum": cln_sum,
                            "n_cln": n_cln,
                            "cln_in_sum": cln_in_sum,
                            "n_cln_in": n_cln_in,
                            "cln_out_sum": cln_out_sum,
                            "n_cln_out": n_cln_out,
                            "dpsnr": float(_compute_psnr_db(p_img, gt) - base_psnr),
                            "imp_fm": imp_fm,
                            "wrs_fm": wrs_fm,
                            "n_fm": n_fm,
                            "base_line": base_line,
                            "pred_line": compute_line_f1_regions(p_img, gt, clean_mask),
                            "line_thickness_std_delta": thick_delta,
                        },
                    )
                )

    out_variants: Dict[str, Any] = {}
    gate_diag_by_model: Dict[str, Dict[str, Optional[float]]] = {
        mname: compute_gate_diagnostics_summary(gate_records[mname]) for mname in cand_models
    }

    for vk, rlist in recs.items():
        tot_rec = sum(r["n_rec"] for _, r in rlist)
        tot_dmg = sum(r["n_dmg"] for _, r in rlist)
        rec_pairs = [(cid, float(r["n_rec"]) / float(r["n_dmg"])) for cid, r in rlist if r["n_dmg"] > 0]
        rec_ci = bootstrap_ci95_clip_clustered(rec_pairs)
        rec_ci95_lo = float(rec_ci["ci95_lo"]) if (rec_pairs and math.isfinite(float(rec_ci["ci95_lo"]))) else 0.0

        cln_sum = sum(r["cln_sum"] for _, r in rlist)
        tot_cln = sum(r["n_cln"] for _, r in rlist)
        cln_in_sum = sum(r["cln_in_sum"] for _, r in rlist)
        tot_cln_in = sum(r["n_cln_in"] for _, r in rlist)
        cln_out_sum = sum(r["cln_out_sum"] for _, r in rlist)
        tot_cln_out = sum(r["n_cln_out"] for _, r in rlist)
        tot_imp = sum(r["imp_fm"] for _, r in rlist)
        tot_wrs = sum(r["wrs_fm"] for _, r in rlist)
        tot_fm = sum(r["n_fm"] for _, r in rlist)
        line_out: Dict[str, Any] = {}
        for rn in ("all", "clean", "damaged"):
            pairs = [
                (cid, r["pred_line"][rn]["f1"] - r["base_line"][rn]["f1"])
                for cid, r in rlist
                if r["base_line"][rn]["gt_px"] > 0
            ]
            tot_gt = sum(r["base_line"][rn]["gt_px"] for _, r in rlist)
            tot_bp = sum(r["base_line"][rn]["pred_px"] for _, r in rlist)
            tot_pp = sum(r["pred_line"][rn]["pred_px"] for _, r in rlist)
            line_out[rn] = {
                "delta_f1_clip_clustered": bootstrap_ci95_clip_clustered(pairs),
                "base_pred_over_gt_px": float(tot_bp / max(1, tot_gt)),
                "pred_pred_over_gt_px": float(tot_pp / max(1, tot_gt)),
            }

        v_entry: Dict[str, Any] = {
            "recovery_all_damaged": float(tot_rec / max(1, tot_dmg)),
            "recovery_all_damaged_ci95_lo": rec_ci95_lo,
            "delta_lpips_clean": float(cln_sum / max(1, tot_cln)),
            "delta_lpips_clean_inside": float(cln_in_sum / max(1, tot_cln_in)),
            "delta_lpips_clean_outside": float(cln_out_sum / max(1, tot_cln_out)),
            "delta_psnr_db": float(np.mean([r["dpsnr"] for _, r in rlist], dtype=np.float64)),
            "net_flow_miss_recovery": (float((tot_imp - tot_wrs) / float(tot_fm)) if tot_fm > 0 else None),
            "line_f1": line_out,
        }
        if vk.endswith("_full"):
            mname_base = vk[: -len("_full")]
            v_entry["full_rec_all_ci95_lo"] = rec_ci95_lo
            t_vals = [float(r["line_thickness_std_delta"]) for _, r in rlist if r["line_thickness_std_delta"] is not None]
            v_entry["line_thickness_std_delta"] = float(np.mean(t_vals, dtype=np.float64)) if t_vals else 0.0
            v_entry["gate_diagnostics"] = dict(gate_diag_by_model.get(mname_base, {}))
        out_variants[vk] = v_entry

    drift_out: Dict[str, Any] = {}
    for mname, dmap in drift_acc.items():
        drift_out[mname] = {}
        for dk in ("clean_px", "clean_lines"):
            arr = np.concatenate(dmap[dk], axis=0) if dmap[dk] else np.zeros((0,), dtype=np.float32)
            if arr.size > 0:
                drift_out[mname][dk] = {
                    "n_samples": int(arr.size),
                    "mean_px": float(np.mean(arr, dtype=np.float64)),
                    "median_px": float(np.median(arr)),
                    "p95_px": float(np.percentile(arr, 95.0)),
                }
            else:
                drift_out[mname][dk] = {"n_samples": 0, "mean_px": None, "median_px": None, "p95_px": None}

    enforce_max_sanity_diff(max_sanity, context=subset_name)
    return (
        {
            "subset": subset_name,
            "n_triplets": len(rows),
            "jjk_count": int(jjk_count),
            "max_sanity_diff": max_sanity,
            "variants": out_variants,
            "clean_flow_drift_fullres": drift_out,
        },
        saved_panels,
    )


def eval_teacher_epe_and_block1_shift(
    rows: Sequence[Mapping[str, Any]],
    allowed_ids: set[str],
    png_cache: Mapping[str, Any],
    teacher_manifest: Mapping[str, Any],
    base_cache_dir: Path,
    models: Mapping[str, Any],
    device: str,
    *,
    teacher_dir: Path = TEACHER_DIR,
    guard: Optional[SterileEvalGuard] = None,
) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from scripts.anime_v3.losses_v3 import _resize_flow_to

    eff_guard = guard if guard is not None else SterileEvalGuard()
    bin_edges = [0.0, 2.0, 4.0, 8.0, 16.0, 32.0, float("inf")]
    bin_labels = ["0-2px", "2-4px", "4-8px", "8-16px", "16-32px", ">32px"]
    n_bins = len(bin_labels)
    acc: Dict[str, Dict[str, Any]] = {
        m: {
            "px": np.zeros(n_bins, dtype=np.int64),
            "epe_half_sum": np.zeros(n_bins, dtype=np.float64),
            "shift_full_sum": np.zeros(n_bins, dtype=np.float64),
            "b1_shift_full_sum": np.zeros(n_bins, dtype=np.float64),
            "tot_epe_half": 0.0,
            "tot_px": 0,
        }
        for m in models
    }
    mdl_base = models["pretrained"]
    others = [k for k in models if k != "pretrained"]

    for row in rows:
        eff_guard.assert_row_allowed(row, context="teacher_epe_bins")
        tid = str(row["triplet_id"])
        if tid not in allowed_ids:
            raise ValueError(f"Sterility guard failed in EPE bins: {tid!r}")
        a_u8, _, c_u8 = _decode_from_eval_png_cache_u8(tid, png_cache, verify_sha=True)
        eff_guard.record_allowed_decode()
        hw = (int(a_u8.shape[0]), int(a_u8.shape[1]))
        sy, sx = _g1_train_crop_slices(row, hw, 576, dry_run_mock=False)
        y0, x0 = int(sy.start), int(sx.start)
        ch, cw = int(sy.stop - sy.start), int(sx.stop - sx.start)

        with np.load(base_cache_dir / f"{_safe_cache_stem(tid)}.npz") as bc_npz:
            cached_ib = tuple(int(v) for v in bc_npz["inner_box"].tolist())
            if cached_ib != (x0, y0, ch, cw):
                raise ValueError(f"inner_box mismatch for {tid}: {cached_ib} != {(x0, y0, ch, cw)}")
            cm_u8 = np.array(bc_npz["clean_mask_u8"], copy=True)
        if cm_u8.ndim == 2:
            cm_u8 = cm_u8[None, :, :]
        ts = load_teacher_shard_sample(teacher_manifest, tid, shards_root=teacher_dir)
        t_maps = _align_halfres_teacher_maps(
            {
                "teacher_flow_t0": ts["teacher_flow_t0"],
                "teacher_flow_t1": ts["teacher_flow_t1"],
                "valid_ba": ts["valid_ba"],
                "valid_bc": ts["valid_bc"],
            },
            ch // 2,
            cw // 2,
        )
        tf0 = torch.from_numpy(t_maps["teacher_flow_t0"]).unsqueeze(0).to(device)
        tf1 = torch.from_numpy(t_maps["teacher_flow_t1"]).unsqueeze(0).to(device)
        vba = torch.from_numpy(t_maps["valid_ba"]).unsqueeze(0).to(device) > 0.5
        vbc = torch.from_numpy(t_maps["valid_bc"]).unsqueeze(0).to(device) > 0.5
        cm_t = torch.from_numpy(cm_u8.astype(np.float32)).unsqueeze(0).to(device)
        if cm_t.shape[-2:] != tf0.shape[-2:]:
            cm_t = F.interpolate(cm_t, size=tf0.shape[-2:], mode="nearest")
        dmg_h = cm_t <= 0.5
        vba_e = vba & dmg_h
        vbc_e = vbc & dmg_h

        a_f = torch.from_numpy(np.ascontiguousarray(a_u8.astype(np.float32).transpose(2, 0, 1) / 255.0)).unsqueeze(0).to(device)
        c_f = torch.from_numpy(np.ascontiguousarray(c_u8.astype(np.float32).transpose(2, 0, 1) / 255.0)).unsqueeze(0).to(device)
        x_full = torch.cat([a_f, c_f], dim=1)
        ib = [(x0, y0, ch, cw)]

        with torch.no_grad():
            _, _, _, ab = mdl_base.forward_fullframe_crop(x_full, ib, margin=192, orig_hw=hw, return_aux=True)
            bf0 = _resize_flow_to(ab["flow_list"][-1][:, 0:2].float(), tf0.shape[-2:])
            bf1 = _resize_flow_to(ab["flow_list"][-1][:, 2:4].float(), tf1.shape[-2:])
            b1_bf0 = _resize_flow_to(ab["flow_list"][1][:, 0:2].float(), tf0.shape[-2:])
            b1_bf1 = _resize_flow_to(ab["flow_list"][1][:, 2:4].float(), tf1.shape[-2:])
            be0 = torch.sqrt(((bf0 - tf0) ** 2).sum(dim=1, keepdim=True) + 1e-6)
            be1 = torch.sqrt(((bf1 - tf1) ** 2).sum(dim=1, keepdim=True) + 1e-6)
            err_cat = np.concatenate([(be0 * 2.0)[vba_e].cpu().numpy(), (be1 * 2.0)[vbc_e].cpu().numpy()], axis=0)
            bidx = np.digitize(err_cat, bin_edges[1:-1], right=False)

            def _rec(mname: str, mf0: torch.Tensor, mf1: torch.Tensor, b1_0: torch.Tensor, b1_1: torch.Tensor) -> None:
                e0 = torch.sqrt(((mf0 - tf0) ** 2).sum(dim=1, keepdim=True) + 1e-6)[vba_e].cpu().numpy()
                e1 = torch.sqrt(((mf1 - tf1) ** 2).sum(dim=1, keepdim=True) + 1e-6)[vbc_e].cpu().numpy()
                ec = np.concatenate([e0, e1], axis=0)
                s0 = (torch.sqrt(((mf0 - bf0) ** 2).sum(dim=1, keepdim=True) + 1e-12) * 2.0)[vba_e].cpu().numpy()
                s1 = (torch.sqrt(((mf1 - bf1) ** 2).sum(dim=1, keepdim=True) + 1e-12) * 2.0)[vbc_e].cpu().numpy()
                sc = np.concatenate([s0, s1], axis=0)
                bs0 = (torch.sqrt(((b1_0 - b1_bf0) ** 2).sum(dim=1, keepdim=True) + 1e-12) * 2.0)[vba_e].cpu().numpy()
                bs1 = (torch.sqrt(((b1_1 - b1_bf1) ** 2).sum(dim=1, keepdim=True) + 1e-12) * 2.0)[vbc_e].cpu().numpy()
                bsc = np.concatenate([bs0, bs1], axis=0)
                d = acc[mname]
                d["tot_epe_half"] += float(ec.sum(dtype=np.float64))
                d["tot_px"] += int(ec.size)
                for bi in range(n_bins):
                    m = bidx == bi
                    if np.any(m):
                        d["px"][bi] += int(m.sum())
                        d["epe_half_sum"][bi] += float(ec[m].sum(dtype=np.float64))
                        d["shift_full_sum"][bi] += float(sc[m].sum(dtype=np.float64))
                        d["b1_shift_full_sum"][bi] += float(bsc[m].sum(dtype=np.float64))

            _rec("pretrained", bf0, bf1, b1_bf0, b1_bf1)
            for mname in others:
                mdl_m = models[mname]
                if hasattr(mdl_m, "forward_fullframe_crop") and (not getattr(mdl_m, "enable_gated_residual_flow", False)):
                    _, _, _, am = mdl_m.forward_fullframe_crop(x_full, ib, margin=192, orig_hw=hw, return_aux=True)
                    fl_last = am["flow_list"][-1]
                    fl_b1 = am["flow_list"][1]
                else:
                    _, _, _, am = mdl_m(x_full, timestep=0.5, orig_hw=hw, return_aux=True)
                    fl_last = am.get("flow_final", am["flow_list"][-1])[:, :, y0 : y0 + ch, x0 : x0 + cw]
                    fl_b1 = am["flow_list"][1][:, :, y0 : y0 + ch, x0 : x0 + cw]
                mf0 = _resize_flow_to(fl_last[:, 0:2].float(), tf0.shape[-2:])
                mf1 = _resize_flow_to(fl_last[:, 2:4].float(), tf1.shape[-2:])
                b1_0 = _resize_flow_to(fl_b1[:, 0:2].float(), tf0.shape[-2:])
                b1_1 = _resize_flow_to(fl_b1[:, 2:4].float(), tf1.shape[-2:])
                _rec(mname, mf0, mf1, b1_0, b1_1)

    base_d = acc["pretrained"]
    out: Dict[str, Any] = {}
    for mname, d in acc.items():
        bins_res: Dict[str, Any] = {}
        for bi, bl in enumerate(bin_labels):
            cnt = int(d["px"][bi])
            mh = float(d["epe_half_sum"][bi] / max(1, cnt))
            bh = float(base_d["epe_half_sum"][bi] / max(1, int(base_d["px"][bi])))
            bins_res[bl] = {
                "px": cnt,
                "epe_full_px": mh * 2.0,
                "delta_epe_full_px": (mh - bh) * 2.0,
                "rel_reduction_vs_base": float((bh - mh) / max(1e-12, bh)),
                "mean_flow_shift_full_px": float(d["shift_full_sum"][bi] / max(1, cnt)),
                "mean_block1_flow_shift_full_px": float(d["b1_shift_full_sum"][bi] / max(1, cnt)),
            }
        out[mname] = {
            "mean_epe_full_px": float(2.0 * d["tot_epe_half"] / max(1, d["tot_px"])),
            "rel_reduction_total": float((base_d["tot_epe_half"] - d["tot_epe_half"]) / max(1e-12, base_d["tot_epe_half"])),
            "bins": bins_res,
        }
    return out


def compute_weight_movement(backbone_p: Path, ckpt_paths: Mapping[str, Path]) -> Dict[str, Any]:
    import torch

    raw_b = torch.load(backbone_p, map_location="cpu", weights_only=True)
    if "state_dict" in raw_b:
        raw_b = raw_b["state_dict"]
    base = {k.replace("module.", ""): v.float() for k, v in raw_b.items() if not k.replace("module.", "").startswith(("teacher.", "caltime."))}
    res: Dict[str, Any] = {}
    for lbl, cp in ckpt_paths.items():
        ck = torch.load(cp, map_location="cpu", weights_only=True)
        sd = ck.get("ema_state_dict") or ck.get("state_dict") or {}
        blk_out: Dict[str, float] = {}
        for blk in ("encode", "block0", "block1", "block2", "block3", "block4"):
            dsq, bsq = 0.0, 0.0
            for bk, bv in base.items():
                target_k = "backbone." + bk
                if bk.startswith(blk + ".") and (target_k in sd):
                    dsq += float((sd[target_k].float() - bv).norm().item() ** 2)
                    bsq += float(bv.norm().item() ** 2)
            blk_out[blk] = float((dsq ** 0.5) / max(1e-12, bsq ** 0.5))
        res[lbl] = {
            "ckpt_sha256": _sha256_file(cp),
            "rel_delta_by_block": blk_out,
            "alpha": float(ck.get("metadata", {}).get("alpha", float("nan"))),
            "step": ck.get("metadata", {}).get("step"),
        }
    return res


def extract_pregate_payload(
    mname: str,
    ckpt_path: Path,
    rand64_res: Mapping[str, Any],
    ctrl_res: Mapping[str, Any],
    *,
    guard: Optional[SterileEvalGuard] = None,
    eval_series_filter: str = "",
    ctrl_seen_eval_count: Optional[int] = None,
    jjk_rand64_eval_count: Optional[int] = None,
    cudnn_deterministic: bool = True,
    allow_tf32: bool = False,
) -> Dict[str, Any]:
    eff_guard = guard if guard is not None else SterileEvalGuard()
    if eff_guard.dev_unseen_frames_decoded != 0 or eff_guard.dev_unseen_evaluated:
        raise RuntimeError(
            f"Sterility guard failed (#784): dev_unseen_frames_decoded={eff_guard.dev_unseen_frames_decoded}, "
            f"dev_unseen_evaluated={eff_guard.dev_unseen_evaluated}"
        )

    sanity_r64 = enforce_max_sanity_diff(rand64_res.get("max_sanity_diff", {}), context=f"{mname}:rand64")
    sanity_ctrl = enforce_max_sanity_diff(ctrl_res.get("max_sanity_diff", {}), context=f"{mname}:ctrl_seen")
    max_sanity_val = max(sanity_r64, sanity_ctrl)

    def _split_dict(res: Mapping[str, Any]) -> Dict[str, Any]:
        vf = res["variants"][f"{mname}_flow_only"]
        vm = res["variants"][f"{mname}_mask_only"]
        vu = res["variants"][f"{mname}_full"]
        gdiag = vu.get("gate_diagnostics") or {}
        d: Dict[str, Any] = {
            "flow_only_rec_all": float(vf["recovery_all_damaged"]),
            "mask_only_rec_all": float(vm["recovery_all_damaged"]),
            "full_rec_all": float(vu["recovery_all_damaged"]),
            "full_rec_all_ci95_lo": float(vu.get("full_rec_all_ci95_lo", vu.get("recovery_all_damaged_ci95_lo", 0.0))),
            "flow_only_clean_line_f1": float(vf["line_f1"]["clean"]["delta_f1_clip_clustered"]["mean"]),
            "flow_only_clean_line_f1_ci95_lo": float(vf["line_f1"]["clean"]["delta_f1_clip_clustered"]["ci95_lo"]),
            "flow_only_clean_line_f1_ci95_hi": float(vf["line_f1"]["clean"]["delta_f1_clip_clustered"]["ci95_hi"]),
            "all_delta_line_f1": float(vu["line_f1"]["all"]["delta_f1_clip_clustered"]["mean"]),
            "all_delta_line_f1_ci95_lo": float(vu["line_f1"]["all"]["delta_f1_clip_clustered"]["ci95_lo"]),
            "all_delta_line_f1_ci95_hi": float(vu["line_f1"]["all"]["delta_f1_clip_clustered"]["ci95_hi"]),
            "mask_only_all_delta_line_f1": float(vm["line_f1"]["all"]["delta_f1_clip_clustered"]["mean"]),
            "mask_only_damaged_delta_line_f1": float(vm["line_f1"]["damaged"]["delta_f1_clip_clustered"]["mean"]),
            "full_dclean": float(vu["delta_lpips_clean"]),
            "flow_only_dclean": float(vf["delta_lpips_clean"]),
            "mask_only_dclean": float(vm["delta_lpips_clean"]),
            "dclean_inside": float(vu["delta_lpips_clean_inside"]),
            "dclean_outside": float(vu["delta_lpips_clean_outside"]),
            "delta_psnr_db": float(vu["delta_psnr_db"]),
            "net_flow_miss_recovery": vu["net_flow_miss_recovery"],
            "gate_auroc_dmg_vs_cln_line": gdiag.get("gate_auroc_dmg_vs_cln_line"),
            "gate_auroc_dmg_vs_clean": gdiag.get("gate_auroc_dmg_vs_clean"),
            "gate_mean_dmg": gdiag.get("gate_mean_dmg"),
            "gate_mean_cln_line_half": gdiag.get("gate_mean_cln_line_half"),
            "gate_mean_cln_line_full": gdiag.get("gate_mean_cln_line_full"),
            "line_thickness_std_delta": float(vu.get("line_thickness_std_delta", 0.0)),
        }
        return d

    r64_dict = _split_dict(rand64_res)
    ctrl_dict = _split_dict(ctrl_res)
    ev_sha = get_evaluator_sha256()

    diag_block: Dict[str, Any] = {
        "gate_auroc_dmg_vs_cln_line": r64_dict["gate_auroc_dmg_vs_cln_line"],
        "gate_auroc_dmg_vs_clean": r64_dict["gate_auroc_dmg_vs_clean"],
        "gate_mean_dmg": r64_dict["gate_mean_dmg"],
        "gate_mean_cln_line_half": r64_dict["gate_mean_cln_line_half"],
        "gate_mean_cln_line_full": r64_dict["gate_mean_cln_line_full"],
        "line_thickness_std_delta": r64_dict["line_thickness_std_delta"],
        "train_rand64": {k: r64_dict[k] for k in (
            "gate_auroc_dmg_vs_cln_line",
            "gate_auroc_dmg_vs_clean",
            "gate_mean_dmg",
            "gate_mean_cln_line_half",
            "gate_mean_cln_line_full",
            "line_thickness_std_delta",
        )},
        "ctrl_seen": {k: ctrl_dict[k] for k in (
            "gate_auroc_dmg_vs_cln_line",
            "gate_auroc_dmg_vs_clean",
            "gate_mean_dmg",
            "gate_mean_cln_line_half",
            "gate_mean_cln_line_full",
            "line_thickness_std_delta",
        )},
    }

    parsed_filter = parse_eval_series_filter(eval_series_filter)
    norm_filter = ",".join(parsed_filter)
    eff_ctrl_cnt = int(ctrl_seen_eval_count) if ctrl_seen_eval_count is not None else int(ctrl_res.get("n_triplets", 0))
    if jjk_rand64_eval_count is not None:
        eff_jjk_cnt = int(jjk_rand64_eval_count)
    elif rand64_res.get("jjk_count") is not None:
        eff_jjk_cnt = int(rand64_res["jjk_count"])
    elif parsed_filter == ("JUJUTSU_KAISEN",):
        eff_jjk_cnt = int(rand64_res.get("n_triplets", 0))
    else:
        eff_jjk_cnt = 0

    return {
        "schema_version": EVALUATOR_SCHEMA_VERSION,
        "evaluator_sha256": ev_sha,
        "model_name": mname,
        "ema_ckpt_path": str(Path(ckpt_path).resolve()),
        "ema_ckpt_sha256": _sha256_file(Path(ckpt_path)),
        "dry_run_mock": False,
        "dev_unseen_frames_decoded": int(eff_guard.dev_unseen_frames_decoded),
        "dev_unseen_evaluated": bool(eff_guard.dev_unseen_evaluated),
        "max_sanity_diff": float(max_sanity_val),
        "eval_series_filter": norm_filter,
        "ctrl_seen_eval_count": eff_ctrl_cnt,
        "jjk_rand64_eval_count": eff_jjk_cnt,
        "cudnn_deterministic": bool(cudnn_deterministic),
        "allow_tf32": bool(allow_tf32),
        "ctrl_seen_overlap_disclosure": "10/10 episode overlap with train_1529; secondary/gate-analog only; train_rand64 is primary.",
        "train_rand64": r64_dict,
        "ctrl_seen_14": ctrl_dict,
        "diagnostics": diag_block,
    }


def render_battle6_panels(
    panels_data: Mapping[str, Mapping[str, np.ndarray]],
    selected_6: Sequence[Mapping[str, Any]],
    col_order: Sequence[Tuple[str, str]],
    out_dir: Path,
) -> List[str]:
    import cv2

    out_dir.mkdir(parents=True, exist_ok=True)
    written: List[str] = []
    for item in selected_6:
        tid = str(item["triplet_id"])
        if tid not in panels_data:
            continue
        pd = panels_data[tid]
        base_lp = pd["base_lp"]
        h, w = base_lp.shape
        k = 576
        if h >= k and w >= k:
            ii = cv2.integral(base_lp.astype(np.float64))
            win_sum = ii[k:, k:] - ii[:-k, k:] - ii[k:, :-k] + ii[:-k, :-k]
            py, px = np.unravel_index(int(np.argmax(win_sum)), win_sum.shape)
        else:
            py, px = 0, 0
        sy_z, sx_z = slice(int(py), min(h, int(py + k))), slice(int(px), min(w, int(px + k)))

        tiles_zoom = []
        tiles_full = []
        for key, label in col_order:
            if key not in pd:
                continue
            rgb = pd[key]
            zt = cv2.cvtColor(rgb[sy_z, sx_z], cv2.COLOR_RGB2BGR).copy()
            cv2.rectangle(zt, (0, 0), (zt.shape[1], 34), (15, 15, 15), -1)
            cv2.putText(zt, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
            tiles_zoom.append(zt)
            ft = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
            cv2.rectangle(ft, (sx_z.start, sy_z.start), (sx_z.stop - 1, sy_z.stop - 1), (0, 255, 255), 4)
            ft = cv2.resize(ft, (640, 360), interpolation=cv2.INTER_AREA)
            cv2.rectangle(ft, (0, 0), (640, 28), (15, 15, 15), -1)
            cv2.putText(ft, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            tiles_full.append(ft)

        def _grid_2x3(tiles: List[np.ndarray]) -> np.ndarray:
            if not tiles:
                raise ValueError(f"Tidak ada kolom battle6 yang cocok di col_order untuk {tid!r}.")
            while len(tiles) < 6:
                tiles.append(np.zeros_like(tiles[0]))
            r1 = np.concatenate(tiles[:3], axis=1)
            r2 = np.concatenate(tiles[3:6], axis=1)
            return np.concatenate([r1, r2], axis=0)

        subset_tag = str(item.get("subset") or "eval")
        p_zoom = out_dir / f"{subset_tag}_{tid}_zoom576.png"
        p_full = out_dir / f"{subset_tag}_{tid}_fullframe.png"
        cv2.imwrite(str(p_zoom), _grid_2x3(tiles_zoom))
        cv2.imwrite(str(p_full), _grid_2x3(tiles_full))
        written.extend([str(p_zoom), str(p_full)])
    return written


# --------------------------------------------------------------------------- CLI Entrypoint


def main(argv: Optional[Sequence[str]] = None) -> int:
    import torch
    from model.IFNet_AnimeV3 import build_ifnet_anime_v3, load_anime_v3_checkpoint

    ap = argparse.ArgumentParser(description="WF #33 / WF #32 Sterile Evaluator")
    ap.add_argument("--mode", choices=("compare_2ep", "eval_4ep_pregate"), required=True)
    ap.add_argument("--ckpt", type=str, default=None, help="Single EMA checkpoint for eval_4ep_pregate")
    ap.add_argument("--model-name", type=str, default="winner_4ep")
    ap.add_argument("--out-json", type=str, default=None)
    ap.add_argument("--eval-series-filter", type=str, default="", help="Filter seen series (e.g. JUJUTSU_KAISEN)")
    ap.add_argument("--strict-pregate", action="store_true", help="Enforce strict mode/step/total_steps/ema_state_dict checks")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--splits-dir", type=str, default=str(SPLITS_DIR))
    ap.add_argument("--teacher-dir", type=str, default=str(TEACHER_DIR))
    ap.add_argument("--train-ff-dir", type=str, default=str(TRAIN_FF_DIR))
    ap.add_argument("--eval-ff-dir", type=str, default=str(EVAL_FF_DIR))
    ap.add_argument("--shared-cache-dir", type=str, default=str(SHARED_CACHE_DIR))
    ap.add_argument("--backbone-ckpt", type=str, default=None)
    ap.add_argument(
        "--battle6-json",
        type=str,
        default=None,
        help="Optional battle6 selected_6 JSON manifest to render 6-panel visual comparisons",
    )
    ap.add_argument(
        "--render-battle6-dir",
        type=str,
        default=None,
        help="Output directory for 6-panel battle PNG renders (defaults to out-json parent / visual_panels_4ep in eval_4ep_pregate)",
    )
    args = ap.parse_args(argv)
    validate_strict_pregate_cli_args(
        strict_pregate=bool(args.strict_pregate),
        eval_series_filter=args.eval_series_filter,
    )

    t0 = time.perf_counter()
    device = str(args.device)
    if device.startswith("cuda") and (not torch.cuda.is_available()):
        raise RuntimeError("CUDA wajib tersedia.")
    det_flags = configure_deterministic_torch(device)

    splits_dir = Path(args.splits_dir)
    teacher_dir = Path(args.teacher_dir)
    train_ff_dir = Path(args.train_ff_dir)
    eval_ff_dir = Path(args.eval_ff_dir)
    shared_cache_dir = Path(args.shared_cache_dir)

    # Fail-closed sterility: prebuilt splits ONLY, extract dev_unseen into SterileEvalGuard immediately
    split_res = load_and_verify_prebuilt_wf30_splits(
        splits_dir, enforce_exact_counts=True, require_frame_hashes_checked=True
    )
    dev_unseen_rows = split_res.pop("dev_unseen_rows", [])
    guard = SterileEvalGuard(
        forbidden_triplet_ids=[str(r.get("triplet_id") or r.get("clip_id") or "") for r in dev_unseen_rows],
        forbidden_clip_ids=[str(r.get("clip_id") or "") for r in dev_unseen_rows],
    )
    train_rows = split_res["train_rows"]
    ctrl_rows_all = split_res["ctrl_seen_rows"]
    assert_sterile_wf30_rows(train_rows, allowed_series=TRAIN_SERIES_G1_G2, context="wf32_eval:train")
    assert_sterile_wf30_rows(ctrl_rows_all, allowed_series=CTRL_SEEN_SERIES, context="wf32_eval:ctrl")
    train_id_set = {str(r["triplet_id"]) for r in train_rows}
    ctrl_id_set = {str(r.get("triplet_id") or r.get("clip_id")) for r in ctrl_rows_all}
    if train_id_set & ctrl_id_set:
        raise ValueError("Train/ctrl overlap!")

    g1_rows = select_g1_stratified_rows(train_rows, n_total=24)
    rand64_all = select_rand64_train_rows(train_rows, g1_rows, seed=42, per_series=32)
    rand64_rows, ctrl_rows, filter_counts = filter_rows_by_series(
        rand64_all, ctrl_rows_all, eval_series_filter=args.eval_series_filter
    )

    backbone_p = _resolve_and_verify_backbone_ckpt(
        data_root=REPO_ROOT,
        backbone_ckpt=args.backbone_ckpt,
        dry_run_mock=False,
        expected_flownet_sha256=PINNED_FLOWNET_SHA256,
    )
    teacher_manifest = verify_teacher_shards_manifest(
        teacher_dir / "teacher_shards_manifest.json",
        shards_root=teacher_dir,
        allow_dry_run_mock=False,
        expected_flownet_sha256=PINNED_FLOWNET_SHA256,
        expected_raft_sha256=PINNED_RAFT_SHA256,
    )
    train_png_cache = _load_fullframe_source_png_cache(
        train_rows,
        mode="g2_train_sterile",
        train_fullframe_dir=train_ff_dir,
        eval_frames_dir=None,
        dry_run_mock=False,
        enforce_exact_counts=True,
    )
    eval_png_cache = _load_eval_frames_png_manifest(eval_ff_dir)

    bundle = build_precheck_models(data_root=REPO_ROOT, device=device, dry_run_mock=False)
    lpips_fn = bundle["lpips_spatial_fn"]
    raft_fn = bundle["raft_flow_fn"]
    del bundle["rife_s10_fn"]
    gc.collect()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    mdl_base = build_ifnet_anime_v3(backbone_ckpt_path=backbone_p, device=device).eval()

    if args.mode == "compare_2ep":
        arm_a_ckpt = OUT_ROOT / "arm_a_block234/ema_g2_train_sterile_C.pt"
        arm_b_ckpt = OUT_ROOT / "arm_b_block1234/ema_g2_train_sterile_C.pt"
        ckpt_map = {
            "run1_ep2": RUN1_EP2_CKPT,
            "p2_ep2": P2_EP2_CKPT,
            "arm_a_ep2": arm_a_ckpt,
            "arm_b_ep2": arm_b_ckpt,
        }
        cand_models: Dict[str, Any] = {}
        for k, cp in ckpt_map.items():
            validate_eval_checkpoint(cp, strict_pregate=args.strict_pregate)
            m, _ = load_anime_v3_checkpoint(cp, device=device, use_ema=True)
            cand_models[k] = m.eval()

        selected_6, battle_tids = load_battle6_config(args.battle6_json or (OUT_ROOT / "prelocked_6_battle_triplets.json"))

        print("[1/4] Evaluating ctrl_seen...", flush=True)
        ctrl_eval, panels_ctrl = eval_models_2x2_and_drift(
            "ctrl_seen_14",
            ctrl_rows,
            ctrl_id_set,
            eval_png_cache,
            mdl_base,
            cand_models,
            lpips_fn,
            raft_fn,
            device,
            battle_tids,
            guard=guard,
        )
        del raft_fn, bundle["raft_flow_fn"]
        gc.collect()
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

        print("[2/4] Evaluating train_rand64...", flush=True)
        rand64_eval, panels_r64 = eval_models_2x2_and_drift(
            "train_rand64",
            rand64_rows,
            train_id_set,
            train_png_cache,
            mdl_base,
            cand_models,
            lpips_fn,
            None,
            device,
            battle_tids,
            guard=guard,
        )
        del lpips_fn, bundle
        gc.collect()
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

        print("[3/4] Computing damaged-valid Teacher EPE bins...", flush=True)
        epe_models = {"pretrained": mdl_base, **cand_models}
        epe_bins = eval_teacher_epe_and_block1_shift(
            rand64_rows,
            train_id_set,
            train_png_cache,
            teacher_manifest,
            shared_cache_dir,
            epe_models,
            device,
            teacher_dir=teacher_dir,
            guard=guard,
        )
        w_move = compute_weight_movement(backbone_p, ckpt_map)

        print("[4/4] Rendering panels & evaluating Gates...", flush=True)
        all_panels = {**panels_ctrl, **panels_r64}
        col_order = [
            ("pretrained", "Pretrained RIFE v4.26"),
            ("run1_ep2", "Run 1 ep2 (wtf=0.01)"),
            ("p2_ep2", "P2 ep2 (wtf=0.05, no anchor)"),
            ("arm_a_ep2", "WF32 Arm A ep2 (b2..4+anchor)"),
            ("arm_b_ep2", "WF32 Arm B ep2 (b1..4+anchor)"),
            ("gt", "Ground Truth"),
        ]
        panel_dir = Path(args.render_battle6_dir).resolve() if args.render_battle6_dir else (OUT_ROOT / "visual_panels_2ep")
        panel_files = render_battle6_panels(all_panels, selected_6, col_order, panel_dir)

        gate_checks: Dict[str, Any] = {}
        pregate_payloads: Dict[str, Any] = {}
        for k, cp in ckpt_map.items():
            pl = extract_pregate_payload(
                k,
                cp,
                rand64_eval,
                ctrl_eval,
                guard=guard,
                eval_series_filter=filter_counts["eval_series_filter"],
                ctrl_seen_eval_count=filter_counts["ctrl_seen_eval_count"],
                jjk_rand64_eval_count=filter_counts["jjk_rand64_eval_count"],
                cudnn_deterministic=det_flags["cudnn_deterministic"],
                allow_tf32=det_flags["allow_tf32"],
            )
            pregate_payloads[k] = pl
            gate_checks[k] = evaluate_wf32_pregate_metrics(pl)

        dc_out_a_r64 = pregate_payloads["arm_a_ep2"]["train_rand64"]["dclean_outside"]
        dc_out_b_r64 = pregate_payloads["arm_b_ep2"]["train_rand64"]["dclean_outside"]
        dc_out_a_ctrl = pregate_payloads["arm_a_ep2"]["ctrl_seen_14"]["dclean_outside"]
        dc_out_b_ctrl = pregate_payloads["arm_b_ep2"]["ctrl_seen_14"]["dclean_outside"]
        arm_b_out_not_worse_than_a = bool(
            (dc_out_b_r64 - dc_out_a_r64 <= 0.0005) and (dc_out_b_ctrl - dc_out_a_ctrl <= 0.0005)
        )
        b1_shift_gt32 = float(epe_bins["arm_b_ep2"]["bins"][">32px"]["mean_block1_flow_shift_full_px"])
        b1_rel_dw = float(w_move["arm_b_ep2"]["rel_delta_by_block"]["block1"])
        epe16_a = float(epe_bins["arm_a_ep2"]["bins"]["16-32px"]["rel_reduction_vs_base"])
        epe16_b = float(epe_bins["arm_b_ep2"]["bins"]["16-32px"]["rel_reduction_vs_base"])
        epe32_a = float(epe_bins["arm_a_ep2"]["bins"][">32px"]["rel_reduction_vs_base"])
        epe32_b = float(epe_bins["arm_b_ep2"]["bins"][">32px"]["rel_reduction_vs_base"])
        rec_a = float(pregate_payloads["arm_a_ep2"]["train_rand64"]["flow_only_rec_all"])
        rec_b = float(pregate_payloads["arm_b_ep2"]["train_rand64"]["flow_only_rec_all"])
        arm_b_extra_epe16 = epe16_b - epe16_a
        arm_b_extra_epe32 = epe32_b - epe32_a
        arm_b_extra_flow_rec = rec_b - rec_a
        arm_b_beats_a_margin = bool(
            (arm_b_extra_epe16 >= 0.02) or (arm_b_extra_epe32 >= 0.02) or (arm_b_extra_flow_rec >= 0.01)
        )
        arm_b_all_gates = bool(gate_checks["arm_b_ep2"]["passed"] and arm_b_out_not_worse_than_a)
        arm_a_all_gates = bool(gate_checks["arm_a_ep2"]["passed"])
        arm_b_inconclusive = bool((b1_shift_gt32 < 1.0) and (b1_rel_dw < 0.005) and (not arm_b_beats_a_margin))

        if arm_b_all_gates and (arm_b_beats_a_margin or (not arm_a_all_gates)):
            recommended_winner = "arm_b_block1234"
        elif arm_a_all_gates:
            recommended_winner = "arm_a_block234"
        else:
            recommended_winner = "NONE_HOLD_AUDIT"

        out_full = {
            "schema_version": COMPARE_2EP_SCHEMA_VERSION,
            "evaluator_schema_version": EVALUATOR_SCHEMA_VERSION,
            "evaluator_sha256": get_evaluator_sha256(),
            "elapsed_sec": float(time.perf_counter() - t0),
            "dry_run_mock": False,
            "dev_unseen_frames_decoded": int(guard.dev_unseen_frames_decoded),
            "dev_unseen_evaluated": bool(guard.dev_unseen_evaluated),
            "eval_series_filter": filter_counts["eval_series_filter"],
            "ctrl_seen_eval_count": filter_counts["ctrl_seen_eval_count"],
            "jjk_rand64_eval_count": filter_counts["jjk_rand64_eval_count"],
            "cudnn_deterministic": det_flags["cudnn_deterministic"],
            "allow_tf32": det_flags["allow_tf32"],
            "ctrl_seen_overlap_disclosure": "10/10 episode overlap with train_1529; secondary/gate-analog only.",
            "train_rand64_eval": rand64_eval,
            "ctrl_seen_14_eval": ctrl_eval,
            "teacher_epe_bins_rand64": epe_bins,
            "weight_movement": w_move,
            "pregate_payloads": pregate_payloads,
            "gate_checks_1_to_4": gate_checks,
            "arm_b_vs_arm_a_decision": {
                "arm_a_passed_gates_1_to_4": arm_a_all_gates,
                "arm_b_passed_gates_1_to_4": bool(gate_checks["arm_b_ep2"]["passed"]),
                "arm_b_outside_not_worse_than_a": arm_b_out_not_worse_than_a,
                "arm_b_extra_epe_16_32": arm_b_extra_epe16,
                "arm_b_extra_epe_gt32": arm_b_extra_epe32,
                "arm_b_extra_flow_rec_rand64": arm_b_extra_flow_rec,
                "arm_b_beats_a_margin": arm_b_beats_a_margin,
                "arm_b_block1_shift_gt32_px": b1_shift_gt32,
                "arm_b_block1_rel_delta_w": b1_rel_dw,
                "arm_b_inconclusive": arm_b_inconclusive,
                "recommended_winner": recommended_winner,
            },
            "visual_panel_files": panel_files,
        }
        out_p = Path(args.out_json) if args.out_json else (OUT_ROOT / "wf32_compare_2ep_sterile_result.json")
        _atomic_write_json_safe(out_p, out_full)
        print(f"DONE compare_2ep in {time.perf_counter() - t0:.1f}s -> {out_p}", flush=True)
        return 0

    # mode == eval_4ep_pregate
    if not args.ckpt or not args.out_json:
        raise ValueError("--ckpt dan --out-json wajib untuk --mode eval_4ep_pregate.")
    ckpt_p = Path(args.ckpt).resolve()
    validate_eval_checkpoint(ckpt_p, strict_pregate=args.strict_pregate)
    selected_6: List[Dict[str, Any]] = []
    battle_tids: Optional[set[str]] = None
    render_battle6_dir: Optional[Path] = None
    if args.battle6_json or args.render_battle6_dir:
        battle_cfg_p = Path(args.battle6_json) if args.battle6_json else (OUT_ROOT / "prelocked_6_battle_triplets.json")
        selected_6, battle_tids = load_battle6_config(battle_cfg_p)
        render_battle6_dir = (
            Path(args.render_battle6_dir).resolve()
            if args.render_battle6_dir
            else (Path(args.out_json).resolve().parent / "visual_panels_4ep")
        )

    m_win, _ = load_anime_v3_checkpoint(ckpt_p, device=device, use_ema=True)
    cand_models = {args.model_name: m_win.eval()}
    ctrl_eval, panels_ctrl = eval_models_2x2_and_drift(
        "ctrl_seen_14",
        ctrl_rows,
        ctrl_id_set,
        eval_png_cache,
        mdl_base,
        cand_models,
        lpips_fn,
        raft_fn,
        device,
        battle_tids,
        guard=guard,
    )
    del raft_fn, bundle["raft_flow_fn"]
    gc.collect()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    rand64_eval, panels_r64 = eval_models_2x2_and_drift(
        "train_rand64",
        rand64_rows,
        train_id_set,
        train_png_cache,
        mdl_base,
        cand_models,
        lpips_fn,
        None,
        device,
        battle_tids,
        guard=guard,
    )
    del lpips_fn, bundle
    gc.collect()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    epe_bins = eval_teacher_epe_and_block1_shift(
        rand64_rows,
        train_id_set,
        train_png_cache,
        teacher_manifest,
        shared_cache_dir,
        {"pretrained": mdl_base, **cand_models},
        device,
        teacher_dir=teacher_dir,
        guard=guard,
    )
    w_move = compute_weight_movement(backbone_p, {args.model_name: ckpt_p})
    payload = extract_pregate_payload(
        args.model_name,
        ckpt_p,
        rand64_eval,
        ctrl_eval,
        guard=guard,
        eval_series_filter=filter_counts["eval_series_filter"],
        ctrl_seen_eval_count=filter_counts["ctrl_seen_eval_count"],
        jjk_rand64_eval_count=filter_counts["jjk_rand64_eval_count"],
        cudnn_deterministic=det_flags["cudnn_deterministic"],
        allow_tf32=det_flags["allow_tf32"],
    )
    gchk = evaluate_wf32_pregate_metrics(payload)
    payload["gates_1_to_4_check"] = gchk
    payload["teacher_epe_bins_rand64"] = epe_bins
    payload["weight_movement"] = w_move
    payload["clean_flow_drift_fullres"] = {
        "train_rand64": rand64_eval["clean_flow_drift_fullres"][args.model_name],
        "ctrl_seen_14": ctrl_eval["clean_flow_drift_fullres"][args.model_name],
    }
    if battle_tids is not None and render_battle6_dir is not None:
        all_panels = {**panels_ctrl, **panels_r64}
        col_order = [
            ("pretrained", "Pretrained RIFE v4.26"),
            (args.model_name, args.model_name),
            ("gt", "Ground Truth"),
        ]
        payload["visual_panel_files"] = render_battle6_panels(all_panels, selected_6, col_order, render_battle6_dir)
    payload["elapsed_sec"] = float(time.perf_counter() - t0)
    out_p = Path(args.out_json).resolve()
    _atomic_write_json_safe(out_p, payload)
    print(f"DONE eval_4ep_pregate in {time.perf_counter() - t0:.1f}s -> {out_p} passed={gchk['passed']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
