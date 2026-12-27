"""WF #30 Package 30D (#396) — Portable Dual-Runtime Trainer (Local 8 GB & Google Colab) & Gates G0–G2.

Integrates:
- `model/IFNet_AnimeV3.py` (Package 30C)
- `scripts/anime_v3/losses_v3.py` (Package 30C)
- `scripts/anime_v3/splits_and_teacher.py` (Package 30B)

Modes (`--mode`):
- `g0_probe`: step-0 FP32 parity <= 1e-5, live finite gradients, crop probe
  576 -> 512 -> 448 -> 384 -> 320 (microbatch 2 -> 1) under <= 6,795 MiB cap on full Arm C.
- `g1_overfit`: 24 sterile triplets (augmentations OFF), locked 1,500 steps with at most
  1x restart FROM STEP 0 on a 3,000-step cosine schedule if last-100-step mean loss drops
  >= 2% vs preceding 100 steps; inside-crop gate RecAll >= 10% & dClean <= +0.001.
- `g2_screen`: 4 epochs (1,528 steps on 1,529 triplets, effective_batch=4), full-frame 1080p
  evaluation on dev_unseen (AKUDAMA+KATSUGEKI) & ctrl_seen (DS+JJK), paired clip bootstrap CI95,
  LineF1/PSNR tolerances, visibility ROC-AUC, and alpha logging.
- `train_full` / `eval_dev`: full training & standalone dev evaluation.

Invariants:
- torch_on_import == False (lazy torch imports only inside runtime functions)
- 0 AST assert statements in production code
- 0 access/decode of hold24, Val v3, or Test
- Atomic portable checkpoints (`last_state.pt` + `ema_*.pt`) resumable across path/GPU/microbatch
  with fail-closed recipe/manifest/code digest validation.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import io
import json
import math
import os
import random
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.anime_v3.losses_v3 import (  # noqa: E402
    DEFAULT_W_CHARB,
    DEFAULT_W_CLEAN_ANCHOR,
    DEFAULT_W_CLEAN_FLOW_ANCHOR,
    DEFAULT_W_DISTS,
    DEFAULT_W_LAP,
    DEFAULT_W_SOBEL,
    DEFAULT_W_TEACHER_FLOW,
    DEFAULT_W_VIS_BCE,
    apply_anime_v3_augmentation,
    build_dists_loss_fn,
    compute_anime_v3_losses,
    compute_effective_batch_valid_denoms,
    compute_grad_norm_ratio_and_cosine,
)
from scripts.anime_v3.splits_and_teacher import (  # noqa: E402
    DEFAULT_DATA_ROOT,
    DEFAULT_PATCH_ROOT_REL,
    DEV_UNSEEN_SERIES,
    FLOWNET_CKPT_REL,
    PINNED_FLOWNET_SHA256,
    PINNED_RAFT_SHA256,
    RAFT_TEACHER_CKPT_REL,
    TRAIN_SERIES_G1_G2,
    VIS_NEG_ERR_THRESH,
    VIS_POS_ERR_THRESH,
    _atomic_write_json,
    _decode_rgb_float01,
    _sha256_file,
    _validate_relative_posix_path,
    assert_sterile_wf30_rows,
    build_and_audit_wf30_splits,
    compute_visibility_labels,
    load_and_verify_prebuilt_wf30_splits,
    load_teacher_shard_sample,
    select_g1_stratified_rows,
    verify_teacher_shards_manifest,
)

# --------------------------------------------------------------------------- Locked Constants

TRAIN_STATE_SCHEMA_VERSION: str = "wf30_train_state_v1"
WF30_PLAN_DIGEST_PREFIX: str = "23768f6b"

VALID_MODES: Tuple[str, ...] = ("g0_probe", "g1_overfit", "g2_screen", "g2_train_sterile", "train_full", "eval_dev")
VALID_ARMS: Tuple[str, ...] = ("A", "B", "C", "C_bce0")
VALID_ARMS_CLI: Tuple[str, ...] = ("A", "B", "C", "C_bce0", "ALL")
VALID_CONTEXT_MODES: Tuple[str, ...] = ("patch", "fullframe")
DEFAULT_CONTEXT_MODE: str = "patch"
DEFAULT_CONTEXT_MARGIN_PATCH: int = 128
DEFAULT_CONTEXT_MARGIN_FULLFRAME: int = 192
DEFAULT_CONTEXT_MARGIN: int = DEFAULT_CONTEXT_MARGIN_PATCH
FULLFRAME_BASE_CACHE_SCHEMA_VERSION: str = "wf31_fullframe_base_cache_v2"
FULLFRAME_RAM_CACHE_MAX_ROWS: int = 64

# Locked G0 probe order & VRAM cap
G0_CROP_PROBE_ORDER: Tuple[int, ...] = (576, 512, 448, 384, 320)
G0_MICROBATCH_PROBE_ORDER: Tuple[int, ...] = (2, 1)
G0_MICROBATCH_PROBE_ORDER_FULLFRAME: Tuple[int, ...] = (1,)
G0_MAX_VRAM_MIB: float = 6795.0
G0_VRAM_EXTRA_PROBE_THRESH_MIB: float = 6300.0
STEP0_FP32_PARITY_MAX_ABS: float = 1e-5
G0_FF_CROP_PARITY_MEAN_MAX: float = 1e-5
G0_FF_CROP_PARITY_MAX_HARD: float = 1e-2
G0_FF_CROP_PARITY_MAX_WARN_HOLD: float = 1e-3

# Locked optimizer & schedule recipe (WF #30 Rev 3)
LOCKED_EFFECTIVE_BATCH: int = 4
LOCKED_LR_BACKBONE: float = 3e-5
LOCKED_LR_NEW_MODULES: float = 3e-4
LOCKED_COARSE_LR_SCALE: float = 0.25
LOCKED_WEIGHT_DECAY: float = 1e-4
LOCKED_WARMUP_FRAC: float = 0.05
LOCKED_MIN_LR_RATIO: float = 0.10
LOCKED_GRAD_CLIP_NORM: float = 1.0
LOCKED_EMA_DECAY: float = 0.999

# WF #32 locked allowlist & thresholds
ALLOWED_UNFROZEN_BLOCKS: Tuple[str, ...] = ("block1", "block2", "block3", "block4")
DEFAULT_UNFROZEN_BLOCKS: Tuple[str, ...] = ("block2", "block3", "block4")
WF32_PREGATE_REQUIRED_STEP: int = 1528
WF32_PREGATE_PROOF_SCHEMA_VERSION: str = "wf32_pregate_proof_v1"
WF32_G0_STEP0_ANCHOR_MEAN_MAX: float = 1e-4
WF32_G0_STEP0_ANCHOR_MAX_MAX: float = 1e-2
WF32_G0_ANCHOR_OVERHEAD_MAX_RATIO: float = 0.50
WF32_PREGATE_FLOW_ONLY_REC_MIN: float = 0.015
WF32_PREGATE_FULL_REC_MIN: float = 0.035
WF32_PREGATE_CLEAN_LINEF1_CI95_LO_MIN_RAND64: float = -0.037618
WF32_PREGATE_CLEAN_LINEF1_CI95_LO_MIN_CTRL: float = -0.089548
WF32_PREGATE_ALL_LINEF1_MIN: float = -0.010
WF32_PREGATE_ALL_LINEF1_CI95_HI_MIN: float = -0.005
WF32_PREGATE_DCLEAN_MAX: float = 0.001

# WF #33 H2 gated residual flow defaults & contracts (all opt-in; WF #30-32 defaults unchanged)
WF33_PREGATE_PROOF_SCHEMA_VERSION: str = "wf33_pregate_proof_v1"
WF33_EVALUATOR_SCHEMA_VERSION: str = "wf33_sterile_eval_v1"
WF33_MAX_SANITY_DIFF: float = 1e-5
WF33_G0_STEP0_DELTA_FLOW_MAX_ABS: float = 1e-4
WF33_G0_DET_OVERHEAD_MAX_RATIO: float = 0.25
WF33_DEFAULT_GATE_BASE_CH: int = 24
WF33_DEFAULT_GATE_WARMUP_STEPS: int = 200
WF33_DEFAULT_MIXED_CROP_RATIO: float = 0.5
WF33_DEFAULT_CLEAN_V2_SIGMA: float = 3.0
WF33_DEFAULT_CLEAN_V2_TAU: float = 0.72
WF33_DEFAULT_W_GATE: float = 1.0
WF33_DEFAULT_W_DELTA_CLEAN_REG: float = 0.002
WF33_AUTOSTOP_MIN_G_DMG: float = 0.30
WF33_AUTOSTOP_MAX_G_CLN_LINE: float = 0.15
WF33_AUTOSTOP_MAX_STRIKES: int = 2

# WF #34 H2 v2 gated residual flow defaults & contracts (all opt-in; WF #30-33 defaults unchanged)
WF34_H2_SCHEMA_VERSIONS: Tuple[str, ...] = ("ifnet_anime_v3_h2_v1", "ifnet_anime_v3_h2_v2")
WF34_WF_VERSIONS_ALL: Tuple[str, ...] = ("wf32", "wf33", "wf34", "wf35", "wf36")
WF34_WF_VERSIONS_H2: Tuple[str, ...] = ("wf33", "wf34", "wf35", "wf36")
WF34_VALID_GATE_ARCH_VERSIONS: Tuple[str, ...] = ("v1", "v2")
WF34_VALID_GATE_LOSS_MODES: Tuple[str, ...] = ("pixel_weighted", "region_balanced")
WF34_DEFAULT_GATE_ARCH_VERSION: str = "v1"
WF34_DEFAULT_GATE_LOSS_MODE: str = "pixel_weighted"
WF34_DEFAULT_W_GATE_HINGE: float = 1.0
WF34_DEFAULT_GATE_HINGE_TAU: float = 0.08
WF34_DEFAULT_LR_GATE_P1_V1: float = LOCKED_LR_NEW_MODULES
WF34_DEFAULT_LR_GATE_P1_V2: float = 1e-3
WF34_DEFAULT_WD_GATE_V1: float = LOCKED_WEIGHT_DECAY
WF34_DEFAULT_WD_GATE_V2: float = 1e-3
WF34_DEFAULT_GATE_DROPOUT_V1: float = 0.0
WF34_DEFAULT_GATE_DROPOUT_V2: float = 0.1
WF34_DEFAULT_W_DELTA_LINE_MULT: float = 2.0
WF34_DEFAULT_PHASE1_MIN_AUC: float = 0.80
WF34_DEFAULT_PHASE1_MIN_G_DMG: float = 0.50
WF34_DEFAULT_PHASE1_MAX_G_CLN_LINE: float = 0.15
WF34_DEFAULT_PHASE2_MAX_CLEAN_LINE_DRIFT_PX: float = 0.25
WF34_REGION_BALANCED_W_DMG: float = 2.5
WF34_REGION_BALANCED_W_CLEAN: float = 1.0
WF34_REGION_BALANCED_W_CLEAN_LINE: float = 1.5
WF34_REGION_BALANCED_W_DICE: float = 0.0
WF34_REGION_BALANCED_W_TV: float = 0.02

# WF #35 3-class v3 label, fresh holdout, & split-G1 LPIPS gate defaults (all opt-in; WF #30-34 defaults unchanged)
WF35_VALID_CLEAN_LABEL_VERSIONS: Tuple[str, ...] = ("v2", "v3")
WF35_DEFAULT_CLEAN_LABEL_VERSION: str = "v2"
WF35_DEFAULT_CLEAN_V3_SIGMA_FINE: float = 2.5
WF35_DEFAULT_CLEAN_V3_SIGMA_COARSE: float = 6.0
WF35_DEFAULT_CLEAN_V3_SIGMA_L1: float = 3.0
WF35_DEFAULT_CLEAN_V3_TAU_DMG: float = 0.75
WF35_DEFAULT_CLEAN_V3_TAU_CLEAN: float = 0.90
WF35_DEFAULT_CLEAN_V3_L1_CLEAN_MAX: float = 0.03
WF35_DEFAULT_CLEAN_V3_L1_DMG_MIN: float = 0.07
WF35_VALID_H2_HOLDOUT_SLICES: Tuple[str, ...] = ("default", "fresh")
WF35_DEFAULT_H2_HOLDOUT_SLICE: str = "default"
WF35_PHASE1_HOLDOUT_MANIFEST_SCHEMA: str = "wf35_phase1_holdout_manifest_v1"
WF35_PHASE1_LPIPS_GATE_SCHEMA: str = "wf35_phase1_lpips_gate_v1"
WF35_PHASE1_LPIPS_MAX_REF_CLN_EVAL_LN: float = 0.15
WF35_PHASE1_LPIPS_MIN_AUC_REF: float = 0.90

# WF #36 gated twin mask, mask clean reg, immutable Phase-1 snapshot, & Phase-2 init defaults (all opt-in; WF #30-35 unchanged)
WF36_DEFAULT_W_MASK_CLEAN_REG: float = 0.0
WF36_DEFAULT_W_MASK_TV: float = 0.0
WF36_INIT_PHASE1_ALLOWED_SIG_DIFF_KEYS: frozenset = frozenset(
    {
        "enable_gated_twin_mask",
        "w_mask_clean_reg",
        "w_mask_tv",
        "lr_backbone",
        "w_teacher_flow",
        "w_delta_clean_reg",
        "wf_version",
        "phase2_max_clean_line_drift_px",
        "phase2_max_clean_nl_drift_px",
        "phase2_max_delta_l1_clean",
    }
)

# Locked G1 & G2 budgets and gates
G1_N_TRIPLETS: int = 24
G1_BASE_STEPS: int = 1500
G1_EXTENDED_STEPS: int = 3000
G1_EXTEND_LOSS_WINDOW: int = 100
G1_EXTEND_MIN_REL_DROP: float = 0.02
G1_REC_ALL_MIN: float = 0.10
G1_DCLEAN_MAX: float = 0.001

G2_EPOCHS: int = 4
G2_REC_ALL_MIN: float = 0.03
G2_DCLEAN_MAX: float = 0.001
G2_LINEF1_CI95_HI_MIN: float = -0.005
G2_LINEF1_MEAN_DROP_MAX: float = 0.010
G2_PSNR_DELTA_MIN_DB: float = -0.05


class G2NumericEvaluationError(ValueError):
    """Fail-closed numeric integrity error during G2 evaluation (NaN/Inf maps/metrics or zero-clean subset)."""

    def __init__(
        self,
        message: str,
        *,
        subset: str,
        clip_id: str,
        metric: str,
        ckpt_path: str,
        ckpt_kind: str,
    ) -> None:
        super().__init__(message)
        self.subset = str(subset)
        self.clip_id = str(clip_id)
        self.metric = str(metric)
        self.ckpt_path = str(ckpt_path)
        self.ckpt_kind = str(ckpt_kind)


# --------------------------------------------------------------------------- Pure-NumPy Helpers (Zero Torch)


def _code_digest() -> str:
    h = hashlib.sha256()
    for rel in (
        "scripts/train_ifnet_anime_v3.py",
        "model/IFNet_AnimeV3.py",
        "scripts/anime_v3/losses_v3.py",
        "scripts/anime_v3/clean_mask_v2.py",
        "scripts/anime_v3/splits_and_teacher.py",
        "scripts/anime_v3/train_fullframe.py",
    ):
        p = REPO_ROOT / rel
        if p.is_file():
            h.update(f"{rel}:{_sha256_file(p)}\n".encode("utf-8"))
    return h.hexdigest()


def _rows_digest(rows: Sequence[Mapping[str, Any]]) -> str:
    """Hash complete canonical row columns (not just triplet_id) so any coordinate/path change invalidates resume."""
    canonical = [{str(k): str(v) for k, v in sorted(r.items())} for r in rows]
    return hashlib.sha256(json.dumps(canonical, separators=(",", ":"), sort_keys=True).encode("utf-8")).hexdigest()


def compute_cosine_lr_multiplier(
    step: int,
    total_steps: int,
    *,
    warmup_frac: float = LOCKED_WARMUP_FRAC,
    min_lr_ratio: float = LOCKED_MIN_LR_RATIO,
) -> float:
    """Cosine schedule with linear warmup (5%) and min LR floor (10%)."""
    tot = max(1, int(total_steps))
    s = max(0, int(step))
    warmup_steps = max(1, int(round(tot * float(warmup_frac))))
    if s < warmup_steps:
        return float(s + 1) / float(warmup_steps)
    if s >= tot:
        return float(min_lr_ratio)
    progress = float(s - warmup_steps) / float(max(1, tot - warmup_steps))
    cos_val = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))
    return float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * cos_val


def should_extend_g1_from_step0(
    loss_history: Sequence[float],
    *,
    window: int = G1_EXTEND_LOSS_WINDOW,
    min_rel_drop: float = G1_EXTEND_MIN_REL_DROP,
) -> bool:
    """Return True iff mean loss of last `window` steps is >= `min_rel_drop` lower than preceding `window` steps."""
    w = int(window)
    if w < 1 or len(loss_history) < 2 * w:
        return False
    prev = [float(x) for x in loss_history[-2 * w : -w]]
    last = [float(x) for x in loss_history[-w:]]
    if not all(math.isfinite(x) for x in prev + last):
        return False
    prev_mean = float(np.mean(prev))
    last_mean = float(np.mean(last))
    if prev_mean <= 1e-12:
        return False
    rel_drop = (prev_mean - last_mean) / prev_mean
    return bool(rel_drop >= float(min_rel_drop))


def compute_binary_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Pure-NumPy exact ROC-AUC via Mann-Whitney U / rank sum (returns NaN if single class)."""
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
    # Vectorized exact tie-average ranks (bit-identical to Mann-Whitney U; #797)
    n_tot = int(ys_s.size)
    diff_idx = np.flatnonzero(ys_s[1:] != ys_s[:-1]) + 1
    starts = np.empty(diff_idx.size + 1, dtype=np.int64)
    starts[0] = 0
    starts[1:] = diff_idx
    ends = np.empty(diff_idx.size + 1, dtype=np.int64)
    ends[:-1] = diff_idx
    ends[-1] = n_tot
    avg_ranks = 0.5 * (starts.astype(np.float64) + 1.0 + ends.astype(np.float64))
    ranks = np.repeat(avg_ranks, ends - starts)
    sum_pos_ranks = float(np.sum(ranks[pos_s]))
    auc = (sum_pos_ranks - 0.5 * float(n_pos) * float(n_pos + 1)) / float(n_pos * n_neg)
    return float(max(0.0, min(1.0, auc)))


def paired_clip_bootstrap_ci95(
    values: Sequence[float],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired clip-level bootstrap 95% CI (pure NumPy)."""
    arr = np.asarray([float(v) for v in values], dtype=np.float64)
    if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
        return {"mean": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan"), "n_clips": int(arr.size), "valid": False}
    rng = np.random.default_rng(int(seed))
    n = int(arr.size)
    idx = rng.integers(0, n, size=(max(1, int(n_bootstrap)), n))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean": float(np.mean(arr)),
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "n_clips": n,
        "valid": True,
    }


def evaluate_g2_gate(metrics: Mapping[str, Any]) -> Dict[str, Any]:
    """Evaluate locked WF #30 Rev 3 Gate 2 criteria on full-frame 1080p dev_unseen metrics."""
    rec = metrics.get("recovery_all_damaged")
    rec_ci = metrics.get("recovery_ci95", {})
    net_fm = metrics.get("net_flow_miss_recovery")
    dcln = metrics.get("delta_lpips_clean")
    lf1_delta = metrics.get("delta_line_f1_1px")
    lf1_ci = metrics.get("delta_line_f1_1px_ci95", {})
    dpsnr = metrics.get("delta_psnr_db")

    def _ok_num(x: Any) -> bool:
        return (not isinstance(x, bool)) and isinstance(x, (int, float, np.number)) and math.isfinite(float(x))

    checks = {
        "rec_all_ok": bool(_ok_num(rec) and float(rec) >= G2_REC_ALL_MIN),
        "rec_ci95_lo_gt_0": bool(
            isinstance(rec_ci, Mapping)
            and rec_ci.get("valid") is True
            and _ok_num(rec_ci.get("ci95_lo"))
            and float(rec_ci["ci95_lo"]) > 0.0
        ),
        "net_fm_gt_0": bool(_ok_num(net_fm) and float(net_fm) > 0.0),
        "dclean_ok": bool(_ok_num(dcln) and float(dcln) <= G2_DCLEAN_MAX),
        "line_f1_screening_ok": bool(
            _ok_num(lf1_delta)
            and float(lf1_delta) >= -G2_LINEF1_MEAN_DROP_MAX
            and isinstance(lf1_ci, Mapping)
            and lf1_ci.get("valid") is True
            and _ok_num(lf1_ci.get("ci95_hi"))
            and float(lf1_ci["ci95_hi"]) >= G2_LINEF1_CI95_HI_MIN
        ),
        "psnr_ok": bool(_ok_num(dpsnr) and float(dpsnr) >= G2_PSNR_DELTA_MIN_DB),
    }
    return {"passed": all(checks.values()), "checks": checks}


def resolve_arm_config(arm: str) -> Dict[str, Any]:
    """Resolve locked ablation arm configuration (A, B, C, C_bce0)."""
    if arm not in VALID_ARMS:
        raise ValueError(f"Arm wajib salah satu dari {VALID_ARMS}, diterima: {arm!r}")
    if arm == "A":
        return {
            "arm": "A",
            "train_vis_modules": False,
            "w_teacher_flow": 0.0,
            "w_vis_bce": 0.0,
            "w_dists": DEFAULT_W_DISTS,
        }
    if arm == "B":
        return {
            "arm": "B",
            "train_vis_modules": False,
            "w_teacher_flow": DEFAULT_W_TEACHER_FLOW,
            "w_vis_bce": 0.0,
            "w_dists": DEFAULT_W_DISTS,
        }
    if arm == "C":
        return {
            "arm": "C",
            "train_vis_modules": True,
            "w_teacher_flow": DEFAULT_W_TEACHER_FLOW,
            "w_vis_bce": DEFAULT_W_VIS_BCE,
            "w_dists": DEFAULT_W_DISTS,
        }
    # C_bce0: control Arm C with visibility architecture trainable but BCE=0
    return {
        "arm": "C_bce0",
        "train_vis_modules": True,
        "w_teacher_flow": DEFAULT_W_TEACHER_FLOW,
        "w_vis_bce": 0.0,
        "w_dists": DEFAULT_W_DISTS,
    }


def _validate_nonneg_finite(val: Any, name: str) -> float:
    if isinstance(val, bool):
        raise ValueError(f"{name} wajib float finite >= 0.0, bukan bool: {val!r}")
    fval = float(val)
    if (not math.isfinite(fval)) or fval < 0.0:
        raise ValueError(f"{name} wajib finite >= 0.0, diterima: {val!r}")
    return fval


def validate_context_config(
    context_mode: str = DEFAULT_CONTEXT_MODE,
    context_margin: Optional[int] = None,
) -> Tuple[str, int]:
    """Fail-closed validation for M4 context mode & margin (explicit default 192 for fullframe, 128 for patch)."""
    cm = str(context_mode).strip()
    if cm not in VALID_CONTEXT_MODES:
        raise ValueError(f"--context-mode wajib salah satu dari {VALID_CONTEXT_MODES}, diterima: {context_mode!r}")
    if context_margin is None:
        eff_margin = DEFAULT_CONTEXT_MARGIN_FULLFRAME if cm == "fullframe" else DEFAULT_CONTEXT_MARGIN_PATCH
        return cm, int(eff_margin)
    if isinstance(context_margin, bool) or not isinstance(context_margin, int):
        raise ValueError(f"--context-margin wajib int >= 0, diterima: {context_margin!r}")
    if int(context_margin) < 0:
        raise ValueError(f"--context-margin wajib >= 0, diterima: {context_margin!r}")
    return cm, int(context_margin)


def resolve_mode_augment_policy(
    mode: str,
    context_mode: str = DEFAULT_CONTEXT_MODE,
) -> bool:
    """Resolve locked WF #31 R2 augmentation policy:
    - g1_overfit / g1_overfit_ext: False (patch & fullframe)
    - g2_screen + fullframe: False (preserves shuffle & seed; no hflip/vflip/time_reverse)
    - g2_screen + patch: True (unchanged)
    - train_full (patch & fullframe): True (unchanged)
    """
    m = str(mode).strip()
    cm = str(context_mode).strip()
    if cm not in VALID_CONTEXT_MODES:
        raise ValueError(f"context_mode tidak valid untuk resolve_mode_augment_policy: {context_mode!r}")
    if m in ("g1_overfit", "g1_overfit_ext"):
        return False
    if m in ("g2_screen", "g2_train_sterile"):
        return False if cm == "fullframe" else True
    if m == "train_full":
        return True
    return False


def _resolve_effective_num_workers(
    num_workers: int,
    *,
    dry_run_mock: bool,
    context_mode: str,
    use_ram_cache: bool,
) -> int:
    """Auto-override workers=0 when fullframe uint8 RAM cache is active (<=64 rows); keep workers>0 on large datasets."""
    if dry_run_mock:
        return 0
    if str(context_mode) == "fullframe" and bool(use_ram_cache):
        return 0
    return max(0, int(num_workers))


def evaluate_fullframe_crop_parity(
    mean_abs: float,
    max_abs: float,
) -> Dict[str, Any]:
    """Evaluate WF #31 R2 G0 fullframe-crop FP32 parity thresholds:
    - Finite & mean <= 1e-5 & max <= 1e-3 -> pass
    - Finite & mean <= 1e-5 & 1e-3 < max <= 1e-2 -> hold_confirm_24train (requires 24-train confirmation; blocks auto-pass)
    - Non-finite or mean > 1e-5 or max > 1e-2 -> fail
    """
    mean_ok = (not isinstance(mean_abs, bool)) and math.isfinite(float(mean_abs)) and float(mean_abs) <= G0_FF_CROP_PARITY_MEAN_MAX
    max_finite = (not isinstance(max_abs, bool)) and math.isfinite(float(max_abs))
    max_hard_ok = bool(max_finite and float(max_abs) <= G0_FF_CROP_PARITY_MAX_HARD)
    hard_passed = bool(mean_ok and max_hard_ok)
    hold_required = bool(hard_passed and float(max_abs) > G0_FF_CROP_PARITY_MAX_WARN_HOLD)
    if not hard_passed:
        status = "fail"
    elif hold_required:
        status = "hold_confirm_24train"
    else:
        status = "pass"
    return {
        "status": status,
        "hard_passed": hard_passed,
        "hold_for_24train_confirm": hold_required,
        "passed": bool(hard_passed and (not hold_required)),
        "mean_max_thresh": G0_FF_CROP_PARITY_MEAN_MAX,
        "max_warn_hold_thresh": G0_FF_CROP_PARITY_MAX_WARN_HOLD,
        "max_hard_thresh": G0_FF_CROP_PARITY_MAX_HARD,
    }


def parse_unfrozen_blocks(raw: Optional[Any]) -> Tuple[str, ...]:
    """Parse & validate WF #32 --unfrozen-blocks allowlist (block1..block4 only; reject encode/block0/duplicates/empty)."""
    if raw is None:
        return DEFAULT_UNFROZEN_BLOCKS
    if isinstance(raw, str):
        parts = [tok.strip() for tok in raw.split(",")]
        if not parts or any(not tok for tok in parts):
            raise ValueError(f"--unfrozen-blocks tidak valid (kosong atau ada elemen kosong): {raw!r}")
    elif isinstance(raw, (list, tuple)):
        parts = []
        for item in raw:
            if not isinstance(item, str) or (not item.strip()):
                raise ValueError(f"--unfrozen-blocks mengandung elemen tidak valid: {item!r}")
            parts.append(item.strip())
        if not parts:
            raise ValueError("--unfrozen-blocks tidak boleh kosong.")
    else:
        raise ValueError(f"--unfrozen-blocks wajib string koma atau sequence string, diterima: {raw!r}")

    seen: set[str] = set()
    for tok in parts:
        if tok in ("encode", "block0") or (tok not in ALLOWED_UNFROZEN_BLOCKS):
            raise ValueError(
                f"Blok {tok!r} tidak diizinkan pada --unfrozen-blocks (allowlist: {ALLOWED_UNFROZEN_BLOCKS}; "
                "encode/block0 wajib tetap beku)."
            )
        if tok in seen:
            raise ValueError(f"Duplikat blok {tok!r} tidak diizinkan pada --unfrozen-blocks: {raw!r}")
        seen.add(tok)
    return tuple(b for b in ALLOWED_UNFROZEN_BLOCKS if b in seen)


def validate_lr_backbone(val: Any) -> float:
    """Validate --lr-backbone (strictly positive finite float, non-bool)."""
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"lr_backbone wajib float finite > 0, bukan bool: {val!r}")
    try:
        fv = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"lr_backbone wajib float finite > 0, diterima: {val!r}") from exc
    if (not math.isfinite(fv)) or fv <= 0.0:
        raise ValueError(f"lr_backbone wajib float finite > 0, diterima: {val!r}")
    return fv


def validate_max_steps_override(val: Optional[Any]) -> Optional[int]:
    """Validate --max-steps-override (None or strictly positive non-bool integer)."""
    if val is None:
        return None
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"max_steps_override wajib int > 0, bukan bool: {val!r}")
    if isinstance(val, (int, np.integer)):
        iv = int(val)
    elif isinstance(val, float) and math.isfinite(val) and val == math.trunc(val):
        iv = int(val)
    else:
        raise ValueError(f"max_steps_override wajib int > 0, diterima: {val!r}")
    if iv <= 0:
        raise ValueError(f"max_steps_override wajib > 0, diterima: {val!r}")
    return iv


def _get_default_w_gate_pixel_weighted() -> Tuple[float, float, float]:
    """Lazy import of DEFAULT_W_GATE_* from losses_v3 (#806; preserves torch_on_import == False)."""
    from scripts.anime_v3.losses_v3 import (
        DEFAULT_W_GATE_CLEAN,
        DEFAULT_W_GATE_CLEAN_LINE,
        DEFAULT_W_GATE_DMG,
    )

    return float(DEFAULT_W_GATE_DMG), float(DEFAULT_W_GATE_CLEAN), float(DEFAULT_W_GATE_CLEAN_LINE)


def validate_h2_config(
    *,
    enable_gated_residual_flow: bool = False,
    gate_base_ch: int = WF33_DEFAULT_GATE_BASE_CH,
    twin_grad_ckpt: bool = False,
    gate_warmup_steps: int = WF33_DEFAULT_GATE_WARMUP_STEPS,
    mixed_crop_ratio: float = WF33_DEFAULT_MIXED_CROP_RATIO,
    train_series_filter: str = "",
    clean_v2_sigma: float = WF33_DEFAULT_CLEAN_V2_SIGMA,
    clean_v2_tau: float = WF33_DEFAULT_CLEAN_V2_TAU,
    w_gate: float = WF33_DEFAULT_W_GATE,
    w_delta_clean_reg: float = WF33_DEFAULT_W_DELTA_CLEAN_REG,
    deterministic_base_label: bool = False,
    gate_arch_version: str = WF34_DEFAULT_GATE_ARCH_VERSION,
    use_dark_ridge_lines: bool = False,
    gate_loss_mode: str = WF34_DEFAULT_GATE_LOSS_MODE,
    w_gate_hinge: float = WF34_DEFAULT_W_GATE_HINGE,
    gate_hinge_tau: float = WF34_DEFAULT_GATE_HINGE_TAU,
    lr_gate_p1: Optional[float] = None,
    wd_gate: Optional[float] = None,
    freeze_gate_phase2: bool = False,
    teacher_use_twin_flow: bool = False,
    gate_dropout: Optional[float] = None,
    w_delta_line_mult: float = WF34_DEFAULT_W_DELTA_LINE_MULT,
    phase1_min_auc: float = WF34_DEFAULT_PHASE1_MIN_AUC,
    phase1_min_g_dmg: float = WF34_DEFAULT_PHASE1_MIN_G_DMG,
    phase1_max_g_cln_line: float = WF34_DEFAULT_PHASE1_MAX_G_CLN_LINE,
    phase2_max_clean_line_drift_px: float = WF34_DEFAULT_PHASE2_MAX_CLEAN_LINE_DRIFT_PX,
    w_gate_dmg: Optional[float] = None,
    w_gate_clean: Optional[float] = None,
    w_gate_clean_line: Optional[float] = None,
    clean_label_version: str = WF35_DEFAULT_CLEAN_LABEL_VERSION,
    clean_v3_tau_dmg: float = WF35_DEFAULT_CLEAN_V3_TAU_DMG,
    clean_v3_tau_clean: float = WF35_DEFAULT_CLEAN_V3_TAU_CLEAN,
    clean_v3_l1_clean_max: float = WF35_DEFAULT_CLEAN_V3_L1_CLEAN_MAX,
    clean_v3_l1_dmg_min: float = WF35_DEFAULT_CLEAN_V3_L1_DMG_MIN,
    h2_holdout_slice: str = WF35_DEFAULT_H2_HOLDOUT_SLICE,
    enable_gated_twin_mask: bool = False,
    w_mask_clean_reg: float = WF36_DEFAULT_W_MASK_CLEAN_REG,
    w_mask_tv: float = WF36_DEFAULT_W_MASK_TV,
    phase2_max_clean_nl_drift_px: Optional[float] = None,
    phase2_max_delta_l1_clean: Optional[float] = None,
) -> Dict[str, Any]:
    """Validate WF #33/#34/#35/#36 H2 gated residual flow parameters (fail-closed)."""
    if isinstance(gate_base_ch, (bool, np.bool_)) or int(gate_base_ch) < 4:
        raise ValueError(f"--gate-base-ch wajib int >= 4, diterima: {gate_base_ch!r}")
    if isinstance(gate_warmup_steps, (bool, np.bool_)) or int(gate_warmup_steps) < 0:
        raise ValueError(f"--gate-warmup-steps wajib int >= 0, diterima: {gate_warmup_steps!r}")
    mcr = _validate_nonneg_finite(mixed_crop_ratio, "mixed_crop_ratio")
    if mcr > 1.0:
        raise ValueError(f"--mixed-crop-ratio wajib dalam [0.0, 1.0], diterima: {mixed_crop_ratio!r}")
    sig_v2 = _validate_nonneg_finite(clean_v2_sigma, "clean_v2_sigma")
    if sig_v2 <= 0.0:
        raise ValueError(f"--clean-v2-sigma wajib > 0, diterima: {clean_v2_sigma!r}")
    tau_v2 = _validate_nonneg_finite(clean_v2_tau, "clean_v2_tau")
    if tau_v2 > 1.0:
        raise ValueError(f"--clean-v2-tau wajib dalam [0.0, 1.0], diterima: {clean_v2_tau!r}")
    wg = _validate_nonneg_finite(w_gate, "w_gate")
    wdcr = _validate_nonneg_finite(w_delta_clean_reg, "w_delta_clean_reg")

    gav = str(gate_arch_version or WF34_DEFAULT_GATE_ARCH_VERSION).strip().lower()
    if gav not in WF34_VALID_GATE_ARCH_VERSIONS:
        raise ValueError(
            f"--gate-arch-version wajib salah satu dari {WF34_VALID_GATE_ARCH_VERSIONS}, diterima: {gate_arch_version!r}"
        )
    glm = str(gate_loss_mode or WF34_DEFAULT_GATE_LOSS_MODE).strip().lower()
    if glm not in WF34_VALID_GATE_LOSS_MODES:
        raise ValueError(
            f"--gate-loss-mode wajib salah satu dari {WF34_VALID_GATE_LOSS_MODES}, diterima: {gate_loss_mode!r}"
        )
    wgh = _validate_nonneg_finite(w_gate_hinge, "w_gate_hinge")
    ght = _validate_nonneg_finite(gate_hinge_tau, "gate_hinge_tau")
    if ght > 1.0:
        raise ValueError(f"--gate-hinge-tau wajib dalam [0.0, 1.0], diterima: {gate_hinge_tau!r}")
    raw_lr_g = (
        (WF34_DEFAULT_LR_GATE_P1_V2 if gav == "v2" else WF34_DEFAULT_LR_GATE_P1_V1)
        if lr_gate_p1 is None
        else lr_gate_p1
    )
    eff_lr_gate_p1 = _validate_nonneg_finite(raw_lr_g, "lr_gate_p1")
    if eff_lr_gate_p1 <= 0.0:
        raise ValueError(f"--lr-gate-p1 wajib > 0, diterima: {lr_gate_p1!r}")
    raw_wd_g = (
        (WF34_DEFAULT_WD_GATE_V2 if gav == "v2" else WF34_DEFAULT_WD_GATE_V1)
        if wd_gate is None
        else wd_gate
    )
    eff_wd_gate = _validate_nonneg_finite(raw_wd_g, "wd_gate")
    raw_drop = (
        (WF34_DEFAULT_GATE_DROPOUT_V2 if gav == "v2" else WF34_DEFAULT_GATE_DROPOUT_V1)
        if gate_dropout is None
        else gate_dropout
    )
    eff_gate_dropout = _validate_nonneg_finite(raw_drop, "gate_dropout")
    if eff_gate_dropout >= 1.0:
        raise ValueError(f"--gate-dropout wajib dalam [0.0, 1.0), diterima: {gate_dropout!r}")
    wdlm = _validate_nonneg_finite(w_delta_line_mult, "w_delta_line_mult")
    p1_auc = _validate_nonneg_finite(phase1_min_auc, "phase1_min_auc")
    if p1_auc > 1.0:
        raise ValueError(f"--phase1-min-auc wajib dalam [0.0, 1.0], diterima: {phase1_min_auc!r}")
    p1_dmg = _validate_nonneg_finite(phase1_min_g_dmg, "phase1_min_g_dmg")
    if p1_dmg > 1.0:
        raise ValueError(f"--phase1-min-g-dmg wajib dalam [0.0, 1.0], diterima: {phase1_min_g_dmg!r}")
    p1_cln = _validate_nonneg_finite(phase1_max_g_cln_line, "phase1_max_g_cln_line")
    if p1_cln > 1.0:
        raise ValueError(f"--phase1-max-g-cln-line wajib dalam [0.0, 1.0], diterima: {phase1_max_g_cln_line!r}")
    p2_drift = _validate_nonneg_finite(phase2_max_clean_line_drift_px, "phase2_max_clean_line_drift_px")
    if p2_drift <= 0.0:
        raise ValueError(f"--phase2-max-clean-line-drift-px wajib > 0, diterima: {phase2_max_clean_line_drift_px!r}")

    any_gate_w_override = (w_gate_dmg is not None) or (w_gate_clean is not None) or (w_gate_clean_line is not None)
    eff_w_gate_dmg: Optional[float] = None
    eff_w_gate_clean: Optional[float] = None
    eff_w_gate_clean_line: Optional[float] = None
    if glm == "region_balanced" or any_gate_w_override:
        if glm == "region_balanced":
            def_dmg, def_cln, def_ln = (
                WF34_REGION_BALANCED_W_DMG,
                WF34_REGION_BALANCED_W_CLEAN,
                WF34_REGION_BALANCED_W_CLEAN_LINE,
            )
        else:
            def_dmg, def_cln, def_ln = _get_default_w_gate_pixel_weighted()
        eff_w_gate_dmg = _validate_nonneg_finite(def_dmg if w_gate_dmg is None else w_gate_dmg, "w_gate_dmg")
        eff_w_gate_clean = _validate_nonneg_finite(def_cln if w_gate_clean is None else w_gate_clean, "w_gate_clean")
        eff_w_gate_clean_line = _validate_nonneg_finite(
            def_ln if w_gate_clean_line is None else w_gate_clean_line, "w_gate_clean_line"
        )
        if (eff_w_gate_dmg + eff_w_gate_clean + eff_w_gate_clean_line) <= 0.0:
            raise ValueError(
                "Jumlah bobot region gate (--w-gate-dmg + --w-gate-clean + --w-gate-clean-line) wajib > 0.0."
            )

    clv = str(clean_label_version or WF35_DEFAULT_CLEAN_LABEL_VERSION).strip().lower()
    if clv not in WF35_VALID_CLEAN_LABEL_VERSIONS:
        raise ValueError(
            f"--clean-label-version wajib salah satu dari {WF35_VALID_CLEAN_LABEL_VERSIONS}, diterima: {clean_label_version!r}"
        )
    v3_td = _validate_nonneg_finite(clean_v3_tau_dmg, "clean_v3_tau_dmg")
    v3_tc = _validate_nonneg_finite(clean_v3_tau_clean, "clean_v3_tau_clean")
    v3_lc = _validate_nonneg_finite(clean_v3_l1_clean_max, "clean_v3_l1_clean_max")
    v3_ld = _validate_nonneg_finite(clean_v3_l1_dmg_min, "clean_v3_l1_dmg_min")
    if v3_td > 1.0 or v3_tc > 1.0 or v3_lc > 1.0 or v3_ld > 1.0:
        raise ValueError("Parameter threshold clean_v3 wajib dalam [0.0, 1.0].")
    if v3_tc < v3_td:
        raise ValueError(
            f"--clean-v3-tau-clean ({v3_tc}) wajib >= --clean-v3-tau-dmg ({v3_td}) (fail-closed)."
        )
    if v3_lc > v3_ld:
        raise ValueError(
            f"--clean-v3-l1-clean-max ({v3_lc}) wajib <= --clean-v3-l1-dmg-min ({v3_ld}) (fail-closed)."
        )
    hslice = str(h2_holdout_slice or WF35_DEFAULT_H2_HOLDOUT_SLICE).strip().lower()
    if hslice not in WF35_VALID_H2_HOLDOUT_SLICES:
        raise ValueError(
            f"--h2-holdout-slice wajib salah satu dari {WF35_VALID_H2_HOLDOUT_SLICES}, diterima: {h2_holdout_slice!r}"
        )

    wf35_active = bool(clv != WF35_DEFAULT_CLEAN_LABEL_VERSION or hslice != WF35_DEFAULT_H2_HOLDOUT_SLICE)
    if wf35_active and (not bool(enable_gated_residual_flow)):
        raise ValueError(
            "Flag WF #35 (--clean-label-version v3 atau --h2-holdout-slice fresh) membutuhkan --enable-gated-residual-flow."
        )
    egtm = bool(enable_gated_twin_mask)
    wmcr = _validate_nonneg_finite(w_mask_clean_reg, "w_mask_clean_reg")
    wmtv = _validate_nonneg_finite(w_mask_tv, "w_mask_tv")
    p2_nl_drift: Optional[float] = None
    if phase2_max_clean_nl_drift_px is not None:
        p2_nl_drift = _validate_nonneg_finite(phase2_max_clean_nl_drift_px, "phase2_max_clean_nl_drift_px")
        if p2_nl_drift <= 0.0:
            raise ValueError(
                f"--phase2-max-clean-nl-drift-px wajib > 0, diterima: {phase2_max_clean_nl_drift_px!r}"
            )
    p2_dl1_cln: Optional[float] = None
    if phase2_max_delta_l1_clean is not None:
        p2_dl1_cln = _validate_nonneg_finite(phase2_max_delta_l1_clean, "phase2_max_delta_l1_clean")
        if p2_dl1_cln <= 0.0:
            raise ValueError(
                f"--phase2-max-delta-l1-clean wajib > 0, diterima: {phase2_max_delta_l1_clean!r}"
            )
    if (wmcr > 0.0 or wmtv > 0.0) and (not egtm):
        raise ValueError(
            "--w-mask-clean-reg > 0 atau --w-mask-tv > 0 membutuhkan --enable-gated-twin-mask (fail-closed WF #36)."
        )
    wf36_active = bool(
        egtm
        or wmcr > 0.0
        or wmtv > 0.0
        or (p2_nl_drift is not None)
        or (p2_dl1_cln is not None)
    )
    if wf36_active and (not bool(enable_gated_residual_flow)):
        raise ValueError("Flag WF #36 membutuhkan --enable-gated-residual-flow.")
    wf34_active = bool(
        gav != WF34_DEFAULT_GATE_ARCH_VERSION
        or bool(use_dark_ridge_lines)
        or glm != WF34_DEFAULT_GATE_LOSS_MODE
        or bool(freeze_gate_phase2)
        or bool(teacher_use_twin_flow)
        or (lr_gate_p1 is not None)
        or (wd_gate is not None)
        or (gate_dropout is not None)
        or any_gate_w_override
        or wf35_active
        or wf36_active
    )
    return {
        "enable_gated_residual_flow": bool(enable_gated_residual_flow),
        "gate_base_ch": int(gate_base_ch),
        "twin_grad_ckpt": bool(twin_grad_ckpt),
        "gate_warmup_steps": int(gate_warmup_steps),
        "mixed_crop_ratio": float(mcr),
        "train_series_filter": str(train_series_filter or "").strip(),
        "clean_v2_sigma": float(sig_v2),
        "clean_v2_tau": float(tau_v2),
        "w_gate": float(wg),
        "w_delta_clean_reg": float(wdcr),
        "deterministic_base_label": bool(deterministic_base_label),
        "gate_arch_version": gav,
        "use_dark_ridge_lines": bool(use_dark_ridge_lines),
        "gate_loss_mode": glm,
        "w_gate_dmg": eff_w_gate_dmg,
        "w_gate_clean": eff_w_gate_clean,
        "w_gate_clean_line": eff_w_gate_clean_line,
        "w_gate_hinge": float(wgh),
        "gate_hinge_tau": float(ght),
        "lr_gate_p1": float(eff_lr_gate_p1),
        "wd_gate": float(eff_wd_gate),
        "freeze_gate_phase2": bool(freeze_gate_phase2),
        "teacher_use_twin_flow": bool(teacher_use_twin_flow),
        "gate_dropout": float(eff_gate_dropout),
        "w_delta_line_mult": float(wdlm),
        "phase1_min_auc": float(p1_auc),
        "phase1_min_g_dmg": float(p1_dmg),
        "phase1_max_g_cln_line": float(p1_cln),
        "phase2_max_clean_line_drift_px": float(p2_drift),
        "clean_label_version": clv,
        "clean_v3_tau_dmg": float(v3_td),
        "clean_v3_tau_clean": float(v3_tc),
        "clean_v3_l1_clean_max": float(v3_lc),
        "clean_v3_l1_dmg_min": float(v3_ld),
        "h2_holdout_slice": hslice,
        "enable_gated_twin_mask": bool(egtm),
        "w_mask_clean_reg": float(wmcr),
        "w_mask_tv": float(wmtv),
        "phase2_max_clean_nl_drift_px": p2_nl_drift,
        "phase2_max_delta_l1_clean": p2_dl1_cln,
        "wf34_active": bool(wf34_active),
        "wf35_active": bool(wf35_active),
        "wf36_active": bool(wf36_active),
    }


def _is_wf36_active(h2_cfg: Optional[Mapping[str, Any]]) -> bool:
    if not isinstance(h2_cfg, Mapping) or (not bool(h2_cfg.get("enable_gated_residual_flow", False))):
        return False
    if "wf36_active" in h2_cfg:
        return bool(h2_cfg["wf36_active"])
    return bool(
        bool(h2_cfg.get("enable_gated_twin_mask", False))
        or float(h2_cfg.get("w_mask_clean_reg", WF36_DEFAULT_W_MASK_CLEAN_REG)) > 0.0
        or float(h2_cfg.get("w_mask_tv", WF36_DEFAULT_W_MASK_TV)) > 0.0
        or (h2_cfg.get("phase2_max_clean_nl_drift_px") is not None)
        or (h2_cfg.get("phase2_max_delta_l1_clean") is not None)
    )


def _is_wf35_active(h2_cfg: Optional[Mapping[str, Any]]) -> bool:
    if not isinstance(h2_cfg, Mapping) or (not bool(h2_cfg.get("enable_gated_residual_flow", False))):
        return False
    if "wf35_active" in h2_cfg:
        return bool(h2_cfg["wf35_active"])
    return bool(
        str(h2_cfg.get("clean_label_version", WF35_DEFAULT_CLEAN_LABEL_VERSION)).strip().lower() != "v2"
        or str(h2_cfg.get("h2_holdout_slice", WF35_DEFAULT_H2_HOLDOUT_SLICE)).strip().lower() != "default"
    )


def _is_wf34_active(h2_cfg: Optional[Mapping[str, Any]]) -> bool:
    if not isinstance(h2_cfg, Mapping) or (not bool(h2_cfg.get("enable_gated_residual_flow", False))):
        return False
    if "wf34_active" in h2_cfg:
        return bool(h2_cfg["wf34_active"])
    if _is_wf35_active(h2_cfg):
        return True
    # #806 complete fallback when h2_cfg is constructed outside validate_h2_config
    lr_g = h2_cfg.get("lr_gate_p1")
    wd_g = h2_cfg.get("wd_gate")
    gd_g = h2_cfg.get("gate_dropout")
    return bool(
        str(h2_cfg.get("gate_arch_version", WF34_DEFAULT_GATE_ARCH_VERSION)).strip().lower() != "v1"
        or bool(h2_cfg.get("use_dark_ridge_lines", False))
        or str(h2_cfg.get("gate_loss_mode", WF34_DEFAULT_GATE_LOSS_MODE)).strip().lower() != "pixel_weighted"
        or bool(h2_cfg.get("freeze_gate_phase2", False))
        or bool(h2_cfg.get("teacher_use_twin_flow", False))
        or (lr_g is not None and abs(float(lr_g) - WF34_DEFAULT_LR_GATE_P1_V1) > 1e-12)
        or (wd_g is not None and abs(float(wd_g) - WF34_DEFAULT_WD_GATE_V1) > 1e-12)
        or (gd_g is not None and abs(float(gd_g) - WF34_DEFAULT_GATE_DROPOUT_V1) > 1e-12)
        or (h2_cfg.get("w_gate_dmg") is not None)
        or (h2_cfg.get("w_gate_clean") is not None)
        or (h2_cfg.get("w_gate_clean_line") is not None)
    )


def filter_rows_by_series(
    rows: Sequence[Mapping[str, Any]],
    train_series_filter: str,
) -> List[Dict[str, Any]]:
    """Filter train rows by comma-separated series names (reads Series_Group_ID or series; fail-closed on forbidden/empty)."""
    raw = str(train_series_filter or "").strip()
    if not raw:
        return [dict(r) for r in rows]
    wanted = {tok.strip().upper() for tok in raw.split(",") if tok.strip()}
    if not wanted:
        return [dict(r) for r in rows]
    forbidden_tokens = ("DEV_UNSEEN", "HOLD24", "VAL", "TEST")
    for w in wanted:
        if any(bad in w for bad in forbidden_tokens):
            raise ValueError(
                f"--train-series-filter={train_series_filter!r} mengandung seri/split terlarang ({w!r}; fail-closed)."
            )
    out: List[Dict[str, Any]] = []
    for r in rows:
        ser = str(r.get("Series_Group_ID") or r.get("series") or "").strip().upper()
        if not ser:
            cid = str(r.get("clip_id", r.get("triplet_id", ""))).strip().upper()
            for w in wanted:
                if cid.startswith(w):
                    ser = w
                    break
        if any(bad in ser for bad in forbidden_tokens):
            continue
        if ser in wanted:
            out.append(dict(r))
    if not out:
        raise ValueError(
            f"--train-series-filter={train_series_filter!r} menghasilkan 0 baris dari {len(rows)} train_rows."
        )
    return out


def split_rows_clip_disjoint_holdout(
    rows: Sequence[Mapping[str, Any]],
    *,
    holdout_frac: float = 0.20,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministic clip-disjoint train/holdout split (e.g. 80/20 inside DS for H2 auto-stop)."""
    by_clip: Dict[str, List[Dict[str, Any]]] = {}
    for idx, r in enumerate(rows):
        cid = str(r.get("clip_id") or r.get("triplet_id") or f"row_{idx}").strip()
        by_clip.setdefault(cid, []).append(dict(r))
    clip_ids = sorted(by_clip.keys())
    if len(clip_ids) < 2 or holdout_frac <= 0.0:
        return [dict(r) for r in rows], []
    rng = np.random.default_rng((int(seed) + 3301) & 0xFFFFFFFF)
    perm_clips = [clip_ids[int(i)] for i in rng.permutation(len(clip_ids))]
    n_hold = max(1, min(len(clip_ids) - 1, int(round(len(clip_ids) * float(holdout_frac)))))
    hold_set = set(perm_clips[:n_hold])
    tr_out: List[Dict[str, Any]] = []
    ho_out: List[Dict[str, Any]] = []
    for r in rows:
        cid = str(r.get("clip_id") or r.get("triplet_id") or "").strip()
        if cid in hold_set:
            ho_out.append(dict(r))
        else:
            tr_out.append(dict(r))
    return tr_out, ho_out


def _select_clip_stratified_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    max_n: int = 32,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Deterministically select up to max_n rows round-robin across clips (clip-stratified, never raw [:32])."""
    if not rows or max_n <= 0:
        return []
    by_clip: Dict[str, List[Dict[str, Any]]] = {}
    for idx, r in enumerate(rows):
        cid = str(r.get("clip_id") or r.get("triplet_id") or f"row_{idx}").strip()
        by_clip.setdefault(cid, []).append(dict(r))
    clip_ids = sorted(by_clip.keys())
    rng = np.random.default_rng((int(seed) + 3313) & 0xFFFFFFFF)
    perm_clips = [clip_ids[int(i)] for i in rng.permutation(len(clip_ids))]
    out: List[Dict[str, Any]] = []
    round_idx = 0
    while len(out) < int(max_n):
        added_any = False
        for cid in perm_clips:
            bucket = by_clip[cid]
            if round_idx < len(bucket):
                out.append(bucket[round_idx])
                added_any = True
                if len(out) >= int(max_n):
                    break
        if not added_any:
            break
        round_idx += 1
    return out


def _is_wf32_nondefault_config(
    *,
    w_clean_flow_anchor: float = DEFAULT_W_CLEAN_FLOW_ANCHOR,
    unfrozen_blocks: Optional[Sequence[str] | str] = None,
    lr_backbone: float = LOCKED_LR_BACKBONE,
    block1_grad_ckpt: bool = False,
    enable_gated_residual_flow: bool = False,
) -> bool:
    """Return True iff any WF #32/#33 non-default knob is active."""
    eff_unfrozen = parse_unfrozen_blocks(unfrozen_blocks)
    eff_lr = validate_lr_backbone(lr_backbone)
    eff_cfa = _validate_nonneg_finite(w_clean_flow_anchor, "w_clean_flow_anchor")
    return bool(
        bool(enable_gated_residual_flow)
        or eff_cfa > 0.0
        or tuple(eff_unfrozen) != DEFAULT_UNFROZEN_BLOCKS
        or bool(block1_grad_ckpt)
        or abs(eff_lr - float(LOCKED_LR_BACKBONE)) > 1e-12
    )


def _guard_wf32_sterile_g2_cli(
    *,
    mode: str,
    wf32_nondefault: bool,
    max_steps_override: Optional[int],
    dry_run_mock: bool,
    from_cli: bool = False,
) -> None:
    """Fail-closed guard (#769): block auto-dev_unseen evaluation in g2_screen/train_full for WF #32 or partial runs."""
    if str(mode) not in ("g2_screen", "train_full"):
        return
    if wf32_nondefault:
        raise ValueError(
            f"Mode {mode!r} ditolak (fail-closed) untuk konfigurasi WF #32 non-default karena otomatis "
            "mengevaluasi dev_unseen. Jalankan training steril tanpa eval dev, lalu evaluasi dev hanya "
            "melalui --mode eval_dev --eval-ckpt <ema.pt> --pregate-proof-json <proof.json>."
        )
    if max_steps_override is not None and (from_cli or (not bool(dry_run_mock))):
        raise ValueError(
            f"Mode {mode!r} dengan --max-steps-override={max_steps_override} ditolak (fail-closed) "
            "untuk mencegah evaluasi dev_unseen parsial."
        )


def validate_sterile_out_dir(out_dir: Path | str, *, mode: str) -> Path:
    """Reject 'ctrl_seen' / 'dev' tokens in --out-dir tail path for all modes != 'eval_dev' (#772)."""
    if out_dir is None or (isinstance(out_dir, str) and not out_dir.strip()):
        raise ValueError(f"--out-dir tidak valid: {out_dir!r}")
    od = Path(out_dir)
    if str(mode) == "eval_dev":
        return od
    token_re = re.compile(r"(^|[^a-z0-9])(ctrl[_-]?seen|dev([0-9]+|unseen)?|eval[_-]?dev)([^a-z0-9]|$)")
    tail_segments: List[str] = []
    if od.is_absolute():
        if od.name:
            tail_segments.append(od.name)
        if od.parent != od and od.parent.name:
            tail_segments.append(od.parent.name)
    else:
        tail_segments.extend(str(p) for p in od.parts if str(p))
    for seg in tail_segments:
        low = str(seg).lower()
        if (
            "ctrl_seen" in low
            or "ctrl-seen" in low
            or "devunseen" in low
            or "evaldev" in low
            or token_re.search(low) is not None
        ):
            raise ValueError(
                f"--out-dir mengandung token terlarang ('ctrl_seen'/'dev') pada mode steril {mode!r}: {out_dir!r}"
            )
    return od


def resolve_effective_loss_config(
    arm: str,
    *,
    teacher_exclude_clean: bool = False,
    w_teacher_flow: Optional[float] = None,
    teacher_grad_tau: float = 0.0,
    w_clean_anchor: float = DEFAULT_W_CLEAN_ANCHOR,
    w_clean_flow_anchor: float = DEFAULT_W_CLEAN_FLOW_ANCHOR,
) -> Dict[str, Any]:
    """Resolve arm config with Rev 7 / WF #32 CLI loss overrides (defaults identical to Rev 6/WF #31; fail-closed validation)."""
    cfg = dict(resolve_arm_config(arm))
    w_ca = _validate_nonneg_finite(w_clean_anchor, "w_clean_anchor")
    w_cfa = _validate_nonneg_finite(w_clean_flow_anchor, "w_clean_flow_anchor")
    tau = _validate_nonneg_finite(teacher_grad_tau, "teacher_grad_tau")
    excl = bool(teacher_exclude_clean)
    if w_teacher_flow is None:
        w_tf = float(cfg["w_teacher_flow"])
    else:
        w_tf = _validate_nonneg_finite(w_teacher_flow, "w_teacher_flow")
        if str(arm) == "A" and w_tf != 0.0:
            raise ValueError(
                f"--w-teacher-flow wajib 0.0 pada Arm A (fail-closed), diterima: {w_teacher_flow!r}"
            )
    cfg["w_teacher_flow"] = float(w_tf)
    cfg["w_clean_anchor"] = float(w_ca)
    cfg["w_clean_flow_anchor"] = float(w_cfa)
    cfg["teacher_exclude_clean"] = excl
    cfg["teacher_grad_tau"] = float(tau)
    return cfg


def _extract_loss_config_dict(arm_cfg: Mapping[str, Any]) -> Dict[str, Any]:
    out = {
        "teacher_exclude_clean": bool(arm_cfg.get("teacher_exclude_clean", False)),
        "w_teacher_flow": float(arm_cfg.get("w_teacher_flow", DEFAULT_W_TEACHER_FLOW)),
        "teacher_grad_tau": float(arm_cfg.get("teacher_grad_tau", 0.0)),
        "w_clean_anchor": float(arm_cfg.get("w_clean_anchor", DEFAULT_W_CLEAN_ANCHOR)),
    }
    w_cfa = float(arm_cfg.get("w_clean_flow_anchor", DEFAULT_W_CLEAN_FLOW_ANCHOR))
    if w_cfa != float(DEFAULT_W_CLEAN_FLOW_ANCHOR):
        out["w_clean_flow_anchor"] = w_cfa
    return out


def _ema_alpha_value(ema_sd: Mapping[str, Any], model: Any) -> float:
    """Compute EMA alpha = ema_sd['alpha_raw'] * 10.0 (#722)."""
    if "alpha_raw" in ema_sd:
        return float(ema_sd["alpha_raw"].detach().cpu().item()) * 10.0
    return float(model.alpha.detach().cpu().item())


LOSS_COMPONENT_KEYS: Tuple[str, ...] = (
    "loss_charb",
    "loss_lap",
    "loss_sobel",
    "loss_dists",
    "loss_clean_anchor",
    "loss_clean_flow_anchor",
    "loss_teacher_flow",
    "loss_vis_bce",
)
TEACHER_RATIO_KEYS: Tuple[str, ...] = (
    "teacher_kept_ratio_ba",
    "teacher_kept_ratio_bc",
)


def _summarize_loss_component_history(
    history: Sequence[Mapping[str, float]],
    *,
    window: int = 100,
) -> Dict[str, Any]:
    """Summarize start/end means of per-step loss components and teacher kept ratios for result JSON."""
    n = len(history)
    if n == 0:
        return {
            "n_steps": 0,
            "window": 0,
            "first_step": {},
            "last_step": {},
            "start_window_mean": {},
            "end_window_mean": {},
        }
    w = min(max(1, int(window)), n)
    keys = sorted({k for row in history for k in row.keys()})

    def _mean_slice(rows: Sequence[Mapping[str, float]]) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for k in keys:
            vals = [float(r[k]) for r in rows if k in r and math.isfinite(float(r[k]))]
            out[k] = float(np.mean(vals, dtype=np.float64)) if vals else float("nan")
        return out

    return {
        "n_steps": int(n),
        "window": int(w),
        "first_step": {k: float(v) for k, v in history[0].items()},
        "last_step": {k: float(v) for k, v in history[-1].items()},
        "start_window_mean": _mean_slice(history[:w]),
        "end_window_mean": _mean_slice(history[-w:]),
    }


def _compute_component_grad_norms(
    losses: Mapping[str, Any],
    arm_cfg: Mapping[str, Any],
    trainable_params: Sequence[Any],
) -> Dict[str, float]:
    """Compute weighted L2 gradient norm per loss component at step 0 (diagnostic, non-mutating)."""
    import torch

    plist = [p for p in trainable_params if p.requires_grad]
    weights = {
        "loss_charb": float(DEFAULT_W_CHARB),
        "loss_lap": float(DEFAULT_W_LAP),
        "loss_sobel": float(DEFAULT_W_SOBEL),
        "loss_dists": float(arm_cfg.get("w_dists", DEFAULT_W_DISTS)),
        "loss_clean_anchor": float(arm_cfg.get("w_clean_anchor", DEFAULT_W_CLEAN_ANCHOR)),
        "loss_clean_flow_anchor": float(arm_cfg.get("w_clean_flow_anchor", DEFAULT_W_CLEAN_FLOW_ANCHOR)),
        "loss_teacher_flow": float(arm_cfg.get("w_teacher_flow", 0.0)),
        "loss_vis_bce": float(arm_cfg.get("w_vis_bce", 0.0)),
        "total_loss": 1.0,
    }
    out: Dict[str, float] = {}
    for k, w in weights.items():
        t = losses.get(k)
        if (not plist) or w <= 0.0 or (t is None) or (not getattr(t, "requires_grad", False)):
            out[k] = 0.0
            continue
        grads = torch.autograd.grad(t * w, plist, retain_graph=True, allow_unused=True)
        sq = 0.0
        for g in grads:
            if g is not None:
                gf = g.detach().float().reshape(-1)
                sq += float(torch.dot(gf, gf).item())
        out[k] = float(math.sqrt(max(0.0, sq)))
    return out


def _build_portable_signature(
    *,
    mode: str,
    arm: str,
    crop_size: int,
    effective_batch: int,
    total_steps: int,
    seed: int,
    arm_cfg: Mapping[str, Any],
    train_rows_digest: str,
    code_digest: str,
    teacher_manifest_sha256: str = "",
    context_mode: str = DEFAULT_CONTEXT_MODE,
    context_margin: Optional[int] = None,
    augment: Optional[bool] = None,
    backbone_sha256: str = "",
    fullframe_manifest_sha256: str = "",
    fullframe_png_digest: str = "",
    fullframe_base_cache_schema: str = "",
    lr_backbone: float = LOCKED_LR_BACKBONE,
    unfrozen_blocks: Optional[Sequence[str]] = None,
    block1_grad_ckpt: bool = False,
    h2_cfg: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Portable resume signature: binds recipe/data/teacher/augment/fullframe-manifest/PNG/backbone/code/WF32/WF33 fields, NOT host paths, GPU name, or microbatch."""
    cm, cmarg = validate_context_config(context_mode, context_margin)
    eff_aug = resolve_mode_augment_policy(mode, cm) if augment is None else bool(augment)
    eff_lr_bb = validate_lr_backbone(lr_backbone)
    eff_unfrozen = parse_unfrozen_blocks(unfrozen_blocks)
    eff_ff_schema = (
        str(fullframe_base_cache_schema)
        if fullframe_base_cache_schema
        else (FULLFRAME_BASE_CACHE_SCHEMA_VERSION if cm == "fullframe" else "")
    )
    sig_out: Dict[str, Any] = {
        "schema_version": TRAIN_STATE_SCHEMA_VERSION,
        "wf30_plan_digest_prefix": WF30_PLAN_DIGEST_PREFIX,
        "mode": str(mode),
        "arm": str(arm),
        "crop_size": int(crop_size),
        "context_mode": cm,
        "context_margin": int(cmarg),
        "augment": bool(eff_aug),
        "effective_batch": int(effective_batch),
        "total_steps": int(total_steps),
        "seed": int(seed),
        "lr_backbone": float(eff_lr_bb),
        "lr_new_modules": float(LOCKED_LR_NEW_MODULES),
        "coarse_lr_scale": float(LOCKED_COARSE_LR_SCALE),
        "weight_decay": float(LOCKED_WEIGHT_DECAY),
        "unfrozen_blocks": list(eff_unfrozen),
        "block1_grad_ckpt": bool(block1_grad_ckpt),
        "w_dists": float(arm_cfg["w_dists"]),
        "w_clean_anchor": float(arm_cfg.get("w_clean_anchor", DEFAULT_W_CLEAN_ANCHOR)),
        "w_clean_flow_anchor": float(arm_cfg.get("w_clean_flow_anchor", DEFAULT_W_CLEAN_FLOW_ANCHOR)),
        "w_teacher_flow": float(arm_cfg["w_teacher_flow"]),
        "teacher_exclude_clean": bool(arm_cfg.get("teacher_exclude_clean", False)),
        "teacher_grad_tau": float(arm_cfg.get("teacher_grad_tau", 0.0)),
        "w_vis_bce": float(arm_cfg["w_vis_bce"]),
        "train_vis_modules": bool(arm_cfg["train_vis_modules"]),
        "backbone_sha256": str(backbone_sha256),
        "train_rows_digest": str(train_rows_digest),
        "teacher_manifest_sha256": str(teacher_manifest_sha256),
        "fullframe_manifest_sha256": str(fullframe_manifest_sha256),
        "fullframe_png_digest": str(fullframe_png_digest),
        "fullframe_base_cache_schema": eff_ff_schema,
        "code_digest": str(code_digest),
    }
    if isinstance(h2_cfg, Mapping) and bool(h2_cfg.get("enable_gated_residual_flow", False)):
        sig_out.update(
            {
                "enable_gated_residual_flow": True,
                "gate_base_ch": int(h2_cfg.get("gate_base_ch", WF33_DEFAULT_GATE_BASE_CH)),
                "twin_grad_ckpt": bool(h2_cfg.get("twin_grad_ckpt", False)),
                "gate_warmup_steps": int(h2_cfg.get("gate_warmup_steps", WF33_DEFAULT_GATE_WARMUP_STEPS)),
                "mixed_crop_ratio": float(h2_cfg.get("mixed_crop_ratio", WF33_DEFAULT_MIXED_CROP_RATIO)),
                "train_series_filter": str(h2_cfg.get("train_series_filter", "")),
                "clean_v2_sigma": float(h2_cfg.get("clean_v2_sigma", WF33_DEFAULT_CLEAN_V2_SIGMA)),
                "clean_v2_tau": float(h2_cfg.get("clean_v2_tau", WF33_DEFAULT_CLEAN_V2_TAU)),
                "w_gate": float(h2_cfg.get("w_gate", WF33_DEFAULT_W_GATE)),
                "w_delta_clean_reg": float(h2_cfg.get("w_delta_clean_reg", WF33_DEFAULT_W_DELTA_CLEAN_REG)),
                "deterministic_base_label": bool(h2_cfg.get("deterministic_base_label", False)),
            }
        )
        if _is_wf34_active(h2_cfg):
            sig_out.update(
                {
                    "gate_arch_version": str(h2_cfg.get("gate_arch_version", WF34_DEFAULT_GATE_ARCH_VERSION)),
                    "use_dark_ridge_lines": bool(h2_cfg.get("use_dark_ridge_lines", False)),
                    "gate_loss_mode": str(h2_cfg.get("gate_loss_mode", WF34_DEFAULT_GATE_LOSS_MODE)),
                    "w_gate_dmg": h2_cfg.get("w_gate_dmg"),
                    "w_gate_clean": h2_cfg.get("w_gate_clean"),
                    "w_gate_clean_line": h2_cfg.get("w_gate_clean_line"),
                    "w_gate_hinge": float(h2_cfg.get("w_gate_hinge", WF34_DEFAULT_W_GATE_HINGE)),
                    "gate_hinge_tau": float(h2_cfg.get("gate_hinge_tau", WF34_DEFAULT_GATE_HINGE_TAU)),
                    "lr_gate_p1": float(h2_cfg.get("lr_gate_p1", WF34_DEFAULT_LR_GATE_P1_V1)),
                    "wd_gate": float(h2_cfg.get("wd_gate", WF34_DEFAULT_WD_GATE_V1)),
                    "freeze_gate_phase2": bool(h2_cfg.get("freeze_gate_phase2", False)),
                    "teacher_use_twin_flow": bool(h2_cfg.get("teacher_use_twin_flow", False)),
                    "gate_dropout": float(h2_cfg.get("gate_dropout", WF34_DEFAULT_GATE_DROPOUT_V1)),
                    "w_delta_line_mult": float(h2_cfg.get("w_delta_line_mult", WF34_DEFAULT_W_DELTA_LINE_MULT)),
                    "phase1_min_auc": float(h2_cfg.get("phase1_min_auc", WF34_DEFAULT_PHASE1_MIN_AUC)),
                    "phase1_min_g_dmg": float(h2_cfg.get("phase1_min_g_dmg", WF34_DEFAULT_PHASE1_MIN_G_DMG)),
                    "phase1_max_g_cln_line": float(h2_cfg.get("phase1_max_g_cln_line", WF34_DEFAULT_PHASE1_MAX_G_CLN_LINE)),
                    "phase2_max_clean_line_drift_px": float(
                        h2_cfg.get("phase2_max_clean_line_drift_px", WF34_DEFAULT_PHASE2_MAX_CLEAN_LINE_DRIFT_PX)
                    ),
                }
            )
        if _is_wf35_active(h2_cfg):
            sig_out.update(
                {
                    "clean_label_version": str(h2_cfg.get("clean_label_version", WF35_DEFAULT_CLEAN_LABEL_VERSION)),
                    "clean_v3_tau_dmg": float(h2_cfg.get("clean_v3_tau_dmg", WF35_DEFAULT_CLEAN_V3_TAU_DMG)),
                    "clean_v3_tau_clean": float(h2_cfg.get("clean_v3_tau_clean", WF35_DEFAULT_CLEAN_V3_TAU_CLEAN)),
                    "clean_v3_l1_clean_max": float(
                        h2_cfg.get("clean_v3_l1_clean_max", WF35_DEFAULT_CLEAN_V3_L1_CLEAN_MAX)
                    ),
                    "clean_v3_l1_dmg_min": float(h2_cfg.get("clean_v3_l1_dmg_min", WF35_DEFAULT_CLEAN_V3_L1_DMG_MIN)),
                    "h2_holdout_slice": str(h2_cfg.get("h2_holdout_slice", WF35_DEFAULT_H2_HOLDOUT_SLICE)),
                }
            )
        if _is_wf36_active(h2_cfg):
            sig_out.update(
                {
                    "enable_gated_twin_mask": bool(h2_cfg.get("enable_gated_twin_mask", False)),
                    "w_mask_clean_reg": float(h2_cfg.get("w_mask_clean_reg", WF36_DEFAULT_W_MASK_CLEAN_REG)),
                    "w_mask_tv": float(h2_cfg.get("w_mask_tv", WF36_DEFAULT_W_MASK_TV)),
                    "phase2_max_clean_nl_drift_px": h2_cfg.get("phase2_max_clean_nl_drift_px"),
                    "phase2_max_delta_l1_clean": h2_cfg.get("phase2_max_delta_l1_clean"),
                }
            )
    return sig_out


def _resolve_and_verify_backbone_ckpt(
    *,
    data_root: Path,
    backbone_ckpt: Optional[Path],
    dry_run_mock: bool,
    expected_flownet_sha256: Optional[str] = None,
) -> Optional[Path]:
    """Fail-closed pretrained flownet.pkl resolution & pinned SHA-256 verification on non-mock runs."""
    if dry_run_mock:
        if backbone_ckpt is not None and backbone_ckpt.is_file():
            return backbone_ckpt
        return None
    cand = backbone_ckpt if backbone_ckpt is not None else (data_root / FLOWNET_CKPT_REL)
    if not cand.is_file():
        raise FileNotFoundError(
            f"Checkpoint pretrained flownet.pkl wajib tersedia pada mode non-mock (0 fallback bobot acak): {cand}"
        )
    eff_sha = expected_flownet_sha256 if expected_flownet_sha256 is not None else PINNED_FLOWNET_SHA256
    got_sha = _sha256_file(cand)
    if got_sha != str(eff_sha):
        raise ValueError(f"SHA-256 flownet.pkl mismatch: {got_sha} != {eff_sha!r}")
    return cand


def compute_ema_decay(step: int, max_decay: float = LOCKED_EMA_DECAY) -> float:
    """EMA warmup decay: min(0.999, (1 + step) / (10 + step)) to prevent step-0 anchor drag."""
    s = max(0, int(step))
    return float(min(float(max_decay), float(1 + s) / float(10 + s)))


# --------------------------------------------------------------------------- Lazy-Torch Dataset, Optimizer & Checkpoint Helpers


def _configure_arm_trainability(
    model: Any,
    arm_cfg: Mapping[str, Any],
    *,
    unfrozen_blocks: Optional[Sequence[str]] = None,
) -> Tuple[str, ...]:
    """Freeze/unfreeze backbone blocks (allowlist block1..4) and visibility modules according to arm."""
    blocks = parse_unfrozen_blocks(unfrozen_blocks)
    model.set_trainable_blocks(blocks)
    train_vis = bool(arm_cfg["train_vis_modules"])
    for mod in (model.vis2, model.vis3, model.vis4, model.inj_2to3, model.inj_3to4):
        for p in mod.parameters():
            p.requires_grad = train_vis
    model.alpha_raw.requires_grad = train_vis
    return blocks


def build_locked_optimizer_param_groups(
    model: Any,
    *,
    lr_backbone: float = LOCKED_LR_BACKBONE,
    coarse_lr_scale: float = LOCKED_COARSE_LR_SCALE,
) -> List[Dict[str, Any]]:
    """Build WF #30/#32 AdamW param groups: block2..4 LR=lr_backbone, block1 LR=lr_backbone*0.25, new modules locked at 3e-4, wd=0 on alpha_raw & biases."""
    eff_lr_bb = validate_lr_backbone(lr_backbone)
    eff_coarse = _validate_nonneg_finite(coarse_lr_scale, "coarse_lr_scale")
    if eff_coarse <= 0.0:
        raise ValueError(f"coarse_lr_scale wajib > 0, diterima: {coarse_lr_scale!r}")
    raw_groups = model.get_optimizer_param_groups(
        base_lr=eff_lr_bb,
        weight_decay=LOCKED_WEIGHT_DECAY,
        new_module_lr_scale=LOCKED_LR_NEW_MODULES / eff_lr_bb,
        coarse_lr_scale=eff_coarse,
    )
    param_to_name = {id(p): n for n, p in model.named_parameters()}
    final_groups: List[Dict[str, Any]] = []
    for g in raw_groups:
        wd = float(g.get("weight_decay", LOCKED_WEIGHT_DECAY))
        lr = float(g["lr"])
        gname = str(g.get("name", "group"))
        if wd == 0.0:
            final_groups.append({"name": gname, "params": list(g["params"]), "lr": lr, "weight_decay": 0.0})
            continue
        decay_p = []
        no_decay_p = []
        for p in g["params"]:
            pname = param_to_name.get(id(p), "")
            if pname.endswith(".bias") or p.ndim <= 1:
                no_decay_p.append(p)
            else:
                decay_p.append(p)
        if decay_p:
            final_groups.append({"name": f"{gname}_decay", "params": decay_p, "lr": lr, "weight_decay": wd})
        if no_decay_p:
            final_groups.append({"name": f"{gname}_no_decay", "params": no_decay_p, "lr": lr, "weight_decay": 0.0})
    return final_groups


def _summarize_optimizer_group_lrs(param_groups: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Summarize effective initial LR, weight_decay, and parameter counts per optimizer group."""
    out: Dict[str, Dict[str, Any]] = {}
    for idx, g in enumerate(param_groups):
        name = str(g.get("name", f"group_{idx}"))
        params = list(g.get("params", ()))
        out[name] = {
            "lr": float(g["lr"]),
            "weight_decay": float(g.get("weight_decay", 0.0)),
            "n_tensors": int(len(params)),
            "n_params": int(sum(int(p.numel()) for p in params)),
        }
    return out


def _build_frozen_base_anchor_model(
    *,
    backbone_ckpt: Optional[Path],
    device: str,
    reference_model: Optional[Any] = None,
) -> Any:
    """Create a separate frozen pretrained IFNetAnimeV3 copy (`eval()`, `requires_grad=False`) for online base_flow anchor."""
    from model.IFNet_AnimeV3 import build_ifnet_anime_v3

    base_model = build_ifnet_anime_v3(backbone_ckpt_path=backbone_ckpt, device=device)
    if backbone_ckpt is None and reference_model is not None:
        base_model.load_state_dict(
            {k: v.detach().to(device=device).clone() for k, v in reference_model.state_dict().items()},
            strict=True,
        )
    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad = False
    return base_model


def _compute_online_base_flow(
    base_model: Any,
    x_in: Any,
    *,
    context_mode: str,
    inner_boxes: Optional[Any],
    context_margin: int,
    use_amp: bool,
    orig_hw: Optional[Tuple[int, int]] = None,
) -> Tuple[Any, Any]:
    """Compute detached online base_flow_t0/t1 via frozen base_model under identical AMP/crop/margin/orig_hw context."""
    import torch

    dev_type = x_in.device.type if hasattr(x_in, "device") else "cpu"
    amp_enabled = bool(use_amp and dev_type == "cuda")
    with torch.no_grad():
        with torch.amp.autocast(device_type=dev_type, dtype=torch.float16, enabled=amp_enabled):
            if str(context_mode) == "fullframe":
                _, _, _, base_aux = base_model.forward_fullframe_crop(
                    x_in,
                    inner_boxes=inner_boxes,
                    margin=int(context_margin),
                    timestep=0.5,
                    orig_hw=orig_hw,
                    return_aux=True,
                    block1_grad_ckpt=False,
                )
            else:
                _, _, _, base_aux = base_model(
                    x_in,
                    timestep=0.5,
                    orig_hw=orig_hw,
                    return_aux=True,
                )
    bf = base_aux["flow_list"][-1].detach()
    return bf[:, 0:2].contiguous(), bf[:, 2:4].contiguous()


def _compute_step0_anchor_residual_stats(
    pred_flow: Any,
    base_flow_t0: Any,
    base_flow_t1: Any,
    clean_mask: Any,
) -> Dict[str, float]:
    """Compute FP32 2-direction EPE residual stats (mean, max) on clean_mask pixels at step 0."""
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        pf = pred_flow.detach().float()
        bf0 = base_flow_t0.detach().to(device=pf.device, dtype=torch.float32)
        bf1 = base_flow_t1.detach().to(device=pf.device, dtype=torch.float32)
        cm = clean_mask.detach().to(device=pf.device, dtype=torch.float32)
        if cm.shape[-2:] != pf.shape[-2:]:
            cm = F.interpolate(cm, size=pf.shape[-2:], mode="nearest")
        mask_bool = cm > 0.5
        epe0 = torch.sqrt((pf[:, 0:1] - bf0[:, 0:1]) ** 2 + (pf[:, 1:2] - bf0[:, 1:2]) ** 2)
        epe1 = torch.sqrt((pf[:, 2:3] - bf1[:, 0:1]) ** 2 + (pf[:, 3:4] - bf1[:, 1:2]) ** 2)
        epe = 0.5 * (epe0 + epe1)
        n_clean = int(mask_bool.sum().item())
        if n_clean <= 0:
            return {"n_clean_px": 0, "mean_px": 0.0, "max_px": 0.0}
        vals = epe[mask_bool]
        return {
            "n_clean_px": n_clean,
            "mean_px": float(vals.mean().item()),
            "max_px": float(vals.max().item()),
        }


def _crop_or_resize_sample(sample: Dict[str, np.ndarray], crop_size: int, *, rng: np.random.Generator, random_crop: bool) -> Dict[str, np.ndarray]:
    """Crop full-res RGB (3,H,W) and aligned half-res teacher maps (C,H/2,W/2) consistently."""
    cs = int(crop_size)
    _, h, w = sample["img0"].shape
    if h == cs and w == cs:
        return sample
    if h < cs or w < cs:
        # Resize up/down cleanly for small synthetic mock frames
        out: Dict[str, np.ndarray] = {}
        half_cs = max(2, cs // 2)
        for k, arr in sample.items():
            if k in ("img0", "img1", "gt", "base_s10"):
                hwc = np.transpose(arr, (1, 2, 0))
                rz = cv2.resize(hwc, (cs, cs), interpolation=cv2.INTER_LINEAR)
                out[k] = np.transpose(rz, (2, 0, 1)).astype(np.float32)
            elif k in ("teacher_flow_t0", "teacher_flow_t1"):
                sx = float(half_cs) / float(max(1, arr.shape[2]))
                sy = float(half_cs) / float(max(1, arr.shape[1]))
                u = cv2.resize(arr[0].astype(np.float32), (half_cs, half_cs), interpolation=cv2.INTER_LINEAR) * sx
                v = cv2.resize(arr[1].astype(np.float32), (half_cs, half_cs), interpolation=cv2.INTER_LINEAR) * sy
                out[k] = np.stack([u, v], axis=0).astype(np.float32)
            else:
                chans = [
                    cv2.resize(arr[c].astype(np.float32), (half_cs, half_cs), interpolation=cv2.INTER_NEAREST)
                    for c in range(arr.shape[0])
                ]
                out[k] = np.stack(chans, axis=0).astype(np.float32)
        return out

    # Even origin so half-res teacher maps align cleanly at (y0//2, x0//2)
    max_y = (h - cs) // 2
    max_x = (w - cs) // 2
    if random_crop:
        hy0 = int(rng.integers(0, max_y + 1)) if max_y > 0 else 0
        hx0 = int(rng.integers(0, max_x + 1)) if max_x > 0 else 0
    else:
        hy0 = max_y // 2
        hx0 = max_x // 2
    y0, x0 = hy0 * 2, hx0 * 2
    half_cs = cs // 2

    out = {}
    for k, arr in sample.items():
        if k in ("img0", "img1", "gt", "base_s10"):
            out[k] = np.ascontiguousarray(arr[:, y0 : y0 + cs, x0 : x0 + cs], dtype=np.float32)
        else:
            out[k] = np.ascontiguousarray(arr[:, hy0 : hy0 + half_cs, hx0 : hx0 + half_cs], dtype=np.float32)
    return out


class AnimeV3TorchDataset:
    """Top-level picklable dataset (Windows DataLoader num_workers>0 safe; lazy torch import inside __getitem__)."""

    def __init__(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        patch_root: Path | str,
        teacher_manifest: Optional[Mapping[str, Any]],
        teacher_shards_root: Optional[Path | str],
        crop_size: int,
        augment: bool,
        seed: int,
        dry_run_mock: bool,
        epoch: int = 0,
    ) -> None:
        self.rows = [dict(r) for r in rows]
        self.patch_root = Path(patch_root)
        self.teacher_manifest = dict(teacher_manifest) if teacher_manifest is not None else None
        self.teacher_shards_root = Path(teacher_shards_root) if teacher_shards_root is not None else None
        self.crop_size = int(crop_size)
        self.augment = bool(augment)
        self.seed = int(seed)
        self.dry_run_mock = bool(dry_run_mock)
        self.epoch = int(epoch)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        import torch

        r = self.rows[idx]
        tid = str(r.get("triplet_id", f"mock_{idx}")).strip()
        # Deterministic per-(seed, epoch, idx) RNG so multi-epoch G2/full training varies crops & flips each epoch
        rng = np.random.default_rng((self.seed + self.epoch * 1000003 + idx * 9973) & 0xFFFFFFFF)

        if self.dry_run_mock and (not (self.patch_root / str(r.get("rel_A", "__missing__"))).is_file()):
            cs = self.crop_size
            hcs = max(2, cs // 2)
            img0 = rng.uniform(0.0, 1.0, size=(3, cs, cs)).astype(np.float32)
            img1 = rng.uniform(0.0, 1.0, size=(3, cs, cs)).astype(np.float32)
            gt = (0.5 * img0 + 0.5 * img1 + rng.normal(0.0, 0.05, size=(3, cs, cs))).clip(0.0, 1.0).astype(np.float32)
            sample: Dict[str, np.ndarray] = {
                "img0": img0,
                "img1": img1,
                "gt": gt,
                "base_s10": (0.5 * img0 + 0.5 * img1).astype(np.float32),
                "teacher_flow_t0": rng.normal(0.0, 1.0, size=(2, hcs, hcs)).astype(np.float32),
                "teacher_flow_t1": rng.normal(0.0, 1.0, size=(2, hcs, hcs)).astype(np.float32),
                "valid_ba": (rng.uniform(0.0, 1.0, size=(1, hcs, hcs)) > 0.3).astype(np.float32),
                "valid_bc": (rng.uniform(0.0, 1.0, size=(1, hcs, hcs)) > 0.3).astype(np.float32),
                "vis_target": (rng.uniform(0.0, 1.0, size=(2, hcs, hcs)) > 0.5).astype(np.float32),
                "vis_valid": (rng.uniform(0.0, 1.0, size=(2, hcs, hcs)) > 0.2).astype(np.float32),
                "clean_mask": (rng.uniform(0.0, 1.0, size=(1, hcs, hcs)) > 0.5).astype(np.float32),
            }
        else:
            if not self.dry_run_mock:
                if self.teacher_manifest is None or self.teacher_shards_root is None:
                    raise ValueError(
                        f"Teacher shard manifest wajib disediakan pada mode non-mock untuk triplet '{tid}' (fail-closed B1/B2)."
                    )
                if tid not in self.teacher_manifest.get("triplet_index", {}):
                    raise ValueError(
                        f"Triplet '{tid}' tidak ditemukan pada teacher_shards_manifest (fail-closed B2)."
                    )
            rel_a = _validate_relative_posix_path(str(r["rel_A"]), context=f"ds:{tid}:rel_A")
            rel_b = _validate_relative_posix_path(str(r["rel_B"]), context=f"ds:{tid}:rel_B")
            rel_c = _validate_relative_posix_path(str(r["rel_C"]), context=f"ds:{tid}:rel_C")
            a = np.transpose(_decode_rgb_float01(self.patch_root / rel_a), (2, 0, 1))
            b = np.transpose(_decode_rgb_float01(self.patch_root / rel_b), (2, 0, 1))
            c = np.transpose(_decode_rgb_float01(self.patch_root / rel_c), (2, 0, 1))
            sample = {"img0": a, "img1": c, "gt": b}
            if (
                self.teacher_manifest is not None
                and self.teacher_shards_root is not None
                and tid in self.teacher_manifest.get("triplet_index", {})
            ):
                ts = load_teacher_shard_sample(self.teacher_manifest, tid, shards_root=self.teacher_shards_root)
                if "base_pred_u8" in ts:
                    sample["base_s10"] = (ts["base_pred_u8"].astype(np.float32) / 255.0).clip(0.0, 1.0)
                elif not self.dry_run_mock:
                    raise ValueError(
                        f"Shard teacher untuk '{tid}' tidak memuat 'base_pred_u8' (output RIFE asli wajib untuk clean-anchor B1)."
                    )
                else:
                    sample["base_s10"] = (0.5 * a + 0.5 * c).astype(np.float32)
                for tk in ("teacher_flow_t0", "teacher_flow_t1", "valid_ba", "valid_bc", "vis_target", "vis_valid", "clean_mask"):
                    sample[tk] = ts[tk].astype(np.float32)
            else:
                sample["base_s10"] = (0.5 * a + 0.5 * c).astype(np.float32)
                hh, hw = max(2, a.shape[1] // 2), max(2, a.shape[2] // 2)
                sample["teacher_flow_t0"] = np.zeros((2, hh, hw), dtype=np.float32)
                sample["teacher_flow_t1"] = np.zeros((2, hh, hw), dtype=np.float32)
                sample["valid_ba"] = np.zeros((1, hh, hw), dtype=np.float32)
                sample["valid_bc"] = np.zeros((1, hh, hw), dtype=np.float32)
                sample["vis_target"] = np.zeros((2, hh, hw), dtype=np.float32)
                sample["vis_valid"] = np.zeros((2, hh, hw), dtype=np.float32)
                sample["clean_mask"] = np.ones((1, hh, hw), dtype=np.float32)

        sample = _crop_or_resize_sample(sample, self.crop_size, rng=rng, random_crop=self.augment)
        if self.augment:
            sample = apply_anime_v3_augmentation(
                sample,
                hflip=bool(rng.random() < 0.5),
                vflip=bool(rng.random() < 0.5),
                time_reverse=bool(rng.random() < 0.5),
            )
        return {k: torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)) for k, v in sample.items()}


_AnimeV3Dataset = AnimeV3TorchDataset


def _decode_from_eval_png_cache_u8(
    tid: str,
    png_cache: Mapping[str, Any],
    *,
    expected_hw: Optional[Tuple[int, int]] = None,
    verify_sha: bool = True,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Decode lossless uint8 RGB (H,W,3) triplet from PNG manifest with single-read SHA-in-RAM & HW checks."""
    loader = png_cache.get("loader")
    if loader is not None and hasattr(loader, "load_triplet_u8"):
        if tid not in loader:
            return None
        return loader.load_triplet_u8(tid, expected_hw=expected_hw)

    triplets = png_cache["manifest"].get("triplets", {})
    if tid not in triplets:
        return None
    ef_dir: Path = png_cache["root"]
    meta = triplets[tid]
    imgs: List[np.ndarray] = []
    for lt in ("A", "B", "C"):
        fp = ef_dir / _validate_relative_posix_path(str(meta[f"rel_{lt}"]), context=f"eval_png_u8:{tid}:{lt}")
        if not fp.is_file():
            raise FileNotFoundError(f"File PNG eval hilang: {fp}")
        raw = fp.read_bytes()
        if verify_sha:
            exp_sha = str(meta.get(f"sha256_{lt}", "")).strip().lower()
            if (expected_hw is not None) and (not exp_sha):
                raise ValueError(f"eval_frames_manifest sha256_{lt} kosong untuk '{tid}' pada mode non-mock (fail-closed).")
            if exp_sha and hashlib.sha256(raw).hexdigest() != exp_sha:
                raise ValueError(f"SHA-256 PNG eval mismatch untuk {fp}")
        bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Gagal membaca file PNG eval: {fp}")
        imgs.append(np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8))
    _validate_eval_triplet_hw(
        imgs,
        tid=tid,
        expected_hw=expected_hw,
        meta_hw=meta.get("hw"),
        context="_decode_from_eval_png_cache_u8",
    )
    return imgs[0], imgs[1], imgs[2]


def _load_fullframe_source_png_cache(
    rows: Sequence[Mapping[str, Any]],
    *,
    mode: str,
    train_fullframe_dir: Optional[Path | str],
    eval_frames_dir: Optional[Path | str],
    dry_run_mock: bool,
    enforce_exact_counts: bool = True,
) -> Optional[Dict[str, Any]]:
    """Resolve and startup-verify full-frame PNG source cache for training.

    - `g2_screen` non-mock: MANDATORY `--train-fullframe-dir` via Paket A `TrainFullframeLoader`
      (never silently falls back to 54-triplet `eval_frames_dir`).
    - `g1_overfit` / `g1_overfit_ext` / `train_full`: prefers `--train-fullframe-dir` if given
      (row-verified against `rows`), otherwise stays backwards-compatible with `--eval-frames-dir`.
    """
    m = str(mode).strip()
    eff_exp_hw: Optional[Tuple[int, int]] = None if dry_run_mock else (1080, 1920)

    if train_fullframe_dir is not None:
        from scripts.anime_v3.train_fullframe import TrainFullframeLoader

        is_g2 = m in ("g2_screen", "g2_train_sterile")
        loader = TrainFullframeLoader(
            Path(train_fullframe_dir),
            expected_rows=None,
            expected_hw=eff_exp_hw,
            enforce_exact_counts=bool(enforce_exact_counts and is_g2 and (not dry_run_mock)),
            verify_on_startup=True,
        )
        # Verify every requested row exists in the verified manifest & matches metadata (supports full 1529 & DS-only 765 subset; C2)
        for r in rows:
            tid = str(r.get("triplet_id", "")).strip()
            if tid not in loader:
                raise KeyError(
                    f"Triplet '{tid}' tidak ditemukan di train_fullframe_manifest.json ({train_fullframe_dir})."
                )
            ent = loader.get_triplet_meta(tid)
            for fld in ("clip_id", "Series_Group_ID"):
                if str(r.get(fld, "")).strip() and str(ent[fld]).strip().upper() != str(r[fld]).strip().upper():
                    raise ValueError(
                        f"Field {fld} train_fullframe_manifest mismatch pada '{tid}': {ent[fld]!r} != {r[fld]!r}"
                    )
            for ifld in ("idx_A", "idx_B", "idx_C", "x0", "y0"):
                if ifld in r and str(r.get(ifld, "")).strip() != "":
                    if int(ent[ifld]) != int(float(r[ifld])):
                        raise ValueError(
                            f"Field {ifld} train_fullframe_manifest mismatch pada '{tid}': {ent[ifld]} != {r[ifld]}"
                        )
            if "crop_size" in r and str(r.get("crop_size", "")).strip() != "":
                if int(ent["crop_size"]) != int(float(r["crop_size"])):
                    raise ValueError(
                        f"Field crop_size train_fullframe_manifest mismatch pada '{tid}': {ent['crop_size']} != {r['crop_size']}"
                    )
        return loader.as_png_cache_dict()

    if m in ("g2_screen", "g2_train_sterile") and (not dry_run_mock):
        raise ValueError(
            f"--train-fullframe-dir (manifest train_fullframe_manifest.json 1.529 triplet) wajib disediakan pada "
            f"mode {m!r} dengan --context-mode fullframe non-mock (tidak boleh fallback ke --eval-frames-dir)."
        )

    if eval_frames_dir is not None:
        return _load_eval_frames_png_manifest(eval_frames_dir)

    if not dry_run_mock:
        raise ValueError(
            "--train-fullframe-dir (atau --eval-frames-dir untuk G1/train_full) wajib disediakan untuk --context-mode fullframe non-mock."
        )
    return None


def _compute_fullframe_png_digest(
    rows: Sequence[Mapping[str, Any]],
    *,
    source_png_cache: Optional[Mapping[str, Any]],
    crop_size: int,
    dry_run_mock: bool,
) -> str:
    """Deterministic SHA-256 over per-row (triplet_id, source PNG SHAs A/B/C, hw, inner_box) for resume binding."""
    triplets = source_png_cache["manifest"].get("triplets", {}) if source_png_cache is not None else {}
    mock_hw = max(128, int(crop_size) + 64)
    if mock_hw % 2 != 0:
        mock_hw += 1
    records: List[Any] = []
    for idx, r in enumerate(rows):
        tid = str(r.get("triplet_id", f"mock_{idx}")).strip()
        meta = triplets.get(tid) if isinstance(triplets, Mapping) else None
        if isinstance(meta, Mapping) and isinstance(meta.get("hw"), list) and len(meta["hw"]) == 2:
            hw = (int(meta["hw"][0]), int(meta["hw"][1]))
            shas = [
                str(meta.get("sha256_A", "")).strip().lower(),
                str(meta.get("sha256_B", "")).strip().lower(),
                str(meta.get("sha256_C", "")).strip().lower(),
            ]
        else:
            hw = (mock_hw, mock_hw)
            shas = ["", "", ""]
        sy, sx = _g1_train_crop_slices(r, hw, int(crop_size), dry_run_mock=dry_run_mock)
        ib = [int(sx.start), int(sy.start), int(sy.stop - sy.start), int(sx.stop - sx.start)]
        records.append([tid, shas, [int(hw[0]), int(hw[1])], ib])
    return hashlib.sha256(json.dumps(records, separators=(",", ":")).encode("utf-8")).hexdigest()


def _cleanup_no_resume_artifacts(
    out_dir: Path,
    *,
    clean_fullframe_base_cache: bool,
    rows: Optional[Sequence[Mapping[str, Any]]] = None,
) -> None:
    """Clean ONLY trainer-owned resume state, epoch snapshots, and (for fullframe) local base cache artifacts.

    Never performs blanket `*.npz` or `.*.tmp` deletion so foreign files inside `out_dir` or
    `out_dir/fullframe_base_cache` remain untouched.
    """
    od = Path(out_dir)
    last_st = od / "last_state.pt"
    if last_st.is_file() and (not last_st.is_symlink()):
        last_st.unlink(missing_ok=True)
    for prefix in ("state_ep", "ema_ep"):
        for cand in od.glob(f"{prefix}*.pt"):
            suffix_digits = cand.stem[len(prefix) :]
            if suffix_digits.isdigit() and cand.is_file() and (not cand.is_symlink()):
                cand.unlink(missing_ok=True)
    if clean_fullframe_base_cache:
        cdir = od / "fullframe_base_cache"
        if cdir.is_dir() and (not cdir.is_symlink()):
            cdir_res = cdir.resolve()
            owned_rels: List[str] = []
            man_p = cdir / "fullframe_base_cache_manifest.json"
            if man_p.is_file() and (not man_p.is_symlink()):
                try:
                    raw_man = json.loads(man_p.read_text(encoding="utf-8"))
                except Exception:
                    raw_man = None
                if isinstance(raw_man, Mapping):
                    entries = raw_man.get("entries")
                    if isinstance(entries, Mapping):
                        for tid_k, ent in entries.items():
                            if isinstance(tid_k, str) and tid_k.strip() and isinstance(ent, Mapping):
                                expected_rel = f"{_safe_cache_stem(tid_k)}.npz"
                                rel_s = str(ent.get("rel_path", "")).strip()
                                if rel_s == expected_rel:
                                    owned_rels.append(expected_rel)
                man_p.unlink(missing_ok=True)
            owned_stems: set[str] = set()
            if rows is not None:
                for idx, r in enumerate(rows):
                    tid = str(r.get("triplet_id", f"mock_{idx}")).strip()
                    stem = _safe_cache_stem(tid)
                    owned_stems.add(stem)
                    owned_rels.append(f"{stem}.npz")
            seen_paths: set[Path] = set()
            for rel_s in owned_rels:
                try:
                    safe_rel = _validate_relative_posix_path(rel_s, context="cleanup_ff_cache")
                except ValueError:
                    continue
                fp = cdir / safe_rel
                if fp in seen_paths:
                    continue
                seen_paths.add(fp)
                try:
                    fp_res = fp.resolve()
                except OSError:
                    continue
                if fp_res.is_relative_to(cdir_res) and fp.is_file() and (not fp.is_symlink()):
                    fp.unlink(missing_ok=True)
            for stem in owned_stems:
                for tmp_fp in cdir.glob(f".{stem}.*.npz"):
                    try:
                        tmp_res = tmp_fp.resolve()
                    except OSError:
                        continue
                    if tmp_res.is_relative_to(cdir_res) and tmp_fp.is_file() and (not tmp_fp.is_symlink()):
                        tmp_fp.unlink(missing_ok=True)


def _load_fullframe_triplet_u8_for_train(
    row: Mapping[str, Any],
    *,
    eval_png_cache: Optional[Mapping[str, Any]],
    dry_run_mock: bool,
    mock_hw: int = 128,
    verify_sha: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load full-frame (A, B, C) uint8 HWC for M4 training exclusively from verified PNG manifest (or deterministic mock)."""
    tid = str(row.get("triplet_id", "mock_ff")).strip()
    eff_exp_hw: Optional[Tuple[int, int]] = None if dry_run_mock else (1080, 1920)
    if eval_png_cache is not None:
        got = _decode_from_eval_png_cache_u8(tid, eval_png_cache, expected_hw=eff_exp_hw, verify_sha=verify_sha)
        if got is not None:
            return got
        if not dry_run_mock:
            raise KeyError(
                f"Triplet '{tid}' tidak ditemukan di manifest full-frame untuk mode fullframe (fail-closed)."
            )
    if not dry_run_mock:
        raise ValueError(
            "--train-fullframe-dir (atau --eval-frames-dir khusus G1) wajib tersedia untuk --context-mode fullframe pada mode non-mock."
        )
    a_f, b_f, c_f = _synthesize_eval_mock_triplet(tid, mock_hw=int(mock_hw))
    return (
        np.clip(np.round(a_f * 255.0), 0.0, 255.0).astype(np.uint8),
        np.clip(np.round(b_f * 255.0), 0.0, 255.0).astype(np.uint8),
        np.clip(np.round(c_f * 255.0), 0.0, 255.0).astype(np.uint8),
    )


def _safe_cache_stem(tid: str) -> str:
    safe = "".join(ch if (ch.isalnum() or ch in ("_", "-", ".")) else "_" for ch in str(tid).strip())
    if not safe:
        safe = "triplet"
    h = hashlib.sha256(str(tid).encode("utf-8")).hexdigest()[:12]
    return f"{safe[:80]}_{h}"


def _atomic_save_npz_lossless(dest: Path, **arrays: np.ndarray) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.stem}.", suffix=".npz", dir=str(dest.parent))
    tmp_p = Path(tmp_name)
    try:
        os.close(fd)
        with tmp_p.open("wb") as fh:
            np.savez(fh, **arrays)
        os.replace(str(tmp_p), str(dest))
    finally:
        if tmp_p.exists():
            tmp_p.unlink(missing_ok=True)
    return dest


def _extract_source_png_sha_triplet(
    tid: str,
    source_png_cache: Optional[Mapping[str, Any]],
) -> Dict[str, str]:
    if source_png_cache is None:
        return {"A": "", "B": "", "C": ""}
    triplets = source_png_cache.get("manifest", {}).get("triplets", {})
    meta = triplets.get(tid) if isinstance(triplets, Mapping) else None
    if not isinstance(meta, Mapping):
        return {"A": "", "B": "", "C": ""}
    return {
        "A": str(meta.get("sha256_A", "")).strip().lower(),
        "B": str(meta.get("sha256_B", "")).strip().lower(),
        "C": str(meta.get("sha256_C", "")).strip().lower(),
    }


def _read_and_validate_base_cache_npz(
    npz_path: Path,
    *,
    expected_sha256: str,
    expected_inner_box: Sequence[int],
    tid: str,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int]]:
    """Single-read .npz base cache entry: verify SHA-256 on raw bytes, then verify array shapes/dtypes/values/inner_box."""
    exp_sha = str(expected_sha256).strip().lower()
    if len(exp_sha) != 64:
        raise ValueError(f"fullframe_base_cache sha256 kosong/tidak valid untuk '{tid}' (fail-closed).")
    if not npz_path.is_file():
        raise FileNotFoundError(f"File fullframe_base_cache hilang: {npz_path}")
    raw = npz_path.read_bytes()
    got_sha = hashlib.sha256(raw).hexdigest()
    if got_sha != exp_sha:
        raise ValueError(f"SHA-256 fullframe_base_cache mismatch untuk '{tid}': {got_sha} != {exp_sha}")
    exp_ib = [int(v) for v in expected_inner_box]
    if len(exp_ib) != 4 or exp_ib[2] <= 0 or exp_ib[3] <= 0 or (exp_ib[2] % 2 != 0) or (exp_ib[3] % 2 != 0):
        raise ValueError(f"fullframe_base_cache inner_box tidak valid untuk '{tid}': {exp_ib!r}")
    exp_ch, exp_cw = exp_ib[2], exp_ib[3]
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        for req_k in ("base_s10_u8", "clean_mask_u8", "inner_box"):
            if req_k not in z.files:
                raise ValueError(f"fullframe_base_cache '{tid}' kehilangan array wajib '{req_k}'.")
        base_s10_u8 = np.ascontiguousarray(z["base_s10_u8"])
        clean_mask_u8 = np.ascontiguousarray(z["clean_mask_u8"])
        ib_arr = np.asarray(z["inner_box"])
    if base_s10_u8.dtype != np.uint8 or tuple(base_s10_u8.shape) != (3, exp_ch, exp_cw):
        raise ValueError(
            f"fullframe_base_cache '{tid}' base_s10_u8 tidak valid: dtype={base_s10_u8.dtype}, "
            f"shape={tuple(base_s10_u8.shape)}, expected=(3, {exp_ch}, {exp_cw})."
        )
    if clean_mask_u8.dtype != np.uint8 or tuple(clean_mask_u8.shape) != (1, exp_ch // 2, exp_cw // 2):
        raise ValueError(
            f"fullframe_base_cache '{tid}' clean_mask_u8 tidak valid: dtype={clean_mask_u8.dtype}, "
            f"shape={tuple(clean_mask_u8.shape)}, expected=(1, {exp_ch // 2}, {exp_cw // 2})."
        )
    if not bool(np.all((clean_mask_u8 == 0) | (clean_mask_u8 == 1))):
        raise ValueError(f"fullframe_base_cache '{tid}' clean_mask_u8 mengandung nilai di luar {{0, 1}}.")
    if ib_arr.ndim != 1 or int(ib_arr.shape[0]) != 4 or [int(v) for v in ib_arr.tolist()] != exp_ib:
        raise ValueError(
            f"fullframe_base_cache '{tid}' isi inner_box ({ib_arr.tolist()}) != expected ({exp_ib})."
        )
    return base_s10_u8, clean_mask_u8, (exp_ib[0], exp_ib[1], exp_ib[2], exp_ib[3])


def verify_fullframe_base_cache_manifest(
    cache_dir: Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_backbone_sha256: str,
    crop_size: int,
    dry_run_mock: bool,
    expected_code_digest: Optional[str] = None,
    expected_source_manifest_sha256: Optional[str] = None,
    expected_source_manifest_schema: Optional[str] = None,
    source_png_cache: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Fail-closed SHA, metadata, provenance, inner_box & NPZ content verification of out_dir/fullframe_base_cache."""
    cdir = Path(cache_dir)
    man_p = cdir / "fullframe_base_cache_manifest.json"
    if not man_p.is_file():
        raise FileNotFoundError(f"fullframe_base_cache_manifest.json tidak ditemukan: {man_p}")
    man_raw = man_p.read_bytes()
    man_sha = hashlib.sha256(man_raw).hexdigest()
    man = json.loads(man_raw.decode("utf-8"))
    if not isinstance(man, Mapping):
        raise ValueError(f"Format fullframe_base_cache_manifest.json tidak valid: {man_p}")
    if str(man.get("schema_version", "")) != FULLFRAME_BASE_CACHE_SCHEMA_VERSION:
        raise ValueError(
            f"fullframe_base_cache schema_version mismatch: {man.get('schema_version')!r} != {FULLFRAME_BASE_CACHE_SCHEMA_VERSION!r}"
        )
    eff_code_digest = _code_digest() if expected_code_digest is None else str(expected_code_digest)
    if str(man.get("code_digest", "")) != eff_code_digest:
        raise ValueError(
            f"fullframe_base_cache code_digest mismatch: {man.get('code_digest')!r} != {eff_code_digest!r}"
        )
    if str(man.get("backbone_sha256", "")) != str(expected_backbone_sha256):
        raise ValueError(
            f"fullframe_base_cache backbone_sha256 mismatch: {man.get('backbone_sha256')!r} != {expected_backbone_sha256!r}"
        )
    if int(man.get("crop_size", -1)) != int(crop_size):
        raise ValueError(f"fullframe_base_cache crop_size mismatch: {man.get('crop_size')!r} != {int(crop_size)}")
    if bool(man.get("dry_run_mock")) != bool(dry_run_mock):
        raise ValueError(
            f"fullframe_base_cache dry_run_mock mismatch: {man.get('dry_run_mock')!r} != {bool(dry_run_mock)!r}"
        )
    if "source_manifest_sha256" not in man or not isinstance(man.get("source_manifest_sha256"), str):
        raise ValueError("fullframe_base_cache_manifest.json wajib memuat field 'source_manifest_sha256'.")
    if expected_source_manifest_sha256 is not None:
        if str(man.get("source_manifest_sha256", "")) != str(expected_source_manifest_sha256):
            raise ValueError(
                f"fullframe_base_cache source_manifest_sha256 mismatch: "
                f"{man.get('source_manifest_sha256')!r} != {expected_source_manifest_sha256!r}"
            )
    if expected_source_manifest_schema is not None:
        if str(man.get("source_manifest_schema", "")) != str(expected_source_manifest_schema):
            raise ValueError(
                f"fullframe_base_cache source_manifest_schema mismatch: "
                f"{man.get('source_manifest_schema')!r} != {expected_source_manifest_schema!r}"
            )

    entries = man.get("entries")
    if not isinstance(entries, Mapping):
        raise ValueError("fullframe_base_cache_manifest.json tidak memiliki dict 'entries'.")
    if int(man.get("n_entries", -1)) != len(entries):
        raise ValueError(f"fullframe_base_cache n_entries ({man.get('n_entries')}) != len(entries) ({len(entries)}).")

    unique_rows: Dict[str, Mapping[str, Any]] = {}
    for idx, r in enumerate(rows):
        tid = str(r.get("triplet_id", f"mock_{idx}")).strip()
        if tid not in unique_rows:
            unique_rows[tid] = r
    got_tids = set(entries.keys())
    exp_tids = set(unique_rows.keys())
    if got_tids != exp_tids:
        missing = sorted(exp_tids - got_tids)[:5]
        extra = sorted(got_tids - exp_tids)[:5]
        raise ValueError(
            f"fullframe_base_cache keanggotaan tidak cocok rows: missing={len(exp_tids - got_tids)} ({missing}), "
            f"extra={len(got_tids - exp_tids)} ({extra})."
        )

    for tid, r in unique_rows.items():
        ent = entries[tid]
        if not isinstance(ent, Mapping):
            raise ValueError(f"fullframe_base_cache entri tidak valid untuk '{tid}'.")
        rel = _validate_relative_posix_path(str(ent.get("rel_path", "")), context=f"ff_base_cache:{tid}")
        fp = cdir / rel
        ent_hw = ent.get("hw")
        if not isinstance(ent_hw, list) or len(ent_hw) != 2:
            raise ValueError(f"fullframe_base_cache hw tidak valid untuk '{tid}': {ent_hw!r}")
        hw_pair = (int(ent_hw[0]), int(ent_hw[1]))
        if (not dry_run_mock) and hw_pair != (1080, 1920):
            raise ValueError(f"fullframe_base_cache hw '{tid}'={hw_pair} != (1080, 1920) pada mode non-mock.")

        if source_png_cache is not None:
            src_triplets = source_png_cache.get("manifest", {}).get("triplets", {})
            if tid not in src_triplets:
                raise KeyError(f"Triplet '{tid}' hilang dari source_png_cache saat verifikasi fullframe_base_cache.")
            src_meta = src_triplets[tid]
            src_hw = src_meta.get("hw")
            if not isinstance(src_hw, list) or len(src_hw) != 2 or (int(src_hw[0]), int(src_hw[1])) != hw_pair:
                raise ValueError(
                    f"fullframe_base_cache hw mismatch vs source manifest pada '{tid}': {hw_pair} != {src_hw!r}"
                )
            exp_png_shas = _extract_source_png_sha_triplet(tid, source_png_cache)
            got_png_shas = ent.get("source_png_sha256")
            if not isinstance(got_png_shas, Mapping):
                raise ValueError(f"fullframe_base_cache kehilangan source_png_sha256 pada '{tid}'.")
            for lt in ("A", "B", "C"):
                if str(got_png_shas.get(lt, "")).strip().lower() != exp_png_shas[lt]:
                    raise ValueError(
                        f"fullframe_base_cache source_png_sha256[{lt}] mismatch pada '{tid}': "
                        f"{got_png_shas.get(lt)!r} != {exp_png_shas[lt]!r}"
                    )

        sy, sx = _g1_train_crop_slices(r, hw_pair, int(crop_size), dry_run_mock=dry_run_mock)
        exp_ib = [int(sx.start), int(sy.start), int(sy.stop - sy.start), int(sx.stop - sx.start)]
        got_ib = ent.get("inner_box")
        if not isinstance(got_ib, list) or len(got_ib) != 4 or [int(v) for v in got_ib] != exp_ib:
            raise ValueError(
                f"fullframe_base_cache inner_box mismatch pada '{tid}': {got_ib!r} != {exp_ib!r}"
            )

        _read_and_validate_base_cache_npz(
            fp,
            expected_sha256=str(ent.get("sha256", "")),
            expected_inner_box=exp_ib,
            tid=tid,
        )

    out_man = dict(man)
    out_man["_manifest_sha256"] = man_sha
    return out_man


def verify_fullframe_base_cache_bit_equal(
    dir_a: Path | str,
    dir_b: Path | str,
    *,
    expected_n_entries: Optional[int] = None,
) -> Dict[str, Any]:
    """Verify bit-for-bit equality of `base_s10_u8`, `clean_mask_u8`, and `inner_box` across all entries in two v2 caches."""
    da = Path(dir_a)
    db = Path(dir_b)
    man_pa = da / "fullframe_base_cache_manifest.json"
    man_pb = db / "fullframe_base_cache_manifest.json"
    if not man_pa.is_file():
        raise FileNotFoundError(f"Manifest cache A tidak ditemukan: {man_pa}")
    if not man_pb.is_file():
        raise FileNotFoundError(f"Manifest cache B tidak ditemukan: {man_pb}")

    raw_a = man_pa.read_bytes()
    raw_b = man_pb.read_bytes()
    sha_a = hashlib.sha256(raw_a).hexdigest()
    sha_b = hashlib.sha256(raw_b).hexdigest()
    man_a = json.loads(raw_a.decode("utf-8"))
    man_b = json.loads(raw_b.decode("utf-8"))
    if not isinstance(man_a, Mapping) or not isinstance(man_b, Mapping):
        raise ValueError("Format fullframe_base_cache_manifest.json wajib berupa dict JSON.")
    for lbl, m in (("A", man_a), ("B", man_b)):
        if str(m.get("schema_version", "")) != FULLFRAME_BASE_CACHE_SCHEMA_VERSION:
            raise ValueError(
                f"Cache {lbl} schema_version mismatch: {m.get('schema_version')!r} != {FULLFRAME_BASE_CACHE_SCHEMA_VERSION!r}"
            )
        ents = m.get("entries")
        if not isinstance(ents, Mapping) or int(m.get("n_entries", -1)) != len(ents):
            raise ValueError(f"Cache {lbl} entries/n_entries tidak valid.")

    entries_a = man_a["entries"]
    entries_b = man_b["entries"]
    tids_a = set(entries_a.keys())
    tids_b = set(entries_b.keys())
    if len(tids_a) == 0 or len(tids_b) == 0:
        raise ValueError(
            f"Cache bit-equal ditolak: cache kosong (n_entries_a={len(tids_a)}, n_entries_b={len(tids_b)})."
        )
    if expected_n_entries is not None and len(tids_a) != int(expected_n_entries):
        raise ValueError(
            f"Cache bit-equal ditolak: jumlah entri ({len(tids_a)}) != expected_n_entries ({int(expected_n_entries)})."
        )
    if tids_a != tids_b:
        only_a = sorted(tids_a - tids_b)[:5]
        only_b = sorted(tids_b - tids_a)[:5]
        raise ValueError(
            f"Keanggotaan cache A vs B tidak identik: only_a={len(tids_a - tids_b)} ({only_a}), "
            f"only_b={len(tids_b - tids_a)} ({only_b})."
        )

    for tid in sorted(tids_a):
        ea = entries_a[tid]
        eb = entries_b[tid]
        if not isinstance(ea, Mapping) or not isinstance(eb, Mapping):
            raise ValueError(f"Entri cache tidak valid untuk '{tid}'.")
        ib_a = ea.get("inner_box")
        ib_b = eb.get("inner_box")
        if not isinstance(ib_a, list) or not isinstance(ib_b, list) or [int(v) for v in ib_a] != [int(v) for v in ib_b]:
            raise ValueError(f"Cache bit-equal mismatch inner_box pada '{tid}': {ib_a!r} != {ib_b!r}")
        rel_a = _validate_relative_posix_path(str(ea.get("rel_path", "")), context=f"cache_a:{tid}")
        rel_b = _validate_relative_posix_path(str(eb.get("rel_path", "")), context=f"cache_b:{tid}")
        base_a, cm_a, box_a = _read_and_validate_base_cache_npz(
            da / rel_a,
            expected_sha256=str(ea.get("sha256", "")),
            expected_inner_box=ib_a,
            tid=tid,
        )
        base_b, cm_b, box_b = _read_and_validate_base_cache_npz(
            db / rel_b,
            expected_sha256=str(eb.get("sha256", "")),
            expected_inner_box=ib_b,
            tid=tid,
        )
        if box_a != box_b:
            raise ValueError(f"Cache bit-equal mismatch inner_box (npz) pada '{tid}': {box_a} != {box_b}")
        if not np.array_equal(base_a, base_b):
            raise ValueError(f"Cache bit-equal mismatch base_s10_u8 pada '{tid}'.")
        if not np.array_equal(cm_a, cm_b):
            raise ValueError(f"Cache bit-equal mismatch clean_mask_u8 pada '{tid}'.")

    return {
        "passed": True,
        "n_entries": int(len(tids_a)),
        "dir_a": str(da),
        "dir_b": str(db),
        "manifest_sha256_a": sha_a,
        "manifest_sha256_b": sha_b,
    }


def _is_wf32_checkpoint(ckpt_path: Path | str) -> bool:
    """Detect whether a checkpoint requires WF #32 pre-gate proof on --mode eval_dev (fail-closed unless explicit legacy provenance)."""
    import torch

    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint --eval-ckpt tidak ditemukan: {p}")
    try:
        raw = torch.load(str(p), map_location="cpu", weights_only=True)
    except Exception:
        return True
    if not isinstance(raw, Mapping):
        return True
    if bool(raw.get("enable_gated_residual_flow", False)):
        return True
    if str(raw.get("schema_version", "")).strip() in WF34_H2_SCHEMA_VERSIONS:
        return True
    top_unfrozen = raw.get("unfrozen_blocks")
    if isinstance(top_unfrozen, (list, tuple)) and tuple(str(x) for x in top_unfrozen) != DEFAULT_UNFROZEN_BLOCKS:
        return True
    meta = raw.get("metadata")
    if not isinstance(meta, Mapping) or len(meta) == 0:
        return True
    meta_mode = meta.get("mode")
    if not isinstance(meta_mode, str) or (not meta_mode.strip()):
        return True
    if meta_mode.strip() == "g2_train_sterile":
        return True
    if str(meta.get("wf_version", "")).strip().lower() in WF34_WF_VERSIONS_ALL:
        return True
    wf32_keys = ("w_clean_flow_anchor", "unfrozen_blocks", "block1_grad_ckpt", "enable_gated_residual_flow")
    for wf32_k in wf32_keys:
        if wf32_k in meta:
            return True
    for sub_k in ("signature", "recipe_config", "loss_config"):
        sub = meta.get(sub_k)
        if isinstance(sub, Mapping):
            for wf32_k in wf32_keys:
                if wf32_k in sub:
                    return True
    return False


def _extract_finite_metric(mapping: Mapping[str, Any], key: str, *, context: str) -> float:
    if key not in mapping:
        raise ValueError(f"Metrik wajib '{key}' hilang pada {context}.")
    val = mapping[key]
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"Metrik '{key}' pada {context} tidak boleh bool: {val!r}")
    try:
        fv = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Metrik '{key}' pada {context} wajib float finite, diterima: {val!r}") from exc
    if not math.isfinite(fv):
        raise ValueError(f"Metrik '{key}' pada {context} non-finite: {val!r}")
    return fv


def _validate_sha256_hex(val: Any, *, field_name: str, context: str) -> str:
    if not isinstance(val, str) or len(val.strip()) != 64:
        raise ValueError(f"{context} ditolak: {field_name} wajib string SHA-256 64-hex, diterima: {val!r}")
    norm = val.strip().lower()
    if any(ch not in "0123456789abcdef" for ch in norm):
        raise ValueError(f"{context} ditolak: {field_name} bukan hex valid: {val!r}")
    return norm


def evaluate_wf32_pregate_metrics(eval_data: Mapping[str, Any]) -> Dict[str, Any]:
    """Evaluate locked WF #32 sterile pre-gate criteria (1)-(4) requiring both rand64 and ctrl_seen + dclean_outside (#778)."""
    if not isinstance(eval_data, Mapping):
        raise ValueError("eval_data wajib berupa objek JSON mapping.")
    if "train_rand64" in eval_data:
        primary = eval_data["train_rand64"]
    elif "rand64" in eval_data:
        primary = eval_data["rand64"]
    else:
        raise ValueError(
            "eval_data wajib memuat blok mapping non-kosong 'train_rand64' atau 'rand64' (dilarang JSON datar)."
        )
    if not isinstance(primary, Mapping) or len(primary) == 0:
        raise ValueError("Blok metrik utama 'train_rand64'/'rand64' wajib mapping non-kosong.")

    if "ctrl_seen_14" in eval_data:
        ctrl_block = eval_data["ctrl_seen_14"]
    elif "ctrl_seen" in eval_data:
        ctrl_block = eval_data["ctrl_seen"]
    else:
        raise ValueError("eval_data wajib memuat blok mapping non-kosong 'ctrl_seen_14' atau 'ctrl_seen'.")
    if not isinstance(ctrl_block, Mapping) or len(ctrl_block) == 0:
        raise ValueError("Blok metrik 'ctrl_seen_14'/'ctrl_seen' wajib mapping non-kosong.")

    flow_rec = _extract_finite_metric(primary, "flow_only_rec_all", context="rand64")
    full_rec = _extract_finite_metric(primary, "full_rec_all", context="rand64")
    cln_lf1_lo = _extract_finite_metric(primary, "flow_only_clean_line_f1_ci95_lo", context="rand64")
    all_lf1 = _extract_finite_metric(primary, "all_delta_line_f1", context="rand64")
    all_lf1_hi = _extract_finite_metric(primary, "all_delta_line_f1_ci95_hi", context="rand64")
    full_dclean = _extract_finite_metric(primary, "full_dclean", context="rand64")
    flow_dclean = _extract_finite_metric(primary, "flow_only_dclean", context="rand64")
    dclean_out_r64 = _extract_finite_metric(primary, "dclean_outside", context="rand64")

    c_cln_lo = _extract_finite_metric(ctrl_block, "flow_only_clean_line_f1_ci95_lo", context="ctrl_seen")
    c_all_lf1 = _extract_finite_metric(ctrl_block, "all_delta_line_f1", context="ctrl_seen")
    c_all_hi = _extract_finite_metric(ctrl_block, "all_delta_line_f1_ci95_hi", context="ctrl_seen")
    c_full_dc = _extract_finite_metric(ctrl_block, "full_dclean", context="ctrl_seen")
    c_flow_dc = _extract_finite_metric(ctrl_block, "flow_only_dclean", context="ctrl_seen")
    c_dc_out = _extract_finite_metric(ctrl_block, "dclean_outside", context="ctrl_seen")

    checks = {
        "gate1_rec_ok": bool(
            flow_rec >= WF32_PREGATE_FLOW_ONLY_REC_MIN and full_rec >= WF32_PREGATE_FULL_REC_MIN
        ),
        "gate2_clean_line_f1_ok": bool(
            cln_lf1_lo >= WF32_PREGATE_CLEAN_LINEF1_CI95_LO_MIN_RAND64
            and c_cln_lo >= WF32_PREGATE_CLEAN_LINEF1_CI95_LO_MIN_CTRL
        ),
        "gate3_all_line_f1_ok": bool(
            all_lf1 >= WF32_PREGATE_ALL_LINEF1_MIN
            and all_lf1_hi >= WF32_PREGATE_ALL_LINEF1_CI95_HI_MIN
            and c_all_lf1 >= WF32_PREGATE_ALL_LINEF1_MIN
            and c_all_hi >= WF32_PREGATE_ALL_LINEF1_CI95_HI_MIN
        ),
        "gate4_dclean_ok": bool(
            full_dclean <= WF32_PREGATE_DCLEAN_MAX
            and flow_dclean <= WF32_PREGATE_DCLEAN_MAX
            and dclean_out_r64 <= WF32_PREGATE_DCLEAN_MAX
            and c_full_dc <= WF32_PREGATE_DCLEAN_MAX
            and c_flow_dc <= WF32_PREGATE_DCLEAN_MAX
            and c_dc_out <= WF32_PREGATE_DCLEAN_MAX
        ),
    }
    metrics_out: Dict[str, Any] = {
        "rand64": {
            "flow_only_rec_all": flow_rec,
            "full_rec_all": full_rec,
            "flow_only_clean_line_f1_ci95_lo": cln_lf1_lo,
            "all_delta_line_f1": all_lf1,
            "all_delta_line_f1_ci95_hi": all_lf1_hi,
            "full_dclean": full_dclean,
            "flow_only_dclean": flow_dclean,
            "dclean_outside": dclean_out_r64,
        },
        "ctrl_seen": {
            "flow_only_clean_line_f1_ci95_lo": c_cln_lo,
            "all_delta_line_f1": c_all_lf1,
            "all_delta_line_f1_ci95_hi": c_all_hi,
            "full_dclean": c_full_dc,
            "flow_only_dclean": c_flow_dc,
            "dclean_outside": c_dc_out,
        },
    }
    return {
        "passed": bool(all(checks.values())),
        "checks": checks,
        "metrics": metrics_out,
    }


def _is_h2_checkpoint(ckpt_path: Path | str) -> bool:
    """Return True if checkpoint is a WF #33 H2 checkpoint (must NEVER downgrade to wf32_pregate_proof_v1; Claude1 M1)."""
    import torch

    p = Path(ckpt_path)
    if not p.is_file():
        return False
    try:
        raw = torch.load(str(p), map_location="cpu", weights_only=True)
    except Exception:
        return False
    if not isinstance(raw, Mapping):
        return False
    if str(raw.get("schema_version", "")).strip() in WF34_H2_SCHEMA_VERSIONS:
        return True
    if bool(raw.get("enable_gated_residual_flow", False)):
        return True
    meta = raw.get("metadata")
    if isinstance(meta, Mapping):
        if str(meta.get("wf_version", "")).strip().lower() in WF34_WF_VERSIONS_H2:
            return True
        if bool(meta.get("enable_gated_residual_flow", False)):
            return True
        for sub_k in ("signature", "recipe_config"):
            sub = meta.get(sub_k)
            if isinstance(sub, Mapping) and bool(sub.get("enable_gated_residual_flow", False)):
                return True
    return False


def _validate_wf33_sterile_eval_invariants(ev_data: Mapping[str, Any], *, context: str) -> Dict[str, Any]:
    """Fail-closed WF #33 evaluator invariants (#786): full 2-series eval (no series filter, ctrl=14, jjk=32) & deterministic CUDA."""
    esf = ev_data.get("eval_series_filter")
    if (not isinstance(esf, str)) or esf.strip() != "":
        raise ValueError(
            f"{context} ditolak (#786): eval_series_filter={esf!r} wajib string kosong '' (bukan evaluasi parsial 1 seri)."
        )
    ctrl_cnt = ev_data.get("ctrl_seen_eval_count")
    if isinstance(ctrl_cnt, bool) or (not isinstance(ctrl_cnt, int)) or int(ctrl_cnt) != 14:
        raise ValueError(
            f"{context} ditolak (#786): ctrl_seen_eval_count={ctrl_cnt!r} wajib persis 14."
        )
    jjk_cnt = ev_data.get("jjk_rand64_eval_count")
    if isinstance(jjk_cnt, bool) or (not isinstance(jjk_cnt, int)) or int(jjk_cnt) != 32:
        raise ValueError(
            f"{context} ditolak (#786): jjk_rand64_eval_count={jjk_cnt!r} wajib persis 32."
        )
    if ev_data.get("cudnn_deterministic") is not True:
        raise ValueError(
            f"{context} ditolak (#786): cudnn_deterministic={ev_data.get('cudnn_deterministic')!r} wajib True (bool)."
        )
    if ev_data.get("allow_tf32") is not False:
        raise ValueError(
            f"{context} ditolak (#786): allow_tf32={ev_data.get('allow_tf32')!r} wajib False (bool)."
        )
    return {
        "eval_series_filter": "",
        "ctrl_seen_eval_count": 14,
        "jjk_rand64_eval_count": 32,
        "cudnn_deterministic": True,
        "allow_tf32": False,
    }


def _get_expected_evaluator_sha256() -> str:
    """Lazy-import scripts.eval_wf32_sterile.get_evaluator_sha256() for C<->D fail-closed binding (#784)."""
    from scripts.eval_wf32_sterile import get_evaluator_sha256

    return _validate_sha256_hex(
        get_evaluator_sha256(),
        field_name="get_evaluator_sha256()",
        context="scripts.eval_wf32_sterile",
    )


def _validate_max_sanity_diff(val: Any, *, context: str) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{context} ditolak: max_sanity_diff tidak boleh bool: {val!r}")
    try:
        fv = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context} ditolak: max_sanity_diff wajib float finite, diterima: {val!r}") from exc
    if (not math.isfinite(fv)) or fv < 0.0 or fv > WF33_MAX_SANITY_DIFF:
        raise ValueError(
            f"{context} ditolak: max_sanity_diff={fv!r} wajib finite dalam [0, {WF33_MAX_SANITY_DIFF}]."
        )
    return fv


def _verify_ema_ckpt_for_pregate(ckpt_path: Path) -> Tuple[str, int]:
    """Verify eval_ckpt exists, has non-empty ema_state_dict, and REQUIRED metadata mode=='g2_train_sterile', step==1528, total_steps==1528 (#781)."""
    import torch

    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint --eval-ckpt tidak ditemukan: {ckpt_path}")
    ckpt_sha = _sha256_file(ckpt_path).lower()
    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    if not isinstance(raw, Mapping):
        raise ValueError(f"Format checkpoint --eval-ckpt tidak valid: {ckpt_path}")
    ema_sd = raw.get("ema_state_dict")
    if not isinstance(ema_sd, Mapping) or len(ema_sd) == 0:
        raise ValueError(
            f"Checkpoint --eval-ckpt ditolak untuk pra-gate WF #32/#33: ema_state_dict kosong/hilang ({ckpt_path})."
        )
    meta = raw.get("metadata")
    if not isinstance(meta, Mapping):
        raise ValueError(f"Checkpoint --eval-ckpt kehilangan metadata: {ckpt_path}")
    ckpt_mode = meta.get("mode")
    if (not isinstance(ckpt_mode, str)) or ckpt_mode.strip() != "g2_train_sterile":
        raise ValueError(
            f"Checkpoint --eval-ckpt ditolak (#781): metadata.mode={ckpt_mode!r} wajib ada dan persis 'g2_train_sterile'."
        )
    ckpt_step = meta.get("step")
    if isinstance(ckpt_step, bool) or (not isinstance(ckpt_step, int)) or int(ckpt_step) != WF32_PREGATE_REQUIRED_STEP:
        raise ValueError(
            f"Checkpoint --eval-ckpt ditolak (#781): metadata.step={ckpt_step!r} wajib persis {WF32_PREGATE_REQUIRED_STEP}."
        )
    sig = meta.get("signature")
    ts: Any = None
    if isinstance(sig, Mapping) and ("total_steps" in sig):
        ts = sig.get("total_steps")
    elif "total_steps" in meta:
        ts = meta.get("total_steps")
    if isinstance(ts, bool) or (not isinstance(ts, int)) or int(ts) != WF32_PREGATE_REQUIRED_STEP:
        raise ValueError(
            f"Checkpoint --eval-ckpt ditolak (#781): total_steps={ts!r} wajib ada (di metadata.signature atau metadata) "
            f"dan persis {WF32_PREGATE_REQUIRED_STEP}."
        )
    # Minor #802 & #807: reject checkpoints from auto-stopped or unverified Phase-1 Exit-Gate runs
    wf_ver_meta = str(meta.get("wf_version", "")).strip().lower()
    if not wf_ver_meta and isinstance(meta.get("recipe_config"), Mapping):
        wf_ver_meta = str(meta["recipe_config"].get("wf_version", "")).strip().lower()
    raw_schema_ver = str(raw.get("schema_version", "")).strip()
    freeze_p2_meta = False
    for sub_k in ("signature", "recipe_config"):
        sub_m = meta.get(sub_k)
        if isinstance(sub_m, Mapping) and (sub_m.get("freeze_gate_phase2") is True):
            freeze_p2_meta = True
            break
    if freeze_p2_meta and (wf_ver_meta in ("wf34", "wf35", "wf36") or raw_schema_ver == "ifnet_anime_v3_h2_v2"):
        if meta.get("auto_stopped") is not False:
            raise ValueError(
                f"Checkpoint --eval-ckpt ditolak (#807): metadata.auto_stopped={meta.get('auto_stopped')!r} "
                f"wajib False pada checkpoint {wf_ver_meta or raw_schema_ver} dengan freeze_gate_phase2=True."
            )
        if meta.get("phase1_exit_gate_passed") is not True:
            raise ValueError(
                f"Checkpoint --eval-ckpt ditolak (#807): metadata.phase1_exit_gate_passed="
                f"{meta.get('phase1_exit_gate_passed')!r} wajib True pada checkpoint {wf_ver_meta or raw_schema_ver} "
                f"dengan freeze_gate_phase2=True."
            )
    else:
        if meta.get("auto_stopped") is True:
            raise ValueError(
                f"Checkpoint --eval-ckpt ditolak (#802): metadata.auto_stopped=True (run berhenti karena auto-stop)."
            )
        if meta.get("phase1_exit_gate_passed") is False:
            raise ValueError(
                f"Checkpoint --eval-ckpt ditolak (#802): metadata.phase1_exit_gate_passed=False (gagal Phase 1 Exit Gate)."
            )
    return ckpt_sha, int(ckpt_step)


def _verify_phase1_lpips_gate_json(
    gate_json_path: Path | str,
    *,
    out_dir: Path,
    expected_step: int,
    expected_mode: Optional[str] = None,
    expected_arm: Optional[str] = None,
    mode: Optional[str] = None,
    arm: Optional[str] = None,
    expected_holdout_slice: Optional[str] = None,
    expected_clean_label_version: Optional[str] = None,
    require_wf35_fresh: bool = False,
    allow_dry_run_mock: bool = False,
    required_ckpt_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Fail-closed verifier for Split-G1 --phase1-lpips-gate-json on --resume/--init-from-phase1-state (lazy torch, 0 LPIPS)."""
    import torch
    from scripts.anime_v3.check_wf35_phase1_lpips_gate import get_script_sha256

    eff_mode = expected_mode if expected_mode is not None else mode
    eff_arm = expected_arm if expected_arm is not None else arm
    if not isinstance(eff_mode, str) or not eff_mode.strip():
        raise ValueError("_verify_phase1_lpips_gate_json membutuhkan expected_mode non-kosong.")
    if not isinstance(eff_arm, str) or not eff_arm.strip():
        raise ValueError("_verify_phase1_lpips_gate_json membutuhkan expected_arm non-kosong.")
    if isinstance(expected_step, bool) or (not isinstance(expected_step, int)) or expected_step < 1:
        raise ValueError(f"_verify_phase1_lpips_gate_json membutuhkan expected_step int >= 1, diterima: {expected_step!r}")

    gp = Path(gate_json_path)
    if not gp.is_file():
        raise FileNotFoundError(f"--phase1-lpips-gate-json tidak ditemukan: {gp}")
    try:
        data = json.loads(gp.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"--phase1-lpips-gate-json bukan JSON valid ({gp}): {exc}") from exc
    if not isinstance(data, Mapping):
        raise ValueError(f"--phase1-lpips-gate-json wajib objek JSON mapping: {gp}")

    got_schema = data.get("schema_version")
    if got_schema != WF35_PHASE1_LPIPS_GATE_SCHEMA:
        raise ValueError(
            f"Resume ditolak fail-closed (--phase1-lpips-gate-json): schema_version={got_schema!r} "
            f"wajib {WF35_PHASE1_LPIPS_GATE_SCHEMA!r}."
        )
    if bool(require_wf35_fresh) and (data.get("require_wf35_fresh") is not True):
        raise ValueError(
            f"Resume ditolak fail-closed (#815): require_wf35_fresh={data.get('require_wf35_fresh')!r} "
            f"wajib True pada jalur v3+fresh."
        )
    raw_mock = data.get("dry_run_mock")
    if not isinstance(raw_mock, bool):
        raise ValueError(
            f"Resume ditolak fail-closed (--phase1-lpips-gate-json): dry_run_mock={raw_mock!r} wajib bool."
        )
    if (not bool(allow_dry_run_mock)) and (raw_mock is not False):
        raise ValueError(
            "Resume ditolak fail-closed (--phase1-lpips-gate-json): hasil gate dengan dry_run_mock=True "
            "dilarang untuk --resume non-mock (#808/B1)."
        )
    raw_dev_dec = data.get("dev_unseen_frames_decoded")
    if isinstance(raw_dev_dec, bool) or (not isinstance(raw_dev_dec, int)) or int(raw_dev_dec) != 0:
        raise ValueError(
            f"Resume ditolak fail-closed (--phase1-lpips-gate-json): dev_unseen_frames_decoded={raw_dev_dec!r} wajib int == 0."
        )
    got_script_sha = _validate_sha256_hex(
        data.get("script_sha256"), field_name="script_sha256", context="phase1_lpips_gate_json"
    )
    expected_script_sha = str(get_script_sha256()).strip().lower()
    if got_script_sha != expected_script_sha:
        raise ValueError(
            f"Resume ditolak fail-closed (--phase1-lpips-gate-json): script_sha256 mismatch "
            f"(gate={got_script_sha}, expected={expected_script_sha})."
        )
    if data.get("passed") is not True:
        raise ValueError(
            f"Resume ditolak fail-closed (--phase1-lpips-gate-json): passed={data.get('passed')!r} wajib True."
        )
    ref_cln_eln = _extract_finite_metric(data, "mean_g_ref_cln_eval_ln", context="phase1_lpips_gate_json")
    auc_ref = _extract_finite_metric(data, "auc_ref_dmg_vs_cln_eln", context="phase1_lpips_gate_json")
    if ref_cln_eln > WF35_PHASE1_LPIPS_MAX_REF_CLN_EVAL_LN:
        raise ValueError(
            f"Resume ditolak fail-closed (--phase1-lpips-gate-json): "
            f"mean_g_ref_cln_eval_ln={ref_cln_eln:.4f} > {WF35_PHASE1_LPIPS_MAX_REF_CLN_EVAL_LN}."
        )
    if auc_ref < WF35_PHASE1_LPIPS_MIN_AUC_REF:
        raise ValueError(
            f"Resume ditolak fail-closed (--phase1-lpips-gate-json): "
            f"auc_ref_dmg_vs_cln_eln={auc_ref:.4f} < {WF35_PHASE1_LPIPS_MIN_AUC_REF}."
        )
    got_man_sha = _validate_sha256_hex(
        data.get("manifest_sha256"), field_name="manifest_sha256", context="phase1_lpips_gate_json"
    )
    man_p = Path(out_dir) / "phase1_holdout_manifest.json"
    if not man_p.is_file():
        raise FileNotFoundError(f"phase1_holdout_manifest.json tidak ditemukan di {out_dir} untuk verifikasi LPIPS gate.")
    man_data = json.loads(man_p.read_text(encoding="utf-8"))
    if not isinstance(man_data, Mapping):
        raise ValueError(f"phase1_holdout_manifest.json tidak valid: {man_p}")
    if man_data.get("schema_version") != WF35_PHASE1_HOLDOUT_MANIFEST_SCHEMA:
        raise ValueError(
            f"Resume ditolak fail-closed (#813): manifest.schema_version={man_data.get('schema_version')!r} "
            f"wajib {WF35_PHASE1_HOLDOUT_MANIFEST_SCHEMA!r}."
        )
    for req_mf in ("mode", "arm", "wf_version", "clean_label_version", "h2_holdout_slice"):
        raw_mf = man_data.get(req_mf)
        if (not isinstance(raw_mf, str)) or (not raw_mf.strip()):
            raise ValueError(
                f"Resume ditolak fail-closed (#813): field wajib manifest.{req_mf!r} hilang/kosong pada {man_p}."
            )
    if str(man_data["mode"]).strip() != eff_mode.strip():
        raise ValueError(
            f"Resume ditolak fail-closed (#813): manifest.mode={man_data['mode']!r} != expected_mode={eff_mode!r}."
        )
    if str(man_data["arm"]).strip() != eff_arm.strip():
        raise ValueError(
            f"Resume ditolak fail-closed (#813): manifest.arm={man_data['arm']!r} != expected_arm={eff_arm!r}."
        )
    man_step = man_data.get("step")
    if isinstance(man_step, bool) or (not isinstance(man_step, int)) or int(man_step) != int(expected_step):
        raise ValueError(
            f"Resume ditolak fail-closed (--phase1-lpips-gate-json): manifest.step={man_step!r} "
            f"wajib sama dengan expected_step={expected_step}."
        )
    if expected_holdout_slice is not None:
        man_slice = str(man_data["h2_holdout_slice"]).strip().lower()
        exp_slice = str(expected_holdout_slice).strip().lower()
        if man_slice != exp_slice:
            raise ValueError(
                f"Resume ditolak fail-closed (#813): manifest.h2_holdout_slice={man_slice!r} "
                f"!= expected_holdout_slice={exp_slice!r}."
            )
    if expected_clean_label_version is not None:
        man_clv = str(man_data["clean_label_version"]).strip().lower()
        exp_clv = str(expected_clean_label_version).strip().lower()
        if man_clv != exp_clv:
            raise ValueError(
                f"Resume ditolak fail-closed (#813): manifest.clean_label_version={man_clv!r} "
                f"!= expected_clean_label_version={exp_clv!r}."
            )
    body_no_sha = {k: v for k, v in man_data.items() if k != "manifest_sha256"}
    recomputed_man_sha = hashlib.sha256(
        json.dumps(body_no_sha, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    stored_man_sha = str(man_data.get("manifest_sha256", "")).strip().lower()
    if stored_man_sha != recomputed_man_sha or got_man_sha != recomputed_man_sha:
        raise ValueError(
            f"Resume ditolak fail-closed (--phase1-lpips-gate-json): manifest_sha256 mismatch "
            f"(gate={got_man_sha}, stored={stored_man_sha}, recomputed={recomputed_man_sha})."
        )
    got_ckpt_sha = _validate_sha256_hex(
        data.get("ckpt_sha256"), field_name="ckpt_sha256", context="phase1_lpips_gate_json"
    )
    matched_cp: Optional[Path] = None
    if required_ckpt_path is not None:
        req_cp = Path(required_ckpt_path)
        if not req_cp.is_file():
            raise ValueError(
                f"Resume ditolak fail-closed (--phase1-lpips-gate-json, #820): required_ckpt_path tidak ditemukan: {req_cp}."
            )
        req_sha = _sha256_file(req_cp).lower()
        if req_sha != got_ckpt_sha:
            raise ValueError(
                f"Resume ditolak fail-closed (--phase1-lpips-gate-json, #820): ckpt_sha256={got_ckpt_sha} "
                f"tidak cocok dengan required_ckpt_path={req_cp.name} (sha={req_sha}); fallback ke checkpoint lain dilarang."
            )
        matched_cp = req_cp
    else:
        cand_ckpts: List[Path] = []
        p1_exit_ema = Path(out_dir) / f"phase1_exit_ema_step{int(expected_step)}.pt"
        if p1_exit_ema.is_file():
            cand_ckpts.append(p1_exit_ema)
        main_ema = Path(out_dir) / f"ema_{eff_mode}_{eff_arm}.pt"
        if main_ema.is_file():
            cand_ckpts.append(main_ema)
        cand_ckpts.extend(sorted(Path(out_dir).glob("ema_ep*.pt")))
        for cp in cand_ckpts:
            if _sha256_file(cp).lower() == got_ckpt_sha:
                matched_cp = cp
                break
        if matched_cp is None:
            raise ValueError(
                f"Resume ditolak fail-closed (--phase1-lpips-gate-json): ckpt_sha256={got_ckpt_sha} "
                f"tidak cocok dengan phase1_exit_ema_step{int(expected_step)}.pt, ema_{eff_mode}_{eff_arm}.pt, "
                f"atau ema_ep*.pt mana pun di {out_dir}."
            )
    ckpt_raw = torch.load(str(matched_cp), map_location="cpu", weights_only=True)
    if not isinstance(ckpt_raw, Mapping):
        raise ValueError(f"Checkpoint EMA tidak valid untuk LPIPS gate: {matched_cp}")
    ckpt_ema_sd = ckpt_raw.get("ema_state_dict")
    if not isinstance(ckpt_ema_sd, Mapping) or len(ckpt_ema_sd) == 0:
        raise ValueError(
            f"Resume ditolak fail-closed (--phase1-lpips-gate-json): ema_state_dict kosong/hilang pada {matched_cp}."
        )
    ckpt_meta = ckpt_raw.get("metadata")
    if not isinstance(ckpt_meta, Mapping):
        raise ValueError(f"Resume ditolak fail-closed (--phase1-lpips-gate-json): metadata hilang pada {matched_cp}.")
    c_step = ckpt_meta.get("step")
    if isinstance(c_step, bool) or (not isinstance(c_step, int)) or int(c_step) != int(expected_step):
        raise ValueError(
            f"Resume ditolak fail-closed (--phase1-lpips-gate-json): metadata.step={c_step!r} pada {matched_cp.name} "
            f"wajib persis {expected_step} (cocok manifest.step)."
        )
    if str(ckpt_meta.get("mode", "")).strip() != eff_mode.strip():
        raise ValueError(
            f"Resume ditolak fail-closed (--phase1-lpips-gate-json): metadata.mode={ckpt_meta.get('mode')!r} "
            f"pada {matched_cp.name} != {eff_mode!r}."
        )
    if str(ckpt_meta.get("arm", "")).strip() != eff_arm.strip():
        raise ValueError(
            f"Resume ditolak fail-closed (--phase1-lpips-gate-json): metadata.arm={ckpt_meta.get('arm')!r} "
            f"pada {matched_cp.name} != {eff_arm!r}."
        )
    return dict(data)


def build_wf32_pregate_proof(
    eval_json_path: Path | str,
    ema_ckpt_path: Path | str,
    out_proof_path: Path | str,
) -> Dict[str, Any]:
    """Hermetic WF #32/#33 pre-gate proof generator (#775, #781, #784): verifies sterile eval JSON gates (1)-(4) & binds SHAs + evaluator SHA."""
    ev_p = Path(eval_json_path).resolve()
    if not ev_p.is_file():
        raise FileNotFoundError(f"Berkas JSON evaluasi steril tidak ditemukan: {ev_p}")
    ev_raw = ev_p.read_bytes()
    ev_sha = hashlib.sha256(ev_raw).hexdigest().lower()
    try:
        ev_data = json.loads(ev_raw.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"JSON evaluasi steril tidak valid ({ev_p}): {exc}") from exc
    if not isinstance(ev_data, Mapping):
        raise ValueError(f"JSON evaluasi steril wajib berupa objek JSON: {ev_p}")

    if ev_data.get("dry_run_mock") is not False:
        raise ValueError(
            f"JSON evaluasi steril ditolak: dry_run_mock={ev_data.get('dry_run_mock')!r} wajib False (bool)."
        )
    ev_dev_dec = ev_data.get("dev_unseen_frames_decoded")
    if isinstance(ev_dev_dec, bool) or (not isinstance(ev_dev_dec, int)) or int(ev_dev_dec) != 0:
        raise ValueError(
            f"JSON evaluasi steril ditolak: dev_unseen_frames_decoded={ev_dev_dec!r} wajib persis 0."
        )
    if ev_data.get("dev_unseen_evaluated") is not False:
        raise ValueError(
            f"JSON evaluasi steril ditolak: dev_unseen_evaluated={ev_data.get('dev_unseen_evaluated')!r} wajib False (bool)."
        )

    ckpt_p = Path(ema_ckpt_path)
    ckpt_sha, ckpt_step = _verify_ema_ckpt_for_pregate(ckpt_p)
    ckpt_is_h2 = _is_h2_checkpoint(ckpt_p)
    ev_ckpt_sha = _validate_sha256_hex(
        ev_data.get("ema_ckpt_sha256"),
        field_name="ema_ckpt_sha256",
        context="JSON evaluasi steril",
    )
    if ev_ckpt_sha != ckpt_sha:
        raise ValueError(
            f"JSON evaluasi steril ditolak: ema_ckpt_sha256 ({ev_ckpt_sha}) != SHA-256 checkpoint EMA ({ckpt_sha})."
        )

    is_wf33_eval = (
        ckpt_is_h2
        or str(ev_data.get("schema_version", "")) == WF33_EVALUATOR_SCHEMA_VERSION
        or ("evaluator_sha256" in ev_data)
    )
    ev_eval_sha: Optional[str] = None
    ev_max_sanity: Optional[float] = None
    wf33_inv: Dict[str, Any] = {}
    if is_wf33_eval:
        if str(ev_data.get("schema_version", "")) != WF33_EVALUATOR_SCHEMA_VERSION:
            raise ValueError(
                f"JSON evaluasi steril WF #33 ditolak (#784/M1): schema_version={ev_data.get('schema_version')!r} "
                f"!= {WF33_EVALUATOR_SCHEMA_VERSION!r} (dilarang downgrade untuk checkpoint H2)."
            )
        ev_eval_sha = _validate_sha256_hex(
            ev_data.get("evaluator_sha256"),
            field_name="evaluator_sha256",
            context="JSON evaluasi steril WF #33",
        )
        expected_eval_sha = _get_expected_evaluator_sha256()
        if ev_eval_sha != expected_eval_sha:
            raise ValueError(
                f"JSON evaluasi steril WF #33 ditolak (#784): evaluator_sha256 ({ev_eval_sha}) != "
                f"scripts.eval_wf32_sterile.get_evaluator_sha256() ({expected_eval_sha})."
            )
        ev_max_sanity = _validate_max_sanity_diff(
            ev_data.get("max_sanity_diff"),
            context="JSON evaluasi steril WF #33",
        )
        wf33_inv = _validate_wf33_sterile_eval_invariants(ev_data, context="JSON evaluasi steril WF #33")

    gate_res = evaluate_wf32_pregate_metrics(ev_data)
    if not bool(gate_res["passed"]):
        raise ValueError(
            f"Pra-gate WF #32/#33 GAGAL — bukti tidak diterbitkan (checks={gate_res['checks']})."
        )

    proof: Dict[str, Any] = {
        "schema_version": (WF33_PREGATE_PROOF_SCHEMA_VERSION if is_wf33_eval else WF32_PREGATE_PROOF_SCHEMA_VERSION),
        "passed": True,
        "dry_run_mock": False,
        "step": int(ckpt_step),
        "ckpt_metadata_step": int(ckpt_step),
        "ema_ckpt_sha256": ckpt_sha,
        "eval_json_path": str(ev_p),
        "eval_json_sha256": ev_sha,
        "dev_unseen_frames_decoded": 0,
        "dev_unseen_evaluated": False,
        "gates": dict(gate_res["checks"]),
        "metrics": dict(gate_res["metrics"]),
    }
    if is_wf33_eval:
        proof["evaluator_schema_version"] = WF33_EVALUATOR_SCHEMA_VERSION
        proof["evaluator_sha256"] = ev_eval_sha
        proof["max_sanity_diff"] = float(ev_max_sanity) if ev_max_sanity is not None else 0.0
        proof.update(wf33_inv)
    _atomic_write_json(Path(out_proof_path), proof)
    return proof


def verify_wf32_pregate_proof(
    proof_json: Optional[Path | str],
    eval_ckpt: Path | str,
) -> Dict[str, Any]:
    """Fail-closed WF #32/#33 pre-gate proof verification before allowing --mode eval_dev on dev_unseen (#771, #775, #778, #781, #784)."""
    if proof_json is None or (not str(proof_json).strip()):
        raise ValueError(
            "Evaluasi dev_unseen ditolak (fail-closed): checkpoint WF #32/#33 pada --mode eval_dev wajib "
            "disertai --pregate-proof-json yang valid."
        )
    p = Path(proof_json)
    if not p.is_file():
        raise FileNotFoundError(f"Berkas --pregate-proof-json tidak ditemukan: {p}")
    ckpt_p = Path(eval_ckpt)
    actual_ckpt_sha, ckpt_meta_step = _verify_ema_ckpt_for_pregate(ckpt_p)
    ckpt_is_h2 = _is_h2_checkpoint(ckpt_p)

    proof_raw = p.read_bytes()
    proof_sha = hashlib.sha256(proof_raw).hexdigest()
    try:
        data = json.loads(proof_raw.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"--pregate-proof-json bukan JSON valid ({p}): {exc}") from exc
    if not isinstance(data, Mapping):
        raise ValueError(f"--pregate-proof-json wajib berupa objek JSON: {p}")

    proof_schema = str(data.get("schema_version", ""))
    if proof_schema not in (WF32_PREGATE_PROOF_SCHEMA_VERSION, WF33_PREGATE_PROOF_SCHEMA_VERSION):
        raise ValueError(
            f"--pregate-proof-json ditolak: schema_version={data.get('schema_version')!r} wajib salah satu dari "
            f"({WF32_PREGATE_PROOF_SCHEMA_VERSION!r}, {WF33_PREGATE_PROOF_SCHEMA_VERSION!r})."
        )
    if data.get("dry_run_mock") is not False:
        raise ValueError(
            f"--pregate-proof-json ditolak: dry_run_mock={data.get('dry_run_mock')!r} wajib eksplisit False (bool)."
        )
    passed_val = data.get("passed")
    if (not isinstance(passed_val, bool)) or (passed_val is not True):
        raise ValueError(f"--pregate-proof-json ditolak: passed={passed_val!r} wajib True (bool).")

    step_val = data.get("step")
    if isinstance(step_val, bool) or (not isinstance(step_val, int)) or int(step_val) != WF32_PREGATE_REQUIRED_STEP:
        raise ValueError(
            f"--pregate-proof-json ditolak: step={step_val!r} wajib persis {WF32_PREGATE_REQUIRED_STEP}."
        )
    meta_step_val = data.get("ckpt_metadata_step")
    if (
        isinstance(meta_step_val, bool)
        or (not isinstance(meta_step_val, int))
        or int(meta_step_val) != ckpt_meta_step
    ):
        raise ValueError(
            f"--pregate-proof-json ditolak: ckpt_metadata_step={meta_step_val!r} != checkpoint metadata.step ({ckpt_meta_step})."
        )

    dev_dec = data.get("dev_unseen_frames_decoded")
    if isinstance(dev_dec, bool) or (not isinstance(dev_dec, int)) or int(dev_dec) != 0:
        raise ValueError(
            f"--pregate-proof-json ditolak: dev_unseen_frames_decoded={dev_dec!r} wajib persis 0."
        )

    dev_eval_flag = data.get("dev_unseen_evaluated")
    if (not isinstance(dev_eval_flag, bool)) or (dev_eval_flag is not False):
        raise ValueError(
            f"--pregate-proof-json ditolak: dev_unseen_evaluated={dev_eval_flag!r} wajib False (bool)."
        )

    exp_sha_norm = _validate_sha256_hex(
        data.get("ema_ckpt_sha256"),
        field_name="ema_ckpt_sha256",
        context="--pregate-proof-json",
    )
    if actual_ckpt_sha != exp_sha_norm:
        raise ValueError(
            f"--pregate-proof-json ditolak: SHA-256 checkpoint EMA tidak cocok "
            f"(disk={actual_ckpt_sha} != proof={exp_sha_norm})."
        )

    # Re-verify bound sterile eval JSON SHA-256, checkpoint binding, evaluator SHA (#784), and gates (1)-(4)
    ev_path_raw = data.get("eval_json_path")
    if not isinstance(ev_path_raw, str) or (not ev_path_raw.strip()):
        raise ValueError("--pregate-proof-json ditolak: eval_json_path wajib ada dan non-kosong.")
    ev_sha_norm = _validate_sha256_hex(
        data.get("eval_json_sha256"),
        field_name="eval_json_sha256",
        context="--pregate-proof-json",
    )
    ev_p = Path(ev_path_raw)
    if not ev_p.is_file():
        raise FileNotFoundError(f"Berkas eval_json_path yang dirujuk pra-gate tidak ditemukan: {ev_p}")
    ev_bytes = ev_p.read_bytes()
    actual_ev_sha = hashlib.sha256(ev_bytes).hexdigest().lower()
    if actual_ev_sha != ev_sha_norm:
        raise ValueError(
            f"--pregate-proof-json ditolak: eval_json_sha256 tidak cocok "
            f"(disk={actual_ev_sha} != proof={ev_sha_norm})."
        )
    try:
        ev_data = json.loads(ev_bytes.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"JSON evaluasi steril tidak valid ({ev_p}): {exc}") from exc
    if not isinstance(ev_data, Mapping):
        raise ValueError(f"JSON evaluasi steril wajib berupa objek JSON: {ev_p}")
    if ev_data.get("dry_run_mock") is not False:
        raise ValueError("JSON evaluasi steril yang dirujuk bukti berasal dari dry_run_mock != False.")
    ev_dev_dec = ev_data.get("dev_unseen_frames_decoded")
    if isinstance(ev_dev_dec, bool) or (not isinstance(ev_dev_dec, int)) or int(ev_dev_dec) != 0:
        raise ValueError("JSON evaluasi steril yang dirujuk bukti memiliki dev_unseen_frames_decoded != 0.")
    if ev_data.get("dev_unseen_evaluated") is not False:
        raise ValueError("JSON evaluasi steril yang dirujuk bukti memiliki dev_unseen_evaluated != False.")
    ev_ckpt_sha = _validate_sha256_hex(
        ev_data.get("ema_ckpt_sha256"),
        field_name="ema_ckpt_sha256",
        context="JSON evaluasi steril",
    )
    if ev_ckpt_sha != actual_ckpt_sha:
        raise ValueError(
            f"--pregate-proof-json ditolak: JSON evaluasi steril terikat ke checkpoint lain "
            f"(eval_json={ev_ckpt_sha} != ckpt={actual_ckpt_sha})."
        )

    is_wf33_contract = (
        ckpt_is_h2
        or proof_schema == WF33_PREGATE_PROOF_SCHEMA_VERSION
        or str(ev_data.get("schema_version", "")) == WF33_EVALUATOR_SCHEMA_VERSION
        or ("evaluator_sha256" in data)
        or ("evaluator_sha256" in ev_data)
    )
    verified_eval_sha: Optional[str] = None
    verified_max_sanity: Optional[float] = None
    if is_wf33_contract:
        if proof_schema != WF33_PREGATE_PROOF_SCHEMA_VERSION:
            raise ValueError(
                f"--pregate-proof-json ditolak (#784/M1): schema_version={proof_schema!r} wajib {WF33_PREGATE_PROOF_SCHEMA_VERSION!r} "
                "untuk evaluasi WF #33 / checkpoint H2."
            )
        if str(data.get("evaluator_schema_version", "")) != WF33_EVALUATOR_SCHEMA_VERSION:
            raise ValueError(
                f"--pregate-proof-json ditolak (#784): evaluator_schema_version={data.get('evaluator_schema_version')!r} "
                f"!= {WF33_EVALUATOR_SCHEMA_VERSION!r}."
            )
        if str(ev_data.get("schema_version", "")) != WF33_EVALUATOR_SCHEMA_VERSION:
            raise ValueError(
                f"JSON evaluasi steril ditolak (#784): schema_version={ev_data.get('schema_version')!r} "
                f"!= {WF33_EVALUATOR_SCHEMA_VERSION!r}."
            )
        proof_eval_sha = _validate_sha256_hex(
            data.get("evaluator_sha256"),
            field_name="evaluator_sha256",
            context="--pregate-proof-json",
        )
        ev_eval_sha = _validate_sha256_hex(
            ev_data.get("evaluator_sha256"),
            field_name="evaluator_sha256",
            context="JSON evaluasi steril",
        )
        expected_eval_sha = _get_expected_evaluator_sha256()
        if proof_eval_sha != ev_eval_sha or proof_eval_sha != expected_eval_sha:
            raise ValueError(
                f"--pregate-proof-json ditolak (#784): evaluator_sha256 mismatch "
                f"(proof={proof_eval_sha}, eval_json={ev_eval_sha}, expected={expected_eval_sha})."
            )
        verified_eval_sha = expected_eval_sha
        proof_msd = _validate_max_sanity_diff(data.get("max_sanity_diff"), context="--pregate-proof-json")
        ev_msd = _validate_max_sanity_diff(ev_data.get("max_sanity_diff"), context="JSON evaluasi steril")
        if abs(proof_msd - ev_msd) > 1e-12:
            raise ValueError(
                f"--pregate-proof-json ditolak (#784): max_sanity_diff proof ({proof_msd}) != eval_json ({ev_msd})."
            )
        verified_max_sanity = ev_msd
        _validate_wf33_sterile_eval_invariants(ev_data, context="JSON evaluasi steril WF #33")
        _validate_wf33_sterile_eval_invariants(data, context="--pregate-proof-json WF #33")

    re_eval = evaluate_wf32_pregate_metrics(ev_data)
    if not bool(re_eval["passed"]):
        raise ValueError(
            f"--pregate-proof-json ditolak: evaluasi ulang gate (1)-(4) pada {ev_p} GAGAL ({re_eval['checks']})."
        )

    out_verified: Dict[str, Any] = {
        "schema_version": proof_schema,
        "proof_path": str(p),
        "proof_sha256": proof_sha,
        "eval_ckpt": str(ckpt_p),
        "ema_ckpt_sha256": actual_ckpt_sha,
        "eval_json_path": str(ev_p),
        "eval_json_sha256": actual_ev_sha,
        "step": int(step_val),
        "ckpt_metadata_step": int(ckpt_meta_step),
        "passed": True,
        "gates": dict(re_eval["checks"]),
        "dev_unseen_frames_decoded": 0,
        "dev_unseen_evaluated": False,
    }
    if is_wf33_contract:
        out_verified["evaluator_schema_version"] = WF33_EVALUATOR_SCHEMA_VERSION
        out_verified["evaluator_sha256"] = verified_eval_sha
        out_verified["max_sanity_diff"] = verified_max_sanity
    return out_verified


def build_or_verify_fullframe_base_cache(
    rows: Sequence[Mapping[str, Any]],
    *,
    cache_dir: Path,
    eval_frames_dir: Optional[Path | str] = None,
    train_fullframe_dir: Optional[Path | str] = None,
    source_png_cache: Optional[Mapping[str, Any]] = None,
    mode: str = "g1_overfit",
    enforce_exact_counts: bool = True,
    backbone_ckpt: Optional[Path] = None,
    crop_size: int = 576,
    device: str = "cpu",
    dry_run_mock: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build (once, local to run out_dir) or fail-closed verify lossless full-frame RIFE base_s10 + clean_mask cache.

    Uses a separate frozen IFNet copy under torch.no_grad(), then deletes it and empties CUDA cache
    BEFORE the training IFNetAnimeV3 model is created.
    """
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    eff_png_cache = (
        dict(source_png_cache)
        if source_png_cache is not None
        else _load_fullframe_source_png_cache(
            rows,
            mode=mode,
            train_fullframe_dir=train_fullframe_dir,
            eval_frames_dir=eval_frames_dir,
            dry_run_mock=dry_run_mock,
            enforce_exact_counts=enforce_exact_counts,
        )
    )
    if (not dry_run_mock) and eff_png_cache is None:
        raise ValueError(
            "--train-fullframe-dir (atau --eval-frames-dir khusus G1) wajib disediakan pada --context-mode fullframe non-mock."
        )

    if backbone_ckpt is not None and Path(backbone_ckpt).is_file():
        backbone_sha = _sha256_file(Path(backbone_ckpt))
    elif not dry_run_mock:
        raise FileNotFoundError("Checkpoint backbone flownet.pkl wajib tersedia untuk membangun fullframe_base_cache.")
    else:
        backbone_sha = f"mock_seed_{int(seed)}"

    cur_code_digest = _code_digest()
    src_man_sha = str(eff_png_cache.get("manifest_sha256", "")) if eff_png_cache is not None else ""
    src_man_schema = (
        str(eff_png_cache.get("schema_version") or eff_png_cache.get("manifest", {}).get("schema_version", ""))
        if eff_png_cache is not None
        else "mock"
    )

    man_p = cdir / "fullframe_base_cache_manifest.json"
    if man_p.is_file():
        return verify_fullframe_base_cache_manifest(
            cdir,
            rows,
            expected_backbone_sha256=backbone_sha,
            crop_size=crop_size,
            dry_run_mock=dry_run_mock,
            expected_code_digest=cur_code_digest,
            expected_source_manifest_sha256=src_man_sha,
            expected_source_manifest_schema=src_man_schema,
            source_png_cache=eff_png_cache,
        )

    import torch
    from model.IFNet_AnimeV3 import _sync_warplayer_device, load_backbone_weights_strict
    from model.IFNet_HDv3 import IFNet
    from scripts.anime_v3.splits_and_teacher import compute_clean_mask_halfres

    eff_dev = "cpu" if dry_run_mock else str(device)
    mock_hw = max(128, int(crop_size) + 64)
    if mock_hw % 2 != 0:
        mock_hw += 1

    frozen_base = None
    try:
        torch.manual_seed(int(seed))
        frozen_base = IFNet().to(eff_dev).eval()
        if backbone_ckpt is not None and Path(backbone_ckpt).is_file():
            load_backbone_weights_strict(frozen_base, Path(backbone_ckpt))
        for p in frozen_base.parameters():
            p.requires_grad = False
        _sync_warplayer_device(eff_dev)

        entries: Dict[str, Any] = {}
        seen_tids: set[str] = set()
        for idx, r in enumerate(rows):
            tid = str(r.get("triplet_id", f"mock_{idx}")).strip()
            if tid in seen_tids:
                continue
            seen_tids.add(tid)
            a_u8, b_u8, c_u8 = _load_fullframe_triplet_u8_for_train(
                r,
                eval_png_cache=eff_png_cache,
                dry_run_mock=dry_run_mock,
                mock_hw=mock_hw,
                verify_sha=True,
            )
            hw = (int(a_u8.shape[0]), int(a_u8.shape[1]))
            sy, sx = _g1_train_crop_slices(r, hw, int(crop_size), dry_run_mock=dry_run_mock)
            y0, x0 = int(sy.start), int(sx.start)
            ch, cw = int(sy.stop - sy.start), int(sx.stop - sx.start)

            a_f = a_u8.astype(np.float32) / 255.0
            b_f = b_u8.astype(np.float32) / 255.0
            c_f = c_u8.astype(np.float32) / 255.0

            a_t = torch.from_numpy(np.ascontiguousarray(a_f.transpose(2, 0, 1), dtype=np.float32)).unsqueeze(0).to(eff_dev)
            c_t = torch.from_numpy(np.ascontiguousarray(c_f.transpose(2, 0, 1), dtype=np.float32)).unsqueeze(0).to(eff_dev)
            a_pad, oh, ow = _pad_hw_to_multiple(a_t, mult=128)
            c_pad, _, _ = _pad_hw_to_multiple(c_t, mult=128)
            x_pad = torch.cat([a_pad, c_pad], dim=1)
            with torch.no_grad():
                _, _, merged = frozen_base(x_pad, timestep=0.5, scale_list=[16, 8, 4, 2, 1])
                base_full = (
                    merged[4][0, :, :oh, :ow]
                    .clamp(0.0, 1.0)
                    .detach()
                    .cpu()
                    .numpy()
                    .transpose(1, 2, 0)
                    .astype(np.float32)
                )
            del a_t, c_t, a_pad, c_pad, x_pad, merged

            base_crop_hwc = np.ascontiguousarray(base_full[sy, sx], dtype=np.float32)
            gt_crop_hwc = np.ascontiguousarray(b_f[sy, sx], dtype=np.float32)
            clean_mask_u8 = np.ascontiguousarray(
                compute_clean_mask_halfres(base_crop_hwc, gt_crop_hwc), dtype=np.uint8
            )
            base_s10_u8 = np.ascontiguousarray(
                np.clip(np.round(base_crop_hwc * 255.0), 0.0, 255.0).astype(np.uint8).transpose(2, 0, 1)
            )
            rel_name = f"{_safe_cache_stem(tid)}.npz"
            dest_p = _atomic_save_npz_lossless(
                cdir / rel_name,
                base_s10_u8=base_s10_u8,
                clean_mask_u8=clean_mask_u8,
                inner_box=np.asarray([x0, y0, ch, cw], dtype=np.int64),
            )
            entries[tid] = {
                "rel_path": rel_name,
                "sha256": _sha256_file(dest_p),
                "hw": [int(hw[0]), int(hw[1])],
                "inner_box": [int(x0), int(y0), int(ch), int(cw)],
                "source_png_sha256": _extract_source_png_sha_triplet(tid, eff_png_cache),
            }

        manifest = {
            "schema_version": FULLFRAME_BASE_CACHE_SCHEMA_VERSION,
            "code_digest": cur_code_digest,
            "backbone_sha256": str(backbone_sha),
            "source_manifest_schema": src_man_schema,
            "source_manifest_sha256": src_man_sha,
            "crop_size": int(crop_size),
            "dry_run_mock": bool(dry_run_mock),
            "n_entries": len(entries),
            "entries": entries,
        }
        _atomic_write_json(man_p, manifest)
        return verify_fullframe_base_cache_manifest(
            cdir,
            rows,
            expected_backbone_sha256=backbone_sha,
            crop_size=crop_size,
            dry_run_mock=dry_run_mock,
            expected_code_digest=cur_code_digest,
            expected_source_manifest_sha256=src_man_sha,
            expected_source_manifest_schema=src_man_schema,
            source_png_cache=eff_png_cache,
        )
    finally:
        if frozen_base is not None:
            del frozen_base
        gc.collect()
        if eff_dev.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()


def apply_fullframe_crop_augmentation(
    img0_full: np.ndarray,
    img1_full: np.ndarray,
    gt_full: np.ndarray,
    *,
    inner_box: Tuple[int, int, int, int],
    inner_targets: Mapping[str, np.ndarray],
    hflip: bool = False,
    vflip: bool = False,
    time_reverse: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, int, int, int], Dict[str, np.ndarray]]:
    """Apply hflip/vflip/time_reverse to raw full-frame (3,H,W) BEFORE padding/crop, mirroring (x0,y0) & inner targets.

    - `hflip`: flip width axis of full-frames, `x0' = W - (x0 + cw)`, flip inner targets + negate flow dx.
    - `vflip`: flip height axis of full-frames, `y0' = H - (y0 + ch)`, flip inner targets + negate flow dy.
    - `time_reverse`: swap `img0_full <-> img1_full`, swap teacher_flow t0<->t1, valid_ba<->valid_bc, vis ch0<->ch1.
    """
    _, h_full, w_full = img0_full.shape
    x0, y0, ch, cw = int(inner_box[0]), int(inner_box[1]), int(inner_box[2]), int(inner_box[3])
    f0 = np.ascontiguousarray(img0_full, dtype=np.float32)
    f1 = np.ascontiguousarray(img1_full, dtype=np.float32)
    fg = np.ascontiguousarray(gt_full, dtype=np.float32)

    if hflip:
        f0 = np.ascontiguousarray(f0[:, :, ::-1])
        f1 = np.ascontiguousarray(f1[:, :, ::-1])
        fg = np.ascontiguousarray(fg[:, :, ::-1])
        x0 = int(w_full) - (x0 + cw)
    if vflip:
        f0 = np.ascontiguousarray(f0[:, ::-1, :])
        f1 = np.ascontiguousarray(f1[:, ::-1, :])
        fg = np.ascontiguousarray(fg[:, ::-1, :])
        y0 = int(h_full) - (y0 + ch)
    if time_reverse:
        f0, f1 = f1, f0

    if x0 < 0 or y0 < 0 or (x0 + cw) > int(w_full) or (y0 + ch) > int(h_full):
        raise ValueError(
            f"Koordinat inner_box hasil augmentasi di luar frame ({h_full},{w_full}): {(x0, y0, ch, cw)}"
        )

    gt_crop = np.ascontiguousarray(fg[:, y0 : y0 + ch, x0 : x0 + cw], dtype=np.float32)
    aug_inner = apply_anime_v3_augmentation(
        dict(inner_targets),
        hflip=bool(hflip),
        vflip=bool(vflip),
        time_reverse=bool(time_reverse),
    )
    return f0, f1, gt_crop, (x0, y0, ch, cw), aug_inner


def _align_halfres_teacher_maps(
    maps: Mapping[str, np.ndarray],
    target_hh: int,
    target_hw: int,
) -> Dict[str, np.ndarray]:
    """Align half-res teacher arrays (C, sh, sw) to inner-crop half-res (target_hh, target_hw)."""
    out: Dict[str, np.ndarray] = {}
    th, tw = int(target_hh), int(target_hw)
    for k, arr in maps.items():
        sh, sw = int(arr.shape[1]), int(arr.shape[2])
        if (sh, sw) == (th, tw):
            out[k] = np.ascontiguousarray(arr, dtype=np.float32)
        elif sh >= th and sw >= tw:
            # Matches _g1_train_crop_slices center offset on even grid
            hy0 = ((sh * 2 - th * 2) // 2) // 2
            hx0 = ((sw * 2 - tw * 2) // 2) // 2
            out[k] = np.ascontiguousarray(arr[:, hy0 : hy0 + th, hx0 : hx0 + tw], dtype=np.float32)
        elif k in ("teacher_flow_t0", "teacher_flow_t1"):
            sx = float(tw) / float(max(1, sw))
            sy = float(th) / float(max(1, sh))
            u = cv2.resize(arr[0].astype(np.float32), (tw, th), interpolation=cv2.INTER_LINEAR) * sx
            v = cv2.resize(arr[1].astype(np.float32), (tw, th), interpolation=cv2.INTER_LINEAR) * sy
            out[k] = np.stack([u, v], axis=0).astype(np.float32)
        else:
            chans = [
                cv2.resize(arr[c].astype(np.float32), (tw, th), interpolation=cv2.INTER_NEAREST)
                for c in range(arr.shape[0])
            ]
            out[k] = np.stack(chans, axis=0).astype(np.float32)
    return out


class AnimeV3FullframeCropDataset:
    """Top-level picklable full-frame M4 dataset (uint8 RAM cache ONLY when len(rows) <= 64)."""

    def __init__(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        eval_frames_dir: Optional[Path | str] = None,
        train_fullframe_dir: Optional[Path | str] = None,
        source_png_cache: Optional[Mapping[str, Any]] = None,
        base_cache_dir: Optional[Path | str] = None,
        base_cache_manifest: Optional[Mapping[str, Any]] = None,
        teacher_manifest: Optional[Mapping[str, Any]] = None,
        teacher_shards_root: Optional[Path | str],
        crop_size: int,
        augment: bool,
        seed: int,
        dry_run_mock: bool,
        epoch: int = 0,
        mode: str = "g1_overfit",
        enforce_exact_counts: bool = False,
        mixed_crop_ratio: float = 0.0,
    ) -> None:
        self.rows = [dict(r) for r in rows]
        self.eval_frames_dir = Path(eval_frames_dir) if eval_frames_dir is not None else None
        self.train_fullframe_dir = Path(train_fullframe_dir) if train_fullframe_dir is not None else None
        if source_png_cache is not None:
            self.eval_png_cache: Optional[Dict[str, Any]] = dict(source_png_cache)
        elif self.train_fullframe_dir is not None:
            self.eval_png_cache = _load_fullframe_source_png_cache(
                self.rows,
                mode=mode,
                train_fullframe_dir=self.train_fullframe_dir,
                eval_frames_dir=self.eval_frames_dir,
                dry_run_mock=dry_run_mock,
                enforce_exact_counts=enforce_exact_counts,
            )
        elif self.eval_frames_dir is not None:
            self.eval_png_cache = _load_eval_frames_png_manifest(self.eval_frames_dir)
        else:
            self.eval_png_cache = None
        self.base_cache_dir = Path(base_cache_dir) if base_cache_dir is not None else None
        self.base_cache_manifest = dict(base_cache_manifest) if base_cache_manifest is not None else None
        self.teacher_manifest = dict(teacher_manifest) if teacher_manifest is not None else None
        self.teacher_shards_root = Path(teacher_shards_root) if teacher_shards_root is not None else None
        self.crop_size = int(crop_size)
        self.augment = bool(augment)
        self.seed = int(seed)
        self.dry_run_mock = bool(dry_run_mock)
        self.epoch = int(epoch)
        self.mixed_crop_ratio = float(mixed_crop_ratio)
        self._crop_mode_by_idx: Dict[int, bool] = {}
        self.mock_hw = max(128, int(crop_size) + 64)
        if self.mock_hw % 2 != 0:
            self.mock_hw += 1
        self._use_ram_cache: bool = len(self.rows) <= FULLFRAME_RAM_CACHE_MAX_ROWS
        self._ram_frames_u8: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._ram_base_u8: Dict[int, Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int]]] = {}

    def __getstate__(self) -> Dict[str, Any]:
        st = dict(self.__dict__)
        st["_ram_frames_u8"] = {}
        st["_ram_base_u8"] = {}
        return st

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def set_crop_mode_schedule(self, crop_mode_by_idx: Optional[Mapping[int, bool]]) -> None:
        """Assign per-index random-crop flags for stratified 2+2 effective-batch pairing."""
        self._crop_mode_by_idx = {int(k): bool(v) for k, v in crop_mode_by_idx.items()} if crop_mode_by_idx else {}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        import torch

        r = self.rows[idx]
        tid = str(r.get("triplet_id", f"mock_{idx}")).strip()
        rng = np.random.default_rng((self.seed + self.epoch * 1000003 + idx * 9973) & 0xFFFFFFFF)

        # 1) Load full-frame (A, B, C) uint8 (RAM cache ONLY when len(rows) <= 64; single-read SHA-RAM per disk load)
        if self._use_ram_cache and idx in self._ram_frames_u8:
            a_u8, b_u8, c_u8 = self._ram_frames_u8[idx]
        else:
            a_u8, b_u8, c_u8 = _load_fullframe_triplet_u8_for_train(
                r,
                eval_png_cache=self.eval_png_cache,
                dry_run_mock=self.dry_run_mock,
                mock_hw=self.mock_hw,
                verify_sha=True,
            )
            if self._use_ram_cache:
                self._ram_frames_u8[idx] = (a_u8, b_u8, c_u8)

        # 2) Load frozen full-frame RIFE base_s10_u8 + canonical clean_mask_u8 + inner_box (or compute inner_box directly in H2 on-the-fly mode; C2)
        if self.base_cache_manifest is None or self.base_cache_dir is None or (not self.base_cache_manifest.get("entries")):
            sy_c, sx_c = _g1_train_crop_slices(
                r,
                (int(a_u8.shape[0]), int(a_u8.shape[1])),
                self.crop_size,
                dry_run_mock=self.dry_run_mock,
            )
            inner_box = (
                int(sx_c.start),
                int(sy_c.start),
                int(sy_c.stop - sy_c.start),
                int(sx_c.stop - sx_c.start),
            )
            base_s10_u8 = np.zeros((3, int(inner_box[2]), int(inner_box[3])), dtype=np.uint8)
            clean_mask_u8 = np.ones((1, max(2, int(inner_box[2]) // 2), max(2, int(inner_box[3]) // 2)), dtype=np.uint8)
        elif self._use_ram_cache and idx in self._ram_base_u8:
            base_s10_u8, clean_mask_u8, inner_box = self._ram_base_u8[idx]
        else:
            ent = self.base_cache_manifest["entries"][tid]
            npz_p = self.base_cache_dir / _validate_relative_posix_path(str(ent["rel_path"]), context=f"ds_ff:{tid}")
            base_s10_u8, clean_mask_u8, inner_box = _read_and_validate_base_cache_npz(
                npz_p,
                expected_sha256=str(ent.get("sha256", "")),
                expected_inner_box=ent["inner_box"],
                tid=tid,
            )
            if self._use_ram_cache:
                self._ram_base_u8[idx] = (base_s10_u8, clean_mask_u8, inner_box)

        x0, y0, ch, cw = inner_box
        hh, hw_half = max(2, ch // 2), max(2, cw // 2)

        img0_full = np.ascontiguousarray((a_u8.astype(np.float32) / 255.0).transpose(2, 0, 1), dtype=np.float32)
        gt_full = np.ascontiguousarray((b_u8.astype(np.float32) / 255.0).transpose(2, 0, 1), dtype=np.float32)
        img1_full = np.ascontiguousarray((c_u8.astype(np.float32) / 255.0).transpose(2, 0, 1), dtype=np.float32)

        emit_mixed_flags = (self.mixed_crop_ratio > 0.0) or bool(self._crop_mode_by_idx)
        if idx in self._crop_mode_by_idx:
            is_random_crop = bool(self._crop_mode_by_idx[idx])
        elif self.mixed_crop_ratio > 0.0:
            is_random_crop = bool(rng.random() < self.mixed_crop_ratio)
        else:
            is_random_crop = False

        if is_random_crop:
            full_h, full_w = int(a_u8.shape[0]), int(a_u8.shape[1])
            max_rx0 = max(0, full_w - int(cw))
            max_ry0 = max(0, full_h - int(ch))
            rx0 = int(rng.integers(0, max_rx0 + 1)) if max_rx0 > 0 else 0
            ry0 = int(rng.integers(0, max_ry0 + 1)) if max_ry0 > 0 else 0
            # Keep even origin for half-res alignment
            rx0 = rx0 - (rx0 % 2)
            ry0 = ry0 - (ry0 % 2)
            inner_box = (rx0, ry0, int(ch), int(cw))
            # Unconditional has_teacher=False on ALL random crops (even if overlapping original inner_box)
            inner_targets: Dict[str, np.ndarray] = {
                "base_s10": np.ascontiguousarray(base_s10_u8.astype(np.float32) / 255.0, dtype=np.float32),
                "clean_mask": np.ones((1, hh, hw_half), dtype=np.float32),
                "teacher_flow_t0": np.zeros((2, hh, hw_half), dtype=np.float32),
                "teacher_flow_t1": np.zeros((2, hh, hw_half), dtype=np.float32),
                "valid_ba": np.zeros((1, hh, hw_half), dtype=np.float32),
                "valid_bc": np.zeros((1, hh, hw_half), dtype=np.float32),
                "vis_target": np.zeros((2, hh, hw_half), dtype=np.float32),
                "vis_valid": np.zeros((2, hh, hw_half), dtype=np.float32),
            }
            has_teacher_flag = False
        else:
            inner_targets = {
                "base_s10": np.ascontiguousarray(base_s10_u8.astype(np.float32) / 255.0, dtype=np.float32),
                "clean_mask": np.ascontiguousarray(clean_mask_u8.astype(np.float32), dtype=np.float32),
            }

            # 3) Load teacher flow/valid/vis from teacher shards (NEVER overwrite fullframe base_s10/clean_mask!)
            if not self.dry_run_mock:
                if self.teacher_manifest is None or self.teacher_shards_root is None:
                    raise ValueError(
                        f"Teacher shard manifest wajib disediakan pada mode non-mock untuk triplet '{tid}' (fail-closed B1/B2)."
                    )
                if tid not in self.teacher_manifest.get("triplet_index", {}):
                    raise ValueError(
                        f"Triplet '{tid}' tidak ditemukan pada teacher_shards_manifest (fail-closed B2)."
                    )

            if (
                self.teacher_manifest is not None
                and self.teacher_shards_root is not None
                and tid in self.teacher_manifest.get("triplet_index", {})
            ):
                ts = load_teacher_shard_sample(self.teacher_manifest, tid, shards_root=self.teacher_shards_root)
                raw_tmaps = {
                    tk: ts[tk].astype(np.float32)
                    for tk in ("teacher_flow_t0", "teacher_flow_t1", "valid_ba", "valid_bc", "vis_target", "vis_valid")
                }
                inner_targets.update(_align_halfres_teacher_maps(raw_tmaps, hh, hw_half))
            else:
                inner_targets["teacher_flow_t0"] = rng.normal(0.0, 1.0, size=(2, hh, hw_half)).astype(np.float32)
                inner_targets["teacher_flow_t1"] = rng.normal(0.0, 1.0, size=(2, hh, hw_half)).astype(np.float32)
                inner_targets["valid_ba"] = (rng.uniform(0.0, 1.0, size=(1, hh, hw_half)) > 0.3).astype(np.float32)
                inner_targets["valid_bc"] = (rng.uniform(0.0, 1.0, size=(1, hh, hw_half)) > 0.3).astype(np.float32)
                inner_targets["vis_target"] = (rng.uniform(0.0, 1.0, size=(2, hh, hw_half)) > 0.5).astype(np.float32)
                inner_targets["vis_valid"] = (rng.uniform(0.0, 1.0, size=(2, hh, hw_half)) > 0.2).astype(np.float32)
            has_teacher_flag = True

        # 4) Augment on raw fullframe BEFORE padding/crop if augment=True
        if self.augment:
            hflip = bool(rng.random() < 0.5)
            vflip = bool(rng.random() < 0.5)
            time_reverse = bool(rng.random() < 0.5)
        else:
            hflip = False
            vflip = False
            time_reverse = False

        f0, f1, gt_crop, aug_box, aug_inner = apply_fullframe_crop_augmentation(
            img0_full,
            img1_full,
            gt_full,
            inner_box=inner_box,
            inner_targets=inner_targets,
            hflip=hflip,
            vflip=vflip,
            time_reverse=time_reverse,
        )
        out_tensors: Dict[str, Any] = {
            "img0": torch.from_numpy(np.ascontiguousarray(f0, dtype=np.float32)),
            "img1": torch.from_numpy(np.ascontiguousarray(f1, dtype=np.float32)),
            "gt": torch.from_numpy(np.ascontiguousarray(gt_crop, dtype=np.float32)),
            "inner_box": torch.tensor(list(aug_box), dtype=torch.int64),
        }
        for k, v in aug_inner.items():
            out_tensors[k] = torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32))
        if emit_mixed_flags:
            out_tensors["has_teacher"] = torch.tensor(1 if has_teacher_flag else 0, dtype=torch.uint8)
            out_tensors["is_random_crop"] = torch.tensor(1 if is_random_crop else 0, dtype=torch.uint8)
        return out_tensors


def build_stratified_mixed_crop_schedule(
    perm_indices: Sequence[int],
    *,
    effective_batch: int,
    mixed_crop_ratio: float,
    seed: int,
    epoch: int,
) -> Dict[int, bool]:
    """Build deterministic stratified pairing schedule (e.g. 2 damage-centered + 2 random per B=4 batch)."""
    b_eff = max(1, int(effective_batch))
    ratio = max(0.0, min(1.0, float(mixed_crop_ratio)))
    n_rand = int(round(float(b_eff) * ratio))
    if ratio > 0.0 and ratio < 1.0 and b_eff >= 2:
        # Ensure every effective batch has at least 1 damage-centered (has_teacher=True) AND 1 random crop
        n_rand = max(1, min(b_eff - 1, n_rand))
    rng = np.random.default_rng((int(seed) + int(epoch) * 100003 + 3307) & 0xFFFFFFFF)
    schedule: Dict[int, bool] = {}
    n_total = len(perm_indices)
    for start in range(0, n_total, b_eff):
        chunk = list(perm_indices[start : start + b_eff])
        k_rand = min(len(chunk), n_rand)
        if len(chunk) >= 2 and ratio > 0.0 and ratio < 1.0:
            k_rand = max(1, min(len(chunk) - 1, k_rand))
        if len(chunk) == 4 and k_rand == 2:
            # Interleave 1+1 per microbatch=2 so clean_mask ratio stays balanced across microbatches (M3)
            start_rand = bool(rng.random() < 0.5)
            flags = [start_rand, not start_rand, start_rand, not start_rand]
            for idx_val, flg in zip(chunk, flags):
                schedule[int(idx_val)] = bool(flg)
        else:
            flags = [True] * k_rand + [False] * (len(chunk) - k_rand)
            perm_pos = rng.permutation(len(chunk)).tolist()
            for idx_val, pos in zip(chunk, perm_pos):
                schedule[int(idx_val)] = bool(flags[int(pos)])
    return schedule


def _build_torch_dataset(
    rows: Sequence[Mapping[str, Any]],
    *,
    patch_root: Path,
    teacher_manifest: Optional[Mapping[str, Any]],
    teacher_shards_root: Optional[Path],
    crop_size: int,
    augment: bool,
    seed: int,
    dry_run_mock: bool,
    epoch: int = 0,
) -> AnimeV3TorchDataset:
    return AnimeV3TorchDataset(
        rows,
        patch_root=patch_root,
        teacher_manifest=teacher_manifest,
        teacher_shards_root=teacher_shards_root,
        crop_size=crop_size,
        augment=augment,
        seed=seed,
        dry_run_mock=dry_run_mock,
        epoch=epoch,
    )


def _serialize_np_rng_state(st: Tuple[Any, ...]) -> Dict[str, Any]:
    """Convert np.random.get_state() tuple to pure Python primitives (torch.load weights_only=True safe)."""
    return {
        "algo": str(st[0]),
        "keys": [int(x) for x in st[1].tolist()],
        "pos": int(st[2]),
        "has_gauss": int(st[3]),
        "cached_gaussian": float(st[4]),
    }


def _restore_np_rng_state(raw: Mapping[str, Any]) -> None:
    """Restore np.random global state from serialized primitive dict."""
    np.random.set_state(
        (
            str(raw["algo"]),
            np.asarray(raw["keys"], dtype=np.uint32),
            int(raw["pos"]),
            int(raw["has_gauss"]),
            float(raw["cached_gaussian"]),
        )
    )


def _atomic_save_train_state(
    state_path: Path,
    *,
    signature: Mapping[str, Any],
    model: Any,
    ema_sd: Mapping[str, Any],
    optimizer: Any,
    scaler: Any,
    step: int,
    epoch: int,
    sampler_cursor: int,
    loss_history: Sequence[float],
    loss_component_history: Sequence[Mapping[str, float]] = (),
    extra_state: Optional[Mapping[str, Any]] = None,
    exclusive: bool = False,
) -> Path:
    """Atomically save portable resume state (`weights_only=True` compatible)."""
    import torch

    dest = Path(state_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "signature": dict(signature),
        "step": int(step),
        "epoch": int(epoch),
        "sampler_cursor": int(sampler_cursor),
        "loss_history": [float(x) for x in loss_history],
        "loss_component_history": [
            {str(k): float(v) for k, v in row.items()} for row in loss_component_history
        ],
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "ema_state_dict": {k: v.detach().cpu() for k, v in ema_sd.items()},
        "optimizer_state_dict": (optimizer.state_dict() if optimizer is not None else {}),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else {},
        "torch_cpu_rng": torch.get_rng_state(),
        "torch_cuda_rng": (torch.cuda.get_rng_state() if torch.cuda.is_available() else None),
        "py_random_state": random.getstate(),
        "np_random_state": _serialize_np_rng_state(np.random.get_state()),
    }
    if extra_state:
        for ek, ev in extra_state.items():
            if ek not in payload:
                payload[str(ek)] = ev
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
    tmp_p = Path(tmp_name)
    try:
        os.close(fd)
        torch.save(payload, str(tmp_p))
        if exclusive:
            os.link(str(tmp_p), str(dest))
        else:
            os.replace(str(tmp_p), str(dest))
    finally:
        if tmp_p.exists():
            tmp_p.unlink(missing_ok=True)
    return dest


def _load_and_validate_train_state(
    state_path: Path,
    *,
    expected_signature: Mapping[str, Any],
) -> Dict[str, Any]:
    """Fail-closed validation of portable resume state (allows path/GPU/microbatch changes, rejects recipe/digest drift)."""
    import torch

    p = Path(state_path)
    if not p.is_file():
        raise FileNotFoundError(f"State resume tidak ditemukan: {p}")
    raw = torch.load(str(p), map_location="cpu", weights_only=True)
    if not isinstance(raw, Mapping) or not isinstance(raw.get("signature"), Mapping):
        raise ValueError(f"Format last_state.pt tidak valid: {p}")
    got_sig = dict(raw["signature"])
    exp_sig = dict(expected_signature)
    for k, ev in exp_sig.items():
        if k not in got_sig:
            raise ValueError(f"Resume signature mismatch pada '{k}': kunci hilang pada checkpoint lama != {ev!r}")
        gv = got_sig.get(k)
        if isinstance(ev, float):
            if (
                (not isinstance(gv, (int, float)))
                or isinstance(gv, bool)
                or (not math.isfinite(float(gv)))
                or (not math.isfinite(float(ev)))
                or abs(float(gv) - ev) > 1e-12
            ):
                raise ValueError(f"Resume signature mismatch pada '{k}': {gv!r} != {ev!r}")
        else:
            if gv != ev:
                raise ValueError(f"Resume signature mismatch pada '{k}': {gv!r} != {ev!r}")
    extra_keys = sorted(set(got_sig.keys()) - set(exp_sig.keys()))
    if extra_keys:
        raise ValueError(
            f"Resume signature key mismatch (simetris): kunci ekstra tak terduga pada checkpoint: {extra_keys}."
        )
    return dict(raw)


def _load_and_validate_phase1_init_state(
    state_path: Path,
    *,
    expected_signature: Mapping[str, Any],
    allowed_diff_keys: frozenset = WF36_INIT_PHASE1_ALLOWED_SIG_DIFF_KEYS,
) -> Dict[str, Any]:
    """Fail-closed validation of Phase-1 immutable state for --init-from-phase1-state (allows ONLY registered Phase-2 diffs)."""
    import torch

    p = Path(state_path)
    if not p.is_file():
        raise FileNotFoundError(f"State Phase-1 immutable tidak ditemukan: {p}")
    raw = torch.load(str(p), map_location="cpu", weights_only=True)
    if not isinstance(raw, Mapping) or not isinstance(raw.get("signature"), Mapping):
        raise ValueError(f"Format phase1_exit_state tidak valid: {p}")
    got_sig = dict(raw["signature"])
    exp_sig = dict(expected_signature)
    all_keys = sorted(set(got_sig.keys()) | set(exp_sig.keys()))
    for k in all_keys:
        if k in allowed_diff_keys:
            continue
        if k not in got_sig:
            raise ValueError(f"--init-from-phase1-state signature mismatch pada '{k}': hilang di state Phase-1 != {exp_sig[k]!r}")
        if k not in exp_sig:
            raise ValueError(f"--init-from-phase1-state signature mismatch pada '{k}': ekstra di state Phase-1 ({got_sig[k]!r})")
        ev = exp_sig[k]
        gv = got_sig[k]
        if isinstance(ev, float):
            if (
                (not isinstance(gv, (int, float)))
                or isinstance(gv, bool)
                or (not math.isfinite(float(gv)))
                or (not math.isfinite(float(ev)))
                or abs(float(gv) - ev) > 1e-12
            ):
                raise ValueError(f"--init-from-phase1-state signature mismatch pada '{k}': {gv!r} != {ev!r}")
        else:
            if gv != ev:
                raise ValueError(f"--init-from-phase1-state signature mismatch pada '{k}': {gv!r} != {ev!r}")
    return dict(raw)


def _state_dict_prefix_sha256(sd: Mapping[str, Any], prefix: str = "damage_gate.") -> str:
    """Deterministic SHA-256 over all tensors in a state_dict matching prefix (fail-closed if empty)."""
    keys = sorted(k for k in sd.keys() if str(k).startswith(prefix))
    if not keys:
        raise ValueError(f"Tidak ada tensor dengan prefix {prefix!r} pada state_dict.")
    h = hashlib.sha256()
    for k in keys:
        t = sd[k].detach().cpu().contiguous()
        h.update(str(k).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def _update_ema(
    ema_sd: Dict[str, Any],
    model: Any,
    decay: float = LOCKED_EMA_DECAY,
    *,
    skip_prefixes: Tuple[str, ...] = (),
) -> None:
    """Update EMA weights in-place on model's current device (0 GPU->CPU copy per step; optional skip_prefixes)."""
    import torch

    with torch.no_grad():
        for k, v in model.state_dict().items():
            if skip_prefixes and any(str(k).startswith(pref) for pref in skip_prefixes):
                continue
            v_det = v.detach()
            if k in ema_sd and v_det.is_floating_point():
                if ema_sd[k].device != v_det.device:
                    ema_sd[k] = ema_sd[k].to(device=v_det.device)
                ema_sd[k].mul_(float(decay)).add_(v_det, alpha=(1.0 - float(decay)))
            else:
                ema_sd[k] = v_det.clone()


def _snap_ema_prefixes(
    ema_sd: Dict[str, Any],
    model: Any,
    *,
    prefixes: Tuple[str, ...] = ("damage_gate.",),
) -> int:
    """Directly snap model weights into ema_sd for matching key prefixes (eliminates EMA lag at Phase 1->2)."""
    import torch

    snapped = 0
    with torch.no_grad():
        for k, v in model.state_dict().items():
            if any(str(k).startswith(pref) for pref in prefixes):
                target_dev = ema_sd[k].device if k in ema_sd else v.device
                ema_sd[k] = v.detach().to(device=target_dev).clone()
                snapped += 1
    return snapped


# --------------------------------------------------------------------------- WF #33 H2 Helpers (Lazy Torch)


def _state_dict_sha256(module: Any) -> str:
    """Deterministic SHA-256 over all tensors in module.state_dict()."""
    h = hashlib.sha256()
    sd = module.state_dict()
    for k in sorted(sd.keys()):
        t = sd[k].detach().cpu().contiguous()
        h.update(str(k).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def _build_h2_model(
    build_fn: Callable[..., Any],
    *,
    backbone_ckpt_path: Optional[Path],
    device: str,
    h2_cfg: Mapping[str, Any],
) -> Any:
    """Build H2 model with opt-in WF #34 v2 kwargs (preserves exact WF #33 v1 call signature when v1 default)."""
    kw: Dict[str, Any] = {
        "backbone_ckpt_path": backbone_ckpt_path,
        "device": device,
        "enable_gated_residual_flow": True,
        "gate_base_ch": int(h2_cfg["gate_base_ch"]),
        "twin_grad_ckpt": bool(h2_cfg["twin_grad_ckpt"]),
    }
    gav = str(h2_cfg.get("gate_arch_version", WF34_DEFAULT_GATE_ARCH_VERSION)).strip().lower()
    gdrop = float(h2_cfg.get("gate_dropout", WF34_DEFAULT_GATE_DROPOUT_V1))
    if gav != "v1" or gdrop > 0.0:
        kw["gate_arch_version"] = gav
        kw["detach_gate_in_flow"] = bool(gav == "v2")
        kw["gate_dropout"] = float(gdrop)
    if bool(h2_cfg.get("enable_gated_twin_mask", False)):
        kw["enable_gated_twin_mask"] = True
    return build_fn(**kw)


def _call_h2_mask_reg(
    aux: Mapping[str, Any],
    masks_v2: Mapping[str, Any],
    h2_cfg: Mapping[str, Any],
) -> Optional[Any]:
    """Optional WF #36 Phase-2 mask clean L2+TV regularizer (lazy import from losses_v3; None when disabled)."""
    w_mreg = float(h2_cfg.get("w_mask_clean_reg", WF36_DEFAULT_W_MASK_CLEAN_REG))
    if (not bool(h2_cfg.get("enable_gated_twin_mask", False))) or w_mreg <= 0.0:
        return None
    if "delta_mask_logit" not in aux or aux["delta_mask_logit"] is None:
        raise ValueError(
            "enable_gated_twin_mask=True & w_mask_clean_reg > 0 membutuhkan aux['delta_mask_logit'] dari model."
        )
    from scripts.anime_v3.losses_v3 import compute_mask_clean_reg

    if str(h2_cfg.get("clean_label_version", WF35_DEFAULT_CLEAN_LABEL_VERSION)) == "v3":
        cln_m = (1.0 - masks_v2["damaged_v2"].detach().float()).clamp(0.0, 1.0)
    else:
        cln_m = masks_v2["clean_mask_v2"].detach().float()
    return compute_mask_clean_reg(
        aux["delta_mask_logit"],
        cln_m,
        w_tv=float(h2_cfg.get("w_mask_tv", WF36_DEFAULT_W_MASK_TV)),
    )


def _call_h2_gate_loss(
    compute_gate_loss_fn: Callable[..., Dict[str, Any]],
    aux: Mapping[str, Any],
    masks_v2: Mapping[str, Any],
    h2_cfg: Mapping[str, Any],
    *,
    gate_region_denoms: Optional[Mapping[str, float]] = None,
    microbatch_weight: float = 1.0,
) -> Dict[str, Any]:
    """Dispatch compute_gate_loss for WF #33 pixel_weighted vs WF #34 region_balanced (+ WF #35 clean_mask_override)."""
    glm = str(h2_cfg.get("gate_loss_mode", WF34_DEFAULT_GATE_LOSS_MODE)).strip().lower()
    clv = str(h2_cfg.get("clean_label_version", WF35_DEFAULT_CLEAN_LABEL_VERSION)).strip().lower()
    w_dmg_opt = h2_cfg.get("w_gate_dmg")
    w_cln_opt = h2_cfg.get("w_gate_clean")
    w_ln_opt = h2_cfg.get("w_gate_clean_line")
    extra_v3: Dict[str, Any] = {}
    if clv == "v3":
        extra_v3["clean_mask_override"] = masks_v2["clean_mask_v2"]
    if glm == "region_balanced":
        return compute_gate_loss_fn(
            aux["gate_logits_full"],
            aux["gate_prob"],
            masks_v2["damaged_v2"],
            masks_v2["clean_line_v2"],
            w_dmg=float(WF34_REGION_BALANCED_W_DMG if w_dmg_opt is None else w_dmg_opt),
            w_clean=float(WF34_REGION_BALANCED_W_CLEAN if w_cln_opt is None else w_cln_opt),
            w_clean_line=float(WF34_REGION_BALANCED_W_CLEAN_LINE if w_ln_opt is None else w_ln_opt),
            w_dice=WF34_REGION_BALANCED_W_DICE,
            w_tv=WF34_REGION_BALANCED_W_TV,
            loss_mode="region_balanced",
            w_hinge=float(h2_cfg.get("w_gate_hinge", WF34_DEFAULT_W_GATE_HINGE)),
            hinge_tau=float(h2_cfg.get("gate_hinge_tau", WF34_DEFAULT_GATE_HINGE_TAU)),
            gate_region_denoms=gate_region_denoms,
            min_region_px=16,
            microbatch_weight=float(microbatch_weight),
            **extra_v3,
        )
    if (w_dmg_opt is not None) or (w_cln_opt is not None) or (w_ln_opt is not None) or extra_v3:
        def_dmg, def_cln, def_ln = _get_default_w_gate_pixel_weighted()
        return compute_gate_loss_fn(
            aux["gate_logits_full"],
            aux["gate_prob"],
            masks_v2["damaged_v2"],
            masks_v2["clean_line_v2"],
            w_dmg=float(def_dmg if w_dmg_opt is None else w_dmg_opt),
            w_clean=float(def_cln if w_cln_opt is None else w_cln_opt),
            w_clean_line=float(def_ln if w_ln_opt is None else w_ln_opt),
            **extra_v3,
        )
    return compute_gate_loss_fn(
        aux["gate_logits_full"],
        aux["gate_prob"],
        masks_v2["damaged_v2"],
        masks_v2["clean_line_v2"],
    )


def _call_h2_delta_reg(
    compute_delta_reg_fn: Callable[..., Any],
    aux: Mapping[str, Any],
    masks_v2: Mapping[str, Any],
    h2_cfg: Mapping[str, Any],
) -> Any:
    """Dispatch compute_delta_flow_clean_reg: v3 uses ~damaged_strict (clean U ignore) for Phase 2 protection; v2 bit-identical."""
    clv = str(h2_cfg.get("clean_label_version", WF35_DEFAULT_CLEAN_LABEL_VERSION)).strip().lower()
    if clv == "v3":
        not_dmg = (1.0 - masks_v2["damaged_v2"].detach().float()).clamp(0.0, 1.0)
        gt_ln = masks_v2.get("gt_line")
        cln_ln_p2 = (gt_ln.detach().float() * not_dmg) if gt_ln is not None else masks_v2["clean_line_v2"]
        return compute_delta_reg_fn(
            aux["delta_flow"],
            not_dmg,
            cln_ln_p2,
            w_line_mult=float(h2_cfg.get("w_delta_line_mult", WF34_DEFAULT_W_DELTA_LINE_MULT)),
        )
    if _is_wf34_active(h2_cfg):
        return compute_delta_reg_fn(
            aux["delta_flow"],
            masks_v2["clean_mask_v2"],
            masks_v2["clean_line_v2"],
            w_line_mult=float(h2_cfg.get("w_delta_line_mult", WF34_DEFAULT_W_DELTA_LINE_MULT)),
        )
    return compute_delta_reg_fn(
        aux["delta_flow"],
        masks_v2["clean_mask_v2"],
        masks_v2["clean_line_v2"],
    )


def _build_h2_optimizer_param_groups(
    model: Any,
    *,
    lr_backbone: float = LOCKED_LR_BACKBONE,
    lr_gate_p1: float = LOCKED_LR_NEW_MODULES,
    wd_gate: float = LOCKED_WEIGHT_DECAY,
    freeze_gate_phase2: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, List[Any]]]:
    """Build separate Phase-1 gate-only & Phase-2 joint param groups with weight_decay=0.0 for alpha_raw/bias/1D norm (#787a)."""
    if not hasattr(model, "h2_param_groups"):
        raise ValueError("Model H2 wajib menyediakan method h2_param_groups() -> {'twin', 'gate', 'vis'}.")
    raw_groups = model.h2_param_groups()
    if not isinstance(raw_groups, Mapping):
        raise ValueError("model.h2_param_groups() wajib mengembalikan dict {'twin', 'gate', 'vis'}.")
    groups_map: Dict[str, List[Any]] = {}
    for gname in ("twin", "gate", "vis"):
        plist = list(raw_groups.get(gname, []))
        groups_map[gname] = plist
    if not groups_map["gate"]:
        raise ValueError("model.h2_param_groups()['gate'] tidak boleh kosong pada mode H2.")
    if not groups_map["twin"]:
        raise ValueError("model.h2_param_groups()['twin'] tidak boleh kosong pada mode H2.")
    eff_lr_bb = validate_lr_backbone(lr_backbone)
    name_by_id: Dict[int, str] = {id(p): str(n) for n, p in model.named_parameters()}

    def _split_decay(
        plist: Sequence[Any],
        *,
        base_name: str,
        h2_group: str,
        lr_val: float,
        wd_val: float = LOCKED_WEIGHT_DECAY,
    ) -> List[Dict[str, Any]]:
        decay_ps: List[Any] = []
        nodecay_ps: List[Any] = []
        for p in plist:
            pname = name_by_id.get(id(p), "")
            if (p.ndim < 2) or pname.endswith(".bias") or pname == "bias" or ("alpha_raw" in pname):
                nodecay_ps.append(p)
            else:
                decay_ps.append(p)
        out_gs: List[Dict[str, Any]] = []
        if decay_ps:
            out_gs.append(
                {
                    "name": f"{base_name}_decay",
                    "h2_group": h2_group,
                    "params": decay_ps,
                    "lr": float(lr_val),
                    "weight_decay": float(wd_val),
                }
            )
        if nodecay_ps:
            out_gs.append(
                {
                    "name": f"{base_name}_no_decay",
                    "h2_group": h2_group,
                    "params": nodecay_ps,
                    "lr": float(lr_val),
                    "weight_decay": 0.0,
                }
            )
        return out_gs

    gate_only_groups = _split_decay(
        groups_map["gate"],
        base_name="h2_gate",
        h2_group="gate",
        lr_val=float(lr_gate_p1),
        wd_val=float(wd_gate),
    )
    joint_groups: List[Dict[str, Any]] = []
    joint_groups.extend(_split_decay(groups_map["twin"], base_name="h2_twin", h2_group="twin", lr_val=eff_lr_bb))
    if not bool(freeze_gate_phase2):
        joint_groups.extend(
            _split_decay(
                groups_map["gate"],
                base_name="h2_gate",
                h2_group="gate",
                lr_val=LOCKED_LR_NEW_MODULES,
                wd_val=float(wd_gate),
            )
        )
    if groups_map["vis"]:
        joint_groups.extend(_split_decay(groups_map["vis"], base_name="h2_vis", h2_group="vis", lr_val=LOCKED_LR_NEW_MODULES))
    return gate_only_groups, joint_groups, groups_map


def _set_h2_phase_trainability(
    model: Any,
    groups_map: Mapping[str, Sequence[Any]],
    *,
    phase: int,
    freeze_gate_phase2: bool = False,
) -> None:
    """Enforce Phase 1 (gate-only, twin/vis frozen) vs Phase 2 (twin+vis trainable, gate optionally frozen; backbone ALWAYS frozen)."""
    if hasattr(model, "backbone"):
        model.backbone.eval()
        for p in model.backbone.parameters():
            p.requires_grad = False
    gate_trainable = bool(int(phase) < 2 or (not bool(freeze_gate_phase2)))
    for p in groups_map.get("gate", ()):
        p.requires_grad = gate_trainable
        if not gate_trainable:
            p.grad = None
    if hasattr(model, "damage_gate"):
        if gate_trainable:
            model.damage_gate.train()
        else:
            model.damage_gate.eval()
    train_twin_vis = bool(int(phase) >= 2)
    for gname in ("twin", "vis"):
        for p in groups_map.get(gname, ()):
            p.requires_grad = train_twin_vis


def _clip_h2_grad_norms(groups_map: Mapping[str, Sequence[Any]], max_norm: float) -> Dict[str, float]:
    """Apply clip_grad_norm_ separately per H2 group {twin, gate, vis} and return pre-clip norms."""
    import torch

    out: Dict[str, float] = {}
    for gname in ("twin", "gate", "vis"):
        plist = [p for p in groups_map.get(gname, ()) if p.requires_grad and p.grad is not None]
        if plist:
            gn = torch.nn.utils.clip_grad_norm_(plist, float(max_norm))
            out[gname] = float(gn.detach().cpu().item()) if hasattr(gn, "detach") else float(gn)
        else:
            out[gname] = 0.0
    return out


def _compute_grad_cosine_pair(loss_a: Any, loss_b: Any, params: Sequence[Any]) -> float:
    """Compute cosine similarity between gradients of loss_a and loss_b on params (0.0 if degenerate)."""
    import torch

    plist = [p for p in params if p.requires_grad]
    if (
        (not plist)
        or (loss_a is None)
        or (loss_b is None)
        or (not getattr(loss_a, "requires_grad", False))
        or (not getattr(loss_b, "requires_grad", False))
    ):
        return 0.0
    ga = torch.autograd.grad(loss_a, plist, retain_graph=True, allow_unused=True)
    gb = torch.autograd.grad(loss_b, plist, retain_graph=True, allow_unused=True)
    dot_val = 0.0
    na_sq = 0.0
    nb_sq = 0.0
    for xa, xb in zip(ga, gb):
        if xa is not None:
            fa = xa.detach().float().reshape(-1)
            na_sq += float(torch.dot(fa, fa).item())
        if xb is not None:
            fb = xb.detach().float().reshape(-1)
            nb_sq += float(torch.dot(fb, fb).item())
        if xa is not None and xb is not None:
            dot_val += float(torch.dot(xa.detach().float().reshape(-1), xb.detach().float().reshape(-1)).item())
    denom = math.sqrt(max(0.0, na_sq) * max(0.0, nb_sq))
    if denom <= 1e-12:
        return 0.0
    return float(max(-1.0, min(1.0, dot_val / denom)))


def _compute_h2_clean_mask_v2_on_the_fly(
    pred_base: Any,
    gt: Any,
    *,
    sigma: float,
    tau: float,
    deterministic_base_label: bool = False,
    use_dark_ridge: bool = False,
    label_version: str = WF35_DEFAULT_CLEAN_LABEL_VERSION,
    v3_tau_dmg: float = WF35_DEFAULT_CLEAN_V3_TAU_DMG,
    v3_tau_clean: float = WF35_DEFAULT_CLEAN_V3_TAU_CLEAN,
    v3_l1_clean_max: float = WF35_DEFAULT_CLEAN_V3_L1_CLEAN_MAX,
    v3_l1_dmg_min: float = WF35_DEFAULT_CLEAN_V3_L1_DMG_MIN,
) -> Dict[str, Any]:
    """Compute 0-LPIPS clean_mask_v2/v3 on-the-fly in PyTorch from (pred_base.detach(), gt)."""
    import torch
    from scripts.anime_v3.clean_mask_v2 import compute_clean_mask_v2_torch

    prev_det = getattr(torch.backends.cudnn, "deterministic", None)
    prev_tf32 = getattr(torch.backends.cudnn, "allow_tf32", None)
    clv = str(label_version or WF35_DEFAULT_CLEAN_LABEL_VERSION).strip().lower()
    try:
        if deterministic_base_label:
            if prev_det is not None:
                torch.backends.cudnn.deterministic = True
            if prev_tf32 is not None:
                torch.backends.cudnn.allow_tf32 = False
        with torch.no_grad():
            if clv == "v3":
                return compute_clean_mask_v2_torch(
                    pred_base.detach().float(),
                    gt.detach().float(),
                    sigma=float(sigma),
                    tau=float(tau),
                    use_dark_ridge=bool(use_dark_ridge),
                    label_version="v3",
                    v3_sigma_fine=WF35_DEFAULT_CLEAN_V3_SIGMA_FINE,
                    v3_sigma_coarse=WF35_DEFAULT_CLEAN_V3_SIGMA_COARSE,
                    v3_sigma_l1=WF35_DEFAULT_CLEAN_V3_SIGMA_L1,
                    v3_tau_dmg=float(v3_tau_dmg),
                    v3_tau_clean=float(v3_tau_clean),
                    v3_l1_clean_max=float(v3_l1_clean_max),
                    v3_l1_dmg_min=float(v3_l1_dmg_min),
                )
            if bool(use_dark_ridge):
                return compute_clean_mask_v2_torch(
                    pred_base.detach().float(),
                    gt.detach().float(),
                    sigma=float(sigma),
                    tau=float(tau),
                    use_dark_ridge=True,
                )
            return compute_clean_mask_v2_torch(
                pred_base.detach().float(),
                gt.detach().float(),
                sigma=float(sigma),
                tau=float(tau),
            )
    finally:
        if deterministic_base_label:
            if prev_det is not None:
                torch.backends.cudnn.deterministic = prev_det
            if prev_tf32 is not None:
                torch.backends.cudnn.allow_tf32 = prev_tf32


def _compute_h2_gate_diagnostics(aux: Mapping[str, Any], masks_v2: Mapping[str, Any]) -> Dict[str, float]:
    """Compute gate pixel-weighted sums, counts, means, and |g * delta_flow| drift on damaged_v2, clean_line_v2, clean_nl, and ignore_eval_line_v3."""
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        dmg = masks_v2["damaged_v2"].detach().float()
        raw_cln_mask = masks_v2.get("clean_mask_v2")
        cln_mask = raw_cln_mask.detach().float() if raw_cln_mask is not None else (torch.ones_like(dmg) - dmg).clamp(0.0, 1.0)
        cln_line = masks_v2["clean_line_v2"].detach().float()
        # WF #35: use clean_mask_v2 * (1 - cln_line) so ignore pixels are excluded (bit-identical to (1-dmg)*(1-cln_line) on v2!)
        cln_nl = (cln_mask * (1.0 - cln_line)).clamp(0.0, 1.0)
        g_full = aux["gate_prob"].detach().float()
        if g_full.shape[-2:] != dmg.shape[-2:]:
            g_full = F.interpolate(g_full, size=dmg.shape[-2:], mode="bilinear", align_corners=False)
        if "gate_logits_half" in aux and aux["gate_logits_half"] is not None:
            g_half = torch.sigmoid(aux["gate_logits_half"].detach().float())
            if cln_line.shape[-2] == g_half.shape[-2] * 2 and cln_line.shape[-1] == g_half.shape[-1] * 2:
                cln_line_half_bin = (F.max_pool2d(cln_line, kernel_size=2, stride=2) > 0.5).float()
            else:
                cln_line_half_bin = (F.adaptive_max_pool2d(cln_line, output_size=g_half.shape[-2:]) > 0.5).float()
        else:
            g_half = g_full
            cln_line_half_bin = cln_line
        train_dmg_frac = float(dmg.mean().item())
        dmg_cnt = float(dmg.sum().item())
        dmg_sum_val = float((g_full * dmg).sum().item())
        mean_g_dmg = float(dmg_sum_val / dmg_cnt) if dmg_cnt > 1e-6 else float("nan")
        cln_full_cnt = float(cln_line.sum().item())
        cln_full_sum_val = float((g_full * cln_line).sum().item())
        mean_g_cln_full = float(cln_full_sum_val / cln_full_cnt) if cln_full_cnt > 1e-6 else float("nan")
        cln_half_cnt = float(cln_line_half_bin.sum().item())
        cln_half_sum_val = float((g_half * cln_line_half_bin).sum().item())
        mean_g_cln_half = float(cln_half_sum_val / cln_half_cnt) if cln_half_cnt > 1e-6 else mean_g_cln_full
        cln_nl_cnt = float(cln_nl.sum().item())
        cln_nl_sum_val = float((g_full * cln_nl).sum().item())
        mean_g_cln_nl = float(cln_nl_sum_val / cln_nl_cnt) if cln_nl_cnt > 1e-6 else float("nan")

        ign_ln_t = masks_v2.get("ignore_eval_line_v3")
        if ign_ln_t is not None:
            ign_ln = ign_ln_t.detach().float()
            ign_line_cnt = float(ign_ln.sum().item())
            ign_line_sum_val = float((g_full * ign_ln).sum().item())
            mean_g_ign_line = float(ign_line_sum_val / ign_line_cnt) if ign_line_cnt > 1e-6 else float("nan")
        else:
            ign_line_cnt = 0.0
            ign_line_sum_val = 0.0
            mean_g_ign_line = float("nan")

        drift_cln_line_sum = 0.0
        drift_cln_line_cnt = 0.0
        drift_cln_nl_sum = 0.0
        drift_cln_nl_cnt = 0.0
        df_raw = aux.get("delta_flow")
        if df_raw is not None:
            df_t = df_raw.detach().float()
            if df_t.shape[-2:] != dmg.shape[-2:]:
                df_t = F.interpolate(df_t, size=dmg.shape[-2:], mode="bilinear", align_corners=False)
            gdf = g_full * df_t
            if int(gdf.shape[1]) >= 4:
                df0 = torch.linalg.norm(gdf[:, 0:2], dim=1, keepdim=True)
                df1 = torch.linalg.norm(gdf[:, 2:4], dim=1, keepdim=True)
                df_mag = 0.5 * (df0 + df1)
            else:
                df_mag = torch.linalg.norm(gdf, dim=1, keepdim=True)
            drift_cln_line_cnt = cln_full_cnt
            drift_cln_line_sum = float((df_mag * cln_line).sum().item()) if cln_full_cnt > 1e-6 else 0.0
            drift_cln_nl_cnt = cln_nl_cnt
            drift_cln_nl_sum = float((df_mag * cln_nl).sum().item()) if cln_nl_cnt > 1e-6 else 0.0
        mean_drift_cln_line_px = (
            float(drift_cln_line_sum / drift_cln_line_cnt) if drift_cln_line_cnt > 1e-6 else float("nan")
        )
        mean_drift_cln_nl_px = (
            float(drift_cln_nl_sum / drift_cln_nl_cnt) if drift_cln_nl_cnt > 1e-6 else float("nan")
        )
        return {
            "train_dmg_frac": train_dmg_frac,
            "mean_g_dmg": mean_g_dmg,
            "mean_g_cln_line_half": mean_g_cln_half,
            "mean_g_cln_line_full": mean_g_cln_full,
            "mean_g_cln_nl": mean_g_cln_nl,
            "mean_g_ign_line": mean_g_ign_line,
            "dmg_sum_val": dmg_sum_val,
            "dmg_cnt": dmg_cnt,
            "cln_full_sum_val": cln_full_sum_val,
            "cln_full_cnt": cln_full_cnt,
            "cln_half_sum_val": cln_half_sum_val,
            "cln_half_cnt": cln_half_cnt,
            "cln_nl_sum_val": cln_nl_sum_val,
            "cln_nl_cnt": cln_nl_cnt,
            "ign_line_sum_val": ign_line_sum_val,
            "ign_line_cnt": ign_line_cnt,
            "drift_cln_line_sum": drift_cln_line_sum,
            "drift_cln_line_cnt": drift_cln_line_cnt,
            "mean_drift_cln_line_px": mean_drift_cln_line_px,
            "drift_cln_nl_sum": drift_cln_nl_sum,
            "drift_cln_nl_cnt": drift_cln_nl_cnt,
            "mean_drift_cln_nl_px": mean_drift_cln_nl_px,
        }


def _append_jsonl_record(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(_sanitize_json_payload(dict(record)), sort_keys=True, allow_nan=False) + "\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)


# --------------------------------------------------------------------------- Gate 0: Parity + Live Gradients + VRAM Crop Probe


def _real_cuda_h2_vram_probe(
    *,
    crop_size: int,
    microbatch: int,
    backbone_ckpt: Optional[Path],
    device: str,
    arm_cfg: Mapping[str, Any],
    context_mode: str,
    context_margin: int,
    lr_backbone: float,
    h2_cfg: Mapping[str, Any],
) -> Tuple[bool, float, float, Optional[float]]:
    """Measure real CUDA peak VRAM (<=6795 MiB) and deterministic vs non-deterministic sec_per_step overhead for H2."""
    import torch
    import torch.nn.functional as F
    from model.IFNet_AnimeV3 import build_ifnet_anime_v3
    from scripts.anime_v3.losses_v3 import compute_gate_loss, compute_delta_flow_clean_reg

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model = None
    opt = None
    dists_fn = None
    prev_det = getattr(torch.backends.cudnn, "deterministic", None)
    prev_tf32 = getattr(torch.backends.cudnn, "allow_tf32", None)
    prev_mtf32 = getattr(torch.backends.cuda.matmul, "allow_tf32", None)
    try:
        if prev_tf32 is not None:
            torch.backends.cudnn.allow_tf32 = False
        if prev_mtf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = False
        model = _build_h2_model(
            build_ifnet_anime_v3,
            backbone_ckpt_path=backbone_ckpt,
            device=device,
            h2_cfg=h2_cfg,
        )
        freeze_g_p2 = bool(h2_cfg.get("freeze_gate_phase2", False))
        _, joint_groups, groups_map = _build_h2_optimizer_param_groups(
            model,
            lr_backbone=lr_backbone,
            lr_gate_p1=float(h2_cfg.get("lr_gate_p1", LOCKED_LR_NEW_MODULES)),
            wd_gate=float(h2_cfg.get("wd_gate", LOCKED_WEIGHT_DECAY)),
            freeze_gate_phase2=freeze_g_p2,
        )
        _set_h2_phase_trainability(model, groups_map, phase=2, freeze_gate_phase2=freeze_g_p2)
        model.train()
        if hasattr(model, "backbone"):
            model.backbone.eval()
        if freeze_g_p2 and hasattr(model, "damage_gate"):
            model.damage_gate.eval()
        dists_fn = build_dists_loss_fn(device=device, dry_run_mock=False)
        opt = torch.optim.AdamW(joint_groups)
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        h_half = crop_size // 2
        if context_mode == "fullframe":
            x = torch.rand(microbatch, 6, 1080, 1920, device=device)
            inner_boxes = torch.tensor([[672, 252, int(crop_size), int(crop_size)] for _ in range(microbatch)], dtype=torch.int64)
        else:
            x = torch.rand(microbatch, 6, crop_size, crop_size, device=device)
            inner_boxes = None
        batch = {
            "gt": torch.rand(microbatch, 3, crop_size, crop_size, device=device),
            "base_s10": torch.rand(microbatch, 3, crop_size, crop_size, device=device),
            "teacher_flow_t0": torch.randn(microbatch, 2, h_half, h_half, device=device),
            "teacher_flow_t1": torch.randn(microbatch, 2, h_half, h_half, device=device),
            "valid_ba": torch.ones(microbatch, 1, h_half, h_half, device=device),
            "valid_bc": torch.ones(microbatch, 1, h_half, h_half, device=device),
            "vis_target": torch.ones(microbatch, 2, h_half, h_half, device=device),
            "vis_valid": torch.ones(microbatch, 2, h_half, h_half, device=device),
            "clean_mask": torch.ones(microbatch, 1, h_half, h_half, device=device),
        }

        def _timed_h2_step(*, deterministic: bool, include_cos_diag: bool = False) -> float:
            if prev_det is not None:
                torch.backends.cudnn.deterministic = bool(deterministic)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
                if context_mode == "fullframe":
                    _, _, _, aux = model.forward_fullframe_crop(
                        x,
                        inner_boxes=inner_boxes,
                        margin=int(context_margin),
                        timestep=0.5,
                        return_aux=True,
                    )
                else:
                    _, _, _, aux = model(x, timestep=0.5, return_aux=True)
            masks_v2 = _compute_h2_clean_mask_v2_on_the_fly(
                aux["pred_base"],
                batch["gt"],
                sigma=float(h2_cfg["clean_v2_sigma"]),
                tau=float(h2_cfg["clean_v2_tau"]),
                deterministic_base_label=bool(h2_cfg["deterministic_base_label"]),
                use_dark_ridge=bool(h2_cfg.get("use_dark_ridge_lines", False)),
                label_version=str(h2_cfg.get("clean_label_version", "v2")),
                v3_tau_dmg=float(h2_cfg.get("clean_v3_tau_dmg", WF35_DEFAULT_CLEAN_V3_TAU_DMG)),
                v3_tau_clean=float(h2_cfg.get("clean_v3_tau_clean", WF35_DEFAULT_CLEAN_V3_TAU_CLEAN)),
                v3_l1_clean_max=float(h2_cfg.get("clean_v3_l1_clean_max", WF35_DEFAULT_CLEAN_V3_L1_CLEAN_MAX)),
                v3_l1_dmg_min=float(h2_cfg.get("clean_v3_l1_dmg_min", WF35_DEFAULT_CLEAN_V3_L1_DMG_MIN)),
            )
            eff_b = dict(batch)
            eff_b["base_s10"] = aux["pred_base"].detach()
            if str(h2_cfg.get("clean_label_version", "v2")) == "v3":
                eff_b["clean_mask"] = (1.0 - masks_v2["damaged_v2"].detach().float()).clamp(0.0, 1.0)
            else:
                eff_b["clean_mask"] = masks_v2["clean_mask_v2"].detach().float()
            denoms = compute_effective_batch_valid_denoms(eff_b)
            denoms["clean_mask"] = max(1.0, float((eff_b["clean_mask"] > 0.5).sum().item()))
            denoms["clean_mask_hw"] = tuple(int(v) for v in eff_b["gt"].shape[-2:])
            loss_kw_vram: Dict[str, Any] = {
                "dists_fn": dists_fn,
                "w_dists": arm_cfg["w_dists"],
                "w_clean_anchor": arm_cfg.get("w_clean_anchor", DEFAULT_W_CLEAN_ANCHOR),
                "w_clean_flow_anchor": 0.0,
                "w_teacher_flow": arm_cfg["w_teacher_flow"],
                "w_vis_bce": arm_cfg["w_vis_bce"],
                "teacher_exclude_clean": True,
                "teacher_grad_tau": arm_cfg.get("teacher_grad_tau", 0.0),
                "effective_denoms": denoms,
                "microbatch_weight": 1.0,
                "augment_enabled": False,
            }
            if bool(h2_cfg.get("teacher_use_twin_flow", False)):
                loss_kw_vram["teacher_use_twin_flow"] = True
            losses = compute_anime_v3_losses(aux, eff_b, **loss_kw_vram)
            d_reg = _call_h2_delta_reg(compute_delta_flow_clean_reg, aux, masks_v2, h2_cfg)
            m_reg = _call_h2_mask_reg(aux, masks_v2, h2_cfg)
            m_reg_term = (float(h2_cfg.get("w_mask_clean_reg", 0.0)) * m_reg) if m_reg is not None else 0.0
            if freeze_g_p2:
                g_loss = None
                if include_cos_diag and float(arm_cfg.get("w_teacher_flow", 0.0)) > 0.0:
                    w_tf_p = float(arm_cfg["w_teacher_flow"])
                    _ = _compute_grad_cosine_pair(
                        losses["loss_teacher_flow"] * w_tf_p,
                        d_reg * float(h2_cfg["w_delta_clean_reg"]),
                        groups_map["twin"],
                    )
                total = losses["total_loss"] + float(h2_cfg["w_delta_clean_reg"]) * d_reg + m_reg_term
            else:
                g_loss = _call_h2_gate_loss(compute_gate_loss, aux, masks_v2, h2_cfg)
                if include_cos_diag and float(arm_cfg.get("w_teacher_flow", 0.0)) > 0.0:
                    w_tf_p = float(arm_cfg["w_teacher_flow"])
                    _ = _compute_grad_cosine_pair(
                        losses["loss_teacher_flow"] * w_tf_p,
                        d_reg * float(h2_cfg["w_delta_clean_reg"]),
                        groups_map["twin"],
                    )
                    _ = _compute_grad_cosine_pair(
                        losses["loss_teacher_flow"] * w_tf_p,
                        g_loss["bce"] * float(h2_cfg["w_gate"]),
                        groups_map["gate"],
                    )
                total = (
                    losses["total_loss"]
                    + float(h2_cfg["w_gate"]) * g_loss["total"]
                    + float(h2_cfg["w_delta_clean_reg"]) * d_reg
                    + m_reg_term
                )
            scaler.scale(total).backward()
            scaler.unscale_(opt)
            _clip_h2_grad_norms(groups_map, LOCKED_GRAD_CLIP_NORM)
            scaler.step(opt)
            scaler.update()
            del losses, g_loss, d_reg, total, aux
            torch.cuda.synchronize(device)
            return float(max(0.0, time.perf_counter() - t0))

        # Warmup step (includes periodic grad-cosine diagnostic VRAM!) + timed deterministic vs non-deterministic steps
        _ = _timed_h2_step(deterministic=True, include_cos_diag=True)
        t_det = _timed_h2_step(deterministic=True, include_cos_diag=False)
        t_nondet = _timed_h2_step(deterministic=False, include_cos_diag=False)
        det_overhead = float(max(0.0, (t_det - t_nondet) / max(1e-9, t_nondet)))
        grad_accum = max(1, LOCKED_EFFECTIVE_BATCH // max(1, int(microbatch)))
        est_sec_per_step = t_det * float(grad_accum)
        peak_mib = float(max(torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device))) / (1024.0 * 1024.0)
        ok_v = bool(math.isfinite(peak_mib) and peak_mib > 0.0 and peak_mib <= G0_MAX_VRAM_MIB)
        return ok_v, peak_mib, est_sec_per_step, det_overhead
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            return False, float("inf"), float("nan"), None
        raise
    finally:
        if prev_det is not None:
            torch.backends.cudnn.deterministic = prev_det
        if prev_tf32 is not None:
            torch.backends.cudnn.allow_tf32 = prev_tf32
        if prev_mtf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = prev_mtf32
        del model, opt, dists_fn
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _run_g0_probe_h2(
    *,
    data_root: Path,
    out_dir: Path,
    backbone_ckpt: Optional[Path],
    device: str,
    dry_run_mock: bool,
    seed: int,
    expected_flownet_sha256: Optional[str],
    vram_probe_fn: Optional[Callable[..., Any]],
    arm_cfg: Mapping[str, Any],
    cm: str,
    cmarg: int,
    eff_lr_bb: float,
    h2_cfg: Mapping[str, Any],
) -> Dict[str, Any]:
    """Run WF #33 H2 Gate 0: deterministic step-0 parity <=1e-5 & |delta_flow|<=1e-4, gt=None bit-exact, live twin/gate grads, immutable backbone SHA, VRAM <=6795 MiB & det overhead."""
    import torch
    import torch.nn.functional as F
    from model.IFNet_AnimeV3 import build_ifnet_anime_v3
    from model.IFNet_HDv3 import IFNet
    from scripts.anime_v3.losses_v3 import compute_gate_loss, compute_delta_flow_clean_reg

    eff_dev = "cpu" if dry_run_mock else str(device)
    if (not dry_run_mock) and (not eff_dev.startswith("cuda")):
        raise ValueError(
            f"G0 probe WF #33 H2 non-mock WAJIB berjalan pada --device cuda (diterima: {eff_dev!r}; fail-closed Veren M1)."
        )
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    random.seed(int(seed))
    ckpt_p = _resolve_and_verify_backbone_ckpt(
        data_root=data_root,
        backbone_ckpt=backbone_ckpt,
        dry_run_mock=dry_run_mock,
        expected_flownet_sha256=expected_flownet_sha256,
    )

    prev_cudnn_tf32 = getattr(torch.backends.cudnn, "allow_tf32", None)
    prev_matmul_tf32 = getattr(torch.backends.cuda.matmul, "allow_tf32", None)
    prev_cudnn_det = getattr(torch.backends.cudnn, "deterministic", None)
    ff_crop_parity_mean_abs: Optional[float] = None
    ff_crop_parity_max_abs: Optional[float] = None
    ff_crop_parity_eval: Optional[Dict[str, Any]] = None
    try:
        if prev_cudnn_tf32 is not None:
            torch.backends.cudnn.allow_tf32 = False
        if prev_matmul_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = False
        if prev_cudnn_det is not None:
            torch.backends.cudnn.deterministic = True
        model_v3 = _build_h2_model(
            build_ifnet_anime_v3,
            backbone_ckpt_path=ckpt_p,
            device=eff_dev,
            h2_cfg=h2_cfg,
        )
        model_v3.eval()
        base_net = IFNet().to(eff_dev).eval()
        base_net.load_state_dict(model_v3.backbone.state_dict(), strict=True)

        probe_hw = 128
        x_par = torch.rand(1, 6, probe_hw, probe_hw, device=eff_dev, dtype=torch.float32)
        with torch.no_grad():
            _, _, m_v3, aux_par = model_v3(x_par, timestep=0.5, return_aux=True)
            _, _, m_v3_repeat, aux_par_repeat = model_v3(x_par, timestep=0.5, return_aux=True)
            _, _, m_base = base_net(x_par, timestep=0.5, scale_list=[16, 8, 4, 2, 1])
            max_abs_diff = float((m_v3[4] - m_base[4]).abs().max().item())
            gt_none_pred_diff = float((m_v3[4] - m_v3_repeat[4]).abs().max().item())
            gt_none_gate_max_abs_diff = float(
                (aux_par["gate_prob"].detach().float() - aux_par_repeat["gate_prob"].detach().float()).abs().max().item()
            )
            gt_none_max_abs_diff = float(max(gt_none_pred_diff, gt_none_gate_max_abs_diff))
            step0_delta_flow_max_abs = float(aux_par["delta_flow"].detach().float().abs().max().item())
        gt_none_bit_identical = bool(
            math.isfinite(gt_none_max_abs_diff)
            and math.isfinite(gt_none_gate_max_abs_diff)
            and gt_none_max_abs_diff == 0.0
            and gt_none_gate_max_abs_diff == 0.0
        )
        delta_flow_parity_passed = bool(
            math.isfinite(step0_delta_flow_max_abs)
            and (
                (step0_delta_flow_max_abs == 0.0 if eff_dev == "cpu" else step0_delta_flow_max_abs <= WF33_G0_STEP0_DELTA_FLOW_MAX_ABS)
            )
        )
        parity_passed = bool(
            math.isfinite(max_abs_diff)
            and max_abs_diff <= STEP0_FP32_PARITY_MAX_ABS
            and delta_flow_parity_passed
            and gt_none_bit_identical
        )
        del base_net, m_v3, m_v3_repeat, m_base, aux_par, aux_par_repeat

        if cm == "fullframe":
            if dry_run_mock or (not eff_dev.startswith("cuda")):
                ff_h, ff_w, inner_cs, bx0, by0 = 192, 224, 64, 70, 62
            else:
                ff_h, ff_w, inner_cs, bx0, by0 = 1080, 1920, 576, 672, 252
            x_ff_par = torch.rand(1, 6, ff_h, ff_w, device=eff_dev, dtype=torch.float32)
            ib_par = torch.tensor([[bx0, by0, inner_cs, inner_cs]], dtype=torch.int64)
            with torch.no_grad():
                _, _, m_ff_full = model_v3(x_ff_par, timestep=0.5, orig_hw=(ff_h, ff_w), return_aux=False)
                _, _, m_ff_crop, _ = model_v3.forward_fullframe_crop(
                    x_ff_par,
                    inner_boxes=ib_par,
                    margin=int(cmarg),
                    timestep=0.5,
                    orig_hw=(ff_h, ff_w),
                    return_aux=True,
                )
                diff_ff = (m_ff_crop[4] - m_ff_full[4][:, :, by0 : by0 + inner_cs, bx0 : bx0 + inner_cs]).abs()
                ff_crop_parity_mean_abs = float(diff_ff.mean().item())
                ff_crop_parity_max_abs = float(diff_ff.max().item())
            del x_ff_par, m_ff_full, m_ff_crop, diff_ff
            ff_crop_parity_eval = evaluate_fullframe_crop_parity(ff_crop_parity_mean_abs, ff_crop_parity_max_abs)
            if not bool(ff_crop_parity_eval["passed"]):
                parity_passed = False
    finally:
        if prev_cudnn_tf32 is not None:
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        if prev_matmul_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        if prev_cudnn_det is not None:
            torch.backends.cudnn.deterministic = prev_cudnn_det

    # 2) Live gradients + immutable backbone SHA across 2 optimizer steps (supports WF #34 freeze_gate_phase2)
    freeze_g_p2 = bool(h2_cfg.get("freeze_gate_phase2", False))
    gate_only_groups, joint_groups, groups_map = _build_h2_optimizer_param_groups(
        model_v3,
        lr_backbone=eff_lr_bb,
        lr_gate_p1=float(h2_cfg.get("lr_gate_p1", LOCKED_LR_NEW_MODULES)),
        wd_gate=float(h2_cfg.get("wd_gate", LOCKED_WEIGHT_DECAY)),
        freeze_gate_phase2=freeze_g_p2,
    )
    backbone_sha_before = _state_dict_sha256(model_v3.backbone)
    opt = torch.optim.AdamW(joint_groups)
    opt_gate_g0 = torch.optim.AdamW(gate_only_groups) if freeze_g_p2 else None
    dists_fn = build_dists_loss_fn(device=eff_dev, dry_run_mock=dry_run_mock)
    optimizer_group_lrs = _summarize_optimizer_group_lrs(joint_groups)

    if cm == "fullframe":
        grad_ff_h, grad_ff_w, grad_cs, g_x0, g_y0 = 192, 224, 64, 70, 62
        x_grad = torch.rand(1, 6, grad_ff_h, grad_ff_w, device=eff_dev, dtype=torch.float32)
        ib_grad = torch.tensor([[g_x0, g_y0, grad_cs, grad_cs]], dtype=torch.int64)
        grad_hw = grad_cs
    else:
        x_grad = x_par
        ib_grad = None
        grad_hw = probe_hw
    h_half = grad_hw // 2
    batch_g0 = {
        "gt": torch.rand(1, 3, grad_hw, grad_hw, device=eff_dev),
        "base_s10": torch.rand(1, 3, grad_hw, grad_hw, device=eff_dev),
        "teacher_flow_t0": torch.randn(1, 2, h_half, h_half, device=eff_dev),
        "teacher_flow_t1": torch.randn(1, 2, h_half, h_half, device=eff_dev),
        "valid_ba": torch.ones(1, 1, h_half, h_half, device=eff_dev),
        "valid_bc": torch.ones(1, 1, h_half, h_half, device=eff_dev),
        "vis_target": torch.ones(1, 2, h_half, h_half, device=eff_dev),
        "vis_valid": torch.ones(1, 2, h_half, h_half, device=eff_dev),
        "clean_mask": torch.ones(1, 1, h_half, h_half, device=eff_dev),
    }

    twin_grad_norm = 0.0
    gate_grad_norm = 0.0
    phase2_gate_grad_norm = 0.0
    vis_grad_norm = 0.0
    backbone_grad_norm = 0.0
    all_grads_finite = True
    gate_diag_step0: Dict[str, float] = {}
    t_step_start = time.perf_counter()
    if freeze_g_p2:
        # Phase 1 step: gate_grad > 0, backbone_grad == 0
        _set_h2_phase_trainability(model_v3, groups_map, phase=1, freeze_gate_phase2=True)
        model_v3.train()
        if hasattr(model_v3, "backbone"):
            model_v3.backbone.eval()
        assert_opt_gate = opt_gate_g0
        if assert_opt_gate is not None:
            assert_opt_gate.zero_grad(set_to_none=True)
        if cm == "fullframe":
            _, _, _, aux_p1 = model_v3.forward_fullframe_crop(
                x_grad,
                inner_boxes=ib_grad,
                margin=int(cmarg),
                timestep=0.5,
                return_aux=True,
            )
        else:
            _, _, _, aux_p1 = model_v3(x_grad, timestep=0.5, return_aux=True)
        masks_p1 = _compute_h2_clean_mask_v2_on_the_fly(
            aux_p1["pred_base"],
            batch_g0["gt"],
            sigma=float(h2_cfg["clean_v2_sigma"]),
            tau=float(h2_cfg["clean_v2_tau"]),
            deterministic_base_label=bool(h2_cfg["deterministic_base_label"]),
            use_dark_ridge=bool(h2_cfg.get("use_dark_ridge_lines", False)),
            label_version=str(h2_cfg.get("clean_label_version", "v2")),
            v3_tau_dmg=float(h2_cfg.get("clean_v3_tau_dmg", WF35_DEFAULT_CLEAN_V3_TAU_DMG)),
            v3_tau_clean=float(h2_cfg.get("clean_v3_tau_clean", WF35_DEFAULT_CLEAN_V3_TAU_CLEAN)),
            v3_l1_clean_max=float(h2_cfg.get("clean_v3_l1_clean_max", WF35_DEFAULT_CLEAN_V3_L1_CLEAN_MAX)),
            v3_l1_dmg_min=float(h2_cfg.get("clean_v3_l1_dmg_min", WF35_DEFAULT_CLEAN_V3_L1_DMG_MIN)),
        )
        gate_diag_step0 = _compute_h2_gate_diagnostics(aux_p1, masks_p1)
        g_loss_p1 = _call_h2_gate_loss(compute_gate_loss, aux_p1, masks_p1, h2_cfg)
        (float(h2_cfg["w_gate"]) * g_loss_p1["total"]).backward()
        gate_grad_norm = sum(float(p.grad.detach().float().norm().item()) for p in groups_map["gate"] if p.grad is not None)
        bb_gn_p1 = sum(
            float(p.grad.detach().float().norm().item()) for p in model_v3.backbone.parameters() if p.grad is not None
        )
        all_grads_finite = all_grads_finite and all(
            bool(torch.isfinite(p.grad).all().item())
            for p in model_v3.parameters()
            if p.grad is not None
        )
        _clip_h2_grad_norms(groups_map, LOCKED_GRAD_CLIP_NORM)
        if assert_opt_gate is not None:
            assert_opt_gate.step()

        # Phase 2 step: gate frozen (gate_grad == 0.0), twin/vis grad > 0, backbone_grad == 0
        _set_h2_phase_trainability(model_v3, groups_map, phase=2, freeze_gate_phase2=True)
        model_v3.train()
        if hasattr(model_v3, "backbone"):
            model_v3.backbone.eval()
        if hasattr(model_v3, "damage_gate"):
            model_v3.damage_gate.eval()
        opt.zero_grad(set_to_none=True)
        if cm == "fullframe":
            _, _, _, aux_p2 = model_v3.forward_fullframe_crop(
                x_grad,
                inner_boxes=ib_grad,
                margin=int(cmarg),
                timestep=0.5,
                return_aux=True,
            )
        else:
            _, _, _, aux_p2 = model_v3(x_grad, timestep=0.5, return_aux=True)
        masks_p2 = _compute_h2_clean_mask_v2_on_the_fly(
            aux_p2["pred_base"],
            batch_g0["gt"],
            sigma=float(h2_cfg["clean_v2_sigma"]),
            tau=float(h2_cfg["clean_v2_tau"]),
            deterministic_base_label=bool(h2_cfg["deterministic_base_label"]),
            use_dark_ridge=bool(h2_cfg.get("use_dark_ridge_lines", False)),
            label_version=str(h2_cfg.get("clean_label_version", "v2")),
            v3_tau_dmg=float(h2_cfg.get("clean_v3_tau_dmg", WF35_DEFAULT_CLEAN_V3_TAU_DMG)),
            v3_tau_clean=float(h2_cfg.get("clean_v3_tau_clean", WF35_DEFAULT_CLEAN_V3_TAU_CLEAN)),
            v3_l1_clean_max=float(h2_cfg.get("clean_v3_l1_clean_max", WF35_DEFAULT_CLEAN_V3_L1_CLEAN_MAX)),
            v3_l1_dmg_min=float(h2_cfg.get("clean_v3_l1_dmg_min", WF35_DEFAULT_CLEAN_V3_L1_DMG_MIN)),
        )
        eff_b = dict(batch_g0)
        eff_b["base_s10"] = aux_p2["pred_base"].detach()
        if str(h2_cfg.get("clean_label_version", "v2")) == "v3":
            eff_b["clean_mask"] = (1.0 - masks_p2["damaged_v2"].detach().float()).clamp(0.0, 1.0)
        else:
            eff_b["clean_mask"] = masks_p2["clean_mask_v2"].detach().float()
        denoms = compute_effective_batch_valid_denoms(eff_b)
        denoms["clean_mask"] = max(1.0, float((eff_b["clean_mask"] > 0.5).sum().item()))
        denoms["clean_mask_hw"] = tuple(int(v) for v in eff_b["gt"].shape[-2:])
        loss_kw_g0: Dict[str, Any] = {
            "dists_fn": dists_fn,
            "w_dists": arm_cfg["w_dists"],
            "w_clean_anchor": arm_cfg["w_clean_anchor"],
            "w_clean_flow_anchor": 0.0,
            "w_teacher_flow": arm_cfg["w_teacher_flow"],
            "w_vis_bce": arm_cfg["w_vis_bce"],
            "teacher_exclude_clean": True,
            "teacher_grad_tau": arm_cfg["teacher_grad_tau"],
            "effective_denoms": denoms,
            "microbatch_weight": 1.0,
            "augment_enabled": False,
        }
        if bool(h2_cfg.get("teacher_use_twin_flow", False)):
            loss_kw_g0["teacher_use_twin_flow"] = True
        losses_p2 = compute_anime_v3_losses(aux_p2, eff_b, **loss_kw_g0)
        d_reg_p2 = _call_h2_delta_reg(compute_delta_flow_clean_reg, aux_p2, masks_p2, h2_cfg)
        m_reg_p2 = _call_h2_mask_reg(aux_p2, masks_p2, h2_cfg)
        total_p2 = (
            losses_p2["total_loss"]
            + float(h2_cfg["w_delta_clean_reg"]) * d_reg_p2
            + (float(h2_cfg.get("w_mask_clean_reg", 0.0)) * m_reg_p2 if m_reg_p2 is not None else 0.0)
        )
        total_p2.backward()
        twin_grad_norm = sum(float(p.grad.detach().float().norm().item()) for p in groups_map["twin"] if p.grad is not None)
        phase2_gate_grad_norm = sum(
            float(p.grad.detach().float().norm().item()) for p in groups_map["gate"] if p.grad is not None
        )
        vis_grad_norm = sum(float(p.grad.detach().float().norm().item()) for p in groups_map["vis"] if p.grad is not None)
        bb_gn_p2 = sum(
            float(p.grad.detach().float().norm().item()) for p in model_v3.backbone.parameters() if p.grad is not None
        )
        backbone_grad_norm = float(bb_gn_p1 + bb_gn_p2)
        all_grads_finite = all_grads_finite and all(
            bool(torch.isfinite(p.grad).all().item())
            for p in model_v3.parameters()
            if p.grad is not None
        )
        _clip_h2_grad_norms(groups_map, LOCKED_GRAD_CLIP_NORM)
        opt.step()
    else:
        _set_h2_phase_trainability(model_v3, groups_map, phase=2, freeze_gate_phase2=False)
        model_v3.train()
        if hasattr(model_v3, "backbone"):
            model_v3.backbone.eval()
        for step_idx in range(2):
            opt.zero_grad(set_to_none=True)
            if cm == "fullframe":
                _, _, _, aux = model_v3.forward_fullframe_crop(
                    x_grad,
                    inner_boxes=ib_grad,
                    margin=int(cmarg),
                    timestep=0.5,
                    return_aux=True,
                )
            else:
                _, _, _, aux = model_v3(x_grad, timestep=0.5, return_aux=True)
            masks_v2 = _compute_h2_clean_mask_v2_on_the_fly(
                aux["pred_base"],
                batch_g0["gt"],
                sigma=float(h2_cfg["clean_v2_sigma"]),
                tau=float(h2_cfg["clean_v2_tau"]),
                deterministic_base_label=bool(h2_cfg["deterministic_base_label"]),
                use_dark_ridge=bool(h2_cfg.get("use_dark_ridge_lines", False)),
                label_version=str(h2_cfg.get("clean_label_version", "v2")),
                v3_tau_dmg=float(h2_cfg.get("clean_v3_tau_dmg", WF35_DEFAULT_CLEAN_V3_TAU_DMG)),
                v3_tau_clean=float(h2_cfg.get("clean_v3_tau_clean", WF35_DEFAULT_CLEAN_V3_TAU_CLEAN)),
                v3_l1_clean_max=float(h2_cfg.get("clean_v3_l1_clean_max", WF35_DEFAULT_CLEAN_V3_L1_CLEAN_MAX)),
                v3_l1_dmg_min=float(h2_cfg.get("clean_v3_l1_dmg_min", WF35_DEFAULT_CLEAN_V3_L1_DMG_MIN)),
            )
            eff_b = dict(batch_g0)
            eff_b["base_s10"] = aux["pred_base"].detach()
            if str(h2_cfg.get("clean_label_version", "v2")) == "v3":
                eff_b["clean_mask"] = (1.0 - masks_v2["damaged_v2"].detach().float()).clamp(0.0, 1.0)
            else:
                eff_b["clean_mask"] = masks_v2["clean_mask_v2"].detach().float()
            denoms = compute_effective_batch_valid_denoms(eff_b)
            denoms["clean_mask"] = max(1.0, float((eff_b["clean_mask"] > 0.5).sum().item()))
            denoms["clean_mask_hw"] = tuple(int(v) for v in eff_b["gt"].shape[-2:])
            loss_kw_g0 = {
                "dists_fn": dists_fn,
                "w_dists": arm_cfg["w_dists"],
                "w_clean_anchor": arm_cfg["w_clean_anchor"],
                "w_clean_flow_anchor": 0.0,
                "w_teacher_flow": arm_cfg["w_teacher_flow"],
                "w_vis_bce": arm_cfg["w_vis_bce"],
                "teacher_exclude_clean": True,
                "teacher_grad_tau": arm_cfg["teacher_grad_tau"],
                "effective_denoms": denoms,
                "microbatch_weight": 1.0,
                "augment_enabled": False,
            }
            if bool(h2_cfg.get("teacher_use_twin_flow", False)):
                loss_kw_g0["teacher_use_twin_flow"] = True
            losses = compute_anime_v3_losses(aux, eff_b, **loss_kw_g0)
            g_loss = _call_h2_gate_loss(compute_gate_loss, aux, masks_v2, h2_cfg)
            d_reg = _call_h2_delta_reg(compute_delta_flow_clean_reg, aux, masks_v2, h2_cfg)
            m_reg = _call_h2_mask_reg(aux, masks_v2, h2_cfg)
            total = (
                losses["total_loss"]
                + float(h2_cfg["w_gate"]) * g_loss["total"]
                + float(h2_cfg["w_delta_clean_reg"]) * d_reg
                + (float(h2_cfg.get("w_mask_clean_reg", 0.0)) * m_reg if m_reg is not None else 0.0)
            )
            total.backward()
            if step_idx == 0:
                gate_diag_step0 = _compute_h2_gate_diagnostics(aux, masks_v2)
                twin_grad_norm = sum(float(p.grad.detach().float().norm().item()) for p in groups_map["twin"] if p.grad is not None)
                gate_grad_norm = sum(float(p.grad.detach().float().norm().item()) for p in groups_map["gate"] if p.grad is not None)
                phase2_gate_grad_norm = gate_grad_norm
                vis_grad_norm = sum(float(p.grad.detach().float().norm().item()) for p in groups_map["vis"] if p.grad is not None)
                backbone_grad_norm = sum(
                    float(p.grad.detach().float().norm().item()) for p in model_v3.backbone.parameters() if p.grad is not None
                )
                all_grads_finite = all(
                    bool(torch.isfinite(p.grad).all().item())
                    for p in model_v3.parameters()
                    if p.grad is not None
                )
            _clip_h2_grad_norms(groups_map, LOCKED_GRAD_CLIP_NORM)
            opt.step()
    cpu_probe_sec = float(max(0.0, (time.perf_counter() - t_step_start) / 2.0))
    backbone_sha_after = _state_dict_sha256(model_v3.backbone)
    backbone_sha_unchanged = bool(backbone_sha_before == backbone_sha_after)
    vis_grad_ok = True if (not groups_map["vis"]) else (vis_grad_norm > 0.0)
    grads_ok = bool(
        all_grads_finite
        and twin_grad_norm > 0.0
        and gate_grad_norm > 0.0
        and (phase2_gate_grad_norm == 0.0 if freeze_g_p2 else True)
        and (vis_grad_ok if freeze_g_p2 else True)
        and backbone_grad_norm == 0.0
        and backbone_sha_unchanged
    )
    del model_v3, opt, opt_gate_g0, dists_fn, x_par, x_grad, batch_g0
    gc.collect()
    if eff_dev.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3) VRAM crop=576 locked probe & deterministic overhead check
    attempts: List[Dict[str, Any]] = []
    selected_crop: Optional[int] = None
    selected_mb: Optional[int] = None
    selected_peak_mib: Optional[float] = None
    selected_sec_per_step: Optional[float] = None
    det_overhead_ratio: Optional[float] = None
    mb_probe_order = G0_MICROBATCH_PROBE_ORDER_FULLFRAME if cm == "fullframe" else G0_MICROBATCH_PROBE_ORDER
    for mb in mb_probe_order:
        probe_det_overhead: Optional[float] = None
        if vram_probe_fn is not None:
            res_vp = vram_probe_fn(576, int(mb))
            if len(res_vp) >= 4:
                ok_v, peak_mib, probe_sec, probe_det_overhead = res_vp[0], res_vp[1], float(res_vp[2]), res_vp[3]
            elif len(res_vp) >= 3:
                ok_v, peak_mib, probe_sec = res_vp[0], res_vp[1], float(res_vp[2])
            else:
                ok_v, peak_mib, probe_sec = res_vp[0], res_vp[1], cpu_probe_sec
            vram_gt_zero = True if dry_run_mock else (float(peak_mib) > 0.0)
            ok_v = bool(ok_v and math.isfinite(float(peak_mib)) and vram_gt_zero and float(peak_mib) <= G0_MAX_VRAM_MIB)
        elif dry_run_mock:
            ok_v, peak_mib, probe_sec, probe_det_overhead = True, 0.0, cpu_probe_sec, 0.0
        else:
            ok_v, peak_mib, probe_sec, probe_det_overhead = _real_cuda_h2_vram_probe(
                crop_size=576,
                microbatch=int(mb),
                backbone_ckpt=ckpt_p,
                device=eff_dev,
                arm_cfg=arm_cfg,
                context_mode=cm,
                context_margin=int(cmarg),
                lr_backbone=eff_lr_bb,
                h2_cfg=h2_cfg,
            )
        det_overhead_ratio = float(probe_det_overhead) if probe_det_overhead is not None else None
        attempts.append(
            {
                "crop_size": 576,
                "microbatch": int(mb),
                "passed": bool(ok_v),
                "peak_vram_mib": float(peak_mib),
                "sec_per_step": float(probe_sec),
                "deterministic_overhead_ratio": det_overhead_ratio,
            }
        )
        if ok_v:
            selected_crop = 576
            selected_mb = int(mb)
            selected_peak_mib = float(peak_mib)
            selected_sec_per_step = float(probe_sec)
            break

    training_determinism_fallback: Optional[Dict[str, Any]] = None
    if det_overhead_ratio is not None and math.isfinite(det_overhead_ratio) and det_overhead_ratio > WF33_G0_DET_OVERHEAD_MAX_RATIO:
        training_determinism_fallback = {
            "triggered": True,
            "cudnn_deterministic": False,
            "allow_tf32": False,
            "overhead_ratio": float(det_overhead_ratio),
            "threshold": float(WF33_G0_DET_OVERHEAD_MAX_RATIO),
        }

    g0_passed = bool(parity_passed and grads_ok and (selected_crop is not None))
    result: Dict[str, Any] = {
        "mode": "g0_probe",
        "wf_version": (
            "wf36"
            if _is_wf36_active(h2_cfg)
            else ("wf35" if _is_wf35_active(h2_cfg) else ("wf34" if _is_wf34_active(h2_cfg) else "wf33"))
        ),
        "enable_gated_residual_flow": True,
        "gate_arch_version": str(h2_cfg.get("gate_arch_version", WF34_DEFAULT_GATE_ARCH_VERSION)),
        "freeze_gate_phase2": bool(freeze_g_p2),
        "dry_run_mock": bool(dry_run_mock),
        "device": eff_dev,
        "context_mode": cm,
        "context_margin": int(cmarg),
        "wf32_crop_locked_576": True,
        "gate_base_ch": int(h2_cfg["gate_base_ch"]),
        "twin_grad_ckpt": bool(h2_cfg["twin_grad_ckpt"]),
        "lr_backbone": float(eff_lr_bb),
        "optimizer_group_lrs": optimizer_group_lrs,
        "passed": g0_passed,
        "step0_fp32_max_abs_diff": max_abs_diff,
        "step0_delta_flow_max_abs": step0_delta_flow_max_abs,
        "delta_flow_parity_passed": delta_flow_parity_passed,
        "gt_none_max_abs_diff": gt_none_max_abs_diff,
        "gt_none_gate_max_abs_diff": gt_none_gate_max_abs_diff,
        "gt_none_bit_identical": gt_none_bit_identical,
        "fullframe_crop_parity_mean_abs": ff_crop_parity_mean_abs,
        "fullframe_crop_parity_max_abs": ff_crop_parity_max_abs,
        "fullframe_crop_parity_eval": ff_crop_parity_eval,
        "parity_passed": parity_passed,
        "twin_grad_norm": twin_grad_norm,
        "gate_grad_norm": gate_grad_norm,
        "phase1_gate_grad_norm": gate_grad_norm,
        "phase2_gate_grad_norm": phase2_gate_grad_norm,
        "vis_grad_norm": vis_grad_norm,
        "backbone_grad_norm": backbone_grad_norm,
        "backbone_sha256_before": backbone_sha_before,
        "backbone_sha256_after": backbone_sha_after,
        "backbone_sha_unchanged": backbone_sha_unchanged,
        "grads_ok": grads_ok,
        "gate_diag_step0": gate_diag_step0,
        "deterministic_overhead_ratio": det_overhead_ratio,
        "training_determinism_fallback": training_determinism_fallback,
        "vram_cap_mib": G0_MAX_VRAM_MIB,
        "selected_crop_size": selected_crop,
        "selected_microbatch": selected_mb,
        "selected_grad_accum": (LOCKED_EFFECTIVE_BATCH // selected_mb) if selected_mb else None,
        "selected_peak_vram_mib": selected_peak_mib,
        "sec_per_step": selected_sec_per_step,
        "loss_config": _extract_loss_config_dict(arm_cfg),
        "attempts": attempts,
    }
    _atomic_write_json_safe(Path(out_dir) / "g0_probe_result.json", result)
    return result


def run_g0_probe(
    *,
    data_root: Path,
    out_dir: Path,
    backbone_ckpt: Optional[Path] = None,
    device: str = "cpu",
    dry_run_mock: bool = False,
    seed: int = 42,
    expected_flownet_sha256: Optional[str] = None,
    vram_probe_fn: Optional[Callable[[int, int], Tuple[bool, float]]] = None,
    teacher_exclude_clean: bool = False,
    w_teacher_flow: Optional[float] = None,
    teacher_grad_tau: float = 0.0,
    w_clean_anchor: float = DEFAULT_W_CLEAN_ANCHOR,
    w_clean_flow_anchor: float = DEFAULT_W_CLEAN_FLOW_ANCHOR,
    unfrozen_blocks: Optional[Sequence[str]] = None,
    lr_backbone: float = LOCKED_LR_BACKBONE,
    block1_grad_ckpt: bool = False,
    context_mode: str = DEFAULT_CONTEXT_MODE,
    context_margin: Optional[int] = None,
    enable_gated_residual_flow: bool = False,
    gate_base_ch: int = WF33_DEFAULT_GATE_BASE_CH,
    twin_grad_ckpt: bool = False,
    clean_v2_sigma: float = WF33_DEFAULT_CLEAN_V2_SIGMA,
    clean_v2_tau: float = WF33_DEFAULT_CLEAN_V2_TAU,
    w_gate: float = WF33_DEFAULT_W_GATE,
    w_delta_clean_reg: float = WF33_DEFAULT_W_DELTA_CLEAN_REG,
    deterministic_base_label: bool = False,
    gate_arch_version: str = WF34_DEFAULT_GATE_ARCH_VERSION,
    use_dark_ridge_lines: bool = False,
    gate_loss_mode: str = WF34_DEFAULT_GATE_LOSS_MODE,
    w_gate_hinge: float = WF34_DEFAULT_W_GATE_HINGE,
    gate_hinge_tau: float = WF34_DEFAULT_GATE_HINGE_TAU,
    lr_gate_p1: Optional[float] = None,
    wd_gate: Optional[float] = None,
    freeze_gate_phase2: bool = False,
    teacher_use_twin_flow: bool = False,
    gate_dropout: Optional[float] = None,
    w_delta_line_mult: float = WF34_DEFAULT_W_DELTA_LINE_MULT,
    w_gate_dmg: Optional[float] = None,
    w_gate_clean: Optional[float] = None,
    w_gate_clean_line: Optional[float] = None,
    clean_label_version: str = WF35_DEFAULT_CLEAN_LABEL_VERSION,
    clean_v3_tau_dmg: float = WF35_DEFAULT_CLEAN_V3_TAU_DMG,
    clean_v3_tau_clean: float = WF35_DEFAULT_CLEAN_V3_TAU_CLEAN,
    clean_v3_l1_clean_max: float = WF35_DEFAULT_CLEAN_V3_L1_CLEAN_MAX,
    clean_v3_l1_dmg_min: float = WF35_DEFAULT_CLEAN_V3_L1_DMG_MIN,
    h2_holdout_slice: str = WF35_DEFAULT_H2_HOLDOUT_SLICE,
    enable_gated_twin_mask: bool = False,
    w_mask_clean_reg: float = WF36_DEFAULT_W_MASK_CLEAN_REG,
    w_mask_tv: float = WF36_DEFAULT_W_MASK_TV,
    phase2_max_clean_nl_drift_px: Optional[float] = None,
    phase2_max_delta_l1_clean: Optional[float] = None,
) -> Dict[str, Any]:
    """Run WF #30/WF #31/WF #32/WF #33/WF #34/WF #35/WF #36 Gate 0: FP32 step-0 parity <= 1e-5, fullframe-crop parity gates, online base_flow or H2 checks, live gradients, and VRAM/timing probe."""
    import torch
    from model.IFNet_AnimeV3 import build_ifnet_anime_v3
    from model.IFNet_HDv3 import IFNet

    validate_sterile_out_dir(out_dir, mode="g0_probe")
    cm, cmarg = validate_context_config(context_mode, context_margin)
    eff_unfrozen = parse_unfrozen_blocks(unfrozen_blocks)
    eff_lr_bb = validate_lr_backbone(lr_backbone)
    eff_b1_ckpt = bool(block1_grad_ckpt)
    arm_cfg = resolve_effective_loss_config(
        "C",
        teacher_exclude_clean=teacher_exclude_clean,
        w_teacher_flow=w_teacher_flow,
        teacher_grad_tau=teacher_grad_tau,
        w_clean_anchor=w_clean_anchor,
        w_clean_flow_anchor=w_clean_flow_anchor,
    )
    if bool(enable_gated_residual_flow):
        h2_cfg = validate_h2_config(
            enable_gated_residual_flow=True,
            gate_base_ch=gate_base_ch,
            twin_grad_ckpt=twin_grad_ckpt,
            clean_v2_sigma=clean_v2_sigma,
            clean_v2_tau=clean_v2_tau,
            w_gate=w_gate,
            w_delta_clean_reg=w_delta_clean_reg,
            deterministic_base_label=deterministic_base_label,
            gate_arch_version=gate_arch_version,
            use_dark_ridge_lines=use_dark_ridge_lines,
            gate_loss_mode=gate_loss_mode,
            w_gate_hinge=w_gate_hinge,
            gate_hinge_tau=gate_hinge_tau,
            lr_gate_p1=lr_gate_p1,
            wd_gate=wd_gate,
            freeze_gate_phase2=freeze_gate_phase2,
            teacher_use_twin_flow=teacher_use_twin_flow,
            gate_dropout=gate_dropout,
            w_delta_line_mult=w_delta_line_mult,
            w_gate_dmg=w_gate_dmg,
            w_gate_clean=w_gate_clean,
            w_gate_clean_line=w_gate_clean_line,
            clean_label_version=clean_label_version,
            clean_v3_tau_dmg=clean_v3_tau_dmg,
            clean_v3_tau_clean=clean_v3_tau_clean,
            clean_v3_l1_clean_max=clean_v3_l1_clean_max,
            clean_v3_l1_dmg_min=clean_v3_l1_dmg_min,
            h2_holdout_slice=h2_holdout_slice,
            enable_gated_twin_mask=enable_gated_twin_mask,
            w_mask_clean_reg=w_mask_clean_reg,
            w_mask_tv=w_mask_tv,
            phase2_max_clean_nl_drift_px=phase2_max_clean_nl_drift_px,
            phase2_max_delta_l1_clean=phase2_max_delta_l1_clean,
        )
        return _run_g0_probe_h2(
            data_root=data_root,
            out_dir=out_dir,
            backbone_ckpt=backbone_ckpt,
            device=device,
            dry_run_mock=dry_run_mock,
            seed=seed,
            expected_flownet_sha256=expected_flownet_sha256,
            vram_probe_fn=vram_probe_fn,
            arm_cfg=arm_cfg,
            cm=cm,
            cmarg=int(cmarg),
            eff_lr_bb=eff_lr_bb,
            h2_cfg=h2_cfg,
        )

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    random.seed(int(seed))

    eff_dev = "cpu" if dry_run_mock else str(device)
    ckpt_p = _resolve_and_verify_backbone_ckpt(
        data_root=data_root,
        backbone_ckpt=backbone_ckpt,
        dry_run_mock=dry_run_mock,
        expected_flownet_sha256=expected_flownet_sha256,
    )

    # 1) Step-0 FP32 parity check vs IFNet_HDv3 (disable TF32 + deterministic cuDNN in try/finally)
    prev_cudnn_tf32 = getattr(torch.backends.cudnn, "allow_tf32", None)
    prev_matmul_tf32 = getattr(torch.backends.cuda.matmul, "allow_tf32", None)
    prev_cudnn_det = getattr(torch.backends.cudnn, "deterministic", None)
    ff_crop_parity_mean_abs: Optional[float] = None
    ff_crop_parity_max_abs: Optional[float] = None
    ff_crop_parity_eval: Optional[Dict[str, Any]] = None
    try:
        if prev_cudnn_tf32 is not None:
            torch.backends.cudnn.allow_tf32 = False
        if prev_matmul_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = False
        if prev_cudnn_det is not None:
            torch.backends.cudnn.deterministic = True
        model_v3 = build_ifnet_anime_v3(backbone_ckpt_path=ckpt_p, device=eff_dev)
        model_v3.eval()
        base_net = IFNet().to(eff_dev).eval()
        base_net.load_state_dict(model_v3.backbone.state_dict(), strict=True)

        probe_hw = 128
        x_par = torch.rand(1, 6, probe_hw, probe_hw, device=eff_dev, dtype=torch.float32)
        with torch.no_grad():
            _, _, m_v3 = model_v3(x_par, timestep=0.5, return_aux=False)
            _, _, m_base = base_net(x_par, timestep=0.5, scale_list=[16, 8, 4, 2, 1])
            max_abs_diff = float((m_v3[4] - m_base[4]).abs().max().item())
        parity_passed = bool(math.isfinite(max_abs_diff) and max_abs_diff <= STEP0_FP32_PARITY_MAX_ABS)
        del base_net

        if cm == "fullframe":
            # Also verify forward_fullframe_crop parity against fullframe forward() under TF32-off determinism
            _configure_arm_trainability(model_v3, arm_cfg, unfrozen_blocks=eff_unfrozen)
            model_v3.eval()
            if dry_run_mock or (not eff_dev.startswith("cuda")):
                ff_h, ff_w, inner_cs, bx0, by0 = 192, 224, 64, 70, 62
            else:
                ff_h, ff_w, inner_cs, bx0, by0 = 1080, 1920, 576, 672, 252
            x_ff_par = torch.rand(1, 6, ff_h, ff_w, device=eff_dev, dtype=torch.float32)
            ib_par = torch.tensor([[bx0, by0, inner_cs, inner_cs]], dtype=torch.int64)
            with torch.no_grad():
                _, _, m_ff_full = model_v3(x_ff_par, timestep=0.5, orig_hw=(ff_h, ff_w), return_aux=False)
                _, _, m_ff_crop, _ = model_v3.forward_fullframe_crop(
                    x_ff_par,
                    inner_boxes=ib_par,
                    margin=int(cmarg),
                    timestep=0.5,
                    orig_hw=(ff_h, ff_w),
                    return_aux=True,
                    block1_grad_ckpt=eff_b1_ckpt,
                )
                diff_ff = (m_ff_crop[4] - m_ff_full[4][:, :, by0 : by0 + inner_cs, bx0 : bx0 + inner_cs]).abs()
                ff_crop_parity_mean_abs = float(diff_ff.mean().item())
                ff_crop_parity_max_abs = float(diff_ff.max().item())
            del x_ff_par, m_ff_full, m_ff_crop, diff_ff
            ff_crop_parity_eval = evaluate_fullframe_crop_parity(ff_crop_parity_mean_abs, ff_crop_parity_max_abs)
            if not bool(ff_crop_parity_eval["passed"]):
                parity_passed = False
    finally:
        if prev_cudnn_tf32 is not None:
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        if prev_matmul_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        if prev_cudnn_det is not None:
            torch.backends.cudnn.deterministic = prev_cudnn_det

    # 2) Live finite gradients check on full Arm C (+ optional online base_flow residual & overhead)
    _configure_arm_trainability(model_v3, arm_cfg, unfrozen_blocks=eff_unfrozen)
    model_v3.train()
    dists_fn = build_dists_loss_fn(device=eff_dev, dry_run_mock=dry_run_mock)
    param_groups = build_locked_optimizer_param_groups(model_v3, lr_backbone=eff_lr_bb)
    optimizer_group_lrs = _summarize_optimizer_group_lrs(param_groups)
    opt = torch.optim.AdamW(param_groups)
    opt.zero_grad(set_to_none=True)
    use_amp_g0 = (not dry_run_mock) and eff_dev.startswith("cuda") and torch.cuda.is_available()
    base_anchor_g0 = None
    step0_anchor_residual: Optional[Dict[str, float]] = None
    anchor_online_overhead_sec: Optional[float] = None
    anchor_online_overhead_ratio: Optional[float] = None
    if float(arm_cfg["w_clean_flow_anchor"]) > 0.0:
        base_anchor_g0 = _build_frozen_base_anchor_model(
            backbone_ckpt=ckpt_p,
            device=eff_dev,
            reference_model=model_v3,
        )
    if cm == "fullframe":
        grad_ff_h, grad_ff_w, grad_cs, g_x0, g_y0 = 192, 224, 64, 70, 62
        x_grad = torch.rand(1, 6, grad_ff_h, grad_ff_w, device=eff_dev, dtype=torch.float32)
        ib_grad = torch.tensor([[g_x0, g_y0, grad_cs, grad_cs]], dtype=torch.int64)
        t_fwd_start = time.perf_counter()
        with torch.amp.autocast(device_type=("cuda" if use_amp_g0 else "cpu"), dtype=torch.float16, enabled=use_amp_g0):
            _, _, _, aux = model_v3.forward_fullframe_crop(
                x_grad,
                inner_boxes=ib_grad,
                margin=int(cmarg),
                timestep=0.5,
                return_aux=True,
                block1_grad_ckpt=eff_b1_ckpt,
            )
        fwd_train_sec = float(max(0.0, time.perf_counter() - t_fwd_start))
        grad_hw = grad_cs
        x_for_anchor = x_grad
        ib_for_anchor = ib_grad
    else:
        t_fwd_start = time.perf_counter()
        with torch.amp.autocast(device_type=("cuda" if use_amp_g0 else "cpu"), dtype=torch.float16, enabled=use_amp_g0):
            _, _, _, aux = model_v3(x_par, timestep=0.5, return_aux=True)
        fwd_train_sec = float(max(0.0, time.perf_counter() - t_fwd_start))
        grad_hw = probe_hw
        x_for_anchor = x_par
        ib_for_anchor = None
    h_half = grad_hw // 2
    cm_g0 = torch.ones(1, 1, h_half, h_half, device=eff_dev)
    cm_g0[:, :, : h_half // 2, :] = 0.0
    batch_g0 = {
        "gt": torch.rand(1, 3, grad_hw, grad_hw, device=eff_dev),
        "base_s10": torch.rand(1, 3, grad_hw, grad_hw, device=eff_dev),
        "teacher_flow_t0": torch.randn(1, 2, h_half, h_half, device=eff_dev),
        "teacher_flow_t1": torch.randn(1, 2, h_half, h_half, device=eff_dev),
        "valid_ba": torch.ones(1, 1, h_half, h_half, device=eff_dev),
        "valid_bc": torch.ones(1, 1, h_half, h_half, device=eff_dev),
        "vis_target": torch.ones(1, 2, h_half, h_half, device=eff_dev),
        "vis_valid": torch.ones(1, 2, h_half, h_half, device=eff_dev),
        "clean_mask": cm_g0,
    }
    if base_anchor_g0 is not None:
        t_anc_start = time.perf_counter()
        bf0_g0, bf1_g0 = _compute_online_base_flow(
            base_anchor_g0,
            x_for_anchor,
            context_mode=cm,
            inner_boxes=ib_for_anchor,
            context_margin=int(cmarg),
            use_amp=use_amp_g0,
        )
        anchor_online_overhead_sec = float(max(0.0, time.perf_counter() - t_anc_start))
        batch_g0["base_flow_t0"] = bf0_g0
        batch_g0["base_flow_t1"] = bf1_g0
        step0_anchor_residual = _compute_step0_anchor_residual_stats(
            aux["flow_list"][-1],
            bf0_g0,
            bf1_g0,
            cm_g0,
        )
    denoms = compute_effective_batch_valid_denoms(batch_g0)
    losses = compute_anime_v3_losses(
        aux,
        batch_g0,
        dists_fn=dists_fn,
        w_dists=arm_cfg["w_dists"],
        w_clean_anchor=arm_cfg["w_clean_anchor"],
        w_clean_flow_anchor=arm_cfg["w_clean_flow_anchor"],
        w_teacher_flow=arm_cfg["w_teacher_flow"],
        w_vis_bce=arm_cfg["w_vis_bce"],
        teacher_exclude_clean=arm_cfg["teacher_exclude_clean"],
        teacher_grad_tau=arm_cfg["teacher_grad_tau"],
        effective_denoms=denoms,
        microbatch_weight=1.0,
        augment_enabled=False,
    )
    trainable_params_g0 = [p for p in model_v3.parameters() if p.requires_grad]
    g0_component_grad_norms = _compute_component_grad_norms(losses, arm_cfg, trainable_params_g0)
    t_bwd_start = time.perf_counter()
    losses["total_loss"].backward()
    cpu_probe_sec = float(max(0.0, time.perf_counter() - t_bwd_start))
    if anchor_online_overhead_sec is not None and (dry_run_mock or (not eff_dev.startswith("cuda"))):
        base_step_sec = max(1e-9, fwd_train_sec + cpu_probe_sec)
        anchor_online_overhead_ratio = float(anchor_online_overhead_sec / base_step_sec)
    vis_grad_norm = sum(
        float(p.grad.detach().float().norm().item())
        for mod in (model_v3.vis2, model_v3.vis3, model_v3.vis4)
        for p in mod.parameters()
        if p.grad is not None
    )
    bb_trainable_grad_norm = sum(
        float(p.grad.detach().float().norm().item())
        for bname in eff_unfrozen
        for p in getattr(model_v3.backbone, bname).parameters()
        if p.grad is not None
    )
    block1_grad_norm = sum(
        float(p.grad.detach().float().norm().item())
        for p in model_v3.backbone.block1.parameters()
        if p.grad is not None
    )
    frozen_block_names = tuple(b for b in ("encode", "block0", "block1") if b not in eff_unfrozen)
    frozen_early_blocks_zero_grad = all(
        (p.grad is None)
        for bname in frozen_block_names
        for p in getattr(model_v3.backbone, bname).parameters()
    )
    all_grads_finite = all(
        bool(torch.isfinite(p.grad).all().item())
        for p in model_v3.parameters()
        if p.grad is not None
    )
    block1_grad_ok = (block1_grad_norm > 0.0) if ("block1" in eff_unfrozen) else (block1_grad_norm == 0.0)
    step0_anchor_residual_passed = True
    if step0_anchor_residual is not None:
        step0_anchor_residual_passed = bool(
            math.isfinite(float(step0_anchor_residual["mean_px"]))
            and math.isfinite(float(step0_anchor_residual["max_px"]))
            and float(step0_anchor_residual["mean_px"]) <= WF32_G0_STEP0_ANCHOR_MEAN_MAX
            and float(step0_anchor_residual["max_px"]) <= WF32_G0_STEP0_ANCHOR_MAX_MAX
        )
    grads_ok = bool(
        all_grads_finite
        and vis_grad_norm > 0.0
        and bb_trainable_grad_norm > 0.0
        and block1_grad_ok
        and frozen_early_blocks_zero_grad
    )
    if base_anchor_g0 is not None:
        del base_anchor_g0
    del model_v3, opt, losses, aux, batch_g0, dists_fn, cm_g0, x_par
    gc.collect()
    if eff_dev.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3) VRAM crop probe: WF #32 non-default locks crop=576 (0 fallback 512..320; #768);
    #    legacy WF #30/31 keeps 576 -> 512 -> 448 -> 384 -> 320.
    wf32_nondefault = _is_wf32_nondefault_config(
        w_clean_flow_anchor=arm_cfg["w_clean_flow_anchor"],
        unfrozen_blocks=eff_unfrozen,
        lr_backbone=eff_lr_bb,
        block1_grad_ckpt=eff_b1_ckpt,
    )
    crop_probe_order: Tuple[int, ...] = (576,) if wf32_nondefault else G0_CROP_PROBE_ORDER
    attempts: List[Dict[str, Any]] = []
    selected_crop: Optional[int] = None
    selected_mb: Optional[int] = None
    selected_peak_mib: Optional[float] = None
    selected_sec_per_step: Optional[float] = None
    mb_probe_order = G0_MICROBATCH_PROBE_ORDER_FULLFRAME if cm == "fullframe" else G0_MICROBATCH_PROBE_ORDER

    for csz in crop_probe_order:
        if selected_crop is not None:
            break
        for mb in mb_probe_order:
            probe_sec: float = cpu_probe_sec
            probe_overhead: Optional[float] = None
            if vram_probe_fn is not None:
                res_vp = vram_probe_fn(int(csz), int(mb))
                has_explicit_overhead = False
                if len(res_vp) >= 4:
                    ok_v, peak_mib, probe_sec, probe_overhead = res_vp[0], res_vp[1], float(res_vp[2]), res_vp[3]
                    has_explicit_overhead = True
                elif len(res_vp) >= 3:
                    ok_v, peak_mib, probe_sec = res_vp[0], res_vp[1], float(res_vp[2])
                else:
                    ok_v, peak_mib = res_vp[0], res_vp[1]
                ok_v = bool(ok_v and math.isfinite(float(peak_mib)) and float(peak_mib) <= G0_MAX_VRAM_MIB)
                if has_explicit_overhead:
                    anchor_online_overhead_ratio = float(probe_overhead) if probe_overhead is not None else None
            elif dry_run_mock or (not eff_dev.startswith("cuda")):
                # CPU / mock deterministic probe without GPU
                ok_v, peak_mib, probe_sec = True, 0.0, cpu_probe_sec
            else:
                ok_v, peak_mib, probe_sec, probe_overhead = _real_cuda_arm_c_vram_probe(
                    crop_size=csz,
                    microbatch=mb,
                    backbone_ckpt=ckpt_p,
                    device=eff_dev,
                    arm_cfg=arm_cfg,
                    context_mode=cm,
                    context_margin=cmarg,
                    unfrozen_blocks=eff_unfrozen,
                    lr_backbone=eff_lr_bb,
                    block1_grad_ckpt=eff_b1_ckpt,
                )
                anchor_online_overhead_ratio = float(probe_overhead) if probe_overhead is not None else None
            attempts.append(
                {
                    "crop_size": int(csz),
                    "microbatch": int(mb),
                    "passed": bool(ok_v),
                    "peak_vram_mib": float(peak_mib),
                    "sec_per_step": float(probe_sec),
                    **({"anchor_online_overhead_ratio": float(probe_overhead)} if probe_overhead is not None else {}),
                }
            )
            if ok_v:
                selected_crop = int(csz)
                selected_mb = int(mb)
                selected_peak_mib = float(peak_mib)
                selected_sec_per_step = float(probe_sec)
                break

    anchor_overhead_passed = True
    if float(arm_cfg["w_clean_flow_anchor"]) > 0.0:
        anchor_overhead_passed = bool(
            anchor_online_overhead_ratio is not None
            and math.isfinite(float(anchor_online_overhead_ratio))
            and float(anchor_online_overhead_ratio) <= WF32_G0_ANCHOR_OVERHEAD_MAX_RATIO
        )
    g0_passed = bool(
        parity_passed
        and grads_ok
        and step0_anchor_residual_passed
        and anchor_overhead_passed
        and (selected_crop is not None)
    )
    result: Dict[str, Any] = {
        "mode": "g0_probe",
        "wf30_plan_digest_prefix": WF30_PLAN_DIGEST_PREFIX,
        "dry_run_mock": bool(dry_run_mock),
        "device": eff_dev,
        "context_mode": cm,
        "context_margin": int(cmarg),
        "wf32_crop_locked_576": bool(wf32_nondefault),
        "unfrozen_blocks": list(eff_unfrozen),
        "lr_backbone": float(eff_lr_bb),
        "block1_grad_ckpt": bool(eff_b1_ckpt),
        "optimizer_group_lrs": optimizer_group_lrs,
        "passed": g0_passed,
        "step0_fp32_max_abs_diff": max_abs_diff,
        "fullframe_crop_parity_mean_abs": ff_crop_parity_mean_abs,
        "fullframe_crop_parity_max_abs": ff_crop_parity_max_abs,
        "fullframe_crop_parity_eval": ff_crop_parity_eval,
        "fullframe_crop_parity_status": ff_crop_parity_eval["status"] if ff_crop_parity_eval is not None else None,
        "fullframe_crop_parity_hold_for_24train_confirm": (
            bool(ff_crop_parity_eval["hold_for_24train_confirm"]) if ff_crop_parity_eval is not None else False
        ),
        "parity_passed": parity_passed,
        "step0_anchor_residual": step0_anchor_residual,
        "step0_anchor_residual_passed": step0_anchor_residual_passed,
        "anchor_online_overhead_sec": anchor_online_overhead_sec,
        "anchor_online_overhead_ratio": anchor_online_overhead_ratio,
        "anchor_online_overhead_max_ratio": WF32_G0_ANCHOR_OVERHEAD_MAX_RATIO,
        "anchor_online_overhead_passed": anchor_overhead_passed,
        "vis_grad_norm": vis_grad_norm,
        "bb_trainable_grad_norm": bb_trainable_grad_norm,
        "block1_grad_norm": block1_grad_norm,
        "frozen_early_blocks_zero_grad": frozen_early_blocks_zero_grad,
        "grad_norms_step0": g0_component_grad_norms,
        "grads_ok": grads_ok,
        "vram_cap_mib": G0_MAX_VRAM_MIB,
        "selected_crop_size": selected_crop,
        "selected_microbatch": selected_mb,
        "selected_grad_accum": (LOCKED_EFFECTIVE_BATCH // selected_mb) if selected_mb else None,
        "selected_peak_vram_mib": selected_peak_mib,
        "sec_per_step": selected_sec_per_step,
        "loss_config": _extract_loss_config_dict(arm_cfg),
        "attempts": attempts,
    }
    _atomic_write_json_safe(Path(out_dir) / "g0_probe_result.json", result)
    return result


def _real_cuda_arm_c_vram_probe(
    *,
    crop_size: int,
    microbatch: int,
    backbone_ckpt: Optional[Path],
    device: str,
    arm_cfg: Optional[Mapping[str, Any]] = None,
    context_mode: str = DEFAULT_CONTEXT_MODE,
    context_margin: Optional[int] = None,
    unfrozen_blocks: Optional[Sequence[str]] = None,
    lr_backbone: float = LOCKED_LR_BACKBONE,
    block1_grad_ckpt: bool = False,
) -> Tuple[bool, float, float, Optional[float]]:
    """Measure real CUDA peak VRAM, clean sec_per_step & synchronized anchor overhead ratio for full Arm C."""
    import torch
    from model.IFNet_AnimeV3 import build_ifnet_anime_v3

    cm, cmarg = validate_context_config(context_mode, context_margin)
    eff_unfrozen = parse_unfrozen_blocks(unfrozen_blocks)
    eff_lr_bb = validate_lr_backbone(lr_backbone)
    eff_b1_ckpt = bool(block1_grad_ckpt)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model = None
    base_anchor_model = None
    opt = None
    dists_fn = None
    ema_sd = None
    try:
        model = build_ifnet_anime_v3(backbone_ckpt_path=backbone_ckpt, device=device)
        eff_arm_cfg = dict(arm_cfg) if arm_cfg is not None else resolve_effective_loss_config("C")
        _configure_arm_trainability(model, eff_arm_cfg, unfrozen_blocks=eff_unfrozen)
        model.train()
        w_cfa = float(eff_arm_cfg.get("w_clean_flow_anchor", DEFAULT_W_CLEAN_FLOW_ANCHOR))
        if w_cfa > 0.0:
            base_anchor_model = _build_frozen_base_anchor_model(
                backbone_ckpt=backbone_ckpt,
                device=device,
                reference_model=model,
            )
        dists_fn = build_dists_loss_fn(device=device, dry_run_mock=False)
        opt = torch.optim.AdamW(build_locked_optimizer_param_groups(model, lr_backbone=eff_lr_bb))
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        h_half = crop_size // 2
        if cm == "fullframe":
            x = torch.rand(microbatch, 6, 1080, 1920, device=device)
            inner_boxes = torch.tensor([[672, 252, int(crop_size), int(crop_size)] for _ in range(microbatch)], dtype=torch.int64)
        else:
            x = torch.rand(microbatch, 6, crop_size, crop_size, device=device)
            inner_boxes = None
        cm_vram = torch.ones(microbatch, 1, h_half, h_half, device=device)
        cm_vram[:, :, : h_half // 2, :] = 0.0
        batch = {
            "gt": torch.rand(microbatch, 3, crop_size, crop_size, device=device),
            "base_s10": torch.rand(microbatch, 3, crop_size, crop_size, device=device),
            "teacher_flow_t0": torch.randn(microbatch, 2, h_half, h_half, device=device),
            "teacher_flow_t1": torch.randn(microbatch, 2, h_half, h_half, device=device),
            "valid_ba": torch.ones(microbatch, 1, h_half, h_half, device=device),
            "valid_bc": torch.ones(microbatch, 1, h_half, h_half, device=device),
            "vis_target": torch.ones(microbatch, 2, h_half, h_half, device=device),
            "vis_valid": torch.ones(microbatch, 2, h_half, h_half, device=device),
            "clean_mask": cm_vram,
        }

        def _forward_and_loss(mb_w: float = 1.0, *, enable_anchor: bool = True) -> Dict[str, Any]:
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
                if cm == "fullframe":
                    _, _, _, aux = model.forward_fullframe_crop(
                        x,
                        inner_boxes=inner_boxes,
                        margin=int(cmarg),
                        timestep=0.5,
                        return_aux=True,
                        block1_grad_ckpt=eff_b1_ckpt,
                    )
                else:
                    _, _, _, aux = model(x, timestep=0.5, return_aux=True)
            eff_b = dict(batch)
            use_anc = bool(enable_anchor and base_anchor_model is not None and w_cfa > 0.0)
            if use_anc:
                bf0, bf1 = _compute_online_base_flow(
                    base_anchor_model,
                    x,
                    context_mode=cm,
                    inner_boxes=inner_boxes,
                    context_margin=int(cmarg),
                    use_amp=True,
                )
                eff_b["base_flow_t0"] = bf0
                eff_b["base_flow_t1"] = bf1
            denoms = compute_effective_batch_valid_denoms(eff_b)
            return compute_anime_v3_losses(
                aux,
                eff_b,
                dists_fn=dists_fn,
                w_dists=eff_arm_cfg["w_dists"],
                w_clean_anchor=eff_arm_cfg.get("w_clean_anchor", DEFAULT_W_CLEAN_ANCHOR),
                w_clean_flow_anchor=(w_cfa if use_anc else 0.0),
                w_teacher_flow=eff_arm_cfg["w_teacher_flow"],
                w_vis_bce=eff_arm_cfg["w_vis_bce"],
                teacher_exclude_clean=eff_arm_cfg.get("teacher_exclude_clean", False),
                teacher_grad_tau=eff_arm_cfg.get("teacher_grad_tau", 0.0),
                effective_denoms=denoms,
                microbatch_weight=mb_w,
                augment_enabled=False,
            )

        # Pass 1: include step-0 pixel-vs-DISTS & per-component grad diagnostics in peak VRAM measurement
        opt.zero_grad(set_to_none=True)
        losses = _forward_and_loss(1.0)
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        _ = compute_grad_norm_ratio_and_cosine(
            losses["loss_charb"] + losses["loss_lap"],
            losses["loss_dists"],
            trainable_params,
        )
        _ = _compute_component_grad_norms(losses, eff_arm_cfg, trainable_params)
        scaler.scale(losses["total_loss"]).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), LOCKED_GRAD_CLIP_NORM)
        scaler.step(opt)
        scaler.update()
        del losses

        # Pass 2: measure clean steady-state sec_per_step & synchronized interleaved anchor overhead ratio (#779)
        def _timed_cuda_step(*, enable_anchor: bool) -> float:
            torch.cuda.synchronize(device)
            t_start = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            losses_step = _forward_and_loss(1.0, enable_anchor=enable_anchor)
            scaler.scale(losses_step["total_loss"]).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), LOCKED_GRAD_CLIP_NORM)
            scaler.step(opt)
            scaler.update()
            del losses_step
            torch.cuda.synchronize(device)
            return float(max(0.0, time.perf_counter() - t_start))

        grad_accum = max(1, LOCKED_EFFECTIVE_BATCH // max(1, int(microbatch)))
        cuda_anchor_overhead_ratio: Optional[float] = None
        if base_anchor_model is not None and w_cfa > 0.0:
            with_times: List[float] = []
            overhead_ratios: List[float] = []
            for first_anc, second_anc in ((True, False), (False, True), (True, False)):
                t_first = _timed_cuda_step(enable_anchor=first_anc)
                t_second = _timed_cuda_step(enable_anchor=second_anc)
                t_with = t_first if first_anc else t_second
                t_without = t_second if first_anc else t_first
                with_times.append(t_with)
                overhead_ratios.append(float(max(0.0, (t_with - t_without) / max(1e-9, t_without))))
            mb_elapsed = float(np.median(with_times))
            cuda_anchor_overhead_ratio = float(np.median(overhead_ratios))
        else:
            mb_elapsed = _timed_cuda_step(enable_anchor=False)
        est_sec_per_step = mb_elapsed * float(grad_accum)

        peak_mib = float(max(torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device))) / (1024.0 * 1024.0)

        # WF #31 R2: if 6300 < peak_mib <= 6795, run 2 additional full EMA + AdamW + grad_accum optimizer steps
        if G0_VRAM_EXTRA_PROBE_THRESH_MIB < peak_mib <= G0_MAX_VRAM_MIB:
            ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            for extra_step in range(2):
                opt.zero_grad(set_to_none=True)
                for _ in range(grad_accum):
                    losses_e = _forward_and_loss(1.0 / float(grad_accum), enable_anchor=True)
                    scaler.scale(losses_e["total_loss"]).backward()
                    del losses_e
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), LOCKED_GRAD_CLIP_NORM)
                scaler.step(opt)
                scaler.update()
                _update_ema(ema_sd, model, decay=compute_ema_decay(extra_step))
            torch.cuda.synchronize(device)
            peak_mib = float(max(torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device))) / (1024.0 * 1024.0)

        return (peak_mib <= G0_MAX_VRAM_MIB), peak_mib, est_sec_per_step, cuda_anchor_overhead_ratio
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            return False, float("inf"), float("nan"), None
        raise
    finally:
        del model, base_anchor_model, opt, dists_fn, ema_sd
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# --------------------------------------------------------------------------- Core Training Loop (G1 / G2 / Full)


def _run_training_loop(
    *,
    mode: str,
    arm: str,
    train_rows: Sequence[Mapping[str, Any]],
    data_root: Path,
    patch_root: Path,
    out_dir: Path,
    teacher_manifest: Optional[Mapping[str, Any]],
    teacher_shards_root: Optional[Path],
    backbone_ckpt: Optional[Path],
    device: str,
    dry_run_mock: bool,
    crop_size: int,
    effective_batch: int,
    microbatch: int,
    total_steps: int,
    augment: bool,
    seed: int,
    num_workers: int,
    prefetch_factor: int,
    pin_memory: bool,
    resume: bool,
    save_every_steps: int,
    max_steps_override: Optional[int] = None,
    expected_flownet_sha256: Optional[str] = None,
    teacher_exclude_clean: bool = False,
    w_teacher_flow: Optional[float] = None,
    teacher_grad_tau: float = 0.0,
    w_clean_anchor: float = DEFAULT_W_CLEAN_ANCHOR,
    w_clean_flow_anchor: float = DEFAULT_W_CLEAN_FLOW_ANCHOR,
    unfrozen_blocks: Optional[Sequence[str]] = None,
    lr_backbone: float = LOCKED_LR_BACKBONE,
    fullframe_base_cache_dir: Optional[Path | str] = None,
    verify_cache_bit_equal_dir: Optional[Path | str] = None,
    block1_grad_ckpt: bool = False,
    context_mode: str = DEFAULT_CONTEXT_MODE,
    context_margin: Optional[int] = None,
    eval_frames_dir: Optional[Path | str] = None,
    train_fullframe_dir: Optional[Path | str] = None,
    enforce_exact_counts: bool = True,
    enable_gated_residual_flow: bool = False,
    gate_base_ch: int = WF33_DEFAULT_GATE_BASE_CH,
    twin_grad_ckpt: bool = False,
    gate_warmup_steps: int = WF33_DEFAULT_GATE_WARMUP_STEPS,
    mixed_crop_ratio: float = WF33_DEFAULT_MIXED_CROP_RATIO,
    train_series_filter: str = "",
    clean_v2_sigma: float = WF33_DEFAULT_CLEAN_V2_SIGMA,
    clean_v2_tau: float = WF33_DEFAULT_CLEAN_V2_TAU,
    w_gate: float = WF33_DEFAULT_W_GATE,
    w_delta_clean_reg: float = WF33_DEFAULT_W_DELTA_CLEAN_REG,
    deterministic_base_label: bool = False,
    gate_arch_version: str = WF34_DEFAULT_GATE_ARCH_VERSION,
    use_dark_ridge_lines: bool = False,
    gate_loss_mode: str = WF34_DEFAULT_GATE_LOSS_MODE,
    w_gate_hinge: float = WF34_DEFAULT_W_GATE_HINGE,
    gate_hinge_tau: float = WF34_DEFAULT_GATE_HINGE_TAU,
    lr_gate_p1: Optional[float] = None,
    wd_gate: Optional[float] = None,
    freeze_gate_phase2: bool = False,
    teacher_use_twin_flow: bool = False,
    gate_dropout: Optional[float] = None,
    w_delta_line_mult: float = WF34_DEFAULT_W_DELTA_LINE_MULT,
    phase1_min_auc: float = WF34_DEFAULT_PHASE1_MIN_AUC,
    phase1_min_g_dmg: float = WF34_DEFAULT_PHASE1_MIN_G_DMG,
    phase1_max_g_cln_line: float = WF34_DEFAULT_PHASE1_MAX_G_CLN_LINE,
    phase2_max_clean_line_drift_px: float = WF34_DEFAULT_PHASE2_MAX_CLEAN_LINE_DRIFT_PX,
    w_gate_dmg: Optional[float] = None,
    w_gate_clean: Optional[float] = None,
    w_gate_clean_line: Optional[float] = None,
    clean_label_version: str = WF35_DEFAULT_CLEAN_LABEL_VERSION,
    clean_v3_tau_dmg: float = WF35_DEFAULT_CLEAN_V3_TAU_DMG,
    clean_v3_tau_clean: float = WF35_DEFAULT_CLEAN_V3_TAU_CLEAN,
    clean_v3_l1_clean_max: float = WF35_DEFAULT_CLEAN_V3_L1_CLEAN_MAX,
    clean_v3_l1_dmg_min: float = WF35_DEFAULT_CLEAN_V3_L1_DMG_MIN,
    h2_holdout_slice: str = WF35_DEFAULT_H2_HOLDOUT_SLICE,
    phase1_lpips_gate_json: Optional[Path | str] = None,
    enable_gated_twin_mask: bool = False,
    w_mask_clean_reg: float = WF36_DEFAULT_W_MASK_CLEAN_REG,
    w_mask_tv: float = WF36_DEFAULT_W_MASK_TV,
    phase2_max_clean_nl_drift_px: Optional[float] = None,
    phase2_max_delta_l1_clean: Optional[float] = None,
    init_from_phase1_state: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Portable training loop with effective-batch valid-pixel normalization, FP16 AMP, EMA warmup, H2 2-phase anti-collapse, & atomic resume."""
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from model.IFNet_AnimeV3 import build_ifnet_anime_v3, save_anime_v3_checkpoint

    eff_max_steps_override = validate_max_steps_override(max_steps_override)
    if effective_batch < 1 or microbatch < 1 or microbatch > effective_batch:
        raise ValueError(f"effective_batch={effective_batch} dan microbatch={microbatch} tidak valid.")
    if (not dry_run_mock) and int(effective_batch) != LOCKED_EFFECTIVE_BATCH:
        raise ValueError(
            f"effective_batch terkunci pada {LOCKED_EFFECTIVE_BATCH} untuk mode non-mock, diterima: {effective_batch}"
        )
    validate_sterile_out_dir(out_dir, mode=mode)
    cm, cmarg = validate_context_config(context_mode, context_margin)
    if cm == "patch" and (fullframe_base_cache_dir is not None or verify_cache_bit_equal_dir is not None):
        raise ValueError(
            "--fullframe-base-cache-dir dan --verify-cache-bit-equal-dir hanya valid pada --context-mode fullframe "
            "(fail-closed pada --context-mode patch)."
        )
    eff_unfrozen = parse_unfrozen_blocks(unfrozen_blocks)
    eff_lr_bb = validate_lr_backbone(lr_backbone)
    eff_b1_ckpt = bool(block1_grad_ckpt)
    h2_enabled = bool(enable_gated_residual_flow)
    h2_cfg = validate_h2_config(
        enable_gated_residual_flow=h2_enabled,
        gate_base_ch=gate_base_ch,
        twin_grad_ckpt=twin_grad_ckpt,
        gate_warmup_steps=gate_warmup_steps,
        mixed_crop_ratio=mixed_crop_ratio,
        train_series_filter=train_series_filter,
        clean_v2_sigma=clean_v2_sigma,
        clean_v2_tau=clean_v2_tau,
        w_gate=w_gate,
        w_delta_clean_reg=w_delta_clean_reg,
        deterministic_base_label=deterministic_base_label,
        gate_arch_version=gate_arch_version,
        use_dark_ridge_lines=use_dark_ridge_lines,
        gate_loss_mode=gate_loss_mode,
        w_gate_hinge=w_gate_hinge,
        gate_hinge_tau=gate_hinge_tau,
        lr_gate_p1=lr_gate_p1,
        wd_gate=wd_gate,
        freeze_gate_phase2=freeze_gate_phase2,
        teacher_use_twin_flow=teacher_use_twin_flow,
        gate_dropout=gate_dropout,
        w_delta_line_mult=w_delta_line_mult,
        phase1_min_auc=phase1_min_auc,
        phase1_min_g_dmg=phase1_min_g_dmg,
        phase1_max_g_cln_line=phase1_max_g_cln_line,
        phase2_max_clean_line_drift_px=phase2_max_clean_line_drift_px,
        w_gate_dmg=w_gate_dmg,
        w_gate_clean=w_gate_clean,
        w_gate_clean_line=w_gate_clean_line,
        clean_label_version=clean_label_version,
        clean_v3_tau_dmg=clean_v3_tau_dmg,
        clean_v3_tau_clean=clean_v3_tau_clean,
        clean_v3_l1_clean_max=clean_v3_l1_clean_max,
        clean_v3_l1_dmg_min=clean_v3_l1_dmg_min,
        h2_holdout_slice=h2_holdout_slice,
        enable_gated_twin_mask=enable_gated_twin_mask,
        w_mask_clean_reg=w_mask_clean_reg,
        w_mask_tv=w_mask_tv,
        phase2_max_clean_nl_drift_px=phase2_max_clean_nl_drift_px,
        phase2_max_delta_l1_clean=phase2_max_delta_l1_clean,
    )
    eff_wf_version = (
        "wf36"
        if _is_wf36_active(h2_cfg)
        else ("wf35" if _is_wf35_active(h2_cfg) else ("wf34" if _is_wf34_active(h2_cfg) else ("wf33" if h2_enabled else "wf32")))
    )

    eff_dev = "cpu" if dry_run_mock else str(device)
    use_amp = (not dry_run_mock) and eff_dev.startswith("cuda") and torch.cuda.is_available()
    arm_cfg = resolve_effective_loss_config(
        arm,
        teacher_exclude_clean=teacher_exclude_clean,
        w_teacher_flow=w_teacher_flow,
        teacher_grad_tau=teacher_grad_tau,
        w_clean_anchor=w_clean_anchor,
        w_clean_flow_anchor=w_clean_flow_anchor,
    )
    if float(arm_cfg["w_clean_flow_anchor"]) > 0.0 and bool(augment):
        raise ValueError(
            "w_clean_flow_anchor > 0.0 tidak diizinkan bersama augment=True (fail-closed)."
        )
    loss_cfg_dict = _extract_loss_config_dict(arm_cfg)

    ckpt_p = _resolve_and_verify_backbone_ckpt(
        data_root=data_root,
        backbone_ckpt=backbone_ckpt,
        dry_run_mock=dry_run_mock,
        expected_flownet_sha256=expected_flownet_sha256,
    )
    if ckpt_p is not None and Path(ckpt_p).is_file():
        backbone_sha = _sha256_file(Path(ckpt_p))
    else:
        backbone_sha = f"mock_seed_{int(seed)}"

    # WF #36 Rev 3 (#828): pre-flight validation of --init-from-phase1-state MUST run BEFORE out_dir.mkdir &
    # --no-resume cleanup so overlapping/invalid phase1_dir fails closed without deleting a single file.
    freeze_gate_p2 = bool(h2_cfg["freeze_gate_phase2"]) if h2_enabled else False
    p1_init_dir: Optional[Path] = None
    p1_init_gw: int = 0
    p1_init_state_p: Optional[Path] = None
    p1_init_ema_p: Optional[Path] = None
    if init_from_phase1_state is not None:
        if resume:
            raise ValueError(
                "Flag --init-from-phase1-state ditolak fail-closed (WF #36): tidak boleh dipakai bersamaan dengan --resume (gunakan --no-resume)."
            )
        p1_init_dir = Path(init_from_phase1_state).resolve()
        out_r = Path(out_dir).resolve()
        if p1_init_dir == out_r or (p1_init_dir in out_r.parents) or (out_r in p1_init_dir.parents):
            raise ValueError(
                f"Flag --init-from-phase1-state ditolak fail-closed (WF #36, #821/#828): phase1_dir ({p1_init_dir}) "
                f"tidak boleh sama atau bertumpuk parent/child dengan out_dir ({out_r})."
            )
        if not h2_enabled or (not freeze_gate_p2):
            raise ValueError(
                "Flag --init-from-phase1-state ditolak fail-closed (WF #36): membutuhkan --enable-gated-residual-flow dan --freeze-gate-phase2."
            )
        p1_init_gw = int(h2_cfg["gate_warmup_steps"])
        if p1_init_gw <= 0:
            raise ValueError(
                f"Flag --init-from-phase1-state ditolak fail-closed (WF #36): gate_warmup_steps={p1_init_gw} wajib > 0."
            )
        if phase1_lpips_gate_json is None:
            raise ValueError(
                "Flag --init-from-phase1-state ditolak fail-closed (WF #36): WAJIB menyertakan --phase1-lpips-gate-json."
            )
        p1_init_state_p = p1_init_dir / f"phase1_exit_state_step{p1_init_gw}.pt"
        p1_init_ema_p = p1_init_dir / f"phase1_exit_ema_step{p1_init_gw}.pt"
        if not p1_init_state_p.is_file():
            raise FileNotFoundError(f"State Phase-1 immutable tidak ditemukan: {p1_init_state_p}")
        if not p1_init_ema_p.is_file():
            raise FileNotFoundError(f"EMA Phase-1 immutable tidak ditemukan: {p1_init_ema_p}")

    # WF #31 R2 / WF #32: --no-resume cleanup MUST run BEFORE build_or_verify_fullframe_base_cache so stale/corrupt
    # local base cache is rebuilt cleanly without deleting unrelated artifacts in out_dir,
    # and MUST NEVER delete an explicit shared --fullframe-base-cache-dir!
    use_shared_ff_cache = fullframe_base_cache_dir is not None
    out_dir.mkdir(parents=True, exist_ok=True)
    if not resume:
        _cleanup_no_resume_artifacts(
            out_dir,
            clean_fullframe_base_cache=(cm == "fullframe" and (not use_shared_ff_cache)),
            rows=train_rows,
        )

    # M4 fullframe mode: startup-verify source PNG manifest ONCE & build/verify local or shared fullframe_base_cache
    # with separate frozen RIFE BEFORE creating train model.
    ff_base_cache_dir = Path(fullframe_base_cache_dir) if use_shared_ff_cache else (out_dir / "fullframe_base_cache")
    ff_base_cache_man: Optional[Dict[str, Any]] = None
    source_png_cache: Optional[Dict[str, Any]] = None
    ff_manifest_sha: str = ""
    ff_png_digest: str = ""
    if cm == "fullframe":
        source_png_cache = _load_fullframe_source_png_cache(
            train_rows,
            mode=mode,
            train_fullframe_dir=train_fullframe_dir,
            eval_frames_dir=eval_frames_dir,
            dry_run_mock=dry_run_mock,
            enforce_exact_counts=enforce_exact_counts,
        )
        ff_manifest_sha = str(source_png_cache.get("manifest_sha256", "")) if source_png_cache is not None else ""
        ff_png_digest = _compute_fullframe_png_digest(
            train_rows,
            source_png_cache=source_png_cache,
            crop_size=crop_size,
            dry_run_mock=dry_run_mock,
        )
        if use_shared_ff_cache:
            # Strict read-only guard (#774): shared cache MUST already exist with valid manifest; never write/overwrite it.
            shared_man_p = ff_base_cache_dir / "fullframe_base_cache_manifest.json"
            if not shared_man_p.is_file():
                raise FileNotFoundError(
                    f"Shared --fullframe-base-cache-dir bersifat read-only dan wajib sudah memuat "
                    f"fullframe_base_cache_manifest.json: {shared_man_p}"
                )
            src_man_schema = (
                str(source_png_cache.get("schema_version") or source_png_cache.get("manifest", {}).get("schema_version", ""))
                if source_png_cache is not None
                else "mock"
            )
            ff_base_cache_man = verify_fullframe_base_cache_manifest(
                ff_base_cache_dir,
                train_rows,
                expected_backbone_sha256=backbone_sha,
                crop_size=crop_size,
                dry_run_mock=dry_run_mock,
                expected_code_digest=_code_digest(),
                expected_source_manifest_sha256=ff_manifest_sha,
                expected_source_manifest_schema=src_man_schema,
                source_png_cache=source_png_cache,
            )
        elif h2_enabled:
            # WF #33 H2 computes pred_base & clean_mask_v2 on-the-fly: skip building legacy fullframe_base_cache (C2)
            ff_base_cache_dir = None
            ff_base_cache_man = None
        else:
            ff_base_cache_man = build_or_verify_fullframe_base_cache(
                train_rows,
                cache_dir=ff_base_cache_dir,
                eval_frames_dir=eval_frames_dir,
                train_fullframe_dir=train_fullframe_dir,
                source_png_cache=source_png_cache,
                mode=mode,
                enforce_exact_counts=enforce_exact_counts,
                backbone_ckpt=ckpt_p,
                crop_size=crop_size,
                device=eff_dev,
                dry_run_mock=dry_run_mock,
                seed=seed,
            )
        if verify_cache_bit_equal_dir is not None:
            if ff_base_cache_dir is None:
                raise ValueError(
                    "--verify-cache-bit-equal-dir membutuhkan --fullframe-base-cache-dir pada mode H2."
                )
            expected_cache_entries = (
                len({str(r.get("triplet_id", f"mock_{i}")).strip() for i, r in enumerate(train_rows)})
                if enforce_exact_counts
                else None
            )
            verify_fullframe_base_cache_bit_equal(
                ff_base_cache_dir,
                Path(verify_cache_bit_equal_dir),
                expected_n_entries=expected_cache_entries,
            )

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    random.seed(int(seed))

    # WF #33 H2 (#785 / Veren B1 / Veren M1):
    # - G1 DS-only (train_series_filter non-empty): 80/20 clip-disjoint split + clip-stratified holdout (max 32)
    # - G2-Sterile full (train_series_filter == ""): train on ALL train_rows (1529), DS clip-stratified diagnostic holdout
    eff_train_rows: List[Dict[str, Any]] = [dict(r) for r in train_rows]
    h2_holdout_rows: List[Dict[str, Any]] = []
    h2_holdout_mode: str = ""
    h2_holdout_in_sample: bool = bool(not h2_cfg["train_series_filter"]) if h2_enabled else False
    if h2_enabled:
        if h2_cfg["train_series_filter"]:
            tr_sub, ho_sub = split_rows_clip_disjoint_holdout(train_rows, holdout_frac=0.20, seed=seed)
            if len(ho_sub) == 0 or len(tr_sub) < int(effective_batch):
                raise ValueError(
                    f"H2 G1 DS-only holdout split gagal (fail-closed Veren M1): "
                    f"n_train={len(tr_sub)}, n_holdout={len(ho_sub)}, effective_batch={effective_batch}."
                )
            eff_train_rows = tr_sub
            if str(h2_cfg["h2_holdout_slice"]) == "fresh":
                ho32_default = _select_clip_stratified_rows(ho_sub, max_n=32, seed=seed)
                ho32_clips = {
                    str(r.get("clip_id") or r.get("Clip_ID") or "").strip()
                    for r in ho32_default
                }
                tr_clips = {
                    str(r.get("clip_id") or r.get("Clip_ID") or "").strip()
                    for r in tr_sub
                }
                fresh_pool = [
                    r
                    for r in ho_sub
                    if str(r.get("clip_id") or r.get("Clip_ID") or "").strip() not in ho32_clips
                    and str(r.get("clip_id") or r.get("Clip_ID") or "").strip() not in tr_clips
                ]
                if len(fresh_pool) == 0:
                    raise ValueError(
                        "H2 G1 --h2-holdout-slice fresh gagal (fail-closed WF #35): "
                        "sisa pool clip-disjoint setelah exclude ho32 kosong."
                    )
                h2_holdout_rows = _select_clip_stratified_rows(fresh_pool, max_n=32, seed=seed)
                fresh_clips = {
                    str(r.get("clip_id") or r.get("Clip_ID") or "").strip()
                    for r in h2_holdout_rows
                }
                if (fresh_clips & ho32_clips) or (fresh_clips & tr_clips):
                    raise ValueError(
                        "H2 G1 --h2-holdout-slice fresh gagal (fail-closed WF #35): "
                        "ditemukan overlap clip_id dengan ho32 atau tr_sub."
                    )
                h2_holdout_mode = "g1_ds_clip_disjoint_fresh"
            else:
                h2_holdout_rows = _select_clip_stratified_rows(ho_sub, max_n=32, seed=seed)
                h2_holdout_mode = "g1_ds_clip_disjoint"
        else:
            if str(h2_cfg["h2_holdout_slice"]) == "fresh":
                raise ValueError(
                    "--h2-holdout-slice fresh tidak valid tanpa --train-series-filter (fail-closed #810/M4)."
                )
            eff_train_rows = [dict(r) for r in train_rows]
            ds_diag_pool = [
                dict(r)
                for r in train_rows
                if str(r.get("Series_Group_ID") or r.get("series") or "").strip().upper() == "DEMON_SLAYER"
            ]
            if (not dry_run_mock) and (not ds_diag_pool):
                raise ValueError(
                    "H2 G2 non-mock gagal (fail-closed Veren M3): ds_diag_pool (DEMON_SLAYER) kosong pada train_rows."
                )
            diag_src = ds_diag_pool if ds_diag_pool else eff_train_rows
            h2_holdout_rows = _select_clip_stratified_rows(diag_src, max_n=32, seed=seed)
            h2_holdout_mode = "g2_full_train_diagnostic"
        if len(h2_holdout_rows) == 0:
            raise ValueError("H2 holdout_rows kosong (fail-closed Veren M1).")

    freeze_gate_p2 = bool(h2_cfg["freeze_gate_phase2"]) if h2_enabled else False
    if h2_enabled:
        model = _build_h2_model(
            build_ifnet_anime_v3,
            backbone_ckpt_path=ckpt_p,
            device=eff_dev,
            h2_cfg=h2_cfg,
        )
        gate_only_groups, param_groups, h2_groups_map = _build_h2_optimizer_param_groups(
            model,
            lr_backbone=eff_lr_bb,
            lr_gate_p1=float(h2_cfg["lr_gate_p1"]),
            wd_gate=float(h2_cfg["wd_gate"]),
            freeze_gate_phase2=freeze_gate_p2,
        )
        init_phase = 1 if int(h2_cfg["gate_warmup_steps"]) > 0 else 2
        _set_h2_phase_trainability(model, h2_groups_map, phase=init_phase, freeze_gate_phase2=freeze_gate_p2)
        model.train()
        if hasattr(model, "backbone"):
            model.backbone.eval()
        if freeze_gate_p2 and init_phase >= 2 and hasattr(model, "damage_gate"):
            model.damage_gate.eval()
        base_anchor_model = None
        gate_base_lrs = [float(g["lr"]) for g in gate_only_groups]
        gate_optimizer: Optional[Any] = torch.optim.AdamW(gate_only_groups)
    else:
        model = build_ifnet_anime_v3(backbone_ckpt_path=ckpt_p, device=eff_dev)
        _configure_arm_trainability(model, arm_cfg, unfrozen_blocks=eff_unfrozen)
        model.train()

        base_anchor_model = None
        if float(arm_cfg["w_clean_flow_anchor"]) > 0.0:
            base_anchor_model = _build_frozen_base_anchor_model(
                backbone_ckpt=ckpt_p,
                device=eff_dev,
                reference_model=model,
            )

        param_groups = build_locked_optimizer_param_groups(model, lr_backbone=eff_lr_bb)
        h2_groups_map = {}
        gate_base_lrs = []
        gate_optimizer = None

    optimizer_group_lrs = _summarize_optimizer_group_lrs(param_groups)
    base_lrs = [float(g["lr"]) for g in param_groups]
    # When freeze_gate_phase2=True & gw>0, defer creating Phase-2 twin optimizer until AFTER Phase-1 Exit Gate passes
    lazy_twin_opt = bool(h2_enabled and freeze_gate_p2 and int(h2_cfg["gate_warmup_steps"]) > 0)
    optimizer: Optional[Any] = None if lazy_twin_opt else torch.optim.AdamW(param_groups)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None
    dists_fn = build_dists_loss_fn(device=eff_dev, dry_run_mock=dry_run_mock)

    ema_sd: Dict[str, Any] = {k: v.detach().clone() for k, v in model.state_dict().items()}
    teacher_man_sha = str(teacher_manifest.get("_manifest_sha256", "")) if teacher_manifest is not None else ""
    sig = _build_portable_signature(
        mode=mode,
        arm=arm,
        crop_size=crop_size,
        effective_batch=effective_batch,
        total_steps=total_steps,
        seed=seed,
        arm_cfg=arm_cfg,
        train_rows_digest=_rows_digest(eff_train_rows),
        code_digest=_code_digest(),
        teacher_manifest_sha256=teacher_man_sha,
        context_mode=cm,
        context_margin=cmarg,
        augment=bool(augment),
        backbone_sha256=backbone_sha,
        fullframe_manifest_sha256=ff_manifest_sha,
        fullframe_png_digest=ff_png_digest,
        fullframe_base_cache_schema=(FULLFRAME_BASE_CACHE_SCHEMA_VERSION if cm == "fullframe" else ""),
        lr_backbone=eff_lr_bb,
        unfrozen_blocks=eff_unfrozen,
        block1_grad_ckpt=eff_b1_ckpt,
        h2_cfg=(h2_cfg if h2_enabled else None),
    )

    state_path = out_dir / "last_state.pt"
    start_step = 0
    epoch = 0
    sampler_cursor = 0
    loss_history: List[float] = []
    loss_component_history: List[Dict[str, float]] = []
    h2_autostop_strikes = 0
    h2_holdout_history: List[Dict[str, Any]] = []
    h2_auto_stopped = False
    h2_auto_stop_reason: Optional[str] = None
    h2_phase1_exit_gate_passed: Optional[bool] = None
    consecutive_amp_skips = 0
    h2_metrics_jsonl_path = out_dir / "h2_metrics.jsonl"

    if init_from_phase1_state is not None:
        if p1_init_dir is None or p1_init_state_p is None or p1_init_ema_p is None:
            raise RuntimeError("Pre-flight --init-from-phase1-state state tidak terinisialisasi.")
        p1_dir = p1_init_dir
        gw_init = p1_init_gw
        p1_state_p = p1_init_state_p
        p1_ema_p = p1_init_ema_p
        st_p1 = _load_and_validate_phase1_init_state(
            p1_state_p,
            expected_signature=sig,
            allowed_diff_keys=WF36_INIT_PHASE1_ALLOWED_SIG_DIFF_KEYS,
        )
        if int(st_p1["step"]) != gw_init:
            raise ValueError(
                f"--init-from-phase1-state ditolak fail-closed: state step={st_p1['step']!r} != gate_warmup_steps={gw_init}."
            )
        if bool(st_p1.get("h2_auto_stopped", False)):
            raise ValueError("--init-from-phase1-state ditolak fail-closed: state Phase-1 memiliki h2_auto_stopped=True.")
        if st_p1.get("phase1_exit_gate_passed") is not True:
            raise ValueError(
                f"--init-from-phase1-state ditolak fail-closed: phase1_exit_gate_passed={st_p1.get('phase1_exit_gate_passed')!r} wajib True."
            )
        req_wf35_fresh_init = bool(
            str(h2_cfg["clean_label_version"]) == "v3" and str(h2_cfg["h2_holdout_slice"]) == "fresh"
        )
        _verify_phase1_lpips_gate_json(
            phase1_lpips_gate_json,
            out_dir=p1_dir,
            expected_step=gw_init,
            expected_mode=mode,
            expected_arm=arm,
            expected_holdout_slice=str(h2_cfg["h2_holdout_slice"]),
            expected_clean_label_version=str(h2_cfg["clean_label_version"]),
            require_wf35_fresh=req_wf35_fresh_init,
            allow_dry_run_mock=bool(dry_run_mock),
            required_ckpt_path=p1_ema_p,
        )
        p1_ema_raw = torch.load(str(p1_ema_p), map_location="cpu", weights_only=True)
        if not isinstance(p1_ema_raw, Mapping) or not isinstance(p1_ema_raw.get("ema_state_dict"), Mapping):
            raise ValueError(f"Format EMA Phase-1 immutable tidak valid: {p1_ema_p}")
        dg_sha_ema_file = _state_dict_prefix_sha256(p1_ema_raw["ema_state_dict"], prefix="damage_gate.")
        dg_sha_state_model = _state_dict_prefix_sha256(st_p1["model_state_dict"], prefix="damage_gate.")
        dg_sha_state_ema = _state_dict_prefix_sha256(st_p1["ema_state_dict"], prefix="damage_gate.")
        if dg_sha_state_model != dg_sha_ema_file or dg_sha_state_ema != dg_sha_ema_file:
            raise ValueError(
                f"--init-from-phase1-state ditolak fail-closed: damage_gate SHA-256 mismatch "
                f"(state_model={dg_sha_state_model[:12]}, state_ema={dg_sha_state_ema[:12]}, ema_file={dg_sha_ema_file[:12]})."
            )
        start_step = int(st_p1["step"])
        epoch = int(st_p1["epoch"])
        sampler_cursor = int(st_p1["sampler_cursor"])
        loss_history = [float(x) for x in st_p1.get("loss_history", [])]
        loss_component_history = [
            {str(k): float(v) for k, v in row.items()}
            for row in st_p1.get("loss_component_history", [])
            if isinstance(row, Mapping)
        ]
        h2_autostop_strikes = 0
        if isinstance(st_p1.get("h2_holdout_history"), list):
            h2_holdout_history = [dict(x) for x in st_p1["h2_holdout_history"] if isinstance(x, Mapping)]
        h2_auto_stopped = False
        h2_auto_stop_reason = None
        h2_phase1_exit_gate_passed = True
        model.load_state_dict(st_p1["model_state_dict"], strict=True)
        ema_sd = {k: v.detach().to(device=eff_dev).clone() for k, v in st_p1["ema_state_dict"].items()}
        if scaler is not None:
            sc_sd = st_p1.get("scaler_state_dict")
            if not isinstance(sc_sd, Mapping) or len(sc_sd) == 0:
                raise ValueError(
                    "--init-from-phase1-state ditolak fail-closed (#822): scaler aktif tetapi scaler_state_dict hilang/kosong pada state Phase-1."
                )
            scaler.load_state_dict(dict(sc_sd))
        cpu_rng_p1 = st_p1.get("torch_cpu_rng")
        if cpu_rng_p1 is None:
            raise ValueError(
                "--init-from-phase1-state ditolak fail-closed (#822): torch_cpu_rng hilang/None pada state Phase-1."
            )
        torch.set_rng_state(cpu_rng_p1)
        if eff_dev.startswith("cuda") and torch.cuda.is_available():
            cuda_rng_p1 = st_p1.get("torch_cuda_rng")
            if cuda_rng_p1 is None:
                raise ValueError(
                    "--init-from-phase1-state ditolak fail-closed (#822): CUDA aktif tetapi torch_cuda_rng hilang/None pada state Phase-1."
                )
            torch.cuda.set_rng_state(cuda_rng_p1)
        py_rng_p1 = st_p1.get("py_random_state")
        if py_rng_p1 is None:
            raise ValueError(
                "--init-from-phase1-state ditolak fail-closed (#822): py_random_state hilang/None pada state Phase-1."
            )
        random.setstate(py_rng_p1)
        np_rng_p1 = st_p1.get("np_random_state")
        if not isinstance(np_rng_p1, Mapping) or len(np_rng_p1) == 0:
            raise ValueError(
                "--init-from-phase1-state ditolak fail-closed (#822): np_random_state hilang/kosong pada state Phase-1."
            )
        _restore_np_rng_state(np_rng_p1)
    elif phase1_lpips_gate_json is not None and ((not resume) or (not state_path.is_file())):
        raise ValueError(
            "Flag --phase1-lpips-gate-json ditolak fail-closed (#808): hanya valid saat --resume dengan last_state.pt yang ada "
            "atau bersama --init-from-phase1-state."
        )

    if resume and state_path.is_file():
        st_loaded = _load_and_validate_train_state(state_path, expected_signature=sig)
        start_step = int(st_loaded["step"])
        epoch = int(st_loaded["epoch"])
        sampler_cursor = int(st_loaded["sampler_cursor"])
        loss_history = [float(x) for x in st_loaded.get("loss_history", [])]
        loss_component_history = [
            {str(k): float(v) for k, v in row.items()}
            for row in st_loaded.get("loss_component_history", [])
            if isinstance(row, Mapping)
        ]
        if h2_enabled:
            h2_autostop_strikes = int(st_loaded.get("h2_autostop_strikes", 0))
            if isinstance(st_loaded.get("h2_holdout_history"), list):
                h2_holdout_history = [dict(x) for x in st_loaded["h2_holdout_history"] if isinstance(x, Mapping)]
            h2_auto_stopped = bool(st_loaded.get("h2_auto_stopped", False))
            raw_asr = st_loaded.get("h2_auto_stop_reason")
            h2_auto_stop_reason = str(raw_asr) if raw_asr is not None else None
            raw_p1_pass = st_loaded.get("phase1_exit_gate_passed")
            h2_phase1_exit_gate_passed = bool(raw_p1_pass) if isinstance(raw_p1_pass, bool) else None
            # Blocker #796: fail-closed BEFORE constructing lazy Phase-2 twin optimizer or entering loop!
            if h2_auto_stopped:
                raise ValueError(
                    f"Resume ditolak fail-closed (#796): run sebelumnya sudah dihentikan oleh auto-stop "
                    f"(step={start_step}, reason={h2_auto_stop_reason!r})."
                )
            gw_resume = int(h2_cfg["gate_warmup_steps"])
            if freeze_gate_p2 and gw_resume > 0 and start_step >= gw_resume:
                hist_p1_ok = any(
                    bool(rec.get("is_phase1_exit_gate", False)) and (rec.get("phase1_exit_gate_passed") is True)
                    for rec in h2_holdout_history
                )
                if not ((h2_phase1_exit_gate_passed is True) or hist_p1_ok):
                    raise ValueError(
                        f"Resume ditolak fail-closed (#796): start_step={start_step} >= gate_warmup_steps={gw_resume} "
                        f"dengan freeze_gate_phase2=True, tetapi tidak ada bukti phase1_exit_gate_passed=True."
                    )
                require_lpips_gate = bool(
                    _is_wf35_active(h2_cfg) and str(h2_cfg["h2_holdout_slice"]) == "fresh"
                )
                if require_lpips_gate and (phase1_lpips_gate_json is None):
                    raise ValueError(
                        "Resume ditolak fail-closed (B2/M1): wf35 + freeze_gate_phase2=True + h2_holdout_slice='fresh' "
                        "pada start_step >= gate_warmup_steps WAJIB menyertakan --phase1-lpips-gate-json."
                    )
                if phase1_lpips_gate_json is not None:
                    req_wf35_fresh_res = bool(
                        str(h2_cfg["clean_label_version"]) == "v3" and str(h2_cfg["h2_holdout_slice"]) == "fresh"
                    )
                    _verify_phase1_lpips_gate_json(
                        phase1_lpips_gate_json,
                        out_dir=out_dir,
                        expected_step=gw_resume,
                        expected_mode=mode,
                        expected_arm=arm,
                        expected_holdout_slice=str(h2_cfg["h2_holdout_slice"]),
                        expected_clean_label_version=str(h2_cfg["clean_label_version"]),
                        require_wf35_fresh=req_wf35_fresh_res,
                        allow_dry_run_mock=bool(dry_run_mock),
                    )
            elif phase1_lpips_gate_json is not None:
                raise ValueError(
                    f"Flag --phase1-lpips-gate-json ditolak fail-closed (#808): tidak boleh diberikan saat "
                    f"freeze_gate_phase2={freeze_gate_p2} atau start_step={start_step} < gate_warmup_steps={gw_resume}."
                )
        elif phase1_lpips_gate_json is not None:
            raise ValueError(
                "Flag --phase1-lpips-gate-json ditolak fail-closed (#808): hanya valid untuk mode H2 (--enable-gated-residual-flow)."
            )
        model.load_state_dict(st_loaded["model_state_dict"], strict=True)
        ema_sd = {k: v.detach().to(device=eff_dev).clone() for k, v in st_loaded["ema_state_dict"].items()}
        if isinstance(st_loaded.get("optimizer_state_dict"), Mapping) and st_loaded["optimizer_state_dict"]:
            if optimizer is None:
                optimizer = torch.optim.AdamW(param_groups)
            optimizer.load_state_dict(dict(st_loaded["optimizer_state_dict"]))
        if gate_optimizer is not None and isinstance(st_loaded.get("gate_optimizer_state_dict"), Mapping) and st_loaded["gate_optimizer_state_dict"]:
            gate_optimizer.load_state_dict(dict(st_loaded["gate_optimizer_state_dict"]))
        if scaler is not None and isinstance(st_loaded.get("scaler_state_dict"), Mapping) and st_loaded["scaler_state_dict"]:
            scaler.load_state_dict(dict(st_loaded["scaler_state_dict"]))
        if st_loaded.get("torch_cpu_rng") is not None:
            torch.set_rng_state(st_loaded["torch_cpu_rng"])
        if eff_dev.startswith("cuda") and torch.cuda.is_available() and st_loaded.get("torch_cuda_rng") is not None:
            torch.cuda.set_rng_state(st_loaded["torch_cuda_rng"])
        if st_loaded.get("py_random_state") is not None:
            random.setstate(st_loaded["py_random_state"])
        if isinstance(st_loaded.get("np_random_state"), Mapping):
            _restore_np_rng_state(st_loaded["np_random_state"])

    if cm == "fullframe":
        ds: Any = AnimeV3FullframeCropDataset(
            eff_train_rows,
            eval_frames_dir=eval_frames_dir,
            train_fullframe_dir=train_fullframe_dir,
            source_png_cache=source_png_cache,
            base_cache_dir=ff_base_cache_dir,
            base_cache_manifest=ff_base_cache_man or {},
            teacher_manifest=teacher_manifest,
            teacher_shards_root=teacher_shards_root,
            crop_size=crop_size,
            augment=augment,
            seed=seed,
            dry_run_mock=dry_run_mock,
            epoch=epoch,
            mode=mode,
            enforce_exact_counts=enforce_exact_counts,
            mixed_crop_ratio=(float(h2_cfg["mixed_crop_ratio"]) if h2_enabled else 0.0),
        )
    else:
        ds = _build_torch_dataset(
            eff_train_rows,
            patch_root=patch_root,
            teacher_manifest=teacher_manifest,
            teacher_shards_root=teacher_shards_root,
            crop_size=crop_size,
            augment=augment,
            seed=seed,
            dry_run_mock=dry_run_mock,
            epoch=epoch,
        )
    h2_holdout_ds: Optional[Any] = None
    if h2_enabled and h2_holdout_rows:
        if cm == "fullframe":
            h2_holdout_ds = AnimeV3FullframeCropDataset(
                h2_holdout_rows[:32],
                eval_frames_dir=eval_frames_dir,
                train_fullframe_dir=train_fullframe_dir,
                source_png_cache=source_png_cache,
                base_cache_dir=ff_base_cache_dir,
                base_cache_manifest=ff_base_cache_man or {},
                teacher_manifest=teacher_manifest,
                teacher_shards_root=teacher_shards_root,
                crop_size=crop_size,
                augment=False,
                seed=seed + 999,
                dry_run_mock=dry_run_mock,
                epoch=0,
                mode=mode,
                enforce_exact_counts=False,
                mixed_crop_ratio=0.0,
            )
        else:
            h2_holdout_ds = _build_torch_dataset(
                h2_holdout_rows[:32],
                patch_root=patch_root,
                teacher_manifest=teacher_manifest,
                teacher_shards_root=teacher_shards_root,
                crop_size=crop_size,
                augment=False,
                seed=seed + 999,
                dry_run_mock=dry_run_mock,
                epoch=0,
            )
    ram_cache_active = bool(getattr(ds, "_use_ram_cache", False))
    eff_workers = _resolve_effective_num_workers(
        num_workers,
        dry_run_mock=dry_run_mock,
        context_mode=cm,
        use_ram_cache=ram_cache_active,
    )

    step = start_step
    target_stop_step = min(int(total_steps), int(eff_max_steps_override)) if eff_max_steps_override is not None else int(total_steps)
    gw_split_guard = int(h2_cfg["gate_warmup_steps"]) if h2_enabled else 0
    if (
        h2_enabled
        and _is_wf35_active(h2_cfg)
        and str(h2_cfg["h2_holdout_slice"]) == "fresh"
        and freeze_gate_p2
        and gw_split_guard > 0
        and start_step < gw_split_guard
        and target_stop_step != gw_split_guard
    ):
        raise ValueError(
            f"Split-G1 wf35+fresh ditolak fail-closed (Claude1 Blocker #1): pada start_step={start_step} < "
            f"gate_warmup_steps={gw_split_guard} dengan freeze_gate_phase2=True, target_stop_step={target_stop_step} "
            f"WAJIB persis {gw_split_guard} (--max-steps-override={gw_split_guard}) agar berhenti di Exit Gate "
            f"sebelum melewati Hard Gate #4 LPIPS offline."
        )
    grad_diag: Dict[str, float] = {}
    grad_norms_step0: Dict[str, float] = {}
    grad_norms_periodic: List[Dict[str, Any]] = []
    step0_anchor_residual: Optional[Dict[str, float]] = None
    full_drop_last = len(ds) >= int(effective_batch)
    usable_per_epoch = (len(ds) // int(effective_batch)) * int(effective_batch) if full_drop_last else len(ds)

    recipe_cfg_base = {
        **dict(arm_cfg),
        "wf_version": eff_wf_version,
        "crop_size": int(crop_size),
        "context_mode": cm,
        "context_margin": int(cmarg),
        "augment": bool(augment),
        "effective_batch": int(effective_batch),
        "total_steps": int(total_steps),
        "seed": int(seed),
        "lr_backbone": float(eff_lr_bb),
        "lr_new_modules": float(LOCKED_LR_NEW_MODULES),
        "coarse_lr_scale": float(LOCKED_COARSE_LR_SCALE),
        "unfrozen_blocks": list(eff_unfrozen),
        "block1_grad_ckpt": bool(eff_b1_ckpt),
        "optimizer_group_lrs": dict(optimizer_group_lrs),
        "grad_clip_norm": float(LOCKED_GRAD_CLIP_NORM),
        "ema_decay": float(LOCKED_EMA_DECAY),
        "backbone_sha256": str(backbone_sha),
        "fullframe_manifest_sha256": str(ff_manifest_sha),
        "fullframe_png_digest": str(ff_png_digest),
        **(dict(h2_cfg) if h2_enabled else {}),
    }

    def _h2_extra_state() -> Optional[Dict[str, Any]]:
        if not h2_enabled:
            return None
        return {
            "gate_optimizer_state_dict": gate_optimizer.state_dict() if gate_optimizer is not None else {},
            "h2_autostop_strikes": int(h2_autostop_strikes),
            "h2_holdout_history": list(h2_holdout_history),
            "h2_auto_stopped": bool(h2_auto_stopped),
            "h2_auto_stop_reason": h2_auto_stop_reason,
            "phase1_exit_gate_passed": h2_phase1_exit_gate_passed,
        }

    def _eval_h2_holdout(
        cur_step: int,
        cur_epoch: int,
        *,
        is_warmup_diagnostic: bool,
        is_phase1_exit_gate: bool = False,
    ) -> Dict[str, Any]:
        nonlocal h2_autostop_strikes, h2_auto_stopped, h2_auto_stop_reason, h2_phase1_exit_gate_passed
        if h2_holdout_ds is None or len(h2_holdout_ds) == 0:
            raise ValueError("H2 holdout dataset kosong pada _eval_h2_holdout (fail-closed Veren M1).")
        was_training = model.training
        prev_det_ho = getattr(torch.backends.cudnn, "deterministic", None)
        prev_tf32_ho = getattr(torch.backends.cudnn, "allow_tf32", None)
        prev_mtf32_ho = getattr(torch.backends.cuda.matmul, "allow_tf32", None)
        model.eval()
        tot_dmg_val = 0.0
        tot_dmg_cnt = 0.0
        tot_cln_full_val = 0.0
        tot_cln_full_cnt = 0.0
        tot_cln_half_val = 0.0
        tot_cln_half_cnt = 0.0
        tot_cln_nl_val = 0.0
        tot_cln_nl_cnt = 0.0
        tot_ign_line_val = 0.0
        tot_ign_line_cnt = 0.0
        tot_drift_ln_sum = 0.0
        tot_drift_ln_cnt = 0.0
        tot_drift_nl_sum = 0.0
        tot_drift_nl_cnt = 0.0
        tot_dl1_cln_sum = 0.0
        tot_dl1_cln_cnt = 0.0
        auc_dmg_scores: List[np.ndarray] = []
        auc_cln_ln_scores: List[np.ndarray] = []
        auc_cln_nl_scores: List[np.ndarray] = []
        manifest_rows: List[Dict[str, Any]] = []
        try:
            if prev_tf32_ho is not None:
                torch.backends.cudnn.allow_tf32 = False
            if prev_mtf32_ho is not None:
                torch.backends.cuda.matmul.allow_tf32 = False
            if bool(h2_cfg["deterministic_base_label"]) and prev_det_ho is not None:
                torch.backends.cudnn.deterministic = True
            with torch.no_grad():
                for h_idx in range(len(h2_holdout_ds)):
                    sample = h2_holdout_ds[h_idx]
                    if is_phase1_exit_gate:
                        row_h = h2_holdout_rows[h_idx] if h_idx < len(h2_holdout_rows) else {}
                        if "inner_box" in sample and hasattr(sample["inner_box"], "tolist"):
                            ib_list = [int(v) for v in sample["inner_box"].tolist()]
                        else:
                            ib_list = [0, 0, int(crop_size), int(crop_size)]
                        manifest_rows.append(
                            {
                                "index": int(h_idx),
                                "triplet_id": str(row_h.get("triplet_id") or row_h.get("Triplet_ID") or f"row_{h_idx}"),
                                "clip_id": str(row_h.get("clip_id") or row_h.get("Clip_ID") or ""),
                                "crop_mode": str(
                                    sample.get("crop_mode")
                                    or ("random" if bool(sample.get("is_random_crop", 0)) else "damage")
                                ),
                                "inner_box": ib_list,
                            }
                        )
                    s_i0 = sample["img0"].unsqueeze(0).to(eff_dev)
                    s_i1 = sample["img1"].unsqueeze(0).to(eff_dev)
                    s_gt = sample["gt"].unsqueeze(0).to(eff_dev)
                    x_h = torch.cat([s_i0, s_i1], dim=1)
                    if cm == "fullframe":
                        _, _, merged_h, aux_h = model.forward_fullframe_crop(
                            x_h,
                            inner_boxes=sample["inner_box"].unsqueeze(0),
                            margin=int(cmarg),
                            timestep=0.5,
                            return_aux=True,
                        )
                    else:
                        _, _, merged_h, aux_h = model(x_h, timestep=0.5, return_aux=True)
                    mv2_h = _compute_h2_clean_mask_v2_on_the_fly(
                        aux_h["pred_base"],
                        s_gt,
                        sigma=float(h2_cfg["clean_v2_sigma"]),
                        tau=float(h2_cfg["clean_v2_tau"]),
                        deterministic_base_label=bool(h2_cfg["deterministic_base_label"]),
                        use_dark_ridge=bool(h2_cfg["use_dark_ridge_lines"]),
                        label_version=str(h2_cfg["clean_label_version"]),
                        v3_tau_dmg=float(h2_cfg["clean_v3_tau_dmg"]),
                        v3_tau_clean=float(h2_cfg["clean_v3_tau_clean"]),
                        v3_l1_clean_max=float(h2_cfg["clean_v3_l1_clean_max"]),
                        v3_l1_dmg_min=float(h2_cfg["clean_v3_l1_dmg_min"]),
                    )
                    diag_h = _compute_h2_gate_diagnostics(aux_h, mv2_h)
                    if diag_h["dmg_cnt"] > 1e-6:
                        tot_dmg_val += diag_h["dmg_sum_val"]
                        tot_dmg_cnt += diag_h["dmg_cnt"]
                    if diag_h["cln_full_cnt"] > 1e-6:
                        tot_cln_full_val += diag_h["cln_full_sum_val"]
                        tot_cln_full_cnt += diag_h["cln_full_cnt"]
                    if diag_h["cln_half_cnt"] > 1e-6:
                        tot_cln_half_val += diag_h["cln_half_sum_val"]
                        tot_cln_half_cnt += diag_h["cln_half_cnt"]
                    if diag_h.get("cln_nl_cnt", 0.0) > 1e-6:
                        tot_cln_nl_val += diag_h.get("cln_nl_sum_val", 0.0)
                        tot_cln_nl_cnt += diag_h.get("cln_nl_cnt", 0.0)
                    if diag_h.get("ign_line_cnt", 0.0) > 1e-6:
                        tot_ign_line_val += diag_h.get("ign_line_sum_val", 0.0)
                        tot_ign_line_cnt += diag_h.get("ign_line_cnt", 0.0)
                    if diag_h.get("drift_cln_line_cnt", 0.0) > 1e-6:
                        tot_drift_ln_sum += diag_h.get("drift_cln_line_sum", 0.0)
                        tot_drift_ln_cnt += diag_h.get("drift_cln_line_cnt", 0.0)
                    if diag_h.get("drift_cln_nl_cnt", 0.0) > 1e-6:
                        tot_drift_nl_sum += diag_h.get("drift_cln_nl_sum", 0.0)
                        tot_drift_nl_cnt += diag_h.get("drift_cln_nl_cnt", 0.0)

                    # Collect exact gate_prob arrays for ROC-AUC (dmg vs cln_eval_line / cln_nl) & delta_l1_clean
                    g_h = aux_h["gate_prob"].detach().float()
                    dmg_h = mv2_h["damaged_v2"].detach().float()
                    cln_mask_h = mv2_h["clean_mask_v2"].detach().float()
                    pred_fin_h = merged_h[-1].detach().float()
                    pred_base_h = aux_h["pred_base"].detach().float()
                    s_gt_h = s_gt.detach().float()
                    if pred_fin_h.shape[-2:] == s_gt_h.shape[-2:] and pred_base_h.shape[-2:] == s_gt_h.shape[-2:]:
                        l1_fin_h = (pred_fin_h - s_gt_h).abs().mean(dim=1, keepdim=True)
                        l1_base_h = (pred_base_h - s_gt_h).abs().mean(dim=1, keepdim=True)
                        cm_dl1_h = cln_mask_h
                        if cm_dl1_h.shape[-2:] != l1_fin_h.shape[-2:]:
                            cm_dl1_h = F.interpolate(cm_dl1_h, size=l1_fin_h.shape[-2:], mode="nearest")
                        c_dl1 = float(cm_dl1_h.sum().item())
                        if c_dl1 > 1e-6:
                            tot_dl1_cln_sum += float(((l1_fin_h - l1_base_h) * cm_dl1_h).sum().item())
                            tot_dl1_cln_cnt += c_dl1
                    if g_h.shape[-2:] != dmg_h.shape[-2:]:
                        g_h = F.interpolate(g_h, size=dmg_h.shape[-2:], mode="bilinear", align_corners=False)
                    cln_ln_h = mv2_h.get("clean_eval_line_v2", mv2_h["clean_line_v2"]).detach().float()
                    cln_nl_h = (cln_mask_h * (1.0 - mv2_h["clean_line_v2"].detach().float())).clamp(0.0, 1.0)
                    g_np = g_h.cpu().numpy().reshape(-1)
                    dmg_np = dmg_h.cpu().numpy().reshape(-1) > 0.5
                    cln_ln_np = cln_ln_h.cpu().numpy().reshape(-1) > 0.5
                    cln_nl_np = cln_nl_h.cpu().numpy().reshape(-1) > 0.5
                    if np.any(dmg_np):
                        auc_dmg_scores.append(g_np[dmg_np].astype(np.float32, copy=False))
                    if np.any(cln_ln_np):
                        auc_cln_ln_scores.append(g_np[cln_ln_np].astype(np.float32, copy=False))
                    if np.any(cln_nl_np):
                        auc_cln_nl_scores.append(g_np[cln_nl_np].astype(np.float32, copy=False))
        finally:
            if prev_tf32_ho is not None:
                torch.backends.cudnn.allow_tf32 = prev_tf32_ho
            if prev_mtf32_ho is not None:
                torch.backends.cuda.matmul.allow_tf32 = prev_mtf32_ho
            if bool(h2_cfg["deterministic_base_label"]) and prev_det_ho is not None:
                torch.backends.cudnn.deterministic = prev_det_ho
            if was_training:
                model.train()
                if hasattr(model, "backbone"):
                    model.backbone.eval()
                if freeze_gate_p2 and cur_step >= int(h2_cfg["gate_warmup_steps"]) and hasattr(model, "damage_gate"):
                    model.damage_gate.eval()

        m_dmg = float(tot_dmg_val / tot_dmg_cnt) if tot_dmg_cnt > 1e-6 else float("nan")
        m_full = float(tot_cln_full_val / tot_cln_full_cnt) if tot_cln_full_cnt > 1e-6 else float("nan")
        m_half = float(tot_cln_half_val / tot_cln_half_cnt) if tot_cln_half_cnt > 1e-6 else m_full
        m_cln_nl = float(tot_cln_nl_val / tot_cln_nl_cnt) if tot_cln_nl_cnt > 1e-6 else float("nan")
        m_ign_line = float(tot_ign_line_val / tot_ign_line_cnt) if tot_ign_line_cnt > 1e-6 else float("nan")
        m_drift_ln = float(tot_drift_ln_sum / tot_drift_ln_cnt) if tot_drift_ln_cnt > 1e-6 else float("nan")
        m_drift_nl = float(tot_drift_nl_sum / tot_drift_nl_cnt) if tot_drift_nl_cnt > 1e-6 else float("nan")
        m_delta_l1_cln = float(tot_dl1_cln_sum / tot_dl1_cln_cnt) if tot_dl1_cln_cnt > 1e-6 else float("nan")

        auc_dmg_vs_cln_line = float("nan")
        if auc_dmg_scores and auc_cln_ln_scores:
            pos_arr = np.concatenate(auc_dmg_scores)
            neg_arr = np.concatenate(auc_cln_ln_scores)
            y_t = np.concatenate([np.ones(pos_arr.size, dtype=np.float32), np.zeros(neg_arr.size, dtype=np.float32)])
            y_s = np.concatenate([pos_arr, neg_arr])
            auc_dmg_vs_cln_line = compute_binary_roc_auc(y_t, y_s)
        auc_dmg_vs_cln_nl = float("nan")
        if auc_dmg_scores and auc_cln_nl_scores:
            pos_arr = np.concatenate(auc_dmg_scores)
            neg_arr = np.concatenate(auc_cln_nl_scores)
            y_t = np.concatenate([np.ones(pos_arr.size, dtype=np.float32), np.zeros(neg_arr.size, dtype=np.float32)])
            y_s = np.concatenate([pos_arr, neg_arr])
            auc_dmg_vs_cln_nl = compute_binary_roc_auc(y_t, y_s)

        phase1_exit_gate_passed: Optional[bool] = None
        if is_phase1_exit_gate:
            manifest_body: Dict[str, Any] = {
                "schema_version": WF35_PHASE1_HOLDOUT_MANIFEST_SCHEMA,
                "wf_version": eff_wf_version,
                "mode": mode,
                "arm": arm,
                "step": int(cur_step),
                "epoch": int(cur_epoch),
                "seed": int(seed) + 999,
                "holdout_mode": h2_holdout_mode,
                "h2_holdout_slice": str(h2_cfg["h2_holdout_slice"]),
                "clean_label_version": str(h2_cfg["clean_label_version"]),
                "train_series_filter": str(h2_cfg["train_series_filter"]),
                "context_mode": cm,
                "context_margin": int(cmarg),
                "crop_size": int(crop_size),
                "n_rows": len(manifest_rows),
                "rows": manifest_rows,
            }
            manifest_sha = hashlib.sha256(
                json.dumps(manifest_body, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            manifest_payload = dict(manifest_body)
            manifest_payload["manifest_sha256"] = manifest_sha
            _atomic_write_json_safe(out_dir / "phase1_holdout_manifest.json", manifest_payload)
            auc_ok = math.isfinite(auc_dmg_vs_cln_line) and (auc_dmg_vs_cln_line >= float(h2_cfg["phase1_min_auc"]))
            dmg_ok = math.isfinite(m_dmg) and (m_dmg >= float(h2_cfg["phase1_min_g_dmg"]))
            cln_ok = math.isfinite(m_full) and (m_full <= float(h2_cfg["phase1_max_g_cln_line"]))
            phase1_exit_gate_passed = bool(auc_ok and dmg_ok and cln_ok)
            h2_phase1_exit_gate_passed = phase1_exit_gate_passed
            nan_skipped = (not math.isfinite(auc_dmg_vs_cln_line)) or (not math.isfinite(m_dmg)) or (not math.isfinite(m_full))
            violated = not phase1_exit_gate_passed
            if violated:
                h2_auto_stopped = True
                h2_auto_stop_reason = (
                    f"Phase 1 Exit Gate failed (fail-closed, step={cur_step}): "
                    f"auc_dmg_vs_cln_line={auc_dmg_vs_cln_line:.4f} (min={h2_cfg['phase1_min_auc']}), "
                    f"mean_g_dmg={m_dmg:.4f} (min={h2_cfg['phase1_min_g_dmg']}), "
                    f"mean_g_cln_line_full={m_full:.4f} (max={h2_cfg['phase1_max_g_cln_line']})."
                )
        elif freeze_gate_p2 and (not is_warmup_diagnostic):
            # WF #34/#36 Phase 2 twin-side auto-stop: clean_line drift, optional clean_nl drift, & optional delta_l1_clean
            max_drift_px = float(h2_cfg["phase2_max_clean_line_drift_px"])
            max_nl_drift_px = h2_cfg.get("phase2_max_clean_nl_drift_px")
            max_dl1_cln = h2_cfg.get("phase2_max_delta_l1_clean")
            ln_nan = not math.isfinite(m_drift_ln)
            nl_nan = (max_nl_drift_px is not None) and (not math.isfinite(m_drift_nl))
            dl1_nan = (max_dl1_cln is not None) and (not math.isfinite(m_delta_l1_cln))
            nan_skipped = bool(ln_nan or nl_nan or dl1_nan)
            ln_viol = bool(math.isfinite(m_drift_ln) and m_drift_ln > max_drift_px)
            nl_viol = bool(max_nl_drift_px is not None and math.isfinite(m_drift_nl) and m_drift_nl > float(max_nl_drift_px))
            dl1_viol = bool(max_dl1_cln is not None and math.isfinite(m_delta_l1_cln) and m_delta_l1_cln > float(max_dl1_cln))
            violated = bool(ln_viol or nl_viol or dl1_viol)
            if violated:
                h2_autostop_strikes += 1
            elif not nan_skipped:
                h2_autostop_strikes = 0
            if h2_autostop_strikes >= WF33_AUTOSTOP_MAX_STRIKES:
                h2_auto_stopped = True
                h2_auto_stop_reason = (
                    f"H2 Phase 2 twin auto-stop triggered after {h2_autostop_strikes} consecutive strikes "
                    f"(step={cur_step}, mean_drift_cln_line_px={m_drift_ln:.4f} [max={max_drift_px}], "
                    f"mean_drift_cln_nl_px={m_drift_nl:.4f} [max={max_nl_drift_px}], "
                    f"delta_l1_clean={m_delta_l1_cln:.6f} [max={max_dl1_cln}])."
                )
        else:
            nan_skipped = (not math.isfinite(m_dmg)) or (not math.isfinite(m_full))
            violated = bool(
                (math.isfinite(m_dmg) and m_dmg < WF33_AUTOSTOP_MIN_G_DMG)
                or (math.isfinite(m_full) and m_full > WF33_AUTOSTOP_MAX_G_CLN_LINE)
            )
            if not is_warmup_diagnostic:
                if violated:
                    h2_autostop_strikes += 1
                elif not nan_skipped:
                    # Veren M1: only reset strikes when metrics are finite & healthy (never reset on NaN!)
                    h2_autostop_strikes = 0
                if h2_autostop_strikes >= WF33_AUTOSTOP_MAX_STRIKES:
                    h2_auto_stopped = True
                    h2_auto_stop_reason = (
                        f"H2 auto-stop triggered after {h2_autostop_strikes} consecutive post-warmup holdout strikes "
                        f"(step={cur_step}, mean_g_dmg={m_dmg:.4f} < {WF33_AUTOSTOP_MIN_G_DMG} or "
                        f"mean_g_cln_line_full={m_full:.4f} > {WF33_AUTOSTOP_MAX_G_CLN_LINE})."
                    )
        rec: Dict[str, Any] = {
            "step": int(cur_step),
            "epoch": int(cur_epoch),
            "holdout_mode": h2_holdout_mode,
            "holdout_in_sample": bool(h2_holdout_in_sample),
            "is_warmup_diagnostic": bool(is_warmup_diagnostic),
            "is_phase1_exit_gate": bool(is_phase1_exit_gate),
            "phase1_exit_gate_passed": phase1_exit_gate_passed,
            "nan_skipped": bool(nan_skipped),
            "strike_counted": (not bool(is_warmup_diagnostic)) and (not bool(is_phase1_exit_gate)) and violated,
            "consecutive_strikes": int(h2_autostop_strikes),
            "mean_g_dmg": m_dmg,
            "mean_g_cln_line_half": m_half,
            "mean_g_cln_line_full": m_full,
            "mean_g_cln_nl": m_cln_nl,
            "mean_g_ign_line": m_ign_line,
            "auc_dmg_vs_cln_line": auc_dmg_vs_cln_line,
            "auc_dmg_vs_cln_nl": auc_dmg_vs_cln_nl,
            "mean_drift_cln_line_px": m_drift_ln,
            "mean_drift_cln_nl_px": m_drift_nl,
            "delta_l1_clean": m_delta_l1_cln,
            "dmg_px_total": tot_dmg_cnt,
            "cln_line_px_total": tot_cln_full_cnt,
            "violated": violated,
        }
        if nan_skipped:
            rec["warning"] = "nan_metric_skipped_strike_unchanged"
        h2_holdout_history.append(rec)
        return rec

    def _save_epoch_snapshots(ep_num: int, cur_step: int) -> None:
        if mode not in ("g2_screen", "g2_train_sterile", "train_full"):
            return
        save_anime_v3_checkpoint(
            model,
            out_dir / f"ema_ep{ep_num:03d}.pt",
            metadata={
                "wf_version": eff_wf_version,
                "mode": mode,
                "arm": arm,
                "step": cur_step,
                "epoch": ep_num,
                "crop_size": crop_size,
                "context_mode": cm,
                "context_margin": int(cmarg),
                "augment": bool(augment),
                "unfrozen_blocks": list(eff_unfrozen),
                "lr_backbone": float(eff_lr_bb),
                "block1_grad_ckpt": bool(eff_b1_ckpt),
                "effective_batch": effective_batch,
                "alpha": _ema_alpha_value(ema_sd, model),
                "ema_decay_final": compute_ema_decay(max(0, cur_step - 1)),
                "code_sha256": str(sig["code_digest"]),
                "manifest_sha256": str(sig["train_rows_digest"]),
                "teacher_manifest_sha256": str(sig["teacher_manifest_sha256"]),
                "fullframe_manifest_sha256": str(sig["fullframe_manifest_sha256"]),
                "loss_config": dict(loss_cfg_dict),
                "recipe_config": dict(recipe_cfg_base),
                "signature": dict(sig),
                "auto_stopped": bool(h2_auto_stopped),
                "phase1_exit_gate_passed": h2_phase1_exit_gate_passed,
            },
            ema_state_dict=ema_sd,
        )
        _atomic_save_train_state(
            out_dir / f"state_ep{ep_num:03d}.pt",
            signature=sig,
            model=model,
            ema_sd=ema_sd,
            optimizer=optimizer,
            scaler=scaler,
            step=cur_step,
            epoch=ep_num,
            sampler_cursor=0,
            loss_history=loss_history,
            loss_component_history=loss_component_history,
            extra_state=_h2_extra_state(),
        )

    from torch.utils.data import Subset

    t_loop_start = time.perf_counter()
    steps_this_call = 0

    while step < target_stop_step and (not h2_auto_stopped):
        # Exact epoch-boundary handling on --resume (never repeat old epoch or emit extra partial tail step)
        if int(sampler_cursor) >= max(1, usable_per_epoch):
            epoch += 1
            sampler_cursor = 0
        ds.set_epoch(epoch)
        rng_ep = np.random.default_rng(int(seed) + int(epoch) * 10007)
        perm = rng_ep.permutation(len(ds)).tolist()
        if h2_enabled and cm == "fullframe" and hasattr(ds, "set_crop_mode_schedule"):
            ds.set_crop_mode_schedule(
                build_stratified_mixed_crop_schedule(
                    perm[:usable_per_epoch],
                    effective_batch=effective_batch,
                    mixed_crop_ratio=float(h2_cfg["mixed_crop_ratio"]),
                    seed=seed,
                    epoch=epoch,
                )
            )
        epoch_indices = perm[int(sampler_cursor) : usable_per_epoch]
        if not epoch_indices:
            epoch += 1
            sampler_cursor = 0
            continue
        ep_ds = Subset(ds, epoch_indices)
        dl_kw: Dict[str, Any] = {
            "batch_size": int(effective_batch),
            "shuffle": False,
            "drop_last": full_drop_last,
            "num_workers": eff_workers,
            "pin_memory": bool(pin_memory and eff_dev.startswith("cuda")),
        }
        if eff_workers > 0:
            dl_kw["prefetch_factor"] = max(1, int(prefetch_factor))
        loader = DataLoader(ep_ds, **dl_kw)
        epoch_snap_written = False
        steps_per_ep_h2 = max(1, usable_per_epoch // max(1, int(effective_batch)))

        for eff_batch in loader:
            if step >= target_stop_step or h2_auto_stopped:
                break
            if h2_enabled:
                gw_steps = int(h2_cfg["gate_warmup_steps"])
                cur_phase = 1 if step < gw_steps else 2
                _set_h2_phase_trainability(model, h2_groups_map, phase=cur_phase, freeze_gate_phase2=freeze_gate_p2)
                if cur_phase == 2 and optimizer is None:
                    optimizer = torch.optim.AdamW(param_groups)
                active_opt = gate_optimizer if cur_phase == 1 else optimizer
                if cur_phase == 1:
                    g_lr_mult = compute_cosine_lr_multiplier(step, max(1, gw_steps))
                    for pg, blr in zip(active_opt.param_groups, gate_base_lrs):
                        pg["lr"] = blr * g_lr_mult
                else:
                    p2_step = max(0, step - gw_steps)
                    p2_total = max(1, int(total_steps) - gw_steps)
                    p2_lr_mult = compute_cosine_lr_multiplier(p2_step, p2_total)
                    for pg, blr in zip(active_opt.param_groups, base_lrs):
                        pg["lr"] = blr * p2_lr_mult
            else:
                cur_phase = 0
                active_opt = optimizer
                lr_mult = compute_cosine_lr_multiplier(step, total_steps)
                for pg, blr in zip(optimizer.param_groups, base_lrs):
                    pg["lr"] = blr * lr_mult

            # Precompute effective-batch valid-pixel denominators BEFORE microbatch loop!
            effective_denoms = compute_effective_batch_valid_denoms(eff_batch)
            b_eff_actual = int(eff_batch["img0"].shape[0])
            active_opt.zero_grad(set_to_none=True)
            step_loss_val = 0.0
            step_comp_acc: Dict[str, float] = {k: 0.0 for k in LOSS_COMPONENT_KEYS}
            step_comp_acc["total_loss"] = 0.0
            for rk in TEACHER_RATIO_KEYS:
                step_comp_acc[rk] = 0.0
            h2_cos_tf_reg = 0.0
            h2_cos_tf_bce = 0.0
            h2_step_dmg_fracs: List[float] = []
            h2_step_g_dmg: List[float] = []
            h2_step_g_cln_half: List[float] = []
            h2_step_g_cln_full: List[float] = []
            step_applied = True
            h2_grad_norms = {"twin": 0.0, "gate": 0.0, "vis": 0.0}

            # #791: keep allow_tf32=False for the ENTIRE H2 training step (pre-pass + forward + loss + backward + step)
            prev_tf32_step = getattr(torch.backends.cudnn, "allow_tf32", None)
            prev_mtf32_step = getattr(torch.backends.cuda.matmul, "allow_tf32", None)
            try:
                if h2_enabled:
                    if prev_tf32_step is not None:
                        torch.backends.cudnn.allow_tf32 = False
                    if prev_mtf32_step is not None:
                        torch.backends.cuda.matmul.allow_tf32 = False

                # WF #34 Phase 1 pre-pass: exact effective-batch region denominators across microbatch=1..4
                gate_region_denoms: Optional[Dict[str, float]] = None
                if h2_enabled and cur_phase == 1 and str(h2_cfg["gate_loss_mode"]) == "region_balanced":
                    dmg_px_tot = 0.0
                    cln_nl_px_tot = 0.0
                    cln_ln_px_tot = 0.0
                    was_train_pre = model.training
                    prev_det_pre = getattr(torch.backends.cudnn, "deterministic", None)
                    model.eval()
                    try:
                        if bool(h2_cfg["deterministic_base_label"]) and prev_det_pre is not None:
                            torch.backends.cudnn.deterministic = True
                        with torch.no_grad():
                            for mb_s0 in range(0, b_eff_actual, int(microbatch)):
                                mb_e0 = min(b_eff_actual, mb_s0 + int(microbatch))
                                mb0 = {
                                    k: (v[mb_s0:mb_e0] if k == "inner_box" else v[mb_s0:mb_e0].to(eff_dev, non_blocking=True))
                                    for k, v in eff_batch.items()
                                }
                                x_pre = torch.cat([mb0["img0"], mb0["img1"]], dim=1)
                                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                                    if cm == "fullframe" and hasattr(model, "predict_base_crop_no_grad"):
                                        pred_b_pre = model.predict_base_crop_no_grad(
                                            x_pre,
                                            inner_boxes=mb0["inner_box"],
                                            margin=int(cmarg),
                                            timestep=0.5,
                                        )
                                    elif cm == "fullframe":
                                        _, _, _, aux_pre = model.forward_fullframe_crop(
                                            x_pre,
                                            inner_boxes=mb0["inner_box"],
                                            margin=int(cmarg),
                                            timestep=0.5,
                                            return_aux=True,
                                        )
                                        pred_b_pre = aux_pre["pred_base"]
                                    else:
                                        _, _, _, aux_pre = model(x_pre, timestep=0.5, return_aux=True)
                                        pred_b_pre = aux_pre["pred_base"]
                                mv2_pre = _compute_h2_clean_mask_v2_on_the_fly(
                                    pred_b_pre,
                                    mb0["gt"],
                                    sigma=float(h2_cfg["clean_v2_sigma"]),
                                    tau=float(h2_cfg["clean_v2_tau"]),
                                    deterministic_base_label=bool(h2_cfg["deterministic_base_label"]),
                                    use_dark_ridge=bool(h2_cfg["use_dark_ridge_lines"]),
                                    label_version=str(h2_cfg["clean_label_version"]),
                                    v3_tau_dmg=float(h2_cfg["clean_v3_tau_dmg"]),
                                    v3_tau_clean=float(h2_cfg["clean_v3_tau_clean"]),
                                    v3_l1_clean_max=float(h2_cfg["clean_v3_l1_clean_max"]),
                                    v3_l1_dmg_min=float(h2_cfg["clean_v3_l1_dmg_min"]),
                                )
                                dmg_m = mv2_pre["damaged_v2"].detach().float()
                                cln_mask_m = mv2_pre["clean_mask_v2"].detach().float()
                                cln_ln_m = mv2_pre["clean_line_v2"].detach().float()
                                cln_nl_m = (cln_mask_m * (1.0 - cln_ln_m)).clamp(0.0, 1.0)
                                dmg_px_tot += float(dmg_m.sum().item())
                                cln_nl_px_tot += float(cln_nl_m.sum().item())
                                cln_ln_px_tot += float(cln_ln_m.sum().item())
                    finally:
                        if bool(h2_cfg["deterministic_base_label"]) and prev_det_pre is not None:
                            torch.backends.cudnn.deterministic = prev_det_pre
                        if was_train_pre:
                            model.train()
                            if hasattr(model, "backbone"):
                                model.backbone.eval()
                            if freeze_gate_p2 and cur_phase >= 2 and hasattr(model, "damage_gate"):
                                model.damage_gate.eval()
                    gate_region_denoms = {
                        "dmg_px": float(dmg_px_tot),
                        "cln_nl_px": float(cln_nl_px_tot),
                        "cln_ln_px": float(cln_ln_px_tot),
                    }

                for mb_start in range(0, b_eff_actual, int(microbatch)):
                    mb_end = min(b_eff_actual, mb_start + int(microbatch))
                    mb_w = float(mb_end - mb_start) / float(b_eff_actual)
                    mb = {
                        k: (v[mb_start:mb_end] if k == "inner_box" else v[mb_start:mb_end].to(eff_dev, non_blocking=True))
                        for k, v in eff_batch.items()
                    }
                    x_in = torch.cat([mb["img0"], mb["img1"]], dim=1)

                    prev_det_mb = getattr(torch.backends.cudnn, "deterministic", None)
                    try:
                        if h2_enabled and bool(h2_cfg["deterministic_base_label"]) and prev_det_mb is not None:
                            torch.backends.cudnn.deterministic = True
                        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                            if cm == "fullframe":
                                if h2_enabled:
                                    _, _, _, aux = model.forward_fullframe_crop(
                                        x_in,
                                        inner_boxes=mb["inner_box"],
                                        margin=int(cmarg),
                                        timestep=0.5,
                                        return_aux=True,
                                    )
                                else:
                                    _, _, _, aux = model.forward_fullframe_crop(
                                        x_in,
                                        inner_boxes=mb["inner_box"],
                                        margin=int(cmarg),
                                        timestep=0.5,
                                        return_aux=True,
                                        block1_grad_ckpt=eff_b1_ckpt,
                                    )
                            else:
                                _, _, _, aux = model(x_in, timestep=0.5, return_aux=True)
                    finally:
                        if h2_enabled and bool(h2_cfg["deterministic_base_label"]) and prev_det_mb is not None:
                            torch.backends.cudnn.deterministic = prev_det_mb

                    if h2_enabled:
                        from scripts.anime_v3.losses_v3 import compute_gate_loss, compute_delta_flow_clean_reg

                        masks_v2 = _compute_h2_clean_mask_v2_on_the_fly(
                            aux["pred_base"],
                            mb["gt"],
                            sigma=float(h2_cfg["clean_v2_sigma"]),
                            tau=float(h2_cfg["clean_v2_tau"]),
                            deterministic_base_label=bool(h2_cfg["deterministic_base_label"]),
                            use_dark_ridge=bool(h2_cfg["use_dark_ridge_lines"]),
                            label_version=str(h2_cfg["clean_label_version"]),
                            v3_tau_dmg=float(h2_cfg["clean_v3_tau_dmg"]),
                            v3_tau_clean=float(h2_cfg["clean_v3_tau_clean"]),
                            v3_l1_clean_max=float(h2_cfg["clean_v3_l1_clean_max"]),
                            v3_l1_dmg_min=float(h2_cfg["clean_v3_l1_dmg_min"]),
                        )
                        # C3 & C4: align base_s10 to on-the-fly pred_base & update clean_mask/denoms (WF #35 v3 Phase 2 uses ~damaged_strict)
                        mb["base_s10"] = aux["pred_base"].detach()
                        if str(h2_cfg["clean_label_version"]) == "v3":
                            mb["clean_mask"] = (1.0 - masks_v2["damaged_v2"].detach().float()).clamp(0.0, 1.0)
                        else:
                            mb["clean_mask"] = masks_v2["clean_mask_v2"].detach().float()
                        h2_denoms = dict(effective_denoms)
                        h2_denoms["clean_mask"] = max(1.0, float((mb["clean_mask"] > 0.5).sum().item())) / float(mb_w)
                        h2_denoms["clean_mask_hw"] = tuple(int(v) for v in mb["gt"].shape[-2:])
                        diag_mb = _compute_h2_gate_diagnostics(aux, masks_v2)
                        h2_step_dmg_fracs.append(diag_mb["train_dmg_frac"])
                        if diag_mb["dmg_cnt"] > 1e-6:
                            h2_step_g_dmg.append(diag_mb["mean_g_dmg"])
                        if diag_mb["cln_half_cnt"] > 1e-6:
                            h2_step_g_cln_half.append(diag_mb["mean_g_cln_line_half"])
                        if diag_mb["cln_full_cnt"] > 1e-6:
                            h2_step_g_cln_full.append(diag_mb["mean_g_cln_line_full"])
                        if cur_phase == 1:
                            gate_losses = _call_h2_gate_loss(
                                compute_gate_loss,
                                aux,
                                masks_v2,
                                h2_cfg,
                                gate_region_denoms=gate_region_denoms,
                                microbatch_weight=mb_w,
                            )
                            if gate_region_denoms is not None:
                                mb_total = float(h2_cfg["w_gate"]) * gate_losses["total"]
                            else:
                                mb_total = (float(h2_cfg["w_gate"]) * gate_losses["total"]) * float(mb_w)
                            if scaler is not None:
                                scaler.scale(mb_total).backward()
                            else:
                                mb_total.backward()
                            tv_val = float(mb_total.detach().cpu().item())
                            step_loss_val += tv_val
                            step_comp_acc["total_loss"] += tv_val
                            continue

                        loss_kw_h2: Dict[str, Any] = {
                            "dists_fn": dists_fn,
                            "w_charb": DEFAULT_W_CHARB,
                            "w_lap": DEFAULT_W_LAP,
                            "w_sobel": DEFAULT_W_SOBEL,
                            "w_dists": arm_cfg["w_dists"],
                            "w_clean_anchor": arm_cfg["w_clean_anchor"],
                            "w_clean_flow_anchor": 0.0,
                            "w_teacher_flow": arm_cfg["w_teacher_flow"],
                            "w_vis_bce": arm_cfg["w_vis_bce"],
                            "teacher_exclude_clean": True,
                            "teacher_grad_tau": arm_cfg["teacher_grad_tau"],
                            "effective_denoms": h2_denoms,
                            "microbatch_weight": mb_w,
                            "augment_enabled": bool(augment),
                        }
                        if bool(h2_cfg["teacher_use_twin_flow"]):
                            loss_kw_h2["teacher_use_twin_flow"] = True
                        losses = compute_anime_v3_losses(aux, mb, **loss_kw_h2)
                        delta_reg = _call_h2_delta_reg(compute_delta_flow_clean_reg, aux, masks_v2, h2_cfg)
                        mask_reg = _call_h2_mask_reg(aux, masks_v2, h2_cfg)
                        mask_reg_term = (
                            (float(h2_cfg["w_mask_clean_reg"]) * mask_reg) * float(mb_w)
                            if mask_reg is not None
                            else 0.0
                        )
                        gw_steps_cur = int(h2_cfg["gate_warmup_steps"])
                        if freeze_gate_p2:
                            if mb_start == 0 and (step == gw_steps_cur or (step % 25 == 0)):
                                w_tf_eff = float(arm_cfg.get("w_teacher_flow", 0.0))
                                if w_tf_eff > 0.0:
                                    h2_cos_tf_reg = _compute_grad_cosine_pair(
                                        losses["loss_teacher_flow"] * w_tf_eff,
                                        delta_reg * float(h2_cfg["w_delta_clean_reg"]),
                                        h2_groups_map["twin"],
                                    )
                            mb_total = (
                                losses["total_loss"]
                                + (float(h2_cfg["w_delta_clean_reg"]) * delta_reg) * float(mb_w)
                                + mask_reg_term
                            )
                        else:
                            gate_losses = _call_h2_gate_loss(
                                compute_gate_loss,
                                aux,
                                masks_v2,
                                h2_cfg,
                                gate_region_denoms=None,
                                microbatch_weight=mb_w,
                            )
                            if mb_start == 0 and (step == gw_steps_cur or (step % 25 == 0)):
                                w_tf_eff = float(arm_cfg.get("w_teacher_flow", 0.0))
                                if w_tf_eff > 0.0:
                                    h2_cos_tf_reg = _compute_grad_cosine_pair(
                                        losses["loss_teacher_flow"] * w_tf_eff,
                                        delta_reg * float(h2_cfg["w_delta_clean_reg"]),
                                        h2_groups_map["twin"],
                                    )
                                    h2_cos_tf_bce = _compute_grad_cosine_pair(
                                        losses["loss_teacher_flow"] * w_tf_eff,
                                        gate_losses["bce"] * float(h2_cfg["w_gate"]),
                                        h2_groups_map["gate"],
                                    )
                            mb_total = (
                                losses["total_loss"]
                                + (float(h2_cfg["w_gate"]) * gate_losses["total"] + float(h2_cfg["w_delta_clean_reg"]) * delta_reg)
                                * float(mb_w)
                                + mask_reg_term
                            )
                        if scaler is not None:
                            scaler.scale(mb_total).backward()
                        else:
                            mb_total.backward()
                        tv_val = float(mb_total.detach().cpu().item())
                        step_loss_val += tv_val
                        step_comp_acc["total_loss"] += tv_val
                        for ck in LOSS_COMPONENT_KEYS:
                            step_comp_acc[ck] += float(losses[ck].detach().cpu().item())
                        for rk in TEACHER_RATIO_KEYS:
                            step_comp_acc[rk] += float(losses[rk]) * mb_w
                        continue

                    if base_anchor_model is not None:
                        bf0, bf1 = _compute_online_base_flow(
                            base_anchor_model,
                            x_in,
                            context_mode=cm,
                            inner_boxes=(mb["inner_box"] if cm == "fullframe" else None),
                            context_margin=int(cmarg),
                            use_amp=use_amp,
                        )
                        mb["base_flow_t0"] = bf0
                        mb["base_flow_t1"] = bf1

                    losses = compute_anime_v3_losses(
                        aux,
                        mb,
                        dists_fn=dists_fn,
                        w_charb=DEFAULT_W_CHARB,
                        w_lap=DEFAULT_W_LAP,
                        w_sobel=DEFAULT_W_SOBEL,
                        w_dists=arm_cfg["w_dists"],
                        w_clean_anchor=arm_cfg["w_clean_anchor"],
                        w_clean_flow_anchor=arm_cfg["w_clean_flow_anchor"],
                        w_teacher_flow=arm_cfg["w_teacher_flow"],
                        w_vis_bce=arm_cfg["w_vis_bce"],
                        teacher_exclude_clean=arm_cfg["teacher_exclude_clean"],
                        teacher_grad_tau=arm_cfg["teacher_grad_tau"],
                        effective_denoms=effective_denoms,
                        microbatch_weight=mb_w,
                        augment_enabled=bool(augment),
                    )
                    if (step == 0) and (mb_start == 0) and (not grad_diag):
                        trainable_params = [p for p in model.parameters() if p.requires_grad]
                        pix_loss = losses["loss_charb"] + losses["loss_lap"]
                        grad_diag = compute_grad_norm_ratio_and_cosine(
                            pix_loss,
                            losses["loss_dists"],
                            trainable_params,
                        )
                        grad_norms_step0 = _compute_component_grad_norms(losses, arm_cfg, trainable_params)
                        if base_anchor_model is not None and "clean_mask" in mb:
                            step0_anchor_residual = _compute_step0_anchor_residual_stats(
                                aux["flow_list"][-1],
                                mb["base_flow_t0"],
                                mb["base_flow_t1"],
                                mb["clean_mask"],
                            )
                    elif (
                        mb_start == 0
                        and step > 0
                        and (
                            (sampler_cursor + b_eff_actual >= max(1, usable_per_epoch))
                            or (step == target_stop_step - 1)
                        )
                    ):
                        trainable_params = [p for p in model.parameters() if p.requires_grad]
                        gn_ep = _compute_component_grad_norms(losses, arm_cfg, trainable_params)
                        grad_norms_periodic.append(
                            {
                                "step": int(step),
                                "epoch": int(epoch),
                                "loss_clean_flow_anchor": float(gn_ep.get("loss_clean_flow_anchor", 0.0)),
                                "loss_teacher_flow": float(gn_ep.get("loss_teacher_flow", 0.0)),
                                "loss_clean_anchor": float(gn_ep.get("loss_clean_anchor", 0.0)),
                                "total_loss": float(gn_ep.get("total_loss", 0.0)),
                            }
                        )

                    if scaler is not None:
                        scaler.scale(losses["total_loss"]).backward()
                    else:
                        losses["total_loss"].backward()
                    step_loss_val += float(losses["total_loss"].detach().cpu().item())
                    step_comp_acc["total_loss"] += float(losses["total_loss"].detach().cpu().item())
                    for ck in LOSS_COMPONENT_KEYS:
                        step_comp_acc[ck] += float(losses[ck].detach().cpu().item())
                    for rk in TEACHER_RATIO_KEYS:
                        step_comp_acc[rk] += float(losses[rk]) * mb_w

                if scaler is not None:
                    scale_before = float(scaler.get_scale())
                    scaler.unscale_(active_opt)
                    if h2_enabled:
                        h2_grad_norms = _clip_h2_grad_norms(h2_groups_map, LOCKED_GRAD_CLIP_NORM)
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), LOCKED_GRAD_CLIP_NORM)
                    scaler.step(active_opt)
                    scaler.update()
                    scale_after = float(scaler.get_scale())
                    if scale_after < scale_before:
                        step_applied = False
                else:
                    if h2_enabled:
                        h2_grad_norms = _clip_h2_grad_norms(h2_groups_map, LOCKED_GRAD_CLIP_NORM)
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), LOCKED_GRAD_CLIP_NORM)
                    active_opt.step()
            finally:
                if h2_enabled:
                    if prev_tf32_step is not None:
                        torch.backends.cudnn.allow_tf32 = prev_tf32_step
                    if prev_mtf32_step is not None:
                        torch.backends.cuda.matmul.allow_tf32 = prev_mtf32_step

            sampler_cursor += b_eff_actual
            ema_skip = ("damage_gate.",) if (h2_enabled and freeze_gate_p2 and cur_phase >= 2) else ()
            if step_applied:
                _update_ema(ema_sd, model, decay=compute_ema_decay(step), skip_prefixes=ema_skip)
                step += 1
                consecutive_amp_skips = 0
                steps_this_call += 1
                loss_history.append(step_loss_val)
                loss_component_history.append(step_comp_acc)
                if h2_enabled:
                    _append_jsonl_record(
                        h2_metrics_jsonl_path,
                        {
                            "step": int(step),
                            "epoch": int(epoch),
                            "phase": int(cur_phase),
                            "grad_norm_twin": float(h2_grad_norms["twin"]),
                            "grad_norm_gate": float(h2_grad_norms["gate"]),
                            "grad_norm_vis": float(h2_grad_norms["vis"]),
                            "cos_tf_reg": float(h2_cos_tf_reg),
                            "cos_tf_bce": float(h2_cos_tf_bce),
                            "train_dmg_frac": float(np.mean(h2_step_dmg_fracs)) if h2_step_dmg_fracs else 0.0,
                            "mean_g_dmg": float(np.mean(h2_step_g_dmg)) if h2_step_g_dmg else 0.0,
                            "mean_g_cln_line_half": float(np.mean(h2_step_g_cln_half)) if h2_step_g_cln_half else 0.0,
                            "mean_g_cln_line_full": float(np.mean(h2_step_g_cln_full)) if h2_step_g_cln_full else 0.0,
                        },
                    )
                    if freeze_gate_p2 and cur_phase >= 2 and (not math.isfinite(step_loss_val)):
                        h2_auto_stopped = True
                        h2_auto_stop_reason = (
                            f"H2 Phase 2 NaN/divergence auto-stop triggered (step={step}, step_loss={step_loss_val!r})."
                        )
            else:
                if h2_enabled:
                    consecutive_amp_skips += 1
                    if consecutive_amp_skips >= 10:
                        h2_auto_stopped = True
                        h2_auto_stop_reason = (
                            f"H2 AMP consecutive skipped steps auto-stop triggered "
                            f"(consecutive_amp_skips={consecutive_amp_skips} >= 10 at step={step})."
                        )
            epoch_completed = bool(sampler_cursor >= max(1, usable_per_epoch))
            evaluated_holdout_this_step = False
            if step_applied and h2_enabled and (not h2_auto_stopped):
                gw_steps = int(h2_cfg["gate_warmup_steps"])
                if gw_steps > 0 and step == gw_steps:
                    if freeze_gate_p2:
                        # WF #34: snap damage_gate.* into ema_sd BEFORE fail-closed Phase 1 Exit Gate (and before twin opt!)
                        _snap_ema_prefixes(ema_sd, model, prefixes=("damage_gate.",))
                        _eval_h2_holdout(step, epoch, is_warmup_diagnostic=True, is_phase1_exit_gate=True)
                        # WF #36: save immutable Phase-1 snapshot at step==gw when Exit Gate passes (never overwritten by Phase 2)
                        if (h2_phase1_exit_gate_passed is True) and (not h2_auto_stopped):
                            p1_lock_p = out_dir / f".phase1_exit_snapshot_step{gw_steps}.lock"
                            p1_ema_out = out_dir / f"phase1_exit_ema_step{gw_steps}.pt"
                            p1_state_out = out_dir / f"phase1_exit_state_step{gw_steps}.pt"
                            if p1_ema_out.exists() or p1_state_out.exists():
                                raise FileExistsError(
                                    f"Snapshot Phase-1 immutable ditolak overwrite fail-closed (WF #36, #821/#829): "
                                    f"file sudah ada ({p1_ema_out.name}={p1_ema_out.exists()}, {p1_state_out.name}={p1_state_out.exists()}) di {out_dir}."
                                )
                            lock_fd = os.open(str(p1_lock_p), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                            try:
                                os.write(
                                    lock_fd,
                                    f"step={int(step)} mode={mode} arm={arm} pid={os.getpid()}\n".encode("utf-8"),
                                )
                            finally:
                                os.close(lock_fd)
                            p1_save_epoch = epoch + 1 if epoch_completed else epoch
                            p1_save_cursor = 0 if epoch_completed else sampler_cursor
                            ema_fd, tmp_ema_name = tempfile.mkstemp(
                                prefix=f".{p1_ema_out.name}.", suffix=".tmp", dir=str(out_dir)
                            )
                            tmp_ema_p = Path(tmp_ema_name)
                            try:
                                os.close(ema_fd)
                                save_anime_v3_checkpoint(
                                    model,
                                    tmp_ema_p,
                                    metadata={
                                        "wf_version": eff_wf_version,
                                        "mode": mode,
                                        "arm": arm,
                                        "step": int(step),
                                        "epoch": int(p1_save_epoch),
                                        "crop_size": crop_size,
                                        "context_mode": cm,
                                        "context_margin": int(cmarg),
                                        "augment": bool(augment),
                                        "unfrozen_blocks": list(eff_unfrozen),
                                        "lr_backbone": float(eff_lr_bb),
                                        "block1_grad_ckpt": bool(eff_b1_ckpt),
                                        "effective_batch": effective_batch,
                                        "alpha": _ema_alpha_value(ema_sd, model),
                                        "ema_decay_final": compute_ema_decay(max(0, step - 1)),
                                        "code_sha256": str(sig["code_digest"]),
                                        "manifest_sha256": str(sig["train_rows_digest"]),
                                        "teacher_manifest_sha256": str(sig["teacher_manifest_sha256"]),
                                        "fullframe_manifest_sha256": str(sig["fullframe_manifest_sha256"]),
                                        "loss_config": dict(loss_cfg_dict),
                                        "recipe_config": dict(recipe_cfg_base),
                                        "signature": dict(sig),
                                        "auto_stopped": bool(h2_auto_stopped),
                                        "phase1_exit_gate_passed": h2_phase1_exit_gate_passed,
                                    },
                                    ema_state_dict=ema_sd,
                                )
                                os.link(str(tmp_ema_p), str(p1_ema_out))
                            finally:
                                if tmp_ema_p.exists():
                                    tmp_ema_p.unlink(missing_ok=True)
                            _atomic_save_train_state(
                                p1_state_out,
                                signature=sig,
                                model=model,
                                ema_sd=ema_sd,
                                optimizer=optimizer,
                                scaler=scaler,
                                step=int(step),
                                epoch=int(p1_save_epoch),
                                sampler_cursor=int(p1_save_cursor),
                                loss_history=loss_history,
                                loss_component_history=loss_component_history,
                                extra_state=_h2_extra_state(),
                                exclusive=True,
                            )
                    else:
                        # WF #33: End of Phase 1 warm-up diagnostic ONLY (0 strike!)
                        _eval_h2_holdout(step, epoch, is_warmup_diagnostic=True, is_phase1_exit_gate=False)
                    evaluated_holdout_this_step = True
                elif step > gw_steps:
                    if freeze_gate_p2:
                        # #792 collision-free Phase 2 schedule: (step - gw) % steps_per_ep == 0 or final step
                        if ((((step - gw_steps) % steps_per_ep_h2) == 0) or (step == target_stop_step)) and (
                            not evaluated_holdout_this_step
                        ):
                            _eval_h2_holdout(
                                step,
                                epoch + (1 if epoch_completed else 0),
                                is_warmup_diagnostic=False,
                                is_phase1_exit_gate=False,
                            )
                            evaluated_holdout_this_step = True
                    else:
                        mid_ep1_step = gw_steps + max(1, steps_per_ep_h2 // 2)
                        if (step == mid_ep1_step or epoch_completed) and (not evaluated_holdout_this_step):
                            _eval_h2_holdout(
                                step,
                                epoch + (1 if epoch_completed else 0),
                                is_warmup_diagnostic=False,
                                is_phase1_exit_gate=False,
                            )
                            evaluated_holdout_this_step = True

            # Minor #720: at an epoch boundary, write ema_ep*.pt + state_ep*.pt BEFORE last_state.pt
            if epoch_completed and (not epoch_snap_written):
                _save_epoch_snapshots(epoch + 1, step)
                epoch_snap_written = True

            if (
                step_applied
                and (int(save_every_steps) > 0)
                and (step % int(save_every_steps) == 0 or step == target_stop_step)
            ) or (h2_enabled and h2_auto_stopped):
                save_epoch = epoch + 1 if epoch_completed else epoch
                save_cursor = 0 if epoch_completed else sampler_cursor
                _atomic_save_train_state(
                    state_path,
                    signature=sig,
                    model=model,
                    ema_sd=ema_sd,
                    optimizer=optimizer,
                    scaler=scaler,
                    step=step,
                    epoch=save_epoch,
                    sampler_cursor=save_cursor,
                    loss_history=loss_history,
                    loss_component_history=loss_component_history,
                    extra_state=_h2_extra_state(),
                )
        if h2_auto_stopped:
            break
        if step < target_stop_step or sampler_cursor >= max(1, usable_per_epoch):
            epoch += 1
            sampler_cursor = 0
            if not epoch_snap_written:
                _save_epoch_snapshots(epoch, step)

    if base_anchor_model is not None:
        del base_anchor_model
    if eff_dev.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(eff_dev)
    loop_elapsed_sec = float(max(0.0, time.perf_counter() - t_loop_start))
    sec_per_step = float(loop_elapsed_sec / float(steps_this_call)) if steps_this_call > 0 else 0.0

    raw_alpha_val = float(model.alpha.detach().cpu().item())
    ema_alpha_val = _ema_alpha_value(ema_sd, model)
    meta_ckpt_common = {
        "wf_version": eff_wf_version,
        "mode": mode,
        "arm": arm,
        "step": step,
        "epoch": epoch,
        "crop_size": crop_size,
        "context_mode": cm,
        "context_margin": int(cmarg),
        "augment": bool(augment),
        "unfrozen_blocks": list(eff_unfrozen),
        "lr_backbone": float(eff_lr_bb),
        "block1_grad_ckpt": bool(eff_b1_ckpt),
        "effective_batch": effective_batch,
        "ema_decay_final": compute_ema_decay(max(0, step - 1)),
        "code_sha256": str(sig["code_digest"]),
        "manifest_sha256": str(sig["train_rows_digest"]),
        "teacher_manifest_sha256": str(sig["teacher_manifest_sha256"]),
        "fullframe_manifest_sha256": str(sig["fullframe_manifest_sha256"]),
        "loss_config": dict(loss_cfg_dict),
        "recipe_config": dict(recipe_cfg_base),
        "signature": dict(sig),
        "auto_stopped": bool(h2_auto_stopped),
        "phase1_exit_gate_passed": h2_phase1_exit_gate_passed,
    }
    raw_meta_ckpt = {**meta_ckpt_common, "alpha": raw_alpha_val}
    ema_meta_ckpt = {**meta_ckpt_common, "alpha": ema_alpha_val}
    raw_ckpt_path = save_anime_v3_checkpoint(
        model,
        out_dir / f"raw_{mode}_{arm}.pt",
        metadata=raw_meta_ckpt,
        ema_state_dict=None,
    )
    ema_ckpt_path = save_anime_v3_checkpoint(
        model,
        out_dir / f"ema_{mode}_{arm}.pt",
        metadata=ema_meta_ckpt,
        ema_state_dict=ema_sd,
    )
    out_loop: Dict[str, Any] = {
        "mode": mode,
        "arm": arm,
        "step": step,
        "epoch": epoch,
        "context_mode": cm,
        "context_margin": int(cmarg),
        "augment": bool(augment),
        "unfrozen_blocks": list(eff_unfrozen),
        "lr_backbone": float(eff_lr_bb),
        "block1_grad_ckpt": bool(eff_b1_ckpt),
        "optimizer_group_lrs": optimizer_group_lrs,
        "fullframe_base_cache_dir": (str(ff_base_cache_dir) if (cm == "fullframe" and ff_base_cache_dir is not None) else None),
        "effective_num_workers": int(eff_workers),
        "ram_cache_active": bool(ram_cache_active),
        "sec_per_step": sec_per_step,
        "alpha": raw_alpha_val,
        "ema_alpha": ema_alpha_val,
        "alpha_raw": float(model.alpha_raw.detach().cpu().item()),
        "loss_history": loss_history,
        "loss_component_history": loss_component_history,
        "loss_component_summary": _summarize_loss_component_history(loss_component_history),
        "loss_config": dict(loss_cfg_dict),
        "final_loss": float(loss_history[-1]) if loss_history else float("nan"),
        "grad_diag_dists_vs_pixel": grad_diag,
        "grad_norms_step0": grad_norms_step0,
        "grad_norms_periodic": grad_norms_periodic,
        "step0_anchor_residual": step0_anchor_residual,
        "state_path": str(state_path),
        "raw_ckpt_path": str(raw_ckpt_path),
        "ema_ckpt_path": str(ema_ckpt_path),
        "signature": sig,
    }
    if h2_enabled:
        steps_per_ep_eff = max(1, usable_per_epoch // max(1, int(effective_batch)))
        out_loop.update(
            {
                "enable_gated_residual_flow": True,
                "wf_version": eff_wf_version,
                "auto_stopped": bool(h2_auto_stopped),
                "auto_stop_reason": h2_auto_stop_reason,
                "h2_autostop_strikes": int(h2_autostop_strikes),
                "holdout_mode": h2_holdout_mode,
                "holdout_in_sample": bool(h2_holdout_in_sample),
                "holdout_eval_history": h2_holdout_history,
                "h2_metrics_jsonl": str(h2_metrics_jsonl_path),
                "n_train_rows_eff": len(eff_train_rows),
                "n_eff_train_rows": len(eff_train_rows),
                "n_holdout_rows": len(h2_holdout_rows),
                "effective_epochs_on_train_subset": float(step) / float(steps_per_ep_eff),
                "allow_tf32": False,
                "cudnn_deterministic": bool(
                    True if bool(h2_cfg["deterministic_base_label"]) else getattr(torch.backends.cudnn, "deterministic", False)
                ),
            }
        )
    return out_loop


# --------------------------------------------------------------------------- Real G1 & G2 Evaluators (B3)


def _pad_hw_to_multiple(t_bchw: Any, mult: int = 128) -> Tuple[Any, int, int]:
    import torch.nn.functional as F

    _, _, h, w = t_bchw.shape
    ph = (mult - (h % mult)) % mult
    pw = (mult - (w % mult)) % mult
    if ph == 0 and pw == 0:
        return t_bchw, int(h), int(w)
    return F.pad(t_bchw, (0, pw, 0, ph), mode="replicate"), int(h), int(w)


def _run_anime_v3_inference_rgb(
    model: Any,
    img_a_hwc: np.ndarray,
    img_c_hwc: np.ndarray,
    device: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run IFNetAnimeV3 inference on HWC float32 [0,1] pair; returns (pred_hwc_f32, vis_logits_2hw_f32)."""
    import torch

    a_t = torch.from_numpy(np.ascontiguousarray(img_a_hwc.transpose(2, 0, 1), dtype=np.float32)).unsqueeze(0).to(device)
    c_t = torch.from_numpy(np.ascontiguousarray(img_c_hwc.transpose(2, 0, 1), dtype=np.float32)).unsqueeze(0).to(device)
    a_pad, orig_h, orig_w = _pad_hw_to_multiple(a_t, mult=128)
    c_pad, _, _ = _pad_hw_to_multiple(c_t, mult=128)
    x_in = torch.cat([a_pad, c_pad], dim=1)
    with torch.no_grad():
        _, _, _, aux = model(x_in, timestep=0.5, orig_hw=(orig_h, orig_w), return_aux=True)
    pred = aux["pred"][0, :, :orig_h, :orig_w].clamp(0.0, 1.0).permute(1, 2, 0).detach().cpu().numpy().astype(np.float32)
    vl_raw = aux["vis_logits"]
    if isinstance(vl_raw, Mapping):
        if "vis4" not in vl_raw:
            raise KeyError(
                f"aux['vis_logits'] wajib memiliki kunci 'vis4' (head resolusi penuh), ditemukan: {sorted(vl_raw.keys())}"
            )
        vl_t = vl_raw["vis4"]
    else:
        vl_t = vl_raw
    vis_logits = vl_t[0, :, :orig_h, :orig_w].detach().cpu().numpy().astype(np.float32)
    return pred, vis_logits


def _compute_psnr_db(pred_hwc: np.ndarray, gt_hwc: np.ndarray) -> float:
    p = np.asarray(pred_hwc, dtype=np.float64)
    g = np.asarray(gt_hwc, dtype=np.float64)
    if (not np.all(np.isfinite(p))) or (not np.all(np.isfinite(g))):
        return float("nan")
    mse = float(np.mean((p - g) ** 2))
    return float(10.0 * math.log10(1.0 / max(mse, 1e-12)))


def _synthesize_eval_mock_triplet(tid: str, mock_hw: int = 128) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    seed_i = int(hashlib.sha256(tid.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed_i)
    h = int(mock_hw)
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, h, dtype=np.float32), np.linspace(0.0, 1.0, h, dtype=np.float32), indexing="ij")
    base = np.stack([0.2 + 0.5 * xx, 0.2 + 0.5 * yy, 0.3 + 0.4 * (1.0 - xx)], axis=-1).astype(np.float32)
    img_a = base.copy()
    gt = base.copy()
    img_c = base.copy()
    # Moving anime square to create non-trivial damaged region vs linear blend / s10
    cx = int(rng.integers(h // 4, h // 2))
    cy = int(rng.integers(h // 4, 3 * h // 4 - 16))
    img_a[cy : cy + 16, cx : cx + 16] = np.array([0.95, 0.15, 0.15], dtype=np.float32)
    gt[cy : cy + 16, cx + 10 : cx + 26] = np.array([0.95, 0.15, 0.15], dtype=np.float32)
    img_c[cy : cy + 16, cx + 20 : cx + 36] = np.array([0.95, 0.15, 0.15], dtype=np.float32)
    return img_a, gt, img_c


def _decode_eval_triplet_crop_or_mock(
    row: Mapping[str, str],
    patch_root: Path,
    *,
    dry_run_mock: bool,
    mock_hw: int = 128,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not dry_run_mock:
        a = _decode_rgb_float01(patch_root / str(row["rel_A"]))
        b = _decode_rgb_float01(patch_root / str(row["rel_B"]))
        c = _decode_rgb_float01(patch_root / str(row["rel_C"]))
        return a, b, c
    pa = patch_root / str(row.get("rel_A", ""))
    pb = patch_root / str(row.get("rel_B", ""))
    pc = patch_root / str(row.get("rel_C", ""))
    if pa.is_file() and pb.is_file() and pc.is_file():
        return _decode_rgb_float01(pa), _decode_rgb_float01(pb), _decode_rgb_float01(pc)
    return _synthesize_eval_mock_triplet(str(row.get("triplet_id", "mock_crop")), mock_hw=mock_hw)


def _load_eval_frames_png_manifest(eval_frames_dir: Optional[Path | str]) -> Optional[Dict[str, Any]]:
    if eval_frames_dir is None:
        return None
    ef_dir = Path(eval_frames_dir)
    mp = ef_dir / "eval_frames_manifest.json"
    if not mp.is_file():
        raise FileNotFoundError(f"eval_frames_manifest.json tidak ditemukan di --eval-frames-dir: {mp}")
    raw = mp.read_bytes()
    man = json.loads(raw.decode("utf-8"))
    if str(man.get("schema_version", "")) != "wf30_eval_frames_png_v1":
        raise ValueError(f"eval_frames_manifest schema_version mismatch: {man.get('schema_version')!r}")
    return {
        "root": ef_dir,
        "manifest": man,
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "schema_version": str(man.get("schema_version", "")),
    }


def _validate_eval_triplet_hw(
    imgs: Sequence[np.ndarray],
    *,
    tid: str,
    expected_hw: Optional[Tuple[int, int]] = None,
    meta_hw: Optional[Sequence[int]] = None,
    context: str = "eval_fullframe",
) -> Tuple[int, int]:
    if len(imgs) != 3:
        raise ValueError(f"{context}: triplet '{tid}' wajib memiliki 3 frame A/B/C.")
    for lt, arr in zip(("A", "B", "C"), imgs):
        if arr.ndim != 3 or int(arr.shape[2]) != 3:
            raise ValueError(f"{context}: frame {tid}_{lt} wajib berbentuk (H, W, 3), diterima {tuple(arr.shape)}.")
    ref_hw = (int(imgs[0].shape[0]), int(imgs[0].shape[1]))
    if any((int(a.shape[0]), int(a.shape[1])) != ref_hw for a in imgs[1:]):
        raise ValueError(
            f"{context}: dimensi A/B/C tidak seragam untuk '{tid}': {[tuple(a.shape[:2]) for a in imgs]}."
        )
    if meta_hw is not None:
        if len(meta_hw) != 2 or (int(meta_hw[0]), int(meta_hw[1])) != ref_hw:
            raise ValueError(
                f"{context}: dimensi aktual '{tid}'={ref_hw} tidak cocok dengan meta['hw']={list(meta_hw)}."
            )
    if expected_hw is not None:
        exp_pair = (int(expected_hw[0]), int(expected_hw[1]))
        if ref_hw != exp_pair:
            raise ValueError(
                f"{context}: dimensi frame '{tid}'={ref_hw} != expected_hw={exp_pair} "
                "(tolak patch sebagai full-frame 1080p)."
            )
    return ref_hw


def _decode_from_eval_png_cache(
    tid: str,
    png_cache: Mapping[str, Any],
    *,
    expected_hw: Optional[Tuple[int, int]] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    triplets = png_cache["manifest"].get("triplets", {})
    if tid not in triplets:
        return None
    ef_dir: Path = png_cache["root"]
    meta = triplets[tid]
    imgs: List[np.ndarray] = []
    for lt in ("A", "B", "C"):
        fp = ef_dir / _validate_relative_posix_path(str(meta[f"rel_{lt}"]), context=f"eval_png:{tid}:{lt}")
        if not fp.is_file():
            raise FileNotFoundError(f"File PNG eval hilang: {fp}")
        exp_sha = str(meta.get(f"sha256_{lt}", "")).strip()
        if (expected_hw is not None) and (not exp_sha):
            raise ValueError(f"eval_frames_manifest sha256_{lt} kosong untuk '{tid}' pada mode non-mock (fail-closed).")
        if exp_sha and _sha256_file(fp) != exp_sha:
            raise ValueError(f"SHA-256 PNG eval mismatch untuk {fp}")
        imgs.append(_decode_rgb_float01(fp))
    _validate_eval_triplet_hw(
        imgs,
        tid=tid,
        expected_hw=expected_hw,
        meta_hw=meta.get("hw"),
        context="_decode_from_eval_png_cache",
    )
    return imgs[0], imgs[1], imgs[2]


def _decode_eval_triplet_fullframe_or_mock(
    row: Mapping[str, str],
    data_root: Path,
    *,
    dry_run_mock: bool,
    mock_hw: int = 128,
    eval_png_cache: Optional[Mapping[str, Any]] = None,
    expected_hw: Tuple[int, int] = (1080, 1920),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    tid = str(row.get("triplet_id", "mock_ff")).strip()
    eff_exp_hw: Optional[Tuple[int, int]] = None if dry_run_mock else expected_hw
    if eval_png_cache is not None:
        cached = _decode_from_eval_png_cache(tid, eval_png_cache, expected_hw=eff_exp_hw)
        if cached is not None:
            return cached
        if not dry_run_mock:
            raise KeyError(f"Triplet '{tid}' tidak ditemukan di eval_frames_manifest.json (fail-closed).")
    if not dry_run_mock:
        from scripts.diag_rife_anime_anatomy import _default_decode_triplet_1080p

        imgs = _default_decode_triplet_1080p(data_root, row)
        _validate_eval_triplet_hw(
            imgs,
            tid=tid,
            expected_hw=expected_hw,
            context="_default_decode_triplet_1080p",
        )
        return imgs
    return _synthesize_eval_mock_triplet(tid, mock_hw=mock_hw)


def _g1_train_crop_slices(
    row: Mapping[str, Any],
    hw: Tuple[int, int],
    crop_size: int,
    *,
    dry_run_mock: bool = False,
) -> Tuple[slice, slice]:
    """Compute exact (x0, y0) + aligned-center-offset slices matching the trained G1 patch on 1080p full-frame."""
    h, w = int(hw[0]), int(hw[1])
    ch = min(h, int(crop_size))
    cw = min(w, int(crop_size))
    has_xy = ("x0" in row and str(row.get("x0", "")).strip() != "") and (
        "y0" in row and str(row.get("y0", "")).strip() != ""
    )
    if not has_xy:
        if not dry_run_mock:
            raise ValueError(
                f"Baris G1 '{row.get('triplet_id')}' wajib memiliki koordinat 'x0' dan 'y0' untuk evaluasi inside-crop."
            )
        y0 = max(0, (h - ch) // 2)
        x0 = max(0, (w - cw) // 2)
        return slice(y0, y0 + ch), slice(x0, x0 + cw)

    patch_x0 = int(float(row["x0"]))
    patch_y0 = int(float(row["y0"]))
    patch_cs = int(float(row.get("crop_size") or 576))
    # Matches _crop_or_resize_sample(random_crop=False): even origin hy0 = ((patch_cs - crop_size)//2)//2
    if patch_cs > int(crop_size):
        off_y = (((patch_cs - int(crop_size)) // 2) // 2) * 2
        off_x = (((patch_cs - int(crop_size)) // 2) // 2) * 2
    else:
        off_y = 0
        off_x = 0
    y_start = min(max(0, patch_y0 + off_y), max(0, h - ch))
    x_start = min(max(0, patch_x0 + off_x), max(0, w - cw))
    return slice(y_start, y_start + ch), slice(x_start, x_start + cw)


def _fb_consistency_fullres_3px(
    flow_fwd: np.ndarray,
    flow_bwd: np.ndarray,
    *,
    abs_px: float = 3.0,
    rel: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """Full-res FB consistency check with 3.0 px + 5% mag tolerance (matches half-res 1.5 px teacher threshold)."""
    from scripts.anime_v3.splits_and_teacher import _warp_hwc_with_flow_2hw

    bwd_hwc = np.transpose(flow_bwd.astype(np.float32), (1, 2, 0))
    bwd_warped_hwc, in_bounds = _warp_hwc_with_flow_2hw(bwd_hwc, flow_fwd)
    bwd_warped = np.transpose(bwd_warped_hwc, (2, 0, 1))
    fb_diff = flow_fwd.astype(np.float32) + bwd_warped
    fb_err = np.sqrt(np.sum(fb_diff * fb_diff, axis=0))
    fwd_mag = np.sqrt(np.sum(flow_fwd.astype(np.float32) ** 2, axis=0))
    bwd_mag = np.sqrt(np.sum(bwd_warped * bwd_warped, axis=0))
    fb_ok = in_bounds & (fb_err <= (float(abs_px) + float(rel) * np.maximum(fwd_mag, bwd_mag)))
    return fb_ok, in_bounds


def _preflight_eval_dependencies(
    *,
    data_root: Path,
    device: str,
    dry_run_mock: bool,
) -> None:
    """Fail-fast preflight before step 0 on non-mock: ensures frozen RIFE, RAFT, and LPIPS load cleanly."""
    if dry_run_mock:
        return
    from scripts.precheck_v3.data_and_models import build_precheck_models

    bundle = build_precheck_models(data_root=data_root, device=device, dry_run_mock=False)
    for req_k in ("rife_s10_fn", "lpips_spatial_fn", "raft_flow_fn"):
        if req_k not in bundle or bundle[req_k] is None:
            raise RuntimeError(f"Preflight evaluator gagal: '{req_k}' tidak tersedia di build_precheck_models.")
    del bundle
    gc.collect()
    import torch

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


def build_g1_inside_crop_evaluator(
    g1_rows: Sequence[Mapping[str, str]],
    *,
    data_root: Path | str = DEFAULT_DATA_ROOT,
    patch_root: Optional[Path | str] = None,
    eval_frames_dir: Optional[Path | str] = None,
    crop_size: int = 576,
    device: str = "cuda",
    dry_run_mock: bool = False,
    seed: int = 42,
    use_ema: bool = True,
) -> Callable[[Path], Dict[str, Any]]:
    """Build real G1 evaluator: full-frame inference scored inside crop_size + full-frame diag & teacher ceiling."""
    root = Path(data_root)
    p_root = Path(patch_root) if patch_root is not None else (root / DEFAULT_PATCH_ROOT_REL)
    rows_list = [dict(r) for r in g1_rows]
    eff_dev = "cpu" if dry_run_mock else str(device)
    eval_png_cache = _load_eval_frames_png_manifest(eval_frames_dir) if eval_frames_dir is not None else None

    def _eval(ckpt_path: Path) -> Dict[str, Any]:
        from model.IFNet_AnimeV3 import load_anime_v3_checkpoint
        from scripts.anime_v3.splits_and_teacher import _warp_hwc_with_flow_2hw
        from scripts.precheck_v3.data_and_models import (
            DAMAGED_LPIPS_THRESH,
            _rescale_flow_2hw_numpy,
            build_precheck_models,
        )
        from scripts.precheck_v3.metrics_g1_v3 import compute_sample_metrics, compute_spatial_lpips_map

        model, meta = load_anime_v3_checkpoint(Path(ckpt_path), device=eff_dev, use_ema=bool(use_ema))
        model.eval()
        bundle = build_precheck_models(data_root=root, device=eff_dev, dry_run_mock=dry_run_mock)
        rife_s10_fn = bundle["rife_s10_fn"]
        lpips_spatial_fn = bundle["lpips_spatial_fn"]
        raft_flow_fn = bundle["raft_flow_fn"]

        tot_rec_crop = 0
        tot_dmg_crop = 0
        tot_clean_crop = 0
        clean_delta_sum_crop = 0.0
        dpsnr_crop_list: List[float] = []

        tot_rec_ff = 0
        tot_dmg_ff = 0
        tot_clean_ff = 0
        clean_delta_sum_ff = 0.0
        tot_clean_out = 0
        clean_delta_sum_out = 0.0
        tot_rec_ceil = 0

        for row in rows_list:
            # Non-mock MUST evaluate full-frame 1080p (PNG cache or _default_decode_triplet_1080p); NO patch fallback!
            if (not dry_run_mock) or (eval_png_cache is not None):
                img_a, gt, img_c = _decode_eval_triplet_fullframe_or_mock(
                    row, root, dry_run_mock=dry_run_mock, eval_png_cache=eval_png_cache
                )
            else:
                img_a, gt, img_c = _decode_eval_triplet_crop_or_mock(row, p_root, dry_run_mock=True)

            base_pred = np.asarray(rife_s10_fn(img_a, img_c)["pred"], dtype=np.float32)
            pred, _ = _run_anime_v3_inference_rgb(model, img_a, img_c, eff_dev)

            base_lp = compute_spatial_lpips_map(base_pred, gt, lpips_spatial_fn=lpips_spatial_fn)
            pred_lp = compute_spatial_lpips_map(pred, gt, lpips_spatial_fn=lpips_spatial_fn)
            if (not np.all(np.isfinite(base_lp))) or (not np.all(np.isfinite(pred_lp))):
                return {
                    "inside_crop_rec_all": float("nan"),
                    "inside_crop_dclean": float("nan"),
                    "inside_crop_delta_psnr_db": float("nan"),
                    "n_samples": len(rows_list),
                    "full_frame_diag": {"error": "nonfinite_lpips"},
                }

            hw = (int(gt.shape[0]), int(gt.shape[1]))
            damaged_ff = base_lp >= float(DAMAGED_LPIPS_THRESH)
            m_ff = compute_sample_metrics(
                pred,
                base_pred,
                gt,
                img_a,
                img_c,
                damaged_ff,
                damaged_ff,
                np.zeros(hw, dtype=np.float32),
                lpips_spatial_fn=lpips_spatial_fn,
                base_lpips_map=base_lp,
                pred_lpips_map=pred_lp,
                has_alpha=False,
            )
            tot_rec_ff += int(m_ff["n_recovered_damaged"])
            tot_dmg_ff += int(m_ff["n_damaged"])
            n_cln_ff = int(m_ff["n_clean"])
            if n_cln_ff > 0 and math.isfinite(float(m_ff["delta_lpips_clean"])):
                clean_delta_sum_ff += float(m_ff["delta_lpips_clean"]) * float(n_cln_ff)
                tot_clean_ff += n_cln_ff

            # Inside-crop scoring region at exact trained (x0, y0) + aligned offset
            sy, sx = _g1_train_crop_slices(row, hw, int(crop_size), dry_run_mock=dry_run_mock)
            dmg_c = damaged_ff[sy, sx]
            chw = (int(dmg_c.shape[0]), int(dmg_c.shape[1]))
            m_crop = compute_sample_metrics(
                pred[sy, sx],
                base_pred[sy, sx],
                gt[sy, sx],
                img_a[sy, sx],
                img_c[sy, sx],
                dmg_c,
                dmg_c,
                np.zeros(chw, dtype=np.float32),
                lpips_spatial_fn=lpips_spatial_fn,
                base_lpips_map=base_lp[sy, sx],
                pred_lpips_map=pred_lp[sy, sx],
                has_alpha=False,
            )
            tot_rec_crop += int(m_crop["n_recovered_damaged"])
            tot_dmg_crop += int(m_crop["n_damaged"])
            n_cln_c = int(m_crop["n_clean"])
            if n_cln_c > 0 and math.isfinite(float(m_crop["delta_lpips_clean"])):
                clean_delta_sum_crop += float(m_crop["delta_lpips_clean"]) * float(n_cln_c)
                tot_clean_crop += n_cln_c
            in_crop_mask = np.zeros(hw, dtype=bool)
            in_crop_mask[sy, sx] = True
            outside_clean_mask = (~damaged_ff) & (~in_crop_mask)
            n_cln_out = int(outside_clean_mask.sum())
            if n_cln_out > 0:
                clean_delta_sum_out += float(
                    np.sum(pred_lp[outside_clean_mask] - base_lp[outside_clean_mask], dtype=np.float64)
                )
                tot_clean_out += n_cln_out
            dpsnr_crop_list.append(_compute_psnr_db(pred[sy, sx], gt[sy, sx]) - _compute_psnr_db(base_pred[sy, sx], gt[sy, sx]))

            # Teacher-flow oracle ceiling on inside-crop (diagnostic only)
            f_ba = np.asarray(raft_flow_fn(gt, img_a), dtype=np.float32)
            f_bc = np.asarray(raft_flow_fn(gt, img_c), dtype=np.float32)
            if f_ba.shape[1:] != hw:
                f_ba = _rescale_flow_2hw_numpy(f_ba, hw)
            if f_bc.shape[1:] != hw:
                f_bc = _rescale_flow_2hw_numpy(f_bc, hw)
            w_a, _ = _warp_hwc_with_flow_2hw(img_a, f_ba)
            w_c, _ = _warp_hwc_with_flow_2hw(img_c, f_bc)
            err_a = np.mean(np.abs(w_a - gt), axis=2, keepdims=True)
            err_c = np.mean(np.abs(w_c - gt), axis=2, keepdims=True)
            oracle_img = np.where(err_a <= err_c, w_a, w_c).astype(np.float32)
            ceil_lp = compute_spatial_lpips_map(oracle_img[sy, sx], gt[sy, sx], lpips_spatial_fn=lpips_spatial_fn)
            if np.all(np.isfinite(ceil_lp)):
                m_ceil = compute_sample_metrics(
                    oracle_img[sy, sx],
                    base_pred[sy, sx],
                    gt[sy, sx],
                    img_a[sy, sx],
                    img_c[sy, sx],
                    dmg_c,
                    dmg_c,
                    np.zeros(chw, dtype=np.float32),
                    lpips_spatial_fn=lpips_spatial_fn,
                    base_lpips_map=base_lp[sy, sx],
                    pred_lpips_map=ceil_lp,
                    has_alpha=False,
                )
                tot_rec_ceil += int(m_ceil["n_recovered_damaged"])

        rec_all = float(tot_rec_crop / float(tot_dmg_crop)) if tot_dmg_crop > 0 else float("nan")
        dclean = float(clean_delta_sum_crop / float(tot_clean_crop)) if tot_clean_crop > 0 else float("nan")
        dpsnr = float(np.mean(dpsnr_crop_list, dtype=np.float64)) if dpsnr_crop_list else float("nan")
        ff_rec = float(tot_rec_ff / float(tot_dmg_ff)) if tot_dmg_ff > 0 else float("nan")
        ff_dclean = float(clean_delta_sum_ff / float(tot_clean_ff)) if tot_clean_ff > 0 else float("nan")
        out_dclean = float(clean_delta_sum_out / float(tot_clean_out)) if tot_clean_out > 0 else float("nan")
        ceil_rec = float(tot_rec_ceil / float(tot_dmg_crop)) if tot_dmg_crop > 0 else float("nan")
        return {
            "inside_crop_rec_all": rec_all,
            "inside_crop_dclean": dclean,
            "inside_crop_delta_psnr_db": dpsnr,
            "n_samples": len(rows_list),
            "n_damaged_px": int(tot_dmg_crop),
            "n_clean_px": int(tot_clean_crop),
            "crop_size": int(crop_size),
            "use_ema": bool(use_ema),
            "full_frame_diag": {
                "full_frame_rec_all": ff_rec,
                "full_frame_dclean": ff_dclean,
                "outside_crop_dclean": out_dclean,
                "n_clean_outside_px": int(tot_clean_out),
                "teacher_flow_ceiling_rec_all": ceil_rec,
                "alpha": float(model.alpha.detach().cpu().item()),
                "ckpt_meta_step": meta.get("step"),
                "seed": int(seed),
            },
        }

    return _eval


def build_g2_fullframe_evaluator(
    dev_unseen_rows: Sequence[Mapping[str, str]],
    ctrl_seen_rows: Sequence[Mapping[str, str]],
    *,
    data_root: Path | str = DEFAULT_DATA_ROOT,
    eval_frames_dir: Optional[Path | str] = None,
    device: str = "cuda",
    dry_run_mock: bool = False,
    seed: int = 42,
    n_bootstrap: int = 2000,
    use_ema: bool = True,
) -> Callable[[Path], Dict[str, Any]]:
    """Build real G2 full-frame 1080p evaluator on sterile dev_unseen (16) + ctrl_seen (14)."""
    root = Path(data_root)
    dev_list = [dict(r) for r in dev_unseen_rows]
    ctrl_list = [dict(r) for r in ctrl_seen_rows]
    eff_dev = "cpu" if dry_run_mock else str(device)
    b_iters = int(n_bootstrap)
    eval_png_cache = _load_eval_frames_png_manifest(eval_frames_dir) if eval_frames_dir is not None else None

    def _eval_subset(
        rows: Sequence[Mapping[str, str]],
        model: Any,
        rife_s10_fn: Any,
        lpips_spatial_fn: Any,
        raft_flow_fn: Any,
        *,
        subset_name: str,
        ckpt_path_str: str,
        ckpt_kind: str,
    ) -> Dict[str, Any]:
        from scripts.diag_rife_anime_anatomy import (
            compute_grid_b_d0_and_tmap,
            compute_grid_b_photo_errors,
        )
        from scripts.precheck_v3.data_and_models import (
            DAMAGED_LPIPS_THRESH,
            FLOW_MISS_D0_CODES,
            _rescale_flow_2hw_numpy,
        )
        from scripts.precheck_v3.metrics_g1_v3 import (
            compute_clip_clustered_ci95,
            compute_clip_clustered_ratio_ci95,
            compute_sample_metrics,
            compute_spatial_lpips_map,
        )

        def _raise_numeric(clip_id: str, metric: str, detail: str) -> None:
            msg = (
                f"Evaluasi G2 gagal integritas numerik ({detail}) — "
                f"subset={subset_name}, clip_id={clip_id}, metric={metric}, "
                f"ckpt_kind={ckpt_kind}, ckpt={ckpt_path_str}. "
                f"Checkpoint sudah tersimpan dan dapat dievaluasi ulang lewat `--mode eval_dev --eval-ckpt {ckpt_path_str}`."
            )
            raise G2NumericEvaluationError(
                msg,
                subset=subset_name,
                clip_id=clip_id,
                metric=metric,
                ckpt_path=ckpt_path_str,
                ckpt_kind=ckpt_kind,
            )

        rec_records: List[Dict[str, Any]] = []
        dline_pairs: List[Tuple[str, float]] = []
        dpsnr_list: List[float] = []
        tot_rec = 0
        tot_dmg = 0
        tot_imp_fm = 0
        tot_wrs_fm = 0
        tot_fm = 0
        tot_clean = 0
        clean_delta_sum = 0.0
        n_clips_used = 0
        n_clips_zero_clean = 0
        vis_y_list: List[np.ndarray] = []
        vis_s_list: List[np.ndarray] = []
        series_acc: Dict[str, Dict[str, Any]] = {}

        for idx, row in enumerate(rows):
            cid = str(row.get("clip_id") or row.get("triplet_id") or f"clip_{idx}")
            ser_name = str(row.get("Series_Group_ID", "UNKNOWN")).strip().upper() or "UNKNOWN"
            img_a, gt, img_c = _decode_eval_triplet_fullframe_or_mock(
                row, root, dry_run_mock=dry_run_mock, eval_png_cache=eval_png_cache
            )
            base_pred = np.asarray(rife_s10_fn(img_a, img_c)["pred"], dtype=np.float32)
            pred, vis_logits = _run_anime_v3_inference_rgb(model, img_a, img_c, eff_dev)

            base_lp = np.asarray(compute_spatial_lpips_map(base_pred, gt, lpips_spatial_fn=lpips_spatial_fn), dtype=np.float32)
            pred_lp = np.asarray(compute_spatial_lpips_map(pred, gt, lpips_spatial_fn=lpips_spatial_fn), dtype=np.float32)
            # #757: Reject any non-finite LPIPS pixel BEFORE any mask/aggregation!
            if not bool(np.all(np.isfinite(base_lp))):
                n_bad = int(np.sum(~np.isfinite(base_lp)))
                _raise_numeric(cid, "base_lpips_map", f"base_lpips_map mengandung {n_bad} piksel NaN/Inf")
            if not bool(np.all(np.isfinite(pred_lp))):
                n_bad = int(np.sum(~np.isfinite(pred_lp)))
                _raise_numeric(cid, "pred_lpips_map", f"pred_lpips_map mengandung {n_bad} piksel NaN/Inf")

            hw = (int(gt.shape[0]), int(gt.shape[1]))
            damaged = base_lp >= float(DAMAGED_LPIPS_THRESH)

            # Canonical WF #29 GT-anchored RAFT D0 classification (fail-closed, NO silent fallback!)
            flow_ba = np.asarray(raft_flow_fn(gt, img_a), dtype=np.float32)
            flow_ab = np.asarray(raft_flow_fn(img_a, gt), dtype=np.float32)
            flow_bc = np.asarray(raft_flow_fn(gt, img_c), dtype=np.float32)
            flow_cb = np.asarray(raft_flow_fn(img_c, gt), dtype=np.float32)
            if flow_ba.shape[1:] != hw:
                flow_ba = _rescale_flow_2hw_numpy(flow_ba, hw)
            if flow_ab.shape[1:] != hw:
                flow_ab = _rescale_flow_2hw_numpy(flow_ab, hw)
            if flow_bc.shape[1:] != hw:
                flow_bc = _rescale_flow_2hw_numpy(flow_bc, hw)
            if flow_cb.shape[1:] != hw:
                flow_cb = _rescale_flow_2hw_numpy(flow_cb, hw)

            photo = compute_grid_b_photo_errors(img_a, gt, img_c, flow_ba, flow_bc)
            d0 = compute_grid_b_d0_and_tmap(
                damaged_mask=damaged,
                is_hard_cut_or_held=False,
                flow_ba=flow_ba,
                flow_ab=flow_ab,
                flow_bc=flow_bc,
                flow_cb=flow_cb,
                photo_err_min=photo["photo_err_min"],
                err_ba=photo["err_ba"],
                err_bc=photo["err_bc"],
                in_bounds_a=photo["in_bounds_a"],
                in_bounds_c=photo["in_bounds_c"],
            )
            d0_cat_map = d0["cat_map"].astype(np.uint8)
            flow_miss = np.isin(d0_cat_map, FLOW_MISS_D0_CODES).astype(bool)

            alpha_zeros = np.zeros(hw, dtype=np.float32)
            m_pred = compute_sample_metrics(
                pred,
                base_pred,
                gt,
                img_a,
                img_c,
                damaged,
                flow_miss,
                alpha_zeros,
                d0_cat_map=d0_cat_map,
                lpips_spatial_fn=lpips_spatial_fn,
                base_lpips_map=base_lp,
                pred_lpips_map=pred_lp,
                has_alpha=False,
            )
            m_base = compute_sample_metrics(
                base_pred,
                base_pred,
                gt,
                img_a,
                img_c,
                damaged,
                flow_miss,
                alpha_zeros,
                d0_cat_map=d0_cat_map,
                lpips_spatial_fn=lpips_spatial_fn,
                base_lpips_map=base_lp,
                pred_lpips_map=base_lp,
                has_alpha=False,
            )

            tot_rec += int(m_pred["n_recovered_damaged"])
            tot_dmg += int(m_pred["n_damaged"])
            tot_imp_fm += int(m_pred["n_improved_fm"])
            tot_wrs_fm += int(m_pred["n_worsened_fm"])
            tot_fm += int(m_pred["n_flow_miss"])
            n_cln = int(m_pred["n_clean"])
            clip_clean_delta_sum = 0.0
            if n_cln == 0:
                # Valid clip with all-finite LPIPS maps but 0 clean pixels: counts as validated with zero pixel weight
                n_clips_zero_clean += 1
            else:
                clip_dclean = float(m_pred["delta_lpips_clean"])
                if not math.isfinite(clip_dclean):
                    _raise_numeric(cid, "delta_lpips_clean", f"delta_lpips_clean={clip_dclean!r} non-finite pada n_clean={n_cln}")
                clip_clean_delta_sum = clip_dclean * float(n_cln)
                clean_delta_sum += clip_clean_delta_sum
                tot_clean += n_cln

            rec_records.append(
                {
                    "clip_id": cid,
                    "n_recovered_damaged": float(m_pred["n_recovered_damaged"]),
                    "n_damaged": float(m_pred["n_damaged"]),
                }
            )
            pred_lf1 = float(m_pred["line_art"]["line_f1_1px"])
            base_lf1 = float(m_base["line_art"]["line_f1_1px"])
            dline = pred_lf1 - base_lf1
            if not (math.isfinite(pred_lf1) and math.isfinite(base_lf1) and math.isfinite(dline)):
                _raise_numeric(
                    cid,
                    "delta_line_f1_1px",
                    f"pred_line_f1={pred_lf1!r}, base_line_f1={base_lf1!r}, delta_line_f1={dline!r} non-finite",
                )
            dline_pairs.append((cid, dline))

            psnr_pred = _compute_psnr_db(pred, gt)
            psnr_base = _compute_psnr_db(base_pred, gt)
            dpsnr_val = psnr_pred - psnr_base
            if not (math.isfinite(psnr_pred) and math.isfinite(psnr_base) and math.isfinite(dpsnr_val)):
                _raise_numeric(
                    cid,
                    "delta_psnr_db",
                    f"psnr_pred={psnr_pred!r}, psnr_base={psnr_base!r}, delta_psnr_db={dpsnr_val!r} non-finite",
                )
            dpsnr_list.append(dpsnr_val)
            n_clips_used += 1

            sa = series_acc.setdefault(
                ser_name,
                {
                    "n_clips": 0,
                    "n_clips_zero_clean": 0,
                    "tot_rec": 0,
                    "tot_dmg": 0,
                    "tot_imp_fm": 0,
                    "tot_wrs_fm": 0,
                    "tot_fm": 0,
                    "tot_clean": 0,
                    "clean_delta_sum": 0.0,
                    "dline_vals": [],
                    "dpsnr_vals": [],
                },
            )
            sa["n_clips"] += 1
            if n_cln == 0:
                sa["n_clips_zero_clean"] += 1
            else:
                sa["clean_delta_sum"] += clip_clean_delta_sum
                sa["tot_clean"] += n_cln
            sa["tot_rec"] += int(m_pred["n_recovered_damaged"])
            sa["tot_dmg"] += int(m_pred["n_damaged"])
            sa["tot_imp_fm"] += int(m_pred["n_improved_fm"])
            sa["tot_wrs_fm"] += int(m_pred["n_worsened_fm"])
            sa["tot_fm"] += int(m_pred["n_flow_miss"])
            sa["dline_vals"].append(dline)
            sa["dpsnr_vals"].append(dpsnr_val)

            # Canonical shared visibility ROC-AUC: 3.0 px full-res FB (= 1.5 px half-res teacher) + identical neg rule
            vis_prob_vis = 1.0 / (1.0 + np.exp(-np.clip(vis_logits, -20.0, 20.0)))
            fb_vis_a, inb_vis_a = _fb_consistency_fullres_3px(flow_ba, flow_ab, abs_px=3.0, rel=0.05)
            fb_vis_c, inb_vis_c = _fb_consistency_fullres_3px(flow_bc, flow_cb, abs_px=3.0, rel=0.05)
            err_ba = np.asarray(photo["err_ba"], dtype=np.float32)
            err_bc = np.asarray(photo["err_bc"], dtype=np.float32)
            for ch_idx, (fb_v, inb_v, err_v) in enumerate(((fb_vis_a, inb_vis_a, err_ba), (fb_vis_c, inb_vis_c, err_bc))):
                pos_vis, valid_vis = compute_visibility_labels(fb_v, inb_v, err_v)
                v_mask = valid_vis[::4, ::4]
                if np.any(v_mask):
                    y_sub = pos_vis[::4, ::4][v_mask].astype(np.int32)
                    s_sub = vis_prob_vis[ch_idx, ::4, ::4][v_mask].astype(np.float32)
                    vis_y_list.append(y_sub)
                    vis_s_list.append(s_sub)

        if n_clips_used != len(rows):
            _raise_numeric(
                "<subset_aggregate>",
                "n_clips_used",
                f"n_clips_used ({n_clips_used}) != len(rows) ({len(rows)})",
            )
        if len(rows) > 0 and tot_clean <= 0:
            _raise_numeric(
                "<subset_aggregate>",
                "delta_lpips_clean",
                f"subset memiliki 0 piksel clean dari {n_clips_used} klip (n_clips_zero_clean={n_clips_zero_clean})",
            )

        rec_all = float(tot_rec / float(tot_dmg)) if tot_dmg > 0 else float("nan")
        net_fm = float((tot_imp_fm - tot_wrs_fm) / float(tot_fm)) if tot_fm > 0 else float("nan")
        dclean = float(clean_delta_sum / float(tot_clean)) if tot_clean > 0 else float("nan")
        rec_ci95 = compute_clip_clustered_ratio_ci95(
            rec_records, "n_recovered_damaged", "n_damaged", n_bootstrap=b_iters, seed=int(seed)
        )
        dline_ci95 = compute_clip_clustered_ci95(dline_pairs, n_bootstrap=b_iters, seed=int(seed))
        dline_mean = float(dline_ci95["mean"]) if dline_ci95.get("valid") else float("nan")
        dpsnr = float(np.mean(dpsnr_list, dtype=np.float64)) if dpsnr_list else float("nan")
        if len(rows) > 0:
            if not math.isfinite(dclean):
                _raise_numeric("<subset_aggregate>", "delta_lpips_clean", f"agregat global delta_lpips_clean={dclean!r} non-finite")
            if not math.isfinite(dline_mean):
                _raise_numeric("<subset_aggregate>", "delta_line_f1_1px", f"agregat global delta_line_f1_1px={dline_mean!r} non-finite")
            if not math.isfinite(dpsnr):
                _raise_numeric("<subset_aggregate>", "delta_psnr_db", f"agregat global delta_psnr_db={dpsnr!r} non-finite")

        vis_auc = float("nan")
        if vis_y_list:
            y_all = np.concatenate(vis_y_list)
            s_all = np.concatenate(vis_s_list)
            vis_auc = compute_binary_roc_auc(y_all, s_all)

        per_series: Dict[str, Dict[str, Any]] = {}
        for ser_k, sa in sorted(series_acc.items()):
            ser_zero_clean = int(sa["tot_clean"]) <= 0
            ser_dclean = float("nan") if ser_zero_clean else float(sa["clean_delta_sum"] / float(sa["tot_clean"]))
            ser_dline = float(np.mean(sa["dline_vals"], dtype=np.float64)) if sa["dline_vals"] else float("nan")
            ser_dpsnr = float(np.mean(sa["dpsnr_vals"], dtype=np.float64)) if sa["dpsnr_vals"] else float("nan")
            if (not ser_zero_clean) and (not math.isfinite(ser_dclean)):
                _raise_numeric(f"series:{ser_k}", "per_series.delta_lpips_clean", f"delta_lpips_clean={ser_dclean!r} non-finite")
            if not math.isfinite(ser_dline):
                _raise_numeric(f"series:{ser_k}", "per_series.delta_line_f1_1px", f"delta_line_f1_1px={ser_dline!r} non-finite")
            if not math.isfinite(ser_dpsnr):
                _raise_numeric(f"series:{ser_k}", "per_series.delta_psnr_db", f"delta_psnr_db={ser_dpsnr!r} non-finite")
            per_series[ser_k] = {
                "n_clips": int(sa["n_clips"]),
                "n_clips_used": int(sa["n_clips"]),
                "n_clips_zero_clean": int(sa["n_clips_zero_clean"]),
                "n_clean_px": int(sa["tot_clean"]),
                "zero_clean_series": bool(ser_zero_clean),
                "recovery_all_damaged": float(sa["tot_rec"] / float(sa["tot_dmg"])) if sa["tot_dmg"] > 0 else float("nan"),
                "net_flow_miss_recovery": (
                    float((sa["tot_imp_fm"] - sa["tot_wrs_fm"]) / float(sa["tot_fm"])) if sa["tot_fm"] > 0 else float("nan")
                ),
                "delta_lpips_clean": ser_dclean,
                "delta_line_f1_1px": ser_dline,
                "delta_psnr_db": ser_dpsnr,
            }

        return {
            "recovery_all_damaged": rec_all,
            "recovery_ci95": rec_ci95,
            "net_flow_miss_recovery": net_fm,
            "delta_lpips_clean": dclean,
            "delta_line_f1_1px": dline_mean,
            "delta_line_f1_1px_ci95": dline_ci95,
            "delta_psnr_db": dpsnr,
            "vis_auc_dev": vis_auc,
            "n_clips": len(rows),
            "n_clips_used": int(n_clips_used),
            "n_clips_zero_clean": int(n_clips_zero_clean),
            "n_clean_px": int(tot_clean),
            "per_series": per_series,
        }

    def _eval(ema_ckpt_path: Path) -> Dict[str, Any]:
        import torch
        from model.IFNet_AnimeV3 import load_anime_v3_checkpoint
        from scripts.precheck_v3.data_and_models import build_precheck_models

        assert_sterile_wf30_rows(dev_list, allowed_series=DEV_UNSEEN_SERIES, context="eval_g2:dev_unseen")
        assert_sterile_wf30_rows(ctrl_list, allowed_series=TRAIN_SERIES_G1_G2, context="eval_g2:ctrl_seen")

        ckpt_p_str = str(Path(ema_ckpt_path))
        ckpt_kind = "ema" if bool(use_ema) else "raw"
        model = None
        bundle = None
        try:
            model, meta = load_anime_v3_checkpoint(Path(ema_ckpt_path), device=eff_dev, use_ema=bool(use_ema))
            model.eval()
            alpha_val = float(model.alpha.detach().cpu().item())
            bundle = build_precheck_models(data_root=root, device=eff_dev, dry_run_mock=dry_run_mock)

            try:
                dev_res = _eval_subset(
                    dev_list,
                    model,
                    bundle["rife_s10_fn"],
                    bundle["lpips_spatial_fn"],
                    bundle["raft_flow_fn"],
                    subset_name="dev_unseen",
                    ckpt_path_str=ckpt_p_str,
                    ckpt_kind=ckpt_kind,
                )
                ctrl_res = (
                    _eval_subset(
                        ctrl_list,
                        model,
                        bundle["rife_s10_fn"],
                        bundle["lpips_spatial_fn"],
                        bundle["raft_flow_fn"],
                        subset_name="ctrl_seen",
                        ckpt_path_str=ckpt_p_str,
                        ckpt_kind=ckpt_kind,
                    )
                    if ctrl_list
                    else {"n_clips": 0, "n_clips_used": 0, "n_clips_zero_clean": 0, "n_clean_px": 0, "per_series": {}}
                )
            except G2NumericEvaluationError as exc:
                if bool(use_ema):
                    raise
                return {
                    "status": "invalid",
                    "invalid": True,
                    "numeric_error": {
                        "subset": exc.subset,
                        "clip_id": exc.clip_id,
                        "metric": exc.metric,
                        "ckpt_kind": exc.ckpt_kind,
                        "ckpt_path": exc.ckpt_path,
                        "message": str(exc),
                    },
                    "alpha": alpha_val,
                    "ckpt_meta_step": meta.get("step"),
                    "use_ema": False,
                }

            dev_res["ctrl_seen_summary"] = ctrl_res
            dev_res["alpha"] = alpha_val
            dev_res["ckpt_meta_step"] = meta.get("step")
            dev_res["use_ema"] = bool(use_ema)
            return dev_res
        finally:
            del model, bundle
            gc.collect()
            if eff_dev.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()

    return _eval


def _sanitize_json_payload(obj: Any) -> Any:
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_json_payload(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_payload(v) for v in obj]
    return obj


def _atomic_write_json_safe(path: Path, payload: Any) -> None:
    _atomic_write_json(path, _sanitize_json_payload(payload))


# --------------------------------------------------------------------------- Pipeline Entrypoint & CLI


def run_anime_v3_pipeline(
    *,
    mode: str = "g0_probe",
    arm: str = "C",
    data_root: Path | str = DEFAULT_DATA_ROOT,
    splits_dir: Optional[Path | str] = None,
    use_prebuilt_splits: bool = False,
    teacher_shards_dir: Optional[Path | str] = None,
    eval_frames_dir: Optional[Path | str] = None,
    train_fullframe_dir: Optional[Path | str] = None,
    out_dir: Path | str = "07_EVAL_RESULTS/wf30_anime_v3",
    backbone_ckpt: Optional[Path | str] = None,
    eval_ckpt: Optional[Path | str] = None,
    expected_flownet_sha256: Optional[str] = None,
    expected_raft_sha256: Optional[str] = None,
    device: str = "cuda",
    dry_run_mock: bool = False,
    crop_size: int = 576,
    effective_batch: int = LOCKED_EFFECTIVE_BATCH,
    microbatch: int = 1,
    seed: int = 42,
    num_workers: int = 2,
    prefetch_factor: int = 2,
    pin_memory: bool = True,
    resume: bool = True,
    g1_steps: int = G1_BASE_STEPS,
    g1_allow_extend: bool = False,
    g1_force_extended: bool = False,
    g2_epochs: int = G2_EPOCHS,
    full_epochs: int = 10,
    save_every_steps: int = 250,
    max_steps_override: Optional[int] = None,
    enforce_exact_counts: bool = True,
    check_frame_hashes: Optional[bool] = None,
    vram_probe_fn: Optional[Callable[[int, int], Tuple[bool, float]]] = None,
    g1_eval_fn: Optional[Callable[[Path], Dict[str, Any]]] = None,
    raw_g1_eval_fn: Optional[Callable[[Path], Dict[str, Any]]] = None,
    g2_eval_fn: Optional[Callable[[Path], Dict[str, Any]]] = None,
    raw_g2_eval_fn: Optional[Callable[[Path], Dict[str, Any]]] = None,
    teacher_exclude_clean: bool = False,
    w_teacher_flow: Optional[float] = None,
    teacher_grad_tau: float = 0.0,
    w_clean_anchor: float = DEFAULT_W_CLEAN_ANCHOR,
    w_clean_flow_anchor: float = DEFAULT_W_CLEAN_FLOW_ANCHOR,
    unfrozen_blocks: Optional[Sequence[str] | str] = None,
    lr_backbone: float = LOCKED_LR_BACKBONE,
    fullframe_base_cache_dir: Optional[Path | str] = None,
    verify_cache_bit_equal_dir: Optional[Path | str] = None,
    block1_grad_ckpt: bool = False,
    pregate_proof_json: Optional[Path | str] = None,
    context_mode: str = DEFAULT_CONTEXT_MODE,
    context_margin: Optional[int] = None,
    enable_gated_residual_flow: bool = False,
    gate_base_ch: int = WF33_DEFAULT_GATE_BASE_CH,
    twin_grad_ckpt: bool = False,
    gate_warmup_steps: int = WF33_DEFAULT_GATE_WARMUP_STEPS,
    mixed_crop_ratio: float = WF33_DEFAULT_MIXED_CROP_RATIO,
    train_series_filter: str = "",
    clean_v2_sigma: float = WF33_DEFAULT_CLEAN_V2_SIGMA,
    clean_v2_tau: float = WF33_DEFAULT_CLEAN_V2_TAU,
    w_gate: float = WF33_DEFAULT_W_GATE,
    w_delta_clean_reg: float = WF33_DEFAULT_W_DELTA_CLEAN_REG,
    deterministic_base_label: bool = False,
    gate_arch_version: str = WF34_DEFAULT_GATE_ARCH_VERSION,
    use_dark_ridge_lines: bool = False,
    gate_loss_mode: str = WF34_DEFAULT_GATE_LOSS_MODE,
    w_gate_hinge: float = WF34_DEFAULT_W_GATE_HINGE,
    gate_hinge_tau: float = WF34_DEFAULT_GATE_HINGE_TAU,
    lr_gate_p1: Optional[float] = None,
    wd_gate: Optional[float] = None,
    freeze_gate_phase2: bool = False,
    teacher_use_twin_flow: bool = False,
    gate_dropout: Optional[float] = None,
    w_delta_line_mult: float = WF34_DEFAULT_W_DELTA_LINE_MULT,
    phase1_min_auc: float = WF34_DEFAULT_PHASE1_MIN_AUC,
    phase1_min_g_dmg: float = WF34_DEFAULT_PHASE1_MIN_G_DMG,
    phase1_max_g_cln_line: float = WF34_DEFAULT_PHASE1_MAX_G_CLN_LINE,
    phase2_max_clean_line_drift_px: float = WF34_DEFAULT_PHASE2_MAX_CLEAN_LINE_DRIFT_PX,
    w_gate_dmg: Optional[float] = None,
    w_gate_clean: Optional[float] = None,
    w_gate_clean_line: Optional[float] = None,
    clean_label_version: str = WF35_DEFAULT_CLEAN_LABEL_VERSION,
    clean_v3_tau_dmg: float = WF35_DEFAULT_CLEAN_V3_TAU_DMG,
    clean_v3_tau_clean: float = WF35_DEFAULT_CLEAN_V3_TAU_CLEAN,
    clean_v3_l1_clean_max: float = WF35_DEFAULT_CLEAN_V3_L1_CLEAN_MAX,
    clean_v3_l1_dmg_min: float = WF35_DEFAULT_CLEAN_V3_L1_DMG_MIN,
    h2_holdout_slice: str = WF35_DEFAULT_H2_HOLDOUT_SLICE,
    phase1_lpips_gate_json: Optional[Path | str] = None,
    enable_gated_twin_mask: bool = False,
    w_mask_clean_reg: float = WF36_DEFAULT_W_MASK_CLEAN_REG,
    w_mask_tv: float = WF36_DEFAULT_W_MASK_TV,
    phase2_max_clean_nl_drift_px: Optional[float] = None,
    phase2_max_delta_l1_clean: Optional[float] = None,
    init_from_phase1_state: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Unified portable CLI entrypoint for WF #30/#31/#32/#33/#34/#35/#36 (Local 8 GB & Google Colab)."""
    if mode not in VALID_MODES:
        raise ValueError(f"--mode wajib salah satu dari {VALID_MODES}, diterima: {mode!r}")
    validate_sterile_out_dir(out_dir, mode=mode)
    cm, cmarg = validate_context_config(context_mode, context_margin)
    if cm == "patch" and (fullframe_base_cache_dir is not None or verify_cache_bit_equal_dir is not None):
        raise ValueError(
            "--fullframe-base-cache-dir dan --verify-cache-bit-equal-dir hanya valid pada --context-mode fullframe "
            "(fail-closed pada --context-mode patch)."
        )
    eff_unfrozen = parse_unfrozen_blocks(unfrozen_blocks)
    eff_lr_bb = validate_lr_backbone(lr_backbone)
    eff_max_steps_override = validate_max_steps_override(max_steps_override)
    eff_b1_ckpt = bool(block1_grad_ckpt)
    h2_cfg = validate_h2_config(
        enable_gated_residual_flow=enable_gated_residual_flow,
        gate_base_ch=gate_base_ch,
        twin_grad_ckpt=twin_grad_ckpt,
        gate_warmup_steps=gate_warmup_steps,
        mixed_crop_ratio=mixed_crop_ratio,
        train_series_filter=train_series_filter,
        clean_v2_sigma=clean_v2_sigma,
        clean_v2_tau=clean_v2_tau,
        w_gate=w_gate,
        w_delta_clean_reg=w_delta_clean_reg,
        deterministic_base_label=deterministic_base_label,
        gate_arch_version=gate_arch_version,
        use_dark_ridge_lines=use_dark_ridge_lines,
        gate_loss_mode=gate_loss_mode,
        w_gate_hinge=w_gate_hinge,
        gate_hinge_tau=gate_hinge_tau,
        lr_gate_p1=lr_gate_p1,
        wd_gate=wd_gate,
        freeze_gate_phase2=freeze_gate_phase2,
        teacher_use_twin_flow=teacher_use_twin_flow,
        gate_dropout=gate_dropout,
        w_delta_line_mult=w_delta_line_mult,
        phase1_min_auc=phase1_min_auc,
        phase1_min_g_dmg=phase1_min_g_dmg,
        phase1_max_g_cln_line=phase1_max_g_cln_line,
        phase2_max_clean_line_drift_px=phase2_max_clean_line_drift_px,
        w_gate_dmg=w_gate_dmg,
        w_gate_clean=w_gate_clean,
        w_gate_clean_line=w_gate_clean_line,
        clean_label_version=clean_label_version,
        clean_v3_tau_dmg=clean_v3_tau_dmg,
        clean_v3_tau_clean=clean_v3_tau_clean,
        clean_v3_l1_clean_max=clean_v3_l1_clean_max,
        clean_v3_l1_dmg_min=clean_v3_l1_dmg_min,
        h2_holdout_slice=h2_holdout_slice,
        enable_gated_twin_mask=enable_gated_twin_mask,
        w_mask_clean_reg=w_mask_clean_reg,
        w_mask_tv=w_mask_tv,
        phase2_max_clean_nl_drift_px=phase2_max_clean_nl_drift_px,
        phase2_max_delta_l1_clean=phase2_max_delta_l1_clean,
    )
    h2_enabled = bool(h2_cfg["enable_gated_residual_flow"])
    wf32_nondefault = _is_wf32_nondefault_config(
        w_clean_flow_anchor=w_clean_flow_anchor,
        unfrozen_blocks=eff_unfrozen,
        lr_backbone=eff_lr_bb,
        block1_grad_ckpt=eff_b1_ckpt,
        enable_gated_residual_flow=h2_enabled,
    )
    _guard_wf32_sterile_g2_cli(
        mode=mode,
        wf32_nondefault=wf32_nondefault,
        max_steps_override=eff_max_steps_override,
        dry_run_mock=bool(dry_run_mock),
        from_cli=False,
    )
    if mode == "g2_train_sterile" and (not dry_run_mock) and (not use_prebuilt_splits):
        raise ValueError(
            "--mode g2_train_sterile non-mock WAJIB menggunakan --use-prebuilt-splits agar tidak membaca "
            "manifest/frame dev_unseen pada jalur build_and_audit_wf30_splits (fail-closed #777)."
        )

    # Uniform multi-arm G1 controller: run A, B, C to 1,500 steps, then extend ALL 3 uniformly to 3,000 if any qualifies
    if mode == "g1_overfit" and str(arm) == "ALL":
        _validate_nonneg_finite(w_clean_anchor, "w_clean_anchor")
        _validate_nonneg_finite(w_clean_flow_anchor, "w_clean_flow_anchor")
        _validate_nonneg_finite(teacher_grad_tau, "teacher_grad_tau")
        if w_teacher_flow is not None:
            _validate_nonneg_finite(w_teacher_flow, "w_teacher_flow")
        od_all = Path(out_dir)
        od_all.mkdir(parents=True, exist_ok=True)
        arms_abc = ("A", "B", "C")
        pass1: Dict[str, Any] = {}
        for a_name in arms_abc:
            pass1[a_name] = run_anime_v3_pipeline(
                mode="g1_overfit",
                arm=a_name,
                data_root=data_root,
                splits_dir=splits_dir,
                use_prebuilt_splits=use_prebuilt_splits,
                teacher_shards_dir=teacher_shards_dir,
                eval_frames_dir=eval_frames_dir,
                train_fullframe_dir=train_fullframe_dir,
                out_dir=od_all / f"arm_{a_name}",
                backbone_ckpt=backbone_ckpt,
                expected_flownet_sha256=expected_flownet_sha256,
                expected_raft_sha256=expected_raft_sha256,
                device=device,
                dry_run_mock=dry_run_mock,
                crop_size=crop_size,
                effective_batch=effective_batch,
                microbatch=microbatch,
                seed=seed,
                num_workers=num_workers,
                prefetch_factor=prefetch_factor,
                pin_memory=pin_memory,
                resume=resume,
                g1_steps=g1_steps,
                g1_allow_extend=False,
                g1_force_extended=False,
                save_every_steps=save_every_steps,
                max_steps_override=eff_max_steps_override,
                enforce_exact_counts=enforce_exact_counts,
                check_frame_hashes=check_frame_hashes,
                g1_eval_fn=g1_eval_fn,
                raw_g1_eval_fn=raw_g1_eval_fn,
                teacher_exclude_clean=teacher_exclude_clean,
                w_teacher_flow=(None if a_name == "A" else w_teacher_flow),
                teacher_grad_tau=teacher_grad_tau,
                w_clean_anchor=w_clean_anchor,
                w_clean_flow_anchor=w_clean_flow_anchor,
                unfrozen_blocks=eff_unfrozen,
                lr_backbone=eff_lr_bb,
                fullframe_base_cache_dir=fullframe_base_cache_dir,
                verify_cache_bit_equal_dir=verify_cache_bit_equal_dir,
                block1_grad_ckpt=eff_b1_ckpt,
                context_mode=cm,
                context_margin=cmarg,
            )
        any_need_ext = any(bool(r.get("extension_recommended", False)) for r in pass1.values())
        final_arms = pass1
        uniform_extended = False
        if any_need_ext and int(g1_steps) < G1_EXTENDED_STEPS:
            uniform_extended = True
            final_arms = {}
            for a_name in arms_abc:
                final_arms[a_name] = run_anime_v3_pipeline(
                    mode="g1_overfit",
                    arm=a_name,
                    data_root=data_root,
                    splits_dir=splits_dir,
                    use_prebuilt_splits=use_prebuilt_splits,
                    teacher_shards_dir=teacher_shards_dir,
                    eval_frames_dir=eval_frames_dir,
                    train_fullframe_dir=train_fullframe_dir,
                    out_dir=od_all / f"arm_{a_name}",
                    backbone_ckpt=backbone_ckpt,
                    expected_flownet_sha256=expected_flownet_sha256,
                    expected_raft_sha256=expected_raft_sha256,
                    device=device,
                    dry_run_mock=dry_run_mock,
                    crop_size=crop_size,
                    effective_batch=effective_batch,
                    microbatch=microbatch,
                    seed=seed,
                    num_workers=num_workers,
                    prefetch_factor=prefetch_factor,
                    pin_memory=pin_memory,
                    resume=resume,
                    g1_steps=G1_EXTENDED_STEPS,
                    g1_allow_extend=False,
                    g1_force_extended=True,
                    save_every_steps=save_every_steps,
                    max_steps_override=eff_max_steps_override,
                    enforce_exact_counts=enforce_exact_counts,
                    check_frame_hashes=check_frame_hashes,
                    g1_eval_fn=g1_eval_fn,
                    raw_g1_eval_fn=raw_g1_eval_fn,
                    teacher_exclude_clean=teacher_exclude_clean,
                    w_teacher_flow=(None if a_name == "A" else w_teacher_flow),
                    teacher_grad_tau=teacher_grad_tau,
                    w_clean_anchor=w_clean_anchor,
                    w_clean_flow_anchor=w_clean_flow_anchor,
                    unfrozen_blocks=eff_unfrozen,
                    lr_backbone=eff_lr_bb,
                    fullframe_base_cache_dir=fullframe_base_cache_dir,
                    verify_cache_bit_equal_dir=verify_cache_bit_equal_dir,
                    block1_grad_ckpt=eff_b1_ckpt,
                    context_mode=cm,
                    context_margin=cmarg,
                )
        out_all = {
            "mode": "g1_overfit",
            "arm": "ALL",
            "context_mode": cm,
            "context_margin": int(cmarg),
            "uniform_extended_from_step0": uniform_extended,
            "passed": all(bool(r.get("passed", False)) for r in final_arms.values()),
            "arms": final_arms,
        }
        _atomic_write_json_safe(od_all / "g1_overfit_all_arms_result.json", out_all)
        return out_all

    eff_arm_cfg = resolve_effective_loss_config(
        arm,
        teacher_exclude_clean=teacher_exclude_clean,
        w_teacher_flow=w_teacher_flow,
        teacher_grad_tau=teacher_grad_tau,
        w_clean_anchor=w_clean_anchor,
        w_clean_flow_anchor=w_clean_flow_anchor,
    )

    root = Path(data_root)
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    ckpt_p = Path(backbone_ckpt) if backbone_ckpt is not None else None
    eval_ckpt_p = Path(eval_ckpt) if eval_ckpt is not None else None
    eff_dev = "cpu" if dry_run_mock else str(device)
    eff_flownet_sha = (
        expected_flownet_sha256 if expected_flownet_sha256 is not None else (None if dry_run_mock else PINNED_FLOWNET_SHA256)
    )
    eff_raft_sha = (
        expected_raft_sha256 if expected_raft_sha256 is not None else (None if dry_run_mock else PINNED_RAFT_SHA256)
    )

    if mode == "g0_probe":
        return run_g0_probe(
            data_root=root,
            out_dir=od,
            backbone_ckpt=ckpt_p,
            device=eff_dev,
            dry_run_mock=dry_run_mock,
            seed=seed,
            expected_flownet_sha256=eff_flownet_sha,
            vram_probe_fn=vram_probe_fn,
            teacher_exclude_clean=eff_arm_cfg["teacher_exclude_clean"],
            w_teacher_flow=eff_arm_cfg["w_teacher_flow"],
            teacher_grad_tau=eff_arm_cfg["teacher_grad_tau"],
            w_clean_anchor=eff_arm_cfg["w_clean_anchor"],
            w_clean_flow_anchor=eff_arm_cfg["w_clean_flow_anchor"],
            unfrozen_blocks=eff_unfrozen,
            lr_backbone=eff_lr_bb,
            block1_grad_ckpt=eff_b1_ckpt,
            context_mode=cm,
            context_margin=cmarg,
            enable_gated_residual_flow=h2_enabled,
            gate_base_ch=int(h2_cfg["gate_base_ch"]),
            twin_grad_ckpt=bool(h2_cfg["twin_grad_ckpt"]),
            clean_v2_sigma=float(h2_cfg["clean_v2_sigma"]),
            clean_v2_tau=float(h2_cfg["clean_v2_tau"]),
            w_gate=float(h2_cfg["w_gate"]),
            w_delta_clean_reg=float(h2_cfg["w_delta_clean_reg"]),
            deterministic_base_label=bool(h2_cfg["deterministic_base_label"]),
            gate_arch_version=str(h2_cfg["gate_arch_version"]),
            use_dark_ridge_lines=bool(h2_cfg["use_dark_ridge_lines"]),
            gate_loss_mode=str(h2_cfg["gate_loss_mode"]),
            w_gate_hinge=float(h2_cfg["w_gate_hinge"]),
            gate_hinge_tau=float(h2_cfg["gate_hinge_tau"]),
            lr_gate_p1=lr_gate_p1,
            wd_gate=wd_gate,
            freeze_gate_phase2=bool(h2_cfg["freeze_gate_phase2"]),
            teacher_use_twin_flow=bool(h2_cfg["teacher_use_twin_flow"]),
            gate_dropout=gate_dropout,
            w_delta_line_mult=float(h2_cfg["w_delta_line_mult"]),
            w_gate_dmg=w_gate_dmg,
            w_gate_clean=w_gate_clean,
            w_gate_clean_line=w_gate_clean_line,
            clean_label_version=str(h2_cfg["clean_label_version"]),
            clean_v3_tau_dmg=float(h2_cfg["clean_v3_tau_dmg"]),
            clean_v3_tau_clean=float(h2_cfg["clean_v3_tau_clean"]),
            clean_v3_l1_clean_max=float(h2_cfg["clean_v3_l1_clean_max"]),
            clean_v3_l1_dmg_min=float(h2_cfg["clean_v3_l1_dmg_min"]),
            h2_holdout_slice=str(h2_cfg["h2_holdout_slice"]),
            enable_gated_twin_mask=bool(h2_cfg["enable_gated_twin_mask"]),
            w_mask_clean_reg=float(h2_cfg["w_mask_clean_reg"]),
            w_mask_tv=float(h2_cfg["w_mask_tv"]),
            phase2_max_clean_nl_drift_px=h2_cfg["phase2_max_clean_nl_drift_px"],
            phase2_max_delta_l1_clean=h2_cfg["phase2_max_delta_l1_clean"],
        )

    pregate_verified: Optional[Dict[str, Any]] = None
    if mode == "eval_dev":
        target_eval_ckpt = eval_ckpt_p if eval_ckpt_p is not None else ckpt_p
        if target_eval_ckpt is None:
            raise ValueError("--eval-ckpt wajib diberikan pada --mode eval_dev.")
        if _is_wf32_checkpoint(target_eval_ckpt) or (pregate_proof_json is not None):
            pregate_verified = verify_wf32_pregate_proof(pregate_proof_json, target_eval_ckpt)

    # Verify RAFT weight SHA upfront on non-mock (pinned default!)
    if (not dry_run_mock) and (eff_raft_sha is not None):
        raft_p = root / RAFT_TEACHER_CKPT_REL
        if not raft_p.is_file():
            raise FileNotFoundError(f"Checkpoint RAFT wajib tersedia pada mode non-mock: {raft_p}")
        got_raft_sha = _sha256_file(raft_p)
        if got_raft_sha != str(eff_raft_sha):
            raise ValueError(f"SHA-256 RAFT mismatch: {got_raft_sha} != {eff_raft_sha!r}")

    # Load sterile splits: either prebuilt Colab splits (SHA & hash-audit verified) or build & audit from source manifests
    eff_check_hashes = (not dry_run_mock) if check_frame_hashes is None else bool(check_frame_hashes)
    if use_prebuilt_splits:
        s_dir = Path(splits_dir) if splits_dir is not None else (root / "splits")
        split_res = load_and_verify_prebuilt_wf30_splits(
            s_dir,
            enforce_exact_counts=(enforce_exact_counts and (not dry_run_mock)),
            require_frame_hashes_checked=(not dry_run_mock),
        )
    else:
        split_res = build_and_audit_wf30_splits(
            data_root=root,
            enforce_exact_counts=(enforce_exact_counts and (not dry_run_mock)),
            check_frame_hashes=eff_check_hashes,
            require_eval_manifests=(not dry_run_mock),
            out_dir=Path(splits_dir) if splits_dir is not None else None,
        )
    train_rows = split_res["train_rows"]
    if mode == "g2_train_sterile":
        split_res.pop("dev_unseen_rows", None)
        dev_unseen_rows = []
    else:
        dev_unseen_rows = split_res["dev_unseen_rows"]
    ctrl_seen_rows = split_res["ctrl_seen_rows"]
    assert_sterile_wf30_rows(train_rows, allowed_series=TRAIN_SERIES_G1_G2, context=f"{mode}:train")
    if h2_cfg["train_series_filter"]:
        train_rows = filter_rows_by_series(train_rows, h2_cfg["train_series_filter"])

    teacher_manifest = None
    t_root = Path(teacher_shards_dir) if teacher_shards_dir is not None else None
    if t_root is not None and (t_root / "teacher_shards_manifest.json").is_file():
        teacher_manifest = verify_teacher_shards_manifest(
            t_root / "teacher_shards_manifest.json",
            shards_root=t_root,
            allow_dry_run_mock=bool(dry_run_mock),
            expected_flownet_sha256=eff_flownet_sha,
            expected_raft_sha256=eff_raft_sha,
        )

    if (not dry_run_mock) and mode in ("g1_overfit", "g2_screen", "g2_train_sterile", "train_full"):
        if teacher_manifest is None:
            raise ValueError(
                "Teacher shards wajib tersedia pada mode non-mock (--teacher-shards-dir berisi "
                "teacher_shards_manifest.json v3 non-mock yang valid); fallback dilarang (fail-closed)."
            )
        # Verify loaded backbone flownet.pkl matches teacher manifest's flownet_sha256
        resolved_fn = _resolve_and_verify_backbone_ckpt(
            data_root=root,
            backbone_ckpt=ckpt_p,
            dry_run_mock=False,
            expected_flownet_sha256=eff_flownet_sha,
        )
        if resolved_fn is not None:
            disk_fn_sha = _sha256_file(resolved_fn)
            if str(teacher_manifest.get("flownet_sha256", "")) != disk_fn_sha:
                raise ValueError(
                    f"Teacher manifest flownet_sha256 ({teacher_manifest.get('flownet_sha256')}) != backbone on disk ({disk_fn_sha})."
                )
        # Preflight evaluator dependencies (RIFE, RAFT, LPIPS) BEFORE step 0 (skipped for g2_train_sterile)
        if mode != "g2_train_sterile":
            _preflight_eval_dependencies(data_root=root, device=eff_dev, dry_run_mock=False)

    patch_root = root / DEFAULT_PATCH_ROOT_REL

    if mode == "g1_overfit":
        g1_rows = select_g1_stratified_rows(train_rows, n_total=G1_N_TRIPLETS)
        eff_g1_eval_fn = (
            g1_eval_fn
            if g1_eval_fn is not None
            else build_g1_inside_crop_evaluator(
                g1_rows,
                data_root=root,
                patch_root=patch_root,
                eval_frames_dir=eval_frames_dir,
                crop_size=crop_size,
                device=eff_dev,
                dry_run_mock=dry_run_mock,
                seed=seed,
                use_ema=True,
            )
        )
        eff_raw_g1_eval_fn = (
            raw_g1_eval_fn
            if raw_g1_eval_fn is not None
            else (
                g1_eval_fn
                if g1_eval_fn is not None
                else build_g1_inside_crop_evaluator(
                    g1_rows,
                    data_root=root,
                    patch_root=patch_root,
                    eval_frames_dir=eval_frames_dir,
                    crop_size=crop_size,
                    device=eff_dev,
                    dry_run_mock=dry_run_mock,
                    seed=seed,
                    use_ema=False,
                )
            )
        )
        base_g1_steps = G1_EXTENDED_STEPS if bool(g1_force_extended) else min(int(g1_steps), G1_EXTENDED_STEPS)
        run1 = _run_training_loop(
            mode="g1_overfit_ext" if bool(g1_force_extended) else "g1_overfit",
            arm=arm,
            train_rows=g1_rows,
            data_root=root,
            patch_root=patch_root,
            out_dir=(od / "ext_3000") if bool(g1_force_extended) else od,
            teacher_manifest=teacher_manifest,
            teacher_shards_root=t_root,
            backbone_ckpt=ckpt_p,
            device=eff_dev,
            dry_run_mock=dry_run_mock,
            crop_size=crop_size,
            effective_batch=effective_batch,
            microbatch=microbatch,
            total_steps=base_g1_steps,
            augment=False,
            seed=seed,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            pin_memory=pin_memory,
            resume=resume,
            save_every_steps=save_every_steps,
            max_steps_override=eff_max_steps_override,
            expected_flownet_sha256=expected_flownet_sha256,
            teacher_exclude_clean=eff_arm_cfg["teacher_exclude_clean"],
            w_teacher_flow=eff_arm_cfg["w_teacher_flow"],
            teacher_grad_tau=eff_arm_cfg["teacher_grad_tau"],
            w_clean_anchor=eff_arm_cfg["w_clean_anchor"],
            w_clean_flow_anchor=eff_arm_cfg["w_clean_flow_anchor"],
            unfrozen_blocks=eff_unfrozen,
            lr_backbone=eff_lr_bb,
            fullframe_base_cache_dir=fullframe_base_cache_dir,
            verify_cache_bit_equal_dir=verify_cache_bit_equal_dir,
            block1_grad_ckpt=eff_b1_ckpt,
            context_mode=cm,
            context_margin=cmarg,
            eval_frames_dir=eval_frames_dir,
            train_fullframe_dir=train_fullframe_dir,
            enforce_exact_counts=(enforce_exact_counts and (not dry_run_mock)),
        )
        eval1 = eff_g1_eval_fn(Path(run1["ema_ckpt_path"]))
        raw_eval1 = eff_raw_g1_eval_fn(Path(run1["raw_ckpt_path"]))
        g1_pass = bool(
            math.isfinite(float(eval1.get("inside_crop_rec_all", float("nan"))))
            and float(eval1["inside_crop_rec_all"]) >= G1_REC_ALL_MIN
            and math.isfinite(float(eval1.get("inside_crop_dclean", float("nan"))))
            and float(eval1["inside_crop_dclean"]) <= G1_DCLEAN_MAX
        )
        should_ext = bool((not g1_pass) and should_extend_g1_from_step0(run1["loss_history"]))
        extended = bool(g1_force_extended)
        final_run = run1
        final_eval = eval1
        final_raw_eval = raw_eval1
        # Locked Rev 3 extension rule: restart AT MOST ONCE from step 0 with cap 3,000 steps (never 6,000!), resume-safe on Colab!
        if (not bool(g1_force_extended)) and bool(g1_allow_extend) and should_ext and (base_g1_steps < G1_EXTENDED_STEPS):
            extended = True
            ext_steps = min(G1_EXTENDED_STEPS, G1_EXTENDED_STEPS if base_g1_steps == G1_BASE_STEPS else base_g1_steps * 2)
            ext_dir = od / "ext_3000"
            ext_has_state = (ext_dir / "last_state.pt").is_file()
            ext_resume = bool(resume) if ext_has_state else False
            final_run = _run_training_loop(
                mode="g1_overfit_ext",
                arm=arm,
                train_rows=g1_rows,
                data_root=root,
                patch_root=patch_root,
                out_dir=ext_dir,
                teacher_manifest=teacher_manifest,
                teacher_shards_root=t_root,
                backbone_ckpt=ckpt_p,
                device=eff_dev,
                dry_run_mock=dry_run_mock,
                crop_size=crop_size,
                effective_batch=effective_batch,
                microbatch=microbatch,
                total_steps=ext_steps,
                augment=False,
                seed=seed,
                num_workers=num_workers,
                prefetch_factor=prefetch_factor,
                pin_memory=pin_memory,
                resume=ext_resume,  # Fresh start uses resume=False; Colab interruption resumes ext_3000 safely
                save_every_steps=save_every_steps,
                max_steps_override=eff_max_steps_override,
                expected_flownet_sha256=expected_flownet_sha256,
                teacher_exclude_clean=eff_arm_cfg["teacher_exclude_clean"],
                w_teacher_flow=eff_arm_cfg["w_teacher_flow"],
                teacher_grad_tau=eff_arm_cfg["teacher_grad_tau"],
                w_clean_anchor=eff_arm_cfg["w_clean_anchor"],
                w_clean_flow_anchor=eff_arm_cfg["w_clean_flow_anchor"],
                unfrozen_blocks=eff_unfrozen,
                lr_backbone=eff_lr_bb,
                fullframe_base_cache_dir=fullframe_base_cache_dir,
                verify_cache_bit_equal_dir=verify_cache_bit_equal_dir,
                block1_grad_ckpt=eff_b1_ckpt,
                context_mode=cm,
                context_margin=cmarg,
                eval_frames_dir=eval_frames_dir,
                train_fullframe_dir=train_fullframe_dir,
                enforce_exact_counts=(enforce_exact_counts and (not dry_run_mock)),
            )
            final_eval = eff_g1_eval_fn(Path(final_run["ema_ckpt_path"]))
            final_raw_eval = eff_raw_g1_eval_fn(Path(final_run["raw_ckpt_path"]))
            g1_pass = bool(
                math.isfinite(float(final_eval.get("inside_crop_rec_all", float("nan"))))
                and float(final_eval["inside_crop_rec_all"]) >= G1_REC_ALL_MIN
                and math.isfinite(float(final_eval.get("inside_crop_dclean", float("nan"))))
                and float(final_eval["inside_crop_dclean"]) <= G1_DCLEAN_MAX
            )

        out_g1 = {
            "mode": "g1_overfit",
            "arm": arm,
            "context_mode": cm,
            "context_margin": int(cmarg),
            "augment": bool(final_run["augment"]),
            "unfrozen_blocks": list(eff_unfrozen),
            "lr_backbone": float(eff_lr_bb),
            "block1_grad_ckpt": bool(eff_b1_ckpt),
            "optimizer_group_lrs": final_run["optimizer_group_lrs"],
            "passed": g1_pass,
            "extended_from_step0": extended,
            "extension_recommended": should_ext,
            "steps_executed": final_run["step"],
            "sec_per_step": final_run["sec_per_step"],
            "alpha": final_run["alpha"],
            "ema_alpha": final_run["ema_alpha"],
            "final_loss": final_run["final_loss"],
            "loss_config": final_run["loss_config"],
            "loss_component_summary": final_run["loss_component_summary"],
            "grad_diag_dists_vs_pixel": final_run["grad_diag_dists_vs_pixel"],
            "grad_norms_step0": final_run["grad_norms_step0"],
            "grad_norms_periodic": final_run["grad_norms_periodic"],
            "step0_anchor_residual": final_run["step0_anchor_residual"],
            "eval": final_eval,
            "raw_eval": final_raw_eval,
            "raw_ckpt_path": final_run["raw_ckpt_path"],
            "ema_ckpt_path": final_run["ema_ckpt_path"],
            "state_path": final_run["state_path"],
        }
        _atomic_write_json_safe(od / "g1_overfit_result.json", out_g1)
        return out_g1

    if mode == "g2_train_sterile":
        # #785 / Veren M2: for H2 G1 DS-only (train_series_filter non-empty), compute steps_per_ep from the 80% trained subset
        if h2_enabled and h2_cfg["train_series_filter"]:
            eff_tr_preview, _ = split_rows_clip_disjoint_holdout(train_rows, holdout_frac=0.20, seed=seed)
            eff_n_rows_for_steps = len(eff_tr_preview)
        else:
            eff_n_rows_for_steps = len(train_rows)
        steps_per_ep = max(1, eff_n_rows_for_steps // int(effective_batch))
        total_steps = int(g2_epochs) * steps_per_ep
        eff_augment = resolve_mode_augment_policy(mode, cm)
        tr_res = _run_training_loop(
            mode="g2_train_sterile",
            arm=arm,
            train_rows=train_rows,
            data_root=root,
            patch_root=patch_root,
            out_dir=od,
            teacher_manifest=teacher_manifest,
            teacher_shards_root=t_root,
            backbone_ckpt=ckpt_p,
            device=eff_dev,
            dry_run_mock=dry_run_mock,
            crop_size=crop_size,
            effective_batch=effective_batch,
            microbatch=microbatch,
            total_steps=total_steps,
            augment=eff_augment,
            seed=seed,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            pin_memory=pin_memory,
            resume=resume,
            save_every_steps=save_every_steps,
            max_steps_override=eff_max_steps_override,
            expected_flownet_sha256=expected_flownet_sha256,
            teacher_exclude_clean=eff_arm_cfg["teacher_exclude_clean"],
            w_teacher_flow=eff_arm_cfg["w_teacher_flow"],
            teacher_grad_tau=eff_arm_cfg["teacher_grad_tau"],
            w_clean_anchor=eff_arm_cfg["w_clean_anchor"],
            w_clean_flow_anchor=eff_arm_cfg["w_clean_flow_anchor"],
            unfrozen_blocks=eff_unfrozen,
            lr_backbone=eff_lr_bb,
            fullframe_base_cache_dir=fullframe_base_cache_dir,
            verify_cache_bit_equal_dir=verify_cache_bit_equal_dir,
            block1_grad_ckpt=eff_b1_ckpt,
            context_mode=cm,
            context_margin=cmarg,
            eval_frames_dir=eval_frames_dir,
            train_fullframe_dir=train_fullframe_dir,
            enforce_exact_counts=(enforce_exact_counts and (not dry_run_mock)),
            enable_gated_residual_flow=h2_enabled,
            gate_base_ch=int(h2_cfg["gate_base_ch"]),
            twin_grad_ckpt=bool(h2_cfg["twin_grad_ckpt"]),
            gate_warmup_steps=int(h2_cfg["gate_warmup_steps"]),
            mixed_crop_ratio=float(h2_cfg["mixed_crop_ratio"]),
            train_series_filter=str(h2_cfg["train_series_filter"]),
            clean_v2_sigma=float(h2_cfg["clean_v2_sigma"]),
            clean_v2_tau=float(h2_cfg["clean_v2_tau"]),
            w_gate=float(h2_cfg["w_gate"]),
            w_delta_clean_reg=float(h2_cfg["w_delta_clean_reg"]),
            deterministic_base_label=bool(h2_cfg["deterministic_base_label"]),
            gate_arch_version=str(h2_cfg["gate_arch_version"]),
            use_dark_ridge_lines=bool(h2_cfg["use_dark_ridge_lines"]),
            gate_loss_mode=str(h2_cfg["gate_loss_mode"]),
            w_gate_hinge=float(h2_cfg["w_gate_hinge"]),
            gate_hinge_tau=float(h2_cfg["gate_hinge_tau"]),
            lr_gate_p1=lr_gate_p1,
            wd_gate=wd_gate,
            freeze_gate_phase2=bool(h2_cfg["freeze_gate_phase2"]),
            teacher_use_twin_flow=bool(h2_cfg["teacher_use_twin_flow"]),
            gate_dropout=gate_dropout,
            w_delta_line_mult=float(h2_cfg["w_delta_line_mult"]),
            phase1_min_auc=float(h2_cfg["phase1_min_auc"]),
            phase1_min_g_dmg=float(h2_cfg["phase1_min_g_dmg"]),
            phase1_max_g_cln_line=float(h2_cfg["phase1_max_g_cln_line"]),
            phase2_max_clean_line_drift_px=float(h2_cfg["phase2_max_clean_line_drift_px"]),
            w_gate_dmg=w_gate_dmg,
            w_gate_clean=w_gate_clean,
            w_gate_clean_line=w_gate_clean_line,
            clean_label_version=str(h2_cfg["clean_label_version"]),
            clean_v3_tau_dmg=float(h2_cfg["clean_v3_tau_dmg"]),
            clean_v3_tau_clean=float(h2_cfg["clean_v3_tau_clean"]),
            clean_v3_l1_clean_max=float(h2_cfg["clean_v3_l1_clean_max"]),
            clean_v3_l1_dmg_min=float(h2_cfg["clean_v3_l1_dmg_min"]),
            h2_holdout_slice=str(h2_cfg["h2_holdout_slice"]),
            phase1_lpips_gate_json=phase1_lpips_gate_json,
            enable_gated_twin_mask=bool(h2_cfg["enable_gated_twin_mask"]),
            w_mask_clean_reg=float(h2_cfg["w_mask_clean_reg"]),
            w_mask_tv=float(h2_cfg["w_mask_tv"]),
            phase2_max_clean_nl_drift_px=h2_cfg["phase2_max_clean_nl_drift_px"],
            phase2_max_delta_l1_clean=h2_cfg["phase2_max_delta_l1_clean"],
            init_from_phase1_state=init_from_phase1_state,
        )
        out_sterile = {
            "mode": "g2_train_sterile",
            "arm": arm,
            "context_mode": cm,
            "context_margin": int(cmarg),
            "augment": bool(tr_res["augment"]),
            "unfrozen_blocks": list(eff_unfrozen),
            "lr_backbone": float(eff_lr_bb),
            "block1_grad_ckpt": bool(eff_b1_ckpt),
            "optimizer_group_lrs": tr_res["optimizer_group_lrs"],
            "effective_num_workers": int(tr_res["effective_num_workers"]),
            "passed": (not bool(tr_res.get("auto_stopped", False))),
            "dev_unseen_evaluated": False,
            "dev_unseen_frames_decoded": 0,
            "step": tr_res["step"],
            "epoch": tr_res["epoch"],
            "total_steps": int(total_steps),
            "max_steps_override": eff_max_steps_override,
            "sec_per_step": tr_res["sec_per_step"],
            "alpha": tr_res["alpha"],
            "ema_alpha": tr_res["ema_alpha"],
            "final_loss": tr_res["final_loss"],
            "loss_config": tr_res["loss_config"],
            "loss_component_summary": tr_res["loss_component_summary"],
            "grad_diag_dists_vs_pixel": tr_res["grad_diag_dists_vs_pixel"],
            "grad_norms_step0": tr_res["grad_norms_step0"],
            "grad_norms_periodic": tr_res["grad_norms_periodic"],
            "step0_anchor_residual": tr_res["step0_anchor_residual"],
            "raw_ckpt_path": tr_res["raw_ckpt_path"],
            "ema_ckpt_path": tr_res["ema_ckpt_path"],
            "state_path": tr_res["state_path"],
            "split_audit": split_res["audit"],
            **(
                {
                    "enable_gated_residual_flow": True,
                    "wf_version": tr_res.get("wf_version", "wf33"),
                    "train_series_filter": str(h2_cfg["train_series_filter"]),
                    "holdout_mode": tr_res.get("holdout_mode"),
                    "holdout_in_sample": bool(tr_res.get("holdout_in_sample", not h2_cfg["train_series_filter"])),
                    "n_eff_train_rows": tr_res.get("n_eff_train_rows"),
                    "n_holdout_rows": tr_res.get("n_holdout_rows"),
                    "effective_epochs_on_train_subset": tr_res.get("effective_epochs_on_train_subset"),
                    "allow_tf32": tr_res.get("allow_tf32"),
                    "cudnn_deterministic": tr_res.get("cudnn_deterministic"),
                    "auto_stopped": bool(tr_res.get("auto_stopped", False)),
                    "auto_stop_reason": tr_res.get("auto_stop_reason"),
                    "holdout_eval_history": tr_res.get("holdout_eval_history", []),
                    "h2_metrics_jsonl": tr_res.get("h2_metrics_jsonl"),
                }
                if h2_enabled
                else {}
            ),
        }
        _atomic_write_json_safe(od / "g2_train_sterile_result.json", out_sterile)
        return out_sterile

    eff_g2_eval_fn = (
        g2_eval_fn
        if g2_eval_fn is not None
        else build_g2_fullframe_evaluator(
            dev_unseen_rows,
            ctrl_seen_rows,
            data_root=root,
            eval_frames_dir=eval_frames_dir,
            device=eff_dev,
            dry_run_mock=dry_run_mock,
            seed=seed,
            n_bootstrap=(200 if dry_run_mock else 2000),
            use_ema=True,
        )
    )
    eff_raw_g2_eval_fn = (
        raw_g2_eval_fn
        if raw_g2_eval_fn is not None
        else (
            g2_eval_fn
            if g2_eval_fn is not None
            else build_g2_fullframe_evaluator(
                dev_unseen_rows,
                ctrl_seen_rows,
                data_root=root,
                eval_frames_dir=eval_frames_dir,
                device=eff_dev,
                dry_run_mock=dry_run_mock,
                seed=seed,
                n_bootstrap=(200 if dry_run_mock else 2000),
                use_ema=False,
            )
        )
    )

    if mode in ("g2_screen", "train_full"):
        epochs = int(g2_epochs) if mode == "g2_screen" else int(full_epochs)
        steps_per_ep = max(1, len(train_rows) // int(effective_batch))
        total_steps = epochs * steps_per_ep
        eff_augment = resolve_mode_augment_policy(mode, cm)
        tr_res = _run_training_loop(
            mode=mode,
            arm=arm,
            train_rows=train_rows,
            data_root=root,
            patch_root=patch_root,
            out_dir=od,
            teacher_manifest=teacher_manifest,
            teacher_shards_root=t_root,
            backbone_ckpt=ckpt_p,
            device=eff_dev,
            dry_run_mock=dry_run_mock,
            crop_size=crop_size,
            effective_batch=effective_batch,
            microbatch=microbatch,
            total_steps=total_steps,
            augment=eff_augment,
            seed=seed,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            pin_memory=pin_memory,
            resume=resume,
            save_every_steps=save_every_steps,
            max_steps_override=eff_max_steps_override,
            expected_flownet_sha256=expected_flownet_sha256,
            teacher_exclude_clean=eff_arm_cfg["teacher_exclude_clean"],
            w_teacher_flow=eff_arm_cfg["w_teacher_flow"],
            teacher_grad_tau=eff_arm_cfg["teacher_grad_tau"],
            w_clean_anchor=eff_arm_cfg["w_clean_anchor"],
            w_clean_flow_anchor=eff_arm_cfg["w_clean_flow_anchor"],
            unfrozen_blocks=eff_unfrozen,
            lr_backbone=eff_lr_bb,
            fullframe_base_cache_dir=fullframe_base_cache_dir,
            verify_cache_bit_equal_dir=verify_cache_bit_equal_dir,
            block1_grad_ckpt=eff_b1_ckpt,
            context_mode=cm,
            context_margin=cmarg,
            eval_frames_dir=eval_frames_dir,
            train_fullframe_dir=train_fullframe_dir,
            enforce_exact_counts=(enforce_exact_counts and (not dry_run_mock)),
        )
        dev_eval = eff_g2_eval_fn(Path(tr_res["ema_ckpt_path"]))
        try:
            raw_dev_eval = eff_raw_g2_eval_fn(Path(tr_res["raw_ckpt_path"]))
        except G2NumericEvaluationError as exc:
            raw_dev_eval = {
                "status": "invalid",
                "invalid": True,
                "numeric_error": {
                    "subset": exc.subset,
                    "clip_id": exc.clip_id,
                    "metric": exc.metric,
                    "ckpt_kind": exc.ckpt_kind,
                    "ckpt_path": exc.ckpt_path,
                    "message": str(exc),
                },
                "use_ema": False,
            }
        gate = evaluate_g2_gate(dev_eval)
        out_res = {
            "mode": mode,
            "arm": arm,
            "context_mode": cm,
            "context_margin": int(cmarg),
            "augment": bool(tr_res["augment"]),
            "unfrozen_blocks": list(eff_unfrozen),
            "lr_backbone": float(eff_lr_bb),
            "block1_grad_ckpt": bool(eff_b1_ckpt),
            "optimizer_group_lrs": tr_res["optimizer_group_lrs"],
            "effective_num_workers": int(tr_res["effective_num_workers"]),
            "passed": bool(gate["passed"]),
            "gate": gate,
            "step": tr_res["step"],
            "epoch": tr_res["epoch"],
            "sec_per_step": tr_res["sec_per_step"],
            "alpha": tr_res["alpha"],
            "ema_alpha": tr_res["ema_alpha"],
            "final_loss": tr_res["final_loss"],
            "loss_config": tr_res["loss_config"],
            "loss_component_summary": tr_res["loss_component_summary"],
            "grad_diag_dists_vs_pixel": tr_res["grad_diag_dists_vs_pixel"],
            "grad_norms_step0": tr_res["grad_norms_step0"],
            "grad_norms_periodic": tr_res["grad_norms_periodic"],
            "step0_anchor_residual": tr_res["step0_anchor_residual"],
            "dev_unseen_eval": dev_eval,
            "raw_dev_unseen_eval": raw_dev_eval,
            "raw_ckpt_path": tr_res["raw_ckpt_path"],
            "ema_ckpt_path": tr_res["ema_ckpt_path"],
            "state_path": tr_res["state_path"],
            "split_audit": split_res["audit"],
        }
        _atomic_write_json_safe(od / f"{mode}_result.json", out_res)
        return out_res

    # mode == "eval_dev"
    target_eval_ckpt = eval_ckpt_p if eval_ckpt_p is not None else ckpt_p
    if target_eval_ckpt is None:
        raise ValueError("--eval-ckpt wajib diberikan pada --mode eval_dev.")
    dev_eval = eff_g2_eval_fn(target_eval_ckpt)
    gate = evaluate_g2_gate(dev_eval)
    out_ev: Dict[str, Any] = {
        "mode": "eval_dev",
        "arm": arm,
        "passed": bool(gate["passed"]),
        "gate": gate,
        "eval": dev_eval,
    }
    if pregate_verified is not None:
        out_ev["pregate_proof"] = pregate_verified
    _atomic_write_json_safe(od / "eval_dev_result.json", out_ev)
    return out_ev


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="WF #30/#31/#32 — IFNetAnimeV3 Portable Trainer (Local 8 GB & Colab)")
    p.add_argument("--mode", type=str, choices=VALID_MODES, default="g0_probe")
    p.add_argument("--arm", type=str, choices=VALID_ARMS_CLI, default="C")
    p.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--splits-dir", type=str, default=None)
    p.add_argument("--use-prebuilt-splits", action="store_true")
    p.add_argument("--teacher-shards-dir", type=str, default=None)
    p.add_argument("--eval-frames-dir", type=str, default=None)
    p.add_argument("--train-fullframe-dir", type=str, default=None)
    p.add_argument("--fullframe-base-cache-dir", type=str, default=None)
    p.add_argument("--verify-cache-bit-equal-dir", type=str, default=None)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--backbone-ckpt", type=str, default=None)
    p.add_argument("--eval-ckpt", type=str, default=None)
    p.add_argument("--pregate-proof-json", type=str, default=None)
    p.add_argument("--expected-flownet-sha256", type=str, default=None)
    p.add_argument("--expected-raft-sha256", type=str, default=None)
    p.add_argument("--device", type=str, choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--dry-run-mock", action="store_true")
    p.add_argument("--crop-size", type=int, default=576)
    p.add_argument("--effective-batch", type=int, default=LOCKED_EFFECTIVE_BATCH)
    p.add_argument("--microbatch", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--prefetch-factor", type=int, default=2)
    p.add_argument("--no-pin-memory", dest="pin_memory", action="store_false", default=True)
    p.add_argument("--resume", dest="resume", action="store_true", default=True)
    p.add_argument("--no-resume", dest="resume", action="store_false")
    p.add_argument("--g1-steps", type=int, default=G1_BASE_STEPS)
    p.add_argument("--g1-allow-extend", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--g1-force-extended", action="store_true")
    p.add_argument("--g2-epochs", type=int, default=G2_EPOCHS)
    p.add_argument("--full-epochs", type=int, default=10)
    p.add_argument("--save-every-steps", type=int, default=250)
    p.add_argument("--max-steps-override", type=int, default=None)
    # Rev 7 CLI loss override flags (defaults identical to Rev 6)
    p.add_argument("--teacher-exclude-clean", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--w-teacher-flow", type=float, default=None)
    p.add_argument("--teacher-grad-tau", type=float, default=0.0)
    p.add_argument("--w-clean-anchor", type=float, default=DEFAULT_W_CLEAN_ANCHOR)
    # WF #32 clean flow-anchor, block1 unfreezing, LR backbone & grad checkpointing flags (all default-OFF)
    p.add_argument("--w-clean-flow-anchor", type=float, default=DEFAULT_W_CLEAN_FLOW_ANCHOR)
    p.add_argument("--unfrozen-blocks", type=str, default=",".join(DEFAULT_UNFROZEN_BLOCKS))
    p.add_argument("--lr-backbone", type=float, default=LOCKED_LR_BACKBONE)
    p.add_argument("--block1-grad-ckpt", action=argparse.BooleanOptionalAction, default=False)
    # Rev 8 / WF #31 R2 M4 fullframe context flags (default 'patch' -> margin 128; 'fullframe' -> explicit margin 192)
    p.add_argument("--context-mode", type=str, choices=VALID_CONTEXT_MODES, default=DEFAULT_CONTEXT_MODE)
    p.add_argument("--context-margin", type=int, default=None)
    # WF #33 H2 gated residual flow flags (all opt-in; default-OFF preserves WF #30-32 bit-identically)
    p.add_argument("--enable-gated-residual-flow", action="store_true", default=False)
    p.add_argument("--gate-base-ch", type=int, default=WF33_DEFAULT_GATE_BASE_CH)
    p.add_argument("--twin-grad-ckpt", action="store_true", default=False)
    p.add_argument("--gate-warmup-steps", type=int, default=WF33_DEFAULT_GATE_WARMUP_STEPS)
    p.add_argument("--mixed-crop-ratio", type=float, default=WF33_DEFAULT_MIXED_CROP_RATIO)
    p.add_argument("--train-series-filter", type=str, default="")
    p.add_argument("--clean-v2-sigma", type=float, default=WF33_DEFAULT_CLEAN_V2_SIGMA)
    p.add_argument("--clean-v2-tau", type=float, default=WF33_DEFAULT_CLEAN_V2_TAU)
    p.add_argument("--w-gate", type=float, default=WF33_DEFAULT_W_GATE)
    p.add_argument("--w-delta-clean-reg", type=float, default=WF33_DEFAULT_W_DELTA_CLEAN_REG)
    p.add_argument("--deterministic-base-label", action="store_true", default=False)
    # WF #34 H2 v2 flags (all opt-in; default v1/OFF preserves WF #30-33 bit-identically)
    p.add_argument("--gate-arch-version", type=str, choices=WF34_VALID_GATE_ARCH_VERSIONS, default=WF34_DEFAULT_GATE_ARCH_VERSION)
    p.add_argument("--use-dark-ridge-lines", action="store_true", default=False)
    p.add_argument("--gate-loss-mode", type=str, choices=WF34_VALID_GATE_LOSS_MODES, default=WF34_DEFAULT_GATE_LOSS_MODE)
    p.add_argument("--w-gate-hinge", type=float, default=WF34_DEFAULT_W_GATE_HINGE)
    p.add_argument("--gate-hinge-tau", type=float, default=WF34_DEFAULT_GATE_HINGE_TAU)
    p.add_argument("--lr-gate-p1", type=float, default=None)
    p.add_argument("--wd-gate", type=float, default=None)
    p.add_argument("--freeze-gate-phase2", action="store_true", default=False)
    p.add_argument("--teacher-use-twin-flow", action="store_true", default=False)
    p.add_argument("--gate-dropout", type=float, default=None)
    p.add_argument("--w-delta-line-mult", type=float, default=WF34_DEFAULT_W_DELTA_LINE_MULT)
    p.add_argument("--phase1-min-auc", type=float, default=WF34_DEFAULT_PHASE1_MIN_AUC)
    p.add_argument("--phase1-min-g-dmg", type=float, default=WF34_DEFAULT_PHASE1_MIN_G_DMG)
    p.add_argument("--phase1-max-g-cln-line", type=float, default=WF34_DEFAULT_PHASE1_MAX_G_CLN_LINE)
    p.add_argument("--phase2-max-clean-line-drift-px", type=float, default=WF34_DEFAULT_PHASE2_MAX_CLEAN_LINE_DRIFT_PX)
    p.add_argument("--w-gate-dmg", type=float, default=None)
    p.add_argument("--w-gate-clean", type=float, default=None)
    p.add_argument("--w-gate-clean-line", type=float, default=None)
    # WF #35 H2 v3 3-class label, fresh holdout slice, & Phase-1 LPIPS gate flags (all opt-in; default v2/default/None preserves WF #30-34 bit-identically)
    p.add_argument("--clean-label-version", type=str, choices=WF35_VALID_CLEAN_LABEL_VERSIONS, default=WF35_DEFAULT_CLEAN_LABEL_VERSION)
    p.add_argument("--clean-v3-tau-dmg", type=float, default=WF35_DEFAULT_CLEAN_V3_TAU_DMG)
    p.add_argument("--clean-v3-tau-clean", type=float, default=WF35_DEFAULT_CLEAN_V3_TAU_CLEAN)
    p.add_argument("--clean-v3-l1-clean-max", type=float, default=WF35_DEFAULT_CLEAN_V3_L1_CLEAN_MAX)
    p.add_argument("--clean-v3-l1-dmg-min", type=float, default=WF35_DEFAULT_CLEAN_V3_L1_DMG_MIN)
    p.add_argument("--h2-holdout-slice", type=str, choices=WF35_VALID_H2_HOLDOUT_SLICES, default=WF35_DEFAULT_H2_HOLDOUT_SLICE)
    p.add_argument("--phase1-lpips-gate-json", type=str, default=None)
    # WF #36 gated twin mask, mask clean reg, Phase-2 holdout caps, & immutable Phase-1 init (all opt-in; default preserves WF #30-35 bit-identically)
    p.add_argument("--enable-gated-twin-mask", action="store_true", default=False)
    p.add_argument("--w-mask-clean-reg", type=float, default=WF36_DEFAULT_W_MASK_CLEAN_REG)
    p.add_argument("--w-mask-tv", type=float, default=WF36_DEFAULT_W_MASK_TV)
    p.add_argument("--phase2-max-clean-nl-drift-px", type=float, default=None)
    p.add_argument("--phase2-max-delta-l1-clean", type=float, default=None)
    p.add_argument("--init-from-phase1-state", type=str, default=None)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    # Fail-fast WF #32/#33 guards BEFORE loading splits or constructing any dev_unseen evaluator (#769, #771, #777)
    validate_sterile_out_dir(args.out_dir, mode=str(args.mode))
    eff_max_steps_cli = validate_max_steps_override(args.max_steps_override)
    eff_wf32_nondefault_cli = _is_wf32_nondefault_config(
        w_clean_flow_anchor=float(args.w_clean_flow_anchor),
        unfrozen_blocks=str(args.unfrozen_blocks),
        lr_backbone=float(args.lr_backbone),
        block1_grad_ckpt=bool(args.block1_grad_ckpt),
        enable_gated_residual_flow=bool(args.enable_gated_residual_flow),
    )
    _guard_wf32_sterile_g2_cli(
        mode=str(args.mode),
        wf32_nondefault=eff_wf32_nondefault_cli,
        max_steps_override=eff_max_steps_cli,
        dry_run_mock=bool(args.dry_run_mock),
        from_cli=True,
    )
    if str(args.mode) == "g2_train_sterile" and (not bool(args.dry_run_mock)) and (not bool(args.use_prebuilt_splits)):
        raise ValueError(
            "--mode g2_train_sterile non-mock WAJIB menggunakan --use-prebuilt-splits agar tidak membaca "
            "manifest/frame dev_unseen pada jalur build_and_audit_wf30_splits (fail-closed #777)."
        )
    if str(args.mode) == "eval_dev":
        target_ev_cli = args.eval_ckpt if args.eval_ckpt is not None else args.backbone_ckpt
        if target_ev_cli is None:
            raise ValueError("--eval-ckpt wajib diberikan pada --mode eval_dev.")
        if _is_wf32_checkpoint(target_ev_cli) or (args.pregate_proof_json is not None):
            verify_wf32_pregate_proof(args.pregate_proof_json, target_ev_cli)

    # Wire real G1 inside-crop and G2 full-frame 1080p evaluators explicitly in CLI (B3; separate EMA & raw)
    g1_eval_fn: Optional[Callable[[Path], Dict[str, Any]]] = None
    raw_g1_eval_fn: Optional[Callable[[Path], Dict[str, Any]]] = None
    g2_eval_fn: Optional[Callable[[Path], Dict[str, Any]]] = None
    raw_g2_eval_fn: Optional[Callable[[Path], Dict[str, Any]]] = None
    if args.mode in ("g1_overfit", "g2_screen", "train_full", "eval_dev"):
        root_p = Path(args.data_root)
        if bool(args.use_prebuilt_splits):
            s_dir = Path(args.splits_dir) if args.splits_dir is not None else (root_p / "splits")
            split_preview = load_and_verify_prebuilt_wf30_splits(
                s_dir,
                enforce_exact_counts=(not bool(args.dry_run_mock)),
                require_frame_hashes_checked=(not bool(args.dry_run_mock)),
            )
        else:
            split_preview = build_and_audit_wf30_splits(
                data_root=root_p,
                enforce_exact_counts=(not bool(args.dry_run_mock)),
                check_frame_hashes=(not bool(args.dry_run_mock)),
                require_eval_manifests=(not bool(args.dry_run_mock)),
                out_dir=None,
            )
        eff_dev = "cpu" if bool(args.dry_run_mock) else str(args.device)
        g1_rows = select_g1_stratified_rows(split_preview["train_rows"], n_total=G1_N_TRIPLETS)
        g1_eval_fn = build_g1_inside_crop_evaluator(
            g1_rows,
            data_root=root_p,
            patch_root=root_p / DEFAULT_PATCH_ROOT_REL,
            eval_frames_dir=args.eval_frames_dir,
            crop_size=int(args.crop_size),
            device=eff_dev,
            dry_run_mock=bool(args.dry_run_mock),
            seed=int(args.seed),
            use_ema=True,
        )
        raw_g1_eval_fn = build_g1_inside_crop_evaluator(
            g1_rows,
            data_root=root_p,
            patch_root=root_p / DEFAULT_PATCH_ROOT_REL,
            eval_frames_dir=args.eval_frames_dir,
            crop_size=int(args.crop_size),
            device=eff_dev,
            dry_run_mock=bool(args.dry_run_mock),
            seed=int(args.seed),
            use_ema=False,
        )
        g2_eval_fn = build_g2_fullframe_evaluator(
            split_preview["dev_unseen_rows"],
            split_preview["ctrl_seen_rows"],
            data_root=root_p,
            eval_frames_dir=args.eval_frames_dir,
            device=eff_dev,
            dry_run_mock=bool(args.dry_run_mock),
            seed=int(args.seed),
            n_bootstrap=(200 if bool(args.dry_run_mock) else 2000),
            use_ema=True,
        )
        raw_g2_eval_fn = build_g2_fullframe_evaluator(
            split_preview["dev_unseen_rows"],
            split_preview["ctrl_seen_rows"],
            data_root=root_p,
            eval_frames_dir=args.eval_frames_dir,
            device=eff_dev,
            dry_run_mock=bool(args.dry_run_mock),
            seed=int(args.seed),
            n_bootstrap=(200 if bool(args.dry_run_mock) else 2000),
            use_ema=False,
        )

    res = run_anime_v3_pipeline(
        mode=args.mode,
        arm=args.arm,
        data_root=args.data_root,
        splits_dir=args.splits_dir,
        use_prebuilt_splits=bool(args.use_prebuilt_splits),
        teacher_shards_dir=args.teacher_shards_dir,
        eval_frames_dir=args.eval_frames_dir,
        train_fullframe_dir=args.train_fullframe_dir,
        fullframe_base_cache_dir=args.fullframe_base_cache_dir,
        verify_cache_bit_equal_dir=args.verify_cache_bit_equal_dir,
        out_dir=args.out_dir,
        backbone_ckpt=args.backbone_ckpt,
        eval_ckpt=args.eval_ckpt,
        pregate_proof_json=args.pregate_proof_json,
        expected_flownet_sha256=args.expected_flownet_sha256,
        expected_raft_sha256=args.expected_raft_sha256,
        device=args.device,
        dry_run_mock=bool(args.dry_run_mock),
        crop_size=int(args.crop_size),
        effective_batch=int(args.effective_batch),
        microbatch=int(args.microbatch),
        seed=int(args.seed),
        num_workers=int(args.num_workers),
        prefetch_factor=int(args.prefetch_factor),
        pin_memory=bool(args.pin_memory),
        resume=bool(args.resume),
        g1_steps=int(args.g1_steps),
        g1_allow_extend=bool(args.g1_allow_extend),
        g1_force_extended=bool(args.g1_force_extended),
        g2_epochs=int(args.g2_epochs),
        full_epochs=int(args.full_epochs),
        save_every_steps=int(args.save_every_steps),
        max_steps_override=args.max_steps_override,
        g1_eval_fn=g1_eval_fn,
        raw_g1_eval_fn=raw_g1_eval_fn,
        g2_eval_fn=g2_eval_fn,
        raw_g2_eval_fn=raw_g2_eval_fn,
        teacher_exclude_clean=bool(args.teacher_exclude_clean),
        w_teacher_flow=args.w_teacher_flow,
        teacher_grad_tau=float(args.teacher_grad_tau),
        w_clean_anchor=float(args.w_clean_anchor),
        w_clean_flow_anchor=float(args.w_clean_flow_anchor),
        unfrozen_blocks=str(args.unfrozen_blocks),
        lr_backbone=float(args.lr_backbone),
        block1_grad_ckpt=bool(args.block1_grad_ckpt),
        context_mode=str(args.context_mode),
        context_margin=args.context_margin,
        enable_gated_residual_flow=bool(args.enable_gated_residual_flow),
        gate_base_ch=int(args.gate_base_ch),
        twin_grad_ckpt=bool(args.twin_grad_ckpt),
        gate_warmup_steps=int(args.gate_warmup_steps),
        mixed_crop_ratio=float(args.mixed_crop_ratio),
        train_series_filter=str(args.train_series_filter),
        clean_v2_sigma=float(args.clean_v2_sigma),
        clean_v2_tau=float(args.clean_v2_tau),
        w_gate=float(args.w_gate),
        w_delta_clean_reg=float(args.w_delta_clean_reg),
        deterministic_base_label=bool(args.deterministic_base_label),
        gate_arch_version=str(args.gate_arch_version),
        use_dark_ridge_lines=bool(args.use_dark_ridge_lines),
        gate_loss_mode=str(args.gate_loss_mode),
        w_gate_hinge=float(args.w_gate_hinge),
        gate_hinge_tau=float(args.gate_hinge_tau),
        lr_gate_p1=args.lr_gate_p1,
        wd_gate=args.wd_gate,
        freeze_gate_phase2=bool(args.freeze_gate_phase2),
        teacher_use_twin_flow=bool(args.teacher_use_twin_flow),
        gate_dropout=args.gate_dropout,
        w_delta_line_mult=float(args.w_delta_line_mult),
        phase1_min_auc=float(args.phase1_min_auc),
        phase1_min_g_dmg=float(args.phase1_min_g_dmg),
        phase1_max_g_cln_line=float(args.phase1_max_g_cln_line),
        phase2_max_clean_line_drift_px=float(args.phase2_max_clean_line_drift_px),
        w_gate_dmg=args.w_gate_dmg,
        w_gate_clean=args.w_gate_clean,
        w_gate_clean_line=args.w_gate_clean_line,
        clean_label_version=str(args.clean_label_version),
        clean_v3_tau_dmg=float(args.clean_v3_tau_dmg),
        clean_v3_tau_clean=float(args.clean_v3_tau_clean),
        clean_v3_l1_clean_max=float(args.clean_v3_l1_clean_max),
        clean_v3_l1_dmg_min=float(args.clean_v3_l1_dmg_min),
        h2_holdout_slice=str(args.h2_holdout_slice),
        phase1_lpips_gate_json=args.phase1_lpips_gate_json,
        enable_gated_twin_mask=bool(args.enable_gated_twin_mask),
        w_mask_clean_reg=float(args.w_mask_clean_reg),
        w_mask_tv=float(args.w_mask_tv),
        phase2_max_clean_nl_drift_px=args.phase2_max_clean_nl_drift_px,
        phase2_max_delta_l1_clean=args.phase2_max_delta_l1_clean,
        init_from_phase1_state=args.init_from_phase1_state,
    )
    print(json.dumps({"mode": args.mode, "arm": args.arm, "passed": res.get("passed")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
