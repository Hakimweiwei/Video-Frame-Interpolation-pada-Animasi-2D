"""WF #27 Rev 2 (Audit Fix R2) — Tahap B: MHSSSelector (0-GT) Orchestrator.

Implements Package 27C per ``scripts/stage_b_mhss/CONTRACT_WF27_R2.md`` and
``scripts/stage_b_mhss/AUDIT_FIX_SPEC_R2.md``:
- CLI modes: ``--stage bench|loso|full|eval-only``; ``--dry-run-mock`` forces CPU.
- Stage 0 (``bench``): stratified 16-triplet (32-crop) cache + FP16/FP32 parity +
  step-0 ``Δclean`` (32 crops, fail-closed on non-finite) + 100-step VRAM fallback
  ``(2,4,448)->(1,8,448)->(1,8,384)`` + 16-crop overfit (using ``eff_crop``/``eff_mb``
  and saving trained state) + GroupNorm full-vs-crop diag on trained overfit ckpt +
  1-clip full-frame eval VRAM & ``s10`` v3-vs-v4 parity probe + real disk I/O ETA.
- Stage 1 (``loso``): enforces ``BENCH_PASS`` gate (digest, code SHA, cal4 SHA,
  mock mode), 4-fold LOSO with strict VRAM lifecycle, ``crop_origin_yx``/``full_frame_hw``
  forwarding, non-finite ``ValueError`` -> ``HOLD``, warm-up 0-px -> ``HOLD``,
  32-clip OOF coverage check & ``oof_per_series``, and ``STOP_LOSO_GATE``.
- Stage 2–3 (``full`` / ``eval-only``): exclusive atomic ``hold24_opened.json``
  sentinel guarding single ``hold24`` access across ``full`` & ``eval-only`` (without
  blocking ``full`` after ``loso``), full pre-validation of ``C3``/``C5`` checkpoints
  & ``stage2_refit_meta.json`` BEFORE opening ``hold24``, strict CI validation
  (finite & ``lo <= hi``) in ``HOLD -> GO -> PIVOT -> STOP``, and 4-state
  ``dual_scale_claim_status``.
- Invariants: ``torch_on_import == False``, 0 AST ``assert`` in production,
  single-source ``DAMAGED_LPIPS_THRESH``, ``RECOVERED_REL_DROP``, ``CLEAN_LPIPS_MAX``.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib
import inspect
import json
import math
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


def _ensure_repo_paths() -> Tuple[Path, Path]:
    scripts_dir = Path(__file__).resolve().parent
    repo_root = scripts_dir.parent
    for p in (str(repo_root), str(scripts_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)
    return repo_root, scripts_dir


_ensure_repo_paths()

# Single source of truth for evaluation thresholds (pure NumPy modules -> torch_on_import == False)
from scripts.precheck_v3.metrics_g1_v3 import DAMAGED_LPIPS_THRESH, RECOVERED_REL_DROP  # noqa: E402
from scripts.precheck_v4.oracle_and_stats import CLEAN_LPIPS_MAX  # noqa: E402


# --------------------------------------------------------------------------- Konstanta Terkunci

PLAN_DIGEST_LOCKED: str = "afa6d523b0bfabdf969a88cba2745f96d398f1a850b4a873e2b9720db67645f2"

SELECTOR_ARCH_VERSION: str = "mhss_v4_nonorm_rs01"
SELECTOR_NORM_TYPE: str = "none_res_scale_0p1"
RES_BLOCK_SCALE: float = 0.1
AUX_GATE_BCE_W_POS: float = 0.05
AUX_GATE_BCE_W_NEG: float = 0.05
OVERFIT_16_LR: float = 3e-4
OVERFIT_16_WARMUP_STEPS: int = 60
GATE_SELECTIVE_MIN_G_SEL: float = 0.10
GATE_SELECTIVE_MIN_RATIO: float = 3.0
INTERIOR_INVARIANCE_MARGIN_PX: int = 96
INTERIOR_MIN_PIXELS: int = 4096
STRICT_INTERIOR_MEAN_G_TOL: float = 1e-3
STRICT_INTERIOR_MAX_G_TOL: float = 1e-2
LIVE_INTERIOR_MEAN_G_TOL: float = 5e-3
LIVE_INTERIOR_MAX_G_TOL: float = 2e-2

DEFAULT_DATA_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_DIR: Path = Path(r"./cache/wf27_stageb")
DEFAULT_OUT_DIR_REL: Path = Path("07_EVAL_RESULTS/wf27_stage_b_mhss")
DEFAULT_DEV56_MANIFEST_REL: Path = Path("07_EVAL_RESULTS/wf26_precheck_multiscale_v4/dev56_locked_manifest.csv")
DEFAULT_CROP_SIZE: int = 448
FALLBACK_CROP_SIZE: int = 384
DEFAULT_MICROBATCH: int = 2
DEFAULT_GRAD_ACCUM: int = 4
DEFAULT_SEED: int = 42
DEFAULT_BOOTSTRAP_B: int = 2000
DEFAULT_LR: float = 3e-4
MAX_CUDA_VRAM_MIB: float = 7600.0
HDD_COLD_READ_MIBS: float = 95.0
ALLOWED_BENCH_CONFIGS: Tuple[Tuple[int, int, int], ...] = (
    (2, 4, 448),
    (1, 8, 448),
    (1, 8, 384),
)

DEFAULT_LAMBDA_CLEAN_GRID: Tuple[float, ...] = (1.0, 3.0)
DEFAULT_TAU_GRID: Tuple[float, ...] = (0.0, 0.02, 0.05, 0.10)
WARMUP_EPOCHS: int = 1
MAIN_EPOCHS: int = 5
BIAS_G_PRIMARY: float = -3.0
BIAS_G_FALLBACK: float = -4.0
STEP0_CLEAN_FALLBACK_THRESH: float = 0.0005

STOP_GATE_LOSO_REC_MIN: float = 0.03
FOLD0_CATASTROPHIC_DCLEAN_THRESH: float = 0.005
STAGE_B_GO_REC_MIN: float = 0.10
STAGE_B_PIVOT_REC_MIN: float = 0.03
ORACLE_C3_C4B_CEILING_HOLD24: float = 0.1741

DEV_CAL_SERIES: Tuple[str, ...] = (
    "AKUDAMA_DRIVE",
    "DEMON_SLAYER",
    "JUJUTSU_KAISEN",
    "KATSUGEKI_TOUKEN_RANBU",
)

FORBIDDEN_STAGE_B_PREFIXES: Tuple[str, ...] = ("05_", "06_", "wf25_", "wf26_")
FORBIDDEN_STAGE_B_EXACT = frozenset({"model", "scripts", "tests", "val", "test", "val_v3", "test_v3", "pretrained"})

CSV_FIELDNAMES: Tuple[str, ...] = (
    "split",
    "variant",
    "series",
    "clip_id",
    "triplet_id",
    "motion_bucket",
    "recovery_all_damaged",
    "n_recovered_damaged",
    "n_damaged",
    "net_flow_miss_recovery",
    "n_improved_fm",
    "n_worsened_fm",
    "n_flow_miss",
    "delta_lpips_clean",
    "n_clean",
    "delta_lpips_all",
    "temporal_edge_err_vs_gt",
    "line_f1_1px",
    "line_f1_2px",
    "line_thickness_err_px",
    "halo_ring_8_32px_lpips",
    "halo_available",
    "g_mean",
    "g_p50",
    "g_p90",
    "g_frac_gt_0",
    "raw_nonfinite",
)


# --------------------------------------------------------------------------- Utilitas Dasar & I/O Atomik


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if not isinstance(val, (int, float, np.floating, np.integer)):
        return False
    return math.isfinite(float(val))


def _is_valid_ci(ci_obj: Any) -> bool:
    """Blocker #616 & #625: strict CI validation — valid is strict bool True, finite mean/lo/hi, AND lo <= hi."""
    if not isinstance(ci_obj, Mapping):
        return False
    if ci_obj.get("valid") is not True:
        return False
    mean_v = ci_obj.get("mean")
    lo_v = ci_obj.get("ci95_lo")
    hi_v = ci_obj.get("ci95_hi")
    if not (_is_finite_number(mean_v) and _is_finite_number(lo_v) and _is_finite_number(hi_v)):
        return False
    return float(lo_v) <= float(hi_v)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _compute_rows_manifest_sha256(rows: Sequence[Mapping[str, Any]]) -> str:
    canon = sorted(
        (
            str(r.get("triplet_id", "")).strip(),
            str(r.get("clip_id", "")).strip(),
            str(r.get("Series_Group_ID", r.get("series", ""))).strip().upper(),
            str(r.get("idx_A", "")),
            str(r.get("idx_B", "")),
            str(r.get("idx_C", "")),
        )
        for r in rows
    )
    raw = json.dumps(canon, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    return obj


def _atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(path))
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    text = json.dumps(_sanitize_for_json(payload), indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    _atomic_write_text(path, text)


def _atomic_write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(fieldnames), extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                clean: Dict[str, Any] = {}
                for k in fieldnames:
                    v = row.get(k, "")
                    if isinstance(v, (float, np.floating)) and not math.isfinite(float(v)):
                        clean[k] = ""
                    else:
                        clean[k] = v
                writer.writerow(clean)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(path))
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _assert_safe_stage_b_dir_local(path: Path | str, *, data_root: Path = DEFAULT_DATA_ROOT) -> Path:
    if path is None or str(path).strip() == "":
        raise ValueError("Path direktori Stage B tidak boleh kosong.")
    raw = Path(path)
    if ".." in raw.parts:
        raise ValueError(f"Path tidak boleh mengandung traversal '..': {path}")
    resolved = raw.resolve()
    root_res = Path(data_root).resolve()
    if resolved == root_res:
        raise ValueError(f"Path tidak boleh root repositori: {resolved}")
    try:
        rel_parts = resolved.relative_to(root_res).parts
    except ValueError:
        rel_parts = resolved.parts
    for seg in rel_parts:
        low = seg.lower()
        if low in FORBIDDEN_STAGE_B_EXACT:
            raise ValueError(f"Path mengandung segmen terlarang '{seg}': {resolved}")
        for pref in FORBIDDEN_STAGE_B_PREFIXES:
            if low.startswith(pref):
                raise ValueError(f"Path mengandung segmen berawalan terlarang '{pref}': {resolved}")
    return resolved


def _code_files_sha256() -> Dict[str, str]:
    scripts_dir = Path(__file__).resolve().parent
    tracked: Dict[str, Path] = {
        "train_eval_stage_b_mhss.py": scripts_dir / "train_eval_stage_b_mhss.py",
        "cache_and_data.py": scripts_dir / "stage_b_mhss" / "cache_and_data.py",
        "selector_and_loss.py": scripts_dir / "stage_b_mhss" / "selector_and_loss.py",
        "multiscale_arms.py": scripts_dir / "precheck_v4" / "multiscale_arms.py",
        "oracle_and_stats.py": scripts_dir / "precheck_v4" / "oracle_and_stats.py",
        "metrics_g1_v3.py": scripts_dir / "precheck_v3" / "metrics_g1_v3.py",
    }
    return {k: (_sha256_file(p) if p.is_file() else "missing") for k, p in tracked.items()}


def _cleanup_cuda(device: str) -> None:
    gc.collect()
    if str(device).lower().startswith("cuda") and "torch" in sys.modules:
        tmod = sys.modules["torch"]
        if hasattr(tmod, "cuda") and tmod.cuda.is_available():
            tmod.cuda.empty_cache()


def _peak_cuda_vram_mib(device: str) -> float:
    if str(device).lower().startswith("cuda") and "torch" in sys.modules:
        tmod = sys.modules["torch"]
        if hasattr(tmod, "cuda") and tmod.cuda.is_available():
            return float(max(tmod.cuda.max_memory_reserved(), tmod.cuda.max_memory_allocated()) / (1024.0 * 1024.0))
    return 0.0


def _query_cuda_free_total_mib(device: str) -> Tuple[Optional[float], Optional[float]]:
    """Veren M1: safely query (free_mib, total_mib) via torch.cuda.mem_get_info()."""
    if str(device).lower().startswith("cuda"):
        tmod = sys.modules.get("torch")
        if tmod is None:
            import torch as tmod  # type: ignore[no-redef]
        if hasattr(tmod, "cuda") and tmod.cuda.is_available() and hasattr(tmod.cuda, "mem_get_info"):
            try:
                free_b, total_b = tmod.cuda.mem_get_info()
                free_m = float(free_b) / (1024.0 * 1024.0)
                total_m = float(total_b) / (1024.0 * 1024.0)
                if math.isfinite(free_m) and math.isfinite(total_m):
                    return (free_m, total_m)
            except Exception:
                return (None, None)
    return (None, None)


def _cuda_mem_snapshot(device: str) -> Dict[str, float]:
    """WF29 29C: lazy-torch CUDA memory snapshot (alloc_mib, resv_mib, free_mib; 0.0 on CPU/non-CUDA)."""
    if not str(device).strip().lower().startswith("cuda"):
        return {"alloc_mib": 0.0, "resv_mib": 0.0, "free_mib": 0.0}
    tmod = sys.modules.get("torch")
    if tmod is None:
        import torch as tmod  # type: ignore[no-redef]
    if not (hasattr(tmod, "cuda") and tmod.cuda.is_available()):
        return {"alloc_mib": 0.0, "resv_mib": 0.0, "free_mib": 0.0}
    mib = 1024.0 * 1024.0
    alloc_m = float(tmod.cuda.memory_allocated()) / mib
    resv_m = float(tmod.cuda.memory_reserved()) / mib
    free_m, _ = _query_cuda_free_total_mib(device)
    return {
        "alloc_mib": alloc_m if math.isfinite(alloc_m) else 0.0,
        "resv_mib": resv_m if math.isfinite(resv_m) else 0.0,
        "free_mib": float(free_m) if (free_m is not None and math.isfinite(free_m)) else 0.0,
    }


def _resolve_backbone_flownet_sha256(data_root: Path, *, dry_run_mock: bool) -> str:
    """Blocker #633: resolve canonical SHA-256 of frozen pretrained flownet.pkl across all stages."""
    if bool(dry_run_mock):
        return "dry_run_mock"
    p = Path(data_root) / "06_CHECKPOINTS" / "pretrained" / "flownet.pkl"
    if not p.is_file():
        raise FileNotFoundError(f"Backbone pretrained flownet.pkl tidak ditemukan: {p}")
    return _sha256_file(p)


def _strict_load_selector_state_dict(model: Any, sd: Any, *, ckpt_name: str) -> None:
    """Blocker #623 & #632: reject empty/non-tensor/non-finite/dtype-mismatch AND re-verify post-load finiteness."""
    import torch

    if (not isinstance(sd, Mapping)) or len(sd) == 0:
        raise ValueError(f"Checkpoint {ckpt_name} tidak memiliki model_state_dict yang non-kosong (#623).")
    target_sd = model.state_dict()
    for pname, pval in sd.items():
        if not isinstance(pval, torch.Tensor):
            raise ValueError(f"Checkpoint {ckpt_name} parameter '{pname}' bukan torch.Tensor (#623).")
        if not bool(torch.isfinite(pval).all().item()):
            raise ValueError(f"Checkpoint {ckpt_name} parameter '{pname}' mengandung NaN/Inf (#623).")
        if pname in target_sd and pval.dtype != target_sd[pname].dtype:
            raise ValueError(
                f"Checkpoint {ckpt_name} parameter '{pname}' dtype mismatch "
                f"({pval.dtype} != {target_sd[pname].dtype}) (#632)."
            )
    try:
        model.load_state_dict(sd, strict=True)
    except Exception as exc:
        raise ValueError(f"Checkpoint {ckpt_name} gagal load_state_dict(strict=True): {exc}") from exc
    for pname, pval in model.state_dict().items():
        if not bool(torch.isfinite(pval).all().item()):
            raise ValueError(
                f"Checkpoint {ckpt_name} parameter '{pname}' menjadi non-finite pasca-load_state_dict (#632)."
            )


_CUDA_DET_CANONICAL_KEYS: Tuple[str, ...] = (
    "active",
    "device_type",
    "cudnn_deterministic",
    "cudnn_benchmark",
    "cudnn_allow_tf32",
    "cuda_matmul_allow_tf32",
    "torch_version",
    "cudnn_version",
    "gpu_name",
)

_CUDA_DET_REQUIRED_ACTIVE_FLAGS: Dict[str, bool] = {
    "cudnn_deterministic": True,
    "cudnn_benchmark": False,
    "cudnn_allow_tf32": True,
    "cuda_matmul_allow_tf32": False,
}


def _configure_stage_b_cuda_determinism_safe(
    cache_mod: Any,
    device: str,
    *,
    dry_run_mock: bool,
) -> Dict[str, Any]:
    """Panggil configure_stage_b_cuda_determinism secara aman (mendukung mock DI) dan kembalikan 9 field kanonik."""
    fn = getattr(cache_mod, "configure_stage_b_cuda_determinism", None) if cache_mod is not None else None
    if fn is None:
        _ensure_repo_paths()
        real_cm = importlib.import_module("scripts.stage_b_mhss.cache_and_data")
        fn = real_cm.configure_stage_b_cuda_determinism
    res = fn(device=str(device), dry_run_mock=bool(dry_run_mock))
    if not isinstance(res, Mapping):
        raise RuntimeError(f"configure_stage_b_cuda_determinism mengembalikan tipe tidak valid: {type(res).__name__}")
    return {k: res.get(k) for k in _CUDA_DET_CANONICAL_KEYS}


def _validate_cuda_determinism_metadata(
    actual_obj: Any,
    expected_meta: Mapping[str, Any],
    *,
    context: str,
) -> None:
    """Fail-closed: tolak jika cuda_determinism hilang, tidak lengkap, atau berbeda dari rezim aktif saat ini."""
    if not isinstance(actual_obj, Mapping):
        raise ValueError(f"{context}: metadata cuda_determinism hilang atau bukan objek mapping (fail-closed).")
    for k in _CUDA_DET_CANONICAL_KEYS:
        if k not in actual_obj:
            raise ValueError(f"{context}: kunci cuda_determinism['{k}'] hilang (fail-closed).")
        exp_v = expected_meta.get(k)
        act_v = actual_obj.get(k)
        if type(exp_v) is bool:
            if act_v is not exp_v:
                raise ValueError(
                    f"{context}: cuda_determinism['{k}'] mismatch (tercatat={act_v!r} != aktual={exp_v!r})."
                )
        else:
            if isinstance(act_v, bool) and not isinstance(exp_v, bool):
                raise ValueError(
                    f"{context}: cuda_determinism['{k}'] bertipe bool tidak sah (tercatat={act_v!r})."
                )
            if act_v != exp_v:
                raise ValueError(
                    f"{context}: cuda_determinism['{k}'] mismatch (tercatat={act_v!r} != aktual={exp_v!r})."
                )
    if expected_meta.get("active") is True:
        for fk, fval in _CUDA_DET_REQUIRED_ACTIVE_FLAGS.items():
            if actual_obj.get(fk) is not fval:
                raise ValueError(
                    f"{context}: cuda_determinism['{fk}']={actual_obj.get(fk)!r} != {fval!r} untuk rezim B' aktif."
                )


def _compute_even_center_crop_offset(sample_h: int, crop_size: int, *, context: str) -> int:
    """WF28 28C: wajibkan crop_size genap dan offset center-crop genap (tolak ganjil fail-closed)."""
    cs = int(crop_size)
    sh = int(sample_h)
    if cs <= 0 or (cs % 2 != 0):
        raise ValueError(f"{context}: crop_size={cs} wajib genap (>0) agar fase stride-2 invarian (WF28).")
    if cs >= sh:
        return 0
    diff = sh - cs
    if diff % 2 != 0:
        raise ValueError(f"{context}: selisih sample_h ({sh}) - crop_size ({cs}) = {diff} ganjil (WF28).")
    off = diff // 2
    if off % 2 != 0:
        raise ValueError(f"{context}: center-crop offset={off} ganjil (sample_h={sh}, crop_size={cs}) (WF28).")
    return off


def _validate_selector_arch_metadata(obj: Any, *, context: str) -> None:
    """WF29 29C: fail-closed validasi selector_arch_version, selector_norm_type, res_block_scale, & aux_gate_bce_weights."""
    if not isinstance(obj, Mapping):
        raise ValueError(f"{context}: objek metadata tidak valid untuk validasi arsitektur selector (WF29).")
    arch = obj.get("selector_arch_version")
    norm = obj.get("selector_norm_type")
    if str(arch or "") != SELECTOR_ARCH_VERSION:
        raise ValueError(
            f"{context}: selector_arch_version mismatch ({arch!r} != {SELECTOR_ARCH_VERSION!r}) (WF29)."
        )
    if str(norm or "") != SELECTOR_NORM_TYPE:
        raise ValueError(
            f"{context}: selector_norm_type mismatch ({norm!r} != {SELECTOR_NORM_TYPE!r}) (WF29)."
        )
    rs = obj.get("res_block_scale")
    if (not _is_finite_number(rs)) or (abs(float(rs) - float(RES_BLOCK_SCALE)) > 1e-9):
        raise ValueError(
            f"{context}: res_block_scale mismatch ({rs!r} != {RES_BLOCK_SCALE!r}) (WF29)."
        )
    aux_w = obj.get("aux_gate_bce_weights")
    if not isinstance(aux_w, Mapping):
        raise ValueError(
            f"{context}: aux_gate_bce_weights hilang atau bukan mapping ({aux_w!r}) (WF29)."
        )
    w_pos = aux_w.get("pos")
    w_neg = aux_w.get("neg")
    if (
        (not _is_finite_number(w_pos))
        or (not _is_finite_number(w_neg))
        or (abs(float(w_pos) - float(AUX_GATE_BCE_W_POS)) > 1e-9)
        or (abs(float(w_neg) - float(AUX_GATE_BCE_W_NEG)) > 1e-9)
    ):
        raise ValueError(
            f"{context}: aux_gate_bce_weights mismatch ({dict(aux_w)!r} != "
            f"{{'pos': {AUX_GATE_BCE_W_POS}, 'neg': {AUX_GATE_BCE_W_NEG}}}) (WF29)."
        )


def _validate_crop_full_invariance_diag_for_gate(
    diag: Any,
    *,
    expected_crop_size: Optional[int] = None,
    context: str,
) -> None:
    """WF28 28C (#648): re-validasi ketat seluruh angka, margin, origin genap aktual, crop_hw, & [0, tol] pada non-mock."""
    if not isinstance(diag, Mapping):
        raise ValueError(f"{context}: crop_full_invariance_diag hilang atau bukan mapping (WF28).")
    if str(diag.get("status", "")) == "not_applicable_mock":
        raise ValueError(f"{context}: crop_full_invariance_diag berstatus 'not_applicable_mock' pada non-mock (WF28).")
    if diag.get("passed") is not True:
        raise ValueError(f"{context}: crop_full_invariance_diag.passed != True ({diag.get('passed')!r}) (#648).")
    if diag.get("applicable") is not True:
        raise ValueError(f"{context}: crop_full_invariance_diag.applicable != True ({diag.get('applicable')!r}) (WF28).")
    if diag.get("used_trained_checkpoint") is not True:
        raise ValueError(f"{context}: crop_full_invariance_diag.used_trained_checkpoint != True (WF28).")
    if str(diag.get("mode", "")) != "full_frame_vs_crop":
        raise ValueError(f"{context}: crop_full_invariance_diag.mode={diag.get('mode')!r} != 'full_frame_vs_crop' (WF28).")
    if diag.get("origin_is_even") is not True:
        raise ValueError(f"{context}: crop_full_invariance_diag.origin_is_even != True (WF28).")

    margin_val = diag.get("interior_margin_px")
    if isinstance(margin_val, bool) or (not isinstance(margin_val, int)) or (margin_val != INTERIOR_INVARIANCE_MARGIN_PX):
        raise ValueError(
            f"{context}: crop_full_invariance_diag.interior_margin_px={margin_val!r} != {INTERIOR_INVARIANCE_MARGIN_PX} (#648)."
        )

    orig_yx = diag.get("crop_origin_yx")
    if (
        (not isinstance(orig_yx, (list, tuple)))
        or (len(orig_yx) != 2)
        or any(isinstance(v, bool) or (not isinstance(v, int)) or (v < 0) or (v % 2 != 0) for v in orig_yx)
    ):
        raise ValueError(
            f"{context}: crop_full_invariance_diag.crop_origin_yx={orig_yx!r} wajib 2 int non-negatif genap (#648)."
        )

    crop_hw = diag.get("crop_hw")
    if (
        (not isinstance(crop_hw, (list, tuple)))
        or (len(crop_hw) != 2)
        or any(isinstance(v, bool) or (not isinstance(v, int)) or (v <= 2 * INTERIOR_INVARIANCE_MARGIN_PX) or (v % 2 != 0) for v in crop_hw)
    ):
        raise ValueError(
            f"{context}: crop_full_invariance_diag.crop_hw={crop_hw!r} tidak valid (#648)."
        )
    if expected_crop_size is not None and [int(crop_hw[0]), int(crop_hw[1])] != [int(expected_crop_size), int(expected_crop_size)]:
        raise ValueError(
            f"{context}: crop_full_invariance_diag.crop_hw={list(crop_hw)!r} != {[int(expected_crop_size), int(expected_crop_size)]} (#648)."
        )

    # Hardening #655: validate full_hw (2 positive even ints >= crop_hw) & origin + crop <= full_hw
    full_hw = diag.get("full_hw")
    if (
        (not isinstance(full_hw, (list, tuple)))
        or (len(full_hw) != 2)
        or any(isinstance(v, bool) or (not isinstance(v, int)) or (v <= 0) or (v % 2 != 0) for v in full_hw)
    ):
        raise ValueError(
            f"{context}: crop_full_invariance_diag.full_hw={full_hw!r} wajib 2 int positif genap (#655)."
        )
    if (int(full_hw[0]) < int(crop_hw[0])) or (int(full_hw[1]) < int(crop_hw[1])):
        raise ValueError(
            f"{context}: crop_full_invariance_diag.full_hw={list(full_hw)!r} < crop_hw={list(crop_hw)!r} (#655)."
        )
    if (int(orig_yx[0]) + int(crop_hw[0]) > int(full_hw[0])) or (int(orig_yx[1]) + int(crop_hw[1]) > int(full_hw[1])):
        raise ValueError(
            f"{context}: crop_origin_yx={list(orig_yx)!r} + crop_hw={list(crop_hw)!r} melampaui full_hw={list(full_hw)!r} (#655)."
        )

    int_px = diag.get("interior_pixels")
    expected_int_px = (int(crop_hw[0]) - 2 * INTERIOR_INVARIANCE_MARGIN_PX) * (
        int(crop_hw[1]) - 2 * INTERIOR_INVARIANCE_MARGIN_PX
    )
    if (
        isinstance(int_px, bool)
        or (not isinstance(int_px, int))
        or (int_px < INTERIOR_MIN_PIXELS)
        or (int_px != expected_int_px)
    ):
        raise ValueError(
            f"{context}: crop_full_invariance_diag.interior_pixels={int_px!r} wajib == {expected_int_px} "
            f"(>= {INTERIOR_MIN_PIXELS}) (WF28 / Veren M2)."
        )
    if diag.get("strict_passed") is not True:
        raise ValueError(f"{context}: crop_full_invariance_diag.strict_passed != True (WF28).")
    if diag.get("live_passed") is not True:
        raise ValueError(f"{context}: crop_full_invariance_diag.live_passed != True (WF28).")

    # Blocker #651: validate all 4 top-level diff metrics (finite & >= 0.0)
    for top_k in ("max_abs_pred_diff", "mean_abs_pred_diff", "max_abs_g_diff", "mean_abs_g_diff"):
        top_v = diag.get(top_k)
        if (not _is_finite_number(top_v)) or (float(top_v) < 0.0):
            raise ValueError(
                f"{context}: crop_full_invariance_diag['{top_k}']={top_v!r} wajib finite >= 0.0 (#651)."
            )

    s_mean = diag.get("strict_interior_mean_abs_g_diff")
    s_max = diag.get("strict_interior_max_abs_g_diff")
    l_mean = diag.get("live_interior_mean_abs_g_diff")
    l_max = diag.get("live_interior_max_abs_g_diff")
    if not all(_is_finite_number(v) for v in (s_mean, s_max, l_mean, l_max)):
        raise ValueError(f"{context}: metrik crop_full_invariance_diag mengandung nilai non-finite (WF28).")
    if any(float(v) < 0.0 for v in (s_mean, s_max, l_mean, l_max)):
        raise ValueError(
            f"{context}: metrik crop_full_invariance_diag mengandung nilai negatif "
            f"(strict=({s_mean}, {s_max}), live=({l_mean}, {l_max})) (#648)."
        )
    if float(s_mean) > STRICT_INTERIOR_MEAN_G_TOL or float(s_max) > STRICT_INTERIOR_MAX_G_TOL:
        raise ValueError(
            f"{context}: strict invariance melampaui ambang "
            f"(mean={float(s_mean):.6g} > {STRICT_INTERIOR_MEAN_G_TOL} atau max={float(s_max):.6g} > {STRICT_INTERIOR_MAX_G_TOL}) (WF28)."
        )
    if float(l_mean) > LIVE_INTERIOR_MEAN_G_TOL or float(l_max) > LIVE_INTERIOR_MAX_G_TOL:
        raise ValueError(
            f"{context}: live B' invariance melampaui ambang "
            f"(mean={float(l_mean):.6g} > {LIVE_INTERIOR_MEAN_G_TOL} atau max={float(l_max):.6g} > {LIVE_INTERIOR_MAX_G_TOL}) (WF28)."
        )


def _validate_overfit_16_for_gate(ov16: Any, *, context: str) -> None:
    """WF29 Rev 3 (#663/#664): shared fail-closed validator for overfit_16 on non-mock (bench/full AND loso gate)."""
    if not isinstance(ov16, Mapping):
        raise ValueError(f"{context}: overfit_16 hilang atau bukan mapping (WF29).")
    _validate_selector_arch_metadata(ov16, context=f"{context} (overfit_16)")
    if ov16.get("passed") is not True:
        raise ValueError(f"{context}: overfit_16.passed != True ({ov16.get('passed')!r}) (WF29).")
    if ov16.get("max_abs_conv_act_nonfinite") is not False:
        raise ValueError(
            f"{context}: overfit_16.max_abs_conv_act_nonfinite wajib strict bool False, "
            f"ditemukan {ov16.get('max_abs_conv_act_nonfinite')!r} (#663/#664)."
        )
    ov_mact = ov16.get("max_abs_conv_act")
    if (not _is_finite_number(ov_mact)) or (float(ov_mact) < 0.0):
        raise ValueError(
            f"{context}: overfit_16.max_abs_conv_act wajib angka finite >= 0.0, "
            f"ditemukan {ov_mact!r} (#669)."
        )
    ov_lr = ov16.get("lr")
    if (not _is_finite_number(ov_lr)) or (abs(float(ov_lr) - float(OVERFIT_16_LR)) > 1e-12):
        raise ValueError(f"{context}: overfit_16.lr={ov_lr!r} != {OVERFIT_16_LR} (WF29).")
    ov_warm = ov16.get("n_warmup_steps_executed")
    if isinstance(ov_warm, bool) or (not isinstance(ov_warm, int)) or (ov_warm != OVERFIT_16_WARMUP_STEPS):
        raise ValueError(
            f"{context}: overfit_16.n_warmup_steps_executed={ov_warm!r} != {OVERFIT_16_WARMUP_STEPS} (WF29)."
        )
    ov_main = ov16.get("n_main_steps_executed")
    if isinstance(ov_main, bool) or (not isinstance(ov_main, int)) or (ov_main != 300):
        raise ValueError(f"{context}: overfit_16.n_main_steps_executed={ov_main!r} != 300 (WF29).")

    req_counters = (
        "actual_opt_steps_warmup",
        "actual_opt_steps_main",
        "amp_skipped_steps_warmup",
        "amp_skipped_steps_main",
        "amp_skipped_steps",
    )
    cvals: Dict[str, int] = {}
    for ck in req_counters:
        cv = ov16.get(ck)
        if isinstance(cv, bool) or (not isinstance(cv, int)) or (cv < 0):
            raise ValueError(f"{context}: overfit_16['{ck}']={cv!r} wajib strict int >= 0 (#664).")
        cvals[ck] = int(cv)
    if cvals["actual_opt_steps_warmup"] < 1:
        raise ValueError(f"{context}: overfit_16.actual_opt_steps_warmup={cvals['actual_opt_steps_warmup']} < 1 (#664).")
    if cvals["actual_opt_steps_main"] < 1:
        raise ValueError(f"{context}: overfit_16.actual_opt_steps_main={cvals['actual_opt_steps_main']} < 1 (#664).")
    if cvals["actual_opt_steps_warmup"] + cvals["amp_skipped_steps_warmup"] != OVERFIT_16_WARMUP_STEPS:
        raise ValueError(
            f"{context}: overfit_16 warmup steps tidak konsisten "
            f"({cvals['actual_opt_steps_warmup']} + {cvals['amp_skipped_steps_warmup']} != {OVERFIT_16_WARMUP_STEPS}) (#664)."
        )
    if cvals["actual_opt_steps_main"] + cvals["amp_skipped_steps_main"] != 300:
        raise ValueError(
            f"{context}: overfit_16 main steps tidak konsisten "
            f"({cvals['actual_opt_steps_main']} + {cvals['amp_skipped_steps_main']} != 300) (#664)."
        )
    if cvals["amp_skipped_steps"] != cvals["amp_skipped_steps_warmup"] + cvals["amp_skipped_steps_main"]:
        raise ValueError(
            f"{context}: overfit_16.amp_skipped_steps={cvals['amp_skipped_steps']} != "
            f"{cvals['amp_skipped_steps_warmup']} + {cvals['amp_skipped_steps_main']} (#664)."
        )

    ov_dcln = ov16.get("final_delta_clean")
    if (not _is_finite_number(ov_dcln)) or (float(ov_dcln) > float(CLEAN_LPIPS_MAX)):
        raise ValueError(f"{context}: overfit_16.final_delta_clean={ov_dcln!r} > {CLEAN_LPIPS_MAX} (#661).")
    ov_rec = ov16.get("final_recovery_damaged")
    if (not _is_finite_number(ov_rec)) or (float(ov_rec) < 0.03):
        raise ValueError(f"{context}: overfit_16.final_recovery_damaged={ov_rec!r} < 0.03 (WF29).")
    ov_gsel = ov16.get("mean_g_sel_valid")
    ov_gcln = ov16.get("mean_g_clean")
    if (
        (not _is_finite_number(ov_gsel))
        or (not _is_finite_number(ov_gcln))
        or (float(ov_gsel) < 0.0)
        or (float(ov_gcln) < 0.0)
        or (float(ov_gsel) < float(GATE_SELECTIVE_MIN_G_SEL))
        or (float(ov_gsel) < float(GATE_SELECTIVE_MIN_RATIO) * float(ov_gcln))
    ):
        raise ValueError(
            f"{context}: overfit_16 selektivitas gate tidak memenuhi "
            f"(g_sel={ov_gsel!r} >= {GATE_SELECTIVE_MIN_G_SEL} & >= {GATE_SELECTIVE_MIN_RATIO}x g_clean={ov_gcln!r}) (WF29)."
        )
    ov_checks = ov16.get("checks")
    req_ov_checks = (
        "warmup_supervised_gt_0",
        "loss_decreased",
        "lpips_improved",
        "clean_ok",
        "recovery_ok",
        "gate_selective_ok",
        "conv_act_finite_ok",
        "opt_steps_ok",
    )
    if (not isinstance(ov_checks, Mapping)) or any(ov_checks.get(ck) is not True for ck in req_ov_checks):
        raise ValueError(
            f"{context}: overfit_16.checks wajib semua 8 flag True ({ov_checks!r}) (#661/#664)."
        )


def _assert_sufficient_cuda_free_vram(
    device: str,
    *,
    required_free_mib: float,
    context: str,
    wait_timeout_sec: float = 0.0,
    poll_interval_sec: float = 10.0,
    dry_run_mock: bool = False,
) -> Optional[float]:
    """WF28 28C: guard free-VRAM dinamis sebelum build_precheck_v4_models / sentinel hold24 (no-op di CPU/mock)."""
    if bool(dry_run_mock) or (not str(device).strip().lower().startswith("cuda")):
        return None
    req = float(required_free_mib)
    if not math.isfinite(req) or req <= 0.0:
        raise ValueError(f"{context}: required_free_mib tidak valid ({required_free_mib!r}) (WF28).")

    deadline = time.monotonic() + max(0.0, float(wait_timeout_sec))
    attempt = 0
    while True:
        attempt += 1
        _cleanup_cuda(device)
        free_mib, total_mib = _query_cuda_free_total_mib(device)
        if free_mib is None or (not math.isfinite(free_mib)):
            raise RuntimeError(
                f"{context}: gagal membaca VRAM bebas CUDA (mem_get_info -> {free_mib!r}); "
                f"dibutuhkan >= {req:.1f} MiB (fail-closed WF28)."
            )
        if free_mib >= req:
            print(
                f"[WF29 VRAM Guard] {context}: PASS free VRAM {free_mib:.1f} MiB >= {req:.1f} MiB "
                f"(total={total_mib!r} MiB, percobaan={attempt}).",
                file=sys.stderr,
                flush=True,
            )
            return float(free_mib)
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise RuntimeError(
                f"{context}: VRAM bebas CUDA tidak mencukupi ({free_mib:.1f} MiB < dibutuhkan {req:.1f} MiB, "
                f"total={total_mib!r} MiB, percobaan={attempt}). Tutup aplikasi pemakai GPU lalu ulangi (fail-closed WF28)."
            )
        sleep_s = min(max(0.01, float(poll_interval_sec)), remaining)
        print(
            f"[WF28 VRAM Guard] {context}: free VRAM {free_mib:.1f} MiB < {req:.1f} MiB; "
            f"menunggu {sleep_s:.1f}s (sisa {remaining:.1f}s)...",
            file=sys.stderr,
            flush=True,
        )
        time.sleep(sleep_s)


def _lazy_import_stage_b_modules(
    *,
    need_cache: bool = True,
    need_selector: bool = True,
    need_arms: bool = True,
    need_oracle: bool = True,
    need_data: bool = True,
    need_metrics: bool = True,
) -> Dict[str, Any]:
    _ensure_repo_paths()
    out: Dict[str, Any] = {}
    if need_cache:
        out["cache"] = importlib.import_module("scripts.stage_b_mhss.cache_and_data")
    if need_selector:
        out["selector"] = importlib.import_module("scripts.stage_b_mhss.selector_and_loss")
    if need_arms:
        out["arms"] = importlib.import_module("scripts.precheck_v4.multiscale_arms")
    if need_oracle:
        out["oracle"] = importlib.import_module("scripts.precheck_v4.oracle_and_stats")
    if need_data:
        out["data"] = importlib.import_module("scripts.precheck_v3.data_and_models")
    if need_metrics:
        out["metrics"] = importlib.import_module("scripts.precheck_v3.metrics_g1_v3")
    return out


# --------------------------------------------------------------------------- Guard & Sentinel Helpers (B1/B2/#612/#614/#615)


def _select_stratified_bench_rows(cal4_rows: Sequence[Mapping[str, Any]], n: int = 16) -> List[Dict[str, Any]]:
    """Blocker #613 / Veren M1 + R2 micro-fix: deterministic stratified selection of n unique triplets across CAL4 series,
    prioritizing unique clip_id per series first (Pass 1) with unseen-triplet fallback (Pass 2) if < n unique clips exist.
    """
    by_series: Dict[str, List[Dict[str, Any]]] = {}
    for r in cal4_rows:
        ser = str(r.get("Series_Group_ID", r.get("series", ""))).strip().upper()
        by_series.setdefault(ser, []).append(dict(r))
    for ser in by_series:
        by_series[ser].sort(key=lambda x: str(x.get("triplet_id", "")))

    ordered_series = [s for s in DEV_CAL_SERIES if s in by_series] + sorted(
        s for s in by_series if s not in DEV_CAL_SERIES
    )
    selected: List[Dict[str, Any]] = []
    seen_tids = set()
    seen_cids = set()

    # Pass 1: round-robin across series prioritizing unseen clip_id (yields 16 unique clips on real CAL4)
    cursors = {s: 0 for s in ordered_series}
    while len(selected) < int(n):
        progressed = False
        for ser in ordered_series:
            if len(selected) >= int(n):
                break
            rows_s = by_series[ser]
            while cursors[ser] < len(rows_s):
                cand = rows_s[cursors[ser]]
                cursors[ser] += 1
                tid = str(cand.get("triplet_id", ""))
                cid = str(cand.get("clip_id", cand.get("Clip_ID", ""))).strip()
                if tid in seen_tids:
                    continue
                if cid and cid in seen_cids:
                    continue
                seen_tids.add(tid)
                if cid:
                    seen_cids.add(cid)
                selected.append(cand)
                progressed = True
                break
        if not progressed:
            break

    # Pass 2 (fallback): fill remaining slots with unseen triplet_ids only if < n unique clip_ids exist
    if len(selected) < int(n):
        cursors = {s: 0 for s in ordered_series}
        while len(selected) < int(n):
            progressed = False
            for ser in ordered_series:
                if len(selected) >= int(n):
                    break
                rows_s = by_series[ser]
                while cursors[ser] < len(rows_s):
                    cand = rows_s[cursors[ser]]
                    cursors[ser] += 1
                    tid = str(cand.get("triplet_id", ""))
                    if tid not in seen_tids:
                        seen_tids.add(tid)
                        selected.append(cand)
                        progressed = True
                        break
            if not progressed:
                break
    return selected


def _validate_stage0_benchmark_gate(
    bench_json_path: Path,
    *,
    dry_run_mock: bool,
    code_sha256: Mapping[str, str],
    cal4_manifest_sha256: str,
    expected_device: Optional[str] = None,
    expected_flownet_sha256: Optional[str] = None,
    expected_cuda_determinism: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Blocker #612/#624/#631/#633 / Veren B1/M1/M4 / Claude1 M3: require valid BENCH_PASS stage0_benchmark.json matching locked protocol."""
    if not bench_json_path.is_file():
        raise ValueError(
            f"Gate Tahap 0 gagal: '{bench_json_path}' tidak ditemukan. "
            "Jalankan --stage bench hingga BENCH_PASS sebelum --stage loso."
        )
    with bench_json_path.open("r", encoding="utf-8") as fh:
        b = json.load(fh)
    if not isinstance(b, Mapping):
        raise ValueError(f"Gate Tahap 0 gagal: '{bench_json_path}' bukan objek JSON valid.")
    if str(b.get("status", "")) != "BENCH_PASS":
        raise ValueError(
            f"Gate Tahap 0 gagal: status='{b.get('status')}' != 'BENCH_PASS' pada '{bench_json_path}'."
        )
    if str(b.get("plan_digest_locked", "")) != PLAN_DIGEST_LOCKED:
        raise ValueError(
            f"Gate Tahap 0 gagal: plan_digest_locked tidak cocok ({b.get('plan_digest_locked')!r} != {PLAN_DIGEST_LOCKED!r})."
        )
    raw_mock = b.get("dry_run_mock")
    if (type(raw_mock) is not bool) or (raw_mock != bool(dry_run_mock)):
        raise ValueError(
            f"Gate Tahap 0 gagal: dry_run_mock mismatch (bench={raw_mock!r} vs current={dry_run_mock})."
        )
    if dict(b.get("code_sha256", {})) != dict(code_sha256):
        raise ValueError("Gate Tahap 0 gagal: code_sha256 pada stage0_benchmark.json tidak cocok dengan kode saat ini.")
    if str(b.get("cal4_manifest_sha256", "")) != str(cal4_manifest_sha256):
        raise ValueError(
            "Gate Tahap 0 gagal: cal4_manifest_sha256 pada stage0_benchmark.json tidak cocok dengan manifest CAL4 saat ini."
        )
    if expected_flownet_sha256 is not None:
        b_fsha = str(b.get("flownet_sha256", ""))
        if b_fsha != str(expected_flownet_sha256):
            raise ValueError(
                f"Gate Tahap 0 gagal: flownet_sha256 mismatch (bench={b_fsha!r} vs current={expected_flownet_sha256!r}) (#633)."
            )
        if (not bool(dry_run_mock)) and (len(b_fsha) < 16 or b_fsha == "dry_run_mock"):
            raise ValueError(f"Gate Tahap 0 gagal: flownet_sha256 non-mock tidak valid ({b_fsha!r}) (#633).")
    if expected_cuda_determinism is not None:
        _validate_cuda_determinism_metadata(
            b.get("cuda_determinism"),
            expected_cuda_determinism,
            context="Gate Tahap 0 (stage0_benchmark.json)",
        )
    _validate_selector_arch_metadata(b, context="Gate Tahap 0 (stage0_benchmark.json)")

    if not bool(dry_run_mock):
        if expected_device is not None and str(b.get("device", "")) != str(expected_device):
            raise ValueError(
                f"Gate Tahap 0 gagal: device mismatch (bench={b.get('device')!r} vs current={expected_device!r})."
            )
        b_seed = b.get("seed")
        if isinstance(b_seed, bool) or (not isinstance(b_seed, int)) or (b_seed != DEFAULT_SEED):
            raise ValueError(f"Gate Tahap 0 gagal: seed bench wajib {DEFAULT_SEED}, ditemukan {b_seed!r}.")
        b_steps = b.get("bench_steps")
        if isinstance(b_steps, bool) or (not isinstance(b_steps, int)) or (b_steps != 100):
            raise ValueError(f"Gate Tahap 0 gagal: bench_steps wajib 100, ditemukan {b_steps!r}.")
        b_act_steps = b.get("actual_opt_steps")
        if isinstance(b_act_steps, bool) or (not isinstance(b_act_steps, int)) or (b_act_steps != 100):
            raise ValueError(
                f"Gate Tahap 0 gagal: actual_opt_steps wajib int 100, ditemukan {b_act_steps!r} (#631)."
            )

        b_mb = b.get("effective_microbatch")
        b_acc = b.get("effective_grad_accum")
        b_csz = b.get("effective_crop_size")
        if any(isinstance(v, bool) or (not isinstance(v, int)) for v in (b_mb, b_acc, b_csz)):
            raise ValueError(
                f"Gate Tahap 0 gagal: konfigurasi bench tidak valid ({b_mb!r}, {b_acc!r}, {b_csz!r})."
            )
        if (b_mb, b_acc, b_csz) not in ALLOWED_BENCH_CONFIGS:
            raise ValueError(
                f"Gate Tahap 0 gagal: (effective_microbatch, effective_grad_accum, effective_crop_size)="
                f"{(b_mb, b_acc, b_csz)} di luar protokol resmi {ALLOWED_BENCH_CONFIGS}."
            )
        _validate_crop_full_invariance_diag_for_gate(
            b.get("crop_full_invariance_diag"),
            expected_crop_size=int(b_csz),
            context="Gate Tahap 0 (stage0_benchmark.json)",
        )

        # WF29 Rev 3 (#663/#664): shared overfit_16 validator on non-mock
        _validate_overfit_16_for_gate(b.get("overfit_16"), context="Gate Tahap 0 (stage0_benchmark.json)")

        b_bias = b.get("selected_bias_g")
        if (not _is_finite_number(b_bias)) or (
            abs(float(b_bias) - BIAS_G_PRIMARY) > 1e-9 and abs(float(b_bias) - BIAS_G_FALLBACK) > 1e-9
        ):
            raise ValueError(
                f"Gate Tahap 0 gagal: selected_bias_g={b_bias!r} di luar {{{BIAS_G_PRIMARY}, {BIAS_G_FALLBACK}}}."
            )

        check_dev = str(expected_device if expected_device is not None else b.get("device", "")).lower()
        if check_dev.startswith("cuda"):
            eff_cap = MAX_CUDA_VRAM_MIB
            if b.get("effective_vram_cap_mib") is not None:
                if not _is_finite_number(b.get("effective_vram_cap_mib")):
                    raise ValueError(
                        f"Gate Tahap 0 gagal: effective_vram_cap_mib tidak finite ({b.get('effective_vram_cap_mib')!r})."
                    )
                eff_cap = min(MAX_CUDA_VRAM_MIB, float(b["effective_vram_cap_mib"]))

            # Minor #640: validate consistency of effective_vram_cap_mib against cuda_free_vram_start_mib / cuda_total_vram_mib
            free_m = b.get("cuda_free_vram_start_mib")
            total_m = b.get("cuda_total_vram_mib")
            if total_m is not None:
                if (not _is_finite_number(total_m)) or (float(total_m) <= 0.0):
                    raise ValueError(
                        f"Gate Tahap 0 gagal: cuda_total_vram_mib tidak valid ({total_m!r}) (#640)."
                    )
            if free_m is not None:
                if (not _is_finite_number(free_m)) or (float(free_m) < 0.0):
                    raise ValueError(
                        f"Gate Tahap 0 gagal: cuda_free_vram_start_mib tidak valid ({free_m!r}) (#640)."
                    )
                if total_m is not None and float(free_m) > float(total_m) + 1e-3:
                    raise ValueError(
                        f"Gate Tahap 0 gagal: cuda_free_vram_start_mib ({free_m}) > cuda_total_vram_mib ({total_m}) (#640)."
                    )
                expected_cap = min(MAX_CUDA_VRAM_MIB, max(0.0, float(free_m) - 256.0))
                if b.get("effective_vram_cap_mib") is not None and float(b["effective_vram_cap_mib"]) > expected_cap + 1e-3:
                    raise ValueError(
                        f"Gate Tahap 0 gagal: effective_vram_cap_mib ({b['effective_vram_cap_mib']}) "
                        f"melampaui expected_cap ({expected_cap:.1f} MiB) dari free VRAM ({free_m} MiB) (#640)."
                    )
                eff_cap = min(eff_cap, expected_cap)

            peak_v = b.get("peak_cuda_vram_mib")
            if (not _is_finite_number(peak_v)) or (float(peak_v) <= 0.0) or (float(peak_v) > eff_cap):
                raise ValueError(
                    f"Gate Tahap 0 gagal: peak_cuda_vram_mib={peak_v!r} wajib finite dalam (0, {eff_cap}] MiB (#647)."
                )
            eval2_v = b.get("eval_2clip_peak_vram_mib")
            if (not _is_finite_number(eval2_v)) or (float(eval2_v) <= 0.0) or (float(eval2_v) > eff_cap):
                raise ValueError(
                    f"Gate Tahap 0 gagal: eval_2clip_peak_vram_mib={eval2_v!r} wajib finite dalam (0, {eff_cap}] MiB (#647)."
                )
    return dict(b)


def _canonical_json_sha256(obj: Any) -> str:
    payload = json.dumps(_sanitize_for_json(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _loso_fold_json_path(out_dir: Path, pool_name: str, fold_idx: int) -> Path:
    prefix = "stage1_loso_c3" if str(pool_name).upper() == "C3" else f"stage2_loso_{str(pool_name).lower()}"
    return Path(out_dir) / f"{prefix}_fold{int(fold_idx)}.json"


def _validate_loso_common_provenance(
    payload: Mapping[str, Any],
    expected: Mapping[str, Any],
    *,
    context: str,
) -> None:
    """WF29 Rev 4: fail-closed validation of full provenance on per-fold and full LOSO JSON artifacts."""
    if str(payload.get("plan_digest_locked", "")) != str(expected["plan_digest_locked"]):
        raise ValueError(
            f"{context}: plan_digest_locked mismatch ({payload.get('plan_digest_locked')!r} != {expected['plan_digest_locked']!r})."
        )
    _validate_selector_arch_metadata(payload, context=context)

    p_code = payload.get("code_sha256")
    if (not isinstance(p_code, Mapping)) or (dict(p_code) != dict(expected["code_sha256"])):
        raise ValueError(f"{context}: code_sha256 mismatch.")

    p_fsha = str(payload.get("flownet_sha256", ""))
    exp_fsha = str(expected["flownet_sha256"])
    if p_fsha != exp_fsha:
        raise ValueError(f"{context}: flownet_sha256 mismatch ({p_fsha!r} != {exp_fsha!r}).")
    if (not bool(expected["dry_run_mock"])) and (len(p_fsha) < 16 or p_fsha == "dry_run_mock"):
        raise ValueError(f"{context}: flownet_sha256 non-mock tidak valid ({p_fsha!r}).")

    _validate_cuda_determinism_metadata(
        payload.get("cuda_determinism"),
        expected["cuda_determinism"],
        context=context,
    )

    for str_k in ("cal4_manifest_sha256", "dev56_manifest_sha256", "cache_fingerprint_sha256", "device"):
        if str(payload.get(str_k, "")) != str(expected[str_k]):
            raise ValueError(f"{context}: {str_k} mismatch ({payload.get(str_k)!r} != {expected[str_k]!r}).")

    raw_mock = payload.get("dry_run_mock")
    if (type(raw_mock) is not bool) or (raw_mock != bool(expected["dry_run_mock"])):
        raise ValueError(f"{context}: dry_run_mock mismatch ({raw_mock!r} != {expected['dry_run_mock']!r}).")

    for int_k in (
        "seed",
        "effective_crop_size",
        "effective_microbatch",
        "effective_grad_accum",
        "warmup_epochs",
        "main_epochs",
        "bootstrap_b",
    ):
        v = payload.get(int_k)
        if isinstance(v, bool) or (not isinstance(v, int)) or (v != int(expected[int_k])):
            raise ValueError(f"{context}: {int_k} mismatch ({v!r} != {expected[int_k]!r}).")

    p_bias = payload.get("selected_bias_g")
    if (not _is_finite_number(p_bias)) or (abs(float(p_bias) - float(expected["selected_bias_g"])) > 1e-9):
        raise ValueError(
            f"{context}: selected_bias_g mismatch ({p_bias!r} != {expected['selected_bias_g']!r})."
        )

    for grid_k in ("lambda_clean_grid", "tau_grid"):
        p_grid = payload.get(grid_k)
        exp_grid = [float(x) for x in expected[grid_k]]
        if (not isinstance(p_grid, list)) or (len(p_grid) != len(exp_grid)):
            raise ValueError(f"{context}: {grid_k} mismatch ({p_grid!r} != {exp_grid!r}).")
        for a, b in zip(p_grid, exp_grid):
            if (not _is_finite_number(a)) or (abs(float(a) - b) > 1e-12):
                raise ValueError(f"{context}: {grid_k} elemen mismatch ({p_grid!r} != {exp_grid!r}).")


def _assert_summary_matches_recomputed(
    got: Any,
    expected: Mapping[str, Any],
    *,
    context: str,
) -> None:
    """WF29 Rev 4 (QA-1/QA-2): verify serialized aggregate summary matches recomputed oracle_mod output."""
    if not isinstance(got, Mapping):
        raise ValueError(f"{context}: summary bukan mapping.")
    for nk in ("recovery_all_damaged", "delta_lpips_clean"):
        ev = expected.get(nk)
        gv = got.get(nk)
        if _is_finite_number(ev):
            if (not _is_finite_number(gv)) or (abs(float(gv) - float(ev)) > 1e-9):
                raise ValueError(f"{context}: {nk} mismatch ({gv!r} != {ev!r}).")
        else:
            if gv is not None and _is_finite_number(gv):
                raise ValueError(f"{context}: {nk} seharusnya non-finite/None, ditemukan {gv!r}.")
    for bk in ("any_raw_nonfinite", "decisive_valid"):
        if (type(got.get(bk)) is not bool) or (got.get(bk) is not expected.get(bk)):
            raise ValueError(f"{context}: {bk} mismatch ({got.get(bk)!r} != {expected.get(bk)!r}).")
    for ck in ("n_clips", "n_samples"):
        if ck in expected:
            gv_c = got.get(ck)
            ev_c = expected.get(ck)
            if isinstance(gv_c, bool) or (not isinstance(gv_c, int)) or (gv_c != int(ev_c)):
                raise ValueError(f"{context}: {ck} mismatch ({gv_c!r} != {ev_c!r}) (#671/M4).")
    exp_nr = expected.get("non_regression_vs_base")
    if isinstance(exp_nr, Mapping):
        got_nr = got.get("non_regression_vs_base")
        if (
            (not isinstance(got_nr, Mapping))
            or (type(got_nr.get("passed")) is not bool)
            or (got_nr.get("passed") is not exp_nr.get("passed"))
            or (type(got_nr.get("any_invalid")) is not bool)
            or (got_nr.get("any_invalid") is not exp_nr.get("any_invalid"))
        ):
            raise ValueError(
                f"{context}: non_regression_vs_base mismatch "
                f"(got={got_nr!r} vs expected_passed={exp_nr.get('passed')!r}, expected_any_invalid={exp_nr.get('any_invalid')!r}) (#671)."
            )


def _validate_and_load_loso_fold_artifact(
    fold_json_path: Path,
    *,
    out_dir: Path,
    expected_prov: Mapping[str, Any],
    pool_name: str,
    fold_idx: int,
    val_series: str,
    expected_val_clip_ids: Sequence[str],
    oracle_mod: Any,
    context: str,
) -> Dict[str, Any]:
    """WF29 Rev 4 (QA-2): fail-closed validator & loader for stage{1,2}_loso_{pool}_fold{i}.json."""
    try:
        with fold_json_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception as exc:
        raise ValueError(f"{context}: gagal membaca JSON fold '{fold_json_path}': {exc}") from exc
    if not isinstance(data, Mapping):
        raise ValueError(f"{context}: '{fold_json_path}' bukan objek JSON valid.")

    _validate_loso_common_provenance(data, expected_prov, context=context)

    if str(data.get("pool_name", "")) != str(pool_name):
        raise ValueError(f"{context}: pool_name mismatch ({data.get('pool_name')!r} != {pool_name!r}).")
    f_idx = data.get("fold_idx")
    if isinstance(f_idx, bool) or (not isinstance(f_idx, int)) or (f_idx != int(fold_idx)):
        raise ValueError(f"{context}: fold_idx mismatch ({f_idx!r} != {fold_idx}).")
    if str(data.get("val_series", "")) != str(val_series):
        raise ValueError(f"{context}: val_series mismatch ({data.get('val_series')!r} != {val_series!r}).")
    if data.get("complete") is not True:
        raise ValueError(f"{context}: fold JSON belum complete (complete={data.get('complete')!r}).")

    exp_cids = sorted(str(c) for c in expected_val_clip_ids)
    got_cids = data.get("expected_val_clip_ids")
    if (not isinstance(got_cids, list)) or ([str(c) for c in got_cids] != exp_cids):
        raise ValueError(f"{context}: expected_val_clip_ids mismatch ({got_cids!r} != {exp_cids!r}).")
    exp_cid_set = set(exp_cids)

    lam_list = [float(x) for x in expected_prov["lambda_clean_grid"]]
    tau_list = [float(x) for x in expected_prov["tau_grid"]]

    # Blocker QA-2: canonical checkpoint path binding + uniqueness + .pt suffix + disk existence + SHA-256
    ckpts = data.get("checkpoints")
    if (not isinstance(ckpts, list)) or (len(ckpts) != len(lam_list)):
        raise ValueError(f"{context}: checkpoints wajib list berukuran {len(lam_list)}, ditemukan {type(ckpts).__name__}.")
    seen_lams: List[float] = []
    seen_paths: set[str] = set()
    for entry in ckpts:
        if not isinstance(entry, Mapping):
            raise ValueError(f"{context}: entri checkpoints bukan mapping.")
        e_lam = entry.get("lambda_clean")
        if not _is_finite_number(e_lam):
            raise ValueError(f"{context}: checkpoints.lambda_clean tidak valid ({e_lam!r}).")
        e_lam_f = float(e_lam)
        if not any(abs(e_lam_f - lf) <= 1e-12 for lf in lam_list):
            raise ValueError(f"{context}: checkpoints.lambda_clean={e_lam_f} di luar lambda_clean_grid {lam_list}.")
        if any(abs(e_lam_f - sl) <= 1e-12 for sl in seen_lams):
            raise ValueError(f"{context}: checkpoints duplikat untuk lambda_clean={e_lam_f}.")
        seen_lams.append(e_lam_f)
        p_str = entry.get("path")
        sha_str = entry.get("sha256")
        if (not isinstance(p_str, str)) or (not p_str.strip()):
            raise ValueError(f"{context}: checkpoints.path kosong.")
        if (not isinstance(sha_str, str)) or (len(sha_str.strip()) < 16):
            raise ValueError(f"{context}: checkpoints.sha256 tidak valid ({sha_str!r}).")
        ckpt_p = Path(p_str)
        expected_ckpt_p = (Path(out_dir) / "checkpoints" / f"{pool_name}_lam{e_lam_f:.1f}_fold{int(fold_idx)}_{val_series}.pt").resolve()
        resolved_ckpt_p = ckpt_p.resolve()
        if resolved_ckpt_p.suffix.lower() != ".pt" or resolved_ckpt_p != expected_ckpt_p:
            raise ValueError(
                f"{context}: checkpoints.path tidak sesuai path kanonis "
                f"({str(resolved_ckpt_p)!r} != {str(expected_ckpt_p)!r}) (QA-2)."
            )
        if str(resolved_ckpt_p) in seen_paths:
            raise ValueError(f"{context}: checkpoints.path duplikat lintas lambda ({resolved_ckpt_p}) (QA-2).")
        seen_paths.add(str(resolved_ckpt_p))
        if not resolved_ckpt_p.is_file():
            raise ValueError(f"{context}: file checkpoint '{resolved_ckpt_p}' tidak ditemukan di disk.")
        disk_sha = _sha256_file(resolved_ckpt_p)
        if disk_sha != sha_str:
            raise ValueError(f"{context}: SHA-256 checkpoint '{resolved_ckpt_p}' mismatch ({disk_sha} != {sha_str}).")

    def _validate_records_list(
        recs_obj: Any,
        *,
        label: str,
        base_denoms: Optional[Mapping[str, Tuple[int, int, int]]] = None,
    ) -> List[Dict[str, Any]]:
        if (not isinstance(recs_obj, list)) or (len(recs_obj) != len(exp_cids)):
            raise ValueError(
                f"{context}: {label} wajib list berukuran {len(exp_cids)}, ditemukan {len(recs_obj) if isinstance(recs_obj, list) else type(recs_obj).__name__}."
            )
        out_list: List[Dict[str, Any]] = []
        rec_cids: List[str] = []
        for r in recs_obj:
            if not isinstance(r, Mapping):
                raise ValueError(f"{context}: entri {label} bukan mapping.")
            cid = str(r.get("clip_id", "")).strip()
            if not cid:
                raise ValueError(f"{context}: entri {label} tidak memiliki clip_id.")
            if r.get("raw_nonfinite") is not False:
                raise ValueError(f"{context}: entri {label} clip_id={cid} memiliki raw_nonfinite={r.get('raw_nonfinite')!r}.")

            # Blocker QA-2: algebraic consistency of raw integer counts & metrics
            cnt_vals: Dict[str, int] = {}
            for ck in ("n_damaged", "n_recovered_damaged", "n_clean", "n_flow_miss", "n_improved_fm", "n_worsened_fm"):
                cv = r.get(ck)
                if isinstance(cv, bool) or (not isinstance(cv, int)) or (cv < 0):
                    raise ValueError(f"{context}: entri {label} clip_id={cid} {ck}={cv!r} wajib int >= 0 (QA-2).")
                cnt_vals[ck] = int(cv)
            if cnt_vals["n_recovered_damaged"] > cnt_vals["n_damaged"]:
                raise ValueError(
                    f"{context}: entri {label} clip_id={cid} n_recovered_damaged ({cnt_vals['n_recovered_damaged']}) > n_damaged ({cnt_vals['n_damaged']}) (QA-2)."
                )
            if cnt_vals["n_improved_fm"] + cnt_vals["n_worsened_fm"] > cnt_vals["n_flow_miss"]:
                raise ValueError(
                    f"{context}: entri {label} clip_id={cid} n_improved_fm + n_worsened_fm > n_flow_miss (QA-2)."
                )

            # Blocker #670: variant denominators (n_damaged, n_clean, n_flow_miss) MUST match base_records per clip_id!
            if base_denoms is not None:
                if cid not in base_denoms:
                    raise ValueError(f"{context}: entri {label} clip_id={cid} tidak ada di base_records (#670).")
                var_denom = (cnt_vals["n_damaged"], cnt_vals["n_clean"], cnt_vals["n_flow_miss"])
                if var_denom != base_denoms[cid]:
                    raise ValueError(
                        f"{context}: entri {label} clip_id={cid} penyebut (n_damaged, n_clean, n_flow_miss)={var_denom} "
                        f"!= base {base_denoms[cid]} (#670)."
                    )

            rec_v = r.get("recovery_all_damaged")
            if cnt_vals["n_damaged"] > 0:
                if not _is_finite_number(rec_v):
                    raise ValueError(f"{context}: entri {label} clip_id={cid} recovery_all_damaged non-finite saat n_damaged>0 (QA-2).")
                exp_rec = float(cnt_vals["n_recovered_damaged"]) / float(cnt_vals["n_damaged"])
                if abs(float(rec_v) - exp_rec) > 1e-6:
                    raise ValueError(
                        f"{context}: entri {label} clip_id={cid} recovery_all_damaged={rec_v!r} != {exp_rec:.8f} (QA-2)."
                    )
            else:
                if rec_v is not None and (not isinstance(rec_v, (int, float, np.number)) or isinstance(rec_v, bool)):
                    raise ValueError(f"{context}: entri {label} clip_id={cid} recovery_all_damaged tipe tidak valid ({rec_v!r}).")

            dcln_v = r.get("delta_lpips_clean")
            dcln_sum_v = r.get("delta_lpips_clean_sum")
            if cnt_vals["n_clean"] > 0:
                if (not _is_finite_number(dcln_v)) or (not _is_finite_number(dcln_sum_v)):
                    raise ValueError(f"{context}: entri {label} clip_id={cid} delta_lpips_clean / _sum non-finite saat n_clean>0 (QA-2).")
                exp_prod = float(dcln_v) * float(cnt_vals["n_clean"])
                tol_sum = max(1e-6, 1e-5 * abs(exp_prod))
                if abs(float(dcln_sum_v) - exp_prod) > tol_sum:
                    raise ValueError(
                        f"{context}: entri {label} clip_id={cid} delta_lpips_clean_sum={dcln_sum_v!r} != "
                        f"delta_lpips_clean*n_clean ({exp_prod:.8f}) (QA-2)."
                    )
            else:
                if dcln_v is not None and not _is_finite_number(dcln_v):
                    raise ValueError(f"{context}: entri {label} clip_id={cid} delta_lpips_clean tidak valid ({dcln_v!r}).")

            nfm_v = r.get("net_flow_miss_recovery")
            if cnt_vals["n_flow_miss"] > 0:
                if not _is_finite_number(nfm_v):
                    raise ValueError(f"{context}: entri {label} clip_id={cid} net_flow_miss_recovery non-finite saat n_flow_miss>0 (QA-2).")
                exp_nfm = float(cnt_vals["n_improved_fm"] - cnt_vals["n_worsened_fm"]) / float(cnt_vals["n_flow_miss"])
                if abs(float(nfm_v) - exp_nfm) > 1e-6:
                    raise ValueError(
                        f"{context}: entri {label} clip_id={cid} net_flow_miss_recovery={nfm_v!r} != {exp_nfm:.8f} (QA-2)."
                    )

            # Minor #672: if net_flow_miss_num is present, verify finite and == n_improved_fm - n_worsened_fm
            if "net_flow_miss_num" in r:
                nfm_num_v = r.get("net_flow_miss_num")
                exp_nfm_num = float(cnt_vals["n_improved_fm"] - cnt_vals["n_worsened_fm"])
                if (not _is_finite_number(nfm_num_v)) or (abs(float(nfm_num_v) - exp_nfm_num) > 1e-6):
                    raise ValueError(
                        f"{context}: entri {label} clip_id={cid} net_flow_miss_num={nfm_num_v!r} != {exp_nfm_num:.6f} (#672)."
                    )

            rec_cids.append(cid)
            out_list.append(dict(r))
        if set(rec_cids) != exp_cid_set:
            raise ValueError(f"{context}: {label} clip_id set mismatch ({sorted(set(rec_cids))} != {exp_cids}).")
        return out_list

    base_recs = _validate_records_list(data.get("base_records"), label="base_records")
    base_denoms_map: Dict[str, Tuple[int, int, int]] = {
        str(r["clip_id"]).strip(): (int(r["n_damaged"]), int(r["n_clean"]), int(r["n_flow_miss"]))
        for r in base_recs
    }

    raw_plt = data.get("per_lam_tau_records")
    if not isinstance(raw_plt, Mapping):
        raise ValueError(f"{context}: per_lam_tau_records bukan mapping.")
    expected_grid_keys = {f"lam={lf}|tau={tf}" for lf in lam_list for tf in tau_list}
    if set(raw_plt.keys()) != expected_grid_keys:
        raise ValueError(
            f"{context}: per_lam_tau_records keys mismatch ({sorted(raw_plt.keys())} != {sorted(expected_grid_keys)})."
        )
    per_lam_tau: Dict[float, Dict[float, List[Dict[str, Any]]]] = {
        lf: {tf: [] for tf in tau_list} for lf in lam_list
    }
    for lf in lam_list:
        for tf in tau_list:
            gk = f"lam={lf}|tau={tf}"
            per_lam_tau[lf][tf] = _validate_records_list(
                raw_plt[gk],
                label=f"per_lam_tau_records[{gk}]",
                base_denoms=base_denoms_map,
            )

    raw_fgs = data.get("fold_grid_summary")
    if (not isinstance(raw_fgs, Mapping)) or (set(raw_fgs.keys()) != expected_grid_keys):
        raise ValueError(f"{context}: fold_grid_summary hilang atau key grid tidak cocok.")
    fold_grid_parsed: Dict[Tuple[float, float], Dict[str, Any]] = {}
    dcln_vals: List[float] = []
    rec_vals: List[float] = []
    b_boot = int(expected_prov["bootstrap_b"])
    b_seed = int(expected_prov["seed"])
    for lf in lam_list:
        for tf in tau_list:
            gk = f"lam={lf}|tau={tf}"
            sv = raw_fgs[gk]
            recomp_sv = oracle_mod.aggregate_variant_metrics_v4(
                per_lam_tau[lf][tf],
                base_records=base_recs,
                n_bootstrap=b_boot,
                seed=b_seed,
            )
            _assert_summary_matches_recomputed(sv, recomp_sv, context=f"{context} fold_grid_summary[{gk}] (QA-2)")
            if (not _is_finite_number(recomp_sv.get("delta_lpips_clean"))) or (not _is_finite_number(recomp_sv.get("recovery_all_damaged"))):
                raise ValueError(f"{context}: fold_grid_summary[{gk}] memiliki metrik non-finite.")
            dcln_vals.append(float(recomp_sv["delta_lpips_clean"]))
            rec_vals.append(float(recomp_sv["recovery_all_damaged"]))
            fold_grid_parsed[(lf, tf)] = dict(recomp_sv)

    f_min_dcln = data.get("fold_min_delta_lpips_clean")
    f_max_rec = data.get("fold_max_recovery_all_damaged")
    if (not _is_finite_number(f_min_dcln)) or (not _is_finite_number(f_max_rec)):
        raise ValueError(f"{context}: fold_min_delta_lpips_clean / fold_max_recovery_all_damaged non-finite.")
    if abs(float(f_min_dcln) - min(dcln_vals)) > 1e-9 or abs(float(f_max_rec) - max(rec_vals)) > 1e-9:
        raise ValueError(f"{context}: fold_min_delta_lpips_clean / fold_max_recovery_all_damaged tidak konsisten dengan fold_grid_summary.")

    return {
        "base_records": base_recs,
        "per_lam_tau_records": per_lam_tau,
        "fold_grid_summary": fold_grid_parsed,
        "fold_min_delta_lpips_clean": float(f_min_dcln),
        "fold_max_recovery_all_damaged": float(f_max_rec),
        "checkpoints": [dict(c) for c in ckpts],
    }


def _validate_loso_result_for_reuse(
    loso_json_path: Path,
    *,
    out_dir: Path,
    expected_prov: Mapping[str, Any],
    pool_name: str,
    allow_fallback: bool,
    cal32_rows: Sequence[Mapping[str, Any]],
    oracle_mod: Any,
    context: str,
) -> Dict[str, Any]:
    """WF29 Rev 4 (QA-1): fail-closed validator for reusing stage1_loso_c3.json on --stage full --resume."""
    try:
        with loso_json_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception as exc:
        raise ValueError(f"{context}: gagal membaca '{loso_json_path}': {exc}") from exc
    if not isinstance(data, Mapping):
        raise ValueError(f"{context}: '{loso_json_path}' bukan objek JSON valid.")

    _validate_loso_common_provenance(data, expected_prov, context=context)

    if str(data.get("pool_name", "")) != str(pool_name):
        raise ValueError(f"{context}: pool_name mismatch ({data.get('pool_name')!r} != {pool_name!r}).")

    lam_list = [float(x) for x in expected_prov["lambda_clean_grid"]]
    tau_list = [float(x) for x in expected_prov["tau_grid"]]
    expected_grid_keys = {f"lam={lf}|tau={tf}" for lf in lam_list for tf in tau_list}

    status = str(data.get("status", ""))
    # Claude1/Veren M1: fail-closed reject reusing HOLD stage1_loso_c3.json so stale HOLD cannot stick on full --resume
    if status == "HOLD" or data.get("aborted_hold") is True:
        raise ValueError(
            f"{context}: menolak reuse artefak LOSO berstatus HOLD (status={status!r}, aborted_hold={data.get('aborted_hold')!r}) (M1)."
        )

    # Blocker QA-1: determine expected active folds, require exact completed_folds, non-null oof_per_series,
    # validate ALL fold artifacts on disk, recompute full oof_grid from validated fold records, and re-verify selection!
    active_folds: List[Tuple[int, str, List[str]]] = []
    for f_idx, val_ser in enumerate(DEV_CAL_SERIES):
        f_val_rows = [
            r for r in cal32_rows
            if str(r.get("Series_Group_ID", r.get("series", ""))).upper() == val_ser
        ]
        if not f_val_rows:
            if not bool(expected_prov["dry_run_mock"]):
                raise ValueError(f"{context}: seri {val_ser} tidak memiliki baris val pada cal32 non-mock (QA-1).")
            continue
        exp_cids_f = sorted(
            {
                str(r.get("clip_id", r.get("Clip_ID", ""))).strip()
                for r in f_val_rows
                if str(r.get("clip_id", r.get("Clip_ID", ""))).strip()
            }
        )
        active_folds.append((f_idx, val_ser, exp_cids_f))

    expected_completed_folds = [fi for fi, _, _ in active_folds]
    if (not bool(expected_prov["dry_run_mock"])) and (expected_completed_folds != [0, 1, 2, 3]):
        raise ValueError(f"{context}: fold aktif non-mock wajib [0, 1, 2, 3], ditemukan {expected_completed_folds} (QA-1).")

    got_completed = data.get("completed_folds")
    if (
        (not isinstance(got_completed, list))
        or any(isinstance(x, bool) or (not isinstance(x, int)) for x in got_completed)
        or ([int(x) for x in got_completed] != expected_completed_folds)
    ):
        raise ValueError(
            f"{context}: completed_folds wajib tepat {expected_completed_folds}, ditemukan {got_completed!r} (QA-1)."
        )

    expected_series_set = {ser for _, ser, _ in active_folds}
    per_ser = data.get("oof_per_series")
    if (not isinstance(per_ser, Mapping)) or (set(per_ser.keys()) != expected_series_set):
        raise ValueError(
            f"{context}: oof_per_series wajib mencakup {sorted(expected_series_set)}, "
            f"ditemukan {sorted(per_ser.keys()) if isinstance(per_ser, Mapping) else type(per_ser).__name__} (QA-1)."
        )
    for ser in expected_series_set:
        if (not isinstance(per_ser.get(ser), Mapping)) or (len(per_ser[ser]) == 0):
            raise ValueError(f"{context}: oof_per_series[{ser!r}] kosong atau bukan mapping valid (QA-1).")

    oof_base_all: List[Dict[str, Any]] = []
    oof_lam_tau_all: Dict[float, Dict[float, List[Dict[str, Any]]]] = {
        lf: {tf: [] for tf in tau_list} for lf in lam_list
    }
    validated_fold_grids: Dict[str, Dict[Tuple[float, float], Dict[str, Any]]] = {}
    expected_all_cids: set[str] = set()
    for f_idx, val_ser, exp_cids_f in active_folds:
        fold_p = _loso_fold_json_path(out_dir, pool_name, f_idx)
        if not fold_p.is_file():
            raise ValueError(f"{context}: artefak fold wajib '{fold_p}' tidak ditemukan di disk (QA-1).")
        loaded_f = _validate_and_load_loso_fold_artifact(
            fold_p,
            out_dir=out_dir,
            expected_prov=expected_prov,
            pool_name=pool_name,
            fold_idx=f_idx,
            val_series=val_ser,
            expected_val_clip_ids=exp_cids_f,
            oracle_mod=oracle_mod,
            context=f"{context} -> fold{f_idx} ({fold_p.name})",
        )
        oof_base_all.extend(loaded_f["base_records"])
        for lf in lam_list:
            for tf in tau_list:
                oof_lam_tau_all[lf][tf].extend(loaded_f["per_lam_tau_records"][lf][tf])
        validated_fold_grids[val_ser] = loaded_f["fold_grid_summary"]
        expected_all_cids.update(exp_cids_f)

    actual_unique_cids = {str(r.get("clip_id", "")).strip() for r in oof_base_all if str(r.get("clip_id", "")).strip()}
    if actual_unique_cids != expected_all_cids:
        raise ValueError(
            f"{context}: gabungan clip_id aktual dari artefak fold tidak cocok dengan cal32 "
            f"({len(actual_unique_cids)} vs {len(expected_all_cids)}) (QA-1)."
        )
    n_clips = data.get("n_oof_unique_clips")
    if isinstance(n_clips, bool) or (not isinstance(n_clips, int)) or (n_clips != len(actual_unique_cids)):
        raise ValueError(
            f"{context}: n_oof_unique_clips mismatch ({n_clips!r} != {len(actual_unique_cids)}) (QA-1)."
        )
    if (not bool(expected_prov["dry_run_mock"])) and (len(actual_unique_cids) != 32):
        raise ValueError(f"{context}: non-mock wajib 32 klip unik aktual, ditemukan {len(actual_unique_cids)} (QA-1).")

    oof_grid = data.get("oof_grid")
    if (not isinstance(oof_grid, Mapping)) or (set(oof_grid.keys()) != expected_grid_keys):
        raise ValueError(f"{context}: oof_grid hilang atau key grid tidak cocok.")

    b_boot = int(expected_prov["bootstrap_b"])
    b_seed = int(expected_prov["seed"])
    recomputed_oof_grid: Dict[Tuple[float, float], Dict[str, Any]] = {}
    for lf in lam_list:
        for tf in tau_list:
            gk = f"lam={lf}|tau={tf}"
            recomp = oracle_mod.aggregate_variant_metrics_v4(
                oof_lam_tau_all[lf][tf],
                base_records=oof_base_all,
                n_bootstrap=b_boot,
                seed=b_seed,
            )
            _assert_summary_matches_recomputed(oof_grid[gk], recomp, context=f"{context} oof_grid[{gk}] (QA-1)")
            recomputed_oof_grid[(lf, tf)] = recomp

    recheck = select_best_oof_config(recomputed_oof_grid, allow_fallback=allow_fallback)
    if str(data.get("status", "")) != str(recheck["status"]):
        raise ValueError(f"{context}: status mismatch vs select_best_oof_config ({data.get('status')!r} != {recheck['status']!r}).")
    for bk in ("passed_stop_gate", "valid", "is_fallback"):
        if (type(data.get(bk)) is not bool) or (data.get(bk) is not recheck[bk]):
            raise ValueError(f"{context}: {bk} mismatch ({data.get(bk)!r} != {recheck[bk]!r}).")
    ab_h = data.get("aborted_hold")
    if (type(ab_h) is not bool) or (ab_h is not (recheck["status"] == "HOLD")):
        raise ValueError(f"{context}: aborted_hold mismatch ({ab_h!r}).")

    for sk in ("selected_lambda_clean", "selected_tau"):
        dv = data.get(sk)
        rv = recheck.get(sk)
        if rv is None:
            if dv is not None:
                raise ValueError(f"{context}: {sk} wajib None, ditemukan {dv!r}.")
        else:
            if (not _is_finite_number(dv)) or (abs(float(dv) - float(rv)) > 1e-12):
                raise ValueError(f"{context}: {sk} mismatch ({dv!r} != {rv!r}).")

    # Minor #671 / M4: verify selected_summary matches recheck["selected_summary"]
    exp_sel_sum = recheck.get("selected_summary")
    got_sel_sum = data.get("selected_summary")
    if exp_sel_sum is None:
        if got_sel_sum is not None:
            raise ValueError(f"{context}: selected_summary wajib None, ditemukan {got_sel_sum!r} (#671/M4).")
    else:
        _assert_summary_matches_recomputed(got_sel_sum, exp_sel_sum, context=f"{context} selected_summary (#671/M4)")

    # Verify oof_per_series consistency against each validated fold's fold_grid_summary & build canonical payload
    sel_lam = recheck.get("selected_lambda_clean")
    sel_tau = recheck.get("selected_tau")
    canonical_oof_per_series: Dict[str, Any] = {}
    for ser in expected_series_set:
        f_cfg_map = validated_fold_grids[ser]
        if sel_lam is not None and sel_tau is not None and (float(sel_lam), float(sel_tau)) in f_cfg_map:
            _assert_summary_matches_recomputed(
                per_ser[ser],
                f_cfg_map[(float(sel_lam), float(sel_tau))],
                context=f"{context} oof_per_series[{ser}] (QA-1)",
            )
            canonical_oof_per_series[ser] = dict(f_cfg_map[(float(sel_lam), float(sel_tau))])
        else:
            ser_map = per_ser[ser]
            if (not isinstance(ser_map, Mapping)) or (set(ser_map.keys()) != expected_grid_keys):
                raise ValueError(f"{context}: oof_per_series[{ser}] key grid tidak cocok (QA-1).")
            canonical_ser_map: Dict[str, Any] = {}
            for lf in lam_list:
                for tf in tau_list:
                    gk = f"lam={lf}|tau={tf}"
                    _assert_summary_matches_recomputed(
                        ser_map[gk],
                        f_cfg_map[(lf, tf)],
                        context=f"{context} oof_per_series[{ser}][{gk}] (QA-1)",
                    )
                    canonical_ser_map[gk] = dict(f_cfg_map[(lf, tf)])
            canonical_oof_per_series[ser] = canonical_ser_map

    # Minor #671 / Claude1 M4 / Veren M4: return canonical rebuilt payload so spoofed CI95/report fields cannot pass through!
    canonical_out: Dict[str, Any] = {
        **dict(expected_prov),
        "pool_name": str(pool_name),
        **recheck,
        "oof_grid": {f"lam={k[0]}|tau={k[1]}": v for k, v in recomputed_oof_grid.items()},
        "oof_per_series": canonical_oof_per_series,
        "completed_folds": list(expected_completed_folds),
        "n_oof_unique_clips": len(actual_unique_cids),
        "aborted_hold": (recheck["status"] == "HOLD"),
    }
    return canonical_out


def _assert_hold24_not_already_opened(out_dir: Path) -> None:
    """Blocker Claude1 B1 / Veren B2 / Codex #614: reject re-opening hold24 without falsely blocking full after loso."""
    sentinel = out_dir / "hold24_opened.json"
    if sentinel.is_file():
        raise ValueError(
            f"Guard sekali-buka hold24: sentinel '{sentinel}' sudah ada. "
            "Dilarang mengevaluasi ulang hold24 pada folder yang sama (fail-closed)."
        )
    summary_p = out_dir / "stage_b_summary.json"
    if summary_p.is_file():
        try:
            with summary_p.open("r", encoding="utf-8") as fh:
                existing = json.load(fh)
        except Exception as exc:
            raise ValueError(f"stage_b_summary.json eksisting rusak di '{summary_p}'.") from exc
        if isinstance(existing, Mapping):
            h24 = existing.get("hold24_summaries")
            if isinstance(h24, Mapping) and len(h24) > 0:
                raise ValueError(
                    f"Guard sekali-buka hold24: '{summary_p}' sudah memuat hasil evaluasi hold24. "
                    "Dilarang membuka hold24 kedua kalinya (fail-closed)."
                )


def _create_hold24_opened_sentinel_exclusive(out_dir: Path, payload: Mapping[str, Any]) -> Path:
    """Atomically create hold24_opened.json with O_CREAT|O_EXCL right before the first hold24 access."""
    sentinel = Path(out_dir) / "hold24_opened.json"
    sentinel.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_sanitize_for_json(payload), indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    try:
        fd = os.open(str(sentinel), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise ValueError(
            f"Guard sekali-buka hold24: sentinel '{sentinel}' sudah ada (exclusive lock fail-closed)."
        ) from exc
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
    except Exception:
        raise
    return sentinel


def _prevalidate_hold24_checkpoints_and_meta(
    c3_ckpt: Path,
    c5_ckpt: Path,
    meta_path: Path,
    *,
    expected_code_sha256: Mapping[str, str],
    expected_dev56_sha256: str,
    expected_dry_run_mock: bool,
    allowed_tau_grid: Sequence[float],
    verify_torch_payload: bool = True,
    selector_mod: Optional[Any] = None,
    expected_flownet_sha256: Optional[str] = None,
    expected_cuda_determinism: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Blocker #615/#623/#632/#633: strictly validate BOTH C3/C5 checkpoints (dtype, finite post-load, flownet_sha256) & meta BEFORE sentinel."""
    if not meta_path.is_file():
        raise FileNotFoundError(f"stage2_refit_meta.json tidak ditemukan: {meta_path}")
    if not c3_ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint C3 tidak ditemukan: {c3_ckpt}")
    if not c5_ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint C5 tidak ditemukan: {c5_ckpt}")

    with meta_path.open("r", encoding="utf-8") as fh:
        meta = json.load(fh)
    if not isinstance(meta, Mapping):
        raise ValueError(f"stage2_refit_meta.json bukan objek JSON: {meta_path}")

    if str(meta.get("plan_digest_locked", "")) != PLAN_DIGEST_LOCKED:
        raise ValueError(f"plan_digest_locked pada stage2_refit_meta.json tidak cocok: {meta.get('plan_digest_locked')!r}")
    if dict(meta.get("code_sha256", {})) != dict(expected_code_sha256):
        raise ValueError("code_sha256 pada stage2_refit_meta.json tidak cocok dengan kode saat ini.")
    if bool(meta.get("dry_run_mock", not expected_dry_run_mock)) != bool(expected_dry_run_mock):
        raise ValueError(
            f"dry_run_mock pada stage2_refit_meta.json tidak cocok ({meta.get('dry_run_mock')} vs {expected_dry_run_mock})."
        )
    if str(meta.get("dev56_manifest_sha256", "")) != str(expected_dev56_sha256):
        raise ValueError("dev56_manifest_sha256 pada stage2_refit_meta.json tidak cocok.")
    if expected_flownet_sha256 is not None:
        if str(meta.get("flownet_sha256", "")) != str(expected_flownet_sha256):
            raise ValueError(
                f"flownet_sha256 pada stage2_refit_meta.json tidak cocok "
                f"({meta.get('flownet_sha256')!r} != {expected_flownet_sha256!r}) (#633)."
            )
    if expected_cuda_determinism is not None:
        _validate_cuda_determinism_metadata(
            meta.get("cuda_determinism"),
            expected_cuda_determinism,
            context="stage2_refit_meta.json",
        )
    _validate_selector_arch_metadata(meta, context="stage2_refit_meta.json")
    if (not bool(expected_dry_run_mock)) and isinstance(expected_cuda_determinism, Mapping) and (expected_cuda_determinism.get("device_type") == "cuda"):
        ev2_meta = meta.get("eval_2clip_peak_vram_mib")
        if (not _is_finite_number(ev2_meta)) or (float(ev2_meta) <= 0.0):
            raise ValueError(
                f"stage2_refit_meta.json: eval_2clip_peak_vram_mib wajib finite > 0 pada non-mock CUDA, ditemukan {ev2_meta!r} (WF28)."
            )

    for tkey in ("tau_c3", "tau_c5"):
        tv = meta.get(tkey)
        if not _is_finite_number(tv):
            raise ValueError(f"{tkey} pada stage2_refit_meta.json tidak finite: {tv!r}")
        tf = float(tv)
        if not any(abs(tf - float(g)) <= 1e-9 for g in allowed_tau_grid):
            raise ValueError(f"{tkey}={tf} di luar tau_grid {tuple(allowed_tau_grid)}.")

    actual_c3_sha = _sha256_file(c3_ckpt)
    actual_c5_sha = _sha256_file(c5_ckpt)
    if str(meta.get("c3_ckpt_sha256", "")) != actual_c3_sha:
        raise ValueError("SHA-256 checkpoint C3 tidak cocok dengan stage2_refit_meta.json.")
    if str(meta.get("c5_ckpt_sha256", "")) != actual_c5_sha:
        raise ValueError("SHA-256 checkpoint C5 tidak cocok dengan stage2_refit_meta.json.")

    if verify_torch_payload:
        import torch

        sm_local = selector_mod
        if sm_local is None or (not hasattr(sm_local, "build_mhss_selector")):
            _ensure_repo_paths()
            sm_local = importlib.import_module("scripts.stage_b_mhss.selector_and_loss")

        for expected_pool, ckpt_p in (("C3", c3_ckpt), ("C5", c5_ckpt)):
            payload = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
            if not isinstance(payload, Mapping):
                raise ValueError(f"Payload checkpoint {ckpt_p.name} tidak valid.")
            if str(payload.get("plan_digest_locked", "")) != PLAN_DIGEST_LOCKED:
                raise ValueError(f"plan_digest_locked checkpoint {ckpt_p.name} tidak cocok.")
            if dict(payload.get("code_sha256", {})) != dict(expected_code_sha256):
                raise ValueError(f"code_sha256 checkpoint {ckpt_p.name} tidak cocok.")
            if str(payload.get("pool_name", "")) != expected_pool:
                raise ValueError(
                    f"pool_name checkpoint {ckpt_p.name} tertukar: ditemukan {payload.get('pool_name')!r}, wajib {expected_pool!r}."
                )
            if bool(payload.get("dry_run_mock", not expected_dry_run_mock)) != bool(expected_dry_run_mock):
                raise ValueError(
                    f"dry_run_mock checkpoint {ckpt_p.name} tidak cocok ({payload.get('dry_run_mock')} vs {expected_dry_run_mock})."
                )
            if expected_flownet_sha256 is not None:
                if str(payload.get("flownet_sha256", "")) != str(expected_flownet_sha256):
                    raise ValueError(
                        f"flownet_sha256 checkpoint {ckpt_p.name} tidak cocok "
                        f"({payload.get('flownet_sha256')!r} != {expected_flownet_sha256!r}) (#633)."
                    )
            if expected_cuda_determinism is not None:
                _validate_cuda_determinism_metadata(
                    payload.get("cuda_determinism"),
                    expected_cuda_determinism,
                    context=f"Checkpoint {ckpt_p.name}",
                )
            _validate_selector_arch_metadata(payload, context=f"Checkpoint {ckpt_p.name}")
            tmp_model = sm_local.build_mhss_selector(bias_g=float(payload.get("bias_g", BIAS_G_PRIMARY)))
            try:
                _strict_load_selector_state_dict(tmp_model, payload.get("model_state_dict"), ckpt_name=ckpt_p.name)
            finally:
                del tmp_model

    return {
        "meta": dict(meta),
        "c3_ckpt_sha256": actual_c3_sha,
        "c5_ckpt_sha256": actual_c5_sha,
    }


# --------------------------------------------------------------------------- Seleksi OOF & Mesin Putusan Tahap B


def _parse_cfg_key(key: Any) -> Tuple[float, float]:
    if isinstance(key, (tuple, list)) and len(key) == 2:
        return (float(key[0]), float(key[1]))
    if isinstance(key, str):
        parts = key.replace("lam=", "").replace("tau=", "").replace("|", ",").split(",")
        if len(parts) == 2:
            return (float(parts[0].strip()), float(parts[1].strip()))
    raise ValueError(f"Kunci konfigurasi OOF tidak valid (harus (lambda_clean, tau)): {key!r}")


def select_best_oof_config(
    oof_grid_summaries: Mapping[Any, Mapping[str, Any]],
    *,
    allow_fallback: bool = False,
    stop_gate_rec_min: float = STOP_GATE_LOSO_REC_MIN,
) -> Dict[str, Any]:
    """Select best (lambda_clean, tau) on 32-clip OOF aggregate."""
    if not oof_grid_summaries:
        return {
            "status": "HOLD",
            "valid": False,
            "passed_stop_gate": False,
            "is_fallback": False,
            "selected_lambda_clean": None,
            "selected_tau": None,
            "selected_summary": None,
            "hold_reasons": ["empty_oof_grid"],
        }

    entries: List[Tuple[float, float, Mapping[str, Any]]] = []
    hold_reasons: List[str] = []
    for raw_k, summ in oof_grid_summaries.items():
        lam, tau = _parse_cfg_key(raw_k)
        if not isinstance(summ, Mapping):
            hold_reasons.append(f"invalid_summary_type:lam={lam},tau={tau}")
            continue
        rec = summ.get("recovery_all_damaged")
        dcln = summ.get("delta_lpips_clean")
        any_nf_bad = summ.get("any_raw_nonfinite") is not False
        dec_bad = summ.get("decisive_valid") is not True
        non_reg = summ.get("non_regression_vs_base")
        nr_invalid = (
            (not isinstance(non_reg, Mapping))
            or (non_reg.get("any_invalid") is not False)
            or (type(non_reg.get("passed")) is not bool)
        )
        if any_nf_bad or dec_bad or nr_invalid or (not _is_finite_number(rec)) or (not _is_finite_number(dcln)):
            hold_reasons.append(f"nonfinite_or_invalid_oof:lam={lam},tau={tau}")
        entries.append((lam, tau, summ))

    if hold_reasons:
        return {
            "status": "HOLD",
            "valid": False,
            "passed_stop_gate": False,
            "is_fallback": False,
            "selected_lambda_clean": None,
            "selected_tau": None,
            "selected_summary": None,
            "hold_reasons": hold_reasons,
        }

    safe_entries: List[Tuple[float, float, Mapping[str, Any]]] = []
    for lam, tau, summ in entries:
        dcln = float(summ["delta_lpips_clean"])
        nr_pass = summ["non_regression_vs_base"].get("passed") is True
        if (dcln <= float(CLEAN_LPIPS_MAX)) and nr_pass:
            safe_entries.append((lam, tau, summ))

    if safe_entries:
        safe_entries.sort(
            key=lambda x: (
                -float(x[2]["recovery_all_damaged"]),
                float(x[2]["delta_lpips_clean"]),
                -float(x[0]),
                -float(x[1]),
            )
        )
        best_lam, best_tau, best_summ = safe_entries[0]
        best_rec = float(best_summ["recovery_all_damaged"])
        if (not allow_fallback) and (best_rec < float(stop_gate_rec_min)):
            return {
                "status": "STOP_LOSO_GATE",
                "valid": True,
                "passed_stop_gate": False,
                "is_fallback": False,
                "selected_lambda_clean": best_lam,
                "selected_tau": best_tau,
                "selected_summary": dict(best_summ),
                "hold_reasons": [],
                "reason": (
                    f"Best safe OOF recovery ({best_rec:.4f}) < stop_gate_rec_min ({stop_gate_rec_min:.4f})."
                ),
            }
        return {
            "status": "PASS_LOSO_GATE" if not allow_fallback else "PASS_SAFE",
            "valid": True,
            "passed_stop_gate": True,
            "is_fallback": False,
            "selected_lambda_clean": best_lam,
            "selected_tau": best_tau,
            "selected_summary": dict(best_summ),
            "hold_reasons": [],
            "reason": f"Selected safe OOF config lam={best_lam}, tau={best_tau} (rec={best_rec:.4f}).",
        }

    if not allow_fallback:
        return {
            "status": "STOP_LOSO_GATE",
            "valid": True,
            "passed_stop_gate": False,
            "is_fallback": False,
            "selected_lambda_clean": None,
            "selected_tau": None,
            "selected_summary": None,
            "hold_reasons": [],
            "reason": "0 konfigurasi OOF lolos syarat keamanan (Δclean <= +0.001 & non-regresi).",
        }

    entries.sort(
        key=lambda x: (
            float(x[2]["delta_lpips_clean"]),
            -float(x[2]["recovery_all_damaged"]),
            -float(x[0]),
            -float(x[1]),
        )
    )
    fb_lam, fb_tau, fb_summ = entries[0]
    return {
        "status": "FALLBACK_UNSAFE_OOF",
        "valid": True,
        "passed_stop_gate": True,
        "is_fallback": True,
        "selected_lambda_clean": fb_lam,
        "selected_tau": fb_tau,
        "selected_summary": dict(fb_summ),
        "hold_reasons": [],
        "reason": (
            f"Semua konfigurasi OOF C5 gagal keamanan; fallback deterministik lam={fb_lam}, tau={fb_tau} "
            f"(Δclean={float(fb_summ['delta_lpips_clean']):.5f}, rec={float(fb_summ['recovery_all_damaged']):.4f})."
        ),
    }


def evaluate_stage_b_decision(
    *,
    base_summary: Mapping[str, Any],
    c3_summary: Mapping[str, Any],
    c5_summary: Optional[Mapping[str, Any]] = None,
    c3_records: Optional[Sequence[Mapping[str, Any]]] = None,
    c5_records: Optional[Sequence[Mapping[str, Any]]] = None,
    c3_minus_c5_ci: Optional[Mapping[str, Any]] = None,
    c5_is_fallback: bool = False,
    split_or_fingerprint_valid: bool = True,
    warmup_zero_px_aborted: bool = False,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_SEED,
    oracle_ceiling_recovery: float = ORACLE_C3_C4B_CEILING_HOLD24,
    paired_ratio_ci_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Strictly mutually exclusive Stage B decision table: HOLD -> GO -> PIVOT -> STOP."""
    hold_reasons: List[str] = []
    if not bool(split_or_fingerprint_valid):
        hold_reasons.append("split_or_fingerprint_invalid")
    if bool(warmup_zero_px_aborted):
        hold_reasons.append("zero_supervised_pixels_in_warmup")

    for lbl, summ in (("base_s10", base_summary), ("C3_learned", c3_summary)):
        if not isinstance(summ, Mapping):
            hold_reasons.append(f"missing_summary:{lbl}")
            continue
        if (summ.get("any_raw_nonfinite") is not False) or (summ.get("decisive_valid") is not True):
            hold_reasons.append(f"nonfinite_or_invalid:{lbl}")

    if c5_summary is not None:
        if not isinstance(c5_summary, Mapping):
            hold_reasons.append("missing_summary:C5_learned")
        elif (c5_summary.get("any_raw_nonfinite") is not False) or (c5_summary.get("decisive_valid") is not True):
            hold_reasons.append("nonfinite_or_invalid:C5_learned")

    paired_ci = dict(c3_minus_c5_ci) if isinstance(c3_minus_c5_ci, Mapping) else None
    if paired_ci is None and c3_records is not None and c5_records is not None:
        if paired_ratio_ci_fn is None:
            oracle_m = importlib.import_module("scripts.precheck_v4.oracle_and_stats")
            paired_ratio_ci_fn = oracle_m.compute_paired_clip_ratio_diff_ci95
        paired_ci = paired_ratio_ci_fn(
            c3_records,
            c5_records,
            "n_recovered_damaged",
            "n_damaged",
            n_bootstrap=int(n_bootstrap),
            seed=int(seed),
        )

    # Blocker #616: strict CI validation (finite mean/lo/hi AND lo <= hi)
    if paired_ci is not None and (not _is_valid_ci(paired_ci)):
        hold_reasons.append("invalid_c3_minus_c5_paired_ci")

    rec = c3_summary.get("recovery_all_damaged") if isinstance(c3_summary, Mapping) else None
    dcln = c3_summary.get("delta_lpips_clean") if isinstance(c3_summary, Mapping) else None
    non_reg = c3_summary.get("non_regression_vs_base") if isinstance(c3_summary, Mapping) else None
    fm_ci = c3_summary.get("net_flow_miss_ci95") if isinstance(c3_summary, Mapping) else None
    rec_ci = c3_summary.get("recovery_ci95") if isinstance(c3_summary, Mapping) else None

    if not _is_finite_number(rec):
        hold_reasons.append("nonfinite_c3_recovery")
    if not _is_finite_number(dcln):
        hold_reasons.append("nonfinite_c3_delta_clean")
    if (
        (not isinstance(non_reg, Mapping))
        or (non_reg.get("any_invalid") is not False)
        or (type(non_reg.get("passed")) is not bool)
    ):
        hold_reasons.append("invalid_c3_non_regression")
    if not _is_valid_ci(fm_ci):
        hold_reasons.append("invalid_c3_net_flow_miss_ci95")
    if rec_ci is not None and (not _is_valid_ci(rec_ci)):
        hold_reasons.append("invalid_c3_recovery_ci95")

    if hold_reasons:
        return {
            "verdict": "HOLD",
            "reason": f"Fail-closed HOLD: {', '.join(hold_reasons)}",
            "hold_reasons": hold_reasons,
            "dual_scale_claim_status": "HOLD_INVALID",
            "c5_is_fallback": bool(c5_is_fallback),
            "c3_minus_c5_ci": paired_ci,
            "pct_of_oracle_ceiling": float("nan"),
            "gates": {},
        }

    rec_f = float(rec)
    dcln_f = float(dcln)
    nr_passed = non_reg["passed"] is True
    fm_ci_lo = float(fm_ci["ci95_lo"])
    safety_passed = bool((dcln_f <= float(CLEAN_LPIPS_MAX)) and nr_passed)
    pct_oracle = float((rec_f / float(oracle_ceiling_recovery)) * 100.0) if oracle_ceiling_recovery > 0 else float("nan")

    if bool(c5_is_fallback):
        claim_status = "C5_FALLBACK_NO_SOLO_DUAL_SCALE_CLAIM"
    elif paired_ci is not None and float(paired_ci["ci95_lo"]) > 0.0:
        claim_status = "DUAL_SCALE_SUPPORTED"
    elif paired_ci is not None and float(paired_ci["ci95_hi"]) < 0.0:
        claim_status = "C5_SUPERIOR_REVIEW_BRANCH"
    else:
        claim_status = "MULTI_HYPOTHESIS_ONLY_DUAL_SCALE_UNPROVEN"

    gates = {
        "safety_clean_ok": bool(dcln_f <= float(CLEAN_LPIPS_MAX)),
        "safety_non_reg_ok": nr_passed,
        "safety_passed": safety_passed,
        "rec_ge_10pct": bool(rec_f >= STAGE_B_GO_REC_MIN),
        "rec_in_3_to_10pct": bool(STAGE_B_PIVOT_REC_MIN <= rec_f < STAGE_B_GO_REC_MIN),
        "net_fm_ci_lo_gt_0": bool(fm_ci_lo > 0.0),
    }

    if safety_passed and (rec_f >= STAGE_B_GO_REC_MIN):
        verdict = "GO"
        reason = (
            f"GO ke pilot joint fine-tuning: Rec={rec_f*100:.2f}% >= 10%, "
            f"Δclean={dcln_f:.5f} <= +0.001, Non-Reg PASS."
        )
    elif safety_passed and (STAGE_B_PIVOT_REC_MIN <= rec_f < STAGE_B_GO_REC_MIN) and (fm_ci_lo > 0.0):
        verdict = "PIVOT"
        reason = (
            f"PIVOT ke tepat 1 G1 singkat: Rec={rec_f*100:.2f}% di [3%,10%), "
            f"CI95_lo(net_fm)={fm_ci_lo:.4f} > 0, keamanan PASS."
        )
    else:
        verdict = "STOP"
        reason = (
            f"STOP (alihkan ke D_onesided oklusi satu sisi): Rec={rec_f*100:.2f}%, "
            f"Δclean={dcln_f:.5f}, Non-Reg={nr_passed}, CI95_lo(net_fm)={fm_ci_lo:.4f}."
        )

    return {
        "verdict": verdict,
        "reason": reason,
        "hold_reasons": [],
        "dual_scale_claim_status": claim_status,
        "c5_is_fallback": bool(c5_is_fallback),
        "c3_minus_c5_ci": paired_ci,
        "pct_of_oracle_ceiling": pct_oracle,
        "gates": gates,
    }


# --------------------------------------------------------------------------- Crop Geometry & Feature Call Helper


def _extract_crop_geometry_from_items(
    items: Sequence[Mapping[str, Any]],
    *,
    sample_h: int,
    sample_w: int,
    offset_y: int = 0,
    offset_x: int = 0,
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    origins: List[Tuple[int, int]] = []
    full_hws: List[Tuple[int, int]] = []
    for it in items:
        meta = it.get("meta", {}) if isinstance(it, Mapping) else {}
        y0 = int(meta.get("y0", 0)) + int(offset_y)
        x0 = int(meta.get("x0", 0)) + int(offset_x)
        fh = int(meta.get("full_h", y0 + sample_h))
        fw = int(meta.get("full_w", x0 + sample_w))
        origins.append((y0, x0))
        full_hws.append((fh, fw))
    return origins, full_hws


def _call_build_features_compat(
    selector_mod: Any,
    inputs_dict: Mapping[str, Any],
    *,
    pool_name: str,
    device: str,
    crop_origin_yx: Optional[Any] = None,
    full_frame_hw: Optional[Any] = None,
) -> Tuple[Any, Any, Any]:
    fn = selector_mod.build_zero_gt_selector_features
    sig = inspect.signature(fn).parameters
    kwargs: Dict[str, Any] = {"pool_name": pool_name, "device": device}
    if "crop_origin_yx" in sig and crop_origin_yx is not None:
        kwargs["crop_origin_yx"] = crop_origin_yx
    if "full_frame_hw" in sig and full_frame_hw is not None:
        kwargs["full_frame_hw"] = full_frame_hw
    return fn(inputs_dict, **kwargs)


def _call_compute_losses_compat(
    selector_mod: Any,
    out: Any,
    base_t: Any,
    sup_dev: Any,
    *,
    pool_name: str,
    lpips_spatial_tensor_fn: Any,
    lambda_clean: float,
    warmup_p_only: bool,
    margin_px: int,
) -> Dict[str, Any]:
    """Claude1 M3 (WF29 Rev 2): forward explicit aux_gate_bce_w_pos/neg when supported by selector_mod."""
    fn = selector_mod.compute_stage_b_losses
    sig = inspect.signature(fn).parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.values())
    kwargs: Dict[str, Any] = {
        "pool_name": pool_name,
        "lpips_spatial_tensor_fn": lpips_spatial_tensor_fn,
        "lambda_clean": float(lambda_clean),
        "warmup_p_only": bool(warmup_p_only),
        "margin_px": int(margin_px),
    }
    if has_var_kw or ("aux_gate_bce_w_pos" in sig):
        kwargs["aux_gate_bce_w_pos"] = float(AUX_GATE_BCE_W_POS)
    if has_var_kw or ("aux_gate_bce_w_neg" in sig):
        kwargs["aux_gate_bce_w_neg"] = float(AUX_GATE_BCE_W_NEG)
    return fn(out, base_t, sup_dev, **kwargs)


# --------------------------------------------------------------------------- Training & Inference Engine (Lazy Torch)


def _collate_cache_items(
    items: Sequence[Mapping[str, Any]],
    *,
    include_supervision: bool = True,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    import torch

    def _stack_dict(dicts: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        keys = list(dicts[0].keys())
        out: Dict[str, Any] = {}
        for k in keys:
            arrs = [np.asarray(d[k]) for d in dicts]
            stacked = np.stack(arrs, axis=0)
            if stacked.ndim == 4 and stacked.shape[-1] == 3:
                stacked = np.transpose(stacked, (0, 3, 1, 2))
            out[k] = torch.from_numpy(np.ascontiguousarray(stacked))
        return out

    inp_batch = _stack_dict([it["inputs"] for it in items])
    sup_batch = _stack_dict([it["supervision"] for it in items]) if include_supervision else None
    return inp_batch, sup_batch


def _try_single_vram_bench_attempt(
    cache_items: Sequence[Mapping[str, Any]],
    *,
    selector_mod: Any,
    device: str,
    dry_run_mock: bool,
    bias_g: float,
    mb: int,
    accum: int,
    csz: int,
    n_steps: int,
    seed: int,
) -> Dict[str, Any]:
    """Blocker #628/#631/#634 / Claude1 M1 / Veren M3: isolated scope, actual opt-step post-hook, unscale+clip, non-finite catch."""
    import torch

    hook_handle = None
    actual_opt_steps = [0]
    amp_skipped_steps = 0
    attempts_run = 0
    try:
        if str(device).lower().startswith("cuda") and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(int(seed))
        model = selector_mod.build_mhss_selector(bias_g=float(bias_g)).to(device)
        model.train()
        lpips_fn = selector_mod.build_differentiable_lpips_spatial_fn(device=device, dry_run_mock=dry_run_mock)
        opt = torch.optim.AdamW(model.parameters(), lr=DEFAULT_LR, weight_decay=1e-4)
        use_amp = str(device).lower().startswith("cuda") and torch.cuda.is_available()
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if hasattr(torch, "amp") else None

        def _on_opt_step(_optimizer: Any, _args: Any, _kwargs: Any) -> None:
            actual_opt_steps[0] += 1

        hook_handle = opt.register_step_post_hook(_on_opt_step)

        t0 = time.perf_counter()
        n_items = len(cache_items)
        max_attempts = max(int(n_steps) * 2, int(n_steps) + 20)
        for attempt_i in range(max_attempts):
            if actual_opt_steps[0] >= int(n_steps):
                break
            attempts_run = attempt_i + 1
            opt.zero_grad(set_to_none=True)
            for acc_i in range(int(accum)):
                batch_items = [
                    cache_items[((attempt_i * int(accum) + acc_i) * int(mb) + j) % n_items]
                    for j in range(int(mb))
                ]
                inp_b, sup_b = _collate_cache_items(batch_items, include_supervision=True)
                sample_h = int(inp_b["base_s10"].shape[-2])
                off = _compute_even_center_crop_offset(sample_h, csz, context="bench_100_step")
                if csz < sample_h:
                    inp_b = {k: v[..., off : off + csz, off : off + csz] for k, v in inp_b.items()}
                    sup_b = {k: v[..., off : off + csz, off : off + csz] for k, v in sup_b.items()}  # type: ignore[union-attr]

                origins, full_hws = _extract_crop_geometry_from_items(
                    batch_items,
                    sample_h=int(inp_b["base_s10"].shape[-2]),
                    sample_w=int(inp_b["base_s10"].shape[-1]),
                    offset_y=off,
                    offset_x=off,
                )
                feats, base_t, src_t = _call_build_features_compat(
                    selector_mod,
                    inp_b,
                    pool_name="C3",
                    device=device,
                    crop_origin_yx=origins,
                    full_frame_hw=full_hws,
                )
                sup_dev = {k: v.to(device) for k, v in sup_b.items()}  # type: ignore[union-attr]
                margin_px = min(32, max(4, (int(feats.shape[-1]) // 8)))
                try:
                    if use_amp and scaler is not None:
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            out = model(feats, base_t, src_t, tau=0.0)
                            ld = _call_compute_losses_compat(
                                selector_mod,
                                out,
                                base_t,
                                sup_dev,
                                pool_name="C3",
                                lpips_spatial_tensor_fn=lpips_fn,
                                lambda_clean=1.0,
                                warmup_p_only=False,
                                margin_px=margin_px,
                            )
                            loss = ld["total_loss"] / float(accum)
                        if not bool(torch.isfinite(loss).all().item()):
                            return {
                                "status": "nonfinite",
                                "peak_vram": _peak_cuda_vram_mib(device),
                                "actual_opt_steps": int(actual_opt_steps[0]),
                                "amp_skipped_steps": int(amp_skipped_steps),
                                "attempts_run": int(attempts_run),
                                "reason": "nonfinite_loss_tensor_in_bench",
                            }
                        scaler.scale(loss).backward()
                    else:
                        out = model(feats, base_t, src_t, tau=0.0)
                        ld = _call_compute_losses_compat(
                            selector_mod,
                            out,
                            base_t,
                            sup_dev,
                            pool_name="C3",
                            lpips_spatial_tensor_fn=lpips_fn,
                            lambda_clean=1.0,
                            warmup_p_only=False,
                            margin_px=margin_px,
                        )
                        loss = ld["total_loss"] / float(accum)
                        if not bool(torch.isfinite(loss).all().item()):
                            return {
                                "status": "nonfinite",
                                "peak_vram": _peak_cuda_vram_mib(device),
                                "actual_opt_steps": int(actual_opt_steps[0]),
                                "amp_skipped_steps": int(amp_skipped_steps),
                                "attempts_run": int(attempts_run),
                                "reason": "nonfinite_loss_tensor_in_bench",
                            }
                        loss.backward()
                except ValueError as exc:
                    msg = str(exc).lower()
                    if any(tok in msg for tok in ("nan", "inf", "non-finite", "nonfinite")):
                        return {
                            "status": "nonfinite",
                            "peak_vram": _peak_cuda_vram_mib(device),
                            "actual_opt_steps": int(actual_opt_steps[0]),
                            "amp_skipped_steps": int(amp_skipped_steps),
                            "attempts_run": int(attempts_run),
                            "reason": f"nonfinite_valueerror_in_bench: {exc}",
                        }
                    raise
                del feats, base_t, src_t, sup_dev, out, ld, loss

            steps_before = actual_opt_steps[0]
            if use_amp and scaler is not None:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            if actual_opt_steps[0] == steps_before:
                amp_skipped_steps += 1

        elapsed = float(time.perf_counter() - t0)
        peak_vram = _peak_cuda_vram_mib(device)
        if actual_opt_steps[0] < int(n_steps):
            return {
                "status": "insufficient_opt_steps",
                "elapsed": elapsed,
                "peak_vram": peak_vram,
                "actual_opt_steps": int(actual_opt_steps[0]),
                "amp_skipped_steps": int(amp_skipped_steps),
                "attempts_run": int(attempts_run),
            }
        return {
            "status": "ok",
            "elapsed": elapsed,
            "peak_vram": peak_vram,
            "actual_opt_steps": int(actual_opt_steps[0]),
            "amp_skipped_steps": int(amp_skipped_steps),
            "attempts_run": int(attempts_run),
        }
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            return {
                "status": "oom",
                "peak_vram": _peak_cuda_vram_mib(device),
                "actual_opt_steps": int(actual_opt_steps[0]),
                "amp_skipped_steps": int(amp_skipped_steps),
                "attempts_run": int(attempts_run),
            }
        raise
    finally:
        if hook_handle is not None:
            hook_handle.remove()


def _run_100_step_vram_benchmark(
    cache_items: Sequence[Mapping[str, Any]],
    *,
    selector_mod: Any,
    device: str,
    dry_run_mock: bool,
    bias_g: float,
    initial_crop_size: int,
    initial_microbatch: int,
    initial_grad_accum: int,
    n_steps: int = 100,
    seed: int = DEFAULT_SEED,
    bench_step_override: Optional[Callable[[int, int, int], Dict[str, Any]]] = None,
    max_cuda_vram_mib: float = MAX_CUDA_VRAM_MIB,
) -> Dict[str, Any]:
    """Run 100 actual optimizer steps with locked VRAM fallback chain: (2,4,448) -> (1,8,448) -> (1,8,384) and VRAM cap."""
    fallback_chain = [
        (int(initial_microbatch), int(initial_grad_accum), int(initial_crop_size)),
        (1, int(initial_microbatch * initial_grad_accum), int(initial_crop_size)),
        (1, int(initial_microbatch * initial_grad_accum), int(FALLBACK_CROP_SIZE)),
    ]
    unique_chain: List[Tuple[int, int, int]] = []
    for cfg in fallback_chain:
        if cfg not in unique_chain:
            unique_chain.append(cfg)

    attempts: List[Dict[str, Any]] = []
    last_peak_vram = 0.0
    for mb, accum, csz in unique_chain:
        if bench_step_override is not None:
            try:
                res = dict(bench_step_override(mb, accum, csz))
                peak_v = float(res.get("peak_cuda_vram_mib", 0.0))
                last_peak_vram = peak_v
                ov_actual = res.get("actual_opt_steps", int(n_steps))
                ov_skipped = int(res.get("amp_skipped_steps", 0))
                ov_attempts = int(res.get("attempts_run", int(n_steps)))
                if isinstance(ov_actual, bool) or (not isinstance(ov_actual, int)) or (ov_actual < int(n_steps)):
                    attempts.append(
                        {
                            "microbatch": mb,
                            "grad_accum": accum,
                            "crop_size": csz,
                            "status": "insufficient_opt_steps",
                            "actual_opt_steps": ov_actual,
                            "amp_skipped_steps": ov_skipped,
                            "peak_cuda_vram_mib": peak_v,
                        }
                    )
                    return {
                        "passed": False,
                        "status": "BENCH_FAILED_NONFINITE",
                        "effective_microbatch": mb,
                        "effective_grad_accum": accum,
                        "effective_crop_size": csz,
                        "n_steps": int(n_steps),
                        "actual_opt_steps": int(ov_actual) if isinstance(ov_actual, int) and not isinstance(ov_actual, bool) else 0,
                        "amp_skipped_steps": ov_skipped,
                        "attempts_run": ov_attempts,
                        "total_sec": float("nan"),
                        "sec_per_step": float("nan"),
                        "peak_cuda_vram_mib": peak_v,
                        "attempts": attempts,
                    }
                if (not math.isfinite(peak_v)) or (peak_v > float(max_cuda_vram_mib)):
                    attempts.append(
                        {
                            "microbatch": mb,
                            "grad_accum": accum,
                            "crop_size": csz,
                            "status": "vram_budget_exceeded",
                            "peak_cuda_vram_mib": peak_v,
                        }
                    )
                    _cleanup_cuda(device)
                    continue
                attempts.append(
                    {
                        "microbatch": mb,
                        "grad_accum": accum,
                        "crop_size": csz,
                        "status": "ok",
                        "actual_opt_steps": int(ov_actual),
                        "amp_skipped_steps": ov_skipped,
                        "peak_cuda_vram_mib": peak_v,
                    }
                )
                res.setdefault("actual_opt_steps", int(ov_actual))
                res.setdefault("amp_skipped_steps", ov_skipped)
                res.setdefault("attempts_run", ov_attempts)
                res["attempts"] = attempts
                return res
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    attempts.append({"microbatch": mb, "grad_accum": accum, "crop_size": csz, "status": "oom"})
                    _cleanup_cuda(device)
                    continue
                raise

        attempt_res = _try_single_vram_bench_attempt(
            cache_items,
            selector_mod=selector_mod,
            device=device,
            dry_run_mock=dry_run_mock,
            bias_g=bias_g,
            mb=mb,
            accum=accum,
            csz=csz,
            n_steps=n_steps,
            seed=seed,
        )
        _cleanup_cuda(device)

        if attempt_res["status"] == "oom":
            attempts.append(
                {
                    "microbatch": mb,
                    "grad_accum": accum,
                    "crop_size": csz,
                    "status": "oom",
                    "peak_cuda_vram_mib": float(attempt_res.get("peak_vram", 0.0)),
                }
            )
            continue

        if attempt_res["status"] in ("nonfinite", "insufficient_opt_steps"):
            peak_v = float(attempt_res.get("peak_vram", 0.0))
            attempts.append(
                {
                    "microbatch": mb,
                    "grad_accum": accum,
                    "crop_size": csz,
                    "status": attempt_res["status"],
                    "actual_opt_steps": int(attempt_res.get("actual_opt_steps", 0)),
                    "amp_skipped_steps": int(attempt_res.get("amp_skipped_steps", 0)),
                    "attempts_run": int(attempt_res.get("attempts_run", 0)),
                    "peak_cuda_vram_mib": peak_v,
                    "reason": attempt_res.get("reason", attempt_res["status"]),
                }
            )
            return {
                "passed": False,
                "status": "BENCH_FAILED_NONFINITE",
                "effective_microbatch": mb,
                "effective_grad_accum": accum,
                "effective_crop_size": csz,
                "n_steps": int(n_steps),
                "actual_opt_steps": int(attempt_res.get("actual_opt_steps", 0)),
                "amp_skipped_steps": int(attempt_res.get("amp_skipped_steps", 0)),
                "attempts_run": int(attempt_res.get("attempts_run", 0)),
                "total_sec": float(attempt_res.get("elapsed", float("nan"))),
                "sec_per_step": float("nan"),
                "peak_cuda_vram_mib": peak_v,
                "attempts": attempts,
            }

        peak_vram = float(attempt_res["peak_vram"])
        last_peak_vram = peak_vram
        if (not math.isfinite(peak_vram)) or (peak_vram > float(max_cuda_vram_mib)):
            attempts.append(
                {
                    "microbatch": mb,
                    "grad_accum": accum,
                    "crop_size": csz,
                    "status": "vram_budget_exceeded",
                    "peak_cuda_vram_mib": peak_vram,
                }
            )
            continue

        elapsed = float(attempt_res["elapsed"])
        act_steps = int(attempt_res["actual_opt_steps"])
        amp_skips = int(attempt_res["amp_skipped_steps"])
        att_run = int(attempt_res["attempts_run"])
        attempts.append(
            {
                "microbatch": mb,
                "grad_accum": accum,
                "crop_size": csz,
                "status": "ok",
                "actual_opt_steps": act_steps,
                "amp_skipped_steps": amp_skips,
                "attempts_run": att_run,
                "peak_cuda_vram_mib": peak_vram,
            }
        )
        return {
            "passed": True,
            "status": "ok",
            "effective_microbatch": mb,
            "effective_grad_accum": accum,
            "effective_crop_size": csz,
            "n_steps": int(n_steps),
            "actual_opt_steps": act_steps,
            "amp_skipped_steps": amp_skips,
            "attempts_run": att_run,
            "total_sec": elapsed,
            "sec_per_step": elapsed / max(1.0, float(act_steps)),
            "peak_cuda_vram_mib": peak_vram,
            "attempts": attempts,
        }

    return {
        "passed": False,
        "status": "BENCH_FAILED_VRAM",
        "effective_microbatch": int(initial_microbatch),
        "effective_grad_accum": int(initial_grad_accum),
        "effective_crop_size": int(initial_crop_size),
        "n_steps": int(n_steps),
        "actual_opt_steps": 0,
        "amp_skipped_steps": 0,
        "attempts_run": 0,
        "total_sec": float("nan"),
        "sec_per_step": float("nan"),
        "peak_cuda_vram_mib": float(last_peak_vram),
        "attempts": attempts,
    }


def _measure_step0_delta_clean(
    cache_items: Sequence[Mapping[str, Any]],
    *,
    selector_mod: Any,
    device: str,
    dry_run_mock: bool,
    bias_g: float,
    margin_px: int = 32,
) -> float:
    """Measure step-0 delta_clean in IDENTICAL full-crop->center context, forwarding crop_origin_yx/full_frame_hw."""
    import torch

    model = selector_mod.build_mhss_selector(bias_g=float(bias_g)).to(device)
    model.eval()
    lpips_fn = selector_mod.build_differentiable_lpips_spatial_fn(device=device, dry_run_mock=dry_run_mock)

    diff_sum = 0.0
    n_clean_tot = 0
    with torch.no_grad():
        for it in cache_items:
            inp_b, sup_b = _collate_cache_items([it], include_supervision=True)
            h_in, w_in = int(inp_b["base_s10"].shape[-2]), int(inp_b["base_s10"].shape[-1])
            origins, full_hws = _extract_crop_geometry_from_items([it], sample_h=h_in, sample_w=w_in)
            feats, base_t, src_t = _call_build_features_compat(
                selector_mod,
                inp_b,
                pool_name="C3",
                device=device,
                crop_origin_yx=origins,
                full_frame_hw=full_hws,
            )
            out = model(feats, base_t, src_t, tau=0.0)
            gt_t = sup_b["gt"].to(device=device, dtype=torch.float32)  # type: ignore[index]
            dmg_u8 = sup_b["damaged_mask_u8"].to(device=device)  # type: ignore[index]

            pred_lp = lpips_fn(out["pred"].float(), gt_t)
            base_lp = lpips_fn(base_t.float(), gt_t)
            if pred_lp.ndim == 4:
                pred_lp = pred_lp[:, 0]
            if base_lp.ndim == 4:
                base_lp = base_lp[:, 0]
            if dmg_u8.ndim == 4:
                dmg_u8 = dmg_u8[:, 0]

            h_full, w_full = int(pred_lp.shape[-2]), int(pred_lp.shape[-1])
            m = int(margin_px) if min(h_full, w_full) > 2 * int(margin_px) else 0
            if m > 0:
                pred_lp = pred_lp[..., m : h_full - m, m : w_full - m]
                base_lp = base_lp[..., m : h_full - m, m : w_full - m]
                dmg_u8 = dmg_u8[..., m : h_full - m, m : w_full - m]

            clean_bool = dmg_u8 == 0
            n_cln = int(clean_bool.sum().item())
            if n_cln > 0:
                diff_t = pred_lp[clean_bool] - base_lp[clean_bool]
                if not bool(torch.isfinite(diff_t).all().item()):
                    del model
                    _cleanup_cuda(device)
                    return float("nan")
                diff_sum += float(diff_t.sum().item())
                n_clean_tot += n_cln
    del model
    _cleanup_cuda(device)
    return float(diff_sum / float(n_clean_tot)) if n_clean_tot > 0 else 0.0


def _summarize_cache_supervision_dist(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    n_crops = len(records)
    dmg = [int(r.get("n_damaged_px", 0)) for r in records]
    c3 = [int(r.get("n_sel_c3_px", 0)) for r in records]
    c5 = [int(r.get("n_sel_c5_px", 0)) for r in records]
    return {
        "n_crops": n_crops,
        "n_crops_with_damaged": sum(1 for v in dmg if v > 0),
        "n_crops_with_sel_c3": sum(1 for v in c3 if v > 0),
        "n_crops_with_sel_c5": sum(1 for v in c5 if v > 0),
        "total_damaged_px": int(sum(dmg)),
        "total_sel_c3_px": int(sum(c3)),
        "total_sel_c5_px": int(sum(c5)),
        "mean_sel_c3_px": float(np.mean(c3)) if c3 else 0.0,
        "p50_sel_c3_px": float(np.percentile(c3, 50.0)) if c3 else 0.0,
        "max_sel_c3_px": int(max(c3)) if c3 else 0,
    }


def _measure_groupnorm_full_vs_crop_diag(
    cache_items: Sequence[Mapping[str, Any]],
    *,
    selector_mod: Any,
    device: str,
    bias_g: float,
    trained_state_path: Optional[Path] = None,
    full_frame_inputs_0gt: Optional[Mapping[str, Any]] = None,
    crop_origin_yx: Optional[Tuple[int, int]] = None,
    crop_size: Optional[int] = None,
    dry_run_mock: bool = False,
    cache_mod: Any = None,
) -> Dict[str, Any]:
    """WF28 28C: 2-tier interior (96px) crop-vs-full invariance gate (FP32-strict + live B') using TRAINED overfit checkpoint."""
    if not cache_items and full_frame_inputs_0gt is None:
        return {
            "available": False,
            "applicable": False,
            "status": "not_applicable_mock" if bool(dry_run_mock) else "missing_inputs",
            "passed": bool(dry_run_mock),
            "strict_passed": bool(dry_run_mock),
            "live_passed": bool(dry_run_mock),
            "interior_margin_px": INTERIOR_INVARIANCE_MARGIN_PX,
            "interior_pixels": 0,
        }
    import torch

    model = selector_mod.build_mhss_selector(bias_g=float(bias_g)).to(device)
    loaded_trained = False
    if trained_state_path is not None and Path(trained_state_path).is_file():
        st_raw = torch.load(str(trained_state_path), map_location="cpu", weights_only=False)
        if isinstance(st_raw, Mapping) and "model_state_dict" in st_raw:
            _validate_selector_arch_metadata(st_raw, context=f"Overfit checkpoint {Path(trained_state_path).name}")
            st = st_raw["model_state_dict"]
        else:
            if not bool(dry_run_mock):
                raise ValueError(
                    f"Overfit checkpoint {Path(trained_state_path).name} wajib payload dict bermetadata selector_arch_version/norm_type (WF28)."
                )
            st = st_raw
        _strict_load_selector_state_dict(model, st, ckpt_name=Path(trained_state_path).name)
        loaded_trained = True
    model.eval()

    margin = int(INTERIOR_INVARIANCE_MARGIN_PX)
    if full_frame_inputs_0gt is not None:
        base_full_arr = np.asarray(full_frame_inputs_0gt["base_s10"])
        fh, fw = int(base_full_arr.shape[0]), int(base_full_arr.shape[1])
        cs = int(crop_size) if crop_size is not None else min(fh, fw, DEFAULT_CROP_SIZE)
        cs = min(cs, fh, fw)
        y0, x0 = crop_origin_yx if crop_origin_yx is not None else (((fh - cs) // 2) & ~1, ((fw - cs) // 2) & ~1)
        y0 = max(0, min(int(y0), fh - cs))
        x0 = max(0, min(int(x0), fw - cs))
        mode_used = "full_frame_vs_crop"
        crop_hw = [cs, cs]
        full_hw = [fh, fw]
        origin_is_even = bool((y0 % 2 == 0) and (x0 % 2 == 0))
    else:
        it0 = cache_items[0]
        inp0_tmp, _ = _collate_cache_items([it0], include_supervision=False)
        cs = int(min(inp0_tmp["base_s10"].shape[-2], inp0_tmp["base_s10"].shape[-1]))
        h_c, w_c = int(inp0_tmp["base_s10"].shape[-2]), int(inp0_tmp["base_s10"].shape[-1])
        y0, x0 = 0, 0
        mode_used = "paired_crops_mosaic_vs_single"
        crop_hw = [h_c, w_c]
        full_hw = [h_c, 2 * w_c]
        origin_is_even = True

    def _run_forward_diff() -> Dict[str, Any]:
        with torch.no_grad():
            if full_frame_inputs_0gt is not None:
                crop_inputs: Dict[str, Any] = {}
                for k, v in full_frame_inputs_0gt.items():
                    arr = np.asarray(v)
                    if arr.ndim == 3 and arr.shape[-1] == 3:
                        crop_inputs[k] = arr[y0 : y0 + cs, x0 : x0 + cs, :]
                    elif arr.ndim == 3:
                        crop_inputs[k] = arr[:, y0 : y0 + cs, x0 : x0 + cs]
                    elif arr.ndim == 2:
                        crop_inputs[k] = arr[y0 : y0 + cs, x0 : x0 + cs]
                    else:
                        crop_inputs[k] = arr

                feats_f, base_f, src_f = _call_build_features_compat(
                    selector_mod, full_frame_inputs_0gt, pool_name="C3", device=device
                )
                out_f = model(feats_f, base_f, src_f, tau=0.0)
                pred_f_slice = out_f["pred"][..., y0 : y0 + cs, x0 : x0 + cs].detach().cpu()
                g_f_slice = out_f["g_eff"][..., y0 : y0 + cs, x0 : x0 + cs].detach().cpu() if ("g_eff" in out_f) else None
                del feats_f, base_f, src_f, out_f
                _cleanup_cuda(device)

                feats_c, base_c, src_c = _call_build_features_compat(
                    selector_mod,
                    crop_inputs,
                    pool_name="C3",
                    device=device,
                    crop_origin_yx=(y0, x0),
                    full_frame_hw=(fh, fw),
                )
                out_c = model(feats_c, base_c, src_c, tau=0.0)
                pred_c = out_c["pred"].detach().cpu()
                g_c = out_c["g_eff"].detach().cpu() if ("g_eff" in out_c) else None
                del feats_c, base_c, src_c, out_c
                _cleanup_cuda(device)
            else:
                it0_l = cache_items[0]
                it1_l = cache_items[1] if len(cache_items) > 1 else cache_items[0]
                inp0, _ = _collate_cache_items([it0_l], include_supervision=False)
                inp1, _ = _collate_cache_items([it1_l], include_supervision=False)
                hc_l, wc_l = int(inp0["base_s10"].shape[-2]), int(inp0["base_s10"].shape[-1])
                origins0, full_hws0 = _extract_crop_geometry_from_items([it0_l], sample_h=hc_l, sample_w=wc_l)
                feats_c, base_c, src_c = _call_build_features_compat(
                    selector_mod, inp0, pool_name="C3", device=device, crop_origin_yx=origins0, full_frame_hw=full_hws0
                )
                out_c = model(feats_c, base_c, src_c, tau=0.0)
                pred_c = out_c["pred"].detach().cpu()
                g_c = out_c["g_eff"].detach().cpu() if ("g_eff" in out_c) else None
                del feats_c, base_c, src_c, out_c

                inp_cat = {k: torch.cat([inp0[k], inp1[k]], dim=-1) for k in inp0.keys()}
                feats_f, base_f, src_f = _call_build_features_compat(selector_mod, inp_cat, pool_name="C3", device=device)
                out_f = model(feats_f, base_f, src_f, tau=0.0)
                pred_f_slice = out_f["pred"][..., :hc_l, :wc_l].detach().cpu()
                g_f_slice = out_f["g_eff"][..., :hc_l, :wc_l].detach().cpu() if ("g_eff" in out_f) else None
                del feats_f, base_f, src_f, out_f
                _cleanup_cuda(device)

            pred_diff = (pred_f_slice - pred_c).abs()
            g_diff = (g_f_slice - g_c).abs() if (g_f_slice is not None and g_c is not None) else None
            all_fin = bool(torch.isfinite(pred_diff).all().item())
            if g_diff is not None:
                all_fin = all_fin and bool(torch.isfinite(g_diff).all().item())

            res_d: Dict[str, Any] = {
                "all_finite": all_fin,
                "max_abs_pred_diff": float(pred_diff.max().item()),
                "mean_abs_pred_diff": float(pred_diff.mean().item()),
                "max_abs_g_diff": float(g_diff.max().item()) if g_diff is not None else 0.0,
                "mean_abs_g_diff": float(g_diff.mean().item()) if g_diff is not None else 0.0,
                "interior_mean_abs_g_diff": float("nan"),
                "interior_max_abs_g_diff": float("nan"),
                "interior_pixels": 0,
            }
            if g_diff is not None and g_diff.shape[-2] > 2 * margin and g_diff.shape[-1] > 2 * margin:
                g_int = g_diff[..., margin:-margin, margin:-margin]
                res_d["interior_pixels"] = int(g_int.shape[-2] * g_int.shape[-1])
                res_d["interior_mean_abs_g_diff"] = float(g_int.mean().item())
                res_d["interior_max_abs_g_diff"] = float(g_int.max().item())
            return res_d

    # Always run live pass so legacy fields (max_abs_pred_diff, etc.) are populated
    live_res = _run_forward_diff()

    # Check if crop_size <= 2 * 96 (interior empty — NEVER shrink margin!)
    if min(crop_hw[0], crop_hw[1]) <= 2 * margin:
        del model
        _cleanup_cuda(device)
        is_mock = bool(dry_run_mock)
        return {
            "available": True,
            "applicable": False,
            "status": "not_applicable_mock" if is_mock else "insufficient_crop_size",
            "passed": is_mock,
            "strict_passed": is_mock,
            "live_passed": is_mock,
            "used_trained_checkpoint": loaded_trained,
            "mode": mode_used,
            "crop_origin_yx": [int(y0), int(x0)],
            "origin_yx": [int(y0), int(x0)],
            "origin_is_even": origin_is_even,
            "crop_hw": crop_hw,
            "full_hw": full_hw,
            "interior_margin_px": margin,
            "interior_pixels": 0,
            "max_abs_pred_diff": live_res["max_abs_pred_diff"],
            "mean_abs_pred_diff": live_res["mean_abs_pred_diff"],
            "max_abs_g_diff": live_res["max_abs_g_diff"],
            "mean_abs_g_diff": live_res["mean_abs_g_diff"],
            "strict_interior_mean_abs_g_diff": None,
            "strict_interior_max_abs_g_diff": None,
            "live_interior_mean_abs_g_diff": None,
            "live_interior_max_abs_g_diff": None,
        }

    # Tier 1: Structural FP32-strict (on CUDA non-mock, temporarily disable TF32 inside try/finally & restore B')
    is_cuda_nonmock = (not bool(dry_run_mock)) and str(device).strip().lower().startswith("cuda")
    if is_cuda_nonmock:
        try:
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
            strict_res = _run_forward_diff()
        finally:
            _configure_stage_b_cuda_determinism_safe(cache_mod, device, dry_run_mock=False)
    else:
        strict_res = live_res

    int_px = int(strict_res["interior_pixels"])
    s_mean = float(strict_res["interior_mean_abs_g_diff"])
    s_max = float(strict_res["interior_max_abs_g_diff"])
    l_mean = float(live_res["interior_mean_abs_g_diff"])
    l_max = float(live_res["interior_max_abs_g_diff"])

    strict_passed = bool(
        strict_res["all_finite"]
        and origin_is_even
        and (int_px >= INTERIOR_MIN_PIXELS)
        and (mode_used == "full_frame_vs_crop" or bool(dry_run_mock))
        and (loaded_trained or bool(dry_run_mock))
        and math.isfinite(s_mean)
        and math.isfinite(s_max)
        and (s_mean <= STRICT_INTERIOR_MEAN_G_TOL)
        and (s_max <= STRICT_INTERIOR_MAX_G_TOL)
    )
    live_passed = bool(
        live_res["all_finite"]
        and math.isfinite(l_mean)
        and math.isfinite(l_max)
        and (l_mean <= LIVE_INTERIOR_MEAN_G_TOL)
        and (l_max <= LIVE_INTERIOR_MAX_G_TOL)
    )
    if strict_passed and live_passed:
        inv_status = "PASS"
    elif not strict_passed:
        inv_status = "FAIL_STRICT"
    else:
        inv_status = "FAIL_LIVE_TF32"

    del model
    _cleanup_cuda(device)
    return {
        "available": True,
        "applicable": True,
        "status": inv_status,
        "passed": bool(strict_passed and live_passed),
        "strict_passed": strict_passed,
        "live_passed": live_passed,
        "used_trained_checkpoint": loaded_trained,
        "mode": mode_used,
        "crop_origin_yx": [int(y0), int(x0)],
        "origin_yx": [int(y0), int(x0)],
        "origin_is_even": origin_is_even,
        "crop_hw": crop_hw,
        "full_hw": full_hw,
        "interior_margin_px": margin,
        "interior_pixels": int_px,
        "max_abs_pred_diff": live_res["max_abs_pred_diff"],
        "mean_abs_pred_diff": live_res["mean_abs_pred_diff"],
        "max_abs_g_diff": live_res["max_abs_g_diff"],
        "mean_abs_g_diff": live_res["mean_abs_g_diff"],
        "strict_interior_mean_abs_g_diff": s_mean,
        "strict_interior_max_abs_g_diff": s_max,
        "live_interior_mean_abs_g_diff": l_mean,
        "live_interior_max_abs_g_diff": l_max,
    }


def _run_stage0_eval_and_s10_parity_probe(
    sample_rows: Any,
    *,
    data_root: Path,
    device: str,
    dry_run_mock: bool,
    bias_g: float,
    trained_state_path: Optional[Path],
    cache_mod: Any,
    selector_mod: Any,
    arms_mod: Any,
    metrics_mod: Optional[Any] = None,
) -> Dict[str, Any]:
    """Claude1 M1/M4 + Veren M1/M5 + Codex #627/#630: 2-clip steady-state eval VRAM/time + mandatory 5-key s10 parity."""
    import torch

    if isinstance(sample_rows, Mapping):
        probe_rows = [dict(sample_rows)]
    else:
        probe_rows = [dict(r) for r in list(sample_rows)[:2]]

    eval_m = None
    model = None
    full_inputs_0gt: Optional[Dict[str, Any]] = None
    img_a_0: Optional[np.ndarray] = None
    img_c_0: Optional[np.ndarray] = None
    s10_v3_0: Optional[Dict[str, Any]] = None
    s10_parity: Dict[str, Any] = {"available": False, "passed": False}
    eval_1clip_peak_vram = 0.0
    eval_2clip_peak_vram = 0.0
    clip_durations: List[float] = []
    probe_entry_vram_diag: Dict[str, Any] = {
        "pre_cleanup": {"alloc_mib": 0.0, "resv_mib": 0.0, "free_mib": 0.0},
        "post_cleanup": {"alloc_mib": 0.0, "resv_mib": 0.0, "free_mib": 0.0},
    }
    probe_fullframe_metrics_diag: List[Dict[str, Any]] = []

    try:
        # WF29 29C: snapshot pre_cleanup -> _cleanup_cuda -> snapshot post_cleanup -> single reset_peak_memory_stats
        pre_cleanup = _cuda_mem_snapshot(device)
        _cleanup_cuda(device)
        post_cleanup = _cuda_mem_snapshot(device)
        probe_entry_vram_diag = {"pre_cleanup": pre_cleanup, "post_cleanup": post_cleanup}
        if str(device).lower().startswith("cuda") and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        _configure_stage_b_cuda_determinism_safe(cache_mod, device, dry_run_mock=bool(dry_run_mock))
        eval_m = arms_mod.build_precheck_v4_models(data_root=data_root, device=device, dry_run_mock=dry_run_mock)
        _configure_stage_b_cuda_determinism_safe(cache_mod, device, dry_run_mock=bool(dry_run_mock))
        if hasattr(arms_mod, "run_multiscale_arms_on_sample") and "rife_s10_fn" in eval_m and len(probe_rows) > 0:
            model = selector_mod.build_mhss_selector(bias_g=float(bias_g)).to(device)
            if trained_state_path is not None and Path(trained_state_path).is_file():
                st_raw = torch.load(str(trained_state_path), map_location="cpu", weights_only=False)
                if isinstance(st_raw, Mapping) and "model_state_dict" in st_raw:
                    _validate_selector_arch_metadata(st_raw, context=f"Probe checkpoint {Path(trained_state_path).name}")
                    st = st_raw["model_state_dict"]
                else:
                    if not bool(dry_run_mock):
                        raise ValueError(
                            f"Probe checkpoint {Path(trained_state_path).name} wajib payload dict bermetadata selector_arch_version/norm_type (WF28)."
                        )
                    st = st_raw
                _strict_load_selector_state_dict(model, st, ckpt_name=Path(trained_state_path).name)
            model.eval()
            lpips_spatial_fn = eval_m.get("lpips_spatial_fn")

            for idx, srow in enumerate(probe_rows):
                sample_out = None
                inputs_clip = None
                feats = None
                base_t = None
                src_t = None
                out = None
                pred_np = None
                try:
                    t_clip = time.perf_counter()
                    sample_out = arms_mod.run_multiscale_arms_on_sample(
                        srow, eval_m, data_root=data_root, dry_run_mock=dry_run_mock
                    )
                    img_a = np.asarray(sample_out["img_a"], dtype=np.float32)
                    img_c = np.asarray(sample_out["img_c"], dtype=np.float32)
                    s10_v3 = eval_m["rife_s10_fn"](img_a, img_c, 0.5)
                    c4b_v3 = eval_m["rife_c4b_fn"](img_a, img_c, 0.5)

                    # Blocker #636 & Minor #638: verify 5 keys on s10_v3 & c4b_v3 BEFORE calling run_hflip_rife_s10_with_flow!
                    req_runner_keys = ("pred", "w0", "w1", "mask", "flow")
                    missing_probe_keys: List[str] = []
                    for rname, rout in (("s10_v3", s10_v3), ("c4b_v3", c4b_v3)):
                        if not isinstance(rout, Mapping):
                            missing_probe_keys.extend(f"{rname}.{rk}" for rk in req_runner_keys)
                        else:
                            for rk in req_runner_keys:
                                if rk not in rout:
                                    missing_probe_keys.append(f"{rname}.{rk}")
                    if missing_probe_keys:
                        return {
                            "eval_1clip_sec": 0.0,
                            "eval_1clip_peak_vram_mib": float(eval_1clip_peak_vram),
                            "eval_2clip_peak_vram_mib": float(eval_2clip_peak_vram),
                            "n_probe_clips": len(clip_durations),
                            "oom": False,
                            "probe_entry_vram_diag": probe_entry_vram_diag,
                            "probe_fullframe_metrics_diag": probe_fullframe_metrics_diag,
                            "s10_v3_vs_v4_parity": {
                                "available": True,
                                "required_keys": list(req_runner_keys),
                                "missing_keys": missing_probe_keys,
                                "passed": False,
                                "reason": "missing_required_runner_keys_in_probe",
                            },
                            "full_inputs_0gt": full_inputs_0gt,
                        }

                    try:
                        flip_v3 = cache_mod.run_hflip_rife_s10_with_flow(eval_m["rife_s10_fn"], img_a, img_c, 0.5)
                    except KeyError as exc:
                        return {
                            "eval_1clip_sec": 0.0,
                            "eval_1clip_peak_vram_mib": float(eval_1clip_peak_vram),
                            "eval_2clip_peak_vram_mib": float(eval_2clip_peak_vram),
                            "n_probe_clips": len(clip_durations),
                            "oom": False,
                            "probe_entry_vram_diag": probe_entry_vram_diag,
                            "probe_fullframe_metrics_diag": probe_fullframe_metrics_diag,
                            "s10_v3_vs_v4_parity": {
                                "available": True,
                                "required_keys": list(req_runner_keys),
                                "missing_keys": [f"flip_v3.{str(exc).strip(chr(39))}"],
                                "passed": False,
                                "reason": f"missing_required_runner_keys_in_hflip_probe: {exc}",
                            },
                            "full_inputs_0gt": full_inputs_0gt,
                        }

                    if not isinstance(flip_v3, Mapping):
                        missing_probe_keys.extend(f"flip_v3.{rk}" for rk in req_runner_keys)
                    else:
                        for rk in req_runner_keys:
                            if rk not in flip_v3:
                                missing_probe_keys.append(f"flip_v3.{rk}")
                    if missing_probe_keys:
                        return {
                            "eval_1clip_sec": 0.0,
                            "eval_1clip_peak_vram_mib": float(eval_1clip_peak_vram),
                            "eval_2clip_peak_vram_mib": float(eval_2clip_peak_vram),
                            "n_probe_clips": len(clip_durations),
                            "oom": False,
                            "probe_entry_vram_diag": probe_entry_vram_diag,
                            "probe_fullframe_metrics_diag": probe_fullframe_metrics_diag,
                            "s10_v3_vs_v4_parity": {
                                "available": True,
                                "required_keys": list(req_runner_keys),
                                "missing_keys": missing_probe_keys,
                                "passed": False,
                                "reason": "missing_required_runner_keys_in_probe",
                            },
                            "full_inputs_0gt": full_inputs_0gt,
                        }

                    inputs_clip = {
                        "img_a": img_a,
                        "img_c": img_c,
                        "base_s10": np.asarray(sample_out["base_s10"], dtype=np.float32),
                        "w0_s10": np.asarray(sample_out["branches"]["s10"]["w0"], dtype=np.float32),
                        "w1_s10": np.asarray(sample_out["branches"]["s10"]["w1"], dtype=np.float32),
                        "w0_c4b": np.asarray(sample_out["branches"]["C4b"]["w0"], dtype=np.float32),
                        "w1_c4b": np.asarray(sample_out["branches"]["C4b"]["w1"], dtype=np.float32),
                        "w0_flip": np.asarray(flip_v3["w0"], dtype=np.float32),
                        "w1_flip": np.asarray(flip_v3["w1"], dtype=np.float32),
                        "mask_s10": np.asarray(s10_v3["mask"], dtype=np.float32),
                        "mask_c4b": np.asarray(c4b_v3["mask"], dtype=np.float32),
                        "mask_flip": np.asarray(flip_v3["mask"], dtype=np.float32),
                        "flow_s10": np.asarray(s10_v3["flow"], dtype=np.float32),
                        "flow_c4b": np.asarray(c4b_v3["flow"], dtype=np.float32),
                        "flow_flip": np.asarray(flip_v3["flow"], dtype=np.float32),
                    }
                    # WF28/WF29 Fase 1 -> cleanup -> Fase 2 (selector FP32 -> CPU pred_np & gate scalars -> del GPU tensors + cleanup) -> Fase 3 (metrics)
                    _cleanup_cuda(device)
                    g_mean_s = float("nan")
                    g_p90_s = float("nan")
                    g_frac_s = float("nan")
                    with torch.no_grad():
                        feats, base_t, src_t = _call_build_features_compat(
                            selector_mod, inputs_clip, pool_name="C3", device=device
                        )
                        out = model(feats, base_t, src_t, tau=0.0)
                        pred_np = out["pred"][0].detach().cpu().permute(1, 2, 0).numpy().astype(np.float32)
                        if "g_eff" in out and out["g_eff"] is not None:
                            g_np_p = out["g_eff"][0, 0].detach().cpu().numpy().astype(np.float32)
                            if np.all(np.isfinite(g_np_p)):
                                g_mean_s = float(np.mean(g_np_p))
                                g_p90_s = float(np.percentile(g_np_p, 90.0))
                                g_frac_s = float(np.mean(g_np_p > 0.0))
                            del g_np_p
                    del feats, base_t, src_t, out
                    feats = base_t = src_t = out = None
                    _cleanup_cuda(device)

                    if (
                        metrics_mod is not None
                        and hasattr(metrics_mod, "compute_sample_metrics")
                        and lpips_spatial_fn is not None
                        and ("gt" in sample_out)
                        and ("damaged_mask" in sample_out)
                    ):
                        pm_probe = metrics_mod.compute_sample_metrics(
                            pred=pred_np,
                            base=inputs_clip["base_s10"],
                            gt=np.asarray(sample_out["gt"], dtype=np.float32),
                            img_a=img_a,
                            img_c=img_c,
                            damaged_mask=np.asarray(sample_out["damaged_mask"], dtype=bool),
                            flow_miss_mask=np.asarray(sample_out["flow_miss_mask"], dtype=bool),
                            alpha_mask=sample_out.get("alpha_mask"),
                            d0_cat_map=sample_out.get("d0_cat_map"),
                            lpips_spatial_fn=lpips_spatial_fn,
                            base_lpips_map=np.asarray(sample_out["base_lpips_map"], dtype=np.float32),
                            valid_region_mask=sample_out.get("halo_valid_region_mask"),
                            has_alpha=bool(sample_out.get("has_alpha", True)),
                        )
                        if isinstance(pm_probe, Mapping):
                            probe_fullframe_metrics_diag.append(
                                {
                                    "clip_id": str(srow.get("clip_id", srow.get("Clip_ID", f"probe_{idx}"))),
                                    "recovery_all_damaged": float(pm_probe.get("recovery_all_damaged", float("nan"))),
                                    "delta_lpips_clean": float(pm_probe.get("delta_lpips_clean", float("nan"))),
                                    "delta_lpips_all": float(pm_probe.get("delta_lpips_all", float("nan"))),
                                    "n_damaged": int(pm_probe.get("n_damaged", 0)),
                                    "n_clean": int(pm_probe.get("n_clean", 0)),
                                    "g_mean": g_mean_s,
                                    "g_p90": g_p90_s,
                                    "g_frac_gt_0": g_frac_s,
                                }
                            )
                    clip_durations.append(float(time.perf_counter() - t_clip))
                    cur_peak = _peak_cuda_vram_mib(device)
                    if idx == 0:
                        eval_1clip_peak_vram = cur_peak
                        full_inputs_0gt = inputs_clip
                        img_a_0 = img_a
                        img_c_0 = img_c
                        s10_v3_0 = s10_v3
                    eval_2clip_peak_vram = max(eval_2clip_peak_vram, cur_peak)
                finally:
                    del feats, base_t, src_t, out, pred_np, sample_out
                    if idx > 0:
                        del inputs_clip
                    _cleanup_cuda(device)

            del model
            model = None
            del eval_m
            eval_m = None
            _cleanup_cuda(device)

            # Now run v4 extractor runner on the exact same img_a_0/img_c_0 and verify ALL 5 s10 keys
            if img_a_0 is not None and img_c_0 is not None and s10_v3_0 is not None:
                _configure_stage_b_cuda_determinism_safe(cache_mod, device, dry_run_mock=bool(dry_run_mock))
                ext_m2 = cache_mod.build_stage_b_extractor_models(
                    data_root=data_root, device=device, dry_run_mock=dry_run_mock
                )
                _configure_stage_b_cuda_determinism_safe(cache_mod, device, dry_run_mock=bool(dry_run_mock))
                try:
                    if "rife_s10_fn" in ext_m2:
                        s10_v4_out = ext_m2["rife_s10_fn"](img_a_0, img_c_0, 0.5)
                        req_keys = ("pred", "w0", "w1", "mask", "flow")
                        missing_keys: List[str] = []
                        shape_mismatches: List[str] = []
                        diffs: Dict[str, float] = {}
                        for k in req_keys:
                            if (k not in s10_v3_0) or (not isinstance(s10_v4_out, Mapping)) or (k not in s10_v4_out):
                                missing_keys.append(k)
                                continue
                            a3 = np.asarray(s10_v3_0[k], dtype=np.float32)
                            a4 = np.asarray(s10_v4_out[k], dtype=np.float32)
                            if a3.shape != a4.shape:
                                shape_mismatches.append(k)
                                continue
                            diffs[k] = (
                                float(np.max(np.abs(a3 - a4)))
                                if (np.all(np.isfinite(a3)) and np.all(np.isfinite(a4)))
                                else float("nan")
                            )
                        all_ok = (
                            (len(missing_keys) == 0)
                            and (len(shape_mismatches) == 0)
                            and (len(diffs) == len(req_keys))
                            and all(math.isfinite(v) and v <= 1e-4 for v in diffs.values())
                        )
                        s10_parity = {
                            "available": True,
                            "required_keys": list(req_keys),
                            "missing_keys": missing_keys,
                            "shape_mismatches": shape_mismatches,
                            "max_abs_diffs": diffs,
                            "passed": bool(all_ok),
                        }
                finally:
                    del ext_m2
                    _cleanup_cuda(device)
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            return {
                "eval_1clip_sec": 0.0,
                "eval_1clip_peak_vram_mib": float(eval_1clip_peak_vram),
                "eval_2clip_peak_vram_mib": float(max(eval_2clip_peak_vram, _peak_cuda_vram_mib(device))),
                "n_probe_clips": len(clip_durations),
                "oom": True,
                "oom_error": str(exc),
                "probe_entry_vram_diag": probe_entry_vram_diag,
                "probe_fullframe_metrics_diag": probe_fullframe_metrics_diag,
                "s10_v3_vs_v4_parity": s10_parity,
                "full_inputs_0gt": full_inputs_0gt,
            }
        raise
    finally:
        if model is not None:
            del model
        if eval_m is not None:
            del eval_m
        _cleanup_cuda(device)

    mean_clip_sec = float(np.mean(clip_durations)) if clip_durations else 0.0
    return {
        "eval_1clip_sec": mean_clip_sec,
        "eval_1clip_peak_vram_mib": float(eval_1clip_peak_vram),
        "eval_2clip_peak_vram_mib": float(eval_2clip_peak_vram),
        "n_probe_clips": len(clip_durations),
        "oom": False,
        "probe_entry_vram_diag": probe_entry_vram_diag,
        "probe_fullframe_metrics_diag": probe_fullframe_metrics_diag,
        "s10_v3_vs_v4_parity": s10_parity,
        "full_inputs_0gt": full_inputs_0gt,
    }


def _train_single_selector_run(
    train_records: Sequence[Mapping[str, Any]],
    *,
    cache_dir: Path,
    cache_mod: Any,
    selector_mod: Any,
    pool_name: str,
    lambda_clean: float,
    bias_g: float,
    crop_size: int,
    microbatch: int,
    grad_accum: int,
    warmup_epochs: int,
    main_epochs: int,
    device: str,
    dry_run_mock: bool,
    seed: int,
    ckpt_path: Path,
    code_sha256: Mapping[str, str],
    flownet_sha256: str = "",
    cuda_determinism: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Train 1 MHSSSelector run (1-epoch p warm-up + 5-epoch main) and save atomic checkpoint."""
    import torch

    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    weights = cache_mod.build_series_balanced_sample_weights(train_records)
    rng = np.random.default_rng(int(seed))
    n_train = len(train_records)

    model = selector_mod.build_mhss_selector(bias_g=float(bias_g)).to(device)
    lpips_fn = selector_mod.build_differentiable_lpips_spatial_fn(device=device, dry_run_mock=dry_run_mock)
    opt = torch.optim.AdamW(model.parameters(), lr=DEFAULT_LR, weight_decay=1e-4)
    use_amp = str(device).lower().startswith("cuda") and torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if hasattr(torch, "amp") else None

    eff_batch = max(1, int(microbatch) * int(grad_accum))
    steps_per_epoch = max(1, int(math.ceil(float(n_train) / float(eff_batch))))

    # Blocker #631: track actual optimizer updates via step post-hook for C3/C5 update parity
    total_actual_opt_steps = [0]
    total_amp_skipped_steps = [0]

    def _on_train_opt_step(_optimizer: Any, _args: Any, _kwargs: Any) -> None:
        total_actual_opt_steps[0] += 1

    hook_handle = opt.register_step_post_hook(_on_train_opt_step)

    def _run_epoch(ep_idx: int, *, warmup_p_only: bool) -> Dict[str, Any]:
        model.train()
        model.set_gate_trainable(not warmup_p_only)
        total_sup_px = 0
        loss_vals: List[float] = []
        indices = rng.choice(n_train, size=steps_per_epoch * eff_batch, replace=True, p=weights)
        retry_rng = np.random.default_rng([int(seed), int(ep_idx), 1 if warmup_p_only else 2])
        max_amp_skips = max(10, int(math.ceil(0.20 * float(steps_per_epoch))))
        epoch_actual_steps = 0
        epoch_amp_skips = 0
        step_cursor = 0

        while epoch_actual_steps < steps_per_epoch:
            if epoch_amp_skips > max_amp_skips:
                return {
                    "nonfinite": False,
                    "amp_skip_exceeded": True,
                    "total_supervised_px": total_sup_px,
                    "mean_loss": float(np.mean(loss_vals)) if loss_vals else float("nan"),
                    "actual_opt_steps": epoch_actual_steps,
                    "amp_skipped_steps": epoch_amp_skips,
                }
            if step_cursor < steps_per_epoch:
                step_indices = indices[step_cursor * eff_batch : (step_cursor + 1) * eff_batch]
            else:
                step_indices = retry_rng.choice(n_train, size=eff_batch, replace=True, p=weights)
            step_cursor += 1

            opt.zero_grad(set_to_none=True)
            step_loss_val = 0.0
            step_sup_px = 0
            for acc_i in range(int(grad_accum)):
                start = acc_i * int(microbatch)
                batch_idxs = step_indices[start : start + int(microbatch)]
                batch_items = [
                    cache_mod.load_cache_item(cache_dir, train_records[int(bi)], include_supervision=True)
                    for bi in batch_idxs
                ]
                inp_b, sup_b = _collate_cache_items(batch_items, include_supervision=True)
                sample_h = int(inp_b["base_s10"].shape[-2])
                off = _compute_even_center_crop_offset(sample_h, crop_size, context="train_selector")
                if crop_size < sample_h:
                    inp_b = {k: v[..., off : off + crop_size, off : off + crop_size] for k, v in inp_b.items()}
                    sup_b = {k: v[..., off : off + crop_size, off : off + crop_size] for k, v in sup_b.items()}  # type: ignore[union-attr]

                origins, full_hws = _extract_crop_geometry_from_items(
                    batch_items,
                    sample_h=int(inp_b["base_s10"].shape[-2]),
                    sample_w=int(inp_b["base_s10"].shape[-1]),
                    offset_y=off,
                    offset_x=off,
                )
                feats, base_t, src_t = _call_build_features_compat(
                    selector_mod,
                    inp_b,
                    pool_name=pool_name,
                    device=device,
                    crop_origin_yx=origins,
                    full_frame_hw=full_hws,
                )
                sup_dev = {k: v.to(device) for k, v in sup_b.items()}  # type: ignore[union-attr]
                margin_px = min(32, max(4, int(feats.shape[-1]) // 8))

                # Claude1 M3 / Veren M6: catch non-finite ValueError from compute_stage_b_losses -> clean HOLD!
                try:
                    if use_amp and scaler is not None:
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            out = model(feats, base_t, src_t, tau=0.0)
                            ld = _call_compute_losses_compat(
                                selector_mod,
                                out,
                                base_t,
                                sup_dev,
                                pool_name=pool_name,
                                lpips_spatial_tensor_fn=lpips_fn,
                                lambda_clean=float(lambda_clean),
                                warmup_p_only=warmup_p_only,
                                margin_px=margin_px,
                            )
                            loss = ld["total_loss"] / float(grad_accum)
                        if not bool(torch.isfinite(loss).all().item()):
                            return {"nonfinite": True, "amp_skip_exceeded": False, "total_supervised_px": total_sup_px, "mean_loss": float("nan")}
                        scaler.scale(loss).backward()
                    else:
                        out = model(feats, base_t, src_t, tau=0.0)
                        ld = _call_compute_losses_compat(
                            selector_mod,
                            out,
                            base_t,
                            sup_dev,
                            pool_name=pool_name,
                            lpips_spatial_tensor_fn=lpips_fn,
                            lambda_clean=float(lambda_clean),
                            warmup_p_only=warmup_p_only,
                            margin_px=margin_px,
                        )
                        loss = ld["total_loss"] / float(grad_accum)
                        if not bool(torch.isfinite(loss).all().item()):
                            return {"nonfinite": True, "amp_skip_exceeded": False, "total_supervised_px": total_sup_px, "mean_loss": float("nan")}
                        loss.backward()
                except ValueError as exc:
                    msg = str(exc).lower()
                    if any(tok in msg for tok in ("nan", "inf", "non-finite", "nonfinite")):
                        return {"nonfinite": True, "amp_skip_exceeded": False, "total_supervised_px": total_sup_px, "mean_loss": float("nan")}
                    raise

                step_sup_px += int(ld.get("n_selector_supervised_px", 0))
                step_loss_val += float(loss.detach().item())

            steps_before = total_actual_opt_steps[0]
            if use_amp and scaler is not None:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            if total_actual_opt_steps[0] > steps_before:
                total_sup_px += step_sup_px
                epoch_actual_steps += 1
                loss_vals.append(step_loss_val)
            else:
                epoch_amp_skips += 1
                total_amp_skipped_steps[0] += 1

        if epoch_actual_steps < steps_per_epoch:
            return {
                "nonfinite": False,
                "amp_skip_exceeded": True,
                "total_supervised_px": total_sup_px,
                "mean_loss": float(np.mean(loss_vals)) if loss_vals else float("nan"),
                "actual_opt_steps": epoch_actual_steps,
                "amp_skipped_steps": epoch_amp_skips,
            }
        return {
            "nonfinite": False,
            "amp_skip_exceeded": False,
            "total_supervised_px": total_sup_px,
            "mean_loss": float(np.mean(loss_vals)) if loss_vals else 0.0,
            "actual_opt_steps": epoch_actual_steps,
            "amp_skipped_steps": epoch_amp_skips,
        }

    t0 = time.perf_counter()
    total_warmup_supervised_px = 0
    try:
        for ep in range(int(warmup_epochs)):
            ep_res = _run_epoch(ep, warmup_p_only=True)
            total_warmup_supervised_px += int(ep_res["total_supervised_px"])
            if ep_res.get("amp_skip_exceeded"):
                return {
                    "aborted_hold": True,
                    "hold_reason": "amp_overflow_skip_limit_exceeded",
                    "total_warmup_supervised_px": total_warmup_supervised_px,
                    "total_actual_opt_steps": int(total_actual_opt_steps[0]),
                    "total_amp_skipped_steps": int(total_amp_skipped_steps[0]),
                    "ckpt_path": None,
                }
            if ep_res["nonfinite"]:
                return {
                    "aborted_hold": True,
                    "hold_reason": "nonfinite_loss_in_warmup",
                    "total_warmup_supervised_px": total_warmup_supervised_px,
                    "total_actual_opt_steps": int(total_actual_opt_steps[0]),
                    "total_amp_skipped_steps": int(total_amp_skipped_steps[0]),
                    "ckpt_path": None,
                }

        if int(warmup_epochs) > 0 and total_warmup_supervised_px == 0:
            return {
                "aborted_hold": True,
                "hold_reason": "zero_supervised_pixels_in_warmup",
                "total_warmup_supervised_px": 0,
                "total_actual_opt_steps": int(total_actual_opt_steps[0]),
                "total_amp_skipped_steps": int(total_amp_skipped_steps[0]),
                "ckpt_path": None,
            }

        main_losses: List[float] = []
        for ep in range(int(main_epochs)):
            ep_res = _run_epoch(ep, warmup_p_only=False)
            if ep_res.get("amp_skip_exceeded"):
                return {
                    "aborted_hold": True,
                    "hold_reason": "amp_overflow_skip_limit_exceeded",
                    "total_warmup_supervised_px": total_warmup_supervised_px,
                    "total_actual_opt_steps": int(total_actual_opt_steps[0]),
                    "total_amp_skipped_steps": int(total_amp_skipped_steps[0]),
                    "ckpt_path": None,
                }
            if ep_res["nonfinite"]:
                return {
                    "aborted_hold": True,
                    "hold_reason": "nonfinite_loss_in_main",
                    "total_warmup_supervised_px": total_warmup_supervised_px,
                    "total_actual_opt_steps": int(total_actual_opt_steps[0]),
                    "total_amp_skipped_steps": int(total_amp_skipped_steps[0]),
                    "ckpt_path": None,
                }
            main_losses.append(float(ep_res["mean_loss"]))

        ckpt_path = Path(ckpt_path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{ckpt_path.name}.", suffix=".tmp", dir=str(ckpt_path.parent))
        os.close(fd)
        tmp_p = Path(tmp_name)
        try:
            torch.save(
                {
                    "plan_digest_locked": PLAN_DIGEST_LOCKED,
                    "selector_arch_version": SELECTOR_ARCH_VERSION,
                    "selector_norm_type": SELECTOR_NORM_TYPE,
                    "res_block_scale": float(RES_BLOCK_SCALE),
                    "aux_gate_bce_weights": {"pos": float(AUX_GATE_BCE_W_POS), "neg": float(AUX_GATE_BCE_W_NEG)},
                    "code_sha256": dict(code_sha256),
                    "flownet_sha256": str(flownet_sha256),
                    "cuda_determinism": (
                        {k: cuda_determinism.get(k) for k in _CUDA_DET_CANONICAL_KEYS}
                        if isinstance(cuda_determinism, Mapping)
                        else _configure_stage_b_cuda_determinism_safe(cache_mod, device, dry_run_mock=bool(dry_run_mock))
                    ),
                    "dry_run_mock": bool(dry_run_mock),
                    "pool_name": str(pool_name),
                    "lambda_clean": float(lambda_clean),
                    "bias_g": float(bias_g),
                    "crop_size": int(crop_size),
                    "seed": int(seed),
                    "total_warmup_supervised_px": int(total_warmup_supervised_px),
                    "total_actual_opt_steps": int(total_actual_opt_steps[0]),
                    "total_amp_skipped_steps": int(total_amp_skipped_steps[0]),
                    "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                },
                str(tmp_p),
            )
            os.replace(str(tmp_p), str(ckpt_path))
        except Exception:
            if tmp_p.exists():
                try:
                    tmp_p.unlink()
                except OSError:
                    pass
            raise

        elapsed = float(time.perf_counter() - t0)
        return {
            "aborted_hold": False,
            "hold_reason": None,
            "total_warmup_supervised_px": total_warmup_supervised_px,
            "total_actual_opt_steps": int(total_actual_opt_steps[0]),
            "total_amp_skipped_steps": int(total_amp_skipped_steps[0]),
            "final_main_loss": main_losses[-1] if main_losses else 0.0,
            "elapsed_sec": elapsed,
            "ckpt_path": str(ckpt_path),
        }
    finally:
        hook_handle.remove()
        del model, opt
        _cleanup_cuda(device)


def _evaluate_checkpoints_shared_arms_on_rows(
    ckpt_entries: Sequence[Tuple[float, Path]],
    rows: Sequence[Mapping[str, Any]],
    *,
    pool_name: str,
    tau_values: Sequence[float],
    models: Mapping[str, Any],
    data_root: Path,
    device: str,
    dry_run_mock: bool,
    cache_mod: Any,
    selector_mod: Any,
    arms_mod: Any,
    metrics_mod: Any,
    split_label: str,
    expected_code_sha256: Optional[Mapping[str, str]] = None,
    expected_flownet_sha256: Optional[str] = None,
    expected_cuda_determinism: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate multiple lambda_clean checkpoints on the same rows reusing frozen RIFE+RAFT arms ONCE per clip."""
    import torch

    loaded_models: List[Tuple[float, Any]] = []
    for lam_f, ckpt_path in ckpt_entries:
        payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if str(payload.get("plan_digest_locked", "")) != PLAN_DIGEST_LOCKED:
            raise ValueError(f"plan_digest_locked checkpoint {ckpt_path.name} tidak cocok (fail-closed).")
        if expected_code_sha256 is not None:
            ckpt_code = payload.get("code_sha256")
            if not isinstance(ckpt_code, Mapping) or dict(ckpt_code) != dict(expected_code_sha256):
                raise ValueError(f"code_sha256 checkpoint {ckpt_path.name} tidak cocok dengan kode saat ini (fail-closed).")
        if expected_flownet_sha256 is not None:
            if str(payload.get("flownet_sha256", "")) != str(expected_flownet_sha256):
                raise ValueError(
                    f"flownet_sha256 checkpoint {ckpt_path.name} tidak cocok "
                    f"({payload.get('flownet_sha256')!r} != {expected_flownet_sha256!r}) (#633)."
                )
        if expected_cuda_determinism is not None:
            _validate_cuda_determinism_metadata(
                payload.get("cuda_determinism"),
                expected_cuda_determinism,
                context=f"Evaluator checkpoint {ckpt_path.name}",
            )
        _validate_selector_arch_metadata(payload, context=f"Evaluator checkpoint {ckpt_path.name}")
        if "pool_name" in payload and str(payload["pool_name"]) != str(pool_name):
            raise ValueError(
                f"pool_name checkpoint {ckpt_path.name} ({payload['pool_name']!r}) != {pool_name!r} (fail-closed)."
            )
        if "dry_run_mock" in payload and bool(payload["dry_run_mock"]) != bool(dry_run_mock):
            raise ValueError(f"dry_run_mock checkpoint {ckpt_path.name} tidak cocok (fail-closed).")
        m = selector_mod.build_mhss_selector(bias_g=float(payload.get("bias_g", BIAS_G_PRIMARY)))
        _strict_load_selector_state_dict(m, payload.get("model_state_dict"), ckpt_name=ckpt_path.name)
        m = m.to(device)
        m.eval()
        loaded_models.append((float(lam_f), m))

    lpips_spatial_fn = models.get("lpips_spatial_fn")
    base_records: List[Dict[str, Any]] = []
    per_lam_tau_records: Dict[float, Dict[float, List[Dict[str, Any]]]] = {
        float(lam_f): {float(t): [] for t in tau_values} for lam_f, _ in loaded_models
    }

    for row in rows:
        sample_out = arms_mod.run_multiscale_arms_on_sample(
            row, models, data_root=data_root, dry_run_mock=dry_run_mock
        )
        try:
            img_a = np.asarray(sample_out["img_a"], dtype=np.float32)
            gt = np.asarray(sample_out["gt"], dtype=np.float32)
            img_c = np.asarray(sample_out["img_c"], dtype=np.float32)
            alpha_mask = np.asarray(sample_out["alpha_mask"], dtype=np.float32)
            has_alpha = bool(sample_out.get("has_alpha", True))
            halo_valid = sample_out.get("halo_valid_region_mask")
            base_s10 = np.asarray(sample_out["base_s10"], dtype=np.float32)
            base_lp = np.asarray(sample_out["base_lpips_map"], dtype=np.float32)
            damaged_mask = np.asarray(sample_out["damaged_mask"], dtype=bool)
            flow_miss_mask = np.asarray(sample_out["flow_miss_mask"], dtype=bool)
            d0_cat_map = sample_out.get("d0_cat_map")
            branches = sample_out["branches"]

            s10_full = models["rife_s10_fn"](img_a, img_c, 0.5)
            c4b_full = models["rife_c4b_fn"](img_a, img_c, 0.5)
            flip_full = cache_mod.run_hflip_rife_s10_with_flow(models["rife_s10_fn"], img_a, img_c, 0.5)
            inputs_0gt = {
                "img_a": img_a,
                "img_c": img_c,
                "base_s10": base_s10,
                "w0_s10": np.asarray(branches["s10"]["w0"], dtype=np.float32),
                "w1_s10": np.asarray(branches["s10"]["w1"], dtype=np.float32),
                "w0_c4b": np.asarray(branches["C4b"]["w0"], dtype=np.float32),
                "w1_c4b": np.asarray(branches["C4b"]["w1"], dtype=np.float32),
                "w0_flip": np.asarray(flip_full["w0"], dtype=np.float32),
                "w1_flip": np.asarray(flip_full["w1"], dtype=np.float32),
                "mask_s10": np.asarray(s10_full["mask"], dtype=np.float32),
                "mask_c4b": np.asarray(c4b_full["mask"], dtype=np.float32),
                "mask_flip": np.asarray(flip_full["mask"], dtype=np.float32),
                "flow_s10": np.asarray(s10_full["flow"], dtype=np.float32),
                "flow_c4b": np.asarray(c4b_full["flow"], dtype=np.float32),
                "flow_flip": np.asarray(flip_full["flow"], dtype=np.float32),
            }

            meta = {
                "split": split_label,
                "series": str(sample_out.get("series", row.get("Series_Group_ID", ""))),
                "clip_id": str(sample_out.get("clip_id", row.get("clip_id", ""))),
                "triplet_id": str(sample_out.get("triplet_id", row.get("triplet_id", ""))),
                "motion_bucket": str(sample_out.get("motion_bucket", "unknown")),
            }

            base_nf = not bool(np.all(np.isfinite(base_s10)) and np.all(np.isfinite(base_lp)) and np.all(np.isfinite(gt)))
            if base_nf:
                base_rec: Dict[str, Any] = {
                    **meta,
                    "variant": "base_s10",
                    "recovery_all_damaged": float("nan"),
                    "n_recovered_damaged": 0,
                    "n_damaged": int(damaged_mask.sum()),
                    "net_flow_miss_recovery": float("nan"),
                    "n_improved_fm": 0,
                    "n_worsened_fm": 0,
                    "n_flow_miss": int(flow_miss_mask.sum()),
                    "delta_lpips_clean": float("nan"),
                    "n_clean": int((~damaged_mask).sum()),
                    "delta_lpips_clean_sum": float("nan"),
                    "delta_lpips_all": float("nan"),
                    "temporal_edge_err_vs_gt": float("nan"),
                    "line_f1_1px": float("nan"),
                    "line_f1_2px": float("nan"),
                    "line_thickness_err_px": float("nan"),
                    "halo_ring_8_32px_lpips": float("nan"),
                    "halo_available": False,
                    "d0_breakdown": {},
                    "raw_nonfinite": True,
                }
            else:
                bm = metrics_mod.compute_sample_metrics(
                    pred=base_s10,
                    base=base_s10,
                    gt=gt,
                    img_a=img_a,
                    img_c=img_c,
                    damaged_mask=damaged_mask,
                    flow_miss_mask=flow_miss_mask,
                    alpha_mask=alpha_mask,
                    d0_cat_map=d0_cat_map,
                    lpips_spatial_fn=lpips_spatial_fn,
                    base_lpips_map=base_lp,
                    pred_lpips_map=base_lp,
                    valid_region_mask=halo_valid,
                    has_alpha=has_alpha,
                )
                la = bm["line_art"]
                base_rec = {
                    **meta,
                    "variant": "base_s10",
                    "recovery_all_damaged": float(bm["recovery_all_damaged"]),
                    "n_recovered_damaged": int(bm["n_recovered_damaged"]),
                    "n_damaged": int(bm["n_damaged"]),
                    "net_flow_miss_recovery": float(bm["net_flow_miss_recovery"]),
                    "n_improved_fm": int(bm["n_improved_fm"]),
                    "n_worsened_fm": int(bm["n_worsened_fm"]),
                    "n_flow_miss": int(bm["n_flow_miss"]),
                    "delta_lpips_clean": float(bm["delta_lpips_clean"]),
                    "n_clean": int(bm["n_clean"]),
                    "delta_lpips_clean_sum": float(bm["delta_lpips_clean"]) * float(bm["n_clean"]),
                    "delta_lpips_all": float(bm["delta_lpips_all"]),
                    "temporal_edge_err_vs_gt": float(bm["temporal_edge_err_vs_gt"]),
                    "line_f1_1px": float(la["line_f1_1px"]),
                    "line_f1_2px": float(la["line_f1_2px"]),
                    "line_thickness_err_px": float(la["line_thickness_err_px"]),
                    "halo_ring_8_32px_lpips": float(bm["halo_ring_8_32px_lpips"]),
                    "halo_available": bool(bm["halo_available"]),
                    "d0_breakdown": bm["d0_breakdown"],
                    "raw_nonfinite": False,
                }
            base_records.append(base_rec)
            # WF28 Fase 1 selesai -> cleanup sebelum Fase 2 (selector FP32)
            _cleanup_cuda(device)

            feats = None
            base_t = None
            src_t = None
            out = None
            pred_np = None
            g_np = None
            p_np = None
            buffered_preds: List[Tuple[float, float, Optional[np.ndarray], Dict[str, Any], bool]] = []
            with torch.no_grad():
                feats, base_t, src_t = _call_build_features_compat(
                    selector_mod, inputs_0gt, pool_name=pool_name, device=device
                )
                for lam_f, model in loaded_models:
                    for tau in tau_values:
                        out = model(feats, base_t, src_t, tau=float(tau))
                        pred_np = out["pred"][0].detach().cpu().permute(1, 2, 0).numpy().astype(np.float32)
                        g_np = out["g_eff"][0, 0].detach().cpu().numpy().astype(np.float32)
                        p_np = out["p"][0].detach().cpu().numpy().astype(np.float32)
                        del out
                        out = None

                        pred_nf = bool(base_nf or (not np.all(np.isfinite(pred_np))) or (not np.all(np.isfinite(g_np))))
                        if pred_nf:
                            gate_stats: Dict[str, Any] = {
                                "g_mean": float("nan"),
                                "g_p50": float("nan"),
                                "g_p90": float("nan"),
                                "g_frac_gt_0": float("nan"),
                                "p_means": [float("nan")] * 4,
                            }
                            buffered_preds.append((lam_f, float(tau), None, gate_stats, True))
                            del pred_np
                            pred_np = None
                        else:
                            gate_stats = {
                                "g_mean": float(np.mean(g_np)),
                                "g_p50": float(np.percentile(g_np, 50.0)),
                                "g_p90": float(np.percentile(g_np, 90.0)),
                                "g_frac_gt_0": float(np.mean(g_np > 0.0)),
                                "p_means": [float(np.mean(p_np[k])) for k in range(4)],
                            }
                            buffered_preds.append((lam_f, float(tau), pred_np, gate_stats, False))
                        del g_np, p_np
                        g_np = p_np = None

            # WF28 Fase 2 selesai (#654) -> bebaskan seluruh tensor GPU selector & ref pred_np terakhir SEBELUM Fase 3!
            del feats, base_t, src_t
            feats = base_t = src_t = pred_np = None
            _cleanup_cuda(device)

            # WF28 Fase 3 (#649): pop buffer per iterasi agar pred_np langsung dilepas dari RAM setelah compute_sample_metrics
            while buffered_preds:
                lam_f, tau_f, pred_buf, gate_stats, pred_nf = buffered_preds.pop(0)
                if pred_nf or pred_buf is None:
                    rec_d: Dict[str, Any] = {
                        **meta,
                        "variant": f"{pool_name}_learned",
                        "recovery_all_damaged": float("nan"),
                        "n_recovered_damaged": 0,
                        "n_damaged": int(damaged_mask.sum()),
                        "net_flow_miss_recovery": float("nan"),
                        "n_improved_fm": 0,
                        "n_worsened_fm": 0,
                        "n_flow_miss": int(flow_miss_mask.sum()),
                        "delta_lpips_clean": float("nan"),
                        "n_clean": int((~damaged_mask).sum()),
                        "delta_lpips_clean_sum": float("nan"),
                        "delta_lpips_all": float("nan"),
                        "temporal_edge_err_vs_gt": float("nan"),
                        "line_f1_1px": float("nan"),
                        "line_f1_2px": float("nan"),
                        "line_thickness_err_px": float("nan"),
                        "halo_ring_8_32px_lpips": float("nan"),
                        "halo_available": False,
                        "d0_breakdown": {},
                        **gate_stats,
                        "raw_nonfinite": True,
                    }
                else:
                    pm = metrics_mod.compute_sample_metrics(
                        pred=pred_buf,
                        base=base_s10,
                        gt=gt,
                        img_a=img_a,
                        img_c=img_c,
                        damaged_mask=damaged_mask,
                        flow_miss_mask=flow_miss_mask,
                        alpha_mask=alpha_mask,
                        d0_cat_map=d0_cat_map,
                        lpips_spatial_fn=lpips_spatial_fn,
                        base_lpips_map=base_lp,
                        valid_region_mask=halo_valid,
                        has_alpha=has_alpha,
                    )
                    la = pm["line_art"]
                    dcln_v = float(pm["delta_lpips_clean"])
                    rec_d = {
                        **meta,
                        "variant": f"{pool_name}_learned",
                        "recovery_all_damaged": float(pm["recovery_all_damaged"]),
                        "n_recovered_damaged": int(pm["n_recovered_damaged"]),
                        "n_damaged": int(pm["n_damaged"]),
                        "net_flow_miss_recovery": float(pm["net_flow_miss_recovery"]),
                        "n_improved_fm": int(pm["n_improved_fm"]),
                        "n_worsened_fm": int(pm["n_worsened_fm"]),
                        "n_flow_miss": int(pm["n_flow_miss"]),
                        "delta_lpips_clean": dcln_v,
                        "n_clean": int(pm["n_clean"]),
                        "delta_lpips_clean_sum": float(dcln_v * float(pm["n_clean"])) if math.isfinite(dcln_v) else float("nan"),
                        "delta_lpips_all": float(pm["delta_lpips_all"]),
                        "temporal_edge_err_vs_gt": float(pm["temporal_edge_err_vs_gt"]),
                        "line_f1_1px": float(la["line_f1_1px"]),
                        "line_f1_2px": float(la["line_f1_2px"]),
                        "line_thickness_err_px": float(la["line_thickness_err_px"]),
                        "halo_ring_8_32px_lpips": float(pm["halo_ring_8_32px_lpips"]),
                        "halo_available": bool(pm["halo_available"]),
                        "d0_breakdown": pm["d0_breakdown"],
                        **gate_stats,
                        "raw_nonfinite": False,
                    }
                pred_buf = None
                per_lam_tau_records[lam_f][tau_f].append(rec_d)
        finally:
            feats = base_t = src_t = out = pred_np = g_np = p_np = inputs_0gt = sample_out = None
            del feats, base_t, src_t, out, pred_np, g_np, p_np, inputs_0gt, sample_out
            _cleanup_cuda(device)

    for _, m in loaded_models:
        del m
    _cleanup_cuda(device)
    return {"base_records": base_records, "per_lam_tau_records": per_lam_tau_records}


def _evaluate_checkpoint_on_rows(
    ckpt_path: Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    pool_name: str,
    tau_values: Sequence[float],
    models: Mapping[str, Any],
    data_root: Path,
    device: str,
    dry_run_mock: bool,
    cache_mod: Any,
    selector_mod: Any,
    arms_mod: Any,
    metrics_mod: Any,
    split_label: str,
    expected_code_sha256: Optional[Mapping[str, str]] = None,
    expected_flownet_sha256: Optional[str] = None,
    expected_cuda_determinism: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    res = _evaluate_checkpoints_shared_arms_on_rows(
        [(0.0, Path(ckpt_path))],
        rows,
        pool_name=pool_name,
        tau_values=tau_values,
        models=models,
        data_root=data_root,
        device=device,
        dry_run_mock=dry_run_mock,
        cache_mod=cache_mod,
        selector_mod=selector_mod,
        arms_mod=arms_mod,
        metrics_mod=metrics_mod,
        split_label=split_label,
        expected_code_sha256=expected_code_sha256,
        expected_flownet_sha256=expected_flownet_sha256,
        expected_cuda_determinism=expected_cuda_determinism,
    )
    return {
        "base_records": res["base_records"],
        "tau_records": res["per_lam_tau_records"][0.0],
    }


def _summarize_gate_telemetry(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    g_means = [float(r["g_mean"]) for r in records if _is_finite_number(r.get("g_mean"))]
    g_p50s = [float(r["g_p50"]) for r in records if _is_finite_number(r.get("g_p50"))]
    g_p90s = [float(r["g_p90"]) for r in records if _is_finite_number(r.get("g_p90"))]
    g_fracs = [float(r["g_frac_gt_0"]) for r in records if _is_finite_number(r.get("g_frac_gt_0"))]
    p_rows = [r["p_means"] for r in records if isinstance(r.get("p_means"), (list, tuple)) and len(r["p_means"]) == 4]
    p_avg = [float(np.mean([row[k] for row in p_rows])) for k in range(4)] if p_rows else [float("nan")] * 4
    return {
        "g_mean": float(np.mean(g_means)) if g_means else float("nan"),
        "g_p50": float(np.mean(g_p50s)) if g_p50s else float("nan"),
        "g_p90": float(np.mean(g_p90s)) if g_p90s else float("nan"),
        "g_frac_gt_0": float(np.mean(g_fracs)) if g_fracs else float("nan"),
        "p_candidate_means": p_avg,
    }


# --------------------------------------------------------------------------- Laporan Markdown


def _fmt(val: Any, digits: int = 4) -> str:
    if val is None or isinstance(val, bool):
        return "N/A"
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return str(val)
    return f"{fv:.{digits}f}" if math.isfinite(fv) else "NaN"


def _fmt_pct(val: Any, digits: int = 2) -> str:
    if val is None or isinstance(val, bool):
        return "N/A"
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return str(val)
    return f"{fv * 100.0:.{digits}f}%" if math.isfinite(fv) else "NaN"


def render_stage0_benchmark_md(bench: Mapping[str, Any]) -> str:
    inv_diag = bench.get("crop_full_invariance_diag", bench.get("groupnorm_full_vs_crop_diag", {}))
    lines = [
        "# WF #29 Rev 4 — Laporan Tahap 0 Benchmark & Sanity (`MHSSSelector`)",
        "",
        f"- **Plan Digest Locked:** `{bench.get('plan_digest_locked', PLAN_DIGEST_LOCKED)}`",
        f"- **Selector Architecture:** `{bench.get('selector_arch_version', SELECTOR_ARCH_VERSION)}` (`norm={bench.get('selector_norm_type', SELECTOR_NORM_TYPE)}`, `res_scale={bench.get('res_block_scale', RES_BLOCK_SCALE)}`, `aux_bce={json.dumps(_sanitize_for_json(bench.get('aux_gate_bce_weights', {})), sort_keys=True)}`)",
        f"- **Status:** **`{bench.get('status')}`** (`dry_run_mock={bench.get('dry_run_mock')}`, `device={bench.get('device')}`)",
        f"- **Determinisme CUDA (`B'`):** `{json.dumps(_sanitize_for_json(bench.get('cuda_determinism', {})), sort_keys=True)}`",
        f"- **Selected `bias_g`:** `{bench.get('selected_bias_g')}` (`step0_delta_clean_at_-3={_fmt(bench.get('step0_delta_clean_primary'), 5)}`)",
        f"- **Cache Parity FP16 vs FP32:** `{json.dumps(_sanitize_for_json(bench.get('parity', {})), sort_keys=True)}`",
        f"- **Distribusi Supervisi Cache (`n_sel_c3_px` / `n_damaged_px`):** `{json.dumps(_sanitize_for_json(bench.get('supervision_dist', {})), sort_keys=True)}`",
        f"- **Gate Invariansi Crop vs Full 96px (ckpt terlatih):** `{json.dumps(_sanitize_for_json(inv_diag), sort_keys=True)}`",
        f"- **Probe Entry VRAM (pre/post cleanup):** `{json.dumps(_sanitize_for_json(bench.get('probe_entry_vram_diag', {})), sort_keys=True)}`",
        f"- **Diagnostik 1080p Full-Frame Probe (non-gate):** `{json.dumps(_sanitize_for_json(bench.get('probe_fullframe_metrics_diag', [])), sort_keys=True)}`",
        f"- **Probe Eval 2-Klip Steady-State & Paritas `s10` v3 vs v4:** `eval_1clip_vram={_fmt(bench.get('eval_1clip_peak_vram_mib'), 1)} MiB`, `eval_2clip_vram={_fmt(bench.get('eval_2clip_peak_vram_mib'), 1)} MiB`, `eval_1clip_sec={_fmt(bench.get('eval_1clip_sec'), 2)} s`, `s10_parity={json.dumps(_sanitize_for_json(bench.get('s10_v3_vs_v4_parity', {})), sort_keys=True)}`",
        f"- **100-Step VRAM & ETA (termasuk Ekstraksi + Cold HDD 95 MiB/s):** `microbatch={bench.get('effective_microbatch')}`, `grad_accum={bench.get('effective_grad_accum')}`, `crop_size={bench.get('effective_crop_size')}`, `actual_opt_steps={bench.get('actual_opt_steps')}`, `amp_skipped_steps={bench.get('amp_skipped_steps')}`, `peak_vram={_fmt(bench.get('peak_cuda_vram_mib'), 1)} MiB` (cap efektif `{_fmt(bench.get('effective_vram_cap_mib', MAX_CUDA_VRAM_MIB), 1)} MiB`, free awal `{_fmt(bench.get('cuda_free_vram_start_mib'), 1)} MiB`, total `{_fmt(bench.get('cuda_total_vram_mib'), 1)} MiB`), `sec_per_step={_fmt(bench.get('sec_per_step'), 4)} s`, `bench_extract_sec={_fmt(bench.get('bench_extract_sec'), 2)} s`, `bench_extract_sec_per_triplet={_fmt(bench.get('bench_extract_sec_per_triplet'), 2)} s`, `bench_extract_n_cache_hits={bench.get('bench_extract_n_cache_hits', 0)}`, `avg_crop_npz_mib={_fmt(bench.get('avg_crop_npz_mib'), 2)} MiB`, `est_cache_extract_hours={_fmt(bench.get('est_cache_extract_hours'), 2)} jam`, `est_disk_io_hours={_fmt(bench.get('est_disk_io_hours'), 2)} jam`, `est_hdd_cold_io_hours_at_95mibs={_fmt(bench.get('est_hdd_cold_io_hours_at_95mibs'), 2)} jam`, `est_loso_train_hours={_fmt(bench.get('est_loso_train_hours'), 2)} jam`, `est_oof_eval_hours={_fmt(bench.get('est_oof_eval_hours'), 2)} jam`, `est_loso_hours={_fmt(bench.get('est_loso_hours'), 2)} jam`, `est_loso_hours_cold_hdd_total={_fmt(bench.get('est_loso_hours_cold_hdd_total'), 2)} jam`",
        f"- **Overfit 16-Crop Sanity:** `{json.dumps(_sanitize_for_json(bench.get('overfit_16', {})), sort_keys=True)}`",
        f"- **Overfit 16-Crop Gate Error:** `{bench.get('overfit_16_gate_error')}`",
        "",
    ]
    return "\n".join(lines)


def render_stage_b_report_md(summary: Mapping[str, Any]) -> str:
    dec = summary.get("decision", {})
    lines = [
        "# WF #29 Rev 4 — Laporan Tahap B: `MHSSSelector` (0-GT, 0-Rollback)",
        "",
        f"- **Plan Digest Locked:** `{summary.get('plan_digest_locked', PLAN_DIGEST_LOCKED)}`",
        f"- **Selector Architecture:** `{summary.get('selector_arch_version', SELECTOR_ARCH_VERSION)}` (`norm={summary.get('selector_norm_type', SELECTOR_NORM_TYPE)}`, `res_scale={summary.get('res_block_scale', RES_BLOCK_SCALE)}`)",
        f"- **Stage:** `{summary.get('stage')}` (`dry_run_mock={summary.get('dry_run_mock')}`, `device={summary.get('device')}`)",
        f"- **Determinisme CUDA (`B'`):** `{json.dumps(_sanitize_for_json(summary.get('cuda_determinism', {})), sort_keys=True)}` (backbone/cache deterministik di bawah cuDNN `B'`; training selector memakai backward `F.interpolate(bilinear)` CUDA tanpa `use_deterministic_algorithms(True)` sehingga bobot training tidak bit-exact antar-run).",
        f"- **Putusan Akhir (`verdict`):** **`{dec.get('verdict', 'HOLD')}`**",
        f"- **Alasan:** {dec.get('reason', '-')}",
        f"- **Status Klaim Skala Kasar (`dual_scale_claim_status`):** `{dec.get('dual_scale_claim_status', '-')}` (`c5_is_fallback={dec.get('c5_is_fallback')}`)",
        f"- **% Plafon Oracle (`17.41%`):** `{_fmt(dec.get('pct_of_oracle_ceiling'), 1)}%`",
        "",
    ]

    if summary.get("stopped_after_fold") is not None:
        lines.append("## 1. Tahap 1 — LOSO Parsial (`--stop-after-fold`)")
        lines.append(
            f"- `stopped_after_fold={summary.get('stopped_after_fold')}`, "
            f"`completed_folds={summary.get('completed_folds', [])}`, "
            f"`fold0_catastrophic_dclean_thresh={summary.get('fold0_catastrophic_dclean_thresh', FOLD0_CATASTROPHIC_DCLEAN_THRESH)}`, "
            f"`fold0_catastrophic_filter_triggered={summary.get('fold0_catastrophic_filter_triggered')}`"
        )
        part_ser = summary.get("partial_per_series")
        if isinstance(part_ser, Mapping) and part_ser:
            lines.append(f"- `partial_per_series`: `{json.dumps(_sanitize_for_json(part_ser), sort_keys=True)}`")
        lines.append("")

    loso_c3 = summary.get("loso_c3")
    if isinstance(loso_c3, Mapping):
        lines.append("## 1. Tahap 1 — 4-Fold LOSO `CAL4` (Pool `C3`) & Stop-Gate OOF")
        lines.append(
            f"- Status: `{loso_c3.get('status')}`, `selected_lambda_clean={loso_c3.get('selected_lambda_clean')}`, "
            f"`selected_tau={loso_c3.get('selected_tau')}`"
        )
        per_ser = loso_c3.get("oof_per_series")
        if isinstance(per_ser, Mapping) and per_ser:
            lines.append(f"- `oof_per_series`: `{json.dumps(_sanitize_for_json(per_ser), sort_keys=True)}`")
        lines.append("")

    eval_h24 = summary.get("hold24_summaries")
    if isinstance(eval_h24, Mapping) and eval_h24:
        lines.append("## 2. Tahap 3 — Evaluasi Tunggal `hold24` (1080p Penuh, 0-GT, 0-Rollback)")
        lines.append("| Varian | Rec All Dmg | Net FM Rec | dLPIPS Clean | Line F1@1px | Temp Edge | Non-Reg | Valid |")
        lines.append("|---|---:|---:|---:|---:|---:|---|---|")
        for vname in ("base_s10", "C3_learned", "C5_learned"):
            if vname not in eval_h24:
                continue
            s = eval_h24[vname]
            nr = s.get("non_regression_vs_base")
            nr_s = "BASE" if not isinstance(nr, Mapping) else ("PASS" if nr.get("passed") else "FAIL")
            lines.append(
                f"| `{vname}` | {_fmt_pct(s.get('recovery_all_damaged'))} | "
                f"{_fmt_pct(s.get('net_flow_miss_recovery'))} | {_fmt(s.get('delta_lpips_clean'), 5)} | "
                f"{_fmt(s.get('line_f1_1px'))} | {_fmt(s.get('temporal_edge_err_vs_gt'))} | "
                f"{nr_s} | {'OK' if s.get('decisive_valid') else 'INVALID'} |"
            )
        lines.append("")
        c3_c5 = dec.get("c3_minus_c5_ci")
        if isinstance(c3_c5, Mapping):
            lines.append(
                f"- **Paired CI95 `C3_learned - C5_learned`:** mean=`{_fmt_pct(c3_c5.get('mean'))}`, "
                f"CI95=`[{_fmt_pct(c3_c5.get('ci95_lo'))}, {_fmt_pct(c3_c5.get('ci95_hi'))}]`, valid=`{c3_c5.get('valid')}`"
            )
            lines.append("")

    gtel = summary.get("gate_telemetry")
    if isinstance(gtel, Mapping) and gtel:
        lines.append("## 3. Distribusi Gate `g` & Kontribusi Kandidat `p`")
        lines.append(f"- `{json.dumps(_sanitize_for_json(gtel), sort_keys=True)}`")
        lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- Main Pipeline Orchestrator


def run_stage_b_pipeline(
    *,
    stage: str = "full",
    data_root: Path | str = DEFAULT_DATA_ROOT,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    out_dir: Optional[Path | str] = None,
    device: str = "cpu",
    dry_run_mock: bool = False,
    crop_size: int = DEFAULT_CROP_SIZE,
    microbatch_size: int = DEFAULT_MICROBATCH,
    grad_accum: int = DEFAULT_GRAD_ACCUM,
    seed: int = DEFAULT_SEED,
    bootstrap_b: int = DEFAULT_BOOTSTRAP_B,
    resume: bool = True,
    stop_after_fold: Optional[int] = None,
    bench_steps: int = 100,
    warmup_epochs: int = WARMUP_EPOCHS,
    main_epochs: int = MAIN_EPOCHS,
    lambda_clean_grid: Sequence[float] = DEFAULT_LAMBDA_CLEAN_GRID,
    tau_grid: Sequence[float] = DEFAULT_TAU_GRID,
    oof_vram_wait_timeout_sec: float = 600.0,
    oof_vram_poll_interval_sec: float = 10.0,
    # DI hooks for fast CPU unit tests
    cache_mod: Optional[Any] = None,
    selector_mod: Optional[Any] = None,
    arms_mod: Optional[Any] = None,
    oracle_mod: Optional[Any] = None,
    data_mod: Optional[Any] = None,
    metrics_mod: Optional[Any] = None,
    train_run_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    eval_ckpt_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    bench_step_override: Optional[Callable[[int, int, int], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run WF #27 Rev 2 Stage B pipeline (bench | loso | full | eval-only)."""
    if stage not in ("bench", "loso", "full", "eval-only"):
        raise ValueError(f"--stage wajib salah satu dari bench|loso|full|eval-only, diterima: {stage!r}")
    if stop_after_fold is not None:
        if isinstance(stop_after_fold, bool) or (not isinstance(stop_after_fold, int)) or (stop_after_fold < 0) or (stop_after_fold > 3):
            raise ValueError(
                f"--stop-after-fold wajib int dalam 0..3 (atau None), diterima: {stop_after_fold!r}"
            )
        if stage != "loso":
            raise ValueError(
                f"--stop-after-fold hanya diizinkan pada --stage loso, bukan --stage {stage!r}"
            )
    if int(bootstrap_b) < 1:
        raise ValueError(f"bootstrap_b wajib >= 1, diterima: {bootstrap_b}")
    if not bool(dry_run_mock):
        if int(seed) != DEFAULT_SEED:
            raise ValueError(f"Run resmi non-mock wajib --seed {DEFAULT_SEED}, diterima: {seed}")
        if stage != "bench" and int(bootstrap_b) != DEFAULT_BOOTSTRAP_B:
            raise ValueError(f"Run resmi non-mock non-bench wajib --bootstrap-b {DEFAULT_BOOTSTRAP_B}, diterima: {bootstrap_b}")
        if stage in ("bench", "full"):
            if int(bench_steps) != 100:
                raise ValueError(f"Run resmi non-mock --stage {stage} wajib --bench-steps 100, diterima: {bench_steps}")
            if (int(microbatch_size), int(grad_accum), int(crop_size)) != (
                DEFAULT_MICROBATCH,
                DEFAULT_GRAD_ACCUM,
                DEFAULT_CROP_SIZE,
            ):
                raise ValueError(
                    f"Run resmi non-mock --stage {stage} wajib (microbatch, grad_accum, crop_size)="
                    f"{(DEFAULT_MICROBATCH, DEFAULT_GRAD_ACCUM, DEFAULT_CROP_SIZE)}, "
                    f"diterima: {(int(microbatch_size), int(grad_accum), int(crop_size))}"
                )

    # Blocker #617: --dry-run-mock ALWAYS forces CPU
    eff_device = "cpu" if bool(dry_run_mock) else str(device)

    data_root_p = Path(data_root)
    out_dir_raw = Path(out_dir) if out_dir is not None else (data_root_p / DEFAULT_OUT_DIR_REL)

    mods = _lazy_import_stage_b_modules(
        need_cache=(cache_mod is None),
        need_selector=(selector_mod is None),
        need_arms=(arms_mod is None),
        need_oracle=(oracle_mod is None),
        need_data=(data_mod is None),
        need_metrics=(metrics_mod is None),
    )
    cm = cache_mod if cache_mod is not None else mods["cache"]
    sm = selector_mod if selector_mod is not None else mods["selector"]
    am = arms_mod if arms_mod is not None else mods["arms"]
    om = oracle_mod if oracle_mod is not None else mods["oracle"]
    dm = data_mod if data_mod is not None else mods["data"]
    mm = metrics_mod if metrics_mod is not None else mods["metrics"]

    # WF29 29C / Claude1 M4: cross-check selector_mod arch/norm/res_scale/aux_bce constants if exposed
    if hasattr(sm, "SELECTOR_ARCH_VERSION") and str(getattr(sm, "SELECTOR_ARCH_VERSION")) != SELECTOR_ARCH_VERSION:
        raise ValueError(
            f"selector_mod.SELECTOR_ARCH_VERSION mismatch "
            f"({getattr(sm, 'SELECTOR_ARCH_VERSION')!r} != {SELECTOR_ARCH_VERSION!r}) (Claude1 M4)."
        )
    if hasattr(sm, "SELECTOR_NORM_TYPE") and str(getattr(sm, "SELECTOR_NORM_TYPE")) != SELECTOR_NORM_TYPE:
        raise ValueError(
            f"selector_mod.SELECTOR_NORM_TYPE mismatch "
            f"({getattr(sm, 'SELECTOR_NORM_TYPE')!r} != {SELECTOR_NORM_TYPE!r}) (Claude1 M4)."
        )
    if hasattr(sm, "RES_BLOCK_SCALE"):
        sm_rs = getattr(sm, "RES_BLOCK_SCALE")
        if (not _is_finite_number(sm_rs)) or (abs(float(sm_rs) - float(RES_BLOCK_SCALE)) > 1e-9):
            raise ValueError(
                f"selector_mod.RES_BLOCK_SCALE mismatch ({sm_rs!r} != {RES_BLOCK_SCALE!r}) (WF29)."
            )
    if hasattr(sm, "AUX_GATE_BCE_W_POS"):
        sm_pos = getattr(sm, "AUX_GATE_BCE_W_POS")
        if (not _is_finite_number(sm_pos)) or (abs(float(sm_pos) - float(AUX_GATE_BCE_W_POS)) > 1e-9):
            raise ValueError(
                f"selector_mod.AUX_GATE_BCE_W_POS mismatch ({sm_pos!r} != {AUX_GATE_BCE_W_POS!r}) (WF29)."
            )
    if hasattr(sm, "AUX_GATE_BCE_W_NEG"):
        sm_neg = getattr(sm, "AUX_GATE_BCE_W_NEG")
        if (not _is_finite_number(sm_neg)) or (abs(float(sm_neg) - float(AUX_GATE_BCE_W_NEG)) > 1e-9):
            raise ValueError(
                f"selector_mod.AUX_GATE_BCE_W_NEG mismatch ({sm_neg!r} != {AUX_GATE_BCE_W_NEG!r}) (WF29)."
            )

    is_cuda_nonmock = (not bool(dry_run_mock)) and eff_device.lower().startswith("cuda")

    def _guard_cuda_free_vram(peak_mib: Any, *, context: str, wait_timeout_sec: float) -> None:
        if not is_cuda_nonmock:
            return
        if (not _is_finite_number(peak_mib)) or (float(peak_mib) <= 0.0):
            raise ValueError(
                f"{context}: peak VRAM referensi wajib finite > 0 pada non-mock CUDA, ditemukan {peak_mib!r} (#647)."
            )
        _assert_sufficient_cuda_free_vram(
            eff_device,
            required_free_mib=float(peak_mib) + 256.0,
            context=context,
            wait_timeout_sec=float(wait_timeout_sec),
            poll_interval_sec=float(oof_vram_poll_interval_sec),
            dry_run_mock=False,
        )

    safe_dir_fn = getattr(cm, "assert_safe_stage_b_dir", _assert_safe_stage_b_dir_local)
    safe_out_dir = safe_dir_fn(out_dir_raw, data_root=data_root_p)
    safe_cache_dir = safe_dir_fn(Path(cache_dir), data_root=data_root_p)
    safe_out_dir.mkdir(parents=True, exist_ok=True)
    safe_cache_dir.mkdir(parents=True, exist_ok=True)

    # Blocker Claude1 B1/M1 / Veren B2 / Codex #614: guard hold24 on ALL stages so bench/loso cannot overwrite opened artifacts!
    _assert_hold24_not_already_opened(safe_out_dir)

    code_sha = _code_files_sha256()
    flownet_sha = _resolve_backbone_flownet_sha256(data_root_p, dry_run_mock=bool(dry_run_mock))
    cuda_det_meta = _configure_stage_b_cuda_determinism_safe(cm, eff_device, dry_run_mock=bool(dry_run_mock))
    _train_fn = train_run_fn if train_run_fn is not None else _train_single_selector_run
    _eval_fn = eval_ckpt_fn if eval_ckpt_fn is not None else _evaluate_checkpoint_on_rows

    def _fn_accepts_kw(fn: Any, kw: str) -> bool:
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return False
        return (kw in params) or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    train_accepts_fsha = _fn_accepts_kw(_train_fn, "flownet_sha256")
    eval_accepts_fsha = _fn_accepts_kw(_eval_fn, "expected_flownet_sha256")
    train_accepts_det = _fn_accepts_kw(_train_fn, "cuda_determinism")
    eval_accepts_det = _fn_accepts_kw(_eval_fn, "expected_cuda_determinism")
    if not bool(dry_run_mock):
        if not train_accepts_fsha:
            raise ValueError("train_run_fn non-mock wajib menerima argumen flownet_sha256 (Claude1 M1).")
        if not eval_accepts_fsha:
            raise ValueError("eval_ckpt_fn non-mock wajib menerima argumen expected_flownet_sha256 (Claude1 M1).")
        if not train_accepts_det:
            raise ValueError("train_run_fn non-mock wajib menerima argumen cuda_determinism.")
        if not eval_accepts_det:
            raise ValueError("eval_ckpt_fn non-mock wajib menerima argumen expected_cuda_determinism.")
    _train_extra_kw: Dict[str, Any] = {}
    if train_accepts_fsha:
        _train_extra_kw["flownet_sha256"] = flownet_sha
    if train_accepts_det:
        _train_extra_kw["cuda_determinism"] = cuda_det_meta
    _eval_extra_kw: Dict[str, Any] = {}
    if eval_accepts_fsha:
        _eval_extra_kw["expected_flownet_sha256"] = flownet_sha
    if eval_accepts_det:
        _eval_extra_kw["expected_cuda_determinism"] = cuda_det_meta

    def _verify_eval_models_flownet_sha(eval_m_obj: Any) -> None:
        if bool(dry_run_mock):
            return
        disk_sha = _resolve_backbone_flownet_sha256(data_root_p, dry_run_mock=False)
        if disk_sha != flownet_sha:
            raise ValueError(
                f"flownet.pkl berubah di disk sebelum evaluasi hold24 ({disk_sha!r} != {flownet_sha!r}) (#633)."
            )
        if isinstance(eval_m_obj, Mapping):
            ck = eval_m_obj.get("checkpoints")
            if isinstance(ck, Mapping):
                if ck.get("pretrained_flownet_sha256") is not None and str(ck["pretrained_flownet_sha256"]) != flownet_sha:
                    raise ValueError("eval_models pretrained_flownet_sha256 tidak cocok dengan flownet_sha256 (#633).")
                if ck.get("pretrained_flownet"):
                    pf_path = Path(str(ck["pretrained_flownet"]))
                    if not pf_path.is_file():
                        raise ValueError(f"Path backbone eval_models tidak ditemukan: {pf_path} (#641).")
                    if _sha256_file(pf_path) != flownet_sha:
                        raise ValueError(f"SHA-256 {pf_path} tidak cocok dengan flownet_sha256 (#633).")

    dev56_csv = data_root_p / DEFAULT_DEV56_MANIFEST_REL
    if not dev56_csv.is_file():
        dev56_csv = data_root_p / "07_EVAL_RESULTS/m1_diag_anatomy_80/diagnosis_manifest_locked.csv"

    # ------------------------------------------------------------------ EVAL-ONLY MODE
    if stage == "eval-only":
        splits = dm.load_dev56_and_locked_splits(dev56_csv, allow_custom_counts=bool(dry_run_mock))
        hold24_rows: List[Dict[str, Any]] = list(splits["hold24"])
        dev56_sha = str(splits["manifest_sha256"])

        c3_ckpt = safe_out_dir / "checkpoints" / "C3_learned_final.pt"
        c5_ckpt = safe_out_dir / "checkpoints" / "C5_learned_final.pt"
        loso_meta_path = safe_out_dir / "stage2_refit_meta.json"

        # Blocker #615/#623/#632/#633: pre-validate BOTH checkpoints & meta BEFORE building eval_models & creating sentinel!
        preval = _prevalidate_hold24_checkpoints_and_meta(
            c3_ckpt,
            c5_ckpt,
            loso_meta_path,
            expected_code_sha256=code_sha,
            expected_dev56_sha256=dev56_sha,
            expected_dry_run_mock=bool(dry_run_mock),
            allowed_tau_grid=tau_grid,
            verify_torch_payload=((not bool(dry_run_mock)) or (eval_ckpt_fn is None)),
            selector_mod=sm,
            expected_flownet_sha256=flownet_sha,
            expected_cuda_determinism=cuda_det_meta,
        )
        s2_meta = preval["meta"]
        tau_c3 = float(s2_meta["tau_c3"])
        tau_c5 = float(s2_meta["tau_c5"])
        c5_is_fallback = bool(s2_meta.get("c5_is_fallback", False))

        # WF28 28C (#647): dynamic free-VRAM guard BEFORE build_precheck_v4_models & hold24 sentinel (fail-closed if peak <= 0)!
        _guard_cuda_free_vram(
            s2_meta.get("eval_2clip_peak_vram_mib"),
            context="stage3_hold24_eval_only",
            wait_timeout_sec=0.0,
        )

        # Veren M6 & #633: build eval_models & re-verify determinism + flownet SHA BEFORE writing hold24_opened.json!
        _configure_stage_b_cuda_determinism_safe(cm, eff_device, dry_run_mock=bool(dry_run_mock))
        eval_models = am.build_precheck_v4_models(data_root=data_root_p, device=eff_device, dry_run_mock=bool(dry_run_mock))
        _configure_stage_b_cuda_determinism_safe(cm, eff_device, dry_run_mock=bool(dry_run_mock))
        try:
            _verify_eval_models_flownet_sha(eval_models)
            _create_hold24_opened_sentinel_exclusive(
                safe_out_dir,
                {
                    "plan_digest_locked": PLAN_DIGEST_LOCKED,
                    "selector_arch_version": SELECTOR_ARCH_VERSION,
                    "selector_norm_type": SELECTOR_NORM_TYPE,
                    "res_block_scale": float(RES_BLOCK_SCALE),
                    "aux_gate_bce_weights": {"pos": float(AUX_GATE_BCE_W_POS), "neg": float(AUX_GATE_BCE_W_NEG)},
                    "code_sha256": code_sha,
                    "flownet_sha256": flownet_sha,
                    "cuda_determinism": cuda_det_meta,
                    "dev56_manifest_sha256": dev56_sha,
                    "c3_ckpt_sha256": preval["c3_ckpt_sha256"],
                    "c5_ckpt_sha256": preval["c5_ckpt_sha256"],
                    "stage": "eval-only",
                    "dry_run_mock": bool(dry_run_mock),
                },
            )
            ev_c3 = _eval_fn(
                c3_ckpt, hold24_rows, pool_name="C3", tau_values=[tau_c3], models=eval_models,
                data_root=data_root_p, device=eff_device, dry_run_mock=bool(dry_run_mock),
                cache_mod=cm, selector_mod=sm, arms_mod=am, metrics_mod=mm,
                split_label="hold24", expected_code_sha256=code_sha, **_eval_extra_kw,
            )
            ev_c5 = _eval_fn(
                c5_ckpt, hold24_rows, pool_name="C5", tau_values=[tau_c5], models=eval_models,
                data_root=data_root_p, device=eff_device, dry_run_mock=bool(dry_run_mock),
                cache_mod=cm, selector_mod=sm, arms_mod=am, metrics_mod=mm,
                split_label="hold24", expected_code_sha256=code_sha, **_eval_extra_kw,
            )
        finally:
            del eval_models
            _cleanup_cuda(eff_device)

        base_recs = ev_c3["base_records"]
        c3_recs = ev_c3["tau_records"][tau_c3]
        c5_recs = ev_c5["tau_records"][tau_c5]
        base_sum = om.aggregate_variant_metrics_v4(base_recs, base_records=None, n_bootstrap=int(bootstrap_b), seed=int(seed))
        c3_sum = om.aggregate_variant_metrics_v4(c3_recs, base_records=base_recs, n_bootstrap=int(bootstrap_b), seed=int(seed))
        c5_sum = om.aggregate_variant_metrics_v4(c5_recs, base_records=base_recs, n_bootstrap=int(bootstrap_b), seed=int(seed))
        decision = evaluate_stage_b_decision(
            base_summary=base_sum, c3_summary=c3_sum, c5_summary=c5_sum,
            c3_records=c3_recs, c5_records=c5_recs, c5_is_fallback=c5_is_fallback,
            n_bootstrap=int(bootstrap_b), seed=int(seed),
            paired_ratio_ci_fn=om.compute_paired_clip_ratio_diff_ci95,
        )
        summary = {
            "plan_digest_locked": PLAN_DIGEST_LOCKED,
            "selector_arch_version": SELECTOR_ARCH_VERSION,
            "selector_norm_type": SELECTOR_NORM_TYPE,
            "res_block_scale": float(RES_BLOCK_SCALE),
            "aux_gate_bce_weights": {"pos": float(AUX_GATE_BCE_W_POS), "neg": float(AUX_GATE_BCE_W_NEG)},
            "code_sha256": code_sha,
            "flownet_sha256": flownet_sha,
            "cuda_determinism": cuda_det_meta,
            "stage": "eval-only",
            "dry_run_mock": bool(dry_run_mock),
            "device": eff_device,
            "hold24_summaries": {"base_s10": base_sum, "C3_learned": c3_sum, "C5_learned": c5_sum},
            "gate_telemetry": {"C3_learned": _summarize_gate_telemetry(c3_recs), "C5_learned": _summarize_gate_telemetry(c5_recs)},
            "decision": decision,
        }
        _atomic_write_json(safe_out_dir / "stage_b_summary.json", summary)
        _atomic_write_csv(safe_out_dir / "stage_b_per_sample.csv", list(base_recs) + list(c3_recs) + list(c5_recs), CSV_FIELDNAMES)
        _atomic_write_text(safe_out_dir / "stage_b_report.md", render_stage_b_report_md(summary))
        return summary

    # Load sterile CAL4 rows & compute manifest SHA-256
    cal4_rows = cm.load_sterile_cal4_train_rows(
        data_root=data_root_p,
        enforce_exact_counts=(not bool(dry_run_mock)),
    )
    cal4_manifest_sha = _compute_rows_manifest_sha256(cal4_rows)

    # ------------------------------------------------------------------ STAGE 0: BENCH
    bench_json_path = safe_out_dir / "stage0_benchmark.json"
    bench_result: Optional[Dict[str, Any]] = None
    run_stage0_fresh = (stage == "bench") or (stage == "full" and ((not bool(resume)) or (not bench_json_path.is_file())))
    if run_stage0_fresh:
        bench_base_meta: Dict[str, Any] = {
            "plan_digest_locked": PLAN_DIGEST_LOCKED,
            "selector_arch_version": SELECTOR_ARCH_VERSION,
            "selector_norm_type": SELECTOR_NORM_TYPE,
            "res_block_scale": float(RES_BLOCK_SCALE),
            "aux_gate_bce_weights": {"pos": float(AUX_GATE_BCE_W_POS), "neg": float(AUX_GATE_BCE_W_NEG)},
            "code_sha256": code_sha,
            "flownet_sha256": flownet_sha,
            "cuda_determinism": cuda_det_meta,
            "cal4_manifest_sha256": cal4_manifest_sha,
            "dry_run_mock": bool(dry_run_mock),
            "device": eff_device,
            "seed": int(seed),
            "bench_steps": int(bench_steps),
            "initial_crop_size": int(crop_size),
            "initial_microbatch": int(microbatch_size),
            "initial_grad_accum": int(grad_accum),
        }

        def _write_terminal_oom_bench(oom_phase: str, err_msg: str, extra: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
            res_oom: Dict[str, Any] = {
                **bench_base_meta,
                "status": "BENCH_FAILED_VRAM",
                "oom_phase": str(oom_phase),
                "oom_error": str(err_msg),
                "fail_fast": True,
            }
            if extra:
                res_oom.update(dict(extra))
            _atomic_write_json(bench_json_path, res_oom)
            _atomic_write_text(safe_out_dir / "stage0_benchmark.md", render_stage0_benchmark_md(res_oom))
            return res_oom

        def _write_terminal_nonfinite_bench(nf_phase: str, err_msg: str, extra: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
            res_nf: Dict[str, Any] = {
                **bench_base_meta,
                "status": "BENCH_FAILED_NONFINITE",
                "nonfinite_phase": str(nf_phase),
                "nonfinite_error": str(err_msg),
                "fail_fast": True,
            }
            if extra:
                res_nf.update(dict(extra))
            _atomic_write_json(bench_json_path, res_nf)
            _atomic_write_text(safe_out_dir / "stage0_benchmark.md", render_stage0_benchmark_md(res_nf))
            return res_nf

        # Veren M4: immediately invalidate any stale BENCH_PASS on disk before running new bench!
        _atomic_write_json(bench_json_path, {**bench_base_meta, "status": "BENCH_IN_PROGRESS"})

        # Blocker #613 / Veren M1: stratified 16 unique triplets across CAL4 series -> 32 crops
        bench_rows = _select_stratified_bench_rows(cal4_rows, n=16)
        bench_cache_dir = safe_cache_dir / "bench_16"

        try:
            _configure_stage_b_cuda_determinism_safe(cm, eff_device, dry_run_mock=bool(dry_run_mock))
            ext_models = cm.build_stage_b_extractor_models(
                data_root=data_root_p, device=eff_device, dry_run_mock=bool(dry_run_mock)
            )
            _configure_stage_b_cuda_determinism_safe(cm, eff_device, dry_run_mock=bool(dry_run_mock))
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                _cleanup_cuda(eff_device)
                return _write_terminal_oom_bench("build_stage_b_extractor_models", str(exc))
            raise
        if (not bool(dry_run_mock)) and isinstance(ext_models, Mapping):
            ext_ck = ext_models.get("checkpoints")
            if isinstance(ext_ck, Mapping) and ext_ck.get("pretrained_flownet_sha256") is not None:
                if str(ext_ck["pretrained_flownet_sha256"]) != flownet_sha:
                    del ext_models
                    _cleanup_cuda(eff_device)
                    raise ValueError(
                        f"ext_models pretrained_flownet_sha256 mismatch "
                        f"({ext_ck['pretrained_flownet_sha256']!r} != {flownet_sha!r}) (#633)."
                    )
        try:
            t_ext0 = time.perf_counter()
            try:
                bench_idx = cm.extract_and_cache_cal4_crops(
                    bench_rows,
                    bench_cache_dir,
                    data_root=data_root_p,
                    device=eff_device,
                    dry_run_mock=bool(dry_run_mock),
                    crop_size=int(crop_size),
                    seed=int(seed),
                    limit_triplets=len(bench_rows),
                    resume=bool(resume),
                    models=ext_models,
                )
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    return _write_terminal_oom_bench("extract_and_cache_cal4_crops", str(exc))
                raise
            except ValueError as exc:
                msg = str(exc).lower()
                if any(tok in msg for tok in ("nan", "inf", "non-finite", "nonfinite")):
                    return _write_terminal_nonfinite_bench("extract_and_cache_cal4_crops", str(exc))
                raise
            bench_extract_sec = float(time.perf_counter() - t_ext0)
            try:
                parity = cm.verify_cache_fp16_vs_fp32_parity(
                    bench_rows,
                    bench_cache_dir,
                    data_root=data_root_p,
                    device=eff_device,
                    dry_run_mock=bool(dry_run_mock),
                    models=ext_models,
                    max_triplets=len(bench_rows),
                )
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    return _write_terminal_oom_bench("verify_cache_fp16_vs_fp32_parity", str(exc))
                raise
            except ValueError as exc:
                msg = str(exc).lower()
                if any(tok in msg for tok in ("nan", "inf", "non-finite", "nonfinite")):
                    return _write_terminal_nonfinite_bench("verify_cache_fp16_vs_fp32_parity", str(exc))
                raise
        finally:
            # Strict VRAM lifecycle: free ext_models BEFORE step-0, 100-step bench, and overfit!
            del ext_models
            _cleanup_cuda(eff_device)

        # Codex #629 & Claude1 M3: strict bool parity check & fail-fast
        if parity.get("passed") is not True:
            bench_result = {
                **bench_base_meta,
                "status": "BENCH_FAILED_PARITY",
                "n_bench_triplets": len(bench_rows),
                "n_bench_crops": len(bench_idx.get("records", [])),
                "parity": parity,
                "fail_fast": True,
            }
            _atomic_write_json(bench_json_path, bench_result)
            _atomic_write_text(safe_out_dir / "stage0_benchmark.md", render_stage0_benchmark_md(bench_result))
            return bench_result

        # Veren M1: query free/total CUDA VRAM right after ext_models freed to compute effective cap
        cuda_free_vram_start_mib, cuda_total_vram_mib = _query_cuda_free_total_mib(eff_device)
        if (
            (not bool(dry_run_mock))
            and eff_device.lower().startswith("cuda")
            and (cuda_free_vram_start_mib is not None)
            and math.isfinite(cuda_free_vram_start_mib)
        ):
            effective_vram_cap_mib = float(min(float(MAX_CUDA_VRAM_MIB), max(0.0, cuda_free_vram_start_mib - 256.0)))
        else:
            effective_vram_cap_mib = float(MAX_CUDA_VRAM_MIB)

        # Measure real disk I/O read speed & actual crop .npz size (Veren M2)
        crop_sizes_bytes: List[int] = []
        for rec in bench_idx["records"]:
            sz_b = 0
            for rk in ("inputs_relpath", "supervision_relpath"):
                rp = rec.get(rk)
                if rp:
                    fp = bench_cache_dir / str(rp)
                    if fp.is_file():
                        sz_b += int(fp.stat().st_size)
            if sz_b > 0:
                crop_sizes_bytes.append(sz_b)
        avg_crop_npz_mib = float((np.mean(crop_sizes_bytes) / (1024.0 * 1024.0)) if crop_sizes_bytes else 0.0)

        t_disk = time.perf_counter()
        bench_all_items = [
            cm.load_cache_item(bench_cache_dir, rec, include_supervision=True)
            for rec in bench_idx["records"]
        ]
        disk_load_sec_per_crop = float((time.perf_counter() - t_disk) / max(1, len(bench_all_items)))

        # Select 16 crops (1 per unique triplet_id) for overfit sanity
        overfit_16_items: List[Dict[str, Any]] = []
        seen_ov_tids = set()
        for rec, item in zip(bench_idx["records"], bench_all_items):
            tid = str(rec.get("triplet_id", ""))
            if tid not in seen_ov_tids and len(overfit_16_items) < 16:
                seen_ov_tids.add(tid)
                overfit_16_items.append(item)

        sup_dist = _summarize_cache_supervision_dist(bench_idx["records"])

        # Blocker #613 & #636: step-0 on ALL 32 crops + fail-closed non-finite & OOM terminal status
        try:
            step0_dclean = _measure_step0_delta_clean(
                bench_all_items,
                selector_mod=sm,
                device=eff_device,
                dry_run_mock=bool(dry_run_mock),
                bias_g=BIAS_G_PRIMARY,
            )
            step0_nonfinite = not math.isfinite(step0_dclean)
            step0_dclean_fb: Optional[float] = None
            if step0_nonfinite:
                selected_bias_g = BIAS_G_PRIMARY
            elif step0_dclean > STEP0_CLEAN_FALLBACK_THRESH:
                selected_bias_g = BIAS_G_FALLBACK
                step0_dclean_fb = _measure_step0_delta_clean(
                    bench_all_items,
                    selector_mod=sm,
                    device=eff_device,
                    dry_run_mock=bool(dry_run_mock),
                    bias_g=BIAS_G_FALLBACK,
                )
                if not math.isfinite(step0_dclean_fb):
                    step0_nonfinite = True
            else:
                selected_bias_g = BIAS_G_PRIMARY
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                return _write_terminal_oom_bench("_measure_step0_delta_clean", str(exc))
            raise

        # Codex #629: fail-fast if step-0 delta_clean is non-finite
        if step0_nonfinite:
            bench_result = {
                **bench_base_meta,
                "status": "BENCH_FAILED_NONFINITE",
                "n_bench_triplets": len(bench_rows),
                "n_bench_crops": len(bench_all_items),
                "parity": parity,
                "supervision_dist": sup_dist,
                "step0_delta_clean_primary": step0_dclean,
                "step0_delta_clean_fallback": step0_dclean_fb,
                "selected_bias_g": selected_bias_g,
                "cuda_free_vram_start_mib": cuda_free_vram_start_mib,
                "cuda_total_vram_mib": cuda_total_vram_mib,
                "effective_vram_cap_mib": effective_vram_cap_mib,
                "fail_fast": True,
            }
            _atomic_write_json(bench_json_path, bench_result)
            _atomic_write_text(safe_out_dir / "stage0_benchmark.md", render_stage0_benchmark_md(bench_result))
            return bench_result

        vram_bench = _run_100_step_vram_benchmark(
            bench_all_items,
            selector_mod=sm,
            device=eff_device,
            dry_run_mock=bool(dry_run_mock),
            bias_g=selected_bias_g,
            initial_crop_size=int(crop_size),
            initial_microbatch=int(microbatch_size),
            initial_grad_accum=int(grad_accum),
            n_steps=int(bench_steps),
            seed=int(seed),
            bench_step_override=bench_step_override,
            max_cuda_vram_mib=effective_vram_cap_mib,
        )
        if not bool(vram_bench.get("passed", False)):
            term_status = str(vram_bench.get("status", "BENCH_FAILED_VRAM"))
            if term_status not in ("BENCH_FAILED_VRAM", "BENCH_FAILED_NONFINITE"):
                term_status = "BENCH_FAILED_VRAM"
            bench_result = {
                **bench_base_meta,
                "status": term_status,
                "n_bench_triplets": len(bench_rows),
                "n_bench_crops": len(bench_all_items),
                "parity": parity,
                "supervision_dist": sup_dist,
                "step0_delta_clean_primary": step0_dclean,
                "step0_delta_clean_fallback": step0_dclean_fb,
                "selected_bias_g": selected_bias_g,
                "effective_crop_size": int(vram_bench.get("effective_crop_size", crop_size)),
                "effective_microbatch": int(vram_bench.get("effective_microbatch", microbatch_size)),
                "effective_grad_accum": int(vram_bench.get("effective_grad_accum", grad_accum)),
                "actual_opt_steps": int(vram_bench.get("actual_opt_steps", 0)),
                "amp_skipped_steps": int(vram_bench.get("amp_skipped_steps", 0)),
                "attempts_run": int(vram_bench.get("attempts_run", 0)),
                "peak_cuda_vram_mib": vram_bench.get("peak_cuda_vram_mib", float("nan")),
                "cuda_free_vram_start_mib": cuda_free_vram_start_mib,
                "cuda_total_vram_mib": cuda_total_vram_mib,
                "effective_vram_cap_mib": effective_vram_cap_mib,
                "vram_attempts": vram_bench.get("attempts", []),
                "fail_fast": True,
            }
            _atomic_write_json(bench_json_path, bench_result)
            _atomic_write_text(safe_out_dir / "stage0_benchmark.md", render_stage0_benchmark_md(bench_result))
            return bench_result

        eff_crop = int(vram_bench["effective_crop_size"])
        eff_mb = int(vram_bench["effective_microbatch"])
        eff_acc = int(vram_bench["effective_grad_accum"])

        # Blocker #618 / Veren M3: forward eff_crop, eff_mb, and save_state_path to run_overfit_16_crops_sanity!
        overfit_ckpt_path = safe_out_dir / "checkpoints" / "stage0_overfit_16.pt"
        margin_overfit = min(32, max(4, eff_crop // 8))
        ov_sig = inspect.signature(sm.run_overfit_16_crops_sanity).parameters
        ov_kwargs: Dict[str, Any] = {
            "pool_name": "C3",
            "device": eff_device,
            "dry_run_mock": bool(dry_run_mock),
            "bias_g": selected_bias_g,
            "lambda_clean": 1.0,
            "margin_px": margin_overfit,
            "seed": int(seed),
        }
        if "microbatch_size" in ov_sig:
            ov_kwargs["microbatch_size"] = eff_mb
        if "crop_size" in ov_sig:
            ov_kwargs["crop_size"] = eff_crop
        if "save_state_path" in ov_sig:
            ov_kwargs["save_state_path"] = overfit_ckpt_path
        if "lr" in ov_sig:
            ov_kwargs["lr"] = float(OVERFIT_16_LR)
        if "n_warmup_steps" in ov_sig:
            ov_kwargs["n_warmup_steps"] = 10 if bool(dry_run_mock) else int(OVERFIT_16_WARMUP_STEPS)
        try:
            overfit_res = sm.run_overfit_16_crops_sanity(overfit_16_items, **ov_kwargs)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                return _write_terminal_oom_bench("run_overfit_16_crops_sanity", str(exc))
            raise
        except ValueError as exc:
            msg = str(exc).lower()
            if any(tok in msg for tok in ("nan", "inf", "non-finite", "nonfinite")):
                return _write_terminal_nonfinite_bench("run_overfit_16_crops_sanity", str(exc))
            raise
        finally:
            # WF29 29C: release 448^2 cache segments immediately after overfit_16 (including on OOM/error)!
            _cleanup_cuda(eff_device)

        # Probe 2-clip steady-state full-frame eval VRAM + 5-key s10 v3-vs-v4 parity + GroupNorm full-vs-crop
        try:
            probe = _run_stage0_eval_and_s10_parity_probe(
                bench_rows[:2],
                data_root=data_root_p,
                device=eff_device,
                dry_run_mock=bool(dry_run_mock),
                bias_g=selected_bias_g,
                trained_state_path=overfit_ckpt_path if overfit_ckpt_path.is_file() else None,
                cache_mod=cm,
                selector_mod=sm,
                arms_mod=am,
                metrics_mod=mm,
            )
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                return _write_terminal_oom_bench(
                    "_run_stage0_eval_and_s10_parity_probe",
                    str(exc),
                    extra={"overfit_16": overfit_res},
                )
            raise
        if probe.get("oom") is True:
            return _write_terminal_oom_bench(
                "_run_stage0_eval_and_s10_parity_probe",
                str(probe.get("oom_error", "CUDA out of memory in eval/s10 probe")),
                extra={
                    "eval_2clip_peak_vram_mib": probe.get("eval_2clip_peak_vram_mib"),
                    "probe_entry_vram_diag": probe.get("probe_entry_vram_diag", {}),
                    "overfit_16": overfit_res,
                },
            )

        rec0 = bench_idx["records"][0] if bench_idx["records"] else {}
        diag_origin: Optional[Tuple[int, int]] = None
        if rec0:
            rec0_cs = int(rec0.get("crop_size", eff_crop))
            diag_off = _compute_even_center_crop_offset(rec0_cs, eff_crop, context="stage0_invariance_diag")
            diag_origin = (int(rec0.get("y0", 0)) + diag_off, int(rec0.get("x0", 0)) + diag_off)
        try:
            gn_diag = _measure_groupnorm_full_vs_crop_diag(
                bench_all_items,
                selector_mod=sm,
                device=eff_device,
                bias_g=selected_bias_g,
                trained_state_path=overfit_ckpt_path if overfit_ckpt_path.is_file() else None,
                full_frame_inputs_0gt=probe.get("full_inputs_0gt"),
                crop_origin_yx=diag_origin,
                crop_size=eff_crop,
                dry_run_mock=bool(dry_run_mock),
                cache_mod=cm,
            )
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                return _write_terminal_oom_bench(
                    "_measure_groupnorm_full_vs_crop_diag",
                    str(exc),
                    extra={
                        "overfit_16": overfit_res,
                        "eval_2clip_peak_vram_mib": probe.get("eval_2clip_peak_vram_mib"),
                        "probe_entry_vram_diag": probe.get("probe_entry_vram_diag", {}),
                    },
                )
            raise

        # Veren M2 + Claude1 M5: ETA includes extraction + compute + measured disk I/O + cold HDD 95 MiB/s floor + OOF eval
        bench_extract_sec_per_triplet = float(bench_extract_sec / max(1, len(bench_rows)))
        est_cache_extract_hours = float((1703.0 * bench_extract_sec_per_triplet) / 3600.0)
        est_loso_steps = (
            len(lambda_clean_grid)
            * len(DEV_CAL_SERIES)
            * (int(warmup_epochs) + int(main_epochs))
            * max(1, int(math.ceil(3406 * 0.75 / max(1, eff_mb * eff_acc))))
        )
        total_loso_crop_reads = float(eff_mb * eff_acc * est_loso_steps)
        est_disk_io_hours = float((total_loso_crop_reads * disk_load_sec_per_crop) / 3600.0)
        est_hdd_cold_io_hours_at_95mibs = float(
            (total_loso_crop_reads * avg_crop_npz_mib) / (HDD_COLD_READ_MIBS * 3600.0)
        )
        est_loso_compute_hours = float((vram_bench["sec_per_step"] * est_loso_steps) / 3600.0)
        est_loso_train_hours = float(est_loso_compute_hours + est_disk_io_hours)
        eval_clip_sec = max(float(probe["eval_1clip_sec"]), 0.5)
        est_oof_eval_hours = float((32.0 * eval_clip_sec * (1.0 + 0.25 * len(lambda_clean_grid) * len(tau_grid))) / 3600.0)
        est_loso_hours = float(est_loso_train_hours + est_oof_eval_hours)
        est_loso_hours_cold_hdd_total = float(
            est_cache_extract_hours + est_loso_compute_hours + est_hdd_cold_io_hours_at_95mibs + est_oof_eval_hours
        )

        s10_parity_info = probe.get("s10_v3_vs_v4_parity", {})
        s10_avail = s10_parity_info.get("available") is True
        s10_pass = s10_parity_info.get("passed") is True
        s10_failed = (not (s10_avail and s10_pass)) if (not bool(dry_run_mock)) else (s10_avail and (not s10_pass))
        # Hardening #657: NO silent fallback from eval_2clip_peak_vram_mib -> eval_1clip_peak_vram_mib on non-mock CUDA!
        raw_eval2 = probe.get("eval_2clip_peak_vram_mib")
        if raw_eval2 is None:
            eval2_vram = float("nan") if is_cuda_nonmock else 0.0
        else:
            eval2_vram = float(raw_eval2)
        eval_vram_exceeded = (
            is_cuda_nonmock
            and ((not math.isfinite(eval2_vram)) or (eval2_vram <= 0.0) or (eval2_vram > effective_vram_cap_mib))
        )

        bench_status = "BENCH_PASS"
        if step0_nonfinite:
            bench_status = "BENCH_FAILED_NONFINITE"
        elif parity.get("passed") is not True:
            bench_status = "BENCH_FAILED_PARITY"
        elif eval_vram_exceeded:
            bench_status = "BENCH_FAILED_VRAM"
        elif s10_failed:
            bench_status = "BENCH_FAILED_S10_PARITY"
        elif isinstance(overfit_res, Mapping) and (overfit_res.get("max_abs_conv_act_nonfinite") is True):
            bench_status = "BENCH_FAILED_NONFINITE"
        elif not bool(overfit_res.get("passed", False)):
            bench_status = "BENCH_FAILED_OVERFIT"
        elif gn_diag.get("strict_passed") is not True:
            bench_status = "BENCH_FAILED_CROP_FULL_INVARIANCE"
        elif gn_diag.get("live_passed") is not True:
            bench_status = "BENCH_FAILED_CROP_FULL_TF32_DRIFT"

        # Blocker #663 + #667: on non-mock, enforce shared _validate_overfit_16_for_gate BEFORE BENCH_PASS (blocks --stage full too!)
        overfit_16_gate_error: Optional[str] = None
        if (not bool(dry_run_mock)) and bench_status == "BENCH_PASS":
            try:
                _validate_overfit_16_for_gate(overfit_res, context="Stage 0 (overfit_16)")
            except ValueError as exc:
                overfit_16_gate_error = str(exc)
                if isinstance(overfit_res, Mapping) and (overfit_res.get("max_abs_conv_act_nonfinite") is True):
                    bench_status = "BENCH_FAILED_NONFINITE"
                else:
                    bench_status = "BENCH_FAILED_OVERFIT"

        bench_result = {
            **bench_base_meta,
            "status": bench_status,
            "overfit_16_gate_error": overfit_16_gate_error,
            "n_bench_triplets": len(bench_rows),
            "n_bench_crops": len(bench_all_items),
            "parity": parity,
            "supervision_dist": sup_dist,
            "crop_full_invariance_diag": gn_diag,
            "groupnorm_full_vs_crop_diag": gn_diag,
            "eval_1clip_sec": probe["eval_1clip_sec"],
            "eval_1clip_peak_vram_mib": probe["eval_1clip_peak_vram_mib"],
            "eval_2clip_peak_vram_mib": eval2_vram,
            "probe_entry_vram_diag": probe.get("probe_entry_vram_diag", {}),
            "probe_fullframe_metrics_diag": probe.get("probe_fullframe_metrics_diag", []),
            "s10_v3_vs_v4_parity": probe["s10_v3_vs_v4_parity"],
            "step0_delta_clean_primary": step0_dclean,
            "step0_delta_clean_fallback": step0_dclean_fb,
            "selected_bias_g": selected_bias_g,
            "effective_crop_size": eff_crop,
            "effective_microbatch": eff_mb,
            "effective_grad_accum": eff_acc,
            "actual_opt_steps": int(vram_bench.get("actual_opt_steps", int(bench_steps))),
            "amp_skipped_steps": int(vram_bench.get("amp_skipped_steps", 0)),
            "attempts_run": int(vram_bench.get("attempts_run", int(bench_steps))),
            "peak_cuda_vram_mib": vram_bench["peak_cuda_vram_mib"],
            "cuda_free_vram_start_mib": cuda_free_vram_start_mib,
            "cuda_total_vram_mib": cuda_total_vram_mib,
            "effective_vram_cap_mib": effective_vram_cap_mib,
            "sec_per_step": vram_bench["sec_per_step"],
            "bench_extract_sec": bench_extract_sec,
            "bench_extract_sec_per_triplet": bench_extract_sec_per_triplet,
            "bench_extract_n_cache_hits": int(bench_idx.get("n_cache_hits", 0)),
            "bench_extract_eta_is_resumed_cache": bool(int(bench_idx.get("n_cache_hits", 0)) > 0),
            "est_cache_extract_hours": est_cache_extract_hours,
            "disk_load_sec_per_crop": disk_load_sec_per_crop,
            "avg_crop_npz_mib": avg_crop_npz_mib,
            "est_disk_io_hours": est_disk_io_hours,
            "est_hdd_cold_io_hours_at_95mibs": est_hdd_cold_io_hours_at_95mibs,
            "est_loso_train_hours": est_loso_train_hours,
            "est_oof_eval_hours": est_oof_eval_hours,
            "est_loso_hours": est_loso_hours,
            "est_loso_hours_cold_hdd_total": est_loso_hours_cold_hdd_total,
            "vram_attempts": vram_bench.get("attempts", []),
            "overfit_16": overfit_res,
        }
        _atomic_write_json(bench_json_path, bench_result)
        _atomic_write_text(safe_out_dir / "stage0_benchmark.md", render_stage0_benchmark_md(bench_result))
        if stage == "bench" or bench_status != "BENCH_PASS":
            return bench_result
    else:
        # Blocker #612/#624/#631/#633 / WF29 Rev 4: --stage loso AND --stage full --resume MUST validate BENCH_PASS gate!
        if (stage == "full") or (not bool(dry_run_mock)) or bench_json_path.is_file():
            bench_result = _validate_stage0_benchmark_gate(
                bench_json_path,
                dry_run_mock=bool(dry_run_mock),
                code_sha256=code_sha,
                cal4_manifest_sha256=cal4_manifest_sha,
                expected_device=eff_device,
                expected_flownet_sha256=flownet_sha,
                expected_cuda_determinism=cuda_det_meta,
            )

    eff_crop = int(bench_result["effective_crop_size"]) if bench_result else int(crop_size)
    eff_mb = int(bench_result["effective_microbatch"]) if bench_result else int(microbatch_size)
    eff_acc = int(bench_result["effective_grad_accum"]) if bench_result else int(grad_accum)
    selected_bias_g = float(bench_result["selected_bias_g"]) if bench_result else BIAS_G_PRIMARY

    splits = dm.load_dev56_and_locked_splits(dev56_csv, allow_custom_counts=bool(dry_run_mock))
    cal32_rows: List[Dict[str, Any]] = list(splits["cal32"])
    hold24_rows: List[Dict[str, Any]] = list(splits["hold24"])
    dev56_sha = str(splits["manifest_sha256"])

    # ------------------------------------------------------------------ STAGE 1: 4-FOLD LOSO (C3) + STOP-GATE
    # Strict VRAM lifecycle: extract full cache, then IMMEDIATELY delete ext_models before training!
    _configure_stage_b_cuda_determinism_safe(cm, eff_device, dry_run_mock=bool(dry_run_mock))
    ext_models = cm.build_stage_b_extractor_models(
        data_root=data_root_p, device=eff_device, dry_run_mock=bool(dry_run_mock)
    )
    _configure_stage_b_cuda_determinism_safe(cm, eff_device, dry_run_mock=bool(dry_run_mock))
    try:
        full_cache_idx = cm.extract_and_cache_cal4_crops(
            cal4_rows,
            safe_cache_dir,
            data_root=data_root_p,
            device=eff_device,
            dry_run_mock=bool(dry_run_mock),
            crop_size=eff_crop,
            seed=int(seed),
            limit_triplets=0,
            resume=bool(resume),
            models=ext_models,
        )
    finally:
        del ext_models
        _cleanup_cuda(eff_device)

    # Blocker #633: verify full cache fingerprint flownet_sha256 matches current backbone
    cache_fp = full_cache_idx.get("fingerprint", {})
    if isinstance(cache_fp, Mapping) and ("flownet_sha256" in cache_fp):
        if str(cache_fp.get("flownet_sha256", "")) != flownet_sha:
            raise ValueError(
                f"Fingerprint cache flownet_sha256 tidak cocok "
                f"({cache_fp.get('flownet_sha256')!r} != {flownet_sha!r}) (#633)."
            )
    elif not bool(dry_run_mock):
        raise ValueError("Fingerprint cache tidak memiliki flownet_sha256 pada run non-mock (#633).")

    all_cache_records: List[Dict[str, Any]] = list(full_cache_idx["records"])
    cache_fp_sha = _canonical_json_sha256(cache_fp if isinstance(cache_fp, Mapping) else {})
    lam_grid_floats = [float(lam) for lam in lambda_clean_grid]
    tau_grid_floats = [float(t) for t in tau_grid]
    loso_common_prov: Dict[str, Any] = {
        "plan_digest_locked": PLAN_DIGEST_LOCKED,
        "selector_arch_version": SELECTOR_ARCH_VERSION,
        "selector_norm_type": SELECTOR_NORM_TYPE,
        "res_block_scale": float(RES_BLOCK_SCALE),
        "aux_gate_bce_weights": {"pos": float(AUX_GATE_BCE_W_POS), "neg": float(AUX_GATE_BCE_W_NEG)},
        "code_sha256": code_sha,
        "flownet_sha256": flownet_sha,
        "cuda_determinism": cuda_det_meta,
        "cal4_manifest_sha256": cal4_manifest_sha,
        "dev56_manifest_sha256": dev56_sha,
        "cache_fingerprint_sha256": cache_fp_sha,
        "dry_run_mock": bool(dry_run_mock),
        "device": eff_device,
        "seed": int(seed),
        "effective_crop_size": int(eff_crop),
        "effective_microbatch": int(eff_mb),
        "effective_grad_accum": int(eff_acc),
        "selected_bias_g": float(selected_bias_g),
        "warmup_epochs": int(warmup_epochs),
        "main_epochs": int(main_epochs),
        "bootstrap_b": int(bootstrap_b),
        "lambda_clean_grid": list(lam_grid_floats),
        "tau_grid": list(tau_grid_floats),
    }

    def _run_4fold_loso_for_pool(
        pool_name: str,
        *,
        allow_fallback: bool,
        stop_after_fold_idx: Optional[int] = None,
    ) -> Dict[str, Any]:
        oof_grid_summaries: Dict[Tuple[float, float], Dict[str, Any]] = {}
        oof_per_series_grid: Dict[str, Dict[Tuple[float, float], Dict[str, Any]]] = {}
        lam_list = list(lam_grid_floats)
        tau_list = list(tau_grid_floats)
        oof_base_all: List[Dict[str, Any]] = []
        oof_lam_tau_all: Dict[float, Dict[float, List[Dict[str, Any]]]] = {
            lam_f: {t_f: [] for t_f in tau_list} for lam_f in lam_list
        }
        completed_folds: List[int] = []
        partial_per_series: Dict[str, Any] = {}

        for fold_idx, val_series in enumerate(DEV_CAL_SERIES):
            fold_train = [r for r in all_cache_records if str(r.get("series", "")).upper() != val_series]
            fold_val_rows = [r for r in cal32_rows if str(r.get("Series_Group_ID", r.get("series", ""))).upper() == val_series]

            # Claude1 M2: fail-closed HOLD on missing/incomplete fold in non-mock (never silent continue!)
            if (not fold_train) or (not fold_val_rows):
                if not bool(dry_run_mock):
                    return {
                        **loso_common_prov,
                        "pool_name": pool_name,
                        "status": "HOLD",
                        "valid": False,
                        "passed_stop_gate": False,
                        "is_fallback": False,
                        "aborted_hold": True,
                        "hold_reason": f"incomplete_oof_fold:{val_series}",
                        "selected_lambda_clean": None,
                        "selected_tau": None,
                        "oof_per_series": {},
                    }
                continue

            expected_val_cids = sorted(
                {
                    str(r.get("clip_id", r.get("Clip_ID", ""))).strip()
                    for r in fold_val_rows
                    if str(r.get("clip_id", r.get("Clip_ID", ""))).strip()
                }
            )
            fold_json_p = _loso_fold_json_path(safe_out_dir, pool_name, fold_idx)

            if bool(resume) and fold_json_p.is_file():
                loaded_fold = _validate_and_load_loso_fold_artifact(
                    fold_json_p,
                    out_dir=safe_out_dir,
                    expected_prov=loso_common_prov,
                    pool_name=pool_name,
                    fold_idx=fold_idx,
                    val_series=val_series,
                    expected_val_clip_ids=expected_val_cids,
                    oracle_mod=om,
                    context=f"Resume LOSO fold ({fold_json_p.name})",
                )
                fold_base_recs = loaded_fold["base_records"]
                fold_lam_tau_recs = loaded_fold["per_lam_tau_records"]
                oof_per_series_grid[val_series] = loaded_fold["fold_grid_summary"]
                fold_min_dcln = float(loaded_fold["fold_min_delta_lpips_clean"])
                fold_max_rec = float(loaded_fold["fold_max_recovery_all_damaged"])
                oof_base_all.extend(fold_base_recs)
                for lam_f in lam_list:
                    for t_f in tau_list:
                        oof_lam_tau_all[lam_f][t_f].extend(fold_lam_tau_recs[lam_f][t_f])
                fold_src = "RESUMED"
            else:
                # Veren M3: on resume=False, remove stale fold JSON BEFORE training overwrites checkpoints!
                if not bool(resume):
                    fold_json_p.unlink(missing_ok=True)
                # WF28 28C Point 1 (#647/#652): dynamic free-VRAM guard before fold training using max(train_peak, eval2_peak) + 256
                if is_cuda_nonmock:
                    tr_peak_fold = bench_result.get("peak_cuda_vram_mib") if isinstance(bench_result, Mapping) else None
                    ev2_peak_fold = bench_result.get("eval_2clip_peak_vram_mib") if isinstance(bench_result, Mapping) else None
                    if (not _is_finite_number(tr_peak_fold)) or (float(tr_peak_fold) <= 0.0):
                        raise ValueError(
                            f"loso_{pool_name}_fold{fold_idx}_{val_series}_train: "
                            f"peak_cuda_vram_mib wajib finite > 0 pada non-mock CUDA, ditemukan {tr_peak_fold!r} (#652)."
                        )
                    if (not _is_finite_number(ev2_peak_fold)) or (float(ev2_peak_fold) <= 0.0):
                        raise ValueError(
                            f"loso_{pool_name}_fold{fold_idx}_{val_series}_train: "
                            f"eval_2clip_peak_vram_mib wajib finite > 0 pada non-mock CUDA, ditemukan {ev2_peak_fold!r} (#652)."
                        )
                    # Hardening #658: wait=0 ONLY for C3 fold 0; retry with oof_vram_wait_timeout_sec for C3 fold>=1 & all C5!
                    prefold_wait = 0.0 if (pool_name == "C3" and fold_idx == 0) else float(oof_vram_wait_timeout_sec)
                    _guard_cuda_free_vram(
                        max(float(tr_peak_fold), float(ev2_peak_fold)),
                        context=f"loso_{pool_name}_fold{fold_idx}_{val_series}_train",
                        wait_timeout_sec=prefold_wait,
                    )

                # Train all lambda_clean for this fold with NO eval_models in VRAM
                fold_ckpts: List[Tuple[float, Path]] = []
                for lam_f in lam_list:
                    ckpt_p = safe_out_dir / "checkpoints" / f"{pool_name}_lam{lam_f:.1f}_fold{fold_idx}_{val_series}.pt"
                    tr = _train_fn(
                        fold_train,
                        cache_dir=safe_cache_dir,
                        cache_mod=cm,
                        selector_mod=sm,
                        pool_name=pool_name,
                        lambda_clean=lam_f,
                        bias_g=selected_bias_g,
                        crop_size=eff_crop,
                        microbatch=eff_mb,
                        grad_accum=eff_acc,
                        warmup_epochs=int(warmup_epochs),
                        main_epochs=int(main_epochs),
                        device=eff_device,
                        dry_run_mock=bool(dry_run_mock),
                        seed=int(seed) + fold_idx,
                        ckpt_path=ckpt_p,
                        code_sha256=code_sha,
                        **_train_extra_kw,
                    )
                    if tr.get("aborted_hold", False):
                        return {
                            **loso_common_prov,
                            "pool_name": pool_name,
                            "status": "HOLD",
                            "valid": False,
                            "passed_stop_gate": False,
                            "is_fallback": False,
                            "aborted_hold": True,
                            "hold_reason": str(tr.get("hold_reason", "train_aborted_hold")),
                            "selected_lambda_clean": None,
                            "selected_tau": None,
                            "oof_per_series": {},
                        }
                    fold_ckpts.append((lam_f, Path(tr["ckpt_path"])))

                # WF28 28C Point 2 (#647): dynamic free-VRAM guard with retry BEFORE build_precheck_v4_models for OOF eval
                _guard_cuda_free_vram(
                    bench_result.get("eval_2clip_peak_vram_mib") if isinstance(bench_result, Mapping) else None,
                    context=f"loso_{pool_name}_fold{fold_idx}_{val_series}_oof_eval",
                    wait_timeout_sec=float(oof_vram_wait_timeout_sec),
                )

                # Build eval_models locally ONLY for fold evaluation, then immediately free VRAM!
                _configure_stage_b_cuda_determinism_safe(cm, eff_device, dry_run_mock=bool(dry_run_mock))
                eval_models_local = am.build_precheck_v4_models(
                    data_root=data_root_p, device=eff_device, dry_run_mock=bool(dry_run_mock)
                )
                _configure_stage_b_cuda_determinism_safe(cm, eff_device, dry_run_mock=bool(dry_run_mock))
                fold_base_recs: List[Dict[str, Any]] = []
                fold_lam_tau_recs: Dict[float, Dict[float, List[Dict[str, Any]]]] = {
                    lam_f: {t_f: [] for t_f in tau_list} for lam_f in lam_list
                }
                try:
                    if eval_ckpt_fn is None:
                        ev_shared = _evaluate_checkpoints_shared_arms_on_rows(
                            fold_ckpts,
                            fold_val_rows,
                            pool_name=pool_name,
                            tau_values=tau_list,
                            models=eval_models_local,
                            data_root=data_root_p,
                            device=eff_device,
                            dry_run_mock=bool(dry_run_mock),
                            cache_mod=cm,
                            selector_mod=sm,
                            arms_mod=am,
                            metrics_mod=mm,
                            split_label=f"oof_{val_series}",
                            expected_code_sha256=code_sha,
                            expected_flownet_sha256=flownet_sha,
                            expected_cuda_determinism=cuda_det_meta,
                        )
                        fold_base_recs = list(ev_shared["base_records"])
                        for lam_f, _ in fold_ckpts:
                            for t_f in tau_list:
                                fold_lam_tau_recs[lam_f][t_f] = list(ev_shared["per_lam_tau_records"][lam_f][t_f])
                    else:
                        base_added = False
                        for lam_f, ckpt_path_f in fold_ckpts:
                            ev = _eval_fn(
                                ckpt_path_f,
                                fold_val_rows,
                                pool_name=pool_name,
                                tau_values=tau_list,
                                models=eval_models_local,
                                data_root=data_root_p,
                                device=eff_device,
                                dry_run_mock=bool(dry_run_mock),
                                cache_mod=cm,
                                selector_mod=sm,
                                arms_mod=am,
                                metrics_mod=mm,
                                split_label=f"oof_{val_series}",
                                expected_code_sha256=code_sha,
                                **_eval_extra_kw,
                            )
                            if not base_added:
                                fold_base_recs = list(ev["base_records"])
                                base_added = True
                            for t_f in tau_list:
                                fold_lam_tau_recs[lam_f][t_f] = list(ev["tau_records"][t_f])
                finally:
                    del eval_models_local
                    _cleanup_cuda(eff_device)

                oof_base_all.extend(fold_base_recs)
                oof_per_series_grid[val_series] = {}
                for lam_f in lam_list:
                    for t_f in tau_list:
                        oof_lam_tau_all[lam_f][t_f].extend(fold_lam_tau_recs[lam_f][t_f])
                        oof_per_series_grid[val_series][(lam_f, t_f)] = om.aggregate_variant_metrics_v4(
                            fold_lam_tau_recs[lam_f][t_f],
                            base_records=fold_base_recs,
                            n_bootstrap=int(bootstrap_b),
                            seed=int(seed),
                        )

                fold_grid_serialized = {
                    f"lam={lam_f}|tau={t_f}": oof_per_series_grid[val_series][(lam_f, t_f)]
                    for lam_f in lam_list
                    for t_f in tau_list
                }
                dcln_vals_f = [
                    float(v["delta_lpips_clean"])
                    for v in fold_grid_serialized.values()
                    if _is_finite_number(v.get("delta_lpips_clean"))
                ]
                rec_vals_f = [
                    float(v["recovery_all_damaged"])
                    for v in fold_grid_serialized.values()
                    if _is_finite_number(v.get("recovery_all_damaged"))
                ]
                fold_min_dcln = float(min(dcln_vals_f)) if dcln_vals_f else float("nan")
                fold_max_rec = float(max(rec_vals_f)) if rec_vals_f else float("nan")

                fold_has_nonfinite = (
                    any(r.get("raw_nonfinite") is not False for r in fold_base_recs)
                    or any(
                        r.get("raw_nonfinite") is not False
                        for lam_f in lam_list
                        for t_f in tau_list
                        for r in fold_lam_tau_recs[lam_f][t_f]
                    )
                )
                if fold_has_nonfinite:
                    # Claude1/Veren M2: NEVER write complete=True fold JSON when any record is raw_nonfinite; remove stale file if any
                    fold_json_p.unlink(missing_ok=True)
                    fold_src = "DONE_NONFINITE"
                else:
                    fold_ckpt_meta = [
                        {"lambda_clean": float(lam_f), "path": str(ckpt_p), "sha256": _sha256_file(ckpt_p)}
                        for lam_f, ckpt_p in fold_ckpts
                    ]
                    fold_payload = {
                        **loso_common_prov,
                        "pool_name": pool_name,
                        "fold_idx": int(fold_idx),
                        "val_series": str(val_series),
                        "expected_val_clip_ids": expected_val_cids,
                        "checkpoints": fold_ckpt_meta,
                        "complete": True,
                        "base_records": fold_base_recs,
                        "per_lam_tau_records": {
                            f"lam={lam_f}|tau={t_f}": fold_lam_tau_recs[lam_f][t_f]
                            for lam_f in lam_list
                            for t_f in tau_list
                        },
                        "fold_grid_summary": fold_grid_serialized,
                        "fold_min_delta_lpips_clean": fold_min_dcln,
                        "fold_max_recovery_all_damaged": fold_max_rec,
                    }
                    _atomic_write_json(fold_json_p, fold_payload)
                    fold_src = "DONE"

            completed_folds.append(int(fold_idx))
            fold_grid_dict_out = {
                f"lam={lam_f}|tau={t_f}": oof_per_series_grid[val_series][(lam_f, t_f)]
                for lam_f in lam_list
                for t_f in tau_list
            }
            partial_per_series[val_series] = {
                "fold_idx": int(fold_idx),
                "source": fold_src,
                "fold_min_delta_lpips_clean": fold_min_dcln,
                "fold_max_recovery_all_damaged": fold_max_rec,
                "fold_grid_summary": fold_grid_dict_out,
            }
            print(
                f"[WF29 LOSO] pool={pool_name} fold={fold_idx} series={val_series} "
                f"status={fold_src} min_dcln={_fmt(fold_min_dcln, 5)} max_rec={_fmt_pct(fold_max_rec)} "
                f"n_clips={len(expected_val_cids)}",
                file=sys.stderr,
            )

            if (stop_after_fold_idx is not None) and (0 <= int(stop_after_fold_idx) < 3) and (fold_idx >= int(stop_after_fold_idx)):
                fold0_entry = partial_per_series.get(DEV_CAL_SERIES[0], {})
                fold0_grid = fold0_entry.get("fold_grid_summary", {}) if isinstance(fold0_entry, Mapping) else {}
                if isinstance(fold0_grid, Mapping) and len(fold0_grid) > 0:
                    f0_dclns = [v.get("delta_lpips_clean") for v in fold0_grid.values() if isinstance(v, Mapping)]
                    fold0_catastrophic_triggered = (
                        len(f0_dclns) == len(fold0_grid)
                        and all(_is_finite_number(dv) and (float(dv) > float(FOLD0_CATASTROPHIC_DCLEAN_THRESH)) for dv in f0_dclns)
                    )
                else:
                    fold0_catastrophic_triggered = False
                return {
                    **loso_common_prov,
                    "pool_name": pool_name,
                    "partial_stopped": True,
                    "stopped_after_fold": int(stop_after_fold_idx),
                    "completed_folds": list(completed_folds),
                    "partial_per_series": partial_per_series,
                    "fold0_catastrophic_dclean_thresh": float(FOLD0_CATASTROPHIC_DCLEAN_THRESH),
                    "fold0_catastrophic_filter_triggered": bool(fold0_catastrophic_triggered),
                }

        # Claude1 M2: verify exact 32 unique OOF clip_ids across 4 series in non-mock
        unique_oof_cids = {str(r.get("clip_id", "")).strip() for r in oof_base_all if str(r.get("clip_id", "")).strip()}
        if (not bool(dry_run_mock)) and (len(oof_per_series_grid) != 4 or len(unique_oof_cids) != 32):
            return {
                **loso_common_prov,
                "pool_name": pool_name,
                "status": "HOLD",
                "valid": False,
                "passed_stop_gate": False,
                "is_fallback": False,
                "aborted_hold": True,
                "hold_reason": f"incomplete_oof_coverage:series={len(oof_per_series_grid)},clips={len(unique_oof_cids)}",
                "selected_lambda_clean": None,
                "selected_tau": None,
                "oof_per_series": {},
            }

        for lam_f in lam_list:
            for t_f in tau_list:
                oof_grid_summaries[(lam_f, t_f)] = om.aggregate_variant_metrics_v4(
                    oof_lam_tau_all[lam_f][t_f],
                    base_records=oof_base_all,
                    n_bootstrap=int(bootstrap_b),
                    seed=int(seed),
                )

        sel = select_best_oof_config(oof_grid_summaries, allow_fallback=allow_fallback)
        sel = {**loso_common_prov, "pool_name": pool_name, **sel}
        sel["oof_grid"] = {f"lam={k[0]}|tau={k[1]}": v for k, v in oof_grid_summaries.items()}

        # Populate oof_per_series (selected config + per-series breakdown)
        sel_lam = sel.get("selected_lambda_clean")
        sel_tau = sel.get("selected_tau")
        oof_per_series: Dict[str, Any] = {}
        for ser, cfg_map in oof_per_series_grid.items():
            if sel_lam is not None and sel_tau is not None and (float(sel_lam), float(sel_tau)) in cfg_map:
                oof_per_series[ser] = cfg_map[(float(sel_lam), float(sel_tau))]
            else:
                oof_per_series[ser] = {f"lam={k[0]}|tau={k[1]}": v for k, v in cfg_map.items()}
        sel["oof_per_series"] = oof_per_series
        sel["completed_folds"] = list(completed_folds)
        sel["n_oof_unique_clips"] = len(unique_oof_cids)
        sel["aborted_hold"] = (sel["status"] == "HOLD")
        return sel

    loso_c3_json_path = safe_out_dir / "stage1_loso_c3.json"
    if stage == "full" and bool(resume) and loso_c3_json_path.is_file():
        loso_c3 = _validate_loso_result_for_reuse(
            loso_c3_json_path,
            out_dir=safe_out_dir,
            expected_prov=loso_common_prov,
            pool_name="C3",
            allow_fallback=False,
            cal32_rows=cal32_rows,
            oracle_mod=om,
            context="Stage 1 reuse (stage1_loso_c3.json)",
        )
        print(
            f"[WF29 LOSO] pool=C3 status=REUSED_STAGE1_JSON verdict={loso_c3.get('status')} "
            f"lam={loso_c3.get('selected_lambda_clean')} tau={loso_c3.get('selected_tau')}",
            file=sys.stderr,
        )
    else:
        # Veren M3: on resume=False, remove stale stage1_loso_c3.json BEFORE starting fresh LOSO C3!
        if not bool(resume):
            loso_c3_json_path.unlink(missing_ok=True)
        loso_c3 = _run_4fold_loso_for_pool(
            "C3",
            allow_fallback=False,
            stop_after_fold_idx=(stop_after_fold if stage == "loso" else None),
        )
        if loso_c3.get("partial_stopped") is True:
            decision = {
                "verdict": "LOSO_PARTIAL_STOPPED_AFTER_FOLD",
                "reason": (
                    f"LOSO C3 dihentikan parsial setelah fold {loso_c3['stopped_after_fold']} "
                    f"(completed_folds={loso_c3['completed_folds']}; "
                    f"fold0_catastrophic_filter_triggered={loso_c3['fold0_catastrophic_filter_triggered']})."
                ),
                "hold_reasons": [],
                "dual_scale_claim_status": "NOT_EVALUATED_STOPPED_AT_LOSO",
                "c5_is_fallback": False,
            }
            summary = {
                "plan_digest_locked": PLAN_DIGEST_LOCKED,
                "selector_arch_version": SELECTOR_ARCH_VERSION,
                "selector_norm_type": SELECTOR_NORM_TYPE,
                "res_block_scale": float(RES_BLOCK_SCALE),
                "aux_gate_bce_weights": {"pos": float(AUX_GATE_BCE_W_POS), "neg": float(AUX_GATE_BCE_W_NEG)},
                "code_sha256": code_sha,
                "flownet_sha256": flownet_sha,
                "cuda_determinism": cuda_det_meta,
                "stage": stage,
                "dry_run_mock": bool(dry_run_mock),
                "device": eff_device,
                "stage0_benchmark": bench_result,
                "stopped_after_fold": int(loso_c3["stopped_after_fold"]),
                "completed_folds": list(loso_c3["completed_folds"]),
                "partial_per_series": loso_c3["partial_per_series"],
                "fold0_catastrophic_dclean_thresh": float(FOLD0_CATASTROPHIC_DCLEAN_THRESH),
                "fold0_catastrophic_filter_triggered": bool(loso_c3["fold0_catastrophic_filter_triggered"]),
                "decision": decision,
            }
            _atomic_write_json(safe_out_dir / "stage_b_summary.json", summary)
            _atomic_write_text(safe_out_dir / "stage_b_report.md", render_stage_b_report_md(summary))
            return summary
        _atomic_write_json(loso_c3_json_path, loso_c3)

    if loso_c3.get("aborted_hold") or loso_c3.get("status") == "HOLD":
        decision = {
            "verdict": "HOLD",
            "reason": str(loso_c3.get("hold_reason") or loso_c3.get("hold_reasons") or "LOSO C3 HOLD"),
            "hold_reasons": [str(loso_c3.get("hold_reason"))] if loso_c3.get("hold_reason") else list(loso_c3.get("hold_reasons", [])),
            "dual_scale_claim_status": "HOLD_INVALID",
            "c5_is_fallback": False,
        }
        summary = {
            "plan_digest_locked": PLAN_DIGEST_LOCKED,
            "selector_arch_version": SELECTOR_ARCH_VERSION,
            "selector_norm_type": SELECTOR_NORM_TYPE,
            "res_block_scale": float(RES_BLOCK_SCALE),
            "aux_gate_bce_weights": {"pos": float(AUX_GATE_BCE_W_POS), "neg": float(AUX_GATE_BCE_W_NEG)},
            "code_sha256": code_sha,
            "flownet_sha256": flownet_sha,
            "cuda_determinism": cuda_det_meta,
            "stage": stage,
            "dry_run_mock": bool(dry_run_mock),
            "device": eff_device,
            "stage0_benchmark": bench_result,
            "loso_c3": loso_c3,
            "decision": decision,
        }
        _atomic_write_json(safe_out_dir / "stage_b_summary.json", summary)
        _atomic_write_text(safe_out_dir / "stage_b_report.md", render_stage_b_report_md(summary))
        return summary

    if (not bool(loso_c3.get("passed_stop_gate", False))) or stage == "loso":
        verdict_s1 = "STOP_LOSO_GATE" if not bool(loso_c3.get("passed_stop_gate", False)) else "LOSO_PASS_READY_FOR_STAGE2"
        decision = {
            "verdict": verdict_s1,
            "reason": str(loso_c3.get("reason", verdict_s1)),
            "hold_reasons": [],
            "dual_scale_claim_status": "NOT_EVALUATED_STOPPED_AT_LOSO",
            "c5_is_fallback": False,
        }
        summary = {
            "plan_digest_locked": PLAN_DIGEST_LOCKED,
            "selector_arch_version": SELECTOR_ARCH_VERSION,
            "selector_norm_type": SELECTOR_NORM_TYPE,
            "res_block_scale": float(RES_BLOCK_SCALE),
            "aux_gate_bce_weights": {"pos": float(AUX_GATE_BCE_W_POS), "neg": float(AUX_GATE_BCE_W_NEG)},
            "code_sha256": code_sha,
            "flownet_sha256": flownet_sha,
            "cuda_determinism": cuda_det_meta,
            "stage": stage,
            "dry_run_mock": bool(dry_run_mock),
            "device": eff_device,
            "stage0_benchmark": bench_result,
            "loso_c3": loso_c3,
            "decision": decision,
        }
        _atomic_write_json(safe_out_dir / "stage_b_summary.json", summary)
        _atomic_write_text(safe_out_dir / "stage_b_report.md", render_stage_b_report_md(summary))
        return summary

    # ------------------------------------------------------------------ STAGE 2: REFIT C3 + IDENTICAL LOSO & REFIT C5
    lam_c3 = float(loso_c3["selected_lambda_clean"])
    tau_c3 = float(loso_c3["selected_tau"])
    c3_final_ckpt = safe_out_dir / "checkpoints" / "C3_learned_final.pt"
    tr_c3_final = _train_fn(
        all_cache_records,
        cache_dir=safe_cache_dir,
        cache_mod=cm,
        selector_mod=sm,
        pool_name="C3",
        lambda_clean=lam_c3,
        bias_g=selected_bias_g,
        crop_size=eff_crop,
        microbatch=eff_mb,
        grad_accum=eff_acc,
        warmup_epochs=int(warmup_epochs),
        main_epochs=int(main_epochs),
        device=eff_device,
        dry_run_mock=bool(dry_run_mock),
        seed=int(seed),
        ckpt_path=c3_final_ckpt,
        code_sha256=code_sha,
        **_train_extra_kw,
    )
    if tr_c3_final.get("aborted_hold", False):
        decision = {
            "verdict": "HOLD",
            "reason": str(tr_c3_final.get("hold_reason")),
            "hold_reasons": [str(tr_c3_final.get("hold_reason"))],
            "dual_scale_claim_status": "HOLD_INVALID",
            "c5_is_fallback": False,
        }
        summary = {
            "plan_digest_locked": PLAN_DIGEST_LOCKED,
            "selector_arch_version": SELECTOR_ARCH_VERSION,
            "selector_norm_type": SELECTOR_NORM_TYPE,
            "res_block_scale": float(RES_BLOCK_SCALE),
            "aux_gate_bce_weights": {"pos": float(AUX_GATE_BCE_W_POS), "neg": float(AUX_GATE_BCE_W_NEG)},
            "code_sha256": code_sha,
            "flownet_sha256": flownet_sha,
            "cuda_determinism": cuda_det_meta,
            "stage": stage,
            "dry_run_mock": bool(dry_run_mock),
            "device": eff_device,
            "stage0_benchmark": bench_result,
            "loso_c3": loso_c3,
            "decision": decision,
        }
        _atomic_write_json(safe_out_dir / "stage_b_summary.json", summary)
        _atomic_write_text(safe_out_dir / "stage_b_report.md", render_stage_b_report_md(summary))
        return summary

    loso_c5 = _run_4fold_loso_for_pool("C5", allow_fallback=True)
    _atomic_write_json(safe_out_dir / "stage2_loso_c5.json", loso_c5)
    if loso_c5.get("aborted_hold") or loso_c5.get("status") == "HOLD":
        decision = {
            "verdict": "HOLD",
            "reason": str(loso_c5.get("hold_reason") or loso_c5.get("hold_reasons") or "LOSO C5 HOLD"),
            "hold_reasons": [str(loso_c5.get("hold_reason"))] if loso_c5.get("hold_reason") else list(loso_c5.get("hold_reasons", [])),
            "dual_scale_claim_status": "HOLD_INVALID",
            "c5_is_fallback": False,
        }
        summary = {
            "plan_digest_locked": PLAN_DIGEST_LOCKED,
            "selector_arch_version": SELECTOR_ARCH_VERSION,
            "selector_norm_type": SELECTOR_NORM_TYPE,
            "res_block_scale": float(RES_BLOCK_SCALE),
            "aux_gate_bce_weights": {"pos": float(AUX_GATE_BCE_W_POS), "neg": float(AUX_GATE_BCE_W_NEG)},
            "code_sha256": code_sha,
            "flownet_sha256": flownet_sha,
            "cuda_determinism": cuda_det_meta,
            "stage": stage,
            "dry_run_mock": bool(dry_run_mock),
            "device": eff_device,
            "stage0_benchmark": bench_result,
            "loso_c3": loso_c3,
            "loso_c5": loso_c5,
            "decision": decision,
        }
        _atomic_write_json(safe_out_dir / "stage_b_summary.json", summary)
        _atomic_write_text(safe_out_dir / "stage_b_report.md", render_stage_b_report_md(summary))
        return summary

    lam_c5 = float(loso_c5["selected_lambda_clean"])
    tau_c5 = float(loso_c5["selected_tau"])
    c5_is_fallback = bool(loso_c5.get("is_fallback", False))
    c5_final_ckpt = safe_out_dir / "checkpoints" / "C5_learned_final.pt"
    tr_c5_final = _train_fn(
        all_cache_records,
        cache_dir=safe_cache_dir,
        cache_mod=cm,
        selector_mod=sm,
        pool_name="C5",
        lambda_clean=lam_c5,
        bias_g=selected_bias_g,
        crop_size=eff_crop,
        microbatch=eff_mb,
        grad_accum=eff_acc,
        warmup_epochs=int(warmup_epochs),
        main_epochs=int(main_epochs),
        device=eff_device,
        dry_run_mock=bool(dry_run_mock),
        seed=int(seed),
        ckpt_path=c5_final_ckpt,
        code_sha256=code_sha,
        **_train_extra_kw,
    )
    if tr_c5_final.get("aborted_hold", False):
        decision = {
            "verdict": "HOLD",
            "reason": str(tr_c5_final.get("hold_reason")),
            "hold_reasons": [str(tr_c5_final.get("hold_reason"))],
            "dual_scale_claim_status": "HOLD_INVALID",
            "c5_is_fallback": c5_is_fallback,
        }
        summary = {
            "plan_digest_locked": PLAN_DIGEST_LOCKED,
            "selector_arch_version": SELECTOR_ARCH_VERSION,
            "selector_norm_type": SELECTOR_NORM_TYPE,
            "res_block_scale": float(RES_BLOCK_SCALE),
            "aux_gate_bce_weights": {"pos": float(AUX_GATE_BCE_W_POS), "neg": float(AUX_GATE_BCE_W_NEG)},
            "code_sha256": code_sha,
            "flownet_sha256": flownet_sha,
            "cuda_determinism": cuda_det_meta,
            "stage": stage,
            "dry_run_mock": bool(dry_run_mock),
            "device": eff_device,
            "stage0_benchmark": bench_result,
            "loso_c3": loso_c3,
            "loso_c5": loso_c5,
            "decision": decision,
        }
        _atomic_write_json(safe_out_dir / "stage_b_summary.json", summary)
        _atomic_write_text(safe_out_dir / "stage_b_report.md", render_stage_b_report_md(summary))
        return summary

    c3_final_path = Path(tr_c3_final["ckpt_path"])
    c5_final_path = Path(tr_c5_final["ckpt_path"])
    c3_sha = _sha256_file(c3_final_path)
    c5_sha = _sha256_file(c5_final_path)
    ev2_meta_val = (
        float(bench_result["eval_2clip_peak_vram_mib"])
        if (isinstance(bench_result, Mapping) and _is_finite_number(bench_result.get("eval_2clip_peak_vram_mib")))
        else 0.0
    )
    _atomic_write_json(
        safe_out_dir / "stage2_refit_meta.json",
        {
            "plan_digest_locked": PLAN_DIGEST_LOCKED,
            "selector_arch_version": SELECTOR_ARCH_VERSION,
            "selector_norm_type": SELECTOR_NORM_TYPE,
            "res_block_scale": float(RES_BLOCK_SCALE),
            "aux_gate_bce_weights": {"pos": float(AUX_GATE_BCE_W_POS), "neg": float(AUX_GATE_BCE_W_NEG)},
            "code_sha256": code_sha,
            "flownet_sha256": flownet_sha,
            "cuda_determinism": cuda_det_meta,
            "dry_run_mock": bool(dry_run_mock),
            "dev56_manifest_sha256": dev56_sha,
            "eval_2clip_peak_vram_mib": ev2_meta_val,
            "selected_bias_g": selected_bias_g,
            "effective_crop_size": eff_crop,
            "lam_c3": lam_c3,
            "tau_c3": tau_c3,
            "lam_c5": lam_c5,
            "tau_c5": tau_c5,
            "c5_is_fallback": c5_is_fallback,
            "c3_ckpt": str(c3_final_path),
            "c5_ckpt": str(c5_final_path),
            "c3_ckpt_sha256": c3_sha,
            "c5_ckpt_sha256": c5_sha,
        },
    )

    # ------------------------------------------------------------------ STAGE 3: SINGLE HOLD24 EVALUATION
    # Blocker #623/#632/#633: pre-validate BOTH checkpoints & stage2_refit_meta.json BEFORE building eval_models & sentinel!
    _prevalidate_hold24_checkpoints_and_meta(
        c3_final_path,
        c5_final_path,
        safe_out_dir / "stage2_refit_meta.json",
        expected_code_sha256=code_sha,
        expected_dev56_sha256=dev56_sha,
        expected_dry_run_mock=bool(dry_run_mock),
        allowed_tau_grid=tau_grid,
        verify_torch_payload=((not bool(dry_run_mock)) or (eval_ckpt_fn is None)),
        selector_mod=sm,
        expected_flownet_sha256=flownet_sha,
        expected_cuda_determinism=cuda_det_meta,
    )

    # WF28 28C Point 3 (#647): dynamic free-VRAM guard BEFORE build_precheck_v4_models & hold24 sentinel!
    _guard_cuda_free_vram(
        ev2_meta_val,
        context="stage3_hold24_full",
        wait_timeout_sec=0.0,
    )

    # Veren M6 & #633: build eval_models & re-verify determinism + flownet SHA BEFORE creating hold24_opened.json!
    _configure_stage_b_cuda_determinism_safe(cm, eff_device, dry_run_mock=bool(dry_run_mock))
    eval_models_h24 = am.build_precheck_v4_models(data_root=data_root_p, device=eff_device, dry_run_mock=bool(dry_run_mock))
    _configure_stage_b_cuda_determinism_safe(cm, eff_device, dry_run_mock=bool(dry_run_mock))
    try:
        _verify_eval_models_flownet_sha(eval_models_h24)
        _create_hold24_opened_sentinel_exclusive(
            safe_out_dir,
            {
                "plan_digest_locked": PLAN_DIGEST_LOCKED,
                "selector_arch_version": SELECTOR_ARCH_VERSION,
                "selector_norm_type": SELECTOR_NORM_TYPE,
                "res_block_scale": float(RES_BLOCK_SCALE),
                "aux_gate_bce_weights": {"pos": float(AUX_GATE_BCE_W_POS), "neg": float(AUX_GATE_BCE_W_NEG)},
                "code_sha256": code_sha,
                "flownet_sha256": flownet_sha,
                "cuda_determinism": cuda_det_meta,
                "dev56_manifest_sha256": dev56_sha,
                "c3_ckpt_sha256": c3_sha,
                "c5_ckpt_sha256": c5_sha,
                "stage": "full",
                "dry_run_mock": bool(dry_run_mock),
            },
        )
        ev_c3 = _eval_fn(
            c3_final_path, hold24_rows, pool_name="C3", tau_values=[tau_c3], models=eval_models_h24,
            data_root=data_root_p, device=eff_device, dry_run_mock=bool(dry_run_mock),
            cache_mod=cm, selector_mod=sm, arms_mod=am, metrics_mod=mm,
            split_label="hold24", expected_code_sha256=code_sha, **_eval_extra_kw,
        )
        ev_c5 = _eval_fn(
            c5_final_path, hold24_rows, pool_name="C5", tau_values=[tau_c5], models=eval_models_h24,
            data_root=data_root_p, device=eff_device, dry_run_mock=bool(dry_run_mock),
            cache_mod=cm, selector_mod=sm, arms_mod=am, metrics_mod=mm,
            split_label="hold24", expected_code_sha256=code_sha, **_eval_extra_kw,
        )
    finally:
        del eval_models_h24
        _cleanup_cuda(eff_device)

    base_recs = ev_c3["base_records"]
    c3_recs = ev_c3["tau_records"][tau_c3]
    c5_recs = ev_c5["tau_records"][tau_c5]

    base_sum = om.aggregate_variant_metrics_v4(base_recs, base_records=None, n_bootstrap=int(bootstrap_b), seed=int(seed))
    c3_sum = om.aggregate_variant_metrics_v4(c3_recs, base_records=base_recs, n_bootstrap=int(bootstrap_b), seed=int(seed))
    c5_sum = om.aggregate_variant_metrics_v4(c5_recs, base_records=base_recs, n_bootstrap=int(bootstrap_b), seed=int(seed))

    decision = evaluate_stage_b_decision(
        base_summary=base_sum,
        c3_summary=c3_sum,
        c5_summary=c5_sum,
        c3_records=c3_recs,
        c5_records=c5_recs,
        c5_is_fallback=c5_is_fallback,
        n_bootstrap=int(bootstrap_b),
        seed=int(seed),
        paired_ratio_ci_fn=om.compute_paired_clip_ratio_diff_ci95,
    )

    summary = {
        "plan_digest_locked": PLAN_DIGEST_LOCKED,
        "selector_arch_version": SELECTOR_ARCH_VERSION,
        "selector_norm_type": SELECTOR_NORM_TYPE,
        "res_block_scale": float(RES_BLOCK_SCALE),
        "aux_gate_bce_weights": {"pos": float(AUX_GATE_BCE_W_POS), "neg": float(AUX_GATE_BCE_W_NEG)},
        "code_sha256": code_sha,
        "flownet_sha256": flownet_sha,
        "cuda_determinism": cuda_det_meta,
        "stage": stage,
        "dry_run_mock": bool(dry_run_mock),
        "device": eff_device,
        "effective_crop_size": eff_crop,
        "effective_microbatch": eff_mb,
        "effective_grad_accum": eff_acc,
        "selected_bias_g": selected_bias_g,
        "stage0_benchmark": bench_result,
        "loso_c3": loso_c3,
        "loso_c5": loso_c5,
        "hold24_summaries": {"base_s10": base_sum, "C3_learned": c3_sum, "C5_learned": c5_sum},
        "gate_telemetry": {
            "C3_learned": _summarize_gate_telemetry(c3_recs),
            "C5_learned": _summarize_gate_telemetry(c5_recs),
        },
        "decision": decision,
    }
    _atomic_write_json(safe_out_dir / "stage_b_summary.json", summary)
    _atomic_write_csv(
        safe_out_dir / "stage_b_per_sample.csv",
        list(base_recs) + list(c3_recs) + list(c5_recs),
        CSV_FIELDNAMES,
    )
    _atomic_write_text(safe_out_dir / "stage_b_report.md", render_stage_b_report_md(summary))
    return summary


# --------------------------------------------------------------------------- CLI


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="WF #27 Rev 2 — Tahap B: MHSSSelector (0-GT) Orchestrator")
    p.add_argument("--stage", type=str, choices=("bench", "loso", "full", "eval-only"), default="bench")
    p.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--cache-dir", type=str, default=str(DEFAULT_CACHE_DIR))
    p.add_argument("--out-dir", type=str, default=None)
    p.add_argument("--device", type=str, choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--dry-run-mock", action="store_true")
    p.add_argument("--crop-size", type=int, default=DEFAULT_CROP_SIZE)
    p.add_argument("--microbatch-size", type=int, default=DEFAULT_MICROBATCH)
    p.add_argument("--grad-accum", type=int, default=DEFAULT_GRAD_ACCUM)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--bootstrap-b", type=int, default=DEFAULT_BOOTSTRAP_B)
    p.add_argument("--resume", dest="resume", action="store_true", default=True)
    p.add_argument("--no-resume", dest="resume", action="store_false")
    p.add_argument("--stop-after-fold", type=int, default=None)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    res = run_stage_b_pipeline(
        stage=args.stage,
        data_root=args.data_root,
        cache_dir=args.cache_dir,
        out_dir=args.out_dir,
        device=args.device,
        dry_run_mock=bool(args.dry_run_mock),
        crop_size=int(args.crop_size),
        microbatch_size=int(args.microbatch_size),
        grad_accum=int(args.grad_accum),
        seed=int(args.seed),
        bootstrap_b=int(args.bootstrap_b),
        resume=bool(args.resume),
        stop_after_fold=args.stop_after_fold,
    )
    verdict = res.get("decision", {}).get("verdict") if isinstance(res.get("decision"), Mapping) else res.get("status")
    print(json.dumps({"stage": args.stage, "verdict_or_status": verdict}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
