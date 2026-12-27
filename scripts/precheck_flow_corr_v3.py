"""WF #25 Rev 2 (+ Addendum 3c) — Pra-Uji #0 (Flow Correlation v3) Orchestrator.

Implements Package 25C per ``scripts/precheck_v3/CONTRACT_WF25_R2.md``:
- ``ORACLE_SELECTION_PROXY`` block selection (17 px decision config, 65 px diagnostic only).
- Free-GT gate calibration & freezing strictly on ``cal32`` (32 clips, 4 dev series).
- Arm 3 (Windowed) single decision radius selection strictly on ``cal32`` (other radii diagnostic only).
- Streaming 1-sample-at-a-time execution (O(1) RAM w.r.t. N) with lossless per-sample LPIPS caching.
- Atomic per-clip resume cache locked by full code/manifest/checkpoint/config fingerprint.
- Smoke-test mode (``--limit-cal`` / ``--limit-hold``) emitting ``SMOKE_TEST_NO_DECISION`` + timing/VRAM telemetry.
- Consistent fail-closed ``NaN``/``Inf`` handling vs empty-mask zero-denominator skip & pixel-weighted ratio CI95.
- Fail-closed 4-case locked decision table (``CASE_A1``, ``CASE_A2``, ``CASE_B``, ``CASE_C``, ``HOLD_UNDEFINED``).
- Locked Case-C G1 split generator (24 train + 8 unseen strictly from ``cal32``).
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


PLAN_DIGEST_LOCKED = "4fda4702cdb9f1f41ef8af3903d3fd30b0a7f962a56af3a315ac34b833f1ae91"
DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIAG_MANIFEST_REL = Path("07_EVAL_RESULTS/m1_diag_anatomy_80/diagnosis_manifest_locked.csv")
DEFAULT_OUT_DIR_REL = Path("07_EVAL_RESULTS/wf25_precheck_flow_corr_v3")
DEFAULT_RAFT_HW: Tuple[int, int] = (576, 1024)
DEFAULT_BOOTSTRAP_B = 2000
DEFAULT_SEED = 42

DEV_CAL_SERIES: Tuple[str, ...] = (
    "AKUDAMA_DRIVE",
    "DEMON_SLAYER",
    "JUJUTSU_KAISEN",
    "KATSUGEKI_TOUKEN_RANBU",
)
DEV_HOLD_SERIES: Tuple[str, ...] = (
    "NARUTO_GROUP",
    "SOLO_LEVELING",
    "WIND_BREAKER",
)
DEV_ALL_SERIES: Tuple[str, ...] = DEV_CAL_SERIES + DEV_HOLD_SERIES
FORBIDDEN_HOLDOUT_G2_SERIES = frozenset({"FATE_GROUP", "GOD_OF_HIGH_SCHOOL", "VIVY"})
FORBIDDEN_PATH_TOKENS = (
    "val_v3",
    "test_v3",
    "val/",
    "test/",
    "showcase",
)

ORACLE_DECISION_BLOCK_SIZE = 17
ORACLE_DIAGNOSTIC_BLOCK_SIZE = 65
RECOVERY_PASS_THRESH = 0.10
CLEAN_LPIPS_PASS_MAX = 0.001
CLEAN_LPIPS_DIRECTIONAL_MAX = 0.005

FROZEN_OUTPUT_REL_DIRS: Tuple[str, ...] = (
    "07_EVAL_RESULTS/m1_diag_anatomy_80",
    "07_EVAL_RESULTS/m2_precheck_mocc_oracle",
    "07_EVAL_RESULTS/m2_g1_overfit",
    "07_EVAL_RESULTS/m2_g1_overfit_v2",
    "07_EVAL_RESULTS/m2_g1_overfit_v3",
    "07_EVAL_RESULTS/m2_overnight_run",
    "08_VISUAL_COMPARISON/stage_c2_rife_ablation",
    "04_TRIPLETS",
    "06_CHECKPOINTS",
    "model",
    "scripts",
    "tests",
)
FROZEN_SEGMENT_PREFIXES: Tuple[str, ...] = ("05_", "06_")
FROZEN_SEGMENT_EXACT = frozenset({"pretrained", "val", "test", "val_v3", "test_v3"})


DEFAULT_GATE_GRID: Tuple[Dict[str, Any], ...] = (
    {"name": "strict_b17_pe012", "fb_err_max": 1.0, "hole_conf_min": 0.75, "conflict_conf_min": 0.75, "base_photo_err_min": 0.12, "block_size": 17},
    {"name": "strict_b17_pe008", "fb_err_max": 1.5, "hole_conf_min": 0.70, "conflict_conf_min": 0.70, "base_photo_err_min": 0.08, "block_size": 17},
    {"name": "strict_b17_pe005", "fb_err_max": 2.0, "hole_conf_min": 0.65, "conflict_conf_min": 0.65, "base_photo_err_min": 0.05, "block_size": 17},
    {"name": "mid_b17_pe006", "fb_err_max": 2.5, "hole_conf_min": 0.55, "conflict_conf_min": 0.55, "base_photo_err_min": 0.06, "block_size": 17},
    {"name": "mid_b17_pe003", "fb_err_max": 3.0, "hole_conf_min": 0.50, "conflict_conf_min": 0.50, "base_photo_err_min": 0.03, "block_size": 17},
    {"name": "open_b17_pe001", "fb_err_max": 4.0, "hole_conf_min": 0.35, "conflict_conf_min": 0.35, "base_photo_err_min": 0.01, "block_size": 17},
    {"name": "open_b17_pe000", "fb_err_max": 6.0, "hole_conf_min": 0.20, "conflict_conf_min": 0.20, "base_photo_err_min": 0.00, "block_size": 17},
    {"name": "strict_b65_pe010", "fb_err_max": 1.5, "hole_conf_min": 0.70, "conflict_conf_min": 0.70, "base_photo_err_min": 0.10, "block_size": 65},
    {"name": "mid_b65_pe005", "fb_err_max": 2.5, "hole_conf_min": 0.55, "conflict_conf_min": 0.55, "base_photo_err_min": 0.05, "block_size": 65},
    {"name": "open_b65_pe002", "fb_err_max": 4.0, "hole_conf_min": 0.35, "conflict_conf_min": 0.35, "base_photo_err_min": 0.02, "block_size": 65},
    {"name": "px_strict_pe010", "fb_err_max": 1.5, "hole_conf_min": 0.70, "conflict_conf_min": 0.70, "base_photo_err_min": 0.10, "block_size": 1},
    {"name": "px_mid_pe004", "fb_err_max": 3.0, "hole_conf_min": 0.50, "conflict_conf_min": 0.50, "base_photo_err_min": 0.04, "block_size": 1},
)

DEFAULT_CANDIDATE_WINDOW_SPECS: Tuple[Tuple[str, int, int], ...] = (
    ("r4_s16", 4, 16),
    ("r8_s16", 8, 16),
    ("r16_s16", 16, 16),
    ("r4_s16_s32", 4, 32),
)
GATE_SIGNAL_KEYS: Tuple[str, ...] = (
    "fb_err",
    "hole_conf",
    "conflict_conf",
    "base_photo_err",
    "photo_disagree",
)

CSV_FIELDNAMES: Tuple[str, ...] = (
    "dev_split",
    "series",
    "clip_id",
    "triplet_id",
    "motion_bucket",
    "motion_mag_px",
    "variant",
    "role",
    "recovery_all_damaged",
    "net_flow_miss_recovery",
    "delta_lpips_clean",
    "delta_lpips_all",
    "temporal_edge_err_vs_gt",
    "halo_ring_8_32px_lpips",
    "halo_available",
    "line_f1_1px",
    "line_thickness_err_px",
)


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if not isinstance(value, (int, float, np.floating, np.integer)):
        return False
    return math.isfinite(float(value))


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
        fval = float(obj)
        return fval if math.isfinite(fval) else None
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
                clean_row = {}
                for k in fieldnames:
                    v = row.get(k, "")
                    if isinstance(v, (float, np.floating)) and not math.isfinite(float(v)):
                        clean_row[k] = ""
                    else:
                        clean_row[k] = v
                writer.writerow(clean_row)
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


def _is_same_or_subpath(candidate: Path, base: Path) -> bool:
    try:
        candidate.relative_to(base)
        return True
    except ValueError:
        return False


def assert_safe_output_dir(out_dir: Path | str, data_root: Optional[Path | str] = None) -> Path:
    """Reject writing to frozen/protected directories (fail-closed)."""
    if out_dir is None or str(out_dir).strip() == "":
        raise ValueError("out_dir must be a non-empty path.")
    raw_out = Path(out_dir)
    if ".." in raw_out.parts:
        raise ValueError(f"out_dir must not contain '..' traversal segments: {out_dir}")

    resolved_out = raw_out.resolve()
    resolved_root = Path(data_root).resolve() if data_root is not None else DEFAULT_DATA_ROOT.resolve()

    if resolved_out == resolved_root:
        raise ValueError(f"out_dir cannot be the repository root itself: {resolved_out}")

    for rel_frozen in FROZEN_OUTPUT_REL_DIRS:
        frozen_path = (resolved_root / rel_frozen).resolve()
        if _is_same_or_subpath(resolved_out, frozen_path) or _is_same_or_subpath(frozen_path, resolved_out):
            raise ValueError(
                f"out_dir '{resolved_out}' overlaps frozen directory '{frozen_path}' ({rel_frozen})."
            )

    norm_out_posix = resolved_out.as_posix().lower()
    for rel_frozen in FROZEN_OUTPUT_REL_DIRS:
        rel_low = rel_frozen.lower()
        if f"/{rel_low}" in norm_out_posix or norm_out_posix.endswith(rel_low):
            raise ValueError(f"out_dir '{resolved_out}' matches frozen path pattern '{rel_frozen}'.")

    try:
        rel_parts = resolved_out.relative_to(resolved_root).parts
    except ValueError:
        rel_parts = resolved_out.parts

    for seg in rel_parts:
        seg_low = seg.lower()
        if seg_low in FROZEN_SEGMENT_EXACT:
            raise ValueError(f"out_dir '{resolved_out}' contains forbidden segment '{seg}'.")
        for pref in FROZEN_SEGMENT_PREFIXES:
            if seg_low.startswith(pref):
                raise ValueError(f"out_dir '{resolved_out}' targets frozen prefix '{pref}' ('{seg}').")

    return resolved_out


def _sha256_file_if_exists(path: Path) -> str:
    if not path.is_file():
        return "missing"
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_json_sha256(payload: Mapping[str, Any]) -> str:
    raw = json.dumps(_sanitize_for_json(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _build_resume_cal32_fingerprint(
    *,
    manifest_sha256: str,
    dry_run_mock: bool,
    device: str,
    raft_hw: Sequence[int],
    checkpoints: Mapping[str, Any],
    gate_grid: Sequence[Mapping[str, Any]],
    candidate_window_specs: Optional[Sequence[Any]] = None,
) -> Tuple[str, Dict[str, Any]]:
    scripts_dir = Path(__file__).resolve().parent
    code_hashes = {
        "precheck_flow_corr_v3.py": _sha256_file_if_exists(scripts_dir / "precheck_flow_corr_v3.py"),
        "data_and_models.py": _sha256_file_if_exists(scripts_dir / "precheck_v3" / "data_and_models.py"),
        "metrics_g1_v3.py": _sha256_file_if_exists(scripts_dir / "precheck_v3" / "metrics_g1_v3.py"),
    }
    ckpt_sig: Dict[str, Any] = {}
    for k, v in sorted(checkpoints.items()):
        p = Path(str(v))
        if p.is_file():
            st = p.stat()
            ckpt_sig[str(k)] = {"path": str(p.resolve()), "size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}
        else:
            ckpt_sig[str(k)] = {"path": str(v), "exists": False}

    fp_payload = {
        "plan_digest": PLAN_DIGEST_LOCKED,
        "code_sha256": code_hashes,
        "manifest_sha256": str(manifest_sha256),
        "dry_run_mock": bool(dry_run_mock),
        "device": str(device),
        "raft_hw": [int(x) for x in raft_hw],
        "checkpoints": ckpt_sig,
        "gate_grid": list(gate_grid),
        "candidate_window_specs": list(candidate_window_specs) if candidate_window_specs is not None else None,
    }
    return _canonical_json_sha256(fp_payload), fp_payload


def _safe_cache_stem(triplet_id: str) -> str:
    safe = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in str(triplet_id))
    digest = hashlib.sha256(str(triplet_id).encode("utf-8")).hexdigest()[:12]
    return f"{safe[:48]}_{digest}"


def _load_clip_resume_cache(cache_path: Path, expected_fp: str, triplet_id: str) -> Optional[Dict[str, Any]]:
    if not cache_path.is_file():
        return None
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Corrupted resume cache file '{cache_path}': {exc}") from exc
    if not isinstance(data, Mapping):
        raise ValueError(f"Invalid resume cache format in '{cache_path}'.")
    if str(data.get("fingerprint", "")) != str(expected_fp):
        raise ValueError(
            f"Resume fingerprint mismatch in '{cache_path}': "
            f"cached={data.get('fingerprint')} vs current={expected_fp}. "
            f"Use --no-resume or a fresh --out-dir."
        )
    if str(data.get("triplet_id", "")) != str(triplet_id):
        raise ValueError(f"Resume triplet_id mismatch in '{cache_path}': {data.get('triplet_id')} != {triplet_id}.")
    payload = data.get("payload")
    if not isinstance(payload, Mapping):
        raise ValueError(f"Missing payload in resume cache '{cache_path}'.")
    return dict(payload)


def _save_clip_resume_cache(cache_path: Path, fingerprint: str, triplet_id: str, payload: Mapping[str, Any]) -> None:
    _atomic_write_json(
        cache_path,
        {
            "fingerprint": str(fingerprint),
            "triplet_id": str(triplet_id),
            "payload": payload,
        },
    )


def _fallback_spatial_lpips_proxy(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Deterministic CPU-only spatial error proxy used ONLY when lpips_spatial_fn is None."""
    p = np.asarray(pred, dtype=np.float32)
    g = np.asarray(gt, dtype=np.float32)
    if p.shape != g.shape or p.ndim != 3 or p.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) float32 images, got {p.shape} vs {g.shape}")
    return np.mean(np.abs(p - g), axis=2).astype(np.float32)


def _mask_cache_key(mask: np.ndarray) -> bytes:
    """Lossless digest of a 2D boolean selection mask for per-sample LPIPS map reuse."""
    return hashlib.blake2b(np.ascontiguousarray(mask, dtype=np.bool_).tobytes(), digest_size=16).digest()


def _resolve_masked_lpips_map(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: np.ndarray,
    base_lpips_map: np.ndarray,
    cand_lpips_map: np.ndarray,
    mask_lpips_cache: Dict[bytes, np.ndarray],
    metrics_mod: Any,
    lpips_spatial_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
) -> np.ndarray:
    """Return exact spatial LPIPS map for a masked blend of base & cand using lossless cache."""
    if not np.any(mask):
        return base_lpips_map
    if np.all(mask):
        return cand_lpips_map
    key = _mask_cache_key(mask)
    cached = mask_lpips_cache.get(key)
    if cached is not None:
        return cached
    lp_map = metrics_mod.compute_spatial_lpips_map(pred, gt, lpips_spatial_fn)
    mask_lpips_cache[key] = lp_map
    return lp_map


def apply_oracle_selection_proxy(
    base_pred: np.ndarray,
    cand_pred: np.ndarray,
    gt: np.ndarray,
    lpips_spatial_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    block_size: int = ORACLE_DECISION_BLOCK_SIZE,
    *,
    base_lpips_map: Optional[np.ndarray] = None,
    cand_lpips_map: Optional[np.ndarray] = None,
    margin: float = 0.0,
) -> Dict[str, Any]:
    """Select cand_pred vs base_pred per block using mean spatial LPIPS against gt.

    ``block_size=17`` is the sole decision configuration (2a/3a).
    ``block_size=65`` is diagnostic sensitivity only.
    """
    bs = int(block_size)
    if bs <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")

    base_arr = np.asarray(base_pred, dtype=np.float32)
    cand_arr = np.asarray(cand_pred, dtype=np.float32)
    gt_arr = np.asarray(gt, dtype=np.float32)
    if base_arr.shape != cand_arr.shape or base_arr.shape != gt_arr.shape or base_arr.ndim != 3 or base_arr.shape[2] != 3:
        raise ValueError(
            f"Expected matching (H, W, 3) arrays, got base={base_arr.shape}, cand={cand_arr.shape}, gt={gt_arr.shape}"
        )

    h, w, _ = base_arr.shape
    fn = lpips_spatial_fn if lpips_spatial_fn is not None else _fallback_spatial_lpips_proxy

    b_map = np.asarray(fn(base_arr, gt_arr) if base_lpips_map is None else base_lpips_map, dtype=np.float32)
    c_map = np.asarray(fn(cand_arr, gt_arr) if cand_lpips_map is None else cand_lpips_map, dtype=np.float32)

    if b_map.shape != (h, w) or c_map.shape != (h, w):
        raise ValueError(f"LPIPS maps must have shape {(h, w)}, got base={b_map.shape}, cand={c_map.shape}")

    select_mask = np.zeros((h, w), dtype=bool)
    n_total_blocks = 0
    n_selected_blocks = 0
    margin_f = float(margin)

    for y0 in range(0, h, bs):
        y1 = min(y0 + bs, h)
        for x0 in range(0, w, bs):
            x1 = min(x0 + bs, w)
            n_total_blocks += 1
            b_mean = float(np.mean(b_map[y0:y1, x0:x1]))
            c_mean = float(np.mean(c_map[y0:y1, x0:x1]))
            if math.isfinite(b_mean) and math.isfinite(c_mean) and (c_mean < b_mean - margin_f):
                select_mask[y0:y1, x0:x1] = True
                n_selected_blocks += 1

    out_pred = np.where(select_mask[..., None], cand_arr, base_arr).astype(np.float32)
    return {
        "pred": out_pred,
        "select_mask": select_mask,
        "block_size": bs,
        "label": "ORACLE_SELECTION_PROXY",
        "is_decision_config": bool(bs == ORACLE_DECISION_BLOCK_SIZE),
        "selected_block_frac": float(n_selected_blocks / max(n_total_blocks, 1)),
        "selected_px_frac": float(np.mean(select_mask)),
        "n_selected_blocks": int(n_selected_blocks),
        "n_total_blocks": int(n_total_blocks),
    }


def apply_free_gt_gate(
    base_pred: np.ndarray,
    cand_pred: np.ndarray,
    signals: Mapping[str, np.ndarray],
    gate_config: Mapping[str, Any],
) -> Dict[str, Any]:
    """Apply a GT-free gating configuration using only input/model signals."""
    base_arr = np.asarray(base_pred, dtype=np.float32)
    cand_arr = np.asarray(cand_pred, dtype=np.float32)
    if base_arr.shape != cand_arr.shape or base_arr.ndim != 3 or base_arr.shape[2] != 3:
        raise ValueError(f"Expected matching (H, W, 3) arrays, got base={base_arr.shape}, cand={cand_arr.shape}")

    h, w, _ = base_arr.shape
    px_mask = np.ones((h, w), dtype=bool)

    if "fb_err_max" in gate_config and "fb_err" in signals:
        fb = np.asarray(signals["fb_err"], dtype=np.float32)
        px_mask &= np.isfinite(fb) & (fb <= float(gate_config["fb_err_max"]))
    if "hole_conf_min" in gate_config and "hole_conf" in signals:
        hc = np.asarray(signals["hole_conf"], dtype=np.float32)
        px_mask &= np.isfinite(hc) & (hc >= float(gate_config["hole_conf_min"]))
    if "conflict_conf_min" in gate_config and "conflict_conf" in signals:
        cc = np.asarray(signals["conflict_conf"], dtype=np.float32)
        px_mask &= np.isfinite(cc) & (cc >= float(gate_config["conflict_conf_min"]))
    if "base_photo_err_min" in gate_config and "base_photo_err" in signals:
        pe = np.asarray(signals["base_photo_err"], dtype=np.float32)
        px_mask &= np.isfinite(pe) & (pe >= float(gate_config["base_photo_err_min"]))
    if "photo_disagree_max" in gate_config and "photo_disagree" in signals:
        pd = np.asarray(signals["photo_disagree"], dtype=np.float32)
        px_mask &= np.isfinite(pd) & (pd <= float(gate_config["photo_disagree_max"]))

    bs = int(gate_config.get("block_size", 1))
    if bs <= 0:
        raise ValueError(f"gate_config block_size must be positive, got {bs}")

    if bs > 1:
        block_frac_min = float(gate_config.get("block_frac_min", 0.5))
        final_mask = np.zeros((h, w), dtype=bool)
        for y0 in range(0, h, bs):
            y1 = min(y0 + bs, h)
            for x0 in range(0, w, bs):
                x1 = min(x0 + bs, w)
                if float(np.mean(px_mask[y0:y1, x0:x1])) >= block_frac_min:
                    final_mask[y0:y1, x0:x1] = True
    else:
        final_mask = px_mask

    out_pred = np.where(final_mask[..., None], cand_arr, base_arr).astype(np.float32)
    return {
        "pred": out_pred,
        "gate_mask": final_mask,
        "active_px_frac": float(np.mean(final_mask)),
        "config": dict(gate_config),
    }


def _extract_series_id(row: Mapping[str, Any]) -> str:
    for key in ("Series_Group_ID", "series", "series_group_id"):
        val = row.get(key)
        if val is not None and str(val).strip() != "":
            return str(val).strip()
    return ""


def _assert_cal32_only(samples: Sequence[Mapping[str, Any]], context: str) -> None:
    if not samples:
        raise ValueError(f"{context}: empty sample list is not allowed.")
    cal_set = set(DEV_CAL_SERIES)
    hold_set = set(DEV_HOLD_SERIES)
    for idx, s in enumerate(samples):
        split = str(s.get("dev_split", "")).strip()
        series = _extract_series_id(s)
        if split != "cal32":
            raise ValueError(f"{context}: sample[{idx}] has dev_split='{split}', expected 'cal32' only.")
        if series in hold_set:
            raise ValueError(f"{context}: hold24 series '{series}' leaked into calibration.")
        if series in FORBIDDEN_HOLDOUT_G2_SERIES:
            raise ValueError(f"{context}: forbidden holdout G2 series '{series}' leaked into calibration.")
        if series not in cal_set:
            raise ValueError(f"{context}: unknown/non-cal32 series '{series}'.")


def _assert_hold24_only(samples: Sequence[Mapping[str, Any]], context: str) -> None:
    if not samples:
        raise ValueError(f"{context}: empty sample list is not allowed.")
    hold_set = set(DEV_HOLD_SERIES)
    cal_set = set(DEV_CAL_SERIES)
    for idx, s in enumerate(samples):
        split = str(s.get("dev_split", "")).strip()
        series = _extract_series_id(s)
        if split != "hold24":
            raise ValueError(f"{context}: sample[{idx}] has dev_split='{split}', expected 'hold24' only.")
        if series in cal_set:
            raise ValueError(f"{context}: cal32 series '{series}' leaked into hold24 evaluation.")
        if series in FORBIDDEN_HOLDOUT_G2_SERIES:
            raise ValueError(f"{context}: forbidden holdout G2 series '{series}' leaked into hold24.")
        if series not in hold_set:
            raise ValueError(f"{context}: unknown/non-hold24 series '{series}'.")


def _compute_metrics_for_sample(
    sample: Mapping[str, Any],
    pred: np.ndarray,
    metrics_mod: Any,
    lpips_spatial_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    base_lpips_map: Optional[np.ndarray] = None,
    pred_lpips_map: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    b_map = (
        base_lpips_map
        if base_lpips_map is not None
        else metrics_mod.compute_spatial_lpips_map(sample["base_s10"], sample["gt"], lpips_spatial_fn)
    )
    p_map = (
        pred_lpips_map
        if pred_lpips_map is not None
        else metrics_mod.compute_spatial_lpips_map(pred, sample["gt"], lpips_spatial_fn)
    )

    has_alpha = bool(sample.get("has_alpha", True))
    valid_region_mask = sample.get("halo_valid_region_mask")

    kwargs: Dict[str, Any] = {
        "d0_cat_map": sample.get("d0_cat_map"),
        "lpips_spatial_fn": lpips_spatial_fn,
        "base_lpips_map": b_map,
        "pred_lpips_map": p_map,
    }
    try:
        sig = inspect.signature(metrics_mod.compute_sample_metrics)
        if "valid_region_mask" in sig.parameters:
            kwargs["valid_region_mask"] = valid_region_mask
        if "has_alpha" in sig.parameters:
            kwargs["has_alpha"] = has_alpha
    except (TypeError, ValueError):
        pass

    res = metrics_mod.compute_sample_metrics(
        pred=pred,
        base=sample["base_s10"],
        gt=sample["gt"],
        img_a=sample["img_a"],
        img_c=sample["img_c"],
        damaged_mask=sample["damaged_mask"],
        flow_miss_mask=sample["flow_miss_mask"],
        alpha_mask=sample["alpha_mask"],
        **kwargs,
    )
    out = dict(res)

    dam = np.asarray(sample["damaged_mask"], dtype=bool)
    fm = np.asarray(sample["flow_miss_mask"], dtype=bool)
    clean = ~dam
    n_dam = int(np.sum(dam))
    n_fm = int(np.sum(fm))
    n_clean = int(np.sum(clean))

    dam_nonfinite = (n_dam > 0) and (not bool(np.all(np.isfinite(b_map[dam]))) or not bool(np.all(np.isfinite(p_map[dam]))))
    fm_nonfinite = (n_fm > 0) and (not bool(np.all(np.isfinite(b_map[fm]))) or not bool(np.all(np.isfinite(p_map[fm]))))
    clean_nonfinite = (n_clean > 0) and (not bool(np.all(np.isfinite(b_map[clean]))) or not bool(np.all(np.isfinite(p_map[clean]))))
    nonfinite_corrupted = bool(dam_nonfinite or fm_nonfinite or clean_nonfinite)

    if dam_nonfinite:
        out["recovery_all_damaged"] = float("nan")
        out["n_recovered_damaged"] = float("nan")
    if fm_nonfinite:
        out["net_flow_miss_recovery"] = float("nan")
        out["n_improved_fm"] = float("nan")
        out["n_worsened_fm"] = float("nan")
    if clean_nonfinite:
        out["delta_lpips_clean"] = float("nan")
        out["delta_lpips_clean_sum"] = float("nan")
    elif n_clean > 0 and _is_finite_number(out.get("delta_lpips_clean")):
        out["delta_lpips_clean_sum"] = float(np.sum(p_map[clean] - b_map[clean]))
    else:
        out["delta_lpips_clean_sum"] = 0.0 if n_clean == 0 else float("nan")

    out["nonfinite_corrupted"] = nonfinite_corrupted
    out["has_alpha"] = has_alpha
    if "halo_available" not in out:
        out["halo_available"] = bool(
            has_alpha
            and _is_finite_number(out.get("halo_ring_8_32px_lpips"))
            and int(out.get("halo_ring_px_count", 0)) > 0
        )
    if not has_alpha:
        out["halo_available"] = False
        out["halo_ring_8_32px_lpips"] = float("nan")
        out["halo_ring_px_count"] = 0

    out["triplet_id"] = str(sample.get("triplet_id", ""))
    out["clip_id"] = str(sample.get("clip_id", sample.get("triplet_id", "")))
    out["series"] = _extract_series_id(sample)
    out["dev_split"] = str(sample.get("dev_split", ""))
    out["motion_bucket"] = str(sample.get("motion_bucket", "unknown"))
    out["motion_mag_px"] = float(sample.get("motion_mag_px", float("nan")))
    return out


def _compute_fast_cal_metrics(
    sample: Mapping[str, Any],
    pred: np.ndarray,
    metrics_mod: Any,
    lpips_spatial_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    base_lpips_map: Optional[np.ndarray] = None,
    pred_lpips_map: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute exact recovery/net_flow_miss/delta_lpips_clean with strict NaN/Inf fail-closed validation."""
    b_map = (
        base_lpips_map
        if base_lpips_map is not None
        else metrics_mod.compute_spatial_lpips_map(sample["base_s10"], sample["gt"], lpips_spatial_fn)
    )
    p_map = (
        pred_lpips_map
        if pred_lpips_map is not None
        else metrics_mod.compute_spatial_lpips_map(pred, sample["gt"], lpips_spatial_fn)
    )
    dam = np.asarray(sample["damaged_mask"], dtype=bool)
    fm = np.asarray(sample["flow_miss_mask"], dtype=bool)
    clean = ~dam

    n_dam = int(np.sum(dam))
    n_fm = int(np.sum(fm))
    n_clean = int(np.sum(clean))

    dam_nonfinite = (n_dam > 0) and (not bool(np.all(np.isfinite(b_map[dam]))) or not bool(np.all(np.isfinite(p_map[dam]))))
    fm_nonfinite = (n_fm > 0) and (not bool(np.all(np.isfinite(b_map[fm]))) or not bool(np.all(np.isfinite(p_map[fm]))))
    clean_nonfinite = (n_clean > 0) and (not bool(np.all(np.isfinite(b_map[clean]))) or not bool(np.all(np.isfinite(p_map[clean]))))
    all_nonfinite = (not bool(np.all(np.isfinite(b_map)))) or (not bool(np.all(np.isfinite(p_map))))
    nonfinite_corrupted = bool(dam_nonfinite or fm_nonfinite or clean_nonfinite or all_nonfinite)

    if n_dam == 0:
        n_rec: Any = 0
        rec_rate = float("nan")
    elif dam_nonfinite:
        n_rec = float("nan")
        rec_rate = float("nan")
    else:
        rel_drop_d = (b_map[dam] - p_map[dam]) / np.maximum(b_map[dam], 1e-6)
        n_rec = int(np.sum(rel_drop_d >= 0.20))
        rec_rate = float(n_rec / n_dam)

    if n_fm == 0:
        n_imp: Any = 0
        n_wors: Any = 0
        nfm_rate = float("nan")
    elif fm_nonfinite:
        n_imp = float("nan")
        n_wors = float("nan")
        nfm_rate = float("nan")
    else:
        denom_fm = np.maximum(b_map[fm], 1e-6)
        rel_drop_f = (b_map[fm] - p_map[fm]) / denom_fm
        rel_inc_f = (p_map[fm] - b_map[fm]) / denom_fm
        n_imp = int(np.sum(rel_drop_f >= 0.20))
        n_wors = int(np.sum(rel_inc_f >= 0.20))
        nfm_rate = float((n_imp - n_wors) / n_fm)

    if n_clean == 0:
        d_clean = float("nan")
        d_clean_sum = 0.0
    elif clean_nonfinite:
        d_clean = float("nan")
        d_clean_sum = float("nan")
    else:
        diff_c = p_map[clean] - b_map[clean]
        d_clean_sum = float(np.sum(diff_c))
        d_clean = float(d_clean_sum / n_clean)

    if all_nonfinite:
        lp_p = float("nan")
        lp_b = float("nan")
        d_all = float("nan")
    else:
        lp_p = float(np.mean(p_map))
        lp_b = float(np.mean(b_map))
        d_all = lp_p - lp_b

    return {
        "triplet_id": str(sample.get("triplet_id", "")),
        "clip_id": str(sample.get("clip_id", sample.get("triplet_id", ""))),
        "series": _extract_series_id(sample),
        "dev_split": str(sample.get("dev_split", "")),
        "motion_bucket": str(sample.get("motion_bucket", "unknown")),
        "motion_mag_px": float(sample.get("motion_mag_px", float("nan"))),
        "nonfinite_corrupted": nonfinite_corrupted,
        "has_alpha": bool(sample.get("has_alpha", True)),
        "halo_available": False,
        "recovery_all_damaged": rec_rate,
        "n_recovered_damaged": n_rec,
        "n_damaged": n_dam,
        "net_flow_miss_recovery": nfm_rate,
        "n_improved_fm": n_imp,
        "n_worsened_fm": n_wors,
        "n_flow_miss": n_fm,
        "delta_lpips_clean": d_clean,
        "delta_lpips_clean_sum": d_clean_sum,
        "n_clean": n_clean,
        "lpips_all_pred": lp_p,
        "lpips_all_base": lp_b,
        "delta_lpips_all": d_all,
    }


def _to_csv_row(variant_name: str, role: str, m: Mapping[str, Any]) -> Dict[str, Any]:
    la = m.get("line_art") or {}
    return {
        "dev_split": m.get("dev_split", ""),
        "series": m.get("series", ""),
        "clip_id": m.get("clip_id", ""),
        "triplet_id": m.get("triplet_id", ""),
        "motion_bucket": m.get("motion_bucket", ""),
        "motion_mag_px": m.get("motion_mag_px", ""),
        "variant": variant_name,
        "role": role,
        "recovery_all_damaged": m.get("recovery_all_damaged", ""),
        "net_flow_miss_recovery": m.get("net_flow_miss_recovery", ""),
        "delta_lpips_clean": m.get("delta_lpips_clean", ""),
        "delta_lpips_all": m.get("delta_lpips_all", ""),
        "temporal_edge_err_vs_gt": m.get("temporal_edge_err_vs_gt", ""),
        "halo_ring_8_32px_lpips": m.get("halo_ring_8_32px_lpips", ""),
        "halo_available": m.get("halo_available", ""),
        "line_f1_1px": la.get("line_f1_1px", ""),
        "line_thickness_err_px": la.get("line_thickness_err_px", ""),
    }


def _clip_clustered_ratio_ci95_fallback(
    records: Sequence[Mapping[str, Any]],
    num_key: str,
    den_key: str,
    *,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """Pixel-weighted clip-clustered ratio bootstrap fallback (filters den <= 0 before resampling)."""
    by_clip: Dict[str, List[float]] = {}
    for r in records:
        den = r.get(den_key)
        num = r.get(num_key)
        if not _is_finite_number(den):
            return {"mean": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan"), "n_clips": 0, "valid": False}
        den_f = float(den)
        if den_f <= 0.0:
            continue
        if not _is_finite_number(num):
            return {"mean": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan"), "n_clips": 0, "valid": False}
        cid = str(r.get("clip_id", ""))
        acc = by_clip.setdefault(cid, [0.0, 0.0])
        acc[0] += float(num)
        acc[1] += den_f

    valid_clips = [(cid, pair[0], pair[1]) for cid, pair in sorted(by_clip.items()) if pair[1] > 0.0]
    if not valid_clips:
        return {"mean": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan"), "n_clips": 0, "valid": False}

    nums = np.asarray([c[1] for c in valid_clips], dtype=np.float64)
    dens = np.asarray([c[2] for c in valid_clips], dtype=np.float64)
    tot_den = float(np.sum(dens))
    if tot_den <= 0.0:
        return {"mean": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan"), "n_clips": 0, "valid": False}

    point_est = float(np.sum(nums) / tot_den)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, len(valid_clips), size=(int(n_bootstrap), len(valid_clips)))
    boot_num = nums[idx].sum(axis=1)
    boot_den = dens[idx].sum(axis=1)
    if np.any(boot_den <= 0.0):
        return {"mean": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan"), "n_clips": 0, "valid": False}
    ratios = boot_num / boot_den
    return {
        "mean": point_est,
        "ci95_lo": float(np.percentile(ratios, 2.5)),
        "ci95_hi": float(np.percentile(ratios, 97.5)),
        "n_clips": len(valid_clips),
        "valid": True,
    }


def _run_ratio_ci95(
    records: Sequence[Mapping[str, Any]],
    num_key: str,
    den_key: str,
    metrics_mod: Any,
    *,
    n_bootstrap: int,
    seed: int,
) -> Dict[str, Any]:
    # Filter den <= 0 before resampling (belt-and-suspenders with 25B), while keeping NaN/Inf on den > 0 fail-closed
    filtered: List[Mapping[str, Any]] = []
    for r in records:
        den = r.get(den_key)
        if not _is_finite_number(den):
            return {"mean": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan"), "n_clips": 0, "valid": False}
        if float(den) <= 0.0:
            continue
        if not _is_finite_number(r.get(num_key)):
            return {"mean": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan"), "n_clips": 0, "valid": False}
        filtered.append(r)

    if not filtered:
        return {"mean": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan"), "n_clips": 0, "valid": False}

    if hasattr(metrics_mod, "compute_clip_clustered_ratio_ci95"):
        return metrics_mod.compute_clip_clustered_ratio_ci95(
            filtered, num_key, den_key, n_bootstrap=int(n_bootstrap), seed=int(seed)
        )
    return _clip_clustered_ratio_ci95_fallback(filtered, num_key, den_key, n_bootstrap=int(n_bootstrap), seed=int(seed))


def aggregate_variant_metrics(
    per_sample_records: Sequence[Mapping[str, Any]],
    metrics_mod: Any,
    *,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """Aggregate sample metrics with pixel-weighted clip-clustered ratio CI95 (fail-closed on real NaN/Inf)."""
    if not per_sample_records:
        return {
            "valid": False,
            "n_samples": 0,
            "n_clips": 0,
            "n_halo_valid": 0,
            "n_effective_samples": {"total": 0},
            "recovery_all_damaged": float("nan"),
            "net_flow_miss_recovery": float("nan"),
            "ci95_lo": float("nan"),
            "ci95_hi": float("nan"),
            "delta_lpips_clean": float("nan"),
            "delta_lpips_all": float("nan"),
            "temporal_edge_err_vs_gt": float("nan"),
            "halo_ring_8_32px_lpips": float("nan"),
            "line_f1_1px": float("nan"),
            "line_thickness_err_px": float("nan"),
            "invalid_reasons": ["empty_records"],
        }

    invalid_reasons: List[str] = []
    tot_rec = 0.0
    tot_dam = 0.0
    tot_fm_imp = 0.0
    tot_fm_wors = 0.0
    tot_fm = 0.0
    tot_clean_sum = 0.0
    tot_clean_n = 0.0

    n_eff_rec = 0
    n_eff_fm = 0
    n_eff_clean = 0
    n_halo_valid = 0

    dl_all_vals: List[float] = []
    te_vals: List[float] = []
    halo_vals: List[float] = []
    lf1_vals: List[float] = []
    lthick_vals: List[float] = []

    rec_ratio_records: List[Dict[str, Any]] = []
    fm_ratio_records: List[Dict[str, Any]] = []
    clean_ratio_records: List[Dict[str, Any]] = []

    motion_buckets: Dict[str, Dict[str, float]] = {}
    d0_agg: Dict[str, Dict[str, float]] = {}

    for idx, r in enumerate(per_sample_records):
        clip_id = str(r.get("clip_id", r.get("triplet_id", f"clip_{idx}")))
        if r.get("nonfinite_corrupted") is True:
            invalid_reasons.append(f"sample[{idx}].nonfinite_corrupted")

        n_dam_raw = r.get("n_damaged")
        n_rec_raw = r.get("n_recovered_damaged")
        if not _is_finite_number(n_dam_raw):
            invalid_reasons.append(f"sample[{idx}].n_damaged_non_finite")
        else:
            n_dam_f = float(n_dam_raw)
            if n_dam_f > 0.0:
                if not _is_finite_number(r.get("recovery_all_damaged")) or not _is_finite_number(n_rec_raw):
                    invalid_reasons.append(f"sample[{idx}].recovery_all_damaged_non_finite")
                else:
                    n_eff_rec += 1
                    tot_rec += float(n_rec_raw)
                    tot_dam += n_dam_f
                    rec_ratio_records.append(
                        {"clip_id": clip_id, "n_recovered_damaged": float(n_rec_raw), "n_damaged": n_dam_f}
                    )

        n_fm_raw = r.get("n_flow_miss")
        n_imp_raw = r.get("n_improved_fm")
        n_wors_raw = r.get("n_worsened_fm")
        if not _is_finite_number(n_fm_raw):
            invalid_reasons.append(f"sample[{idx}].n_flow_miss_non_finite")
        else:
            n_fm_f = float(n_fm_raw)
            if n_fm_f > 0.0:
                if (
                    not _is_finite_number(r.get("net_flow_miss_recovery"))
                    or not _is_finite_number(n_imp_raw)
                    or not _is_finite_number(n_wors_raw)
                ):
                    invalid_reasons.append(f"sample[{idx}].net_flow_miss_recovery_non_finite")
                else:
                    n_eff_fm += 1
                    tot_fm_imp += float(n_imp_raw)
                    tot_fm_wors += float(n_wors_raw)
                    tot_fm += n_fm_f
                    fm_ratio_records.append(
                        {
                            "clip_id": clip_id,
                            "net_fm_num": float(n_imp_raw) - float(n_wors_raw),
                            "n_flow_miss": n_fm_f,
                        }
                    )

        n_clean_raw = r.get("n_clean", 0)
        d_clean_raw = r.get("delta_lpips_clean")
        if not _is_finite_number(n_clean_raw):
            invalid_reasons.append(f"sample[{idx}].n_clean_non_finite")
        else:
            n_clean_f = float(n_clean_raw)
            if n_clean_f > 0.0:
                if not _is_finite_number(d_clean_raw):
                    invalid_reasons.append(f"sample[{idx}].delta_lpips_clean_non_finite")
                else:
                    c_sum = (
                        float(r["delta_lpips_clean_sum"])
                        if _is_finite_number(r.get("delta_lpips_clean_sum"))
                        else float(d_clean_raw) * n_clean_f
                    )
                    n_eff_clean += 1
                    tot_clean_sum += c_sum
                    tot_clean_n += n_clean_f
                    clean_ratio_records.append(
                        {"clip_id": clip_id, "delta_lpips_clean_sum": c_sum, "n_clean": n_clean_f}
                    )

        if _is_finite_number(r.get("delta_lpips_all")):
            dl_all_vals.append(float(r["delta_lpips_all"]))
        if _is_finite_number(r.get("temporal_edge_err_vs_gt")):
            te_vals.append(float(r["temporal_edge_err_vs_gt"]))

        # Halo NaN when has_alpha=False / halo_available=False NEVER triggers invalid_reasons
        halo_avail = r.get("halo_available")
        has_alpha = r.get("has_alpha", True)
        if (halo_avail is not False) and (has_alpha is not False) and _is_finite_number(r.get("halo_ring_8_32px_lpips")):
            halo_vals.append(float(r["halo_ring_8_32px_lpips"]))
            n_halo_valid += 1

        la = r.get("line_art") or {}
        if _is_finite_number(la.get("line_f1_1px")):
            lf1_vals.append(float(la["line_f1_1px"]))
        if _is_finite_number(la.get("line_thickness_err_px")):
            lthick_vals.append(float(la["line_thickness_err_px"]))

        mb = str(r.get("motion_bucket", "unknown"))
        b_entry = motion_buckets.setdefault(mb, {"n_samples": 0.0, "n_rec": 0.0, "n_dam": 0.0, "clean_sum": 0.0, "clean_n": 0.0})
        b_entry["n_samples"] += 1.0
        if _is_finite_number(n_rec_raw) and _is_finite_number(n_dam_raw) and float(n_dam_raw) > 0:
            b_entry["n_rec"] += float(n_rec_raw)
            b_entry["n_dam"] += float(n_dam_raw)
        if _is_finite_number(d_clean_raw) and _is_finite_number(n_clean_raw) and float(n_clean_raw) > 0:
            b_entry["clean_sum"] += float(d_clean_raw) * float(n_clean_raw)
            b_entry["clean_n"] += float(n_clean_raw)

        d0_bd = r.get("d0_breakdown") or {}
        for cat_name, cat_info in d0_bd.items():
            if not isinstance(cat_info, Mapping):
                continue
            d_entry = d0_agg.setdefault(str(cat_name), {"n_px": 0.0, "n_damaged": 0.0, "n_recovered": 0.0})
            if _is_finite_number(cat_info.get("n_px")):
                d_entry["n_px"] += float(cat_info["n_px"])
            if _is_finite_number(cat_info.get("n_damaged")):
                d_entry["n_damaged"] += float(cat_info["n_damaged"])
            if _is_finite_number(cat_info.get("n_recovered")):
                d_entry["n_recovered"] += float(cat_info["n_recovered"])

    recovery_all = float(tot_rec / tot_dam) if tot_dam > 0.0 else float("nan")
    net_fm = float((tot_fm_imp - tot_fm_wors) / tot_fm) if tot_fm > 0.0 else float("nan")
    delta_clean = float(tot_clean_sum / tot_clean_n) if tot_clean_n > 0.0 else float("nan")

    if not _is_finite_number(recovery_all):
        invalid_reasons.append("recovery_all_damaged_total_den_zero")
    if not _is_finite_number(net_fm):
        invalid_reasons.append("net_flow_miss_total_den_zero")
    if not _is_finite_number(delta_clean):
        invalid_reasons.append("delta_lpips_clean_total_den_zero")

    if invalid_reasons:
        nfm_ci = {"mean": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan"), "n_clips": 0, "valid": False}
        rec_ci = {"mean": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan"), "n_clips": 0, "valid": False}
        clean_ci = {"mean": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan"), "n_clips": 0, "valid": False}
    else:
        rec_ci = _run_ratio_ci95(rec_ratio_records, "n_recovered_damaged", "n_damaged", metrics_mod, n_bootstrap=n_bootstrap, seed=seed)
        nfm_ci = _run_ratio_ci95(fm_ratio_records, "net_fm_num", "n_flow_miss", metrics_mod, n_bootstrap=n_bootstrap, seed=seed)
        clean_ci = _run_ratio_ci95(clean_ratio_records, "delta_lpips_clean_sum", "n_clean", metrics_mod, n_bootstrap=n_bootstrap, seed=seed)
        if not bool(rec_ci.get("valid", False)) or not _is_finite_number(rec_ci.get("ci95_lo")):
            invalid_reasons.append("recovery_ci95_invalid")
        if not bool(nfm_ci.get("valid", False)) or not _is_finite_number(nfm_ci.get("ci95_lo")):
            invalid_reasons.append("net_flow_miss_ci95_invalid")
        if not bool(clean_ci.get("valid", False)) or not _is_finite_number(clean_ci.get("ci95_lo")):
            invalid_reasons.append("delta_lpips_clean_ci95_invalid")

    mb_out: Dict[str, Dict[str, Any]] = {}
    for mb, vals in sorted(motion_buckets.items()):
        mb_out[mb] = {
            "n_samples": int(vals["n_samples"]),
            "recovery_all_damaged": float(vals["n_rec"] / vals["n_dam"]) if vals["n_dam"] > 0 else float("nan"),
            "delta_lpips_clean": float(vals["clean_sum"] / vals["clean_n"]) if vals["clean_n"] > 0 else float("nan"),
        }

    d0_out: Dict[str, Dict[str, Any]] = {}
    for cat_name, vals in sorted(d0_agg.items()):
        d0_out[cat_name] = {
            "n_px": int(vals["n_px"]),
            "n_damaged": int(vals["n_damaged"]),
            "n_recovered": int(vals["n_recovered"]),
            "recovery_rate": float(vals["n_recovered"] / vals["n_damaged"]) if vals["n_damaged"] > 0 else float("nan"),
        }

    n_effective_samples = {
        "total": len(per_sample_records),
        "recovery_all_damaged": int(n_eff_rec),
        "net_flow_miss_recovery": int(n_eff_fm),
        "delta_lpips_clean": int(n_eff_clean),
        "temporal_edge_err_vs_gt": len(te_vals),
        "line_art": len(lf1_vals),
        "halo_ring_8_32px_lpips": int(n_halo_valid),
    }

    return {
        "valid": len(invalid_reasons) == 0,
        "invalid_reasons": invalid_reasons,
        "ci_estimator": "pixel_weighted_clip_clustered_ratio_bootstrap",
        "n_samples": len(per_sample_records),
        "n_clips": int(nfm_ci.get("n_clips", len({str(r.get("clip_id", "")) for r in per_sample_records}))),
        "n_halo_valid": int(n_halo_valid),
        "n_effective_samples": n_effective_samples,
        "recovery_all_damaged": recovery_all,
        "recovery_all_damaged_ci95": rec_ci,
        "net_flow_miss_recovery": net_fm,
        "ci95_lo": float(nfm_ci["ci95_lo"]) if _is_finite_number(nfm_ci.get("ci95_lo")) else float("nan"),
        "ci95_hi": float(nfm_ci["ci95_hi"]) if _is_finite_number(nfm_ci.get("ci95_hi")) else float("nan"),
        "net_flow_miss_ci95": nfm_ci,
        "delta_lpips_clean": delta_clean,
        "delta_lpips_clean_ci95": clean_ci,
        "delta_lpips_all": float(np.mean(dl_all_vals)) if dl_all_vals else float("nan"),
        "temporal_edge_err_vs_gt": float(np.mean(te_vals)) if te_vals else float("nan"),
        "halo_ring_8_32px_lpips": float(np.mean(halo_vals)) if halo_vals else float("nan"),
        "line_f1_1px": float(np.mean(lf1_vals)) if lf1_vals else float("nan"),
        "line_thickness_err_px": float(np.mean(lthick_vals)) if lthick_vals else float("nan"),
        "motion_bucket_breakdown": mb_out,
        "d0_breakdown": d0_out,
    }


def _check_raw_candidate_finiteness(
    base_pred: np.ndarray,
    cand_pred: np.ndarray,
    base_lpips_map: np.ndarray,
    cand_lpips_map: np.ndarray,
    signals: Optional[Mapping[str, Any]] = None,
) -> Tuple[bool, List[str]]:
    """Verify finiteness of raw candidate/base arrays & LPIPS maps BEFORE oracle/gate selection."""
    reasons: List[str] = []
    if not bool(np.all(np.isfinite(np.asarray(base_pred, dtype=np.float32)))):
        reasons.append("raw_base_pred_non_finite")
    if not bool(np.all(np.isfinite(np.asarray(cand_pred, dtype=np.float32)))):
        reasons.append("raw_cand_pred_non_finite")
    if not bool(np.all(np.isfinite(np.asarray(base_lpips_map, dtype=np.float32)))):
        reasons.append("raw_base_lpips_map_non_finite")
    if not bool(np.all(np.isfinite(np.asarray(cand_lpips_map, dtype=np.float32)))):
        reasons.append("raw_cand_lpips_map_non_finite")
    if signals is not None:
        for sk in GATE_SIGNAL_KEYS:
            if sk in signals and signals[sk] is not None:
                arr = np.asarray(signals[sk], dtype=np.float32)
                if not bool(np.all(np.isfinite(arr))):
                    reasons.append(f"raw_signal_{sk}_non_finite")
    return (len(reasons) == 0), reasons


def _make_corrupted_sample_record(sample: Mapping[str, Any], reasons: Sequence[str]) -> Dict[str, Any]:
    """Build a fail-closed corrupted sample record so non-finite raw candidates cannot be masked."""
    dam = np.asarray(sample["damaged_mask"], dtype=bool)
    fm = np.asarray(sample["flow_miss_mask"], dtype=bool)
    clean = ~dam
    return {
        "triplet_id": str(sample.get("triplet_id", "")),
        "clip_id": str(sample.get("clip_id", sample.get("triplet_id", ""))),
        "series": _extract_series_id(sample),
        "dev_split": str(sample.get("dev_split", "")),
        "motion_bucket": str(sample.get("motion_bucket", "unknown")),
        "motion_mag_px": float(sample.get("motion_mag_px", float("nan"))),
        "nonfinite_corrupted": True,
        "nonfinite_reasons": list(reasons),
        "has_alpha": bool(sample.get("has_alpha", True)),
        "halo_available": False,
        "halo_ring_8_32px_lpips": float("nan"),
        "halo_ring_px_count": 0,
        "recovery_all_damaged": float("nan"),
        "n_recovered_damaged": float("nan"),
        "n_damaged": int(np.sum(dam)),
        "net_flow_miss_recovery": float("nan"),
        "n_improved_fm": float("nan"),
        "n_worsened_fm": float("nan"),
        "n_flow_miss": int(np.sum(fm)),
        "delta_lpips_clean": float("nan"),
        "delta_lpips_clean_sum": float("nan"),
        "n_clean": int(np.sum(clean)),
        "lpips_all_pred": float("nan"),
        "lpips_all_base": float("nan"),
        "delta_lpips_all": float("nan"),
        "temporal_edge_err_vs_gt": float("nan"),
        "line_art": {},
        "d0_breakdown": {},
    }


def _select_best_gate_from_records(
    gate_grid: Sequence[Mapping[str, Any]],
    records_by_cfg: Sequence[Sequence[Mapping[str, Any]]],
    active_fracs_by_cfg: Sequence[Sequence[float]],
    metrics_mod: Any,
    *,
    n_bootstrap: int = 200,
    seed: int = DEFAULT_SEED,
    allow_corrupted_fallback: bool = False,
) -> Dict[str, Any]:
    """Select and freeze 1 gate config from pre-accumulated cal32 scalar records."""
    grid_results: List[Dict[str, Any]] = []
    for cfg_idx, cfg in enumerate(gate_grid):
        agg = aggregate_variant_metrics(records_by_cfg[cfg_idx], metrics_mod, n_bootstrap=n_bootstrap, seed=seed)
        fracs = active_fracs_by_cfg[cfg_idx]
        grid_results.append(
            {
                "cfg_idx": cfg_idx,
                "config": dict(cfg),
                "cal32_summary": agg,
                "mean_active_px_frac": float(np.mean(fracs)) if fracs else 0.0,
            }
        )

    valid_results = [
        item
        for item in grid_results
        if item["cal32_summary"].get("valid")
        and _is_finite_number(item["cal32_summary"].get("recovery_all_damaged"))
        and _is_finite_number(item["cal32_summary"].get("delta_lpips_clean"))
        and _is_finite_number(item["cal32_summary"].get("net_flow_miss_recovery"))
        and _is_finite_number(item["cal32_summary"].get("ci95_lo"))
    ]
    if not valid_results:
        if allow_corrupted_fallback:
            return {
                "cal32_valid": False,
                "frozen_cfg_idx": 0,
                "frozen_config": dict(gate_grid[0]),
                "selection_tier": "corrupted_nonfinite",
                "cal32_summary": grid_results[0]["cal32_summary"],
                "mean_active_px_frac": grid_results[0]["mean_active_px_frac"],
                "grid_results": grid_results,
            }
        raise ValueError("No valid finite gate configuration found on cal32.")

    tier1 = [x for x in valid_results if float(x["cal32_summary"]["delta_lpips_clean"]) <= CLEAN_LPIPS_PASS_MAX]
    tier2 = [x for x in valid_results if float(x["cal32_summary"]["delta_lpips_clean"]) <= CLEAN_LPIPS_DIRECTIONAL_MAX]

    def _rank_key(item: Mapping[str, Any]) -> Tuple[float, float, float]:
        s = item["cal32_summary"]
        return (
            float(s["recovery_all_damaged"]),
            float(s["net_flow_miss_recovery"]),
            -float(s["delta_lpips_clean"]),
        )

    if tier1:
        chosen = max(tier1, key=_rank_key)
        tier = "clean_le_0.001"
    elif tier2:
        chosen = max(tier2, key=_rank_key)
        tier = "clean_le_0.005"
    else:
        chosen = min(
            valid_results,
            key=lambda x: (
                float(x["cal32_summary"]["delta_lpips_clean"]),
                -float(x["cal32_summary"]["recovery_all_damaged"]),
            ),
        )
        tier = "min_clean_fallback"

    return {
        "cal32_valid": True,
        "frozen_cfg_idx": int(chosen["cfg_idx"]),
        "frozen_config": dict(chosen["config"]),
        "selection_tier": tier,
        "cal32_summary": chosen["cal32_summary"],
        "mean_active_px_frac": chosen["mean_active_px_frac"],
        "grid_results": grid_results,
    }


def _select_best_arm3_spec(
    spec_names: Sequence[str],
    spec_calibrations: Mapping[str, Mapping[str, Any]],
) -> Tuple[str, List[str]]:
    def _spec_tier(sn: str) -> int:
        tier = spec_calibrations[sn]["gate_calibration"]["selection_tier"]
        if tier == "clean_le_0.001":
            return 2
        if tier == "clean_le_0.005":
            return 1
        return 0

    def _spec_rank(sn: str) -> Tuple[int, float, float, float, float]:
        b_sum = spec_calibrations[sn]["gate_calibration"]["cal32_summary"]
        a_sum = spec_calibrations[sn]["cal32_oracle_17px"]
        b_rec = float(b_sum["recovery_all_damaged"]) if _is_finite_number(b_sum.get("recovery_all_damaged")) else -1e9
        a_rec = float(a_sum["recovery_all_damaged"]) if _is_finite_number(a_sum.get("recovery_all_damaged")) else -1e9
        b_nfm = float(b_sum["net_flow_miss_recovery"]) if _is_finite_number(b_sum.get("net_flow_miss_recovery")) else -1e9
        b_clean = float(b_sum["delta_lpips_clean"]) if _is_finite_number(b_sum.get("delta_lpips_clean")) else 1e9
        return (_spec_tier(sn), b_rec, a_rec, b_nfm, -b_clean)

    frozen_spec_name = max(spec_names, key=_spec_rank)
    diagnostic_specs = [sn for sn in spec_names if sn != frozen_spec_name]
    return frozen_spec_name, diagnostic_specs


def calibrate_free_gt_gate_on_cal32(
    cal32_samples: Sequence[Mapping[str, Any]],
    arm_extractor: Callable[[Mapping[str, Any]], Mapping[str, Any]],
    metrics_mod: Any,
    *,
    gate_grid: Sequence[Mapping[str, Any]] = DEFAULT_GATE_GRID,
    lpips_spatial_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    base_lpips_cache: Optional[Mapping[str, np.ndarray]] = None,
    n_bootstrap: int = 200,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """Sweep free-GT gate configs strictly on cal32 and freeze EXACTLY 1 config."""
    _assert_cal32_only(cal32_samples, "calibrate_free_gt_gate_on_cal32")
    if not gate_grid:
        raise ValueError("gate_grid must be non-empty.")

    records_by_cfg: List[List[Dict[str, Any]]] = [[] for _ in gate_grid]
    fracs_by_cfg: List[List[float]] = [[] for _ in gate_grid]

    for sample in cal32_samples:
        arm_data = arm_extractor(sample)
        cand_pred = arm_data.get("pred_full_inject", arm_data.get("pred"))
        signals = arm_data.get("signals") or {}
        tid = str(sample.get("triplet_id", ""))
        b_map = (
            base_lpips_cache[tid]
            if (base_lpips_cache is not None and tid in base_lpips_cache)
            else metrics_mod.compute_spatial_lpips_map(sample["base_s10"], sample["gt"], lpips_spatial_fn)
        )
        c_map = metrics_mod.compute_spatial_lpips_map(cand_pred, sample["gt"], lpips_spatial_fn)
        mask_cache: Dict[bytes, np.ndarray] = {}
        raw_ok_b, raw_reasons_b = _check_raw_candidate_finiteness(sample["base_s10"], cand_pred, b_map, c_map, signals=signals)

        for cfg_idx, cfg in enumerate(gate_grid):
            if not raw_ok_b:
                fracs_by_cfg[cfg_idx].append(0.0)
                records_by_cfg[cfg_idx].append(_make_corrupted_sample_record(sample, raw_reasons_b))
                continue
            gated = apply_free_gt_gate(sample["base_s10"], cand_pred, signals, cfg)
            p_map = _resolve_masked_lpips_map(
                gated["pred"], sample["gt"], gated["gate_mask"], b_map, c_map, mask_cache, metrics_mod, lpips_spatial_fn
            )
            fracs_by_cfg[cfg_idx].append(float(gated["active_px_frac"]))
            records_by_cfg[cfg_idx].append(
                _compute_fast_cal_metrics(sample, gated["pred"], metrics_mod, lpips_spatial_fn, b_map, p_map)
            )

    return _select_best_gate_from_records(
        gate_grid, records_by_cfg, fracs_by_cfg, metrics_mod, n_bootstrap=n_bootstrap, seed=seed
    )


def select_and_freeze_arm3_radius_on_cal32(
    cal32_samples: Sequence[Mapping[str, Any]],
    metrics_mod: Any,
    *,
    gate_grid: Sequence[Mapping[str, Any]] = DEFAULT_GATE_GRID,
    lpips_spatial_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    base_lpips_cache: Optional[Mapping[str, np.ndarray]] = None,
    n_bootstrap: int = 200,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """Select and freeze EXACTLY 1 Arm 3 windowed radius spec strictly from cal32 (Veren rule)."""
    _assert_cal32_only(cal32_samples, "select_and_freeze_arm3_radius_on_cal32")

    first_arm3 = cal32_samples[0].get("arm3_windowed") or {}
    spec_names = sorted(k for k, v in first_arm3.items() if isinstance(v, Mapping) and ("pred_full_inject" in v or "pred" in v))
    if not spec_names:
        raise ValueError("cal32 samples contain no valid windowed specs in arm3_windowed.")

    spec_calibrations: Dict[str, Dict[str, Any]] = {}
    for spec_name in spec_names:
        cal_gate = calibrate_free_gt_gate_on_cal32(
            cal32_samples,
            lambda s, sn=spec_name: s["arm3_windowed"][sn],
            metrics_mod,
            gate_grid=gate_grid,
            lpips_spatial_fn=lpips_spatial_fn,
            base_lpips_cache=base_lpips_cache,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        oracle_records: List[Dict[str, Any]] = []
        for sample in cal32_samples:
            arm_data = sample["arm3_windowed"][spec_name]
            cand_pred = arm_data.get("pred_full_inject", arm_data.get("pred"))
            tid = str(sample.get("triplet_id", ""))
            b_map = (
                base_lpips_cache[tid]
                if (base_lpips_cache is not None and tid in base_lpips_cache)
                else metrics_mod.compute_spatial_lpips_map(sample["base_s10"], sample["gt"], lpips_spatial_fn)
            )
            c_map = metrics_mod.compute_spatial_lpips_map(cand_pred, sample["gt"], lpips_spatial_fn)
            raw_ok_a, raw_reasons_a = _check_raw_candidate_finiteness(sample["base_s10"], cand_pred, b_map, c_map)
            if not raw_ok_a:
                oracle_records.append(_make_corrupted_sample_record(sample, raw_reasons_a))
                continue
            sel = apply_oracle_selection_proxy(
                sample["base_s10"],
                cand_pred,
                sample["gt"],
                lpips_spatial_fn=lpips_spatial_fn,
                block_size=ORACLE_DECISION_BLOCK_SIZE,
                base_lpips_map=b_map,
                cand_lpips_map=c_map,
            )
            p_map = _resolve_masked_lpips_map(
                sel["pred"], sample["gt"], sel["select_mask"], b_map, c_map, {}, metrics_mod, lpips_spatial_fn
            )
            oracle_records.append(_compute_fast_cal_metrics(sample, sel["pred"], metrics_mod, lpips_spatial_fn, b_map, p_map))
        oracle_agg = aggregate_variant_metrics(oracle_records, metrics_mod, n_bootstrap=n_bootstrap, seed=seed)

        first_spec = first_arm3[spec_name]
        spec_calibrations[spec_name] = {
            "spec_name": spec_name,
            "radius_feat": first_spec.get("radius_feat"),
            "feat_stride": first_spec.get("feat_stride"),
            "cell_px": first_spec.get("cell_px"),
            "search_r_cells": first_spec.get("search_r_cells"),
            "effective_radius_px": first_spec.get("effective_radius_px"),
            "prior_splat_conf_role": first_spec.get("prior_splat_conf_role", "diagnostic_only"),
            "gate_calibration": cal_gate,
            "cal32_oracle_17px": oracle_agg,
        }

    frozen_spec_name, diagnostic_specs = _select_best_arm3_spec(spec_names, spec_calibrations)
    return {
        "frozen_spec_name": frozen_spec_name,
        "diagnostic_only_specs": diagnostic_specs,
        "frozen_gate_config": dict(spec_calibrations[frozen_spec_name]["gate_calibration"]["frozen_config"]),
        "spec_calibrations": spec_calibrations,
    }


def evaluate_locked_decision_table(
    arm2_a: Mapping[str, Any],
    arm2_b: Mapping[str, Any],
    arm3_a: Mapping[str, Any],
    arm3_b: Mapping[str, Any],
    *,
    arm3_frozen_spec: str = "windowed",
    recovery_thresh: float = RECOVERY_PASS_THRESH,
    clean_pass_max: float = CLEAN_LPIPS_PASS_MAX,
    clean_directional_max: float = CLEAN_LPIPS_DIRECTIONAL_MAX,
) -> Dict[str, Any]:
    """Fail-closed 4-case locked decision table (A1, A2, B, C, or HOLD_UNDEFINED).

    Validates finiteness of ALL decision fields including ``ci95_lo`` on ALL 4 entries (2a, 2b, 3a, 3b).
    """
    undefined_reasons: List[str] = []

    def _check_entry(tag: str, entry: Mapping[str, Any], require_directional: bool) -> None:
        if not isinstance(entry, Mapping):
            undefined_reasons.append(f"{tag}:not_a_mapping")
            return
        if entry.get("valid") is False:
            undefined_reasons.append(f"{tag}:valid_is_false")
        # Addendum 3c Blocker 3: ci95_lo MUST be finite on ALL 4 entries (2a, 2b, 3a, 3b)
        req_keys = ["recovery_all_damaged", "delta_lpips_clean", "ci95_lo"]
        if require_directional:
            req_keys.append("net_flow_miss_recovery")
        for k in req_keys:
            if k not in entry or not _is_finite_number(entry.get(k)):
                undefined_reasons.append(f"{tag}.{k}_undefined_or_non_finite")
        if (not require_directional) and ("net_flow_miss_recovery" in entry) and (not _is_finite_number(entry.get("net_flow_miss_recovery"))):
            undefined_reasons.append(f"{tag}.net_flow_miss_recovery_non_finite")

    _check_entry("2a", arm2_a, require_directional=False)
    _check_entry("2b", arm2_b, require_directional=True)
    _check_entry("3a", arm3_a, require_directional=False)
    _check_entry("3b", arm3_b, require_directional=True)

    thresholds = {
        "recovery_pass_thresh": float(recovery_thresh),
        "clean_lpips_pass_max": float(clean_pass_max),
        "clean_lpips_directional_max": float(clean_directional_max),
        "oracle_decision_block_size": ORACLE_DECISION_BLOCK_SIZE,
    }

    if undefined_reasons:
        return {
            "decision": "HOLD_UNDEFINED",
            "winner_arm": None,
            "winner_spec": None,
            "flags": {},
            "undefined_reasons": undefined_reasons,
            "thresholds": thresholds,
            "next_action": "HOLD_AND_AUDIT_UNDEFINED_METRICS",
            "rationale": "Fail-closed: one or more required decision metrics (including ci95_lo on 2a/2b/3a/3b) are NaN/Inf/None/invalid.",
        }

    r2a, c2a = float(arm2_a["recovery_all_damaged"]), float(arm2_a["delta_lpips_clean"])
    r2b, c2b = float(arm2_b["recovery_all_damaged"]), float(arm2_b["delta_lpips_clean"])
    nfm2b, ci2b = float(arm2_b["net_flow_miss_recovery"]), float(arm2_b["ci95_lo"])

    r3a, c3a = float(arm3_a["recovery_all_damaged"]), float(arm3_a["delta_lpips_clean"])
    r3b, c3b = float(arm3_b["recovery_all_damaged"]), float(arm3_b["delta_lpips_clean"])
    nfm3b, ci3b = float(arm3_b["net_flow_miss_recovery"]), float(arm3_b["ci95_lo"])

    pass_2a = (r2a >= recovery_thresh) and (c2a <= clean_pass_max)
    pass_3a = (r3a >= recovery_thresh) and (c3a <= clean_pass_max)
    pass_2b = (r2b >= recovery_thresh) and (c2b <= clean_pass_max)
    pass_3b = (r3b >= recovery_thresh) and (c3b <= clean_pass_max)
    searah_2b = (nfm2b > 0.0) and (ci2b > 0.0) and (c2b <= clean_directional_max)
    searah_3b = (nfm3b > 0.0) and (ci3b > 0.0) and (c3b <= clean_directional_max)

    flags = {
        "pass_2a": pass_2a,
        "pass_2b": pass_2b,
        "searah_2b": searah_2b,
        "pass_3a": pass_3a,
        "pass_3b": pass_3b,
        "searah_3b": searah_3b,
    }

    if (not pass_2a) and (not pass_3a):
        return {
            "decision": "CASE_A1",
            "winner_arm": None,
            "winner_spec": None,
            "flags": flags,
            "undefined_reasons": [],
            "thresholds": thresholds,
            "next_action": "CANCEL_AC_CORRELATION_PROCEED_FALLBACK_ARCHITECTURE",
            "rationale": "Both 2a (global) and 3a (windowed frozen radius) failed ORACLE_SELECTION_PROXY 17px.",
        }

    b_winners: List[Tuple[Tuple[float, float], str, str]] = []
    if pass_2a and pass_2b:
        b_winners.append(((r2b, r2a), "arm2_global", "global"))
    if pass_3a and pass_3b:
        b_winners.append(((r3b, r3a), "arm3_windowed", str(arm3_frozen_spec)))

    if b_winners:
        _, win_arm, win_spec = max(b_winners, key=lambda x: x[0])
        return {
            "decision": "CASE_B",
            "winner_arm": win_arm,
            "winner_spec": win_spec,
            "flags": flags,
            "undefined_reasons": [],
            "thresholds": thresholds,
            "next_action": "PROCEED_STAGE1_CORRELATION_MODULE",
            "rationale": f"{win_arm} ({win_spec}) passed both a (17px oracle) and b (frozen free-GT gate) on hold24.",
        }

    c_winners: List[Tuple[Tuple[float, float], str, str]] = []
    if pass_2a and searah_2b:
        c_winners.append(((r2a, nfm2b), "arm2_global", "global"))
    if pass_3a and searah_3b:
        c_winners.append(((r3a, nfm3b), "arm3_windowed", str(arm3_frozen_spec)))

    if c_winners:
        _, win_arm, win_spec = max(c_winners, key=lambda x: x[0])
        return {
            "decision": "CASE_C",
            "winner_arm": win_arm,
            "winner_spec": win_spec,
            "flags": flags,
            "undefined_reasons": [],
            "thresholds": thresholds,
            "next_action": "RUN_EXACTLY_ONE_LOCKED_SHORT_G1_ON_CAL32_SPLIT",
            "rationale": (
                f"{win_arm} ({win_spec}) passed a (17px oracle) and showed directional free-GT signal "
                f"(net_flow_miss > 0, CI95_lo > 0, clean <= +0.005) on hold24; run 1 locked short G1."
            ),
        }

    return {
        "decision": "CASE_A2",
        "winner_arm": None,
        "winner_spec": None,
        "flags": flags,
        "undefined_reasons": [],
        "thresholds": thresholds,
        "next_action": "CANCEL_AC_CORRELATION_PROCEED_FALLBACK_ARCHITECTURE",
        "rationale": "At least one arm passed a (17px oracle), but all passing arms failed both b and directional signal.",
    }


def build_case_c_g1_split_from_cal32(
    cal32_rows: Sequence[Mapping[str, Any]],
    *,
    seed: int = DEFAULT_SEED,
    expected_total: int = 32,
    train_per_series: int = 6,
    unseen_per_series: int = 2,
) -> Dict[str, Any]:
    """Build locked 24-train + 8-unseen G1 split exclusively from cal32 (Claude1 rule)."""
    if len(cal32_rows) != expected_total:
        raise ValueError(f"Expected exactly {expected_total} cal32 rows, got {len(cal32_rows)}.")

    cal_set = set(DEV_CAL_SERIES)
    hold_set = set(DEV_HOLD_SERIES)
    seen_tids: set[str] = set()
    by_series: Dict[str, List[Dict[str, Any]]] = {s: [] for s in DEV_CAL_SERIES}

    for idx, row in enumerate(cal32_rows):
        series = _extract_series_id(row)
        split = str(row.get("dev_split", "cal32")).strip()
        tid = str(row.get("triplet_id", "")).strip()

        if not tid:
            raise ValueError(f"cal32_rows[{idx}] missing triplet_id.")
        if tid in seen_tids:
            raise ValueError(f"Duplicate triplet_id in cal32_rows: '{tid}'.")
        seen_tids.add(tid)

        if split != "cal32":
            raise ValueError(f"cal32_rows[{idx}] has dev_split='{split}', forbidden outside cal32.")
        if series in hold_set:
            raise ValueError(f"Forbidden hold24 series '{series}' detected in Case-C G1 split.")
        if series in FORBIDDEN_HOLDOUT_G2_SERIES:
            raise ValueError(f"Forbidden holdout G2 series '{series}' detected in Case-C G1 split.")
        if series not in cal_set:
            raise ValueError(f"Unknown or non-cal32 series '{series}' in Case-C G1 split.")

        for k, v in row.items():
            if isinstance(v, str):
                low = v.replace("\\", "/").lower()
                for tok in FORBIDDEN_PATH_TOKENS:
                    if tok in low:
                        raise ValueError(f"Forbidden token '{tok}' in cal32_rows[{idx}]['{k}']='{v}'.")

        by_series[series].append(dict(row))

    per_series_expected = train_per_series + unseen_per_series
    rng = random.Random(int(seed))
    train24: List[Dict[str, Any]] = []
    unseen8: List[Dict[str, Any]] = []
    series_breakdown: Dict[str, Dict[str, int]] = {}

    for series in DEV_CAL_SERIES:
        items = sorted(by_series[series], key=lambda r: str(r.get("triplet_id", "")))
        if len(items) != per_series_expected:
            raise ValueError(
                f"Series '{series}' has {len(items)} rows in cal32, expected {per_series_expected}."
            )
        rng.shuffle(items)
        s_train = items[:train_per_series]
        s_unseen = items[train_per_series:]
        for r in s_train:
            r_copy = dict(r)
            r_copy["case_c_g1_role"] = "train24"
            train24.append(r_copy)
        for r in s_unseen:
            r_copy = dict(r)
            r_copy["case_c_g1_role"] = "unseen8"
            unseen8.append(r_copy)
        series_breakdown[series] = {"train24": len(s_train), "unseen8": len(s_unseen)}

    train_ids = {str(r["triplet_id"]) for r in train24}
    unseen_ids = {str(r["triplet_id"]) for r in unseen8}
    if train_ids & unseen_ids:
        raise ValueError("Overlap detected between Case-C train24 and unseen8.")
    if len(train24) != len(DEV_CAL_SERIES) * train_per_series or len(unseen8) != len(DEV_CAL_SERIES) * unseen_per_series:
        raise ValueError("Unexpected Case-C split sizes after stratification.")

    canonical_lines = sorted(
        [f"train24|{_extract_series_id(r)}|{r['triplet_id']}" for r in train24]
        + [f"unseen8|{_extract_series_id(r)}|{r['triplet_id']}" for r in unseen8]
    )
    split_sha256 = hashlib.sha256("\n".join(canonical_lines).encode("utf-8")).hexdigest()

    return {
        "plan_digest": PLAN_DIGEST_LOCKED,
        "source_split": "cal32_only",
        "seed": int(seed),
        "split_sha256": split_sha256,
        "n_train24": len(train24),
        "n_unseen8": len(unseen8),
        "series_breakdown": series_breakdown,
        "excluded_hold24_series": list(DEV_HOLD_SERIES),
        "excluded_g2_series": sorted(FORBIDDEN_HOLDOUT_G2_SERIES),
        "train24": train24,
        "unseen8": unseen8,
        "locked_pass_criteria": {
            "max_locked_runs": 1,
            "train24": {
                "gap_closure_to_a_min": 0.50,
                "delta_lpips_clean_max": CLEAN_LPIPS_PASS_MAX,
                "require_line_art_and_temporal_edge_pass": True,
                "line_art_and_temporal_edge_criterion": (
                    "relative_to_baseline_pre_s10_on_real_clips_not_absolute_0.80_synthetic_threshold"
                ),
            },
            "unseen8": {
                "delta_lpips_clean_max": CLEAN_LPIPS_PASS_MAX,
                "net_flow_miss_recovery_gt": 0.0,
                "net_flow_miss_ci95_lo_gt": 0.0,
                "must_beat_no_module_control_same_budget": True,
            },
            "on_pass": "PROMOTE_TO_CASE_B",
            "on_fail": "CANCEL_TO_CASE_A",
        },
    }


def _aggregate_residual_audit_records(residual_records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    keys = (
        "median",
        "p75",
        "p90",
        "p95",
        "mean",
        "crop576_clip_pct",
        "rel_ac_median",
        "rel_ac_p75",
        "rel_ac_p90",
        "rel_ac_p95",
        "rel_ac_mean",
    )
    acc: Dict[str, List[float]] = {k: [] for k in keys}
    for ra in residual_records:
        for k in keys:
            if _is_finite_number(ra.get(k)):
                acc[k].append(float(ra[k]))
    return {k: (float(np.mean(v)) if v else float("nan")) for k, v in acc.items()}


def _maybe_release_cuda_cache(device: str) -> None:
    if str(device).startswith("cuda") and "torch" in sys.modules:
        torch_mod = sys.modules["torch"]
        if hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()


def _query_peak_cuda_vram_mib(device: str) -> Optional[float]:
    if str(device).startswith("cuda") and "torch" in sys.modules:
        torch_mod = sys.modules["torch"]
        if hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
            return float(torch_mod.cuda.max_memory_allocated() / (1024.0 * 1024.0))
    return None


def _render_report_markdown(summary: Mapping[str, Any]) -> str:
    dec = summary["decision"]
    hold = summary.get("hold24") or {}
    arm3_cal = summary.get("arm3_calibration") or {}
    lines = [
        "# WF #25 Rev 2 — Pra-Uji #0 (Flow Correlation v3) Report",
        "",
        f"- **Plan Digest:** `{summary['plan_digest']}`",
        f"- **Decision:** **`{dec['decision']}`** (`winner_arm={dec.get('winner_arm')}`, `winner_spec={dec.get('winner_spec')}`)",
        f"- **Next Action:** `{dec['next_action']}`",
        f"- **Rationale:** {dec['rationale']}",
        f"- **RAFT Logged Resolution:** `{summary['raft_hw_logged']}`",
        f"- **G1 Calibration Controls Passed:** `{summary['g1_calibration']['all_invariants_passed']}`",
        f"- **Arm 2 Selection Tier (cal32):** `{summary['arm2_calibration'].get('selection_tier')}`",
        f"- **Arm 3 Frozen Decision Radius (cal32):** `{arm3_cal.get('frozen_spec_name')}` (diagnostic only: `{arm3_cal.get('diagnostic_only_specs')}`)",
        f"- **Telemetry:** `total_elapsed_sec={summary['telemetry']['total_elapsed_sec']:.2f}`, `peak_cuda_vram_mib={summary['telemetry']['peak_cuda_vram_mib']}`",
        "",
        "## Arm 3 Windowed Specs Metadata (cal32)",
        "",
        "| Spec | Role | `cell_px` | `search_r_cells` | `effective_radius_px` | `prior_splat_conf_role` | `selection_tier` |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    frozen_sn = arm3_cal.get("frozen_spec_name")
    for sn, sc in sorted((arm3_cal.get("spec_calibrations") or {}).items()):
        role = "decision_frozen" if sn == frozen_sn else "diagnostic_only"
        lines.append(
            f"| `{sn}` | `{role}` | `{sc.get('cell_px')}` | `{sc.get('search_r_cells')}` | "
            f"`{sc.get('effective_radius_px')}` | `{sc.get('prior_splat_conf_role', 'diagnostic_only')}` | `{sc.get('selection_tier')}` |"
        )

    lines.extend(
        [
            "",
            "## Holdout Dev 24 Clips (Decision Table Inputs — Identical 24 Clips)",
            "",
            "| Variant | Role | Recovery All | Net Flow-Miss | CI95 Lo (FM) | ΔLPIPS Clean | Temporal Edge Err | Line F1 (1px) | Halo 8-32px (`n_halo_valid`) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    rows_spec = [
        ("arm1_asym", "diag_oracle_teacher"),
        ("arm1_sym", "diag_oracle_teacher"),
        ("arm2_a_17px", "decision_2a"),
        ("arm2_a_65px_diag", "diag_65px"),
        ("arm2_b_frozen", "decision_2b"),
        ("arm3_a_17px_frozen", "decision_3a"),
        ("arm3_a_65px_diag", "diag_65px"),
        ("arm3_b_frozen", "decision_3b"),
        ("arm4_pre_s05", "diag_fallback_ref"),
        ("arm4_pre_adaptive_nohead", "diag_fallback_ref"),
    ]
    for key, role in rows_spec:
        m = hold.get(key, {})

        def _fmt(v: Any) -> str:
            return f"{float(v):.5f}" if _is_finite_number(v) else "NaN"

        lines.append(
            f"| `{key}` | `{role}` | {_fmt(m.get('recovery_all_damaged'))} | "
            f"{_fmt(m.get('net_flow_miss_recovery'))} | {_fmt(m.get('ci95_lo'))} | "
            f"{_fmt(m.get('delta_lpips_clean'))} | {_fmt(m.get('temporal_edge_err_vs_gt'))} | "
            f"{_fmt(m.get('line_f1_1px'))} | {_fmt(m.get('halo_ring_8_32px_lpips'))} ({m.get('n_halo_valid', 0)}) |"
        )
    lines.extend(
        [
            "",
            "## Post-block0 Residual & Relative A–C Audit (Holdout Dev 24)",
            f"- Summary: `{json.dumps(_sanitize_for_json(summary['residual_audit_hold24']))}`",
            "",
            "## Case-C G1 Split (Strictly from cal32)",
            f"- `n_train24={summary['case_c_g1_split_meta']['n_train24']}`, `n_unseen8={summary['case_c_g1_split_meta']['n_unseen8']}`, `split_sha256={summary['case_c_g1_split_meta']['split_sha256']}`",
            "",
        ]
    )
    return "\n".join(lines)


def _lazy_import_default_modules() -> Tuple[Any, Any]:
    scripts_dir = str(Path(__file__).resolve().parent)
    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    data_mod = importlib.import_module("precheck_v3.data_and_models")
    metrics_mod = importlib.import_module("precheck_v3.metrics_g1_v3")
    return data_mod, metrics_mod


def _extract_arm3_spec_names(sample: Mapping[str, Any]) -> List[str]:
    arm3 = sample.get("arm3_windowed") or {}
    names = sorted(k for k, v in arm3.items() if isinstance(v, Mapping) and ("pred_full_inject" in v or "pred" in v))
    if not names:
        raise ValueError("Sample contains no valid windowed specs in arm3_windowed.")
    return names


def run_precheck_v3(
    *,
    data_root: Path | str = DEFAULT_DATA_ROOT,
    manifest_csv: Optional[Path | str] = None,
    out_dir: Optional[Path | str] = None,
    device: str = "cpu",
    raft_hw: Tuple[int, int] = DEFAULT_RAFT_HW,
    bootstrap_b: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_SEED,
    dry_run_mock: bool = False,
    resume: bool = True,
    limit_cal: int = 0,
    limit_hold: int = 0,
    gate_grid: Sequence[Mapping[str, Any]] = DEFAULT_GATE_GRID,
    load_splits_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    build_models_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    run_arms_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    metrics_mod: Optional[Any] = None,
) -> Dict[str, Any]:
    """Execute WF #25 Rev 2 (+ Addendum 3c) Pra-Uji #0 with O(1) streaming RAM, atomic resume & DI."""
    t_run_start = time.perf_counter()
    if int(limit_cal) < 0 or int(limit_hold) < 0:
        raise ValueError(f"limit_cal and limit_hold must be >= 0, got {(limit_cal, limit_hold)}")
    is_smoke_test = (int(limit_cal) > 0) or (int(limit_hold) > 0)

    root_path = Path(data_root)
    manifest_path = Path(manifest_csv) if manifest_csv is not None else (root_path / DEFAULT_DIAG_MANIFEST_REL)
    target_out = Path(out_dir) if out_dir is not None else (root_path / DEFAULT_OUT_DIR_REL)
    safe_out = assert_safe_output_dir(target_out, data_root=root_path)

    if not gate_grid:
        raise ValueError("gate_grid must be non-empty.")

    if load_splits_fn is None or build_models_fn is None or run_arms_fn is None or metrics_mod is None:
        d_mod, m_mod = _lazy_import_default_modules()
        if load_splits_fn is None:
            load_splits_fn = d_mod.load_dev56_and_locked_splits
        if build_models_fn is None:
            build_models_fn = d_mod.build_precheck_models
        if run_arms_fn is None:
            run_arms_fn = d_mod.run_four_arms_on_sample
        if metrics_mod is None:
            metrics_mod = m_mod

    splits = load_splits_fn(manifest_path, out_dir=safe_out)
    full_cal32_rows = list(splits["cal32"])
    full_hold24_rows = list(splits["hold24"])
    _assert_cal32_only(full_cal32_rows, "run_precheck_v3.load_splits.cal32")
    _assert_hold24_only(full_hold24_rows, "run_precheck_v3.load_splits.hold24")

    cal_tids = {str(r.get("triplet_id", "")) for r in full_cal32_rows}
    hold_tids = {str(r.get("triplet_id", "")) for r in full_hold24_rows}
    if cal_tids & hold_tids:
        raise ValueError("Overlap detected between cal32 and hold24 splits.")

    # Apply deterministic smoke-test limits if requested
    active_cal_rows = full_cal32_rows[: int(limit_cal)] if int(limit_cal) > 0 else list(full_cal32_rows)
    if int(limit_hold) > 0:
        active_hold_rows = full_hold24_rows[: int(limit_hold)]
    elif int(limit_cal) > 0:
        active_hold_rows = []
    else:
        active_hold_rows = list(full_hold24_rows)

    models = build_models_fn(
        data_root=root_path,
        device=device,
        dry_run_mock=bool(dry_run_mock),
        raft_hw=tuple(int(x) for x in raft_hw),
    )
    lpips_fn = models.get("lpips_spatial_fn")
    g1_cal = metrics_mod.run_g1_calibration_controls(lpips_spatial_fn=lpips_fn, seed=int(seed))

    # Build strict cal32 resume fingerprint (never null candidate_window_specs)
    resolved_window_specs = models.get("candidate_window_specs")
    if resolved_window_specs is None:
        resolved_window_specs = [list(x) for x in DEFAULT_CANDIDATE_WINDOW_SPECS]
    else:
        resolved_window_specs = [list(x) if isinstance(x, (list, tuple)) else x for x in resolved_window_specs]

    cal32_fp, cal32_fp_payload = _build_resume_cal32_fingerprint(
        manifest_sha256=str(splits.get("manifest_sha256", "")),
        dry_run_mock=bool(dry_run_mock),
        device=str(device),
        raft_hw=models.get("raft_hw_logged", raft_hw),
        checkpoints=models.get("checkpoints") or {},
        gate_grid=gate_grid,
        candidate_window_specs=resolved_window_specs,
    )

    resume_dir = safe_out / "_resume_cache"
    resume_meta_path = resume_dir / "resume_meta.json"
    if resume:
        if resume_meta_path.is_file():
            existing_meta = json.loads(resume_meta_path.read_text(encoding="utf-8"))
            if str(existing_meta.get("cal32_fingerprint", "")) != cal32_fp:
                raise ValueError(
                    f"Resume cache fingerprint mismatch in '{resume_meta_path}': "
                    f"cached={existing_meta.get('cal32_fingerprint')} vs current={cal32_fp}. "
                    f"Use --no-resume or a new --out-dir."
                )
        else:
            _atomic_write_json(resume_meta_path, {"cal32_fingerprint": cal32_fp, "fingerprint_payload": cal32_fp_payload})
    else:
        if resume_dir.is_dir():
            for p in resume_dir.glob("*.json"):
                try:
                    p.unlink()
                except OSError:
                    pass
        _atomic_write_json(resume_meta_path, {"cal32_fingerprint": cal32_fp, "fingerprint_payload": cal32_fp_payload})

    per_clip_timing_sec: Dict[str, float] = {}
    resume_hits_cal = 0
    resume_hits_hold = 0

    # =========================================================================
    # PASS 1: STREAM active_cal_rows ONE SAMPLE AT A TIME (O(1) RAM + resume)
    # =========================================================================
    cal_arm1_asym: List[Dict[str, Any]] = []
    cal_arm1_sym: List[Dict[str, Any]] = []
    cal_arm2_a17: List[Dict[str, Any]] = []
    cal_arm2_a65: List[Dict[str, Any]] = []
    cal_arm2_gate_recs: List[List[Dict[str, Any]]] = [[] for _ in gate_grid]
    cal_arm2_gate_fracs: List[List[float]] = [[] for _ in gate_grid]
    cal_arm4_s05: List[Dict[str, Any]] = []
    cal_arm4_adap: List[Dict[str, Any]] = []
    cal_routed_s05 = 0
    cal_residual_audits: List[Dict[str, Any]] = []

    arm3_spec_names: Optional[List[str]] = None
    arm3_spec_meta: Dict[str, Dict[str, Any]] = {}
    cal_arm3_a17: Dict[str, List[Dict[str, Any]]] = {}
    cal_arm3_a65: Dict[str, List[Dict[str, Any]]] = {}
    cal_arm3_gate_recs: Dict[str, List[List[Dict[str, Any]]]] = {}
    cal_arm3_gate_fracs: Dict[str, List[List[float]]] = {}

    def _init_arm3_containers(names: Sequence[str], meta_map: Mapping[str, Mapping[str, Any]]) -> None:
        nonlocal arm3_spec_names
        if arm3_spec_names is None:
            arm3_spec_names = list(names)
            for sn in arm3_spec_names:
                sp = meta_map.get(sn) or {}
                arm3_spec_meta[sn] = {
                    "radius_feat": sp.get("radius_feat"),
                    "feat_stride": sp.get("feat_stride"),
                    "cell_px": sp.get("cell_px"),
                    "search_r_cells": sp.get("search_r_cells"),
                    "effective_radius_px": sp.get("effective_radius_px"),
                    "prior_splat_conf_role": sp.get("prior_splat_conf_role", "diagnostic_only"),
                }
                cal_arm3_a17[sn] = []
                cal_arm3_a65[sn] = []
                cal_arm3_gate_recs[sn] = [[] for _ in gate_grid]
                cal_arm3_gate_fracs[sn] = [[] for _ in gate_grid]

    for row in active_cal_rows:
        tid = str(row.get("triplet_id", ""))
        cache_file = resume_dir / f"cal32_{_safe_cache_stem(tid)}.json"
        cached = _load_clip_resume_cache(cache_file, cal32_fp, tid) if resume else None

        if cached is not None:
            resume_hits_cal += 1
            _init_arm3_containers(cached["arm3_spec_names"], cached["arm3_spec_meta"])
            cal_residual_audits.append(cached["residual_audit"])
            cal_arm1_asym.append(cached["arm1_asym"])
            cal_arm1_sym.append(cached["arm1_sym"])
            cal_arm2_a17.append(cached["arm2_a17"])
            cal_arm2_a65.append(cached["arm2_a65"])
            for cfg_idx in range(len(gate_grid)):
                cal_arm2_gate_recs[cfg_idx].append(cached["arm2_gate_recs"][cfg_idx])
                cal_arm2_gate_fracs[cfg_idx].append(float(cached["arm2_gate_fracs"][cfg_idx]))
            for sn in arm3_spec_names or []:
                cal_arm3_a17[sn].append(cached["arm3_a17"][sn])
                cal_arm3_a65[sn].append(cached["arm3_a65"][sn])
                for cfg_idx in range(len(gate_grid)):
                    cal_arm3_gate_recs[sn][cfg_idx].append(cached["arm3_gate_recs"][sn][cfg_idx])
                    cal_arm3_gate_fracs[sn][cfg_idx].append(float(cached["arm3_gate_fracs"][sn][cfg_idx]))
            cal_arm4_s05.append(cached["arm4_s05"])
            cal_arm4_adap.append(cached["arm4_adap"])
            if cached.get("routed_to_s05"):
                cal_routed_s05 += 1
            per_clip_timing_sec[tid] = float(cached.get("elapsed_sec", 0.0))
            continue

        t0 = time.perf_counter()
        sample = run_arms_fn(row, models, data_root=root_path, dry_run_mock=bool(dry_run_mock))
        try:
            _assert_cal32_only([sample], "run_precheck_v3.cal32_stream")
            base_pred = sample["base_s10"]
            gt = sample["gt"]
            b_map = metrics_mod.compute_spatial_lpips_map(base_pred, gt, lpips_fn)
            res_audit = dict(sample.get("residual_audit") or {})
            cal_residual_audits.append(res_audit)

            cur_spec_names = _extract_arm3_spec_names(sample)
            cur_spec_meta = {
                sn: {
                    "radius_feat": sample["arm3_windowed"][sn].get("radius_feat"),
                    "feat_stride": sample["arm3_windowed"][sn].get("feat_stride"),
                    "cell_px": sample["arm3_windowed"][sn].get("cell_px"),
                    "search_r_cells": sample["arm3_windowed"][sn].get("search_r_cells"),
                    "effective_radius_px": sample["arm3_windowed"][sn].get("effective_radius_px"),
                    "prior_splat_conf_role": sample["arm3_windowed"][sn].get("prior_splat_conf_role", "diagnostic_only"),
                }
                for sn in cur_spec_names
            }
            _init_arm3_containers(cur_spec_names, cur_spec_meta)

            arm1 = sample["arm1_oracle_teacher"]
            pred_a1_as = arm1["asym"]["pred"] if isinstance(arm1["asym"], Mapping) else arm1["asym"]
            m_a1_as = _compute_metrics_for_sample(sample, pred_a1_as, metrics_mod, lpips_fn, b_map, metrics_mod.compute_spatial_lpips_map(pred_a1_as, gt, lpips_fn))
            pred_a1_sy = arm1["sym"]["pred"] if isinstance(arm1["sym"], Mapping) else arm1["sym"]
            m_a1_sy = _compute_metrics_for_sample(sample, pred_a1_sy, metrics_mod, lpips_fn, b_map, metrics_mod.compute_spatial_lpips_map(pred_a1_sy, gt, lpips_fn))
            cal_arm1_asym.append(m_a1_as)
            cal_arm1_sym.append(m_a1_sy)

            arm2 = sample["arm2_global"]
            cand2 = arm2.get("pred_full_inject", arm2.get("pred"))
            c2_map = metrics_mod.compute_spatial_lpips_map(cand2, gt, lpips_fn)
            mask_cache2: Dict[bytes, np.ndarray] = {}
            sig2 = arm2.get("signals") or {}
            raw2_ok_a, raw2_reasons_a = _check_raw_candidate_finiteness(base_pred, cand2, b_map, c2_map)
            raw2_ok_b, raw2_reasons_b = _check_raw_candidate_finiteness(base_pred, cand2, b_map, c2_map, signals=sig2)

            if not raw2_ok_a:
                m2_17 = _make_corrupted_sample_record(sample, raw2_reasons_a)
                m2_65 = _make_corrupted_sample_record(sample, raw2_reasons_a)
            else:
                sel2_17 = apply_oracle_selection_proxy(base_pred, cand2, gt, lpips_fn, ORACLE_DECISION_BLOCK_SIZE, base_lpips_map=b_map, cand_lpips_map=c2_map)
                p2_17 = _resolve_masked_lpips_map(sel2_17["pred"], gt, sel2_17["select_mask"], b_map, c2_map, mask_cache2, metrics_mod, lpips_fn)
                m2_17 = _compute_metrics_for_sample(sample, sel2_17["pred"], metrics_mod, lpips_fn, b_map, p2_17)

                sel2_65 = apply_oracle_selection_proxy(base_pred, cand2, gt, lpips_fn, ORACLE_DIAGNOSTIC_BLOCK_SIZE, base_lpips_map=b_map, cand_lpips_map=c2_map)
                p2_65 = _resolve_masked_lpips_map(sel2_65["pred"], gt, sel2_65["select_mask"], b_map, c2_map, mask_cache2, metrics_mod, lpips_fn)
                m2_65 = _compute_metrics_for_sample(sample, sel2_65["pred"], metrics_mod, lpips_fn, b_map, p2_65)
            cal_arm2_a17.append(m2_17)
            cal_arm2_a65.append(m2_65)

            sample_a2_gate_recs: List[Dict[str, Any]] = []
            sample_a2_gate_fracs: List[float] = []
            for cfg_idx, cfg in enumerate(gate_grid):
                if not raw2_ok_b:
                    m2_g = _make_corrupted_sample_record(sample, raw2_reasons_b)
                    frac2_g = 0.0
                else:
                    g2 = apply_free_gt_gate(base_pred, cand2, sig2, cfg)
                    p2_g = _resolve_masked_lpips_map(g2["pred"], gt, g2["gate_mask"], b_map, c2_map, mask_cache2, metrics_mod, lpips_fn)
                    m2_g = _compute_fast_cal_metrics(sample, g2["pred"], metrics_mod, lpips_fn, b_map, p2_g)
                    frac2_g = float(g2["active_px_frac"])
                sample_a2_gate_recs.append(m2_g)
                sample_a2_gate_fracs.append(frac2_g)
                cal_arm2_gate_recs[cfg_idx].append(m2_g)
                cal_arm2_gate_fracs[cfg_idx].append(frac2_g)

            arm3_all = sample["arm3_windowed"]
            sample_a3_17: Dict[str, Dict[str, Any]] = {}
            sample_a3_65: Dict[str, Dict[str, Any]] = {}
            sample_a3_gate_recs: Dict[str, List[Dict[str, Any]]] = {}
            sample_a3_gate_fracs: Dict[str, List[float]] = {}

            for sn in arm3_spec_names or []:
                arm3_s = arm3_all[sn]
                cand3 = arm3_s.get("pred_full_inject", arm3_s.get("pred"))
                c3_map = metrics_mod.compute_spatial_lpips_map(cand3, gt, lpips_fn)
                mask_cache3: Dict[bytes, np.ndarray] = {}
                sig3 = arm3_s.get("signals") or {}
                raw3_ok_a, raw3_reasons_a = _check_raw_candidate_finiteness(base_pred, cand3, b_map, c3_map)
                raw3_ok_b, raw3_reasons_b = _check_raw_candidate_finiteness(base_pred, cand3, b_map, c3_map, signals=sig3)

                if not raw3_ok_a:
                    m3_17 = _make_corrupted_sample_record(sample, raw3_reasons_a)
                    m3_65 = _make_corrupted_sample_record(sample, raw3_reasons_a)
                else:
                    sel3_17 = apply_oracle_selection_proxy(base_pred, cand3, gt, lpips_fn, ORACLE_DECISION_BLOCK_SIZE, base_lpips_map=b_map, cand_lpips_map=c3_map)
                    p3_17 = _resolve_masked_lpips_map(sel3_17["pred"], gt, sel3_17["select_mask"], b_map, c3_map, mask_cache3, metrics_mod, lpips_fn)
                    m3_17 = _compute_metrics_for_sample(sample, sel3_17["pred"], metrics_mod, lpips_fn, b_map, p3_17)

                    sel3_65 = apply_oracle_selection_proxy(base_pred, cand3, gt, lpips_fn, ORACLE_DIAGNOSTIC_BLOCK_SIZE, base_lpips_map=b_map, cand_lpips_map=c3_map)
                    p3_65 = _resolve_masked_lpips_map(sel3_65["pred"], gt, sel3_65["select_mask"], b_map, c3_map, mask_cache3, metrics_mod, lpips_fn)
                    m3_65 = _compute_metrics_for_sample(sample, sel3_65["pred"], metrics_mod, lpips_fn, b_map, p3_65)
                sample_a3_17[sn] = m3_17
                cal_arm3_a17[sn].append(m3_17)
                sample_a3_65[sn] = m3_65
                cal_arm3_a65[sn].append(m3_65)

                s_recs: List[Dict[str, Any]] = []
                s_fracs: List[float] = []
                for cfg_idx, cfg in enumerate(gate_grid):
                    if not raw3_ok_b:
                        m3_g = _make_corrupted_sample_record(sample, raw3_reasons_b)
                        frac3_g = 0.0
                    else:
                        g3 = apply_free_gt_gate(base_pred, cand3, sig3, cfg)
                        p3_g = _resolve_masked_lpips_map(g3["pred"], gt, g3["gate_mask"], b_map, c3_map, mask_cache3, metrics_mod, lpips_fn)
                        m3_g = _compute_fast_cal_metrics(sample, g3["pred"], metrics_mod, lpips_fn, b_map, p3_g)
                        frac3_g = float(g3["active_px_frac"])
                    s_recs.append(m3_g)
                    s_fracs.append(frac3_g)
                    cal_arm3_gate_recs[sn][cfg_idx].append(m3_g)
                    cal_arm3_gate_fracs[sn][cfg_idx].append(frac3_g)
                sample_a3_gate_recs[sn] = s_recs
                sample_a3_gate_fracs[sn] = s_fracs

            arm4 = sample["arm4_multiscale_nohead"]
            pred_s05 = arm4["pre_s05"]["pred"] if isinstance(arm4["pre_s05"], Mapping) else arm4["pre_s05"]
            m4_05 = _compute_metrics_for_sample(sample, pred_s05, metrics_mod, lpips_fn, b_map, metrics_mod.compute_spatial_lpips_map(pred_s05, gt, lpips_fn))
            cal_arm4_s05.append(m4_05)

            adap = arm4["pre_adaptive_nohead"]
            pred_ad = adap["pred"] if isinstance(adap, Mapping) else adap
            routed_flag = bool((isinstance(adap, Mapping) and adap.get("routed_to_s05", False)) or arm4.get("routed_to_s05", False))
            if routed_flag:
                cal_routed_s05 += 1
            m4_ad = _compute_metrics_for_sample(sample, pred_ad, metrics_mod, lpips_fn, b_map, metrics_mod.compute_spatial_lpips_map(pred_ad, gt, lpips_fn))
            cal_arm4_adap.append(m4_ad)

            elapsed = time.perf_counter() - t0
            per_clip_timing_sec[tid] = float(elapsed)

            _save_clip_resume_cache(
                cache_file,
                cal32_fp,
                tid,
                {
                    "arm3_spec_names": arm3_spec_names,
                    "arm3_spec_meta": arm3_spec_meta,
                    "residual_audit": res_audit,
                    "arm1_asym": m_a1_as,
                    "arm1_sym": m_a1_sy,
                    "arm2_a17": m2_17,
                    "arm2_a65": m2_65,
                    "arm2_gate_recs": sample_a2_gate_recs,
                    "arm2_gate_fracs": sample_a2_gate_fracs,
                    "arm3_a17": sample_a3_17,
                    "arm3_a65": sample_a3_65,
                    "arm3_gate_recs": sample_a3_gate_recs,
                    "arm3_gate_fracs": sample_a3_gate_fracs,
                    "arm4_s05": m4_05,
                    "arm4_adap": m4_ad,
                    "routed_to_s05": routed_flag,
                    "elapsed_sec": elapsed,
                },
            )
        finally:
            del sample
            gc.collect()
            _maybe_release_cuda_cache(device)

    if not arm3_spec_names:
        raise ValueError("cal32 streaming produced no Arm 3 specs.")

    cal_boot = min(int(bootstrap_b), 200)
    arm2_cal = _select_best_gate_from_records(
        gate_grid,
        cal_arm2_gate_recs,
        cal_arm2_gate_fracs,
        metrics_mod,
        n_bootstrap=cal_boot,
        seed=int(seed),
        allow_corrupted_fallback=True,
    )
    arm3_spec_calibrations: Dict[str, Dict[str, Any]] = {}
    for sn in arm3_spec_names:
        g_cal = _select_best_gate_from_records(
            gate_grid,
            cal_arm3_gate_recs[sn],
            cal_arm3_gate_fracs[sn],
            metrics_mod,
            n_bootstrap=cal_boot,
            seed=int(seed),
            allow_corrupted_fallback=True,
        )
        o_agg = aggregate_variant_metrics(cal_arm3_a17[sn], metrics_mod, n_bootstrap=cal_boot, seed=int(seed))
        arm3_spec_calibrations[sn] = {
            "spec_name": sn,
            "radius_feat": arm3_spec_meta[sn].get("radius_feat"),
            "feat_stride": arm3_spec_meta[sn].get("feat_stride"),
            "cell_px": arm3_spec_meta[sn].get("cell_px"),
            "search_r_cells": arm3_spec_meta[sn].get("search_r_cells"),
            "effective_radius_px": arm3_spec_meta[sn].get("effective_radius_px"),
            "prior_splat_conf_role": arm3_spec_meta[sn].get("prior_splat_conf_role", "diagnostic_only"),
            "gate_calibration": g_cal,
            "cal32_oracle_17px": o_agg,
        }

    arm3_frozen_spec, arm3_diag_specs = _select_best_arm3_spec(arm3_spec_names, arm3_spec_calibrations)
    arm2_frozen_cfg = arm2_cal["frozen_config"]
    arm2_frozen_idx = int(arm2_cal["frozen_cfg_idx"])
    arm3_frozen_cfg = dict(arm3_spec_calibrations[arm3_frozen_spec]["gate_calibration"]["frozen_config"])
    arm3_frozen_idx = int(arm3_spec_calibrations[arm3_frozen_spec]["gate_calibration"]["frozen_cfg_idx"])

    hold24_fp = _canonical_json_sha256(
        {
            "cal32_fingerprint": cal32_fp,
            "arm2_frozen_cfg": arm2_frozen_cfg,
            "arm3_frozen_spec": arm3_frozen_spec,
            "arm3_frozen_cfg": arm3_frozen_cfg,
            "arm3_diag_specs": arm3_diag_specs,
            "arm3_diag_cfgs": {
                sn: arm3_spec_calibrations[sn]["gate_calibration"]["frozen_config"] for sn in arm3_diag_specs
            },
        }
    )

    # =========================================================================
    # PASS 2: STREAM active_hold_rows ONE SAMPLE AT A TIME (O(1) RAM + resume)
    # =========================================================================
    hold_buckets: Dict[str, List[Dict[str, Any]]] = {
        "arm1_asym": [],
        "arm1_sym": [],
        "arm2_a_17px": [],
        "arm2_a_65px_diag": [],
        "arm2_b_frozen": [],
        "arm3_a_17px_frozen": [],
        "arm3_a_65px_diag": [],
        "arm3_b_frozen": [],
        "arm4_pre_s05": [],
        "arm4_pre_adaptive_nohead": [],
    }
    hold_diag_arm3: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        sn: {"a_17px": [], "b_cal_gate": []} for sn in arm3_diag_specs
    }
    hold_routed_s05 = 0
    hold_residual_audits: List[Dict[str, Any]] = []
    per_clip_csv_rows: List[Dict[str, Any]] = []

    for m in cal_arm1_asym:
        per_clip_csv_rows.append(_to_csv_row("arm1_asym", "diagnostic_oracle_teacher", m))
    for m in cal_arm1_sym:
        per_clip_csv_rows.append(_to_csv_row("arm1_sym", "diagnostic_oracle_teacher", m))
    for m in cal_arm2_a17:
        per_clip_csv_rows.append(_to_csv_row("arm2_a_17px", "cal32_diagnostic", m))
    for m in cal_arm2_a65:
        per_clip_csv_rows.append(_to_csv_row("arm2_a_65px_diag", "cal32_diagnostic_65px", m))
    for m in cal_arm2_gate_recs[arm2_frozen_idx]:
        per_clip_csv_rows.append(_to_csv_row("arm2_b_frozen", "cal32_calibration", m))
    for m in cal_arm3_a17[arm3_frozen_spec]:
        per_clip_csv_rows.append(_to_csv_row(f"arm3_a_17px_{arm3_frozen_spec}", "cal32_diagnostic", m))
    for m in cal_arm3_a65[arm3_frozen_spec]:
        per_clip_csv_rows.append(_to_csv_row(f"arm3_a_65px_{arm3_frozen_spec}", "cal32_diagnostic_65px", m))
    for m in cal_arm3_gate_recs[arm3_frozen_spec][arm3_frozen_idx]:
        per_clip_csv_rows.append(_to_csv_row(f"arm3_b_frozen_{arm3_frozen_spec}", "cal32_calibration", m))
    for sn in arm3_diag_specs:
        d_idx = int(arm3_spec_calibrations[sn]["gate_calibration"]["frozen_cfg_idx"])
        for m in cal_arm3_a17[sn]:
            per_clip_csv_rows.append(_to_csv_row(f"arm3_diag_a17_{sn}", "diagnostic_radius_only", m))
        for m in cal_arm3_gate_recs[sn][d_idx]:
            per_clip_csv_rows.append(_to_csv_row(f"arm3_diag_b_{sn}", "diagnostic_radius_only", m))
    for m in cal_arm4_s05:
        per_clip_csv_rows.append(_to_csv_row("arm4_pre_s05", "diagnostic_fallback_ref", m))
    for m in cal_arm4_adap:
        per_clip_csv_rows.append(_to_csv_row("arm4_pre_adaptive_nohead", "diagnostic_fallback_ref", m))

    for row in active_hold_rows:
        tid = str(row.get("triplet_id", ""))
        cache_file = resume_dir / f"hold24_{_safe_cache_stem(tid)}.json"
        cached = _load_clip_resume_cache(cache_file, hold24_fp, tid) if resume else None

        if cached is not None:
            resume_hits_hold += 1
            hold_residual_audits.append(cached["residual_audit"])
            for k in hold_buckets:
                hold_buckets[k].append(cached["buckets"][k])
            for sn in arm3_diag_specs:
                hold_diag_arm3[sn]["a_17px"].append(cached["diag_arm3"][sn]["a_17px"])
                hold_diag_arm3[sn]["b_cal_gate"].append(cached["diag_arm3"][sn]["b_cal_gate"])
            for csv_r in cached["csv_rows"]:
                per_clip_csv_rows.append(csv_r)
            if cached.get("routed_to_s05"):
                hold_routed_s05 += 1
            per_clip_timing_sec[tid] = float(cached.get("elapsed_sec", 0.0))
            continue

        t0 = time.perf_counter()
        sample = run_arms_fn(row, models, data_root=root_path, dry_run_mock=bool(dry_run_mock))
        try:
            _assert_hold24_only([sample], "run_precheck_v3.hold24_stream")
            base_pred = sample["base_s10"]
            gt = sample["gt"]
            b_map = metrics_mod.compute_spatial_lpips_map(base_pred, gt, lpips_fn)
            res_audit = dict(sample.get("residual_audit") or {})
            hold_residual_audits.append(res_audit)

            s_buckets: Dict[str, Dict[str, Any]] = {}
            s_diag: Dict[str, Dict[str, Dict[str, Any]]] = {}
            s_csv: List[Dict[str, Any]] = []

            arm1 = sample["arm1_oracle_teacher"]
            for sub_key, b_key in (("asym", "arm1_asym"), ("sym", "arm1_sym")):
                pred = arm1[sub_key]["pred"] if isinstance(arm1[sub_key], Mapping) else arm1[sub_key]
                p_map = metrics_mod.compute_spatial_lpips_map(pred, gt, lpips_fn)
                m = _compute_metrics_for_sample(sample, pred, metrics_mod, lpips_fn, b_map, p_map)
                s_buckets[b_key] = m
                hold_buckets[b_key].append(m)
                s_csv.append(_to_csv_row(b_key, "diagnostic_oracle_teacher", m))

            arm2 = sample["arm2_global"]
            cand2 = arm2.get("pred_full_inject", arm2.get("pred"))
            c2_map = metrics_mod.compute_spatial_lpips_map(cand2, gt, lpips_fn)
            mask_cache2: Dict[bytes, np.ndarray] = {}
            sig2 = arm2.get("signals") or {}
            raw2_ok_a, raw2_reasons_a = _check_raw_candidate_finiteness(base_pred, cand2, b_map, c2_map)
            raw2_ok_b, raw2_reasons_b = _check_raw_candidate_finiteness(base_pred, cand2, b_map, c2_map, signals=sig2)

            if not raw2_ok_a:
                m2a17 = _make_corrupted_sample_record(sample, raw2_reasons_a)
                m2a65 = _make_corrupted_sample_record(sample, raw2_reasons_a)
            else:
                sel2_17 = apply_oracle_selection_proxy(base_pred, cand2, gt, lpips_fn, ORACLE_DECISION_BLOCK_SIZE, base_lpips_map=b_map, cand_lpips_map=c2_map)
                p2_17 = _resolve_masked_lpips_map(sel2_17["pred"], gt, sel2_17["select_mask"], b_map, c2_map, mask_cache2, metrics_mod, lpips_fn)
                m2a17 = _compute_metrics_for_sample(sample, sel2_17["pred"], metrics_mod, lpips_fn, b_map, p2_17)

                sel2_65 = apply_oracle_selection_proxy(base_pred, cand2, gt, lpips_fn, ORACLE_DIAGNOSTIC_BLOCK_SIZE, base_lpips_map=b_map, cand_lpips_map=c2_map)
                p2_65 = _resolve_masked_lpips_map(sel2_65["pred"], gt, sel2_65["select_mask"], b_map, c2_map, mask_cache2, metrics_mod, lpips_fn)
                m2a65 = _compute_metrics_for_sample(sample, sel2_65["pred"], metrics_mod, lpips_fn, b_map, p2_65)
            s_buckets["arm2_a_17px"] = m2a17
            hold_buckets["arm2_a_17px"].append(m2a17)
            s_csv.append(_to_csv_row("arm2_a_17px", "decision_2a", m2a17))
            s_buckets["arm2_a_65px_diag"] = m2a65
            hold_buckets["arm2_a_65px_diag"].append(m2a65)
            s_csv.append(_to_csv_row("arm2_a_65px_diag", "diagnostic_65px", m2a65))

            if not raw2_ok_b:
                m2b = _make_corrupted_sample_record(sample, raw2_reasons_b)
            else:
                g2 = apply_free_gt_gate(base_pred, cand2, sig2, arm2_frozen_cfg)
                p2_b = _resolve_masked_lpips_map(g2["pred"], gt, g2["gate_mask"], b_map, c2_map, mask_cache2, metrics_mod, lpips_fn)
                m2b = _compute_metrics_for_sample(sample, g2["pred"], metrics_mod, lpips_fn, b_map, p2_b)
            s_buckets["arm2_b_frozen"] = m2b
            hold_buckets["arm2_b_frozen"].append(m2b)
            s_csv.append(_to_csv_row("arm2_b_frozen", "decision_2b", m2b))

            arm3_all = sample["arm3_windowed"]
            arm3_f = arm3_all[arm3_frozen_spec]
            cand3 = arm3_f.get("pred_full_inject", arm3_f.get("pred"))
            c3_map = metrics_mod.compute_spatial_lpips_map(cand3, gt, lpips_fn)
            mask_cache3: Dict[bytes, np.ndarray] = {}
            sig3 = arm3_f.get("signals") or {}
            raw3_ok_a, raw3_reasons_a = _check_raw_candidate_finiteness(base_pred, cand3, b_map, c3_map)
            raw3_ok_b, raw3_reasons_b = _check_raw_candidate_finiteness(base_pred, cand3, b_map, c3_map, signals=sig3)

            if not raw3_ok_a:
                m3a17 = _make_corrupted_sample_record(sample, raw3_reasons_a)
                m3a65 = _make_corrupted_sample_record(sample, raw3_reasons_a)
            else:
                sel3_17 = apply_oracle_selection_proxy(base_pred, cand3, gt, lpips_fn, ORACLE_DECISION_BLOCK_SIZE, base_lpips_map=b_map, cand_lpips_map=c3_map)
                p3_17 = _resolve_masked_lpips_map(sel3_17["pred"], gt, sel3_17["select_mask"], b_map, c3_map, mask_cache3, metrics_mod, lpips_fn)
                m3a17 = _compute_metrics_for_sample(sample, sel3_17["pred"], metrics_mod, lpips_fn, b_map, p3_17)

                sel3_65 = apply_oracle_selection_proxy(base_pred, cand3, gt, lpips_fn, ORACLE_DIAGNOSTIC_BLOCK_SIZE, base_lpips_map=b_map, cand_lpips_map=c3_map)
                p3_65 = _resolve_masked_lpips_map(sel3_65["pred"], gt, sel3_65["select_mask"], b_map, c3_map, mask_cache3, metrics_mod, lpips_fn)
                m3a65 = _compute_metrics_for_sample(sample, sel3_65["pred"], metrics_mod, lpips_fn, b_map, p3_65)
            s_buckets["arm3_a_17px_frozen"] = m3a17
            hold_buckets["arm3_a_17px_frozen"].append(m3a17)
            s_csv.append(_to_csv_row(f"arm3_a_17px_{arm3_frozen_spec}", "decision_3a", m3a17))
            s_buckets["arm3_a_65px_diag"] = m3a65
            hold_buckets["arm3_a_65px_diag"].append(m3a65)
            s_csv.append(_to_csv_row(f"arm3_a_65px_{arm3_frozen_spec}", "diagnostic_65px", m3a65))

            if not raw3_ok_b:
                m3b = _make_corrupted_sample_record(sample, raw3_reasons_b)
            else:
                g3 = apply_free_gt_gate(base_pred, cand3, sig3, arm3_frozen_cfg)
                p3_b = _resolve_masked_lpips_map(g3["pred"], gt, g3["gate_mask"], b_map, c3_map, mask_cache3, metrics_mod, lpips_fn)
                m3b = _compute_metrics_for_sample(sample, g3["pred"], metrics_mod, lpips_fn, b_map, p3_b)
            s_buckets["arm3_b_frozen"] = m3b
            hold_buckets["arm3_b_frozen"].append(m3b)
            s_csv.append(_to_csv_row(f"arm3_b_frozen_{arm3_frozen_spec}", "decision_3b", m3b))

            for sn in arm3_diag_specs:
                arm3_d = arm3_all[sn]
                cand_d = arm3_d.get("pred_full_inject", arm3_d.get("pred"))
                cd_map = metrics_mod.compute_spatial_lpips_map(cand_d, gt, lpips_fn)
                mask_cached: Dict[bytes, np.ndarray] = {}
                sig_d = arm3_d.get("signals") or {}
                rawd_ok_a, rawd_reasons_a = _check_raw_candidate_finiteness(base_pred, cand_d, b_map, cd_map)
                rawd_ok_b, rawd_reasons_b = _check_raw_candidate_finiteness(base_pred, cand_d, b_map, cd_map, signals=sig_d)

                if not rawd_ok_a:
                    md_a = _make_corrupted_sample_record(sample, rawd_reasons_a)
                else:
                    sel_d = apply_oracle_selection_proxy(base_pred, cand_d, gt, lpips_fn, ORACLE_DECISION_BLOCK_SIZE, base_lpips_map=b_map, cand_lpips_map=cd_map)
                    pd_a = _resolve_masked_lpips_map(sel_d["pred"], gt, sel_d["select_mask"], b_map, cd_map, mask_cached, metrics_mod, lpips_fn)
                    md_a = _compute_metrics_for_sample(sample, sel_d["pred"], metrics_mod, lpips_fn, b_map, pd_a)
                hold_diag_arm3[sn]["a_17px"].append(md_a)
                s_csv.append(_to_csv_row(f"arm3_diag_a17_{sn}", "diagnostic_radius_only", md_a))

                if not rawd_ok_b:
                    md_b = _make_corrupted_sample_record(sample, rawd_reasons_b)
                else:
                    d_cfg = arm3_spec_calibrations[sn]["gate_calibration"]["frozen_config"]
                    gd = apply_free_gt_gate(base_pred, cand_d, sig_d, d_cfg)
                    pd_b = _resolve_masked_lpips_map(gd["pred"], gt, gd["gate_mask"], b_map, cd_map, mask_cached, metrics_mod, lpips_fn)
                    md_b = _compute_metrics_for_sample(sample, gd["pred"], metrics_mod, lpips_fn, b_map, pd_b)
                hold_diag_arm3[sn]["b_cal_gate"].append(md_b)
                s_csv.append(_to_csv_row(f"arm3_diag_b_{sn}", "diagnostic_radius_only", md_b))
                s_diag[sn] = {"a_17px": md_a, "b_cal_gate": md_b}

            arm4 = sample["arm4_multiscale_nohead"]
            pred_s05 = arm4["pre_s05"]["pred"] if isinstance(arm4["pre_s05"], Mapping) else arm4["pre_s05"]
            m4_05 = _compute_metrics_for_sample(sample, pred_s05, metrics_mod, lpips_fn, b_map, metrics_mod.compute_spatial_lpips_map(pred_s05, gt, lpips_fn))
            s_buckets["arm4_pre_s05"] = m4_05
            hold_buckets["arm4_pre_s05"].append(m4_05)
            s_csv.append(_to_csv_row("arm4_pre_s05", "diagnostic_fallback_ref", m4_05))

            adap = arm4["pre_adaptive_nohead"]
            pred_ad = adap["pred"] if isinstance(adap, Mapping) else adap
            routed_flag = bool((isinstance(adap, Mapping) and adap.get("routed_to_s05", False)) or arm4.get("routed_to_s05", False))
            if routed_flag:
                hold_routed_s05 += 1
            m4_ad = _compute_metrics_for_sample(sample, pred_ad, metrics_mod, lpips_fn, b_map, metrics_mod.compute_spatial_lpips_map(pred_ad, gt, lpips_fn))
            s_buckets["arm4_pre_adaptive_nohead"] = m4_ad
            hold_buckets["arm4_pre_adaptive_nohead"].append(m4_ad)
            s_csv.append(_to_csv_row("arm4_pre_adaptive_nohead", "diagnostic_fallback_ref", m4_ad))

            per_clip_csv_rows.extend(s_csv)
            elapsed = time.perf_counter() - t0
            per_clip_timing_sec[tid] = float(elapsed)

            _save_clip_resume_cache(
                cache_file,
                hold24_fp,
                tid,
                {
                    "residual_audit": res_audit,
                    "buckets": s_buckets,
                    "diag_arm3": s_diag,
                    "csv_rows": s_csv,
                    "routed_to_s05": routed_flag,
                    "elapsed_sec": elapsed,
                },
            )
        finally:
            del sample
            gc.collect()
            _maybe_release_cuda_cache(device)

    hold24_summaries: Dict[str, Any] = {}
    if active_hold_rows:
        hold24_summaries = {
            k: aggregate_variant_metrics(recs, metrics_mod, n_bootstrap=int(bootstrap_b), seed=int(seed))
            for k, recs in hold_buckets.items()
        }
        hold24_summaries["arm3_diagnostic_other_radii"] = {
            sn: {
                "role": "diagnostic_only",
                "a_17px": aggregate_variant_metrics(sub["a_17px"], metrics_mod, n_bootstrap=int(bootstrap_b), seed=int(seed)),
                "b_cal_gate": aggregate_variant_metrics(sub["b_cal_gate"], metrics_mod, n_bootstrap=int(bootstrap_b), seed=int(seed)),
            }
            for sn, sub in hold_diag_arm3.items()
        }
        hold24_summaries["arm4_routed_to_s05_count"] = int(hold_routed_s05)
        hold24_summaries["arm4_routed_to_s05_frac"] = float(hold_routed_s05 / max(len(active_hold_rows), 1))

    cal_matching_buckets: Dict[str, List[Dict[str, Any]]] = {
        "arm1_asym": cal_arm1_asym,
        "arm1_sym": cal_arm1_sym,
        "arm2_a_17px": cal_arm2_a17,
        "arm2_a_65px_diag": cal_arm2_a65,
        "arm2_b_frozen": cal_arm2_gate_recs[arm2_frozen_idx],
        "arm3_a_17px_frozen": cal_arm3_a17[arm3_frozen_spec],
        "arm3_a_65px_diag": cal_arm3_a65[arm3_frozen_spec],
        "arm3_b_frozen": cal_arm3_gate_recs[arm3_frozen_spec][arm3_frozen_idx],
        "arm4_pre_s05": cal_arm4_s05,
        "arm4_pre_adaptive_nohead": cal_arm4_adap,
    }
    all56_summaries: Dict[str, Any] = {
        k: aggregate_variant_metrics(cal_matching_buckets[k] + hold_buckets[k], metrics_mod, n_bootstrap=int(bootstrap_b), seed=int(seed))
        for k in hold_buckets
    }
    all56_summaries["arm3_diagnostic_other_radii"] = {}
    for sn in arm3_diag_specs:
        d_idx = int(arm3_spec_calibrations[sn]["gate_calibration"]["frozen_cfg_idx"])
        all56_summaries["arm3_diagnostic_other_radii"][sn] = {
            "role": "diagnostic_only",
            "a_17px": aggregate_variant_metrics(
                cal_arm3_a17[sn] + hold_diag_arm3[sn]["a_17px"], metrics_mod, n_bootstrap=int(bootstrap_b), seed=int(seed)
            ),
            "b_cal_gate": aggregate_variant_metrics(
                cal_arm3_gate_recs[sn][d_idx] + hold_diag_arm3[sn]["b_cal_gate"], metrics_mod, n_bootstrap=int(bootstrap_b), seed=int(seed)
            ),
        }
    tot_n = len(active_cal_rows) + len(active_hold_rows)
    all56_summaries["arm4_routed_to_s05_count"] = int(cal_routed_s05 + hold_routed_s05)
    all56_summaries["arm4_routed_to_s05_frac"] = float((cal_routed_s05 + hold_routed_s05) / max(tot_n, 1))

    cal32_corruption_reasons: List[str] = []
    if not bool(arm2_cal.get("cal32_valid", True)):
        cal32_corruption_reasons.append("cal32_arm2_gate_calibration_corrupted")
    if not bool(arm3_spec_calibrations[arm3_frozen_spec]["gate_calibration"].get("cal32_valid", True)):
        cal32_corruption_reasons.append(f"cal32_arm3_{arm3_frozen_spec}_gate_calibration_corrupted")
    if any(r.get("nonfinite_corrupted") is True for r in cal_arm2_a17):
        cal32_corruption_reasons.append("cal32_arm2_a17_nonfinite_corrupted")
    if any(r.get("nonfinite_corrupted") is True for r in cal_arm3_a17[arm3_frozen_spec]):
        cal32_corruption_reasons.append(f"cal32_arm3_{arm3_frozen_spec}_a17_nonfinite_corrupted")

    if is_smoke_test:
        decision = {
            "decision": "SMOKE_TEST_NO_DECISION",
            "winner_arm": None,
            "winner_spec": None,
            "flags": {},
            "undefined_reasons": [],
            "thresholds": {
                "recovery_pass_thresh": RECOVERY_PASS_THRESH,
                "clean_lpips_pass_max": CLEAN_LPIPS_PASS_MAX,
                "clean_lpips_directional_max": CLEAN_LPIPS_DIRECTIONAL_MAX,
                "oracle_decision_block_size": ORACLE_DECISION_BLOCK_SIZE,
            },
            "next_action": "REVIEW_SMOKE_TELEMETRY_AND_RUN_FULL_56_CLIPS",
            "rationale": f"Smoke test active (limit_cal={limit_cal}, limit_hold={limit_hold}); decision suppressed.",
        }
    elif not bool(g1_cal.get("all_invariants_passed", False)):
        decision = {
            "decision": "HOLD_UNDEFINED",
            "winner_arm": None,
            "winner_spec": None,
            "flags": {},
            "undefined_reasons": ["g1_calibration_controls_failed"],
            "thresholds": {
                "recovery_pass_thresh": RECOVERY_PASS_THRESH,
                "clean_lpips_pass_max": CLEAN_LPIPS_PASS_MAX,
                "clean_lpips_directional_max": CLEAN_LPIPS_DIRECTIONAL_MAX,
                "oracle_decision_block_size": ORACLE_DECISION_BLOCK_SIZE,
            },
            "next_action": "HOLD_AND_FIX_G1_CALIBRATION_CONTROLS",
            "rationale": "Fail-closed: G1 calibration controls did not pass all invariants.",
        }
    elif cal32_corruption_reasons:
        decision = {
            "decision": "HOLD_UNDEFINED",
            "winner_arm": None,
            "winner_spec": None,
            "flags": {},
            "undefined_reasons": cal32_corruption_reasons,
            "thresholds": {
                "recovery_pass_thresh": RECOVERY_PASS_THRESH,
                "clean_lpips_pass_max": CLEAN_LPIPS_PASS_MAX,
                "clean_lpips_directional_max": CLEAN_LPIPS_DIRECTIONAL_MAX,
                "oracle_decision_block_size": ORACLE_DECISION_BLOCK_SIZE,
            },
            "next_action": "HOLD_AND_AUDIT_UNDEFINED_METRICS",
            "rationale": "Fail-closed: non-finite raw candidate/signal detected during cal32 calibration.",
        }
    else:
        decision = evaluate_locked_decision_table(
            hold24_summaries["arm2_a_17px"],
            hold24_summaries["arm2_b_frozen"],
            hold24_summaries["arm3_a_17px_frozen"],
            hold24_summaries["arm3_b_frozen"],
            arm3_frozen_spec=arm3_frozen_spec,
        )

    case_c_split = build_case_c_g1_split_from_cal32(full_cal32_rows, seed=int(seed))
    total_elapsed_sec = float(time.perf_counter() - t_run_start)
    timing_vals = list(per_clip_timing_sec.values())

    summary: Dict[str, Any] = {
        "plan_digest": PLAN_DIGEST_LOCKED,
        "dry_run_mock": bool(dry_run_mock),
        "smoke_test": bool(is_smoke_test),
        "limit_cal": int(limit_cal),
        "limit_hold": int(limit_hold),
        "resume_enabled": bool(resume),
        "resume_hits": {"cal32": int(resume_hits_cal), "hold24": int(resume_hits_hold)},
        "resume_fingerprints": {"cal32": cal32_fp, "hold24": hold24_fp},
        "device": str(device),
        "seed": int(seed),
        "bootstrap_b": int(bootstrap_b),
        "streaming_o1_ram": True,
        "raft_hw_logged": list(models.get("raft_hw_logged", raft_hw)),
        "manifest_sha256": splits.get("manifest_sha256"),
        "excluded_g2_count": int(splits.get("excluded_g2_count", 0)),
        "excluded_g2_series": list(splits.get("excluded_g2_series", [])),
        "n_cal32": len(active_cal_rows),
        "n_hold24": len(active_hold_rows),
        "telemetry": {
            "per_clip_timing_sec": per_clip_timing_sec,
            "mean_clip_timing_sec": float(np.mean(timing_vals)) if timing_vals else 0.0,
            "total_elapsed_sec": total_elapsed_sec,
            "peak_cuda_vram_mib": _query_peak_cuda_vram_mib(device),
        },
        "g1_calibration": g1_cal,
        "arm2_calibration": {
            "frozen_config": arm2_frozen_cfg,
            "selection_tier": arm2_cal["selection_tier"],
            "cal32_summary": arm2_cal["cal32_summary"],
        },
        "arm3_calibration": {
            "frozen_spec_name": arm3_frozen_spec,
            "diagnostic_only_specs": arm3_diag_specs,
            "frozen_gate_config": arm3_frozen_cfg,
            "spec_calibrations": {
                sn: {
                    "radius_feat": sc.get("radius_feat"),
                    "feat_stride": sc.get("feat_stride"),
                    "cell_px": sc.get("cell_px"),
                    "search_r_cells": sc.get("search_r_cells"),
                    "effective_radius_px": sc.get("effective_radius_px"),
                    "prior_splat_conf_role": sc.get("prior_splat_conf_role", "diagnostic_only"),
                    "selection_tier": sc["gate_calibration"]["selection_tier"],
                    "frozen_config": sc["gate_calibration"]["frozen_config"],
                    "cal32_oracle_17px": sc["cal32_oracle_17px"],
                }
                for sn, sc in arm3_spec_calibrations.items()
            },
        },
        "residual_audit_cal32": _aggregate_residual_audit_records(cal_residual_audits),
        "residual_audit_hold24": _aggregate_residual_audit_records(hold_residual_audits),
        "hold24": hold24_summaries,
        "all_dev56_diagnostic_only": all56_summaries,
        "decision": decision,
        "case_c_g1_split_meta": {
            "n_train24": case_c_split["n_train24"],
            "n_unseen8": case_c_split["n_unseen8"],
            "split_sha256": case_c_split["split_sha256"],
            "source_split": case_c_split["source_split"],
        },
    }

    safe_out.mkdir(parents=True, exist_ok=True)
    summary_path = safe_out / "precheck_v3_summary.json"
    csv_path = safe_out / "precheck_v3_per_clip.csv"
    report_path = safe_out / "precheck_v3_report.md"
    case_c_path = safe_out / "case_c_g1_locked_split.json"

    _atomic_write_json(summary_path, summary)
    _atomic_write_csv(csv_path, per_clip_csv_rows, CSV_FIELDNAMES)
    _atomic_write_text(report_path, _render_report_markdown(summary))
    _atomic_write_json(case_c_path, case_c_split)

    summary["output_files"] = {
        "summary_json": str(summary_path),
        "per_clip_csv": str(csv_path),
        "report_md": str(report_path),
        "case_c_g1_split_json": str(case_c_path),
    }
    return summary


def _parse_raft_hw(raw: str) -> Tuple[int, int]:
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    if len(parts) != 2:
        raise ValueError(f"--raft-hw must be 'H,W', got '{raw}'")
    h, w = int(parts[0]), int(parts[1])
    if h <= 0 or w <= 0:
        raise ValueError(f"--raft-hw dimensions must be positive, got {(h, w)}")
    return (h, w)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="WF #25 Rev 2 (+ Addendum 3c) Pra-Uji #0 (Flow Correlation v3) & Locked Decision Table."
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--raft-hw", type=str, default=f"{DEFAULT_RAFT_HW[0]},{DEFAULT_RAFT_HW[1]}")
    parser.add_argument("--bootstrap-b", type=int, default=DEFAULT_BOOTSTRAP_B)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--dry-run-mock", action="store_true")
    parser.add_argument("--resume", dest="resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--limit-cal", type=int, default=0)
    parser.add_argument("--limit-hold", type=int, default=0)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    raft_hw = _parse_raft_hw(args.raft_hw)
    summary = run_precheck_v3(
        data_root=args.data_root,
        manifest_csv=args.manifest,
        out_dir=args.out_dir,
        device=args.device,
        raft_hw=raft_hw,
        bootstrap_b=int(args.bootstrap_b),
        seed=int(args.seed),
        dry_run_mock=bool(args.dry_run_mock),
        resume=bool(args.resume),
        limit_cal=int(args.limit_cal),
        limit_hold=int(args.limit_hold),
    )
    print(
        json.dumps(
            {
                "decision": summary["decision"]["decision"],
                "winner_arm": summary["decision"].get("winner_arm"),
                "winner_spec": summary["decision"].get("winner_spec"),
                "smoke_test": summary.get("smoke_test", False),
                "telemetry": {
                    "total_elapsed_sec": summary["telemetry"]["total_elapsed_sec"],
                    "peak_cuda_vram_mib": summary["telemetry"]["peak_cuda_vram_mib"],
                },
                "output_files": summary["output_files"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
