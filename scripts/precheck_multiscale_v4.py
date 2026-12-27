"""WF #26 Rev 3 — Pra-Uji #1 Multi-Skala & MHSS (Tanpa Training) Orchestrator.

Implements Package 26C per ``scripts/precheck_v4/CONTRACT_WF26_R2.md`` and
``scripts/precheck_v4/CONTRACT_WF26_R3.md``:
- Streaming 1-sample-at-a-time execution (O(1) RAM w.r.t. N) with per-sample
  lossless LPIPS caching (``precomputed_lpips_maps`` + ``composite_lpips_cache``).
- Rev 3 simultaneous 2-round oracle rollback (without ``clean_mask``) with
  ``pass0``/``pass1``/``pass2`` & ``rollback_rate_of_nonbase`` diagnostics.
- B1 closure: global ``any_raw_nonfinite`` check across all variants & splits
  BEFORE decision evaluation -> forced ``HOLD_UNDEFINED`` on non-smoke runs.
- B2 closure: procedural freezing enforced in execution order —
  ``cal32_selection_frozen.json`` written atomically BEFORE clip 1 of ``hold24``;
  true 2-phase ``retry48_locked`` (Phase 1 D0 + ``.npz`` artifacts +
  ``retry48_d0_frozen.json`` BEFORE Phase 2 branch evaluation).
- M1–M4 closure: ``motion_bin_recovery`` prints ``recovery_rate`` (not ``N/A``);
  full clip ``elapsed_sec`` includes RIFE+RAFT; official non-smoke runs lock
  ``seed=42`` & ``bootstrap_b=2000``; fingerprint binds ``seed``, ``bootstrap_b``,
  ``rollback_max_rounds``, ``retry48_manifest_sha256``; clip cache verifies
  ``triplet_id`` & ``clip_id``; ``--frozen-cal32-summary`` verifies
  ``plan_digest_locked`` & ``code_sha256``; ``--limit-cal > 0`` rejected in
  ``retry48_locked`` mode.
- Strict invariants: ``torch_on_import == False``, 0 production ``assert``,
  0 edits to frozen files, fail-closed ``NaN``/``Inf`` -> ``HOLD_UNDEFINED``.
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
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


# --------------------------------------------------------------------------- Konstanta Terkunci

PLAN_DIGEST_LOCKED: str = "81b0e155e423c74b6545b9b580edfdaf636a510738299f9721a934bb0190054f"

DEFAULT_DATA_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_DIAG_MANIFEST_REL: Path = Path("07_EVAL_RESULTS/m1_diag_anatomy_80/diagnosis_manifest_locked.csv")
DEFAULT_OUT_DIR_REL: Path = Path("07_EVAL_RESULTS/wf26_precheck_multiscale_v4")
DEFAULT_TRAIN_MANIFEST_REL: Path = Path("05_PATCHES_576_V3_CLEAN/train_v3_clean_manifest.csv")
DEFAULT_PILOT300_MANIFEST_REL: Path = Path("05_PATCHES_V3_NOBG/pilot300_manifest_final.csv")
DEFAULT_RAFT_HW: Tuple[int, int] = (576, 1024)
DEFAULT_BOOTSTRAP_B: int = 2000
DEFAULT_SEED: int = 42
EXPECTED_PILOT300_COUNT: int = 300

ORACLE_DECISION_BLOCK_SIZE: int = 17
ORACLE_DIAGNOSTIC_BLOCK_SIZE: int = 65
ORACLE_ROLLBACK_MAX_ROUNDS: int = 2
BLOCK_SIZES: Tuple[int, int] = (ORACLE_DECISION_BLOCK_SIZE, ORACLE_DIAGNOSTIC_BLOCK_SIZE)
RECOVERED_REL_DROP: float = 0.20

NON_ORACLE_VARIANTS: Tuple[str, ...] = ("base_s10", "s05", "C4a", "C4b")
ORACLE_POOL_NAMES: Tuple[str, ...] = ("C2", "C3_s05", "C3_C4a", "C3_C4b", "C5", "C1")
ORACLE_B17_VARIANTS: Tuple[str, ...] = (
    "C2_b17",
    "C3_s05_b17",
    "C3_C4a_b17",
    "C3_C4b_b17",
    "C5_b17",
    "C1_b17",
)
ORACLE_B65_VARIANTS: Tuple[str, ...] = (
    "C2_b65",
    "C3_s05_b65",
    "C3_C4a_b65",
    "C3_C4b_b65",
    "C5_b65",
    "C1_b65",
)
D_ONESIDED_VARIANT: str = "D_onesided"
ALL_STANDARD_VARIANTS: Tuple[str, ...] = (
    NON_ORACLE_VARIANTS + ORACLE_B17_VARIANTS + ORACLE_B65_VARIANTS + (D_ONESIDED_VARIANT,)
)

RETRY48_ALLOWED_VERDICTS = frozenset({"PASS_C3_TO_STAGE_B", "CANCEL_DUAL_SCALE", "HOLD_UNDEFINED"})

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
FORBIDDEN_HOLDOUT_G2_SERIES = frozenset({"FATE_GROUP", "GOD_OF_HIGH_SCHOOL", "VIVY"})

FROZEN_OUTPUT_REL_DIRS: Tuple[str, ...] = (
    "07_EVAL_RESULTS/wf25_precheck_flow_corr_v3",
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

CSV_FIELDNAMES: Tuple[str, ...] = (
    "dev_split",
    "series",
    "clip_id",
    "triplet_id",
    "motion_bucket",
    "motion_mag_px",
    "core_flow_ref",
    "variant",
    "role",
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
    "rollback_rate_of_nonbase",
    "raw_nonfinite",
)

_FLOAT_RECORD_KEYS: Tuple[str, ...] = (
    "motion_mag_px",
    "core_flow_ref",
    "recovery_all_damaged",
    "net_flow_miss_recovery",
    "delta_lpips_clean",
    "delta_lpips_clean_sum",
    "lpips_all_pred",
    "lpips_all_base",
    "delta_lpips_all",
    "temporal_edge_err_vs_gt",
    "line_f1_1px",
    "line_f1_2px",
    "line_thickness_err_px",
    "halo_ring_8_32px_lpips",
    "rollback_rate_of_nonbase",
    "rollback_rate_of_all_blocks",
    "pass0_delta_lpips_clean_sum",
    "pass0_rollback_rate_of_nonbase",
    "pass1_delta_lpips_clean_sum",
    "pass1_rollback_rate_of_nonbase",
)

_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")


# --------------------------------------------------------------------------- Utilitas Dasar & I/O Atomik


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if not isinstance(value, (int, float, np.floating, np.integer)):
        return False
    return math.isfinite(float(value))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _sha256_json_canonical(obj: Any) -> str:
    raw = json.dumps(
        _sanitize_for_json(obj),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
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
                clean_row: Dict[str, Any] = {}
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
        raise ValueError("out_dir wajib berupa path non-kosong.")
    raw_out = Path(out_dir)
    if ".." in raw_out.parts:
        raise ValueError(f"out_dir tidak boleh mengandung traversal '..': {out_dir}")

    resolved_out = raw_out.resolve()
    resolved_root = Path(data_root).resolve() if data_root is not None else DEFAULT_DATA_ROOT.resolve()

    if resolved_out == resolved_root:
        raise ValueError(f"out_dir tidak boleh direktori root repositori: {resolved_out}")

    for rel_frozen in FROZEN_OUTPUT_REL_DIRS:
        frozen_path = (resolved_root / rel_frozen).resolve()
        if _is_same_or_subpath(resolved_out, frozen_path) or _is_same_or_subpath(frozen_path, resolved_out):
            raise ValueError(
                f"out_dir '{resolved_out}' bersinggungan dengan direktori beku '{frozen_path}' ({rel_frozen})."
            )

    norm_out_posix = resolved_out.as_posix().lower()
    for rel_frozen in FROZEN_OUTPUT_REL_DIRS:
        rel_low = rel_frozen.lower()
        if f"/{rel_low}" in norm_out_posix or norm_out_posix.endswith(rel_low):
            raise ValueError(f"out_dir '{resolved_out}' cocok dengan pola direktori beku '{rel_frozen}'.")

    try:
        rel_parts = resolved_out.relative_to(resolved_root).parts
    except ValueError:
        rel_parts = resolved_out.parts

    for seg in rel_parts:
        seg_low = seg.lower()
        if seg_low in FROZEN_SEGMENT_EXACT:
            raise ValueError(f"out_dir mengandung segmen terlarang '{seg}': {resolved_out}")
        for pref in FROZEN_SEGMENT_PREFIXES:
            if seg_low.startswith(pref):
                raise ValueError(f"out_dir mengandung segmen berawalan terlarang '{pref}': {resolved_out}")

    return resolved_out


def _safe_cache_stem(triplet_id: str, clip_id: str, idx: int) -> str:
    raw = str(triplet_id or clip_id or f"sample_{idx:04d}").strip()
    cleaned = _SAFE_STEM_RE.sub("_", raw).strip("_")
    if not cleaned:
        cleaned = f"sample_{idx:04d}"
    digest8 = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
    return f"{cleaned[:80]}_{digest8}"


def _cleanup_cuda_cache_if_needed(device: str) -> None:
    gc.collect()
    if str(device).lower().startswith("cuda") and "torch" in sys.modules:
        torch_mod = sys.modules["torch"]
        if hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()


def _peak_cuda_vram_mib(device: str) -> float:
    if str(device).lower().startswith("cuda") and "torch" in sys.modules:
        torch_mod = sys.modules["torch"]
        if hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
            return float(torch_mod.cuda.max_memory_allocated() / (1024.0 * 1024.0))
    return 0.0


def _reset_cuda_peak_memory(device: str) -> None:
    if str(device).lower().startswith("cuda") and "torch" in sys.modules:
        torch_mod = sys.modules["torch"]
        if hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
            try:
                torch_mod.cuda.reset_peak_memory_stats()
            except Exception:
                pass


# --------------------------------------------------------------------------- Lazy Imports


def _ensure_repo_paths() -> Tuple[Path, Path]:
    scripts_dir = Path(__file__).resolve().parent
    repo_root = scripts_dir.parent
    for p in (str(repo_root), str(scripts_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)
    return repo_root, scripts_dir


def _lazy_import_v4_modules(
    *,
    need_data: bool = True,
    need_metrics: bool = True,
    need_arms: bool = True,
    need_oracle: bool = True,
) -> Dict[str, Any]:
    """Lazy-import precheck_v3 and precheck_v4 modules without eager torch import."""
    _ensure_repo_paths()
    out: Dict[str, Any] = {}
    if need_data:
        out["data"] = importlib.import_module("scripts.precheck_v3.data_and_models")
    if need_metrics:
        out["metrics"] = importlib.import_module("scripts.precheck_v3.metrics_g1_v3")
    if need_arms:
        out["arms"] = importlib.import_module("scripts.precheck_v4.multiscale_arms")
    if need_oracle:
        out["oracle"] = importlib.import_module("scripts.precheck_v4.oracle_and_stats")
    return out


# --------------------------------------------------------------------------- Fingerprint & Resume Cache


def _code_files_sha256() -> Dict[str, str]:
    scripts_dir = Path(__file__).resolve().parent
    tracked: Dict[str, Path] = {
        "precheck_multiscale_v4.py": scripts_dir / "precheck_multiscale_v4.py",
        "multiscale_arms.py": scripts_dir / "precheck_v4" / "multiscale_arms.py",
        "oracle_and_stats.py": scripts_dir / "precheck_v4" / "oracle_and_stats.py",
        "data_and_models.py": scripts_dir / "precheck_v3" / "data_and_models.py",
        "metrics_g1_v3.py": scripts_dir / "precheck_v3" / "metrics_g1_v3.py",
    }
    hashes: Dict[str, str] = {}
    for key, p in tracked.items():
        if p.is_file():
            hashes[key] = _sha256_file(p)
        else:
            hashes[key] = "missing"
    return hashes


def _checkpoint_fingerprint(checkpoints: Any) -> Dict[str, Any]:
    if not isinstance(checkpoints, Mapping):
        return {"raw": str(checkpoints)}
    out: Dict[str, Any] = {}
    for k in sorted(checkpoints.keys()):
        v = checkpoints[k]
        if isinstance(v, (str, Path)):
            p = Path(v)
            if p.is_file():
                st = p.stat()
                out[str(k)] = {
                    "path": str(p.resolve()),
                    "size": int(st.st_size),
                    "mtime_ns": int(st.st_mtime_ns),
                }
            else:
                out[str(k)] = {"path": str(v), "size": -1, "mtime_ns": -1}
        elif isinstance(v, Mapping):
            out[str(k)] = _sanitize_for_json(dict(v))
        else:
            out[str(k)] = _sanitize_for_json(v)
    return out


def build_resume_fingerprint(
    *,
    manifest_sha256: str,
    dry_run_mock: bool,
    device: str,
    raft_hw: Tuple[int, int],
    checkpoints: Any,
    seed: int = DEFAULT_SEED,
    bootstrap_b: int = DEFAULT_BOOTSTRAP_B,
    rollback_max_rounds: int = ORACLE_ROLLBACK_MAX_ROUNDS,
    retry48_manifest_sha256: Optional[str] = None,
    run_mode: str = "standard",
    code_hashes_override: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    code_hashes = dict(code_hashes_override) if code_hashes_override is not None else _code_files_sha256()
    fp = {
        "plan_digest_locked": PLAN_DIGEST_LOCKED,
        "code_sha256": code_hashes,
        "manifest_sha256": str(manifest_sha256),
        "retry48_manifest_sha256": str(retry48_manifest_sha256 or ""),
        "dry_run_mock": bool(dry_run_mock),
        "device": str(device),
        "raft_hw": [int(raft_hw[0]), int(raft_hw[1])],
        "checkpoints": _checkpoint_fingerprint(checkpoints),
        "block_sizes": list(BLOCK_SIZES),
        "rollback_max_rounds": int(rollback_max_rounds),
        "seed": int(seed),
        "bootstrap_b": int(bootstrap_b),
        "run_mode": str(run_mode),
    }
    return {
        "fingerprint": fp,
        "fingerprint_sha256": _sha256_json_canonical(fp),
    }


def _init_or_validate_resume_meta(cache_root: Path, fp_bundle: Mapping[str, Any], *, resume: bool) -> None:
    meta_path = cache_root / "resume_meta.json"
    if resume and meta_path.is_file():
        with meta_path.open("r", encoding="utf-8") as fh:
            existing = json.load(fh)
        existing_sha = str(existing.get("fingerprint_sha256", ""))
        expected_sha = str(fp_bundle["fingerprint_sha256"])
        if existing_sha != expected_sha or existing.get("fingerprint") != fp_bundle["fingerprint"]:
            raise ValueError(
                "Fingerprint resume cache tidak cocok (fail-closed). "
                f"existing={existing_sha[:16]} vs current={expected_sha[:16]}. "
                "Gunakan --out-dir baru atau --no-resume."
            )
    else:
        _atomic_write_json(meta_path, fp_bundle)


def _rehydrate_record_from_cache(rec: Mapping[str, Any]) -> Dict[str, Any]:
    out = dict(rec)
    for k in _FLOAT_RECORD_KEYS:
        if k in out and out[k] is None:
            out[k] = float("nan")
        elif k in out and isinstance(out[k], (int, float)):
            out[k] = float(out[k])
    d0 = out.get("d0_breakdown")
    if isinstance(d0, Mapping):
        rehydrated_d0: Dict[str, Any] = {}
        for cat, vals in d0.items():
            if isinstance(vals, Mapping):
                cdict = dict(vals)
                for fk in ("recovery_rate", "delta_lpips"):
                    if fk in cdict and cdict[fk] is None:
                        cdict[fk] = float("nan")
                rehydrated_d0[str(cat)] = cdict
            else:
                rehydrated_d0[str(cat)] = vals
        out["d0_breakdown"] = rehydrated_d0
    return out


def _load_clip_cache(
    cache_path: Path,
    expected_fp_sha256: str,
    *,
    expected_triplet_id: str,
    expected_clip_id: str,
    expected_d0_artifact_sha256: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    if not cache_path.is_file():
        return None
    with cache_path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    cached_sha = str(payload.get("fingerprint_sha256", ""))
    if cached_sha != expected_fp_sha256:
        raise ValueError(
            f"Fingerprint cache klip '{cache_path.name}' tidak cocok (fail-closed): "
            f"cached={cached_sha[:16]} vs expected={expected_fp_sha256[:16]}."
        )
    d0_sum = payload.get("d0_summary", {})
    cached_tid = str(payload.get("triplet_id") or (d0_sum.get("triplet_id") if isinstance(d0_sum, Mapping) else "") or "")
    cached_cid = str(payload.get("clip_id") or (d0_sum.get("clip_id") if isinstance(d0_sum, Mapping) else "") or "")
    if cached_tid != str(expected_triplet_id) or cached_cid != str(expected_clip_id):
        raise ValueError(
            f"Identitas cache klip '{cache_path.name}' tidak cocok (fail-closed): "
            f"cached=({cached_tid!r}, {cached_cid!r}) vs expected=({expected_triplet_id!r}, {expected_clip_id!r})."
        )
    if expected_d0_artifact_sha256 is not None:
        exp_d0 = str(expected_d0_artifact_sha256).strip()
        cached_d0 = str(payload.get("d0_artifact_sha256", "")).strip()
        if (not exp_d0) or (not cached_d0) or (cached_d0 != exp_d0):
            raise ValueError(
                f"d0_artifact_sha256 cache Fase 2 '{cache_path.name}' kosong atau tidak cocok (fail-closed): "
                f"cached={cached_d0[:16]!r} vs expected={exp_d0[:16]!r}."
            )
    recs_raw = payload.get("records", {})
    if not isinstance(recs_raw, Mapping):
        raise ValueError(f"Struktur cache klip rusak pada '{cache_path}'.")
    records = {str(vname): _rehydrate_record_from_cache(vrec) for vname, vrec in recs_raw.items()}
    return {
        "triplet_id": cached_tid,
        "clip_id": cached_cid,
        "d0_artifact_sha256": str(payload.get("d0_artifact_sha256", "")),
        "records": records,
        "d0_summary": dict(d0_sum) if isinstance(d0_sum, Mapping) else {},
        "elapsed_sec": float(payload.get("elapsed_sec", 0.0)),
        "raft_hw_logged": payload.get("raft_hw_logged"),
    }


def _save_clip_cache(
    cache_path: Path,
    expected_fp_sha256: str,
    clip_result: Mapping[str, Any],
    *,
    triplet_id: str,
    clip_id: str,
    d0_artifact_sha256: Optional[str] = None,
) -> None:
    payload: Dict[str, Any] = {
        "fingerprint_sha256": expected_fp_sha256,
        "triplet_id": str(triplet_id),
        "clip_id": str(clip_id),
        "records": clip_result["records"],
        "d0_summary": clip_result["d0_summary"],
        "elapsed_sec": float(clip_result.get("elapsed_sec", 0.0)),
        "raft_hw_logged": clip_result.get("raft_hw_logged"),
    }
    if d0_artifact_sha256 is not None:
        payload["d0_artifact_sha256"] = str(d0_artifact_sha256).strip()
    _atomic_write_json(cache_path, payload)


# --------------------------------------------------------------------------- Evaluasi 1 Sampel (17 Varian Standar)


def _extract_core_flow_ref(row: Mapping[str, Any], sample_out: Mapping[str, Any]) -> float:
    if "core_flow_ref" in sample_out and _is_finite_number(sample_out["core_flow_ref"]):
        return float(sample_out["core_flow_ref"])
    ab = row.get("core_flow_p50_ab")
    bc = row.get("core_flow_p50_bc")
    try:
        fab = float(ab)
        fbc = float(bc)
        if math.isfinite(fab) and math.isfinite(fbc):
            return 0.5 * (fab + fbc)
    except (TypeError, ValueError):
        pass
    return float("nan")


def _extract_pass_diag_scalars(
    pass_diagnostics: Optional[Mapping[str, Any]],
    *,
    base_lpips_map: np.ndarray,
    damaged_mask: np.ndarray,
    clean_mask: np.ndarray,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if not isinstance(pass_diagnostics, Mapping):
        return out
    dmg = np.asarray(damaged_mask, dtype=bool)
    cln = np.asarray(clean_mask, dtype=bool)
    base_lp = np.asarray(base_lpips_map, dtype=np.float32)
    base_dmg_ok = bool(np.any(dmg) and np.all(np.isfinite(base_lp[dmg])))
    base_cln_ok = bool(np.any(cln) and np.all(np.isfinite(base_lp[cln])))
    denom = np.maximum(base_lp, 1e-6)

    for pk in ("pass0", "pass1"):
        pinfo = pass_diagnostics.get(pk)
        if not isinstance(pinfo, Mapping):
            continue
        lmap_raw = pinfo.get("lpips_map")
        n_rec = 0
        d_cln_sum = float("nan")
        if lmap_raw is not None:
            p_lp = np.asarray(lmap_raw, dtype=np.float32)
            if base_dmg_ok and np.all(np.isfinite(p_lp[dmg])):
                rel_drop = (base_lp - p_lp) / denom
                n_rec = int((dmg & (rel_drop >= RECOVERED_REL_DROP)).sum())
            if base_cln_ok and np.all(np.isfinite(p_lp[cln])):
                d_cln_sum = float(np.sum(p_lp[cln] - base_lp[cln], dtype=np.float64))
        out[f"{pk}_n_recovered_damaged"] = int(n_rec)
        out[f"{pk}_delta_lpips_clean_sum"] = float(d_cln_sum)
        out[f"{pk}_n_reverted"] = int(pinfo.get("n_reverted", 0))
        out[f"{pk}_rollback_rate_of_nonbase"] = float(pinfo.get("rollback_rate_of_nonbase", 0.0))
    return out


def _make_nonfinite_variant_record(
    *,
    meta: Mapping[str, Any],
    variant: str,
    role: str,
    n_damaged: int,
    n_flow_miss: int,
    n_clean: int,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    rec: Dict[str, Any] = {
        "dev_split": str(meta["dev_split"]),
        "series": str(meta["series"]),
        "clip_id": str(meta["clip_id"]),
        "triplet_id": str(meta["triplet_id"]),
        "motion_bucket": str(meta["motion_bucket"]),
        "motion_mag_px": float(meta["motion_mag_px"]),
        "core_flow_ref": float(meta["core_flow_ref"]),
        "variant": str(variant),
        "role": str(role),
        "recovery_all_damaged": float("nan"),
        "n_recovered_damaged": 0,
        "n_damaged": int(n_damaged),
        "net_flow_miss_recovery": float("nan"),
        "n_improved_fm": 0,
        "n_worsened_fm": 0,
        "n_flow_miss": int(n_flow_miss),
        "delta_lpips_clean": float("nan"),
        "n_clean": int(n_clean),
        "delta_lpips_clean_sum": float("nan"),
        "lpips_all_pred": float("nan"),
        "lpips_all_base": float("nan"),
        "delta_lpips_all": float("nan"),
        "temporal_edge_err_vs_gt": float("nan"),
        "line_f1_1px": float("nan"),
        "line_f1_2px": float("nan"),
        "line_thickness_err_px": float("nan"),
        "halo_ring_8_32px_lpips": float("nan"),
        "halo_ring_px_count": 0,
        "halo_available": False,
        "d0_breakdown": {},
        "raw_nonfinite": True,
    }
    if extra:
        rec.update(dict(extra))
    return rec


def _compute_variant_record(
    *,
    meta: Mapping[str, Any],
    variant: str,
    role: str,
    pred: np.ndarray,
    pred_lpips_map: Optional[np.ndarray],
    raw_nonfinite: bool,
    base_s10: np.ndarray,
    base_lpips_map: np.ndarray,
    gt: np.ndarray,
    img_a: np.ndarray,
    img_c: np.ndarray,
    damaged_mask: np.ndarray,
    flow_miss_mask: np.ndarray,
    clean_mask: np.ndarray,
    alpha_mask: np.ndarray,
    has_alpha: bool,
    halo_valid_region_mask: Optional[np.ndarray],
    d0_cat_map: Optional[np.ndarray],
    lpips_spatial_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]],
    metrics_mod: Any,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    n_damaged = int(np.asarray(damaged_mask, dtype=bool).sum())
    n_flow_miss = int(np.asarray(flow_miss_mask, dtype=bool).sum())
    n_clean = int(np.asarray(clean_mask, dtype=bool).sum())

    base_ok = bool(np.all(np.isfinite(base_s10)) and np.all(np.isfinite(base_lpips_map)) and np.all(np.isfinite(gt)))
    pred_ok = bool(np.all(np.isfinite(pred)))
    lmap_ok = True if pred_lpips_map is None else bool(np.all(np.isfinite(pred_lpips_map)))

    if raw_nonfinite or (not base_ok) or (not pred_ok) or (not lmap_ok):
        return _make_nonfinite_variant_record(
            meta=meta,
            variant=variant,
            role=role,
            n_damaged=n_damaged,
            n_flow_miss=n_flow_miss,
            n_clean=n_clean,
            extra=extra,
        )

    m = metrics_mod.compute_sample_metrics(
        pred=pred,
        base=base_s10,
        gt=gt,
        img_a=img_a,
        img_c=img_c,
        damaged_mask=damaged_mask,
        flow_miss_mask=flow_miss_mask,
        alpha_mask=alpha_mask,
        d0_cat_map=d0_cat_map,
        lpips_spatial_fn=lpips_spatial_fn,
        base_lpips_map=base_lpips_map,
        pred_lpips_map=pred_lpips_map,
        valid_region_mask=halo_valid_region_mask,
        has_alpha=bool(has_alpha),
    )
    line_art = m.get("line_art", {})
    d_clean = float(m["delta_lpips_clean"])
    n_clean_m = int(m["n_clean"])
    d_clean_sum = float(d_clean * float(n_clean_m)) if math.isfinite(d_clean) else float("nan")

    rec: Dict[str, Any] = {
        "dev_split": str(meta["dev_split"]),
        "series": str(meta["series"]),
        "clip_id": str(meta["clip_id"]),
        "triplet_id": str(meta["triplet_id"]),
        "motion_bucket": str(meta["motion_bucket"]),
        "motion_mag_px": float(meta["motion_mag_px"]),
        "core_flow_ref": float(meta["core_flow_ref"]),
        "variant": str(variant),
        "role": str(role),
        "recovery_all_damaged": float(m["recovery_all_damaged"]),
        "n_recovered_damaged": int(m["n_recovered_damaged"]),
        "n_damaged": int(m["n_damaged"]),
        "net_flow_miss_recovery": float(m["net_flow_miss_recovery"]),
        "n_improved_fm": int(m["n_improved_fm"]),
        "n_worsened_fm": int(m["n_worsened_fm"]),
        "n_flow_miss": int(m["n_flow_miss"]),
        "delta_lpips_clean": d_clean,
        "n_clean": n_clean_m,
        "delta_lpips_clean_sum": d_clean_sum,
        "lpips_all_pred": float(m["lpips_all_pred"]),
        "lpips_all_base": float(m["lpips_all_base"]),
        "delta_lpips_all": float(m["delta_lpips_all"]),
        "temporal_edge_err_vs_gt": float(m["temporal_edge_err_vs_gt"]),
        "line_f1_1px": float(line_art.get("line_f1_1px", float("nan"))),
        "line_f1_2px": float(line_art.get("line_f1_2px", float("nan"))),
        "line_thickness_err_px": float(line_art.get("line_thickness_err_px", float("nan"))),
        "halo_ring_8_32px_lpips": float(m["halo_ring_8_32px_lpips"]),
        "halo_ring_px_count": int(m.get("halo_ring_px_count", 0)),
        "halo_available": bool(m.get("halo_available", False)),
        "d0_breakdown": m.get("d0_breakdown", {}),
        "raw_nonfinite": False,
    }
    if extra:
        rec.update(dict(extra))
    return rec


def _extract_d0_sample_summary(
    sample_out: Mapping[str, Any],
    meta: Mapping[str, Any],
    metrics_mod: Any,
    *,
    artifact_info: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    damaged_mask = np.asarray(sample_out["damaged_mask"], dtype=bool)
    flow_miss_mask = np.asarray(sample_out["flow_miss_mask"], dtype=bool)
    clean_mask = np.asarray(sample_out["clean_mask"], dtype=bool)
    d0_cat_map = sample_out.get("d0_cat_map")
    d0_names = tuple(getattr(metrics_mod, "D0_CATEGORY_NAMES", ()))

    cat_px: Dict[str, int] = {}
    cat_dmg: Dict[str, int] = {}
    if d0_cat_map is not None and d0_names:
        d0_arr = np.asarray(d0_cat_map, dtype=np.int32)
        for idx, cname in enumerate(d0_names):
            cm = d0_arr == (idx + 1)
            cat_px[str(cname)] = int(cm.sum())
            cat_dmg[str(cname)] = int((cm & damaged_mask).sum())

    d_onesided = sample_out.get("d_onesided", {})
    base_nonfinite = bool(
        not np.all(np.isfinite(sample_out["base_s10"]))
        or not np.all(np.isfinite(sample_out["base_lpips_map"]))
        or not np.all(np.isfinite(sample_out["gt"]))
    )
    out = {
        "triplet_id": str(meta["triplet_id"]),
        "clip_id": str(meta["clip_id"]),
        "series": str(meta["series"]),
        "dev_split": str(meta["dev_split"]),
        "motion_mag_px": float(meta["motion_mag_px"]),
        "motion_bucket": str(meta["motion_bucket"]),
        "core_flow_ref": float(meta["core_flow_ref"]),
        "n_damaged": int(damaged_mask.sum()),
        "n_flow_miss": int(flow_miss_mask.sum()),
        "n_clean": int(clean_mask.sum()),
        "n_one_sided_px": int(d_onesided.get("n_one_sided_px", 0)),
        "n_only_a_px": int(d_onesided.get("n_only_a_px", 0)),
        "n_only_c_px": int(d_onesided.get("n_only_c_px", 0)),
        "d0_category_px": cat_px,
        "d0_category_damaged": cat_dmg,
        "base_nonfinite": base_nonfinite,
    }
    if artifact_info:
        out["artifact_path"] = str(artifact_info.get("artifact_path", ""))
        out["artifact_sha256"] = str(artifact_info.get("artifact_sha256", ""))
    return out


def _call_oracle_proxy_r3(
    oracle_mod: Any,
    candidates: Sequence[Tuple[str, np.ndarray]],
    gt: np.ndarray,
    *,
    block_size: int,
    lpips_spatial_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]],
    precomputed_lpips_maps: Mapping[str, np.ndarray],
    composite_lpips_cache: Dict[bytes, np.ndarray],
) -> Dict[str, Any]:
    fn = oracle_mod.evaluate_multiway_oracle_proxy
    sig_params = inspect.signature(fn).parameters
    kwargs: Dict[str, Any] = {
        "block_size": int(block_size),
        "lpips_spatial_fn": lpips_spatial_fn,
        "precomputed_lpips_maps": precomputed_lpips_maps,
        "composite_lpips_cache": composite_lpips_cache,
    }
    if "max_rollback_rounds" in sig_params:
        kwargs["max_rollback_rounds"] = ORACLE_ROLLBACK_MAX_ROUNDS
    if "return_pass_diagnostics" in sig_params:
        kwargs["return_pass_diagnostics"] = True
    return fn(candidates, gt, **kwargs)


def _evaluate_single_sample_v4(
    sample_out: Mapping[str, Any],
    row: Mapping[str, Any],
    *,
    lpips_spatial_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]],
    oracle_mod: Any,
    metrics_mod: Any,
) -> Dict[str, Any]:
    """Evaluate all 17 standard WF #26 Rev 3 variants on 1 streamed sample."""
    t0 = time.perf_counter()

    meta = {
        "triplet_id": str(sample_out.get("triplet_id", row.get("triplet_id", ""))),
        "clip_id": str(sample_out.get("clip_id", row.get("clip_id", ""))),
        "series": str(sample_out.get("series", row.get("Series_Group_ID", row.get("series", "")))),
        "dev_split": str(sample_out.get("dev_split", row.get("dev_split", ""))),
        "motion_mag_px": float(sample_out.get("motion_mag_px", float("nan"))),
        "motion_bucket": str(sample_out.get("motion_bucket", "unknown")),
        "core_flow_ref": _extract_core_flow_ref(row, sample_out),
    }

    img_a = np.asarray(sample_out["img_a"], dtype=np.float32)
    gt = np.asarray(sample_out["gt"], dtype=np.float32)
    img_c = np.asarray(sample_out["img_c"], dtype=np.float32)
    alpha_mask = np.asarray(sample_out["alpha_mask"], dtype=np.float32)
    has_alpha = bool(sample_out.get("has_alpha", True))
    halo_valid_region_mask = sample_out.get("halo_valid_region_mask")
    base_s10 = np.asarray(sample_out["base_s10"], dtype=np.float32)
    base_lpips_map = np.asarray(sample_out["base_lpips_map"], dtype=np.float32)
    damaged_mask = np.asarray(sample_out["damaged_mask"], dtype=bool)
    flow_miss_mask = np.asarray(sample_out["flow_miss_mask"], dtype=bool)
    clean_mask = np.asarray(sample_out["clean_mask"], dtype=bool)
    d0_cat_map = sample_out.get("d0_cat_map")
    branches = sample_out["branches"]
    d_onesided = sample_out["d_onesided"]

    gt_finite = bool(np.all(np.isfinite(gt)))
    precomputed_lpips_maps: Dict[str, np.ndarray] = {}
    if gt_finite and np.all(np.isfinite(base_s10)) and np.all(np.isfinite(base_lpips_map)):
        precomputed_lpips_maps["base_s10"] = base_lpips_map
    composite_lpips_cache: Dict[bytes, np.ndarray] = {}

    def _get_or_compute_lpips(cand_name: str, cand_img: np.ndarray) -> Tuple[Optional[np.ndarray], bool]:
        if (not gt_finite) or (not np.all(np.isfinite(cand_img))):
            return None, True
        if cand_name in precomputed_lpips_maps:
            lmap = precomputed_lpips_maps[cand_name]
            if not np.all(np.isfinite(lmap)):
                return None, True
            return lmap, False
        lmap = metrics_mod.compute_spatial_lpips_map(cand_img, gt, lpips_spatial_fn=lpips_spatial_fn)
        precomputed_lpips_maps[cand_name] = lmap
        if not np.all(np.isfinite(lmap)):
            return None, True
        return lmap, False

    records: Dict[str, Dict[str, Any]] = {}

    # 1) Non-oracle variants (4): base_s10, s05, C4a, C4b (C4a/C4b never use rollback)
    non_oracle_specs = (
        ("base_s10", base_s10, "base_s10"),
        ("s05", np.asarray(branches["s05"]["pred"], dtype=np.float32), "pre_s05"),
        ("C4a", np.asarray(branches["C4a"]["pred"], dtype=np.float32), "C4a"),
        ("C4b", np.asarray(branches["C4b"]["pred"], dtype=np.float32), "C4b"),
    )
    for var_name, pred_img, cache_key in non_oracle_specs:
        lmap, is_nf = _get_or_compute_lpips(cache_key, pred_img)
        records[var_name] = _compute_variant_record(
            meta=meta,
            variant=var_name,
            role="non_oracle",
            pred=pred_img,
            pred_lpips_map=lmap,
            raw_nonfinite=is_nf,
            base_s10=base_s10,
            base_lpips_map=base_lpips_map,
            gt=gt,
            img_a=img_a,
            img_c=img_c,
            damaged_mask=damaged_mask,
            flow_miss_mask=flow_miss_mask,
            clean_mask=clean_mask,
            alpha_mask=alpha_mask,
            has_alpha=has_alpha,
            halo_valid_region_mask=halo_valid_region_mask,
            d0_cat_map=d0_cat_map,
            lpips_spatial_fn=lpips_spatial_fn,
            metrics_mod=metrics_mod,
        )

    # 2) Precompute unique candidate LPIPS maps for all oracle pools (lossless sharing)
    pools = oracle_mod.build_standard_oracle_pools(sample_out)
    for pool_name in ORACLE_POOL_NAMES:
        if pool_name not in pools:
            raise ValueError(f"Pool oracle standar '{pool_name}' tidak ditemukan di build_standard_oracle_pools.")
        for cand_name, cand_img in pools[pool_name]:
            if cand_name not in precomputed_lpips_maps and gt_finite and np.all(np.isfinite(cand_img)):
                _get_or_compute_lpips(cand_name, np.asarray(cand_img, dtype=np.float32))

    # 3) Oracle 17 px (decisive, 6) & Oracle 65 px (diagnostic, 6) with Rev 3 2-round rollback
    for block_size, role_label in (
        (ORACLE_DECISION_BLOCK_SIZE, "oracle_b17_decisive"),
        (ORACLE_DIAGNOSTIC_BLOCK_SIZE, "oracle_b65_diagnostic"),
    ):
        for pool_name in ORACLE_POOL_NAMES:
            var_name = f"{pool_name}_b{block_size}"
            candidates = pools[pool_name]
            oracle_res = _call_oracle_proxy_r3(
                oracle_mod,
                candidates,
                gt,
                block_size=block_size,
                lpips_spatial_fn=lpips_spatial_fn,
                precomputed_lpips_maps=precomputed_lpips_maps,
                composite_lpips_cache=composite_lpips_cache,
            )
            o_nonfinite = bool(oracle_res.get("raw_nonfinite", False))
            o_pred = np.asarray(oracle_res["pred"], dtype=np.float32)
            o_lmap = np.asarray(oracle_res["lpips_map"], dtype=np.float32)

            pass_diag_scalars = _extract_pass_diag_scalars(
                oracle_res.get("pass_diagnostics"),
                base_lpips_map=base_lpips_map,
                damaged_mask=damaged_mask,
                clean_mask=clean_mask,
            )
            extra: Dict[str, Any] = {
                "block_size": int(oracle_res.get("block_size", block_size)),
                "n_blocks": int(oracle_res.get("n_blocks", 0)),
                "recomputed_post_composite": bool(oracle_res.get("recomputed_post_composite", False)),
                "selected_fraction_by_candidate": dict(oracle_res.get("selected_fraction_by_candidate", {})),
                "rollback_rounds_max": int(oracle_res.get("rollback_rounds_max", ORACLE_ROLLBACK_MAX_ROUNDS)),
                "rollback_rounds_executed": int(oracle_res.get("rollback_rounds_executed", 0)),
                "n_initial_nonbase_blocks": int(oracle_res.get("n_initial_nonbase_blocks", 0)),
                "n_reverted_blocks": int(oracle_res.get("n_reverted_blocks", 0)),
                "rollback_rate_of_nonbase": float(oracle_res.get("rollback_rate_of_nonbase", 0.0)),
                "rollback_rate_of_all_blocks": float(oracle_res.get("rollback_rate_of_all_blocks", 0.0)),
            }
            extra.update(pass_diag_scalars)

            # Release large pass_diagnostics arrays immediately for O(1) RAM
            if "pass_diagnostics" in oracle_res:
                del oracle_res["pass_diagnostics"]

            records[var_name] = _compute_variant_record(
                meta=meta,
                variant=var_name,
                role=role_label,
                pred=o_pred,
                pred_lpips_map=o_lmap,
                raw_nonfinite=o_nonfinite,
                base_s10=base_s10,
                base_lpips_map=base_lpips_map,
                gt=gt,
                img_a=img_a,
                img_c=img_c,
                damaged_mask=damaged_mask,
                flow_miss_mask=flow_miss_mask,
                clean_mask=clean_mask,
                alpha_mask=alpha_mask,
                has_alpha=has_alpha,
                halo_valid_region_mask=halo_valid_region_mask,
                d0_cat_map=d0_cat_map,
                lpips_spatial_fn=lpips_spatial_fn,
                metrics_mod=metrics_mod,
                extra=extra,
            )
            del oracle_res, o_pred, o_lmap

    # 4) D_onesided diagnostic (1)
    d_pred = np.asarray(d_onesided["pred"], dtype=np.float32)
    d_lmap, d_nf = _get_or_compute_lpips(D_ONESIDED_VARIANT, d_pred)
    records[D_ONESIDED_VARIANT] = _compute_variant_record(
        meta=meta,
        variant=D_ONESIDED_VARIANT,
        role="d_onesided_diagnostic",
        pred=d_pred,
        pred_lpips_map=d_lmap,
        raw_nonfinite=d_nf,
        base_s10=base_s10,
        base_lpips_map=base_lpips_map,
        gt=gt,
        img_a=img_a,
        img_c=img_c,
        damaged_mask=damaged_mask,
        flow_miss_mask=flow_miss_mask,
        clean_mask=clean_mask,
        alpha_mask=alpha_mask,
        has_alpha=has_alpha,
        halo_valid_region_mask=halo_valid_region_mask,
        d0_cat_map=d0_cat_map,
        lpips_spatial_fn=lpips_spatial_fn,
        metrics_mod=metrics_mod,
        extra={
            "n_one_sided_px": int(d_onesided.get("n_one_sided_px", 0)),
            "n_only_a_px": int(d_onesided.get("n_only_a_px", 0)),
            "n_only_c_px": int(d_onesided.get("n_only_c_px", 0)),
        },
    )

    d0_summary = _extract_d0_sample_summary(sample_out, meta, metrics_mod)
    elapsed_sec = float(time.perf_counter() - t0)
    raft_hw_logged = sample_out.get("raft_hw_logged")
    if isinstance(raft_hw_logged, tuple):
        raft_hw_logged = [int(raft_hw_logged[0]), int(raft_hw_logged[1])]

    return {
        "triplet_id": meta["triplet_id"],
        "clip_id": meta["clip_id"],
        "records": records,
        "d0_summary": d0_summary,
        "elapsed_sec": elapsed_sec,
        "raft_hw_logged": raft_hw_logged,
    }


# --------------------------------------------------------------------------- Streaming Split Runner


def _run_split_streaming(
    split_name: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    models: Mapping[str, Any],
    data_root: Path,
    dry_run_mock: bool,
    device: str,
    run_arms_fn: Callable[..., Dict[str, Any]],
    oracle_mod: Any,
    metrics_mod: Any,
    cache_root: Path,
    fp_sha256: str,
    resume: bool,
) -> Dict[str, Any]:
    variant_records: Dict[str, List[Dict[str, Any]]] = {v: [] for v in ALL_STANDARD_VARIANTS}
    d0_summaries: List[Dict[str, Any]] = []
    per_clip_timing: List[Dict[str, Any]] = []
    cache_hits = 0
    cache_misses = 0
    raft_hw_seen: Optional[Any] = None

    split_cache_dir = cache_root / split_name
    split_cache_dir.mkdir(parents=True, exist_ok=True)
    lpips_spatial_fn = models.get("lpips_spatial_fn")

    for idx, row in enumerate(rows):
        tid = str(row.get("triplet_id", ""))
        cid = str(row.get("clip_id", ""))
        stem = _safe_cache_stem(tid, cid, idx)
        clip_cache_path = split_cache_dir / f"{stem}.json"

        clip_result: Optional[Dict[str, Any]] = None
        from_cache = False
        if resume:
            clip_result = _load_clip_cache(
                clip_cache_path,
                fp_sha256,
                expected_triplet_id=tid,
                expected_clip_id=cid,
            )
            if clip_result is not None:
                from_cache = True
                cache_hits += 1

        t_clip = time.perf_counter()
        if clip_result is None:
            cache_misses += 1
            sample_out = run_arms_fn(
                row,
                models,
                data_root=data_root,
                dry_run_mock=dry_run_mock,
            )
            try:
                clip_result = _evaluate_single_sample_v4(
                    sample_out,
                    row,
                    lpips_spatial_fn=lpips_spatial_fn,
                    oracle_mod=oracle_mod,
                    metrics_mod=metrics_mod,
                )
            finally:
                del sample_out
                _cleanup_cuda_cache_if_needed(device)
            # M2: record FULL clip time (run_arms_fn + _evaluate_single_sample_v4)
            clip_result["elapsed_sec"] = float(time.perf_counter() - t_clip)
            _save_clip_cache(
                clip_cache_path,
                fp_sha256,
                clip_result,
                triplet_id=tid,
                clip_id=cid,
            )

        wall_sec = float(time.perf_counter() - t_clip)
        elapsed_recorded = float(clip_result.get("elapsed_sec", wall_sec))
        if raft_hw_seen is None and clip_result.get("raft_hw_logged") is not None:
            raft_hw_seen = clip_result.get("raft_hw_logged")

        for vname in ALL_STANDARD_VARIANTS:
            if vname not in clip_result["records"]:
                raise ValueError(f"Varian standar '{vname}' hilang pada klip '{tid}'.")
            variant_records[vname].append(clip_result["records"][vname])

        d0_summaries.append(clip_result["d0_summary"])
        per_clip_timing.append(
            {
                "split": split_name,
                "triplet_id": tid,
                "clip_id": cid,
                "elapsed_sec": elapsed_recorded,
                "wall_sec": wall_sec,
                "from_cache": from_cache,
            }
        )

    return {
        "variant_records": variant_records,
        "d0_summaries": d0_summaries,
        "per_clip_timing": per_clip_timing,
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "raft_hw_logged": raft_hw_seen,
    }


def _load_and_validate_existing_retry48_d0_frozen(
    d0_frozen_path: Path,
    *,
    expected_manifest_sha256: str,
    rows: Sequence[Mapping[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Validate immutable retry48_d0_frozen.json on resume and extract locked artifact_sha256 map."""
    with d0_frozen_path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Struktur {d0_frozen_path.name} rusak (bukan objek JSON).")
    if str(payload.get("plan_digest_locked", "")) != PLAN_DIGEST_LOCKED:
        raise ValueError(
            f"plan_digest_locked pada {d0_frozen_path.name} tidak cocok (fail-closed): "
            f"found={payload.get('plan_digest_locked')!r} vs expected={PLAN_DIGEST_LOCKED!r}."
        )
    if str(payload.get("retry48_manifest_sha256", "")) != str(expected_manifest_sha256):
        raise ValueError(
            f"retry48_manifest_sha256 pada {d0_frozen_path.name} tidak cocok (fail-closed): "
            f"found={payload.get('retry48_manifest_sha256')!r} vs expected={expected_manifest_sha256!r}."
        )
    if int(payload.get("n_clips", -1)) != len(rows):
        raise ValueError(
            f"n_clips pada {d0_frozen_path.name} tidak cocok (fail-closed): "
            f"found={payload.get('n_clips')} vs expected={len(rows)}."
        )
    per_clip = payload.get("per_clip_d0")
    if not isinstance(per_clip, list) or len(per_clip) != len(rows):
        raise ValueError(f"per_clip_d0 pada {d0_frozen_path.name} tidak lengkap (fail-closed).")

    expected_pairs = [(str(r.get("triplet_id", "")), str(r.get("clip_id", ""))) for r in rows]
    locked_sha_by_tid: Dict[str, str] = {}
    actual_pairs: List[Tuple[str, str]] = []
    for entry in per_clip:
        if not isinstance(entry, Mapping):
            raise ValueError(f"Entri per_clip_d0 pada {d0_frozen_path.name} tidak valid.")
        tid = str(entry.get("triplet_id", "")).strip()
        cid = str(entry.get("clip_id", "")).strip()
        art_sha = str(entry.get("artifact_sha256", "")).strip()
        if not tid or not cid or not art_sha:
            raise ValueError(
                f"Entri per_clip_d0 pada {d0_frozen_path.name} kehilangan triplet_id/clip_id/artifact_sha256."
            )
        if tid in locked_sha_by_tid:
            raise ValueError(f"Duplikat triplet_id {tid!r} pada {d0_frozen_path.name}.")
        locked_sha_by_tid[tid] = art_sha
        actual_pairs.append((tid, cid))

    if actual_pairs != expected_pairs:
        raise ValueError(
            f"Daftar (triplet_id, clip_id) pada {d0_frozen_path.name} tidak cocok dengan manifest retry48 (fail-closed)."
        )
    return dict(payload), locked_sha_by_tid


def _run_retry48_phase1_d0_streaming(
    rows: Sequence[Mapping[str, Any]],
    *,
    models: Mapping[str, Any],
    data_root: Path,
    dry_run_mock: bool,
    device: str,
    phase1_d0_fn: Callable[..., Dict[str, Any]],
    save_d0_artifact_fn: Callable[[Mapping[str, Any], Path], Dict[str, Any]],
    load_d0_artifact_fn: Callable[..., Dict[str, Any]],
    metrics_mod: Any,
    cache_root: Path,
    fp_sha256: str,
    resume: bool,
    locked_d0_sha_by_tid: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """B2 Phase 1: compute & freeze D0 + .npz artifacts for all retry48 clips BEFORE Phase 2."""
    d0_cache_dir = cache_root / "retry48_d0"
    d0_cache_dir.mkdir(parents=True, exist_ok=True)
    d0_summaries: List[Dict[str, Any]] = []
    artifacts_by_tid: Dict[str, Dict[str, Any]] = {}
    phase1_elapsed_by_tid: Dict[str, float] = {}

    for idx, row in enumerate(rows):
        tid = str(row.get("triplet_id", ""))
        cid = str(row.get("clip_id", ""))
        stem = _safe_cache_stem(tid, cid, idx)
        npz_path = d0_cache_dir / f"{stem}.npz"
        meta_path = d0_cache_dir / f"{stem}.meta.json"
        locked_sha = str(locked_d0_sha_by_tid[tid]).strip() if locked_d0_sha_by_tid is not None else None

        reused = False
        if locked_sha is not None:
            # Immutable D0 mode: retry48_d0_frozen.json already exists -> NEVER regenerate or overwrite!
            if (not npz_path.is_file()) or (not meta_path.is_file()):
                raise ValueError(
                    f"Artefak Fase 1 D0 terkunci hilang saat resume (fail-closed): "
                    f"npz_exists={npz_path.is_file()}, meta_exists={meta_path.is_file()} untuk {tid!r}."
                )
            with meta_path.open("r", encoding="utf-8") as fh:
                m_payload = json.load(fh)
            if str(m_payload.get("fingerprint_sha256", "")) != fp_sha256:
                raise ValueError(f"Fingerprint cache Fase 1 D0 '{meta_path.name}' tidak cocok (fail-closed).")
            if str(m_payload.get("triplet_id", "")) != tid or str(m_payload.get("clip_id", "")) != cid:
                raise ValueError(f"Identitas cache Fase 1 D0 '{meta_path.name}' tidak cocok (fail-closed).")
            meta_sha = str(m_payload.get("artifact_sha256", "")).strip()
            if meta_sha != locked_sha:
                raise ValueError(
                    f"SHA-256 meta Fase 1 D0 '{meta_path.name}' tidak cocok dengan retry48_d0_frozen.json (fail-closed): "
                    f"meta={meta_sha[:16]!r} vs locked={locked_sha[:16]!r}."
                )
            try:
                loaded_chk = load_d0_artifact_fn(npz_path, locked_sha, tid, cid)
            except FileNotFoundError as exc:
                raise ValueError(f"Artefak .npz Fase 1 D0 terkunci hilang: {npz_path}") from exc
            del loaded_chk
            d0_summaries.append(dict(m_payload["d0_summary"]))
            artifacts_by_tid[tid] = {
                "artifact_path": str(npz_path),
                "artifact_sha256": locked_sha,
                "triplet_id": tid,
                "clip_id": cid,
            }
            phase1_elapsed_by_tid[tid] = float(m_payload.get("phase1_elapsed_sec", 0.0))
            reused = True
        elif resume and npz_path.is_file() and meta_path.is_file():
            with meta_path.open("r", encoding="utf-8") as fh:
                m_payload = json.load(fh)
            if str(m_payload.get("fingerprint_sha256", "")) != fp_sha256:
                raise ValueError(f"Fingerprint cache Fase 1 D0 '{meta_path.name}' tidak cocok (fail-closed).")
            if str(m_payload.get("triplet_id", "")) != tid or str(m_payload.get("clip_id", "")) != cid:
                raise ValueError(f"Identitas cache Fase 1 D0 '{meta_path.name}' tidak cocok (fail-closed).")
            art_sha = str(m_payload.get("artifact_sha256", ""))
            loaded_chk = load_d0_artifact_fn(npz_path, art_sha, tid, cid)
            del loaded_chk
            d0_summaries.append(dict(m_payload["d0_summary"]))
            artifacts_by_tid[tid] = {
                "artifact_path": str(npz_path),
                "artifact_sha256": art_sha,
                "triplet_id": tid,
                "clip_id": cid,
            }
            phase1_elapsed_by_tid[tid] = float(m_payload.get("phase1_elapsed_sec", 0.0))
            reused = True

        if not reused:
            t0 = time.perf_counter()
            phase1_out = phase1_d0_fn(
                row,
                models,
                data_root=data_root,
                dry_run_mock=dry_run_mock,
            )
            try:
                art_info = save_d0_artifact_fn(phase1_out, npz_path)
                meta = {
                    "triplet_id": str(phase1_out.get("triplet_id", tid)),
                    "clip_id": str(phase1_out.get("clip_id", cid)),
                    "series": str(phase1_out.get("series", row.get("Series_Group_ID", row.get("series", "")))),
                    "dev_split": str(phase1_out.get("dev_split", row.get("dev_split", "retry48"))),
                    "motion_mag_px": float(phase1_out.get("motion_mag_px", float("nan"))),
                    "motion_bucket": str(phase1_out.get("motion_bucket", "unknown")),
                    "core_flow_ref": _extract_core_flow_ref(row, phase1_out),
                }
                d0_sum = _extract_d0_sample_summary(phase1_out, meta, metrics_mod, artifact_info=art_info)
            finally:
                del phase1_out
                _cleanup_cuda_cache_if_needed(device)
            p1_sec = float(time.perf_counter() - t0)
            _atomic_write_json(
                meta_path,
                {
                    "fingerprint_sha256": fp_sha256,
                    "triplet_id": tid,
                    "clip_id": cid,
                    "artifact_path": str(art_info["artifact_path"]),
                    "artifact_sha256": str(art_info["artifact_sha256"]),
                    "phase1_elapsed_sec": p1_sec,
                    "d0_summary": d0_sum,
                },
            )
            d0_summaries.append(d0_sum)
            artifacts_by_tid[tid] = dict(art_info)
            phase1_elapsed_by_tid[tid] = p1_sec

    return {
        "d0_summaries": d0_summaries,
        "artifacts_by_tid": artifacts_by_tid,
        "phase1_elapsed_by_tid": phase1_elapsed_by_tid,
    }


def _run_retry48_phase2_from_frozen_d0_streaming(
    rows: Sequence[Mapping[str, Any]],
    *,
    artifacts_by_tid: Mapping[str, Mapping[str, Any]],
    phase1_elapsed_by_tid: Mapping[str, float],
    models: Mapping[str, Any],
    data_root: Path,
    dry_run_mock: bool,
    device: str,
    load_d0_artifact_fn: Callable[..., Dict[str, Any]],
    run_arms_from_d0_fn: Callable[..., Dict[str, Any]],
    oracle_mod: Any,
    metrics_mod: Any,
    cache_root: Path,
    fp_sha256: str,
    resume: bool,
) -> Dict[str, Any]:
    """B2 Phase 2: load frozen D0 .npz artifacts and evaluate 4 extra branches + 17 variants (0 RAFT)."""
    variant_records: Dict[str, List[Dict[str, Any]]] = {v: [] for v in ALL_STANDARD_VARIANTS}
    per_clip_timing: List[Dict[str, Any]] = []
    cache_hits = 0
    cache_misses = 0
    raft_hw_seen: Optional[Any] = None

    split_cache_dir = cache_root / "retry48"
    split_cache_dir.mkdir(parents=True, exist_ok=True)
    lpips_spatial_fn = models.get("lpips_spatial_fn")

    for idx, row in enumerate(rows):
        tid = str(row.get("triplet_id", ""))
        cid = str(row.get("clip_id", ""))
        stem = _safe_cache_stem(tid, cid, idx)
        clip_cache_path = split_cache_dir / f"{stem}.json"

        art = artifacts_by_tid[tid]
        art_sha = str(art.get("artifact_sha256", "")).strip()
        if not art_sha:
            raise ValueError(f"artifact_sha256 Fase 1 D0 kosong untuk klip {tid!r} (fail-closed).")

        clip_result: Optional[Dict[str, Any]] = None
        from_cache = False
        if resume:
            clip_result = _load_clip_cache(
                clip_cache_path,
                fp_sha256,
                expected_triplet_id=tid,
                expected_clip_id=cid,
                expected_d0_artifact_sha256=art_sha,
            )
            if clip_result is not None:
                from_cache = True
                cache_hits += 1

        t_clip = time.perf_counter()
        if clip_result is None:
            cache_misses += 1
            frozen_d0 = load_d0_artifact_fn(
                Path(art["artifact_path"]),
                art_sha,
                tid,
                cid,
            )
            try:
                sample_out = run_arms_from_d0_fn(
                    row,
                    models,
                    frozen_d0,
                    data_root=data_root,
                    dry_run_mock=dry_run_mock,
                )
                try:
                    clip_result = _evaluate_single_sample_v4(
                        sample_out,
                        row,
                        lpips_spatial_fn=lpips_spatial_fn,
                        oracle_mod=oracle_mod,
                        metrics_mod=metrics_mod,
                    )
                finally:
                    del sample_out
            finally:
                del frozen_d0
                _cleanup_cuda_cache_if_needed(device)
            p2_sec = float(time.perf_counter() - t_clip)
            clip_result["elapsed_sec"] = float(phase1_elapsed_by_tid.get(tid, 0.0) + p2_sec)
            _save_clip_cache(
                clip_cache_path,
                fp_sha256,
                clip_result,
                triplet_id=tid,
                clip_id=cid,
                d0_artifact_sha256=art_sha,
            )

        wall_sec = float(time.perf_counter() - t_clip)
        elapsed_recorded = float(clip_result.get("elapsed_sec", wall_sec))
        if raft_hw_seen is None and clip_result.get("raft_hw_logged") is not None:
            raft_hw_seen = clip_result.get("raft_hw_logged")

        for vname in ALL_STANDARD_VARIANTS:
            if vname not in clip_result["records"]:
                raise ValueError(f"Varian standar '{vname}' hilang pada klip '{tid}'.")
            variant_records[vname].append(clip_result["records"][vname])

        per_clip_timing.append(
            {
                "split": "retry48",
                "triplet_id": tid,
                "clip_id": cid,
                "elapsed_sec": elapsed_recorded,
                "wall_sec": wall_sec,
                "from_cache": from_cache,
            }
        )

    return {
        "variant_records": variant_records,
        "per_clip_timing": per_clip_timing,
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "raft_hw_logged": raft_hw_seen,
    }


def _aggregate_all_variants(
    variant_records: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    oracle_mod: Any,
    n_bootstrap: int,
    seed: int,
) -> Dict[str, Dict[str, Any]]:
    base_recs = variant_records.get("base_s10", [])
    summaries: Dict[str, Dict[str, Any]] = {}
    for vname in ALL_STANDARD_VARIANTS:
        recs = variant_records.get(vname, [])
        base_arg = None if vname == "base_s10" else base_recs
        summaries[vname] = oracle_mod.aggregate_variant_metrics_v4(
            recs,
            base_records=base_arg,
            n_bootstrap=int(n_bootstrap),
            seed=int(seed),
        )
    return summaries


def _compute_hold24_sensitivity_excl_clip_3934(
    hold24_variant_records: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    oracle_mod: Any,
    n_bootstrap: int,
    seed: int,
) -> Dict[str, Any]:
    base_all = hold24_variant_records.get("base_s10", [])
    present = any(str(r.get("clip_id", "")).strip() == "CLIP_3934" for r in base_all)
    filtered: Dict[str, List[Mapping[str, Any]]] = {
        vname: [r for r in recs if str(r.get("clip_id", "")).strip() != "CLIP_3934"]
        for vname, recs in hold24_variant_records.items()
    }
    n_excl = len(filtered.get("base_s10", []))
    summaries: Dict[str, Any] = {}
    if n_excl > 0:
        summaries = _aggregate_all_variants(filtered, oracle_mod=oracle_mod, n_bootstrap=n_bootstrap, seed=seed)
    return {
        "diagnostic_only": True,
        "excluded_clip_id": "CLIP_3934",
        "clip_3934_present": present,
        "n_clips_total": len(base_all),
        "n_clips_excl": n_excl,
        "variant_summaries": summaries,
    }


def _call_stage_a_decision_r3(
    oracle_mod: Any,
    *,
    g1_calibration_passed: bool,
    cal32_selection: Mapping[str, Any],
    eval_variant_summaries: Mapping[str, Mapping[str, Any]],
    eval_variant_records: Mapping[str, Sequence[Mapping[str, Any]]],
    is_retry48: bool,
    global_any_raw_nonfinite: bool,
    n_bootstrap: int,
    seed: int,
) -> Dict[str, Any]:
    fn = oracle_mod.evaluate_stage_a_decision
    sig_params = inspect.signature(fn).parameters
    kwargs: Dict[str, Any] = {
        "g1_calibration_passed": bool(g1_calibration_passed),
        "cal32_selection": cal32_selection,
        "eval_variant_summaries": eval_variant_summaries,
        "eval_variant_records": eval_variant_records,
        "is_retry48": bool(is_retry48),
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
    }
    if "global_any_raw_nonfinite" in sig_params:
        kwargs["global_any_raw_nonfinite"] = bool(global_any_raw_nonfinite)
    decision = dict(fn(**kwargs))
    # Belt-and-suspenders B1 enforcement: NEVER allow non-HOLD if global_any_raw_nonfinite is True
    if global_any_raw_nonfinite and decision.get("verdict") != "HOLD_UNDEFINED":
        hold_reasons = list(decision.get("hold_reasons", []))
        if "global_raw_nonfinite_detected" not in hold_reasons:
            hold_reasons.append("global_raw_nonfinite_detected")
        decision["verdict"] = "HOLD_UNDEFINED"
        decision["reason"] = "Fail-closed B1: raw NaN/Inf terdeteksi pada kandidat/split -> HOLD_UNDEFINED."
        decision["hold_reasons"] = hold_reasons
    return decision


def _flatten_per_sample_rows(
    split_variant_records: Sequence[Mapping[str, Sequence[Mapping[str, Any]]]],
) -> List[Dict[str, Any]]:
    flat: List[Dict[str, Any]] = []
    for vr in split_variant_records:
        for vname in ALL_STANDARD_VARIANTS:
            for rec in vr.get(vname, []):
                flat.append(dict(rec))
    return flat


def _compute_telemetry(per_clip_timing: Sequence[Mapping[str, Any]], total_elapsed_sec: float, device: str) -> Dict[str, Any]:
    non_cached = [float(x["elapsed_sec"]) for x in per_clip_timing if not x.get("from_cache", False)]
    all_times = [float(x["elapsed_sec"]) for x in per_clip_timing]
    ref_times = non_cached if non_cached else all_times
    mean_clip_sec = float(np.mean(ref_times)) if ref_times else 0.0
    est_full_56_min = float((mean_clip_sec * 56.0) / 60.0)
    return {
        "n_clips_processed": len(per_clip_timing),
        "n_cache_hits": sum(1 for x in per_clip_timing if x.get("from_cache", False)),
        "n_cache_misses": sum(1 for x in per_clip_timing if not x.get("from_cache", False)),
        "per_clip_elapsed_sec": list(per_clip_timing),
        "mean_clip_sec": mean_clip_sec,
        "total_elapsed_sec": float(total_elapsed_sec),
        "peak_cuda_vram_mib": _peak_cuda_vram_mib(device),
        "est_full_56_min": est_full_56_min,
    }


def _compute_core_flow_summary_from_rows(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    by_series: Dict[str, List[float]] = {}
    diag_vals: List[float] = []
    for r in rows:
        series = str(r.get("Series_Group_ID", r.get("series", ""))).strip().upper()
        ab = r.get("core_flow_p50_ab")
        bc = r.get("core_flow_p50_bc")
        try:
            cf = 0.5 * (float(ab) + float(bc))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(cf):
            continue
        by_series.setdefault(series, []).append(cf)
        if str(r.get("diag_role", "")).strip() != "good_control":
            diag_vals.append(cf)
    return {
        "by_series_median": {s: float(np.median(v)) for s, v in sorted(by_series.items()) if v},
        "diag_median": float(np.median(diag_vals)) if diag_vals else float("nan"),
    }


def _build_retry48_d0_frozen_payload(
    *,
    retry48_csv: Path,
    retry48_sha256: str,
    d0_summaries: Sequence[Mapping[str, Any]],
    core_flow_comparison: Mapping[str, Any],
) -> Dict[str, Any]:
    d0_px_totals: Dict[str, int] = {}
    d0_dmg_totals: Dict[str, int] = {}
    motion_bucket_counts: Dict[str, int] = {}
    total_damaged = 0
    total_flow_miss = 0
    total_clean = 0
    total_one_sided = 0
    any_base_nonfinite = False

    for item in d0_summaries:
        total_damaged += int(item.get("n_damaged", 0))
        total_flow_miss += int(item.get("n_flow_miss", 0))
        total_clean += int(item.get("n_clean", 0))
        total_one_sided += int(item.get("n_one_sided_px", 0))
        if item.get("base_nonfinite", False):
            any_base_nonfinite = True
        mb = str(item.get("motion_bucket", "unknown"))
        motion_bucket_counts[mb] = motion_bucket_counts.get(mb, 0) + 1
        for k, v in item.get("d0_category_px", {}).items():
            d0_px_totals[str(k)] = d0_px_totals.get(str(k), 0) + int(v)
        for k, v in item.get("d0_category_damaged", {}).items():
            d0_dmg_totals[str(k)] = d0_dmg_totals.get(str(k), 0) + int(v)

    return {
        "plan_digest_locked": PLAN_DIGEST_LOCKED,
        "frozen_before_c3_decision": True,
        "frozen_before_phase2": True,
        "retry48_manifest_path": str(retry48_csv),
        "retry48_manifest_sha256": str(retry48_sha256),
        "n_clips": len(d0_summaries),
        "any_base_nonfinite": any_base_nonfinite,
        "totals": {
            "n_damaged": total_damaged,
            "n_flow_miss": total_flow_miss,
            "n_clean": total_clean,
            "n_one_sided_px": total_one_sided,
        },
        "d0_category_px_totals": d0_px_totals,
        "d0_category_damaged_totals": d0_dmg_totals,
        "motion_bucket_counts": dict(sorted(motion_bucket_counts.items())),
        "core_flow_comparison": dict(core_flow_comparison),
        "per_clip_d0": list(d0_summaries),
    }


# --------------------------------------------------------------------------- Laporan Markdown


def _fmt(val: Any, digits: int = 4) -> str:
    if val is None or isinstance(val, bool):
        return "N/A"
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return str(val)
    if not math.isfinite(fv):
        return "NaN"
    return f"{fv:.{digits}f}"


def _fmt_pct(val: Any, digits: int = 2) -> str:
    if val is None or isinstance(val, bool):
        return "N/A"
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return str(val)
    if not math.isfinite(fv):
        return "NaN"
    return f"{fv * 100.0:.{digits}f}%"


def _render_variant_table(
    summaries: Mapping[str, Mapping[str, Any]],
    variant_order: Sequence[str],
) -> List[str]:
    lines = [
        "| Varian | Rec All Dmg | Rec CI95 | Net FM Rec | dLPIPS Clean | Line F1@1px | Temp Edge Err | Halo LPIPS (n_valid) | Non-Reg | Valid |",
        "|---|---:|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for vname in variant_order:
        s = summaries.get(vname, {})
        rec_ci = s.get("recovery_ci95", {})
        ci_str = f"[{_fmt_pct(rec_ci.get('ci95_lo'))}, {_fmt_pct(rec_ci.get('ci95_hi'))}]"
        n_hv = s.get("n_halo_valid", 0)
        n_tot = s.get("n_total_clips", 0)
        halo_str = f"{_fmt(s.get('halo_ring_8_32px_lpips'))} ({n_hv}/{n_tot})"
        non_reg = s.get("non_regression_vs_base")
        if isinstance(non_reg, Mapping):
            nr_str = "PASS" if non_reg.get("passed") else ("INVALID" if non_reg.get("any_invalid") else "FAIL")
        else:
            nr_str = "BASE"
        val_str = "OK" if s.get("decisive_valid", False) else "INVALID"
        lines.append(
            f"| `{vname}` | {_fmt_pct(s.get('recovery_all_damaged'))} | {ci_str} | "
            f"{_fmt_pct(s.get('net_flow_miss_recovery'))} | {_fmt(s.get('delta_lpips_clean'), 5)} | "
            f"{_fmt(s.get('line_f1_1px'))} | {_fmt(s.get('temporal_edge_err_vs_gt'))} | "
            f"{halo_str} | {nr_str} | {val_str} |"
        )
    return lines


def _render_rollback_table(
    summaries: Mapping[str, Mapping[str, Any]],
    variant_order: Sequence[str],
) -> List[str]:
    lines = [
        "| Varian | pass0 (1-pass) Rec / dClean | pass1 Rec / dClean | pass2 (final) Rec / dClean | Rollback Rate (Non-Base) |",
        "|---|---|---|---|---:|",
    ]
    for vname in variant_order:
        s = summaries.get(vname, {})
        p0 = s.get("pass0_diag", {}) if isinstance(s.get("pass0_diag"), Mapping) else {}
        p1 = s.get("pass1_diag", {}) if isinstance(s.get("pass1_diag"), Mapping) else {}
        rb = s.get("rollback_stats", {}) if isinstance(s.get("rollback_stats"), Mapping) else {}
        p0_str = f"{_fmt_pct(p0.get('recovery_all_damaged'))} / {_fmt(p0.get('delta_lpips_clean'), 5)}"
        p1_str = f"{_fmt_pct(p1.get('recovery_all_damaged'))} / {_fmt(p1.get('delta_lpips_clean'), 5)}"
        p2_str = f"{_fmt_pct(s.get('recovery_all_damaged'))} / {_fmt(s.get('delta_lpips_clean'), 5)}"
        rb_rate = _fmt_pct(rb.get("rollback_rate_of_nonbase"))
        lines.append(f"| `{vname}` | {p0_str} | {p1_str} | {p2_str} | {rb_rate} |")
    return lines


def render_report_markdown(summary: Mapping[str, Any]) -> str:
    lines: List[str] = []
    run_mode = str(summary.get("run_mode", "standard"))
    decision = summary.get("decision", {})
    verdict = str(decision.get("verdict", "HOLD_UNDEFINED"))
    smoke_test = bool(summary.get("smoke_test", False))

    lines.append("# Laporan WF #26 Rev 3 — Pra-Uji #1 Multi-Skala & MHSS (Tanpa Training)")
    lines.append("")
    lines.append(f"- **Plan Digest Locked:** `{summary.get('plan_digest_locked', PLAN_DIGEST_LOCKED)}`")
    lines.append(f"- **Run Mode:** `{run_mode}` (`smoke_test={smoke_test}`, `dry_run_mock={summary.get('dry_run_mock')}`)")
    lines.append(f"- **Putusan Akhir (`verdict`):** **`{verdict}`**")
    lines.append(f"- **Alasan Putusan:** {decision.get('reason', '-')}")
    lines.append(f"- **Global Raw Non-Finite:** `{summary.get('global_any_raw_nonfinite', False)}` (`corrupted_nonfinite={summary.get('corrupted_nonfinite', False)}`)")
    lines.append("")

    # G1 calibration
    g1 = summary.get("g1_calibration", {})
    lines.append("## 1. Kalibrasi Gerbang G1 Sintetis")
    lines.append(f"- `all_invariants_passed`: `{g1.get('all_invariants_passed')}`")
    lines.append("")

    # cal32 selection / fallback
    cal32_sel = summary.get("cal32_selection", {})
    lines.append("## 2. Seleksi & Pembekuan `cal32` (32 Klip, 4 Seri)")
    lines.append(f"- `valid`: `{cal32_sel.get('valid')}`")
    lines.append(
        f"- **Frozen C4:** `{cal32_sel.get('frozen_c4_variant')}` "
        f"(`c4_is_fallback={cal32_sel.get('c4_is_fallback')}`, reason: {cal32_sel.get('c4_selection_reason', '-')})"
    )
    lines.append(
        f"- **Frozen Branch B / C3:** `{cal32_sel.get('frozen_branch_b')}` -> `{cal32_sel.get('frozen_c3_key')}` "
        f"(`c3_is_fallback={cal32_sel.get('c3_is_fallback')}`, reason: {cal32_sel.get('c3_selection_reason', '-')})"
    )
    if cal32_sel.get("invalid_reasons"):
        lines.append(f"- `invalid_reasons`: `{cal32_sel.get('invalid_reasons')}`")
    lines.append("")

    cal32_sum = summary.get("cal32_variant_summaries")
    if isinstance(cal32_sum, Mapping) and cal32_sum:
        lines.append("### Ringkasan `cal32` (Non-Oracle + Oracle 17 px + D_onesided)")
        lines.extend(_render_variant_table(cal32_sum, NON_ORACLE_VARIANTS + ORACLE_B17_VARIANTS + (D_ONESIDED_VARIANT,)))
        lines.append("")

    # Primary eval split (hold24 or retry48)
    eval_split = "retry48" if run_mode == "retry48_locked" else "hold24"
    eval_sum = summary.get("eval_variant_summaries", {})
    lines.append(f"## 3. Hasil Evaluasi `{eval_split}`")
    if isinstance(eval_sum, Mapping) and eval_sum:
        lines.append("### 3a. Non-Oracle (0 GT) & Oracle 17 px (Penentu, Rev 3 Rollback 2 Putaran) + `D_onesided`")
        lines.extend(_render_variant_table(eval_sum, NON_ORACLE_VARIANTS + ORACLE_B17_VARIANTS + (D_ONESIDED_VARIANT,)))
        lines.append("")
        lines.append("### 3b. Oracle 65 px (Diagnostik Sensitivitas, Rev 3 Rollback 2 Putaran)")
        lines.extend(_render_variant_table(eval_sum, ORACLE_B65_VARIANTS))
        lines.append("")
        lines.append("### 3c. Perbandingan Rollback (`pass0` 1-pass asli vs `pass1` vs `pass2` final)")
        lines.extend(_render_rollback_table(eval_sum, ORACLE_B17_VARIANTS + ORACLE_B65_VARIANTS))
        lines.append("")

    # Sensitivity excluding CLIP_3934 (standard run)
    sens = summary.get("hold24_sensitivity_excl_CLIP_3934")
    if isinstance(sens, Mapping) and sens.get("variant_summaries"):
        lines.append("### 3d. Sensitivitas `hold24` Tanpa `CLIP_3934` (Diagnostik Non-Mengikat)")
        lines.append(
            f"- `clip_3934_present`: `{sens.get('clip_3934_present')}`, "
            f"`n_clips_excl`: `{sens.get('n_clips_excl')}/{sens.get('n_clips_total')}`"
        )
        lines.extend(_render_variant_table(sens["variant_summaries"], ("C4a", "C4b", "C2_b17", "C3_s05_b17", "C3_C4a_b17", "C3_C4b_b17", "C5_b17")))
        lines.append("")

    # Paired CI & Decision Gates
    paired_ci = decision.get("paired_ci", {})
    lines.append("## 4. Paired CI95 (`C3 - C2` & `C3 - C5`) dan Gerbang Putusan")
    if isinstance(paired_ci, Mapping) and paired_ci:
        c3_c2 = paired_ci.get("c3_minus_c2", {})
        c3_c5 = paired_ci.get("c3_minus_c5", {})
        lines.append(
            f"- `C3 - C2`: mean=`{_fmt_pct(c3_c2.get('mean'))}`, "
            f"CI95=`[{_fmt_pct(c3_c2.get('ci95_lo'))}, {_fmt_pct(c3_c2.get('ci95_hi'))}]`, "
            f"valid=`{c3_c2.get('valid')}`"
        )
        lines.append(
            f"- `C3 - C5`: mean=`{_fmt_pct(c3_c5.get('mean'))}`, "
            f"CI95=`[{_fmt_pct(c3_c5.get('ci95_lo'))}, {_fmt_pct(c3_c5.get('ci95_hi'))}]`, "
            f"valid=`{c3_c5.get('valid')}`"
        )
    gates = decision.get("priority2_c3_gates")
    if isinstance(gates, Mapping) and gates:
        lines.append(f"- Gerbang C3: `{json.dumps(_sanitize_for_json(gates), sort_keys=True)}`")
    p1 = decision.get("priority1_c4")
    if isinstance(p1, Mapping) and p1:
        lines.append(f"- Prioritas 1 C4: `{json.dumps(_sanitize_for_json(p1), sort_keys=True)}`")
    d_guid = decision.get("d_onesided_guidance")
    if isinstance(d_guid, Mapping) and d_guid:
        lines.append(f"- Diagnostik `D_onesided` (saran diagnostik non-mengikat): `{json.dumps(_sanitize_for_json(d_guid), sort_keys=True)}`")
    lines.append("")

    # Retry48 pre-lock / core_flow comparison
    r48_lock = summary.get("retry48_lock")
    if isinstance(r48_lock, Mapping) and r48_lock:
        lines.append("## 5. Manifest `retry48_locked_manifest.csv` & Perbandingan Tingkat Gerak (`core_flow`)")
        lines.append(f"- Path: `{r48_lock.get('manifest_path')}`")
        lines.append(f"- SHA-256: `{r48_lock.get('manifest_sha256')}`")
        lines.append(f"- `n_unique_clips`: `{r48_lock.get('n_unique_clips')}` (`n_with_pilot_alpha={r48_lock.get('n_with_pilot_alpha')}`)")
        cf = r48_lock.get("core_flow_summary", {})
        if isinstance(cf, Mapping) and cf:
            lines.append(f"- `core_flow_summary`: `{json.dumps(_sanitize_for_json(cf), sort_keys=True)}`")
        lines.append("")

    cf_cmp = summary.get("core_flow_comparison")
    if isinstance(cf_cmp, Mapping) and cf_cmp:
        lines.append("## 5b. Perbandingan `core_flow` Median (`retry48` vs `hold24`)")
        lines.append("| Seri | `retry48` Median | `hold24` Median |")
        lines.append("|---|---:|---:|")
        r48_med = cf_cmp.get("retry48_by_series_median", {})
        h24_med = cf_cmp.get("hold24_by_series_median", {})
        for ser in sorted(set(r48_med.keys()) | set(h24_med.keys())):
            lines.append(f"| `{ser}` | {_fmt(r48_med.get(ser), 2)} | {_fmt(h24_med.get(ser), 2)} |")
        lines.append(
            f"- `diag_median`: `retry48={_fmt(cf_cmp.get('retry48_diag_median'), 2)}` vs "
            f"`hold24={_fmt(cf_cmp.get('hold24_diag_median'), 2)}`"
        )
        lines.append("")

    # Motion bin recovery table (M1 fix: read recovery_rate first)
    c3_key = cal32_sel.get("frozen_c3_key")
    if isinstance(eval_sum, Mapping) and c3_key and c3_key in eval_sum:
        mbr = eval_sum[c3_key].get("motion_bin_recovery", {})
        if isinstance(mbr, Mapping) and mbr:
            lines.append(f"## 6. Recovery per `motion_bucket` (`{c3_key}` pada `{eval_split}`)")
            lines.append("| Motion Bucket | Recovery | n_clips / detail |")
            lines.append("|---|---:|---|")
            for mb in sorted(mbr.keys()):
                val = mbr[mb]
                if isinstance(val, Mapping):
                    rec_val = val.get("recovery_rate", val.get("recovery_all_damaged", val.get("recovery")))
                    lines.append(
                        f"| `{mb}` | {_fmt_pct(rec_val)} | "
                        f"`{json.dumps(_sanitize_for_json(val), sort_keys=True)}` |"
                    )
                else:
                    lines.append(f"| `{mb}` | {_fmt_pct(val)} | - |")
            lines.append("")

    # Telemetry
    tel = summary.get("telemetry", {})
    lines.append("## 7. Telemetri Waktu & VRAM")
    lines.append(f"- `n_clips_processed`: `{tel.get('n_clips_processed', 0)}` (cache hits: `{tel.get('n_cache_hits', 0)}`, misses: `{tel.get('n_cache_misses', 0)}`)")
    lines.append(f"- `mean_clip_sec`: `{_fmt(tel.get('mean_clip_sec'), 3)}` s")
    lines.append(f"- `total_elapsed_sec`: `{_fmt(tel.get('total_elapsed_sec'), 3)}` s")
    lines.append(f"- `peak_cuda_vram_mib`: `{_fmt(tel.get('peak_cuda_vram_mib'), 2)}` MiB")
    lines.append(f"- `est_full_56_min`: `{_fmt(tel.get('est_full_56_min'), 2)}` menit")
    lines.append("")

    # Rev 3 Limitations Disclosure (mandatory per CONTRACT_WF26_R3.md)
    lines.append("## 8. Pengungkapan Keterbatasan Amandemen Rev 3")
    lines.append(
        "- **Kalibrasi 2 putaran rollback:** batas maksimal 2 putaran rollback serentak dikalibrasi pada 5 klip nyata `cal32` (0 klip `hold24`), bukan pilihan buta."
    )
    lines.append(
        "- **Batas proksi oracle berbasis GT:** rollback serentak mengevaluasi rata-rata LPIPS seluruh blok terhadap `base_s10` tanpa memakai `clean_mask`, namun tetap memakai GT sehingga `Δclean` pada oracle `C3` cenderung mudah lolos; uji keamanan area bersih sejati tanpa GT berada pada jalur `C4` (tanpa rollback) dan Tahap B."
    )
    lines.append(
        "- **Diagnostik `D_onesided`:** ambang 15% pada `D_onesided` adalah saran diagnostik non-mengikat untuk arah cadangan (bukan bagian tabel keputusan beku)."
    )
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- Main Orchestrator


def run_precheck_v4(
    *,
    data_root: Path | str = DEFAULT_DATA_ROOT,
    manifest_csv: Optional[Path | str] = None,
    out_dir: Optional[Path | str] = None,
    train_manifest: Optional[Path | str] = None,
    pilot300_manifest: Optional[Path | str] = None,
    device: str = "cpu",
    dry_run_mock: bool = False,
    raft_hw: Tuple[int, int] = DEFAULT_RAFT_HW,
    bootstrap_b: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_SEED,
    limit_cal: int = 0,
    limit_hold: int = 0,
    resume: bool = True,
    run_retry48_locked: Optional[Path | str] = None,
    frozen_cal32_summary: Optional[Path | str] = None,
    allow_non_retry_verdict_for_test: bool = False,
    # Dependency injection hooks for fast CPU unit tests
    load_splits_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    assert_sterile_fn: Optional[Callable[..., None]] = None,
    build_models_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    run_arms_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    phase1_d0_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    save_d0_artifact_fn: Optional[Callable[[Mapping[str, Any], Path], Dict[str, Any]]] = None,
    load_d0_artifact_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    run_arms_from_d0_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    build_retry48_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    oracle_mod: Optional[Any] = None,
    metrics_mod: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run WF #26 Rev 3 Stage A (standard cal32+hold24 or 2-phase locked retry48)."""
    t_total_start = time.perf_counter()
    data_root_p = Path(data_root)
    out_dir_raw = Path(out_dir) if out_dir is not None else (data_root_p / DEFAULT_OUT_DIR_REL)
    safe_out_dir = assert_safe_output_dir(out_dir_raw, data_root=data_root_p)
    safe_out_dir.mkdir(parents=True, exist_ok=True)

    if int(bootstrap_b) < 1:
        raise ValueError(f"bootstrap_b wajib >= 1, diterima: {bootstrap_b}")
    if int(limit_cal) < 0 or int(limit_hold) < 0:
        raise ValueError(f"limit_cal dan limit_hold wajib >= 0, diterima: {limit_cal}, {limit_hold}")

    is_retry48_mode = run_retry48_locked is not None
    if is_retry48_mode and frozen_cal32_summary is None:
        raise ValueError("--run-retry48-locked wajib disertai --frozen-cal32-summary.")
    # M4: reject --limit-cal > 0 in retry48_locked mode
    if is_retry48_mode and int(limit_cal) > 0:
        raise ValueError(f"--limit-cal ({limit_cal}) tidak diizinkan pada mode --run-retry48-locked.")

    smoke_test = (int(limit_hold) > 0) if is_retry48_mode else ((int(limit_cal) > 0) or (int(limit_hold) > 0))

    # M3: lock seed=42 and bootstrap_b=2000 for official non-smoke runs
    if (not bool(dry_run_mock)) and (not smoke_test):
        if int(seed) != DEFAULT_SEED:
            raise ValueError(f"Run resmi non-smoke wajib memakai --seed {DEFAULT_SEED}, diterima: {seed}.")
        if int(bootstrap_b) != DEFAULT_BOOTSTRAP_B:
            raise ValueError(f"Run resmi non-smoke wajib memakai --bootstrap-b {DEFAULT_BOOTSTRAP_B}, diterima: {bootstrap_b}.")

    need_arms_mod = (
        build_models_fn is None
        or (not is_retry48_mode and (run_arms_fn is None or build_retry48_fn is None))
        or (
            is_retry48_mode
            and (
                phase1_d0_fn is None
                or save_d0_artifact_fn is None
                or load_d0_artifact_fn is None
                or run_arms_from_d0_fn is None
            )
        )
    )
    mods = _lazy_import_v4_modules(
        need_data=(load_splits_fn is None or assert_sterile_fn is None),
        need_metrics=(metrics_mod is None),
        need_arms=need_arms_mod,
        need_oracle=(oracle_mod is None),
    )
    data_m = mods.get("data")
    arms_m = mods.get("arms")
    metrics_m = metrics_mod if metrics_mod is not None else mods["metrics"]
    oracle_m = oracle_mod if oracle_mod is not None else mods["oracle"]

    _load_splits = load_splits_fn if load_splits_fn is not None else data_m.load_dev56_and_locked_splits
    _assert_sterile = assert_sterile_fn if assert_sterile_fn is not None else data_m.assert_sterile_dev_rows
    _build_models = build_models_fn if build_models_fn is not None else arms_m.build_precheck_v4_models
    _run_arms = run_arms_fn if run_arms_fn is not None else (arms_m.run_multiscale_arms_on_sample if arms_m is not None else None)
    _build_retry48 = (
        build_retry48_fn
        if build_retry48_fn is not None
        else (arms_m.build_and_lock_retry48_manifest if arms_m is not None else None)
    )

    _reset_cuda_peak_memory(device)
    models = _build_models(
        data_root=data_root_p,
        device=str(device),
        dry_run_mock=bool(dry_run_mock),
        raft_hw=(int(raft_hw[0]), int(raft_hw[1])),
    )
    lpips_spatial_fn = models.get("lpips_spatial_fn")

    # G1 synthetic calibration controls
    g1_calibration = metrics_m.run_g1_calibration_controls(
        lpips_spatial_fn=lpips_spatial_fn,
        seed=int(seed),
    )
    g1_passed = bool(g1_calibration.get("all_invariants_passed", False))

    cache_root = safe_out_dir / "_resume_cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    current_code_sha = _code_files_sha256()

    # ------------------------------------------------------------------ MODE A: LOCKED RETRY-48 (TRUE 2-PHASE)
    if is_retry48_mode:
        retry48_csv = Path(run_retry48_locked)  # type: ignore[arg-type]
        frozen_json_path = Path(frozen_cal32_summary)  # type: ignore[arg-type]
        if not retry48_csv.is_file():
            raise FileNotFoundError(f"Manifest retry48 terkunci tidak ditemukan: {retry48_csv}")
        if not frozen_json_path.is_file():
            raise FileNotFoundError(f"Ringkasan cal32 beku tidak ditemukan: {frozen_json_path}")

        with frozen_json_path.open("r", encoding="utf-8") as fh:
            frozen_summary = json.load(fh)

        # M3: verify plan_digest_locked & code_sha256 of frozen_cal32_summary
        if str(frozen_summary.get("plan_digest_locked", "")) != PLAN_DIGEST_LOCKED:
            raise ValueError(
                "plan_digest_locked pada frozen_cal32_summary tidak cocok (fail-closed): "
                f"found={frozen_summary.get('plan_digest_locked')!r} vs expected={PLAN_DIGEST_LOCKED!r}."
            )
        frozen_code_sha = frozen_summary.get("code_sha256")
        if not isinstance(frozen_code_sha, Mapping) or dict(frozen_code_sha) != current_code_sha:
            raise ValueError(
                "code_sha256 pada frozen_cal32_summary tidak cocok dengan kode saat ini (fail-closed)."
            )

        expected_r48_sha = str(
            frozen_summary.get("retry48_lock", {}).get("manifest_sha256")
            or frozen_summary.get("retry48_manifest_sha256")
            or ""
        )
        if not expected_r48_sha:
            raise ValueError("frozen_cal32_summary tidak memiliki retry48 manifest_sha256.")
        actual_r48_sha = _sha256_file(retry48_csv)
        if actual_r48_sha != expected_r48_sha:
            raise ValueError(
                "SHA-256 retry48_locked_manifest.csv tidak cocok dengan frozen_cal32_summary (fail-closed): "
                f"actual={actual_r48_sha} vs expected={expected_r48_sha}"
            )

        prior_verdict = str(frozen_summary.get("decision", {}).get("verdict", ""))
        if prior_verdict != "RETRY_48_ONCE" and (not allow_non_retry_verdict_for_test):
            raise ValueError(
                f"Mode --run-retry48-locked hanya diizinkan bila putusan awal == 'RETRY_48_ONCE', "
                f"ditemukan: {prior_verdict!r}."
            )

        cal32_selection = frozen_summary.get("cal32_selection")
        if not isinstance(cal32_selection, Mapping) or (not cal32_selection.get("valid", False)):
            raise ValueError("frozen_cal32_summary tidak memiliki cal32_selection yang valid.")

        with retry48_csv.open("r", encoding="utf-8-sig", newline="") as fh:
            retry48_rows = [dict(r) for r in csv.DictReader(fh)]
        if not retry48_rows:
            raise ValueError(f"Manifest retry48 kosong: {retry48_csv}")
        _assert_sterile(retry48_rows, strict_reject_g2=True)

        if not smoke_test:
            unique_cids = {str(r.get("clip_id", "")).strip() for r in retry48_rows if str(r.get("clip_id", "")).strip()}
            if len(retry48_rows) != 48 or len(unique_cids) != 48:
                raise ValueError(
                    f"Manifest retry48 wajib tepat 48 klip unik, ditemukan rows={len(retry48_rows)}, unique_cids={len(unique_cids)}."
                )
        else:
            retry48_rows = retry48_rows[: int(limit_hold)]

        fp_bundle = build_resume_fingerprint(
            manifest_sha256=actual_r48_sha,
            retry48_manifest_sha256=actual_r48_sha,
            dry_run_mock=bool(dry_run_mock),
            device=str(device),
            raft_hw=(int(raft_hw[0]), int(raft_hw[1])),
            checkpoints=models.get("checkpoints", {}),
            seed=int(seed),
            bootstrap_b=int(bootstrap_b),
            rollback_max_rounds=ORACLE_ROLLBACK_MAX_ROUNDS,
            run_mode="retry48_locked",
            code_hashes_override=current_code_sha,
        )
        _init_or_validate_resume_meta(cache_root, fp_bundle, resume=bool(resume))

        _phase1_d0 = phase1_d0_fn if phase1_d0_fn is not None else arms_m.compute_frozen_d0_phase1_on_sample
        _save_d0 = save_d0_artifact_fn if save_d0_artifact_fn is not None else arms_m.save_frozen_d0_artifact
        _load_d0 = load_d0_artifact_fn if load_d0_artifact_fn is not None else arms_m.load_frozen_d0_artifact
        _run_from_d0 = run_arms_from_d0_fn if run_arms_from_d0_fn is not None else arms_m.run_multiscale_arms_from_frozen_d0

        d0_frozen_path = safe_out_dir / "retry48_d0_frozen.json"
        existing_d0_payload: Optional[Dict[str, Any]] = None
        locked_d0_sha_by_tid: Optional[Dict[str, str]] = None
        if bool(resume) and d0_frozen_path.is_file():
            existing_d0_payload, locked_d0_sha_by_tid = _load_and_validate_existing_retry48_d0_frozen(
                d0_frozen_path,
                expected_manifest_sha256=actual_r48_sha,
                rows=retry48_rows,
            )

        # B2 FASE 1: Hitung & bekukan seluruh artefak D0 (.npz + SHA) lalu tulis retry48_d0_frozen.json SEBELUM Fase 2!
        # Jika retry48_d0_frozen.json sudah ada saat resume=True, Fase 1 terkunci ke SHA beku & TIDAK menimpa JSON beku.
        p1_res = _run_retry48_phase1_d0_streaming(
            retry48_rows,
            models=models,
            data_root=data_root_p,
            dry_run_mock=bool(dry_run_mock),
            device=str(device),
            phase1_d0_fn=_phase1_d0,
            save_d0_artifact_fn=_save_d0,
            load_d0_artifact_fn=_load_d0,
            metrics_mod=metrics_m,
            cache_root=cache_root,
            fp_sha256=fp_bundle["fingerprint_sha256"],
            resume=bool(resume),
            locked_d0_sha_by_tid=locked_d0_sha_by_tid,
        )

        prior_cf = frozen_summary.get("retry48_lock", {}).get("core_flow_summary", {})
        r48_cf_live = _compute_core_flow_summary_from_rows(retry48_rows)
        core_flow_comparison = {
            "retry48_by_series_median": prior_cf.get("retry48_by_series_median") or r48_cf_live["by_series_median"],
            "hold24_by_series_median": prior_cf.get("hold24_by_series_median", {}),
            "retry48_diag_median": prior_cf.get("retry48_diag_median", r48_cf_live["diag_median"]),
            "hold24_diag_median": prior_cf.get("hold24_diag_median", float("nan")),
        }

        if existing_d0_payload is not None:
            d0_frozen_payload = existing_d0_payload
        else:
            d0_frozen_payload = _build_retry48_d0_frozen_payload(
                retry48_csv=retry48_csv,
                retry48_sha256=actual_r48_sha,
                d0_summaries=p1_res["d0_summaries"],
                core_flow_comparison=core_flow_comparison,
            )
            _atomic_write_json(d0_frozen_path, d0_frozen_payload)

        # B2 FASE 2: Muat artefak D0 beku (.npz + verifikasi SHA) -> jalankan 4 cabang tambahan (0 RAFT!) & evaluasi 17 varian
        p2_res = _run_retry48_phase2_from_frozen_d0_streaming(
            retry48_rows,
            artifacts_by_tid=p1_res["artifacts_by_tid"],
            phase1_elapsed_by_tid=p1_res["phase1_elapsed_by_tid"],
            models=models,
            data_root=data_root_p,
            dry_run_mock=bool(dry_run_mock),
            device=str(device),
            load_d0_artifact_fn=_load_d0,
            run_arms_from_d0_fn=_run_from_d0,
            oracle_mod=oracle_m,
            metrics_mod=metrics_m,
            cache_root=cache_root,
            fp_sha256=fp_bundle["fingerprint_sha256"],
            resume=bool(resume),
        )

        eval_summaries = _aggregate_all_variants(
            p2_res["variant_records"],
            oracle_mod=oracle_m,
            n_bootstrap=int(bootstrap_b),
            seed=int(seed),
        )

        # B1: global_any_raw_nonfinite computed BEFORE decision
        global_any_raw_nonfinite = bool(
            d0_frozen_payload.get("any_base_nonfinite", False)
            or any(bool(s.get("any_raw_nonfinite", False)) for s in eval_summaries.values())
        )

        if smoke_test:
            decision: Dict[str, Any] = {
                "verdict": "SMOKE_TEST_NO_DECISION",
                "reason": f"Smoke test mode (limit_hold={limit_hold}); putusan retry48 ditahan.",
                "is_retry48": True,
                "priority1_c4": None,
                "priority2_c3_gates": {},
                "paired_ci": {},
                "hold_reasons": [],
                "d_onesided_guidance": {},
            }
        else:
            decision = _call_stage_a_decision_r3(
                oracle_m,
                g1_calibration_passed=g1_passed,
                cal32_selection=cal32_selection,
                eval_variant_summaries=eval_summaries,
                eval_variant_records=p2_res["variant_records"],
                is_retry48=True,
                global_any_raw_nonfinite=global_any_raw_nonfinite,
                n_bootstrap=int(bootstrap_b),
                seed=int(seed),
            )
            if str(decision.get("verdict")) not in RETRY48_ALLOWED_VERDICTS:
                raise RuntimeError(
                    f"Putusan ilegal pada mode retry48 terkunci: {decision.get('verdict')!r}. "
                    f"Hanya diizinkan: {sorted(RETRY48_ALLOWED_VERDICTS)}."
                )

        total_elapsed = float(time.perf_counter() - t_total_start)
        telemetry = _compute_telemetry(p2_res["per_clip_timing"], total_elapsed, device)

        any_decisive_invalid = any(not bool(s.get("decisive_valid", True)) for s in eval_summaries.values())
        corrupted_nonfinite = bool(
            global_any_raw_nonfinite
            or any_decisive_invalid
            or (decision.get("verdict") == "HOLD_UNDEFINED" and bool(decision.get("hold_reasons")))
        )

        summary: Dict[str, Any] = {
            "plan_digest_locked": PLAN_DIGEST_LOCKED,
            "code_sha256": current_code_sha,
            "run_mode": "retry48_locked",
            "smoke_test": smoke_test,
            "dry_run_mock": bool(dry_run_mock),
            "device": str(device),
            "raft_hw": [int(raft_hw[0]), int(raft_hw[1])],
            "raft_hw_logged": p2_res["raft_hw_logged"],
            "bootstrap_b": int(bootstrap_b),
            "seed": int(seed),
            "rollback_max_rounds": ORACLE_ROLLBACK_MAX_ROUNDS,
            "out_dir": str(safe_out_dir),
            "frozen_cal32_summary_path": str(frozen_json_path),
            "retry48_manifest_path": str(retry48_csv),
            "retry48_manifest_sha256": actual_r48_sha,
            "retry48_d0_frozen_path": str(d0_frozen_path),
            "resume_fingerprint_sha256": fp_bundle["fingerprint_sha256"],
            "g1_calibration": g1_calibration,
            "cal32_selection": dict(cal32_selection),
            "eval_variant_summaries": eval_summaries,
            "core_flow_comparison": core_flow_comparison,
            "decision": decision,
            "global_any_raw_nonfinite": global_any_raw_nonfinite,
            "corrupted_nonfinite": corrupted_nonfinite,
            "telemetry": telemetry,
        }

        _atomic_write_json(safe_out_dir / "precheck_v4_summary.json", summary)
        _atomic_write_csv(
            safe_out_dir / "precheck_v4_per_sample.csv",
            _flatten_per_sample_rows([p2_res["variant_records"]]),
            CSV_FIELDNAMES,
        )
        _atomic_write_text(safe_out_dir / "precheck_v4_report.md", render_report_markdown(summary))
        return summary

    # ------------------------------------------------------------------ MODE B: STANDARD (cal32 -> FREEZE -> hold24)
    manifest_path = Path(manifest_csv) if manifest_csv is not None else (data_root_p / DEFAULT_DIAG_MANIFEST_REL)
    splits = _load_splits(manifest_path, out_dir=safe_out_dir)
    cal32_all: List[Dict[str, Any]] = list(splits["cal32"])
    hold24_all: List[Dict[str, Any]] = list(splits["hold24"])
    manifest_sha256 = str(splits["manifest_sha256"])

    # Pra-kunci retry48_locked_manifest.csv SEBELUM memproses klip 1!
    train_manifest_p = Path(train_manifest) if train_manifest is not None else (data_root_p / DEFAULT_TRAIN_MANIFEST_REL)
    pilot300_manifest_p = (
        Path(pilot300_manifest) if pilot300_manifest is not None else (data_root_p / DEFAULT_PILOT300_MANIFEST_REL)
    )
    retry48_out_csv = safe_out_dir / "retry48_locked_manifest.csv"
    if _build_retry48 is None:
        raise RuntimeError("build_and_lock_retry48_manifest tidak tersedia.")
    if _run_arms is None:
        raise RuntimeError("run_multiscale_arms_on_sample tidak tersedia.")

    retry48_lock_raw = _build_retry48(
        data_root_p,
        hold24_all,
        retry48_out_csv,
        cal32_rows=cal32_all,
        train_manifest_path=train_manifest_p,
        pilot300_manifest_path=pilot300_manifest_p,
        seed=int(seed),
        expected_pilot300_count=EXPECTED_PILOT300_COUNT,
    )
    retry48_lock = {k: v for k, v in retry48_lock_raw.items() if k != "rows"}
    retry48_sha = str(retry48_lock.get("manifest_sha256", ""))

    cal32_rows = cal32_all[: int(limit_cal)] if int(limit_cal) > 0 else cal32_all
    hold24_rows = hold24_all[: int(limit_hold)] if int(limit_hold) > 0 else hold24_all

    fp_bundle = build_resume_fingerprint(
        manifest_sha256=manifest_sha256,
        retry48_manifest_sha256=retry48_sha,
        dry_run_mock=bool(dry_run_mock),
        device=str(device),
        raft_hw=(int(raft_hw[0]), int(raft_hw[1])),
        checkpoints=models.get("checkpoints", {}),
        seed=int(seed),
        bootstrap_b=int(bootstrap_b),
        rollback_max_rounds=ORACLE_ROLLBACK_MAX_ROUNDS,
        run_mode="standard",
        code_hashes_override=current_code_sha,
    )
    _init_or_validate_resume_meta(cache_root, fp_bundle, resume=bool(resume))

    # 1) Stream cal32 ONLY
    cal32_stream = _run_split_streaming(
        "cal32",
        cal32_rows,
        models=models,
        data_root=data_root_p,
        dry_run_mock=bool(dry_run_mock),
        device=str(device),
        run_arms_fn=_run_arms,
        oracle_mod=oracle_m,
        metrics_mod=metrics_m,
        cache_root=cache_root,
        fp_sha256=fp_bundle["fingerprint_sha256"],
        resume=bool(resume),
    )

    # 2) B2: Aggregate cal32 & FREEZE cal32_selection_frozen.json BEFORE touching clip 1 of hold24!
    cal32_summaries = _aggregate_all_variants(
        cal32_stream["variant_records"],
        oracle_mod=oracle_m,
        n_bootstrap=int(bootstrap_b),
        seed=int(seed),
    )
    cal32_selection = oracle_m.select_and_freeze_on_cal32(cal32_summaries)
    cal32_frozen_path = safe_out_dir / "cal32_selection_frozen.json"
    _atomic_write_json(
        cal32_frozen_path,
        {
            "plan_digest_locked": PLAN_DIGEST_LOCKED,
            "code_sha256": current_code_sha,
            "manifest_sha256": manifest_sha256,
            "frozen_before_hold24": True,
            "cal32_selection": cal32_selection,
        },
    )

    # 3) Stream hold24 ONLY AFTER cal32_selection_frozen.json is on disk
    hold24_stream = _run_split_streaming(
        "hold24",
        hold24_rows,
        models=models,
        data_root=data_root_p,
        dry_run_mock=bool(dry_run_mock),
        device=str(device),
        run_arms_fn=_run_arms,
        oracle_mod=oracle_m,
        metrics_mod=metrics_m,
        cache_root=cache_root,
        fp_sha256=fp_bundle["fingerprint_sha256"],
        resume=bool(resume),
    )

    hold24_summaries = _aggregate_all_variants(
        hold24_stream["variant_records"],
        oracle_mod=oracle_m,
        n_bootstrap=int(bootstrap_b),
        seed=int(seed),
    )
    hold24_sens_excl_3934 = _compute_hold24_sensitivity_excl_clip_3934(
        hold24_stream["variant_records"],
        oracle_mod=oracle_m,
        n_bootstrap=int(bootstrap_b),
        seed=int(seed),
    )

    # B1: global_any_raw_nonfinite across ALL variants of cal32 & hold24 BEFORE decision
    global_any_raw_nonfinite = any(
        bool(s.get("any_raw_nonfinite", False))
        for s in list(cal32_summaries.values()) + list(hold24_summaries.values())
    )

    if smoke_test:
        decision = {
            "verdict": "SMOKE_TEST_NO_DECISION",
            "reason": f"Smoke test mode (limit_cal={limit_cal}, limit_hold={limit_hold}); putusan resmi ditahan.",
            "is_retry48": False,
            "priority1_c4": None,
            "priority2_c3_gates": {},
            "paired_ci": {},
            "hold_reasons": [],
            "d_onesided_guidance": {},
        }
    else:
        decision = _call_stage_a_decision_r3(
            oracle_m,
            g1_calibration_passed=g1_passed,
            cal32_selection=cal32_selection,
            eval_variant_summaries=hold24_summaries,
            eval_variant_records=hold24_stream["variant_records"],
            is_retry48=False,
            global_any_raw_nonfinite=global_any_raw_nonfinite,
            n_bootstrap=int(bootstrap_b),
            seed=int(seed),
        )

    total_elapsed = float(time.perf_counter() - t_total_start)
    all_timing = cal32_stream["per_clip_timing"] + hold24_stream["per_clip_timing"]
    telemetry = _compute_telemetry(all_timing, total_elapsed, device)

    any_decisive_invalid = any(
        not bool(s.get("decisive_valid", True))
        for s in list(cal32_summaries.values()) + list(hold24_summaries.values())
    )
    corrupted_nonfinite = bool(
        global_any_raw_nonfinite
        or any_decisive_invalid
        or (not cal32_selection.get("valid", False))
        or (decision.get("verdict") == "HOLD_UNDEFINED" and bool(decision.get("hold_reasons")))
    )

    summary = {
        "plan_digest_locked": PLAN_DIGEST_LOCKED,
        "code_sha256": current_code_sha,
        "run_mode": "standard",
        "smoke_test": smoke_test,
        "dry_run_mock": bool(dry_run_mock),
        "device": str(device),
        "raft_hw": [int(raft_hw[0]), int(raft_hw[1])],
        "raft_hw_logged": cal32_stream["raft_hw_logged"] or hold24_stream["raft_hw_logged"],
        "bootstrap_b": int(bootstrap_b),
        "seed": int(seed),
        "rollback_max_rounds": ORACLE_ROLLBACK_MAX_ROUNDS,
        "manifest_csv": str(manifest_path),
        "manifest_sha256": manifest_sha256,
        "out_dir": str(safe_out_dir),
        "cal32_selection_frozen_path": str(cal32_frozen_path),
        "resume_fingerprint_sha256": fp_bundle["fingerprint_sha256"],
        "retry48_lock": retry48_lock,
        "retry48_manifest_path": retry48_lock.get("manifest_path"),
        "retry48_manifest_sha256": retry48_sha,
        "g1_calibration": g1_calibration,
        "cal32_selection": cal32_selection,
        "cal32_variant_summaries": cal32_summaries,
        "eval_variant_summaries": hold24_summaries,
        "hold24_variant_summaries": hold24_summaries,
        "hold24_sensitivity_excl_CLIP_3934": hold24_sens_excl_3934,
        "decision": decision,
        "global_any_raw_nonfinite": global_any_raw_nonfinite,
        "corrupted_nonfinite": corrupted_nonfinite,
        "telemetry": telemetry,
    }

    _atomic_write_json(safe_out_dir / "precheck_v4_summary.json", summary)
    _atomic_write_csv(
        safe_out_dir / "precheck_v4_per_sample.csv",
        _flatten_per_sample_rows([cal32_stream["variant_records"], hold24_stream["variant_records"]]),
        CSV_FIELDNAMES,
    )
    _atomic_write_text(safe_out_dir / "precheck_v4_report.md", render_report_markdown(summary))
    return summary


# --------------------------------------------------------------------------- CLI


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="WF #26 Rev 3 — Pra-Uji #1 Multi-Skala & MHSS (Tanpa Training)"
    )
    parser.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--manifest-csv", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--train-manifest", type=str, default=None)
    parser.add_argument("--pilot300-manifest", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dry-run-mock", action="store_true")
    parser.add_argument("--raft-h", type=int, default=DEFAULT_RAFT_HW[0])
    parser.add_argument("--raft-w", type=int, default=DEFAULT_RAFT_HW[1])
    parser.add_argument("--bootstrap-b", type=int, default=DEFAULT_BOOTSTRAP_B)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--limit-cal", type=int, default=0)
    parser.add_argument("--limit-hold", type=int, default=0)
    parser.add_argument("--resume", dest="resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--run-retry48-locked", type=str, default=None)
    parser.add_argument("--frozen-cal32-summary", type=str, default=None)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    summary = run_precheck_v4(
        data_root=args.data_root,
        manifest_csv=args.manifest_csv,
        out_dir=args.out_dir,
        train_manifest=args.train_manifest,
        pilot300_manifest=args.pilot300_manifest,
        device=args.device,
        dry_run_mock=bool(args.dry_run_mock),
        raft_hw=(int(args.raft_h), int(args.raft_w)),
        bootstrap_b=int(args.bootstrap_b),
        seed=int(args.seed),
        limit_cal=int(args.limit_cal),
        limit_hold=int(args.limit_hold),
        resume=bool(args.resume),
        run_retry48_locked=args.run_retry48_locked,
        frozen_cal32_summary=args.frozen_cal32_summary,
    )
    print(
        json.dumps(
            {
                "verdict": summary["decision"]["verdict"],
                "out_dir": summary["out_dir"],
                "run_mode": summary["run_mode"],
                "smoke_test": summary["smoke_test"],
                "global_any_raw_nonfinite": summary["global_any_raw_nonfinite"],
                "corrupted_nonfinite": summary["corrupted_nonfinite"],
                "mean_clip_sec": summary["telemetry"]["mean_clip_sec"],
                "est_full_56_min": summary["telemetry"]["est_full_56_min"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
