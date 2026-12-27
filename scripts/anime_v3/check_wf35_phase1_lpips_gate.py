"""WF #35 Paket D (#478) — Offline Read-Only Phase-1 LPIPS Exit Gate Checker.

Memverifikasi `phase1_holdout_manifest.json` secara fail-closed (SHA-256 kanonik,
rekonstruksi deterministik `AnimeV3FullframeCropDataset` + `build_stratified_mixed_crop_schedule`,
0 dekode `dev_unseen`, validasi metadata checkpoint, inferensi EMA deterministik, dan
ambang `mean_g_ref_cln_eval_ln <= 0.15` & `auc_ref_dmg_vs_cln_eln >= 0.90`).

Invariants:
- torch_on_import == False & lpips lazy import
- 0 AST assert statements
- 0 dev_unseen / hold24 / val / test access (`dev_unseen_frames_decoded == 0`)
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.anime_v3.splits_and_teacher import (  # noqa: E402
    FORBIDDEN_EVAL_SERIES,
    FORBIDDEN_SPLIT_NAMES,
    PINNED_FLOWNET_SHA256,
    PINNED_RAFT_SHA256,
    DEV_UNSEEN_SERIES,
    load_and_verify_prebuilt_wf30_splits,
    verify_teacher_shards_manifest,
)

GATE_SCHEMA_VERSION: str = "wf35_phase1_lpips_gate_v1"
MANIFEST_SCHEMA_VERSION: str = "wf35_phase1_holdout_manifest_v1"
ALLOWED_G1_SERIES: frozenset[str] = frozenset({"DEMON_SLAYER"})
FORBIDDEN_SERIES_ALL: frozenset[str] = (
    frozenset(str(s).strip().upper() for s in DEV_UNSEEN_SERIES)
    | frozenset(str(s).strip().upper() for s in FORBIDDEN_EVAL_SERIES)
    | frozenset({"JUJUTSU_KAISEN"})
)
FORBIDDEN_TOKENS: tuple[str, ...] = tuple(
    sorted(
        {
            "dev_unseen",
            "hold24",
            "holdout_g2",
            "val_1080p",
            "val_v3",
            "test_1080p",
            "test_v3",
            "akudama",
            "katsugeki",
            "naruto",
            "solo_leveling",
            "wind_breaker",
            "fate_group",
            "god_of_high_school",
            "vivy",
        }
        | {str(s).lower() for s in FORBIDDEN_SPLIT_NAMES}
    )
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def get_script_sha256() -> str:
    """Return lowercase SHA-256 hex digest of this checker script file on disk."""
    return _sha256_file(Path(__file__).resolve())


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=False, allow_nan=False)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{p.stem}_", suffix=".tmp", dir=str(p.parent))
    tmp_p = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_p), str(p))
    finally:
        if tmp_p.exists():
            try:
                tmp_p.unlink()
            except OSError:
                pass


def compute_canonical_manifest_sha256(manifest: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 of manifest payload excluding `manifest_sha256`."""
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest().lower()


def _assert_no_forbidden_tokens(value: Any, *, context: str) -> None:
    s = str(value or "").strip().lower()
    if not s:
        return
    for tok in FORBIDDEN_TOKENS:
        if tok in s:
            raise ValueError(f"Token split/seri terlarang ({tok!r}) terdeteksi di {context}: {value!r}")


def _validate_g1_series_value(series_val: Any, *, context: str) -> None:
    s = str(series_val or "").strip().upper()
    if not s:
        raise ValueError(
            f"Seri kosong/tidak valid di {context}: wajib {sorted(ALLOWED_G1_SERIES)} (hanya DEMON_SLAYER diizinkan)."
        )
    if s in FORBIDDEN_SERIES_ALL or (s not in ALLOWED_G1_SERIES):
        raise ValueError(
            f"Seri ditolak di {context}: {s!r} bukan {sorted(ALLOWED_G1_SERIES)} (hanya DEMON_SLAYER diizinkan)."
        )


def _validate_manifest_sterility(manifest: Mapping[str, Any]) -> None:
    for hdr_key in ("holdout_mode", "h2_holdout_slice", "series", "Series_Group_ID", "split"):
        if hdr_key in manifest and manifest[hdr_key] is not None:
            _assert_no_forbidden_tokens(manifest[hdr_key], context=f"manifest.{hdr_key}")
            if hdr_key in ("series", "Series_Group_ID"):
                _validate_g1_series_value(manifest[hdr_key], context=f"manifest.{hdr_key}")

    rows = manifest.get("rows")
    if not isinstance(rows, list) or len(rows) == 0:
        raise ValueError("Manifest phase1_holdout_manifest wajib memiliki daftar 'rows' non-kosong.")
    raw_n = manifest.get("n_rows")
    if raw_n is not None and (isinstance(raw_n, bool) or int(raw_n) != len(rows)):
        raise ValueError(f"n_rows ({raw_n!r}) tidak cocok dengan len(rows) ({len(rows)}).")

    for i, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"Entri manifest rows[{i}] bukan mapping.")
        tid = str(row.get("triplet_id") or "").strip()
        cid = str(row.get("clip_id") or "").strip()
        if not tid:
            raise ValueError(f"Entri manifest rows[{i}] kehilangan triplet_id.")
        _assert_no_forbidden_tokens(tid, context=f"rows[{i}].triplet_id")
        _assert_no_forbidden_tokens(cid, context=f"rows[{i}].clip_id")
        for s_key in ("Series_Group_ID", "Series_ID", "series", "split"):
            if s_key in row and row[s_key] is not None:
                _assert_no_forbidden_tokens(row[s_key], context=f"rows[{i}].{s_key}")
                if s_key != "split":
                    _validate_g1_series_value(row[s_key], context=f"rows[{i}].{s_key}")
        ibox = row.get("inner_box")
        if (not isinstance(ibox, Sequence)) or isinstance(ibox, (str, bytes)) or len(ibox) != 4:
            raise ValueError(f"Entri rows[{i}].inner_box wajib list 4 int [x0, y0, h, w], diterima: {ibox!r}")


def load_and_verify_phase1_holdout_manifest(manifest_json: Path | str) -> Dict[str, Any]:
    """Load `phase1_holdout_manifest.json` and verify schema, canonical SHA-256, & G1 DS sterility."""
    p = Path(manifest_json)
    if not p.is_file():
        raise FileNotFoundError(f"Manifest holdout Phase 1 tidak ditemukan: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Format manifest tidak valid (bukan objek JSON): {p}")
    if str(raw.get("schema_version", "")) != MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"schema_version manifest tidak cocok: {raw.get('schema_version')!r} != {MANIFEST_SCHEMA_VERSION!r}"
        )
    got_sha = str(raw.get("manifest_sha256") or "").strip().lower()
    exp_sha = compute_canonical_manifest_sha256(raw)
    if (not got_sha) or got_sha != exp_sha:
        raise ValueError(f"Canonical manifest_sha256 mismatch pada {p}: got={got_sha!r}, expected={exp_sha!r}")
    _validate_manifest_sterility(raw)
    return dict(raw)


def _extract_v3_clean_mask_cfg(meta: Mapping[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    from scripts.anime_v3 import clean_mask_v2 as _cmv2

    recipe = meta.get("recipe_config") if isinstance(meta.get("recipe_config"), Mapping) else {}
    loss_cfg = meta.get("loss_config") if isinstance(meta.get("loss_config"), Mapping) else {}
    sig = meta.get("signature") if isinstance(meta.get("signature"), Mapping) else {}

    def _pick(key: str, default: Any) -> Any:
        for src in (recipe, loss_cfg, sig, meta):
            if key in src and src[key] is not None:
                return src[key]
        return default

    lbl_ver = str(_pick("clean_label_version", "v2")).strip().lower()
    v3_active = lbl_ver == "v3"
    cfg = {
        "sigma": float(_pick("clean_v2_sigma", 2.5)),
        "tau": float(_pick("clean_v2_tau", 0.90)),
        "use_dark_ridge": bool(_pick("use_dark_ridge_lines", True)),
        "v3_sigma_fine": float(_pick("clean_v3_sigma_fine", 2.5)),
        "v3_sigma_coarse": float(_pick("clean_v3_sigma_coarse", 6.0)),
        "v3_sigma_l1": float(_pick("clean_v3_sigma_l1", 3.0)),
        "v3_tau_dmg": float(_pick("clean_v3_tau_dmg", 0.75)),
        "v3_tau_clean": float(_pick("clean_v3_tau_clean", 0.90)),
        "v3_l1_clean_max": float(_pick("clean_v3_l1_clean_max", 0.03)),
        "v3_l1_dmg_min": float(_pick("clean_v3_l1_dmg_min", float(_cmv2.DEFAULT_CLEAN_V3_L1_DMG_MIN))),
    }
    return v3_active, cfg


def _require_matching_int(meta: Mapping[str, Any], manifest: Mapping[str, Any], key: str, ckpt_path: Path) -> None:
    mv = meta.get(key)
    fv = manifest.get(key)
    if mv is None or fv is None or isinstance(mv, bool) or isinstance(fv, bool):
        raise ValueError(
            f"Checkpoint/manifest kehilangan field int {key!r}: meta={mv!r}, manifest={fv!r} ({ckpt_path})."
        )
    if int(mv) != int(fv):
        raise ValueError(
            f"Metadata mismatch {key!r}: checkpoint={int(mv)} != manifest={int(fv)} ({ckpt_path})."
        )


def _pick_str_from_sources(sources: Sequence[Mapping[str, Any]], key: str) -> str:
    for src in sources:
        if key in src and src[key] is not None:
            return str(src[key]).strip()
    return ""


def _require_matching_str(
    manifest: Mapping[str, Any],
    key: str,
    ckpt_val: str,
    ckpt_path: Path,
    *,
    case_insensitive: bool = False,
) -> None:
    if (key not in manifest) or (manifest[key] is None):
        return
    man_val = str(manifest[key]).strip()
    cmp_man = man_val.lower() if case_insensitive else man_val
    cmp_ckpt = ckpt_val.strip().lower() if case_insensitive else ckpt_val.strip()
    if (not cmp_man) or (not cmp_ckpt) or (cmp_ckpt != cmp_man):
        raise ValueError(
            f"Metadata mismatch {key!r}: checkpoint={ckpt_val!r} != manifest={man_val!r} ({ckpt_path})."
        )


def load_and_verify_gate_checkpoint_metadata(
    ckpt_path: Path | str,
    *,
    manifest: Optional[Mapping[str, Any]] = None,
    require_wf35_fresh: bool = False,
) -> Tuple[str, Dict[str, Any]]:
    """Load checkpoint metadata via `weights_only=True` and enforce EMA, exit-gate, non-autostop, & manifest parity."""
    import torch

    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint tidak ditemukan: {p}")
    ckpt_sha = _sha256_file(p)
    raw = torch.load(str(p), map_location="cpu", weights_only=True)
    if not isinstance(raw, Mapping):
        raise ValueError(f"Checkpoint tidak valid (bukan mapping): {p}")
    ema_sd = raw.get("ema_state_dict")
    if not isinstance(ema_sd, Mapping) or len(ema_sd) == 0:
        raise ValueError(f"Checkpoint ditolak: wajib memiliki ema_state_dict non-kosong ({p}).")
    meta = raw.get("metadata")
    if not isinstance(meta, Mapping):
        raise ValueError(f"Checkpoint kehilangan dict metadata: {p}")
    if meta.get("auto_stopped") is not False:
        raise ValueError(f"Checkpoint ditolak: metadata.auto_stopped={meta.get('auto_stopped')!r} wajib False ({p}).")
    if meta.get("phase1_exit_gate_passed") is not True:
        raise ValueError(
            f"Checkpoint ditolak: metadata.phase1_exit_gate_passed={meta.get('phase1_exit_gate_passed')!r} wajib True ({p})."
        )

    recipe = meta.get("recipe_config") if isinstance(meta.get("recipe_config"), Mapping) else {}
    loss_cfg = meta.get("loss_config") if isinstance(meta.get("loss_config"), Mapping) else {}
    sig = meta.get("signature") if isinstance(meta.get("signature"), Mapping) else {}
    ckpt_clean_label_ver = _pick_str_from_sources((recipe, loss_cfg, sig, meta), "clean_label_version")
    ckpt_slice = _pick_str_from_sources((sig,), "h2_holdout_slice")

    if manifest is not None:
        for int_key in ("step", "crop_size", "context_margin"):
            _require_matching_int(meta, manifest, int_key, p)
        meta_cm = str(meta.get("context_mode") or "").strip().lower()
        man_cm = str(manifest.get("context_mode") or "").strip().lower()
        if (not meta_cm) or (not man_cm) or (meta_cm != man_cm):
            raise ValueError(f"Metadata mismatch 'context_mode': checkpoint={meta_cm!r} != manifest={man_cm!r} ({p}).")
        if ("seed" in manifest) and (manifest["seed"] is not None):
            man_seed = manifest["seed"]
            sig_seed = sig.get("seed") if isinstance(sig, Mapping) else None
            if isinstance(man_seed, bool) or sig_seed is None or isinstance(sig_seed, bool):
                raise ValueError(
                    f"Seed holdout tidak valid/hilang: signature.seed={sig_seed!r}, manifest.seed={man_seed!r} ({p})."
                )
            if int(sig_seed) + 999 != int(man_seed):
                raise ValueError(
                    f"Seed holdout mismatch: signature.seed + 999 ({int(sig_seed) + 999}) != manifest.seed ({int(man_seed)}) ({p})."
                )
        elif ("seed" in sig) and (sig["seed"] is not None):
            raise ValueError(
                f"Seed holdout tidak cocok: signature.seed={sig['seed']!r} ada namun manifest.seed hilang ({p})."
            )

        _require_matching_str(manifest, "mode", str(meta.get("mode") or ""), p, case_insensitive=False)
        _require_matching_str(manifest, "arm", str(meta.get("arm") or ""), p, case_insensitive=False)
        _require_matching_str(manifest, "wf_version", str(meta.get("wf_version") or ""), p, case_insensitive=True)
        _require_matching_str(manifest, "clean_label_version", ckpt_clean_label_ver, p, case_insensitive=True)
        if ("h2_holdout_slice" in manifest) and (manifest["h2_holdout_slice"] is not None):
            man_slice = str(manifest["h2_holdout_slice"]).strip().lower()
            if not man_slice:
                raise ValueError(f"Manifest h2_holdout_slice kosong/tidak valid ({p}).")
            if ("h2_holdout_slice" in sig) and (sig["h2_holdout_slice"] is not None):
                sig_slice = str(sig["h2_holdout_slice"]).strip().lower()
                if (not sig_slice) or (sig_slice != man_slice):
                    raise ValueError(
                        f"Metadata mismatch 'h2_holdout_slice': signature={sig_slice!r} != manifest={man_slice!r} ({p})."
                    )

    if require_wf35_fresh:
        if manifest is None:
            raise ValueError(f"require_wf35_fresh=True mewajibkan manifest eksplisit ({p}).")
        man_wf = str(manifest.get("wf_version") or "").strip().lower()
        man_clv = str(manifest.get("clean_label_version") or "").strip().lower()
        man_slice = str(manifest.get("h2_holdout_slice") or "").strip().lower()
        man_mode = str(manifest.get("mode") or "").strip()
        man_arm = str(manifest.get("arm") or "").strip()
        ckpt_wf = str(meta.get("wf_version") or "").strip().lower()
        ckpt_mode = str(meta.get("mode") or "").strip()
        ckpt_arm = str(meta.get("arm") or "").strip()
        allowed_wf = {"wf35", "wf36"}
        if man_wf not in allowed_wf or ckpt_wf not in allowed_wf or man_wf != ckpt_wf:
            raise ValueError(f"require_wf35_fresh menolak wf_version: manifest={man_wf!r}, ckpt={ckpt_wf!r} ({p}).")
        if man_clv != "v3" or ckpt_clean_label_ver.lower() != "v3":
            raise ValueError(
                f"require_wf35_fresh menolak clean_label_version: manifest={man_clv!r}, ckpt={ckpt_clean_label_ver!r} ({p})."
            )
        if man_slice != "fresh" or ckpt_slice.lower() != "fresh":
            raise ValueError(
                f"require_wf35_fresh menolak h2_holdout_slice: manifest={man_slice!r}, signature={ckpt_slice!r} ({p})."
            )
        if not man_mode or not ckpt_mode or man_mode != ckpt_mode:
            raise ValueError(f"require_wf35_fresh menolak mode (#814): manifest={man_mode!r}, ckpt={ckpt_mode!r} ({p}).")
        if not man_arm or not ckpt_arm or man_arm != ckpt_arm:
            raise ValueError(f"require_wf35_fresh menolak arm (#814): manifest={man_arm!r}, ckpt={ckpt_arm!r} ({p}).")

    return ckpt_sha, dict(meta)


def _resolve_existing_dir(
    explicit: Optional[Path | str],
    candidates: Sequence[Path],
    *,
    required_file: Optional[str] = None,
    label: str,
) -> Path:
    if explicit is not None:
        ep = Path(explicit)
        if not ep.exists():
            raise FileNotFoundError(f"Direktori {label} eksplisit tidak ditemukan: {ep}")
        return ep
    for cand in candidates:
        if cand.is_dir():
            if required_file is None or (cand / required_file).is_file():
                return cand
    for cand in candidates:
        if cand.is_dir():
            return cand
    raise FileNotFoundError(
        f"Direktori {label} tidak ditemukan; dicoba: {[str(c) for c in candidates]}"
    )


def _normalize_crop_mode(raw_cm: Any) -> str:
    val = str(raw_cm or "").strip().lower()
    if val in ("random", "rand", "random_crop"):
        return "random"
    if val in ("damage", "damaged", "damage_centered", "default", ""):
        return "damage"
    return val


def _extract_v3_ignore_eval_line(
    pred_base_hwc: np.ndarray,
    gt_hwc: np.ndarray,
    eval_line: np.ndarray,
    v3_cfg: Mapping[str, Any],
    *,
    v3_active: bool = True,
) -> Optional[np.ndarray]:
    if not v3_active:
        return None
    from scripts.anime_v3.clean_mask_v2 import compute_clean_mask_v2_numpy

    p_bchw = np.ascontiguousarray(pred_base_hwc.transpose(2, 0, 1)[None, ...], dtype=np.float32)
    g_bchw = np.ascontiguousarray(gt_hwc.transpose(2, 0, 1)[None, ...], dtype=np.float32)
    res_v3 = compute_clean_mask_v2_numpy(
        p_bchw,
        g_bchw,
        sigma=float(v3_cfg["sigma"]),
        tau=float(v3_cfg["tau"]),
        use_dark_ridge=bool(v3_cfg["use_dark_ridge"]),
        label_version="v3",
        v3_sigma_fine=float(v3_cfg["v3_sigma_fine"]),
        v3_sigma_coarse=float(v3_cfg["v3_sigma_coarse"]),
        v3_sigma_l1=float(v3_cfg["v3_sigma_l1"]),
        v3_tau_dmg=float(v3_cfg["v3_tau_dmg"]),
        v3_tau_clean=float(v3_cfg["v3_tau_clean"]),
        v3_l1_clean_max=float(v3_cfg["v3_l1_clean_max"]),
        v3_l1_dmg_min=float(v3_cfg["v3_l1_dmg_min"]),
    )
    if "ignore_eval_line_v3" in res_v3:
        arr = np.asarray(res_v3["ignore_eval_line_v3"], dtype=np.float32)
        while arr.ndim > 2:
            arr = arr[0]
        return arr > 0.5
    if "ignore_mask_v3" in res_v3:
        arr = np.asarray(res_v3["ignore_mask_v3"], dtype=np.float32)
        while arr.ndim > 2:
            arr = arr[0]
        return (arr > 0.5) & eval_line
    return None


def _evaluate_sample_gate_arrays(
    *,
    pred_base_hwc: np.ndarray,
    gt_hwc: np.ndarray,
    gate_2d: np.ndarray,
    lpips_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]],
    lpips_override: Optional[np.ndarray],
    v3_active: bool,
    v3_cfg: Mapping[str, Any],
    ign_override: Optional[np.ndarray],
    dmg_scores: List[np.ndarray],
    cln_eval_ln_scores: List[np.ndarray],
    ign_eval_ln_scores: List[np.ndarray],
) -> bool:
    from scripts.precheck_v3.metrics_g1_v3 import _extract_anime_line_mask, compute_spatial_lpips_map
    from scripts.precheck_v3.data_and_models import DAMAGED_LPIPS_THRESH

    hw = (int(gt_hwc.shape[0]), int(gt_hwc.shape[1]))
    g_arr = np.asarray(gate_2d, dtype=np.float32)
    if g_arr.shape != hw:
        raise ValueError(f"Dimensi gate_prob {g_arr.shape} tidak cocok dengan gt {hw}.")

    if lpips_override is not None:
        base_lp = np.asarray(lpips_override, dtype=np.float32)
        if base_lp.shape != hw:
            raise ValueError(f"Dimensi lpips_map {base_lp.shape} tidak cocok dengan gt {hw}.")
    else:
        base_lp = np.asarray(
            compute_spatial_lpips_map(pred_base_hwc, gt_hwc, lpips_spatial_fn=lpips_fn),
            dtype=np.float32,
        )

    if (not bool(np.all(np.isfinite(base_lp)))) or (not bool(np.all(np.isfinite(g_arr)))):
        return False

    ref_dmg = base_lp >= float(DAMAGED_LPIPS_THRESH)
    eval_line = _extract_anime_line_mask(gt_hwc)
    ref_cln_eval_ln = eval_line & (~ref_dmg)

    if np.any(ref_dmg):
        dmg_scores.append(g_arr[ref_dmg].astype(np.float32, copy=False))
    if np.any(ref_cln_eval_ln):
        cln_eval_ln_scores.append(g_arr[ref_cln_eval_ln].astype(np.float32, copy=False))

    if v3_active:
        ign_mask: Optional[np.ndarray] = None
        if ign_override is not None:
            ign_mask = np.asarray(ign_override, dtype=bool)
            if ign_mask.shape != hw:
                raise ValueError(f"Dimensi ignore_eval_line_v3 {ign_mask.shape} tidak cocok dengan gt {hw}.")
        else:
            ign_mask = _extract_v3_ignore_eval_line(pred_base_hwc, gt_hwc, eval_line, v3_cfg, v3_active=v3_active)
        if ign_mask is not None and np.any(ign_mask):
            ign_eval_ln_scores.append(g_arr[ign_mask].astype(np.float32, copy=False))
    return True


def verify_wf35_phase1_lpips_gate(
    manifest_json: Path | str,
    ckpt_path: Path | str,
    data_root: Path | str,
    out_json: Path | str,
    *,
    device: str = "cuda",
    max_ref_cln_eval_ln: float = 0.15,
    min_auc_ref: float = 0.90,
    dry_run_mock: bool = False,
    mock_samples: Optional[Sequence[Mapping[str, Any]]] = None,
    splits_dir: Optional[Path | str] = None,
    train_fullframe_dir: Optional[Path | str] = None,
    teacher_shards_dir: Optional[Path | str] = None,
    lpips_spatial_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    require_wf35_fresh: bool = False,
) -> Dict[str, Any]:
    """Verify Phase-1 Exit Gate under full spatial LPIPS reference (`0` dev_unseen, fail-closed)."""
    from scripts.precheck_v3.data_and_models import DAMAGED_LPIPS_THRESH
    from scripts.train_ifnet_anime_v3 import compute_binary_roc_auc

    man_p = Path(manifest_json)
    ckpt_p = Path(ckpt_path)
    root_p = Path(data_root)
    out_p = Path(out_json)

    manifest = load_and_verify_phase1_holdout_manifest(man_p)
    rows: List[Mapping[str, Any]] = list(manifest["rows"])
    manifest_sha = str(manifest["manifest_sha256"]).strip().lower()
    ckpt_sha, ckpt_meta = load_and_verify_gate_checkpoint_metadata(
        ckpt_p,
        manifest=manifest,
        require_wf35_fresh=bool(require_wf35_fresh),
    )
    v3_active, v3_cfg = _extract_v3_clean_mask_cfg(ckpt_meta)
    is_auto_synthetic = bool(dry_run_mock and (mock_samples is None))

    dmg_scores: List[np.ndarray] = []
    cln_eval_ln_scores: List[np.ndarray] = []
    ign_eval_ln_scores: List[np.ndarray] = []
    all_samples_finite = True

    if dry_run_mock:
        eff_mock = list(mock_samples) if mock_samples is not None else []
        by_mock_tid: Dict[str, Mapping[str, Any]] = {}
        for item in eff_mock:
            mtid = str(item.get("triplet_id") or "").strip()
            if mtid:
                by_mock_tid[mtid] = item
        for idx, row in enumerate(rows):
            tid = str(row["triplet_id"]).strip()
            sample_m = by_mock_tid.get(tid) if tid in by_mock_tid else (eff_mock[idx] if idx < len(eff_mock) else None)
            if sample_m is not None:
                for s_key in ("Series_Group_ID", "Series_ID", "series"):
                    if s_key in sample_m and sample_m[s_key] is not None:
                        _assert_no_forbidden_tokens(sample_m[s_key], context=f"mock[{idx}].{s_key}")
                        _validate_g1_series_value(sample_m[s_key], context=f"mock[{idx}].{s_key}")
                if "inner_box" in sample_m and sample_m["inner_box"] is not None:
                    got_box = [int(v) for v in sample_m["inner_box"]]
                    exp_box = [int(v) for v in row["inner_box"]]
                    if got_box != exp_box:
                        raise ValueError(
                            f"inner_box mismatch pada mock[{idx}] ({tid}): {got_box} != {exp_box}"
                        )
                if "crop_mode" in sample_m and sample_m["crop_mode"] is not None:
                    if _normalize_crop_mode(sample_m["crop_mode"]) != _normalize_crop_mode(row.get("crop_mode")):
                        raise ValueError(
                            f"crop_mode mismatch pada mock[{idx}] ({tid}): "
                            f"{sample_m['crop_mode']!r} != {row.get('crop_mode')!r}"
                        )
                pred_b = np.asarray(sample_m["pred_base"], dtype=np.float32)
                gt_img = np.asarray(sample_m["gt"], dtype=np.float32)
                g_2d = np.asarray(sample_m["gate_prob"], dtype=np.float32)
                lp_ov = np.asarray(sample_m["lpips_map"], dtype=np.float32) if sample_m.get("lpips_map") is not None else None
                ign_ov = (
                    np.asarray(sample_m["ignore_eval_line_v3"], dtype=bool)
                    if sample_m.get("ignore_eval_line_v3") is not None
                    else None
                )
            else:
                cs = int(row["inner_box"][2])
                cw = int(row["inner_box"][3])
                pred_b = np.full((cs, cw, 3), 0.90, dtype=np.float32)
                gt_img = np.full((cs, cw, 3), 0.90, dtype=np.float32)
                gt_img[cs // 2, :, :] = 0.08
                pred_b[: max(1, cs // 3), : max(1, cw // 2), :] = 0.15
                g_2d = np.full((cs, cw), 0.05, dtype=np.float32)
                g_2d[: max(1, cs // 3), : max(1, cw // 2)] = 0.92
                lp_ov = np.zeros((cs, cw), dtype=np.float32)
                lp_ov[: max(1, cs // 3), : max(1, cw // 2)] = 0.65
                ign_ov = None

            ok_s = _evaluate_sample_gate_arrays(
                pred_base_hwc=pred_b,
                gt_hwc=gt_img,
                gate_2d=g_2d,
                lpips_fn=lpips_spatial_fn,
                lpips_override=lp_ov,
                v3_active=v3_active,
                v3_cfg=v3_cfg,
                ign_override=ign_ov,
                dmg_scores=dmg_scores,
                cln_eval_ln_scores=cln_eval_ln_scores,
                ign_eval_ln_scores=ign_eval_ln_scores,
            )
            if not ok_s:
                all_samples_finite = False
    else:
        import torch
        import torch.nn.functional as F
        from model.IFNet_AnimeV3 import load_anime_v3_checkpoint
        from scripts.diag_rife_anime_anatomy import _default_lpips_spatial_fn
        from scripts.train_ifnet_anime_v3 import (
            AnimeV3FullframeCropDataset,
            build_stratified_mixed_crop_schedule,
        )

        eff_splits_dir = _resolve_existing_dir(
            splits_dir,
            (root_p / "09_WORK_WF30/data_v3", root_p / "splits"),
            required_file="wf30_split_audit.json",
            label="splits_dir",
        )
        split_res = load_and_verify_prebuilt_wf30_splits(
            eff_splits_dir,
            enforce_exact_counts=True,
            require_frame_hashes_checked=True,
        )
        # Sterility first: pop dev_unseen_rows & extract forbidden IDs BEFORE any matching
        dev_unseen_rows = split_res.pop("dev_unseen_rows", None) or []
        split_res.pop("ctrl_seen_rows", None)
        forbidden_tids = {str(r.get("triplet_id") or r.get("clip_id") or "").strip() for r in dev_unseen_rows}
        forbidden_cids = {str(r.get("clip_id") or "").strip() for r in dev_unseen_rows}
        forbidden_tids.discard("")
        forbidden_cids.discard("")

        train_rows = split_res.get("train_rows") or []
        by_tid = {str(r.get("triplet_id") or "").strip(): dict(r) for r in train_rows}

        matched_rows: List[Dict[str, Any]] = []
        for idx, row in enumerate(rows):
            tid = str(row["triplet_id"]).strip()
            cid = str(row.get("clip_id") or "").strip()
            if tid in forbidden_tids or (cid and cid in forbidden_cids):
                raise ValueError(
                    f"Sterility violation: manifest rows[{idx}] ({tid!r}, {cid!r}) menyentuh dev_unseen!"
                )
            if tid not in by_tid:
                raise ValueError(f"Triplet manifest rows[{idx}] ({tid!r}) tidak ditemukan pada train_rows prebuilt.")
            m_row = by_tid[tid]
            ser = str(m_row.get("Series_Group_ID") or m_row.get("series") or "").strip().upper()
            _validate_g1_series_value(ser, context=f"train_rows[{tid}]")
            m_cid = str(m_row.get("clip_id") or "").strip()
            if cid and m_cid and cid != m_cid:
                raise ValueError(f"clip_id mismatch untuk {tid!r}: manifest={cid!r} != split={m_cid!r}")
            matched_rows.append(m_row)

        ctx_mode = str(manifest.get("context_mode") or "fullframe").strip().lower()
        if ctx_mode != "fullframe":
            raise ValueError(
                f"context_mode={ctx_mode!r} tidak didukung pada verifikasi fullframe non-mock (wajib 'fullframe')."
            )

        eff_train_ff_dir = _resolve_existing_dir(
            train_fullframe_dir,
            (root_p / "09_WORK_WF30/data_v3/train_fullframe_png", root_p / "train_fullframe_png"),
            label="train_fullframe_dir",
        )
        eff_teacher_dir = _resolve_existing_dir(
            teacher_shards_dir,
            (root_p / "09_WORK_WF30/data_v3/teacher_shards", root_p / "teacher_shards", root_p / "teacher"),
            required_file="teacher_shards_manifest.json",
            label="teacher_shards_dir",
        )
        teacher_manifest = verify_teacher_shards_manifest(
            eff_teacher_dir / "teacher_shards_manifest.json",
            shards_root=eff_teacher_dir,
            allow_dry_run_mock=False,
            expected_flownet_sha256=PINNED_FLOWNET_SHA256,
            expected_raft_sha256=PINNED_RAFT_SHA256,
        )

        man_mode = str(manifest.get("mode") or "").strip()
        if not man_mode:
            raise ValueError("manifest.mode wajib eksplisit (non-empty) pada mode non-mock (#816).")

        h2_holdout_ds = AnimeV3FullframeCropDataset(
            matched_rows,
            eval_frames_dir=None,
            train_fullframe_dir=eff_train_ff_dir,
            base_cache_dir=None,
            base_cache_manifest={},
            teacher_manifest=teacher_manifest,
            teacher_shards_root=eff_teacher_dir,
            crop_size=int(manifest["crop_size"]),
            augment=False,
            seed=int(manifest["seed"]),
            dry_run_mock=False,
            epoch=0,
            mode=man_mode,
            enforce_exact_counts=False,
            mixed_crop_ratio=float(manifest.get("mixed_crop_ratio", 0.0)),
        )
        sched = build_stratified_mixed_crop_schedule(
            list(range(len(matched_rows))),
            effective_batch=int(manifest.get("effective_batch", 1)),
            mixed_crop_ratio=float(manifest.get("mixed_crop_ratio", 0.0)),
            seed=int(manifest["seed"]),
            epoch=0,
        )
        h2_holdout_ds.set_crop_mode_schedule(sched)

        if len(h2_holdout_ds) != len(rows):
            raise ValueError(
                f"Jumlah dataset ter-rekonstruksi ({len(h2_holdout_ds)}) != manifest rows ({len(rows)})."
            )

        # Verify coordinates and crop_mode fail-closed BEFORE running heavy models
        verified_samples: List[Dict[str, Any]] = []
        for idx, row in enumerate(rows):
            exp_is_rand = bool(sched.get(idx, False))
            exp_cm = "random" if exp_is_rand else "damage"
            got_cm = _normalize_crop_mode(row.get("crop_mode"))
            if got_cm != exp_cm:
                raise ValueError(
                    f"crop_mode mismatch pada rows[{idx}] ({row['triplet_id']!r}): "
                    f"manifest={row.get('crop_mode')!r} ({got_cm!r}) != expected={exp_cm!r}"
                )
            sample = h2_holdout_ds[idx]
            got_box = [int(v) for v in sample["inner_box"].tolist()]
            exp_box = [int(v) for v in row["inner_box"]]
            if got_box != exp_box:
                raise ValueError(
                    f"inner_box mismatch pada rows[{idx}] ({row['triplet_id']!r}): "
                    f"manifest={exp_box} != reconstructed={got_box}"
                )
            verified_samples.append(sample)

        eff_dev = str(device)
        if eff_dev.startswith("cuda") and (not torch.cuda.is_available()):
            raise RuntimeError("CUDA wajib tersedia bila --device cuda digunakan.")
        if getattr(torch.backends, "cudnn", None) is not None:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = False
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = False

        model, _ = load_anime_v3_checkpoint(ckpt_p, device=eff_dev, use_ema=True)
        model.eval()

        lpips_refs: Optional[List[Any]] = None
        eff_lpips_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None
        if lpips_spatial_fn is None:
            eff_lpips_fn, lpips_refs = _default_lpips_spatial_fn(torch.device(eff_dev))
        else:
            eff_lpips_fn = lpips_spatial_fn

        cmarg = int(manifest.get("context_margin", 192))
        try:
            with torch.no_grad():
                for sample in verified_samples:
                    s_i0 = sample["img0"].unsqueeze(0).to(eff_dev)
                    s_i1 = sample["img1"].unsqueeze(0).to(eff_dev)
                    s_gt = sample["gt"].unsqueeze(0).to(eff_dev)
                    x_h = torch.cat([s_i0, s_i1], dim=1)
                    if ctx_mode == "fullframe":
                        _, _, _, aux_h = model.forward_fullframe_crop(
                            x_h,
                            inner_boxes=sample["inner_box"].unsqueeze(0),
                            margin=cmarg,
                            timestep=0.5,
                            return_aux=True,
                        )
                    else:
                        _, _, _, aux_h = model(x_h, timestep=0.5, return_aux=True)

                    g_t = aux_h["gate_prob"].detach().float()
                    if g_t.shape[-2:] != s_gt.shape[-2:]:
                        g_t = F.interpolate(g_t, size=s_gt.shape[-2:], mode="bilinear", align_corners=False)

                    pred_b_hwc = (
                        aux_h["pred_base"][0].detach().float().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy().astype(np.float32)
                    )
                    gt_hwc = (
                        s_gt[0].detach().float().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy().astype(np.float32)
                    )
                    g_2d = g_t[0, 0].cpu().numpy().astype(np.float32)

                    ok_s = _evaluate_sample_gate_arrays(
                        pred_base_hwc=pred_b_hwc,
                        gt_hwc=gt_hwc,
                        gate_2d=g_2d,
                        lpips_fn=eff_lpips_fn,
                        lpips_override=None,
                        v3_active=v3_active,
                        v3_cfg=v3_cfg,
                        ign_override=None,
                        dmg_scores=dmg_scores,
                        cln_eval_ln_scores=cln_eval_ln_scores,
                        ign_eval_ln_scores=ign_eval_ln_scores,
                    )
                    if not ok_s:
                        all_samples_finite = False
        finally:
            if lpips_refs is not None:
                lpips_refs.clear()
            eff_lpips_fn = None
            del eff_lpips_fn
            del model
            gc.collect()
            if eff_dev.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()

    dmg_cat = np.concatenate(dmg_scores, axis=0) if dmg_scores else np.zeros((0,), dtype=np.float32)
    cln_cat = np.concatenate(cln_eval_ln_scores, axis=0) if cln_eval_ln_scores else np.zeros((0,), dtype=np.float32)
    ign_cat = np.concatenate(ign_eval_ln_scores, axis=0) if ign_eval_ln_scores else np.zeros((0,), dtype=np.float32)

    mean_g_ref_dmg = float(np.mean(dmg_cat, dtype=np.float64)) if dmg_cat.size > 0 else None
    mean_g_ref_cln_eval_ln = float(np.mean(cln_cat, dtype=np.float64)) if cln_cat.size > 0 else None
    mean_g_ign_line = float(np.mean(ign_cat, dtype=np.float64)) if ign_cat.size > 0 else None

    if dmg_cat.size > 0 and cln_cat.size > 0:
        y_true = np.concatenate(
            [np.ones(dmg_cat.size, dtype=np.float32), np.zeros(cln_cat.size, dtype=np.float32)],
            axis=0,
        )
        y_score = np.concatenate([dmg_cat, cln_cat], axis=0)
        auc_raw = float(compute_binary_roc_auc(y_true, y_score))
        auc_ref = auc_raw if math.isfinite(auc_raw) else None
    else:
        auc_ref = None

    def _finite_val(val: Optional[float]) -> Optional[float]:
        if val is None or (not math.isfinite(float(val))):
            return None
        return float(val)

    mean_g_ref_dmg = _finite_val(mean_g_ref_dmg)
    mean_g_ref_cln_eval_ln = _finite_val(mean_g_ref_cln_eval_ln)
    mean_g_ign_line = _finite_val(mean_g_ign_line)
    auc_ref = _finite_val(auc_ref)

    metrics_ok = (
        bool(all_samples_finite)
        and (mean_g_ref_cln_eval_ln is not None)
        and (mean_g_ref_dmg is not None)
        and (auc_ref is not None)
    )
    passed = bool(
        (not is_auto_synthetic)
        and metrics_ok
        and (float(mean_g_ref_cln_eval_ln) <= float(max_ref_cln_eval_ln))
        and (float(auc_ref) >= float(min_auc_ref))
    )

    n_unique_clips = len({str(r.get("clip_id") or r["triplet_id"]).strip() for r in rows})
    result: Dict[str, Any] = {
        "schema_version": GATE_SCHEMA_VERSION,
        "passed": passed,
        "ckpt_path": str(ckpt_p.resolve()),
        "ckpt_sha256": ckpt_sha,
        "manifest_path": str(man_p.resolve()),
        "manifest_sha256": manifest_sha,
        "script_sha256": get_script_sha256(),
        "dry_run_mock": bool(dry_run_mock),
        "mock_auto_synthetic": bool(is_auto_synthetic),
        "require_wf35_fresh": bool(require_wf35_fresh),
        "v3_clean_mask_active": bool(v3_active),
        "mean_g_ref_cln_eval_ln": mean_g_ref_cln_eval_ln,
        "mean_g_ref_dmg": mean_g_ref_dmg,
        "auc_ref_dmg_vs_cln_eln": auc_ref,
        "mean_g_ign_line": mean_g_ign_line,
        "n_ref_dmg_px": int(dmg_cat.size),
        "n_ref_cln_eval_ln_px": int(cln_cat.size),
        "n_ign_eval_ln_px": int(ign_cat.size),
        "thresholds": {
            "max_ref_cln_eval_ln": float(max_ref_cln_eval_ln),
            "min_auc_ref": float(min_auc_ref),
            "damaged_lpips_thresh": float(DAMAGED_LPIPS_THRESH),
        },
        "n_rows": len(rows),
        "n_unique_clips": int(n_unique_clips),
        "dev_unseen_frames_decoded": 0,
    }
    _atomic_write_json(out_p, result)
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="WF #35 Phase-1 LPIPS Exit Gate Verifier")
    ap.add_argument("--manifest-json", type=str, required=True, help="Path to phase1_holdout_manifest.json")
    ap.add_argument("--ckpt", type=str, required=True, help="Path to Phase-1 EMA checkpoint")
    ap.add_argument("--data-root", type=str, default=str(REPO_ROOT), help="Project data root directory")
    ap.add_argument("--out-json", type=str, required=True, help="Output gate verification JSON path")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--max-ref-cln-eval-ln", type=float, default=0.15)
    ap.add_argument("--min-auc-ref", type=float, default=0.90)
    ap.add_argument("--splits-dir", type=str, default=None)
    ap.add_argument("--train-fullframe-dir", type=str, default=None)
    ap.add_argument("--teacher-shards-dir", type=str, default=None)
    ap.add_argument("--dry-run-mock", action="store_true")
    ap.add_argument("--require-wf35-fresh", action="store_true")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    res = verify_wf35_phase1_lpips_gate(
        args.manifest_json,
        args.ckpt,
        args.data_root,
        args.out_json,
        device=str(args.device),
        max_ref_cln_eval_ln=float(args.max_ref_cln_eval_ln),
        min_auc_ref=float(args.min_auc_ref),
        dry_run_mock=bool(args.dry_run_mock),
        splits_dir=args.splits_dir,
        train_fullframe_dir=args.train_fullframe_dir,
        teacher_shards_dir=args.teacher_shards_dir,
        require_wf35_fresh=bool(args.require_wf35_fresh),
    )
    print(
        f"DONE wf35_phase1_lpips_gate passed={res['passed']} "
        f"mean_g_ref_cln_eval_ln={res['mean_g_ref_cln_eval_ln']} "
        f"auc_ref_dmg_vs_cln_eln={res['auc_ref_dmg_vs_cln_eln']} -> {Path(args.out_json).resolve()}",
        flush=True,
    )
    return 0 if bool(res.get("passed")) else 2


if __name__ == "__main__":
    sys.exit(main())
