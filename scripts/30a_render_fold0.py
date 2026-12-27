"""
scripts/30a_render_fold0.py — Paket 30A (#394, WF #30, Leticia):
Render diagnostik Fold 0 WF #29 (`C3_lam3.0_fold0_AKUDAMA_DRIVE.pt`, `lam=3.0`, `tau=0.1`)
untuk `CLIP_0026`, `CLIP_0055`, dan `CLIP_0025` ke `08_VISUAL_COMPARISON/WF29_FOLD0_DIAG/`.

Invarian wajib:
  - 0 edit pada berkas beku (`IFNet_HDv3.py`, `scripts/stage_b_mhss/*`, `scripts/train_eval_stage_b_mhss.py`).
  - `torch_on_import == False` (seluruh `import torch` bersifat lazy).
  - 0 statement `assert` produksi (memakai `ValueError`/`RuntimeError`/`FileNotFoundError`).
  - 0 akses `hold24`, `Val v3`, `Test`, atau seri `G2` (`FATE_GROUP`/`GOD_OF_HIGH_SCHOOL`/`VIVY`).
  - Jalur inferensi triplet identik dengan `scripts/train_eval_stage_b_mhss.py:3593-3854`
    (3-fase VRAM-safe, 0-GT pada fitur selector, paritas angka diverifikasi terhadap
    `stage1_loso_c3_fold0.json`).
  - Membedakan tegas MP4 rekonstruksi triplet ber-GT (`1x` & `0.25x`, overlay metrik terukur)
    vs MP4 demo interpolasi 2x sintetis tanpa GT (`1x` & `0.25x`, tanpa overlay metrik GT).
  - Label `"EKSPERIMEN NEGATIF — BUKAN CALON FINAL"` hanya ditempatkan pada overlay PNG/MP4 dan JSON.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.precheck_v3.data_and_models import (
    DEFAULT_DATA_ROOT,
    _write_json_atomic,
    assert_sterile_dev_rows,
)
from scripts.precheck_v3 import metrics_g1_v3 as metrics_v3_mod
from scripts.precheck_v4 import multiscale_arms as arms_v4_mod
from scripts.stage_b_mhss import cache_and_data as cache_b_mod
from scripts.stage_b_mhss import selector_and_loss as selector_b_mod


# --------------------------------------------------------------------------- Konstanta Publik Terkunci

DIAGNOSTIC_BANNER_LABEL: str = "EKSPERIMEN NEGATIF — BUKAN CALON FINAL"
EXPECTED_FOLD0_CKPT_REL: Path = Path(
    "07_EVAL_RESULTS/wf27_stage_b_mhss/checkpoints/C3_lam3.0_fold0_AKUDAMA_DRIVE.pt"
)
EXPECTED_FOLD0_CKPT_SHA256: str = (
    "f2df7eaea4d551d5da1667e2cd6d32bd7451862b9f9734971706e91c48a44522"
)
DEFAULT_FOLD0_JSON_REL: Path = Path(
    "07_EVAL_RESULTS/wf27_stage_b_mhss/stage1_loso_c3_fold0.json"
)
DEFAULT_MANIFEST_REL: Path = Path(
    "07_EVAL_RESULTS/wf26_precheck_multiscale_v4/dev56_locked_manifest.csv"
)
DEFAULT_OUT_DIR_REL: Path = Path("08_VISUAL_COMPARISON/WF29_FOLD0_DIAG")
DEFAULT_CLIPS: Tuple[str, ...] = ("CLIP_0026", "CLIP_0055", "CLIP_0025")
ALLOWED_FOLD0_SERIES: str = "AKUDAMA_DRIVE"
EXPECTED_POOL_NAME: str = "C3"
EXPECTED_LAMBDA_CLEAN: float = 3.0
EXPECTED_TAU: float = 0.1
EXPECTED_WF29_PLAN_DIGEST: str = selector_b_mod.PLAN_DIGEST_LOCKED
PARITY_FLOAT_TOL: float = 1e-4

RECON_GT_FPS_1X: float = 24.0
RECON_GT_FPS_0P25X: float = 6.0
RECON_GT_CYCLES: int = 4
DEMO_2X_FPS_1X: float = 48.0
DEMO_2X_FPS_0P25X: float = 12.0
DEFAULT_DEMO_2X_WINDOW_FRAMES: int = 25
MOCK_DEMO_2X_WINDOW_FRAMES: int = 5

_FORBIDDEN_OUT_PREFIXES: Tuple[str, ...] = (
    "wf26_precheck_multiscale_v4",
    "wf25_precheck_flow_corr_v3",
    "wf27_stage_b_mhss",
    "m1_diag_anatomy_80",
    "stage_c2_rife_ablation",
    "02_",
    "05_",
    "06_",
)
_FORBIDDEN_OUT_EXACT: Tuple[str, ...] = (
    "model",
    "scripts",
    "tests",
    "val",
    "test",
    "val_1080p",
    "test_1080p",
    "val_v3_clean",
    "test_v3_clean",
    "hold24",
)


# --------------------------------------------------------------------------- Utilitas Hash, Guard, & Pembersihan CUDA


def compute_file_sha256(path: Path) -> str:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Berkas tidak ditemukan untuk SHA-256: {p}")
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def _cleanup_cuda(device: str) -> None:
    gc.collect()
    if str(device).startswith("cuda"):
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()


def _sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def assert_safe_output_dir(out_dir: Path, data_root: Path = DEFAULT_DATA_ROOT) -> Path:
    """Tolak keras path traversal `..` serta output ke direktori beku/produksi/eval/Val/Test."""
    raw_str = str(out_dir)
    if ".." in Path(raw_str).parts:
        raise ValueError(f"Path traversal '..' terlarang pada --out-dir: {out_dir}")
    out_p = Path(out_dir)
    if not out_p.is_absolute():
        out_p = Path(data_root) / out_p
    resolved = out_p.resolve()
    root_resolved = Path(data_root).resolve()
    if resolved == root_resolved:
        raise ValueError(f"--out-dir tidak boleh sama dengan data_root: {resolved}")

    try:
        rel_parts = [part.lower() for part in resolved.relative_to(root_resolved).parts]
    except ValueError:
        rel_parts = [part.lower() for part in resolved.parts]

    for part in rel_parts:
        if part in _FORBIDDEN_OUT_EXACT:
            raise ValueError(f"--out-dir mengarah ke direktori terlarang/beku ({part!r}): {resolved}")
        for pref in _FORBIDDEN_OUT_PREFIXES:
            if part.startswith(pref):
                raise ValueError(f"--out-dir mengarah ke direktori terlarang/beku ({pref!r}): {resolved}")
    return resolved


# --------------------------------------------------------------------------- Loader & Validator Fail-Closed (Manifest, JSON, Checkpoint)


def _find_lam_tau_records(
    per_lam_tau: Mapping[str, Any],
    lambda_clean: float,
    tau: float,
) -> Tuple[str, List[Dict[str, Any]]]:
    exact_key = f"lam={float(lambda_clean):g}|tau={float(tau):g}"
    if exact_key in per_lam_tau and isinstance(per_lam_tau[exact_key], list):
        return exact_key, [dict(r) for r in per_lam_tau[exact_key]]
    alt_key = f"lam={float(lambda_clean):.1f}|tau={float(tau):g}"
    if alt_key in per_lam_tau and isinstance(per_lam_tau[alt_key], list):
        return alt_key, [dict(r) for r in per_lam_tau[alt_key]]
    for k, val in per_lam_tau.items():
        if not isinstance(val, list):
            continue
        parts = str(k).split("|")
        if len(parts) != 2 or not parts[0].startswith("lam=") or not parts[1].startswith("tau="):
            continue
        try:
            kl = float(parts[0].split("=", 1)[1])
            kt = float(parts[1].split("=", 1)[1])
        except ValueError:
            continue
        if abs(kl - float(lambda_clean)) <= 1e-9 and abs(kt - float(tau)) <= 1e-9:
            return str(k), [dict(r) for r in val]
    raise ValueError(
        f"Kunci per_lam_tau_records untuk lam={lambda_clean}, tau={tau} tidak ditemukan "
        f"(tersedia: {sorted(per_lam_tau.keys())})."
    )


def load_and_verify_fold0_reference(
    fold0_json_path: Path,
    *,
    expected_pool: str = EXPECTED_POOL_NAME,
    expected_lambda: float = EXPECTED_LAMBDA_CLEAN,
    expected_tau: float = EXPECTED_TAU,
    expected_ckpt_sha256: Optional[str] = EXPECTED_FOLD0_CKPT_SHA256,
    expected_plan_digest: Optional[str] = EXPECTED_WF29_PLAN_DIGEST,
    require_non_mock: bool = True,
) -> Dict[str, Any]:
    """Muat dan validasi fail-closed referensi `stage1_loso_c3_fold0.json`."""
    import json

    p = Path(fold0_json_path)
    if not p.is_file():
        raise FileNotFoundError(f"Referensi JSON Fold 0 tidak ditemukan: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError(f"Format JSON Fold 0 tidak valid: {p}")

    if str(data.get("pool_name", "")) != str(expected_pool):
        raise ValueError(
            f"pool_name pada {p.name} ({data.get('pool_name')!r}) != {expected_pool!r}."
        )
    if str(data.get("val_series", "")) != ALLOWED_FOLD0_SERIES:
        raise ValueError(
            f"val_series pada {p.name} ({data.get('val_series')!r}) != {ALLOWED_FOLD0_SERIES!r}."
        )
    if require_non_mock and bool(data.get("dry_run_mock", True)):
        raise ValueError(f"Referensi {p.name} berstatus dry_run_mock=True pada mode non-mock.")
    if expected_plan_digest is not None:
        got_dig = str(data.get("plan_digest_locked", ""))
        if got_dig != str(expected_plan_digest):
            raise ValueError(
                f"plan_digest_locked pada {p.name} tidak cocok ({got_dig!r} != {expected_plan_digest!r})."
            )

    ckpts = data.get("checkpoints")
    if not isinstance(ckpts, list) or not ckpts:
        raise ValueError(f"Daftar checkpoints kosong/invalid pada {p.name}.")
    matched_ckpt: Optional[Mapping[str, Any]] = None
    for item in ckpts:
        if isinstance(item, Mapping):
            try:
                if abs(float(item.get("lambda_clean", -1.0)) - float(expected_lambda)) <= 1e-9:
                    matched_ckpt = item
                    break
            except (TypeError, ValueError):
                continue
    if matched_ckpt is None:
        raise ValueError(f"Checkpoint untuk lambda_clean={expected_lambda} tidak ditemukan di {p.name}.")
    json_ckpt_sha = str(matched_ckpt.get("sha256", "")).strip().lower()
    if expected_ckpt_sha256 is not None and json_ckpt_sha != str(expected_ckpt_sha256).strip().lower():
        raise ValueError(
            f"SHA-256 checkpoint di {p.name} ({json_ckpt_sha}) != ekspektasi ({expected_ckpt_sha256})."
        )

    base_records = data.get("base_records")
    per_lam_tau = data.get("per_lam_tau_records")
    if not isinstance(base_records, list) or not isinstance(per_lam_tau, Mapping):
        raise ValueError(f"base_records / per_lam_tau_records hilang pada {p.name}.")
    grid_key, lam_tau_records = _find_lam_tau_records(per_lam_tau, expected_lambda, expected_tau)

    base_by_clip = {str(r.get("clip_id", "")).strip(): dict(r) for r in base_records if isinstance(r, Mapping)}
    fold0_by_clip = {str(r.get("clip_id", "")).strip(): dict(r) for r in lam_tau_records if isinstance(r, Mapping)}
    val_clips = [str(c).strip() for c in (data.get("expected_val_clip_ids") or []) if str(c).strip()]

    return {
        "json_path": str(p),
        "json_sha256": compute_file_sha256(p),
        "grid_key": grid_key,
        "checkpoint_sha256_in_json": json_ckpt_sha,
        "expected_val_clip_ids": val_clips,
        "base_by_clip": base_by_clip,
        "fold0_by_clip": fold0_by_clip,
        "raw_meta": {
            "plan_digest_locked": str(data.get("plan_digest_locked", "")),
            "selector_arch_version": str(data.get("selector_arch_version", "")),
            "selector_norm_type": str(data.get("selector_norm_type", "")),
            "res_block_scale": data.get("res_block_scale"),
            "aux_gate_bce_weights": data.get("aux_gate_bce_weights"),
            "fold_idx": data.get("fold_idx"),
            "val_series": str(data.get("val_series", "")),
        },
    }


def load_sterile_fold0_manifest_rows(
    manifest_csv: Path,
    clip_ids: Sequence[str],
    *,
    allowed_clip_ids: Optional[Sequence[str]] = None,
) -> List[Dict[str, str]]:
    """Muat baris manifest steril khusus Fold 0 `AKUDAMA_DRIVE` (`cal32`); tolak keras G2/hold24/Val/Test."""
    p = Path(manifest_csv)
    if not p.is_file():
        raise FileNotFoundError(f"Manifest tidak ditemukan: {p}")

    with p.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        all_rows = [
            {str(k).lstrip("\ufeff"): ("" if v is None else str(v)) for k, v in r.items() if k is not None}
            for r in reader
        ]

    by_clip: Dict[str, Dict[str, str]] = {}
    for row in all_rows:
        cid = str(row.get("clip_id", "")).strip()
        if cid and cid not in by_clip:
            by_clip[cid] = row

    want = [str(c).strip() for c in clip_ids if str(c).strip()]
    if not want:
        raise ValueError("Daftar --clips tidak boleh kosong.")
    allowed_set = {str(c).strip() for c in allowed_clip_ids} if allowed_clip_ids is not None else None

    selected: List[Dict[str, str]] = []
    missing: List[str] = []
    for cid in want:
        if allowed_set is not None and cid not in allowed_set:
            raise ValueError(
                f"clip_id {cid!r} di luar daftar validasi Fold 0 ({sorted(allowed_set)})."
            )
        if cid not in by_clip:
            missing.append(cid)
        else:
            selected.append(dict(by_clip[cid]))
    if missing:
        raise ValueError(f"clip_id tidak ditemukan di manifest {p}: {missing}")

    # Tolak keras G2 (FATE_GROUP/GOD_OF_HIGH_SCHOOL/VIVY), Val, Test, traversal
    assert_sterile_dev_rows(selected, strict_reject_g2=True)
    for row in selected:
        cid = str(row.get("clip_id", "")).strip()
        dev_split = str(row.get("dev_split", "")).strip().lower()
        series = str(row.get("Series_Group_ID", "")).strip()
        if dev_split != "cal32":
            raise ValueError(
                f"clip_id {cid!r} memiliki dev_split={dev_split!r} (terlarang mengakses hold24/non-cal32)."
            )
        if series != ALLOWED_FOLD0_SERIES:
            raise ValueError(
                f"clip_id {cid!r} berasal dari seri {series!r}, wajib {ALLOWED_FOLD0_SERIES!r} untuk Fold 0."
            )
    return selected


def verify_and_load_fold0_checkpoint(
    ckpt_path: Path,
    *,
    expected_sha256: str = EXPECTED_FOLD0_CKPT_SHA256,
    device: str = "cpu",
    expected_pool: str = EXPECTED_POOL_NAME,
    expected_lambda: float = EXPECTED_LAMBDA_CLEAN,
    expected_plan_digest: str = EXPECTED_WF29_PLAN_DIGEST,
    require_non_mock: bool = True,
) -> Tuple[Any, Dict[str, Any]]:
    """Verifikasi SHA-256 & metadata checkpoint Fold 0 fail-closed, lalu strict-load `MHSSSelector`."""
    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint Fold 0 tidak ditemukan: {p}")
    actual_sha = compute_file_sha256(p)
    exp_sha = str(expected_sha256).strip().lower()
    if actual_sha != exp_sha:
        raise ValueError(
            f"SHA-256 checkpoint {p.name} tidak cocok (fail-closed): "
            f"actual={actual_sha} != expected={exp_sha}."
        )

    import torch

    payload = torch.load(str(p), map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Payload checkpoint {p.name} bukan mapping dict.")

    got_digest = str(payload.get("plan_digest_locked", ""))
    if got_digest != str(expected_plan_digest):
        raise ValueError(
            f"plan_digest_locked checkpoint {p.name} ({got_digest!r}) != {expected_plan_digest!r}."
        )
    got_arch = str(payload.get("selector_arch_version", ""))
    if got_arch != selector_b_mod.SELECTOR_ARCH_VERSION:
        raise ValueError(
            f"selector_arch_version checkpoint {p.name} ({got_arch!r}) != {selector_b_mod.SELECTOR_ARCH_VERSION!r}."
        )
    got_norm = str(payload.get("selector_norm_type", ""))
    if got_norm != selector_b_mod.SELECTOR_NORM_TYPE:
        raise ValueError(
            f"selector_norm_type checkpoint {p.name} ({got_norm!r}) != {selector_b_mod.SELECTOR_NORM_TYPE!r}."
        )
    raw_rs = payload.get("res_block_scale")
    if isinstance(raw_rs, bool) or raw_rs is None or (not math.isfinite(float(raw_rs))) or abs(
        float(raw_rs) - float(selector_b_mod.RES_BLOCK_SCALE)
    ) > 1e-9:
        raise ValueError(
            f"res_block_scale checkpoint {p.name} tidak cocok: {raw_rs!r} != {selector_b_mod.RES_BLOCK_SCALE}."
        )
    raw_aux = payload.get("aux_gate_bce_weights")
    if not isinstance(raw_aux, Mapping):
        raise ValueError(f"aux_gate_bce_weights checkpoint {p.name} hilang/invalid.")
    for k_aux, exp_v in (
        ("pos", float(selector_b_mod.AUX_GATE_BCE_W_POS)),
        ("neg", float(selector_b_mod.AUX_GATE_BCE_W_NEG)),
    ):
        v_aux = raw_aux.get(k_aux)
        if isinstance(v_aux, bool) or v_aux is None or (not math.isfinite(float(v_aux))) or abs(
            float(v_aux) - exp_v
        ) > 1e-9:
            raise ValueError(
                f"aux_gate_bce_weights[{k_aux!r}] checkpoint {p.name} tidak cocok: {v_aux!r} != {exp_v}."
            )

    if str(payload.get("pool_name", "")) != str(expected_pool):
        raise ValueError(
            f"pool_name checkpoint {p.name} ({payload.get('pool_name')!r}) != {expected_pool!r}."
        )
    if "lambda_clean" in payload:
        got_lam = payload.get("lambda_clean")
        if isinstance(got_lam, bool) or got_lam is None or abs(float(got_lam) - float(expected_lambda)) > 1e-9:
            raise ValueError(
                f"lambda_clean checkpoint {p.name} ({got_lam!r}) != {expected_lambda}."
            )
    if require_non_mock and bool(payload.get("dry_run_mock", True)):
        raise ValueError(f"Checkpoint {p.name} berstatus dry_run_mock=True pada mode non-mock.")

    state_dict = payload.get("model_state_dict")
    if not isinstance(state_dict, Mapping) or not state_dict:
        raise ValueError(f"model_state_dict pada checkpoint {p.name} kosong/invalid.")

    bias_g = float(payload.get("bias_g", selector_b_mod.BIAS_G_PRIMARY))
    model = selector_b_mod.build_mhss_selector(
        bias_g=bias_g, res_scale=float(selector_b_mod.RES_BLOCK_SCALE)
    )
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device)
    model.eval()

    meta = {
        "checkpoint_path": str(p),
        "checkpoint_sha256": actual_sha,
        "plan_digest_locked": got_digest,
        "selector_arch_version": got_arch,
        "selector_norm_type": got_norm,
        "res_block_scale": float(raw_rs),
        "aux_gate_bce_weights": {"pos": float(raw_aux["pos"]), "neg": float(raw_aux["neg"])},
        "pool_name": str(payload.get("pool_name", expected_pool)),
        "lambda_clean": float(payload.get("lambda_clean", expected_lambda)),
        "bias_g": bias_g,
        "param_count": selector_b_mod.count_selector_parameters(model),
        "dry_run_mock": bool(payload.get("dry_run_mock", False)),
    }
    return model, meta


# --------------------------------------------------------------------------- Inferensi Identik `train_eval_stage_b_mhss.py:3593-3854`


def run_fold0_pair_inference(
    img_a: np.ndarray,
    img_c: np.ndarray,
    *,
    models: Mapping[str, Any],
    selector_model: Any,
    tau: float,
    device: str,
    pool_name: str = EXPECTED_POOL_NAME,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Jalankan inferensi 0-GT untuk pasangan `(img_a, img_c)` sembarang (dipakai pada Demo 2x tanpa GT)."""
    import torch

    a = np.asarray(img_a, dtype=np.float32)
    c = np.asarray(img_c, dtype=np.float32)

    s10_full = models["rife_s10_fn"](a, c, 0.5)
    c4b_full = models["rife_c4b_fn"](a, c, 0.5)
    flip_full = cache_b_mod.run_hflip_rife_s10_with_flow(models["rife_s10_fn"], a, c, 0.5)
    base_s10 = np.asarray(s10_full["pred"], dtype=np.float32)
    inputs_0gt = {
        "img_a": a,
        "img_c": c,
        "base_s10": base_s10,
        "w0_s10": np.asarray(s10_full["w0"], dtype=np.float32),
        "w1_s10": np.asarray(s10_full["w1"], dtype=np.float32),
        "w0_c4b": np.asarray(c4b_full["w0"], dtype=np.float32),
        "w1_c4b": np.asarray(c4b_full["w1"], dtype=np.float32),
        "w0_flip": np.asarray(flip_full["w0"], dtype=np.float32),
        "w1_flip": np.asarray(flip_full["w1"], dtype=np.float32),
        "mask_s10": np.asarray(s10_full["mask"], dtype=np.float32),
        "mask_c4b": np.asarray(c4b_full["mask"], dtype=np.float32),
        "mask_flip": np.asarray(flip_full["mask"], dtype=np.float32),
        "flow_s10": np.asarray(s10_full["flow"], dtype=np.float32),
        "flow_c4b": np.asarray(c4b_full["flow"], dtype=np.float32),
        "flow_flip": np.asarray(flip_full["flow"], dtype=np.float32),
    }
    _cleanup_cuda(device)

    feats = base_t = src_t = out = None
    try:
        with torch.no_grad():
            feats, base_t, src_t = selector_b_mod.build_zero_gt_selector_features(
                inputs_0gt, pool_name=pool_name, device=device
            )
            out = selector_model(feats, base_t, src_t, tau=float(tau))
            pred_np = out["pred"][0].detach().cpu().permute(1, 2, 0).numpy().astype(np.float32)
            g_np = out["g_eff"][0, 0].detach().cpu().numpy().astype(np.float32)
    finally:
        del feats, base_t, src_t, out
        _cleanup_cuda(device)
    return base_s10, pred_np, g_np


def evaluate_fold0_triplet_identical(
    row: Mapping[str, Any],
    *,
    models: Mapping[str, Any],
    selector_model: Any,
    data_root: Path,
    device: str,
    tau: float = EXPECTED_TAU,
    pool_name: str = EXPECTED_POOL_NAME,
    dry_run_mock: bool = False,
    run_arms_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Jalur inferensi & metrik triplet IDENTIK dengan `train_eval_stage_b_mhss.py:3655-3875`:
      - Fase 1: `run_multiscale_arms_on_sample` + `s10_full`/`c4b_full`/`flip_full` + `base_s10` metrics -> cleanup.
      - Fase 2: `build_zero_gt_selector_features` + `selector_model(..., tau=tau)` FP32 -> salin CPU -> del + cleanup.
      - Fase 3: `compute_sample_metrics` pada `pred_np` vs `base_s10` & `gt` -> cleanup.
    """
    import torch

    arms_runner = run_arms_fn or arms_v4_mod.run_multiscale_arms_on_sample
    sample_out = arms_runner(row, models, data_root=data_root, dry_run_mock=bool(dry_run_mock))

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
    flip_full = cache_b_mod.run_hflip_rife_s10_with_flow(models["rife_s10_fn"], img_a, img_c, 0.5)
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

    lpips_spatial_fn = models.get("lpips_spatial_fn")
    bm = metrics_v3_mod.compute_sample_metrics(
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
    la_b = bm["line_art"]
    base_record = {
        "clip_id": str(sample_out.get("clip_id", row.get("clip_id", ""))),
        "triplet_id": str(sample_out.get("triplet_id", row.get("triplet_id", ""))),
        "series": str(sample_out.get("series", row.get("Series_Group_ID", ""))),
        "motion_bucket": str(sample_out.get("motion_bucket", "unknown")),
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
        "delta_lpips_all": float(bm["delta_lpips_all"]),
        "line_f1_1px": float(la_b["line_f1_1px"]),
        "line_f1_2px": float(la_b["line_f1_2px"]),
    }

    # Fase 1 selesai -> cleanup sebelum Fase 2 (selector FP32)
    _cleanup_cuda(device)

    feats = base_t = src_t = out = None
    try:
        with torch.no_grad():
            feats, base_t, src_t = selector_b_mod.build_zero_gt_selector_features(
                inputs_0gt, pool_name=pool_name, device=device
            )
            out = selector_model(feats, base_t, src_t, tau=float(tau))
            pred_np = out["pred"][0].detach().cpu().permute(1, 2, 0).numpy().astype(np.float32)
            g_np = out["g_eff"][0, 0].detach().cpu().numpy().astype(np.float32)
            p_np = out["p"][0].detach().cpu().numpy().astype(np.float32)
    finally:
        del feats, base_t, src_t, out
        _cleanup_cuda(device)

    if (not np.all(np.isfinite(pred_np))) or (not np.all(np.isfinite(g_np))):
        raise RuntimeError(
            f"Output inferensi Fold 0 mengandung NaN/Inf pada {row.get('clip_id')!r}."
        )

    gate_stats = {
        "g_mean": float(np.mean(g_np)),
        "g_p50": float(np.percentile(g_np, 50.0)),
        "g_p90": float(np.percentile(g_np, 90.0)),
        "g_frac_gt_0": float(np.mean(g_np > 0.0)),
        "p_means": [float(np.mean(p_np[k])) for k in range(4)],
    }

    # Fase 3: compute_sample_metrics setelah tensor GPU selector dilepas
    pm = metrics_v3_mod.compute_sample_metrics(
        pred=pred_np,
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
    la_p = pm["line_art"]
    fold0_record = {
        "clip_id": base_record["clip_id"],
        "triplet_id": base_record["triplet_id"],
        "series": base_record["series"],
        "motion_bucket": base_record["motion_bucket"],
        "variant": f"{pool_name}_learned",
        "recovery_all_damaged": float(pm["recovery_all_damaged"]),
        "n_recovered_damaged": int(pm["n_recovered_damaged"]),
        "n_damaged": int(pm["n_damaged"]),
        "net_flow_miss_recovery": float(pm["net_flow_miss_recovery"]),
        "n_improved_fm": int(pm["n_improved_fm"]),
        "n_worsened_fm": int(pm["n_worsened_fm"]),
        "n_flow_miss": int(pm["n_flow_miss"]),
        "delta_lpips_clean": float(pm["delta_lpips_clean"]),
        "n_clean": int(pm["n_clean"]),
        "delta_lpips_all": float(pm["delta_lpips_all"]),
        "line_f1_1px": float(la_p["line_f1_1px"]),
        "line_f1_2px": float(la_p["line_f1_2px"]),
        **gate_stats,
    }
    _cleanup_cuda(device)

    return {
        "img_a": img_a,
        "img_c": img_c,
        "gt": gt,
        "base_s10": base_s10,
        "fold0_pred": pred_np,
        "g_eff": g_np,
        "p_map": p_np,
        "damaged_mask": damaged_mask,
        "alpha_mask": alpha_mask,
        "base_record": base_record,
        "fold0_record": fold0_record,
    }


def verify_clip_metric_parity(
    computed_base: Mapping[str, Any],
    computed_fold0: Mapping[str, Any],
    ref_base: Optional[Mapping[str, Any]],
    ref_fold0: Optional[Mapping[str, Any]],
    *,
    tol: float = PARITY_FLOAT_TOL,
) -> Dict[str, Any]:
    """Verifikasi paritas angka hasil inferensi terhadap catatan `stage1_loso_c3_fold0.json`."""
    if ref_base is None or ref_fold0 is None:
        return {
            "checked": False,
            "passed": False,
            "max_abs_diff": None,
            "diffs": {},
            "failures": ["referensi_json_tidak_tersedia"],
        }

    diffs: Dict[str, Optional[float]] = {}
    failures: List[str] = []
    max_diff = 0.0

    for k_int in ("n_damaged", "n_clean", "n_flow_miss"):
        c_v = int(computed_fold0[k_int])
        r_v = int(ref_fold0[k_int])
        diffs[k_int] = float(abs(c_v - r_v))
        if c_v != r_v:
            failures.append(f"{k_int}: computed={c_v} != ref={r_v}")

    for prefix, comp_d, ref_d, keys in (
        ("base", computed_base, ref_base, ("line_f1_1px",)),
        (
            "fold0",
            computed_fold0,
            ref_fold0,
            (
                "recovery_all_damaged",
                "delta_lpips_clean",
                "delta_lpips_all",
                "line_f1_1px",
                "g_mean",
                "g_p90",
                "g_frac_gt_0",
            ),
        ),
    ):
        for k_f in keys:
            c_raw = comp_d.get(k_f)
            r_raw = ref_d.get(k_f)
            if c_raw is None or r_raw is None:
                diffs[f"{prefix}.{k_f}"] = None
                failures.append(f"{prefix}.{k_f}: None (computed={c_raw}, ref={r_raw})")
                continue
            cf = float(c_raw)
            rf = float(r_raw)
            if not (math.isfinite(cf) and math.isfinite(rf)):
                diffs[f"{prefix}.{k_f}"] = None
                failures.append(f"{prefix}.{k_f}: non-finite (computed={cf}, ref={rf})")
                continue
            d_abs = abs(cf - rf)
            diffs[f"{prefix}.{k_f}"] = d_abs
            if d_abs > max_diff:
                max_diff = d_abs
            if d_abs > float(tol):
                failures.append(
                    f"{prefix}.{k_f}: |{cf:.6f} - {rf:.6f}| = {d_abs:.6e} > tol {tol:.1e}"
                )

    return {
        "checked": True,
        "passed": len(failures) == 0,
        "tol": float(tol),
        "max_abs_diff": float(max_diff),
        "diffs": diffs,
        "failures": failures,
    }


# --------------------------------------------------------------------------- Utilitas Visualisasi (PNG, Heatmap, Zoom 512, MP4)


def _f32_to_u8(img_hw3: np.ndarray) -> np.ndarray:
    arr = np.asarray(img_hw3, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(np.rint(arr * 255.0), 0.0, 255.0).astype(np.uint8)


def _apply_inferno_lut(gray01: np.ndarray) -> np.ndarray:
    """Peta warna perseptual (inferno-like) murni NumPy untuk nilai `[0, 1]` -> RGB uint8."""
    x = np.clip(np.asarray(gray01, dtype=np.float32), 0.0, 1.0)
    stops_x = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float32)
    stops_r = np.array([10.0, 87.0, 188.0, 249.0, 252.0], dtype=np.float32)
    stops_g = np.array([7.0, 16.0, 55.0, 142.0, 255.0], dtype=np.float32)
    stops_b = np.array([30.0, 110.0, 84.0, 9.0, 164.0], dtype=np.float32)
    r = np.interp(x, stops_x, stops_r)
    g = np.interp(x, stops_x, stops_g)
    b = np.interp(x, stops_x, stops_b)
    return np.clip(np.rint(np.stack([r, g, b], axis=-1)), 0.0, 255.0).astype(np.uint8)


def _render_error_delta_rgb(
    base_s10: np.ndarray,
    fold0_pred: np.ndarray,
    gt: np.ndarray,
    *,
    gain: float = 6.0,
) -> np.ndarray:
    """Visualisasi selisih error terhadap GT: Hijau = Fold0 membaik vs base, Merah = Fold0 memburuk."""
    err_base = np.mean(np.abs(np.asarray(base_s10, dtype=np.float32) - np.asarray(gt, dtype=np.float32)), axis=-1)
    err_fold = np.mean(np.abs(np.asarray(fold0_pred, dtype=np.float32) - np.asarray(gt, dtype=np.float32)), axis=-1)
    delta = (err_fold - err_base) * float(gain)  # >0 memburuk (merah), <0 membaik (hijau)
    worse = np.clip(delta, 0.0, 1.0)
    better = np.clip(-delta, 0.0, 1.0)
    base_bg = np.full_like(worse, 20.0, dtype=np.float32)
    r = base_bg + worse * 235.0
    g = base_bg + better * 225.0
    b = base_bg + np.minimum(worse, better) * 40.0
    return np.clip(np.rint(np.stack([r, g, b], axis=-1)), 0.0, 255.0).astype(np.uint8)


def find_densest_detail_crop_box(
    damaged_mask: np.ndarray,
    alpha_mask: Optional[np.ndarray] = None,
    diff_mag: Optional[np.ndarray] = None,
    crop_size: int = 512,
) -> Tuple[int, int, int]:
    """Temukan kotak persegi `(x0, y0, size)` yang memaksimalkan kepadatan area rusak & karakter/perubahan."""
    dmg = np.asarray(damaged_mask, dtype=np.float32)
    h, w = dmg.shape
    size = max(1, min(int(crop_size), h, w))
    if size == h and size == w:
        return 0, 0, size

    score = dmg.copy()
    if alpha_mask is not None and np.asarray(alpha_mask).shape == (h, w):
        score = score + 0.35 * np.clip(np.asarray(alpha_mask, dtype=np.float32), 0.0, 1.0)
    if diff_mag is not None and np.asarray(diff_mag).shape == (h, w):
        score = score + 0.50 * np.clip(np.asarray(diff_mag, dtype=np.float32) * 5.0, 0.0, 1.0)

    if float(score.max()) <= 1e-8:
        return max(0, (w - size) // 2), max(0, (h - size) // 2), size

    integ = np.pad(score.astype(np.float64), ((1, 0), (1, 0)), mode="constant", constant_values=0.0)
    integ = np.cumsum(np.cumsum(integ, axis=0), axis=1)
    win_sums = (
        integ[size : h + 1, size : w + 1]
        - integ[0 : h - size + 1, size : w + 1]
        - integ[size : h + 1, 0 : w - size + 1]
        + integ[0 : h - size + 1, 0 : w - size + 1]
    )
    flat_idx = int(np.argmax(win_sums))
    best_y, best_x = divmod(flat_idx, win_sums.shape[1])
    return int(best_x), int(best_y), int(size)


def _stamp_header_overlay(
    img_u8: np.ndarray,
    lines: Sequence[str],
    *,
    bar_h: int = 44,
    accent_rgb: Tuple[int, int, int] = (220, 60, 60),
) -> np.ndarray:
    pil = Image.fromarray(img_u8, mode="RGB")
    draw = ImageDraw.Draw(pil)
    w, h = pil.size
    bh = min(int(bar_h), max(20, h // 3))
    draw.rectangle([0, 0, w, bh], fill=(14, 14, 18))
    draw.rectangle([0, bh - 3, w, bh], fill=accent_rgb)
    y_cursor = 4
    for ln in lines:
        draw.text((10, y_cursor), str(ln), fill=(245, 245, 245))
        y_cursor += 15
    return np.asarray(pil, dtype=np.uint8)


def _format_triplet_metrics_text(base_rec: Mapping[str, Any], fold0_rec: Mapping[str, Any]) -> str:
    rec_pct = float(fold0_rec["recovery_all_damaged"]) * 100.0
    dcln = float(fold0_rec["delta_lpips_clean"])
    dall = float(fold0_rec["delta_lpips_all"])
    f1_b = float(base_rec["line_f1_1px"])
    f1_p = float(fold0_rec["line_f1_1px"])
    gm = float(fold0_rec["g_mean"])
    return (
        f"Rec {rec_pct:.2f}% | dLPIPS_cln {dcln:+.5f} | dLPIPS_all {dall:+.5f} | "
        f"LineF1 {f1_b:.3f}->{f1_p:.3f} | g_mean {gm:.3f}"
    )


def render_panel_3col_5760x1080(
    base_s10: np.ndarray,
    fold0_pred: np.ndarray,
    gt: np.ndarray,
    *,
    clip_id: str,
    triplet_id: str,
    step: int,
    base_rec: Mapping[str, Any],
    fold0_rec: Mapping[str, Any],
    out_path: Path,
) -> Tuple[Path, Tuple[int, int]]:
    """Render panel 3-kolom lossless `base_s10 | WF29 Fold0 | GT` tepat `3*W x H` (`5760x1080` pada 1080p)."""
    b_u8 = _f32_to_u8(base_s10)
    f_u8 = _f32_to_u8(fold0_pred)
    g_u8 = _f32_to_u8(gt)
    h, w, _ = b_u8.shape

    m_line = _format_triplet_metrics_text(base_rec, fold0_rec)
    col0 = _stamp_header_overlay(
        b_u8,
        [
            f"{clip_id} ({triplet_id}, step={step}) | base_s10 (RIFE v4.26 baseline) | LineF1={float(base_rec['line_f1_1px']):.3f}",
            DIAGNOSTIC_BANNER_LABEL,
        ],
        bar_h=38,
        accent_rgb=(80, 150, 230),
    )
    col1 = _stamp_header_overlay(
        f_u8,
        [
            f"WF29 Fold0 (C3 lam=3.0, tau=0.1) | {m_line}",
            DIAGNOSTIC_BANNER_LABEL,
        ],
        bar_h=38,
        accent_rgb=(220, 60, 60),
    )
    col2 = _stamp_header_overlay(
        g_u8,
        [
            f"GT (Ground Truth 1080p) | n_damaged={int(fold0_rec['n_damaged'])} | n_clean={int(fold0_rec['n_clean'])}",
            DIAGNOSTIC_BANNER_LABEL,
        ],
        bar_h=38,
        accent_rgb=(70, 190, 100),
    )
    panel = np.concatenate([col0, col1, col2], axis=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(panel, mode="RGB").save(str(out_path), format="PNG")
    return out_path, (int(panel.shape[1]), int(panel.shape[0]))


def render_gate_and_diff_maps(
    base_s10: np.ndarray,
    fold0_pred: np.ndarray,
    gt: np.ndarray,
    g_eff: np.ndarray,
    *,
    clip_id: str,
    base_rec: Mapping[str, Any],
    fold0_rec: Mapping[str, Any],
    gate_out_path: Path,
    diff_out_path: Path,
) -> Tuple[Path, Path]:
    """Render peta gate `g_eff` (`WxH`) dan peta selisih (`WxH`) lossless PNG dengan legenda & label."""
    gate_rgb = _apply_inferno_lut(g_eff)
    h, w, _ = gate_rgb.shape

    # Tambah colorbar tipis 16 px di kanan bawah gate map
    cb_w = min(220, max(60, w // 5))
    cb_h = 16
    if h >= 80 and w >= cb_w + 24:
        grad = np.linspace(0.0, 1.0, cb_w, dtype=np.float32)[None, :].repeat(cb_h, axis=0)
        cb_rgb = _apply_inferno_lut(grad)
        y1 = h - 14
        y0 = y1 - cb_h
        x1 = w - 14
        x0 = x1 - cb_w
        gate_rgb[y0:y1, x0:x1] = cb_rgb

    gate_labeled = _stamp_header_overlay(
        gate_rgb,
        [
            f"{clip_id} | Gate Map g_eff [0..1] (lam=3.0, tau=0.1) | "
            f"g_mean={float(fold0_rec['g_mean']):.4f} g_p90={float(fold0_rec['g_p90']):.4f} "
            f"g_frac>0={float(fold0_rec['g_frac_gt_0']):.4f}",
            DIAGNOSTIC_BANNER_LABEL,
        ],
        bar_h=38,
        accent_rgb=(245, 160, 40),
    )
    gate_out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(gate_labeled, mode="RGB").save(str(gate_out_path), format="PNG")

    # Peta selisih: kiri |Fold0 - base_s10| x5 (inferno), kanan error delta vs GT (Hijau=membaik, Merah=memburuk)
    abs_diff_mag = np.mean(np.abs(fold0_pred - base_s10), axis=-1)
    abs_diff_rgb = _apply_inferno_lut(np.clip(abs_diff_mag * 5.0, 0.0, 1.0))
    err_delta_rgb = _render_error_delta_rgb(base_s10, fold0_pred, gt, gain=6.0)

    half_w = w // 2
    left_pil = Image.fromarray(abs_diff_rgb, mode="RGB").resize((half_w, h), Image.BILINEAR)
    right_pil = Image.fromarray(err_delta_rgb, mode="RGB").resize((w - half_w, h), Image.BILINEAR)
    diff_canvas = np.concatenate(
        [np.asarray(left_pil, dtype=np.uint8), np.asarray(right_pil, dtype=np.uint8)], axis=1
    )
    diff_labeled = _stamp_header_overlay(
        diff_canvas,
        [
            f"{clip_id} | Kiri: |Fold0-base_s10|x5 | Kanan: Err vs GT (Hijau=baik, Merah=buruk) | "
            f"{_format_triplet_metrics_text(base_rec, fold0_rec)}",
            DIAGNOSTIC_BANNER_LABEL,
        ],
        bar_h=38,
        accent_rgb=(220, 60, 60),
    )
    diff_out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(diff_labeled, mode="RGB").save(str(diff_out_path), format="PNG")
    return gate_out_path, diff_out_path


def render_zoom512_diag_grid(
    base_s10: np.ndarray,
    fold0_pred: np.ndarray,
    gt: np.ndarray,
    g_eff: np.ndarray,
    crop_box: Tuple[int, int, int],
    *,
    clip_id: str,
    base_rec: Mapping[str, Any],
    fold0_rec: Mapping[str, Any],
    out_path: Path,
) -> Path:
    """Render grid 2x3 crop 1:1 `512x512` (detail karakter/garis + peta gate + selisih) lossless PNG."""
    x0, y0, size = crop_box
    abs_diff_rgb = _apply_inferno_lut(np.clip(np.mean(np.abs(fold0_pred - base_s10), axis=-1) * 5.0, 0.0, 1.0))
    err_delta_rgb = _render_error_delta_rgb(base_s10, fold0_pred, gt, gain=6.0)
    gate_rgb = _apply_inferno_lut(g_eff)

    tiles = [
        (_f32_to_u8(base_s10)[y0 : y0 + size, x0 : x0 + size], f"base_s10 [{x0},{y0} {size}px]"),
        (_f32_to_u8(fold0_pred)[y0 : y0 + size, x0 : x0 + size], "WF29 Fold0 (lam=3.0, tau=0.1)"),
        (_f32_to_u8(gt)[y0 : y0 + size, x0 : x0 + size], "GT (Ground Truth)"),
        (gate_rgb[y0 : y0 + size, x0 : x0 + size], f"Gate g_eff (mean={float(fold0_rec['g_mean']):.3f})"),
        (abs_diff_rgb[y0 : y0 + size, x0 : x0 + size], "|Fold0 - base_s10| x5"),
        (err_delta_rgb[y0 : y0 + size, x0 : x0 + size], "Err vs GT (Hijau=baik, Merah=buruk)"),
    ]

    banner_h = 44
    tile_hdr_h = 26
    tile_w = size
    tile_h = size + tile_hdr_h
    canvas = Image.new("RGB", (tile_w * 3, banner_h + tile_h * 2), (12, 12, 16))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, canvas.width, banner_h], fill=(16, 16, 22))
    draw.rectangle([0, banner_h - 3, canvas.width, banner_h], fill=(220, 60, 60))
    draw.text(
        (10, 5),
        f"{clip_id} Zoom {size}x{size} | {_format_triplet_metrics_text(base_rec, fold0_rec)}",
        fill=(245, 245, 245),
    )
    draw.text((10, 22), DIAGNOSTIC_BANNER_LABEL, fill=(255, 190, 120))

    for idx, (crop_u8, title) in enumerate(tiles):
        r, c = divmod(idx, 3)
        ox = c * tile_w
        oy = banner_h + r * tile_h
        draw.rectangle([ox, oy, ox + tile_w, oy + tile_hdr_h], fill=(22, 22, 28))
        draw.text((ox + 8, oy + 6), title, fill=(240, 240, 240))
        canvas.paste(Image.fromarray(crop_u8, mode="RGB"), (ox, oy + tile_hdr_h))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_path), format="PNG")
    return out_path


def _find_ffmpeg_safe() -> Optional[str]:
    """Cari binary `ffmpeg` secara aman (tidak melempar PermissionError di sandbox terbatas)."""
    found = shutil.which("ffmpeg")
    if found:
        try:
            if Path(found).is_file():
                return found
        except OSError:
            pass
    candidates = [
        Path(r"C:\ffmpeg\bin\ffmpeg.exe"),
        Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe",
    ]
    for cand in candidates:
        try:
            if str(cand) and cand.is_file():
                return str(cand)
        except OSError:
            continue
    return None


def verify_mp4_integrity(
    mp4_path: Path,
    *,
    expected_frames: int,
    expected_wh: Tuple[int, int],
    expected_fps: float,
    reference_first_frame_rgb: np.ndarray,
) -> Dict[str, Any]:
    """Verifikasi baca-ulang MP4: 0 frame hilang, dimensi cocok, durasi cocok, dan urutan warna RGB valid."""
    import cv2

    p = Path(mp4_path)
    if not p.is_file() or p.stat().st_size <= 0:
        raise RuntimeError(f"Berkas MP4 kosong/tidak ditemukan: {p}")

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise RuntimeError(f"Gagal membuka ulang MP4 untuk verifikasi: {p}")

    decoded = 0
    first_rgb: Optional[np.ndarray] = None
    got_wh: Optional[Tuple[int, int]] = None
    reported_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    try:
        while True:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            if decoded == 0:
                got_wh = (int(bgr.shape[1]), int(bgr.shape[0]))
                first_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            decoded += 1
    finally:
        cap.release()

    if decoded != int(expected_frames):
        raise RuntimeError(
            f"Jumlah frame MP4 {p.name} tidak cocok (ada frame hilang): decoded={decoded} != expected={expected_frames}"
        )
    if got_wh != (int(expected_wh[0]), int(expected_wh[1])):
        raise RuntimeError(
            f"Resolusi MP4 {p.name} tidak cocok: got={got_wh} != expected={expected_wh}"
        )
    if reported_fps > 0.0 and abs(reported_fps - float(expected_fps)) > 0.75:
        raise RuntimeError(
            f"FPS MP4 {p.name} melenceng: reported={reported_fps:.3f} != expected={expected_fps:.3f}"
        )

    # Verifikasi urutan warna RGB tidak terbalik (R/B swap check terhadap frame referensi pertama)
    color_diff_rgb = 0.0
    color_diff_swapped = 0.0
    color_order_ok = True
    if first_rgb is not None:
        ref_f = np.asarray(reference_first_frame_rgb, dtype=np.float32)
        dec_f = first_rgb.astype(np.float32)
        color_diff_rgb = float(np.mean(np.abs(dec_f - ref_f)))
        color_diff_swapped = float(np.mean(np.abs(dec_f[:, :, ::-1] - ref_f)))
        # Bila frame referensi punya kontras R vs B nyata (>3.0), diff RGB harus lebih kecil dari swapped
        rb_sep = float(np.mean(np.abs(ref_f[:, :, 0] - ref_f[:, :, 2])))
        if rb_sep > 3.0 and color_diff_rgb > color_diff_swapped + 1.0:
            color_order_ok = False
            raise RuntimeError(
                f"Urutan kanal warna MP4 {p.name} terindikasi terbalik (RGB diff={color_diff_rgb:.2f} > BGR-swap diff={color_diff_swapped:.2f})."
            )

    duration_sec = float(decoded) / float(expected_fps)
    return {
        "path": str(p),
        "sha256": compute_file_sha256(p),
        "size_bytes": int(p.stat().st_size),
        "n_frames": int(decoded),
        "width": int(expected_wh[0]),
        "height": int(expected_wh[1]),
        "fps": float(expected_fps),
        "reported_fps": float(reported_fps),
        "duration_sec": float(duration_sec),
        "color_order_ok": bool(color_order_ok),
        "first_frame_rgb_mae": float(color_diff_rgb),
        "first_frame_swapped_mae": float(color_diff_swapped),
    }


def write_mp4_and_verify(
    frames_rgb: Sequence[np.ndarray],
    out_mp4_path: Path,
    *,
    fps: float,
    prefer_ffmpeg: bool = True,
) -> Dict[str, Any]:
    """Tulis deretan frame RGB uint8 ke MP4 secara atomik (ffmpeg BT.709 H.264 atau fallback OpenCV mp4v) + verifikasi."""
    if not frames_rgb:
        raise ValueError("frames_rgb tidak boleh kosong.")
    h, w, c = frames_rgb[0].shape
    if c != 3:
        raise ValueError(f"Frame MP4 wajib RGB 3 kanal, diterima shape={frames_rgb[0].shape}")
    if (w % 2 != 0) or (h % 2 != 0):
        raise ValueError(f"Dimensi MP4 wajib genap untuk kompatibilitas yuv420p/mp4v, diterima ({w}, {h}).")

    dest = Path(out_mp4_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    encoder_used = ""

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(dest.parent),
            prefix=dest.name + ".",
            suffix=".tmp.mp4",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)

        ff_exe = _find_ffmpeg_safe() if prefer_ffmpeg else None
        wrote_ffmpeg = False
        if ff_exe is not None:
            cmd = [
                ff_exe,
                "-y",
                "-nostdin",
                "-v",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{w}x{h}",
                "-r",
                f"{float(fps):.6f}",
                "-i",
                "pipe:0",
                "-c:v",
                "libx264",
                "-crf",
                "16",
                "-preset",
                "medium",
                "-pix_fmt",
                "yuv420p",
                "-colorspace",
                "bt709",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                "-color_range",
                "tv",
                "-movflags",
                "+faststart",
                str(tmp_path),
            ]
            raw_bytes = b"".join(np.ascontiguousarray(fr, dtype=np.uint8).tobytes() for fr in frames_rgb)
            res = subprocess.run(cmd, input=raw_bytes, capture_output=True, check=False, timeout=180)
            if res.returncode == 0 and tmp_path.is_file() and tmp_path.stat().st_size > 0:
                wrote_ffmpeg = True
                encoder_used = "ffmpeg_libx264_bt709"

        if not wrote_ffmpeg:
            import cv2

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(tmp_path), fourcc, float(fps), (w, h))
            if not writer.isOpened():
                writer.release()
                raise RuntimeError(f"OpenCV VideoWriter gagal dibuka untuk {tmp_path}")
            try:
                for fr in frames_rgb:
                    bgr = cv2.cvtColor(np.ascontiguousarray(fr, dtype=np.uint8), cv2.COLOR_RGB2BGR)
                    writer.write(bgr)
            finally:
                writer.release()
            encoder_used = "opencv_mp4v"

        os.replace(str(tmp_path), str(dest))
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    ver = verify_mp4_integrity(
        dest,
        expected_frames=len(frames_rgb),
        expected_wh=(w, h),
        expected_fps=float(fps),
        reference_first_frame_rgb=frames_rgb[0],
    )
    ver["encoder"] = encoder_used
    return ver


def _resize_rgb_u8(img_u8: np.ndarray, target_wh: Tuple[int, int]) -> np.ndarray:
    tw, th = int(target_wh[0]), int(target_wh[1])
    if img_u8.shape[1] == tw and img_u8.shape[0] == th:
        return img_u8
    return np.asarray(Image.fromarray(img_u8, mode="RGB").resize((tw, th), Image.BILINEAR), dtype=np.uint8)


def render_triplet_recon_gt_mp4_pair(
    img_a: np.ndarray,
    img_c: np.ndarray,
    gt: np.ndarray,
    base_s10: np.ndarray,
    fold0_pred: np.ndarray,
    *,
    clip_id: str,
    idx_a: int,
    idx_b: int,
    idx_c: int,
    step: int,
    base_rec: Mapping[str, Any],
    fold0_rec: Mapping[str, Any],
    out_dir: Path,
    tile_wh: Tuple[int, int],
    n_cycles: int = RECON_GT_CYCLES,
) -> Dict[str, Any]:
    """
    Render MP4 `1x` (24 fps) & `0.25x` (6 fps) untuk **REKONSTRUKSI TRIPLET BER-GT**
    (3 kolom: `base_s10 | WF29 Fold0 | GT`, lengkap dengan overlay metrik terukur).
    """
    tw, th = int(tile_wh[0]), int(tile_wh[1])
    hdr_h = 56
    sub_h = 24
    total_w = tw * 3
    total_h = hdr_h + sub_h + th
    if total_h % 2 != 0:
        total_h += 1

    m_line = _format_triplet_metrics_text(base_rec, fold0_rec)

    def _compose_3col(left: np.ndarray, mid: np.ndarray, right: np.ndarray, state_tag: str) -> np.ndarray:
        canvas = Image.new("RGB", (total_w, total_h), (12, 12, 16))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([0, 0, total_w, hdr_h], fill=(16, 16, 22))
        draw.rectangle([0, hdr_h - 3, total_w, hdr_h], fill=(70, 190, 100))
        draw.text(
            (10, 5),
            f"REKONSTRUKSI TRIPLET BER-GT | {clip_id} (F{idx_a}->F{idx_b}->F{idx_c}, step={step}) | [{state_tag}]",
            fill=(245, 245, 245),
        )
        draw.text((10, 21), m_line, fill=(195, 240, 200))
        draw.text((10, 37), DIAGNOSTIC_BANNER_LABEL, fill=(255, 190, 120))

        cols = [
            (_resize_rgb_u8(_f32_to_u8(left), (tw, th)), "base_s10 (baseline)"),
            (_resize_rgb_u8(_f32_to_u8(mid), (tw, th)), "WF29 Fold0 (lam=3.0, tau=0.1)"),
            (_resize_rgb_u8(_f32_to_u8(right), (tw, th)), "GT (Ground Truth)"),
        ]
        for idx_c_col, (img_tile, title) in enumerate(cols):
            ox = idx_c_col * tw
            draw.rectangle([ox, hdr_h, ox + tw, hdr_h + sub_h], fill=(24, 24, 30))
            draw.text((ox + 8, hdr_h + 5), title, fill=(240, 240, 240))
            canvas.paste(Image.fromarray(img_tile, mode="RGB"), (ox, hdr_h + sub_h))
        return np.asarray(canvas, dtype=np.uint8)

    fr_a = _compose_3col(img_a, img_a, img_a, f"ORIG F{idx_a}")
    fr_b = _compose_3col(base_s10, fold0_pred, gt, f"INTERP vs GT F{idx_b} (step={step})")
    fr_c = _compose_3col(img_c, img_c, img_c, f"ORIG F{idx_c}")

    # Pertahankan cadence selang frame aktual (`step=2` untuk CLIP_0026/0055, `step=1` untuk CLIP_0025)
    hold = max(1, int(step))
    cycle = ([fr_a] * hold) + ([fr_b] * hold) + ([fr_c] * hold) + ([fr_b] * hold)
    all_frames = cycle * max(1, int(n_cycles))

    ver_1x = write_mp4_and_verify(
        all_frames,
        out_dir / f"triplet_recon_gt_{clip_id}_1x.mp4",
        fps=RECON_GT_FPS_1X,
    )
    ver_025x = write_mp4_and_verify(
        all_frames,
        out_dir / f"triplet_recon_gt_{clip_id}_0p25x.mp4",
        fps=RECON_GT_FPS_0P25X,
    )
    return {
        "video_kind": "triplet_reconstruction_with_gt",
        "has_gt": True,
        "has_metric_overlay": True,
        "triplet_indices": [int(idx_a), int(idx_b), int(idx_c)],
        "step": int(step),
        "speed_1x": ver_1x,
        "speed_0p25x": ver_025x,
    }


def decode_contiguous_window_frames(
    data_root: Path,
    row: Mapping[str, Any],
    *,
    window_frames: int = DEFAULT_DEMO_2X_WINDOW_FRAMES,
    dry_run_mock: bool = False,
    mock_hw: Tuple[int, int] = (128, 128),
) -> Tuple[List[int], List[np.ndarray], str]:
    """Dekode jendela frame sumber kontigu (BT.709 RGB float32 [0,1]) di sekitar `idx_B` untuk Demo 2x tanpa GT."""
    ib = int(row.get("idx_B", 1))
    if dry_run_mock:
        n_win = max(3, int(window_frames))
        start_idx = max(0, ib - n_win // 2)
        indices = list(range(start_idx, start_idx + n_win))
        h, w = int(mock_hw[0]), int(mock_hw[1])
        yy, xx = np.meshgrid(np.linspace(0.0, 1.0, h), np.linspace(0.0, 1.0, w), indexing="ij")
        frames: List[np.ndarray] = []
        for k, fidx in enumerate(indices):
            shift = 0.04 * float(k)
            r = np.clip(0.25 + 0.55 * ((xx + shift) % 1.0), 0.0, 1.0)
            g = np.clip(0.20 + 0.50 * yy, 0.0, 1.0)
            b = np.clip(0.30 + 0.45 * np.sin(5.0 * (yy + shift)), 0.0, 1.0)
            frames.append(np.stack([r, g, b], axis=-1).astype(np.float32))
        return indices, frames, "mock_synthetic"

    diag_mod = importlib.import_module("scripts.diag_rife_anime_anatomy")
    clip_p = diag_mod.resolve_source_clip_path(Path(data_root), row)
    if not clip_p.is_file():
        raise FileNotFoundError(f"Video sumber 1080p tidak ditemukan untuk Demo 2x: {clip_p}")

    import cv2

    cap = cv2.VideoCapture(str(clip_p))
    if not cap.isOpened():
        raise RuntimeError(f"Gagal membaca metadata video sumber: {clip_p}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if total_frames < 2:
        raise RuntimeError(f"Video sumber terlalu pendek ({total_frames} frame): {clip_p}")

    n_win = min(max(3, int(window_frames)), total_frames)
    start_idx = max(0, min(ib - n_win // 2, total_frames - n_win))
    indices = list(range(start_idx, start_idx + n_win))

    # Utamakan dekoder BT.709 1-pass identik dengan pipeline evaluasi jika ffmpeg tersedia
    ff_exe = _find_ffmpeg_safe()
    if ff_exe is not None:
        try:
            lib08e = importlib.import_module("scripts.08e_run_dospem_nobg_ft_pilot")
            fp_exe = shutil.which("ffprobe") or str(Path(ff_exe).with_name("ffprobe.exe"))
            frames_u8_map = lib08e._decode_selected_frames_bt709(
                clip_p,
                indices,
                ffmpeg_exe=ff_exe,
                ffprobe_exe=fp_exe if Path(fp_exe).is_file() else None,
            )
            frames_f32 = [frames_u8_map[i].astype(np.float32) / 255.0 for i in indices]
            return indices, frames_f32, "ffmpeg_bt709"
        except Exception:
            pass

    # Fallback OpenCV RGB eksplisit
    cap2 = cv2.VideoCapture(str(clip_p))
    if not cap2.isOpened():
        raise RuntimeError(f"Gagal membuka video sumber untuk fallback decode: {clip_p}")
    want_set = set(indices)
    max_want = max(indices)
    decoded_map: Dict[int, np.ndarray] = {}
    cur = 0
    try:
        while cur <= max_want:
            ok, bgr = cap2.read()
            if not ok or bgr is None:
                break
            if cur in want_set:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                decoded_map[cur] = rgb.astype(np.float32) / 255.0
            cur += 1
    finally:
        cap2.release()
    if len(decoded_map) != len(indices):
        raise RuntimeError(
            f"Short decode pada {clip_p.name}: expected {len(indices)} frame, got {len(decoded_map)}"
        )
    return indices, [decoded_map[i] for i in indices], "opencv_rgb"


def render_demo_2x_nogt_mp4_pair(
    frame_indices: Sequence[int],
    source_frames_f32: Sequence[np.ndarray],
    *,
    clip_id: str,
    models: Mapping[str, Any],
    selector_model: Any,
    tau: float,
    device: str,
    out_dir: Path,
    tile_wh: Tuple[int, int],
    decode_backend: str,
    pair_infer_fn: Optional[Callable[..., Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
) -> Dict[str, Any]:
    """
    Render MP4 `1x` (48 fps) & `0.25x` (12 fps) untuk **DEMO INTERPOLASI 2X SINTETIS TANPA GT**.
    - HANYA 2 kolom (`base_s10 (2x) | WF29 Fold0 (2x)`), TANPA kolom GT dan TANPA overlay metrik GT!
    - Frame diselingi `[ORIG Fk, SYNTH Fk+0.5 (NO GT), ORIG Fk+1, ...]`.
    """
    if len(source_frames_f32) < 2 or len(frame_indices) != len(source_frames_f32):
        raise ValueError("Demo 2x membutuhkan >= 2 frame sumber berurutan dengan panjang indeks identik.")

    infer_fn = pair_infer_fn or run_fold0_pair_inference
    tw, th = int(tile_wh[0]), int(tile_wh[1])
    hdr_h = 56
    sub_h = 24
    total_w = tw * 2
    total_h = hdr_h + sub_h + th
    if total_h % 2 != 0:
        total_h += 1

    f_start = int(frame_indices[0])
    f_end = int(frame_indices[-1])

    def _compose_2col(left: np.ndarray, right: np.ndarray, frame_badge: str, is_synth: bool) -> np.ndarray:
        canvas = Image.new("RGB", (total_w, total_h), (12, 12, 16))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([0, 0, total_w, hdr_h], fill=(16, 16, 22))
        accent = (240, 150, 40) if is_synth else (90, 140, 220)
        draw.rectangle([0, hdr_h - 3, total_w, hdr_h], fill=accent)
        draw.text(
            (10, 5),
            f"DEMO 2X SINTETIS TANPA GT | {clip_id} F{f_start}..F{f_end} | [{frame_badge}]",
            fill=(245, 245, 245),
        )
        draw.text(
            (10, 21),
            "Timestamp t=0.5 sintetis (TANPA Ground Truth — bukan metrik evaluasi triplet)",
            fill=(255, 225, 165),
        )
        draw.text((10, 37), DIAGNOSTIC_BANNER_LABEL, fill=(255, 160, 130))

        cols = [
            (_resize_rgb_u8(_f32_to_u8(left), (tw, th)), "base_s10 (RIFE v4.26 2x)"),
            (_resize_rgb_u8(_f32_to_u8(right), (tw, th)), f"WF29 Fold0 2x (lam=3.0, tau={float(tau):g})"),
        ]
        for idx_col, (tile_u8, title) in enumerate(cols):
            ox = idx_col * tw
            draw.rectangle([ox, hdr_h, ox + tw, hdr_h + sub_h], fill=(24, 24, 30))
            draw.text((ox + 8, hdr_h + 5), title, fill=(240, 240, 240))
            canvas.paste(Image.fromarray(tile_u8, mode="RGB"), (ox, hdr_h + sub_h))
        return np.asarray(canvas, dtype=np.uint8)

    out_frames: List[np.ndarray] = []
    n_synth = 0
    for i in range(len(source_frames_f32) - 1):
        fa = source_frames_f32[i]
        fc = source_frames_f32[i + 1]
        idx_cur = int(frame_indices[i])
        out_frames.append(_compose_2col(fa, fa, f"ORIG F{idx_cur}", is_synth=False))
        base_mid, fold0_mid, _ = infer_fn(
            fa,
            fc,
            models=models,
            selector_model=selector_model,
            tau=float(tau),
            device=device,
        )
        out_frames.append(_compose_2col(base_mid, fold0_mid, f"SYNTH F{idx_cur}+0.5 (NO GT)", is_synth=True))
        n_synth += 1
    out_frames.append(
        _compose_2col(
            source_frames_f32[-1], source_frames_f32[-1], f"ORIG F{int(frame_indices[-1])}", is_synth=False
        )
    )

    ver_1x = write_mp4_and_verify(
        out_frames,
        out_dir / f"demo_2x_nogt_{clip_id}_1x.mp4",
        fps=DEMO_2X_FPS_1X,
    )
    ver_025x = write_mp4_and_verify(
        out_frames,
        out_dir / f"demo_2x_nogt_{clip_id}_0p25x.mp4",
        fps=DEMO_2X_FPS_0P25X,
    )
    return {
        "video_kind": "demo_2x_synthetic_no_gt",
        "has_gt": False,
        "has_metric_overlay": False,
        "source_frame_range": [f_start, f_end],
        "n_source_frames": len(source_frames_f32),
        "n_synthetic_midpoints": int(n_synth),
        "decode_backend": str(decode_backend),
        "speed_1x": ver_1x,
        "speed_0p25x": ver_025x,
    }


# --------------------------------------------------------------------------- Pipeline Utama 30A


def _write_readme_md(summary: Mapping[str, Any], out_path: Path) -> Path:
    lines: List[str] = [
        f"# WF #29 Fold 0 Visual Diagnostics (`30A`) — {DIAGNOSTIC_BANNER_LABEL}",
        "",
        f"- **Checkpoint:** `{summary['checkpoint']['checkpoint_path']}`",
        f"- **Checkpoint SHA-256:** `{summary['checkpoint']['checkpoint_sha256']}`",
        f"- **Konfigurasi:** `pool={summary['pool_name']}`, `lambda_clean={summary['lambda_clean']}`, `tau={summary['tau']}`",
        f"- **Mode:** `dry_run_mock={summary['dry_run_mock']}`, `device={summary['device']}`",
        f"- **Status Paritas JSON Fold 0:** `all_parity_passed={summary['all_parity_passed']}`",
        "",
        "## Pembedaan Jenis Video MP4",
        "1. **`triplet_recon_gt_{clip}_1x.mp4` & `_0p25x.mp4` (`24 fps` / `6 fps`):** Rekonstruksi triplet evaluasi ber-GT (`base_s10 | WF29 Fold0 | GT`, lengkap overlay metrik terukur `Rec`, `dLPIPS_clean`, `LineF1`, `g_mean`).",
        "2. **`demo_2x_nogt_{clip}_1x.mp4` & `_0p25x.mp4` (`48 fps` / `12 fps`):** Demo interpolasi 2x sintetis tanpa GT (`base_s10 2x | WF29 Fold0 2x`, timestamp `t=0.5` antar frame sumber berurutan, tanpa overlay metrik evaluasi).",
        "",
        "## Ringkasan Per Klip",
        "| Clip | Triplet | Step | Rec (%) | dLPIPS_clean | LineF1 (base->Fold0) | g_mean | Parity OK |",
        "|---|---|---:|---:|---:|---|---:|---|",
    ]
    for clip in summary.get("clips", []):
        b = clip["computed_base"]
        f = clip["computed_fold0"]
        par = clip["parity"]
        lines.append(
            f"| `{clip['clip_id']}` | `{clip['triplet_id']}` | {clip['step']} | "
            f"{float(f['recovery_all_damaged']) * 100.0:.2f}% | {float(f['delta_lpips_clean']):+.5f} | "
            f"{float(b['line_f1_1px']):.3f} -> {float(f['line_f1_1px']):.3f} | "
            f"{float(f['g_mean']):.4f} | `{par['passed']}` |"
        )
    lines.append("")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_path.with_suffix(".md.tmp")
    tmp_p.write_text("\n".join(lines), encoding="utf-8")
    os.replace(str(tmp_p), str(out_path))
    return out_path


def render_fold0_diagnostics(
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    ckpt_path: Optional[Path] = None,
    expected_ckpt_sha256: str = EXPECTED_FOLD0_CKPT_SHA256,
    fold0_json_path: Optional[Path] = None,
    manifest_csv: Optional[Path] = None,
    clip_ids: Sequence[str] = DEFAULT_CLIPS,
    out_dir: Optional[Path] = None,
    tau: float = EXPECTED_TAU,
    device: str = "cuda",
    dry_run_mock: bool = False,
    demo_window_frames: Optional[int] = None,
    strict_parity: bool = True,
    build_models_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    run_arms_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Jalankan pipeline render diagnostik Fold 0 WF #29 secara streaming 1 klip/waktu."""
    t0_all = time.perf_counter()
    root_p = Path(data_root)
    ckpt_p = Path(ckpt_path) if ckpt_path is not None else (root_p / EXPECTED_FOLD0_CKPT_REL)
    fold0_json_p = Path(fold0_json_path) if fold0_json_path is not None else (root_p / DEFAULT_FOLD0_JSON_REL)
    manifest_p = Path(manifest_csv) if manifest_csv is not None else (root_p / DEFAULT_MANIFEST_REL)
    safe_out_dir = assert_safe_output_dir(
        Path(out_dir) if out_dir is not None else (root_p / DEFAULT_OUT_DIR_REL),
        data_root=root_p,
    )

    tau_f = float(tau)
    if isinstance(tau, bool) or (not math.isfinite(tau_f)) or tau_f < 0.0 or tau_f >= 1.0:
        raise ValueError(f"tau wajib finite dalam [0.0, 1.0), diterima: {tau}")

    eff_device = "cpu" if bool(dry_run_mock) else str(device)
    if (not bool(dry_run_mock)) and eff_device.startswith("cuda"):
        cache_b_mod.configure_stage_b_cuda_determinism(eff_device)

    # 1) Validasi referensi JSON Fold 0 (wajib pada non-mock; opsional di mock bila file diberikan)
    fold0_ref: Optional[Dict[str, Any]] = None
    if (not bool(dry_run_mock)) or fold0_json_p.is_file():
        fold0_ref = load_and_verify_fold0_reference(
            fold0_json_p,
            expected_pool=EXPECTED_POOL_NAME,
            expected_lambda=EXPECTED_LAMBDA_CLEAN,
            expected_tau=tau_f,
            expected_ckpt_sha256=(None if bool(dry_run_mock) else expected_ckpt_sha256),
            expected_plan_digest=EXPECTED_WF29_PLAN_DIGEST,
            require_non_mock=(not bool(dry_run_mock)),
        )

    # 2) Validasi baris manifest steril (cal32 AKUDAMA_DRIVE saja; tolak G2/hold24/Val/Test)
    allowed_clips = fold0_ref["expected_val_clip_ids"] if (fold0_ref is not None and fold0_ref["expected_val_clip_ids"]) else None
    selected_rows = load_sterile_fold0_manifest_rows(
        manifest_p, clip_ids, allowed_clip_ids=allowed_clips
    )

    # 3) Verifikasi & muat checkpoint Fold 0 (atau model deterministik pada dry_run_mock jika ckpt tidak diberikan)
    if not bool(dry_run_mock):
        selector_model, ckpt_meta = verify_and_load_fold0_checkpoint(
            ckpt_p,
            expected_sha256=expected_ckpt_sha256,
            device=eff_device,
            expected_pool=EXPECTED_POOL_NAME,
            expected_lambda=EXPECTED_LAMBDA_CLEAN,
            expected_plan_digest=EXPECTED_WF29_PLAN_DIGEST,
            require_non_mock=True,
        )
    else:
        if ckpt_path is not None:
            selector_model, ckpt_meta = verify_and_load_fold0_checkpoint(
                ckpt_p,
                expected_sha256=expected_ckpt_sha256,
                device=eff_device,
                expected_pool=EXPECTED_POOL_NAME,
                expected_lambda=EXPECTED_LAMBDA_CLEAN,
                expected_plan_digest=EXPECTED_WF29_PLAN_DIGEST,
                require_non_mock=False,
            )
        else:
            import torch

            torch.manual_seed(30)
            selector_model = selector_b_mod.build_mhss_selector(bias_g=-1.0)
            with torch.no_grad():
                selector_model.source_head.weight.copy_(0.15 * torch.randn_like(selector_model.source_head.weight))
                selector_model.gate_head.weight.copy_(0.25 * torch.randn_like(selector_model.gate_head.weight))
            selector_model = selector_model.to(eff_device)
            selector_model.eval()
            ckpt_meta = {
                "checkpoint_path": "MOCK_IN_MEMORY",
                "checkpoint_sha256": "MOCK_IN_MEMORY",
                "plan_digest_locked": EXPECTED_WF29_PLAN_DIGEST,
                "selector_arch_version": selector_b_mod.SELECTOR_ARCH_VERSION,
                "selector_norm_type": selector_b_mod.SELECTOR_NORM_TYPE,
                "res_block_scale": float(selector_b_mod.RES_BLOCK_SCALE),
                "aux_gate_bce_weights": {
                    "pos": float(selector_b_mod.AUX_GATE_BCE_W_POS),
                    "neg": float(selector_b_mod.AUX_GATE_BCE_W_NEG),
                },
                "pool_name": EXPECTED_POOL_NAME,
                "lambda_clean": float(EXPECTED_LAMBDA_CLEAN),
                "bias_g": -1.0,
                "param_count": selector_b_mod.count_selector_parameters(selector_model),
                "dry_run_mock": True,
            }

    # 4) Bangun model RIFE/RAFT/LPIPS beku
    models_builder = build_models_fn or arms_v4_mod.build_precheck_v4_models
    models = models_builder(data_root=root_p, device=eff_device, dry_run_mock=bool(dry_run_mock))

    safe_out_dir.mkdir(parents=True, exist_ok=True)
    frames_root = safe_out_dir / "frames"
    frames_root.mkdir(parents=True, exist_ok=True)

    win_frames = (
        int(demo_window_frames)
        if demo_window_frames is not None
        else (MOCK_DEMO_2X_WINDOW_FRAMES if bool(dry_run_mock) else DEFAULT_DEMO_2X_WINDOW_FRAMES)
    )

    clip_summaries: List[Dict[str, Any]] = []
    all_parity_passed = True

    for row in selected_rows:
        t0_clip = time.perf_counter()
        cid = str(row["clip_id"]).strip()
        tid = str(row["triplet_id"]).strip()
        ia, ib, ic = int(row["idx_A"]), int(row["idx_B"]), int(row["idx_C"])
        step = int(row.get("step", max(1, ib - ia)))

        eval_out = evaluate_fold0_triplet_identical(
            row,
            models=models,
            selector_model=selector_model,
            data_root=root_p,
            device=eff_device,
            tau=tau_f,
            pool_name=EXPECTED_POOL_NAME,
            dry_run_mock=bool(dry_run_mock),
            run_arms_fn=run_arms_fn,
        )

        img_a = eval_out["img_a"]
        img_c = eval_out["img_c"]
        gt = eval_out["gt"]
        base_s10 = eval_out["base_s10"]
        fold0_pred = eval_out["fold0_pred"]
        g_eff = eval_out["g_eff"]
        damaged_mask = eval_out["damaged_mask"]
        alpha_mask = eval_out["alpha_mask"]
        base_rec = eval_out["base_record"]
        fold0_rec = eval_out["fold0_record"]

        ref_b = fold0_ref["base_by_clip"].get(cid) if fold0_ref is not None else None
        ref_f = fold0_ref["fold0_by_clip"].get(cid) if fold0_ref is not None else None
        parity = verify_clip_metric_parity(base_rec, fold0_rec, ref_b, ref_f, tol=PARITY_FLOAT_TOL)
        if not bool(dry_run_mock):
            if not parity["passed"]:
                all_parity_passed = False
                if strict_parity:
                    raise RuntimeError(
                        f"Paritas metrik Fold 0 gagal untuk {cid}: {parity['failures']}"
                    )
        else:
            # Pada mode mock tanpa checkpoint riil, jangan blokir oleh paritas GPU riil
            all_parity_passed = bool(all_parity_passed and parity["passed"])

        # A) PNG lossless individual (native 1920x1080 pada non-mock)
        clip_frames_dir = frames_root / cid
        clip_frames_dir.mkdir(parents=True, exist_ok=True)
        raw_png_map: Dict[str, str] = {}
        for name_k, arr in (
            ("img_a", img_a),
            ("img_c", img_c),
            ("gt", gt),
            ("base_s10", base_s10),
            ("fold0_wf29", fold0_pred),
        ):
            fp = clip_frames_dir / f"{name_k}.png"
            Image.fromarray(_f32_to_u8(arr), mode="RGB").save(str(fp), format="PNG")
            raw_png_map[name_k] = str(fp)

        # B) Panel 3-kolom 5760x1080 (`base_s10 | WF29 Fold0 | GT`)
        panel_path, panel_wh = render_panel_3col_5760x1080(
            base_s10,
            fold0_pred,
            gt,
            clip_id=cid,
            triplet_id=tid,
            step=step,
            base_rec=base_rec,
            fold0_rec=fold0_rec,
            out_path=safe_out_dir / f"panel_3col_{cid}.png",
        )

        # C) Peta gate & peta selisih
        gate_path, diff_path = render_gate_and_diff_maps(
            base_s10,
            fold0_pred,
            gt,
            g_eff,
            clip_id=cid,
            base_rec=base_rec,
            fold0_rec=fold0_rec,
            gate_out_path=safe_out_dir / f"gate_map_{cid}.png",
            diff_out_path=safe_out_dir / f"diff_map_{cid}.png",
        )

        # D) Zoom 512x512 detail karakter & garis
        abs_diff_mag = np.mean(np.abs(fold0_pred - base_s10), axis=-1)
        crop_box = find_densest_detail_crop_box(
            damaged_mask,
            alpha_mask=alpha_mask,
            diff_mag=abs_diff_mag,
            crop_size=512,
        )
        zoom_path = render_zoom512_diag_grid(
            base_s10,
            fold0_pred,
            gt,
            g_eff,
            crop_box,
            clip_id=cid,
            base_rec=base_rec,
            fold0_rec=fold0_rec,
            out_path=safe_out_dir / f"zoom512_{cid}.png",
        )

        # E) MP4 Set A: Rekonstruksi triplet ber-GT (`1x` & `0.25x`)
        recon_tile_wh = (128, 128) if bool(dry_run_mock) else (640, 360)
        recon_mp4_info = render_triplet_recon_gt_mp4_pair(
            img_a,
            img_c,
            gt,
            base_s10,
            fold0_pred,
            clip_id=cid,
            idx_a=ia,
            idx_b=ib,
            idx_c=ic,
            step=step,
            base_rec=base_rec,
            fold0_rec=fold0_rec,
            out_dir=safe_out_dir,
            tile_wh=recon_tile_wh,
            n_cycles=(2 if bool(dry_run_mock) else RECON_GT_CYCLES),
        )

        # F) MP4 Set B: Demo 2x sintetis TANPA GT (`1x` & `0.25x`)
        src_h, src_w = int(img_a.shape[0]), int(img_a.shape[1])
        win_indices, win_frames_f32, decode_backend = decode_contiguous_window_frames(
            root_p,
            row,
            window_frames=win_frames,
            dry_run_mock=bool(dry_run_mock),
            mock_hw=(src_h, src_w),
        )
        demo_tile_wh = (128, 128) if bool(dry_run_mock) else (960, 540)
        demo_mp4_info = render_demo_2x_nogt_mp4_pair(
            win_indices,
            win_frames_f32,
            clip_id=cid,
            models=models,
            selector_model=selector_model,
            tau=tau_f,
            device=eff_device,
            out_dir=safe_out_dir,
            tile_wh=demo_tile_wh,
            decode_backend=decode_backend,
        )

        clip_summaries.append(
            {
                "clip_id": cid,
                "triplet_id": tid,
                "series": str(row["Series_Group_ID"]),
                "dev_split": str(row["dev_split"]),
                "step": step,
                "triplet_indices": [ia, ib, ic],
                "native_wh": [src_w, src_h],
                "zoom512_box_xy_size": [int(crop_box[0]), int(crop_box[1]), int(crop_box[2])],
                "computed_base": base_rec,
                "computed_fold0": fold0_rec,
                "reference_fold0": ref_f,
                "parity": parity,
                "outputs": {
                    "frames_dir": str(clip_frames_dir),
                    "raw_pngs": raw_png_map,
                    "panel_3col_png": str(panel_path),
                    "panel_3col_wh": [int(panel_wh[0]), int(panel_wh[1])],
                    "gate_map_png": str(gate_path),
                    "diff_map_png": str(diff_path),
                    "zoom512_png": str(zoom_path),
                    "mp4_triplet_recon_gt": recon_mp4_info,
                    "mp4_demo_2x_nogt": demo_mp4_info,
                },
                "elapsed_sec": float(time.perf_counter() - t0_clip),
            }
        )

        del eval_out, img_a, img_c, gt, base_s10, fold0_pred, g_eff, win_frames_f32
        _cleanup_cuda(eff_device)

    summary = _sanitize_for_json(
        {
            "banner_label": DIAGNOSTIC_BANNER_LABEL,
            "is_negative_experiment": True,
            "pool_name": EXPECTED_POOL_NAME,
            "lambda_clean": float(EXPECTED_LAMBDA_CLEAN),
            "tau": tau_f,
            "dry_run_mock": bool(dry_run_mock),
            "device": eff_device,
            "data_root": str(root_p),
            "manifest_csv": str(manifest_p),
            "fold0_json_path": str(fold0_json_p) if fold0_ref is not None else None,
            "fold0_json_sha256": fold0_ref["json_sha256"] if fold0_ref is not None else None,
            "out_dir": str(safe_out_dir),
            "checkpoint": ckpt_meta,
            "n_clips_rendered": len(clip_summaries),
            "all_parity_passed": bool(all_parity_passed),
            "total_elapsed_sec": float(time.perf_counter() - t0_all),
            "clips": clip_summaries,
        }
    )
    summary_path = _write_json_atomic(summary, safe_out_dir / "render_summary.json")
    readme_path = _write_readme_md(summary, safe_out_dir / "README_WF29_FOLD0_DIAG.md")
    summary["summary_path"] = str(summary_path)
    summary["readme_path"] = str(readme_path)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Render diagnostik Fold 0 WF #29 (C3 lam=3.0, tau=0.1) — "
            "panel 5760x1080, zoom 512, gate/diff map, MP4 triplet ber-GT & Demo 2x tanpa GT."
        )
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT, help="Root repo VFI Animasi 2D.")
    parser.add_argument("--ckpt", type=Path, default=None, help="Path checkpoint C3_lam3.0_fold0_AKUDAMA_DRIVE.pt.")
    parser.add_argument(
        "--expected-ckpt-sha256",
        type=str,
        default=EXPECTED_FOLD0_CKPT_SHA256,
        help="SHA-256 wajib checkpoint Fold 0.",
    )
    parser.add_argument("--fold0-json", type=Path, default=None, help="Path stage1_loso_c3_fold0.json.")
    parser.add_argument("--manifest", type=Path, default=None, help="Path dev56_locked_manifest.csv.")
    parser.add_argument(
        "--clips",
        type=str,
        default=",".join(DEFAULT_CLIPS),
        help="Daftar clip_id AKUDAMA_DRIVE dipisahkan koma (default: CLIP_0026,CLIP_0055,CLIP_0025).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Direktori output visual (default: 08_VISUAL_COMPARISON/WF29_FOLD0_DIAG).",
    )
    parser.add_argument("--tau", type=float, default=EXPECTED_TAU, help="Ambang dead-zone tau (default: 0.1).")
    parser.add_argument("--device", type=str, default="cuda", choices=("cuda", "cpu"), help="Device inferensi.")
    parser.add_argument(
        "--demo-window-frames",
        type=int,
        default=None,
        help="Jumlah frame sumber kontigu untuk Demo 2x tanpa GT (default: 25 non-mock, 5 mock).",
    )
    parser.add_argument(
        "--no-strict-parity",
        action="store_true",
        help="Jangan gagalkan proses bila paritas angka melampaui toleransi (tetap dicatat di JSON).",
    )
    parser.add_argument(
        "--dry-run-mock",
        action="store_true",
        help="Mode CPU mock deterministik untuk uji unit tanpa GPU.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    clip_list = [c.strip() for c in str(args.clips).split(",") if c.strip()]
    summary = render_fold0_diagnostics(
        data_root=args.data_root,
        ckpt_path=args.ckpt,
        expected_ckpt_sha256=str(args.expected_ckpt_sha256),
        fold0_json_path=args.fold0_json,
        manifest_csv=args.manifest,
        clip_ids=clip_list,
        out_dir=args.out_dir,
        tau=float(args.tau),
        device=str(args.device),
        dry_run_mock=bool(args.dry_run_mock),
        demo_window_frames=args.demo_window_frames,
        strict_parity=(not bool(args.no_strict_parity)),
    )
    print(
        f"[30A] Render Fold 0 selesai: {summary['n_clips_rendered']} klip -> {summary['out_dir']} "
        f"(all_parity_passed={summary['all_parity_passed']}, elapsed={summary['total_elapsed_sec']:.2f}s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
