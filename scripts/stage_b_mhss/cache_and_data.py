"""Paket 27A (WF #27 Rev 2 — Tahap B `MHSSSelector`): Loader CAL4 steril, wrapper hflip+flow, cache crop 448^2 FP16 terisolasi GT, paritas FP16/FP32, & sampler seimbang seri.

Aturan wajib:
- 0 edit pada berkas produksi/beku/WF #25/#26 eksisting.
- Mengimpor DAMAGED_LPIPS_THRESH (0.35) & RECOVERED_REL_DROP (0.20) langsung dari `scripts.precheck_v3.metrics_g1_v3`.
- Lazy import penuh untuk `torch` (`torch_on_import == False`).
- 0 statement `assert` di kode produksi.
- Namespace `inputs/` (0-GT) terpisah mutlak dari `supervision/` (GT + 7 LPIPS + 3 mask boolean).
"""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from scripts.precheck_v3.data_and_models import (
    DEFAULT_DATA_ROOT,
    DEFAULT_PRETRAINED_REL,
    DEV_CAL_SERIES,
    FORBIDDEN_EVAL_SERIES,
    FORBIDDEN_HOLDOUT_G2_SERIES,
    _extract_row_series,
    _sha256_bytes,
    _synthesize_mock_triplet,
    _write_json_atomic,
    assert_sterile_dev_rows,
)
from scripts.precheck_v3.metrics_g1_v3 import (
    DAMAGED_LPIPS_THRESH,
    RECOVERED_REL_DROP,
)
from scripts.precheck_v4.multiscale_arms import (
    BLOCK_IDX_C4B,
    PAD_C4B,
    PAD_S10,
    SCALE_C4B,
    SCALE_S10,
    build_precheck_v4_models,
)

# --------------------------------------------------------------------------- Konstanta Publik Wajib

PLAN_DIGEST_LOCKED: str = "afa6d523b0bfabdf969a88cba2745f96d398f1a850b4a873e2b9720db67645f2"

DEFAULT_CACHE_DIR: Path = Path(r"./cache/wf27_stageb")
DEFAULT_TRAIN_MANIFEST_REL: Path = Path("05_PATCHES_576_V3_CLEAN/train_v3_clean_manifest.csv")
DEFAULT_DEV56_MANIFEST_REL: Path = Path("07_EVAL_RESULTS/wf26_precheck_multiscale_v4/dev56_locked_manifest.csv")

DEFAULT_CROP_SIZE: int = 448
FALLBACK_CROP_SIZE: int = 384
CROPS_PER_TRIPLET: int = 2
CROP_ORIGIN_ALIGN: int = 2
DEFAULT_SEED: int = 42

EXPECTED_CAL4_STERILE_ROWS: int = 1703
EXPECTED_CAL4_STERILE_CLIPS: int = 764

# Konsensus 4/4 tim inti (konfigurasi B'): kunci determinisme cuDNN tanpa torch.use_deterministic_algorithms(True)
STAGE_B_CUDA_DETERMINISM_CONFIG: Dict[str, bool] = {
    "cudnn_deterministic": True,
    "cudnn_benchmark": False,
    "cudnn_allow_tf32": True,
    "cuda_matmul_allow_tf32": False,
}

CUDA_DETERMINISM_CANONICAL_KEYS: Tuple[str, ...] = (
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


def canonical_cuda_determinism_metadata(det_info: Mapping[str, Any]) -> Dict[str, Any]:
    """Ekstrak 9 field kanonik cuda_determinism (tanpa previous_state) untuk fingerprint & validasi gate."""
    return {k: det_info.get(k) for k in CUDA_DETERMINISM_CANONICAL_KEYS}


def configure_stage_b_cuda_determinism(
    device: str = "cpu",
    *,
    dry_run_mock: bool = False,
) -> Dict[str, Any]:
    """Idempoten & lazy-torch: terapkan konfigurasi B' pada CUDA riil dengan readback wajib; NO-OP pada CPU/mock."""
    dev_str = str(device).strip().lower()
    is_cuda_real = (not bool(dry_run_mock)) and dev_str.startswith("cuda")
    if not is_cuda_real:
        return {
            "active": False,
            "device_type": "cpu",
            "cudnn_deterministic": None,
            "cudnn_benchmark": None,
            "cudnn_allow_tf32": None,
            "cuda_matmul_allow_tf32": None,
            "torch_version": None,
            "cudnn_version": None,
            "gpu_name": None,
            "previous_state": None,
        }

    import torch

    previous_state = {
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
    }

    torch.backends.cudnn.deterministic = bool(STAGE_B_CUDA_DETERMINISM_CONFIG["cudnn_deterministic"])
    torch.backends.cudnn.benchmark = bool(STAGE_B_CUDA_DETERMINISM_CONFIG["cudnn_benchmark"])
    torch.backends.cudnn.allow_tf32 = bool(STAGE_B_CUDA_DETERMINISM_CONFIG["cudnn_allow_tf32"])
    torch.backends.cuda.matmul.allow_tf32 = bool(STAGE_B_CUDA_DETERMINISM_CONFIG["cuda_matmul_allow_tf32"])

    actual = {
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
    }
    mismatches = {
        k: {"expected": STAGE_B_CUDA_DETERMINISM_CONFIG[k], "actual": actual[k]}
        for k in STAGE_B_CUDA_DETERMINISM_CONFIG
        if actual[k] is not STAGE_B_CUDA_DETERMINISM_CONFIG[k]
    }
    if mismatches:
        raise RuntimeError(
            f"Readback konfigurasi determinisme CUDA B' tidak cocok (fail-closed): {mismatches}"
        )

    torch_ver = str(getattr(torch, "__version__", "unknown"))
    cudnn_ver_raw = torch.backends.cudnn.version() if hasattr(torch.backends.cudnn, "version") else None
    cudnn_ver = int(cudnn_ver_raw) if cudnn_ver_raw is not None else None
    gpu_name: Optional[str] = None
    try:
        if hasattr(torch, "cuda") and torch.cuda.is_available():
            gpu_name = str(torch.cuda.get_device_name(0))
    except Exception:
        gpu_name = None

    return {
        "active": True,
        "device_type": "cuda",
        "cudnn_deterministic": actual["cudnn_deterministic"],
        "cudnn_benchmark": actual["cudnn_benchmark"],
        "cudnn_allow_tf32": actual["cudnn_allow_tf32"],
        "cuda_matmul_allow_tf32": actual["cuda_matmul_allow_tf32"],
        "torch_version": torch_ver,
        "cudnn_version": cudnn_ver,
        "gpu_name": gpu_name,
        "previous_state": previous_state,
    }

INPUT_NPZ_KEYS: Tuple[str, ...] = (
    "img_a",
    "img_c",
    "base_s10",
    "w0_s10",
    "w1_s10",
    "w0_c4b",
    "w1_c4b",
    "w0_flip",
    "w1_flip",
    "mask_s10",
    "mask_c4b",
    "mask_flip",
    "flow_s10",
    "flow_c4b",
    "flow_flip",
)

SUPERVISION_NPZ_KEYS: Tuple[str, ...] = (
    "gt",
    "lpips_base",
    "lpips_w0_s10",
    "lpips_w1_s10",
    "lpips_w0_c4b",
    "lpips_w1_c4b",
    "lpips_w0_flip",
    "lpips_w1_flip",
    "damaged_mask_u8",
    "selector_valid_c3_u8",
    "selector_valid_c5_u8",
)

_FORBIDDEN_DIR_PREFIXES: Tuple[str, ...] = (
    "02_",
    "05_",
    "06_",
    "wf25_",
    "wf26_",
    "m1_diag_anatomy_80",
    "stage_c2_rife_ablation",
)
_FORBIDDEN_DIR_EXACT: Tuple[str, ...] = (
    "model",
    "scripts",
    "tests",
    "val",
    "test",
    "val_1080p",
    "test_1080p",
    "val_v3_clean",
    "test_v3_clean",
)


# --------------------------------------------------------------------------- 1. Guard Direktori & Loader CAL4 Steril


def assert_safe_stage_b_dir(
    path: Path,
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
) -> Path:
    """Tolak `..` traversal dan seluruh direktori produksi/beku/WF #25/#26; izinkan `./cache/*`, `wf27_*`, & tempdir."""
    raw_p = Path(path)
    if ".." in raw_p.parts:
        raise ValueError(f"Path traversal '..' terlarang pada direktori Stage B: {path}")

    p_abs = raw_p if raw_p.is_absolute() else (Path(data_root) / raw_p)
    resolved = p_abs.resolve()
    root_resolved = Path(data_root).resolve()

    if resolved == root_resolved:
        raise ValueError(f"Direktori Stage B tidak boleh sama dengan data_root: {resolved}")

    try:
        check_parts = [part.lower() for part in resolved.relative_to(root_resolved).parts]
    except ValueError:
        check_parts = [part.lower() for part in resolved.parts]

    for part in check_parts:
        if part in _FORBIDDEN_DIR_EXACT:
            raise ValueError(f"Direktori Stage B mengarah ke folder terlarang ({part!r}): {resolved}")
        for pref in _FORBIDDEN_DIR_PREFIXES:
            if part.startswith(pref):
                raise ValueError(f"Direktori Stage B mengarah ke folder beku/eksperimen lama ({pref!r}): {resolved}")

    return resolved


def _read_csv_utf8_sig(path: Path) -> List[Dict[str, str]]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Berkas CSV tidak ditemukan: {p}")
    with p.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        return [
            {str(k).lstrip("\ufeff"): ("" if v is None else str(v)) for k, v in row.items() if k is not None}
            for row in reader
        ]


def load_sterile_cal4_train_rows(
    data_root: Path = DEFAULT_DATA_ROOT,
    *,
    train_manifest_csv: Optional[Path] = None,
    dev56_manifest_csv: Optional[Path] = None,
    enforce_exact_counts: bool = True,
) -> List[Dict[str, Any]]:
    """Muat tepat `1.703` triplet / `764` klip steril CAL4 (eksklusi seluruh `clip_id` dev56 & tolak G2/Val/Test)."""
    root_p = Path(data_root)
    train_p = Path(train_manifest_csv) if train_manifest_csv is not None else (root_p / DEFAULT_TRAIN_MANIFEST_REL)
    dev56_p = Path(dev56_manifest_csv) if dev56_manifest_csv is not None else (root_p / DEFAULT_DEV56_MANIFEST_REL)

    train_rows = _read_csv_utf8_sig(train_p)
    dev56_rows = _read_csv_utf8_sig(dev56_p)
    if not train_rows:
        raise ValueError(f"Manifest train kosong: {train_p}")
    if not dev56_rows:
        raise ValueError(f"Manifest dev56 kosong: {dev56_p}")

    # Tolak keras bila manifest sumber terkontaminasi seri Val/Test
    val_test_only = FORBIDDEN_EVAL_SERIES - FORBIDDEN_HOLDOUT_G2_SERIES
    for idx, r in enumerate(train_rows):
        sg_raw = _extract_row_series(r)
        if sg_raw in val_test_only:
            raise ValueError(f"Kebocoran seri Val/Test di manifest train baris {idx}: {sg_raw!r}")

    dev56_cids = {str(r.get("clip_id", "")).strip() for r in dev56_rows if str(r.get("clip_id", "")).strip()}
    dev56_tids = {str(r.get("triplet_id", "")).strip() for r in dev56_rows if str(r.get("triplet_id", "")).strip()}
    cal_set = set(DEV_CAL_SERIES)

    filtered: List[Dict[str, Any]] = []
    for r in train_rows:
        sg = _extract_row_series(r)
        if sg not in cal_set:
            continue
        cid = str(r.get("clip_id", "")).strip()
        tid = str(r.get("triplet_id", "")).strip()
        if not cid or not tid:
            continue
        if cid in dev56_cids or tid in dev56_tids:
            continue
        filtered.append(dict(r))

    assert_sterile_dev_rows(filtered, strict_reject_g2=True)
    filtered.sort(key=lambda r: str(r.get("triplet_id", "")))

    unique_cids = {str(r["clip_id"]).strip() for r in filtered}
    if enforce_exact_counts:
        if len(filtered) != EXPECTED_CAL4_STERILE_ROWS:
            raise ValueError(
                f"Jumlah baris CAL4 steril wajib tepat {EXPECTED_CAL4_STERILE_ROWS}, ditemukan {len(filtered)}."
            )
        if len(unique_cids) != EXPECTED_CAL4_STERILE_CLIPS:
            raise ValueError(
                f"Jumlah clip_id unik CAL4 steril wajib tepat {EXPECTED_CAL4_STERILE_CLIPS}, ditemukan {len(unique_cids)}."
            )

    return filtered


# --------------------------------------------------------------------------- 2. Wrapper hflip dengan Unflip + Negasi dx Flow


def run_hflip_rife_s10_with_flow(
    rife_s10_fn: Callable[..., Dict[str, np.ndarray]],
    img_a: np.ndarray,
    img_c: np.ndarray,
    timestep: float = 0.5,
) -> Dict[str, np.ndarray]:
    """Balik horizontal input -> jalankan `rife_s10_fn` -> kembalikan `pred, w0, w1, mask, flow` ke koordinat asli (negasi `dx`)."""
    a = np.asarray(img_a, dtype=np.float32)
    c = np.asarray(img_c, dtype=np.float32)
    a_f = np.ascontiguousarray(a[:, ::-1, :], dtype=np.float32)
    c_f = np.ascontiguousarray(c[:, ::-1, :], dtype=np.float32)

    out = rife_s10_fn(a_f, c_f, float(timestep))
    pred_u = np.ascontiguousarray(np.asarray(out["pred"], dtype=np.float32)[:, ::-1, :], dtype=np.float32)
    w0_u = np.ascontiguousarray(np.asarray(out["w0"], dtype=np.float32)[:, ::-1, :], dtype=np.float32)
    w1_u = np.ascontiguousarray(np.asarray(out["w1"], dtype=np.float32)[:, ::-1, :], dtype=np.float32)

    mask_raw = np.asarray(out["mask"], dtype=np.float32)
    if mask_raw.ndim == 2:
        mask_u = np.ascontiguousarray(mask_raw[:, ::-1], dtype=np.float32)
    elif mask_raw.ndim == 3:
        mask_u = np.ascontiguousarray(mask_raw[:, ::-1, :], dtype=np.float32)
    else:
        raise ValueError(f"Shape mask tidak didukung pada run_hflip_rife_s10_with_flow: {mask_raw.shape}")

    flow_raw = np.asarray(out["flow"], dtype=np.float32)
    if flow_raw.ndim != 3 or flow_raw.shape[0] != 4:
        raise ValueError(f"flow wajib shape (4, H, W), diterima {flow_raw.shape}")
    flow_u = np.ascontiguousarray(flow_raw[:, :, ::-1].copy(), dtype=np.float32)
    flow_u[0] = -flow_u[0]
    flow_u[2] = -flow_u[2]

    return {
        "pred": pred_u,
        "w0": w0_u,
        "w1": w1_u,
        "mask": mask_u,
        "flow": flow_u,
    }


# --------------------------------------------------------------------------- 3. Pemilihan Koordinat Crop Deterministik


def select_deterministic_crop_coords(
    img_h: int,
    img_w: int,
    w0_s10: np.ndarray,
    w1_s10: np.ndarray,
    *,
    triplet_id: str,
    crop_size: int = DEFAULT_CROP_SIZE,
    seed: int = DEFAULT_SEED,
) -> List[Tuple[int, int]]:
    """Pilih tepat 2 koordinat crop `(y0, x0)` genap (`% 2 == 0`) secara deterministik & 100% independen dari `C4b`/`hflip`."""
    h = int(img_h)
    w = int(img_w)
    cs = int(crop_size)
    if cs <= 0 or h < cs or w < cs:
        raise ValueError(f"Dimensi gambar ({h}, {w}) wajib >= crop_size ({cs}) > 0.")
    if (h % CROP_ORIGIN_ALIGN) != 0 or (w % CROP_ORIGIN_ALIGN) != 0 or (cs % CROP_ORIGIN_ALIGN) != 0:
        raise ValueError(
            f"Dimensi gambar ({h}, {w}) dan crop_size ({cs}) wajib kelipatan {CROP_ORIGIN_ALIGN} (genap) "
            f"untuk mencegah pergeseran fase upsample half-res."
        )

    seed_key = f"{int(seed)}:{str(triplet_id)}:{cs}".encode("utf-8")
    rng_seed = int(hashlib.sha256(seed_key).hexdigest()[:16], 16)
    rng = np.random.default_rng(rng_seed)

    max_y_even = (h - cs) & ~1
    max_x_even = (w - cs) & ~1

    # Crop 0: acak uniform kelipatan 2 (menjaga representasi area bersih)
    y0_0 = int(rng.integers(0, max_y_even // 2 + 1)) * 2
    x0_0 = int(rng.integers(0, max_x_even // 2 + 1)) * 2

    # Crop 1: berbobot rata-rata |w0_s10 - w1_s10| per jendela (grid stride 16 genap via integral image)
    wa = np.asarray(w0_s10, dtype=np.float32)
    wc = np.asarray(w1_s10, dtype=np.float32)
    if wa.shape[:2] != (h, w) or wc.shape[:2] != (h, w):
        raise ValueError(f"Shape w0_s10/w1_s10 ({wa.shape}, {wc.shape}) tidak cocok dengan ({h}, {w}).")

    diff = np.mean(np.abs(wa - wc), axis=-1).astype(np.float64)
    integ = np.pad(diff, ((1, 0), (1, 0)), mode="constant", constant_values=0.0)
    integ = np.cumsum(np.cumsum(integ, axis=0), axis=1)

    stride = 16
    ys = list(range(0, max_y_even + 1, stride))
    if not ys or ys[-1] != max_y_even:
        ys.append(max_y_even)
    xs = list(range(0, max_x_even + 1, stride))
    if not xs or xs[-1] != max_x_even:
        xs.append(max_x_even)

    y_arr = np.asarray(ys, dtype=np.int32)
    x_arr = np.asarray(xs, dtype=np.int32)
    win_sums = (
        integ[y_arr[:, None] + cs, x_arr[None, :] + cs]
        - integ[y_arr[:, None], x_arr[None, :] + cs]
        - integ[y_arr[:, None] + cs, x_arr[None, :]]
        + integ[y_arr[:, None], x_arr[None, :]]
    )
    flat_w = np.maximum(win_sums.reshape(-1), 0.0)
    total_w = float(np.sum(flat_w))
    if not math.isfinite(total_w) or total_w <= 1e-12:
        y0_1 = int(rng.integers(0, max_y_even // 2 + 1)) * 2
        x0_1 = int(rng.integers(0, max_x_even // 2 + 1)) * 2
    else:
        probs = flat_w / total_w
        chosen = int(rng.choice(flat_w.size, p=probs))
        gy, gx = divmod(chosen, len(xs))
        y0_1 = int(ys[gy])
        x0_1 = int(xs[gx])

    return [(y0_0, x0_0), (y0_1, x0_1)]


# --------------------------------------------------------------------------- 4. Builder Model Ekstraktor (0 RAFT, 0 Duplikasi VRAM)


def build_stage_b_extractor_models(
    data_root: Path = DEFAULT_DATA_ROOT,
    device: str = "cpu",
    *,
    dry_run_mock: bool = False,
) -> Dict[str, Any]:
    """Muat HANYA `flownet.pkl` (1 instance bersama `s10` + `C4b`, `torch.no_grad()`) + VGG LPIPS (0 RAFT)."""
    root_p = Path(data_root)
    det_before = configure_stage_b_cuda_determinism(device=device, dry_run_mock=bool(dry_run_mock))
    if dry_run_mock:
        m = build_precheck_v4_models(data_root=root_p, device="cpu", dry_run_mock=True)
        m["checkpoints"] = dict(m.get("checkpoints", {}))
        m["checkpoints"]["pretrained_flownet_sha256"] = "dry_run_mock"
        m["cuda_determinism"] = canonical_cuda_determinism_metadata(det_before)
        return m

    pretrained_p = root_p / DEFAULT_PRETRAINED_REL
    if not pretrained_p.is_file():
        raise FileNotFoundError(f"Checkpoint lokal RIFE pretrained tidak ditemukan: {pretrained_p}")
    flownet_sha = _sha256_bytes(pretrained_p.read_bytes())

    import torch
    from scripts.diag_rife_anime_anatomy import (
        _default_lpips_spatial_fn,
        load_ifnet_checkpoint_strict,
    )
    from scripts.precheck_v4.multiscale_arms import _make_real_multiscale_runner

    dev = torch.device(str(device))
    flownet = load_ifnet_checkpoint_strict(pretrained_p, dev)
    flownet.eval()

    rife_s10_fn = _make_real_multiscale_runner(
        flownet,
        dev,
        scale_list=SCALE_S10,
        block_indices=(0, 1, 2, 3, 4),
        pad_factor=PAD_S10,
    )
    rife_c4b_fn = _make_real_multiscale_runner(
        flownet,
        dev,
        scale_list=SCALE_C4B,
        block_indices=BLOCK_IDX_C4B,
        pad_factor=PAD_C4B,
    )
    lpips_spatial_fn, lpips_refs = _default_lpips_spatial_fn(dev)
    det_after = configure_stage_b_cuda_determinism(device=str(dev), dry_run_mock=False)

    return {
        "dry_run_mock": False,
        "device": str(dev),
        "rife_s10_fn": rife_s10_fn,
        "rife_c4b_fn": rife_c4b_fn,
        "lpips_spatial_fn": lpips_spatial_fn,
        "cuda_determinism": canonical_cuda_determinism_metadata(det_after),
        "checkpoints": {
            "pretrained_flownet": str(pretrained_p),
            "pretrained_flownet_sha256": flownet_sha,
            "verified_on_disk": True,
            "mode": "stage_b_extractor_no_raft",
        },
        "_refs": [flownet, *lpips_refs],
    }


# --------------------------------------------------------------------------- 5. Mask Supervisi FP32 (Sebelum Kuantisasi FP16)


def compute_fp32_supervision_masks(
    lpips_base_fp32: np.ndarray,
    lpips_c3_cands_fp32: Sequence[np.ndarray],
    lpips_c5_cands_fp32: Sequence[np.ndarray],
) -> Dict[str, np.ndarray]:
    """Bentuk 3 mask supervisi `uint8` dalam `float32` SEBELUM kuantisasi `FP16` memakai konstanta tunggal `metrics_g1_v3`."""
    base = np.asarray(lpips_base_fp32, dtype=np.float32)
    if base.ndim != 2:
        raise ValueError(f"lpips_base_fp32 wajib 2D (H, W), diterima {base.shape}")
    if not bool(np.all(np.isfinite(base))):
        raise ValueError("lpips_base_fp32 mengandung NaN/Inf (fail-closed).")
    if not lpips_c3_cands_fp32 or not lpips_c5_cands_fp32:
        raise ValueError("lpips_c3_cands_fp32 dan lpips_c5_cands_fp32 tidak boleh kosong.")

    c3_arrs: List[np.ndarray] = []
    for idx, arr in enumerate(lpips_c3_cands_fp32):
        a = np.asarray(arr, dtype=np.float32)
        if a.shape != base.shape:
            raise ValueError(f"Shape lpips_c3_cands_fp32[{idx}] {a.shape} != {base.shape}")
        if not bool(np.all(np.isfinite(a))):
            raise ValueError(f"lpips_c3_cands_fp32[{idx}] mengandung NaN/Inf (fail-closed).")
        c3_arrs.append(a)

    c5_arrs: List[np.ndarray] = []
    for idx, arr in enumerate(lpips_c5_cands_fp32):
        a = np.asarray(arr, dtype=np.float32)
        if a.shape != base.shape:
            raise ValueError(f"Shape lpips_c5_cands_fp32[{idx}] {a.shape} != {base.shape}")
        if not bool(np.all(np.isfinite(a))):
            raise ValueError(f"lpips_c5_cands_fp32[{idx}] mengandung NaN/Inf (fail-closed).")
        c5_arrs.append(a)

    dmg_thresh = np.float32(DAMAGED_LPIPS_THRESH)
    rel_factor = np.float32(1.0 - float(RECOVERED_REL_DROP))

    damaged_bool = base >= dmg_thresh
    min_c3 = np.minimum.reduce(c3_arrs)
    min_c5 = np.minimum.reduce(c5_arrs)

    sel_c3_bool = damaged_bool & (min_c3 <= rel_factor * base)
    sel_c5_bool = damaged_bool & (min_c5 <= rel_factor * base)

    return {
        "damaged_mask_u8": damaged_bool.astype(np.uint8),
        "selector_valid_c3_u8": sel_c3_bool.astype(np.uint8),
        "selector_valid_c5_u8": sel_c5_bool.astype(np.uint8),
    }


# --------------------------------------------------------------------------- 6. Ekstraksi & Cache Terisolasi `inputs/` vs `supervision/`


def _save_npz_atomic(dest_path: Path, arrays: Mapping[str, np.ndarray]) -> Path:
    dest_p = Path(dest_path)
    dest_p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".npz", dir=str(dest_p.parent))
    tmp_p = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            np.savez(fh, **arrays)
        os.replace(str(tmp_p), str(dest_p))
    except Exception:
        if tmp_p.exists():
            try:
                tmp_p.unlink()
            except OSError:
                pass
        raise
    return dest_p


def _run_forward_fp32_on_row(
    row: Mapping[str, Any],
    models: Mapping[str, Any],
    *,
    data_root: Path,
    dry_run_mock: bool,
    crop_size: int,
) -> Dict[str, Any]:
    """Jalankan forward FP32 (1080p penuh saat real, atau mock >= crop_size + 16) + 7 LPIPS + 3 mask FP32."""
    if dry_run_mock:
        mock_dim = max(64, int(crop_size) + 16)
        img_a, gt, img_c, _ = _synthesize_mock_triplet(row, size_hw=(mock_dim, mock_dim))
    else:
        from scripts.diag_rife_anime_anatomy import _default_decode_triplet_1080p

        img_a, gt, img_c = _default_decode_triplet_1080p(Path(data_root), row)

    rife_s10_fn = models["rife_s10_fn"]
    rife_c4b_fn = models["rife_c4b_fn"]
    lpips_fn = models["lpips_spatial_fn"]

    out_s10 = rife_s10_fn(img_a, img_c, 0.5)
    out_c4b = rife_c4b_fn(img_a, img_c, 0.5)
    out_flip = run_hflip_rife_s10_with_flow(rife_s10_fn, img_a, img_c, 0.5)

    base_s10 = np.asarray(out_s10["pred"], dtype=np.float32)
    w0_s10 = np.asarray(out_s10["w0"], dtype=np.float32)
    w1_s10 = np.asarray(out_s10["w1"], dtype=np.float32)
    w0_c4b = np.asarray(out_c4b["w0"], dtype=np.float32)
    w1_c4b = np.asarray(out_c4b["w1"], dtype=np.float32)
    w0_flip = np.asarray(out_flip["w0"], dtype=np.float32)
    w1_flip = np.asarray(out_flip["w1"], dtype=np.float32)

    mask_s10 = np.asarray(out_s10["mask"], dtype=np.float32)
    mask_c4b = np.asarray(out_c4b["mask"], dtype=np.float32)
    mask_flip = np.asarray(out_flip["mask"], dtype=np.float32)
    flow_s10 = np.asarray(out_s10["flow"], dtype=np.float32)
    flow_c4b = np.asarray(out_c4b["flow"], dtype=np.float32)
    flow_flip = np.asarray(out_flip["flow"], dtype=np.float32)

    lpips_base = np.asarray(lpips_fn(base_s10, gt), dtype=np.float32)
    lpips_w0_s10 = np.asarray(lpips_fn(w0_s10, gt), dtype=np.float32)
    lpips_w1_s10 = np.asarray(lpips_fn(w1_s10, gt), dtype=np.float32)
    lpips_w0_c4b = np.asarray(lpips_fn(w0_c4b, gt), dtype=np.float32)
    lpips_w1_c4b = np.asarray(lpips_fn(w1_c4b, gt), dtype=np.float32)
    lpips_w0_flip = np.asarray(lpips_fn(w0_flip, gt), dtype=np.float32)
    lpips_w1_flip = np.asarray(lpips_fn(w1_flip, gt), dtype=np.float32)

    inputs_full = {
        "img_a": img_a,
        "img_c": img_c,
        "base_s10": base_s10,
        "w0_s10": w0_s10,
        "w1_s10": w1_s10,
        "w0_c4b": w0_c4b,
        "w1_c4b": w1_c4b,
        "w0_flip": w0_flip,
        "w1_flip": w1_flip,
        "mask_s10": mask_s10,
        "mask_c4b": mask_c4b,
        "mask_flip": mask_flip,
        "flow_s10": flow_s10,
        "flow_c4b": flow_c4b,
        "flow_flip": flow_flip,
    }
    for k, arr in inputs_full.items():
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Tensor input {k!r} pada {row.get('triplet_id')} mengandung NaN/Inf (fail-closed).")
    if not bool(np.all(np.isfinite(gt))):
        raise ValueError(f"GT pada {row.get('triplet_id')} mengandung NaN/Inf (fail-closed).")

    masks = compute_fp32_supervision_masks(
        lpips_base,
        (lpips_w0_s10, lpips_w1_s10, lpips_w0_c4b, lpips_w1_c4b),
        (lpips_w0_s10, lpips_w1_s10, lpips_w0_flip, lpips_w1_flip),
    )
    supervision_full = {
        "gt": gt,
        "lpips_base": lpips_base,
        "lpips_w0_s10": lpips_w0_s10,
        "lpips_w1_s10": lpips_w1_s10,
        "lpips_w0_c4b": lpips_w0_c4b,
        "lpips_w1_c4b": lpips_w1_c4b,
        "lpips_w0_flip": lpips_w0_flip,
        "lpips_w1_flip": lpips_w1_flip,
        "damaged_mask_u8": masks["damaged_mask_u8"],
        "selector_valid_c3_u8": masks["selector_valid_c3_u8"],
        "selector_valid_c5_u8": masks["selector_valid_c5_u8"],
    }
    return {"inputs": inputs_full, "supervision": supervision_full}


def _slice_crop(arr: np.ndarray, y0: int, x0: int, cs: int) -> np.ndarray:
    if arr.ndim == 2:
        return arr[y0 : y0 + cs, x0 : x0 + cs]
    if arr.ndim == 3 and arr.shape[0] == 4:
        return arr[:, y0 : y0 + cs, x0 : x0 + cs]
    if arr.ndim == 3:
        return arr[y0 : y0 + cs, x0 : x0 + cs, :]
    raise ValueError(f"Dimensi array tidak didukung untuk crop: {arr.shape}")


_FINGERPRINT_EXPLICIT_KEYS: Tuple[str, ...] = (
    "idx_A",
    "idx_B",
    "idx_C",
    "step",
    "rel_A",
    "rel_B",
    "rel_C",
    "video_path",
    "clip_path",
    "frame_a",
    "frame_b",
    "frame_c",
    "path_a",
    "path_b",
    "path_c",
    "img_a",
    "img_b",
    "img_c",
    "source_video",
    "source_path",
)


def _canonical_row_signature(row: Mapping[str, Any]) -> str:
    """Bangun tanda tangan kanonik per baris manifest mencakup ID, seri, idx_A/B/C, dan seluruh kolom sumber/path."""
    tid = str(row.get("triplet_id", "")).strip()
    cid = str(row.get("clip_id", "")).strip()
    sg = _extract_row_series(row)
    extra_keys = set(_FINGERPRINT_EXPLICIT_KEYS)
    for k in row.keys():
        kl = str(k).strip().lower()
        if any(tok in kl for tok in ("idx", "path", "video", "frame")) or kl.startswith("rel_"):
            extra_keys.add(str(k))
    parts = [f"triplet_id={tid}", f"clip_id={cid}", f"series={sg}"]
    for k in sorted(extra_keys):
        if k in ("triplet_id", "clip_id", "series", "Series_Group_ID"):
            continue
        val = str(row.get(k, "")).strip()
        if val or k in ("idx_A", "idx_B", "idx_C"):
            parts.append(f"{k}={val}")
    return "|".join(parts)


def _build_cache_fingerprint(
    rows: Sequence[Mapping[str, Any]],
    *,
    crop_size: int,
    seed: int,
    dry_run_mock: bool,
    flownet_sha256: str,
    device: str = "cpu",
    cuda_determinism: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    this_file = Path(__file__).resolve()
    code_sha = _sha256_bytes(this_file.read_bytes())
    row_sig = "\n".join(_canonical_row_signature(r) for r in rows)
    manifest_rows_sha = _sha256_bytes(row_sig.encode("utf-8"))
    dev_type = "cpu" if (bool(dry_run_mock) or not str(device).strip().lower().startswith("cuda")) else "cuda"
    if cuda_determinism is None:
        det_meta = canonical_cuda_determinism_metadata(
            configure_stage_b_cuda_determinism(dev_type, dry_run_mock=bool(dry_run_mock))
        )
    else:
        det_meta = canonical_cuda_determinism_metadata(cuda_determinism)
    return {
        "plan_digest_locked": PLAN_DIGEST_LOCKED,
        "code_sha256": code_sha,
        "flownet_sha256": str(flownet_sha256),
        "manifest_rows_sha256": manifest_rows_sha,
        "n_triplets": len(rows),
        "crop_size": int(crop_size),
        "crops_per_triplet": int(CROPS_PER_TRIPLET),
        "crop_origin_align": int(CROP_ORIGIN_ALIGN),
        "seed": int(seed),
        "dry_run_mock": bool(dry_run_mock),
        "device_type": dev_type,
        "cuda_determinism": det_meta,
        "schedules": {"s10": list(SCALE_S10), "C4b": list(SCALE_C4B)},
        "padding": {"s10": int(PAD_S10), "C4b": int(PAD_C4B)},
        "dtype": "float16",
        "damaged_lpips_thresh": float(DAMAGED_LPIPS_THRESH),
        "recovered_rel_drop": float(RECOVERED_REL_DROP),
    }


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _compute_fingerprint_sha256(fingerprint: Mapping[str, Any]) -> str:
    raw = json.dumps(fingerprint, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return _sha256_bytes(raw)


def _compute_record_sha256(
    fingerprint_sha256: str,
    *,
    triplet_id: str,
    clip_id: str,
    series: str,
    crop_idx: int,
    y0: int,
    x0: int,
    full_h: int,
    full_w: int,
    crop_size: int,
    inputs_relpath: str,
    supervision_relpath: str,
    inputs_sha256: str,
    supervision_sha256: str,
) -> str:
    payload = {
        "fingerprint_sha256": str(fingerprint_sha256),
        "triplet_id": str(triplet_id),
        "clip_id": str(clip_id),
        "series": str(series),
        "crop_idx": int(crop_idx),
        "y0": int(y0),
        "x0": int(x0),
        "full_h": int(full_h),
        "full_w": int(full_w),
        "crop_size": int(crop_size),
        "inputs_relpath": str(inputs_relpath),
        "supervision_relpath": str(supervision_relpath),
        "inputs_sha256": str(inputs_sha256),
        "supervision_sha256": str(supervision_sha256),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return _sha256_bytes(raw)


def _is_valid_cached_record(
    rec: Optional[Mapping[str, Any]],
    safe_cache_dir: Path,
    *,
    expected_fingerprint_sha256: str,
    expected_tid: str,
    expected_cid: str,
    expected_series: str,
    expected_crop_idx: int,
    expected_crop_size: int,
) -> bool:
    """Validasi penuh integritas metadata, hash kriptografis record, dan byte `.npz` di disk sebelum resume."""
    if rec is None:
        return False
    if str(rec.get("triplet_id", "")).strip() != expected_tid:
        return False
    if str(rec.get("clip_id", "")).strip() != expected_cid:
        return False
    if str(rec.get("series", "")).strip() != expected_series:
        return False

    for int_field in ("crop_idx", "crop_size", "full_h", "full_w", "y0", "x0"):
        if int_field not in rec or not _is_strict_int(rec[int_field]):
            return False

    crop_idx = rec["crop_idx"]
    crop_size = rec["crop_size"]
    full_h = rec["full_h"]
    full_w = rec["full_w"]
    y0 = rec["y0"]
    x0 = rec["x0"]

    cs = int(expected_crop_size)
    if crop_idx != int(expected_crop_idx) or crop_size != cs:
        return False
    if (
        (crop_size % CROP_ORIGIN_ALIGN) != 0
        or (full_h % CROP_ORIGIN_ALIGN) != 0
        or (full_w % CROP_ORIGIN_ALIGN) != 0
        or (y0 % CROP_ORIGIN_ALIGN) != 0
        or (x0 % CROP_ORIGIN_ALIGN) != 0
    ):
        return False
    if full_h < cs or full_w < cs:
        return False
    if y0 < 0 or x0 < 0 or y0 > (full_h - cs) or x0 > (full_w - cs):
        return False

    expected_inp_rel = f"inputs/{expected_tid}_c{int(expected_crop_idx)}.npz"
    expected_sup_rel = f"supervision/{expected_tid}_c{int(expected_crop_idx)}.npz"
    inp_rel = str(rec.get("inputs_relpath", ""))
    sup_rel = str(rec.get("supervision_relpath", ""))
    if inp_rel != expected_inp_rel or sup_rel != expected_sup_rel:
        return False

    inputs_sha = rec.get("inputs_sha256")
    sup_sha = rec.get("supervision_sha256")
    rec_sha = rec.get("record_sha256")
    if (
        not isinstance(inputs_sha, str)
        or not isinstance(sup_sha, str)
        or not isinstance(rec_sha, str)
        or not inputs_sha
        or not sup_sha
        or not rec_sha
    ):
        return False

    expected_rec_sha = _compute_record_sha256(
        expected_fingerprint_sha256,
        triplet_id=expected_tid,
        clip_id=expected_cid,
        series=expected_series,
        crop_idx=crop_idx,
        y0=y0,
        x0=x0,
        full_h=full_h,
        full_w=full_w,
        crop_size=crop_size,
        inputs_relpath=inp_rel,
        supervision_relpath=sup_rel,
        inputs_sha256=inputs_sha,
        supervision_sha256=sup_sha,
    )
    if rec_sha != expected_rec_sha:
        return False

    root_res = safe_cache_dir.resolve()
    inp_p = (safe_cache_dir / inp_rel).resolve()
    sup_p = (safe_cache_dir / sup_rel).resolve()
    try:
        inp_p.relative_to(root_res)
        sup_p.relative_to(root_res)
    except ValueError:
        return False

    if not (inp_p.is_file() and sup_p.is_file()):
        return False

    try:
        disk_inp_sha = _sha256_bytes(inp_p.read_bytes())
        disk_sup_sha = _sha256_bytes(sup_p.read_bytes())
    except OSError:
        return False

    return disk_inp_sha == inputs_sha and disk_sup_sha == sup_sha


def extract_and_cache_cal4_crops(
    rows: Sequence[Mapping[str, Any]],
    cache_dir: Path,
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    device: str = "cpu",
    dry_run_mock: bool = False,
    crop_size: int = DEFAULT_CROP_SIZE,
    seed: int = DEFAULT_SEED,
    limit_triplets: int = 0,
    resume: bool = True,
    models: Optional[Mapping[str, Any]] = None,
    flush_every_triplets: int = 25,
) -> Dict[str, Any]:
    """Ekstrak 2 crop `crop_size^2` per triplet CAL4 dari forward 1080p beku ke `inputs/` & `supervision/` terpisah."""
    t0 = time.perf_counter()
    safe_cache_dir = assert_safe_stage_b_dir(Path(cache_dir), data_root=Path(data_root))
    active_rows = list(rows)[: int(limit_triplets)] if int(limit_triplets) > 0 else list(rows)
    if not active_rows:
        raise ValueError("Daftar rows untuk ekstraksi cache tidak boleh kosong.")
    assert_sterile_dev_rows(active_rows, strict_reject_g2=True)

    use_mock = bool(dry_run_mock or (models is not None and models.get("dry_run_mock", False)))
    eff_device = "cpu" if use_mock else str(device)
    _ = configure_stage_b_cuda_determinism(eff_device, dry_run_mock=use_mock)
    ext_models = (
        models
        if models is not None
        else build_stage_b_extractor_models(data_root=Path(data_root), device=eff_device, dry_run_mock=use_mock)
    )
    det_info = configure_stage_b_cuda_determinism(eff_device, dry_run_mock=use_mock)
    flownet_sha = str(ext_models.get("checkpoints", {}).get("pretrained_flownet_sha256", "unknown"))

    fingerprint = _build_cache_fingerprint(
        active_rows,
        crop_size=int(crop_size),
        seed=int(seed),
        dry_run_mock=use_mock,
        flownet_sha256=flownet_sha,
        device=eff_device,
        cuda_determinism=det_info,
    )
    fingerprint_sha = _compute_fingerprint_sha256(fingerprint)

    inputs_dir = safe_cache_dir / "inputs"
    sup_dir = safe_cache_dir / "supervision"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    sup_dir.mkdir(parents=True, exist_ok=True)

    index_path = safe_cache_dir / "cache_index.json"
    existing_by_key: Dict[Tuple[str, int], Dict[str, Any]] = {}
    if resume and index_path.is_file():
        old_idx = json.loads(index_path.read_text(encoding="utf-8"))
        if old_idx.get("fingerprint") != fingerprint:
            raise ValueError(
                f"Fingerprint cache_index.json tidak cocok di {index_path}; "
                f"tolak resume untuk mencegah pencampuran cache berbeda."
            )
        for rec in old_idx.get("records", []):
            try:
                existing_by_key[(str(rec["triplet_id"]), int(rec["crop_idx"]))] = rec
            except (KeyError, TypeError, ValueError):
                continue

    records: List[Dict[str, Any]] = []
    n_cache_hits = 0
    new_triplets_since_flush = 0
    flush_every = int(flush_every_triplets)
    cs = int(crop_size)

    def _flush_index(*, complete: bool) -> Dict[str, Any]:
        payload_local = {
            "plan_digest_locked": PLAN_DIGEST_LOCKED,
            "fingerprint": fingerprint,
            "n_triplets": len(active_rows),
            "n_crops": len(records),
            "n_cache_hits": int(n_cache_hits),
            "complete": bool(complete),
            "elapsed_sec": float(time.perf_counter() - t0),
            "records": records,
        }
        _write_json_atomic(payload_local, index_path)
        return payload_local

    for row in active_rows:
        tid = str(row["triplet_id"]).strip()
        cid = str(row["clip_id"]).strip()
        series = _extract_row_series(row)

        # Cek integritas kedua crop di cache bila resume=True
        if resume:
            cached_pair = [existing_by_key.get((tid, idx)) for idx in range(CROPS_PER_TRIPLET)]
            if all(
                _is_valid_cached_record(
                    cached_pair[idx],
                    safe_cache_dir,
                    expected_fingerprint_sha256=fingerprint_sha,
                    expected_tid=tid,
                    expected_cid=cid,
                    expected_series=series,
                    expected_crop_idx=idx,
                    expected_crop_size=cs,
                )
                for idx in range(CROPS_PER_TRIPLET)
            ):
                for r in cached_pair:
                    if r is not None:
                        records.append(dict(r))
                n_cache_hits += 1
                continue

        full = _run_forward_fp32_on_row(
            row,
            ext_models,
            data_root=Path(data_root),
            dry_run_mock=use_mock,
            crop_size=cs,
        )
        inp_full = full["inputs"]
        sup_full = full["supervision"]
        h, w = inp_full["img_a"].shape[:2]
        coords = select_deterministic_crop_coords(
            h,
            w,
            inp_full["w0_s10"],
            inp_full["w1_s10"],
            triplet_id=tid,
            crop_size=cs,
            seed=int(seed),
        )

        for c_idx, (y0, x0) in enumerate(coords):
            inp_crop = {
                k: np.ascontiguousarray(_slice_crop(inp_full[k], y0, x0, cs), dtype=np.float16)
                for k in INPUT_NPZ_KEYS
            }
            sup_crop: Dict[str, np.ndarray] = {}
            for k in SUPERVISION_NPZ_KEYS:
                sl = _slice_crop(sup_full[k], y0, x0, cs)
                if k.endswith("_u8"):
                    sup_crop[k] = np.ascontiguousarray(sl, dtype=np.uint8)
                else:
                    sup_crop[k] = np.ascontiguousarray(sl, dtype=np.float16)

            inp_rel = f"inputs/{tid}_c{c_idx}.npz"
            sup_rel = f"supervision/{tid}_c{c_idx}.npz"
            inp_abs = _save_npz_atomic(safe_cache_dir / inp_rel, inp_crop)
            sup_abs = _save_npz_atomic(safe_cache_dir / sup_rel, sup_crop)
            inp_sha = _sha256_bytes(inp_abs.read_bytes())
            sup_sha = _sha256_bytes(sup_abs.read_bytes())
            rec_sha = _compute_record_sha256(
                fingerprint_sha,
                triplet_id=tid,
                clip_id=cid,
                series=series,
                crop_idx=int(c_idx),
                y0=int(y0),
                x0=int(x0),
                full_h=int(h),
                full_w=int(w),
                crop_size=cs,
                inputs_relpath=inp_rel,
                supervision_relpath=sup_rel,
                inputs_sha256=inp_sha,
                supervision_sha256=sup_sha,
            )

            records.append(
                {
                    "triplet_id": tid,
                    "clip_id": cid,
                    "series": series,
                    "crop_idx": int(c_idx),
                    "y0": int(y0),
                    "x0": int(x0),
                    "full_h": int(h),
                    "full_w": int(w),
                    "crop_size": cs,
                    "inputs_relpath": inp_rel,
                    "supervision_relpath": sup_rel,
                    "inputs_sha256": inp_sha,
                    "supervision_sha256": sup_sha,
                    "record_sha256": rec_sha,
                    "n_damaged_px": int(np.sum(sup_crop["damaged_mask_u8"] > 0)),
                    "n_sel_c3_px": int(np.sum(sup_crop["selector_valid_c3_u8"] > 0)),
                    "n_sel_c5_px": int(np.sum(sup_crop["selector_valid_c5_u8"] > 0)),
                }
            )

        del full, inp_full, sup_full
        gc.collect()
        if not use_mock and eff_device.startswith("cuda"):
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        new_triplets_since_flush += 1
        if flush_every > 0 and new_triplets_since_flush >= flush_every:
            _flush_index(complete=False)
            new_triplets_since_flush = 0

    payload = _flush_index(complete=True)
    payload["cache_index_path"] = str(index_path)
    return payload


# --------------------------------------------------------------------------- 7. Loader Item Terisolasi & Uji Paritas FP16/FP32


def load_cache_item(
    cache_dir: Path,
    record: Mapping[str, Any],
    *,
    include_supervision: bool = False,
) -> Dict[str, Any]:
    """Muat item cache secara terisolasi: `include_supervision=False` TIDAK PERNAH membuka berkas `supervision/`."""
    base_dir = Path(cache_dir)
    inp_path = base_dir / str(record["inputs_relpath"])
    if not inp_path.is_file():
        raise FileNotFoundError(f"Berkas cache inputs tidak ditemukan: {inp_path}")

    sup_key_set = set(SUPERVISION_NPZ_KEYS)
    inputs_dict: Dict[str, np.ndarray] = {}
    with np.load(str(inp_path), allow_pickle=False) as data:
        leaked = [k for k in data.files if k in sup_key_set]
        if leaked:
            raise ValueError(f"Kebocoran key supervision ditemukan di {inp_path}: {leaked}")
        missing = [k for k in INPUT_NPZ_KEYS if k not in data.files]
        if missing:
            raise ValueError(f"Key wajib inputs hilang di {inp_path}: {missing}")
        for k in INPUT_NPZ_KEYS:
            inputs_dict[k] = np.array(data[k], copy=True)

    result: Dict[str, Any] = {
        "inputs": inputs_dict,
        "meta": dict(record),
    }

    if include_supervision:
        sup_path = base_dir / str(record["supervision_relpath"])
        if not sup_path.is_file():
            raise FileNotFoundError(f"Berkas cache supervision tidak ditemukan: {sup_path}")
        sup_dict: Dict[str, np.ndarray] = {}
        with np.load(str(sup_path), allow_pickle=False) as data:
            missing_s = [k for k in SUPERVISION_NPZ_KEYS if k not in data.files]
            if missing_s:
                raise ValueError(f"Key wajib supervision hilang di {sup_path}: {missing_s}")
            for k in SUPERVISION_NPZ_KEYS:
                sup_dict[k] = np.array(data[k], copy=True)
        result["supervision"] = sup_dict

    return result


def verify_cache_fp16_vs_fp32_parity(
    rows: Sequence[Mapping[str, Any]],
    cache_dir: Path,
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    device: str = "cpu",
    dry_run_mock: bool = False,
    models: Optional[Mapping[str, Any]] = None,
    max_triplets: int = 16,
    max_rgb_abs_tol: float = 2e-3,
    max_mask_abs_tol: float = 2e-3,
    max_flow_abs_tol: float = 0.25,
    max_lpips_abs_tol: float = 5e-3,
) -> Dict[str, Any]:
    """Bandingkan crop `FP16` tersimpan terhadap forward `FP32` langsung pada hingga `max_triplets` triplet (fail-closed NaN/mask/cakupan)."""
    cdir = Path(cache_dir)
    index_path = cdir / "cache_index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"cache_index.json tidak ditemukan di {cdir}")
    idx_data = json.loads(index_path.read_text(encoding="utf-8"))

    by_tid: Dict[str, List[Dict[str, Any]]] = {}
    for rec in idx_data.get("records", []):
        by_tid.setdefault(str(rec["triplet_id"]), []).append(rec)

    check_rows = list(rows)[: min(max(1, int(max_triplets)), len(rows))] if rows else []
    expected_crops = len(check_rows) * CROPS_PER_TRIPLET
    use_mock = bool(dry_run_mock or (models is not None and models.get("dry_run_mock", False)))
    eff_device = "cpu" if use_mock else str(device)
    _ = configure_stage_b_cuda_determinism(eff_device, dry_run_mock=use_mock)
    ext_models = (
        models
        if models is not None
        else build_stage_b_extractor_models(data_root=Path(data_root), device=eff_device, dry_run_mock=use_mock)
    )
    _ = configure_stage_b_cuda_determinism(eff_device, dry_run_mock=use_mock)

    rgb_keys = ("img_a", "img_c", "base_s10", "w0_s10", "w1_s10", "w0_c4b", "w1_c4b", "w0_flip", "w1_flip")
    mask_input_keys = ("mask_s10", "mask_c4b", "mask_flip")
    flow_keys = ("flow_s10", "flow_c4b", "flow_flip")
    lpips_keys = ("lpips_base", "lpips_w0_s10", "lpips_w1_s10", "lpips_w0_c4b", "lpips_w1_c4b", "lpips_w0_flip", "lpips_w1_flip")
    mask_u8_keys = ("damaged_mask_u8", "selector_valid_c3_u8", "selector_valid_c5_u8")

    max_rgb_diff = 0.0
    max_mask_diff = 0.0
    max_flow_diff = 0.0
    max_lpips_diff = 0.0
    mask_mismatch_px = 0
    n_checked_crops = 0
    any_nonfinite = False
    missing_triplets: List[str] = []
    incomplete_triplets: List[str] = []
    expected_crop_indices = set(range(CROPS_PER_TRIPLET))

    def _safe_abs_diff(ref_arr: np.ndarray, val_arr: np.ndarray) -> Tuple[float, bool]:
        if not bool(np.all(np.isfinite(ref_arr))) or not bool(np.all(np.isfinite(val_arr))):
            return float("inf"), True
        diff = float(np.max(np.abs(ref_arr - val_arr)))
        if not math.isfinite(diff):
            return float("inf"), True
        return diff, False

    for row in check_rows:
        tid = str(row["triplet_id"]).strip()
        recs = by_tid.get(tid, [])
        if not recs:
            missing_triplets.append(tid)
            continue

        crop_indices = {int(r.get("crop_idx", -1)) for r in recs}
        if len(recs) != CROPS_PER_TRIPLET or crop_indices != expected_crop_indices:
            incomplete_triplets.append(tid)

        cs = int(recs[0]["crop_size"])
        full = _run_forward_fp32_on_row(
            row,
            ext_models,
            data_root=Path(data_root),
            dry_run_mock=use_mock,
            crop_size=cs,
        )
        seen_cidx: set = set()
        for rec in recs:
            cidx = int(rec.get("crop_idx", -1))
            if cidx in seen_cidx or cidx not in expected_crop_indices:
                continue
            seen_cidx.add(cidx)
            y0, x0, rcs = int(rec["y0"]), int(rec["x0"]), int(rec["crop_size"])
            item = load_cache_item(cdir, rec, include_supervision=True)
            inp_c = item["inputs"]
            sup_c = item["supervision"]

            for k in rgb_keys:
                ref = _slice_crop(full["inputs"][k], y0, x0, rcs).astype(np.float32)
                val = inp_c[k].astype(np.float32)
                d, nf = _safe_abs_diff(ref, val)
                if nf:
                    any_nonfinite = True
                else:
                    max_rgb_diff = max(max_rgb_diff, d)

            gt_ref = _slice_crop(full["supervision"]["gt"], y0, x0, rcs).astype(np.float32)
            gt_val = sup_c["gt"].astype(np.float32)
            d_gt, nf_gt = _safe_abs_diff(gt_ref, gt_val)
            if nf_gt:
                any_nonfinite = True
            else:
                max_rgb_diff = max(max_rgb_diff, d_gt)

            for k in mask_input_keys:
                ref = _slice_crop(full["inputs"][k], y0, x0, rcs).astype(np.float32)
                val = inp_c[k].astype(np.float32)
                d, nf = _safe_abs_diff(ref, val)
                if nf:
                    any_nonfinite = True
                else:
                    max_mask_diff = max(max_mask_diff, d)

            for k in flow_keys:
                ref = _slice_crop(full["inputs"][k], y0, x0, rcs).astype(np.float32)
                val = inp_c[k].astype(np.float32)
                d, nf = _safe_abs_diff(ref, val)
                if nf:
                    any_nonfinite = True
                else:
                    max_flow_diff = max(max_flow_diff, d)

            for k in lpips_keys:
                ref = _slice_crop(full["supervision"][k], y0, x0, rcs).astype(np.float32)
                val = sup_c[k].astype(np.float32)
                d, nf = _safe_abs_diff(ref, val)
                if nf:
                    any_nonfinite = True
                else:
                    max_lpips_diff = max(max_lpips_diff, d)

            for k in mask_u8_keys:
                ref = _slice_crop(full["supervision"][k], y0, x0, rcs).astype(np.uint8)
                val = sup_c[k].astype(np.uint8)
                mask_mismatch_px += int(np.sum(ref != val))

            n_checked_crops += 1

        del full
        gc.collect()

    passed = (
        expected_crops > 0
        and n_checked_crops == expected_crops
        and len(missing_triplets) == 0
        and len(incomplete_triplets) == 0
        and not any_nonfinite
        and math.isfinite(max_rgb_diff)
        and math.isfinite(max_mask_diff)
        and math.isfinite(max_flow_diff)
        and math.isfinite(max_lpips_diff)
        and max_rgb_diff <= float(max_rgb_abs_tol)
        and max_mask_diff <= float(max_mask_abs_tol)
        and max_flow_diff <= float(max_flow_abs_tol)
        and max_lpips_diff <= float(max_lpips_abs_tol)
        and mask_mismatch_px == 0
    )
    return {
        "passed": bool(passed),
        "any_nonfinite": bool(any_nonfinite),
        "max_rgb_abs_diff": float(max_rgb_diff),
        "max_mask_abs_diff": float(max_mask_diff),
        "max_flow_abs_diff": float(max_flow_diff),
        "max_lpips_abs_diff": float(max_lpips_diff),
        "mask_mismatch_px": int(mask_mismatch_px),
        "n_checked_crops": int(n_checked_crops),
        "expected_crops": int(expected_crops),
        "missing_triplets": missing_triplets,
        "incomplete_triplets": incomplete_triplets,
    }


# --------------------------------------------------------------------------- 8. Sampler Seimbang Seri (`sqrt(n_clips)`)


def build_series_balanced_sample_weights(
    records: Sequence[Mapping[str, Any]],
) -> np.ndarray:
    """Hitung bobot sampling per record: probabilitas seri ∝ `sqrt(n_unique_clips)`, rata per `clip_id` & per crop (`sum == 1.0`)."""
    if not records:
        raise ValueError("Daftar records untuk build_series_balanced_sample_weights tidak boleh kosong.")

    clips_per_series: Dict[str, set] = {}
    records_per_clip: Dict[Tuple[str, str], int] = {}
    keys: List[Tuple[str, str]] = []

    for r in records:
        sg = _extract_row_series(r)
        cid = str(r.get("clip_id", "")).strip()
        if not sg or not cid:
            raise ValueError(f"Record kehilangan series/clip_id: {r!r}")
        clips_per_series.setdefault(sg, set()).add(cid)
        key = (sg, cid)
        records_per_clip[key] = records_per_clip.get(key, 0) + 1
        keys.append(key)

    series_sqrt = {sg: math.sqrt(float(len(cset))) for sg, cset in clips_per_series.items()}
    total_sqrt = sum(series_sqrt.values())
    if total_sqrt <= 0.0:
        raise ValueError("Total bobot seri <= 0.")

    series_prob = {sg: v / total_sqrt for sg, v in series_sqrt.items()}
    weights = np.empty(len(records), dtype=np.float64)
    for idx, (sg, cid) in enumerate(keys):
        n_c = len(clips_per_series[sg])
        n_rec = records_per_clip[(sg, cid)]
        weights[idx] = series_prob[sg] / float(n_c * n_rec)

    weights /= float(np.sum(weights))
    return weights


__all__ = [
    "PLAN_DIGEST_LOCKED",
    "DEFAULT_DATA_ROOT",
    "DEFAULT_CACHE_DIR",
    "DEFAULT_TRAIN_MANIFEST_REL",
    "DEFAULT_DEV56_MANIFEST_REL",
    "DEFAULT_CROP_SIZE",
    "FALLBACK_CROP_SIZE",
    "CROPS_PER_TRIPLET",
    "CROP_ORIGIN_ALIGN",
    "DEFAULT_SEED",
    "EXPECTED_CAL4_STERILE_ROWS",
    "EXPECTED_CAL4_STERILE_CLIPS",
    "STAGE_B_CUDA_DETERMINISM_CONFIG",
    "CUDA_DETERMINISM_CANONICAL_KEYS",
    "canonical_cuda_determinism_metadata",
    "configure_stage_b_cuda_determinism",
    "INPUT_NPZ_KEYS",
    "SUPERVISION_NPZ_KEYS",
    "assert_safe_stage_b_dir",
    "load_sterile_cal4_train_rows",
    "run_hflip_rife_s10_with_flow",
    "select_deterministic_crop_coords",
    "build_stage_b_extractor_models",
    "compute_fp32_supervision_masks",
    "extract_and_cache_cal4_crops",
    "verify_cache_fp16_vs_fp32_parity",
    "load_cache_item",
    "build_series_balanced_sample_weights",
]
