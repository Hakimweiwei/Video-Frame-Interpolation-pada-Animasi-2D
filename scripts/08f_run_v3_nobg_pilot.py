r"""
Stage 08f — Pilot Fine-Tuning 3-Arm Terkontrol pada v3 (No-BG Kanvas Abu-Abu vs Full-BG vs Char-Weighted).

Desain terkunci (konsensus 5 agen):
  * Arsitektur : `IFNet_HDv3` murni mulai dari `06_CHECKPOINTS/pretrained/flownet.pkl`
                 (SHA-256 terkunci), skala tetap `1.0` pada latih dan eval `1080p`,
                 hanya `block2..4` trainable (`encode, block0, block1` dibekukan + `.eval()`).
  * Data latih : `300` triplet terkunci (`05_PATCHES_V3_NOBG/pilot300_manifest_final.csv`),
                 full `576x576` (tanpa sub-crop 512), seluruh 3 arm membaca RGB WebP identik
                 dari `05_PATCHES_576_V3_CLEAN` + alpha final per-frame dari
                 `05_PATCHES_V3_NOBG/_alpha/` (validasi bijeksi 1:1 tepat 900 berkas).
  * 3 Arm      :
      - `ft_nobg`          : komposit tepat 1x ke abu-abu netral `(127/255)` memakai alpha
                             masing-masing frame (`A<-a_A`, `B<-a_B`, `C<-a_C`), `VFILoss` standar.
      - `ft_fullbg`        : RGB utuh + `VFILoss` standar.
      - `ft_char_weighted` : RGB utuh + `VFILoss` dengan `spatial_weight = 1 + 2 * alpha_B`
                             (dinormalisasi per sampel ke rerata 1.0 di `losses_and_ema.py`).
  * Jadwal     : `750` optimizer steps (`10` epoch x `75` step pada `batch_size=4`,
                 `micro_batch_size=2` grad-accum `2`, AMP FP16), AdamW `lr_flow=3e-5`
                 (`ndim<2` tanpa weight decay), warmup 1 epoch + cosine, EMA `decay=0.99, tau=0.0`
                 di-update hanya ketika `optimizer.step()` benar-benar melangkah.
                 Checkpoint utama terkunci ke `ema_step750.pt` (anti selection bias).
  * Evaluasi   : `Val v3` (`890` triplet `1080p`, `428` klip unik, `t=0.5`); `pretrained`
                 dievaluasi 1x lintas seed; Whole (`PSNR, SSIM 11x11, LPIPS-VGG 720p_aa, DISTS 1080p`),
                 Char-ROI (`alpha_B>=0.5`, valid `>=1%`) & BG-ROI (`alpha_B<0.1`, valid `>=5%`)
                 untuk `PSNR`, `SSIM` (mean map-in-ROI), dan `LPIPS spatial=True` (`720p_aa`);
                 strata terkunci `p33=30.84 / p66=45.62` + `S1/S2`; clip-clustered paired bootstrap
                 95% CI per seed + ringkasan rata-rata lintas seed (`n_clusters <= 428`).

Subcommand CLI:
  `prep_val_alpha` | `train` | `eval` | `render`

Catatan:
  * Import modul ini bebas efek samping (tidak menginisialisasi CUDA, tidak mengunduh bobot,
    tidak menulis berkas apa pun).
  * Semua dependensi berat (model, DISTS, LPIPS, segmenter, ffprobe, encoder) mendukung
    injeksi mock untuk unit test CPU offline.
"""

from __future__ import annotations

import argparse
import copy
import csv
import gc
import hashlib
import importlib
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ----------------------------------------------------------------------------- Konstanta terkunci

LOCKED_FLOWNET_SHA256 = "45c7f74156704769dc9f85cfcaf8552e1e926f9399dcfa3a553dee88fac6f53f"
LOCKED_PILOT300_SHA256 = "e7e96129ded59df310f52c6701d38d088e065247ea0c5d02e774afdf18769d61"
LOCKED_VAL_V3_SHA256 = "56c5fece02af8f28d15c0df40073c4aa7e8be4f2ff443d81ac91b0c8b9da72a0"

FROZEN_TOP_DIRS: Tuple[str, ...] = (
    "02_CLIPS_APPROVED",
    "04_TRIPLETS",
    "05_PATCHES_576_V2",
    "05_PATCHES_576_V3_CLEAN",
    "05_PATCHES_V3_EVAL",
    "05_PATCHES_V3_NOBG",
    "06_CHECKPOINTS",
)

DEFAULT_OUT_DIR = ROOT / "08_VISUAL_COMPARISON" / "V3_PILOT_NOBG_FT"
DEFAULT_PRETRAINED_REL = "06_CHECKPOINTS/pretrained/flownet.pkl"
DEFAULT_PILOT300_MANIFEST_REL = "05_PATCHES_V3_NOBG/pilot300_manifest_final.csv"
DEFAULT_VAL_V3_MANIFEST_REL = "05_PATCHES_V3_EVAL/val_1080p_v3/val_v3_clean_manifest.csv"
DEFAULT_CLEAN_V3_REL = "05_PATCHES_576_V3_CLEAN"
DEFAULT_NOBG_V3_REL = "05_PATCHES_V3_NOBG"
DEFAULT_VAL_V3_DIR_REL = "05_PATCHES_V3_EVAL/val_1080p_v3"

TRAIN_ARMS: Tuple[str, ...] = ("ft_nobg", "ft_fullbg", "ft_char_weighted")
EVAL_ARMS: Tuple[str, ...] = ("pretrained", "ft_nobg", "ft_fullbg", "ft_char_weighted")

ARM_DISPLAY_LABELS: Dict[str, str] = {
    "pretrained": "A. Pretrained RIFE v4.26 (s=1.0)",
    "ft_nobg": "B. FT No-BG (Abu-Abu 127)",
    "ft_fullbg": "C. FT Full-BG (Kontrol)",
    "ft_char_weighted": "D. FT Char-Weighted (1+2a)",
}

PAIRED_COMPARISONS: Tuple[Tuple[str, str], ...] = (
    ("ft_nobg", "ft_fullbg"),
    ("ft_char_weighted", "ft_fullbg"),
    ("ft_char_weighted", "ft_nobg"),
    ("ft_nobg", "pretrained"),
    ("ft_fullbg", "pretrained"),
    ("ft_char_weighted", "pretrained"),
)

EVAL_METRICS: Tuple[str, ...] = (
    "whole_psnr",
    "whole_ssim",
    "whole_lpips",
    "whole_dists",
    "char_roi_psnr",
    "char_roi_ssim",
    "char_roi_lpips",
    "bg_roi_psnr",
    "bg_roi_ssim",
    "bg_roi_lpips",
)

HIGHER_IS_BETTER: Dict[str, bool] = {
    "whole_psnr": True,
    "whole_ssim": True,
    "whole_lpips": False,
    "whole_dists": False,
    "char_roi_psnr": True,
    "char_roi_ssim": True,
    "char_roi_lpips": False,
    "bg_roi_psnr": True,
    "bg_roi_ssim": True,
    "bg_roi_lpips": False,
}

# Hyperparameter & protokol terkunci
PATCH_SIZE = 576
NEUTRAL_GRAY_U8 = 127
NEUTRAL_GRAY_01 = NEUTRAL_GRAY_U8 / 255.0
SCALE_10_LIST: Tuple[int, ...] = (16, 8, 4, 2, 1)
PAD_FACTOR_10 = 128
FROZEN_IFNET_MODULES: Tuple[str, ...] = ("encode", "block0", "block1")
TRAINABLE_IFNET_MODULES: Tuple[str, ...] = ("block2", "block3", "block4")

DEFAULT_SEEDS: Tuple[int, ...] = (42, 1337)
DEFAULT_EPOCHS = 10
DEFAULT_TARGET_STEPS = 750
DEFAULT_BATCH_SIZE = 4
DEFAULT_MICRO_BATCH_SIZE = 2
DEFAULT_LR_FLOW = 3e-5
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_LAMBDA_DISTS = 0.5
DEFAULT_LAP_WEIGHT = 0.25
DEFAULT_LAP_LEVELS = 3
DEFAULT_EMA_DECAY = 0.99
DEFAULT_EMA_TAU = 0.0
DEFAULT_BOOTSTRAP_B = 2000

# Ambang ROI & strata terkunci
CHAR_ROI_ALPHA_THRESH = 0.5
CHAR_ROI_MIN_FRAC = 0.01  # >= 1% frame
BG_ROI_ALPHA_THRESH = 0.1
BG_ROI_MIN_FRAC = 0.05    # >= 5% frame
STRATUM_P33 = 30.84
STRATUM_P66 = 45.62

# Guard non-inferiority terkunci pra-run
NON_INFERIORITY_ABS_DELTA = 0.005
NON_INFERIORITY_REL_FRAC = 0.5

# 3 klip aksi held-out Val v3 terkunci a priori (1 per franchise, semua HM isnet_valid)
LOCKED_DEMO_CLIPS: Tuple[Dict[str, str], ...] = (
    {"Series_Group_ID": "CHAINSAW_MAN", "clip_id": "CLIP_0513"},
    {"Series_Group_ID": "FIRE_FORCE", "clip_id": "CLIP_2037"},
    {"Series_Group_ID": "TOKYO_GHOUL", "clip_id": "CLIP_4489"},
)
DEFAULT_DEMO_SEED = 42
DEFAULT_DEMO_FPS = 48
DEFAULT_DEMO_MAX_FRAMES = 48
DEFAULT_DEMO_CRF = 10


# ----------------------------------------------------------------------------- Guardrail, Path Aman, & IO Atomik


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256(path: Path, expected: str, label: str, skip: bool = False) -> str:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Berkas wajib {label} tidak ditemukan: {p}")
    actual = sha256_file(p)
    if not skip and actual.lower() != str(expected).lower():
        raise RuntimeError(
            f"SHA-256 mismatch untuk {label} ({p}): expected={expected}, actual={actual}"
        )
    return actual


def assert_not_frozen_output(data_root: Path, out_dir: Path) -> Path:
    """Tolak penulisan ke seluruh folder beku (termasuk subdirektori di dalamnya)."""
    root_res = Path(data_root).resolve()
    out_res = Path(out_dir).resolve()
    if out_res == root_res:
        raise ValueError(f"--out-dir tidak boleh sama dengan root proyek: {out_res}")
    for frozen_name in FROZEN_TOP_DIRS:
        frozen_path = (root_res / frozen_name).resolve()
        try:
            out_res.relative_to(frozen_path)
            raise ValueError(
                f"--out-dir ({out_res}) berada di dalam folder beku '{frozen_name}' ({frozen_path})"
            )
        except ValueError as exc:
            if "folder beku" in str(exc):
                raise
    return out_res


def resolve_safe_relpath(base_dir: Path, rel_path: str) -> Path:
    """Validasi path relatif secara leksikal (tolak absolut/drive/'..', aman untuk NTFS Junction)."""
    raw = str(rel_path or "").strip()
    if not raw:
        raise ValueError("Relative path tidak boleh kosong")
    norm = raw.replace("\\", "/")
    if norm.startswith("/") or norm.startswith("~") or (len(norm) >= 2 and norm[1] == ":"):
        raise ValueError(f"Path absolut/drive ditolak: {rel_path!r}")
    p = Path(norm)
    if p.is_absolute() or any(part == ".." for part in p.parts):
        raise ValueError(f"Path traversal/absolut ditolak: {rel_path!r}")
    return Path(base_dir) / p


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv_atomic(rows: Sequence[Mapping[str, Any]], columns: Sequence[str], out_path: Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=out_path.parent, prefix=out_path.name + ".", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(columns))
            w.writeheader()
            for r in rows:
                w.writerow({c: r.get(c, "") for c in columns})
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, out_path)
    finally:
        tmp.unlink(missing_ok=True)
    return out_path


def _write_json_atomic(obj: Any, out_path: Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=out_path.parent, prefix=out_path.name + ".", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, out_path)
    finally:
        tmp.unlink(missing_ok=True)
    return out_path


def _write_text_atomic(text: str, out_path: Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=out_path.parent, prefix=out_path.name + ".", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, out_path)
    finally:
        tmp.unlink(missing_ok=True)
    return out_path


def _save_alpha_atomic(alpha_f32: np.ndarray, out_path: Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    a_u8 = np.clip(np.rint(np.asarray(alpha_f32, dtype=np.float32) * 255.0), 0, 255).astype(np.uint8)
    fd, tmp_name = tempfile.mkstemp(dir=out_path.parent, prefix=out_path.stem + ".", suffix=".png")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        Image.fromarray(a_u8, mode="L").save(tmp, format="PNG", compress_level=1)
        os.replace(tmp, out_path)
    finally:
        tmp.unlink(missing_ok=True)
    return out_path


def _save_torch_atomic(obj: Any, out_path: Path) -> Path:
    import torch

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=out_path.parent, prefix=out_path.name + ".", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, out_path)
    finally:
        tmp.unlink(missing_ok=True)
    return out_path


def _load_rgb_u8(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.array(im.convert("RGB"), dtype=np.uint8, copy=True)


def _load_alpha_u8(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        arr = np.array(im, copy=True)
    if arr.dtype != np.uint8 or arr.ndim != 2:
        raise ValueError(f"Alpha harus 2D uint8 (mode L), didapat {arr.dtype} {arr.shape} pada {path}")
    return arr


def _release_memory() -> None:
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and torch_mod.cuda.is_available():
        torch_mod.cuda.empty_cache()


def _resolve_device(device_arg: str):
    import torch

    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(device_arg)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda diminta tetapi CUDA tidak tersedia")
    return dev


def _seed_everything(seed: int, device=None) -> None:
    import torch

    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if device is not None and getattr(device, "type", None) == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _nanmean_finite(vals: Sequence[float]) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    return float(np.mean(fin)) if fin.size > 0 else float("nan")


def _fmt(v: Any, nd: int = 4) -> str:
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return "NaN"
    return "NaN" if not math.isfinite(fv) else f"{fv:.{nd}f}"


def _fmt_signed(v: Any, nd: int = 4) -> str:
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return "NaN"
    return "NaN" if not math.isfinite(fv) else f"{fv:+.{nd}f}"


# ----------------------------------------------------------------------------- Validasi Bijeksi _alpha/ & Filter Asimetris


def expected_alpha_relpath(row: Mapping[str, str], frame_key: str) -> str:
    series = str(row["Series_Group_ID"]).strip()
    clip = str(row["clip_id"]).strip()
    tid = str(row["triplet_id"]).strip()
    return f"_alpha/{series}/{clip}/{tid}_alpha_{frame_key}.png"


def validate_pilot300_alpha_bijection(
    pilot_rows: Sequence[Mapping[str, str]],
    clean_root: Path,
    nobg_root: Path,
    expected_hw: Tuple[int, int] = (PATCH_SIZE, PATCH_SIZE),
) -> Dict[str, Any]:
    """
    Validasi bijeksi keras 1:1 antara `pilot300_manifest_final.csv`, `_alpha/`, dan
    `05_PATCHES_576_V3_CLEAN`:
      * Tidak ada `triplet_id` duplikat.
      * Tepat `3 * len(pilot_rows)` berkas alpha di `_alpha/` (0 missing, 0 orphan).
      * Setiap alpha berdimensi `expected_hw`, dtype `uint8`, dan `sum(alpha) > 0`.
      * Seluruh `3 * len(pilot_rows)` berkas WebP sumber tersedia di `clean_root`.
    """
    clean_root = Path(clean_root)
    nobg_root = Path(nobg_root)
    alpha_root = nobg_root / "_alpha"
    if not alpha_root.is_dir():
        raise FileNotFoundError(f"Folder _alpha tidak ditemukan: {alpha_root}")

    tids = [str(r["triplet_id"]).strip() for r in pilot_rows]
    if not tids:
        raise ValueError("pilot300 manifest kosong")
    if len(set(tids)) != len(tids):
        raise ValueError("pilot300 manifest memuat triplet_id duplikat")

    expected_alpha_files: Set[Path] = set()
    missing_webp: List[str] = []
    missing_alpha: List[str] = []
    bad_shape_alpha: List[str] = []
    empty_alpha: List[str] = []

    for row in pilot_rows:
        for fk in ("A", "B", "C"):
            webp_rel = str(row[f"rel_{fk}"]).strip()
            webp_p = resolve_safe_relpath(clean_root, webp_rel)
            if not webp_p.is_file():
                missing_webp.append(webp_rel)

            a_rel = expected_alpha_relpath(row, fk)
            a_p = resolve_safe_relpath(nobg_root, a_rel)
            expected_alpha_files.add(a_p.resolve())
            if not a_p.is_file():
                missing_alpha.append(a_rel)
                continue
            arr = _load_alpha_u8(a_p)
            if tuple(arr.shape) != tuple(expected_hw):
                bad_shape_alpha.append(f"{a_rel}:{arr.shape}")
            if int(arr.sum()) <= 0:
                empty_alpha.append(a_rel)

    actual_alpha_files = {p.resolve() for p in alpha_root.rglob("*.png") if p.is_file()}
    orphan_alpha = sorted(str(p.relative_to(nobg_root.resolve())) for p in (actual_alpha_files - expected_alpha_files))

    errors: List[str] = []
    if missing_webp:
        errors.append(f"{len(missing_webp)} WebP hilang (contoh {missing_webp[:3]})")
    if missing_alpha:
        errors.append(f"{len(missing_alpha)} alpha hilang (contoh {missing_alpha[:3]})")
    if orphan_alpha:
        errors.append(f"{len(orphan_alpha)} alpha orphan di _alpha/ (contoh {orphan_alpha[:3]})")
    if bad_shape_alpha:
        errors.append(f"{len(bad_shape_alpha)} alpha salah dimensi (contoh {bad_shape_alpha[:3]})")
    if empty_alpha:
        errors.append(f"{len(empty_alpha)} alpha kosong sum==0 (contoh {empty_alpha[:3]})")
    if errors:
        raise RuntimeError("Validasi bijeksi _alpha/ vs pilot300 gagal: " + "; ".join(errors))

    return {
        "n_triplets": len(pilot_rows),
        "n_alpha_files": len(expected_alpha_files),
        "n_webp_files": len(pilot_rows) * 3,
        "expected_hw": list(expected_hw),
        "bijection_ok": True,
    }


def detect_asymmetric_edit_triplets(
    pilot_rows: Sequence[Mapping[str, str]],
    nobg_root: Path,
) -> Set[str]:
    """Kembalikan himpunan `triplet_id` yang memiliki parameter cutlog asimetris antar-frame A/B/C."""
    logs_dir = Path(nobg_root) / "_logs"
    asym: Set[str] = set()
    for row in pilot_rows:
        tid = str(row["triplet_id"]).strip()
        p = logs_dir / f"{tid}_cutlog.json"
        if not p.is_file():
            continue
        blob = json.loads(p.read_text(encoding="utf-8"))
        pf = blob.get("per_frame", {})
        pa = pf.get("A", {}).get("params", {})
        pb = pf.get("B", {}).get("params", {})
        pc = pf.get("C", {}).get("params", {})
        if not (pa == pb == pc):
            asym.add(tid)
    return asym


def compute_pilot300_flicker_summary(
    pilot_rows: Sequence[Mapping[str, str]],
    nobg_root: Path,
) -> Dict[str, Any]:
    """Hitung metrik `compute_mask_temporal_flicker` atas seluruh `pilot300` (diagnostik konsistensi masker)."""
    from scripts.vfi_v2.character_bg_roi import compute_mask_temporal_flicker

    nobg_root = Path(nobg_root)
    asym_set = detect_asymmetric_edit_triplets(pilot_rows, nobg_root)
    ious_all, xors_all, jumps_all = [], [], []
    ious_asym, ious_sym = [], []
    for row in pilot_rows:
        tid = str(row["triplet_id"]).strip()
        alphas = [
            _load_alpha_u8(resolve_safe_relpath(nobg_root, expected_alpha_relpath(row, fk))).astype(np.float32) / 255.0
            for fk in ("A", "B", "C")
        ]
        st = compute_mask_temporal_flicker(alphas, thresh=CHAR_ROI_ALPHA_THRESH)
        ious_all.append(float(st["adj_iou_median"]))
        xors_all.append(float(st["boundary_xor_mean"]))
        jumps_all.append(float(st["area_jump_p95_pct"]))
        if tid in asym_set:
            ious_asym.append(float(st["adj_iou_median"]))
        else:
            ious_sym.append(float(st["adj_iou_median"]))
    return {
        "n_triplets": len(pilot_rows),
        "n_asymmetric_edits": len(asym_set),
        "n_symmetric_edits": len(pilot_rows) - len(asym_set),
        "adj_iou_median_mean": _nanmean_finite(ious_all),
        "adj_iou_median_symmetric_mean": _nanmean_finite(ious_sym),
        "adj_iou_median_asymmetric_mean": _nanmean_finite(ious_asym),
        "boundary_xor_mean": _nanmean_finite(xors_all),
        "area_jump_p95_pct_mean": _nanmean_finite(jumps_all),
    }


# ----------------------------------------------------------------------------- Komposit Abu-Abu, Augmentasi, & Dataset


def composite_neutral_gray(
    rgb_01: Any,
    alpha_01: Any,
    gray_val: float = NEUTRAL_GRAY_01,
) -> Any:
    """
    Komposit tepat 1x RGB asli `[...,H,W]` (atau `[H,W,3]`) dengan alpha `[0,1]` ke abu-abu netral:
        out = rgb * alpha + gray_val * (1 - alpha)
    Berlaku identik untuk `torch.Tensor` maupun `np.ndarray` float32.
    """
    return rgb_01 * alpha_01 + float(gray_val) * (1.0 - alpha_01)


def deterministic_aug_params(seed: int, epoch: int, index: int) -> Dict[str, int]:
    """Augmentasi deterministik berpasangan identik lintas ketiga arm untuk `(seed, epoch, index)`."""
    rng = random.Random((int(seed) << 40) + (int(epoch) << 24) + int(index))
    return {
        "hflip": rng.randrange(2),
        "vflip": rng.randrange(2),
        "reverse": rng.randrange(2),
    }


def make_v3_pilot_dataset(
    clean_root: Path,
    nobg_root: Path,
    rows: Sequence[Mapping[str, str]],
    arm: str,
    seed: int = 42,
    gray_val: float = NEUTRAL_GRAY_01,
):
    """
    Bangun `torch.utils.data.Dataset` untuk pilot v3 (full 576x576, tanpa sub-crop).
    Ketiga arm membaca RGB WebP identik dari `clean_root` + alpha per-frame dari `nobg_root/_alpha/`.
    """
    if arm not in TRAIN_ARMS:
        raise ValueError(f"Arm tidak dikenal: {arm!r} (harus salah satu {TRAIN_ARMS})")
    import torch
    from torch.utils.data import Dataset

    class V3PilotDataset(Dataset):
        def __init__(self) -> None:
            self.clean_root = Path(clean_root)
            self.nobg_root = Path(nobg_root)
            self.rows = list(rows)
            self.arm = arm
            self.seed = int(seed)
            self.gray_val = float(gray_val)
            self.epoch = 0

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, index: int):
            row = self.rows[index]
            imgs = [
                _load_rgb_u8(resolve_safe_relpath(self.clean_root, str(row[f"rel_{fk}"]).strip()))
                for fk in ("A", "B", "C")
            ]
            alphas = [
                _load_alpha_u8(resolve_safe_relpath(self.nobg_root, expected_alpha_relpath(row, fk))).astype(np.float32)
                / 255.0
                for fk in ("A", "B", "C")
            ]

            aug = deterministic_aug_params(self.seed, self.epoch, index)
            sy = slice(None, None, -1) if aug["vflip"] else slice(None)
            sx = slice(None, None, -1) if aug["hflip"] else slice(None)
            imgs = [np.ascontiguousarray(im[sy, sx]) for im in imgs]
            alphas = [np.ascontiguousarray(al[sy, sx]) for al in alphas]

            # Temporal reversal menukar (A, alpha_A) <-> (C, alpha_C); B dan alpha_B tetap di tengah.
            if aug["reverse"]:
                imgs.reverse()
                alphas.reverse()

            t_imgs = [torch.from_numpy(im).permute(2, 0, 1).float().div_(255.0) for im in imgs]
            t_alphas = [torch.from_numpy(al).unsqueeze(0).float() for al in alphas]

            if self.arm == "ft_nobg":
                # Komposit tiap frame dengan alpha-nya sendiri (A<-a_A, B<-a_B, C<-a_C) tepat 1x!
                t_imgs = [
                    composite_neutral_gray(im, al, gray_val=self.gray_val)
                    for im, al in zip(t_imgs, t_alphas)
                ]
                spatial_w = torch.ones_like(t_alphas[1])
            elif self.arm == "ft_fullbg":
                spatial_w = torch.ones_like(t_alphas[1])
            elif self.arm == "ft_char_weighted":
                spatial_w = 1.0 + 2.0 * t_alphas[1]
            else:
                raise ValueError(f"Arm tidak didukung: {self.arm!r}")

            return (
                t_imgs[0],
                t_imgs[1],
                t_imgs[2],
                spatial_w,
                torch.tensor(0.5, dtype=torch.float32),
                str(row["triplet_id"]),
            )

    return V3PilotDataset()


# ----------------------------------------------------------------------------- Model IFNet_HDv3 Murni (Skala Tetap 1.0)


def build_pure_ifnet_model(pretrained_path: Path, device, trainable: bool = True):
    """
    Bangun wrapper `PureIFNetFixedScale` (`IFNet_HDv3` murni, skala tetap `1.0`).
    Jika `trainable=True`, hanya `block2..4` yang trainable; `encode, block0, block1`
    dibekukan dan tetap `.eval()`.
    """
    import torch
    import torch.nn as nn
    from scripts.vfi_v2.rife_refine_models import pad_to_factor
    from model import warplayer

    r3lib = importlib.import_module("scripts.05_train_rife_v2_r3")
    warplayer.device = device
    warplayer.backwarp_tenGrid.clear()
    backbone = r3lib.load_backbone(Path(pretrained_path), device)

    class PureIFNetFixedScale(nn.Module):
        def __init__(self, flownet: nn.Module, allow_train: bool) -> None:
            super().__init__()
            self.flownet = copy.deepcopy(flownet) if allow_train else flownet
            self.allow_train = bool(allow_train)
            for p in self.flownet.parameters():
                p.requires_grad_(False)
            if self.allow_train:
                for mod_name in TRAINABLE_IFNET_MODULES:
                    for p in getattr(self.flownet, mod_name).parameters():
                        p.requires_grad_(True)

        def train(self, mode: bool = True):
            super().train(mode)
            if not self.allow_train:
                self.flownet.eval()
            else:
                for mod_name in FROZEN_IFNET_MODULES:
                    getattr(self.flownet, mod_name).eval()
            return self

        def forward(self, img0: torch.Tensor, img1: torch.Tensor, timestep=0.5) -> torch.Tensor:
            if warplayer.device != img0.device:
                warplayer.device = img0.device
                warplayer.backwarp_tenGrid.clear()
            b, _, h, w = img0.shape
            if torch.is_tensor(timestep):
                tt = timestep.to(device=img0.device, dtype=img0.dtype).view(b, 1, 1, 1)
            else:
                tt = torch.full((b, 1, 1, 1), float(timestep), device=img0.device, dtype=img0.dtype)
            ap, _, _ = pad_to_factor(img0, PAD_FACTOR_10)
            cp, _, _ = pad_to_factor(img1, PAD_FACTOR_10)
            _, _, merged = self.flownet(
                torch.cat([ap, cp], dim=1),
                timestep=tt,
                scale_list=list(SCALE_10_LIST),
            )
            return merged[-1].clamp(0.0, 1.0)[:, :, :h, :w]

    model = PureIFNetFixedScale(backbone, allow_train=trainable).to(device)
    del backbone
    return model


def _set_cosine_lr(optimizer, step: int, warmup_steps: int, total_steps: int, min_lr: float = 1e-6) -> None:
    for group in optimizer.param_groups:
        base = float(group["initial_lr"])
        if warmup_steps > 0 and step < warmup_steps:
            group["lr"] = base * float(step + 1) / float(warmup_steps)
        else:
            denom = max(1, total_steps - warmup_steps - 1)
            frac = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
            group["lr"] = min_lr + (base - min_lr) * 0.5 * (1.0 + math.cos(math.pi * frac))


# ----------------------------------------------------------------------------- Stage 1: prep_val_alpha


def _default_probe_cfr(video_path: Path, ffprobe_exe: Optional[str] = None) -> Dict[str, Any]:
    fp = ffprobe_exe or importlib.import_module("scripts.08d_build_dospem_bg_vs_full_demo")._resolve_exe("ffprobe")
    cmd = [
        fp,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=r_frame_rate,avg_frame_rate,nb_frames",
        "-of",
        "json",
        str(video_path),
    ]
    res = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, check=False, timeout=30)
    if res.returncode != 0:
        return {"ok": False, "is_cfr": False, "frame_pts": [], "error": res.stderr.decode("utf-8", "replace").strip()}
    info = json.loads(res.stdout.decode("utf-8", "replace"))
    streams = info.get("streams") or []
    if not streams:
        return {"ok": False, "is_cfr": False, "frame_pts": [], "error": "no video stream"}
    st = streams[0]
    r_fr = str(st.get("r_frame_rate") or "")
    avg_fr = str(st.get("avg_frame_rate") or "")

    def _parse_rate(s: str) -> float:
        if "/" in s:
            num, den = s.split("/", 1)
            d = float(den)
            return float(num) / d if d != 0 else float("nan")
        return float(s) if s else float("nan")

    rf, af = _parse_rate(r_fr), _parse_rate(avg_fr)
    is_cfr = bool(math.isfinite(rf) and math.isfinite(af) and rf > 0 and abs(rf - af) / rf < 0.01)

    # Probe PTS aktual via demux paket kontainer (tanpa decode piksel, ~27x lebih cepat)
    pts_cmd = [
        fp,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "packet=pts_time",
        "-of",
        "json",
        str(video_path),
    ]
    pts_res = subprocess.run(pts_cmd, stdin=subprocess.DEVNULL, capture_output=True, check=False, timeout=30)
    frame_pts: List[float] = []
    if pts_res.returncode == 0:
        try:
            pts_info = json.loads(pts_res.stdout.decode("utf-8", "replace"))
            vals: List[float] = []
            for pkt in pts_info.get("packets") or []:
                raw = pkt.get("pts_time")
                if raw is None or raw == "":
                    continue
                try:
                    v = float(raw)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(v):
                    vals.append(v)
            frame_pts = sorted(vals)
        except ValueError:
            frame_pts = []
    return {
        "ok": True,
        "is_cfr": is_cfr,
        "r_frame_rate": r_fr,
        "avg_frame_rate": avg_fr,
        "frame_pts": frame_pts,
    }


def run_prep_val_alpha(
    data_root: Path,
    out_dir: Path,
    val_manifest_path: Optional[Path] = None,
    pilot_manifest_path: Optional[Path] = None,
    pretrained_path: Optional[Path] = None,
    device_arg: str = "auto",
    resume: bool = True,
    skip_sha_check: bool = False,
    segmenter_factory: Optional[Callable[[], Any]] = None,
    ffprobe_fn: Optional[Callable[[Path], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Stage `prep_val_alpha`:
      1. Verifikasi SHA-256 3 input terkunci + bijeksi `_alpha/` pilot300.
      2. Deduplikasi `rel_B` unik pada `Val v3` (`890` triplet), cache `alpha_B` via `ISNet-1080p`.
      3. Audit status CFR pada seluruh klip unik `Val v3` (`val_cfr_audit.json`).
      4. Tulis `val_alpha_manifest.csv` dan `val_alpha_summary.json`.
    """
    t0 = time.perf_counter()
    data_root = Path(data_root)
    out_dir = assert_not_frozen_output(data_root, Path(out_dir))
    prep_dir = out_dir / "prep"
    alpha_dir = prep_dir / "val_alphas"
    alpha_dir.mkdir(parents=True, exist_ok=True)

    pre_p = Path(pretrained_path) if pretrained_path else (data_root / DEFAULT_PRETRAINED_REL)
    pilot_p = Path(pilot_manifest_path) if pilot_manifest_path else (data_root / DEFAULT_PILOT300_MANIFEST_REL)
    val_p = Path(val_manifest_path) if val_manifest_path else (data_root / DEFAULT_VAL_V3_MANIFEST_REL)

    sha_flow = verify_sha256(pre_p, LOCKED_FLOWNET_SHA256, "pretrained/flownet.pkl", skip=skip_sha_check)
    sha_pilot = verify_sha256(pilot_p, LOCKED_PILOT300_SHA256, "pilot300_manifest_final.csv", skip=skip_sha_check)
    sha_val = verify_sha256(val_p, LOCKED_VAL_V3_SHA256, "val_v3_clean_manifest.csv", skip=skip_sha_check)

    pilot_rows = _read_csv(pilot_p)
    bijection = validate_pilot300_alpha_bijection(
        pilot_rows,
        clean_root=data_root / DEFAULT_CLEAN_V3_REL,
        nobg_root=data_root / DEFAULT_NOBG_V3_REL,
    )

    val_rows = _read_csv(val_p)
    if not val_rows:
        raise ValueError("val_v3_clean_manifest.csv kosong")
    val_base = val_p.parent

    # Deduplikasi rel_B unik
    seg = None
    owns_seg = False

    def _get_seg():
        nonlocal seg, owns_seg
        if seg is None:
            if segmenter_factory is not None:
                seg = segmenter_factory()
            else:
                from scripts.vfi_v2.character_bg_roi import AnimeCharacterSegmenter

                dev_req = str(device_arg).strip().lower()
                use_cuda = _resolve_device(device_arg).type == "cuda"
                seg = AnimeCharacterSegmenter(prefer_cuda=use_cuda, require_cuda=(dev_req == "cuda"))
                owns_seg = True
        return seg

    rel_b_to_alpha_rel: Dict[str, str] = {}
    alpha_stats_by_rel_b: Dict[str, Tuple[float, float]] = {}
    unique_segmented = 0
    skipped = 0

    try:
        for idx, row in enumerate(val_rows, start=1):
            tid = str(row["triplet_id"]).strip()
            rel_b = str(row["rel_B"]).strip()
            if rel_b in rel_b_to_alpha_rel:
                continue
            digest = hashlib.sha1(rel_b.encode("utf-8")).hexdigest()[:16]
            a_rel = f"val_alphas/{tid}_{digest}_alpha_B.png"
            a_path = prep_dir / a_rel
            if resume and a_path.is_file():
                ab = _load_alpha_u8(a_path).astype(np.float32) / 255.0
                skipped += 1
            else:
                img_b_path = resolve_safe_relpath(val_base, rel_b)
                if not img_b_path.is_file():
                    raise FileNotFoundError(f"Frame Val B tidak ditemukan untuk {tid}: {img_b_path}")
                fb_u8 = _load_rgb_u8(img_b_path)
                ab = np.asarray(_get_seg().predict_alpha(fb_u8), dtype=np.float32)
                _save_alpha_atomic(ab, a_path)
                unique_segmented += 1
            char_frac = float((ab >= CHAR_ROI_ALPHA_THRESH).mean())
            bg_frac = float((ab < BG_ROI_ALPHA_THRESH).mean())
            rel_b_to_alpha_rel[rel_b] = a_rel
            alpha_stats_by_rel_b[rel_b] = (char_frac, bg_frac)
            if idx % 100 == 0 or idx == len(val_rows):
                print(
                    f"[prep_val_alpha] {idx}/{len(val_rows)} (uniq_seg={unique_segmented}, skip={skipped})",
                    flush=True,
                )
    finally:
        if owns_seg and seg is not None:
            del seg
            _release_memory()

    # Audit CFR & PTS per clip_id unik sebelum menulis val_alpha_manifest.csv
    probe = ffprobe_fn if ffprobe_fn is not None else _default_probe_cfr
    clips_seen: Dict[str, str] = {}
    for row in val_rows:
        cid = str(row["clip_id"]).strip()
        vp = str(row.get("video_path") or "").strip()
        if cid and cid not in clips_seen:
            clips_seen[cid] = vp

    cfr_records: List[Dict[str, Any]] = []
    probe_by_clip: Dict[str, Dict[str, Any]] = {}
    n_cfr = 0
    n_vfr = 0
    n_missing_vid = 0
    for cid, vrel in sorted(clips_seen.items()):
        if not vrel:
            n_missing_vid += 1
            rec = {"clip_id": cid, "video_path": "", "ok": False, "is_cfr": False, "error": "empty_video_path"}
            cfr_records.append(rec)
            probe_by_clip[cid] = rec
            continue
        vp = resolve_safe_relpath(data_root, vrel)
        if not vp.is_file():
            n_missing_vid += 1
            rec = {"clip_id": cid, "video_path": vrel, "ok": False, "is_cfr": False, "error": "file_not_found"}
            cfr_records.append(rec)
            probe_by_clip[cid] = rec
            continue
        res = dict(probe(vp))
        if res.get("is_cfr"):
            n_cfr += 1
        else:
            n_vfr += 1
        probe_by_clip[cid] = res
        rec_light = {k: v for k, v in res.items() if k != "frame_pts"}
        rec_light["n_pts_frames"] = len(res.get("frame_pts") or [])
        cfr_records.append({"clip_id": cid, "video_path": vrel, **rec_light})

    # Hitung t_pts per triplet WAJIB dari PTS aktual kontainer (tanpa fallback cfr_index_ratio);
    # gagalkan keras bila PTS tidak tersedia atau tidak valid!
    out_rows: List[Dict[str, Any]] = []
    n_char_valid = 0
    n_bg_valid = 0
    n_t_from_pts = 0
    n_t_from_cfr = 0
    unresolved_t_clips: List[str] = []

    for row in val_rows:
        tid = str(row["triplet_id"]).strip()
        cid = str(row["clip_id"]).strip()
        rel_b = str(row["rel_B"]).strip()
        ia, ib, ic = int(row["idx_A"]), int(row["idx_B"]), int(row["idx_C"])
        cinfo = probe_by_clip.get(cid, {})
        fpts = cinfo.get("frame_pts") or []

        t_val = float("nan")
        t_src = ""
        if len(fpts) > max(ia, ib, ic):
            pa, pb, pc = float(fpts[ia]), float(fpts[ib]), float(fpts[ic])
            if math.isfinite(pa) and math.isfinite(pb) and math.isfinite(pc) and (pa < pb < pc):
                t_val = (pb - pa) / (pc - pa)
                t_src = "pts"
                n_t_from_pts += 1
        if not (t_src == "pts" and math.isfinite(t_val) and 0.0 < t_val < 1.0):
            unresolved_t_clips.append(f"{cid}({tid})")
            continue

        char_frac, bg_frac = alpha_stats_by_rel_b[rel_b]
        cv = char_frac >= CHAR_ROI_MIN_FRAC
        bv = bg_frac >= BG_ROI_MIN_FRAC
        n_char_valid += int(cv)
        n_bg_valid += int(bv)
        out_rows.append(
            {
                "triplet_id": tid,
                "clip_id": cid,
                "Series_Group_ID": str(row["Series_Group_ID"]).strip(),
                "rel_B": rel_b,
                "alpha_B_rel": rel_b_to_alpha_rel[rel_b],
                "t_pts": f"{t_val:.10f}",
                "t_source": t_src,
                "char_frac": f"{char_frac:.6f}",
                "bg_frac": f"{bg_frac:.6f}",
                "char_roi_valid": str(cv),
                "bg_roi_valid": str(bv),
            }
        )

    cfr_audit = {
        "n_unique_clips": len(clips_seen),
        "n_cfr": n_cfr,
        "n_non_cfr": n_vfr,
        "n_missing_video": n_missing_vid,
        "n_t_from_pts": n_t_from_pts,
        "n_t_from_cfr": n_t_from_cfr,
        "n_t_unresolved": len(unresolved_t_clips),
        "clips": cfr_records,
    }
    _write_json_atomic(cfr_audit, prep_dir / "val_cfr_audit.json")

    if unresolved_t_clips:
        raise RuntimeError(
            f"Tidak dapat menjamin nilai t_pts (PTS kontainer tidak tersedia/tidak valid; fallback CFR dinonaktifkan) pada "
            f"{len(unresolved_t_clips)} triplet, contoh: {unresolved_t_clips[:5]}"
        )

    _write_csv_atomic(
        out_rows,
        [
            "triplet_id", "clip_id", "Series_Group_ID", "rel_B", "alpha_B_rel",
            "t_pts", "t_source", "char_frac", "bg_frac", "char_roi_valid", "bg_roi_valid",
        ],
        prep_dir / "val_alpha_manifest.csv",
    )

    summary = {
        "sha256": {
            "flownet_pkl": sha_flow,
            "pilot300_manifest_final_csv": sha_pilot,
            "val_v3_clean_manifest_csv": sha_val,
        },
        "pilot300_bijection": bijection,
        "val_n_triplets": len(val_rows),
        "val_n_unique_rel_B": len(rel_b_to_alpha_rel),
        "val_unique_segmented": unique_segmented,
        "val_skipped_resume": skipped,
        "n_char_valid": n_char_valid,
        "n_bg_valid": n_bg_valid,
        "char_roi_alpha_thresh": CHAR_ROI_ALPHA_THRESH,
        "char_roi_min_frac": CHAR_ROI_MIN_FRAC,
        "bg_roi_alpha_thresh": BG_ROI_ALPHA_THRESH,
        "bg_roi_min_frac": BG_ROI_MIN_FRAC,
        "cfr_summary": {
            "n_unique_clips": len(clips_seen),
            "n_cfr": n_cfr,
            "n_non_cfr": n_vfr,
            "n_missing_video": n_missing_vid,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    _write_json_atomic(summary, prep_dir / "val_alpha_summary.json")
    return summary


# ----------------------------------------------------------------------------- Stage 2: train


def _resolve_checkpoint_path(
    ckpt_root: Path,
    arm: str,
    seed: int,
    fallback_total_steps: int,
) -> Path:
    """Resolve checkpoint EMA dari `train_summary.json` (prioritas), fallback ke `ema_step{N}.pt`."""
    summary_p = Path(ckpt_root) / "train_summary.json"
    run_key = f"{arm}/seed_{int(seed)}"
    if summary_p.is_file():
        try:
            blob = json.loads(summary_p.read_text(encoding="utf-8"))
            entry = blob.get(run_key) if isinstance(blob, dict) else None
            if isinstance(entry, dict) and entry.get("checkpoint"):
                cand = Path(str(entry["checkpoint"]))
                if cand.is_file():
                    return cand
        except (OSError, ValueError):
            pass
    return Path(ckpt_root) / arm / f"seed_{int(seed)}" / f"ema_step{int(fallback_total_steps)}.pt"


def run_train(
    data_root: Path,
    out_dir: Path,
    arms: Sequence[str] = TRAIN_ARMS,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    epochs: int = DEFAULT_EPOCHS,
    target_steps: Optional[int] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    micro_batch_size: int = DEFAULT_MICRO_BATCH_SIZE,
    lr_flow: float = DEFAULT_LR_FLOW,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    ema_decay: float = DEFAULT_EMA_DECAY,
    ema_tau: float = DEFAULT_EMA_TAU,
    workers: int = 0,
    exclude_asymmetric_edits: bool = False,
    device_arg: str = "auto",
    resume: bool = True,
    skip_sha_check: bool = False,
    pretrained_path: Optional[Path] = None,
    pilot_manifest_path: Optional[Path] = None,
    val_manifest_path: Optional[Path] = None,
    model_factory: Optional[Callable[[Any], Any]] = None,
    dists_factory: Optional[Callable[[Any], Any]] = None,
) -> Dict[str, Any]:
    """
    Stage `train`:
      Latih `IFNet_HDv3` murni (`block2..4` trainable, skala tetap `1.0`) untuk tiap `(arm, seed)`
      pada full `576x576` dengan RNG augmentasi berpasangan identik lintas arm.
      Menyimpan `ema_step{total_steps}.pt` (`ema_step750.pt` pada default 10 epoch x 75 step)
      dan `last_state.pt` bertanda tangan `signature` untuk `--resume`.
    """
    import torch
    from torch.utils.data import DataLoader
    from scripts.vfi_v2.losses_and_ema import ModelEMA, VFILoss, build_adamw_no_decay_1d
    from scripts.vfi_v2.metrics_and_stats_1080p import DISTSMetric

    data_root = Path(data_root)
    out_dir = assert_not_frozen_output(data_root, Path(out_dir))
    pre_p = Path(pretrained_path) if pretrained_path else (data_root / DEFAULT_PRETRAINED_REL)
    pilot_p = Path(pilot_manifest_path) if pilot_manifest_path else (data_root / DEFAULT_PILOT300_MANIFEST_REL)
    val_p = Path(val_manifest_path) if val_manifest_path else (data_root / DEFAULT_VAL_V3_MANIFEST_REL)

    sha_flow = verify_sha256(pre_p, LOCKED_FLOWNET_SHA256, "pretrained/flownet.pkl", skip=skip_sha_check)
    sha_pilot = verify_sha256(pilot_p, LOCKED_PILOT300_SHA256, "pilot300_manifest_final.csv", skip=skip_sha_check)
    verify_sha256(val_p, LOCKED_VAL_V3_SHA256, "val_v3_clean_manifest.csv", skip=skip_sha_check)

    clean_root = data_root / DEFAULT_CLEAN_V3_REL
    nobg_root = data_root / DEFAULT_NOBG_V3_REL
    pilot_rows = _read_csv(pilot_p)
    validate_pilot300_alpha_bijection(pilot_rows, clean_root=clean_root, nobg_root=nobg_root)

    if exclude_asymmetric_edits:
        asym_set = detect_asymmetric_edit_triplets(pilot_rows, nobg_root)
        train_rows = [r for r in pilot_rows if str(r["triplet_id"]).strip() not in asym_set]
    else:
        train_rows = list(pilot_rows)

    if not train_rows:
        raise ValueError("Daftar train_rows kosong setelah filter")

    device = _resolve_device(device_arg)
    use_cuda = device.type == "cuda"
    amp_dtype = torch.float16 if use_cuda else torch.float32
    micro = int(batch_size) if int(micro_batch_size) <= 0 else min(int(batch_size), int(micro_batch_size))

    ckpt_root = out_dir / ("checkpoints_sym" if exclude_asymmetric_edits else "checkpoints")
    ckpt_root.mkdir(parents=True, exist_ok=True)
    summary_path = ckpt_root / "train_summary.json"
    results: Dict[str, Any] = {}
    if resume and summary_path.is_file():
        try:
            prev = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(prev, dict):
                results.update(prev)
        except (OSError, ValueError):
            pass

    # Kunci anggaran optimizer steps berdasarkan manifest penuh (bukan len(train_rows) pasca-filter)
    # sehingga run sensitivitas --exclude-asymmetric-edits tetap memakai anggaran 750 step yang adil.
    base_steps_per_epoch = math.ceil(len(pilot_rows) / int(batch_size))
    locked_total_steps = int(target_steps) if target_steps is not None else (int(epochs) * base_steps_per_epoch)
    if locked_total_steps <= 0:
        raise ValueError(f"target_steps harus > 0, didapat {locked_total_steps}")

    for seed in [int(s) for s in seeds]:
        for arm in arms:
            if arm not in TRAIN_ARMS:
                raise ValueError(f"Arm train tidak valid: {arm!r}")

            run_key = f"{arm}/seed_{seed}"
            run_dir = ckpt_root / arm / f"seed_{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)

            steps_per_epoch = math.ceil(len(train_rows) / int(batch_size))
            total_steps = locked_total_steps
            final_ckpt_name = f"ema_step{total_steps}.pt"
            final_ckpt = run_dir / final_ckpt_name
            last_ckpt = run_dir / "last_state.pt"
            hist_csv = run_dir / "train_history.csv"

            signature = {
                "script": "08f_run_v3_nobg_pilot",
                "arm": arm,
                "seed": int(seed),
                "flownet_sha256": sha_flow,
                "pilot300_sha256": sha_pilot,
                "n_train": len(train_rows),
                "exclude_asymmetric_edits": bool(exclude_asymmetric_edits),
                "arch": "IFNet_HDv3_pure_scale1.0_block2to4",
                "patch_size": PATCH_SIZE,
                "neutral_gray_u8": NEUTRAL_GRAY_U8,
                "epochs": int(epochs),
                "total_steps": int(total_steps),
                "batch_size": int(batch_size),
                "lr_flow": float(lr_flow),
                "weight_decay": float(weight_decay),
                "lambda_dists": DEFAULT_LAMBDA_DISTS,
                "lap_weight": DEFAULT_LAP_WEIGHT,
                "lap_levels": DEFAULT_LAP_LEVELS,
                "ema_decay": float(ema_decay),
                "ema_tau": float(ema_tau),
            }

            if resume and final_ckpt.is_file():
                blob = torch.load(final_ckpt, map_location="cpu", weights_only=True)
                sig_ok = isinstance(blob, dict) and blob.get("signature") == signature
                opt_ok = isinstance(blob, dict) and int(blob.get("optimizer_steps", -1)) == total_steps
                ema_ok = isinstance(blob, dict) and int(blob.get("ema_updates", -1)) == total_steps
                if sig_ok and opt_ok and ema_ok:
                    print(f"[train:{run_key}] skip (--resume, {final_ckpt_name} cocok)", flush=True)
                    results[run_key] = {
                        "status": "skipped_resume",
                        "checkpoint": str(final_ckpt),
                        "total_steps": total_steps,
                        "optimizer_steps": int(blob.get("optimizer_steps", total_steps)),
                        "skipped_overflow_steps": int(blob.get("skipped_overflow_steps", 0)),
                        "ema_updates": int(blob.get("ema_updates", total_steps)),
                    }
                    del blob
                    continue
                raise ValueError(
                    f"Checkpoint final tidak valid pada {final_ckpt} untuk --resume "
                    f"(sig_ok={sig_ok}, optimizer_steps={blob.get('optimizer_steps') if isinstance(blob, dict) else None}, "
                    f"ema_updates={blob.get('ema_updates') if isinstance(blob, dict) else None}, expected={total_steps}); "
                    f"gunakan --out-dir baru atau hapus run lama."
                )

            run_t0 = time.perf_counter()
            _seed_everything(seed, device)
            model = (
                model_factory(device)
                if model_factory is not None
                else build_pure_ifnet_model(pre_p, device=device, trainable=True)
            )
            optimizer = build_adamw_no_decay_1d(model, lr=float(lr_flow), weight_decay=float(weight_decay))
            for grp in optimizer.param_groups:
                grp["initial_lr"] = float(grp["lr"])
            scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
            dists = (
                dists_factory(device)
                if dists_factory is not None
                else DISTSMetric(pretrained=True, use_bf16_backbone=False).to(device).eval()
            )
            criterion = VFILoss(
                dists,
                lambda_dists=DEFAULT_LAMBDA_DISTS,
                lap_weight=DEFAULT_LAP_WEIGHT,
                lap_levels=DEFAULT_LAP_LEVELS,
            )
            ema = ModelEMA(model, decay=float(ema_decay), tau=float(ema_tau))

            start_epoch = 0
            optimizer_steps = 0
            skipped_overflow_steps = 0
            history_rows: List[Dict[str, Any]] = []
            if resume and last_ckpt.is_file():
                st = torch.load(last_ckpt, map_location="cpu", weights_only=True)
                if st.get("signature") != signature:
                    raise ValueError(f"Konfigurasi --resume untuk {run_key} berbeda dari {last_ckpt}")
                model.load_state_dict(st["model"])
                optimizer.load_state_dict(st["optimizer"])
                if scaler.is_enabled() and st.get("scaler"):
                    scaler.load_state_dict(st["scaler"])
                if st.get("ema") is not None:
                    ema.load_state_dict(st["ema"])
                start_epoch = int(st.get("epoch", 0))
                optimizer_steps = int(st.get("optimizer_steps", ema.updates))
                skipped_overflow_steps = int(st.get("skipped_overflow_steps", 0))
                history_rows = list(st.get("history", []))
                del st
                print(
                    f"[train:{run_key}] resume dari epoch {start_epoch} (opt_steps={optimizer_steps}/{total_steps})",
                    flush=True,
                )

            ds = make_v3_pilot_dataset(clean_root, nobg_root, train_rows, arm=arm, seed=seed)
            use_spatial_w = arm == "ft_char_weighted"
            warmup_steps = steps_per_epoch
            max_batches_cap = max(total_steps * 2, total_steps + steps_per_epoch)
            batches_seen_total = 0

            try:
                epoch = start_epoch
                while optimizer_steps < total_steps:
                    ep_t0 = time.perf_counter()
                    model.train()
                    ds.epoch = epoch
                    gen = torch.Generator().manual_seed(int(seed) + epoch)
                    order = torch.randperm(len(ds), generator=gen).tolist()
                    batch_indices = [order[i : i + int(batch_size)] for i in range(0, len(order), int(batch_size))]
                    loader = DataLoader(
                        ds,
                        batch_sampler=batch_indices,
                        num_workers=int(workers),
                        pin_memory=use_cuda,
                    )

                    ep_loss = ep_charb = ep_lap = ep_dists = 0.0
                    n_batches = 0
                    ep_opt_steps = 0
                    for step_in_ep, batch in enumerate(loader):
                        if optimizer_steps >= total_steps:
                            break
                        if batches_seen_total >= max_batches_cap:
                            raise RuntimeError(
                                f"Terlalu banyak FP16 overflow pada {run_key}: "
                                f"optimizer_steps={optimizer_steps}/{total_steps} setelah {batches_seen_total} batch"
                            )
                        batches_seen_total += 1

                        a, b, c, sw, t_pts, _ = batch
                        a = a.to(device=device, dtype=torch.float32, non_blocking=use_cuda)
                        b = b.to(device=device, dtype=torch.float32, non_blocking=use_cuda)
                        c = c.to(device=device, dtype=torch.float32, non_blocking=use_cuda)
                        sw = sw.to(device=device, dtype=torch.float32, non_blocking=use_cuda)
                        t_pts = t_pts.to(device=device, dtype=torch.float32, non_blocking=use_cuda)

                        # Jadwal LR mengikuti jumlah update optimizer aktual!
                        _set_cosine_lr(optimizer, optimizer_steps, warmup_steps, total_steps)
                        optimizer.zero_grad(set_to_none=True)

                        b_loss = b_charb = b_lap = b_dists = 0.0
                        bsz = len(a)
                        for st_i in range(0, bsz, micro):
                            sl = slice(st_i, st_i + micro)
                            frac = float(len(a[sl])) / float(bsz)
                            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_cuda):
                                pred = model(a[sl], c[sl], t_pts[sl])
                                loss, parts = criterion(
                                    pred,
                                    b[sl],
                                    spatial_weight=sw[sl] if use_spatial_w else None,
                                )
                            if not bool(torch.isfinite(loss)):
                                raise FloatingPointError(
                                    f"Non-finite train loss pada {run_key} ep={epoch+1} step={step_in_ep+1}"
                                )
                            scaler.scale(loss * frac).backward()
                            b_loss += float(parts["total"]) * frac
                            b_charb += float(parts["charb"]) * frac
                            b_lap += float(parts["lap"]) * frac
                            b_dists += float(parts["dists"]) * frac

                        scaler.unscale_(optimizer)
                        grad_norm = torch.nn.utils.clip_grad_norm_(
                            (p for p in model.parameters() if p.requires_grad), 1.0
                        )
                        if not scaler.is_enabled() and not bool(torch.isfinite(grad_norm)):
                            raise FloatingPointError(f"Non-finite gradient pada {run_key} ep={epoch+1}")
                        old_scale = scaler.get_scale()
                        scaler.step(optimizer)
                        scaler.update()
                        # Update optimizer_steps & EMA HANYA saat optimizer benar-benar melangkah
                        stepped = (not scaler.is_enabled()) or (scaler.get_scale() >= old_scale)
                        if stepped:
                            optimizer_steps += 1
                            ep_opt_steps += 1
                            ema.update(model)
                        else:
                            skipped_overflow_steps += 1

                        ep_loss += b_loss
                        ep_charb += b_charb
                        ep_lap += b_lap
                        ep_dists += b_dists
                        n_batches += 1

                    lrs = sorted({float(g["lr"]) for g in optimizer.param_groups})
                    row_hist = {
                        "arm": arm,
                        "seed": int(seed),
                        "epoch": epoch + 1,
                        "batches": n_batches,
                        "opt_steps_epoch": ep_opt_steps,
                        "optimizer_steps": optimizer_steps,
                        "skipped_overflow_steps": skipped_overflow_steps,
                        "loss_total": round(ep_loss / max(1, n_batches), 6),
                        "loss_charb": round(ep_charb / max(1, n_batches), 6),
                        "loss_lap": round(ep_lap / max(1, n_batches), 6),
                        "loss_dists": round(ep_dists / max(1, n_batches), 6),
                        "lr": f"{lrs[-1]:.3e}",
                        "ema_updates": int(ema.updates),
                        "elapsed_sec": round(time.perf_counter() - ep_t0, 2),
                    }
                    history_rows.append(row_hist)
                    _write_csv_atomic(history_rows, list(row_hist.keys()), hist_csv)

                    epoch += 1
                    state_blob = {
                        "arm": arm,
                        "seed": int(seed),
                        "epoch": epoch,
                        "optimizer_steps": optimizer_steps,
                        "skipped_overflow_steps": skipped_overflow_steps,
                        "signature": signature,
                        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "optimizer": optimizer.state_dict(),
                        "scaler": scaler.state_dict(),
                        "ema": {
                            "ema": {k: v.detach().cpu() for k, v in ema.ema.state_dict().items()},
                            "updates": int(ema.updates),
                        },
                        "history": history_rows,
                    }
                    _save_torch_atomic(state_blob, last_ckpt)
                    print(
                        f"[train:{run_key}] ep {epoch} opt_steps={optimizer_steps}/{total_steps} "
                        f"(skip_ovf={skipped_overflow_steps}) loss={row_hist['loss_total']:.5f} "
                        f"(charb={row_hist['loss_charb']:.5f}, lap={row_hist['loss_lap']:.5f}, "
                        f"dists={row_hist['loss_dists']:.5f}) ema={ema.updates} in {row_hist['elapsed_sec']}s",
                        flush=True,
                    )

                if optimizer_steps != total_steps or int(ema.updates) != total_steps:
                    raise RuntimeError(
                        f"Invarian step gagal pada {run_key}: optimizer_steps={optimizer_steps}, "
                        f"ema.updates={ema.updates}, expected={total_steps}"
                    )

                final_export = {
                    "arm": arm,
                    "seed": int(seed),
                    "epoch": epoch,
                    "total_steps": total_steps,
                    "optimizer_steps": optimizer_steps,
                    "skipped_overflow_steps": skipped_overflow_steps,
                    "signature": signature,
                    "ema_updates": int(ema.updates),
                    "model": {k: v.detach().cpu() for k, v in ema.ema.state_dict().items()},
                    "history": history_rows,
                }
                _save_torch_atomic(final_export, final_ckpt)
                results[run_key] = {
                    "status": "trained",
                    "checkpoint": str(final_ckpt),
                    "total_steps": total_steps,
                    "optimizer_steps": optimizer_steps,
                    "skipped_overflow_steps": skipped_overflow_steps,
                    "ema_updates": int(ema.updates),
                    "final_loss": history_rows[-1]["loss_total"] if history_rows else float("nan"),
                    "elapsed_sec": round(time.perf_counter() - run_t0, 2),
                }
            finally:
                del model, ema, optimizer, scaler, criterion, dists, ds
                _release_memory()

    _write_json_atomic(results, summary_path)
    return results


# ----------------------------------------------------------------------------- Metrik Evaluasi (SSIM map, ROI PSNR, Spatial LPIPS, DISTS)


def compute_ssim_map_11x11(pred_01: Any, gt_01: Any, sigma: float = 1.5, win_size: int = 11) -> Any:
    """
    Hitung peta SSIM per-piksel `[H, W]` (float32, rata-rata 3 kanal RGB, window Gaussian 11x11,
    `data_range=1.0`, `C1=0.01^2`, `C2=0.03^2`). Input `pred_01, gt_01`: `[1,3,H,W]` float32 `[0,1]`.
    """
    import torch
    import torch.nn.functional as F

    p = pred_01.float()
    g = gt_01.float()
    ax = torch.arange(win_size, device=p.device, dtype=torch.float32) - (win_size - 1) / 2.0
    g1 = torch.exp(-(ax * ax) / (2.0 * sigma * sigma))
    g1 = g1 / g1.sum()
    kh = g1.view(1, 1, 1, win_size).repeat(3, 1, 1, 1)
    kv = g1.view(1, 1, win_size, 1).repeat(3, 1, 1, 1)
    pad = win_size // 2

    def _blur(x: torch.Tensor) -> torch.Tensor:
        y = F.pad(x, (pad, pad, 0, 0), mode="reflect")
        y = F.conv2d(y, kh, groups=3)
        y = F.pad(y, (0, 0, pad, pad), mode="reflect")
        return F.conv2d(y, kv, groups=3)

    mu1 = _blur(p)
    mu2 = _blur(g)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu12 = mu1 * mu2
    sig1_sq = (_blur(p * p) - mu1_sq).clamp_min(0.0)
    sig2_sq = (_blur(g * g) - mu2_sq).clamp_min(0.0)
    sig12 = _blur(p * g) - mu12

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim_map = ((2.0 * mu12 + c1) * (2.0 * sig12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sig1_sq + sig2_sq + c2))
    return ssim_map[0].mean(dim=0)  # [H, W]


def _masked_psnr_u8(pred_u8: np.ndarray, gt_u8: np.ndarray, mask: Optional[np.ndarray]) -> float:
    diff = pred_u8.astype(np.float64) - gt_u8.astype(np.float64)
    if mask is None:
        mse = float(np.mean(diff * diff))
    else:
        if not bool(mask.any()):
            return float("nan")
        mse = float(np.mean((diff[mask]) ** 2))
    if mse <= 1e-12:
        return 100.0
    return 10.0 * math.log10((255.0 * 255.0) / mse)


def score_triplet_metrics(
    pred_u8: np.ndarray,
    gt_u8: np.ndarray,
    alpha_b: np.ndarray,
    dists_fn: Callable[[Any, Any], float],
    lpips_spatial_fn: Callable[[Any, Any], Any],
    device,
) -> Dict[str, float]:
    """
    Hitung seluruh 10 metrik evaluasi pada 1 triplet:
      * Whole: `whole_psnr`, `whole_ssim`, `whole_lpips` (720p_aa), `whole_dists` (1080p)
      * Char-ROI (`alpha_B >= 0.5`, valid jika `frac >= 1%`): `char_roi_psnr`, `char_roi_ssim`, `char_roi_lpips`
      * BG-ROI (`alpha_B < 0.1`, valid jika `frac >= 5%`): `bg_roi_psnr`, `bg_roi_ssim`, `bg_roi_lpips`
    Frame yang tidak memenuhi batas luas ROI valid menghasilkan `NaN`.
    """
    import torch
    import torch.nn.functional as F
    from scripts.vfi_v2.metrics_and_stats_1080p import to720_aa

    nan = float("nan")
    char_mask = alpha_b >= CHAR_ROI_ALPHA_THRESH
    bg_mask = alpha_b < BG_ROI_ALPHA_THRESH
    char_frac = float(char_mask.mean())
    bg_frac = float(bg_mask.mean())
    char_valid = char_frac >= CHAR_ROI_MIN_FRAC
    bg_valid = bg_frac >= BG_ROI_MIN_FRAC

    whole_psnr = _masked_psnr_u8(pred_u8, gt_u8, None)
    char_psnr = _masked_psnr_u8(pred_u8, gt_u8, char_mask) if char_valid else nan
    bg_psnr = _masked_psnr_u8(pred_u8, gt_u8, bg_mask) if bg_valid else nan

    p_t = torch.from_numpy(np.ascontiguousarray(pred_u8)).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(device)
    g_t = torch.from_numpy(np.ascontiguousarray(gt_u8)).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(device)

    with torch.inference_mode():
        ssim_map = compute_ssim_map_11x11(p_t, g_t)
        whole_ssim = float(ssim_map.mean().item())
        cm_t = torch.from_numpy(char_mask).to(device)
        bm_t = torch.from_numpy(bg_mask).to(device)
        char_ssim = float(ssim_map[cm_t].mean().item()) if char_valid else nan
        bg_ssim = float(ssim_map[bm_t].mean().item()) if bg_valid else nan

        whole_dists = float(dists_fn(p_t, g_t))

        # LPIPS-VGG spatial=True pada resolusi 720p_aa (atau ukuran gambar bila < 720p pada tes sintetis)
        h0, w0 = pred_u8.shape[:2]
        if h0 >= 720 and w0 >= 1280:
            p720 = to720_aa(p_t)
            g720 = to720_aa(g_t)
        else:
            p720 = p_t
            g720 = g_t
        lp_map = lpips_spatial_fn(p720 * 2.0 - 1.0, g720 * 2.0 - 1.0)
        if lp_map.ndim == 4:
            lp_map = lp_map[0, 0]
        elif lp_map.ndim == 3:
            lp_map = lp_map[0]
        lp_hw = lp_map.shape[-2:]
        a_t = torch.from_numpy(alpha_b.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
        if tuple(a_t.shape[-2:]) != tuple(lp_hw):
            a_lp = F.interpolate(a_t, size=lp_hw, mode="area")[0, 0]
        else:
            a_lp = a_t[0, 0]
        cm_lp = a_lp >= CHAR_ROI_ALPHA_THRESH
        bm_lp = a_lp < BG_ROI_ALPHA_THRESH
        whole_lpips = float(lp_map.mean().item())
        char_lpips = float(lp_map[cm_lp].mean().item()) if (char_valid and bool(cm_lp.any())) else nan
        bg_lpips = float(lp_map[bm_lp].mean().item()) if (bg_valid and bool(bm_lp.any())) else nan

    return {
        "whole_psnr": whole_psnr,
        "whole_ssim": whole_ssim,
        "whole_lpips": whole_lpips,
        "whole_dists": whole_dists,
        "char_roi_psnr": char_psnr,
        "char_roi_ssim": char_ssim,
        "char_roi_lpips": char_lpips,
        "char_roi_frac": char_frac,
        "bg_roi_psnr": bg_psnr,
        "bg_roi_ssim": bg_ssim,
        "bg_roi_lpips": bg_lpips,
        "bg_roi_frac": bg_frac,
    }


def classify_val_stratum(core_flow_p50_mean: float) -> str:
    if not math.isfinite(core_flow_p50_mean):
        return "UNKNOWN"
    if core_flow_p50_mean < STRATUM_P33:
        return "LM"
    if core_flow_p50_mean < STRATUM_P66:
        return "MM"
    return "HM"


def compute_clip_clustered_paired_bootstrap(
    rows_a: Sequence[Mapping[str, Any]],
    rows_b: Sequence[Mapping[str, Any]],
    metric: str,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_B,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Clip-clustered paired bootstrap 95% CI untuk `val(arm_a) - val(arm_b)`.
    Unit resampling = `clip_id` (selisih dirata-rata per klip terlebih dulu sehingga
    `n_clusters <= n_unique_clips`, tidak pernah menggandakan ukuran sampel).
    """
    from scripts.vfi_v2.metrics_and_stats_1080p import bootstrap_ci_mean

    map_a = {str(r["triplet_id"]): r for r in rows_a}
    map_b = {str(r["triplet_id"]): r for r in rows_b}
    common = sorted(set(map_a.keys()) & set(map_b.keys()))
    diffs_by_clip: Dict[str, List[float]] = {}
    n_triplets = 0
    for tid in common:
        va = float(map_a[tid][metric])
        vb = float(map_b[tid][metric])
        if math.isfinite(va) and math.isfinite(vb):
            cid = str(map_a[tid]["clip_id"])
            diffs_by_clip.setdefault(cid, []).append(va - vb)
            n_triplets += 1

    if not diffs_by_clip:
        return {
            "n_clusters": 0,
            "n_triplets": 0,
            "mean_diff": float("nan"),
            "ci_lo": float("nan"),
            "ci_hi": float("nan"),
            "significant_95": False,
        }
    clip_diffs = [float(np.mean(vs)) for _, vs in sorted(diffs_by_clip.items())]
    ci = bootstrap_ci_mean(clip_diffs, B=int(n_bootstrap), seed=int(seed))
    sig = bool(ci["ci_lo"] > 0.0 or ci["ci_hi"] < 0.0)
    return {
        "n_clusters": len(clip_diffs),
        "n_triplets": n_triplets,
        "mean_diff": float(ci["mean"]),
        "ci_lo": float(ci["ci_lo"]),
        "ci_hi": float(ci["ci_hi"]),
        "significant_95": sig,
    }


def average_rows_across_seeds(
    rows_by_seed: Mapping[int, Sequence[Mapping[str, Any]]],
    metrics: Sequence[str] = EVAL_METRICS,
) -> List[Dict[str, Any]]:
    """
    Rata-ratakan skor tiap `triplet_id` lintas seed SEBELUM bootstrap klaster klip,
    sehingga `n_clusters` tetap jujur `<= n_unique_clips` (bukan `n_seeds * n_clips`).
    """
    by_tid: Dict[str, List[Mapping[str, Any]]] = {}
    for _, rows in sorted(rows_by_seed.items()):
        for r in rows:
            by_tid.setdefault(str(r["triplet_id"]), []).append(r)

    averaged: List[Dict[str, Any]] = []
    for tid, group in sorted(by_tid.items()):
        base = dict(group[0])
        base["seed"] = "mean_across_seeds"
        for m in metrics:
            base[m] = _nanmean_finite([float(g[m]) for g in group])
        averaged.append(base)
    return averaged


def evaluate_locked_decision_rule(
    per_seed_paired: Sequence[Mapping[str, Any]],
    summary_rows: Sequence[Mapping[str, Any]],
    seeds: Sequence[int],
) -> Dict[str, Any]:
    """
    Evaluasi aturan keputusan terkunci:
      * Primer : `Δ char_roi_lpips (ft_nobg - ft_fullbg)` — menang jika `ci_hi < 0` konsisten di semua seed.
      * Guard  : `Δ whole_lpips (ft_nobg - ft_fullbg)` —
          - `pass_abs`: `ci_hi <= +0.005` di semua seed.
          - `pass_rel`: jika `gain = whole_lpips(pretrained) - whole_lpips(ft_fullbg) > 0`,
                        `ci_hi <= 0.5 * gain` di semua seed (dilaporkan eksplisit per seed).
    """
    pre_all = [r for r in summary_rows if r["arm"] == "pretrained" and r["split"] == "ALL"]
    pre_whole_lpips = float(pre_all[0]["whole_lpips_mean"]) if pre_all else float("nan")

    seed_details: List[Dict[str, Any]] = []
    for s in [int(x) for x in seeds]:
        char_row = next(
            (
                r for r in per_seed_paired
                if str(r["seed"]) == str(s)
                and r["comparison"] == "ft_nobg - ft_fullbg"
                and r["split"] == "ALL"
                and r["metric"] == "char_roi_lpips"
            ),
            None,
        )
        whole_row = next(
            (
                r for r in per_seed_paired
                if str(r["seed"]) == str(s)
                and r["comparison"] == "ft_nobg - ft_fullbg"
                and r["split"] == "ALL"
                and r["metric"] == "whole_lpips"
            ),
            None,
        )
        fullbg_sum = next(
            (r for r in summary_rows if r["arm"] == "ft_fullbg" and str(r["seed"]) == str(s) and r["split"] == "ALL"),
            None,
        )
        fullbg_lp = float(fullbg_sum["whole_lpips_mean"]) if fullbg_sum else float("nan")
        gain = (pre_whole_lpips - fullbg_lp) if (math.isfinite(pre_whole_lpips) and math.isfinite(fullbg_lp)) else float("nan")
        char_ci_hi = float(char_row["ci_hi"]) if char_row else float("nan")
        whole_ci_hi = float(whole_row["ci_hi"]) if whole_row else float("nan")
        pass_abs = bool(math.isfinite(whole_ci_hi) and whole_ci_hi <= NON_INFERIORITY_ABS_DELTA)
        if math.isfinite(gain) and gain > 0.0 and math.isfinite(whole_ci_hi):
            rel_bound = NON_INFERIORITY_REL_FRAC * gain
            pass_rel: Optional[bool] = bool(whole_ci_hi <= rel_bound)
        else:
            rel_bound = float("nan")
            pass_rel = None

        seed_details.append(
            {
                "seed": s,
                "char_lpips_mean_diff": float(char_row["mean_diff"]) if char_row else float("nan"),
                "char_lpips_ci_lo": float(char_row["ci_lo"]) if char_row else float("nan"),
                "char_lpips_ci_hi": char_ci_hi,
                "char_primary_win": bool(math.isfinite(char_ci_hi) and char_ci_hi < 0.0),
                "whole_lpips_mean_diff": float(whole_row["mean_diff"]) if whole_row else float("nan"),
                "whole_lpips_ci_hi": whole_ci_hi,
                "fullbg_gain_over_pretrained": gain,
                "guard_abs_bound": NON_INFERIORITY_ABS_DELTA,
                "guard_rel_bound": rel_bound,
                "pass_abs": pass_abs,
                "pass_rel": pass_rel,
            }
        )

    all_char_win = bool(seed_details) and all(d["char_primary_win"] for d in seed_details)
    all_pass_abs = bool(seed_details) and all(d["pass_abs"] for d in seed_details)
    rel_flags = [d["pass_rel"] for d in seed_details if d["pass_rel"] is not None]
    all_pass_rel = all(rel_flags) if rel_flags else None
    guard_ok = all_pass_abs and (all_pass_rel is not False)

    if all_char_win and guard_ok:
        verdict = "NOBG_WINS_CLEAN"
    elif all_char_win and not guard_ok:
        verdict = "NOBG_CHAR_BETTER_BUT_WHOLE_GUARD_FAILED"
    else:
        verdict = "NO_CONSISTENT_NOBG_WIN"

    return {
        "verdict": verdict,
        "all_seeds_char_primary_win": all_char_win,
        "all_seeds_guard_abs_pass": all_pass_abs,
        "all_seeds_guard_rel_pass": all_pass_rel,
        "pretrained_whole_lpips_mean": pre_whole_lpips,
        "per_seed": seed_details,
    }


# ----------------------------------------------------------------------------- Stage 3: eval


def _default_build_infer_fn(
    arm: str,
    ckpt_path: Optional[Path],
    pretrained_path: Path,
    device,
) -> Tuple[Callable[[np.ndarray, np.ndarray, float], np.ndarray], List[Any]]:
    import torch

    model = build_pure_ifnet_model(pretrained_path, device=device, trainable=(arm != "pretrained")).eval()
    if arm != "pretrained":
        if ckpt_path is None or not Path(ckpt_path).is_file():
            raise FileNotFoundError(f"Checkpoint EMA tidak ditemukan untuk {arm}: {ckpt_path}")
        blob = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        sd_raw = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
        sd = {k: v.to(device=device, dtype=torch.float32 if v.dtype.is_floating_point else v.dtype) for k, v in sd_raw.items()}
        model.load_state_dict(sd, strict=True)
        del blob

    @torch.inference_mode()
    def _infer(a_u8: np.ndarray, c_u8: np.ndarray, t_val: float = 0.5) -> np.ndarray:
        ta = torch.from_numpy(np.ascontiguousarray(a_u8)).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(device)
        tc = torch.from_numpy(np.ascontiguousarray(c_u8)).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(device)
        pred = model(ta, tc, float(t_val)).clamp(0.0, 1.0)
        return (pred[0] * 255.0).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()

    return _infer, [model]


def run_eval(
    data_root: Path,
    out_dir: Path,
    arms: Sequence[str] = EVAL_ARMS,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    epochs: int = DEFAULT_EPOCHS,
    target_steps: Optional[int] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_B,
    exclude_asymmetric_edits: bool = False,
    device_arg: str = "auto",
    resume: bool = True,
    skip_sha_check: bool = False,
    pretrained_path: Optional[Path] = None,
    pilot_manifest_path: Optional[Path] = None,
    val_manifest_path: Optional[Path] = None,
    infer_factory: Optional[Callable[[str, Optional[Path], Any], Tuple[Callable, List[Any]]]] = None,
    dists_factory: Optional[Callable[[Any], Tuple[Callable, List[Any]]]] = None,
    lpips_factory: Optional[Callable[[Any], Tuple[Callable, List[Any]]]] = None,
) -> Dict[str, Any]:
    """
    Stage `eval`:
      Evaluasi `pretrained` 1x + tiap `(arm, seed)` pada seluruh `Val v3` (`890` triplet),
      strata terkunci (`ALL/LM/MM/HM/S1/S2`), clip-clustered paired bootstrap per seed & lintas seed,
      aturan keputusan terkunci, flicker pilot300, serta `eval_summary.json` & `LAPORAN_PILOT_V3_NOBG.md`.
    """
    import torch
    from scripts.vfi_v2.metrics_and_stats_1080p import DISTSMetric

    t0 = time.perf_counter()
    data_root = Path(data_root)
    out_dir = assert_not_frozen_output(data_root, Path(out_dir))
    prep_dir = out_dir / "prep"
    ckpt_root = out_dir / ("checkpoints_sym" if exclude_asymmetric_edits else "checkpoints")
    eval_dir = out_dir / ("eval_sym" if exclude_asymmetric_edits else "eval")
    eval_dir.mkdir(parents=True, exist_ok=True)

    pre_p = Path(pretrained_path) if pretrained_path else (data_root / DEFAULT_PRETRAINED_REL)
    pilot_p = Path(pilot_manifest_path) if pilot_manifest_path else (data_root / DEFAULT_PILOT300_MANIFEST_REL)
    val_p = Path(val_manifest_path) if val_manifest_path else (data_root / DEFAULT_VAL_V3_MANIFEST_REL)
    sha_flow = verify_sha256(pre_p, LOCKED_FLOWNET_SHA256, "pretrained/flownet.pkl", skip=skip_sha_check)
    verify_sha256(pilot_p, LOCKED_PILOT300_SHA256, "pilot300_manifest_final.csv", skip=skip_sha_check)
    sha_val = verify_sha256(val_p, LOCKED_VAL_V3_SHA256, "val_v3_clean_manifest.csv", skip=skip_sha_check)

    val_alpha_manifest_p = prep_dir / "val_alpha_manifest.csv"
    if not val_alpha_manifest_p.is_file():
        raise FileNotFoundError(
            f"Cache alpha_B Val belum tersedia: {val_alpha_manifest_p}. Jalankan subcommand prep_val_alpha dulu."
        )
    sha_val_alpha = sha256_file(val_alpha_manifest_p)
    alpha_rows_by_tid = {str(r["triplet_id"]).strip(): r for r in _read_csv(val_alpha_manifest_p)}
    val_rows = _read_csv(val_p)
    val_base = val_p.parent

    # Siapkan metadata strata, step, dan t_pts terverifikasi (tolak bila t_pts hilang/invalid!)
    enriched_val: List[Dict[str, Any]] = []
    for row in val_rows:
        tid = str(row["triplet_id"]).strip()
        if tid not in alpha_rows_by_tid:
            raise KeyError(f"triplet_id {tid} tidak ditemukan pada val_alpha_manifest.csv")
        arow = alpha_rows_by_tid[tid]
        try:
            t_pts_val = float(arow["t_pts"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(
                f"Kolom t_pts tidak tersedia/invalid pada val_alpha_manifest.csv untuk {tid}; "
                "jalankan ulang prep_val_alpha agar PTS/CFR terverifikasi."
            ) from exc
        if not (math.isfinite(t_pts_val) and 0.0 < t_pts_val < 1.0):
            raise RuntimeError(f"Nilai t_pts tidak valid ({t_pts_val}) untuk {tid}")

        ab = float(row.get("core_flow_p50_ab") or "nan")
        bc = float(row.get("core_flow_p50_bc") or "nan")
        cf_mean = 0.5 * (ab + bc) if (math.isfinite(ab) and math.isfinite(bc)) else float("nan")
        step_val = int(float(row.get("step") or 2))
        enriched_val.append(
            {
                "triplet_id": tid,
                "clip_id": str(row["clip_id"]).strip(),
                "Series_Group_ID": str(row["Series_Group_ID"]).strip(),
                "step": f"S{step_val}",
                "stratum": classify_val_stratum(cf_mean),
                "core_flow_p50_mean": cf_mean,
                "t_pts": t_pts_val,
                "t_source": str(arow.get("t_source") or ""),
                "rel_A": str(row["rel_A"]).strip(),
                "rel_B": str(row["rel_B"]).strip(),
                "rel_C": str(row["rel_C"]).strip(),
                "alpha_B_rel": str(arow["alpha_B_rel"]).strip(),
            }
        )

    device = _resolve_device(device_arg)
    if dists_factory is not None:
        dists_fn, dists_objs = dists_factory(device)
    else:
        dists_net = DISTSMetric(pretrained=True, use_bf16_backbone=False).to(device).eval()

        def _dists_fn(p_t, g_t) -> float:
            return float(dists_net.forward_per_sample(p_t, g_t, require_grad=False).mean().item())

        dists_fn, dists_objs = _dists_fn, [dists_net]

    if lpips_factory is not None:
        lpips_fn, lpips_objs = lpips_factory(device)
    else:
        import lpips

        lp_net = lpips.LPIPS(net="vgg", spatial=True, verbose=False).to(device).eval()
        lpips_fn, lpips_objs = lp_net, [lp_net]

    pilot_rows = _read_csv(pilot_p)
    fallback_steps = int(target_steps) if target_steps is not None else (int(epochs) * math.ceil(len(pilot_rows) / int(batch_size)))

    # Daftar run yang dievaluasi: pretrained 1x, lalu tiap (arm, seed) (resolve dari train_summary.json dulu)
    eval_jobs: List[Tuple[str, str, Optional[Path]]] = []
    if "pretrained" in arms:
        eval_jobs.append(("pretrained", "shared", None))
    for s in [int(x) for x in seeds]:
        for arm in arms:
            if arm == "pretrained":
                continue
            ckpt = _resolve_checkpoint_path(ckpt_root, arm, s, fallback_steps)
            eval_jobs.append((arm, str(s), ckpt))

    triplet_cols = [
        "arm",
        "seed",
        "triplet_id",
        "clip_id",
        "Series_Group_ID",
        "stratum",
        "step",
        *EVAL_METRICS,
        "char_roi_frac",
        "bg_roi_frac",
    ]
    all_triplet_rows: List[Dict[str, Any]] = []
    rows_by_arm_seed: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}

    expected_tids = [item["triplet_id"] for item in enriched_val]
    expected_tids_sha = hashlib.sha256("\n".join(expected_tids).encode("utf-8")).hexdigest()
    alpha_png_hasher = hashlib.sha256()
    for item in sorted(enriched_val, key=lambda x: x["triplet_id"]):
        ap = resolve_safe_relpath(prep_dir, item["alpha_B_rel"])
        alpha_png_hasher.update(item["triplet_id"].encode("utf-8"))
        alpha_png_hasher.update(b"\x00")
        alpha_png_hasher.update(ap.read_bytes())
        alpha_png_hasher.update(b"\x00")
    val_alpha_pngs_sha = alpha_png_hasher.hexdigest()
    metrics_cfg_sig = {
        "metrics": list(EVAL_METRICS),
        "char_alpha": CHAR_ROI_ALPHA_THRESH,
        "char_min_frac": CHAR_ROI_MIN_FRAC,
        "bg_alpha": BG_ROI_ALPHA_THRESH,
        "bg_min_frac": BG_ROI_MIN_FRAC,
        "stratum_p33": STRATUM_P33,
        "stratum_p66": STRATUM_P66,
    }

    try:
        for arm, seed_lbl, ckpt_p in eval_jobs:
            cache_csv = eval_dir / f"per_triplet_{arm}_seed_{seed_lbl}.csv"
            cache_meta = eval_dir / f"per_triplet_{arm}_seed_{seed_lbl}.meta.json"
            if arm == "pretrained":
                ckpt_sha = sha_flow
            elif ckpt_p is not None and ckpt_p.is_file():
                ckpt_sha = sha256_file(ckpt_p)
            else:
                ckpt_sha = "mock_or_missing"

            eval_sig = {
                "arm": arm,
                "seed": seed_lbl,
                "ckpt_sha256": ckpt_sha,
                "val_manifest_sha256": sha_val,
                "val_alpha_manifest_sha256": sha_val_alpha,
                "val_alpha_pngs_sha256": val_alpha_pngs_sha,
                "expected_tids_sha256": expected_tids_sha,
                "metrics_config": metrics_cfg_sig,
            }

            if resume and cache_csv.is_file() and cache_meta.is_file():
                try:
                    meta_blob = json.loads(cache_meta.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    meta_blob = {}
                cached = _read_csv(cache_csv)
                cached_tids = [str(r.get("triplet_id") or "").strip() for r in cached]
                if meta_blob.get("signature") == eval_sig and cached_tids == expected_tids:
                    parsed = []
                    for r in cached:
                        nr = dict(r)
                        for k in (*EVAL_METRICS, "char_roi_frac", "bg_roi_frac"):
                            nr[k] = float(r[k])
                        parsed.append(nr)
                    rows_by_arm_seed[(arm, seed_lbl)] = parsed
                    all_triplet_rows.extend(parsed)
                    print(f"[eval:{arm}/seed_{seed_lbl}] skip (--resume, signature & ID cocok, {len(parsed)} triplet)", flush=True)
                    continue
                print(f"[eval:{arm}/seed_{seed_lbl}] cache lama/tidak cocok, evaluasi ulang...", flush=True)

            if infer_factory is not None:
                infer_fn, cleanup_objs = infer_factory(arm, ckpt_p, device)
            else:
                infer_fn, cleanup_objs = _default_build_infer_fn(arm, ckpt_p, pre_p, device)

            arm_rows: List[Dict[str, Any]] = []
            try:
                for idx, item in enumerate(enriched_val, start=1):
                    fa = _load_rgb_u8(resolve_safe_relpath(val_base, item["rel_A"]))
                    fb = _load_rgb_u8(resolve_safe_relpath(val_base, item["rel_B"]))
                    fc = _load_rgb_u8(resolve_safe_relpath(val_base, item["rel_C"]))
                    ab = _load_alpha_u8(resolve_safe_relpath(prep_dir, item["alpha_B_rel"])).astype(np.float32) / 255.0
                    pred = infer_fn(fa, fc, float(item["t_pts"]))
                    scores = score_triplet_metrics(pred, fb, ab, dists_fn, lpips_fn, device)
                    arm_rows.append(
                        {
                            "arm": arm,
                            "seed": seed_lbl,
                            "triplet_id": item["triplet_id"],
                            "clip_id": item["clip_id"],
                            "Series_Group_ID": item["Series_Group_ID"],
                            "stratum": item["stratum"],
                            "step": item["step"],
                            **scores,
                        }
                    )
                    if idx % 100 == 0 or idx == len(enriched_val):
                        print(f"[eval:{arm}/seed_{seed_lbl}] {idx}/{len(enriched_val)}", flush=True)
            finally:
                for obj in cleanup_objs:
                    del obj
                _release_memory()

            _write_csv_atomic(arm_rows, triplet_cols, cache_csv)
            _write_json_atomic({"signature": eval_sig, "n_triplets": len(arm_rows)}, cache_meta)
            rows_by_arm_seed[(arm, seed_lbl)] = arm_rows
            all_triplet_rows.extend(arm_rows)
    finally:
        for obj in (*dists_objs, *lpips_objs):
            del obj
        _release_memory()

    _write_csv_atomic(all_triplet_rows, triplet_cols, eval_dir / "eval_per_triplet.csv")

    # Ringkasan per (arm, seed, split) + lintas-seed mean
    splits = ("ALL", "LM", "MM", "HM", "S1", "S2")

    def _filter_split(rows: Sequence[Mapping[str, Any]], split: str) -> List[Mapping[str, Any]]:
        if split == "ALL":
            return list(rows)
        if split in ("LM", "MM", "HM"):
            return [r for r in rows if r["stratum"] == split]
        return [r for r in rows if r["step"] == split]

    summary_rows: List[Dict[str, Any]] = []
    for (arm, seed_lbl), rows in sorted(rows_by_arm_seed.items()):
        for sp in splits:
            sub = _filter_split(rows, sp)
            if not sub:
                continue
            rec: Dict[str, Any] = {
                "arm": arm,
                "seed": seed_lbl,
                "split": sp,
                "n_triplets": len(sub),
                "n_char_valid": sum(1 for r in sub if math.isfinite(float(r["char_roi_lpips"]))),
                "n_bg_valid": sum(1 for r in sub if math.isfinite(float(r["bg_roi_lpips"]))),
            }
            for m in EVAL_METRICS:
                rec[f"{m}_mean"] = _nanmean_finite([float(r[m]) for r in sub])
            summary_rows.append(rec)

    # Rata-rata lintas seed per (arm, triplet_id)
    avg_rows_by_arm: Dict[str, List[Dict[str, Any]]] = {}
    if ("pretrained", "shared") in rows_by_arm_seed:
        avg_rows_by_arm["pretrained"] = rows_by_arm_seed[("pretrained", "shared")]
    for arm in TRAIN_ARMS:
        s_map = {int(s): rows_by_arm_seed[(arm, str(s))] for s in seeds if (arm, str(s)) in rows_by_arm_seed}
        if s_map:
            avg_rows = average_rows_across_seeds(s_map, metrics=EVAL_METRICS)
            avg_rows_by_arm[arm] = avg_rows
            for sp in splits:
                sub = _filter_split(avg_rows, sp)
                if not sub:
                    continue
                rec = {
                    "arm": arm,
                    "seed": "mean_across_seeds",
                    "split": sp,
                    "n_triplets": len(sub),
                    "n_char_valid": sum(1 for r in sub if math.isfinite(float(r["char_roi_lpips"]))),
                    "n_bg_valid": sum(1 for r in sub if math.isfinite(float(r["bg_roi_lpips"]))),
                }
                for m in EVAL_METRICS:
                    rec[f"{m}_mean"] = _nanmean_finite([float(r[m]) for r in sub])
                summary_rows.append(rec)

    summary_cols = [
        "arm", "seed", "split", "n_triplets", "n_char_valid", "n_bg_valid",
        *[f"{m}_mean" for m in EVAL_METRICS],
    ]
    _write_csv_atomic(summary_rows, summary_cols, eval_dir / "eval_summary.csv")

    # Clip-clustered paired bootstrap 95% CI: per seed terpisah + gabungan rata-rata lintas seed
    paired_rows: List[Dict[str, Any]] = []
    seed_modes = [(str(int(s)), False) for s in seeds] + [("mean_across_seeds", True)]
    for mode_idx, (seed_lbl, is_avg) in enumerate(seed_modes):
        for c_idx, (arm_a, arm_b) in enumerate(PAIRED_COMPARISONS):
            if is_avg:
                ra = avg_rows_by_arm.get(arm_a)
                rb = avg_rows_by_arm.get(arm_b)
            else:
                ra = rows_by_arm_seed.get((arm_a, "shared" if arm_a == "pretrained" else seed_lbl))
                rb = rows_by_arm_seed.get((arm_b, "shared" if arm_b == "pretrained" else seed_lbl))
            if not ra or not rb:
                continue
            for sp_idx, sp in enumerate(splits):
                sa = _filter_split(ra, sp)
                sb = _filter_split(rb, sp)
                if not sa or not sb:
                    continue
                for m_idx, m in enumerate(EVAL_METRICS):
                    b_seed = 42 + mode_idx * 10000 + c_idx * 1000 + sp_idx * 100 + m_idx
                    ci = compute_clip_clustered_paired_bootstrap(sa, sb, m, n_bootstrap=n_bootstrap, seed=b_seed)
                    paired_rows.append(
                        {
                            "seed": seed_lbl,
                            "arm_a": arm_a,
                            "arm_b": arm_b,
                            "comparison": f"{arm_a} - {arm_b}",
                            "split": sp,
                            "metric": m,
                            "B": int(n_bootstrap),
                            **ci,
                        }
                    )

    paired_cols = [
        "seed", "arm_a", "arm_b", "comparison", "split", "metric", "B",
        "n_clusters", "n_triplets", "mean_diff", "ci_lo", "ci_hi", "significant_95",
    ]
    _write_csv_atomic(paired_rows, paired_cols, eval_dir / "paired_bootstrap_ci.csv")

    decision = evaluate_locked_decision_rule(paired_rows, summary_rows, seeds=seeds)
    flicker = compute_pilot300_flicker_summary(pilot_rows, nobg_root=data_root / DEFAULT_NOBG_V3_REL)

    # Kumpulkan ringkasan skipped_overflow_steps per (arm, seed) dari train_summary.json / checkpoint
    train_summary_runs: Dict[str, Any] = {}
    ts_path = ckpt_root / "train_summary.json"
    if ts_path.is_file():
        try:
            ts_blob = json.loads(ts_path.read_text(encoding="utf-8"))
            if isinstance(ts_blob, dict) and isinstance(ts_blob.get("runs"), dict):
                train_summary_runs = ts_blob["runs"]
        except (OSError, ValueError):
            train_summary_runs = {}

    train_overflow_summary: List[Dict[str, Any]] = []
    for arm, seed_lbl, ckpt_p in eval_jobs:
        if arm == "pretrained":
            continue
        run_key = f"{arm}_seed{seed_lbl}"
        run_info = train_summary_runs.get(run_key)
        opt_steps: Optional[int] = None
        ema_upd: Optional[int] = None
        skip_ovf: Optional[int] = None
        src = "unavailable"
        if isinstance(run_info, dict) and "skipped_overflow_steps" in run_info:
            opt_steps = int(run_info.get("optimizer_steps", run_info.get("total_steps", 0)))
            ema_upd = int(run_info.get("ema_updates", 0))
            skip_ovf = int(run_info.get("skipped_overflow_steps", 0))
            src = "train_summary.json"
        elif ckpt_p is not None and ckpt_p.is_file():
            try:
                cblob = torch.load(ckpt_p, map_location="cpu", weights_only=True)
                if isinstance(cblob, dict):
                    opt_steps = int(cblob.get("optimizer_steps", cblob.get("total_steps", 0)))
                    ema_upd = int(cblob.get("ema_updates", 0))
                    skip_ovf = int(cblob.get("skipped_overflow_steps", 0))
                    src = ckpt_p.name
                del cblob
            except Exception:
                pass
        train_overflow_summary.append(
            {
                "arm": arm,
                "seed": seed_lbl,
                "optimizer_steps": opt_steps,
                "ema_updates": ema_upd,
                "skipped_overflow_steps": skip_ovf,
                "source": src,
            }
        )

    eval_summary = {
        "seeds": [int(s) for s in seeds],
        "arms": list(arms),
        "n_val_triplets": len(enriched_val),
        "n_val_unique_clips": len({r["clip_id"] for r in enriched_val}),
        "decision_rule": decision,
        "pilot300_mask_flicker": flicker,
        "train_overflow_summary": train_overflow_summary,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    _write_json_atomic(eval_summary, eval_dir / "eval_summary.json")
    report_name = "LAPORAN_PILOT_V3_NOBG_SYM.md" if exclude_asymmetric_edits else "LAPORAN_PILOT_V3_NOBG.md"
    _write_markdown_report(out_dir / report_name, eval_summary, summary_rows, paired_rows)
    return eval_summary


def _write_markdown_report(
    report_path: Path,
    eval_summary: Mapping[str, Any],
    summary_rows: Sequence[Mapping[str, Any]],
    paired_rows: Sequence[Mapping[str, Any]],
) -> Path:
    dec = eval_summary["decision_rule"]
    flk = eval_summary["pilot300_mask_flicker"]
    lines = [
        "# Laporan Pilot Fine-Tuning 3-Arm v3 (No-BG Abu-Abu vs Full-BG vs Char-Weighted)",
        "",
        f"- **Putusan Terkunci:** `{dec['verdict']}`",
        f"- **Primer (`Δ Char-ROI LPIPS`, `ft_nobg - ft_fullbg`, semua seed menang):** `{dec['all_seeds_char_primary_win']}`",
        f"- **Guard Absolut (`Δ Whole LPIPS CI95_hi <= +0.005`):** `{dec['all_seeds_guard_abs_pass']}`",
        f"- **Guard Relatif (`<= 50% gain ft_fullbg`):** `{dec['all_seeds_guard_rel_pass']}`",
        f"- **Val v3:** `{eval_summary['n_val_triplets']}` triplet, `{eval_summary['n_val_unique_clips']}` klip unik (`t_pts` dari PTS kontainer, skala tetap `1.0`).",
        f"- **Diagnostik Masker `pilot300`:** `n_asymmetric_edits = {flk['n_asymmetric_edits']}/{flk['n_triplets']}`, "
        f"`adj_iou_median_mean = {_fmt(flk['adj_iou_median_mean'], 4)}`, `boundary_xor_mean = {_fmt(flk['boundary_xor_mean'], 4)}`.",
        "",
        "## Ringkasan Metrik Utama (`ALL`, rata-rata lintas seed)",
        "",
        "| Arm | Seed | Whole PSNR | Whole SSIM | Whole LPIPS | Whole DISTS | Char PSNR | Char SSIM | Char LPIPS (`n_valid`) | BG PSNR | BG LPIPS (`n_valid`) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        if r["split"] != "ALL":
            continue
        if r["seed"] not in ("shared", "mean_across_seeds"):
            continue
        lines.append(
            f"| `{r['arm']}` | `{r['seed']}` | {_fmt(r['whole_psnr_mean'], 2)} | {_fmt(r['whole_ssim_mean'], 4)} | "
            f"{_fmt(r['whole_lpips_mean'], 4)} | {_fmt(r['whole_dists_mean'], 4)} | "
            f"{_fmt(r['char_roi_psnr_mean'], 2)} | {_fmt(r['char_roi_ssim_mean'], 4)} | "
            f"{_fmt(r['char_roi_lpips_mean'], 4)} (`{r['n_char_valid']}`) | "
            f"{_fmt(r['bg_roi_psnr_mean'], 2)} | {_fmt(r['bg_roi_lpips_mean'], 4)} (`{r['n_bg_valid']}`) |"
        )
    lines.extend([
        "",
        "## Rincian Aturan Keputusan per Seed (`ft_nobg - ft_fullbg`, `ALL`)",
        "",
        "| Seed | Δ Char LPIPS | CI95_hi Char | Primer Menang | Δ Whole LPIPS | CI95_hi Whole | Pass Abs (`<=+0.005`) | Pass Rel (`<=50% gain`) |",
        "|---|---:|---:|---|---:|---:|---|---|",
    ])
    for d in dec["per_seed"]:
        lines.append(
            f"| `{d['seed']}` | {_fmt_signed(d['char_lpips_mean_diff'])} | {_fmt_signed(d['char_lpips_ci_hi'])} | "
            f"`{d['char_primary_win']}` | {_fmt_signed(d['whole_lpips_mean_diff'])} | {_fmt_signed(d['whole_lpips_ci_hi'])} | "
            f"`{d['pass_abs']}` | `{d['pass_rel']}` |"
        )
    ovf_rows = eval_summary.get("train_overflow_summary") or []
    lines.extend([
        "",
        "## Diagnostik Stabilitas Training (`skipped_overflow_steps`)",
        "",
    ])
    if ovf_rows:
        lines.extend([
            "| Arm | Seed | Optimizer Steps | EMA Updates | Skipped Overflow Steps | Sumber |",
            "|---|---|---:|---:|---:|---|",
        ])
        for o in ovf_rows:
            opt_s = o["optimizer_steps"] if o.get("optimizer_steps") is not None else "N/A"
            ema_s = o["ema_updates"] if o.get("ema_updates") is not None else "N/A"
            skp_s = o["skipped_overflow_steps"] if o.get("skipped_overflow_steps") is not None else "N/A"
            lines.append(
                f"| `{o['arm']}` | `{o['seed']}` | `{opt_s}` | `{ema_s}` | `{skp_s}` | `{o.get('source', 'unavailable')}` |"
            )
    else:
        lines.append("_Tidak ada metadata checkpoint training yang ditemukan._")
    return _write_text_atomic("\n".join(lines) + "\n", Path(report_path))


# ----------------------------------------------------------------------------- Stage 4: render (3 klip held-out Val v3)


def _compose_2x2_grid_labeled(frames_by_arm: Mapping[str, np.ndarray], arms: Sequence[str] = EVAL_ARMS) -> np.ndarray:
    """Susun 4 frame `[H,W,3]` menjadi grid 2x2 berlabel pada resolusi `1920x1080`."""
    tw, th = 960, 540
    tiles = []
    for arm in arms:
        src = frames_by_arm[arm]
        im = src.copy() if (src.shape[1] == tw and src.shape[0] == th) else cv2.resize(src, (tw, th), interpolation=cv2.INTER_AREA)
        label = ARM_DISPLAY_LABELS.get(arm, arm)
        cv2.rectangle(im, (10, 10), (min(tw - 10, 18 + 11 * len(label)), 44), (0, 0, 0), -1)
        cv2.putText(im, label, (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(im)
    top = np.concatenate([tiles[0], tiles[1]], axis=1)
    bot = np.concatenate([tiles[2], tiles[3]], axis=1)
    return np.concatenate([top, bot], axis=0)


def _compose_5panel_grid_labeled(
    orig_frame: np.ndarray,
    frames_by_arm: Mapping[str, np.ndarray],
    frame_idx: int,
    total_frames: int,
    clip_label: str,
    demo_seed: int,
    fps: int,
    multi: int = 2,
    slow_fps: int = 0,
    arms: Sequence[str] = EVAL_ARMS,
) -> np.ndarray:
    """
    Susun 5 video perbandingan (Original 24 fps hold + 4 arm Mx VFI) pada grid 3x2
    berukuran seragam `640x360` per panel (`1920x720` total) + kartu info di slot ke-6.
    """
    tw, th = 640, 360
    m = max(2, int(multi))
    panels: List[Tuple[str, np.ndarray]] = [("0. Original (24 fps hold)", orig_frame)]
    for arm in arms:
        panels.append((ARM_DISPLAY_LABELS.get(arm, arm), frames_by_arm[arm]))

    tiles: List[np.ndarray] = []
    for label, raw_im in panels:
        im = raw_im.copy() if (raw_im.shape[1] == tw and raw_im.shape[0] == th) else cv2.resize(raw_im, (tw, th), interpolation=cv2.INTER_AREA)
        box_w = min(tw - 12, 16 + 9 * len(label))
        cv2.rectangle(im, (6, 6), (box_w, 34), (0, 0, 0), -1)
        cv2.putText(im, label, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(im)

    # Slot ke-6: kartu info gelap dengan indikator langsung ORIGINAL vs INTERPOLATED (t=r/M)
    card = np.full((th, tw, 3), 20, dtype=np.uint8)
    rem = int(frame_idx) % m
    is_interp = rem != 0
    if is_interp:
        t_lbl = "0.5" if (m == 2 and rem == 1) else f"{rem}/{m}"
        badge_txt = f"INTERPOLATED (t={t_lbl})"
        badge_col = (240, 175, 40)  # RGB amber
    else:
        badge_txt = "ORIGINAL FRAME"
        badge_col = (70, 210, 140)  # RGB green

    nom_fps = 24.0 * m
    if int(slow_fps) > 0:
        speed_line = f"Seed : {int(demo_seed)}  |  {m}x VFI ({int(fps)}fps + slow {int(slow_fps)}fps)"
    else:
        spd = float(fps) / nom_fps
        spd_tag = f"{spd:.2f}x slow-mo" if spd < 0.95 else "1.00x realtime"
        speed_line = f"Seed : {int(demo_seed)}  |  {m}x VFI @ {int(fps)}fps ({spd_tag})"

    cv2.rectangle(card, (24, 24), (tw - 24, th - 24), (60, 60, 60), 1)
    cv2.putText(card, f"V3 PILOT COMPARISON (5-PANEL {m}x)", (40, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (235, 235, 235), 2, cv2.LINE_AA)
    cv2.putText(card, f"Clip : {clip_label[:42]}", (40, 114), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(card, speed_line[:52], (40, 146), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(card, f"Frame: {int(frame_idx) + 1:03d} / {int(total_frames):03d}", (40, 178), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.rectangle(card, (40, 204), (440, 246), badge_col, -1)
    cv2.putText(card, badge_txt, (52, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (15, 15, 15), 2, cv2.LINE_AA)
    cv2.putText(card, f"Panel 0 = 24 fps asli (hold {m}x, sinkron)", (40, 286), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (170, 170, 170), 1, cv2.LINE_AA)
    cv2.putText(card, f"Panel A-D = {m}x RIFE IFNet_HDv3 (s=1.0)", (40, 314), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (170, 170, 170), 1, cv2.LINE_AA)
    tiles.append(card)

    top = np.concatenate([tiles[0], tiles[1], tiles[2]], axis=1)
    bot = np.concatenate([tiles[3], tiles[4], tiles[5]], axis=1)
    return np.concatenate([top, bot], axis=0)


def _probe_video_frame_count(video_path: Path) -> int:
    """Baca jumlah frame video dengan ffprobe/OpenCV tanpa memuat semua frame."""
    try:
        from scripts.vfi_v2.blind_ab_packager import _probe_frame_count

        n = int(_probe_frame_count(Path(video_path)))
        if n > 0:
            return n
    except Exception:
        pass
    cap = cv2.VideoCapture(str(video_path))
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()
    if n <= 0:
        raise RuntimeError(f"Gagal mendeteksi jumlah frame video: {video_path}")
    return n


def run_render(
    data_root: Path,
    out_dir: Path,
    demo_seed: int = DEFAULT_DEMO_SEED,
    epochs: int = DEFAULT_EPOCHS,
    target_steps: Optional[int] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    exclude_asymmetric_edits: bool = False,
    max_frames: int = DEFAULT_DEMO_MAX_FRAMES,
    fps: int = DEFAULT_DEMO_FPS,
    crf: int = DEFAULT_DEMO_CRF,
    multi: int = 2,
    slow_fps: int = 0,
    include_original: bool = False,
    extra_videos: Optional[Sequence[Path]] = None,
    only_extra_videos: bool = False,
    resume: bool = True,
    device_arg: str = "auto",
    skip_sha_check: bool = False,
    pretrained_path: Optional[Path] = None,
    pilot_manifest_path: Optional[Path] = None,
    val_manifest_path: Optional[Path] = None,
    infer_factory: Optional[Callable[[str, Optional[Path], Any], Tuple[Callable, List[Any]]]] = None,
    encode_fn: Optional[Callable[[Sequence[np.ndarray], Path, int, int], Path]] = None,
    decode_fn: Optional[Callable[[Path, int], List[np.ndarray]]] = None,
) -> Dict[str, Any]:
    """
    Stage `render`:
      Render video perbandingan Mx VFI (2x2 atau 5-panel dengan Original 24 fps, mendukung
      multi=2/3/4x serta playback slow-motion) + panel bukti PNG pada 3 klip held-out Val v3
      (`CLIP_0513`, `CLIP_2037`, `CLIP_4489`) dan/atau video tambahan (`--extra-video`).
    """
    multi_v = int(multi)
    slow_fps_v = int(slow_fps)
    if multi_v < 2:
        raise ValueError(f"--multi harus >= 2, didapat {multi_v}")
    if int(fps) <= 0:
        raise ValueError(f"--fps harus > 0, didapat {fps}")
    if slow_fps_v < 0:
        raise ValueError(f"--slow-fps harus >= 0, didapat {slow_fps_v}")

    data_root = Path(data_root)
    out_dir = assert_not_frozen_output(data_root, Path(out_dir))
    ckpt_root = out_dir / ("checkpoints_sym" if exclude_asymmetric_edits else "checkpoints")
    render_dir = out_dir / ("render_sym" if exclude_asymmetric_edits else "render")
    render_dir.mkdir(parents=True, exist_ok=True)

    pre_p = Path(pretrained_path) if pretrained_path else (data_root / DEFAULT_PRETRAINED_REL)
    pilot_p = Path(pilot_manifest_path) if pilot_manifest_path else (data_root / DEFAULT_PILOT300_MANIFEST_REL)
    val_p = Path(val_manifest_path) if val_manifest_path else (data_root / DEFAULT_VAL_V3_MANIFEST_REL)
    verify_sha256(pre_p, LOCKED_FLOWNET_SHA256, "pretrained/flownet.pkl", skip=skip_sha_check)
    verify_sha256(pilot_p, LOCKED_PILOT300_SHA256, "pilot300_manifest_final.csv", skip=skip_sha_check)
    verify_sha256(val_p, LOCKED_VAL_V3_SHA256, "val_v3_clean_manifest.csv", skip=skip_sha_check)

    val_rows = _read_csv(val_p)
    pilot_rows = _read_csv(pilot_p)
    fallback_steps = int(target_steps) if target_steps is not None else (int(epochs) * math.ceil(len(pilot_rows) / int(batch_size)))

    clip_to_vpath: Dict[str, str] = {}
    for r in val_rows:
        cid = str(r["clip_id"]).strip()
        if cid not in clip_to_vpath:
            clip_to_vpath[cid] = str(r.get("video_path") or "").strip()

    jobs: List[Dict[str, Any]] = []
    if not only_extra_videos:
        for clip_spec in LOCKED_DEMO_CLIPS:
            cid = clip_spec["clip_id"]
            series = clip_spec["Series_Group_ID"]
            vrel = clip_to_vpath.get(cid, f"02_CLIPS_APPROVED/clips/{series}/{cid}.mp4")
            vpath = resolve_safe_relpath(data_root, vrel)
            jobs.append({"Series_Group_ID": series, "clip_id": cid, "vpath": vpath, "stem": f"{series}_{cid}"})

    for ev in extra_videos or []:
        ev_p = Path(ev)
        if not ev_p.is_absolute():
            ev_p = (data_root / ev_p).resolve()
        else:
            ev_p = ev_p.resolve()
        if ev_p.suffix.lower() != ".mp4":
            raise ValueError(f"--extra-video harus berupa berkas .mp4: {ev_p}")
        if not ev_p.is_file():
            raise FileNotFoundError(f"Video tambahan tidak ditemukan: {ev_p}")
        jobs.append({"Series_Group_ID": "EXTRA", "clip_id": ev_p.stem, "vpath": ev_p, "stem": f"EXTRA_{ev_p.stem}"})

    if not jobs:
        raise ValueError("Tidak ada video yang dipilih untuk render (periksa --only-extra-videos / --extra-video).")

    device = _resolve_device(device_arg)
    m08d = importlib.import_module("scripts.08d_build_dospem_bg_vs_full_demo")
    m08e = importlib.import_module("scripts.08e_run_dospem_nobg_ft_pilot")

    def _default_encode(frames_u8: Sequence[np.ndarray], mp4_out: Path, fps_v: int, crf_v: int) -> Path:
        m08d.default_encode_mp4(frames_u8, mp4_out, fps=fps_v, crf=crf_v)
        return mp4_out

    def _default_decode(vpath: Path, n_src_req: int) -> List[np.ndarray]:
        frames_dict = m08e._decode_selected_frames_bt709(vpath, list(range(n_src_req)), color_range_tag="tv")
        return [frames_dict[i] for i in range(n_src_req)]

    encoder = encode_fn if encode_fn is not None else _default_encode
    decoder = decode_fn if decode_fn is not None else _default_decode
    layout_tag = "5panel" if include_original else "2x2"
    multi_prefix = "" if multi_v == 2 else f"{multi_v}x_"
    tile_wh = (640, 360) if include_original else (960, 540)
    rendered: List[Dict[str, Any]] = []

    def _downscale_tile(fr: np.ndarray) -> np.ndarray:
        if fr.shape[1] == tile_wh[0] and fr.shape[0] == tile_wh[1]:
            return fr
        return cv2.resize(fr, tile_wh, interpolation=cv2.INTER_AREA)

    for job in jobs:
        cid = job["clip_id"]
        series = job["Series_Group_ID"]
        vpath = Path(job["vpath"])
        stem = job["stem"]
        if not vpath.is_file():
            raise FileNotFoundError(f"Video demo tidak ditemukan: {vpath}")

        mp4_path = render_dir / f"{stem}_seed{int(demo_seed)}_{multi_prefix}{layout_tag}_{int(fps)}fps.mp4"
        slow_mp4_path = (
            render_dir / f"{stem}_seed{int(demo_seed)}_{multi_prefix}{layout_tag}_slow{slow_fps_v}fps.mp4"
            if slow_fps_v > 0
            else None
        )
        slow_ready = (slow_mp4_path is None) or (slow_mp4_path.is_file() and slow_mp4_path.stat().st_size > 0)
        if resume and mp4_path.is_file() and mp4_path.stat().st_size > 0 and slow_ready:
            existing_pngs = sorted(render_dir.glob(f"{stem}_seed{int(demo_seed)}_{multi_prefix}frame*_{layout_tag}.png"))
            if existing_pngs:
                print(f"[render:{stem}] skip (--resume, sudah ada {mp4_path.name})", flush=True)
                rec_skip: Dict[str, Any] = {
                    "Series_Group_ID": series,
                    "clip_id": cid,
                    "layout": layout_tag,
                    "multi": multi_v,
                    "mp4": str(mp4_path),
                    "panel_png": str(existing_pngs[0]),
                }
                if slow_mp4_path is not None:
                    rec_skip["slow_mp4"] = str(slow_mp4_path)
                rendered.append(rec_skip)
                continue

        if decode_fn is not None:
            n_src = max(2, math.ceil(int(max_frames) / float(multi_v)) + 1) if int(max_frames) > 0 else 4
        else:
            total_clip_frames = _probe_video_frame_count(vpath)
            if int(max_frames) <= 0:
                n_src = total_clip_frames
            else:
                n_src = min(total_clip_frames, max(2, math.ceil(int(max_frames) / float(multi_v)) + 1))

        src_frames = decoder(vpath, n_src)
        if len(src_frames) < 2:
            raise RuntimeError(f"Video terlalu pendek (<2 frame): {vpath}")

        full_out_len = multi_v * (len(src_frames) - 1) + 1
        target_out_len = full_out_len if int(max_frames) <= 0 else min(int(max_frames), full_out_len)

        # Sequence Original 24 fps frame-hold (hold Mx per frame) sudah di-resize ke ukuran tile agar hemat RAM
        orig_hold_seq: List[np.ndarray] = []
        for k in range(len(src_frames) - 1):
            t_orig = _downscale_tile(src_frames[k])
            for _ in range(multi_v):
                orig_hold_seq.append(t_orig)
        orig_hold_seq.append(_downscale_tile(src_frames[-1]))
        orig_hold_seq = orig_hold_seq[:target_out_len]

        # Inferensi 4 arm berurutan agar hemat VRAM, downscale langsung ke tile_wh agar hemat RAM (9x lebih kecil)
        interp_by_arm: Dict[str, List[np.ndarray]] = {}
        for arm in EVAL_ARMS:
            ckpt = None if arm == "pretrained" else _resolve_checkpoint_path(ckpt_root, arm, int(demo_seed), fallback_steps)
            if infer_factory is not None:
                infer_fn, objs = infer_factory(arm, ckpt, device)
            else:
                infer_fn, objs = _default_build_infer_fn(arm, ckpt, pre_p, device)
            try:
                seq: List[np.ndarray] = []
                for k in range(len(src_frames) - 1):
                    seq.append(_downscale_tile(src_frames[k]))
                    for j in range(1, multi_v):
                        t_step = float(j) / float(multi_v)
                        pred_fr = infer_fn(src_frames[k], src_frames[k + 1], t_step)
                        seq.append(_downscale_tile(pred_fr))
                seq.append(_downscale_tile(src_frames[-1]))
                interp_by_arm[arm] = seq[:target_out_len]
            finally:
                for o in objs:
                    del o
                _release_memory()

        n_out = min(len(orig_hold_seq), *(len(v) for v in interp_by_arm.values()))
        if include_original:
            grid_frames = [
                _compose_5panel_grid_labeled(
                    orig_frame=orig_hold_seq[i],
                    frames_by_arm={arm: interp_by_arm[arm][i] for arm in EVAL_ARMS},
                    frame_idx=i,
                    total_frames=n_out,
                    clip_label=f"{series}/{cid}",
                    demo_seed=int(demo_seed),
                    fps=int(fps),
                    multi=multi_v,
                    slow_fps=slow_fps_v,
                )
                for i in range(n_out)
            ]
        else:
            grid_frames = [
                _compose_2x2_grid_labeled({arm: interp_by_arm[arm][i] for arm in EVAL_ARMS})
                for i in range(n_out)
            ]

        encoder(grid_frames, mp4_path, int(fps), int(crf))
        if slow_mp4_path is not None:
            encoder(grid_frames, slow_mp4_path, slow_fps_v, int(crf))

        # Simpan 1 panel bukti PNG pada frame interpolasi tengah (mid_idx % multi_v != 0)
        mid_idx = max(1, n_out // 2)
        if mid_idx % multi_v == 0:
            mid_idx = min(n_out - 1, mid_idx + 1) if (mid_idx + 1 < n_out) else max(1, mid_idx - 1)
        png_path = render_dir / f"{stem}_seed{int(demo_seed)}_{multi_prefix}frame{mid_idx:03d}_{layout_tag}.png"
        Image.fromarray(grid_frames[mid_idx]).save(png_path, format="PNG", compress_level=1)
        extra_msg = f" + {slow_mp4_path.name}" if slow_mp4_path is not None else ""
        print(f"[render:{stem}] selesai ({n_out} frame, {multi_v}x {layout_tag}) -> {mp4_path.name}{extra_msg}", flush=True)
        rec_out: Dict[str, Any] = {
            "Series_Group_ID": series,
            "clip_id": cid,
            "layout": layout_tag,
            "multi": multi_v,
            "n_src_frames": len(src_frames),
            "n_out_frames": n_out,
            "mp4": str(mp4_path),
            "panel_png": str(png_path),
        }
        if slow_mp4_path is not None:
            rec_out["slow_mp4"] = str(slow_mp4_path)
        rendered.append(rec_out)
        del interp_by_arm, grid_frames, src_frames, orig_hold_seq
        _release_memory()

    manifest_name = f"render_manifest_{multi_prefix}{layout_tag}.json" if (include_original or multi_v > 2) else "render_manifest.json"
    manifest = {
        "demo_seed": int(demo_seed),
        "fps": int(fps),
        "slow_fps": slow_fps_v,
        "multi": multi_v,
        "layout": layout_tag,
        "clips": rendered,
    }
    _write_json_atomic(manifest, render_dir / manifest_name)
    return manifest


# ----------------------------------------------------------------------------- CLI


def _parse_csv_list(raw: str) -> List[str]:
    return [x.strip() for x in str(raw).split(",") if x.strip()]


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 08f — Pilot Fine-Tuning 3-Arm v3 (IFNet_HDv3 murni, 576x576).")
    sub = p.add_subparsers(dest="command", required=True)

    def _add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--data-root", type=Path, default=ROOT)
        sp.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
        sp.add_argument("--device", type=str, default="auto")
        sp.add_argument("--resume", action="store_true", default=True)
        sp.add_argument("--no-resume", dest="resume", action="store_false")

    sp_prep = sub.add_parser("prep_val_alpha", help="Verifikasi SHA/bijeksi + cache alpha_B Val v3 + audit CFR.")
    _add_common(sp_prep)

    sp_train = sub.add_parser("train", help="Latih 3 arm IFNet_HDv3 murni pada 300 triplet terkunci.")
    _add_common(sp_train)
    sp_train.add_argument("--arms", type=str, default=",".join(TRAIN_ARMS))
    sp_train.add_argument("--seeds", type=str, default=",".join(str(s) for s in DEFAULT_SEEDS))
    sp_train.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    sp_train.add_argument("--target-steps", type=int, default=None)
    sp_train.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    sp_train.add_argument("--micro-batch-size", type=int, default=DEFAULT_MICRO_BATCH_SIZE)
    sp_train.add_argument("--lr-flow", type=float, default=DEFAULT_LR_FLOW)
    sp_train.add_argument("--workers", type=int, default=0)
    sp_train.add_argument("--exclude-asymmetric-edits", action="store_true", default=False)

    sp_eval = sub.add_parser("eval", help="Evaluasi penuh Val v3 + clip-clustered bootstrap + laporan.")
    _add_common(sp_eval)
    sp_eval.add_argument("--arms", type=str, default=",".join(EVAL_ARMS))
    sp_eval.add_argument("--seeds", type=str, default=",".join(str(s) for s in DEFAULT_SEEDS))
    sp_eval.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    sp_eval.add_argument("--target-steps", type=int, default=None)
    sp_eval.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    sp_eval.add_argument("--bootstrap-b", type=int, default=DEFAULT_BOOTSTRAP_B)
    sp_eval.add_argument("--exclude-asymmetric-edits", action="store_true", default=False)

    sp_ren = sub.add_parser("render", help="Render video demo 48 fps (2x2 atau 5-panel dgn Original) held-out Val v3 + video ekstra.")
    _add_common(sp_ren)
    sp_ren.add_argument("--demo-seed", type=int, default=DEFAULT_DEMO_SEED)
    sp_ren.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    sp_ren.add_argument("--target-steps", type=int, default=None)
    sp_ren.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    sp_ren.add_argument("--exclude-asymmetric-edits", action="store_true", default=False)
    sp_ren.add_argument("--max-frames", type=int, default=DEFAULT_DEMO_MAX_FRAMES, help="Maks frame output (0 = seluruh klip).")
    sp_ren.add_argument("--fps", type=int, default=DEFAULT_DEMO_FPS, help="FPS playback utama (mis. 72 untuk 3x realtime, atau 24 untuk 3x slow-mo).")
    sp_ren.add_argument("--multi", type=int, default=2, help="Faktor interpolasi frame (2 = 2x t=0.5, 3 = 3x t=1/3 & 2/3, dst.).")
    sp_ren.add_argument("--slow-fps", type=int, default=0, help="Opsional: encode tambahan versi slow-mo di FPS ini (mis. 24) dari hasil inferensi yang sama.")
    sp_ren.add_argument("--crf", type=int, default=DEFAULT_DEMO_CRF)
    sp_ren.add_argument("--include-original", action="store_true", default=False, help="Sertakan panel video asli (24 fps hold) -> grid 5-panel 3x2 (1920x720).")
    sp_ren.add_argument("--extra-video", action="append", default=None, help="Path .mp4 tambahan untuk ikut dirender (bisa diulang).")
    sp_ren.add_argument("--only-extra-videos", action="store_true", default=False, help="Render hanya --extra-video (lewati 3 klip default Val v3).")

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.command == "prep_val_alpha":
        run_prep_val_alpha(
            data_root=args.data_root,
            out_dir=args.out_dir,
            device_arg=args.device,
            resume=args.resume,
        )
    elif args.command == "train":
        run_train(
            data_root=args.data_root,
            out_dir=args.out_dir,
            arms=_parse_csv_list(args.arms),
            seeds=[int(s) for s in _parse_csv_list(args.seeds)],
            epochs=args.epochs,
            target_steps=args.target_steps,
            batch_size=args.batch_size,
            micro_batch_size=args.micro_batch_size,
            lr_flow=args.lr_flow,
            workers=args.workers,
            exclude_asymmetric_edits=args.exclude_asymmetric_edits,
            device_arg=args.device,
            resume=args.resume,
        )
    elif args.command == "eval":
        run_eval(
            data_root=args.data_root,
            out_dir=args.out_dir,
            arms=_parse_csv_list(args.arms),
            seeds=[int(s) for s in _parse_csv_list(args.seeds)],
            epochs=args.epochs,
            target_steps=args.target_steps,
            batch_size=args.batch_size,
            n_bootstrap=args.bootstrap_b,
            exclude_asymmetric_edits=args.exclude_asymmetric_edits,
            device_arg=args.device,
            resume=args.resume,
        )
    elif args.command == "render":
        run_render(
            data_root=args.data_root,
            out_dir=args.out_dir,
            demo_seed=args.demo_seed,
            epochs=args.epochs,
            target_steps=args.target_steps,
            batch_size=args.batch_size,
            exclude_asymmetric_edits=args.exclude_asymmetric_edits,
            max_frames=args.max_frames,
            fps=args.fps,
            crf=args.crf,
            multi=args.multi,
            slow_fps=args.slow_fps,
            include_original=args.include_original,
            extra_videos=args.extra_video,
            only_extra_videos=args.only_extra_videos,
            resume=args.resume,
            device_arg=args.device,
        )
    else:
        raise ValueError(f"Subcommand tidak dikenal: {args.command}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
