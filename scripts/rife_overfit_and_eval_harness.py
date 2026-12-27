#!/usr/bin/env python3
"""
Paket #265 (1C) — Harness Overfit 16-32 Triplet & Evaluator Resmi vs Diagnostik.

Menyediakan dua subperintah terpisah tegas:
  1. `overfit`:
     - Seleksi deterministik 16-32 triplet 100% dari `Train v3` (menolak keras
       seri `Val`/`Test` atau kebocoran split), seimbang lintas seri & strata gerak.
     - Loop overfit pada *model factory* pluggable, ekspor kurva
       loss/LPIPS/PSNR/Edge-Err, panel zoom sebelum/sesudah, dan status gerbang.
  2. `eval`:
     - Evaluasi **RESMI** (`t` terkunci dari PTS / frame index, 0 akses GT untuk
       memilih pemenang): skor keseluruhan & per strata gerak, builder subset
       `near_midpoint` Val beku (hanya dari `(A, B, C)` + SHA-256), error
       tepi/*line-art* & halo, GT asli `3x/4x` multi-`t`, `p95` latency & peak
       VRAM `1080p`, serta packager Blind A/B kandidat vs **pretrained** DAN
       **FT terbaik (`B0`)** dengan kunci acak tersegel **di luar folder penilai**.
     - Evaluasi **DIAGNOSTIK** berlabel `ORACLE_DIAGNOSTIC_ONLY` (terlarang
       untuk ranking resmi): `best_of_t`, peta jarak B, dan `post_align_lpips`
       dengan **2 kontrol wajib** (`clean_shifted_frame` harus lolos &
       `broken_lineart` harus tetap terdeteksi rusak; bila salah satu gagal ->
       `INVALID_CONTROLS_FAILED`).

Dirancang *lazy-import* agar ringan di CPU offline dan aman diuji tanpa GPU.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Konstanta Terkunci & Guardrail Anti-Kebocoran
# ---------------------------------------------------------------------------

DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_V3_MANIFEST_REL = Path("05_PATCHES_576_V3_CLEAN/train_v3_clean_manifest.csv")
DEFAULT_VAL_V3_MANIFEST_REL = Path("05_PATCHES_V3_EVAL/val_1080p_v3/val_v3_clean_manifest.csv")

TRAIN_SERIES_GROUPS: Tuple[str, ...] = (
    "AKUDAMA_DRIVE",
    "DEMON_SLAYER",
    "FATE_GROUP",
    "GOD_OF_HIGH_SCHOOL",
    "JUJUTSU_KAISEN",
    "KATSUGEKI_TOUKEN_RANBU",
    "NARUTO_GROUP",
    "SOLO_LEVELING",
    "VIVY",
    "WIND_BREAKER",
)
VAL_SERIES_GROUPS: Tuple[str, ...] = (
    "CHAINSAW_MAN",
    "FIRE_FORCE",
    "TOKYO_GHOUL",
)
TEST_SERIES_GROUPS: Tuple[str, ...] = (
    "BLACK_CLOVER",
    "CLASSROOM_OF_THE_ELITE",
    "MUSHOKU_TENSEI",
    "UNDEAD_UNLUCK",
)

FORBIDDEN_TRAIN_GROUPS = frozenset(VAL_SERIES_GROUPS) | frozenset(TEST_SERIES_GROUPS)
FORBIDDEN_VAL_GROUPS = frozenset(TEST_SERIES_GROUPS)
FORBIDDEN_VAL_SERIES_TOKENS = frozenset(TRAIN_SERIES_GROUPS) | frozenset(TEST_SERIES_GROUPS)

FROZEN_REPO_SUBDIRS: Tuple[str, ...] = (
    "02_CLIPS_APPROVED",
    "04_TRIPLETS",
    "05_PATCHES_384",
    "05_PATCHES_576_V2",
    "05_PATCHES_576_V3_CLEAN",
    "05_PATCHES_V3_EVAL",
    "05_PATCHES_V3_NOBG",
    "06_CHECKPOINTS",
    "08_VISUAL_COMPARISON/ALL_METHODS_VIDEO_SHOWCASE",
    "08_VISUAL_COMPARISON/V3_PILOT_NOBG_FT",
    "model",
)

ORACLE_DIAGNOSTIC_LABEL = "ORACLE_DIAGNOSTIC_ONLY"
INVALID_CONTROLS_STATUS = "INVALID_CONTROLS_FAILED"
OFFICIAL_EVAL_MODE = "OFFICIAL_EVAL"
DRY_RUN_MOCK_MODE = "DRY_RUN_MOCK_NOT_OFFICIAL"

# Konstanta inferensi IFNet_HDv3 (selaras 08f/08g: skala tetap 1.0, pad 128)
SCALE_10_LIST: Tuple[int, ...] = (16, 8, 4, 2, 1)
PAD_FACTOR_10 = 128

# Default Blind A/B sesuai rencana beku (minimal 40 scene acak terstratifikasi)
DEFAULT_BLIND_AB_COUNT = 40
DEFAULT_AB_MAX_FRAMES = 120
DEFAULT_ON_TWOS_DUP_MAE_THRESH = 0.8
OFFICIAL_ALLOWED_T_SOURCES: frozenset[str] = frozenset({"ffprobe_pts", "cfr_verified_index_ratio"})
MULTI_T_REQUIRED_BUCKETS: Tuple[str, ...] = ("3x", "4x_non_midpoint", "4x_midpoint")

FORBIDDEN_OFFICIAL_RANK_TOKENS: Tuple[str, ...] = (
    "oracle",
    "best_of_t",
    "post_align",
    "distance_map",
    "oracle_diagnostic_only",
)

# Ambang default gerbang overfit
DEFAULT_OVERFIT_MIN_TRIPLETS = 16
DEFAULT_OVERFIT_MAX_TRIPLETS = 32
DEFAULT_OVERFIT_MIN_LOSS_DROP = 0.40
DEFAULT_OVERFIT_MIN_PSNR_GAIN = 3.0
DEFAULT_OVERFIT_MIN_LPIPS_DROP = 0.05
DEFAULT_OVERFIT_MIN_EDGE_DROP = 0.005

# Ambang default subset near_midpoint Val (hanya dari A, B, C)
DEFAULT_MIDPOINT_PROG_TOL = 0.15
DEFAULT_MIDPOINT_MAX_ASYM = 1.80
DEFAULT_MIDPOINT_MIN_MAE = 1.50

# Ambang default 2 kontrol wajib post-alignment
DEFAULT_POST_ALIGN_MAX_SHIFT_PX = 24
DEFAULT_CONTROL1_MAX_LPIPS = 0.025
DEFAULT_CONTROL1_MIN_REL_DROP = 0.65
DEFAULT_CONTROL2_MIN_LPIPS = 0.060


# ---------------------------------------------------------------------------
# Utilitas Path, Hash, IO Gambar, dan Guardrail
# ---------------------------------------------------------------------------


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_safe_relpath(base_dir: Path, rel_path: str) -> Path:
    """Validasi path relatif secara leksikal (tolak `..`, absolut, drive) tanpa memutus NTFS Junction."""
    raw = str(rel_path).strip()
    if not raw:
        raise ValueError("rel_path kosong")
    norm = raw.replace("\\", "/")
    p = Path(norm)
    if p.is_absolute() or (len(norm) >= 2 and norm[1] == ":"):
        raise ValueError(f"Path absolut/drive ditolak: {rel_path!r}")
    if ".." in p.parts:
        raise ValueError(f"Path traversal '..' ditolak: {rel_path!r}")
    return Path(base_dir) / p


def assert_not_frozen_output(data_root: Path, out_dir: Path) -> Path:
    """Tolak penulisan ke direktori beku repositori."""
    root_res = Path(data_root).resolve()
    out_res = Path(out_dir).resolve()
    for rel in FROZEN_REPO_SUBDIRS:
        frozen = (root_res / rel).resolve()
        if out_res == frozen or _is_subpath(out_res, frozen):
            raise ValueError(f"out_dir dilarang menyentuh direktori beku: {out_res} (dalam {frozen})")
    return out_res


def resolve_contained_path(
    base_dir: Path,
    raw_path: Any,
    *,
    extra_allowed_roots: Sequence[Path] = (),
) -> Path:
    """Validasi bahwa path berada di dalam `base_dir` (atau `extra_allowed_roots`) secara ketat."""
    raw = str(raw_path).strip()
    if not raw:
        raise ValueError("Path kosong ditolak")
    p = Path(raw)
    if not p.is_absolute():
        if ".." in Path(raw.replace("\\", "/")).parts:
            raise ValueError(f"Path traversal '..' ditolak: {raw!r}")
        cand = (Path(base_dir) / p).resolve()
    else:
        cand = p.resolve()
    roots = [Path(base_dir).resolve(), *[Path(r).resolve() for r in extra_allowed_roots]]
    for r in roots:
        if cand == r or _is_subpath(cand, r):
            return cand
    raise ValueError(f"Path di luar root yang diizinkan ditolak: {cand} (di luar {roots[0]})")


def validate_val_asset_identity(
    base_dir: Path,
    raw_path: Any,
    *,
    series_group_id: str,
    clip_id: str,
    triplet_id: str = "",
    role: str = "",
    strict: bool = False,
    allowed_val_groups: Sequence[str] = VAL_SERIES_GROUPS,
    is_video: bool = False,
    extra_allowed_roots: Sequence[Path] = (),
) -> Path:
    """
    Validasi identitas aset Val (`video_path` maupun frame GT `rel_A/B/C`) terhadap
    `Series_Group_ID`, `clip_id`, dan `{triplet_id}_{role}` resmi Val (`#507`, `#514`):
      - Wajib berada di dalam `base_dir` (atau `extra_allowed_roots`).
      - Menolak path yang memuat nama seri `TRAIN_SERIES_GROUPS`/`TEST_SERIES_GROUPS`
        atau seri Val lain yang berbeda dari `series_group_id`.
      - Untuk `video_path`:
        * Pada `strict=True` (`OFFICIAL_EVAL`), wajib tepat pada path kanonis
          `(base_dir / "02_CLIPS_APPROVED/clips" / series_group_id / f"{clip_id}.mp4").resolve()`.
        * Pada non-strict, wajib `vp.stem == clip_id` dan jika di bawah `clips/`,
          wajib `vp.parent.name == series_group_id`.
      - Untuk frame GT (`rel_A/B/C`):
        * Bila `strict=True` atau `(triplet_id, role)` diberikan, wajib `role in {"A", "B", "C"}`
          dan `stem == f"{triplet_id}_{role}"` (menolak frame triplet lain dalam klip sama
          maupun peran `A/B/C` yang tertukar).
        * Jika path/nama berkas memuat token `CLIP_<angka>`, wajib cocok persis dengan `clip_id`.
    """
    res = resolve_contained_path(base_dir, raw_path, extra_allowed_roots=extra_allowed_roots)
    ser = str(series_group_id).strip()
    cid = str(clip_id).strip()
    tid = str(triplet_id).strip()
    rol = str(role).strip().upper()
    allowed_set = frozenset(allowed_val_groups)
    if allowed_set and ser not in allowed_set:
        raise ValueError(f"Series_Group_ID={ser!r} bukan seri Val resmi ({sorted(allowed_set)})")

    parts_upper = [p.upper() for p in res.parts]
    for p_up in parts_upper:
        if p_up in FORBIDDEN_VAL_SERIES_TOKENS:
            raise ValueError(
                f"Path aset Val mengarah ke seri terlarang ({p_up}): {res} (diharapkan seri Val {ser!r})"
            )
        if p_up in allowed_set and p_up != ser.upper():
            raise ValueError(
                f"Path aset Val mengarah ke seri Val berbeda ({p_up} != {ser}): {res}"
            )

    if is_video:
        if strict:
            if not cid:
                raise ValueError(f"clip_id wajib ada untuk validasi video kanonis Val: {res}")
            canonical_vp = (Path(base_dir) / "02_CLIPS_APPROVED" / "clips" / ser / f"{cid}.mp4").resolve()
            if res != canonical_vp:
                raise ValueError(
                    f"video_path bukan lokasi Val kanonis pada mode resmi: diterima {res}, "
                    f"diharapkan {canonical_vp}"
                )
        else:
            if cid and res.stem != cid:
                raise ValueError(
                    f"video_path menunjuk ke klip berbeda (stem={res.stem!r} != clip_id={cid!r}): {res}"
                )
            parts_lower = [p.lower() for p in res.parts]
            if "clips" in parts_lower and res.parent.name != ser:
                raise ValueError(
                    f"video_path di bawah clips/ menunjuk ke folder seri berbeda "
                    f"({res.parent.name!r} != {ser!r}): {res}"
                )
    else:
        if strict or (tid and rol):
            if rol not in {"A", "B", "C"}:
                raise ValueError(f"Peran frame GT tidak valid: {rol!r} (harus A/B/C)")
            if not tid:
                raise ValueError(f"triplet_id wajib ada untuk validasi stem GT pada mode resmi: {raw_path}")
            expected_stem = f"{tid}_{rol}"
            if res.stem != expected_stem:
                raise ValueError(
                    f"Stem frame GT tidak cocok dengan identitas/peran ({res.stem!r} != {expected_stem!r}): {raw_path}"
                )
        if cid:
            found_clips = {m.upper() for m in re.findall(r"(?i)CLIP_\d+", str(raw_path))}
            if found_clips and cid.upper() not in found_clips:
                raise ValueError(
                    f"Path frame GT menunjuk ke clip_id berbeda ({sorted(found_clips)} != {cid!r}): {raw_path}"
                )
            if len(found_clips) > 1:
                raise ValueError(
                    f"Path frame GT memuat lebih dari satu clip_id ({sorted(found_clips)}): {raw_path}"
                )
    return res


def _is_subpath(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def assert_train_only_rows(
    rows: Sequence[Mapping[str, Any]],
    allowed_train_groups: Sequence[str] = TRAIN_SERIES_GROUPS,
) -> None:
    """Tolak keras bila ada baris Val/Test atau seri luar Train v3."""
    if not rows:
        raise ValueError("Daftar baris Train kosong")
    allowed = frozenset(allowed_train_groups)
    bad: List[str] = []
    for idx, row in enumerate(rows):
        grp = str(row.get("Series_Group_ID", "")).strip()
        split = str(row.get("split", "")).strip().lower()
        tid = str(row.get("triplet_id", f"row_{idx}"))
        if split in {"val", "validation", "test"}:
            bad.append(f"{tid}(split={split})")
        elif grp in FORBIDDEN_TRAIN_GROUPS or (allowed and grp not in allowed):
            bad.append(f"{tid}(Series_Group_ID={grp})")
    if bad:
        sample = ", ".join(bad[:5])
        raise ValueError(
            f"Kebocoran non-Train terdeteksi pada {len(bad)} baris (dilarang Val/Test): {sample}"
        )


def assert_val_only_rows(
    rows: Sequence[Mapping[str, Any]],
    allowed_val_groups: Sequence[str] = VAL_SERIES_GROUPS,
) -> None:
    """Tolak keras bila ada baris non-Val (`split` di luar `{"", "val", "validation"}` atau seri luar Val)."""
    if not rows:
        raise ValueError("Daftar baris Val kosong")
    allowed = frozenset(allowed_val_groups)
    allowed_splits = frozenset({"", "val", "validation"})
    bad: List[str] = []
    for idx, row in enumerate(rows):
        grp = str(row.get("Series_Group_ID", "")).strip()
        split = str(row.get("split", "")).strip().lower()
        tid = str(row.get("triplet_id", f"row_{idx}"))
        if split not in allowed_splits or grp in FORBIDDEN_VAL_GROUPS or (allowed and grp not in allowed):
            bad.append(f"{tid}(Series_Group_ID={grp},split={split})")
    if bad:
        sample = ", ".join(bad[:5])
        raise ValueError(
            f"Kebocoran non-Val/Test terdeteksi pada {len(bad)} baris: {sample}"
        )


def load_manifest_csv(path: Path) -> List[Dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return [dict(r) for r in csv.DictReader(f)]


def load_rgb_u8(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def load_gray_f32(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.float32) / 255.0


def save_rgb_u8(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB").save(path)


def u8_to_f01(arr: np.ndarray) -> np.ndarray:
    return np.asarray(arr, dtype=np.float32) / 255.0


def f01_to_u8(arr: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(np.asarray(arr, dtype=np.float32) * 255.0), 0.0, 255.0).astype(np.uint8)


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Metrik Citra (CPU-safe, 8-bit terkuantisasi, Sobel Line-Art & Halo)
# ---------------------------------------------------------------------------


def quantize_u8_f01(arr_f01: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(arr_f01, 0.0, 1.0) * 255.0).astype(np.float32) / 255.0


def compute_psnr_u8(pred_u8: np.ndarray, gt_u8: np.ndarray) -> float:
    diff = pred_u8.astype(np.float64) - gt_u8.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * math.log10((255.0 * 255.0) / mse))


def _sobel_xy_single(gray_f01: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Konvolusi Sobel 3x3 murni NumPy (identik dengan kernel standar)."""
    g = np.pad(gray_f01.astype(np.float32), ((1, 1), (1, 1)), mode="edge")
    gx = (
        -g[:-2, :-2]
        + g[:-2, 2:]
        - 2.0 * g[1:-1, :-2]
        + 2.0 * g[1:-1, 2:]
        - g[2:, :-2]
        + g[2:, 2:]
    )
    gy = (
        -g[:-2, :-2]
        - 2.0 * g[:-2, 1:-1]
        - g[:-2, 2:]
        + g[2:, :-2]
        + 2.0 * g[2:, 1:-1]
        + g[2:, 2:]
    )
    return gx, gy


def compute_sobel_edge_error(pred_u8: np.ndarray, gt_u8: np.ndarray) -> float:
    """L1 gradien Sobel x+y rata-rata per kanal (selaras metrics_and_stats_1080p)."""
    p = u8_to_f01(pred_u8)
    g = u8_to_f01(gt_u8)
    errs = []
    for c in range(3):
        px, py = _sobel_xy_single(p[:, :, c])
        gx, gy = _sobel_xy_single(g[:, :, c])
        errs.append(float(np.mean(np.abs(px - gx)) + np.mean(np.abs(py - gy))))
    return float(sum(errs) / 3.0)


def _binary_dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """Dilasi morfologi biner berbasis kotak `2*radius+1` (murni NumPy/integral image)."""
    if radius <= 0:
        return mask.astype(bool)
    h, w = mask.shape
    r = int(radius)
    padded = np.pad(mask.astype(np.int32), ((r, r), (r, r)), mode="constant", constant_values=0)
    csum = np.pad(padded, ((1, 0), (1, 0)), mode="constant", constant_values=0).cumsum(axis=0).cumsum(axis=1)
    k = 2 * r + 1
    win = csum[k : k + h, k : k + w] - csum[:h, k : k + w] - csum[k : k + h, :w] + csum[:h, :w]
    return win > 0


def compute_halo_ring_error(
    pred_u8: np.ndarray,
    gt_u8: np.ndarray,
    alpha_f01: Optional[np.ndarray] = None,
    inner_px: int = 2,
    outer_px: int = 16,
) -> Dict[str, float]:
    """
    Ukur error halo pada cincin tepi luar karakter (`inner_px..outer_px`).
    Bila `alpha_f01` tidak tersedia, bentuk mask kontur dari gradien Sobel GT.
    """
    if alpha_f01 is not None:
        core = np.asarray(alpha_f01, dtype=np.float32) > 0.5
    else:
        gray = np.mean(u8_to_f01(gt_u8), axis=2)
        gx, gy = _sobel_xy_single(gray)
        mag = np.hypot(gx, gy)
        thr = max(float(np.quantile(mag, 0.90)), 0.15)
        core = mag >= thr
    outer = _binary_dilate(core, outer_px)
    inner = _binary_dilate(core, inner_px) if inner_px > 0 else core
    ring = outer & (~inner)
    far_bg = ~outer
    abs_diff = np.abs(pred_u8.astype(np.float32) - gt_u8.astype(np.float32))
    ring_px = int(ring.sum())
    bg_px = int(far_bg.sum())
    if ring_px < 16:
        halo_mae = float("nan")
        halo_psnr = float("nan")
    else:
        r_diff = abs_diff[ring]
        halo_mae = float(np.mean(r_diff))
        r_mse = float(np.mean(r_diff * r_diff))
        halo_psnr = 100.0 if r_mse <= 1e-12 else float(10.0 * math.log10((255.0 * 255.0) / r_mse))
    far_bg_mae = float(np.mean(abs_diff[far_bg])) if bg_px >= 16 else float("nan")
    excess = (halo_mae - far_bg_mae) if (math.isfinite(halo_mae) and math.isfinite(far_bg_mae)) else float("nan")
    mask_source = "alpha_mask" if alpha_f01 is not None else "sobel_edge_fallback"
    return {
        "halo_ring_mae": halo_mae,
        "halo_ring_psnr": halo_psnr,
        "far_bg_mae": far_bg_mae,
        "halo_excess_mae": excess,
        "halo_ring_px": float(ring_px),
        "halo_mask_source": mask_source,
    }


def default_proxy_lpips_u8(pred_u8: np.ndarray, gt_u8: np.ndarray) -> float:
    """
    Proxy perseptual CPU deterministik (gabungan L1 multi-skala + L1 gradien Sobel)
    yang dipakai hanya bila pemanggil tidak menyediakan `lpips_fn` VGG16.
    """
    p = u8_to_f01(pred_u8)
    g = u8_to_f01(gt_u8)
    l1 = float(np.mean(np.abs(p - g)))
    edge = compute_sobel_edge_error(pred_u8, gt_u8)
    # Skala agar berada pada rentang sebanding [0, 1] dan sensitif terhadap garis rusak
    return float(min(1.0, 0.55 * l1 + 0.45 * min(1.0, edge * 1.25)))


def build_torch_lpips_fn(device: str = "cpu") -> Callable[[np.ndarray, np.ndarray], float]:
    """Muat LPIPS-VGG resmi (720p anti-alias bila >720p) secara lazy; hard-fail bila tidak tersedia."""
    try:
        import torch
        import torch.nn.functional as F
        import lpips
    except Exception as exc:
        raise RuntimeError(
            "Mode OFFICIAL_EVAL mewajibkan paket `lpips` (VGG16) terpasang; "
            "fallback diam-diam ke proxy CPU dilarang. Gunakan `--dry-run-mock` "
            "hanya untuk uji sintetis offline."
        ) from exc

    dev = torch.device(device)
    net = lpips.LPIPS(net="vgg").to(dev).eval()

    @torch.no_grad()
    def _fn(pred_u8: np.ndarray, gt_u8: np.ndarray) -> float:
        p = torch.from_numpy(u8_to_f01(pred_u8)).permute(2, 0, 1).unsqueeze(0).to(dev)
        g = torch.from_numpy(u8_to_f01(gt_u8)).permute(2, 0, 1).unsqueeze(0).to(dev)
        if p.shape[-2] > 720 or p.shape[-1] > 1280:
            p = F.interpolate(p, size=(720, 1280), mode="bilinear", align_corners=False, antialias=True)
            g = F.interpolate(g, size=(720, 1280), mode="bilinear", align_corners=False, antialias=True)
        return float(net(p * 2.0 - 1.0, g * 2.0 - 1.0).item())

    return _fn


# ---------------------------------------------------------------------------
# Loader Checkpoint IFNet_HDv3 Nyata (Strict) & Pengukur VRAM Nyata
# ---------------------------------------------------------------------------


# Kunci training-only pada pretrained/flownet.pkl yang boleh dibuang sebelum strict=True
IFNET_TRAINING_ONLY_PREFIXES: Tuple[str, ...] = ("teacher.", "caltime.")


def normalize_ifnet_state_dict(raw_ckpt: Any) -> Dict[str, Any]:
    """
    Normalisasi state_dict IFNet_HDv3:
      - Unwrap top-key `model` atau `state_dict` (format checkpoint 08f/08g).
      - Kupas prefiks `module.` dan `flownet.` secara berulang (format `pretrained/flownet.pkl`
        maupun wrapper `PureIFNetFixedScale`).
      - Buang eksplisit HANYA cabang training-only (`teacher.`, `caltime.`) sesuai
        `05_train_rife_v2_r3.py:282`.
      - Tolak state_dict kosong atau tabrakan kunci pasca-kupas.
    """
    sd = raw_ckpt
    if isinstance(sd, Mapping):
        if "model" in sd and isinstance(sd["model"], Mapping):
            sd = sd["model"]
        elif "state_dict" in sd and isinstance(sd["state_dict"], Mapping):
            sd = sd["state_dict"]
    if not isinstance(sd, Mapping) or len(sd) == 0:
        raise RuntimeError("State dict checkpoint IFNet_HDv3 kosong atau tidak valid")

    cleaned: Dict[str, Any] = {}
    for raw_key, val in sd.items():
        k = str(raw_key)
        while k.startswith("module.") or k.startswith("flownet."):
            if k.startswith("module."):
                k = k[len("module.") :]
            elif k.startswith("flownet."):
                k = k[len("flownet.") :]
        if k.startswith(IFNET_TRAINING_ONLY_PREFIXES):
            continue
        if k in cleaned:
            raise RuntimeError(f"Tabrakan kunci state_dict setelah pengupasan prefiks: {k!r}")
        cleaned[k] = val
    if not cleaned:
        raise RuntimeError("State dict IFNet_HDv3 kosong setelah menyaring kunci training-only")
    return cleaned


def load_ifnet_checkpoint(ckpt_path: Path, device: str = "cpu") -> Any:
    """
    Muat bobot checkpoint IFNet_HDv3 secara ketat (`strict=True`).
    Menolak diam-diam `strict=False`, checkpoint kosong, atau kunci hilang/tak terduga.
    """
    import torch
    from model.IFNet_HDv3 import IFNet

    ckpt_p = Path(ckpt_path)
    if not ckpt_p.exists():
        raise FileNotFoundError(f"Checkpoint IFNet_HDv3 tidak ditemukan: {ckpt_p}")

    try:
        raw = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
    except TypeError:
        raw = torch.load(str(ckpt_p), map_location="cpu")

    cleaned = normalize_ifnet_state_dict(raw)
    net = IFNet()
    expected_keys = set(net.state_dict().keys())
    loaded_keys = set(cleaned.keys())
    matched = len(expected_keys & loaded_keys)
    missing = sorted(expected_keys - loaded_keys)
    unexpected = sorted(loaded_keys - expected_keys)
    if matched == 0 or missing or unexpected:
        raise RuntimeError(
            f"Checkpoint IFNet_HDv3 gagal verifikasi ketat (strict=True) pada {ckpt_p}: "
            f"matched={matched}/{len(expected_keys)}, "
            f"missing={len(missing)} {missing[:5]}, "
            f"unexpected={len(unexpected)} {unexpected[:5]}"
        )

    net.load_state_dict(cleaned, strict=True)
    dev = torch.device(device)
    net = net.to(dev).eval()
    return net


def build_ifnet_infer_fn(
    ckpt_path: Path,
    device: str = "cpu",
    *,
    scale_list: Sequence[int] = SCALE_10_LIST,
    pad_factor: int = PAD_FACTOR_10,
) -> Callable[[np.ndarray, np.ndarray, float], np.ndarray]:
    """Bangun fungsi inferensi nyata `IFNet_HDv3` (pad 128, skala 1.0, `warplayer` sinkron)."""
    import torch
    import torch.nn.functional as F
    from model import warplayer

    dev = torch.device(device)
    net = load_ifnet_checkpoint(ckpt_path, device=device)
    s_list = list(scale_list)
    pf = int(pad_factor)

    @torch.no_grad()
    def _infer(img_a_u8: np.ndarray, img_c_u8: np.ndarray, t_val: float) -> np.ndarray:
        if warplayer.device != dev:
            warplayer.device = dev
            warplayer.backwarp_tenGrid.clear()
        h, w = img_a_u8.shape[:2]
        ta = torch.from_numpy(u8_to_f01(img_a_u8)).permute(2, 0, 1).unsqueeze(0).to(dev)
        tc = torch.from_numpy(u8_to_f01(img_c_u8)).permute(2, 0, 1).unsqueeze(0).to(dev)
        pad_h = (pf - (h % pf)) % pf
        pad_w = (pf - (w % pf)) % pf
        if pad_h > 0 or pad_w > 0:
            ta = F.pad(ta, (0, pad_w, 0, pad_h), mode="replicate")
            tc = F.pad(tc, (0, pad_w, 0, pad_h), mode="replicate")
        tt = torch.full((1, 1, 1, 1), float(t_val), device=dev, dtype=ta.dtype)
        _, _, merged = net(torch.cat([ta, tc], dim=1), timestep=tt, scale_list=s_list)
        out = merged[-1].clamp(0.0, 1.0)[0, :, :h, :w].permute(1, 2, 0).detach().cpu().numpy()
        return f01_to_u8(out)

    setattr(_infer, "_is_mock", False)
    setattr(_infer, "_ckpt_path", str(Path(ckpt_path)))
    setattr(_infer, "_device", str(dev))
    return _infer


def resolve_candidate_eval_factory(
    factory_spec: Any,
    *,
    device: str = "cpu",
    ckpt_path: Optional[Path] = None,
) -> Callable[[np.ndarray, np.ndarray, float], np.ndarray]:
    """
    Muat fungsi inferensi kandidat kustom (`module:func`) agar arsitektur Milestone 2
    tidak terkunci ke `IFNet_HDv3`. Factory dapat menerima `(ckpt_path, device)`,
    `(device,)`, atau tanpa argumen, dan mengembalikan `infer_fn(img_a_u8, img_c_u8, t)`.
    """
    if callable(factory_spec):
        factory_fn = factory_spec
    else:
        spec = str(factory_spec).strip()
        if ":" not in spec:
            raise ValueError(f"--candidate-factory wajib berformat 'module:func', diterima: {factory_spec!r}")
        mod_name, fn_name = spec.split(":", 1)
        mod = importlib.import_module(mod_name)
        factory_fn = getattr(mod, fn_name)
        if not callable(factory_fn):
            raise TypeError(f"Target --candidate-factory bukan callable: {spec}")

    import inspect

    sig = inspect.signature(factory_fn)
    params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    if has_varargs or len(params) >= 2:
        infer_fn = factory_fn(ckpt_path, device)
    elif len(params) == 1:
        p0 = params[0].name.lower()
        if "ckpt" in p0 or "path" in p0 or "weight" in p0:
            infer_fn = factory_fn(ckpt_path)
        else:
            infer_fn = factory_fn(device)
    else:
        infer_fn = factory_fn()

    if not callable(infer_fn):
        raise TypeError("Output --candidate-factory harus callable(img_a_u8, img_c_u8, t) -> img_u8")
    return infer_fn


def _release_cuda_cache(device: str) -> None:
    gc.collect()
    if str(device).lower().startswith("cuda"):
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def _reset_cuda_peak_memory(device: str) -> bool:
    """Reset statistik puncak VRAM bila CUDA aktif pada `device`; return False di CPU."""
    if not str(device).lower().startswith("cuda"):
        return False
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        dev = torch.device(device)
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        return True
    except Exception:
        return False


def _read_cuda_peak_vram_mib(device: str, cuda_active: bool) -> Optional[float]:
    """Baca peak VRAM aktual dalam MiB saat CUDA aktif; kembalikan `None` di CPU (jangan pernah 0.0 palsu)."""
    if not cuda_active:
        return None
    import torch

    dev = torch.device(device)
    torch.cuda.synchronize(dev)
    return float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0)


# ---------------------------------------------------------------------------
# Strata Gerak & Timestep Resmi (PTS / Frame Index)
# ---------------------------------------------------------------------------


def infer_motion_score(row: Mapping[str, Any]) -> float:
    for key in ("motion_score", "core_flow_p50_ab", "flow_nr_p75_ab", "deform_mae_ab"):
        val = row.get(key)
        if val is not None and str(val).strip() != "":
            try:
                v1 = float(val)
                if key.endswith("_ab"):
                    k2 = key[:-3] + "_bc"
                    v2 = float(row.get(k2, v1))
                    return 0.5 * (v1 + v2)
                return v1
            except (TypeError, ValueError):
                continue
    return 0.0


def assign_motion_strata(rows: Sequence[Mapping[str, Any]]) -> List[str]:
    """Tentukan strata `LM`/`MM`/`HM` dari kolom manifest atau tercile skor gerak."""
    explicit = [str(r.get("motion_stratum", "")).strip().upper() for r in rows]
    if all(x in {"LM", "MM", "HM"} for x in explicit) and explicit:
        return explicit
    scores = np.asarray([infer_motion_score(r) for r in rows], dtype=np.float64)
    if len(scores) < 3 or float(np.std(scores)) < 1e-12:
        return ["MM" for _ in rows]
    q33, q66 = np.quantile(scores, [1.0 / 3.0, 2.0 / 3.0])
    out: List[str] = []
    for s in scores:
        if s <= q33:
            out.append("LM")
        elif s <= q66:
            out.append("MM")
        else:
            out.append("HM")
    return out


def _parse_ffmpeg_rate(rate_str: str) -> Optional[float]:
    raw = str(rate_str or "").strip()
    if not raw or raw in {"0/0", "N/A"}:
        return None
    try:
        if "/" in raw:
            num_s, den_s = raw.split("/", 1)
            den = float(den_s)
            return float(num_s) / den if den > 0 else None
        return float(raw)
    except (ValueError, ZeroDivisionError):
        return None


def _resolve_media_exe(name: str) -> Optional[str]:
    found = shutil.which(name)
    if found:
        return found
    try:
        mod = importlib.import_module("scripts.08d_build_dospem_bg_vs_full_demo")
        resolved = mod._resolve_exe(name)
        if resolved and Path(resolved).exists():
            return str(resolved)
    except Exception:
        pass
    return None


def probe_video_presentation_pts_ffprobe(
    video_path: Path,
    *,
    max_frames: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Probe PTS **presentation order** via `ffprobe -show_entries frame=best_effort_timestamp_time`
    (bukan `packet=pts_time` mentah yang berurutan DTS B-frame) sekaligus verifikasi CFR.
    """
    ffprobe_bin = _resolve_media_exe("ffprobe")
    if not ffprobe_bin:
        raise RuntimeError("`ffprobe` tidak ditemukan di PATH maupun resolver repo untuk verifikasi PTS/CFR.")
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "v:0",
    ]
    if max_frames is not None and int(max_frames) > 0:
        cmd.extend(["-read_intervals", f"%+#{int(max_frames)}"])
    cmd.extend(
        [
            "-show_entries",
            "frame=best_effort_timestamp_time",
            "-show_entries",
            "stream=r_frame_rate,avg_frame_rate",
            "-of",
            "json",
            str(video_path),
        ]
    )
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=60,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe gagal membaca PTS pada {video_path}: {proc.stderr[:300]}")
    data = json.loads(proc.stdout or "{}")
    frames_raw = data.get("frames") or []
    if max_frames is not None and int(max_frames) > 0:
        frames_raw = frames_raw[: int(max_frames)]
    pts_list: List[Optional[float]] = []
    missing_pts_count = 0
    for fobj in frames_raw:
        val = fobj.get("best_effort_timestamp_time")
        if val is None or str(val).strip() == "":
            pts_list.append(None)
            missing_pts_count += 1
            continue
        try:
            fval = float(val)
            if not math.isfinite(fval):
                pts_list.append(None)
                missing_pts_count += 1
            else:
                pts_list.append(fval)
        except (TypeError, ValueError):
            pts_list.append(None)
            missing_pts_count += 1

    valid_pts: List[float] = [p for p in pts_list if p is not None]
    monotonic = (
        missing_pts_count == 0
        and len(pts_list) >= 2
        and all(valid_pts[i] < valid_pts[i + 1] for i in range(len(valid_pts) - 1))
    )
    streams = data.get("streams") or []
    r_fps = _parse_ffmpeg_rate(streams[0].get("r_frame_rate", "")) if streams else None
    avg_fps = _parse_ffmpeg_rate(streams[0].get("avg_frame_rate", "")) if streams else None
    rate_ok = (
        r_fps is not None
        and avg_fps is not None
        and r_fps > 0
        and abs(r_fps - avg_fps) / max(r_fps, 1e-6) <= 0.02
    )
    deltas = [valid_pts[i + 1] - valid_pts[i] for i in range(len(valid_pts) - 1)] if monotonic else []
    if deltas:
        med_d = float(np.median(deltas))
        max_rel_dev = max(abs(d - med_d) / max(med_d, 1e-9) for d in deltas)
        pts_cfr = max_rel_dev <= 0.05
    else:
        pts_cfr = False
    is_cfr = bool(missing_pts_count == 0 and monotonic and pts_cfr and (rate_ok or not streams))
    return {
        "video_path": str(video_path),
        "frame_pts": pts_list,
        "n_frames": len(pts_list),
        "missing_pts_count": missing_pts_count,
        "monotonic": monotonic,
        "r_frame_rate": r_fps,
        "avg_frame_rate": avg_fps,
        "is_cfr": is_cfr,
    }


def resolve_official_timestep_with_source(
    row: Mapping[str, Any],
    pts_cache: Optional[Mapping[str, float]] = None,
    *,
    strict: bool = False,
    clip_pts_info: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Tuple[float, str]:
    """
    Kunci timestep resmi murni dari metadata PTS (`clip_pts_info` dari `ffprobe`,
    `pts_cache`, `row['t_pts']`) atau rasio indeks frame `(idx_B - idx_A) / (idx_C - idx_A)`.
    Pada mode ketat (`strict=True` / `OFFICIAL_EVAL`, `#502`), **wajib** menghitung dan
    memverifikasi `t` terhadap `clip_pts_info` pada `(idx_A, idx_B, idx_C)` (PTS eksak
    atau rasio indeks pasca-verifikasi CFR); `pts_cache` maupun `row['t_pts']` yang tidak
    terverifikasi atau berbeda `> 1e-3` dari hasil verifikasi ditolak keras (`ValueError`).
    """
    tid = str(row.get("triplet_id", "")).strip()
    cid = str(row.get("clip_id", "")).strip()
    raw_src = str(row.get("t_source", "")).strip()
    if strict and raw_src and raw_src not in OFFICIAL_ALLOWED_T_SOURCES:
        raise ValueError(
            f"t_source={raw_src!r} ditolak pada mode OFFICIAL_EVAL untuk triplet {tid!r}; "
            f"hanya izinkan {sorted(OFFICIAL_ALLOWED_T_SOURCES)}."
        )

    has_indices = all(k in row and str(row[k]).strip() != "" for k in ("idx_A", "idx_B", "idx_C"))
    if strict:
        if not has_indices:
            raise ValueError(
                f"Indeks (idx_A, idx_B, idx_C) wajib ada pada mode OFFICIAL_EVAL untuk verifikasi PTS/CFR "
                f"(triplet {tid!r})."
            )
        ia, ib, ic = int(row["idx_A"]), int(row["idx_B"]), int(row["idx_C"])
        if not (0 <= ia < ib < ic):
            raise ValueError(f"Indeks triplet tidak valid: ({ia}, {ib}, {ic}) pada {tid!r}")
        if clip_pts_info is None or not cid or cid not in clip_pts_info:
            raise ValueError(
                f"Klip {cid!r} (triplet {tid!r}) tidak memiliki verifikasi PTS/CFR pada mode OFFICIAL_EVAL "
                "(clip_pts_info kosong atau clip_id tidak terverifikasi)."
            )
        info = clip_pts_info[cid]
        missing_cnt = int(info.get("missing_pts_count", 0))
        fpts = info.get("frame_pts") or []
        n_frames = int(info.get("n_frames", len(fpts)))
        verified_t: Optional[float] = None
        verified_src: Optional[str] = None
        if (
            missing_cnt == 0
            and info.get("monotonic")
            and ic < len(fpts)
            and fpts[ia] is not None
            and fpts[ib] is not None
            and fpts[ic] is not None
        ):
            pa, pb, pc = float(fpts[ia]), float(fpts[ib]), float(fpts[ic])
            if pa < pb < pc:
                verified_t = float((pb - pa) / (pc - pa))
                verified_src = "ffprobe_pts"
        if verified_t is None and missing_cnt == 0 and info.get("is_cfr") and ic < n_frames:
            verified_t = float((ib - ia) / float(ic - ia))
            verified_src = "cfr_verified_index_ratio"
        if verified_t is None or verified_src is None:
            raise ValueError(
                f"Klip {cid!r} (triplet {tid!r}) bukan CFR, indeks ic={ic} >= n_frames={n_frames}, "
                f"memiliki missing_pts={missing_cnt}, atau PTS presentation-order tidak valid "
                "(strict OFFICIAL_EVAL menolak fallback)."
            )

        if pts_cache is not None and tid and tid in pts_cache:
            c_val = float(pts_cache[tid])
            if not (math.isfinite(c_val) and 0.0 < c_val < 1.0):
                raise ValueError(f"pts_cache[{tid!r}] di luar (0, 1) atau non-finite: {c_val}")
            if abs(c_val - verified_t) > 1e-3:
                raise ValueError(
                    f"pts_cache[{tid!r}]={c_val:.6f} tidak cocok dengan verifikasi PTS/CFR "
                    f"({verified_t:.6f}, {verified_src})."
                )
        t_pts_raw = row.get("t_pts")
        if t_pts_raw is not None and str(t_pts_raw).strip() != "":
            r_val = float(t_pts_raw)
            if not (math.isfinite(r_val) and 0.0 < r_val < 1.0):
                raise ValueError(f"t_pts di luar (0, 1) atau non-finite: {r_val}")
            if abs(r_val - verified_t) > 1e-3:
                raise ValueError(
                    f"row['t_pts']={r_val:.6f} pada {tid!r} tidak cocok dengan verifikasi PTS/CFR "
                    f"({verified_t:.6f}, {verified_src})."
                )
        return verified_t, verified_src

    # Mode non-strict (dry-run / uji sintetis)
    if pts_cache is not None and tid and tid in pts_cache:
        t_val = float(pts_cache[tid])
        if not (math.isfinite(t_val) and 0.0 < t_val < 1.0):
            raise ValueError(f"pts_cache[{tid!r}] di luar (0, 1) atau non-finite: {t_val}")
        return t_val, "ffprobe_pts"
    t_pts_raw = row.get("t_pts")
    if t_pts_raw is not None and str(t_pts_raw).strip() != "":
        t_val = float(t_pts_raw)
        if not (math.isfinite(t_val) and 0.0 < t_val < 1.0):
            raise ValueError(f"t_pts di luar (0, 1) atau non-finite: {t_val}")
        src = raw_src or "ffprobe_pts"
        return t_val, src
    if has_indices:
        ia, ib, ic = int(row["idx_A"]), int(row["idx_B"]), int(row["idx_C"])
        if not (0 <= ia < ib < ic):
            raise ValueError(f"Indeks triplet tidak valid: ({ia}, {ib}, {ic})")
        if clip_pts_info is not None and cid in clip_pts_info:
            info = clip_pts_info[cid]
            missing_cnt = int(info.get("missing_pts_count", 0))
            fpts = info.get("frame_pts") or []
            n_frames = int(info.get("n_frames", len(fpts)))
            if (
                missing_cnt == 0
                and info.get("monotonic")
                and ic < len(fpts)
                and fpts[ia] is not None
                and fpts[ib] is not None
                and fpts[ic] is not None
            ):
                pa, pb, pc = float(fpts[ia]), float(fpts[ib]), float(fpts[ic])
                if pa < pb < pc:
                    return float((pb - pa) / (pc - pa)), "ffprobe_pts"
            if missing_cnt == 0 and info.get("is_cfr") and ic < n_frames:
                return float((ib - ia) / float(ic - ia)), "cfr_verified_index_ratio"
        return float((ib - ia) / float(ic - ia)), "unverified_index_ratio"
    return 0.5, "fallback_0.5_dry_run"


def resolve_official_timestep(
    row: Mapping[str, Any],
    pts_cache: Optional[Mapping[str, float]] = None,
    *,
    strict: bool = False,
    clip_pts_info: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> float:
    t_val, _ = resolve_official_timestep_with_source(
        row, pts_cache=pts_cache, strict=strict, clip_pts_info=clip_pts_info
    )
    return t_val


def deduplicate_on_twos_frames(
    frames: Sequence[np.ndarray],
    dup_mae_thresh: float = DEFAULT_ON_TWOS_DUP_MAE_THRESH,
) -> List[Tuple[int, np.ndarray]]:
    """
    Saring frame duplikat (*on-twos* / *on-threes*) dari urutan frame video anime.
    Hanya menyimpan frame unik yang berbeda `MAE > dup_mae_thresh` dari frame unik terakhir.
    """
    unique: List[Tuple[int, np.ndarray]] = []
    for idx, frm in enumerate(frames):
        if not unique:
            unique.append((idx, frm))
            continue
        prev = unique[-1][1]
        mae = float(np.mean(np.abs(frm.astype(np.float32) - prev.astype(np.float32))))
        if mae > float(dup_mae_thresh):
            unique.append((idx, frm))
    return unique


def extract_multi_t_3x4x_samples_from_frames(
    frames: Sequence[np.ndarray],
    *,
    clip_id: str,
    series_group_id: str,
    dup_mae_thresh: float = DEFAULT_ON_TWOS_DUP_MAE_THRESH,
    max_windows: int = 8,
    frame_pts: Optional[Sequence[float]] = None,
) -> List[Dict[str, Any]]:
    """
    Bangun sampel GT asli `3x` & `4x` multi-`t` dari 4 atau 5 frame unik berurutan
    setelah menyaring duplikat *on-twos*.
    `t_pts` WAJIB dihitung dari rasio PTS sumber (bila `frame_pts` diberikan) atau rasio
    indeks frame asli `(ib - ia) / (ic - ia)` (mis. indeks `(0, 2, 5)` -> `0.4`, BUKAN `1/3`),
    sedangkan `t_num / factor` hanya disimpan sebagai metadata nominal.
    """
    if frame_pts is not None and len(frame_pts) != len(frames):
        raise ValueError(f"Panjang frame_pts ({len(frame_pts)}) != len(frames) ({len(frames)})")
    unique = deduplicate_on_twos_frames(frames, dup_mae_thresh=dup_mae_thresh)
    samples: List[Dict[str, Any]] = []
    if len(unique) < 4:
        return samples

    def _exact_t(ia: int, ib: int, ic: int) -> Tuple[float, str]:
        if frame_pts is not None:
            raw_a, raw_b, raw_c = frame_pts[ia], frame_pts[ib], frame_pts[ic]
            if raw_a is None or raw_b is None or raw_c is None:
                raise ValueError(f"frame_pts mengandung nilai None pada indeks ({ia}, {ib}, {ic})")
            pa, pb, pc = float(raw_a), float(raw_b), float(raw_c)
            if pc > pa and pa < pb < pc:
                return float((pb - pa) / (pc - pa)), "ffprobe_pts"
            raise ValueError(f"frame_pts tidak monoton pada indeks ({ia}, {ib}, {ic}): ({pa}, {pb}, {pc})")
        return float((ib - ia) / float(ic - ia)), "cfr_verified_index_ratio"

    # 3x: jendela 4 frame unik berurutan -> (u[i], u[i+3]) dengan target u[i+1] & u[i+2]
    w3 = 0
    for i in range(0, len(unique) - 3, 3):
        if w3 >= max_windows:
            break
        ia, fa = unique[i]
        ic, fc = unique[i + 3]
        for offset, t_num in ((1, 1), (2, 2)):
            ib, fb = unique[i + offset]
            t_val, t_src = _exact_t(ia, ib, ic)
            samples.append(
                {
                    "triplet_id": f"{clip_id}_M3X_U{i:03d}_T{t_num}of3",
                    "clip_id": clip_id,
                    "Series_Group_ID": series_group_id,
                    "step": 3,
                    "multi_t_factor": 3,
                    "multi_t_bucket": "3x",
                    "t_num": t_num,
                    "t_nominal_ratio": float(t_num) / 3.0,
                    "t_source": t_src,
                    "idx_A": ia,
                    "idx_B": ib,
                    "idx_C": ic,
                    "t_pts": t_val,
                    "A": fa,
                    "B": fb,
                    "C": fc,
                }
            )
        w3 += 1

    # 4x: jendela 5 frame unik berurutan -> (u[i], u[i+4]) dengan target offset ∈ (1, 2, 3) (1/4, 2/4, 3/4)
    w4 = 0
    for i in range(0, len(unique) - 4, 4):
        if w4 >= max_windows:
            break
        ia, fa = unique[i]
        ic, fc = unique[i + 4]
        for offset, t_num in ((1, 1), (2, 2), (3, 3)):
            ib, fb = unique[i + offset]
            t_val, t_src = _exact_t(ia, ib, ic)
            bucket = "4x_midpoint" if t_num == 2 else "4x_non_midpoint"
            samples.append(
                {
                    "triplet_id": f"{clip_id}_M4X_U{i:03d}_T{t_num}of4",
                    "clip_id": clip_id,
                    "Series_Group_ID": series_group_id,
                    "step": 4,
                    "multi_t_factor": 4,
                    "multi_t_bucket": bucket,
                    "t_num": t_num,
                    "t_nominal_ratio": float(t_num) / 4.0,
                    "t_source": t_src,
                    "idx_A": ia,
                    "idx_B": ib,
                    "idx_C": ic,
                    "t_pts": t_val,
                    "A": fa,
                    "B": fb,
                    "C": fc,
                }
            )
        w4 += 1

    return samples


def iter_video_frames_ffmpeg_passthrough(
    video_path: Path,
    width: int,
    height: int,
    max_frames: int = DEFAULT_AB_MAX_FRAMES,
    color_range: str = "tv",
) -> Iterator[np.ndarray]:
    """
    Dekode streaming frame RGB24 BT.709 (`-fps_mode passthrough`) 1 frame per waktu (`O(1)` RAM).
    `stderr` dialihkan ke `tempfile.TemporaryFile` agar bebas deadlock pipa OS di Windows.
    """
    ffmpeg_bin = _resolve_media_exe("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("`ffmpeg` tidak ditemukan di PATH maupun resolver repo untuk dekode video.")
    in_range = "full" if str(color_range).strip().lower() in {"pc", "full", "jpeg"} else "limited"
    vf = f"scale={int(width)}:{int(height)}:in_color_matrix=bt709:in_range={in_range}:out_color_matrix=bt709:out_range=full"
    cmd = [
        ffmpeg_bin,
        "-v",
        "error",
        "-i",
        str(video_path),
        "-fps_mode",
        "passthrough",
        "-frames:v",
        str(int(max_frames)),
        "-vf",
        vf,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    frame_bytes = int(width) * int(height) * 3
    stderr_tmp = tempfile.TemporaryFile(mode="w+b")
    proc: Optional[subprocess.Popen[bytes]] = None
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=stderr_tmp)
        if proc.stdout is None:
            raise RuntimeError("stdout pipe ffmpeg tidak tersedia")
        yielded = 0
        while yielded < int(max_frames):
            chunks: List[bytes] = []
            need = frame_bytes
            while need > 0:
                chunk = proc.stdout.read(need)
                if not chunk:
                    break
                chunks.append(chunk)
                need -= len(chunk)
            if not chunks:
                break
            raw = b"".join(chunks)
            if len(raw) < frame_bytes:
                break
            yield np.frombuffer(raw, dtype=np.uint8).reshape((int(height), int(width), 3)).copy()
            yielded += 1
        proc.stdout.close()
        rc = proc.wait(timeout=120)
        if rc != 0:
            stderr_tmp.seek(0)
            err_txt = stderr_tmp.read().decode("utf-8", "replace")[-400:]
            raise RuntimeError(f"ffmpeg gagal mendekode {video_path} (rc={rc}): {err_txt}")
    finally:
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=5)
                except Exception:
                    pass
        try:
            stderr_tmp.close()
        except Exception:
            pass


def _decode_video_frames_ffmpeg(
    video_path: Path,
    width: int,
    height: int,
    max_frames: int = 60,
    color_range: str = "tv",
) -> List[np.ndarray]:
    """Dekode maksimal `max_frames` frame RGB24 BT.709 (`-fps_mode passthrough`) via `ffmpeg`."""
    return list(
        iter_video_frames_ffmpeg_passthrough(
            video_path, width=width, height=height, max_frames=max_frames, color_range=color_range
        )
    )


def select_stratified_val_clips(
    val_rows: Sequence[Mapping[str, Any]],
    *,
    max_clips: int = 12,
    seed: int = 20261212,
    data_root: Optional[Path] = None,
    require_existing_video: bool = True,
) -> List[Dict[str, Any]]:
    """
    Pilih hingga `max_clips` klip unik secara deterministik *round-robin* terstratifikasi
    lintas seluruh `Series_Group_ID` Val (`CHAINSAW_MAN`, `FIRE_FORCE`, `TOKYO_GHOUL`).
    """
    per_series: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for r in val_rows:
        cid = str(r.get("clip_id", "")).strip()
        ser = str(r.get("Series_Group_ID", "")).strip()
        vp_raw = str(r.get("video_path", "")).strip()
        if not cid or not ser or not vp_raw:
            continue
        if data_root is not None:
            vp = validate_val_asset_identity(
                data_root,
                vp_raw,
                series_group_id=ser,
                clip_id=cid,
                is_video=True,
            )
        else:
            vp = Path(vp_raw)
        if require_existing_video and not vp.exists():
            continue
        ser_map = per_series.setdefault(ser, {})
        if cid not in ser_map:
            rec = dict(r)
            rec["_resolved_video_path"] = vp
            ser_map[cid] = rec

    ordered_buckets: Dict[str, List[Dict[str, Any]]] = {}
    for ser in sorted(per_series.keys()):
        items = list(per_series[ser].values())
        items.sort(key=lambda x: sha256_bytes(f"{seed}|multi_t_clip|{x['clip_id']}".encode("utf-8")))
        ordered_buckets[ser] = items

    selected: List[Dict[str, Any]] = []
    series_order = sorted(ordered_buckets.keys())
    progressed = True
    while len(selected) < int(max_clips) and progressed:
        progressed = False
        for ser in series_order:
            if len(selected) >= int(max_clips):
                break
            if ordered_buckets[ser]:
                selected.append(ordered_buckets[ser].pop(0))
                progressed = True
    return selected


def build_multi_t_3x4x_gt_from_val_videos(
    val_rows: Sequence[Mapping[str, Any]],
    out_dir: Path,
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    max_clips: int = 12,
    max_frames_per_clip: int = 60,
    dup_mae_thresh: float = DEFAULT_ON_TWOS_DUP_MAE_THRESH,
    seed: int = 20261212,
    allowed_val_groups: Sequence[str] = VAL_SERIES_GROUPS,
    decode_fn: Optional[Callable[..., List[np.ndarray]]] = None,
    pts_probe_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Path:
    """
    Bangun manifest + frame GT asli `3x/4x` multi-`t` dari klip Val v3 secara
    terstratifikasi *round-robin* lintas 3 seri Val (`CHAINSAW_MAN`, `FIRE_FORCE`,
    `TOKYO_GHOUL`), dengan dekode `-fps_mode passthrough` dan PTS *presentation-order*
    via `ffprobe`.
    """
    assert_val_only_rows(val_rows, allowed_val_groups=allowed_val_groups)
    assert_not_frozen_output(data_root, out_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    decoder = decode_fn if decode_fn is not None else _decode_video_frames_ffmpeg
    prober = pts_probe_fn if pts_probe_fn is not None else probe_video_presentation_pts_ffprobe

    chosen_clips = select_stratified_val_clips(
        val_rows,
        max_clips=max_clips,
        seed=seed,
        data_root=data_root,
        require_existing_video=(decode_fn is None),
    )

    manifest_rows: List[Dict[str, Any]] = []
    for r in chosen_clips:
        cid = str(r["clip_id"]).strip()
        vp = Path(r["_resolved_video_path"])
        w = int(r.get("frame_width") or 1920)
        h = int(r.get("frame_height") or 1080)
        cr = str(r.get("color_range", "tv"))
        frames = decoder(vp, width=w, height=h, max_frames=max_frames_per_clip, color_range=cr)
        pts_info = prober(vp, max_frames=len(frames))
        fpts = pts_info.get("frame_pts") or []
        missing_cnt = int(pts_info.get("missing_pts_count", 0))
        if missing_cnt > 0 or len(fpts) < len(frames) or not pts_info.get("monotonic"):
            raise ValueError(
                f"PTS presentation-order tidak cocok/monoton pada {vp}: "
                f"pts={len(fpts)}, decoded={len(frames)}, missing={missing_cnt}, monotonic={pts_info.get('monotonic')}"
            )
        samples = extract_multi_t_3x4x_samples_from_frames(
            frames,
            clip_id=cid,
            series_group_id=str(r["Series_Group_ID"]),
            dup_mae_thresh=dup_mae_thresh,
            frame_pts=fpts[: len(frames)],
        )
        for s in samples:
            tid = s["triplet_id"]
            rel_a = f"multi_t_frames/{cid}/{tid}_A.png"
            rel_b = f"multi_t_frames/{cid}/{tid}_B.png"
            rel_c = f"multi_t_frames/{cid}/{tid}_C.png"
            save_rgb_u8(s["A"], out_dir / rel_a)
            save_rgb_u8(s["B"], out_dir / rel_b)
            save_rgb_u8(s["C"], out_dir / rel_c)
            manifest_rows.append(
                {
                    "triplet_id": tid,
                    "clip_id": cid,
                    "Series_Group_ID": s["Series_Group_ID"],
                    "step": s["step"],
                    "multi_t_factor": s["multi_t_factor"],
                    "multi_t_bucket": s["multi_t_bucket"],
                    "t_num": s["t_num"],
                    "t_nominal_ratio": f"{s['t_nominal_ratio']:.6f}",
                    "t_source": s["t_source"],
                    "idx_A": s["idx_A"],
                    "idx_B": s["idx_B"],
                    "idx_C": s["idx_C"],
                    "t_pts": f"{s['t_pts']:.6f}",
                    "rel_A": rel_a,
                    "rel_B": rel_b,
                    "rel_C": rel_c,
                }
            )

    out_csv = out_dir / "multi_t_3x4x_gt_manifest.csv"
    fieldnames = [
        "triplet_id",
        "clip_id",
        "Series_Group_ID",
        "step",
        "multi_t_factor",
        "multi_t_bucket",
        "t_num",
        "t_nominal_ratio",
        "t_source",
        "idx_A",
        "idx_B",
        "idx_C",
        "t_pts",
        "rel_A",
        "rel_B",
        "rel_C",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w_csv = csv.DictWriter(f, fieldnames=fieldnames)
        w_csv.writeheader()
        w_csv.writerows(manifest_rows)
    return out_csv


def is_multi_t_3x4x(row: Mapping[str, Any], t_official: float) -> bool:
    """Deteksi apakah triplet adalah GT asli multi-t (`3x`, `4x_non_midpoint`, `4x_midpoint`)."""
    return _infer_multi_t_bucket(row, t_official) in MULTI_T_REQUIRED_BUCKETS


# ---------------------------------------------------------------------------
# Bagian 1: OVERFIT 16-32 Triplet Train v3
# ---------------------------------------------------------------------------


def select_overfit_triplets(
    rows: Sequence[Mapping[str, Any]],
    count: int = 24,
    seed: int = 42,
    max_per_clip: int = 2,
    allowed_train_groups: Sequence[str] = TRAIN_SERIES_GROUPS,
) -> List[Dict[str, Any]]:
    """
    Seleksi deterministik 16-32 triplet 100% dari `Train v3`, seimbang lintas
    `Series_Group_ID` dan strata gerak (`LM`/`MM`/`HM`).
    """
    if not (DEFAULT_OVERFIT_MIN_TRIPLETS <= int(count) <= DEFAULT_OVERFIT_MAX_TRIPLETS):
        raise ValueError(
            f"Jumlah triplet overfit wajib di rentang [{DEFAULT_OVERFIT_MIN_TRIPLETS}, "
            f"{DEFAULT_OVERFIT_MAX_TRIPLETS}], diterima: {count}"
        )
    assert_train_only_rows(rows, allowed_train_groups=allowed_train_groups)
    if len(rows) < count:
        raise ValueError(f"Baris Train ({len(rows)}) lebih sedikit dari count ({count})")

    strata = assign_motion_strata(rows)
    enriched: List[Dict[str, Any]] = []
    for r, st in zip(rows, strata):
        item = dict(r)
        item["motion_stratum"] = st
        enriched.append(item)

    # Kelompokkan per (Series_Group_ID, motion_stratum) dan urutkan deterministik dengan SHA-256(seed|tid)
    buckets: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for item in enriched:
        key = (str(item["Series_Group_ID"]), str(item["motion_stratum"]))
        buckets.setdefault(key, []).append(item)

    for key in buckets:
        buckets[key].sort(
            key=lambda x: sha256_bytes(f"{seed}|{x.get('triplet_id', '')}".encode("utf-8"))
        )

    series_order = sorted({str(x["Series_Group_ID"]) for x in enriched})
    strata_order = ("HM", "MM", "LM")
    bucket_keys = [
        (s, st) for st in strata_order for s in series_order if (s, st) in buckets
    ]

    selected: List[Dict[str, Any]] = []
    selected_tids: set[str] = set()
    clip_counts: Dict[str, int] = {}

    # Putaran 1: hormati batas max_per_clip
    # Putaran 2 (fallback bila klip unik sedikit): longgarkan batas max_per_clip
    for enforce_clip_cap in (True, False):
        progressed = True
        while len(selected) < count and progressed:
            progressed = False
            for bk in bucket_keys:
                if len(selected) >= count:
                    break
                cand_list = buckets[bk]
                chosen_idx: Optional[int] = None
                for idx, cand in enumerate(cand_list):
                    tid = str(cand.get("triplet_id", ""))
                    cid = str(cand.get("clip_id", ""))
                    if tid in selected_tids:
                        continue
                    if enforce_clip_cap and clip_counts.get(cid, 0) >= max_per_clip:
                        continue
                    chosen_idx = idx
                    break
                if chosen_idx is not None:
                    picked = cand_list.pop(chosen_idx)
                    tid = str(picked.get("triplet_id", ""))
                    cid = str(picked.get("clip_id", ""))
                    selected.append(picked)
                    selected_tids.add(tid)
                    clip_counts[cid] = clip_counts.get(cid, 0) + 1
                    progressed = True
    if len(selected) != count:
        raise RuntimeError(f"Gagal memilih {count} triplet unik (hanya {len(selected)})")
    return selected


def build_tiny_overfit_model(device: str = "cpu") -> Tuple[Any, Any]:
    """Model CNN residual ringan untuk uji overfit CPU offline & sanity harness."""
    import torch
    import torch.nn as nn

    class TinyInterpNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(7, 24, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(24, 24, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(24, 3, kernel_size=3, padding=1),
            )

        def forward(self, img_a: torch.Tensor, img_c: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
            b, _, h, w = img_a.shape
            t_map = timestep.view(b, 1, 1, 1).expand(b, 1, h, w)
            base = (1.0 - t_map) * img_a + t_map * img_c
            res = self.net(torch.cat([img_a, img_c, t_map], dim=1))
            return (base + res).clamp(0.0, 1.0)

    model = TinyInterpNet().to(torch.device(device))
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    return model, opt


def resolve_model_factory(factory_spec: Any) -> Callable[[str], Tuple[Any, Any]]:
    """Dukung callable langsung, preset bawaan (`tiny_conv`), atau path `module:func`."""
    if callable(factory_spec):
        return factory_spec
    spec = str(factory_spec).strip()
    if spec == "tiny_conv":
        return build_tiny_overfit_model
    if ":" in spec:
        mod_name, fn_name = spec.split(":", 1)
        mod = importlib.import_module(mod_name)
        fn = getattr(mod, fn_name)
        if not callable(fn):
            raise TypeError(f"Target model factory bukan callable: {spec}")
        return fn
    raise ValueError(f"Model factory tidak dikenal: {factory_spec!r}")


@dataclass(frozen=True)
class OverfitGateConfig:
    min_loss_drop_ratio: float = DEFAULT_OVERFIT_MIN_LOSS_DROP
    min_psnr_gain_db: float = DEFAULT_OVERFIT_MIN_PSNR_GAIN
    min_lpips_drop: float = DEFAULT_OVERFIT_MIN_LPIPS_DROP
    min_edge_err_drop: float = DEFAULT_OVERFIT_MIN_EDGE_DROP


def evaluate_overfit_gate(
    start_metrics: Mapping[str, float],
    end_metrics: Mapping[str, float],
    cfg: OverfitGateConfig = OverfitGateConfig(),
) -> Dict[str, Any]:
    loss_start = float(start_metrics["loss"])
    loss_end = float(end_metrics["loss"])
    loss_drop_ratio = (loss_start - loss_end) / max(loss_start, 1e-8)
    psnr_gain = float(end_metrics["psnr"]) - float(start_metrics["psnr"])
    lpips_drop = float(start_metrics["lpips"]) - float(end_metrics["lpips"])
    edge_drop = float(start_metrics["edge_err"]) - float(end_metrics["edge_err"])

    checks = {
        "loss_drop_ratio": {
            "value": loss_drop_ratio,
            "threshold": cfg.min_loss_drop_ratio,
            "passed": bool(loss_drop_ratio >= cfg.min_loss_drop_ratio),
        },
        "psnr_gain_db": {
            "value": psnr_gain,
            "threshold": cfg.min_psnr_gain_db,
            "passed": bool(psnr_gain >= cfg.min_psnr_gain_db),
        },
        "lpips_drop": {
            "value": lpips_drop,
            "threshold": cfg.min_lpips_drop,
            "passed": bool(lpips_drop >= cfg.min_lpips_drop),
        },
        "edge_err_drop": {
            "value": edge_drop,
            "threshold": cfg.min_edge_err_drop,
            "passed": bool(edge_drop >= cfg.min_edge_err_drop),
        },
    }
    all_ok = all(c["passed"] for c in checks.values())
    return {
        "status": "PASS" if all_ok else "FAIL",
        "passed": all_ok,
        "checks": checks,
    }


def _render_overfit_zoom_panel(
    img_a: np.ndarray,
    img_c: np.ndarray,
    gt_b: np.ndarray,
    pred_before: np.ndarray,
    pred_after: np.ndarray,
    title: str,
    out_path: Path,
) -> None:
    """Buat panel perbandingan 2x3 (atas: A, C, GT; bawah: Before, After, Zoom After vs GT)."""
    h, w = gt_b.shape[:2]
    tw = min(256, w)
    th = max(64, int(round(h * (tw / float(w)))))

    def _rs(arr: np.ndarray) -> Image.Image:
        return Image.fromarray(arr, mode="RGB").resize((tw, th), Image.Resampling.BILINEAR)

    # Cari pusat gerak |A - C| untuk kotak zoom
    diff = np.mean(np.abs(img_a.astype(np.float32) - img_c.astype(np.float32)), axis=2)
    cy, cx = np.unravel_index(int(np.argmax(diff)), diff.shape)
    zh, zw = max(32, h // 2), max(32, w // 2)
    y0 = max(0, min(h - zh, int(cy) - zh // 2))
    x0 = max(0, min(w - zw, int(cx) - zw // 2))

    def _zoom(arr: np.ndarray) -> Image.Image:
        crop = arr[y0 : y0 + zh, x0 : x0 + zw]
        return Image.fromarray(crop, mode="RGB").resize((tw, th), Image.Resampling.NEAREST)

    hdr = 22
    canvas = Image.new("RGB", (tw * 3, (th + hdr) * 2), color=(18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    tiles = [
        (0, 0, f"A | {title}", _rs(img_a)),
        (1, 0, "C", _rs(img_c)),
        (2, 0, "GT (B)", _rs(gt_b)),
        (0, 1, "Before (Zoom)", _zoom(pred_before)),
        (1, 1, "After (Zoom)", _zoom(pred_after)),
        (2, 1, "GT (Zoom)", _zoom(gt_b)),
    ]
    for col, row, lbl, im in tiles:
        ox = col * tw
        oy = row * (th + hdr)
        draw.text((ox + 4, oy + 4), lbl[:38], fill=(235, 235, 240))
        canvas.paste(im, (ox, oy + hdr))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def _render_overfit_curve_png(
    curve: Sequence[Mapping[str, Any]],
    out_path: Path,
    lpips_label: str = "lpips_proxy_cpu",
) -> None:
    """Gambar kurva overfit (loss, PSNR, LPIPS, Edge-Err) tanpa bergantung GUI."""
    w, h = 960, 540
    canvas = Image.new("RGB", (w, h), color=(250, 250, 252))
    draw = ImageDraw.Draw(canvas)
    panels = [
        ("loss", "Loss (turun)", (200, 40, 40)),
        ("psnr", "PSNR dB (naik)", (30, 120, 210)),
        ("lpips", f"{lpips_label} (turun)", (160, 60, 190)),
        ("edge_err", "Sobel Edge-Err (turun)", (20, 150, 90)),
    ]
    steps = [int(r["step"]) for r in curve] or [0]
    s_min, s_max = min(steps), max(steps)
    pw, ph = w // 2, h // 2
    pad = 36
    for idx, (key, label, color) in enumerate(panels):
        px = (idx % 2) * pw
        py = (idx // 2) * ph
        draw.rectangle([px + pad, py + pad, px + pw - 16, py + ph - 24], outline=(160, 160, 170), width=1)
        draw.text((px + pad, py + 10), label, fill=(25, 25, 30))
        vals = [float(r[key]) for r in curve]
        if len(vals) >= 2:
            vmin, vmax = min(vals), max(vals)
            span = max(vmax - vmin, 1e-8)
            pts = []
            for st, val in zip(steps, vals):
                nx = (st - s_min) / max(s_max - s_min, 1)
                ny = (val - vmin) / span
                x = px + pad + int(nx * (pw - pad - 20))
                y = py + ph - 28 - int(ny * (ph - pad - 36))
                pts.append((x, y))
            draw.line(pts, fill=color, width=2)
            draw.text((px + pad + 4, py + ph - 20), f"start={vals[0]:.4f} end={vals[-1]:.4f}", fill=(60, 60, 70))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def run_overfit(
    train_manifest_csv: Path,
    patch_root: Path,
    out_dir: Path,
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    count: int = 24,
    steps: int = 80,
    batch_size: int = 4,
    seed: int = 42,
    log_every: int = 10,
    panel_count: int = 4,
    device: str = "cpu",
    model_factory: Any = "tiny_conv",
    lpips_fn: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
    gate_cfg: OverfitGateConfig = OverfitGateConfig(),
    allowed_train_groups: Sequence[str] = TRAIN_SERIES_GROUPS,
) -> Dict[str, Any]:
    """Jalankan overfit pada 16-32 triplet Train v3 dan ekspor kurva, panel, & status gerbang."""
    import torch
    import torch.nn.functional as F

    assert_not_frozen_output(data_root, out_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_manifest_csv(train_manifest_csv)
    selected = select_overfit_triplets(
        rows, count=count, seed=seed, allowed_train_groups=allowed_train_groups
    )
    tids = [str(r["triplet_id"]) for r in selected]
    selection_sha = sha256_bytes("\n".join(tids).encode("utf-8"))
    _write_json_atomic(
        out_dir / "overfit_selection.json",
        {
            "count": len(selected),
            "seed": int(seed),
            "selection_sha256": selection_sha,
            "triplet_ids": tids,
            "series_counts": _count_by(selected, "Series_Group_ID"),
            "strata_counts": _count_by(selected, "motion_stratum"),
        },
    )

    # Muat seluruh 16-32 triplet ke RAM (ringan untuk 16-32 sampel)
    samples: List[Dict[str, Any]] = []
    for r in selected:
        pa = resolve_safe_relpath(patch_root, r["rel_A"])
        pb = resolve_safe_relpath(patch_root, r["rel_B"])
        pc = resolve_safe_relpath(patch_root, r["rel_C"])
        samples.append(
            {
                "triplet_id": str(r["triplet_id"]),
                "Series_Group_ID": str(r["Series_Group_ID"]),
                "motion_stratum": str(r["motion_stratum"]),
                "t": resolve_official_timestep(r),
                "A": load_rgb_u8(pa),
                "B": load_rgb_u8(pb),
                "C": load_rgb_u8(pc),
            }
        )

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    dev = torch.device(device)
    factory = resolve_model_factory(model_factory)
    model, optimizer = factory(device)
    if optimizer is None:
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    if lpips_fn is None or lpips_fn is default_proxy_lpips_u8:
        scorer_lpips = default_proxy_lpips_u8
        lpips_metric_name = "lpips_proxy_cpu"
    else:
        scorer_lpips = lpips_fn
        lpips_metric_name = "lpips_vgg"

    def _eval_all() -> Tuple[Dict[str, float], List[np.ndarray]]:
        model.eval()
        losses, psnrs, lpipss, edges = [], [], [], []
        preds_u8: List[np.ndarray] = []
        with torch.no_grad():
            for s in samples:
                ta = torch.from_numpy(u8_to_f01(s["A"])).permute(2, 0, 1).unsqueeze(0).to(dev)
                tb = torch.from_numpy(u8_to_f01(s["B"])).permute(2, 0, 1).unsqueeze(0).to(dev)
                tc = torch.from_numpy(u8_to_f01(s["C"])).permute(2, 0, 1).unsqueeze(0).to(dev)
                tt = torch.tensor([s["t"]], dtype=torch.float32, device=dev)
                pred = model(ta, tc, tt).clamp(0.0, 1.0)
                loss_v = float(F.l1_loss(pred, tb).item())
                p_u8 = f01_to_u8(pred[0].permute(1, 2, 0).detach().cpu().numpy())
                preds_u8.append(p_u8)
                losses.append(loss_v)
                psnrs.append(compute_psnr_u8(p_u8, s["B"]))
                lpipss.append(float(scorer_lpips(p_u8, s["B"])))
                edges.append(compute_sobel_edge_error(p_u8, s["B"]))
        return (
            {
                "loss": float(np.mean(losses)),
                "psnr": float(np.mean(psnrs)),
                "lpips": float(np.mean(lpipss)),
                "edge_err": float(np.mean(edges)),
            },
            preds_u8,
        )

    start_metrics, preds_before = _eval_all()
    curve: List[Dict[str, Any]] = [{"step": 0, **start_metrics}]

    rng = np.random.default_rng(int(seed))
    n = len(samples)
    bs = max(1, min(int(batch_size), n))
    for step in range(1, int(steps) + 1):
        model.train()
        idxs = rng.choice(n, size=bs, replace=False)
        ta = torch.stack([torch.from_numpy(u8_to_f01(samples[i]["A"])).permute(2, 0, 1) for i in idxs]).to(dev)
        tb = torch.stack([torch.from_numpy(u8_to_f01(samples[i]["B"])).permute(2, 0, 1) for i in idxs]).to(dev)
        tc = torch.stack([torch.from_numpy(u8_to_f01(samples[i]["C"])).permute(2, 0, 1) for i in idxs]).to(dev)
        tt = torch.tensor([samples[i]["t"] for i in idxs], dtype=torch.float32, device=dev)

        optimizer.zero_grad(set_to_none=True)
        pred = model(ta, tc, tt)
        loss = torch.sqrt((pred - tb) ** 2 + 1e-6).mean()
        loss.backward()
        optimizer.step()

        if (step % max(1, int(log_every)) == 0) or step == int(steps):
            m, _ = _eval_all()
            curve.append({"step": step, **m})

    end_metrics, preds_after = _eval_all()
    if curve[-1]["step"] != int(steps):
        curve.append({"step": int(steps), **end_metrics})

    gate = evaluate_overfit_gate(start_metrics, end_metrics, cfg=gate_cfg)

    # Simpan CSV kurva & grafik
    curve_csv = out_dir / "overfit_curve.csv"
    with curve_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["step", "loss", "psnr", "lpips", "edge_err"])
        w.writeheader()
        w.writerows(curve)
    _render_overfit_curve_png(curve, out_dir / "overfit_curve.png", lpips_label=lpips_metric_name)

    # Simpan panel zoom sebelum vs sesudah
    panels_dir = out_dir / "overfit_zoom_panels"
    panels_written: List[str] = []
    for i in range(min(int(panel_count), len(samples))):
        s = samples[i]
        out_png = panels_dir / f"{i + 1:02d}_{s['triplet_id']}_zoom.png"
        _render_overfit_zoom_panel(
            s["A"], s["C"], s["B"], preds_before[i], preds_after[i], s["triplet_id"], out_png
        )
        panels_written.append(str(out_png.relative_to(out_dir)).replace("\\", "/"))

    report = {
        "mode": "overfit",
        "lpips_metric_name": lpips_metric_name,
        "count": len(samples),
        "steps": int(steps),
        "seed": int(seed),
        "selection_sha256": selection_sha,
        "start_metrics": {**start_metrics, lpips_metric_name: start_metrics["lpips"]},
        "end_metrics": {**end_metrics, lpips_metric_name: end_metrics["lpips"]},
        "gate": gate,
        "panels": panels_written,
    }
    _write_json_atomic(out_dir / "overfit_report.json", report)
    return report


# ---------------------------------------------------------------------------
# Bagian 2A: Builder Subset `near_midpoint` Val Beku (0 akses output model)
# ---------------------------------------------------------------------------


def build_frozen_midpoint_subset(
    val_rows: Sequence[Mapping[str, Any]],
    frame_root: Path,
    out_json: Optional[Path] = None,
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    val_manifest_sha256: Optional[str] = None,
    overwrite: bool = False,
    prog_tol: float = DEFAULT_MIDPOINT_PROG_TOL,
    max_asym_ratio: float = DEFAULT_MIDPOINT_MAX_ASYM,
    min_motion_mae: float = DEFAULT_MIDPOINT_MIN_MAE,
    allowed_val_groups: Sequence[str] = VAL_SERIES_GROUPS,
) -> Dict[str, Any]:
    """
    Bangun subset `near_midpoint` Val beku HANYA dari `(A, B, C)` tanpa membaca
    output model apa pun. Menghasilkan `subset_sha256` deterministik yang terikat
    langsung pada daftar terurut `(triplet_id, is_near_midpoint)` + `val_manifest_sha256`.
    """
    assert_val_only_rows(val_rows, allowed_val_groups=allowed_val_groups)
    if out_json is not None:
        out_p = Path(out_json)
        assert_not_frozen_output(data_root, out_p.parent)
        if out_p.exists() and not overwrite:
            raise FileExistsError(
                f"Berkas subset near_midpoint sudah ada dan dibekukan: {out_p} "
                "(gunakan --rebuild-frozen-midpoint / overwrite=True secara eksplisit)"
            )
    sorted_rows = sorted(val_rows, key=lambda x: str(x["triplet_id"]))
    # Pass 1: validasi identitas GT seluruh baris SEBELUM membuka gambar apa pun (#517)
    validated_paths: List[Tuple[str, str, Path, Path, Path]] = []
    for r in sorted_rows:
        tid = str(r["triplet_id"])
        cid = str(r.get("clip_id", "")).strip()
        ser = str(r["Series_Group_ID"]).strip()
        for col, role in (("rel_A", "A"), ("rel_B", "B"), ("rel_C", "C")):
            validate_val_asset_identity(
                frame_root,
                r[col],
                series_group_id=ser,
                clip_id=cid,
                triplet_id=tid,
                role=role,
                strict=True,
                allowed_val_groups=allowed_val_groups,
                is_video=False,
                extra_allowed_roots=(data_root,),
            )
        validated_paths.append(
            (
                tid,
                ser,
                resolve_safe_relpath(frame_root, r["rel_A"]),
                resolve_safe_relpath(frame_root, r["rel_B"]),
                resolve_safe_relpath(frame_root, r["rel_C"]),
            )
        )

    # Pass 2: baru buka gambar setelah seluruh baris lulus validasi identitas
    records: List[Dict[str, Any]] = []
    for tid, ser, path_a, path_b, path_c in validated_paths:
        img_a = load_rgb_u8(path_a).astype(np.float32)
        img_b = load_rgb_u8(path_b).astype(np.float32)
        img_c = load_rgb_u8(path_c).astype(np.float32)
        mae_ab = float(np.mean(np.abs(img_a - img_b)))
        mae_bc = float(np.mean(np.abs(img_b - img_c)))
        total = mae_ab + mae_bc
        prog = mae_ab / max(total, 1e-6)
        asym = max(mae_ab, mae_bc) / max(min(mae_ab, mae_bc), 1e-6)
        is_mid = bool(
            min(mae_ab, mae_bc) >= float(min_motion_mae)
            and abs(prog - 0.5) <= float(prog_tol)
            and asym <= float(max_asym_ratio)
        )
        records.append(
            {
                "triplet_id": tid,
                "Series_Group_ID": ser,
                "mae_ab": round(mae_ab, 6),
                "mae_bc": round(mae_bc, 6),
                "midpoint_progress": round(prog, 6),
                "asym_ratio": round(asym, 6),
                "near_midpoint": is_mid,
            }
        )

    near_ids = sorted(rec["triplet_id"] for rec in records if rec["near_midpoint"])
    canonical_lines = [
        f"{rec['triplet_id']}|{int(rec['near_midpoint'])}"
        for rec in sorted(records, key=lambda x: str(x["triplet_id"]))
    ]
    subset_sha = sha256_bytes("\n".join(canonical_lines).encode("utf-8"))
    payload = {
        "schema_version": 3,
        "computed_from": "A_B_C_ONLY_NO_MODEL_OUTPUT",
        "val_manifest_sha256": val_manifest_sha256,
        "params": {
            "prog_tol": float(prog_tol),
            "max_asym_ratio": float(max_asym_ratio),
            "min_motion_mae": float(min_motion_mae),
        },
        "total_triplets": len(records),
        "near_midpoint_count": len(near_ids),
        "subset_sha256": subset_sha,
        "near_midpoint_ids": near_ids,
        "records": records,
    }
    if out_json is not None:
        out_json = Path(out_json)
        _write_json_atomic(out_json, payload)
        out_json.with_suffix(out_json.suffix + ".sha256").write_text(
            f"{subset_sha}  {out_json.name}\n", encoding="utf-8"
        )
    return payload


def verify_frozen_midpoint_subset(
    subset_json: Path,
    *,
    expected_val_manifest_sha256: Optional[str] = None,
    expected_triplet_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Muat dan verifikasi integritas SHA-256 subset `near_midpoint` Val beku,
    termasuk ikatan terhadap `val_manifest_sha256` & set tepat `triplet_id` Val aktif.
    """
    payload = json.loads(Path(subset_json).read_text(encoding="utf-8"))
    records = sorted(payload.get("records", []), key=lambda x: str(x["triplet_id"]))
    canonical_lines = [f"{rec['triplet_id']}|{int(rec['near_midpoint'])}" for rec in records]
    recomputed = sha256_bytes("\n".join(canonical_lines).encode("utf-8"))
    expected = str(payload.get("subset_sha256", ""))
    if recomputed != expected:
        raise ValueError(f"SHA-256 subset near_midpoint rusak: expected={expected}, got={recomputed}")
    expected_ids = sorted(str(rec["triplet_id"]) for rec in records if rec["near_midpoint"])
    recorded_ids = [str(x) for x in payload.get("near_midpoint_ids", [])]
    if recorded_ids != expected_ids:
        raise ValueError("Daftar near_midpoint_ids tidak cocok dengan records terverifikasi SHA-256")
    if expected_val_manifest_sha256 is not None:
        stored_sha = payload.get("val_manifest_sha256")
        if stored_sha != expected_val_manifest_sha256:
            raise ValueError(
                f"val_manifest_sha256 pada subset near_midpoint tidak cocok: "
                f"stored={stored_sha!r}, active={expected_val_manifest_sha256!r}"
            )
    if expected_triplet_ids is not None:
        got_all_ids = sorted(str(rec["triplet_id"]) for rec in records)
        want_all_ids = sorted(str(x) for x in expected_triplet_ids)
        if got_all_ids != want_all_ids:
            raise ValueError(
                f"Set triplet_id pada subset near_midpoint ({len(got_all_ids)}) tidak cocok "
                f"dengan manifest Val aktif ({len(want_all_ids)})."
            )
    sha_file = Path(subset_json).with_suffix(Path(subset_json).suffix + ".sha256")
    if sha_file.exists():
        recorded = sha_file.read_text(encoding="utf-8").strip().split()[0]
        if recorded != expected:
            raise ValueError(f"Sidecar .sha256 tidak cocok: sidecar={recorded}, json={expected}")
    return payload


# ---------------------------------------------------------------------------
# Bagian 2B: Ranking Resmi Steril dari Oracle + Packager Blind A/B
# ---------------------------------------------------------------------------


def rank_official_models(
    official_summaries: Mapping[str, Mapping[str, Any]],
    primary_metric: str = "lpips",
    lower_is_better: bool = True,
) -> List[Dict[str, Any]]:
    """
    Urutkan model secara RESMI. Menolak keras bila `primary_metric` atau entri
    summary mengandung metrik oracle/diagnostik.
    """
    pm_low = str(primary_metric).strip().lower()
    if any(tok in pm_low for tok in FORBIDDEN_OFFICIAL_RANK_TOKENS):
        raise ValueError(
            f"Metrik oracle/diagnostik DILARANG dipakai untuk ranking resmi: {primary_metric!r}"
        )
    ranked: List[Dict[str, Any]] = []
    for model_name, metrics in official_summaries.items():
        for k in metrics.keys():
            kl = str(k).lower()
            if any(tok in kl for tok in FORBIDDEN_OFFICIAL_RANK_TOKENS):
                raise ValueError(
                    f"Summary resmi model {model_name!r} terkontaminasi field oracle {k!r}"
                )
        if primary_metric not in metrics:
            raise KeyError(f"Metrik resmi {primary_metric!r} tidak ada pada model {model_name!r}")
        val = float(metrics[primary_metric])
        if not math.isfinite(val):
            raise ValueError(f"Nilai {primary_metric!r} tidak finite pada model {model_name!r}: {val}")
        ranked.append(
            {
                "model": str(model_name),
                "primary_metric": primary_metric,
                "primary_value": val,
                "psnr": float(metrics.get("psnr", float("nan"))),
                "lpips": float(metrics.get("lpips", float("nan"))),
                "edge_err": float(metrics.get("edge_err", float("nan"))),
            }
        )
    ranked.sort(key=lambda x: (x["primary_value"] if lower_is_better else -x["primary_value"], x["model"]))
    for rank_idx, item in enumerate(ranked, start=1):
        item["rank"] = rank_idx
    return ranked


def select_blind_ab_units(
    rows: Sequence[Mapping[str, Any]],
    ab_count: int = DEFAULT_BLIND_AB_COUNT,
    seed: int = 20261212,
    *,
    require_min_unique_clips: bool = False,
) -> List[str]:
    """
    Pilih minimal `ab_count` (default 40) scene acak deterministik terstratifikasi
    lintas `Series_Group_ID` (dan strata gerak bila ada) dengan **maksimal 1 unit
    per `clip_id`**. Tidak pernah mengambil N baris pertama secara berurutan.
    Pada mode resmi (`require_min_unique_clips=True`), tolak keras (`ValueError`)
    bila klip unik yang tersedia `< ab_count`.
    """
    if not rows:
        if require_min_unique_clips and int(ab_count) > 0:
            raise ValueError(f"Blind A/B resmi membutuhkan minimal {ab_count} klip unik, tersedia 0.")
        return []
    target = int(ab_count)
    if target <= 0:
        return []

    buckets: Dict[Tuple[str, str], List[Tuple[str, str]]] = {}
    for idx, r in enumerate(rows):
        tid = str(r.get("triplet_id", f"row_{idx}"))
        cid = str(r.get("clip_id", "")).strip() or tid
        ser = str(r.get("Series_Group_ID", "UNKNOWN"))
        st = str(r.get("motion_stratum", "MM"))
        buckets.setdefault((ser, st), []).append((tid, cid))

    for key in buckets:
        buckets[key].sort(
            key=lambda pair: sha256_bytes(f"{seed}|blind_ab|{pair[0]}".encode("utf-8"))
        )

    series_order = sorted({k[0] for k in buckets})
    strata_order = ("HM", "MM", "LM")
    known_strata = set(strata_order)
    extra_strata = sorted({k[1] for k in buckets if k[1] not in known_strata})
    bucket_keys = [
        (s, st)
        for st in (*strata_order, *extra_strata)
        for s in series_order
        if (s, st) in buckets
    ]

    selected: List[str] = []
    seen_tids: set[str] = set()
    seen_clips: set[str] = set()
    progressed = True
    while len(selected) < target and progressed:
        progressed = False
        for bk in bucket_keys:
            if len(selected) >= target:
                break
            cand_list = buckets[bk]
            while cand_list:
                tid, cid = cand_list.pop(0)
                if tid in seen_tids or cid in seen_clips:
                    continue
                selected.append(tid)
                seen_tids.add(tid)
                seen_clips.add(cid)
                progressed = True
                break

    if require_min_unique_clips and len(selected) < target:
        raise ValueError(
            f"Blind A/B OFFICIAL_EVAL membutuhkan minimal {target} klip unik, "
            f"hanya tersedia {len(selected)} klip unik (maks 1 unit/clip_id)."
        )
    return selected


def compute_sobel_edge_mag_u8(img_u8: np.ndarray) -> np.ndarray:
    """Hitung peta magnitudo tepi Sobel pada citra RGB uint8 (skala [0, 1])."""
    gray = np.mean(u8_to_f01(img_u8), axis=2)
    gx, gy = _sobel_xy_single(gray)
    return np.hypot(gx, gy)


class StreamingClipWriter:
    """
    Encoder MP4 BT.709 streaming (`O(1)` RAM) dengan `stderr` dialihkan ke
    `tempfile.TemporaryFile` agar bebas deadlock pipa OS di Windows.
    """

    def __init__(self, out_mp4: Path, width: int, height: int, fps: float = 24.0) -> None:
        ffmpeg_bin = _resolve_media_exe("ffmpeg")
        if not ffmpeg_bin:
            raise RuntimeError(
                "`ffmpeg` tidak ditemukan di PATH maupun resolver repo untuk menulis klip Blind A/B."
            )
        self.out_mp4 = Path(out_mp4)
        self.ew = int(width) - (int(width) % 2)
        self.eh = int(height) - (int(height) % 2)
        self.fps = float(fps) if float(fps) > 0 else 24.0
        self._cmd = [
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{self.ew}x{self.eh}",
            "-r",
            f"{self.fps:.6f}",
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            str(self.out_mp4),
        ]
        self._stderr_tmp: Optional[Any] = None
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self.frames_written = 0

    def __enter__(self) -> "StreamingClipWriter":
        self.out_mp4.parent.mkdir(parents=True, exist_ok=True)
        self._stderr_tmp = tempfile.TemporaryFile(mode="w+b")
        self._proc = subprocess.Popen(
            self._cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=self._stderr_tmp,
        )
        return self

    def write(self, frame_u8: np.ndarray) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("StreamingClipWriter belum dibuka")
        buf = np.ascontiguousarray(frame_u8[: self.eh, : self.ew, :3], dtype=np.uint8).tobytes()
        try:
            self._proc.stdin.write(buf)
        except BrokenPipeError as exc:
            err_txt = self._read_stderr_tail()
            raise RuntimeError(f"ffmpeg pipe terputus saat menulis {self.out_mp4}: {err_txt}") from exc
        self.frames_written += 1

    def _read_stderr_tail(self) -> str:
        if self._stderr_tmp is None:
            return ""
        try:
            self._stderr_tmp.seek(0)
            return self._stderr_tmp.read().decode("utf-8", "replace")[-400:]
        except Exception:
            return ""

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        rc = 0
        err_txt = ""
        try:
            if self._proc is not None:
                if self._proc.stdin is not None:
                    try:
                        self._proc.stdin.close()
                    except Exception:
                        pass
                if exc_type is not None:
                    try:
                        self._proc.terminate()
                        self._proc.wait(timeout=5)
                    except Exception:
                        try:
                            self._proc.kill()
                            self._proc.wait(timeout=5)
                        except Exception:
                            pass
                else:
                    rc = self._proc.wait(timeout=180)
                    if rc != 0:
                        err_txt = self._read_stderr_tail()
        finally:
            if self._stderr_tmp is not None:
                try:
                    self._stderr_tmp.close()
                except Exception:
                    pass
                self._stderr_tmp = None
            self._proc = None
        if exc_type is None and rc != 0:
            raise RuntimeError(f"ffmpeg gagal menulis {self.out_mp4} (rc={rc}): {err_txt}")


def render_full_clip_even_to_odd_and_flicker(
    infer_fn: Callable[[np.ndarray, np.ndarray, float], np.ndarray],
    out_mp4: Path,
    frame_iter: Iterable[np.ndarray],
    *,
    frame_pts: Optional[Sequence[Optional[float]]] = None,
    is_cfr: bool = False,
    fps: float = 24.0,
    strict: bool = True,
    max_frames: int = DEFAULT_AB_MAX_FRAMES,
) -> Dict[str, Any]:
    """
    Render klip utuh kontigu secara streaming (`O(1)` RAM & VRAM):
      - Masukkan frame genap `(f_0, f_2, f_4, ...)` untuk memprediksi frame ganjil
        `(pred_1, pred_3, pred_5, ...)` pada `t` berbasis PTS eksak sehingga setiap
        prediksi memiliki GT nyata `(f_1, f_3, f_5, ...)`.
      - Hitung metrik flicker tepi terkalibrasi GT antarframe keluaran berurutan:
        `pred_edge_flicker_l1`, `gt_edge_flicker_l1`, `flicker_excess = pred - gt`,
        dan `flicker_ratio`.
    """
    writer: Optional[StreamingClipWriter] = None
    f_even_prev: Optional[np.ndarray] = None
    f_odd_gt: Optional[np.ndarray] = None
    prev_pred_edge: Optional[np.ndarray] = None
    prev_gt_edge: Optional[np.ndarray] = None
    pred_diffs: List[float] = []
    gt_diffs: List[float] = []
    n_seen = 0
    n_pred = 0

    def _resolve_step_t(i0: int, i1: int, i2: int) -> float:
        if (
            frame_pts is not None
            and i2 < len(frame_pts)
            and frame_pts[i0] is not None
            and frame_pts[i1] is not None
            and frame_pts[i2] is not None
        ):
            p0, p1, p2 = float(frame_pts[i0]), float(frame_pts[i1]), float(frame_pts[i2])
            if p0 < p1 < p2:
                return float((p1 - p0) / (p2 - p0))
        if is_cfr:
            return 0.5
        if strict:
            raise ValueError(
                f"PTS presentation-order tidak valid pada klip Blind A/B indeks ({i0}, {i1}, {i2}) "
                "dan klip bukan CFR terverifikasi."
            )
        return 0.5

    try:
        for idx, frm in enumerate(frame_iter):
            if idx >= int(max_frames):
                break
            n_seen = idx + 1
            if idx == 0:
                h, w = frm.shape[:2]
                writer = StreamingClipWriter(out_mp4, width=w, height=h, fps=fps)
                writer.__enter__()
                writer.write(frm)
                f_even_prev = frm
                e0 = compute_sobel_edge_mag_u8(frm)
                prev_pred_edge = e0
                prev_gt_edge = e0
            elif idx % 2 == 1:
                f_odd_gt = frm
            else:
                if writer is None or f_even_prev is None or f_odd_gt is None:
                    raise RuntimeError("State streaming klip Blind A/B tidak lengkap pada frame genap")
                if prev_pred_edge is None or prev_gt_edge is None:
                    raise RuntimeError("State peta tepi flicker tidak lengkap pada frame genap")
                t_k = _resolve_step_t(idx - 2, idx - 1, idx)
                pred_odd = np.clip(infer_fn(f_even_prev, frm, t_k), 0, 255).astype(np.uint8)
                writer.write(pred_odd)
                writer.write(frm)
                n_pred += 1

                e_pred_odd = compute_sobel_edge_mag_u8(pred_odd)
                e_gt_odd = compute_sobel_edge_mag_u8(f_odd_gt)
                e_curr = compute_sobel_edge_mag_u8(frm)
                pred_diffs.append(float(np.mean(np.abs(e_pred_odd - prev_pred_edge))))
                gt_diffs.append(float(np.mean(np.abs(e_gt_odd - prev_gt_edge))))
                pred_diffs.append(float(np.mean(np.abs(e_curr - e_pred_odd))))
                gt_diffs.append(float(np.mean(np.abs(e_curr - e_gt_odd))))

                prev_pred_edge = e_curr
                prev_gt_edge = e_curr
                f_even_prev = frm
                f_odd_gt = None

        if n_pred == 0:
            raise ValueError(f"Klip Blind A/B terlalu pendek (diterima {n_seen} frame; minimal 3 frame sumber).")
    except BaseException:
        if writer is not None:
            writer.__exit__(*sys.exc_info())
            writer = None
        raise
    else:
        if writer is not None:
            writer.__exit__(None, None, None)

    pred_flk = float(np.mean(pred_diffs)) if pred_diffs else float("nan")
    gt_flk = float(np.mean(gt_diffs)) if gt_diffs else float("nan")
    excess = (pred_flk - gt_flk) if (math.isfinite(pred_flk) and math.isfinite(gt_flk)) else float("nan")
    ratio = (pred_flk / max(gt_flk, 1e-8)) if (math.isfinite(pred_flk) and math.isfinite(gt_flk)) else float("nan")
    return {
        "out_mp4": str(out_mp4),
        "source_frames_seen": n_seen,
        "predicted_odd_frames": n_pred,
        "pred_edge_flicker_l1": pred_flk,
        "gt_edge_flicker_l1": gt_flk,
        "flicker_excess": excess,
        "flicker_ratio": ratio,
    }


def _encode_comparison_clip_mp4(
    frames_u8: Sequence[np.ndarray],
    out_mp4: Path,
    fps: int = 12,
) -> None:
    """Enkode urutan frame RGB uint8 menjadi klip video MP4 BT.709 via `ffmpeg`."""
    ffmpeg_bin = _resolve_media_exe("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(
            "`ffmpeg` tidak ditemukan di PATH maupun resolver repo untuk membuat klip Blind A/B (`--ab-format video`). "
            "Pasang `ffmpeg` atau gunakan `--ab-format png` khusus untuk pengujian offline."
        )
    if not frames_u8:
        raise ValueError("Urutan frame klip Blind A/B kosong")
    h, w = frames_u8[0].shape[:2]
    # yuv420p memerlukan dimensi genap
    ew = w - (w % 2)
    eh = h - (h % 2)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{ew}x{eh}",
        "-r",
        str(int(fps)),
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-crf",
        "14",
        "-pix_fmt",
        "yuv420p",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        str(out_mp4),
    ]
    raw_buf = b"".join(np.ascontiguousarray(f[:eh, :ew, :3], dtype=np.uint8).tobytes() for f in frames_u8)
    proc = subprocess.run(cmd, input=raw_buf, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg gagal menulis {out_mp4}: {proc.stderr.decode('utf-8', 'ignore')[:300]}")


def _load_or_array(item: Any) -> np.ndarray:
    if isinstance(item, (str, Path)):
        return load_rgb_u8(Path(item))
    return np.asarray(item, dtype=np.uint8)


def package_blind_ab_comparisons(
    candidate_name: str,
    pretrained_name: str,
    best_ft_b0_name: str,
    predictions_by_model: Mapping[str, Mapping[str, Any]],
    unit_ids: Sequence[str],
    rater_dir: Path,
    key_path: Path,
    *,
    seed: int = 20261212,
    ab_format: str = "png",
    context_frames_by_unit: Optional[Mapping[str, Tuple[Any, Any]]] = None,
    fps: int = 12,
    allow_pingpong_fallback: bool = True,
) -> Dict[str, Any]:
    """
    Kemas perbandingan Blind A/B untuk kandidat terhadap **pretrained** SEKALIGUS
    **FT terbaik (`B0`)**. Mendukung `ab_format="video"` (klip utuh kontigu MP4
    hasil streaming even->odd; ping-pong 1 triplet `[A, pred, C]` hanya diizinkan
    saat `allow_pingpong_fallback=True` pada `dry_run_mock`) dan `ab_format="png"`
    + `clip_manifest.json`. Kunci acak WAJIB disimpan di luar `rater_dir` dan disegel
    dengan `.sha256`.
    """
    if ab_format not in {"video", "png"}:
        raise ValueError(f"ab_format harus 'video' atau 'png', diterima: {ab_format!r}")
    rater_res = Path(rater_dir).resolve()
    key_res = Path(key_path).resolve()
    if key_res == rater_res or _is_subpath(key_res, rater_res):
        raise ValueError(
            f"key_path WAJIB berada di luar rater_dir: key_path={key_res}, rater_dir={rater_res}"
        )
    for req in (candidate_name, pretrained_name, best_ft_b0_name):
        if req not in predictions_by_model:
            raise KeyError(f"Model wajib Blind A/B tidak ditemukan: {req!r}")
    if not unit_ids:
        raise ValueError("unit_ids Blind A/B kosong")

    rater_res.mkdir(parents=True, exist_ok=True)
    comparisons = [
        ("pair_01", "vs_pretrained", pretrained_name),
        ("pair_02", "vs_best_ft_b0", best_ft_b0_name),
    ]
    key_entries: List[Dict[str, Any]] = []
    sheet_rows: List[Dict[str, str]] = []
    clip_manifest_entries: List[Dict[str, str]] = []
    ab_video_modes_used: set[str] = set()

    for blind_tag, comp_tag, ref_name in comparisons:
        comp_dir = rater_res / blind_tag
        comp_dir.mkdir(parents=True, exist_ok=True)
        for uid in unit_ids:
            cand_raw = predictions_by_model[candidate_name][uid]
            ref_raw = predictions_by_model[ref_name][uid]
            digest = sha256_bytes(f"{seed}|{comp_tag}|{uid}".encode("utf-8"))
            cand_is_opt1 = (int(digest[:8], 16) % 2) == 0
            opt1_raw = cand_raw if cand_is_opt1 else ref_raw
            opt2_raw = ref_raw if cand_is_opt1 else cand_raw
            item_id = f"{blind_tag}__{uid}"

            if ab_format == "video":
                p1 = comp_dir / f"{uid}_Option_1.mp4"
                p2 = comp_dir / f"{uid}_Option_2.mp4"
                is_prerendered_mp4 = (
                    isinstance(opt1_raw, (str, Path))
                    and isinstance(opt2_raw, (str, Path))
                    and Path(opt1_raw).suffix.lower() == ".mp4"
                    and Path(opt2_raw).suffix.lower() == ".mp4"
                )
                if is_prerendered_mp4:
                    shutil.copy2(Path(opt1_raw), p1)
                    shutil.copy2(Path(opt2_raw), p2)
                    ab_video_modes_used.add("contiguous_full_clip_even_to_odd")
                else:
                    if not allow_pingpong_fallback:
                        raise ValueError(
                            f"Mode OFFICIAL_EVAL menolak ping-pong 1 triplet [A, pred, C] untuk Blind A/B "
                            f"video (unit {uid!r}); wajib klip utuh kontigu MP4 dari video_path."
                        )
                    opt1_img = _load_or_array(opt1_raw)
                    opt2_img = _load_or_array(opt2_raw)
                    ctx = context_frames_by_unit.get(uid) if context_frames_by_unit else None
                    if ctx is not None:
                        fa = _load_or_array(ctx[0])
                        fc = _load_or_array(ctx[1])
                        seq1 = [fa, opt1_img, fc, opt1_img, fa] * 2
                        seq2 = [fa, opt2_img, fc, opt2_img, fa] * 2
                    else:
                        seq1 = [opt1_img] * 6
                        seq2 = [opt2_img] * 6
                    _encode_comparison_clip_mp4(seq1, p1, fps=fps)
                    _encode_comparison_clip_mp4(seq2, p2, fps=fps)
                    ab_video_modes_used.add("synthetic_pingpong_mock")
            else:
                opt1_img = _load_or_array(opt1_raw)
                opt2_img = _load_or_array(opt2_raw)
                p1 = comp_dir / f"{uid}_Option_1.png"
                p2 = comp_dir / f"{uid}_Option_2.png"
                save_rgb_u8(opt1_img, p1)
                save_rgb_u8(opt2_img, p2)
                ab_video_modes_used.add("png_frames")

            rel1 = str(p1.relative_to(rater_res)).replace("\\", "/")
            rel2 = str(p2.relative_to(rater_res)).replace("\\", "/")
            key_entries.append(
                {
                    "item_id": item_id,
                    "blind_set": blind_tag,
                    "comparison": comp_tag,
                    "unit_id": uid,
                    "Option_1": candidate_name if cand_is_opt1 else ref_name,
                    "Option_2": ref_name if cand_is_opt1 else candidate_name,
                    "candidate_option": "Option_1" if cand_is_opt1 else "Option_2",
                    "reference_model": ref_name,
                }
            )
            sheet_rows.append(
                {
                    "item_id": item_id,
                    "blind_set": blind_tag,
                    "unit_id": uid,
                    "option_1_file": rel1,
                    "option_2_file": rel2,
                    "choice": "",
                    "notes": "",
                }
            )
            clip_manifest_entries.append(
                {
                    "item_id": item_id,
                    "blind_set": blind_tag,
                    "unit_id": uid,
                    "format": ab_format,
                    "option_1_file": rel1,
                    "option_2_file": rel2,
                }
            )

    sheet_csv = rater_res / "rater_sheet.csv"
    with sheet_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["item_id", "blind_set", "unit_id", "option_1_file", "option_2_file", "choice", "notes"],
        )
        w.writeheader()
        w.writerows(sheet_rows)

    clip_manifest_path = rater_res / "clip_manifest.json"
    _write_json_atomic(
        clip_manifest_path,
        {
            "schema_version": 2,
            "format": ab_format,
            "ab_video_modes": sorted(ab_video_modes_used),
            "unit_count": len(unit_ids),
            "total_items": len(clip_manifest_entries),
            "items": clip_manifest_entries,
        },
    )

    key_payload = {
        "schema_version": 1,
        "seed": int(seed),
        "format": ab_format,
        "candidate": candidate_name,
        "references": {"pretrained": pretrained_name, "best_ft_b0": best_ft_b0_name},
        "unit_count": len(unit_ids),
        "total_items": len(key_entries),
        "entries": key_entries,
    }
    _write_json_atomic(key_res, key_payload)
    key_sha = sha256_file(key_res)
    sha_path = key_res.with_suffix(key_res.suffix + ".sha256")
    sha_path.write_text(f"{key_sha}  {key_res.name}\n", encoding="utf-8")
    return {
        "rater_dir": str(rater_res),
        "rater_sheet": str(sheet_csv),
        "clip_manifest": str(clip_manifest_path),
        "format": ab_format,
        "ab_video_modes": sorted(ab_video_modes_used),
        "key_path": str(key_res),
        "key_sha256": key_sha,
        "unit_count": len(unit_ids),
        "total_items": len(key_entries),
        "comparisons": ["vs_pretrained", "vs_best_ft_b0"],
    }


# ---------------------------------------------------------------------------
# Bagian 2C: Diagnostik Berlabel ORACLE_DIAGNOSTIC_ONLY + 2 Kontrol Wajib
# ---------------------------------------------------------------------------


def _phase_correlate_shift(pred_u8: np.ndarray, gt_u8: np.ndarray, max_shift_px: int = 24) -> Tuple[int, int]:
    """Estimasi pergeseran translasi kaku `(dx, dy)` agar `pred` selaras ke `gt` (FFT 2D murni NumPy)."""
    p = np.mean(u8_to_f01(pred_u8), axis=2)
    g = np.mean(u8_to_f01(gt_u8), axis=2)
    p = p - float(np.mean(p))
    g = g - float(np.mean(g))
    h, w = p.shape
    fp = np.fft.rfft2(p)
    fg = np.fft.rfft2(g)
    cross = fg * np.conj(fp)
    denom = np.abs(cross) + 1e-8
    corr = np.fft.irfft2(cross / denom, s=(h, w))
    # Batasi pencarian ke [-max_shift_px, +max_shift_px]
    r = min(int(max_shift_px), h // 4, w // 4)
    best_val = -1e18
    best_dy, best_dx = 0, 0
    for dy in range(-r, r + 1):
        yi = dy % h
        for dx in range(-r, r + 1):
            xi = dx % w
            v = float(corr[yi, xi])
            if v > best_val:
                best_val = v
                best_dy, best_dx = dy, dx
    return int(best_dx), int(best_dy)


def _crop_aligned_overlap(
    pred_u8: np.ndarray, gt_u8: np.ndarray, dx: int, dy: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Geser `pred` sebesar `(dx, dy)` dan potong irisan valid tanpa border padding."""
    h, w = gt_u8.shape[:2]
    px0 = max(0, -dx)
    px1 = min(w, w - dx)
    gx0 = max(0, dx)
    gx1 = min(w, w + dx)
    py0 = max(0, -dy)
    py1 = min(h, h - dy)
    gy0 = max(0, dy)
    gy1 = min(h, h + dy)
    if (px1 - px0) < 16 or (py1 - py0) < 16:
        return pred_u8, gt_u8
    return pred_u8[py0:py1, px0:px1], gt_u8[gy0:gy1, gx0:gx1]


def compute_post_align_lpips(
    pred_u8: np.ndarray,
    gt_u8: np.ndarray,
    lpips_fn: Callable[[np.ndarray, np.ndarray], float],
    max_shift_px: int = DEFAULT_POST_ALIGN_MAX_SHIFT_PX,
) -> Dict[str, float]:
    raw_lpips = float(lpips_fn(pred_u8, gt_u8))
    dx, dy = _phase_correlate_shift(pred_u8, gt_u8, max_shift_px=max_shift_px)
    p_ov, g_ov = _crop_aligned_overlap(pred_u8, gt_u8, dx, dy)
    aligned_lpips = float(lpips_fn(p_ov, g_ov))
    return {
        "raw_lpips": raw_lpips,
        "post_align_lpips": aligned_lpips,
        "shift_dx": float(dx),
        "shift_dy": float(dy),
    }


def _make_synthetic_lineart_pair(h: int = 128, w: int = 128) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Buat 3 citra kontrol sintetis bergaris tegas:
      - `clean_gt`: karakter geometris garis hitam tegas di atas latar datar
      - `clean_shifted`: salinan identik `clean_gt` digeser kaku `(dx=-6, dy=4)` (harus LOLOS pasca-pelurusan)
      - `broken_lineart`: garis kontur terputus/ganda/bergeser lokal berlawanan (harus TETAP RUSAK)
    """
    base = np.full((h, w, 3), 235, dtype=np.uint8)
    im = Image.fromarray(base, mode="RGB")
    dr = ImageDraw.Draw(im)
    dr.rectangle([28, 24, 96, 100], fill=(110, 165, 220), outline=(15, 15, 20), width=3)
    dr.ellipse([42, 36, 82, 76], fill=(245, 205, 175), outline=(15, 15, 20), width=3)
    dr.line([28, 100, 96, 24], fill=(20, 20, 25), width=3)
    dr.line([36, 60, 88, 60], fill=(180, 40, 40), width=3)
    clean_gt = np.asarray(im, dtype=np.uint8)

    # Control 1: rigid shift (-6, +4)
    shifted = np.full_like(clean_gt, 235)
    shifted[4:, :-6] = clean_gt[:-4, 6:]

    # Control 2: broken lineart (hapus sebagian garis + duplikasi ghosting + noise blok)
    broken = clean_gt.copy()
    # Hapus garis tengah & tambah bayangan ganda tergeser berlawanan
    broken[24:62, 28:96] = np.clip(
        0.5 * broken[24:62, 28:96].astype(np.float32) + 0.5 * np.roll(broken[24:62, 28:96], 11, axis=1).astype(np.float32),
        0,
        255,
    ).astype(np.uint8)
    broken[62:102, 28:96] = np.clip(
        0.5 * broken[62:102, 28:96].astype(np.float32) + 0.5 * np.roll(broken[62:102, 28:96], -13, axis=1).astype(np.float32),
        0,
        255,
    ).astype(np.uint8)
    # Putuskan garis diagonal dengan blok warna latar
    broken[44:82, 48:76] = (235, 235, 235)
    return clean_gt, shifted, broken


def validate_post_align_controls(
    lpips_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    max_shift_px: int = DEFAULT_POST_ALIGN_MAX_SHIFT_PX,
    control1_max_lpips: float = DEFAULT_CONTROL1_MAX_LPIPS,
    control1_min_rel_drop: float = DEFAULT_CONTROL1_MIN_REL_DROP,
    control2_min_lpips: float = DEFAULT_CONTROL2_MIN_LPIPS,
    align_fn: Optional[Callable[[np.ndarray, np.ndarray, Callable[[np.ndarray, np.ndarray], float], int], Dict[str, float]]] = None,
) -> Dict[str, Any]:
    """
    2 kontrol wajib untuk diagnostik LPIPS pasca-pelurusan:
      - `clean_shifted_frame`: harus pulih bersih pasca-pelurusan.
      - `broken_lineart`: harus TETAP terdeteksi rusak pasca-pelurusan.
    Bila salah satu kontrol gagal -> `status = "INVALID_CONTROLS_FAILED"`.
    """
    runner = align_fn if align_fn is not None else compute_post_align_lpips
    clean_gt, clean_shifted, broken_lineart = _make_synthetic_lineart_pair()

    c1 = runner(clean_shifted, clean_gt, lpips_fn, max_shift_px)
    c1_drop = (c1["raw_lpips"] - c1["post_align_lpips"]) / max(c1["raw_lpips"], 1e-8)
    c1_pass = bool(c1["post_align_lpips"] <= float(control1_max_lpips) and c1_drop >= float(control1_min_rel_drop))

    c2 = runner(broken_lineart, clean_gt, lpips_fn, max_shift_px)
    c2_pass = bool(c2["post_align_lpips"] >= float(control2_min_lpips))

    passed = bool(c1_pass and c2_pass)
    return {
        "label": ORACLE_DIAGNOSTIC_LABEL,
        "allowed_for_official_ranking": False,
        "status": "CONTROLS_PASSED" if passed else INVALID_CONTROLS_STATUS,
        "controls_passed": passed,
        "clean_shifted_frame": {**c1, "rel_drop": float(c1_drop), "passed": c1_pass},
        "broken_lineart": {**c2, "min_required_lpips": float(control2_min_lpips), "passed": c2_pass},
    }


def compute_oracle_distance_map_b(
    img_a: np.ndarray, img_b: np.ndarray, img_c: np.ndarray
) -> Dict[str, Any]:
    """Peta jarak GT `B` relatif terhadap `A` dan `C` (ORACLE_DIAGNOSTIC_ONLY)."""
    fa = img_a.astype(np.float32)
    fb = img_b.astype(np.float32)
    fc = img_c.astype(np.float32)
    da = np.mean(np.abs(fb - fa), axis=2)
    dc = np.mean(np.abs(fb - fc), axis=2)
    active = (da + dc) > 6.0
    if int(active.sum()) < 16:
        rel = np.full(da.shape, 0.5, dtype=np.float32)
    else:
        rel = da / np.maximum(da + dc, 1e-6)
    vals = rel[active] if int(active.sum()) >= 16 else rel.reshape(-1)
    q10, q50, q90 = np.quantile(vals, [0.10, 0.50, 0.90])
    near_mid_frac = float(np.mean(np.abs(vals - 0.5) <= 0.15))
    return {
        "label": ORACLE_DIAGNOSTIC_LABEL,
        "allowed_for_official_ranking": False,
        "active_px_frac": float(np.mean(active)),
        "rel_pos_q10": float(q10),
        "rel_pos_q50": float(q50),
        "rel_pos_q90": float(q90),
        "near_midpoint_px_frac": near_mid_frac,
    }


def compute_oracle_best_of_t(
    infer_fn: Callable[[np.ndarray, np.ndarray, float], np.ndarray],
    img_a: np.ndarray,
    gt_b: np.ndarray,
    img_c: np.ndarray,
    lpips_fn: Callable[[np.ndarray, np.ndarray], float],
    official_lpips: float,
    t_grid: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
) -> Dict[str, Any]:
    """Sweep oracle `t` terhadap GT `B` (ORACLE_DIAGNOSTIC_ONLY; dilarang untuk ranking resmi)."""
    best_t = 0.5
    best_lpips = float("inf")
    best_psnr = -float("inf")
    for t_val in t_grid:
        pred = infer_fn(img_a, img_c, float(t_val))
        lv = float(lpips_fn(pred, gt_b))
        if lv < best_lpips:
            best_lpips = lv
            best_t = float(t_val)
            best_psnr = compute_psnr_u8(pred, gt_b)
    return {
        "label": ORACLE_DIAGNOSTIC_LABEL,
        "allowed_for_official_ranking": False,
        "best_t": float(best_t),
        "best_of_t_lpips": float(best_lpips),
        "best_of_t_psnr": float(best_psnr),
        "timing_gap_lpips": float(official_lpips - best_lpips),
    }


# ---------------------------------------------------------------------------
# Bagian 2D: Orkestrator `run_eval` (Resmi + Diagnostik Terpisah + Blind A/B)
# ---------------------------------------------------------------------------


def _count_by(rows: Sequence[Mapping[str, Any]], key: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for r in rows:
        v = str(r.get(key, ""))
        out[v] = out.get(v, 0) + 1
    return dict(sorted(out.items()))


def _mean_finite(vals: Sequence[float]) -> float:
    arr = [float(v) for v in vals if math.isfinite(float(v))]
    return float(np.mean(arr)) if arr else float("nan")


def _select_stratified_oracle_ids(
    triplet_meta: Sequence[Mapping[str, Any]],
    max_triplets: int,
    seed: int,
) -> frozenset[str]:
    if int(max_triplets) <= 0 or int(max_triplets) >= len(triplet_meta):
        return frozenset(str(m["triplet_id"]) for m in triplet_meta)
    buckets: Dict[Tuple[str, str], List[str]] = {}
    for m in triplet_meta:
        k = (str(m["Series_Group_ID"]), str(m["motion_stratum"]))
        buckets.setdefault(k, []).append(str(m["triplet_id"]))
    for k in buckets:
        buckets[k].sort(key=lambda tid: sha256_bytes(f"{seed}|oracle_sub|{tid}".encode("utf-8")))
    keys = sorted(buckets.keys())
    picked: List[str] = []
    progressed = True
    while len(picked) < int(max_triplets) and progressed:
        progressed = False
        for k in keys:
            if len(picked) >= int(max_triplets):
                break
            if buckets[k]:
                picked.append(buckets[k].pop(0))
                progressed = True
    return frozenset(picked)


def _infer_multi_t_bucket(row: Mapping[str, Any], t_off: float, *, strict: bool = False) -> str:
    """
    Klasifikasi ketat bucket multi-`t` (`3x`, `4x_non_midpoint`, `4x_midpoint`, atau `2x`):
    - Memakai **slot nominal (`t_num`)** untuk `4x_midpoint` (`t_num == 2`) vs
      `4x_non_midpoint` (`t_num ∈ {1, 3}`) sambil mempertahankan `t` aktual dari PTS
      (sehingga held-frame tak merata `(0, 3, 7) -> t=3/7` dengan `t_num=2` tetap sah).
    - Tidak pernah memakai fallback `abs(t_off - 0.5) > 0.02 -> '3x'` (`step=2, t=0.4` tetap `'2x'`).
    - Pada `strict=True`, menolak faktor/slot non-integer (`multi_t_factor="oops"`) maupun
      metadata indeks `(idx_A, idx_B, idx_C)` yang hilang/tidak valid pada baris multi-`t`.
    """
    explicit = str(row.get("multi_t_bucket", "")).strip()
    fac_mt_raw = row.get("multi_t_factor")
    step_raw = row.get("step")
    t_num_raw = row.get("t_num")

    def _parse_int_opt(v: Any, field_name: str) -> int:
        if v is None or str(v).strip() == "":
            return 0
        try:
            return int(v)
        except (TypeError, ValueError) as exc:
            if strict:
                raise ValueError(
                    f"{field_name} bukan integer valid pada {row.get('triplet_id')!r}: {v!r}"
                ) from exc
            return 0

    fac_mt = _parse_int_opt(fac_mt_raw, "multi_t_factor")
    step_val = _parse_int_opt(step_raw, "step")
    t_num = _parse_int_opt(t_num_raw, "t_num")
    if strict:
        if fac_mt_raw is not None and str(fac_mt_raw).strip() != "" and fac_mt not in {1, 2, 3, 4}:
            raise ValueError(f"multi_t_factor tidak valid ({fac_mt}) pada {row.get('triplet_id')!r}")
        if step_raw is not None and str(step_raw).strip() != "" and step_val < 1:
            raise ValueError(f"step tidak valid ({step_val}) pada {row.get('triplet_id')!r}")
    if fac_mt > 0 and step_val > 0 and fac_mt != step_val:
        raise ValueError(f"Inkonsistensi multi_t_factor={fac_mt} vs step={step_val} pada {row.get('triplet_id')!r}")
    fac = fac_mt or step_val

    has_all_idx = all(k in row and str(row[k]).strip() != "" for k in ("idx_A", "idx_B", "idx_C"))
    span: Optional[int] = None
    if has_all_idx:
        try:
            ia, ib, ic = int(row["idx_A"]), int(row["idx_B"]), int(row["idx_C"])
        except (TypeError, ValueError) as exc:
            if strict:
                raise ValueError(f"Indeks (idx_A, idx_B, idx_C) non-integer pada {row.get('triplet_id')!r}") from exc
            ia = ib = ic = -1
        if ia >= 0 and ia < ib < ic:
            span = ic - ia
        elif strict:
            raise ValueError(f"Indeks triplet tidak valid ({ia}, {ib}, {ic}) pada {row.get('triplet_id')!r}")
    elif strict and (fac >= 3 or explicit in MULTI_T_REQUIRED_BUCKETS):
        raise ValueError(
            f"Metadata indeks (idx_A, idx_B, idx_C) hilang pada baris multi-t {row.get('triplet_id')!r}"
        )

    if fac in {1, 2} or (fac == 0 and span is not None and span <= 2):
        if explicit in MULTI_T_REQUIRED_BUCKETS:
            raise ValueError(
                f"Inkonsistensi multi_t_bucket={explicit!r} pada step/factor={fac}, span={span} "
                f"(triplet {row.get('triplet_id')!r})."
            )
        return "2x"

    if explicit in MULTI_T_REQUIRED_BUCKETS:
        if explicit == "3x":
            if fac > 0 and fac != 3:
                raise ValueError(f"multi_t_bucket='3x' tidak cocok dengan factor/step={fac}")
            if span is not None and span < 3:
                raise ValueError(f"multi_t_bucket='3x' tidak cocok dengan span indeks={span}")
            if t_num > 0 and t_num not in {1, 2}:
                raise ValueError(f"multi_t_bucket='3x' tidak cocok dengan t_num={t_num}")
        elif explicit in {"4x_non_midpoint", "4x_midpoint"}:
            if fac > 0 and fac != 4:
                raise ValueError(f"multi_t_bucket={explicit!r} tidak cocok dengan factor/step={fac}")
            if span is not None and span < 4:
                raise ValueError(f"multi_t_bucket={explicit!r} tidak cocok dengan span indeks={span}")
            if t_num > 0:
                if explicit == "4x_midpoint" and t_num != 2:
                    raise ValueError(f"multi_t_bucket='4x_midpoint' tidak cocok dengan slot nominal t_num={t_num}")
                if explicit == "4x_non_midpoint" and t_num not in {1, 3}:
                    raise ValueError(f"multi_t_bucket='4x_non_midpoint' tidak cocok dengan slot nominal t_num={t_num}")
            elif strict:
                raise ValueError(
                    f"Slot nominal t_num wajib ada untuk validasi ketat {explicit!r} pada {row.get('triplet_id')!r}"
                )
        return explicit

    if strict and explicit and explicit != "2x":
        raise ValueError(f"multi_t_bucket tak dikenal: {explicit!r}")

    if fac == 4:
        if span is not None and span < 4:
            raise ValueError(f"factor/step=4 tidak cocok dengan span indeks={span}")
        if t_num == 2:
            return "4x_midpoint"
        if t_num in {1, 3}:
            return "4x_non_midpoint"
        if t_num > 0:
            raise ValueError(f"t_num={t_num} tidak valid untuk factor=4")
        if strict:
            raise ValueError(
                f"Baris 4x tanpa t_num maupun multi_t_bucket nominal ditolak di mode strict "
                f"(triplet {row.get('triplet_id')!r})."
            )
        return "4x_midpoint" if abs(float(t_off) - 0.5) <= 0.05 else "4x_non_midpoint"
    if fac == 3:
        if span is not None and span < 3:
            raise ValueError(f"factor/step=3 tidak cocok dengan span indeks={span}")
        if t_num > 0 and t_num not in {1, 2}:
            raise ValueError(f"t_num={t_num} tidak valid untuk factor=3")
        return "3x"
    return "2x"


def run_eval(
    val_manifest_csv: Path,
    frame_root: Path,
    out_dir: Path,
    models: Optional[Mapping[str, Callable[[np.ndarray, np.ndarray, float], np.ndarray]]] = None,
    *,
    model_loaders: Optional[Mapping[str, Callable[[], Callable[[np.ndarray, np.ndarray, float], np.ndarray]]]] = None,
    data_root: Path = DEFAULT_DATA_ROOT,
    candidate_name: str = "candidate",
    pretrained_name: str = "pretrained",
    best_ft_b0_name: str = "best_ft_b0",
    frozen_midpoint_json: Optional[Path] = None,
    rebuild_frozen_midpoint: bool = False,
    overwrite: bool = False,
    alpha_root: Optional[Path] = None,
    lpips_fn: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
    pts_cache: Optional[Mapping[str, float]] = None,
    pts_probe_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    multi_t_manifest_csv: Optional[Path] = None,
    multi_t_frame_root: Optional[Path] = None,
    multi_t_max_clips: int = 12,
    auto_build_multi_t: bool = False,
    blind_ab_key_path: Optional[Path] = None,
    ab_count: int = DEFAULT_BLIND_AB_COUNT,
    ab_format: str = "png",
    ab_max_frames: int = DEFAULT_AB_MAX_FRAMES,
    ab_video_frame_iter_fn: Optional[Callable[..., Iterator[np.ndarray]]] = None,
    blind_ab_max_units: Optional[int] = None,
    oracle_max_triplets: int = 40,
    seed: int = 20261212,
    device: str = "cpu",
    dry_run_mock: bool = False,
    run_oracle_diagnostics: bool = True,
    allowed_val_groups: Sequence[str] = VAL_SERIES_GROUPS,
) -> Dict[str, Any]:
    """
    Jalankan evaluasi Resmi dan Diagnostik secara terpisah tegas dengan **streaming
    per triplet** (anti-OOM untuk 890 frame `1080p` x 3 model).
    - Mendukung `model_loaders` sekuensial (1 model aktif pada satu waktu di CUDA)
      dan mengukur `peak_vram_mib` murni **sebelum** bobot LPIPS dimuat ke CUDA
      (`None` di CPU, tidak pernah `0.0` palsu).
    - Mode resmi (`dry_run_mock=False`):
      * Menolak model mock/placeholder & mewajibkan LPIPS-VGG nyata.
      * Mewajibkan Blind A/B `ab_count >= 40`, `>= 40` klip unik, dan ketiga arm
        (`candidate`, `pretrained`, `best_ft_b0`) hadir.
      * Memverifikasi PTS/CFR Val (fail-closed bila VFR tanpa PTS / metadata hilang).
      * Mewajibkan subset GT `3x` DAN `4x` non-kosong serta mencakup seluruh seri Val.
      * Mengikat `frozen_val_near_midpoint_subset.json` ke `val_manifest_sha256` & set ID.
    - Mode dry-run (`dry_run_mock=True`): menandai laporan dengan
      `mode="DRY_RUN_MOCK_NOT_OFFICIAL"` dan `official_valid=False`.
    """
    assert_not_frozen_output(data_root, out_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if model_loaders is None:
        if not models:
            raise ValueError("Salah satu dari `models` atau `model_loaders` wajib diberikan")
        resolved_loaders: Dict[str, Callable[[], Callable[[np.ndarray, np.ndarray, float], np.ndarray]]] = {
            k: (lambda fn=v: fn) for k, v in models.items()
        }
        ephemeral_models = False
    else:
        resolved_loaders = dict(model_loaders)
        ephemeral_models = True

    model_names = list(resolved_loaders.keys())
    if not dry_run_mock and models is not None:
        for m_name, fn in models.items():
            if getattr(fn, "_is_mock", False):
                raise ValueError(
                    f"Model mock/placeholder ({m_name!r}) dilarang pada mode {OFFICIAL_EVAL_MODE}; "
                    "gunakan checkpoint IFNet_HDv3 nyata atau aktifkan `--dry-run-mock`."
                )

    eff_ab_count = int(blind_ab_max_units) if blind_ab_max_units is not None else int(ab_count)
    want_blind_ab = all(k in resolved_loaders for k in (candidate_name, pretrained_name, best_ft_b0_name))
    if not dry_run_mock:
        if not want_blind_ab:
            missing_arms = [k for k in (candidate_name, pretrained_name, best_ft_b0_name) if k not in resolved_loaders]
            raise ValueError(
                f"Mode {OFFICIAL_EVAL_MODE} mewajibkan ketiga arm Blind A/B ({candidate_name}, "
                f"{pretrained_name}, {best_ft_b0_name}); hilang: {missing_arms}."
            )
        if eff_ab_count < DEFAULT_BLIND_AB_COUNT:
            raise ValueError(
                f"Mode {OFFICIAL_EVAL_MODE} mewajibkan --ab-count >= {DEFAULT_BLIND_AB_COUNT}, "
                f"diterima: {eff_ab_count}."
            )
        if ab_format != "video":
            raise ValueError(
                f"Mode {OFFICIAL_EVAL_MODE} mewajibkan --ab-format video (klip utuh kontigu + metrik flicker); "
                f"diterima: {ab_format!r}. Gunakan `--dry-run-mock` untuk `--ab-format png`."
            )

    val_manifest_sha = sha256_file(val_manifest_csv)
    val_rows = load_manifest_csv(val_manifest_csv)
    assert_val_only_rows(val_rows, allowed_val_groups=allowed_val_groups)

    # 0. Preflight identitas aset seluruh baris Val SEBELUM I/O gambar atau penulisan mid_out (#517)
    if not dry_run_mock:
        for r in val_rows:
            tid = str(r["triplet_id"]).strip()
            cid = str(r.get("clip_id", "")).strip()
            ser = str(r["Series_Group_ID"]).strip()
            vp_raw = str(r.get("video_path", "")).strip()
            if not vp_raw:
                raise ValueError(
                    f"Mode {OFFICIAL_EVAL_MODE} mewajibkan video_path kanonis pada setiap baris Val "
                    f"(kosong pada triplet {tid!r})."
                )
            validate_val_asset_identity(
                data_root,
                vp_raw,
                series_group_id=ser,
                clip_id=cid,
                strict=True,
                allowed_val_groups=allowed_val_groups,
                is_video=True,
            )
            for rel_k, role in (("rel_A", "A"), ("rel_B", "B"), ("rel_C", "C")):
                validate_val_asset_identity(
                    frame_root,
                    r[rel_k],
                    series_group_id=ser,
                    clip_id=cid,
                    triplet_id=tid,
                    role=role,
                    strict=True,
                    allowed_val_groups=allowed_val_groups,
                    is_video=False,
                    extra_allowed_roots=(data_root,),
                )

    strata = assign_motion_strata(val_rows)
    all_val_tids = [str(r["triplet_id"]) for r in val_rows]

    # 1. Subset near_midpoint Val beku (terikat val_manifest_sha256 & set ID; --overwrite dilarang menimpa!)
    mid_out = (
        Path(frozen_midpoint_json)
        if frozen_midpoint_json is not None
        else (out_dir / "frozen_val_near_midpoint_subset.json")
    )
    if mid_out.exists():
        if rebuild_frozen_midpoint:
            mid_payload = build_frozen_midpoint_subset(
                val_rows,
                frame_root,
                out_json=mid_out,
                data_root=data_root,
                val_manifest_sha256=val_manifest_sha,
                overwrite=True,
                allowed_val_groups=allowed_val_groups,
            )
        else:
            mid_payload = verify_frozen_midpoint_subset(
                mid_out,
                expected_val_manifest_sha256=val_manifest_sha,
                expected_triplet_ids=all_val_tids,
            )
    else:
        mid_payload = build_frozen_midpoint_subset(
            val_rows,
            frame_root,
            out_json=mid_out,
            data_root=data_root,
            val_manifest_sha256=val_manifest_sha,
            overwrite=False,
            allowed_val_groups=allowed_val_groups,
        )
    near_mid_set = frozenset(mid_payload["near_midpoint_ids"])

    # 1a. Verifikasi PTS/CFR seluruh klip Val pada OFFICIAL_EVAL (#502: wajib cross-check t_pts/pts_cache!)
    clip_pts_info: Optional[Dict[str, Dict[str, Any]]] = None
    if not dry_run_mock:
        prober = pts_probe_fn if pts_probe_fn is not None else probe_video_presentation_pts_ffprobe
        clip_pts_info = {}
        for r in val_rows:
            cid = str(r.get("clip_id", "")).strip()
            ser = str(r.get("Series_Group_ID", "")).strip()
            if not cid or cid in clip_pts_info:
                continue
            vp_raw = str(r.get("video_path", "")).strip()
            if not vp_raw:
                continue
            vp = validate_val_asset_identity(
                data_root,
                vp_raw,
                series_group_id=ser,
                clip_id=cid,
                strict=True,
                allowed_val_groups=allowed_val_groups,
                is_video=True,
            )
            if vp.exists() or pts_probe_fn is not None:
                clip_pts_info[cid] = prober(vp)

    def _compute_source_videos_fingerprint() -> List[Dict[str, Any]]:
        chosen_fp = select_stratified_val_clips(
            val_rows,
            max_clips=multi_t_max_clips,
            seed=seed,
            data_root=data_root,
            require_existing_video=False,
        )
        out_fp: List[Dict[str, Any]] = []
        for r in chosen_fp:
            vp = Path(r["_resolved_video_path"])
            st = vp.stat() if vp.exists() else None
            out_fp.append(
                {
                    "clip_id": str(r.get("clip_id", "")),
                    "Series_Group_ID": str(r.get("Series_Group_ID", "")),
                    "size": int(st.st_size) if st is not None else -1,
                    "mtime_ns": int(st.st_mtime_ns) if st is not None else -1,
                }
            )
        return out_fp

    def _compute_gt_png_manifest_sha256(csv_p: Path, root_p: Path) -> Optional[str]:
        rows_chk = load_manifest_csv(csv_p)
        rels: set[str] = set()
        for r in rows_chk:
            for col in ("rel_A", "rel_B", "rel_C"):
                rv = str(r.get(col, "")).strip()
                if rv:
                    rels.add(rv)
        lines: List[str] = []
        for rv in sorted(rels):
            fp = resolve_safe_relpath(root_p, rv)
            if not fp.exists():
                return None
            lines.append(f"{rv}|{sha256_file(fp)}")
        return sha256_bytes("\n".join(lines).encode("utf-8"))

    # 1b. Sumber GT 3x/4x multi-t (dari --multi-t-manifest atau auto-build terstratifikasi 3 seri Val)
    resolved_multi_t_csv = Path(multi_t_manifest_csv) if multi_t_manifest_csv is not None else None
    if resolved_multi_t_csv is None and auto_build_multi_t:
        has_video_col = any(str(r.get("video_path", "")).strip() != "" for r in val_rows)
        if has_video_col:
            mt_dir = out_dir / "multi_t_3x4x_gt"
            mt_csv = mt_dir / "multi_t_3x4x_gt_manifest.csv"
            mt_meta_path = mt_dir / "multi_t_3x4x_gt_meta.json"
            src_vid_fp = _compute_source_videos_fingerprint()
            expected_mt_meta = {
                "val_manifest_sha256": val_manifest_sha,
                "seed": int(seed),
                "multi_t_max_clips": int(multi_t_max_clips),
                "allowed_val_groups": list(allowed_val_groups),
                "source_videos_fingerprint": src_vid_fp,
            }
            cache_valid = False
            if mt_csv.exists() and mt_meta_path.exists() and not overwrite:
                try:
                    cached_meta = json.loads(mt_meta_path.read_text(encoding="utf-8"))
                    png_sha = _compute_gt_png_manifest_sha256(mt_csv, mt_dir)
                    cache_valid = (
                        png_sha is not None
                        and all(cached_meta.get(k) == v for k, v in expected_mt_meta.items())
                        and cached_meta.get("manifest_sha256") == sha256_file(mt_csv)
                        and cached_meta.get("gt_png_manifest_sha256") == png_sha
                    )
                except Exception:
                    cache_valid = False
            if cache_valid:
                resolved_multi_t_csv = mt_csv
            else:
                resolved_multi_t_csv = build_multi_t_3x4x_gt_from_val_videos(
                    val_rows,
                    mt_dir,
                    data_root=data_root,
                    max_clips=multi_t_max_clips,
                    seed=seed,
                    allowed_val_groups=allowed_val_groups,
                    pts_probe_fn=pts_probe_fn,
                )
                png_sha_new = _compute_gt_png_manifest_sha256(resolved_multi_t_csv, mt_dir)
                _write_json_atomic(
                    mt_meta_path,
                    {
                        **expected_mt_meta,
                        "manifest_sha256": sha256_file(resolved_multi_t_csv),
                        "gt_png_manifest_sha256": png_sha_new,
                    },
                )

    official_val_clip_series = {
        (str(r.get("clip_id", "")).strip(), str(r["Series_Group_ID"]).strip())
        for r in val_rows
        if str(r.get("clip_id", "")).strip()
    }
    extra_multi_t_meta: List[Dict[str, Any]] = []
    if resolved_multi_t_csv is not None and resolved_multi_t_csv.exists():
        if not dry_run_mock:
            resolve_contained_path(data_root, resolved_multi_t_csv, extra_allowed_roots=(out_dir,))
        mt_rows = load_manifest_csv(resolved_multi_t_csv)
        if mt_rows:
            assert_val_only_rows(mt_rows, allowed_val_groups=allowed_val_groups)
            if not dry_run_mock and official_val_clip_series:
                bad_mt = [
                    f"{r.get('triplet_id')}({r.get('clip_id')},{r.get('Series_Group_ID')})"
                    for r in mt_rows
                    if (str(r.get("clip_id", "")).strip(), str(r["Series_Group_ID"]).strip())
                    not in official_val_clip_series
                ]
                if bad_mt:
                    raise ValueError(
                        f"Manifest multi-t eksternal memuat clip_id/Series_Group_ID di luar manifest Val resmi: "
                        f"{', '.join(bad_mt[:5])}"
                    )
            mt_root = Path(multi_t_frame_root) if multi_t_frame_root is not None else resolved_multi_t_csv.parent
            if not dry_run_mock:
                resolve_contained_path(data_root, mt_root, extra_allowed_roots=(out_dir,))
            for r in mt_rows:
                t_off, t_src = resolve_official_timestep_with_source(
                    r, pts_cache=pts_cache, strict=(not dry_run_mock), clip_pts_info=clip_pts_info
                )
                bucket = _infer_multi_t_bucket(r, t_off, strict=(not dry_run_mock))
                mt_ser = str(r["Series_Group_ID"]).strip()
                mt_cid = str(r.get("clip_id", "")).strip()
                p_a = resolve_safe_relpath(mt_root, r["rel_A"])
                p_b = resolve_safe_relpath(mt_root, r["rel_B"])
                p_c = resolve_safe_relpath(mt_root, r["rel_C"])
                if not dry_run_mock:
                    mt_tid = str(r["triplet_id"]).strip()
                    for rel_k, role in (("rel_A", "A"), ("rel_B", "B"), ("rel_C", "C")):
                        validate_val_asset_identity(
                            mt_root,
                            r[rel_k],
                            series_group_id=mt_ser,
                            clip_id=mt_cid,
                            triplet_id=mt_tid,
                            role=role,
                            strict=True,
                            allowed_val_groups=allowed_val_groups,
                            is_video=False,
                            extra_allowed_roots=(data_root, out_dir),
                        )
                extra_multi_t_meta.append(
                    {
                        "triplet_id": str(r["triplet_id"]),
                        "clip_id": mt_cid,
                        "Series_Group_ID": mt_ser,
                        "t_official": t_off,
                        "t_source": t_src,
                        "multi_t_bucket": bucket,
                        "path_A": p_a,
                        "path_B": p_b,
                        "path_C": p_c,
                    }
                )

    # 2. Metadata ringan per triplet (0 array gambar disimpan di RAM!)
    triplet_meta: List[Dict[str, Any]] = []
    for row, st in zip(val_rows, strata):
        tid = str(row["triplet_id"])
        cid = str(row.get("clip_id", "")).strip()
        ser = str(row["Series_Group_ID"]).strip()
        t_off, t_src = resolve_official_timestep_with_source(
            row, pts_cache=pts_cache, strict=(not dry_run_mock), clip_pts_info=clip_pts_info
        )
        vp_raw = str(row.get("video_path", "")).strip()
        vp_resolved = (
            validate_val_asset_identity(
                data_root,
                vp_raw,
                series_group_id=ser,
                clip_id=cid,
                strict=(not dry_run_mock),
                allowed_val_groups=allowed_val_groups,
                is_video=True,
            )
            if vp_raw
            else None
        )
        p_a = resolve_safe_relpath(frame_root, row["rel_A"])
        p_b = resolve_safe_relpath(frame_root, row["rel_B"])
        p_c = resolve_safe_relpath(frame_root, row["rel_C"])
        if not dry_run_mock:
            for rel_k, role in (("rel_A", "A"), ("rel_B", "B"), ("rel_C", "C")):
                validate_val_asset_identity(
                    frame_root,
                    row[rel_k],
                    series_group_id=ser,
                    clip_id=cid,
                    triplet_id=tid,
                    role=role,
                    strict=True,
                    allowed_val_groups=allowed_val_groups,
                    is_video=False,
                    extra_allowed_roots=(data_root,),
                )
        bucket = _infer_multi_t_bucket(row, t_off, strict=(not dry_run_mock))
        triplet_meta.append(
            {
                "triplet_id": tid,
                "clip_id": cid,
                "Series_Group_ID": ser,
                "motion_stratum": st,
                "t_official": t_off,
                "t_source": t_src,
                "is_near_midpoint": tid in near_mid_set,
                "is_multi_t_3x4x": bucket in MULTI_T_REQUIRED_BUCKETS,
                "multi_t_bucket": bucket,
                "video_path": vp_resolved,
                "frame_width": int(row.get("frame_width") or 1920),
                "frame_height": int(row.get("frame_height") or 1080),
                "color_range": str(row.get("color_range", "tv")),
                "path_A": p_a,
                "path_B": p_b,
                "path_C": p_c,
                "path_alpha_B": (
                    resolve_safe_relpath(alpha_root, row["rel_alpha_B"])
                    if (alpha_root is not None and row.get("rel_alpha_B"))
                    else None
                ),
            }
        )

    # Validasi cakupan matriks penuh GT 3x/4x: allowed_val_groups x {3x, 4x_non_midpoint, 4x_midpoint} (#493)
    mt_source_items = (
        extra_multi_t_meta
        if extra_multi_t_meta
        else [m for m in triplet_meta if m["is_multi_t_3x4x"]]
    )
    mt_clips_by_series: Dict[str, set[str]] = {}
    mt_samples_by_series: Dict[str, int] = {}
    mt_samples_by_bucket: Dict[str, int] = {bk: 0 for bk in MULTI_T_REQUIRED_BUCKETS}
    series_by_bucket: Dict[str, Dict[str, int]] = {
        ser: {bk: 0 for bk in MULTI_T_REQUIRED_BUCKETS} for ser in sorted(allowed_val_groups)
    }
    for m in mt_source_items:
        ser = str(m["Series_Group_ID"])
        cid = str(m["clip_id"]) or str(m["triplet_id"])
        mt_clips_by_series.setdefault(ser, set()).add(cid)
        mt_samples_by_series[ser] = mt_samples_by_series.get(ser, 0) + 1
        bk = str(m["multi_t_bucket"])
        if bk in mt_samples_by_bucket:
            mt_samples_by_bucket[bk] += 1
            series_by_bucket.setdefault(ser, {b: 0 for b in MULTI_T_REQUIRED_BUCKETS})[bk] += 1
    mt_coverage = {
        "clips_by_series": {k: len(v) for k, v in sorted(mt_clips_by_series.items())},
        "samples_by_series": dict(sorted(mt_samples_by_series.items())),
        "samples_by_factor": {
            "3x": mt_samples_by_bucket["3x"],
            "4x_non_midpoint": mt_samples_by_bucket["4x_non_midpoint"],
            "4x_midpoint": mt_samples_by_bucket["4x_midpoint"],
            "4x_all": mt_samples_by_bucket["4x_non_midpoint"] + mt_samples_by_bucket["4x_midpoint"],
        },
        "series_by_bucket": dict(sorted(series_by_bucket.items())),
    }
    if not dry_run_mock:
        missing_cells = [
            f"{ser}:{bk}"
            for ser in allowed_val_groups
            for bk in MULTI_T_REQUIRED_BUCKETS
            if series_by_bucket.get(ser, {}).get(bk, 0) <= 0
        ]
        if missing_cells:
            raise ValueError(
                f"Mode {OFFICIAL_EVAL_MODE} mewajibkan setiap sel matriks seri x bucket "
                f"({list(allowed_val_groups)} x {list(MULTI_T_REQUIRED_BUCKETS)}) > 0; "
                f"sel kosong: {missing_cells}."
            )

    selected_ab_ids = (
        select_blind_ab_units(
            triplet_meta,
            ab_count=eff_ab_count,
            seed=seed,
            require_min_unique_clips=(not dry_run_mock),
        )
        if want_blind_ab
        else []
    )
    selected_ab_set = frozenset(selected_ab_ids)
    meta_by_tid = {m["triplet_id"]: m for m in triplet_meta}
    use_full_clip_ab_video = False
    ab_clip_pts_cache: Dict[str, Dict[str, Any]] = {}
    if want_blind_ab and selected_ab_ids and ab_format == "video":
        missing_video_units = [
            tid
            for tid in selected_ab_ids
            if meta_by_tid[tid]["video_path"] is None
            or (ab_video_frame_iter_fn is None and not Path(meta_by_tid[tid]["video_path"]).exists())
        ]
        if not dry_run_mock and missing_video_units:
            raise ValueError(
                f"Mode {OFFICIAL_EVAL_MODE} dengan --ab-format video mewajibkan video_path nyata untuk seluruh "
                f"unit Blind A/B (ping-pong 1 triplet dilarang); hilang pada {len(missing_video_units)} unit: "
                f"{missing_video_units[:5]}."
            )
        use_full_clip_ab_video = len(missing_video_units) == 0
        if use_full_clip_ab_video:
            ab_prober = pts_probe_fn if pts_probe_fn is not None else probe_video_presentation_pts_ffprobe
            for tid in selected_ab_ids:
                m_ab = meta_by_tid[tid]
                cid = m_ab["clip_id"]
                vp = Path(m_ab["video_path"])
                if clip_pts_info is not None and cid in clip_pts_info:
                    ab_clip_pts_cache[tid] = dict(clip_pts_info[cid])
                else:
                    ab_clip_pts_cache[tid] = ab_prober(vp, max_frames=int(ab_max_frames))

    oracle_id_set = (
        _select_stratified_oracle_ids(triplet_meta, oracle_max_triplets, seed)
        if run_oracle_diagnostics
        else frozenset()
    )

    # 2b. Ukur peak_vram_mib MURNI per model di CUDA SEBELUM bobot LPIPS dimuat ke CUDA (Veren #6)
    pure_model_vram: Dict[str, Optional[float]] = {m: None for m in model_names}
    if str(device).lower().startswith("cuda") and triplet_meta:
        sample_a = load_rgb_u8(triplet_meta[0]["path_A"])
        sample_c = load_rgb_u8(triplet_meta[0]["path_C"])
        sample_t = triplet_meta[0]["t_official"]
        for model_name in model_names:
            _release_cuda_cache(device)
            cuda_ok = _reset_cuda_peak_memory(device)
            probe_fn = resolved_loaders[model_name]()
            try:
                _ = probe_fn(sample_a, sample_c, sample_t)
                pure_model_vram[model_name] = _read_cuda_peak_vram_mib(device, cuda_ok)
            finally:
                if ephemeral_models:
                    del probe_fn
                _release_cuda_cache(device)
        del sample_a, sample_c

    # Baru muat LPIPS setelah pengukuran VRAM model murni selesai
    if lpips_fn is not None:
        scorer_lpips = lpips_fn
        lpips_backend = "custom_callable"
    elif dry_run_mock:
        scorer_lpips = default_proxy_lpips_u8
        lpips_backend = "proxy_cpu_mock"
    else:
        scorer_lpips = build_torch_lpips_fn(device=device)
        lpips_backend = "torch_lpips_vgg"

    # 3. Streaming evaluasi per model & per triplet (1 model + 1 triplet aktif pada satu waktu)
    official_per_triplet: List[Dict[str, Any]] = []
    official_summaries: Dict[str, Dict[str, Any]] = {}
    latency_by_model: Dict[str, List[float]] = {m: [] for m in model_names}

    controls: Optional[Dict[str, Any]] = validate_post_align_controls(scorer_lpips) if run_oracle_diagnostics else None
    distance_maps: Dict[str, Dict[str, Any]] = {}
    per_model_diag: Dict[str, Any] = {}

    ab_stage_ctx = tempfile.TemporaryDirectory(prefix="_ab_stage_", dir=str(out_dir)) if want_blind_ab else None
    try:
        ab_stage_dir = Path(ab_stage_ctx.name) if ab_stage_ctx is not None else None
        ab_pred_paths: Dict[str, Dict[str, Path]] = {m: {} for m in model_names}
        ab_context_paths: Dict[str, Tuple[Path, Path]] = {}

        for m_idx, model_name in enumerate(model_names):
            infer_fn = resolved_loaders[model_name]()
            if not dry_run_mock and getattr(infer_fn, "_is_mock", False):
                raise ValueError(
                    f"Model mock/placeholder ({model_name!r}) dilarang pada mode {OFFICIAL_EVAL_MODE}; "
                    "gunakan checkpoint IFNet_HDv3 nyata atau aktifkan `--dry-run-mock`."
                )

            m_rows: List[Dict[str, Any]] = []
            mt_eval_rows: List[Dict[str, Any]] = []
            flicker_rows: List[Dict[str, Any]] = []
            best_t_rows: List[Dict[str, Any]] = []
            post_align_rows: List[Dict[str, Any]] = []
            peak_vram_mib: Optional[float] = pure_model_vram.get(model_name)

            try:
                for meta in triplet_meta:
                    tid = meta["triplet_id"]
                    img_a = load_rgb_u8(meta["path_A"])
                    img_b = load_rgb_u8(meta["path_B"])
                    img_c = load_rgb_u8(meta["path_C"])
                    alpha_b = load_gray_f32(meta["path_alpha_B"]) if meta["path_alpha_B"] is not None else None

                    t0 = time.perf_counter()
                    pred = infer_fn(img_a, img_c, meta["t_official"])
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    latency_by_model[model_name].append(dt_ms)
                    pred_u8 = np.clip(pred, 0, 255).astype(np.uint8)

                    # Simpan ke disk sementara HANYA untuk subset Blind A/B yang terpilih (anti-OOM)
                    if (
                        want_blind_ab
                        and ab_stage_dir is not None
                        and tid in selected_ab_set
                        and not use_full_clip_ab_video
                    ):
                        stage_p = ab_stage_dir / model_name / f"{tid}.png"
                        save_rgb_u8(pred_u8, stage_p)
                        ab_pred_paths[model_name][tid] = stage_p
                        if tid not in ab_context_paths:
                            ab_context_paths[tid] = (meta["path_A"], meta["path_C"])

                    psnr = compute_psnr_u8(pred_u8, img_b)
                    lpips_v = float(scorer_lpips(pred_u8, img_b))
                    edge_v = compute_sobel_edge_error(pred_u8, img_b)
                    halo = compute_halo_ring_error(pred_u8, img_b, alpha_f01=alpha_b)
                    rec = {
                        "model": model_name,
                        "triplet_id": tid,
                        "clip_id": meta["clip_id"],
                        "Series_Group_ID": meta["Series_Group_ID"],
                        "motion_stratum": meta["motion_stratum"],
                        "t_official": meta["t_official"],
                        "t_source": meta["t_source"],
                        "is_near_midpoint": meta["is_near_midpoint"],
                        "is_multi_t_3x4x": meta["is_multi_t_3x4x"],
                        "multi_t_bucket": meta["multi_t_bucket"],
                        "psnr": psnr,
                        "lpips": lpips_v,
                        "edge_err": edge_v,
                        "halo_ring_mae": halo["halo_ring_mae"],
                        "halo_excess_mae": halo["halo_excess_mae"],
                        "halo_mask_source": halo["halo_mask_source"],
                        "latency_ms": dt_ms,
                    }
                    m_rows.append(rec)
                    official_per_triplet.append(rec)

                    # Diagnostik ORACLE_DIAGNOSTIC_ONLY dipisah penuh dari skor/ranking resmi
                    if run_oracle_diagnostics and controls is not None and tid in oracle_id_set:
                        if m_idx == 0:
                            distance_maps[tid] = compute_oracle_distance_map_b(img_a, img_b, img_c)
                        best_t_rows.append(
                            {
                                "triplet_id": tid,
                                **compute_oracle_best_of_t(infer_fn, img_a, img_b, img_c, scorer_lpips, lpips_v),
                            }
                        )
                        if controls["controls_passed"]:
                            pa = compute_post_align_lpips(pred_u8, img_b, scorer_lpips)
                            post_align_rows.append({"triplet_id": tid, **pa})

                    del img_a, img_b, img_c, alpha_b, pred, pred_u8

                # Evaluasi streaming subset GT 3x/4x multi-t terpisah (bila tersedia)
                for mt in extra_multi_t_meta:
                    img_a = load_rgb_u8(mt["path_A"])
                    img_b = load_rgb_u8(mt["path_B"])
                    img_c = load_rgb_u8(mt["path_C"])
                    pred_u8 = np.clip(infer_fn(img_a, img_c, mt["t_official"]), 0, 255).astype(np.uint8)
                    halo = compute_halo_ring_error(pred_u8, img_b, alpha_f01=None)
                    mt_eval_rows.append(
                        {
                            "triplet_id": mt["triplet_id"],
                            "Series_Group_ID": mt["Series_Group_ID"],
                            "t_official": mt["t_official"],
                            "multi_t_bucket": mt["multi_t_bucket"],
                            "psnr": compute_psnr_u8(pred_u8, img_b),
                            "lpips": float(scorer_lpips(pred_u8, img_b)),
                            "edge_err": compute_sobel_edge_error(pred_u8, img_b),
                            "halo_ring_mae": halo["halo_ring_mae"],
                            "halo_excess_mae": halo["halo_excess_mae"],
                        }
                    )
                    del img_a, img_b, img_c, pred_u8

                # Render klip utuh kontigu Blind A/B (even->odd) + ukur flicker terkalibrasi GT (#494)
                if use_full_clip_ab_video and ab_stage_dir is not None:
                    frame_streamer = (
                        ab_video_frame_iter_fn
                        if ab_video_frame_iter_fn is not None
                        else iter_video_frames_ffmpeg_passthrough
                    )
                    for tid in selected_ab_ids:
                        m_ab = meta_by_tid[tid]
                        vp = Path(m_ab["video_path"])
                        pts_i = ab_clip_pts_cache.get(tid, {})
                        fps_val = float(pts_i.get("avg_frame_rate") or pts_i.get("r_frame_rate") or 24.0)
                        stage_mp4 = ab_stage_dir / model_name / f"{tid}.mp4"
                        flk = render_full_clip_even_to_odd_and_flicker(
                            infer_fn,
                            stage_mp4,
                            frame_streamer(
                                vp,
                                width=int(m_ab["frame_width"]),
                                height=int(m_ab["frame_height"]),
                                max_frames=int(ab_max_frames),
                                color_range=str(m_ab["color_range"]),
                            ),
                            frame_pts=pts_i.get("frame_pts"),
                            is_cfr=bool(pts_i.get("is_cfr", False)),
                            fps=fps_val,
                            strict=(not dry_run_mock),
                            max_frames=int(ab_max_frames),
                        )
                        ab_pred_paths[model_name][tid] = stage_mp4
                        flicker_rows.append({"triplet_id": tid, "clip_id": m_ab["clip_id"], **flk})
            finally:
                if ephemeral_models:
                    del infer_fn
                    _release_cuda_cache(device)

            def _agg(sub: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
                return {
                    "n": len(sub),
                    "psnr": _mean_finite([x["psnr"] for x in sub]),
                    "lpips": _mean_finite([x["lpips"] for x in sub]),
                    "edge_err": _mean_finite([x["edge_err"] for x in sub]),
                    "halo_ring_mae": _mean_finite([x["halo_ring_mae"] for x in sub]),
                    "halo_excess_mae": _mean_finite([x["halo_excess_mae"] for x in sub]),
                }

            multi_t_rows_for_summary = mt_eval_rows if mt_eval_rows else [x for x in m_rows if x["is_multi_t_3x4x"]]
            mt_3x = [x for x in multi_t_rows_for_summary if x.get("multi_t_bucket") == "3x"]
            mt_4x_non_mid = [x for x in multi_t_rows_for_summary if x.get("multi_t_bucket") == "4x_non_midpoint"]
            mt_4x_mid = [x for x in multi_t_rows_for_summary if x.get("multi_t_bucket") == "4x_midpoint"]
            mt_4x_all = mt_4x_non_mid + mt_4x_mid
            lats = latency_by_model[model_name]
            mean_pred_flk = _mean_finite([x["pred_edge_flicker_l1"] for x in flicker_rows])
            mean_gt_flk = _mean_finite([x["gt_edge_flicker_l1"] for x in flicker_rows])
            flk_finite = math.isfinite(mean_pred_flk) and math.isfinite(mean_gt_flk)
            official_summaries[model_name] = {
                **_agg(m_rows),
                "by_strata": {
                    st: _agg([x for x in m_rows if x["motion_stratum"] == st])
                    for st in ("LM", "MM", "HM")
                },
                "near_midpoint_subset": _agg([x for x in m_rows if x["is_near_midpoint"]]),
                "multi_t_3x4x_subset": {
                    **_agg(multi_t_rows_for_summary),
                    "3x": _agg(mt_3x),
                    "4x_non_midpoint": _agg(mt_4x_non_mid),
                    "4x_midpoint": _agg(mt_4x_mid),
                    "4x_all": _agg(mt_4x_all),
                },
                "temporal_flicker": {
                    "clips_evaluated": len(flicker_rows),
                    "pred_edge_flicker_l1": mean_pred_flk,
                    "gt_edge_flicker_l1": mean_gt_flk,
                    "flicker_excess": (mean_pred_flk - mean_gt_flk) if flk_finite else float("nan"),
                    "flicker_ratio": (mean_pred_flk / max(mean_gt_flk, 1e-8)) if flk_finite else float("nan"),
                },
                "halo_mask_sources": _count_by(m_rows, "halo_mask_source"),
                "p50_latency_ms": float(np.quantile(lats, 0.50)) if lats else 0.0,
                "p95_latency_ms": float(np.quantile(lats, 0.95)) if lats else 0.0,
                "peak_vram_mib": peak_vram_mib,
            }

            if run_oracle_diagnostics and controls is not None:
                per_model_diag[model_name] = {
                    "label": ORACLE_DIAGNOSTIC_LABEL,
                    "allowed_for_official_ranking": False,
                    "oracle_triplets_evaluated": len(best_t_rows),
                    "best_of_t_mean_lpips": _mean_finite([x["best_of_t_lpips"] for x in best_t_rows]),
                    "timing_gap_mean_lpips": _mean_finite([x["timing_gap_lpips"] for x in best_t_rows]),
                    "post_align_status": controls["status"],
                    "post_align_mean_lpips": (
                        _mean_finite([x["post_align_lpips"] for x in post_align_rows])
                        if controls["controls_passed"]
                        else float("nan")
                    ),
                    "best_of_t_records": best_t_rows,
                    "post_align_records": post_align_rows,
                }

        official_ranking = rank_official_models(official_summaries, primary_metric="lpips", lower_is_better=True)

        # 4. Packager Blind A/B (bila ketiga model: candidate, pretrained, best_ft_b0 tersedia)
        blind_ab_info: Optional[Dict[str, Any]] = None
        if want_blind_ab and selected_ab_ids:
            rater_dir = out_dir / "blind_ab_rater_pack"
            key_path = (
                Path(blind_ab_key_path)
                if blind_ab_key_path is not None
                else (out_dir / "sealed_blind_ab_key.json")
            )
            blind_ab_info = package_blind_ab_comparisons(
                candidate_name=candidate_name,
                pretrained_name=pretrained_name,
                best_ft_b0_name=best_ft_b0_name,
                predictions_by_model=ab_pred_paths,
                unit_ids=selected_ab_ids,
                rater_dir=rater_dir,
                key_path=key_path,
                seed=seed,
                ab_format=ab_format,
                context_frames_by_unit=ab_context_paths,
                allow_pingpong_fallback=bool(dry_run_mock),
            )
    finally:
        if ab_stage_ctx is not None:
            ab_stage_ctx.cleanup()

    # Tulis CSV resmi & official_report.json (100% steril dari oracle)
    official_csv = out_dir / "official_per_triplet.csv"
    with official_csv.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "model",
            "triplet_id",
            "clip_id",
            "Series_Group_ID",
            "motion_stratum",
            "t_official",
            "t_source",
            "is_near_midpoint",
            "is_multi_t_3x4x",
            "multi_t_bucket",
            "psnr",
            "lpips",
            "edge_err",
            "halo_ring_mae",
            "halo_excess_mae",
            "halo_mask_source",
            "latency_ms",
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(official_per_triplet)

    official_report = {
        "mode": DRY_RUN_MOCK_MODE if dry_run_mock else OFFICIAL_EVAL_MODE,
        "official_valid": not dry_run_mock,
        "is_mock": bool(dry_run_mock),
        "lpips_backend": lpips_backend,
        "streaming_eval": True,
        "sequential_model_loading": bool(ephemeral_models),
        "val_manifest_sha256": val_manifest_sha,
        "t_sources": _count_by(triplet_meta, "t_source"),
        "multi_t_3x4x_source": str(resolved_multi_t_csv) if resolved_multi_t_csv is not None else "inline_val_manifest",
        "multi_t_3x4x_coverage": mt_coverage,
        "oracle_used": False,
        "frozen_midpoint_subset_sha256": mid_payload["subset_sha256"],
        "frozen_midpoint_count": mid_payload["near_midpoint_count"],
        "total_val_triplets": len(triplet_meta),
        "official_ranking": official_ranking,
        "models": official_summaries,
        "blind_ab": blind_ab_info,
    }
    _write_json_atomic(out_dir / "official_report.json", official_report)

    # 5. Evaluasi Diagnostik (ORACLE_DIAGNOSTIC_ONLY — terpisah di berkas sendiri)
    oracle_report: Optional[Dict[str, Any]] = None
    if run_oracle_diagnostics and controls is not None:
        oracle_report = {
            "label": ORACLE_DIAGNOSTIC_LABEL,
            "allowed_for_official_ranking": False,
            "oracle_max_triplets": int(oracle_max_triplets),
            "post_align_controls": controls,
            "distance_map_b_summary": {
                "mean_near_midpoint_px_frac": _mean_finite(
                    [v["near_midpoint_px_frac"] for v in distance_maps.values()]
                ),
                "records": distance_maps,
            },
            "models": per_model_diag,
        }
        _write_json_atomic(out_dir / "oracle_diagnostics.json", oracle_report)

    return {
        "official_report": official_report,
        "oracle_diagnostics": oracle_report,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Harness Overfit (16-32 triplet Train v3) & Evaluator Resmi vs Diagnostik."
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_ov = sub.add_parser("overfit", help="Jalankan uji overfit 16-32 triplet Train v3.")
    p_ov.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p_ov.add_argument("--train-manifest", type=Path, default=None)
    p_ov.add_argument("--patch-root", type=Path, default=None)
    p_ov.add_argument("--out-dir", type=Path, required=True)
    p_ov.add_argument("--count", type=int, default=24)
    p_ov.add_argument("--steps", type=int, default=80)
    p_ov.add_argument("--batch-size", type=int, default=4)
    p_ov.add_argument("--seed", type=int, default=42)
    p_ov.add_argument("--device", type=str, default="cpu")
    p_ov.add_argument("--model-factory", type=str, default="tiny_conv")
    p_ov.add_argument(
        "--dry-run-mock",
        action="store_true",
        help="Khusus uji CPU offline tanpa LPIPS-VGG (pakai proxy LPIPS CPU).",
    )

    p_ev = sub.add_parser("eval", help="Jalankan evaluator Resmi + Diagnostik (ORACLE_DIAGNOSTIC_ONLY).")
    p_ev.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p_ev.add_argument("--val-manifest", type=Path, default=None)
    p_ev.add_argument("--frame-root", type=Path, default=None)
    p_ev.add_argument("--alpha-root", type=Path, default=None, help="Direktori opsional alpha mask untuk metrik halo.")
    p_ev.add_argument("--out-dir", type=Path, required=True)
    p_ev.add_argument("--pretrained-ckpt", type=Path, default=None)
    p_ev.add_argument("--best-ft-ckpt", type=Path, default=None)
    p_ev.add_argument("--candidate-ckpt", type=Path, default=None)
    p_ev.add_argument(
        "--candidate-factory",
        type=str,
        default=None,
        help="Factory kustom kandidat `module:func` (untuk arsitektur Milestone 2 di luar IFNet_HDv3).",
    )
    p_ev.add_argument("--device", type=str, default="cpu")
    p_ev.add_argument("--pts-cache-json", type=Path, default=None)
    p_ev.add_argument("--multi-t-manifest", type=Path, default=None, help="Manifest GT 3x/4x multi-t siap pakai.")
    p_ev.add_argument("--multi-t-max-clips", type=int, default=12, help="Jumlah klip Val terstratifikasi untuk builder 3x/4x.")
    p_ev.add_argument(
        "--auto-build-multi-t",
        dest="auto_build_multi_t",
        action="store_true",
        default=True,
        help="Otomatis bangun GT 3x/4x dari kolom video_path Val bila --multi-t-manifest tidak diberikan.",
    )
    p_ev.add_argument("--no-auto-build-multi-t", dest="auto_build_multi_t", action="store_false")
    p_ev.add_argument("--frozen-midpoint-json", type=Path, default=None)
    p_ev.add_argument(
        "--rebuild-frozen-midpoint",
        action="store_true",
        help="Opt-in eksplisit untuk membangun ulang --frozen-midpoint-json yang sudah ada.",
    )
    p_ev.add_argument("--overwrite", action="store_true", help="Izinkan menimpa artefak multi-t (tidak menimpa frozen midpoint).")
    p_ev.add_argument("--ab-count", type=int, default=DEFAULT_BLIND_AB_COUNT)
    p_ev.add_argument("--ab-format", choices=("video", "png"), default="video")
    p_ev.add_argument(
        "--ab-max-frames",
        type=int,
        default=DEFAULT_AB_MAX_FRAMES,
        help="Batas maksimal frame sumber per klip Blind A/B kontigu (default: 120).",
    )
    p_ev.add_argument(
        "--oracle-max-triplets",
        type=int,
        default=40,
        help="Batas sampel terstratifikasi untuk diagnostik oracle best_of_t (0 = seluruh Val).",
    )
    p_ev.add_argument("--dry-run-mock", action="store_true", help="Khusus uji sintetis offline (bukan laporan resmi).")
    p_ev.add_argument("--seed", type=int, default=20261212)
    p_ev.add_argument("--skip-oracle", action="store_true")

    return p


def _make_mock_infer_fn(bias: float = 0.0) -> Callable[[np.ndarray, np.ndarray, float], np.ndarray]:
    def _mock(a: np.ndarray, c: np.ndarray, t: float) -> np.ndarray:
        blended = (1.0 - float(t)) * a.astype(np.float32) + float(t) * c.astype(np.float32) + float(bias)
        return np.clip(blended, 0.0, 255.0).astype(np.uint8)

    setattr(_mock, "_is_mock", True)
    return _mock


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.command == "overfit":
        train_man = args.train_manifest or (args.data_root / DEFAULT_TRAIN_V3_MANIFEST_REL)
        patch_root = args.patch_root or train_man.parent
        ov_lpips = None if args.dry_run_mock else build_torch_lpips_fn(device=args.device)
        rep = run_overfit(
            train_manifest_csv=train_man,
            patch_root=patch_root,
            out_dir=args.out_dir,
            data_root=args.data_root,
            count=args.count,
            steps=args.steps,
            batch_size=args.batch_size,
            seed=args.seed,
            device=args.device,
            model_factory=args.model_factory,
            lpips_fn=ov_lpips,
        )
        print(json.dumps({"status": rep["gate"]["status"], "out_dir": str(args.out_dir)}, indent=2))
        return 0 if rep["gate"]["passed"] else 1

    if args.command == "eval":
        val_man = args.val_manifest or (args.data_root / DEFAULT_VAL_V3_MANIFEST_REL)
        frame_root = args.frame_root or val_man.parent
        pts_cache = None
        if args.pts_cache_json is not None:
            pts_cache = json.loads(Path(args.pts_cache_json).read_text(encoding="utf-8"))

        if args.dry_run_mock:
            model_loaders: Dict[str, Callable[[], Callable[[np.ndarray, np.ndarray, float], np.ndarray]]] = {
                "pretrained": lambda: _make_mock_infer_fn(bias=6.0),
                "best_ft_b0": lambda: _make_mock_infer_fn(bias=2.0),
                "candidate": lambda: _make_mock_infer_fn(bias=0.0),
            }
            eff_lpips = default_proxy_lpips_u8
            eff_auto_mt = False
        else:
            missing_args = [
                flag
                for flag, val in (
                    ("--pretrained-ckpt", args.pretrained_ckpt),
                    ("--best-ft-ckpt", args.best_ft_ckpt),
                )
                if val is None
            ]
            if args.candidate_ckpt is None and args.candidate_factory is None:
                missing_args.append("--candidate-ckpt (atau --candidate-factory)")
            if missing_args:
                raise ValueError(
                    f"Mode {OFFICIAL_EVAL_MODE} mewajibkan checkpoint/factory nyata untuk semua arm: "
                    f"{', '.join(missing_args)}. (Gunakan `--dry-run-mock` hanya untuk uji sintetis offline.)"
                )
            cand_loader = (
                (lambda: resolve_candidate_eval_factory(args.candidate_factory, device=args.device, ckpt_path=args.candidate_ckpt))
                if args.candidate_factory is not None
                else (lambda: build_ifnet_infer_fn(args.candidate_ckpt, device=args.device))
            )
            model_loaders = {
                "pretrained": lambda: build_ifnet_infer_fn(args.pretrained_ckpt, device=args.device),
                "best_ft_b0": lambda: build_ifnet_infer_fn(args.best_ft_ckpt, device=args.device),
                "candidate": cand_loader,
            }
            eff_lpips = None
            eff_auto_mt = bool(args.auto_build_multi_t)

        res = run_eval(
            val_manifest_csv=val_man,
            frame_root=frame_root,
            out_dir=args.out_dir,
            model_loaders=model_loaders,
            data_root=args.data_root,
            alpha_root=args.alpha_root,
            frozen_midpoint_json=args.frozen_midpoint_json,
            rebuild_frozen_midpoint=bool(args.rebuild_frozen_midpoint),
            overwrite=bool(args.overwrite),
            lpips_fn=eff_lpips,
            pts_cache=pts_cache,
            multi_t_manifest_csv=args.multi_t_manifest,
            multi_t_max_clips=args.multi_t_max_clips,
            auto_build_multi_t=eff_auto_mt,
            ab_count=args.ab_count,
            ab_format=args.ab_format,
            ab_max_frames=args.ab_max_frames,
            oracle_max_triplets=args.oracle_max_triplets,
            seed=args.seed,
            device=args.device,
            dry_run_mock=bool(args.dry_run_mock),
            run_oracle_diagnostics=not args.skip_oracle,
        )
        print(
            json.dumps(
                {
                    "mode": res["official_report"]["mode"],
                    "official_valid": res["official_report"]["official_valid"],
                    "official_ranking": res["official_report"]["official_ranking"],
                },
                indent=2,
            )
        )
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
