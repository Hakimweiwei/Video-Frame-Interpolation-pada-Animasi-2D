#!/usr/bin/env python3
"""
Suite Diagnosis Anatomi Kegagalan RIFE Anime 2D (D0–D3 + Matriks Keputusan + Panel Visual).

Paket #271 (Workflow #21, Tahap 2 Rev 3 — Milestone 1, 100% read-only terhadap kode model & dataset):
  - D0: Partisi eksklusif berurutan (total 100% area rusak, 8 kategori):
        (1) hard_cut_or_held -> (2a) one_sided_valid_source -> (2b) both_sides_failed_no_raft_match
        -> (2c) unknown_fb_inconsistent -> (3) straight_non_midpoint
        -> (4a) straight_near_midpoint_rife_miss -> (4b) curved_or_pose -> (5) no_matching_source.
        Kategori (1) dikeluarkan dari penyebut matriks proksi, tetapi tetap dilaporkan di D0.
  - D1: Uji terkontrol Background Halo & Line-Art pada 100% alpha Train (dilarang alpha Val):
        cincin dilasi luar 8–32 px vs latar jauh; pisahkan (D1a) mask-oracle (warp tetap),
        (D1b) upsampling flow edge-aware vs bilinear (mask tetap, termasuk dual-bleed `ea_out`),
        (D1c) sampling bicubic vs bilinear (warp akhir saja).
  - D2: Proksi Global Matching A–C tanpa GT (RAFT + forward soft-splat ke grid t + blending flow
        tergerbang keyakinan `flow = (1-conf)*flow0 + conf*ext_flow`, block0 utuh),
        dilaporkan terpisah pada subset near_midpoint vs non_midpoint.
  - D3: Proksi M1 Distance Indexing (berlabel ORACLE) lewat wrapper spatial-t read-only
        atas IFNet_HDv3 tanpa mengubah model/IFNet_HDv3.py.
  - Matriks Keputusan Seragam Anti-Bias + Bootstrap CI 95% per klip + gerbang kelayakan resmi
    (`NON_OFFICIAL_SMOKE_ONLY` vs `PROCEED_MILESTONE_2`/`STOP_NO_MODULE_PASSED`) + rentang M3.
  - Generator panel visual 3x3 / 4x3 (I0, I1, GT, Pred, [FT], W0, W1, Mask, Flow, Peta D0).

Catatan: Tidak mengimpor `torch` saat import modul dan bebas dari statement `assert`.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import importlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ----------------------------------------------------------------------------- Konstanta Terkunci (Dicatat di JSON/MD)

DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLIPS_ROOT_REL = Path("02_CLIPS_APPROVED/clips")
DEFAULT_TRAIN_MANIFEST_REL = Path("05_PATCHES_576_V3_CLEAN/train_v3_clean_manifest.csv")
DEFAULT_PILOT_MANIFEST_REL = Path("05_PATCHES_V3_NOBG/pilot300_manifest_final.csv")
DEFAULT_PILOT_NOBG_ROOT_REL = Path("05_PATCHES_V3_NOBG")
DEFAULT_PRETRAINED_REL = Path("06_CHECKPOINTS/pretrained/flownet.pkl")
DEFAULT_TEACHERS_DIR_REL = Path("06_CHECKPOINTS/flow_teachers")
DEFAULT_OUT_DIR_REL = Path("08_VISUAL_COMPARISON/WF21_M1_ANATOMY_DIAG")

TRAIN_V3_SERIES = frozenset(
    {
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
    }
)
FORBIDDEN_EVAL_SERIES = frozenset(
    {
        "CHAINSAW_MAN",
        "FIRE_FORCE",
        "TOKYO_GHOUL",
        "BLACK_CLOVER",
        "CLASSROOM_OF_THE_ELITE",
        "MUSHOKU_TENSEI",
        "UNDEAD_UNLUCK",
    }
)
FORBIDDEN_PATH_TOKENS = (
    "val_1080p",
    "test_1080p",
    "val_v3_clean",
    "test_v3_clean",
    "val_alphas",
    "showcase",
    "clip_0513",
    "clip_2037",
    "clip_4489",
)

# Ambang terkunci D0–D3 & Matriks Keputusan
DAMAGED_LPIPS_THRESH = 0.35
SEVERE_DAMAGED_LPIPS_THRESH = 0.50
RECOVERED_REL_DROP = 0.20

HARD_CUT_HIST_CORR_THRESH = 0.35
HARD_CUT_MAD_THRESH = 0.28
HELD_FRAME_MAD_THRESH = 0.008  # ~2/255

FB_INCONSISTENT_PX_THRESH = 4.0
FB_INCONSISTENT_REL_THRESH = 0.05
NEAR_MIDPOINT_TOL = 0.15  # [0.35, 0.65]
CURVED_PERP_PX_THRESH = 4.0
NO_SOURCE_PHOTO_THRESH = 0.12

HALO_RING_MIN_PX = 8
HALO_RING_MAX_PX = 32
CHAR_ALPHA_THRESH = 0.5

MATRIX_RECOVERY_MIN = 0.10
MATRIX_CI95_LO_MIN = 0.05
MATRIX_CLEAN_LPIPS_MAX_DEGRADE = 0.001
SYNTHESIS_RESIDUAL_MIN = 0.10
SYNTHESIS_CI95_LO_MIN = 0.05
DEFAULT_BOOTSTRAP_B = 2000

SCALE_10_LIST: Tuple[int, ...] = (16, 8, 4, 2, 1)
PAD_FACTOR_10 = 128

OFFICIAL_MIN_SAMPLES = 60
OFFICIAL_MAX_SAMPLES = 100

ALLOWED_IFNET_TRAINING_ONLY_PREFIXES: Tuple[str, ...] = ("teacher.", "caltime.")

D0_CATEGORIES: Tuple[str, ...] = (
    "hard_cut_or_held",
    "one_sided_valid_source",
    "both_sides_failed_no_raft_match",
    "unknown_fb_inconsistent",
    "straight_non_midpoint",
    "straight_near_midpoint_rife_miss",
    "curved_or_pose",
    "no_matching_source",
)

D0_PALETTE_RGB: Dict[int, Tuple[int, int, int]] = {
    0: (25, 25, 25),       # clean (bukan area rusak)
    1: (160, 160, 160),    # (1) hard_cut_or_held
    2: (255, 128, 200),    # (2a) one_sided_valid_source -> M_occ
    3: (110, 70, 210),     # (2b) both_sides_failed_no_raft_match -> upper bound M3
    4: (148, 0, 211),      # (2c) unknown_fb_inconsistent
    5: (255, 196, 0),      # (3) straight_non_midpoint
    6: (255, 64, 64),      # (4a) straight_near_midpoint_rife_miss
    7: (0, 180, 255),      # (4b) curved_or_pose
    8: (0, 220, 110),      # (5) no_matching_source -> lower bound M3
}

PROXY_MODULE_META: Dict[str, Dict[str, Any]] = {
    "M1_distance_indexing_oracle": {"proxy_uses_gt": True, "label": "ORACLE"},
    "M_occ_mask_oracle": {"proxy_uses_gt": True, "label": "ORACLE"},
    "M_flow_global_matching": {"proxy_uses_gt": False, "label": "NO_GT_PROXY"},
    "edge_guided_flow_upsample": {"proxy_uses_gt": False, "label": "NO_GT_PROXY"},
    "bicubic_warp": {"proxy_uses_gt": False, "label": "NO_GT_PROXY"},
}


def locked_thresholds_dict() -> Dict[str, Any]:
    """Kembalikan seluruh konstanta terkunci untuk dicatat di JSON dan laporan Markdown."""
    return {
        "DAMAGED_LPIPS_THRESH": DAMAGED_LPIPS_THRESH,
        "SEVERE_DAMAGED_LPIPS_THRESH": SEVERE_DAMAGED_LPIPS_THRESH,
        "RECOVERED_REL_DROP": RECOVERED_REL_DROP,
        "HARD_CUT_HIST_CORR_THRESH": HARD_CUT_HIST_CORR_THRESH,
        "HARD_CUT_MAD_THRESH": HARD_CUT_MAD_THRESH,
        "HELD_FRAME_MAD_THRESH": HELD_FRAME_MAD_THRESH,
        "FB_INCONSISTENT_PX_THRESH": FB_INCONSISTENT_PX_THRESH,
        "FB_INCONSISTENT_REL_THRESH": FB_INCONSISTENT_REL_THRESH,
        "NEAR_MIDPOINT_TOL": NEAR_MIDPOINT_TOL,
        "CURVED_PERP_PX_THRESH": CURVED_PERP_PX_THRESH,
        "NO_SOURCE_PHOTO_THRESH": NO_SOURCE_PHOTO_THRESH,
        "HALO_RING_MIN_PX": HALO_RING_MIN_PX,
        "HALO_RING_MAX_PX": HALO_RING_MAX_PX,
        "CHAR_ALPHA_THRESH": CHAR_ALPHA_THRESH,
        "MATRIX_RECOVERY_MIN": MATRIX_RECOVERY_MIN,
        "MATRIX_CI95_LO_MIN": MATRIX_CI95_LO_MIN,
        "MATRIX_CLEAN_LPIPS_MAX_DEGRADE": MATRIX_CLEAN_LPIPS_MAX_DEGRADE,
        "SYNTHESIS_RESIDUAL_MIN": SYNTHESIS_RESIDUAL_MIN,
        "SYNTHESIS_CI95_LO_MIN": SYNTHESIS_CI95_LO_MIN,
    }


# ----------------------------------------------------------------------------- Helper IO & Guardrail Train-Only


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _write_text_atomic(text: str, dest: Path) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(dest)
    return dest


def _write_json_atomic(obj: Any, dest: Path) -> Path:
    return _write_text_atomic(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", dest)


def _write_csv_atomic(rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str], dest: Path) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    tmp.replace(dest)
    return dest


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_rgb_f32(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return np.ascontiguousarray(arr)


def _load_alpha_f32(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        arr = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    return np.ascontiguousarray(arr)


FROZEN_OUTPUT_SUBDIRS: Tuple[str, ...] = (
    "model",
    "00_SOURCE_VIDEO",
    "01_CLIPS_CANDIDATE",
    "02_CLIPS_APPROVED",
    "03_FRAMES",
    "04_TRIPLETS",
    "05_PATCHES_384",
    "05_PATCHES_576_V3_CLEAN",
    "05_PATCHES_V3_EVAL",
    "05_PATCHES_V3_NOBG",
    "06_CHECKPOINTS",
    "08_VISUAL_COMPARISON/V3_PILOT_NOBG_FT",
    "10_TEST_INPUT",
)
RAFT_TEACHER_HW: Tuple[int, int] = (576, 1024)


def assert_not_frozen_diag_output(data_root: Path, out_dir: Path) -> Path:
    """Tolak keras bila `--out-dir` mengarah ke direktori beku atau folder hasil pilot."""
    root = Path(data_root).resolve()
    resolved = Path(out_dir).resolve()
    for rel in FROZEN_OUTPUT_SUBDIRS:
        frozen = (root / rel).resolve()
        if resolved == frozen or frozen in resolved.parents:
            raise ValueError(f"Output dir {resolved} berada di dalam folder beku {frozen}; gunakan folder terpisah.")
    return resolved


def assert_train_only_alpha_path(
    alpha_path: Path,
    allowed_alpha_root: Optional[Path] = None,
) -> Path:
    """
    Tolak keras bila jalur alpha (baik leksikal maupun hasil `.resolve()`) berasal dari Val/Test,
    folder cache eval pilot, atau keluar dari `(nobg_root / '_alpha').resolve()` (#504).
    """
    p = Path(alpha_path)
    p_res = p.resolve()
    forbidden_alpha_tokens = tuple(FORBIDDEN_PATH_TOKENS) + ("v3_pilot_nobg_ft/prep",)
    for candidate in (str(p), str(p_res)):
        low = candidate.replace("\\", "/").lower()
        for tok in forbidden_alpha_tokens:
            if tok in low:
                raise ValueError(f"Dilarang memakai alpha Val/Test untuk D1: {alpha_path} (resolved={p_res})")
    if allowed_alpha_root is not None:
        root_res = Path(allowed_alpha_root).resolve()
        if root_res not in p_res.parents:
            raise ValueError(
                f"Path alpha teresolusi keluar dari direktori alpha Train yang diizinkan ({root_res}): {p_res}"
            )
    return p


def validate_train_only_rows(
    rows: Sequence[Mapping[str, Any]],
    allowed_series: Iterable[str] = TRAIN_V3_SERIES,
    forbidden_series: Iterable[str] = FORBIDDEN_EVAL_SERIES,
) -> None:
    """
    Pastikan 100% baris berasal dari seri Train v3 terverifikasi.
    Tolak keras (raise ValueError) jika ada seri Val/Test atau klip showcase.
    """
    allowed = {str(s).strip().upper() for s in allowed_series}
    forbidden = {str(s).strip().upper() for s in forbidden_series}
    if not rows:
        raise ValueError("Daftar baris diagnosis tidak boleh kosong.")
    for idx, row in enumerate(rows):
        sg = str(row.get("Series_Group_ID") or "").strip().upper()
        tid = str(row.get("triplet_id") or f"row_{idx}").strip()
        if sg in forbidden:
            raise ValueError(f"Kebocoran evaluasi terdeteksi: seri terlarang {sg!r} pada {tid}")
        if sg not in allowed:
            raise ValueError(f"Seri bukan bagian Train v3 terverifikasi: {sg!r} pada {tid}")
        for field in ("triplet_id", "clip_id", "rel_A", "rel_B", "rel_C", "video_path"):
            raw_val = str(row.get(field) or "").strip()
            val = raw_val.replace("\\", "/").lower()
            for tok in FORBIDDEN_PATH_TOKENS:
                if tok in val:
                    raise ValueError(f"Token terlarang {tok!r} terdeteksi di {field}={raw_val!r} ({tid})")
            if field in ("clip_id", "rel_A", "rel_B", "rel_C", "video_path") and raw_val:
                parts = [p for p in raw_val.replace("\\", "/").split("/") if p]
                if ".." in parts:
                    raise ValueError(f"Path traversal '..' terlarang di {field}={raw_val!r} ({tid})")


def select_train_diagnosis_manifest(
    train_rows: Sequence[Mapping[str, str]],
    target_n: int = 80,
    n_good_controls: int = 10,
    seed: int = 42,
    pilot_alpha_tids: Optional[Iterable[str]] = None,
    allowed_series: Iterable[str] = TRAIN_V3_SERIES,
) -> List[Dict[str, Any]]:
    """
    Pilih 60–100 kasus Train v3 secara deterministik dan seimbang lintas seri Train,
    mencakup kasus gerak tinggi/menengah + kontrol bagus dari Train.
    """
    validate_train_only_rows(train_rows, allowed_series=allowed_series)
    if target_n <= 0:
        raise ValueError(f"target_n harus > 0, diterima: {target_n}")
    if n_good_controls < 0 or n_good_controls >= target_n:
        raise ValueError(f"n_good_controls ({n_good_controls}) harus dalam [0, {target_n - 1}]")

    alpha_set = {str(x).strip() for x in (pilot_alpha_tids or ())}
    rng = random.Random(int(seed))

    by_series: Dict[str, List[Dict[str, Any]]] = {}
    for row in train_rows:
        sg = str(row["Series_Group_ID"]).strip().upper()
        ab = float(row.get("core_flow_p50_ab") or 0.0)
        bc = float(row.get("core_flow_p50_bc") or 0.0)
        cf = 0.5 * (ab + bc) if (math.isfinite(ab) and math.isfinite(bc)) else 0.0
        item = dict(row)
        item["_cf"] = cf
        item["has_pilot_alpha"] = str(str(row["triplet_id"]).strip() in alpha_set)
        by_series.setdefault(sg, []).append(item)

    series_names = sorted(by_series.keys())
    selected: List[Dict[str, Any]] = []
    seen_tids = set()

    # 1. Pilih kontrol bagus (gerak rendah dari Train) secara seimbang lintas seri
    if n_good_controls > 0:
        low_pools = {
            sg: sorted(by_series[sg], key=lambda r: (r["_cf"], r["triplet_id"]))
            for sg in series_names
        }
        s_idx = 0
        while len(selected) < n_good_controls:
            progressed = False
            for _ in range(len(series_names)):
                sg = series_names[s_idx % len(series_names)]
                s_idx += 1
                pool = low_pools[sg]
                while pool and pool[0]["triplet_id"] in seen_tids:
                    pool.pop(0)
                if pool:
                    pick = pool.pop(0)
                    pick["diag_role"] = "good_control"
                    selected.append(pick)
                    seen_tids.add(pick["triplet_id"])
                    progressed = True
                    break
            if not progressed:
                break

    # 2. Pilih kasus diagnosis utama (prioritaskan gerak tinggi & ketersediaan alpha Train, seimbang lintas seri)
    main_pools: Dict[str, List[Dict[str, Any]]] = {}
    for sg in series_names:
        rem = [r for r in by_series[sg] if r["triplet_id"] not in seen_tids]
        # Acak tie-break deterministik lalu urutkan berdasarkan gerak tinggi & alpha Train
        rng.shuffle(rem)
        rem.sort(key=lambda r: (r["has_pilot_alpha"] == "True", r["_cf"]), reverse=True)
        main_pools[sg] = rem

    s_idx = 0
    while len(selected) < min(int(target_n), len(train_rows)):
        progressed = False
        for _ in range(len(series_names)):
            sg = series_names[s_idx % len(series_names)]
            s_idx += 1
            pool = main_pools[sg]
            while pool and pool[0]["triplet_id"] in seen_tids:
                pool.pop(0)
            if pool:
                pick = pool.pop(0)
                pick["diag_role"] = "diagnosis_case"
                selected.append(pick)
                seen_tids.add(pick["triplet_id"])
                progressed = True
                break
        if not progressed:
            break

    for item in selected:
        item.pop("_cf", None)
    return selected


# ----------------------------------------------------------------------------- Wrapper Read-Only Spatial-t atas IFNet_HDv3 (D3 + D1b/D1c)


def _pad_to_factor_tensor(x, factor: int, mode: str = "replicate"):
    import torch.nn.functional as F

    _, _, h, w = x.shape
    ph = ((h - 1) // factor + 1) * factor
    pw = ((w - 1) // factor + 1) * factor
    pad_h = ph - h
    pad_w = pw - w
    if pad_h == 0 and pad_w == 0:
        return x, h, w
    if mode == "replicate":
        return F.pad(x, (0, pad_w, 0, pad_h), mode="replicate"), h, w
    return F.pad(x, (0, pad_w, 0, pad_h), mode="constant", value=0.0), h, w


def _warp_with_mode(tenInput, tenFlow, sample_mode: str = "bilinear"):
    """Warp citra memakai koordinat identik `model/warplayer.py`, dengan pilihan `bilinear` atau `bicubic`."""
    import torch
    import torch.nn.functional as F

    b, _, h, w = tenFlow.shape
    device = tenFlow.device
    dtype = tenFlow.dtype
    tenHorizontal = (
        torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype)
        .view(1, 1, 1, w)
        .expand(b, -1, h, -1)
    )
    tenVertical = (
        torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype)
        .view(1, 1, h, 1)
        .expand(b, -1, -1, w)
    )
    grid = torch.cat([tenHorizontal, tenVertical], dim=1)
    flow_norm = torch.cat(
        [
            tenFlow[:, 0:1, :, :] / ((w - 1.0) / 2.0),
            tenFlow[:, 1:2, :, :] / ((h - 1.0) / 2.0),
        ],
        dim=1,
    )
    g = (grid + flow_norm).permute(0, 2, 3, 1)
    out = F.grid_sample(
        input=tenInput,
        grid=g,
        mode=sample_mode,
        padding_mode="border",
        align_corners=True,
    )
    return out.clamp(0.0, 1.0) if sample_mode == "bicubic" else out


def _edge_aware_upsample_flow(flow_lr, guide_rgb, target_hw: Tuple[int, int], sigma_color: float = 0.08):
    """
    True coarse-to-fine joint-bilateral / edge-guided upsampling (untuk `D1b`, HANYA saat `scale > 1`):
    mengambil 4 tetangga grid kasar `(y0,x0)..(y1,x1)` langsung dari `flow_lr` dan membobotinya dengan
    `spatial_bilinear_weight * exp(-||guide_hr - guide_lr||^2 / (2*sigma_color^2))` sehingga aliran
    gerak karakter tidak meleber melewati batas kontras warna ke latar.
    """
    import torch
    import torch.nn.functional as F

    b, c, lh, lw = flow_lr.shape
    th, tw = int(target_hw[0]), int(target_hw[1])
    if (lh, lw) == (th, tw):
        return flow_lr

    g_hr = guide_rgb
    if g_hr.shape[-2:] != (th, tw):
        g_hr = F.interpolate(g_hr, size=(th, tw), mode="bilinear", align_corners=False)
    g_lr = F.interpolate(g_hr, size=(lh, lw), mode="area")

    # Koordinat fraksional align_corners=False pada grid kasar (lh, lw)
    ys = (torch.arange(th, device=flow_lr.device, dtype=flow_lr.dtype) + 0.5) * (float(lh) / float(th)) - 0.5
    xs = (torch.arange(tw, device=flow_lr.device, dtype=flow_lr.dtype) + 0.5) * (float(lw) / float(tw)) - 0.5
    y0 = torch.floor(ys).long().clamp(0, lh - 1)
    x0 = torch.floor(xs).long().clamp(0, lw - 1)
    y1 = (y0 + 1).clamp(0, lh - 1)
    x1 = (x0 + 1).clamp(0, lw - 1)
    wy1 = (ys - y0.to(flow_lr.dtype)).clamp(0.0, 1.0).view(1, 1, th, 1)
    wx1 = (xs - x0.to(flow_lr.dtype)).clamp(0.0, 1.0).view(1, 1, 1, tw)
    wy0 = 1.0 - wy1
    wx0 = 1.0 - wx1

    inv_2sig2 = 1.0 / (2.0 * float(sigma_color) * float(sigma_color))
    num = torch.zeros((b, c, th, tw), device=flow_lr.device, dtype=flow_lr.dtype)
    den = torch.zeros((b, 1, th, tw), device=flow_lr.device, dtype=flow_lr.dtype)

    for yi, wy in ((y0, wy0), (y1, wy1)):
        for xi, wx in ((x0, wx0), (x1, wx1)):
            f_nb = flow_lr[:, :, yi][:, :, :, xi]
            g_nb = g_lr[:, :, yi][:, :, :, xi]
            cdiff2 = ((g_hr - g_nb) ** 2).mean(dim=1, keepdim=True)
            w = (wy * wx) * torch.exp(-cdiff2 * inv_2sig2)
            num = num + f_nb * w
            den = den + w
    return num / den.clamp_min(1e-6)


class SpatialTimestepIFNetWrapper:
    """
    Wrapper read-only atas `IFNet_HDv3` (tanpa memodifikasi `model/IFNet_HDv3.py`):
      1. Mendukung `timestep` skalar MAUPUN peta spasial `(B, 1, H, W)` untuk proksi `D3` (M1).
      2. Mengekstrak internal lengkap `(pred, w0, w1, mask, mask_logit, flow, flow_list)` untuk D0/D1/panel.
      3. Mendukung kontrol terisolasi `flow_upsample_mode` (`bilinear` vs `edge_aware` untuk D1b)
         dan `warp_sample_mode` (`bilinear` vs `bicubic` untuk D1c).
    """

    def __init__(self, flownet, scale_list: Sequence[int] = SCALE_10_LIST, pad_factor: int = PAD_FACTOR_10) -> None:
        self.flownet = flownet
        self.scale_list = list(scale_list)
        self.pad_factor = int(pad_factor)

    def forward_detailed(
        self,
        img0,
        img1,
        timestep=0.5,
        flow_upsample_mode: str = "bilinear",
        warp_sample_mode: str = "bilinear",
        external_flow=None,
        external_flow_conf=None,
    ) -> Dict[str, Any]:
        import torch
        import torch.nn.functional as F

        if flow_upsample_mode not in ("bilinear", "edge_aware"):
            raise ValueError(f"flow_upsample_mode tidak dikenal: {flow_upsample_mode!r}")
        if warp_sample_mode not in ("bilinear", "bicubic"):
            raise ValueError(f"warp_sample_mode tidak dikenal: {warp_sample_mode!r}")

        a_pad, orig_h, orig_w = _pad_to_factor_tensor(img0, self.pad_factor, mode="replicate")
        c_pad, _, _ = _pad_to_factor_tensor(img1, self.pad_factor, mode="replicate")
        b, _, ph, pw = a_pad.shape

        if torch.is_tensor(timestep):
            if timestep.ndim == 4 and timestep.shape[-2:] == (orig_h, orig_w):
                t_pad, _, _ = _pad_to_factor_tensor(
                    timestep.to(device=a_pad.device, dtype=a_pad.dtype), self.pad_factor, mode="replicate"
                )
            elif timestep.ndim == 4 and timestep.shape[-2:] == (ph, pw):
                t_pad = timestep.to(device=a_pad.device, dtype=a_pad.dtype)
            else:
                t_pad = timestep.to(device=a_pad.device, dtype=a_pad.dtype).view(b, 1, 1, 1).expand(b, 1, ph, pw)
        else:
            t_pad = torch.full((b, 1, ph, pw), float(timestep), device=a_pad.device, dtype=a_pad.dtype)
        t_pad = t_pad.clamp(0.0, 1.0)

        ext_flow_pad = None
        ext_conf_pad = None
        if external_flow is not None:
            ef = external_flow.to(device=a_pad.device, dtype=a_pad.dtype)
            ext_flow_pad, _, _ = _pad_to_factor_tensor(ef, self.pad_factor, mode="replicate")
            if external_flow_conf is not None:
                ec = external_flow_conf.to(device=a_pad.device, dtype=a_pad.dtype).clamp(0.0, 1.0)
                ext_conf_pad, _, _ = _pad_to_factor_tensor(ec, self.pad_factor, mode="replicate")
            else:
                ext_conf_pad = torch.ones((b, 1, ph, pw), device=a_pad.device, dtype=a_pad.dtype)

        f0 = self.flownet.encode(a_pad[:, :3])
        f1 = self.flownet.encode(c_pad[:, :3])
        blocks = [
            self.flownet.block0,
            self.flownet.block1,
            self.flownet.block2,
            self.flownet.block3,
            self.flownet.block4,
        ]
        warped_img0 = a_pad
        warped_img1 = c_pad
        flow = None
        mask = None
        feat = None
        flow_list = []

        for i in range(5):
            sc = self.scale_list[i]
            if flow is None:
                inp = torch.cat((a_pad[:, :3], c_pad[:, :3], f0, f1, t_pad), dim=1)
                flow_d, mask, feat = self._run_ifblock(
                    blocks[i], inp, None, scale=sc, guide_rgb=0.5 * (a_pad + c_pad), upsample_mode=flow_upsample_mode
                )
                flow = flow_d
                # D2: Blending flow tergerbang keyakinan setelah block0: flow = (1-conf)*flow0 + conf*ext_flow
                # (mask & feat block0 tetap utuh ke block1)
                if ext_flow_pad is not None and ext_conf_pad is not None:
                    flow = (1.0 - ext_conf_pad) * flow + ext_conf_pad * ext_flow_pad
            else:
                wf0 = _warp_with_mode(f0, flow[:, :2], sample_mode="bilinear")
                wf1 = _warp_with_mode(f1, flow[:, 2:4], sample_mode="bilinear")
                inp = torch.cat((warped_img0[:, :3], warped_img1[:, :3], wf0, wf1, t_pad, mask, feat), dim=1)
                flow_d, mask, feat = self._run_ifblock(
                    blocks[i],
                    inp,
                    flow,
                    scale=sc,
                    guide_rgb=0.5 * (warped_img0 + warped_img1),
                    upsample_mode=flow_upsample_mode,
                )
                flow = flow + flow_d
            flow_list.append(flow[:, :, :orig_h, :orig_w])
            # D1c isolasi ketat: warp antarblok (i=0..3) selalu bilinear agar flow tidak berubah;
            # warp_sample_mode (bicubic) hanya diterapkan pada warp citra akhir (tahap 4).
            step_warp_mode = warp_sample_mode if i == 4 else "bilinear"
            warped_img0 = _warp_with_mode(a_pad, flow[:, :2], sample_mode=step_warp_mode)
            warped_img1 = _warp_with_mode(c_pad, flow[:, 2:4], sample_mode=step_warp_mode)

        mask_prob = torch.sigmoid(mask)
        pred = (warped_img0 * mask_prob + warped_img1 * (1.0 - mask_prob)).clamp(0.0, 1.0)
        return {
            "pred": pred[:, :, :orig_h, :orig_w],
            "w0": warped_img0[:, :, :orig_h, :orig_w].clamp(0.0, 1.0),
            "w1": warped_img1[:, :, :orig_h, :orig_w].clamp(0.0, 1.0),
            "mask": mask_prob[:, :, :orig_h, :orig_w],
            "mask_logit": mask[:, :, :orig_h, :orig_w],
            "flow": flow[:, :, :orig_h, :orig_w],
            "flow_list": flow_list,
        }

    @staticmethod
    def _run_ifblock(block, x, flow, scale: int, guide_rgb, upsample_mode: str):
        import torch
        import torch.nn.functional as F

        # D1b: edge_aware HANYA aktif saat scale > 1 (block0..3); pada scale==1 (block4) tetap identik block()
        if upsample_mode == "bilinear" or int(scale) <= 1:
            return block(x, flow, scale=scale)
        th, tw = x.shape[-2], x.shape[-1]
        xs = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear", align_corners=False)
        if flow is not None:
            fs = F.interpolate(flow, scale_factor=1.0 / scale, mode="bilinear", align_corners=False) * (1.0 / scale)
            xs = torch.cat((xs, fs), dim=1)
        f_hid = block.convblock(block.conv0(xs))
        tmp_lr = block.lastconv(f_hid)
        flow_up = _edge_aware_upsample_flow(tmp_lr[:, :4], guide_rgb, (th, tw)) * float(scale)
        rest_up = F.interpolate(tmp_lr[:, 4:], size=(th, tw), mode="bilinear", align_corners=False)
        return flow_up, rest_up[:, 0:1], rest_up[:, 1:]


# ----------------------------------------------------------------------------- D0: Partisi Eksklusif Berurutan (100%)


_HARD_CUT_DETECTOR_CACHE: Any = None


def _get_p0_hard_cut_detector():
    """Muat `HardCutDetector` dari `scripts.rife_anime_pipeline_p0` secara lazy (zero torch import)."""
    global _HARD_CUT_DETECTOR_CACHE
    if _HARD_CUT_DETECTOR_CACHE is None:
        from scripts.rife_anime_pipeline_p0 import HardCutDetector

        _HARD_CUT_DETECTOR_CACHE = HardCutDetector()
    return _HARD_CUT_DETECTOR_CACHE


def _eval_hard_cut_pair(
    det: Any,
    f0_u8: np.ndarray,
    f1_u8: np.ndarray,
    prev_u8: Optional[np.ndarray] = None,
    next_u8: Optional[np.ndarray] = None,
):
    """Panggil `HardCutDetector.evaluate_pair` dengan konteks `prev`/`next` (fallback `.detect` untuk kompatibilitas)."""
    if hasattr(det, "evaluate_pair"):
        return det.evaluate_pair(f0_u8, f1_u8, prev_frame_u8=prev_u8, next_frame_u8=next_u8)
    return det.detect(f0_u8, f1_u8)


def detect_hard_cut_or_held(
    img_a: np.ndarray,
    img_b: np.ndarray,
    img_c: np.ndarray,
    adjacent_frames_u8: Optional[Mapping[int, np.ndarray]] = None,
    idx_a: Optional[int] = None,
    idx_c: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Deteksi hard cut memakai `HardCutDetector.evaluate_pair` dari P0 (#477, #486) serta frame tertahan
    (on-twos: B≈A atau B≈C), sembari menyimpan telemetri legacy `hist_corr_ac`/`mad_ac`:
      - Mode `contiguous_adjacent_window` (default `full1080p`): mengecek SETIAP batas bersebelahan
        `k -> k+1` untuk `k ∈ [idx_a .. idx_c - 1]` dengan konteks `prev=f[k-1]`, `next=f[k+2]` persis seperti P0.
      - Mode `triplet_3frame_context` (`patch576` / pemanggil 3-frame): mengecek batas `(A, B, next=C)`
        dan `(B, C, prev=A)` dengan konteks frame B.
    """
    mad_ac = float(np.mean(np.abs(img_a - img_c)))
    mad_ab = float(np.mean(np.abs(img_a - img_b)))
    mad_bc = float(np.mean(np.abs(img_b - img_c)))

    # Telemetri legacy: korelasi histogram 3 kanal (16 bin per kanal)
    h_a = np.concatenate([np.histogram(img_a[..., ch], bins=16, range=(0.0, 1.0))[0] for ch in range(3)]).astype(np.float64)
    h_c = np.concatenate([np.histogram(img_c[..., ch], bins=16, range=(0.0, 1.0))[0] for ch in range(3)]).astype(np.float64)
    h_a -= h_a.mean()
    h_c -= h_c.mean()
    denom = float(np.linalg.norm(h_a) * np.linalg.norm(h_c))
    hist_corr = float(np.dot(h_a, h_c) / denom) if denom > 1e-12 else 1.0
    legacy_is_hard_cut = bool(hist_corr < HARD_CUT_HIST_CORR_THRESH and mad_ac > HARD_CUT_MAD_THRESH)

    det = _get_p0_hard_cut_detector()
    cut_boundaries: List[int] = []
    any_flash = False
    first_cut_reason = ""
    last_reason = "continuous_shot"

    use_window = (
        adjacent_frames_u8 is not None
        and idx_a is not None
        and idx_c is not None
        and int(idx_c) > int(idx_a)
        and all(k in adjacent_frames_u8 for k in range(int(idx_a), int(idx_c) + 1))
    )
    if use_window:
        ia_i, ic_i = int(idx_a), int(idx_c)
        cut_check_mode = "contiguous_adjacent_window"
        n_pairs = ic_i - ia_i
        for k in range(ia_i, ic_i):
            dec = _eval_hard_cut_pair(
                det,
                adjacent_frames_u8[k],
                adjacent_frames_u8[k + 1],
                prev_u8=adjacent_frames_u8.get(k - 1),
                next_u8=adjacent_frames_u8.get(k + 2),
            )
            last_reason = str(dec.reason)
            if bool(dec.is_flash):
                any_flash = True
            if bool(dec.is_hard_cut):
                cut_boundaries.append(k)
                if not first_cut_reason:
                    first_cut_reason = str(dec.reason)
    else:
        cut_check_mode = "triplet_3frame_context"
        n_pairs = 2
        a_u8 = np.clip(np.rint(np.asarray(img_a, dtype=np.float32) * 255.0), 0, 255).astype(np.uint8)
        b_u8 = np.clip(np.rint(np.asarray(img_b, dtype=np.float32) * 255.0), 0, 255).astype(np.uint8)
        c_u8 = np.clip(np.rint(np.asarray(img_c, dtype=np.float32) * 255.0), 0, 255).astype(np.uint8)
        dec_ab = _eval_hard_cut_pair(det, a_u8, b_u8, prev_u8=None, next_u8=c_u8)
        dec_bc = _eval_hard_cut_pair(det, b_u8, c_u8, prev_u8=a_u8, next_u8=None)
        for b_idx, dec in ((0, dec_ab), (1, dec_bc)):
            last_reason = str(dec.reason)
            if bool(dec.is_flash):
                any_flash = True
            if bool(dec.is_hard_cut):
                cut_boundaries.append(b_idx)
                if not first_cut_reason:
                    first_cut_reason = str(dec.reason)

    is_hard_cut = len(cut_boundaries) > 0
    is_held = bool(mad_ab <= HELD_FRAME_MAD_THRESH or mad_bc <= HELD_FRAME_MAD_THRESH)
    return {
        "is_hard_cut": is_hard_cut,
        "legacy_is_hard_cut": legacy_is_hard_cut,
        "p0_is_flash": any_flash,
        "p0_cut_reason": first_cut_reason or last_reason,
        "cut_check_mode": cut_check_mode,
        "n_adjacent_pairs_checked": n_pairs,
        "cut_boundary_indices": cut_boundaries,
        "is_held": is_held,
        "is_hard_cut_or_held": bool(is_hard_cut or is_held),
        "hist_corr_ac": hist_corr,
        "mad_ac": mad_ac,
        "mad_ab": mad_ab,
        "mad_bc": mad_bc,
    }


def compute_fb_inconsistency_mask(
    flow_fwd: np.ndarray,
    flow_bwd: np.ndarray,
    px_thresh: float = FB_INCONSISTENT_PX_THRESH,
    rel_thresh: float = FB_INCONSISTENT_REL_THRESH,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Hitung error forward-backward `||f_fwd(x) + f_bwd(x + f_fwd(x))||_2` secara murni di NumPy.
    `flow_fwd`, `flow_bwd` berbentuk `[2, H, W]` (dx, dy).
    """
    _, h, w = flow_fwd.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x2 = np.clip(np.rint(xx + flow_fwd[0]).astype(np.int32), 0, w - 1)
    y2 = np.clip(np.rint(yy + flow_fwd[1]).astype(np.int32), 0, h - 1)
    bwd_at_fwd = np.stack([flow_bwd[0, y2, x2], flow_bwd[1, y2, x2]], axis=0)
    fb_err = np.sqrt(np.sum((flow_fwd + bwd_at_fwd) ** 2, axis=0))
    mag = np.sqrt(np.sum(flow_fwd ** 2, axis=0))
    inconsistent = fb_err > (float(px_thresh) + float(rel_thresh) * mag)
    return inconsistent.astype(bool), fb_err.astype(np.float32)


def classify_d0_exclusive(
    damaged_mask: np.ndarray,
    is_hard_cut_or_held: bool,
    fb_inconsistent: np.ndarray,
    flow_ac: np.ndarray,
    flow_ab: np.ndarray,
    photo_err_min: np.ndarray,
    valid_a: Optional[np.ndarray] = None,
    valid_c: Optional[np.ndarray] = None,
    err_ba: Optional[np.ndarray] = None,
    err_bc: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Partisi eksklusif berurutan D0 (jumlah 8 kategori SELALU 100% dari `damaged_mask`):
      1. hard_cut_or_held (cat_id=1)
      2a. one_sided_valid_source (cat_id=2): tepat satu sisi valid (FB konsisten & in-bounds) DAN cocok fotometrik
          di sisi valid tersebut -> diarahkan ke M_occ.
      2b. both_sides_failed_no_raft_match (cat_id=3): kedua sisi tidak valid DAN kedua error fotometrik > ambang
          -> masuk upper_bound M3.
      2c. unknown_fb_inconsistent (cat_id=4): sisa piksel ~(valid_a & valid_c).
      3. straight_non_midpoint (cat_id=5)
      4a. straight_near_midpoint_rife_miss (cat_id=6)
      4b. curved_or_pose (cat_id=7)
      5. no_matching_source (cat_id=8): valid_a & valid_c namun (~match_a) & (~match_c) -> lower_bound M3.
    """
    dmg = np.asarray(damaged_mask, dtype=bool)
    h, w = dmg.shape
    cat_map = np.zeros((h, w), dtype=np.uint8)
    remaining = dmg.copy()

    # (1) hard_cut_or_held
    if bool(is_hard_cut_or_held):
        c1 = remaining.copy()
    else:
        c1 = np.zeros((h, w), dtype=bool)
    cat_map[c1] = 1
    remaining &= ~c1

    # Validitas per sisi & kecocokan fotometrik per sisi (#472/#475/#482)
    fb_inc_arr = np.asarray(fb_inconsistent, dtype=bool)
    va = (~fb_inc_arr) if valid_a is None else np.asarray(valid_a, dtype=bool)
    vc = (~fb_inc_arr) if valid_c is None else np.asarray(valid_c, dtype=bool)
    eba = np.asarray(photo_err_min if err_ba is None else err_ba, dtype=np.float32)
    ebc = np.asarray(photo_err_min if err_bc is None else err_bc, dtype=np.float32)

    match_a = eba <= float(NO_SOURCE_PHOTO_THRESH)
    match_c = ebc <= float(NO_SOURCE_PHOTO_THRESH)
    not_both_valid = ~(va & vc)

    # (2a) one_sided_valid_source: tepat satu sisi valid & sisi valid itu sendiri cocok fotometrik
    one_sided = va ^ vc
    valid_side_matches = (va & match_a) | (vc & match_c)
    c2a = remaining & one_sided & valid_side_matches
    cat_map[c2a] = 2
    remaining &= ~c2a

    # (2b) both_sides_failed_no_raft_match: kedua sisi tidak valid & kedua sisi tidak cocok fotometrik
    c2b = remaining & (~va) & (~vc) & (~match_a) & (~match_c)
    cat_map[c2b] = 3
    remaining &= ~c2b

    # (2c) unknown_fb_inconsistent: sisa piksel yang tidak valid di kedua sisi
    c2c = remaining & not_both_valid
    cat_map[c2c] = 4
    remaining &= ~c2c

    # Cek sumber cocok pada piksel yang valid di kedua sisi (va & vc)
    has_source = match_a | match_c

    # Proyeksi flow_ab terhadap flow_ac untuk memisahkan lurus vs melengkung & midpoint vs non-midpoint
    fac = np.asarray(flow_ac, dtype=np.float32)
    fab = np.asarray(flow_ab, dtype=np.float32)
    ac_norm2 = np.sum(fac * fac, axis=0)
    dot = np.sum(fab * fac, axis=0)
    proj_alpha = np.where(ac_norm2 > 1e-6, dot / np.maximum(ac_norm2, 1e-6), 0.5)
    proj_vec = fac * proj_alpha[None, :, :]
    perp_err = np.sqrt(np.sum((fab - proj_vec) ** 2, axis=0))

    is_straight = (perp_err <= float(CURVED_PERP_PX_THRESH)) & (proj_alpha >= 0.0) & (proj_alpha <= 1.0)
    is_near_mid = np.abs(proj_alpha - 0.5) <= float(NEAR_MIDPOINT_TOL)

    # (3) straight_non_midpoint
    c3 = remaining & has_source & is_straight & (~is_near_mid)
    cat_map[c3] = 5
    remaining &= ~c3

    # (4a) straight_near_midpoint_rife_miss
    c4a = remaining & has_source & is_straight & is_near_mid
    cat_map[c4a] = 6
    remaining &= ~c4a

    # (4b) curved_or_pose
    c4b = remaining & has_source & (~is_straight)
    cat_map[c4b] = 7
    remaining &= ~c4b

    # (5) no_matching_source (va & vc namun tidak ada sumber cocok di A maupun C)
    c5 = remaining.copy()
    cat_map[c5] = 8
    remaining &= ~c5

    counts = {
        "hard_cut_or_held": int(c1.sum()),
        "one_sided_valid_source": int(c2a.sum()),
        "both_sides_failed_no_raft_match": int(c2b.sum()),
        "unknown_fb_inconsistent": int(c2c.sum()),
        "straight_non_midpoint": int(c3.sum()),
        "straight_near_midpoint_rife_miss": int(c4a.sum()),
        "curved_or_pose": int(c4b.sum()),
        "no_matching_source": int(c5.sum()),
    }
    n_damaged = int(dmg.sum())
    n_interpolable_damaged = int((dmg & (~c1)).sum())
    shares_all = {k: (float(v) / float(n_damaged) if n_damaged > 0 else 0.0) for k, v in counts.items()}
    return {
        "cat_map": cat_map,
        "counts": counts,
        "shares_all": shares_all,
        "n_damaged": n_damaged,
        "n_interpolable_damaged": n_interpolable_damaged,
        "proj_alpha": proj_alpha.astype(np.float32),
        "perp_err": perp_err.astype(np.float32),
    }


# ----------------------------------------------------------------------------- D1: Cincin Halo 8–32 px & Line-Art Edge Error


def _binary_dilate_box(mask: np.ndarray, radius: int) -> np.ndarray:
    """Dilasi biner murni NumPy memakai integral image (O(H*W), bebas dependensi SciPy/OpenCV)."""
    m = np.asarray(mask, dtype=np.int32)
    r = int(radius)
    if r <= 0:
        return m.astype(bool)
    h, w = m.shape
    pad = np.pad(m, ((r, r), (r, r)), mode="constant", constant_values=0)
    ii = np.pad(pad, ((1, 0), (1, 0)), mode="constant", constant_values=0).cumsum(axis=0).cumsum(axis=1)
    y0, x0 = 0, 0
    win = 2 * r + 1
    s = ii[y0 + win : y0 + win + h, x0 + win : x0 + win + w] - ii[y0 : y0 + h, x0 + win : x0 + win + w] - ii[y0 + win : y0 + win + h, x0 : x0 + w] + ii[y0 : y0 + h, x0 : x0 + w]
    return s > 0


def build_halo_and_far_bg_masks(
    alpha_01: np.ndarray,
    char_thresh: float = CHAR_ALPHA_THRESH,
    ring_min_px: int = HALO_RING_MIN_PX,
    ring_max_px: int = HALO_RING_MAX_PX,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bangun (char_mask, halo_ring_8_32px, far_bg_mask) pada resolusi asli."""
    char_mask = np.asarray(alpha_01, dtype=np.float32) >= float(char_thresh)
    inner = _binary_dilate_box(char_mask, int(ring_min_px))
    outer = _binary_dilate_box(char_mask, int(ring_max_px))
    halo_ring = outer & (~inner)
    far_bg = ~outer
    return char_mask, halo_ring, far_bg


def compute_sobel_edge_error(pred_rgb: np.ndarray, gt_rgb: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """Ukur galat tepi Sobel (ketajaman line-art) antara `pred_rgb` dan `gt_rgb` dalam `[0,1]`."""
    def _sobel_mag(img: np.ndarray) -> np.ndarray:
        gray = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
        p = np.pad(gray, 1, mode="edge")
        gx = (p[:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:]) - (p[:-2, :-2] + 2.0 * p[1:-1, :-2] + p[2:, :-2])
        gy = (p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]) - (p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:])
        return np.sqrt(gx * gx + gy * gy + 1e-12)

    diff = np.abs(_sobel_mag(pred_rgb) - _sobel_mag(gt_rgb))
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if not np.any(m):
            return float("nan")
        return float(diff[m].mean())
    return float(diff.mean())


def compute_mask_oracle_pred(w0: np.ndarray, w1: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Proksi D1a: mask oracle optimal per piksel pada W0 & W1 yang dibekukan (proyeksi linear terklem [0,1])."""
    d = w0 - w1
    num = np.sum((gt - w1) * d, axis=-1, keepdims=True)
    den = np.sum(d * d, axis=-1, keepdims=True)
    alpha = np.where(den > 1e-8, num / np.maximum(den, 1e-8), 0.5)
    alpha = np.clip(alpha, 0.0, 1.0)
    return np.clip(alpha * w0 + (1.0 - alpha) * w1, 0.0, 1.0).astype(np.float32)


def expected_train_alpha_path(nobg_root: Path, row: Mapping[str, Any]) -> Path:
    """Resolve path alpha Train nyata di `05_PATCHES_V3_NOBG/_alpha/<Series_Group_ID>/<clip_id>/<triplet_id>_alpha_B.png`."""
    sg = str(row["Series_Group_ID"]).strip()
    cid = str(row["clip_id"]).strip()
    tid = str(row["triplet_id"]).strip()
    alpha_root = Path(nobg_root) / "_alpha"
    p = alpha_root / sg / cid / f"{tid}_alpha_B.png"
    return assert_train_only_alpha_path(p, allowed_alpha_root=alpha_root)


def place_crop_alpha_on_canvas(
    alpha_crop: np.ndarray,
    canvas_hw: Tuple[int, int],
    x0: int,
    y0: int,
    crop_size: Optional[int] = None,
) -> np.ndarray:
    """
    Tempatkan masker alpha crop (`576x576`) pada kanvas frame penuh (`1080x1920`) di `(x0, y0)`
    untuk menghitung cincin halo luar `8-32 px` vs latar jauh pada resolusi asli.
    """
    ch, cw = int(canvas_hw[0]), int(canvas_hw[1])
    arr = np.asarray(alpha_crop, dtype=np.float32)
    if crop_size is not None and arr.shape != (int(crop_size), int(crop_size)):
        im = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8)).resize(
            (int(crop_size), int(crop_size)), Image.BILINEAR
        )
        arr = np.asarray(im, dtype=np.float32) / 255.0
    ah, aw = arr.shape
    canvas = np.zeros((ch, cw), dtype=np.float32)
    ix0, iy0 = int(x0), int(y0)
    dx0, dy0 = max(0, ix0), max(0, iy0)
    dx1, dy1 = min(cw, ix0 + aw), min(ch, iy0 + ah)
    if dx1 > dx0 and dy1 > dy0:
        sx0, sy0 = dx0 - ix0, dy0 - iy0
        canvas[dy0:dy1, dx0:dx1] = arr[sy0 : sy0 + (dy1 - dy0), sx0 : sx0 + (dx1 - dx0)]
    return canvas


def resolve_source_clip_path(data_root: Path, row: Mapping[str, Any]) -> Path:
    """
    Resolve video sumber 1080p dengan pengikatan ketat provenance Train v3 (#459):
    hasil path WAJIB berada di dalam `(data_root / 02_CLIPS_APPROVED/clips / <Series_Group_ID>).resolve()`
    dengan `Series_Group_ID in TRAIN_V3_SERIES`. Menolak Val/Test/eksternal/traversal dengan `ValueError`.
    """
    data_root = Path(data_root).resolve()
    sg = str(row.get("Series_Group_ID") or "").strip().upper()
    cid = str(row.get("clip_id") or "").strip()
    if sg not in TRAIN_V3_SERIES:
        raise ValueError(f"Seri bukan Train v3 terverifikasi pada resolve_source_clip_path: {sg!r}")
    if not cid or ".." in cid.replace("\\", "/").split("/"):
        raise ValueError(f"clip_id tidak valid atau mengandung traversal: {cid!r}")

    allowed_series_dir = (data_root / DEFAULT_CLIPS_ROOT_REL / sg).resolve()
    primary = (allowed_series_dir / f"{cid}.mp4").resolve()
    if primary.parent != allowed_series_dir:
        raise ValueError(f"Path klip keluar dari direktori seri Train yang diizinkan: {primary}")
    if primary.is_file():
        return primary

    vrel = str(row.get("video_path") or "").strip()
    if vrel:
        low = vrel.replace("\\", "/").lower()
        for tok in FORBIDDEN_PATH_TOKENS:
            if tok in low:
                raise ValueError(f"Token terlarang {tok!r} pada video_path={vrel!r}")
        if ".." in vrel.replace("\\", "/").split("/"):
            raise ValueError(f"Path traversal '..' terlarang pada video_path={vrel!r}")
        vp = Path(vrel)
        if not vp.is_absolute():
            vp = data_root / vp
        vp_res = vp.resolve()
        if vp_res.parent != allowed_series_dir or vp_res.stem != cid:
            raise ValueError(
                f"video_path {vp_res} tidak cocok dengan direktori seri ({allowed_series_dir}) atau clip_id ({cid!r})"
            )
        if vp_res.is_file():
            return vp_res
    return primary


def fuse_crop_alpha_with_full_seg(
    full_seg_alpha: np.ndarray,
    crop_alpha: Optional[np.ndarray],
    x0: int,
    y0: int,
    crop_size: Optional[int] = None,
) -> np.ndarray:
    """
    Fusi segmentasi penuh 1080p di luar crop dengan alpha pilot 576x576 di dalam `(x0, y0, crop_size)`
    sehingga tubuh karakter yang menyentuh tepi crop tetap terdeteksi sebagai karakter (bukan halo/latar jauh).
    """
    out = np.asarray(full_seg_alpha, dtype=np.float32).copy()
    if crop_alpha is None:
        return out
    ch, cw = out.shape
    arr = np.asarray(crop_alpha, dtype=np.float32)
    if crop_size is not None and arr.shape != (int(crop_size), int(crop_size)):
        im = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8)).resize(
            (int(crop_size), int(crop_size)), Image.BILINEAR
        )
        arr = np.asarray(im, dtype=np.float32) / 255.0
    ah, aw = arr.shape
    ix0, iy0 = int(x0), int(y0)
    dx0, dy0 = max(0, ix0), max(0, iy0)
    dx1, dy1 = min(cw, ix0 + aw), min(ch, iy0 + ah)
    if dx1 > dx0 and dy1 > dy0:
        sx0, sy0 = dx0 - ix0, dy0 - iy0
        out[dy0:dy1, dx0:dx1] = arr[sy0 : sy0 + (dy1 - dy0), sx0 : sx0 + (dx1 - dx0)]
    return out


def compute_grid_b_photo_errors(
    img_a: np.ndarray,
    img_b: np.ndarray,
    img_c: np.ndarray,
    flow_ba: np.ndarray,
    flow_bc: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Hitung error fotometrik L1 dari B->A dan B->C pada grid B beserta masker `in_bounds_a` & `in_bounds_c` (#482).
    Piksel yang keluar batas frame diberi error `np.inf` agar piksel tepi terklem tidak pernah dianggap sumber cocok.
    """
    h, w, _ = img_b.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    tx_a = xx + flow_ba[0]
    ty_a = yy + flow_ba[1]
    tx_c = xx + flow_bc[0]
    ty_c = yy + flow_bc[1]

    in_bounds_a = (tx_a >= 0.0) & (tx_a <= float(w - 1)) & (ty_a >= 0.0) & (ty_a <= float(h - 1))
    in_bounds_c = (tx_c >= 0.0) & (tx_c <= float(w - 1)) & (ty_c >= 0.0) & (ty_c <= float(h - 1))

    ax = np.clip(np.rint(tx_a).astype(np.int32), 0, w - 1)
    ay = np.clip(np.rint(ty_a).astype(np.int32), 0, h - 1)
    cx = np.clip(np.rint(tx_c).astype(np.int32), 0, w - 1)
    cy = np.clip(np.rint(ty_c).astype(np.int32), 0, h - 1)

    err_ba = np.mean(np.abs(img_b - img_a[ay, ax]), axis=-1).astype(np.float32)
    err_bc = np.mean(np.abs(img_b - img_c[cy, cx]), axis=-1).astype(np.float32)
    err_ba = np.where(in_bounds_a, err_ba, np.float32(np.inf))
    err_bc = np.where(in_bounds_c, err_bc, np.float32(np.inf))
    photo_err_min = np.minimum(err_ba, err_bc).astype(np.float32)
    return {
        "err_ba": err_ba,
        "err_bc": err_bc,
        "photo_err_min": photo_err_min,
        "in_bounds_a": in_bounds_a.astype(bool),
        "in_bounds_c": in_bounds_c.astype(bool),
    }


def compute_grid_b_d0_and_tmap(
    damaged_mask: np.ndarray,
    is_hard_cut_or_held: bool,
    flow_ba: np.ndarray,
    flow_ab: np.ndarray,
    flow_bc: np.ndarray,
    flow_cb: np.ndarray,
    photo_err_min: np.ndarray,
    err_ba: Optional[np.ndarray] = None,
    err_bc: Optional[np.ndarray] = None,
    in_bounds_a: Optional[np.ndarray] = None,
    in_bounds_c: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Hitung D0 (8 kategori eksklusif) dan peta fase `t_map` (D3) 100% pada **grid frame B**:
      - Validitas per sisi: `valid_a = (~fb_ba) & in_bounds_a`, `valid_c = (~fb_bc) & in_bounds_c`.
      - Piksel keluar batas frame (`~in_bounds_*`) error fotometriknya dianggap `np.inf` (#482).
      - `fac = flow_bc - flow_ba`, `fab = -flow_ba` (keduanya berjangkar di grid B).
      - `t_map = |f_ba| / (|f_ba| + |f_bc|)` HANYA pada piksel `valid_a & valid_c` yang kolinear & bersumber cocok;
        pada piksel inkonsisten / keluar batas / non-kolinear / tanpa sumber, kunci `t_map = 0.5`.
    """
    _, h, w = flow_ba.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if in_bounds_a is None:
        tx_a = xx + flow_ba[0]
        ty_a = yy + flow_ba[1]
        in_bounds_a = (tx_a >= 0.0) & (tx_a <= float(w - 1)) & (ty_a >= 0.0) & (ty_a <= float(h - 1))
    else:
        in_bounds_a = np.asarray(in_bounds_a, dtype=bool)
    if in_bounds_c is None:
        tx_c = xx + flow_bc[0]
        ty_c = yy + flow_bc[1]
        in_bounds_c = (tx_c >= 0.0) & (tx_c <= float(w - 1)) & (ty_c >= 0.0) & (ty_c <= float(h - 1))
    else:
        in_bounds_c = np.asarray(in_bounds_c, dtype=bool)

    fb_ba, _ = compute_fb_inconsistency_mask(flow_ba, flow_ab)
    fb_bc, _ = compute_fb_inconsistency_mask(flow_bc, flow_cb)
    valid_a = (~fb_ba) & in_bounds_a
    valid_c = (~fb_bc) & in_bounds_c
    fb_inc_b = ~(valid_a & valid_c)

    eba = np.where(in_bounds_a, np.asarray(photo_err_min if err_ba is None else err_ba, dtype=np.float32), np.float32(np.inf))
    ebc = np.where(in_bounds_c, np.asarray(photo_err_min if err_bc is None else err_bc, dtype=np.float32), np.float32(np.inf))
    pmin = np.minimum(eba, ebc).astype(np.float32)

    fac_b = np.asarray(flow_bc, dtype=np.float32) - np.asarray(flow_ba, dtype=np.float32)
    fab_b = -np.asarray(flow_ba, dtype=np.float32)

    d0 = classify_d0_exclusive(
        damaged_mask=damaged_mask,
        is_hard_cut_or_held=is_hard_cut_or_held,
        fb_inconsistent=fb_inc_b,
        flow_ac=fac_b,
        flow_ab=fab_b,
        photo_err_min=pmin,
        valid_a=valid_a,
        valid_c=valid_c,
        err_ba=eba,
        err_bc=ebc,
    )

    mag_ba = np.sqrt(np.sum(np.asarray(flow_ba, dtype=np.float32) ** 2, axis=0))
    mag_bc = np.sqrt(np.sum(np.asarray(flow_bc, dtype=np.float32) ** 2, axis=0))
    denom = mag_ba + mag_bc
    t_scalar = np.where(denom > 1e-6, mag_ba / np.maximum(denom, 1e-6), 0.5).astype(np.float32)

    has_source = pmin <= float(NO_SOURCE_PHOTO_THRESH)
    is_collinear = (d0["perp_err"] <= float(CURVED_PERP_PX_THRESH)) & (d0["proj_alpha"] >= 0.0) & (d0["proj_alpha"] <= 1.0)
    valid_t = valid_a & valid_c & is_collinear & has_source
    t_map = np.where(valid_t, np.clip(t_scalar, 0.0, 1.0), 0.5).astype(np.float32)

    d0["fb_inconsistent_b"] = fb_inc_b
    d0["valid_a"] = valid_a
    d0["valid_c"] = valid_c
    d0["in_bounds_a"] = in_bounds_a
    d0["in_bounds_c"] = in_bounds_c
    d0["t_map"] = t_map
    return d0


def _default_decode_window_1080p(
    data_root: Path,
    row: Mapping[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[int, np.ndarray]]:
    """
    Dekode jendela frame sumber kontigu `[max(0, idx_A - 1) .. idx_C + 1]` (BT.709 RGB uint8) dalam 1-pass
    dari klip 1080p sumber (#486), mengembalikan `(img_a_f32, img_b_f32, img_c_f32, frames_u8_dict)`.
    Bila `idx_C + 1` melampaui akhir klip, otomatis mundur ke `[max(0, idx_A - 1) .. idx_C]`.
    """
    clip_p = resolve_source_clip_path(data_root, row)
    if not clip_p.is_file():
        raise FileNotFoundError(f"Video sumber 1080p tidak ditemukan: {clip_p}")
    ia, ib, ic = int(row["idx_A"]), int(row["idx_B"]), int(row["idx_C"])
    start_idx = max(0, ia - 1)
    lib08e = importlib.import_module("scripts.08e_run_dospem_nobg_ft_pilot")
    want_with_next = list(range(start_idx, ic + 2))
    try:
        frames_u8 = lib08e._decode_selected_frames_bt709(clip_p, want_with_next)
    except RuntimeError as exc:
        if "Short decode" not in str(exc):
            raise
        frames_u8 = lib08e._decode_selected_frames_bt709(clip_p, list(range(start_idx, ic + 1)))
    return (
        frames_u8[ia].astype(np.float32) / 255.0,
        frames_u8[ib].astype(np.float32) / 255.0,
        frames_u8[ic].astype(np.float32) / 255.0,
        frames_u8,
    )


def _default_decode_triplet_1080p(
    data_root: Path,
    row: Mapping[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dekode frame penuh `idx_A, idx_B, idx_C` (BT.709 RGB float32 [0,1]) dari klip 1080p sumber."""
    fa, fb, fc, _ = _default_decode_window_1080p(data_root, row)
    return fa, fb, fc


def _forward_soft_splat_flow_to_t(
    src_flow: np.ndarray,
    disp_to_t: np.ndarray,
    src_conf: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Proyeksikan `src_flow` (`[2, H, W]`) dari grid sumber ke grid waktu target `t` via forward bilinear splatting
    berbobot `src_conf`. Mengembalikan `(splatted_flow [2,H,W], weight_sum [H,W], conflict_std [H,W])`.
    """
    _, h, w = src_flow.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    tx = xx + disp_to_t[0]
    ty = yy + disp_to_t[1]

    x0 = np.floor(tx).astype(np.int32)
    y0 = np.floor(ty).astype(np.int32)
    wx1 = tx - x0
    wy1 = ty - y0
    wx0 = 1.0 - wx1
    wy0 = 1.0 - wy1

    w_acc = np.zeros((h, w), dtype=np.float32)
    fx_acc = np.zeros((h, w), dtype=np.float32)
    fy_acc = np.zeros((h, w), dtype=np.float32)
    fx2_acc = np.zeros((h, w), dtype=np.float32)
    fy2_acc = np.zeros((h, w), dtype=np.float32)

    fx_s = src_flow[0].astype(np.float32)
    fy_s = src_flow[1].astype(np.float32)
    c_s = np.clip(src_conf.astype(np.float32), 0.0, 1.0)

    for dy, wy in ((0, wy0), (1, wy1)):
        for dx, wx in ((0, wx0), (1, wx1)):
            nx = x0 + dx
            ny = y0 + dy
            valid = (nx >= 0) & (nx < w) & (ny >= 0) & (ny < h) & (c_s > 1e-6)
            if not np.any(valid):
                continue
            wt = (c_s * wx * wy)[valid]
            vx = nx[valid]
            vy = ny[valid]
            sfx = fx_s[valid]
            sfy = fy_s[valid]
            np.add.at(w_acc, (vy, vx), wt)
            np.add.at(fx_acc, (vy, vx), wt * sfx)
            np.add.at(fy_acc, (vy, vx), wt * sfy)
            np.add.at(fx2_acc, (vy, vx), wt * sfx * sfx)
            np.add.at(fy2_acc, (vy, vx), wt * sfy * sfy)

    denom = np.maximum(w_acc, 1e-6)
    mx = np.where(w_acc > 1e-6, fx_acc / denom, 0.0).astype(np.float32)
    my = np.where(w_acc > 1e-6, fy_acc / denom, 0.0).astype(np.float32)
    var_x = np.where(w_acc > 1e-6, np.maximum(0.0, fx2_acc / denom - mx * mx), 0.0)
    var_y = np.where(w_acc > 1e-6, np.maximum(0.0, fy2_acc / denom - my * my), 0.0)
    conflict_std = np.sqrt(var_x + var_y).astype(np.float32)
    return np.stack([mx, my], axis=0), w_acc, conflict_std


def prepare_global_matching_flow_candidate(
    flow_ac: np.ndarray,
    flow_ca: np.ndarray,
    t: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Proksi D2 tanpa GT pada **grid waktu target `t`**:
      - Memproyeksikan `-t * flow_ac` (dari grid A) dan `-(1-t) * flow_ca` (dari grid C) ke grid `t`
        via forward soft-splatting.
      - Menurunkan keyakinan (`conf`) pada **lubang (holes)** tempat `w_acc` mendekati 0
        maupun **konflik proyeksi** (`conflict_std > 0`) sebelum blending flow tergerbang keyakinan
        (`flow = (1-conf)*flow0 + conf*ext_flow`) ke `block1..4`.
    """
    inc_ac, err_ac = compute_fb_inconsistency_mask(flow_ac, flow_ca)
    inc_ca, err_ca = compute_fb_inconsistency_mask(flow_ca, flow_ac)
    conf_a = np.exp(-err_ac / max(1.0, FB_INCONSISTENT_PX_THRESH)).astype(np.float32)
    conf_c = np.exp(-err_ca / max(1.0, FB_INCONSISTENT_PX_THRESH)).astype(np.float32)
    conf_a[inc_ac] = 0.0
    conf_c[inc_ca] = 0.0

    tf = float(t)
    f_t0, w_a, std_a = _forward_soft_splat_flow_to_t(-tf * flow_ac, tf * flow_ac, conf_a)
    f_t1, w_c, std_c = _forward_soft_splat_flow_to_t(-(1.0 - tf) * flow_ca, (1.0 - tf) * flow_ca, conf_c)

    # Turunkan keyakinan pada lubang (w_a/w_c kecil) dan konflik proyeksi (std_a/std_c besar)
    hole_factor = np.minimum(np.clip(w_a, 0.0, 1.0), np.clip(w_c, 0.0, 1.0))
    conflict_factor = np.exp(-np.sqrt(std_a * std_a + std_c * std_c) / 2.0).astype(np.float32)
    conf_t = np.clip(hole_factor * conflict_factor, 0.0, 1.0).astype(np.float32)

    ext_flow = np.concatenate([f_t0, f_t1], axis=0).astype(np.float32)
    return ext_flow, conf_t


def compute_global_matching_proxy(
    img_a: np.ndarray,
    img_c: np.ndarray,
    rife_fn: Callable[..., Dict[str, np.ndarray]],
    flow_ac: np.ndarray,
    flow_ca: np.ndarray,
    t: float = 0.5,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """
    Proksi D2 (tanpa GT, blending flow tergerbang keyakinan di grid `t`): mengembalikan `(d2_out_dict, conf_t)`
    sehingga `d2_out["w0"]` & `d2_out["w1"]` bisa dipakai bersama mask-oracle untuk gerbang M3.
    """
    ext_flow, conf = prepare_global_matching_flow_candidate(flow_ac, flow_ca, t=t)
    out = rife_fn(
        img_a,
        img_c,
        float(t),
        "bilinear",
        "bilinear",
        external_flow=ext_flow,
        external_flow_conf=conf,
    )
    return out, conf


# ----------------------------------------------------------------------------- Matriks Keputusan Seragam & Bootstrap CI 95% per Klip


def compute_proxy_recovery_stats(
    base_lpips_map: np.ndarray,
    proxy_lpips_map: np.ndarray,
    interpolable_damaged_mask: np.ndarray,
    clean_mask: np.ndarray,
    rel_drop_thresh: float = RECOVERED_REL_DROP,
) -> Dict[str, Any]:
    """Hitung jumlah piksel rusak interpolabel yang pulih (error turun >= 20%) & delta LPIPS area bersih."""
    bmap = np.asarray(base_lpips_map, dtype=np.float32)
    pmap = np.asarray(proxy_lpips_map, dtype=np.float32)
    idmg = np.asarray(interpolable_damaged_mask, dtype=bool)
    cln = np.asarray(clean_mask, dtype=bool)

    n_idmg = int(idmg.sum())
    if n_idmg > 0:
        rel_drop = (bmap[idmg] - pmap[idmg]) / np.maximum(bmap[idmg], 1e-6)
        n_rec = int(np.sum(rel_drop >= float(rel_drop_thresh)))
    else:
        n_rec = 0

    clean_delta = float(np.mean(pmap[cln] - bmap[cln])) if np.any(cln) else 0.0
    return {
        "n_interpolable_damaged": n_idmg,
        "n_recovered": n_rec,
        "recovery_rate": float(n_rec) / float(n_idmg) if n_idmg > 0 else 0.0,
        "clean_lpips_delta": clean_delta,
    }


def clip_clustered_ratio_bootstrap(
    records: Sequence[Mapping[str, Any]],
    num_key: str,
    den_key: str,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_B,
    seed: int = 42,
) -> Dict[str, Any]:
    """Bootstrap klaster per `clip_id` deterministik untuk rasio agregat `sum(num) / sum(den)`."""
    by_clip: Dict[str, Tuple[float, float]] = {}
    for r in records:
        cid = str(r["clip_id"])
        nu, de = by_clip.get(cid, (0.0, 0.0))
        by_clip[cid] = (nu + float(r.get(num_key, 0.0)), de + float(r.get(den_key, 0.0)))

    cids = sorted(by_clip.keys())
    n_clusters = len(cids)
    nums = np.array([by_clip[c][0] for c in cids], dtype=np.float64)
    dens = np.array([by_clip[c][1] for c in cids], dtype=np.float64)
    tot_den = float(dens.sum())
    point = float(nums.sum() / tot_den) if tot_den > 0 else 0.0
    if n_clusters == 0 or tot_den <= 0:
        return {"point": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n_clusters": n_clusters}

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n_clusters, size=(int(n_bootstrap), n_clusters))
    b_num = nums[idx].sum(axis=1)
    b_den = dens[idx].sum(axis=1)
    valid = b_den > 0
    if not np.any(valid):
        return {"point": point, "ci_lo": point, "ci_hi": point, "n_clusters": n_clusters}
    ratios = b_num[valid] / b_den[valid]
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return {"point": float(point), "ci_lo": float(lo), "ci_hi": float(hi), "n_clusters": n_clusters}


def evaluate_decision_eligibility(
    per_sample_records: Sequence[Mapping[str, Any]],
    source_mode: str = "full1080p",
) -> Dict[str, Any]:
    """
    Gerbang kelayakan keputusan Milestone 2 (#461):
    `PROCEED_MILESTONE_2`/`STOP_NO_MODULE_PASSED` HANYA sah bila:
      1. `source_mode == "full1080p"`
      2. `60 <= n_samples <= 100`
      3. Seluruh 10 `TRAIN_V3_SERIES` hadir
      4. `n_good_controls > 0`
    """
    n_samples = len(per_sample_records)
    present_series = {
        str(r.get("Series_Group_ID") or "").strip().upper()
        for r in per_sample_records
        if str(r.get("Series_Group_ID") or "").strip()
    }
    missing_series = sorted(TRAIN_V3_SERIES - present_series)
    n_good_controls = sum(
        1 for r in per_sample_records if str(r.get("diag_role") or "").strip() == "good_control"
    )

    reasons: List[str] = []
    if source_mode != "full1080p":
        reasons.append(f"source_mode={source_mode!r} (wajib 'full1080p')")
    if not (OFFICIAL_MIN_SAMPLES <= n_samples <= OFFICIAL_MAX_SAMPLES):
        reasons.append(f"n_samples={n_samples} (wajib {OFFICIAL_MIN_SAMPLES}..{OFFICIAL_MAX_SAMPLES})")
    if missing_series:
        reasons.append(f"seri_train_belum_lengkap ({len(present_series)}/10; kurang: {missing_series})")
    if n_good_controls <= 0:
        reasons.append("n_good_controls=0 (wajib > 0)")

    return {
        "decision_eligible": len(reasons) == 0,
        "ineligible_reasons": reasons,
        "checks": {
            "source_mode": source_mode,
            "n_samples": n_samples,
            "n_series_present": len(present_series & TRAIN_V3_SERIES),
            "missing_series": missing_series,
            "n_good_controls": n_good_controls,
        },
    }


def evaluate_diagnosis_matrix(
    per_sample_records: Sequence[Mapping[str, Any]],
    proxy_modules: Sequence[str],
    n_bootstrap: int = DEFAULT_BOOTSTRAP_B,
    seed: int = 42,
    source_mode: str = "full1080p",
    enforce_official_gate: bool = True,
) -> Dict[str, Any]:
    """
    Evaluasi Matriks Keputusan Seragam Anti-Bias (seluruh penyebut mengecualikan `hard_cut_or_held`):
      - Modul berproksi lolos iff: recovery >= 10% AND CI95_lo > 5% AND clean_lpips_delta <= +0.001.
      - Setiap modul ditandai eksplisit `proxy_uses_gt` & `label` (`ORACLE` vs `NO_GT_PROXY`, #476).
      - Sintesis (`M3_occlusion_gated_synthesis`) dievaluasi sebagai rentang jujur (#472/#475):
          * `lower_bound`: sisa `cat_5 (no_matching_source)` saja.
          * `upper_bound`: sisa `cat_5 + 2b (both_sides_failed_no_raft_match)`.
          * Lolos otomatis (`passed=True`, `m3_status="PASSED"`) HANYA jika `lower_bound` memenuhi
            `>= 10%` & `CI95_lo > 5%`. Bila hanya `upper_bound` yang memenuhi -> `passed=False`,
            `m3_status="AMBIGUOUS_NEEDS_VISUAL_REVIEW"`. Lainnya -> `m3_status="FAILED"`.
      - Gerbang kelayakan resmi (#461): bila `enforce_official_gate=True` dan tidak memenuhi syarat resmi
        (`full1080p`, 60–100 sampel, 10/10 seri Train, `n_good_controls > 0`), `status` dikunci menjadi
        `NON_OFFICIAL_SMOKE_ONLY` dan keputusan mentah dicatat di `raw_status`.
    """
    mod_results: Dict[str, Any] = {}
    passed: List[str] = []

    for m_idx, mod in enumerate(proxy_modules):
        boot = clip_clustered_ratio_bootstrap(
            per_sample_records,
            num_key=f"{mod}__n_recovered",
            den_key="n_interpolable_damaged",
            n_bootstrap=n_bootstrap,
            seed=int(seed) + m_idx * 97,
        )
        clean_deltas = [
            float(r[f"{mod}__clean_lpips_delta"])
            for r in per_sample_records
            if f"{mod}__clean_lpips_delta" in r and math.isfinite(float(r[f"{mod}__clean_lpips_delta"]))
        ]
        mean_clean_delta = float(np.mean(clean_deltas)) if clean_deltas else 0.0
        ok = bool(
            boot["point"] >= MATRIX_RECOVERY_MIN
            and boot["ci_lo"] > MATRIX_CI95_LO_MIN
            and mean_clean_delta <= MATRIX_CLEAN_LPIPS_MAX_DEGRADE
        )
        meta = PROXY_MODULE_META.get(mod, {"proxy_uses_gt": False, "label": "NO_GT_PROXY"})
        mod_results[mod] = {
            "type": "proxy_module",
            "proxy_uses_gt": bool(meta["proxy_uses_gt"]),
            "label": str(meta["label"]),
            "recovery_rate": boot["point"],
            "ci95_lo": boot["ci_lo"],
            "ci95_hi": boot["ci_hi"],
            "n_clusters": boot["n_clusters"],
            "clean_lpips_delta": mean_clean_delta,
            "passed": ok,
        }
        if ok:
            passed.append(mod)

    # Sintesis bergerbang oklusi (M3): rentang jujur lower_bound (cat_5) vs upper_bound (cat_5 + 2b)
    synth_lo_boot = clip_clustered_ratio_bootstrap(
        per_sample_records,
        num_key="residual_no_source_after_flow_mask",
        den_key="n_interpolable_damaged",
        n_bootstrap=n_bootstrap,
        seed=int(seed) + 7919,
    )
    has_upper_key = any("residual_no_source_upper_after_flow_mask" in r for r in per_sample_records)
    upper_key = "residual_no_source_upper_after_flow_mask" if has_upper_key else "residual_no_source_after_flow_mask"
    synth_hi_boot = clip_clustered_ratio_bootstrap(
        per_sample_records,
        num_key=upper_key,
        den_key="n_interpolable_damaged",
        n_bootstrap=n_bootstrap,
        seed=int(seed) + 7927,
    )
    lo_ok = bool(
        synth_lo_boot["point"] >= SYNTHESIS_RESIDUAL_MIN
        and synth_lo_boot["ci_lo"] > SYNTHESIS_CI95_LO_MIN
    )
    hi_ok = bool(
        synth_hi_boot["point"] >= SYNTHESIS_RESIDUAL_MIN
        and synth_hi_boot["ci_lo"] > SYNTHESIS_CI95_LO_MIN
    )
    if lo_ok:
        synth_ok = True
        m3_status = "PASSED"
    elif hi_ok:
        synth_ok = False
        m3_status = "AMBIGUOUS_NEEDS_VISUAL_REVIEW"
    else:
        synth_ok = False
        m3_status = "FAILED"

    mod_results["M3_occlusion_gated_synthesis"] = {
        "type": "residual_synthesis",
        "proxy_uses_gt": True,
        "label": "ORACLE_RESIDUAL_RANGE",
        "residual_no_source_rate": synth_lo_boot["point"],
        "ci95_lo": synth_lo_boot["ci_lo"],
        "ci95_hi": synth_lo_boot["ci_hi"],
        "n_clusters": synth_lo_boot["n_clusters"],
        "lower_bound": {
            "rate": synth_lo_boot["point"],
            "ci95_lo": synth_lo_boot["ci_lo"],
            "ci95_hi": synth_lo_boot["ci_hi"],
            "passed": lo_ok,
        },
        "upper_bound": {
            "rate": synth_hi_boot["point"],
            "ci95_lo": synth_hi_boot["ci_lo"],
            "ci95_hi": synth_hi_boot["ci_hi"],
            "passed": hi_ok,
        },
        "m3_status": m3_status,
        "passed": synth_ok,
    }
    if synth_ok:
        passed.append("M3_occlusion_gated_synthesis")

    raw_status = "PROCEED_MILESTONE_2" if passed else "STOP_NO_MODULE_PASSED"
    elig = evaluate_decision_eligibility(per_sample_records, source_mode=source_mode)
    if enforce_official_gate and not elig["decision_eligible"]:
        status = "NON_OFFICIAL_SMOKE_ONLY"
    else:
        status = raw_status

    return {
        "status": status,
        "raw_status": raw_status,
        "decision_eligible": bool(elig["decision_eligible"]),
        "ineligible_reasons": list(elig["ineligible_reasons"]),
        "eligibility_checks": elig["checks"],
        "passed_modules": passed,
        "modules": mod_results,
        "thresholds": {
            "recovery_min": MATRIX_RECOVERY_MIN,
            "ci95_lo_min": MATRIX_CI95_LO_MIN,
            "clean_lpips_max_degrade": MATRIX_CLEAN_LPIPS_MAX_DEGRADE,
            "synthesis_residual_min": SYNTHESIS_RESIDUAL_MIN,
            "synthesis_ci95_lo_min": SYNTHESIS_CI95_LO_MIN,
        },
    }


# ----------------------------------------------------------------------------- Generator Panel Visual 3x3


def _flow_to_rgb_u8(flow_2hw: np.ndarray) -> np.ndarray:
    """Visualisasi flow [2, H, W] menjadi RGB uint8 [H, W, 3] tanpa OpenCV."""
    dx = flow_2hw[0].astype(np.float32)
    dy = flow_2hw[1].astype(np.float32)
    mag = np.sqrt(dx * dx + dy * dy)
    ang = (np.arctan2(dy, dx) + math.pi) / (2.0 * math.pi)  # [0, 1]
    v = np.clip(mag / max(1.0, float(np.percentile(mag, 99))), 0.0, 1.0)
    h6 = ang * 6.0
    hi = np.floor(h6).astype(np.int32) % 6
    f = h6 - np.floor(h6)
    q = v * (1.0 - f)
    t = v * f
    r = np.choose(hi, [v, q, np.zeros_like(v), np.zeros_like(v), t, v])
    g = np.choose(hi, [t, v, v, q, np.zeros_like(v), np.zeros_like(v)])
    b = np.choose(hi, [np.zeros_like(v), np.zeros_like(v), t, v, v, q])
    return np.clip(np.stack([r, g, b], axis=-1) * 255.0, 0, 255).astype(np.uint8)


def _cat_map_to_rgb_u8(cat_map: np.ndarray) -> np.ndarray:
    h, w = cat_map.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for cid, rgb in D0_PALETTE_RGB.items():
        out[cat_map == cid] = rgb
    return out


def save_anatomy_panel(
    out_path: Path,
    title: str,
    img_a: np.ndarray,
    img_c: np.ndarray,
    gt_b: np.ndarray,
    pred: np.ndarray,
    w0: np.ndarray,
    w1: np.ndarray,
    mask: np.ndarray,
    flow: np.ndarray,
    cat_map: np.ndarray,
    tile_hw: Tuple[int, int] = (240, 426),
    ft_pred: Optional[np.ndarray] = None,
) -> Path:
    """Simpan panel diagnostik 3x3 (atau 4x3 bila `ft_pred` diberikan): I0, I1, GT, Pred, [FT], W0, W1, Mask, Flow, Peta D0."""
    th, tw = tile_hw

    def _to_u8(arr: np.ndarray) -> np.ndarray:
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=-1)
        if arr.dtype != np.uint8:
            arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        return arr

    tiles = [
        ("I0 (Frame A)", _to_u8(img_a)),
        ("I1 (Frame C)", _to_u8(img_c)),
        ("GT (Frame B)", _to_u8(gt_b)),
        ("Pred (Pretrained s=1.0)", _to_u8(pred)),
        ("W0 (Warp dari I0)", _to_u8(w0)),
        ("W1 (Warp dari I1)", _to_u8(w1)),
        ("Mask (Sigmoid)", _to_u8(mask)),
        ("Flow (IFNet)", _flow_to_rgb_u8(flow[:2])),
        ("Peta D0 (8 Kategori)", _cat_map_to_rgb_u8(cat_map)),
    ]
    if ft_pred is not None:
        tiles.insert(4, ("Pred (FT Full-BG)", _to_u8(ft_pred)))

    n_cols = 3
    n_rows = math.ceil(len(tiles) / n_cols)
    header_h = 30
    canvas = Image.new("RGB", (tw * n_cols, th * n_rows + header_h), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 7), title, fill=(240, 240, 240))

    for idx, (lbl, arr) in enumerate(tiles):
        r, c = divmod(idx, n_cols)
        im = Image.fromarray(arr).resize((tw, th), Image.BILINEAR)
        x0, y0 = c * tw, header_h + r * th
        canvas.paste(im, (x0, y0))
        draw.rectangle([x0, y0, x0 + min(tw, len(lbl) * 7 + 12), y0 + 18], fill=(0, 0, 0))
        draw.text((x0 + 5, y0 + 3), lbl, fill=(255, 255, 160))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.png")
    canvas.save(tmp)
    tmp.replace(out_path)
    return out_path


# ----------------------------------------------------------------------------- Runner Utama Diagnosis D0–D3


def _default_lpips_spatial_fn(device):
    import lpips
    import torch

    net = lpips.LPIPS(net="vgg", spatial=True, verbose=False).to(device).eval()

    @torch.inference_mode()
    def _fn(pred_hw3: np.ndarray, gt_hw3: np.ndarray) -> np.ndarray:
        p = torch.from_numpy(pred_hw3).permute(2, 0, 1).unsqueeze(0).to(device) * 2.0 - 1.0
        g = torch.from_numpy(gt_hw3).permute(2, 0, 1).unsqueeze(0).to(device) * 2.0 - 1.0
        out = net(p, g)[0, 0].detach().cpu().numpy().astype(np.float32)
        return out

    return _fn, [net]


def load_ifnet_checkpoint_strict(ckpt_path: Path, device):
    """
    Muat checkpoint IFNet_HDv3 (`flownet.pkl` atau `--ft-ckpt` seperti `ema_step750.pt`) secara ketat (#470):
      - Membuka bungkus `ema_state_dict` / `state_dict` / `model` bila ada.
      - Mengupas awalan `module.` dan `flownet.` secara iteratif.
      - Menolak keras kolisi key pasca-normalisasi (`RuntimeError`).
      - HANYA membuang key pelatihan dalam allowlist (`teacher.*`, `caltime.*`).
      - Memuat ke `model.IFNet_HDv3.IFNet()` dengan `strict=True`.
    """
    import torch
    from model.IFNet_HDv3 import IFNet

    ckpt_p = Path(ckpt_path)
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"Checkpoint IFNet tidak ditemukan: {ckpt_p}")

    raw = torch.load(str(ckpt_p), map_location="cpu")
    if isinstance(raw, Mapping):
        if isinstance(raw.get("ema_state_dict"), Mapping):
            sd_raw = raw["ema_state_dict"]
        elif isinstance(raw.get("state_dict"), Mapping):
            sd_raw = raw["state_dict"]
        elif isinstance(raw.get("model"), Mapping):
            sd_raw = raw["model"]
        else:
            sd_raw = raw
    else:
        raise RuntimeError(f"Format checkpoint IFNet tidak didukung ({type(raw).__name__}): {ckpt_p}")

    cleaned: Dict[str, Any] = {}
    seen_sources: Dict[str, str] = {}
    for orig_k, val in sd_raw.items():
        k = str(orig_k)
        changed = True
        while changed:
            changed = False
            for pref in ("module.", "flownet."):
                if k.startswith(pref):
                    k = k[len(pref) :]
                    changed = True
        if any(k.startswith(ap) for ap in ALLOWED_IFNET_TRAINING_ONLY_PREFIXES):
            continue
        if k in cleaned:
            raise RuntimeError(
                f"Kolisi key pasca-normalisasi saat memuat {ckpt_p}: {seen_sources[k]!r} dan {orig_k!r} -> {k!r}"
            )
        cleaned[k] = val
        seen_sources[k] = str(orig_k)

    flownet = IFNet()
    flownet.load_state_dict(cleaned, strict=True)
    return flownet.to(device).eval()


def _default_rife_runner_factory(pretrained_path: Path, device):
    import torch

    flownet = load_ifnet_checkpoint_strict(Path(pretrained_path), device)
    wrapper = SpatialTimestepIFNetWrapper(flownet)

    @torch.inference_mode()
    def _run(
        img_a: np.ndarray,
        img_c: np.ndarray,
        timestep=0.5,
        flow_upsample_mode: str = "bilinear",
        warp_sample_mode: str = "bilinear",
        external_flow: Optional[np.ndarray] = None,
        external_flow_conf: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        ta = torch.from_numpy(img_a).permute(2, 0, 1).unsqueeze(0).to(device)
        tc = torch.from_numpy(img_c).permute(2, 0, 1).unsqueeze(0).to(device)
        t_in = timestep
        if isinstance(timestep, np.ndarray):
            t_in = torch.from_numpy(timestep.astype(np.float32))[None, None, :, :].to(device)
        ef_in = None
        ec_in = None
        if external_flow is not None:
            ef_in = torch.from_numpy(np.asarray(external_flow, dtype=np.float32)).unsqueeze(0).to(device)
        if external_flow_conf is not None:
            ec_in = torch.from_numpy(np.asarray(external_flow_conf, dtype=np.float32))[None, None, :, :].to(device)
        out = wrapper.forward_detailed(
            ta,
            tc,
            timestep=t_in,
            flow_upsample_mode=flow_upsample_mode,
            warp_sample_mode=warp_sample_mode,
            external_flow=ef_in,
            external_flow_conf=ec_in,
        )
        return {
            "pred": out["pred"][0].permute(1, 2, 0).cpu().numpy(),
            "w0": out["w0"][0].permute(1, 2, 0).cpu().numpy(),
            "w1": out["w1"][0].permute(1, 2, 0).cpu().numpy(),
            "mask": out["mask"][0, 0].cpu().numpy(),
            "flow": out["flow"][0].cpu().numpy(),
        }

    return _run, [flownet]


def rescale_flow_2hw(flow_lr: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    """Skala ulang flow `[2, fh, fw]` ke `[2, th, tw]` beserta magnitudo vektor `(tw/fw, th/fh)`."""
    _, fh, fw = flow_lr.shape
    th, tw = int(target_hw[0]), int(target_hw[1])
    if (fh, fw) == (th, tw):
        return np.asarray(flow_lr, dtype=np.float32)
    sx = float(tw) / float(fw)
    sy = float(th) / float(fh)
    # Bilinear resize per kanal di NumPy/PIL-free via koordinat linear
    ys = np.linspace(0.0, fh - 1.0, th, dtype=np.float32)
    xs = np.linspace(0.0, fw - 1.0, tw, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, fh - 1)
    x1 = np.minimum(x0 + 1, fw - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    out = np.empty((2, th, tw), dtype=np.float32)
    for ch, sc in ((0, sx), (1, sy)):
        f = flow_lr[ch].astype(np.float32)
        v00 = f[y0[:, None], x0[None, :]]
        v01 = f[y0[:, None], x1[None, :]]
        v10 = f[y1[:, None], x0[None, :]]
        v11 = f[y1[:, None], x1[None, :]]
        out[ch] = ((1.0 - wy) * ((1.0 - wx) * v00 + wx * v01) + wy * ((1.0 - wx) * v10 + wx * v11)) * sc
    return out


def _default_teacher_flow_factory(teachers_dir: Path, device, flow_hw: Tuple[int, int] = RAFT_TEACHER_HW):
    """Muat RAFT_AnimeRun pada `576x1024` (anti-OOM 8 GB VRAM) lalu skala ulang flow ke resolusi asal."""
    import torch
    import torch.nn.functional as F
    from scripts.vfi_v2.raft_splat_unet import load_raft_animerun

    raft_p = Path(teachers_dir) / "20000_raft-animerun-v2-ft_again.safetensors"
    model = load_raft_animerun(raft_p).to(device).eval()
    fh, fw = int(flow_hw[0]), int(flow_hw[1])

    @torch.inference_mode()
    def _flow_fn(img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
        h, w, _ = img1.shape
        t1 = torch.from_numpy(img1).permute(2, 0, 1).unsqueeze(0).to(device) * 2.0 - 1.0
        t2 = torch.from_numpy(img2).permute(2, 0, 1).unsqueeze(0).to(device) * 2.0 - 1.0
        if h > fh or w > fw:
            t1_s = F.interpolate(t1, size=(fh, fw), mode="bilinear", align_corners=False)
            t2_s = F.interpolate(t2, size=(fh, fw), mode="bilinear", align_corners=False)
            fl_lr = model(t1_s, t2_s)[-1][0].cpu().numpy().astype(np.float32)
            del t1_s, t2_s
            fl = rescale_flow_2hw(fl_lr, (h, w))
        else:
            t1p, _, _ = _pad_to_factor_tensor(t1, 8, mode="replicate")
            t2p, _, _ = _pad_to_factor_tensor(t2, 8, mode="replicate")
            fl = model(t1p, t2p)[-1][0, :, :h, :w].cpu().numpy().astype(np.float32)
            del t1p, t2p
        del t1, t2
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return fl

    return _flow_fn, [model]


def _default_segmenter_factory(device):
    """Muat `AnimeCharacterSegmenter` untuk segmentasi luar-crop 1080p pada D1."""
    from scripts.vfi_v2.character_bg_roi import AnimeCharacterSegmenter

    seg = AnimeCharacterSegmenter(prefer_cuda=(device.type == "cuda"), require_cuda=False)

    def _seg_fn(img_rgb_f32: np.ndarray) -> np.ndarray:
        u8 = np.clip(np.rint(img_rgb_f32 * 255.0), 0, 255).astype(np.uint8)
        return np.asarray(seg.predict_alpha(u8), dtype=np.float32)

    return _seg_fn, [seg]


def build_resume_run_fingerprint(
    locked_manifest_sha256: str,
    source_mode: str,
    pretrained_path: Path,
    ft_ckpt_path: Optional[Path],
    teachers_dir: Path,
    rife_injected: bool = False,
    ft_injected: bool = False,
    teacher_injected: bool = False,
) -> Dict[str, Any]:
    """
    Bangun fingerprint lengkap untuk pengikatan `--resume` (#488):
    mencakup manifest SHA256, `source_mode`, SHA256 checkpoint `pretrained`/`ft_ckpt`/teacher RAFT,
    `raft_teacher_hw`, hash konfigurasi `HardCutDetector`, dan hash `locked_thresholds_dict()`.
    """
    def _file_fp(p: Optional[Path], injected: bool) -> str:
        if injected:
            return "injected_factory"
        if p is None:
            return "none"
        pp = Path(p)
        return sha256_file(pp) if pp.is_file() else f"missing:{pp.name}"

    raft_name = "20000_raft-animerun-v2-ft_again.safetensors"
    raft_p = Path(teachers_dir) / raft_name
    det_cfg = getattr(_get_p0_hard_cut_detector(), "config", None)
    if det_cfg is not None and dataclasses.is_dataclass(det_cfg):
        cfg_blob = json.dumps(dataclasses.asdict(det_cfg), sort_keys=True, ensure_ascii=False)
    else:
        cfg_blob = repr(det_cfg)
    hard_cut_cfg_sha = hashlib.sha256(cfg_blob.encode("utf-8")).hexdigest()
    thresholds_sha = hashlib.sha256(
        json.dumps(locked_thresholds_dict(), sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    payload = {
        "locked_manifest_sha256": str(locked_manifest_sha256),
        "source_mode": str(source_mode),
        "pretrained_sha256": _file_fp(pretrained_path, rife_injected),
        "ft_ckpt_sha256": _file_fp(ft_ckpt_path, ft_injected),
        "raft_teacher_id": raft_name,
        "raft_teacher_sha256": _file_fp(raft_p, teacher_injected),
        "raft_teacher_hw": list(RAFT_TEACHER_HW),
        "hard_cut_config_sha256": hard_cut_cfg_sha,
        "thresholds_sha256": thresholds_sha,
    }
    payload["run_fingerprint_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return payload


def run_diagnosis_anatomy(
    data_root: Path,
    out_dir: Path,
    target_n: int = 80,
    n_good_controls: int = 10,
    max_panels: int = 12,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_B,
    seed: int = 42,
    device_arg: str = "auto",
    source_mode: str = "full1080p",
    allow_non_1080p: bool = False,
    resume: bool = False,
    train_manifest_path: Optional[Path] = None,
    pilot_manifest_path: Optional[Path] = None,
    pilot_nobg_root: Optional[Path] = None,
    pretrained_path: Optional[Path] = None,
    ft_ckpt_path: Optional[Path] = None,
    teachers_dir: Optional[Path] = None,
    frame_loader: Optional[Callable[[Path, Mapping[str, Any]], Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    rife_runner_factory: Optional[Callable[[Any], Tuple[Callable, List[Any]]]] = None,
    ft_runner_factory: Optional[Callable[[Any], Tuple[Callable, List[Any]]]] = None,
    teacher_flow_factory: Optional[Callable[[Any], Tuple[Callable, List[Any]]]] = None,
    lpips_spatial_factory: Optional[Callable[[Any], Tuple[Callable, List[Any]]]] = None,
    segmenter_factory: Optional[Callable[[Any], Tuple[Callable, List[Any]]]] = None,
) -> Dict[str, Any]:
    """Jalankan diagnosis terpadu D0–D3 + Matriks Keputusan Seragam + Panel Visual (100% Train v3, default 1080p)."""
    import torch

    if source_mode not in ("full1080p", "patch576"):
        raise ValueError(f"source_mode tidak dikenal: {source_mode!r} (harus 'full1080p' atau 'patch576')")

    t0 = time.perf_counter()
    data_root = Path(data_root)
    out_dir = assert_not_frozen_diag_output(data_root, Path(out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    panels_dir = out_dir / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)

    train_p = Path(train_manifest_path) if train_manifest_path else (data_root / DEFAULT_TRAIN_MANIFEST_REL)
    pilot_p = Path(pilot_manifest_path) if pilot_manifest_path else (data_root / DEFAULT_PILOT_MANIFEST_REL)
    nobg_root = Path(pilot_nobg_root) if pilot_nobg_root else (data_root / DEFAULT_PILOT_NOBG_ROOT_REL)
    pre_p = Path(pretrained_path) if pretrained_path else (data_root / DEFAULT_PRETRAINED_REL)
    teach_d = Path(teachers_dir) if teachers_dir else (data_root / DEFAULT_TEACHERS_DIR_REL)

    train_rows = _read_csv(train_p)
    pilot_meta_by_tid: Dict[str, Dict[str, str]] = {}
    if pilot_p.is_file():
        for pr in _read_csv(pilot_p):
            ptid = str(pr.get("triplet_id") or "").strip()
            if ptid:
                pilot_meta_by_tid[ptid] = pr
    pilot_tids = set(pilot_meta_by_tid.keys())

    # 1. Kunci daftar klip 100% Train SEBELUM penilaian dimulai
    selected_rows = select_train_diagnosis_manifest(
        train_rows,
        target_n=target_n,
        n_good_controls=n_good_controls,
        seed=seed,
        pilot_alpha_tids=pilot_tids,
    )
    validate_train_only_rows(selected_rows)
    locked_manifest_p = out_dir / "diagnosis_manifest_locked.csv"
    manifest_cols = list(selected_rows[0].keys())
    _write_csv_atomic(selected_rows, manifest_cols, locked_manifest_p)
    locked_manifest_sha = sha256_file(locked_manifest_p)

    if device_arg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)

    rife_fn, rife_objs = (
        rife_runner_factory(device) if rife_runner_factory is not None else _default_rife_runner_factory(pre_p, device)
    )
    ft_fn = None
    ft_objs: List[Any] = []
    if ft_runner_factory is not None:
        ft_fn, ft_objs = ft_runner_factory(device)
    elif ft_ckpt_path is not None:
        ft_fn, ft_objs = _default_rife_runner_factory(Path(ft_ckpt_path), device)
    flow_fn, flow_objs = (
        teacher_flow_factory(device) if teacher_flow_factory is not None else _default_teacher_flow_factory(teach_d, device)
    )
    lpips_fn, lpips_objs = (
        lpips_spatial_factory(device) if lpips_spatial_factory is not None else _default_lpips_spatial_fn(device)
    )
    seg_fn = None
    seg_objs: List[Any] = []
    if segmenter_factory is not None:
        seg_fn, seg_objs = segmenter_factory(device)
    elif source_mode == "full1080p":
        seg_fn, seg_objs = _default_segmenter_factory(device)

    proxy_modules = (
        "M1_distance_indexing_oracle",
        "M_flow_global_matching",
        "M_occ_mask_oracle",
        "edge_guided_flow_upsample",
        "bicubic_warp",
    )

    clean_root = train_p.parent
    per_sample: List[Dict[str, Any]] = []
    d0_totals = {k: 0 for k in D0_CATEGORIES}
    d1_halo_records: List[Dict[str, Any]] = []
    d2_near_mid_records: List[Dict[str, Any]] = []
    d2_non_mid_records: List[Dict[str, Any]] = []
    saved_panels: List[str] = []

    # #483 & #488: Checkpointing parsial atomik per sampel yang terikat ke fingerprint penuh
    partial_meta_p = out_dir / "anatomy_partial_meta.json"
    partial_samples_p = out_dir / "anatomy_partial_samples.jsonl"
    partial_entries: List[Dict[str, Any]] = []
    completed_tids: set[str] = set()
    expected_tids: set[str] = {str(r["triplet_id"]).strip() for r in selected_rows}

    run_fp = build_resume_run_fingerprint(
        locked_manifest_sha256=locked_manifest_sha,
        source_mode=source_mode,
        pretrained_path=pre_p,
        ft_ckpt_path=Path(ft_ckpt_path) if ft_ckpt_path is not None else None,
        teachers_dir=teach_d,
        rife_injected=(rife_runner_factory is not None),
        ft_injected=(ft_runner_factory is not None),
        teacher_injected=(teacher_flow_factory is not None),
    )

    # Minor Veren #1: batasi jatah panel good_control agar kasus rusak diagnosis_case tetap prioritas
    max_good_panels = min(2, max(1, int(max_panels) // 6)) if int(max_panels) > 0 else 0
    saved_good_panels = 0

    if resume and partial_meta_p.is_file() and partial_samples_p.is_file():
        pmeta_loaded = json.loads(partial_meta_p.read_text(encoding="utf-8"))
        mismatches = [
            k
            for k, v in run_fp.items()
            if pmeta_loaded.get(k) != v
        ]
        if mismatches:
            raise ValueError(
                f"--resume menolak checkpoint parsial karena ketidakcocokan fingerprint ({', '.join(mismatches)})"
            )
        for line in partial_samples_p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            entry_fp = entry.get("run_fingerprint_sha256")
            if entry_fp != run_fp["run_fingerprint_sha256"]:
                raise ValueError(
                    f"--resume menolak baris sampel dengan run_fingerprint_sha256 tidak cocok "
                    f"({entry_fp!r} != {run_fp['run_fingerprint_sha256']!r})"
                )
            rec_loaded = entry["per_sample"]
            tid_loaded = str(rec_loaded["triplet_id"]).strip()
            if tid_loaded not in expected_tids:
                raise ValueError(
                    f"--resume menolak triplet_id asing di luar manifest terkunci: {tid_loaded!r}"
                )
            if tid_loaded in completed_tids:
                raise ValueError(
                    f"--resume menolak triplet_id duplikat pada checkpoint parsial: {tid_loaded!r}"
                )
            completed_tids.add(tid_loaded)
            partial_entries.append(entry)
            per_sample.append(rec_loaded)
            for k in D0_CATEGORIES:
                d0_totals[k] += int(rec_loaded.get(f"d0__{k}", 0))
            if entry.get("d1_halo") is not None:
                d1_halo_records.append(entry["d1_halo"])
            d2_near_mid_records.append(entry["d2_near"])
            d2_non_mid_records.append(entry["d2_non"])
            if entry.get("panel"):
                saved_panels.append(str(entry["panel"]))
                if str(rec_loaded.get("diag_role", "")).strip() == "good_control":
                    saved_good_panels += 1
    else:
        # #503: Kosongkan JSONL secara atomik SEBELUM menerbitkan metadata baru agar interupsi
        # di antara dua langkah tidak pernah memasangkan sampel lama dengan fingerprint baru.
        _write_text_atomic("", partial_samples_p)
        _write_json_atomic(
            {
                **run_fp,
                "n_total": len(selected_rows),
            },
            partial_meta_p,
        )

    try:
        for idx, row in enumerate(selected_rows, start=1):
            tid = str(row["triplet_id"]).strip()
            if tid in completed_tids:
                continue
            cid = str(row["clip_id"]).strip()
            sg = str(row["Series_Group_ID"]).strip()
            diag_role = str(row.get("diag_role", "diagnosis_case")).strip()

            adj_window_u8: Optional[Dict[int, np.ndarray]] = None
            if source_mode == "full1080p":
                if frame_loader is not None:
                    img_a, img_b, img_c = frame_loader(data_root, row)
                else:
                    img_a, img_b, img_c, adj_window_u8 = _default_decode_window_1080p(data_root, row)
                if not allow_non_1080p and img_a.shape[:2] != (1080, 1920):
                    raise ValueError(
                        f"Mode produksi full1080p mewajibkan frame 1080x1920, diterima {img_a.shape[:2]} pada {tid}."
                    )
            else:
                img_a = _load_rgb_f32(clean_root / str(row["rel_A"]).strip())
                img_b = _load_rgb_f32(clean_root / str(row["rel_B"]).strip())
                img_c = _load_rgb_f32(clean_root / str(row["rel_C"]).strip())
            h, w, _ = img_a.shape

            # Baseline RIFE s=1.0
            base_out = rife_fn(img_a, img_c, 0.5, "bilinear", "bilinear")
            base_pred = base_out["pred"]
            base_lpips = lpips_fn(base_pred, img_b)
            damaged = base_lpips > DAMAGED_LPIPS_THRESH
            severe_damaged = base_lpips > SEVERE_DAMAGED_LPIPS_THRESH
            clean = ~damaged

            # D0 & D3 pada grid frame B (sejajar 100% dengan base_lpips; #472/#475/#477/#482/#486)
            if adj_window_u8 is not None:
                cut_info = detect_hard_cut_or_held(
                    img_a,
                    img_b,
                    img_c,
                    adjacent_frames_u8=adj_window_u8,
                    idx_a=int(row["idx_A"]),
                    idx_c=int(row["idx_C"]),
                )
            else:
                cut_info = detect_hard_cut_or_held(img_a, img_b, img_c)
            flow_ac = flow_fn(img_a, img_c)
            flow_ca = flow_fn(img_c, img_a)
            flow_ab = flow_fn(img_a, img_b)
            flow_ba = flow_fn(img_b, img_a)
            flow_bc = flow_fn(img_b, img_c)
            flow_cb = flow_fn(img_c, img_b)

            pe = compute_grid_b_photo_errors(img_a, img_b, img_c, flow_ba, flow_bc)
            d0 = compute_grid_b_d0_and_tmap(
                damaged_mask=damaged,
                is_hard_cut_or_held=cut_info["is_hard_cut_or_held"],
                flow_ba=flow_ba,
                flow_ab=flow_ab,
                flow_bc=flow_bc,
                flow_cb=flow_cb,
                photo_err_min=pe["photo_err_min"],
                err_ba=pe["err_ba"],
                err_bc=pe["err_bc"],
                in_bounds_a=pe["in_bounds_a"],
                in_bounds_c=pe["in_bounds_c"],
            )
            for k in D0_CATEGORIES:
                d0_totals[k] += d0["counts"][k]

            interp_dmg = damaged & (d0["cat_map"] != 1)

            # D1a: mask oracle (warp tetap)
            mask_oracle_pred = compute_mask_oracle_pred(base_out["w0"], base_out["w1"], img_b)
            mask_oracle_lpips = lpips_fn(mask_oracle_pred, img_b)
            st_m_occ = compute_proxy_recovery_stats(base_lpips, mask_oracle_lpips, interp_dmg, clean)

            # D1b: edge-aware flow upsampling saja (mask tetap, aktif hanya scale > 1)
            ea_out = rife_fn(img_a, img_c, 0.5, "edge_aware", "bilinear")
            ea_pred = np.clip(
                ea_out["w0"] * base_out["mask"][..., None] + ea_out["w1"] * (1.0 - base_out["mask"][..., None]),
                0.0,
                1.0,
            ).astype(np.float32)
            ea_lpips = lpips_fn(ea_pred, img_b)
            st_ea = compute_proxy_recovery_stats(base_lpips, ea_lpips, interp_dmg, clean)

            # D1c: bicubic warp saja (flow & mask tetap 100%)
            bic_out = rife_fn(img_a, img_c, 0.5, "bilinear", "bicubic")
            bic_pred = np.clip(
                bic_out["w0"] * base_out["mask"][..., None] + bic_out["w1"] * (1.0 - base_out["mask"][..., None]),
                0.0,
                1.0,
            ).astype(np.float32)
            bic_lpips = lpips_fn(bic_pred, img_b)
            st_bic = compute_proxy_recovery_stats(base_lpips, bic_lpips, interp_dmg, clean)

            # D1 halo ring: fusi segmentasi 1080p luar-crop + alpha pilot 576x576 di dalam crop (#460)
            alpha_p = expected_train_alpha_path(nobg_root, row)
            alpha_crop = _load_alpha_f32(alpha_p) if alpha_p.is_file() else None
            alpha_b = None
            alpha_src = "none"
            if source_mode == "full1080p":
                full_seg = seg_fn(img_b) if seg_fn is not None else None
                if full_seg is not None and full_seg.shape == (h, w):
                    if alpha_crop is not None:
                        pmeta = pilot_meta_by_tid.get(tid, row)
                        x0 = int(float(pmeta.get("x0") or 0))
                        y0 = int(float(pmeta.get("y0") or 0))
                        csize = int(float(pmeta.get("crop_size") or alpha_crop.shape[0]))
                        alpha_b = fuse_crop_alpha_with_full_seg(full_seg, alpha_crop, x0=x0, y0=y0, crop_size=csize)
                        alpha_src = "pilot_fused_full_seg"
                    else:
                        alpha_b = full_seg
                        alpha_src = "full_seg_only"
                elif alpha_crop is not None and alpha_crop.shape == (h, w):
                    alpha_b = alpha_crop
                    alpha_src = "pilot_exact"
            elif alpha_crop is not None and alpha_crop.shape == (h, w):
                alpha_b = alpha_crop
                alpha_src = "pilot_patch576"

            d1_rec: Optional[Dict[str, Any]] = None
            if alpha_b is not None and alpha_b.shape == (h, w):
                _, halo_ring, far_bg = build_halo_and_far_bg_masks(alpha_b)
                if np.any(halo_ring):
                    w0_err = np.mean(np.abs(base_out["w0"] - img_b), axis=-1)
                    w1_err = np.mean(np.abs(base_out["w1"] - img_b), axis=-1)
                    base_dual_bleed = float(
                        np.mean((w0_err[halo_ring] > NO_SOURCE_PHOTO_THRESH) & (w1_err[halo_ring] > NO_SOURCE_PHOTO_THRESH))
                    )
                    ea_w0_err = np.mean(np.abs(ea_out["w0"] - img_b), axis=-1)
                    ea_w1_err = np.mean(np.abs(ea_out["w1"] - img_b), axis=-1)
                    ea_dual_bleed = float(
                        np.mean((ea_w0_err[halo_ring] > NO_SOURCE_PHOTO_THRESH) & (ea_w1_err[halo_ring] > NO_SOURCE_PHOTO_THRESH))
                    )
                    d1_rec = {
                        "triplet_id": tid,
                        "clip_id": cid,
                        "Series_Group_ID": sg,
                        "diag_role": diag_role,
                        "alpha_source": alpha_src,
                        "n_halo_px": int(halo_ring.sum()),
                        "base_halo_lpips": float(base_lpips[halo_ring].mean()),
                        "base_far_bg_lpips": float(base_lpips[far_bg].mean()) if np.any(far_bg) else float("nan"),
                        "d1a_mask_oracle_halo_lpips": float(mask_oracle_lpips[halo_ring].mean()),
                        "d1b_edge_aware_halo_lpips": float(ea_lpips[halo_ring].mean()),
                        "d1c_bicubic_halo_edge_err": compute_sobel_edge_error(bic_pred, img_b, mask=halo_ring),
                        "base_halo_edge_err": compute_sobel_edge_error(base_pred, img_b, mask=halo_ring),
                        "dual_warp_halo_bleed_frac": base_dual_bleed,
                        "base_dual_warp_halo_bleed_frac": base_dual_bleed,
                        "d1b_edge_aware_dual_bleed_frac": ea_dual_bleed,
                        "delta_dual_bleed": float(ea_dual_bleed - base_dual_bleed),
                    }
                    d1_halo_records.append(d1_rec)

            # D2: Global matching A-C tanpa GT (proyeksi soft-splat ke grid t -> blending flow tergerbang keyakinan)
            d2_out, _ = compute_global_matching_proxy(img_a, img_c, rife_fn, flow_ac, flow_ca, t=0.5)
            gm_lpips = lpips_fn(d2_out["pred"], img_b)
            st_gm = compute_proxy_recovery_stats(base_lpips, gm_lpips, interp_dmg, clean)
            near_mask = interp_dmg & (d0["cat_map"] == 6)   # (4a) straight_near_midpoint_rife_miss
            non_mid_mask = interp_dmg & (d0["cat_map"] == 5)  # (3) straight_non_midpoint
            d2_near_rec = {"clip_id": cid, **compute_proxy_recovery_stats(base_lpips, gm_lpips, near_mask, clean)}
            d2_non_rec = {"clip_id": cid, **compute_proxy_recovery_stats(base_lpips, gm_lpips, non_mid_mask, clean)}
            d2_near_mid_records.append(d2_near_rec)
            d2_non_mid_records.append(d2_non_rec)

            # D3: Proksi M1 Distance Indexing (ORACLE) pada grid B (t=0.5 pada piksel inkonsisten/oob/non-kolinear)
            m1_out = rife_fn(img_a, img_c, d0["t_map"], "bilinear", "bilinear")
            m1_lpips = lpips_fn(m1_out["pred"], img_b)
            st_m1 = compute_proxy_recovery_stats(base_lpips, m1_lpips, interp_dmg, clean)

            # Sisa M3 dievaluasi SETELAH proksi flow (D2) + mask-oracle diterapkan BERSAMA sebagai rentang jujur:
            #   lower_bound: cat_5 (no_matching_source, cat_id=8)
            #   upper_bound: cat_5 + 2b (both_sides_failed_no_raft_match, cat_id=3)
            combined_fm_pred = compute_mask_oracle_pred(d2_out["w0"], d2_out["w1"], img_b)
            combined_fm_lpips = lpips_fn(combined_fm_pred, img_b)
            still_damaged_fm = (
                (base_lpips - combined_fm_lpips) / np.maximum(base_lpips, 1e-6) < RECOVERED_REL_DROP
            )
            still_damaged_no_src_lo = (d0["cat_map"] == 8) & still_damaged_fm
            still_damaged_no_src_hi = ((d0["cat_map"] == 8) | (d0["cat_map"] == 3)) & still_damaged_fm

            rec: Dict[str, Any] = {
                "triplet_id": tid,
                "clip_id": cid,
                "Series_Group_ID": sg,
                "diag_role": diag_role,
                "alpha_source": alpha_src,
                "cut_check_mode": str(cut_info["cut_check_mode"]),
                "is_hard_cut_p0": bool(cut_info["is_hard_cut"]),
                "is_hard_cut_legacy": bool(cut_info["legacy_is_hard_cut"]),
                "is_held": bool(cut_info["is_held"]),
                "n_damaged": d0["n_damaged"],
                "n_severe_damaged": int(severe_damaged.sum()),
                "n_interpolable_damaged": d0["n_interpolable_damaged"],
                "residual_no_source_after_flow_mask": int(still_damaged_no_src_lo.sum()),
                "residual_no_source_upper_after_flow_mask": int(still_damaged_no_src_hi.sum()),
                **{f"d0__{k}": d0["counts"][k] for k in D0_CATEGORIES},
            }
            for mod_name, st in (
                ("M1_distance_indexing_oracle", st_m1),
                ("M_flow_global_matching", st_gm),
                ("M_occ_mask_oracle", st_m_occ),
                ("edge_guided_flow_upsample", st_ea),
                ("bicubic_warp", st_bic),
            ):
                rec[f"{mod_name}__n_recovered"] = st["n_recovered"]
                rec[f"{mod_name}__clean_lpips_delta"] = st["clean_lpips_delta"]
            per_sample.append(rec)

            panel_saved: Optional[str] = None
            can_save_panel = (
                len(saved_panels) < int(max_panels)
                and d0["n_damaged"] > 0
                and (diag_role != "good_control" or saved_good_panels < max_good_panels)
            )
            if can_save_panel:
                panel_p = panels_dir / f"{idx:03d}_{sg}_{tid}.png"
                ft_pred_panel = ft_fn(img_a, img_c, 0.5, "bilinear", "bilinear")["pred"] if ft_fn is not None else None
                save_anatomy_panel(
                    panel_p,
                    title=f"{sg} | {tid} | {diag_role} | dmg={d0['n_damaged']} px",
                    img_a=img_a,
                    img_c=img_c,
                    gt_b=img_b,
                    pred=base_pred,
                    w0=base_out["w0"],
                    w1=base_out["w1"],
                    mask=base_out["mask"],
                    flow=base_out["flow"],
                    cat_map=d0["cat_map"],
                    ft_pred=ft_pred_panel,
                )
                panel_saved = str(panel_p)
                saved_panels.append(panel_saved)
                if diag_role == "good_control":
                    saved_good_panels += 1

            # Simpan checkpoint parsial atomik setiap sampel selesai (#483, #503)
            completed_tids.add(tid)
            partial_entries.append(
                {
                    "run_fingerprint_sha256": run_fp["run_fingerprint_sha256"],
                    "per_sample": rec,
                    "d1_halo": d1_rec,
                    "d2_near": d2_near_rec,
                    "d2_non": d2_non_rec,
                    "panel": panel_saved,
                }
            )
            _write_text_atomic(
                "\n".join(json.dumps(e, ensure_ascii=False) for e in partial_entries) + "\n",
                partial_samples_p,
            )
    finally:
        for obj in (*rife_objs, *ft_objs, *flow_objs, *lpips_objs, *seg_objs):
            del obj

    total_dmg = sum(d0_totals.values())
    d0_ci95_by_category: Dict[str, Any] = {}
    for c_idx, k in enumerate(D0_CATEGORIES):
        d0_ci95_by_category[k] = clip_clustered_ratio_bootstrap(
            per_sample,
            num_key=f"d0__{k}",
            den_key="n_damaged",
            n_bootstrap=n_bootstrap,
            seed=seed + 503 + c_idx * 31,
        )

    d0_summary = {
        "total_damaged_px": total_dmg,
        "total_interpolable_damaged_px": total_dmg - d0_totals["hard_cut_or_held"],
        "counts": d0_totals,
        "shares_of_all_damaged": {
            k: (float(v) / float(total_dmg) if total_dmg > 0 else 0.0) for k, v in d0_totals.items()
        },
        "d0_ci95_by_category": d0_ci95_by_category,
        "partition_sum_check": (sum(d0_totals.values()) == total_dmg),
    }

    matrix = evaluate_diagnosis_matrix(
        per_sample,
        proxy_modules=proxy_modules,
        n_bootstrap=n_bootstrap,
        seed=seed,
        source_mode=source_mode,
        enforce_official_gate=True,
    )
    d2_split = {
        "near_midpoint": clip_clustered_ratio_bootstrap(
            d2_near_mid_records, "n_recovered", "n_interpolable_damaged", n_bootstrap=n_bootstrap, seed=seed + 101
        ),
        "non_midpoint": clip_clustered_ratio_bootstrap(
            d2_non_mid_records, "n_recovered", "n_interpolable_damaged", n_bootstrap=n_bootstrap, seed=seed + 202
        ),
    }

    # Ringkasan & CI D1 (halo ring, dual-warp bleed baseline vs D1b ea_out, by_alpha_source, coverage) (#460)
    d1_metrics_keys = (
        "base_halo_lpips",
        "base_far_bg_lpips",
        "d1a_mask_oracle_halo_lpips",
        "d1b_edge_aware_halo_lpips",
        "base_halo_edge_err",
        "d1c_bicubic_halo_edge_err",
        "dual_warp_halo_bleed_frac",
        "base_dual_warp_halo_bleed_frac",
        "d1b_edge_aware_dual_bleed_frac",
        "delta_dual_bleed",
    )

    def _agg_d1_records(recs: Sequence[Mapping[str, Any]], seed_base: int) -> Dict[str, Any]:
        out_agg: Dict[str, Any] = {"n_valid_samples": len(recs)}
        if not recs:
            return out_agg
        for m_i, k_met in enumerate(d1_metrics_keys):
            recs_k = [
                {"clip_id": r["clip_id"], "num": float(r[k_met]), "den": 1.0}
                for r in recs
                if k_met in r and math.isfinite(float(r[k_met]))
            ]
            out_agg[k_met] = clip_clustered_ratio_bootstrap(
                recs_k, "num", "den", n_bootstrap=n_bootstrap, seed=seed_base + m_i * 17
            )
        return out_agg

    d1_summary: Dict[str, Any] = {
        "n_valid_samples": len(d1_halo_records),
        "coverage_frac": float(len(d1_halo_records)) / float(max(1, len(per_sample))),
    }
    if d1_halo_records:
        d1_summary.update(_agg_d1_records(d1_halo_records, seed + 303))

    # Breakdown terpisah per alpha_source (mis. pilot_fused_full_seg vs full_seg_only)
    by_alpha_src: Dict[str, Any] = {}
    for src_name in sorted({str(r.get("alpha_source", "none")) for r in d1_halo_records}):
        sub_recs = [r for r in d1_halo_records if str(r.get("alpha_source", "none")) == src_name]
        by_alpha_src[src_name] = {
            "coverage_frac": float(len(sub_recs)) / float(max(1, len(per_sample))),
            **_agg_d1_records(sub_recs, seed + 601),
        }
    d1_summary["by_alpha_source"] = by_alpha_src

    # Cakupan per seri & per diag_role
    d1_tids = {str(r["triplet_id"]): str(r.get("alpha_source", "none")) for r in d1_halo_records}
    cov_by_series: Dict[str, Dict[str, int]] = {}
    cov_by_role: Dict[str, Dict[str, int]] = {}
    for r in per_sample:
        sg_r = str(r["Series_Group_ID"])
        role_r = str(r.get("diag_role", "diagnosis_case"))
        tid_r = str(r["triplet_id"])
        asrc = d1_tids.get(tid_r)
        for bucket_map, bkey in ((cov_by_series, sg_r), (cov_by_role, role_r)):
            b = bucket_map.setdefault(
                bkey,
                {"n_total": 0, "n_d1_valid": 0, "n_pilot_fused_full_seg": 0, "n_full_seg_only": 0},
            )
            b["n_total"] += 1
            if asrc is not None:
                b["n_d1_valid"] += 1
                if asrc == "pilot_fused_full_seg":
                    b["n_pilot_fused_full_seg"] += 1
                elif asrc == "full_seg_only":
                    b["n_full_seg_only"] += 1
    d1_summary["coverage_by_series"] = cov_by_series
    d1_summary["coverage_by_diag_role"] = cov_by_role

    summary = {
        "script": "diag_rife_anime_anatomy",
        "source_mode": source_mode,
        "raft_teacher_hw": list(RAFT_TEACHER_HW),
        "locked_manifest_csv": str(locked_manifest_p),
        "locked_manifest_sha256": locked_manifest_sha,
        "n_samples": len(per_sample),
        "n_unique_clips": len({r["clip_id"] for r in per_sample}),
        "thresholds": locked_thresholds_dict(),
        "d0_summary": d0_summary,
        "d1_halo_n_samples": len(d1_halo_records),
        "d1_summary": d1_summary,
        "d1_halo_records": d1_halo_records,
        "d2_split_summary": d2_split,
        "d3_label": "ORACLE",
        "decision_matrix": matrix,
        "panels": saved_panels,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    _write_json_atomic(summary, out_dir / "anatomy_diagnosis_summary.json")
    _write_csv_atomic(per_sample, list(per_sample[0].keys()), out_dir / "anatomy_per_sample.csv")
    _write_diagnosis_markdown(out_dir / "LAPORAN_DIAGNOSIS_ANATOMI.md", summary)
    return summary


def _write_diagnosis_markdown(report_path: Path, summary: Mapping[str, Any]) -> Path:
    d0 = summary["d0_summary"]
    mat = summary["decision_matrix"]
    lines = [
        "# Laporan Diagnosis Anatomi Kegagalan RIFE Anime 2D (D0–D3)",
        "",
        f"- **Status Matriks Keputusan:** `{mat['status']}` (eligible=`{mat.get('decision_eligible')}`, raw=`{mat.get('raw_status', mat['status'])}`)",
        f"- **Modul Lolos Milestone 2:** `{mat['passed_modules']}`",
        f"- **Sampel Train Terkunci:** `{summary['n_samples']}` triplet, `{summary['n_unique_clips']}` klip unik (`source_mode={summary.get('source_mode')}`, `SHA256: {summary['locked_manifest_sha256'][:12]}...`).",
        f"- **Ambang Terkunci:** `DAMAGED_LPIPS_THRESH={DAMAGED_LPIPS_THRESH}`, `SEVERE={SEVERE_DAMAGED_LPIPS_THRESH}`, `RECOVERED_REL_DROP={RECOVERED_REL_DROP}`, `HARD_CUT=P0_HardCutDetector`, `HELD_MAD={HELD_FRAME_MAD_THRESH}`.",
    ]
    if mat.get("ineligible_reasons"):
        lines.append(f"- **Alasan Non-Resmi (`NON_OFFICIAL_SMOKE_ONLY`):** `{'; '.join(mat['ineligible_reasons'])}`")
    lines.extend(
        [
            "",
            "## 1. D0 — Partisi Eksklusif Area Rusak (8 Kategori, Total 100%, CI 95% Klaster Klip)",
            "",
            "| Kategori D0 | Piksel Rusak | Porsi (%) | CI 95% | Masuk Penyebut Matriks |",
            "|---|---:|---:|---|---|",
        ]
    )
    d0_ci = d0.get("d0_ci95_by_category") or {}
    for k in D0_CATEGORIES:
        cnt = d0["counts"][k]
        pct = 100.0 * d0["shares_of_all_damaged"][k]
        ci_k = d0_ci.get(k)
        ci_str = f"[{100.0 * ci_k['ci_lo']:.2f}%, {100.0 * ci_k['ci_hi']:.2f}%]" if isinstance(ci_k, dict) else "-"
        in_den = "Tidak (dikeluarkan)" if k == "hard_cut_or_held" else "Ya"
        lines.append(f"| `{k}` | `{cnt}` | `{pct:.2f}%` | `{ci_str}` | {in_den} |")

    lines.extend(
        [
            "",
            "## 2. Matriks Keputusan Seragam Anti-Bias (CI 95% Klaster Klip)",
            "",
            "| Modul | Label Proksi | Metrik Utama | CI 95% | Δ LPIPS Area Bersih | Lolos |",
            "|---|---|---:|---|---:|---|",
        ]
    )
    for mod, info in mat["modules"].items():
        lbl = str(info.get("label", "NO_GT_PROXY"))
        if info["type"] == "proxy_module":
            val_s = f"{100.0 * info['recovery_rate']:.2f}%"
            cln_s = f"{info['clean_lpips_delta']:+.5f}"
            ci_s = f"[{100.0 * info['ci95_lo']:.2f}%, {100.0 * info['ci95_hi']:.2f}%]"
            pass_s = f"`{info['passed']}`"
        else:
            lo = info.get("lower_bound") or {}
            hi = info.get("upper_bound") or {}
            val_s = f"{100.0 * lo.get('rate', info['residual_no_source_rate']):.2f}%..{100.0 * hi.get('rate', info['residual_no_source_rate']):.2f}%"
            ci_s = f"lo:[{100.0 * lo.get('ci95_lo', info['ci95_lo']):.2f}%,{100.0 * lo.get('ci95_hi', info['ci95_hi']):.2f}%] hi:[{100.0 * hi.get('ci95_lo', info['ci95_lo']):.2f}%,{100.0 * hi.get('ci95_hi', info['ci95_hi']):.2f}%]"
            cln_s = "-"
            pass_s = f"`{info['passed']}` (`{info.get('m3_status', '')}`)"
        lines.append(f"| `{mod}` | `{lbl}` | `{val_s}` | `{ci_s}` | `{cln_s}` | {pass_s} |")

    d2s = summary["d2_split_summary"]
    d1s = summary.get("d1_summary") or {}
    lines.extend(
        [
            "",
            "## 3. D1 — Ringkasan Cincin Halo 8–32 px & Kebocoran Ganda W0/W1 (Baseline vs D1b `ea_out`)",
            "",
            f"- **Cakupan Sampel D1 Valid:** `{d1s.get('n_valid_samples', 0)}/{summary['n_samples']}` (`{100.0 * float(d1s.get('coverage_frac', 0.0)):.1f}%`).",
        ]
    )
    if d1s.get("n_valid_samples", 0) > 0:
        lines.extend(["", "| Metrik D1 | Rata-rata | CI 95% |", "|---|---:|---|"])
        for k_met in (
            "base_halo_lpips",
            "base_far_bg_lpips",
            "d1a_mask_oracle_halo_lpips",
            "d1b_edge_aware_halo_lpips",
            "base_halo_edge_err",
            "d1c_bicubic_halo_edge_err",
            "base_dual_warp_halo_bleed_frac",
            "d1b_edge_aware_dual_bleed_frac",
            "delta_dual_bleed",
        ):
            st = d1s.get(k_met)
            if isinstance(st, dict):
                lines.append(
                    f"| `{k_met}` | `{st['point']:.4f}` | `[{st['ci_lo']:.4f}, {st['ci_hi']:.4f}]` |"
                )

    by_asrc = d1s.get("by_alpha_source") or {}
    if by_asrc:
        lines.extend(["", "### Breakdown D1 per `alpha_source`", ""])
        for asrc, ainfo in by_asrc.items():
            b_bleed = ainfo.get("base_dual_warp_halo_bleed_frac", {}).get("point", float("nan"))
            e_bleed = ainfo.get("d1b_edge_aware_dual_bleed_frac", {}).get("point", float("nan"))
            lines.append(
                f"- `{asrc}` (`n={ainfo.get('n_valid_samples', 0)}`): `base_dual_bleed={b_bleed:.4f}`, `d1b_ea_dual_bleed={e_bleed:.4f}`"
            )

    lines.extend(
        [
            "",
            "## 4. D2 — Global Matching A–C (`near_midpoint` vs `non_midpoint`, blending flow tergerbang keyakinan)",
            "",
            f"- `near_midpoint`: pulih `{100.0 * d2s['near_midpoint']['point']:.2f}%` CI95 `[{100.0 * d2s['near_midpoint']['ci_lo']:.2f}%, {100.0 * d2s['near_midpoint']['ci_hi']:.2f}%]`",
            f"- `non_midpoint`: pulih `{100.0 * d2s['non_midpoint']['point']:.2f}%` CI95 `[{100.0 * d2s['non_midpoint']['ci_lo']:.2f}%, {100.0 * d2s['non_midpoint']['ci_hi']:.2f}%]`",
            "",
            f"_Catatan: `M1_distance_indexing_oracle` (D3) & `M_occ_mask_oracle` (D1a) berlabel `ORACLE` (`proxy_uses_gt=True`); `M3` dievaluasi sebagai rentang `lower_bound (cat_5)` vs `upper_bound (cat_5 + 2b)`._",
        ]
    )
    return _write_text_atomic("\n".join(lines) + "\n", report_path)


# ----------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Suite Diagnosis Anatomi Kegagalan RIFE Anime 2D (D0–D3 + Matriks).")
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--ft-ckpt", type=Path, default=None, help="Opsional: checkpoint ft_fullbg untuk kolom panel visual.")
    p.add_argument("--target-n", type=int, default=80)
    p.add_argument("--n-good-controls", type=int, default=10)
    p.add_argument("--max-panels", type=int, default=12)
    p.add_argument("--n-bootstrap", type=int, default=DEFAULT_BOOTSTRAP_B)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--source-mode", type=str, default="full1080p", choices=["full1080p", "patch576"])
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--resume", action="store_true", help="Lanjutkan dari checkpoint parsial yang cocok manifest SHA256.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out_dir) if args.out_dir is not None else (Path(args.data_root) / DEFAULT_OUT_DIR_REL)
    run_diagnosis_anatomy(
        data_root=args.data_root,
        out_dir=out_dir,
        target_n=args.target_n,
        n_good_controls=args.n_good_controls,
        max_panels=args.max_panels,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
        source_mode=args.source_mode,
        resume=bool(args.resume),
        ft_ckpt_path=args.ft_ckpt,
        device_arg=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
