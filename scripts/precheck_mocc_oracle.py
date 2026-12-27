#!/usr/bin/env python3
"""
Pre-check Empiris Target L_occ & Batas Atas M_occ Oracle (Paket 2B Rev 2 — Workflow #22).

Tujuan:
  - Menyaring kandidat target supervisi mask L_occ secara empiris sebelum training
    model/IFNet_AnimeV2.py pada 100% frame 1080p penuh (dekoder 1A, definisi rusak/bersih
    identik 1A: LPIPS lokal baseline > 0.35 vs <= 0.35, CI95 bootstrap klaster per clip_id).
  - Isolasi mutlak anti-kebocoran holdout: seleksi `selected_target`, `l_occ_enabled`,
    `selected_target_params`, dan `g1_reference_recovery_pct` dihitung 100% EKSKLUSIF
    dari 56 klip pada 7 seri dev (`LOCKED_DEV_SERIES`). Blok 24 klip pada 3 seri holdout
    (`LOCKED_HOLDOUT_SERIES`) hanya dilaporkan pada `holdout_diagnostic_only` dan tidak
    pernah memengaruhi keputusan seleksi.
  - Hanya 4 kandidat terkunci Rev 2 §3 yang `trainable=True`:
      1. `hard_double_gated_1px`
      2. `soft_double_gated_1px`
      3. `soft_smooth_5px`
      4. `soft_binary_smooth_5px`
    Seluruh kandidat diagnostik (`oracle_1px_soft_raw`, `oracle_binary_w0_w1`,
    `soft_smooth_17px`, `soft_smooth_33px`, `g0_heuristic_no_train`, dan kurva skala
    `scale_curve_1_1..1_8`) bertanda `trainable=False` dan tidak pernah menang seleksi.
  - Fallback `no_l_occ` memakai `g1_reference_target = "soft_smooth_5px"`.
  - Default `binary_by_d0 = None` (`binary_by_d0_reason = "no_pixel_map"`) tanpa proxy
    dominan-klip yang bias; flag opsional `--with-d0` tersedia bila rincian piksel diminta.
  - Mengekspor `compute_l_occ_target_tensor(w0, w1, gt, m0_logit, target_name, params=None)`
    agar Paket 2C (`scripts/train_ifnet_anime_v2.py`) memakai definisi target L_occ yang
    100% identik saat training.

Catatan:
  - `torch_on_import=False`: tidak mengimpor `torch` atau `lpips` saat modul diimpor.
  - Bebas dari statement `assert` (memakai `ValueError`/`RuntimeError` eksplisit).
  - Read-only terhadap seluruh berkas model, dataset, checkpoint pretrained, dan hasil 1A.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ----------------------------------------------------------------------------- Konstanta Terkunci

SCHEMA_VERSION = "mocc_precheck_v1"
DECISION_BASIS_OFFICIAL = "dev_only_56_clips"
DECISION_BASIS_PARTIAL = "partial_dev_non_official"
DECISION_BASIS = DECISION_BASIS_OFFICIAL

OFFICIAL_DEV_CLIP_COUNT = 56
OFFICIAL_HOLDOUT_CLIP_COUNT = 24
OFFICIAL_TOTAL_CLIP_COUNT = 80

DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST_REL = Path("07_EVAL_RESULTS/m1_diag_anatomy_80/diagnosis_manifest_locked.csv")
DEFAULT_PRETRAINED_REL = Path("06_CHECKPOINTS/pretrained/flownet.pkl")
DEFAULT_OUT_DIR_REL = Path("07_EVAL_RESULTS/m2_precheck_mocc_oracle")

LOCKED_HOLDOUT_SERIES: Tuple[str, ...] = (
    "GOD_OF_HIGH_SCHOOL",
    "FATE_GROUP",
    "VIVY",
)
LOCKED_DEV_SERIES: Tuple[str, ...] = (
    "AKUDAMA_DRIVE",
    "DEMON_SLAYER",
    "JUJUTSU_KAISEN",
    "KATSUGEKI_TOUKEN_RANBU",
    "NARUTO_GROUP",
    "SOLO_LEVELING",
    "WIND_BREAKER",
)
LOCKED_DEV_SERIES_SET = frozenset(LOCKED_DEV_SERIES)
LOCKED_HOLDOUT_SERIES_SET = frozenset(LOCKED_HOLDOUT_SERIES)
ALL_LOCKED_SERIES_SET = LOCKED_DEV_SERIES_SET | LOCKED_HOLDOUT_SERIES_SET

# Ambang terkunci identik 1A (`scripts/diag_rife_anime_anatomy.py`)
DAMAGED_LPIPS_THRESH = 0.35
RECOVERED_REL_DROP = 0.20
CLEAN_LPIPS_MAX_DEGRADE = 0.001
DEFAULT_BOOTSTRAP_B = 2000
DEFAULT_BOOTSTRAP_SEED = 42

NO_L_OCC_TARGET = "no_l_occ"
G1_FALLBACK_REF_TARGET = "soft_smooth_5px"

# Direktori dan token path beku yang DILARANG ditulisi oleh pre-check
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
    "06_CHECKPOINTS/pretrained",
    "07_EVAL_RESULTS/m1_diag_anatomy_80",
    "07_EVAL_RESULTS/m1_p0_smoke",
    "08_VISUAL_COMPARISON/V3_PILOT_NOBG_FT",
    "10_TEST_INPUT",
)
FORBIDDEN_OUTPUT_PATH_TOKENS: Tuple[str, ...] = (
    "pretrained",
    "m1_diag_anatomy_80",
    "val_1080p",
    "test_1080p",
    "val_v3",
    "test_v3",
    "val_alphas",
)
FORBIDDEN_OUTPUT_SEGMENTS = frozenset({"val", "test", "pretrained", "m1_diag_anatomy_80"})

# Spesifikasi kandidat target terkunci Rev 2 (HANYA 4 kandidat trainable Rev 2 §3)
CANDIDATE_SPECS: Tuple[Dict[str, Any], ...] = (
    # ---- 4 Kandidat Trainable Terkunci Rev 2 §3 (satu-satunya yang boleh menang seleksi) ----
    {
        "name": "hard_double_gated_1px",
        "trainable": True,
        "group": "core_rev2",
        "description": "Rev 2 (a-hard): target biner 1-px bergerbang ganda (margin error & beda W0/W1).",
        "params": {"margin": 0.03, "min_diff": 0.04},
    },
    {
        "name": "soft_double_gated_1px",
        "trainable": True,
        "group": "core_rev2",
        "description": "Rev 2 (a-soft): target lunak 1-px bergerbang ganda sigmoid di atas m_base.",
        "params": {"margin": 0.03, "min_diff": 0.04, "temp": 0.02},
    },
    {
        "name": "soft_smooth_5px",
        "trainable": True,
        "group": "core_rev2",
        "description": "Rev 2 (b): proyeksi lunak 5x5 berbobot |W0-W1|^2 dengan prior m_base.",
        "params": {"kernel_size": 5, "eps": 1e-6, "base_prior_weight": 1e-4},
    },
    {
        "name": "soft_binary_smooth_5px",
        "trainable": True,
        "group": "core_rev2",
        "description": "Rev 2 (c): biner-lunak sigmoid((e1-e0)/T) berbobot halus |W0-W1|^2 5x5.",
        "params": {"kernel_size": 5, "temp": 0.02, "eps": 1e-6, "base_prior_weight": 1e-4},
    },
    # ---- Kandidat Diagnostik Non-Trainable (TIDAK PERNAH ikut seleksi pemenang L_occ) ----
    {
        "name": "oracle_1px_soft_raw",
        "trainable": False,
        "group": "diagnostic",
        "description": "Oracle kontinu 1-px identik 1A (batas atas diagnostik, non-trainable).",
        "params": {"eps": 1e-8},
    },
    {
        "name": "oracle_binary_w0_w1",
        "trainable": False,
        "group": "diagnostic",
        "description": "Oracle biner murni {W0, W1} per piksel (diagnostik, non-trainable).",
        "params": {"tie_value": 0.5},
    },
    {
        "name": "soft_smooth_17px",
        "trainable": False,
        "group": "diagnostic",
        "description": "Oracle kontinu halus 17x17 berbobot |W0-W1|^2 (diagnostik skala spasial).",
        "params": {"kernel_size": 17, "eps": 1e-6, "base_prior_weight": 1e-4},
    },
    {
        "name": "soft_smooth_33px",
        "trainable": False,
        "group": "diagnostic",
        "description": "Oracle kontinu halus 33x33 berbobot |W0-W1|^2 (diagnostik skala spasial).",
        "params": {"kernel_size": 33, "eps": 1e-6, "base_prior_weight": 1e-4},
    },
    {
        "name": "g0_heuristic_no_train",
        "trainable": False,
        "group": "diagnostic",
        "description": "Heuristik G0 tanpa training & tanpa GT (ketajaman tepi lokal W0 vs W1, diagnostik).",
        "params": {"kernel_size": 5, "sharpness": 4.0, "max_delta": 0.25, "min_diff": 0.03},
    },
    # ---- Kurva Skala Diagnostik (1/1, 1/2, 1/4, 1/8) — Non-Trainable ----
    {
        "name": "scale_curve_1_1",
        "trainable": False,
        "group": "scale_curve",
        "description": "Diagnostik kurva skala 1/1 (penuh) berbobot |W0-W1|^2.",
        "params": {"scale_divisor": 1, "base_prior_weight": 1e-4},
    },
    {
        "name": "scale_curve_1_2",
        "trainable": False,
        "group": "scale_curve",
        "description": "Diagnostik kurva skala 1/2 berbobot |W0-W1|^2 lalu upsample bilinear.",
        "params": {"scale_divisor": 2, "base_prior_weight": 1e-4},
    },
    {
        "name": "scale_curve_1_4",
        "trainable": False,
        "group": "scale_curve",
        "description": "Diagnostik kurva skala 1/4 berbobot |W0-W1|^2 lalu upsample bilinear.",
        "params": {"scale_divisor": 4, "base_prior_weight": 1e-4},
    },
    {
        "name": "scale_curve_1_8",
        "trainable": False,
        "group": "scale_curve",
        "description": "Diagnostik kurva skala 1/8 berbobot |W0-W1|^2 lalu upsample bilinear.",
        "params": {"scale_divisor": 8, "base_prior_weight": 1e-4},
    },
)

CANDIDATE_SPEC_MAP: Dict[str, Dict[str, Any]] = {spec["name"]: spec for spec in CANDIDATE_SPECS}
TRAINABLE_CANDIDATE_NAMES: Tuple[str, ...] = tuple(
    spec["name"] for spec in CANDIDATE_SPECS if bool(spec["trainable"])
)
ALL_CANDIDATE_NAMES: Tuple[str, ...] = tuple(spec["name"] for spec in CANDIDATE_SPECS)


# ----------------------------------------------------------------------------- Helper IO & Guardrail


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
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    tmp.replace(dest)
    return dest


def _write_jsonl_atomic(records: Sequence[Mapping[str, Any]], dest: Path) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    lines = [json.dumps(rec, ensure_ascii=False, sort_keys=True) for rec in records]
    payload = ("\n".join(lines) + "\n") if lines else ""
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(dest)
    return dest


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_output_dir(out_dir: Path, data_root: Optional[Path] = None) -> Path:
    """
    Tolak keras penulisan ke path/folder beku (`pretrained/`, `m1_diag_anatomy_80/`,
    `Val`, `Test`, `model/`, `00_SOURCE_VIDEO`..`06_CHECKPOINTS`, dll.).
    """
    raw_str = str(out_dir).replace("\\", "/")
    raw_lower = raw_str.lower()
    raw_parts = [p.lower() for p in Path(out_dir).parts if p]

    for tok in FORBIDDEN_OUTPUT_PATH_TOKENS:
        if tok in raw_lower:
            raise ValueError(
                f"Output dir {out_dir} mengandung token path beku/terlarang {tok!r}; gunakan folder baru."
            )
    for seg in raw_parts:
        if seg in FORBIDDEN_OUTPUT_SEGMENTS:
            raise ValueError(
                f"Output dir {out_dir} mengandung segmen path beku/terlarang {seg!r}; gunakan folder baru."
            )

    resolved = Path(out_dir).resolve()
    res_lower = str(resolved).replace("\\", "/").lower()
    for tok in FORBIDDEN_OUTPUT_PATH_TOKENS:
        if tok in res_lower:
            raise ValueError(
                f"Output dir ter-resolve {resolved} mengandung token beku/terlarang {tok!r}."
            )
    for seg in (p.lower() for p in resolved.parts if p):
        if seg in FORBIDDEN_OUTPUT_SEGMENTS:
            raise ValueError(
                f"Output dir ter-resolve {resolved} mengandung segmen beku/terlarang {seg!r}."
            )

    if data_root is not None:
        root = Path(data_root).resolve()
        for rel in FROZEN_OUTPUT_SUBDIRS:
            frozen = (root / rel).resolve()
            if resolved == frozen or frozen in resolved.parents:
                raise ValueError(
                    f"Output dir {resolved} berada di dalam folder beku {frozen}; gunakan folder terpisah."
                )
    return resolved


def validate_series_name(series_raw: Any) -> str:
    """Validasi `Series_Group_ID` berada di 10 seri Train v3 terkunci; tolak seri asing."""
    sg = str(series_raw or "").strip().upper()
    if not sg:
        raise ValueError("Series_Group_ID kosong pada baris manifest.")
    if sg not in ALL_LOCKED_SERIES_SET:
        raise ValueError(
            f"Seri asing/tidak dikenal pada manifest precheck: {sg!r}. "
            f"Hanya 10 seri Train v3 terkunci yang diizinkan."
        )
    return sg


def partition_manifest_rows(
    rows: Sequence[Mapping[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Pisahkan baris manifest secara deterministik menjadi `(dev_rows, holdout_rows)`.
    Menolak keras seri asing, `triplet_id` kosong, `clip_id` kosong, atau duplikat `triplet_id`.
    """
    dev_rows: List[Dict[str, Any]] = []
    holdout_rows: List[Dict[str, Any]] = []
    seen_tids: set[str] = set()

    for idx, row in enumerate(rows):
        sg = validate_series_name(row.get("Series_Group_ID"))
        tid = str(row.get("triplet_id") or "").strip()
        cid = str(row.get("clip_id") or "").strip()
        if not tid:
            raise ValueError(f"Baris manifest #{idx} tidak memiliki triplet_id.")
        if not cid:
            raise ValueError(f"Baris manifest #{idx} ({tid}) tidak memiliki clip_id.")
        if tid in seen_tids:
            raise ValueError(f"Duplikat triplet_id terdeteksi pada manifest: {tid!r}")
        seen_tids.add(tid)

        item = dict(row)
        item["Series_Group_ID"] = sg
        item["triplet_id"] = tid
        item["clip_id"] = cid
        if sg in LOCKED_DEV_SERIES_SET:
            item["split"] = "dev"
            dev_rows.append(item)
        else:
            item["split"] = "holdout"
            holdout_rows.append(item)

    return dev_rows, holdout_rows


def load_and_partition_manifest(
    manifest_path: Path,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Muat CSV manifest terkunci lalu pisahkan menjadi `(all_rows, dev_rows, holdout_rows)`."""
    mp = Path(manifest_path)
    if not mp.is_file():
        raise FileNotFoundError(f"Manifest precheck tidak ditemukan: {mp}")
    raw_rows = _read_csv(mp)
    if not raw_rows:
        raise ValueError(f"Manifest precheck kosong: {mp}")
    dev_rows, holdout_rows = partition_manifest_rows(raw_rows)
    all_rows = list(dev_rows) + list(holdout_rows)
    return all_rows, dev_rows, holdout_rows


# ----------------------------------------------------------------------------- Ekspor Fungsi Target L_occ Terpadu (Untuk 2B & 2C)


def _validate_4d_rgb_and_logit(w0, w1, gt, m0_logit):
    import torch

    if not isinstance(w0, torch.Tensor):
        w0 = torch.as_tensor(w0, dtype=torch.float32)
    if not isinstance(w1, torch.Tensor):
        w1 = torch.as_tensor(w1, dtype=torch.float32, device=w0.device)
    if not isinstance(gt, torch.Tensor):
        gt = torch.as_tensor(gt, dtype=torch.float32, device=w0.device)
    if not isinstance(m0_logit, torch.Tensor):
        m0_logit = torch.as_tensor(m0_logit, dtype=torch.float32, device=w0.device)

    w0 = w0.to(dtype=torch.float32)
    w1 = w1.to(device=w0.device, dtype=torch.float32)
    gt = gt.to(device=w0.device, dtype=torch.float32)
    m0_logit = m0_logit.to(device=w0.device, dtype=torch.float32)

    if w0.ndim != 4 or w1.ndim != 4 or gt.ndim != 4:
        raise ValueError(
            f"w0, w1, gt wajib bertensor 4D (B, C, H, W); diterima w0={tuple(w0.shape)}, "
            f"w1={tuple(w1.shape)}, gt={tuple(gt.shape)}."
        )
    if w0.shape != w1.shape or w0.shape != gt.shape:
        raise ValueError(
            f"Dimensi w0, w1, gt harus identik; diterima w0={tuple(w0.shape)}, "
            f"w1={tuple(w1.shape)}, gt={tuple(gt.shape)}."
        )
    if m0_logit.ndim == 3:
        m0_logit = m0_logit.unsqueeze(1)
    if m0_logit.ndim != 4 or m0_logit.shape[0] != w0.shape[0] or m0_logit.shape[2:] != w0.shape[2:]:
        raise ValueError(
            f"Dimensi m0_logit tidak cocok dengan (B, 1, H, W) dari w0={tuple(w0.shape)}; "
            f"diterima m0_logit={tuple(m0_logit.shape)}."
        )
    if m0_logit.shape[1] != 1:
        raise ValueError(f"m0_logit wajib memiliki 1 kanal, diterima shape={tuple(m0_logit.shape)}.")
    return w0, w1, gt, m0_logit


def _box_smooth_replicate(x, kernel_size: int):
    import torch.nn.functional as F

    k = int(kernel_size)
    if k <= 1:
        return x
    if k % 2 == 0:
        raise ValueError(f"kernel_size wajib bilangan ganjil >= 1, diterima {k}.")
    pad = k // 2
    x_pad = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    return F.avg_pool2d(x_pad, kernel_size=k, stride=1)


def _compute_soft_smooth_target(w0, w1, gt, m_base, kernel_size: int, eps: float, base_prior_weight: float):
    d = w0 - w1
    num = ((gt - w1) * d).sum(dim=1, keepdim=True)
    den = (d * d).sum(dim=1, keepdim=True)

    prior = float(base_prior_weight)
    num_s = _box_smooth_replicate(num, kernel_size) + prior * _box_smooth_replicate(m_base, kernel_size)
    den_s = _box_smooth_replicate(den, kernel_size) + prior + float(eps)
    return (num_s / den_s).clamp(0.0, 1.0)


def _sobel_edge_energy(rgb):
    import torch
    import torch.nn.functional as F

    gray = rgb.mean(dim=1, keepdim=True)
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        dtype=torch.float32,
        device=rgb.device,
    ).view(1, 1, 3, 3)
    ky = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        dtype=torch.float32,
        device=rgb.device,
    ).view(1, 1, 3, 3)
    g_pad = F.pad(gray, (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(g_pad, kx)
    gy = F.conv2d(g_pad, ky)
    return torch.sqrt(gx * gx + gy * gy + 1e-6)


def compute_l_occ_target_tensor(
    w0,
    w1,
    gt,
    m0_logit,
    target_name: str,
    params: Optional[Mapping[str, Any]] = None,
):
    """
    Hitung tensor target supervisi mask L_occ bertipe `torch.Tensor` dengan shape `(B, 1, H, W)`
    dalam rentang `[0.0, 1.0]`.

    Fungsi ini WAJIB dipakai bersama oleh `scripts/precheck_mocc_oracle.py` (2B) dan
    `scripts/train_ifnet_anime_v2.py` (2C) agar definisi target 100% identik tanpa drift.
    """
    import torch
    import torch.nn.functional as F

    name = str(target_name or "").strip()
    if name == NO_L_OCC_TARGET:
        raise ValueError(
            "target_name='no_l_occ' menonaktifkan L_occ; jangan panggil compute_l_occ_target_tensor."
        )
    if name not in CANDIDATE_SPEC_MAP:
        raise ValueError(
            f"target_name tidak dikenal: {name!r}. Pilihan valid: {sorted(CANDIDATE_SPEC_MAP.keys())}"
        )

    w0_t, w1_t, gt_t, m0_t = _validate_4d_rgb_and_logit(w0, w1, gt, m0_logit)
    spec = CANDIDATE_SPEC_MAP[name]
    cfg: Dict[str, Any] = dict(spec.get("params", {}))
    if params is not None:
        cfg.update(dict(params))

    m_base = torch.sigmoid(m0_t)

    # ---- 4 Kandidat Trainable Rev 2 §3 ----
    if name == "hard_double_gated_1px":
        margin = float(cfg.get("margin", 0.03))
        min_diff = float(cfg.get("min_diff", 0.04))
        e0 = (w0_t - gt_t).abs().mean(dim=1, keepdim=True)
        e1 = (w1_t - gt_t).abs().mean(dim=1, keepdim=True)
        diff01 = (w0_t - w1_t).abs().mean(dim=1, keepdim=True)
        confident = ((e1 - e0).abs() > margin) & (diff01 > min_diff)
        hard_choice = (e0 < e1).to(dtype=torch.float32)
        return torch.where(confident, hard_choice, m_base).clamp(0.0, 1.0)

    if name == "soft_double_gated_1px":
        margin = float(cfg.get("margin", 0.03))
        min_diff = float(cfg.get("min_diff", 0.04))
        temp = max(float(cfg.get("temp", 0.02)), 1e-6)
        e0 = (w0_t - gt_t).abs().mean(dim=1, keepdim=True)
        e1 = (w1_t - gt_t).abs().mean(dim=1, keepdim=True)
        diff01 = (w0_t - w1_t).abs().mean(dim=1, keepdim=True)
        g_margin = torch.sigmoid(((e1 - e0).abs() - margin) / temp)
        g_diff = torch.sigmoid((diff01 - min_diff) / temp)
        gate = g_margin * g_diff
        m_soft = torch.sigmoid((e1 - e0) / temp)
        return ((1.0 - gate) * m_base + gate * m_soft).clamp(0.0, 1.0)

    if name in ("soft_smooth_5px", "soft_smooth_17px", "soft_smooth_33px"):
        k = int(cfg["kernel_size"])
        eps = float(cfg.get("eps", 1e-6))
        prior = float(cfg.get("base_prior_weight", 1e-4))
        return _compute_soft_smooth_target(w0_t, w1_t, gt_t, m_base, k, eps, prior)

    if name == "soft_binary_smooth_5px":
        k = int(cfg.get("kernel_size", 5))
        temp = max(float(cfg.get("temp", 0.02)), 1e-6)
        eps = float(cfg.get("eps", 1e-6))
        prior = float(cfg.get("base_prior_weight", 1e-4))
        e0 = (w0_t - gt_t).abs().mean(dim=1, keepdim=True)
        e1 = (w1_t - gt_t).abs().mean(dim=1, keepdim=True)
        w_diff2 = ((w0_t - w1_t) ** 2).sum(dim=1, keepdim=True)
        soft_bin = torch.sigmoid((e1 - e0) / temp)
        num_s = _box_smooth_replicate(w_diff2 * soft_bin, k) + prior * _box_smooth_replicate(m_base, k)
        den_s = _box_smooth_replicate(w_diff2, k) + prior + eps
        return (num_s / den_s).clamp(0.0, 1.0)

    # ---- Kandidat Diagnostik ----
    if name == "oracle_1px_soft_raw":
        eps = float(cfg.get("eps", 1e-8))
        d = w0_t - w1_t
        num = ((gt_t - w1_t) * d).sum(dim=1, keepdim=True)
        den = (d * d).sum(dim=1, keepdim=True)
        alpha = torch.where(den > eps, num / den.clamp_min(eps), torch.full_like(den, 0.5))
        return alpha.clamp(0.0, 1.0)

    if name == "oracle_binary_w0_w1":
        tie_val = float(cfg.get("tie_value", 0.5))
        e0 = (w0_t - gt_t).abs().mean(dim=1, keepdim=True)
        e1 = (w1_t - gt_t).abs().mean(dim=1, keepdim=True)
        out = torch.where(
            e0 < e1,
            torch.ones_like(e0),
            torch.where(e1 < e0, torch.zeros_like(e0), torch.full_like(e0, tie_val)),
        )
        return out.clamp(0.0, 1.0)

    if name == "g0_heuristic_no_train":
        # Murni bebas GT: hanya memakai W0, W1, dan m_base
        k = int(cfg.get("kernel_size", 5))
        sharpness = float(cfg.get("sharpness", 4.0))
        max_delta = float(cfg.get("max_delta", 0.25))
        min_diff = float(cfg.get("min_diff", 0.03))
        edge0 = _box_smooth_replicate(_sobel_edge_energy(w0_t), k)
        edge1 = _box_smooth_replicate(_sobel_edge_energy(w1_t), k)
        diff01 = _box_smooth_replicate((w0_t - w1_t).abs().mean(dim=1, keepdim=True), k)
        gate = torch.sigmoid((diff01 - min_diff) / 0.02)
        pref = torch.tanh(sharpness * (edge0 - edge1))
        return (m_base + max_delta * gate * pref).clamp(0.0, 1.0)

    if name.startswith("scale_curve_1_"):
        div = int(cfg.get("scale_divisor", 1))
        if div < 1:
            raise ValueError(f"scale_divisor wajib >= 1, diterima {div}.")
        prior = float(cfg.get("base_prior_weight", 1e-4))
        d = w0_t - w1_t
        num = ((gt_t - w1_t) * d).sum(dim=1, keepdim=True)
        den = (d * d).sum(dim=1, keepdim=True)
        if div == 1:
            out = (num + prior * m_base) / (den + prior + 1e-8)
            return out.clamp(0.0, 1.0)
        h, w = int(w0_t.shape[2]), int(w0_t.shape[3])
        th = max(1, h // div)
        tw = max(1, w // div)
        num_lr = F.interpolate(num, size=(th, tw), mode="area")
        den_lr = F.interpolate(den, size=(th, tw), mode="area")
        mb_lr = F.interpolate(m_base, size=(th, tw), mode="area")
        m_lr = ((num_lr + prior * mb_lr) / (den_lr + prior + 1e-8)).clamp(0.0, 1.0)
        m_up = F.interpolate(m_lr, size=(h, w), mode="bilinear", align_corners=False)
        return m_up.clamp(0.0, 1.0)

    raise ValueError(f"Handler target_name belum terdefinisi: {name!r}")


# ----------------------------------------------------------------------------- Agregasi, Bootstrap & Keputusan Deterministik (Dev-Only)


def clip_clustered_ratio_bootstrap(
    records: Sequence[Mapping[str, Any]],
    num_key: str,
    den_key: str,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> Dict[str, Any]:
    """Bootstrap klaster per `clip_id` deterministik identik 1A untuk rasio agregat `sum(num)/sum(den)`."""
    by_clip: Dict[str, Tuple[float, float]] = {}
    for rec in records:
        cid = str(rec["clip_id"])
        nu, de = by_clip.get(cid, (0.0, 0.0))
        by_clip[cid] = (nu + float(rec.get(num_key, 0.0)), de + float(rec.get(den_key, 0.0)))

    cids = sorted(by_clip.keys())
    n_clusters = len(cids)
    nums = np.array([by_clip[c][0] for c in cids], dtype=np.float64)
    dens = np.array([by_clip[c][1] for c in cids], dtype=np.float64)
    tot_den = float(dens.sum())
    point = float(nums.sum() / tot_den) if tot_den > 0.0 else 0.0
    if n_clusters == 0 or tot_den <= 0.0 or int(n_bootstrap) <= 0:
        return {"point": point, "ci_lo": point, "ci_hi": point, "n_clusters": n_clusters}

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n_clusters, size=(int(n_bootstrap), n_clusters))
    b_num = nums[idx].sum(axis=1)
    b_den = dens[idx].sum(axis=1)
    valid = b_den > 0.0
    if not np.any(valid):
        return {"point": point, "ci_lo": point, "ci_hi": point, "n_clusters": n_clusters}
    ratios = b_num[valid] / b_den[valid]
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return {
        "point": float(point),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "n_clusters": n_clusters,
    }


def _aggregate_split_candidates(
    records: Sequence[Mapping[str, Any]],
    candidate_names: Sequence[str],
    *,
    clean_lpips_max_degrade: float,
    n_bootstrap: int,
    bootstrap_seed: int,
    prefix: str,
) -> Dict[str, Dict[str, Any]]:
    """Agregasi metrik seluruh kandidat pada satu split secara terisolasi."""
    out: Dict[str, Dict[str, Any]] = {}
    for c_idx, cname in enumerate(candidate_names):
        spec = CANDIDATE_SPEC_MAP[cname]
        num_key = f"cand__{cname}__n_recovered"
        den_key = "n_damaged"
        clean_num_key = f"cand__{cname}__clean_delta_sum"
        clean_den_key = "n_clean"

        rec_boot = clip_clustered_ratio_bootstrap(
            records,
            num_key=num_key,
            den_key=den_key,
            n_bootstrap=n_bootstrap,
            seed=int(bootstrap_seed) + c_idx * 17,
        )
        tot_damaged = int(sum(int(r.get(den_key, 0)) for r in records))
        tot_recovered = int(sum(int(r.get(num_key, 0)) for r in records))
        tot_clean = int(sum(int(r.get(clean_den_key, 0)) for r in records))

        if tot_clean > 0:
            clean_delta = float(sum(float(r.get(clean_num_key, 0.0)) for r in records)) / float(tot_clean)
        else:
            deltas = [float(r.get(f"cand__{cname}__clean_lpips_delta", 0.0)) for r in records]
            clean_delta = float(np.mean(deltas)) if deltas else 0.0

        rec_pct = float(rec_boot["point"]) * 100.0
        ci_lo_pct = float(rec_boot["ci_lo"]) * 100.0
        ci_hi_pct = float(rec_boot["ci_hi"]) * 100.0
        clean_pass = bool(clean_delta <= float(clean_lpips_max_degrade))

        out[cname] = {
            "target_name": cname,
            "trainable": bool(spec["trainable"]),
            "group": str(spec["group"]),
            "params": copy.deepcopy(spec["params"]),
            f"{prefix}_recovery_rate": float(rec_boot["point"]),
            f"{prefix}_recovery_pct": rec_pct,
            f"{prefix}_recovery_ci95_lo_pct": ci_lo_pct,
            f"{prefix}_recovery_ci95_hi_pct": ci_hi_pct,
            f"{prefix}_delta_lpips_clean": float(clean_delta),
            f"{prefix}_clean_gate_pass": clean_pass,
            "n_damaged_pixels": tot_damaged,
            "n_recovered_pixels": tot_recovered,
            "n_clean_pixels": tot_clean,
            "n_clips": int(rec_boot["n_clusters"]),
        }
    return out


def _aggregate_binary_by_d0(dev_records: Sequence[Mapping[str, Any]]) -> Tuple[Optional[Dict[str, Any]], str]:
    """
    Agregasi diagnostik oracle biner `{W0, W1}` per kategori D0 jika `--with-d0` diaktifkan
    dan seluruh record dev memiliki field `binary_by_d0_counts`. Default: `(None, "no_pixel_map")`.
    """
    if not dev_records or not all(isinstance(r.get("binary_by_d0_counts"), Mapping) for r in dev_records):
        return None, "no_pixel_map"

    totals: Dict[str, Tuple[int, int]] = {}
    for rec in dev_records:
        counts = rec["binary_by_d0_counts"]
        for cat, vals in counts.items():
            n_rec_prev, n_dmg_prev = totals.get(str(cat), (0, 0))
            totals[str(cat)] = (
                n_rec_prev + int(vals.get("n_recovered", 0)),
                n_dmg_prev + int(vals.get("n_damaged", 0)),
            )

    summary: Dict[str, Any] = {}
    for cat in sorted(totals.keys()):
        n_rec, n_dmg = totals[cat]
        summary[cat] = {
            "n_damaged_pixels": n_dmg,
            "n_recovered_pixels": n_rec,
            "recovery_pct": (100.0 * float(n_rec) / float(n_dmg)) if n_dmg > 0 else 0.0,
        }
    return summary, "computed_with_d0_pixel_map"


def select_l_occ_decision(
    dev_records: Sequence[Mapping[str, Any]],
    holdout_records: Optional[Sequence[Mapping[str, Any]]] = None,
    *,
    candidate_names: Sequence[str] = ALL_CANDIDATE_NAMES,
    clean_lpips_max_degrade: float = CLEAN_LPIPS_MAX_DEGRADE,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_B,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    locked_manifest_triplet_ids: Optional[Sequence[str]] = None,
    locked_manifest_identities: Optional[Sequence[Tuple[str, str, str]]] = None,
    locked_manifest_missing: bool = False,
    truncated_by_max_samples: bool = False,
) -> Dict[str, Any]:
    """
    Keputusan seleksi target L_occ 100% deterministik dan 100% EKSKLUSIF dari `dev_records`.
    - Fail-closed (`ValueError`) bila `dev_records` kosong.
    - Hanya 4 kandidat trainable Rev 2 (`TRAINABLE_CANDIDATE_NAMES`) yang boleh terpilih.
    - Saat `no_l_occ`, `g1_reference_target = "soft_smooth_5px"`.
    - `holdout_records` HANYA masuk ke `holdout_diagnostic_only` dengan RNG terpisah dan
      tidak pernah memengaruhi `selected_target`, `l_occ_enabled`, `selected_target_params`,
      `g1_reference_recovery_pct`, maupun `candidates_dev`.
    """
    if not dev_records:
        raise ValueError("dev_records kosong; seleksi target L_occ wajib memiliki minimal 1 sampel dev.")

    # Guard ketat: pastikan tidak ada baris holdout yang menyusup ke dev_records
    for r in dev_records:
        sg = validate_series_name(r.get("Series_Group_ID"))
        if sg not in LOCKED_DEV_SERIES_SET:
            raise ValueError(
                f"Kebocoran holdout terdeteksi di dev_records: Series_Group_ID={sg!r} bukan seri dev."
            )

    holdout_list = list(holdout_records) if holdout_records is not None else []
    for r in holdout_list:
        sg = validate_series_name(r.get("Series_Group_ID"))
        if sg not in LOCKED_HOLDOUT_SERIES_SET:
            raise ValueError(
                f"Seri dev terdeteksi di holdout_records: Series_Group_ID={sg!r} bukan seri holdout."
            )

    # 1. Agregasi DEV saja (RNG independen total dari holdout)
    candidates_dev = _aggregate_split_candidates(
        dev_records,
        candidate_names,
        clean_lpips_max_degrade=clean_lpips_max_degrade,
        n_bootstrap=n_bootstrap,
        bootstrap_seed=int(bootstrap_seed),
        prefix="dev",
    )

    # 2. Seleksi pemenang deterministik (HANYA 4 kandidat trainable Rev 2 + lolos clean gate)
    rank_map = {name: idx for idx, name in enumerate(TRAINABLE_CANDIDATE_NAMES)}
    trainable_set = frozenset(TRAINABLE_CANDIDATE_NAMES)
    eligible: List[Dict[str, Any]] = [
        cand
        for cand in candidates_dev.values()
        if (
            str(cand["target_name"]) in trainable_set
            and bool(cand["trainable"])
            and bool(cand["dev_clean_gate_pass"])
        )
    ]
    eligible.sort(
        key=lambda c: (
            -round(float(c["dev_recovery_pct"]), 9),
            round(float(c["dev_delta_lpips_clean"]), 9),
            rank_map.get(str(c["target_name"]), 9999),
            str(c["target_name"]),
        )
    )

    if eligible:
        winner = eligible[0]
        selected_target = str(winner["target_name"])
        l_occ_enabled = True
        selected_target_params = copy.deepcopy(winner["params"])
        g1_reference_target = selected_target
        g1_reference_recovery_pct = float(winner["dev_recovery_pct"])
    else:
        selected_target = NO_L_OCC_TARGET
        l_occ_enabled = False
        selected_target_params = {}
        if G1_FALLBACK_REF_TARGET not in candidates_dev:
            raise ValueError(
                f"Kandidat acuan fallback G1 {G1_FALLBACK_REF_TARGET!r} tidak ditemukan pada candidates_dev."
            )
        g1_reference_target = G1_FALLBACK_REF_TARGET
        g1_reference_recovery_pct = float(candidates_dev[G1_FALLBACK_REF_TARGET]["dev_recovery_pct"])

    # 3. Blok diagnostik holdout terpisah total (RNG offset independen, tidak menyentuh seleksi)
    holdout_candidates = _aggregate_split_candidates(
        holdout_list,
        candidate_names,
        clean_lpips_max_degrade=clean_lpips_max_degrade,
        n_bootstrap=n_bootstrap,
        bootstrap_seed=int(bootstrap_seed) + 100003,
        prefix="holdout",
    )

    # 4. Evaluasi status resmi `precheck_official` (#527/#550)
    selection_series = sorted({str(r["Series_Group_ID"]) for r in dev_records})
    holdout_series_present = sorted({str(r["Series_Group_ID"]) for r in holdout_list})
    dev_clip_ids = {str(r["clip_id"]) for r in dev_records}
    holdout_clip_ids = {str(r["clip_id"]) for r in holdout_list}
    selection_clip_count = len(dev_clip_ids)
    holdout_clip_count = len(holdout_clip_ids)
    clip_overlap = sorted(dev_clip_ids & holdout_clip_ids)

    ineligible_reasons: List[str] = []
    if truncated_by_max_samples:
        ineligible_reasons.append("truncated_by_max_samples")
    if set(selection_series) != LOCKED_DEV_SERIES_SET:
        ineligible_reasons.append(
            f"dev_series_incomplete ({len(selection_series)}/{len(LOCKED_DEV_SERIES_SET)})"
        )
    if selection_clip_count != OFFICIAL_DEV_CLIP_COUNT:
        ineligible_reasons.append(
            f"dev_clip_count={selection_clip_count} (wajib {OFFICIAL_DEV_CLIP_COUNT})"
        )
    if set(holdout_series_present) != LOCKED_HOLDOUT_SERIES_SET:
        ineligible_reasons.append(
            f"holdout_series_incomplete ({len(holdout_series_present)}/{len(LOCKED_HOLDOUT_SERIES_SET)})"
        )
    if holdout_clip_count != OFFICIAL_HOLDOUT_CLIP_COUNT:
        ineligible_reasons.append(
            f"holdout_clip_count={holdout_clip_count} (wajib {OFFICIAL_HOLDOUT_CLIP_COUNT})"
        )
    if clip_overlap:
        ineligible_reasons.append(f"dev_holdout_clip_id_overlap ({len(clip_overlap)} klip)")
    if locked_manifest_missing:
        ineligible_reasons.append("locked_manifest_missing")
    if locked_manifest_identities is not None:
        expected_identities = {
            (str(t).strip(), str(c).strip(), str(s).strip().upper())
            for t, c, s in locked_manifest_identities
        }
        actual_identities = {
            (str(r["triplet_id"]).strip(), str(r["clip_id"]).strip(), str(r["Series_Group_ID"]).strip().upper())
            for r in dev_records
        } | {
            (str(r["triplet_id"]).strip(), str(r["clip_id"]).strip(), str(r["Series_Group_ID"]).strip().upper())
            for r in holdout_list
        }
        if actual_identities != expected_identities:
            ineligible_reasons.append("manifest_identity_mismatch")
    elif locked_manifest_triplet_ids is not None:
        expected_tids = {str(t).strip() for t in locked_manifest_triplet_ids if str(t).strip()}
        actual_tids = {str(r["triplet_id"]) for r in dev_records} | {
            str(r["triplet_id"]) for r in holdout_list
        }
        if actual_tids != expected_tids:
            ineligible_reasons.append("manifest_triplet_id_mismatch")

    precheck_official = len(ineligible_reasons) == 0
    decision_basis = DECISION_BASIS_OFFICIAL if precheck_official else DECISION_BASIS_PARTIAL

    binary_by_d0, binary_by_d0_reason = _aggregate_binary_by_d0(dev_records)

    return {
        "schema_version": SCHEMA_VERSION,
        "precheck_official": bool(precheck_official),
        "official_ineligible_reasons": ineligible_reasons,
        "decision_basis": decision_basis,
        "selection_series": selection_series,
        "selection_clip_count": int(selection_clip_count),
        "dev_series": list(LOCKED_DEV_SERIES),
        "holdout_series": list(LOCKED_HOLDOUT_SERIES),
        "dev_clip_count": int(selection_clip_count),
        "holdout_clip_count": int(holdout_clip_count),
        "dev_sample_count": len(dev_records),
        "holdout_sample_count": len(holdout_list),
        "selected_target": selected_target,
        "l_occ_enabled": bool(l_occ_enabled),
        "selected_target_params": selected_target_params,
        "g1_reference_target": g1_reference_target,
        "g1_reference_recovery_pct": float(g1_reference_recovery_pct),
        "trainable_candidates_allowed": list(TRAINABLE_CANDIDATE_NAMES),
        "clean_lpips_max_degrade": float(clean_lpips_max_degrade),
        "damaged_lpips_thresh": float(DAMAGED_LPIPS_THRESH),
        "recovered_rel_drop": float(RECOVERED_REL_DROP),
        "binary_by_d0": binary_by_d0,
        "binary_by_d0_reason": binary_by_d0_reason,
        "candidates_dev": candidates_dev,
        "holdout_diagnostic_only": {
            "warning": "DIAGNOSTIC_ONLY_DO_NOT_USE_FOR_SELECTION",
            "holdout_series": list(LOCKED_HOLDOUT_SERIES),
            "holdout_clip_count": int(holdout_clip_count),
            "holdout_sample_count": len(holdout_list),
            "candidates": holdout_candidates,
        },
    }


# ----------------------------------------------------------------------------- Runner Evaluasi Pre-check & Resume JSONL Atomik


def _default_rife_precheck_runner_factory(pretrained_path: Path, device: str):
    """
    Lazy factory pembungkus IFNet_HDv3 beku dari 1A (`SpatialTimestepIFNetWrapper`)
    yang mengembalikan `pred`, `w0`, `w1`, `mask`, dan `mask_logit` persis dari blok akhir.
    """
    import torch
    from scripts.diag_rife_anime_anatomy import (
        SpatialTimestepIFNetWrapper,
        load_ifnet_checkpoint_strict,
    )

    dev = torch.device(device)
    flownet = load_ifnet_checkpoint_strict(Path(pretrained_path), dev)
    wrapper = SpatialTimestepIFNetWrapper(flownet)

    @torch.inference_mode()
    def _run(img_a: np.ndarray, img_c: np.ndarray) -> Dict[str, np.ndarray]:
        ta = torch.from_numpy(np.ascontiguousarray(img_a, dtype=np.float32)).permute(2, 0, 1).unsqueeze(0).to(dev)
        tc = torch.from_numpy(np.ascontiguousarray(img_c, dtype=np.float32)).permute(2, 0, 1).unsqueeze(0).to(dev)
        out = wrapper.forward_detailed(ta, tc, timestep=0.5)
        return {
            "pred": out["pred"][0].permute(1, 2, 0).detach().cpu().numpy().astype(np.float32),
            "w0": out["w0"][0].permute(1, 2, 0).detach().cpu().numpy().astype(np.float32),
            "w1": out["w1"][0].permute(1, 2, 0).detach().cpu().numpy().astype(np.float32),
            "mask": out["mask"][0, 0].detach().cpu().numpy().astype(np.float32),
            "mask_logit": out["mask_logit"][0, 0].detach().cpu().numpy().astype(np.float32),
        }

    return _run


def _default_lpips_fn_factory(device: str):
    import torch
    from scripts.diag_rife_anime_anatomy import _default_lpips_spatial_fn

    fn, _models = _default_lpips_spatial_fn(torch.device(device))
    return fn


def _default_decode_fn(data_root: Path, row: Mapping[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    from scripts.diag_rife_anime_anatomy import _default_decode_triplet_1080p

    return _default_decode_triplet_1080p(data_root, row)


def _default_d0_cat_map_fn_factory(
    data_root: Path,
    device: str,
    *,
    flow_fn_override: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
):
    """
    Lazy factory opsional untuk `--with-d0` yang memanggil API asli D0 1A secara read-only.
    Tidak pernah dipanggil bila `--with-d0` tidak aktif (default `False`).
    """
    from scripts.diag_rife_anime_anatomy import (
        DEFAULT_TEACHERS_DIR_REL,
        D0_CATEGORIES,
        _default_teacher_flow_factory,
        compute_grid_b_d0_and_tmap,
        compute_grid_b_photo_errors,
        detect_hard_cut_or_held,
    )

    if flow_fn_override is not None:
        flow_fn = flow_fn_override
    else:
        import torch

        teachers_dir = Path(data_root) / DEFAULT_TEACHERS_DIR_REL
        flow_fn, _models = _default_teacher_flow_factory(teachers_dir, torch.device(device))

    def _fn(
        img_a: np.ndarray,
        img_b: np.ndarray,
        img_c: np.ndarray,
        base_lpips_map: np.ndarray,
        w0: np.ndarray,
        w1: np.ndarray,
    ) -> Tuple[np.ndarray, Tuple[str, ...]]:
        cut_info = detect_hard_cut_or_held(img_a, img_b, img_c)
        flow_ba = flow_fn(img_b, img_a)
        flow_ab = flow_fn(img_a, img_b)
        flow_bc = flow_fn(img_b, img_c)
        flow_cb = flow_fn(img_c, img_b)
        pe = compute_grid_b_photo_errors(img_a, img_b, img_c, flow_ba, flow_bc)
        d0_res = compute_grid_b_d0_and_tmap(
            damaged_mask=(np.asarray(base_lpips_map, dtype=np.float32) > float(DAMAGED_LPIPS_THRESH)),
            is_hard_cut_or_held=bool(cut_info["is_hard_cut_or_held"]),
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
        return d0_res["cat_map"], D0_CATEGORIES

    return _fn


def evaluate_single_triplet(
    row: Mapping[str, Any],
    img_a: np.ndarray,
    img_b_gt: np.ndarray,
    img_c: np.ndarray,
    rife_runner: Callable[[np.ndarray, np.ndarray], Mapping[str, np.ndarray]],
    lpips_spatial_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    candidate_names: Sequence[str] = ALL_CANDIDATE_NAMES,
    *,
    damaged_lpips_thresh: float = DAMAGED_LPIPS_THRESH,
    recovered_rel_drop: float = RECOVERED_REL_DROP,
    device: str = "cpu",
    fingerprint: str = "",
    d0_cat_map_fn: Optional[Callable[..., Tuple[np.ndarray, Sequence[str]]]] = None,
) -> Dict[str, Any]:
    """Evaluasi 1 triplet 1080p penuh pada seluruh kandidat target L_occ."""
    import torch

    sg = validate_series_name(row.get("Series_Group_ID"))
    split = "dev" if sg in LOCKED_DEV_SERIES_SET else "holdout"
    rife_out = rife_runner(img_a, img_c)
    pred_base = np.asarray(rife_out["pred"], dtype=np.float32)
    w0_np = np.asarray(rife_out["w0"], dtype=np.float32)
    w1_np = np.asarray(rife_out["w1"], dtype=np.float32)
    m0_logit_np = np.asarray(rife_out["mask_logit"], dtype=np.float32)
    gt_np = np.asarray(img_b_gt, dtype=np.float32)

    base_lpips_map = np.asarray(lpips_spatial_fn(pred_base, gt_np), dtype=np.float32)
    damaged_mask = base_lpips_map > float(damaged_lpips_thresh)
    clean_mask = ~damaged_mask

    n_damaged = int(damaged_mask.sum())
    n_clean = int(clean_mask.sum())

    rec: Dict[str, Any] = {
        "fingerprint": str(fingerprint),
        "triplet_id": str(row["triplet_id"]),
        "clip_id": str(row["clip_id"]),
        "Series_Group_ID": sg,
        "split": split,
        "diag_role": str(row.get("diag_role") or ""),
        "frame_h": int(gt_np.shape[0]),
        "frame_w": int(gt_np.shape[1]),
        "n_damaged": n_damaged,
        "n_clean": n_clean,
        "base_damaged_lpips_mean": float(base_lpips_map[damaged_mask].mean()) if n_damaged > 0 else 0.0,
        "base_clean_lpips_mean": float(base_lpips_map[clean_mask].mean()) if n_clean > 0 else 0.0,
    }

    dev = torch.device(device)
    binary_cand_lpips_map: Optional[np.ndarray] = None
    with torch.inference_mode():
        w0_t = torch.from_numpy(np.ascontiguousarray(w0_np)).permute(2, 0, 1).unsqueeze(0).to(dev)
        w1_t = torch.from_numpy(np.ascontiguousarray(w1_np)).permute(2, 0, 1).unsqueeze(0).to(dev)
        gt_t = torch.from_numpy(np.ascontiguousarray(gt_np)).permute(2, 0, 1).unsqueeze(0).to(dev)
        m0_t = torch.from_numpy(np.ascontiguousarray(m0_logit_np)).unsqueeze(0).unsqueeze(0).to(dev)

        for cname in candidate_names:
            m_target_t = compute_l_occ_target_tensor(w0_t, w1_t, gt_t, m0_t, cname)
            pred_cand_t = (m_target_t * w0_t + (1.0 - m_target_t) * w1_t).clamp(0.0, 1.0)
            pred_cand_np = pred_cand_t[0].permute(1, 2, 0).detach().cpu().numpy().astype(np.float32)

            cand_lpips_map = np.asarray(lpips_spatial_fn(pred_cand_np, gt_np), dtype=np.float32)
            if cname == "oracle_binary_w0_w1":
                binary_cand_lpips_map = cand_lpips_map

            if n_damaged > 0:
                rel_drop = (base_lpips_map[damaged_mask] - cand_lpips_map[damaged_mask]) / np.maximum(
                    base_lpips_map[damaged_mask], 1e-6
                )
                n_rec = int(np.sum(rel_drop >= float(recovered_rel_drop)))
                rec_rate = float(n_rec) / float(n_damaged)
            else:
                n_rec = 0
                rec_rate = 0.0

            if n_clean > 0:
                clean_diff = cand_lpips_map[clean_mask] - base_lpips_map[clean_mask]
                clean_delta_sum = float(np.sum(clean_diff, dtype=np.float64))
                clean_delta_mean = clean_delta_sum / float(n_clean)
            else:
                clean_delta_sum = 0.0
                clean_delta_mean = 0.0

            rec[f"cand__{cname}__n_recovered"] = n_rec
            rec[f"cand__{cname}__recovery_rate"] = rec_rate
            rec[f"cand__{cname}__clean_delta_sum"] = clean_delta_sum
            rec[f"cand__{cname}__clean_lpips_delta"] = clean_delta_mean

        # Pastikan peta oracle_binary_w0_w1 selalu tersedia saat --with-d0 walau candidate_names kustom
        if d0_cat_map_fn is not None and split == "dev" and binary_cand_lpips_map is None:
            m_bin_t = compute_l_occ_target_tensor(w0_t, w1_t, gt_t, m0_t, "oracle_binary_w0_w1")
            pred_bin_t = (m_bin_t * w0_t + (1.0 - m_bin_t) * w1_t).clamp(0.0, 1.0)
            pred_bin_np = pred_bin_t[0].permute(1, 2, 0).detach().cpu().numpy().astype(np.float32)
            binary_cand_lpips_map = np.asarray(lpips_spatial_fn(pred_bin_np, gt_np), dtype=np.float32)

    # Opsional `--with-d0`: hitung breakdown piksel oracle biner per kategori D0 (diagnostik saja)
    if d0_cat_map_fn is not None and binary_cand_lpips_map is not None and split == "dev":
        cat_map, cat_names = d0_cat_map_fn(img_a, gt_np, img_c, base_lpips_map, w0_np, w1_np)
        cat_map_arr = np.asarray(cat_map)
        rel_drop_all = (base_lpips_map - binary_cand_lpips_map) / np.maximum(base_lpips_map, 1e-6)
        rec_mask = rel_drop_all >= float(recovered_rel_drop)
        d0_counts: Dict[str, Dict[str, int]] = {}
        for idx_c, cat_name in enumerate(cat_names, start=1):
            c_mask = (cat_map_arr == idx_c) & damaged_mask
            d0_counts[str(cat_name)] = {
                "n_damaged": int(c_mask.sum()),
                "n_recovered": int((c_mask & rec_mask).sum()),
            }
        rec["binary_by_d0_counts"] = d0_counts

    return rec


def build_resume_fingerprint(
    manifest_sha256: str,
    candidate_names: Sequence[str],
    *,
    pretrained_path: Optional[Path] = None,
    with_d0: bool = False,
    damaged_lpips_thresh: float = DAMAGED_LPIPS_THRESH,
    recovered_rel_drop: float = RECOVERED_REL_DROP,
    clean_lpips_max_degrade: float = CLEAN_LPIPS_MAX_DEGRADE,
) -> str:
    """Bangun fingerprint SHA-256 yang mengikat manifest, SHA-256 checkpoint aktual, kandidat, dan ambang."""
    pretrained_sha = ""
    pretrained_name = ""
    if pretrained_path is not None:
        pp = Path(pretrained_path)
        pretrained_name = pp.name
        if pp.is_file():
            pretrained_sha = sha256_file(pp)

    payload = {
        "schema_version": SCHEMA_VERSION,
        "manifest_sha256": str(manifest_sha256),
        "pretrained_name": pretrained_name,
        "pretrained_sha256": pretrained_sha,
        "candidate_names": list(candidate_names),
        "candidate_params": {k: CANDIDATE_SPEC_MAP[k]["params"] for k in candidate_names},
        "with_d0": bool(with_d0),
        "damaged_lpips_thresh": float(damaged_lpips_thresh),
        "recovered_rel_drop": float(recovered_rel_drop),
        "clean_lpips_max_degrade": float(clean_lpips_max_degrade),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def load_resume_jsonl(
    progress_jsonl: Path,
    meta_json: Path,
    expected_fingerprint: str,
    manifest_by_tid: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Muat checkpoint JSONL atomik jika fingerprint cocok; tolak keras bila fingerprint berbeda
    atau identitas baris (`triplet_id`, `clip_id`, `Series_Group_ID`) tidak cocok manifest aktif.
    Mengabaikan secara aman hanya baris ujung terpotong (crash saat penulisan).
    """
    if not progress_jsonl.is_file():
        return {}
    if not meta_json.is_file():
        raise ValueError(
            f"File progres {progress_jsonl} ada tetapi metadata fingerprint {meta_json} tidak ditemukan."
        )
    meta = json.loads(meta_json.read_text(encoding="utf-8"))
    found_fp = str(meta.get("fingerprint") or "")
    if found_fp != str(expected_fingerprint):
        raise ValueError(
            f"Fingerprint resume tidak cocok pada {meta_json}: tersimpan={found_fp!r}, "
            f"diharapkan={expected_fingerprint!r}. Gunakan direktori baru atau jalankan tanpa --resume."
        )

    raw_lines = [ln for ln in progress_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    loaded: Dict[str, Dict[str, Any]] = {}
    last_idx = len(raw_lines) - 1
    for idx, line in enumerate(raw_lines):
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            if idx == last_idx:
                # Baris ujung terpotong akibat crash: abaikan secara aman
                continue
            raise ValueError(f"Baris JSONL korup pada {progress_jsonl}:{idx + 1}: {exc}") from exc

        if not isinstance(obj, dict):
            raise ValueError(f"Entri JSONL bukan objek JSON pada {progress_jsonl}:{idx + 1}.")

        row_fp = str(obj.get("fingerprint") or "")
        if row_fp != str(expected_fingerprint):
            raise ValueError(
                f"Fingerprint baris JSONL tidak cocok pada {progress_jsonl}:{idx + 1}: "
                f"tersimpan={row_fp!r}, diharapkan={expected_fingerprint!r}."
            )

        tid = str(obj.get("triplet_id") or "").strip()
        cid = str(obj.get("clip_id") or "").strip()
        sg = str(obj.get("Series_Group_ID") or "").strip().upper()
        if not tid or not cid or not sg:
            raise ValueError(
                f"Identitas record tidak lengkap pada {progress_jsonl}:{idx + 1} "
                f"(triplet_id={tid!r}, clip_id={cid!r}, Series_Group_ID={sg!r})."
            )

        if manifest_by_tid is not None:
            if tid not in manifest_by_tid:
                raise ValueError(
                    f"Record resume triplet_id={tid!r} tidak ditemukan pada manifest aktif."
                )
            exp_row = manifest_by_tid[tid]
            if cid != str(exp_row["clip_id"]) or sg != str(exp_row["Series_Group_ID"]):
                raise ValueError(
                    f"Identitas record resume tidak cocok manifest untuk {tid!r}: "
                    f"resume=({cid!r}, {sg!r}) vs manifest=({exp_row['clip_id']!r}, {exp_row['Series_Group_ID']!r})."
                )

        loaded[tid] = obj
    return loaded


def _write_precheck_markdown(report_path: Path, decision: Mapping[str, Any]) -> Path:
    lines: List[str] = [
        "# Laporan Pre-Check Empiris Target `L_occ` & Oracle `M_occ` (Milestone 2 — Paket 2B Rev 2)",
        "",
        f"- **Schema:** `{decision['schema_version']}`",
        f"- **Status Resmi (`precheck_official`):** `{decision['precheck_official']}` (`decision_basis={decision['decision_basis']}`)",
        f"- **Seri Seleksi (`selection_clip_count={decision['selection_clip_count']}`):** `{', '.join(decision['selection_series'])}`",
        f"- **Target Terpilih (`selected_target`):** `{decision['selected_target']}` (`l_occ_enabled={decision['l_occ_enabled']}`)",
        f"- **Parameter Target Terpilih:** `{json.dumps(decision['selected_target_params'], sort_keys=True)}`",
        f"- **Acuan Gap `G1`:** `{decision['g1_reference_target']}` = `{decision['g1_reference_recovery_pct']:.2f}%`",
        f"- **Syarat Area Bersih:** `dev_delta_lpips_clean <= +{decision['clean_lpips_max_degrade']:.4f}`",
        f"- **Diagnostik `binary_by_d0`:** `{decision['binary_by_d0_reason']}`",
        "",
        "## 1. Evaluasi 4 Kandidat Trainable Rev 2 pada 7 Seri Dev (Penentu Keputusan)",
        "",
        "| Kandidat | Recovery Dev (%) | CI95 Dev (%) | ΔLPIPS Clean Dev | Lolos Clean |",
        "|---|---:|---:|---:|---:|",
    ]
    for cname, m in decision["candidates_dev"].items():
        if not m.get("trainable"):
            continue
        lines.append(
            f"| `{cname}` | {m['dev_recovery_pct']:.2f}% | "
            f"[{m['dev_recovery_ci95_lo_pct']:.2f}%, {m['dev_recovery_ci95_hi_pct']:.2f}%] | "
            f"{m['dev_delta_lpips_clean']:+.6f} | `{m['dev_clean_gate_pass']}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Pembanding Diagnostik & Kurva Skala (Dev, Non-Trainable)",
            "",
            "| Diagnostik | Grup | Recovery Dev (%) | CI95 Dev (%) | ΔLPIPS Clean Dev |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for cname, m in decision["candidates_dev"].items():
        if m.get("trainable"):
            continue
        lines.append(
            f"| `{cname}` | `{m['group']}` | {m['dev_recovery_pct']:.2f}% | "
            f"[{m['dev_recovery_ci95_lo_pct']:.2f}%, {m['dev_recovery_ci95_hi_pct']:.2f}%] | "
            f"{m['dev_delta_lpips_clean']:+.6f} |"
        )

    hd = decision["holdout_diagnostic_only"]
    lines.extend(
        [
            "",
            f"## 3. Blok Diagnostik Holdout Terpisah (`{hd['holdout_clip_count']}` Klip, 3 Seri Holdout — TIDAK DIPAKAI SELEKSI)",
            "",
            f"> **Peringatan:** `{hd['warning']}` — metrik di bawah murni diagnostik dan tidak memengaruhi `selected_target` maupun `g1_reference_recovery_pct`.",
            "",
            "| Kandidat | Recovery Holdout (%) | CI95 Holdout (%) | ΔLPIPS Clean Holdout |",
            "|---|---:|---:|---:|",
        ]
    )
    for cname, m in hd["candidates"].items():
        if m.get("group") == "scale_curve":
            continue
        lines.append(
            f"| `{cname}` | {m['holdout_recovery_pct']:.2f}% | "
            f"[{m['holdout_recovery_ci95_lo_pct']:.2f}%, {m['holdout_recovery_ci95_hi_pct']:.2f}%] | "
            f"{m['holdout_delta_lpips_clean']:+.6f} |"
        )

    return _write_text_atomic("\n".join(lines) + "\n", report_path)


def run_precheck_mocc_oracle(
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    manifest_path: Optional[Path] = None,
    pretrained_path: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    device: str = "cuda",
    resume: bool = True,
    with_d0: bool = False,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_B,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    candidate_names: Sequence[str] = ALL_CANDIDATE_NAMES,
    max_samples: Optional[int] = None,
    decode_fn: Optional[Callable[[Path, Mapping[str, Any]], Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    rife_runner: Optional[Callable[[np.ndarray, np.ndarray], Mapping[str, np.ndarray]]] = None,
    lpips_spatial_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    d0_cat_map_fn: Optional[Callable[..., Tuple[np.ndarray, Sequence[str]]]] = None,
) -> Dict[str, Any]:
    """Jalankan pipeline pre-check M_occ oracle lengkap dengan resume JSONL atomik."""
    t0 = time.time()
    root = Path(data_root)
    mp = Path(manifest_path) if manifest_path is not None else (root / DEFAULT_MANIFEST_REL)
    pp = Path(pretrained_path) if pretrained_path is not None else (root / DEFAULT_PRETRAINED_REL)
    od = validate_output_dir(
        Path(out_dir) if out_dir is not None else (root / DEFAULT_OUT_DIR_REL),
        data_root=root,
    )
    od.mkdir(parents=True, exist_ok=True)

    all_rows, _dev_rows_full, _holdout_rows_full = load_and_partition_manifest(mp)
    truncated = False
    if max_samples is not None:
        if int(max_samples) < len(all_rows):
            truncated = True
        all_rows = all_rows[: int(max_samples)]

    manifest_by_tid: Dict[str, Dict[str, Any]] = {str(r["triplet_id"]): r for r in all_rows}

    # Muat tuple identitas penuh (triplet_id, clip_id, Series_Group_ID) dari manifest terkunci resmi (#557)
    locked_manifest_path = root / DEFAULT_MANIFEST_REL
    locked_identities: Optional[List[Tuple[str, str, str]]] = None
    locked_manifest_missing = False
    if locked_manifest_path.is_file():
        locked_all, _, _ = load_and_partition_manifest(locked_manifest_path)
        locked_identities = [
            (str(r["triplet_id"]), str(r["clip_id"]), str(r["Series_Group_ID"]))
            for r in locked_all
        ]
    else:
        locked_manifest_missing = True

    manifest_sha = sha256_file(mp)
    fp = build_resume_fingerprint(
        manifest_sha,
        candidate_names,
        pretrained_path=pp,
        with_d0=with_d0,
        damaged_lpips_thresh=DAMAGED_LPIPS_THRESH,
        recovered_rel_drop=RECOVERED_REL_DROP,
        clean_lpips_max_degrade=CLEAN_LPIPS_MAX_DEGRADE,
    )

    progress_jsonl = od / "precheck_progress.jsonl"
    meta_json = od / "precheck_progress.meta.json"

    completed_by_tid: Dict[str, Dict[str, Any]] = {}
    if resume:
        completed_by_tid = load_resume_jsonl(
            progress_jsonl,
            meta_json,
            expected_fingerprint=fp,
            manifest_by_tid=manifest_by_tid,
        )
    else:
        # #546: hapus/kosongkan JSONL lama SEBELUM menulis meta_json baru
        if progress_jsonl.exists():
            progress_jsonl.unlink()

    _write_json_atomic(
        {
            "schema_version": SCHEMA_VERSION,
            "fingerprint": fp,
            "manifest_path": str(mp),
            "manifest_sha256": manifest_sha,
            "pretrained_path": str(pp),
            "pretrained_sha256": sha256_file(pp) if pp.is_file() else "",
            "with_d0": bool(with_d0),
        },
        meta_json,
    )

    need_eval = any(str(r["triplet_id"]) not in completed_by_tid for r in all_rows)
    if need_eval:
        if decode_fn is None:
            decode_fn = _default_decode_fn
        if rife_runner is None:
            rife_runner = _default_rife_precheck_runner_factory(pp, device=device)
        if lpips_spatial_fn is None:
            lpips_spatial_fn = _default_lpips_fn_factory(device=device)
        if with_d0 and d0_cat_map_fn is None:
            d0_cat_map_fn = _default_d0_cat_map_fn_factory(root, device=device)

    ordered_records: List[Dict[str, Any]] = []
    for row in all_rows:
        tid = str(row["triplet_id"])
        if tid in completed_by_tid:
            ordered_records.append(completed_by_tid[tid])
            continue
        img_a, img_b, img_c = decode_fn(root, row)
        rec = evaluate_single_triplet(
            row=row,
            img_a=img_a,
            img_b_gt=img_b,
            img_c=img_c,
            rife_runner=rife_runner,
            lpips_spatial_fn=lpips_spatial_fn,
            candidate_names=candidate_names,
            device=device,
            fingerprint=fp,
            d0_cat_map_fn=d0_cat_map_fn if with_d0 else None,
        )
        completed_by_tid[tid] = rec
        ordered_records.append(rec)
        _write_jsonl_atomic(list(completed_by_tid.values()), progress_jsonl)

    dev_records = [r for r in ordered_records if r["split"] == "dev"]
    holdout_records = [r for r in ordered_records if r["split"] == "holdout"]

    decision = select_l_occ_decision(
        dev_records=dev_records,
        holdout_records=holdout_records,
        candidate_names=candidate_names,
        clean_lpips_max_degrade=CLEAN_LPIPS_MAX_DEGRADE,
        n_bootstrap=n_bootstrap,
        bootstrap_seed=bootstrap_seed,
        locked_manifest_identities=locked_identities,
        locked_manifest_missing=locked_manifest_missing,
        truncated_by_max_samples=truncated,
    )
    decision["manifest_path"] = str(mp)
    decision["manifest_sha256"] = manifest_sha
    decision["pretrained_path"] = str(pp)
    decision["pretrained_sha256"] = sha256_file(pp) if pp.is_file() else ""
    decision["source_mode"] = "full1080p"
    decision["with_d0"] = bool(with_d0)
    decision["elapsed_sec"] = round(time.time() - t0, 3)

    decision_path = _write_json_atomic(decision, od / "precheck_decision.json")
    csv_fields = [
        "triplet_id",
        "clip_id",
        "Series_Group_ID",
        "split",
        "diag_role",
        "frame_h",
        "frame_w",
        "n_damaged",
        "n_clean",
        "base_damaged_lpips_mean",
        "base_clean_lpips_mean",
    ]
    for cname in candidate_names:
        csv_fields.extend(
            [
                f"cand__{cname}__n_recovered",
                f"cand__{cname}__recovery_rate",
                f"cand__{cname}__clean_lpips_delta",
            ]
        )
    csv_path = _write_csv_atomic(ordered_records, csv_fields, od / "precheck_per_sample.csv")
    md_path = _write_precheck_markdown(od / "LAPORAN_PRECHECK_MOCC.md", decision)

    return {
        "decision": decision,
        "decision_path": str(decision_path),
        "per_sample_csv_path": str(csv_path),
        "report_md_path": str(md_path),
        "progress_jsonl_path": str(progress_jsonl),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pre-check empiris kandidat target L_occ & M_occ oracle (dev-only 56 klip, Rev 2)."
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--pretrained", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-resume", action="store_true", help="Mulai ulang tanpa melanjutkan JSONL lama.")
    parser.add_argument(
        "--with-d0",
        action="store_true",
        help="Opsional: hitung breakdown piksel oracle biner per kategori D0 memakai utilitas 1A (diagnostik).",
    )
    parser.add_argument("--n-bootstrap", type=int, default=DEFAULT_BOOTSTRAP_B)
    parser.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    parser.add_argument("--max-samples", type=int, default=None)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    res = run_precheck_mocc_oracle(
        data_root=args.data_root,
        manifest_path=args.manifest,
        pretrained_path=args.pretrained,
        out_dir=args.out_dir,
        device=args.device,
        resume=not args.no_resume,
        with_d0=bool(args.with_d0),
        n_bootstrap=args.n_bootstrap,
        bootstrap_seed=args.bootstrap_seed,
        max_samples=args.max_samples,
    )
    dec = res["decision"]
    print(
        f"[PRECHECK DONE] official={dec['precheck_official']} "
        f"selected_target={dec['selected_target']} "
        f"l_occ_enabled={dec['l_occ_enabled']} "
        f"g1_ref={dec['g1_reference_target']} ({dec['g1_reference_recovery_pct']:.2f}%) "
        f"out={res['decision_path']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
