"""Stage 04i — Standardisasi seleksi, pre-pass GPU ISNet-1080p, dan pemotongan BG presisi Train v3.

Tiga subcommand:
  1. ``select``  : seleksi deterministik (seed=20261211) 300 triplet dari ``train_v3_clean_manifest.csv``
                   (``seg_status == "isnet_valid"``), terstratifikasi tertil gerak (LM/MM/HM) lintas
                   10 anime (5 agen x 60 triplet), menandai 10 sampel ``calib10`` (1/anime = 2/agen)
                   dan 290 ``pilot290``, plus daftar cadangan ``pilot300_backups.csv``.
  2. ``prepass`` : 1x GPU/CPU pass ``ISNet-1080p`` pada frame penuh 1920x1080 dari klip sumber
                   ``02_CLIPS_APPROVED/clips`` (reuse ``04g.decode_clip_bt709`` &
                   ``vfi_v2.character_bg_roi.AnimeCharacterSegmenter``), deteksi kamera statis vs
                   bergerak, pembangunan temporal clean-plate kondisional (hanya bila kamera statis),
                   dan pemotongan awal CPU (kecuali ``--skip-initial-cut``).
  3. ``cut``     : 100% CPU (tanpa CUDA/ONNX), menjalankan resep standar ``CLIP_5303`` Venn
                   (``ISNet-1080p`` + clean-plate kondisional + ``GrabCut`` sadar bayangan & additive
                   hair bloom + opsional poligon manual), dengan invarian keras bit-identik RGB asli
                   (``solid_fg_max_rgb_diff == 0.0`` & ``alpha == 0`` -> ``(0,0,0,0)``).

Modul ini aman di-import tanpa memicu muatan ONNX/CUDA/FFmpeg dan tidak pernah memakai ``shutil.rmtree``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import random
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_ROOT = ROOT / "05_PATCHES_576_V3_CLEAN"
DEFAULT_TRAIN_MANIFEST = DEFAULT_TRAIN_ROOT / "train_v3_clean_manifest.csv"
DEFAULT_OUT_DIR = ROOT / "05_PATCHES_V3_NOBG"
DEFAULT_CENSUS_CSV = ROOT / "09_FIGURES" / "eda_v2_calib" / "corpus_color_hdr_census.csv"
DEFAULT_CLIPS_DIR = ROOT / "02_CLIPS_APPROVED" / "clips"

PILOT_MANIFEST_NAME = "pilot300_manifest.csv"
PILOT_BACKUPS_NAME = "pilot300_backups.csv"
PILOT_META_NAME = "pilot300_meta.json"

DEFAULT_SEED = 20261211
CROP_SIZE = 576
DEVICES = ("auto", "cuda", "cpu")
BATCHES = ("calib10", "pilot290", "all")
FRAME_KEYS = ("A", "B", "C")

# Locked Train v3 motion tertiles (core_flow_p50_mean)
LM_UPPER = 30.84
MM_UPPER = 45.62
STRATA = ("LM", "MM", "HM")

# Exact 5 agents x 60 = 300 quotas across 10 Train anime
AGENT_ANIME_QUOTAS: Tuple[Tuple[str, Tuple[Tuple[str, int], ...]], ...] = (
    ("Venn", (("DEMON_SLAYER", 45), ("KATSUGEKI_TOUKEN_RANBU", 15))),
    ("Beatrice", (("JUJUTSU_KAISEN", 45), ("VIVY", 15))),
    ("Leticia", (("WIND_BREAKER", 40), ("AKUDAMA_DRIVE", 20))),
    ("Xeren", (("SOLO_LEVELING", 30), ("GOD_OF_HIGH_SCHOOL", 30))),
    ("Zenna", (("NARUTO_GROUP", 35), ("FATE_GROUP", 25))),
)

# Target motion strata for calib10 (1 per anime = 2 distinct strata per agent, spanning LM/MM/HM)
CALIB10_TARGET_STRATA: Dict[str, str] = {
    "DEMON_SLAYER": "LM",
    "KATSUGEKI_TOUKEN_RANBU": "HM",
    "JUJUTSU_KAISEN": "MM",
    "VIVY": "LM",
    "WIND_BREAKER": "HM",
    "AKUDAMA_DRIVE": "MM",
    "SOLO_LEVELING": "LM",
    "GOD_OF_HIGH_SCHOOL": "HM",
    "NARUTO_GROUP": "MM",
    "FATE_GROUP": "LM",
}

MANIFEST_COLUMNS = [
    "selection_order",
    "batch",
    "agent",
    "motion_stratum",
    "core_flow_p50_mean",
    "triplet_id",
    "clip_id",
    "Series_Group_ID",
    "step",
    "idx_A",
    "idx_B",
    "idx_C",
    "x0",
    "y0",
    "crop_size",
    "rel_A",
    "rel_B",
    "rel_C",
    "core_flow_p50_ab",
    "core_flow_p50_bc",
    "seg_status",
]

BACKUP_COLUMNS = [
    "backup_rank",
    "agent",
    "motion_stratum",
    "core_flow_p50_mean",
    "triplet_id",
    "clip_id",
    "Series_Group_ID",
    "step",
    "idx_A",
    "idx_B",
    "idx_C",
    "x0",
    "y0",
    "crop_size",
    "rel_A",
    "rel_B",
    "rel_C",
    "core_flow_p50_ab",
    "core_flow_p50_bc",
    "seg_status",
]

# Default CLIP_5303 Venn recipe constants (verified pixel-exact v5 cutout)
DEFAULT_FG_THRESH = 0.80
DEFAULT_BG_THRESH = 0.12
DEFAULT_PLATE_DIFF_THRESH = 15.0
DEFAULT_GRABCUT_ITERS = 5
DEFAULT_SHADOW_GUARD = True
DEFAULT_BLOOM_GUARD = True
DEFAULT_DILATE_PX = 0
DEFAULT_ERODE_PX = 0
DEFAULT_FEATHER_PX = 1
DEFAULT_KEEP_TOP_COMPONENTS = 0
DEFAULT_MIN_COMPONENT_AREA = 300
DEFAULT_MIN_HOLE_AREA = 60
DEFAULT_MIN_ENCLOSED_BG_AREA = 95
DEFAULT_STATIC_SHIFT_THRESH = 1.0
DEFAULT_MIN_NONCUT_FRAMES = 6
DEFAULT_MAX_PLATE_FRAMES = 16
DEFAULT_NON_TARGET_MIN_DIST = 6
DEFAULT_SCENE_CUT_HSV_THRESH = 0.45

_FORBIDDEN_PART_NAMES = {
    "05_patches_576_v3_clean",
    "05_patches_v3_eval",
    "04_triplets",
    "02_clips_approved",
    "05_patches_576_v2",
}


# ----------------------------------------------------------------------------- lazy external loaders

_MOD_CACHE: Dict[str, Any] = {}


def _load_script_module(cache_key: str, script_path: Path) -> Any:
    if cache_key not in _MOD_CACHE:
        spec = importlib.util.spec_from_file_location(cache_key, script_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Gagal memuat modul dari {script_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _MOD_CACHE[cache_key] = module
    return _MOD_CACHE[cache_key]


def load_04g_module(root: Path = ROOT) -> Any:
    return _load_script_module("v3_nobg_04g", Path(root) / "scripts" / "04g_build_clean_train_dataset_v3.py")


def load_roi_module(root: Path = ROOT) -> Any:
    return _load_script_module("v3_nobg_roi", Path(root) / "scripts" / "vfi_v2" / "character_bg_roi.py")


def load_segmenter(device: str = "auto", root: Path = ROOT) -> Any:
    if device not in DEVICES:
        raise ValueError(f"device harus salah satu dari {DEVICES}, didapat {device!r}")
    roi = load_roi_module(root)
    seg = roi.AnimeCharacterSegmenter(prefer_cuda=(device != "cpu"), require_cuda=(device == "cuda"))
    if device == "cuda":
        seg._session()  # fail-fast sebelum menulis direktori output
    return seg


# ----------------------------------------------------------------------------- path & I/O safety

def validate_out_dir(out_dir: str | Path, root: Path = ROOT) -> Path:
    """Tolak --out-dir yang mengarah ke folder sumber/evaluasi/manifest yang dilindungi."""
    raw = Path(out_dir)
    if raw.exists() and raw.is_symlink():
        raise ValueError(f"Menolak --out-dir symlink: {raw}")
    if raw.exists() and not raw.is_dir():
        raise ValueError(f"--out-dir bukan direktori: {raw}")

    resolved = raw.resolve()
    root_res = Path(root).resolve()

    # Check exact forbidden roots or containment inside/above protected dirs
    protected_dirs = [
        root_res / "05_PATCHES_576_V3_CLEAN",
        root_res / "05_PATCHES_V3_EVAL",
        root_res / "04_TRIPLETS",
        root_res / "02_CLIPS_APPROVED",
        root_res / "05_PATCHES_576_V2",
    ]
    exact_forbidden = {
        root_res,
    }
    if resolved in exact_forbidden:
        raise ValueError(f"Menolak --out-dir pada direktori terlarang: {resolved}")

    for prot in protected_dirs:
        if resolved == prot or resolved.is_relative_to(prot) or prot.is_relative_to(resolved):
            raise ValueError(f"Menolak --out-dir karena bertabrakan dengan direktori dilindungi ({prot}): {resolved}")

    # Name-level guard (melindungi juga fixture/path relatif di luar ROOT saat unit test)
    lower_parts = [p.lower() for p in resolved.parts]
    if resolved.name.lower() == "train":
        raise ValueError(f"Menolak --out-dir bernama 'train': {resolved}")
    for part in lower_parts:
        if part in _FORBIDDEN_PART_NAMES:
            raise ValueError(f"Menolak --out-dir di dalam direktori dilindungi ({part}): {resolved}")

    return resolved


def _safe_rel_path(base_dir: Path, rel: str) -> Path:
    base_res = Path(base_dir).resolve()
    target = (base_res / rel).resolve()
    if not target.is_relative_to(base_res):
        raise ValueError(f"Path relatif keluar dari direktori dasar ({base_res}): {rel!r}")
    return target


def _atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp, "w", encoding=encoding, newline="") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def _atomic_write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: row.get(k, "") for k in fieldnames})
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def _atomic_save_png(path: Path, image: Image.Image) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.png")
    try:
        with open(tmp, "wb") as f:
            image.save(f, format="PNG")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


# ----------------------------------------------------------------------------- path layout helpers

def prepass_dir_for(out_dir: Path, anime: str, clip_id: str) -> Path:
    return out_dir / "_prepass" / anime / clip_id


def prepass_alpha_path(out_dir: Path, anime: str, clip_id: str, triplet_id: str, frame_key: str) -> Path:
    return prepass_dir_for(out_dir, anime, clip_id) / f"{triplet_id}_isnet1080_alpha_{frame_key}.png"


def prepass_cleanplate_path(out_dir: Path, anime: str, clip_id: str, triplet_id: str) -> Path:
    return prepass_dir_for(out_dir, anime, clip_id) / f"{triplet_id}_cleanplate.png"


def prepass_cleanplate_mask_path(out_dir: Path, anime: str, clip_id: str, triplet_id: str) -> Path:
    return prepass_dir_for(out_dir, anime, clip_id) / f"{triplet_id}_cleanplate_mask.png"


def prepass_meta_path(out_dir: Path, anime: str, clip_id: str, triplet_id: str) -> Path:
    return prepass_dir_for(out_dir, anime, clip_id) / f"{triplet_id}_meta.json"


def rgba_out_path(out_dir: Path, anime: str, clip_id: str, triplet_id: str, frame_key: str) -> Path:
    return out_dir / anime / clip_id / f"{triplet_id}_{frame_key}.png"


def alpha_out_path(out_dir: Path, anime: str, clip_id: str, triplet_id: str, frame_key: str) -> Path:
    return out_dir / "_alpha" / anime / clip_id / f"{triplet_id}_alpha_{frame_key}.png"


def preview_out_path(out_dir: Path, anime: str, triplet_id: str) -> Path:
    return out_dir / "_preview" / anime / f"{triplet_id}_preview.png"


def cutlog_out_path(out_dir: Path, triplet_id: str) -> Path:
    return out_dir / "_logs" / f"{triplet_id}_cutlog.json"


# ----------------------------------------------------------------------------- subcommand 1: select

def motion_stratum(core_flow_p50_mean: float) -> str:
    if core_flow_p50_mean < LM_UPPER:
        return "LM"
    if core_flow_p50_mean < MM_UPPER:
        return "MM"
    return "HM"


def _compute_stratum_targets(quota: int, avail: Dict[str, int]) -> Dict[str, int]:
    """Bagi kuota anime secara berimbang ke LM/MM/HM, terikat kapasitas tersedia per strata."""
    total_avail = sum(avail[s] for s in STRATA)
    if total_avail < quota:
        raise ValueError(f"Kandidat isnet_valid kurang ({total_avail} < kuota {quota})")
    base = quota // 3
    targets = {s: min(base, avail[s]) for s in STRATA}
    rem = quota - sum(targets.values())
    # Alokasikan sisa secara deterministik ke strata dengan sisa kapasitas terbesar
    while rem > 0:
        progressed = False
        order = sorted(STRATA, key=lambda s: (-(avail[s] - targets[s]), STRATA.index(s)))
        for s in order:
            if rem <= 0:
                break
            if targets[s] < avail[s]:
                targets[s] += 1
                rem -= 1
                progressed = True
        if not progressed:
            break
    return targets


def _clip_round_robin(rows: Sequence[Dict[str, Any]], rng: random.Random) -> List[Dict[str, Any]]:
    """Susun antrean round-robin antar clip_id unik (deterministik via rng)."""
    by_clip: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_clip[r["clip_id"]].append(r)
    clip_ids = sorted(by_clip.keys())
    rng.shuffle(clip_ids)
    for cid in clip_ids:
        rng.shuffle(by_clip[cid])
    ordered: List[Dict[str, Any]] = []
    depth = 0
    while True:
        added = False
        for cid in clip_ids:
            if depth < len(by_clip[cid]):
                ordered.append(by_clip[cid][depth])
                added = True
        if not added:
            break
        depth += 1
    return ordered


def select_pilot300(
    train_manifest_path: Path = DEFAULT_TRAIN_MANIFEST,
    out_dir: Path = DEFAULT_OUT_DIR,
    seed: int = DEFAULT_SEED,
    overwrite: bool = False,
    root: Path = ROOT,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Seleksi deterministik 300 triplet (calib10 + pilot290) + backups dari train_v3_clean_manifest.csv."""
    out_resolved = validate_out_dir(out_dir, root=root)
    manifest_dst = out_resolved / PILOT_MANIFEST_NAME
    backups_dst = out_resolved / PILOT_BACKUPS_NAME
    if not overwrite and (manifest_dst.exists() or backups_dst.exists()):
        raise FileExistsError(
            f"Manifest pilot sudah ada di {out_resolved} ({PILOT_MANIFEST_NAME}/{PILOT_BACKUPS_NAME}). "
            "Gunakan --overwrite untuk menimpa manifest seleksi."
        )

    raw_rows = read_csv_rows(Path(train_manifest_path))
    valid_rows: List[Dict[str, Any]] = []
    for r in raw_rows:
        if r.get("seg_status") != "isnet_valid":
            continue
        p50_ab = float(r["core_flow_p50_ab"])
        p50_bc = float(r["core_flow_p50_bc"])
        p50_mean = 0.5 * (p50_ab + p50_bc)
        enriched = dict(r)
        enriched["core_flow_p50_mean"] = f"{p50_mean:.6f}"
        enriched["_p50_mean"] = p50_mean
        enriched["motion_stratum"] = motion_stratum(p50_mean)
        valid_rows.append(enriched)

    # Sort deterministically so selection is invariant to input CSV row order
    valid_rows.sort(key=lambda x: (x["Series_Group_ID"], x["clip_id"], x["triplet_id"]))

    by_anime: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in valid_rows:
        by_anime[r["Series_Group_ID"]].append(r)

    rng = random.Random(int(seed))
    calib_rows: List[Dict[str, Any]] = []
    pilot290_rows: List[Dict[str, Any]] = []
    backup_rows: List[Dict[str, Any]] = []

    for agent_name, anime_quotas in AGENT_ANIME_QUOTAS:
        for anime, quota in anime_quotas:
            pool = by_anime.get(anime, [])
            if len(pool) < quota:
                raise ValueError(
                    f"Anime {anime} hanya memiliki {len(pool)} triplet isnet_valid (butuh kuota {quota})."
                )

            by_stratum: Dict[str, List[Dict[str, Any]]] = {s: [] for s in STRATA}
            for r in pool:
                by_stratum[r["motion_stratum"]].append(r)

            avail = {s: len(by_stratum[s]) for s in STRATA}
            targets = _compute_stratum_targets(quota, avail)
            queues = {s: _clip_round_robin(by_stratum[s], rng) for s in STRATA}

            chosen: List[Dict[str, Any]] = []
            chosen_ids: set[str] = set()
            used_clips: set[str] = set()
            picked_per_stratum = {s: 0 for s in STRATA}

            # Pass 1: prioritaskan clip_id unik lintas strata (round-robin LM/MM/HM)
            progressed = True
            while len(chosen) < quota and progressed:
                progressed = False
                for s in STRATA:
                    if picked_per_stratum[s] >= targets[s]:
                        continue
                    idx_pick = None
                    for i, cand in enumerate(queues[s]):
                        if cand["triplet_id"] not in chosen_ids and cand["clip_id"] not in used_clips:
                            idx_pick = i
                            break
                    if idx_pick is not None:
                        item = queues[s].pop(idx_pick)
                        chosen.append(item)
                        chosen_ids.add(item["triplet_id"])
                        used_clips.add(item["clip_id"])
                        picked_per_stratum[s] += 1
                        progressed = True

            # Pass 2: jika jumlah clip unik < kuota pada strata tertentu, ambil dari sisa antrean round-robin
            for s in STRATA:
                while picked_per_stratum[s] < targets[s] and queues[s]:
                    item = queues[s].pop(0)
                    if item["triplet_id"] in chosen_ids:
                        continue
                    chosen.append(item)
                    chosen_ids.add(item["triplet_id"])
                    used_clips.add(item["clip_id"])
                    picked_per_stratum[s] += 1

            # Safety fallback jika masih kurang
            if len(chosen) < quota:
                for s in STRATA:
                    while len(chosen) < quota and queues[s]:
                        item = queues[s].pop(0)
                        if item["triplet_id"] not in chosen_ids:
                            chosen.append(item)
                            chosen_ids.add(item["triplet_id"])
                            used_clips.add(item["clip_id"])

            if len(chosen) != quota:
                raise RuntimeError(f"Gagal memenuhi kuota eksak {anime}: {len(chosen)} != {quota}")

            # Pilih tepat 1 sampel calib10 per anime sesuai target strata gerak (fallback ke elemen ke-0)
            target_s = CALIB10_TARGET_STRATA[anime]
            calib_idx = next((i for i, r in enumerate(chosen) if r["motion_stratum"] == target_s), 0)
            calib_item = dict(chosen.pop(calib_idx))
            calib_item["agent"] = agent_name
            calib_item["batch"] = "calib10"
            calib_rows.append(calib_item)

            for item in chosen:
                p_item = dict(item)
                p_item["agent"] = agent_name
                p_item["batch"] = "pilot290"
                pilot290_rows.append(p_item)

            # Sisa pool menjadi cadangan teracak deterministik (prioritaskan clip_id yang belum terpakai)
            remaining = [r for r in pool if r["triplet_id"] not in chosen_ids]
            unused_clip_rem = [r for r in remaining if r["clip_id"] not in used_clips]
            used_clip_rem = [r for r in remaining if r["clip_id"] in used_clips]
            ordered_backups = _clip_round_robin(unused_clip_rem, rng) + _clip_round_robin(used_clip_rem, rng)
            for b_idx, b_item in enumerate(ordered_backups, start=1):
                rec = dict(b_item)
                rec["agent"] = agent_name
                rec["backup_rank"] = b_idx
                backup_rows.append(rec)

    selected_rows = calib_rows + pilot290_rows
    for order_idx, row in enumerate(selected_rows, start=1):
        row["selection_order"] = order_idx

    # Verifikasi invarian seleksi (tahan python -O: raise RuntimeError, bukan assert)
    sel_ids = {r["triplet_id"] for r in selected_rows}
    bak_ids = {r["triplet_id"] for r in backup_rows}
    if len(selected_rows) != 300:
        raise RuntimeError(f"Total pilot wajib 300, didapat {len(selected_rows)}")
    if len(sel_ids) != 300:
        raise RuntimeError("Duplikat triplet_id terdeteksi di pilot300_manifest")
    if len(calib_rows) != 10:
        raise RuntimeError(f"calib10 wajib tepat 10, didapat {len(calib_rows)}")
    if len(pilot290_rows) != 290:
        raise RuntimeError(f"pilot290 wajib tepat 290, didapat {len(pilot290_rows)}")
    if not sel_ids.isdisjoint(bak_ids):
        raise RuntimeError("Overlap triplet_id antara manifest dan backups")

    train_manifest_res = Path(train_manifest_path).resolve()
    pilot_meta = {
        "train_manifest_path": str(train_manifest_res),
        "train_manifest_sha256": _sha256_file(train_manifest_res),
        "seed": int(seed),
        "out_dir": str(out_resolved),
        "n_selected": len(selected_rows),
        "n_calib10": len(calib_rows),
        "n_pilot290": len(pilot290_rows),
        "n_backups": len(backup_rows),
        "timestamp_utc": _utc_now_iso(),
    }

    out_resolved.mkdir(parents=True, exist_ok=True)
    _atomic_write_csv(manifest_dst, MANIFEST_COLUMNS, selected_rows)
    _atomic_write_csv(backups_dst, BACKUP_COLUMNS, backup_rows)
    _atomic_write_text(out_resolved / PILOT_META_NAME, json.dumps(pilot_meta, indent=2, ensure_ascii=False) + "\n")
    return selected_rows, backup_rows


# ----------------------------------------------------------------------------- camera & clean-plate (prepass)

def _load_census_map(census_csv: Path = DEFAULT_CENSUS_CSV) -> Dict[str, Dict[str, str]]:
    if not Path(census_csv).is_file():
        return {}
    return {r["clip_id"]: r for r in read_csv_rows(Path(census_csv))}


def resolve_clip_spec(
    clip_id: str,
    anime: str,
    census_map: Optional[Dict[str, Dict[str, str]]] = None,
    root: Path = ROOT,
    clips_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Resolusi path klip MP4 aman di dalam 02_CLIPS_APPROVED/clips beserta color_range."""
    root_path = Path(root)
    safe_dir = (Path(clips_dir) if clips_dir is not None else (root_path / "02_CLIPS_APPROVED" / "clips")).resolve()

    candidates: List[Path] = []
    color_range = "tv"
    width, height = 1920, 1080
    if census_map and clip_id in census_map:
        crow = census_map[clip_id]
        color_range = crow.get("color_range") or "tv"
        if crow.get("width") and crow.get("height"):
            width, height = int(crow["width"]), int(crow["height"])
        if crow.get("path"):
            candidates.append(root_path / crow["path"])
    candidates.append(safe_dir / anime / f"{clip_id}.mp4")
    candidates.append(safe_dir / f"{clip_id}.mp4")

    for cand in candidates:
        resolved = cand.resolve()
        if resolved.is_relative_to(safe_dir) and resolved.suffix.lower() == ".mp4" and resolved.is_file():
            return {
                "clip_id": clip_id,
                "Series_Group_ID": anime,
                "abs_path": str(resolved),
                "color_range": color_range,
                "width": width,
                "height": height,
            }

    raise FileNotFoundError(
        f"Klip sumber {clip_id} ({anime}) tidak ditemukan di dalam {safe_dir}"
    )


def _hsv_hist_160x90(rgb: np.ndarray) -> np.ndarray:
    small = cv2.resize(rgb, (160, 90), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [12, 8, 8], [0, 180, 0, 256, 0, 256])
    return cv2.normalize(hist, hist, norm_type=cv2.NORM_L1)


def select_non_target_plate_indices(
    frames: Sequence[np.ndarray],
    idx_a: int,
    idx_b: int,
    idx_c: int,
    min_dist: int = DEFAULT_NON_TARGET_MIN_DIST,
    max_frames: int = DEFAULT_MAX_PLATE_FRAMES,
    hsv_cut_thresh: float = DEFAULT_SCENE_CUT_HSV_THRESH,
) -> List[int]:
    """Pilih hingga ``max_frames`` indeks non-target (|i - idx_B| >= min_dist) bebas scene cut."""
    n = len(frames)
    excluded = {idx_a, idx_b, idx_c}
    ref_hist = _hsv_hist_160x90(frames[idx_b])
    valid: List[int] = []
    for i in range(n):
        if i in excluded or abs(i - idx_b) < min_dist:
            continue
        dist = float(cv2.compareHist(ref_hist, _hsv_hist_160x90(frames[i]), cv2.HISTCMP_BHATTACHARYYA))
        if dist <= hsv_cut_thresh:
            valid.append(i)
    if len(valid) <= max_frames:
        return valid
    # Sampel merata sepanjang shot agar pergerakan karakter paling beragam
    picks = sorted({valid[int(round(j * (len(valid) - 1) / (max_frames - 1)))] for j in range(max_frames)})
    return picks


def estimate_camera_shift_px(
    ref_frame: np.ndarray,
    ref_alpha_full: np.ndarray,
    cand_frame: np.ndarray,
    crop_xy: Tuple[int, int] = (0, 0),
    crop_size: int = CROP_SIZE,
) -> float:
    """Estimasi pergeseran kamera (px pada skala frame asli) khusus di wilayah latar (alpha < 0.15).

    Menggunakan PyrLK + RANSAC partial-affine pada fitur latar (mengukur translasi + zoom/rotasi di
    4 sudut kotak crop), dengan fallback phaseCorrelate ber-Hanning bila fitur latar langka.
    """
    h, w = ref_frame.shape[:2]
    scale = 0.5 if w >= 960 else 1.0
    sw, sh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))

    g_ref = cv2.cvtColor(cv2.resize(ref_frame, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    g_cand = cv2.cvtColor(cv2.resize(cand_frame, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    a_small = cv2.resize(ref_alpha_full.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)

    # Masker latar ketat: di luar dilasi karakter agar gerak karakter tidak menipu estimasi kamera
    fg_bin = (a_small >= 0.15).astype(np.uint8)
    fg_dil = cv2.dilate(fg_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)), iterations=1)
    bg_mask = ((fg_dil == 0) * 255).astype(np.uint8)
    if int((bg_mask > 0).sum()) < int(0.08 * sw * sh):
        bg_mask = np.full((sh, sw), 255, dtype=np.uint8)

    pts = cv2.goodFeaturesToTrack(g_ref, maxCorners=220, qualityLevel=0.01, minDistance=12, mask=bg_mask)
    if pts is not None and len(pts) >= 12:
        pts_next, status, _ = cv2.calcOpticalFlowPyrLK(g_ref, g_cand, pts, None, winSize=(21, 21), maxLevel=3)
        ok = (status.reshape(-1) == 1)
        if int(ok.sum()) >= 10:
            p0 = pts[ok].reshape(-1, 2)
            p1 = pts_next[ok].reshape(-1, 2)
            mat, inliers = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=2.0)
            if mat is not None and inliers is not None and int(inliers.sum()) >= 8:
                x0, y0 = crop_xy
                corners = np.array(
                    [
                        [x0 * scale, y0 * scale, 1.0],
                        [(x0 + crop_size) * scale, y0 * scale, 1.0],
                        [x0 * scale, (y0 + crop_size) * scale, 1.0],
                        [(x0 + crop_size) * scale, (y0 + crop_size) * scale, 1.0],
                    ],
                    dtype=np.float64,
                )
                warped = (mat @ corners.T).T
                disps = np.linalg.norm(warped - corners[:, :2], axis=1) / scale
                return float(np.median(disps))

    # Fallback: phaseCorrelate ber-Hanning pada area latar
    win = cv2.createHanningWindow((sw, sh), cv2.CV_64F)
    bg_weight = (bg_mask > 0).astype(np.float64)
    f0 = g_ref.astype(np.float64) * bg_weight
    f1 = g_cand.astype(np.float64) * bg_weight
    if f0.std() < 1.0 or f1.std() < 1.0:
        # Latar benar-benar datar -> cek beda piksel langsung pada area latar; bila berubah >= 2.0, anggap tidak statis (inf)
        bg_bool = bg_mask > 0
        mean_diff = float(np.abs(g_ref[bg_bool].astype(np.float32) - g_cand[bg_bool].astype(np.float32)).mean())
        return 0.0 if mean_diff < 2.0 else float("inf")
    (dx, dy), response = cv2.phaseCorrelate(f0.copy(), f1.copy(), win.copy())
    if response < 0.05:
        return float("inf")
    return float(np.hypot(dx, dy) / scale)


def _masked_quantiles_axis0(
    stack: np.ndarray,
    valid: np.ndarray,
    quantiles: Sequence[float],
) -> List[np.ndarray]:
    """Kuantil ter-vektorisasi sepanjang axis=0 (setara np.nanpercentile linear, tanpa loop per piksel).

    Nilai tidak valid (``~valid``) didorong ke ``+inf`` lalu diurutkan sekali via ``np.sort``; indeks
    bawah/atas dihitung dari jumlah sampel valid ``cnt`` dengan interpolasi linear. Piksel dengan
    ``cnt == 0`` mengembalikan ``np.nan``.
    """
    if stack.ndim != 4:
        raise ValueError(f"stack harus [N,H,W,C], didapat {stack.shape}")
    _, h, w, c = stack.shape
    work = np.where(valid[..., None], stack.astype(np.float32, copy=False), np.float32(np.inf))
    sorted_arr = np.sort(work, axis=0)
    cnt = valid.sum(axis=0).astype(np.int32)
    has = (cnt > 0)[..., None]
    span = np.maximum(cnt - 1, 0).astype(np.float64)

    results: List[np.ndarray] = []
    for q in quantiles:
        pos = float(q) * span
        lo = np.floor(pos).astype(np.intp)
        hi = np.ceil(pos).astype(np.intp)
        frac = (pos - lo)[..., None]
        lo_idx = np.broadcast_to(lo[None, ..., None], (1, h, w, c))
        hi_idx = np.broadcast_to(hi[None, ..., None], (1, h, w, c))
        v_lo = np.where(has, np.take_along_axis(sorted_arr, lo_idx, axis=0)[0], np.float32(0.0)).astype(np.float64)
        v_hi = np.where(has, np.take_along_axis(sorted_arr, hi_idx, axis=0)[0], np.float32(0.0)).astype(np.float64)
        out = np.where(has, v_lo + frac * (v_hi - v_lo), np.nan).astype(np.float32)
        results.append(out)
    return results


def build_temporal_cleanplate(
    crops_rgb: Sequence[np.ndarray],
    crops_alpha: Sequence[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bangun pelat latar bersih bebas ghost dari frame non-target (resep CLIP_5303 v5).

    Mengembalikan ``(bg_clean_u8 [H,W,3], bg_cnt_i32 [H,W], bg_reliable_mask_u8 [H,W])``.
    - Pass utama: dilasi FG radius 15px (31x31 elips) + penolakan outlier temporal > 16 L_inf
      (dan preferensi kuantil-80 unshadowed pada area lantai y > 320).
    - Backfill terbatas: hanya piksel yang belum mencapai cnt >= 2 pada dilasi 31x31 diisi
      dari dilasi sedang 15x15 bila memiliki >= 2 sampel konsisten (mencegah lubang tepi tanpa ghost).
    """
    if not crops_rgb:
        raise ValueError("crops_rgb kosong untuk build_temporal_cleanplate")
    h, w = crops_rgb[0].shape[:2]
    stack = np.stack(crops_rgb, axis=0).astype(np.float32)  # [N, H, W, 3]
    alphas = np.stack(crops_alpha, axis=0).astype(np.float32)  # [N, H, W]

    def _masked_plate(kernel_sz: int) -> Tuple[np.ndarray, np.ndarray]:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_sz, kernel_sz))
        val_list = []
        for a in alphas:
            fg_dil = cv2.dilate((a >= 0.05).astype(np.uint8), k, iterations=1)
            val_list.append(fg_dil == 0)
        val = np.stack(val_list, axis=0)

        med1, p80 = _masked_quantiles_axis0(stack, val, (0.5, 0.8))

        cnt1 = val.sum(axis=0)
        yy = np.arange(h)[:, None]
        ref_plate = np.where((yy > int(0.55 * h))[..., None], p80, med1)
        d_ref = np.abs(stack - ref_plate[None, ...]).max(axis=3)
        val2 = val & ((cnt1[None, ...] < 3) | (d_ref <= 16.0))
        still_has = val2.sum(axis=0) > 0
        val_final = np.where(still_has[None, ...], val2, val)

        (bg_med,) = _masked_quantiles_axis0(stack, val_final, (0.5,))
        bg_cnt = val_final.sum(axis=0).astype(np.int32)
        bg_u8 = np.nan_to_num(bg_med, nan=0.0).round().clip(0, 255).astype(np.uint8)
        return bg_u8, bg_cnt

    bg_strict, cnt_strict = _masked_plate(31)
    if int((cnt_strict < 2).sum()) > 0:
        bg_mid, cnt_mid = _masked_plate(15)
        fill = (cnt_strict < 2) & (cnt_mid >= 2)
        bg_clean = np.where(fill[..., None], bg_mid, bg_strict)
        bg_cnt = np.where(fill, cnt_mid, cnt_strict)
    else:
        bg_clean, bg_cnt = bg_strict, cnt_strict

    bg_mask_u8 = np.where(bg_cnt >= 2, 255, 0).astype(np.uint8)
    return bg_clean, bg_cnt, bg_mask_u8


# ----------------------------------------------------------------------------- subcommand 3: cut (CPU-only)

@dataclass
class CutParams:
    """Parameter resep standar CLIP_5303 Venn (100% CPU, tanpa CUDA)."""

    fg_thresh: float = DEFAULT_FG_THRESH
    bg_thresh: float = DEFAULT_BG_THRESH
    plate_diff_thresh: float = DEFAULT_PLATE_DIFF_THRESH
    grabcut_iters: int = DEFAULT_GRABCUT_ITERS
    disable_cleanplate: bool = False
    shadow_guard: bool = DEFAULT_SHADOW_GUARD
    bloom_guard: bool = DEFAULT_BLOOM_GUARD
    dilate_px: int = DEFAULT_DILATE_PX
    erode_px: int = DEFAULT_ERODE_PX
    feather_px: int = DEFAULT_FEATHER_PX
    keep_top_components: int = DEFAULT_KEEP_TOP_COMPONENTS
    min_component_area: int = DEFAULT_MIN_COMPONENT_AREA
    poly_add: List[List[Tuple[int, int]]] = field(default_factory=list)
    poly_del: List[List[Tuple[int, int]]] = field(default_factory=list)

    def to_log_dict(self) -> Dict[str, Any]:
        return asdict(self)


def parse_polygons(specs: Optional[Sequence[str]], crop_size: int = CROP_SIZE) -> List[List[Tuple[int, int]]]:
    """Parse poligon manual dari string 'x1,y1;x2,y2;x3,y3', JSON list, atau file .json."""
    if not specs:
        return []
    polygons: List[List[Tuple[int, int]]] = []

    def _coerce_poly(raw_pts: Any) -> List[Tuple[int, int]]:
        pts: List[Tuple[int, int]] = []
        for p in raw_pts:
            if not isinstance(p, (list, tuple)) or len(p) != 2:
                raise ValueError(f"Titik poligon tidak valid: {p!r}")
            x = int(np.clip(round(float(p[0])), 0, crop_size - 1))
            y = int(np.clip(round(float(p[1])), 0, crop_size - 1))
            pts.append((x, y))
        if len(pts) < 3:
            raise ValueError(f"Poligon wajib minimal 3 titik, didapat {len(pts)}")
        return pts

    for spec in specs:
        s = str(spec).strip()
        if not s:
            continue
        p_file = Path(s)
        if s.lower().endswith(".json") and p_file.is_file():
            data = json.loads(p_file.read_text(encoding="utf-8"))
            if isinstance(data, list) and data and isinstance(data[0], list) and data[0] and isinstance(data[0][0], (int, float)):
                polygons.append(_coerce_poly(data))
            elif isinstance(data, list):
                for poly in data:
                    polygons.append(_coerce_poly(poly))
            else:
                raise ValueError(f"Format JSON poligon tidak dikenali di {p_file}")
            continue
        if s.startswith("["):
            data = json.loads(s)
            if isinstance(data, list) and data and isinstance(data[0], list) and data[0] and isinstance(data[0][0], (int, float)):
                polygons.append(_coerce_poly(data))
            elif isinstance(data, list):
                for poly in data:
                    polygons.append(_coerce_poly(poly))
            else:
                raise ValueError(f"Format JSON poligon tidak valid: {s!r}")
            continue
        # Format ringkas: "x1,y1;x2,y2;x3,y3" (atau beberapa poligon dipisah "|")
        for chunk in s.split("|"):
            chunk = chunk.strip()
            if not chunk:
                continue
            pts_raw = []
            for pair in chunk.split(";"):
                pair = pair.strip()
                if not pair:
                    continue
                xy = pair.split(",")
                if len(xy) != 2:
                    raise ValueError(f"Pasangan koordinat tidak valid: {pair!r}")
                pts_raw.append((float(xy[0]), float(xy[1])))
            polygons.append(_coerce_poly(pts_raw))
    return polygons


def rasterize_polygons(polygons: Sequence[Sequence[Tuple[int, int]]], hw: Tuple[int, int]) -> np.ndarray:
    mask = np.zeros(hw, dtype=bool)
    if not polygons:
        return mask
    canvas = np.zeros(hw, dtype=np.uint8)
    for poly in polygons:
        arr = np.asarray(poly, dtype=np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(canvas, [arr], 1)
    return canvas > 0


def is_cast_shadow(rgb: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """Deteksi bayangan jatuhan pada permukaan bawah (ratio RGB seragam 0.45..0.96)."""
    rf = rgb.astype(np.float32) + 1.0
    bf = bg.astype(np.float32) + 1.0
    ratio = rf / bf
    mean_r = ratio.mean(axis=2)
    spread_r = ratio.max(axis=2) - ratio.min(axis=2)
    yy = np.arange(rgb.shape[0])[:, None]
    return (yy > int(0.55 * rgb.shape[0])) & (mean_r >= 0.45) & (mean_r <= 0.96) & (spread_r < 0.14)


def is_smooth_bloom_on_static_bg(
    rgb: np.ndarray,
    bg: np.ndarray,
    a1080: np.ndarray,
    bg_rel: np.ndarray,
) -> np.ndarray:
    """Deteksi latar statis yang terkena additive hair/light bloom halus (resep CLIP_5303 v5).

    Invarian fisik: residual (rgb - bg) bersifat aditif hangat (res_R > 4 & mean > 2), halus secara
    spasial (std 5x5 <= 7.5, beda Laplacian 3x3 <= 11.0), dan ISNet-1080p menilainya latar (< 0.18).
    """
    res = rgb.astype(np.float32) - bg.astype(np.float32)
    res_mean = cv2.boxFilter(res, -1, (5, 5), borderType=cv2.BORDER_REPLICATE)
    res_sq = cv2.boxFilter(res * res, -1, (5, 5), borderType=cv2.BORDER_REPLICATE)
    res_std = np.sqrt(np.maximum(res_sq - res_mean * res_mean, 0.0)).max(axis=2)

    dmax = np.abs(res).max(axis=2)
    g_raw = cv2.Laplacian(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32), cv2.CV_32F)
    g_bg = cv2.Laplacian(cv2.cvtColor(bg, cv2.COLOR_RGB2GRAY).astype(np.float32), cv2.CV_32F)
    edge_diff = cv2.boxFilter(np.abs(g_raw - g_bg), -1, (3, 3), borderType=cv2.BORDER_REPLICATE)
    additive_bloom = (res[..., 0] > 4.0) & (res.mean(axis=2) > 2.0)

    return (
        bg_rel
        & additive_bloom
        & (a1080 < 0.18)
        & (dmax <= 44.0)
        & (res_std <= 7.5)
        & (edge_diff <= 11.0)
    )


def cut_frame_cpu(
    rgb_webp: np.ndarray,
    a1080_soft: np.ndarray,
    params: CutParams,
    cleanplate: Optional[np.ndarray] = None,
    cleanplate_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Potong latar 1 frame (100% CPU) dengan invarian keras RGB asli bit-identik.

    Mengembalikan ``(rgba_u8 [H,W,4], alpha_u8 [H,W], metrics_dict)``.
    """
    rgb = np.asarray(rgb_webp, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"rgb_webp harus [H,W,3] uint8, didapat {rgb.shape}")
    h, w = rgb.shape[:2]
    a1080 = np.clip(np.asarray(a1080_soft, dtype=np.float32), 0.0, 1.0)
    if a1080.shape != (h, w):
        raise ValueError(f"a1080_soft bentuk {a1080.shape} != {(h, w)}")

    use_plate = (cleanplate is not None) and (not params.disable_cleanplate)
    bg_rel = np.zeros((h, w), dtype=bool)
    bg_clean: Optional[np.ndarray] = None
    if use_plate:
        bg_clean = np.asarray(cleanplate, dtype=np.uint8)
        if bg_clean.shape != (h, w, 3):
            raise ValueError(f"cleanplate bentuk {bg_clean.shape} != {(h, w, 3)}")
        if cleanplate_mask is not None:
            bg_rel = np.asarray(cleanplate_mask) >= 128
        else:
            bg_rel = bg_clean.max(axis=2) > 0
        if not bg_rel.any():
            use_plate = False

    poly_add_mask = rasterize_polygons(params.poly_add, (h, w))
    poly_del_mask = rasterize_polygons(params.poly_del, (h, w))

    pr_fg_thresh = min(0.35, max(0.05, params.fg_thresh * 0.45))
    strict_bg_fallback = min(0.05, max(0.01, params.bg_thresh * 0.5))
    strict_fg_fallback = min(0.72, max(0.35, params.fg_thresh * 0.90))

    gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)

    if use_plate and bg_clean is not None:
        diff_max = np.abs(rgb.astype(np.float32) - bg_clean.astype(np.float32)).max(axis=2)
        diff_l1 = np.abs(rgb.astype(np.float32) - bg_clean.astype(np.float32)).mean(axis=2)
        shadow = is_cast_shadow(rgb, bg_clean) if params.shadow_guard else np.zeros((h, w), dtype=bool)
        bloom_bg = is_smooth_bloom_on_static_bg(rgb, bg_clean, a1080, bg_rel) if params.bloom_guard else np.zeros((h, w), dtype=bool)

        p_diff = float(params.plate_diff_thresh)
        fg_diff_med_t = p_diff + 4.0
        fg_diff_strong_t = max(p_diff * 2.0, 24.0)
        fg_diff_sure_t = max(p_diff * 2.4, 30.0)

        bg_match = bg_rel & ((diff_max <= p_diff) | (shadow & (a1080 < 0.40)) | bloom_bg)
        fg_diff_strong = bg_rel & (diff_max >= fg_diff_strong_t) & (diff_l1 >= 14.0) & (~shadow) & (~bloom_bg)
        fg_diff_med = bg_rel & (diff_max >= fg_diff_med_t) & (diff_l1 >= 8.5) & (~shadow) & (~bloom_bg)

        gc_mask[(a1080 >= pr_fg_thresh) | fg_diff_med] = cv2.GC_PR_FGD

        sure_bg = ((a1080 < params.bg_thresh) & bg_match) | ((~bg_rel) & (a1080 < strict_bg_fallback))
        sure_bg = cv2.erode(sure_bg.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1).astype(bool)
        gc_mask[sure_bg] = cv2.GC_BGD

        sure_fg = (
            ((a1080 >= params.fg_thresh) & (~bg_match))
            | (fg_diff_strong & (diff_max >= fg_diff_sure_t))
            | ((~bg_rel) & (a1080 >= strict_fg_fallback))
        )
        sure_fg = cv2.erode(sure_fg.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(bool)
        gc_mask[sure_fg] = cv2.GC_FGD
    else:
        gc_mask[a1080 >= pr_fg_thresh] = cv2.GC_PR_FGD
        sure_bg = cv2.erode((a1080 < params.bg_thresh).astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1).astype(bool)
        sure_fg = cv2.erode((a1080 >= params.fg_thresh).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(bool)
        gc_mask[sure_bg] = cv2.GC_BGD
        gc_mask[sure_fg] = cv2.GC_FGD

    # Terapkan poligon manual ke trimap GrabCut (poly_del menang atas poly_add)
    if poly_add_mask.any():
        gc_mask[poly_add_mask] = cv2.GC_FGD
    if poly_del_mask.any():
        gc_mask[poly_del_mask] = cv2.GC_BGD

    fg_seed_cnt = int(((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)).sum())
    bg_seed_cnt = int(((gc_mask == cv2.GC_BGD) | (gc_mask == cv2.GC_PR_BGD)).sum())
    if params.grabcut_iters > 0 and fg_seed_cnt >= 16 and bg_seed_cnt >= 16:
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        cv2.grabCut(rgb, gc_mask, None, bgd_model, fgd_model, int(params.grabcut_iters), cv2.GC_INIT_WITH_MASK)

    fg_bin = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)

    # Pasca-GrabCut: exterior flood-fill latar statis terverifikasi (hanya saat clean-plate aktif)
    if use_plate and bg_clean is not None:
        if params.shadow_guard:
            rf = rgb.astype(np.float32) + 1.0
            bf = bg_clean.astype(np.float32) + 1.0
            ratio = rf / bf
            mean_r = ratio.mean(axis=2)
            spread_r = ratio.max(axis=2) - ratio.min(axis=2)
            yy = np.arange(h)[:, None]
            light_floor_shadow = (
                bg_rel
                & (yy > int(0.69 * h))
                & (mean_r >= 0.79)
                & (mean_r <= 0.98)
                & (spread_r < 0.10)
                & (diff_l1 <= 24.0)
                & (a1080 < 0.88)
            )
        else:
            light_floor_shadow = np.zeros((h, w), dtype=bool)

        p_diff = float(params.plate_diff_thresh)
        strict_diff = min(9.5, p_diff * 0.65)
        exact_static_bg = bg_rel & (
            (((diff_max <= p_diff) & (diff_l1 <= 7.0) & (a1080 < 0.65)) | ((diff_max <= strict_diff) & (diff_l1 <= 4.8)))
            | (shadow & (a1080 < 0.55))
            | light_floor_shadow
            | bloom_bg
        )
        bg_cand = (fg_bin == 0) | exact_static_bg
        num_bg, bg_lbl = cv2.connectedComponents(bg_cand.astype(np.uint8), connectivity=4)
        orig_bg = fg_bin == 0
        exterior_bg = np.zeros_like(orig_bg)
        for lbl in range(1, num_bg):
            comp_m = bg_lbl == lbl
            touches_edge = bool(comp_m[0, :].any() or comp_m[-1, :].any() or comp_m[:, 0].any() or comp_m[:, -1].any())
            if int((comp_m & orig_bg).sum()) >= 35 or touches_edge:
                exterior_bg[comp_m] = True

        enclosed_static = exact_static_bg & (~exterior_bg)
        num_enc, enc_lbl, enc_stats, _ = cv2.connectedComponentsWithStats(enclosed_static.astype(np.uint8), connectivity=4)
        for lbl in range(1, num_enc):
            if int(enc_stats[lbl, cv2.CC_STAT_AREA]) >= DEFAULT_MIN_ENCLOSED_BG_AREA:
                exterior_bg[enc_lbl == lbl] = True

        fg_bin[exterior_bg] = 0

    # Paksakan poligon manual sebelum penyaringan komponen (supaya tambahan kecil tetap selamat bila >= min_area atau di-reapply)
    if poly_add_mask.any():
        fg_bin[poly_add_mask] = 1
    if poly_del_mask.any():
        fg_bin[poly_del_mask] = 0

    # Penyaringan komponen terkoneksi (min_component_area & keep_top_components)
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(fg_bin, connectivity=8)
    kept_labels: List[Tuple[int, int]] = []
    for lbl in range(1, num_lbl):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area >= int(params.min_component_area):
            kept_labels.append((area, lbl))
    kept_labels.sort(key=lambda item: (-item[0], item[1]))
    if int(params.keep_top_components) > 0:
        kept_labels = kept_labels[: int(params.keep_top_components)]

    clean_bin = np.zeros_like(fg_bin)
    for _, lbl in kept_labels:
        clean_bin[labels == lbl] = 1

    # Tutup lubang mikro < 60 px di dalam tubuh karakter
    inv = (1 - clean_bin).astype(np.uint8)
    num_h, h_labels, h_stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    for lbl in range(1, num_h):
        if int(h_stats[lbl, cv2.CC_STAT_AREA]) < DEFAULT_MIN_HOLE_AREA:
            clean_bin[h_labels == lbl] = 1

    # Dilasi / erosi opsional
    if int(params.dilate_px) > 0:
        r = int(params.dilate_px)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        clean_bin = cv2.dilate(clean_bin, k, iterations=1)
    if int(params.erode_px) > 0:
        r = int(params.erode_px)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        clean_bin = cv2.erode(clean_bin, k, iterations=1)

    # Pastikan poligon manual selalu dihormati sebagai override akhir (poly_del menang atas poly_add)
    if poly_add_mask.any():
        clean_bin[poly_add_mask] = 1
    if poly_del_mask.any():
        clean_bin[poly_del_mask] = 0

    # Anti-aliased boundary feathering (default feather_px=1 cocok eksak resep CLIP_5303 v5)
    fpx = int(params.feather_px)
    if fpx <= 0:
        alpha_final = clean_bin.astype(np.float32)
    else:
        dil = cv2.dilate(clean_bin, np.ones((3, 3), np.uint8), iterations=fpx)
        ero = cv2.erode(clean_bin, np.ones((3, 3), np.uint8), iterations=fpx)
        band = (dil - ero) > 0
        alpha_final = clean_bin.astype(np.float32)
        ksize = 2 * fpx + 1
        alpha_blur = cv2.GaussianBlur(alpha_final, (ksize, ksize), 0.65 * fpx)
        alpha_final[band] = alpha_blur[band]
        alpha_final = np.where(alpha_final < 0.04, 0.0, np.where(alpha_final > 0.96, 1.0, alpha_final))

    alpha_u8 = np.round(alpha_final * 255.0).clip(0, 255).astype(np.uint8)
    rgb_out = np.where(alpha_u8[..., None] > 0, rgb, 0).astype(np.uint8)
    rgba = np.dstack([rgb_out, alpha_u8])

    # Invarian keras (assert): RGB pada setiap piksel alpha > 0 wajib 100% bit-identik dengan .webp asli
    kept = alpha_u8 > 0
    kept_max_rgb_diff = (
        float(np.abs(rgb_out[kept].astype(np.int16) - rgb[kept].astype(np.int16)).max()) if kept.any() else 0.0
    )
    solid = alpha_u8 == 255
    solid_fg_max_rgb_diff = (
        float(np.abs(rgb_out[solid].astype(np.int16) - rgb[solid].astype(np.int16)).max()) if solid.any() else 0.0
    )
    bg_zero_mask = alpha_u8 == 0
    bg_max_rgb = int(rgb_out[bg_zero_mask].max()) if bg_zero_mask.any() else 0

    if kept_max_rgb_diff != 0.0:
        raise RuntimeError(f"Invarian gagal: RGB berubah pada alpha > 0 ({kept_max_rgb_diff})")
    if solid_fg_max_rgb_diff != 0.0:
        raise RuntimeError(f"Invarian gagal: solid_fg_max_rgb_diff={solid_fg_max_rgb_diff}")
    if bg_max_rgb != 0:
        raise RuntimeError(f"Invarian gagal: piksel transparan tidak dinolkan ({bg_max_rgb})")

    metrics = {
        "cleanplate_used": bool(use_plate),
        "fg_fraction": round(float((alpha_u8 >= 128).mean()), 6),
        "solid_fg_fraction": round(float(solid.mean()), 6),
        "soft_edge_fraction": round(float(((alpha_u8 > 0) & (alpha_u8 < 255)).mean()), 6),
        "kept_max_rgb_diff": kept_max_rgb_diff,
        "solid_fg_max_rgb_diff": solid_fg_max_rgb_diff,
        "bg_max_rgb": bg_max_rgb,
    }
    return rgba, alpha_u8, metrics


def render_preview_strip(
    triplet_id: str,
    camera_mode: str,
    orig_frames: Dict[str, np.ndarray],
    alphas_u8: Dict[str, Optional[np.ndarray]],
    tile_size: int = CROP_SIZE,
) -> Image.Image:
    """Bangun strip preview gabungan A/B/C: 3 baris x 4 kolom (Original | Checkerboard | Black | Green)."""
    h, w = next(iter(orig_frames.values())).shape[:2]
    yy, xx = np.indices((h, w))
    chk = (((yy // 16) + (xx // 16)) % 2) == 0
    checker = np.where(chk[..., None], np.array([210, 210, 210], np.uint8), np.array([150, 150, 150], np.uint8))
    black = np.zeros((h, w, 3), dtype=np.uint8)
    green = np.full((h, w, 3), (0, 200, 80), dtype=np.uint8)

    def _comp(rgb: np.ndarray, a_u8: np.ndarray, bg: np.ndarray) -> np.ndarray:
        a = (a_u8.astype(np.float32) / 255.0)[..., None]
        return np.clip(rgb.astype(np.float32) * a + bg.astype(np.float32) * (1.0 - a), 0, 255).astype(np.uint8)

    header_h = 26
    canvas = Image.new("RGB", (tile_size * 4, header_h + tile_size * 3), (24, 26, 32))
    draw = ImageDraw.Draw(canvas)
    col_labels = [
        f"Original ({triplet_id} | cam={camera_mode})",
        "Checkerboard",
        "Black",
        "Green",
    ]
    for col_idx, label in enumerate(col_labels):
        draw.text((col_idx * tile_size + 6, 6), label, fill=(235, 238, 245))

    for row_idx, fk in enumerate(FRAME_KEYS):
        rgb = orig_frames[fk]
        a_u8 = alphas_u8.get(fk)
        if a_u8 is None:
            a_u8 = np.zeros((h, w), dtype=np.uint8)
        panels = [rgb, _comp(rgb, a_u8, checker), _comp(rgb, a_u8, black), _comp(rgb, a_u8, green)]
        y_off = header_h + row_idx * tile_size
        fg_pct = float((a_u8 >= 128).mean()) * 100.0
        for col_idx, panel in enumerate(panels):
            tile = Image.fromarray(panel)
            if tile.size != (tile_size, tile_size):
                tile = tile.resize((tile_size, tile_size), Image.Resampling.LANCZOS)
            canvas.paste(tile, (col_idx * tile_size, y_off))
        draw.rectangle([4, y_off + 4, 118, y_off + 22], fill=(0, 0, 0))
        draw.text((8, y_off + 7), f"{fk} | fg={fg_pct:.1f}%", fill=(255, 255, 255))

    return canvas


def _filter_manifest_rows(
    rows: Sequence[Dict[str, str]],
    batch: str = "all",
    agent: Optional[str] = None,
    triplet_id: Optional[str] = None,
) -> List[Dict[str, str]]:
    if batch not in BATCHES:
        raise ValueError(f"--batch harus salah satu dari {BATCHES}, didapat {batch!r}")
    out: List[Dict[str, str]] = []
    for r in rows:
        if triplet_id:
            if r["triplet_id"] == triplet_id:
                out.append(r)
            continue
        if batch != "all" and r.get("batch") != batch:
            continue
        if agent and r.get("agent", "").lower() != agent.lower():
            continue
        out.append(r)
    if triplet_id and not out:
        raise ValueError(f"--triplet-id {triplet_id!r} tidak ditemukan di manifest")
    return out


def _parse_frames_arg(frames_spec: str) -> List[str]:
    items = [s.strip().upper() for s in str(frames_spec).split(",") if s.strip()]
    if not items or any(k not in FRAME_KEYS for k in items):
        raise ValueError(f"--frames harus kombinasi dari A,B,C, didapat {frames_spec!r}")
    # Preserve canonical order without duplicates
    return [k for k in FRAME_KEYS if k in items]


def cut_triplet(
    row: Dict[str, str],
    out_dir: Path,
    train_root: Path,
    params: CutParams,
    frames_to_cut: Sequence[str] = FRAME_KEYS,
    resume: bool = False,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Jalankan pemotongan CPU untuk 1 triplet memakai hasil _prepass & .webp asli."""
    tid = row["triplet_id"]
    clip_id = row["clip_id"]
    anime = row["Series_Group_ID"]
    frame_list = list(frames_to_cut)

    # Cek resume (skip jika semua file target sudah ada)
    if resume:
        outputs_ready = all(
            rgba_out_path(out_dir, anime, clip_id, tid, fk).is_file()
            and alpha_out_path(out_dir, anime, clip_id, tid, fk).is_file()
            for fk in frame_list
        )
        if outputs_ready and preview_out_path(out_dir, anime, tid).is_file() and cutlog_out_path(out_dir, tid).is_file():
            return {"triplet_id": tid, "skipped": True}

    meta_p = prepass_meta_path(out_dir, anime, clip_id, tid)
    if not meta_p.is_file():
        raise FileNotFoundError(f"Metadata prepass tidak ditemukan untuk {tid}: {meta_p}. Jalankan subcommand prepass dulu.")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    camera_mode = meta.get("camera_mode", "moving")

    # Muat seluruh 3 .webp asli (dibutuhkan untuk invariant + preview gabungan A/B/C)
    orig_frames: Dict[str, np.ndarray] = {}
    for fk in FRAME_KEYS:
        webp_path = _safe_rel_path(train_root, row[f"rel_{fk}"])
        if not webp_path.is_file():
            raise FileNotFoundError(f"Berkas .webp asli tidak ditemukan: {webp_path}")
        orig_frames[fk] = np.array(Image.open(webp_path).convert("RGB"), dtype=np.uint8)

    # Muat clean-plate hanya bila camera_mode == "static", tidak ada crop_rgb_mismatch, & tidak di-disable
    cleanplate: Optional[np.ndarray] = None
    cleanplate_mask: Optional[np.ndarray] = None
    cp_path = prepass_cleanplate_path(out_dir, anime, clip_id, tid)
    cp_mask_path = prepass_cleanplate_mask_path(out_dir, anime, clip_id, tid)
    if (
        camera_mode == "static"
        and not meta.get("crop_rgb_mismatch", False)
        and not params.disable_cleanplate
        and cp_path.is_file()
    ):
        cleanplate = np.array(Image.open(cp_path).convert("RGB"), dtype=np.uint8)
        if cp_mask_path.is_file():
            cleanplate_mask = np.array(Image.open(cp_mask_path).convert("L"), dtype=np.uint8)

    # Muat cutlog lama jika hanya memoles sebagian frame (--frames A)
    log_path = cutlog_out_path(out_dir, tid)
    existing_per_frame: Dict[str, Any] = {}
    if log_path.is_file():
        try:
            existing_per_frame = dict(json.loads(log_path.read_text(encoding="utf-8")).get("per_frame", {}))
        except (OSError, json.JSONDecodeError):
            existing_per_frame = {}

    per_frame_log: Dict[str, Any] = dict(existing_per_frame)
    alphas_for_preview: Dict[str, Optional[np.ndarray]] = {}

    for fk in FRAME_KEYS:
        out_rgba_p = rgba_out_path(out_dir, anime, clip_id, tid, fk)
        out_alpha_p = alpha_out_path(out_dir, anime, clip_id, tid, fk)
        if fk in frame_list:
            if not overwrite and not resume and (out_rgba_p.exists() or out_alpha_p.exists()):
                raise FileExistsError(
                    f"Output sudah ada untuk {tid}_{fk}: {out_rgba_p}. Gunakan --overwrite atau --resume."
                )
            a_pre_p = prepass_alpha_path(out_dir, anime, clip_id, tid, fk)
            if not a_pre_p.is_file():
                raise FileNotFoundError(f"Alpha prepass tidak ditemukan: {a_pre_p}")
            a1080_soft = np.array(Image.open(a_pre_p).convert("L"), dtype=np.float32) / 255.0

            rgba_u8, alpha_u8, metrics = cut_frame_cpu(
                orig_frames[fk],
                a1080_soft,
                params=params,
                cleanplate=cleanplate,
                cleanplate_mask=cleanplate_mask,
            )
            _atomic_save_png(out_rgba_p, Image.fromarray(rgba_u8, mode="RGBA"))
            _atomic_save_png(out_alpha_p, Image.fromarray(alpha_u8, mode="L"))

            # Verifikasi ulang PNG RGBA yang baru ditulis dari disk terhadap .webp asli (tahan python -O)
            saved_rgba = np.array(Image.open(out_rgba_p).convert("RGBA"), dtype=np.uint8)
            saved_rgb = saved_rgba[..., :3]
            saved_a = saved_rgba[..., 3]
            saved_kept = saved_a > 0
            saved_kept_diff = (
                float(np.abs(saved_rgb[saved_kept].astype(np.int16) - orig_frames[fk][saved_kept].astype(np.int16)).max())
                if saved_kept.any()
                else 0.0
            )
            saved_bg_mask = saved_a == 0
            saved_bg_max = int(saved_rgb[saved_bg_mask].max()) if saved_bg_mask.any() else 0
            if saved_kept_diff != 0.0:
                raise RuntimeError(
                    f"Verifikasi disk gagal pada {out_rgba_p}: kept_max_rgb_diff={saved_kept_diff}"
                )
            if saved_bg_max != 0:
                raise RuntimeError(
                    f"Verifikasi disk gagal pada {out_rgba_p}: bg_max_rgb={saved_bg_max}"
                )

            alphas_for_preview[fk] = alpha_u8
            per_frame_log[fk] = {
                **metrics,
                "params": params.to_log_dict(),
                "disk_verified": True,
                "rgba_path": str(out_rgba_p),
                "alpha_path": str(out_alpha_p),
            }
        else:
            if out_alpha_p.is_file():
                alphas_for_preview[fk] = np.array(Image.open(out_alpha_p).convert("L"), dtype=np.uint8)
            else:
                alphas_for_preview[fk] = None

    prev_path = preview_out_path(out_dir, anime, tid)
    preview_img = render_preview_strip(tid, camera_mode, orig_frames, alphas_for_preview)
    _atomic_save_png(prev_path, preview_img)

    cutlog = {
        "triplet_id": tid,
        "clip_id": clip_id,
        "Series_Group_ID": anime,
        "agent": row.get("agent", ""),
        "batch": row.get("batch", ""),
        "motion_stratum": row.get("motion_stratum", ""),
        "frames_processed": frame_list,
        "camera_mode": camera_mode,
        "cam_shift_px": meta.get("cam_shift_px"),
        "cleanplate_used": bool(cleanplate is not None),
        "params": params.to_log_dict(),
        "per_frame": per_frame_log,
        "preview_path": str(prev_path),
        "timestamp_utc": _utc_now_iso(),
    }
    _atomic_write_text(log_path, json.dumps(cutlog, indent=2, ensure_ascii=False) + "\n")
    return cutlog


def run_cut(
    out_dir: Path = DEFAULT_OUT_DIR,
    manifest_path: Optional[Path] = None,
    train_root: Path = DEFAULT_TRAIN_ROOT,
    batch: str = "all",
    agent: Optional[str] = None,
    triplet_id: Optional[str] = None,
    frames_to_cut: Sequence[str] = FRAME_KEYS,
    params: Optional[CutParams] = None,
    resume: bool = False,
    overwrite: bool = False,
    root: Path = ROOT,
) -> List[Dict[str, Any]]:
    if resume and overwrite:
        raise ValueError("Tidak dapat memakai --resume dan --overwrite bersamaan.")
    out_resolved = validate_out_dir(out_dir, root=root)
    m_path = Path(manifest_path) if manifest_path is not None else (out_resolved / PILOT_MANIFEST_NAME)
    if not m_path.is_file():
        raise FileNotFoundError(f"Manifest tidak ditemukan: {m_path}. Jalankan select & prepass dulu.")

    selected = _filter_manifest_rows(read_csv_rows(m_path), batch=batch, agent=agent, triplet_id=triplet_id)
    cut_params = params or CutParams()
    results: List[Dict[str, Any]] = []
    for idx, row in enumerate(selected, start=1):
        res = cut_triplet(
            row=row,
            out_dir=out_resolved,
            train_root=Path(train_root),
            params=cut_params,
            frames_to_cut=frames_to_cut,
            resume=resume,
            overwrite=overwrite,
        )
        results.append(res)
        status = "skipped" if res.get("skipped") else f"ok cam={res['camera_mode']} cp={res['cleanplate_used']}"
        print(f"[cut {idx}/{len(selected)}] {row['triplet_id']} ({row['Series_Group_ID']}): {status}", flush=True)
    return results


# ----------------------------------------------------------------------------- subcommand 2: prepass

def _prepass_complete(out_dir: Path, row: Dict[str, str]) -> bool:
    tid, cid, anime = row["triplet_id"], row["clip_id"], row["Series_Group_ID"]
    meta_p = prepass_meta_path(out_dir, anime, cid, tid)
    if not meta_p.is_file():
        return False
    if not all(prepass_alpha_path(out_dir, anime, cid, tid, fk).is_file() for fk in FRAME_KEYS):
        return False
    try:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if meta.get("camera_mode") == "static" and meta.get("has_cleanplate", True):
        if not prepass_cleanplate_path(out_dir, anime, cid, tid).is_file():
            return False
    return True


def prepass_triplet(
    row: Dict[str, str],
    frames_1080: Sequence[np.ndarray],
    clip_spec: Dict[str, Any],
    segmenter: Any,
    out_dir: Path,
    train_root: Path,
    alpha_cache: Optional[Dict[int, np.ndarray]] = None,
    device: str = "auto",
    overwrite: bool = False,
    skip_initial_cut: bool = False,
    static_shift_thresh: float = DEFAULT_STATIC_SHIFT_THRESH,
    min_noncut_frames: int = DEFAULT_MIN_NONCUT_FRAMES,
    max_plate_frames: int = DEFAULT_MAX_PLATE_FRAMES,
) -> Dict[str, Any]:
    """Jalankan prepass ISNet-1080p + deteksi kamera + clean-plate kondisional untuk 1 triplet."""
    tid = row["triplet_id"]
    cid = row["clip_id"]
    anime = row["Series_Group_ID"]
    idx_a, idx_b, idx_c = int(row["idx_A"]), int(row["idx_B"]), int(row["idx_C"])
    x0, y0 = int(row["x0"]), int(row["y0"])
    crop_size = int(row.get("crop_size") or CROP_SIZE)

    meta_p = prepass_meta_path(out_dir, anime, cid, tid)
    if not overwrite and meta_p.exists():
        raise FileExistsError(f"Output prepass sudah ada untuk {tid}: {meta_p}. Gunakan --overwrite atau --resume.")

    if max(idx_a, idx_b, idx_c) >= len(frames_1080):
        raise IndexError(f"Indeks frame ({idx_a},{idx_b},{idx_c}) di luar panjang klip {cid} ({len(frames_1080)})")

    cache = alpha_cache if alpha_cache is not None else {}

    def _predict_1080(fi: int) -> np.ndarray:
        if fi not in cache:
            cache[fi] = np.clip(np.asarray(segmenter.predict_alpha(frames_1080[fi]), dtype=np.float32), 0.0, 1.0)
        return cache[fi]

    # 1. Muat crop .webp asli & bandingkan terhadap decode 1080p
    idx_map = {"A": idx_a, "B": idx_b, "C": idx_c}
    per_frame_diff: Dict[str, float] = {}
    prepass_alpha_paths: Dict[str, str] = {}
    for fk in FRAME_KEYS:
        fi = idx_map[fk]
        webp_p = _safe_rel_path(train_root, row[f"rel_{fk}"])
        if not webp_p.is_file():
            raise FileNotFoundError(f"Crop .webp asli tidak ditemukan: {webp_p}")
        rgb_webp = np.array(Image.open(webp_p).convert("RGB"), dtype=np.uint8)
        decoded_crop = frames_1080[fi][y0 : y0 + crop_size, x0 : x0 + crop_size]
        if rgb_webp.shape != decoded_crop.shape:
            raise ValueError(f"Dimensi crop berbeda untuk {tid}_{fk}: {rgb_webp.shape} vs {decoded_crop.shape}")
        per_frame_diff[fk] = float(np.abs(decoded_crop.astype(np.int16) - rgb_webp.astype(np.int16)).max())

        a_full = _predict_1080(fi)
        a_crop = a_full[y0 : y0 + crop_size, x0 : x0 + crop_size]
        a_u8 = np.round(a_crop * 255.0).clip(0, 255).astype(np.uint8)
        dst_a = prepass_alpha_path(out_dir, anime, cid, tid, fk)
        _atomic_save_png(dst_a, Image.fromarray(a_u8, mode="L"))
        prepass_alpha_paths[f"isnet1080_alpha_{fk}"] = str(dst_a)

    crop_rgb_max_diff = max(per_frame_diff.values())
    crop_rgb_mismatch = bool(crop_rgb_max_diff > 0.0)
    if crop_rgb_mismatch:
        print(
            f"[WARNING] {tid}: crop_rgb_max_diff={crop_rgb_max_diff:.1f} > 0 — "
            "menonaktifkan clean-plate untuk mencegah ketidakcocokan decode vs .webp.",
            flush=True,
        )

    # 2. Deteksi gerak kamera & clean-plate kondisional pada frame non-target (|idx - idx_B| >= 6) + cek lokal A-B-C
    plate_indices = select_non_target_plate_indices(
        frames_1080,
        idx_a=idx_a,
        idx_b=idx_b,
        idx_c=idx_c,
        min_dist=DEFAULT_NON_TARGET_MIN_DIST,
        max_frames=max_plate_frames,
    )
    a_full_b = _predict_1080(idx_b)
    shifts: List[float] = []
    if plate_indices:
        # Ukur pergeseran kamera pada hingga 8 frame representatif yang tersebar di shot
        probe_step = max(1, len(plate_indices) // 8)
        for fi in plate_indices[::probe_step][:8]:
            shifts.append(estimate_camera_shift_px(frames_1080[idx_b], a_full_b, frames_1080[fi], (x0, y0), crop_size))
    median_distant = float(np.median(shifts)) if shifts else float("inf")
    shift_ba = estimate_camera_shift_px(frames_1080[idx_b], a_full_b, frames_1080[idx_a], (x0, y0), crop_size)
    shift_bc = estimate_camera_shift_px(frames_1080[idx_b], a_full_b, frames_1080[idx_c], (x0, y0), crop_size)
    cam_shift_abc_px = float(max(shift_ba, shift_bc))
    cam_shift_px = float(max(median_distant, cam_shift_abc_px))

    is_static = (len(plate_indices) >= min_noncut_frames) and (cam_shift_px <= static_shift_thresh)
    camera_mode = "static" if is_static else "moving"

    cp_path = prepass_cleanplate_path(out_dir, anime, cid, tid)
    cp_mask_path = prepass_cleanplate_mask_path(out_dir, anime, cid, tid)
    cleanplate_coverage = 0.0
    has_cleanplate = False

    if is_static and not crop_rgb_mismatch:
        crops_rgb = [frames_1080[fi][y0 : y0 + crop_size, x0 : x0 + crop_size] for fi in plate_indices]
        crops_alpha = [_predict_1080(fi)[y0 : y0 + crop_size, x0 : x0 + crop_size] for fi in plate_indices]
        bg_clean, bg_cnt, bg_mask_u8 = build_temporal_cleanplate(crops_rgb, crops_alpha)
        _atomic_save_png(cp_path, Image.fromarray(bg_clean, mode="RGB"))
        _atomic_save_png(cp_mask_path, Image.fromarray(bg_mask_u8, mode="L"))
        cleanplate_coverage = round(float((bg_cnt >= 2).mean()), 6)
        has_cleanplate = True
    else:
        # Hapus sisa clean-plate lama jika --overwrite mengubah status klip dari static -> moving atau crop_rgb_mismatch
        if overwrite:
            for stale in (cp_path, cp_mask_path):
                if stale.is_file():
                    stale.unlink()

    meta = {
        "triplet_id": tid,
        "clip_id": cid,
        "Series_Group_ID": anime,
        "agent": row.get("agent", ""),
        "batch": row.get("batch", ""),
        "motion_stratum": row.get("motion_stratum", ""),
        "core_flow_p50_mean": float(row["core_flow_p50_mean"]) if row.get("core_flow_p50_mean") else None,
        "idx_A": idx_a,
        "idx_B": idx_b,
        "idx_C": idx_c,
        "x0": x0,
        "y0": y0,
        "crop_size": crop_size,
        "rel_A": row["rel_A"],
        "rel_B": row["rel_B"],
        "rel_C": row["rel_C"],
        "clip_path": clip_spec.get("abs_path", ""),
        "color_range": clip_spec.get("color_range", "tv"),
        "num_clip_frames": len(frames_1080),
        "crop_rgb_max_diff": crop_rgb_max_diff,
        "crop_rgb_mismatch": crop_rgb_mismatch,
        "crop_rgb_max_diff_A": per_frame_diff["A"],
        "crop_rgb_max_diff_B": per_frame_diff["B"],
        "crop_rgb_max_diff_C": per_frame_diff["C"],
        "camera_mode": camera_mode,
        "cam_shift_px": None if not np.isfinite(cam_shift_px) else round(cam_shift_px, 4),
        "cam_shift_distant_px": None if not np.isfinite(median_distant) else round(median_distant, 4),
        "cam_shift_abc_px": None if not np.isfinite(cam_shift_abc_px) else round(cam_shift_abc_px, 4),
        "cam_shift_ba_px": None if not np.isfinite(shift_ba) else round(shift_ba, 4),
        "cam_shift_bc_px": None if not np.isfinite(shift_bc) else round(shift_bc, 4),
        "non_cut_frames_used": len(plate_indices),
        "plate_frame_indices": plate_indices,
        "cleanplate_coverage": cleanplate_coverage,
        "has_cleanplate": has_cleanplate,
        "prepass_paths": {
            **prepass_alpha_paths,
            "cleanplate": str(cp_path) if has_cleanplate else None,
            "cleanplate_mask": str(cp_mask_path) if has_cleanplate else None,
        },
        "device": device,
        "timestamp_utc": _utc_now_iso(),
    }
    _atomic_write_text(meta_p, json.dumps(meta, indent=2, ensure_ascii=False) + "\n")

    if not skip_initial_cut:
        cut_triplet(
            row=row,
            out_dir=out_dir,
            train_root=train_root,
            params=CutParams(),
            frames_to_cut=FRAME_KEYS,
            resume=False,
            overwrite=True if overwrite else False,
        )

    return meta


def run_prepass(
    out_dir: Path = DEFAULT_OUT_DIR,
    manifest_path: Optional[Path] = None,
    train_manifest_path: Path = DEFAULT_TRAIN_MANIFEST,
    train_root: Path = DEFAULT_TRAIN_ROOT,
    batch: str = "all",
    agent: Optional[str] = None,
    triplet_id: Optional[str] = None,
    device: str = "auto",
    resume: bool = False,
    overwrite: bool = False,
    skip_initial_cut: bool = False,
    seed: int = DEFAULT_SEED,
    segmenter: Any = None,
    video_loader: Optional[Callable[[Dict[str, Any]], Sequence[np.ndarray]]] = None,
    census_map: Optional[Dict[str, Dict[str, str]]] = None,
    root: Path = ROOT,
    clips_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Jalankan subcommand prepass (auto-run select jika manifest belum ada)."""
    if resume and overwrite:
        raise ValueError("Tidak dapat memakai --resume dan --overwrite bersamaan.")
    out_resolved = validate_out_dir(out_dir, root=root)
    m_path = Path(manifest_path) if manifest_path is not None else (out_resolved / PILOT_MANIFEST_NAME)

    if not m_path.is_file():
        print(f"Manifest {m_path} belum ada — menjalankan select otomatis (seed={seed})...", flush=True)
        select_pilot300(
            train_manifest_path=Path(train_manifest_path),
            out_dir=out_resolved,
            seed=seed,
            overwrite=False,
            root=root,
        )

    rows = _filter_manifest_rows(read_csv_rows(m_path), batch=batch, agent=agent, triplet_id=triplet_id)

    # Tentukan apakah masih ada pekerjaan sebelum inisialisasi segmenter GPU
    todo_rows: List[Dict[str, str]] = []
    skipped_results: List[Dict[str, Any]] = []
    for r in rows:
        if resume and _prepass_complete(out_resolved, r):
            if skip_initial_cut:
                skipped_results.append({"triplet_id": r["triplet_id"], "skipped": True})
                continue
            tid, cid, anime = r["triplet_id"], r["clip_id"], r["Series_Group_ID"]
            cut_ready = all(
                rgba_out_path(out_resolved, anime, cid, tid, fk).is_file()
                and alpha_out_path(out_resolved, anime, cid, tid, fk).is_file()
                for fk in FRAME_KEYS
            ) and preview_out_path(out_resolved, anime, tid).is_file() and cutlog_out_path(out_resolved, tid).is_file()
            if cut_ready:
                skipped_results.append({"triplet_id": tid, "skipped": True})
                continue
            # Prepass sudah ada tapi initial cut belum selesai -> jalankan cut saja tanpa decode ulang
            cut_triplet(r, out_resolved, Path(train_root), CutParams(), FRAME_KEYS, resume=True, overwrite=False)
            skipped_results.append({"triplet_id": tid, "skipped": False, "prepass_reused": True})
            continue
        todo_rows.append(r)

    if not todo_rows:
        print(f"Semua {len(rows)} triplet target sudah selesai (resume).", flush=True)
        return skipped_results

    seg = segmenter if segmenter is not None else load_segmenter(device=device, root=root)
    if video_loader is None:
        mod_04g = load_04g_module(root)
        ffmpeg_bin = mod_04g.resolve_ffmpeg()
        video_loader = lambda spec: mod_04g.decode_clip_bt709(spec, ffmpeg=ffmpeg_bin, root=root)

    cmap = census_map if census_map is not None else _load_census_map(Path(root) / "09_FIGURES" / "eda_v2_calib" / "corpus_color_hdr_census.csv")

    # Kelompokkan per clip_id agar 1 klip MP4 cukup di-decode sekali
    by_clip: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    clip_order: List[str] = []
    for r in todo_rows:
        cid = r["clip_id"]
        if cid not in by_clip:
            clip_order.append(cid)
        by_clip[cid].append(r)

    results: List[Dict[str, Any]] = list(skipped_results)
    done_cnt = 0
    total_todo = len(todo_rows)

    for cid in clip_order:
        clip_rows = by_clip[cid]
        anime = clip_rows[0]["Series_Group_ID"]
        clip_spec = resolve_clip_spec(cid, anime, census_map=cmap, root=root, clips_dir=clips_dir)
        frames_1080 = video_loader(clip_spec)
        alpha_cache: Dict[int, np.ndarray] = {}
        try:
            for row in clip_rows:
                done_cnt += 1
                meta = prepass_triplet(
                    row=row,
                    frames_1080=frames_1080,
                    clip_spec=clip_spec,
                    segmenter=seg,
                    out_dir=out_resolved,
                    train_root=Path(train_root),
                    alpha_cache=alpha_cache,
                    device=device,
                    overwrite=overwrite,
                    skip_initial_cut=skip_initial_cut,
                )
                results.append(meta)
                print(
                    f"[prepass {done_cnt}/{total_todo}] {row['triplet_id']} ({anime}): "
                    f"cam={meta['camera_mode']} shift={meta['cam_shift_px']}px "
                    f"plate_cov={meta['cleanplate_coverage']*100:.1f}% rgb_diff={meta['crop_rgb_max_diff']:.1f}",
                    flush=True,
                )
        finally:
            alpha_cache.clear()
            del frames_1080

    return results


# ----------------------------------------------------------------------------- CLI

def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in ("1", "true", "yes", "y", "on"):
        return True
    if s in ("0", "false", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Nilai boolean tidak valid: {value!r}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Seleksi pilot300, pre-pass GPU ISNet-1080p, dan pemotongan BG presisi CPU (resep CLIP_5303)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. select
    p_sel = sub.add_parser("select", help="Susun pilot300_manifest.csv (calib10 + pilot290) & pilot300_backups.csv.")
    p_sel.add_argument("--train-manifest", type=Path, default=DEFAULT_TRAIN_MANIFEST)
    p_sel.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p_sel.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_sel.add_argument("--overwrite", action="store_true")

    # 2. prepass
    p_pre = sub.add_parser("prepass", help="Jalankan 1x ISNet-1080p GPU + deteksi kamera + clean-plate kondisional.")
    p_pre.add_argument("--manifest", type=Path, default=None)
    p_pre.add_argument("--train-manifest", type=Path, default=DEFAULT_TRAIN_MANIFEST)
    p_pre.add_argument("--train-root", type=Path, default=DEFAULT_TRAIN_ROOT)
    p_pre.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p_pre.add_argument("--batch", choices=BATCHES, default="all")
    p_pre.add_argument("--agent", type=str, default=None)
    p_pre.add_argument("--triplet-id", type=str, default=None)
    p_pre.add_argument("--device", choices=DEVICES, default="auto")
    p_pre.add_argument("--resume", action="store_true")
    p_pre.add_argument("--overwrite", action="store_true")
    p_pre.add_argument("--skip-initial-cut", action="store_true")
    p_pre.add_argument("--seed", type=int, default=DEFAULT_SEED)

    # 3. cut (100% CPU)
    p_cut = sub.add_parser("cut", help="Potong & poles BG per-triplet 100%% CPU (resep standar CLIP_5303).")
    p_cut.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p_cut.add_argument("--manifest", type=Path, default=None)
    p_cut.add_argument("--train-root", type=Path, default=DEFAULT_TRAIN_ROOT)
    p_cut.add_argument("--batch", choices=BATCHES, default="all")
    p_cut.add_argument("--agent", type=str, default=None)
    p_cut.add_argument("--triplet-id", type=str, default=None)
    p_cut.add_argument("--frames", type=str, default=None, help="Subset frame (A,B,C; default A,B,C; wajib eksplisit bila memakai --poly-add/--poly-del).")
    p_cut.add_argument("--resume", action="store_true")
    p_cut.add_argument("--overwrite", action="store_true")

    p_cut.add_argument("--fg-thresh", type=float, default=DEFAULT_FG_THRESH)
    p_cut.add_argument("--bg-thresh", type=float, default=DEFAULT_BG_THRESH)
    p_cut.add_argument("--plate-diff-thresh", type=float, default=DEFAULT_PLATE_DIFF_THRESH)
    p_cut.add_argument("--grabcut-iters", type=int, default=DEFAULT_GRABCUT_ITERS)
    p_cut.add_argument("--disable-cleanplate", action="store_true")
    p_cut.add_argument("--shadow-guard", nargs="?", const=True, default=DEFAULT_SHADOW_GUARD, type=_parse_bool)
    p_cut.add_argument("--no-shadow-guard", dest="shadow_guard", action="store_false")
    p_cut.add_argument("--bloom-guard", nargs="?", const=True, default=DEFAULT_BLOOM_GUARD, type=_parse_bool)
    p_cut.add_argument("--no-bloom-guard", dest="bloom_guard", action="store_false")
    p_cut.add_argument("--dilate-px", type=int, default=DEFAULT_DILATE_PX)
    p_cut.add_argument("--erode-px", type=int, default=DEFAULT_ERODE_PX)
    p_cut.add_argument("--feather-px", type=int, default=DEFAULT_FEATHER_PX)
    p_cut.add_argument("--keep-top-components", type=int, default=DEFAULT_KEEP_TOP_COMPONENTS)
    p_cut.add_argument("--min-component-area", type=int, default=DEFAULT_MIN_COMPONENT_AREA)
    p_cut.add_argument("--poly-add", action="append", default=None)
    p_cut.add_argument("--poly-del", action="append", default=None)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "select":
        selected, backups = select_pilot300(
            train_manifest_path=args.train_manifest,
            out_dir=args.out_dir,
            seed=args.seed,
            overwrite=args.overwrite,
        )
        out_res = validate_out_dir(args.out_dir)
        print(
            f"Selesai select: {len(selected)} triplet (calib10=10, pilot290=290) -> {out_res / PILOT_MANIFEST_NAME}; "
            f"{len(backups)} cadangan -> {out_res / PILOT_BACKUPS_NAME}",
            flush=True,
        )
        return 0

    if args.command == "prepass":
        results = run_prepass(
            out_dir=args.out_dir,
            manifest_path=args.manifest,
            train_manifest_path=args.train_manifest,
            train_root=args.train_root,
            batch=args.batch,
            agent=args.agent,
            triplet_id=args.triplet_id,
            device=args.device,
            resume=args.resume,
            overwrite=args.overwrite,
            skip_initial_cut=args.skip_initial_cut,
            seed=args.seed,
        )
        print(f"Selesai prepass: {len(results)} triplet diproses/diperiksa.", flush=True)
        return 0

    if args.command == "cut":
        if args.overwrite and not (args.agent or args.triplet_id):
            parser.error("--overwrite pada subcommand cut wajib disertai --agent atau --triplet-id agar tidak menimpa shard agen lain.")
        if (args.poly_add or args.poly_del) and args.frames is None:
            parser.error("--poly-add/--poly-del wajib disertai --frames secara eksplisit (mis. --frames A) agar poligon tidak diterapkan ke frame lain.")
        frames_list = _parse_frames_arg(args.frames if args.frames is not None else "A,B,C")
        params = CutParams(
            fg_thresh=args.fg_thresh,
            bg_thresh=args.bg_thresh,
            plate_diff_thresh=args.plate_diff_thresh,
            grabcut_iters=args.grabcut_iters,
            disable_cleanplate=args.disable_cleanplate,
            shadow_guard=args.shadow_guard,
            bloom_guard=args.bloom_guard,
            dilate_px=args.dilate_px,
            erode_px=args.erode_px,
            feather_px=args.feather_px,
            keep_top_components=args.keep_top_components,
            min_component_area=args.min_component_area,
            poly_add=parse_polygons(args.poly_add),
            poly_del=parse_polygons(args.poly_del),
        )
        results = run_cut(
            out_dir=args.out_dir,
            manifest_path=args.manifest,
            train_root=args.train_root,
            batch=args.batch,
            agent=args.agent,
            triplet_id=args.triplet_id,
            frames_to_cut=frames_list,
            params=params,
            resume=args.resume,
            overwrite=args.overwrite,
        )
        print(f"Selesai cut: {len(results)} triplet diproses/diperiksa.", flush=True)
        return 0

    parser.error(f"Subcommand tidak dikenal: {args.command!r}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
