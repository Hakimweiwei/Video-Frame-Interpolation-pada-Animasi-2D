r"""
Stage 08e — Pilot Eksperimen 3-Arm Fine-Tuning RIFE (No-BG vs Full-BG vs Char-Weighted)
untuk Dosen Pembimbing.

Menguji hipotesis apakah fine-tuning VFI pada frame karakter tanpa latar belakang
(`ft_nobg`, kanvas hitam) meningkatkan interpolasi karakter saat dievaluasi pada anime
1080p full-frame nyata, dibandingkan kontrol `ft_fullbg`, pembobotan loss berbasis alpha
`ft_char_weighted` (`spatial_weight = 1.0 + 2.0 * alpha_B`), dan baseline `pretrained`.

Tahapan (`--stage {prep,train,eval,render,all}`, mendukung `--resume`):
  1. `prep`   : Join `train_v2_r3_crops_manifest.csv` x `train_triplets_v2.csv`, pilih
                600 triplet train terstratifikasi (300 High + 300 Low lintas seluruh
                franchise, <= 5 triplet/klip), decode 1-pass ffmpeg BT.709 per klip,
                segmentasi 1080p per frame unik, kunci crop 576x576 skala 1:1 (tanpa
                resize) pada centroid `(max_alpha > 0.5) & (max_diff > 12)`, dan cache
                RGB + alpha + `char_coverage_frac`. Untuk Val, pilih 240 triplet
                (120 HM + 120 LM) dari `val_manifest_v2.csv` (validasi path leksikal
                yang aman untuk NTFS Junction D: -> E:) dan cache `alpha_B`.
  2. `train`  : Fine-tune 3 arm (`ft_nobg`, `ft_fullbg`, `ft_char_weighted`) memakai
                `RifeRefineO1Wrapper(scale_mode="adaptive", tau_route=130.512,
                joint_fine=True)`, `VFILoss`, `ModelEMA`, AdamW (`lr_flow=3e-5`,
                `lr_head=3e-4`), `batch_size=4`, `epochs=5`, `seed=42`, dengan RNG
                identik per `(epoch, index)` untuk sub-crop 512x512 + flip H/V +
                temporal reversal. VRAM/RAM dibebaskan tuntas antar-arm.
  3. `eval`   : Evaluasi keempat arm (`pretrained`, `ft_nobg`, `ft_fullbg`,
                `ft_char_weighted` EMA) pada input 1080p penuh tanpa masking (240 Val):
                Whole, Char-ROI, BG-ROI (`alpha < 0.1`), Motion-ROI, DISTS (1080p FP32),
                LPIPS_720p (`to720_aa` VGG FP32), serta paired bootstrap 95% CI
                (`bootstrap_ci_mean`).
  4. `render` : Render video 48 fps pada 3 `DEMO_CLIPS` dari `08d` untuk 4 arm + grid
                2x2 berlabel 1920x1080 (`default_encode_mp4` streaming + `concat_mp4_files`
                `-c copy`), panel bukti PNG frame genap, dan `LAPORAN_PILOT_UNTUK_DOSEN.md`.

Catatan:
  * Import modul ini TIDAK mengunduh bobot ONNX/DISTS/LPIPS dan TIDAK menulis file apa pun.
  * Eksekusi GPU nyata dijalankan langsung oleh pemilik proyek.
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
import random
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.vfi_v2.blind_ab_packager import _probe_frame_count
from scripts.vfi_v2.character_bg_roi import (
    AnimeCharacterSegmenter,
    ROI_ALPHA_THRESH,
    compute_whole_and_roi_metrics,
)

# Impor helper ringan dari 08d secara read-only (08d bebas side-effect saat import).
_M08D = importlib.import_module("scripts.08d_build_dospem_bg_vs_full_demo")

DEMO_CLIPS: List[Dict[str, Any]] = list(_M08D.DEMO_CLIPS)
DEFAULT_OUT_DIR = ROOT / "08_VISUAL_COMPARISON" / "DOSPEM_PILOT_NOBG_FT"
DEFAULT_TAU_ROUTE = 130.512
DEFAULT_FPS = 48
DEFAULT_MAX_FRAMES = 48
DEFAULT_CRF = 10
DEFAULT_SEED = 42
DEFAULT_TRAIN_N = 600
DEFAULT_VAL_N = 240
DEFAULT_MAX_PER_CLIP = 5
DEFAULT_EPOCHS = 5
DEFAULT_BATCH_SIZE = 4
DEFAULT_LR_FLOW = 3e-5
DEFAULT_LR_HEAD = 3e-4
DEFAULT_BOOTSTRAP_B = 2000

CROP_SIZE_PREP = 576
SUBCROP_SIZE_TRAIN = 512
MOTION_DIFF_THRESH_PREP = 12
BG_ALPHA_THRESH = 0.1

TRAIN_CROPS_MANIFEST_REL = "06_CHECKPOINTS/colab_v2_r3/train_v2_r3_crops_manifest.csv"
TRAIN_TRIPLETS_V2_REL = "04_TRIPLETS/v2/train_triplets_v2.csv"
VAL_MANIFEST_V2_REL = "05_PATCHES_576_V2/val_1080p/val_manifest_v2.csv"
CENSUS_CSV_REL = "09_FIGURES/eda_v2_calib/corpus_color_hdr_census.csv"
DEFAULT_PRETRAINED_REL = "06_CHECKPOINTS/pretrained/flownet.pkl"

TRAIN_ARMS: Tuple[str, ...] = ("ft_nobg", "ft_fullbg", "ft_char_weighted")
EVAL_ARMS: Tuple[str, ...] = ("pretrained", "ft_nobg", "ft_fullbg", "ft_char_weighted")

ARM_DISPLAY_LABELS: Dict[str, str] = {
    "pretrained": "A. Pretrained RIFE v4.26",
    "ft_nobg": "B. FT No-BG (Kanvas Hitam)",
    "ft_fullbg": "C. FT Full-BG (Kontrol)",
    "ft_char_weighted": "D. FT Char-Weighted (1+2a)",
}

PAIRED_COMPARISONS: Tuple[Tuple[str, str], ...] = (
    ("ft_nobg", "pretrained"),
    ("ft_fullbg", "pretrained"),
    ("ft_char_weighted", "pretrained"),
    ("ft_nobg", "ft_fullbg"),
    ("ft_char_weighted", "ft_fullbg"),
    ("ft_char_weighted", "ft_nobg"),
)

EVAL_METRICS: Tuple[str, ...] = (
    "whole_psnr",
    "whole_mae",
    "char_roi_psnr",
    "char_roi_mae",
    "bg_roi_psnr",
    "bg_roi_mae",
    "motion_roi_psnr",
    "motion_roi_mae",
    "dists",
    "lpips_720p",
)

HIGHER_IS_BETTER = {
    "whole_psnr": True,
    "whole_mae": False,
    "char_roi_psnr": True,
    "char_roi_mae": False,
    "bg_roi_psnr": True,
    "bg_roi_mae": False,
    "motion_roi_psnr": True,
    "motion_roi_mae": False,
    "dists": False,
    "lpips_720p": False,
}

TRAIN_PILOT_COLUMNS = [
    "triplet_id",
    "clip_id",
    "Series_Group_ID",
    "motion_category",
    "stratum_v2",
    "idx_A",
    "idx_B",
    "idx_C",
    "t_pts",
    "x0",
    "y0",
    "crop_size",
    "crop_source",
    "char_coverage_frac",
    "char_union_coverage_frac",
    "rel_A",
    "rel_B",
    "rel_C",
    "alpha_A_rel",
    "alpha_B_rel",
    "alpha_C_rel",
]

VAL_PILOT_COLUMNS = [
    "triplet_id",
    "clip_id",
    "Series_Group_ID",
    "idx_A",
    "idx_B",
    "idx_C",
    "t_pts",
    "motion_category",
    "is_high_motion",
    "char_coverage_frac",
    "bg_coverage_frac",
    "frame_A_rel",
    "frame_B_rel",
    "frame_C_rel",
    "alpha_B_rel",
]

EVAL_TRIPLET_COLUMNS = [
    "arm",
    "triplet_id",
    "clip_id",
    "Series_Group_ID",
    "motion_category",
    "is_high_motion",
    "t_pts",
    "whole_psnr",
    "whole_mae",
    "char_roi_psnr",
    "char_roi_mae",
    "char_roi_frac",
    "bg_roi_psnr",
    "bg_roi_mae",
    "bg_roi_frac",
    "motion_roi_psnr",
    "motion_roi_mae",
    "motion_roi_frac",
    "dists",
    "lpips_720p",
]

EVAL_SUMMARY_COLUMNS = [
    "arm",
    "split",
    "n_triplets",
    "whole_psnr_mean",
    "whole_mae_mean",
    "char_roi_psnr_mean",
    "char_roi_mae_mean",
    "char_roi_frac_mean",
    "bg_roi_psnr_mean",
    "bg_roi_mae_mean",
    "bg_roi_frac_mean",
    "motion_roi_psnr_mean",
    "motion_roi_mae_mean",
    "motion_roi_frac_mean",
    "dists_mean",
    "lpips_720p_mean",
]

PAIRED_CI_COLUMNS = [
    "arm_a",
    "arm_b",
    "comparison",
    "split",
    "metric",
    "unit",
    "n_pairs",
    "n_triplets",
    "B",
    "mean_diff",
    "ci_lo",
    "ci_hi",
    "significant_95",
]


# ----------------------------------------------------------------------------- utilitas umum & path aman


def resolve_safe_relpath(data_root: Path, rel_path: str) -> Path:
    """
    Validasi path relatif secara leksikal saja: tolak path absolut, drive letter,
    dan komponen '..' (path traversal), NAMUN TIDAK menolak symlink atau NTFS
    Junction (mis. `D:\\...\\05_PATCHES_576_V2\\val_1080p` -> `E:\\...`).
    """
    raw = str(rel_path or "").strip()
    if not raw:
        raise ValueError("Relative path tidak boleh kosong")
    norm = raw.replace("\\", "/")
    if norm.startswith("/") or norm.startswith("~") or (len(norm) >= 2 and norm[1] == ":"):
        raise ValueError(f"Path absolut/drive ditolak: {rel_path!r}")
    p = Path(norm)
    if p.is_absolute():
        raise ValueError(f"Path absolut ditolak: {rel_path!r}")
    if any(part == ".." for part in p.parts):
        raise ValueError(f"Path traversal '..' ditolak: {rel_path!r}")
    return Path(data_root) / p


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


def _save_image_atomic(img_u8: np.ndarray, out_path: Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=out_path.parent, prefix=out_path.stem + ".", suffix=out_path.suffix)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        Image.fromarray(img_u8).save(tmp, format="PNG", compress_level=1)
        os.replace(tmp, out_path)
    finally:
        tmp.unlink(missing_ok=True)
    return out_path


def _save_alpha_atomic(alpha_f32: np.ndarray, out_path: Path) -> Path:
    a_u8 = np.clip(np.rint(np.asarray(alpha_f32, dtype=np.float32) * 255.0), 0, 255).astype(np.uint8)
    return _save_image_atomic(a_u8, out_path)


def _load_rgb_u8(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.array(im.convert("RGB"), dtype=np.uint8, copy=True)


def _load_alpha_f32(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.array(im.convert("L"), dtype=np.float32, copy=True) / 255.0


def _release_memory() -> None:
    _M08D._release_memory()


def _nanmean_finite(vals: Sequence[float]) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    return float(np.mean(fin)) if fin.size > 0 else float("nan")


def _fmt(v: Any, nd: int = 2) -> str:
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return "NaN"
    if not math.isfinite(fv):
        return "NaN"
    return f"{fv:.{nd}f}"


def _fmt_signed(v: Any, nd: int = 3) -> str:
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return "NaN"
    if not math.isfinite(fv):
        return "NaN"
    return f"{fv:+.{nd}f}"


def _is_true_str(v: Any) -> bool:
    return str(v or "").strip().lower() in {"true", "1", "yes", "high"}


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

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device is not None and getattr(device, "type", None) == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------- ffmpeg BT.709 1-pass selected-frame decode


def _probe_video_wh(video_path: Path, ffprobe_exe: str) -> Tuple[int, int]:
    cmd = [
        ffprobe_exe,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height",
        "-of",
        "csv=p=0:s=x",
        str(video_path),
    ]
    res = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, check=False, timeout=30)
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe gagal untuk {video_path}: {res.stderr.decode('utf-8', 'replace').strip()}")
    txt = res.stdout.decode("utf-8", "replace").strip().splitlines()[0].strip()
    w_s, h_s = txt.split("x", 1)
    return int(w_s), int(h_s)


def _decode_selected_frames_bt709(
    video_path: Path,
    frame_indices: Sequence[int],
    color_range_tag: str = "tv",
    ffmpeg_exe: Optional[str] = None,
    ffprobe_exe: Optional[str] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> Dict[int, np.ndarray]:
    """
    Decode himpunan indeks frame unik (0-based) dalam 1-pass `ffmpeg` BT.709 eksplisit
    (selaras `08b`/`08d`), `stdin=subprocess.DEVNULL`. Mengembalikan `{frame_idx: rgb_u8}`.
    """
    sorted_idx = sorted({int(i) for i in frame_indices})
    if not sorted_idx:
        return {}
    if sorted_idx[0] < 0:
        raise ValueError(f"Indeks frame negatif: {sorted_idx[0]}")

    ff = ffmpeg_exe or _M08D._resolve_exe("ffmpeg")
    fp = ffprobe_exe or _M08D._resolve_exe("ffprobe")
    if width is None or height is None:
        w, h = _probe_video_wh(video_path, fp)
    else:
        w, h = int(width), int(height)

    dec_range = "full" if str(color_range_tag).strip().lower() in ("pc", "full", "jpeg") else "limited"
    sel_expr = "+".join(f"eq(n\\,{idx})" for idx in sorted_idx)
    vf = (
        f"select='{sel_expr}',"
        f"zscale=matrix=709:matrixin=709:rangein={dec_range}:range=full:dither=error_diffusion,"
        "format=yuv444p,scale=in_color_matrix=bt709:in_range=full:out_range=full,format=rgb24"
    )
    cmd = [
        ff,
        "-nostdin",
        "-v",
        "error",
        "-threads",
        "2",
        "-filter_threads",
        "2",
        "-i",
        str(video_path),
        "-map",
        "0:v:0",
        "-vf",
        vf,
        "-fps_mode",
        "passthrough",
        "-frames:v",
        str(len(sorted_idx)),
        "-an",
        "-sn",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    res = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, check=False, timeout=180)
    if res.returncode != 0:
        raise RuntimeError(
            f"ffmpeg 1-pass decode gagal (rc={res.returncode}) untuk {video_path}: "
            f"{res.stderr.decode('utf-8', 'replace').strip()}"
        )
    frame_bytes = w * h * 3
    expected_bytes = len(sorted_idx) * frame_bytes
    if len(res.stdout) < expected_bytes:
        got = len(res.stdout) // frame_bytes
        raise RuntimeError(
            f"Short decode untuk {video_path}: expected {len(sorted_idx)} frame ({sorted_idx}), got {got}"
        )
    arr = np.frombuffer(res.stdout[:expected_bytes], dtype=np.uint8).reshape((len(sorted_idx), h, w, 3))
    return {idx: arr[k].copy() for k, idx in enumerate(sorted_idx)}


def _load_census_color_ranges(data_root: Path) -> Dict[str, str]:
    census_path = Path(data_root) / CENSUS_CSV_REL
    if not census_path.is_file():
        return {}
    out: Dict[str, str] = {}
    for r in _read_csv(census_path):
        cid = str(r.get("clip_id") or "").strip()
        if cid:
            out[cid] = str(r.get("color_range") or "tv").strip() or "tv"
    return out


# ----------------------------------------------------------------------------- Stage 1: prep (sampling, crop 1:1, cache)


def join_train_manifests(
    crops_rows: Sequence[Mapping[str, str]],
    triplets_v2_rows: Sequence[Mapping[str, str]],
) -> List[Dict[str, Any]]:
    """Join `train_v2_r3_crops_manifest.csv` x `train_triplets_v2.csv` pada `triplet_id`."""
    v2_by_id = {str(r["triplet_id"]).strip(): r for r in triplets_v2_rows if r.get("triplet_id")}
    joined: List[Dict[str, Any]] = []
    seen: set = set()
    for cr in crops_rows:
        tid = str(cr.get("triplet_id") or "").strip()
        if not tid or tid in seen or tid not in v2_by_id:
            continue
        vr = v2_by_id[tid]
        mcat = str(vr.get("motion_category") or "").strip()
        if mcat not in ("High", "Low"):
            continue
        try:
            ia, ib, ic = int(vr["idx_A"]), int(vr["idx_B"]), int(vr["idx_C"])
            t_pts = float(cr.get("t_pts") or vr.get("t_pts") or ((ib - ia) / (ic - ia)))
            x0 = int(float(cr["x0"])) if cr.get("x0") not in (None, "") else -1
            y0 = int(float(cr["y0"])) if cr.get("y0") not in (None, "") else -1
        except (KeyError, TypeError, ValueError):
            continue
        if not (0 <= ia < ib < ic and 0.0 < t_pts < 1.0):
            continue
        vpath = str(vr.get("video_path") or "").strip()
        if not vpath:
            continue
        seen.add(tid)
        joined.append(
            {
                "triplet_id": tid,
                "clip_id": str(cr.get("clip_id") or vr.get("clip_id") or "").strip(),
                "Series_Group_ID": str(cr.get("Series_Group_ID") or vr.get("Series_Group_ID") or "").strip(),
                "motion_category": mcat,
                "stratum_v2": str(cr.get("stratum_v2") or vr.get("stratum_v2") or "").strip(),
                "idx_A": ia,
                "idx_B": ib,
                "idx_C": ic,
                "t_pts": t_pts,
                "fallback_x0": x0,
                "fallback_y0": y0,
                "video_path": vpath,
            }
        )
    return joined


def select_stratified_train_triplets(
    joined_rows: Sequence[Mapping[str, Any]],
    n_high: int = 300,
    n_low: int = 300,
    max_per_clip: int = DEFAULT_MAX_PER_CLIP,
    seed: int = DEFAULT_SEED,
) -> List[Dict[str, Any]]:
    """
    Pilih `n_high + n_low` triplet train terstratifikasi lintas semua `Series_Group_ID`
    yang ada, dengan batas `<= max_per_clip` triplet per `clip_id` secara global
    (gabungan High + Low) dan mengelompokkan pemilihan per klip agar decode 1-pass efisien.
    """
    if max_per_clip <= 0:
        raise ValueError("max_per_clip harus >= 1")
    rng = random.Random(int(seed))
    clip_counts: Counter = Counter()
    selected: List[Dict[str, Any]] = []
    franchises_all = sorted({str(r["Series_Group_ID"]) for r in joined_rows})
    if not franchises_all:
        raise ValueError("Tidak ada franchise pada baris train hasil join")

    def _pick_stratum(stratum_label: str, quota: int) -> List[Dict[str, Any]]:
        if quota <= 0:
            return []
        # Kelompokkan kandidat per franchise -> per clip_id (acak deterministik).
        by_fr_clip: Dict[str, Dict[str, List[Dict[str, Any]]]] = {fr: {} for fr in franchises_all}
        for r in joined_rows:
            if str(r["motion_category"]) == stratum_label:
                fr = str(r["Series_Group_ID"])
                cid = str(r["clip_id"])
                by_fr_clip.setdefault(fr, {}).setdefault(cid, []).append(dict(r))

        # Siapkan antrean klip teracak per franchise; di dalam tiap klip triplet diacak,
        # lalu diambil berkelompok hingga `max_per_clip` sebelum pindah klip.
        fr_queues: Dict[str, List[Tuple[str, List[Dict[str, Any]]]]] = {}
        for fr in franchises_all:
            cids = sorted(by_fr_clip.get(fr, {}).keys())
            rng.shuffle(cids)
            q_list: List[Tuple[str, List[Dict[str, Any]]]] = []
            for cid in cids:
                items = list(by_fr_clip[fr][cid])
                rng.shuffle(items)
                q_list.append((cid, items))
            fr_queues[fr] = q_list

        # Alokasi kuota awal seimbang per franchise + remainder teracak deterministik.
        active_frs = [fr for fr in franchises_all if fr_queues[fr]]
        if not active_frs:
            raise ValueError(f"Tidak ada kandidat untuk stratum {stratum_label}")
        base_q = quota // len(active_frs)
        rem_q = quota % len(active_frs)
        rem_order = list(active_frs)
        rng.shuffle(rem_order)
        targets = {fr: base_q + (1 if fr in rem_order[:rem_q] else 0) for fr in active_frs}

        picked: List[Dict[str, Any]] = []

        def _take_from_franchise(fr: str, want: int) -> int:
            taken = 0
            q_list = fr_queues[fr]
            while taken < want and q_list:
                cid, items = q_list[0]
                room = max_per_clip - clip_counts[cid]
                if room <= 0 or not items:
                    q_list.pop(0)
                    continue
                k = min(want - taken, room, len(items))
                for _ in range(k):
                    picked.append(items.pop())
                    clip_counts[cid] += 1
                    taken += 1
                if not items or clip_counts[cid] >= max_per_clip:
                    q_list.pop(0)
            return taken

        # Putaran 1: penuhi kuota seimbang tiap franchise.
        for fr in active_frs:
            _take_from_franchise(fr, targets[fr])

        # Putaran 2 (spillover bila franchise kecil kehabisan): round-robin sisa franchise.
        while len(picked) < quota:
            progressed = False
            for fr in active_frs:
                if len(picked) >= quota:
                    break
                if _take_from_franchise(fr, 1) > 0:
                    progressed = True
            if not progressed:
                break

        if len(picked) < quota:
            raise ValueError(
                f"Kandidat train stratum={stratum_label} tidak mencukupi: "
                f"butuh {quota}, tersedia {len(picked)} dengan max_per_clip={max_per_clip}"
            )
        return picked

    selected.extend(_pick_stratum("High", int(n_high)))
    selected.extend(_pick_stratum("Low", int(n_low)))
    # Urutkan berkelompok menurut (Series_Group_ID, clip_id, idx_A, triplet_id) agar 1-pass decode rapi.
    selected.sort(key=lambda r: (str(r["Series_Group_ID"]), str(r["clip_id"]), int(r["idx_A"]), str(r["triplet_id"])))
    return selected


def select_stratified_val_triplets(
    val_rows: Sequence[Mapping[str, str]],
    n_high: int = 120,
    n_low: int = 120,
    seed: int = DEFAULT_SEED,
) -> List[Dict[str, Any]]:
    """
    Pilih `n_high + n_low` triplet Val terstratifikasi seimbang lintas franchise,
    memprioritaskan `<= 1` triplet global per `clip_id` (lintas High + Low) agar
    unit klip independen; hanya melakukan spillover jika klip unik habis.
    """
    rng = random.Random(int(seed) + 1009)
    normalized: List[Dict[str, Any]] = []
    for r in val_rows:
        mcat = str(r.get("motion_category") or "").strip()
        if mcat not in ("High", "Low"):
            mcat = "High" if _is_true_str(r.get("is_high_motion")) else "Low"
        ia, ib, ic = int(r["idx_A"]), int(r["idx_B"]), int(r["idx_C"])
        t_pts = (ib - ia) / (ic - ia) if ic > ia else float(r.get("t_pts") or 0.5)
        normalized.append(
            {
                "triplet_id": str(r["triplet_id"]).strip(),
                "clip_id": str(r["clip_id"]).strip(),
                "Series_Group_ID": str(r["Series_Group_ID"]).strip(),
                "idx_A": ia,
                "idx_B": ib,
                "idx_C": ic,
                "t_pts": float(t_pts),
                "motion_category": mcat,
                "is_high_motion": mcat == "High",
                "frame_A_rel": str(r["frame_A_rel"]).strip(),
                "frame_B_rel": str(r["frame_B_rel"]).strip(),
                "frame_C_rel": str(r["frame_C_rel"]).strip(),
            }
        )

    franchises = sorted({r["Series_Group_ID"] for r in normalized})
    if not franchises:
        raise ValueError("Val manifest kosong")

    used_clips: set = set()

    def _pick(mcat: str, quota: int) -> List[Dict[str, Any]]:
        if quota <= 0:
            return []
        by_fr_clip: Dict[str, Dict[str, List[Dict[str, Any]]]] = {fr: {} for fr in franchises}
        for r in normalized:
            if r["motion_category"] == mcat:
                by_fr_clip[r["Series_Group_ID"]].setdefault(r["clip_id"], []).append(r)

        fr_unique_queues: Dict[str, List[Tuple[str, List[Dict[str, Any]]]]] = {}
        fr_spill_queues: Dict[str, List[Dict[str, Any]]] = {}
        for fr in franchises:
            cids = sorted(by_fr_clip[fr].keys())
            rng.shuffle(cids)
            uq: List[Tuple[str, List[Dict[str, Any]]]] = []
            sq: List[Dict[str, Any]] = []
            for cid in cids:
                items = list(by_fr_clip[fr][cid])
                rng.shuffle(items)
                if cid not in used_clips:
                    uq.append((cid, items))
                else:
                    sq.extend(items)
            fr_unique_queues[fr] = uq
            fr_spill_queues[fr] = sq

        active = [fr for fr in franchises if fr_unique_queues[fr] or fr_spill_queues[fr]]
        if not active:
            raise ValueError(f"Tidak ada kandidat Val untuk stratum {mcat}")
        base_q = quota // len(active)
        rem_q = quota % len(active)
        rem_order = list(active)
        rng.shuffle(rem_order)
        targets = {fr: base_q + (1 if fr in rem_order[:rem_q] else 0) for fr in active}

        picked: List[Dict[str, Any]] = []
        picked_per_fr: Counter = Counter()

        def _take_one_unique(fr: str) -> bool:
            uq = fr_unique_queues[fr]
            while uq:
                cid, items = uq.pop(0)
                if cid in used_clips:
                    fr_spill_queues[fr].extend(items)
                    continue
                picked.append(items.pop(0))
                used_clips.add(cid)
                picked_per_fr[fr] += 1
                if items:
                    fr_spill_queues[fr].extend(items)
                return True
            return False

        # Fase 1a: penuhi kuota seimbang per franchise memakai hanya klip unik (`<= 1` triplet/klip).
        for fr in active:
            while picked_per_fr[fr] < targets[fr] and _take_one_unique(fr):
                pass

        # Fase 1b: jika ada franchise kehabisan klip unik, spillover dulu ke klip unik franchise lain.
        while len(picked) < quota:
            progressed = False
            for fr in active:
                if len(picked) >= quota:
                    break
                if _take_one_unique(fr):
                    progressed = True
            if not progressed:
                break

        # Fase 2: fallback spillover antar-triplet dalam klip yang sudah terpakai (hanya bila korpus kecil).
        for fr in active:
            rng.shuffle(fr_spill_queues[fr])
        while len(picked) < quota:
            progressed = False
            for fr in active:
                if len(picked) >= quota:
                    break
                if fr_spill_queues[fr]:
                    picked.append(fr_spill_queues[fr].pop(0))
                    picked_per_fr[fr] += 1
                    progressed = True
            if not progressed:
                break

        if len(picked) < quota:
            raise ValueError(f"Kandidat Val stratum={mcat} tidak cukup: butuh {quota}, dapat {len(picked)}")
        return picked

    out = _pick("High", int(n_high)) + _pick("Low", int(n_low))
    out.sort(key=lambda r: (r["Series_Group_ID"], r["clip_id"], r["idx_A"], r["triplet_id"]))
    return out


def compute_char_motion_crop_576(
    frame_a_u8: np.ndarray,
    frame_b_u8: np.ndarray,
    frame_c_u8: np.ndarray,
    alpha_a: np.ndarray,
    alpha_b: np.ndarray,
    alpha_c: np.ndarray,
    fallback_xy: Optional[Tuple[int, int]] = None,
    crop_size: int = CROP_SIZE_PREP,
    alpha_thresh: float = ROI_ALPHA_THRESH,
    motion_diff_thresh: int = MOTION_DIFF_THRESH_PREP,
) -> Tuple[int, int, str]:
    """
    Hitung koordinat `(x0, y0)` untuk crop `crop_size x crop_size` skala 1:1 (tanpa resize):
      1. Prioritas utama: centroid piksel `(max(aA, aB, aC) > 0.5) & (max(|A-B|, |B-C|) > 12)`.
      2. Fallback 1     : centroid piksel `max(aA, aB, aC) > 0.5`.
      3. Fallback 2     : `(x0, y0)` dari `train_v2_r3_crops_manifest.csv` (atau pusat frame).
    Koordinat di-clamp ketat ke `[0, W - crop_size]` x `[0, H - crop_size]`.
    """
    h, w = frame_b_u8.shape[:2]
    cs = int(crop_size)
    if h < cs or w < cs:
        raise ValueError(f"Frame ({h}x{w}) lebih kecil dari crop_size={cs}; resize dilarang")

    alpha_union = np.maximum(np.maximum(alpha_a, alpha_b), alpha_c) > float(alpha_thresh)
    b16 = frame_b_u8.astype(np.int16)
    diff_ab = np.abs(frame_a_u8.astype(np.int16) - b16).max(axis=-1)
    diff_bc = np.abs(b16 - frame_c_u8.astype(np.int16)).max(axis=-1)
    motion_mask = np.maximum(diff_ab, diff_bc) > int(motion_diff_thresh)

    char_motion = alpha_union & motion_mask
    if bool(char_motion.any()):
        ys, xs = np.nonzero(char_motion)
        cx, cy = float(xs.mean()), float(ys.mean())
        x0 = int(round(cx - cs / 2.0))
        y0 = int(round(cy - cs / 2.0))
        source = "char_motion_centroid"
    elif bool(alpha_union.any()):
        ys, xs = np.nonzero(alpha_union)
        cx, cy = float(xs.mean()), float(ys.mean())
        x0 = int(round(cx - cs / 2.0))
        y0 = int(round(cy - cs / 2.0))
        source = "char_mask_centroid"
    elif fallback_xy is not None and fallback_xy[0] >= 0 and fallback_xy[1] >= 0:
        x0, y0 = int(fallback_xy[0]), int(fallback_xy[1])
        source = "manifest_fallback"
    else:
        x0, y0 = (w - cs) // 2, (h - cs) // 2
        source = "center_fallback"

    x0 = max(0, min(w - cs, x0))
    y0 = max(0, min(h - cs, y0))
    return x0, y0, source


def run_prep(
    data_root: Path,
    out_dir: Path,
    train_n: int = DEFAULT_TRAIN_N,
    val_n: int = DEFAULT_VAL_N,
    max_per_clip: int = DEFAULT_MAX_PER_CLIP,
    seed: int = DEFAULT_SEED,
    crop_size: int = CROP_SIZE_PREP,
    resume: bool = False,
    onnx_path: Optional[str] = None,
    prefer_cuda_seg: bool = True,
    segmenter: Optional[AnimeCharacterSegmenter] = None,
    decode_clip_frames_fn: Optional[Callable[[Path, Sequence[int], str], Dict[int, np.ndarray]]] = None,
    train_crops_manifest: Optional[Path] = None,
    train_triplets_v2: Optional[Path] = None,
    val_manifest_v2: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Stage `prep`:
      - Bangun cache 600 triplet train 576x576 skala 1:1 (RGB + alpha + metadata).
      - Bangun cache alpha_B 1080p untuk 240 triplet Val (NTFS Junction-safe).
      - Bebaskan segmenter sebelum kembali.
    """
    t0 = time.perf_counter()
    data_root = Path(data_root)
    out_dir = Path(out_dir)
    prep_dir = out_dir / "prep"
    train_cache_dir = prep_dir / "train_crops"
    val_alpha_dir = prep_dir / "val_alphas"
    train_manifest_out = prep_dir / "train_pilot_manifest.csv"
    val_manifest_out = prep_dir / "val_pilot_manifest.csv"
    summary_out = prep_dir / "prep_summary.json"

    train_cache_dir.mkdir(parents=True, exist_ok=True)
    val_alpha_dir.mkdir(parents=True, exist_ok=True)

    crops_path = Path(train_crops_manifest) if train_crops_manifest else (data_root / TRAIN_CROPS_MANIFEST_REL)
    tr_v2_path = Path(train_triplets_v2) if train_triplets_v2 else (data_root / TRAIN_TRIPLETS_V2_REL)
    val_path = Path(val_manifest_v2) if val_manifest_v2 else (data_root / VAL_MANIFEST_V2_REL)

    joined = join_train_manifests(_read_csv(crops_path), _read_csv(tr_v2_path))
    n_tr_high = int(train_n) // 2
    n_tr_low = int(train_n) - n_tr_high
    selected_train = select_stratified_train_triplets(
        joined, n_high=n_tr_high, n_low=n_tr_low, max_per_clip=max_per_clip, seed=seed
    )

    n_val_high = int(val_n) // 2
    n_val_low = int(val_n) - n_val_high
    selected_val = select_stratified_val_triplets(
        _read_csv(val_path), n_high=n_val_high, n_low=n_val_low, seed=seed
    )

    # Cek anti-leakage clip overlap antara Train & Val.
    overlap_clips = {r["clip_id"] for r in selected_train} & {r["clip_id"] for r in selected_val}
    if overlap_clips:
        raise ValueError(f"Kebocoran klip Train/Val terdeteksi: {sorted(overlap_clips)[:5]}")

    existing_train_rows: Dict[str, Dict[str, str]] = {}
    if resume and train_manifest_out.is_file():
        for r in _read_csv(train_manifest_out):
            existing_train_rows[str(r["triplet_id"])] = r

    existing_val_rows: Dict[str, Dict[str, str]] = {}
    if resume and val_manifest_out.is_file():
        for r in _read_csv(val_manifest_out):
            existing_val_rows[str(r["triplet_id"])] = r

    census_ranges = _load_census_color_ranges(data_root)
    owns_segmenter = segmenter is None
    seg = segmenter

    def _get_seg() -> AnimeCharacterSegmenter:
        nonlocal seg
        if seg is None:
            seg = AnimeCharacterSegmenter(onnx_path=onnx_path, prefer_cuda=prefer_cuda_seg)
        return seg

    decoder = decode_clip_frames_fn
    if decoder is None:
        ff_exe = _M08D._resolve_exe("ffmpeg")
        fp_exe = _M08D._resolve_exe("ffprobe")

        def _default_decoder(vp: Path, idxs: Sequence[int], crange: str) -> Dict[int, np.ndarray]:
            return _decode_selected_frames_bt709(vp, idxs, color_range_tag=crange, ffmpeg_exe=ff_exe, ffprobe_exe=fp_exe)

        decoder = _default_decoder

    # ---- 1. Prep Train 576x576 skala 1:1 (dikelompokkan per clip_id) ----
    by_clip: Dict[str, List[Dict[str, Any]]] = {}
    for row in selected_train:
        by_clip.setdefault(str(row["clip_id"]), []).append(row)

    train_out_rows: List[Dict[str, Any]] = []
    train_skipped = 0
    unique_frames_segmented = 0
    total_train_clips = len(by_clip)

    try:
        for clip_idx, (cid, clip_rows) in enumerate(by_clip.items(), start=1):
            uncached: List[Dict[str, Any]] = []
            for row in clip_rows:
                tid = row["triplet_id"]
                rel_files = (
                    f"train_crops/{tid}_A.png",
                    f"train_crops/{tid}_B.png",
                    f"train_crops/{tid}_C.png",
                    f"train_crops/{tid}_alpha_A.png",
                    f"train_crops/{tid}_alpha_B.png",
                    f"train_crops/{tid}_alpha_C.png",
                )
                if (
                    resume
                    and tid in existing_train_rows
                    and int(existing_train_rows[tid].get("crop_size", -1)) == int(crop_size)
                    and all((prep_dir / rf).is_file() for rf in rel_files)
                ):
                    train_out_rows.append(dict(existing_train_rows[tid]))
                    train_skipped += 1
                else:
                    uncached.append(row)

            if uncached:
                vpath = resolve_safe_relpath(data_root, uncached[0]["video_path"])
                if not vpath.is_file():
                    raise FileNotFoundError(f"Video sumber klip {cid} tidak ditemukan: {vpath}")
                crange = census_ranges.get(cid, "tv")

                needed_indices = sorted({int(r[k]) for r in uncached for k in ("idx_A", "idx_B", "idx_C")})
                frames_by_idx = decoder(vpath, needed_indices, crange)

                # Segmentasi 1080p hanya sekali per frame unik pada klip ini.
                seg_inst = _get_seg()
                alphas_by_idx: Dict[int, np.ndarray] = {}
                for fidx in needed_indices:
                    alphas_by_idx[fidx] = seg_inst.predict_alpha(frames_by_idx[fidx])
                    unique_frames_segmented += 1

                for row in uncached:
                    tid = row["triplet_id"]
                    ia, ib, ic = int(row["idx_A"]), int(row["idx_B"]), int(row["idx_C"])
                    fa, fb, fc = frames_by_idx[ia], frames_by_idx[ib], frames_by_idx[ic]
                    aa, ab, ac = alphas_by_idx[ia], alphas_by_idx[ib], alphas_by_idx[ic]

                    x0, y0, crop_src = compute_char_motion_crop_576(
                        fa,
                        fb,
                        fc,
                        aa,
                        ab,
                        ac,
                        fallback_xy=(int(row["fallback_x0"]), int(row["fallback_y0"])),
                        crop_size=int(crop_size),
                    )
                    cs = int(crop_size)
                    ca = fa[y0 : y0 + cs, x0 : x0 + cs]
                    cb = fb[y0 : y0 + cs, x0 : x0 + cs]
                    cc = fc[y0 : y0 + cs, x0 : x0 + cs]
                    caa = aa[y0 : y0 + cs, x0 : x0 + cs]
                    cab = ab[y0 : y0 + cs, x0 : x0 + cs]
                    cac = ac[y0 : y0 + cs, x0 : x0 + cs]

                    rel_a = f"train_crops/{tid}_A.png"
                    rel_b = f"train_crops/{tid}_B.png"
                    rel_c = f"train_crops/{tid}_C.png"
                    rel_aa = f"train_crops/{tid}_alpha_A.png"
                    rel_ab = f"train_crops/{tid}_alpha_B.png"
                    rel_ac = f"train_crops/{tid}_alpha_C.png"

                    _save_image_atomic(ca, prep_dir / rel_a)
                    _save_image_atomic(cb, prep_dir / rel_b)
                    _save_image_atomic(cc, prep_dir / rel_c)
                    _save_alpha_atomic(caa, prep_dir / rel_aa)
                    _save_alpha_atomic(cab, prep_dir / rel_ab)
                    _save_alpha_atomic(cac, prep_dir / rel_ac)

                    # Proporsi siluet karakter frame penuh (1080p) yang tercakup dalam crop 576x576
                    # (pelengkap dari proporsi karakter yang terpotong tepi crop); NaN bila frame tanpa karakter.
                    full_b = int((ab > ROI_ALPHA_THRESH).sum())
                    crop_b = int((cab > ROI_ALPHA_THRESH).sum())
                    char_cov = (float(crop_b) / float(full_b)) if full_b > 0 else float("nan")

                    full_u = int((np.maximum(np.maximum(aa, ab), ac) > ROI_ALPHA_THRESH).sum())
                    crop_u = int((np.maximum(np.maximum(caa, cab), cac) > ROI_ALPHA_THRESH).sum())
                    union_cov = (float(crop_u) / float(full_u)) if full_u > 0 else float("nan")

                    train_out_rows.append(
                        {
                            "triplet_id": tid,
                            "clip_id": cid,
                            "Series_Group_ID": row["Series_Group_ID"],
                            "motion_category": row["motion_category"],
                            "stratum_v2": row["stratum_v2"],
                            "idx_A": ia,
                            "idx_B": ib,
                            "idx_C": ic,
                            "t_pts": f"{float(row['t_pts']):.10f}",
                            "x0": x0,
                            "y0": y0,
                            "crop_size": cs,
                            "crop_source": crop_src,
                            "char_coverage_frac": f"{char_cov:.6f}",
                            "char_union_coverage_frac": f"{union_cov:.6f}",
                            "rel_A": rel_a,
                            "rel_B": rel_b,
                            "rel_C": rel_c,
                            "alpha_A_rel": rel_aa,
                            "alpha_B_rel": rel_ab,
                            "alpha_C_rel": rel_ac,
                        }
                    )

                del frames_by_idx, alphas_by_idx

            if clip_idx % 15 == 0 or clip_idx == total_train_clips:
                print(
                    f"[prep:train] klip {clip_idx}/{total_train_clips} "
                    f"(triplet={len(train_out_rows)}/{len(selected_train)}, "
                    f"seg_uniq={unique_frames_segmented}, skip={train_skipped})",
                    flush=True,
                )

        train_out_rows.sort(key=lambda r: (str(r["Series_Group_ID"]), str(r["clip_id"]), int(r["idx_A"]), str(r["triplet_id"])))
        _write_csv_atomic(train_out_rows, TRAIN_PILOT_COLUMNS, train_manifest_out)

        # ---- 2. Prep Val 240 alpha_B (validasi path leksikal, aman NTFS Junction) ----
        val_out_rows: List[Dict[str, Any]] = []
        val_skipped = 0
        total_val = len(selected_val)
        for val_idx, row in enumerate(selected_val, start=1):
            tid = row["triplet_id"]
            p_a = resolve_safe_relpath(data_root, row["frame_A_rel"])
            p_b = resolve_safe_relpath(data_root, row["frame_B_rel"])
            p_c = resolve_safe_relpath(data_root, row["frame_C_rel"])
            for p_chk in (p_a, p_b, p_c):
                if not p_chk.is_file():
                    raise FileNotFoundError(f"Frame Val tidak ditemukan untuk {tid}: {p_chk}")

            alpha_rel = f"val_alphas/{tid}_alpha_B.png"
            alpha_path = prep_dir / alpha_rel
            if resume and tid in existing_val_rows and alpha_path.is_file():
                val_out_rows.append(dict(existing_val_rows[tid]))
                val_skipped += 1
            else:
                fb_u8 = _load_rgb_u8(p_b)
                ab = _get_seg().predict_alpha(fb_u8)
                _save_alpha_atomic(ab, alpha_path)

                char_cov = float((ab > ROI_ALPHA_THRESH).mean())
                bg_cov = float((ab < BG_ALPHA_THRESH).mean())
                val_out_rows.append(
                    {
                        "triplet_id": tid,
                        "clip_id": row["clip_id"],
                        "Series_Group_ID": row["Series_Group_ID"],
                        "idx_A": row["idx_A"],
                        "idx_B": row["idx_B"],
                        "idx_C": row["idx_C"],
                        "t_pts": f"{float(row['t_pts']):.10f}",
                        "motion_category": row["motion_category"],
                        "is_high_motion": str(bool(row["is_high_motion"])),
                        "char_coverage_frac": f"{char_cov:.6f}",
                        "bg_coverage_frac": f"{bg_cov:.6f}",
                        "frame_A_rel": row["frame_A_rel"],
                        "frame_B_rel": row["frame_B_rel"],
                        "frame_C_rel": row["frame_C_rel"],
                        "alpha_B_rel": alpha_rel,
                    }
                )

            if val_idx % 40 == 0 or val_idx == total_val:
                print(
                    f"[prep:val] triplet {val_idx}/{total_val} (skip={val_skipped})",
                    flush=True,
                )

        val_out_rows.sort(key=lambda r: (str(r["Series_Group_ID"]), str(r["clip_id"]), int(r["idx_A"]), str(r["triplet_id"])))
        _write_csv_atomic(val_out_rows, VAL_PILOT_COLUMNS, val_manifest_out)
    finally:
        if owns_segmenter and seg is not None:
            del seg
            _release_memory()

    summary = {
        "train_n": len(train_out_rows),
        "train_high": sum(1 for r in train_out_rows if r["motion_category"] == "High"),
        "train_low": sum(1 for r in train_out_rows if r["motion_category"] == "Low"),
        "train_franchises": dict(sorted(Counter(r["Series_Group_ID"] for r in train_out_rows).items())),
        "train_unique_clips": len({r["clip_id"] for r in train_out_rows}),
        "train_max_triplets_in_any_clip": max(Counter(r["clip_id"] for r in train_out_rows).values(), default=0),
        "train_crop_sources": dict(sorted(Counter(r["crop_source"] for r in train_out_rows).items())),
        "train_char_coverage_mean": _nanmean_finite([float(r["char_coverage_frac"]) for r in train_out_rows]),
        "train_char_union_coverage_mean": _nanmean_finite([float(r["char_union_coverage_frac"]) for r in train_out_rows]),
        "train_skipped_resume": train_skipped,
        "train_unique_frames_segmented": unique_frames_segmented,
        "val_n": len(val_out_rows),
        "val_high": sum(1 for r in val_out_rows if r["motion_category"] == "High"),
        "val_low": sum(1 for r in val_out_rows if r["motion_category"] == "Low"),
        "val_franchises": dict(sorted(Counter(r["Series_Group_ID"] for r in val_out_rows).items())),
        "val_unique_clips": len({r["clip_id"] for r in val_out_rows}),
        "val_max_triplets_in_any_clip": max(Counter(r["clip_id"] for r in val_out_rows).values(), default=0),
        "val_char_coverage_mean": _nanmean_finite([float(r["char_coverage_frac"]) for r in val_out_rows]),
        "val_bg_coverage_mean": _nanmean_finite([float(r["bg_coverage_frac"]) for r in val_out_rows]),
        "val_skipped_resume": val_skipped,
        "crop_size": int(crop_size),
        "seed": int(seed),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    _write_json_atomic(summary, summary_out)
    print(
        f"[prep] selesai: train={summary['train_n']} (clips={summary['train_unique_clips']}, "
        f"max/clip={summary['train_max_triplets_in_any_clip']}, seg_uniq={unique_frames_segmented}), "
        f"val={summary['val_n']} dalam {summary['elapsed_sec']}s",
        flush=True,
    )
    return summary


# ----------------------------------------------------------------------------- Stage 2: train (3 arms, identical RNG)


def deterministic_sample_aug_params(seed: int, epoch: int, index: int, h: int, w: int, subcrop_size: int) -> Dict[str, int]:
    """Parameter augmentasi deterministik identik lintas ketiga arm untuk pasangan `(epoch, index)`."""
    cs = int(subcrop_size)
    if h < cs or w < cs:
        raise ValueError(f"Crop cache ({h}x{w}) < subcrop_size={cs}")
    rng = random.Random((int(seed) << 40) + (int(epoch) << 24) + int(index))
    return {
        "y": rng.randint(0, h - cs),
        "x": rng.randint(0, w - cs),
        "hflip": rng.randrange(2),
        "vflip": rng.randrange(2),
        "reverse": rng.randrange(2),
    }


def make_pilot_train_dataset(
    prep_dir: Path,
    rows: Sequence[Mapping[str, str]],
    arm: str,
    seed: int = DEFAULT_SEED,
    subcrop_size: int = SUBCROP_SIZE_TRAIN,
):
    """Bangun `torch.utils.data.Dataset` secara lazy (tanpa mengimpor torch di level modul)."""
    if arm not in TRAIN_ARMS:
        raise ValueError(f"Arm tidak dikenal: {arm!r} (harus salah satu {TRAIN_ARMS})")
    import torch
    from torch.utils.data import Dataset

    class PilotTrainDataset(Dataset):
        def __init__(self) -> None:
            self.prep_dir = Path(prep_dir)
            self.rows = list(rows)
            self.arm = arm
            self.seed = int(seed)
            self.subcrop_size = int(subcrop_size)
            self.epoch = 0

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, index: int):
            row = self.rows[index]
            imgs = [_load_rgb_u8(resolve_safe_relpath(self.prep_dir, row[f"rel_{k}"])) for k in "ABC"]
            alphas = [_load_alpha_f32(resolve_safe_relpath(self.prep_dir, row[f"alpha_{k}_rel"])) for k in "ABC"]
            t = float(row["t_pts"])
            h, w = imgs[0].shape[:2]
            aug = deterministic_sample_aug_params(self.seed, self.epoch, index, h, w, self.subcrop_size)
            y, x, cs = aug["y"], aug["x"], self.subcrop_size
            sy = slice(None, None, -1) if aug["vflip"] else slice(None)
            sx = slice(None, None, -1) if aug["hflip"] else slice(None)

            imgs = [np.ascontiguousarray(im[y : y + cs, x : x + cs][sy, sx]) for im in imgs]
            alphas = [np.ascontiguousarray(al[y : y + cs, x : x + cs][sy, sx]) for al in alphas]
            if aug["reverse"]:
                imgs.reverse()
                alphas.reverse()
                t = 1.0 - t

            t_imgs = [torch.from_numpy(im).permute(2, 0, 1).float().div_(255.0) for im in imgs]
            t_alphas = [torch.from_numpy(al).unsqueeze(0).float() for al in alphas]

            if self.arm == "ft_nobg":
                t_imgs = [im * al for im, al in zip(t_imgs, t_alphas)]
                spatial_w = torch.ones((1, cs, cs), dtype=torch.float32)
            elif self.arm == "ft_fullbg":
                spatial_w = torch.ones((1, cs, cs), dtype=torch.float32)
            elif self.arm == "ft_char_weighted":
                spatial_w = 1.0 + 2.0 * t_alphas[1]
            else:
                raise ValueError(f"Arm tidak didukung: {self.arm!r}")

            return (
                t_imgs[0],
                t_imgs[1],
                t_imgs[2],
                spatial_w,
                torch.tensor(t, dtype=torch.float32),
                str(row["triplet_id"]),
            )

    return PilotTrainDataset()


def _default_build_r3_model(pretrained_path: Path, tau_route: float, device):
    r3lib = importlib.import_module("scripts.05_train_rife_v2_r3")
    from model import warplayer

    warplayer.device = device
    warplayer.backwarp_tenGrid.clear()
    backbone = r3lib.load_backbone(Path(pretrained_path), device)
    model = r3lib.RifeRefineO1Wrapper(backbone, scale_mode="adaptive", tau_route=float(tau_route), joint_fine=True).to(device)
    del backbone
    return model


def _reset_warplayer_if_loaded(device) -> None:
    wp = sys.modules.get("model.warplayer")
    if wp is not None:
        wp.device = device
        wp.backwarp_tenGrid.clear()


def run_train(
    data_root: Path,
    out_dir: Path,
    pretrained_path: Optional[Path] = None,
    arms: Sequence[str] = TRAIN_ARMS,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    micro_batch_size: int = 0,
    workers: int = 0,
    lr_flow: float = DEFAULT_LR_FLOW,
    lr_head: float = DEFAULT_LR_HEAD,
    tau_route: float = DEFAULT_TAU_ROUTE,
    seed: int = DEFAULT_SEED,
    subcrop_size: int = SUBCROP_SIZE_TRAIN,
    device_arg: str = "auto",
    resume: bool = False,
    model_factory: Optional[Callable[[Any], Any]] = None,
    dists_factory: Optional[Callable[[Any], Any]] = None,
) -> Dict[str, Any]:
    """
    Stage `train`: fine-tune 3 arm (`ft_nobg`, `ft_fullbg`, `ft_char_weighted`) secara
    berurutan dengan RNG sub-crop/flip/reversal identik dan pembersihan VRAM/RAM antar-arm.
    """
    import torch
    from torch.utils.data import DataLoader

    r3lib = importlib.import_module("scripts.05_train_rife_v2_r3")
    from scripts.vfi_v2.losses_and_ema import ModelEMA, VFILoss
    from scripts.vfi_v2.metrics_and_stats_1080p import DISTSMetric

    data_root = Path(data_root)
    out_dir = Path(out_dir)
    prep_dir = out_dir / "prep"
    train_manifest_path = prep_dir / "train_pilot_manifest.csv"
    if not train_manifest_path.is_file():
        raise FileNotFoundError(f"Manifest prep train tidak ditemukan: {train_manifest_path}. Jalankan --stage prep dulu.")
    train_rows = _read_csv(train_manifest_path)
    if not train_rows:
        raise ValueError("train_pilot_manifest.csv kosong")

    device = _resolve_device(device_arg)
    use_cuda = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float16
    micro = int(batch_size) if int(micro_batch_size) <= 0 else min(int(batch_size), int(micro_batch_size))
    pre_path = Path(pretrained_path) if pretrained_path is not None else (data_root / DEFAULT_PRETRAINED_REL)
    manifest_sha = hashlib.sha256(train_manifest_path.read_bytes()).hexdigest()

    results: Dict[str, Any] = {}
    for arm in arms:
        if arm not in TRAIN_ARMS:
            raise ValueError(f"Arm train tidak valid: {arm!r}")

        arm_t0 = time.perf_counter()
        arm_dir = out_dir / "checkpoints" / arm
        arm_dir.mkdir(parents=True, exist_ok=True)
        final_ckpt = arm_dir / "ema_final.pt"
        last_ckpt = arm_dir / "last_state.pt"
        hist_csv = arm_dir / "train_history.csv"

        signature = {
            "arm": arm,
            "manifest_sha256": manifest_sha,
            "n_train": len(train_rows),
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "lr_flow": float(lr_flow),
            "lr_head": float(lr_head),
            "tau_route": float(tau_route),
            "seed": int(seed),
            "subcrop_size": int(subcrop_size),
        }

        if resume and final_ckpt.is_file():
            blob = torch.load(final_ckpt, map_location="cpu", weights_only=True)
            if isinstance(blob, dict) and blob.get("signature") == signature:
                print(f"[train:{arm}] dilewati (--resume, ema_final.pt cocok)", flush=True)
                results[arm] = {
                    "status": "skipped_resume",
                    "checkpoint": str(final_ckpt),
                    "epochs_completed": int(blob.get("epoch", epochs)),
                }
                del blob
                continue
            del blob

        # Seed identik sebelum inisialisasi tiap arm agar bobot awal head & jadwal identik!
        _seed_everything(seed, device)
        model = (
            model_factory(device)
            if model_factory is not None
            else _default_build_r3_model(pre_path, float(tau_route), device)
        )
        _reset_warplayer_if_loaded(device)
        optimizer = r3lib.optimizer_for(model, float(lr_flow), float(lr_head))
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda and amp_dtype == torch.float16)
        dists = (
            dists_factory(device)
            if dists_factory is not None
            else DISTSMetric(pretrained=True, use_bf16_backbone=use_cuda).to(device).eval()
        )
        criterion = VFILoss(dists, lambda_dists=0.5, lap_weight=0.25, lap_levels=3)
        ema = ModelEMA(model, decay=0.999, tau=2000.0)

        start_epoch = 0
        history_rows: List[Dict[str, Any]] = []
        if resume and last_ckpt.is_file():
            state = torch.load(last_ckpt, map_location="cpu", weights_only=True)
            if state.get("signature") != signature:
                raise ValueError(f"Konfigurasi --resume untuk arm={arm} berbeda dari {last_ckpt}")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            if scaler.is_enabled() and state.get("scaler"):
                scaler.load_state_dict(state["scaler"])
            if state.get("ema") is not None:
                ema.load_state_dict(state["ema"])
            start_epoch = int(state.get("epoch", 0))
            history_rows = list(state.get("history", []))
            del state
            print(f"[train:{arm}] lanjut dari epoch {start_epoch}/{epochs}", flush=True)

        ds = make_pilot_train_dataset(prep_dir, train_rows, arm=arm, seed=seed, subcrop_size=subcrop_size)
        steps_per_epoch = math.ceil(len(ds) / int(batch_size))
        total_steps = int(epochs) * steps_per_epoch
        use_spatial_weight = arm == "ft_char_weighted"

        try:
            for epoch in range(start_epoch, int(epochs)):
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

                ep_loss = 0.0
                ep_charb = 0.0
                ep_lap = 0.0
                ep_dists = 0.0
                n_batches = 0

                for step_in_ep, batch in enumerate(loader):
                    a, b, c, sw, t_pts, _ = batch
                    a = a.to(device=device, dtype=torch.float32, non_blocking=use_cuda)
                    b = b.to(device=device, dtype=torch.float32, non_blocking=use_cuda)
                    c = c.to(device=device, dtype=torch.float32, non_blocking=use_cuda)
                    sw = sw.to(device=device, dtype=torch.float32, non_blocking=use_cuda)
                    t_pts = t_pts.to(device=device, dtype=torch.float32, non_blocking=use_cuda)

                    global_step = epoch * steps_per_epoch + step_in_ep
                    r3lib.set_lr(optimizer, global_step, steps_per_epoch, total_steps)
                    optimizer.zero_grad(set_to_none=True)

                    b_loss = 0.0
                    b_charb = 0.0
                    b_lap = 0.0
                    b_dists = 0.0
                    bsz = len(a)
                    for st in range(0, bsz, micro):
                        sl = slice(st, st + micro)
                        frac = len(a[sl]) / float(bsz)
                        with torch.autocast(device.type, dtype=amp_dtype, enabled=use_cuda):
                            pred = model(a[sl], c[sl], t_pts[sl])
                            loss, parts = criterion(pred, b[sl], spatial_weight=sw[sl] if use_spatial_weight else None)
                        if not bool(torch.isfinite(loss)):
                            raise FloatingPointError(f"Non-finite train loss pada arm={arm} ep={epoch+1} step={step_in_ep+1}")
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
                        raise FloatingPointError(f"Non-finite gradient pada arm={arm} ep={epoch+1}")
                    old_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if not scaler.is_enabled() or scaler.get_scale() >= old_scale:
                        ema.update(model)

                    ep_loss += b_loss
                    ep_charb += b_charb
                    ep_lap += b_lap
                    ep_dists += b_dists
                    n_batches += 1

                lrs = sorted({float(g["lr"]) for g in optimizer.param_groups})
                row_hist = {
                    "arm": arm,
                    "epoch": epoch + 1,
                    "steps": n_batches,
                    "loss_total": round(ep_loss / max(1, n_batches), 6),
                    "loss_charb": round(ep_charb / max(1, n_batches), 6),
                    "loss_lap": round(ep_lap / max(1, n_batches), 6),
                    "loss_dists": round(ep_dists / max(1, n_batches), 6),
                    "lr_min": f"{lrs[0]:.3e}",
                    "lr_max": f"{lrs[-1]:.3e}",
                    "ema_updates": int(ema.updates),
                    "elapsed_sec": round(time.perf_counter() - ep_t0, 2),
                }
                history_rows.append(row_hist)
                _write_csv_atomic(history_rows, list(row_hist.keys()), hist_csv)

                state_blob = {
                    "arm": arm,
                    "epoch": epoch + 1,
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
                r3lib.save_atomic(last_ckpt, state_blob)
                print(
                    f"[train:{arm}] epoch {epoch+1}/{epochs} loss={row_hist['loss_total']:.5f} "
                    f"(charb={row_hist['loss_charb']:.5f}, lap={row_hist['loss_lap']:.5f}, "
                    f"dists={row_hist['loss_dists']:.5f}) in {row_hist['elapsed_sec']}s",
                    flush=True,
                )

            final_export = {
                "arm": arm,
                "epoch": int(epochs),
                "tau_route": float(tau_route),
                "signature": signature,
                "ema_updates": int(ema.updates),
                "model": {k: v.detach().cpu() for k, v in ema.ema.state_dict().items()},
                "history": history_rows,
            }
            r3lib.save_atomic(final_ckpt, final_export)
            results[arm] = {
                "status": "trained",
                "checkpoint": str(final_ckpt),
                "epochs_completed": int(epochs),
                "ema_updates": int(ema.updates),
                "final_loss": history_rows[-1]["loss_total"] if history_rows else float("nan"),
                "elapsed_sec": round(time.perf_counter() - arm_t0, 2),
            }
        finally:
            del model, ema, optimizer, scaler, criterion, dists, ds
            _release_memory()

    _write_json_atomic(results, out_dir / "checkpoints" / "train_summary.json")
    return results


# ----------------------------------------------------------------------------- Stage 3: eval (full 1080p unmasked + bootstrap CI)


def _load_arm_infer_fn(
    arm: str,
    data_root: Path,
    out_dir: Path,
    pretrained_path: Path,
    tau_route: float,
    device,
) -> Tuple[Callable[[np.ndarray, np.ndarray, float], np.ndarray], List[Any]]:
    """
    Muat 1 arm (`pretrained` atau EMA `ft_*`) dan kembalikan fungsi inferensi
    `infer(a_u8, c_u8, t_pts) -> pred_u8` beserta daftar objek cleanup.
    """
    import torch

    r3lib = importlib.import_module("scripts.05_train_rife_v2_r3")
    from model import warplayer

    warplayer.device = device
    warplayer.backwarp_tenGrid.clear()

    if arm == "pretrained":
        backbone = r3lib.load_backbone(Path(pretrained_path), device)
        model = r3lib.RifeRefineO1Wrapper(backbone, scale_mode="adaptive", tau_route=float(tau_route), joint_fine=False).to(device).eval()
        del backbone

        @torch.inference_mode()
        def _infer_pre(a_u8: np.ndarray, c_u8: np.ndarray, t_val: float) -> np.ndarray:
            if warplayer.device != device:
                warplayer.device = device
                warplayer.backwarp_tenGrid.clear()
            ta = torch.from_numpy(np.ascontiguousarray(a_u8)).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(device)
            tc = torch.from_numpy(np.ascontiguousarray(c_u8)).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(device)
            tt = torch.tensor([float(t_val)], device=device, dtype=torch.float32)
            pred = r3lib.pre_rife(model, ta, tc, tt, adaptive=True).clamp(0.0, 1.0)
            return (pred[0] * 255.0).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()

        return _infer_pre, [model]

    ckpt_path = Path(out_dir) / "checkpoints" / arm / "ema_final.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint EMA untuk arm={arm} tidak ditemukan: {ckpt_path}")
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd_raw = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
    tau_c = float(blob.get("tau_route", tau_route)) if isinstance(blob, dict) else float(tau_route)
    backbone = r3lib.load_backbone(Path(pretrained_path), device)
    model = r3lib.RifeRefineO1Wrapper(backbone, scale_mode="adaptive", tau_route=tau_c, joint_fine=True).to(device).eval()
    del backbone
    sd = {
        k: v.to(device=device, dtype=torch.float32 if v.dtype.is_floating_point else v.dtype)
        for k, v in sd_raw.items()
    }
    model.load_state_dict(sd, strict=True)
    del blob

    @torch.inference_mode()
    def _infer_ft(a_u8: np.ndarray, c_u8: np.ndarray, t_val: float) -> np.ndarray:
        if warplayer.device != device:
            warplayer.device = device
            warplayer.backwarp_tenGrid.clear()
        ta = torch.from_numpy(np.ascontiguousarray(a_u8)).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(device)
        tc = torch.from_numpy(np.ascontiguousarray(c_u8)).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(device)
        tt = torch.tensor([float(t_val)], device=device, dtype=torch.float32)
        pred = model(ta, tc, tt).clamp(0.0, 1.0)
        return (pred[0] * 255.0).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()

    return _infer_ft, [model]


def _build_default_dists_u8_fn(device) -> Tuple[Callable[[np.ndarray, np.ndarray], float], List[Any]]:
    import torch
    from scripts.vfi_v2.metrics_and_stats_1080p import DISTSMetric

    net = DISTSMetric(pretrained=True, use_bf16_backbone=False).to(device).eval()

    @torch.inference_mode()
    def _dists_u8(pred_u8: np.ndarray, gt_u8: np.ndarray) -> float:
        p = torch.from_numpy(np.ascontiguousarray(pred_u8)).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(device)
        g = torch.from_numpy(np.ascontiguousarray(gt_u8)).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(device)
        return float(net(p, g, require_grad=False).item())

    return _dists_u8, [net]


def aggregate_eval_summary(per_triplet_rows: Sequence[Mapping[str, Any]], arms: Sequence[str] = EVAL_ARMS) -> List[Dict[str, Any]]:
    """Ringkas metrik eval per `(arm, split)` untuk `ALL`, `HM`, `LM`."""
    summary_rows: List[Dict[str, Any]] = []
    for arm in arms:
        arm_rows = [r for r in per_triplet_rows if str(r["arm"]) == arm]
        if not arm_rows:
            continue
        for split in ("ALL", "HM", "LM"):
            if split == "ALL":
                sub = arm_rows
            elif split == "HM":
                sub = [r for r in arm_rows if _is_true_str(r["is_high_motion"])]
            else:
                sub = [r for r in arm_rows if not _is_true_str(r["is_high_motion"])]
            if not sub:
                continue
            summary_rows.append(
                {
                    "arm": arm,
                    "split": split,
                    "n_triplets": len(sub),
                    "whole_psnr_mean": _nanmean_finite([float(r["whole_psnr"]) for r in sub]),
                    "whole_mae_mean": _nanmean_finite([float(r["whole_mae"]) for r in sub]),
                    "char_roi_psnr_mean": _nanmean_finite([float(r["char_roi_psnr"]) for r in sub]),
                    "char_roi_mae_mean": _nanmean_finite([float(r["char_roi_mae"]) for r in sub]),
                    "char_roi_frac_mean": _nanmean_finite([float(r["char_roi_frac"]) for r in sub]),
                    "bg_roi_psnr_mean": _nanmean_finite([float(r["bg_roi_psnr"]) for r in sub]),
                    "bg_roi_mae_mean": _nanmean_finite([float(r["bg_roi_mae"]) for r in sub]),
                    "bg_roi_frac_mean": _nanmean_finite([float(r["bg_roi_frac"]) for r in sub]),
                    "motion_roi_psnr_mean": _nanmean_finite([float(r["motion_roi_psnr"]) for r in sub]),
                    "motion_roi_mae_mean": _nanmean_finite([float(r["motion_roi_mae"]) for r in sub]),
                    "motion_roi_frac_mean": _nanmean_finite([float(r["motion_roi_frac"]) for r in sub]),
                    "dists_mean": _nanmean_finite([float(r["dists"]) for r in sub]),
                    "lpips_720p_mean": _nanmean_finite([float(r["lpips_720p"]) for r in sub]),
                }
            )
    return summary_rows


def compute_paired_bootstrap_table(
    per_triplet_rows: Sequence[Mapping[str, Any]],
    comparisons: Sequence[Tuple[str, str]] = PAIRED_COMPARISONS,
    metrics: Sequence[str] = EVAL_METRICS,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_SEED,
) -> List[Dict[str, Any]]:
    """
    Hitung paired bootstrap 95% CI untuk `val(arm_a) - val(arm_b)` lewat `bootstrap_ci_mean`.
    Selisih `va - vb` diagregasi (dirata-rata) lebih dulu per `clip_id` di dalam tiap `split`
    sehingga unit resampling adalah klip (bebas pseudoreplikasi intra-klip).
    """
    from scripts.vfi_v2.metrics_and_stats_1080p import bootstrap_ci_mean

    by_arm_tid: Dict[str, Dict[str, Mapping[str, Any]]] = {}
    for r in per_triplet_rows:
        by_arm_tid.setdefault(str(r["arm"]), {})[str(r["triplet_id"])] = r

    out: List[Dict[str, Any]] = []
    for c_idx, (arm_a, arm_b) in enumerate(comparisons):
        map_a = by_arm_tid.get(arm_a)
        map_b = by_arm_tid.get(arm_b)
        if not map_a or not map_b:
            continue
        common_tids = sorted(set(map_a.keys()) & set(map_b.keys()))
        if not common_tids:
            continue

        for s_idx, split in enumerate(("ALL", "HM", "LM")):
            if split == "ALL":
                tids = common_tids
            elif split == "HM":
                tids = [t for t in common_tids if _is_true_str(map_a[t]["is_high_motion"])]
            else:
                tids = [t for t in common_tids if not _is_true_str(map_a[t]["is_high_motion"])]
            if not tids:
                continue

            for m_idx, metric in enumerate(metrics):
                diffs_by_clip: Dict[str, List[float]] = {}
                n_triplets_finite = 0
                for tid in tids:
                    va = float(map_a[tid][metric])
                    vb = float(map_b[tid][metric])
                    if math.isfinite(va) and math.isfinite(vb):
                        cid = str(map_a[tid]["clip_id"])
                        diffs_by_clip.setdefault(cid, []).append(va - vb)
                        n_triplets_finite += 1
                if not diffs_by_clip:
                    out.append(
                        {
                            "arm_a": arm_a,
                            "arm_b": arm_b,
                            "comparison": f"{arm_a} - {arm_b}",
                            "split": split,
                            "metric": metric,
                            "unit": "clip",
                            "n_pairs": 0,
                            "n_triplets": 0,
                            "B": int(n_bootstrap),
                            "mean_diff": float("nan"),
                            "ci_lo": float("nan"),
                            "ci_hi": float("nan"),
                            "significant_95": False,
                        }
                    )
                    continue
                clip_diffs = [float(np.mean(vals)) for _, vals in sorted(diffs_by_clip.items())]
                b_seed = int(seed) + c_idx * 1000 + s_idx * 100 + m_idx
                ci = bootstrap_ci_mean(clip_diffs, B=int(n_bootstrap), seed=b_seed)
                sig = bool(ci["ci_lo"] > 0.0 or ci["ci_hi"] < 0.0)
                out.append(
                    {
                        "arm_a": arm_a,
                        "arm_b": arm_b,
                        "comparison": f"{arm_a} - {arm_b}",
                        "split": split,
                        "metric": metric,
                        "unit": "clip",
                        "n_pairs": int(ci["n"]),
                        "n_triplets": int(n_triplets_finite),
                        "B": int(ci["B"]),
                        "mean_diff": float(ci["mean"]),
                        "ci_lo": float(ci["ci_lo"]),
                        "ci_hi": float(ci["ci_hi"]),
                        "significant_95": sig,
                    }
                )
    return out


def run_eval(
    data_root: Path,
    out_dir: Path,
    pretrained_path: Optional[Path] = None,
    arms: Sequence[str] = EVAL_ARMS,
    tau_route: float = DEFAULT_TAU_ROUTE,
    bootstrap_b: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_SEED,
    device_arg: str = "auto",
    resume: bool = False,
    arm_infer_factory: Optional[Callable[[str, Any], Tuple[Callable[[np.ndarray, np.ndarray, float], np.ndarray], List[Any]]]] = None,
    dists_fn: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
    lpips_fn: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
) -> Dict[str, Any]:
    """
    Stage `eval`: skor semua 4 arm pada 240 Val full 1080p unmasked (1 arm per waktu),
    lalu agregasi ringkasan dan paired bootstrap 95% CI.
    """
    t0 = time.perf_counter()
    data_root = Path(data_root)
    out_dir = Path(out_dir)
    prep_dir = out_dir / "prep"
    eval_dir = out_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    val_manifest_path = prep_dir / "val_pilot_manifest.csv"
    if not val_manifest_path.is_file():
        raise FileNotFoundError(f"Manifest prep Val tidak ditemukan: {val_manifest_path}. Jalankan --stage prep dulu.")
    val_rows = _read_csv(val_manifest_path)
    if not val_rows:
        raise ValueError("val_pilot_manifest.csv kosong")
    expected_tids = {str(r["triplet_id"]) for r in val_rows}

    device = _resolve_device(device_arg)
    pre_path = Path(pretrained_path) if pretrained_path is not None else (data_root / DEFAULT_PRETRAINED_REL)

    metric_cleanup: List[Any] = []
    d_fn = dists_fn
    l_fn = lpips_fn
    all_triplet_rows: List[Dict[str, Any]] = []

    try:
        for arm in arms:
            arm_csv = eval_dir / f"per_triplet_{arm}.csv"
            if resume and arm_csv.is_file():
                cached = _read_csv(arm_csv)
                if {str(r["triplet_id"]) for r in cached} == expected_tids and len(cached) == len(val_rows):
                    print(f"[eval:{arm}] dilewati (--resume, {len(cached)} triplet cocok)", flush=True)
                    all_triplet_rows.extend(cached)
                    continue

            if d_fn is None:
                d_fn, objs_d = _build_default_dists_u8_fn(device)
                metric_cleanup.extend(objs_d)
            if l_fn is None:
                l_fn, objs_l = _M08D.build_lpips_vgg_fn(device)
                metric_cleanup.extend(objs_l)

            arm_t0 = time.perf_counter()
            if arm_infer_factory is not None:
                infer_fn, cleanup_objs = arm_infer_factory(arm, device)
            else:
                infer_fn, cleanup_objs = _load_arm_infer_fn(arm, data_root, out_dir, pre_path, float(tau_route), device)

            arm_rows: List[Dict[str, Any]] = []
            try:
                for idx, row in enumerate(val_rows):
                    tid = str(row["triplet_id"])
                    a_u8 = _load_rgb_u8(resolve_safe_relpath(data_root, row["frame_A_rel"]))
                    gt_u8 = _load_rgb_u8(resolve_safe_relpath(data_root, row["frame_B_rel"]))
                    c_u8 = _load_rgb_u8(resolve_safe_relpath(data_root, row["frame_C_rel"]))
                    alpha_b = _load_alpha_f32(resolve_safe_relpath(prep_dir, row["alpha_B_rel"]))
                    t_val = float(row["t_pts"])

                    pred_u8 = np.asarray(infer_fn(a_u8, c_u8, t_val), dtype=np.uint8)
                    m = compute_whole_and_roi_metrics(
                        pred_u8=pred_u8,
                        gt_u8=gt_u8,
                        frame_a_u8=a_u8,
                        frame_c_u8=c_u8,
                        char_alpha_gt=alpha_b,
                        bg_alpha_thresh=BG_ALPHA_THRESH,
                    )
                    d_score = float(d_fn(pred_u8, gt_u8))
                    l_score = float(l_fn(pred_u8, gt_u8))
                    if not (math.isfinite(d_score) and math.isfinite(l_score)):
                        raise FloatingPointError(f"Non-finite DISTS/LPIPS pada arm={arm} tid={tid}")

                    arm_rows.append(
                        {
                            "arm": arm,
                            "triplet_id": tid,
                            "clip_id": row["clip_id"],
                            "Series_Group_ID": row["Series_Group_ID"],
                            "motion_category": row["motion_category"],
                            "is_high_motion": row["is_high_motion"],
                            "t_pts": f"{t_val:.10f}",
                            "whole_psnr": m["whole_psnr"],
                            "whole_mae": m["whole_mae"],
                            "char_roi_psnr": m["char_roi_psnr"],
                            "char_roi_mae": m["char_roi_mae"],
                            "char_roi_frac": m["char_roi_frac"],
                            "bg_roi_psnr": m["bg_roi_psnr"],
                            "bg_roi_mae": m["bg_roi_mae"],
                            "bg_roi_frac": m["bg_roi_frac"],
                            "motion_roi_psnr": m["motion_roi_psnr"],
                            "motion_roi_mae": m["motion_roi_mae"],
                            "motion_roi_frac": m["motion_roi_frac"],
                            "dists": d_score,
                            "lpips_720p": l_score,
                        }
                    )
                    if (idx + 1) % 60 == 0 or (idx + 1) == len(val_rows):
                        print(f"[eval:{arm}] {idx + 1}/{len(val_rows)}", flush=True)
            finally:
                cleanup_objs.clear()
                del infer_fn
                _release_memory()

            _write_csv_atomic(arm_rows, EVAL_TRIPLET_COLUMNS, arm_csv)
            all_triplet_rows.extend(arm_rows)
            print(f"[eval:{arm}] selesai {len(arm_rows)} triplet dalam {time.perf_counter() - arm_t0:.1f}s", flush=True)
    finally:
        metric_cleanup.clear()
        _release_memory()

    _write_csv_atomic(all_triplet_rows, EVAL_TRIPLET_COLUMNS, eval_dir / "eval_per_triplet.csv")
    summary_rows = aggregate_eval_summary(all_triplet_rows, arms=arms)
    _write_csv_atomic(summary_rows, EVAL_SUMMARY_COLUMNS, eval_dir / "eval_summary_by_arm.csv")
    paired_ci_rows = compute_paired_bootstrap_table(
        all_triplet_rows,
        comparisons=PAIRED_COMPARISONS,
        metrics=EVAL_METRICS,
        n_bootstrap=int(bootstrap_b),
        seed=int(seed),
    )
    _write_csv_atomic(paired_ci_rows, PAIRED_CI_COLUMNS, eval_dir / "eval_paired_bootstrap_ci.csv")

    payload = {
        "n_val_triplets": len(val_rows),
        "arms": list(arms),
        "bootstrap_B": int(bootstrap_b),
        "seed": int(seed),
        "summary_by_arm": summary_rows,
        "paired_bootstrap_ci": paired_ci_rows,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    _write_json_atomic(payload, eval_dir / "eval_summary.json")
    return payload


# ----------------------------------------------------------------------------- Stage 4: render (48fps videos, 2x2 grid, proof PNG, report MD)


def _save_pilot_proof_panel(
    gt_u8: np.ndarray,
    preds_by_arm: Mapping[str, np.ndarray],
    metrics_by_arm: Mapping[str, Mapping[str, float]],
    alpha_gt: Optional[np.ndarray],
    clip_label: str,
    frame_gt_idx: int,
    out_png: Path,
    tile_w: int = 640,
    tile_h: int = 360,
) -> Path:
    """
    Simpan panel bukti 2x3:
      [1] GT Frame B           [2] Pretrained RIFE      [3] FT No-BG
      [4] FT Full-BG           [5] FT Char-Weighted     [6] |FT No-BG - FT Full-BG| x4 (TURBO)
    """
    ref_a = preds_by_arm.get("ft_nobg", gt_u8)
    ref_b = preds_by_arm.get("ft_fullbg", preds_by_arm.get("pretrained", gt_u8))
    diff = np.abs(ref_a.astype(np.float32) - ref_b.astype(np.float32)).mean(axis=-1)
    diff_u8 = np.clip(diff * 4.0, 0, 255).astype(np.uint8)
    diff_rgb = cv2.cvtColor(cv2.applyColorMap(diff_u8, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    if alpha_gt is not None:
        # Kontur halus wilayah karakter GT agar pembandingan karakter vs latar mudah terlihat.
        mask_u8 = (alpha_gt > ROI_ALPHA_THRESH).astype(np.uint8) * 255
        edges = cv2.Canny(mask_u8, 50, 150) > 0
        diff_rgb[edges] = (255, 255, 255)

    def _arm_title(arm: str, prefix: str) -> str:
        m = metrics_by_arm.get(arm, {})
        return (
            f"{prefix} | W {_fmt(m.get('whole_psnr'))} | "
            f"C {_fmt(m.get('char_roi_psnr'))} | BG {_fmt(m.get('bg_roi_psnr'))}"
        )

    tiles = [
        (gt_u8, f"1. GT #{frame_gt_idx} | {clip_label}"),
        (preds_by_arm["pretrained"], _arm_title("pretrained", "2. Pretrained")),
        (preds_by_arm["ft_nobg"], _arm_title("ft_nobg", "3. FT No-BG")),
        (preds_by_arm["ft_fullbg"], _arm_title("ft_fullbg", "4. FT Full-BG")),
        (preds_by_arm["ft_char_weighted"], _arm_title("ft_char_weighted", "5. FT Char-W")),
        (diff_rgb, "6. |FT No-BG - FT Full-BG| x4 (kontur=char)"),
    ]
    rendered = []
    for img, title in tiles:
        res = cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        rendered.append(_M08D._draw_banner(res, title, bar_h=28, font_size=13))

    panel = np.concatenate([np.concatenate(rendered[:3], axis=1), np.concatenate(rendered[3:], axis=1)], axis=0)
    return _save_image_atomic(panel, out_png)


def write_pilot_advisor_report_md(
    out_dir: Path,
    eval_summary: Optional[Mapping[str, Any]],
    prep_summary: Optional[Mapping[str, Any]],
    render_manifest: Mapping[str, Any],
) -> Path:
    """Tulis `LAPORAN_PILOT_UNTUK_DOSEN.md` secara atomik."""
    out_dir = Path(out_dir)
    md_path = out_dir / "LAPORAN_PILOT_UNTUK_DOSEN.md"
    lines: List[str] = [
        "# Laporan Pilot Fine-Tuning RIFE: No-BG vs Full-BG vs Char-Weighted",
        "",
        "Dokumen ini merangkum eksperimen pilot terkontrol 3-arm untuk menguji saran dosen pembimbing: "
        "apakah melatih ulang (*fine-tuning*) model VFI hanya pada karakter tanpa latar belakang "
        "(`ft_nobg`, kanvas hitam) meningkatkan kualitas interpolasi karakter pada anime 2D full-frame 1080p, "
        "dibandingkan kontrol `ft_fullbg`, pembobotan loss berbasis alpha `ft_char_weighted` "
        "(`spatial_weight = 1.0 + 2.0 * alpha_B`), dan baseline `pretrained` (RIFE v4.26 adaptive `tau=130.512`).",
        "",
        "## 1. Desain Eksperimen & Jaminan Fair Comparison",
        "",
    ]

    if prep_summary:
        lines.extend(
            [
                f"- **Data Latih (`prep`)**: `{prep_summary.get('train_n')}` triplet "
                f"(`{prep_summary.get('train_high')}` High + `{prep_summary.get('train_low')}` Low), "
                f"lintas `{len(prep_summary.get('train_franchises', {}))}` franchise train, "
                f"`{prep_summary.get('train_unique_clips')}` klip unik (`<= {prep_summary.get('train_max_triplets_in_any_clip')}` triplet/klip), "
                f"crop **`576x576` skala `1:1` tanpa resize** berpusat pada centroid `char ∩ motion` "
                f"(rerata cakupan karakter `{_fmt(float(prep_summary.get('train_char_coverage_mean', float('nan'))) * 100.0, 1)}%`).",
                f"- **Data Validasi (`eval`)**: `{prep_summary.get('val_n')}` triplet **`1080p` SDR BT.709 penuh tanpa masking** "
                f"(`{prep_summary.get('val_high')}` HM + `{prep_summary.get('val_low')}` LM) lintas "
                f"`{len(prep_summary.get('val_franchises', {}))}` franchise Val (0 overlap klip terhadap Train, 0 kebocoran Test set).",
            ]
        )
    else:
        lines.append("- **Data Latih & Validasi**: 600 triplet train (`576x576` skala 1:1) & 240 triplet Val (`1080p` full unmasked, 0 overlap Test).")

    lines.extend(
        [
            "- **Kontrol Fairness**: Ketiga arm fine-tuned (`ft_nobg`, `ft_fullbg`, `ft_char_weighted`) memakai arsitektur identik "
            "(`RifeRefineO1Wrapper`, `scale_mode=\"adaptive\"`, `tau_route=130.512`, `joint_fine=True`), hiperparameter identik "
            "(`lr_flow=3e-5`, `lr_head=3e-4`, `batch_size=4`, `5 epoch`, `ModelEMA`, `VFILoss`), serta **RNG identik per `(epoch, index)`** "
            "untuk sub-crop `512x512`, flip H/V, dan temporal reversal.",
            "- **Perbedaan Tunggal Antar-Arm**:",
            "  1. `ft_nobg`: input & target `(A, B, C)` dikalikan alpha masing-masing (latar hitam murni).",
            "  2. `ft_fullbg`: input & target full-frame tanpa masking (kontrol penuh).",
            "  3. `ft_char_weighted`: input & target full-frame tanpa masking, dengan `spatial_weight = 1.0 + 2.0 * alpha_B` pada Charbonnier + Laplacian L1.",
            "",
            "## 2. Hasil Kuantitatif Validasi 1080p Penuh (Unmasked)",
            "",
        ]
    )

    if eval_summary and eval_summary.get("summary_by_arm"):
        sum_rows = eval_summary["summary_by_arm"]
        for split in ("ALL", "HM", "LM"):
            sub = [r for r in sum_rows if r["split"] == split]
            if not sub:
                continue
            lines.extend(
                [
                    f"### Split `{split}` (`n={sub[0]['n_triplets']}`)",
                    "",
                    "| Arm | Whole PSNR ↑ | Whole MAE ↓ | Char-ROI PSNR ↑ | Char-ROI MAE ↓ | BG-ROI PSNR ↑ | BG-ROI MAE ↓ | Motion-ROI PSNR ↑ | DISTS ↓ | LPIPS_720p ↓ |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for r in sub:
                lines.append(
                    f"| `{r['arm']}` | {_fmt(r['whole_psnr_mean'])} | {_fmt(r['whole_mae_mean'])} | "
                    f"{_fmt(r['char_roi_psnr_mean'])} | {_fmt(r['char_roi_mae_mean'])} | "
                    f"{_fmt(r['bg_roi_psnr_mean'])} | {_fmt(r['bg_roi_mae_mean'])} | "
                    f"{_fmt(r['motion_roi_psnr_mean'])} | {_fmt(r['dists_mean'], 4)} | {_fmt(r['lpips_720p_mean'], 4)} |"
                )
            lines.append("")

        ci_rows = [
            r
            for r in eval_summary.get("paired_bootstrap_ci", [])
            if r["split"] == "ALL" and r["metric"] in ("whole_psnr", "char_roi_psnr", "bg_roi_psnr", "dists", "lpips_720p")
        ]
        if ci_rows:
            lines.extend(
                [
                    f"### Paired Bootstrap 95% CI (Split `ALL`, unit klip, `B={eval_summary.get('bootstrap_B', DEFAULT_BOOTSTRAP_B)}`)",
                    "",
                    "| Perbandingan (`A - B`) | Metrik | Mean Δ | 95% CI | Sig 95% |",
                    "|---|---|---:|---|:---:|",
                ]
            )
            for r in ci_rows:
                nd = 4 if r["metric"] in ("dists", "lpips_720p") else 3
                sig_txt = "Ya" if r["significant_95"] else "Tidak"
                lines.append(
                    f"| `{r['comparison']}` | `{r['metric']}` | {_fmt_signed(r['mean_diff'], nd)} | "
                    f"[{_fmt_signed(r['ci_lo'], nd)}, {_fmt_signed(r['ci_hi'], nd)}] | {sig_txt} |"
                )
            lines.append("")

        # Ringkasan interpretasi otomatis berdasarkan angka aktual pada split ALL.
        by_arm_all = {r["arm"]: r for r in sum_rows if r["split"] == "ALL"}
        if {"ft_nobg", "ft_fullbg", "ft_char_weighted", "pretrained"}.issubset(by_arm_all.keys()):
            d_nobg_full_bg = float(by_arm_all["ft_nobg"]["bg_roi_psnr_mean"]) - float(by_arm_all["ft_fullbg"]["bg_roi_psnr_mean"])
            d_nobg_full_ch = float(by_arm_all["ft_nobg"]["char_roi_psnr_mean"]) - float(by_arm_all["ft_fullbg"]["char_roi_psnr_mean"])
            d_cw_full_ch = float(by_arm_all["ft_char_weighted"]["char_roi_psnr_mean"]) - float(by_arm_all["ft_fullbg"]["char_roi_psnr_mean"])
            d_cw_full_bg = float(by_arm_all["ft_char_weighted"]["bg_roi_psnr_mean"]) - float(by_arm_all["ft_fullbg"]["bg_roi_psnr_mean"])
            lines.extend(
                [
                    "## 3. Interpretasi Utama & Implikasi Skripsi",
                    "",
                    f"- **Dampak Domain Shift `ft_nobg` vs `ft_fullbg` (ALL)**: "
                    f"Δ Char-ROI PSNR = `{_fmt_signed(d_nobg_full_ch, 3)} dB`, "
                    f"Δ BG-ROI PSNR = `{_fmt_signed(d_nobg_full_bg, 3)} dB`. "
                    "Bila BG-ROI turun signifikan saat dievaluasi pada 1080p full-frame, ini mengonfirmasi risiko "
                    "*domain shift* dari pelatihan berlatar hitam murni ke inferensi anime berlatar penuh.",
                    f"- **Alternatif `ft_char_weighted` vs `ft_fullbg` (ALL)**: "
                    f"Δ Char-ROI PSNR = `{_fmt_signed(d_cw_full_ch, 3)} dB`, "
                    f"Δ BG-ROI PSNR = `{_fmt_signed(d_cw_full_bg, 3)} dB`. "
                    "Pembobotan loss berbasis alpha mempertahankan konteks latar belakang utuh saat training "
                    "sehingga menghindari *domain shift* kanvas hitam sambil tetap memprioritaskan gradien pada karakter.",
                    "",
                ]
            )
    else:
        lines.extend(
            [
                "_Tahap `eval` belum dijalankan atau `eval/eval_summary.json` belum tersedia; "
                "jalankan `--stage eval` untuk mengisi tabel metrik 240 Val dan paired bootstrap 95% CI._",
                "",
            ]
        )

    lines.extend(["## 4. Artefak Visual & Video Presentasi (48 fps)", ""])
    grid_mp4 = render_manifest.get("master_grid_mp4")
    if grid_mp4:
        lines.append(f"- **Master Grid 2x2 (1920x1080 @ {render_manifest.get('fps', DEFAULT_FPS)} fps)**: `{grid_mp4}`")
    for panel in render_manifest.get("proof_panels", []):
        lines.append(f"- **Panel Bukti GT Frame Genap**: `{panel}`")
    lines.append("")

    return _write_text_atomic("\n".join(lines), md_path)


def run_render(
    data_root: Path,
    out_dir: Path,
    pretrained_path: Optional[Path] = None,
    clips: Sequence[Mapping[str, Any]] = DEMO_CLIPS,
    arms: Sequence[str] = EVAL_ARMS,
    tau_route: float = DEFAULT_TAU_ROUTE,
    max_frames: int = DEFAULT_MAX_FRAMES,
    fps: int = DEFAULT_FPS,
    crf: int = DEFAULT_CRF,
    device_arg: str = "auto",
    resume: bool = False,
    onnx_path: Optional[str] = None,
    prefer_cuda_seg: bool = True,
    arm_infer_factory: Optional[Callable[[str, Any], Tuple[Callable[[np.ndarray, np.ndarray, float], np.ndarray], List[Any]]]] = None,
    clip_frames_loader: Optional[Callable[[Mapping[str, Any], Path, int], List[np.ndarray]]] = None,
    segmenter: Optional[AnimeCharacterSegmenter] = None,
    encode_mp4_fn: Optional[Callable[..., int]] = None,
    concat_mp4_fn: Optional[Callable[..., int]] = None,
    grid_size: Tuple[int, int] = (1920, 1080),
) -> Dict[str, Any]:
    """
    Stage `render`:
      - Render video 48 fps per klip untuk keempat arm (muat & bebaskan 1 arm per waktu).
      - Susun grid 2x2 berlabel per klip via `08d.default_encode_mp4` streaming, lalu gabung
        master grid lewat `08d.concat_mp4_files` (`-c copy`, 0 akumulasi multi-klip di RAM).
      - Buat panel bukti PNG frame genap & tulis `LAPORAN_PILOT_UNTUK_DOSEN.md`.
    """
    t0 = time.perf_counter()
    missing_arms = [a for a in EVAL_ARMS if a not in set(arms)]
    if missing_arms:
        raise ValueError(f"Stage render grid 2x2 membutuhkan keempat arm {EVAL_ARMS}; kurang: {missing_arms}")
    data_root = Path(data_root)
    out_dir = Path(out_dir)
    render_dir = out_dir / "render"
    per_clip_dir = render_dir / "per_clip"
    proof_dir = render_dir / "proof_panels"
    per_clip_dir.mkdir(parents=True, exist_ok=True)
    proof_dir.mkdir(parents=True, exist_ok=True)

    device = _resolve_device(device_arg)
    pre_path = Path(pretrained_path) if pretrained_path is not None else (data_root / DEFAULT_PRETRAINED_REL)
    enc_fn = encode_mp4_fn or _M08D.default_encode_mp4
    cat_fn = concat_mp4_fn or _M08D.concat_mp4_files
    ff_exe = None
    fp_exe = None
    if clip_frames_loader is None or encode_mp4_fn is None or concat_mp4_fn is None:
        ff_exe = _M08D._resolve_exe("ffmpeg")
        fp_exe = _M08D._resolve_exe("ffprobe")

    def _load_clip_frames(clip_spec: Mapping[str, Any]) -> List[np.ndarray]:
        if clip_frames_loader is not None:
            return list(clip_frames_loader(clip_spec, data_root, int(max_frames)))
        vp, crange = _M08D._resolve_clip_source(clip_spec, data_root)
        assert ff_exe is not None
        return _M08D._decode_contiguous_bt709_local(
            vp,
            start_frame=int(clip_spec.get("start_frame", 0)),
            n_frames=int(max_frames),
            color_range_tag=crange,
            ffmpeg_exe=ff_exe,
        )

    # Tentukan 1 triplet frame genap (i, i+1, i+2) per klip untuk panel bukti PNG dan cache GT + alpha_B.
    clip_meta_info: Dict[str, Dict[str, Any]] = {}
    owns_seg = segmenter is None
    seg = segmenter
    try:
        for clip_spec in clips:
            ckey = str(clip_spec["clip_key"])
            src_frames = _load_clip_frames(clip_spec)
            n_src = len(src_frames)
            if n_src < 3:
                raise ValueError(f"Klip {ckey} butuh minimal 3 frame, didapat {n_src}")
            n_out = 2 * n_src - 1
            proof_a_idx = ((n_src - 2) // 4) * 2
            proof_gt_idx = proof_a_idx + 1
            proof_c_idx = proof_a_idx + 2

            c_proof_dir = proof_dir / "_cache" / ckey
            gt_path = c_proof_dir / "gt.png"
            a_path = c_proof_dir / "a.png"
            c_path = c_proof_dir / "c.png"
            alpha_path = c_proof_dir / "alpha_gt.png"
            if not (resume and gt_path.is_file() and a_path.is_file() and c_path.is_file() and alpha_path.is_file()):
                _save_image_atomic(src_frames[proof_a_idx], a_path)
                _save_image_atomic(src_frames[proof_gt_idx], gt_path)
                _save_image_atomic(src_frames[proof_c_idx], c_path)
                if seg is None:
                    seg = AnimeCharacterSegmenter(onnx_path=onnx_path, prefer_cuda=prefer_cuda_seg)
                ab = seg.predict_alpha(src_frames[proof_gt_idx])
                _save_alpha_atomic(ab, alpha_path)
            clip_meta_info[ckey] = {
                "spec": dict(clip_spec),
                "n_src": n_src,
                "n_out": n_out,
                "proof_a_idx": proof_a_idx,
                "proof_gt_idx": proof_gt_idx,
                "proof_c_idx": proof_c_idx,
                "a_path": a_path,
                "gt_path": gt_path,
                "c_path": c_path,
                "alpha_path": alpha_path,
            }
            del src_frames
    finally:
        if owns_seg and seg is not None:
            del seg
            _release_memory()

    # ---- 1. Render 48 fps per arm (muat & bebaskan 1 arm per waktu) ----
    arm_mp4s: Dict[str, Dict[str, Path]] = {str(c["clip_key"]): {} for c in clips}
    for arm in arms:
        needs_arm = False
        for clip_spec in clips:
            ckey = str(clip_spec["clip_key"])
            info = clip_meta_info[ckey]
            mp4_out = per_clip_dir / ckey / f"{arm}.mp4"
            p_pred = proof_dir / "_cache" / ckey / f"pred_{arm}.png"
            if not (resume and mp4_out.is_file() and p_pred.is_file()):
                needs_arm = True
                break
            if fp_exe is not None and _probe_frame_count(mp4_out, fp_exe) != info["n_out"]:
                needs_arm = True
                break

        if not needs_arm:
            for clip_spec in clips:
                ckey = str(clip_spec["clip_key"])
                arm_mp4s[ckey][arm] = per_clip_dir / ckey / f"{arm}.mp4"
            print(f"[render:{arm}] dilewati (--resume)", flush=True)
            continue

        if arm_infer_factory is not None:
            infer_fn, cleanup_objs = arm_infer_factory(arm, device)
        else:
            infer_fn, cleanup_objs = _load_arm_infer_fn(arm, data_root, out_dir, pre_path, float(tau_route), device)

        try:
            for clip_spec in clips:
                ckey = str(clip_spec["clip_key"])
                info = clip_meta_info[ckey]
                mp4_out = per_clip_dir / ckey / f"{arm}.mp4"
                p_pred = proof_dir / "_cache" / ckey / f"pred_{arm}.png"
                arm_mp4s[ckey][arm] = mp4_out

                if resume and mp4_out.is_file() and p_pred.is_file():
                    if fp_exe is None or _probe_frame_count(mp4_out, fp_exe) == info["n_out"]:
                        continue

                src_frames = _load_clip_frames(clip_spec)
                # Interpolasi antar frame berurutan -> 2*N - 1 frame @ 48 fps.
                out_frames: List[np.ndarray] = []
                for idx in range(len(src_frames) - 1):
                    out_frames.append(src_frames[idx])
                    mid = np.asarray(infer_fn(src_frames[idx], src_frames[idx + 1], 0.5), dtype=np.uint8)
                    out_frames.append(mid)
                out_frames.append(src_frames[-1])

                enc_kwargs: Dict[str, Any] = {"fps": int(fps), "crf": int(crf)}
                if encode_mp4_fn is None:
                    enc_kwargs["ffmpeg_exe"] = ff_exe
                    enc_kwargs["ffprobe_exe"] = fp_exe
                enc_fn(out_frames, mp4_out, **enc_kwargs)
                del out_frames

                # Simpan prediksi rekonstruksi frame genap untuk proof panel.
                pred_proof = np.asarray(
                    infer_fn(src_frames[info["proof_a_idx"]], src_frames[info["proof_c_idx"]], 0.5),
                    dtype=np.uint8,
                )
                _save_image_atomic(pred_proof, p_pred)
                del src_frames, pred_proof
                _release_memory()
                print(f"[render:{arm}] {ckey} -> {mp4_out.name} ({info['n_out']} frame)", flush=True)
        finally:
            cleanup_objs.clear()
            del infer_fn
            _release_memory()

    # ---- 2. Susun Grid 2x2 berlabel per klip lalu concat master grid (`-c copy`) ----
    grid_w, grid_h = int(grid_size[0]), int(grid_size[1])
    grid_arms = ("pretrained", "ft_nobg", "ft_fullbg", "ft_char_weighted")
    clip_grid_mp4s: List[Path] = []
    total_grid_frames = 0
    proof_panels_written: List[Path] = []

    for clip_spec in clips:
        ckey = str(clip_spec["clip_key"])
        info = clip_meta_info[ckey]
        clip_grid_mp4 = per_clip_dir / ckey / f"{ckey}_grid_2x2.mp4"
        clip_grid_mp4s.append(clip_grid_mp4)
        total_grid_frames += int(info["n_out"])

        if not (resume and clip_grid_mp4.is_file()):
            # Baca 4 video arm secara terisolasi untuk 1 klip ini saja, lalu langsung bebaskan.
            caps = [cv2.VideoCapture(str(arm_mp4s[ckey][a])) for a in grid_arms]
            grid_frames: List[np.ndarray] = []
            try:
                if any(not cap.isOpened() for cap in caps):
                    raise RuntimeError(f"Gagal membuka video arm untuk grid klip {ckey}")
                titles = tuple(ARM_DISPLAY_LABELS[a] for a in grid_arms)
                hdr = str(clip_spec.get("label") or ckey)
                while True:
                    reads = [cap.read() for cap in caps]
                    if not all(ok for ok, _ in reads):
                        break
                    rgbs = [cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) for _, bgr in reads]
                    gf = _M08D.build_grid_2x2_frame(
                        rgbs[0],
                        rgbs[1],
                        rgbs[2],
                        rgbs[3],
                        titles=titles,
                        header_tag=hdr,
                        out_w=grid_w,
                        out_h=grid_h,
                    )
                    grid_frames.append(gf)
            finally:
                for cap in caps:
                    cap.release()

            if len(grid_frames) != int(info["n_out"]):
                raise RuntimeError(
                    f"Jumlah frame grid klip {ckey} tidak cocok: expected {info['n_out']}, got {len(grid_frames)}"
                )
            enc_kwargs = {"fps": int(fps), "crf": int(crf)}
            if encode_mp4_fn is None:
                enc_kwargs["ffmpeg_exe"] = ff_exe
                enc_kwargs["ffprobe_exe"] = fp_exe
            enc_fn(grid_frames, clip_grid_mp4, **enc_kwargs)
            del grid_frames
            _release_memory()

        # Bangun proof panel PNG 2x3 dari cache 1 triplet genap.
        a_u8 = _load_rgb_u8(info["a_path"])
        gt_u8 = _load_rgb_u8(info["gt_path"])
        c_u8 = _load_rgb_u8(info["c_path"])
        alpha_gt = _load_alpha_f32(info["alpha_path"])
        preds_map: Dict[str, np.ndarray] = {}
        metrics_map: Dict[str, Dict[str, float]] = {}
        for a in grid_arms:
            p_u8 = _load_rgb_u8(proof_dir / "_cache" / ckey / f"pred_{a}.png")
            preds_map[a] = p_u8
            metrics_map[a] = compute_whole_and_roi_metrics(
                pred_u8=p_u8,
                gt_u8=gt_u8,
                frame_a_u8=a_u8,
                frame_c_u8=c_u8,
                char_alpha_gt=alpha_gt,
                bg_alpha_thresh=BG_ALPHA_THRESH,
            )
        panel_out = proof_dir / f"{ckey}_proof_2x3.png"
        _save_pilot_proof_panel(
            gt_u8=gt_u8,
            preds_by_arm=preds_map,
            metrics_by_arm=metrics_map,
            alpha_gt=alpha_gt,
            clip_label=str(clip_spec.get("label") or ckey),
            frame_gt_idx=int(info["proof_gt_idx"]),
            out_png=panel_out,
        )
        proof_panels_written.append(panel_out)

    master_grid_mp4 = out_dir / "09_GRID_2x2_PILOT_NOBG_DOSEN.mp4"
    cat_kwargs: Dict[str, Any] = {"expected_total_frames": total_grid_frames}
    if concat_mp4_fn is None:
        cat_kwargs["ffmpeg_exe"] = ff_exe
        cat_kwargs["ffprobe_exe"] = fp_exe
    master_frames = cat_fn(clip_grid_mp4s, master_grid_mp4, **cat_kwargs)

    eval_json_path = out_dir / "eval" / "eval_summary.json"
    eval_summary = json.loads(eval_json_path.read_text(encoding="utf-8")) if eval_json_path.is_file() else None
    prep_json_path = out_dir / "prep" / "prep_summary.json"
    prep_summary = json.loads(prep_json_path.read_text(encoding="utf-8")) if prep_json_path.is_file() else None

    render_manifest = {
        "master_grid_mp4": str(master_grid_mp4),
        "master_grid_frames": int(master_frames),
        "clip_grid_mp4s": [str(p) for p in clip_grid_mp4s],
        "proof_panels": [str(p) for p in proof_panels_written],
        "fps": int(fps),
        "crf": int(crf),
        "max_frames": int(max_frames),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    report_md = write_pilot_advisor_report_md(out_dir, eval_summary, prep_summary, render_manifest)
    render_manifest["report_md"] = str(report_md)
    _write_json_atomic(render_manifest, render_dir / "render_summary.json")
    print(f"[render] selesai: master={master_grid_mp4.name} ({master_frames}f), laporan={report_md.name}", flush=True)
    return render_manifest


# ----------------------------------------------------------------------------- CLI


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stage 08e — Pilot 3-arm fine-tuning RIFE (ft_nobg vs ft_fullbg vs ft_char_weighted) untuk dosen pembimbing."
    )
    p.add_argument("--stage", choices=("prep", "train", "eval", "render", "all"), default="all")
    p.add_argument("--resume", action="store_true", help="Lewati artefak/checkpoint yang sudah lengkap & cocok.")
    p.add_argument("--data-root", type=Path, default=ROOT)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--pretrained", type=Path, default=None)
    p.add_argument("--onnx-path", type=str, default=None)
    p.add_argument("--prefer-cuda-seg", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--train-n", type=int, default=DEFAULT_TRAIN_N)
    p.add_argument("--val-n", type=int, default=DEFAULT_VAL_N)
    p.add_argument("--max-per-clip", type=int, default=DEFAULT_MAX_PER_CLIP)
    p.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--micro-batch-size", type=int, default=0)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--lr-flow", type=float, default=DEFAULT_LR_FLOW)
    p.add_argument("--lr-head", type=float, default=DEFAULT_LR_HEAD)
    p.add_argument("--tau-route", type=float, default=DEFAULT_TAU_ROUTE)
    p.add_argument("--arms", nargs="+", choices=TRAIN_ARMS, default=list(TRAIN_ARMS))
    p.add_argument("--bootstrap-b", type=int, default=DEFAULT_BOOTSTRAP_B)
    p.add_argument("--max-frames", type=int, default=DEFAULT_MAX_FRAMES)
    p.add_argument("--fps", type=int, default=DEFAULT_FPS)
    p.add_argument("--crf", type=int, default=DEFAULT_CRF)
    args = p.parse_args(argv)
    if args.train_n <= 0 or args.val_n <= 0 or args.max_per_clip <= 0:
        p.error("--train-n, --val-n, --max-per-clip harus > 0")
    if args.epochs <= 0 or args.batch_size <= 0 or args.micro_batch_size < 0 or args.workers < 0:
        p.error("Dimensi training tidak valid")
    if args.max_frames < 3 or args.fps <= 0 or args.bootstrap_b < 10:
        p.error("--max-frames >= 3, --fps > 0, --bootstrap-b >= 10")
    return args


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    stages = ("prep", "train", "eval", "render") if args.stage == "all" else (args.stage,)
    out: Dict[str, Any] = {}

    if "prep" in stages:
        out["prep"] = run_prep(
            data_root=args.data_root,
            out_dir=args.out_dir,
            train_n=args.train_n,
            val_n=args.val_n,
            max_per_clip=args.max_per_clip,
            seed=args.seed,
            resume=args.resume,
            onnx_path=args.onnx_path,
            prefer_cuda_seg=args.prefer_cuda_seg,
        )
    if "train" in stages:
        out["train"] = run_train(
            data_root=args.data_root,
            out_dir=args.out_dir,
            pretrained_path=args.pretrained,
            arms=args.arms,
            epochs=args.epochs,
            batch_size=args.batch_size,
            micro_batch_size=args.micro_batch_size,
            workers=args.workers,
            lr_flow=args.lr_flow,
            lr_head=args.lr_head,
            tau_route=args.tau_route,
            seed=args.seed,
            device_arg=args.device,
            resume=args.resume,
        )
    if "eval" in stages:
        eval_arms = ("pretrained", *tuple(args.arms))
        out["eval"] = run_eval(
            data_root=args.data_root,
            out_dir=args.out_dir,
            pretrained_path=args.pretrained,
            arms=eval_arms,
            tau_route=args.tau_route,
            bootstrap_b=args.bootstrap_b,
            seed=args.seed,
            device_arg=args.device,
            resume=args.resume,
        )
    if "render" in stages:
        render_arms = ("pretrained", *tuple(args.arms))
        out["render"] = run_render(
            data_root=args.data_root,
            out_dir=args.out_dir,
            pretrained_path=args.pretrained,
            arms=render_arms,
            tau_route=args.tau_route,
            max_frames=args.max_frames,
            fps=args.fps,
            crf=args.crf,
            device_arg=args.device,
            resume=args.resume,
            onnx_path=args.onnx_path,
            prefer_cuda_seg=args.prefer_cuda_seg,
        )
    return out


if __name__ == "__main__":
    main()
