"""Paket 25A (WF #25 Rev 2): Data steril 56 klip dev, loader lokal, audit residual pasca-block0, dan runner 4 lengan.

Aturan wajib:
- 0 edit pada berkas produksi/beku eksisting (hanya lazy import read-only saat dibutuhkan).
- Lazy import penuh untuk `torch` (`torch_on_import = False`).
- 0 statement `assert` di kode produksi (gunakan pengecekan eksplisit + raise ValueError/RuntimeError).
- CPU-only aman pada `dry_run_mock=True` (0 unduhan, 0 GPU).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------- Konstanta Publik Wajib

PLAN_DIGEST_LOCKED: str = "4fda4702cdb9f1f41ef8af3903d3fd30b0a7f962a56af3a315ac34b833f1ae91"

DEFAULT_DATA_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_DIAG_MANIFEST_REL: Path = Path("07_EVAL_RESULTS/m1_diag_anatomy_80/diagnosis_manifest_locked.csv")
DEFAULT_PRETRAINED_REL: Path = Path("06_CHECKPOINTS/pretrained/flownet.pkl")
DEFAULT_TEACHERS_DIR_REL: Path = Path("06_CHECKPOINTS/flow_teachers")
DEFAULT_PILOT_NOBG_ROOT_REL: Path = Path("05_PATCHES_V3_NOBG")
DEFAULT_RAFT_CKPT_NAME: str = "20000_raft-animerun-v2-ft_again.safetensors"
FLOW_MISS_D0_CODES: Tuple[int, ...] = (5, 6, 7)

RAFT_TEACHER_HW: Tuple[int, int] = (576, 1024)

SCALE_10_LIST: Tuple[int, ...] = (16, 8, 4, 2, 1)
PAD_FACTOR_10: int = 128

SCALE_05_LIST: Tuple[int, ...] = (32, 16, 8, 4, 2)
PAD_FACTOR_05: int = 256

TAU_ROUTE_PX: float = 130.512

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
DEV_ALL_SERIES: Tuple[str, ...] = DEV_CAL_SERIES + DEV_HOLD_SERIES

FORBIDDEN_HOLDOUT_G2_SERIES: FrozenSet[str] = frozenset(
    {
        "FATE_GROUP",
        "GOD_OF_HIGH_SCHOOL",
        "VIVY",
    }
)
_VAL_TEST_EVAL_SERIES: FrozenSet[str] = frozenset(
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
FORBIDDEN_EVAL_SERIES: FrozenSet[str] = FORBIDDEN_HOLDOUT_G2_SERIES | _VAL_TEST_EVAL_SERIES

CANDIDATE_WINDOW_SPECS: Tuple[Tuple[str, int, int], ...] = (
    ("r4_s16", 4, 16),
    ("r8_s16", 8, 16),
    ("r16_s16", 16, 16),
    ("r4_s16_s32", 4, 32),
)

FORBIDDEN_PATH_TOKENS: Tuple[str, ...] = (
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

DAMAGED_LPIPS_THRESH: float = 0.35
ORACLE_PHOTO_ERR_THRESH: float = 0.12
FB_INCONSISTENT_PX_THRESH: float = 4.0
FB_INCONSISTENT_REL_THRESH: float = 0.05

_PATH_FIELD_KEYS: Tuple[str, ...] = (
    "rel_A",
    "rel_B",
    "rel_C",
    "triplet_id",
    "clip_id",
    "Series_Group_ID",
    "series",
    "path",
    "source_path",
    "clip_path",
    "alpha_path",
)
_FORBIDDEN_SEGMENT_RE = re.compile(r"(?:^|[/\\_\-])(val|test)(?:$|[/\\_\-])", re.IGNORECASE)


# --------------------------------------------------------------------------- Utilitas I/O Atomik & Numerik (NumPy-only)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_text_atomic(text: str, dest: Path) -> Path:
    dest_p = Path(dest)
    dest_p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=dest_p.suffix, dir=str(dest_p.parent))
    tmp_p = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
        os.replace(str(tmp_p), str(dest_p))
    except Exception:
        if tmp_p.exists():
            try:
                tmp_p.unlink()
            except OSError:
                pass
        raise
    return dest_p


def _write_json_atomic(obj: Any, dest: Path) -> Path:
    return _write_text_atomic(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n", dest)


def _serialize_csv_canonical(rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(fieldnames), extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: row.get(k, "") for k in fieldnames})
    return buf.getvalue()


def _warp_image_numpy_bilinear(img_hw3: np.ndarray, flow_2hw: np.ndarray) -> np.ndarray:
    """Backward bilinear warp citra `(H, W, 3)` dengan flow `(2, H, W)` pada grid target."""
    img = np.asarray(img_hw3, dtype=np.float32)
    fl = np.asarray(flow_2hw, dtype=np.float32)
    h, w, c = img.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sx = np.clip(xx + fl[0], 0.0, float(w - 1))
    sy = np.clip(yy + fl[1], 0.0, float(h - 1))

    x0 = np.floor(sx).astype(np.int32)
    y0 = np.floor(sy).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (sx - x0)[:, :, None]
    wy = (sy - y0)[:, :, None]

    v00 = img[y0, x0]
    v01 = img[y0, x1]
    v10 = img[y1, x0]
    v11 = img[y1, x1]
    out = (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01) + wy * ((1.0 - wx) * v10 + wx * v11)
    return np.clip(out, 0.0, 1.0).astype(np.float32).reshape(h, w, c)


def _compute_fb_inconsistency_numpy(
    flow_fwd: np.ndarray,
    flow_bwd: np.ndarray,
    px_thresh: float = FB_INCONSISTENT_PX_THRESH,
    rel_thresh: float = FB_INCONSISTENT_REL_THRESH,
) -> Tuple[np.ndarray, np.ndarray]:
    """Error forward-backward `||f_fwd(x) + f_bwd(x + f_fwd(x))||_2` murni NumPy dengan cek in-bounds ketat."""
    _, h, w = flow_fwd.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    tx = xx + flow_fwd[0]
    ty = yy + flow_fwd[1]
    in_bounds = (tx >= 0.0) & (tx <= float(w - 1)) & (ty >= 0.0) & (ty <= float(h - 1))

    x2 = np.clip(np.rint(tx).astype(np.int32), 0, w - 1)
    y2 = np.clip(np.rint(ty).astype(np.int32), 0, h - 1)
    bwd_at_fwd = np.stack([flow_bwd[0, y2, x2], flow_bwd[1, y2, x2]], axis=0)
    fb_err_raw = np.sqrt(np.sum((flow_fwd + bwd_at_fwd) ** 2, axis=0)).astype(np.float32)
    fb_err = np.where(in_bounds, fb_err_raw, np.float32(1e6)).astype(np.float32)
    mag = np.sqrt(np.sum(flow_fwd ** 2, axis=0)).astype(np.float32)
    inconsistent = (~in_bounds) | (fb_err_raw > (float(px_thresh) + float(rel_thresh) * mag))
    return inconsistent.astype(bool), fb_err


def _forward_soft_splat_flow_and_scalar(
    src_flow: np.ndarray,
    disp_to_t: np.ndarray,
    src_conf: np.ndarray,
    src_scalar: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Forward bilinear splatting flow `[2, H, W]` dan skalar opsional `[H, W]` ke grid target `t`."""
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
    sc_acc = np.zeros((h, w), dtype=np.float32)

    fx_s = np.asarray(src_flow[0], dtype=np.float32)
    fy_s = np.asarray(src_flow[1], dtype=np.float32)
    c_s = np.clip(np.asarray(src_conf, dtype=np.float32), 0.0, 1.0)
    s_s = np.zeros((h, w), dtype=np.float32) if src_scalar is None else np.asarray(src_scalar, dtype=np.float32)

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
            if src_scalar is not None:
                np.add.at(sc_acc, (vy, vx), wt * s_s[valid])

    denom = np.maximum(w_acc, 1e-6)
    mx = np.where(w_acc > 1e-6, fx_acc / denom, 0.0).astype(np.float32)
    my = np.where(w_acc > 1e-6, fy_acc / denom, 0.0).astype(np.float32)
    var_x = np.where(w_acc > 1e-6, np.maximum(0.0, fx2_acc / denom - mx * mx), 0.0)
    var_y = np.where(w_acc > 1e-6, np.maximum(0.0, fy2_acc / denom - my * my), 0.0)
    conflict_std = np.sqrt(var_x + var_y).astype(np.float32)
    scalar_t = np.where(w_acc > 1e-6, sc_acc / denom, np.float32(0.0)).astype(np.float32)
    return np.stack([mx, my], axis=0), w_acc, conflict_std, scalar_t


def _box_blur_2d(arr: np.ndarray, radius: int) -> np.ndarray:
    """Box blur 2D murni NumPy dengan integral image (cepat di CPU)."""
    if radius <= 0:
        return np.asarray(arr, dtype=np.float32)
    a = np.asarray(arr, dtype=np.float32)
    padded = np.pad(a, ((radius, radius), (radius, radius)), mode="edge")
    cs = np.cumsum(np.cumsum(padded, axis=0), axis=1)
    cs = np.pad(cs, ((1, 0), (1, 0)), mode="constant", constant_values=0.0)
    k = 2 * radius + 1
    h, w = a.shape
    total = cs[k : k + h, k : k + w] - cs[0:h, k : k + w] - cs[k : k + h, 0:w] + cs[0:h, 0:w]
    return (total / float(k * k)).astype(np.float32)


def _mock_lpips_spatial_map(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Peta proksi perseptual multi-skala deterministik (CPU-only); pred == gt => 0.0 tepat."""
    p = np.asarray(pred, dtype=np.float32)
    g = np.asarray(gt, dtype=np.float32)
    if p.shape != g.shape:
        raise ValueError(f"Shape pred {p.shape} != gt {g.shape}")
    diff_rgb = np.mean(np.abs(p - g), axis=-1).astype(np.float32)
    if float(np.max(diff_rgb)) == 0.0:
        return np.zeros(p.shape[:2], dtype=np.float32)

    lum_p = 0.299 * p[:, :, 0] + 0.587 * p[:, :, 1] + 0.114 * p[:, :, 2]
    lum_g = 0.299 * g[:, :, 0] + 0.587 * g[:, :, 1] + 0.114 * g[:, :, 2]
    gx_p = np.diff(lum_p, axis=1, prepend=lum_p[:, :1])
    gy_p = np.diff(lum_p, axis=0, prepend=lum_p[:1, :])
    gx_g = np.diff(lum_g, axis=1, prepend=lum_g[:, :1])
    gy_g = np.diff(lum_g, axis=0, prepend=lum_g[:1, :])
    grad_diff = np.sqrt((gx_p - gx_g) ** 2 + (gy_p - gy_g) ** 2).astype(np.float32)

    raw = 1.6 * diff_rgb + 0.8 * grad_diff
    multi = 0.5 * _box_blur_2d(raw, 2) + 0.5 * _box_blur_2d(raw, 5)
    return np.maximum(multi, 0.0).astype(np.float32)


def _motion_bucket_from_px(mag_px: float) -> str:
    if mag_px < 20.0:
        return "small_<20px"
    if mag_px < 60.0:
        return "med_20_60px"
    if mag_px < 130.0:
        return "large_60_130px"
    return "extreme_>=130px"


# --------------------------------------------------------------------------- 1. Sterilitas & Split 56 Klip Dev


def _extract_row_series(row: Mapping[str, Any]) -> str:
    raw = row.get("Series_Group_ID")
    if raw is None or str(raw).strip() == "":
        raw = row.get("series")
    return str("" if raw is None else raw).strip().upper()


def assert_sterile_dev_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    strict_reject_g2: bool = True,
) -> None:
    """Tolak keras (ValueError) bila ada token Val/Test/showcase/`..` atau seri di luar DEV_ALL_SERIES."""
    if rows is None:
        raise ValueError("Daftar baris manifest tidak boleh None.")
    allowed_series = set(DEV_ALL_SERIES) if strict_reject_g2 else (set(DEV_ALL_SERIES) | set(FORBIDDEN_HOLDOUT_G2_SERIES))
    val_test_only = FORBIDDEN_EVAL_SERIES - FORBIDDEN_HOLDOUT_G2_SERIES

    for idx, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"Baris indeks {idx} bukan mapping valid.")
        tid = str(row.get("triplet_id", f"row_{idx}"))
        series = _extract_row_series(row)
        if not series:
            raise ValueError(f"Baris {tid!r} tidak memiliki Series_Group_ID.")

        if series in val_test_only:
            raise ValueError(f"Kebocoran seri Val/Test terdeteksi pada baris {tid!r}: {series!r}")
        if series in FORBIDDEN_HOLDOUT_G2_SERIES and strict_reject_g2:
            raise ValueError(
                f"Kebocoran seri Holdout G2 terlarang terdeteksi pada baris {tid!r}: {series!r} "
                f"(strict_reject_g2=True)"
            )
        if series not in allowed_series:
            raise ValueError(f"Seri asing di luar DEV_ALL_SERIES pada baris {tid!r}: {series!r}")

        # Cek path traversal & token terlarang di seluruh kolom identitas/path
        for key in _PATH_FIELD_KEYS:
            if key not in row or row[key] is None:
                continue
            val = str(row[key]).strip()
            if not val:
                continue
            low = val.lower()
            if ".." in val:
                raise ValueError(f"Path traversal '..' terlarang pada baris {tid!r} kolom {key!r}: {val!r}")
            for tok in FORBIDDEN_PATH_TOKENS:
                if tok in low:
                    raise ValueError(
                        f"Token terlarang {tok!r} terdeteksi pada baris {tid!r} kolom {key!r}: {val!r}"
                    )
            if _FORBIDDEN_SEGMENT_RE.search(val):
                raise ValueError(
                    f"Token Val/Test terlarang terdeteksi pada baris {tid!r} kolom {key!r}: {val!r}"
                )

        # Cek seluruh nilai string lain untuk traversal `..` atau token jalur eksplisit
        for k, v in row.items():
            if v is None or k in _PATH_FIELD_KEYS:
                continue
            sv = str(v)
            low = sv.lower()
            if ".." in sv:
                raise ValueError(f"Path traversal '..' terlarang pada baris {tid!r} kolom {k!r}: {sv!r}")
            for tok in FORBIDDEN_PATH_TOKENS:
                if tok in low:
                    raise ValueError(
                        f"Token terlarang {tok!r} terdeteksi pada baris {tid!r} kolom {k!r}: {sv!r}"
                    )


def load_dev56_and_locked_splits(
    manifest_csv: Path,
    out_dir: Optional[Path] = None,
    *,
    filter_out_g2_from_source: bool = True,
    allow_custom_counts: bool = False,
) -> Dict[str, Any]:
    """Muat manifest sumber, buang 24 klip holdout G2 secara eksklusif, dan kunci split cal32 vs hold24."""
    csv_path = Path(manifest_csv)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Manifest sumber tidak ditemukan: {csv_path}")

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        raw_rows = [dict(r) for r in reader]

    if not raw_rows:
        raise ValueError(f"Manifest sumber kosong: {csv_path}")

    # Validasi awal: tolak segera seri Val/Test/asing dan token path terlarang.
    # Jika filter_out_g2_from_source=False, keberadaan G2 langsung raise ValueError.
    assert_sterile_dev_rows(raw_rows, strict_reject_g2=(not filter_out_g2_from_source))

    excluded_g2_series_set = set()
    excluded_g2_count = 0
    dev_rows: List[Dict[str, str]] = []
    cal32: List[Dict[str, str]] = []
    hold24: List[Dict[str, str]] = []
    series_counts: Dict[str, int] = {}

    for row in raw_rows:
        series = _extract_row_series(row)
        if series in FORBIDDEN_HOLDOUT_G2_SERIES:
            excluded_g2_count += 1
            excluded_g2_series_set.add(series)
            continue

        row_copy: Dict[str, str] = {str(k): ("" if v is None else str(v)) for k, v in row.items()}
        if series in DEV_CAL_SERIES:
            row_copy["dev_split"] = "cal32"
            cal32.append(row_copy)
        elif series in DEV_HOLD_SERIES:
            row_copy["dev_split"] = "hold24"
            hold24.append(row_copy)
        else:
            raise ValueError(f"Seri di luar DEV_CAL_SERIES/DEV_HOLD_SERIES: {series!r}")

        dev_rows.append(row_copy)
        series_counts[series] = series_counts.get(series, 0) + 1

    # Validasi sterilitas ketat pasca-filter (G2 sekarang 100% terlarang)
    assert_sterile_dev_rows(dev_rows, strict_reject_g2=True)

    # Validasi disjointness 100% antara cal32 dan hold24
    cal_tids = {r.get("triplet_id", "") for r in cal32}
    hold_tids = {r.get("triplet_id", "") for r in hold24}
    overlap_tids = cal_tids & hold_tids
    if overlap_tids:
        raise ValueError(f"Overlap triplet_id antara cal32 dan hold24: {sorted(overlap_tids)[:5]}")

    cal_series = {_extract_row_series(r) for r in cal32}
    hold_series = {_extract_row_series(r) for r in hold24}
    overlap_series = cal_series & hold_series
    if overlap_series:
        raise ValueError(f"Overlap seri antara cal32 dan hold24: {sorted(overlap_series)}")

    if not allow_custom_counts:
        if len(dev_rows) != 56:
            raise ValueError(f"Jumlah klip dev wajib tepat 56, ditemukan {len(dev_rows)}.")
        if len(cal32) != 32:
            raise ValueError(f"Jumlah klip cal32 wajib tepat 32, ditemukan {len(cal32)}.")
        if len(hold24) != 24:
            raise ValueError(f"Jumlah klip hold24 wajib tepat 24, ditemukan {len(hold24)}.")
        if cal_series != set(DEV_CAL_SERIES):
            raise ValueError(f"Seri cal32 tidak lengkap: {sorted(cal_series)} != {sorted(DEV_CAL_SERIES)}")
        if hold_series != set(DEV_HOLD_SERIES):
            raise ValueError(f"Seri hold24 tidak lengkap: {sorted(hold_series)} != {sorted(DEV_HOLD_SERIES)}")

    out_fieldnames = list(fieldnames)
    if "dev_split" not in out_fieldnames:
        out_fieldnames.append("dev_split")

    csv_text = _serialize_csv_canonical(dev_rows, out_fieldnames)
    manifest_sha256 = _sha256_bytes(csv_text.encode("utf-8"))

    manifest_path_str: Optional[str] = None
    if out_dir is not None:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        csv_dest = out_p / "dev56_locked_manifest.csv"
        sha_dest = out_p / "dev56_locked_manifest.sha256.json"
        _write_text_atomic(csv_text, csv_dest)
        sha_payload = {
            "plan_digest": PLAN_DIGEST_LOCKED,
            "source_manifest": str(csv_path),
            "manifest_file": csv_dest.name,
            "manifest_sha256": manifest_sha256,
            "total_dev56": len(dev_rows),
            "cal32_count": len(cal32),
            "hold24_count": len(hold24),
            "excluded_g2_count": excluded_g2_count,
            "excluded_g2_series": sorted(excluded_g2_series_set),
            "series_counts": dict(sorted(series_counts.items())),
            "cal32_triplet_ids": [r.get("triplet_id", "") for r in cal32],
            "hold24_triplet_ids": [r.get("triplet_id", "") for r in hold24],
        }
        _write_json_atomic(sha_payload, sha_dest)
        manifest_path_str = str(csv_dest)

    return {
        "all_dev56": dev_rows,
        "cal32": cal32,
        "hold24": hold24,
        "excluded_g2_count": int(excluded_g2_count),
        "excluded_g2_series": sorted(excluded_g2_series_set),
        "manifest_sha256": manifest_sha256,
        "manifest_path": manifest_path_str,
        "series_counts": dict(sorted(series_counts.items())),
    }


# --------------------------------------------------------------------------- 2. Builder Model Lokal & Mock CPU-Only


def _rescale_flow_2hw_numpy(flow_2hw: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    """Bilinear resize flow `(2, fh, fw)` ke `(2, th, tw)` dengan skala magnitudo `(tw/fw, th/fh)`."""
    fl = np.asarray(flow_2hw, dtype=np.float32)
    _, fh, fw = fl.shape
    th, tw = int(target_hw[0]), int(target_hw[1])
    if (fh, fw) == (th, tw):
        return fl.copy()
    sx = float(tw) / float(fw)
    sy = float(th) / float(fh)
    ys = np.linspace(0.0, float(fh - 1), th, dtype=np.float32) if th > 1 else np.zeros((1,), dtype=np.float32)
    xs = np.linspace(0.0, float(fw - 1), tw, dtype=np.float32) if tw > 1 else np.zeros((1,), dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, fh - 1)
    x1 = np.minimum(x0 + 1, fw - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    out = np.empty((2, th, tw), dtype=np.float32)
    for ch, sc in ((0, sx), (1, sy)):
        f = fl[ch]
        v00 = f[y0[:, None], x0[None, :]]
        v01 = f[y0[:, None], x1[None, :]]
        v10 = f[y1[:, None], x0[None, :]]
        v11 = f[y1[:, None], x1[None, :]]
        out[ch] = ((1.0 - wy) * ((1.0 - wx) * v00 + wx * v01) + wy * ((1.0 - wx) * v10 + wx * v11)) * sc
    return out


def _avg_pool_chw_numpy(feat_chw: np.ndarray, stride: int) -> np.ndarray:
    """Average-pooling deterministik `(C, H, W)` dengan faktor `stride` (murni NumPy)."""
    c, h, w = feat_chw.shape
    s = max(1, int(stride))
    th = max(1, h // s)
    tw = max(1, w // s)
    crop = feat_chw[:, : th * s, : tw * s]
    return crop.reshape(c, th, s, tw, s).mean(axis=(2, 4)).astype(np.float32)


def _l2_normalize_chw_numpy(feat_chw: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    f = np.asarray(feat_chw, dtype=np.float32)
    norm = np.sqrt(np.sum(f * f, axis=0, keepdims=True)).astype(np.float32)
    return np.where(norm > eps, f / np.maximum(norm, eps), 0.0).astype(np.float32)


def _mock_extract_fnet_features(img_hw3: np.ndarray) -> Dict[str, np.ndarray]:
    """Ekstraktor fitur patch/gradien multi-skala (`1/16` & `1/32`) L2-normalized CPU-only untuk `dry_run_mock`."""
    img = np.asarray(img_hw3, dtype=np.float32)
    h, w, _ = img.shape
    r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    lum = (0.299 * r + 0.587 * g + 0.114 * b).astype(np.float32)

    # Kontras warna lokal terhadap latar (penting untuk membedakan karakter anime dari flat background)
    dr = (r - _box_blur_2d(r, 8)).astype(np.float32)
    dg = (g - _box_blur_2d(g, 8)).astype(np.float32)
    db = (b - _box_blur_2d(b, 8)).astype(np.float32)

    gx = np.diff(lum, axis=1, prepend=lum[:, :1]).astype(np.float32)
    gy = np.diff(lum, axis=0, prepend=lum[:1, :]).astype(np.float32)
    gmag = np.sqrt(gx * gx + gy * gy).astype(np.float32)
    lap = (lum - _box_blur_2d(lum, 2)).astype(np.float32)

    # Deskriptor sub-kuadran di dalam sel 1/16 agar posisi & orientasi fitur unik
    gx_r = np.diff(r, axis=1, prepend=r[:, :1]).astype(np.float32)
    gy_b = np.diff(b, axis=0, prepend=b[:1, :]).astype(np.float32)
    dense = np.stack(
        [
            r - 0.5,
            g - 0.5,
            b - 0.5,
            dr * 3.0,
            dg * 3.0,
            db * 3.0,
            gx * 4.0,
            gy * 4.0,
            gmag * 4.0,
            lap * 4.0,
            gx_r * 3.0,
            gy_b * 3.0,
        ],
        axis=0,
    ).astype(np.float32)

    # Pool ke 1/8 terlebih dulu lalu avg_pool ke 1/16 dan 1/32 (selaras struktur RAFT fnet)
    s8_stride = 8 if (h >= 16 and w >= 16) else max(1, min(h, w) // 2)
    f_s8 = _l2_normalize_chw_numpy(_avg_pool_chw_numpy(dense, s8_stride))
    f_s16 = _l2_normalize_chw_numpy(_avg_pool_chw_numpy(f_s8, 2))
    f_s32 = _l2_normalize_chw_numpy(_avg_pool_chw_numpy(f_s16, 2))
    return {"s16": f_s16, "s32": f_s32}


def _make_real_raft_fnet_runner(raft_model: Any, device: Any, raft_hw: Tuple[int, int]):
    """Pakai ulang `raft_model.feature_encoder` / `.fnet` (0 ekstra VRAM) pada `raft_hw`:
    - `1/8` dari `576x1024` (`72x128` = `15 px/sel` di `1080p`) disimpan sebagai `"s16"`.
    - `1/16` dari `576x1024` (`36x64` = `30 px/sel` di `1080p`) disimpan sebagai `"s32"`.
    """
    import torch
    import torch.nn.functional as F
    from scripts.diag_rife_anime_anatomy import _pad_to_factor_tensor

    fnet_mod = getattr(raft_model, "feature_encoder", None)
    if fnet_mod is None:
        fnet_mod = getattr(raft_model, "fnet", None)
    if fnet_mod is None:
        raise RuntimeError("Model RAFT tidak memiliki atribut feature_encoder maupun fnet.")

    fh, fw = int(raft_hw[0]), int(raft_hw[1])

    @torch.inference_mode()
    def _extract(img_hw3: np.ndarray) -> Dict[str, np.ndarray]:
        img = np.asarray(img_hw3, dtype=np.float32)
        h, w, _ = img.shape
        t_img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(device) * 2.0 - 1.0
        if h > fh or w > fw:
            t_in = F.interpolate(t_img, size=(fh, fw), mode="bilinear", align_corners=False)
        else:
            t_in, _, _ = _pad_to_factor_tensor(t_img, 16, mode="replicate")
        feat_s8 = fnet_mod(t_in).float()
        feat_s8 = F.normalize(feat_s8, p=2, dim=1, eps=1e-6)
        feat_s16 = F.normalize(F.avg_pool2d(feat_s8, kernel_size=2, stride=2), p=2, dim=1, eps=1e-6)
        out_fine = feat_s8[0].detach().cpu().numpy().astype(np.float32)
        out_coarse = feat_s16[0].detach().cpu().numpy().astype(np.float32)
        del t_img, t_in, feat_s8, feat_s16
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return {"s16": out_fine, "s32": out_coarse}

    return _extract


def _mock_estimate_flow_2hw(img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
    """Estimasi flow 2-kanal deterministik cepat untuk mode `dry_run_mock` (CPU-only)."""
    a = np.asarray(img1, dtype=np.float32)
    b = np.asarray(img2, dtype=np.float32)
    h, w, _ = a.shape
    lum_a = 0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]
    lum_b = 0.299 * b[:, :, 0] + 0.587 * b[:, :, 1] + 0.114 * b[:, :, 2]

    # Estimasi translasi global via korelasi silang FFT (cepat dan deterministik)
    fa = np.fft.rfft2(lum_a - float(np.mean(lum_a)))
    fb = np.fft.rfft2(lum_b - float(np.mean(lum_b)))
    cc = np.fft.irfft2(fb * np.conj(fa), s=(h, w))
    peak = int(np.argmax(cc))
    py, px = divmod(peak, w)
    dy = float(py if py <= h // 2 else py - h)
    dx = float(px if px <= w // 2 else px - w)

    # Batasi magnitudo masuk akal terhadap dimensi mock
    max_shift = max(4.0, 0.35 * float(min(h, w)))
    dx = float(np.clip(dx, -max_shift, max_shift))
    dy = float(np.clip(dy, -max_shift, max_shift))

    # Modulasi lokal ringan mengikuti kontras objek foreground
    grad = np.abs(np.diff(lum_a, axis=1, prepend=lum_a[:, :1])) + np.abs(np.diff(lum_a, axis=0, prepend=lum_a[:1, :]))
    fg_weight = np.clip(_box_blur_2d(grad, 3) * 4.0, 0.25, 1.0).astype(np.float32)
    fx = (dx * fg_weight).astype(np.float32)
    fy = (dy * fg_weight).astype(np.float32)
    return np.stack([fx, fy], axis=0).astype(np.float32)


def _make_mock_rife_runner(scale_list: Sequence[int]) -> Callable[..., Dict[str, np.ndarray]]:
    is_s05 = tuple(int(s) for s in scale_list) == SCALE_05_LIST

    def _run(
        img_a: np.ndarray,
        img_c: np.ndarray,
        timestep: Any = 0.5,
        flow_upsample_mode: str = "bilinear",
        warp_sample_mode: str = "bilinear",
        external_flow: Optional[np.ndarray] = None,
        external_flow_conf: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        if flow_upsample_mode not in ("bilinear", "edge_aware"):
            raise ValueError(f"flow_upsample_mode tidak dikenal: {flow_upsample_mode!r}")
        if warp_sample_mode not in ("bilinear", "bicubic"):
            raise ValueError(f"warp_sample_mode tidak dikenal: {warp_sample_mode!r}")

        a = np.asarray(img_a, dtype=np.float32)
        c = np.asarray(img_c, dtype=np.float32)
        h, w, _ = a.shape
        tf = float(timestep) if not isinstance(timestep, np.ndarray) else float(np.mean(timestep))

        # Simulasikan flow block0 RIFE yang sedikit underestimate di gerak besar (realistis untuk uji pra-uji)
        est_ac = _mock_estimate_flow_2hw(a, c)
        est_ca = _mock_estimate_flow_2hw(c, a)
        attenuate = 0.72 if is_s05 else 0.45
        flow_b0_t0 = (-tf * est_ac * attenuate).astype(np.float32)
        flow_b0_t1 = (-(1.0 - tf) * est_ca * attenuate).astype(np.float32)
        flow_block0 = np.concatenate([flow_b0_t0, flow_b0_t1], axis=0).astype(np.float32)

        # Injeksi pasca-block0 persis seperti SpatialTimestepIFNetWrapper:
        # flow = (1 - conf) * flow_block0 + conf * external_flow
        flow = flow_block0.copy()
        if external_flow is not None:
            ef = np.asarray(external_flow, dtype=np.float32)
            if ef.shape != (4, h, w):
                raise ValueError(f"Shape external_flow {ef.shape} != (4, {h}, {w})")
            if external_flow_conf is not None:
                ec = np.clip(np.asarray(external_flow_conf, dtype=np.float32), 0.0, 1.0)
                if ec.shape != (h, w):
                    raise ValueError(f"Shape external_flow_conf {ec.shape} != ({h}, {w})")
            else:
                ec = np.ones((h, w), dtype=np.float32)
            flow = ((1.0 - ec[None, :, :]) * flow + ec[None, :, :] * ef).astype(np.float32)

        # Refinement block1..4 ringan
        w0 = _warp_image_numpy_bilinear(a, flow[:2])
        w1 = _warp_image_numpy_bilinear(c, flow[2:4])
        err_diff = np.mean(np.abs(w0 - w1), axis=-1).astype(np.float32)
        mask = np.clip(0.5 + 0.1 * (0.5 - err_diff), 0.1, 0.9).astype(np.float32)
        pred = np.clip(w0 * mask[:, :, None] + w1 * (1.0 - mask[:, :, None]), 0.0, 1.0).astype(np.float32)

        return {
            "pred": pred,
            "w0": w0,
            "w1": w1,
            "mask": mask,
            "flow": flow,
            "flow_block0": flow_block0,
        }

    return _run


def _make_real_rife_runner(flownet: Any, device: Any, scale_list: Sequence[int], pad_factor: int):
    import torch
    from scripts.diag_rife_anime_anatomy import SpatialTimestepIFNetWrapper

    wrapper = SpatialTimestepIFNetWrapper(flownet, scale_list=scale_list, pad_factor=pad_factor)

    @torch.inference_mode()
    def _run(
        img_a: np.ndarray,
        img_c: np.ndarray,
        timestep: Any = 0.5,
        flow_upsample_mode: str = "bilinear",
        warp_sample_mode: str = "bilinear",
        external_flow: Optional[np.ndarray] = None,
        external_flow_conf: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        ta = torch.from_numpy(np.asarray(img_a, dtype=np.float32)).permute(2, 0, 1).unsqueeze(0).to(device)
        tc = torch.from_numpy(np.asarray(img_c, dtype=np.float32)).permute(2, 0, 1).unsqueeze(0).to(device)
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
        flow_block0 = out["flow_list"][0][0].detach().cpu().numpy().astype(np.float32)
        return {
            "pred": out["pred"][0].permute(1, 2, 0).detach().cpu().numpy().astype(np.float32),
            "w0": out["w0"][0].permute(1, 2, 0).detach().cpu().numpy().astype(np.float32),
            "w1": out["w1"][0].permute(1, 2, 0).detach().cpu().numpy().astype(np.float32),
            "mask": out["mask"][0, 0].detach().cpu().numpy().astype(np.float32),
            "flow": out["flow"][0].detach().cpu().numpy().astype(np.float32),
            "flow_block0": flow_block0,
        }

    return _run


def build_precheck_models(
    data_root: Path = DEFAULT_DATA_ROOT,
    device: str = "cpu",
    *,
    dry_run_mock: bool = False,
    raft_hw: Tuple[int, int] = RAFT_TEACHER_HW,
) -> Dict[str, Any]:
    """Bangun bundle model lokal (read-only) atau mock CPU-only deterministik saat `dry_run_mock=True`."""
    if len(raft_hw) != 2 or int(raft_hw[0]) <= 0 or int(raft_hw[1]) <= 0:
        raise ValueError(f"raft_hw tidak valid: {raft_hw!r}")
    raft_hw_logged: Tuple[int, int] = (int(raft_hw[0]), int(raft_hw[1]))

    root_p = Path(data_root)
    pretrained_p = root_p / DEFAULT_PRETRAINED_REL
    teachers_dir = root_p / DEFAULT_TEACHERS_DIR_REL
    raft_ckpt_p = teachers_dir / DEFAULT_RAFT_CKPT_NAME

    if dry_run_mock:
        return {
            "dry_run_mock": True,
            "device": "cpu",
            "raft_hw_logged": raft_hw_logged,
            "rife_s10_fn": _make_mock_rife_runner(SCALE_10_LIST),
            "rife_s05_fn": _make_mock_rife_runner(SCALE_05_LIST),
            "raft_flow_fn": _mock_estimate_flow_2hw,
            "raft_fnet_fn": _mock_extract_fnet_features,
            "lpips_spatial_fn": _mock_lpips_spatial_map,
            "checkpoints": {
                "pretrained_flownet": str(pretrained_p),
                "raft_teacher": str(raft_ckpt_p),
                "verified_on_disk": False,
                "mode": "dry_run_mock",
            },
        }

    # Mode real: wajib lokal 100%, 0 unduhan
    if not pretrained_p.is_file():
        raise FileNotFoundError(f"Checkpoint lokal RIFE pretrained tidak ditemukan: {pretrained_p}")
    if not raft_ckpt_p.is_file():
        raise FileNotFoundError(f"Checkpoint lokal RAFT-AnimeRun tidak ditemukan: {raft_ckpt_p}")

    import torch
    from scripts.diag_rife_anime_anatomy import (
        _default_lpips_spatial_fn,
        _default_teacher_flow_factory,
        load_ifnet_checkpoint_strict,
    )

    dev = torch.device(str(device))
    flownet = load_ifnet_checkpoint_strict(pretrained_p, dev)
    rife_s10_fn = _make_real_rife_runner(flownet, dev, SCALE_10_LIST, PAD_FACTOR_10)
    rife_s05_fn = _make_real_rife_runner(flownet, dev, SCALE_05_LIST, PAD_FACTOR_05)
    raft_flow_fn, raft_refs = _default_teacher_flow_factory(teachers_dir, dev, flow_hw=raft_hw_logged)
    raft_fnet_fn = _make_real_raft_fnet_runner(raft_refs[0], dev, raft_hw=raft_hw_logged)
    lpips_spatial_fn, lpips_refs = _default_lpips_spatial_fn(dev)

    return {
        "dry_run_mock": False,
        "device": str(dev),
        "raft_hw_logged": raft_hw_logged,
        "rife_s10_fn": rife_s10_fn,
        "rife_s05_fn": rife_s05_fn,
        "raft_flow_fn": raft_flow_fn,
        "raft_fnet_fn": raft_fnet_fn,
        "lpips_spatial_fn": lpips_spatial_fn,
        "checkpoints": {
            "pretrained_flownet": str(pretrained_p),
            "raft_teacher": str(raft_ckpt_p),
            "verified_on_disk": True,
            "mode": "local_checkpoints",
        },
        "_refs": [flownet, *raft_refs, *lpips_refs],
    }


# --------------------------------------------------------------------------- 3. Audit Residual Pasca-block0 & Crop 576


def compute_post_block0_residual_and_crop576_audit(
    flow_block0: np.ndarray,
    flow_teacher_b: np.ndarray,
    valid_mask: np.ndarray,
    row: Mapping[str, Any],
    flow_ac: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Hitung distribusi galat residual posisi pasca-block0 dan persentase pasangan terpotong crop 576x576."""
    fb0 = np.asarray(flow_block0, dtype=np.float32)
    ftb = np.asarray(flow_teacher_b, dtype=np.float32)
    vm = np.asarray(valid_mask, dtype=bool)

    if fb0.ndim != 3 or fb0.shape[0] != 4:
        raise ValueError(f"flow_block0 wajib shape (4, H, W), diterima {fb0.shape}")
    if ftb.shape != fb0.shape:
        raise ValueError(f"flow_teacher_b shape {ftb.shape} != flow_block0 shape {fb0.shape}")
    _, h, w = fb0.shape
    if vm.shape != (h, w):
        raise ValueError(f"valid_mask shape {vm.shape} != ({h}, {w})")

    err_t0 = np.sqrt(np.sum((fb0[:2] - ftb[:2]) ** 2, axis=0)).astype(np.float32)
    err_t1 = np.sqrt(np.sum((fb0[2:4] - ftb[2:4]) ** 2, axis=0)).astype(np.float32)
    err_mean_pair = (0.5 * (err_t0 + err_t1)).astype(np.float32)
    rel_fb0 = (fb0[2:4] - fb0[:2]).astype(np.float32)
    rel_ftb = (ftb[2:4] - ftb[:2]).astype(np.float32)
    err_rel_ac = np.sqrt(np.sum((rel_fb0 - rel_ftb) ** 2, axis=0)).astype(np.float32)

    valid_vals = err_mean_pair[vm]
    n_valid = int(valid_vals.size)
    if n_valid > 0:
        median_v = float(np.median(valid_vals))
        p75_v = float(np.percentile(valid_vals, 75))
        p90_v = float(np.percentile(valid_vals, 90))
        p95_v = float(np.percentile(valid_vals, 95))
        mean_v = float(np.mean(valid_vals))
        t0_med = float(np.median(err_t0[vm]))
        t1_med = float(np.median(err_t1[vm]))
        rel_vals = err_rel_ac[vm]
        rel_ac_median = float(np.median(rel_vals))
        rel_ac_p75 = float(np.percentile(rel_vals, 75))
        rel_ac_p90 = float(np.percentile(rel_vals, 90))
        rel_ac_p95 = float(np.percentile(rel_vals, 95))
        rel_ac_mean = float(np.mean(rel_vals))
    else:
        median_v = float("nan")
        p75_v = float("nan")
        p90_v = float("nan")
        p95_v = float("nan")
        mean_v = float("nan")
        t0_med = float("nan")
        t1_med = float("nan")
        rel_ac_median = float("nan")
        rel_ac_p75 = float("nan")
        rel_ac_p90 = float("nan")
        rel_ac_p95 = float("nan")
        rel_ac_mean = float("nan")

    # Audit crop 576x576: persentase piksel dalam kotak crop yang korespondensinya keluar kotak crop
    raw_x0 = int(float(row.get("x0", 0) or 0))
    raw_y0 = int(float(row.get("y0", 0) or 0))
    raw_cs = int(float(row.get("crop_size", 576) or 576))

    # Skalakan koordinat kotak crop bila dimensi kanvas berbeda dari 1080p (mis. mode mock 64x64)
    if h >= raw_cs and w >= raw_cs:
        x0 = max(0, min(raw_x0, w - raw_cs))
        y0 = max(0, min(raw_y0, h - raw_cs))
        cw = min(raw_cs, w - x0)
        ch = min(raw_cs, h - y0)
    else:
        sx = float(w) / 1920.0
        sy = float(h) / 1080.0
        cw = max(8, min(w, int(round(raw_cs * sx))))
        ch = max(8, min(h, int(round(raw_cs * sy))))
        x0 = max(0, min(int(round(raw_x0 * sx)), w - cw))
        y0 = max(0, min(int(round(raw_y0 * sy)), h - ch))

    x1_lim = float(x0 + cw - 1)
    y1_lim = float(y0 + ch - 1)
    yy_c, xx_c = np.mgrid[y0 : y0 + ch, x0 : x0 + cw].astype(np.float32)

    if flow_ac is not None:
        fac = np.asarray(flow_ac, dtype=np.float32)
        if fac.shape != (2, h, w):
            raise ValueError(f"flow_ac shape {fac.shape} != (2, {h}, {w})")
        tx = xx_c + fac[0, y0 : y0 + ch, x0 : x0 + cw]
        ty = yy_c + fac[1, y0 : y0 + ch, x0 : x0 + cw]
        clipped = (tx < float(x0)) | (tx > x1_lim) | (ty < float(y0)) | (ty > y1_lim)
    else:
        tx_a = xx_c + ftb[0, y0 : y0 + ch, x0 : x0 + cw]
        ty_a = yy_c + ftb[1, y0 : y0 + ch, x0 : x0 + cw]
        tx_c = xx_c + ftb[2, y0 : y0 + ch, x0 : x0 + cw]
        ty_c = yy_c + ftb[3, y0 : y0 + ch, x0 : x0 + cw]
        out_a = (tx_a < float(x0)) | (tx_a > x1_lim) | (ty_a < float(y0)) | (ty_a > y1_lim)
        out_c = (tx_c < float(x0)) | (tx_c > x1_lim) | (ty_c < float(y0)) | (ty_c > y1_lim)
        clipped = out_a | out_c

    n_in_crop = int(clipped.size)
    n_clipped = int(np.sum(clipped))
    crop576_clip_pct = float(100.0 * n_clipped / n_in_crop) if n_in_crop > 0 else float("nan")

    return {
        "median": median_v,
        "p75": p75_v,
        "p90": p90_v,
        "p95": p95_v,
        "mean": mean_v,
        "n_valid_px": n_valid,
        "t0_median": t0_med,
        "t1_median": t1_med,
        "rel_ac_median": rel_ac_median,
        "rel_ac_p75": rel_ac_p75,
        "rel_ac_p90": rel_ac_p90,
        "rel_ac_p95": rel_ac_p95,
        "rel_ac_mean": rel_ac_mean,
        "crop576_clip_pct": crop576_clip_pct,
        "crop576_n_in_crop": n_in_crop,
        "crop576_n_clipped": n_clipped,
        "crop_box_xywh": [int(x0), int(y0), int(cw), int(ch)],
    }


# --------------------------------------------------------------------------- 4. Runner 4 Lengan & Sintesis Mock Deterministik


def _synthesize_mock_triplet(sample: Mapping[str, Any], size_hw: Tuple[int, int] = (64, 64)) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sintesis triplet anime deterministik berbasis hash `triplet_id` (cepat di CPU < 5ms)."""
    h, w = int(size_hw[0]), int(size_hw[1])
    tid = str(sample.get("triplet_id", "MOCK_TRIPLET"))
    seed_int = int(hashlib.sha256(tid.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed_int)

    # Latar datar anime dengan gradien halus
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bg_r = np.clip(0.18 + 0.15 * (xx / float(w)) + rng.uniform(-0.03, 0.03), 0.05, 0.95)
    bg_g = np.clip(0.22 + 0.12 * (yy / float(h)) + rng.uniform(-0.03, 0.03), 0.05, 0.95)
    bg_b = np.clip(0.30 + 0.10 * ((xx + yy) / float(h + w)) + rng.uniform(-0.03, 0.03), 0.05, 0.95)
    base_bg = np.stack([bg_r, bg_g, bg_b], axis=-1).astype(np.float32)

    # Karakter kotak + outline garis tipis gelap yang bergeser antara A -> B -> C
    dx = float(rng.choice([-1.0, 1.0]) * rng.integers(4, 11))
    dy = float(rng.choice([-1.0, 1.0]) * rng.integers(2, 7))
    cx0 = float(w) * 0.5 - dx * 0.5
    cy0 = float(h) * 0.5 - dy * 0.5
    rad_x = max(8.0, float(w) * 0.18)
    rad_y = max(8.0, float(h) * 0.20)
    fill_col = rng.uniform(0.55, 0.92, size=(3,)).astype(np.float32)

    def _render_frame(cx: float, cy: float) -> Tuple[np.ndarray, np.ndarray]:
        frame = base_bg.copy()
        inside = (np.abs(xx - cx) <= rad_x) & (np.abs(yy - cy) <= rad_y)
        inner = (np.abs(xx - cx) <= (rad_x - 1.5)) & (np.abs(yy - cy) <= (rad_y - 1.5))
        outline = inside & (~inner)
        frame[inner] = fill_col
        frame[outline] = np.array([0.04, 0.04, 0.06], dtype=np.float32)
        # Garis detail internal karakter
        stripe = inner & (np.abs((xx - cx) - 0.5 * (yy - cy)) <= 1.0)
        frame[stripe] = np.array([0.06, 0.06, 0.08], dtype=np.float32)
        return np.clip(frame, 0.0, 1.0).astype(np.float32), inside.astype(bool)

    img_a, _ = _render_frame(cx0, cy0)
    gt, alpha_b = _render_frame(cx0 + 0.5 * dx, cy0 + 0.5 * dy)
    img_c, _ = _render_frame(cx0 + dx, cy0 + dy)
    return img_a, gt, img_c, alpha_b


def load_real_alpha_mask_for_sample(
    data_root: Path,
    sample: Mapping[str, Any],
    canvas_hw: Tuple[int, int],
) -> Tuple[np.ndarray, bool, np.ndarray]:
    """Muat masker alpha nyata dari `05_PATCHES_V3_NOBG/_alpha` tanpa menelan error.

    Mengembalikan `(alpha_mask, has_alpha, halo_valid_region_mask)`:
    - Jika berkas alpha tidak ada (6/56 klip): `has_alpha = False`, `alpha_mask` all-False, `halo_valid_region_mask` all-False.
    - Jika berkas alpha ada (50/56 klip): `has_alpha = True`, `alpha_mask` diletakkan di `(x0, y0, crop_size)` pada kanvas `canvas_hw`,
      dan `halo_valid_region_mask` bernilai `True` HANYA di dalam kotak crop `(x0, y0, crop_size)`.
    """
    from scripts.diag_rife_anime_anatomy import (
        _load_alpha_f32,
        expected_train_alpha_path,
        place_crop_alpha_on_canvas,
    )

    h, w = int(canvas_hw[0]), int(canvas_hw[1])
    nobg_root = Path(data_root) / DEFAULT_PILOT_NOBG_ROOT_REL
    alpha_p = expected_train_alpha_path(nobg_root, sample)
    if not alpha_p.is_file():
        empty = np.zeros((h, w), dtype=bool)
        return empty, False, empty.copy()

    x0 = int(float(sample.get("x0", 0) or 0))
    y0 = int(float(sample.get("y0", 0) or 0))
    crop_size = int(float(sample.get("crop_size", 576) or 576))
    crop_a = _load_alpha_f32(alpha_p)
    full_a = place_crop_alpha_on_canvas(crop_a, (h, w), x0=x0, y0=y0, crop_size=crop_size)
    alpha_mask = (full_a >= 0.5).astype(bool)

    halo_valid_region_mask = np.zeros((h, w), dtype=bool)
    dx0, dy0 = max(0, x0), max(0, y0)
    dx1, dy1 = min(w, x0 + crop_size), min(h, y0 + crop_size)
    if dx1 > dx0 and dy1 > dy0:
        halo_valid_region_mask[dy0:dy1, dx0:dx1] = True
    return alpha_mask, True, halo_valid_region_mask


def _load_real_triplet_and_alpha(
    data_root: Path,
    sample: Mapping[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, np.ndarray]:
    from scripts.diag_rife_anime_anatomy import _default_decode_triplet_1080p

    img_a, gt, img_c = _default_decode_triplet_1080p(data_root, sample)
    h, w, _ = gt.shape
    alpha_mask, has_alpha, halo_valid_region_mask = load_real_alpha_mask_for_sample(
        data_root, sample, (h, w)
    )
    return img_a, gt, img_c, alpha_mask, has_alpha, halo_valid_region_mask


def _prepare_ac_candidate_and_signals(
    img_a: np.ndarray,
    img_c: np.ndarray,
    flow_ac: np.ndarray,
    flow_ca: np.ndarray,
    flow_block0: np.ndarray,
    flow_base_final: np.ndarray,
    t: float = 0.5,
) -> Dict[str, Any]:
    """Bangun kandidat flow global A<->C (bebas GT) beserta 6 peta sinyal untuk kalibrasi gerbang 25C."""
    inc_ac, err_ac = _compute_fb_inconsistency_numpy(flow_ac, flow_ca)
    inc_ca, err_ca = _compute_fb_inconsistency_numpy(flow_ca, flow_ac)
    conf_a = np.exp(-err_ac / max(1.0, FB_INCONSISTENT_PX_THRESH)).astype(np.float32)
    conf_c = np.exp(-err_ca / max(1.0, FB_INCONSISTENT_PX_THRESH)).astype(np.float32)
    conf_a[inc_ac] = 0.0
    conf_c[inc_ca] = 0.0

    tf = float(t)
    f_t0, w_a, std_a, fb_err_a_t = _forward_soft_splat_flow_and_scalar(-tf * flow_ac, tf * flow_ac, conf_a, err_ac)
    f_t1, w_c, std_c, fb_err_c_t = _forward_soft_splat_flow_and_scalar(
        -(1.0 - tf) * flow_ca, (1.0 - tf) * flow_ca, conf_c, err_ca
    )

    hole_conf = np.minimum(np.clip(w_a, 0.0, 1.0), np.clip(w_c, 0.0, 1.0)).astype(np.float32)
    conflict_conf = np.exp(-np.sqrt(std_a * std_a + std_c * std_c) / 2.0).astype(np.float32)
    conf_t = np.clip(hole_conf * conflict_conf, 0.0, 1.0).astype(np.float32)
    ext_flow = np.concatenate([f_t0, f_t1], axis=0).astype(np.float32)

    fb_err_t = np.maximum(fb_err_a_t, fb_err_c_t).astype(np.float32)
    w_a_ext = _warp_image_numpy_bilinear(img_a, ext_flow[:2])
    w_c_ext = _warp_image_numpy_bilinear(img_c, ext_flow[2:4])
    photo_disagree = np.mean(np.abs(w_a_ext - w_c_ext), axis=-1).astype(np.float32)

    d0 = np.sqrt(np.sum((ext_flow[:2] - flow_block0[:2]) ** 2, axis=0)).astype(np.float32)
    d1 = np.sqrt(np.sum((ext_flow[2:4] - flow_block0[2:4]) ** 2, axis=0)).astype(np.float32)
    flow_delta_vs_block0 = (0.5 * (d0 + d1)).astype(np.float32)

    w_a_base = _warp_image_numpy_bilinear(img_a, flow_base_final[:2])
    w_c_base = _warp_image_numpy_bilinear(img_c, flow_base_final[2:4])
    base_photo_err = np.mean(np.abs(w_a_base - w_c_base), axis=-1).astype(np.float32)

    return {
        "ext_flow": ext_flow,
        "conf_t": conf_t,
        "signals": {
            "fb_err": fb_err_t,
            "hole_conf": hole_conf,
            "conflict_conf": conflict_conf,
            "photo_disagree": photo_disagree,
            "flow_delta_vs_block0": flow_delta_vs_block0,
            "base_photo_err": base_photo_err,
        },
    }


def splat_block0_prior_to_ac_grids(
    flow_block0: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Proyeksikan prior perpindahan `flow_block0` dari grid waktu `t` ke grid A (`A->C`) dan grid C (`C->A`).

    - Di grid `t`, `f0 = flow_block0[:2]` menunjuk `B->A` dan `f1 = flow_block0[2:4]` menunjuk `B->C`.
    - Perpindahan `A->C` adalah `f1 - f0` yang diproyeksikan ke posisi `x + f0` di grid A,
      dan perpindahan `C->A` adalah `f0 - f1` yang diproyeksikan ke posisi `x + f1` di grid C.
    - Bobot prioritas gerak foreground (`fg_conf`) menyelesaikan tumbukan splat antara objek bergerak vs latar diam.
    - Lubang hasil splat (`w < 1e-3`) diisi fallback prior lama dan ditandai di `prior_splat_conf`.
    """
    fb0 = np.asarray(flow_block0, dtype=np.float32)
    if fb0.ndim != 3 or fb0.shape[0] != 4:
        raise ValueError(f"flow_block0 wajib shape (4, H, W), diterima {fb0.shape}")
    _, h, w = fb0.shape
    f0 = fb0[:2]
    f1 = fb0[2:4]
    raw_ac = (f1 - f0).astype(np.float32)
    raw_ca = (f0 - f1).astype(np.float32)

    if float(np.max(np.abs(fb0))) < 1e-6:
        ones = np.ones((h, w), dtype=np.float32)
        return {
            "prior_ac_grid_a": raw_ac,
            "prior_ca_grid_c": raw_ca,
            "w_ac": ones,
            "w_ca": ones.copy(),
            "prior_splat_conf": ones.copy(),
        }

    mag = np.sqrt(np.sum(raw_ac * raw_ac, axis=0)).astype(np.float32)
    max_mag = float(np.max(mag))
    if max_mag > 1.0:
        fg_conf = np.clip(0.002 + 0.998 * ((mag / max_mag) ** 2), 0.002, 1.0).astype(np.float32)
    else:
        fg_conf = np.ones((h, w), dtype=np.float32)

    splat_ac, w_ac, _, _ = _forward_soft_splat_flow_and_scalar(raw_ac, f0, fg_conf)
    splat_ca, w_ca, _, _ = _forward_soft_splat_flow_and_scalar(raw_ca, f1, fg_conf)

    hole_ac = w_ac < 1e-3
    hole_ca = w_ca < 1e-3
    prior_ac_grid_a = np.where(hole_ac[None, :, :], raw_ac, splat_ac).astype(np.float32)
    prior_ca_grid_c = np.where(hole_ca[None, :, :], raw_ca, splat_ca).astype(np.float32)
    prior_splat_conf = np.minimum(
        np.clip(w_ac / 1e-3, 0.0, 1.0),
        np.clip(w_ca / 1e-3, 0.0, 1.0),
    ).astype(np.float32)

    return {
        "prior_ac_grid_a": prior_ac_grid_a,
        "prior_ca_grid_c": prior_ca_grid_c,
        "w_ac": w_ac.astype(np.float32),
        "w_ca": w_ca.astype(np.float32),
        "prior_splat_conf": prior_splat_conf,
    }


def _build_3x3_descriptor_numpy(feat_chw: np.ndarray) -> np.ndarray:
    """Bangun deskriptor tetangga 3x3 dengan padding `replicate` (`mode='edge'`) lalu normalisasi L2 pada `9*C`."""
    f = np.asarray(feat_chw, dtype=np.float32)
    c, h, w = f.shape
    fp = np.pad(f, ((0, 0), (1, 1), (1, 1)), mode="edge")
    parts: List[np.ndarray] = []
    for ky in range(3):
        for kx in range(3):
            parts.append(fp[:, ky : ky + h, kx : kx + w])
    stacked = np.concatenate(parts, axis=0).astype(np.float32)  # (9*C, H, W)
    norm = np.sqrt(np.sum(stacked * stacked, axis=0, keepdims=True)).astype(np.float32)
    return np.where(norm > 1e-6, stacked / np.maximum(norm, 1e-6), 0.0).astype(np.float32)


def _local_window_corr_search_numpy(
    feat_src: np.ndarray,
    feat_dst: np.ndarray,
    prior_flow_f: np.ndarray,
    radius: int,
) -> np.ndarray:
    """Pencarian korespondensi lokal berjendela memakai deskriptor 3x3 L2-norm + parabola 3-titik (NumPy CPU)."""
    desc_src = _build_3x3_descriptor_numpy(feat_src)
    desc_dst = _build_3x3_descriptor_numpy(feat_dst)
    prior = np.asarray(prior_flow_f, dtype=np.float32)
    _, hf, wf = desc_src.shape
    r = int(radius)
    if r <= 0:
        raise ValueError(f"radius korelasi lokal wajib > 0, diterima {r}")

    yy, xx = np.mgrid[0:hf, 0:wf].astype(np.int32)
    base_x = np.rint(xx.astype(np.float32) + prior[0]).astype(np.int32)
    base_y = np.rint(yy.astype(np.float32) + prior[1]).astype(np.int32)

    best_score = np.full((hf, wf), -np.inf, dtype=np.float32)
    best_dx = np.zeros((hf, wf), dtype=np.int32)
    best_dy = np.zeros((hf, wf), dtype=np.int32)

    for dy in range(-r, r + 1):
        ty = base_y + dy
        inb_y = (ty >= 0) & (ty < hf)
        ty_c = np.clip(ty, 0, hf - 1)
        for dx in range(-r, r + 1):
            tx = base_x + dx
            inb = inb_y & (tx >= 0) & (tx < wf)
            if not np.any(inb):
                continue
            tx_c = np.clip(tx, 0, wf - 1)
            sim = np.sum(desc_src * desc_dst[:, ty_c, tx_c], axis=0).astype(np.float32)
            tie_pen = np.float32(1e-6 * float(dx * dx + dy * dy))
            score = np.where(inb, sim - tie_pen, np.float32(-np.inf))
            better = score > best_score
            if np.any(better):
                best_score = np.where(better, score, best_score)
                best_dx = np.where(better, np.int32(dx), best_dx)
                best_dy = np.where(better, np.int32(dy), best_dy)

    peak_x = base_x + best_dx
    peak_y = base_y + best_dy
    peak_inb = (peak_x >= 0) & (peak_x < wf) & (peak_y >= 0) & (peak_y < hf) & np.isfinite(best_score)
    px_c = np.clip(peak_x, 0, wf - 1)
    py_c = np.clip(peak_y, 0, hf - 1)

    s_0 = np.sum(desc_src * desc_dst[:, py_c, px_c], axis=0).astype(np.float32)

    # Refinement parabola 3-titik sumbu X (hanya saat puncak & tetangga kiri/kanan in-bounds)
    xm_ok = peak_inb & ((peak_x - 1) >= 0)
    xp_ok = peak_inb & ((peak_x + 1) < wf)
    s_xm = np.sum(desc_src * desc_dst[:, py_c, np.clip(peak_x - 1, 0, wf - 1)], axis=0).astype(np.float32)
    s_xp = np.sum(desc_src * desc_dst[:, py_c, np.clip(peak_x + 1, 0, wf - 1)], axis=0).astype(np.float32)
    denom_x = s_xm - 2.0 * s_0 + s_xp
    valid_sub_x = xm_ok & xp_ok & (denom_x < -1e-6)
    sub_dx = np.where(
        valid_sub_x,
        np.clip(0.5 * (s_xm - s_xp) / np.where(valid_sub_x, denom_x, -1.0), -0.5, 0.5),
        0.0,
    ).astype(np.float32)

    # Refinement parabola 3-titik sumbu Y
    ym_ok = peak_inb & ((peak_y - 1) >= 0)
    yp_ok = peak_inb & ((peak_y + 1) < hf)
    s_ym = np.sum(desc_src * desc_dst[:, np.clip(peak_y - 1, 0, hf - 1), px_c], axis=0).astype(np.float32)
    s_yp = np.sum(desc_src * desc_dst[:, np.clip(peak_y + 1, 0, hf - 1), px_c], axis=0).astype(np.float32)
    denom_y = s_ym - 2.0 * s_0 + s_yp
    valid_sub_y = ym_ok & yp_ok & (denom_y < -1e-6)
    sub_dy = np.where(
        valid_sub_y,
        np.clip(0.5 * (s_ym - s_yp) / np.where(valid_sub_y, denom_y, -1.0), -0.5, 0.5),
        0.0,
    ).astype(np.float32)

    matched_x = np.where(peak_inb, (peak_x.astype(np.float32) + sub_dx) - xx.astype(np.float32), prior[0])
    matched_y = np.where(peak_inb, (peak_y.astype(np.float32) + sub_dy) - yy.astype(np.float32), prior[1])
    return np.stack([matched_x, matched_y], axis=0).astype(np.float32)


def _local_window_corr_search_torch(
    feat_src: np.ndarray,
    feat_dst: np.ndarray,
    prior_flow_f: np.ndarray,
    radius: int,
    device: str = "cpu",
    offset_chunk_size: int = 64,
) -> np.ndarray:
    """Backend PyTorch chunked di `device` memakai deskriptor 3x3 `F.unfold`+`replicate` L2-norm (paritas NumPy)."""
    import torch
    import torch.nn.functional as F

    r = int(radius)
    if r <= 0:
        raise ValueError(f"radius korelasi lokal wajib > 0, diterima {r}")
    dev = torch.device(str(device))

    with torch.inference_mode():
        f_src = torch.from_numpy(np.asarray(feat_src, dtype=np.float32)).unsqueeze(0).to(dev)
        f_dst = torch.from_numpy(np.asarray(feat_dst, dtype=np.float32)).unsqueeze(0).to(dev)
        _, c, hf, wf = f_src.shape

        # Deskriptor 3x3: F.pad(replicate) -> F.unfold(3) -> (9*C, Hf, Wf) -> L2-norm
        # Catatan urutan kanal F.unfold: [c0_k0..c0_k8, c1_k0..c1_k8, ...] memiliki dot-product identik dengan [k0_c0..k8_cN].
        u_src = F.unfold(F.pad(f_src, (1, 1, 1, 1), mode="replicate"), kernel_size=3).view(9 * c, hf, wf)
        u_dst = F.unfold(F.pad(f_dst, (1, 1, 1, 1), mode="replicate"), kernel_size=3).view(9 * c, hf, wf)
        n_src = torch.sqrt(torch.sum(u_src * u_src, dim=0, keepdim=True))
        n_dst = torch.sqrt(torch.sum(u_dst * u_dst, dim=0, keepdim=True))
        desc_src = torch.where(n_src > 1e-6, u_src / n_src.clamp_min(1e-6), torch.zeros_like(u_src))
        desc_dst = torch.where(n_dst > 1e-6, u_dst / n_dst.clamp_min(1e-6), torch.zeros_like(u_dst))
        del f_src, f_dst, u_src, u_dst, n_src, n_dst

        prior = torch.from_numpy(np.asarray(prior_flow_f, dtype=np.float32)).to(dev)
        yy = torch.arange(hf, device=dev, dtype=torch.int64).view(hf, 1).expand(hf, wf)
        xx = torch.arange(wf, device=dev, dtype=torch.int64).view(1, wf).expand(hf, wf)
        base_x = torch.round(xx.float() + prior[0]).to(torch.int64)
        base_y = torch.round(yy.float() + prior[1]).to(torch.int64)

        best_score = torch.full((hf, wf), float("-inf"), device=dev, dtype=torch.float32)
        best_dx = torch.zeros((hf, wf), device=dev, dtype=torch.int64)
        best_dy = torch.zeros((hf, wf), device=dev, dtype=torch.int64)

        offsets = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)]
        step = max(1, int(offset_chunk_size))
        for start in range(0, len(offsets), step):
            chunk = offsets[start : start + step]
            for dy, dx in chunk:
                ty = base_y + dy
                tx = base_x + dx
                inb = (ty >= 0) & (ty < hf) & (tx >= 0) & (tx < wf)
                if not bool(inb.any()):
                    continue
                ty_c = ty.clamp(0, hf - 1)
                tx_c = tx.clamp(0, wf - 1)
                sim = torch.sum(desc_src * desc_dst[:, ty_c, tx_c], dim=0)
                tie_pen = 1e-6 * float(dx * dx + dy * dy)
                score = torch.where(inb, sim - tie_pen, torch.full_like(sim, float("-inf")))
                better = score > best_score
                if bool(better.any()):
                    best_score = torch.where(better, score, best_score)
                    best_dx = torch.where(better, torch.full_like(best_dx, dx), best_dx)
                    best_dy = torch.where(better, torch.full_like(best_dy, dy), best_dy)

        peak_x = base_x + best_dx
        peak_y = base_y + best_dy
        peak_inb = (peak_x >= 0) & (peak_x < wf) & (peak_y >= 0) & (peak_y < hf) & torch.isfinite(best_score)
        px_c = peak_x.clamp(0, wf - 1)
        py_c = peak_y.clamp(0, hf - 1)

        s_0 = torch.sum(desc_src * desc_dst[:, py_c, px_c], dim=0)

        xm_ok = peak_inb & ((peak_x - 1) >= 0)
        xp_ok = peak_inb & ((peak_x + 1) < wf)
        s_xm = torch.sum(desc_src * desc_dst[:, py_c, (peak_x - 1).clamp(0, wf - 1)], dim=0)
        s_xp = torch.sum(desc_src * desc_dst[:, py_c, (peak_x + 1).clamp(0, wf - 1)], dim=0)
        denom_x = s_xm - 2.0 * s_0 + s_xp
        valid_sub_x = xm_ok & xp_ok & (denom_x < -1e-6)
        safe_dx_den = torch.where(valid_sub_x, denom_x, torch.full_like(denom_x, -1.0))
        sub_dx = torch.where(valid_sub_x, (0.5 * (s_xm - s_xp) / safe_dx_den).clamp(-0.5, 0.5), torch.zeros_like(s_0))

        ym_ok = peak_inb & ((peak_y - 1) >= 0)
        yp_ok = peak_inb & ((peak_y + 1) < hf)
        s_ym = torch.sum(desc_src * desc_dst[:, (peak_y - 1).clamp(0, hf - 1), px_c], dim=0)
        s_yp = torch.sum(desc_src * desc_dst[:, (peak_y + 1).clamp(0, hf - 1), px_c], dim=0)
        denom_y = s_ym - 2.0 * s_0 + s_yp
        valid_sub_y = ym_ok & yp_ok & (denom_y < -1e-6)
        safe_dy_den = torch.where(valid_sub_y, denom_y, torch.full_like(denom_y, -1.0))
        sub_dy = torch.where(valid_sub_y, (0.5 * (s_ym - s_yp) / safe_dy_den).clamp(-0.5, 0.5), torch.zeros_like(s_0))

        matched_x = torch.where(peak_inb, (peak_x.float() + sub_dx) - xx.float(), prior[0])
        matched_y = torch.where(peak_inb, (peak_y.float() + sub_dy) - yy.float(), prior[1])
        out = torch.stack([matched_x, matched_y], dim=0).detach().cpu().numpy().astype(np.float32)
        del desc_src, desc_dst
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return out


def _local_window_corr_search(
    feat_src: np.ndarray,
    feat_dst: np.ndarray,
    prior_flow_f: np.ndarray,
    radius: int,
    *,
    backend: str = "numpy",
    device: str = "cpu",
) -> np.ndarray:
    """Dispatcher pencarian korelasi lokal berjendela deskriptor 3x3 (`numpy` vs `torch`)."""
    if backend == "torch":
        return _local_window_corr_search_torch(feat_src, feat_dst, prior_flow_f, radius, device=device)
    if backend == "numpy":
        return _local_window_corr_search_numpy(feat_src, feat_dst, prior_flow_f, radius)
    raise ValueError(f"backend korelasi berjendela tidak dikenal: {backend!r}")


def compute_windowed_feature_flow(
    feat_a: Mapping[str, np.ndarray],
    feat_c: Mapping[str, np.ndarray],
    flow_block0: np.ndarray,
    radius_feat: int,
    feat_stride: int,
    spec_name: str = "",
    *,
    return_meta: bool = False,
    splat_info: Optional[Mapping[str, np.ndarray]] = None,
    backend: str = "numpy",
    device: str = "cpu",
) -> Any:
    """Cari korespondensi lokal 2-arah (`A->C`, `C->A`) berjendela di sekitar prior `flow_block0` ter-splat ke grid A/C."""
    fb0 = np.asarray(flow_block0, dtype=np.float32)
    if fb0.ndim != 3 or fb0.shape[0] != 4:
        raise ValueError(f"flow_block0 wajib shape (4, H, W), diterima {fb0.shape}")
    _, h, w = fb0.shape
    r_feat = int(radius_feat)
    f_stride = int(feat_stride)
    if r_feat <= 0 or f_stride <= 0:
        raise ValueError(f"radius_feat ({r_feat}) dan feat_stride ({f_stride}) wajib > 0")

    # Splat prior flow_block0 dari grid waktu t ke grid A dan grid C (Blocker B)
    s_info = splat_block0_prior_to_ac_grids(fb0) if splat_info is None else splat_info
    prior_ac_full = s_info["prior_ac_grid_a"]
    prior_ca_full = s_info["prior_ca_grid_c"]

    fa_16 = np.asarray(feat_a["s16"], dtype=np.float32)
    fc_16 = np.asarray(feat_c["s16"], dtype=np.float32)
    hw16 = (int(fa_16.shape[1]), int(fa_16.shape[2]))
    cell_px_16 = 0.5 * (float(w) / float(hw16[1]) + float(h) / float(hw16[0]))

    target_px = float(r_feat * f_stride)
    use_pyramid_32 = (f_stride >= 32) or ("s32" in str(spec_name).lower())
    if use_pyramid_32 and ("s32" in feat_a) and ("s32" in feat_c):
        fa_32 = np.asarray(feat_a["s32"], dtype=np.float32)
        fc_32 = np.asarray(feat_c["s32"], dtype=np.float32)
        hw32 = (int(fa_32.shape[1]), int(fa_32.shape[2]))
        cell_px_32 = 0.5 * (float(w) / float(hw32[1]) + float(h) / float(hw32[0]))
        search_r_cells_32 = max(1, int(round(target_px / cell_px_32)))

        prior_ac_32 = _rescale_flow_2hw_numpy(prior_ac_full, hw32)
        prior_ca_32 = _rescale_flow_2hw_numpy(prior_ca_full, hw32)
        coarse_ac_32 = _local_window_corr_search(
            fa_32, fc_32, prior_ac_32, radius=search_r_cells_32, backend=backend, device=device
        )
        coarse_ca_32 = _local_window_corr_search(
            fc_32, fa_32, prior_ca_32, radius=search_r_cells_32, backend=backend, device=device
        )
        prior_ac_16 = _rescale_flow_2hw_numpy(coarse_ac_32, hw16)
        prior_ca_16 = _rescale_flow_2hw_numpy(coarse_ca_32, hw16)

        fine_target_px = float(r_feat * 16)
        search_r_cells_16 = max(1, int(round(fine_target_px / cell_px_16)))
        cell_px_out = cell_px_32
        search_r_cells_out = search_r_cells_32
    else:
        prior_ac_16 = _rescale_flow_2hw_numpy(prior_ac_full, hw16)
        prior_ca_16 = _rescale_flow_2hw_numpy(prior_ca_full, hw16)
        search_r_cells_16 = max(1, int(round(target_px / cell_px_16)))
        cell_px_out = cell_px_16
        search_r_cells_out = search_r_cells_16

    fine_ac_16 = _local_window_corr_search(
        fa_16, fc_16, prior_ac_16, radius=search_r_cells_16, backend=backend, device=device
    )
    fine_ca_16 = _local_window_corr_search(
        fc_16, fa_16, prior_ca_16, radius=search_r_cells_16, backend=backend, device=device
    )

    flow_ac_win = _rescale_flow_2hw_numpy(fine_ac_16, (h, w))
    flow_ca_win = _rescale_flow_2hw_numpy(fine_ca_16, (h, w))

    if return_meta:
        meta = {
            "cell_px": float(cell_px_out),
            "search_r_cells": int(search_r_cells_out),
            "effective_radius_px": float(search_r_cells_out * cell_px_out),
            "fine_cell_px": float(cell_px_16),
            "fine_search_r_cells": int(search_r_cells_16),
            "prior_splat_conf": s_info["prior_splat_conf"],
        }
        return flow_ac_win, flow_ca_win, meta
    return flow_ac_win, flow_ca_win


def _classify_d0_and_oracle_valid(
    img_a: np.ndarray,
    gt: np.ndarray,
    img_c: np.ndarray,
    damaged_mask: np.ndarray,
    flow_ba: np.ndarray,
    flow_ab: np.ndarray,
    flow_bc: np.ndarray,
    flow_cb: np.ndarray,
) -> Dict[str, Any]:
    """Hitung D0 eksklusif 8 kategori + masker validitas oracle guru RAFT pada grid B."""
    from scripts.diag_rife_anime_anatomy import (
        compute_grid_b_d0_and_tmap,
        compute_grid_b_photo_errors,
    )

    photo = compute_grid_b_photo_errors(img_a, gt, img_c, flow_ba, flow_bc)
    d0 = compute_grid_b_d0_and_tmap(
        damaged_mask=damaged_mask,
        is_hard_cut_or_held=False,
        flow_ba=flow_ba,
        flow_ab=flow_ab,
        flow_bc=flow_bc,
        flow_cb=flow_cb,
        photo_err_min=photo["photo_err_min"],
        err_ba=photo["err_ba"],
        err_bc=photo["err_bc"],
        in_bounds_a=photo["in_bounds_a"],
        in_bounds_c=photo["in_bounds_c"],
    )
    oracle_valid = (
        d0["valid_a"]
        & d0["valid_c"]
        & (photo["err_ba"] <= ORACLE_PHOTO_ERR_THRESH)
        & (photo["err_bc"] <= ORACLE_PHOTO_ERR_THRESH)
    )
    return {
        "d0_cat_map": d0["cat_map"].astype(np.uint8),
        "oracle_valid_mask": oracle_valid.astype(bool),
        "err_ba": photo["err_ba"],
        "err_bc": photo["err_bc"],
    }


def run_four_arms_on_sample(
    sample: Mapping[str, Any],
    models: Mapping[str, Any],
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    candidate_window_specs: Sequence[Tuple[str, int, int]] = CANDIDATE_WINDOW_SPECS,
    dry_run_mock: bool = False,
) -> Dict[str, Any]:
    """Jalankan baseline pre_s10 + 4 lengan (Oracle Teacher, Global, Windowed, Multiscale NoHead) pada 1 sampel."""
    assert_sterile_dev_rows([sample], strict_reject_g2=True)

    use_mock = bool(dry_run_mock or models.get("dry_run_mock", False))
    rife_s10_fn = models["rife_s10_fn"]
    rife_s05_fn = models["rife_s05_fn"]
    raft_flow_fn = models["raft_flow_fn"]
    raft_fnet_fn = models.get("raft_fnet_fn") or _mock_extract_fnet_features
    lpips_spatial_fn = models["lpips_spatial_fn"]
    raft_hw_logged = tuple(int(x) for x in models.get("raft_hw_logged", RAFT_TEACHER_HW))

    if use_mock:
        img_a, gt, img_c, alpha_mask = _synthesize_mock_triplet(sample, size_hw=(64, 64))
        has_alpha = True
        halo_valid_region_mask = np.ones(gt.shape[:2], dtype=bool)
    else:
        img_a, gt, img_c, alpha_mask, has_alpha, halo_valid_region_mask = _load_real_triplet_and_alpha(
            Path(data_root), sample
        )

    # Baseline pre_s10
    base_out = rife_s10_fn(img_a, img_c, 0.5)
    base_s10 = np.asarray(base_out["pred"], dtype=np.float32)
    flow_block0 = np.asarray(base_out["flow_block0"], dtype=np.float32)
    flow_final = np.asarray(base_out["flow"], dtype=np.float32)
    base_lpips_map = np.asarray(lpips_spatial_fn(base_s10, gt), dtype=np.float32)

    damaged_mask = (base_lpips_map >= DAMAGED_LPIPS_THRESH).astype(bool)
    clean_mask = (~damaged_mask).astype(bool)

    # Flow RAFT A<->C (bebas GT) dan flow guru B<->A, B<->C (untuk D0 & Lengan 1 Oracle Teacher)
    flow_ac = np.asarray(raft_flow_fn(img_a, img_c), dtype=np.float32)
    flow_ca = np.asarray(raft_flow_fn(img_c, img_a), dtype=np.float32)
    flow_ba = np.asarray(raft_flow_fn(gt, img_a), dtype=np.float32)
    flow_ab = np.asarray(raft_flow_fn(img_a, gt), dtype=np.float32)
    flow_bc = np.asarray(raft_flow_fn(gt, img_c), dtype=np.float32)
    flow_cb = np.asarray(raft_flow_fn(img_c, gt), dtype=np.float32)

    d0_info = _classify_d0_and_oracle_valid(
        img_a=img_a,
        gt=gt,
        img_c=img_c,
        damaged_mask=damaged_mask,
        flow_ba=flow_ba,
        flow_ab=flow_ab,
        flow_bc=flow_bc,
        flow_cb=flow_cb,
    )
    d0_cat_map = d0_info["d0_cat_map"]
    oracle_valid_mask = d0_info["oracle_valid_mask"]
    # straight_non_midpoint(5) + straight_near_midpoint_rife_miss(6) + curved_or_pose(7) (Addendum 3c)
    flow_miss_mask = np.isin(d0_cat_map, FLOW_MISS_D0_CODES).astype(bool)

    # Metrik gerak bebas-GT (p95 magnitudo flow_ac)
    ac_mag = np.sqrt(np.sum(flow_ac * flow_ac, axis=0)).astype(np.float32)
    motion_mag_px = float(np.percentile(ac_mag, 95)) if ac_mag.size > 0 else 0.0
    motion_bucket = _motion_bucket_from_px(motion_mag_px)

    # ---- Lengan 1: ORACLE_TEACHER (asym & sym, terfilter FB + galat warp ke GT)
    flow_teacher_asym = np.concatenate([flow_ba, flow_bc], axis=0).astype(np.float32)
    half_diff = (0.5 * (flow_ba - flow_bc)).astype(np.float32)
    flow_teacher_sym = np.concatenate([half_diff, -half_diff], axis=0).astype(np.float32)
    oracle_conf = oracle_valid_mask.astype(np.float32)
    oracle_valid_pct = float(100.0 * np.mean(oracle_valid_mask)) if oracle_valid_mask.size > 0 else 0.0

    arm1_asym_out = rife_s10_fn(
        img_a, img_c, 0.5, external_flow=flow_teacher_asym, external_flow_conf=oracle_conf
    )
    arm1_sym_out = rife_s10_fn(
        img_a, img_c, 0.5, external_flow=flow_teacher_sym, external_flow_conf=oracle_conf
    )
    arm1_oracle_teacher: Dict[str, Any] = {
        "asym": {
            "pred": np.asarray(arm1_asym_out["pred"], dtype=np.float32),
            "valid_px_pct": oracle_valid_pct,
        },
        "sym": {
            "pred": np.asarray(arm1_sym_out["pred"], dtype=np.float32),
            "valid_px_pct": oracle_valid_pct,
        },
        "oracle_valid_mask": oracle_valid_mask,
    }

    # ---- Lengan 2: A-C Global (bebas GT)
    global_cand = _prepare_ac_candidate_and_signals(
        img_a=img_a,
        img_c=img_c,
        flow_ac=flow_ac,
        flow_ca=flow_ca,
        flow_block0=flow_block0,
        flow_base_final=flow_final,
        t=0.5,
    )
    global_full_conf = (global_cand["signals"]["hole_conf"] > 1e-3).astype(np.float32)
    arm2_full_out = rife_s10_fn(
        img_a, img_c, 0.5, external_flow=global_cand["ext_flow"], external_flow_conf=global_full_conf
    )
    arm2_soft_out = rife_s10_fn(
        img_a, img_c, 0.5, external_flow=global_cand["ext_flow"], external_flow_conf=global_cand["conf_t"]
    )
    arm2_pred_full = np.asarray(arm2_full_out["pred"], dtype=np.float32)
    arm2_pred_soft = np.asarray(arm2_soft_out["pred"], dtype=np.float32)
    arm2_global: Dict[str, Any] = {
        "pred": arm2_pred_full,
        "pred_full_inject": arm2_pred_full,
        "pred_soft_conf": arm2_pred_soft,
        "signals": global_cand["signals"],
        "ext_flow": global_cand["ext_flow"],
        "conf_t": global_cand["conf_t"],
    }

    # ---- Lengan 3: Audit residual pasca-block0 + crop576 + korelasi lokal berjendela sungguhan (independen RAFT global)
    residual_audit = compute_post_block0_residual_and_crop576_audit(
        flow_block0=flow_block0,
        flow_teacher_b=flow_teacher_asym,
        valid_mask=oracle_valid_mask,
        row=sample,
        flow_ac=flow_ac,
    )

    feat_a = raft_fnet_fn(img_a)
    feat_c = raft_fnet_fn(img_c)
    splat_prior_info = splat_block0_prior_to_ac_grids(flow_block0)

    win_backend = "numpy" if use_mock else "torch"
    win_device = str(models.get("device", "cpu"))

    arm3_windowed: Dict[str, Dict[str, Any]] = {}
    for spec_name, radius_feat, feat_stride in candidate_window_specs:
        r_feat = int(radius_feat)
        f_stride = int(feat_stride)

        flow_ac_win, flow_ca_win, win_meta = compute_windowed_feature_flow(
            feat_a=feat_a,
            feat_c=feat_c,
            flow_block0=flow_block0,
            radius_feat=r_feat,
            feat_stride=f_stride,
            spec_name=str(spec_name),
            return_meta=True,
            splat_info=splat_prior_info,
            backend=win_backend,
            device=win_device,
        )
        win_cand = _prepare_ac_candidate_and_signals(
            img_a=img_a,
            img_c=img_c,
            flow_ac=flow_ac_win,
            flow_ca=flow_ca_win,
            flow_block0=flow_block0,
            flow_base_final=flow_final,
            t=0.5,
        )
        win_signals = dict(win_cand["signals"])
        win_signals["prior_splat_conf"] = win_meta["prior_splat_conf"]
        win_full_conf = (win_signals["hole_conf"] > 1e-3).astype(np.float32)

        win_full_out = rife_s10_fn(
            img_a, img_c, 0.5, external_flow=win_cand["ext_flow"], external_flow_conf=win_full_conf
        )
        win_soft_out = rife_s10_fn(
            img_a, img_c, 0.5, external_flow=win_cand["ext_flow"], external_flow_conf=win_cand["conf_t"]
        )
        win_pred_full = np.asarray(win_full_out["pred"], dtype=np.float32)
        win_pred_soft = np.asarray(win_soft_out["pred"], dtype=np.float32)

        arm3_windowed[str(spec_name)] = {
            "pred": win_pred_full,
            "pred_full_inject": win_pred_full,
            "pred_soft_conf": win_pred_soft,
            "signals": win_signals,
            "radius_feat": r_feat,
            "feat_stride": f_stride,
            "cell_px": float(win_meta["cell_px"]),
            "search_r_cells": int(win_meta["search_r_cells"]),
            "effective_radius_px": float(win_meta["effective_radius_px"]),
            "prior_splat_conf_role": "diagnostic_only",
        }

    # ---- Lengan 4: Multiscale NoHead (pre_s05 & pre_adaptive_nohead input-only)
    s05_out = rife_s05_fn(img_a, img_c, 0.5)
    pre_s05 = np.asarray(s05_out["pred"], dtype=np.float32)
    routed_to_s05 = bool(motion_mag_px >= TAU_ROUTE_PX)
    pre_adaptive_nohead = pre_s05 if routed_to_s05 else base_s10
    arm4_multiscale_nohead: Dict[str, Any] = {
        "pre_s05": pre_s05,
        "pre_adaptive_nohead": pre_adaptive_nohead,
        "routed_to_s05": routed_to_s05,
        "route_metric_px": float(motion_mag_px),
        "tau_route_px": float(TAU_ROUTE_PX),
    }

    series = _extract_row_series(sample)
    dev_split = str(sample.get("dev_split", "cal32" if series in DEV_CAL_SERIES else "hold24"))

    return {
        "triplet_id": str(sample.get("triplet_id", "")),
        "clip_id": str(sample.get("clip_id", "")),
        "series": series,
        "dev_split": dev_split,
        "raft_hw_logged": raft_hw_logged,
        "img_a": img_a,
        "gt": gt,
        "img_c": img_c,
        "alpha_mask": alpha_mask.astype(bool),
        "has_alpha": bool(has_alpha),
        "halo_valid_region_mask": halo_valid_region_mask.astype(bool),
        "base_s10": base_s10,
        "damaged_mask": damaged_mask,
        "flow_miss_mask": flow_miss_mask,
        "clean_mask": clean_mask,
        "d0_cat_map": d0_cat_map,
        "motion_mag_px": float(motion_mag_px),
        "motion_bucket": motion_bucket,
        "residual_audit": residual_audit,
        "arm1_oracle_teacher": arm1_oracle_teacher,
        "arm2_global": arm2_global,
        "arm3_windowed": arm3_windowed,
        "arm4_multiscale_nohead": arm4_multiscale_nohead,
    }


__all__ = [
    "PLAN_DIGEST_LOCKED",
    "DEFAULT_DATA_ROOT",
    "DEFAULT_DIAG_MANIFEST_REL",
    "DEFAULT_PRETRAINED_REL",
    "DEFAULT_TEACHERS_DIR_REL",
    "DEFAULT_PILOT_NOBG_ROOT_REL",
    "DEFAULT_RAFT_CKPT_NAME",
    "FLOW_MISS_D0_CODES",
    "RAFT_TEACHER_HW",
    "SCALE_10_LIST",
    "PAD_FACTOR_10",
    "SCALE_05_LIST",
    "PAD_FACTOR_05",
    "TAU_ROUTE_PX",
    "DEV_CAL_SERIES",
    "DEV_HOLD_SERIES",
    "DEV_ALL_SERIES",
    "FORBIDDEN_HOLDOUT_G2_SERIES",
    "FORBIDDEN_EVAL_SERIES",
    "CANDIDATE_WINDOW_SPECS",
    "assert_sterile_dev_rows",
    "load_dev56_and_locked_splits",
    "build_precheck_models",
    "compute_post_block0_residual_and_crop576_audit",
    "load_real_alpha_mask_for_sample",
    "splat_block0_prior_to_ac_grids",
    "compute_windowed_feature_flow",
    "run_four_arms_on_sample",
]
