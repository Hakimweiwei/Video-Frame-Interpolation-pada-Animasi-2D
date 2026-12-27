"""
scripts/anime_v3/train_fullframe.py — WF #31 Paket A (#427):
Ekstraksi & loader full-frame 1080p RGB uint8 lossless untuk 1.529 triplet latih WF #30/WF #31
(DEMON_SLAYER + JUJUTSU_KAISEN, 693 klip) pada direktori/manifest terpisah (`--train-fullframe-dir`)
tanpa mengubah kontrak 54 triplet `eval_frames_png` maupun menyentuh split tersegel.

Kontrak inti:
  - Pra-decode fail-closed: cocok tepat dengan `train_rows` WF #30 (1.529 ID unik, 693 klip) &
    `teacher_shards_manifest.json`, 0 overlap dev/ctrl/tersegel, tolak path keluar root,
    duplikat, salah seri/indeks/koordinat.
  - Decoder kanonik 1080p RGB uint8 (`_decode_selected_frames_bt709` via ffmpeg BT.709,
    `IMWRITE_PNG_COMPRESSION=3`), penulisan PNG & manifest atomik.
  - Verifikasi 24 irisan G1 bitwise piksel dan SHA-256 PNG kanonik (hanya membaca 24 ID latih).
  - QA spasial semua 4.587 crop A/B/C vs patch WebP (`MAE <= 1/255`), uji geser ±1 px 4 arah
    valid (`min_shift_mae > mae_0` saat `self_shift_min >= 2/255`), pencatatan patch datar,
    cek gabungan triplet & verifikasi independen bila ambigu.
  - QA temporal eksplisit `B` vs `idx_B-1` & `idx_B+1` pada patch B: tetangga lebih baik
    `> 0.25/255` ditahan; seri identik dicatat `ambiguous_repeat`; berbeda/hampir seri wajib
    diverifikasi indeks lewat decode sekuensial independen (fail-closed bila tak tuntas).
  - Loader startup verify lengkap + per-akses PNG baca tepat sekali (`raw = read_bytes`),
    SHA-256 dari `raw` yang sama lalu `cv2.imdecode` (picklable untuk Windows `num_workers>0`).
  - Invarian statis: `torch_on_import == False`, `0` AST `assert` produksi.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.anime_v3.splits_and_teacher import (  # noqa: E402
    DEFAULT_DATA_ROOT,
    DEFAULT_PATCH_ROOT_REL,
    EXPECTED_TRAIN_1529_COUNT,
    FORBIDDEN_EVAL_SERIES,
    FORBIDDEN_PATH_TOKENS,
    TRAIN_SERIES_G1_G2,
    assert_sterile_wf30_rows,
    load_and_verify_prebuilt_wf30_splits,
    verify_teacher_shards_manifest,
)

TRAIN_FULLFRAME_SCHEMA_VERSION: str = "wf31_train_fullframe_png_v1"
TRAIN_FULLFRAME_MANIFEST_FILENAME: str = "train_fullframe_manifest.json"
TRAIN_FULLFRAME_AUDIT_FILENAME: str = "train_fullframe_audit.json"

EXPECTED_TRAIN_CLIP_COUNT: int = 693
EXPECTED_FULLFRAME_HW: Tuple[int, int] = (1080, 1920)
PNG_COMPRESSION_LEVEL: int = 3

SPATIAL_MAE_MAX_01: float = 1.0 / 255.0
SELF_SHIFT_MIN_TEXTURE_01: float = 2.0 / 255.0
TEMPORAL_NEIGHBOR_MARGIN_01: float = 0.25 / 255.0

FORBIDDEN_OUT_DIR_NAMES: Tuple[str, ...] = (
    "model",
    "scripts",
    "tests",
    "02_clips_approved",
    "04_triplets",
    "05_patches_576_v3_clean",
    "06_checkpoints",
    "eval_frames_png",
    "hold24",
    "val_v3",
    "test_v3",
)

_PNG_SIGNATURE: bytes = b"\x89PNG\r\n\x1a\n"


# --------------------------------------------------------------------------- Util I/O & Validasi Path


def _read_file_bytes(path: Path) -> bytes:
    """Single-read helper untuk baca berkas sekali (titik instrumen hitung bacaan)."""
    return Path(path).read_bytes()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_png_ihdr_hw(raw: bytes, context: str = "png") -> Tuple[int, int]:
    """Baca dimensi `(H, W)` langsung dari header IHDR PNG (bytes 16..24) tanpa dekompresi penuh."""
    if len(raw) < 24 or raw[:8] != _PNG_SIGNATURE or raw[12:16] != b"IHDR":
        raise ValueError(f"Header PNG tidak valid pada {context}.")
    w, h = struct.unpack(">II", raw[16:24])
    if h <= 0 or w <= 0:
        raise ValueError(f"Dimensi IHDR PNG tidak valid ({h}, {w}) pada {context}.")
    return int(h), int(w)


def _atomic_write_bytes(dest: Path, payload: bytes) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.stem}.", suffix=dest.suffix or ".tmp", dir=str(dest.parent))
    tmp_p = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_p), str(dest))
    except Exception:
        if tmp_p.exists():
            try:
                tmp_p.unlink()
            except OSError:
                pass
        raise
    return dest


def _atomic_write_json(dest: Path, payload: Mapping[str, Any]) -> Path:
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    return _atomic_write_bytes(dest, text.encode("utf-8"))


def _encode_rgb_u8_to_canonical_png_bytes(rgb_u8: np.ndarray) -> bytes:
    """Encode RGB uint8 `(H, W, 3)` ke bytes PNG lossless kanonik (`IMWRITE_PNG_COMPRESSION=3`)."""
    arr = np.asarray(rgb_u8)
    if arr.ndim != 3 or int(arr.shape[2]) != 3 or arr.dtype != np.uint8:
        raise ValueError(
            f"Frame kanonik wajib RGB uint8 (H, W, 3), diterima shape={arr.shape}, dtype={arr.dtype}."
        )
    bgr_u8 = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr_u8, [cv2.IMWRITE_PNG_COMPRESSION, PNG_COMPRESSION_LEVEL])
    if not ok:
        raise RuntimeError("cv2.imencode('.png', ...) gagal menghasilkan bytes PNG lossless.")
    return bytes(buf.tobytes())


def _validate_relative_safe_path(rel_str: str, *, root: Path, context: str) -> Path:
    """Pastikan path relatif aman (tanpa `..`, absolut, drive, null, token terlarang) dan di dalam `root`."""
    raw = str(rel_str).strip()
    if not raw:
        raise ValueError(f"Path relatif kosong pada {context}.")
    if "\x00" in raw:
        raise ValueError(f"Null byte terlarang pada path ({context}).")
    norm = raw.replace("\\", "/")
    if norm.startswith("/") or (len(norm) >= 2 and norm[1] == ":"):
        raise ValueError(f"Path absolut ditolak pada {context}: {raw!r}")
    parts = [p for p in norm.split("/") if p]
    if (not parts) or any(p in (".", "..") for p in parts):
        raise ValueError(f"Path traversal ditolak pada {context}: {raw!r}")
    low = norm.lower()
    for tok in FORBIDDEN_PATH_TOKENS:
        if tok in low:
            raise ValueError(f"Token terlarang {tok!r} pada path ({context}): {raw!r}")

    root_res = root.resolve()
    cand_res = (root_res / Path(*parts)).resolve()
    if not cand_res.is_relative_to(root_res):
        raise ValueError(f"Path keluar dari root ({root_res}) pada {context}: {cand_res}")
    return cand_res


def _assert_safe_out_dir(
    out_dir: Path,
    *,
    data_root: Path,
    eval_frames_dir: Optional[Path] = None,
) -> Path:
    od_res = out_dir.resolve()
    root_res = data_root.resolve()
    if od_res == root_res:
        raise ValueError(f"out_dir tidak boleh sama dengan data_root: {od_res}")
    low_parts = [p.lower() for p in od_res.parts]
    for bad in FORBIDDEN_OUT_DIR_NAMES:
        if bad in low_parts:
            raise ValueError(f"out_dir mengarah ke direktori terlarang/beku ({bad}): {od_res}")
    if eval_frames_dir is not None:
        ef_res = eval_frames_dir.resolve()
        if od_res == ef_res or od_res.is_relative_to(ef_res) or ef_res.is_relative_to(od_res):
            raise ValueError(
                f"out_dir ({od_res}) tidak boleh bertumpukan dengan eval_frames_dir ({ef_res}) — kontrak 54 eval wajib utuh."
            )
    return od_res


def _parse_strict_int(val: Any, name: str) -> int:
    if isinstance(val, bool):
        raise ValueError(f"{name} tidak boleh bool: {val!r}")
    if isinstance(val, (int, np.integer)):
        return int(val)
    s = str(val).strip()
    if not s or (s[0] == "-" and not s[1:].isdigit()) or (s[0] != "-" and not s.isdigit()):
        raise ValueError(f"{name} wajib bilangan bulat, diterima: {val!r}")
    return int(s)


def _decode_webp_rgb_01(path: Path, expected_crop_size: int) -> np.ndarray:
    raw = _read_file_bytes(path)
    bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Gagal mendecode patch WebP: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if rgb.ndim != 3 or int(rgb.shape[2]) != 3:
        raise ValueError(f"Patch WebP wajib (H, W, 3), diterima {rgb.shape}: {path}")
    if int(rgb.shape[0]) != int(expected_crop_size) or int(rgb.shape[1]) != int(expected_crop_size):
        raise ValueError(
            f"Ukuran patch WebP {rgb.shape[:2]} tidak cocok crop_size={expected_crop_size}: {path}"
        )
    return rgb.astype(np.float32) / 255.0


# --------------------------------------------------------------------------- 1. Validasi Pra-Decode Fail-Closed


def validate_train_rows_pre_decode(
    train_rows: Sequence[Mapping[str, Any]],
    *,
    data_root: Path | str = DEFAULT_DATA_ROOT,
    patch_root: Optional[Path | str] = None,
    splits_dir: Optional[Path | str] = None,
    teacher_shards_dir: Optional[Path | str] = None,
    expected_hw: Tuple[int, int] = EXPECTED_FULLFRAME_HW,
    enforce_exact_counts: bool = True,
    require_patch_files_exist: bool = True,
    require_source_clips_exist: bool = False,
    forbidden_triplet_ids: Optional[Iterable[str]] = None,
    forbidden_clip_ids: Optional[Iterable[str]] = None,
    forbidden_original_paths: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Validasi seluruh kontrak sterilitas, keanggotaan, path, indeks, dan koordinat SEBELUM decode 1 frame pun."""
    root = Path(data_root)
    p_root = Path(patch_root) if patch_root is not None else (root / DEFAULT_PATCH_ROOT_REL)
    exp_h, exp_w = int(expected_hw[0]), int(expected_hw[1])
    if exp_h < 4 or exp_w < 4:
        raise ValueError(f"expected_hw tidak valid: {expected_hw}")

    if not train_rows:
        raise ValueError("train_rows kosong (fail-closed sebelum decode).")

    # Sterilitas baris: hanya DS/JJK, tolak semua seri dev/holdout & token terlarang
    assert_sterile_wf30_rows(
        train_rows,
        allowed_series=TRAIN_SERIES_G1_G2,
        forbidden_clip_ids=set(forbidden_clip_ids) if forbidden_clip_ids is not None else None,
        context="train_fullframe:pre_decode",
    )

    forb_tids: Set[str] = {str(x).strip() for x in (forbidden_triplet_ids or ()) if str(x).strip()}
    forb_cids: Set[str] = {str(x).strip() for x in (forbidden_clip_ids or ()) if str(x).strip()}
    forb_origs: Set[str] = {
        str(x).strip().replace("\\", "/").lower()
        for x in (forbidden_original_paths or ())
        if str(x).strip()
    }

    source_splits_audit_sha256: str = ""
    if splits_dir is not None:
        sd = Path(splits_dir)
        pre = load_and_verify_prebuilt_wf30_splits(
            sd,
            enforce_exact_counts=enforce_exact_counts,
            require_frame_hashes_checked=True,
            require_eval_manifests_checked=True,
        )
        audit_p = sd / "wf30_split_audit.json"
        if audit_p.is_file():
            source_splits_audit_sha256 = _sha256_file(audit_p)
        prebuilt_train_tids = {str(r["triplet_id"]).strip() for r in pre["train_rows"]}
        input_tids = {str(r.get("triplet_id", "")).strip() for r in train_rows}
        if input_tids != prebuilt_train_tids:
            missing = sorted(prebuilt_train_tids - input_tids)[:5]
            extra = sorted(input_tids - prebuilt_train_tids)[:5]
            raise ValueError(
                f"train_rows tidak cocok dengan prebuilt wf30_train_1529_manifest.csv: "
                f"missing={len(prebuilt_train_tids - input_tids)} ({missing}), extra={len(input_tids - prebuilt_train_tids)} ({extra})."
            )
        for non_train in (pre["dev_unseen_rows"], pre["ctrl_seen_rows"]):
            for nr in non_train:
                forb_tids.add(str(nr.get("triplet_id", "")).strip())
                forb_cids.add(str(nr.get("clip_id", "")).strip())
                op = str(nr.get("original_path", "")).strip().replace("\\", "/").lower()
                if op:
                    forb_origs.add(op)

    teacher_manifest_sha256: str = ""
    if teacher_shards_dir is not None:
        tsd = Path(teacher_shards_dir)
        t_mp = tsd if tsd.is_file() else (tsd / "teacher_shards_manifest.json")
        t_man = verify_teacher_shards_manifest(t_mp, shards_root=t_mp.parent, allow_dry_run_mock=False)
        teacher_manifest_sha256 = str(t_man.get("_manifest_sha256") or _sha256_file(t_mp))
        teacher_tids = set(t_man.get("triplet_index", {}).keys())
        input_tids = {str(r.get("triplet_id", "")).strip() for r in train_rows}
        if input_tids != teacher_tids:
            missing = sorted(teacher_tids - input_tids)[:5]
            extra = sorted(input_tids - teacher_tids)[:5]
            raise ValueError(
                f"train_rows tidak cocok dengan teacher_shards_manifest.json: "
                f"missing={len(teacher_tids - input_tids)} ({missing}), extra={len(input_tids - teacher_tids)} ({extra})."
            )

    seen_tids: Set[str] = set()
    seen_clips: Set[str] = set()
    seen_patch_rels: Set[str] = set()
    normalized_rows: List[Dict[str, Any]] = []

    from scripts.diag_rife_anime_anatomy import resolve_source_clip_path

    for idx_row, row in enumerate(train_rows):
        tid = str(row.get("triplet_id", "")).strip()
        cid = str(row.get("clip_id", "")).strip()
        series = str(row.get("Series_Group_ID", "")).strip().upper()
        if not tid or not cid:
            raise ValueError(f"Baris {idx_row} tidak memiliki triplet_id atau clip_id valid.")
        if tid in seen_tids:
            raise ValueError(f"Duplikat triplet_id terdeteksi sebelum decode: {tid!r}")
        if series not in TRAIN_SERIES_G1_G2 or series in FORBIDDEN_EVAL_SERIES:
            raise ValueError(f"Seri terlarang/salah pada {tid}: {series!r}")
        if tid in forb_tids:
            raise ValueError(f"Overlap triplet_id dengan dev/ctrl/tersegel: {tid!r}")
        if cid in forb_cids:
            raise ValueError(f"Overlap clip_id dengan dev/ctrl/tersegel: {cid!r} ({tid})")

        orig_path_raw = str(row.get("original_path", "")).strip()
        orig_path_norm = orig_path_raw.replace("\\", "/")
        if orig_path_norm:
            _validate_relative_safe_path(orig_path_norm, root=root, context=f"original_path:{tid}")
            if orig_path_norm.lower() in forb_origs:
                raise ValueError(f"Overlap original_path dengan dev/ctrl/tersegel pada {tid}: {orig_path_raw!r}")

        # Validasi indeks frame & step
        ia = _parse_strict_int(row.get("idx_A"), f"idx_A:{tid}")
        ib = _parse_strict_int(row.get("idx_B"), f"idx_B:{tid}")
        ic = _parse_strict_int(row.get("idx_C"), f"idx_C:{tid}")
        step = _parse_strict_int(row.get("step"), f"step:{tid}")
        if step not in (1, 2):
            raise ValueError(f"step wajib 1 atau 2 pada {tid}, diterima: {step}")
        if ia < 0 or ib < 0 or ic < 0 or (ib - ia) != step or (ic - ib) != step:
            raise ValueError(
                f"Indeks frame tidak konsisten pada {tid}: idx_A={ia}, idx_B={ib}, idx_C={ic}, step={step}."
            )

        # Validasi koordinat crop terhadap expected_hw (1080x1920)
        x0 = _parse_strict_int(row.get("x0"), f"x0:{tid}")
        y0 = _parse_strict_int(row.get("y0"), f"y0:{tid}")
        cs = _parse_strict_int(row.get("crop_size", 576), f"crop_size:{tid}")
        if cs <= 0 or x0 < 0 or y0 < 0 or (x0 + cs) > exp_w or (y0 + cs) > exp_h:
            raise ValueError(
                f"Koordinat crop tidak valid pada {tid}: x0={x0}, y0={y0}, crop_size={cs}, hw={(exp_h, exp_w)}."
            )

        # Validasi path patch WebP (rel_A/B/C) harus di dalam patch_root dan tidak duplikat lintas triplet
        patch_paths: Dict[str, Path] = {}
        patch_rels: Dict[str, str] = {}
        for lt in ("A", "B", "C"):
            rk = f"rel_{lt}"
            rval = str(row.get(rk, "")).strip()
            p_abs = _validate_relative_safe_path(rval, root=p_root, context=f"{rk}:{tid}")
            rel_key = rval.replace("\\", "/").lower()
            if rel_key in seen_patch_rels:
                raise ValueError(f"Duplikat path patch {rval!r} lintas triplet ({tid}).")
            seen_patch_rels.add(rel_key)
            if require_patch_files_exist and (not p_abs.is_file()):
                raise FileNotFoundError(f"Patch WebP tidak ditemukan sebelum decode ({tid} {lt}): {p_abs}")
            patch_paths[lt] = p_abs
            patch_rels[lt] = rval.replace("\\", "/")

        if require_source_clips_exist:
            clip_p = resolve_source_clip_path(root, row)
            clip_res = clip_p.resolve()
            if not clip_res.is_relative_to(root.resolve()):
                raise ValueError(f"Path video sumber keluar dari data_root pada {tid}: {clip_res}")
            if not clip_res.is_file():
                raise FileNotFoundError(f"Video sumber 1080p tidak ditemukan sebelum decode ({tid}): {clip_res}")

        seen_tids.add(tid)
        seen_clips.add(cid)
        normalized_rows.append(
            {
                "triplet_id": tid,
                "clip_id": cid,
                "Series_Group_ID": series,
                "original_path": orig_path_norm,
                "step": step,
                "idx_A": ia,
                "idx_B": ib,
                "idx_C": ic,
                "x0": x0,
                "y0": y0,
                "crop_size": cs,
                "patch_rel_A": patch_rels["A"],
                "patch_rel_B": patch_rels["B"],
                "patch_rel_C": patch_rels["C"],
                "patch_path_A": patch_paths["A"],
                "patch_path_B": patch_paths["B"],
                "patch_path_C": patch_paths["C"],
                "_raw_row": dict(row),
            }
        )

    if enforce_exact_counts:
        if len(seen_tids) != EXPECTED_TRAIN_1529_COUNT:
            raise ValueError(
                f"Jumlah triplet latih wajib tepat {EXPECTED_TRAIN_1529_COUNT}, ditemukan {len(seen_tids)}."
            )
        if len(seen_clips) != EXPECTED_TRAIN_CLIP_COUNT:
            raise ValueError(
                f"Jumlah klip latih unik wajib tepat {EXPECTED_TRAIN_CLIP_COUNT}, ditemukan {len(seen_clips)}."
            )

    return {
        "n_triplets": len(seen_tids),
        "n_clips": len(seen_clips),
        "expected_hw": (exp_h, exp_w),
        "source_splits_audit_sha256": source_splits_audit_sha256,
        "teacher_manifest_sha256": teacher_manifest_sha256,
        "rows": normalized_rows,
    }


# --------------------------------------------------------------------------- 2. QA Spasial, Temporal, & Irisan 24 G1


def verify_spatial_alignment_triplet(
    frames_abc_u8: Tuple[np.ndarray, np.ndarray, np.ndarray],
    webp_abc_01: Tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    x0: int,
    y0: int,
    crop_size: int,
    triplet_id: str,
    mae_max: float = SPATIAL_MAE_MAX_01,
    self_shift_thresh: float = SELF_SHIFT_MIN_TEXTURE_01,
    independent_verify_fn: Optional[Callable[[], Tuple[bool, str]]] = None,
) -> Dict[str, Any]:
    """QA spasial 3 frame (A/B/C) vs masing-masing patch WebP + geser ±1 px 4 arah + cek gabungan triplet."""
    h, w = int(frames_abc_u8[0].shape[0]), int(frames_abc_u8[0].shape[1])
    cs = int(crop_size)
    valid_dirs: List[Tuple[int, int]] = []
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nx, ny = x0 + dx, y0 + dy
        if 0 <= nx and (nx + cs) <= w and 0 <= ny and (ny + cs) <= h:
            valid_dirs.append((dx, dy))
    if not valid_dirs:
        raise ValueError(f"Tidak ada arah geser ±1 px yang valid untuk {triplet_id} (hw={(h, w)}, box={(x0, y0, cs)}).")

    per_frame: Dict[str, Dict[str, Any]] = {}
    flat_frames: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    dir_shift_maes_by_frame: Dict[Tuple[int, int], List[float]] = {d: [] for d in valid_dirs}
    dir_self_maes_by_frame: Dict[Tuple[int, int], List[float]] = {d: [] for d in valid_dirs}
    mae0_list: List[float] = []

    for lt, png_u8, webp_01 in zip(("A", "B", "C"), frames_abc_u8, webp_abc_01):
        crop_01 = png_u8[y0 : y0 + cs, x0 : x0 + cs].astype(np.float32) / 255.0
        mae_0 = float(np.mean(np.abs(crop_01 - webp_01)))
        mae0_list.append(mae_0)
        if not math.isfinite(mae_0) or mae_0 > float(mae_max):
            errors.append(
                {
                    "triplet_id": triplet_id,
                    "letter": lt,
                    "code": "spatial_mae_exceeded",
                    "message": f"MAE {lt}={mae_0:.6f} > {mae_max:.6f} ({mae_0*255.0:.3f}/255).",
                }
            )

        shift_maes: Dict[str, float] = {}
        self_maes: Dict[str, float] = {}
        for dx, dy in valid_dirs:
            sh = png_u8[y0 + dy : y0 + dy + cs, x0 + dx : x0 + dx + cs].astype(np.float32) / 255.0
            s_mae = float(np.mean(np.abs(sh - webp_01)))
            sf_mae = float(np.mean(np.abs(sh - crop_01)))
            kdir = f"{dx:+d},{dy:+d}"
            shift_maes[kdir] = s_mae
            self_maes[kdir] = sf_mae
            dir_shift_maes_by_frame[(dx, dy)].append(s_mae)
            dir_self_maes_by_frame[(dx, dy)].append(sf_mae)

        self_shift_min = float(min(self_maes.values()))
        min_shift_mae = float(min(shift_maes.values()))
        informative = self_shift_min >= float(self_shift_thresh)
        if informative:
            if not (min_shift_mae > mae_0):
                errors.append(
                    {
                        "triplet_id": triplet_id,
                        "letter": lt,
                        "code": "spatial_shift_not_worse",
                        "message": (
                            f"Geser ±1 px tidak lebih buruk pada frame bertekstur {triplet_id}_{lt}: "
                            f"mae_0={mae_0:.6f}, min_shift_mae={min_shift_mae:.6f}, self_shift_min={self_shift_min:.6f}."
                        ),
                    }
                )
        else:
            flat_frames.append(
                {
                    "triplet_id": triplet_id,
                    "letter": lt,
                    "mae_0": mae_0,
                    "self_shift_min": self_shift_min,
                    "min_shift_mae": min_shift_mae,
                }
            )

        per_frame[lt] = {
            "mae_0": mae_0,
            "self_shift_min": self_shift_min,
            "min_shift_mae": min_shift_mae,
            "informative": informative,
            "shift_ratio": (min_shift_mae / max(mae_0, 1e-12)) if mae_0 > 0.0 else float("inf"),
        }

    # Cek gabungan triplet A+B+C dan verifikasi independen bila seluruh/gabungan ambigu
    comb_mae_0 = float(sum(mae0_list) / 3.0)
    comb_min_shift_mae = float(min(sum(vs) / 3.0 for vs in dir_shift_maes_by_frame.values()))
    comb_self_shift_min = float(min(sum(vs) / 3.0 for vs in dir_self_maes_by_frame.values()))
    comb_informative = comb_self_shift_min >= float(self_shift_thresh)
    comb_shift_ok = (comb_min_shift_mae > comb_mae_0) if comb_informative else False

    ambiguous_record: Optional[Dict[str, Any]] = None
    if flat_frames:
        # Jika ada frame datar: jika gabungan informatif namun geser tidak lebih buruk -> gagal;
        # jika gabungan juga tidak informatif (mis. 3 frame datar) -> wajib verifikasi independen.
        if comb_informative:
            if not comb_shift_ok:
                errors.append(
                    {
                        "triplet_id": triplet_id,
                        "letter": "ABC",
                        "code": "spatial_combined_shift_not_worse",
                        "message": (
                            f"Cek gabungan triplet {triplet_id} gagal: comb_mae_0={comb_mae_0:.6f}, "
                            f"comb_min_shift_mae={comb_min_shift_mae:.6f}."
                        ),
                    }
                )
        else:
            if independent_verify_fn is None:
                errors.append(
                    {
                        "triplet_id": triplet_id,
                        "letter": "ABC",
                        "code": "spatial_ambiguous_unverified",
                        "message": (
                            f"Triplet {triplet_id} homogen/ambigu pada seluruh A+B+C "
                            f"(comb_self_shift_min={comb_self_shift_min:.6f}) tanpa verifikasi independen."
                        ),
                    }
                )
            else:
                ok_ind, detail_ind = independent_verify_fn()
                ambiguous_record = {
                    "triplet_id": triplet_id,
                    "comb_mae_0": comb_mae_0,
                    "comb_self_shift_min": comb_self_shift_min,
                    "independent_verified": bool(ok_ind),
                    "detail": str(detail_ind),
                }
                if not ok_ind:
                    errors.append(
                        {
                            "triplet_id": triplet_id,
                            "letter": "ABC",
                            "code": "spatial_ambiguous_verify_failed",
                            "message": f"Verifikasi independen triplet ambigu {triplet_id} gagal: {detail_ind}",
                        }
                    )

    return {
        "passed": len(errors) == 0,
        "per_frame": per_frame,
        "comb_mae_0": comb_mae_0,
        "comb_self_shift_min": comb_self_shift_min,
        "comb_min_shift_mae": comb_min_shift_mae,
        "flat_frames": flat_frames,
        "ambiguous_record": ambiguous_record,
        "errors": errors,
    }


def verify_temporal_alignment_triplet(
    *,
    triplet_id: str,
    idx_b: int,
    frame_b_u8: np.ndarray,
    frame_prev_u8: Optional[np.ndarray],
    frame_next_u8: Optional[np.ndarray],
    webp_b_01: np.ndarray,
    x0: int,
    y0: int,
    crop_size: int,
    neighbor_margin: float = TEMPORAL_NEIGHBOR_MARGIN_01,
    sequential_index_verify_fn: Optional[Callable[[int, int, np.ndarray, np.ndarray], Tuple[bool, str]]] = None,
) -> Dict[str, Any]:
    """QA temporal eksplisit `B` vs `idx_B-1` & `idx_B+1` pada patch B (fail-closed pada mismatch/bukti tak tuntas)."""
    cs = int(crop_size)
    crop_b = frame_b_u8[y0 : y0 + cs, x0 : x0 + cs].astype(np.float32) / 255.0
    mae_b = float(np.mean(np.abs(crop_b - webp_b_01)))

    errors: List[Dict[str, Any]] = []
    ambiguous_repeats: List[Dict[str, Any]] = []
    near_tie_verified: List[Dict[str, Any]] = []
    neighbor_details: Dict[str, Dict[str, Any]] = {}
    max_improvement = -float("inf")

    for label, nb_idx, nb_frame in (
        ("prev", int(idx_b) - 1, frame_prev_u8),
        ("next", int(idx_b) + 1, frame_next_u8),
    ):
        if nb_frame is None:
            errors.append(
                {
                    "triplet_id": triplet_id,
                    "neighbor": label,
                    "code": "temporal_missing_neighbor",
                    "message": f"Frame tetangga {label} (idx={nb_idx}) tidak tersedia untuk {triplet_id} (bukti tak tuntas).",
                }
            )
            continue

        crop_nb = nb_frame[y0 : y0 + cs, x0 : x0 + cs].astype(np.float32) / 255.0
        mae_nb = float(np.mean(np.abs(crop_nb - webp_b_01)))
        improvement = mae_b - mae_nb  # > 0 berarti tetangga lebih dekat ke patch B
        if improvement > max_improvement:
            max_improvement = improvement

        full_identical = bool(np.array_equal(nb_frame, frame_b_u8))
        status = "clear"

        if improvement > float(neighbor_margin):
            status = "neighbor_better_fail"
            errors.append(
                {
                    "triplet_id": triplet_id,
                    "neighbor": label,
                    "code": "temporal_neighbor_better",
                    "message": (
                        f"Tetangga {label} (idx={nb_idx}) lebih cocok ke patch B daripada idx_B={idx_b} "
                        f"pada {triplet_id}: mae_b={mae_b:.6f}, mae_nb={mae_nb:.6f}, "
                        f"improvement={improvement:.6f} > {neighbor_margin:.6f} (tahan untuk investigasi)."
                    ),
                }
            )
        elif (mae_nb - mae_b) > float(neighbor_margin):
            status = "clear"
        else:
            # Seri atau hampir seri (|mae_nb - mae_b| <= margin)
            if full_identical:
                status = "ambiguous_repeat"
                ambiguous_repeats.append(
                    {
                        "triplet_id": triplet_id,
                        "neighbor": label,
                        "idx_B": int(idx_b),
                        "idx_neighbor": int(nb_idx),
                        "mae_b": mae_b,
                        "mae_nb": mae_nb,
                    }
                )
            else:
                # Frame penuh berbeda atau hampir seri -> wajib verifikasi indeks lewat decode sekuensial
                if sequential_index_verify_fn is None:
                    status = "near_tie_unverified"
                    errors.append(
                        {
                            "triplet_id": triplet_id,
                            "neighbor": label,
                            "code": "temporal_near_tie_unverified",
                            "message": (
                                f"Hampir seri non-identik pada {triplet_id} ({label} idx={nb_idx} vs idx_B={idx_b}) "
                                "tanpa verifier decode sekuensial (bukti tak tuntas)."
                            ),
                        }
                    )
                else:
                    ok_seq, detail_seq = sequential_index_verify_fn(int(idx_b), int(nb_idx), frame_b_u8, nb_frame)
                    if ok_seq:
                        status = "near_tie_seq_verified"
                        near_tie_verified.append(
                            {
                                "triplet_id": triplet_id,
                                "neighbor": label,
                                "idx_B": int(idx_b),
                                "idx_neighbor": int(nb_idx),
                                "mae_b": mae_b,
                                "mae_nb": mae_nb,
                                "detail": str(detail_seq),
                            }
                        )
                    else:
                        status = "near_tie_seq_failed"
                        errors.append(
                            {
                                "triplet_id": triplet_id,
                                "neighbor": label,
                                "code": "temporal_seq_verify_failed",
                                "message": (
                                    f"Verifikasi decode sekuensial gagal pada {triplet_id} "
                                    f"(idx_B={idx_b}, {label}={nb_idx}): {detail_seq}"
                                ),
                            }
                        )

        neighbor_details[label] = {
            "idx_neighbor": int(nb_idx),
            "mae_nb": mae_nb,
            "improvement": improvement,
            "full_identical": full_identical,
            "status": status,
        }

    return {
        "passed": len(errors) == 0,
        "mae_b": mae_b,
        "max_improvement": float(max_improvement) if math.isfinite(max_improvement) else 0.0,
        "neighbors": neighbor_details,
        "ambiguous_repeats": ambiguous_repeats,
        "near_tie_verified": near_tie_verified,
        "errors": errors,
    }


def verify_g1_eval_intersection_bitwise(
    train_dir: Path | str,
    eval_frames_dir: Path | str,
    *,
    train_manifest: Optional[Mapping[str, Any]] = None,
    expected_intersection_count: Optional[int] = None,
) -> Dict[str, Any]:
    """Bandingkan irisan G1 (`train ∩ eval_frames_png`, hanya ID latih!) bitwise piksel & SHA-256 PNG kanonik."""
    t_dir = Path(train_dir)
    e_dir = Path(eval_frames_dir)
    t_man = (
        dict(train_manifest)
        if train_manifest is not None
        else json.loads((t_dir / TRAIN_FULLFRAME_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    )
    e_man_p = e_dir / "eval_frames_manifest.json"
    if not e_man_p.is_file():
        raise FileNotFoundError(f"eval_frames_manifest.json tidak ditemukan: {e_man_p}")
    e_man = json.loads(e_man_p.read_text(encoding="utf-8"))

    t_trips = t_man.get("triplets", {})
    e_trips = e_man.get("triplets", {})
    inter_ids = sorted(set(t_trips.keys()) & set(e_trips.keys()))

    errors: List[Dict[str, Any]] = []
    if expected_intersection_count is not None and len(inter_ids) != int(expected_intersection_count):
        errors.append(
            {
                "triplet_id": "*",
                "code": "g1_intersection_count_mismatch",
                "message": (
                    f"Jumlah irisan G1 ({len(inter_ids)}) != expected ({expected_intersection_count})."
                ),
            }
        )

    exact_count = 0
    for tid in inter_ids:
        t_ent = t_trips[tid]
        e_ent = e_trips[tid]
        t_ser = str(t_ent.get("Series_Group_ID", "")).strip().upper()
        if t_ser and (t_ser not in TRAIN_SERIES_G1_G2 or t_ser in FORBIDDEN_EVAL_SERIES):
            raise ValueError(
                f"verify_g1_eval_intersection_bitwise menolak ID non-train '{tid}' (Series_Group_ID={t_ser!r})."
            )
        all_ok = True
        for lt in ("A", "B", "C"):
            t_fp = _validate_relative_safe_path(str(t_ent[f"rel_{lt}"]), root=t_dir, context=f"g1_cmp_train:{tid}:{lt}")
            e_fp = _validate_relative_safe_path(str(e_ent[f"rel_{lt}"]), root=e_dir, context=f"g1_cmp_eval:{tid}:{lt}")
            t_raw = _read_file_bytes(t_fp)
            e_raw = _read_file_bytes(e_fp)
            t_sha = _sha256_bytes(t_raw)
            e_sha = _sha256_bytes(e_raw)
            exp_e_sha = str(e_ent.get(f"sha256_{lt}", "")).strip()
            if exp_e_sha and e_sha != exp_e_sha:
                all_ok = False
                errors.append(
                    {
                        "triplet_id": tid,
                        "letter": lt,
                        "code": "eval_png_corrupt",
                        "message": f"SHA eval_frames_png mismatch pada {e_fp}: {e_sha} != {exp_e_sha}.",
                    }
                )
            t_bgr = cv2.imdecode(np.frombuffer(t_raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            e_bgr = cv2.imdecode(np.frombuffer(e_raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            if t_bgr is None or e_bgr is None or not np.array_equal(t_bgr, e_bgr):
                all_ok = False
                max_d = (
                    int(np.max(np.abs(t_bgr.astype(np.int16) - e_bgr.astype(np.int16))))
                    if (t_bgr is not None and e_bgr is not None and t_bgr.shape == e_bgr.shape)
                    else -1
                )
                errors.append(
                    {
                        "triplet_id": tid,
                        "letter": lt,
                        "code": "g1_pixel_mismatch",
                        "message": f"Piksel irisan G1 tidak identik bitwise pada {tid}_{lt} (max_diff={max_d}).",
                    }
                )
            if t_sha != e_sha:
                all_ok = False
                errors.append(
                    {
                        "triplet_id": tid,
                        "letter": lt,
                        "code": "g1_png_sha_mismatch",
                        "message": f"SHA-256 PNG kanonik irisan G1 tidak identik pada {tid}_{lt}: {t_sha} != {e_sha}.",
                    }
                )
        if all_ok:
            exact_count += 1

    return {
        "passed": len(errors) == 0,
        "n_intersection": len(inter_ids),
        "n_exact": exact_count,
        "intersection_ids": inter_ids,
        "errors": errors,
    }


# --------------------------------------------------------------------------- 3. Ekstraktor Kanonik + Audit JSON


def _canonical_decode_clip_frames_u8(
    clip_path: Path,
    frame_indices: Sequence[int],
) -> Dict[int, np.ndarray]:
    """Dekode frame terpilih (RGB uint8) dari 1 klip via decoder kanonik BT.709 `08e`."""
    lib08e = importlib.import_module("scripts.08e_run_dospem_nobg_ft_pilot")
    return lib08e._decode_selected_frames_bt709(clip_path, list(frame_indices))


def _canonical_sequential_decode_frames_u8(
    clip_path: Path,
    target_indices: Sequence[int],
) -> Dict[int, np.ndarray]:
    """
    Decode sekuensial independen dari frame 0 tanpa filter `select=` (streaming 1 frame per langkah)
    menggunakan pipeline warna BT.709 identik `08e`, lalu hanya menyimpan `target_indices` di RAM.
    """
    want = sorted({int(i) for i in target_indices})
    if not want:
        return {}
    if want[0] < 0:
        raise ValueError(f"Indeks frame negatif pada decode sekuensial: {want[0]}")
    want_set = set(want)
    max_idx = want[-1]

    lib08e = importlib.import_module("scripts.08e_run_dospem_nobg_ft_pilot")
    ff = lib08e._M08D._resolve_exe("ffmpeg")
    fp = lib08e._M08D._resolve_exe("ffprobe")
    w, h = lib08e._probe_video_wh(clip_path, fp)
    frame_bytes = int(w) * int(h) * 3

    vf = (
        "zscale=matrix=709:matrixin=709:rangein=limited:range=full:dither=error_diffusion,"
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
        str(clip_path),
        "-map",
        "0:v:0",
        "-vf",
        vf,
        "-fps_mode",
        "passthrough",
        "-frames:v",
        str(max_idx + 1),
        "-an",
        "-sn",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    out: Dict[int, np.ndarray] = {}
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    stderr_bytes = b""
    try:
        stdout = proc.stdout
        if stdout is None:
            raise RuntimeError(f"ffmpeg sequential pipe stdout tidak tersedia untuk {clip_path}")
        for idx in range(0, max_idx + 1):
            chunks: List[bytes] = []
            rem = frame_bytes
            while rem > 0:
                part = stdout.read(rem)
                if not part:
                    break
                chunks.append(part)
                rem -= len(part)
            if rem != 0:
                break
            if idx in want_set:
                raw_frame = b"".join(chunks)
                arr = np.frombuffer(raw_frame, dtype=np.uint8).reshape((int(h), int(w), 3)).copy()
                out[idx] = arr
        _, stderr_bytes = proc.communicate(timeout=180)
    except Exception:
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=10)
        except Exception:
            pass
        raise

    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg sequential decode gagal (rc={proc.returncode}) untuk {clip_path}: "
            f"{stderr_bytes.decode('utf-8', 'replace').strip()}"
        )
    if len(out) != len(want_set):
        missing = sorted(want_set - set(out.keys()))
        raise RuntimeError(
            f"Short sequential decode untuk {clip_path}: hilang indeks {missing[:5]} (target max={max_idx})."
        )
    return out


def _canonical_sequential_verify_indices(
    clip_path: Path,
    idx_b: int,
    idx_neighbor: int,
    frame_b_u8: np.ndarray,
    frame_nb_u8: np.ndarray,
    *,
    decode_clip_fn: Callable[[Path, Sequence[int]], Dict[int, np.ndarray]],
) -> Tuple[bool, str]:
    """Decode sekuensial dari frame 0 hingga max(idx_b, idx_neighbor) lalu verifikasi piksel bit-eksak."""
    hi = max(int(idx_b), int(idx_neighbor))
    seq_frames = decode_clip_fn(clip_path, sorted({int(idx_b), int(idx_neighbor)}))
    if int(idx_b) not in seq_frames or int(idx_neighbor) not in seq_frames:
        return False, f"Frame indeks {idx_b}/{idx_neighbor} tidak hadir pada decode sekuensial [0..{hi}]."
    b_ok = bool(np.array_equal(seq_frames[int(idx_b)], frame_b_u8))
    nb_ok = bool(np.array_equal(seq_frames[int(idx_neighbor)], frame_nb_u8))
    if not (b_ok and nb_ok):
        return False, f"Mismatch decode sekuensial: b_ok={b_ok}, nb_ok={nb_ok} pada idx {idx_b}/{idx_neighbor}."
    return True, f"seq_verified_0_to_{hi}"


def extract_train_fullframe_pngs(
    train_rows: Sequence[Mapping[str, Any]],
    out_dir: Path | str,
    *,
    data_root: Path | str = DEFAULT_DATA_ROOT,
    patch_root: Optional[Path | str] = None,
    splits_dir: Optional[Path | str] = None,
    teacher_shards_dir: Optional[Path | str] = None,
    eval_frames_dir: Optional[Path | str] = None,
    expected_hw: Tuple[int, int] = EXPECTED_FULLFRAME_HW,
    enforce_exact_counts: bool = True,
    expected_g1_intersection: Optional[int] = None,
    decode_clip_frames_fn: Optional[Callable[[Path, Sequence[int]], Dict[int, np.ndarray]]] = None,
    sequential_verify_clip_fn: Optional[Callable[[Path, Sequence[int]], Dict[int, np.ndarray]]] = None,
    fail_on_audit_error: bool = True,
) -> Dict[str, Any]:
    """Ekstrak 1.529 triplet full-frame 1080p RGB uint8 ke `--train-fullframe-dir` + audit penuh & manifest atomik."""
    root = Path(data_root)
    ef_dir = Path(eval_frames_dir) if eval_frames_dir is not None else None
    od = _assert_safe_out_dir(Path(out_dir), data_root=root, eval_frames_dir=ef_dir)
    od.mkdir(parents=True, exist_ok=True)

    pre = validate_train_rows_pre_decode(
        train_rows,
        data_root=root,
        patch_root=patch_root,
        splits_dir=splits_dir,
        teacher_shards_dir=teacher_shards_dir,
        expected_hw=expected_hw,
        enforce_exact_counts=enforce_exact_counts,
        require_patch_files_exist=True,
        require_source_clips_exist=(decode_clip_frames_fn is None),
    )

    exp_h, exp_w = pre["expected_hw"]
    norm_rows: List[Dict[str, Any]] = pre["rows"]
    dec_fn = _canonical_decode_clip_frames_u8 if decode_clip_frames_fn is None else decode_clip_frames_fn
    if sequential_verify_clip_fn is not None:
        seq_dec_fn = sequential_verify_clip_fn
    elif decode_clip_frames_fn is None:
        seq_dec_fn = _canonical_sequential_decode_frames_u8
    else:
        seq_dec_fn = dec_fn

    from scripts.diag_rife_anime_anatomy import resolve_source_clip_path

    # Kelompokkan berdasarkan clip_id untuk efisiensi decode sekuensial 1-pass per klip
    rows_by_clip: Dict[str, List[Dict[str, Any]]] = {}
    for nr in norm_rows:
        rows_by_clip.setdefault(nr["clip_id"], []).append(nr)

    entries: Dict[str, Dict[str, Any]] = {}
    audit_errors: List[Dict[str, Any]] = []
    spatial_flat_frames: List[Dict[str, Any]] = []
    spatial_ambiguous_triplets: List[Dict[str, Any]] = []
    temporal_ambiguous_repeats: List[Dict[str, Any]] = []
    temporal_near_tie_verified: List[Dict[str, Any]] = []
    max_spatial_mae = 0.0
    min_textured_shift_ratio = float("inf")
    max_temporal_improvement = -float("inf")
    n_temporal_clear = 0
    n_frames_checked = 0

    for cid in sorted(rows_by_clip.keys()):
        clip_rows = rows_by_clip[cid]
        clip_p = resolve_source_clip_path(root, clip_rows[0]["_raw_row"])
        needed: Set[int] = set()
        for nr in clip_rows:
            needed.add(nr["idx_A"])
            needed.add(nr["idx_B"])
            needed.add(nr["idx_C"])
            if nr["idx_B"] - 1 >= 0:
                needed.add(nr["idx_B"] - 1)
            needed.add(nr["idx_B"] + 1)

        frames_u8 = dec_fn(clip_p, sorted(needed))

        for nr in clip_rows:
            tid = nr["triplet_id"]
            ia, ib, ic = nr["idx_A"], nr["idx_B"], nr["idx_C"]
            x0, y0, cs = nr["x0"], nr["y0"], nr["crop_size"]

            if ia not in frames_u8 or ib not in frames_u8 or ic not in frames_u8:
                audit_errors.append(
                    {
                        "triplet_id": tid,
                        "code": "decode_missing_frame",
                        "message": f"Frame A/B/C ({ia},{ib},{ic}) tidak lengkap saat decode klip {cid}.",
                    }
                )
                continue

            fa_u8 = np.ascontiguousarray(frames_u8[ia], dtype=np.uint8)
            fb_u8 = np.ascontiguousarray(frames_u8[ib], dtype=np.uint8)
            fc_u8 = np.ascontiguousarray(frames_u8[ic], dtype=np.uint8)
            for lt, arr in zip(("A", "B", "C"), (fa_u8, fb_u8, fc_u8)):
                if arr.ndim != 3 or int(arr.shape[0]) != exp_h or int(arr.shape[1]) != exp_w or int(arr.shape[2]) != 3:
                    raise ValueError(
                        f"Dimensi hasil decode {tid}_{lt}={arr.shape} != expected {(exp_h, exp_w, 3)}."
                    )

            # Baca patch WebP A/B/C
            webp_a = _decode_webp_rgb_01(nr["patch_path_A"], cs)
            webp_b = _decode_webp_rgb_01(nr["patch_path_B"], cs)
            webp_c = _decode_webp_rgb_01(nr["patch_path_C"], cs)

            # QA Spasial
            def _ind_spatial_verify(
                _cp: Path = clip_p,
                _ia: int = ia,
                _ib: int = ib,
                _ic: int = ic,
                _fa: np.ndarray = fa_u8,
                _fb: np.ndarray = fb_u8,
                _fc: np.ndarray = fc_u8,
            ) -> Tuple[bool, str]:
                seq_f = seq_dec_fn(_cp, sorted({_ia, _ib, _ic}))
                ok_all = (
                    (_ia in seq_f and np.array_equal(seq_f[_ia], _fa))
                    and (_ib in seq_f and np.array_equal(seq_f[_ib], _fb))
                    and (_ic in seq_f and np.array_equal(seq_f[_ic], _fc))
                )
                return ok_all, f"seq_reverify_0_to_{_ic}" if ok_all else f"seq_reverify_mismatch_0_to_{_ic}"

            sp_res = verify_spatial_alignment_triplet(
                (fa_u8, fb_u8, fc_u8),
                (webp_a, webp_b, webp_c),
                x0=x0,
                y0=y0,
                crop_size=cs,
                triplet_id=tid,
                independent_verify_fn=_ind_spatial_verify,
            )
            n_frames_checked += 3
            for lt in ("A", "B", "C"):
                pf = sp_res["per_frame"][lt]
                if pf["mae_0"] > max_spatial_mae:
                    max_spatial_mae = float(pf["mae_0"])
                if pf["informative"] and pf["shift_ratio"] < min_textured_shift_ratio:
                    min_textured_shift_ratio = float(pf["shift_ratio"])
            spatial_flat_frames.extend(sp_res["flat_frames"])
            if sp_res["ambiguous_record"] is not None:
                spatial_ambiguous_triplets.append(sp_res["ambiguous_record"])
            audit_errors.extend(sp_res["errors"])

            # QA Temporal eksplisit B vs idx_B-1 dan idx_B+1
            f_prev = frames_u8.get(ib - 1) if (ib - 1) >= 0 else None
            f_next = frames_u8.get(ib + 1)
            f_prev_u8 = np.ascontiguousarray(f_prev, dtype=np.uint8) if f_prev is not None else None
            f_next_u8 = np.ascontiguousarray(f_next, dtype=np.uint8) if f_next is not None else None

            def _seq_verify_nb(
                _ib: int,
                _inb: int,
                _fb: np.ndarray,
                _fnb: np.ndarray,
                _cp: Path = clip_p,
            ) -> Tuple[bool, str]:
                return _canonical_sequential_verify_indices(
                    _cp, _ib, _inb, _fb, _fnb, decode_clip_fn=seq_dec_fn
                )

            tp_res = verify_temporal_alignment_triplet(
                triplet_id=tid,
                idx_b=ib,
                frame_b_u8=fb_u8,
                frame_prev_u8=f_prev_u8,
                frame_next_u8=f_next_u8,
                webp_b_01=webp_b,
                x0=x0,
                y0=y0,
                crop_size=cs,
                sequential_index_verify_fn=_seq_verify_nb,
            )
            if tp_res["max_improvement"] > max_temporal_improvement:
                max_temporal_improvement = float(tp_res["max_improvement"])
            temporal_ambiguous_repeats.extend(tp_res["ambiguous_repeats"])
            temporal_near_tie_verified.extend(tp_res["near_tie_verified"])
            audit_errors.extend(tp_res["errors"])
            if tp_res["passed"] and (not tp_res["ambiguous_repeats"]) and (not tp_res["near_tie_verified"]):
                n_temporal_clear += 1

            # Tulis PNG kanonik atomik
            per_t: Dict[str, Any] = {
                "hw": [exp_h, exp_w],
                "clip_id": cid,
                "Series_Group_ID": nr["Series_Group_ID"],
                "original_path": nr["original_path"],
                "step": int(nr["step"]),
                "idx_A": int(ia),
                "idx_B": int(ib),
                "idx_C": int(ic),
                "x0": int(x0),
                "y0": int(y0),
                "crop_size": int(cs),
                "patch_rel_A": nr["patch_rel_A"],
                "patch_rel_B": nr["patch_rel_B"],
                "patch_rel_C": nr["patch_rel_C"],
            }
            for lt, arr_u8 in zip(("A", "B", "C"), (fa_u8, fb_u8, fc_u8)):
                png_bytes = _encode_rgb_u8_to_canonical_png_bytes(arr_u8)
                fname = f"{tid}_{lt}.png"
                _atomic_write_bytes(od / fname, png_bytes)
                per_t[f"rel_{lt}"] = fname
                per_t[f"sha256_{lt}"] = _sha256_bytes(png_bytes)
                per_t[f"bytes_{lt}"] = len(png_bytes)
            entries[tid] = per_t

    manifest: Dict[str, Any] = {
        "schema_version": TRAIN_FULLFRAME_SCHEMA_VERSION,
        "n_triplets": len(entries),
        "n_clips": pre["n_clips"],
        "expected_hw": [exp_h, exp_w],
        "png_compression": PNG_COMPRESSION_LEVEL,
        "source_splits_audit_sha256": pre["source_splits_audit_sha256"],
        "teacher_manifest_sha256": pre["teacher_manifest_sha256"],
        "triplets": entries,
    }

    # Verifikasi 24 irisan G1 bitwise (piksel & SHA PNG kanonik) bila eval_frames_dir diberikan
    g1_cmp: Optional[Dict[str, Any]] = None
    if ef_dir is not None:
        g1_cmp = verify_g1_eval_intersection_bitwise(
            od,
            ef_dir,
            train_manifest=manifest,
            expected_intersection_count=expected_g1_intersection,
        )
        audit_errors.extend(g1_cmp["errors"])

    passed = len(audit_errors) == 0
    manifest_path = od / TRAIN_FULLFRAME_MANIFEST_FILENAME
    manifest_sha256 = ""
    if passed:
        _atomic_write_json(manifest_path, manifest)
        manifest_sha256 = _sha256_file(manifest_path)

    audit_report: Dict[str, Any] = {
        "schema_version": TRAIN_FULLFRAME_SCHEMA_VERSION,
        "passed": passed,
        "manifest_written": passed,
        "manifest_sha256": manifest_sha256,
        "n_triplets_expected": pre["n_triplets"],
        "n_triplets_extracted": len(entries),
        "n_clips": pre["n_clips"],
        "n_frames_checked": n_frames_checked,
        "expected_hw": [exp_h, exp_w],
        "source_splits_audit_sha256": pre["source_splits_audit_sha256"],
        "teacher_manifest_sha256": pre["teacher_manifest_sha256"],
        "max_spatial_mae_01": float(max_spatial_mae),
        "min_textured_shift_ratio": float(min_textured_shift_ratio) if math.isfinite(min_textured_shift_ratio) else None,
        "max_temporal_neighbor_improvement_01": (
            float(max_temporal_improvement) if math.isfinite(max_temporal_improvement) else None
        ),
        "n_spatial_flat_frames": len(spatial_flat_frames),
        "n_spatial_ambiguous_triplets": len(spatial_ambiguous_triplets),
        "n_temporal_clear": n_temporal_clear,
        "n_temporal_ambiguous_repeat": len(temporal_ambiguous_repeats),
        "n_temporal_near_tie_seq_verified": len(temporal_near_tie_verified),
        "g1_intersection": (
            {
                "n_intersection": g1_cmp["n_intersection"],
                "n_exact": g1_cmp["n_exact"],
                "intersection_ids": g1_cmp["intersection_ids"],
                "passed": g1_cmp["passed"],
            }
            if g1_cmp is not None
            else None
        ),
        "spatial_flat_frames": spatial_flat_frames,
        "spatial_ambiguous_triplets": spatial_ambiguous_triplets,
        "temporal_ambiguous_repeats": temporal_ambiguous_repeats,
        "temporal_near_tie_verified": temporal_near_tie_verified,
        "n_errors": len(audit_errors),
        "errors": audit_errors,
    }
    audit_path = od / TRAIN_FULLFRAME_AUDIT_FILENAME
    _atomic_write_json(audit_path, audit_report)

    if (not passed) and fail_on_audit_error:
        preview = "; ".join(f"{e.get('triplet_id')}:{e.get('code')}:{e.get('message')}" for e in audit_errors[:3])
        raise ValueError(
            f"Ekstraksi train_fullframe gagal audit ({len(audit_errors)} error; lihat {audit_path}): {preview}"
        )

    return {
        "manifest": manifest,
        "manifest_path": manifest_path if passed else None,
        "manifest_sha256": manifest_sha256,
        "audit": audit_report,
        "audit_path": audit_path,
    }


# --------------------------------------------------------------------------- 4. Verifikasi Startup & Loader Single-Read SHA-RAM


def read_verified_png_rgb_u8(
    fp: Path,
    expected_sha256: str,
    *,
    expected_hw: Optional[Tuple[int, int]] = None,
    read_bytes_fn: Optional[Callable[[Path], bytes]] = None,
) -> np.ndarray:
    """Baca berkas PNG tepat SEKALI, verifikasi SHA-256 pada bytes RAM yang sama, lalu `cv2.imdecode` ke RGB uint8."""
    exp_sha = str(expected_sha256).strip().lower()
    if len(exp_sha) != 64:
        raise ValueError(f"expected_sha256 wajib 64-hex non-kosong untuk {fp}, diterima: {expected_sha256!r}")
    reader = _read_file_bytes if read_bytes_fn is None else read_bytes_fn
    raw = reader(fp)
    got_sha = _sha256_bytes(raw)
    if got_sha != exp_sha:
        raise ValueError(f"Tamper/SHA-256 mismatch pada {fp}: got={got_sha} != expected={exp_sha}")
    bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"cv2.imdecode gagal membaca PNG terverifikasi: {fp}")
    rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)
    if expected_hw is not None:
        eh, ew = int(expected_hw[0]), int(expected_hw[1])
        if rgb.ndim != 3 or int(rgb.shape[0]) != eh or int(rgb.shape[1]) != ew or int(rgb.shape[2]) != 3:
            raise ValueError(
                f"Dimensi aktual PNG {fp}={rgb.shape} != expected_hw={(eh, ew, 3)}."
            )
    return rgb


def verify_train_fullframe_manifest(
    manifest_dir: Path | str,
    *,
    expected_rows: Optional[Sequence[Mapping[str, Any]]] = None,
    expected_hw: Optional[Tuple[int, int]] = EXPECTED_FULLFRAME_HW,
    enforce_exact_counts: bool = True,
    verify_all_sha_on_startup: bool = True,
    read_bytes_fn: Optional[Callable[[Path], bytes]] = None,
) -> Dict[str, Any]:
    """Verifikasi lengkap `train_fullframe_manifest.json` saat startup (schema, sterilitas, IHDR, & SHA-256 penuh)."""
    mdir = Path(manifest_dir)
    man_p = mdir / TRAIN_FULLFRAME_MANIFEST_FILENAME
    if not man_p.is_file():
        raise FileNotFoundError(f"Manifest train full-frame tidak ditemukan: {man_p}")

    man_bytes = _read_file_bytes(man_p)
    manifest_sha256 = _sha256_bytes(man_bytes)
    manifest = json.loads(man_bytes.decode("utf-8"))
    if not isinstance(manifest, Mapping):
        raise ValueError(f"Format {man_p} tidak valid.")
    if manifest.get("schema_version") != TRAIN_FULLFRAME_SCHEMA_VERSION:
        raise ValueError(
            f"schema_version tidak cocok pada {man_p}: got={manifest.get('schema_version')!r}, "
            f"expected={TRAIN_FULLFRAME_SCHEMA_VERSION!r}"
        )

    triplets = manifest.get("triplets")
    if not isinstance(triplets, Mapping) or not triplets:
        raise ValueError(f"Manifest {man_p} tidak memiliki entri triplets.")
    if int(manifest.get("n_triplets", -1)) != len(triplets):
        raise ValueError(
            f"n_triplets ({manifest.get('n_triplets')}) != len(triplets) ({len(triplets)}) pada {man_p}."
        )

    exp_hw_pair: Optional[Tuple[int, int]] = (
        (int(expected_hw[0]), int(expected_hw[1])) if expected_hw is not None else None
    )

    seen_clips: Set[str] = set()
    seen_rel_paths: Set[str] = set()
    reader = _read_file_bytes if read_bytes_fn is None else read_bytes_fn

    for tid, ent in triplets.items():
        if not isinstance(ent, Mapping):
            raise ValueError(f"Entri manifest bukan mapping untuk {tid!r}.")
        series = str(ent.get("Series_Group_ID", "")).strip().upper()
        if series not in TRAIN_SERIES_G1_G2 or series in FORBIDDEN_EVAL_SERIES:
            raise ValueError(f"Seri terlarang/tidak valid pada manifest train full-frame ({tid}): {series!r}")
        cid = str(ent.get("clip_id", "")).strip()
        if not cid:
            raise ValueError(f"clip_id kosong pada manifest train full-frame ({tid}).")
        seen_clips.add(cid)

        orig_p = str(ent.get("original_path", "")).strip()
        if not orig_p:
            raise ValueError(f"original_path kosong pada manifest train full-frame ({tid}).")
        _validate_relative_safe_path(orig_p, root=mdir, context=f"manifest.original_path:{tid}")
        for lt in ("A", "B", "C"):
            p_rel = str(ent.get(f"patch_rel_{lt}", "")).strip()
            if p_rel:
                _validate_relative_safe_path(p_rel, root=mdir, context=f"manifest.patch_rel_{lt}:{tid}")

        ent_hw = ent.get("hw")
        if not isinstance(ent_hw, list) or len(ent_hw) != 2:
            raise ValueError(f"hw tidak valid pada {tid}: {ent_hw!r}")
        eh, ew = int(ent_hw[0]), int(ent_hw[1])
        if exp_hw_pair is not None and (eh, ew) != exp_hw_pair:
            raise ValueError(f"hw manifest ({(eh, ew)}) != expected_hw ({exp_hw_pair}) pada {tid}.")

        # Cek indeks & koordinat
        ia = _parse_strict_int(ent.get("idx_A"), f"manifest.idx_A:{tid}")
        ib = _parse_strict_int(ent.get("idx_B"), f"manifest.idx_B:{tid}")
        ic = _parse_strict_int(ent.get("idx_C"), f"manifest.idx_C:{tid}")
        step = _parse_strict_int(ent.get("step"), f"manifest.step:{tid}")
        x0 = _parse_strict_int(ent.get("x0"), f"manifest.x0:{tid}")
        y0 = _parse_strict_int(ent.get("y0"), f"manifest.y0:{tid}")
        cs = _parse_strict_int(ent.get("crop_size"), f"manifest.crop_size:{tid}")
        if step not in (1, 2) or ia < 0 or (ib - ia) != step or (ic - ib) != step:
            raise ValueError(f"Indeks manifest tidak konsisten pada {tid}: ({ia},{ib},{ic}), step={step}.")
        if cs <= 0 or x0 < 0 or y0 < 0 or (x0 + cs) > ew or (y0 + cs) > eh:
            raise ValueError(f"Crop manifest di luar batas pada {tid}: ({x0},{y0},{cs}) vs {(eh, ew)}.")

        for lt in ("A", "B", "C"):
            rel_s = str(ent.get(f"rel_{lt}", "")).strip()
            fp = _validate_relative_safe_path(rel_s, root=mdir, context=f"manifest:{tid}:{lt}")
            rel_norm = rel_s.replace("\\", "/").lower()
            if rel_norm in seen_rel_paths:
                raise ValueError(f"Duplikat rel_{lt} path pada manifest train full-frame ({tid}): {rel_s!r}")
            seen_rel_paths.add(rel_norm)
            if not fp.is_file():
                raise FileNotFoundError(f"Berkas PNG train full-frame hilang ({tid} {lt}): {fp}")
            exp_sha = str(ent.get(f"sha256_{lt}", "")).strip().lower()
            if len(exp_sha) != 64:
                raise ValueError(f"sha256_{lt} kosong/tidak valid pada manifest ({tid}).")
            if verify_all_sha_on_startup:
                raw = reader(fp)
                got_sha = _sha256_bytes(raw)
                if got_sha != exp_sha:
                    raise ValueError(
                        f"Startup SHA-256 mismatch untuk {fp}: got={got_sha} != expected={exp_sha}."
                    )
                if f"bytes_{lt}" in ent and len(raw) != int(ent[f"bytes_{lt}"]):
                    raise ValueError(f"Startup ukuran bytes mismatch untuk {fp}: {len(raw)} != {ent[f'bytes_{lt}']}.")
                ihdr_h, ihdr_w = _parse_png_ihdr_hw(raw, context=f"{tid}_{lt}")
                if (ihdr_h, ihdr_w) != (eh, ew):
                    raise ValueError(
                        f"Startup IHDR ({(ihdr_h, ihdr_w)}) != hw manifest ({(eh, ew)}) untuk {fp}."
                    )

    if enforce_exact_counts:
        if len(triplets) != EXPECTED_TRAIN_1529_COUNT:
            raise ValueError(
                f"Manifest train full-frame wajib {EXPECTED_TRAIN_1529_COUNT} triplet, ditemukan {len(triplets)}."
            )
        if len(seen_clips) != EXPECTED_TRAIN_CLIP_COUNT:
            raise ValueError(
                f"Manifest train full-frame wajib {EXPECTED_TRAIN_CLIP_COUNT} klip, ditemukan {len(seen_clips)}."
            )

    if expected_rows is not None:
        exp_by_tid: Dict[str, Mapping[str, Any]] = {}
        for r in expected_rows:
            rtid = str(r.get("triplet_id", "")).strip()
            if rtid in exp_by_tid:
                raise ValueError(f"Duplikat triplet_id pada expected_rows: {rtid!r}")
            exp_by_tid[rtid] = r
        got_tids = set(triplets.keys())
        exp_tids = set(exp_by_tid.keys())
        if got_tids != exp_tids:
            missing = sorted(exp_tids - got_tids)[:5]
            extra = sorted(got_tids - exp_tids)[:5]
            raise ValueError(
                f"Keanggotaan manifest train full-frame tidak cocok expected_rows: "
                f"missing={len(exp_tids - got_tids)} ({missing}), extra={len(got_tids - exp_tids)} ({extra})."
            )
        for rtid, erow in exp_by_tid.items():
            ent = triplets[rtid]
            for fld in ("clip_id", "Series_Group_ID"):
                if str(ent[fld]).strip().upper() != str(erow[fld]).strip().upper():
                    raise ValueError(f"Field {fld} manifest mismatch pada {rtid}: {ent[fld]!r} != {erow[fld]!r}")
            for ifld in ("idx_A", "idx_B", "idx_C", "x0", "y0"):
                if int(ent[ifld]) != _parse_strict_int(erow[ifld], f"expected.{ifld}:{rtid}"):
                    raise ValueError(f"Field {ifld} manifest mismatch pada {rtid}: {ent[ifld]} != {erow[ifld]}")
            exp_cs = _parse_strict_int(erow.get("crop_size", 576), f"expected.crop_size:{rtid}")
            if int(ent["crop_size"]) != exp_cs:
                raise ValueError(f"Field crop_size manifest mismatch pada {rtid}: {ent['crop_size']} != {exp_cs}")
            exp_orig = str(erow.get("original_path", "")).strip().replace("\\", "/")
            got_orig = str(ent.get("original_path", "")).strip().replace("\\", "/")
            if exp_orig and got_orig != exp_orig:
                raise ValueError(
                    f"Field original_path manifest mismatch pada {rtid}: {got_orig!r} != {exp_orig!r}"
                )

    return {
        "root": mdir.resolve(),
        "manifest": dict(manifest),
        "manifest_sha256": manifest_sha256,
        "schema_version": TRAIN_FULLFRAME_SCHEMA_VERSION,
        "n_triplets": len(triplets),
        "n_clips": len(seen_clips),
    }


class TrainFullframeLoader:
    """Loader picklable untuk `--train-fullframe-dir` (startup verify penuh + single-read SHA-RAM per akses)."""

    def __init__(
        self,
        manifest_dir: Path | str,
        *,
        expected_rows: Optional[Sequence[Mapping[str, Any]]] = None,
        expected_hw: Optional[Tuple[int, int]] = EXPECTED_FULLFRAME_HW,
        enforce_exact_counts: bool = True,
        verify_on_startup: bool = True,
    ) -> None:
        info = verify_train_fullframe_manifest(
            manifest_dir,
            expected_rows=expected_rows,
            expected_hw=expected_hw,
            enforce_exact_counts=enforce_exact_counts,
            verify_all_sha_on_startup=verify_on_startup,
        )
        self.root: Path = info["root"]
        self.manifest: Dict[str, Any] = info["manifest"]
        self.manifest_sha256: str = info["manifest_sha256"]
        self.schema_version: str = info["schema_version"]
        self.expected_hw: Optional[Tuple[int, int]] = (
            (int(expected_hw[0]), int(expected_hw[1])) if expected_hw is not None else None
        )
        self.triplets: Dict[str, Dict[str, Any]] = dict(self.manifest["triplets"])

    def __len__(self) -> int:
        return len(self.triplets)

    def __contains__(self, tid: str) -> bool:
        return str(tid).strip() in self.triplets

    def get_triplet_meta(self, tid: str) -> Dict[str, Any]:
        key = str(tid).strip()
        if key not in self.triplets:
            raise KeyError(f"Triplet '{key}' tidak ditemukan di train_fullframe_manifest.json.")
        return dict(self.triplets[key])

    def load_triplet_u8(
        self,
        tid: str,
        *,
        expected_hw: Optional[Tuple[int, int]] = None,
        read_bytes_fn: Optional[Callable[[Path], bytes]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Muat `(A, B, C)` RGB uint8 (H,W,3): tiap berkas PNG dibaca TEPAT SEKALI + SHA-RAM + `cv2.imdecode`."""
        meta = self.get_triplet_meta(tid)
        meta_hw = (int(meta["hw"][0]), int(meta["hw"][1]))
        eff_hw = expected_hw if expected_hw is not None else self.expected_hw
        if eff_hw is not None and meta_hw != (int(eff_hw[0]), int(eff_hw[1])):
            raise ValueError(f"hw manifest ({meta_hw}) != expected_hw ({eff_hw}) untuk '{tid}'.")
        target_hw = eff_hw if eff_hw is not None else meta_hw

        imgs: List[np.ndarray] = []
        for lt in ("A", "B", "C"):
            fp = _validate_relative_safe_path(
                str(meta[f"rel_{lt}"]),
                root=self.root,
                context=f"train_ff_load:{tid}:{lt}",
            )
            exp_sha = str(meta.get(f"sha256_{lt}", "")).strip()
            imgs.append(
                read_verified_png_rgb_u8(
                    fp,
                    exp_sha,
                    expected_hw=target_hw,
                    read_bytes_fn=read_bytes_fn,
                )
            )
        return imgs[0], imgs[1], imgs[2]

    def as_png_cache_dict(self) -> Dict[str, Any]:
        """Kembalikan struktur kompatibel untuk integrasi Paket B (`train_ifnet_anime_v3.py`)."""
        return {
            "root": self.root,
            "manifest": self.manifest,
            "manifest_sha256": self.manifest_sha256,
            "schema_version": self.schema_version,
            "loader": self,
        }


# --------------------------------------------------------------------------- 5. CLI


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="WF #31 Paket A (#427) — Ekstraksi & Verifikasi Full-Frame 1080p Train (1.529 Triplet)"
    )
    p.add_argument(
        "--train-fullframe-dir",
        type=str,
        required=True,
        help="Direktori keluaran (atau target --verify-only) terpisah untuk 1.529 triplet PNG 1080p latih.",
    )
    p.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--splits-dir", type=str, default=str(DEFAULT_DATA_ROOT / "09_WORK_WF30" / "data_v3"))
    p.add_argument(
        "--teacher-shards-dir",
        type=str,
        default=str(DEFAULT_DATA_ROOT / "09_WORK_WF30" / "data_v3" / "teacher_shards"),
    )
    p.add_argument(
        "--eval-frames-dir",
        type=str,
        default="",
        help="Opsional: direktori eval_frames_png (54 triplet) untuk verifikasi bitwise 24 irisan G1.",
    )
    p.add_argument("--patch-root", type=str, default="")
    p.add_argument("--verify-only", action="store_true", help="Hanya jalankan startup verification tanpa decode.")
    p.add_argument("--enforce-exact-counts", action=argparse.BooleanOptionalAction, default=True)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    data_root = Path(args.data_root)
    splits_dir = Path(args.splits_dir)
    teacher_dir = Path(args.teacher_shards_dir) if str(args.teacher_shards_dir).strip() else None
    eval_dir = Path(args.eval_frames_dir) if str(args.eval_frames_dir).strip() else None
    patch_root = Path(args.patch_root) if str(args.patch_root).strip() else None
    out_dir = Path(args.train_fullframe_dir)

    prebuilt = load_and_verify_prebuilt_wf30_splits(
        splits_dir,
        enforce_exact_counts=bool(args.enforce_exact_counts),
        require_frame_hashes_checked=True,
        require_eval_manifests_checked=True,
    )
    train_rows = prebuilt["train_rows"]

    if args.verify_only:
        info = verify_train_fullframe_manifest(
            out_dir,
            expected_rows=train_rows,
            expected_hw=EXPECTED_FULLFRAME_HW,
            enforce_exact_counts=bool(args.enforce_exact_counts),
            verify_all_sha_on_startup=True,
        )
        if teacher_dir is not None:
            t_mp = teacher_dir if teacher_dir.is_file() else (teacher_dir / "teacher_shards_manifest.json")
            t_man = verify_teacher_shards_manifest(t_mp, shards_root=t_mp.parent, allow_dry_run_mock=False)
            t_tids = set(t_man.get("triplet_index", {}).keys())
            m_tids = set(info["manifest"]["triplets"].keys())
            if m_tids != t_tids:
                raise ValueError(
                    f"Keanggotaan manifest train full-frame tidak cocok teacher_shards_manifest.json: "
                    f"missing={len(t_tids - m_tids)}, extra={len(m_tids - t_tids)}."
                )
            rec_t_sha = str(info["manifest"].get("teacher_manifest_sha256", "")).strip()
            got_t_sha = str(t_man.get("_manifest_sha256", "")).strip()
            if rec_t_sha and got_t_sha and rec_t_sha != got_t_sha:
                raise ValueError(
                    f"teacher_manifest_sha256 manifest ({rec_t_sha}) != teacher_shards_manifest.json ({got_t_sha})."
                )
        out_summary: Dict[str, Any] = {
            "mode": "verify_only",
            "train_fullframe_dir": str(info["root"]),
            "manifest_sha256": info["manifest_sha256"],
            "n_triplets": info["n_triplets"],
            "n_clips": info["n_clips"],
        }
        if eval_dir is not None:
            g1_cmp = verify_g1_eval_intersection_bitwise(
                out_dir,
                eval_dir,
                train_manifest=info["manifest"],
                expected_intersection_count=(24 if args.enforce_exact_counts else None),
            )
            out_summary["g1_intersection"] = g1_cmp
            if not g1_cmp["passed"]:
                raise ValueError(f"Verifikasi irisan G1 gagal: {g1_cmp['errors'][:3]}")
        print(json.dumps(out_summary, indent=2, ensure_ascii=False))
        return 0

    res = extract_train_fullframe_pngs(
        train_rows,
        out_dir,
        data_root=data_root,
        patch_root=patch_root,
        splits_dir=splits_dir,
        teacher_shards_dir=teacher_dir,
        eval_frames_dir=eval_dir,
        expected_hw=EXPECTED_FULLFRAME_HW,
        enforce_exact_counts=bool(args.enforce_exact_counts),
        expected_g1_intersection=(24 if (eval_dir is not None and args.enforce_exact_counts) else None),
        fail_on_audit_error=True,
    )
    print(
        json.dumps(
            {
                "mode": "extract",
                "train_fullframe_dir": str(out_dir.resolve()),
                "manifest_sha256": res["manifest_sha256"],
                "audit_path": str(res["audit_path"]),
                "passed": res["audit"]["passed"],
                "n_triplets": res["audit"]["n_triplets_extracted"],
                "n_clips": res["audit"]["n_clips"],
                "n_frames_checked": res["audit"]["n_frames_checked"],
                "max_spatial_mae_01": res["audit"]["max_spatial_mae_01"],
                "n_spatial_flat_frames": res["audit"]["n_spatial_flat_frames"],
                "n_temporal_ambiguous_repeat": res["audit"]["n_temporal_ambiguous_repeat"],
                "n_temporal_near_tie_seq_verified": res["audit"]["n_temporal_near_tie_seq_verified"],
                "g1_intersection": res["audit"]["g1_intersection"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


__all__ = [
    "TRAIN_FULLFRAME_SCHEMA_VERSION",
    "TRAIN_FULLFRAME_MANIFEST_FILENAME",
    "TRAIN_FULLFRAME_AUDIT_FILENAME",
    "EXPECTED_TRAIN_1529_COUNT",
    "EXPECTED_TRAIN_CLIP_COUNT",
    "EXPECTED_FULLFRAME_HW",
    "PNG_COMPRESSION_LEVEL",
    "SPATIAL_MAE_MAX_01",
    "SELF_SHIFT_MIN_TEXTURE_01",
    "TEMPORAL_NEIGHBOR_MARGIN_01",
    "validate_train_rows_pre_decode",
    "verify_spatial_alignment_triplet",
    "verify_temporal_alignment_triplet",
    "verify_g1_eval_intersection_bitwise",
    "extract_train_fullframe_pngs",
    "read_verified_png_rgb_u8",
    "verify_train_fullframe_manifest",
    "TrainFullframeLoader",
    "build_arg_parser",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
