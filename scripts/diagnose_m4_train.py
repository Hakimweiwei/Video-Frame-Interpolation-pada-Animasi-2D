"""WF #31 Rev 1, Paket C (#429) — Diagnosis M4 pada 24 Triplet Latih G1 (RIFE vs EMA Run 2 vs M4 G1).

Spesifikasi beku (`plan_text` WF31 R2, digest `191562fe…`):
  - Ukur baseline RIFE (`base_s10`), EMA Run 2 (`g1_overfit_C_rev7_run2`), dan M4 G1
    (`g1_overfit_C_rev8_m192`) memakai jalur evaluator diperbaiki (Paket B:
    `_run_anime_v3_inference_rgb` dengan `orig_hw=(orig_h, orig_w)` asli) HANYA pada
    24 triplet latih G1 (12 DEMON_SLAYER + 12 JUJUTSU_KAISEN).
  - LPIPS spasial penuh (1080p full-frame), area bersih `base_lpips < 0.35`,
    `dClean` berbobot piksel (`sum(pred_lpips - base_lpips) / n_clean_px`).
  - Simpan definisi gerak eksplisit, definisi jarak Euclidean dari crop, tabulasi silang
    `gerak × jarak` pada 5 bin jarak non-tumpang-tindih
    (`inside_crop`, `outside_0_96`, `outside_96_192`, `outside_192_400`, `outside_gt_400`),
    jumlah piksel, kontribusi (aditif & proporsi), rincian per seri/klip/triplet, dan
    rekonsiliasi agregat fail-closed.
  - Jangan samakan gerak dengan identitas karakter: gerak didefinisikan murni sebagai
    aktivitas perubahan intensitas RGB piksel temporal antar-frame triplet `(A, B, C)`.
  - Sterilitas keras: 0 akses, 0 skor, dan penolakan fail-closed terhadap `dev`,
    `dev_unseen`, `ctrl`, `ctrl_seen`, `hold24`, `FATE/GOHS/VIVY`, `AKUDAMA/KATSUGEKI`,
    `Val v3`, maupun `Test`.

Invarian wajib:
  - `torch_on_import == False` (impor `torch` dan modul berat hanya lazy di runtime).
  - `0` statement `assert` produksi (validasi memakai `ValueError`/`RuntimeError` eksplisit).
  - Penulisan artefak JSON & Markdown secara atomik ke `--out-dir` aman.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.anime_v3.splits_and_teacher import (  # noqa: E402
    CTRL_SEEN_SERIES,
    DEFAULT_DATA_ROOT,
    EXCLUDED_DUPLICATE_CTRL_CLIPS,
    EXPECTED_CTRL_SEEN_COUNT,
    EXPECTED_DEV_UNSEEN_COUNT,
    EXPECTED_TRAIN_1529_COUNT,
    PINNED_FLOWNET_SHA256,
    TRAIN_SERIES_G1_G2,
    WF30_SPLIT_SCHEMA_VERSION,
    _sha256_file,
    assert_sterile_wf30_rows,
    select_g1_stratified_rows,
)
from scripts.precheck_v3.metrics_g1_v3 import (  # noqa: E402
    DAMAGED_LPIPS_THRESH,
    RECOVERED_REL_DROP,
    compute_spatial_lpips_map,
)
from scripts.train_ifnet_anime_v3 import (  # noqa: E402
    _atomic_write_json_safe,
    _compute_psnr_db,
    _decode_from_eval_png_cache_u8,
    _g1_train_crop_slices,
    _load_eval_frames_png_manifest,
    _load_fullframe_source_png_cache,
    _resolve_and_verify_backbone_ckpt,
    _run_anime_v3_inference_rgb,
    _synthesize_eval_mock_triplet,
)

# --------------------------------------------------------------------------- Locked Constants

SCHEMA_VERSION: str = "wf31_diagnose_m4_train_v1"
WF31_PLAN_DIGEST_PREFIX: str = "191562fe"

CLEAN_LPIPS_THRESH: float = float(DAMAGED_LPIPS_THRESH)  # 0.35 (base_lp < 0.35 == clean)
DEFAULT_CROP_SIZE: int = 576
DEFAULT_N_TRAIN_TRIPLETS: int = 24
EXPECTED_FULLFRAME_HW: Tuple[int, int] = (1080, 1920)

DEFAULT_MOTION_THRESH: float = 0.02  # ~5.1/255 RGB MAD on [0,1]
DEFAULT_STRONG_MOTION_THRESH: float = 0.08  # ~20.4/255 RGB MAD on [0,1]

DISTANCE_BIN_NAMES: Tuple[str, ...] = (
    "inside_crop",
    "outside_0_96",
    "outside_96_192",
    "outside_192_400",
    "outside_gt_400",
)
OUTSIDE_DISTANCE_BIN_NAMES: Tuple[str, ...] = (
    "outside_0_96",
    "outside_96_192",
    "outside_192_400",
    "outside_gt_400",
)
DISTANCE_BIN_LABELS: Dict[str, str] = {
    "inside_crop": "dalam crop (dist == 0 px)",
    "outside_0_96": "luar 0-96 px (0 < dist <= 96)",
    "outside_96_192": "luar 96-192 px (96 < dist <= 192)",
    "outside_192_400": "luar 192-400 px (192 < dist <= 400)",
    "outside_gt_400": "luar >400 px (dist > 400)",
}

MOTION_BIN_NAMES: Tuple[str, ...] = ("static", "moving")
MOTION_TIER_NAMES: Tuple[str, ...] = ("static", "moderate_motion", "strong_motion")

DEFAULT_SPLITS_DIR_REL: str = "09_WORK_WF30/data_v3"
DEFAULT_EVAL_FRAMES_DIR_REL: str = "09_WORK_WF30/colab_bundle/eval_frames_png"
DEFAULT_EMA_RUN2_CKPT_REL: str = "09_WORK_WF30/runs/g1_overfit_C_rev7_run2/ema_g1_overfit_C.pt"
DEFAULT_M4_G1_CKPT_REL: str = "09_WORK_WF30/runs/g1_overfit_C_rev8_m192/ema_g1_overfit_C.pt"
DEFAULT_OUT_DIR_REL: str = "09_WORK_WF30/runs/wf31_diagnose_m4_train"

FORBIDDEN_PATH_TOKENS: Tuple[str, ...] = (
    "hold24",
    "holdout",
    "val_v3",
    "test_v3",
    "05_test_eval",
    "fate_group",
    "god_of_high_school",
    "gohs",
    "vivy",
    "akudama",
    "katsugeki",
    "dev_unseen",
    "ctrl_seen",
)
FORBIDDEN_CTRL_PATH_TOKENS: Tuple[str, ...] = (
    "hold24",
    "holdout",
    "val_v3",
    "test_v3",
    "05_test_eval",
    "fate_group",
    "god_of_high_school",
    "gohs",
    "vivy",
    "akudama",
    "katsugeki",
    "dev_unseen",
)
FORBIDDEN_SPLIT_LABELS: Tuple[str, ...] = (
    "dev",
    "dev_unseen",
    "ctrl",
    "ctrl_seen",
    "val",
    "val_v3",
    "test",
    "test_v3",
    "hold24",
    "holdout",
)
FORBIDDEN_CTRL_SPLIT_LABELS: Tuple[str, ...] = (
    "dev",
    "dev_unseen",
    "val",
    "val_v3",
    "test",
    "test_v3",
    "hold24",
    "holdout",
)
EXPECTED_CTRL_DS_COUNT: int = 8
EXPECTED_CTRL_JJK_COUNT: int = 6
EXPECTED_G2_MIN_STEPS: int = 1528
EXPECTED_G2_MIN_EPOCHS: int = 4
FORBIDDEN_OUT_DIR_NAMES: Tuple[str, ...] = (
    "model",
    "scripts",
    "tests",
    "data_v3",
    "teacher_shards",
    "colab_bundle",
    "eval_frames_png",
    "g1_overfit_c_rev7_run2",
    "g1_overfit_c_rev8_m192",
    "g1_overfit_c_rev7_run1",
    "g1_overfit_a",
    "g1_overfit_b",
    "g1_overfit_c",
    "g0_probe",
    "g0_probe_rev7",
    "g0_probe_rev8_m192",
    "05_test_eval",
    "03_triplets_clean_v3",
    "01_clips_candidate",
    "hold24",
    "val_v3",
    "test_v3",
)

MOTION_NON_EQUIVALENCE_NOTICE: str = (
    "Definisi gerak dihitung murni dari perubahan intensitas piksel RGB temporal antar-frame "
    "triplet (A, B, C) tanpa segmentasi objek/karakter. Area 'moving' mencakup seluruh perubahan "
    "temporal piksel (termasuk gerak kamera/pan, latar belakang bergerak, efek visual/VFX, "
    "maupun objek/karakter bergerak) dan TIDAK boleh disamakan dengan identitas karakter."
)

RECON_SUM_TOL: float = 1e-8
RECON_MEAN_TOL: float = 1e-11
ZERO_DENOM_EPS: float = 1e-12


# --------------------------------------------------------------------------- Pure Helpers & Safety Guards


def _atomic_write_text(path: Path, text: str) -> None:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=dest.suffix or ".txt", dir=str(dest.parent))
    tmp_p = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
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


def _validate_no_forbidden_tokens(
    raw_text: str,
    *,
    context: str,
    tokens: Sequence[str] = FORBIDDEN_PATH_TOKENS,
) -> None:
    low = str(raw_text).replace("\\", "/").lower()
    for tok in tokens:
        if tok in low:
            raise ValueError(f"Token terlarang {tok!r} terdeteksi pada {context}: {raw_text!r}")


def _assert_safe_out_dir(
    out_dir: Path | str,
    *,
    data_root: Path | str,
    protected_dirs: Sequence[Optional[Path | str]] = (),
) -> Path:
    od_res = Path(out_dir).resolve()
    root_res = Path(data_root).resolve()
    if od_res == root_res:
        raise ValueError(f"out_dir tidak boleh sama dengan data_root: {od_res}")
    _validate_no_forbidden_tokens(str(od_res), context="out_dir")
    low_parts = [p.lower() for p in od_res.parts]
    for bad in FORBIDDEN_OUT_DIR_NAMES:
        if bad in low_parts:
            raise ValueError(f"out_dir mengarah ke direktori terlarang/beku ({bad}): {od_res}")
    for pdir in protected_dirs:
        if pdir is None:
            continue
        p_res = Path(pdir).resolve()
        if od_res == p_res or od_res.is_relative_to(p_res) or p_res.is_relative_to(od_res):
            raise ValueError(
                f"out_dir ({od_res}) tidak boleh bertumpukan dengan direktori input/beku ({p_res})."
            )
    return od_res


def _parse_strict_int(val: Any, name: str) -> int:
    if isinstance(val, bool):
        raise ValueError(f"{name} tidak boleh bool: {val!r}")
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, float):
        if (not math.isfinite(val)) or (val != math.trunc(val)):
            raise ValueError(f"{name} wajib bilangan bulat, diterima: {val!r}")
        return int(val)
    s = str(val).strip()
    if not s:
        raise ValueError(f"{name} kosong.")
    try:
        fv = float(s)
    except ValueError as exc:
        raise ValueError(f"{name} wajib bilangan bulat, diterima: {val!r}") from exc
    if (not math.isfinite(fv)) or (fv != math.trunc(fv)):
        raise ValueError(f"{name} wajib bilangan bulat, diterima: {val!r}")
    return int(fv)


def _validate_positive_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool):
        raise ValueError(f"{name} tidak boleh bool: {val!r}")
    try:
        fv = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} wajib float finite > 0, diterima: {val!r}") from exc
    if (not math.isfinite(fv)) or fv <= 0.0:
        raise ValueError(f"{name} wajib float finite > 0, diterima: {val!r}")
    return fv


def _safe_ratio(num: float, den: float, *, eps: float = ZERO_DENOM_EPS) -> Optional[float]:
    if (not math.isfinite(float(num))) or (not math.isfinite(float(den))):
        return None
    if abs(float(den)) <= float(eps):
        return None
    val = float(num) / float(den)
    return val if math.isfinite(val) else None


def _parse_extra_ckpt_specs(specs: Sequence[str]) -> List[Tuple[str, Path]]:
    out: List[Tuple[str, Path]] = []
    seen: set[str] = {"rife_base", "ema_run2", "m4_g1"}
    for raw in specs:
        s = str(raw).strip()
        if "=" not in s:
            raise ValueError(f"Format --extra-ckpt wajib LABEL=PATH, diterima: {raw!r}")
        label, path_str = s.split("=", 1)
        label = label.strip()
        path_str = path_str.strip()
        if not label or not path_str:
            raise ValueError(f"--extra-ckpt memiliki label atau path kosong: {raw!r}")
        if label in seen:
            raise ValueError(f"Label model duplikat pada --extra-ckpt: {label!r}")
        _validate_no_forbidden_tokens(path_str, context=f"extra_ckpt:{label}")
        seen.add(label)
        out.append((label, Path(path_str)))
    return out


# --------------------------------------------------------------------------- Sterile 24-Train Loader (Zero dev/ctrl/holdout)


def validate_sterile_g1_train_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_count: int = DEFAULT_N_TRAIN_TRIPLETS,
    enforce_exact_counts: bool = True,
    require_crop_coords: bool = True,
) -> List[Dict[str, str]]:
    """Validasi ketat bahwa seluruh baris adalah subset latih G1 steril (0 dev/ctrl/holdout)."""
    if not rows:
        raise ValueError("Daftar baris G1 latih kosong.")
    clean_rows: List[Dict[str, str]] = [{str(k): ("" if v is None else str(v)) for k, v in r.items()} for r in rows]

    # 1. Validasi sterilitas WF30 standar (hanya DEMON_SLAYER / JUJUTSU_KAISEN, nol hold24/Val/Test)
    assert_sterile_wf30_rows(
        clean_rows,
        allowed_series=TRAIN_SERIES_G1_G2,
        forbidden_clip_ids=set(EXCLUDED_DUPLICATE_CTRL_CLIPS),
        context="diagnose_m4_train:g1_train",
    )

    # 2. Penolakan tambahan: split tag dev/ctrl/holdout, token terlarang, duplikat triplet_id, koordinat crop
    seen_tids: set[str] = set()
    series_counts: Dict[str, int] = {}
    for idx, r in enumerate(clean_rows):
        tid = str(r.get("triplet_id", "")).strip()
        cid = str(r.get("clip_id", "")).strip().upper()
        ser = str(r.get("Series_Group_ID", "")).strip().upper()
        if not tid:
            raise ValueError(f"Baris G1 #{idx} tidak memiliki triplet_id.")
        if tid in seen_tids:
            raise ValueError(f"Duplikat triplet_id terdeteksi pada subset G1 latih: {tid!r}")
        seen_tids.add(tid)

        split_tag = str(r.get("split", "")).strip().lower()
        if split_tag and split_tag in FORBIDDEN_SPLIT_LABELS:
            raise ValueError(
                f"Baris '{tid}' memiliki label split terlarang {split_tag!r} "
                "(diagnosis Paket C hanya mengizinkan data latih G1, tanpa dev/ctrl/holdout)."
            )
        if split_tag and split_tag not in ("train", "train_g1", "g1_train"):
            raise ValueError(f"Baris '{tid}' memiliki label split tidak dikenal: {split_tag!r}")

        for fld in ("triplet_id", "clip_id", "Series_Group_ID", "rel_A", "rel_B", "rel_C", "original_path"):
            val = str(r.get(fld, ""))
            if val:
                _validate_no_forbidden_tokens(val, context=f"g1_row:{tid}:{fld}")

        if require_crop_coords:
            x0 = _parse_strict_int(r.get("x0", ""), f"g1_row:{tid}:x0")
            y0 = _parse_strict_int(r.get("y0", ""), f"g1_row:{tid}:y0")
            cs = _parse_strict_int(r.get("crop_size", DEFAULT_CROP_SIZE), f"g1_row:{tid}:crop_size")
            if x0 < 0 or y0 < 0 or cs <= 0:
                raise ValueError(f"Koordinat crop tidak valid pada '{tid}': x0={x0}, y0={y0}, crop_size={cs}")

        series_counts[ser] = series_counts.get(ser, 0) + 1
        if not cid:
            raise ValueError(f"Baris '{tid}' tidak memiliki clip_id.")

    if enforce_exact_counts:
        exp_n = int(expected_count)
        if len(clean_rows) != exp_n:
            raise ValueError(f"Subset G1 latih wajib persis {exp_n} triplet, ditemukan {len(clean_rows)}.")
        if exp_n == DEFAULT_N_TRAIN_TRIPLETS:
            exp_ds = exp_n // 2
            exp_jjk = exp_n - exp_ds
            got_ds = series_counts.get("DEMON_SLAYER", 0)
            got_jjk = series_counts.get("JUJUTSU_KAISEN", 0)
            if got_ds != exp_ds or got_jjk != exp_jjk:
                raise ValueError(
                    f"Keseimbangan seri G1 latih wajib DS={exp_ds}/JJK={exp_jjk}, "
                    f"ditemukan DS={got_ds}/JJK={got_jjk}."
                )

    return clean_rows


def load_sterile_g1_train_rows(
    splits_dir: Path | str,
    *,
    n_triplets: int = DEFAULT_N_TRAIN_TRIPLETS,
    enforce_exact_counts: bool = True,
    require_audit_checks: bool = True,
) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    """Muat HANYA 24 triplet latih G1 dari `wf30_train_1529_manifest.csv` dengan verifikasi SHA-256.

    Sengaja TIDAK membuka atau membaca `wf30_dev_unseen_16_manifest.csv` maupun
    `wf30_ctrl_seen_14_manifest.csv` agar akses berkas dev/ctrl/holdout benar-benar 0.
    """
    sd = Path(splits_dir)
    _validate_no_forbidden_tokens(str(sd), context="splits_dir")
    audit_p = sd / "wf30_split_audit.json"
    train_csv_p = sd / "wf30_train_1529_manifest.csv"
    if not audit_p.is_file():
        raise FileNotFoundError(f"wf30_split_audit.json tidak ditemukan di splits_dir: {audit_p}")
    if not train_csv_p.is_file():
        raise FileNotFoundError(f"wf30_train_1529_manifest.csv tidak ditemukan di splits_dir: {train_csv_p}")

    audit_raw = audit_p.read_bytes()
    audit_sha = hashlib.sha256(audit_raw).hexdigest()
    audit = json.loads(audit_raw.decode("utf-8"))
    if str(audit.get("schema_version", "")) != WF30_SPLIT_SCHEMA_VERSION:
        raise ValueError(
            f"wf30_split_audit schema_version mismatch: {audit.get('schema_version')!r} != {WF30_SPLIT_SCHEMA_VERSION!r}"
        )

    ster = audit.get("sterility", {})
    if require_audit_checks:
        if not isinstance(ster, Mapping):
            raise ValueError("wf30_split_audit.json tidak memiliki objek sterility valid.")
        fha = ster.get("frame_hash_audit", {})
        if not isinstance(fha, Mapping) or (fha.get("checked") is not True):
            raise ValueError("Audit split ditolak: sterility.frame_hash_audit.checked wajib True.")
        if not str(fha.get("frame_dhash_audit_sha256", "")).strip():
            raise ValueError("Audit split ditolak: frame_dhash_audit_sha256 kosong.")
        if (ster.get("val_manifest_checked") is not True) or (ster.get("test_manifest_checked") is not True):
            raise ValueError("Audit split ditolak: val_manifest_checked dan test_manifest_checked wajib True.")
        lma = ster.get("locked_splits_metadata_audit", {})
        if (not isinstance(lma, Mapping)) or (lma.get("metadata_checked") is not True):
            raise ValueError("Audit split ditolak: locked_splits_metadata_audit.metadata_checked wajib True.")
        for ov_k in (
            "train_vs_ctrl_seen_clip_overlap",
            "train_vs_ctrl_seen_source_frame_overlap",
            "train_vs_dev_unseen_clip_overlap",
            "train_vs_dev_unseen_series_overlap",
            "train_vs_locked_clip_overlap",
            "train_vs_locked_series_overlap",
        ):
            if ov_k in ster and int(ster[ov_k]) != 0:
                raise ValueError(f"Audit split ditolak: {ov_k}={ster[ov_k]} != 0.")
        for fha_ov in ("overlap_train_vs_ctrl_seen", "overlap_train_vs_dev_unseen"):
            if fha_ov in fha and int(fha[fha_ov]) != 0:
                raise ValueError(f"Audit split ditolak: frame_hash_audit.{fha_ov}={fha[fha_ov]} != 0.")

    csv_shas = audit.get("output_csv_sha256")
    if not isinstance(csv_shas, Mapping):
        raise ValueError("wf30_split_audit.json tidak memiliki output_csv_sha256.")
    exp_train_sha = str(csv_shas.get("wf30_train_1529_manifest.csv", "")).strip().lower()
    got_train_sha = _sha256_file(train_csv_p)
    if (not exp_train_sha) or (got_train_sha != exp_train_sha):
        raise ValueError(
            f"SHA-256 wf30_train_1529_manifest.csv mismatch: got={got_train_sha} != expected={exp_train_sha!r}"
        )

    with train_csv_p.open("r", encoding="utf-8", newline="") as fh:
        train_rows = [dict(r) for r in csv.DictReader(fh)]

    if enforce_exact_counts and len(train_rows) != EXPECTED_TRAIN_1529_COUNT:
        raise ValueError(
            f"wf30_train_1529_manifest.csv wajib berisi {EXPECTED_TRAIN_1529_COUNT} baris, ditemukan {len(train_rows)}."
        )

    # Validasi seluruh 1.529 baris latih steril sebelum mengambil 24 baris G1
    assert_sterile_wf30_rows(
        train_rows,
        allowed_series=TRAIN_SERIES_G1_G2,
        forbidden_clip_ids=set(EXCLUDED_DUPLICATE_CTRL_CLIPS),
        context="diagnose_m4_train:full_train_manifest",
    )

    g1_raw = select_g1_stratified_rows(train_rows, n_total=int(n_triplets))
    g1_rows = validate_sterile_g1_train_rows(
        g1_raw,
        expected_count=int(n_triplets),
        enforce_exact_counts=enforce_exact_counts,
        require_crop_coords=True,
    )

    provenance = {
        "splits_dir": str(sd),
        "split_audit_sha256": audit_sha,
        "train_manifest_csv": str(train_csv_p),
        "train_manifest_sha256": got_train_sha,
        "n_train_manifest_rows": len(train_rows),
        "n_g1_selected_rows": len(g1_rows),
        "dev_manifest_opened": False,
        "ctrl_manifest_opened": False,
        "holdout_accessed": False,
        "g1_triplet_ids": [str(r["triplet_id"]) for r in g1_rows],
    }
    return g1_rows, provenance


def synthesize_sterile_mock_g1_rows(
    n_triplets: int = DEFAULT_N_TRAIN_TRIPLETS,
    *,
    mock_hw: int = 128,
    crop_size: int = 64,
) -> List[Dict[str, str]]:
    """Bangun baris G1 latih sintetis deterministik (12 DS + 12 JJK) khusus `--dry-run-mock` CPU."""
    n = int(n_triplets)
    h = int(mock_hw)
    cs = min(int(crop_size), h)
    max_orig = max(0, h - cs)
    rows: List[Dict[str, str]] = []
    # Sertakan pola tepi y0=0 dan y0=max_orig (analog y0=504 pada 1080p)
    y_pattern = (max_orig, 0, max_orig // 2, max_orig // 4, (3 * max_orig) // 4, max_orig)
    x_pattern = (max_orig, 0, max_orig // 2, max_orig // 3, (2 * max_orig) // 3, max_orig // 4)
    for i in range(n):
        is_ds = (i % 2) == 0
        ser = "DEMON_SLAYER" if is_ds else "JUJUTSU_KAISEN"
        clip_num = (662 + (i // 4)) if is_ds else (2581 + (i // 4))
        cid = f"CLIP_{clip_num:04d}"
        f0 = 2 + (i % 4) * 6
        tid = f"{cid}_S2_F{f0:04d}_{f0 + 2:04d}_{f0 + 4:04d}"
        y0 = int(y_pattern[i % len(y_pattern)])
        x0 = int(x_pattern[i % len(x_pattern)])
        rows.append(
            {
                "triplet_id": tid,
                "clip_id": cid,
                "Series_Group_ID": ser,
                "step": "2",
                "idx_A": str(f0),
                "idx_B": str(f0 + 2),
                "idx_C": str(f0 + 4),
                "x0": str(x0),
                "y0": str(y0),
                "crop_size": str(cs),
                "rel_A": f"train/{ser}/{cid}/{tid}_A.webp",
                "rel_B": f"train/{ser}/{cid}/{tid}_B.webp",
                "rel_C": f"train/{ser}/{cid}/{tid}_C.webp",
            }
        )
    return validate_sterile_g1_train_rows(
        rows,
        expected_count=n,
        enforce_exact_counts=(n == DEFAULT_N_TRAIN_TRIPLETS),
        require_crop_coords=True,
    )


def _resolve_existing_path_candidates(raw_path: str, *, data_root: Optional[Path], anchor_dir: Path) -> Path:
    cand = Path(raw_path)
    if cand.is_absolute():
        return cand
    if data_root is not None:
        from_root = (Path(data_root) / cand).resolve()
        if from_root.is_file():
            return from_root
    from_anchor = (anchor_dir / cand).resolve()
    if from_anchor.is_file():
        return from_anchor
    return (Path(data_root) / cand) if data_root is not None else (anchor_dir / cand)


def verify_post_g2_gate_proof(
    post_g2_result_json: Optional[Path | str],
    *,
    data_root: Optional[Path | str] = None,
    diagnosed_ckpts: Optional[Sequence[Tuple[str, Optional[Path]]]] = None,
    dry_run_mock: bool = False,
) -> Dict[str, Any]:
    """Pengaman eksplisit pasca-G2 (fail-closed): buka `ctrl_seen` HANYA jika bukti G2 1.528 langkah
    dan kecocokan checkpoint EMA `IFNetAnimeV3` dengan run yang didiagnosis terverifikasi penuh."""
    if post_g2_result_json is None or (not str(post_g2_result_json).strip()):
        raise ValueError(
            "Akses ctrl_seen ditolak (fail-closed): --include-ctrl-seen wajib disertai --post-g2-result-json "
            "yang menunjuk ke berkas g2_screen_result.json pasca-evaluasi G2."
        )
    p = Path(post_g2_result_json)
    _validate_no_forbidden_tokens(str(p), context="post_g2_result_json", tokens=FORBIDDEN_CTRL_PATH_TOKENS)
    if not p.is_file():
        raise FileNotFoundError(f"Bukti hasil evaluasi G2 (--post-g2-result-json) tidak ditemukan: {p}")

    raw = p.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    try:
        data = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"--post-g2-result-json bukan JSON valid ({p}): {exc}") from exc
    if not isinstance(data, Mapping):
        raise ValueError(f"--post-g2-result-json wajib berupa objek JSON: {p}")

    mode = str(data.get("mode", "")).strip()
    if mode != "g2_screen":
        raise ValueError(
            f"--post-g2-result-json ditolak: mode={mode!r} wajib 'g2_screen' "
            "(ctrl_seen hanya boleh dibuka setelah evaluasi G2 selesai)."
        )
    if data.get("dry_run_mock") is True:
        raise ValueError(
            "--post-g2-result-json berasal dari dry_run_mock=True, tidak sah sebagai bukti penyelesaian G2."
        )
    if not isinstance(data.get("passed"), bool):
        raise ValueError("--post-g2-result-json wajib memiliki field boolean 'passed'.")
    gate = data.get("gate")
    if not isinstance(gate, Mapping) or (not isinstance(gate.get("passed"), bool)):
        raise ValueError("--post-g2-result-json wajib memiliki objek 'gate' dengan boolean 'passed'.")
    if bool(gate["passed"]) != bool(data["passed"]):
        raise ValueError(
            f"--post-g2-result-json inkonsisten: passed={data['passed']!r} != gate.passed={gate['passed']!r}."
        )
    checks = gate.get("checks")
    if (not isinstance(checks, Mapping)) or len(checks) == 0:
        raise ValueError("--post-g2-result-json wajib memiliki objek 'gate.checks' non-kosong.")

    # Wajib bukti penyelesaian penuh G2: >= 1.528 langkah dan >= 4 epoch
    step = _parse_strict_int(data.get("step"), "post_g2_result.step")
    if step < EXPECTED_G2_MIN_STEPS:
        raise ValueError(
            f"--post-g2-result-json ditolak: step={step} < {EXPECTED_G2_MIN_STEPS} "
            "(wajib bukti penyelesaian penuh 1.528 langkah G2)."
        )
    epoch = _parse_strict_int(data.get("epoch"), "post_g2_result.epoch")
    if epoch < EXPECTED_G2_MIN_EPOCHS:
        raise ValueError(
            f"--post-g2-result-json ditolak: epoch={epoch} < {EXPECTED_G2_MIN_EPOCHS} "
            "(wajib bukti penyelesaian penuh 4 epoch G2)."
        )

    dev_eval = data.get("dev_unseen_eval")
    if not isinstance(dev_eval, Mapping):
        raise ValueError("--post-g2-result-json wajib memiliki objek 'dev_unseen_eval' hasil evaluasi G2.")
    n_clips = _parse_strict_int(dev_eval.get("n_clips"), "post_g2_result.dev_unseen_eval.n_clips")
    if n_clips != EXPECTED_DEV_UNSEEN_COUNT:
        raise ValueError(
            f"--post-g2-result-json wajib mengevaluasi tepat {EXPECTED_DEV_UNSEEN_COUNT} klip dev_unseen, "
            f"ditemukan n_clips={n_clips}."
        )
    if "use_ema" in dev_eval and (dev_eval.get("use_ema") is not True):
        raise ValueError(
            f"--post-g2-result-json dev_unseen_eval.use_ema wajib True, diterima: {dev_eval.get('use_ema')!r}."
        )
    if "ckpt_meta_step" in dev_eval and dev_eval.get("ckpt_meta_step") is not None:
        ev_step = _parse_strict_int(dev_eval.get("ckpt_meta_step"), "post_g2_result.dev_unseen_eval.ckpt_meta_step")
        if ev_step != step:
            raise ValueError(
                f"--post-g2-result-json dev_unseen_eval.ckpt_meta_step={ev_step} != step={step}."
            )
    dclean_raw = dev_eval.get("delta_lpips_clean")
    rec_raw = dev_eval.get("recovery_all_damaged")
    if isinstance(dclean_raw, bool) or isinstance(rec_raw, bool) or dclean_raw is None or rec_raw is None:
        raise ValueError("--post-g2-result-json dev_unseen_eval wajib memuat delta_lpips_clean & recovery_all_damaged numerik.")
    g2_dclean = float(dclean_raw)
    g2_rec = float(rec_raw)
    if (not math.isfinite(g2_dclean)) or (not math.isfinite(g2_rec)):
        raise ValueError(
            f"--post-g2-result-json memiliki metrik non-finite: dclean={g2_dclean}, rec_all={g2_rec}."
        )

    # Wajib checkpoint EMA G2 nyata pada disk dengan metadata cocok & ema_state_dict valid
    raw_ema = data.get("ema_ckpt_path")
    if (not isinstance(raw_ema, str)) or (not raw_ema.strip()):
        raise ValueError(
            "--post-g2-result-json ditolak: field 'ema_ckpt_path' kosong/hilang "
            "(wajib menunjuk ke checkpoint EMA G2 yang valid)."
        )
    _validate_no_forbidden_tokens(raw_ema, context="post_g2_result.ema_ckpt_path", tokens=FORBIDDEN_CTRL_PATH_TOKENS)
    ema_p = _resolve_existing_path_candidates(
        raw_ema.strip(),
        data_root=(Path(data_root) if data_root is not None else None),
        anchor_dir=p.parent,
    )
    if not ema_p.is_file():
        raise FileNotFoundError(
            f"Checkpoint EMA G2 pada --post-g2-result-json tidak ditemukan di disk: {ema_p} (raw={raw_ema!r})."
        )
    ema_sha = _sha256_file(ema_p)

    # Inspeksi checkpoint EMA secara fail-closed (lazy torch agar torch_on_import == False tetap terjaga)
    import torch
    from model.IFNet_AnimeV3 import ARCH_NAME, SCHEMA_VERSION as CKPT_SCHEMA_VERSION

    try:
        ckpt_raw = torch.load(str(ema_p), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"Checkpoint EMA G2 tidak valid / gagal dimuat ({ema_p}): {exc}") from exc
    if not isinstance(ckpt_raw, Mapping):
        raise ValueError(f"Format checkpoint EMA G2 bukan mapping valid: {ema_p}")
    if ckpt_raw.get("schema_version") != CKPT_SCHEMA_VERSION or ckpt_raw.get("arch") != ARCH_NAME:
        raise ValueError(
            f"Checkpoint EMA G2 schema/arch mismatch: got=({ckpt_raw.get('schema_version')!r}, {ckpt_raw.get('arch')!r}), "
            f"expected=({CKPT_SCHEMA_VERSION!r}, {ARCH_NAME!r})."
        )
    ema_sd = ckpt_raw.get("ema_state_dict")
    if (not isinstance(ema_sd, Mapping)) or len(ema_sd) == 0:
        raise ValueError(
            f"Checkpoint {ema_p} tidak memiliki ema_state_dict valid (tolak raw/bukan checkpoint EMA G2)."
        )
    ckpt_meta = ckpt_raw.get("metadata")
    if not isinstance(ckpt_meta, Mapping):
        raise ValueError(f"Checkpoint EMA G2 tidak memiliki objek metadata valid: {ema_p}")
    ckpt_mode = str(ckpt_meta.get("mode", "")).strip()
    if ckpt_mode != "g2_screen":
        raise ValueError(
            f"Metadata checkpoint EMA G2 tidak cocok: metadata.mode={ckpt_mode!r} != 'g2_screen' ({ema_p})."
        )
    ckpt_step = _parse_strict_int(ckpt_meta.get("step"), "post_g2_ema_ckpt.metadata.step")
    if ckpt_step != step or ckpt_step < EXPECTED_G2_MIN_STEPS:
        raise ValueError(
            f"Metadata checkpoint EMA G2 step mismatch: ckpt_step={ckpt_step} != result.step={step} "
            f"(min {EXPECTED_G2_MIN_STEPS})."
        )
    if "epoch" in ckpt_meta and ckpt_meta.get("epoch") is not None:
        ckpt_epoch = _parse_strict_int(ckpt_meta.get("epoch"), "post_g2_ema_ckpt.metadata.epoch")
        if ckpt_epoch != epoch:
            raise ValueError(
                f"Metadata checkpoint EMA G2 epoch mismatch: ckpt_epoch={ckpt_epoch} != result.epoch={epoch}."
            )
    for mfld in ("arm", "context_mode"):
        if mfld in data and mfld in ckpt_meta and str(data[mfld]).strip() and str(ckpt_meta[mfld]).strip():
            if str(ckpt_meta[mfld]).strip() != str(data[mfld]).strip():
                raise ValueError(
                    f"Metadata checkpoint EMA G2 {mfld} mismatch: {ckpt_meta[mfld]!r} != {data[mfld]!r}."
                )
    if "context_margin" in data and "context_margin" in ckpt_meta:
        if _parse_strict_int(ckpt_meta["context_margin"], "ckpt.context_margin") != _parse_strict_int(
            data["context_margin"], "result.context_margin"
        ):
            raise ValueError(
                f"Metadata checkpoint EMA G2 context_margin mismatch: "
                f"{ckpt_meta['context_margin']!r} != {data['context_margin']!r}."
            )

    # Wajib kecocokan SHA-256 checkpoint EMA G2 dengan minimal satu checkpoint yang didiagnosis pada run ini
    matched_models: List[str] = []
    if diagnosed_ckpts is not None:
        for lbl, cand_p in diagnosed_ckpts:
            if cand_p is not None and Path(cand_p).is_file():
                if _sha256_file(Path(cand_p)) == ema_sha:
                    matched_models.append(str(lbl))
        if not matched_models:
            raise ValueError(
                "Akses ctrl_seen ditolak (fail-closed): checkpoint EMA G2 pada --post-g2-result-json "
                f"(sha256={ema_sha[:16]}…, path={ema_p}) tidak cocok dengan checkpoint mana pun yang didiagnosis "
                "pada run ini. Sertakan checkpoint EMA G2 tersebut melalui --extra-ckpt (mis. g2_run1=<path>)."
            )

    return {
        "path": str(p),
        "sha256": sha,
        "mode": mode,
        "passed": bool(data["passed"]),
        "step": int(step),
        "epoch": int(epoch),
        "n_clips": int(n_clips),
        "g2_dclean": g2_dclean,
        "g2_rec_all": g2_rec,
        "ema_ckpt_path": str(ema_p),
        "ema_ckpt_sha256": ema_sha,
        "ema_ckpt_meta_mode": ckpt_mode,
        "ema_ckpt_meta_step": int(ckpt_step),
        "matched_diagnosed_models": matched_models,
        "dry_run_mock_context": bool(dry_run_mock),
    }


def validate_sterile_ctrl_seen_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_count: int = EXPECTED_CTRL_SEEN_COUNT,
    enforce_exact_counts: bool = True,
    train_clip_ids: Optional[Iterable[str]] = None,
) -> List[Dict[str, str]]:
    """Validasi ketat bahwa seluruh baris `ctrl_seen` pasca-G2 adalah seen-series DS+JJK steril (0 dev/holdout)."""
    if not rows:
        raise ValueError("Daftar baris ctrl_seen kosong.")
    clean_rows: List[Dict[str, str]] = [{str(k): ("" if v is None else str(v)) for k, v in r.items()} for r in rows]

    assert_sterile_wf30_rows(
        clean_rows,
        allowed_series=CTRL_SEEN_SERIES,
        forbidden_clip_ids=set(EXCLUDED_DUPLICATE_CTRL_CLIPS),
        context="diagnose_m4_train:ctrl_seen_post_g2",
    )

    tr_cids = {str(c).strip().upper() for c in (train_clip_ids or ()) if str(c).strip()}
    seen_tids: set[str] = set()
    series_counts: Dict[str, int] = {}
    for idx, r in enumerate(clean_rows):
        tid = str(r.get("triplet_id", "")).strip()
        cid = str(r.get("clip_id", "")).strip().upper()
        ser = str(r.get("Series_Group_ID", "")).strip().upper()
        if not tid:
            raise ValueError(f"Baris ctrl_seen #{idx} tidak memiliki triplet_id.")
        if not cid:
            raise ValueError(f"Baris ctrl_seen '{tid}' tidak memiliki clip_id.")
        if tid in seen_tids:
            raise ValueError(f"Duplikat triplet_id terdeteksi pada ctrl_seen: {tid!r}")
        seen_tids.add(tid)
        if tr_cids and (cid in tr_cids):
            raise ValueError(f"Kebocoran clip_id ctrl_seen vs train terdeteksi: {cid!r} ({tid}).")

        split_tag = str(r.get("split", "")).strip().lower()
        if split_tag and split_tag in FORBIDDEN_CTRL_SPLIT_LABELS:
            raise ValueError(
                f"Baris ctrl_seen '{tid}' memiliki label split terlarang {split_tag!r} "
                "(dev_unseen & holdout tetap dilarang permanen)."
            )
        if split_tag and split_tag not in ("ctrl", "ctrl_seen"):
            raise ValueError(f"Baris ctrl_seen '{tid}' memiliki label split tidak valid: {split_tag!r}")

        dev_split_tag = str(r.get("dev_split", "")).strip().lower()
        if dev_split_tag and dev_split_tag not in ("cal32", "ctrl_seen"):
            raise ValueError(f"Baris ctrl_seen '{tid}' memiliki dev_split terlarang: {dev_split_tag!r}")

        for fld in ("triplet_id", "clip_id", "Series_Group_ID", "rel_A", "rel_B", "rel_C", "original_path"):
            val = str(r.get(fld, ""))
            if val:
                _validate_no_forbidden_tokens(val, context=f"ctrl_row:{tid}:{fld}", tokens=FORBIDDEN_CTRL_PATH_TOKENS)

        # Jika x0/y0 disediakan di baris ctrl_seen, validasi non-negatif; jika absen, akan memakai jendela gerak deterministik
        has_x0 = str(r.get("x0", "")).strip() != ""
        has_y0 = str(r.get("y0", "")).strip() != ""
        if has_x0 != has_y0:
            raise ValueError(f"Baris ctrl_seen '{tid}' hanya memiliki salah satu dari x0/y0.")
        if has_x0 and has_y0:
            x0 = _parse_strict_int(r.get("x0", ""), f"ctrl_row:{tid}:x0")
            y0 = _parse_strict_int(r.get("y0", ""), f"ctrl_row:{tid}:y0")
            if x0 < 0 or y0 < 0:
                raise ValueError(f"Koordinat crop ctrl_seen tidak valid pada '{tid}': x0={x0}, y0={y0}")

        series_counts[ser] = series_counts.get(ser, 0) + 1

    if enforce_exact_counts:
        exp_n = int(expected_count)
        if len(clean_rows) != exp_n:
            raise ValueError(f"Subset ctrl_seen wajib persis {exp_n} klip, ditemukan {len(clean_rows)}.")
        if exp_n == EXPECTED_CTRL_SEEN_COUNT:
            got_ds = series_counts.get("DEMON_SLAYER", 0)
            got_jjk = series_counts.get("JUJUTSU_KAISEN", 0)
            if got_ds != EXPECTED_CTRL_DS_COUNT or got_jjk != EXPECTED_CTRL_JJK_COUNT:
                raise ValueError(
                    f"Keseimbangan seri ctrl_seen wajib DS={EXPECTED_CTRL_DS_COUNT}/JJK={EXPECTED_CTRL_JJK_COUNT}, "
                    f"ditemukan DS={got_ds}/JJK={got_jjk}."
                )

    return clean_rows


def load_sterile_ctrl_seen_rows(
    splits_dir: Path | str,
    *,
    post_g2_proof: Mapping[str, Any],
    train_clip_ids: Optional[Iterable[str]] = None,
    enforce_exact_counts: bool = True,
    require_audit_checks: bool = True,
) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    """Muat `wf30_ctrl_seen_14_manifest.csv` khusus pasca-G2 dengan bukti G2 + SHA-256 (0 akses dev_unseen)."""
    if (not isinstance(post_g2_proof, Mapping)) or str(post_g2_proof.get("mode", "")) != "g2_screen":
        raise ValueError("load_sterile_ctrl_seen_rows memerlukan post_g2_proof valid dari verify_post_g2_gate_proof.")

    sd = Path(splits_dir)
    _validate_no_forbidden_tokens(str(sd), context="splits_dir")
    audit_p = sd / "wf30_split_audit.json"
    ctrl_csv_p = sd / "wf30_ctrl_seen_14_manifest.csv"
    if not audit_p.is_file():
        raise FileNotFoundError(f"wf30_split_audit.json tidak ditemukan di splits_dir: {audit_p}")
    if not ctrl_csv_p.is_file():
        raise FileNotFoundError(f"wf30_ctrl_seen_14_manifest.csv tidak ditemukan di splits_dir: {ctrl_csv_p}")

    audit_raw = audit_p.read_bytes()
    audit_sha = hashlib.sha256(audit_raw).hexdigest()
    audit = json.loads(audit_raw.decode("utf-8"))
    if str(audit.get("schema_version", "")) != WF30_SPLIT_SCHEMA_VERSION:
        raise ValueError(
            f"wf30_split_audit schema_version mismatch: {audit.get('schema_version')!r} != {WF30_SPLIT_SCHEMA_VERSION!r}"
        )

    ster = audit.get("sterility", {})
    if require_audit_checks:
        if not isinstance(ster, Mapping):
            raise ValueError("wf30_split_audit.json tidak memiliki objek sterility valid.")
        fha = ster.get("frame_hash_audit", {})
        if not isinstance(fha, Mapping) or (fha.get("checked") is not True):
            raise ValueError("Audit split ditolak: sterility.frame_hash_audit.checked wajib True.")
        if not str(fha.get("frame_dhash_audit_sha256", "")).strip():
            raise ValueError("Audit split ditolak: frame_dhash_audit_sha256 kosong.")
        if (ster.get("val_manifest_checked") is not True) or (ster.get("test_manifest_checked") is not True):
            raise ValueError("Audit split ditolak: val_manifest_checked dan test_manifest_checked wajib True.")
        for ov_k in (
            "train_vs_ctrl_seen_clip_overlap",
            "train_vs_ctrl_seen_source_frame_overlap",
            "train_vs_dev_unseen_clip_overlap",
            "train_vs_locked_clip_overlap",
        ):
            if ov_k in ster and int(ster[ov_k]) != 0:
                raise ValueError(f"Audit split ditolak: {ov_k}={ster[ov_k]} != 0.")

    csv_shas = audit.get("output_csv_sha256")
    if not isinstance(csv_shas, Mapping):
        raise ValueError("wf30_split_audit.json tidak memiliki output_csv_sha256.")
    exp_ctrl_sha = str(csv_shas.get("wf30_ctrl_seen_14_manifest.csv", "")).strip().lower()
    got_ctrl_sha = _sha256_file(ctrl_csv_p)
    if (not exp_ctrl_sha) or (got_ctrl_sha != exp_ctrl_sha):
        raise ValueError(
            f"SHA-256 wf30_ctrl_seen_14_manifest.csv mismatch: got={got_ctrl_sha} != expected={exp_ctrl_sha!r}"
        )

    with ctrl_csv_p.open("r", encoding="utf-8", newline="") as fh:
        raw_rows = [dict(r) for r in csv.DictReader(fh)]

    ctrl_rows = validate_sterile_ctrl_seen_rows(
        raw_rows,
        expected_count=EXPECTED_CTRL_SEEN_COUNT,
        enforce_exact_counts=enforce_exact_counts,
        train_clip_ids=train_clip_ids,
    )
    provenance = {
        "splits_dir": str(sd),
        "split_audit_sha256": audit_sha,
        "ctrl_manifest_csv": str(ctrl_csv_p),
        "ctrl_manifest_sha256": got_ctrl_sha,
        "n_ctrl_rows": len(ctrl_rows),
        "dev_manifest_opened": False,
        "ctrl_manifest_opened": True,
        "holdout_accessed": False,
        "ctrl_triplet_ids": [str(r["triplet_id"]) for r in ctrl_rows],
    }
    return ctrl_rows, provenance


def synthesize_sterile_mock_ctrl_seen_rows(
    n_triplets: int = EXPECTED_CTRL_SEEN_COUNT,
    *,
    include_crop_coords: bool = False,
    mock_hw: int = 128,
    crop_size: int = 64,
) -> List[Dict[str, str]]:
    """Bangun baris `ctrl_seen` sintetis (8 DS + 6 JJK, disjoint dari klip latih mock) khusus uji CPU."""
    n = int(n_triplets)
    h = int(mock_hw)
    cs = min(int(crop_size), h)
    max_orig = max(0, h - cs)
    n_ds = EXPECTED_CTRL_DS_COUNT if n == EXPECTED_CTRL_SEEN_COUNT else ((n + 1) // 2)
    rows: List[Dict[str, str]] = []
    for i in range(n):
        is_ds = i < n_ds
        ser = "DEMON_SLAYER" if is_ds else "JUJUTSU_KAISEN"
        clip_num = (9100 + i) if is_ds else (9500 + (i - n_ds))
        cid = f"CLIP_{clip_num:04d}"
        f0 = 4 + (i % 5) * 4
        tid = f"{cid}_S2_F{f0:04d}_{f0 + 2:04d}_{f0 + 4:04d}"
        ent: Dict[str, str] = {
            "triplet_id": tid,
            "clip_id": cid,
            "Series_Group_ID": ser,
            "dev_split": "cal32",
            "step": "2",
            "idx_A": str(f0),
            "idx_B": str(f0 + 2),
            "idx_C": str(f0 + 4),
        }
        if include_crop_coords:
            ent["x0"] = str((i * 11) % (max_orig + 1))
            ent["y0"] = str((i * 13) % (max_orig + 1))
            ent["crop_size"] = str(cs)
        rows.append(ent)
    return validate_sterile_ctrl_seen_rows(
        rows,
        expected_count=n,
        enforce_exact_counts=(n == EXPECTED_CTRL_SEEN_COUNT),
    )


def derive_max_motion_crop_slices(
    motion_score: np.ndarray,
    crop_size: int,
) -> Tuple[slice, slice]:
    """Temukan jendela `crop_size × crop_size` deterministik berjumlah `motion_score` maksimum via integral image O(H*W).

    Digunakan HANYA untuk baris `ctrl_seen` pasca-G2 yang tidak memiliki koordinat `x0`/`y0` pada manifest;
    100% model-independen (hanya bergantung pada triplet `(A, B, C)`).
    """
    ms = np.asarray(motion_score, dtype=np.float64)
    if ms.ndim != 2 or ms.shape[0] <= 0 or ms.shape[1] <= 0:
        raise ValueError(f"motion_score wajib 2D non-kosong, diterima: {ms.shape}")
    if not np.all(np.isfinite(ms)):
        raise ValueError("motion_score mengandung nilai non-finite pada derive_max_motion_crop_slices.")
    h, w = int(ms.shape[0]), int(ms.shape[1])
    ch = min(h, int(crop_size))
    cw = min(w, int(crop_size))
    if ch <= 0 or cw <= 0:
        raise ValueError(f"crop_size tidak valid: {crop_size}")
    if ch == h and cw == w:
        return slice(0, h), slice(0, w)

    ii = np.pad(ms, ((1, 0), (1, 0)), mode="constant", constant_values=0.0).cumsum(axis=0).cumsum(axis=1)
    win_sums = ii[ch : h + 1, cw : w + 1] - ii[0 : h - ch + 1, cw : w + 1] - ii[ch : h + 1, 0 : w - cw + 1] + ii[0 : h - ch + 1, 0 : w - cw + 1]
    flat_idx = int(np.argmax(win_sums))
    best_y, best_x = divmod(flat_idx, int(win_sums.shape[1]))
    return slice(int(best_y), int(best_y + ch)), slice(int(best_x), int(best_x + cw))


# --------------------------------------------------------------------------- Spatial Geometry & Motion Partition (Pure NumPy)


def compute_distance_to_crop_px(
    hw: Tuple[int, int],
    sy: slice,
    sx: slice,
) -> Tuple[np.ndarray, np.ndarray]:
    """Hitung masker dalam-crop `(H, W)` bool dan jarak Euclidean eksak `(H, W)` float64 ke kotak crop.

    Untuk kotak crop diskret `[y0, y1 - 1] × [x0, x1 - 1]`:
      - Piksel di dalam crop memiliki `in_crop == True` dan `dist_px == 0.0`.
      - Piksel di luar crop memiliki `in_crop == False` dan
        `dist_px = sqrt(max(y0 - y, 0, y - (y1 - 1))^2 + max(x0 - x, 0, x - (x1 - 1))^2) >= 1.0`.
    """
    h, w = int(hw[0]), int(hw[1])
    if h <= 0 or w <= 0:
        raise ValueError(f"Dimensi hw tidak valid: {hw}")
    y0, y1, _ = sy.indices(h)
    x0, x1, _ = sx.indices(w)
    if y1 <= y0 or x1 <= x0:
        raise ValueError(f"Irisan crop kosong untuk hw={hw}: sy={sy}, sx={sx}")

    in_crop = np.zeros((h, w), dtype=bool)
    in_crop[y0:y1, x0:x1] = True

    ys = np.arange(h, dtype=np.float64)
    xs = np.arange(w, dtype=np.float64)
    dy = np.maximum(0.0, np.maximum(float(y0) - ys, ys - float(y1 - 1)))
    dx = np.maximum(0.0, np.maximum(float(x0) - xs, xs - float(x1 - 1)))
    dist_px = np.sqrt((dy[:, None] ** 2) + (dx[None, :] ** 2)).astype(np.float64)
    return in_crop, dist_px


def build_distance_bin_masks(
    in_crop_mask: np.ndarray,
    dist_px: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Bangun 5 masker bin jarak non-tumpang-tindih & menyeluruh:
    `inside_crop`, `outside_0_96`, `outside_96_192`, `outside_192_400`, `outside_gt_400`.
    """
    in_c = np.asarray(in_crop_mask, dtype=bool)
    d = np.asarray(dist_px, dtype=np.float64)
    if in_c.ndim != 2 or d.shape != in_c.shape:
        raise ValueError(f"Bentuk in_crop_mask={in_c.shape} dan dist_px={d.shape} harus 2D seragam.")
    if not np.all(np.isfinite(d)):
        raise ValueError("dist_px mengandung nilai non-finite.")
    if np.any(d < 0.0):
        raise ValueError("dist_px tidak boleh negatif.")

    out = ~in_c
    masks: Dict[str, np.ndarray] = {
        "inside_crop": in_c,
        "outside_0_96": out & (d > 0.0) & (d <= 96.0),
        "outside_96_192": out & (d > 96.0) & (d <= 192.0),
        "outside_192_400": out & (d > 192.0) & (d <= 400.0),
        "outside_gt_400": out & (d > 400.0),
    }

    # Verifikasi partisi eksak: setiap piksel masuk TEPAT 1 bin (0 overlap, 0 celah)
    cov = np.zeros(in_c.shape, dtype=np.int32)
    for nm in DISTANCE_BIN_NAMES:
        cov += masks[nm].astype(np.int32)
    if not np.all(cov == 1):
        n_overlap = int((cov > 1).sum())
        n_missing = int((cov == 0).sum())
        raise RuntimeError(
            f"Partisi bin jarak gagal (wajib saling lepas & menyeluruh): overlap={n_overlap}, missing={n_missing}."
        )
    return masks


def compute_pixel_motion_activity(
    img_a: np.ndarray,
    gt: np.ndarray,
    img_c: np.ndarray,
    *,
    motion_thresh: float = DEFAULT_MOTION_THRESH,
    strong_motion_thresh: float = DEFAULT_STRONG_MOTION_THRESH,
) -> Dict[str, Any]:
    """Hitung peta aktivitas gerak piksel temporal dari triplet `(A, B, C)` tanpa segmentasi karakter.

    Definisi utama:
      `motion_score(y, x) = max(mean_rgb(|A - C|), mean_rgb(|A - B|), mean_rgb(|B - C|))`
      - `static`: `motion_score < motion_thresh`
      - `moving`: `motion_score >= motion_thresh`

    Juga mengembalikan rincian sensitivitas 3 tingkat (`static`, `moderate_motion`, `strong_motion`)
    serta pembanding endpoint-only `|A - C|`.
    """
    m_thr = _validate_positive_finite_float(motion_thresh, "motion_thresh")
    s_thr = _validate_positive_finite_float(strong_motion_thresh, "strong_motion_thresh")
    if s_thr <= m_thr:
        raise ValueError(
            f"strong_motion_thresh ({s_thr}) wajib lebih besar dari motion_thresh ({m_thr})."
        )

    a = np.asarray(img_a, dtype=np.float32)
    b = np.asarray(gt, dtype=np.float32)
    c = np.asarray(img_c, dtype=np.float32)
    if a.ndim != 3 or a.shape[2] != 3 or b.shape != a.shape or c.shape != a.shape:
        raise ValueError(f"Bentuk triplet RGB tidak seragam: A={a.shape}, B={b.shape}, C={c.shape}")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b)) and np.all(np.isfinite(c))):
        raise ValueError("Triplet input mengandung nilai non-finite pada compute_pixel_motion_activity.")

    diff_ac = np.mean(np.abs(a - c), axis=2, dtype=np.float64)
    diff_ab = np.mean(np.abs(a - b), axis=2, dtype=np.float64)
    diff_bc = np.mean(np.abs(b - c), axis=2, dtype=np.float64)
    motion_score = np.maximum(diff_ac, np.maximum(diff_ab, diff_bc))

    static_mask = motion_score < m_thr
    moving_mask = ~static_mask

    tier_masks = {
        "static": static_mask,
        "moderate_motion": (motion_score >= m_thr) & (motion_score < s_thr),
        "strong_motion": motion_score >= s_thr,
    }
    endpoint_ac_masks = {
        "static": diff_ac < m_thr,
        "moving": diff_ac >= m_thr,
    }

    return {
        "motion_score": motion_score,
        "diff_ac": diff_ac,
        "primary_masks": {
            "static": static_mask,
            "moving": moving_mask,
        },
        "tier_masks": tier_masks,
        "endpoint_ac_masks": endpoint_ac_masks,
    }


def build_definitions_metadata(
    *,
    crop_size: int,
    motion_thresh: float,
    strong_motion_thresh: float,
) -> Dict[str, Any]:
    """Kembalikan spesifikasi eksplisit definisi clean mask, dClean, jarak, dan gerak."""
    return {
        "lpips_metric": {
            "mode": "full_frame_spatial_lpips",
            "evaluator_source": "scripts.precheck_v3.metrics_g1_v3.compute_spatial_lpips_map",
            "clean_mask_rule": f"base_lpips < {CLEAN_LPIPS_THRESH:.2f}",
            "damaged_mask_rule": f"base_lpips >= {CLEAN_LPIPS_THRESH:.2f}",
            "clean_lpips_thresh": float(CLEAN_LPIPS_THRESH),
            "recovered_rel_drop_thresh": float(RECOVERED_REL_DROP),
            "dclean_formula": "sum_{(i,y,x) in S & clean_i} (pred_lpips_i[y,x] - base_lpips_i[y,x]) / sum_i count(S_i & clean_i)",
            "dclean_weighting": "pixel_weighted_exact_float64",
            "contribution_formulas": {
                "contrib_to_full_frame_dclean": "bucket.clean_delta_sum / full_frame.n_clean_px",
                "contrib_to_outside_crop_dclean": "bucket.clean_delta_sum / outside_crop.n_clean_px",
                "delta_sum_share_of_full_frame": "bucket.clean_delta_sum / full_frame.clean_delta_sum",
                "delta_sum_share_of_outside_crop": "bucket.clean_delta_sum / outside_crop.clean_delta_sum",
            },
        },
        "distance_from_crop": {
            "crop_size": int(crop_size),
            "crop_box_source": "scripts.train_ifnet_anime_v3._g1_train_crop_slices (train_24 & ctrl_seen dengan x0/y0); derive_max_motion_crop_slices (ctrl_seen pasca-G2 tanpa x0/y0)",
            "metric": "exact_euclidean_l2_px_to_discrete_crop_rectangle",
            "formula": "sqrt(max(y0 - y, 0, y - (y1 - 1))^2 + max(x0 - x, 0, x - (x1 - 1))^2)",
            "non_overlapping": True,
            "exhaustive": True,
            "bins": [
                {"name": "inside_crop", "rule": "y0 <= y < y1 and x0 <= x < x1 (dist_px == 0)", "region": "inside"},
                {"name": "outside_0_96", "rule": "~in_crop and 0 < dist_px <= 96", "region": "outside"},
                {"name": "outside_96_192", "rule": "~in_crop and 96 < dist_px <= 192", "region": "outside"},
                {"name": "outside_192_400", "rule": "~in_crop and 192 < dist_px <= 400", "region": "outside"},
                {"name": "outside_gt_400", "rule": "~in_crop and dist_px > 400", "region": "outside"},
            ],
        },
        "motion": {
            "signal_name": "triplet_max_rgb_mad",
            "formula": "max(mean_rgb(|I_A - I_C|), mean_rgb(|I_A - I_B|), mean_rgb(|I_B - I_C|)) on [0, 1] RGB",
            "model_independent": True,
            "motion_thresh": float(motion_thresh),
            "motion_thresh_u8_equiv": float(motion_thresh * 255.0),
            "strong_motion_thresh": float(strong_motion_thresh),
            "strong_motion_thresh_u8_equiv": float(strong_motion_thresh * 255.0),
            "primary_bins": [
                {"name": "static", "rule": f"motion_score < {float(motion_thresh):.6g}"},
                {"name": "moving", "rule": f"motion_score >= {float(motion_thresh):.6g}"},
            ],
            "sensitivity_tiers": [
                {"name": "static", "rule": f"motion_score < {float(motion_thresh):.6g}"},
                {
                    "name": "moderate_motion",
                    "rule": f"{float(motion_thresh):.6g} <= motion_score < {float(strong_motion_thresh):.6g}",
                },
                {"name": "strong_motion", "rule": f"motion_score >= {float(strong_motion_thresh):.6g}"},
            ],
            "endpoint_sensitivity_signal": "mean_rgb(|I_A - I_C|) >= motion_thresh",
            "equates_motion_with_character_identity": False,
            "non_equivalence_notice": MOTION_NON_EQUIVALENCE_NOTICE,
        },
    }


# --------------------------------------------------------------------------- Sufficient-Statistics Accumulator


@dataclass
class _BucketAcc:
    n_total_px: int = 0
    n_clean_px: int = 0
    n_damaged_px: int = 0
    n_recovered_px: int = 0
    clean_delta_sum: float = 0.0
    base_lpips_clean_sum: float = 0.0
    pred_lpips_clean_sum: float = 0.0
    base_lpips_all_sum: float = 0.0
    pred_lpips_all_sum: float = 0.0

    def add_masked(
        self,
        region_mask: np.ndarray,
        clean_mask: np.ndarray,
        damaged_mask: np.ndarray,
        recovered_mask: np.ndarray,
        base_lp: np.ndarray,
        pred_lp: np.ndarray,
        delta_lp: np.ndarray,
    ) -> None:
        n_tot = int(region_mask.sum())
        if n_tot == 0:
            return
        self.n_total_px += n_tot
        self.base_lpips_all_sum += float(np.sum(base_lp[region_mask], dtype=np.float64))
        self.pred_lpips_all_sum += float(np.sum(pred_lp[region_mask], dtype=np.float64))

        c_m = region_mask & clean_mask
        n_c = int(c_m.sum())
        if n_c > 0:
            self.n_clean_px += n_c
            self.clean_delta_sum += float(np.sum(delta_lp[c_m], dtype=np.float64))
            self.base_lpips_clean_sum += float(np.sum(base_lp[c_m], dtype=np.float64))
            self.pred_lpips_clean_sum += float(np.sum(pred_lp[c_m], dtype=np.float64))

        d_m = region_mask & damaged_mask
        n_d = int(d_m.sum())
        if n_d > 0:
            self.n_damaged_px += n_d
            self.n_recovered_px += int((d_m & recovered_mask).sum())

    def merge(self, other: "_BucketAcc") -> None:
        self.n_total_px += int(other.n_total_px)
        self.n_clean_px += int(other.n_clean_px)
        self.n_damaged_px += int(other.n_damaged_px)
        self.n_recovered_px += int(other.n_recovered_px)
        self.clean_delta_sum += float(other.clean_delta_sum)
        self.base_lpips_clean_sum += float(other.base_lpips_clean_sum)
        self.pred_lpips_clean_sum += float(other.pred_lpips_clean_sum)
        self.base_lpips_all_sum += float(other.base_lpips_all_sum)
        self.pred_lpips_all_sum += float(other.pred_lpips_all_sum)

    def finalize(
        self,
        *,
        full_frame_n_clean: Optional[int] = None,
        full_frame_clean_delta_sum: Optional[float] = None,
        outside_n_clean: Optional[int] = None,
        outside_clean_delta_sum: Optional[float] = None,
        include_outside_shares: bool = False,
    ) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "n_total_px": int(self.n_total_px),
            "n_clean_px": int(self.n_clean_px),
            "n_damaged_px": int(self.n_damaged_px),
            "n_recovered_px": int(self.n_recovered_px),
            "clean_delta_sum": float(self.clean_delta_sum),
            "dclean": _safe_ratio(self.clean_delta_sum, float(self.n_clean_px)),
            "rec_all": _safe_ratio(float(self.n_recovered_px), float(self.n_damaged_px)),
            "base_lpips_clean_mean": _safe_ratio(self.base_lpips_clean_sum, float(self.n_clean_px)),
            "pred_lpips_clean_mean": _safe_ratio(self.pred_lpips_clean_sum, float(self.n_clean_px)),
            "base_lpips_all_mean": _safe_ratio(self.base_lpips_all_sum, float(self.n_total_px)),
            "pred_lpips_all_mean": _safe_ratio(self.pred_lpips_all_sum, float(self.n_total_px)),
        }
        if full_frame_n_clean is not None:
            out["pixel_share_of_full_frame"] = _safe_ratio(float(self.n_clean_px), float(full_frame_n_clean))
            out["contrib_to_full_frame_dclean"] = _safe_ratio(self.clean_delta_sum, float(full_frame_n_clean))
        if full_frame_clean_delta_sum is not None:
            out["delta_sum_share_of_full_frame"] = _safe_ratio(
                self.clean_delta_sum, float(full_frame_clean_delta_sum)
            )
        if include_outside_shares and outside_n_clean is not None:
            out["pixel_share_of_outside_crop"] = _safe_ratio(float(self.n_clean_px), float(outside_n_clean))
            out["contrib_to_outside_crop_dclean"] = _safe_ratio(self.clean_delta_sum, float(outside_n_clean))
            if outside_clean_delta_sum is not None:
                out["delta_sum_share_of_outside_crop"] = _safe_ratio(
                    self.clean_delta_sum, float(outside_clean_delta_sum)
                )
        return out


class _ModelDiagnosisAccumulator:
    """Akumulator seluruh statistik diagnosis untuk 1 model pada 24 triplet latih."""

    def __init__(self, label: str, model_meta: Mapping[str, Any]) -> None:
        self.label: str = str(label)
        self.model_meta: Dict[str, Any] = dict(model_meta)
        self.full_frame = _BucketAcc()
        self.inside_crop = _BucketAcc()
        self.outside_crop = _BucketAcc()
        self.by_distance: Dict[str, _BucketAcc] = {d: _BucketAcc() for d in DISTANCE_BIN_NAMES}
        self.by_motion: Dict[str, _BucketAcc] = {m: _BucketAcc() for m in MOTION_BIN_NAMES}
        self.by_motion_outside: Dict[str, _BucketAcc] = {m: _BucketAcc() for m in MOTION_BIN_NAMES}
        self.motion_x_distance: Dict[str, Dict[str, _BucketAcc]] = {
            m: {d: _BucketAcc() for d in DISTANCE_BIN_NAMES} for m in MOTION_BIN_NAMES
        }
        self.motion_tiers_x_distance: Dict[str, Dict[str, _BucketAcc]] = {
            t: {d: _BucketAcc() for d in DISTANCE_BIN_NAMES} for t in MOTION_TIER_NAMES
        }
        self.endpoint_ac_x_distance: Dict[str, Dict[str, _BucketAcc]] = {
            m: {d: _BucketAcc() for d in DISTANCE_BIN_NAMES} for m in MOTION_BIN_NAMES
        }
        self.per_series: Dict[str, Dict[str, Any]] = {}
        self.per_clip: Dict[str, Dict[str, Any]] = {}
        self.per_triplet: List[Dict[str, Any]] = []

        self.base_psnr_ff: List[float] = []
        self.pred_psnr_ff: List[float] = []
        self.dpsnr_ff: List[float] = []
        self.base_psnr_crop: List[float] = []
        self.pred_psnr_crop: List[float] = []
        self.dpsnr_crop: List[float] = []

    def _get_series_entry(self, series: str) -> Dict[str, Any]:
        if series not in self.per_series:
            self.per_series[series] = {
                "n_triplets": 0,
                "clip_ids": set(),
                "full_frame": _BucketAcc(),
                "inside_crop": _BucketAcc(),
                "outside_crop": _BucketAcc(),
                "by_distance": {d: _BucketAcc() for d in DISTANCE_BIN_NAMES},
                "by_motion": {m: _BucketAcc() for m in MOTION_BIN_NAMES},
                "by_motion_outside": {m: _BucketAcc() for m in MOTION_BIN_NAMES},
                "motion_x_distance": {m: {d: _BucketAcc() for d in DISTANCE_BIN_NAMES} for m in MOTION_BIN_NAMES},
                "dpsnr_crop": [],
                "dpsnr_ff": [],
            }
        return self.per_series[series]

    def _get_clip_entry(self, clip_id: str, series: str) -> Dict[str, Any]:
        if clip_id not in self.per_clip:
            self.per_clip[clip_id] = {
                "series": series,
                "triplet_ids": [],
                "full_frame": _BucketAcc(),
                "inside_crop": _BucketAcc(),
                "outside_crop": _BucketAcc(),
                "by_distance": {d: _BucketAcc() for d in DISTANCE_BIN_NAMES},
                "by_motion_outside": {m: _BucketAcc() for m in MOTION_BIN_NAMES},
                "dpsnr_crop": [],
                "dpsnr_ff": [],
            }
        return self.per_clip[clip_id]

    def add_triplet(
        self,
        *,
        row: Mapping[str, str],
        hw: Tuple[int, int],
        sy: slice,
        sx: slice,
        crop_box_source: str = "manifest_x0_y0",
        dist_masks: Mapping[str, np.ndarray],
        motion_info: Mapping[str, Any],
        gt: np.ndarray,
        base_pred: np.ndarray,
        pred: np.ndarray,
        base_lp: np.ndarray,
        pred_lp: np.ndarray,
        clean_mask: np.ndarray,
        damaged_mask: np.ndarray,
    ) -> None:
        tid = str(row["triplet_id"]).strip()
        cid = str(row["clip_id"]).strip().upper()
        series = str(row["Series_Group_ID"]).strip().upper()

        delta_lp = pred_lp.astype(np.float64) - base_lp.astype(np.float64)
        denom = np.maximum(base_lp.astype(np.float64), 1e-6)
        rel_drop = (base_lp.astype(np.float64) - pred_lp.astype(np.float64)) / denom
        recovered_mask = damaged_mask & (rel_drop >= float(RECOVERED_REL_DROP))

        bp_ff = _compute_psnr_db(base_pred, gt)
        pp_ff = _compute_psnr_db(pred, gt)
        dp_ff = pp_ff - bp_ff
        bp_crop = _compute_psnr_db(base_pred[sy, sx], gt[sy, sx])
        pp_crop = _compute_psnr_db(pred[sy, sx], gt[sy, sx])
        dp_crop = pp_crop - bp_crop
        if not all(math.isfinite(x) for x in (bp_ff, pp_ff, dp_ff, bp_crop, pp_crop, dp_crop)):
            raise RuntimeError(f"PSNR non-finite pada model={self.label}, triplet={tid}.")

        self.base_psnr_ff.append(bp_ff)
        self.pred_psnr_ff.append(pp_ff)
        self.dpsnr_ff.append(dp_ff)
        self.base_psnr_crop.append(bp_crop)
        self.pred_psnr_crop.append(pp_crop)
        self.dpsnr_crop.append(dp_crop)

        # Per-triplet accumulators built strictly from the 10-cell primary motion x distance partition
        t_mxd: Dict[str, Dict[str, _BucketAcc]] = {
            m: {d: _BucketAcc() for d in DISTANCE_BIN_NAMES} for m in MOTION_BIN_NAMES
        }
        primary_masks: Mapping[str, np.ndarray] = motion_info["primary_masks"]
        for m_name in MOTION_BIN_NAMES:
            m_mask = primary_masks[m_name]
            for d_name in DISTANCE_BIN_NAMES:
                cell_mask = m_mask & dist_masks[d_name]
                t_mxd[m_name][d_name].add_masked(
                    cell_mask, clean_mask, damaged_mask, recovered_mask, base_lp, pred_lp, delta_lp
                )

        # Secondary sensitivity tables (3 motion tiers & endpoint |A-C|)
        tier_masks: Mapping[str, np.ndarray] = motion_info["tier_masks"]
        for t_name in MOTION_TIER_NAMES:
            t_mask = tier_masks[t_name]
            for d_name in DISTANCE_BIN_NAMES:
                self.motion_tiers_x_distance[t_name][d_name].add_masked(
                    t_mask & dist_masks[d_name],
                    clean_mask,
                    damaged_mask,
                    recovered_mask,
                    base_lp,
                    pred_lp,
                    delta_lp,
                )

        ac_masks: Mapping[str, np.ndarray] = motion_info["endpoint_ac_masks"]
        for m_name in MOTION_BIN_NAMES:
            ac_mask = ac_masks[m_name]
            for d_name in DISTANCE_BIN_NAMES:
                self.endpoint_ac_x_distance[m_name][d_name].add_masked(
                    ac_mask & dist_masks[d_name],
                    clean_mask,
                    damaged_mask,
                    recovered_mask,
                    base_lp,
                    pred_lp,
                    delta_lp,
                )

        # Direct full-frame / inside / outside verification accumulators on raw masks (independent of cells!)
        all_ones = np.ones(hw, dtype=bool)
        in_crop = dist_masks["inside_crop"]
        out_crop = ~in_crop

        t_ff = _BucketAcc()
        t_in = _BucketAcc()
        t_out = _BucketAcc()
        t_ff.add_masked(all_ones, clean_mask, damaged_mask, recovered_mask, base_lp, pred_lp, delta_lp)
        t_in.add_masked(in_crop, clean_mask, damaged_mask, recovered_mask, base_lp, pred_lp, delta_lp)
        t_out.add_masked(out_crop, clean_mask, damaged_mask, recovered_mask, base_lp, pred_lp, delta_lp)

        t_by_dist: Dict[str, _BucketAcc] = {d: _BucketAcc() for d in DISTANCE_BIN_NAMES}
        t_by_mot: Dict[str, _BucketAcc] = {m: _BucketAcc() for m in MOTION_BIN_NAMES}
        t_by_mot_out: Dict[str, _BucketAcc] = {m: _BucketAcc() for m in MOTION_BIN_NAMES}
        for d_name in DISTANCE_BIN_NAMES:
            t_by_dist[d_name].add_masked(
                dist_masks[d_name], clean_mask, damaged_mask, recovered_mask, base_lp, pred_lp, delta_lp
            )
        for m_name in MOTION_BIN_NAMES:
            t_by_mot[m_name].add_masked(
                primary_masks[m_name], clean_mask, damaged_mask, recovered_mask, base_lp, pred_lp, delta_lp
            )
            t_by_mot_out[m_name].add_masked(
                primary_masks[m_name] & out_crop, clean_mask, damaged_mask, recovered_mask, base_lp, pred_lp, delta_lp
            )

        # Merge into global accumulators
        self.full_frame.merge(t_ff)
        self.inside_crop.merge(t_in)
        self.outside_crop.merge(t_out)
        for d_name in DISTANCE_BIN_NAMES:
            self.by_distance[d_name].merge(t_by_dist[d_name])
        for m_name in MOTION_BIN_NAMES:
            self.by_motion[m_name].merge(t_by_mot[m_name])
            self.by_motion_outside[m_name].merge(t_by_mot_out[m_name])
            for d_name in DISTANCE_BIN_NAMES:
                self.motion_x_distance[m_name][d_name].merge(t_mxd[m_name][d_name])

        # Merge into per-series
        se = self._get_series_entry(series)
        se["n_triplets"] += 1
        se["clip_ids"].add(cid)
        se["full_frame"].merge(t_ff)
        se["inside_crop"].merge(t_in)
        se["outside_crop"].merge(t_out)
        se["dpsnr_crop"].append(dp_crop)
        se["dpsnr_ff"].append(dp_ff)
        for d_name in DISTANCE_BIN_NAMES:
            se["by_distance"][d_name].merge(t_by_dist[d_name])
        for m_name in MOTION_BIN_NAMES:
            se["by_motion"][m_name].merge(t_by_mot[m_name])
            se["by_motion_outside"][m_name].merge(t_by_mot_out[m_name])
            for d_name in DISTANCE_BIN_NAMES:
                se["motion_x_distance"][m_name][d_name].merge(t_mxd[m_name][d_name])

        # Merge into per-clip
        ce = self._get_clip_entry(cid, series)
        ce["triplet_ids"].append(tid)
        ce["full_frame"].merge(t_ff)
        ce["inside_crop"].merge(t_in)
        ce["outside_crop"].merge(t_out)
        ce["dpsnr_crop"].append(dp_crop)
        ce["dpsnr_ff"].append(dp_ff)
        for d_name in DISTANCE_BIN_NAMES:
            ce["by_distance"][d_name].merge(t_by_dist[d_name])
        for m_name in MOTION_BIN_NAMES:
            ce["by_motion_outside"][m_name].merge(t_by_mot_out[m_name])

        y0, y1, _ = sy.indices(hw[0])
        x0, x1, _ = sx.indices(hw[1])
        self.per_triplet.append(
            {
                "triplet_id": tid,
                "clip_id": cid,
                "series": series,
                "hw": [int(hw[0]), int(hw[1])],
                "crop_box": {
                    "x0": int(x0),
                    "y0": int(y0),
                    "x1": int(x1),
                    "y1": int(y1),
                    "width": int(x1 - x0),
                    "height": int(y1 - y0),
                    "source": str(crop_box_source),
                },
                "delta_psnr_full_frame_db": float(dp_ff),
                "delta_psnr_inside_crop_db": float(dp_crop),
                "full_frame": t_ff.finalize(),
                "inside_crop": t_in.finalize(
                    full_frame_n_clean=t_ff.n_clean_px,
                    full_frame_clean_delta_sum=t_ff.clean_delta_sum,
                ),
                "outside_crop": t_out.finalize(
                    full_frame_n_clean=t_ff.n_clean_px,
                    full_frame_clean_delta_sum=t_ff.clean_delta_sum,
                    outside_n_clean=t_out.n_clean_px,
                    outside_clean_delta_sum=t_out.clean_delta_sum,
                    include_outside_shares=True,
                ),
                "by_distance": {
                    d_name: t_by_dist[d_name].finalize(
                        full_frame_n_clean=t_ff.n_clean_px,
                        full_frame_clean_delta_sum=t_ff.clean_delta_sum,
                        outside_n_clean=(t_out.n_clean_px if d_name != "inside_crop" else None),
                        outside_clean_delta_sum=(t_out.clean_delta_sum if d_name != "inside_crop" else None),
                        include_outside_shares=(d_name != "inside_crop"),
                    )
                    for d_name in DISTANCE_BIN_NAMES
                },
                "by_motion_outside_crop": {
                    m_name: t_by_mot_out[m_name].finalize(
                        full_frame_n_clean=t_ff.n_clean_px,
                        full_frame_clean_delta_sum=t_ff.clean_delta_sum,
                        outside_n_clean=t_out.n_clean_px,
                        outside_clean_delta_sum=t_out.clean_delta_sum,
                        include_outside_shares=True,
                    )
                    for m_name in MOTION_BIN_NAMES
                },
                "motion_x_distance": {
                    m_name: {
                        d_name: t_mxd[m_name][d_name].finalize(
                            full_frame_n_clean=t_ff.n_clean_px,
                            full_frame_clean_delta_sum=t_ff.clean_delta_sum,
                            outside_n_clean=(t_out.n_clean_px if d_name != "inside_crop" else None),
                            outside_clean_delta_sum=(t_out.clean_delta_sum if d_name != "inside_crop" else None),
                            include_outside_shares=(d_name != "inside_crop"),
                        )
                        for d_name in DISTANCE_BIN_NAMES
                    }
                    for m_name in MOTION_BIN_NAMES
                },
            }
        )

    def finalize(self) -> Dict[str, Any]:
        ff_n_clean = int(self.full_frame.n_clean_px)
        ff_delta_sum = float(self.full_frame.clean_delta_sum)
        out_n_clean = int(self.outside_crop.n_clean_px)
        out_delta_sum = float(self.outside_crop.clean_delta_sum)

        full_frame_dict = self.full_frame.finalize(
            full_frame_n_clean=ff_n_clean,
            full_frame_clean_delta_sum=ff_delta_sum,
        )
        full_frame_dict["base_psnr_db"] = float(np.mean(self.base_psnr_ff, dtype=np.float64)) if self.base_psnr_ff else None
        full_frame_dict["pred_psnr_db"] = float(np.mean(self.pred_psnr_ff, dtype=np.float64)) if self.pred_psnr_ff else None
        full_frame_dict["delta_psnr_db"] = float(np.mean(self.dpsnr_ff, dtype=np.float64)) if self.dpsnr_ff else None

        inside_dict = self.inside_crop.finalize(
            full_frame_n_clean=ff_n_clean,
            full_frame_clean_delta_sum=ff_delta_sum,
        )
        inside_dict["base_psnr_db"] = float(np.mean(self.base_psnr_crop, dtype=np.float64)) if self.base_psnr_crop else None
        inside_dict["pred_psnr_db"] = float(np.mean(self.pred_psnr_crop, dtype=np.float64)) if self.pred_psnr_crop else None
        inside_dict["delta_psnr_db"] = float(np.mean(self.dpsnr_crop, dtype=np.float64)) if self.dpsnr_crop else None

        outside_dict = self.outside_crop.finalize(
            full_frame_n_clean=ff_n_clean,
            full_frame_clean_delta_sum=ff_delta_sum,
            outside_n_clean=out_n_clean,
            outside_clean_delta_sum=out_delta_sum,
            include_outside_shares=True,
        )

        by_dist_dict = {
            d_name: self.by_distance[d_name].finalize(
                full_frame_n_clean=ff_n_clean,
                full_frame_clean_delta_sum=ff_delta_sum,
                outside_n_clean=(out_n_clean if d_name != "inside_crop" else None),
                outside_clean_delta_sum=(out_delta_sum if d_name != "inside_crop" else None),
                include_outside_shares=(d_name != "inside_crop"),
            )
            for d_name in DISTANCE_BIN_NAMES
        }
        by_mot_dict = {
            m_name: self.by_motion[m_name].finalize(
                full_frame_n_clean=ff_n_clean,
                full_frame_clean_delta_sum=ff_delta_sum,
            )
            for m_name in MOTION_BIN_NAMES
        }
        by_mot_out_dict = {
            m_name: self.by_motion_outside[m_name].finalize(
                full_frame_n_clean=ff_n_clean,
                full_frame_clean_delta_sum=ff_delta_sum,
                outside_n_clean=out_n_clean,
                outside_clean_delta_sum=out_delta_sum,
                include_outside_shares=True,
            )
            for m_name in MOTION_BIN_NAMES
        }
        mxd_dict = {
            m_name: {
                d_name: self.motion_x_distance[m_name][d_name].finalize(
                    full_frame_n_clean=ff_n_clean,
                    full_frame_clean_delta_sum=ff_delta_sum,
                    outside_n_clean=(out_n_clean if d_name != "inside_crop" else None),
                    outside_clean_delta_sum=(out_delta_sum if d_name != "inside_crop" else None),
                    include_outside_shares=(d_name != "inside_crop"),
                )
                for d_name in DISTANCE_BIN_NAMES
            }
            for m_name in MOTION_BIN_NAMES
        }
        tiers_x_dist_dict = {
            t_name: {
                d_name: self.motion_tiers_x_distance[t_name][d_name].finalize(
                    full_frame_n_clean=ff_n_clean,
                    full_frame_clean_delta_sum=ff_delta_sum,
                    outside_n_clean=(out_n_clean if d_name != "inside_crop" else None),
                    outside_clean_delta_sum=(out_delta_sum if d_name != "inside_crop" else None),
                    include_outside_shares=(d_name != "inside_crop"),
                )
                for d_name in DISTANCE_BIN_NAMES
            }
            for t_name in MOTION_TIER_NAMES
        }
        endpoint_ac_dict = {
            m_name: {
                d_name: self.endpoint_ac_x_distance[m_name][d_name].finalize(
                    full_frame_n_clean=ff_n_clean,
                    full_frame_clean_delta_sum=ff_delta_sum,
                    outside_n_clean=(out_n_clean if d_name != "inside_crop" else None),
                    outside_clean_delta_sum=(out_delta_sum if d_name != "inside_crop" else None),
                    include_outside_shares=(d_name != "inside_crop"),
                )
                for d_name in DISTANCE_BIN_NAMES
            }
            for m_name in MOTION_BIN_NAMES
        }

        per_series_dict: Dict[str, Any] = {}
        for ser_name in sorted(self.per_series.keys()):
            se = self.per_series[ser_name]
            s_ff = se["full_frame"]
            s_out = se["outside_crop"]
            per_series_dict[ser_name] = {
                "n_triplets": int(se["n_triplets"]),
                "n_clips": len(se["clip_ids"]),
                "clip_ids": sorted(se["clip_ids"]),
                "delta_psnr_inside_crop_db": float(np.mean(se["dpsnr_crop"], dtype=np.float64)),
                "delta_psnr_full_frame_db": float(np.mean(se["dpsnr_ff"], dtype=np.float64)),
                "full_frame": s_ff.finalize(
                    full_frame_n_clean=ff_n_clean,
                    full_frame_clean_delta_sum=ff_delta_sum,
                ),
                "inside_crop": se["inside_crop"].finalize(
                    full_frame_n_clean=ff_n_clean,
                    full_frame_clean_delta_sum=ff_delta_sum,
                ),
                "outside_crop": s_out.finalize(
                    full_frame_n_clean=ff_n_clean,
                    full_frame_clean_delta_sum=ff_delta_sum,
                    outside_n_clean=out_n_clean,
                    outside_clean_delta_sum=out_delta_sum,
                    include_outside_shares=True,
                ),
                "by_distance": {
                    d_name: se["by_distance"][d_name].finalize(
                        full_frame_n_clean=s_ff.n_clean_px,
                        full_frame_clean_delta_sum=s_ff.clean_delta_sum,
                        outside_n_clean=(s_out.n_clean_px if d_name != "inside_crop" else None),
                        outside_clean_delta_sum=(s_out.clean_delta_sum if d_name != "inside_crop" else None),
                        include_outside_shares=(d_name != "inside_crop"),
                    )
                    for d_name in DISTANCE_BIN_NAMES
                },
                "by_motion": {
                    m_name: se["by_motion"][m_name].finalize(
                        full_frame_n_clean=s_ff.n_clean_px,
                        full_frame_clean_delta_sum=s_ff.clean_delta_sum,
                    )
                    for m_name in MOTION_BIN_NAMES
                },
                "by_motion_outside_crop": {
                    m_name: se["by_motion_outside"][m_name].finalize(
                        full_frame_n_clean=s_ff.n_clean_px,
                        full_frame_clean_delta_sum=s_ff.clean_delta_sum,
                        outside_n_clean=s_out.n_clean_px,
                        outside_clean_delta_sum=s_out.clean_delta_sum,
                        include_outside_shares=True,
                    )
                    for m_name in MOTION_BIN_NAMES
                },
                "motion_x_distance": {
                    m_name: {
                        d_name: se["motion_x_distance"][m_name][d_name].finalize(
                            full_frame_n_clean=s_ff.n_clean_px,
                            full_frame_clean_delta_sum=s_ff.clean_delta_sum,
                            outside_n_clean=(s_out.n_clean_px if d_name != "inside_crop" else None),
                            outside_clean_delta_sum=(s_out.clean_delta_sum if d_name != "inside_crop" else None),
                            include_outside_shares=(d_name != "inside_crop"),
                        )
                        for d_name in DISTANCE_BIN_NAMES
                    }
                    for m_name in MOTION_BIN_NAMES
                },
            }

        per_clip_dict: Dict[str, Any] = {}
        for cid in sorted(self.per_clip.keys()):
            ce = self.per_clip[cid]
            c_ff = ce["full_frame"]
            c_out = ce["outside_crop"]
            per_clip_dict[cid] = {
                "series": ce["series"],
                "n_triplets": len(ce["triplet_ids"]),
                "triplet_ids": list(ce["triplet_ids"]),
                "delta_psnr_inside_crop_db": float(np.mean(ce["dpsnr_crop"], dtype=np.float64)),
                "delta_psnr_full_frame_db": float(np.mean(ce["dpsnr_ff"], dtype=np.float64)),
                "full_frame": c_ff.finalize(
                    full_frame_n_clean=ff_n_clean,
                    full_frame_clean_delta_sum=ff_delta_sum,
                ),
                "inside_crop": ce["inside_crop"].finalize(
                    full_frame_n_clean=ff_n_clean,
                    full_frame_clean_delta_sum=ff_delta_sum,
                ),
                "outside_crop": c_out.finalize(
                    full_frame_n_clean=ff_n_clean,
                    full_frame_clean_delta_sum=ff_delta_sum,
                    outside_n_clean=out_n_clean,
                    outside_clean_delta_sum=out_delta_sum,
                    include_outside_shares=True,
                ),
                "by_distance": {
                    d_name: ce["by_distance"][d_name].finalize(
                        full_frame_n_clean=c_ff.n_clean_px,
                        full_frame_clean_delta_sum=c_ff.clean_delta_sum,
                        outside_n_clean=(c_out.n_clean_px if d_name != "inside_crop" else None),
                        outside_clean_delta_sum=(c_out.clean_delta_sum if d_name != "inside_crop" else None),
                        include_outside_shares=(d_name != "inside_crop"),
                    )
                    for d_name in DISTANCE_BIN_NAMES
                },
                "by_motion_outside_crop": {
                    m_name: ce["by_motion_outside"][m_name].finalize(
                        full_frame_n_clean=c_ff.n_clean_px,
                        full_frame_clean_delta_sum=c_ff.clean_delta_sum,
                        outside_n_clean=c_out.n_clean_px,
                        outside_clean_delta_sum=c_out.clean_delta_sum,
                        include_outside_shares=True,
                    )
                    for m_name in MOTION_BIN_NAMES
                },
            }

        # Ringkasan jarak dekat (0-192) vs jauh (>192) & jauh-bergerak di luar crop (selaras tabel keputusan R2)
        near_acc = _BucketAcc()
        near_acc.merge(self.by_distance["outside_0_96"])
        near_acc.merge(self.by_distance["outside_96_192"])
        far_acc = _BucketAcc()
        far_acc.merge(self.by_distance["outside_192_400"])
        far_acc.merge(self.by_distance["outside_gt_400"])
        far_moving_acc = _BucketAcc()
        far_moving_acc.merge(self.motion_x_distance["moving"]["outside_192_400"])
        far_moving_acc.merge(self.motion_x_distance["moving"]["outside_gt_400"])
        near_moving_acc = _BucketAcc()
        near_moving_acc.merge(self.motion_x_distance["moving"]["outside_0_96"])
        near_moving_acc.merge(self.motion_x_distance["moving"]["outside_96_192"])

        outside_summary = {
            "outside_near_0_192": near_acc.finalize(
                full_frame_n_clean=ff_n_clean,
                full_frame_clean_delta_sum=ff_delta_sum,
                outside_n_clean=out_n_clean,
                outside_clean_delta_sum=out_delta_sum,
                include_outside_shares=True,
            ),
            "outside_far_gt_192": far_acc.finalize(
                full_frame_n_clean=ff_n_clean,
                full_frame_clean_delta_sum=ff_delta_sum,
                outside_n_clean=out_n_clean,
                outside_clean_delta_sum=out_delta_sum,
                include_outside_shares=True,
            ),
            "outside_far_gt_192_moving": far_moving_acc.finalize(
                full_frame_n_clean=ff_n_clean,
                full_frame_clean_delta_sum=ff_delta_sum,
                outside_n_clean=out_n_clean,
                outside_clean_delta_sum=out_delta_sum,
                include_outside_shares=True,
            ),
            "outside_near_0_192_moving": near_moving_acc.finalize(
                full_frame_n_clean=ff_n_clean,
                full_frame_clean_delta_sum=ff_delta_sum,
                outside_n_clean=out_n_clean,
                outside_clean_delta_sum=out_delta_sum,
                include_outside_shares=True,
            ),
        }

        return {
            "label": self.label,
            "metadata": dict(self.model_meta),
            "n_triplets": len(self.per_triplet),
            "n_clips": len(self.per_clip),
            "full_frame": full_frame_dict,
            "inside_crop": inside_dict,
            "outside_crop": outside_dict,
            "by_distance": by_dist_dict,
            "by_motion": by_mot_dict,
            "by_motion_outside_crop": by_mot_out_dict,
            "motion_x_distance": mxd_dict,
            "motion_tiers_x_distance": tiers_x_dist_dict,
            "endpoint_ac_x_distance": endpoint_ac_dict,
            "outside_crop_summary": outside_summary,
            "per_series": per_series_dict,
            "per_clip": per_clip_dict,
            "per_triplet": list(self.per_triplet),
        }


# --------------------------------------------------------------------------- Fail-Closed Aggregate Reconciliation


def _check_int_equal(name: str, lhs: int, rhs: int) -> Dict[str, Any]:
    diff = abs(int(lhs) - int(rhs))
    return {
        "name": name,
        "lhs": int(lhs),
        "rhs": int(rhs),
        "abs_diff": int(diff),
        "tol": 0,
        "ok": bool(diff == 0),
    }


def _check_float_close(name: str, lhs: Optional[float], rhs: Optional[float], tol: float) -> Dict[str, Any]:
    if lhs is None and rhs is None:
        return {"name": name, "lhs": None, "rhs": None, "abs_diff": 0.0, "tol": float(tol), "ok": True}
    if lhs is None or rhs is None:
        return {"name": name, "lhs": lhs, "rhs": rhs, "abs_diff": None, "tol": float(tol), "ok": False}
    fl = float(lhs)
    fr = float(rhs)
    if (not math.isfinite(fl)) or (not math.isfinite(fr)):
        return {"name": name, "lhs": fl, "rhs": fr, "abs_diff": None, "tol": float(tol), "ok": False}
    diff = abs(fl - fr)
    return {
        "name": name,
        "lhs": fl,
        "rhs": fr,
        "abs_diff": diff,
        "tol": float(tol),
        "ok": bool(diff <= float(tol)),
    }


def reconcile_model_aggregates(
    model_report: Mapping[str, Any],
    *,
    sum_tol: float = RECON_SUM_TOL,
    mean_tol: float = RECON_MEAN_TOL,
    check_zero_delta: bool = False,
    strict: bool = True,
) -> Dict[str, Any]:
    """Verifikasi rekonsiliasi agregat eksak seluruh tabel diagnosis untuk 1 model (fail-closed)."""
    ff = model_report["full_frame"]
    inc = model_report["inside_crop"]
    outc = model_report["outside_crop"]
    by_d = model_report["by_distance"]
    by_m = model_report["by_motion"]
    by_mo = model_report["by_motion_outside_crop"]
    mxd = model_report["motion_x_distance"]
    tiers = model_report["motion_tiers_x_distance"]
    per_s = model_report["per_series"]
    per_c = model_report["per_clip"]
    per_t = model_report["per_triplet"]

    checks: List[Dict[str, Any]] = []

    # 1. Konservasi total piksel: clean + damaged == total & 10 sel gerak x jarak == full_frame
    checks.append(
        _check_int_equal(
            "ff_clean_plus_damaged_eq_total",
            int(ff["n_clean_px"]) + int(ff["n_damaged_px"]),
            int(ff["n_total_px"]),
        )
    )
    mxd_tot = sum(int(mxd[m][d]["n_total_px"]) for m in MOTION_BIN_NAMES for d in DISTANCE_BIN_NAMES)
    mxd_cln = sum(int(mxd[m][d]["n_clean_px"]) for m in MOTION_BIN_NAMES for d in DISTANCE_BIN_NAMES)
    mxd_dmg = sum(int(mxd[m][d]["n_damaged_px"]) for m in MOTION_BIN_NAMES for d in DISTANCE_BIN_NAMES)
    mxd_sum = sum(float(mxd[m][d]["clean_delta_sum"]) for m in MOTION_BIN_NAMES for d in DISTANCE_BIN_NAMES)
    checks.append(_check_int_equal("mxd_total_px_eq_ff", mxd_tot, int(ff["n_total_px"])))
    checks.append(_check_int_equal("mxd_clean_px_eq_ff", mxd_cln, int(ff["n_clean_px"])))
    checks.append(_check_int_equal("mxd_damaged_px_eq_ff", mxd_dmg, int(ff["n_damaged_px"])))
    checks.append(_check_float_close("mxd_clean_delta_sum_eq_ff", mxd_sum, float(ff["clean_delta_sum"]), sum_tol))

    if int(ff["n_clean_px"]) > 0:
        mxd_contrib = sum(
            float(mxd[m][d]["contrib_to_full_frame_dclean"])
            for m in MOTION_BIN_NAMES
            for d in DISTANCE_BIN_NAMES
        )
        checks.append(_check_float_close("mxd_contrib_eq_ff_dclean", mxd_contrib, ff["dclean"], mean_tol))

    # 2. Konservasi inside_crop + outside_crop == full_frame
    checks.append(
        _check_int_equal(
            "inside_plus_outside_clean_px_eq_ff",
            int(inc["n_clean_px"]) + int(outc["n_clean_px"]),
            int(ff["n_clean_px"]),
        )
    )
    checks.append(
        _check_float_close(
            "inside_plus_outside_delta_sum_eq_ff",
            float(inc["clean_delta_sum"]) + float(outc["clean_delta_sum"]),
            float(ff["clean_delta_sum"]),
            sum_tol,
        )
    )
    if int(ff["n_clean_px"]) > 0 and int(inc["n_clean_px"]) > 0 and int(outc["n_clean_px"]) > 0:
        weighted_dclean = (
            float(inc["n_clean_px"]) * float(inc["dclean"])
            + float(outc["n_clean_px"]) * float(outc["dclean"])
        ) / float(ff["n_clean_px"])
        checks.append(_check_float_close("weighted_inside_outside_dclean_eq_ff", weighted_dclean, ff["dclean"], mean_tol))

    # 3. Konservasi 8 sel luar crop (2 gerak x 4 jarak luar) == outside_crop
    mxd_out_cln = sum(int(mxd[m][d]["n_clean_px"]) for m in MOTION_BIN_NAMES for d in OUTSIDE_DISTANCE_BIN_NAMES)
    mxd_out_sum = sum(float(mxd[m][d]["clean_delta_sum"]) for m in MOTION_BIN_NAMES for d in OUTSIDE_DISTANCE_BIN_NAMES)
    checks.append(_check_int_equal("mxd_outside_clean_px_eq_outside", mxd_out_cln, int(outc["n_clean_px"])))
    checks.append(
        _check_float_close(
            "mxd_outside_delta_sum_eq_outside",
            mxd_out_sum,
            float(outc["clean_delta_sum"]),
            sum_tol,
        )
    )
    if int(outc["n_clean_px"]) > 0:
        mxd_out_contrib = sum(
            float(mxd[m][d]["contrib_to_outside_crop_dclean"])
            for m in MOTION_BIN_NAMES
            for d in OUTSIDE_DISTANCE_BIN_NAMES
        )
        checks.append(
            _check_float_close("mxd_outside_contrib_eq_outside_dclean", mxd_out_contrib, outc["dclean"], mean_tol)
        )

    # 4. Marginal jarak & gerak == full_frame / outside_crop
    checks.append(
        _check_int_equal(
            "by_distance_clean_px_eq_ff",
            sum(int(by_d[d]["n_clean_px"]) for d in DISTANCE_BIN_NAMES),
            int(ff["n_clean_px"]),
        )
    )
    checks.append(
        _check_float_close(
            "by_distance_delta_sum_eq_ff",
            sum(float(by_d[d]["clean_delta_sum"]) for d in DISTANCE_BIN_NAMES),
            float(ff["clean_delta_sum"]),
            sum_tol,
        )
    )
    checks.append(
        _check_int_equal(
            "by_motion_clean_px_eq_ff",
            sum(int(by_m[m]["n_clean_px"]) for m in MOTION_BIN_NAMES),
            int(ff["n_clean_px"]),
        )
    )
    checks.append(
        _check_float_close(
            "by_motion_delta_sum_eq_ff",
            sum(float(by_m[m]["clean_delta_sum"]) for m in MOTION_BIN_NAMES),
            float(ff["clean_delta_sum"]),
            sum_tol,
        )
    )
    checks.append(
        _check_int_equal(
            "by_motion_outside_clean_px_eq_outside",
            sum(int(by_mo[m]["n_clean_px"]) for m in MOTION_BIN_NAMES),
            int(outc["n_clean_px"]),
        )
    )
    checks.append(
        _check_float_close(
            "by_motion_outside_delta_sum_eq_outside",
            sum(float(by_mo[m]["clean_delta_sum"]) for m in MOTION_BIN_NAMES),
            float(outc["clean_delta_sum"]),
            sum_tol,
        )
    )

    # 5. Konservasi sensitivitas 3 tingkat gerak (moderate + strong == moving)
    tier_cln = sum(int(tiers[t][d]["n_clean_px"]) for t in MOTION_TIER_NAMES for d in DISTANCE_BIN_NAMES)
    tier_sum = sum(float(tiers[t][d]["clean_delta_sum"]) for t in MOTION_TIER_NAMES for d in DISTANCE_BIN_NAMES)
    checks.append(_check_int_equal("motion_tiers_clean_px_eq_ff", tier_cln, int(ff["n_clean_px"])))
    checks.append(_check_float_close("motion_tiers_delta_sum_eq_ff", tier_sum, float(ff["clean_delta_sum"]), sum_tol))

    # 6. Konservasi per_series == full_frame & outside_crop
    ser_ff_cln = sum(int(v["full_frame"]["n_clean_px"]) for v in per_s.values())
    ser_ff_sum = sum(float(v["full_frame"]["clean_delta_sum"]) for v in per_s.values())
    ser_out_cln = sum(int(v["outside_crop"]["n_clean_px"]) for v in per_s.values())
    ser_out_sum = sum(float(v["outside_crop"]["clean_delta_sum"]) for v in per_s.values())
    checks.append(_check_int_equal("per_series_ff_clean_px_eq_ff", ser_ff_cln, int(ff["n_clean_px"])))
    checks.append(_check_float_close("per_series_ff_delta_sum_eq_ff", ser_ff_sum, float(ff["clean_delta_sum"]), sum_tol))
    checks.append(_check_int_equal("per_series_outside_clean_px_eq_outside", ser_out_cln, int(outc["n_clean_px"])))
    checks.append(
        _check_float_close(
            "per_series_outside_delta_sum_eq_outside",
            ser_out_sum,
            float(outc["clean_delta_sum"]),
            sum_tol,
        )
    )
    if int(ff["n_clean_px"]) > 0:
        ser_ff_contrib = sum(float(v["full_frame"]["contrib_to_full_frame_dclean"]) for v in per_s.values())
        checks.append(_check_float_close("per_series_ff_contrib_eq_ff_dclean", ser_ff_contrib, ff["dclean"], mean_tol))
    if int(outc["n_clean_px"]) > 0:
        ser_out_contrib = sum(float(v["outside_crop"]["contrib_to_outside_crop_dclean"]) for v in per_s.values())
        checks.append(
            _check_float_close("per_series_outside_contrib_eq_outside_dclean", ser_out_contrib, outc["dclean"], mean_tol)
        )

    # 7. Konservasi per_clip == full_frame & outside_crop
    clip_ff_cln = sum(int(v["full_frame"]["n_clean_px"]) for v in per_c.values())
    clip_ff_sum = sum(float(v["full_frame"]["clean_delta_sum"]) for v in per_c.values())
    clip_out_cln = sum(int(v["outside_crop"]["n_clean_px"]) for v in per_c.values())
    clip_out_sum = sum(float(v["outside_crop"]["clean_delta_sum"]) for v in per_c.values())
    checks.append(_check_int_equal("per_clip_ff_clean_px_eq_ff", clip_ff_cln, int(ff["n_clean_px"])))
    checks.append(_check_float_close("per_clip_ff_delta_sum_eq_ff", clip_ff_sum, float(ff["clean_delta_sum"]), sum_tol))
    checks.append(_check_int_equal("per_clip_outside_clean_px_eq_outside", clip_out_cln, int(outc["n_clean_px"])))
    checks.append(
        _check_float_close(
            "per_clip_outside_delta_sum_eq_outside",
            clip_out_sum,
            float(outc["clean_delta_sum"]),
            sum_tol,
        )
    )
    if int(ff["n_clean_px"]) > 0:
        clip_ff_contrib = sum(float(v["full_frame"]["contrib_to_full_frame_dclean"]) for v in per_c.values())
        checks.append(_check_float_close("per_clip_ff_contrib_eq_ff_dclean", clip_ff_contrib, ff["dclean"], mean_tol))
    if int(outc["n_clean_px"]) > 0:
        clip_out_contrib = sum(float(v["outside_crop"]["contrib_to_outside_crop_dclean"]) for v in per_c.values())
        checks.append(
            _check_float_close("per_clip_outside_contrib_eq_outside_dclean", clip_out_contrib, outc["dclean"], mean_tol)
        )

    # 8. Konservasi per_triplet == full_frame
    trip_ff_cln = sum(int(t["full_frame"]["n_clean_px"]) for t in per_t)
    trip_ff_sum = sum(float(t["full_frame"]["clean_delta_sum"]) for t in per_t)
    checks.append(_check_int_equal("per_triplet_ff_clean_px_eq_ff", trip_ff_cln, int(ff["n_clean_px"])))
    checks.append(_check_float_close("per_triplet_ff_delta_sum_eq_ff", trip_ff_sum, float(ff["clean_delta_sum"]), sum_tol))

    # 9. Invarian baseline RIFE zero-delta (khusus model rife_base)
    if check_zero_delta:
        checks.append(_check_float_close("rife_base_ff_delta_sum_eq_0", float(ff["clean_delta_sum"]), 0.0, 0.0))
        checks.append(_check_float_close("rife_base_inside_delta_sum_eq_0", float(inc["clean_delta_sum"]), 0.0, 0.0))
        checks.append(_check_float_close("rife_base_outside_delta_sum_eq_0", float(outc["clean_delta_sum"]), 0.0, 0.0))

    failed = [c for c in checks if not c["ok"]]
    result = {
        "all_passed": len(failed) == 0,
        "n_checks": len(checks),
        "n_failed": len(failed),
        "failed_names": [c["name"] for c in failed],
        "checks": checks,
    }
    if strict and failed:
        raise RuntimeError(
            f"Rekonsiliasi agregat gagal untuk model '{model_report.get('label')}': "
            + "; ".join(f"{c['name']}(lhs={c['lhs']}, rhs={c['rhs']}, diff={c['abs_diff']})" for c in failed)
        )
    return result


def reconcile_cross_model_clean_geometry(
    models_dict: Mapping[str, Mapping[str, Any]],
    *,
    strict: bool = True,
) -> Dict[str, Any]:
    """Verifikasi semua model berbagi jumlah piksel total/clean/damaged identik di seluruh sel."""
    labels = list(models_dict.keys())
    if len(labels) <= 1:
        return {"all_passed": True, "reference_model": labels[0] if labels else None, "checks": [], "n_failed": 0}
    ref_label = labels[0]
    ref = models_dict[ref_label]
    checks: List[Dict[str, Any]] = []

    for lbl in labels[1:]:
        cur = models_dict[lbl]
        for reg in ("full_frame", "inside_crop", "outside_crop"):
            for k in ("n_total_px", "n_clean_px", "n_damaged_px"):
                checks.append(
                    _check_int_equal(
                        f"{lbl}_vs_{ref_label}:{reg}.{k}",
                        int(cur[reg][k]),
                        int(ref[reg][k]),
                    )
                )
        for m in MOTION_BIN_NAMES:
            for d in DISTANCE_BIN_NAMES:
                for k in ("n_total_px", "n_clean_px", "n_damaged_px"):
                    checks.append(
                        _check_int_equal(
                            f"{lbl}_vs_{ref_label}:mxd[{m}][{d}].{k}",
                            int(cur["motion_x_distance"][m][d][k]),
                            int(ref["motion_x_distance"][m][d][k]),
                        )
                    )

    failed = [c for c in checks if not c["ok"]]
    res = {
        "all_passed": len(failed) == 0,
        "reference_model": ref_label,
        "compared_models": labels[1:],
        "n_checks": len(checks),
        "n_failed": len(failed),
        "failed_names": [c["name"] for c in failed],
    }
    if strict and failed:
        raise RuntimeError(
            "Ketidakcocokan geometri clean_mask/gerak/jarak lintas model: "
            + "; ".join(f"{c['name']}({c['lhs']} != {c['rhs']})" for c in failed[:6])
        )
    return res


# --------------------------------------------------------------------------- Mock Helpers (CPU-Only Testing)


def _make_mock_candidate_predictor(label: str) -> Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
    """Prediktor mock deterministik CPU untuk `--dry-run-mock` agar pola dClean realistis & terpisah."""
    seed_i = int(hashlib.sha256(str(label).encode("utf-8")).hexdigest()[:8], 16)
    is_m4 = "m4" in label.lower()

    def _predict(
        img_a: np.ndarray,
        gt: np.ndarray,
        img_c: np.ndarray,
        base_pred: np.ndarray,
    ) -> np.ndarray:
        h, w, _ = gt.shape
        yy, xx = np.meshgrid(
            np.linspace(0.0, 1.0, h, dtype=np.float32),
            np.linspace(0.0, 1.0, w, dtype=np.float32),
            indexing="ij",
        )
        # Simulasikan perbaikan sebagian terhadap GT + sedikit drift spasial di area luar
        phase = float((seed_i % 97) + 1) / 100.0
        drift_amp = 0.018 if is_m4 else 0.030
        drift = (drift_amp * np.sin((xx + phase) * math.pi * 4.0) * np.cos((yy + phase) * math.pi * 3.0)).astype(
            np.float32
        )
        blend = 0.35 if is_m4 else 0.20
        pred = (1.0 - blend) * base_pred + blend * gt + drift[:, :, None]
        return np.clip(pred, 0.0, 1.0).astype(np.float32)

    return _predict


def _read_optional_reference_g1_json(ckpt_path: Optional[Path]) -> Optional[Dict[str, Any]]:
    """Baca `g1_overfit_result.json` bersebelahan checkpoint (informasional pra-fix `orig_hw` saja)."""
    if ckpt_path is None:
        return None
    ref_p = Path(ckpt_path).parent / "g1_overfit_result.json"
    if not ref_p.is_file():
        return None
    try:
        data = json.loads(ref_p.read_text(encoding="utf-8"))
        ev = data.get("eval", {}) if isinstance(data, Mapping) else {}
        ffd = ev.get("full_frame_diag", {}) if isinstance(ev, Mapping) else {}
        return {
            "path": str(ref_p),
            "note": "Informasional saja: dihitung di WF30 sebelum perbaikan orig_hw Paket B.",
            "inside_crop_rec_all": ev.get("inside_crop_rec_all"),
            "inside_crop_dclean": ev.get("inside_crop_dclean"),
            "inside_crop_delta_psnr_db": ev.get("inside_crop_delta_psnr_db"),
            "full_frame_rec_all": ffd.get("full_frame_rec_all"),
            "full_frame_dclean": ffd.get("full_frame_dclean"),
            "outside_crop_dclean": ffd.get("outside_crop_dclean"),
            "n_clean_px": ev.get("n_clean_px"),
            "n_clean_outside_px": ffd.get("n_clean_outside_px"),
        }
    except Exception:
        return None


# --------------------------------------------------------------------------- Main Diagnosis Runner


def _resolve_device_or_fail(device: str, *, dry_run_mock: bool) -> str:
    req = str(device).strip().lower()
    if dry_run_mock:
        return "cpu"
    if req.startswith("cuda"):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Device {device!r} diminta tetapi CUDA tidak tersedia (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r})."
            )
        return req
    if req == "cpu":
        return "cpu"
    raise ValueError(f"Device tidak didukung: {device!r} (gunakan 'cpu' atau 'cuda').")


def _load_source_png_cache_for_g1(
    g1_rows: Sequence[Mapping[str, str]],
    *,
    train_fullframe_dir: Optional[Path | str],
    eval_frames_dir: Optional[Path | str],
    dry_run_mock: bool,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    if train_fullframe_dir is not None:
        _validate_no_forbidden_tokens(str(train_fullframe_dir), context="train_fullframe_dir")
        cache = _load_fullframe_source_png_cache(
            g1_rows,
            mode="g1_overfit",
            train_fullframe_dir=Path(train_fullframe_dir),
            eval_frames_dir=None,
            dry_run_mock=dry_run_mock,
            enforce_exact_counts=False,
        )
        return cache, {
            "source_kind": "train_fullframe_dir",
            "dir": str(train_fullframe_dir),
            "manifest_sha256": cache.get("manifest_sha256") if cache else None,
            "schema_version": cache.get("schema_version") if cache else None,
        }

    if eval_frames_dir is not None:
        _validate_no_forbidden_tokens(str(eval_frames_dir), context="eval_frames_dir")
        ef_p = Path(eval_frames_dir)
        if dry_run_mock and (not (ef_p / "eval_frames_manifest.json").is_file()):
            return None, {"source_kind": "dry_run_mock_synthetic", "dir": None, "manifest_sha256": None}
        cache = _load_eval_frames_png_manifest(ef_p)
        if cache is None:
            raise RuntimeError(f"Gagal memuat eval_frames_manifest.json dari {ef_p}")
        # Pastikan hanya mengecek keberadaan 24 ID latih G1 (0 akses ke triplet dev/ctrl di manifest)
        triplets = cache["manifest"].get("triplets", {})
        missing = [str(r["triplet_id"]) for r in g1_rows if str(r["triplet_id"]) not in triplets]
        if missing:
            raise KeyError(
                f"{len(missing)} triplet latih G1 tidak ditemukan di eval_frames_manifest.json: {missing[:5]}"
            )
        return cache, {
            "source_kind": "eval_frames_dir_g1_train_only",
            "dir": str(ef_p),
            "manifest_sha256": cache.get("manifest_sha256"),
            "schema_version": cache.get("schema_version"),
        }

    if dry_run_mock:
        return None, {"source_kind": "dry_run_mock_synthetic", "dir": None, "manifest_sha256": None}
    raise ValueError(
        "Mode non-mock wajib menyediakan --train-fullframe-dir atau --eval-frames-dir yang memuat 24 PNG 1080p latih G1."
    )


def _decode_g1_triplet_float01(
    row: Mapping[str, str],
    *,
    allowed_tids: set[str],
    source_png_cache: Optional[Mapping[str, Any]],
    dry_run_mock: bool,
    mock_hw: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    tid = str(row["triplet_id"]).strip()
    if tid not in allowed_tids:
        raise ValueError(f"Triplet '{tid}' berada di luar daftar 24 triplet latih G1 tervalidasi (fail-closed).")
    if source_png_cache is not None:
        eff_hw = None if dry_run_mock else EXPECTED_FULLFRAME_HW
        u8_trip = _decode_from_eval_png_cache_u8(tid, source_png_cache, expected_hw=eff_hw, verify_sha=True)
        if u8_trip is None:
            raise KeyError(f"Triplet latih G1 '{tid}' tidak ditemukan di cache PNG full-frame (fail-closed).")
        return (
            u8_trip[0].astype(np.float32) / 255.0,
            u8_trip[1].astype(np.float32) / 255.0,
            u8_trip[2].astype(np.float32) / 255.0,
        )
    if dry_run_mock:
        return _synthesize_eval_mock_triplet(tid, mock_hw=int(mock_hw))
    raise RuntimeError(f"Tidak ada sumber PNG full-frame terverifikasi untuk '{tid}' pada mode non-mock.")


def format_markdown_report(result: Mapping[str, Any]) -> str:
    """Format ringkasan Markdown diagnosis untuk inspeksi cepat & arsip run."""
    lines: List[str] = []
    lines.append("# WF #31 Paket C — Diagnosis 24 Triplet Latih G1 (RIFE vs EMA Run 2 vs M4 G1)")
    lines.append("")
    lines.append(f"- Schema: `{result['schema_version']}` | Plan digest: `{result['wf31_plan_digest_prefix']}`")
    lines.append(
        f"- Mode: `{'dry_run_mock' if result['dry_run_mock'] else 'real'}` | "
        f"Device: `{result['device']}` | `use_ema={result['use_ema']}` | "
        f"`orig_hw_fixed={result['orig_hw_fixed']}`"
    )
    lines.append(
        f"- Dataset: `{result['n_triplets']}` triplet latih G1 (`{result['n_clips']}` klip unik, "
        f"seri `{result['series_counts']}`), `dev_ctrl_holdout_accessed={result['dev_ctrl_holdout_accessed']}`"
    )
    lines.append(f"- Catatan gerak: {result['definitions']['motion']['non_equivalence_notice']}")
    lines.append("")

    lines.append("## 1. Ringkasan Lintas Model (24 Triplet Latih G1)")
    lines.append("")
    lines.append(
        "| Model | Full dClean | Inside dClean | Outside dClean | Inside RecAll | Full RecAll | "
        "Inside dPSNR (dB) | Full Base LPIPS (Clean) | Reconciled |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|:---:|")

    def _fmt(v: Any, digits: int = 6) -> str:
        if v is None:
            return "n/a"
        return f"{float(v):+.{digits}f}" if digits == 6 else f"{float(v):.{digits}f}"

    for lbl, m in result["models"].items():
        ff = m["full_frame"]
        inc = m["inside_crop"]
        outc = m["outside_crop"]
        rec_ok = "PASS" if m["reconciliation"]["all_passed"] else "FAIL"
        lines.append(
            f"| `{lbl}` | {_fmt(ff['dclean'])} | {_fmt(inc['dclean'])} | {_fmt(outc['dclean'])} | "
            f"{_fmt(inc['rec_all'], 4)} | {_fmt(ff['rec_all'], 4)} | "
            f"{_fmt(inc['delta_psnr_db'], 4)} | {_fmt(ff['base_lpips_clean_mean'], 5)} | {rec_ok} |"
        )
    lines.append("")

    for lbl, m in result["models"].items():
        lines.append(f"## 2. Tabulasi Silang Gerak × Jarak — `{lbl}`")
        lines.append("")
        lines.append(
            "| Gerak | Jarak | Piksel Clean | Porsi Clean (FF) | Porsi Clean (Luar) | "
            "dClean | Kontrib ke FF dClean | Kontrib ke Luar dClean | Andil Delta Luar |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for m_name in MOTION_BIN_NAMES:
            for d_name in DISTANCE_BIN_NAMES:
                c = m["motion_x_distance"][m_name][d_name]
                p_ff = f"{100.0 * c['pixel_share_of_full_frame']:.2f}%" if c.get("pixel_share_of_full_frame") is not None else "n/a"
                p_out = f"{100.0 * c['pixel_share_of_outside_crop']:.2f}%" if c.get("pixel_share_of_outside_crop") is not None else "-"
                c_out = _fmt(c.get("contrib_to_outside_crop_dclean")) if d_name != "inside_crop" else "-"
                s_out = (
                    f"{100.0 * c['delta_sum_share_of_outside_crop']:.2f}%"
                    if (d_name != "inside_crop" and c.get("delta_sum_share_of_outside_crop") is not None)
                    else "-"
                )
                lines.append(
                    f"| `{m_name}` | `{d_name}` | {c['n_clean_px']} | {p_ff} | {p_out} | "
                    f"{_fmt(c['dclean'])} | {_fmt(c.get('contrib_to_full_frame_dclean'))} | {c_out} | {s_out} |"
                )
        lines.append("")

        lines.append(f"### Rincian Per Seri — `{lbl}`")
        lines.append("")
        lines.append("| Seri | Triplet | Klip | Full dClean | Inside dClean | Outside dClean | Kontrib Luar dClean |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for ser_name, s in m["per_series"].items():
            lines.append(
                f"| `{ser_name}` | {s['n_triplets']} | {s['n_clips']} | "
                f"{_fmt(s['full_frame']['dclean'])} | {_fmt(s['inside_crop']['dclean'])} | "
                f"{_fmt(s['outside_crop']['dclean'])} | {_fmt(s['outside_crop'].get('contrib_to_outside_crop_dclean'))} |"
            )
        lines.append("")

    cm = result["cross_model_reconciliation"]
    lines.append("## 3. Rekonsiliasi Lintas Model")
    lines.append("")
    lines.append(
        f"- Status: `{'PASS' if cm['all_passed'] else 'FAIL'}` "
        f"(`n_checks={cm.get('n_checks', 0)}`, `n_failed={cm.get('n_failed', 0)}`)"
    )
    lines.append("")

    ctrl_diag = result.get("ctrl_seen_diagnosis")
    if isinstance(ctrl_diag, Mapping):
        lines.append("## 4. Diagnosis Pasca-G2 — `ctrl_seen` (Seen-Series Control, 0 dev/holdout)")
        lines.append("")
        proof = result.get("post_g2_gate_proof") or {}
        lines.append(
            f"- Bukti pasca-G2: `mode={proof.get('mode')}`, `passed={proof.get('passed')}`, "
            f"`step={proof.get('step')}`, `g2_dclean={proof.get('g2_dclean')}`, `sha256={str(proof.get('sha256', ''))[:16]}…`"
        )
        lines.append(
            f"- Dataset `ctrl_seen`: `{ctrl_diag['n_triplets']}` triplet (`{ctrl_diag['n_clips']}` klip unik, "
            f"seri `{ctrl_diag['series_counts']}`, sumber kotak jarak `{ctrl_diag.get('crop_box_sources')}`)"
        )
        lines.append("")
        lines.append(
            "| Model | Full dClean | Inside dClean | Outside dClean | Inside RecAll | Full RecAll | "
            "Inside dPSNR (dB) | Reconciled |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|:---:|")
        for lbl, m in ctrl_diag["models"].items():
            ff = m["full_frame"]
            inc = m["inside_crop"]
            outc = m["outside_crop"]
            rec_ok = "PASS" if m["reconciliation"]["all_passed"] else "FAIL"
            lines.append(
                f"| `{lbl}` | {_fmt(ff['dclean'])} | {_fmt(inc['dclean'])} | {_fmt(outc['dclean'])} | "
                f"{_fmt(inc['rec_all'], 4)} | {_fmt(ff['rec_all'], 4)} | "
                f"{_fmt(inc['delta_psnr_db'], 4)} | {rec_ok} |"
            )
        lines.append("")
        ctrl_cm = ctrl_diag["cross_model_reconciliation"]
        lines.append(
            f"- Rekonsiliasi lintas model `ctrl_seen`: `{'PASS' if ctrl_cm['all_passed'] else 'FAIL'}` "
            f"(`n_checks={ctrl_cm.get('n_checks', 0)}`, `n_failed={ctrl_cm.get('n_failed', 0)}`)"
        )
        lines.append("")

    return "\n".join(lines)


def _build_comparison_table(models_out: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    comparison_table: Dict[str, Any] = {}
    for lbl, m in models_out.items():
        comparison_table[lbl] = {
            "full_frame_dclean": m["full_frame"]["dclean"],
            "inside_crop_dclean": m["inside_crop"]["dclean"],
            "outside_crop_dclean": m["outside_crop"]["dclean"],
            "inside_crop_rec_all": m["inside_crop"]["rec_all"],
            "full_frame_rec_all": m["full_frame"]["rec_all"],
            "inside_crop_delta_psnr_db": m["inside_crop"]["delta_psnr_db"],
            "full_frame_delta_psnr_db": m["full_frame"]["delta_psnr_db"],
            "outside_near_0_192_dclean": m["outside_crop_summary"]["outside_near_0_192"]["dclean"],
            "outside_far_gt_192_dclean": m["outside_crop_summary"]["outside_far_gt_192"]["dclean"],
            "outside_far_gt_192_delta_sum_share": m["outside_crop_summary"]["outside_far_gt_192"].get(
                "delta_sum_share_of_outside_crop"
            ),
            "outside_moving_delta_sum_share": m["by_motion_outside_crop"]["moving"].get(
                "delta_sum_share_of_outside_crop"
            ),
            "outside_static_delta_sum_share": m["by_motion_outside_crop"]["static"].get(
                "delta_sum_share_of_outside_crop"
            ),
            "outside_far_gt_192_moving_delta_sum_share": m["outside_crop_summary"]["outside_far_gt_192_moving"].get(
                "delta_sum_share_of_outside_crop"
            ),
        }
    return comparison_table


def _evaluate_rows_on_models(
    rows: Sequence[Mapping[str, str]],
    *,
    model_runners: Mapping[str, Tuple[str, Any, Dict[str, Any]]],
    rife_s10_fn: Any,
    lpips_spatial_fn: Any,
    eff_dev: str,
    eff_crop_size: int,
    motion_thresh: float,
    strong_motion_thresh: float,
    source_png_cache: Optional[Mapping[str, Any]],
    decode_triplet_fn: Optional[Callable[[Mapping[str, str]], Tuple[np.ndarray, np.ndarray, np.ndarray]]],
    dry_run_mock: bool,
    mock_hw: int,
    allow_derived_motion_crop: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, int]]:
    """Jalankan evaluasi diagnosis satu-triplet-sekali-waktu dan rekonsiliasi agregat fail-closed."""
    allowed_tids = {str(r["triplet_id"]).strip() for r in rows}
    accumulators: Dict[str, _ModelDiagnosisAccumulator] = {
        lbl: _ModelDiagnosisAccumulator(lbl, meta) for lbl, (_, _, meta) in model_runners.items()
    }
    crop_box_sources: Dict[str, int] = {}

    for row in rows:
        tid = str(row["triplet_id"]).strip()
        if decode_triplet_fn is not None:
            img_a, gt, img_c = decode_triplet_fn(row)
        else:
            img_a, gt, img_c = _decode_g1_triplet_float01(
                row,
                allowed_tids=allowed_tids,
                source_png_cache=source_png_cache,
                dry_run_mock=dry_run_mock,
                mock_hw=int(mock_hw),
            )

        for name, arr in (("img_a", img_a), ("gt", gt), ("img_c", img_c)):
            if arr.ndim != 3 or int(arr.shape[2]) != 3 or (not np.all(np.isfinite(arr))):
                raise RuntimeError(f"Frame {name} tidak valid/non-finite pada '{tid}': shape={arr.shape}")
        hw = (int(gt.shape[0]), int(gt.shape[1]))
        if (not dry_run_mock) and (decode_triplet_fn is None) and (hw != EXPECTED_FULLFRAME_HW):
            raise ValueError(f"Frame '{tid}' wajib 1080p {EXPECTED_FULLFRAME_HW}, diterima {hw}.")

        motion_info = compute_pixel_motion_activity(
            img_a,
            gt,
            img_c,
            motion_thresh=motion_thresh,
            strong_motion_thresh=strong_motion_thresh,
        )
        has_xy = (str(row.get("x0", "")).strip() != "") and (str(row.get("y0", "")).strip() != "")
        if has_xy:
            sy, sx = _g1_train_crop_slices(row, hw, eff_crop_size, dry_run_mock=dry_run_mock)
            cb_src = "manifest_x0_y0"
        elif allow_derived_motion_crop:
            sy, sx = derive_max_motion_crop_slices(motion_info["motion_score"], eff_crop_size)
            cb_src = "derived_max_motion_window"
        else:
            sy, sx = _g1_train_crop_slices(row, hw, eff_crop_size, dry_run_mock=dry_run_mock)
            cb_src = "mock_center_crop"
        crop_box_sources[cb_src] = crop_box_sources.get(cb_src, 0) + 1

        in_crop_mask, dist_px = compute_distance_to_crop_px(hw, sy, sx)
        dist_masks = build_distance_bin_masks(in_crop_mask, dist_px)

        base_out = rife_s10_fn(img_a, img_c)
        base_pred = np.asarray(base_out["pred"] if isinstance(base_out, Mapping) else base_out, dtype=np.float32)
        if base_pred.shape != gt.shape or (not np.all(np.isfinite(base_pred))):
            raise RuntimeError(f"Prediksi baseline RIFE non-finite/bentuk salah pada '{tid}': {base_pred.shape}")

        base_lp = np.asarray(
            compute_spatial_lpips_map(base_pred, gt, lpips_spatial_fn=lpips_spatial_fn),
            dtype=np.float32,
        )
        if base_lp.shape != hw or (not np.all(np.isfinite(base_lp))):
            raise RuntimeError(f"Peta LPIPS baseline RIFE non-finite/bentuk salah pada '{tid}': {base_lp.shape}")

        damaged_mask = base_lp >= float(CLEAN_LPIPS_THRESH)
        clean_mask = ~damaged_mask  # identik base_lp < 0.35 karena base_lp sudah terbukti finite

        for lbl, (kind, runner, _) in model_runners.items():
            if kind == "base":
                pred = base_pred
                pred_lp = base_lp
            elif kind == "torch_v3":
                pred, _ = _run_anime_v3_inference_rgb(runner, img_a, img_c, eff_dev)
                if pred.shape != gt.shape or (not np.all(np.isfinite(pred))):
                    raise RuntimeError(f"Prediksi model '{lbl}' non-finite/bentuk salah pada '{tid}': {pred.shape}")
                pred_lp = np.asarray(
                    compute_spatial_lpips_map(pred, gt, lpips_spatial_fn=lpips_spatial_fn),
                    dtype=np.float32,
                )
            elif kind == "callable":
                pred = np.asarray(runner(img_a, gt, img_c, base_pred), dtype=np.float32)
                if pred.shape != gt.shape or (not np.all(np.isfinite(pred))):
                    raise RuntimeError(f"Prediksi callable '{lbl}' non-finite/bentuk salah pada '{tid}': {pred.shape}")
                pred_lp = np.asarray(
                    compute_spatial_lpips_map(pred, gt, lpips_spatial_fn=lpips_spatial_fn),
                    dtype=np.float32,
                )
            else:
                raise RuntimeError(f"Jenis runner tidak dikenal: {kind!r}")

            if pred_lp.shape != hw or (not np.all(np.isfinite(pred_lp))):
                raise RuntimeError(f"Peta LPIPS model '{lbl}' non-finite/bentuk salah pada '{tid}': {pred_lp.shape}")

            accumulators[lbl].add_triplet(
                row=row,
                hw=hw,
                sy=sy,
                sx=sx,
                crop_box_source=cb_src,
                dist_masks=dist_masks,
                motion_info=motion_info,
                gt=gt,
                base_pred=base_pred,
                pred=pred,
                base_lp=base_lp,
                pred_lp=pred_lp,
                clean_mask=clean_mask,
                damaged_mask=damaged_mask,
            )

    models_out: Dict[str, Any] = {}
    for lbl, acc in accumulators.items():
        rep = acc.finalize()
        rep["reconciliation"] = reconcile_model_aggregates(
            rep,
            sum_tol=RECON_SUM_TOL,
            mean_tol=RECON_MEAN_TOL,
            check_zero_delta=(lbl == "rife_base"),
            strict=True,
        )
        models_out[lbl] = rep

    cross_recon = reconcile_cross_model_clean_geometry(models_out, strict=True)
    return models_out, cross_recon, crop_box_sources


def run_m4_train_diagnosis(
    *,
    data_root: Path | str = DEFAULT_DATA_ROOT,
    splits_dir: Optional[Path | str] = None,
    eval_frames_dir: Optional[Path | str] = None,
    train_fullframe_dir: Optional[Path | str] = None,
    ema_run2_ckpt: Optional[Path | str] = None,
    m4_g1_ckpt: Optional[Path | str] = None,
    extra_ckpts: Sequence[Tuple[str, Path | str]] = (),
    out_dir: Optional[Path | str] = None,
    crop_size: int = DEFAULT_CROP_SIZE,
    n_triplets: int = DEFAULT_N_TRAIN_TRIPLETS,
    motion_thresh: float = DEFAULT_MOTION_THRESH,
    strong_motion_thresh: float = DEFAULT_STRONG_MOTION_THRESH,
    device: str = "cpu",
    use_ema: bool = True,
    dry_run_mock: bool = False,
    mock_hw: int = 128,
    verify_g1_evaluator_parity: bool = False,
    include_ctrl_seen: bool = False,
    post_g2_result_json: Optional[Path | str] = None,
    # Dependency-injection hooks untuk pengujian CPU yang ketat & cepat
    rows_override: Optional[Sequence[Mapping[str, Any]]] = None,
    ctrl_rows_override: Optional[Sequence[Mapping[str, Any]]] = None,
    precheck_bundle_override: Optional[Mapping[str, Any]] = None,
    models_override: Optional[Mapping[str, Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray]]] = None,
    decode_triplet_fn: Optional[Callable[[Mapping[str, str]], Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    enforce_exact_counts: Optional[bool] = None,
) -> Dict[str, Any]:
    """Jalankan diagnosis RIFE, EMA Run 2, dan M4 G1 secara steril pada 24 triplet latih G1.

    Mode bawaan (`include_ctrl_seen=False`) HANYA mengakses 24 triplet latih G1 (0 akses dev/ctrl/holdout).
    Khusus pasca-evaluasi G2, `include_ctrl_seen=True` wajib disertai `post_g2_result_json` yang valid
    (g2_screen_result.json terverifikasi) untuk membuka diagnosis tambahan `ctrl_seen`; `dev_unseen` &
    `holdout` tetap dilarang secara permanen.
    """
    t0 = time.perf_counter()
    root = Path(data_root)
    eff_dev = _resolve_device_or_fail(device, dry_run_mock=dry_run_mock)
    m_thr = _validate_positive_finite_float(motion_thresh, "motion_thresh")
    s_thr = _validate_positive_finite_float(strong_motion_thresh, "strong_motion_thresh")
    if s_thr <= m_thr:
        raise ValueError(f"strong_motion_thresh ({s_thr}) wajib > motion_thresh ({m_thr}).")
    eff_crop_size = int(crop_size)
    if eff_crop_size <= 0:
        raise ValueError(f"crop_size wajib > 0, diterima: {crop_size}")
    eff_exact = (not dry_run_mock) if enforce_exact_counts is None else bool(enforce_exact_counts)

    # Siapkan daftar checkpoint yang akan didiagnosis lebih dulu agar pengaman pasca-G2 bisa memverifikasi kecocokan EMA
    ema_p: Optional[Path] = (
        Path(ema_run2_ckpt) if ema_run2_ckpt is not None else (None if dry_run_mock else (root / DEFAULT_EMA_RUN2_CKPT_REL))
    )
    m4_p: Optional[Path] = (
        Path(m4_g1_ckpt) if m4_g1_ckpt is not None else (None if dry_run_mock else (root / DEFAULT_M4_G1_CKPT_REL))
    )
    if ema_p is not None:
        _validate_no_forbidden_tokens(str(ema_p), context="ema_run2_ckpt")
    if m4_p is not None:
        _validate_no_forbidden_tokens(str(m4_p), context="m4_g1_ckpt")
    ckpt_specs: List[Tuple[str, Optional[Path]]] = [("ema_run2", ema_p), ("m4_g1", m4_p)]
    for ex_lbl, ex_p in extra_ckpts:
        _validate_no_forbidden_tokens(str(ex_p), context=f"extra_ckpt:{ex_lbl}")
        ckpt_specs.append((str(ex_lbl), Path(ex_p)))

    # Pengaman eksplisit pasca-G2 sebelum memuat data apa pun bila include_ctrl_seen diminta
    post_g2_proof: Optional[Dict[str, Any]] = None
    if include_ctrl_seen:
        if models_override is not None:
            raise ValueError(
                "Akses ctrl_seen pasca-G2 tidak mengizinkan models_override (wajib cocok dengan checkpoint EMA G2 nyata)."
            )
        post_g2_proof = verify_post_g2_gate_proof(
            post_g2_result_json,
            data_root=root,
            diagnosed_ckpts=ckpt_specs,
            dry_run_mock=dry_run_mock,
        )
    elif post_g2_result_json is not None:
        raise ValueError(
            "--post-g2-result-json hanya berlaku jika --include-ctrl-seen diaktifkan secara eksplisit."
        )

    sp_dir: Optional[Path] = (
        Path(splits_dir) if splits_dir is not None else (None if dry_run_mock else (root / DEFAULT_SPLITS_DIR_REL))
    )
    ef_dir: Optional[Path] = (
        Path(eval_frames_dir)
        if eval_frames_dir is not None
        else (None if (train_fullframe_dir is not None or dry_run_mock) else (root / DEFAULT_EVAL_FRAMES_DIR_REL))
    )
    ctrl_ef_dir: Optional[Path] = (
        Path(eval_frames_dir)
        if eval_frames_dir is not None
        else (None if dry_run_mock else (root / DEFAULT_EVAL_FRAMES_DIR_REL))
    )
    tf_dir = Path(train_fullframe_dir) if train_fullframe_dir is not None else None
    dest_dir: Optional[Path] = None
    if out_dir is not None:
        dest_dir = _assert_safe_out_dir(
            Path(out_dir),
            data_root=root,
            protected_dirs=(sp_dir, ef_dir, ctrl_ef_dir if include_ctrl_seen else None, tf_dir),
        )

    # 1. Muat & validasi 24 baris latih G1 steril (0 akses dev/ctrl/holdout)
    if rows_override is not None:
        g1_rows = validate_sterile_g1_train_rows(
            rows_override,
            expected_count=int(n_triplets),
            enforce_exact_counts=eff_exact,
            require_crop_coords=(not dry_run_mock),
        )
        split_prov: Dict[str, Any] = {
            "source": "rows_override",
            "n_g1_selected_rows": len(g1_rows),
            "dev_manifest_opened": False,
            "ctrl_manifest_opened": False,
            "holdout_accessed": False,
            "g1_triplet_ids": [str(r["triplet_id"]) for r in g1_rows],
        }
    elif dry_run_mock and (sp_dir is None or (not (sp_dir / "wf30_split_audit.json").is_file())):
        mock_cs = min(eff_crop_size, max(32, int(mock_hw) // 2))
        g1_rows = synthesize_sterile_mock_g1_rows(
            n_triplets=int(n_triplets),
            mock_hw=int(mock_hw),
            crop_size=mock_cs,
        )
        eff_crop_size = mock_cs
        split_prov = {
            "source": "dry_run_mock_synthetic_g1_rows",
            "n_g1_selected_rows": len(g1_rows),
            "dev_manifest_opened": False,
            "ctrl_manifest_opened": False,
            "holdout_accessed": False,
            "g1_triplet_ids": [str(r["triplet_id"]) for r in g1_rows],
        }
    else:
        if sp_dir is None:
            raise ValueError("splits_dir wajib disediakan pada mode non-mock.")
        g1_rows, split_prov = load_sterile_g1_train_rows(
            sp_dir,
            n_triplets=int(n_triplets),
            enforce_exact_counts=eff_exact,
            require_audit_checks=(not dry_run_mock),
        )
        if dry_run_mock and (ef_dir is None) and (tf_dir is None):
            eff_crop_size = min(eff_crop_size, max(32, int(mock_hw) // 2))

    series_counts: Dict[str, int] = {}
    clip_ids_set: set[str] = set()
    for r in g1_rows:
        s_k = str(r["Series_Group_ID"]).strip().upper()
        series_counts[s_k] = series_counts.get(s_k, 0) + 1
        clip_ids_set.add(str(r["clip_id"]).strip().upper())

    # 1b. Opsional (HANYA pasca-G2): muat & validasi 14 baris ctrl_seen steril (0 overlap train, 0 dev/holdout)
    ctrl_rows: Optional[List[Dict[str, str]]] = None
    ctrl_split_prov: Optional[Dict[str, Any]] = None
    if include_ctrl_seen:
        if post_g2_proof is None:
            raise RuntimeError("Invarian pengaman pasca-G2 terlanggar: post_g2_proof kosong.")
        if ctrl_rows_override is not None:
            ctrl_rows = validate_sterile_ctrl_seen_rows(
                ctrl_rows_override,
                expected_count=EXPECTED_CTRL_SEEN_COUNT,
                enforce_exact_counts=eff_exact,
                train_clip_ids=clip_ids_set,
            )
            ctrl_split_prov = {
                "source": "ctrl_rows_override",
                "n_ctrl_rows": len(ctrl_rows),
                "dev_manifest_opened": False,
                "ctrl_manifest_opened": True,
                "holdout_accessed": False,
                "ctrl_triplet_ids": [str(r["triplet_id"]) for r in ctrl_rows],
            }
        elif dry_run_mock and (sp_dir is None or (not (sp_dir / "wf30_ctrl_seen_14_manifest.csv").is_file())):
            ctrl_rows = synthesize_sterile_mock_ctrl_seen_rows(
                n_triplets=EXPECTED_CTRL_SEEN_COUNT,
                include_crop_coords=False,
                mock_hw=int(mock_hw),
                crop_size=eff_crop_size,
            )
            ctrl_split_prov = {
                "source": "dry_run_mock_synthetic_ctrl_seen_rows",
                "n_ctrl_rows": len(ctrl_rows),
                "dev_manifest_opened": False,
                "ctrl_manifest_opened": True,
                "holdout_accessed": False,
                "ctrl_triplet_ids": [str(r["triplet_id"]) for r in ctrl_rows],
            }
        else:
            if sp_dir is None:
                raise ValueError("splits_dir wajib disediakan untuk memuat ctrl_seen pada mode non-mock.")
            ctrl_rows, ctrl_split_prov = load_sterile_ctrl_seen_rows(
                sp_dir,
                post_g2_proof=post_g2_proof,
                train_clip_ids=clip_ids_set,
                enforce_exact_counts=eff_exact,
                require_audit_checks=(not dry_run_mock),
            )

    # 2. Sumber PNG full-frame 1080p (single-read SHA-RAM)
    source_png_cache: Optional[Dict[str, Any]] = None
    source_png_prov: Dict[str, Any]
    if decode_triplet_fn is not None:
        source_png_prov = {"source_kind": "custom_decode_triplet_fn"}
    else:
        source_png_cache, source_png_prov = _load_source_png_cache_for_g1(
            g1_rows,
            train_fullframe_dir=tf_dir,
            eval_frames_dir=ef_dir,
            dry_run_mock=dry_run_mock,
        )

    ctrl_png_cache: Optional[Dict[str, Any]] = None
    ctrl_png_prov: Optional[Dict[str, Any]] = None
    if include_ctrl_seen and ctrl_rows is not None:
        if decode_triplet_fn is not None:
            ctrl_png_prov = {"source_kind": "custom_decode_triplet_fn"}
        else:
            ctrl_png_cache, ctrl_png_prov = _load_source_png_cache_for_g1(
                ctrl_rows,
                train_fullframe_dir=None,
                eval_frames_dir=ctrl_ef_dir,
                dry_run_mock=dry_run_mock,
            )
            if ctrl_png_prov.get("source_kind") == "eval_frames_dir_g1_train_only":
                ctrl_png_prov["source_kind"] = "eval_frames_dir_ctrl_seen_post_g2"

    # 3. Baseline RIFE + Spatial LPIPS (sama persis dengan evaluator resmi Paket B)
    backbone_sha: Optional[str] = None
    if precheck_bundle_override is not None:
        bundle = precheck_bundle_override
    else:
        if not dry_run_mock:
            backbone_p = _resolve_and_verify_backbone_ckpt(
                data_root=root,
                backbone_ckpt=None,
                dry_run_mock=False,
            )
            if backbone_p is None:
                raise FileNotFoundError(
                    f"Checkpoint backbone flownet.pkl tidak ditemukan di bawah {root} pada mode non-mock."
                )
            backbone_sha = _sha256_file(backbone_p)
            if backbone_sha != PINNED_FLOWNET_SHA256:
                raise ValueError(
                    f"SHA-256 flownet.pkl mismatch: {backbone_sha} != {PINNED_FLOWNET_SHA256}"
                )
        from scripts.precheck_v3.data_and_models import build_precheck_models

        bundle = build_precheck_models(data_root=root, device=eff_dev, dry_run_mock=dry_run_mock)

    if "rife_s10_fn" not in bundle or "lpips_spatial_fn" not in bundle:
        raise RuntimeError("Precheck bundle wajib menyediakan 'rife_s10_fn' dan 'lpips_spatial_fn'.")
    rife_s10_fn = bundle["rife_s10_fn"]
    lpips_spatial_fn = bundle["lpips_spatial_fn"]

    # 4. Siapkan 3 model wajib: rife_base, ema_run2, m4_g1 (+ opsional extra_ckpts)
    model_runners: Dict[str, Tuple[str, Any, Dict[str, Any]]] = {}
    model_runners["rife_base"] = (
        "base",
        None,
        {
            "kind": "baseline_rife_s10",
            "backbone_sha256": backbone_sha,
            "orig_hw_fixed": True,
            "use_ema": False,
        },
    )

    if models_override is not None:
        for lbl, fn in models_override.items():
            if lbl == "rife_base":
                continue
            model_runners[str(lbl)] = (
                "callable",
                fn,
                {"kind": "injected_callable", "orig_hw_fixed": True, "use_ema": bool(use_ema)},
            )
    else:
        if dry_run_mock:
            for lbl, p in ckpt_specs:
                if p is not None and p.is_file():
                    from model.IFNet_AnimeV3 import load_anime_v3_checkpoint

                    mdl, meta = load_anime_v3_checkpoint(p, device=eff_dev, use_ema=bool(use_ema))
                    mdl.eval()
                    model_runners[lbl] = (
                        "torch_v3",
                        mdl,
                        {
                            "kind": "ifnet_anime_v3_checkpoint",
                            "ckpt_path": str(p),
                            "ckpt_sha256": _sha256_file(p),
                            "use_ema": bool(use_ema),
                            "orig_hw_fixed": True,
                            "alpha": float(mdl.alpha.detach().cpu().item()),
                            "ckpt_meta_step": meta.get("step"),
                            "reference_old_g1_json": _read_optional_reference_g1_json(p),
                        },
                    )
                else:
                    model_runners[lbl] = (
                        "callable",
                        _make_mock_candidate_predictor(lbl),
                        {
                            "kind": "dry_run_mock_predictor",
                            "ckpt_path": (str(p) if p is not None else None),
                            "ckpt_exists": False,
                            "use_ema": bool(use_ema),
                            "orig_hw_fixed": True,
                        },
                    )
        else:
            from model.IFNet_AnimeV3 import load_anime_v3_checkpoint

            for lbl, p in ckpt_specs:
                if p is None or (not p.is_file()):
                    raise FileNotFoundError(f"Checkpoint untuk '{lbl}' tidak ditemukan: {p}")
                mdl, meta = load_anime_v3_checkpoint(p, device=eff_dev, use_ema=bool(use_ema))
                mdl.eval()
                model_runners[lbl] = (
                    "torch_v3",
                    mdl,
                    {
                        "kind": "ifnet_anime_v3_checkpoint",
                        "ckpt_path": str(p),
                        "ckpt_sha256": _sha256_file(p),
                        "use_ema": bool(use_ema),
                        "orig_hw_fixed": True,
                        "alpha": float(mdl.alpha.detach().cpu().item()),
                        "ckpt_meta_step": meta.get("step"),
                        "reference_old_g1_json": _read_optional_reference_g1_json(p),
                    },
                )

    # 5 & 6. Diagnosis 24 triplet latih G1 + rekonsiliasi agregat fail-closed
    models_out, cross_recon, g1_crop_box_sources = _evaluate_rows_on_models(
        g1_rows,
        model_runners=model_runners,
        rife_s10_fn=rife_s10_fn,
        lpips_spatial_fn=lpips_spatial_fn,
        eff_dev=eff_dev,
        eff_crop_size=eff_crop_size,
        motion_thresh=m_thr,
        strong_motion_thresh=s_thr,
        source_png_cache=source_png_cache,
        decode_triplet_fn=decode_triplet_fn,
        dry_run_mock=dry_run_mock,
        mock_hw=int(mock_hw),
        allow_derived_motion_crop=False,
    )

    # 6b. Opsional (HANYA pasca-G2): diagnosis terpisah 14 klip ctrl_seen + rekonsiliasi fail-closed
    ctrl_seen_diagnosis: Optional[Dict[str, Any]] = None
    if include_ctrl_seen and ctrl_rows is not None:
        ctrl_models_out, ctrl_cross_recon, ctrl_crop_box_sources = _evaluate_rows_on_models(
            ctrl_rows,
            model_runners=model_runners,
            rife_s10_fn=rife_s10_fn,
            lpips_spatial_fn=lpips_spatial_fn,
            eff_dev=eff_dev,
            eff_crop_size=eff_crop_size,
            motion_thresh=m_thr,
            strong_motion_thresh=s_thr,
            source_png_cache=ctrl_png_cache,
            decode_triplet_fn=decode_triplet_fn,
            dry_run_mock=dry_run_mock,
            mock_hw=int(mock_hw),
            allow_derived_motion_crop=True,
        )
        ctrl_series_counts: Dict[str, int] = {}
        ctrl_clip_ids: set[str] = set()
        for cr in ctrl_rows:
            sk = str(cr["Series_Group_ID"]).strip().upper()
            ctrl_series_counts[sk] = ctrl_series_counts.get(sk, 0) + 1
            ctrl_clip_ids.add(str(cr["clip_id"]).strip().upper())
        ctrl_seen_diagnosis = {
            "n_triplets": len(ctrl_rows),
            "n_clips": len(ctrl_clip_ids),
            "series_counts": dict(sorted(ctrl_series_counts.items())),
            "crop_box_sources": ctrl_crop_box_sources,
            "split_provenance": ctrl_split_prov,
            "source_png_provenance": ctrl_png_prov,
            "comparison_table": _build_comparison_table(ctrl_models_out),
            "models": ctrl_models_out,
            "cross_model_reconciliation": ctrl_cross_recon,
        }

    # 7. Opsional: cek paritas langsung terhadap build_g1_inside_crop_evaluator (Paket B)
    g1_parity: Optional[Dict[str, Any]] = None
    if verify_g1_evaluator_parity and (models_override is None) and (decode_triplet_fn is None):
        from scripts.train_ifnet_anime_v3 import build_g1_inside_crop_evaluator

        parity_ef_dir: Optional[Path] = ef_dir
        if parity_ef_dir is None and (not dry_run_mock):
            cand_ef = root / DEFAULT_EVAL_FRAMES_DIR_REL
            if (cand_ef / "eval_frames_manifest.json").is_file():
                parity_ef_dir = cand_ef
        g1_parity = {}
        ev_fn = build_g1_inside_crop_evaluator(
            g1_rows,
            data_root=root,
            eval_frames_dir=parity_ef_dir,
            crop_size=eff_crop_size,
            device=eff_dev,
            dry_run_mock=dry_run_mock,
            use_ema=bool(use_ema),
        )
        for lbl, (kind, _, meta) in model_runners.items():
            if kind != "torch_v3":
                continue
            ckpt_p = Path(meta["ckpt_path"])
            ev_res = ev_fn(ckpt_p)
            diag_m = models_out[lbl]
            checks = [
                _check_int_equal("n_clean_inside", int(diag_m["inside_crop"]["n_clean_px"]), int(ev_res["n_clean_px"])),
                _check_int_equal("n_damaged_inside", int(diag_m["inside_crop"]["n_damaged_px"]), int(ev_res["n_damaged_px"])),
                _check_int_equal(
                    "n_clean_outside",
                    int(diag_m["outside_crop"]["n_clean_px"]),
                    int(ev_res["full_frame_diag"]["n_clean_outside_px"]),
                ),
                _check_float_close("inside_rec_all", diag_m["inside_crop"]["rec_all"], ev_res["inside_crop_rec_all"], 1e-6),
                _check_float_close("inside_dclean", diag_m["inside_crop"]["dclean"], ev_res["inside_crop_dclean"], 1e-6),
                _check_float_close(
                    "inside_dpsnr",
                    diag_m["inside_crop"]["delta_psnr_db"],
                    ev_res["inside_crop_delta_psnr_db"],
                    1e-5,
                ),
                _check_float_close(
                    "full_frame_rec_all",
                    diag_m["full_frame"]["rec_all"],
                    ev_res["full_frame_diag"]["full_frame_rec_all"],
                    1e-6,
                ),
                _check_float_close(
                    "full_frame_dclean",
                    diag_m["full_frame"]["dclean"],
                    ev_res["full_frame_diag"]["full_frame_dclean"],
                    1e-6,
                ),
                _check_float_close(
                    "outside_crop_dclean",
                    diag_m["outside_crop"]["dclean"],
                    ev_res["full_frame_diag"]["outside_crop_dclean"],
                    1e-6,
                ),
            ]
            failed_p = [c for c in checks if not c["ok"]]
            g1_parity[lbl] = {"all_passed": len(failed_p) == 0, "checks": checks}
            if failed_p:
                raise RuntimeError(
                    f"Paritas terhadap build_g1_inside_crop_evaluator gagal untuk '{lbl}': "
                    + "; ".join(f"{c['name']}({c['lhs']} vs {c['rhs']})" for c in failed_p)
                )

    comparison_table = _build_comparison_table(models_out)

    this_file = Path(__file__).resolve()
    train_script_p = REPO_ROOT / "scripts" / "train_ifnet_anime_v3.py"
    model_file_p = REPO_ROOT / "model" / "IFNet_AnimeV3.py"
    elapsed_sec = float(time.perf_counter() - t0)

    result: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "wf31_plan_digest_prefix": WF31_PLAN_DIGEST_PREFIX,
        "script_path": str(this_file),
        "script_sha256": _sha256_file(this_file) if this_file.is_file() else None,
        "train_ifnet_anime_v3_sha256": _sha256_file(train_script_p) if train_script_p.is_file() else None,
        "ifnet_anime_v3_sha256": _sha256_file(model_file_p) if model_file_p.is_file() else None,
        "device": eff_dev,
        "dry_run_mock": bool(dry_run_mock),
        "use_ema": bool(use_ema),
        "orig_hw_fixed": True,
        "sterility_enforced": True,
        "dev_accessed": False,
        "holdout_accessed": False,
        "ctrl_seen_accessed": bool(include_ctrl_seen),
        "dev_ctrl_holdout_accessed": bool(include_ctrl_seen),
        "post_g2_ctrl_seen_enabled": bool(include_ctrl_seen),
        "post_g2_gate_proof": post_g2_proof,
        "n_triplets": len(g1_rows),
        "n_clips": len(clip_ids_set),
        "series_counts": dict(sorted(series_counts.items())),
        "crop_box_sources": g1_crop_box_sources,
        "split_provenance": split_prov,
        "source_png_provenance": source_png_prov,
        "definitions": build_definitions_metadata(
            crop_size=eff_crop_size,
            motion_thresh=m_thr,
            strong_motion_thresh=s_thr,
        ),
        "comparison_table": comparison_table,
        "models": models_out,
        "cross_model_reconciliation": cross_recon,
        "ctrl_seen_diagnosis": ctrl_seen_diagnosis,
        "g1_evaluator_parity": g1_parity,
        "elapsed_sec": elapsed_sec,
    }

    if dest_dir is not None:
        dest_dir.mkdir(parents=True, exist_ok=True)
        json_path = dest_dir / "diagnose_m4_train_result.json"
        md_path = dest_dir / "diagnose_m4_train_report.md"
        _atomic_write_json_safe(json_path, result)
        _atomic_write_text(md_path, format_markdown_report(result))
        result["output_paths"] = {
            "json": str(json_path),
            "markdown": str(md_path),
        }

    # Bersihkan referensi model/GPU sebelum keluar
    del model_runners
    gc.collect()
    if eff_dev.startswith("cuda"):
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return result


# --------------------------------------------------------------------------- CLI


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "WF #31 Paket C (#429) — Diagnosis RIFE, EMA Run 2, dan M4 G1 pada 24 triplet latih G1 "
            "(tabulasi silang gerak x jarak, dClean berbobot piksel, dan rekonsiliasi agregat; 0 dev/ctrl/holdout)."
        )
    )
    p.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT), help="Root repo/data WF30.")
    p.add_argument("--splits-dir", type=str, default=None, help="Direktori split WF30 (default: 09_WORK_WF30/data_v3).")
    p.add_argument(
        "--eval-frames-dir",
        type=str,
        default=None,
        help="Direktori PNG 1080p eval_frames_png (hanya 24 triplet latih G1 yang dibaca).",
    )
    p.add_argument(
        "--train-fullframe-dir",
        type=str,
        default=None,
        help="Opsional: direktori manifest train_fullframe Paket A (diprioritaskan jika diberikan).",
    )
    p.add_argument(
        "--ema-run2-ckpt",
        type=str,
        default=None,
        help="Path checkpoint EMA Run 2 (default: 09_WORK_WF30/runs/g1_overfit_C_rev7_run2/ema_g1_overfit_C.pt).",
    )
    p.add_argument(
        "--m4-g1-ckpt",
        type=str,
        default=None,
        help="Path checkpoint M4 G1 (default: 09_WORK_WF30/runs/g1_overfit_C_rev8_m192/ema_g1_overfit_C.pt).",
    )
    p.add_argument(
        "--extra-ckpt",
        action="append",
        default=[],
        help="Opsional checkpoint tambahan (berulang) dengan format LABEL=PATH (tetap hanya pada 24 triplet latih G1).",
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Direktori keluaran atomik JSON & Markdown (default: 09_WORK_WF30/runs/wf31_diagnose_m4_train).",
    )
    p.add_argument("--crop-size", type=int, default=DEFAULT_CROP_SIZE, help="Ukuran crop G1 (default: 576).")
    p.add_argument("--motion-thresh", type=float, default=DEFAULT_MOTION_THRESH, help="Ambang gerak piksel RGB MAD [0,1].")
    p.add_argument(
        "--strong-motion-thresh",
        type=float,
        default=DEFAULT_STRONG_MOTION_THRESH,
        help="Ambang tingkat gerak kuat untuk tabel sensitivitas 3 tingkat.",
    )
    p.add_argument("--device", type=str, default="cpu", choices=("cpu", "cuda"), help="Device eksekusi (default: cpu).")
    p.add_argument("--no-ema", action="store_true", help="Gunakan bobot raw state_dict alih-alih EMA.")
    p.add_argument("--dry-run-mock", action="store_true", help="Mode simulasi CPU deterministik tanpa GPU/checkpoint nyata.")
    p.add_argument("--mock-hw", type=int, default=128, help="Resolusi sintetis untuk --dry-run-mock.")
    p.add_argument(
        "--verify-g1-evaluator-parity",
        action="store_true",
        help="Opsional: verifikasi paritas angka langsung terhadap build_g1_inside_crop_evaluator (Paket B).",
    )
    p.add_argument(
        "--include-ctrl-seen",
        action="store_true",
        help=(
            "Khusus pasca-evaluasi G2: sertakan diagnosis terpisah pada 14 klip ctrl_seen. "
            "Wajib disertai --post-g2-result-json yang valid (mode bawaan: OFF, hanya 24 latih; dev/holdout tetap dilarang)."
        ),
    )
    p.add_argument(
        "--post-g2-result-json",
        type=str,
        default=None,
        help="Path g2_screen_result.json terverifikasi sebagai pengaman eksplisit untuk --include-ctrl-seen pasca-G2.",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    root = Path(args.data_root)
    out_dir = Path(args.out_dir) if args.out_dir is not None else (root / DEFAULT_OUT_DIR_REL)
    extra_specs = _parse_extra_ckpt_specs(args.extra_ckpt or [])

    res = run_m4_train_diagnosis(
        data_root=root,
        splits_dir=args.splits_dir,
        eval_frames_dir=args.eval_frames_dir,
        train_fullframe_dir=args.train_fullframe_dir,
        ema_run2_ckpt=args.ema_run2_ckpt,
        m4_g1_ckpt=args.m4_g1_ckpt,
        extra_ckpts=extra_specs,
        out_dir=out_dir,
        crop_size=int(args.crop_size),
        motion_thresh=float(args.motion_thresh),
        strong_motion_thresh=float(args.strong_motion_thresh),
        device=str(args.device),
        use_ema=(not bool(args.no_ema)),
        dry_run_mock=bool(args.dry_run_mock),
        mock_hw=int(args.mock_hw),
        verify_g1_evaluator_parity=bool(args.verify_g1_evaluator_parity),
        include_ctrl_seen=bool(args.include_ctrl_seen),
        post_g2_result_json=args.post_g2_result_json,
    )

    summary = {
        "schema_version": res["schema_version"],
        "dry_run_mock": res["dry_run_mock"],
        "device": res["device"],
        "n_triplets": res["n_triplets"],
        "n_clips": res["n_clips"],
        "series_counts": res["series_counts"],
        "dev_accessed": res["dev_accessed"],
        "holdout_accessed": res["holdout_accessed"],
        "ctrl_seen_accessed": res["ctrl_seen_accessed"],
        "dev_ctrl_holdout_accessed": res["dev_ctrl_holdout_accessed"],
        "post_g2_ctrl_seen_enabled": res["post_g2_ctrl_seen_enabled"],
        "comparison_table": res["comparison_table"],
        "cross_model_reconciliation_ok": res["cross_model_reconciliation"]["all_passed"],
        "ctrl_seen_comparison_table": (
            res["ctrl_seen_diagnosis"]["comparison_table"]
            if isinstance(res.get("ctrl_seen_diagnosis"), Mapping)
            else None
        ),
        "ctrl_seen_reconciliation_ok": (
            res["ctrl_seen_diagnosis"]["cross_model_reconciliation"]["all_passed"]
            if isinstance(res.get("ctrl_seen_diagnosis"), Mapping)
            else None
        ),
        "output_paths": res.get("output_paths"),
        "elapsed_sec": res["elapsed_sec"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
