"""WF #30 Package 30B — Sterile Split Auditor & Offline RAFT-AnimeRun Teacher Shard Builder.

Implements the locked WF #30 data & teacher supervision contract:
- Sterile G1/G2 train split: 1,529 triplets from DEMON_SLAYER + JUJUTSU_KAISEN
  (excluding dev56 and anat80).
- Zero overlap (Series_Group_ID, Series_ID+Episode_ID, clip_id, frame_hash)
  against dev unseen (AKUDAMA_DRIVE 8 + KATSUGEKI_TOUKEN_RANBU 8) and ALL
  locked holdouts (hold24, FATE_GROUP/GOD_OF_HIGH_SCHOOL/VIVY, Val v3, Test).
- Seen-series control (DEMON_SLAYER 8 + JUJUTSU_KAISEN 8): strict clip_id
  disjointness, zero frame_hash / source-range duplication, and explicit
  reporting of episode overlap (expected 903/1,529 triplets across 12/12
  control episodes).
- Fail-closed pre-decode guard rejecting any forbidden split/series/clip
  BEFORE decoding frames.
- Offline RAFT-AnimeRun half-resolution FP16 teacher supervision with separate
  masks (teacher_flow_t0/t1, valid_ba/bc with FB + in-bounds + warp_err < base,
  vis_target/vis_valid with ignore zone, clean_mask) stored in sequential
  shards with relative-path SHA-256 manifest.

Invariants:
- torch_on_import == False (lazy torch import only if real GPU models are built)
- 0 AST assert statements in production code
- 0 access/decode of hold24, Val v3, or Test frames
"""

from __future__ import annotations

import argparse
import csv
import functools
import hashlib
import json
import math
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np


# --------------------------------------------------------------------------- Locked Constants

WF30_SPLIT_SCHEMA_VERSION: str = "wf30_anime_v3_split_v2"
TEACHER_CACHE_SCHEMA_VERSION: str = "wf30_raft_teacher_halfres_fp16_v3"

TRAIN_SERIES_G1_G2: Tuple[str, ...] = ("DEMON_SLAYER", "JUJUTSU_KAISEN")
DEV_UNSEEN_SERIES: Tuple[str, ...] = ("AKUDAMA_DRIVE", "KATSUGEKI_TOUKEN_RANBU")
CTRL_SEEN_SERIES: Tuple[str, ...] = ("DEMON_SLAYER", "JUJUTSU_KAISEN")
# Two duplicate control clips whose 29/29 and 38/38 frames are byte-identical to train CLIP_2746 / CLIP_2769
EXCLUDED_DUPLICATE_CTRL_CLIPS: frozenset[str] = frozenset({"CLIP_2724", "CLIP_2793"})
HOLD24_SERIES: Tuple[str, ...] = ("NARUTO_GROUP", "SOLO_LEVELING", "WIND_BREAKER")
FORBIDDEN_HOLDOUT_G2_SERIES: Tuple[str, ...] = ("FATE_GROUP", "GOD_OF_HIGH_SCHOOL", "VIVY")
FORBIDDEN_EVAL_SERIES: frozenset[str] = frozenset(HOLD24_SERIES + FORBIDDEN_HOLDOUT_G2_SERIES)
FORBIDDEN_SPLIT_NAMES: frozenset[str] = frozenset(
    {"hold24", "val", "val_v3", "val_1080p", "val_1080p_v3", "test", "test_v3", "test_1080p", "test_1080p_v3", "holdout_g2"}
)
FORBIDDEN_PATH_TOKENS: Tuple[str, ...] = (
    "val_1080p",
    "val_v3",
    "test_1080p",
    "test_v3",
    "hold24",
    "test_triplets",
    "val_triplets",
    "val_manifest",
)

EXPECTED_TRAIN_1529_COUNT: int = 1529
EXPECTED_DEV_UNSEEN_COUNT: int = 16
EXPECTED_CTRL_SEEN_COUNT: int = 14

DEFAULT_DATA_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_PATCH_ROOT_REL: str = "05_PATCHES_576_V3_CLEAN"
DEFAULT_TRAIN_V3_MANIFEST_REL: str = "05_PATCHES_576_V3_CLEAN/train_v3_clean_manifest.csv"
DEFAULT_DEV56_MANIFEST_REL: str = "07_EVAL_RESULTS/wf26_precheck_multiscale_v4/dev56_locked_manifest.csv"
DEFAULT_ANAT80_MANIFEST_REL: str = "07_EVAL_RESULTS/m1_diag_anatomy_80/diagnosis_manifest_locked.csv"
DEFAULT_CLIP_META_REL: str = "02_CLIPS_APPROVED/metadata.csv"
DEFAULT_VAL_V3_MANIFEST_REL: str = "05_PATCHES_V3_EVAL/val_1080p_v3/val_v3_clean_manifest.csv"
DEFAULT_TEST_V3_MANIFEST_REL: str = "05_PATCHES_V3_EVAL/test_1080p_v3/test_v3_clean_manifest.csv"
RAFT_TEACHER_CKPT_REL: str = "06_CHECKPOINTS/flow_teachers/20000_raft-animerun-v2-ft_again.safetensors"
FLOWNET_CKPT_REL: str = "06_CHECKPOINTS/pretrained/flownet.pkl"
PINNED_FLOWNET_SHA256: str = "45c7f74156704769dc9f85cfcaf8552e1e926f9399dcfa3a553dee88fac6f53f"
PINNED_RAFT_SHA256: str = "77a52e9178afda73c44860ca996774780496341b84e588a15cd6c14d5fb2a81a"

# Teacher supervision thresholds (half-res pixel units for FB, [0,1] RGB L1 for warp/clean error)
FB_CONSISTENCY_ABS_PX: float = 1.5
FB_CONSISTENCY_REL: float = 0.05
VIS_POS_ERR_THRESH: float = 0.04
VIS_NEG_ERR_THRESH: float = 0.08
CLEAN_ANCHOR_ERR_THRESH: float = 0.03
DEFAULT_SHARD_SIZE: int = 4


# --------------------------------------------------------------------------- Low-Level Utilities


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_p = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_p), str(path))
    finally:
        if tmp_p.exists():
            tmp_p.unlink(missing_ok=True)


def _atomic_write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_p = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(fieldnames), extrasaction="ignore")
            writer.writeheader()
            for r in rows:
                writer.writerow(r)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_p), str(path))
    finally:
        if tmp_p.exists():
            tmp_p.unlink(missing_ok=True)


def _read_csv_rows(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Manifest CSV tidak ditemukan: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return [dict(r) for r in csv.DictReader(fh)]


def _norm_series(row: Mapping[str, Any]) -> str:
    return str(row.get("Series_Group_ID", row.get("series", ""))).strip().upper()


def _norm_clip_id(row: Mapping[str, Any]) -> str:
    return str(row.get("clip_id", row.get("Clip_ID", ""))).strip()


def _validate_relative_posix_path(rel_str: str, *, context: str) -> str:
    if (not isinstance(rel_str, str)) or (not rel_str.strip()):
        raise ValueError(f"{context}: path relatif kosong.")
    norm = rel_str.replace("\\", "/")
    if norm.startswith("/") or (len(norm) >= 2 and norm[1] == ":"):
        raise ValueError(f"{context}: path wajib relatif, bukan absolut ({rel_str!r}).")
    parts = [p for p in norm.split("/") if p]
    if any(p == ".." for p in parts):
        raise ValueError(f"{context}: path mengandung traversal '..' ({rel_str!r}).")
    return "/".join(parts)


# --------------------------------------------------------------------------- Sterility Guards (Pre-Decode)


def assert_sterile_wf30_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    allowed_series: Optional[Iterable[str]] = None,
    forbidden_clip_ids: Optional[Set[str]] = None,
    forbidden_series: Optional[Iterable[str]] = None,
    context: str = "wf30_split",
) -> None:
    """Fail-closed pre-decode guard rejecting hold24 / G2 holdout / Val v3 / Test rows."""
    forb_ser = set(FORBIDDEN_EVAL_SERIES)
    if forbidden_series is not None:
        forb_ser.update(str(s).strip().upper() for s in forbidden_series)
    allow_ser = {str(s).strip().upper() for s in allowed_series} if allowed_series is not None else None
    forb_cids = set(forbidden_clip_ids) if forbidden_clip_ids is not None else set()

    for idx, row in enumerate(rows):
        ser = _norm_series(row)
        cid = _norm_clip_id(row)
        tid = str(row.get("triplet_id", f"row_{idx}")).strip()
        if not ser or not cid:
            raise ValueError(f"{context}: baris {tid} tidak memiliki Series_Group_ID atau clip_id.")
        if ser in forb_ser:
            raise ValueError(f"{context}: menolak seri terlarang '{ser}' pada {tid} (fail-closed sebelum decode).")
        if (allow_ser is not None) and (ser not in allow_ser):
            raise ValueError(f"{context}: seri '{ser}' di luar allowlist {sorted(allow_ser)} pada {tid}.")
        if cid in forb_cids:
            raise ValueError(f"{context}: menolak clip_id terlarang '{cid}' pada {tid} (fail-closed sebelum decode).")

        for split_k in ("dev_split", "split"):
            sv = str(row.get(split_k, "")).strip().lower()
            if sv and sv in FORBIDDEN_SPLIT_NAMES:
                raise ValueError(f"{context}: menolak split terlarang '{sv}' pada {tid}.")

        for rel_k in ("rel_A", "rel_B", "rel_C", "video_path", "approved_path"):
            rv = str(row.get(rel_k, "")).strip().lower().replace("\\", "/")
            if not rv:
                continue
            for tok in FORBIDDEN_PATH_TOKENS:
                if tok in rv:
                    raise ValueError(f"{context}: menolak path terlarang '{rv}' (token='{tok}') pada {tid}.")


def _collect_frame_hashes(
    rows: Sequence[Mapping[str, Any]],
    *,
    patch_root: Path,
    context: str,
) -> Dict[str, Set[str]]:
    """Compute SHA-256 of encoded A/B/C patch bytes per triplet_id for exact frame-duplication audit."""
    out: Dict[str, Set[str]] = {}
    for row in rows:
        tid = str(row.get("triplet_id", "")).strip()
        hashes: Set[str] = set()
        for k in ("rel_A", "rel_B", "rel_C"):
            rel_s = _validate_relative_posix_path(str(row.get(k, "")), context=f"{context}:{tid}:{k}")
            p = (patch_root / rel_s).resolve()
            if not p.is_file():
                raise FileNotFoundError(f"{context}: file patch tidak ditemukan: {p}")
            hashes.add(_sha256_file(p))
        out[tid] = hashes
    return out


def _collect_source_frame_keys(rows: Sequence[Mapping[str, Any]]) -> Set[Tuple[str, int]]:
    keys: Set[Tuple[str, int]] = set()
    for row in rows:
        cid = _norm_clip_id(row)
        for k in ("idx_A", "idx_B", "idx_C"):
            raw = row.get(k)
            if raw is None or str(raw).strip() == "":
                continue
            keys.add((cid, int(raw)))
    return keys


def _compute_image_dhash64(path: Path) -> str:
    """Compute 64-bit difference hash (8x9 grayscale thumbnail) for near-duplicate frame detection."""
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Gagal membaca gambar untuk dHash: {path}")
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(bool(b))
    return f"{bits:016x}"


def _collect_frame_hashes_and_dhashes(
    rows: Sequence[Mapping[str, Any]],
    *,
    patch_root: Path,
    context: str,
) -> Tuple[Dict[str, Tuple[str, str, str]], Dict[str, Tuple[str, str, str]]]:
    """Return ({tid: (sha_A, sha_B, sha_C)}, {tid: (dhash_A, dhash_B, dhash_C)})."""
    shas: Dict[str, Tuple[str, str, str]] = {}
    dhashes: Dict[str, Tuple[str, str, str]] = {}
    for row in rows:
        tid = str(row.get("triplet_id", "")).strip()
        s_t: List[str] = []
        d_t: List[str] = []
        for col in ("rel_A", "rel_B", "rel_C"):
            rel = _validate_relative_posix_path(str(row.get(col, "")), context=f"{context}:{tid}:{col}")
            fp = patch_root / rel
            if not fp.is_file():
                raise FileNotFoundError(f"{context}: berkas patch tidak ditemukan untuk audit hash: {fp}")
            s_t.append(_sha256_file(fp))
            d_t.append(_compute_image_dhash64(fp))
        shas[tid] = (s_t[0], s_t[1], s_t[2])
        dhashes[tid] = (d_t[0], d_t[1], d_t[2])
    return shas, dhashes


def build_and_audit_wf30_splits(
    data_root: Path | str = DEFAULT_DATA_ROOT,
    *,
    train_manifest_path: Optional[Path | str] = None,
    dev56_manifest_path: Optional[Path | str] = None,
    anat80_manifest_path: Optional[Path | str] = None,
    clip_meta_path: Optional[Path | str] = None,
    val_v3_manifest_path: Optional[Path | str] = None,
    test_v3_manifest_path: Optional[Path | str] = None,
    patch_root: Optional[Path | str] = None,
    enforce_exact_counts: bool = True,
    check_frame_hashes: bool = True,
    require_eval_manifests: bool = True,
    out_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Build sterile WF #30 G1/G2 splits and audit zero leakage against dev_unseen & all locked holdouts.

    Note: Val v3 and Test manifests are ONLY read as CSV metadata (series/clip_id/triplet_id/rel_paths/original_path)
    to enforce zero leakage; zero frames from hold24, Val v3, or Test are ever decoded.
    """
    root = Path(data_root)
    p_train = Path(train_manifest_path) if train_manifest_path is not None else (root / DEFAULT_TRAIN_V3_MANIFEST_REL)
    p_dev56 = Path(dev56_manifest_path) if dev56_manifest_path is not None else (root / DEFAULT_DEV56_MANIFEST_REL)
    p_anat80 = Path(anat80_manifest_path) if anat80_manifest_path is not None else (root / DEFAULT_ANAT80_MANIFEST_REL)
    p_meta = Path(clip_meta_path) if clip_meta_path is not None else (root / DEFAULT_CLIP_META_REL)
    p_val = Path(val_v3_manifest_path) if val_v3_manifest_path is not None else (root / DEFAULT_VAL_V3_MANIFEST_REL)
    p_test = Path(test_v3_manifest_path) if test_v3_manifest_path is not None else (root / DEFAULT_TEST_V3_MANIFEST_REL)
    p_patches = Path(patch_root) if patch_root is not None else (root / DEFAULT_PATCH_ROOT_REL)

    train_all = _read_csv_rows(p_train)
    dev56_all = _read_csv_rows(p_dev56)
    anat80_all = _read_csv_rows(p_anat80)
    clip_meta_rows = _read_csv_rows(p_meta)
    clip_meta_by_id: Dict[str, Dict[str, str]] = {_norm_clip_id(r): r for r in clip_meta_rows}

    val_manifest_checked = p_val.is_file()
    test_manifest_checked = p_test.is_file()
    if require_eval_manifests:
        if not val_manifest_checked:
            raise FileNotFoundError(
                f"Manifest Val v3 wajib tersedia untuk audit sterilitas (#711): {p_val}"
            )
        if not test_manifest_checked:
            raise FileNotFoundError(
                f"Manifest Test v3 wajib tersedia untuk audit sterilitas (#711): {p_test}"
            )
    val_rows_meta = _read_csv_rows(p_val) if val_manifest_checked else []
    test_rows_meta = _read_csv_rows(p_test) if test_manifest_checked else []
    if require_eval_manifests:
        if len(val_rows_meta) == 0:
            raise ValueError(f"Manifest Val v3 kosong (0 baris) ditolak saat require_eval_manifests=True (#713): {p_val}")
        if len(test_rows_meta) == 0:
            raise ValueError(f"Manifest Test v3 kosong (0 baris) ditolak saat require_eval_manifests=True (#713): {p_test}")

    def _enrich_row(r: Mapping[str, Any]) -> Dict[str, Any]:
        cid = _norm_clip_id(r)
        cm = clip_meta_by_id.get(cid, {})
        d = dict(r)
        d["Series_Group_ID"] = _norm_series(r)
        d["clip_id"] = cid
        d["Series_ID"] = str(cm.get("Series_ID", d.get("Series_ID", ""))).strip()
        d["Episode_ID"] = str(cm.get("Episode_ID", d.get("Episode_ID", ""))).strip()
        orig_p = str(cm.get("original_path", d.get("original_path", ""))).strip()
        if orig_p:
            d["original_path"] = orig_p
        return d

    dev56_cids = {_norm_clip_id(r) for r in dev56_all}
    anat80_cids = {_norm_clip_id(r) for r in anat80_all}
    hold24_rows_meta = [_enrich_row(r) for r in dev56_all if str(r.get("dev_split", "")).strip().lower() == "hold24"]
    hold24_cids = {_norm_clip_id(r) for r in hold24_rows_meta}
    val_cids = {_norm_clip_id(r) for r in val_rows_meta}
    test_cids = {_norm_clip_id(r) for r in test_rows_meta}
    g2_holdout_cids = {_norm_clip_id(r) for r in anat80_all if _norm_series(r) in FORBIDDEN_HOLDOUT_G2_SERIES}
    g2_holdout_cids.update(_norm_clip_id(r) for r in train_all if _norm_series(r) in FORBIDDEN_HOLDOUT_G2_SERIES)

    all_forbidden_cids = hold24_cids | val_cids | test_cids | g2_holdout_cids

    # Build the 3 active G1/G2 splits
    train_rows = [
        _enrich_row(r)
        for r in train_all
        if (_norm_series(r) in TRAIN_SERIES_G1_G2)
        and (_norm_clip_id(r) not in dev56_cids)
        and (_norm_clip_id(r) not in anat80_cids)
    ]
    dev_unseen_rows = [
        _enrich_row(r)
        for r in dev56_all
        if str(r.get("dev_split", "")).strip().lower() == "cal32" and (_norm_series(r) in DEV_UNSEEN_SERIES)
    ]
    ctrl_seen_rows = [
        _enrich_row(r)
        for r in dev56_all
        if str(r.get("dev_split", "")).strip().lower() == "cal32"
        and (_norm_series(r) in CTRL_SEEN_SERIES)
        and (_norm_clip_id(r) not in EXCLUDED_DUPLICATE_CTRL_CLIPS)
    ]

    if enforce_exact_counts:
        if len(train_rows) != EXPECTED_TRAIN_1529_COUNT:
            raise ValueError(
                f"Jumlah train_rows steril wajib {EXPECTED_TRAIN_1529_COUNT}, ditemukan {len(train_rows)}."
            )
        if len(dev_unseen_rows) != EXPECTED_DEV_UNSEEN_COUNT:
            raise ValueError(
                f"Jumlah dev_unseen_rows (AKUDAMA+KATSUGEKI) wajib {EXPECTED_DEV_UNSEEN_COUNT}, ditemukan {len(dev_unseen_rows)}."
            )
        if len(ctrl_seen_rows) != EXPECTED_CTRL_SEEN_COUNT:
            raise ValueError(
                f"Jumlah ctrl_seen_rows (DS+JJK) wajib {EXPECTED_CTRL_SEEN_COUNT}, ditemukan {len(ctrl_seen_rows)}."
            )

    # Pre-decode sterility assertions on all 3 active splits
    assert_sterile_wf30_rows(
        train_rows,
        allowed_series=TRAIN_SERIES_G1_G2,
        forbidden_clip_ids=all_forbidden_cids | dev56_cids | anat80_cids,
        context="train_g1_g2",
    )
    assert_sterile_wf30_rows(
        dev_unseen_rows,
        allowed_series=DEV_UNSEEN_SERIES,
        forbidden_clip_ids=all_forbidden_cids,
        context="dev_unseen",
    )
    assert_sterile_wf30_rows(
        ctrl_seen_rows,
        allowed_series=CTRL_SEEN_SERIES,
        forbidden_clip_ids=all_forbidden_cids,
        context="ctrl_seen",
    )

    # Cross-split overlap checks
    train_cids = {_norm_clip_id(r) for r in train_rows}
    dev_unseen_cids = {_norm_clip_id(r) for r in dev_unseen_rows}
    ctrl_seen_cids = {_norm_clip_id(r) for r in ctrl_seen_rows}

    train_series = {_norm_series(r) for r in train_rows}
    dev_unseen_series = {_norm_series(r) for r in dev_unseen_rows}
    ctrl_seen_series = {_norm_series(r) for r in ctrl_seen_rows}
    active_series = train_series | dev_unseen_series | ctrl_seen_series
    locked_series = (
        set(FORBIDDEN_EVAL_SERIES)
        | {_norm_series(r) for r in hold24_rows_meta}
        | {_norm_series(r) for r in val_rows_meta}
        | {_norm_series(r) for r in test_rows_meta}
    )

    def _ep_pairs(rs: Sequence[Mapping[str, Any]]) -> Set[Tuple[str, str]]:
        return {
            (str(r.get("Series_ID", "")).strip(), str(r.get("Episode_ID", "")).strip())
            for r in rs
            if str(r.get("Series_ID", "")).strip() and str(r.get("Episode_ID", "")).strip()
        }

    train_eps = _ep_pairs(train_rows)
    dev_unseen_eps = _ep_pairs(dev_unseen_rows)
    ctrl_seen_eps = _ep_pairs(ctrl_seen_rows)
    locked_ep_rows = hold24_rows_meta + [_enrich_row(r) for r in val_rows_meta] + [_enrich_row(r) for r in test_rows_meta]
    locked_eps = _ep_pairs(locked_ep_rows)

    # Strict 0-overlap checks against dev_unseen and locked holdouts (all active splits vs locked #714)
    if train_series & dev_unseen_series:
        raise ValueError(f"Kebocoran seri train vs dev_unseen: {sorted(train_series & dev_unseen_series)}")
    if active_series & locked_series:
        raise ValueError(
            f"Kebocoran seri split aktif (train/dev_unseen/ctrl_seen) vs holdout/Val/Test (#714): "
            f"{sorted(active_series & locked_series)}"
        )
    if train_cids & dev_unseen_cids:
        raise ValueError(f"Kebocoran clip_id train vs dev_unseen: {sorted(train_cids & dev_unseen_cids)}")
    if train_cids & all_forbidden_cids:
        raise ValueError(f"Kebocoran clip_id train vs holdout/Val/Test: {sorted(train_cids & all_forbidden_cids)}")
    if train_eps & dev_unseen_eps:
        raise ValueError(f"Kebocoran episode train vs dev_unseen: {sorted(train_eps & dev_unseen_eps)}")
    if train_eps & locked_eps:
        raise ValueError(f"Kebocoran episode train vs holdout/Val/Test: {sorted(train_eps & locked_eps)}")

    # Control DS+JJK: strict 0 clip_id overlap & 0 source-frame overlap, explicit episode overlap report
    if train_cids & ctrl_seen_cids:
        raise ValueError(f"Kebocoran clip_id train vs ctrl_seen: {sorted(train_cids & ctrl_seen_cids)}")
    train_src_keys = _collect_source_frame_keys(train_rows)
    ctrl_src_keys = _collect_source_frame_keys(ctrl_seen_rows)
    if train_src_keys & ctrl_src_keys:
        raise ValueError(f"Duplikasi rentang frame sumber train vs ctrl_seen: {len(train_src_keys & ctrl_src_keys)}")

    shared_ctrl_eps = sorted(train_eps & ctrl_seen_eps)
    ep_overlap_triplets = [
        r
        for r in train_rows
        if (str(r.get("Series_ID", "")).strip(), str(r.get("Episode_ID", "")).strip()) in ctrl_seen_eps
    ]

    # Metadata-only audit against sealed locked splits (hold24 / Val v3 / Test) — 0 sealed frames decoded (#708/#711)
    def _norm_rel_paths_cross_role(rs: Sequence[Mapping[str, Any]]) -> Set[str]:
        out_p: Set[str] = set()
        for r in rs:
            for col in ("rel_A", "rel_B", "rel_C"):
                raw = str(r.get(col, "")).strip()
                if raw:
                    out_p.add(raw.replace("\\", "/").lstrip("./").lower())
        return out_p

    def _norm_orig_paths(rs: Sequence[Mapping[str, Any]]) -> Set[str]:
        out_o: Set[str] = set()
        for r in rs:
            cid = _norm_clip_id(r)
            raw = str(r.get("original_path") or clip_meta_by_id.get(cid, {}).get("original_path", "")).strip()
            if raw:
                out_o.add(raw.replace("\\", "/").lower())
        return out_o

    def _norm_tids(rs: Sequence[Mapping[str, Any]]) -> Set[str]:
        return {str(r.get("triplet_id", "")).strip() for r in rs if str(r.get("triplet_id", "")).strip()}

    active_rows = list(train_rows) + list(dev_unseen_rows) + list(ctrl_seen_rows)
    locked_tids = _norm_tids(locked_ep_rows)
    active_tids = _norm_tids(active_rows)
    if active_tids & locked_tids:
        raise ValueError(
            f"Kebocoran triplet_id active vs hold24/Val/Test (#708): {sorted(active_tids & locked_tids)[:5]}"
        )
    locked_rel_paths = _norm_rel_paths_cross_role(locked_ep_rows)
    active_rel_paths = _norm_rel_paths_cross_role(active_rows)
    if active_rel_paths & locked_rel_paths:
        raise ValueError(
            f"Kebocoran rel_A/B/C lintas peran active vs hold24/Val/Test (#708): "
            f"{sorted(active_rel_paths & locked_rel_paths)[:5]}"
        )
    locked_orig_paths = _norm_orig_paths(locked_ep_rows)
    active_orig_paths = _norm_orig_paths(active_rows)
    if active_orig_paths & locked_orig_paths:
        raise ValueError(
            f"Kebocoran original_path active vs hold24/Val/Test (#708): "
            f"{sorted(active_orig_paths & locked_orig_paths)[:5]}"
        )

    locked_metadata_audit: Dict[str, Any] = {
        "metadata_checked": True,
        "frame_hash_checked": False,
        "scope_note": "terpisah menurut metadata sumber (0 frame Val v3/Test/hold24 didekode)",
        "val_manifest_checked": bool(val_manifest_checked),
        "test_manifest_checked": bool(test_manifest_checked),
        "overlap_series": 0,
        "overlap_clip_id": 0,
        "overlap_triplet_id": 0,
        "overlap_rel_paths_cross_role": 0,
        "overlap_original_path": 0,
    }

    # Exact frame-hash + 64-bit dHash audit on active splits (default ON on real runs)
    frame_hash_audit: Dict[str, Any] = {
        "checked": bool(check_frame_hashes),
        "frame_hash_checked": bool(check_frame_hashes),
        "val_manifest_checked": bool(val_manifest_checked),
        "test_manifest_checked": bool(test_manifest_checked),
    }
    if check_frame_hashes:
        th_map, td_map = _collect_frame_hashes_and_dhashes(train_rows, patch_root=p_patches, context="train_frame_hash")
        du_map, dud_map = _collect_frame_hashes_and_dhashes(dev_unseen_rows, patch_root=p_patches, context="dev_unseen_frame_hash")
        cs_map, csd_map = _collect_frame_hashes_and_dhashes(ctrl_seen_rows, patch_root=p_patches, context="ctrl_seen_frame_hash")
        train_all_h = {h for hs in th_map.values() for h in hs}
        dev_unseen_all_h = {h for hs in du_map.values() for h in hs}
        ctrl_seen_all_h = {h for hs in cs_map.values() for h in hs}
        if train_all_h & dev_unseen_all_h:
            raise ValueError(
                f"Kebocoran frame_hash train vs dev_unseen: {len(train_all_h & dev_unseen_all_h)} frame identik."
            )
        if train_all_h & ctrl_seen_all_h:
            raise ValueError(
                f"Kebocoran frame_hash train vs ctrl_seen: {len(train_all_h & ctrl_seen_all_h)} frame identik."
            )
        train_all_d = {d for ds in td_map.values() for d in ds}
        dev_unseen_all_d = {d for ds in dud_map.values() for d in ds}
        ctrl_seen_all_d = {d for ds in csd_map.values() for d in ds}
        if train_all_d & dev_unseen_all_d:
            raise ValueError(
                f"Kebocoran frame dHash train vs dev_unseen: {len(train_all_d & dev_unseen_all_d)} frame identik."
            )
        if train_all_d & ctrl_seen_all_d:
            raise ValueError(
                f"Kebocoran frame dHash train vs ctrl_seen: {len(train_all_d & ctrl_seen_all_d)} frame identik."
            )
        dhash_digest = _sha256_bytes(
            json.dumps(
                {
                    "train": sorted(train_all_d),
                    "dev_unseen": sorted(dev_unseen_all_d),
                    "ctrl_seen": sorted(ctrl_seen_all_d),
                },
                sort_keys=True,
            ).encode("utf-8")
        )
        frame_hash_audit.update(
            {
                "n_train_unique_frame_hashes": len(train_all_h),
                "n_dev_unseen_unique_frame_hashes": len(dev_unseen_all_h),
                "n_ctrl_seen_unique_frame_hashes": len(ctrl_seen_all_h),
                "overlap_train_vs_dev_unseen": 0,
                "overlap_train_vs_ctrl_seen": 0,
                "dhash_overlap_train_vs_dev_unseen": 0,
                "dhash_overlap_train_vs_ctrl_seen": 0,
                "frame_dhash_audit_sha256": dhash_digest,
            }
        )

    source_manifests_sha: Dict[str, str] = {
        "train_v3_clean_manifest.csv": _sha256_file(p_train),
        "dev56_locked_manifest.csv": _sha256_file(p_dev56),
        "diagnosis_manifest_locked.csv": _sha256_file(p_anat80),
        "metadata.csv": _sha256_file(p_meta),
    }
    if p_val.is_file():
        source_manifests_sha["val_v3_clean_manifest.csv"] = _sha256_file(p_val)
    if p_test.is_file():
        source_manifests_sha["test_v3_clean_manifest.csv"] = _sha256_file(p_test)

    audit_report: Dict[str, Any] = {
        "schema_version": WF30_SPLIT_SCHEMA_VERSION,
        "counts": {
            "train_triplets": len(train_rows),
            "train_unique_clips": len(train_cids),
            "train_by_series": dict(sorted(Counter(_norm_series(r) for r in train_rows).items())),
            "dev_unseen_clips": len(dev_unseen_rows),
            "dev_unseen_by_series": dict(sorted(Counter(_norm_series(r) for r in dev_unseen_rows).items())),
            "ctrl_seen_clips": len(ctrl_seen_rows),
            "ctrl_seen_by_series": dict(sorted(Counter(_norm_series(r) for r in ctrl_seen_rows).items())),
            "locked_hold24_clips": len(hold24_cids),
            "locked_val_v3_clips": len(val_cids),
            "locked_test_v3_clips": len(test_cids),
        },
        "sterility": {
            "train_vs_dev_unseen_series_overlap": 0,
            "train_vs_dev_unseen_episode_overlap": 0,
            "train_vs_dev_unseen_clip_overlap": 0,
            "train_vs_locked_series_overlap": 0,
            "train_vs_locked_episode_overlap": 0,
            "train_vs_locked_clip_overlap": 0,
            "train_vs_ctrl_seen_clip_overlap": 0,
            "train_vs_ctrl_seen_source_frame_overlap": 0,
            "excluded_duplicate_ctrl_clips": sorted(EXCLUDED_DUPLICATE_CTRL_CLIPS),
            "val_manifest_checked": bool(val_manifest_checked),
            "test_manifest_checked": bool(test_manifest_checked),
            "locked_splits_metadata_audit": locked_metadata_audit,
            "frame_hash_audit": frame_hash_audit,
        },
        "ctrl_seen_episode_overlap_disclosure": {
            "n_train_triplets_sharing_ctrl_episode": len(ep_overlap_triplets),
            "n_train_triplets_total": len(train_rows),
            "n_ctrl_episodes_shared": len(shared_ctrl_eps),
            "n_ctrl_episodes_total": len(ctrl_seen_eps),
            "shared_episodes": [f"{s}:{e}" for s, e in shared_ctrl_eps],
        },
        "source_manifests_sha256": source_manifests_sha,
    }

    if out_dir is not None:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        train_fields = list(train_rows[0].keys()) if train_rows else ["triplet_id", "clip_id", "Series_Group_ID", "Series_ID", "Episode_ID"]
        dev_fields = list(dev_unseen_rows[0].keys()) if dev_unseen_rows else ["triplet_id", "clip_id", "Series_Group_ID", "Series_ID", "Episode_ID"]
        ctrl_fields = list(ctrl_seen_rows[0].keys()) if ctrl_seen_rows else dev_fields
        p_out_tr = od / "wf30_train_1529_manifest.csv"
        p_out_dv = od / "wf30_dev_unseen_16_manifest.csv"
        p_out_cs = od / "wf30_ctrl_seen_14_manifest.csv"
        _atomic_write_csv(p_out_tr, train_rows, train_fields)
        _atomic_write_csv(p_out_dv, dev_unseen_rows, dev_fields)
        _atomic_write_csv(p_out_cs, ctrl_seen_rows, ctrl_fields)
        audit_report["output_csv_sha256"] = {
            p_out_tr.name: _sha256_file(p_out_tr),
            p_out_dv.name: _sha256_file(p_out_dv),
            p_out_cs.name: _sha256_file(p_out_cs),
        }
        _atomic_write_json(od / "wf30_split_audit.json", audit_report)

    return {
        "train_rows": train_rows,
        "dev_unseen_rows": dev_unseen_rows,
        "ctrl_seen_rows": ctrl_seen_rows,
        "audit": audit_report,
    }


def select_g1_stratified_rows(
    train_rows: Sequence[Mapping[str, Any]],
    n_total: int = 24,
) -> List[Dict[str, Any]]:
    """Deterministically select stratified G1 rows: 12 DEMON_SLAYER + 12 JUJUTSU_KAISEN (interleaved)."""
    target = max(1, int(n_total))
    ds_rows = [dict(r) for r in train_rows if _norm_series(r) == "DEMON_SLAYER"]
    jjk_rows = [dict(r) for r in train_rows if _norm_series(r) == "JUJUTSU_KAISEN"]
    other_rows = [dict(r) for r in train_rows if _norm_series(r) not in ("DEMON_SLAYER", "JUJUTSU_KAISEN")]

    n_ds = target // 2
    n_jjk = target - n_ds
    sel_ds = ds_rows[:n_ds]
    sel_jjk = jjk_rows[:n_jjk]

    out: List[Dict[str, Any]] = []
    for i in range(max(len(sel_ds), len(sel_jjk))):
        if i < len(sel_ds):
            out.append(sel_ds[i])
        if i < len(sel_jjk):
            out.append(sel_jjk[i])

    if len(out) < min(target, len(train_rows)):
        used = {str(r.get("triplet_id", "")) for r in out}
        for r in ds_rows[len(sel_ds) :] + jjk_rows[len(sel_jjk) :] + other_rows:
            if len(out) >= target:
                break
            tid = str(r.get("triplet_id", ""))
            if tid not in used:
                out.append(r)
                used.add(tid)
    return out


def load_and_verify_prebuilt_wf30_splits(
    splits_dir: Path | str,
    *,
    enforce_exact_counts: bool = True,
    require_frame_hashes_checked: bool = True,
    require_eval_manifests_checked: Optional[bool] = None,
) -> Dict[str, Any]:
    """Load prebuilt WF #30 split CSVs (e.g. in Colab) with fail-closed SHA-256, hash-audit, eval-manifest, & sterility checks."""
    sd = Path(splits_dir)
    audit_p = sd / "wf30_split_audit.json"
    if not audit_p.is_file():
        raise FileNotFoundError(f"wf30_split_audit.json tidak ditemukan di splits_dir: {audit_p}")
    with audit_p.open("r", encoding="utf-8") as fh:
        audit = json.load(fh)
    if str(audit.get("schema_version", "")) != WF30_SPLIT_SCHEMA_VERSION:
        raise ValueError(
            f"Prebuilt split schema_version mismatch: {audit.get('schema_version')!r} != {WF30_SPLIT_SCHEMA_VERSION!r}"
        )
    ster = audit.get("sterility", {})
    if require_frame_hashes_checked:
        fha = ster.get("frame_hash_audit", {}) if isinstance(ster, Mapping) else {}
        if not isinstance(fha, Mapping) or (fha.get("checked") is not True):
            raise ValueError(
                "Prebuilt split ditolak (#718): frame_hash_audit.checked wajib True (bool ketat)."
            )
        if not str(fha.get("frame_dhash_audit_sha256", "")).strip():
            raise ValueError(
                "Prebuilt split ditolak: frame_dhash_audit_sha256 kosong (wajib audit dHash)."
            )
    eff_req_eval = bool(require_frame_hashes_checked) if require_eval_manifests_checked is None else bool(require_eval_manifests_checked)
    if eff_req_eval:
        raw_val = ster.get("val_manifest_checked") if isinstance(ster, Mapping) else None
        raw_test = ster.get("test_manifest_checked") if isinstance(ster, Mapping) else None
        val_ok = raw_val is True
        test_ok = raw_test is True
        if (not val_ok) or (not test_ok):
            raise ValueError(
                f"Prebuilt split ditolak (#711/#718): val_manifest_checked={raw_val!r}, "
                f"test_manifest_checked={raw_test!r} (keduanya wajib True bool ketat)."
            )
        lma = ster.get("locked_splits_metadata_audit", {}) if isinstance(ster, Mapping) else {}
        if (not isinstance(lma, Mapping)) or (lma.get("metadata_checked") is not True):
            raise ValueError(
                "Prebuilt split ditolak (#708/#718): locked_splits_metadata_audit.metadata_checked wajib True (bool ketat)."
            )
    csv_shas = audit.get("output_csv_sha256")
    if not isinstance(csv_shas, Mapping):
        raise ValueError("wf30_split_audit.json tidak memiliki output_csv_sha256.")

    req_files = (
        "wf30_train_1529_manifest.csv",
        "wf30_dev_unseen_16_manifest.csv",
        "wf30_ctrl_seen_14_manifest.csv",
    )
    for fname in req_files:
        fp = sd / fname
        if not fp.is_file():
            raise FileNotFoundError(f"Prebuilt split CSV hilang: {fp}")
        exp_sha = str(csv_shas.get(fname, ""))
        got_sha = _sha256_file(fp)
        if not exp_sha or got_sha != exp_sha:
            raise ValueError(f"SHA-256 prebuilt split '{fname}' mismatch ({got_sha} != {exp_sha!r}).")

    train_rows = _read_csv_rows(sd / "wf30_train_1529_manifest.csv")
    dev_unseen_rows = _read_csv_rows(sd / "wf30_dev_unseen_16_manifest.csv")
    ctrl_seen_rows = _read_csv_rows(sd / "wf30_ctrl_seen_14_manifest.csv")

    if enforce_exact_counts:
        if len(train_rows) != EXPECTED_TRAIN_1529_COUNT:
            raise ValueError(f"Prebuilt train_rows wajib {EXPECTED_TRAIN_1529_COUNT}, ditemukan {len(train_rows)}.")
        if len(dev_unseen_rows) != EXPECTED_DEV_UNSEEN_COUNT:
            raise ValueError(f"Prebuilt dev_unseen_rows wajib {EXPECTED_DEV_UNSEEN_COUNT}, ditemukan {len(dev_unseen_rows)}.")
        if len(ctrl_seen_rows) != EXPECTED_CTRL_SEEN_COUNT:
            raise ValueError(f"Prebuilt ctrl_seen_rows wajib {EXPECTED_CTRL_SEEN_COUNT}, ditemukan {len(ctrl_seen_rows)}.")

    # Re-assert sterility on every loaded row (fail-closed against tampered CSVs)
    assert_sterile_wf30_rows(train_rows, allowed_series=TRAIN_SERIES_G1_G2, context="prebuilt:train")
    assert_sterile_wf30_rows(dev_unseen_rows, allowed_series=DEV_UNSEEN_SERIES, context="prebuilt:dev_unseen")
    assert_sterile_wf30_rows(
        ctrl_seen_rows,
        allowed_series=CTRL_SEEN_SERIES,
        forbidden_clip_ids=set(EXCLUDED_DUPLICATE_CTRL_CLIPS),
        context="prebuilt:ctrl_seen",
    )
    tr_c = {_norm_clip_id(r) for r in train_rows}
    if tr_c & {_norm_clip_id(r) for r in dev_unseen_rows}:
        raise ValueError("Prebuilt split bocor clip_id train vs dev_unseen.")
    if tr_c & {_norm_clip_id(r) for r in ctrl_seen_rows}:
        raise ValueError("Prebuilt split bocor clip_id train vs ctrl_seen.")

    return {
        "train_rows": train_rows,
        "dev_unseen_rows": dev_unseen_rows,
        "ctrl_seen_rows": ctrl_seen_rows,
        "audit": audit,
    }


# --------------------------------------------------------------------------- Offline RAFT Teacher Supervision (Half-Res FP16)


def _warp_hwc_with_flow_2hw(img_hwc: np.ndarray, flow_2hw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Bilinearly warp HxWxC float32 image with 2xHxW flow (dx, dy) and return (warped, in_bounds_bool)."""
    h, w = img_hwc.shape[:2]
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    map_x = gx + flow_2hw[0].astype(np.float32)
    map_y = gy + flow_2hw[1].astype(np.float32)
    in_bounds = (map_x >= 0.0) & (map_x <= float(w - 1)) & (map_y >= 0.0) & (map_y <= float(h - 1))
    warped = cv2.remap(
        img_hwc.astype(np.float32),
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if warped.ndim == 2 and img_hwc.ndim == 3:
        warped = warped[:, :, None]
    return warped.astype(np.float32), in_bounds


def _fb_consistency_mask_2hw(flow_fwd: np.ndarray, flow_bwd: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Forward-backward consistency check at half-res (both flows in half-res pixel units)."""
    h, w = flow_fwd.shape[1], flow_fwd.shape[2]
    bwd_hwc = np.transpose(flow_bwd.astype(np.float32), (1, 2, 0))
    bwd_warped_hwc, in_bounds = _warp_hwc_with_flow_2hw(bwd_hwc, flow_fwd)
    bwd_warped = np.transpose(bwd_warped_hwc, (2, 0, 1))
    fb_diff = flow_fwd.astype(np.float32) + bwd_warped
    fb_err = np.sqrt(np.sum(fb_diff * fb_diff, axis=0)).astype(np.float32)
    mag_fwd = np.sqrt(np.sum(flow_fwd * flow_fwd, axis=0)).astype(np.float32)
    mag_bwd = np.sqrt(np.sum(bwd_warped * bwd_warped, axis=0)).astype(np.float32)
    thresh = FB_CONSISTENCY_ABS_PX + FB_CONSISTENCY_REL * np.maximum(mag_fwd, mag_bwd)
    consistent = in_bounds & (fb_err <= thresh)
    return consistent, in_bounds


def _resize_flow_to_halfres(flow_2hw: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    """Resize 2xHxW flow to target (H_half, W_half) and scale displacement vectors proportionally."""
    src_h, src_w = int(flow_2hw.shape[1]), int(flow_2hw.shape[2])
    dst_h, dst_w = int(target_hw[0]), int(target_hw[1])
    if (src_h, src_w) == (dst_h, dst_w):
        return flow_2hw.astype(np.float32)
    sx = float(dst_w) / float(max(1, src_w))
    sy = float(dst_h) / float(max(1, src_h))
    u = cv2.resize(flow_2hw[0].astype(np.float32), (dst_w, dst_h), interpolation=cv2.INTER_AREA) * sx
    v = cv2.resize(flow_2hw[1].astype(np.float32), (dst_w, dst_h), interpolation=cv2.INTER_AREA) * sy
    return np.stack([u, v], axis=0).astype(np.float32)


def _mock_raft_flow_2hw(img_src: np.ndarray, img_dst: np.ndarray) -> np.ndarray:
    """Deterministic lightweight CPU mock flow for unit tests (zero GPU, zero torch)."""
    h, w = img_src.shape[:2]
    diff = (img_dst.astype(np.float32) - img_src.astype(np.float32)).mean(axis=2)
    gx = cv2.Sobel(diff, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(diff, cv2.CV_32F, 0, 1, ksize=3)
    u = np.clip(gx * 2.0, -8.0, 8.0)
    v = np.clip(gy * 2.0, -8.0, 8.0)
    return np.stack([u, v], axis=0).astype(np.float32)


def _mock_base_rife_pred(img_a: np.ndarray, img_c: np.ndarray, t: float = 0.5) -> Dict[str, np.ndarray]:
    pred = ((1.0 - float(t)) * img_a.astype(np.float32) + float(t) * img_c.astype(np.float32)).astype(np.float32)
    return {"pred": pred, "w0": img_a.astype(np.float32), "w1": img_c.astype(np.float32)}


def compute_visibility_labels(
    fb_ok: np.ndarray,
    in_bounds: np.ndarray,
    err_warp: np.ndarray,
    *,
    pos_thresh: float = VIS_POS_ERR_THRESH,
    neg_thresh: float = VIS_NEG_ERR_THRESH,
) -> Tuple[np.ndarray, np.ndarray]:
    """Canonical shared visibility labeling for BOTH teacher shards & G2 Vis AUC.

    - pos (visible=1): fb_ok & in_bounds & (err_warp <= pos_thresh)
    - neg (occluded=0): ((~fb_ok) | (~in_bounds)) & (err_warp >= neg_thresh)
    - ignore zone (valid=0): everything else
    Returns (target_bool_visible, valid_bool).
    """
    fb = np.asarray(fb_ok, dtype=bool)
    inb = np.asarray(in_bounds, dtype=bool)
    err = np.asarray(err_warp, dtype=np.float32)
    pos = fb & inb & (err <= float(pos_thresh))
    neg = ((~fb) | (~inb)) & (err >= float(neg_thresh))
    return pos, (pos | neg)


def compute_clean_mask_halfres(
    base_pred_hwc: np.ndarray,
    gt_hwc: np.ndarray,
    *,
    err_thresh: float = CLEAN_ANCHOR_ERR_THRESH,
) -> np.ndarray:
    """Hitung `clean_mask` half-res kanonik (`uint8`, `(1, H//2, W//2)`) dari `base_pred_hwc` & `gt_hwc` float [0,1]."""
    base_arr = np.asarray(base_pred_hwc, dtype=np.float32)
    gt_arr = np.asarray(gt_hwc, dtype=np.float32)
    if base_arr.shape != gt_arr.shape or base_arr.ndim != 3 or base_arr.shape[2] != 3:
        raise ValueError(
            f"compute_clean_mask_halfres wajib menerima HxWx3 seragam, diterima: base={base_arr.shape}, gt={gt_arr.shape}"
        )
    h, w = int(base_arr.shape[0]), int(base_arr.shape[1])
    if h < 4 or w < 4:
        raise ValueError(f"Resolusi terlalu kecil untuk compute_clean_mask_halfres: {(h, w)}")
    if not (np.all(np.isfinite(base_arr)) and np.all(np.isfinite(gt_arr))):
        raise ValueError("Input non-finite pada compute_clean_mask_halfres.")
    if isinstance(err_thresh, bool) or not np.isfinite(float(err_thresh)) or float(err_thresh) < 0.0:
        raise ValueError(f"err_thresh wajib float finite >= 0.0, diterima: {err_thresh!r}")
    hh, hw = h // 2, w // 2
    base_h = cv2.resize(base_arr, (hw, hh), interpolation=cv2.INTER_AREA).astype(np.float32)
    gt_h = cv2.resize(gt_arr, (hw, hh), interpolation=cv2.INTER_AREA).astype(np.float32)
    err_base = np.mean(np.abs(base_h - gt_h), axis=2).astype(np.float32)
    return (err_base <= float(err_thresh)).astype(np.uint8)[None, :, :]


def compute_teacher_supervision_halfres(
    img_a: np.ndarray,
    img_b_gt: np.ndarray,
    img_c: np.ndarray,
    *,
    raft_flow_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    base_rife_fn: Callable[[np.ndarray, np.ndarray, float], Any],
    t_val: float = 0.5,
    require_per_side_warps: bool = True,
) -> Dict[str, np.ndarray]:
    """Compute offline half-res FP16 teacher flows & separate supervision masks (training-only).

    Returns dict of numpy arrays at half resolution (H//2, W//2) plus full-res base_pred_u8:
    - teacher_flow_t0: float16 [2, H/2, W/2] (B -> A flow in half-res pixel units)
    - teacher_flow_t1: float16 [2, H/2, W/2] (B -> C flow in half-res pixel units)
    - valid_ba: uint8 [1, H/2, W/2] (FB consistent & in-bounds & err_ba < |w0_h - B_h|)
    - valid_bc: uint8 [1, H/2, W/2] (FB consistent & in-bounds & err_bc < |w1_h - B_h|)
    - vis_target: uint8 [2, H/2, W/2] (1=visible, 0=occluded per side)
    - vis_valid: uint8 [2, H/2, W/2] (1=supervised, 0=ignore zone per side)
    - clean_mask: uint8 [1, H/2, W/2] (1 where base RIFE error <= CLEAN_ANCHOR_ERR_THRESH)
    - base_pred_u8: uint8 [3, H, W] (frozen RIFE s10 prediction for clean-anchor target)
    """
    a = np.asarray(img_a, dtype=np.float32)
    b = np.asarray(img_b_gt, dtype=np.float32)
    c = np.asarray(img_c, dtype=np.float32)
    if a.shape != b.shape or a.shape != c.shape or a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(f"Bentuk triplet tidak valid: A={a.shape}, B={b.shape}, C={c.shape}")
    h, w = int(a.shape[0]), int(a.shape[1])
    if h < 4 or w < 4:
        raise ValueError(f"Resolusi triplet terlalu kecil: {(h, w)}")
    hh, hw = h // 2, w // 2

    # 4-pass RAFT teacher (B->A, A->B, B->C, C->B) + 1-pass frozen base RIFE (returns pred, w0, w1)
    f_ba_raw = np.asarray(raft_flow_fn(b, a), dtype=np.float32)
    f_ab_raw = np.asarray(raft_flow_fn(a, b), dtype=np.float32)
    f_bc_raw = np.asarray(raft_flow_fn(b, c), dtype=np.float32)
    f_cb_raw = np.asarray(raft_flow_fn(c, b), dtype=np.float32)
    base_pred_raw = base_rife_fn(a, c, float(t_val))
    if isinstance(base_pred_raw, Mapping):
        if "pred" not in base_pred_raw:
            raise ValueError("base_rife_fn mapping wajib memuat kunci 'pred'.")
        base_pred = np.asarray(base_pred_raw["pred"], dtype=np.float32)
        if require_per_side_warps and (("w0" not in base_pred_raw) or ("w1" not in base_pred_raw)):
            raise ValueError(
                "base_rife_fn wajib mengembalikan kunci 'w0' dan 'w1' pada mode non-mock (fail-closed per-side warp mask)."
            )
        base_w0 = np.asarray(base_pred_raw.get("w0", base_pred), dtype=np.float32)
        base_w1 = np.asarray(base_pred_raw.get("w1", base_pred), dtype=np.float32)
    else:
        if require_per_side_warps:
            raise ValueError(
                "base_rife_fn wajib mengembalikan dict {'pred','w0','w1'} pada mode non-mock (0 fallback ke blend pred)."
            )
        base_pred = np.asarray(base_pred_raw, dtype=np.float32)
        base_w0 = base_pred
        base_w1 = base_pred

    for name, arr in (
        ("flow_ba", f_ba_raw),
        ("flow_ab", f_ab_raw),
        ("flow_bc", f_bc_raw),
        ("flow_cb", f_cb_raw),
        ("base_pred", base_pred),
        ("base_w0", base_w0),
        ("base_w1", base_w1),
    ):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Teacher supervision non-finite pada {name}.")

    f_ba = _resize_flow_to_halfres(f_ba_raw, (hh, hw))
    f_ab = _resize_flow_to_halfres(f_ab_raw, (hh, hw))
    f_bc = _resize_flow_to_halfres(f_bc_raw, (hh, hw))
    f_cb = _resize_flow_to_halfres(f_cb_raw, (hh, hw))

    a_h = cv2.resize(a, (hw, hh), interpolation=cv2.INTER_AREA).astype(np.float32)
    b_h = cv2.resize(b, (hw, hh), interpolation=cv2.INTER_AREA).astype(np.float32)
    c_h = cv2.resize(c, (hw, hh), interpolation=cv2.INTER_AREA).astype(np.float32)
    w0_h = cv2.resize(base_w0, (hw, hh), interpolation=cv2.INTER_AREA).astype(np.float32)
    w1_h = cv2.resize(base_w1, (hw, hh), interpolation=cv2.INTER_AREA).astype(np.float32)

    fb_ok_ba, inb_ba = _fb_consistency_mask_2hw(f_ba, f_ab)
    fb_ok_bc, inb_bc = _fb_consistency_mask_2hw(f_bc, f_cb)

    warp_a, _ = _warp_hwc_with_flow_2hw(a_h, f_ba)
    warp_c, _ = _warp_hwc_with_flow_2hw(c_h, f_bc)

    err_ba = np.mean(np.abs(warp_a - b_h), axis=2).astype(np.float32)
    err_bc = np.mean(np.abs(warp_c - b_h), axis=2).astype(np.float32)
    err_rife_w0 = np.mean(np.abs(w0_h - b_h), axis=2).astype(np.float32)
    err_rife_w1 = np.mean(np.abs(w1_h - b_h), axis=2).astype(np.float32)

    # Separate mask 1: teacher flow valid ONLY when FB-consistent, in-bounds, AND strictly better than RIFE per-side warp
    valid_ba = (fb_ok_ba & inb_ba & (err_ba < err_rife_w0)).astype(np.uint8)[None, :, :]
    valid_bc = (fb_ok_bc & inb_bc & (err_bc < err_rife_w1)).astype(np.uint8)[None, :, :]

    # Separate mask 2: canonical shared visibility BCE target & valid mask with explicit ignore zone
    pos_0, vis_v0 = compute_visibility_labels(fb_ok_ba, inb_ba, err_ba)
    pos_1, vis_v1 = compute_visibility_labels(fb_ok_bc, inb_bc, err_bc)

    vis_target = np.stack([pos_0.astype(np.uint8), pos_1.astype(np.uint8)], axis=0)
    vis_valid = np.stack([vis_v0.astype(np.uint8), vis_v1.astype(np.uint8)], axis=0)

    # Separate mask 3: clean anchor mask (independent of teacher flow / visibility)
    clean_mask = compute_clean_mask_halfres(base_pred, b, err_thresh=CLEAN_ANCHOR_ERR_THRESH)

    f_ba_fp16 = np.clip(f_ba, -65000.0, 65000.0).astype(np.float16)
    f_bc_fp16 = np.clip(f_bc, -65000.0, 65000.0).astype(np.float16)
    base_pred_u8 = np.transpose(np.clip(np.round(base_pred * 255.0), 0.0, 255.0).astype(np.uint8), (2, 0, 1))

    return {
        "teacher_flow_t0": f_ba_fp16,
        "teacher_flow_t1": f_bc_fp16,
        "valid_ba": valid_ba,
        "valid_bc": valid_bc,
        "vis_target": vis_target,
        "vis_valid": vis_valid,
        "clean_mask": clean_mask,
        "base_pred_u8": base_pred_u8,
    }


def _decode_rgb_float01(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Gagal membaca gambar patch: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return (rgb.astype(np.float32) / 255.0).clip(0.0, 1.0)


def _build_real_teacher_models(data_root: Path, device: str) -> Dict[str, Any]:
    """Lazy-import real RAFT-AnimeRun + frozen base RIFE s10 models (called ONLY on non-mock)."""
    from scripts.precheck_v4.multiscale_arms import build_precheck_v4_models

    return build_precheck_v4_models(data_root=data_root, device=device, dry_run_mock=False)


# --------------------------------------------------------------------------- Sequential Shards & Manifest


def build_teacher_shards(
    rows: Sequence[Mapping[str, Any]],
    out_dir: Path | str,
    *,
    data_root: Path | str = DEFAULT_DATA_ROOT,
    patch_root: Optional[Path | str] = None,
    shard_size: int = DEFAULT_SHARD_SIZE,
    device: str = "cpu",
    dry_run_mock: bool = False,
    raft_flow_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    base_rife_fn: Optional[Callable[[np.ndarray, np.ndarray, float], np.ndarray]] = None,
    allowed_series: Optional[Iterable[str]] = TRAIN_SERIES_G1_G2,
    forbidden_clip_ids: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Extract offline half-res FP16 teacher supervision into sequential .npz shards + relative SHA-256 manifest."""
    if isinstance(shard_size, bool) or (not isinstance(shard_size, int)) or shard_size < 1:
        raise ValueError(f"shard_size wajib int >= 1, diterima: {shard_size!r}")
    if len(rows) == 0:
        raise ValueError("rows kosong; tidak dapat membangun teacher shards.")

    # Fail-closed sterility check BEFORE touching disk images or models!
    assert_sterile_wf30_rows(
        rows,
        allowed_series=allowed_series,
        forbidden_clip_ids=forbidden_clip_ids,
        context="build_teacher_shards",
    )

    root = Path(data_root)
    p_patches = Path(patch_root) if patch_root is not None else (root / DEFAULT_PATCH_ROOT_REL)
    od = Path(out_dir)
    shards_dir = od / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    if raft_flow_fn is None or base_rife_fn is None:
        if dry_run_mock:
            raft_fn = raft_flow_fn if raft_flow_fn is not None else _mock_raft_flow_2hw
            rife_fn = base_rife_fn if base_rife_fn is not None else _mock_base_rife_pred
        else:
            models = _build_real_teacher_models(root, device=device)
            raft_fn = raft_flow_fn if raft_flow_fn is not None else models["raft_flow_fn"]
            rife_fn = base_rife_fn if base_rife_fn is not None else models["rife_s10_fn"]
    else:
        raft_fn = raft_flow_fn
        rife_fn = base_rife_fn

    shard_entries: List[Dict[str, Any]] = []
    triplet_index: Dict[str, Dict[str, Any]] = {}
    code_sha = _sha256_file(Path(__file__).resolve())

    raft_ckpt_p = root / RAFT_TEACHER_CKPT_REL
    flownet_ckpt_p = root / FLOWNET_CKPT_REL
    custom_fns_provided = (raft_flow_fn is not None) and (base_rife_fn is not None)
    if dry_run_mock:
        raft_sha = "dry_run_mock"
        flownet_sha = "dry_run_mock"
    else:
        if not raft_ckpt_p.is_file():
            if not custom_fns_provided:
                raise FileNotFoundError(f"Checkpoint RAFT wajib ada pada mode non-mock: {raft_ckpt_p}")
            raft_sha = "custom_injected"
        else:
            raft_sha = _sha256_file(raft_ckpt_p)
            if (not custom_fns_provided) and raft_sha != PINNED_RAFT_SHA256:
                raise ValueError(f"SHA-256 RAFT mismatch saat build_teacher_shards: {raft_sha} != {PINNED_RAFT_SHA256}")
        if not flownet_ckpt_p.is_file():
            if not custom_fns_provided:
                raise FileNotFoundError(f"Checkpoint flownet.pkl wajib ada pada mode non-mock: {flownet_ckpt_p}")
            flownet_sha = "custom_injected"
        else:
            flownet_sha = _sha256_file(flownet_ckpt_p)
            if (not custom_fns_provided) and flownet_sha != PINNED_FLOWNET_SHA256:
                raise ValueError(f"SHA-256 flownet.pkl mismatch saat build_teacher_shards: {flownet_sha} != {PINNED_FLOWNET_SHA256}")

    for s_idx, start in enumerate(range(0, len(rows), shard_size)):
        chunk = rows[start : start + shard_size]
        tids: List[str] = []
        f_t0_list: List[np.ndarray] = []
        f_t1_list: List[np.ndarray] = []
        v_ba_list: List[np.ndarray] = []
        v_bc_list: List[np.ndarray] = []
        vis_t_list: List[np.ndarray] = []
        vis_v_list: List[np.ndarray] = []
        cln_list: List[np.ndarray] = []
        base_u8_list: List[np.ndarray] = []

        for local_i, row in enumerate(chunk):
            tid = str(row["triplet_id"]).strip()
            rel_a = _validate_relative_posix_path(str(row["rel_A"]), context=f"shard_{s_idx}:{tid}:rel_A")
            rel_b = _validate_relative_posix_path(str(row["rel_B"]), context=f"shard_{s_idx}:{tid}:rel_B")
            rel_c = _validate_relative_posix_path(str(row["rel_C"]), context=f"shard_{s_idx}:{tid}:rel_C")
            img_a = _decode_rgb_float01(p_patches / rel_a)
            img_b = _decode_rgb_float01(p_patches / rel_b)
            img_c = _decode_rgb_float01(p_patches / rel_c)
            sup = compute_teacher_supervision_halfres(
                img_a,
                img_b,
                img_c,
                raft_flow_fn=raft_fn,
                base_rife_fn=rife_fn,
                t_val=0.5,
                require_per_side_warps=(not dry_run_mock),
            )
            tids.append(tid)
            f_t0_list.append(sup["teacher_flow_t0"])
            f_t1_list.append(sup["teacher_flow_t1"])
            v_ba_list.append(sup["valid_ba"])
            v_bc_list.append(sup["valid_bc"])
            vis_t_list.append(sup["vis_target"])
            vis_v_list.append(sup["vis_valid"])
            cln_list.append(sup["clean_mask"])
            base_u8_list.append(sup["base_pred_u8"])

        shard_rel = f"shards/shard_{s_idx:04d}.npz"
        shard_path = od / shard_rel
        # Atomic write via temp file in same directory
        fd, tmp_name = tempfile.mkstemp(prefix=f".shard_{s_idx:04d}.", suffix=".npz", dir=str(shards_dir))
        os.close(fd)
        tmp_p = Path(tmp_name)
        try:
            np.savez(
                str(tmp_p),
                triplet_ids=np.asarray(tids, dtype=str),
                teacher_flow_t0=np.stack(f_t0_list, axis=0),
                teacher_flow_t1=np.stack(f_t1_list, axis=0),
                valid_ba=np.stack(v_ba_list, axis=0),
                valid_bc=np.stack(v_bc_list, axis=0),
                vis_target=np.stack(vis_t_list, axis=0),
                vis_valid=np.stack(vis_v_list, axis=0),
                clean_mask=np.stack(cln_list, axis=0),
                base_pred_u8=np.stack(base_u8_list, axis=0),
            )
            os.replace(str(tmp_p), str(shard_path))
        finally:
            if tmp_p.exists():
                tmp_p.unlink(missing_ok=True)

        shard_sha = _sha256_file(shard_path)
        half_hw = [int(f_t0_list[0].shape[1]), int(f_t0_list[0].shape[2])]
        shard_entries.append(
            {
                "shard_idx": s_idx,
                "rel_path": shard_rel,
                "sha256": shard_sha,
                "n_triplets": len(tids),
                "half_hw": half_hw,
                "bytes": int(shard_path.stat().st_size),
            }
        )
        for local_i, tid in enumerate(tids):
            if tid in triplet_index:
                raise ValueError(f"Duplikat triplet_id '{tid}' saat membangun teacher shards.")
            triplet_index[tid] = {"shard_idx": s_idx, "rel_path": shard_rel, "local_idx": local_i}

    manifest: Dict[str, Any] = {
        "schema_version": TEACHER_CACHE_SCHEMA_VERSION,
        "dry_run_mock": bool(dry_run_mock),
        "code_sha256": code_sha,
        "raft_ckpt_sha256": raft_sha,
        "flownet_sha256": flownet_sha,
        "n_triplets": len(triplet_index),
        "n_shards": len(shard_entries),
        "shard_size": int(shard_size),
        "shards": shard_entries,
        "triplet_index": triplet_index,
    }
    manifest_path = od / "teacher_shards_manifest.json"
    _atomic_write_json(manifest_path, manifest)
    return manifest


def verify_teacher_shards_manifest(
    manifest_path: Path | str,
    *,
    shards_root: Optional[Path | str] = None,
    allow_dry_run_mock: bool = False,
    expected_flownet_sha256: Optional[str] = None,
    expected_raft_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Fail-closed verification of teacher_shards_manifest.json and every shard's SHA-256 & structure."""
    mp = Path(manifest_path)
    if not mp.is_file():
        raise FileNotFoundError(f"Teacher shards manifest tidak ditemukan: {mp}")
    base_dir = Path(shards_root) if shards_root is not None else mp.parent
    with mp.open("r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    if not isinstance(manifest, Mapping):
        raise ValueError("teacher_shards_manifest.json bukan objek JSON valid.")
    if str(manifest.get("schema_version", "")) != TEACHER_CACHE_SCHEMA_VERSION:
        raise ValueError(f"schema_version mismatch: {manifest.get('schema_version')!r}")
    if bool(manifest.get("dry_run_mock", False)) and (not bool(allow_dry_run_mock)):
        raise ValueError(
            "teacher_shards_manifest.json dibuat dengan dry_run_mock=True dan ditolak pada mode nyata (fail-closed)."
        )
    got_fn = str(manifest.get("flownet_sha256", "")).strip()
    got_rf = str(manifest.get("raft_ckpt_sha256", "")).strip()
    if not bool(allow_dry_run_mock):
        if got_fn in ("", "missing", "dry_run_mock"):
            raise ValueError(f"Teacher flownet_sha256 tidak valid pada mode nyata: {got_fn!r}")
        if got_rf in ("", "missing", "dry_run_mock"):
            raise ValueError(f"Teacher raft_ckpt_sha256 tidak valid pada mode nyata: {got_rf!r}")
        eff_fn = expected_flownet_sha256 if expected_flownet_sha256 is not None else PINNED_FLOWNET_SHA256
        eff_rf = expected_raft_sha256 if expected_raft_sha256 is not None else PINNED_RAFT_SHA256
        if got_fn != str(eff_fn):
            raise ValueError(f"Teacher flownet_sha256 mismatch: {got_fn!r} != {eff_fn!r}")
        if got_rf != str(eff_rf):
            raise ValueError(f"Teacher raft_ckpt_sha256 mismatch: {got_rf!r} != {eff_rf!r}")
    else:
        if expected_flownet_sha256 is not None and got_fn != str(expected_flownet_sha256):
            raise ValueError(f"Teacher flownet_sha256 mismatch: {got_fn!r} != {expected_flownet_sha256!r}")
        if expected_raft_sha256 is not None and got_rf != str(expected_raft_sha256):
            raise ValueError(f"Teacher raft_ckpt_sha256 mismatch: {got_rf!r} != {expected_raft_sha256!r}")

    shards = manifest.get("shards")
    if (not isinstance(shards, list)) or (len(shards) == 0):
        raise ValueError("teacher_shards_manifest.json tidak memiliki daftar shards.")

    total_n = 0
    seen_rel: Set[str] = set()
    for s in shards:
        if not isinstance(s, Mapping):
            raise ValueError("Entri shard bukan mapping.")
        rel_p = _validate_relative_posix_path(str(s.get("rel_path", "")), context="verify_teacher_shards")
        if rel_p in seen_rel:
            raise ValueError(f"Duplikat shard rel_path: {rel_p}")
        seen_rel.add(rel_p)
        full_p = (base_dir / rel_p).resolve()
        if not full_p.is_relative_to(base_dir.resolve()):
            raise ValueError(f"Shard path keluar dari shards_root: {rel_p}")
        if not full_p.is_file():
            raise ValueError(f"File shard hilang: {full_p}")
        disk_sha = _sha256_file(full_p)
        if disk_sha != str(s.get("sha256", "")):
            raise ValueError(f"SHA-256 shard '{rel_p}' mismatch ({disk_sha} != {s.get('sha256')!r}).")
        total_n += int(s.get("n_triplets", 0))

    if total_n != int(manifest.get("n_triplets", -1)):
        raise ValueError(f"Total n_triplets shard ({total_n}) != manifest.n_triplets ({manifest.get('n_triplets')}).")
    t_idx = manifest.get("triplet_index")
    if (not isinstance(t_idx, Mapping)) or (len(t_idx) != total_n):
        raise ValueError("triplet_index hilang atau jumlahnya tidak cocok dengan n_triplets.")
    out = dict(manifest)
    out["_manifest_sha256"] = _sha256_file(mp)
    return out


@functools.lru_cache(maxsize=32)
def _load_teacher_shard_npz_cached(full_path_str: str, mtime_ns: int, size_bytes: int) -> Dict[str, np.ndarray]:
    """LRU cache for decoded teacher .npz shards (avoids re-reading all 4 triplets per sample)."""
    del mtime_ns, size_bytes
    with np.load(full_path_str, allow_pickle=False) as z:
        return {k: np.array(z[k], copy=True) for k in z.files}


def clear_teacher_shard_cache() -> None:
    _load_teacher_shard_npz_cached.cache_clear()


def load_teacher_shard_sample(
    manifest: Mapping[str, Any],
    triplet_id: str,
    *,
    shards_root: Path | str,
) -> Dict[str, np.ndarray]:
    """Load one triplet's half-res FP16 teacher supervision tensors from its LRU-cached sequential shard."""
    t_idx = manifest.get("triplet_index", {})
    if triplet_id not in t_idx:
        raise KeyError(f"triplet_id '{triplet_id}' tidak ditemukan di teacher_shards_manifest.")
    meta = t_idx[triplet_id]
    rel_p = _validate_relative_posix_path(str(meta["rel_path"]), context=f"load_teacher:{triplet_id}")
    local_i = int(meta["local_idx"])
    full_p = (Path(shards_root) / rel_p).resolve()
    st_info = full_p.stat()
    z = _load_teacher_shard_npz_cached(str(full_p), int(st_info.st_mtime_ns), int(st_info.st_size))
    stored_tid = str(z["triplet_ids"][local_i])
    if stored_tid != triplet_id:
        raise ValueError(f"Triplet ID mismatch di shard '{rel_p}'[{local_i}]: {stored_tid!r} != {triplet_id!r}")
    out_sample: Dict[str, np.ndarray] = {
        "teacher_flow_t0": np.array(z["teacher_flow_t0"][local_i], copy=True),
        "teacher_flow_t1": np.array(z["teacher_flow_t1"][local_i], copy=True),
        "valid_ba": np.array(z["valid_ba"][local_i], copy=True),
        "valid_bc": np.array(z["valid_bc"][local_i], copy=True),
        "vis_target": np.array(z["vis_target"][local_i], copy=True),
        "vis_valid": np.array(z["vis_valid"][local_i], copy=True),
        "clean_mask": np.array(z["clean_mask"][local_i], copy=True),
    }
    if "base_pred_u8" in z:
        out_sample["base_pred_u8"] = np.array(z["base_pred_u8"][local_i], copy=True)
    return out_sample


# --------------------------------------------------------------------------- CLI


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="WF #30 Package 30B — Sterile Split Audit & Offline Teacher Shards")
    p.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--build-teacher", action="store_true")
    p.add_argument("--check-frame-hashes", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--device", type=str, choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--dry-run-mock", action="store_true")
    p.add_argument("--shard-size", type=int, default=DEFAULT_SHARD_SIZE)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    out_p = Path(args.out_dir)
    res = build_and_audit_wf30_splits(
        data_root=args.data_root,
        enforce_exact_counts=True,
        check_frame_hashes=bool(args.check_frame_hashes),
        out_dir=out_p,
    )
    summary: Dict[str, Any] = {"split_audit": res["audit"]}
    if args.build_teacher:
        eff_dev = "cpu" if args.dry_run_mock else args.device
        t_man = build_teacher_shards(
            res["train_rows"],
            out_p / "teacher_shards",
            data_root=args.data_root,
            shard_size=int(args.shard_size),
            device=eff_dev,
            dry_run_mock=bool(args.dry_run_mock),
        )
        summary["teacher_shards"] = {
            "n_triplets": t_man["n_triplets"],
            "n_shards": t_man["n_shards"],
            "schema_version": t_man["schema_version"],
        }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
