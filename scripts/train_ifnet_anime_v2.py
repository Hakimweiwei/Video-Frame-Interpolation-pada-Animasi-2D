#!/usr/bin/env python3
"""
Trainer & Gerbang Efektivitas IFNet_AnimeV2 (Paket 2C / #302 — Workflow #22).

Menyediakan 4 subperintah terpisah tegas:
  1. `overfit-g1`:
     - Uji cepat kapasitas & isolasi gradien pada 24-32 triplet eksklusif dari 7 seri dev
       (`LOCKED_DEV_SERIES_SET`, 0 holdout), memakai `IFNetAnimeV2` (2A) dan target `L_occ`
       dari `precheck_decision.json` (2B, atau fallback `no_l_occ`), plus cek `gap_closure >= 50%`,
       `delta_lpips_clean <= +0.001`, saturasi mask, dan VRAM/latency p95 1080p.
  2. `train-g2`:
     - Latih Tahap A (backbone beku 100%, opsi `--unfreeze-last-block` untuk Tahap B) eksklusif
       pada 7 seri dev (`3.589` triplet / `1.451` klip), mendukung AMP, EMA, augmentasi balik-waktu
       50% `(A, C) <-> (C, A)` + `t <-> 1-t`, `--resume` atomik, dan maks 1x remediasi multi-`t`
       (`remediation_round in {0, 1}`).
  3. `eval-g2`:
     - Evaluasi gerbang efektivitas mengikat pada seluruh `1.108` triplet / `429` klip unik dari
       3 seri holdout (`GOD_OF_HIGH_SCHOOL`, `FATE_GROUP`, `VIVY`) dengan kunci resolusi
       `source_mode="full1080p"` (dekoder 1A), definisi rusak/bersih identik 1A, bootstrap klaster
       klip CI95, laporan per seri, cek non-regresi `3x/4x` multi-`t`, dan progres JSONL atomik
       ber-fingerprint + `--resume`. Gagal `G2` -> `"STOP_MASK_ONLY_PATH"`.
  4. `train-full`:
     - Fail-closed: hanya jalan jika `--g2-decision` berstatus `pass_g2 == True` dan
       `decision_eligible == True`. Melatih pada 10 seri Train v3, menyimpan checkpoint
       `weights_only=True`, dan mencetak perintah resmi `1C` (`G3`) tanpa pernah mengakses Val v3.

Invarian:
  - `torch_on_import=False` (lazy import `torch`, `lpips`, `DISTS`).
  - `0` statement `assert` produksi (memakai `ValueError`/`RuntimeError` eksplisit).
  - Read-only terhadap seluruh berkas beku, `2A`, `2B`, `Val v3`, dan `Test`.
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
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ----------------------------------------------------------------------------- Konstanta Terkunci

DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_MANIFEST_REL = Path("05_PATCHES_576_V3_CLEAN/train_v3_clean_manifest.csv")
DEFAULT_PRETRAINED_REL = Path("06_CHECKPOINTS/pretrained/flownet.pkl")
DEFAULT_PRECHECK_DECISION_REL = Path("07_EVAL_RESULTS/m2_precheck_mocc_oracle/precheck_decision.json")
DEFAULT_ANATOMY_CSV_REL = Path("07_EVAL_RESULTS/m1_diag_anatomy_80/anatomy_per_sample.csv")

PRECHECK_SCHEMA_VERSION = "mocc_precheck_v1"
PRECHECK_DECISION_BASIS = "dev_only_56_clips"
NO_L_OCC_TARGET = "no_l_occ"
G1_FALLBACK_REF_TARGET = "soft_smooth_5px"
OFFICIAL_DEV_CLIP_COUNT = 56
OFFICIAL_HOLDOUT_TRIPLETS = 1108
OFFICIAL_HOLDOUT_CLIPS = 429
REV2_TRAINABLE_TARGETS = frozenset(
    {
        "hard_double_gated_1px",
        "soft_double_gated_1px",
        "soft_smooth_5px",
        "soft_binary_smooth_5px",
    }
)
MULTI_T_BUCKETS: Tuple[str, ...] = ("3x", "4x_midpoint", "4x_non_midpoint")

G2_SCHEMA_VERSION = "ifnet_anime_v2_g2_decision_v1"
G1_SCHEMA_VERSION = "ifnet_anime_v2_g1_report_v1"
LOSS_FORMULATION_VERSION = "mocc_loss_v2_l2_clean_logit"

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

# Ambang gerbang terkunci (Plan Rev 2 `14b99053...`)
DAMAGED_LPIPS_THRESH = 0.35
RECOVERED_REL_DROP = 0.20
G1_MIN_TRIPLETS = 24
G1_MAX_TRIPLETS = 32
G1_MIN_CONTROL_TRIPLETS = 1
G1_MIN_GAP_CLOSURE_PCT = 50.0
G1_MAX_CLEAN_LPIPS_DEGRADE = 0.001
G1_MAX_SATURATION_FRAC = 0.90
G1_MAX_BIAS_AC = 0.35
G1_MAX_CTRL_SAT_INCREASE = 1e-6
G1_MAX_CTRL_FLICKER_INCREASE = 1e-4

G2_MIN_RECOVERY_PCT = 10.0
G2_MIN_CI95_LO_PCT = 5.0
G2_MAX_CLEAN_LPIPS_DEGRADE = 0.001
G2_MAX_MULTI_T_LPIPS_DEGRADE = 0.001
G2_MIN_REQUIRED_SEEDS = 2
G2_MIN_VALID_BOOTSTRAP_REPLICATES = 1000
MAX_REMEDIATION_ROUNDS = 1

DEFAULT_BOOTSTRAP_B = 2000
DEFAULT_BOOTSTRAP_SEED = 42
DEFAULT_MULTI_T_CLIPS_PER_SERIES = 6
DEFAULT_MULTI_T_MAX_FRAMES = 90

FROZEN_OUTPUT_SUBDIRS: Tuple[str, ...] = (
    "model",
    "scripts",
    "tests",
    "00_SOURCE_VIDEO",
    "01_CLIPS_CANDIDATE",
    "02_CLIPS_APPROVED",
    "03_FRAMES",
    "04_TRIPLETS",
    "05_PATCHES_384",
    "05_PATCHES_576_V2",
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


# ----------------------------------------------------------------------------- Utilitas I/O Atomik & Guard


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_strict_true(val: Any) -> bool:
    """Cek boolean ketat `val is True` (menolak string `'false'`/`'true'` atau integer `1`)."""
    return isinstance(val, bool) and val is True


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def build_recipe_fingerprint(
    *,
    base_ckpt_sha256: str,
    precheck_sha256: str,
    selected_target: str,
    l_occ_enabled: bool,
    arch_config: Mapping[str, Any],
    lambda_occ: float,
    lambda_clean_anchor: float,
    lambda_dists: float,
    unfreeze_last_block: bool,
    loss_formulation: str = LOSS_FORMULATION_VERSION,
) -> str:
    """Sidik jari resep deterministik untuk mengikat G1 -> train-g2 -> eval-g2 -> train-full."""
    payload = {
        "base_ckpt_sha256": str(base_ckpt_sha256),
        "precheck_sha256": str(precheck_sha256),
        "selected_target": str(selected_target),
        "l_occ_enabled": bool(l_occ_enabled),
        "arch_config": dict(arch_config),
        "lambda_occ": round(float(lambda_occ), 8),
        "lambda_clean_anchor": round(float(lambda_clean_anchor), 8),
        "lambda_dists": round(float(lambda_dists), 8),
        "unfreeze_last_block": bool(unfreeze_last_block),
        "loss_formulation": str(loss_formulation),
    }
    return sha256_bytes(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_text_atomic(path: Path, content: str) -> Path:
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(f".{out_p.name}.{os.getpid()}.tmp")
    try:
        tmp_p.write_text(content, encoding="utf-8")
        tmp_p.replace(out_p)
    except Exception:
        if tmp_p.exists():
            tmp_p.unlink()
        raise
    return out_p


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> Path:
    return _write_text_atomic(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def _append_jsonl_line(path: Path, record: Mapping[str, Any]) -> None:
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with out_p.open("a", encoding="utf-8") as f:
        f.write(line)
        f.flush()


def validate_output_dir(out_dir: Path, data_root: Optional[Path] = None) -> Path:
    """Tolak keras penulisan ke path/folder beku (`pretrained/`, `m1_diag_anatomy_80/`, `Val`, `Test`, dll.)."""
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
            raise ValueError(f"Output dir ter-resolve {resolved} mengandung token beku/terlarang {tok!r}.")
    for seg in (p.lower() for p in resolved.parts if p):
        if seg in FORBIDDEN_OUTPUT_SEGMENTS:
            raise ValueError(f"Output dir ter-resolve {resolved} mengandung segmen beku/terlarang {seg!r}.")

    if data_root is not None:
        root = Path(data_root).resolve()
        for rel in FROZEN_OUTPUT_SUBDIRS:
            frozen = (root / rel).resolve()
            if resolved == frozen or frozen in resolved.parents:
                raise ValueError(
                    f"Output dir {resolved} berada di dalam folder beku {frozen}; gunakan folder terpisah."
                )
    return resolved


def resolve_safe_relpath(base_dir: Path, rel_path: str) -> Path:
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


def load_rgb_f01(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return np.ascontiguousarray(arr)


def load_manifest_csv(path: Path) -> List[Dict[str, str]]:
    mp = Path(path)
    if not mp.is_file():
        raise FileNotFoundError(f"Manifest CSV tidak ditemukan: {mp}")
    with mp.open("r", encoding="utf-8-sig", newline="") as f:
        rows = [dict(r) for r in csv.DictReader(f)]
    if not rows:
        raise ValueError(f"Manifest CSV kosong: {mp}")
    return rows


# ----------------------------------------------------------------------------- Split Terkunci 7 vs 3 Seri Train


def validate_train_series_name(series_raw: Any) -> str:
    sg = str(series_raw or "").strip().upper()
    if not sg:
        raise ValueError("Series_Group_ID kosong pada baris manifest Train.")
    if sg not in ALL_LOCKED_SERIES_SET:
        raise ValueError(
            f"Kebocoran seri non-Train terdeteksi: {sg!r}. "
            f"Hanya 10 seri Train v3 terkunci yang diizinkan."
        )
    return sg


def split_train_manifest_rows(
    rows: Sequence[Mapping[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Validasi 100% Train-only & pisahkan menjadi `(all_rows, dev_rows, holdout_rows)`
    sesuai split terkunci `7 vs 3` seri (`GOD_OF_HIGH_SCHOOL`, `FATE_GROUP`, `VIVY`).
    Memverifikasi keras `dev ∩ holdout == ∅` pada `triplet_id`, `clip_id`, dan seri.
    """
    if not rows:
        raise ValueError("Daftar baris manifest Train kosong.")
    dev_rows: List[Dict[str, Any]] = []
    holdout_rows: List[Dict[str, Any]] = []
    seen_tids: set[str] = set()
    dev_clips: set[str] = set()
    holdout_clips: set[str] = set()

    for idx, row in enumerate(rows):
        split_val = str(row.get("split", "")).strip().lower()
        if split_val in {"val", "validation", "test"}:
            raise ValueError(f"Kebocoran split non-Train pada baris #{idx}: split={split_val!r}")
        for col in ("rel_A", "rel_B", "rel_C", "video_path"):
            v_low = str(row.get(col, "")).replace("\\", "/").lower()
            if any(tok in v_low for tok in ("val_1080p", "test_1080p", "val_v3", "test_v3")):
                raise ValueError(f"Kebocoran path Val/Test pada baris #{idx} kolom {col}: {row.get(col)!r}")

        sg = validate_train_series_name(row.get("Series_Group_ID"))
        tid = str(row.get("triplet_id", "")).strip()
        cid = str(row.get("clip_id", "")).strip()
        if not tid:
            raise ValueError(f"Baris #{idx} tidak memiliki triplet_id.")
        if not cid:
            raise ValueError(f"Baris #{idx} ({tid}) tidak memiliki clip_id.")
        if tid in seen_tids:
            raise ValueError(f"Duplikat triplet_id terdeteksi: {tid!r}")
        seen_tids.add(tid)

        item = dict(row)
        item["Series_Group_ID"] = sg
        item["triplet_id"] = tid
        item["clip_id"] = cid
        if sg in LOCKED_DEV_SERIES_SET:
            item["g2_split"] = "dev"
            dev_clips.add(cid)
            dev_rows.append(item)
        else:
            item["g2_split"] = "holdout"
            holdout_clips.add(cid)
            holdout_rows.append(item)

    overlap_clips = dev_clips & holdout_clips
    if overlap_clips:
        raise ValueError(f"Kebocoran clip_id antara dev dan holdout: {sorted(overlap_clips)[:5]}")
    all_rows = list(dev_rows) + list(holdout_rows)
    return all_rows, dev_rows, holdout_rows


def load_and_split_train_manifest(
    manifest_csv: Path,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    raw_rows = load_manifest_csv(manifest_csv)
    return split_train_manifest_rows(raw_rows)


def resolve_row_timestep(row: Mapping[str, Any]) -> float:
    t_raw = row.get("t_pts")
    if t_raw is not None and str(t_raw).strip() != "":
        t_val = float(t_raw)
        if math.isfinite(t_val) and 0.0 < t_val < 1.0:
            return t_val
    if all(k in row and str(row[k]).strip() != "" for k in ("idx_A", "idx_B", "idx_C")):
        ia, ib, ic = int(row["idx_A"]), int(row["idx_B"]), int(row["idx_C"])
        if 0 <= ia < ib < ic:
            return float((ib - ia) / float(ic - ia))
    return 0.5


# ----------------------------------------------------------------------------- Pembaca Keputusan Pre-check (2B)


def load_precheck_decision(
    decision_json: Path,
    *,
    target_mode_override: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Muat dan validasi `precheck_decision.json` keluaran Paket 2B Rev 2 secara ketat:
      - `schema_version == "mocc_precheck_v1"`
      - `precheck_official is True` (strict bool, menolak `"true"` / `False` / parsial)
      - `decision_basis == "dev_only_56_clips"`
      - `selection_clip_count == 56` & `set(selection_series) == LOCKED_DEV_SERIES_SET`
      - Saat `l_occ_enabled is False`: wajib `selected_target == "no_l_occ"` dan
        `g1_reference_target == "soft_smooth_5px"`.
    """
    p = Path(decision_json)
    if not p.is_file():
        raise FileNotFoundError(f"Berkas precheck_decision.json tidak ditemukan: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError(f"Format precheck_decision.json tidak valid: {p}")
    if data.get("schema_version") != PRECHECK_SCHEMA_VERSION:
        raise ValueError(
            f"schema_version precheck tidak cocok: expected={PRECHECK_SCHEMA_VERSION!r}, "
            f"got={data.get('schema_version')!r}"
        )
    if not _is_strict_true(data.get("precheck_official")):
        raise ValueError(
            f"precheck_decision.json bukan keputusan resmi (precheck_official={data.get('precheck_official')!r}); "
            "jalankan 2B penuh pada 56 klip dev + 24 klip holdout terkunci."
        )
    if data.get("decision_basis") != PRECHECK_DECISION_BASIS:
        raise ValueError(
            f"decision_basis precheck wajib {PRECHECK_DECISION_BASIS!r} (anti-kebocoran holdout), "
            f"got={data.get('decision_basis')!r}"
        )

    sel_count = data.get("selection_clip_count")
    if not _is_strict_int(sel_count) or sel_count != OFFICIAL_DEV_CLIP_COUNT:
        raise ValueError(
            f"selection_clip_count precheck wajib {OFFICIAL_DEV_CLIP_COUNT}, diterima: {sel_count!r}"
        )
    sel_series_raw = data.get("selection_series")
    if not isinstance(sel_series_raw, Sequence) or isinstance(sel_series_raw, (str, bytes)):
        raise ValueError(f"selection_series precheck tidak valid: {sel_series_raw!r}")
    sel_series_set = {str(s).strip().upper() for s in sel_series_raw}
    if sel_series_set != LOCKED_DEV_SERIES_SET:
        raise ValueError(
            f"selection_series precheck tidak cocok dengan 7 seri dev terkunci: got={sorted(sel_series_set)}"
        )

    selected_target = str(data.get("selected_target") or "").strip()
    raw_enabled = data.get("l_occ_enabled")
    if not isinstance(raw_enabled, bool):
        raise ValueError(f"l_occ_enabled pada precheck_decision.json wajib boolean ketat, diterima: {raw_enabled!r}")
    l_occ_enabled = raw_enabled

    if not selected_target:
        raise ValueError("selected_target kosong pada precheck_decision.json")
    if selected_target == NO_L_OCC_TARGET and l_occ_enabled:
        raise ValueError("Inkonsistensi precheck_decision.json: selected_target='no_l_occ' tetapi l_occ_enabled=True")
    if selected_target != NO_L_OCC_TARGET and not l_occ_enabled:
        raise ValueError(
            f"Inkonsistensi precheck_decision.json: selected_target={selected_target!r} tetapi l_occ_enabled=False"
        )
    if l_occ_enabled and selected_target not in REV2_TRAINABLE_TARGETS:
        raise ValueError(
            f"selected_target precheck {selected_target!r} bukan bagian dari 4 kandidat trainable Rev 2: "
            f"{sorted(REV2_TRAINABLE_TARGETS)}"
        )

    raw_g1_ref = str(data.get("g1_reference_target") or "").strip()
    if not l_occ_enabled:
        if raw_g1_ref and raw_g1_ref != G1_FALLBACK_REF_TARGET:
            raise ValueError(
                f"Saat no_l_occ, g1_reference_target wajib {G1_FALLBACK_REF_TARGET!r} (Rev 2 §4), "
                f"diterima: {raw_g1_ref!r}"
            )
        g1_ref_target = G1_FALLBACK_REF_TARGET
    else:
        g1_ref_target = raw_g1_ref or selected_target

    selected_params = dict(data.get("selected_target_params") or {})
    effective_target_mode = "auto"
    if target_mode_override is not None and str(target_mode_override).strip() not in ("", "auto"):
        ov = str(target_mode_override).strip()
        effective_target_mode = ov
        if ov == NO_L_OCC_TARGET:
            selected_target = NO_L_OCC_TARGET
            l_occ_enabled = False
            selected_params = {}
            g1_ref_target = G1_FALLBACK_REF_TARGET
        elif ov in REV2_TRAINABLE_TARGETS:
            # #560: tolak override bila kandidat tidak terverifikasi lulus ambang bersih di precheck_decision.json
            cand_dev = data.get("candidates_dev")
            if not isinstance(cand_dev, Mapping) or not isinstance(cand_dev.get(ov), Mapping):
                raise ValueError(
                    f"--target-mode {ov!r} ditolak (#560): data candidates_dev[{ov!r}] tidak ditemukan di precheck_decision.json."
                )
            c_info = cand_dev[ov]
            c_clean_ok = _is_strict_true(c_info.get("dev_clean_gate_pass"))
            c_delta_raw = c_info.get("dev_delta_lpips_clean")
            c_delta = float(c_delta_raw) if isinstance(c_delta_raw, (int, float)) and not isinstance(c_delta_raw, bool) else float("nan")
            if not (c_clean_ok and math.isfinite(c_delta) and c_delta <= G1_MAX_CLEAN_LPIPS_DEGRADE):
                raise ValueError(
                    f"--target-mode {ov!r} ditolak (#560/#582): gagal ambang bersih pada precheck "
                    f"(dev_clean_gate_pass={c_info.get('dev_clean_gate_pass')!r}, dev_delta_lpips_clean={c_delta_raw!r})."
                )
            selected_target = ov
            l_occ_enabled = True
            selected_params = dict(c_info.get("params") or {})
            g1_ref_target = ov
        else:
            raise ValueError(
                f"target_mode_override tidak dikenal: {ov!r}; pilihan: 'auto', 'no_l_occ', {sorted(REV2_TRAINABLE_TARGETS)}"
            )

    g1_ref_rec = data.get("g1_reference_recovery_pct")
    if effective_target_mode != "auto":
        # #596: perbarui g1_reference_recovery_pct mengikuti g1_ref_target hasil override bila tersedia di candidates_dev
        cand_dev_map = data.get("candidates_dev")
        if isinstance(cand_dev_map, Mapping) and isinstance(cand_dev_map.get(g1_ref_target), Mapping):
            ref_rec_raw = cand_dev_map[g1_ref_target].get("dev_recovery_pct")
            if isinstance(ref_rec_raw, (int, float)) and not isinstance(ref_rec_raw, bool) and math.isfinite(float(ref_rec_raw)):
                g1_ref_rec = float(ref_rec_raw)
    return {
        "schema_version": PRECHECK_SCHEMA_VERSION,
        "precheck_official": True,
        "decision_basis": PRECHECK_DECISION_BASIS,
        "selection_series": sorted(sel_series_set),
        "selection_clip_count": OFFICIAL_DEV_CLIP_COUNT,
        "selected_target": selected_target,
        "target_mode": effective_target_mode,
        "l_occ_enabled": l_occ_enabled,
        "selected_target_params": selected_params,
        "g1_reference_target": g1_ref_target,
        "g1_reference_recovery_pct": float(g1_ref_rec) if g1_ref_rec is not None else None,
        "precheck_sha256": sha256_file(p),
        "source_path": str(p.resolve()),
    }


# ----------------------------------------------------------------------------- Seleksi Deterministik Dev-Only untuk G1


def _load_one_sided_scores_from_anatomy_csv(anatomy_csv: Optional[Path]) -> Dict[str, float]:
    """Baca skor `d0__one_sided_valid_source` per `clip_id`/`triplet_id` dari CSV 1A (read-only)."""
    if anatomy_csv is None:
        return {}
    p = Path(anatomy_csv)
    if not p.is_file():
        return {}
    scores: Dict[str, float] = {}
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            val_raw = r.get("d0__one_sided_valid_source")
            if val_raw is None or str(val_raw).strip() == "":
                continue
            try:
                val = float(val_raw)
            except ValueError:
                continue
            cid = str(r.get("clip_id") or "").strip()
            tid = str(r.get("triplet_id") or "").strip()
            if cid:
                scores[cid] = max(scores.get(cid, 0.0), val)
            if tid:
                scores[tid] = max(scores.get(tid, 0.0), val)
    return scores


def select_g1_dev_triplets(
    dev_rows: Sequence[Mapping[str, Any]],
    *,
    count: int = 24,
    control_count: int = 8,
    seed: int = 42,
    anatomy_csv: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Pilih deterministik `count` triplet latih G1 dan `control_count` triplet kontrol
    dari klip berbeda — 100% eksklusif dari `LOCKED_DEV_SERIES_SET` (`0` holdout).
    Bila `anatomy_csv` (hasil 1A) tersedia, prioritaskan klip dev yang kaya `one_sided_valid_source`.
    """
    if count < 2:
        raise ValueError(f"count G1 minimal 2, diterima: {count}")
    for r in dev_rows:
        sg = validate_train_series_name(r.get("Series_Group_ID"))
        if sg not in LOCKED_DEV_SERIES_SET:
            raise ValueError(f"Kebocoran holdout pada seleksi G1: {sg!r}")

    one_sided_scores = _load_one_sided_scores_from_anatomy_csv(anatomy_csv)

    by_ser: Dict[str, List[Dict[str, Any]]] = {}
    for r in dev_rows:
        sg = str(r["Series_Group_ID"]).strip().upper()
        by_ser.setdefault(sg, []).append(dict(r))

    for sg in by_ser:
        by_ser[sg].sort(
            key=lambda x: (
                -max(
                    one_sided_scores.get(str(x.get("triplet_id", "")), 0.0),
                    one_sided_scores.get(str(x.get("clip_id", "")), 0.0),
                ),
                sha256_bytes(f"{seed}|g1_dev|{x['triplet_id']}".encode("utf-8")),
            )
        )

    series_keys = sorted(by_ser.keys())
    train_picked: List[Dict[str, Any]] = []
    used_clips: set[str] = set()
    used_tids: set[str] = set()

    # Round-robin per seri, prioritaskan clip_id unik
    progressed = True
    while len(train_picked) < int(count) and progressed:
        progressed = False
        for sg in series_keys:
            if len(train_picked) >= int(count):
                break
            chosen_idx = None
            for i, item in enumerate(by_ser[sg]):
                if item["triplet_id"] in used_tids:
                    continue
                if item["clip_id"] not in used_clips:
                    chosen_idx = i
                    break
            if chosen_idx is None:
                for i, item in enumerate(by_ser[sg]):
                    if item["triplet_id"] not in used_tids:
                        chosen_idx = i
                        break
            if chosen_idx is not None:
                it = by_ser[sg].pop(chosen_idx)
                train_picked.append(it)
                used_clips.add(it["clip_id"])
                used_tids.add(it["triplet_id"])
                progressed = True

    if len(train_picked) < int(count):
        raise ValueError(f"Triplet dev tidak cukup untuk G1: diminta {count}, tersedia {len(train_picked)}")

    # Kontrol G1 WAJIB dari clip_id berbeda dengan train_picked (jika tersedia)
    ctrl_picked: List[Dict[str, Any]] = []
    progressed = True
    while len(ctrl_picked) < int(control_count) and progressed:
        progressed = False
        for sg in series_keys:
            if len(ctrl_picked) >= int(control_count):
                break
            chosen_idx = None
            for i, item in enumerate(by_ser[sg]):
                if item["triplet_id"] not in used_tids and item["clip_id"] not in used_clips:
                    chosen_idx = i
                    break
            if chosen_idx is not None:
                it = by_ser[sg].pop(chosen_idx)
                ctrl_picked.append(it)
                used_clips.add(it["clip_id"])
                used_tids.add(it["triplet_id"])
                progressed = True

    return train_picked, ctrl_picked


# ----------------------------------------------------------------------------- Loss M_occ, Temporal Flip, EMA & Helpers CUDA


def _build_lazy_dists_fn(device: str) -> Callable[[Any, Any], Any]:
    """Bangun loss DISTS secara lazy; fail-closed jika paket `DISTS_pytorch` tidak tersedia."""
    import torch

    try:
        from DISTS_pytorch import DISTS  # type: ignore[import-not-found]
    except Exception as exc:
        raise RuntimeError(
            "lambda_dists > 0 tetapi DISTS_pytorch tidak dapat diimpor (fail-closed, bukan silent no-op)."
        ) from exc

    dev = torch.device(device)
    model = DISTS().to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    def _fn(pred_t: Any, gt_t: Any) -> Any:
        return model(pred_t.clamp(0.0, 1.0), gt_t.clamp(0.0, 1.0), require_grad=True, batch_average=True)

    return _fn


def compute_mocc_training_loss(
    aux: Mapping[str, Any],
    gt_t: Any,
    *,
    l_occ_enabled: bool,
    target_name: str,
    target_params: Optional[Mapping[str, Any]] = None,
    lambda_occ: float = 0.5,
    lambda_clean_anchor: float = 0.25,
    lambda_dists: float = 0.0,
    dists_fn: Optional[Callable[[Any, Any], Any]] = None,
    pred_base_override: Optional[Any] = None,
) -> Tuple[Any, Dict[str, float]]:
    """
    Hitung loss training `IFNetAnimeV2`:
      - `L_photo`: Charbonnier pada `merged` vs `gt`.
      - `L_occ`: aktif HANYA jika `l_occ_enabled=True` dan `target_name != 'no_l_occ'`,
        menggunakan `compute_l_occ_target_tensor(...)` dari Paket 2B agar 100% konsisten.
      - `L_clean_anchor`: distilasi output L1 + penalti L2 kuadrat `0.10 * delta_logit^2`
        (reduksi penuh dalam FP32 agar bebas dead-zone di 0 serta aman dari underflow/overflow
        FP16) pada area `W0 ≈ W1` terhadap baseline beku (`pred_base_override` pada Tahap B,
        atau `aux['merged_base']` pada Tahap A).
      - `L_dists`: fail-closed bila `lambda_dists > 0` namun `dists_fn is None`.
    """
    import torch

    pred = aux["merged"]
    pred_base = pred_base_override.detach() if pred_base_override is not None else aux["merged_base"].detach()
    w0 = aux["W0"].detach()
    w1 = aux["W1"].detach()
    mask = aux["mask"]
    m0_logit = aux["mask_logit_base"].detach()
    delta_logit = aux["delta_logit"]

    l_photo = torch.sqrt((pred - gt_t) ** 2 + 1e-6).mean()

    diff01 = (w0 - w1).abs().mean(dim=1, keepdim=True)
    w_dis = (diff01 / 0.15).clamp(0.0, 1.0)
    w_clean = 1.0 - w_dis

    if bool(l_occ_enabled) and str(target_name) != NO_L_OCC_TARGET and float(lambda_occ) > 0.0:
        from scripts.precheck_mocc_oracle import compute_l_occ_target_tensor

        m_target = compute_l_occ_target_tensor(
            w0,
            w1,
            gt_t.detach(),
            m0_logit,
            str(target_name),
            params=target_params,
        ).detach()
        l_occ = (w_dis * (mask - m_target).abs()).sum() / (w_dis.sum() + 1e-6)
    else:
        l_occ = torch.zeros((), device=pred.device, dtype=pred.dtype)

    # WF#23: reduksi penuh FP32 dengan penalti logit kuadrat (bebas dead-zone L1 di 0 & aman dari underflow/overflow FP16)
    w_clean_f = w_clean.float()
    clean_out_diff = (pred.float() - pred_base.float()).abs().mean(dim=1, keepdim=True)
    l_clean_anchor = (w_clean_f * (clean_out_diff + 0.10 * delta_logit.float().square())).sum() / (
        w_clean_f.sum() + 1e-6
    )

    if float(lambda_dists) > 0.0:
        if dists_fn is None:
            raise ValueError(
                "lambda_dists > 0 tetapi dists_fn tidak tersedia (fail-closed; tidak boleh silent no-op)."
            )
        l_dists = dists_fn(pred, gt_t)
    else:
        l_dists = torch.zeros((), device=pred.device, dtype=pred.dtype)

    total = (
        l_photo
        + float(lambda_occ) * l_occ
        + float(lambda_clean_anchor) * l_clean_anchor
        + float(lambda_dists) * l_dists
    )

    with torch.no_grad():
        non_diff = diff01 <= 0.05
        sat_mask = (mask < 0.02) | (mask > 0.98)
        if int(non_diff.sum().item()) > 0:
            sat_frac = float((sat_mask & non_diff).float().sum().item() / float(non_diff.sum().item()))
        else:
            sat_frac = 0.0
        mean_mask_val = float(mask.detach().mean().item())
        stats = {
            "loss_total": float(total.detach().item()),
            "loss_photo": float(l_photo.detach().item()),
            "loss_occ": float(l_occ.detach().item()),
            "loss_clean_anchor": float(l_clean_anchor.detach().item()),
            "loss_dists": float(l_dists.detach().item()),
            "saturation_frac": sat_frac,
            "mean_mask": mean_mask_val,
            "bias_ac": abs(mean_mask_val - 0.5),
            "mean_abs_delta_logit": float(delta_logit.detach().abs().mean().item()),
        }
    return total, stats


def apply_temporal_flip_batch(
    ta: Any,
    tc: Any,
    tt: Any,
    rng: np.random.Generator,
    prob: float = 0.5,
) -> Tuple[Any, Any, Any, int]:
    """Augmentasi balik-waktu 50%: tukar `(A, C) <-> (C, A)` dan `t <-> 1 - t` per sampel."""
    import torch

    b = int(ta.shape[0])
    flips = rng.random(b) < float(prob)
    n_flipped = int(np.sum(flips))
    if n_flipped == 0:
        return ta, tc, tt, 0
    mask = torch.as_tensor(flips, device=ta.device, dtype=torch.bool).view(b, 1, 1, 1)
    ta_new = torch.where(mask, tc, ta)
    tc_new = torch.where(mask, ta, tc)
    tt_mask = torch.as_tensor(flips, device=tt.device, dtype=torch.bool)
    tt_new = torch.where(tt_mask, 1.0 - tt, tt)
    return ta_new, tc_new, tt_new, n_flipped


class TrainableEMA:
    """EMA ringan khusus parameter yang dilatih (`requires_grad=True`)."""

    def __init__(self, model: Any, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.shadow: Dict[str, Any] = {
            k: v.detach().clone()
            for k, v in model.named_parameters()
            if v.requires_grad
        }

    def update(self, model: Any) -> None:
        import torch

        with torch.no_grad():
            for k, v in model.named_parameters():
                if k in self.shadow:
                    self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)

    def copy_to(self, model: Any) -> None:
        import torch

        with torch.no_grad():
            for k, v in model.named_parameters():
                if k in self.shadow:
                    v.copy_(self.shadow[k].to(device=v.device, dtype=v.dtype))

    def build_full_ema_state_dict(self, model: Any) -> Dict[str, Any]:
        """Bangun state_dict model penuh dengan bobot EMA untuk disimpan via `2A` `ema_state_dict`."""
        full_sd: Dict[str, Any] = {}
        for k, v in model.state_dict().items():
            if k in self.shadow:
                full_sd[k] = self.shadow[k].detach().cpu().clone()
            else:
                full_sd[k] = v.detach().cpu().clone()
        return full_sd


def _proxy_spatial_lpips_np(pred_f01: np.ndarray, gt_f01: np.ndarray) -> np.ndarray:
    """Proxy peta error spasial ringan (khusus uji CPU offline bila lpips_spatial_fn tidak diberikan)."""
    diff = np.mean(np.abs(np.asarray(pred_f01, dtype=np.float32) - np.asarray(gt_f01, dtype=np.float32)), axis=-1)
    return np.clip(diff * 2.5, 0.0, 1.5).astype(np.float32)


def _build_default_lpips_spatial_fn(device: str) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    import torch
    from scripts.diag_rife_anime_anatomy import _default_lpips_spatial_fn

    fn, _models = _default_lpips_spatial_fn(torch.device(device))
    return fn


def _measure_1080p_vram_and_latency(
    model: Any,
    device: str,
    *,
    warmup: int = 1,
    iters: int = 3,
    probe_hw: Tuple[int, int] = (1080, 1920),
) -> Dict[str, Optional[float]]:
    """
    Ukur peak VRAM & latency p95 pada `1080p` batch 1 secara jujur:
      - Di CUDA: `peak_vram_mib` dari `torch.cuda.max_memory_allocated() / 1024**2`.
      - Di CPU: `peak_vram_mib = None` (tidak pernah 0.0 palsu), dan bila `probe_hw` besar
        lewati agar uji CPU tetap ringan (atau ukur pada `probe_hw` yang diminta).
    """
    import torch

    dev = torch.device(device)
    is_cuda = dev.type == "cuda" and torch.cuda.is_available()
    h, w = int(probe_hw[0]), int(probe_hw[1])
    if not is_cuda and (h * w) > (256 * 256):
        return {
            "probe_hw": [h, w],
            "peak_vram_mib": None,
            "p95_latency_ms": None,
            "device": str(dev),
        }

    model.eval()
    x = torch.zeros((1, 6, h, w), dtype=torch.float32, device=dev)
    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)

    latencies: List[float] = []
    with torch.inference_mode():
        for _ in range(max(0, int(warmup))):
            _ = model(x, timestep=0.5, orig_hw=(h, w))
        if is_cuda:
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)
        for _ in range(max(1, int(iters))):
            t0 = time.perf_counter()
            _ = model(x, timestep=0.5, orig_hw=(h, w))
            if is_cuda:
                torch.cuda.synchronize(dev)
            latencies.append((time.perf_counter() - t0) * 1000.0)

    peak_vram = (
        float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0)
        if is_cuda
        else None
    )
    return {
        "probe_hw": [h, w],
        "peak_vram_mib": peak_vram,
        "p95_latency_ms": float(np.quantile(latencies, 0.95)) if latencies else None,
        "device": str(dev),
    }


def _evaluate_pair_metrics_1a(
    pred_base_np: np.ndarray,
    pred_cand_np: np.ndarray,
    gt_np: np.ndarray,
    lpips_spatial_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    *,
    damaged_lpips_thresh: float = DAMAGED_LPIPS_THRESH,
    recovered_rel_drop: float = RECOVERED_REL_DROP,
) -> Dict[str, Any]:
    """Hitung statistik area rusak, pulih, dan delta LPIPS area bersih identik 1A."""
    base_map = np.asarray(lpips_spatial_fn(pred_base_np, gt_np), dtype=np.float32)
    cand_map = np.asarray(lpips_spatial_fn(pred_cand_np, gt_np), dtype=np.float32)
    damaged = base_map > float(damaged_lpips_thresh)
    clean = ~damaged
    n_damaged = int(damaged.sum())
    n_clean = int(clean.sum())
    recovered = damaged & (cand_map <= (1.0 - float(recovered_rel_drop)) * base_map)
    n_recovered = int(recovered.sum())

    base_clean_sum = float(base_map[clean].sum()) if n_clean > 0 else 0.0
    cand_clean_sum = float(cand_map[clean].sum()) if n_clean > 0 else 0.0
    delta_clean = (cand_clean_sum - base_clean_sum) / max(n_clean, 1) if n_clean > 0 else 0.0
    rec_pct = (100.0 * n_recovered / n_damaged) if n_damaged > 0 else 0.0
    return {
        "n_damaged": n_damaged,
        "n_recovered": n_recovered,
        "n_clean": n_clean,
        "recovery_pct": rec_pct,
        "base_clean_lpips_sum": base_clean_sum,
        "cand_clean_lpips_sum": cand_clean_sum,
        "delta_lpips_clean": delta_clean,
        "base_lpips_mean": float(base_map.mean()),
        "cand_lpips_mean": float(cand_map.mean()),
    }


def _build_ifnet_anime_v2_model(
    *,
    init_ckpt: Optional[Path] = None,
    arch_config: Optional[Mapping[str, Any]] = None,
    freeze_backbone: bool = True,
    unfreeze_last_block: bool = False,
    device: str = "cpu",
    allow_uninitialized_backbone_for_test: bool = False,
) -> Tuple[Any, str]:
    import torch
    from model.IFNet_AnimeV2 import IFNetAnimeV2, load_backbone_weights_strict

    if init_ckpt is None and not allow_uninitialized_backbone_for_test:
        raise ValueError(
            "init_ckpt wajib diberikan (default CLI: 06_CHECKPOINTS/pretrained/flownet.pkl) "
            "agar backbone IFNet tidak diinisialisasi acak (base_ckpt_sha256 tidak boleh kosong)."
        )

    model = IFNetAnimeV2(
        arch_config=arch_config,
        freeze_backbone=freeze_backbone,
        unfreeze_last_block=unfreeze_last_block,
    )
    base_sha = ""
    if init_ckpt is not None:
        ckpt_p = Path(init_ckpt)
        if not ckpt_p.is_file():
            raise FileNotFoundError(f"Checkpoint init_ckpt tidak ditemukan: {ckpt_p}")
        load_backbone_weights_strict(model.backbone, ckpt_p)
        base_sha = sha256_file(ckpt_p)
        if not base_sha:
            raise ValueError(f"base_ckpt_sha256 kosong untuk {ckpt_p}")
    model = model.to(torch.device(device))
    return model, base_sha


def _build_frozen_baseline_model(
    baseline_ckpt: Path,
    *,
    arch_config: Optional[Mapping[str, Any]] = None,
    device: str = "cpu",
) -> Tuple[Any, str]:
    """Muat model baseline beku terpisah (`bypass_head=True`) untuk Tahap B & eval-g2."""
    import torch
    from model.IFNet_AnimeV2 import IFNetAnimeV2, load_backbone_weights_strict

    ckpt_p = Path(baseline_ckpt)
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"Checkpoint baseline_ckpt tidak ditemukan: {ckpt_p}")
    model = IFNetAnimeV2(
        arch_config=arch_config,
        freeze_backbone=True,
        unfreeze_last_block=False,
        bypass_head=True,
    )
    load_backbone_weights_strict(model.backbone, ckpt_p)
    model = model.to(torch.device(device)).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, sha256_file(ckpt_p)


def _verify_gradient_isolation(model: Any, *, expect_backbone_frozen: bool = True) -> bool:
    """Verifikasi ketat: backbone tanpa gradien (bila beku) dan `refiner` punya gradien > 0 & finite."""
    import torch

    if expect_backbone_frozen:
        for name, param in model.named_parameters():
            if name.startswith("backbone."):
                if param.requires_grad or param.grad is not None:
                    return False

    total_ref_grad = 0.0
    found_ref_param = False
    for name, param in model.named_parameters():
        if name.startswith("refiner.") and param.requires_grad:
            found_ref_param = True
            if param.grad is None:
                continue
            if not bool(torch.isfinite(param.grad).all().item()):
                return False
            total_ref_grad += float(param.grad.detach().abs().sum().item())
    return bool(found_ref_param and total_ref_grad > 0.0 and math.isfinite(total_ref_grad))


# ----------------------------------------------------------------------------- Subcommand 1: `overfit-g1`


def run_overfit_g1(
    *,
    train_manifest_csv: Path,
    patch_root: Path,
    precheck_decision_json: Path,
    out_dir: Path,
    data_root: Path = DEFAULT_DATA_ROOT,
    init_ckpt: Optional[Path] = None,
    arch_config: Optional[Mapping[str, Any]] = None,
    target_mode_override: Optional[str] = None,
    anatomy_csv: Optional[Path] = None,
    count: int = 24,
    control_count: int = 8,
    steps: int = 80,
    batch_size: int = 2,
    lr: float = 1e-3,
    lambda_occ: float = 0.5,
    lambda_clean_anchor: float = 0.25,
    lambda_dists: float = 0.0,
    seed: int = 42,
    device: str = "cpu",
    use_amp: bool = True,
    lpips_spatial_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    dists_fn: Optional[Callable[[Any, Any], Any]] = None,
    probe_hw: Tuple[int, int] = (1080, 1920),
    allow_uninitialized_backbone_for_test: bool = False,
    allow_small_g1_for_test: bool = False,
) -> Dict[str, Any]:
    """
    Gerbang G1 (`overfit-g1`, eksklusif 7 seri dev):
      - Wajib `24 <= count <= 32` dan `control_count >= 1` terpisah (kecuali `allow_small_g1_for_test=True`,
        yang menandai `g1_official=False`).
      - Aturan final `#574`: kunci dari `precheck_decision.json` hanya nama & parameter target;
        penyebut resmi `gap_closure_pct` adalah gap lokal baseline->oracle pada triplet G1 yang sama
        (jika gap lokal <= 0 atau non-finite -> `pass_g1 = False`); angka 56 klip precheck dicatat
        sebagai diagnostik semata.
      - Saturasi & flicker temporal urutan frame `(A -> pred_B -> C)` pada klip kontrol diukur
        relatif terhadap baseline `(A -> base_B -> C)`.
    """
    import torch
    from model.IFNet_AnimeV2 import normalize_arch_config, save_anime_v2_checkpoint
    from scripts.precheck_mocc_oracle import compute_l_occ_target_tensor

    if not allow_small_g1_for_test:
        if int(count) < G1_MIN_TRIPLETS or int(count) > G1_MAX_TRIPLETS:
            raise ValueError(
                f"count G1 resmi wajib dalam [{G1_MIN_TRIPLETS}, {G1_MAX_TRIPLETS}], diterima: {count}"
            )
        if int(control_count) < G1_MIN_CONTROL_TRIPLETS:
            raise ValueError(
                f"control_count G1 resmi wajib >= {G1_MIN_CONTROL_TRIPLETS} (tidak boleh 0), diterima: {control_count}"
            )

    validate_output_dir(out_dir, data_root=data_root)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    precheck = load_precheck_decision(precheck_decision_json, target_mode_override=target_mode_override)
    _, dev_rows, _ = load_and_split_train_manifest(train_manifest_csv)
    train_rows, ctrl_rows = select_g1_dev_triplets(
        dev_rows,
        count=int(count),
        control_count=int(control_count),
        seed=int(seed),
        anatomy_csv=anatomy_csv,
    )

    def _load_samples(rows_in: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        out_s: List[Dict[str, Any]] = []
        for r in rows_in:
            out_s.append(
                {
                    "triplet_id": str(r["triplet_id"]),
                    "clip_id": str(r["clip_id"]),
                    "Series_Group_ID": str(r["Series_Group_ID"]),
                    "t": resolve_row_timestep(r),
                    "A": load_rgb_f01(resolve_safe_relpath(patch_root, r["rel_A"])),
                    "B": load_rgb_f01(resolve_safe_relpath(patch_root, r["rel_B"])),
                    "C": load_rgb_f01(resolve_safe_relpath(patch_root, r["rel_C"])),
                }
            )
        return out_s

    train_samples = _load_samples(train_rows)
    ctrl_samples = _load_samples(ctrl_rows)
    g1_cohort_official = bool(
        not allow_small_g1_for_test
        and G1_MIN_TRIPLETS <= len(train_samples) <= G1_MAX_TRIPLETS
        and len(ctrl_samples) >= G1_MIN_CONTROL_TRIPLETS
    )

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    rng = np.random.default_rng(int(seed))
    dev = torch.device(device)
    amp_enabled = bool(use_amp and dev.type == "cuda" and torch.cuda.is_available())

    norm_arch = normalize_arch_config(arch_config)
    model, base_sha = _build_ifnet_anime_v2_model(
        init_ckpt=init_ckpt,
        arch_config=norm_arch,
        freeze_backbone=True,
        unfreeze_last_block=False,
        device=device,
        allow_uninitialized_backbone_for_test=allow_uninitialized_backbone_for_test,
    )
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError("Tidak ada parameter trainable pada IFNetAnimeV2 untuk G1")
    optimizer = torch.optim.AdamW(trainable_params, lr=float(lr), weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled) if amp_enabled else None

    eff_dists_fn = dists_fn
    if float(lambda_dists) > 0.0 and eff_dists_fn is None:
        eff_dists_fn = _build_lazy_dists_fn(device)

    scorer = lpips_spatial_fn if lpips_spatial_fn is not None else _build_default_lpips_spatial_fn(device)
    eff_lambda_occ = float(lambda_occ) if precheck["l_occ_enabled"] else 0.0
    ref_target_name = precheck["g1_reference_target"]
    ref_target_params = precheck["selected_target_params"] if precheck["l_occ_enabled"] else None

    recipe_fp = build_recipe_fingerprint(
        base_ckpt_sha256=base_sha,
        precheck_sha256=precheck["precheck_sha256"],
        selected_target=precheck["selected_target"],
        l_occ_enabled=bool(precheck["l_occ_enabled"]),
        arch_config=norm_arch,
        lambda_occ=eff_lambda_occ,
        lambda_clean_anchor=float(lambda_clean_anchor),
        lambda_dists=float(lambda_dists),
        unfreeze_last_block=False,
    )

    backbone_frozen_all_steps = True
    refiner_grad_verified = False
    last_train_stats: Dict[str, float] = {}
    flips_total = 0
    max_sat_train = 0.0
    max_bias_ac_train = 0.0

    def _check_backbone_frozen_step() -> bool:
        for name, param in model.named_parameters():
            if name.startswith("backbone.") and (param.requires_grad or param.grad is not None):
                return False
        return True

    for step in range(1, int(steps) + 1):
        model.train()
        idxs = rng.choice(len(train_samples), size=min(int(batch_size), len(train_samples)), replace=False)
        ta = torch.stack([torch.from_numpy(train_samples[i]["A"]).permute(2, 0, 1) for i in idxs]).to(dev)
        tb = torch.stack([torch.from_numpy(train_samples[i]["B"]).permute(2, 0, 1) for i in idxs]).to(dev)
        tc = torch.stack([torch.from_numpy(train_samples[i]["C"]).permute(2, 0, 1) for i in idxs]).to(dev)
        tt = torch.tensor([train_samples[i]["t"] for i in idxs], dtype=torch.float32, device=dev)

        ta, tc, tt, n_fl = apply_temporal_flip_batch(ta, tc, tt, rng, prob=0.5)
        flips_total += n_fl
        h_in, w_in = int(ta.shape[2]), int(ta.shape[3])

        optimizer.zero_grad(set_to_none=True)
        if amp_enabled and scaler is not None:
            with torch.amp.autocast("cuda"):
                aux = model(torch.cat([ta, tc], dim=1), timestep=tt, orig_hw=(h_in, w_in), return_aux=True)
                loss, last_train_stats = compute_mocc_training_loss(
                    aux,
                    tb,
                    l_occ_enabled=precheck["l_occ_enabled"],
                    target_name=precheck["selected_target"],
                    target_params=precheck["selected_target_params"],
                    lambda_occ=eff_lambda_occ,
                    lambda_clean_anchor=float(lambda_clean_anchor),
                    lambda_dists=float(lambda_dists),
                    dists_fn=eff_dists_fn,
                )
            scaler.scale(loss).backward()
            if not _check_backbone_frozen_step():
                backbone_frozen_all_steps = False
            # #571: bila AMP overflow di step 1, scaler.unscale_ mendeteksi inf/nan dan step di-skip;
            # verifikasi gradien refiner pada langkah finite pertama yang tidak di-skip.
            scaler.unscale_(optimizer)
            if not refiner_grad_verified and _verify_gradient_isolation(model, expect_backbone_frozen=True):
                refiner_grad_verified = True
            scaler.step(optimizer)
            scaler.update()
        else:
            aux = model(torch.cat([ta, tc], dim=1), timestep=tt, orig_hw=(h_in, w_in), return_aux=True)
            loss, last_train_stats = compute_mocc_training_loss(
                aux,
                tb,
                l_occ_enabled=precheck["l_occ_enabled"],
                target_name=precheck["selected_target"],
                target_params=precheck["selected_target_params"],
                lambda_occ=eff_lambda_occ,
                lambda_clean_anchor=float(lambda_clean_anchor),
                lambda_dists=float(lambda_dists),
                dists_fn=eff_dists_fn,
            )
            loss.backward()
            if not _check_backbone_frozen_step():
                backbone_frozen_all_steps = False
            if not refiner_grad_verified and _verify_gradient_isolation(model, expect_backbone_frozen=True):
                refiner_grad_verified = True
            optimizer.step()

        max_sat_train = max(max_sat_train, float(last_train_stats.get("saturation_frac", 0.0)))
        max_bias_ac_train = max(max_bias_ac_train, float(last_train_stats.get("bias_ac", 0.0)))

    grad_isolation_ok = bool(backbone_frozen_all_steps and refiner_grad_verified)

    def _eval_subset(samples_in: Sequence[Mapping[str, Any]], *, compute_flicker: bool = False) -> Dict[str, Any]:
        model.eval()
        tot_dmg = 0
        tot_rec_cand = 0
        tot_rec_ref = 0
        tot_clean = 0
        base_clean_sum = 0.0
        cand_clean_sum = 0.0
        sat_vals: List[float] = []
        base_sat_vals: List[float] = []
        delta_vals: List[float] = []
        bias_vals: List[float] = []
        cand_flicker_vals: List[float] = []
        base_flicker_vals: List[float] = []
        with torch.inference_mode():
            for s in samples_in:
                ta = torch.from_numpy(s["A"]).permute(2, 0, 1).unsqueeze(0).to(dev)
                tb = torch.from_numpy(s["B"]).permute(2, 0, 1).unsqueeze(0).to(dev)
                tc = torch.from_numpy(s["C"]).permute(2, 0, 1).unsqueeze(0).to(dev)
                tt = torch.tensor([s["t"]], dtype=torch.float32, device=dev)
                h_in, w_in = int(ta.shape[2]), int(ta.shape[3])
                aux = model(torch.cat([ta, tc], dim=1), timestep=tt, orig_hw=(h_in, w_in), return_aux=True)

                pred_base_t = aux["merged_base"].clamp(0.0, 1.0)
                pred_cand_t = aux["merged"].clamp(0.0, 1.0)
                pred_base_np = pred_base_t[0].permute(1, 2, 0).cpu().numpy()
                pred_cand_np = pred_cand_t[0].permute(1, 2, 0).cpu().numpy()
                m_cand = _evaluate_pair_metrics_1a(pred_base_np, pred_cand_np, s["B"], scorer)

                m_ref_t = compute_l_occ_target_tensor(
                    aux["W0"], aux["W1"], tb, aux["mask_logit_base"], ref_target_name, params=ref_target_params
                )
                pred_ref_t = (m_ref_t * aux["W0"] + (1.0 - m_ref_t) * aux["W1"]).clamp(0.0, 1.0)
                pred_ref_np = pred_ref_t[0].permute(1, 2, 0).cpu().numpy()
                m_ref = _evaluate_pair_metrics_1a(pred_base_np, pred_ref_np, s["B"], scorer)

                tot_dmg += m_cand["n_damaged"]
                tot_rec_cand += m_cand["n_recovered"]
                tot_rec_ref += m_ref["n_recovered"]
                tot_clean += m_cand["n_clean"]
                base_clean_sum += m_cand["base_clean_lpips_sum"]
                cand_clean_sum += m_cand["cand_clean_lpips_sum"]

                diff01 = (aux["W0"] - aux["W1"]).abs().mean(dim=1, keepdim=True)
                non_diff = diff01 <= 0.05
                n_nd = int(non_diff.sum().item())
                sat_m = (aux["mask"] < 0.02) | (aux["mask"] > 0.98)
                base_sat_m = (aux["mask_base"] < 0.02) | (aux["mask_base"] > 0.98)
                sat_vals.append(float((sat_m & non_diff).float().sum().item() / float(n_nd)) if n_nd > 0 else 0.0)
                base_sat_vals.append(
                    float((base_sat_m & non_diff).float().sum().item() / float(n_nd)) if n_nd > 0 else 0.0
                )
                delta_vals.append(float(aux["delta_logit"].abs().mean().item()))
                bias_vals.append(abs(float(aux["mask"].mean().item()) - 0.5))

                if compute_flicker:
                    # #563: flicker temporal pada urutan frame `(A -> B_hat -> C)` = beda orde-2 `|(B_hat - A) - (C - B_hat)|`
                    cand_fl = float(((pred_cand_t - ta) - (tc - pred_cand_t)).abs().mean().item())
                    base_fl = float(((pred_base_t - ta) - (tc - pred_base_t)).abs().mean().item())
                    cand_flicker_vals.append(cand_fl)
                    base_flicker_vals.append(base_fl)

        cand_rec_pct = (100.0 * tot_rec_cand / tot_dmg) if tot_dmg > 0 else 0.0
        ref_rec_pct = (100.0 * tot_rec_ref / tot_dmg) if tot_dmg > 0 else 0.0
        local_gap_valid = bool(tot_dmg > 0 and math.isfinite(ref_rec_pct) and ref_rec_pct > 0.0)
        gap_closure = (100.0 * cand_rec_pct / ref_rec_pct) if local_gap_valid else 0.0
        delta_clean = (cand_clean_sum - base_clean_sum) / max(tot_clean, 1) if tot_clean > 0 else 0.0
        mean_sat = float(np.mean(sat_vals)) if sat_vals else 0.0
        mean_base_sat = float(np.mean(base_sat_vals)) if base_sat_vals else 0.0
        mean_cand_fl = float(np.mean(cand_flicker_vals)) if cand_flicker_vals else 0.0
        mean_base_fl = float(np.mean(base_flicker_vals)) if base_flicker_vals else 0.0
        return {
            "n_samples": len(samples_in),
            "n_damaged": tot_dmg,
            "cand_recovery_pct": cand_rec_pct,
            "ref_target_recovery_pct": ref_rec_pct,
            "local_gap_valid": local_gap_valid,
            "gap_closure_pct": gap_closure,
            "delta_lpips_clean": delta_clean,
            "mean_saturation_frac": mean_sat,
            "base_mean_saturation_frac": mean_base_sat,
            "delta_saturation_frac": mean_sat - mean_base_sat,
            "mean_bias_ac": float(np.mean(bias_vals)) if bias_vals else 0.0,
            "mean_abs_delta_logit": float(np.mean(delta_vals)) if delta_vals else 0.0,
            "mean_flicker": mean_cand_fl,
            "base_mean_flicker": mean_base_fl,
            "delta_flicker": mean_cand_fl - mean_base_fl,
        }

    train_eval = _eval_subset(train_samples, compute_flicker=False)
    ctrl_eval = _eval_subset(ctrl_samples, compute_flicker=True) if ctrl_samples else None
    perf_1080p = _measure_1080p_vram_and_latency(model, device=device, probe_hw=probe_hw)

    # #563/#579: klip kontrol WAJIB ada (`ctrl_eval is not None`), tidak boleh auto-lulus saat control_count==0
    ctrl_present = ctrl_eval is not None and int(ctrl_eval.get("n_samples", 0)) >= G1_MIN_CONTROL_TRIPLETS
    ctrl_clean_ok = bool(ctrl_present and ctrl_eval["delta_lpips_clean"] <= G1_MAX_CLEAN_LPIPS_DEGRADE)
    ctrl_sat_ok = bool(
        ctrl_present
        and ctrl_eval["mean_saturation_frac"] <= G1_MAX_SATURATION_FRAC
        and ctrl_eval["delta_saturation_frac"] <= G1_MAX_CTRL_SAT_INCREASE
    )
    ctrl_flicker_ok = bool(ctrl_present and ctrl_eval["delta_flicker"] <= G1_MAX_CTRL_FLICKER_INCREASE)
    bias_ac_ok = bool(train_eval["mean_bias_ac"] <= G1_MAX_BIAS_AC)
    # #574: gap lokal <= 0 atau non-finite WAJIB gagal; angka 56 klip precheck hanya diagnostik
    local_gap_ok = bool(
        train_eval["local_gap_valid"]
        and math.isfinite(float(train_eval["gap_closure_pct"]))
        and float(train_eval["gap_closure_pct"]) >= G1_MIN_GAP_CLOSURE_PCT
    )
    pass_g1 = bool(
        g1_cohort_official
        and grad_isolation_ok
        and local_gap_ok
        and train_eval["delta_lpips_clean"] <= G1_MAX_CLEAN_LPIPS_DEGRADE
        and ctrl_clean_ok
        and ctrl_sat_ok
        and ctrl_flicker_ok
        and train_eval["mean_saturation_frac"] <= G1_MAX_SATURATION_FRAC
        and bias_ac_ok
    )

    ckpt_path = out_p / "g1_overfit_ckpt.pt"
    save_anime_v2_checkpoint(
        model,
        ckpt_path,
        base_ckpt_sha256=base_sha,
        stage="overfit_g1",
        extra_meta={
            "stage": "overfit_g1",
            "seed": int(seed),
            "steps": int(steps),
            "selected_target": precheck["selected_target"],
            "target_mode": precheck["target_mode"],
            "l_occ_enabled": bool(precheck["l_occ_enabled"]),
            "precheck_sha256": precheck["precheck_sha256"],
            "loss_formulation": LOSS_FORMULATION_VERSION,
            "recipe_fingerprint_sha256": recipe_fp,
            "pass_g1": pass_g1,
        },
        save_full_backbone=True,
    )

    report = {
        "schema_version": G1_SCHEMA_VERSION,
        "loss_formulation": LOSS_FORMULATION_VERSION,
        "g1_official": g1_cohort_official,
        "dev_series_only": True,
        "n_train_triplets": len(train_samples),
        "n_control_triplets": len(ctrl_samples),
        "train_series_used": sorted({s["Series_Group_ID"] for s in train_samples}),
        "base_ckpt_sha256": base_sha,
        "precheck_sha256": precheck["precheck_sha256"],
        "precheck_selected_target": precheck["selected_target"],
        "target_mode": precheck["target_mode"],
        "l_occ_enabled": bool(precheck["l_occ_enabled"]),
        "arch_config": dict(norm_arch),
        "lambdas": {
            "lambda_occ": eff_lambda_occ,
            "lambda_clean_anchor": float(lambda_clean_anchor),
            "lambda_dists": float(lambda_dists),
        },
        "recipe_fingerprint_sha256": recipe_fp,
        "g1_reference_target": ref_target_name,
        "diagnostic_precheck_56clip_recovery_pct": precheck["g1_reference_recovery_pct"],
        "precheck_g1_reference_recovery_pct": precheck["g1_reference_recovery_pct"],
        "seed": int(seed),
        "steps": int(steps),
        "temporal_flips_applied": int(flips_total),
        "grad_isolation_ok": bool(grad_isolation_ok),
        "last_train_stats": last_train_stats,
        "train_monitor": {
            "max_saturation_frac": max_sat_train,
            "max_bias_ac": max_bias_ac_train,
            "saturation_alert": bool(max_sat_train > G1_MAX_SATURATION_FRAC),
            "bias_ac_alert": bool(max_bias_ac_train > G1_MAX_BIAS_AC),
        },
        "train_eval": train_eval,
        "control_eval": ctrl_eval,
        "perf_1080p": perf_1080p,
        "thresholds": {
            "min_train_triplets": G1_MIN_TRIPLETS,
            "max_train_triplets": G1_MAX_TRIPLETS,
            "min_control_triplets": G1_MIN_CONTROL_TRIPLETS,
            "min_gap_closure_pct": G1_MIN_GAP_CLOSURE_PCT,
            "max_clean_lpips_degrade": G1_MAX_CLEAN_LPIPS_DEGRADE,
            "max_saturation_frac": G1_MAX_SATURATION_FRAC,
            "max_bias_ac": G1_MAX_BIAS_AC,
            "max_ctrl_sat_increase": G1_MAX_CTRL_SAT_INCREASE,
            "max_ctrl_flicker_increase": G1_MAX_CTRL_FLICKER_INCREASE,
        },
        "pass_g1": pass_g1,
        "checkpoint_path": str(ckpt_path),
    }
    _write_json_atomic(out_p / "g1_overfit_report.json", report)
    return report


# ----------------------------------------------------------------------------- Subcommand 2: `train-g2` (7 Seri Dev Only)


def _validate_remediation_round(remediation_round: Any) -> int:
    if not _is_strict_int(remediation_round):
        raise ValueError(
            f"remediation_round wajib integer ketat (bukan bool/str), diterima: {remediation_round!r}"
        )
    rr = int(remediation_round)
    if rr < 0 or rr > MAX_REMEDIATION_ROUNDS:
        raise ValueError(
            f"remediation_round wajib dalam [0, {MAX_REMEDIATION_ROUNDS}] "
            f"(remediasi multi-t dikunci maks 1x agar holdout tidak di-tuning berulang); diterima: {rr}"
        )
    return rr


def _build_train_run_fingerprint(payload: Mapping[str, Any]) -> str:
    return sha256_bytes(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8"))


def verify_g1_report_for_train_g2(
    g1_report_json: Optional[Path],
    *,
    expected_stage_a_recipe_fp: str,
    expected_base_sha: str,
    expected_precheck_sha: str,
) -> Dict[str, Any]:
    """
    Fail-closed: `train-g2` (baik Tahap A maupun Tahap B) wajib menerima `g1_overfit_report.json`
    yang lulus penuh (`24 <= n_train <= 32`, `n_control >= 1`) dengan fingerprint resep Tahap A cocok.
    """
    if g1_report_json is None:
        raise ValueError("train-g2 ditolak (fail-closed): wajib menyertakan --g1-report (g1_overfit_report.json) yang lulus.")
    p = Path(g1_report_json)
    if not p.is_file():
        raise FileNotFoundError(f"Berkas g1_overfit_report.json tidak ditemukan: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError(f"Format g1_overfit_report.json tidak valid: {p}")
    if data.get("schema_version") != G1_SCHEMA_VERSION:
        raise ValueError(
            f"schema_version g1_overfit_report tidak cocok: expected={G1_SCHEMA_VERSION!r}, got={data.get('schema_version')!r}"
        )
    if not _is_strict_true(data.get("pass_g1")):
        raise ValueError(f"train-g2 ditolak (fail-closed): G1 tidak lulus (pass_g1={data.get('pass_g1')!r}).")
    if not _is_strict_true(data.get("grad_isolation_ok")):
        raise ValueError(f"train-g2 ditolak (fail-closed): grad_isolation_ok G1 tidak True ({data.get('grad_isolation_ok')!r}).")
    n_tr = data.get("n_train_triplets")
    n_ctrl = data.get("n_control_triplets")
    if not _is_strict_int(n_tr) or n_tr < G1_MIN_TRIPLETS or n_tr > G1_MAX_TRIPLETS:
        raise ValueError(
            f"train-g2 ditolak (#563): n_train_triplets G1 wajib dalam [{G1_MIN_TRIPLETS}, {G1_MAX_TRIPLETS}], got={n_tr!r}"
        )
    if not _is_strict_int(n_ctrl) or n_ctrl < G1_MIN_CONTROL_TRIPLETS:
        raise ValueError(
            f"train-g2 ditolak (#563): n_control_triplets G1 wajib >= {G1_MIN_CONTROL_TRIPLETS}, got={n_ctrl!r}"
        )
    if str(data.get("base_ckpt_sha256") or "") != str(expected_base_sha):
        raise ValueError(
            "train-g2 ditolak: base_ckpt_sha256 G1 tidak cocok dengan init_ckpt saat ini."
        )
    if str(data.get("precheck_sha256") or "") != str(expected_precheck_sha):
        raise ValueError(
            "train-g2 ditolak: precheck_sha256 G1 tidak cocok dengan precheck_decision saat ini."
        )
    if str(data.get("loss_formulation") or "") != LOSS_FORMULATION_VERSION:
        raise ValueError(
            f"train-g2 ditolak: loss_formulation G1 tidak cocok "
            f"(g1={data.get('loss_formulation')!r}, expected={LOSS_FORMULATION_VERSION!r})."
        )
    # #561 + koreksi Veren #2: SELALU cocokkan fingerprint G1 dalam bentuk Tahap A (`unfreeze_last_block=False`)
    if str(data.get("recipe_fingerprint_sha256") or "") != str(expected_stage_a_recipe_fp):
        raise ValueError(
            f"train-g2 ditolak: recipe_fingerprint_sha256 G1 tidak cocok "
            f"(g1={str(data.get('recipe_fingerprint_sha256'))[:12]}, expected={expected_stage_a_recipe_fp[:12]})."
        )
    return {**dict(data), "g1_report_sha256": sha256_file(p)}


CORE_G2_RECIPE_KEYS: Tuple[str, ...] = (
    "base_ckpt_sha256",
    "precheck_sha256",
    "selected_target",
    "target_mode",
    "l_occ_enabled",
    "arch_config",
    "lambda_occ",
    "lambda_clean_anchor",
    "lambda_dists",
    "unfreeze_last_block",
    "epochs",
    "lr",
    "batch_size",
    "ema_decay",
    "train_manifest_sha256",
    "loss_formulation",
)


def _verify_official_g2_decision(
    g2_decision_json: Optional[Path],
    *,
    context_label: str,
    allowed_decisions: frozenset[str],
    require_pass_g2: bool = True,
    require_multi_t_all_passed: bool = True,
    require_any_multi_t_regression: bool = False,
    expected_remediation_round: Optional[int] = None,
    expected_base_sha: Optional[str] = None,
    expected_train_manifest_sha: Optional[str] = None,
    expected_precheck_sha: Optional[str] = None,
    expected_target: Optional[str] = None,
    expected_arch_config: Optional[Mapping[str, Any]] = None,
    expected_unfreeze_last_block: Optional[bool] = None,
    expected_recipe: Optional[Mapping[str, Any]] = None,
    recipe_keys: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Verifier bersama fail-closed (#590/#591/M1/M2) untuk ketiga konsumen keputusan G2:
    `verify_g2_decision_for_train_full`, `verify_stage_a_g2_for_stage_b`, dan `verify_prior_g2_for_remediation`.
    """
    if g2_decision_json is None:
        raise ValueError(f"{context_label} ditolak (fail-closed): berkas g2_decision.json wajib disertakan.")
    p = Path(g2_decision_json)
    if not p.is_file():
        raise FileNotFoundError(f"Berkas g2_decision.json ({context_label}) tidak ditemukan: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError(f"Format g2_decision.json ({context_label}) tidak valid: {p}")
    if data.get("schema_version") != G2_SCHEMA_VERSION:
        raise ValueError(
            f"{context_label} ditolak: schema_version g2_decision tidak cocok: "
            f"expected={G2_SCHEMA_VERSION!r}, got={data.get('schema_version')!r}"
        )
    if data.get("source_mode") != "full1080p":
        raise ValueError(
            f"{context_label} ditolak: source_mode wajib 'full1080p', diterima: {data.get('source_mode')!r}"
        )
    if not _is_strict_true(data.get("decision_eligible")):
        raise ValueError(
            f"{context_label} ditolak: g2_decision berstatus non-resmi "
            f"(decision_eligible={data.get('decision_eligible')!r})."
        )
    if data.get("used_test_hooks") is not False or data.get("score_provenance") != "official_runtime":
        raise ValueError(
            f"{context_label} ditolak: g2_decision bukan runtime resmi "
            f"(used_test_hooks={data.get('used_test_hooks')!r}, score_provenance={data.get('score_provenance')!r})."
        )

    rr = _validate_remediation_round(data.get("remediation_round", 0))
    if expected_remediation_round is not None and rr != int(expected_remediation_round):
        raise ValueError(
            f"{context_label} ditolak: remediation_round wajib {int(expected_remediation_round)}, diterima: {rr!r}"
        )

    dec_val = str(data.get("decision") or "")
    if dec_val not in allowed_decisions:
        raise ValueError(
            f"{context_label} ditolak (fail-closed): decision={dec_val!r} bukan salah satu {sorted(allowed_decisions)}."
        )
    if require_pass_g2 and not _is_strict_true(data.get("pass_g2")):
        raise ValueError(f"{context_label} ditolak (fail-closed): pass_g2 wajib True, diterima: {data.get('pass_g2')!r}")

    bl_sha = str(data.get("baseline_ckpt_sha256") or "")
    if not bl_sha:
        raise ValueError(f"{context_label} ditolak: baseline_ckpt_sha256 kosong pada g2_decision.json.")
    if expected_base_sha is not None and bl_sha != str(expected_base_sha):
        raise ValueError(
            f"{context_label} ditolak: baseline_ckpt_sha256 tidak cocok "
            f"(g2={bl_sha[:12]!r}, expected={str(expected_base_sha)[:12]!r})."
        )

    ev_man_sha = str(data.get("train_manifest_sha256") or "")
    if not ev_man_sha:
        raise ValueError(f"{context_label} ditolak: train_manifest_sha256 kosong pada g2_decision.json.")
    if expected_train_manifest_sha is not None and ev_man_sha != str(expected_train_manifest_sha):
        raise ValueError(
            f"{context_label} ditolak: train_manifest_sha256 tidak cocok "
            f"(g2={ev_man_sha[:12]!r}, expected={str(expected_train_manifest_sha)[:12]!r})."
        )

    rec_sum = data.get("recipe_summary")
    if not isinstance(rec_sum, Mapping):
        raise ValueError(f"{context_label} ditolak: recipe_summary hilang dari g2_decision.json.")
    if str(rec_sum.get("base_ckpt_sha256") or "") != bl_sha:
        raise ValueError(f"{context_label} ditolak: recipe_summary.base_ckpt_sha256 tidak cocok dengan baseline_ckpt_sha256.")
    if str(rec_sum.get("train_manifest_sha256") or "") != ev_man_sha:
        raise ValueError(f"{context_label} ditolak: recipe_summary.train_manifest_sha256 tidak cocok dengan train_manifest_sha256.")
    if str(rec_sum.get("loss_formulation") or "") != LOSS_FORMULATION_VERSION:
        raise ValueError(
            f"{context_label} ditolak: recipe_summary.loss_formulation tidak cocok "
            f"(g2={rec_sum.get('loss_formulation')!r}, expected={LOSS_FORMULATION_VERSION!r})."
        )
    rec_unfreeze = rec_sum.get("unfreeze_last_block")
    if not isinstance(rec_unfreeze, bool):
        raise ValueError(f"{context_label} ditolak: recipe_summary.unfreeze_last_block wajib bool, diterima: {rec_unfreeze!r}")
    if expected_unfreeze_last_block is not None and rec_unfreeze is not expected_unfreeze_last_block:
        raise ValueError(
            f"{context_label} ditolak: recipe_summary.unfreeze_last_block wajib {expected_unfreeze_last_block!r}, "
            f"diterima: {rec_unfreeze!r}"
        )
    rec_pre_sha = str(rec_sum.get("precheck_sha256") or "")
    rec_target = str(rec_sum.get("selected_target") or "")
    rec_arch = dict(rec_sum.get("arch_config") or {}) if isinstance(rec_sum.get("arch_config"), Mapping) else {}
    if not rec_pre_sha or not rec_target or not rec_arch:
        raise ValueError(f"{context_label} ditolak: recipe_summary tidak lengkap (precheck_sha256/selected_target/arch_config).")
    if expected_precheck_sha is not None and rec_pre_sha != str(expected_precheck_sha):
        raise ValueError(f"{context_label} ditolak: precheck_sha256 tidak cocok.")
    if expected_target is not None and rec_target != str(expected_target):
        raise ValueError(f"{context_label} ditolak: selected_target tidak cocok.")
    if expected_arch_config is not None and rec_arch != dict(expected_arch_config):
        raise ValueError(f"{context_label} ditolak: arch_config tidak cocok.")

    n_seeds = data.get("n_seeds_evaluated")
    if not _is_strict_int(n_seeds) or n_seeds < G2_MIN_REQUIRED_SEEDS:
        raise ValueError(f"{context_label} ditolak: n_seeds_evaluated wajib >= {G2_MIN_REQUIRED_SEEDS}, got={n_seeds!r}")

    seeds = data.get("seeds")
    if not isinstance(seeds, Sequence) or len(seeds) < G2_MIN_REQUIRED_SEEDS or len(seeds) != n_seeds:
        raise ValueError(
            f"{context_label} ditolak: daftar seeds pada g2_decision.json tidak lengkap atau tidak cocok "
            f"(len={len(seeds) if isinstance(seeds, Sequence) else None}, n_seeds_evaluated={n_seeds})."
        )

    seen_ckpts: set[str] = set()
    seen_seeds: set[Any] = set()
    any_mt_regressed = False
    for idx, sr in enumerate(seeds):
        if not isinstance(sr, Mapping):
            raise ValueError(f"{context_label} ditolak: format seed #{idx} pada g2_decision.json tidak valid.")
        if require_pass_g2 and not _is_strict_true(sr.get("passed")):
            raise ValueError(f"{context_label} ditolak: seed #{idx} tidak berstatus passed=True.")
        if not _is_strict_true(sr.get("t05_passed")):
            raise ValueError(f"{context_label} ditolak: seed #{idx} tidak berstatus t05_passed=True.")
        n_rep = sr.get("n_valid_bootstrap_replicates")
        if not _is_strict_true(sr.get("bootstrap_valid")) or not _is_strict_int(n_rep) or n_rep < G2_MIN_VALID_BOOTSTRAP_REPLICATES:
            raise ValueError(f"{context_label} ditolak: seed #{idx} bootstrap tidak valid (replicates={n_rep!r}).")
        mt_comp, mt_ok, mt_iss = _validate_multi_t_3x3_report(sr.get("multi_t_by_series_bucket"))
        if not mt_comp:
            raise ValueError(f"{context_label} ditolak: seed #{idx} matriks multi-t 3x3 tidak lengkap ({mt_iss}).")
        if require_multi_t_all_passed and not mt_ok:
            raise ValueError(f"{context_label} ditolak: seed #{idx} matriks multi-t 3x3 gagal ({mt_iss}).")
        if mt_comp and not mt_ok:
            any_mt_regressed = True
        if sr.get("eval_resolution") != ["1080x1920"]:
            raise ValueError(f"{context_label} ditolak: seed #{idx} resolusi bukan 1080x1920 ({sr.get('eval_resolution')!r}).")
        if sr.get("n_triplets") != OFFICIAL_HOLDOUT_TRIPLETS or sr.get("n_clips") != OFFICIAL_HOLDOUT_CLIPS:
            raise ValueError(
                f"{context_label} ditolak: seed #{idx} holdout tidak penuh "
                f"({sr.get('n_triplets')}/{sr.get('n_clips')} != {OFFICIAL_HOLDOUT_TRIPLETS}/{OFFICIAL_HOLDOUT_CLIPS})."
            )
        c_sha = str(sr.get("ckpt_sha256") or "")
        if not c_sha:
            raise ValueError(f"{context_label} ditolak: seed #{idx} ckpt_sha256 kosong.")
        seen_ckpts.add(c_sha)

        meta = sr.get("ckpt_meta")
        if not isinstance(meta, Mapping):
            raise ValueError(f"{context_label} ditolak: seed #{idx} ckpt_meta hilang.")
        if meta.get("seed") is None:
            raise ValueError(f"{context_label} ditolak: seed #{idx} ckpt_meta.seed kosong.")
        seen_seeds.add(meta.get("seed"))

        # #590/#591/M1/#601: cocokkan penuh 16 CORE_G2_RECIPE_KEYS (+ multi_t_manifest_sha256 saat rr == 1)
        # pada ckpt_meta TIAP seed terhadap recipe_summary & parameter expected_*
        seed_recipe_keys = list(CORE_G2_RECIPE_KEYS)
        if rr == 1:
            seed_recipe_keys.append("multi_t_manifest_sha256")
        for rk in seed_recipe_keys:
            if rk == "arch_config":
                s_val: Any = dict(meta.get(rk) or {}) if isinstance(meta.get(rk), Mapping) else {}
                r_val: Any = rec_arch
            elif rk in ("unfreeze_last_block", "l_occ_enabled"):
                s_val = meta.get(rk)
                r_val = rec_sum.get(rk)
                if not isinstance(s_val, bool) or not isinstance(r_val, bool) or s_val is not r_val:
                    raise ValueError(
                        f"{context_label} ditolak: seed #{idx} ckpt_meta.{rk} ({s_val!r}) "
                        f"tidak cocok dengan recipe_summary ({r_val!r})."
                    )
                continue
            else:
                s_val = meta.get(rk)
                r_val = rec_sum.get(rk)
            if s_val != r_val:
                raise ValueError(
                    f"{context_label} ditolak: seed #{idx} ckpt_meta.{rk} ({s_val!r}) "
                    f"tidak cocok dengan recipe_summary ({r_val!r})."
                )
        s_unfreeze = meta.get("unfreeze_last_block")
        if expected_unfreeze_last_block is not None and s_unfreeze is not expected_unfreeze_last_block:
            raise ValueError(
                f"{context_label} ditolak: seed #{idx} ckpt_meta.unfreeze_last_block wajib {expected_unfreeze_last_block!r}."
            )
        s_rr = _validate_remediation_round(meta.get("remediation_round", -1))
        if s_rr != rr:
            raise ValueError(
                f"{context_label} ditolak: seed #{idx} ckpt_meta.remediation_round ({s_rr!r}) != {rr!r}."
            )

    if len(seen_ckpts) < G2_MIN_REQUIRED_SEEDS or len(seen_seeds) < G2_MIN_REQUIRED_SEEDS:
        raise ValueError(
            f"{context_label} ditolak: wajib >= {G2_MIN_REQUIRED_SEEDS} checkpoint & seed unik "
            f"(ckpts={len(seen_ckpts)}, seeds={len(seen_seeds)})."
        )
    if require_any_multi_t_regression and not any_mt_regressed:
        raise ValueError(
            f"{context_label} ditolak: prior REMEDIATE_MULTI_T_ONCE wajib memiliki minimal 1 seed dengan regresi multi-t nyata."
        )

    if expected_recipe is not None:
        keys_to_check = list(recipe_keys) if recipe_keys is not None else list(CORE_G2_RECIPE_KEYS)
        if recipe_keys is None and rr == 1 and "multi_t_manifest_sha256" not in keys_to_check:
            keys_to_check.append("multi_t_manifest_sha256")
        for key in keys_to_check:
            if rec_sum.get(key) != expected_recipe.get(key):
                raise ValueError(
                    f"{context_label} ditolak: resep/jadwal tidak cocok pada kunci {key!r} "
                    f"(g2={rec_sum.get(key)!r}, expected={expected_recipe.get(key)!r})."
                )

    return {**dict(data), "remediation_round": rr, "g2_decision_sha256": sha256_file(p)}


def verify_stage_a_g2_for_stage_b(
    stage_a_g2_decision_json: Optional[Path],
    *,
    expected_base_sha: str,
    expected_precheck_sha: str,
    expected_target: str,
    expected_arch_config: Mapping[str, Any],
    expected_train_manifest_sha: str,
) -> Dict[str, Any]:
    """Fail-closed (#561/#586/#590): Tahap B wajib membawa bukti Tahap A lulus G2 resmi secara utuh."""
    if stage_a_g2_decision_json is None:
        raise ValueError(
            "Tahap B (--unfreeze-last-block) ditolak (#561/#586/#590): wajib menyertakan --stage-a-g2-decision "
            "yang membuktikan Tahap A telah lulus G2 resmi dengan resep terkait."
        )
    data = _verify_official_g2_decision(
        Path(stage_a_g2_decision_json),
        context_label="Tahap B",
        allowed_decisions=frozenset({"PROCEED_TRAIN_FULL_AND_G3"}),
        require_pass_g2=True,
        require_multi_t_all_passed=True,
        expected_base_sha=expected_base_sha,
        expected_train_manifest_sha=expected_train_manifest_sha,
        expected_precheck_sha=expected_precheck_sha,
        expected_target=expected_target,
        expected_arch_config=expected_arch_config,
        expected_unfreeze_last_block=False,
    )
    return {**dict(data), "stage_a_g2_sha256": data["g2_decision_sha256"]}


def verify_prior_g2_for_remediation(
    prior_g2_decision_json: Optional[Path],
    *,
    expected_recipe: Optional[Mapping[str, Any]] = None,
    expected_base_sha: Optional[str] = None,
    expected_train_manifest_sha: Optional[str] = None,
) -> Dict[str, Any]:
    """Fail-closed (#591/M2): `remediation_round == 1` wajib terikat ke `g2_decision.json` ronde 0 resmi `REMEDIATE_MULTI_T_ONCE`."""
    if prior_g2_decision_json is None:
        raise ValueError(
            "remediation_round=1 ditolak (fail-closed): wajib menyertakan --prior-g2-decision "
            "ronde 0 resmi yang berstatus REMEDIATE_MULTI_T_ONCE."
        )
    data = _verify_official_g2_decision(
        Path(prior_g2_decision_json),
        context_label="remediation_round=1",
        allowed_decisions=frozenset({"REMEDIATE_MULTI_T_ONCE"}),
        require_pass_g2=False,
        require_multi_t_all_passed=False,
        require_any_multi_t_regression=True,
        expected_remediation_round=0,
        expected_base_sha=expected_base_sha,
        expected_train_manifest_sha=expected_train_manifest_sha,
        expected_recipe=expected_recipe,
        recipe_keys=CORE_G2_RECIPE_KEYS,
    )
    return {**dict(data), "prior_g2_decision_sha256": data["g2_decision_sha256"]}


def _align_triplet_to_hw(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    target_hw: Tuple[int, int],
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Crop acak (atau resize bilinear bila lebih kecil) agar sampel multi-t cocok dengan ukuran patch."""
    th, tw = int(target_hw[0]), int(target_hw[1])
    h, w = int(a.shape[0]), int(a.shape[1])
    if h == th and w == tw:
        return a, b, c
    if h >= th and w >= tw:
        y0 = int(rng.integers(0, h - th + 1)) if h > th else 0
        x0 = int(rng.integers(0, w - tw + 1)) if w > tw else 0
        return (
            np.ascontiguousarray(a[y0 : y0 + th, x0 : x0 + tw]),
            np.ascontiguousarray(b[y0 : y0 + th, x0 : x0 + tw]),
            np.ascontiguousarray(c[y0 : y0 + th, x0 : x0 + tw]),
        )

    def _resize_f01(arr: np.ndarray) -> np.ndarray:
        u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        im = Image.fromarray(u8, mode="RGB").resize((tw, th), Image.Resampling.BILINEAR)
        return np.asarray(im, dtype=np.float32) / 255.0

    return _resize_f01(a), _resize_f01(b), _resize_f01(c)


def _save_resume_state_atomic(resume_p: Path, payload: Mapping[str, Any]) -> None:
    import torch

    tmp_res = resume_p.with_name(f".{resume_p.name}.{os.getpid()}.tmp")
    try:
        torch.save(dict(payload), str(tmp_res))
        tmp_res.replace(resume_p)
    except Exception:
        if tmp_res.exists():
            tmp_res.unlink()
        raise


def _run_training_loop(
    *,
    train_rows: Sequence[Mapping[str, Any]],
    patch_root: Path,
    precheck: Mapping[str, Any],
    out_dir: Path,
    stage_name: str,
    init_ckpt: Optional[Path],
    arch_config: Optional[Mapping[str, Any]],
    freeze_backbone: bool,
    unfreeze_last_block: bool,
    epochs: int,
    max_steps: Optional[int],
    batch_size: int,
    lr: float,
    lambda_occ: float,
    lambda_clean_anchor: float,
    lambda_dists: float,
    seed: int,
    device: str,
    use_amp: bool,
    ema_decay: float,
    resume: bool,
    extra_ckpt_meta: Mapping[str, Any],
    multi_t_dev_rows: Optional[Sequence[Mapping[str, Any]]] = None,
    multi_t_frame_root: Optional[Path] = None,
    multi_t_mix_ratio: float = 0.15,
    baseline_ckpt: Optional[Path] = None,
    dists_fn: Optional[Callable[[Any, Any], Any]] = None,
    save_every_steps: int = 50,
    allow_uninitialized_backbone_for_test: bool = False,
) -> Dict[str, Any]:
    import torch
    from model.IFNet_AnimeV2 import normalize_arch_config, save_anime_v2_checkpoint

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    rng = np.random.default_rng(int(seed))
    dev = torch.device(device)
    amp_enabled = bool(use_amp and dev.type == "cuda" and torch.cuda.is_available())
    norm_arch = normalize_arch_config(arch_config)

    model, base_sha = _build_ifnet_anime_v2_model(
        init_ckpt=init_ckpt,
        arch_config=norm_arch,
        freeze_backbone=freeze_backbone,
        unfreeze_last_block=unfreeze_last_block,
        device=device,
        allow_uninitialized_backbone_for_test=allow_uninitialized_backbone_for_test,
    )

    # Pada Tahap B (`unfreeze_last_block=True`), muat baseline beku terpisah agar L_clean_anchor tidak ikut bergeser
    frozen_baseline_model: Optional[Any] = None
    if unfreeze_last_block:
        eff_base_ckpt = baseline_ckpt if baseline_ckpt is not None else init_ckpt
        if eff_base_ckpt is None:
            raise ValueError(
                "Tahap B (--unfreeze-last-block) wajib menyediakan --baseline-ckpt atau --init-ckpt yang valid."
            )
        frozen_baseline_model, bl_sha = _build_frozen_baseline_model(
            eff_base_ckpt, arch_config=norm_arch, device=device
        )
        if base_sha and bl_sha != base_sha:
            raise ValueError(
                f"SHA-256 baseline_ckpt ({bl_sha[:12]}) tidak cocok dengan base_ckpt_sha256 kandidat ({base_sha[:12]})."
            )

    eff_dists_fn = dists_fn
    if float(lambda_dists) > 0.0 and eff_dists_fn is None:
        eff_dists_fn = _build_lazy_dists_fn(device)

    param_groups = []
    ref_params = [p for n, p in model.named_parameters() if n.startswith("refiner.") and p.requires_grad]
    bb_params = [p for n, p in model.named_parameters() if n.startswith("backbone.") and p.requires_grad]
    if ref_params:
        param_groups.append({"params": ref_params, "lr": float(lr)})
    if bb_params:
        param_groups.append({"params": bb_params, "lr": float(lr) * 0.1})
    if not param_groups:
        raise RuntimeError("Tidak ada parameter trainable pada IFNetAnimeV2")

    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled) if amp_enabled else None
    ema = TrainableEMA(model, decay=float(ema_decay))
    eff_lambda_occ = float(lambda_occ) if precheck["l_occ_enabled"] else 0.0

    recipe_fp = build_recipe_fingerprint(
        base_ckpt_sha256=base_sha,
        precheck_sha256=precheck["precheck_sha256"],
        selected_target=precheck["selected_target"],
        l_occ_enabled=bool(precheck["l_occ_enabled"]),
        arch_config=norm_arch,
        lambda_occ=eff_lambda_occ,
        lambda_clean_anchor=float(lambda_clean_anchor),
        lambda_dists=float(lambda_dists),
        unfreeze_last_block=bool(unfreeze_last_block),
    )

    eff_patch_root_resolved = str(Path(patch_root).resolve())
    eff_mt_root_resolved = str(
        (Path(multi_t_frame_root) if multi_t_frame_root is not None else Path(patch_root)).resolve()
    )
    fp = _build_train_run_fingerprint(
        {
            "stage": stage_name,
            "seed": int(seed),
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "lr": round(float(lr), 10),
            "ema_decay": round(float(ema_decay), 10),
            "target_mode": str(precheck.get("target_mode", "auto")),
            "multi_t_mix_ratio": round(float(multi_t_mix_ratio), 8),
            "amp_enabled": bool(amp_enabled),
            "patch_root": eff_patch_root_resolved,
            "multi_t_frame_root": eff_mt_root_resolved,
            "n_rows": len(train_rows),
            "base_sha": base_sha,
            "precheck_sha256": precheck["precheck_sha256"],
            "selected_target": precheck["selected_target"],
            "l_occ_enabled": bool(precheck["l_occ_enabled"]),
            "arch_config": dict(norm_arch),
            "lambda_occ": round(eff_lambda_occ, 8),
            "lambda_clean_anchor": round(float(lambda_clean_anchor), 8),
            "lambda_dists": round(float(lambda_dists), 8),
            "loss_formulation": LOSS_FORMULATION_VERSION,
            "freeze_backbone": bool(freeze_backbone),
            "unfreeze_last_block": bool(unfreeze_last_block),
            "n_multi_t_rows": len(multi_t_dev_rows or []),
            "extra": dict(extra_ckpt_meta),
        }
    )

    resume_p = out_p / f"train_resume_{stage_name}_seed{int(seed)}.pt"
    start_epoch = 0
    start_step_in_epoch = 0
    completed_epochs = 0
    global_step = 0
    flips_total = 0
    resumed_from_step = 0
    if resume and resume_p.is_file():
        st = torch.load(str(resume_p), map_location="cpu", weights_only=True)
        if st.get("run_fingerprint_sha256") != fp:
            raise ValueError(
                f"Fingerprint resume training tidak cocok pada {resume_p}: "
                f"expected={fp[:12]}, got={str(st.get('run_fingerprint_sha256'))[:12]}"
            )
        model.load_state_dict(st["model_state_dict"], strict=True)
        if isinstance(st.get("optimizer_state_dict"), Mapping):
            optimizer.load_state_dict(st["optimizer_state_dict"])
        if scaler is not None and isinstance(st.get("scaler_state_dict"), Mapping):
            scaler.load_state_dict(st["scaler_state_dict"])
        if isinstance(st.get("ema_shadow"), Mapping):
            ema.shadow = {k: v.to(dev) for k, v in st["ema_shadow"].items()}
        if isinstance(st.get("np_rng_state"), Mapping):
            rng.bit_generator.state = dict(st["np_rng_state"])
        if isinstance(st.get("torch_rng_state"), torch.Tensor):
            torch.set_rng_state(st["torch_rng_state"].cpu())
        global_step = int(st.get("global_step", 0))
        resumed_from_step = global_step
        completed_epochs = int(st.get("completed_epochs", 0))
        start_epoch = int(st.get("epoch", completed_epochs))
        start_step_in_epoch = int(st.get("step_in_epoch", 0))
        flips_total = int(st.get("flips_total", 0))

    mt_list = list(multi_t_dev_rows or [])
    mt_root = Path(multi_t_frame_root) if multi_t_frame_root is not None else patch_root

    def _load_item(r: Mapping[str, Any], root_dir: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        a = load_rgb_f01(resolve_safe_relpath(root_dir, r["rel_A"]))
        b = load_rgb_f01(resolve_safe_relpath(root_dir, r["rel_B"]))
        c = load_rgb_f01(resolve_safe_relpath(root_dir, r["rel_C"]))
        return a, b, c, resolve_row_timestep(r)

    def _snapshot_resume(ep_idx: int, step_ep: int, comp_ep: int) -> None:
        payload_res: Dict[str, Any] = {
            "run_fingerprint_sha256": fp,
            "epoch": int(ep_idx),
            "step_in_epoch": int(step_ep),
            "completed_epochs": int(comp_ep),
            "global_step": int(global_step),
            "flips_total": int(flips_total),
            "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "optimizer_state_dict": optimizer.state_dict(),
            "ema_shadow": {k: v.detach().cpu().clone() for k, v in ema.shadow.items()},
            "np_rng_state": rng.bit_generator.state,
            "torch_rng_state": torch.get_rng_state().cpu().clone(),
        }
        if scaler is not None:
            payload_res["scaler_state_dict"] = scaler.state_dict()
        _save_resume_state_atomic(resume_p, payload_res)

    last_stats: Dict[str, float] = {}
    rows_list = list(train_rows)
    total_epochs = max(1, int(epochs))
    steps_executed_this_run = 0
    max_sat_seen = 0.0
    max_bias_ac_seen = 0.0
    sat_alert_steps = 0
    bias_ac_alert_steps = 0
    save_interval = max(1, int(save_every_steps))

    for ep in range(start_epoch, total_epochs):
        if completed_epochs >= total_epochs:
            break
        if max_steps is not None and global_step >= int(max_steps):
            break
        order = np.random.default_rng(int(seed) + ep * 1009).permutation(len(rows_list))
        step_in_ep = 0
        for b_start in range(0, len(order), max(1, int(batch_size))):
            if max_steps is not None and global_step >= int(max_steps):
                break
            if ep == start_epoch and step_in_ep < start_step_in_epoch:
                step_in_ep += 1
                continue

            batch_idxs = order[b_start : b_start + max(1, int(batch_size))]
            a_list, b_list, c_list, t_list = [], [], [], []
            ref_hw: Optional[Tuple[int, int]] = None
            for bi in batch_idxs:
                if mt_list and rng.random() < float(multi_t_mix_ratio):
                    mr = mt_list[int(rng.integers(0, len(mt_list)))]
                    a, b, c, tv = _load_item(mr, mt_root)
                    if ref_hw is None:
                        sample0 = load_rgb_f01(resolve_safe_relpath(patch_root, rows_list[int(bi)]["rel_A"]))
                        ref_hw = (int(sample0.shape[0]), int(sample0.shape[1]))
                    a, b, c = _align_triplet_to_hw(a, b, c, ref_hw, rng)
                else:
                    a, b, c, tv = _load_item(rows_list[int(bi)], patch_root)
                    if ref_hw is None:
                        ref_hw = (int(a.shape[0]), int(a.shape[1]))
                    elif (int(a.shape[0]), int(a.shape[1])) != ref_hw:
                        a, b, c = _align_triplet_to_hw(a, b, c, ref_hw, rng)
                a_list.append(torch.from_numpy(a).permute(2, 0, 1))
                b_list.append(torch.from_numpy(b).permute(2, 0, 1))
                c_list.append(torch.from_numpy(c).permute(2, 0, 1))
                t_list.append(tv)

            ta = torch.stack(a_list).to(dev)
            tb = torch.stack(b_list).to(dev)
            tc = torch.stack(c_list).to(dev)
            tt = torch.tensor(t_list, dtype=torch.float32, device=dev)

            ta, tc, tt, n_fl = apply_temporal_flip_batch(ta, tc, tt, rng, prob=0.5)
            flips_total += n_fl
            h_in, w_in = int(ta.shape[2]), int(ta.shape[3])
            inp = torch.cat([ta, tc], dim=1)

            pred_base_override = None
            if frozen_baseline_model is not None:
                with torch.no_grad():
                    # 2C-1 + koreksi Claude1: WAJIB return_aux=True & ambil ["merged_base"] (murni backbone)
                    base_aux = frozen_baseline_model(inp, timestep=tt, orig_hw=(h_in, w_in), return_aux=True)
                    pred_base_override = base_aux["merged_base"]

            model.train()
            optimizer.zero_grad(set_to_none=True)
            if amp_enabled and scaler is not None:
                with torch.amp.autocast("cuda"):
                    aux = model(inp, timestep=tt, orig_hw=(h_in, w_in), return_aux=True)
                    loss, last_stats = compute_mocc_training_loss(
                        aux,
                        tb,
                        l_occ_enabled=precheck["l_occ_enabled"],
                        target_name=precheck["selected_target"],
                        target_params=precheck["selected_target_params"],
                        lambda_occ=eff_lambda_occ,
                        lambda_clean_anchor=float(lambda_clean_anchor),
                        lambda_dists=float(lambda_dists),
                        dists_fn=eff_dists_fn,
                        pred_base_override=pred_base_override,
                    )
                if not math.isfinite(float(loss.detach().item())):
                    raise RuntimeError(f"Loss non-finite pada step {global_step + 1}: {loss.detach().item()!r}")
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                aux = model(inp, timestep=tt, orig_hw=(h_in, w_in), return_aux=True)
                loss, last_stats = compute_mocc_training_loss(
                    aux,
                    tb,
                    l_occ_enabled=precheck["l_occ_enabled"],
                    target_name=precheck["selected_target"],
                    target_params=precheck["selected_target_params"],
                    lambda_occ=eff_lambda_occ,
                    lambda_clean_anchor=float(lambda_clean_anchor),
                    lambda_dists=float(lambda_dists),
                    dists_fn=eff_dists_fn,
                    pred_base_override=pred_base_override,
                )
                if not math.isfinite(float(loss.detach().item())):
                    raise RuntimeError(f"Loss non-finite pada step {global_step + 1}: {loss.detach().item()!r}")
                loss.backward()
                optimizer.step()

            ema.update(model)
            global_step += 1
            step_in_ep += 1
            steps_executed_this_run += 1

            sat_v = float(last_stats.get("saturation_frac", 0.0))
            bias_v = float(last_stats.get("bias_ac", 0.0))
            max_sat_seen = max(max_sat_seen, sat_v)
            max_bias_ac_seen = max(max_bias_ac_seen, bias_v)
            if sat_v > G1_MAX_SATURATION_FRAC:
                sat_alert_steps += 1
            if bias_v > G1_MAX_BIAS_AC:
                bias_ac_alert_steps += 1

            if (global_step % save_interval) == 0:
                _snapshot_resume(ep, step_in_ep, completed_epochs)

        # Akhir epoch: tandai selesai bila tidak terpotong max_steps di tengah epoch
        hit_max_steps = max_steps is not None and global_step >= int(max_steps)
        if not hit_max_steps:
            completed_epochs = ep + 1
            start_step_in_epoch = 0
            _snapshot_resume(ep + 1, 0, completed_epochs)
        else:
            _snapshot_resume(ep, step_in_ep, completed_epochs)
            break

    # Pastikan state resume selalu tersimpan meski 0 step baru dieksekusi
    if not resume_p.is_file():
        _snapshot_resume(completed_epochs, 0, completed_epochs)

    # Simpan checkpoint lewat kontrak 2A Rev 2 (`stage` top-level + `ema_state_dict` terpisah, `use_ema=True` saat load)
    ema_full_sd = ema.build_full_ema_state_dict(model)
    ckpt_name = f"{stage_name}_seed{int(seed)}_ema.pt"
    ckpt_path = out_p / ckpt_name
    save_anime_v2_checkpoint(
        model,
        ckpt_path,
        base_ckpt_sha256=base_sha,
        stage=stage_name,
        ema_state_dict=ema_full_sd,
        extra_meta={
            "stage": stage_name,
            "seed": int(seed),
            "global_step": int(global_step),
            "completed_epochs": int(completed_epochs),
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "ema_decay": float(ema_decay),
            "max_steps": int(max_steps) if max_steps is not None else None,
            "selected_target": precheck["selected_target"],
            "target_mode": precheck.get("target_mode", "auto"),
            "l_occ_enabled": bool(precheck["l_occ_enabled"]),
            "precheck_sha256": precheck["precheck_sha256"],
            "loss_formulation": LOSS_FORMULATION_VERSION,
            "recipe_fingerprint_sha256": recipe_fp,
            "lambda_occ": float(eff_lambda_occ),
            "lambda_clean_anchor": float(lambda_clean_anchor),
            "lambda_dists": float(lambda_dists),
            "unfreeze_last_block": bool(unfreeze_last_block),
            "run_fingerprint_sha256": fp,
            **{k: v for k, v in extra_ckpt_meta.items()},
        },
        save_full_backbone=True,
    )
    summary = {
        "stage": stage_name,
        "seed": int(seed),
        "global_step": int(global_step),
        "resumed_from_step": int(resumed_from_step),
        "steps_executed_this_run": int(steps_executed_this_run),
        "completed_epochs": int(completed_epochs),
        "n_train_rows": len(rows_list),
        "n_multi_t_rows": len(mt_list),
        "series_used": sorted({str(r["Series_Group_ID"]) for r in rows_list}),
        "base_ckpt_sha256": base_sha,
        "precheck_sha256": precheck["precheck_sha256"],
        "recipe_fingerprint_sha256": recipe_fp,
        "temporal_flips_applied": int(flips_total),
        "monitor": {
            "max_saturation_frac": max_sat_seen,
            "saturation_alert_steps": sat_alert_steps,
            "saturation_alert": bool(sat_alert_steps > 0),
            "max_bias_ac": max_bias_ac_seen,
            "bias_ac_alert_steps": bias_ac_alert_steps,
            "bias_ac_alert": bool(bias_ac_alert_steps > 0),
        },
        "last_train_stats": last_stats,
        "checkpoint_path": str(ckpt_path),
        "resume_state_path": str(resume_p),
        "run_fingerprint_sha256": fp,
    }
    _write_json_atomic(out_p / f"{stage_name}_seed{int(seed)}_summary.json", summary)
    return summary


def run_train_g2(
    *,
    train_manifest_csv: Path,
    patch_root: Path,
    precheck_decision_json: Path,
    g1_report_json: Optional[Path],
    out_dir: Path,
    data_root: Path = DEFAULT_DATA_ROOT,
    init_ckpt: Optional[Path] = None,
    baseline_ckpt: Optional[Path] = None,
    stage_a_g2_decision_json: Optional[Path] = None,
    arch_config: Optional[Mapping[str, Any]] = None,
    target_mode_override: Optional[str] = None,
    freeze_backbone: bool = True,
    unfreeze_last_block: bool = False,
    epochs: int = 2,
    max_steps: Optional[int] = None,
    batch_size: int = 4,
    lr: float = 5e-4,
    lambda_occ: float = 0.5,
    lambda_clean_anchor: float = 0.25,
    lambda_dists: float = 0.0,
    seed: int = 42,
    device: str = "cpu",
    use_amp: bool = True,
    ema_decay: float = 0.995,
    resume: bool = False,
    save_every_steps: int = 50,
    remediation_round: int = 0,
    prior_g2_decision_json: Optional[Path] = None,
    multi_t_dev_manifest_csv: Optional[Path] = None,
    multi_t_frame_root: Optional[Path] = None,
    dists_fn: Optional[Callable[[Any, Any], Any]] = None,
    allow_uninitialized_backbone_for_test: bool = False,
) -> Dict[str, Any]:
    """Latih kandidat G2 EKSKLUSIF pada 7 seri dev (`0` akses holdout/Val/Test), wajib bukti G1 lulus."""
    from model.IFNet_AnimeV2 import normalize_arch_config

    rr = _validate_remediation_round(remediation_round)
    if not unfreeze_last_block and not freeze_backbone:
        raise ValueError("Tahap A train-g2 mewajibkan freeze_backbone=True.")
    validate_output_dir(out_dir, data_root=data_root)
    precheck = load_precheck_decision(precheck_decision_json, target_mode_override=target_mode_override)
    norm_arch = normalize_arch_config(arch_config)
    eff_lambda_occ = float(lambda_occ) if precheck["l_occ_enabled"] else 0.0

    if init_ckpt is None and not allow_uninitialized_backbone_for_test:
        raise ValueError("init_ckpt wajib diberikan untuk train-g2 (base_ckpt_sha256 tidak boleh kosong).")
    base_sha = sha256_file(Path(init_ckpt)) if init_ckpt is not None and Path(init_ckpt).is_file() else ""
    if init_ckpt is not None and not Path(init_ckpt).is_file():
        raise FileNotFoundError(f"Checkpoint init_ckpt tidak ditemukan: {init_ckpt}")

    # #561 + Veren #2: hitung fingerprint pembanding G1 selalu dalam bentuk Tahap A (`unfreeze_last_block=False`)
    expected_stage_a_recipe_fp = build_recipe_fingerprint(
        base_ckpt_sha256=base_sha,
        precheck_sha256=precheck["precheck_sha256"],
        selected_target=precheck["selected_target"],
        l_occ_enabled=bool(precheck["l_occ_enabled"]),
        arch_config=norm_arch,
        lambda_occ=eff_lambda_occ,
        lambda_clean_anchor=float(lambda_clean_anchor),
        lambda_dists=float(lambda_dists),
        unfreeze_last_block=False,
    )
    g1_info = verify_g1_report_for_train_g2(
        g1_report_json,
        expected_stage_a_recipe_fp=expected_stage_a_recipe_fp,
        expected_base_sha=base_sha,
        expected_precheck_sha=precheck["precheck_sha256"],
    )

    train_manifest_sha = sha256_file(Path(train_manifest_csv))
    stage_a_g2_sha = ""
    if unfreeze_last_block:
        st_a = verify_stage_a_g2_for_stage_b(
            stage_a_g2_decision_json,
            expected_base_sha=base_sha,
            expected_precheck_sha=precheck["precheck_sha256"],
            expected_target=precheck["selected_target"],
            expected_arch_config=norm_arch,
            expected_train_manifest_sha=train_manifest_sha,
        )
        stage_a_g2_sha = st_a["stage_a_g2_sha256"]

    _, dev_rows, _ = load_and_split_train_manifest(train_manifest_csv)

    mt_dev_rows: Optional[List[Dict[str, Any]]] = None
    mt_manifest_sha = ""
    prior_g2_sha = ""
    if rr == 1:
        expected_r0_recipe = {
            "base_ckpt_sha256": base_sha,
            "precheck_sha256": precheck["precheck_sha256"],
            "selected_target": precheck["selected_target"],
            "target_mode": precheck["target_mode"],
            "l_occ_enabled": bool(precheck["l_occ_enabled"]),
            "arch_config": dict(norm_arch),
            "lambda_occ": float(eff_lambda_occ),
            "lambda_clean_anchor": float(lambda_clean_anchor),
            "lambda_dists": float(lambda_dists),
            "unfreeze_last_block": bool(unfreeze_last_block),
            "epochs": int(epochs),
            "lr": float(lr),
            "batch_size": int(batch_size),
            "ema_decay": float(ema_decay),
            "train_manifest_sha256": train_manifest_sha,
            "loss_formulation": LOSS_FORMULATION_VERSION,
        }
        prior_g2 = verify_prior_g2_for_remediation(prior_g2_decision_json, expected_recipe=expected_r0_recipe)
        prior_g2_sha = prior_g2["prior_g2_decision_sha256"]
        if multi_t_dev_manifest_csv is None:
            raise ValueError(
                "remediation_round=1 wajib menyertakan --multi-t-dev-manifest non-kosong dari 7 seri dev."
            )
    if multi_t_dev_manifest_csv is not None:
        if rr == 0:
            raise ValueError("multi_t_dev_manifest_csv hanya diizinkan pada remediation_round=1")
        mt_manifest_sha = sha256_file(Path(multi_t_dev_manifest_csv))
        raw_mt = load_manifest_csv(multi_t_dev_manifest_csv)
        mt_dev_rows = []
        has_non_midpoint = False
        for r in raw_mt:
            sg = validate_train_series_name(r.get("Series_Group_ID"))
            if sg not in LOCKED_DEV_SERIES_SET:
                raise ValueError(f"Kebocoran seri holdout pada multi_t_dev_manifest_csv: {sg!r}")
            t_val = resolve_row_timestep(r)
            if abs(t_val - 0.5) > 1e-3:
                has_non_midpoint = True
            mt_dev_rows.append(dict(r))
        if not mt_dev_rows:
            raise ValueError("multi_t_dev_manifest_csv kosong; remediation_round=1 wajib memiliki sampel multi-t dev.")
        if not has_non_midpoint:
            raise ValueError(
                "multi_t_dev_manifest_csv ditolak (#565): wajib memuat sampel multi-t dengan t != 0.5."
            )

    return _run_training_loop(
        train_rows=dev_rows,
        patch_root=patch_root,
        precheck=precheck,
        out_dir=out_dir,
        stage_name=f"train_g2_r{rr}",
        init_ckpt=init_ckpt,
        baseline_ckpt=baseline_ckpt,
        arch_config=norm_arch,
        freeze_backbone=True,
        unfreeze_last_block=unfreeze_last_block,
        epochs=epochs,
        max_steps=max_steps,
        batch_size=batch_size,
        lr=lr,
        lambda_occ=lambda_occ,
        lambda_clean_anchor=lambda_clean_anchor,
        lambda_dists=lambda_dists,
        seed=seed,
        device=device,
        use_amp=use_amp,
        ema_decay=ema_decay,
        resume=resume,
        save_every_steps=save_every_steps,
        extra_ckpt_meta={
            "remediation_round": rr,
            "split": "dev_7_series",
            "train_manifest_sha256": train_manifest_sha,
            "multi_t_manifest_sha256": mt_manifest_sha,
            "g1_report_sha256": g1_info["g1_report_sha256"],
            "stage_a_g2_sha256": stage_a_g2_sha,
            "prior_g2_decision_sha256": prior_g2_sha,
        },
        multi_t_dev_rows=mt_dev_rows,
        multi_t_frame_root=multi_t_frame_root,
        dists_fn=dists_fn,
        allow_uninitialized_backbone_for_test=allow_uninitialized_backbone_for_test,
    )


# ----------------------------------------------------------------------------- Subcommand 3: `eval-g2` (Holdout 1080p + Resume Atomik)


def _default_decode_holdout_1080p(data_root: Path, row: Mapping[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    from scripts.diag_rife_anime_anatomy import _default_decode_triplet_1080p

    return _default_decode_triplet_1080p(data_root, row)


def _decode_holdout_patch576(patch_root: Path, row: Mapping[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        load_rgb_f01(resolve_safe_relpath(patch_root, row["rel_A"])),
        load_rgb_f01(resolve_safe_relpath(patch_root, row["rel_B"])),
        load_rgb_f01(resolve_safe_relpath(patch_root, row["rel_C"])),
    )


G2_HOOK_FLAG_KEYS: Tuple[str, ...] = ("decode_hook", "lpips_hook", "multi_t_hook")


def _validate_g2_resume_provenance_obj(
    obj: Mapping[str, Any],
    *,
    label: str,
    expected_score_provenance: str,
    expected_used_test_hooks: bool,
    expected_hook_flags: Optional[Mapping[str, bool]] = None,
) -> None:
    """Fail-closed (#585/#589): validasi konsistensi score_provenance, used_test_hooks, dan hook_flags."""
    sp = str(obj.get("score_provenance") or "")
    if sp != str(expected_score_provenance):
        raise ValueError(
            f"score_provenance resume eval-g2 tidak cocok (#585/#589) pada {label}: "
            f"expected={expected_score_provenance!r}, got={obj.get('score_provenance')!r}"
        )
    uth = obj.get("used_test_hooks")
    if not isinstance(uth, bool) or uth is not expected_used_test_hooks:
        raise ValueError(
            f"used_test_hooks resume eval-g2 tidak konsisten (#589) pada {label}: "
            f"expected={expected_used_test_hooks!r}, got={uth!r}"
        )
    hf = obj.get("hook_flags")
    if not isinstance(hf, Mapping) or set(hf.keys()) != set(G2_HOOK_FLAG_KEYS):
        raise ValueError(
            f"hook_flags resume eval-g2 hilang atau tidak valid (#589) pada {label}: got={hf!r}"
        )
    norm_hf: Dict[str, bool] = {}
    for k in G2_HOOK_FLAG_KEYS:
        v = hf.get(k)
        if not isinstance(v, bool):
            raise ValueError(f"hook_flags[{k!r}] wajib bool (#589) pada {label}: got={v!r}")
        norm_hf[k] = v
    if bool(any(norm_hf.values())) is not uth:
        raise ValueError(
            f"hook_flags bertentangan dengan used_test_hooks (#589) pada {label}: "
            f"used_test_hooks={uth!r}, hook_flags={norm_hf!r}"
        )
    if expected_hook_flags is not None:
        exp_norm = {k: bool(expected_hook_flags.get(k, False)) for k in G2_HOOK_FLAG_KEYS}
        if norm_hf != exp_norm:
            raise ValueError(
                f"hook_flags resume eval-g2 tidak cocok (#589) pada {label}: "
                f"expected={exp_norm!r}, got={norm_hf!r}"
            )


def _load_g2_resume_records(
    meta_path: Path,
    jsonl_path: Path,
    expected_fp: str,
    allowed_tids: frozenset[str],
    *,
    expected_score_provenance: str = "official_runtime",
    expected_used_test_hooks: Optional[bool] = None,
    expected_hook_flags: Optional[Mapping[str, bool]] = None,
) -> Dict[str, Dict[str, Any]]:
    if not meta_path.is_file() or not jsonl_path.is_file():
        return {}
    eff_used_hooks = (
        bool(expected_used_test_hooks)
        if expected_used_test_hooks is not None
        else (str(expected_score_provenance) != "official_runtime")
    )
    eff_hook_flags = (
        {k: bool(expected_hook_flags.get(k, False)) for k in G2_HOOK_FLAG_KEYS}
        if expected_hook_flags is not None
        else ({k: False for k in G2_HOOK_FLAG_KEYS} if not eff_used_hooks else None)
    )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(meta, Mapping):
        raise ValueError(f"Format metadata resume eval-g2 tidak valid: {meta_path}")
    if meta.get("run_fingerprint_sha256") != expected_fp:
        raise ValueError(
            f"Fingerprint resume eval-g2 tidak cocok pada {meta_path}: "
            f"expected={expected_fp[:12]}, got={str(meta.get('run_fingerprint_sha256'))[:12]}"
        )
    _validate_g2_resume_provenance_obj(
        meta,
        label=str(meta_path),
        expected_score_provenance=expected_score_provenance,
        expected_used_test_hooks=eff_used_hooks,
        expected_hook_flags=eff_hook_flags,
    )
    raw_lines = [ln for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    loaded: Dict[str, Dict[str, Any]] = {}
    clean_lines: List[str] = []
    truncated_tail = False
    for idx, s in enumerate(raw_lines):
        line_no = idx + 1
        is_last = idx == (len(raw_lines) - 1)
        try:
            rec = json.loads(s)
        except json.JSONDecodeError as exc:
            if is_last:
                # Toleransi aman khusus baris ujung terpotong akibat crash saat append
                truncated_tail = True
                break
            raise ValueError(f"Baris JSONL korup #{line_no} (bukan ujung berkas) di {jsonl_path}") from exc
        if not isinstance(rec, Mapping):
            if is_last:
                truncated_tail = True
                break
            raise ValueError(f"Format record JSONL tidak valid di baris #{line_no}: {jsonl_path}")
        if rec.get("run_fingerprint_sha256") != expected_fp:
            raise ValueError(f"Fingerprint baris #{line_no} di {jsonl_path} tidak cocok dengan metadata aktif.")
        _validate_g2_resume_provenance_obj(
            rec,
            label=f"baris #{line_no} di {jsonl_path}",
            expected_score_provenance=expected_score_provenance,
            expected_used_test_hooks=eff_used_hooks,
            expected_hook_flags=eff_hook_flags,
        )
        tid = str(rec.get("triplet_id", "")).strip()
        if tid not in allowed_tids:
            raise ValueError(f"triplet_id asing pada resume {jsonl_path} baris #{line_no}: {tid!r}")
        if tid in loaded:
            raise ValueError(f"Duplikat triplet_id pada resume {jsonl_path} baris #{line_no}: {tid!r}")
        loaded[tid] = dict(rec)
        clean_lines.append(s)

    if truncated_tail:
        _write_text_atomic(jsonl_path, ("\n".join(clean_lines) + "\n") if clean_lines else "")
    return loaded


def clip_clustered_ratio_bootstrap_strict(
    records: Sequence[Mapping[str, Any]],
    *,
    num_key: str,
    den_key: str,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    min_valid_replicates: int = G2_MIN_VALID_BOOTSTRAP_REPLICATES,
) -> Dict[str, Any]:
    """
    Bootstrap klaster per `clip_id` ketat (kunci Codex #518-#521):
      - Tolak `n_bootstrap <= 0` (`bootstrap_valid=False`, `n_valid_replicates=0`).
      - Tangani klaster dengan `den == 0` tanpa pembagian nol.
      - Wajib `n_valid_replicates >= min_valid_replicates` (default `1.000`) & `tot_den > 0`.
    """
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
    n_boot_req = int(n_bootstrap)

    if n_clusters == 0 or tot_den <= 0.0 or n_boot_req <= 0:
        return {
            "point": float(point),
            "ci_lo": float("nan"),
            "ci_hi": float("nan"),
            "n_clusters": n_clusters,
            "n_bootstrap_requested": n_boot_req,
            "n_valid_replicates": 0,
            "bootstrap_valid": False,
        }

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n_clusters, size=(n_boot_req, n_clusters))
    b_num = nums[idx].sum(axis=1)
    b_den = dens[idx].sum(axis=1)
    valid = b_den > 0.0
    n_valid = int(np.sum(valid))
    if n_valid == 0:
        return {
            "point": float(point),
            "ci_lo": float("nan"),
            "ci_hi": float("nan"),
            "n_clusters": n_clusters,
            "n_bootstrap_requested": n_boot_req,
            "n_valid_replicates": 0,
            "bootstrap_valid": False,
        }

    ratios = b_num[valid] / b_den[valid]
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    boot_ok = bool(
        n_valid >= int(min_valid_replicates)
        and math.isfinite(float(lo))
        and math.isfinite(float(hi))
    )
    return {
        "point": float(point),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "n_clusters": n_clusters,
        "n_bootstrap_requested": n_boot_req,
        "n_valid_replicates": n_valid,
        "bootstrap_valid": boot_ok,
    }


def _classify_multi_t_bucket(sample: Mapping[str, Any]) -> str:
    """#562/#568/#576: baca kunci resmi 1C `sample['multi_t_bucket']`; tolak label hilang atau asing."""
    raw = sample.get("multi_t_bucket")
    if raw is None or not isinstance(raw, str) or not raw.strip():
        raise ValueError(
            f"Sampel multi-t kehilangan kunci resmi 'multi_t_bucket' dari 1C (diterima: {raw!r}); "
            "tidak boleh menebak bucket dari t_pts."
        )
    bkt = raw.strip()
    if bkt not in MULTI_T_BUCKETS:
        raise ValueError(
            f"Label multi_t_bucket asing: {bkt!r}; hanya diizinkan {list(MULTI_T_BUCKETS)}."
        )
    return bkt


def summarize_multi_t_matrix(
    cell_deltas: Mapping[str, Mapping[str, Sequence[float]]],
    *,
    required_series: Sequence[str] = LOCKED_HOLDOUT_SERIES,
    required_buckets: Sequence[str] = MULTI_T_BUCKETS,
    max_degrade: float = G2_MAX_MULTI_T_LPIPS_DEGRADE,
) -> Dict[str, Any]:
    """
    Ringkas matriks multi-t per `seri x bucket` (`3x`, `4x_midpoint`, `4x_non_midpoint`).
    Sel kosong (`0` sampel) wajib bernilai `None` (`nan`) dan menandai `complete_3x3=False`.
    """
    matrix: Dict[str, Dict[str, Dict[str, Any]]] = {}
    all_vals: List[float] = []
    all_passed = True
    complete_3x3 = True
    failed_cells: List[str] = []
    empty_cells: List[str] = []

    for ser in required_series:
        matrix[ser] = {}
        ser_map = cell_deltas.get(ser, {}) if isinstance(cell_deltas, Mapping) else {}
        for bkt in required_buckets:
            raw_vals = list(ser_map.get(bkt) or [])
            vals: List[float] = []
            n_non_finite = 0
            for v in raw_vals:
                if isinstance(v, bool) or v is None:
                    n_non_finite += 1
                    continue
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    n_non_finite += 1
                    continue
                if not math.isfinite(fv):
                    n_non_finite += 1
                else:
                    vals.append(fv)
            n_s = len(vals)
            if n_non_finite > 0:
                # #598: nilai non-finite (NaN/Inf) menggagalkan kelengkapan sel (G2_INCOMPLETE_MULTI_T), bukan disaring diam-diam
                mean_d = float("nan")
                cell_ok = False
                complete_3x3 = False
                empty_cells.append(f"{ser}:{bkt}:non_finite={n_non_finite}")
                failed_cells.append(f"{ser}:{bkt}:non_finite={n_non_finite}")
            elif n_s == 0:
                mean_d = float("nan")
                cell_ok = False
                complete_3x3 = False
                empty_cells.append(f"{ser}:{bkt}")
                failed_cells.append(f"{ser}:{bkt}:empty")
            else:
                mean_d = float(np.mean(vals))
                all_vals.extend(vals)
                cell_ok = bool(math.isfinite(mean_d) and mean_d <= float(max_degrade))
                if not cell_ok:
                    failed_cells.append(f"{ser}:{bkt}:degrade={mean_d:.6f}")
            if not cell_ok:
                all_passed = False
            matrix[ser][bkt] = {
                "n_samples": n_s,
                "n_non_finite": n_non_finite,
                "delta_lpips": None if not math.isfinite(mean_d) else mean_d,
                "passed": cell_ok,
            }

    global_mean = float(np.mean(all_vals)) if all_vals else float("nan")
    return {
        "matrix": matrix,
        "complete_3x3": complete_3x3,
        "empty_cells": empty_cells,
        "n_total_samples": len(all_vals),
        "global_delta_lpips": None if not math.isfinite(global_mean) else global_mean,
        "all_cells_passed": all_passed,
        "failed_cells": failed_cells,
    }


def _validate_multi_t_3x3_report(mt_report: Any) -> Tuple[bool, bool, List[str]]:
    """
    Validasi ulang matriks 3x3 seri x bucket di `evaluate_g2_decision` (#564):
    Kembalikan `(is_complete_3x3, all_cells_passed, issues)`.
    """
    if not isinstance(mt_report, Mapping):
        return False, False, ["multi_t_report_missing_or_scalar"]
    matrix = mt_report.get("matrix")
    if not isinstance(matrix, Mapping):
        return False, False, ["multi_t_matrix_missing"]
    issues: List[str] = []
    complete = True
    all_passed = True
    for ser in LOCKED_HOLDOUT_SERIES:
        s_map = matrix.get(ser)
        if not isinstance(s_map, Mapping):
            complete = False
            all_passed = False
            issues.append(f"missing_series:{ser}")
            continue
        for bkt in MULTI_T_BUCKETS:
            cell = s_map.get(bkt)
            if not isinstance(cell, Mapping):
                complete = False
                all_passed = False
                issues.append(f"missing_cell:{ser}:{bkt}")
                continue
            n_s = cell.get("n_samples")
            d_raw = cell.get("delta_lpips")
            if not _is_strict_int(n_s) or n_s <= 0 or d_raw is None:
                complete = False
                all_passed = False
                issues.append(f"empty_cell:{ser}:{bkt}")
                continue
            d_val = float(d_raw)
            if not math.isfinite(d_val):
                complete = False
                all_passed = False
                issues.append(f"non_finite_cell:{ser}:{bkt}")
                continue
            if d_val > G2_MAX_MULTI_T_LPIPS_DEGRADE:
                all_passed = False
                issues.append(f"regression_cell:{ser}:{bkt}:{d_val:.6f}")
    return complete, (complete and all_passed), issues


def _extract_ckpt_meta_for_g2(ckpt_path: Path) -> Dict[str, Any]:
    import torch

    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    if not isinstance(raw, Mapping):
        raise ValueError(f"Format checkpoint tidak valid: {ckpt_path}")
    em = raw.get("extra_meta") if isinstance(raw.get("extra_meta"), Mapping) else {}
    return {
        "stage": str(raw.get("stage") or em.get("stage") or ""),
        "split": str(em.get("split") or ""),
        "seed": em.get("seed"),
        "remediation_round": em.get("remediation_round"),
        "base_ckpt_sha256": str(raw.get("base_ckpt_sha256") or ""),
        "loss_formulation": str(em.get("loss_formulation") or ""),
        "precheck_sha256": str(em.get("precheck_sha256") or ""),
        "selected_target": str(em.get("selected_target") or ""),
        "target_mode": str(em.get("target_mode") or "auto"),
        "l_occ_enabled": em.get("l_occ_enabled"),
        "arch_config": dict(raw.get("arch_config") or {}),
        "lambda_occ": em.get("lambda_occ"),
        "lambda_clean_anchor": em.get("lambda_clean_anchor"),
        "lambda_dists": em.get("lambda_dists"),
        "unfreeze_last_block": bool(em.get("unfreeze_last_block", False)),
        "epochs": em.get("epochs"),
        "batch_size": em.get("batch_size"),
        "lr": em.get("lr"),
        "ema_decay": em.get("ema_decay"),
        "max_steps": em.get("max_steps"),
        "global_step": em.get("global_step"),
        "train_manifest_sha256": str(em.get("train_manifest_sha256") or ""),
        "multi_t_manifest_sha256": str(em.get("multi_t_manifest_sha256") or ""),
        "prior_g2_decision_sha256": str(em.get("prior_g2_decision_sha256") or ""),
        "recipe_fingerprint_sha256": str(em.get("recipe_fingerprint_sha256") or ""),
    }


def evaluate_g2_decision(
    seed_results: Sequence[Mapping[str, Any]],
    *,
    source_mode: str,
    remediation_round: int = 0,
    allow_non_1080p_for_test: bool = False,
    max_holdout_triplets: Optional[int] = None,
    baseline_ckpt_sha256: Optional[str] = None,
    actual_train_manifest_sha256: Optional[str] = None,
    prior_g2_decision_json: Optional[Path] = None,
    used_test_hooks: bool = False,
    manifest_identity_verified: bool = True,
) -> Dict[str, Any]:
    """
    Hitung keputusan gerbang efektivitas mengikat G2 Rev 4 (anti false-pass ketat):
      - `#585`: ikat `used_test_hooks` & `score_provenance` (`official_runtime` vs `injected_test_hook`).
      - `#587`: hapus fail-open SHA kosong; wajib `train_manifest_sha256` non-kosong pada semua seed;
        khusus ronde 1, wajib `prior_g2_decision_sha256` & `multi_t_manifest_sha256` non-kosong,
        cocok antar-seed, dan terverifikasi terhadap keputusan ronde 0 `REMEDIATE_MULTI_T_ONCE`.
      - `#588`: wajib `actual_train_manifest_sha256` non-kosong dan cocok persis dengan
        `ckpt_meta['train_manifest_sha256']` pada setiap checkpoint.
    """
    rr = _validate_remediation_round(remediation_round)
    ineligible_reasons: List[str] = []
    any_mt_incomplete = False
    score_provenance = "injected_test_hook" if used_test_hooks else "official_runtime"

    if str(source_mode) != "full1080p":
        ineligible_reasons.append(f"source_mode_not_full1080p:{source_mode}")
    if allow_non_1080p_for_test:
        ineligible_reasons.append("allow_non_1080p_for_test_enabled")
    if used_test_hooks:
        ineligible_reasons.append("test_injection_hooks_used")
    if not _is_strict_true(manifest_identity_verified):
        ineligible_reasons.append("holdout_manifest_identity_unverified")
    if max_holdout_triplets is not None:
        ineligible_reasons.append(f"holdout_truncated_max_triplets:{max_holdout_triplets}")
    if len(seed_results) < G2_MIN_REQUIRED_SEEDS:
        ineligible_reasons.append(f"insufficient_seeds:{len(seed_results)}<{G2_MIN_REQUIRED_SEEDS}")
    bl_sha_norm = str(baseline_ckpt_sha256 or "").strip()
    if not bl_sha_norm:
        ineligible_reasons.append("missing_baseline_ckpt_sha256_verification")
    actual_man_sha = str(actual_train_manifest_sha256 or "").strip()
    if not actual_man_sha:
        ineligible_reasons.append("missing_actual_train_manifest_sha256")

    ckpt_shas: List[str] = []
    seed_ids: List[Any] = []
    ref_recipe: Optional[Dict[str, Any]] = None
    ref_global_step: Optional[int] = None
    ref_prior_g2_sha: Optional[str] = None

    evaluated_seeds: List[Dict[str, Any]] = []
    for idx, sr in enumerate(seed_results):
        res_list = list(sr.get("eval_resolution") or [])
        if res_list != ["1080x1920"]:
            ineligible_reasons.append(f"seed{idx}_non_1080p_resolution:{res_list}")
        n_tr = sr.get("n_triplets")
        n_cl = sr.get("n_clips")
        if not _is_strict_int(n_tr) or n_tr != OFFICIAL_HOLDOUT_TRIPLETS:
            ineligible_reasons.append(f"seed{idx}_incomplete_triplets:{n_tr}!={OFFICIAL_HOLDOUT_TRIPLETS}")
        if not _is_strict_int(n_cl) or n_cl != OFFICIAL_HOLDOUT_CLIPS:
            ineligible_reasons.append(f"seed{idx}_incomplete_clips:{n_cl}!={OFFICIAL_HOLDOUT_CLIPS}")
        by_ser = sr.get("by_series")
        if not isinstance(by_ser, Mapping) or set(by_ser.keys()) != LOCKED_HOLDOUT_SERIES_SET:
            ineligible_reasons.append(f"seed{idx}_incomplete_holdout_series")
        elif any(int((by_ser[s] or {}).get("n_triplets", 0)) <= 0 for s in LOCKED_HOLDOUT_SERIES_SET):
            ineligible_reasons.append(f"seed{idx}_empty_holdout_series")

        n_rep = sr.get("n_valid_bootstrap_replicates")
        boot_ok = bool(
            _is_strict_true(sr.get("bootstrap_valid"))
            and _is_strict_int(n_rep)
            and n_rep >= G2_MIN_VALID_BOOTSTRAP_REPLICATES
        )
        if not boot_ok:
            ineligible_reasons.append(f"seed{idx}_invalid_bootstrap:replicates={n_rep!r}")

        mt_complete, mt_all_passed, mt_issues = _validate_multi_t_3x3_report(sr.get("multi_t_by_series_bucket"))
        if not mt_complete:
            any_mt_incomplete = True
            ineligible_reasons.append(f"seed{idx}_incomplete_multi_t_3x3:{','.join(mt_issues[:3])}")

        c_sha = str(sr.get("ckpt_sha256") or "")
        if not c_sha:
            ineligible_reasons.append(f"seed{idx}_missing_ckpt_sha256")
        else:
            ckpt_shas.append(c_sha)

        meta = sr.get("ckpt_meta") if isinstance(sr.get("ckpt_meta"), Mapping) else {}
        s_val = meta.get("seed")
        if s_val is None:
            ineligible_reasons.append(f"seed{idx}_missing_ckpt_seed_meta")
        else:
            seed_ids.append(s_val)

        # #587: tolak eksplisit bila baseline_ckpt_sha256 atau base_ckpt_sha256 kosong/tidak cocok (tanpa fail-open)
        b_sha = str(meta.get("base_ckpt_sha256") or "").strip()
        if not b_sha:
            ineligible_reasons.append(f"seed{idx}_empty_base_ckpt_sha256")
        if not bl_sha_norm or not b_sha or bl_sha_norm != b_sha:
            ineligible_reasons.append(f"seed{idx}_baseline_ckpt_sha_mismatch")

        # #587/#588: train_manifest_sha256 wajib non-kosong dan cocok dengan manifest aktual eval-g2
        ckpt_man_sha = str(meta.get("train_manifest_sha256") or "").strip()
        if not ckpt_man_sha:
            ineligible_reasons.append(f"seed{idx}_empty_train_manifest_sha256")
        if actual_man_sha and ckpt_man_sha != actual_man_sha:
            ineligible_reasons.append(f"seed{idx}_train_manifest_sha_mismatch_with_eval")

        # #587: khusus remediation_round==1, prior_g2_decision_sha256 & multi_t_manifest_sha256 wajib non-kosong & cocok
        ckpt_mt_sha = str(meta.get("multi_t_manifest_sha256") or "").strip()
        ckpt_prior_sha = str(meta.get("prior_g2_decision_sha256") or "").strip()
        if rr == 1:
            if not ckpt_mt_sha:
                ineligible_reasons.append(f"seed{idx}_r1_empty_multi_t_manifest_sha256")
            if not ckpt_prior_sha:
                ineligible_reasons.append(f"seed{idx}_r1_empty_prior_g2_decision_sha256")
            if ref_prior_g2_sha is None and ckpt_prior_sha:
                ref_prior_g2_sha = ckpt_prior_sha
            elif ckpt_prior_sha and ref_prior_g2_sha is not None and ckpt_prior_sha != ref_prior_g2_sha:
                ineligible_reasons.append(f"seed{idx}_r1_prior_g2_decision_sha_mismatch_across_seeds")

        if str(meta.get("split") or "") != "dev_7_series":
            ineligible_reasons.append(f"seed{idx}_invalid_ckpt_split:{meta.get('split')!r}")
        if not _is_strict_int(meta.get("remediation_round")) or meta.get("remediation_round") != rr:
            ineligible_reasons.append(
                f"seed{idx}_remediation_round_mismatch:{meta.get('remediation_round')!r}!={rr}"
            )
        expected_stage = f"train_g2_r{rr}"
        if str(meta.get("stage") or "") != expected_stage:
            ineligible_reasons.append(f"seed{idx}_stage_mismatch:{meta.get('stage')!r}!={expected_stage!r}")
        if meta.get("max_steps") is not None:
            ineligible_reasons.append(f"seed{idx}_max_steps_set_non_official:{meta.get('max_steps')!r}")

        cur_gstep = meta.get("global_step")
        if ref_global_step is None and _is_strict_int(cur_gstep):
            ref_global_step = int(cur_gstep)
        elif not _is_strict_int(cur_gstep) or (ref_global_step is not None and int(cur_gstep) != ref_global_step):
            ineligible_reasons.append(
                f"seed{idx}_global_step_mismatch_across_seeds:{cur_gstep!r}!={ref_global_step!r}"
            )

        ckpt_loss_form = str(meta.get("loss_formulation") or "")
        if ckpt_loss_form != LOSS_FORMULATION_VERSION:
            ineligible_reasons.append(f"seed{idx}_loss_formulation_mismatch:{ckpt_loss_form or 'missing'}")

        cur_recipe = {
            "base_ckpt_sha256": b_sha,
            "precheck_sha256": str(meta.get("precheck_sha256") or ""),
            "selected_target": str(meta.get("selected_target") or ""),
            "target_mode": str(meta.get("target_mode") or "auto"),
            "l_occ_enabled": meta.get("l_occ_enabled"),
            "arch_config": dict(meta.get("arch_config") or {}),
            "lambda_occ": meta.get("lambda_occ"),
            "lambda_clean_anchor": meta.get("lambda_clean_anchor"),
            "lambda_dists": meta.get("lambda_dists"),
            "unfreeze_last_block": bool(meta.get("unfreeze_last_block", False)),
            "epochs": meta.get("epochs"),
            "batch_size": meta.get("batch_size"),
            "lr": meta.get("lr"),
            "ema_decay": meta.get("ema_decay"),
            "train_manifest_sha256": ckpt_man_sha,
            "loss_formulation": ckpt_loss_form,
            "multi_t_manifest_sha256": ckpt_mt_sha,
            "prior_g2_decision_sha256": ckpt_prior_sha if rr == 1 else "",
            "remediation_round": rr,
        }
        if ref_recipe is None:
            ref_recipe = cur_recipe
        elif cur_recipe != ref_recipe:
            ineligible_reasons.append(f"seed{idx}_recipe_mismatch_across_seeds")

        rec_pct = float(sr["recovery_pct"])
        ci_lo = float(sr["ci95_lo_pct"]) if sr.get("ci95_lo_pct") is not None else float("nan")
        d_clean = float(sr["delta_lpips_clean"])
        t05_ok = bool(
            boot_ok
            and math.isfinite(rec_pct)
            and math.isfinite(ci_lo)
            and math.isfinite(d_clean)
            and rec_pct >= G2_MIN_RECOVERY_PCT
            and ci_lo > G2_MIN_CI95_LO_PCT
            and d_clean <= G2_MAX_CLEAN_LPIPS_DEGRADE
        )
        evaluated_seeds.append(
            {
                **dict(sr),
                "t05_passed": t05_ok,
                "multi_t_complete_3x3": mt_complete,
                "multi_t_passed": mt_all_passed,
                "passed": False,
            }
        )

    # #587/#591/M2: verifikasi penuh berkas keputusan G2 ronde 0 + 16 kunci resep inti bila remediation_round == 1
    if rr == 1:
        if prior_g2_decision_json is None:
            ineligible_reasons.append("r1_missing_prior_g2_decision_json")
        else:
            try:
                p_info = verify_prior_g2_for_remediation(
                    Path(prior_g2_decision_json),
                    expected_recipe=ref_recipe,
                    expected_base_sha=bl_sha_norm or None,
                    expected_train_manifest_sha=actual_man_sha or None,
                )
                if ref_prior_g2_sha and p_info["prior_g2_decision_sha256"] != ref_prior_g2_sha:
                    ineligible_reasons.append("r1_prior_g2_decision_sha_mismatch_with_ckpts")
            except Exception as exc:
                ineligible_reasons.append(f"r1_invalid_prior_g2_decision:{type(exc).__name__}")

    if len(set(ckpt_shas)) < G2_MIN_REQUIRED_SEEDS:
        ineligible_reasons.append(f"duplicate_or_insufficient_unique_ckpts:{len(set(ckpt_shas))}")
    if len(set(seed_ids)) < G2_MIN_REQUIRED_SEEDS:
        ineligible_reasons.append(f"duplicate_or_insufficient_unique_seeds:{len(set(seed_ids))}")

    decision_eligible = len(ineligible_reasons) == 0
    for s in evaluated_seeds:
        s["passed"] = bool(decision_eligible and s["t05_passed"] and s["multi_t_passed"])

    enough_seeds = len(evaluated_seeds) >= G2_MIN_REQUIRED_SEEDS
    all_t05_ok = enough_seeds and all(s["t05_passed"] for s in evaluated_seeds)
    all_mt_ok = enough_seeds and all(s["multi_t_passed"] for s in evaluated_seeds)
    pass_g2 = bool(decision_eligible and all_t05_ok and all_mt_ok)

    if not decision_eligible:
        if any_mt_incomplete and str(source_mode) == "full1080p":
            status = "G2_INCOMPLETE_MULTI_T"
            decision = "G2_INCOMPLETE_MULTI_T"
        else:
            status = "NON_OFFICIAL_G2_MODE"
            decision = "NON_OFFICIAL_G2_MODE"
    elif pass_g2:
        status = "PASSED"
        decision = "PROCEED_TRAIN_FULL_AND_G3"
    elif all_t05_ok and (not all_mt_ok) and rr == 0:
        status = "MULTI_T_REGRESSION_REMEDIATION_ALLOWED_ONCE"
        decision = "REMEDIATE_MULTI_T_ONCE"
    else:
        status = "FAILED"
        decision = "STOP_MASK_ONLY_PATH"

    return {
        "schema_version": G2_SCHEMA_VERSION,
        "source_mode": str(source_mode),
        "used_test_hooks": bool(used_test_hooks),
        "score_provenance": score_provenance,
        "decision_eligible": decision_eligible,
        "ineligible_reasons": ineligible_reasons,
        "remediation_round": rr,
        "max_remediation_rounds": MAX_REMEDIATION_ROUNDS,
        "n_seeds_evaluated": len(evaluated_seeds),
        "n_unique_ckpts": len(set(ckpt_shas)),
        "n_unique_seeds": len(set(seed_ids)),
        "min_required_seeds": G2_MIN_REQUIRED_SEEDS,
        "baseline_ckpt_sha256": bl_sha_norm or None,
        "train_manifest_sha256": actual_man_sha or None,
        "g2_global_step": ref_global_step,
        "recipe_summary": ref_recipe,
        "thresholds": {
            "min_recovery_pct": G2_MIN_RECOVERY_PCT,
            "min_ci95_lo_pct": G2_MIN_CI95_LO_PCT,
            "max_clean_lpips_degrade": G2_MAX_CLEAN_LPIPS_DEGRADE,
            "max_multi_t_lpips_degrade": G2_MAX_MULTI_T_LPIPS_DEGRADE,
            "min_valid_bootstrap_replicates": G2_MIN_VALID_BOOTSTRAP_REPLICATES,
        },
        "pass_g2": pass_g2,
        "status": status,
        "decision": decision,
        "seeds": evaluated_seeds,
    }


def _verify_holdout_identity_against_locked_manifest(
    train_manifest_csv: Path,
    data_root: Path,
) -> bool:
    """#566/#597: cocokkan SHA-256 berkas manifest terhadap manifest Train terkunci di `data_root`."""
    locked_p = Path(data_root) / DEFAULT_TRAIN_MANIFEST_REL
    actual_p = Path(train_manifest_csv)
    if not locked_p.is_file() or not actual_p.is_file():
        return False
    return sha256_file(actual_p) == sha256_file(locked_p)


def run_eval_g2(
    *,
    train_manifest_csv: Path,
    seed_ckpts: Sequence[Path],
    out_dir: Path,
    data_root: Path = DEFAULT_DATA_ROOT,
    patch_root: Optional[Path] = None,
    baseline_ckpt: Optional[Path] = None,
    prior_g2_decision_json: Optional[Path] = None,
    source_mode: str = "full1080p",
    remediation_round: int = 0,
    device: str = "cpu",
    resume: bool = False,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_B,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    multi_t_clips_per_series: int = DEFAULT_MULTI_T_CLIPS_PER_SERIES,
    multi_t_max_frames: int = DEFAULT_MULTI_T_MAX_FRAMES,
    max_holdout_triplets: Optional[int] = None,
    allow_non_1080p_for_test: bool = False,
    decode_fn: Optional[Callable[[Path, Mapping[str, Any]], Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    lpips_spatial_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    multi_t_eval_fn: Optional[Callable[[Any, Sequence[Mapping[str, Any]]], Any]] = None,
) -> Dict[str, Any]:
    """
    Evaluasi gerbang efektivitas mengikat G2 Rev 3 pada seluruh `1.108` triplet / `429` klip unik
    dari 3 seri holdout (`GOD_OF_HIGH_SCHOOL`, `FATE_GROUP`, `VIVY`).
    """
    import torch
    from model.IFNet_AnimeV2 import load_anime_v2_checkpoint

    rr = _validate_remediation_round(remediation_round)
    if source_mode not in {"full1080p", "patch576"}:
        raise ValueError(f"source_mode harus 'full1080p' atau 'patch576', diterima: {source_mode!r}")
    if not seed_ckpts:
        raise ValueError("seed_ckpts kosong untuk eval-g2")

    validate_output_dir(out_dir, data_root=data_root)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    _, _, holdout_rows = load_and_split_train_manifest(train_manifest_csv)
    if max_holdout_triplets is not None and int(max_holdout_triplets) > 0:
        holdout_rows = holdout_rows[: int(max_holdout_triplets)]
    allowed_tids = frozenset(str(r["triplet_id"]) for r in holdout_rows)
    manifest_sha = sha256_file(train_manifest_csv)
    manifest_id_ok = _verify_holdout_identity_against_locked_manifest(train_manifest_csv, data_root)
    hook_flags = {
        "decode_hook": decode_fn is not None,
        "lpips_hook": lpips_spatial_fn is not None,
        "multi_t_hook": multi_t_eval_fn is not None,
    }
    used_test_hooks = bool(any(hook_flags.values()))
    score_provenance = "injected_test_hook" if used_test_hooks else "official_runtime"

    if decode_fn is not None:
        eff_decode = decode_fn
    elif source_mode == "full1080p":
        eff_decode = _default_decode_holdout_1080p
    else:
        p_root = Path(patch_root) if patch_root is not None else Path(train_manifest_csv).parent
        eff_decode = lambda _dr, r: _decode_holdout_patch576(p_root, r)

    scorer = lpips_spatial_fn if lpips_spatial_fn is not None else _build_default_lpips_spatial_fn(device)
    dev = torch.device(device)

    baseline_model: Optional[Any] = None
    baseline_sha: Optional[str] = None
    if baseline_ckpt is not None:
        baseline_model, baseline_sha = _build_frozen_baseline_model(Path(baseline_ckpt), device=device)

    seed_summaries: List[Dict[str, Any]] = []
    for s_idx, ckpt_raw in enumerate(seed_ckpts):
        ckpt_p = Path(ckpt_raw)
        ckpt_sha = sha256_file(ckpt_p)
        ckpt_meta = _extract_ckpt_meta_for_g2(ckpt_p)
        model = load_anime_v2_checkpoint(ckpt_p, device=dev, freeze_backbone=True, use_ema=True).eval()

        run_fp = _build_train_run_fingerprint(
            {
                "stage": "eval_g2",
                "manifest_sha256": manifest_sha,
                "ckpt_sha256": ckpt_sha,
                "baseline_sha256": baseline_sha or "",
                "source_mode": source_mode,
                "remediation_round": rr,
                "n_holdout": len(holdout_rows),
                "used_test_hooks": used_test_hooks,
                "score_provenance": score_provenance,
                "hook_flags": hook_flags,
            }
        )
        meta_p = out_p / f"g2_eval_s{s_idx}_progress.meta.json"
        jsonl_p = out_p / f"g2_eval_s{s_idx}_progress.jsonl"

        if resume and meta_p.is_file() and jsonl_p.is_file():
            done_map = _load_g2_resume_records(
                meta_p,
                jsonl_p,
                run_fp,
                allowed_tids,
                expected_score_provenance=score_provenance,
                expected_used_test_hooks=used_test_hooks,
                expected_hook_flags=hook_flags,
            )
        else:
            _write_text_atomic(jsonl_p, "")
            _write_json_atomic(
                meta_p,
                {
                    "run_fingerprint_sha256": run_fp,
                    "ckpt_path": str(ckpt_p),
                    "ckpt_sha256": ckpt_sha,
                    "baseline_sha256": baseline_sha or "",
                    "source_mode": source_mode,
                    "remediation_round": rr,
                    "n_holdout": len(holdout_rows),
                    "used_test_hooks": used_test_hooks,
                    "score_provenance": score_provenance,
                    "hook_flags": hook_flags,
                },
            )
            done_map = {}

        eval_resolutions: set[str] = set()
        with torch.inference_mode():
            for r in holdout_rows:
                tid = str(r["triplet_id"])
                if tid in done_map:
                    rec_cached = done_map[tid]
                    eval_resolutions.add(f"{rec_cached['frame_h']}x{rec_cached['frame_w']}")
                    continue

                img_a, img_b, img_c = eff_decode(data_root, r)
                h_in, w_in = int(img_b.shape[0]), int(img_b.shape[1])
                if source_mode == "full1080p" and not allow_non_1080p_for_test and (h_in != 1080 or w_in != 1920):
                    raise ValueError(
                        f"eval-g2 mode resmi full1080p mewajibkan resolusi 1080x1920; "
                        f"diterima {h_in}x{w_in} pada triplet {tid!r}."
                    )
                eval_resolutions.add(f"{h_in}x{w_in}")

                ta = torch.from_numpy(np.ascontiguousarray(img_a, dtype=np.float32)).permute(2, 0, 1).unsqueeze(0).to(dev)
                tc = torch.from_numpy(np.ascontiguousarray(img_c, dtype=np.float32)).permute(2, 0, 1).unsqueeze(0).to(dev)
                tt = torch.tensor([resolve_row_timestep(r)], dtype=torch.float32, device=dev)
                inp = torch.cat([ta, tc], dim=1)
                aux = model(inp, timestep=tt, orig_hw=(h_in, w_in), return_aux=True)

                if baseline_model is not None:
                    # 2C-1 + koreksi Claude1: WAJIB return_aux=True & ambil ["merged_base"]
                    base_aux = baseline_model(inp, timestep=tt, orig_hw=(h_in, w_in), return_aux=True)
                    pred_base_np = base_aux["merged_base"][0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
                else:
                    pred_base_np = aux["merged_base"][0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
                pred_cand_np = aux["merged"][0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
                m = _evaluate_pair_metrics_1a(pred_base_np, pred_cand_np, img_b, scorer)
                rec = {
                    "run_fingerprint_sha256": run_fp,
                    "score_provenance": score_provenance,
                    "used_test_hooks": used_test_hooks,
                    "hook_flags": dict(hook_flags),
                    "triplet_id": tid,
                    "clip_id": str(r["clip_id"]),
                    "Series_Group_ID": str(r["Series_Group_ID"]),
                    "frame_h": h_in,
                    "frame_w": w_in,
                    **m,
                }
                _append_jsonl_line(jsonl_p, rec)
                done_map[tid] = rec

        all_recs = [done_map[str(r["triplet_id"])] for r in holdout_rows]
        boot = clip_clustered_ratio_bootstrap_strict(
            all_recs,
            num_key="n_recovered",
            den_key="n_damaged",
            n_bootstrap=int(n_bootstrap),
            seed=int(bootstrap_seed) + s_idx,
        )
        tot_clean = sum(int(x["n_clean"]) for x in all_recs)
        delta_clean = (
            (sum(float(x["cand_clean_lpips_sum"]) for x in all_recs) - sum(float(x["base_clean_lpips_sum"]) for x in all_recs))
            / max(tot_clean, 1)
            if tot_clean > 0
            else 0.0
        )

        by_series: Dict[str, Dict[str, Any]] = {}
        for ser in LOCKED_HOLDOUT_SERIES:
            s_recs = [x for x in all_recs if x["Series_Group_ID"] == ser]
            if not s_recs:
                by_series[ser] = {"n_triplets": 0, "n_clips": 0, "recovery_pct": 0.0, "delta_lpips_clean": 0.0}
                continue
            s_dmg = sum(int(x["n_damaged"]) for x in s_recs)
            s_rec = sum(int(x["n_recovered"]) for x in s_recs)
            s_cln = sum(int(x["n_clean"]) for x in s_recs)
            s_dc = (
                (sum(float(x["cand_clean_lpips_sum"]) for x in s_recs) - sum(float(x["base_clean_lpips_sum"]) for x in s_recs))
                / max(s_cln, 1)
                if s_cln > 0
                else 0.0
            )
            by_series[ser] = {
                "n_triplets": len(s_recs),
                "n_clips": len({x["clip_id"] for x in s_recs}),
                "n_damaged": s_dmg,
                "n_recovered": s_rec,
                "recovery_pct": (100.0 * s_rec / s_dmg) if s_dmg > 0 else 0.0,
                "delta_lpips_clean": s_dc,
            }

        if multi_t_eval_fn is not None:
            mt_raw = multi_t_eval_fn(model, holdout_rows)
            if isinstance(mt_raw, Mapping) and "matrix" in mt_raw:
                mt_report = dict(mt_raw)
                delta_mt = mt_report.get("global_delta_lpips")
            else:
                v_mt = float(mt_raw)
                mt_report = {
                    "matrix": {},
                    "complete_3x3": False,
                    "n_total_samples": 1 if math.isfinite(v_mt) else 0,
                    "global_delta_lpips": None if not math.isfinite(v_mt) else v_mt,
                    "all_cells_passed": False,
                    "failed_cells": ["scalar_multi_t_non_official"],
                }
                delta_mt = mt_report["global_delta_lpips"]
        else:
            mt_report = _eval_holdout_multi_t_matrix(
                model,
                holdout_rows,
                data_root,
                scorer,
                device=device,
                baseline_model=baseline_model,
                clips_per_series=int(multi_t_clips_per_series),
                max_frames=int(multi_t_max_frames),
            )
            delta_mt = mt_report["global_delta_lpips"]

        ci_lo_val = float(boot["ci_lo"]) * 100.0 if math.isfinite(float(boot["ci_lo"])) else None
        ci_hi_val = float(boot["ci_hi"]) * 100.0 if math.isfinite(float(boot["ci_hi"])) else None

        seed_summaries.append(
            {
                "seed_index": s_idx,
                "ckpt_path": str(ckpt_p),
                "ckpt_sha256": ckpt_sha,
                "ckpt_meta": ckpt_meta,
                "n_triplets": len(all_recs),
                "n_clips": len({x["clip_id"] for x in all_recs}),
                "eval_resolution": sorted(eval_resolutions),
                "recovery_pct": float(boot["point"]) * 100.0,
                "ci95_lo_pct": ci_lo_val,
                "ci95_hi_pct": ci_hi_val,
                "bootstrap_valid": bool(boot["bootstrap_valid"]),
                "n_valid_bootstrap_replicates": int(boot["n_valid_replicates"]),
                "n_bootstrap_clusters": int(boot["n_clusters"]),
                "delta_lpips_clean": float(delta_clean),
                "delta_lpips_multi_t": delta_mt,
                "multi_t_by_series_bucket": mt_report,
                "by_series": by_series,
            }
        )

    decision_payload = evaluate_g2_decision(
        seed_summaries,
        source_mode=source_mode,
        remediation_round=rr,
        allow_non_1080p_for_test=allow_non_1080p_for_test,
        max_holdout_triplets=max_holdout_triplets,
        baseline_ckpt_sha256=baseline_sha,
        actual_train_manifest_sha256=manifest_sha,
        prior_g2_decision_json=prior_g2_decision_json,
        used_test_hooks=used_test_hooks,
        manifest_identity_verified=manifest_id_ok,
    )
    decision_payload["holdout_series"] = list(LOCKED_HOLDOUT_SERIES)
    decision_payload["n_holdout_triplets"] = len(holdout_rows)
    decision_payload["n_holdout_clips"] = len({str(r["clip_id"]) for r in holdout_rows})
    _write_json_atomic(out_p / "g2_decision.json", decision_payload)
    return decision_payload


def _eval_holdout_multi_t_matrix(
    model: Any,
    holdout_rows: Sequence[Mapping[str, Any]],
    data_root: Path,
    lpips_spatial_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    *,
    device: str = "cpu",
    baseline_model: Optional[Any] = None,
    clips_per_series: int = DEFAULT_MULTI_T_CLIPS_PER_SERIES,
    max_frames: int = DEFAULT_MULTI_T_MAX_FRAMES,
) -> Dict[str, Any]:
    """
    Cek non-regresi `3x/4x` multi-`t` pada klip sumber 3 seri holdout per `seri x bucket`
    (`3x`, `4x_midpoint`, `4x_non_midpoint`). Fail-closed bila ada sel kosong (`0` sampel).
    """
    import torch
    from scripts.diag_rife_anime_anatomy import resolve_source_clip_path
    from scripts.rife_overfit_and_eval_harness import (
        _decode_video_frames_ffmpeg,
        extract_multi_t_3x4x_samples_from_frames,
        probe_video_presentation_pts_ffprobe,
    )

    by_ser: Dict[str, List[Mapping[str, Any]]] = {}
    seen_cids: set[str] = set()
    for r in holdout_rows:
        cid = str(r["clip_id"])
        if cid in seen_cids:
            continue
        seen_cids.add(cid)
        by_ser.setdefault(str(r["Series_Group_ID"]).strip().upper(), []).append(r)

    chosen: List[Mapping[str, Any]] = []
    per_ser = max(1, int(clips_per_series))
    for ser in LOCKED_HOLDOUT_SERIES:
        chosen.extend(by_ser.get(ser, [])[:per_ser])

    cell_deltas: Dict[str, Dict[str, List[float]]] = {
        ser: {bkt: [] for bkt in MULTI_T_BUCKETS} for ser in LOCKED_HOLDOUT_SERIES
    }

    dev = torch.device(device)
    model.eval()
    with torch.inference_mode():
        for r in chosen:
            ser = str(r["Series_Group_ID"]).strip().upper()
            vp = resolve_source_clip_path(data_root, r)
            w = int(r.get("frame_width") or 1920)
            h = int(r.get("frame_height") or 1080)
            frames_u8 = _decode_video_frames_ffmpeg(vp, width=w, height=h, max_frames=int(max_frames))
            pts_info = probe_video_presentation_pts_ffprobe(vp, max_frames=len(frames_u8))
            raw_pts = pts_info.get("frame_pts") if isinstance(pts_info, Mapping) else None
            valid_pts: Optional[List[float]] = None
            if isinstance(raw_pts, Sequence) and len(raw_pts) >= len(frames_u8) and len(frames_u8) > 1:
                raw_slice = raw_pts[: len(frames_u8)]
                # #578: guard `x is not None` sebelum `float(x)`
                if all(x is not None for x in raw_slice):
                    cand_pts = [float(x) for x in raw_slice]
                    if all(math.isfinite(v) for v in cand_pts) and all(
                        cand_pts[i + 1] > cand_pts[i] for i in range(len(cand_pts) - 1)
                    ):
                        valid_pts = cand_pts

            samples = extract_multi_t_3x4x_samples_from_frames(
                frames_u8,
                clip_id=str(r["clip_id"]),
                series_group_id=ser,
                max_windows=4,
                frame_pts=valid_pts,
            )
            for s in samples:
                bkt = _classify_multi_t_bucket(s)
                fa = s["A"].astype(np.float32) / 255.0
                fb = s["B"].astype(np.float32) / 255.0
                fc = s["C"].astype(np.float32) / 255.0
                ta = torch.from_numpy(fa).permute(2, 0, 1).unsqueeze(0).to(dev)
                tc = torch.from_numpy(fc).permute(2, 0, 1).unsqueeze(0).to(dev)
                tt = torch.tensor([float(s["t_pts"])], dtype=torch.float32, device=dev)
                inp = torch.cat([ta, tc], dim=1)
                aux = model(inp, timestep=tt, orig_hw=(h, w), return_aux=True)
                if baseline_model is not None:
                    # 2C-1 + koreksi Claude1: WAJIB return_aux=True & ambil ["merged_base"]
                    base_aux = baseline_model(inp, timestep=tt, orig_hw=(h, w), return_aux=True)
                    pb = base_aux["merged_base"][0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
                else:
                    pb = aux["merged_base"][0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
                pc = aux["merged"][0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
                base_m = float(np.asarray(lpips_spatial_fn(pb, fb), dtype=np.float32).mean())
                cand_m = float(np.asarray(lpips_spatial_fn(pc, fb), dtype=np.float32).mean())
                if ser in cell_deltas and bkt in cell_deltas[ser]:
                    cell_deltas[ser][bkt].append(cand_m - base_m)

    return summarize_multi_t_matrix(cell_deltas)


# ----------------------------------------------------------------------------- Subcommand 4: `train-full` (Fail-Closed Pra-G3)


def verify_g2_decision_for_train_full(
    g2_decision_json: Path,
    *,
    expected_recipe: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Fail-closed ketat (#590/M1): tolak `train-full` jika `g2_decision.json` gagal, non-resmi, atau resep berbeda."""
    return _verify_official_g2_decision(
        Path(g2_decision_json),
        context_label="train-full",
        allowed_decisions=frozenset({"PROCEED_TRAIN_FULL_AND_G3"}),
        require_pass_g2=True,
        require_multi_t_all_passed=True,
        expected_unfreeze_last_block=None,
        expected_recipe=expected_recipe,
    )


def format_g3_eval_command(
    *,
    data_root: Path,
    candidate_ckpt: Path,
    best_ft_ckpt: Path,
    eval_out_dir: Path,
    pretrained_ckpt: Optional[Path] = None,
) -> str:
    """Format perintah resmi 1C eval G3: selalu meneruskan `--data-root` & `--pretrained-ckpt flownet.pkl`."""
    pre_p = Path(pretrained_ckpt) if pretrained_ckpt is not None else (Path(data_root) / DEFAULT_PRETRAINED_REL)
    return (
        "python -B scripts/rife_overfit_and_eval_harness.py eval "
        f'--data-root "{data_root}" '
        f'--pretrained-ckpt "{pre_p}" '
        f'--best-ft-ckpt "{best_ft_ckpt}" '
        "--candidate-factory model.IFNet_AnimeV2:build_eval_infer_fn "
        f'--candidate-ckpt "{candidate_ckpt}" '
        f'--device cuda --out-dir "{eval_out_dir}"'
    )


def run_train_full(
    *,
    train_manifest_csv: Path,
    patch_root: Path,
    precheck_decision_json: Path,
    g2_decision_json: Path,
    out_dir: Path,
    data_root: Path = DEFAULT_DATA_ROOT,
    init_ckpt: Optional[Path] = None,
    baseline_ckpt: Optional[Path] = None,
    best_ft_ckpt_for_cmd: Optional[Path] = None,
    arch_config: Optional[Mapping[str, Any]] = None,
    target_mode_override: Optional[str] = None,
    freeze_backbone: bool = True,
    unfreeze_last_block: bool = False,
    epochs: int = 2,
    max_steps: Optional[int] = None,
    batch_size: int = 4,
    lr: float = 5e-4,
    lambda_occ: float = 0.5,
    lambda_clean_anchor: float = 0.25,
    lambda_dists: float = 0.0,
    seed: int = 42,
    device: str = "cpu",
    use_amp: bool = True,
    ema_decay: float = 0.995,
    resume: bool = False,
    save_every_steps: int = 50,
    multi_t_dev_manifest_csv: Optional[Path] = None,
    multi_t_frame_root: Optional[Path] = None,
    dists_fn: Optional[Callable[[Any, Any], Any]] = None,
    allow_uninitialized_backbone_for_test: bool = False,
    allow_max_steps_for_test: bool = False,
) -> Dict[str, Any]:
    """Latih model final pada 10 seri Train v3 (0 akses Val/Test) setelah `g2_decision` lulus resmi."""
    from model.IFNet_AnimeV2 import normalize_arch_config

    if max_steps is not None and not allow_max_steps_for_test:
        raise ValueError(
            "train-full resmi ditolak (#580): --max-steps tidak diizinkan pada run resmi agar jadwal cocok dengan pemenang G2."
        )

    validate_output_dir(out_dir, data_root=data_root)
    precheck = load_precheck_decision(precheck_decision_json, target_mode_override=target_mode_override)
    norm_arch = normalize_arch_config(arch_config)
    eff_lambda_occ = float(lambda_occ) if precheck["l_occ_enabled"] else 0.0

    if init_ckpt is None and not allow_uninitialized_backbone_for_test:
        raise ValueError("init_ckpt wajib diberikan untuk train-full (base_ckpt_sha256 tidak boleh kosong).")
    base_sha = sha256_file(Path(init_ckpt)) if init_ckpt is not None and Path(init_ckpt).is_file() else ""
    if init_ckpt is not None and not Path(init_ckpt).is_file():
        raise FileNotFoundError(f"Checkpoint init_ckpt tidak ditemukan: {init_ckpt}")

    train_manifest_sha = sha256_file(Path(train_manifest_csv))
    mt_manifest_sha = sha256_file(Path(multi_t_dev_manifest_csv)) if multi_t_dev_manifest_csv is not None and Path(multi_t_dev_manifest_csv).is_file() else ""

    expected_recipe = {
        "base_ckpt_sha256": base_sha,
        "precheck_sha256": precheck["precheck_sha256"],
        "selected_target": precheck["selected_target"],
        "target_mode": precheck["target_mode"],
        "l_occ_enabled": bool(precheck["l_occ_enabled"]),
        "arch_config": dict(norm_arch),
        "lambda_occ": float(eff_lambda_occ),
        "lambda_clean_anchor": float(lambda_clean_anchor),
        "lambda_dists": float(lambda_dists),
        "unfreeze_last_block": bool(unfreeze_last_block),
        "epochs": int(epochs),
        "lr": float(lr),
        "batch_size": int(batch_size),
        "ema_decay": float(ema_decay),
        "train_manifest_sha256": train_manifest_sha,
        "loss_formulation": LOSS_FORMULATION_VERSION,
        "multi_t_manifest_sha256": mt_manifest_sha,
    }
    g2 = verify_g2_decision_for_train_full(g2_decision_json, expected_recipe=expected_recipe)
    all_rows, _, _ = load_and_split_train_manifest(train_manifest_csv)

    mt_rows: Optional[List[Dict[str, Any]]] = None
    if int(g2["remediation_round"]) == 1:
        if multi_t_dev_manifest_csv is None:
            raise ValueError(
                "train-full ditolak: G2 lulus pada remediation_round=1 sehingga wajib menyertakan "
                "--multi-t-dev-manifest untuk membawa campuran multi-t ke training final."
            )
        raw_mt = load_manifest_csv(multi_t_dev_manifest_csv)
        mt_rows = []
        has_non_midpoint = False
        for r in raw_mt:
            _ = validate_train_series_name(r.get("Series_Group_ID"))
            if abs(resolve_row_timestep(r) - 0.5) > 1e-3:
                has_non_midpoint = True
            mt_rows.append(dict(r))
        if not mt_rows or not has_non_midpoint:
            raise ValueError(
                "multi_t_dev_manifest_csv tidak valid untuk train-full pasca remediation_round=1 (kosong atau tanpa t != 0.5)."
            )

    res = _run_training_loop(
        train_rows=all_rows,
        patch_root=patch_root,
        precheck=precheck,
        out_dir=out_dir,
        stage_name="train_full",
        init_ckpt=init_ckpt,
        baseline_ckpt=baseline_ckpt,
        arch_config=norm_arch,
        freeze_backbone=freeze_backbone,
        unfreeze_last_block=unfreeze_last_block,
        epochs=epochs,
        max_steps=max_steps,
        batch_size=batch_size,
        lr=lr,
        lambda_occ=lambda_occ,
        lambda_clean_anchor=lambda_clean_anchor,
        lambda_dists=lambda_dists,
        seed=seed,
        device=device,
        use_amp=use_amp,
        ema_decay=ema_decay,
        resume=resume,
        save_every_steps=save_every_steps,
        extra_ckpt_meta={
            "split": "all_10_train_series",
            "remediation_round": int(g2["remediation_round"]),
            "train_manifest_sha256": train_manifest_sha,
            "multi_t_manifest_sha256": mt_manifest_sha,
            "g2_decision_sha256": g2["g2_decision_sha256"],
        },
        multi_t_dev_rows=mt_rows,
        multi_t_frame_root=multi_t_frame_root,
        dists_fn=dists_fn,
        allow_uninitialized_backbone_for_test=allow_uninitialized_backbone_for_test,
    )

    pre_default = Path(data_root) / DEFAULT_PRETRAINED_REL
    ft_p = Path(best_ft_ckpt_for_cmd) if best_ft_ckpt_for_cmd is not None else Path("<PATH_BEST_FT_08G_CKPT>")
    g3_cmd = format_g3_eval_command(
        data_root=Path(data_root),
        candidate_ckpt=Path(res["checkpoint_path"]),
        pretrained_ckpt=pre_default,
        best_ft_ckpt=ft_p,
        eval_out_dir=Path(out_dir) / "g3_val_eval",
    )
    res["g3_eval_command"] = g3_cmd
    res["g2_decision_sha256"] = g2["g2_decision_sha256"]
    res["init_ckpt_used"] = str(init_ckpt) if init_ckpt is not None else ""
    res["init_ckpt_is_pretrained"] = bool(
        init_ckpt is not None and Path(init_ckpt).resolve() == pre_default.resolve()
    )
    _write_json_atomic(Path(out_dir) / "train_full_summary.json", res)
    return res


# ----------------------------------------------------------------------------- CLI


def _build_arch_config_from_args(args: Any) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {}
    if getattr(args, "no_fullres_skip", False):
        cfg["use_fullres_skip"] = False
    if getattr(args, "no_flow_geom", False):
        cfg["use_flow_geom"] = False
    return cfg


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Trainer & Gerbang G1/G2/train-full untuk IFNet_AnimeV2 (Paket 2C Rev 3)."
    )
    sub = p.add_subparsers(dest="command", required=True)

    def _add_common_train_args(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
        sp.add_argument("--train-manifest", type=Path, default=None)
        sp.add_argument("--patch-root", type=Path, default=None)
        sp.add_argument("--precheck-decision", type=Path, required=True)
        sp.add_argument("--init-ckpt", type=Path, default=None)
        sp.add_argument("--baseline-ckpt", type=Path, default=None)
        sp.add_argument("--out-dir", type=Path, required=True)
        sp.add_argument("--batch-size", type=int, default=4)
        sp.add_argument("--lr", type=float, default=5e-4)
        sp.add_argument("--lambda-occ", type=float, default=0.5)
        sp.add_argument("--lambda-clean-anchor", type=float, default=0.25)
        sp.add_argument("--lambda-dists", type=float, default=0.0)
        sp.add_argument("--target-mode", type=str, default="auto")
        sp.add_argument("--no-fullres-skip", action="store_true")
        sp.add_argument("--no-flow-geom", action="store_true")
        sp.add_argument("--seed", type=int, default=42)
        sp.add_argument("--device", type=str, default="cuda")
        sp.add_argument("--no-amp", action="store_true")

    p_g1 = sub.add_parser("overfit-g1", help="Jalankan gerbang cepat G1 pada 24-32 triplet dev.")
    _add_common_train_args(p_g1)
    p_g1.add_argument("--anatomy-csv", type=Path, default=None)
    p_g1.add_argument("--count", type=int, default=24)
    p_g1.add_argument("--control-count", type=int, default=8)
    p_g1.add_argument("--steps", type=int, default=80)

    p_tg2 = sub.add_parser("train-g2", help="Latih kandidat G2 eksklusif pada 7 seri dev (wajib G1 lulus).")
    _add_common_train_args(p_tg2)
    p_tg2.add_argument("--g1-report", type=Path, required=True)
    p_tg2.add_argument("--stage-a-g2-decision", type=Path, default=None)
    p_tg2.add_argument("--prior-g2-decision", type=Path, default=None)
    p_tg2.add_argument("--epochs", type=int, default=2)
    p_tg2.add_argument("--max-steps", type=int, default=None)
    p_tg2.add_argument("--unfreeze-last-block", action="store_true")
    p_tg2.add_argument("--ema-decay", type=float, default=0.995)
    p_tg2.add_argument("--resume", action="store_true")
    p_tg2.add_argument("--save-every-steps", type=int, default=50)
    p_tg2.add_argument("--remediation-round", type=int, default=0)
    p_tg2.add_argument("--multi-t-dev-manifest", type=Path, default=None)
    p_tg2.add_argument("--multi-t-frame-root", type=Path, default=None)

    p_eg2 = sub.add_parser("eval-g2", help="Evaluasi gerbang G2 pada 1.108 triplet holdout (full1080p).")
    p_eg2.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p_eg2.add_argument("--train-manifest", type=Path, default=None)
    p_eg2.add_argument("--patch-root", type=Path, default=None)
    p_eg2.add_argument("--seed-ckpts", type=Path, nargs="+", required=True)
    p_eg2.add_argument("--baseline-ckpt", type=Path, default=None)
    p_eg2.add_argument("--prior-g2-decision", type=Path, default=None)
    p_eg2.add_argument("--out-dir", type=Path, required=True)
    p_eg2.add_argument("--source-mode", choices=("full1080p", "patch576"), default="full1080p")
    p_eg2.add_argument("--remediation-round", type=int, default=0)
    p_eg2.add_argument("--device", type=str, default="cuda")
    p_eg2.add_argument("--resume", action="store_true")
    p_eg2.add_argument("--bootstrap-b", type=int, default=DEFAULT_BOOTSTRAP_B)
    p_eg2.add_argument("--multi-t-clips-per-series", type=int, default=DEFAULT_MULTI_T_CLIPS_PER_SERIES)

    p_tf = sub.add_parser("train-full", help="Latih 10 seri Train v3 pasca-G2 lulus (fail-closed).")
    _add_common_train_args(p_tf)
    p_tf.add_argument("--g2-decision", type=Path, required=True)
    p_tf.add_argument("--best-ft-ckpt", type=Path, default=None)
    p_tf.add_argument("--epochs", type=int, default=2)
    p_tf.add_argument("--max-steps", type=int, default=None)
    p_tf.add_argument("--unfreeze-last-block", action="store_true")
    p_tf.add_argument("--ema-decay", type=float, default=0.995)
    p_tf.add_argument("--resume", action="store_true")
    p_tf.add_argument("--save-every-steps", type=int, default=50)
    p_tf.add_argument("--multi-t-dev-manifest", type=Path, default=None)
    p_tf.add_argument("--multi-t-frame-root", type=Path, default=None)

    return p


def _resolve_cli_init_ckpt(args: Any) -> Path:
    ckpt = args.init_ckpt or (args.data_root / DEFAULT_PRETRAINED_REL)
    if not Path(ckpt).is_file():
        raise FileNotFoundError(
            f"Checkpoint --init-ckpt tidak ditemukan (fail-closed): {ckpt}. "
            f"Sediakan {DEFAULT_PRETRAINED_REL} atau path checkpoint valid."
        )
    return Path(ckpt)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.command == "overfit-g1":
        man = args.train_manifest or (args.data_root / DEFAULT_TRAIN_MANIFEST_REL)
        proot = args.patch_root or man.parent
        init_p = _resolve_cli_init_ckpt(args)
        # 2C-3: default --anatomy-csv ke CSV 1A secara fail-closed pada CLI resmi
        anat_p = args.anatomy_csv or (args.data_root / DEFAULT_ANATOMY_CSV_REL)
        if not Path(anat_p).is_file():
            raise FileNotFoundError(
                f"Berkas --anatomy-csv tidak ditemukan (fail-closed untuk prioritas one_sided_valid_source): {anat_p}"
            )
        rep = run_overfit_g1(
            train_manifest_csv=man,
            patch_root=proot,
            precheck_decision_json=args.precheck_decision,
            out_dir=args.out_dir,
            data_root=args.data_root,
            init_ckpt=init_p,
            arch_config=_build_arch_config_from_args(args) or None,
            target_mode_override=args.target_mode,
            anatomy_csv=anat_p,
            count=args.count,
            control_count=args.control_count,
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            lambda_occ=args.lambda_occ,
            lambda_clean_anchor=args.lambda_clean_anchor,
            lambda_dists=args.lambda_dists,
            seed=args.seed,
            device=args.device,
            use_amp=not args.no_amp,
        )
        print(json.dumps({"pass_g1": rep["pass_g1"], "out_dir": str(args.out_dir)}, indent=2))
        return 0 if rep["pass_g1"] else 1

    if args.command == "train-g2":
        man = args.train_manifest or (args.data_root / DEFAULT_TRAIN_MANIFEST_REL)
        proot = args.patch_root or man.parent
        init_p = _resolve_cli_init_ckpt(args)
        rep = run_train_g2(
            train_manifest_csv=man,
            patch_root=proot,
            precheck_decision_json=args.precheck_decision,
            g1_report_json=args.g1_report,
            out_dir=args.out_dir,
            data_root=args.data_root,
            init_ckpt=init_p,
            baseline_ckpt=args.baseline_ckpt,
            stage_a_g2_decision_json=args.stage_a_g2_decision,
            arch_config=_build_arch_config_from_args(args) or None,
            target_mode_override=args.target_mode,
            freeze_backbone=True,
            unfreeze_last_block=bool(args.unfreeze_last_block),
            epochs=args.epochs,
            max_steps=args.max_steps,
            batch_size=args.batch_size,
            lr=args.lr,
            lambda_occ=args.lambda_occ,
            lambda_clean_anchor=args.lambda_clean_anchor,
            lambda_dists=args.lambda_dists,
            seed=args.seed,
            device=args.device,
            use_amp=not args.no_amp,
            ema_decay=args.ema_decay,
            resume=bool(args.resume),
            save_every_steps=args.save_every_steps,
            remediation_round=args.remediation_round,
            prior_g2_decision_json=args.prior_g2_decision,
            multi_t_dev_manifest_csv=args.multi_t_dev_manifest,
            multi_t_frame_root=args.multi_t_frame_root,
        )
        print(json.dumps({"checkpoint_path": rep["checkpoint_path"], "global_step": rep["global_step"]}, indent=2))
        return 0

    if args.command == "eval-g2":
        man = args.train_manifest or (args.data_root / DEFAULT_TRAIN_MANIFEST_REL)
        proot = args.patch_root or man.parent
        bl_p = args.baseline_ckpt or (args.data_root / DEFAULT_PRETRAINED_REL)
        if not Path(bl_p).is_file():
            raise FileNotFoundError(
                f"Checkpoint --baseline-ckpt tidak ditemukan (fail-closed #566): {bl_p}"
            )
        rep = run_eval_g2(
            train_manifest_csv=man,
            seed_ckpts=args.seed_ckpts,
            out_dir=args.out_dir,
            data_root=args.data_root,
            patch_root=proot,
            baseline_ckpt=bl_p,
            prior_g2_decision_json=args.prior_g2_decision,
            source_mode=args.source_mode,
            remediation_round=args.remediation_round,
            device=args.device,
            resume=bool(args.resume),
            n_bootstrap=args.bootstrap_b,
            multi_t_clips_per_series=args.multi_t_clips_per_series,
        )
        print(json.dumps({"pass_g2": rep["pass_g2"], "decision": rep["decision"]}, indent=2))
        return 0 if rep["pass_g2"] else 1

    if args.command == "train-full":
        man = args.train_manifest or (args.data_root / DEFAULT_TRAIN_MANIFEST_REL)
        proot = args.patch_root or man.parent
        init_p = _resolve_cli_init_ckpt(args)
        rep = run_train_full(
            train_manifest_csv=man,
            patch_root=proot,
            precheck_decision_json=args.precheck_decision,
            g2_decision_json=args.g2_decision,
            out_dir=args.out_dir,
            data_root=args.data_root,
            init_ckpt=init_p,
            baseline_ckpt=args.baseline_ckpt,
            best_ft_ckpt_for_cmd=args.best_ft_ckpt,
            arch_config=_build_arch_config_from_args(args) or None,
            target_mode_override=args.target_mode,
            freeze_backbone=True,
            unfreeze_last_block=bool(args.unfreeze_last_block),
            epochs=args.epochs,
            max_steps=args.max_steps,
            batch_size=args.batch_size,
            lr=args.lr,
            lambda_occ=args.lambda_occ,
            lambda_clean_anchor=args.lambda_clean_anchor,
            lambda_dists=args.lambda_dists,
            seed=args.seed,
            device=args.device,
            use_amp=not args.no_amp,
            ema_decay=args.ema_decay,
            resume=bool(args.resume),
            save_every_steps=args.save_every_steps,
            multi_t_dev_manifest_csv=args.multi_t_dev_manifest,
            multi_t_frame_root=args.multi_t_frame_root,
        )
        print(json.dumps({"checkpoint_path": rep["checkpoint_path"], "g3_eval_command": rep["g3_eval_command"]}, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
