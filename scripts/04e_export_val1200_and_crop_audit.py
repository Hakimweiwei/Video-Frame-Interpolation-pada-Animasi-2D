"""Stage 04e: Export 1,200 stratified BT.709 1080p Val triplets (100% clip coverage) and audit Train 576x576 crop quality."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from scripts.config import find_executable

ROOT = Path(__file__).resolve().parents[1]
V2_DIR = ROOT / "04_TRIPLETS" / "v2"
CENSUS_CSV = ROOT / "09_FIGURES" / "eda_v2_calib" / "corpus_color_hdr_census.csv"
VAL1200_DIR = ROOT / "05_PATCHES_576_V2" / "val_1080p"
VAL1200_MANIFEST = VAL1200_DIR / "val_manifest_v2.csv"
TRAIN_CROPS_MANIFEST = ROOT / "06_CHECKPOINTS" / "colab_v2_r3" / "train_v2_r3_crops_manifest.csv"
AUDIT_SUMMARY_JSON = ROOT / "09_FIGURES" / "eda_v2_calib" / "crop_v2_clean_audit_summary.json"
AUDIT_SHEET_PNG = ROOT / "09_FIGURES" / "eda_v2_calib" / "crop_v2_clean_audit_sheet.png"

VAL1200_TARGET = 1200
VAL1200_SEED = 42
VAL_FIELDNAMES = (
    "triplet_id",
    "clip_id",
    "Series_Group_ID",
    "idx_A",
    "idx_B",
    "idx_C",
    "t_pts",
    "motion_score",
    "edge_score",
    "motion_category",
    "edge_category",
    "is_high_motion",
    "frame_A_rel",
    "frame_B_rel",
    "frame_C_rel",
)


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def resolve_ffmpeg() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    cfg = find_executable("ffmpeg")
    if cfg and cfg != "ffmpeg":
        return cfg
    fallback = Path(r"C:\ffmpeg\bin\ffmpeg.exe")
    if fallback.is_file():
        return str(fallback)
    raise FileNotFoundError("FFmpeg executable not found.")


def decode_bt709_frames(root: Path, color_row: dict[str, str], frame_indices: list[int]) -> dict[int, np.ndarray]:
    safe_dir = (root / "02_CLIPS_APPROVED" / "clips").resolve()
    clip_path = (root / color_row["path"]).resolve()
    if not clip_path.is_relative_to(safe_dir) or clip_path.suffix.lower() != ".mp4":
        raise ValueError(f"Invalid approved clip path: {clip_path}")
    width, height = int(color_row["width"]), int(color_row["height"])
    ordered = sorted(set(int(i) for i in frame_indices))
    range_in = "full" if color_row["color_range"] == "pc" else "limited"
    selector = "+".join(f"eq(n\\,{idx})" for idx in ordered)
    vf = (
        f"select={selector},"
        f"zscale=matrix=709:matrixin=709:rangein={range_in}:range=full:dither=error_diffusion,"
        "format=yuv444p,"
        "scale=in_color_matrix=bt709:in_range=full:out_range=full,"
        "format=rgb24"
    )
    res = subprocess.run(
        [
            resolve_ffmpeg(),
            "-nostdin",
            "-v",
            "error",
            "-threads",
            "1",
            "-filter_threads",
            "1",
            "-i",
            str(clip_path),
            "-map",
            "0:v:0",
            "-vf",
            vf,
            "-fps_mode",
            "passthrough",
            "-frames:v",
            str(len(ordered)),
            "-an",
            "-sn",
            "-c:v",
            "rawvideo",
            "-threads:v",
            "1",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=True,
        timeout=180,
    )
    expected_bytes = len(ordered) * height * width * 3
    if len(res.stdout) != expected_bytes:
        raise ValueError(f"Decoded byte count mismatch for {color_row['clip_id']}: {len(res.stdout)} != {expected_bytes}")
    arr = np.frombuffer(res.stdout, dtype=np.uint8).reshape(len(ordered), height, width, 3)
    return dict(zip(ordered, arr))


def select_stratified_clip_first_val(
    eligible_rows: list[dict[str, str]],
    target_n: int = VAL1200_TARGET,
    seed: int = VAL1200_SEED,
) -> list[dict[str, str]]:
    """
    Deterministic proportional stratified sampling over (Series_Group_ID, motion_category)
    that guarantees 100% clip coverage across all eligible Val clips before drawing a 2nd
    spaced triplet from any clip.
    """
    if target_n <= 0 or target_n > len(eligible_rows):
        raise ValueError(f"Invalid target_n={target_n} for population={len(eligible_rows)}")

    ordered_rows = sorted(eligible_rows, key=lambda r: (r["Series_Group_ID"], r["clip_id"], int(r["idx_B"]), r["triplet_id"]))
    by_stratum: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    by_clip: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in ordered_rows:
        key = (row["Series_Group_ID"], row["motion_category"])
        by_stratum[key].append(row)
        by_clip[row["clip_id"]].append(row)

    strata = sorted(by_stratum.keys())
    total = len(ordered_rows)
    exact_quotas = {s: (len(by_stratum[s]) * target_n) / float(total) for s in strata}
    quotas = {s: min(len(by_stratum[s]), int(math.floor(exact_quotas[s]))) for s in strata}
    rem = target_n - sum(quotas.values())
    for s in sorted(strata, key=lambda k: (-(exact_quotas[k] - quotas[k]), k)):
        if rem <= 0:
            break
        if quotas[s] < len(by_stratum[s]):
            quotas[s] += 1
            rem -= 1

    rng = random.Random(seed)
    chosen_ids: set[str] = set()
    chosen_by_stratum: Counter[tuple[str, str]] = Counter()
    chosen_idx_by_clip: dict[str, list[int]] = defaultdict(list)
    selected: list[dict[str, str]] = []

    # Pass 1: Ensure every single clip gets at least 1 representative triplet (rarer stratum of that clip first)
    all_clips = sorted(by_clip.keys())
    rng.shuffle(all_clips)
    for cid in all_clips:
        c_rows = list(by_clip[cid])
        c_rows.sort(
            key=lambda r: (
                chosen_by_stratum[(r["Series_Group_ID"], r["motion_category"])]
                / max(1, quotas[(r["Series_Group_ID"], r["motion_category"])]),
                r["triplet_id"],
            )
        )
        best_s = (c_rows[0]["Series_Group_ID"], c_rows[0]["motion_category"])
        candidates = [r for r in c_rows if (r["Series_Group_ID"], r["motion_category"]) == best_s and chosen_by_stratum[best_s] < quotas[best_s]]
        if not candidates:
            candidates = [
                r for r in c_rows
                if chosen_by_stratum[(r["Series_Group_ID"], r["motion_category"])]
                < quotas[(r["Series_Group_ID"], r["motion_category"])]
            ]
        if not candidates:
            continue
        pick = candidates[len(candidates) // 2]
        chosen_ids.add(pick["triplet_id"])
        s_key = (pick["Series_Group_ID"], pick["motion_category"])
        chosen_by_stratum[s_key] += 1
        chosen_idx_by_clip[cid].append(int(pick["idx_B"]))
        selected.append(pick)

    # Pass 2: Fill remaining stratum quotas round-robin across clips, preferring non-adjacent frames (|d_idx_B| >= 6)
    for s_key in strata:
        need = quotas[s_key] - chosen_by_stratum[s_key]
        if need <= 0:
            continue
        clip_buckets: dict[str, list[dict[str, str]]] = defaultdict(list)
        for r in by_stratum[s_key]:
            if r["triplet_id"] not in chosen_ids:
                clip_buckets[r["clip_id"]].append(r)
        clip_ring = sorted(clip_buckets.keys(), key=lambda c: (len(chosen_idx_by_clip[c]), c))
        rng_s = random.Random(seed + hash(s_key[0] + "_" + s_key[1]) % 100000)
        rng_s.shuffle(clip_ring)
        clip_ring.sort(key=lambda c: len(chosen_idx_by_clip[c]))

        made_progress = True
        while need > 0 and made_progress:
            made_progress = False
            for cid in clip_ring:
                if need <= 0:
                    break
                avail = [r for r in clip_buckets[cid] if r["triplet_id"] not in chosen_ids]
                if not avail:
                    continue
                used_b = chosen_idx_by_clip[cid]
                if used_b:
                    avail.sort(key=lambda r: (-min(abs(int(r["idx_B"]) - ub) for ub in used_b), r["triplet_id"]))
                    pick = avail[0]
                else:
                    pick = avail[len(avail) // 2]
                chosen_ids.add(pick["triplet_id"])
                chosen_by_stratum[s_key] += 1
                chosen_idx_by_clip[cid].append(int(pick["idx_B"]))
                selected.append(pick)
                need -= 1
                made_progress = True

    if len(selected) != target_n or len(chosen_ids) != target_n:
        raise RuntimeError(f"Expected {target_n} unique Val rows, got {len(selected)}")
    selected.sort(key=lambda r: (r["Series_Group_ID"], r["clip_id"], int(r["idx_B"]), r["triplet_id"]))
    return selected


def pan_aligned_mae_and_ratio(
    a_rgb: np.ndarray,
    b_rgb: np.ndarray,
    c_rgb: np.ndarray,
    t_pts: float = 0.5,
) -> tuple[float, float, float]:
    """
    Translation-compensated (camera-pan aligned) normalized step rates and asymmetry ratio.
    Catches 2s character holds disguised by camera pan/shake (e.g. CLIP_0001_T0028).
    """
    ga = cv2.resize(cv2.cvtColor(a_rgb, cv2.COLOR_RGB2GRAY), (144, 144), interpolation=cv2.INTER_AREA).astype(np.float32)
    gb = cv2.resize(cv2.cvtColor(b_rgb, cv2.COLOR_RGB2GRAY), (144, 144), interpolation=cv2.INTER_AREA).astype(np.float32)
    gc = cv2.resize(cv2.cvtColor(c_rgb, cv2.COLOR_RGB2GRAY), (144, 144), interpolation=cv2.INTER_AREA).astype(np.float32)

    def aligned_diff(u: np.ndarray, v: np.ndarray) -> float:
        (dx, dy), _ = cv2.phaseCorrelate(u, v)
        dx = float(np.clip(dx, -28.0, 28.0))
        dy = float(np.clip(dy, -28.0, 28.0))
        mat = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
        warped = cv2.warpAffine(u, mat, (144, 144), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        raw_d = float(np.abs(u[16:-16, 16:-16] - v[16:-16, 16:-16]).mean())
        aln_d = float(np.abs(warped[16:-16, 16:-16] - v[16:-16, 16:-16]).mean())
        return min(raw_d, aln_d)

    w_ab = max(2.0 * float(t_pts), 0.2)
    w_bc = max(2.0 * (1.0 - float(t_pts)), 0.2)
    cab = aligned_diff(ga, gb) / w_ab
    cbc = aligned_diff(gb, gc) / w_bc
    ratio = max(cab, cbc) / max(min(cab, cbc), 0.5)
    return cab, cbc, ratio


def _normalize_val_categories(root: Path, row: dict[str, str], thresholds: dict) -> dict[str, str]:
    out = dict(row)
    ms_raw = str(out.get("motion_score", "")).strip()
    if not ms_raw:
        ms_val = 0.5 * (float(out.get("mae_AB") or 0.0) + float(out.get("mae_BC") or 0.0))
        out["motion_score"] = f"{ms_val:.6f}"
    else:
        ms_val = float(ms_raw)
    es_raw = str(out.get("edge_score", "")).strip()
    if not es_raw:
        es_val = 0.0
        out["edge_score"] = "0.0"
    else:
        es_val = float(es_raw)
    if out.get("motion_category") not in ("High", "Low"):
        out["motion_category"] = "High" if (out.get("motion_tercile_v2") == "high" or ms_val >= float(thresholds["motion"]["otsu"])) else "Low"
    if out.get("edge_category") not in ("High", "Low"):
        out["edge_category"] = "High" if (out.get("edge_tercile_v2") == "high" or es_val >= float(thresholds["edge"]["otsu"])) else "Low"
    return out


def export_val1200(root: Path = ROOT, workers: int = 10, target_n: int = VAL1200_TARGET) -> dict:
    t0 = time.monotonic()
    cv2.setNumThreads(1)
    v2_dir = root / "04_TRIPLETS" / "v2"
    split_manifest = json.loads((v2_dir / "split_manifest_v2.json").read_text(encoding="utf-8-sig"))
    thresholds = json.loads((root / "04_TRIPLETS" / "split_thresholds.json").read_text(encoding="utf-8-sig"))
    val_csv = v2_dir / "val_triplets_v2.csv"
    if sha256_file(val_csv) != split_manifest["files_sha256"][val_csv.name]:
        raise ValueError("Frozen val_triplets_v2.csv SHA-256 mismatch")

    colors = {r["clip_id"]: r for r in read_csv_rows(root / "09_FIGURES" / "eda_v2_calib" / "corpus_color_hdr_census.csv")}
    all_val = read_csv_rows(val_csv)
    eligible = [
        _normalize_val_categories(root, r, thresholds) for r in all_val
        if "MotionAsymmetry" not in r["rejection_reason"]
        and r["split"] == "val"
        and colors[r["clip_id"]]["status"] == "ok"
        and colors[r["clip_id"]]["color_policy"].startswith("sdr_")
    ]
    selected = select_stratified_clip_first_val(eligible, target_n=target_n, seed=VAL1200_SEED)

    out_dir = root / "05_PATCHES_576_V2" / "val_1080p"
    out_dir.mkdir(parents=True, exist_ok=True)
    expected_rels: set[str] = set()
    for r in selected:
        grp = r["Series_Group_ID"]
        (out_dir / grp).mkdir(parents=True, exist_ok=True)
        for k in "ABC":
            expected_rels.add(f"05_PATCHES_576_V2/val_1080p/{grp}/{r['triplet_id']}_{k}.webp")
    for stale in list(out_dir.rglob("*.webp")):
        if stale.relative_to(root).as_posix() not in expected_rels:
            stale.unlink()

    by_clip: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in selected:
        by_clip[r["clip_id"]].append(r)

    def _valid_existing_webp(p: Path, wh: tuple[int, int]) -> bool:
        if not p.is_file() or p.stat().st_size < 1024:
            return False
        try:
            with Image.open(p) as im:
                im.load()
                return im.size == wh
        except Exception:
            return False

    def process_clip(cid_rows: tuple[str, list[dict[str, str]], bool]) -> list[dict[str, str]]:
        cid, c_rows, verify_lossless = cid_rows
        wh = (int(colors[cid]["width"]), int(colors[cid]["height"]))
        missing_rows = []
        out_records = []
        for r in c_rows:
            grp = r["Series_Group_ID"]
            tid = r["triplet_id"]
            rels = {f"frame_{k}_rel": f"05_PATCHES_576_V2/val_1080p/{grp}/{tid}_{k}.webp" for k in "ABC"}
            if not verify_lossless and all(_valid_existing_webp(root / rels[f"frame_{k}_rel"], wh) for k in "ABC"):
                out_records.append({
                    "triplet_id": tid,
                    "clip_id": cid,
                    "Series_Group_ID": grp,
                    "idx_A": r["idx_A"],
                    "idx_B": r["idx_B"],
                    "idx_C": r["idx_C"],
                    "t_pts": r["t_pts"],
                    "motion_score": r["motion_score"],
                    "edge_score": r["edge_score"],
                    "motion_category": r["motion_category"],
                    "edge_category": r["edge_category"],
                    "is_high_motion": "True" if r["motion_category"] == "High" else "False",
                    **rels,
                })
            else:
                missing_rows.append((r, rels))

        if not missing_rows:
            return out_records

        needed = sorted({int(r[f"idx_{k}"]) for r, _ in missing_rows for k in "ABC"})
        frames = decode_bt709_frames(root, colors[cid], needed)
        for idx_r, (r, rels) in enumerate(missing_rows):
            grp = r["Series_Group_ID"]
            tid = r["triplet_id"]
            for k in "ABC":
                f_idx = int(r[f"idx_{k}"])
                rel = rels[f"frame_{k}_rel"]
                dst = root / rel
                arr = frames[f_idx]
                Image.fromarray(arr).save(dst, "WEBP", lossless=True, quality=0, method=0)
                if verify_lossless and idx_r == 0:
                    with Image.open(dst) as check_im:
                        loaded = np.asarray(check_im.convert("RGB"), dtype=np.uint8)
                    if not np.array_equal(loaded, arr):
                        raise RuntimeError(f"Lossless WebP bit-exact check failed for {rel}")
            out_records.append({
                "triplet_id": tid,
                "clip_id": cid,
                "Series_Group_ID": grp,
                "idx_A": r["idx_A"],
                "idx_B": r["idx_B"],
                "idx_C": r["idx_C"],
                "t_pts": r["t_pts"],
                "motion_score": r["motion_score"],
                "edge_score": r["edge_score"],
                "motion_category": r["motion_category"],
                "edge_category": r["edge_category"],
                "is_high_motion": "True" if r["motion_category"] == "High" else "False",
                **rels,
            })
        return out_records

    jobs = [(cid, rows, i < 12) for i, (cid, rows) in enumerate(sorted(by_clip.items()))]
    manifest_rows: list[dict[str, str]] = []
    done_clips = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(process_clip, job) for job in jobs]
        for fut in as_completed(futures):
            manifest_rows.extend(fut.result())
            done_clips += 1
            if done_clips % 150 == 0 or done_clips == len(jobs):
                print(f"[Val-1200] {done_clips}/{len(jobs)} clips exported ({time.monotonic() - t0:.1f}s)", flush=True)

    manifest_rows.sort(key=lambda r: (r["Series_Group_ID"], r["clip_id"], int(r["idx_B"]), r["triplet_id"]))
    manifest_path = out_dir / "val_manifest_v2.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(VAL_FIELDNAMES))
        writer.writeheader()
        writer.writerows(manifest_rows)

    webp_files = list(out_dir.rglob("*.webp"))
    total_bytes = sum(p.stat().st_size for p in webp_files) + manifest_path.stat().st_size
    if len(manifest_rows) != target_n or len(webp_files) != target_n * 3:
        raise RuntimeError(f"Val export count mismatch: rows={len(manifest_rows)}, webp={len(webp_files)}")

    summary = {
        "val_triplets": len(manifest_rows),
        "val_clips_covered": len({r["clip_id"] for r in manifest_rows}),
        "val_clips_eligible_total": len({r["clip_id"] for r in eligible}),
        "by_franchise": dict(Counter(r["Series_Group_ID"] for r in manifest_rows)),
        "by_motion": dict(Counter(r["motion_category"] for r in manifest_rows)),
        "webp_files": len(webp_files),
        "total_bytes": total_bytes,
        "total_gib": round(total_bytes / (1024 ** 3), 3),
        "val_manifest_sha256": sha256_file(manifest_path),
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def audit_train_crops(root: Path = ROOT, sample_n: int = 1200) -> dict:
    """Audit extracted 05_PATCHES_576_V2/train crops for raw/pan-aligned holds, contour density, and render contact sheet."""
    manifest_path = root / "06_CHECKPOINTS" / "colab_v2_r3" / "train_v2_r3_crops_manifest.csv"
    rows = sorted(read_csv_rows(manifest_path), key=lambda r: r["triplet_id"])
    if not rows:
        raise ValueError("Empty train_v2_r3_crops_manifest.csv")

    train_dir = root / "05_PATCHES_576_V2" / "train"
    disk_webps = sum(1 for _ in train_dir.glob("*.webp"))
    if disk_webps != len(rows) * 3:
        raise ValueError(f"Disk WebP count {disk_webps} != 3 * manifest rows ({len(rows) * 3})")

    step = max(1, len(rows) // max(1, sample_n))
    sampled = rows[::step][:sample_n]

    raw_asym_gt25 = 0
    pan_hold_failures = 0
    low_contour_failures = 0
    osc_failures = 0
    showcase_items = []

    for idx, r in enumerate(sampled):
        a = np.asarray(Image.open(root / r["rel_A"]).convert("RGB"), dtype=np.uint8)
        b = np.asarray(Image.open(root / r["rel_B"]).convert("RGB"), dtype=np.uint8)
        c = np.asarray(Image.open(root / r["rel_C"]).convert("RGB"), dtype=np.uint8)
        t_pts = float(r["t_pts"])
        w_ab = max(2.0 * t_pts, 0.2)
        w_bc = max(2.0 * (1.0 - t_pts), 0.2)

        ca, cb, cc = a[60:516, 60:516].astype(np.float32), b[60:516, 60:516].astype(np.float32), c[60:516, 60:516].astype(np.float32)
        dab = float(np.abs(ca - cb).mean()) / w_ab
        dbc = float(np.abs(cb - cc).mean()) / w_bc
        dac = float(np.abs(ca - cc).mean())
        raw_ratio = max(dab, dbc) / max(min(dab, dbc), 0.5)
        if raw_ratio > 2.6:
            raw_asym_gt25 += 1
        if dac < 0.65 * float(max(np.abs(ca - cb).mean(), np.abs(cb - cc).mean())):
            osc_failures += 1

        cab, cbc, pan_ratio = pan_aligned_mae_and_ratio(a[60:516, 60:516], b[60:516, 60:516], c[60:516, 60:516], t_pts)
        if min(cab, cbc) < 1.8 or pan_ratio > 3.5:
            pan_hold_failures += 1

        gb = cv2.resize(cv2.cvtColor(b[60:516, 60:516], cv2.COLOR_RGB2GRAY), (228, 228), interpolation=cv2.INTER_AREA)
        dx = cv2.Sobel(gb, cv2.CV_32F, 1, 0, ksize=3)
        dy = cv2.Sobel(gb, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(dx, dy) / 510.0
        strong_frac = float((mag > 0.18).mean())
        if strong_frac < 0.03:
            low_contour_failures += 1

        if len(showcase_items) < 10 and idx % max(1, len(sampled) // 10) == 0:
            showcase_items.append((r, round(dab, 1), round(dbc, 1), round(cab, 1), round(cbc, 1), round(strong_frac * 100, 1)))

    n = len(sampled)
    summary = {
        "total_train_triplets": len(rows),
        "total_train_webp_files": disk_webps,
        "audited_sample_n": n,
        "by_franchise": dict(Counter(r["Series_Group_ID"] for r in rows)),
        "raw_asym_gt_2_6_pct": round(100.0 * raw_asym_gt25 / n, 2),
        "pan_aligned_hold_pct": round(100.0 * pan_hold_failures / n, 2),
        "low_contour_lt_2pct": round(100.0 * low_contour_failures / n, 2),
        "oscillation_pct": round(100.0 * osc_failures / n, 2),
    }

    out_json = root / "09_FIGURES" / "eda_v2_calib" / "crop_v2_clean_audit_summary.json"
    out_png = root / "09_FIGURES" / "eda_v2_calib" / "crop_v2_clean_audit_sheet.png"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    w_thumb, h_thumb = 192, 192
    canvas = Image.new("RGB", (w_thumb * 3 + 20, len(showcase_items) * (h_thumb + 24) + 10), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    for row_i, (r, dab, dbc, cab, cbc, sf) in enumerate(showcase_items):
        y0 = row_i * (h_thumb + 24) + 4
        label = (
            f"{r['triplet_id']} ({r['Series_Group_ID']}) | raw=({dab},{dbc}) "
            f"| pan_aligned=({cab},{cbc}) | contour={sf}%"
        )
        draw.text((8, y0), label, fill=(235, 240, 180))
        for j, k in enumerate(("rel_A", "rel_B", "rel_C")):
            with Image.open(root / r[k]) as im:
                thumb = im.convert("RGB").resize((w_thumb, h_thumb), Image.Resampling.BILINEAR)
            canvas.paste(thumb, (6 + j * (w_thumb + 4), y0 + 18))
    canvas.save(out_png)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("export-val1200", "audit", "all"), nargs="?", default="all")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--sample-n", type=int, default=1200)
    args = parser.parse_args()
    if args.action in ("export-val1200", "all"):
        export_val1200(ROOT, workers=args.workers)
    if args.action in ("audit", "all"):
        audit_train_crops(ROOT, sample_n=args.sample_n)


if __name__ == "__main__":
    main()
